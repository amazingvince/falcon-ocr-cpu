//! Immutable split-prefix storage for the opt-in attempt. The reference prefill
//! finishes in FP32 arithmetic with the selected weights; sealing then
//! compresses its caches for subsequent decode.
//! This is DEFERRED cache compression, not a quantized-prefill-attention claim.
//!
//! Layout is group-major: for KV group `g` (query heads `2g`, `2g+1`) and prefix
//! position `t`, one 160-element record holds the temporal key half shared by
//! both heads, each head's spatial key half, and the value:
//! `[T 0..32 | S(2g) 32..64 | S(2g+1) 64..96 | V 96..160]`. One decode task per
//! group streams its records contiguously, loads T and V once for both heads,
//! and keeps `attention64::compact_head`'s operation order per head (global
//! 128-key tiles, rescale before PV, serial denominator, the same dot/AXPY FMA
//! trees, sink once at the end). With one position chunk the FP32 layout is
//! therefore bit-identical to the compact kernel, and Q16/Q8 records are
//! bit-identical to the compact kernel over their dequantized values. More
//! chunks split positions on tile boundaries and merge partial softmaxes, which
//! changes rounding only.
//!
//! Generated positions are stored in the same format as the prefix, in
//! group-major 128-element tail records `[K 0..64 | V 64..128]` (text keys are
//! identical within a GQA pair, so one key serves both heads). With FP32
//! storage the tail keeps the exact values; Q16/Q8 storage compresses each
//! generated position as it is appended, so long outputs do not stream an
//! FP32 tail that grows past the compressed prefix.
//!
//! Rotated storage (`Kv::Q8Rot`, `Kv::Q4Rot`) keeps every 32-element block of
//! a record, prefix and tail, as `H D x` (`super::rotation`: the temporal and
//! spatial key halves and the two value halves each with their own signs `D`)
//! and quantizes that. Decode rotates the queries instead of the records and
//! un-rotates each head's output once, so the kernels below run unchanged:
//! the output is bitwise the compact kernel over the dequantized rotated
//! values with the rotated query, followed by the inverse rotation, and it
//! differs from unrotated storage by rounding and quantization error only.
//! Q4 records (4-bit codes, two per byte) decode through the 8-bit loads.
use super::{
    Kv,
    rotation::{self, BLOCK, Block},
};
use crate::{
    config::ModelConfig,
    kernels::{self, Simd},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

mod codec;
mod decode;
#[cfg(target_arch = "x86_64")]
mod wide;

use codec::{bf16_f32, bf16_up, each_block, nibble, q4_block, q8_code, q8_scale, q16_code, q16_scale, zeroed_tail};
use decode::{
    F32Rec, PairKernel, Partial, Q4Rec, Q8Rec, Q16Rec, RowsKernel, Span, TreeTailKernel, TreeTailSpan, pair_entry,
};

/// Elements per (group, position) record and their offsets.
const RECORD: usize = 160;
const TEMPORAL: usize = 0;
const SPATIAL: [usize; 2] = [32, 64];
const VALUE: usize = 96;
/// Elements per (group, generated position) tail record: `[K 64 | V 64]`.
const TAIL_RECORD: usize = 128;
/// Q8 scales per record: one per 32-element chunk.
const Q8_SCALES: usize = RECORD / 32;
/// Online-softmax tile, identical to the compact decode kernel.
const TILE: usize = 128;
const MAX_GROUPS: usize = 8;
const MAX_CHUNKS: usize = 4;
/// Query rows of one verification step (the last token plus drafts).
pub(crate) const MAX_ROWS: usize = 8;
/// Rotation of the 32-element blocks of a prefix record, of a tail record
/// (both `[T | S.. | V_lo | V_hi]`), of a key head and of a value or output
/// head.
const RECORD_BLOCKS: [Block; RECORD / BLOCK] = [
    Block::Temporal,
    Block::Spatial,
    Block::Spatial,
    Block::ValueLow,
    Block::ValueHigh,
];
const TAIL_BLOCKS: [Block; TAIL_RECORD / BLOCK] = [Block::Temporal, Block::Spatial, Block::ValueLow, Block::ValueHigh];
const KEY_HALVES: [Block; 2] = [Block::Temporal, Block::Spatial];
const VALUE_HALVES: [Block; 2] = [Block::ValueLow, Block::ValueHigh];

/// The rotated half of [`SplitPrefix::in_storage_basis`]: the rotated
/// queries live in an `N`-element stack buffer, so decode steps still do not
/// allocate. Kept out of line so that callers on unrotated caches (every
/// prefill and the production formats' decode) do not reserve the buffer's
/// frame.
#[inline(never)]
fn rotated_basis<const N: usize>(q: &[f32], output: &mut [f32], decode: impl FnOnce(&[f32], &mut [f32])) {
    let mut buffer = [0.0_f32; N];
    let rotated = &mut buffer[..q.len()];
    rotated.copy_from_slice(q);
    each_block(rotated, &KEY_HALVES, rotation::rotate_query);
    decode(rotated, output);
    each_block(output, &VALUE_HALVES, rotation::unrotate);
}

#[derive(Debug)]
enum Records {
    F32(Vec<f32>),
    /// 8-bit codes, one BF16 scale per 32 elements (the codes are computed
    /// against the stored scale, so it is exact).
    Q8 {
        codes: Vec<i8>,
        scales: Vec<u16>,
    },
    /// 16-bit codes, one BF16 scale per 32 elements (prefix and tail).
    Q16 {
        codes: Vec<i16>,
        scales: Vec<u16>,
    },
    /// 4-bit codes in -7..=7, two per byte (element `2i` in the low nibble),
    /// one BF16 scale per 32 elements.
    Q4 {
        codes: Vec<u8>,
        scales: Vec<u16>,
    },
}

/// Element format of split records ([`Records`]' variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    F32,
    Q16,
    Q8,
    Q4,
}

/// How a split cache stores its records: the element format, and whether
/// every 32-element block is rotated first (`rotation`). Profiles use the
/// storages [`Storage::of`] names; the tests also seal the others (rotated
/// FP32 records, unrotated Q4) to isolate what rotation changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Storage {
    format: Format,
    rotated: bool,
}

impl Storage {
    /// The storage of a sealed `mode` (`None`: the compact cache is never
    /// sealed).
    fn of(mode: Kv) -> Option<Self> {
        let (format, rotated) = match mode {
            Kv::Compact => return None,
            Kv::F32Split => (Format::F32, false),
            Kv::Q16 => (Format::Q16, false),
            Kv::Q8 => (Format::Q8, false),
            Kv::Q8Rot => (Format::Q8, true),
            Kv::Q4Rot => (Format::Q4, true),
        };
        Some(Self { format, rotated })
    }
}

/// Sealed group-major prefix records and generated tail records for decode.
pub(crate) struct SplitPrefix {
    records: Records,
    prefix_len: usize,
    heads: usize,
    kv_heads: usize,
    /// Position chunks per group; 1 keeps the compact kernel's exact rounding.
    chunks: usize,
    /// Generated positions, `[group][tail_capacity]` records of
    /// [`TAIL_RECORD`] elements in the prefix's storage format.
    tail: Records,
    tail_capacity: usize,
    tail_len: usize,
    /// x86: the softmax uses the portable polynomial exp (the NEON kernels'
    /// exp) instead of the platform-exact one (see [`default_fast_exp`]).
    fast_exp: bool,
    /// Records hold rotated blocks: decode rotates queries and un-rotates
    /// outputs ([`SplitPrefix::in_storage_basis`]).
    rotated: bool,
}

/// Default decode exp: the polynomial one for 8-bit caches (and the rotated
/// 8- and 4-bit research caches) when the run allows fast exps
/// (`ExpMode::Fast`, i.e. fast mode: token agreement with FP32 and the
/// English gate unchanged, verification attention 3-10% faster), the
/// platform-exact one otherwise; `requested` (`Tuning::decode_fast_exp`)
/// overrides it.
pub(crate) fn default_fast_exp(mode: Kv, fast_exps: bool, requested: Option<bool>) -> bool {
    requested.unwrap_or(fast_exps && matches!(mode, Kv::Q8 | Kv::Q8Rot | Kv::Q4Rot))
}

/// Default position chunks: exact for FP32 records, split (rounding-level)
/// for coded ones; `requested` (`Tuning::split_chunks`, 1..=4) overrides it.
fn default_chunks(format: Format, requested: Option<usize>) -> usize {
    // Four chunks (32 tasks) measured ~13% faster attention than two on a
    // 16-thread 7950X at a 6.5k prefix; FP32 keeps the exact single scan.
    requested
        .filter(|n| (1..=MAX_CHUNKS).contains(n))
        .unwrap_or(match format {
            Format::F32 => 1,
            _ => 4,
        })
}

impl Records {
    fn bytes(&self) -> usize {
        match self {
            Records::F32(d) => d.capacity() * 4,
            Records::Q8 { codes, scales } => codes.capacity() + scales.capacity() * 2,
            Records::Q16 { codes, scales } => codes.capacity() * 2 + scales.capacity() * 2,
            Records::Q4 { codes, scales } => codes.capacity() + scales.capacity() * 2,
        }
    }

    /// Element `offset` of `record` (`width` elements per record), decoded to
    /// the FP32 value decode uses.
    fn value(&self, width: usize, record: usize, offset: usize) -> f32 {
        let at = record * width + offset;
        match self {
            Records::F32(d) => d[at],
            Records::Q8 { codes, scales } => codes[at] as f32 * bf16_f32(scales[at / 32]),
            Records::Q16 { codes, scales } => codes[at] as f32 * bf16_f32(scales[at / 32]),
            Records::Q4 { codes, scales } => nibble(codes[at / 2], at % 2) as f32 * bf16_f32(scales[at / 32]),
        }
    }

    /// Copies one `width`-element record from `src` to `dst` (`src != dst`).
    fn copy_record(&mut self, width: usize, src: usize, dst: usize) {
        debug_assert_ne!(src, dst);
        let blocks = width / 32;
        match self {
            Records::F32(d) => d.copy_within(src * width..(src + 1) * width, dst * width),
            Records::Q8 { codes, scales } => {
                codes.copy_within(src * width..(src + 1) * width, dst * width);
                scales.copy_within(src * blocks..(src + 1) * blocks, dst * blocks);
            }
            Records::Q16 { codes, scales } => {
                codes.copy_within(src * width..(src + 1) * width, dst * width);
                scales.copy_within(src * blocks..(src + 1) * blocks, dst * blocks);
            }
            Records::Q4 { codes, scales } => {
                let bytes = width / 2;
                codes.copy_within(src * bytes..(src + 1) * bytes, dst * bytes);
                scales.copy_within(src * blocks..(src + 1) * blocks, dst * blocks);
            }
        }
    }
}

thread_local! {
    static VERIFY_PARTS: std::cell::RefCell<Vec<Partial>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Unpacks set bit positions of `mask` in ascending order into `[0..count]`.
#[inline]
fn unpack_mask(mut mask: u8) -> ([u8; MAX_ROWS], usize) {
    let mut anc = [0_u8; MAX_ROWS];
    let mut count = 0;
    while mask != 0 {
        let bit = mask.trailing_zeros() as u8;
        anc[count] = bit;
        count += 1;
        mask &= mask - 1;
    }
    (anc, count)
}

impl SplitPrefix {
    /// Seals a compact prefix into `mode`'s record format; `chunks` overrides
    /// the position chunking of decode attention (`Tuning::split_chunks`).
    pub fn from_compact(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        mode: Kv,
        chunks: Option<usize>,
    ) -> Result<Self> {
        let storage = Storage::of(mode).context("the compact cache is never sealed")?;
        Self::seal(k, v, prefix_len, capacity, c, storage, chunks)
    }

    /// [`SplitPrefix::from_compact`] into any [`Storage`].
    fn seal(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        storage: Storage,
        chunks: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            c.head_dim == 64 && c.n_heads == 2 * c.n_kv_heads && c.n_kv_heads <= MAX_GROUPS,
            "split cache requires Falcon 64-wide paired GQA heads"
        );
        ensure!(
            prefix_len > 0 && capacity >= prefix_len,
            "invalid split-prefix capacity"
        );
        ensure!(
            prefix_len.checked_mul(c.query_dim()) == Some(k.len()),
            "split prefix key shape"
        );
        ensure!(
            prefix_len.checked_mul(c.kv_dim()) == Some(v.len()),
            "split prefix value shape"
        );
        let (heads, groups) = (c.n_heads, c.n_kv_heads);
        let gather = |record: usize, dst: &mut [f32; RECORD]| -> Result<()> {
            let (g, t) = (record / prefix_len, record % prefix_len);
            let a = (t * heads + 2 * g) * 64;
            let b = a + 64;
            ensure!(
                bytemuck::cast_slice::<f32, u32>(&k[a..a + 32]) == bytemuck::cast_slice::<f32, u32>(&k[b..b + 32]),
                "temporal keys differ inside GQA pair; refusing illegal sharing"
            );
            let value = (t * groups + g) * 64;
            dst[TEMPORAL..TEMPORAL + 32].copy_from_slice(&k[a..a + 32]);
            dst[SPATIAL[0]..SPATIAL[0] + 32].copy_from_slice(&k[a + 32..a + 64]);
            dst[SPATIAL[1]..SPATIAL[1] + 32].copy_from_slice(&k[b + 32..b + 64]);
            dst[VALUE..VALUE + 64].copy_from_slice(&v[value..value + 64]);
            ensure!(dst.iter().all(|x| x.is_finite()), "nonfinite or incomplete KV group");
            // The pair check above ran on the unrotated keys.
            if storage.rotated {
                each_block(dst, &RECORD_BLOCKS, rotation::rotate);
                ensure!(dst.iter().all(|x| x.is_finite()), "rotated KV group overflows");
            }
            Ok(())
        };
        let count = groups * prefix_len;
        const SEAL_CHUNK: usize = 256;
        let records = match storage.format {
            Format::F32 => {
                let mut data = vec![0.0_f32; count * RECORD];
                data.par_chunks_mut(RECORD).enumerate().try_for_each(|(record, dst)| {
                    let mut values = [0.0; RECORD];
                    gather(record, &mut values)?;
                    dst.copy_from_slice(&values);
                    Ok::<_, anyhow::Error>(())
                })?;
                Records::F32(data)
            }
            Format::Q8 => {
                let mut codes = vec![0_i8; count * RECORD];
                let mut scales = vec![0_u16; count * Q8_SCALES];
                #[cfg(target_arch = "x86_64")]
                let avx512 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avx512f");
                #[cfg(target_arch = "x86_64")]
                let avx2 = std::is_x86_feature_detected!("avx2");
                codes
                    .par_chunks_mut(SEAL_CHUNK * RECORD)
                    .zip(scales.par_chunks_mut(SEAL_CHUNK * Q8_SCALES))
                    .enumerate()
                    .try_for_each(|(chunk, (dst, chunk_scales))| {
                        let base = chunk * SEAL_CHUNK;
                        #[cfg(target_arch = "x86_64")]
                        if avx512 {
                            // SAFETY: AVX2 + AVX-512F detected above.
                            return unsafe {
                                seal_q8_chunk_avx512(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        } else if avx2 {
                            // SAFETY: AVX2 detected above.
                            return unsafe {
                                seal_q8_chunk_avx2(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        }
                        for (i, (rec_dst, record_scales)) in dst
                            .chunks_exact_mut(RECORD)
                            .zip(chunk_scales.chunks_exact_mut(Q8_SCALES))
                            .enumerate()
                        {
                            let mut values = [0.0; RECORD];
                            gather(base + i, &mut values)?;
                            for ((codes, values), scale_out) in rec_dst
                                .chunks_exact_mut(32)
                                .zip(values.chunks_exact(32))
                                .zip(record_scales.iter_mut())
                            {
                                let stored = bf16_up(q8_scale(values));
                                *scale_out = stored;
                                let scale = bf16_f32(stored);
                                for (code, &value) in codes.iter_mut().zip(values) {
                                    *code = q8_code(value, scale);
                                    ensure!((*code as f32 * scale).is_finite(), "Q8 KV conversion overflow");
                                }
                            }
                        }
                        Ok(())
                    })?;
                Records::Q8 { codes, scales }
            }
            Format::Q16 => {
                let mut codes = vec![0_i16; count * RECORD];
                let mut scales = vec![0_u16; count * Q8_SCALES];
                #[cfg(target_arch = "x86_64")]
                let avx512 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avx512f");
                #[cfg(target_arch = "x86_64")]
                let avx2 = std::is_x86_feature_detected!("avx2");
                codes
                    .par_chunks_mut(SEAL_CHUNK * RECORD)
                    .zip(scales.par_chunks_mut(SEAL_CHUNK * Q8_SCALES))
                    .enumerate()
                    .try_for_each(|(chunk, (dst, chunk_scales))| {
                        let base = chunk * SEAL_CHUNK;
                        #[cfg(target_arch = "x86_64")]
                        if avx512 {
                            // SAFETY: AVX2 + AVX-512F detected above.
                            return unsafe {
                                seal_q16_chunk_avx512(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        } else if avx2 {
                            // SAFETY: AVX2 detected above.
                            return unsafe {
                                seal_q16_chunk_avx2(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        }
                        for (i, (rec_dst, record_scales)) in dst
                            .chunks_exact_mut(RECORD)
                            .zip(chunk_scales.chunks_exact_mut(Q8_SCALES))
                            .enumerate()
                        {
                            let mut values = [0.0; RECORD];
                            gather(base + i, &mut values)?;
                            for ((codes, values), scale_out) in rec_dst
                                .chunks_exact_mut(32)
                                .zip(values.chunks_exact(32))
                                .zip(record_scales.iter_mut())
                            {
                                let stored = bf16_up(q16_scale(values));
                                *scale_out = stored;
                                let scale = bf16_f32(stored);
                                for (code, &value) in codes.iter_mut().zip(values) {
                                    *code = q16_code(value, scale);
                                    ensure!((*code as f32 * scale).is_finite(), "Q16 KV conversion overflow");
                                }
                            }
                        }
                        Ok(())
                    })?;
                Records::Q16 { codes, scales }
            }
            Format::Q4 => {
                let mut codes = vec![0_u8; count * RECORD / 2];
                let mut scales = vec![0_u16; count * Q8_SCALES];
                #[cfg(target_arch = "x86_64")]
                let avx512 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avx512f");
                #[cfg(target_arch = "x86_64")]
                let avx2 = std::is_x86_feature_detected!("avx2");
                codes
                    .par_chunks_mut(SEAL_CHUNK * RECORD / 2)
                    .zip(scales.par_chunks_mut(SEAL_CHUNK * Q8_SCALES))
                    .enumerate()
                    .try_for_each(|(chunk, (dst, chunk_scales))| {
                        let base = chunk * SEAL_CHUNK;
                        #[cfg(target_arch = "x86_64")]
                        if avx512 {
                            // SAFETY: AVX2 + AVX-512F detected above.
                            return unsafe {
                                seal_q4_chunk_avx512(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        } else if avx2 {
                            // SAFETY: AVX2 detected above.
                            return unsafe {
                                seal_q4_chunk_avx2(
                                    k,
                                    v,
                                    prefix_len,
                                    heads,
                                    groups,
                                    storage.rotated,
                                    base,
                                    dst,
                                    chunk_scales,
                                )
                            };
                        }
                        for (i, (rec_dst, record_scales)) in dst
                            .chunks_exact_mut(RECORD / 2)
                            .zip(chunk_scales.chunks_exact_mut(Q8_SCALES))
                            .enumerate()
                        {
                            let mut values = [0.0; RECORD];
                            gather(base + i, &mut values)?;
                            for ((codes, values), scale_out) in rec_dst
                                .chunks_exact_mut(16)
                                .zip(values.chunks_exact(32))
                                .zip(record_scales.iter_mut())
                            {
                                *scale_out = q4_block(values, codes);
                                // Codes are at most 7 in magnitude.
                                ensure!((7.0 * bf16_f32(*scale_out)).is_finite(), "Q4 KV conversion overflow");
                            }
                        }
                        Ok(())
                    })?;
                Records::Q4 { codes, scales }
            }
        };
        let tail_capacity = capacity - prefix_len;
        let tail_elements = (groups * tail_capacity)
            .checked_mul(TAIL_RECORD)
            .ok_or_else(|| anyhow::anyhow!("tail capacity overflow"))?;
        // Allocate zeroed storage without writing unused budget pages.
        let tail = match &records {
            Records::F32(_) => Records::F32(zeroed_tail(tail_elements)?),
            Records::Q8 { .. } => Records::Q8 {
                codes: zeroed_tail(tail_elements)?,
                scales: zeroed_tail(tail_elements / 32)?,
            },
            Records::Q16 { .. } => Records::Q16 {
                codes: zeroed_tail(tail_elements)?,
                scales: zeroed_tail(tail_elements / 32)?,
            },
            Records::Q4 { .. } => Records::Q4 {
                codes: zeroed_tail(tail_elements / 2)?,
                scales: zeroed_tail(tail_elements / 32)?,
            },
        };
        Ok(Self {
            records,
            prefix_len,
            heads,
            kv_heads: groups,
            chunks: default_chunks(storage.format, chunks),
            tail,
            tail_capacity,
            tail_len: 0,
            fast_exp: false,
            rotated: storage.rotated,
        })
    }

    /// Use the portable polynomial exp in decode attention (x86; NEON always
    /// does). Single-row and verification steps switch together, so rows stay
    /// bitwise the single-row steps.
    pub(crate) fn with_fast_exp(mut self, fast: bool) -> Self {
        self.fast_exp = fast;
        self
    }

    /// Appends generated positions. `k` and `v` are expanded
    /// `[rows][heads][64]`, identical within each GQA pair (text positions).
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        let width = self.heads * 64;
        assert!(k.len() == v.len() && k.len().is_multiple_of(width), "tail row shape");
        let mut key = [0.0_f32; MAX_GROUPS * 64];
        let mut value = [0.0_f32; MAX_GROUPS * 64];
        let unique = self.kv_heads * 64;
        for (k, v) in k.chunks_exact(width).zip(v.chunks_exact(width)) {
            for g in 0..self.kv_heads {
                let pair = 2 * g * 64;
                debug_assert!(
                    (0..64).all(|d| k[pair + d].to_bits() == k[pair + 64 + d].to_bits()
                        && v[pair + d].to_bits() == v[pair + 64 + d].to_bits()),
                    "split tail requires identical duplicated heads"
                );
                key[g * 64..(g + 1) * 64].copy_from_slice(&k[pair..pair + 64]);
                value[g * 64..(g + 1) * 64].copy_from_slice(&v[pair..pair + 64]);
            }
            self.push_unique(&key[..unique], &value[..unique]);
        }
    }

    /// Appends one generated position given one key and one value per group
    /// (`[groups][64]` each), encoded in the prefix's storage format (and
    /// rotated like it). A non-finite input keeps a non-finite decoded value
    /// (NaN for any Q16, Q8 or Q4 block that holds one; rotation first spreads
    /// it over its block), so it still reaches the logits.
    fn push_unique(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.kv_heads * 64);
        assert_eq!(v.len(), k.len());
        assert!(self.tail_len < self.tail_capacity, "split tail capacity");
        #[cfg(target_arch = "x86_64")]
        {
            let avx512 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avx512f");
            let avx2 = std::is_x86_feature_detected!("avx2");
            match &mut self.tail {
                Records::Q8 { codes, scales } if avx512 => {
                    // SAFETY: AVX2 + AVX-512F detected above.
                    unsafe {
                        push_unique_q8_avx512(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                Records::Q8 { codes, scales } if avx2 => {
                    // SAFETY: AVX2 detected above.
                    unsafe {
                        push_unique_q8_avx2(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                Records::Q16 { codes, scales } if avx512 => {
                    // SAFETY: AVX2 + AVX-512F detected above.
                    unsafe {
                        push_unique_q16_avx512(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                Records::Q16 { codes, scales } if avx2 => {
                    // SAFETY: AVX2 detected above.
                    unsafe {
                        push_unique_q16_avx2(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                Records::Q4 { codes, scales } if avx512 => {
                    // SAFETY: AVX2 + AVX-512F detected above.
                    unsafe {
                        push_unique_q4_avx512(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                Records::Q4 { codes, scales } if avx2 => {
                    // SAFETY: AVX2 detected above.
                    unsafe {
                        push_unique_q4_avx2(
                            k,
                            v,
                            self.kv_heads,
                            self.tail_capacity,
                            self.tail_len,
                            self.rotated,
                            codes,
                            scales,
                        );
                    }
                    self.tail_len += 1;
                    return;
                }
                _ => {}
            }
        }
        for g in 0..self.kv_heads {
            let mut values = [0.0_f32; TAIL_RECORD];
            values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
            values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
            if self.rotated {
                each_block(&mut values, &TAIL_BLOCKS, rotation::rotate);
            }
            let record = g * self.tail_capacity + self.tail_len;
            let at = record * TAIL_RECORD;
            match &mut self.tail {
                Records::F32(d) => d[at..at + TAIL_RECORD].copy_from_slice(&values),
                Records::Q16 { codes, scales } => {
                    let blocks = TAIL_RECORD / 32;
                    for (block, values) in values.chunks_exact(32).enumerate() {
                        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
                            q16_scale(values)
                        } else {
                            f32::NAN
                        });
                        scales[record * blocks + block] = stored;
                        let scale = bf16_f32(stored);
                        let codes = &mut codes[at + 32 * block..at + 32 * (block + 1)];
                        for (code, &value) in codes.iter_mut().zip(values) {
                            *code = q16_code(value, scale);
                        }
                    }
                }
                Records::Q8 { codes, scales } => {
                    let blocks = TAIL_RECORD / 32;
                    for (block, values) in values.chunks_exact(32).enumerate() {
                        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
                            q8_scale(values)
                        } else {
                            f32::NAN
                        });
                        scales[record * blocks + block] = stored;
                        let scale = bf16_f32(stored);
                        let codes = &mut codes[at + 32 * block..at + 32 * (block + 1)];
                        for (code, &value) in codes.iter_mut().zip(values) {
                            *code = q8_code(value, scale);
                        }
                    }
                }
                Records::Q4 { codes, scales } => {
                    let blocks = TAIL_RECORD / 32;
                    for (block, values) in values.chunks_exact(32).enumerate() {
                        let codes = &mut codes[at / 2 + 16 * block..at / 2 + 16 * (block + 1)];
                        scales[record * blocks + block] = q4_block(values, codes);
                    }
                }
            }
        }
        self.tail_len += 1;
    }

    #[cfg(test)]
    fn with_chunks(mut self, chunks: usize) -> Self {
        assert!((1..=MAX_CHUNKS).contains(&chunks));
        self.chunks = chunks;
        self
    }

    /// Allocated prefix and tail record bytes, including unused capacity.
    pub fn bytes(&self) -> usize {
        self.records.bytes() + self.tail.bytes()
    }

    /// Record element `offset` of `record`, as the FP32 value decode uses.
    fn value(&self, record: usize, offset: usize) -> f32 {
        self.records.value(RECORD, record, offset)
    }

    /// Element `offset` of the tail record of `group` at generated position
    /// `index`.
    fn tail_value(&self, group: usize, index: usize, offset: usize) -> f32 {
        self.tail.value(TAIL_RECORD, group * self.tail_capacity + index, offset)
    }

    /// The compact `[t][heads][64]` keys and `[t][groups][64]` values that the
    /// stored records decode to (the exactness oracle for lossy storage). For
    /// rotated storage they are in the rotated basis, which decode pairs with
    /// rotated queries.
    #[cfg(test)]
    fn dequantized_compact(&self) -> (Vec<f32>, Vec<f32>) {
        let (p, groups) = (self.prefix_len, self.kv_heads);
        let mut k = vec![0.0; p * self.heads * 64];
        let mut v = vec![0.0; p * groups * 64];
        for g in 0..groups {
            for t in 0..p {
                let record = g * p + t;
                for (pair, spatial) in SPATIAL.iter().enumerate() {
                    let base = (t * self.heads + 2 * g + pair) * 64;
                    for d in 0..32 {
                        k[base + d] = self.value(record, TEMPORAL + d);
                        k[base + 32 + d] = self.value(record, spatial + d);
                    }
                }
                for d in 0..64 {
                    v[(t * groups + g) * 64 + d] = self.value(record, VALUE + d);
                }
            }
        }
        (k, v)
    }

    /// Decodes one query per head against the sealed prefix and appended tail.
    /// `q` and `output` hold 64 values per head; `sinks` holds one per head.
    /// `total_len` must equal the prefix length plus the appended tail length.
    pub fn attention_decode(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        assert_eq!(q.len(), self.heads * 64);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), self.heads);
        assert_eq!(total_len, self.prefix_len + self.tail_len);
        self.in_storage_basis::<{ MAX_GROUPS * 128 }>(q, output, |q, output| {
            self.decode_stored(q, total_len, sinks, output, simd)
        });
    }

    /// Runs `decode` on the queries in the basis the records are stored in
    /// and leaves its output in the model's: directly for unrotated storage;
    /// for rotated storage every head's query halves are rotated first
    /// (`rotation::rotate_query`, so their dots with the stored keys are the
    /// original ones) and its output halves un-rotated after
    /// (`rotation::unrotate`).
    fn in_storage_basis<const N: usize>(&self, q: &[f32], output: &mut [f32], decode: impl FnOnce(&[f32], &mut [f32])) {
        if !self.rotated {
            return decode(q, output);
        }
        rotated_basis::<N>(q, output, decode);
    }

    /// [`SplitPrefix::attention_decode`] in the records' basis.
    fn decode_stored(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        let selected = simd.resolved();
        #[cfg(target_arch = "x86_64")]
        if selected != Simd::Scalar && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            self.attention_pairs(q, total_len, sinks, output, kernels::wide_rows(simd));
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if selected == Simd::Neon {
            self.attention_pairs(q, total_len, sinks, output, false);
            return;
        }
        self.attention_generic(q, total_len, sinks, output, selected);
    }

    /// Portable path: one task per query head through the backend's dot/AXPY,
    /// in the compact kernel's order (bit-identical to it for FP32 records).
    fn attention_generic(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], selected: Simd) {
        let dot = kernels::dot_kernel(selected);
        let axpy = kernels::axpy_kernel(selected);
        output.par_chunks_mut(64).enumerate().for_each(|(h, out)| {
            let group = h / 2;
            let query = &q[h * 64..(h + 1) * 64];
            let mut max = f32::NEG_INFINITY;
            let mut denominator = 0.0_f32;
            let mut logits = [0.0_f32; TILE];
            let mut key = [0.0_f32; 64];
            let mut value = [0.0_f32; 64];
            out.fill(0.0);
            for start in (0..total_len).step_by(TILE) {
                let len = (total_len - start).min(TILE);
                let mut block_max = f32::NEG_INFINITY;
                for (j, logit) in logits[..len].iter_mut().enumerate() {
                    let t = start + j;
                    if t < self.prefix_len {
                        let record = group * self.prefix_len + t;
                        for d in 0..32 {
                            key[d] = self.value(record, TEMPORAL + d);
                            key[32 + d] = self.value(record, SPATIAL[h % 2] + d);
                        }
                    } else {
                        for (d, x) in key.iter_mut().enumerate() {
                            *x = self.tail_value(group, t - self.prefix_len, d);
                        }
                    }
                    *logit = dot(query, &key) * 0.125;
                    block_max = block_max.max(*logit);
                }
                let new_max = max.max(block_max);
                let scale = if max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max - new_max).exp()
                };
                for x in out.iter_mut() {
                    *x *= scale;
                }
                denominator *= scale;
                for (j, logit) in logits[..len].iter().enumerate() {
                    let probability = (*logit - new_max).exp();
                    denominator += probability;
                    let t = start + j;
                    if t < self.prefix_len {
                        let record = group * self.prefix_len + t;
                        for (d, x) in value.iter_mut().enumerate() {
                            *x = self.value(record, VALUE + d);
                        }
                    } else {
                        for (d, x) in value.iter_mut().enumerate() {
                            *x = self.tail_value(group, t - self.prefix_len, 64 + d);
                        }
                    }
                    axpy(probability, &value, out);
                }
                max = new_max;
            }
            // Same tile order and sink policy as the reference. The sink occurs
            // once after the combined image+tail scan, not once per segment.
            let lse = max + denominator.ln();
            let sink = 1.0 / (1.0 + (sinks[h] - lse).exp());
            for y in out {
                *y = (*y / denominator) * sink;
            }
        });
    }

    /// Vector path (AVX2 or NEON): one task per (KV group, position chunk)
    /// serving both heads.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn attention_pairs(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], wide: bool) {
        let groups = self.kv_heads;
        let tiles = total_len.div_ceil(TILE);
        let chunks = self.chunks.clamp(1, MAX_CHUNKS).min(tiles);
        let tiles_per_chunk = tiles.div_ceil(chunks);
        let mut parts = [Partial::EMPTY; MAX_GROUPS * MAX_CHUNKS];
        let shared = crate::team::SharedMut::new(&mut parts[..groups * chunks]);
        crate::team::for_each(groups * chunks, |index| {
            // SAFETY: each task owns one disjoint element of `parts`.
            let part = unsafe { &mut shared.slice(index, 1)[0] };
            let (g, chunk) = (index / chunks, index % chunks);
            let start = (chunk * tiles_per_chunk * TILE).min(total_len);
            let end = ((chunk + 1) * tiles_per_chunk * TILE).min(total_len);
            let span = Span {
                prefix_len: self.prefix_len,
                group: g,
                tail_base: g * self.tail_capacity,
                start,
                end,
                q0: &q[2 * g * 64..(2 * g + 1) * 64],
                q1: &q[(2 * g + 1) * 64..(2 * g + 2) * 64],
            };
            // SAFETY: the native vector ISA was checked by the caller; `Span`
            // and the record stores were shape-checked at construction and entry.
            unsafe {
                match (&self.records, &self.tail) {
                    (Records::F32(d), Records::F32(t)) => pair_entry(
                        &F32Rec::<RECORD>(d),
                        &F32Rec::<TAIL_RECORD>(t),
                        &span,
                        part,
                        self.fast_exp,
                        wide,
                    ),
                    (
                        Records::Q8 { codes, scales },
                        Records::Q8 {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                    ) => pair_entry(
                        &Q8Rec::<RECORD> { codes, scales },
                        &Q8Rec::<TAIL_RECORD> {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                        &span,
                        part,
                        self.fast_exp,
                        wide,
                    ),
                    (
                        Records::Q16 { codes, scales },
                        Records::Q16 {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                    ) => pair_entry(
                        &Q16Rec::<RECORD> { codes, scales },
                        &Q16Rec::<TAIL_RECORD> {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                        &span,
                        part,
                        self.fast_exp,
                        wide,
                    ),
                    (
                        Records::Q4 { codes, scales },
                        Records::Q4 {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                    ) => pair_entry(
                        &Q4Rec::<RECORD> { codes, scales },
                        &Q4Rec::<TAIL_RECORD> {
                            codes: tail_codes,
                            scales: tail_scales,
                        },
                        &span,
                        part,
                        self.fast_exp,
                        wide,
                    ),
                    _ => unreachable!("tail storage matches the prefix"),
                }
            }
        });
        self.merge(&parts[..groups * chunks], chunks, sinks, output);
    }

    /// Final softmax normalization of every head from its group's position
    /// chunks (`parts[g * chunks + chunk]`), then the sink.
    fn merge(&self, parts: &[Partial], chunks: usize, sinks: &[f32], output: &mut [f32]) {
        let groups = self.kv_heads;
        for g in 0..groups {
            let group_parts = &parts[g * chunks..(g + 1) * chunks];
            for pair in 0..2 {
                let h = 2 * g + pair;
                let out = &mut output[h * 64..(h + 1) * 64];
                let (max, denominator) = if chunks == 1 {
                    // Exactly the single-scan state; no merge arithmetic.
                    let part = &group_parts[0];
                    out.copy_from_slice(&part.out[pair]);
                    (part.max[pair], part.denominator[pair])
                } else {
                    let max = group_parts
                        .iter()
                        .map(|p| p.max[pair])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut denominator = 0.0_f32;
                    out.fill(0.0);
                    for part in group_parts {
                        if part.max[pair] == f32::NEG_INFINITY {
                            continue;
                        }
                        let factor = (part.max[pair] - max).exp();
                        denominator = part.denominator[pair].mul_add(factor, denominator);
                        for (y, x) in out.iter_mut().zip(&part.out[pair]) {
                            *y = x.mul_add(factor, *y);
                        }
                    }
                    (max, denominator)
                };
                let lse = max + denominator.ln();
                let sink = 1.0 / (1.0 + (sinks[h] - lse).exp());
                for y in out {
                    *y = (*y / denominator) * sink;
                }
            }
        }
    }

    /// Record stores of this cache, passed to `kernel` with their concrete types.
    ///
    /// # Safety
    /// The kernel's own requirements (native vector ISA, span bounds).
    unsafe fn dispatch(&self, kernel: &mut impl PairKernel) {
        unsafe {
            match (&self.records, &self.tail) {
                (Records::F32(d), Records::F32(t)) => kernel.run(&F32Rec::<RECORD>(d), &F32Rec::<TAIL_RECORD>(t)),
                (Records::Q8 { codes, scales }, Records::Q8 { codes: tc, scales: ts }) => kernel.run(
                    &Q8Rec::<RECORD> { codes, scales },
                    &Q8Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                ),
                (Records::Q16 { codes, scales }, Records::Q16 { codes: tc, scales: ts }) => kernel.run(
                    &Q16Rec::<RECORD> { codes, scales },
                    &Q16Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                ),
                (Records::Q4 { codes, scales }, Records::Q4 { codes: tc, scales: ts }) => kernel.run(
                    &Q4Rec::<RECORD> { codes, scales },
                    &Q4Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                ),
                _ => unreachable!("tail storage matches the prefix"),
            }
        }
    }

    /// Generated positions currently stored.
    pub fn tail_len(&self) -> usize {
        self.tail_len
    }

    /// Forget generated positions past `tail_len` (rejected draft tokens).
    pub fn truncate_tail(&mut self, tail_len: usize) {
        assert!(tail_len <= self.tail_len, "cannot grow the tail by truncation");
        self.tail_len = tail_len;
    }

    /// Compacts accepted tree-speculation nodes starting at `base_tail_len`:
    /// `keep` lists strictly increasing offsets within `0..(self.tail_len - base_tail_len)`
    /// whose tail records are moved to `base_tail_len..base_tail_len + keep.len()`.
    pub fn compact_tail(&mut self, base_tail_len: usize, keep: &[usize]) {
        assert!(base_tail_len <= self.tail_len, "compact base past tail_len");
        let span = self.tail_len - base_tail_len;
        let mut prev = None;
        for &offset in keep {
            assert!(offset < span, "compact offset out of range");
            if let Some(p) = prev {
                assert!(offset > p, "compact offsets must be strictly increasing");
            }
            prev = Some(offset);
        }
        for g in 0..self.kv_heads {
            let group_base = g * self.tail_capacity + base_tail_len;
            for (dst_off, &src_off) in keep.iter().enumerate() {
                if dst_off != src_off {
                    self.tail
                        .copy_record(TAIL_RECORD, group_base + src_off, group_base + dst_off);
                }
            }
        }
        self.tail_len = base_tail_len + keep.len();
    }

    /// [`SplitPrefix::attention_decode`] over a speculative draft tree stored
    /// in the last `rows` cached positions: row `r` attends to all positions
    /// before the tree (`0..total - rows`) plus the ancestor tree nodes whose
    /// bits are set in `masks[r]` (in ascending node-index order). Every row's
    /// output is bitwise identical to single-row decode along its ancestor path.
    pub fn attention_decode_tree(
        &self,
        q: &[f32],
        rows: usize,
        masks: &[u8],
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let width = self.heads * 64;
        assert!((1..=MAX_ROWS).contains(&rows) && rows <= self.tail_len.max(1));
        assert_eq!(masks.len(), rows);
        assert_eq!(q.len(), rows * width);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), self.heads);
        let valid_bits = if rows == 8 { u8::MAX } else { (1_u8 << rows) - 1 };
        for (r, &m) in masks.iter().enumerate() {
            assert!(
                (m & !valid_bits) == 0 && ((m >> r) & 1) != 0,
                "invalid tree mask {m:#x} for row {r} of {rows}"
            );
        }
        self.in_storage_basis::<{ MAX_ROWS * MAX_GROUPS * 128 }>(q, output, |q, output| {
            self.tree_stored(q, rows, masks, sinks, output, simd)
        });
    }

    /// [`SplitPrefix::attention_decode_tree`] in the records' basis.
    fn tree_stored(&self, q: &[f32], rows: usize, masks: &[u8], sinks: &[f32], output: &mut [f32], simd: Simd) {
        let width = self.heads * 64;
        let last = self.prefix_len + self.tail_len;
        if rows == 1 {
            self.decode_stored(q, last, sinks, output, simd);
            return;
        }
        // When the draft tree happens to be a linear chain, use the shared
        // multi-row path directly without per-row tree-tail work.
        let linear_chain = masks
            .iter()
            .enumerate()
            .all(|(r, &m)| m == ((1_u16 << (r + 1)) - 1) as u8);
        if linear_chain {
            self.rows_stored(q, rows, sinks, output, simd);
            return;
        }
        let selected = simd.resolved();
        #[cfg(target_arch = "x86_64")]
        if selected != Simd::Scalar && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            self.attention_pairs_tree(q, rows, masks, last, sinks, output, kernels::wide_rows(simd));
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if selected == Simd::Neon {
            self.attention_pairs_tree(q, rows, masks, last, sinks, output, false);
            return;
        }
        let base = last - rows;
        for (r, &mask) in masks.iter().enumerate() {
            let (ancestors, depth_plus_1) = unpack_mask(mask);
            self.attention_generic_tree(
                &q[r * width..(r + 1) * width],
                base,
                &ancestors[..depth_plus_1],
                sinks,
                &mut output[r * width..(r + 1) * width],
                selected,
            );
        }
    }

    /// Generic/scalar fallback for one tree row: bitwise identical to
    /// [`SplitPrefix::attention_generic`] over `0..base` followed by
    /// `base + ancestors[..]`.
    fn attention_generic_tree(
        &self,
        q: &[f32],
        base: usize,
        ancestors: &[u8],
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let total_len = base + ancestors.len();
        let dot = kernels::dot_kernel(simd);
        let axpy = kernels::axpy_kernel(simd);
        let scale = (64_f32).sqrt().recip();
        let phys_key = |logical: usize| {
            if logical < base {
                logical
            } else {
                base + ancestors[logical - base] as usize
            }
        };
        output.par_chunks_mut(64).enumerate().for_each(|(h, out)| {
            let qh = &q[h * 64..(h + 1) * 64];
            let group = h / 2;
            let spatial = SPATIAL[h % 2];
            out.fill(0.0);
            let mut max = f32::NEG_INFINITY;
            let mut denominator = 0.0_f32;
            let mut logits = [0.0_f32; TILE];
            let mut key = [0.0_f32; 64];
            let mut value = [0.0_f32; 64];
            for start in (0..total_len).step_by(TILE) {
                let len = (total_len - start).min(TILE);
                let mut block_max = f32::NEG_INFINITY;
                for (j, logit) in logits[..len].iter_mut().enumerate() {
                    let t = phys_key(start + j);
                    if t < self.prefix_len {
                        let record = group * self.prefix_len + t;
                        for d in 0..32 {
                            key[d] = self.value(record, TEMPORAL + d);
                            key[32 + d] = self.value(record, spatial + d);
                        }
                    } else {
                        for (d, x) in key.iter_mut().enumerate() {
                            *x = self.tail_value(group, t - self.prefix_len, d);
                        }
                    }
                    *logit = dot(qh, &key) * scale;
                    block_max = block_max.max(*logit);
                }
                let new_max = max.max(block_max);
                let scale = if max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max - new_max).exp()
                };
                for x in out.iter_mut() {
                    *x *= scale;
                }
                denominator *= scale;
                for (j, logit) in logits[..len].iter().enumerate() {
                    let probability = (*logit - new_max).exp();
                    denominator += probability;
                    let t = phys_key(start + j);
                    if t < self.prefix_len {
                        let record = group * self.prefix_len + t;
                        for (d, x) in value.iter_mut().enumerate() {
                            *x = self.value(record, VALUE + d);
                        }
                    } else {
                        for (d, x) in value.iter_mut().enumerate() {
                            *x = self.tail_value(group, t - self.prefix_len, 64 + d);
                        }
                    }
                    axpy(probability, &value, out);
                }
                max = new_max;
            }
            let lse = max + denominator.ln();
            let sink = 1.0 / (1.0 + (sinks[h] - lse).exp());
            for y in out {
                *y = (*y / denominator) * sink;
            }
        });
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[allow(clippy::needless_range_loop)]
    fn attention_pairs_tree(
        &self,
        q: &[f32],
        rows: usize,
        masks: &[u8],
        last: usize,
        sinks: &[f32],
        output: &mut [f32],
        wide: bool,
    ) {
        let width = self.heads * 64;
        let groups = self.kv_heads;
        let base = last - rows;
        let shared_tile_end = (base / TILE) * TILE;
        let mut ancestors = [[0_u8; MAX_ROWS]; MAX_ROWS];
        let mut totals = [0_usize; MAX_ROWS];
        for (r, &mask) in masks.iter().enumerate() {
            let (anc, count) = unpack_mask(mask);
            ancestors[r] = anc;
            totals[r] = base + count;
        }
        let partition = |total: usize| {
            let tiles = total.div_ceil(TILE);
            let chunks = self.chunks.clamp(1, MAX_CHUNKS).min(tiles);
            (chunks, tiles.div_ceil(chunks))
        };
        let mut assigned = [false; MAX_ROWS];
        VERIFY_PARTS.with(|cell| {
            let mut parts_buf = cell.borrow_mut();
            for first in 0..rows {
                if assigned[first] {
                    continue;
                }
                let key = partition(totals[first]);
                let (chunks, per_chunk) = key;
                let mut members = [0_usize; MAX_ROWS];
                let mut n = 0;
                for r in first..rows {
                    if !assigned[r] && partition(totals[r]) == key {
                        assigned[r] = true;
                        members[n] = r;
                        n += 1;
                    }
                }
                let needed = n * groups * chunks;
                if parts_buf.len() < needed {
                    parts_buf.resize(needed, Partial::EMPTY);
                }
                let parts = &mut parts_buf[..needed];
                let shared = crate::team::SharedMut::new(parts);
                crate::team::for_each(groups * chunks, |index| {
                    let (g, chunk) = (index / chunks, index % chunks);
                    let chunk_start = chunk * per_chunk * TILE;
                    let chunk_limit = (chunk + 1) * per_chunk * TILE;
                    let full_end = chunk_limit.min(shared_tile_end);
                    let mut local = [Partial::EMPTY; MAX_ROWS];
                    // 1. All full shared tiles strictly before `base` run in lockstep
                    // through `pair_rows` / `pair_rows_wide`.
                    if chunk_start < full_end {
                        let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                            let r = members[i.min(n - 1)];
                            let qbase = r * width;
                            Span {
                                prefix_len: self.prefix_len,
                                group: g,
                                tail_base: g * self.tail_capacity,
                                start: chunk_start,
                                end: full_end,
                                q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                            }
                        });
                        // SAFETY: native vector ISA checked by caller; spans lie inside
                        // the shape-checked stores.
                        unsafe {
                            self.dispatch(&mut RowsKernel {
                                spans: &spans[..n],
                                parts: &mut local[..n],
                                fast_exp: self.fast_exp,
                                wide,
                            })
                        };
                    }
                    // 2. Any remaining tile(s) touching `base` or the tree nodes continue
                    // each row's exact online-softmax state over its ancestor sequence.
                    let rem_start = chunk_start.max(full_end);
                    let any_rem = (0..n).any(|i| chunk_limit.min(totals[members[i]]) > rem_start);
                    if any_rem {
                        let trees: [TreeTailSpan<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                            let r = members[i.min(n - 1)];
                            let row_end = chunk_limit.min(totals[r]);
                            let qbase = r * width;
                            TreeTailSpan {
                                span: Span {
                                    prefix_len: self.prefix_len,
                                    group: g,
                                    tail_base: g * self.tail_capacity,
                                    start: rem_start.min(row_end),
                                    end: row_end,
                                    q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                    q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                                },
                                base,
                                ancestors: ancestors[r],
                            }
                        });
                        // SAFETY: native vector ISA checked by caller; mapped keys lie
                        // inside the shape-checked stores.
                        unsafe {
                            self.dispatch(&mut TreeTailKernel {
                                trees: &trees[..n],
                                parts: &mut local[..n],
                                fast_exp: self.fast_exp,
                                wide,
                            })
                        };
                    }
                    for (i, part) in local[..n].iter().enumerate() {
                        // SAFETY: element (i, g, chunk) belongs to this task alone.
                        unsafe { shared.slice((i * groups + g) * chunks + chunk, 1)[0] = *part };
                    }
                });
                for (i, &r) in members[..n].iter().enumerate() {
                    self.merge(
                        &parts[i * groups * chunks..(i + 1) * groups * chunks],
                        chunks,
                        sinks,
                        &mut output[r * width..(r + 1) * width],
                    );
                }
            }
        });
    }

    /// [`SplitPrefix::attention_decode`] with the last `rows` cached
    /// positions as queries: row `r` sees the first `total - rows + 1 + r`
    /// positions (causal verification of drafted tokens in one step). Every
    /// row's output is bitwise its single-row result at that length; rows
    /// that share a position partition scan each record once.
    pub fn attention_decode_rows(&self, q: &[f32], rows: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        let width = self.heads * 64;
        assert!((1..=MAX_ROWS).contains(&rows) && rows <= self.tail_len.max(1));
        assert_eq!(q.len(), rows * width);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), self.heads);
        self.in_storage_basis::<{ MAX_ROWS * MAX_GROUPS * 128 }>(q, output, |q, output| {
            self.rows_stored(q, rows, sinks, output, simd)
        });
    }

    /// [`SplitPrefix::attention_decode_rows`] in the records' basis.
    fn rows_stored(&self, q: &[f32], rows: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        let width = self.heads * 64;
        let last = self.prefix_len + self.tail_len;
        if rows == 1 {
            self.decode_stored(q, last, sinks, output, simd);
            return;
        }
        let selected = simd.resolved();
        #[cfg(target_arch = "x86_64")]
        if selected != Simd::Scalar && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            self.attention_pairs_rows(q, rows, last, sinks, output, kernels::wide_rows(simd));
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if selected == Simd::Neon {
            self.attention_pairs_rows(q, rows, last, sinks, output, false);
            return;
        }
        for r in 0..rows {
            self.attention_generic(
                &q[r * width..(r + 1) * width],
                last + 1 + r - rows,
                sinks,
                &mut output[r * width..(r + 1) * width],
                selected,
            );
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[allow(clippy::needless_range_loop)] // rows are grouped by index into fixed-size arrays
    fn attention_pairs_rows(&self, q: &[f32], rows: usize, last: usize, sinks: &[f32], output: &mut [f32], wide: bool) {
        let width = self.heads * 64;
        let groups = self.kv_heads;
        // The position partition `attention_pairs` uses at each length.
        let partition = |total: usize| {
            let tiles = total.div_ceil(TILE);
            let chunks = self.chunks.clamp(1, MAX_CHUNKS).min(tiles);
            (chunks, tiles.div_ceil(chunks))
        };
        let total = |r: usize| last + 1 + r - rows;
        let mut assigned = [false; MAX_ROWS];
        VERIFY_PARTS.with(|cell| {
            let mut parts_buf = cell.borrow_mut();
            for first in 0..rows {
                if assigned[first] {
                    continue;
                }
                let key = partition(total(first));
                let (chunks, per_chunk) = key;
                let mut members = [0_usize; MAX_ROWS];
                let mut n = 0;
                for r in first..rows {
                    if !assigned[r] && partition(total(r)) == key {
                        assigned[r] = true;
                        members[n] = r;
                        n += 1;
                    }
                }
                let needed = n * groups * chunks;
                if parts_buf.len() < needed {
                    parts_buf.resize(needed, Partial::EMPTY);
                }
                let parts = &mut parts_buf[..needed];
                let shared = crate::team::SharedMut::new(parts);
                crate::team::for_each(groups * chunks, |index| {
                    let (g, chunk) = (index / chunks, index % chunks);
                    let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                        let r = members[i.min(n - 1)];
                        let t = total(r);
                        let base = r * width;
                        Span {
                            prefix_len: self.prefix_len,
                            group: g,
                            tail_base: g * self.tail_capacity,
                            start: (chunk * per_chunk * TILE).min(t),
                            end: ((chunk + 1) * per_chunk * TILE).min(t),
                            q0: &q[base + 2 * g * 64..base + (2 * g + 1) * 64],
                            q1: &q[base + (2 * g + 1) * 64..base + (2 * g + 2) * 64],
                        }
                    });
                    let mut local = [Partial::EMPTY; MAX_ROWS];
                    // SAFETY: the native vector ISA was checked by the caller; spans
                    // lie inside the shape-checked stores.
                    unsafe {
                        self.dispatch(&mut RowsKernel {
                            spans: &spans[..n],
                            parts: &mut local[..n],
                            fast_exp: self.fast_exp,
                            wide,
                        })
                    };
                    for (i, part) in local[..n].iter().enumerate() {
                        // SAFETY: element (i, g, chunk) belongs to this task alone.
                        unsafe { shared.slice((i * groups + g) * chunks + chunk, 1)[0] = *part };
                    }
                });
                for (i, &r) in members[..n].iter().enumerate() {
                    self.merge(
                        &parts[i * groups * chunks..(i + 1) * groups * chunks],
                        chunks,
                        sinks,
                        &mut output[r * width..(r + 1) * width],
                    );
                }
            }
        });
    }

    /// Decodes one query per active page across `1..=MAX_ROWS` independent
    /// split caches in a single `team::for_each` dispatch, eliminating
    /// `rows - 1` barriers per layer and balancing heterogeneous page lengths
    /// across threads. Every row's output is bitwise identical to calling
    /// [`SplitPrefix::attention_decode`] on that cache alone.
    pub fn attention_decode_batch(
        caches: &[&SplitPrefix],
        q: &[f32],
        total_lens: &[usize],
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let rows = caches.len();
        assert!((1..=MAX_ROWS).contains(&rows) && total_lens.len() == rows);
        let first = caches[0];
        let width = first.heads * 64;
        assert_eq!(q.len(), rows * width);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), first.heads);
        let uniform = caches
            .iter()
            .all(|c| c.heads == first.heads && c.kv_heads == first.kv_heads && c.rotated == first.rotated);
        let selected = simd.resolved();
        #[cfg(target_arch = "x86_64")]
        let vector =
            selected != Simd::Scalar && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(target_arch = "aarch64")]
        let vector = selected == Simd::Neon;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let vector = false;
        if rows == 1 || !uniform || !vector {
            for r in 0..rows {
                caches[r].attention_decode(
                    &q[r * width..(r + 1) * width],
                    total_lens[r],
                    sinks,
                    &mut output[r * width..(r + 1) * width],
                    simd,
                );
            }
            return;
        }
        for r in 0..rows {
            assert_eq!(total_lens[r], caches[r].prefix_len + caches[r].tail_len);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            first.in_storage_basis::<{ MAX_ROWS * MAX_GROUPS * 128 }>(q, output, |q, output| {
                let groups = first.kv_heads;
                let mut row_chunks = [0_usize; MAX_ROWS];
                let mut row_tpc = [0_usize; MAX_ROWS];
                let mut row_offsets = [0_usize; MAX_ROWS];
                let mut total_tasks = 0_usize;
                for r in 0..rows {
                    let tiles = total_lens[r].div_ceil(TILE);
                    let chunks = caches[r].chunks.clamp(1, MAX_CHUNKS).min(tiles);
                    row_chunks[r] = chunks;
                    row_tpc[r] = tiles.div_ceil(chunks);
                    row_offsets[r] = total_tasks;
                    total_tasks += groups * chunks;
                }
                VERIFY_PARTS.with(|cell| {
                    let mut parts_buf = cell.borrow_mut();
                    if parts_buf.len() < total_tasks {
                        parts_buf.resize(total_tasks, Partial::EMPTY);
                    }
                    let parts = &mut parts_buf[..total_tasks];
                    let shared = crate::team::SharedMut::new(parts);
                    crate::team::for_each(total_tasks, |task| {
                        let mut r = 0;
                        while r + 1 < rows && task >= row_offsets[r + 1] {
                            r += 1;
                        }
                        let local = task - row_offsets[r];
                        let chunks = row_chunks[r];
                        let (g, chunk) = (local / chunks, local % chunks);
                        let cache = caches[r];
                        let total_len = total_lens[r];
                        let tpc = row_tpc[r];
                        let start = (chunk * tpc * TILE).min(total_len);
                        let end = ((chunk + 1) * tpc * TILE).min(total_len);
                        let q_base = r * width;
                        let span = Span {
                            prefix_len: cache.prefix_len,
                            group: g,
                            tail_base: g * cache.tail_capacity,
                            start,
                            end,
                            q0: &q[q_base + 2 * g * 64..q_base + (2 * g + 1) * 64],
                            q1: &q[q_base + (2 * g + 1) * 64..q_base + (2 * g + 2) * 64],
                        };
                        // SAFETY: task owns slot `task` exclusively.
                        let part = unsafe { &mut shared.slice(task, 1)[0] };
                        // SAFETY: native vector ISA checked above; spans fit stores.
                        unsafe {
                            match (&cache.records, &cache.tail) {
                                (Records::F32(d), Records::F32(t)) => pair_entry(
                                    &F32Rec::<RECORD>(d),
                                    &F32Rec::<TAIL_RECORD>(t),
                                    &span,
                                    part,
                                    cache.fast_exp,
                                    wide,
                                ),
                                (
                                    Records::Q8 { codes, scales },
                                    Records::Q8 {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                ) => pair_entry(
                                    &Q8Rec::<RECORD> { codes, scales },
                                    &Q8Rec::<TAIL_RECORD> {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                    &span,
                                    part,
                                    cache.fast_exp,
                                    wide,
                                ),
                                (
                                    Records::Q16 { codes, scales },
                                    Records::Q16 {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                ) => pair_entry(
                                    &Q16Rec::<RECORD> { codes, scales },
                                    &Q16Rec::<TAIL_RECORD> {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                    &span,
                                    part,
                                    cache.fast_exp,
                                    wide,
                                ),
                                (
                                    Records::Q4 { codes, scales },
                                    Records::Q4 {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                ) => pair_entry(
                                    &Q4Rec::<RECORD> { codes, scales },
                                    &Q4Rec::<TAIL_RECORD> {
                                        codes: tail_codes,
                                        scales: tail_scales,
                                    },
                                    &span,
                                    part,
                                    cache.fast_exp,
                                    wide,
                                ),
                                _ => unreachable!("tail storage matches the prefix"),
                            }
                        }
                    });
                    for r in 0..rows {
                        let start = row_offsets[r];
                        let chunks = row_chunks[r];
                        caches[r].merge(
                            &parts[start..start + groups * chunks],
                            chunks,
                            sinks,
                            &mut output[r * width..(r + 1) * width],
                        );
                    }
                });
            });
        }
    }

    /// Decodes speculative draft trees across `1..=MAX_ROWS` independent split
    /// caches (`row_counts[p]` rows for `caches[p]`, total rows `<= MAX_ROWS`)
    /// in a single `team::for_each` barrier per layer. Every row's output is
    /// bitwise identical to calling [`SplitPrefix::attention_decode_tree`] on
    /// its cache alone.
    #[allow(clippy::needless_range_loop)]
    pub fn attention_decode_batch_trees(
        caches: &[&SplitPrefix],
        q: &[f32],
        row_counts: &[usize],
        masks: &[u8],
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let pages = caches.len();
        assert!((1..=MAX_ROWS).contains(&pages) && row_counts.len() == pages);
        let first = caches[0];
        let width = first.heads * 64;
        let total_rows: usize = row_counts.iter().sum();
        assert!((1..=MAX_ROWS).contains(&total_rows));
        assert_eq!(masks.len(), total_rows);
        assert_eq!(q.len(), total_rows * width);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), first.heads);
        let uniform = caches
            .iter()
            .all(|c| c.heads == first.heads && c.kv_heads == first.kv_heads && c.rotated == first.rotated);
        let selected = simd.resolved();
        #[cfg(target_arch = "x86_64")]
        let vector =
            selected != Simd::Scalar && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(target_arch = "aarch64")]
        let vector = selected == Simd::Neon;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let vector = false;

        if !uniform || !vector || pages == 1 {
            let mut off = 0;
            for (p, &cache) in caches.iter().enumerate() {
                let n = row_counts[p];
                cache.attention_decode_tree(
                    &q[off * width..(off + n) * width],
                    n,
                    &masks[off..off + n],
                    sinks,
                    &mut output[off * width..(off + n) * width],
                    simd,
                );
                off += n;
            }
            return;
        }

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            let groups = first.kv_heads;
            let mut row_off = [0_usize; MAX_ROWS];
            let mut page_base = [0_usize; MAX_ROWS];
            let mut page_linear = [false; MAX_ROWS];
            let mut page_batched = [false; MAX_ROWS];
            let mut page_chunks = [0_usize; MAX_ROWS];
            let mut page_per_chunk = [0_usize; MAX_ROWS];
            let mut task_start = [0_usize; MAX_ROWS];
            let mut parts_start = [0_usize; MAX_ROWS];
            let mut ancestors = [[0_u8; MAX_ROWS]; MAX_ROWS];
            let mut row_totals = [0_usize; MAX_ROWS];

            let mut off = 0;
            let mut total_tasks = 0;
            let mut total_parts = 0;
            for p in 0..pages {
                let cache = caches[p];
                let n = row_counts[p];
                assert!((1..=MAX_ROWS).contains(&n) && n <= cache.tail_len.max(1));
                row_off[p] = off;
                let last = cache.prefix_len + cache.tail_len;
                let base = last - n;
                page_base[p] = base;
                let valid_bits = if n == 8 { u8::MAX } else { (1_u8 << n) - 1 };
                let mut linear = true;
                for i in 0..n {
                    let m = masks[off + i];
                    assert!(
                        (m & !valid_bits) == 0 && ((m >> i) & 1) != 0,
                        "invalid tree mask {m:#x} for page {p} row {i} of {n}"
                    );
                    if m != ((1_u16 << (i + 1)) - 1) as u8 {
                        linear = false;
                    }
                    let (anc, count) = unpack_mask(m);
                    ancestors[off + i] = anc;
                    row_totals[off + i] = base + count;
                }
                page_linear[p] = linear;
                let partition = |total: usize| {
                    let tiles = total.div_ceil(TILE);
                    let chunks = cache.chunks.clamp(1, MAX_CHUNKS).min(tiles);
                    (chunks, tiles.div_ceil(chunks))
                };
                let key = partition(row_totals[off]);
                let same_partition = (1..n).all(|i| partition(row_totals[off + i]) == key);
                if same_partition {
                    let (chunks, per_chunk) = key;
                    page_batched[p] = true;
                    page_chunks[p] = chunks;
                    page_per_chunk[p] = per_chunk;
                    task_start[p] = total_tasks;
                    parts_start[p] = total_parts;
                    total_tasks += groups * chunks;
                    total_parts += n * groups * chunks;
                }
                off += n;
            }

            first.in_storage_basis::<{ MAX_ROWS * MAX_GROUPS * 128 }>(q, output, |q, output| {
                if total_tasks > 0 {
                    VERIFY_PARTS.with(|cell| {
                        let mut parts_buf = cell.borrow_mut();
                        if parts_buf.len() < total_parts {
                            parts_buf.resize(total_parts, Partial::EMPTY);
                        }
                        let parts = &mut parts_buf[..total_parts];
                        let shared = crate::team::SharedMut::new(parts);
                        crate::team::for_each(total_tasks, |task| {
                            let mut p = 0;
                            while p < pages {
                                if page_batched[p] && task < task_start[p] + groups * page_chunks[p] {
                                    break;
                                }
                                p += 1;
                            }
                            let cache = caches[p];
                            let n = row_counts[p];
                            let roff = row_off[p];
                            let chunks = page_chunks[p];
                            let per_chunk = page_per_chunk[p];
                            let local_task = task - task_start[p];
                            let (g, chunk) = (local_task / chunks, local_task % chunks);
                            let chunk_start = chunk * per_chunk * TILE;
                            let chunk_limit = (chunk + 1) * per_chunk * TILE;
                            if n == 1 {
                                let total = row_totals[roff];
                                let qbase = roff * width;
                                let span = Span {
                                    prefix_len: cache.prefix_len,
                                    group: g,
                                    tail_base: g * cache.tail_capacity,
                                    start: chunk_start.min(total),
                                    end: chunk_limit.min(total),
                                    q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                    q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                                };
                                // SAFETY: disjoint element owned by this task.
                                let part = unsafe { &mut shared.slice(parts_start[p] + g * chunks + chunk, 1)[0] };
                                // SAFETY: native vector ISA checked above; span fits stores.
                                unsafe {
                                    match (&cache.records, &cache.tail) {
                                        (Records::F32(d), Records::F32(t)) => pair_entry(
                                            &F32Rec::<RECORD>(d),
                                            &F32Rec::<TAIL_RECORD>(t),
                                            &span,
                                            part,
                                            cache.fast_exp,
                                            wide,
                                        ),
                                        (Records::Q8 { codes, scales }, Records::Q8 { codes: tc, scales: ts }) => {
                                            pair_entry(
                                                &Q8Rec::<RECORD> { codes, scales },
                                                &Q8Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                                                &span,
                                                part,
                                                cache.fast_exp,
                                                wide,
                                            )
                                        }
                                        (Records::Q16 { codes, scales }, Records::Q16 { codes: tc, scales: ts }) => {
                                            pair_entry(
                                                &Q16Rec::<RECORD> { codes, scales },
                                                &Q16Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                                                &span,
                                                part,
                                                cache.fast_exp,
                                                wide,
                                            )
                                        }
                                        (Records::Q4 { codes, scales }, Records::Q4 { codes: tc, scales: ts }) => {
                                            pair_entry(
                                                &Q4Rec::<RECORD> { codes, scales },
                                                &Q4Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                                                &span,
                                                part,
                                                cache.fast_exp,
                                                wide,
                                            )
                                        }
                                        _ => unreachable!("tail storage matches the prefix"),
                                    }
                                }
                                return;
                            }
                            let mut local = [Partial::EMPTY; MAX_ROWS];
                            if page_linear[p] {
                                let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                                    let row = roff + i.min(n - 1);
                                    let t = row_totals[row];
                                    let qbase = row * width;
                                    Span {
                                        prefix_len: cache.prefix_len,
                                        group: g,
                                        tail_base: g * cache.tail_capacity,
                                        start: chunk_start.min(t),
                                        end: chunk_limit.min(t),
                                        q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                        q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                                    }
                                });
                                // SAFETY: native vector ISA checked above; spans fit stores.
                                unsafe {
                                    cache.dispatch(&mut RowsKernel {
                                        spans: &spans[..n],
                                        parts: &mut local[..n],
                                        fast_exp: cache.fast_exp,
                                        wide,
                                    })
                                };
                            } else {
                                let base = page_base[p];
                                let shared_tile_end = (base / TILE) * TILE;
                                let full_end = chunk_limit.min(shared_tile_end);
                                if chunk_start < full_end {
                                    let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                                        let row = roff + i.min(n - 1);
                                        let qbase = row * width;
                                        Span {
                                            prefix_len: cache.prefix_len,
                                            group: g,
                                            tail_base: g * cache.tail_capacity,
                                            start: chunk_start,
                                            end: full_end,
                                            q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                            q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                                        }
                                    });
                                    // SAFETY: native vector ISA checked above; spans fit stores.
                                    unsafe {
                                        cache.dispatch(&mut RowsKernel {
                                            spans: &spans[..n],
                                            parts: &mut local[..n],
                                            fast_exp: cache.fast_exp,
                                            wide,
                                        })
                                    };
                                }
                                let rem_start = chunk_start.max(full_end);
                                let any_rem = (0..n).any(|i| chunk_limit.min(row_totals[roff + i]) > rem_start);
                                if any_rem {
                                    let trees: [TreeTailSpan<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                                        let row = roff + i.min(n - 1);
                                        let row_end = chunk_limit.min(row_totals[row]);
                                        let qbase = row * width;
                                        TreeTailSpan {
                                            span: Span {
                                                prefix_len: cache.prefix_len,
                                                group: g,
                                                tail_base: g * cache.tail_capacity,
                                                start: rem_start.min(row_end),
                                                end: row_end,
                                                q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                                                q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
                                            },
                                            base,
                                            ancestors: ancestors[row],
                                        }
                                    });
                                    // SAFETY: native vector ISA checked above; mapped keys fit stores.
                                    unsafe {
                                        cache.dispatch(&mut TreeTailKernel {
                                            trees: &trees[..n],
                                            parts: &mut local[..n],
                                            fast_exp: cache.fast_exp,
                                            wide,
                                        })
                                    };
                                }
                            }
                            for (i, part) in local[..n].iter().enumerate() {
                                // SAFETY: element belongs to this task alone.
                                unsafe {
                                    shared.slice(parts_start[p] + (i * groups + g) * chunks + chunk, 1)[0] = *part;
                                }
                            }
                        });
                        for p in 0..pages {
                            if !page_batched[p] {
                                continue;
                            }
                            let n = row_counts[p];
                            let roff = row_off[p];
                            let chunks = page_chunks[p];
                            let pstart = parts_start[p];
                            for i in 0..n {
                                caches[p].merge(
                                    &parts[pstart + i * groups * chunks..pstart + (i + 1) * groups * chunks],
                                    chunks,
                                    sinks,
                                    &mut output[(roff + i) * width..(roff + i + 1) * width],
                                );
                            }
                        }
                    });
                }
                for p in 0..pages {
                    if page_batched[p] {
                        continue;
                    }
                    let n = row_counts[p];
                    let roff = row_off[p];
                    caches[p].tree_stored(
                        &q[roff * width..(roff + n) * width],
                        n,
                        &masks[roff..roff + n],
                        sinks,
                        &mut output[roff * width..(roff + n) * width],
                        simd,
                    );
                }
            });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn gather_record_avx2(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    record: usize,
    dst: &mut [f32; RECORD],
) -> Result<()> {
    use std::arch::x86_64::*;
    let (g, t) = (record / prefix_len, record % prefix_len);
    let a = (t * heads + 2 * g) * 64;
    let b = a + 64;
    ensure!(
        bytemuck::cast_slice::<f32, u32>(&k[a..a + 32]) == bytemuck::cast_slice::<f32, u32>(&k[b..b + 32]),
        "temporal keys differ inside GQA pair; refusing illegal sharing"
    );
    let value = (t * groups + g) * 64;
    dst[TEMPORAL..TEMPORAL + 32].copy_from_slice(&k[a..a + 32]);
    dst[SPATIAL[0]..SPATIAL[0] + 32].copy_from_slice(&k[a + 32..a + 64]);
    dst[SPATIAL[1]..SPATIAL[1] + 32].copy_from_slice(&k[b + 32..b + 64]);
    dst[VALUE..VALUE + 64].copy_from_slice(&v[value..value + 64]);
    // Finite check over all 160 floats (20 AVX2 vectors).
    unsafe {
        let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
        let inf = _mm256_set1_ps(f32::INFINITY);
        let mut ok = _mm256_set1_ps(f32::from_bits(u32::MAX));
        let ptr = dst.as_ptr();
        for c in 0..(RECORD / 8) {
            let a = _mm256_castsi256_ps(_mm256_and_si256(
                _mm256_castps_si256(_mm256_loadu_ps(ptr.add(8 * c))),
                abs_mask,
            ));
            ok = _mm256_and_ps(ok, _mm256_cmp_ps::<_CMP_LT_OQ>(a, inf));
        }
        ensure!(_mm256_movemask_ps(ok) == 0xFF, "nonfinite or incomplete KV group");
        if rotated {
            let (blocks, _) = dst.as_chunks_mut::<BLOCK>();
            for (block, &kind) in blocks.iter_mut().zip(&RECORD_BLOCKS) {
                rotation::rotate_avx2(block, kind);
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q8_chunk_avx512(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [i8],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<32>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            *scale_out = unsafe { codec::quantize_q8_block_avx512(vals, codes)? };
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q8_chunk_avx2(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [i8],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<32>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            *scale_out = unsafe { codec::quantize_q8_block_avx2(vals, codes)? };
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q16_chunk_avx512(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [i16],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<32>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            *scale_out = unsafe { codec::quantize_q16_block_avx512(vals, codes)? };
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q16_chunk_avx2(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [i16],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<32>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            *scale_out = unsafe { codec::quantize_q16_block_avx2(vals, codes)? };
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q8_avx512(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [i8],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD].as_chunks_mut::<32>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            match unsafe { codec::quantize_q8_block_avx512(vals, dst) } {
                Ok(stored) => scales[record * blocks + block] = stored,
                Err(_) => {
                    let stored = bf16_up(if vals.iter().all(|x| x.is_finite()) {
                        q8_scale(vals)
                    } else {
                        f32::NAN
                    });
                    scales[record * blocks + block] = stored;
                    let scale = bf16_f32(stored);
                    for (code, &value) in dst.iter_mut().zip(vals) {
                        *code = q8_code(value, scale);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q8_avx2(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [i8],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD].as_chunks_mut::<32>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            match unsafe { codec::quantize_q8_block_avx2(vals, dst) } {
                Ok(stored) => scales[record * blocks + block] = stored,
                Err(_) => {
                    let stored = bf16_up(if vals.iter().all(|x| x.is_finite()) {
                        q8_scale(vals)
                    } else {
                        f32::NAN
                    });
                    scales[record * blocks + block] = stored;
                    let scale = bf16_f32(stored);
                    for (code, &value) in dst.iter_mut().zip(vals) {
                        *code = q8_code(value, scale);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q16_avx512(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [i16],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD].as_chunks_mut::<32>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            match unsafe { codec::quantize_q16_block_avx512(vals, dst) } {
                Ok(stored) => scales[record * blocks + block] = stored,
                Err(_) => {
                    let stored = bf16_up(if vals.iter().all(|x| x.is_finite()) {
                        q16_scale(vals)
                    } else {
                        f32::NAN
                    });
                    scales[record * blocks + block] = stored;
                    let scale = bf16_f32(stored);
                    for (code, &value) in dst.iter_mut().zip(vals) {
                        *code = q16_code(value, scale);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q16_avx2(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [i16],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD].as_chunks_mut::<32>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            match unsafe { codec::quantize_q16_block_avx2(vals, dst) } {
                Ok(stored) => scales[record * blocks + block] = stored,
                Err(_) => {
                    let stored = bf16_up(if vals.iter().all(|x| x.is_finite()) {
                        q16_scale(vals)
                    } else {
                        f32::NAN
                    });
                    scales[record * blocks + block] = stored;
                    let scale = bf16_f32(stored);
                    for (code, &value) in dst.iter_mut().zip(vals) {
                        *code = q16_code(value, scale);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q4_chunk_avx512(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [u8],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD / 2)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<16>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            let stored = unsafe { codec::quantize_q4_block_avx512(vals, codes) }
                .ok_or_else(|| anyhow::anyhow!("rotated KV group overflows"))?;
            *scale_out = stored;
            ensure!((7.0 * bf16_f32(stored)).is_finite(), "Q4 KV conversion overflow");
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_q4_chunk_avx2(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [u8],
    scales: &mut [u16],
) -> Result<()> {
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(RECORD / 2)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        unsafe { gather_record_avx2(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = rec_dst.as_chunks_mut::<16>();
        for ((codes, vals), scale_out) in code_blocks.iter_mut().zip(val_blocks).zip(rec_scales.iter_mut()) {
            let stored = unsafe { codec::quantize_q4_block_avx2(vals, codes) }
                .ok_or_else(|| anyhow::anyhow!("rotated KV group overflows"))?;
            *scale_out = stored;
            ensure!((7.0 * bf16_f32(stored)).is_finite(), "Q4 KV conversion overflow");
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q4_avx512(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [u8],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD / 2;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD / 2].as_chunks_mut::<16>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            scales[record * blocks + block] = match unsafe { codec::quantize_q4_block_avx512(vals, dst) } {
                Some(stored) => stored,
                None => q4_block(vals, dst),
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_unique_q4_avx2(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [u8],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            let (val_blocks, _) = values.as_chunks_mut::<BLOCK>();
            for (block, &kind) in val_blocks.iter_mut().zip(&TAIL_BLOCKS) {
                unsafe { rotation::rotate_avx2(block, kind) };
            }
        }
        let record = g * tail_capacity + tail_len;
        let at = record * TAIL_RECORD / 2;
        let (val_blocks, _) = values.as_chunks::<32>();
        let (code_blocks, _) = codes[at..at + TAIL_RECORD / 2].as_chunks_mut::<16>();
        for (block, (dst, vals)) in code_blocks.iter_mut().zip(val_blocks).enumerate() {
            scales[record * blocks + block] = match unsafe { codec::quantize_q4_block_avx2(vals, dst) } {
                Some(stored) => stored,
                None => q4_block(vals, dst),
            };
        }
    }
}

#[cfg(test)]
mod probe;
#[cfg(test)]
mod record_bits;
#[cfg(test)]
mod tests;
