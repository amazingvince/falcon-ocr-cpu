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
mod seal;
#[cfg(target_arch = "x86_64")]
mod wide;

use codec::{bf16_f32, each_block, nibble, zeroed_tail};
#[cfg(test)]
use codec::{q4_block, q8_code, q16_code};
use decode::{
    F32Rec, PairKernel, Partial, Q4Rec, Q8Rec, Q16Rec, RowsKernel, Span, TreeTailKernel, TreeTailSpan, pair_entry,
};
pub(crate) use seal::PrefixWriter;
use seal::{KvIsa, alloc_uninit_records, assume_records_init, push_unique_tail, seal_records};

/// Elements per (group, position) record.
const RECORD: usize = 160;
/// Offset of the 32-element shared temporal key half within a prefix record.
const TEMPORAL: usize = 0;
/// Offsets of the two heads' 32-element spatial key halves within a prefix record.
const SPATIAL: [usize; 2] = [32, 64];
/// Offset of the 64-element shared value vector within a prefix record.
const VALUE: usize = 96;
/// Elements per (group, generated position) tail record: `[K 64 | V 64]`.
const TAIL_RECORD: usize = 128;
/// Scales per prefix record: one per 32-element chunk.
const Q8_SCALES: usize = RECORD / 32;
/// Online-softmax tile, identical to the compact decode kernel.
const TILE: usize = 128;
/// Maximum supported GQA KV groups (`n_kv_heads`).
pub(crate) const MAX_GROUPS: usize = 8;
/// Maximum position chunks per KV group in split decode attention.
const MAX_CHUNKS: usize = 4;
/// Query rows of one verification step (the last token plus drafts).
pub(crate) const MAX_ROWS: usize = crate::head_screen::MAX_ROWS;
/// Rotation of the 32-element blocks of a prefix record (`[T | S0 | S1 | V_lo | V_hi]`).
const RECORD_BLOCKS: [Block; RECORD / BLOCK] = [
    Block::Temporal,
    Block::Spatial,
    Block::Spatial,
    Block::ValueLow,
    Block::ValueHigh,
];
/// Rotation of the 32-element blocks of a tail record (`[T | S | V_lo | V_hi]`).
const TAIL_BLOCKS: [Block; TAIL_RECORD / BLOCK] = [Block::Temporal, Block::Spatial, Block::ValueLow, Block::ValueHigh];
/// Rotation block kinds of the two 32-element halves of a 64-wide key or query head.
const KEY_HALVES: [Block; 2] = [Block::Temporal, Block::Spatial];
/// Rotation block kinds of the two 32-element halves of a 64-wide value or output head.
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

/// Backing storage for split-prefix or generated-tail KV records.
#[derive(Debug)]
enum Records {
    /// Uncompressed 32-bit floating-point elements.
    F32(Vec<f32>),
    /// 8-bit codes, one BF16 scale per 32 elements (the codes are computed
    /// against the stored scale, so it is exact).
    Q8 {
        /// Symmetric `i8` quantized codes.
        codes: Vec<i8>,
        /// Per-32-element BF16 scales stored as raw `u16` bits.
        scales: Vec<u16>,
    },
    /// 16-bit codes, one BF16 scale per 32 elements (prefix and tail).
    Q16 {
        /// Symmetric `i16` quantized codes.
        codes: Vec<i16>,
        /// Per-32-element BF16 scales stored as raw `u16` bits.
        scales: Vec<u16>,
    },
    /// 4-bit codes in -7..=7, two per byte (element `2i` in the low nibble),
    /// one BF16 scale per 32 elements.
    Q4 {
        /// Packed signed 4-bit nibble pairs (`2i` low, `2i + 1` high).
        codes: Vec<u8>,
        /// Per-32-element BF16 scales stored as raw `u16` bits.
        scales: Vec<u16>,
    },
}

/// Element format of split records ([`Records`]' variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    /// 32-bit float records.
    F32,
    /// 16-bit integer records with BF16 block scales.
    Q16,
    /// 8-bit integer records with BF16 block scales.
    Q8,
    /// 4-bit integer records with BF16 block scales.
    Q4,
}

/// How a split cache stores its records: the element format, and whether
/// every 32-element block is rotated first (`rotation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Storage {
    /// Element quantization format of each record block.
    format: Format,
    /// Whether 32-element Walsh-Hadamard sign rotation is applied before encoding.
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

/// Whether `(c, mode)` satisfies [`SplitPrefix`]'s sealable shape constraints.
pub(crate) fn can_seal_shape(c: &ModelConfig, mode: Kv) -> bool {
    Storage::of(mode).is_some() && c.head_dim == 64 && c.n_heads == 2 * c.n_kv_heads && c.n_kv_heads <= MAX_GROUPS
}

/// Validate shared split-prefix geometry/capacity and `simd` backend.
fn validate_prefix_shape(prefix_len: usize, capacity: usize, c: &ModelConfig, simd: Simd) -> Result<()> {
    ensure!(
        c.head_dim == 64 && c.n_heads == 2 * c.n_kv_heads && c.n_kv_heads <= MAX_GROUPS,
        "split cache requires Falcon 64-wide paired GQA heads"
    );
    ensure!(
        prefix_len > 0 && capacity >= prefix_len,
        "invalid split-prefix capacity"
    );
    simd.validate().map_err(anyhow::Error::msg)?;
    Ok(())
}

/// Allocate zeroed generated-tail storage matching `format`.
fn alloc_tail(groups: usize, tail_capacity: usize, format: Format) -> Result<Records> {
    let tail_elements = (groups * tail_capacity)
        .checked_mul(TAIL_RECORD)
        .ok_or_else(|| anyhow::anyhow!("tail capacity overflow"))?;
    Ok(match format {
        Format::F32 => Records::F32(zeroed_tail(tail_elements)?),
        Format::Q8 => Records::Q8 {
            codes: zeroed_tail(tail_elements)?,
            scales: zeroed_tail(tail_elements / 32)?,
        },
        Format::Q16 => Records::Q16 {
            codes: zeroed_tail(tail_elements)?,
            scales: zeroed_tail(tail_elements / 32)?,
        },
        Format::Q4 => Records::Q4 {
            codes: zeroed_tail(tail_elements / 2)?,
            scales: zeroed_tail(tail_elements / 32)?,
        },
    })
}

/// Preallocated [`SplitPrefix`] builder populated directly from fused prefill
/// row pairs without materializing intermediate FP32 prefix `k`/`v` buffers.
pub(crate) struct PrefixSealer {
    /// Uninitialized group-major prefix record storage (`[kv_heads][prefix_len]`).
    records: Records,
    /// Number of prefix positions being sealed.
    prefix_len: usize,
    /// Total attention query heads (`2 * kv_heads`).
    heads: usize,
    /// Number of GQA KV groups.
    kv_heads: usize,
    /// Position chunks per KV group for decode attention parallelism.
    chunks: usize,
    /// Preallocated zeroed generated-tail record storage.
    tail: Records,
    /// Reserved generated-tail position capacity (`capacity - prefix_len`).
    tail_capacity: usize,
    /// Whether Walsh-Hadamard block rotation is applied before quantization.
    rotated: bool,
    /// Requested SIMD policy carried into the finished [`SplitPrefix`].
    simd: Simd,
    /// Resolved sealing vector ISA.
    isa: KvIsa,
}

impl PrefixSealer {
    /// Validate shapes and reserve exact prefix record storage plus a zeroed tail.
    pub(crate) fn new(
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        mode: Kv,
        chunks: Option<usize>,
        simd: Simd,
    ) -> Result<Self> {
        let storage = Storage::of(mode).context("the compact cache is never sealed")?;
        validate_prefix_shape(prefix_len, capacity, c, simd)?;
        let (heads, groups) = (c.n_heads, c.n_kv_heads);
        let tail_capacity = capacity - prefix_len;
        let records = alloc_uninit_records(groups, prefix_len, storage.format)?;
        let tail = alloc_tail(groups, tail_capacity, storage.format)?;
        Ok(Self {
            records,
            prefix_len,
            heads,
            kv_heads: groups,
            chunks: default_chunks(storage.format, chunks),
            tail,
            tail_capacity,
            rotated: storage.rotated,
            simd,
            isa: KvIsa::for_simd(simd),
        })
    }

    /// Borrow a concurrent disjoint-row writer over the reserved prefix records.
    pub(crate) fn writer(&mut self) -> PrefixWriter<'_> {
        PrefixWriter::new(
            &mut self.records,
            self.prefix_len,
            self.kv_heads,
            self.rotated,
            self.isa,
        )
    }

    /// Commit the initialized prefix records into a [`SplitPrefix`].
    ///
    /// # Safety
    /// Every prefix row `0..self.prefix_len` must have been written successfully
    /// through [`Self::writer`].
    pub(crate) unsafe fn finish(mut self) -> SplitPrefix {
        // SAFETY: caller guarantees every record across `0..kv_heads * prefix_len` was initialized.
        unsafe { assume_records_init(&mut self.records, self.kv_heads, self.prefix_len) };
        SplitPrefix {
            records: self.records,
            prefix_len: self.prefix_len,
            heads: self.heads,
            kv_heads: self.kv_heads,
            chunks: self.chunks,
            tail: self.tail,
            tail_capacity: self.tail_capacity,
            tail_len: 0,
            fast_exp: false,
            rotated: self.rotated,
            simd: self.simd,
        }
    }
}

/// Sealed group-major prefix records and generated tail records for decode.
pub(crate) struct SplitPrefix {
    /// Sealed group-major prefix records (`[kv_heads][prefix_len]` of [`RECORD`] elements).
    records: Records,
    /// Number of sealed prefix positions.
    prefix_len: usize,
    /// Number of query attention heads (`2 * kv_heads`).
    heads: usize,
    /// Number of KV groups (`n_kv_heads`).
    kv_heads: usize,
    /// Position chunks per group; 1 keeps the compact kernel's exact rounding.
    chunks: usize,
    /// Generated positions, `[group][tail_capacity]` records of
    /// [`TAIL_RECORD`] elements in the prefix's storage format.
    tail: Records,
    /// Maximum number of generated tail positions per KV group.
    tail_capacity: usize,
    /// Number of generated tail positions currently stored.
    tail_len: usize,
    /// x86: the softmax uses the portable polynomial exp (the NEON kernels'
    /// exp) instead of the platform-exact one (see [`default_fast_exp`]).
    fast_exp: bool,
    /// Records hold rotated blocks: decode rotates queries and un-rotates
    /// outputs ([`SplitPrefix::in_storage_basis`]).
    rotated: bool,
    /// SIMD backend governing tail encoding (`push_unique`).
    simd: Simd,
}

/// Default decode exp: the polynomial one for 8-bit caches (and the rotated
/// 8- and 4-bit caches) when the run allows fast exps (`ExpMode::Fast`), the
/// platform-exact one otherwise; `requested` (`Tuning::decode_fast_exp`)
/// overrides it.
pub(crate) fn default_fast_exp(mode: Kv, fast_exps: bool, requested: Option<bool>) -> bool {
    requested.unwrap_or(fast_exps && matches!(mode, Kv::Q8 | Kv::Q8Rot | Kv::Q4Rot))
}

/// Default position chunks: exact for FP32 records, split (rounding-level)
/// for coded ones; `requested` (`Tuning::split_chunks`, 1..=4) overrides it.
fn default_chunks(format: Format, requested: Option<usize>) -> usize {
    requested
        .filter(|n| (1..=MAX_CHUNKS).contains(n))
        .unwrap_or(match format {
            Format::F32 => 1,
            _ => 4,
        })
}

/// Divides unnormalized value accumulator `out` by `denominator` and applies the attention sink gate.
#[inline]
fn normalize_sink(out: &mut [f32], max: f32, denominator: f32, sink_logit: f32) {
    if denominator == 0.0 {
        out.fill(0.0);
        return;
    }
    let lse = max + denominator.ln();
    let sink = 1.0 / (1.0 + (sink_logit - lse).exp());
    for y in out {
        *y = (*y / denominator) * sink;
    }
}

impl Records {
    /// Total allocated capacity in bytes of codes and scales.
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

/// Initial [`Partial`] scratch capacity covering `MAX_ROWS * MAX_GROUPS * MAX_CHUNKS`.
const MAX_VERIFY_PARTS: usize = MAX_ROWS * MAX_GROUPS * MAX_CHUNKS;

thread_local! {
    /// Reusable per-thread [`Partial`] buffer for multi-row and batched split-KV decode.
    static VERIFY_PARTS: std::cell::RefCell<Vec<Partial>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Validates causal topological masks for `rows` tree nodes (`1..=8`,
/// [`crate::draft_head::MAX_TREE`]): node `r` must attend to itself (`bit r == 1`)
/// and never to a later node (`(m >> (r + 1)) == 0`). Returns `true` when
/// `masks` is a linear chain.
#[inline]
fn validate_tree_masks(rows: usize, masks: &[u8]) -> bool {
    assert!(
        (1..=8).contains(&masks.len()) && masks.len() == rows,
        "tree masks length {} must match rows {rows} in 1..=8",
        masks.len()
    );
    let mut linear = true;
    for (r, &m) in masks.iter().enumerate() {
        assert!(
            ((u16::from(m) >> (r + 1)) == 0) && ((m >> r) & 1) != 0,
            "invalid tree mask {m:#x} for row {r} of {rows}"
        );
        if m != ((1_u16 << (r + 1)) - 1) as u8 {
            linear = false;
        }
    }
    linear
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
    #[cfg(test)]
    pub fn from_compact(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        mode: Kv,
        chunks: Option<usize>,
    ) -> Result<Self> {
        Self::from_compact_with_simd(k, v, prefix_len, capacity, c, mode, chunks, Simd::Auto)
    }

    /// [`SplitPrefix::from_compact`] using `simd` for prefix sealing and
    /// subsequent generated-tail encoding.
    #[allow(clippy::too_many_arguments)]
    pub fn from_compact_with_simd(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        mode: Kv,
        chunks: Option<usize>,
        simd: Simd,
    ) -> Result<Self> {
        let storage = Storage::of(mode).context("the compact cache is never sealed")?;
        Self::seal_with_simd(k, v, prefix_len, capacity, c, storage, chunks, simd)
    }

    /// [`SplitPrefix::from_compact`] into any [`Storage`].
    #[cfg(test)]
    fn seal(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        storage: Storage,
        chunks: Option<usize>,
    ) -> Result<Self> {
        Self::seal_with_simd(k, v, prefix_len, capacity, c, storage, chunks, Simd::Auto)
    }

    /// Seal a compact prefix into `storage` using `simd` for block quantization.
    #[allow(clippy::too_many_arguments)]
    fn seal_with_simd(
        k: &[f32],
        v: &[f32],
        prefix_len: usize,
        capacity: usize,
        c: &ModelConfig,
        storage: Storage,
        chunks: Option<usize>,
        simd: Simd,
    ) -> Result<Self> {
        validate_prefix_shape(prefix_len, capacity, c, simd)?;
        ensure!(
            prefix_len.checked_mul(c.query_dim()) == Some(k.len()),
            "split prefix key shape"
        );
        ensure!(
            prefix_len.checked_mul(c.kv_dim()) == Some(v.len()),
            "split prefix value shape"
        );
        let (heads, groups) = (c.n_heads, c.n_kv_heads);
        let records = seal_records(k, v, prefix_len, heads, groups, storage, simd)?;
        let tail_capacity = capacity - prefix_len;
        let tail = alloc_tail(groups, tail_capacity, storage.format)?;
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
            simd,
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
    /// rotated like it).
    fn push_unique(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.kv_heads * 64);
        assert_eq!(v.len(), k.len());
        assert!(self.tail_len < self.tail_capacity, "split tail capacity");
        push_unique_tail(
            &mut self.tail,
            k,
            v,
            self.kv_heads,
            self.tail_capacity,
            self.tail_len,
            self.rotated,
            self.simd,
        );
        self.tail_len += 1;
    }

    /// Override the chunk partition count in unit tests (`1..=MAX_CHUNKS`).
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

    /// Reconstruct dequantized `(keys, values)` prefix tensors for unit tests.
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
    pub fn attention_decode(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        assert_eq!(q.len(), self.heads * 64);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), self.heads);
        assert_eq!(total_len, self.prefix_len + self.tail_len);
        self.in_storage_basis::<{ MAX_GROUPS * 128 }>(q, output, |q, output| {
            self.decode_stored(q, total_len, sinks, output, simd)
        });
    }

    /// Evaluates `decode` in the cache's stored basis, rotating queries and unrotating outputs when `self.rotated`.
    fn in_storage_basis<const N: usize>(&self, q: &[f32], output: &mut [f32], decode: impl FnOnce(&[f32], &mut [f32])) {
        if !self.rotated {
            return decode(q, output);
        }
        rotated_basis::<N>(q, output, decode);
    }

    /// [`SplitPrefix::attention_decode`] in the records' basis.
    fn decode_stored(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        let selected = simd.resolved();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if KvIsa::has_native_vector(simd) {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            self.attention_pairs(q, total_len, sinks, output, wide);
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
                let shift = if new_max == f32::NEG_INFINITY { 0.0 } else { new_max };
                for (j, logit) in logits[..len].iter_mut().enumerate() {
                    let probability = (*logit - shift).exp();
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
            normalize_sink(out, max, denominator, sinks[h]);
        });
    }

    /// Dispatches [`pair_entry`] over this cache's concrete record and tail
    /// stores for one `(group, chunk)` span.
    ///
    /// # Safety
    /// The native vector ISA (and AVX-512F + AVX-512VL when `wide` is `true`)
    /// must be available, and `span` must lie within this cache's prefix and
    /// tail stores with two 64-element queries.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    unsafe fn dispatch_single(&self, span: &Span<'_>, part: &mut Partial, wide: bool) {
        // SAFETY: the caller checked the vector ISA and span bounds; `self.records`
        // and `self.tail` share the same storage variant by construction.
        unsafe {
            match (&self.records, &self.tail) {
                (Records::F32(d), Records::F32(t)) => {
                    pair_entry(
                        &F32Rec::<RECORD>(d),
                        &F32Rec::<TAIL_RECORD>(t),
                        span,
                        part,
                        self.fast_exp,
                        wide,
                    );
                }
                (Records::Q8 { codes, scales }, Records::Q8 { codes: tc, scales: ts }) => pair_entry(
                    &Q8Rec::<RECORD> { codes, scales },
                    &Q8Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                    span,
                    part,
                    self.fast_exp,
                    wide,
                ),
                (Records::Q16 { codes, scales }, Records::Q16 { codes: tc, scales: ts }) => pair_entry(
                    &Q16Rec::<RECORD> { codes, scales },
                    &Q16Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                    span,
                    part,
                    self.fast_exp,
                    wide,
                ),
                (Records::Q4 { codes, scales }, Records::Q4 { codes: tc, scales: ts }) => pair_entry(
                    &Q4Rec::<RECORD> { codes, scales },
                    &Q4Rec::<TAIL_RECORD> { codes: tc, scales: ts },
                    span,
                    part,
                    self.fast_exp,
                    wide,
                ),
                _ => unreachable!("tail storage matches the prefix"),
            }
        }
    }

    /// Vector path (AVX2/AVX-512 or NEON): one task per (KV group, position
    /// chunk) serving both heads.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn attention_pairs(&self, q: &[f32], total_len: usize, sinks: &[f32], output: &mut [f32], wide: bool) {
        let groups = self.kv_heads;
        let tiles = total_len.div_ceil(TILE);
        let chunks = self.chunks.clamp(1, MAX_CHUNKS).min(tiles.max(1));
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
            unsafe { self.dispatch_single(&span, part, wide) };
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
                        if part.max[pair] == f32::NEG_INFINITY && part.denominator[pair] == 0.0 {
                            continue;
                        }
                        let shift = if max == f32::NEG_INFINITY { 0.0 } else { max };
                        let factor = (part.max[pair] - shift).exp();
                        denominator = part.denominator[pair].mul_add(factor, denominator);
                        for (y, x) in out.iter_mut().zip(&part.out[pair]) {
                            *y = x.mul_add(factor, *y);
                        }
                    }
                    (max, denominator)
                };
                normalize_sink(out, max, denominator, sinks[h]);
            }
        }
    }

    /// Record stores of this cache, passed to `kernel` with their concrete types.
    ///
    /// # Safety
    /// All [`PairKernel::run`] preconditions must hold for `kernel` against
    /// `self.records` and `self.tail`.
    unsafe fn dispatch(&self, kernel: &mut impl PairKernel) {
        // SAFETY: the caller guarantees `PairKernel::run`'s ISA and span bounds.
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

    /// Compacts accepted tree-speculation nodes starting at `base_tail_len`.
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
    /// in the last `rows` cached positions.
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
        assert!((1..=crate::draft_head::MAX_TREE).contains(&rows) && rows <= self.tail_len.max(1));
        assert_eq!(masks.len(), rows);
        assert_eq!(q.len(), rows * width);
        assert_eq!(output.len(), q.len());
        assert_eq!(sinks.len(), self.heads);
        let _ = validate_tree_masks(rows, masks);
        self.in_storage_basis::<{ MAX_ROWS * MAX_GROUPS * 128 }>(q, output, |q, output| {
            self.tree_stored(q, rows, masks, sinks, output, simd)
        });
    }

    /// [`SplitPrefix::attention_decode_tree`] in the records' stored basis.
    fn tree_stored(&self, q: &[f32], rows: usize, masks: &[u8], sinks: &[f32], output: &mut [f32], simd: Simd) {
        let width = self.heads * 64;
        let last = self.prefix_len + self.tail_len;
        if rows == 1 {
            self.decode_stored(q, last, sinks, output, simd);
            return;
        }
        if validate_tree_masks(rows, masks) {
            self.rows_stored(q, rows, sinks, output, simd);
            return;
        }
        let selected = simd.resolved();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if KvIsa::has_native_vector(simd) {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            let base = last - rows;
            let mut ancestors = [[0_u8; MAX_ROWS]; MAX_ROWS];
            let mut totals = [0_usize; MAX_ROWS];
            for (r, &mask) in masks.iter().enumerate() {
                let (anc, count) = unpack_mask(mask);
                ancestors[r] = anc;
                totals[r] = base + count;
            }
            self.attention_verification_pairs(
                rows,
                |r| totals[r],
                sinks,
                output,
                |g, start, limit, members, local| {
                    // SAFETY: the vector ISA and wide features were checked above,
                    // and the query shape and masks were validated before entering.
                    unsafe {
                        self.run_tree_chunk(
                            q, width, g, start, limit, base, members, &totals, &ancestors, wide, local,
                        );
                    }
                },
            );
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

    /// Portable per-head tree decode attention over `base` shared positions plus `ancestors`.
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
                let shift = if new_max == f32::NEG_INFINITY { 0.0 } else { new_max };
                for (j, logit) in logits[..len].iter_mut().enumerate() {
                    let probability = (*logit - shift).exp();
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
            normalize_sink(out, max, denominator, sinks[h]);
        });
    }

    /// Builds up to `MAX_ROWS` linear-row [`Span`]s for `(g, chunk_start..chunk_limit)`
    /// over row indices `rows[..n]` (`1..=MAX_ROWS`) with per-row lengths `row_end(r)`.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn build_row_spans<'a>(
        &self,
        q: &'a [f32],
        width: usize,
        g: usize,
        chunk_start: usize,
        chunk_limit: usize,
        rows: &[usize],
        row_end: impl Fn(usize) -> usize,
    ) -> [Span<'a>; MAX_ROWS] {
        let n = rows.len();
        std::array::from_fn(|i| {
            let r = rows[i.min(n - 1)];
            let t = row_end(r);
            let qbase = r * width;
            Span {
                prefix_len: self.prefix_len,
                group: g,
                tail_base: g * self.tail_capacity,
                start: chunk_start.min(t),
                end: chunk_limit.min(t),
                q0: &q[qbase + 2 * g * 64..qbase + (2 * g + 1) * 64],
                q1: &q[qbase + (2 * g + 1) * 64..qbase + (2 * g + 2) * 64],
            }
        })
    }

    /// Evaluates one `(group, chunk)` of speculative tree verification across
    /// `rows` (`1..=MAX_ROWS`): shared full tiles run [`RowsKernel`] once, and
    /// any remaining masked tail positions run [`TreeTailKernel`].
    ///
    /// # Safety
    /// The native vector ISA (and AVX-512F + AVX-512VL when `wide` is `true`)
    /// must be available, and every row's query slice, `totals[r]`, and
    /// `ancestors[r]` must lie in bounds of `q` and `self`.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_tree_chunk(
        &self,
        q: &[f32],
        width: usize,
        g: usize,
        chunk_start: usize,
        chunk_limit: usize,
        base: usize,
        rows: &[usize],
        totals: &[usize],
        ancestors: &[[u8; MAX_ROWS]],
        wide: bool,
        local: &mut [Partial],
    ) {
        let n = rows.len();
        let shared_tile_end = (base / TILE) * TILE;
        let full_end = chunk_limit.min(shared_tile_end);
        if chunk_start < full_end {
            let spans = self.build_row_spans(q, width, g, chunk_start, full_end, rows, |_| full_end);
            // SAFETY: the caller checked the vector ISA; all `n` spans share
            // `(g, prefix_len, tail_base)` and start together at `chunk_start < full_end`.
            unsafe {
                self.dispatch(&mut RowsKernel {
                    spans: &spans[..n],
                    parts: &mut local[..n],
                    fast_exp: self.fast_exp,
                    wide,
                })
            };
        }
        let rem_start = chunk_start.max(full_end);
        if rows.iter().any(|&r| chunk_limit.min(totals[r]) > rem_start) {
            let trees: [TreeTailSpan<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                let r = rows[i.min(n - 1)];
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
            // SAFETY: the caller checked the vector ISA and validated tree masks,
            // so `base + ancestors[..]` stays within this cache's tail records.
            unsafe {
                self.dispatch(&mut TreeTailKernel {
                    trees: &trees[..n],
                    parts: &mut local[..n],
                    fast_exp: self.fast_exp,
                    wide,
                })
            };
        }
    }

    /// Group verification rows by chunk plan, run their attention chunks, and
    /// merge the partials in chunk order.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[allow(clippy::needless_range_loop)]
    fn attention_verification_pairs(
        &self,
        rows: usize,
        total: impl Fn(usize) -> usize,
        sinks: &[f32],
        output: &mut [f32],
        run_chunk: impl Fn(usize, usize, usize, &[usize], &mut [Partial]) + Sync,
    ) {
        let width = self.heads * 64;
        let groups = self.kv_heads;
        let partition = |total: usize| {
            let tiles = total.div_ceil(TILE);
            let chunks = self.chunks.clamp(1, MAX_CHUNKS).min(tiles.max(1));
            (chunks, tiles.div_ceil(chunks))
        };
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
                if parts_buf.len() < MAX_VERIFY_PARTS {
                    parts_buf.resize(MAX_VERIFY_PARTS, Partial::EMPTY);
                }
                let parts = &mut parts_buf[..needed];
                let shared = crate::team::SharedMut::new(parts);
                crate::team::for_each(groups * chunks, |index| {
                    let (g, chunk) = (index / chunks, index % chunks);
                    let chunk_start = chunk * per_chunk * TILE;
                    let chunk_limit = (chunk + 1) * per_chunk * TILE;
                    let mut local = [Partial::EMPTY; MAX_ROWS];
                    run_chunk(g, chunk_start, chunk_limit, &members[..n], &mut local[..n]);
                    for (i, part) in local[..n].iter().enumerate() {
                        // SAFETY: each `(g, chunk)` task writes its own disjoint slot per row `i`.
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
    /// positions as queries.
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

    /// [`SplitPrefix::attention_decode_rows`] in the records' stored basis.
    fn rows_stored(&self, q: &[f32], rows: usize, sinks: &[f32], output: &mut [f32], simd: Simd) {
        let width = self.heads * 64;
        let last = self.prefix_len + self.tail_len;
        if rows == 1 {
            self.decode_stored(q, last, sinks, output, simd);
            return;
        }
        let selected = simd.resolved();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if KvIsa::has_native_vector(simd) {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            let total = |r| last + 1 + r - rows;
            self.attention_verification_pairs(rows, total, sinks, output, |g, start, limit, members, local| {
                let spans = self.build_row_spans(q, width, g, start, limit, members, total);
                // SAFETY: the vector ISA and wide features were checked above.
                // The spans share `(g, prefix_len, tail_base)` and start together
                // because every member shares the same chunk partition.
                unsafe {
                    self.dispatch(&mut RowsKernel {
                        spans: &spans[..members.len()],
                        parts: local,
                        fast_exp: self.fast_exp,
                        wide,
                    });
                }
            });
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

    /// Decodes one query per active page across `1..=MAX_ROWS` independent
    /// split caches in a single `team::for_each` dispatch.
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
        let _ = simd.resolved();
        let vector = KvIsa::has_native_vector(simd);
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
                    let chunks = caches[r].chunks.clamp(1, MAX_CHUNKS).min(tiles.max(1));
                    row_chunks[r] = chunks;
                    row_tpc[r] = tiles.div_ceil(chunks);
                    row_offsets[r] = total_tasks;
                    total_tasks += groups * chunks;
                }
                VERIFY_PARTS.with(|cell| {
                    let mut parts_buf = cell.borrow_mut();
                    if parts_buf.len() < total_tasks.max(MAX_VERIFY_PARTS) {
                        parts_buf.resize(total_tasks.max(MAX_VERIFY_PARTS), Partial::EMPTY);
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
                        // SAFETY: each `task` in `0..total_tasks` owns one disjoint element of `parts`.
                        let part = unsafe { &mut shared.slice(task, 1)[0] };
                        // SAFETY: `vector` and `wide` were checked above, and `total_lens[r]`
                        // equals `cache.prefix_len + cache.tail_len`.
                        unsafe { cache.dispatch_single(&span, part, wide) };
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
    /// in a single `team::for_each` barrier per layer.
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
        let _ = simd.resolved();
        let vector = KvIsa::has_native_vector(simd);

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
                assert!((1..=crate::draft_head::MAX_TREE).contains(&n));
                row_off[p] = off;
                let last = cache.prefix_len + cache.tail_len;
                page_linear[p] = validate_tree_masks(n, &masks[off..off + n]);
                if n == 1 {
                    page_base[p] = last;
                    row_totals[off] = last;
                } else {
                    assert!(n <= cache.tail_len, "tree rows {n} exceed tail_len {}", cache.tail_len);
                    let base = last - n;
                    page_base[p] = base;
                    for i in 0..n {
                        let (anc, count) = unpack_mask(masks[off + i]);
                        ancestors[off + i] = anc;
                        row_totals[off + i] = base + count;
                    }
                }
                let partition = |total: usize| {
                    let tiles = total.div_ceil(TILE);
                    let chunks = cache.chunks.clamp(1, MAX_CHUNKS).min(tiles.max(1));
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
                        if parts_buf.len() < total_parts.max(MAX_VERIFY_PARTS) {
                            parts_buf.resize(total_parts.max(MAX_VERIFY_PARTS), Partial::EMPTY);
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
                                // SAFETY: each `(p, g, chunk)` task writes one disjoint slot of `parts`.
                                let part = unsafe { &mut shared.slice(parts_start[p] + g * chunks + chunk, 1)[0] };
                                // SAFETY: `vector` and `wide` were checked above; `span` lies within `cache`.
                                unsafe { cache.dispatch_single(&span, part, wide) };
                                return;
                            }
                            let page_rows: [usize; MAX_ROWS] = std::array::from_fn(|i| roff + i);
                            let mut local = [Partial::EMPTY; MAX_ROWS];
                            if page_linear[p] {
                                let spans = cache.build_row_spans(
                                    q,
                                    width,
                                    g,
                                    chunk_start,
                                    chunk_limit,
                                    &page_rows[..n],
                                    |row| row_totals[row],
                                );
                                // SAFETY: `vector` and `wide` were checked above; all `n` rows of
                                // page `p` share the same `(chunks, per_chunk)` partition, so live
                                // spans start together.
                                unsafe {
                                    cache.dispatch(&mut RowsKernel {
                                        spans: &spans[..n],
                                        parts: &mut local[..n],
                                        fast_exp: cache.fast_exp,
                                        wide,
                                    })
                                };
                            } else {
                                // SAFETY: `vector`, `wide`, shapes, and `masks` were checked above.
                                unsafe {
                                    cache.run_tree_chunk(
                                        q,
                                        width,
                                        g,
                                        chunk_start,
                                        chunk_limit,
                                        page_base[p],
                                        &page_rows[..n],
                                        &row_totals,
                                        &ancestors,
                                        wide,
                                        &mut local[..n],
                                    );
                                }
                            }
                            for (i, part) in local[..n].iter().enumerate() {
                                // SAFETY: each `(p, g, chunk)` task writes its own disjoint slot per row `i`.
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

#[cfg(test)]
mod probe;
#[cfg(test)]
mod record_bits;
#[cfg(test)]
mod tests;
