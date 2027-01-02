//! Prefix sealing and generated-tail encoding over [`BlockCodec`] and
//! [`SealIsa`], dispatched once per call from cached CPU feature flags and
//! obeying `Simd`.
use std::{marker::PhantomData, mem::MaybeUninit, sync::OnceLock};

use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use super::codec::{Avx2Seal, Avx512Seal};
use super::{
    Format, Q8_SCALES, RECORD, RECORD_BLOCKS, Records, SPATIAL, Storage, TAIL_BLOCKS, TAIL_RECORD, TEMPORAL, VALUE,
    codec::{BlockCodec, Q4Codec, Q8Codec, Q16Codec, ScalarSeal, SealIsa, each_block},
    rotation,
};
use crate::{kernels::Simd, team::SharedMut};

const SEAL_CHUNK: usize = 256;

/// Cached ISA capabilities for split-KV sealing, tail appending, and decode
/// dispatch (detected once per process).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum KvIsa {
    /// AVX-512F + AVX2 + FMA (`x86_64`).
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// AVX2 + FMA (`x86_64`).
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// Baseline NEON (`aarch64`).
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// Portable scalar fallback.
    Scalar,
}

impl KvIsa {
    #[inline]
    fn host() -> Self {
        static HOST: OnceLock<KvIsa> = OnceLock::new();
        *HOST.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    if std::is_x86_feature_detected!("avx512f") {
                        return Self::Avx512;
                    }
                    return Self::Avx2;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                return Self::Neon;
            }
            #[allow(unreachable_code)]
            Self::Scalar
        })
    }

    /// Resolves the split-KV ISA permitted by `simd` on this host.
    #[inline]
    pub(super) fn for_simd(simd: Simd) -> Self {
        match simd {
            Simd::Scalar => Self::Scalar,
            Simd::Auto => Self::host(),
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => match Self::host() {
                Self::Avx512 | Self::Avx2 => Self::Avx2,
                Self::Scalar => Self::Scalar,
            },
            #[cfg(target_arch = "aarch64")]
            Simd::Neon => Self::Neon,
            _ => Self::Scalar,
        }
    }

    /// Whether `simd` selects a native vector path (`Avx512`, `Avx2`, or `Neon`).
    #[inline]
    pub(super) fn has_native_vector(simd: Simd) -> bool {
        Self::for_simd(simd) != Self::Scalar
    }
}

/// Gathers KV group `g` from a single row's expanded keys (`[2 * groups][64]`)
/// and unique values (`[groups][64]`) into `dst`, validating shared temporal
/// GQA keys and finiteness and optionally rotating every 32-element block.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
unsafe fn gather_group_row<S: SealIsa>(
    k_row: &[f32],
    v_row: &[f32],
    g: usize,
    rotated: bool,
    dst: &mut [f32; RECORD],
) -> Result<()> {
    let a = 2 * g * 64;
    let b = a + 64;
    ensure!(
        bytemuck::cast_slice::<f32, u32>(&k_row[a..a + 32]) == bytemuck::cast_slice::<f32, u32>(&k_row[b..b + 32]),
        "temporal keys differ inside GQA pair; refusing illegal sharing"
    );
    let value = g * 64;
    dst[TEMPORAL..TEMPORAL + 32].copy_from_slice(&k_row[a..a + 32]);
    dst[SPATIAL[0]..SPATIAL[0] + 32].copy_from_slice(&k_row[a + 32..a + 64]);
    dst[SPATIAL[1]..SPATIAL[1] + 32].copy_from_slice(&k_row[b + 32..b + 64]);
    dst[VALUE..VALUE + 64].copy_from_slice(&v_row[value..value + 64]);
    // SAFETY: the caller enabled `S`'s target features.
    ensure!(unsafe { S::all_finite(dst) }, "nonfinite or incomplete KV group");
    if rotated {
        // SAFETY: the caller enabled `S`'s target features.
        unsafe { S::rotate_blocks(dst, &RECORD_BLOCKS) };
        ensure!(unsafe { S::all_finite(dst) }, "rotated KV group overflows");
    }
    Ok(())
}

/// Gathers one `(group, position)` prefix record into `dst`, validating shared
/// temporal GQA keys and finiteness and optionally rotating every 32-element block.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_record<S: SealIsa>(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    record: usize,
    dst: &mut [f32; RECORD],
) -> Result<()> {
    let (g, t) = (record / prefix_len, record % prefix_len);
    let k_row = &k[t * heads * 64..(t + 1) * heads * 64];
    let v_row = &v[t * groups * 64..(t + 1) * groups * 64];
    // SAFETY: the caller enabled `S`'s target features.
    unsafe { gather_group_row::<S>(k_row, v_row, g, rotated, dst) }
}

/// Reserve exact uninitialized storage of `len` elements without zeroing.
fn uninit_vec<T>(len: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .context("cannot allocate split KV prefix")?;
    Ok(values)
}

/// Allocate empty prefix [`Records`] with exact reserved capacity for `groups * prefix_len` rows.
pub(super) fn alloc_uninit_records(groups: usize, prefix_len: usize, format: Format) -> Result<Records> {
    let count = groups.checked_mul(prefix_len).context("split prefix size overflow")?;
    let elements = count.checked_mul(RECORD).context("split prefix size overflow")?;
    let scales = count.checked_mul(Q8_SCALES).context("split prefix size overflow")?;
    Ok(match format {
        Format::F32 => Records::F32(uninit_vec(elements)?),
        Format::Q8 => Records::Q8 {
            codes: uninit_vec(elements)?,
            scales: uninit_vec(scales)?,
        },
        Format::Q16 => Records::Q16 {
            codes: uninit_vec(elements)?,
            scales: uninit_vec(scales)?,
        },
        Format::Q4 => Records::Q4 {
            codes: uninit_vec(elements / 2)?,
            scales: uninit_vec(scales)?,
        },
    })
}

/// Set the vector lengths of `records` returned by [`alloc_uninit_records`] once
/// every slot across `groups * prefix_len` records has been written.
///
/// # Safety
/// Every element of every record in `0..groups * prefix_len` must be initialized.
pub(super) unsafe fn assume_records_init(records: &mut Records, groups: usize, prefix_len: usize) {
    let count = groups * prefix_len;
    // SAFETY: caller guarantees all reserved prefix slots were written above.
    unsafe {
        match records {
            Records::F32(data) => data.set_len(count * RECORD),
            Records::Q8 { codes, scales } => {
                codes.set_len(count * RECORD);
                scales.set_len(count * Q8_SCALES);
            }
            Records::Q16 { codes, scales } => {
                codes.set_len(count * RECORD);
                scales.set_len(count * Q8_SCALES);
            }
            Records::Q4 { codes, scales } => {
                codes.set_len(count * (RECORD / 2));
                scales.set_len(count * Q8_SCALES);
            }
        }
    }
}

/// Raw disjoint-write handles into the spare capacity of preallocated prefix [`Records`].
enum WriterRecords {
    /// Uncompressed split-FP32 prefix record buffer.
    F32(SharedMut<MaybeUninit<f32>>),
    /// Symmetric INT8 code and BF16 scale prefix buffers.
    Q8 {
        /// INT8 code slots (`groups * prefix_len * RECORD`).
        codes: SharedMut<MaybeUninit<i8>>,
        /// BF16 block scale slots (`groups * prefix_len * Q8_SCALES`).
        scales: SharedMut<MaybeUninit<u16>>,
    },
    /// Symmetric INT16 code and BF16 scale prefix buffers.
    Q16 {
        /// INT16 code slots (`groups * prefix_len * RECORD`).
        codes: SharedMut<MaybeUninit<i16>>,
        /// BF16 block scale slots (`groups * prefix_len * Q8_SCALES`).
        scales: SharedMut<MaybeUninit<u16>>,
    },
    /// Packed 4-bit code and BF16 scale prefix buffers.
    Q4 {
        /// Packed nibble slots (`groups * prefix_len * (RECORD / 2)`).
        codes: SharedMut<MaybeUninit<u8>>,
        /// BF16 block scale slots (`groups * prefix_len * Q8_SCALES`).
        scales: SharedMut<MaybeUninit<u16>>,
    },
}

/// Concurrent writer sealing disjoint pairs of fused prefill rows straight into
/// a preallocated [`super::SplitPrefix`] backing store, optionally skipping an
/// interior patch range (`skip_range`) for LastKV shared reader layers.
pub(crate) struct PrefixWriter<'a> {
    /// Disjoint-write pointers into the backing [`Records`] spare capacity.
    dst: WriterRecords,
    /// Number of physical prefix positions sealed into each KV group.
    prefix_len: usize,
    /// Optional interior `[skip_start, skip_end)` logical rows omitted from physical records.
    skip_range: Option<(usize, usize)>,
    /// Number of GQA KV groups.
    groups: usize,
    /// Whether Walsh-Hadamard block rotation is active.
    rotated: bool,
    /// Resolved sealing vector ISA.
    isa: KvIsa,
    /// Borrows the owning [`Records`] exclusively for `'a`.
    _marker: PhantomData<&'a mut Records>,
}

impl<'a> PrefixWriter<'a> {
    /// Wrap the spare capacity of `records` (allocated by [`alloc_uninit_records`]).
    pub(super) fn new(
        records: &'a mut Records,
        prefix_len: usize,
        skip_range: Option<(usize, usize)>,
        groups: usize,
        rotated: bool,
        isa: KvIsa,
    ) -> Self {
        let dst = match records {
            Records::F32(data) => WriterRecords::F32(SharedMut::new(data.spare_capacity_mut())),
            Records::Q8 { codes, scales } => WriterRecords::Q8 {
                codes: SharedMut::new(codes.spare_capacity_mut()),
                scales: SharedMut::new(scales.spare_capacity_mut()),
            },
            Records::Q16 { codes, scales } => WriterRecords::Q16 {
                codes: SharedMut::new(codes.spare_capacity_mut()),
                scales: SharedMut::new(scales.spare_capacity_mut()),
            },
            Records::Q4 { codes, scales } => WriterRecords::Q4 {
                codes: SharedMut::new(codes.spare_capacity_mut()),
                scales: SharedMut::new(scales.spare_capacity_mut()),
            },
        };
        Self {
            dst,
            prefix_len,
            skip_range,
            groups,
            rotated,
            isa,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn map_row(&self, row: usize) -> Option<usize> {
        match self.skip_range {
            None => Some(row),
            Some((s, _)) if row < s => Some(row),
            Some((s, e)) if row >= e => Some(row - (e - s)),
            Some(_) => None,
        }
    }

    /// Quantize and write logical prefix row `row0` (and `row0 + 1` when `odd` is `Some`)
    /// across all KV groups into the preallocated records, skipping rows inside `skip_range`.
    ///
    /// # Safety
    /// Mapped destination rows must lie in `0..self.prefix_len`. Concurrent callers
    /// must operate on strictly disjoint logical row indices.
    pub(crate) unsafe fn seal_row_pair(
        &self,
        row0: usize,
        k0: &[f32],
        v0: &[f32],
        odd: Option<(&[f32], &[f32])>,
    ) -> Result<()> {
        let dst0 = self.map_row(row0).map(|dst| (dst, k0, v0));
        let dst1 = odd.and_then(|(k1, v1)| self.map_row(row0 + 1).map(|dst| (dst, k1, v1)));
        if dst0.is_none() && dst1.is_none() {
            return Ok(());
        }
        if let Some((d, k, v)) = dst0 {
            debug_assert!(d < self.prefix_len && k.len() == self.groups * 128 && v.len() == self.groups * 64);
        }
        if let Some((d, k, v)) = dst1 {
            debug_assert!(d < self.prefix_len && k.len() == self.groups * 128 && v.len() == self.groups * 64);
        }
        // SAFETY: row bounds and disjointness are guaranteed by the caller.
        unsafe {
            match self.dst {
                WriterRecords::F32(data) => {
                    seal_row_pair_f32(dst0, dst1, self.prefix_len, self.groups, self.rotated, data)
                }
                WriterRecords::Q8 { codes, scales } => seal_row_pair_coded::<Q8Codec>(
                    self.isa,
                    dst0,
                    dst1,
                    self.prefix_len,
                    self.groups,
                    self.rotated,
                    codes,
                    scales,
                ),
                WriterRecords::Q16 { codes, scales } => seal_row_pair_coded::<Q16Codec>(
                    self.isa,
                    dst0,
                    dst1,
                    self.prefix_len,
                    self.groups,
                    self.rotated,
                    codes,
                    scales,
                ),
                WriterRecords::Q4 { codes, scales } => seal_row_pair_coded::<Q4Codec>(
                    self.isa,
                    dst0,
                    dst1,
                    self.prefix_len,
                    self.groups,
                    self.rotated,
                    codes,
                    scales,
                ),
            }
        }
    }
}

/// Write up to two mapped uncompressed split-FP32 rows across all `groups`.
///
/// # Safety
/// Mapped row indices must lie within `0..prefix_len` and be disjoint across concurrent calls.
#[allow(clippy::too_many_arguments)]
unsafe fn seal_row_pair_f32(
    dst0: Option<(usize, &[f32], &[f32])>,
    dst1: Option<(usize, &[f32], &[f32])>,
    prefix_len: usize,
    groups: usize,
    rotated: bool,
    data: SharedMut<MaybeUninit<f32>>,
) -> Result<()> {
    let mut values = [0.0_f32; RECORD];
    for g in 0..groups {
        if let Some((row, k0, v0)) = dst0 {
            let r0 = g * prefix_len + row;
            // SAFETY: `ScalarSeal` needs no target features; caller guarantees disjoint record slot `r0`.
            unsafe {
                gather_group_row::<ScalarSeal>(k0, v0, g, rotated, &mut values)?;
                let dst = data.slice(r0 * RECORD, RECORD);
                std::ptr::copy_nonoverlapping(values.as_ptr(), dst.as_mut_ptr().cast::<f32>(), RECORD);
            }
        }
        if let Some((row, k1, v1)) = dst1 {
            let r1 = g * prefix_len + row;
            // SAFETY: `ScalarSeal` needs no target features; caller guarantees disjoint record slot `r1`.
            unsafe {
                gather_group_row::<ScalarSeal>(k1, v1, g, rotated, &mut values)?;
                let dst = data.slice(r1 * RECORD, RECORD);
                std::ptr::copy_nonoverlapping(values.as_ptr(), dst.as_mut_ptr().cast::<f32>(), RECORD);
            }
        }
    }
    Ok(())
}

/// Encode KV group `g` of one row into uninitialized code and scale record slices.
///
/// # Safety
/// The caller must enable `S`'s target features; `codes_dst.len() == Q8_SCALES * C::CODE_STRIDE`
/// and `scales_dst.len() == Q8_SCALES`.
#[inline(always)]
unsafe fn encode_group_row<S: SealIsa, C: BlockCodec>(
    k_row: &[f32],
    v_row: &[f32],
    g: usize,
    rotated: bool,
    codes_dst: &mut [MaybeUninit<C::Code>],
    scales_dst: &mut [MaybeUninit<u16>],
) -> Result<()> {
    let mut values = [0.0_f32; RECORD];
    // SAFETY: the caller enabled `S`'s target features.
    unsafe { gather_group_row::<S>(k_row, v_row, g, rotated, &mut values)? };
    let mut scales_buf = [0_u16; Q8_SCALES];
    let (val_blocks, _) = values.as_chunks::<32>();
    for (block, vals) in val_blocks.iter().enumerate() {
        let mut block_codes = [C::Code::zeroed(); 32];
        let code_slice = &mut block_codes[..C::CODE_STRIDE];
        // SAFETY: the caller enabled `S`'s target features and `code_slice.len() == C::CODE_STRIDE`.
        scales_buf[block] = unsafe { C::seal_block::<S>(vals, code_slice)? };
        // SAFETY: `codes_dst` covers all `Q8_SCALES * C::CODE_STRIDE` slots and does not alias `block_codes`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code_slice.as_ptr(),
                codes_dst.as_mut_ptr().add(block * C::CODE_STRIDE).cast::<C::Code>(),
                C::CODE_STRIDE,
            );
        }
    }
    // SAFETY: `scales_dst` covers all `Q8_SCALES` slots and does not alias `scales_buf`.
    unsafe {
        std::ptr::copy_nonoverlapping(scales_buf.as_ptr(), scales_dst.as_mut_ptr().cast::<u16>(), Q8_SCALES);
    }
    Ok(())
}

/// Quantize up to two mapped rows across all `groups` using `S` and `C`.
///
/// # Safety
/// The caller must enable `S`'s target features, and mapped row indices must be
/// in bounds of `0..prefix_len` and disjoint across concurrent calls.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_row_pair_with<S: SealIsa, C: BlockCodec>(
    dst0: Option<(usize, &[f32], &[f32])>,
    dst1: Option<(usize, &[f32], &[f32])>,
    prefix_len: usize,
    groups: usize,
    rotated: bool,
    codes: SharedMut<MaybeUninit<C::Code>>,
    scales: SharedMut<MaybeUninit<u16>>,
) -> Result<()> {
    let rec_stride = Q8_SCALES * C::CODE_STRIDE;
    for g in 0..groups {
        if let Some((row, k0, v0)) = dst0 {
            let r0 = g * prefix_len + row;
            // SAFETY: caller guarantees `r0` is in bounds and uniquely owned, and `S` is enabled.
            unsafe {
                let c0 = codes.slice(r0 * rec_stride, rec_stride);
                let s0 = scales.slice(r0 * Q8_SCALES, Q8_SCALES);
                encode_group_row::<S, C>(k0, v0, g, rotated, c0, s0)?;
            }
        }
        if let Some((row, k1, v1)) = dst1 {
            let r1 = g * prefix_len + row;
            // SAFETY: caller guarantees `r1` is in bounds and uniquely owned, and `S` is enabled.
            unsafe {
                let c1 = codes.slice(r1 * rec_stride, rec_stride);
                let s1 = scales.slice(r1 * Q8_SCALES, Q8_SCALES);
                encode_group_row::<S, C>(k1, v1, g, rotated, c1, s1)?;
            }
        }
    }
    Ok(())
}

/// AVX2 entry point for [`seal_row_pair_with`].
///
/// # Safety
/// The CPU must support `avx2`, and mapped row indices must be in bounds and disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_row_pair_avx2<C: BlockCodec>(
    dst0: Option<(usize, &[f32], &[f32])>,
    dst1: Option<(usize, &[f32], &[f32])>,
    prefix_len: usize,
    groups: usize,
    rotated: bool,
    codes: SharedMut<MaybeUninit<C::Code>>,
    scales: SharedMut<MaybeUninit<u16>>,
) -> Result<()> {
    // SAFETY: `avx2` is enabled on this function; caller guarantees bounds and disjointness.
    unsafe { seal_row_pair_with::<Avx2Seal, C>(dst0, dst1, prefix_len, groups, rotated, codes, scales) }
}

/// AVX-512F entry point for [`seal_row_pair_with`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`, and mapped row indices must be in bounds and disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_row_pair_avx512<C: BlockCodec>(
    dst0: Option<(usize, &[f32], &[f32])>,
    dst1: Option<(usize, &[f32], &[f32])>,
    prefix_len: usize,
    groups: usize,
    rotated: bool,
    codes: SharedMut<MaybeUninit<C::Code>>,
    scales: SharedMut<MaybeUninit<u16>>,
) -> Result<()> {
    // SAFETY: `avx2` and `avx512f` are enabled on this function; caller guarantees bounds and disjointness.
    unsafe { seal_row_pair_with::<Avx512Seal, C>(dst0, dst1, prefix_len, groups, rotated, codes, scales) }
}

/// Dispatch [`seal_row_pair_with`] over `isa` for codec `C`.
///
/// # Safety
/// Mapped row indices must lie within `0..prefix_len` and be disjoint across concurrent calls.
#[allow(clippy::too_many_arguments)]
unsafe fn seal_row_pair_coded<C: BlockCodec>(
    isa: KvIsa,
    dst0: Option<(usize, &[f32], &[f32])>,
    dst1: Option<(usize, &[f32], &[f32])>,
    prefix_len: usize,
    groups: usize,
    rotated: bool,
    codes: SharedMut<MaybeUninit<C::Code>>,
    scales: SharedMut<MaybeUninit<u16>>,
) -> Result<()> {
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `KvIsa::Avx512` guarantees AVX2 + AVX-512F; caller guarantees bounds and disjointness.
        KvIsa::Avx512 => unsafe { seal_row_pair_avx512::<C>(dst0, dst1, prefix_len, groups, rotated, codes, scales) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `KvIsa::Avx2` guarantees AVX2; caller guarantees bounds and disjointness.
        KvIsa::Avx2 => unsafe { seal_row_pair_avx2::<C>(dst0, dst1, prefix_len, groups, rotated, codes, scales) },
        // SAFETY: `ScalarSeal` requires no target features; caller guarantees bounds and disjointness.
        _ => unsafe { seal_row_pair_with::<ScalarSeal, C>(dst0, dst1, prefix_len, groups, rotated, codes, scales) },
    }
}

/// Quantizes one parallel chunk of prefix records starting at `base_record`.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_chunk<S: SealIsa, C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [C::Code],
    scales: &mut [u16],
) -> Result<()> {
    let rec_stride = Q8_SCALES * C::CODE_STRIDE;
    for (i, (rec_dst, rec_scales)) in dst
        .chunks_exact_mut(rec_stride)
        .zip(scales.chunks_exact_mut(Q8_SCALES))
        .enumerate()
    {
        let mut values = [0.0_f32; RECORD];
        // SAFETY: the caller enabled `S`'s target features.
        unsafe { gather_record::<S>(k, v, prefix_len, heads, groups, rotated, base_record + i, &mut values)? };
        let (val_blocks, _) = values.as_chunks::<32>();
        for ((codes, vals), scale_out) in rec_dst
            .chunks_exact_mut(C::CODE_STRIDE)
            .zip(val_blocks)
            .zip(rec_scales.iter_mut())
        {
            // SAFETY: the caller enabled `S`'s target features and `codes.len() == C::CODE_STRIDE`.
            *scale_out = unsafe { C::seal_block::<S>(vals, codes)? };
        }
    }
    Ok(())
}

/// AVX2 entry point for [`seal_chunk`].
///
/// # Safety
/// The CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_chunk_avx2<C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [C::Code],
    scales: &mut [u16],
) -> Result<()> {
    // SAFETY: `avx2` is enabled on this function.
    unsafe { seal_chunk::<Avx2Seal, C>(k, v, prefix_len, heads, groups, rotated, base_record, dst, scales) }
}

/// AVX-512F entry point for [`seal_chunk`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn seal_chunk_avx512<C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    base_record: usize,
    dst: &mut [C::Code],
    scales: &mut [u16],
) -> Result<()> {
    // SAFETY: `avx2` and `avx512f` are enabled on this function.
    unsafe { seal_chunk::<Avx512Seal, C>(k, v, prefix_len, heads, groups, rotated, base_record, dst, scales) }
}

fn seal_coded<C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    rotated: bool,
    isa: KvIsa,
) -> Result<(Vec<C::Code>, Vec<u16>)> {
    let count = groups * prefix_len;
    let rec_stride = Q8_SCALES * C::CODE_STRIDE;
    let mut codes = bytemuck::zeroed_vec::<C::Code>(count * rec_stride);
    let mut scales = vec![0_u16; count * Q8_SCALES];
    codes
        .par_chunks_mut(SEAL_CHUNK * rec_stride)
        .zip(scales.par_chunks_mut(SEAL_CHUNK * Q8_SCALES))
        .enumerate()
        .try_for_each(|(chunk, (dst, chunk_scales))| {
            let base = chunk * SEAL_CHUNK;
            match isa {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `KvIsa::Avx512` guarantees AVX2 + AVX-512F.
                KvIsa::Avx512 => unsafe {
                    seal_chunk_avx512::<C>(k, v, prefix_len, heads, groups, rotated, base, dst, chunk_scales)
                },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `KvIsa::Avx2` guarantees AVX2.
                KvIsa::Avx2 => unsafe {
                    seal_chunk_avx2::<C>(k, v, prefix_len, heads, groups, rotated, base, dst, chunk_scales)
                },
                // SAFETY: `ScalarSeal` requires no target features.
                _ => unsafe {
                    seal_chunk::<ScalarSeal, C>(k, v, prefix_len, heads, groups, rotated, base, dst, chunk_scales)
                },
            }
        })?;
    Ok((codes, scales))
}

/// Seals `prefix_len` compact key/value positions across `groups` KV groups
/// into split `storage` records using the vector ISA permitted by `simd`.
pub(super) fn seal_records(
    k: &[f32],
    v: &[f32],
    prefix_len: usize,
    heads: usize,
    groups: usize,
    storage: Storage,
    simd: Simd,
) -> Result<Records> {
    let isa = KvIsa::for_simd(simd);
    match storage.format {
        Format::F32 => {
            let count = groups * prefix_len;
            let mut data = vec![0.0_f32; count * RECORD];
            data.par_chunks_mut(RECORD).enumerate().try_for_each(|(record, dst)| {
                let mut values = [0.0; RECORD];
                // SAFETY: `ScalarSeal` requires no target features.
                unsafe {
                    gather_record::<ScalarSeal>(k, v, prefix_len, heads, groups, storage.rotated, record, &mut values)?
                };
                dst.copy_from_slice(&values);
                Ok::<_, anyhow::Error>(())
            })?;
            Ok(Records::F32(data))
        }
        Format::Q8 => {
            let (codes, scales) = seal_coded::<Q8Codec>(k, v, prefix_len, heads, groups, storage.rotated, isa)?;
            Ok(Records::Q8 { codes, scales })
        }
        Format::Q16 => {
            let (codes, scales) = seal_coded::<Q16Codec>(k, v, prefix_len, heads, groups, storage.rotated, isa)?;
            Ok(Records::Q16 { codes, scales })
        }
        Format::Q4 => {
            let (codes, scales) = seal_coded::<Q4Codec>(k, v, prefix_len, heads, groups, storage.rotated, isa)?;
            Ok(Records::Q4 { codes, scales })
        }
    }
}

/// Encodes one generated tail position across all `kv_heads` groups using `S`.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn push_tail<S: SealIsa, C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [C::Code],
    scales: &mut [u16],
) {
    let blocks = TAIL_RECORD / 32;
    let rec_stride = blocks * C::CODE_STRIDE;
    for g in 0..kv_heads {
        let mut values = [0.0_f32; TAIL_RECORD];
        values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
        values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
        if rotated {
            // SAFETY: the caller enabled `S`'s target features.
            unsafe { S::rotate_blocks(&mut values, &TAIL_BLOCKS) };
        }
        let record = g * tail_capacity + tail_len;
        let at = record * rec_stride;
        let (val_blocks, _) = values.as_chunks::<32>();
        for (block, (dst, vals)) in codes[at..at + rec_stride]
            .chunks_exact_mut(C::CODE_STRIDE)
            .zip(val_blocks)
            .enumerate()
        {
            // SAFETY: the caller enabled `S`'s target features and `dst.len() == C::CODE_STRIDE`.
            scales[record * blocks + block] = unsafe { C::tail_block::<S>(vals, dst) };
        }
    }
}

/// AVX2 entry point for [`push_tail`].
///
/// # Safety
/// The CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_tail_avx2<C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [C::Code],
    scales: &mut [u16],
) {
    // SAFETY: `avx2` is enabled on this function.
    unsafe { push_tail::<Avx2Seal, C>(k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales) }
}

/// AVX-512F entry point for [`push_tail`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn push_tail_avx512<C: BlockCodec>(
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [C::Code],
    scales: &mut [u16],
) {
    // SAFETY: `avx2` and `avx512f` are enabled on this function.
    unsafe { push_tail::<Avx512Seal, C>(k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales) }
}

#[allow(clippy::too_many_arguments)]
fn push_tail_coded<C: BlockCodec>(
    isa: KvIsa,
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    codes: &mut [C::Code],
    scales: &mut [u16],
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `KvIsa::Avx512` guarantees AVX2 + AVX-512F.
        KvIsa::Avx512 => unsafe {
            push_tail_avx512::<C>(k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `KvIsa::Avx2` guarantees AVX2.
        KvIsa::Avx2 => unsafe {
            push_tail_avx2::<C>(k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        },
        // SAFETY: `ScalarSeal` requires no target features.
        _ => unsafe {
            push_tail::<ScalarSeal, C>(k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        },
    }
}

/// Encodes and appends one generated key/value position at `tail_len` across
/// `kv_heads` groups using the vector ISA permitted by `simd`.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_unique_tail(
    tail: &mut Records,
    k: &[f32],
    v: &[f32],
    kv_heads: usize,
    tail_capacity: usize,
    tail_len: usize,
    rotated: bool,
    simd: Simd,
) {
    let isa = KvIsa::for_simd(simd);
    match tail {
        Records::F32(d) => {
            for g in 0..kv_heads {
                let mut values = [0.0_f32; TAIL_RECORD];
                values[..64].copy_from_slice(&k[g * 64..(g + 1) * 64]);
                values[64..].copy_from_slice(&v[g * 64..(g + 1) * 64]);
                if rotated {
                    each_block(&mut values, &TAIL_BLOCKS, rotation::rotate);
                }
                let at = (g * tail_capacity + tail_len) * TAIL_RECORD;
                d[at..at + TAIL_RECORD].copy_from_slice(&values);
            }
        }
        Records::Q8 { codes, scales } => {
            push_tail_coded::<Q8Codec>(isa, k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        }
        Records::Q16 { codes, scales } => {
            push_tail_coded::<Q16Codec>(isa, k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        }
        Records::Q4 { codes, scales } => {
            push_tail_coded::<Q4Codec>(isa, k, v, kv_heads, tail_capacity, tail_len, rotated, codes, scales);
        }
    }
}
