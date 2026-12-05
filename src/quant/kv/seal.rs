//! Prefix sealing and generated-tail encoding over [`BlockCodec`] and
//! [`SealIsa`], dispatched once per call from cached CPU feature flags and
//! obeying `Simd`.
use std::sync::OnceLock;

use anyhow::{Result, ensure};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use super::codec::{Avx2Seal, Avx512Seal};
use super::{
    Format, Q8_SCALES, RECORD, RECORD_BLOCKS, Records, SPATIAL, Storage, TAIL_BLOCKS, TAIL_RECORD, TEMPORAL, VALUE,
    codec::{BlockCodec, Q4Codec, Q8Codec, Q16Codec, ScalarSeal, SealIsa, each_block},
    rotation,
};
use crate::kernels::Simd;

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

/// Gathers one `(group, position)` prefix record into `dst`, validating shared
/// temporal GQA keys and finiteness and optionally rotating every 32-element block.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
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
    // SAFETY: the caller enabled `S`'s target features.
    ensure!(unsafe { S::all_finite(dst) }, "nonfinite or incomplete KV group");
    if rotated {
        // SAFETY: the caller enabled `S`'s target features.
        unsafe { S::rotate_blocks(dst, &RECORD_BLOCKS) };
        ensure!(unsafe { S::all_finite(dst) }, "rotated KV group overflows");
    }
    Ok(())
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
