//! Dot-product kernels of the quantized layer: the single- and multi-row
//! decode dots per code type and instruction set, and their selection.

use std::sync::OnceLock;

type DotQ<C> = fn(&[f32], &[C], &[f32]) -> f32;
/// `out[r] = dot(x[r * stride..], codes, scales)` for `rows <= 12`, bitwise
/// the single-row [`DotQ`] per row, decoding the weights once.
type DotRowsQ<C> = fn(&[f32], usize, usize, &[C], &[f32], &mut [f32]);
/// Single-row dot product for 4-bit asymmetric group-32 packed weights
/// (`packed`: `in_dim / 2` bytes, `sz`: `in_dim / 32` interleaved BF16
/// `(scale_low16, zero_high16)` words).
type DotU4G32 = fn(&[f32], &[u8], &[u32]) -> f32;
/// Multi-row dot product (`rows <= 12`) for 4-bit asymmetric group-32 weights,
/// decoding each 32-weight block once across all rows.
type DotRowsU4G32 = fn(&[f32], usize, usize, &[u8], &[u32], &mut [f32]);

/// A multi-row dot kernel, where the backend has one.
#[derive(Clone, Copy)]
pub(super) enum DotRows {
    I8(DotRowsQ<i8>),
    I16(DotRowsQ<i16>),
    U4G32(DotRowsU4G32),
    None,
}

/// The single-row dot kernel, selected once per matrix.
#[derive(Clone, Copy)]
pub(super) enum Dot {
    I8(DotQ<i8>),
    I16(DotQ<i16>),
    U4G32(DotU4G32),
}

/// Cached vector ISA level for quantized row decode and dequantization,
/// detected once per process and respecting explicit `Simd` overrides.
#[derive(Clone, Copy, PartialEq, Eq)]
enum QuantIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl QuantIsa {
    #[inline]
    fn host() -> Self {
        static HOST: OnceLock<QuantIsa> = OnceLock::new();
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

    #[inline]
    fn for_simd(simd: crate::kernels::Simd) -> Self {
        match simd {
            crate::kernels::Simd::Scalar => Self::Scalar,
            crate::kernels::Simd::Auto => Self::host(),
            #[cfg(target_arch = "x86_64")]
            crate::kernels::Simd::Avx2 => match Self::host() {
                Self::Avx512 | Self::Avx2 => Self::Avx2,
                Self::Scalar => Self::Scalar,
            },
            #[cfg(target_arch = "aarch64")]
            crate::kernels::Simd::Neon => Self::Neon,
            _ => Self::Scalar,
        }
    }
}

/// `output[k] = fl(codes[k] * scales[k / group])`, bitwise identical to scalar
/// dequantization on every backend and obeying `simd`.
pub(super) fn fill_row<C: crate::simd::QCode>(
    codes: &[C],
    scales: &[f32],
    group: usize,
    output: &mut [f32],
    simd: crate::kernels::Simd,
) {
    debug_assert_eq!(codes.len(), output.len());
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx512` guarantees AVX-512F; slice lengths match.
        QuantIsa::Avx512 => unsafe { fill_row_avx512(codes, scales, group, output) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx2` guarantees AVX2; slice lengths match.
        QuantIsa::Avx2 => unsafe { fill_row_avx2(codes, scales, group, output) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64; slice lengths match.
        QuantIsa::Neon => unsafe { fill_row_simd::<crate::simd::Neon, C>(codes, scales, group, output) },
        QuantIsa::Scalar => {
            for ((code_chunk, &scale), out_chunk) in codes.chunks(group).zip(scales).zip(output.chunks_mut(group)) {
                for (dst, &code) in out_chunk.iter_mut().zip(code_chunk) {
                    *dst = code.to_f32() * scale;
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn fill_row_simd<S: crate::simd::Simd, C: crate::simd::QCode>(
    codes: &[C],
    scales: &[f32],
    group: usize,
    output: &mut [f32],
) {
    unsafe {
        for ((code_chunk, &scale), out_chunk) in codes.chunks(group).zip(scales).zip(output.chunks_mut(group)) {
            let s = S::splat(scale);
            let mut i = 0;
            while i + 8 <= code_chunk.len() {
                S::store(
                    out_chunk.as_mut_ptr().add(i),
                    S::mul(C::load8::<S>(code_chunk.as_ptr().add(i)), s),
                );
                i += 8;
            }
            while i < code_chunk.len() {
                out_chunk[i] = code_chunk[i].to_f32() * scale;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_row_avx2<C: crate::simd::QCode>(codes: &[C], scales: &[f32], group: usize, output: &mut [f32]) {
    unsafe { fill_row_simd::<crate::simd::Avx2, C>(codes, scales, group, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fill_row_avx512<C: crate::simd::QCode>(codes: &[C], scales: &[f32], group: usize, output: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        for ((code_chunk, &scale), out_chunk) in codes.chunks(group).zip(scales).zip(output.chunks_mut(group)) {
            let s = _mm512_set1_ps(scale);
            let mut i = 0;
            while i + 16 <= code_chunk.len() {
                _mm512_storeu_ps(
                    out_chunk.as_mut_ptr().add(i),
                    _mm512_mul_ps(C::load16_avx512(code_chunk.as_ptr().add(i)), s),
                );
                i += 16;
            }
            while i < code_chunk.len() {
                out_chunk[i] = code_chunk[i].to_f32() * scale;
                i += 1;
            }
        }
    }
}

/// The dot kernel for code type `C`, `group` and the selected backend.
pub(super) fn select_dot<C: crate::simd::QCode>(group: usize, simd: crate::kernels::Simd) -> DotQ<C> {
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        QuantIsa::Avx512 => match group {
            // SAFETY (all): `QuantIsa::Avx512` guarantees AVX2/FMA/AVX512F.
            32 => |x, c, s| unsafe { dot_q_avx512::<C, 32>(x, c, s) },
            64 => |x, c, s| unsafe { dot_q_avx512::<C, 64>(x, c, s) },
            _ => |x, c, s| unsafe { dot_q_avx512::<C, 128>(x, c, s) },
        },
        #[cfg(target_arch = "x86_64")]
        QuantIsa::Avx2 => match group {
            // SAFETY (all): `QuantIsa::Avx2` guarantees AVX2/FMA.
            32 => |x, c, s| unsafe { dot_q_avx2::<C, 32>(x, c, s) },
            64 => |x, c, s| unsafe { dot_q_avx2::<C, 64>(x, c, s) },
            _ => |x, c, s| unsafe { dot_q_avx2::<C, 128>(x, c, s) },
        },
        #[cfg(target_arch = "aarch64")]
        QuantIsa::Neon => match group {
            // SAFETY (all): NEON is baseline on aarch64.
            32 => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 32>(x, c, s) },
            64 => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 64>(x, c, s) },
            _ => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 128>(x, c, s) },
        },
        QuantIsa::Scalar => match group {
            32 => dot_q_scalar::<C, 32>,
            64 => dot_q_scalar::<C, 64>,
            _ => dot_q_scalar::<C, 128>,
        },
    }
}

/// The multi-row dot for code type `C`, `group` and the selected backend
/// (vector backends only; the scalar path keeps per-row dots).
pub(super) fn select_dot_rows<C: crate::simd::QCode>(group: usize, simd: crate::kernels::Simd) -> Option<DotRowsQ<C>> {
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        // Under `Auto` with AVX-512F, 16-lane ZMM ops decode each 32-element
        // weight block in two loads and fit all 1..=12 rows in 2..=24 ZMM
        // accumulators, bitwise identical to `dot_rows_avx2`.
        QuantIsa::Avx512 => Some(match group {
            // SAFETY (all): `QuantIsa::Avx512` guarantees AVX2/FMA/AVX512F.
            32 => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 32>(x, st, n, c, s, o) },
            64 => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 64>(x, st, n, c, s, o) },
            _ => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 128>(x, st, n, c, s, o) },
        }),
        #[cfg(target_arch = "x86_64")]
        QuantIsa::Avx2 => Some(match group {
            // SAFETY (all): `QuantIsa::Avx2` guarantees AVX2/FMA.
            32 => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 32>(x, st, n, c, s, o) },
            64 => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 64>(x, st, n, c, s, o) },
            _ => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 128>(x, st, n, c, s, o) },
        }),
        #[cfg(target_arch = "aarch64")]
        QuantIsa::Neon => Some(match group {
            // SAFETY (all): NEON is baseline on aarch64.
            32 => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 32>(x, st, n, c, s, o) },
            64 => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 64>(x, st, n, c, s, o) },
            _ => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 128>(x, st, n, c, s, o) },
        }),
        QuantIsa::Scalar => {
            let _ = group;
            None
        }
    }
}

/// Single-pass `1..=12` rows: `1..=4` keep weights and accumulators in
/// registers; `5..=12` buffer unpacked weights in L1 and accumulate in
/// zero-spill row blocks.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dot_rows<S: crate::simd::Simd, C: crate::simd::QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32],
) {
    use crate::simd::{dot_q_rows, dot_q_rows_buffered};
    debug_assert!((1..=crate::head_screen::MAX_ROWS).contains(&rows));
    debug_assert!(out.len() >= rows);
    unsafe {
        match rows {
            1 => out[0] = dot_q_rows::<S, C, G, 1>(x, stride, codes, scales)[0],
            2 => out[..2].copy_from_slice(&dot_q_rows::<S, C, G, 2>(x, stride, codes, scales)),
            3 => out[..3].copy_from_slice(&dot_q_rows::<S, C, G, 3>(x, stride, codes, scales)),
            4 => out[..4].copy_from_slice(&dot_q_rows::<S, C, G, 4>(x, stride, codes, scales)),
            _ => dot_q_rows_buffered::<S, C, G>(x, stride, rows, codes, scales, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows_avx2<C: crate::simd::QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32],
) {
    unsafe { dot_rows::<crate::simd::Avx2, C, G>(x, stride, rows, codes, scales, out) }
}

/// All `1..=12` rows in a single weight pass using 16-lane AVX-512F (at most
/// 24 accumulator ZMMs + 2 weight ZMMs + scale), bitwise identical to
/// `dot_rows_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_rows_avx512<C: crate::simd::QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32],
) {
    use crate::simd::dot_q_rows_avx512;
    debug_assert!((1..=crate::head_screen::MAX_ROWS).contains(&rows));
    debug_assert!(out.len() >= rows);
    unsafe {
        match rows {
            1 => out[0] = dot_q_rows_avx512::<C, G, 1>(x, stride, codes, scales)[0],
            2 => out[..2].copy_from_slice(&dot_q_rows_avx512::<C, G, 2>(x, stride, codes, scales)),
            3 => out[..3].copy_from_slice(&dot_q_rows_avx512::<C, G, 3>(x, stride, codes, scales)),
            4 => out[..4].copy_from_slice(&dot_q_rows_avx512::<C, G, 4>(x, stride, codes, scales)),
            5 => out[..5].copy_from_slice(&dot_q_rows_avx512::<C, G, 5>(x, stride, codes, scales)),
            6 => out[..6].copy_from_slice(&dot_q_rows_avx512::<C, G, 6>(x, stride, codes, scales)),
            7 => out[..7].copy_from_slice(&dot_q_rows_avx512::<C, G, 7>(x, stride, codes, scales)),
            8 => out[..8].copy_from_slice(&dot_q_rows_avx512::<C, G, 8>(x, stride, codes, scales)),
            9 => out[..9].copy_from_slice(&dot_q_rows_avx512::<C, G, 9>(x, stride, codes, scales)),
            10 => out[..10].copy_from_slice(&dot_q_rows_avx512::<C, G, 10>(x, stride, codes, scales)),
            11 => out[..11].copy_from_slice(&dot_q_rows_avx512::<C, G, 11>(x, stride, codes, scales)),
            _ => out[..12].copy_from_slice(&dot_q_rows_avx512::<C, G, 12>(x, stride, codes, scales)),
        }
    }
}

/// About two equal channel blocks per pool thread (multiples of 4 channels):
/// small decode matrices finish in one or two rounds without idle threads.
pub(super) fn balanced_tasks(channels: usize) -> usize {
    let target = 2 * crate::team::threads();
    let per = channels.div_ceil(target).next_multiple_of(4).max(4);
    channels.div_ceil(per)
}

/// Output base pointer shared by tasks that write disjoint elements.
#[derive(Clone, Copy)]
pub(super) struct OutputPtr(pub(super) *mut f32);
// SAFETY: tasks write disjoint (row, channel) elements of one exclusive borrow.
unsafe impl Send for OutputPtr {}
unsafe impl Sync for OutputPtr {}
impl OutputPtr {
    /// The base pointer.
    pub(super) fn get(self) -> *mut f32 {
        self.0
    }
}

/// Address of an exclusive output buffer for disjoint writes from tasks.
pub(super) fn output_ptr(output: &OutputCell) -> *mut f32 {
    output.0
}
/// `Sync` wrapper so the write closure can be shared across tasks.
pub(super) struct OutputCell(pub(super) *mut f32);
// SAFETY: see OutputPtr.
unsafe impl Send for OutputCell {}
unsafe impl Sync for OutputCell {}

/// `kernels::dot_scalar` over `fl(code * scale)` weights, same iterator sum.
fn dot_q_scalar<C: crate::simd::QCode, const G: usize>(x: &[f32], codes: &[C], scales: &[f32]) -> f32 {
    x.iter()
        .zip(codes)
        .enumerate()
        .map(|(k, (value, &code))| value * (code.to_f32() * scales[k / G]))
        .sum()
}

/// `kernels::x86::dot_avx2` over `fl(code * scale)` weights: the generic
/// `simd::dot_q` (same phase accumulators, tree and tails) under AVX2/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q_avx2<C: crate::simd::QCode, const G: usize>(x: &[f32], codes: &[C], scales: &[f32]) -> f32 {
    unsafe { crate::simd::dot_q::<crate::simd::Avx2, C, G>(x, codes, scales) }
}

/// 16-lane AVX-512F [`dot_q_avx2`]: bitwise identical, half the dequant and
/// FMA instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_q_avx512<C: crate::simd::QCode, const G: usize>(x: &[f32], codes: &[C], scales: &[f32]) -> f32 {
    unsafe { crate::simd::dot_q_rows_avx512::<C, G, 1>(x, 0, codes, scales)[0] }
}

// ---------------------------------------------------------------------------
// 4-bit asymmetric group-32 (split-half packing: byte j = q[j] | q[j+16]<<4)
// ---------------------------------------------------------------------------

/// Unpacks `(scale, zero)` FP32 pair from an interleaved BF16 `u32` word
/// (`low 16 bits = scale_bf16`, `high 16 bits = zero_bf16`).
#[inline(always)]
pub(super) fn unpack_bf16_sz(word: u32) -> (f32, f32) {
    (
        f32::from_bits((word & 0xFFFF) << 16),
        f32::from_bits(word & 0xFFFF_0000),
    )
}

/// Packs `(scale_bf16, zero_bf16)` into one `u32` word.
#[inline(always)]
pub(super) fn pack_bf16_sz(scale_bf16: u16, zero_bf16: u16) -> u32 {
    (scale_bf16 as u32) | ((zero_bf16 as u32) << 16)
}

/// Reconstructs one row of 4-bit asymmetric group-32 weights:
/// `output[g * 32 + j] = fl(q_lo * scale + zero)` and
/// `output[g * 32 + 16 + j] = fl(q_hi * scale + zero)`, bitwise identical across
/// every backend and obeying `simd`.
pub(super) fn fill_row_u4g32(packed: &[u8], sz: &[u32], output: &mut [f32], simd: crate::kernels::Simd) {
    debug_assert_eq!(packed.len() * 2, output.len());
    debug_assert_eq!(sz.len() * 32, output.len());
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx512` guarantees AVX-512F + FMA; slice lengths checked above.
        QuantIsa::Avx512 => unsafe { fill_row_u4g32_avx512(packed, sz, output) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx2` guarantees AVX2 + FMA; slice lengths checked above.
        QuantIsa::Avx2 => unsafe { fill_row_u4g32_avx2(packed, sz, output) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64; slice lengths checked above.
        QuantIsa::Neon => unsafe { fill_row_u4g32_simd::<crate::simd::Neon>(packed, sz, output) },
        QuantIsa::Scalar => {
            for (g, (&word, bytes)) in sz.iter().zip(packed.chunks_exact(16)).enumerate() {
                let (scale, zero) = unpack_bf16_sz(word);
                let dst = &mut output[g * 32..(g + 1) * 32];
                for j in 0..16 {
                    let b = bytes[j];
                    dst[j] = ((b & 0x0F) as f32).mul_add(scale, zero);
                    dst[16 + j] = ((b >> 4) as f32).mul_add(scale, zero);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn fill_row_u4g32_simd<S: crate::simd::Simd>(packed: &[u8], sz: &[u32], output: &mut [f32]) {
    unsafe {
        let p_ptr = packed.as_ptr();
        let o_ptr = output.as_mut_ptr();
        for (g, &word) in sz.iter().enumerate() {
            let (scale, zero) = unpack_bf16_sz(word);
            let sv = S::splat(scale);
            let zv = S::splat(zero);
            let q = S::load_u4x32(p_ptr.add(g * 16));
            for (j, qv) in q.into_iter().enumerate() {
                S::store(o_ptr.add(g * 32 + 8 * j), S::fma(qv, sv, zv));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_row_u4g32_avx2(packed: &[u8], sz: &[u32], output: &mut [f32]) {
    unsafe { fill_row_u4g32_simd::<crate::simd::Avx2>(packed, sz, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fill_row_u4g32_avx512(packed: &[u8], sz: &[u32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let p_ptr = packed.as_ptr();
        let o_ptr = output.as_mut_ptr();
        for (g, &word) in sz.iter().enumerate() {
            let (scale, zero) = unpack_bf16_sz(word);
            let sv = _mm512_set1_ps(scale);
            let zv = _mm512_set1_ps(zero);
            let raw = _mm_loadu_si128(p_ptr.add(g * 16).cast());
            let lo = _mm_and_si128(raw, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let w_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), sv, zv);
            let w_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), sv, zv);
            _mm512_storeu_ps(o_ptr.add(g * 32), w_lo);
            _mm512_storeu_ps(o_ptr.add(g * 32 + 16), w_hi);
        }
    }
}

/// Selects the single-row dot kernel for 4-bit asymmetric group-32 weights.
/// Every vector ISA (`Avx512`, `Avx2`, `Neon`) uses the exact same `simd::dot`
/// `(a0 + a1) + (a2 + a3)` accumulator tree and agrees bit-for-bit with
/// `simd::Portable`; `Scalar` uses `kernels::dot_scalar`'s ascending sum.
pub(super) fn select_dot_u4g32(simd: crate::kernels::Simd) -> DotU4G32 {
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx512` guarantees AVX2/FMA/AVX512F.
        QuantIsa::Avx512 => |x, p, sz| unsafe { dot_u4g32_avx512(x, p, sz) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx2` guarantees AVX2/FMA.
        QuantIsa::Avx2 => |x, p, sz| unsafe { dot_u4g32_avx2(x, p, sz) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64.
        QuantIsa::Neon => |x, p, sz| unsafe { crate::simd::dot_u4g32_rows::<crate::simd::Neon, 1>(x, 0, p, sz)[0] },
        QuantIsa::Scalar => dot_u4g32_scalar,
    }
}

/// Selects the multi-row dot kernel for 4-bit asymmetric group-32 weights.
pub(super) fn select_dot_rows_u4g32(simd: crate::kernels::Simd) -> Option<DotRowsU4G32> {
    match QuantIsa::for_simd(simd) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx512` guarantees AVX2/FMA/AVX512F.
        QuantIsa::Avx512 => Some(|x, st, n, p, sz, o| unsafe { dot_rows_u4g32_avx512(x, st, n, p, sz, o) }),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `QuantIsa::Avx2` guarantees AVX2/FMA.
        QuantIsa::Avx2 => Some(|x, st, n, p, sz, o| unsafe { dot_rows_u4g32_avx2(x, st, n, p, sz, o) }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64.
        QuantIsa::Neon => Some(|x, st, n, p, sz, o| unsafe { dot_rows_u4g32::<crate::simd::Neon>(x, st, n, p, sz, o) }),
        QuantIsa::Scalar => None,
    }
}

/// `kernels::dot_scalar` over `fl(q * scale + zero)` weights in ascending `k`
/// order, matching `kernels::linear_with_simd(..., Simd::Scalar)` bit-for-bit.
fn dot_u4g32_scalar(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    let mut sum = -0.0f32;
    for ((xg, bytes), &word) in x.chunks_exact(32).zip(packed.chunks_exact(16)).zip(sz) {
        let (scale, zero) = unpack_bf16_sz(word);
        for j in 0..16 {
            sum += xg[j] * ((bytes[j] & 0x0F) as f32).mul_add(scale, zero);
        }
        for j in 0..16 {
            sum += xg[16 + j] * ((bytes[j] >> 4) as f32).mul_add(scale, zero);
        }
    }
    sum
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dot_rows_u4g32<S: crate::simd::Simd>(
    x: &[f32],
    stride: usize,
    rows: usize,
    packed: &[u8],
    sz: &[u32],
    out: &mut [f32],
) {
    use crate::simd::{dot_u4g32_rows, dot_u4g32_rows_buffered};
    debug_assert!((1..=crate::head_screen::MAX_ROWS).contains(&rows));
    debug_assert!(out.len() >= rows);
    unsafe {
        match rows {
            1 => out[0] = dot_u4g32_rows::<S, 1>(x, stride, packed, sz)[0],
            2 => out[..2].copy_from_slice(&dot_u4g32_rows::<S, 2>(x, stride, packed, sz)),
            3 => out[..3].copy_from_slice(&dot_u4g32_rows::<S, 3>(x, stride, packed, sz)),
            4 => out[..4].copy_from_slice(&dot_u4g32_rows::<S, 4>(x, stride, packed, sz)),
            _ => dot_u4g32_rows_buffered::<S>(x, stride, rows, packed, sz, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u4g32_avx2(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    unsafe { crate::simd::dot_u4g32_rows::<crate::simd::Avx2, 1>(x, 0, packed, sz)[0] }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows_u4g32_avx2(x: &[f32], stride: usize, rows: usize, packed: &[u8], sz: &[u32], out: &mut [f32]) {
    unsafe { dot_rows_u4g32::<crate::simd::Avx2>(x, stride, rows, packed, sz, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_u4g32_avx512(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    unsafe { crate::simd::dot_u4g32_rows_avx512::<1>(x, 0, packed, sz)[0] }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_rows_u4g32_avx512(x: &[f32], stride: usize, rows: usize, packed: &[u8], sz: &[u32], out: &mut [f32]) {
    use crate::simd::dot_u4g32_rows_avx512;
    debug_assert!((1..=crate::head_screen::MAX_ROWS).contains(&rows));
    debug_assert!(out.len() >= rows);
    unsafe {
        match rows {
            1 => out[0] = dot_u4g32_rows_avx512::<1>(x, stride, packed, sz)[0],
            2 => out[..2].copy_from_slice(&dot_u4g32_rows_avx512::<2>(x, stride, packed, sz)),
            3 => out[..3].copy_from_slice(&dot_u4g32_rows_avx512::<3>(x, stride, packed, sz)),
            4 => out[..4].copy_from_slice(&dot_u4g32_rows_avx512::<4>(x, stride, packed, sz)),
            5 => out[..5].copy_from_slice(&dot_u4g32_rows_avx512::<5>(x, stride, packed, sz)),
            6 => out[..6].copy_from_slice(&dot_u4g32_rows_avx512::<6>(x, stride, packed, sz)),
            7 => out[..7].copy_from_slice(&dot_u4g32_rows_avx512::<7>(x, stride, packed, sz)),
            8 => out[..8].copy_from_slice(&dot_u4g32_rows_avx512::<8>(x, stride, packed, sz)),
            9 => out[..9].copy_from_slice(&dot_u4g32_rows_avx512::<9>(x, stride, packed, sz)),
            10 => out[..10].copy_from_slice(&dot_u4g32_rows_avx512::<10>(x, stride, packed, sz)),
            11 => out[..11].copy_from_slice(&dot_u4g32_rows_avx512::<11>(x, stride, packed, sz)),
            _ => out[..12].copy_from_slice(&dot_u4g32_rows_avx512::<12>(x, stride, packed, sz)),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::quant::linear::{QuantLinear, Scratch};

    #[test]
    fn dot_rows_1_to_12_bitwise_parity_u4g32_and_i8_all_backends() {
        let mut backends = vec![
            crate::kernels::Simd::Scalar,
            crate::kernels::Simd::Avx2,
            crate::kernels::Simd::Neon,
            crate::kernels::Simd::Auto,
        ];
        backends.retain(|s| s.validate().is_ok());

        for in_dim in [64usize, 768] {
            let out_dim = 16usize;
            let weights: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| (((i * 4099 + 17) % 1999) as f32 - 999.0) / 1024.0)
                .collect();
            let q4 = QuantLinear::quantize_w4g32_asym(&weights, out_dim, in_dim).unwrap();
            let q8 = QuantLinear::quantize_bits(&weights, out_dim, in_dim, 64, 8).unwrap();
            let q16 = QuantLinear::quantize_bits(&weights, out_dim, in_dim, 64, 16).unwrap();

            let x: Vec<f32> = (0..12 * in_dim)
                .map(|i| (((i * 257 + 13) % 997) as f32 - 498.0) / 389.0)
                .collect();

            // Direct Portable buffered kernel parity against 1-row calls.
            if let super::super::Codes::U4G32Asym { packed, sz } = &q4.codes {
                let mut p_buf = [0.0_f32; 12];
                for rows in 1..=12 {
                    unsafe {
                        crate::simd::dot_u4g32_rows_buffered::<crate::simd::Portable>(
                            &x[..rows * in_dim],
                            in_dim,
                            rows,
                            &packed[..in_dim / 2],
                            &sz[..in_dim / 32],
                            &mut p_buf,
                        );
                    }
                    for r in 0..rows {
                        let single = unsafe {
                            crate::simd::dot_u4g32_rows::<crate::simd::Portable, 1>(
                                &x[r * in_dim..(r + 1) * in_dim],
                                0,
                                &packed[..in_dim / 2],
                                &sz[..in_dim / 32],
                            )[0]
                        };
                        assert_eq!(p_buf[r].to_bits(), single.to_bits(), "portable u4g32 rows={rows} r={r}");
                    }
                }
            }
            if let super::super::Codes::I8(codes) = &q8.codes {
                let mut p_buf = [0.0_f32; 12];
                for rows in 1..=12 {
                    unsafe {
                        crate::simd::dot_q_rows_buffered::<crate::simd::Portable, i8, 64>(
                            &x[..rows * in_dim],
                            in_dim,
                            rows,
                            &codes[..in_dim],
                            &q8.scales[..in_dim / 64],
                            &mut p_buf,
                        );
                    }
                    for r in 0..rows {
                        let single = unsafe {
                            crate::simd::dot_q::<crate::simd::Portable, i8, 64>(
                                &x[r * in_dim..(r + 1) * in_dim],
                                &codes[..in_dim],
                                &q8.scales[..in_dim / 64],
                            )
                        };
                        assert_eq!(p_buf[r].to_bits(), single.to_bits(), "portable i8 rows={rows} r={r}");
                    }
                }
            }

            let mut scratch = Scratch::default();
            for (label, q) in [("u4g32", &q4), ("i8g64", &q8), ("i16g64", &q16)] {
                for &backend in &backends {
                    let mut singles = vec![0.0_f32; 12 * out_dim];
                    for r in 0..12 {
                        q.linear(
                            &x[r * in_dim..(r + 1) * in_dim],
                            1,
                            &mut singles[r * out_dim..(r + 1) * out_dim],
                            &mut scratch,
                            backend,
                        )
                        .unwrap();
                    }
                    for rows in 1..=12 {
                        let mut multi = vec![0.0_f32; rows * out_dim];
                        q.linear(&x[..rows * in_dim], rows, &mut multi, &mut scratch, backend)
                            .unwrap();
                        for (idx, (&a, &b)) in multi.iter().zip(&singles[..rows * out_dim]).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{label} {backend:?} in_dim={in_dim} rows={rows} idx={idx}"
                            );
                        }

                        let mut glu = vec![0.0_f32; rows * (out_dim / 2)];
                        assert!(
                            q.linear_glu(&x[..rows * in_dim], rows, &mut glu, &mut scratch, backend)
                                .unwrap()
                        );
                        for r in 0..rows {
                            for c in 0..out_dim / 2 {
                                let expected = crate::kernels::squared_relu_glu(
                                    singles[r * out_dim + 2 * c],
                                    singles[r * out_dim + 2 * c + 1],
                                );
                                assert_eq!(glu[r * (out_dim / 2) + c].to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
            }
        }

        // Tail-bearing odd length (non-multiple of 32) for I8 G=64 buffered dot.
        let (out_dim, in_dim) = (4usize, 77usize);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i * 31 % 89) as f32 - 44.0) / 29.0)
            .collect();
        let q8_odd = QuantLinear::quantize_bits(&weights, out_dim, in_dim, 64, 8).unwrap();
        let x_odd: Vec<f32> = (0..12 * in_dim).map(|i| ((i * 53 % 71) as f32 - 35.0) / 19.0).collect();
        let mut scratch = Scratch::default();
        for &backend in &backends {
            let mut singles = vec![0.0_f32; 12 * out_dim];
            for r in 0..12 {
                q8_odd
                    .linear(
                        &x_odd[r * in_dim..(r + 1) * in_dim],
                        1,
                        &mut singles[r * out_dim..(r + 1) * out_dim],
                        &mut scratch,
                        backend,
                    )
                    .unwrap();
            }
            for rows in [5usize, 9, 12] {
                let mut multi = vec![0.0_f32; rows * out_dim];
                q8_odd
                    .linear(&x_odd[..rows * in_dim], rows, &mut multi, &mut scratch, backend)
                    .unwrap();
                for (a, b) in multi.iter().zip(&singles[..rows * out_dim]) {
                    assert_eq!(a.to_bits(), b.to_bits(), "odd i8 {backend:?} rows={rows}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cached_i16_panels_reuse_matches_fresh_prefill() {
        use crate::kernels::{PrefillProjection, Simd, panel_gemm::Epilogue};
        let (out_dim, in_dim, rows) = (32usize, 256usize, 16usize);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 97 + 3) % 251) as f32 - 125.0) / 128.0)
            .collect();
        let mut zeroed = weights.clone();
        let mut exc_vals = Vec::with_capacity(out_dim);
        for r in 0..out_dim {
            exc_vals.push(weights[r * in_dim + 7]);
            zeroed[r * in_dim + 7] = 0.0;
        }
        let q8 = QuantLinear::quantize_bits(&zeroed, out_dim, in_dim, 64, 8)
            .unwrap()
            .with_exceptions(vec![7], exc_vals)
            .unwrap();
        let q4 = QuantLinear::quantize_w4g32_asym(&weights, out_dim, in_dim).unwrap();
        let kernel =
            crate::kernels::prefill_plan(Some(8), false, Simd::Auto, &crate::config::Tuning::default()).projection;
        if !matches!(
            kernel,
            PrefillProjection::PanelI16Vnni | PrefillProjection::PanelI16Avx2
        ) {
            return;
        }
        let x: Vec<f32> = (0..rows * in_dim)
            .map(|i| (((i * 29 + 7) % 197) as f32 - 98.0) / 64.0)
            .collect();
        for q in [&q8, &q4] {
            assert!(q.cached_i16_panels.get().is_none());
            let mut out1 = vec![0.0_f32; rows * out_dim];
            let mut out2 = vec![0.0_f32; rows * out_dim];
            let mut scratch = Scratch::default();
            q.prefill(&x, rows, None, Epilogue::Store(&mut out1), &mut scratch, kernel);
            assert!(q.cached_i16_panels.get().is_some());
            q.prefill(&x, rows, None, Epilogue::Store(&mut out2), &mut scratch, kernel);
            assert_eq!(
                out1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}
