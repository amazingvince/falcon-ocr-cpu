//! Dot-product kernels of the quantized layer: the single- and multi-row
//! decode dots per code type and instruction set, and their selection.

type DotQ<C> = fn(&[f32], &[C], &[f32]) -> f32;
/// `out[r] = dot(x[r * stride..], codes, scales)` for `rows <= 8`, bitwise
/// the single-row [`DotQ`] per row, decoding the weights once.
type DotRowsQ<C> = fn(&[f32], usize, usize, &[C], &[f32], &mut [f32; 8]);
/// Single-row dot product for 4-bit asymmetric group-32 packed weights
/// (`packed`: `in_dim / 2` bytes, `sz`: `in_dim / 32` interleaved BF16
/// `(scale_low16, zero_high16)` words).
type DotU4G32 = fn(&[f32], &[u8], &[u32]) -> f32;
/// Multi-row dot product (`rows <= 8`) for 4-bit asymmetric group-32 weights,
/// decoding each 32-weight block once across all rows.
type DotRowsU4G32 = fn(&[f32], usize, usize, &[u8], &[u32], &mut [f32; 8]);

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

/// `output[k] = fl(codes[k] * scales[k / group])`, bitwise identical to scalar
/// dequantization on every backend.
pub(super) fn fill_row<C: crate::simd::QCode>(codes: &[C], scales: &[f32], group: usize, output: &mut [f32]) {
    debug_assert_eq!(codes.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F detected above; slice lengths match.
        unsafe { fill_row_avx512(codes, scales, group, output) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected above; slice lengths match.
        unsafe { fill_row_avx2(codes, scales, group, output) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; slice lengths match.
        unsafe { fill_row_simd::<crate::simd::Neon, C>(codes, scales, group, output) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for ((code_chunk, &scale), out_chunk) in codes.chunks(group).zip(scales).zip(output.chunks_mut(group)) {
        for (dst, &code) in out_chunk.iter_mut().zip(code_chunk) {
            *dst = code.to_f32() * scale;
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
    let selected = simd.resolved();
    #[cfg(target_arch = "x86_64")]
    if selected != crate::kernels::Simd::Scalar
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        if simd == crate::kernels::Simd::Auto && std::is_x86_feature_detected!("avx512f") {
            return match group {
                // SAFETY (all): AVX2/FMA/AVX512F detected above.
                32 => |x, c, s| unsafe { dot_q_avx512::<C, 32>(x, c, s) },
                64 => |x, c, s| unsafe { dot_q_avx512::<C, 64>(x, c, s) },
                _ => |x, c, s| unsafe { dot_q_avx512::<C, 128>(x, c, s) },
            };
        }
        return match group {
            // SAFETY (all): AVX2/FMA detected above.
            32 => |x, c, s| unsafe { dot_q_avx2::<C, 32>(x, c, s) },
            64 => |x, c, s| unsafe { dot_q_avx2::<C, 64>(x, c, s) },
            _ => |x, c, s| unsafe { dot_q_avx2::<C, 128>(x, c, s) },
        };
    }
    #[cfg(target_arch = "aarch64")]
    if selected == crate::kernels::Simd::Neon {
        return match group {
            // SAFETY (all): NEON is baseline on aarch64.
            32 => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 32>(x, c, s) },
            64 => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 64>(x, c, s) },
            _ => |x, c, s| unsafe { crate::simd::dot_q::<crate::simd::Neon, C, 128>(x, c, s) },
        };
    }
    let _ = selected;
    match group {
        32 => dot_q_scalar::<C, 32>,
        64 => dot_q_scalar::<C, 64>,
        _ => dot_q_scalar::<C, 128>,
    }
}

/// The multi-row dot for code type `C`, `group` and the selected backend
/// (vector backends only; the scalar path keeps per-row dots).
pub(super) fn select_dot_rows<C: crate::simd::QCode>(group: usize, simd: crate::kernels::Simd) -> Option<DotRowsQ<C>> {
    let selected = simd.resolved();
    #[cfg(target_arch = "x86_64")]
    if selected != crate::kernels::Simd::Scalar
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // Under `Auto` with AVX-512F, 16-lane ZMM ops decode each 32-element
        // weight block in two loads and fit all 1..=8 rows in 2..=16 ZMM
        // accumulators, bitwise identical to `dot_rows_avx2`.
        if simd == crate::kernels::Simd::Auto && std::is_x86_feature_detected!("avx512f") {
            return Some(match group {
                // SAFETY (all): AVX2/FMA/AVX512F detected above.
                32 => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 32>(x, st, n, c, s, o) },
                64 => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 64>(x, st, n, c, s, o) },
                _ => |x, st, n, c, s, o| unsafe { dot_rows_avx512::<C, 128>(x, st, n, c, s, o) },
            });
        }
        return Some(match group {
            // SAFETY (all): AVX2/FMA detected above.
            32 => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 32>(x, st, n, c, s, o) },
            64 => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 64>(x, st, n, c, s, o) },
            _ => |x, st, n, c, s, o| unsafe { dot_rows_avx2::<C, 128>(x, st, n, c, s, o) },
        });
    }
    #[cfg(target_arch = "aarch64")]
    if selected == crate::kernels::Simd::Neon {
        return Some(match group {
            // SAFETY (all): NEON is baseline on aarch64.
            32 => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 32>(x, st, n, c, s, o) },
            64 => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 64>(x, st, n, c, s, o) },
            _ => |x, st, n, c, s, o| unsafe { dot_rows::<crate::simd::Neon, C, 128>(x, st, n, c, s, o) },
        });
    }
    let _ = (group, selected);
    None
}

/// Rows in groups of up to three (12 accumulators fit AVX2's registers).
#[inline(always)]
unsafe fn dot_rows<S: crate::simd::Simd, C: crate::simd::QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32; 8],
) {
    use crate::simd::dot_q_rows;
    debug_assert!(rows <= 8);
    let mut r = 0;
    unsafe {
        while r < rows {
            let x = &x[r * stride..];
            match rows - r {
                1 => {
                    out[r] = dot_q_rows::<S, C, G, 1>(x, stride, codes, scales)[0];
                    r += 1;
                }
                2 => {
                    out[r..r + 2].copy_from_slice(&dot_q_rows::<S, C, G, 2>(x, stride, codes, scales));
                    r += 2;
                }
                _ => {
                    out[r..r + 3].copy_from_slice(&dot_q_rows::<S, C, G, 3>(x, stride, codes, scales));
                    r += 3;
                }
            }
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
    out: &mut [f32; 8],
) {
    unsafe { dot_rows::<crate::simd::Avx2, C, G>(x, stride, rows, codes, scales, out) }
}

/// All `1..=8` rows in a single weight pass using 16-lane AVX-512F (at most
/// 16 accumulator ZMMs + 2 weight ZMMs + scale), bitwise identical to
/// `dot_rows_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_rows_avx512<C: crate::simd::QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32; 8],
) {
    use crate::simd::dot_q_rows_avx512;
    debug_assert!((1..=8).contains(&rows));
    unsafe {
        match rows {
            1 => out[0] = dot_q_rows_avx512::<C, G, 1>(x, stride, codes, scales)[0],
            2 => out[..2].copy_from_slice(&dot_q_rows_avx512::<C, G, 2>(x, stride, codes, scales)),
            3 => out[..3].copy_from_slice(&dot_q_rows_avx512::<C, G, 3>(x, stride, codes, scales)),
            4 => out[..4].copy_from_slice(&dot_q_rows_avx512::<C, G, 4>(x, stride, codes, scales)),
            5 => out[..5].copy_from_slice(&dot_q_rows_avx512::<C, G, 5>(x, stride, codes, scales)),
            6 => out[..6].copy_from_slice(&dot_q_rows_avx512::<C, G, 6>(x, stride, codes, scales)),
            7 => out[..7].copy_from_slice(&dot_q_rows_avx512::<C, G, 7>(x, stride, codes, scales)),
            _ => out.copy_from_slice(&dot_q_rows_avx512::<C, G, 8>(x, stride, codes, scales)),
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
/// `output[g * 32 + 16 + j] = fl(q_hi * scale + zero)`.
pub(super) fn fill_row_u4g32(packed: &[u8], sz: &[u32], output: &mut [f32]) {
    debug_assert_eq!(packed.len() * 2, output.len());
    debug_assert_eq!(sz.len() * 32, output.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX-512F + FMA detected above; slice lengths checked above.
        unsafe { fill_row_u4g32_avx512(packed, sz, output) };
        return;
    }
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
            let raw = _mm_loadu_si128(p_ptr.add(g * 16) as *const __m128i);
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
pub(super) fn select_dot_u4g32(simd: crate::kernels::Simd) -> DotU4G32 {
    let selected = simd.resolved();
    #[cfg(target_arch = "x86_64")]
    if selected != crate::kernels::Simd::Scalar
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        if simd == crate::kernels::Simd::Auto && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX2/FMA/AVX512F detected above.
            return |x, p, sz| unsafe { dot_u4g32_avx512(x, p, sz) };
        }
        // SAFETY: AVX2/FMA detected above.
        return |x, p, sz| unsafe { dot_u4g32_avx2(x, p, sz) };
    }
    let _ = selected;
    dot_u4g32_scalar
}

/// Selects the multi-row dot kernel for 4-bit asymmetric group-32 weights.
pub(super) fn select_dot_rows_u4g32(simd: crate::kernels::Simd) -> Option<DotRowsU4G32> {
    let selected = simd.resolved();
    #[cfg(target_arch = "x86_64")]
    if selected != crate::kernels::Simd::Scalar
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        if simd == crate::kernels::Simd::Auto && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX2/FMA/AVX512F detected above.
            return Some(|x, st, n, p, sz, o| unsafe { dot_rows_u4g32_avx512(x, st, n, p, sz, o) });
        }
        // SAFETY: AVX2/FMA detected above.
        return Some(|x, st, n, p, sz, o| unsafe { dot_rows_u4g32_avx2(x, st, n, p, sz, o) });
    }
    let _ = selected;
    None
}

fn dot_u4g32_scalar(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    let mut sum = 0.0f32;
    for (g, (&word, bytes)) in sz.iter().zip(packed.chunks_exact(16)).enumerate() {
        let (scale, zero) = unpack_bf16_sz(word);
        let xg = &x[g * 32..(g + 1) * 32];
        for j in 0..16 {
            let b = bytes[j];
            sum = xg[j].mul_add(((b & 0x0F) as f32).mul_add(scale, zero), sum);
            sum = xg[16 + j].mul_add(((b >> 4) as f32).mul_add(scale, zero), sum);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_u4g32_rows_avx512_const<const R: usize>(x: &[f32], stride: usize, packed: &[u8], sz: &[u32]) -> [f32; R] {
    use std::arch::x86_64::*;
    debug_assert_eq!(packed.len(), sz.len() * 16);
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut acc_lo = [_mm512_setzero_ps(); R];
        let mut acc_hi = [_mm512_setzero_ps(); R];
        let p_ptr = packed.as_ptr();
        let x_ptr = x.as_ptr();
        for (g, &word) in sz.iter().enumerate() {
            let (scale, zero) = unpack_bf16_sz(word);
            let sv = _mm512_set1_ps(scale);
            let zv = _mm512_set1_ps(zero);
            let raw = _mm_loadu_si128(p_ptr.add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let w_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), sv, zv);
            let w_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), sv, zv);
            let base = g * 32;
            for r in 0..R {
                let row_ptr = x_ptr.add(r * stride + base);
                acc_lo[r] = _mm512_fmadd_ps(_mm512_loadu_ps(row_ptr), w_lo, acc_lo[r]);
                acc_hi[r] = _mm512_fmadd_ps(_mm512_loadu_ps(row_ptr.add(16)), w_hi, acc_hi[r]);
            }
        }
        let mut out = [0.0f32; R];
        for r in 0..R {
            out[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc_lo[r], acc_hi[r]));
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_u4g32_avx512(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    unsafe { dot_u4g32_rows_avx512_const::<1>(x, 0, packed, sz)[0] }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn dot_rows_u4g32_avx512(x: &[f32], stride: usize, rows: usize, packed: &[u8], sz: &[u32], out: &mut [f32; 8]) {
    debug_assert!((1..=8).contains(&rows));
    unsafe {
        match rows {
            1 => out[0] = dot_u4g32_rows_avx512_const::<1>(x, stride, packed, sz)[0],
            2 => out[..2].copy_from_slice(&dot_u4g32_rows_avx512_const::<2>(x, stride, packed, sz)),
            3 => out[..3].copy_from_slice(&dot_u4g32_rows_avx512_const::<3>(x, stride, packed, sz)),
            4 => out[..4].copy_from_slice(&dot_u4g32_rows_avx512_const::<4>(x, stride, packed, sz)),
            5 => out[..5].copy_from_slice(&dot_u4g32_rows_avx512_const::<5>(x, stride, packed, sz)),
            6 => out[..6].copy_from_slice(&dot_u4g32_rows_avx512_const::<6>(x, stride, packed, sz)),
            7 => out[..7].copy_from_slice(&dot_u4g32_rows_avx512_const::<7>(x, stride, packed, sz)),
            _ => out.copy_from_slice(&dot_u4g32_rows_avx512_const::<8>(x, stride, packed, sz)),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u4g32_rows_avx2_const<const R: usize>(x: &[f32], stride: usize, packed: &[u8], sz: &[u32]) -> [f32; R] {
    use std::arch::x86_64::*;
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut acc0 = [_mm256_setzero_ps(); R];
        let mut acc1 = [_mm256_setzero_ps(); R];
        let p_ptr = packed.as_ptr();
        let x_ptr = x.as_ptr();
        for (g, &word) in sz.iter().enumerate() {
            let (scale, zero) = unpack_bf16_sz(word);
            let sv = _mm256_set1_ps(scale);
            let zv = _mm256_set1_ps(zero);
            let raw = _mm_loadu_si128(p_ptr.add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let w0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), sv, zv);
            let w1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
                sv,
                zv,
            );
            let w2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), sv, zv);
            let w3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
                sv,
                zv,
            );
            let base = g * 32;
            for r in 0..R {
                let rp = x_ptr.add(r * stride + base);
                acc0[r] = _mm256_fmadd_ps(_mm256_loadu_ps(rp), w0, acc0[r]);
                acc1[r] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(8)), w1, acc1[r]);
                acc0[r] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(16)), w2, acc0[r]);
                acc1[r] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(24)), w3, acc1[r]);
            }
        }
        let mut out = [0.0f32; R];
        for r in 0..R {
            let s = _mm256_add_ps(acc0[r], acc1[r]);
            let hi = _mm256_extractf128_ps::<1>(s);
            let lo = _mm256_castps256_ps128(s);
            let v = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(v);
            let sums = _mm_add_ps(v, shuf);
            let shuf2 = _mm_movehl_ps(shuf, sums);
            out[r] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u4g32_avx2(x: &[f32], packed: &[u8], sz: &[u32]) -> f32 {
    unsafe { dot_u4g32_rows_avx2_const::<1>(x, 0, packed, sz)[0] }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows_u4g32_avx2(x: &[f32], stride: usize, rows: usize, packed: &[u8], sz: &[u32], out: &mut [f32; 8]) {
    debug_assert!((1..=8).contains(&rows));
    let mut r = 0;
    unsafe {
        while r < rows {
            let xr = &x[r * stride..];
            match rows - r {
                1 => {
                    out[r] = dot_u4g32_rows_avx2_const::<1>(xr, stride, packed, sz)[0];
                    r += 1;
                }
                2 => {
                    out[r..r + 2].copy_from_slice(&dot_u4g32_rows_avx2_const::<2>(xr, stride, packed, sz));
                    r += 2;
                }
                _ => {
                    out[r..r + 3].copy_from_slice(&dot_u4g32_rows_avx2_const::<3>(xr, stride, packed, sz));
                    r += 3;
                }
            }
        }
    }
}
