//! Quantization and SIMD block-screening kernels for [`super::ScreenedHead`].

use super::{ETA, GROUP, MAX_ROWS};
use crate::kernels::VectorIsa;
use anyhow::{Result, ensure};

/// Quantize one [`GROUP`]-element weight slice and verify the bound premise.
/// Returns the group's maximum absolute weight.
fn quantize_group(values: &[f32], codes: &mut [i8], scale_out: &mut f32) -> Result<f32> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "screened head weights must be finite"
    );
    let maximum = values.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
    let scale = if maximum == 0.0 {
        0.0
    } else {
        let mut s = ((f64::from(maximum) / 127.0) as f32).max(f32::from_bits(1));
        if s < f32::MIN_POSITIVE && f64::from(s) * 127.0 < f64::from(maximum) {
            s = s.next_up();
        }
        s
    };
    *scale_out = scale;
    let tolerance = f64::from(scale) * 0.5 * (1.0 + 2f64.powi(-20));
    for (code, &value) in codes.iter_mut().zip(values) {
        *code = if scale == 0.0 {
            0
        } else {
            (f64::from(value) / f64::from(scale))
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8
        };
        let reconstructed = f64::from(*code) * f64::from(scale);
        ensure!(
            (f64::from(value) - reconstructed).abs() <= tolerance
                && f64::from(value.abs()) <= 127.5 * f64::from(scale) * (1.0 + 2f64.powi(-20)),
            "screened head quantization premise violated"
        );
    }
    Ok(maximum)
}

/// Quantize one FP32 row and verify the quantization-error premise of the bound.
/// Returns the row's maximum absolute weight.
pub(super) fn quantize_row(row: &[f32], codes: &mut [i8], scales: &mut [f32]) -> Result<f32> {
    let mut row_max = 0.0_f32;
    for ((values, codes), scale_out) in row
        .chunks_exact(GROUP)
        .zip(codes.chunks_exact_mut(GROUP))
        .zip(scales.iter_mut())
    {
        row_max = row_max.max(quantize_group(values, codes, scale_out)?);
    }
    Ok(row_max)
}

/// Quantize one BF16 row (`u16` bits) and verify the quantization-error premise.
/// Returns the row's maximum absolute weight.
pub(super) fn quantize_row_bf16(row16: &[u16], codes: &mut [i8], scales: &mut [f32]) -> Result<f32> {
    let mut row_max = 0.0_f32;
    let mut buf = [0.0_f32; GROUP];
    for ((values16, codes), scale_out) in row16
        .chunks_exact(GROUP)
        .zip(codes.chunks_exact_mut(GROUP))
        .zip(scales.iter_mut())
    {
        for (dst, &u) in buf.iter_mut().zip(values16) {
            *dst = f32::from_bits((u as u32) << 16);
        }
        row_max = row_max.max(quantize_group(&buf, codes, scale_out)?);
    }
    Ok(row_max)
}

/// Approximate logit `q` and `S = sum_g s_g n_g` for `R` inputs against one
/// INT8 row: decodes each 8-code chunk once and feeds all `R` rows in lockstep.
///
/// # Safety
/// The caller must enable `S`'s target features, and every slice in `xs[..R]` must
/// match `codes.len() == scales.len() * GROUP`.
#[inline(always)]
pub(super) unsafe fn screen_row_multi<S: crate::simd::Simd, const R: usize>(
    xs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    norms: &[&[f32]],
) -> ([f32; R], [f32; R]) {
    debug_assert_eq!(xs.len(), R);
    debug_assert_eq!(norms.len(), R);
    debug_assert_eq!(scales.len() * GROUP, codes.len());
    // SAFETY: `S` is enabled by the caller.
    let mut rows = [unsafe { S::zero() }; R];
    let mut totals = [0.0_f32; R];
    for (group, &scale) in scales.iter().enumerate() {
        let base = group * GROUP;
        // SAFETY: base + 64 <= len for codes and every x; unaligned loads.
        unsafe {
            let mut a0 = [S::zero(); R];
            let mut a1 = [S::zero(); R];
            for j in (0..GROUP).step_by(16) {
                let low = S::load_i8(codes.as_ptr().add(base + j));
                let high = S::load_i8(codes.as_ptr().add(base + j + 8));
                for r in 0..R {
                    let xp = xs[r].as_ptr().add(base + j);
                    a0[r] = S::fma(S::load(xp), low, a0[r]);
                    a1[r] = S::fma(S::load(xp.add(8)), high, a1[r]);
                }
            }
            let s = S::splat(scale);
            for r in 0..R {
                rows[r] = S::fma(S::add(a0[r], a1[r]), s, rows[r]);
            }
        }
        for r in 0..R {
            totals[r] = scale.mul_add(norms[r][group], totals[r]);
        }
    }
    let mut qs = [0.0_f32; R];
    for r in 0..R {
        // SAFETY: `S` is enabled by the caller.
        qs[r] = unsafe { S::sum(rows[r]) };
    }
    (qs, totals)
}

/// Screen `R` inputs on a vocabulary sub-range `rows`:
/// each screen row's INT8 codes are decoded once for all `R` inputs.
///
/// # Safety
/// The caller must enable `S`'s target features, and `inputs`, `norms`,
/// `upper`, and `lower_max` must each hold `R` entries matching `codes`, `scales`, and `rows`.
#[inline(always)]
unsafe fn screen_block_n<S: crate::simd::Simd, const R: usize>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    rows: std::ops::Range<usize>,
    upper: &mut [&mut [f32]],
    lower_max: &mut [f32],
) {
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    for (local_i, i) in rows.enumerate() {
        let row_codes = &codes[local_i * dim..(local_i + 1) * dim];
        let row_scales = &scales[local_i * groups..(local_i + 1) * groups];
        // SAFETY: `S` is enabled by the caller and `local_i` / `i` are in bounds.
        let (qs, ss) = unsafe { screen_row_multi::<S, R>(inputs, row_codes, row_scales, norms) };
        for r in 0..R {
            let bound = kappa.mul_add(ss[r], ETA);
            upper[r][i] = qs[r] + bound;
            lower_max[r] = lower_max[r].max(qs[r] - bound);
        }
    }
}

/// Screen several inputs by tiling vocabulary rows in L1-hot strips
/// (`VOCAB_TILE = 4`, ~3 KB) so each vocab row's INT8 codes stream from DRAM
/// once across all `1..=12` query rows (`MAX_CHUNK = 4` on 16-register AVX2
/// and NEON).
///
/// # Safety
/// The caller must enable `S`'s target features, and `inputs`, `norms`, and
/// `upper` must share the same length `<= MAX_ROWS` matching `codes` and `scales`.
#[inline(always)]
unsafe fn screen_block_rows<S: crate::simd::Simd, const MAX_CHUNK: usize>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    /// Vocabulary rows kept hot in L1 across query chunks.
    const VOCAB_TILE: usize = 4;
    let n = inputs.len();
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let vocab_len = upper[0].len();
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    if n == 1 {
        // SAFETY: one input and its matching norms and bounds cover the whole block.
        unsafe {
            screen_block_n::<S, 1>(
                inputs,
                norms,
                codes,
                scales,
                kappa,
                0..vocab_len,
                upper,
                &mut lower_max[..1],
            );
        }
        return lower_max;
    }
    let mut i0 = 0;
    while i0 < vocab_len {
        let tile_len = (vocab_len - i0).min(VOCAB_TILE);
        let tile_codes = &codes[i0 * dim..(i0 + tile_len) * dim];
        let tile_scales = &scales[i0 * groups..(i0 + tile_len) * groups];
        let mut r = 0;
        while r < n {
            let rem = (n - r).min(MAX_CHUNK);
            let rows = i0..i0 + tile_len;
            // SAFETY: `S` is enabled by the caller and `r + rem <= n` / `rows` fit `codes` and `upper`.
            unsafe {
                match rem {
                    1 => screen_block_n::<S, 1>(
                        &inputs[r..r + 1],
                        &norms[r..r + 1],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 1],
                        &mut lower_max[r..r + 1],
                    ),
                    2 => screen_block_n::<S, 2>(
                        &inputs[r..r + 2],
                        &norms[r..r + 2],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 2],
                        &mut lower_max[r..r + 2],
                    ),
                    3 => screen_block_n::<S, 3>(
                        &inputs[r..r + 3],
                        &norms[r..r + 3],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 3],
                        &mut lower_max[r..r + 3],
                    ),
                    4 => screen_block_n::<S, 4>(
                        &inputs[r..r + 4],
                        &norms[r..r + 4],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 4],
                        &mut lower_max[r..r + 4],
                    ),
                    5 => screen_block_n::<S, 5>(
                        &inputs[r..r + 5],
                        &norms[r..r + 5],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 5],
                        &mut lower_max[r..r + 5],
                    ),
                    6 => screen_block_n::<S, 6>(
                        &inputs[r..r + 6],
                        &norms[r..r + 6],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 6],
                        &mut lower_max[r..r + 6],
                    ),
                    7 => screen_block_n::<S, 7>(
                        &inputs[r..r + 7],
                        &norms[r..r + 7],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 7],
                        &mut lower_max[r..r + 7],
                    ),
                    _ => screen_block_n::<S, 8>(
                        &inputs[r..r + 8],
                        &norms[r..r + 8],
                        tile_codes,
                        tile_scales,
                        kappa,
                        rows,
                        &mut upper[r..r + 8],
                        &mut lower_max[r..r + 8],
                    ),
                }
            }
            r += rem;
        }
        i0 += tile_len;
    }
    lower_max
}

/// 16-lane AVX-512F one-pass screen for `R` in `1..=12`: decodes each 16-code
/// chunk once and feeds all `R` rows in lockstep using `R <= 12` ZMM
/// accumulators (zero spills). Per row, the FMA sequence is identical for all
/// `R`, so `select_rows` matches single-row `select` bit for bit.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and `inputs`, `norms`,
/// and `upper` must each hold `R` slices (`1..=MAX_ROWS`) matching `codes` and `scales`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
pub(super) unsafe fn screen_block_avx512_n<const R: usize>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    use std::arch::x86_64::*;
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    let x_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs[r].as_ptr());
    // SAFETY: `avx2`, `fma`, and `avx512f` are enabled; `off + 16 <= dim` for
    // every group/sub-block and `i < upper[0].len()` stays in bounds of `codes` and `scales`.
    unsafe {
        for i in 0..upper[0].len() {
            let c_ptr = codes.as_ptr().add(i * dim);
            let row_scales = &scales[i * groups..(i + 1) * groups];
            let mut acc = [_mm512_setzero_ps(); R];
            let mut totals = [0.0_f32; R];
            for (g, &scale) in row_scales.iter().enumerate() {
                let sv = _mm512_set1_ps(scale);
                let base = g * GROUP;
                for sub in 0..4usize {
                    let off = base + sub * 16;
                    let raw = _mm_loadu_si128(c_ptr.add(off) as *const __m128i);
                    let w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw)), sv);
                    for (r, slot) in acc.iter_mut().enumerate() {
                        *slot = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off)), w, *slot);
                    }
                }
                for (r, tot) in totals.iter_mut().enumerate() {
                    *tot = scale.mul_add(norms[r][g], *tot);
                }
            }
            for r in 0..R {
                let q = _mm512_reduce_add_ps(acc[r]);
                let bound = kappa.mul_add(totals[r], ETA);
                upper[r][i] = q + bound;
                lower_max[r] = lower_max[r].max(q - bound);
            }
        }
    }
    lower_max
}

/// AVX-512F multi-row dispatcher over `1..=MAX_ROWS` inputs.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and `inputs.len()` must be `1..=MAX_ROWS`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn screen_block_rows_avx512(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    let n = inputs.len();
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    let mut r = 0;
    while r < n {
        let chunk = (n - r).min(MAX_ROWS);
        // SAFETY: `avx2`, `fma`, and `avx512f` are enabled and `r + chunk <= n`.
        let chunk_lower = unsafe {
            match chunk {
                1 => screen_block_avx512_n::<1>(
                    &inputs[r..r + 1],
                    &norms[r..r + 1],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 1],
                ),
                2 => screen_block_avx512_n::<2>(
                    &inputs[r..r + 2],
                    &norms[r..r + 2],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 2],
                ),
                3 => screen_block_avx512_n::<3>(
                    &inputs[r..r + 3],
                    &norms[r..r + 3],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 3],
                ),
                4 => screen_block_avx512_n::<4>(
                    &inputs[r..r + 4],
                    &norms[r..r + 4],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 4],
                ),
                5 => screen_block_avx512_n::<5>(
                    &inputs[r..r + 5],
                    &norms[r..r + 5],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 5],
                ),
                6 => screen_block_avx512_n::<6>(
                    &inputs[r..r + 6],
                    &norms[r..r + 6],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 6],
                ),
                7 => screen_block_avx512_n::<7>(
                    &inputs[r..r + 7],
                    &norms[r..r + 7],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 7],
                ),
                8 => screen_block_avx512_n::<8>(
                    &inputs[r..r + 8],
                    &norms[r..r + 8],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 8],
                ),
                9 => screen_block_avx512_n::<9>(
                    &inputs[r..r + 9],
                    &norms[r..r + 9],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 9],
                ),
                10 => screen_block_avx512_n::<10>(
                    &inputs[r..r + 10],
                    &norms[r..r + 10],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 10],
                ),
                11 => screen_block_avx512_n::<11>(
                    &inputs[r..r + 11],
                    &norms[r..r + 11],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 11],
                ),
                _ => screen_block_avx512_n::<12>(
                    &inputs[r..r + 12],
                    &norms[r..r + 12],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 12],
                ),
            }
        };
        lower_max[r..r + chunk].copy_from_slice(&chunk_lower[..chunk]);
        r += chunk;
    }
    lower_max
}

/// AVX2/FMA multi-row wrapper for [`screen_block_rows`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn screen_block_rows_avx2(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { screen_block_rows::<crate::simd::Avx2, 4>(inputs, norms, codes, scales, kappa, upper) }
}

/// Dispatch multi-row block screening to the selected [`VectorIsa`] or the portable oracle.
pub(super) fn screen_block_rows_dispatch(
    isa: Option<VectorIsa>,
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    // SAFETY: `VectorIsa::for_simd` already verified CPU feature availability
    // for `isa`, and `select_rows` validated all slice shapes for `1..=MAX_ROWS`.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => screen_block_rows_avx512(inputs, norms, codes, scales, kappa, upper),
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => screen_block_rows_avx2(inputs, norms, codes, scales, kappa, upper),
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => {
                screen_block_rows::<crate::simd::Neon, 4>(inputs, norms, codes, scales, kappa, upper)
            }
            Some(_) => unreachable!("unsupported vector backend"),
            None => screen_block_rows::<crate::simd::Portable, 4>(inputs, norms, codes, scales, kappa, upper),
        }
    }
}

// ---------------------------------------------------------------------------
// Direct W8G64 Exact Argmax (Unified QAT Head: zero BF16 head, hoisted scale!)
// ---------------------------------------------------------------------------

/// Direct exact W8G64 argmax over a vocab block `[start..start + len)` for `R` inputs.
/// Hoists the group scale out of the 4-sub-block inner loop (saving 48 vector muls/row),
/// skips all L1 norm / bound / `upper[65536]` RAM writes, and tracks `(best_val, best_id)` in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn direct_argmax_avx512_n<const R: usize>(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    start: usize,
    len: usize,
) -> [(f32, u32); MAX_ROWS] {
    use std::arch::x86_64::*;
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_ROWS];
    let x_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs[r].as_ptr());
    unsafe {
        for i in 0..len {
            let c_ptr = codes.as_ptr().add(i * dim);
            let row_scales = &scales[i * groups..(i + 1) * groups];
            let mut acc = [_mm512_setzero_ps(); R];
            for (g, &scale) in row_scales.iter().enumerate() {
                let sv = _mm512_set1_ps(scale);
                let base = g * GROUP;
                let mut g_acc = [_mm512_setzero_ps(); R];
                for sub in 0..4usize {
                    let off = base + sub * 16;
                    let raw = _mm_loadu_si128(c_ptr.add(off) as *const __m128i);
                    let q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw));
                    for (r, slot) in g_acc.iter_mut().enumerate() {
                        *slot = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off)), q, *slot);
                    }
                }
                for r in 0..R {
                    acc[r] = _mm512_fmadd_ps(g_acc[r], sv, acc[r]);
                }
            }
            let tok = (start + i) as u32;
            for r in 0..R {
                let val = _mm512_reduce_add_ps(acc[r]);
                if val > best[r].0 || (val == best[r].0 && tok < best[r].1) {
                    best[r] = (val, tok);
                }
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn direct_argmax_block_avx512(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    start: usize,
    len: usize,
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match inputs.len() {
            1 => direct_argmax_avx512_n::<1>(inputs, codes, scales, start, len),
            2 => direct_argmax_avx512_n::<2>(inputs, codes, scales, start, len),
            3 => direct_argmax_avx512_n::<3>(inputs, codes, scales, start, len),
            4 => direct_argmax_avx512_n::<4>(inputs, codes, scales, start, len),
            5 => direct_argmax_avx512_n::<5>(inputs, codes, scales, start, len),
            6 => direct_argmax_avx512_n::<6>(inputs, codes, scales, start, len),
            7 => direct_argmax_avx512_n::<7>(inputs, codes, scales, start, len),
            8 => direct_argmax_avx512_n::<8>(inputs, codes, scales, start, len),
            9 => direct_argmax_avx512_n::<9>(inputs, codes, scales, start, len),
            10 => direct_argmax_avx512_n::<10>(inputs, codes, scales, start, len),
            11 => direct_argmax_avx512_n::<11>(inputs, codes, scales, start, len),
            _ => direct_argmax_avx512_n::<12>(inputs, codes, scales, start, len),
        }
    }
}

#[inline(always)]
unsafe fn direct_argmax_block_simd<S: crate::simd::Simd>(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    start: usize,
    len: usize,
) -> [(f32, u32); MAX_ROWS] {
    let n = inputs.len();
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_ROWS];
    unsafe {
        for i in 0..len {
            let c_ptr = codes.as_ptr().add(i * dim);
            let row_scales = &scales[i * groups..(i + 1) * groups];
            let mut acc = [S::zero(); MAX_ROWS];
            for (g, &scale) in row_scales.iter().enumerate() {
                let sv = S::splat(scale);
                let base = g * GROUP;
                let mut a0 = [S::zero(); MAX_ROWS];
                let mut a1 = [S::zero(); MAX_ROWS];
                for j in (0..GROUP).step_by(16) {
                    let lo = S::load_i8(c_ptr.add(base + j));
                    let hi = S::load_i8(c_ptr.add(base + j + 8));
                    for r in 0..n {
                        let xp = inputs[r].as_ptr().add(base + j);
                        a0[r] = S::fma(S::load(xp), lo, a0[r]);
                        a1[r] = S::fma(S::load(xp.add(8)), hi, a1[r]);
                    }
                }
                for r in 0..n {
                    acc[r] = S::fma(S::add(a0[r], a1[r]), sv, acc[r]);
                }
            }
            let tok = (start + i) as u32;
            for r in 0..n {
                let val = S::sum(acc[r]);
                if val > best[r].0 || (val == best[r].0 && tok < best[r].1) {
                    best[r] = (val, tok);
                }
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn direct_argmax_block_avx2(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    start: usize,
    len: usize,
) -> [(f32, u32); MAX_ROWS] {
    unsafe { direct_argmax_block_simd::<crate::simd::Avx2>(inputs, codes, scales, start, len) }
}

/// Dispatch direct W8G64 exact argmax for `1..=MAX_ROWS` inputs over `[start..start + len)`.
pub(super) fn direct_argmax_block_dispatch(
    isa: Option<VectorIsa>,
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    start: usize,
    len: usize,
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => direct_argmax_block_avx512(inputs, codes, scales, start, len),
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => direct_argmax_block_avx2(inputs, codes, scales, start, len),
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => direct_argmax_block_simd::<crate::simd::Neon>(inputs, codes, scales, start, len),
            Some(_) => unreachable!("unsupported vector backend"),
            None => direct_argmax_block_simd::<crate::simd::Portable>(inputs, codes, scales, start, len),
        }
    }
}
