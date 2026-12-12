//! Quantization, compact hybrid `I8(32) + U4G64` screening kernels, and stage-2
//! `I8G64` candidate-refinement kernels for [`super::ScreenedHead`].

use super::{ETA, GROUP, HI_K, LO_GROUP, MAX_ROWS, gamma, round_up_f32};
use crate::kernels::VectorIsa;
use anyhow::{Result, ensure};

/// Per-block screening summary accumulated independently for each query input.
#[derive(Clone, Copy)]
pub(super) struct BlockTopQ {
    /// Row index with the largest approximate logit `q` in the block (`u32::MAX` if unseeded).
    pub(super) top1_row: u32,
    /// Largest approximate logit `q` in the block.
    pub(super) top1_q: f32,
    /// Row index with the second-largest approximate logit `q` in the block (`u32::MAX` if absent).
    pub(super) top2_row: u32,
    /// Second-largest approximate logit `q` in the block.
    pub(super) top2_q: f32,
}

impl BlockTopQ {
    /// Sentinel value representing an empty or unseeded block summary.
    pub(super) const EMPTY: Self = Self {
        top1_row: u32::MAX,
        top1_q: f32::NEG_INFINITY,
        top2_row: u32::MAX,
        top2_q: f32::NEG_INFINITY,
    };

    /// Insert `(row, q)` breaking ties deterministically toward the smaller row index.
    #[inline(always)]
    pub(super) fn push(&mut self, row: u32, q: f32) {
        if row == u32::MAX {
            return;
        }
        if q > self.top1_q || (q == self.top1_q && row < self.top1_row) {
            self.top2_row = self.top1_row;
            self.top2_q = self.top1_q;
            self.top1_row = row;
            self.top1_q = q;
        } else if row != self.top1_row && (q > self.top2_q || (q == self.top2_q && row < self.top2_row)) {
            self.top2_row = row;
            self.top2_q = q;
        }
    }

    /// Merge another block summary deterministically into `self`.
    #[inline(always)]
    pub(super) fn merge(&mut self, other: Self) {
        self.push(other.top1_row, other.top1_q);
        self.push(other.top2_row, other.top2_q);
    }
}

/// Per-query inputs shared across compact hybrid block screening tasks.
pub(super) struct CompactInputs<'a> {
    /// Permuted activation slices (`[R]`, each of length `dim`).
    pub(super) xs: &'a [&'a [f32]],
    /// Exact-summed (rounded to `f32`) group activation sums (`[R]`, each of length `dim / GROUP`).
    pub(super) group_sums: &'a [&'a [f32]],
    /// Rounded-up L2 norm of the leading `HI_K` permuted activations per query.
    pub(super) hi_l2: &'a [f32],
    /// Rounded-up L2 norm of the trailing `dim - HI_K` permuted activations per query.
    pub(super) lo_l2: &'a [f32],
    /// Rounded-up absolute rounding slack per query.
    pub(super) eta: &'a [f32],
}

/// Byte offset of packed BF16 `(scale, zero)` words within one compact row.
#[inline(always)]
pub(super) const fn compact_sz_offset(dim: usize) -> usize {
    HI_K + (dim - HI_K) / 2
}

/// Byte stride of one packed compact row: `[i8; HI_K]`, split-half-16 `u4` tail
/// (`(dim - HI_K) / 2` bytes), and `dim / GROUP` little-endian `u32` words
/// holding `(bf16_zero << 16) | bf16_scale`.
#[inline(always)]
pub(super) const fn compact_row_stride(dim: usize) -> usize {
    compact_sz_offset(dim) + (dim / GROUP) * size_of::<u32>()
}

/// Build the legacy symmetric INT8 scale for one weight slice, returning `(scale, absmax)`.
#[inline]
fn sym_i8_scale(values: &[f32]) -> Result<(f32, f32)> {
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
    Ok((scale, maximum))
}

/// Quantize one [`GROUP`]-element weight slice and verify the bound premise.
/// Returns the group's maximum absolute weight.
fn quantize_group(values: &[f32], codes: &mut [i8], scale_out: &mut f32) -> Result<f32> {
    let (scale, maximum) = sym_i8_scale(values)?;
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

/// Quantize one FP32 row into the legacy symmetric `I8G64` format and verify its premise.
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

/// Quantize one FP32 row (length `dim`, positive multiple of [`GROUP`]) into the compact
/// permuted `I8(32) + U4G64(dim - 32)` layout and compute certified Cauchy-Schwarz + FP32
/// rounding multipliers `[hi_scale, r_hi, r_lo]`. Returns the row's maximum `|zero|`.
pub(super) fn quantize_compact_row(row: &[f32], perm: &[u32], dst: &mut [u8], meta_out: &mut [f32; 3]) -> Result<f32> {
    let dim = row.len();
    let groups = dim / GROUP;
    let sz_off = compact_sz_offset(dim);
    debug_assert_eq!(perm.len(), dim);
    debug_assert_eq!(dst.len(), compact_row_stride(dim));

    let mut hi_vals = [0.0_f32; HI_K];
    for (slot, &col) in hi_vals.iter_mut().zip(&perm[..HI_K]) {
        *slot = row[col as usize];
    }
    let (mut hi_scale, _) = sym_i8_scale(&hi_vals)?;
    if !(127.0_f32 * hi_scale).is_finite() {
        hi_scale = 0.0;
    }
    let (mut hi_res_sq, mut hi_w_sq, mut hi_what_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (j, &value) in hi_vals.iter().enumerate() {
        let code = if hi_scale == 0.0 {
            0_i8
        } else {
            (f64::from(value) / f64::from(hi_scale))
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8
        };
        dst[j] = code as u8;
        let w = f64::from(value);
        // `code` (7 bits) * `hi_scale` (24 bits) is exact in IEEE-754 binary64.
        let wh = f64::from(code) * f64::from(hi_scale);
        let diff = w - wh;
        hi_res_sq += diff * diff;
        hi_w_sq += w * w;
        hi_what_sq += wh * wh;
    }

    let (mut lo_res_sq, mut lo_w_sq, mut lo_cs_sq, mut lo_z_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut max_zero_abs = 0.0_f32;
    let (lo_codes, sz_bytes) = dst[HI_K..].split_at_mut(sz_off - HI_K);
    for g in 0..groups {
        let start = HI_K + g * LO_GROUP;
        let end = (start + LO_GROUP).min(dim);
        let len = end - start;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &col in &perm[start..end] {
            let v = row[col as usize];
            ensure!(v.is_finite(), "screened head weights must be finite");
            lo = lo.min(v);
            hi = hi.max(v);
        }
        // Mid-riser 16-bin asymmetric quantization with BF16 (scale, zero).
        let span = f64::from(hi) - f64::from(lo);
        let scale_f64 = span / 16.0;
        let zero_f64 = f64::from(lo) + 0.5 * scale_f64;
        let mut scale_bits = half::bf16::from_f32(scale_f64 as f32).to_bits();
        let mut zero_bits = half::bf16::from_f32(zero_f64 as f32).to_bits();
        let mut scale = f32::from_bits((scale_bits as u32) << 16);
        let mut zero = f32::from_bits((zero_bits as u32) << 16);
        if !scale.is_finite()
            || !zero.is_finite()
            || !(15.0_f32 * scale).is_finite()
            || !(15.0 * f64::from(scale) + f64::from(zero)).is_finite()
        {
            scale = 0.0;
            zero = 0.0;
            scale_bits = 0;
            zero_bits = 0;
        }
        max_zero_abs = max_zero_abs.max(zero.abs());
        let packed_sz = ((zero_bits as u32) << 16) | (scale_bits as u32);
        sz_bytes[g * 4..g * 4 + 4].copy_from_slice(&packed_sz.to_le_bytes());

        let grp_dst = &mut lo_codes[g * 32..g * 32 + len / 2];
        for half in 0..len / 32 {
            let base = start + half * 32;
            let chunk_dst = &mut grp_dst[half * 16..half * 16 + 16];
            for k in 0..16 {
                let w0 = row[perm[base + k] as usize];
                let w1 = row[perm[base + k + 16] as usize];
                let q0 = if scale == 0.0 {
                    0_u8
                } else {
                    ((f64::from(w0) - f64::from(zero)) / f64::from(scale))
                        .round_ties_even()
                        .clamp(0.0, 15.0) as u8
                };
                let q1 = if scale == 0.0 {
                    0_u8
                } else {
                    ((f64::from(w1) - f64::from(zero)) / f64::from(scale))
                        .round_ties_even()
                        .clamp(0.0, 15.0) as u8
                };
                chunk_dst[k] = q0 | (q1 << 4);
                for (w_f32, q) in [(w0, q0), (w1, q1)] {
                    let w = f64::from(w_f32);
                    let cs = f64::from(q) * f64::from(scale);
                    let z = f64::from(zero);
                    let diff = w - (cs + z);
                    lo_res_sq += diff * diff;
                    lo_w_sq += w * w;
                    lo_cs_sq += cs * cs;
                    lo_z_sq += z * z;
                }
            }
        }
    }

    let g_ref = gamma(dim);
    // `+ 24` covers per-group zero combination, vector reduction, and `fl(q +/- bound)`.
    let g_scr = gamma(dim + groups + 24);
    let g_z = gamma(groups + 8);
    let hi_err = hi_res_sq.sqrt() * (1.0 + 1e-10) + g_ref * hi_w_sq.sqrt() + (g_scr + 1e-12) * hi_what_sq.sqrt();
    let lo_err = lo_res_sq.sqrt() * (1.0 + 1e-10)
        + g_ref * lo_w_sq.sqrt()
        + (g_scr + 1e-12) * lo_cs_sq.sqrt()
        + (g_z + 1e-12) * lo_z_sq.sqrt();
    // `1 + 1e-5` covers the two FP32 FMAs forming `bound` plus final `q +/- bound` rounding.
    *meta_out = [
        hi_scale,
        round_up_f32(hi_err * (1.0 + 1e-5)),
        round_up_f32(lo_err * (1.0 + 1e-5)),
    ];
    Ok(max_zero_abs)
}

/// Record one row's compact upper bound, lower-bound maximum, and top-2 approximate logit.
/// Marks `lower_max = NaN` if any quantity is non-finite so `finish` falls back safely.
#[inline(always)]
fn record_row(row_idx: u32, q: f32, bound: f32, upper_slot: &mut f32, lower_max: &mut f32, top_q: &mut BlockTopQ) {
    let hi = q + bound;
    let lo = q - bound;
    *upper_slot = hi;
    if !q.is_finite() || !bound.is_finite() || !hi.is_finite() || !lo.is_finite() {
        *lower_max = f32::NAN;
    } else {
        if lo > *lower_max {
            *lower_max = lo;
        }
        top_q.push(row_idx, q);
    }
}

/// Approximate logit `q` for `R` permuted inputs against one compact `I8(32) + U4G64(dim - 32)` row.
///
/// Multiplies integer codes by each group scale prior to accumulating with `x` so subnormal
/// scales (times integer codes) incur zero subnormal rounding error.
///
/// # Safety
/// The caller must enable `S`'s target features, and slices must match `dim`.
#[inline(always)]
unsafe fn compact_row_multi<S: crate::simd::Simd, const R: usize>(
    xs: &[&[f32]],
    group_sums: &[&[f32]],
    row: &[u8],
    hi_scale: f32,
    dim: usize,
) -> [f32; R] {
    let groups = dim / GROUP;
    let full_groups = groups - 1;
    let sz_off = compact_sz_offset(dim);
    let sz_bytes = &row[sz_off..];
    let mut zacc = [0.0_f32; R];
    for g in 0..groups {
        let sz = u32::from_le_bytes([
            sz_bytes[g * 4],
            sz_bytes[g * 4 + 1],
            sz_bytes[g * 4 + 2],
            sz_bytes[g * 4 + 3],
        ]);
        let zero = f32::from_bits(sz & 0xFFFF_0000);
        for r in 0..R {
            zacc[r] = zero.mul_add(group_sums[r][g], zacc[r]);
        }
    }
    // SAFETY: `S` is enabled by the caller and every offset stays strictly below `dim`.
    unsafe {
        let mut acc = [S::zero(); R];
        let hsv = S::splat(hi_scale);
        let hi_ptr = row.as_ptr() as *const i8;
        for j in (0..HI_K).step_by(8) {
            let w = S::mul(S::load_i8(hi_ptr.add(j)), hsv);
            for r in 0..R {
                acc[r] = S::fma(S::load(xs[r].as_ptr().add(j)), w, acc[r]);
            }
        }
        let lo_ptr = row.as_ptr().add(HI_K);
        for g in 0..full_groups {
            let sz = u32::from_le_bytes([
                sz_bytes[g * 4],
                sz_bytes[g * 4 + 1],
                sz_bytes[g * 4 + 2],
                sz_bytes[g * 4 + 3],
            ]);
            let sv = S::splat(f32::from_bits(sz << 16));
            let base = HI_K + g * LO_GROUP;
            for half in 0..2usize {
                let ws = S::load_u4x32(lo_ptr.add(g * 32 + half * 16));
                let off = base + half * 32;
                for (k, u) in ws.into_iter().enumerate() {
                    let w = S::mul(u, sv);
                    for r in 0..R {
                        acc[r] = S::fma(S::load(xs[r].as_ptr().add(off + k * 8)), w, acc[r]);
                    }
                }
            }
        }
        // Final 32-element trailing group.
        let tail_sz = u32::from_le_bytes([
            sz_bytes[full_groups * 4],
            sz_bytes[full_groups * 4 + 1],
            sz_bytes[full_groups * 4 + 2],
            sz_bytes[full_groups * 4 + 3],
        ]);
        let sv = S::splat(f32::from_bits(tail_sz << 16));
        let ws = S::load_u4x32(lo_ptr.add(full_groups * 32));
        let tail_base = HI_K + full_groups * LO_GROUP;
        for (k, u) in ws.into_iter().enumerate() {
            let w = S::mul(u, sv);
            for r in 0..R {
                acc[r] = S::fma(S::load(xs[r].as_ptr().add(tail_base + k * 8)), w, acc[r]);
            }
        }
        std::array::from_fn(|r| S::sum(acc[r]) + zacc[r])
    }
}

/// Screen `R` query rows against a contiguous slice of compact vocabulary rows.
///
/// # Safety
/// The caller must enable `S`'s target features and supply consistent lengths.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn compact_block_n<S: crate::simd::Simd, const R: usize>(
    xs: &[&[f32]],
    group_sums: &[&[f32]],
    hi_l2: &[f32],
    lo_l2: &[f32],
    eta: &[f32],
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    rows: std::ops::Range<usize>,
    upper: &mut [&mut [f32]],
    lower_max: &mut [f32],
    top_q: &mut [BlockTopQ],
) {
    let dim = xs[0].len();
    let stride = compact_row_stride(dim);
    for (local_i, i) in rows.enumerate() {
        let row_bytes = &data[local_i * stride..(local_i + 1) * stride];
        let [hi_scale, r_hi, r_lo] = meta[local_i];
        // SAFETY: `S` is enabled by the caller and slice shapes were validated at entry.
        let qs = unsafe { compact_row_multi::<S, R>(xs, group_sums, row_bytes, hi_scale, dim) };
        let row_idx = (base_row + i) as u32;
        for r in 0..R {
            let bound = r_hi.mul_add(hi_l2[r], r_lo.mul_add(lo_l2[r], eta[r]));
            record_row(
                row_idx,
                qs[r],
                bound,
                &mut upper[r][i],
                &mut lower_max[r],
                &mut top_q[r],
            );
        }
    }
}

/// Generic 8-lane tiled compact screen across `1..=MAX_ROWS` query inputs (`AVX2`, `NEON`, `Portable`).
///
/// # Safety
/// The caller must enable `S`'s target features and supply shapes matching `dim`.
#[inline(always)]
unsafe fn screen_compact_block_rows<S: crate::simd::Simd, const MAX_CHUNK: usize>(
    inputs: &CompactInputs<'_>,
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    upper: &mut [&mut [f32]],
) -> ([f32; MAX_ROWS], [BlockTopQ; MAX_ROWS]) {
    const VOCAB_TILE: usize = 4;
    let n = inputs.xs.len();
    let stride = compact_row_stride(inputs.xs[0].len());
    let vocab_len = upper[0].len();
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    let mut top_q = [BlockTopQ::EMPTY; MAX_ROWS];
    if n == 1 {
        // SAFETY: single query matches validated input slices.
        unsafe {
            compact_block_n::<S, 1>(
                inputs.xs,
                inputs.group_sums,
                inputs.hi_l2,
                inputs.lo_l2,
                inputs.eta,
                data,
                meta,
                base_row,
                0..vocab_len,
                upper,
                &mut lower_max[..1],
                &mut top_q[..1],
            );
        }
        return (lower_max, top_q);
    }
    let mut i0 = 0;
    while i0 < vocab_len {
        let tile_len = (vocab_len - i0).min(VOCAB_TILE);
        let tile_data = &data[i0 * stride..(i0 + tile_len) * stride];
        let tile_meta = &meta[i0..i0 + tile_len];
        let mut r = 0;
        while r < n {
            let rem = (n - r).min(MAX_CHUNK);
            let rows = i0..i0 + tile_len;
            macro_rules! dispatch_rem {
                ($k:literal) => {
                    compact_block_n::<S, $k>(
                        &inputs.xs[r..r + $k],
                        &inputs.group_sums[r..r + $k],
                        &inputs.hi_l2[r..r + $k],
                        &inputs.lo_l2[r..r + $k],
                        &inputs.eta[r..r + $k],
                        tile_data,
                        tile_meta,
                        base_row,
                        rows,
                        &mut upper[r..r + $k],
                        &mut lower_max[r..r + $k],
                        &mut top_q[r..r + $k],
                    )
                };
            }
            // SAFETY: `S` is enabled by the caller and `r + rem <= n`.
            unsafe {
                match rem {
                    1 => dispatch_rem!(1),
                    2 => dispatch_rem!(2),
                    3 => dispatch_rem!(3),
                    _ => dispatch_rem!(4),
                }
            }
            r += rem;
        }
        i0 += tile_len;
    }
    (lower_max, top_q)
}

/// 16-lane AVX-512F single-pass compact `I8(32) + U4G64(dim - 32)` screen for `R` in `1..=12`.
/// Streams one 16-lane weight vector at a time and computes the per-group zero offsets before
/// opening the `R` vector accumulators so all `R <= 12` rows fit in ZMM registers without spills.
/// Per-row FMA order is independent of `R`, matching single-row `select` bitwise.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and all slices must have validated shapes
/// with `inputs.xs.len() == R`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn screen_compact_avx512_n<const R: usize>(
    inputs: &CompactInputs<'_>,
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    upper: &mut [&mut [f32]],
) -> ([f32; MAX_ROWS], [BlockTopQ; MAX_ROWS]) {
    use std::arch::x86_64::*;
    let dim = inputs.xs[0].len();
    let groups = dim / GROUP;
    let full_groups = groups - 1;
    let sz_off = compact_sz_offset(dim);
    let stride = compact_row_stride(dim);
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    let mut top_q = [BlockTopQ::EMPTY; MAX_ROWS];
    let x_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs.xs[r].as_ptr());
    let sum_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs.group_sums[r].as_ptr());
    let hi_l2: [f32; R] = std::array::from_fn(|r| inputs.hi_l2[r]);
    let lo_l2: [f32; R] = std::array::from_fn(|r| inputs.lo_l2[r]);
    let eta: [f32; R] = std::array::from_fn(|r| inputs.eta[r]);
    // SAFETY: AVX-512F/AVX2/FMA are enabled and every pointer stays within validated slices.
    unsafe {
        let m0f = _mm_set1_epi8(0x0f);
        for (i, &[hi_scale, r_hi, r_lo]) in meta.iter().enumerate() {
            let rp = data.as_ptr().add(i * stride);
            let sz_ptr = rp.add(sz_off) as *const u32;
            let mut zacc = [0.0_f32; R];
            for g in 0..groups {
                let zero = f32::from_bits(sz_ptr.add(g).read_unaligned() & 0xFFFF_0000);
                for r in 0..R {
                    zacc[r] = zero.mul_add(*sum_ptrs[r].add(g), zacc[r]);
                }
            }
            let mut acc = [_mm512_setzero_ps(); R];
            let hsv = _mm512_set1_ps(hi_scale);
            for sub in 0..2usize {
                let off = sub * 16;
                let raw = _mm_loadu_si128(rp.add(off) as *const __m128i);
                let w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw)), hsv);
                for r in 0..R {
                    acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off)), w, acc[r]);
                }
            }
            let lp = rp.add(HI_K);
            for g in 0..full_groups {
                let sz = sz_ptr.add(g).read_unaligned();
                let sv = _mm512_set1_ps(f32::from_bits(sz << 16));
                let base = HI_K + g * LO_GROUP;
                let gp = lp.add(g * 32);
                for half in 0..2usize {
                    let raw = _mm_loadu_si128(gp.add(half * 16) as *const __m128i);
                    let off = base + half * 32;
                    let w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, m0f))), sv);
                    for r in 0..R {
                        acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off)), w_lo, acc[r]);
                    }
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                    let w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), sv);
                    for r in 0..R {
                        acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off + 16)), w_hi, acc[r]);
                    }
                }
            }
            let tail_sz = sz_ptr.add(full_groups).read_unaligned();
            let sv = _mm512_set1_ps(f32::from_bits(tail_sz << 16));
            let raw = _mm_loadu_si128(lp.add(full_groups * 32) as *const __m128i);
            let tail_base = HI_K + full_groups * LO_GROUP;
            let w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, m0f))), sv);
            for r in 0..R {
                acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(tail_base)), w_lo, acc[r]);
            }
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
            let w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), sv);
            for r in 0..R {
                acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(tail_base + 16)), w_hi, acc[r]);
            }
            let row_idx = (base_row + i) as u32;
            for r in 0..R {
                let q = _mm512_reduce_add_ps(acc[r]) + zacc[r];
                let bound = r_hi.mul_add(hi_l2[r], r_lo.mul_add(lo_l2[r], eta[r]));
                record_row(row_idx, q, bound, &mut upper[r][i], &mut lower_max[r], &mut top_q[r]);
            }
        }
    }
    (lower_max, top_q)
}

/// AVX-512F compact screen dispatcher over `1..=MAX_ROWS` inputs.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and `1..=MAX_ROWS` inputs must be passed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn screen_compact_block_avx512(
    inputs: &CompactInputs<'_>,
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    upper: &mut [&mut [f32]],
) -> ([f32; MAX_ROWS], [BlockTopQ; MAX_ROWS]) {
    macro_rules! dispatch {
        ($k:literal) => {
            // SAFETY: CPU features and slice lengths matching `$k` are guaranteed by caller.
            unsafe { screen_compact_avx512_n::<$k>(inputs, data, meta, base_row, upper) }
        };
    }
    match inputs.xs.len() {
        1 => dispatch!(1),
        2 => dispatch!(2),
        3 => dispatch!(3),
        4 => dispatch!(4),
        5 => dispatch!(5),
        6 => dispatch!(6),
        7 => dispatch!(7),
        8 => dispatch!(8),
        9 => dispatch!(9),
        10 => dispatch!(10),
        11 => dispatch!(11),
        _ => dispatch!(12),
    }
}

/// AVX2/FMA wrapper for [`screen_compact_block_rows`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn screen_compact_block_avx2(
    inputs: &CompactInputs<'_>,
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    upper: &mut [&mut [f32]],
) -> ([f32; MAX_ROWS], [BlockTopQ; MAX_ROWS]) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { screen_compact_block_rows::<crate::simd::Avx2, 4>(inputs, data, meta, base_row, upper) }
}

/// Dispatch multi-row compact block screening to `isa` or the portable oracle.
pub(super) fn screen_compact_block_dispatch(
    isa: Option<VectorIsa>,
    inputs: &CompactInputs<'_>,
    data: &[u8],
    meta: &[[f32; 3]],
    base_row: usize,
    upper: &mut [&mut [f32]],
) -> ([f32; MAX_ROWS], [BlockTopQ; MAX_ROWS]) {
    // SAFETY: `VectorIsa::for_simd` already verified CPU feature availability for `isa`.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => screen_compact_block_avx512(inputs, data, meta, base_row, upper),
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => screen_compact_block_avx2(inputs, data, meta, base_row, upper),
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => {
                screen_compact_block_rows::<crate::simd::Neon, 4>(inputs, data, meta, base_row, upper)
            }
            Some(_) => unreachable!("unsupported vector backend"),
            None => screen_compact_block_rows::<crate::simd::Portable, 4>(inputs, data, meta, base_row, upper),
        }
    }
}

/// Approximate logit `q` and `S = sum_g s_g n_g` for `R` inputs against one
/// legacy symmetric `I8G64` row.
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

/// Evaluate legacy `I8G64` `(lower, upper)` bounds for a slice of candidate row IDs using `S`.
///
/// # Safety
/// The caller must enable `S`'s target features and keep every candidate ID in bounds.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn score_i8_candidates<S: crate::simd::Simd>(
    x: &[f32],
    norms: &[f32],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    candidates: &[u32],
    out_upper: &mut [f32],
    out_lower: &mut [f32],
) {
    let dim = x.len();
    let groups = dim / GROUP;
    for (idx, &row) in candidates.iter().enumerate() {
        let r = row as usize;
        let row_codes = &codes[r * dim..(r + 1) * dim];
        let row_scales = &scales[r * groups..(r + 1) * groups];
        // SAFETY: `S` is enabled and `row` is a valid vocabulary index.
        let ([q], [s]) = unsafe { screen_row_multi::<S, 1>(&[x], row_codes, row_scales, &[norms]) };
        let bound = kappa.mul_add(s, ETA);
        out_upper[idx] = q + bound;
        out_lower[idx] = q - bound;
    }
}

/// Evaluate legacy `I8G64` `(lower, upper)` bounds for candidate row IDs with AVX-512F.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and every candidate ID must be in bounds.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn score_i8_candidates_avx512(
    x: &[f32],
    norms: &[f32],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    candidates: &[u32],
    out_upper: &mut [f32],
    out_lower: &mut [f32],
) {
    use std::arch::x86_64::*;
    let dim = x.len();
    let groups = dim / GROUP;
    let xp = x.as_ptr();
    // SAFETY: AVX-512F/AVX2/FMA are enabled and indices stay strictly in bounds.
    unsafe {
        for (idx, &row) in candidates.iter().enumerate() {
            let r = row as usize;
            let cp = codes.as_ptr().add(r * dim);
            let row_scales = &scales[r * groups..(r + 1) * groups];
            let mut acc = _mm512_setzero_ps();
            let mut total = 0.0_f32;
            for (g, &scale) in row_scales.iter().enumerate() {
                let sv = _mm512_set1_ps(scale);
                let base = g * GROUP;
                for sub in 0..4usize {
                    let off = base + sub * 16;
                    let raw = _mm_loadu_si128(cp.add(off) as *const __m128i);
                    let w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw)), sv);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(off)), w, acc);
                }
                total = scale.mul_add(norms[g], total);
            }
            let q = _mm512_reduce_add_ps(acc);
            let bound = kappa.mul_add(total, ETA);
            out_upper[idx] = q + bound;
            out_lower[idx] = q - bound;
        }
    }
}

/// AVX2/FMA wrapper for [`score_i8_candidates`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_i8_candidates_avx2(
    x: &[f32],
    norms: &[f32],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    candidates: &[u32],
    out_upper: &mut [f32],
    out_lower: &mut [f32],
) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe {
        score_i8_candidates::<crate::simd::Avx2>(x, norms, codes, scales, kappa, candidates, out_upper, out_lower)
    }
}

/// Dispatch stage-2 legacy `I8G64` bound refinement over candidate row indices.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_i8_candidates_dispatch(
    isa: Option<VectorIsa>,
    x: &[f32],
    norms: &[f32],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    candidates: &[u32],
    out_upper: &mut [f32],
    out_lower: &mut [f32],
) {
    // SAFETY: `VectorIsa::for_simd` verified CPU features for `isa`.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => {
                score_i8_candidates_avx512(x, norms, codes, scales, kappa, candidates, out_upper, out_lower);
            }
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => {
                score_i8_candidates_avx2(x, norms, codes, scales, kappa, candidates, out_upper, out_lower);
            }
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => {
                score_i8_candidates::<crate::simd::Neon>(
                    x, norms, codes, scales, kappa, candidates, out_upper, out_lower,
                );
            }
            Some(_) => unreachable!("unsupported vector backend"),
            None => {
                score_i8_candidates::<crate::simd::Portable>(
                    x, norms, codes, scales, kappa, candidates, out_upper, out_lower,
                );
            }
        }
    }
}
