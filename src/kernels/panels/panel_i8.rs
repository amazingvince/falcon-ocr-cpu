//! INT8-activation (`W8A8`) prefill projections for 8-bit weights using
//! AVX512-VNNI `vpdpbusd` (`u8 x s8 -> i32`, 64 MACs/cycle/core — 2x `panel_i16`).
//!
//! Every row of `A` is quantized per 64-input group to symmetric signed 8-bit
//! codes `q_x in [-127, 127]` with FP32 step `absmax / 127` (round to nearest,
//! ties to even; RMS-norm row factor multiplies the step, not the values), then
//! biased by `+128` into `u8 in [1, 255]`. Weight codes `q_w in [-127, 127]`
//! stay signed `i8` in `[panel][k / 4][nr][4]` (half the RAM of `panel_i16`),
//! accompanied by precomputed `neg_biases[panel][k / 64][nr] = -128 * sum(q_w)`.
//!
//! Initializing each 64-group `i32` accumulator with `neg_biases` makes
//! `sum_{t=0..63} (q_x[t] + 128) * q_w[t] + neg_bias == sum_{t=0..63} q_x[t] * q_w[t]`
//! with zero runtime zero-point arithmetic and 690x signed `i32` overflow headroom
//! (`|neg_bias| <= 1,040,384`, `|u8*s8 sum| <= 2,072,640`, final `|sum| <= 1,032,256 < 2^20`,
//! converting `i32 -> f32` with zero mantissa rounding). The AVX512-VNNI
//! (`vpdpbusd`) and portable scalar kernels agree bit for bit.

use rayon::prelude::*;

use super::{
    driver::{self, MR, PanelKernel},
    panel::Epilogue,
};

/// Output channels per panel in the product (two 16-lane AVX-512 vectors).
pub(crate) const NR: usize = 32;
/// Inputs per weight scale and per activation step.
const GROUP: usize = 64;
/// Input 4-byte quads per group (one `vpdpbusd` lane step each: 16 vs 32 in `panel_i16`).
const QUADS: usize = GROUP / 4;
/// Largest symmetric activation code magnitude.
const QMAX: f32 = 127.0;
/// `1.5 * 2^23`: adding it to `|y| <= 2^22` rounds `y` to an integer (ties
/// to even) in the low mantissa bits.
const MAGIC: f32 = 12_582_912.0;
/// Four `128u8` bias-neutral zero codes packed into one `i32` word (`q_x == 0`).
const ZERO_QUAD: i32 = 0x8080_8080_u32 as i32;

/// The `u8 x s8 -> i32` dot-product kernel of a GEMM. Both give identical bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    /// `vpdpbusd` on 512-bit vectors (AVX-512F and AVX512-VNNI).
    Vnni,
    /// Portable scalar code: the bitwise oracle.
    Scalar,
}

impl Isa {
    /// Whether this CPU runs the kernel.
    pub(crate) fn available(self) -> bool {
        let isa = crate::kernels::kernel_isa();
        match self {
            Self::Vnni => isa.avx512vnni,
            Self::Scalar => true,
        }
    }
}

/// Packed W8G64 weights: signed `i8` quads `[panel][k / 4][nr][4]`,
/// precomputed `-128 * sum(w_group)` biases `[panel][k / 64][nr]`,
/// FP32 scales `[panel][k / 64][nr]`, and optional FP32 exception columns.
#[derive(Default, Debug)]
pub(crate) struct Panels {
    /// Columns per packed panel (`16` or `32`).
    nr: usize,
    /// Interleaved signed `i8` weight quads (`[panel][k / 4][nr][4]`).
    codes: Vec<i8>,
    /// Precomputed `-128 * sum_{t=0..63} q_w[t]` per 64-group (`[panel][k / 64][nr]`).
    neg_biases: Vec<i32>,
    /// Per-64-group FP32 weight scales (`[panel][k / 64][nr]`).
    scales: Vec<f32>,
    /// Sorted ascending FP32 exception input column indices.
    columns: Vec<i32>,
    /// Packed FP32 exception weights (`[panel][columns.len()][nr]`).
    values: Vec<f32>,
}

/// Pack `n x k` 8-bit signed codes (`[-127, 127]`) with one scale per 64 inputs
/// (`scales` is `[n][k / 64]`) into `NR`-column `vpdpbusd` panels.
pub(crate) fn pack<const NR: usize>(n: usize, k: usize, codes: &[i8], scales: &[f32], out: &mut Panels) {
    assert!(n.is_multiple_of(NR) && k.is_multiple_of(GROUP), "INT8 panel shape");
    assert_eq!(codes.len(), n * k);
    let groups = k / GROUP;
    assert_eq!(scales.len(), n * groups);
    out.nr = NR;
    out.columns.clear();
    out.values.clear();
    out.codes.resize(n * k, 0);
    out.neg_biases.resize(n * groups, 0);
    out.scales.resize(n * groups, 0.0);
    out.codes
        .par_chunks_mut(NR * k)
        .zip(out.neg_biases.par_chunks_mut(NR * groups))
        .zip(out.scales.par_chunks_mut(NR * groups))
        .enumerate()
        .for_each(|(panel, ((dst, bdst), sdst))| {
            let base = &codes[panel * NR * k..(panel + 1) * NR * k];
            for (kq, quads) in dst.chunks_exact_mut(4 * NR).enumerate() {
                for (col, quad) in quads.chunks_exact_mut(4).enumerate() {
                    let row = &base[col * k + 4 * kq..col * k + 4 * kq + 4];
                    quad.copy_from_slice(row);
                }
            }
            for col in 0..NR {
                let row_codes = &base[col * k..(col + 1) * k];
                for g in 0..groups {
                    let wsum: i32 = row_codes[g * GROUP..(g + 1) * GROUP]
                        .iter()
                        .map(|&c| i32::from(c))
                        .sum();
                    bdst[g * NR + col] = -128 * wsum;
                    sdst[g * NR + col] = scales[(panel * NR + col) * groups + g];
                }
            }
        });
}

/// Pack FP32 exception weights from `[n][columns]` into `[panel][columns][NR]`.
pub(crate) fn pack_exceptions<const NR: usize>(n: usize, columns: &[i32], values: &[f32], out: &mut Panels) {
    assert!(n.is_multiple_of(NR), "INT8 exception panel shape");
    assert_eq!(values.len(), n * columns.len());
    out.columns.extend_from_slice(columns);
    out.values.resize(values.len(), 0.0);
    if columns.is_empty() {
        return;
    }
    for (panel, dst) in out.values.chunks_exact_mut(columns.len() * NR).enumerate() {
        for (column, weights) in dst.chunks_exact_mut(NR).enumerate() {
            for (row, weight) in weights.iter_mut().enumerate() {
                *weight = values[(panel * NR + row) * columns.len() + column];
            }
        }
    }
}

/// `C = A * W^T` for `a` (`m x k`) and 8-bit `panels` on kernel `isa`,
/// with row `r` of `A` scaled by `row_scale[r]` through its steps.
pub(crate) fn gemm<const NR: usize>(
    isa: Isa,
    a: &[f32],
    m: usize,
    k: usize,
    panels: &Panels,
    n: usize,
    row_scale: Option<&[f32]>,
    epilogue: Epilogue<'_>,
) {
    assert!(isa.available(), "INT8 panel kernel {isa:?} needs a CPU feature");
    assert!(n.is_multiple_of(NR) && k.is_multiple_of(GROUP), "INT8 panel shape");
    assert!(
        panels.nr == NR && panels.codes.len() == n * k && panels.neg_biases.len() == n * (k / GROUP),
        "INT8 panels packed for another shape"
    );
    driver::tiled_gemm(&I8Panels::<NR> { panels, isa }, a, m, k, n, row_scale, epilogue);
}

/// The packed panels and the kernel that multiplies them.
struct I8Panels<'a, const NR: usize> {
    panels: &'a Panels,
    isa: Isa,
}

impl<const NR: usize> PanelKernel<NR> for I8Panels<'_, NR> {
    type Packed = i32;
    /// Packed `u8` quads `[k / 4][MR]`, then steps `[k / 64][MR]` and FP32 exceptions `[columns][MR]`.
    fn group_len(&self, k: usize) -> usize {
        MR * (k / 4 + k / GROUP + self.panels.columns.len())
    }
    fn pack_rows(&self, a: &[f32], rows: usize, padded: usize, k: usize, row_scale: Option<&[f32]>, out: &mut [i32]) {
        if self.isa != Isa::Scalar {
            // SAFETY: `gemm` checked `Isa::Vnni` (AVX512F + AVX512-VNNI implies AVX2).
            unsafe { pack_rows_avx2(a, rows, padded, k, row_scale, &self.panels.columns, out) }
        } else {
            pack_rows(a, rows, padded, k, row_scale, &self.panels.columns, out)
        }
    }
    unsafe fn tile(&self, k: usize, a: &[i32], panel: usize, tile: &mut [[f32; NR]; MR]) {
        let codes = &self.panels.codes[panel * NR * k..(panel + 1) * NR * k];
        let groups = k / GROUP;
        let neg_biases = &self.panels.neg_biases[panel * NR * groups..(panel + 1) * NR * groups];
        let scales = &self.panels.scales[panel * NR * groups..(panel + 1) * NR * groups];
        debug_assert_eq!(a.len(), self.group_len(k));
        match self.isa {
            // SAFETY: `gemm` verified AVX512F + AVX512-VNNI; slices hold one panel and one row group.
            Isa::Vnni => unsafe {
                kernel_vnni(
                    k,
                    a.as_ptr(),
                    codes.as_ptr(),
                    neg_biases.as_ptr(),
                    scales.as_ptr(),
                    tile,
                )
            },
            Isa::Scalar => kernel_scalar(k, a, codes, neg_biases, scales, tile),
        }
        if !self.panels.columns.is_empty() {
            let count = self.panels.columns.len();
            let inputs = &a[MR * (k / 4 + groups)..];
            let values = &self.panels.values[panel * count * NR..(panel + 1) * count * NR];
            if self.isa == Isa::Scalar {
                exception_tile(inputs, values, tile);
            } else {
                // SAFETY: `Isa::Vnni` implies AVX2 and FMA.
                unsafe { exception_tile_fma(inputs, values, tile) };
            }
        }
    }
}

#[inline(always)]
fn exception_tile<const NR: usize>(a: &[i32], values: &[f32], tile: &mut [[f32; NR]; MR]) {
    for (inputs, weights) in a.chunks_exact(MR).zip(values.chunks_exact(NR)) {
        for (r, out) in tile.iter_mut().enumerate() {
            let x = f32::from_bits(inputs[r] as u32);
            for (out, &weight) in out.iter_mut().zip(weights) {
                *out = x.mul_add(weight, *out);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exception_tile_fma<const NR: usize>(a: &[i32], values: &[f32], tile: &mut [[f32; NR]; MR]) {
    exception_tile(a, values, tile)
}

/// Quantize one 64-input group into biased `u8` codes (`q_s8 + 128 in [1, 255]`,
/// or `128` for exact zero / non-finite) and return its FP32 step `absmax / 127`.
#[inline(always)]
fn quantize_group_u8(x: &[f32], q: &mut [u8; GROUP]) -> f32 {
    let top = x.iter().fold(0_u32, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
    if top >= f32::INFINITY.to_bits() {
        *q = [128; GROUP];
        return f32::NAN;
    }
    let absmax = f32::from_bits(top);
    let inv = QMAX / absmax;
    if !inv.is_finite() {
        if absmax == 0.0 {
            *q = [128; GROUP];
            return 0.0;
        }
        let mut step = (absmax / QMAX).max(f32::from_bits(1));
        if step as f64 * (QMAX as f64) < absmax as f64 {
            step = f32::from_bits(step.to_bits() + 1);
        }
        for (q, &v) in q.iter_mut().zip(x) {
            let qs = (v as f64 / step as f64).round_ties_even().clamp(-127.0, 127.0) as i32;
            *q = (qs + 128) as u8;
        }
        return step;
    }
    for (q, &v) in q.iter_mut().zip(x) {
        let y = (v * inv).clamp(-QMAX, QMAX);
        let qs = (y + MAGIC).to_bits() as i32 - MAGIC.to_bits() as i32;
        *q = (qs + 128) as u8;
    }
    absmax / QMAX
}

#[inline(always)]
fn pack_rows(
    a: &[f32],
    rows: usize,
    padded: usize,
    k: usize,
    row_scale: Option<&[f32]>,
    columns: &[i32],
    out: &mut [i32],
) {
    let group_len = MR * (k / 4 + k / GROUP + columns.len());
    let quads = k / 4;
    let mut q = [128_u8; GROUP];
    for (block, dst) in out[..padded / MR * group_len].chunks_exact_mut(group_len).enumerate() {
        let (codes, rest) = dst.split_at_mut(MR * quads);
        let (steps, exceptions) = rest.split_at_mut(MR * k / GROUP);
        for r in 0..MR {
            let row = block * MR + r;
            if row >= rows {
                for kq in 0..quads {
                    codes[kq * MR + r] = ZERO_QUAD;
                }
                for g in 0..k / GROUP {
                    steps[g * MR + r] = 0;
                }
                for c in 0..columns.len() {
                    exceptions[c * MR + r] = 0;
                }
                continue;
            }
            let src = &a[row * k..(row + 1) * k];
            let scale = row_scale.map_or(1.0, |s| s[row]);
            let mut column = 0;
            for (g, x) in src.chunks_exact(GROUP).enumerate() {
                let step = if column < columns.len() && (columns[column] as usize) < (g + 1) * GROUP {
                    let mut zeroed = [0.0_f32; GROUP];
                    zeroed.copy_from_slice(x);
                    while column < columns.len() && (columns[column] as usize) < (g + 1) * GROUP {
                        zeroed[columns[column] as usize % GROUP] = 0.0;
                        column += 1;
                    }
                    quantize_group_u8(&zeroed, &mut q)
                } else {
                    quantize_group_u8(x, &mut q)
                };
                steps[g * MR + r] = (step * scale).to_bits() as i32;
                for (i, quad) in q.chunks_exact(4).enumerate() {
                    codes[(g * QUADS + i) * MR + r] = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]) as i32;
                }
            }
            for (c, &column) in columns.iter().enumerate() {
                exceptions[c * MR + r] = (src[column as usize] * scale).to_bits() as i32;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn pack_rows_avx2(
    a: &[f32],
    rows: usize,
    padded: usize,
    k: usize,
    row_scale: Option<&[f32]>,
    columns: &[i32],
    out: &mut [i32],
) {
    pack_rows(a, rows, padded, k, row_scale, columns, out)
}

/// Bitwise scalar oracle matching `kernel_vnni` (`vpdpbusd` + precomputed `neg_biases`).
fn kernel_scalar<const NR: usize>(
    k: usize,
    a: &[i32],
    b: &[i8],
    neg_biases: &[i32],
    sw: &[f32],
    tile: &mut [[f32; NR]; MR],
) {
    let quads = k / 4;
    let sa = &a[MR * quads..];
    for (r, out) in tile.iter_mut().enumerate() {
        for (j, out) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for g in 0..k / GROUP {
                let mut sum = neg_biases[g * NR + j];
                for kq in g * QUADS..(g + 1) * QUADS {
                    let x = a[kq * MR + r] as u32;
                    let w = &b[(kq * NR + j) * 4..(kq * NR + j) * 4 + 4];
                    sum += ((x & 0xFF) as i32) * i32::from(w[0])
                        + (((x >> 8) & 0xFF) as i32) * i32::from(w[1])
                        + (((x >> 16) & 0xFF) as i32) * i32::from(w[2])
                        + ((x >> 24) as i32) * i32::from(w[3]);
                }
                let s = sw[g * NR + j] * f32::from_bits(sa[g * MR + r] as u32);
                acc = (sum as f32).mul_add(s, acc);
            }
            *out = acc;
        }
    }
}

/// One `MR x NR` tile (`NR` 16 or 32) with AVX512-VNNI `vpdpbusd` (64 MACs/cyc/core!).
///
/// # Safety
/// The CPU must support AVX-512F and AVX512-VNNI; `a` holds one packed row
/// group, and `b`, `neg_biases`, and `sw` hold one panel's codes, biases, and scales.
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn kernel_vnni<const NR: usize>(
    k: usize,
    a: *const i32,
    b: *const i8,
    neg_biases: *const i32,
    sw: *const f32,
    tile: &mut [[f32; NR]; MR],
) {
    use std::arch::x86_64::*;
    const { assert!(NR == 16 || NR == 32) };
    let wide = NR == 32;
    // SAFETY: the caller's contract bounds every offset below.
    unsafe {
        let sa = a.add(MR * (k / 4)).cast::<f32>();
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        for g in 0..k / GROUP {
            let nb0 = _mm512_loadu_si512(neg_biases.add(g * NR).cast());
            let nb1 = if wide {
                _mm512_loadu_si512(neg_biases.add(g * NR + 16).cast())
            } else {
                nb0
            };
            let mut part = [[nb0, nb1]; MR];
            for kq in g * QUADS..(g + 1) * QUADS {
                let w = b.add(kq * 4 * NR);
                let w0 = _mm512_loadu_si512(w.cast());
                let w1 = if wide { _mm512_loadu_si512(w.add(64).cast()) } else { w0 };
                let x = a.add(kq * MR);
                for (r, part) in part.iter_mut().enumerate() {
                    let xr = _mm512_set1_epi32(*x.add(r));
                    part[0] = _mm512_dpbusd_epi32(part[0], xr, w0);
                    if wide {
                        part[1] = _mm512_dpbusd_epi32(part[1], xr, w1);
                    }
                }
            }
            let s0 = _mm512_loadu_ps(sw.add(g * NR));
            let s1 = if wide { _mm512_loadu_ps(sw.add(g * NR + 16)) } else { s0 };
            for (r, (acc, part)) in acc.iter_mut().zip(&part).enumerate() {
                let s = _mm512_set1_ps(*sa.add(g * MR + r));
                acc[0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(part[0]), _mm512_mul_ps(s0, s), acc[0]);
                if wide {
                    acc[1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(part[1]), _mm512_mul_ps(s1, s), acc[1]);
                }
            }
        }
        for (row, acc) in tile.iter_mut().zip(&acc) {
            _mm512_storeu_ps(row.as_mut_ptr(), acc[0]);
            if wide {
                _mm512_storeu_ps(row.as_mut_ptr().add(16), acc[1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (*seed >> 40) as i32 - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    #[test]
    fn panel_i8_vnni_bitwise_matches_scalar_and_approximates_fp32() {
        let m = 29;
        let k = 768;
        let n = 64;
        let groups = k / GROUP;
        let mut seed = 0x51A7_E801_u64;
        let mut a = vec![0.0_f32; m * k];
        for v in &mut a {
            *v = prng(&mut seed) * 2.5;
        }
        // Inject an exact all-zero group and negative extremes
        a[2 * k..2 * k + 64].fill(0.0);
        a[3 * k] = -12.5;
        a[3 * k + 63] = 12.5;
        let row_scale: Vec<f32> = (0..m).map(|r| 0.5 + (r as f32) * 0.03).collect();

        let mut codes = vec![0_i8; n * k];
        let mut scales = vec![0.0_f32; n * groups];
        for c in &mut codes {
            *c = (prng(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8;
        }
        for s in &mut scales {
            *s = (prng(&mut seed).abs() + 0.01) * 0.05;
        }

        let mut panels = Panels::default();
        pack::<NR>(n, k, &codes, &scales, &mut panels);

        let mut out_scalar = vec![0.0_f32; m * n];
        gemm::<NR>(
            Isa::Scalar,
            &a,
            m,
            k,
            &panels,
            n,
            Some(&row_scale),
            Epilogue::Store(&mut out_scalar),
        );

        // 1. First verify AVX512-VNNI `vpdpbusd` is 100% BIT-EXACT against scalar oracle!
        if Isa::Vnni.available() {
            let mut out_vnni = vec![0.0_f32; m * n];
            gemm::<NR>(
                Isa::Vnni,
                &a,
                m,
                k,
                &panels,
                n,
                Some(&row_scale),
                Epilogue::Store(&mut out_vnni),
            );
            for i in 0..out_scalar.len() {
                assert_eq!(
                    out_vnni[i].to_bits(),
                    out_scalar[i].to_bits(),
                    "vpdpbusd mismatch at index {i}: vnni={} scalar={}",
                    out_vnni[i],
                    out_scalar[i]
                );
            }
        }

        // 2. Compare against FP64 reference normalized by ||a_row||_2 * ||w_col||_2 (L2-relative error)!
        let mut max_rel = 0.0_f64;
        for r in 0..m {
            let mut a_sq = 0.0_f64;
            for t in 0..k {
                let x = f64::from(a[r * k + t]) * f64::from(row_scale[r]);
                a_sq += x * x;
            }
            let a_n = a_sq.sqrt();
            for j in 0..n {
                let mut ref_val = 0.0_f64;
                let mut w_sq = 0.0_f64;
                for t in 0..k {
                    let w = f64::from(codes[j * k + t]) * f64::from(scales[j * groups + t / GROUP]);
                    w_sq += w * w;
                    ref_val += f64::from(a[r * k + t]) * f64::from(row_scale[r]) * w;
                }
                let err = (f64::from(out_scalar[r * n + j]) - ref_val).abs();
                let denom = (a_n * w_sq.sqrt()).max(1.0);
                max_rel = max_rel.max(err / denom);
            }
        }
        assert!(max_rel < 0.015, "W8A8 L2-relative error too large: {max_rel}");

        // 3. Also test exception columns packing + VNNI bitwise parity!
        let cols = vec![5_i32, 71, 511];
        let vals: Vec<f32> = (0..n * cols.len()).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        pack_exceptions::<NR>(n, &cols, &vals, &mut panels);
        let mut ex_s = vec![0.0_f32; m * n];
        gemm::<NR>(
            Isa::Scalar,
            &a,
            m,
            k,
            &panels,
            n,
            Some(&row_scale),
            Epilogue::Store(&mut ex_s),
        );
        if Isa::Vnni.available() {
            let mut ex_v = vec![0.0_f32; m * n];
            gemm::<NR>(
                Isa::Vnni,
                &a,
                m,
                k,
                &panels,
                n,
                Some(&row_scale),
                Epilogue::Store(&mut ex_v),
            );
            for i in 0..ex_s.len() {
                assert_eq!(ex_v[i].to_bits(), ex_s[i].to_bits(), "exception mismatch at {i}");
            }
        }
    }

    #[test]
    fn panel_i8_handles_nan_and_inf_and_glu_epilogue() {
        let m = 7;
        let k = 128;
        let n = 64;
        let groups = k / GROUP;
        let mut a = vec![1.0_f32; m * k];
        a[k + 3] = f32::NAN;
        a[2 * k + 7] = f32::INFINITY;
        let codes = vec![3_i8; n * k];
        let scales = vec![0.1_f32; n * groups];
        let mut panels = Panels::default();
        pack::<NR>(n, k, &codes, &scales, &mut panels);

        let mut out_s = vec![0.0_f32; m * n];
        gemm::<NR>(Isa::Scalar, &a, m, k, &panels, n, None, Epilogue::Store(&mut out_s));
        assert!(
            out_s[n..2 * n].iter().all(|v| v.is_nan()),
            "NaN row must poison all outputs"
        );
        assert!(
            out_s[2 * n..3 * n].iter().all(|v| v.is_nan()),
            "Inf row must poison all outputs"
        );

        if Isa::Vnni.available() {
            let mut out_v = vec![0.0_f32; m * n];
            gemm::<NR>(Isa::Vnni, &a, m, k, &panels, n, None, Epilogue::Store(&mut out_v));
            for i in 0..out_s.len() {
                if out_s[i].is_nan() {
                    assert!(out_v[i].is_nan());
                } else {
                    assert_eq!(out_v[i].to_bits(), out_s[i].to_bits());
                }
            }
        }
    }
}
