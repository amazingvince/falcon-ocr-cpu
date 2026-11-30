//! Prefill projections `C[m][n] = sum_k A[m][k] * W[n][k]` for quantized
//! weights, replacing "dequantize the whole matrix, then a general GEMM".
//!
//! The weights are dequantized once per call into 16-column FP32 panels
//! (`[n/16][k][16]`), which stay cache-resident while every row block of `A`
//! streams past them. The AVX2/FMA micro-kernel keeps a 6x16 output tile in
//! twelve registers over the whole reduction (`k` is at most a few thousand
//! here), so partial sums never leave registers, and the epilogue writes the
//! tile directly in its final form: plain, or through the squared-ReLU gate
//! of interleaved `[gate, up]` channels (the W13 intermediate then never
//! reaches memory).
//!
//! Every output is one FMA chain over ascending `k` starting from zero:
//! deterministic and independent of the thread count, but not the summation
//! order of the `gemm` crate, so results differ from it at rounding level.
//! The row-block scheduler is `driver::tiled_gemm`, shared with the INT16
//! kernels.
use rayon::prelude::*;

use super::driver::{self, MR, PanelKernel};

/// Output channels per panel.
pub(crate) const NR: usize = 16;

/// Where a finished 6x16 tile goes.
pub(crate) enum Epilogue<'a> {
    /// `out[m][n] = C[m][n]`.
    Store(&'a mut [f32]),
    /// `out[m][i] = squared_relu_glu(C[m][2i], C[m][2i + 1])` (`n / 2` columns).
    Glu(&'a mut [f32]),
    /// `out[m][n] += C[m][n]` (a residual add fused into the product).
    Add(&'a mut [f32]),
}

/// The floating-point panel micro-kernel ISA. All variants agree bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    /// 16-lane AVX-512F 6x16 tile (`avx512f`, `avx2`, `fma`).
    Avx512,
    /// 8-lane AVX2/FMA 6x16 tile (`avx2`, `fma`).
    Avx2,
    /// 8-lane NEON 6x16 tile (`aarch64`).
    Neon,
}

impl Isa {
    /// Whether this CPU runs `self` natively (detected once per process).
    pub(crate) fn available(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            static FEATURES: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
            let (avx512, avx2) = *FEATURES.get_or_init(|| {
                (
                    std::is_x86_feature_detected!("avx512f"),
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
                )
            });
            match self {
                Self::Avx512 => avx512 && avx2,
                Self::Avx2 => avx2,
                Self::Neon => false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            matches!(self, Self::Neon)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = self;
            false
        }
    }

    /// Resolve the FP32 panel ISA for `simd` (`None` for `Scalar` or unsupported hosts).
    pub(crate) fn for_simd(simd: crate::kernels::Simd) -> Option<Self> {
        match simd {
            crate::kernels::Simd::Auto if Self::Avx512.available() => Some(Self::Avx512),
            crate::kernels::Simd::Auto | crate::kernels::Simd::Avx2 if Self::Avx2.available() => Some(Self::Avx2),
            crate::kernels::Simd::Auto | crate::kernels::Simd::Neon if Self::Neon.available() => Some(Self::Neon),
            _ => None,
        }
    }
}

/// Whether [`gemm`] runs natively here for this backend (otherwise callers
/// keep their existing path).
pub(crate) fn available(simd: crate::kernels::Simd) -> bool {
    Isa::for_simd(simd).is_some()
}

/// Dequantize an `n x k` matrix into panels: `row(r, dst)` writes output
/// channel `r` (`k` values). `n` must be a multiple of [`NR`].
pub(crate) fn pack_panels(n: usize, k: usize, row: impl Fn(usize, &mut [f32]) + Sync, panels: &mut Vec<f32>) {
    assert_eq!(n % NR, 0, "panel GEMM needs whole panels");
    panels.resize(n * k, 0.0);
    panels.par_chunks_mut(k * NR).enumerate().for_each_init(
        || vec![0.0_f32; NR * k],
        |rows, (panel, dst)| {
            for j in 0..NR {
                row(panel * NR + j, &mut rows[j * k..(j + 1) * k]);
            }
            // Block `k` in 64-element strips (16 * 64 * 4 = 4 KB in L1) so
            // both the 16 source strips and sequential `dst` writes stay hot.
            const K_TILE: usize = 64;
            for k0 in (0..k).step_by(K_TILE) {
                let k1 = (k0 + K_TILE).min(k);
                for kk in k0..k1 {
                    let out = &mut dst[kk * NR..(kk + 1) * NR];
                    for (j, slot) in out.iter_mut().enumerate() {
                        *slot = rows[j * k + kk];
                    }
                }
            }
        },
    );
}

/// FP32 weight panels from [`pack_panels`] (`[n / 16][k][16]`) paired with
/// the once-resolved tile [`Isa`].
struct F32Panels<'a> {
    panels: &'a [f32],
    isa: Isa,
}

impl PanelKernel<NR> for F32Panels<'_> {
    type Packed = f32;
    /// `[group][k][6]`, zero-padding the last group.
    fn pack_rows(&self, a: &[f32], rows: usize, padded: usize, k: usize, row_scale: Option<&[f32]>, out: &mut [f32]) {
        for g in 0..padded / MR {
            let dst = &mut out[g * k * MR..(g + 1) * k * MR];
            for r in 0..MR {
                let row = g * MR + r;
                if row < rows {
                    let src = &a[row * k..(row + 1) * k];
                    match row_scale {
                        Some(scale) => {
                            let s = scale[row];
                            for (kk, &v) in src.iter().enumerate() {
                                dst[kk * MR + r] = v * s;
                            }
                        }
                        None => {
                            for (kk, &v) in src.iter().enumerate() {
                                dst[kk * MR + r] = v;
                            }
                        }
                    }
                } else {
                    for kk in 0..k {
                        dst[kk * MR + r] = 0.0;
                    }
                }
            }
        }
    }
    unsafe fn tile(&self, k: usize, a: &[f32], panel: usize, tile: &mut [[f32; NR]; MR]) {
        let b = &self.panels[panel * k * NR..(panel + 1) * k * NR];
        // SAFETY: `gemm` verified `self.isa.available()`; both packed operands hold `k` steps.
        unsafe { kernel(self.isa, k, a, b, tile) }
    }
}

/// `C = A * W^T` for `a` (`m x k`, row-major) and `panels` from
/// [`pack_panels`], written through `epilogue` on `isa`. With `row_scale`, row
/// `r` of `A` is used as `a[r][k] * row_scale[r]` (an RMS norm folded into
/// packing: the same product `rms_norm_row` stores).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(
    isa: Isa,
    a: &[f32],
    m: usize,
    k: usize,
    panels: &[f32],
    n: usize,
    row_scale: Option<&[f32]>,
    epilogue: Epilogue<'_>,
) {
    assert!(isa.available(), "panel GEMM ISA {isa:?} unavailable on this CPU");
    assert_eq!(panels.len(), n * k, "panel GEMM weight shape");
    driver::tiled_gemm(&F32Panels { panels, isa }, a, m, k, n, row_scale, epilogue);
}

/// One 6x16 tile over the whole reduction on `isa` (no per-tile CPUID).
#[inline(always)]
unsafe fn kernel(isa: Isa, k: usize, a: &[f32], b: &[f32], tile: &mut [[f32; NR]; MR]) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { kernel_avx512(k, a.as_ptr(), b.as_ptr(), tile) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { kernel_avx2(k, a.as_ptr(), b.as_ptr(), tile) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { kernel_generic::<crate::simd::Neon>(k, a.as_ptr(), b.as_ptr(), tile) },
        _ => {
            let _ = (k, a, b, tile);
            unreachable!("panel GEMM ISA {isa:?} checked by caller")
        }
    }
}

/// 16-lane AVX-512F 6x16 tile: one ZMM load of `B` and six ZMM FMAs per `k`
/// step (EVEX broadcast on `A`). Bitwise identical to [`kernel_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn kernel_avx512(k: usize, a: *const f32, b: *const f32, tile: &mut [[f32; NR]; MR]) {
    use std::arch::x86_64::*;
    unsafe {
        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let mut c2 = _mm512_setzero_ps();
        let mut c3 = _mm512_setzero_ps();
        let mut c4 = _mm512_setzero_ps();
        let mut c5 = _mm512_setzero_ps();
        let mut kk = 0;
        while kk + 4 <= k {
            for u in 0..4 {
                let bv = _mm512_loadu_ps(b.add((kk + u) * NR));
                let ap = a.add((kk + u) * MR);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(1)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(2)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(3)), bv, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(4)), bv, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(5)), bv, c5);
            }
            kk += 4;
        }
        while kk < k {
            let bv = _mm512_loadu_ps(b.add(kk * NR));
            let ap = a.add(kk * MR);
            c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap), bv, c0);
            c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(1)), bv, c1);
            c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(2)), bv, c2);
            c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(3)), bv, c3);
            c4 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(4)), bv, c4);
            c5 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(5)), bv, c5);
            kk += 1;
        }
        _mm512_storeu_ps(tile[0].as_mut_ptr(), c0);
        _mm512_storeu_ps(tile[1].as_mut_ptr(), c1);
        _mm512_storeu_ps(tile[2].as_mut_ptr(), c2);
        _mm512_storeu_ps(tile[3].as_mut_ptr(), c3);
        _mm512_storeu_ps(tile[4].as_mut_ptr(), c4);
        _mm512_storeu_ps(tile[5].as_mut_ptr(), c5);
    }
}

/// The 6x16 tile for instruction set `S`: twelve accumulators, every output
/// one FMA chain over ascending `k`. `S::splat` of an `A` element has the
/// lanes of `_mm256_broadcast_ss`, so the AVX2 instantiation is bitwise the
/// original intrinsics kernel (`tests::generic_kernel_is_bitwise_the_portable_and_handwritten_kernels`).
#[inline(always)]
unsafe fn kernel_generic<S: crate::simd::Simd>(k: usize, a: *const f32, b: *const f32, tile: &mut [[f32; NR]; MR]) {
    unsafe {
        let mut c = [[S::zero(); 2]; MR];
        for kk in 0..k {
            let b0 = S::load(b.add(kk * NR));
            let b1 = S::load(b.add(kk * NR + 8));
            let ap = a.add(kk * MR);
            for (r, acc) in c.iter_mut().enumerate() {
                let x = S::splat(*ap.add(r));
                acc[0] = S::fma(x, b0, acc[0]);
                acc[1] = S::fma(x, b1, acc[1]);
            }
        }
        for (row, acc) in c.iter().enumerate() {
            S::store(tile[row].as_mut_ptr(), acc[0]);
            S::store(tile[row].as_mut_ptr().add(8), acc[1]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2(k: usize, a: *const f32, b: *const f32, tile: &mut [[f32; NR]; MR]) {
    unsafe { kernel_generic::<crate::simd::Avx2>(k, a, b, tile) }
}

/// The original hand-written AVX2 kernel: the bitwise oracle of the generic one.
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2_reference(k: usize, a: *const f32, b: *const f32, tile: &mut [[f32; NR]; MR]) {
    use std::arch::x86_64::*;
    unsafe {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c40 = _mm256_setzero_ps();
        let mut c41 = _mm256_setzero_ps();
        let mut c50 = _mm256_setzero_ps();
        let mut c51 = _mm256_setzero_ps();
        for kk in 0..k {
            let b0 = _mm256_loadu_ps(b.add(kk * NR));
            let b1 = _mm256_loadu_ps(b.add(kk * NR + 8));
            let ap = a.add(kk * MR);
            let x = _mm256_broadcast_ss(&*ap);
            c00 = _mm256_fmadd_ps(x, b0, c00);
            c01 = _mm256_fmadd_ps(x, b1, c01);
            let x = _mm256_broadcast_ss(&*ap.add(1));
            c10 = _mm256_fmadd_ps(x, b0, c10);
            c11 = _mm256_fmadd_ps(x, b1, c11);
            let x = _mm256_broadcast_ss(&*ap.add(2));
            c20 = _mm256_fmadd_ps(x, b0, c20);
            c21 = _mm256_fmadd_ps(x, b1, c21);
            let x = _mm256_broadcast_ss(&*ap.add(3));
            c30 = _mm256_fmadd_ps(x, b0, c30);
            c31 = _mm256_fmadd_ps(x, b1, c31);
            let x = _mm256_broadcast_ss(&*ap.add(4));
            c40 = _mm256_fmadd_ps(x, b0, c40);
            c41 = _mm256_fmadd_ps(x, b1, c41);
            let x = _mm256_broadcast_ss(&*ap.add(5));
            c50 = _mm256_fmadd_ps(x, b0, c50);
            c51 = _mm256_fmadd_ps(x, b1, c51);
        }
        for (row, (lo, hi)) in [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)]
            .into_iter()
            .enumerate()
        {
            _mm256_storeu_ps(tile[row].as_mut_ptr(), lo);
            _mm256_storeu_ps(tile[row].as_mut_ptr().add(8), hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Simd;

    fn matrix(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 2654435761 + seed * 97) % 2003) as f32 - 1001.0) / 977.0)
            .collect()
    }

    #[test]
    fn matches_f64_reference_and_glu_is_gated_store() {
        let Some(isa) = Isa::for_simd(Simd::Auto) else {
            return;
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(7).build().unwrap();
        for (m, k, n) in [(1, 64, 16), (13, 768, 48), (97, 1024, 32), (200, 2304, 64), (9, 7, 16)] {
            let a = matrix(m * k, 1);
            let w = matrix(n * k, 2);
            let mut panels = Vec::new();
            pool.install(|| pack_panels(n, k, |r, dst| dst.copy_from_slice(&w[r * k..(r + 1) * k]), &mut panels));
            let mut out = vec![f32::NAN; m * n];
            pool.install(|| gemm(isa, &a, m, k, &panels, n, None, Epilogue::Store(&mut out)));
            for row in 0..m {
                for col in 0..n {
                    let (mut exact, mut magnitude) = (0.0_f64, 0.0_f64);
                    for kk in 0..k {
                        let p = a[row * k + kk] as f64 * w[col * k + kk] as f64;
                        exact += p;
                        magnitude += p.abs();
                    }
                    let got = out[row * n + col] as f64;
                    assert!(
                        (got - exact).abs() <= k as f64 * f32::EPSILON as f64 * magnitude + 1e-6,
                        "m{m} k{k} n{n} ({row},{col}): {got} vs {exact}"
                    );
                }
            }
            let mut gated = vec![f32::NAN; m * n / 2];
            pool.install(|| gemm(isa, &a, m, k, &panels, n, None, Epilogue::Glu(&mut gated)));
            // Row scales equal pre-scaled rows; Add equals Store then +=.
            let scale: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 / 7.0).collect();
            let scaled: Vec<f32> = a.iter().enumerate().map(|(i, v)| v * scale[i / k]).collect();
            let mut direct = vec![f32::NAN; m * n];
            pool.install(|| gemm(isa, &scaled, m, k, &panels, n, None, Epilogue::Store(&mut direct)));
            let mut folded = vec![f32::NAN; m * n];
            pool.install(|| gemm(isa, &a, m, k, &panels, n, Some(&scale), Epilogue::Store(&mut folded)));
            assert!(direct.iter().zip(&folded).all(|(x, y)| x.to_bits() == y.to_bits()));
            let base: Vec<f32> = (0..m * n).map(|i| (i % 17) as f32 - 8.0).collect();
            let mut added = base.clone();
            pool.install(|| gemm(isa, &a, m, k, &panels, n, None, Epilogue::Add(&mut added)));
            for ((x, b), c) in added.iter().zip(&base).zip(&out) {
                assert_eq!(x.to_bits(), (b + c).to_bits());
            }
            for row in 0..m {
                for i in 0..n / 2 {
                    let expected = crate::kernels::squared_relu_glu(out[row * n + 2 * i], out[row * n + 2 * i + 1]);
                    assert_eq!(gated[row * (n / 2) + i].to_bits(), expected.to_bits());
                }
            }
            // Thread count and explicit Avx2 backend never change the result.
            let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let mut again = vec![f32::NAN; m * n];
            single.install(|| gemm(isa, &a, m, k, &panels, n, None, Epilogue::Store(&mut again)));
            assert!(out.iter().zip(&again).all(|(x, y)| x.to_bits() == y.to_bits()));
            if Isa::Avx2.available() && isa != Isa::Avx2 {
                let mut avx2_out = vec![f32::NAN; m * n];
                pool.install(|| gemm(Isa::Avx2, &a, m, k, &panels, n, None, Epilogue::Store(&mut avx2_out)));
                assert!(out.iter().zip(&avx2_out).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }

    /// Every available ISA kernel (AVX-512, AVX2, NEON) against the portable
    /// instantiation and, on x86, the original handwritten AVX2 intrinsics.
    #[test]
    fn generic_kernel_is_bitwise_the_portable_and_handwritten_kernels() {
        if !available(Simd::Auto) {
            return;
        }
        for k in [7, 64, 768, 2304] {
            let a = matrix(k * MR, 5);
            let b = matrix(k * NR, 6);
            let mut portable = [[f32::NAN; NR]; MR];
            unsafe {
                kernel_generic::<crate::simd::Portable>(k, a.as_ptr(), b.as_ptr(), &mut portable);
            }
            let bits = |tile: &[[f32; NR]; MR]| tile.map(|row| row.map(f32::to_bits));
            for isa in [Isa::Avx512, Isa::Avx2, Isa::Neon] {
                if !isa.available() {
                    continue;
                }
                let mut got = [[f32::NAN; NR]; MR];
                unsafe { kernel(isa, k, &a, &b, &mut got) };
                assert_eq!(bits(&got), bits(&portable), "{isa:?} k {k}");
            }
            #[cfg(target_arch = "x86_64")]
            {
                let mut reference = [[f32::NAN; NR]; MR];
                unsafe { kernel_avx2_reference(k, a.as_ptr(), b.as_ptr(), &mut reference) };
                assert_eq!(bits(&portable), bits(&reference), "k {k}");
            }
        }
    }

    /// Prefill-shaped throughput against the `gemm` crate path.
    #[test]
    #[ignore = "timing probe; run in release with --nocapture"]
    fn prefill_throughput_probe() {
        let Some(isa) = Isa::for_simd(Simd::Auto) else {
            return;
        };
        let m = 6544;
        for (name, k, n) in [
            ("qkv", 768, 2048),
            ("wo", 1024, 768),
            ("w13", 768, 4608),
            ("w2", 2304, 768),
        ] {
            let a = matrix(m * k, 3);
            let w = matrix(n * k, 4);
            let mut out = vec![0.0_f32; m * n];
            let flops = 2.0 * (m * k * n) as f64;
            let t = std::time::Instant::now();
            for _ in 0..3 {
                crate::kernels::linear_with_simd(&a, m, k, &w, n, &mut out, Simd::Auto);
            }
            let crate_s = t.elapsed().as_secs_f64() / 3.0;
            let mut panels = Vec::new();
            let t = std::time::Instant::now();
            for _ in 0..3 {
                pack_panels(n, k, |r, dst| dst.copy_from_slice(&w[r * k..(r + 1) * k]), &mut panels);
                gemm(isa, &a, m, k, &panels, n, None, Epilogue::Store(&mut out));
            }
            let panel_s = t.elapsed().as_secs_f64() / 3.0;
            println!(
                "{name}: gemm crate {:.1} ms ({:.2} TFLOP/s), panels {:.1} ms ({:.2} TFLOP/s)",
                crate_s * 1e3,
                flops / crate_s / 1e12,
                panel_s * 1e3,
                flops / panel_s / 1e12
            );
        }
    }
}
