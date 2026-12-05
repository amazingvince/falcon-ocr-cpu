//! Exact greedy selection over the vocabulary head through an INT8 screen.
//!
//! The FP32 head stays authoritative. An INT8 copy (64-channel groups, absmax
//! /127 FP32 scales, ties-to-even codes) gives each row an approximate logit
//! `q_v` together with a rigorous bound `B_v` such that `|L_v - q_v| <= B_v`,
//! where `L_v` is the FP32 logit that *any* summation order of the reference
//! dot product produces. With `tau = max_u (q_u - B_u)`, every row whose
//! reference logit can reach the maximum satisfies `q_v + B_v >= tau`. Those
//! candidate rows are recomputed with the reference dot kernel if several remain, so the chosen
//! token, including torch's first-index tie break, equals the argmax over the
//! complete FP32 logits. Anything outside the proof's assumptions (nonfinite
//! or huge activations, too many candidates) falls back, and so does a run
//! without a vector backend (no AVX2/FMA or NEON, or the scalar backend),
//! where the screen is exact but slower than the head it replaces: the caller
//! then evaluates the full FP32 head, reproducing its exact behaviour.
//!
//! Bound terms, for one row with groups `g`, scales `s_g`, `n_g = ||x_g||_1`:
//! * quantization: `|w - c*s| <= s/2 * (1 + 2^-20)`, verified in f64 at build;
//! * reference FP32 rounding: `gamma_n * sum|x_i w_i|`, with `|w| <= 127.5 s`;
//! * screen FP32 rounding: `gamma_(n+groups+8) * sum|x_i c_i s|`.
//!
//! All three are proportional to `S_v = sum_g s_g n_g`; `kappa` bounds their
//! sum with slack for the FP32 evaluation of `S_v` and `q_v +/- B_v`.

use crate::kernels::Dot;
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Input channels per quantization group.
pub(crate) const GROUP: usize = 64;
/// Beyond this many candidates the full FP32 head is cheaper to evaluate.
pub(crate) const CANDIDATE_LIMIT: usize = 1024;
/// Vocabulary rows per parallel screening task.
const BLOCK: usize = 512;
/// Absolute slack covering subnormal rounding in the screen.
const ETA: f32 = 7.888_609e-31; // 2^-100
/// Inputs per [`ScreenedHead::select_rows`] call.
pub(crate) const MAX_ROWS: usize = 8;

/// Quantized vocabulary head and bounds used to screen exact argmax candidates.
pub(crate) struct ScreenedHead {
    vocab: usize,
    dim: usize,
    groups: usize,
    codes: crate::buf::Buf<i8>,
    scales: crate::buf::Buf<f32>,
    weight_abs_max: f32,
    kappa: f32,
}

/// Per-session scratch, allocated before decode so warm steps never allocate.
#[derive(Default)]
pub(crate) struct HeadScratch {
    upper: Vec<f32>,
    lower_max: Vec<f32>,
    candidates: Vec<u32>,
    norms: Vec<f32>,
}

impl HeadScratch {
    /// Size scratch for this head and reserve room for the candidate limit.
    pub(crate) fn reserve(&mut self, head: &ScreenedHead) {
        self.upper.resize(head.vocab, 0.0);
        self.lower_max.resize(head.vocab.div_ceil(BLOCK), f32::NEG_INFINITY);
        self.norms.resize(head.groups, 0.0);
        self.candidates
            .reserve(CANDIDATE_LIMIT + 1 - self.candidates.len().min(CANDIDATE_LIMIT + 1));
    }
}

/// Outcome of one screened selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Screened {
    /// Exact argmax over the full FP32 logits, and the number of certified candidates.
    Token { token: u32, candidates: usize },
    /// Outside the proof's assumptions; evaluate the full FP32 head instead.
    Fallback { candidates: usize },
}

fn gamma(n: usize) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let nu = n as f64 * u;
    assert!(nu < 1.0, "gamma dimension overflow");
    nu / (1.0 - nu)
}

fn expected_kappa(dim: usize) -> f64 {
    let groups = dim / GROUP;
    (0.5 * (1.0 + 2f64.powi(-20)) + gamma(dim) * 127.5 * (1.0 + 2f64.powi(-20)) + gamma(dim + groups + 8) * 127.0)
        * (1.0 + 1e-3)
        + 2e-3
}

/// Vector backend resolved once per [`ScreenedHead`] call from `Simd`.
#[derive(Clone, Copy)]
enum ScreenIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Portable,
}

impl ScreenIsa {
    /// Whether screening with this backend beats evaluating the full FP32 head.
    ///
    /// Only the vector backends do. The portable screen is exact too, but each
    /// of its `vocab * dim` products is an `f32::mul_add`, which without a
    /// compile-time FMA target is a libm call (and software arithmetic on a
    /// CPU without FMA), while the full head's scalar reference dot is a plain
    /// multiply and add. Measured on an FMA host for a 65536 x 768 head on one
    /// thread: 180 ms per token for the portable screen against 66 ms for the
    /// scalar FP32 head. [`ScreenedHead::select`] and
    /// [`ScreenedHead::select_rows`] therefore report `Fallback` for it, as
    /// they did before the screen had a portable backend.
    fn beats_full_head(self) -> bool {
        !matches!(self, Self::Portable)
    }

    fn for_simd(simd: crate::kernels::Simd) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            static FEATURES: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
            let (avx512, avx2) = *FEATURES.get_or_init(|| {
                (
                    std::is_x86_feature_detected!("avx512f"),
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
                )
            });
            match simd {
                crate::kernels::Simd::Auto if avx512 && avx2 => Self::Avx512,
                crate::kernels::Simd::Auto | crate::kernels::Simd::Avx2 if avx2 => Self::Avx2,
                _ => Self::Portable,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match simd {
                crate::kernels::Simd::Auto | crate::kernels::Simd::Neon => Self::Neon,
                _ => Self::Portable,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = simd;
            Self::Portable
        }
    }
}

impl ScreenedHead {
    /// Quantize and verify `weights` (`[vocab][dim]`, row-major FP32).
    pub(crate) fn build(weights: &[f32], vocab: usize, dim: usize) -> Result<Self> {
        ensure!(
            vocab > 0 && dim > 0 && dim.is_multiple_of(GROUP),
            "screened head needs a nonempty head with 64-channel groups"
        );
        ensure!(
            vocab.checked_mul(dim) == Some(weights.len()) && vocab <= u32::MAX as usize,
            "screened head shape"
        );
        let groups = dim / GROUP;
        let mut codes = vec![0_i8; weights.len()];
        let mut scales = vec![0.0_f32; vocab * groups];
        let weight_abs_max = codes
            .par_chunks_mut(dim)
            .zip(scales.par_chunks_mut(groups))
            .zip(weights.par_chunks(dim))
            .map(|((codes, scales), row)| quantize_row(row, codes, scales))
            .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?;
        ensure!(weight_abs_max.is_finite(), "screened head weights must be finite");
        let kappa = expected_kappa(dim);
        ensure!(kappa < 0.53, "screened head bound is unexpectedly loose");
        let kappa_f32 = (kappa as f32).next_up();
        Ok(Self {
            vocab,
            dim,
            groups,
            codes: crate::buf::Buf::Owned(codes),
            scales: crate::buf::Buf::Owned(scales),
            weight_abs_max,
            kappa: kappa_f32,
        })
    }

    /// A screen stored in a kernel-ready model file (written by
    /// `Model::write_packed` from `build`), used in place.
    pub(crate) fn from_mapped(
        vocab: usize,
        dim: usize,
        map: &std::sync::Arc<memmap2::Mmap>,
        codes: std::ops::Range<usize>,
        scales: std::ops::Range<usize>,
        weight_abs_max: f32,
        kappa: f32,
    ) -> Result<Self> {
        ensure!(
            vocab > 0 && vocab <= u32::MAX as usize && dim > 0 && dim.is_multiple_of(GROUP),
            "mapped screen shape"
        );
        let min_kappa = (expected_kappa(dim) as f32).next_up();
        ensure!(
            weight_abs_max.is_finite()
                && weight_abs_max >= 0.0
                && kappa.is_finite()
                && kappa >= min_kappa
                && kappa < 0.53,
            "mapped screen constants"
        );
        let groups = dim / GROUP;
        let code_len = vocab
            .checked_mul(dim)
            .ok_or_else(|| anyhow::anyhow!("mapped screen shape overflow"))?;
        let scale_len = vocab
            .checked_mul(groups)
            .ok_or_else(|| anyhow::anyhow!("mapped screen scales overflow"))?;
        Ok(Self {
            vocab,
            dim,
            groups,
            codes: crate::buf::Buf::mapped(map, codes, code_len)?,
            scales: crate::buf::Buf::mapped(map, scales, scale_len)?,
            weight_abs_max,
            kappa,
        })
    }

    /// Code bytes, scale bytes, and the bound constants (`weight_abs_max`, `kappa`).
    pub(crate) fn raw_parts(&self) -> (&[u8], &[u8], f32, f32) {
        (self.codes.bytes(), self.scales.bytes(), self.weight_abs_max, self.kappa)
    }

    /// Bytes occupied by quantized codes and scales.
    pub(crate) fn payload_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * size_of::<f32>()
    }

    /// Select the FP32 argmax for one normalized hidden row `x`.
    ///
    /// `fp32` is the authoritative `[vocab][dim]` head and `dot` the exact
    /// reference kernel used for full-head logits (`kernels::dot_kernel`).
    /// Without a vector backend for `simd` (no AVX2/FMA or NEON, or
    /// `Simd::Scalar`) this returns `Fallback` without screening: the full
    /// FP32 head is the faster exact path there ([`ScreenIsa::beats_full_head`]).
    pub(crate) fn select(
        &self,
        x: &[f32],
        fp32: &[f32],
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut HeadScratch,
    ) -> Screened {
        let isa = ScreenIsa::for_simd(simd);
        if !isa.beats_full_head() {
            assert_eq!(x.len(), self.dim, "screened head input width");
            assert_eq!(fp32.len(), self.vocab * self.dim, "screened head FP32 shape");
            return Screened::Fallback { candidates: 0 };
        }
        self.select_isa(x, fp32, isa, dot, scratch)
    }

    /// [`ScreenedHead::select`] on a given backend, whatever its speed: the
    /// screen itself, which the tests also run on the portable backend.
    fn select_isa(&self, x: &[f32], fp32: &[f32], isa: ScreenIsa, dot: Dot, scratch: &mut HeadScratch) -> Screened {
        assert_eq!(x.len(), self.dim, "screened head input width");
        assert_eq!(fp32.len(), self.vocab * self.dim, "screened head FP32 shape");
        let fallback = Screened::Fallback { candidates: 0 };
        if !self.prepare(x, scratch) {
            return fallback;
        }
        let norms = &scratch.norms;
        let (dim, groups, kappa, vocab) = (self.dim, self.groups, self.kappa, self.vocab);
        let upper_all = crate::team::SharedMut::new(&mut scratch.upper);
        let lower_all = crate::team::SharedMut::new(&mut scratch.lower_max);
        crate::team::for_each(vocab.div_ceil(BLOCK), |block| {
            let start = block * BLOCK;
            // SAFETY: each task owns one disjoint block of rows.
            let upper = unsafe { upper_all.slice(start, BLOCK.min(vocab - start)) };
            let rows = start..start + upper.len();
            let codes = &self.codes[rows.start * dim..rows.end * dim];
            let scales = &self.scales[rows.start * groups..rows.end * groups];
            let lower_max = screen_block_dispatch(isa, x, codes, scales, norms, kappa, upper);
            // SAFETY: one maximum slot per block.
            unsafe { lower_all.slice(block, 1)[0] = lower_max };
        });
        self.finish(x, fp32, dot, scratch)
    }

    /// Input checks and per-group L1 norms (rounded up) into `scratch`;
    /// `false` when the proof's assumptions do not hold for `x`.
    fn prepare(&self, x: &[f32], scratch: &mut HeadScratch) -> bool {
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        // Every FP32 logit is provably finite below this; beyond it, let the full
        // head decide (and report) exactly as the reference does.
        let l1: f64 = x.iter().map(|v| f64::from(v.abs())).sum();
        if l1 * f64::from(self.weight_abs_max) * 1.01 >= f64::from(f32::MAX) / 2.0 {
            return false;
        }
        scratch.reserve(self);
        for (norm, group) in scratch.norms.iter_mut().zip(x.chunks_exact(GROUP)) {
            let exact: f64 = group.iter().map(|v| f64::from(v.abs())).sum();
            let rounded = exact as f32;
            // Round up: the bound must never shrink.
            *norm = if f64::from(rounded) < exact {
                rounded.next_up()
            } else {
                rounded
            };
        }
        true
    }

    /// The exact token from the screened bounds in `scratch`.
    fn finish(&self, x: &[f32], fp32: &[f32], dot: Dot, scratch: &mut HeadScratch) -> Screened {
        let fallback = Screened::Fallback { candidates: 0 };
        let dim = self.dim;
        let tau = scratch.lower_max.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !tau.is_finite() {
            return fallback;
        }
        scratch.candidates.clear();
        for (row, &hi) in scratch.upper.iter().enumerate() {
            if hi >= tau {
                if scratch.candidates.len() == CANDIDATE_LIMIT {
                    return Screened::Fallback {
                        candidates: CANDIDATE_LIMIT + 1,
                    };
                }
                scratch.candidates.push(row as u32);
            }
        }
        // Every possible maximizer survives the bound, including tied rows.
        if let &[token] = scratch.candidates.as_slice() {
            return Screened::Token { token, candidates: 1 };
        }
        let mut best: Option<(u32, f32)> = None;
        for &row in &scratch.candidates {
            let start = row as usize * dim;
            let logit = dot(x, &fp32[start..start + dim]);
            if !logit.is_finite() {
                return fallback;
            }
            // Ascending candidates plus strict `>` keep the first-index tie break.
            if best.is_none_or(|(_, value)| logit > value) {
                best = Some((row, logit));
            }
        }
        match best {
            Some((token, _)) => Screened::Token {
                token,
                candidates: scratch.candidates.len(),
            },
            None => fallback,
        }
    }

    /// [`ScreenedHead::select`] for `rows` inputs (`xs` is `rows x dim`),
    /// reading each screen row once for all of them; `out[r]` is exactly what
    /// `select` returns for input `r` (the token is the exact FP32 argmax,
    /// whatever the screen's evaluation order). Like `select`, every row is a
    /// `Fallback` when `simd` has no vector backend.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_rows(
        &self,
        xs: &[f32],
        rows: usize,
        fp32: &[f32],
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        let isa = ScreenIsa::for_simd(simd);
        if !isa.beats_full_head() {
            assert!(rows <= MAX_ROWS && rows <= out.len());
            assert_eq!(xs.len(), rows * self.dim, "screened head input shape");
            assert_eq!(fp32.len(), self.vocab * self.dim, "screened head FP32 shape");
            out[..rows].fill(Screened::Fallback { candidates: 0 });
            return;
        }
        self.select_rows_isa(xs, rows, fp32, isa, dot, scratch, out);
    }

    /// [`ScreenedHead::select_rows`] on a given backend, whatever its speed.
    #[allow(clippy::too_many_arguments)]
    fn select_rows_isa(
        &self,
        xs: &[f32],
        rows: usize,
        fp32: &[f32],
        isa: ScreenIsa,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        let dim = self.dim;
        assert!(rows <= MAX_ROWS && rows <= scratch.len() && rows <= out.len());
        assert_eq!(xs.len(), rows * dim, "screened head input shape");
        assert_eq!(fp32.len(), self.vocab * dim, "screened head FP32 shape");
        let mut live = [0_usize; MAX_ROWS];
        let mut n = 0;
        for r in 0..rows {
            out[r] = Screened::Fallback { candidates: 0 };
            if self.prepare(&xs[r * dim..(r + 1) * dim], &mut scratch[r]) {
                live[n] = r;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        let (groups, kappa, vocab) = (self.groups, self.kappa, self.vocab);
        let uppers: [crate::team::SharedMut<f32>; MAX_ROWS] = std::array::from_fn(|i| {
            if i < n {
                crate::team::SharedMut::new(&mut scratch[live[i]].upper)
            } else {
                crate::team::SharedMut::dangling()
            }
        });
        let lowers: [crate::team::SharedMut<f32>; MAX_ROWS] = std::array::from_fn(|i| {
            if i < n {
                crate::team::SharedMut::new(&mut scratch[live[i]].lower_max)
            } else {
                crate::team::SharedMut::dangling()
            }
        });
        {
            let inputs: [&[f32]; MAX_ROWS] =
                std::array::from_fn(|i| &xs[live[i.min(n - 1)] * dim..(live[i.min(n - 1)] + 1) * dim]);
            let norms: [&[f32]; MAX_ROWS] = std::array::from_fn(|i| scratch[live[i.min(n - 1)]].norms.as_slice());
            crate::team::for_each(vocab.div_ceil(BLOCK), |block| {
                let start = block * BLOCK;
                let len = BLOCK.min(vocab - start);
                let codes = &self.codes[start * dim..(start + len) * dim];
                let scales = &self.scales[start * groups..(start + len) * groups];
                // SAFETY: each task owns one disjoint block of every live
                // input's rows; slots `>= n` stay empty and never alias.
                let mut upper: [&mut [f32]; MAX_ROWS] = std::array::from_fn(|i| {
                    if i < n {
                        unsafe { uppers[i].slice(start, len) }
                    } else {
                        &mut []
                    }
                });
                let lower =
                    screen_block_rows_dispatch(isa, &inputs[..n], &norms[..n], codes, scales, kappa, &mut upper[..n]);
                for (i, value) in lower[..n].iter().enumerate() {
                    // SAFETY: one maximum slot per (input, block).
                    unsafe { lowers[i].slice(block, 1)[0] = *value };
                }
            });
        }
        for &r in &live[..n] {
            out[r] = self.finish(&xs[r * dim..(r + 1) * dim], fp32, dot, &mut scratch[r]);
        }
    }
}

/// Quantize one row and verify the quantization-error premise of the bound.
/// Returns the row's maximum absolute weight.
fn quantize_row(row: &[f32], codes: &mut [i8], scales: &mut [f32]) -> Result<f32> {
    let mut row_max = 0.0_f32;
    for ((values, codes), scale_out) in row
        .chunks_exact(GROUP)
        .zip(codes.chunks_exact_mut(GROUP))
        .zip(scales.iter_mut())
    {
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "screened head weights must be finite"
        );
        let maximum = values.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        row_max = row_max.max(maximum);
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
    }
    Ok(row_max)
}

/// Approximate logit `q` and `S = sum_g s_g n_g` for one INT8 row. The bound
/// holds for any summation order, so the reduction tree is not significant.
///
/// # Safety
/// The caller must enable `S`'s target features, and `x.len() == codes.len() == scales.len() * GROUP`.
#[inline(always)]
unsafe fn screen_row<S: crate::simd::Simd>(x: &[f32], codes: &[i8], scales: &[f32], norms: &[f32]) -> (f32, f32) {
    debug_assert_eq!(x.len(), codes.len());
    debug_assert_eq!(scales.len() * GROUP, codes.len());
    // SAFETY: `S` is enabled by the caller.
    let mut row = unsafe { S::zero() };
    let mut total = 0.0_f32;
    for (group, (&scale, &norm)) in scales.iter().zip(norms).enumerate() {
        let base = group * GROUP;
        // SAFETY: base + 64 <= len for both slices; unaligned loads are used.
        unsafe {
            let mut a0 = S::zero();
            let mut a1 = S::zero();
            for j in (0..GROUP).step_by(16) {
                let low = S::load_i8(codes.as_ptr().add(base + j));
                let high = S::load_i8(codes.as_ptr().add(base + j + 8));
                a0 = S::fma(S::load(x.as_ptr().add(base + j)), low, a0);
                a1 = S::fma(S::load(x.as_ptr().add(base + j + 8)), high, a1);
            }
            row = S::fma(S::add(a0, a1), S::splat(scale), row);
        }
        total = scale.mul_add(norm, total);
    }
    // SAFETY: `S` is enabled by the caller.
    (unsafe { S::sum(row) }, total)
}

/// Screen one block of rows: write `q + B` per row, return the block's
/// largest `q - B`.
///
/// # Safety
/// The caller must enable `S`'s target features, and `codes`/`scales` must cover
/// `upper.len()` rows of width `x.len()`.
#[inline(always)]
unsafe fn screen_block<S: crate::simd::Simd>(
    x: &[f32],
    codes: &[i8],
    scales: &[f32],
    norms: &[f32],
    kappa: f32,
    upper: &mut [f32],
) -> f32 {
    let dim = x.len();
    let groups = dim / GROUP;
    let mut lower_max = f32::NEG_INFINITY;
    for (i, hi) in upper.iter_mut().enumerate() {
        // SAFETY: `S` is enabled by the caller, and row `i` is in bounds of `codes` and `scales`.
        let (q, s) = unsafe {
            screen_row::<S>(
                x,
                &codes[i * dim..(i + 1) * dim],
                &scales[i * groups..(i + 1) * groups],
                norms,
            )
        };
        let bound = kappa.mul_add(s, ETA);
        *hi = q + bound;
        lower_max = lower_max.max(q - bound);
    }
    lower_max
}

/// Approximate logit `q` and `S = sum_g s_g n_g` for `R` inputs against one
/// INT8 row: decodes each 8-code chunk once and feeds all `R` rows in lockstep.
/// Per row, the FMA sequence and reduction tree match [`screen_row`] bitwise.
///
/// # Safety
/// The caller must enable `S`'s target features, and every slice in `xs[..R]` must
/// match `codes.len() == scales.len() * GROUP`.
#[inline(always)]
unsafe fn screen_row_multi<S: crate::simd::Simd, const R: usize>(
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

/// [`screen_block`] for `R` inputs: each screen row's INT8 codes are decoded
/// once for all `R` inputs.
///
/// # Safety
/// The caller must enable `S`'s target features, and `inputs`, `norms`, and
/// `upper` must each hold `R` slices matching `codes` and `scales`.
#[inline(always)]
unsafe fn screen_block_n<S: crate::simd::Simd, const R: usize>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    for i in 0..upper[0].len() {
        let row_codes = &codes[i * dim..(i + 1) * dim];
        let row_scales = &scales[i * groups..(i + 1) * groups];
        // SAFETY: `S` is enabled by the caller and row `i` is in bounds.
        let (qs, ss) = unsafe { screen_row_multi::<S, R>(inputs, row_codes, row_scales, norms) };
        for r in 0..R {
            let bound = kappa.mul_add(ss[r], ETA);
            upper[r][i] = qs[r] + bound;
            lower_max[r] = lower_max[r].max(qs[r] - bound);
        }
    }
    lower_max
}

/// [`screen_block`] for several inputs: each screen row is decoded once per
/// chunk of up to `MAX_CHUNK` inputs (4 on 16-register AVX2, 8 on 32-register
/// AVX-512VL/NEON).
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
    let n = inputs.len();
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
    let mut r = 0;
    while r < n {
        let rem = (n - r).min(MAX_CHUNK);
        // SAFETY: `S` is enabled by the caller and `r + rem <= n`.
        let chunk_lower = unsafe {
            match rem {
                1 => screen_block_n::<S, 1>(
                    &inputs[r..r + 1],
                    &norms[r..r + 1],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 1],
                ),
                2 => screen_block_n::<S, 2>(
                    &inputs[r..r + 2],
                    &norms[r..r + 2],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 2],
                ),
                3 => screen_block_n::<S, 3>(
                    &inputs[r..r + 3],
                    &norms[r..r + 3],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 3],
                ),
                4 => screen_block_n::<S, 4>(
                    &inputs[r..r + 4],
                    &norms[r..r + 4],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 4],
                ),
                5 => screen_block_n::<S, 5>(
                    &inputs[r..r + 5],
                    &norms[r..r + 5],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 5],
                ),
                6 => screen_block_n::<S, 6>(
                    &inputs[r..r + 6],
                    &norms[r..r + 6],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 6],
                ),
                7 => screen_block_n::<S, 7>(
                    &inputs[r..r + 7],
                    &norms[r..r + 7],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 7],
                ),
                _ => screen_block_n::<S, 8>(
                    &inputs[r..r + 8],
                    &norms[r..r + 8],
                    codes,
                    scales,
                    kappa,
                    &mut upper[r..r + 8],
                ),
            }
        };
        lower_max[r..r + rem].copy_from_slice(&chunk_lower[..rem]);
        r += rem;
    }
    lower_max
}

/// 16-lane AVX-512F one-pass screen for `R` in `1..=8`: decodes each 16-code
/// chunk once and feeds all `R` rows in lockstep using `R <= 8` ZMM
/// accumulators (zero spills). Per row, the FMA sequence is identical for all
/// `R`, so `select_rows` matches single-row `select` bit for bit.
///
/// # Safety
/// The CPU must support `avx2`, `fma`, and `avx512f`, and `inputs`, `norms`,
/// and `upper` must each hold `R` slices (`1..=MAX_ROWS`) matching `codes` and `scales`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn screen_block_avx512_n<const R: usize>(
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
    // SAFETY: `avx2`, `fma`, and `avx512f` are enabled and `inputs.len()` matches `R`.
    unsafe {
        match inputs.len() {
            1 => screen_block_avx512_n::<1>(inputs, norms, codes, scales, kappa, upper),
            2 => screen_block_avx512_n::<2>(inputs, norms, codes, scales, kappa, upper),
            3 => screen_block_avx512_n::<3>(inputs, norms, codes, scales, kappa, upper),
            4 => screen_block_avx512_n::<4>(inputs, norms, codes, scales, kappa, upper),
            5 => screen_block_avx512_n::<5>(inputs, norms, codes, scales, kappa, upper),
            6 => screen_block_avx512_n::<6>(inputs, norms, codes, scales, kappa, upper),
            7 => screen_block_avx512_n::<7>(inputs, norms, codes, scales, kappa, upper),
            _ => screen_block_avx512_n::<8>(inputs, norms, codes, scales, kappa, upper),
        }
    }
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

fn screen_block_rows_dispatch(
    isa: ScreenIsa,
    inputs: &[&[f32]],
    norms: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    kappa: f32,
    upper: &mut [&mut [f32]],
) -> [f32; MAX_ROWS] {
    // SAFETY: `ScreenIsa::for_simd` already verified CPU feature availability
    // for `isa`, and `select_rows` validated all slice shapes for `1..=MAX_ROWS`.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            ScreenIsa::Avx512 => screen_block_rows_avx512(inputs, norms, codes, scales, kappa, upper),
            #[cfg(target_arch = "x86_64")]
            ScreenIsa::Avx2 => screen_block_rows_avx2(inputs, norms, codes, scales, kappa, upper),
            #[cfg(target_arch = "aarch64")]
            ScreenIsa::Neon => screen_block_rows::<crate::simd::Neon, 4>(inputs, norms, codes, scales, kappa, upper),
            ScreenIsa::Portable => {
                screen_block_rows::<crate::simd::Portable, 4>(inputs, norms, codes, scales, kappa, upper)
            }
        }
    }
}

/// AVX2/FMA single-row wrapper for [`screen_block`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn screen_block_avx2(
    x: &[f32],
    codes: &[i8],
    scales: &[f32],
    norms: &[f32],
    kappa: f32,
    upper: &mut [f32],
) -> f32 {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { screen_block::<crate::simd::Avx2>(x, codes, scales, norms, kappa, upper) }
}

fn screen_block_dispatch(
    isa: ScreenIsa,
    x: &[f32],
    codes: &[i8],
    scales: &[f32],
    norms: &[f32],
    kappa: f32,
    upper: &mut [f32],
) -> f32 {
    // SAFETY: `ScreenIsa::for_simd` already verified CPU feature availability
    // for `isa`, and `select` validated `x`, `norms`, `codes`, `scales`, and `upper`.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            ScreenIsa::Avx512 => {
                let mut up = [upper];
                screen_block_avx512_n::<1>(&[x], &[norms], codes, scales, kappa, &mut up)[0]
            }
            #[cfg(target_arch = "x86_64")]
            ScreenIsa::Avx2 => screen_block_avx2(x, codes, scales, norms, kappa, upper),
            #[cfg(target_arch = "aarch64")]
            ScreenIsa::Neon => screen_block::<crate::simd::Neon>(x, codes, scales, norms, kappa, upper),
            ScreenIsa::Portable => screen_block::<crate::simd::Portable>(x, codes, scales, norms, kappa, upper),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Simd, dot_kernel};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn full_argmax(x: &[f32], head: &[f32], dim: usize, dot: Dot) -> u32 {
        let mut best = 0;
        let mut best_value = dot(x, &head[..dim]);
        for row in 1..head.len() / dim {
            let value = dot(x, &head[row * dim..(row + 1) * dim]);
            if value > best_value {
                best = row;
                best_value = value;
            }
        }
        best as u32
    }

    fn backends() -> Vec<Simd> {
        let mut result = vec![Simd::Scalar];
        #[cfg(target_arch = "aarch64")]
        result.push(Simd::Neon);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                result.push(Simd::Avx2);
                if std::is_x86_feature_detected!("avx512f") {
                    result.push(Simd::Auto);
                }
            }
        }
        result
    }

    #[test]
    fn unique_certified_candidate_needs_no_reference_dot() {
        let head = ScreenedHead::build(&[0.0; 128], 2, 64).unwrap();
        let mut scratch = HeadScratch::default();
        scratch.reserve(&head);
        scratch.upper.copy_from_slice(&[0.5, 2.0]);
        scratch.lower_max[0] = 1.0;
        let outcome = head.finish(
            &[0.0; 64],
            &[0.0; 128],
            |_, _| panic!("unnecessary reference dot"),
            &mut scratch,
        );
        assert_eq!(
            outcome,
            Screened::Token {
                token: 1,
                candidates: 1
            }
        );
    }

    #[test]
    fn screened_argmax_equals_full_argmax_including_ties() {
        let (vocab, dim) = (3000, 768);
        let mut rng = Lcg(11);
        let mut head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
        // Planted exact duplicates: identical rows produce identical logits, so
        // the first index must win whichever copy the screen ranks higher.
        for (dst, src) in [(2000, 17), (2500, 17), (40, 1999)] {
            let row: Vec<f32> = head[src * dim..(src + 1) * dim].to_vec();
            head[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
        }
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        let mut scratch = HeadScratch::default();
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            for trial in 0..60 {
                let mut x: Vec<f32> = (0..dim).map(|_| rng.next() * 3.0).collect();
                if trial % 3 == 0 {
                    // Aim at a duplicated row so ties decide the result.
                    let target = if trial % 2 == 0 { 17 } else { 1999 };
                    for (xi, w) in x.iter_mut().zip(&head[target * dim..(target + 1) * dim]) {
                        *xi = w * 40.0;
                    }
                }
                let expected = full_argmax(&x, &head, dim, dot);
                match screened.select_isa(&x, &head, ScreenIsa::for_simd(simd), dot, &mut scratch) {
                    Screened::Token { token, candidates } => {
                        assert_eq!(token, expected, "{simd:?} trial {trial}");
                        assert!(candidates >= 1);
                    }
                    Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} trial {trial}"),
                }
            }
        }
    }

    #[test]
    fn select_rows_equals_select_per_row() {
        let (vocab, dim) = (2100, 768);
        let mut rng = Lcg(29);
        let mut head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
        for (dst, src) in [(1500, 3), (900, 1200)] {
            let row: Vec<f32> = head[src * dim..(src + 1) * dim].to_vec();
            head[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
        }
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            for rows in 1..=MAX_ROWS {
                let mut xs: Vec<f32> = (0..rows * dim).map(|_| rng.next() * 3.0).collect();
                // Aim one input at a duplicated row (a tie), make one nonfinite.
                for (xi, w) in xs[..dim].iter_mut().zip(&head[3 * dim..4 * dim]) {
                    *xi = w * 40.0;
                }
                if rows > 2 {
                    xs[2 * dim + 5] = f32::NAN;
                }
                let mut scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
                let mut joint = [Screened::Fallback { candidates: 0 }; MAX_ROWS];
                let isa = ScreenIsa::for_simd(simd);
                screened.select_rows_isa(&xs, rows, &head, isa, dot, &mut scratch, &mut joint);
                let mut single_scratch = HeadScratch::default();
                for r in 0..rows {
                    let single = screened.select_isa(&xs[r * dim..(r + 1) * dim], &head, isa, dot, &mut single_scratch);
                    assert_eq!(joint[r], single, "{simd:?} rows {rows} row {r}");
                }
            }
        }
    }

    #[test]
    fn bound_covers_adversarial_rounding_direction() {
        // x_i = sign(w_i - w_hat_i) makes every quantization error add up.
        let (vocab, dim) = (64, 768);
        let mut rng = Lcg(5);
        let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next()).collect();
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        for row in 0..vocab {
            let codes = &screened.codes[row * dim..(row + 1) * dim];
            let scales = &screened.scales[row * screened.groups..(row + 1) * screened.groups];
            let x: Vec<f32> = (0..dim)
                .map(|i| {
                    let w_hat = f32::from(codes[i]) * scales[i / GROUP];
                    if head[row * dim + i] >= w_hat { 1.0 } else { -1.0 }
                })
                .collect();
            let exact: f64 = x
                .iter()
                .zip(&head[row * dim..(row + 1) * dim])
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let norms: Vec<f32> = x.chunks(GROUP).map(|g| g.iter().map(|v| v.abs()).sum()).collect();
            {
                // SAFETY: `Portable` needs no target features and slice lengths match `ScreenedHead::build`.
                let (q, s) = unsafe { screen_row::<crate::simd::Portable>(&x, codes, scales, &norms) };
                let bound = f64::from(screened.kappa) * f64::from(s);
                assert!((exact - f64::from(q)).abs() <= bound, "row {row}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("avx512f")
            {
                let mut upper = [0.0_f32; 1];
                let mut up = [&mut upper[..]];
                // SAFETY: `avx2`, `fma`, and `avx512f` were detected above, and the single-row
                // slices have exact lengths `dim`, `groups`, `dim`, `groups`, and `1`.
                let lower =
                    unsafe { screen_block_avx512_n::<1>(&[&x], &[&norms], codes, scales, screened.kappa, &mut up)[0] };
                assert!(
                    f64::from(lower) <= exact && exact <= f64::from(upper[0]),
                    "avx512 row {row}: lower={lower} exact={exact} upper={}",
                    upper[0]
                );
            }
        }
    }

    /// The public entry points screen only on a vector backend. On the
    /// scalar backend (and on a host with none) every row is a `Fallback`,
    /// so the caller evaluates the full FP32 head, which is the faster exact
    /// path there; the tests above reach the portable kernel through
    /// `select_isa` and `select_rows_isa`.
    #[test]
    fn scalar_backend_falls_back_to_the_full_head() {
        let (vocab, dim) = (2048, 128);
        let mut rng = Lcg(41);
        let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        let xs: Vec<f32> = (0..3 * dim).map(|_| rng.next() * 3.0).collect();
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let vector = ScreenIsa::for_simd(simd).beats_full_head();
            assert_eq!(vector, simd != Simd::Scalar, "{simd:?}");
            let mut scratch: Vec<HeadScratch> = (0..3).map(|_| HeadScratch::default()).collect();
            let single = screened.select(&xs[..dim], &head, simd, dot, &mut scratch[0]);
            let mut joint = [Screened::Token {
                token: 0,
                candidates: 0,
            }; 3];
            screened.select_rows(&xs, 3, &head, simd, dot, &mut scratch, &mut joint);
            for (row, outcome) in std::iter::once(single).chain(joint).enumerate() {
                match outcome {
                    Screened::Token { token, .. } => {
                        assert!(vector, "{simd:?} screened row {row}");
                        let x = &xs[row.saturating_sub(1) * dim..][..dim];
                        assert_eq!(token, full_argmax(x, &head, dim, dot), "{simd:?} row {row}");
                    }
                    Screened::Fallback { candidates } => {
                        assert!(!vector, "{simd:?} fell back on row {row}");
                        assert_eq!(candidates, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn nonfinite_or_degenerate_inputs_fall_back() {
        let (vocab, dim) = (2048, 64);
        let mut rng = Lcg(3);
        let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next()).collect();
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        let mut scratch = HeadScratch::default();
        let dot = dot_kernel(Simd::Scalar);
        let mut x = vec![0.5_f32; dim];
        x[7] = f32::NAN;
        assert!(matches!(
            screened.select_isa(&x, &head, ScreenIsa::Portable, dot, &mut scratch),
            Screened::Fallback { .. }
        ));
        // All-zero input ties every row; the candidate limit forces fallback.
        let zero = vec![0.0_f32; dim];
        assert!(matches!(
            screened.select_isa(&zero, &head, ScreenIsa::Portable, dot, &mut scratch),
            Screened::Fallback { .. }
        ));
        let huge = vec![f32::MAX / 4.0; dim];
        assert!(matches!(
            screened.select_isa(&huge, &head, ScreenIsa::Portable, dot, &mut scratch),
            Screened::Fallback { .. }
        ));
    }

    #[test]
    fn subnormal_row_scale_rounds_up_preserving_argmax() {
        let dim = 128;
        let mut head = vec![0.0_f32; 2 * dim];
        head[64] = 1.0;
        head[dim] = f32::from_bits(190);
        let screened = ScreenedHead::build(&head, 2, dim).unwrap();
        let mut x = vec![0.0_f32; dim];
        x[0] = 1.0e20;
        x[64] = 2.2e-23;
        let mut scratch = HeadScratch::default();
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let expected = full_argmax(&x, &head, dim, dot);
            assert_eq!(expected, 1);
            match screened.select_isa(&x, &head, ScreenIsa::for_simd(simd), dot, &mut scratch) {
                Screened::Token { token, .. } => assert_eq!(token, 1, "{simd:?}"),
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?}"),
            }
        }
    }

    #[test]
    fn rejects_nonfinite_weights() {
        let mut head = vec![0.25_f32; 4 * 64];
        head[70] = f32::INFINITY;
        assert!(ScreenedHead::build(&head, 4, 64).is_err());
    }
}
