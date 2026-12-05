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
/// Vocabulary rows quantized per parallel task during [`ScreenedHead::build`] and [`ScreenedHead::build_bf16`].
const ROW_BLOCK: usize = 256;
/// Absolute slack covering subnormal rounding in the screen.
const ETA: f32 = 7.888_609e-31; // 2^-100
/// Inputs per [`ScreenedHead::select_rows`] call.
pub(crate) const MAX_ROWS: usize = 12;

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

/// Authoritative vocabulary head weights evaluated on surviving screen candidates.
#[derive(Clone, Copy)]
pub(crate) enum HeadWeights<'a> {
    /// Row-major FP32 weights (`[vocab][dim]`).
    F32(&'a [f32]),
    /// Row-major BF16 weights stored as raw 16-bit words (`[vocab][dim]`).
    Bf16(&'a [u16]),
}

impl HeadWeights<'_> {
    /// Number of scalar weight elements (`vocab * dim`).
    fn len(&self) -> usize {
        match self {
            Self::F32(w) => w.len(),
            Self::Bf16(w) => w.len(),
        }
    }
}

/// Per-session scratch, allocated before decode so warm steps never allocate.
#[derive(Default)]
pub(crate) struct HeadScratch {
    upper: Vec<f32>,
    lower_max: Vec<f32>,
    candidates: Vec<u32>,
    norms: Vec<f32>,
    row_buf: Vec<f32>,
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Screened {
    /// Exact argmax over the full FP32 logits, the number of certified candidates,
    /// and optional top-1 minus top-2 logit margin when probed.
    Token {
        /// Winning vocabulary token ID.
        token: u32,
        /// Number of surviving screen candidates.
        candidates: usize,
        /// Exact `L_top1 - L_top2` margin, `None` when margin probing was not requested.
        margin: Option<f32>,
    },
    /// Outside the proof's assumptions; evaluate the full FP32 head instead.
    Fallback {
        /// Number of candidates seen before falling back.
        candidates: usize,
    },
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
        Self::build_with(weights, vocab, dim, quantize_row)
    }

    /// Quantize and verify BF16 `weights` (`[vocab][dim]`, row-major raw `u16` bits).
    pub(crate) fn build_bf16(weights: &[u16], vocab: usize, dim: usize) -> Result<Self> {
        Self::build_with(weights, vocab, dim, quantize_row_bf16)
    }

    /// Quantize `[vocab][dim]` weights deterministically across parallel row
    /// blocks of [`ROW_BLOCK`] rows and assemble a verified [`ScreenedHead`].
    fn build_with<T: Sync>(
        weights: &[T],
        vocab: usize,
        dim: usize,
        quantize: impl Fn(&[T], &mut [i8], &mut [f32]) -> Result<f32> + Sync,
    ) -> Result<Self> {
        ensure!(
            vocab > 0 && dim > 0 && dim.is_multiple_of(GROUP),
            "screened head needs a nonempty head with 64-channel groups"
        );
        ensure!(
            vocab.checked_mul(dim) == Some(weights.len()) && vocab <= u32::MAX as usize,
            "screened head shape"
        );
        let groups = dim / GROUP;
        let block_rows = ROW_BLOCK.min(vocab);
        let mut codes = vec![0_i8; weights.len()];
        let mut scales = vec![0.0_f32; vocab * groups];
        let weight_abs_max = codes
            .par_chunks_mut(block_rows * dim)
            .zip(scales.par_chunks_mut(block_rows * groups))
            .zip(weights.par_chunks(block_rows * dim))
            .map(|((codes_block, scales_block), weights_block)| {
                let mut block_max = 0.0_f32;
                for ((row_codes, row_scales), row) in codes_block
                    .chunks_exact_mut(dim)
                    .zip(scales_block.chunks_exact_mut(groups))
                    .zip(weights_block.chunks_exact(dim))
                {
                    block_max = block_max.max(quantize(row, row_codes, row_scales)?);
                }
                Ok::<_, anyhow::Error>(block_max)
            })
            .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?;
        Self::finish_build(vocab, dim, groups, codes, scales, weight_abs_max)
    }

    /// Verify finite bounds and assemble the [`ScreenedHead`] from quantized codes and scales.
    fn finish_build(
        vocab: usize,
        dim: usize,
        groups: usize,
        codes: Vec<i8>,
        scales: Vec<f32>,
        weight_abs_max: f32,
    ) -> Result<Self> {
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

    /// Select the argmax for one normalized hidden row `x`.
    ///
    /// `weights` is the authoritative `[vocab][dim]` head and `dot` the exact
    /// reference kernel used for full-head logits (`kernels::dot_kernel`).
    /// Without a vector backend for `simd` (no AVX2/FMA or NEON, or
    /// `Simd::Scalar`) this returns `Fallback` without screening: the full
    /// FP32 head is the faster exact path there ([`ScreenIsa::beats_full_head`]).
    pub(crate) fn select(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut HeadScratch,
    ) -> Screened {
        self.select_inner(x, weights, simd, dot, scratch, false)
    }

    /// [`ScreenedHead::select`] with exact Cauchy-Schwarz `L_top1 - L_top2` margin probing.
    pub(crate) fn select_probed(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut HeadScratch,
    ) -> Screened {
        self.select_inner(x, weights, simd, dot, scratch, true)
    }

    /// Inner single-row screen shared by [`ScreenedHead::select`] and [`ScreenedHead::select_probed`].
    fn select_inner(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: bool,
    ) -> Screened {
        let isa = ScreenIsa::for_simd(simd);
        if !isa.beats_full_head() {
            assert_eq!(x.len(), self.dim, "screened head input width");
            assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
            return Screened::Fallback { candidates: 0 };
        }
        self.select_isa(x, weights, isa, dot, scratch, probe_margin)
    }

    /// [`ScreenedHead::select`] on a given backend, whatever its speed: the
    /// screen itself, which the tests also run on the portable backend.
    fn select_isa(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        isa: ScreenIsa,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: bool,
    ) -> Screened {
        assert_eq!(x.len(), self.dim, "screened head input width");
        assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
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
        self.finish(x, weights, dot, scratch, probe_margin)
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

    /// Evaluate the authoritative dot product of one vocabulary `row`.
    fn verify_dot(x: &[f32], weights: HeadWeights<'_>, row: u32, dim: usize, dot: Dot, row_buf: &mut Vec<f32>) -> f32 {
        let start = row as usize * dim;
        match weights {
            HeadWeights::F32(w) => dot(x, &w[start..start + dim]),
            HeadWeights::Bf16(w16) => {
                if row_buf.len() != dim {
                    row_buf.resize(dim, 0.0);
                }
                for (dst, &u) in row_buf[..dim].iter_mut().zip(&w16[start..start + dim]) {
                    *dst = f32::from_bits((u as u32) << 16);
                }
                dot(x, &row_buf[..dim])
            }
        }
    }

    /// The exact token from the screened bounds in `scratch`, optionally computing
    /// the exact Cauchy-Schwarz `L_top1 - L_top2` margin.
    fn finish(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: bool,
    ) -> Screened {
        /// Maximum non-candidate rows evaluated to certify exact `L_top2`.
        const MARGIN_PROBE_LIMIT: usize = 64;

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
        let (best_token, best_val, mut second_cand_val) = if let &[token] = scratch.candidates.as_slice() {
            if !probe_margin {
                return Screened::Token {
                    token,
                    candidates: 1,
                    margin: None,
                };
            }
            let val = Self::verify_dot(x, weights, token, dim, dot, &mut scratch.row_buf);
            if !val.is_finite() {
                return fallback;
            }
            (token, val, f32::NEG_INFINITY)
        } else {
            let mut best: Option<(u32, f32)> = None;
            let mut second = f32::NEG_INFINITY;
            for &row in &scratch.candidates {
                let logit = Self::verify_dot(x, weights, row, dim, dot, &mut scratch.row_buf);
                if !logit.is_finite() {
                    return fallback;
                }
                // Ascending candidates plus strict `>` keep the first-index tie break.
                match best {
                    None => best = Some((row, logit)),
                    Some((_, best_val)) if logit > best_val => {
                        second = best_val;
                        best = Some((row, logit));
                    }
                    Some(_) => {
                        second = second.max(logit);
                    }
                }
            }
            let Some((token, val)) = best else {
                return fallback;
            };
            if !probe_margin {
                return Screened::Token {
                    token,
                    candidates: scratch.candidates.len(),
                    margin: None,
                };
            }
            (token, val, second)
        };

        if self.vocab <= 1 {
            return Screened::Token {
                token: best_token,
                candidates: scratch.candidates.len(),
                margin: Some(0.0),
            };
        }

        // Exact Cauchy-Schwarz margin probe: find u* = argmax_{v != best_token} upper[v],
        // establish tau2 = max(second_cand_val, L_{u*}), and verify only rows with upper[v] > tau2.
        let mut u_star: Option<(u32, f32)> = None;
        for (v, &hi) in scratch.upper.iter().enumerate() {
            let v_u32 = v as u32;
            if v_u32 == best_token {
                continue;
            }
            if u_star.is_none_or(|(_, u_hi)| hi > u_hi) {
                u_star = Some((v_u32, hi));
            }
        }
        let u_row = u_star.expect("vocab > 1 has at least one non-best row").0;
        let u_val = if scratch.candidates.binary_search(&u_row).is_ok() {
            second_cand_val
        } else {
            let val = Self::verify_dot(x, weights, u_row, dim, dot, &mut scratch.row_buf);
            if !val.is_finite() {
                return fallback;
            }
            val
        };
        second_cand_val = second_cand_val.max(u_val);

        let mut extra = [0_u32; MARGIN_PROBE_LIMIT];
        let mut extra_len = 0_usize;
        let mut overflow = false;
        let mut l2 = second_cand_val;
        for (v, &hi) in scratch.upper.iter().enumerate() {
            if hi <= l2 {
                continue;
            }
            let v_u32 = v as u32;
            if v_u32 == best_token || v_u32 == u_row || scratch.candidates.binary_search(&v_u32).is_ok() {
                continue;
            }
            if extra_len < MARGIN_PROBE_LIMIT {
                extra[extra_len] = v_u32;
                extra_len += 1;
            } else {
                if !overflow {
                    overflow = true;
                    for &row in &extra[..extra_len] {
                        if scratch.upper[row as usize] <= l2 {
                            continue;
                        }
                        let val = Self::verify_dot(x, weights, row, dim, dot, &mut scratch.row_buf);
                        if !val.is_finite() {
                            return fallback;
                        }
                        l2 = l2.max(val);
                    }
                }
                if hi > l2 {
                    let val = Self::verify_dot(x, weights, v_u32, dim, dot, &mut scratch.row_buf);
                    if !val.is_finite() {
                        return fallback;
                    }
                    l2 = l2.max(val);
                }
            }
        }
        if !overflow {
            for &row in &extra[..extra_len] {
                if scratch.upper[row as usize] <= l2 {
                    continue;
                }
                let val = Self::verify_dot(x, weights, row, dim, dot, &mut scratch.row_buf);
                if !val.is_finite() {
                    return fallback;
                }
                l2 = l2.max(val);
            }
        }
        Screened::Token {
            token: best_token,
            candidates: scratch.candidates.len(),
            margin: Some((best_val - l2).max(0.0)),
        }
    }

    /// [`ScreenedHead::select`] for `rows` inputs (`xs` is `rows x dim`),
    /// reading each screen row once for all of them; `out[r]` is exactly what
    /// `select` returns for input `r` (the token is the exact argmax,
    /// whatever the screen's evaluation order). Like `select`, every row is a
    /// `Fallback` when `simd` has no vector backend.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_rows(
        &self,
        xs: &[f32],
        rows: usize,
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        self.select_rows_inner(xs, rows, 0, weights, simd, dot, scratch, out);
    }

    /// [`ScreenedHead::select_rows`] with per-row `probe_mask` (bit `r` probes
    /// exact `L_top1 - L_top2` margin for row `r`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_rows_probed(
        &self,
        xs: &[f32],
        rows: usize,
        probe_mask: u16,
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        self.select_rows_inner(xs, rows, probe_mask, weights, simd, dot, scratch, out);
    }

    /// Inner batched multi-row screen shared by [`ScreenedHead::select_rows`]
    /// and [`ScreenedHead::select_rows_probed`].
    #[allow(clippy::too_many_arguments)]
    fn select_rows_inner(
        &self,
        xs: &[f32],
        rows: usize,
        probe_mask: u16,
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        let isa = ScreenIsa::for_simd(simd);
        if !isa.beats_full_head() {
            assert!(rows <= MAX_ROWS && rows <= out.len());
            assert_eq!(xs.len(), rows * self.dim, "screened head input shape");
            assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
            out[..rows].fill(Screened::Fallback { candidates: 0 });
            return;
        }
        self.select_rows_isa(xs, rows, probe_mask, weights, isa, dot, scratch, out);
    }

    /// [`ScreenedHead::select_rows_probed`] on a given backend, whatever its speed.
    #[allow(clippy::too_many_arguments)]
    fn select_rows_isa(
        &self,
        xs: &[f32],
        rows: usize,
        probe_mask: u16,
        weights: HeadWeights<'_>,
        isa: ScreenIsa,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        let dim = self.dim;
        assert!(rows <= MAX_ROWS && rows <= scratch.len() && rows <= out.len());
        assert_eq!(xs.len(), rows * dim, "screened head input shape");
        assert_eq!(weights.len(), self.vocab * dim, "screened head weights shape");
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
            let probe = (probe_mask >> r) & 1 != 0;
            out[r] = self.finish(&xs[r * dim..(r + 1) * dim], weights, dot, &mut scratch[r], probe);
        }
    }
}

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
fn quantize_row(row: &[f32], codes: &mut [i8], scales: &mut [f32]) -> Result<f32> {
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
fn quantize_row_bf16(row16: &[u16], codes: &mut [i8], scales: &mut [f32]) -> Result<f32> {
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

/// [`screen_block`] for `R` inputs on a vocab sub-range `rows`:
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

/// [`screen_block`] for several inputs: tiles vocab rows in L1-hot strips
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
    const VOCAB_TILE: usize = 4;
    let n = inputs.len();
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let vocab_len = upper[0].len();
    let mut lower_max = [f32::NEG_INFINITY; MAX_ROWS];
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
            HeadWeights::F32(&[0.0; 128]),
            |_, _| panic!("unnecessary reference dot"),
            &mut scratch,
            false,
        );
        assert_eq!(
            outcome,
            Screened::Token {
                token: 1,
                candidates: 1,
                margin: None,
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
                match screened.select_isa(
                    &x,
                    HeadWeights::F32(&head),
                    ScreenIsa::for_simd(simd),
                    dot,
                    &mut scratch,
                    false,
                ) {
                    Screened::Token {
                        token,
                        candidates,
                        margin,
                    } => {
                        assert_eq!(token, expected, "{simd:?} trial {trial}");
                        assert!(candidates >= 1);
                        assert!(margin.is_none());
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
                screened.select_rows_isa(
                    &xs,
                    rows,
                    0,
                    HeadWeights::F32(&head),
                    isa,
                    dot,
                    &mut scratch,
                    &mut joint,
                );
                let mut single_scratch = HeadScratch::default();
                for r in 0..rows {
                    let single = screened.select_isa(
                        &xs[r * dim..(r + 1) * dim],
                        HeadWeights::F32(&head),
                        isa,
                        dot,
                        &mut single_scratch,
                        false,
                    );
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
            let single = screened.select(&xs[..dim], HeadWeights::F32(&head), simd, dot, &mut scratch[0]);
            let single_probed = screened.select_probed(&xs[..dim], HeadWeights::F32(&head), simd, dot, &mut scratch[0]);
            let mut joint = [Screened::Token {
                token: 0,
                candidates: 0,
                margin: None,
            }; 3];
            screened.select_rows(&xs, 3, HeadWeights::F32(&head), simd, dot, &mut scratch, &mut joint);
            let mut joint_probed = [Screened::Token {
                token: 0,
                candidates: 0,
                margin: None,
            }; 3];
            screened.select_rows_probed(
                &xs,
                3,
                0b111,
                HeadWeights::F32(&head),
                simd,
                dot,
                &mut scratch,
                &mut joint_probed,
            );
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
            for (row, outcome) in std::iter::once(single_probed).chain(joint_probed).enumerate() {
                match outcome {
                    Screened::Token { token, margin, .. } => {
                        assert!(vector, "{simd:?} probed row {row}");
                        assert!(margin.is_some(), "{simd:?} probed row {row}");
                        let x = &xs[row.saturating_sub(1) * dim..][..dim];
                        assert_eq!(token, full_argmax(x, &head, dim, dot), "{simd:?} probed row {row}");
                    }
                    Screened::Fallback { candidates } => {
                        assert!(!vector, "{simd:?} probed fell back on row {row}");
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
            screened.select_isa(
                &x,
                HeadWeights::F32(&head),
                ScreenIsa::Portable,
                dot,
                &mut scratch,
                false
            ),
            Screened::Fallback { .. }
        ));
        // All-zero input ties every row; the candidate limit forces fallback.
        let zero = vec![0.0_f32; dim];
        assert!(matches!(
            screened.select_isa(
                &zero,
                HeadWeights::F32(&head),
                ScreenIsa::Portable,
                dot,
                &mut scratch,
                false
            ),
            Screened::Fallback { .. }
        ));
        let huge = vec![f32::MAX / 4.0; dim];
        assert!(matches!(
            screened.select_isa(
                &huge,
                HeadWeights::F32(&head),
                ScreenIsa::Portable,
                dot,
                &mut scratch,
                false
            ),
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
            match screened.select_isa(
                &x,
                HeadWeights::F32(&head),
                ScreenIsa::for_simd(simd),
                dot,
                &mut scratch,
                false,
            ) {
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
        let mut head_bf16 = vec![0x3E80_u16; 4 * 64];
        head_bf16[70] = 0x7F80;
        assert!(ScreenedHead::build_bf16(&head_bf16, 4, 64).is_err());
    }

    #[test]
    fn bf16_screened_argmax_equals_full_bf16_argmax_including_ties() {
        let (vocab, dim) = (3000, 768);
        let mut rng = Lcg(43);
        let mut head_bf16: Vec<u16> = (0..vocab * dim)
            .map(|_| half::bf16::from_f32(rng.next() * 0.05).to_bits())
            .collect();
        for (dst, src) in [(2000, 17), (2500, 17), (40, 1999)] {
            let row = head_bf16[src * dim..(src + 1) * dim].to_vec();
            head_bf16[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
        }
        let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
        let screened_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();
        let screened_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
        assert_eq!(screened_bf16.raw_parts(), screened_f32.raw_parts());

        let mut scratch = HeadScratch::default();
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let isa = ScreenIsa::for_simd(simd);
            for trial in 0..40 {
                let mut x: Vec<f32> = (0..dim).map(|_| rng.next() * 3.0).collect();
                if trial % 3 == 0 {
                    let target = if trial % 2 == 0 { 17 } else { 1999 };
                    for (xi, &w) in x.iter_mut().zip(&head_f32[target * dim..(target + 1) * dim]) {
                        *xi = w * 40.0;
                    }
                }
                let expected = full_argmax(&x, &head_f32, dim, dot);
                match screened_bf16.select_isa(&x, HeadWeights::Bf16(&head_bf16), isa, dot, &mut scratch, false) {
                    Screened::Token {
                        token,
                        candidates,
                        margin,
                    } => {
                        assert_eq!(token, expected, "{simd:?} trial {trial}");
                        assert!(candidates >= 1);
                        assert!(margin.is_none());
                    }
                    Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} trial {trial}"),
                }
            }
            let mut batch_scratch: Vec<HeadScratch> = (0..3).map(|_| HeadScratch::default()).collect();
            let xs: Vec<f32> = (0..3 * dim).map(|_| rng.next() * 2.0).collect();
            let mut joint = [Screened::Fallback { candidates: 0 }; 3];
            screened_bf16.select_rows_isa(
                &xs,
                3,
                0,
                HeadWeights::Bf16(&head_bf16),
                isa,
                dot,
                &mut batch_scratch,
                &mut joint,
            );
            for r in 0..3 {
                let expected = full_argmax(&xs[r * dim..(r + 1) * dim], &head_f32, dim, dot);
                assert_eq!(
                    joint[r],
                    screened_bf16.select_isa(
                        &xs[r * dim..(r + 1) * dim],
                        HeadWeights::Bf16(&head_bf16),
                        isa,
                        dot,
                        &mut scratch,
                        false,
                    )
                );
                if let Screened::Token { token, .. } = joint[r] {
                    assert_eq!(token, expected);
                }
            }
        }
    }

    fn full_top2_margin(x: &[f32], head: &[f32], dim: usize, dot: Dot) -> (u32, f32) {
        let mut best_idx = 0_usize;
        let mut best_val = dot(x, &head[..dim]);
        let mut second_val = f32::NEG_INFINITY;
        for row in 1..head.len() / dim {
            let value = dot(x, &head[row * dim..(row + 1) * dim]);
            if value > best_val {
                second_val = best_val;
                best_idx = row;
                best_val = value;
            } else if value > second_val {
                second_val = value;
            }
        }
        (best_idx as u32, (best_val - second_val).max(0.0))
    }

    #[test]
    fn select_rows_twelve_matches_full_argmax_all_backends() {
        let (vocab, dim) = (2048, 768);
        let mut rng = Lcg(77);
        let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        let mut xs: Vec<f32> = (0..MAX_ROWS * dim).map(|_| rng.next() * 3.0).collect();
        for (r, target) in [17_usize, 513, 1999].iter().enumerate() {
            for (xi, &w) in xs[r * dim..(r + 1) * dim]
                .iter_mut()
                .zip(&head[target * dim..(target + 1) * dim])
            {
                *xi = w * 40.0;
            }
        }
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let isa = ScreenIsa::for_simd(simd);
            let mut scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
            let mut out = [Screened::Fallback { candidates: 0 }; MAX_ROWS];
            screened.select_rows_isa(
                &xs,
                MAX_ROWS,
                0,
                HeadWeights::F32(&head),
                isa,
                dot,
                &mut scratch,
                &mut out,
            );
            for (r, res) in out.iter().enumerate() {
                let expected = full_argmax(&xs[r * dim..(r + 1) * dim], &head, dim, dot);
                match *res {
                    Screened::Token { token, margin, .. } => {
                        assert_eq!(token, expected, "{simd:?} row {r}");
                        assert!(margin.is_none());
                    }
                    Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} row {r}"),
                }
            }
        }
    }

    #[test]
    fn select_probed_returns_exact_margin_f32_and_bf16() {
        let (vocab, dim) = (1500, 768);
        let mut rng = Lcg(101);
        let head_bf16: Vec<u16> = (0..vocab * dim)
            .map(|_| half::bf16::from_f32(rng.next() * 0.05).to_bits())
            .collect();
        let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
        let screened_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
        let screened_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();

        let mut xs: Vec<f32> = (0..MAX_ROWS * dim).map(|_| rng.next() * 2.5).collect();
        // Make row 0 strongly peak at token 19 (unique candidate), row 1 close between two tokens.
        for (xi, &w) in xs[..dim].iter_mut().zip(&head_f32[19 * dim..20 * dim]) {
            *xi = w * 60.0;
        }
        for (xi, (&w1, &w2)) in xs[dim..2 * dim]
            .iter_mut()
            .zip(head_f32[42 * dim..43 * dim].iter().zip(&head_f32[84 * dim..85 * dim]))
        {
            *xi = (w1 + w2 * 0.995) * 30.0;
        }

        let probe_mask: u16 = 0b1010_0101_0011;
        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let isa = ScreenIsa::for_simd(simd);
            let mut single_scratch = HeadScratch::default();
            for r in 0..4 {
                let x = &xs[r * dim..(r + 1) * dim];
                let (exp_tok, exp_margin) = full_top2_margin(x, &head_f32, dim, dot);
                match screened_f32.select_isa(x, HeadWeights::F32(&head_f32), isa, dot, &mut single_scratch, true) {
                    Screened::Token { token, margin, .. } => {
                        assert_eq!(token, exp_tok);
                        let m = margin.expect("probed margin");
                        assert_eq!(m.to_bits(), exp_margin.to_bits(), "F32 {simd:?} row {r}");
                    }
                    Screened::Fallback { .. } => panic!("unexpected fallback F32 {simd:?} row {r}"),
                }
                match screened_bf16.select_isa(x, HeadWeights::Bf16(&head_bf16), isa, dot, &mut single_scratch, true) {
                    Screened::Token { token, margin, .. } => {
                        assert_eq!(token, exp_tok);
                        let m = margin.expect("probed margin");
                        assert_eq!(m.to_bits(), exp_margin.to_bits(), "BF16 {simd:?} row {r}");
                    }
                    Screened::Fallback { .. } => panic!("unexpected fallback BF16 {simd:?} row {r}"),
                }
            }

            let mut batch_scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
            let mut out = [Screened::Fallback { candidates: 0 }; MAX_ROWS];
            screened_f32.select_rows_isa(
                &xs,
                MAX_ROWS,
                probe_mask,
                HeadWeights::F32(&head_f32),
                isa,
                dot,
                &mut batch_scratch,
                &mut out,
            );
            for (r, res) in out.iter().enumerate() {
                let x = &xs[r * dim..(r + 1) * dim];
                let (exp_tok, exp_margin) = full_top2_margin(x, &head_f32, dim, dot);
                match *res {
                    Screened::Token { token, margin, .. } => {
                        assert_eq!(token, exp_tok);
                        if (probe_mask >> r) & 1 != 0 {
                            assert_eq!(margin.unwrap().to_bits(), exp_margin.to_bits());
                        } else {
                            assert!(margin.is_none());
                        }
                    }
                    Screened::Fallback { .. } => panic!("unexpected batch fallback {simd:?} row {r}"),
                }
            }
        }
    }

    #[test]
    fn parallel_build_and_build_bf16_are_bitwise_identical_across_thread_pools() {
        // Non-multiple of ROW_BLOCK (256) so both full and partial tail blocks run.
        let (vocab, dim) = (1025, 256);
        let mut rng = Lcg(2026);
        let head_bf16: Vec<u16> = (0..vocab * dim)
            .map(|_| half::bf16::from_f32(rng.next() * 0.25).to_bits())
            .collect();
        let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();

        let single_pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let multi_pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let assert_same = |a: &ScreenedHead, b: &ScreenedHead| {
            let (ac, asc, aw, ak) = a.raw_parts();
            let (bc, bsc, bw, bk) = b.raw_parts();
            assert_eq!(ac, bc);
            assert_eq!(asc, bsc);
            assert_eq!(aw.to_bits(), bw.to_bits());
            assert_eq!(ak.to_bits(), bk.to_bits());
        };

        let seq_f32 = single_pool
            .install(|| ScreenedHead::build(&head_f32, vocab, dim))
            .unwrap();
        let par_f32 = multi_pool
            .install(|| ScreenedHead::build(&head_f32, vocab, dim))
            .unwrap();
        let def_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
        assert_same(&seq_f32, &par_f32);
        assert_same(&seq_f32, &def_f32);

        let seq_bf16 = single_pool
            .install(|| ScreenedHead::build_bf16(&head_bf16, vocab, dim))
            .unwrap();
        let par_bf16 = multi_pool
            .install(|| ScreenedHead::build_bf16(&head_bf16, vocab, dim))
            .unwrap();
        let def_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();
        assert_same(&seq_bf16, &par_bf16);
        assert_same(&seq_bf16, &def_bf16);
        assert_same(&seq_f32, &seq_bf16);

        // Non-finite weights in a later row block are rejected cleanly across pools.
        let mut bad_f32 = head_f32.clone();
        bad_f32[800 * dim + 19] = f32::NAN;
        assert!(
            single_pool
                .install(|| ScreenedHead::build(&bad_f32, vocab, dim))
                .is_err()
        );
        assert!(
            multi_pool
                .install(|| ScreenedHead::build(&bad_f32, vocab, dim))
                .is_err()
        );

        let mut bad_bf16 = head_bf16.clone();
        bad_bf16[900 * dim + 33] = 0xFF80; // -inf
        assert!(
            single_pool
                .install(|| ScreenedHead::build_bf16(&bad_bf16, vocab, dim))
                .is_err()
        );
        assert!(
            multi_pool
                .install(|| ScreenedHead::build_bf16(&bad_bf16, vocab, dim))
                .is_err()
        );
    }

    #[test]
    fn margin_probe_overflow_above_limit_returns_exact_top2_margin() {
        // Construct a head where row 0 is the unique candidate, row 200 has the
        // highest non-candidate upper bound u_star, and >64 rows (2..150) exceed
        // L_{u_star} in upper bound, with row 100 holding the true L_top2.
        let (vocab, dim) = (300usize, 256usize);
        let mut head = vec![0.0_f32; vocab * dim];
        head[0..dim].fill(1.0); // L_0 = 256.0
        for row in 2..150usize {
            let r = &mut head[row * dim..(row + 1) * dim];
            r[0] = 20.0;
            r[1] = -20.0;
            r[2..dim].fill(if row == 100 { 233.5 / 254.0 } else { 229.0 / 254.0 });
        }
        head[200 * dim..201 * dim].fill(232.0 / 256.0);
        head[200 * dim] = 24.0;
        head[200 * dim + 1] = -24.0 + 2.0 * (232.0 / 256.0);

        let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
        let x = vec![1.0_f32; dim];
        let xs: Vec<f32> = (0..MAX_ROWS).flat_map(|_| x.iter().copied()).collect();

        for simd in backends() {
            let dot = dot_kernel(simd.resolved());
            let (exp_tok, exp_margin) = full_top2_margin(&x, &head, dim, dot);
            assert_eq!(exp_tok, 0);

            let mut scratch = HeadScratch::default();
            scratch.reserve(&screened);
            assert!(screened.prepare(&x, &mut scratch));
            let isa = ScreenIsa::for_simd(simd);
            let lower = screen_block_dispatch(
                isa,
                &x,
                &screened.codes,
                &screened.scales,
                &scratch.norms,
                screened.kappa,
                &mut scratch.upper,
            );
            scratch.lower_max[0] = lower;
            // Confirm this fixture triggers >64 non-candidate margin probes above L_200.
            let tau = lower;
            let cand_count = scratch.upper.iter().filter(|&&hi| hi >= tau).count();
            assert_eq!(cand_count, 1, "expected unique candidate for {simd:?}");
            let u_val = dot(&x, &head[200 * dim..201 * dim]);
            let excess = scratch.upper.iter().skip(1).filter(|&&hi| hi > u_val).count();
            assert!(excess > 64, "expected >64 excess rows, got {excess}");

            match screened.select_isa(&x, HeadWeights::F32(&head), isa, dot, &mut scratch, true) {
                Screened::Token {
                    token,
                    candidates,
                    margin,
                } => {
                    assert_eq!(token, 0);
                    assert_eq!(candidates, 1);
                    assert_eq!(
                        margin.expect("probed margin").to_bits(),
                        exp_margin.to_bits(),
                        "select_probed overflow margin mismatch for {simd:?}"
                    );
                }
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?}"),
            }

            let mut batch_scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
            let mut out = [Screened::Fallback { candidates: 0 }; MAX_ROWS];
            screened.select_rows_isa(
                &xs,
                MAX_ROWS,
                (1u16 << MAX_ROWS) - 1,
                HeadWeights::F32(&head),
                isa,
                dot,
                &mut batch_scratch,
                &mut out,
            );
            for (r, res) in out.iter().enumerate() {
                match *res {
                    Screened::Token { token, margin, .. } => {
                        assert_eq!(token, 0);
                        assert_eq!(
                            margin.unwrap().to_bits(),
                            exp_margin.to_bits(),
                            "select_rows_probed row {r} margin mismatch for {simd:?}"
                        );
                    }
                    Screened::Fallback { .. } => panic!("unexpected batch fallback {simd:?} row {r}"),
                }
            }
        }
    }
}
