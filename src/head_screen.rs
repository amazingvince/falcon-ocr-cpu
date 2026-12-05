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

mod kernels;
#[cfg(test)]
mod tests;

use kernels::{ScreenIsa, quantize_row, quantize_row_bf16, screen_block_dispatch, screen_block_rows_dispatch};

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
    /// Vocabulary row count.
    vocab: usize,
    /// Hidden width per row (multiple of [`GROUP`]).
    dim: usize,
    /// Number of [`GROUP`]-element groups per row (`dim / GROUP`).
    groups: usize,
    /// Row-major symmetric INT8 codes (`[vocab][dim]`).
    codes: crate::buf::Buf<i8>,
    /// Row-major FP32 group scales (`[vocab][groups]`).
    scales: crate::buf::Buf<f32>,
    /// Maximum absolute weight across the entire head (`[vocab][dim]`).
    weight_abs_max: f32,
    /// Certified multiplier bounding quantization plus FP32 rounding error.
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
    /// Per-vocabulary-row certified upper bound `q_v + B_v`.
    upper: Vec<f32>,
    /// Per-[`BLOCK`] maximum lower bound `max (q_u - B_u)`.
    lower_max: Vec<f32>,
    /// Vocabulary row indices whose upper bound reaches `tau`.
    candidates: Vec<u32>,
    /// Rounded-up L1 norms of each [`GROUP`]-element activation slice.
    norms: Vec<f32>,
    /// Pre-sized row buffer for unpacking BF16 candidate rows without allocation.
    row_buf: Vec<f32>,
}

impl HeadScratch {
    /// Size scratch for this head and reserve room for the candidate limit.
    pub(crate) fn reserve(&mut self, head: &ScreenedHead) {
        self.upper.resize(head.vocab, 0.0);
        self.lower_max.resize(head.vocab.div_ceil(BLOCK), f32::NEG_INFINITY);
        self.norms.resize(head.groups, 0.0);
        self.row_buf.resize(head.dim, 0.0);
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

/// Higham FP32 inner-product rounding constant `gamma_n = n*u / (1 - n*u)`.
fn gamma(n: usize) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let nu = n as f64 * u;
    assert!(nu < 1.0, "gamma dimension overflow");
    nu / (1.0 - nu)
}

/// Rigorous combined quantization and FP32 rounding constant `kappa` for width `dim`.
fn expected_kappa(dim: usize) -> f64 {
    let groups = dim / GROUP;
    (0.5 * (1.0 + 2f64.powi(-20)) + gamma(dim) * 127.5 * (1.0 + 2f64.powi(-20)) + gamma(dim + groups + 8) * 127.0)
        * (1.0 + 1e-3)
        + 2e-3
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
