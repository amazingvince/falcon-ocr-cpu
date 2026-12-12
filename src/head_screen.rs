//! Exact greedy selection over the vocabulary head through a compact hybrid
//! `I8(32) + U4G64(dim - 32)` screen with exact Cauchy-Schwarz bounds and
//! selective stage-2 `I8G64` candidate refinement.
//!
//! The FP32 or BF16 head stays authoritative. On Falcon-OCR v1.5, ordering
//! input channels by descending `|norm.weight|` concentrates ~42–44% of final
//! normalized activation L2 energy into the leading 32 channels. The in-memory
//! screen keeps those 32 channels in symmetric INT8 (1 FP32 scale) and packs
//! the remaining `dim - 32` channels in asymmetric mid-riser 4-bit (split-half
//! 16 packing, group size 64 with a trailing 32-channel group, packed BF16
//! `(scale, zero)` pairs) — `448 B/row` (`7` cache lines at `dim = 768`) plus
//! `12 B/row` metadata `[hi_scale, r_hi, r_lo]`, cutting streamed scan traffic
//! from `53.48 MB` to `30.15 MB` (`-43.6%`).
//!
//! For each row `v`, `r_hi` and `r_lo` are precomputed in `f64` with upward
//! rounding to rigorously bound the true quantization residual L2 norm plus
//! FP32 rounding slack for *any* summation order of the reference dot product,
//! the screen dot product, the pre-summed group offset terms, and the final
//! `q_v +/- bound_v` operations:
//! * `|L_v - q_v| <= r_hi * ||x_hi||_2 + r_lo * ||x_lo||_2 + x_eta`.
//!
//! During selection, seeding `tau = max(max_u (q_u - bound_u), L_{argmax q_u})`
//! with one authoritative dot product halves the pruning radius. When more than
//! [`STAGE2_THRESHOLD`] rows survive (rare during argmax; occasional during
//! `probe_margin = true`), only those candidate indices are refined against the
//! legacy symmetric `I8G64` screen before calling the authoritative dot kernel.
//! Existing packed `.safetensors` files and `raw_parts()` remain byte-identical.

use once_cell::sync::OnceCell;

use crate::kernels::{Dot, VectorIsa};
use anyhow::{Result, ensure};
use rayon::prelude::*;

mod cache;
mod kernels;
#[cfg(test)]
mod tests;

use kernels::{
    BlockTopQ, CompactInputs, compact_row_stride, quantize_compact_row, quantize_row, score_i8_candidates_dispatch,
    screen_compact_block_dispatch,
};

/// Input channels per legacy symmetric `I8G64` quantization group.
pub(crate) const GROUP: usize = 64;
/// Leading permuted channels kept at symmetric INT8 precision in the compact screen.
const HI_K: usize = 32;
/// Trailing asymmetric 4-bit quantization group width (with one final 32-channel group).
const LO_GROUP: usize = 64;
/// Beyond this many post-stage-2 candidates the full head is evaluated instead.
pub(crate) const CANDIDATE_LIMIT: usize = 1024;
/// Beyond this many stage-1 candidates, refine candidates with the legacy `I8G64` screen.
const STAGE2_THRESHOLD: usize = 64;
/// Maximum stage-1 argmax candidates (and per-flush margin batch) staged in [`HeadScratch`].
const STAGE1_LIMIT: usize = 16_384;
/// Minimum stage-2 candidate slice dispatched across the worker pool.
const STAGE2_PAR_THRESHOLD: usize = 512;
/// Stage-2 candidate rows scored per parallel task.
const STAGE2_CHUNK: usize = 64;
/// Maximum supported hidden width so `gamma(dim)` and subnormal slack `ETA` stay conservative.
const MAX_DIM: usize = 65_536;
/// Vocabulary rows per parallel screening task.
const BLOCK: usize = 512;
/// Vocabulary rows quantized per parallel task during construction.
const ROW_BLOCK: usize = 256;
/// Base absolute slack covering subnormal rounding in the screen and reference dot.
const ETA: f32 = 7.888_609e-31; // 2^-100
/// Inputs per [`ScreenedHead::select_rows`] call.
pub(crate) const MAX_ROWS: usize = 12;

/// Primary scan traffic, including the high-channel scale and two error bounds.
/// A model too narrow for the compact format cannot use this screen.
pub(crate) fn scan_bytes(vocab: usize, dim: usize) -> usize {
    if dim < GROUP {
        return 0;
    }
    vocab * (compact_row_stride(dim) + size_of::<[f32; 3]>())
}

/// Compact permuted `I8(32) + U4G64(dim - 32)` screen built in parallel in RAM.
struct CompactScreen {
    /// Row-major packed rows (`vocab * compact_row_stride(dim)` bytes).
    data: Vec<u8>,
    /// Per-row `[hi_scale, r_hi, r_lo]` scalars (`vocab` entries).
    meta: Vec<[f32; 3]>,
    /// Maximum `|zero|` across all low-precision groups (bounds subnormal group-sum slack).
    max_zero_abs: f32,
}

impl CompactScreen {
    /// Build the compact screen deterministically across parallel [`ROW_BLOCK`] chunks.
    fn build(weights: HeadWeights<'_>, vocab: usize, dim: usize, perm: &[u32]) -> Result<Self> {
        let stride = compact_row_stride(dim);
        let block_rows = ROW_BLOCK.min(vocab);
        let mut data = vec![0_u8; vocab * stride];
        let mut meta = vec![[0.0_f32; 3]; vocab];
        let max_zero_abs = match weights {
            HeadWeights::F32(w) => data
                .par_chunks_mut(block_rows * stride)
                .zip(meta.par_chunks_mut(block_rows))
                .zip(w.par_chunks(block_rows * dim))
                .map(|((d_blk, m_blk), w_blk)| {
                    let mut blk_max = 0.0_f32;
                    for ((d_row, m_row), w_row) in d_blk
                        .chunks_exact_mut(stride)
                        .zip(m_blk.iter_mut())
                        .zip(w_blk.chunks_exact(dim))
                    {
                        blk_max = blk_max.max(quantize_compact_row(w_row, perm, d_row, m_row)?);
                    }
                    Ok::<_, anyhow::Error>(blk_max)
                })
                .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?,
            HeadWeights::Bf16(w16) => data
                .par_chunks_mut(block_rows * stride)
                .zip(meta.par_chunks_mut(block_rows))
                .zip(w16.par_chunks(block_rows * dim))
                .map(|((d_blk, m_blk), w_blk)| {
                    let mut buf = vec![0.0_f32; dim];
                    let mut blk_max = 0.0_f32;
                    for ((d_row, m_row), w_row) in d_blk
                        .chunks_exact_mut(stride)
                        .zip(m_blk.iter_mut())
                        .zip(w_blk.chunks_exact(dim))
                    {
                        for (dst, &u) in buf.iter_mut().zip(w_row) {
                            *dst = f32::from_bits((u as u32) << 16);
                        }
                        blk_max = blk_max.max(quantize_compact_row(&buf, perm, d_row, m_row)?);
                    }
                    Ok::<_, anyhow::Error>(blk_max)
                })
                .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?,
        };
        Ok(Self {
            data,
            meta,
            max_zero_abs,
        })
    }

    /// Active bytes streamed per decode step.
    fn payload_bytes(&self) -> usize {
        self.data.len() + self.meta.len() * size_of::<[f32; 3]>()
    }
}

/// Quantized vocabulary head and bounds used to screen exact argmax candidates.
pub(crate) struct ScreenedHead {
    /// Vocabulary row count.
    vocab: usize,
    /// Hidden width per row (multiple of [`GROUP`]).
    dim: usize,
    /// Number of [`GROUP`]-element groups per row (`dim / GROUP`).
    groups: usize,
    /// Legacy row-major symmetric INT8 codes (`[vocab][dim]`), retained for `raw_parts()`
    /// compatibility and selective stage-2 candidate refinement.
    codes: crate::buf::Buf<i8>,
    /// Legacy row-major FP32 group scales (`[vocab][groups]`).
    scales: crate::buf::Buf<f32>,
    /// Maximum absolute weight across the entire head (`[vocab][dim]`).
    weight_abs_max: f32,
    /// Certified multiplier bounding legacy `I8G64` quantization plus FP32 rounding error.
    kappa: f32,
    /// Column permutation mapping compact index `p` to authoritative weight index `perm[p]`.
    perm: Vec<u32>,
    /// Compact `I8(32) + U4G64(dim - 32)` primary screen streamed on stage 1,
    /// populated lazily on the caller's Rayon pool for mapped packed models.
    compact: OnceCell<CompactScreen>,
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
    /// Rows refined by the second screen in this selection.
    pub(crate) refined: usize,
    /// Refined rows requiring exact verification.
    pub(crate) survivors: usize,
    /// Per-vocabulary-row certified upper bound `q_v + bound_v`.
    upper: Vec<f32>,
    /// Per-[`BLOCK`] maximum lower bound `max (q_u - bound_u)`.
    lower_max: Vec<f32>,
    /// Per-[`BLOCK`] top-2 approximate logit rows for seeding tight argmax/margin thresholds.
    top_q: Vec<BlockTopQ>,
    /// Vocabulary row indices passing the stage-1 compact bound (ascending).
    stage1: Vec<u32>,
    /// Stage-2 legacy `I8G64` upper bounds matching `stage1`.
    stage2_upper: Vec<f32>,
    /// Stage-2 legacy `I8G64` lower bounds matching `stage1`.
    stage2_lower: Vec<f32>,
    /// Vocabulary row indices evaluated with the authoritative dot kernel (ascending).
    candidates: Vec<u32>,
    /// Input row reordered according to `CompactScreen::perm`.
    x_perm: Vec<f32>,
    /// Exact group sums of `x_perm[HI_K..]` rounded to `f32`.
    x_group_sums: Vec<f32>,
    /// Rounded-up L2 norm of `x_perm[..HI_K]`.
    x_hi_l2: f32,
    /// Rounded-up L2 norm of `x_perm[HI_K..]`.
    x_lo_l2: f32,
    /// Rounded-up absolute rounding slack for the active input row.
    x_eta: f32,
    /// Rounded-up L1 norms of each unpermuted [`GROUP`]-element slice (filled lazily on stage 2).
    norms: Vec<f32>,
    /// Whether `norms` has been populated for the current input row.
    norms_ready: bool,
    /// Pre-sized row buffer for unpacking BF16 candidate rows without allocation.
    row_buf: Vec<f32>,
}

impl HeadScratch {
    /// Size scratch for this head and reserve room so warm decode steps never allocate.
    pub(crate) fn reserve(&mut self, head: &ScreenedHead) {
        let blocks = head.vocab.div_ceil(BLOCK);
        let stage1_cap = head.vocab.min(STAGE1_LIMIT);
        self.upper.resize(head.vocab, 0.0);
        self.lower_max.resize(blocks, f32::NEG_INFINITY);
        self.top_q.resize(blocks, BlockTopQ::EMPTY);
        self.x_perm.resize(head.dim, 0.0);
        self.x_group_sums.resize(head.groups, 0.0);
        self.norms.resize(head.groups, 0.0);
        self.row_buf.resize(head.dim, 0.0);
        reserve_exact_min(&mut self.candidates, CANDIDATE_LIMIT + 1);
        reserve_exact_min(&mut self.stage1, stage1_cap);
        reserve_exact_min(&mut self.stage2_upper, stage1_cap);
        reserve_exact_min(&mut self.stage2_lower, stage1_cap);
    }
}

/// Ensure `buf` has capacity for at least `min_cap` elements without shrinking or reallocating
/// once already sized.
fn reserve_exact_min<T>(buf: &mut Vec<T>, min_cap: usize) {
    if buf.capacity() < min_cap {
        buf.reserve(min_cap - buf.len());
    }
}

/// Margin required by a decode row. Only the digit counter consumes capped margins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Probe {
    /// Argmax only.
    #[default]
    Off,
    /// Exact runner-up, including non-digits.
    Exact,
    /// After the routing window, only digit margins below the threshold matter.
    Digits,
}

impl From<bool> for Probe {
    fn from(exact: bool) -> Self {
        if exact { Self::Exact } else { Self::Off }
    }
}

impl Probe {
    /// Whether full-logit fallback must select the runner-up too.
    pub(crate) fn active(self) -> bool {
        self != Self::Off
    }
}

/// Two bitsets keep mixed routed and digit-only rows independent within a batch.
#[derive(Clone, Copy, Default)]
pub(crate) struct Probes {
    /// Rows requesting either kind of margin.
    pub(crate) active: u16,
    /// Subset requiring only a digit decision.
    digits: u16,
}

impl From<u16> for Probes {
    fn from(active: u16) -> Self {
        Self { active, digits: 0 }
    }
}

impl Probes {
    /// Set the same request for a contiguous run of verification rows.
    pub(crate) fn add(&mut self, first: usize, rows: usize, probe: Probe) {
        debug_assert!(first + rows <= MAX_ROWS);
        let bits = ((1_u16 << rows) - 1) << first;
        if probe.active() {
            self.active |= bits;
        }
        if probe == Probe::Digits {
            self.digits |= bits;
        }
    }

    /// A single-page speculative tree requests one probe mode for the whole step.
    pub(crate) fn uniform(rows: usize, probe: Probe) -> Self {
        let mut probes = Self::default();
        probes.add(0, rows, probe);
        probes
    }

    /// Recover the request belonging to the original, unfiltered row.
    pub(crate) fn get(self, row: usize) -> Probe {
        let bit = 1_u16 << row;
        if self.digits & bit != 0 {
            Probe::Digits
        } else {
            (self.active & bit != 0).into()
        }
    }
}

/// Outcome of one screened selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Screened {
    /// Exact argmax over the full authoritative logits, the number of exact verification dots,
    /// and optional top-1 minus top-2 logit margin when probed.
    Token {
        /// Winning vocabulary token ID.
        token: u32,
        /// Number of exact dots evaluated by the screen.
        verified: usize,
        /// Exact top-two gap, capped at the threshold for digit-only probes. Absent for unprobed tokens.
        margin: Option<f32>,
    },
    /// Outside the proof's assumptions; evaluate the full head instead.
    Fallback {
        /// Number of exact dots evaluated before falling back.
        verified: usize,
    },
}

/// Higham FP32 inner-product rounding constant `gamma_n = n*u / (1 - n*u)`.
fn gamma(n: usize) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let nu = n as f64 * u;
    assert!(nu < 1.0, "gamma dimension overflow");
    nu / (1.0 - nu)
}

/// Round a non-negative `f64` upward to the smallest `f32` that is `>= v`.
#[inline]
fn round_up_f32(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) < v { f.next_up() } else { f }
}

/// Build a deterministic column permutation sorted by descending `|norm[i]|` (or identity).
fn norm_perm(dim: usize, norm: Option<&[f32]>) -> Vec<u32> {
    let mut perm: Vec<u32> = (0..dim as u32).collect();
    if let Some(weights) = norm
        && weights.len() == dim
        && weights.iter().all(|v| v.is_finite())
    {
        perm.sort_by(|&a, &b| {
            weights[b as usize]
                .abs()
                .total_cmp(&weights[a as usize].abs())
                .then_with(|| a.cmp(&b))
        });
    }
    perm
}

/// Rigorous combined quantization and FP32 rounding constant `kappa` for legacy `I8G64`.
fn expected_kappa(dim: usize) -> f64 {
    let groups = dim / GROUP;
    (0.5 * (1.0 + 2f64.powi(-20)) + gamma(dim) * 127.5 * (1.0 + 2f64.powi(-20)) + gamma(dim + groups + 8) * 127.0)
        * (1.0 + 1e-3)
        + 2e-3
}

impl ScreenedHead {
    /// Quantize and verify FP32 `weights` (`[vocab][dim]`, row-major) with identity channel order.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn build(weights: &[f32], vocab: usize, dim: usize) -> Result<Self> {
        Self::build_impl(HeadWeights::F32(weights), vocab, dim, None, true)
    }

    /// Quantize and verify FP32 `weights` ordered by descending `|norm[i]|`.
    #[cfg(test)]
    pub(crate) fn build_with_norm(weights: &[f32], vocab: usize, dim: usize, norm: &[f32]) -> Result<Self> {
        Self::build_impl(HeadWeights::F32(weights), vocab, dim, Some(norm), true)
    }

    /// Quantize and verify BF16 `weights` (`[vocab][dim]`, raw `u16` bits) with identity channel order.
    #[cfg(test)]
    pub(crate) fn build_bf16(weights: &[u16], vocab: usize, dim: usize) -> Result<Self> {
        Self::build_impl(HeadWeights::Bf16(weights), vocab, dim, None, true)
    }

    /// Quantize and verify BF16 `weights` ordered by descending `|norm[i]|`.
    #[cfg(test)]
    pub(crate) fn build_bf16_with_norm(weights: &[u16], vocab: usize, dim: usize, norm: &[f32]) -> Result<Self> {
        Self::build_impl(HeadWeights::Bf16(weights), vocab, dim, Some(norm), true)
    }

    /// Quantize `[vocab][dim]` weights in one parallel pass into both the legacy `I8G64`
    /// representation and optionally the compact primary screen. Packing needs only the former.
    pub(crate) fn build_impl(
        weights: HeadWeights<'_>,
        vocab: usize,
        dim: usize,
        norm: Option<&[f32]>,
        with_compact: bool,
    ) -> Result<Self> {
        ensure!(
            vocab > 0 && dim > 0 && dim <= MAX_DIM && dim.is_multiple_of(GROUP),
            "screened head needs a nonempty head with 64-channel groups"
        );
        ensure!(
            vocab.checked_mul(dim) == Some(weights.len()) && vocab < u32::MAX as usize,
            "screened head shape"
        );
        let groups = dim / GROUP;
        let stride = compact_row_stride(dim);
        let perm = norm_perm(dim, norm);
        let block_rows = ROW_BLOCK.min(vocab);
        let mut codes = vec![0_i8; weights.len()];
        let mut scales = vec![0.0_f32; vocab * groups];
        let mut compact_data = vec![0_u8; if with_compact { vocab * stride } else { 0 }];
        let mut compact_meta = vec![[0.0_f32; 3]; if with_compact { vocab } else { 0 }];
        let compact_blocks = if with_compact {
            rayon::iter::Either::Left(
                compact_data
                    .par_chunks_mut(block_rows * stride)
                    .zip(compact_meta.par_chunks_mut(block_rows))
                    .map(Some),
            )
        } else {
            rayon::iter::Either::Right((0..vocab.div_ceil(block_rows)).into_par_iter().map(|_| None))
        };
        let (weight_abs_max, max_zero_abs) = codes
            .par_chunks_mut(block_rows * dim)
            .zip(scales.par_chunks_mut(block_rows * groups))
            .zip(compact_blocks)
            .enumerate()
            .map(|(block, ((codes, scales), mut compact))| {
                let mut buf = match weights {
                    HeadWeights::F32(_) => Vec::new(),
                    HeadWeights::Bf16(_) => vec![0.0_f32; dim],
                };
                let (mut w_max, mut z_max) = (0.0_f32, 0.0_f32);
                for (i, (c, s)) in codes
                    .chunks_exact_mut(dim)
                    .zip(scales.chunks_exact_mut(groups))
                    .enumerate()
                {
                    let start = (block * block_rows + i) * dim;
                    let row = match weights {
                        HeadWeights::F32(w) => &w[start..start + dim],
                        HeadWeights::Bf16(w) => {
                            for (dst, &u) in buf.iter_mut().zip(&w[start..start + dim]) {
                                *dst = f32::from_bits((u as u32) << 16);
                            }
                            &buf[..]
                        }
                    };
                    w_max = w_max.max(quantize_row(row, c, s)?);
                    if let Some((data, meta)) = &mut compact {
                        z_max = z_max.max(quantize_compact_row(
                            row,
                            &perm,
                            &mut data[i * stride..(i + 1) * stride],
                            &mut meta[i],
                        )?);
                    }
                }
                Ok::<_, anyhow::Error>((w_max, z_max))
            })
            .try_reduce(|| (0.0_f32, 0.0_f32), |a, b| Ok((a.0.max(b.0), a.1.max(b.1))))?;
        ensure!(weight_abs_max.is_finite(), "screened head weights must be finite");
        let kappa = expected_kappa(dim);
        ensure!(kappa < 0.53, "screened head bound is unexpectedly loose");
        Ok(Self {
            vocab,
            dim,
            groups,
            codes: crate::buf::Buf::Owned(codes),
            scales: crate::buf::Buf::Owned(scales),
            weight_abs_max,
            kappa: (kappa as f32).next_up(),
            perm,
            compact: if with_compact {
                OnceCell::from(CompactScreen {
                    data: compact_data,
                    meta: compact_meta,
                    max_zero_abs,
                })
            } else {
                OnceCell::new()
            },
        })
    }

    /// Map a legacy `I8G64` screen from a kernel-ready model file in place (preserving
    /// `raw_parts()` and stage-2 fallback) without touching `output.weight` or spawning
    /// a thread pool; [`Self::prepare_compact`] builds the compact primary screen on the
    /// caller's pool when [`crate::HeadMode::Screened`] is activated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mapped(
        vocab: usize,
        dim: usize,
        map: &std::sync::Arc<memmap2::Mmap>,
        codes: std::ops::Range<usize>,
        scales: std::ops::Range<usize>,
        weight_abs_max: f32,
        kappa: f32,
        norm: &[f32],
    ) -> Result<Self> {
        ensure!(
            vocab > 0 && vocab < u32::MAX as usize && dim > 0 && dim <= MAX_DIM && dim.is_multiple_of(GROUP),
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
        let mapped_codes = crate::buf::Buf::mapped(map, codes, code_len)?;
        let mapped_scales = crate::buf::Buf::mapped(map, scales, scale_len)?;
        let perm = norm_perm(dim, Some(norm));
        Ok(Self {
            vocab,
            dim,
            groups,
            codes: mapped_codes,
            scales: mapped_scales,
            weight_abs_max,
            kappa,
            perm,
            compact: OnceCell::new(),
        })
    }

    /// Build the compact primary screen once on the calling Rayon pool if not yet initialized.
    pub(crate) fn prepare_compact(&self, weights: HeadWeights<'_>, directory: Option<&std::path::Path>) -> Result<()> {
        self.compact.get_or_try_init(|| {
            ensure!(weights.len() == self.vocab * self.dim, "mapped screen weights shape");
            cache::load_or_build(weights, self.vocab, self.dim, &self.perm, directory)
        })?;
        Ok(())
    }

    /// Return the initialized compact primary screen, building it on demand if needed.
    fn compact_or_init(&self, weights: HeadWeights<'_>) -> Option<&CompactScreen> {
        if let Some(compact) = self.compact.get() {
            return Some(compact);
        }
        self.prepare_compact(weights, None).ok()?;
        self.compact.get()
    }

    /// Legacy `I8G64` code bytes, scale bytes, and bound constants (`weight_abs_max`, `kappa`).
    pub(crate) fn raw_parts(&self) -> (&[u8], &[u8], f32, f32) {
        (self.codes.bytes(), self.scales.bytes(), self.weight_abs_max, self.kappa)
    }

    /// Bytes occupied by the active compact head screen scanned per decode step,
    /// or `0` when mapped in place and not yet prepared for [`crate::HeadMode::Screened`].
    pub(crate) fn payload_bytes(&self) -> usize {
        self.compact.get().map_or(0, CompactScreen::payload_bytes)
    }

    /// Select the argmax for one normalized hidden row `x`.
    ///
    /// `weights` is the authoritative `[vocab][dim]` head and `dot` the exact
    /// reference kernel used for full-head logits (`kernels::dot_kernel`).
    /// Without a vector backend for `simd` (no AVX2/FMA or NEON, or
    /// `Simd::Scalar`) this returns `Fallback` without screening.
    ///
    /// Can probe the exact top-two logit margin when `probe_margin` is set.
    pub(crate) fn select(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: impl Into<Probe>,
    ) -> Screened {
        scratch.refined = 0;
        scratch.survivors = 0;
        let isa = VectorIsa::for_simd(simd);
        if isa.is_none() {
            assert_eq!(x.len(), self.dim, "screened head input width");
            assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
            return Screened::Fallback { verified: 0 };
        }
        self.select_isa(x, weights, isa, dot, scratch, probe_margin)
    }

    /// [`ScreenedHead::select`] on a given backend, including the portable oracle in tests.
    fn select_isa(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        isa: Option<VectorIsa>,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: impl Into<Probe>,
    ) -> Screened {
        assert_eq!(x.len(), self.dim, "screened head input width");
        assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
        let Some(compact) = self.compact_or_init(weights) else {
            return Screened::Fallback { verified: 0 };
        };
        if !self.prepare_with_compact(x, compact, scratch) {
            return Screened::Fallback { verified: 0 };
        }
        let stride = compact_row_stride(self.dim);
        let vocab = self.vocab;
        let x_perm = scratch.x_perm.as_slice();
        let group_sums = scratch.x_group_sums.as_slice();
        let hi_l2 = [scratch.x_hi_l2];
        let lo_l2 = [scratch.x_lo_l2];
        let eta = [scratch.x_eta];
        let inputs = CompactInputs {
            xs: &[x_perm],
            group_sums: &[group_sums],
            hi_l2: &hi_l2,
            lo_l2: &lo_l2,
            eta: &eta,
        };
        let upper_all = crate::team::SharedMut::new(&mut scratch.upper);
        let lower_all = crate::team::SharedMut::new(&mut scratch.lower_max);
        let top_all = crate::team::SharedMut::new(&mut scratch.top_q);
        crate::team::for_each(vocab.div_ceil(BLOCK), |block| {
            let start = block * BLOCK;
            let len = BLOCK.min(vocab - start);
            // SAFETY: each task owns one disjoint block of rows.
            let upper = unsafe { upper_all.slice(start, len) };
            let data = &compact.data[start * stride..(start + len) * stride];
            let meta = &compact.meta[start..start + len];
            let (lower_max, top_q) = screen_compact_block_dispatch(isa, &inputs, data, meta, start, &mut [upper]);
            // SAFETY: one summary slot per block.
            unsafe {
                lower_all.slice(block, 1)[0] = lower_max[0];
                top_all.slice(block, 1)[0] = top_q[0];
            }
        });
        self.finish(x, weights, isa, dot, scratch, probe_margin)
    }

    /// Input finiteness/range checks, permutation into `scratch.x_perm`, exact group sums,
    /// and rounded-up split L2 norms (`hi_l2`, `lo_l2`, `eta`).
    #[cfg(test)]
    fn prepare(&self, x: &[f32], scratch: &mut HeadScratch) -> bool {
        let Some(compact) = self.compact.get() else {
            return false;
        };
        self.prepare_with_compact(x, compact, scratch)
    }

    /// Input finiteness/range checks, permutation into `scratch.x_perm`, exact group sums,
    /// and rounded-up split L2 norms (`hi_l2`, `lo_l2`, `eta`) against `compact`.
    fn prepare_with_compact(&self, x: &[f32], compact: &CompactScreen, scratch: &mut HeadScratch) -> bool {
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let l1: f64 = x.iter().map(|v| f64::from(v.abs())).sum();
        // Covers both authoritative logits and intermediate asymmetric `u * scale` (<= 2 * max|w|)
        // and `zero * sum(x_g)` partial sums without risking FP32 overflow.
        let bound_scale = l1 * f64::from(self.weight_abs_max) * 4.0;
        if !bound_scale.is_finite() || bound_scale >= f64::from(f32::MAX) / 4.0 {
            return false;
        }
        scratch.reserve(self);
        scratch.norms_ready = false;
        for (dst, &col) in scratch.x_perm.iter_mut().zip(&self.perm) {
            *dst = x[col as usize];
        }
        let hi_sq: f64 = scratch.x_perm[..HI_K]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let lo_sq: f64 = scratch.x_perm[HI_K..]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let x_hi_l2 = round_up_f32(hi_sq.sqrt() * (1.0 + 1e-10));
        let x_lo_l2 = round_up_f32(lo_sq.sqrt() * (1.0 + 1e-10));
        if !x_hi_l2.is_finite() || !x_lo_l2.is_finite() {
            return false;
        }
        let mut eta_f64 = f64::from(ETA);
        let max_z = f64::from(compact.max_zero_abs);
        for (g, dst) in scratch.x_group_sums.iter_mut().enumerate() {
            let start = HI_K + g * LO_GROUP;
            let end = (start + LO_GROUP).min(self.dim);
            let exact: f64 = scratch.x_perm[start..end].iter().map(|&v| f64::from(v)).sum();
            let rounded = exact as f32;
            if !rounded.is_finite() {
                return false;
            }
            if rounded.abs() < f32::MIN_POSITIVE {
                eta_f64 += (exact - f64::from(rounded)).abs() * max_z;
            }
            *dst = rounded;
        }
        let x_eta = round_up_f32(eta_f64 * (1.0 + 1e-5));
        if !x_eta.is_finite() {
            return false;
        }
        scratch.x_hi_l2 = x_hi_l2;
        scratch.x_lo_l2 = x_lo_l2;
        scratch.x_eta = x_eta;
        true
    }

    /// Populate rounded-up per-group L1 norms of unpermuted `x` on demand for stage-2 refinement.
    fn ensure_l1_norms(x: &[f32], scratch: &mut HeadScratch) {
        if scratch.norms_ready {
            return;
        }
        for (norm, group) in scratch.norms.iter_mut().zip(x.chunks_exact(GROUP)) {
            let exact: f64 = group.iter().map(|v| f64::from(v.abs())).sum();
            *norm = round_up_f32(exact);
        }
        scratch.norms_ready = true;
    }

    /// Score `scratch.stage1` with the legacy `I8G64` screen into `stage2_upper` / `stage2_lower`.
    fn score_stage2(&self, isa: Option<VectorIsa>, x: &[f32], scratch: &mut HeadScratch) {
        Self::ensure_l1_norms(x, scratch);
        let count = scratch.stage1.len();
        scratch.refined += count;
        scratch.stage2_upper.resize(count, 0.0);
        scratch.stage2_lower.resize(count, f32::NEG_INFINITY);
        let norms = &scratch.norms;
        let cands = &scratch.stage1;
        if count < STAGE2_PAR_THRESHOLD {
            score_i8_candidates_dispatch(
                isa,
                x,
                norms,
                &self.codes,
                &self.scales,
                self.kappa,
                cands,
                &mut scratch.stage2_upper[..count],
                &mut scratch.stage2_lower[..count],
            );
            return;
        }
        let up_all = crate::team::SharedMut::new(&mut scratch.stage2_upper);
        let lo_all = crate::team::SharedMut::new(&mut scratch.stage2_lower);
        crate::team::for_each(count.div_ceil(STAGE2_CHUNK), |chunk| {
            let start = chunk * STAGE2_CHUNK;
            let len = STAGE2_CHUNK.min(count - start);
            // SAFETY: each task owns one disjoint slice of `stage2_upper` and `stage2_lower`.
            let (up, lo) = unsafe { (up_all.slice(start, len), lo_all.slice(start, len)) };
            score_i8_candidates_dispatch(
                isa,
                x,
                norms,
                &self.codes,
                &self.scales,
                self.kappa,
                &cands[start..start + len],
                up,
                lo,
            );
        });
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

    /// Refine or directly verify staged non-candidate rows in `scratch.stage1`, raising `l2`
    /// toward the exact runner-up logit. Returns `false` if any verified logit is non-finite.
    #[allow(clippy::too_many_arguments)]
    fn flush_margin_stage1(
        &self,
        isa: Option<VectorIsa>,
        x: &[f32],
        weights: HeadWeights<'_>,
        dot: Dot,
        scratch: &mut HeadScratch,
        verified: &mut usize,
        l2: &mut f32,
        digit_best: Option<f32>,
    ) -> bool {
        let count = scratch.stage1.len();
        if count == 0 {
            return true;
        }
        let dim = self.dim;
        if count <= STAGE2_THRESHOLD {
            for idx in 0..count {
                let row = scratch.stage1[idx];
                if scratch.upper[row as usize] <= *l2 {
                    continue;
                }
                *verified += 1;
                let val = Self::verify_dot(x, weights, row, dim, dot, &mut scratch.row_buf);
                if !val.is_finite() {
                    scratch.stage1.clear();
                    return false;
                }
                *l2 = l2.max(val);
            }
        } else {
            self.score_stage2(isa, x, scratch);
            for idx in 0..count {
                let row = scratch.stage1[idx];
                let u_i8 = scratch.stage2_upper[idx];
                if scratch.upper[row as usize] <= *l2
                    || (u_i8.is_finite()
                        && (u_i8 <= *l2
                            || digit_best.is_some_and(|best| best - u_i8 >= crate::runner::LOW_DIGIT_MARGIN)))
                {
                    continue;
                }
                scratch.survivors += 1;
                *verified += 1;
                let val = Self::verify_dot(x, weights, row, dim, dot, &mut scratch.row_buf);
                if !val.is_finite() {
                    scratch.stage1.clear();
                    return false;
                }
                *l2 = l2.max(val);
            }
        }
        scratch.stage1.clear();
        true
    }

    /// Resolve the exact argmax token (and optional bit-exact `L_top1 - L_top2` margin) from
    /// the per-row certified upper bounds and per-block summaries in `scratch`.
    fn finish(
        &self,
        x: &[f32],
        weights: HeadWeights<'_>,
        isa: Option<VectorIsa>,
        dot: Dot,
        scratch: &mut HeadScratch,
        probe_margin: impl Into<Probe>,
    ) -> Screened {
        let dim = self.dim;
        let probe = probe_margin.into();
        let probe_margin = probe.active();
        let mut tau = f32::NEG_INFINITY;
        for &lm in &scratch.lower_max {
            if !lm.is_finite() {
                return Screened::Fallback { verified: 0 };
            }
            if lm > tau {
                tau = lm;
            }
        }
        let mut top_q = BlockTopQ::EMPTY;
        for &blk in &scratch.top_q {
            top_q.merge(blk);
        }

        let mut verified = 0_usize;
        let seed1 = if top_q.top1_row != u32::MAX {
            let u1 = top_q.top1_row;
            verified += 1;
            let val = Self::verify_dot(x, weights, u1, dim, dot, &mut scratch.row_buf);
            if !val.is_finite() {
                return Screened::Fallback { verified };
            }
            tau = tau.max(val);
            Some((u1, val))
        } else {
            None
        };

        scratch.stage1.clear();
        for (row, &hi) in scratch.upper.iter().enumerate() {
            if hi >= tau {
                if scratch.stage1.len() == STAGE1_LIMIT {
                    return Screened::Fallback { verified };
                }
                scratch.stage1.push(row as u32);
            }
        }

        scratch.candidates.clear();
        if scratch.stage1.len() <= STAGE2_THRESHOLD {
            if scratch.stage1.len() > CANDIDATE_LIMIT {
                return Screened::Fallback { verified };
            }
            scratch.candidates.extend_from_slice(&scratch.stage1);
        } else {
            self.score_stage2(isa, x, scratch);
            for &lo_i8 in &scratch.stage2_lower[..scratch.stage1.len()] {
                if lo_i8.is_finite() && lo_i8 > tau {
                    tau = lo_i8;
                }
            }
            for idx in 0..scratch.stage1.len() {
                let u_i8 = scratch.stage2_upper[idx];
                if !u_i8.is_finite() || u_i8 >= tau {
                    if scratch.candidates.len() == CANDIDATE_LIMIT {
                        return Screened::Fallback { verified };
                    }
                    scratch.survivors += 1;
                    scratch.candidates.push(scratch.stage1[idx]);
                }
            }
        }

        let mut eval_row = |row: u32, row_buf: &mut Vec<f32>| -> f32 {
            if let Some((u1, v1)) = seed1
                && row == u1
            {
                return v1;
            }
            verified += 1;
            Self::verify_dot(x, weights, row, dim, dot, row_buf)
        };

        // Every possible maximizer survives the certified bound, including tied rows.
        let (best_token, best_val, second_cand_val) = if seed1.is_none()
            && let &[token] = scratch.candidates.as_slice()
        {
            if !probe_margin {
                return Screened::Token {
                    token,
                    verified,
                    margin: None,
                };
            }
            let val = eval_row(token, &mut scratch.row_buf);
            if !val.is_finite() {
                return Screened::Fallback { verified };
            }
            (token, val, f32::NEG_INFINITY)
        } else {
            let mut best: Option<(u32, f32)> = None;
            let mut second = f32::NEG_INFINITY;
            for &row in &scratch.candidates {
                let logit = eval_row(row, &mut scratch.row_buf);
                if !logit.is_finite() {
                    return Screened::Fallback { verified };
                }
                // Ascending candidates plus strict `>` preserve the first-index tie break.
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
                return Screened::Fallback { verified };
            };
            if let Some((u1, v1)) = seed1
                && u1 != token
            {
                second = second.max(v1);
            }
            if !probe_margin {
                return Screened::Token {
                    token,
                    verified,
                    margin: None,
                };
            }
            (token, val, second)
        };

        let digit_only = probe == Probe::Digits;
        if digit_only && !crate::runner::is_digit_token(best_token) {
            return Screened::Token {
                token: best_token,
                verified,
                margin: None,
            };
        }
        if self.vocab <= 1 {
            return Screened::Token {
                token: best_token,
                verified,
                margin: Some(0.0),
            };
        }

        // Seed the runner-up lower bound `l2` using the highest non-winning approximate logit `q`
        // (when `top1_row != best_token`, `seed1` already folded `L_{top1_row}` into `l2`, so
        // checking `top2_row` next gives a second high-`q` candidate before scanning `upper`).
        let u_seed = if top_q.top1_row != u32::MAX && top_q.top1_row != best_token {
            if top_q.top2_row != u32::MAX && top_q.top2_row != best_token {
                top_q.top2_row
            } else {
                top_q.top1_row
            }
        } else if top_q.top2_row != u32::MAX && top_q.top2_row != best_token {
            top_q.top2_row
        } else {
            let mut u_star: Option<(u32, f32)> = None;
            for (v, &hi) in scratch.upper.iter().enumerate() {
                let v_u32 = v as u32;
                if v_u32 != best_token && u_star.is_none_or(|(_, u_hi)| hi > u_hi) {
                    u_star = Some((v_u32, hi));
                }
            }
            u_star.expect("vocab > 1 has at least one non-best row").0
        };
        let mut l2 = second_cand_val;
        let already_checked_seed =
            seed1.is_some_and(|(r, _)| r == u_seed) || scratch.candidates.binary_search(&u_seed).is_ok();
        let seed_hi = scratch.upper[u_seed as usize];
        let seeded_extra = if !already_checked_seed
            && seed_hi > l2
            && (!digit_only || best_val - seed_hi < crate::runner::LOW_DIGIT_MARGIN)
        {
            verified += 1;
            let val = Self::verify_dot(x, weights, u_seed, dim, dot, &mut scratch.row_buf);
            if !val.is_finite() {
                return Screened::Fallback { verified };
            }
            l2 = l2.max(val);
            Some(u_seed)
        } else {
            None
        };

        scratch.stage1.clear();
        for v in 0..self.vocab {
            let hi = scratch.upper[v];
            // Use the same rounded subtraction as the final strict comparison.
            // Rounding a precomputed "best - threshold" cutoff can miss a boundary tie.
            if hi <= l2 || (digit_only && best_val - hi >= crate::runner::LOW_DIGIT_MARGIN) {
                continue;
            }
            let v_u32 = v as u32;
            if v_u32 == best_token
                || seed1.is_some_and(|(r, _)| r == v_u32)
                || seeded_extra == Some(v_u32)
                || scratch.candidates.binary_search(&v_u32).is_ok()
            {
                continue;
            }
            scratch.stage1.push(v_u32);
            if scratch.stage1.len() == STAGE1_LIMIT
                && !self.flush_margin_stage1(
                    isa,
                    x,
                    weights,
                    dot,
                    scratch,
                    &mut verified,
                    &mut l2,
                    digit_only.then_some(best_val),
                )
            {
                return Screened::Fallback { verified };
            }
        }
        if !self.flush_margin_stage1(
            isa,
            x,
            weights,
            dot,
            scratch,
            &mut verified,
            &mut l2,
            digit_only.then_some(best_val),
        ) {
            return Screened::Fallback { verified };
        }
        Screened::Token {
            token: best_token,
            verified,
            margin: Some(if digit_only {
                (best_val - l2).clamp(0.0, crate::runner::LOW_DIGIT_MARGIN)
            } else {
                (best_val - l2).max(0.0)
            }),
        }
    }

    /// [`ScreenedHead::select`] for `rows` inputs (`xs` is `rows x dim`),
    /// reading each compact screen row once for all of them; `out[r]` matches
    /// single-row `select` bitwise.
    /// Each row can request an exact margin, a capped digit margin, or just the winner.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_rows(
        &self,
        xs: &[f32],
        rows: usize,
        probe_mask: impl Into<Probes>,
        weights: HeadWeights<'_>,
        simd: crate::kernels::Simd,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        for s in scratch.iter_mut().take(rows) {
            s.refined = 0;
            s.survivors = 0;
        }
        let isa = VectorIsa::for_simd(simd);
        if isa.is_none() {
            assert!(rows <= MAX_ROWS && rows <= out.len());
            assert_eq!(xs.len(), rows * self.dim, "screened head input shape");
            assert_eq!(weights.len(), self.vocab * self.dim, "screened head weights shape");
            out[..rows].fill(Screened::Fallback { verified: 0 });
            return;
        }
        self.select_rows_isa(xs, rows, probe_mask, weights, isa, dot, scratch, out);
    }

    /// [`ScreenedHead::select_rows`] on a given backend, including the portable oracle in tests.
    #[allow(clippy::too_many_arguments)]
    fn select_rows_isa(
        &self,
        xs: &[f32],
        rows: usize,
        probe_mask: impl Into<Probes>,
        weights: HeadWeights<'_>,
        isa: Option<VectorIsa>,
        dot: Dot,
        scratch: &mut [HeadScratch],
        out: &mut [Screened],
    ) {
        let dim = self.dim;
        assert!(rows <= MAX_ROWS && rows <= scratch.len() && rows <= out.len());
        assert_eq!(xs.len(), rows * dim, "screened head input shape");
        assert_eq!(weights.len(), self.vocab * dim, "screened head weights shape");
        let Some(compact) = self.compact_or_init(weights) else {
            out[..rows].fill(Screened::Fallback { verified: 0 });
            return;
        };
        let mut live = [0_usize; MAX_ROWS];
        let mut n = 0;
        for r in 0..rows {
            out[r] = Screened::Fallback { verified: 0 };
            if self.prepare_with_compact(&xs[r * dim..(r + 1) * dim], compact, &mut scratch[r]) {
                live[n] = r;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        let stride = compact_row_stride(dim);
        let vocab = self.vocab;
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
        let tops: [crate::team::SharedMut<BlockTopQ>; MAX_ROWS] = std::array::from_fn(|i| {
            if i < n {
                crate::team::SharedMut::new(&mut scratch[live[i]].top_q)
            } else {
                crate::team::SharedMut::dangling()
            }
        });
        {
            let x_perms: [&[f32]; MAX_ROWS] = std::array::from_fn(|i| scratch[live[i.min(n - 1)]].x_perm.as_slice());
            let group_sums: [&[f32]; MAX_ROWS] =
                std::array::from_fn(|i| scratch[live[i.min(n - 1)]].x_group_sums.as_slice());
            let hi_l2: [f32; MAX_ROWS] = std::array::from_fn(|i| scratch[live[i.min(n - 1)]].x_hi_l2);
            let lo_l2: [f32; MAX_ROWS] = std::array::from_fn(|i| scratch[live[i.min(n - 1)]].x_lo_l2);
            let eta: [f32; MAX_ROWS] = std::array::from_fn(|i| scratch[live[i.min(n - 1)]].x_eta);
            let inputs = CompactInputs {
                xs: &x_perms[..n],
                group_sums: &group_sums[..n],
                hi_l2: &hi_l2[..n],
                lo_l2: &lo_l2[..n],
                eta: &eta[..n],
            };
            crate::team::for_each(vocab.div_ceil(BLOCK), |block| {
                let start = block * BLOCK;
                let len = BLOCK.min(vocab - start);
                let data = &compact.data[start * stride..(start + len) * stride];
                let meta = &compact.meta[start..start + len];
                // SAFETY: each task owns one disjoint block of every live input's rows;
                // slots `>= n` stay empty and never alias.
                let mut upper: [&mut [f32]; MAX_ROWS] = std::array::from_fn(|i| {
                    if i < n {
                        unsafe { uppers[i].slice(start, len) }
                    } else {
                        &mut []
                    }
                });
                let (lower, top_q) = screen_compact_block_dispatch(isa, &inputs, data, meta, start, &mut upper[..n]);
                for i in 0..n {
                    // SAFETY: one summary slot per (input, block).
                    unsafe {
                        lowers[i].slice(block, 1)[0] = lower[i];
                        tops[i].slice(block, 1)[0] = top_q[i];
                    }
                }
            });
        }
        let probes = probe_mask.into();
        for &r in &live[..n] {
            let probe = probes.get(r);
            out[r] = self.finish(&xs[r * dim..(r + 1) * dim], weights, isa, dot, &mut scratch[r], probe);
        }
    }
}
