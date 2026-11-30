//! A trained draft head for speculative decoding (EAGLE-3 style, text only).
//!
//! The head reads the target's hidden states after three layers at each
//! verified position and predicts the tokens that follow, one small decoder
//! block per drafted token (`research/draft-head/train/eagle3.py`):
//!
//! ```text
//! base i : hidden = fc([rms(f_a), rms(f_b), rms(f_c)])   f_* = target layers at the
//!          position whose output is y_i; key/value of (hidden, y_i) at position i
//! step j : a = [rms(emb(token)), rms(hidden)]            token = y_i, then the drafts
//!          h = hidden + O(Attn(a))                       over bases <= i and this chain
//!          h = h + W2(relu(g)^2 * u)  with (g, u) = W13(rms(h))
//!          logits = Head(rms_w(h))  over the draft vocabulary; hidden <- h
//! ```
//!
//! Drafting stops at the first token whose probability is below the
//! confidence threshold (EAGLE-2's observation that draft confidence tracks
//! acceptance), or, with `path_gate`, once the product of the chain's
//! probabilities is. Weights are int8 with one scale per 64 inputs and run on
//! the same kernels as the model's decode projections; the vocabulary head
//! may be low rank (`head_down`/`head_up`). The keys and values of verified
//! positions are int8 with one scale per 64-value row, group-major, so each
//! of the eight attention tasks streams contiguous memory (a target step
//! evicts the drafter from cache, so bytes decide a draft step's cost); a
//! window can limit attention to the newest positions. Drafts only affect
//! speed: the model verifies every drafted token.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};

use crate::{
    config::DraftKv,
    kernels::{self, Simd},
    quant::linear::{QuantLinear, Scratch},
};

const DIM: usize = 768;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const FFN: usize = 2304;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const QKV: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
const FORMAT: &str = "falcon-ocr-draft-head-v1";
const FORMAT_V2: &str = "falcon-ocr-draft-head-v2";
const PACKED_FORMAT: &str = "falcon-ocr-draft-head-w4g32-v1";
const PACKED_FORMAT_V2: &str = "falcon-ocr-draft-head-w4g32-v2";
const GROUP: usize = 64;
/// Maximum nodes in a speculative draft tree (root + up to 7 drafted tokens).
pub(crate) const MAX_TREE: usize = crate::head_screen::MAX_ROWS;
/// Candidate tokens considered per expanded node when building a draft tree.
const TREE_TOP_K: usize = 3;

/// A speculative draft tree rooted at node 0 (the newest verified token).
/// Drafted tokens occupy `1..len` in topological order (`parent[r] < r`).
#[derive(Clone, Debug, Default)]
pub(crate) struct DraftTree {
    /// Total nodes including root (`0` when no draft tree was proposed).
    pub(crate) len: usize,
    /// Token IDs (`tokens[0]` is filled by the caller with the verified token).
    pub(crate) tokens: [u32; MAX_TREE],
    /// Parent index (`parent[0] = 0`, `parent[r] < r` for `r > 0`).
    pub(crate) parent: [u8; MAX_TREE],
    /// Depth from root (`depth[0] = 0`, `depth[r] = depth[parent[r]] + 1`).
    pub(crate) depth: [u8; MAX_TREE],
    /// Ancestor bitmask (`mask[0] = 1`, `mask[r] = mask[parent[r]] | (1 << r)`).
    pub(crate) mask: [u8; MAX_TREE],
}

impl DraftTree {
    /// Resets the tree to empty (no drafted tokens).
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }
    /// Number of drafted tokens in the tree (excluding root node 0).
    pub(crate) fn drafted(&self) -> usize {
        self.len.saturating_sub(1)
    }
}

/// The loaded head (shared by every page of a runner).
pub(crate) struct DraftHead {
    layers: Vec<usize>,
    fc: QuantLinear,
    qkv: QuantLinear,
    o: QuantLinear,
    w13: QuantLinear,
    w2: QuantLinear,
    head: Head,
    norm: Vec<f32>,
    vocab: Vec<u32>,
    /// Rotary inverse frequencies for the 32 rotated pairs of a 64-wide head.
    inv_freq: [f32; HEAD_DIM / 2],
}

/// How a page's head drafts (`RunnerConfig::draft_confidence`, `Tuning`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftOptions {
    /// Keep drafting while the top token's probability is at least this.
    pub(crate) confidence: f32,
    /// After consecutive attempts that drafted nothing, skip the next 1, 2,
    /// 4, ... (at most this many) tokens; 0 tries at every token.
    pub(crate) backoff: usize,
    /// Attend to at most this many newest verified positions (0: all).
    pub(crate) window: usize,
    /// Storage of the verified keys and values.
    pub(crate) kv: DraftKv,
    /// Stop when the product of the chain's probabilities (EAGLE-2's path
    /// probability) falls below `confidence`, rather than one token's.
    pub(crate) path_gate: bool,
}

/// The vocabulary projection: dense, or low rank (`up(down(x))`, written by
/// `lowrank_head.py`).
enum Head {
    Dense(QuantLinear),
    Factored {
        down: QuantLinear,
        up: QuantLinear,
        rank: usize,
    },
}

impl Head {
    fn logits(
        &self,
        x: &[f32],
        low: &mut Vec<f32>,
        logits: &mut [f32],
        scratch: &mut Scratch,
        simd: Simd,
    ) -> Result<()> {
        self.logits_rows(x, 1, low, logits, scratch, simd)
    }

    fn logits_rows(
        &self,
        x: &[f32],
        rows: usize,
        low: &mut Vec<f32>,
        logits: &mut [f32],
        scratch: &mut Scratch,
        simd: Simd,
    ) -> Result<()> {
        match self {
            Self::Dense(w) => w.linear(x, rows, logits, scratch, simd),
            Self::Factored { down, up, rank } => {
                low.resize(rows * *rank, 0.0);
                down.linear(x, rows, low, scratch, simd)?;
                up.linear(low, rows, logits, scratch, simd)
            }
        }
    }
}

/// The index of the largest logit and its softmax probability.
#[cfg(test)]
fn top_probability(logits: &[f32], simd: Simd) -> (usize, f32) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let best = logits.iter().position(|&x| x == max).unwrap_or(0);
    (best, exp_sum_kernel(simd)(logits, max).recip())
}

/// Up to `K` largest-logit entries and their softmax probabilities, in
/// descending order. Returns `count = 0` when any logit is nonfinite.
fn top_k_probabilities<const K: usize>(logits: &[f32], simd: Simd) -> ([(usize, f32); K], usize) {
    let mut top = [(0_usize, f32::NEG_INFINITY); K];
    let mut count = 0_usize;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return ([(0, 0.0); K], 0);
        }
        if count < K || val > top[K - 1].1 {
            let mut pos = count.min(K - 1);
            if count < K {
                count += 1;
            }
            while pos > 0 && val > top[pos - 1].1 {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (idx, val);
        }
    }
    if count == 0 {
        return ([(0, 0.0); K], 0);
    }
    let max = top[0].1;
    let inv_sum = exp_sum_kernel(simd)(logits, max).recip();
    if !inv_sum.is_finite() || inv_sum <= 0.0 {
        return ([(0, 0.0); K], 0);
    }
    let mut out = [(0_usize, 0.0_f32); K];
    for i in 0..count {
        out[i] = (top[i].0, (top[i].1 - max).exp() * inv_sum);
    }
    (out, count)
}

type ExpSum = fn(&[f32], f32) -> f32;

fn exp_sum_kernel(simd: Simd) -> ExpSum {
    match simd.resolved() {
        // SAFETY: `resolved` returns Avx2 only when AVX2 and FMA are available.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => |x, shift| unsafe { exp_sum_avx2(x, shift) },
        // SAFETY: NEON is baseline on aarch64.
        #[cfg(target_arch = "aarch64")]
        Simd::Neon => |x, shift| unsafe { exp_sum::<crate::simd::Neon>(x, shift) },
        // SAFETY: the portable backend needs no CPU features.
        _ => |x, shift| unsafe { exp_sum::<crate::simd::Portable>(x, shift) },
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(x: &[f32], shift: f32) -> f32 {
    unsafe { exp_sum::<crate::simd::Avx2Fast>(x, shift) }
}

/// `sum(exp(x[i] - shift))` with the polynomial exp.
#[inline(always)]
unsafe fn exp_sum<S: crate::simd::Simd>(x: &[f32], shift: f32) -> f32 {
    // SAFETY: loads stay inside `x`; the caller guarantees the backend.
    unsafe {
        let s = S::splat(shift);
        let mut acc = S::zero();
        let mut chunks = x.chunks_exact(8);
        for chunk in &mut chunks {
            acc = S::add(acc, S::exp_fast(S::sub(S::load(chunk.as_ptr()), s)));
        }
        S::sum(acc)
            + chunks
                .remainder()
                .iter()
                .map(|&v| crate::simd::exp_poly(v - shift))
                .sum::<f32>()
    }
}

/// One page's draft cache: the key/value of every verified position, and
/// the fused hidden state, token and query of the newest one (the first draft
/// step's query is exactly that one, so it is kept rather than recomputed).
pub(crate) struct DraftState {
    options: DraftOptions,
    kv: Kv,
    len: usize,
    hidden: Vec<f32>,
    token: u32,
    query: Vec<f32>,
    /// Consecutive attempts that drafted nothing, and tokens left to skip.
    failures: u32,
    skip: usize,
    scratch: Scratch,
    buf: Buffers,
}

/// The key and value of every verified position.
enum Kv {
    /// FP32 rows `[position][512]`.
    F32 { keys: Vec<f32>, values: Vec<f32> },
    /// Int8 codes with one scale per 64-value row, KV-group-major (group g's
    /// row t is `keys[g][64 t..]`): a quarter of the FP32 bytes, and each
    /// group's attention task streams contiguous memory.
    Q8(Box<Q8Kv>),
}

#[derive(Default)]
struct Q8Kv {
    keys: [Vec<i8>; KV_HEADS],
    key_scales: [Vec<f32>; KV_HEADS],
    values: [Vec<i8>; KV_HEADS],
    value_scales: [Vec<f32>; KV_HEADS],
}

impl Kv {
    /// Append one position's key and value (`512` each).
    fn push(&mut self, key: &[f32], value: &[f32]) {
        match self {
            Self::F32 { keys, values } => {
                keys.extend_from_slice(key);
                values.extend_from_slice(value);
            }
            Self::Q8(q) => {
                for g in 0..KV_HEADS {
                    let at = g * HEAD_DIM..(g + 1) * HEAD_DIM;
                    quantize_row(&key[at.clone()], &mut q.keys[g], &mut q.key_scales[g]);
                    quantize_row(&value[at], &mut q.values[g], &mut q.value_scales[g]);
                }
            }
        }
    }
}

/// Append `x` as int8 codes with one absmax scale (`x ~ code * scale`).
fn quantize_row(x: &[f32], codes: &mut Vec<i8>, scales: &mut Vec<f32>) {
    let max = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
    codes.extend(x.iter().map(|&v| (v * inverse).round().clamp(-127.0, 127.0) as i8));
    scales.push(max / 127.0);
}

impl DraftState {
    /// Start an empty page cache with the configured KV representation.
    pub(crate) fn new(options: DraftOptions) -> Self {
        Self {
            options,
            kv: match options.kv {
                DraftKv::F32 => Kv::F32 {
                    keys: Vec::new(),
                    values: Vec::new(),
                },
                DraftKv::Q8 => Kv::Q8(Box::default()),
            },
            len: 0,
            hidden: vec![0.0; DIM],
            token: 0,
            query: vec![0.0; HEADS * HEAD_DIM],
            failures: 0,
            skip: 0,
            scratch: Scratch::default(),
            buf: Buffers::default(),
        }
    }

    /// Consumes one backoff skip when active and reports whether this state
    /// has verified positions and is ready to draft on this step.
    pub(crate) fn ready_to_draft(&mut self) -> bool {
        if self.len == 0 {
            return false;
        }
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }
}

#[derive(Default)]
struct Buffers {
    fused_in: Vec<f32>,
    a: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    h: Vec<f32>,
    chain_hidden: Vec<f32>,
    projected: Vec<f32>,
    normed: Vec<f32>,
    gated: Vec<f32>,
    logits: Vec<f32>,
    low: Vec<f32>,
    chain_keys: Vec<f32>,
    chain_values: Vec<f32>,
    tree_hidden: Vec<f32>,
    tree_keys: Vec<f32>,
    tree_values: Vec<f32>,
    scores: Vec<f32>,
}

/// Reusable scratch buffers for multi-page batched [`DraftHead`] updates and
/// root-step drafting across continuous-batching rows.
#[derive(Default)]
pub(crate) struct BatchDraftScratch {
    scratch: Scratch,
    buf: Buffers,
}

fn tensor_f32(tensors: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = tensors
        .tensor(name)
        .with_context(|| format!("draft head tensor {name}"))?;
    ensure!(
        t.dtype() == Dtype::F32 && t.shape() == shape,
        "draft head {name}: {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    Ok(t.data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn quantized(tensors: &SafeTensors<'_>, name: &str, out_dim: usize, in_dim: usize) -> Result<QuantLinear> {
    let w = tensor_f32(tensors, name, &[out_dim, in_dim])?;
    if in_dim.is_multiple_of(32) {
        QuantLinear::quantize_w4g32_asym(&w, out_dim, in_dim).map_err(|e| anyhow::anyhow!("draft head {name}: {e}"))
    } else {
        QuantLinear::quantize(&w, out_dim, in_dim, GROUP).map_err(|e| anyhow::anyhow!("draft head {name}: {e}"))
    }
}

fn rms(src: &[f32], dst: &mut [f32]) {
    kernels::rms_norm(src, dst, src.len(), f32::EPSILON, None);
}

impl DraftHead {
    /// Load an exported head (`export_head.py`).
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading draft head {}", path.display()))?;
        ensure!(bytes.len() >= 8, "short draft head file");
        let len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
        let end = 8usize.checked_add(len).context("draft head header overflow")?;
        ensure!(end <= bytes.len(), "draft head header out of bounds");
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..end])?;
        let meta = |key: &str| header["__metadata__"][key].as_str();
        let packed = match meta("format") {
            Some(FORMAT | FORMAT_V2) => false,
            Some(PACKED_FORMAT | PACKED_FORMAT_V2) => true,
            other => anyhow::bail!("unsupported draft head format {other:?} in {}", path.display()),
        };
        ensure!(
            meta("image") == Some("false"),
            "only text-only draft heads are supported"
        );
        ensure!(
            matches!(meta("num_layers"), None | Some("1")),
            "only single-layer draft heads are supported"
        );
        ensure!(
            matches!(meta("vis_mode"), None | Some("none")),
            "visual-context draft heads are not supported by this loader"
        );
        let layers: Vec<usize> = meta("layers")
            .context("draft head layers missing")?
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        ensure!(!layers.is_empty(), "draft head needs at least one feature layer");
        let n_feat = layers.len();
        let tensors = SafeTensors::deserialize(&bytes)?;
        let matrix = |name: &str, rows, cols| {
            if packed {
                crate::model::packed_w4_matrix(&tensors, name, (rows, cols))
            } else {
                quantized(&tensors, name, rows, cols)
            }
        };
        let block_matrix = |name: &str, rows, cols| {
            let b0 = format!("blocks.0.{name}");
            let probe = if packed {
                format!("{}.qweight", b0.strip_suffix(".weight").unwrap_or(&b0))
            } else {
                b0.clone()
            };
            if tensors.tensor(&probe).is_ok() {
                matrix(&b0, rows, cols)
            } else {
                matrix(name, rows, cols)
            }
        };
        let vocab_view = tensors.tensor("vocab_ids")?;
        ensure!(vocab_view.dtype() == Dtype::I32, "draft vocab must be int32");
        ensure!(vocab_view.shape().len() == 1, "draft vocab must be 1D");
        let vocab: Vec<u32> = vocab_view
            .data()
            .chunks_exact(4)
            .map(|b| {
                let id = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                u32::try_from(id).context("draft vocab id must be non-negative")
            })
            .collect::<Result<_>>()?;
        ensure!(!vocab.is_empty(), "draft vocab must be non-empty");
        let v = vocab.len();
        let theta = 10000_f32;
        Ok(Self {
            layers,
            fc: matrix("fc.weight", DIM, n_feat * DIM)?,
            qkv: block_matrix("qkv.weight", QKV, 2 * DIM)?,
            o: block_matrix("o.weight", DIM, HEADS * HEAD_DIM)?,
            w13: block_matrix("w13.weight", 2 * FFN, DIM)?,
            w2: block_matrix("w2.weight", DIM, FFN)?,
            head: match tensors.tensor(if packed {
                "head_down.qweight"
            } else {
                "head_down.weight"
            }) {
                Ok(down) => {
                    let rank = down.shape().first().copied().unwrap_or(0);
                    ensure!(
                        rank > 0 && rank % GROUP == 0,
                        "draft head rank {rank} is not a multiple of {GROUP}"
                    );
                    Head::Factored {
                        down: matrix("head_down.weight", rank, DIM)?,
                        up: matrix("head_up.weight", v, rank)?,
                        rank,
                    }
                }
                Err(_) => Head::Dense(matrix("head.weight", v, DIM)?),
            },
            norm: tensor_f32(&tensors, "norm.weight", &[DIM])?,
            vocab,
            inv_freq: std::array::from_fn(|i| theta.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        })
    }

    /// Validate that this draft head's dimensions, feature layers, and
    /// vocabulary IDs fit the target `config`.
    pub(crate) fn check_model(&self, config: &crate::config::ModelConfig) -> Result<()> {
        ensure!(
            config.dim == DIM,
            "draft head dim ({DIM}) does not match target model dim ({})",
            config.dim
        );
        for &layer in &self.layers {
            ensure!(
                layer < config.n_layers,
                "draft head feature layer {layer} out of range for model with {} layers",
                config.n_layers
            );
        }
        for &id in &self.vocab {
            ensure!(
                (id as usize) < config.vocab_size,
                "draft head vocab id {id} outside target vocab size {}",
                config.vocab_size
            );
        }
        Ok(())
    }

    /// The target layers whose outputs the head reads (0-based).
    pub(crate) fn layers(&self) -> &[usize] {
        &self.layers
    }

    /// Precompute the 32 `(sin, cos)` rotary pairs for position `pos`.
    fn rope_factors(&self, pos: usize) -> [(f32, f32); HEAD_DIM / 2] {
        let p = pos as f32;
        std::array::from_fn(|i| (p * self.inv_freq[i]).sin_cos())
    }

    /// Rotate one 64-wide head using precomputed `(sin, cos)` factors (first half with second half).
    fn apply_rope(x: &mut [f32], factors: &[(f32, f32); HEAD_DIM / 2]) {
        let half = HEAD_DIM / 2;
        for (i, &(sin, cos)) in factors.iter().enumerate() {
            let (x1, x2) = (x[i], x[i + half]);
            x[i] = x1 * cos - x2 * sin;
            x[i + half] = x1 * sin + x2 * cos;
        }
    }

    /// QKV of `rows` (`hidden` row r with `embedding(r)`, at position
    /// `pos + r`) into `buf.qkv`, with per-head norms on queries and keys and
    /// rotary positions applied. Several rows share one weight pass.
    fn qkv<'e>(
        &self,
        st: &mut DraftState,
        rows: usize,
        hidden: &[f32],
        embedding: impl Fn(usize) -> &'e [f32],
        pos: usize,
        simd: Simd,
    ) -> Result<()> {
        let b = &mut st.buf;
        b.a.resize(rows * 2 * DIM, 0.0);
        for r in 0..rows {
            let a = &mut b.a[r * 2 * DIM..(r + 1) * 2 * DIM];
            rms(embedding(r), &mut a[..DIM]);
            rms(&hidden[r * DIM..(r + 1) * DIM], &mut a[DIM..]);
        }
        b.qkv.resize(rows * QKV, 0.0);
        self.qkv.linear(&b.a, rows, &mut b.qkv, &mut st.scratch, simd)?;
        let mut head = [0.0_f32; HEAD_DIM];
        for r in 0..rows {
            let factors = self.rope_factors(pos + r);
            for h in 0..HEADS + KV_HEADS {
                let x = &mut b.qkv[r * QKV + h * HEAD_DIM..r * QKV + (h + 1) * HEAD_DIM];
                rms(x, &mut head);
                x.copy_from_slice(&head);
                Self::apply_rope(x, &factors);
            }
        }
        Ok(())
    }

    /// Record verified positions in order: `features(r)` are the target's
    /// three layers (`3 * 768`) at the position whose output is `tokens[r]`,
    /// `embedding(t)` a token's input embedding. One weight pass for all
    /// rows (a verify step yields up to eight).
    pub(crate) fn push_rows<'f, 'e>(
        &self,
        st: &mut DraftState,
        tokens: &[u32],
        features: impl Fn(usize) -> &'f [f32],
        embedding: impl Fn(u32) -> &'e [f32],
        simd: Simd,
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let n_feat = self.layers.len();
        st.buf.fused_in.resize(rows * n_feat * DIM, 0.0);
        for r in 0..rows {
            let f = features(r);
            ensure!(f.len() == n_feat * DIM, "draft head feature shape");
            for l in 0..n_feat {
                let at = (r * n_feat + l) * DIM;
                rms(&f[l * DIM..(l + 1) * DIM], &mut st.buf.fused_in[at..at + DIM]);
            }
        }
        let mut hidden = std::mem::take(&mut st.buf.h);
        hidden.resize(rows * DIM, 0.0);
        self.fc
            .linear(&st.buf.fused_in, rows, &mut hidden, &mut st.scratch, simd)?;
        let pos = st.len;
        self.qkv(st, rows, &hidden, |r| embedding(tokens[r]), pos, simd)?;
        let k = HEADS * HEAD_DIM;
        for r in 0..rows {
            let row = &st.buf.qkv[r * QKV + k..][..2 * KV_WIDTH];
            st.kv.push(&row[..KV_WIDTH], &row[KV_WIDTH..]);
        }
        let last = rows - 1;
        st.query.copy_from_slice(&st.buf.qkv[last * QKV..last * QKV + k]);
        st.hidden.copy_from_slice(&hidden[last * DIM..(last + 1) * DIM]);
        st.buf.h = hidden;
        st.token = tokens[last];
        st.len += rows;
        Ok(())
    }

    /// Up to `limit` tokens after the newest verified position, each drafted
    /// only while its probability is at least `options.confidence` (`out` is
    /// cleared first). `embed` gives a token's input embedding. With
    /// `options.backoff > 0`, consecutive attempts that draft nothing make
    /// the next 1, 2, 4, ... (at most `backoff`) calls skip the attempt.
    #[cfg(test)]
    pub(crate) fn draft<'e>(
        &self,
        st: &mut DraftState,
        limit: usize,
        embed: impl Fn(u32) -> &'e [f32],
        out: &mut Vec<u32>,
        simd: Simd,
    ) -> Result<()> {
        out.clear();
        if st.len == 0 || limit == 0 {
            return Ok(());
        }
        if st.skip > 0 {
            st.skip -= 1;
            return Ok(());
        }
        self.draft_chain(st, limit, embed, out, simd)?;
        let backoff = st.options.backoff;
        if out.is_empty() {
            st.failures += 1;
            if backoff > 0 {
                st.skip = (1_usize << (st.failures - 1).min(16)).min(backoff);
            }
        } else {
            st.failures = 0;
        }
        Ok(())
    }

    #[cfg(test)]
    fn draft_chain<'e>(
        &self,
        st: &mut DraftState,
        limit: usize,
        embed: impl Fn(u32) -> &'e [f32],
        out: &mut Vec<u32>,
        simd: Simd,
    ) -> Result<()> {
        let base = st.len - 1;
        let (confidence, path_gate) = (st.options.confidence, st.options.path_gate);
        let mut path = 1.0_f32;
        let mut hidden = std::mem::take(&mut st.buf.chain_hidden);
        hidden.clear();
        hidden.extend_from_slice(&st.hidden);
        let mut token = st.token;
        st.buf.chain_keys.clear();
        st.buf.chain_values.clear();
        for j in 1..=limit {
            let pos = base + j - 1;
            let k = HEADS * HEAD_DIM;
            if j == 1 {
                // The newest verified position's own query.
                st.buf.qkv.resize(QKV, 0.0);
                st.buf.qkv[..k].copy_from_slice(&st.query);
            } else {
                self.qkv(st, 1, &hidden, |_| embed(token), pos, simd)?;
            }
            if j > 1 {
                let (keys, values) = (&mut st.buf.chain_keys, &mut st.buf.chain_values);
                keys.extend_from_slice(&st.buf.qkv[k..k + KV_WIDTH]);
                values.extend_from_slice(&st.buf.qkv[k + KV_WIDTH..k + 2 * KV_WIDTH]);
            }
            attend(st, base + 1, simd);
            // h = hidden + O(attn); h += W2(gate(W13(rms(h)))).
            let b = &mut st.buf;
            b.projected.resize(DIM, 0.0);
            self.o.linear(&b.attn, 1, &mut b.projected, &mut st.scratch, simd)?;
            b.h.clear();
            b.h.extend(hidden.iter().zip(&b.projected).map(|(x, y)| x + y));
            b.normed.resize(DIM, 0.0);
            rms(&b.h, &mut b.normed);
            b.gated.resize(FFN, 0.0);
            let fused = self.w13.linear_glu(&b.normed, 1, &mut b.gated, &mut st.scratch, simd)?;
            debug_assert!(fused, "1-row W13 GLU always uses the fused path");
            self.w2.linear(&b.gated, 1, &mut b.projected, &mut st.scratch, simd)?;
            for (x, y) in b.h.iter_mut().zip(&b.projected) {
                *x += y;
            }
            kernels::rms_norm(&b.h, &mut b.normed, DIM, 1e-5, Some(&self.norm));
            b.logits.resize(self.vocab.len(), 0.0);
            self.head
                .logits(&b.normed, &mut b.low, &mut b.logits, &mut st.scratch, simd)?;
            let (best, p) = top_probability(&b.logits, simd);
            path *= p;
            let score = if path_gate { path } else { p };
            if !score.is_finite() || score < confidence {
                break;
            }
            token = self.vocab[best];
            out.push(token);
            std::mem::swap(&mut hidden, &mut b.h);
        }
        st.buf.chain_hidden = hidden;
        Ok(())
    }

    /// EAGLE-2 best-first draft tree of up to `max_nodes` drafted tokens and
    /// depth at most `max_depth` after the newest verified position. Every
    /// node's path probability is at least `node_floor`, and a tree is emitted
    /// only when its expected accepted tokens (`sum path_prob`) reaches
    /// `options.confidence`.
    pub(crate) fn draft_tree<'e>(
        &self,
        st: &mut DraftState,
        max_nodes: usize,
        max_depth: usize,
        embed: impl Fn(u32) -> &'e [f32],
        out: &mut DraftTree,
        simd: Simd,
    ) -> Result<()> {
        out.clear();
        let max_nodes = max_nodes.min(MAX_TREE - 1);
        let max_depth = max_depth.min(max_nodes);
        if st.len == 0 || max_nodes == 0 || max_depth == 0 {
            return Ok(());
        }
        if st.skip > 0 {
            st.skip -= 1;
            return Ok(());
        }
        self.draft_tree_inner(st, max_nodes, max_depth, embed, out, simd)?;
        let backoff = st.options.backoff;
        if out.drafted() == 0 {
            st.failures += 1;
            if backoff > 0 {
                st.skip = (1_usize << (st.failures - 1).min(16)).min(backoff);
            }
        } else {
            st.failures = 0;
        }
        Ok(())
    }

    /// Runs the transformer block + vocabulary head on the current `buf.attn`
    /// and `parent_hidden`, writing the next hidden state into `buf.h` and
    /// vocabulary logits into `buf.logits`.
    fn block_and_logits(&self, st: &mut DraftState, parent_hidden: &[f32], simd: Simd) -> Result<()> {
        let b = &mut st.buf;
        b.projected.resize(DIM, 0.0);
        self.o.linear(&b.attn, 1, &mut b.projected, &mut st.scratch, simd)?;
        b.h.clear();
        b.h.extend(parent_hidden.iter().zip(&b.projected).map(|(x, y)| x + y));
        b.normed.resize(DIM, 0.0);
        rms(&b.h, &mut b.normed);
        b.gated.resize(FFN, 0.0);
        let fused = self.w13.linear_glu(&b.normed, 1, &mut b.gated, &mut st.scratch, simd)?;
        debug_assert!(fused, "1-row W13 GLU always uses the fused path");
        self.w2.linear(&b.gated, 1, &mut b.projected, &mut st.scratch, simd)?;
        for (x, y) in b.h.iter_mut().zip(&b.projected) {
            *x += y;
        }
        kernels::rms_norm(&b.h, &mut b.normed, DIM, 1e-5, Some(&self.norm));
        b.logits.resize(self.vocab.len(), 0.0);
        self.head
            .logits(&b.normed, &mut b.low, &mut b.logits, &mut st.scratch, simd)
    }

    fn draft_tree_inner<'e>(
        &self,
        st: &mut DraftState,
        max_nodes: usize,
        max_depth: usize,
        embed: impl Fn(u32) -> &'e [f32],
        out: &mut DraftTree,
        simd: Simd,
    ) -> Result<()> {
        let base = st.len - 1;
        let confidence = st.options.confidence;
        let (node_floor, expand_floor) = if confidence >= 1.0 {
            (1.0, 1.0)
        } else if st.options.path_gate {
            (confidence, confidence)
        } else {
            // Nodes above `node_floor` are worth verifying as leaves (zero extra
            // draft-head steps); only nodes above `expand_floor` pay another
            // draft-head expansion step.
            (confidence * 0.50, confidence * 0.70)
        };
        let k = HEADS * HEAD_DIM;

        let mut tree_hidden = std::mem::take(&mut st.buf.tree_hidden);
        tree_hidden.resize(MAX_TREE * DIM, 0.0);
        let mut tree_keys = std::mem::take(&mut st.buf.tree_keys);
        tree_keys.resize(MAX_TREE * KV_WIDTH, 0.0);
        let mut tree_values = std::mem::take(&mut st.buf.tree_values);
        tree_values.resize(MAX_TREE * KV_WIDTH, 0.0);

        // Root step (node 0): uses the cached query of the newest verified position.
        st.buf.qkv.resize(QKV, 0.0);
        st.buf.qkv[..k].copy_from_slice(&st.query);
        st.buf.chain_keys.clear();
        st.buf.chain_values.clear();
        attend(st, base + 1, simd);
        let mut root_in = std::mem::take(&mut st.buf.chain_hidden);
        root_in.clear();
        root_in.extend_from_slice(&st.hidden);
        let res = self.block_and_logits(st, &root_in, simd);
        st.buf.chain_hidden = root_in;
        res?;
        tree_hidden[..DIM].copy_from_slice(&st.buf.h);

        let (top, top_n) = top_k_probabilities::<TREE_TOP_K>(&st.buf.logits, simd);
        // (path_prob, parent, token, depth)
        let mut frontier = [(0.0_f32, 0_u8, 0_u32, 0_u8); MAX_TREE * TREE_TOP_K];
        let mut frontier_len = 0_usize;
        for &(idx, prob) in &top[..top_n] {
            if prob.is_finite() && prob >= node_floor {
                frontier[frontier_len] = (prob, 0, self.vocab[idx], 1);
                frontier_len += 1;
            }
        }
        if frontier_len == 0 {
            st.buf.tree_hidden = tree_hidden;
            st.buf.tree_keys = tree_keys;
            st.buf.tree_values = tree_values;
            return Ok(());
        }

        out.len = 1;
        out.parent[0] = 0;
        out.depth[0] = 0;
        out.mask[0] = 1;
        let mut expected_accepted = 0.0_f32;
        let max_len = 1 + max_nodes;

        while out.len < max_len && frontier_len > 0 {
            let mut best = 0;
            for i in 1..frontier_len {
                if frontier[i].0 > frontier[best].0 {
                    best = i;
                }
            }
            let (path_prob, parent, token, depth) = frontier[best];
            frontier_len -= 1;
            frontier[best] = frontier[frontier_len];

            let u = out.len;
            out.tokens[u] = token;
            out.parent[u] = parent;
            out.depth[u] = depth;
            out.mask[u] = out.mask[parent as usize] | (1_u8 << u);
            out.len += 1;
            expected_accepted += path_prob;

            if out.len >= max_len || (depth as usize) >= max_depth || path_prob < expand_floor {
                continue;
            }
            // Expand node `u`: compute its QKV at `base + depth`, store its KV
            // slot, attend over verified positions plus its ancestors (including
            // `u`), and enqueue its highest-probability children.
            let parent_h = &tree_hidden[parent as usize * DIM..(parent as usize + 1) * DIM];
            self.qkv(st, 1, parent_h, |_| embed(token), base + depth as usize, simd)?;
            let kv_at = u * KV_WIDTH..(u + 1) * KV_WIDTH;
            tree_keys[kv_at.clone()].copy_from_slice(&st.buf.qkv[k..k + KV_WIDTH]);
            tree_values[kv_at].copy_from_slice(&st.buf.qkv[k + KV_WIDTH..k + 2 * KV_WIDTH]);

            st.buf.chain_keys.clear();
            st.buf.chain_values.clear();
            let mut m = out.mask[u] & !1_u8;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                let at = a * KV_WIDTH..(a + 1) * KV_WIDTH;
                st.buf.chain_keys.extend_from_slice(&tree_keys[at.clone()]);
                st.buf.chain_values.extend_from_slice(&tree_values[at]);
            }
            attend(st, base + 1, simd);
            self.block_and_logits(st, parent_h, simd)?;
            tree_hidden[u * DIM..(u + 1) * DIM].copy_from_slice(&st.buf.h);

            let (children, child_n) = top_k_probabilities::<TREE_TOP_K>(&st.buf.logits, simd);
            for &(idx, p) in &children[..child_n] {
                let child_prob = path_prob * p;
                if child_prob.is_finite() && child_prob >= node_floor && frontier_len < frontier.len() {
                    frontier[frontier_len] = (child_prob, u as u8, self.vocab[idx], depth + 1);
                    frontier_len += 1;
                }
            }
        }

        st.buf.tree_hidden = tree_hidden;
        st.buf.tree_keys = tree_keys;
        st.buf.tree_values = tree_values;

        if out.len <= 1 || !expected_accepted.is_finite() || expected_accepted < confidence {
            out.clear();
        }
        Ok(())
    }

    /// Record verified positions across several pages in one `fc` + `qkv`
    /// weight pass: `tokens_per_page[p]` holds page `p`'s newly verified
    /// tokens, and `features(p, r)` returns the 3-layer target features for
    /// token `r` of page `p`.
    pub(crate) fn push_rows_batch<'f, 'e>(
        &self,
        states: &mut [&mut DraftState],
        tokens_per_page: &[&[u32]],
        features: impl Fn(usize, usize) -> &'f [f32],
        embedding: impl Fn(u32) -> &'e [f32],
        work: &mut BatchDraftScratch,
        simd: Simd,
    ) -> Result<()> {
        let pages = states.len();
        debug_assert_eq!(pages, tokens_per_page.len());
        let total_rows: usize = tokens_per_page.iter().map(|t| t.len()).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if pages == 1 {
            return self.push_rows(states[0], tokens_per_page[0], |r| features(0, r), embedding, simd);
        }
        let n_feat = self.layers.len();
        let b = &mut work.buf;
        b.fused_in.resize(total_rows * n_feat * DIM, 0.0);
        let mut flat_row = 0;
        for (p, tokens) in tokens_per_page.iter().enumerate() {
            for r in 0..tokens.len() {
                let f = features(p, r);
                ensure!(f.len() == n_feat * DIM, "draft head feature shape");
                for l in 0..n_feat {
                    let at = (flat_row * n_feat + l) * DIM;
                    rms(&f[l * DIM..(l + 1) * DIM], &mut b.fused_in[at..at + DIM]);
                }
                flat_row += 1;
            }
        }
        b.h.resize(total_rows * DIM, 0.0);
        self.fc
            .linear(&b.fused_in, total_rows, &mut b.h, &mut work.scratch, simd)?;
        b.a.resize(total_rows * 2 * DIM, 0.0);
        flat_row = 0;
        for tokens in tokens_per_page {
            for &tok in *tokens {
                let a = &mut b.a[flat_row * 2 * DIM..(flat_row + 1) * 2 * DIM];
                rms(embedding(tok), &mut a[..DIM]);
                rms(&b.h[flat_row * DIM..(flat_row + 1) * DIM], &mut a[DIM..]);
                flat_row += 1;
            }
        }
        b.qkv.resize(total_rows * QKV, 0.0);
        self.qkv.linear(&b.a, total_rows, &mut b.qkv, &mut work.scratch, simd)?;
        let k = HEADS * HEAD_DIM;
        let mut head = [0.0_f32; HEAD_DIM];
        flat_row = 0;
        for (p, tokens) in tokens_per_page.iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let st = &mut *states[p];
            let base_pos = st.len;
            for r in 0..tokens.len() {
                let factors = self.rope_factors(base_pos + r);
                for h_idx in 0..HEADS + KV_HEADS {
                    let x = &mut b.qkv[flat_row * QKV + h_idx * HEAD_DIM..flat_row * QKV + (h_idx + 1) * HEAD_DIM];
                    rms(x, &mut head);
                    x.copy_from_slice(&head);
                    Self::apply_rope(x, &factors);
                }
                let row_kv = &b.qkv[flat_row * QKV + k..][..2 * KV_WIDTH];
                st.kv.push(&row_kv[..KV_WIDTH], &row_kv[KV_WIDTH..]);
                flat_row += 1;
            }
            let last_flat = flat_row - 1;
            st.query.copy_from_slice(&b.qkv[last_flat * QKV..last_flat * QKV + k]);
            st.hidden.copy_from_slice(&b.h[last_flat * DIM..(last_flat + 1) * DIM]);
            st.token = *tokens.last().unwrap();
            st.len += tokens.len();
        }
        Ok(())
    }

    /// Evaluates the root draft step for `states` in one shared attention
    /// barrier and one multi-row weight pass (`O`, `W13 GLU`, `W2`, `Head`),
    /// leaving row `p`'s root hidden state in `work.buf.h[p * DIM..]` and root
    /// logits in `work.buf.logits[p * vocab_len..]`.
    pub(crate) fn draft_roots_batch(
        &self,
        states: &[&DraftState],
        work: &mut BatchDraftScratch,
        simd: Simd,
    ) -> Result<()> {
        let rows = states.len();
        if rows == 0 {
            return Ok(());
        }
        let b = &mut work.buf;
        attend_roots_batch(states, b, simd);
        b.projected.resize(rows * DIM, 0.0);
        self.o
            .linear(&b.attn, rows, &mut b.projected, &mut work.scratch, simd)?;
        b.h.resize(rows * DIM, 0.0);
        for (p, st) in states.iter().enumerate() {
            let at = p * DIM..(p + 1) * DIM;
            for ((dst, &x), &y) in b.h[at.clone()].iter_mut().zip(&st.hidden).zip(&b.projected[at]) {
                *dst = x + y;
            }
        }
        b.normed.resize(rows * DIM, 0.0);
        for p in 0..rows {
            let at = p * DIM..(p + 1) * DIM;
            rms(&b.h[at.clone()], &mut b.normed[at]);
        }
        b.gated.resize(rows * FFN, 0.0);
        let fused = self
            .w13
            .linear_glu(&b.normed, rows, &mut b.gated, &mut work.scratch, simd)?;
        debug_assert!(fused, "batch root W13 GLU uses fused path for <= 8 rows");
        self.w2
            .linear(&b.gated, rows, &mut b.projected, &mut work.scratch, simd)?;
        for (x, y) in b.h.iter_mut().zip(&b.projected) {
            *x += y;
        }
        kernels::rms_norm(&b.h, &mut b.normed, DIM, 1e-5, Some(&self.norm));
        b.logits.resize(rows * self.vocab.len(), 0.0);
        self.head
            .logits_rows(&b.normed, rows, &mut b.low, &mut b.logits, &mut work.scratch, simd)
    }

    /// Global cross-page best-first EAGLE-2 tree expansion across `states` (`1..=MAX_TREE` pages),
    /// allocating up to `global_budget` total draft nodes across all pages to the globally highest
    /// cumulative path probabilities from a prior [`DraftHead::draft_roots_batch`] call.
    ///
    /// Eliminates fixed per-page slot starvation at `batch_size >= 2` (e.g., when `batch = 4`
    /// and `MAX_ROWS = 8`, high-confidence pages automatically expand to depth 2..4 using slots
    /// that uncertain pages would otherwise leave unused or waste on low-probability proposals).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_trees_global_batch<'a, E>(
        &self,
        states: &mut [&mut DraftState],
        work: &mut BatchDraftScratch,
        max_nodes: &[usize],
        max_depth: &[usize],
        global_budget: usize,
        embed: E,
        trees: &mut [&mut DraftTree],
        simd: Simd,
    ) -> Result<()>
    where
        E: Fn(u32) -> &'a [f32],
    {
        let pages = states.len();
        ensure!(
            pages > 0
                && pages <= MAX_TREE
                && trees.len() == pages
                && max_nodes.len() == pages
                && max_depth.len() == pages,
            "global draft batch size mismatch"
        );
        for t in trees.iter_mut() {
            t.clear();
        }
        if global_budget == 0 {
            return Ok(());
        }

        // Per-page working buffers taken out of each DraftState and restored at the end.
        let mut bases = [0_usize; MAX_TREE];
        let mut node_floors = [1.0_f32; MAX_TREE];
        let mut expand_floors = [1.0_f32; MAX_TREE];
        let mut confidences = [1.0_f32; MAX_TREE];
        let mut page_max_len = [1_usize; MAX_TREE];
        let mut page_max_depth = [0_usize; MAX_TREE];
        let mut expected_accepted = [0.0_f32; MAX_TREE];
        let mut tree_hidden: [Vec<f32>; MAX_TREE] = Default::default();
        let mut tree_keys: [Vec<f32>; MAX_TREE] = Default::default();
        let mut tree_values: [Vec<f32>; MAX_TREE] = Default::default();

        // Global frontier entries: (path_prob, page_idx, parent_node, token, depth)
        let mut frontier = [(0.0_f32, 0_u8, 0_u8, 0_u32, 0_u8); MAX_TREE * MAX_TREE * TREE_TOP_K];
        let mut frontier_len = 0_usize;
        // Phase A: collect each page's top-1 root candidate so confident depth-1 roots
        // claim verifier slots FIRST with zero sequential DraftHead calls!
        let mut root_top1 = [(0.0_f32, 0_u8, 0_u32); MAX_TREE];
        let mut root_top1_len = 0_usize;
        let mut root_extra = [(0.0_f32, 0_u8, 0_u32); MAX_TREE * TREE_TOP_K];
        let mut root_extra_len = 0_usize;

        for p in 0..pages {
            let st = &mut *states[p];
            if st.len == 0 || max_nodes[p] == 0 || max_depth[p] == 0 {
                continue;
            }
            if st.skip > 0 {
                st.skip -= 1;
                continue;
            }
            bases[p] = st.len - 1;
            let conf = st.options.confidence;
            confidences[p] = conf;
            let (nf, ef) = if conf >= 1.0 {
                (1.0, 1.0)
            } else if st.options.path_gate {
                (conf, conf)
            } else {
                (conf * 0.50, conf * 0.70)
            };
            node_floors[p] = nf;
            expand_floors[p] = ef;
            let cap_nodes = max_nodes[p].min(MAX_TREE - 1).min(global_budget);
            page_max_len[p] = 1 + cap_nodes;
            page_max_depth[p] = max_depth[p].min(cap_nodes);

            let (root_h, root_logits) = self.batch_root_outputs(work, p);
            let (top, top_n) = top_k_probabilities::<TREE_TOP_K>(root_logits, simd);
            let mut seeded = false;
            for (rank, &(idx, prob)) in top[..top_n].iter().enumerate() {
                if prob.is_finite() && prob >= nf {
                    if rank == 0 && prob >= conf {
                        root_top1[root_top1_len] = (prob, p as u8, self.vocab[idx]);
                        root_top1_len += 1;
                    } else if root_extra_len < root_extra.len() {
                        root_extra[root_extra_len] = (prob, p as u8, self.vocab[idx]);
                        root_extra_len += 1;
                    }
                    seeded = true;
                }
            }
            if seeded {
                trees[p].len = 1;
                trees[p].parent[0] = 0;
                trees[p].depth[0] = 0;
                trees[p].mask[0] = 1;
                let mut th = std::mem::take(&mut st.buf.tree_hidden);
                th.resize(MAX_TREE * DIM, 0.0);
                th[..DIM].copy_from_slice(root_h);
                tree_hidden[p] = th;
                let mut tk = std::mem::take(&mut st.buf.tree_keys);
                tk.resize(MAX_TREE * KV_WIDTH, 0.0);
                tree_keys[p] = tk;
                let mut tv = std::mem::take(&mut st.buf.tree_values);
                tv.resize(MAX_TREE * KV_WIDTH, 0.0);
                tree_values[p] = tv;
            }
        }

        // Phase A: greedily place depth-1 top-1 root tokens across pages in descending
        // probability order. When `root_top1_len >= global_budget` (e.g. batch=4 with all
        // 4 pages confident), this finishes with ZERO extra sequential DraftHead passes!
        let k_off = HEADS * HEAD_DIM;
        let mut total_drafted = 0_usize;
        let mut expand_res: Result<()> = Ok(());
        root_top1[..root_top1_len].sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut placed_roots = [(0.0_f32, 0_u8, 0_u32); MAX_TREE];
        let mut placed_roots_len = 0_usize;
        for &(prob, p_u8, token) in &root_top1[..root_top1_len] {
            if total_drafted >= global_budget {
                break;
            }
            let p = p_u8 as usize;
            if trees[p].len >= page_max_len[p] || page_max_depth[p] < 1 {
                continue;
            }
            let u = trees[p].len; // 1
            trees[p].tokens[u] = token;
            trees[p].parent[u] = 0;
            trees[p].depth[u] = 1;
            trees[p].mask[u] = trees[p].mask[0] | (1_u8 << u);
            trees[p].len += 1;
            total_drafted += 1;
            expected_accepted[p] += prob;
            placed_roots[placed_roots_len] = (prob, p_u8, token);
            placed_roots_len += 1;
        }

        // Phase B: ONLY when unused rollover slots remain (`total_drafted < global_budget`),
        // expand confident depth-1 roots + secondary root branches in global best-first order!
        if total_drafted < global_budget {
            for &(prob, p_u8, token) in &root_extra[..root_extra_len] {
                if frontier_len < frontier.len() {
                    frontier[frontier_len] = (prob, p_u8, 0, token, 1);
                    frontier_len += 1;
                }
            }
            // Batch-expand all eligible placed depth-1 roots in ONE shared weight pass
            // (`qkv`, `o`, `w13_glu`, `w2`, `head`) instead of N sequential 1-row streams!
            let mut exp = [(0.0_f32, 0_u8, 0_u32); MAX_TREE];
            let mut exp_len = 0_usize;
            for &(prob, p_u8, token) in &placed_roots[..placed_roots_len] {
                let p = p_u8 as usize;
                if trees[p].len < page_max_len[p] && page_max_depth[p] >= 2 && prob >= expand_floors[p] {
                    exp[exp_len] = (prob, p_u8, token);
                    exp_len += 1;
                }
            }
            if exp_len > 0 {
                let exp_slice = &exp[..exp_len];
                let b = &mut work.buf;
                b.a.resize(exp_len * 2 * DIM, 0.0);
                for (r, &(_, p_u8, token)) in exp_slice.iter().enumerate() {
                    let p = p_u8 as usize;
                    let a_row = &mut b.a[r * 2 * DIM..(r + 1) * 2 * DIM];
                    rms(embed(token), &mut a_row[..DIM]);
                    rms(&tree_hidden[p][..DIM], &mut a_row[DIM..]);
                }
                b.qkv.resize(exp_len * QKV, 0.0);
                if let Err(e) = self.qkv.linear(&b.a, exp_len, &mut b.qkv, &mut work.scratch, simd) {
                    expand_res = Err(e);
                } else {
                    b.attn.resize(exp_len * k_off, 0.0);
                    let mut head_tmp = [0.0_f32; HEAD_DIM];
                    for (r, &(_, p_u8, _)) in exp_slice.iter().enumerate() {
                        let p = p_u8 as usize;
                        let factors = self.rope_factors(bases[p] + 1);
                        let row_qkv = &mut b.qkv[r * QKV..(r + 1) * QKV];
                        for h_idx in 0..HEADS + KV_HEADS {
                            let x = &mut row_qkv[h_idx * HEAD_DIM..(h_idx + 1) * HEAD_DIM];
                            rms(x, &mut head_tmp);
                            x.copy_from_slice(&head_tmp);
                            Self::apply_rope(x, &factors);
                        }
                        let kv_at = KV_WIDTH..2 * KV_WIDTH;
                        tree_keys[p][kv_at.clone()].copy_from_slice(&row_qkv[k_off..k_off + KV_WIDTH]);
                        tree_values[p][kv_at].copy_from_slice(&row_qkv[k_off + KV_WIDTH..k_off + 2 * KV_WIDTH]);
                        let st = &mut *states[p];
                        st.buf.qkv.resize(QKV, 0.0);
                        st.buf.qkv[..k_off].copy_from_slice(&row_qkv[..k_off]);
                        st.buf.chain_keys.clear();
                        st.buf.chain_values.clear();
                        st.buf
                            .chain_keys
                            .extend_from_slice(&tree_keys[p][KV_WIDTH..2 * KV_WIDTH]);
                        st.buf
                            .chain_values
                            .extend_from_slice(&tree_values[p][KV_WIDTH..2 * KV_WIDTH]);
                        attend(st, bases[p] + 1, simd);
                        b.attn[r * k_off..(r + 1) * k_off].copy_from_slice(&st.buf.attn[..k_off]);
                    }
                    b.projected.resize(exp_len * DIM, 0.0);
                    let mut step_err = self
                        .o
                        .linear(&b.attn, exp_len, &mut b.projected, &mut work.scratch, simd);
                    if step_err.is_ok() {
                        b.h.resize(exp_len * DIM, 0.0);
                        b.normed.resize(exp_len * DIM, 0.0);
                        for (r, &(_, p_u8, _)) in exp_slice.iter().enumerate() {
                            let p = p_u8 as usize;
                            let at = r * DIM..(r + 1) * DIM;
                            for ((dst, &x), &y) in b.h[at.clone()]
                                .iter_mut()
                                .zip(&tree_hidden[p][..DIM])
                                .zip(&b.projected[at.clone()])
                            {
                                *dst = x + y;
                            }
                            rms(&b.h[at.clone()], &mut b.normed[at]);
                        }
                        b.gated.resize(exp_len * FFN, 0.0);
                        step_err = self
                            .w13
                            .linear_glu(&b.normed, exp_len, &mut b.gated, &mut work.scratch, simd)
                            .map(|_| ());
                    }
                    if step_err.is_ok() {
                        step_err = self
                            .w2
                            .linear(&b.gated, exp_len, &mut b.projected, &mut work.scratch, simd);
                    }
                    if step_err.is_ok() {
                        for (x, y) in b.h.iter_mut().zip(&b.projected) {
                            *x += y;
                        }
                        for (r, &(_, p_u8, _)) in exp_slice.iter().enumerate() {
                            let p = p_u8 as usize;
                            tree_hidden[p][DIM..2 * DIM].copy_from_slice(&b.h[r * DIM..(r + 1) * DIM]);
                        }
                        kernels::rms_norm(&b.h, &mut b.normed, DIM, 1e-5, Some(&self.norm));
                        let v = self.vocab.len();
                        b.logits.resize(exp_len * v, 0.0);
                        step_err = self.head.logits_rows(
                            &b.normed,
                            exp_len,
                            &mut b.low,
                            &mut b.logits,
                            &mut work.scratch,
                            simd,
                        );
                        if step_err.is_ok() {
                            for (r, &(prob, p_u8, _)) in exp_slice.iter().enumerate() {
                                let p = p_u8 as usize;
                                let (children, child_n) =
                                    top_k_probabilities::<TREE_TOP_K>(&b.logits[r * v..(r + 1) * v], simd);
                                for &(idx, cp) in &children[..child_n] {
                                    let child_prob = prob * cp;
                                    if child_prob.is_finite()
                                        && child_prob >= node_floors[p]
                                        && frontier_len < frontier.len()
                                    {
                                        frontier[frontier_len] = (child_prob, p_u8, 1, self.vocab[idx], 2);
                                        frontier_len += 1;
                                    }
                                }
                            }
                        }
                    }
                    if let Err(e) = step_err {
                        expand_res = Err(e);
                    }
                }
            }
        }

        while expand_res.is_ok() && total_drafted < global_budget && frontier_len > 0 {
            let mut best = 0;
            for i in 1..frontier_len {
                if frontier[i].0 > frontier[best].0 {
                    best = i;
                }
            }
            let (path_prob, p_u8, parent, token, depth) = frontier[best];
            frontier_len -= 1;
            frontier[best] = frontier[frontier_len];

            let p = p_u8 as usize;
            if trees[p].len >= page_max_len[p] || (depth as usize) > page_max_depth[p] {
                continue;
            }
            let u = trees[p].len;
            trees[p].tokens[u] = token;
            trees[p].parent[u] = parent;
            trees[p].depth[u] = depth;
            trees[p].mask[u] = trees[p].mask[parent as usize] | (1_u8 << u);
            trees[p].len += 1;
            total_drafted += 1;
            expected_accepted[p] += path_prob;

            if total_drafted >= global_budget
                || trees[p].len >= page_max_len[p]
                || (depth as usize) >= page_max_depth[p]
                || path_prob < expand_floors[p]
            {
                continue;
            }

            let st = &mut *states[p];
            let parent_h = &tree_hidden[p][parent as usize * DIM..(parent as usize + 1) * DIM];
            if let Err(e) = self.qkv(st, 1, parent_h, |_| embed(token), bases[p] + depth as usize, simd) {
                expand_res = Err(e);
                break;
            }
            let kv_at = u * KV_WIDTH..(u + 1) * KV_WIDTH;
            tree_keys[p][kv_at.clone()].copy_from_slice(&st.buf.qkv[k_off..k_off + KV_WIDTH]);
            tree_values[p][kv_at].copy_from_slice(&st.buf.qkv[k_off + KV_WIDTH..k_off + 2 * KV_WIDTH]);

            st.buf.chain_keys.clear();
            st.buf.chain_values.clear();
            let mut m = trees[p].mask[u] & !1_u8;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                let at = a * KV_WIDTH..(a + 1) * KV_WIDTH;
                st.buf.chain_keys.extend_from_slice(&tree_keys[p][at.clone()]);
                st.buf.chain_values.extend_from_slice(&tree_values[p][at]);
            }
            attend(st, bases[p] + 1, simd);
            if let Err(e) = self.block_and_logits(st, parent_h, simd) {
                expand_res = Err(e);
                break;
            }
            tree_hidden[p][u * DIM..(u + 1) * DIM].copy_from_slice(&st.buf.h);

            let (children, child_n) = top_k_probabilities::<TREE_TOP_K>(&st.buf.logits, simd);
            for &(idx, prob) in &children[..child_n] {
                let child_prob = path_prob * prob;
                if child_prob.is_finite() && child_prob >= node_floors[p] && frontier_len < frontier.len() {
                    frontier[frontier_len] = (child_prob, p_u8, u as u8, self.vocab[idx], depth + 1);
                    frontier_len += 1;
                }
            }
        }

        // Restore per-page buffers and apply confidence gate / backoff.
        for p in 0..pages {
            let st = &mut *states[p];
            if !tree_hidden[p].is_empty() {
                st.buf.tree_hidden = std::mem::take(&mut tree_hidden[p]);
                st.buf.tree_keys = std::mem::take(&mut tree_keys[p]);
                st.buf.tree_values = std::mem::take(&mut tree_values[p]);
            }
            if trees[p].len <= 1 || !expected_accepted[p].is_finite() || expected_accepted[p] < confidences[p] {
                trees[p].clear();
            }
            let backoff = st.options.backoff;
            if trees[p].drafted() == 0 {
                st.failures += 1;
                if backoff > 0 {
                    st.skip = (1_usize << (st.failures - 1).min(16)).min(backoff);
                }
            } else {
                st.failures = 0;
            }
        }
        expand_res
    }

    /// Returns `(root_hidden, root_logits)` slices for page `p` from a prior
    /// [`DraftHead::draft_roots_batch`] call.
    pub(crate) fn batch_root_outputs<'a>(&self, work: &'a BatchDraftScratch, p: usize) -> (&'a [f32], &'a [f32]) {
        let v = self.vocab.len();
        (
            &work.buf.h[p * DIM..(p + 1) * DIM],
            &work.buf.logits[p * v..(p + 1) * v],
        )
    }
}

/// Attention of the current query (`buf.qkv` queries) over the first
/// `bases` verified keys (only the newest `options.window` of them when set)
/// and the chain keys, into `buf.attn`; each of the eight key/value groups
/// (two query heads) is one task.
fn attend(st: &mut DraftState, bases: usize, simd: Simd) {
    let start = match st.options.window {
        0 => 0,
        window => bases.saturating_sub(window),
    };
    let n = bases - start;
    let b = &mut st.buf;
    let total = n + b.chain_keys.len() / KV_WIDTH;
    b.attn.clear();
    b.attn.resize(HEADS * HEAD_DIM, 0.0);
    b.scores.resize(HEADS * total, 0.0);
    let q = &b.qkv[..HEADS * HEAD_DIM];
    let (chain_keys, chain_values) = (&b.chain_keys[..], &b.chain_values[..]);
    let out = crate::team::SharedMut::new(&mut b.attn);
    let scores = crate::team::SharedMut::new(&mut b.scores);
    match &st.kv {
        Kv::F32 { keys, values } => {
            let dot = kernels::dot_kernel(simd.resolved());
            let axpy = kernels::axpy_kernel(simd.resolved());
            let scale = (HEAD_DIM as f32).sqrt().recip();
            crate::team::for_each(KV_HEADS, |g| {
                let key = |t: usize| {
                    let (src, row) = if t < n {
                        (&keys[..], start + t)
                    } else {
                        (chain_keys, t - n)
                    };
                    &src[row * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM]
                };
                let value = |t: usize| {
                    let (src, row) = if t < n {
                        (&values[..], start + t)
                    } else {
                        (chain_values, t - n)
                    };
                    &src[row * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM]
                };
                for h in [2 * g, 2 * g + 1] {
                    // SAFETY: head h's scores and output are touched by this task only.
                    let (s, o) = unsafe { (scores.slice(h * total, total), out.slice(h * HEAD_DIM, HEAD_DIM)) };
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    let mut max = f32::NEG_INFINITY;
                    for (t, s) in s.iter_mut().enumerate() {
                        *s = dot(qh, key(t)) * scale;
                        max = max.max(*s);
                    }
                    let mut sum = 0.0;
                    for s in s.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    for (t, &p) in s.iter().enumerate() {
                        axpy(p / sum, value(t), o);
                    }
                }
            });
        }
        Kv::Q8(kv) => {
            let kernel = q8_group_kernel(simd);
            crate::team::for_each(KV_HEADS, |g| {
                let rows = start * HEAD_DIM..bases * HEAD_DIM;
                let job = GroupJob {
                    q: &q[2 * g * HEAD_DIM..(2 * g + 2) * HEAD_DIM],
                    keys: &kv.keys[g][rows.clone()],
                    key_scales: &kv.key_scales[g][start..bases],
                    values: &kv.values[g][rows],
                    value_scales: &kv.value_scales[g][start..bases],
                    chain_keys,
                    chain_values,
                    group: g,
                };
                // SAFETY: group g's two heads' scores and outputs are touched
                // by this task only.
                let (s, o) = unsafe {
                    (
                        scores.slice(2 * g * total, 2 * total),
                        out.slice(2 * g * HEAD_DIM, 2 * HEAD_DIM),
                    )
                };
                kernel(&job, s, o);
            });
        }
    }
}

/// Root-step attention across `states` (`1..=MAX_TREE` pages) in one
/// `team::for_each(states.len() * KV_HEADS, ...)` barrier, writing each page's
/// `HEADS * HEAD_DIM` output into `b.attn`.
fn attend_roots_batch(states: &[&DraftState], b: &mut Buffers, simd: Simd) {
    let pages = states.len();
    let mut starts = [0_usize; MAX_TREE];
    let mut totals = [0_usize; MAX_TREE];
    let mut score_off = [0_usize; MAX_TREE];
    let mut total_scores = 0_usize;
    for (p, st) in states.iter().enumerate() {
        let bases = st.len;
        let start = match st.options.window {
            0 => 0,
            window => bases.saturating_sub(window),
        };
        let n = bases - start;
        starts[p] = start;
        totals[p] = n;
        score_off[p] = total_scores;
        total_scores += HEADS * n;
    }
    b.attn.clear();
    b.attn.resize(pages * HEADS * HEAD_DIM, 0.0);
    b.scores.resize(total_scores, 0.0);
    let out = crate::team::SharedMut::new(&mut b.attn);
    let scores = crate::team::SharedMut::new(&mut b.scores);
    let dot = kernels::dot_kernel(simd.resolved());
    let axpy = kernels::axpy_kernel(simd.resolved());
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let q8_kernel = q8_group_kernel(simd);
    crate::team::for_each(pages * KV_HEADS, |task| {
        let (p, g) = (task / KV_HEADS, task % KV_HEADS);
        let st = states[p];
        let start = starts[p];
        let bases = st.len;
        let n = totals[p];
        let q = &st.query[..HEADS * HEAD_DIM];
        let out_base = p * HEADS * HEAD_DIM;
        let sc_base = score_off[p];
        match &st.kv {
            Kv::F32 { keys, values } => {
                for h in [2 * g, 2 * g + 1] {
                    // SAFETY: (p, h)'s scores and outputs are disjoint per task.
                    let (s, o) = unsafe {
                        (
                            scores.slice(sc_base + h * n, n),
                            out.slice(out_base + h * HEAD_DIM, HEAD_DIM),
                        )
                    };
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    let mut max = f32::NEG_INFINITY;
                    for (t, s) in s.iter_mut().enumerate() {
                        let k = &keys[(start + t) * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM];
                        *s = dot(qh, k) * scale;
                        max = max.max(*s);
                    }
                    let mut sum = 0.0;
                    for s in s.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    for (t, &prob) in s.iter().enumerate() {
                        let v = &values[(start + t) * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM];
                        axpy(prob / sum, v, o);
                    }
                }
            }
            Kv::Q8(kv) => {
                let rows = start * HEAD_DIM..bases * HEAD_DIM;
                let job = GroupJob {
                    q: &q[2 * g * HEAD_DIM..(2 * g + 2) * HEAD_DIM],
                    keys: &kv.keys[g][rows.clone()],
                    key_scales: &kv.key_scales[g][start..bases],
                    values: &kv.values[g][rows],
                    value_scales: &kv.value_scales[g][start..bases],
                    chain_keys: &[],
                    chain_values: &[],
                    group: g,
                };
                // SAFETY: (p, g)'s two heads' scores and outputs are disjoint per task.
                let (s, o) = unsafe {
                    (
                        scores.slice(sc_base + 2 * g * n, 2 * n),
                        out.slice(out_base + 2 * g * HEAD_DIM, 2 * HEAD_DIM),
                    )
                };
                q8_kernel(&job, s, o);
            }
        }
    });
}

/// One KV group's inputs to [`group_q8`].
struct GroupJob<'a> {
    /// The group's two query heads (`2 * 64`).
    q: &'a [f32],
    /// Int8 rows of the attended verified positions and their scales.
    keys: &'a [i8],
    key_scales: &'a [f32],
    values: &'a [i8],
    value_scales: &'a [f32],
    /// FP32 chain rows `[r][512]`; this group's are at `group * 64`.
    chain_keys: &'a [f32],
    chain_values: &'a [f32],
    group: usize,
}

type GroupKernel = fn(&GroupJob<'_>, &mut [f32], &mut [f32]);

fn q8_group_kernel(simd: Simd) -> GroupKernel {
    match simd.resolved() {
        // SAFETY: `resolved` returns Avx2 only when AVX2 and FMA are available.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => |job, s, o| unsafe { group_q8_avx2(job, s, o) },
        // SAFETY: NEON is baseline on aarch64.
        #[cfg(target_arch = "aarch64")]
        Simd::Neon => |job, s, o| unsafe { group_q8::<crate::simd::Neon>(job, s, o) },
        // SAFETY: the portable backend needs no CPU features.
        _ => |job, s, o| unsafe { group_q8::<crate::simd::Portable>(job, s, o) },
    }
}

/// [`group_q8`] under AVX2/FMA with the polynomial exp.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn group_q8_avx2(job: &GroupJob<'_>, scores: &mut [f32], out: &mut [f32]) {
    unsafe { group_q8::<crate::simd::Avx2Fast>(job, scores, out) }
}

/// Both heads' dots with one 64-wide key (`key(c)` gives lanes `c..c + 8`).
#[inline(always)]
unsafe fn dot2<S: crate::simd::Simd>(q0: *const f32, q1: *const f32, key: impl Fn(usize) -> S::V) -> (f32, f32) {
    unsafe {
        let (mut a0, mut a1) = (S::zero(), S::zero());
        for c in (0..HEAD_DIM).step_by(8) {
            let k = key(c);
            a0 = S::fma(S::load(q0.add(c)), k, a0);
            a1 = S::fma(S::load(q1.add(c)), k, a1);
        }
        (S::sum(a0), S::sum(a1))
    }
}

/// `o[h] += p_h * value` for both heads (`value(c)` gives lanes `c..c + 8`).
#[inline(always)]
unsafe fn pv2<S: crate::simd::Simd>(
    o: &mut [[S::V; HEAD_DIM / 8]; 2],
    p0: f32,
    p1: f32,
    value: impl Fn(usize) -> S::V,
) {
    unsafe {
        let (p0, p1) = (S::splat(p0), S::splat(p1));
        let [o0, o1] = o;
        for (c, (a0, a1)) in o0.iter_mut().zip(o1).enumerate() {
            let v = value(8 * c);
            *a0 = S::fma(p0, v, *a0);
            *a1 = S::fma(p1, v, *a1);
        }
    }
}

/// One KV group's attention: the scores of heads 2g and 2g+1 (`scores`,
/// `[2][n]`) over the int8 verified rows, then the FP32 chain rows; softmax;
/// both heads' normalized outputs (`out`, `[2][64]`). Each key and value row
/// is loaded once for both heads; a key's scale multiplies its dots, a
/// value's scale folds into its probabilities.
#[inline(always)]
unsafe fn group_q8<S: crate::simd::Simd>(job: &GroupJob<'_>, scores: &mut [f32], out: &mut [f32]) {
    let bases = job.key_scales.len();
    let chain = job.chain_keys.len() / KV_WIDTH;
    let n = bases + chain;
    assert!(scores.len() == 2 * n && out.len() == 2 * HEAD_DIM && job.q.len() == 2 * HEAD_DIM);
    assert!(job.keys.len() == bases * HEAD_DIM && job.values.len() == bases * HEAD_DIM);
    assert!(job.value_scales.len() == bases && job.chain_values.len() == job.chain_keys.len());
    assert!(chain == 0 || (job.group + 1) * HEAD_DIM <= KV_WIDTH);
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let (s0, s1) = scores.split_at_mut(n);
    // SAFETY: every pointer below stays inside the slices checked above; the
    // caller guarantees the backend's CPU features.
    unsafe {
        let (q0, q1) = (job.q.as_ptr(), job.q.as_ptr().add(HEAD_DIM));
        for t in 0..bases {
            let k = job.keys.as_ptr().add(t * HEAD_DIM);
            let (d0, d1) = dot2::<S>(q0, q1, |c| S::load_i8(k.add(c)));
            let f = job.key_scales[t] * scale;
            s0[t] = d0 * f;
            s1[t] = d1 * f;
        }
        for r in 0..chain {
            let k = job.chain_keys.as_ptr().add(r * KV_WIDTH + job.group * HEAD_DIM);
            let (d0, d1) = dot2::<S>(q0, q1, |c| S::load(k.add(c)));
            s0[bases + r] = d0 * scale;
            s1[bases + r] = d1 * scale;
        }
        let max = |s: &[f32]| s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
        let (m0, m1) = (max(s0), max(s1));
        S::exp_shifted(s0, m0);
        S::exp_shifted(s1, m1);
        let (sum0, sum1): (f32, f32) = (s0.iter().sum(), s1.iter().sum());
        let mut o = [[S::zero(); HEAD_DIM / 8]; 2];
        for t in 0..bases {
            let v = job.values.as_ptr().add(t * HEAD_DIM);
            let f = job.value_scales[t];
            pv2::<S>(&mut o, s0[t] * f, s1[t] * f, |c| S::load_i8(v.add(c)));
        }
        for r in 0..chain {
            let v = job.chain_values.as_ptr().add(r * KV_WIDTH + job.group * HEAD_DIM);
            pv2::<S>(&mut o, s0[bases + r], s1[bases + r], |c| S::load(v.add(c)));
        }
        for (h, (o, sum)) in o.iter().zip([sum0, sum1]).enumerate() {
            let inverse = S::splat(sum.recip());
            for (c, &v) in o.iter().enumerate() {
                S::store(out.as_mut_ptr().add(h * HEAD_DIM + 8 * c), S::mul(v, inverse));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(kv: DraftKv, window: usize) -> DraftOptions {
        DraftOptions {
            confidence: 0.0,
            backoff: 0,
            window,
            kv,
            path_gate: false,
        }
    }

    /// The vectorized top-1 probability matches the scalar softmax.
    #[test]
    fn top_probability_matches_scalar_softmax() {
        for n in [1, 7, 8, 100, 16383] {
            let logits: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 40.0).collect();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let best = logits.iter().position(|&x| x == max).unwrap();
            let p = 1.0 / logits.iter().map(|&x| f64::from(x - max).exp()).sum::<f64>();
            for simd in [Simd::Scalar, Simd::Auto] {
                let (b, q) = top_probability(&logits, simd);
                assert_eq!(b, best);
                assert!(
                    (f64::from(q) - p).abs() < 1e-5 * p.max(1e-3),
                    "{n} {simd:?}: {q} vs {p}"
                );
            }
        }
    }

    /// Int8 draft attention stays close to FP32 attention on every backend,
    /// and a window attends to exactly the newest positions.
    #[test]
    fn int8_attention_and_window() {
        let rows = 300;
        let chain = 2;
        let x = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 250.0;
        let keys: Vec<f32> = (0..rows * KV_WIDTH).map(|i| x(3 * i + 1)).collect();
        let values: Vec<f32> = (0..rows * KV_WIDTH).map(|i| x(5 * i + 2)).collect();
        let q: Vec<f32> = (0..QKV).map(|i| x(7 * i + 3)).collect();
        let chain_keys: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(11 * i + 4)).collect();
        let chain_values: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(13 * i + 5)).collect();
        let run = |kv, window, simd| {
            let mut st = DraftState::new(options(kv, window));
            for t in 0..rows {
                let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
                st.kv.push(&keys[at.clone()], &values[at]);
            }
            st.len = rows;
            st.buf.qkv = q.clone();
            st.buf.chain_keys = chain_keys.clone();
            st.buf.chain_values = chain_values.clone();
            attend(&mut st, rows, simd);
            st.buf.attn
        };
        // Double-precision reference over positions start..rows and the chain.
        let reference = |start: usize| {
            let mut out = vec![0.0_f32; HEADS * HEAD_DIM];
            for h in 0..HEADS {
                let g = h / 2;
                let row = |t: usize| -> (&[f32], &[f32]) {
                    let (k, v, r) = if t < rows {
                        (&keys, &values, t)
                    } else {
                        (&chain_keys, &chain_values, t - rows)
                    };
                    let at = r * KV_WIDTH + g * HEAD_DIM..r * KV_WIDTH + (g + 1) * HEAD_DIM;
                    (&k[at.clone()], &v[at])
                };
                let positions: Vec<usize> = (start..rows + chain).collect();
                let scores: Vec<f64> = positions
                    .iter()
                    .map(|&t| {
                        let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        qh.iter()
                            .zip(row(t).0)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            / 8.0
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = weights.iter().sum();
                for (w, &t) in weights.iter().zip(&positions) {
                    for (o, v) in out[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(row(t).1) {
                        *o += (w / sum * f64::from(*v)) as f32;
                    }
                }
            }
            out
        };
        let error = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
        for window in [0, 1, 64, rows, 1000] {
            let expected = reference(if window == 0 { 0 } else { rows.saturating_sub(window) });
            let exact = run(DraftKv::F32, window, Simd::Scalar);
            assert!(
                error(&exact, &expected) < 1e-4,
                "f32 window {window}: {}",
                error(&exact, &expected)
            );
            for simd in [Simd::Scalar, Simd::Auto] {
                let int8 = run(DraftKv::Q8, window, simd);
                let e = error(&int8, &expected);
                assert!(e < 0.03, "int8 window {window} {simd:?}: {e}");
            }
        }
    }

    /// Where a draft step's time goes on a 12-thread decode team with 1,500
    /// verified positions: each projection alone, attention (FP32 or int8
    /// keys and values, full or windowed), a whole step, and the feed of one
    /// position.
    #[test]
    #[ignore = "needs matching FALCON_OCR_DRAFT_HEAD and FALCON_OCR_DRAFT_PACKED files"]
    fn prepacked_head_matches_loader_quantization() {
        let load = |var: &str| {
            let path = std::env::var_os(var).expect("set draft artifact path");
            let start = std::time::Instant::now();
            let head = DraftHead::load(Path::new(&path)).unwrap();
            println!("{var} load: {:?}", start.elapsed());
            head
        };
        let a = load("FALCON_OCR_DRAFT_HEAD");
        let b = load("FALCON_OCR_DRAFT_PACKED");
        assert_eq!(a.layers, b.layers);
        assert_eq!(a.vocab, b.vocab);
        assert_eq!(a.norm, b.norm);
        for (label, left, right) in [
            ("fc", &a.fc, &b.fc),
            ("qkv", &a.qkv, &b.qkv),
            ("o", &a.o, &b.o),
            ("w13", &a.w13, &b.w13),
            ("w2", &a.w2, &b.w2),
        ] {
            assert!(left.raw_parts() == right.raw_parts(), "{label} packed weights differ");
        }
        match (&a.head, &b.head) {
            (Head::Dense(x), Head::Dense(y)) => assert!(x.raw_parts() == y.raw_parts()),
            (
                Head::Factored { down: x, up: u, rank },
                Head::Factored {
                    down: y,
                    up: v,
                    rank: r,
                },
            ) => {
                assert_eq!(rank, r);
                assert!(x.raw_parts() == y.raw_parts() && u.raw_parts() == v.raw_parts());
            }
            _ => panic!("different vocabulary projection types"),
        }
    }

    #[test]
    #[ignore = "timing probe; needs FALCON_OCR_DRAFT_HEAD; run in release with --nocapture"]
    fn draft_step_profile() {
        let path = std::path::PathBuf::from(std::env::var("FALCON_OCR_DRAFT_HEAD").expect("FALCON_OCR_DRAFT_HEAD"));
        let head = DraftHead::load(&path).unwrap();
        let team = crate::team::Team::new(12).unwrap();
        let _entered = team.enter();
        let simd = Simd::Auto;
        let embedding = vec![0.01_f32; DIM];
        let features: Vec<f32> = (0..3 * DIM).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let variants = [
            ("f32", DraftKv::F32, 0),
            ("int8", DraftKv::Q8, 0),
            ("int8 window 1024", DraftKv::Q8, 1024),
            ("int8 window 256", DraftKv::Q8, 256),
        ];
        let mut states: Vec<DraftState> = variants
            .iter()
            .map(|&(_, kv, window)| {
                let mut st = DraftState::new(options(kv, window));
                for _ in 0..1500 {
                    head.push_rows(&mut st, &[42], |_| &features, |_| &embedding, simd)
                        .unwrap();
                }
                st
            })
            .collect();
        let time = |label: &str, reps: usize, f: &mut dyn FnMut()| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            println!("{label:28} {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        };
        let mut scratch = Scratch::default();
        let (x768, x1536, x1024, x2304) = (
            vec![0.1_f32; DIM],
            vec![0.1_f32; 2 * DIM],
            vec![0.1_f32; 1024],
            vec![0.1_f32; FFN],
        );
        let mut out = vec![0.0_f32; 32768];
        time("fc      2304 -> 768", 300, &mut || {
            head.fc.linear(&x2304, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
        });
        time("qkv     1536 -> 2048", 300, &mut || {
            head.qkv.linear(&x1536, 1, &mut out[..QKV], &mut scratch, simd).unwrap()
        });
        time("o       1024 -> 768", 300, &mut || {
            head.o.linear(&x1024, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
        });
        time("w13      768 -> 4608", 300, &mut || {
            head.w13
                .linear(&x768, 1, &mut out[..2 * FFN], &mut scratch, simd)
                .unwrap()
        });
        time("w2      2304 -> 768", 300, &mut || {
            head.w2.linear(&x2304, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
        });
        let v = head.vocab.len();
        let mut low = Vec::new();
        time("head     768 -> vocab", 300, &mut || {
            head.head
                .logits(&x768, &mut low, &mut out[..v], &mut scratch, simd)
                .unwrap()
        });
        time("softmax top-1 over vocab", 300, &mut || {
            std::hint::black_box(top_probability(&out[..v], simd));
        });
        let mut drafted = Vec::new();
        for ((label, ..), st) in variants.iter().zip(&mut states) {
            st.buf.qkv.resize(QKV, 0.1);
            time(&format!("attention {label}"), 300, &mut || attend(st, 1500, simd));
            time(&format!("draft step {label}"), 300, &mut || {
                head.draft(st, 1, |_| &embedding, &mut drafted, simd).unwrap()
            });
        }
        let mut st2 = DraftState::new(options(DraftKv::F32, 0));
        time("feed one position", 300, &mut || {
            head.push_rows(&mut st2, &[42], |_| &features, |_| &embedding, simd)
                .unwrap()
        });
        // Cold: stream 512 MB (a target decode step moves ~400 MB) before each
        // timed call, as in real decoding, where the drafter's weights and
        // keys do not survive the target step in cache.
        let flush: Vec<u64> = vec![1; 64 << 20];
        let cold = |label: &str, f: &mut dyn FnMut()| {
            let mut total = 0.0;
            for _ in 0..40 {
                std::hint::black_box(flush.iter().fold(0u64, |a, &x| a.wrapping_add(x)));
                let t = std::time::Instant::now();
                f();
                total += t.elapsed().as_secs_f64();
            }
            println!("{label:28} {:.3} ms (cold)", total * 1e3 / 40.0);
        };
        cold("head     768 -> vocab", &mut || {
            head.head
                .logits(&x768, &mut low, &mut out[..v], &mut scratch, simd)
                .unwrap()
        });
        for ((label, ..), st) in variants.iter().zip(&mut states) {
            cold(&format!("attention {label}"), &mut || attend(st, 1500, simd));
            cold(&format!("draft step {label}"), &mut || {
                head.draft(st, 1, |_| &embedding, &mut drafted, simd).unwrap()
            });
        }
        cold("feed one position f32", &mut || {
            head.push_rows(&mut st2, &[42], |_| &features, |_| &embedding, simd)
                .unwrap()
        });
        let mut st3 = DraftState::new(options(DraftKv::Q8, 0));
        cold("feed one position int8", &mut || {
            head.push_rows(&mut st3, &[42], |_| &features, |_| &embedding, simd)
                .unwrap()
        });
    }

    /// The Rust head reproduces the PyTorch head's draft chain on the exported
    /// fixture (int8 weights here, FP32 there: same tokens, close logits).
    /// Needs `FALCON_OCR_DRAFT_HEAD=<exported .safetensors>` and the model's
    /// embedding table from artifacts/model.
    #[test]
    #[ignore = "needs an exported draft head (FALCON_OCR_DRAFT_HEAD) and artifacts/model"]
    fn matches_the_pytorch_chain() {
        let path = std::path::PathBuf::from(std::env::var("FALCON_OCR_DRAFT_HEAD").expect("FALCON_OCR_DRAFT_HEAD"));
        let head = DraftHead::load(&path).unwrap();
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.with_extension("fixture.json")).unwrap()).unwrap();
        let features: Vec<f32> = fixture["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let tokens: Vec<u32> = fixture["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let bytes = std::fs::read("artifacts/model/model.safetensors").unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let embedding = tensor_f32(&tensors, "tok_embeddings.weight", &[65536, DIM]).unwrap();
        let embed = |t: u32| &embedding[t as usize * DIM..(t as usize + 1) * DIM];
        let simd = Simd::Auto;
        // PyTorch's token and top-two logit margin per step.
        let expected: Vec<(u32, f64)> = fixture["chain"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let top = c["top_logits"].as_array().unwrap();
                let margin = top[0].as_f64().unwrap() - top[1].as_f64().unwrap();
                (c["token"].as_u64().unwrap() as u32, margin)
            })
            .collect();
        for kv in [DraftKv::F32, DraftKv::Q8] {
            let mut st = DraftState::new(options(kv, 0));
            // Two batches (4 + 2 rows) exercise the multi-row feed.
            let row = |i: usize| &features[i * 3 * DIM..(i + 1) * 3 * DIM];
            head.push_rows(&mut st, &tokens[..4], row, embed, simd).unwrap();
            head.push_rows(&mut st, &tokens[4..], |r| row(4 + r), embed, simd)
                .unwrap();
            let mut out = Vec::new();
            head.draft(&mut st, 4, embed, &mut out, simd).unwrap();
            assert_eq!(out.len(), expected.len(), "chain length ({kv:?} keys and values)");
            // Equal tokens up to the first near tie (int8 weights move logits
            // by about 0.1); the chains may part after one.
            for (j, (&drafted, &(token, margin))) in out.iter().zip(&expected).enumerate() {
                if drafted != token {
                    assert!(
                        margin < 0.25,
                        "step {j} ({kv:?} keys and values): drafted {drafted}, PyTorch {token} with margin {margin}"
                    );
                    break;
                }
            }
        }
    }

    #[test]
    fn draft_head_validation_rejects_bad_vocab_and_layers() {
        let q = |o: usize, i: usize| QuantLinear::quantize(&vec![0.0_f32; o * i], o, i, GROUP).unwrap();
        let make = |layers: Vec<usize>, vocab: Vec<u32>| {
            let n_feat = layers.len();
            DraftHead {
                layers,
                fc: q(DIM, n_feat * DIM),
                qkv: q(QKV, 2 * DIM),
                o: q(DIM, HEADS * HEAD_DIM),
                w13: q(2 * FFN, DIM),
                w2: q(DIM, FFN),
                head: Head::Dense(q(vocab.len(), DIM)),
                norm: vec![1.0; DIM],
                vocab,
                inv_freq: [1.0; HEAD_DIM / 2],
            }
        };
        let cfg: crate::config::ModelConfig =
            serde_json::from_str(include_str!("../tests/fixtures/model-config.json")).unwrap();
        assert!(
            make(vec![0, 10, cfg.n_layers - 1], vec![1, 2])
                .check_model(&cfg)
                .is_ok()
        );
        assert!(
            make(vec![2, 11, 19, cfg.n_layers - 1], vec![1, 2])
                .check_model(&cfg)
                .is_ok()
        );
        assert!(make(vec![0, 10, cfg.n_layers], vec![1, 2]).check_model(&cfg).is_err());
        assert!(
            make(vec![0, 10, 21], vec![cfg.vocab_size as u32])
                .check_model(&cfg)
                .is_err()
        );

        // NaN logits must stop drafting even with confidence == 0.0.
        let head = make(vec![0, 10, 21], vec![1, 2]);
        let mut st = DraftState::new(options(DraftKv::F32, 0));
        let nan_features = vec![f32::NAN; 3 * DIM];
        let emb = vec![1.0_f32; DIM];
        head.push_rows(&mut st, &[1], |_| &nan_features, |_| &emb, Simd::Scalar)
            .unwrap();
        let mut drafted = Vec::new();
        head.draft(&mut st, 4, |_| &emb, &mut drafted, Simd::Scalar).unwrap();
        assert!(drafted.is_empty(), "NaN logits must not draft tokens");

        let mut tree = DraftTree::default();
        head.draft_tree(&mut st, 7, 7, |_| &emb, &mut tree, Simd::Scalar)
            .unwrap();
        assert_eq!(tree.drafted(), 0, "NaN logits must not draft a tree");
    }

    #[test]
    fn draft_tree_preserves_topology_and_matches_root_of_chain() {
        let q = |o: usize, i: usize, seed: usize| {
            let w: Vec<f32> = (0..o * i)
                .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
                .collect();
            QuantLinear::quantize(&w, o, i, GROUP).unwrap()
        };
        let head = DraftHead {
            layers: vec![0, 10, 21],
            fc: q(DIM, 3 * DIM, 1),
            qkv: q(QKV, 2 * DIM, 2),
            o: q(DIM, HEADS * HEAD_DIM, 3),
            w13: q(2 * FFN, DIM, 4),
            w2: q(DIM, FFN, 5),
            head: Head::Dense(q(16, DIM, 6)),
            norm: vec![1.0; DIM],
            vocab: (100..116).collect(),
            inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        };
        let mut opt = options(DraftKv::Q8, 0);
        opt.confidence = 0.0;
        let mut st = DraftState::new(opt);
        let features: Vec<f32> = (0..3 * DIM).map(|i| ((i * 13) % 31) as f32 * 0.03 - 0.4).collect();
        let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
        head.push_rows(&mut st, &[101], |_| &features, |_| &emb, Simd::Auto)
            .unwrap();

        let mut chain = Vec::new();
        head.draft(&mut st, 4, |_| &emb, &mut chain, Simd::Auto).unwrap();
        let mut tree = DraftTree::default();
        head.draft_tree(&mut st, 7, 4, |_| &emb, &mut tree, Simd::Auto).unwrap();
        assert_eq!(tree.len, 8, "confidence=0 should fill the full 8-node tree");
        assert_eq!(tree.tokens[1], chain[0], "highest-probability root child matches chain");
        assert_eq!(tree.mask[0], 1);
        for r in 1..tree.len {
            let p = tree.parent[r] as usize;
            assert!(p < r, "node {r} parent {p} must precede it");
            assert_eq!(tree.depth[r], tree.depth[p] + 1);
            assert!(tree.depth[r] <= 4);
            assert_eq!(tree.mask[r], tree.mask[p] | (1_u8 << r));
            assert!(head.vocab.contains(&tree.tokens[r]));
        }

        // Batched push_rows_batch + draft_roots_batch + draft_tree_from_root
        // must match per-page push_rows + draft_tree across heterogeneous pages.
        let features2: Vec<f32> = (0..3 * DIM).map(|i| ((i * 19 + 5) % 37) as f32 * 0.03 - 0.5).collect();
        let emb2: Vec<f32> = (0..DIM).map(|i| ((i * 11 + 3) % 29) as f32 * 0.04 - 0.5).collect();
        let mut s1 = DraftState::new(opt);
        let mut s2 = DraftState::new(opt);
        head.push_rows(&mut s1, &[101], |_| &features, |_| &emb, Simd::Auto)
            .unwrap();
        head.push_rows(&mut s2, &[102], |_| &features2, |_| &emb2, Simd::Auto)
            .unwrap();
        let mut t1_ref = DraftTree::default();
        let mut t2_ref = DraftTree::default();
        head.draft_tree(&mut s1, 3, 3, |_| &emb, &mut t1_ref, Simd::Auto)
            .unwrap();
        head.draft_tree(&mut s2, 3, 3, |_| &emb2, &mut t2_ref, Simd::Auto)
            .unwrap();

        let mut b1 = DraftState::new(opt);
        let mut b2 = DraftState::new(opt);
        let mut work = BatchDraftScratch::default();
        {
            let mut states = [&mut b1, &mut b2];
            let toks: [&[u32]; 2] = [&[101], &[102]];
            head.push_rows_batch(
                &mut states,
                &toks,
                |p, _| if p == 0 { &features } else { &features2 },
                |t| if t == 101 { &emb } else { &emb2 },
                &mut work,
                Simd::Auto,
            )
            .unwrap();
        }
        head.draft_roots_batch(&[&b1, &b2], &mut work, Simd::Auto).unwrap();
        let mut t1_bat = DraftTree::default();
        let mut t2_bat = DraftTree::default();
        {
            let mut states = [&mut b1, &mut b2];
            let mut trees = [&mut t1_bat, &mut t2_bat];
            head.draft_trees_global_batch(
                &mut states,
                &mut work,
                &[3, 3],
                &[3, 3],
                6,
                |t| if t == 101 { &emb } else { &emb2 },
                &mut trees,
                Simd::Auto,
            )
            .unwrap();
        }
        assert_eq!(t1_bat.len, t1_ref.len);
        assert_eq!(t1_bat.tokens[1..t1_bat.len], t1_ref.tokens[1..t1_ref.len]);
        assert_eq!(t1_bat.mask[..t1_bat.len], t1_ref.mask[..t1_ref.len]);
        assert_eq!(t2_bat.len, t2_ref.len);
        assert_eq!(t2_bat.tokens[1..t2_bat.len], t2_ref.tokens[1..t2_ref.len]);
        assert_eq!(t2_bat.mask[..t2_bat.len], t2_ref.mask[..t2_ref.len]);
    }

    #[test]
    fn four_layer_draft_head_push_and_tree_batch_match() {
        let q = |o: usize, i: usize, seed: usize| {
            let w: Vec<f32> = (0..o * i)
                .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
                .collect();
            QuantLinear::quantize(&w, o, i, GROUP).unwrap()
        };
        let head = DraftHead {
            layers: vec![2, 11, 19, 21],
            fc: q(DIM, 4 * DIM, 7),
            qkv: q(QKV, 2 * DIM, 2),
            o: q(DIM, HEADS * HEAD_DIM, 3),
            w13: q(2 * FFN, DIM, 4),
            w2: q(DIM, FFN, 5),
            head: Head::Dense(q(16, DIM, 6)),
            norm: vec![1.0; DIM],
            vocab: (100..116).collect(),
            inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        };
        let mut opt = options(DraftKv::Q8, 0);
        opt.confidence = 0.0;
        let f1: Vec<f32> = (0..4 * DIM).map(|i| ((i * 13) % 31) as f32 * 0.03 - 0.4).collect();
        let f2: Vec<f32> = (0..4 * DIM).map(|i| ((i * 19 + 5) % 37) as f32 * 0.03 - 0.5).collect();
        let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
        let mut s1 = DraftState::new(opt);
        let mut s2 = DraftState::new(opt);
        head.push_rows(&mut s1, &[101], |_| &f1, |_| &emb, Simd::Auto).unwrap();
        head.push_rows(&mut s2, &[102], |_| &f2, |_| &emb, Simd::Auto).unwrap();
        let mut t1_ref = DraftTree::default();
        let mut t2_ref = DraftTree::default();
        head.draft_tree(&mut s1, 3, 3, |_| &emb, &mut t1_ref, Simd::Auto)
            .unwrap();
        head.draft_tree(&mut s2, 3, 3, |_| &emb, &mut t2_ref, Simd::Auto)
            .unwrap();

        let mut b1 = DraftState::new(opt);
        let mut b2 = DraftState::new(opt);
        let mut work = BatchDraftScratch::default();
        {
            let mut states = [&mut b1, &mut b2];
            let toks: [&[u32]; 2] = [&[101], &[102]];
            head.push_rows_batch(
                &mut states,
                &toks,
                |p, _| if p == 0 { &f1 } else { &f2 },
                |_| &emb,
                &mut work,
                Simd::Auto,
            )
            .unwrap();
        }
        head.draft_roots_batch(&[&b1, &b2], &mut work, Simd::Auto).unwrap();
        let mut t1_bat = DraftTree::default();
        let mut t2_bat = DraftTree::default();
        {
            let mut states = [&mut b1, &mut b2];
            let mut trees = [&mut t1_bat, &mut t2_bat];
            head.draft_trees_global_batch(
                &mut states,
                &mut work,
                &[3, 3],
                &[3, 3],
                6,
                |_| &emb,
                &mut trees,
                Simd::Auto,
            )
            .unwrap();
        }
        assert_eq!(t1_bat.len, t1_ref.len);
        assert_eq!(t1_bat.tokens[1..t1_bat.len], t1_ref.tokens[1..t1_ref.len]);
        assert_eq!(t2_bat.len, t2_ref.len);
        assert_eq!(t2_bat.tokens[1..t2_bat.len], t2_ref.tokens[1..t2_ref.len]);
    }
}
