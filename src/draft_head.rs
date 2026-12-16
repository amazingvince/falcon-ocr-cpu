//! A trained draft head for speculative decoding (EAGLE-3 style, text only).
//!
//! The head reads the target's hidden states after chosen layers (`3` for v1
//! heads, `>= 1` for v2 heads) at each verified position and predicts the
//! tokens that follow, one small decoder block per drafted token:
//!
//! ```text
//! base i : hidden = fc([rms(f_a), rms(f_b), ...])        f_* = target layers at the
//!          position whose output is y_i; key/value of (hidden, y_i) at position i
//! step j : a = [rms(emb(token)), rms(hidden)]            token = y_i, then the drafts
//!          h = hidden + O(Attn(a))                       over bases <= i and this chain
//!          h = h + W2(relu(g)^2 * u)  with (g, u) = W13(rms(h))
//!          logits = Head(rms_w(h))  over the draft vocabulary; hidden <- h
//! ```
//!
//! Unpacked FP32 draft-head files (`falcon-ocr-draft-head-v1` / `-v2`) are
//! quantized to INT8 group-64 at load (`QuantLinear::quantize`); prepacked W4
//! files (`falcon-ocr-draft-head-w4g32-v1` / `-v2`) carry `W4G32-Asym` weights
//! directly. Drafts only affect speed: the target model verifies every drafted
//! token.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};

use crate::{
    config::DraftKv,
    kernels::{self, Simd},
    quant::linear::{QuantLinear, Scratch},
};

mod attend;
#[cfg(test)]
mod tests;
mod tree;

use attend::{Kv, attend_roots_batch};

/// Hidden dimension shared by the target model and draft decoder block.
const DIM: usize = 768;
/// Number of query attention heads in the draft decoder block.
const HEADS: usize = 16;
/// Number of grouped key/value attention heads in the draft decoder block.
const KV_HEADS: usize = 8;
/// Per-head attention dimension.
const HEAD_DIM: usize = 64;
/// Intermediate width of the squared-ReLU GLU feed-forward layer.
const FFN: usize = 2304;
/// Total width of one key or value vector across all `KV_HEADS`.
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// Combined output width of the fused QKV projection.
const QKV: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
/// Safetensors metadata format string for unpacked v1 (3-layer concat) draft heads.
pub(crate) const FORMAT: &str = "falcon-ocr-draft-head-v1";
/// Safetensors metadata format string for unpacked v2 (Layer-Skip Fusion) draft heads.
pub(crate) const FORMAT_V2: &str = "falcon-ocr-draft-head-v2";
/// Safetensors metadata format string for prepacked `W4G32-Asym` v1 draft heads.
pub(crate) const PACKED_FORMAT: &str = "falcon-ocr-draft-head-w4g32-v1";
/// Safetensors metadata format string for prepacked `W4G32-Asym` v2 draft heads.
pub(crate) const PACKED_FORMAT_V2: &str = "falcon-ocr-draft-head-w4g32-v2";
/// Symmetric INT8 quantization group size for unpacked FP32 draft heads.
const GROUP: usize = 64;
/// Maximum nodes in a speculative draft tree (root + up to 7 drafted tokens, bounded by `u8` masks).
pub(crate) const MAX_TREE: usize = 8;
/// Candidate tokens considered per expanded node when building a draft tree.
const TREE_TOP_K: usize = 3;

/// Source of `DIM`-wide FP32 token embeddings for [`DraftHead`], returning
/// either a zero-copy slice or unpacking into `scratch` without heap allocation.
pub(crate) trait EmbedRow {
    /// Returns the embedding row for `token`, optionally using `scratch`.
    fn embed_row<'a>(&'a self, token: u32, scratch: &'a mut [f32; DIM]) -> &'a [f32];
}

impl<F: Fn(u32, &mut [f32; DIM])> EmbedRow for F {
    fn embed_row<'a>(&'a self, token: u32, scratch: &'a mut [f32; DIM]) -> &'a [f32] {
        self(token, scratch);
        scratch
    }
}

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
    /// Zero-based indices of the target model layers fused by `fc`.
    layers: Vec<usize>,
    /// Linear fusion projection mapping `layers.len() * DIM` to `DIM`.
    fc: QuantLinear,
    /// Fused query/key/value projection from `[rms(emb), rms(hidden)]`.
    qkv: QuantLinear,
    /// Attention output projection from `HEADS * HEAD_DIM` to `DIM`.
    o: QuantLinear,
    /// Interleaved gate/up feed-forward projection from `DIM` to `2 * FFN`.
    w13: QuantLinear,
    /// Feed-forward down-projection from `FFN` to `DIM`.
    w2: QuantLinear,
    /// Output projection over the draft sub-vocabulary.
    head: Head,
    /// Final RMSNorm scale vector before the draft vocabulary projection.
    norm: Vec<f32>,
    /// Mapping from draft vocabulary row index to target token ID.
    vocab: Vec<u32>,
    /// Rotary inverse frequencies for the 32 rotated pairs of a 64-wide head.
    inv_freq: [f32; HEAD_DIM / 2],
    /// Default verified-KV sliding-window size from metadata (`0` = unlimited).
    draft_window: usize,
    /// Default number of initial verified positions pinned under sliding-window attention (`0` = disabled).
    draft_sink_tokens: usize,
}

/// How a page's head drafts (`RunnerConfig::draft_confidence`, `Tuning`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DraftOptions {
    /// Keep drafting while the top token's probability is at least this.
    pub(crate) confidence: f32,
    /// After consecutive attempts that drafted nothing, skip the next 1, 2,
    /// 4, ... (at most this many) tokens; 0 tries at every token.
    pub(crate) backoff: usize,
    /// Sliding cap on verified base keys (`[0..sinks)` plus the latest
    /// `window - sinks` base positions; `0` attends to all verified bases).
    /// In-flight speculative tree branches add up to `MAX_TREE - 1` ephemeral keys.
    pub(crate) window: usize,
    /// Storage of the verified keys and values.
    pub(crate) kv: DraftKv,
    /// Stop when the product of the chain's probabilities (EAGLE-2's path
    /// probability) falls below `confidence`, rather than one token's.
    pub(crate) path_gate: bool,
}

/// Draft-vocabulary output projection, either full-rank or low-rank factored.
enum Head {
    /// Single dense `vocab.len() x DIM` quantized projection.
    Dense(QuantLinear),
    /// Two-stage low-rank `down` (`rank x DIM`) then `up` (`vocab.len() x rank`) projection.
    Factored {
        /// Down-projection from `DIM` into the `rank`-dimensional bottleneck.
        down: QuantLinear,
        /// Up-projection from `rank` to the draft sub-vocabulary.
        up: QuantLinear,
        /// Bottleneck width (`rank % GROUP == 0`).
        rank: usize,
    },
}

impl Head {
    /// Project `rows` normalized hidden vectors `x` into draft-vocabulary `logits`.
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

/// One page's draft cache: the key/value of every verified position, and
/// the fused hidden state, token and query of the newest one.
#[derive(Default)]
pub(crate) struct DraftState {
    /// Confidence, backoff, window, and KV storage settings for this page.
    options: DraftOptions,
    /// Number of initial verified positions pinned when sliding-window attention is active (`0` = disabled).
    pub(crate) sink_tokens: usize,
    /// Cached keys and values of all verified base positions on this page.
    kv: Kv,
    /// Number of verified base positions recorded in `kv`.
    len: usize,
    /// Fused `DIM`-wide hidden state of the newest verified position.
    hidden: Vec<f32>,
    /// Target token ID of the newest verified position.
    token: u32,
    /// RoPE-rotated query vector of the newest verified position (`HEADS * HEAD_DIM`).
    query: Vec<f32>,
    /// Consecutive draft attempts that produced zero drafted tokens.
    failures: u32,
    /// Remaining decode steps to skip before attempting another draft.
    skip: usize,
    /// Per-page `QuantLinear` scratch buffer.
    scratch: Scratch,
    /// Preallocated activation, score, and tree-expansion workspaces.
    buf: Buffers,
}

impl DraftState {
    /// Start an empty page cache with the configured KV representation.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(options: DraftOptions) -> Self {
        Self {
            options,
            sink_tokens: 0,
            kv: Kv::new(options.kv),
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

    /// Set the number of initial verified positions pinned under sliding-window attention.
    #[cfg(test)]
    pub(crate) fn with_sink_tokens(mut self, sink_tokens: usize) -> Self {
        self.sink_tokens = sink_tokens;
        self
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

/// Preallocated activation, attention-score, and tree-branch buffers for [`DraftState`].
#[derive(Default)]
struct Buffers {
    /// Concatenated RMS-normalized target layer features (`rows * n_feat * DIM`).
    fused_in: Vec<f32>,
    /// Concatenated `[rms(emb), rms(hidden)]` QKV input (`rows * 2 * DIM`).
    a: Vec<f32>,
    /// Fused query/key/value projection buffer (`rows * QKV`).
    qkv: Vec<f32>,
    /// Attention output buffer (`rows * HEADS * HEAD_DIM`).
    attn: Vec<f32>,
    /// Post-block hidden state buffer (`rows * DIM`).
    h: Vec<f32>,
    /// Running hidden state for linear-chain drafting in tests.
    #[cfg(test)]
    chain_hidden: Vec<f32>,
    /// Scratch buffer for `o` and `w2` linear projections (`rows * DIM`).
    projected: Vec<f32>,
    /// RMS-normalized hidden state buffer (`rows * DIM`).
    normed: Vec<f32>,
    /// Squared-ReLU GLU intermediate buffer (`rows * FFN`).
    gated: Vec<f32>,
    /// Draft sub-vocabulary logits (`rows * vocab.len()`).
    logits: Vec<f32>,
    /// Bottleneck intermediate buffer for [`Head::Factored`].
    low: Vec<f32>,
    /// Ephemeral ancestor keys along the active speculative branch (`<= MAX_TREE * KV_WIDTH`).
    chain_keys: Vec<f32>,
    /// Ephemeral ancestor values along the active speculative branch (`<= MAX_TREE * KV_WIDTH`).
    chain_values: Vec<f32>,
    /// Per-node hidden states across the speculative draft tree (`<= MAX_TREE * DIM`).
    tree_hidden: Vec<f32>,
    /// Per-node keys across the speculative draft tree (`<= MAX_TREE * KV_WIDTH`).
    tree_keys: Vec<f32>,
    /// Per-node values across the speculative draft tree (`<= MAX_TREE * KV_WIDTH`).
    tree_values: Vec<f32>,
    /// Attention score workspace (`HEADS * total_keys`).
    scores: Vec<f32>,
}

impl Buffers {
    /// Reserve capacity for `rows` active rows, `max_scores` attention scores, and optional tree buffers.
    fn reserve(&mut self, rows: usize, n_feat: usize, vocab: usize, rank: usize, max_scores: usize, tree: bool) {
        self.fused_in.reserve(rows * n_feat * DIM);
        self.a.reserve(rows * 2 * DIM);
        self.qkv.reserve(rows * QKV);
        self.attn.reserve(rows * HEADS * HEAD_DIM);
        self.h.reserve(rows * DIM);
        self.projected.reserve(rows * DIM);
        self.normed.reserve(rows * DIM);
        self.gated.reserve(rows * FFN);
        self.logits.reserve(rows * vocab);
        if rank > 0 {
            self.low.reserve(rows * rank);
        }
        self.scores.reserve(max_scores);
        if tree {
            self.chain_keys.reserve(MAX_TREE * KV_WIDTH);
            self.chain_values.reserve(MAX_TREE * KV_WIDTH);
            self.tree_hidden.reserve(MAX_TREE * DIM);
            self.tree_keys.reserve(MAX_TREE * KV_WIDTH);
            self.tree_values.reserve(MAX_TREE * KV_WIDTH);
        }
    }
}

/// Reusable scratch buffers for multi-page batched [`DraftHead`] updates and
/// root-step drafting across continuous-batching rows.
#[derive(Default)]
pub(crate) struct BatchDraftScratch {
    /// Shared `QuantLinear` scratch space for batched weight passes.
    scratch: Scratch,
    /// Shared activation and attention buffers across batched pages.
    buf: Buffers,
}

/// Page state, verified tokens, and scratch for a draft-head update.
pub(crate) enum DraftRows<'a> {
    /// One page uses the scratch kept in its state.
    Single(&'a mut DraftState, &'a [u32]),
    /// Several pages share scratch across weight passes.
    Batch(&'a mut [DraftState], &'a [&'a [u32]], &'a mut BatchDraftScratch),
}

/// Read an exact-shape `F32` tensor from `tensors` as a native-endian `Vec<f32>`.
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

/// Read an `out_dim x in_dim` `F32` tensor and quantize it to INT8 group-`GROUP`.
fn quantized(tensors: &SafeTensors<'_>, name: &str, out_dim: usize, in_dim: usize) -> Result<QuantLinear> {
    let w = tensor_f32(tensors, name, &[out_dim, in_dim])?;
    QuantLinear::quantize(&w, out_dim, in_dim, GROUP).map_err(|e| anyhow::anyhow!("draft head {name}: {e}"))
}

/// Apply unweighted RMS normalization (`eps = f32::EPSILON`) to one vector `src` into `dst`.
fn rms(src: &[f32], dst: &mut [f32]) {
    kernels::rms_norm(src, dst, src.len(), f32::EPSILON, None);
}

/// Ensure `layers` contains no duplicate target-layer indices.
fn ensure_distinct_layers(layers: &[usize]) -> Result<()> {
    for (i, &layer) in layers.iter().enumerate() {
        ensure!(
            !layers[..i].contains(&layer),
            "duplicate draft head feature layer {layer}"
        );
    }
    Ok(())
}

/// What a draft head file's safetensors header declares, checked: its
/// format, its feature layers and its draft window.
struct Header {
    /// Whether the weights are prepacked 4-bit.
    packed: bool,
    /// Whether the format is the v2 one (per-block weights, any number of
    /// feature layers).
    v2: bool,
    /// The target layers whose features the head reads.
    layers: Vec<usize>,
    /// Draft window in tokens, 0 for none.
    draft_window: usize,
    /// Sink tokens kept ahead of the window.
    draft_sink_tokens: usize,
}

/// The end of the header in a file of `total` bytes that starts with the
/// 8-byte length `prefix`: the offset of the first tensor byte.
fn header_end(prefix: &[u8], total: u64) -> Result<usize> {
    ensure!(prefix.len() >= 8 && total >= 8, "short draft head file");
    let len = u64::from_le_bytes(prefix[..8].try_into()?);
    let end = len.checked_add(8).context("draft head header overflow")?;
    ensure!(end <= total, "draft head header out of bounds");
    Ok(usize::try_from(end)?)
}

impl Header {
    /// Read the header from `bytes`, the file's length prefix and JSON
    /// header (`path` names the file in an error).
    fn parse(bytes: &[u8], path: &Path) -> Result<Self> {
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..])?;
        let meta = |key: &str| header["__metadata__"][key].as_str();
        let (packed, v2) = match meta("format") {
            Some(FORMAT) => (false, false),
            Some(FORMAT_V2) => (false, true),
            Some(PACKED_FORMAT) => (true, false),
            Some(PACKED_FORMAT_V2) => (true, true),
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
        if v2 {
            ensure!(!layers.is_empty(), "draft head needs at least one feature layer");
            let declared = meta("n_feat_layers").context("v2 draft head n_feat_layers missing")?;
            let expected: usize = declared.parse().context("invalid draft head n_feat_layers")?;
            ensure!(
                layers.len() == expected,
                "draft head header n_feat_layers ({expected}) disagrees with layers ({})",
                layers.len()
            );
        } else {
            ensure!(
                layers.len() == 3,
                "v1 draft head requires exactly 3 feature layers, got {}",
                layers.len()
            );
        }
        ensure_distinct_layers(&layers)?;
        let draft_window = meta("draft_window")
            .map(|s| s.parse::<usize>().context("invalid draft head draft_window"))
            .transpose()?
            .unwrap_or(0);
        let draft_sink_tokens = meta("draft_sink_tokens")
            .map(|s| s.parse::<usize>().context("invalid draft head draft_sink_tokens"))
            .transpose()?
            .unwrap_or(0);
        if draft_window == 0 {
            ensure!(draft_sink_tokens == 0, "draft_sink_tokens requires draft_window > 0");
        } else {
            ensure!(
                draft_window >= 2 && draft_sink_tokens <= draft_window / 2,
                "invalid draft_window / draft_sink_tokens"
            );
        }
        Ok(Self {
            packed,
            v2,
            layers,
            draft_window,
            draft_sink_tokens,
        })
    }
}

/// Check that the file at `path` can be a draft head this loader reads,
/// from its header alone: the length prefix, the format string and the
/// declared layers and window, the checks [`DraftHead::load`] makes first.
/// Only the header is read, so a head of any size costs a few kilobytes; its
/// tensors are checked when it loads.
pub(crate) fn check_header(path: &Path) -> Result<()> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    let mut bytes = vec![0; usize::try_from(total.min(8))?];
    file.read_exact(&mut bytes)?;
    let end = header_end(&bytes, total)?;
    bytes.resize(end, 0);
    file.read_exact(&mut bytes[8..])?;
    Header::parse(&bytes, path).map(drop)
}

impl DraftHead {
    /// Load an exported or prepacked draft head. An error names the file and
    /// is a [`FolderFile`](crate::auto::FolderFile) of its folder.
    pub(crate) fn load(path: &Path) -> Result<Self> {
        Self::load_file(path)
            .with_context(|| format!("loading {}", path.display()))
            .map_err(|error| crate::auto::FolderFile::mark(path.parent().unwrap_or(Path::new("")), error))
    }

    /// [`DraftHead::load`]'s work, its errors unmarked.
    fn load_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let Header {
            packed,
            v2,
            layers,
            draft_window,
            draft_sink_tokens,
        } = Header::parse(&bytes[..header_end(&bytes, bytes.len() as u64)?], path)?;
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
            if !v2 {
                return matrix(name, rows, cols);
            }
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
                        rank > 0 && rank.is_multiple_of(GROUP),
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
            draft_window,
            draft_sink_tokens,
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
        ensure!(!self.layers.is_empty(), "draft head needs at least one feature layer");
        ensure_distinct_layers(&self.layers)?;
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

    /// Default verified-KV sliding-window size from the head's metadata (`0` = unlimited).
    #[cfg(test)]
    pub(crate) fn draft_window(&self) -> usize {
        self.draft_window
    }

    /// Default pinned sink-token count from the head's metadata (`0` = disabled).
    #[cfg(test)]
    pub(crate) fn draft_sink_tokens(&self) -> usize {
        self.draft_sink_tokens
    }

    /// Resolve the effective verified-KV window: `--tune draft-window` overrides
    /// the head's metadata (`Some(0)` disables windowing).
    pub(crate) fn resolve_window(&self, override_window: Option<usize>) -> usize {
        override_window.unwrap_or(self.draft_window)
    }

    /// Compute `(sin, cos)` rotary factors for all `HEAD_DIM / 2` pairs at `pos`.
    fn rope_factors(&self, pos: usize) -> [(f32, f32); HEAD_DIM / 2] {
        let p = pos as f32;
        std::array::from_fn(|i| (p * self.inv_freq[i]).sin_cos())
    }

    /// Apply half-split rotary position embedding in place to one `HEAD_DIM` head slice.
    fn apply_rope(x: &mut [f32], factors: &[(f32, f32); HEAD_DIM / 2]) {
        let half = HEAD_DIM / 2;
        for (i, &(sin, cos)) in factors.iter().enumerate() {
            let (x1, x2) = (x[i], x[i + half]);
            x[i] = x1 * cos - x2 * sin;
            x[i + half] = x1 * sin + x2 * cos;
        }
    }

    /// Project `rows` `[rms(emb), rms(hidden)]` inputs through `qkv` and apply Q/K RMSNorm + RoPE.
    #[allow(clippy::too_many_arguments)]
    fn qkv(
        &self,
        st: &mut DraftState,
        rows: usize,
        hidden: &[f32],
        token_at: impl Fn(usize) -> u32,
        embedding: &impl EmbedRow,
        pos: usize,
        simd: Simd,
    ) -> Result<()> {
        let b = &mut st.buf;
        b.a.resize(rows * 2 * DIM, 0.0);
        let mut emb_buf = [0.0_f32; DIM];
        for r in 0..rows {
            let a = &mut b.a[r * 2 * DIM..(r + 1) * 2 * DIM];
            rms(embedding.embed_row(token_at(r), &mut emb_buf), &mut a[..DIM]);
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

    /// Shared single- and multi-row transformer post-attention block + vocab
    /// projection: `h = parent_hidden + O(attn)`, `h += W2(glu(W13(rms(h))))`,
    /// `logits = Head(rms_w(h))`.
    fn forward_block_rows<'p>(
        &self,
        rows: usize,
        parent_hidden: impl Fn(usize) -> &'p [f32],
        b: &mut Buffers,
        scratch: &mut Scratch,
        simd: Simd,
    ) -> Result<()> {
        let attn_dim = HEADS * HEAD_DIM;
        b.projected.resize(rows * DIM, 0.0);
        self.o
            .linear(&b.attn[..rows * attn_dim], rows, &mut b.projected, scratch, simd)?;
        b.h.resize(rows * DIM, 0.0);
        b.normed.resize(rows * DIM, 0.0);
        for r in 0..rows {
            let at = r * DIM..(r + 1) * DIM;
            for ((dst, &x), &y) in b.h[at.clone()]
                .iter_mut()
                .zip(parent_hidden(r))
                .zip(&b.projected[at.clone()])
            {
                *dst = x + y;
            }
            rms(&b.h[at.clone()], &mut b.normed[at]);
        }
        b.gated.resize(rows * FFN, 0.0);
        let fused = self.w13.linear_glu(&b.normed, rows, &mut b.gated, scratch, simd)?;
        debug_assert!(fused, "draft W13 GLU uses fused path for <= 32 rows");
        self.w2.linear(&b.gated, rows, &mut b.projected, scratch, simd)?;
        for (x, y) in b.h.iter_mut().zip(&b.projected) {
            *x += y;
        }
        kernels::rms_norm(&b.h, &mut b.normed, DIM, 1e-5, Some(&self.norm));
        b.logits.resize(rows * self.vocab.len(), 0.0);
        self.head
            .logits_rows(&b.normed, rows, &mut b.low, &mut b.logits, scratch, simd)
    }

    /// Propose up to `limit` linear draft tokens from `st` into `out`.
    #[cfg(test)]
    pub(crate) fn draft(
        &self,
        st: &mut DraftState,
        limit: usize,
        embed: &impl EmbedRow,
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

    /// Propose up to `limit` linear chain tokens without updating backoff counters.
    #[cfg(test)]
    fn draft_chain(
        &self,
        st: &mut DraftState,
        limit: usize,
        embed: &impl EmbedRow,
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
                st.buf.qkv.resize(QKV, 0.0);
                st.buf.qkv[..k].copy_from_slice(&st.query);
            } else {
                self.qkv(st, 1, &hidden, |_| token, embed, pos, simd)?;
            }
            if j > 1 {
                let (keys, values) = (&mut st.buf.chain_keys, &mut st.buf.chain_values);
                keys.extend_from_slice(&st.buf.qkv[k..k + KV_WIDTH]);
                values.extend_from_slice(&st.buf.qkv[k + KV_WIDTH..k + 2 * KV_WIDTH]);
            }
            attend::attend(st, base + 1, simd);
            let res = self.forward_block_rows(1, |_| &hidden, &mut st.buf, &mut st.scratch, simd);
            if let Err(e) = res {
                st.buf.chain_hidden = hidden;
                return Err(e);
            }
            let (best, p) = attend::top_probability(&st.buf.logits, simd);
            path *= p;
            let score = if path_gate { path } else { p };
            if !score.is_finite() || score < confidence {
                break;
            }
            token = self.vocab[best];
            out.push(token);
            std::mem::swap(&mut hidden, &mut st.buf.h);
        }
        st.buf.chain_hidden = hidden;
        Ok(())
    }

    /// Record verified positions in order in one `fc` + `qkv` weight pass.
    /// `features(p, r)` holds the target hidden states for `tokens_per_page[p][r]`.
    pub(crate) fn push_rows<'f>(
        &self,
        rows: DraftRows<'_>,
        features: impl Fn(usize, usize) -> &'f [f32],
        embedding: &impl EmbedRow,
        simd: Simd,
    ) -> Result<()> {
        let single_tokens;
        let (states, tokens_per_page, mut work) = match rows {
            DraftRows::Single(state, tokens) => {
                single_tokens = [tokens];
                (std::slice::from_mut(state), single_tokens.as_slice(), None)
            }
            DraftRows::Batch(states, tokens, work) => {
                let work = (states.len() > 1).then_some(work);
                (states, tokens, work)
            }
        };
        debug_assert_eq!(states.len(), tokens_per_page.len());
        let total_rows: usize = tokens_per_page.iter().map(|t| t.len()).sum();
        if total_rows == 0 {
            return Ok(());
        }
        let (b, scratch) = if let Some(work) = work.as_deref_mut() {
            (&mut work.buf, &mut work.scratch)
        } else {
            let st = &mut states[0];
            (&mut st.buf, &mut st.scratch)
        };
        let width = self.layers.len() * DIM;
        b.fused_in.resize(total_rows * width, 0.0);
        let mut flat_row = 0;
        for (p, tokens) in tokens_per_page.iter().enumerate() {
            for r in 0..tokens.len() {
                let f = features(p, r);
                ensure!(f.len() == width, "draft head feature shape");
                kernels::rms_norm(f, &mut b.fused_in[flat_row * width..][..width], DIM, f32::EPSILON, None);
                flat_row += 1;
            }
        }
        b.h.resize(total_rows * DIM, 0.0);
        self.fc.linear(&b.fused_in, total_rows, &mut b.h, scratch, simd)?;
        b.a.resize(total_rows * 2 * DIM, 0.0);
        let mut emb_buf = [0.0_f32; DIM];
        flat_row = 0;
        for tokens in tokens_per_page {
            for &tok in *tokens {
                let a = &mut b.a[flat_row * 2 * DIM..(flat_row + 1) * 2 * DIM];
                rms(embedding.embed_row(tok, &mut emb_buf), &mut a[..DIM]);
                rms(&b.h[flat_row * DIM..(flat_row + 1) * DIM], &mut a[DIM..]);
                flat_row += 1;
            }
        }
        b.qkv.resize(total_rows * QKV, 0.0);
        self.qkv.linear(&b.a, total_rows, &mut b.qkv, scratch, simd)?;
        let k = HEADS * HEAD_DIM;
        let mut head = [0.0_f32; HEAD_DIM];
        flat_row = 0;
        for (p, tokens) in tokens_per_page.iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let st = &mut states[p];
            let b = if let Some(work) = work.as_deref_mut() {
                &mut work.buf
            } else {
                &mut st.buf
            };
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

    /// Start a page cache with buffers pre-reserved for up to `max_positions`
    /// verified tokens so warm decode steps do not grow its vectors.
    pub(crate) fn new_state(&self, options: DraftOptions, max_positions: usize) -> DraftState {
        let rank = match &self.head {
            Head::Dense(_) => 0,
            Head::Factored { rank, .. } => *rank,
        };
        let window = if options.window > 0 {
            options.window.min(max_positions)
        } else {
            max_positions
        };
        let mut buf = Buffers::default();
        buf.reserve(
            MAX_TREE,
            self.layers.len(),
            self.vocab.len(),
            rank,
            HEADS * (window + MAX_TREE),
            true,
        );
        DraftState {
            options,
            sink_tokens: self.draft_sink_tokens,
            kv: Kv::with_capacity(options.kv, max_positions),
            len: 0,
            hidden: vec![0.0; DIM],
            token: 0,
            query: vec![0.0; HEADS * HEAD_DIM],
            failures: 0,
            skip: 0,
            scratch: Scratch::default(),
            buf,
        }
    }

    /// Pre-reserve multi-page batch scratch for up to `max_pages` active pages.
    pub(crate) fn reserve_batch_scratch(&self, work: &mut BatchDraftScratch, max_pages: usize, max_positions: usize) {
        let rank = match &self.head {
            Head::Dense(_) => 0,
            Head::Factored { rank, .. } => *rank,
        };
        let max_rows = max_pages.max(1) * MAX_TREE;
        work.buf.reserve(
            max_rows,
            self.layers.len(),
            self.vocab.len(),
            rank,
            max_pages.max(1) * HEADS * max_positions,
            false,
        );
    }

    /// Evaluates the root draft step for `states` in one shared attention
    /// barrier and one multi-row weight pass (`O`, `W13 GLU`, `W2`, `Head`),
    /// leaving row `p`'s root hidden state in `work.buf.h[p * DIM..]` and root
    /// logits in `work.buf.logits[p * vocab_len..]`.
    pub(crate) fn draft_roots_batch(
        &self,
        states: &[DraftState],
        work: &mut BatchDraftScratch,
        simd: Simd,
    ) -> Result<()> {
        let rows = states.len();
        ensure!(rows <= crate::head_screen::MAX_ROWS, "batch draft exceeds MAX_ROWS");
        if rows == 0 {
            return Ok(());
        }
        attend_roots_batch(states, &mut work.buf, simd);
        self.forward_block_rows(rows, |p| &states[p].hidden, &mut work.buf, &mut work.scratch, simd)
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
