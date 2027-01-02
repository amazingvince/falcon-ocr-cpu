//! Per-request KV caches and the forward-pass scratch buffers.
use anyhow::{Context, Result, bail, ensure};

use crate::{
    config::{CacheLayout, ExpMode, ModelConfig, Tuning},
    kernels::{self, Bf16Kv},
};

use super::Model;

/// Allocated once before decode; shrinking active rows never grows these buffers.
pub(crate) struct BatchWorkspace {
    pub(super) hidden: Vec<f32>,
    pub(super) positions: Vec<usize>,
    pub(super) spatial: Vec<[f32; 2]>,
    pub(super) work: Workspace,
}
impl BatchWorkspace {
    /// Reserve scratch for `rows` selections if the model has a screen.
    pub(crate) fn reserve_screened_head(&mut self, model: &Model, rows: usize) {
        self.work.reserve_screened_head(model, rows);
    }
    /// Allocate batch scratch for up to `rows` active requests.
    pub fn new(rows: usize, c: &ModelConfig) -> Self {
        let mut work = Workspace::default();
        work.resize(rows, c);
        work.rope.resize(rows * c.query_dim() / 2, [1., 0.]);

        work.logits.resize(rows * c.vocab_size, 0.);
        Self {
            hidden: vec![0.; rows * c.dim],
            positions: vec![0; rows],
            spatial: vec![[f32::NAN; 2]; rows],
            work,
        }
    }
}

/// Per-request cache, positions and scratch retained across forward passes.
pub(crate) struct Session {
    pub(super) layers: Vec<LayerCache>,
    pub(super) workspace: Workspace,
    pub len: usize,
    pub next_position: usize,
    pub(super) capacity: usize,
    /// The prefill seals each compact layer after its attention.
    pub(super) seal: bool,
    pub(super) image_start: usize,
    pub(super) image_end: usize,
    pub(super) simd: kernels::Simd,
    /// Prefill exp of this request (`RunnerConfig::exp`).
    pub(super) exp: ExpMode,
    /// Experiment knobs of this request (`RunnerConfig::tuning`).
    pub(super) tuning: Tuning,
    /// Hidden states after chosen layers for a trained draft head, when enabled.
    pub(super) features: Option<FeatureCapture>,
}

/// Hidden states after chosen layers for the rows of the latest forward
/// pass (only the last row of a prefill), for a trained draft head: row `r`
/// holds the chosen layers' outputs side by side (`layers * dim` values).
pub(crate) struct FeatureCapture {
    layers: Vec<usize>,
    dim: usize,
    rows: usize,
    data: Vec<f32>,
}
impl FeatureCapture {
    /// Size the capture for a forward of `rows` rows (`last_only` keeps only
    /// the final row, as prefill needs).
    pub(super) fn begin(&mut self, rows: usize, dim: usize, last_only: bool) {
        self.dim = dim;
        self.rows = if last_only { 1 } else { rows };
        self.data.resize(self.rows * self.layers.len() * dim, 0.0);
    }
    /// Copy layer `layer`'s output rows `h` (all `rows` of the forward).
    pub(super) fn record(&mut self, layer: usize, h: &[f32], rows: usize) {
        let Some(slot) = self.layers.iter().position(|&l| l == layer) else {
            return;
        };
        let (dim, width) = (self.dim, self.layers.len() * self.dim);
        let first = rows - self.rows;
        for r in 0..self.rows {
            let src = &h[(first + r) * dim..(first + r + 1) * dim];
            self.data[r * width + slot * dim..r * width + (slot + 1) * dim].copy_from_slice(src);
        }
    }
    /// Row `r` of the latest forward (the last row for a prefill).
    pub(crate) fn row(&self, r: usize) -> &[f32] {
        let width = self.layers.len() * self.dim;
        &self.data[r * width..(r + 1) * width]
    }
}
/// A layer's expanded, compact or sealed split-prefix key/value storage.
pub(super) enum LayerCache {
    Split(crate::quant::kv::SplitPrefix),
    Expanded {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Compact {
        prefix_k: Vec<f32>,
        generated_k: Vec<f32>,
        v: Vec<f32>,
        prefix_len: usize,
    },
}
impl LayerCache {
    /// Prompt length of a compact cache (`None` for other layouts).
    pub(super) fn compact_prefix_len(&self) -> Option<usize> {
        match self {
            Self::Compact { prefix_len, .. } => Some(*prefix_len),
            _ => None,
        }
    }
    /// Whether this layer is an empty unsealed compact cache expecting `rows` prefix rows.
    pub(super) fn is_empty_compact_prefix(&self, rows: usize) -> bool {
        matches!(
            self,
            Self::Compact {
                prefix_k,
                generated_k,
                v,
                prefix_len,
            } if *prefix_len == rows && prefix_k.is_empty() && generated_k.is_empty() && v.is_empty()
        )
    }
    /// Append expanded rows, retaining unique GQA heads where possible.
    /// `offset` is the first row's cache position.
    pub(super) fn append(&mut self, k: &[f32], v: &[f32], offset: usize, c: &ModelConfig) {
        match self {
            Self::Split(cache) => cache.append(k, v),
            Self::Expanded { k: keys, v: values } => {
                keys.extend_from_slice(k);
                values.extend_from_slice(v);
            }
            Self::Compact {
                prefix_k,
                generated_k,
                v: values,
                prefix_len,
            } => {
                let prefix_rows = prefix_len.saturating_sub(offset).min(k.len() / c.query_dim());
                let prefix_elements = prefix_rows * c.query_dim();
                prefix_k.extend_from_slice(&k[..prefix_elements]);
                append_unique_heads(generated_k, &k[prefix_elements..], c);
                append_unique_heads(values, v, c);
            }
        }
    }

    /// Compute attention over the cached rows into `output`. A split cache
    /// requires queries beyond the image interval and panics otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &self,
        q: &[f32],
        rows: usize,
        total_len: usize,
        c: &ModelConfig,
        geometry: kernels::Geometry,
        sinks: &[f32],
        output: &mut [f32],
        simd: kernels::Simd,
        bf16: Option<Bf16Kv<'_>>,
        options: kernels::PrefillOptions,
    ) {
        match self {
            Self::Split(cache) => {
                assert!(
                    geometry.query_offset >= geometry.image_end,
                    "cannot treat a partial image as causal decode"
                );
                if rows == 1 {
                    cache.attention_decode(q, total_len, sinks, output, simd);
                } else {
                    // Draft verification: rows are the newest text positions.
                    cache.attention_decode_rows(q, rows, sinks, output, simd);
                }
            }
            Self::Expanded { k, v } => {
                let kv = kernels::CompactKv::expanded(k, v, total_len, c.n_heads, c.head_dim);
                kernels::attention_with_simd(q, &kv, rows, geometry, sinks, output, simd)
            }
            Self::Compact {
                prefix_k,
                generated_k,
                v,
                ..
            } => {
                let kv = kernels::CompactKv {
                    prefix_k,
                    generated_k,
                    v,
                    prefix_len: prefix_k.len() / c.query_dim(),
                    total_len,
                    n_heads: c.n_heads,
                    n_kv_heads: c.n_kv_heads,
                    head_dim: c.head_dim,
                };
                if let Some(bf16) = bf16
                    && generated_k.is_empty()
                    && kernels::attention_prefill_bf16(q, &kv, rows, geometry, sinks, output, bf16, options)
                {
                    return;
                }
                kernels::attention_with(q, &kv, rows, geometry, sinks, output, simd, options)
            }
        }
    }

    /// Tree-masked attention for speculative verification on a split cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_tree(
        &self,
        q: &[f32],
        rows: usize,
        masks: &[u8],
        geometry: kernels::Geometry,
        sinks: &[f32],
        output: &mut [f32],
        simd: kernels::Simd,
    ) {
        match self {
            Self::Split(cache) => {
                assert!(
                    geometry.query_offset >= geometry.image_end,
                    "cannot treat a partial image as causal decode"
                );
                cache.attention_decode_tree(q, rows, masks, sinks, output, simd);
            }
            _ => panic!("tree speculative verification requires a split cache"),
        }
    }
}

/// Store one original GQA head from each duplicated group. This runs after the
/// same normalization and rotation as expanded storage, preserving tensor bits.
fn append_unique_heads(output: &mut Vec<f32>, expanded: &[f32], c: &ModelConfig) {
    let group_width = (c.n_heads / c.n_kv_heads) * c.head_dim;
    for group in expanded.chunks_exact(group_width) {
        debug_assert!(
            group.chunks_exact(c.head_dim).all(|head| {
                head.iter()
                    .zip(&group[..c.head_dim])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            }),
            "compact cache requires identical duplicated heads"
        );
        output.extend_from_slice(&group[..c.head_dim]);
    }
}
/// Resolved sealed KV record format for layer `i`, honoring `tuning.kv_q8_layers`.
pub(super) fn layer_kv_format(i: usize, mode: crate::quant::Kv, tuning: &Tuning) -> crate::quant::Kv {
    let q8 = tuning
        .kv_q8_layers
        .checked_shr(i as u32)
        .is_some_and(|mask| mask & 1 != 0);
    if q8 { crate::quant::Kv::Q8 } else { mode }
}

/// Whether sealed decode attention uses the polynomial exp for cache mode `mode`
/// (selected by the session's cache mode, not a per-layer Q8 override).
pub(super) fn layer_fast_exp(mode: crate::quant::Kv, exp: ExpMode, tuning: &Tuning) -> bool {
    crate::quant::kv::default_fast_exp(mode, exp == ExpMode::Fast, tuning.decode_fast_exp)
}

/// Seal one complete layer prefix and pass its FP32 buffers to the next
/// compact layer. Returns the layer's allocated bytes before and after.
#[allow(clippy::too_many_arguments)]
pub(super) fn seal_layer(
    layers: &mut [LayerCache],
    i: usize,
    filled: usize,
    capacity: usize,
    c: &ModelConfig,
    mode: crate::quant::Kv,
    exp: ExpMode,
    tuning: &Tuning,
    simd: kernels::Simd,
    shared_patch_range: Option<(usize, usize)>,
) -> Result<(usize, usize)> {
    if mode == crate::quant::Kv::Compact {
        return Ok((0, 0));
    }
    let LayerCache::Compact {
        prefix_k,
        generated_k,
        v,
        prefix_len,
    } = &mut layers[i]
    else {
        bail!("prefix sealing requires an unsealed compact cache");
    };
    ensure!(
        filled == *prefix_len,
        "seal only a complete prefix, before any text decode"
    );
    let before = 4 * (prefix_k.capacity() + generated_k.capacity() + v.capacity());
    let format = layer_kv_format(i, mode, tuning);
    let packed = if let Some((patch_start, patch_end)) = shared_patch_range {
        crate::quant::kv::SplitPrefix::from_compact_control_slice_with_simd(
            prefix_k,
            v,
            *prefix_len,
            patch_start,
            patch_end,
            capacity,
            c,
            format,
            tuning.split_chunks,
            simd,
        )?
    } else {
        crate::quant::kv::SplitPrefix::from_compact_with_simd(
            prefix_k,
            v,
            *prefix_len,
            capacity,
            c,
            format,
            tuning.split_chunks,
            simd,
        )?
    }
    .with_fast_exp(layer_fast_exp(mode, exp, tuning));
    let after = packed.bytes();
    let mut keys = std::mem::take(prefix_k);
    let mut values = std::mem::take(v);
    keys.clear();
    values.clear();
    layers[i] = LayerCache::Split(packed);
    if let Some(LayerCache::Compact { prefix_k, v, .. }) = layers.get_mut(i + 1) {
        *prefix_k = keys;
        *v = values;
    }
    Ok((before, after))
}

impl Session {
    /// Drop the newest positions so that `len` remain (rejected draft
    /// tokens). Needs a split cache.
    pub(crate) fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len >= self.image_end && len <= self.len,
            "truncation must keep the prompt"
        );
        let dropped = self.len - len;
        for layer in &mut self.layers {
            match layer {
                LayerCache::Split(cache) => {
                    ensure!(cache.tail_len() >= dropped, "truncation past the prefix");
                    cache.truncate_tail(cache.tail_len() - dropped);
                }
                _ => anyhow::bail!("speculative decoding needs the split cache"),
            }
        }
        self.len = len;
        self.next_position -= dropped;
        Ok(())
    }
    /// Compact accepted tree-speculation nodes starting at `base_len` (whose
    /// RoPE position was `base_pos`): `keep` holds strictly increasing offsets
    /// within the just-appended tree nodes (`keep[0] == 0` for the root token).
    pub(crate) fn compact(&mut self, base_len: usize, base_pos: usize, keep: &[usize]) -> Result<()> {
        ensure!(
            base_len >= self.image_end && base_len <= self.len,
            "compaction must keep the prompt"
        );
        let appended = self.len - base_len;
        ensure!(
            !keep.is_empty() && keep.len() <= appended,
            "invalid tree compaction length"
        );
        for layer in &self.layers {
            match layer {
                LayerCache::Split(cache) => {
                    ensure!(cache.tail_len() >= appended, "compaction past the prefix");
                }
                _ => anyhow::bail!("speculative decoding needs the split cache"),
            }
        }
        for layer in &mut self.layers {
            if let LayerCache::Split(cache) = layer {
                let base_tail = cache.tail_len() - appended;
                cache.compact_tail(base_tail, keep);
            }
        }
        self.len = base_len + keep.len();
        self.next_position = base_pos + keep.len();
        Ok(())
    }
    /// Whether every layer uses the split cache (required by `truncate`).
    pub(crate) fn is_split(&self) -> bool {
        self.layers.iter().all(|l| matches!(l, LayerCache::Split(_)))
    }
    /// Resolved SIMD backend of this session.
    pub(crate) fn simd(&self) -> kernels::Simd {
        self.simd
    }
    /// Number of positions still available in the cache.
    pub(crate) fn remaining_capacity(&self) -> usize {
        self.capacity - self.len
    }
    /// Allocated KV payload across layers, including unused vector capacity.
    pub(crate) fn cache_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|c| match c {
                LayerCache::Expanded { k, v } => 4 * (k.capacity() + v.capacity()),
                LayerCache::Compact {
                    prefix_k,
                    generated_k,
                    v,
                    ..
                } => 4 * (prefix_k.capacity() + generated_k.capacity() + v.capacity()),
                LayerCache::Split(c) => c.bytes(),
            })
            .sum()
    }
    /// Release all layer caches and feature captures, returning previously allocated KV bytes.
    pub(crate) fn retire_cache(&mut self) -> usize {
        let bytes = self.cache_bytes();
        self.layers = Vec::new();
        self.features = None;
        self.capacity = 0;
        bytes
    }
    /// Replace prefill scratch with `rows`-row decode buffers, retaining head scratch.
    pub(crate) fn prepare_small_decode(&mut self, c: &ModelConfig, rows: usize) {
        let rows = rows.max(1);
        let head = std::mem::take(&mut self.workspace.head);
        let selected = std::mem::take(&mut self.workspace.selected);
        let margins = std::mem::take(&mut self.workspace.margins);
        let head_rows = std::mem::take(&mut self.workspace.head_rows);
        self.workspace = Workspace::default();
        self.workspace.head = head;
        self.workspace.selected = selected;
        self.workspace.margins = margins;
        self.workspace.head_rows = head_rows;
        self.workspace.resize(rows, c);
        self.workspace.rope.resize(rows * c.query_dim() / 2, [1.0, 0.0]);
        self.workspace.logits.resize(rows * c.vocab_size, 0.0);
    }
    /// Reserve screened-head scratch for up to `rows` rows so warm decode steps never allocate.
    pub(crate) fn reserve_screened_head(&mut self, model: &Model, rows: usize) {
        self.workspace.reserve_screened_head(model, rows.max(1));
    }
    /// Sequential batch prefills share one scratch allocation. The preceding
    /// request has already consumed its logits; only its KV cache is retained.
    pub(crate) fn reuse_workspace_from(&mut self, previous: &mut Self) {
        std::mem::swap(&mut self.workspace, &mut previous.workspace);
    }

    /// Release forward scratch while retaining the request's cache.
    pub(crate) fn release_workspace(&mut self) {
        self.workspace = Workspace::default();
    }

    /// Allocate a cache per layer for a prompt and subsequent generated rows.
    /// Rejects an invalid image interval or prefix, capacity beyond the model
    /// context, and allocation or size-overflow failures. `seal` means the
    /// prefill seals each compact layer after its attention (`seal_layer`):
    /// the first layer's prefix buffers then pass from layer to layer, and
    /// nothing else is reserved.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c: &ModelConfig,
        capacity: usize,
        prefix_len: usize,
        image_start: usize,
        image_end: usize,
        simd: kernels::Simd,
        cache_layout: CacheLayout,
        seal: bool,
        exp: ExpMode,
        tuning: Tuning,
    ) -> Result<Self> {
        ensure!(capacity <= c.max_seq_len, "capacity exceeds model context");
        ensure!(
            prefix_len > 0 && prefix_len <= capacity && image_start < image_end && image_end < prefix_len,
            "invalid cache prefix or image interval"
        );
        let reserve = |rows: usize, width: usize| -> Result<Vec<f32>> {
            let elements = rows.checked_mul(width).context("cache size overflow")?;
            let mut values = Vec::new();
            values.try_reserve_exact(elements).context("allocate KV cache")?;
            Ok(values)
        };
        let mut layers = Vec::new();
        for i in 0..c.n_layers {
            layers.push(match cache_layout {
                CacheLayout::Expanded => LayerCache::Expanded {
                    k: reserve(capacity, c.query_dim())?,
                    v: reserve(capacity, c.query_dim())?,
                },
                CacheLayout::Compact => {
                    if seal && i == 0 {
                        let _ = prefix_len.checked_mul(c.query_dim()).context("cache size overflow")?;
                    }
                    let prefix_rows = if seal { 0 } else { prefix_len };
                    let generated_rows = if seal { 0 } else { capacity - prefix_len };
                    LayerCache::Compact {
                        prefix_k: reserve(prefix_rows, c.query_dim())?,
                        generated_k: reserve(generated_rows, c.kv_dim())?,
                        v: reserve(prefix_rows + generated_rows, c.kv_dim())?,
                        prefix_len,
                    }
                }
            });
        }
        Ok(Self {
            layers,
            workspace: Workspace::default(),
            len: 0,
            next_position: 0,
            capacity,
            seal,
            image_start,
            image_end,
            simd,
            exp,
            tuning,
            features: None,
        })
    }
    /// Capture the outputs of `layers` on every forward (for a draft head).
    pub(crate) fn capture_features(&mut self, layers: &[usize], dim: usize) {
        self.features = Some(FeatureCapture {
            layers: layers.to_vec(),
            dim,
            rows: 0,
            data: Vec::with_capacity(crate::head_screen::MAX_ROWS * layers.len() * dim),
        });
    }
    /// Captured layer outputs, if feature capture has been enabled.
    pub(crate) fn features(&self) -> Option<&FeatureCapture> {
        self.features.as_ref()
    }
}

/// Reusable intermediate buffers for a forward pass.
#[derive(Default)]
pub(super) struct Workspace {
    pub(super) quant_scratch: crate::quant::linear::Scratch,
    pub(super) normalized: Vec<f32>,
    pub(super) qkv: Vec<f32>,
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    pub(super) attn: Vec<f32>,
    pub(super) projected: Vec<f32>,
    pub(super) ffn_packed: Vec<f32>,
    pub(super) gated: Vec<f32>,
    pub(super) logits: Vec<f32>,
    pub(super) rope: Vec<[f32; 2]>,
    /// Screened-head scratch and per-row selected tokens; reserved before decode.
    pub(super) head: crate::head_screen::HeadScratch,
    pub(super) selected: Vec<u32>,
    /// Per-row `L_top1 - L_top2` margins from probed screened-head steps.
    pub(super) margins: Vec<f32>,
    /// Per-row screened-head scratch for draft verification.
    pub(super) head_rows: Vec<crate::head_screen::HeadScratch>,
    /// Per-row RMS-norm factors folded into prefill GEMMs.
    pub(super) row_scale: Vec<f32>,
    /// One layer's prefill keys and value pairs in the BF16 attention
    /// layouts, written by the fused QKV pass or converted by the kernel.
    pub(super) bf16_keys: Vec<u32>,
    pub(super) bf16_values: Vec<u32>,
}

fn sized(buffer: &mut Vec<f32>, len: usize) {
    if buffer.is_empty() {
        *buffer = vec![0.0; len];
    } else {
        buffer.resize(len, 0.0);
    }
}

impl Workspace {
    fn reserve_screened_head(&mut self, model: &Model, rows: usize) {
        if let Some(head) = model.screened.get() {
            self.head.reserve(head);
            if self.selected.len() < rows {
                self.selected.resize(rows, 0);
            }
            if self.margins.len() < rows {
                self.margins.resize(rows, f32::NAN);
            }
            if rows > 1 {
                let slots = rows.min(crate::head_screen::MAX_ROWS);
                if self.head_rows.len() < slots {
                    self.head_rows.resize_with(slots, Default::default);
                }
                for scratch in &mut self.head_rows[..slots] {
                    scratch.reserve(head);
                }
            }
        }
    }
    /// Size the layer intermediates for `rows`; head and RoPE buffers are
    /// managed separately.
    pub(super) fn resize(&mut self, rows: usize, c: &ModelConfig) {
        self.resize_for_kernel(rows, c, false);
    }

    /// Fused panel prefill bypasses five intermediates. Keep a small decode
    /// reserve, including the final normalization row needed after prefill.
    pub(super) fn resize_for_kernel(&mut self, rows: usize, c: &ModelConfig, fused_panel: bool) {
        let scratch = if fused_panel {
            rows.min(crate::head_screen::MAX_ROWS)
        } else {
            rows
        };
        sized(&mut self.normalized, scratch * c.dim);
        sized(&mut self.qkv, rows * (c.query_dim() + 2 * c.kv_dim()));
        sized(&mut self.q, rows * c.query_dim());
        sized(&mut self.k, scratch * c.query_dim());
        sized(&mut self.v, scratch * c.query_dim());
        sized(&mut self.attn, rows * c.query_dim());
        sized(&mut self.projected, scratch * c.dim);
        sized(&mut self.ffn_packed, scratch * 2 * c.ffn_dim);
        sized(&mut self.gated, rows * c.ffn_dim);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Kv, kv::SplitPrefix};

    #[test]
    fn panel_workspace_can_return_to_full_and_small_decode_shapes() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let mut w = Workspace::default();
        w.resize_for_kernel(128, &c, true);
        let scratch =
            |w: &Workspace| w.normalized.len() + w.k.len() + w.v.len() + w.projected.len() + w.ffn_packed.len();
        assert_eq!(scratch(&w), crate::head_screen::MAX_ROWS * 8192);
        assert_eq!(w.q.len(), 128 * c.query_dim());
        assert_eq!(w.gated.len(), 128 * c.ffn_dim);
        w.resize(128, &c);
        assert_eq!(scratch(&w), 128 * 8192);
        w.resize(3, &c);
        assert_eq!(scratch(&w), 3 * 8192);
    }

    #[test]
    fn compact_validates_every_layer_before_mutating_any() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let pk = vec![0.0f32; c.query_dim()];
        let pv = vec![0.0f32; c.kv_dim()];
        let mut l0 = SplitPrefix::from_compact(&pk, &pv, 1, 16, &c, Kv::F32Split, None).unwrap();
        let mut l1 = SplitPrefix::from_compact(&pk, &pv, 1, 16, &c, Kv::F32Split, None).unwrap();
        let row = vec![0.25f32; c.query_dim()];
        for _ in 0..3 {
            l0.append(&row, &row);
        }
        // Layer 1 has only 1 tail position, fewer than `appended = 3`.
        l1.append(&row, &row);

        let mut session = Session {
            layers: vec![LayerCache::Split(l0), LayerCache::Split(l1)],
            workspace: Workspace::default(),
            len: 4,
            next_position: 4,
            capacity: 16,
            seal: false,
            image_start: 0,
            image_end: 1,
            simd: kernels::Simd::Scalar,
            exp: ExpMode::Fast,
            tuning: Tuning::default(),
            features: None,
        };
        assert!(session.compact(1, 1, &[0, 2]).is_err());
        let LayerCache::Split(after_l0) = &session.layers[0] else {
            unreachable!()
        };
        assert_eq!(after_l0.tail_len(), 3, "layer 0 must stay untouched when layer 1 fails");
        assert_eq!((session.len, session.next_position), (4, 4));
    }
}
