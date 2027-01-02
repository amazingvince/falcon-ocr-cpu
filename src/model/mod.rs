//! Model loading, per-request state and forward execution.

use std::{
    ops::Range,
    sync::{Arc, OnceLock},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;

use crate::{
    config::{ModelConfig, WeightLayout},
    head_screen::Screened,
    kernels::{self, Bf16Kv},
    packed_kernels::PhasePackedLinear,
    trace::Trace,
};

mod body;
mod cache;
mod fused;
mod keep;
mod load;
mod packed;
#[cfg(test)]
mod pool_tests;
mod profile;
mod rope;
mod unified;

pub use unified::{
    DEFAULT_UNIFIED_TAU, UNIFIED_DROP_THRESHOLDS, UNIFIED_PACK_FORMAT, UnifiedDropMode, UnifiedExtras,
    UnifiedPatchRanker, UnifiedResRouter,
};

use cache::LayerCache;
pub(crate) use cache::{BatchWorkspace, Session};
pub(crate) use keep::{keeps_body_fp32, rounds_body_to_nearest};
pub use load::{MemoryReport, QatOverlayFacts};
pub(crate) use load::{overlay_facts, packed_w4_matrix};
pub(crate) use packed::packed_facts;
pub use packed::{PACKED_FORMAT, PACKED_FORMAT_EXCEPTIONS, PACKED_FORMAT_FP32, PACKED_FORMAT_W4};

/// Where a model's weights came from.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum WeightsSource {
    /// A kernel-ready file written by `pack`.
    Packed {
        /// Path to the packed safetensors file.
        #[serde(serialize_with = "crate::lossy::path")]
        path: std::path::PathBuf,
    },
    /// The FP32 checkpoint directory; quantized profiles are built at load
    /// from the GPTQ `overlay`, or round-to-nearest (`rtn`).
    Checkpoint {
        /// Checkpoint directory containing `config.json` and `model.safetensors`.
        #[serde(serialize_with = "crate::lossy::path")]
        dir: std::path::PathBuf,
        /// Optional quantized weight overlay safetensors path.
        #[serde(serialize_with = "crate::lossy::option")]
        overlay: Option<std::path::PathBuf>,
        /// Whether body weights were quantized round-to-nearest at load without an overlay.
        rtn: bool,
    },
}

impl WeightsSource {
    /// The folder whose tokenizer files (`OcrTokenizer::FILES`) serve this
    /// model: a kernel-ready file's folder when it holds both, otherwise
    /// `model_dir`.
    pub fn tokenizer_dir(&self, model_dir: &std::path::Path) -> std::path::PathBuf {
        let files = crate::tokenizer::OcrTokenizer::FILES;
        if let Self::Packed { path } = self
            && let Some(dir) = path.parent()
            && files.iter().all(|name| dir.join(name).is_file())
        {
            return dir.to_path_buf();
        }
        model_dir.to_path_buf()
    }
}
pub(crate) use profile::{report_decode_phases, report_memory};
pub(crate) use rope::{image_range, positions};

use fused::{fused_prefix_rows, fused_prefix_rows_sealed, panel_out_ffn, panel_qkv};
use profile::{HeadClock, PhaseClock};
use rope::{add_residual, rotary_factors, split_norm_rope};

/// Tensor slice or quantized projection handle within [`Model`].
#[derive(Clone)]
struct Weight {
    /// Byte range within [`Model::map`] when stored unquantized (`0..0` for quantized-only matrices).
    range: Range<usize>,
    /// Optional quantized linear matrix replacing the dense slice.
    quantized: Option<Arc<crate::quant::linear::QuantLinear>>,
    /// Whether the dense slice in [`Model::map`] stores `BF16` words (`true`) rather than `F32` (`false`).
    bf16: bool,
}
/// Storage representation of `tok_embeddings` inside [`Model`].
#[derive(Clone)]
enum EmbeddingWeight {
    /// Unquantized row-major `[vocab_size, dim]` weights (`F32` when `!bf16`, `BF16` when `bf16`).
    Dense(Weight),
    /// Zero-copy symmetric group-64 INT8 embeddings backed directly by [`Model::map`],
    /// with optional sorted protected BF16 rows (`tok_embeddings.prot_ids` + `prot_bf16`).
    Int8G64 {
        /// Byte range of `tok_embeddings.qweight` (`I8`, `[vocab_size, dim]`).
        q_range: Range<usize>,
        /// Byte range of `tok_embeddings.scales` (`BF16` or `F32`, `[vocab_size, dim / 64]`).
        scale_range: Range<usize>,
        /// Whether `tok_embeddings.scales` stores `BF16` (`true`) or `F32` (`false`) scalars.
        scale_bf16: bool,
        /// Optional `(prot_ids I32 range, prot_bf16 BF16 range)` overriding critical tokens in BF16.
        prot: Option<(Range<usize>, Range<usize>)>,
    },
}
/// Per-layer transformer weights.
struct Layer {
    /// Fused query/key/value projection (`[q_dim + 2 * kv_dim, dim]`).
    qkv: Weight,
    /// Attention output projection (`[dim, q_dim]`).
    wo: Weight,
    /// Fused gate/up FFN projection (`[2 * ffn_dim, dim]`).
    w13: Weight,
    /// Down FFN projection (`[dim, ffn_dim]`).
    w2: Weight,
    /// Per-head attention sink logits (`[n_heads]`).
    sinks: Weight,
}
/// Phase-packed FP32 copies of one transformer layer's matrices for AVX2 batch decode.
struct PackedLayer {
    /// Phase-packed fused QKV projection.
    qkv: PhasePackedLinear,
    /// Phase-packed attention output projection.
    wo: PhasePackedLinear,
    /// Phase-packed FFN gate/up projection.
    w13: PhasePackedLinear,
    /// Phase-packed FFN down projection.
    w2: PhasePackedLinear,
}
/// Lazily constructed phase-packed FP32 copies shared across sessions on a [`Model`].
struct PackedWeights {
    /// Per-layer phase-packed projections.
    layers: Vec<PackedLayer>,
    /// Optional phase-packed vocabulary head (`None` when `output.weight` is BF16).
    output: Option<PhasePackedLinear>,
    /// Total additional resident bytes occupied by the packed copies.
    tensor_bytes: usize,
    /// Wall-clock milliseconds spent packing weights.
    packing_ms: f64,
}

/// Checkpoint bytes: the read-only file mapping, an owned copy whose
/// tensors were rounded (`Model::round_weights_to_bf16`), or the mapping
/// with the few tensors that replace its own kept beside it.
enum Store {
    /// Read-only memory-mapped checkpoint or packed safetensors file.
    Mapped(Arc<Mmap>),
    /// 4-byte aligned copy of the whole file.
    Owned(Vec<u32>),
    /// The mapping, untouched, and the tensors that replace some of its own
    /// ([`Store::put`]). A byte range at or past the mapping's length rounded
    /// up to 4 is in `tail`, so the tensors nothing reads are never copied
    /// and their pages never loaded.
    Patched {
        /// The read-only file mapping.
        map: Arc<Mmap>,
        /// The replacing tensors, one after another.
        tail: Vec<u32>,
    },
}
impl Store {
    /// The bytes of `range`, a tensor's range or part of one.
    fn slice(&self, range: Range<usize>) -> &[u8] {
        match self {
            Store::Mapped(map) => &map[range],
            Store::Owned(words) => &bytemuck::cast_slice(words)[range],
            Store::Patched { map, tail } => {
                let base = map.len().next_multiple_of(4);
                if range.start >= base {
                    &bytemuck::cast_slice(tail)[range.start - base..range.end - base]
                } else {
                    &map[range]
                }
            }
        }
    }

    /// Bytes the ranges address: the file's, and those of replaced tensors.
    fn len(&self) -> usize {
        match self {
            Store::Mapped(map) => map.len(),
            Store::Owned(words) => words.len() * 4,
            Store::Patched { map, tail } => map.len().next_multiple_of(4) + tail.len() * 4,
        }
    }

    /// A 4-byte aligned copy of everything, in which every range still
    /// addresses its tensor. It makes the whole file resident.
    fn to_words(&self) -> Vec<u32> {
        let widen = |bytes: &[u8]| {
            let mut words = vec![0u32; bytes.len().div_ceil(4)];
            bytemuck::cast_slice_mut::<u32, u8>(&mut words)[..bytes.len()].copy_from_slice(bytes);
            words
        };
        match self {
            Store::Mapped(map) => widen(map),
            Store::Owned(words) => words.clone(),
            Store::Patched { map, tail } => {
                let mut words = widen(map);
                words.extend_from_slice(tail);
                words
            }
        }
    }

    /// Replace the 4-byte-word tensor at `range` with `words`, of the same
    /// length. An owned copy is changed in place; a mapping is left as it is
    /// and `range` moved to the copy kept beside it.
    fn put(&mut self, range: &mut Range<usize>, words: &[u32]) {
        debug_assert_eq!(range.len(), words.len() * 4, "replacement tensor length mismatch");
        if let Store::Mapped(map) = self {
            *self = Store::Patched {
                map: map.clone(),
                tail: Vec::new(),
            };
        }
        match self {
            Store::Owned(owned) => owned[range.start / 4..range.end / 4].copy_from_slice(words),
            Store::Patched { map, tail } => {
                let start = map.len().next_multiple_of(4) + tail.len() * 4;
                tail.extend_from_slice(words);
                *range = start..start + words.len() * 4;
            }
            Store::Mapped(_) => unreachable!("a mapping was made patched above"),
        }
    }
}

/// Native 11-scan LastKV configuration attached to a unified-pack [`Model`].
pub(crate) struct LastKvConfig {
    /// Donor layer index (`21`) whose sealed image-patch records (`[5..5+P)`) are shared.
    pub(crate) donor: usize,
    /// Per-layer folded FP32 LastKV map (`[16, 2, 65, 64]` flattened), `Some` on shared reader layers (`1..=9, 15, 19`).
    pub(crate) maps: Vec<Option<Arc<[f32]>>>,
}

/// An immutable checkpoint. Keep its backing file unchanged while the model is loaded.
pub struct Model {
    /// Validated model architecture and tokenizer/image token IDs.
    pub(crate) config: ModelConfig,
    /// Backing mapped or owned byte store for dense tensors.
    map: Store,
    /// Token embedding table (`F32`, `BF16`, or zero-copy `Int8G64`).
    embedding: EmbeddingWeight,
    /// Vision patch linear projector (`[dim, patch_dim]`).
    projector: Weight,
    /// Final RMS normalization scale vector (`[dim]`).
    norm: Weight,
    /// Vocabulary output head (`[vocab_size, dim]`).
    output: Weight,
    /// Spatial 2D RoPE golden frequency table.
    golden: Weight,
    /// Precomputed 1D temporal RoPE `(cos, sin)` factors up to `max_seq_len`.
    temporal: Vec<[f32; 2]>,
    /// Transformer body layers.
    layers: Vec<Layer>,
    /// Lazily initialized phase-packed FP32 weights for AVX2 batch decode.
    packed: OnceLock<PackedWeights>,
    /// Lazily initialized exact INT8 screened vocabulary head.
    screened: OnceLock<crate::head_screen::ScreenedHead>,
    /// Active weight and KV quantization profile.
    profile: crate::quant::Profile,
    /// Milliseconds spent quantizing or mapping body weights at load.
    quantize_ms: f64,
    /// SHA-256 of the imported weight overlay, if any.
    overlay_sha256: Option<String>,
    /// Mixed QAT overlay deployment facts (`kv_q8_layers`, byte counts), when applicable.
    pub(crate) qat_overlay: Option<QatOverlayFacts>,
    /// Provenance of the loaded weights.
    source: WeightsSource,
    /// SHA-256 digest of the source checkpoint.
    pub(crate) weights_sha256: String,
    /// Whether pinned checkpoint SHA-256 verification was bypassed (`--allow-unverified-weights`).
    pub(crate) unverified_weights: bool,
    /// Optional 11-scan LastKV shared-donor map config (`Some` for unified QAT packs).
    pub(crate) lastkv: Option<LastKvConfig>,
}

impl Model {
    /// Configuration validated when the model was loaded.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    /// SHA-256 identifying the source checkpoint weights.
    pub fn weights_sha256(&self) -> &str {
        &self.weights_sha256
    }
    /// Where the weights came from.
    pub fn source(&self) -> &WeightsSource {
        &self.source
    }
    /// SHA-256 of the W8 overlay the body was imported from, if any.
    pub fn overlay_sha256(&self) -> Option<&str> {
        self.overlay_sha256.as_deref()
    }
    /// Actual additional shared tensor payload, excluding allocator metadata.
    /// This remains resident if another Runner on this Model enabled packing.
    pub fn packed_weight_bytes(&self) -> usize {
        self.packed.get().map_or(0, |p| p.tensor_bytes)
    }
    /// Build and verify the INT8 screen of the vocabulary head once per model.
    /// Greedy selection through it is exact; see `head_screen`.
    pub fn prepare_screened_head(&self) -> Result<()> {
        if self.screened.get().is_none() {
            let c = &self.config;
            let head = if self.output.bf16 {
                crate::head_screen::ScreenedHead::build_bf16(self.w16(&self.output), c.vocab_size, c.dim)?
            } else {
                crate::head_screen::ScreenedHead::build(self.w(&self.output), c.vocab_size, c.dim)?
            };
            let _ = self.screened.set(head);
        }
        Ok(())
    }
    /// Whether `output.weight` is stored as `Dtype::BF16`.
    pub(crate) fn output_bf16(&self) -> bool {
        self.output.bf16
    }
    /// Payload of the INT8 head screen, or zero if it was never prepared.
    pub fn screened_head_bytes(&self) -> usize {
        self.screened.get().map_or(0, |h| h.payload_bytes())
    }
    /// Time spent constructing the one shared packed copy, or zero if absent.
    pub fn weight_packing_ms(&self) -> f64 {
        self.packed.get().map_or(0.0, |p| p.packing_ms)
    }
    /// Lazily pack the FP32 body and output matrices once for phase execution.
    pub(crate) fn prepare_phase_packed(&self) {
        self.packed.get_or_init(|| {
            let started = Instant::now();
            let c = &self.config;
            let layers: Vec<_> = self
                .layers
                .iter()
                .map(|layer| PackedLayer {
                    qkv: PhasePackedLinear::new(self.w(&layer.qkv), c.dim, c.query_dim() + 2 * c.kv_dim()),
                    wo: PhasePackedLinear::new(self.w(&layer.wo), c.query_dim(), c.dim),
                    w13: PhasePackedLinear::new(self.w(&layer.w13), c.dim, 2 * c.ffn_dim),
                    w2: PhasePackedLinear::new(self.w(&layer.w2), c.ffn_dim, c.dim),
                })
                .collect();
            let output = (!self.output.bf16).then(|| PhasePackedLinear::new(self.w(&self.output), c.dim, c.vocab_size));
            let tensor_bytes = output.as_ref().map_or(0, PhasePackedLinear::packed_weight_bytes)
                + layers
                    .iter()
                    .map(|layer| {
                        layer.qkv.packed_weight_bytes()
                            + layer.wo.packed_weight_bytes()
                            + layer.w13.packed_weight_bytes()
                            + layer.w2.packed_weight_bytes()
                    })
                    .sum::<usize>();
            PackedWeights {
                layers,
                output,
                tensor_bytes,
                packing_ms: started.elapsed().as_secs_f64() * 1000.0,
            }
        });
    }

    /// Project `rows` activation rows through `w` (`QuantLinear`, `BF16`, or `F32` / phase-packed).
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        input: &[f32],
        rows: usize,
        input_dim: usize,
        w: &Weight,
        packed: Option<&PhasePackedLinear>,
        output_dim: usize,
        output: &mut [f32],
        scratch: &mut crate::quant::linear::Scratch,
        simd: kernels::Simd,
    ) -> Result<()> {
        if let Some(q) = &w.quantized {
            ensure!(
                packed.is_none(),
                "phase-packed FP32 weights cannot override W8 numerical weights"
            );
            q.linear(input, rows, output, scratch, simd)
        } else if w.bf16 {
            ensure!(
                packed.is_none(),
                "phase-packed FP32 weights cannot override BF16 weights"
            );
            kernels::linear_bf16(input, rows, input_dim, self.w16(w), output_dim, output, simd);
            Ok(())
        } else {
            decode_linear(input, rows, input_dim, self.w(w), packed, output_dim, output, simd);
            Ok(())
        }
    }

    /// W13 projection followed by the squared-ReLU gate. FP32 weights with
    /// 1..=12 rows and no phase-packed copy use the fused kernel; every other
    /// case keeps the two original operations. Results are bit-identical.
    #[allow(clippy::too_many_arguments)]
    fn linear_glu(
        &self,
        input: &[f32],
        rows: usize,
        w13: &Weight,
        packed: Option<&PhasePackedLinear>,
        intermediate: &mut [f32],
        gated: &mut [f32],
        scratch: &mut crate::quant::linear::Scratch,
        simd: kernels::Simd,
    ) -> Result<()> {
        let c = &self.config;
        if let Some(q) = &w13.quantized
            && q.linear_glu(input, rows, gated, scratch, simd)?
        {
            return Ok(());
        }
        let packed_rows = packed.is_some() && (2..=crate::packed_kernels::MAX_ROWS).contains(&rows);
        if w13.quantized.is_none()
            && !packed_rows
            && kernels::linear_glu_with_simd(input, rows, c.dim, self.w(w13), c.ffn_dim, gated, simd)
        {
            return Ok(());
        }
        self.linear(
            input,
            rows,
            c.dim,
            w13,
            packed,
            2 * c.ffn_dim,
            intermediate,
            scratch,
            simd,
        )?;
        kernels::squared_relu_gate(intermediate, gated);
        Ok(())
    }

    /// Borrow an FP32 dense weight slice from [`Model::map`].
    fn w(&self, weight: &Weight) -> &[f32] {
        debug_assert!(!weight.bf16, "FP32 view requested for BF16 weight");
        bytemuck::cast_slice(self.map.slice(weight.range.clone()))
    }

    /// Borrow a BF16 dense weight slice (`u16` words) from [`Model::map`].
    fn w16(&self, weight: &Weight) -> &[u16] {
        debug_assert!(weight.bf16, "BF16 view requested for FP32 weight");
        bytemuck::cast_slice(self.map.slice(weight.range.clone()))
    }

    /// Wrap `weight` as [`crate::head_screen::HeadWeights`] (`F32` or `Bf16`).
    fn head_weights(&self, weight: &Weight) -> crate::head_screen::HeadWeights<'_> {
        if weight.bf16 {
            crate::head_screen::HeadWeights::Bf16(self.w16(weight))
        } else {
            crate::head_screen::HeadWeights::F32(self.w(weight))
        }
    }

    /// Dequantize or copy one embedding row for `token` directly into `dst` with zero heap allocations.
    fn unpack_embedding_row(&self, token: u32, dst: &mut [f32]) {
        let d = self.config.dim;
        debug_assert_eq!(dst.len(), d, "embedding destination width mismatch");
        debug_assert!((token as usize) < self.config.vocab_size, "token outside vocabulary");
        match &self.embedding {
            EmbeddingWeight::Dense(w) => {
                let start = token as usize * d;
                if w.bf16 {
                    let row = &self.w16(w)[start..start + d];
                    for (out, &u) in dst.iter_mut().zip(row) {
                        *out = f32::from_bits((u as u32) << 16);
                    }
                } else {
                    dst.copy_from_slice(&self.w(w)[start..start + d]);
                }
            }
            EmbeddingWeight::Int8G64 {
                q_range,
                scale_range,
                scale_bf16,
                prot,
            } => {
                debug_assert!(
                    d.is_multiple_of(64),
                    "INT8 G=64 embedding width must be a multiple of 64"
                );
                if let Some((ids_r, bf16_r)) = prot {
                    let ids: &[i32] = bytemuck::cast_slice(self.map.slice(ids_r.clone()));
                    if let Ok(slot) = ids.binary_search(&(token as i32)) {
                        let bf16s: &[u16] = bytemuck::cast_slice(self.map.slice(bf16_r.clone()));
                        let row = &bf16s[slot * d..(slot + 1) * d];
                        for (out, &u) in dst.iter_mut().zip(row) {
                            *out = f32::from_bits((u as u32) << 16);
                        }
                        return;
                    }
                }
                let tok = token as usize;
                let q_row = self.map.slice(q_range.start + tok * d..q_range.start + (tok + 1) * d);
                let groups = d / 64;
                let scale_stride = if *scale_bf16 { 2 } else { 4 };
                let s_start = scale_range.start + tok * groups * scale_stride;
                let s_bytes = self.map.slice(s_start..s_start + groups * scale_stride);
                if *scale_bf16 {
                    for ((q_grp, s_raw), out_grp) in q_row
                        .chunks_exact(64)
                        .zip(s_bytes.chunks_exact(2))
                        .zip(dst.chunks_exact_mut(64))
                    {
                        let s_bits = (u16::from_le_bytes([s_raw[0], s_raw[1]]) as u32) << 16;
                        let scale = f32::from_bits(s_bits);
                        for (out, &q_byte) in out_grp.iter_mut().zip(q_grp) {
                            *out = (q_byte as i8) as f32 * scale;
                        }
                    }
                } else {
                    for ((q_grp, s_raw), out_grp) in q_row
                        .chunks_exact(64)
                        .zip(s_bytes.chunks_exact(4))
                        .zip(dst.chunks_exact_mut(64))
                    {
                        let scale = f32::from_le_bytes([s_raw[0], s_raw[1], s_raw[2], s_raw[3]]);
                        for (out, &q_byte) in out_grp.iter_mut().zip(q_grp) {
                            *out = (q_byte as i8) as f32 * scale;
                        }
                    }
                }
            }
        }
    }

    /// The input embedding of `token`, borrowed zero-copy when FP32 or unpacked into `scratch` when BF16 or INT8 G=64.
    pub(crate) fn embed_row<'a>(&'a self, token: u32, scratch: &'a mut [f32; 768]) -> &'a [f32] {
        let d = self.config.dim;
        debug_assert!(d <= scratch.len(), "embedding width exceeds 768 scratch");
        assert!((token as usize) < self.config.vocab_size, "token outside vocabulary");
        match &self.embedding {
            EmbeddingWeight::Dense(w) if !w.bf16 => {
                let start = token as usize * d;
                &self.w(w)[start..start + d]
            }
            _ => {
                self.unpack_embedding_row(token, &mut scratch[..d]);
                &scratch[..d]
            }
        }
    }

    /// Fill `h` with token embeddings, substituting projected image patches
    /// when supplied. Returns projection time in milliseconds; rejects invalid
    /// patch dimensions, vocabulary IDs or mismatched image and patch counts.
    pub(crate) fn embed(
        &self,
        tokens: &[u32],
        image_patches: Option<&[f32]>,
        simd: kernels::Simd,
        h: &mut Vec<f32>,
    ) -> Result<f64> {
        let c = &self.config;
        let patches = image_patches.unwrap_or(&[]);
        ensure!(
            patches.len().is_multiple_of(c.patch_dim()),
            "invalid patch tensor length"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < c.vocab_size),
            "token outside vocabulary"
        );
        let patch_count = patches.len() / c.patch_dim();
        if image_patches.is_some() {
            ensure!(
                tokens.iter().filter(|&&t| t == c.img_id).count() == patch_count,
                "image tokens and patches disagree"
            );
        }
        let mut features = vec![0.; patch_count * c.dim];
        let mut image_projection_ms = 0.0;
        if patch_count > 0 {
            let projection_started = Instant::now();
            if let Some(q) = self.projector.quantized.as_deref() {
                q.linear(
                    patches,
                    patch_count,
                    &mut features,
                    &mut crate::quant::linear::Scratch::default(),
                    simd,
                )?;
            } else {
                kernels::linear_with_simd(
                    patches,
                    patch_count,
                    c.patch_dim(),
                    self.w(&self.projector),
                    c.dim,
                    &mut features,
                    simd,
                );
            }
            image_projection_ms = projection_started.elapsed().as_secs_f64() * 1000.0;
        }
        h.resize(tokens.len() * c.dim, 0.);
        let mut image_index = 0;
        for (token, row) in tokens.iter().zip(h.chunks_exact_mut(c.dim)) {
            if *token == c.img_id && image_patches.is_some() {
                row.copy_from_slice(&features[image_index * c.dim..(image_index + 1) * c.dim]);
                image_index += 1;
            } else {
                self.unpack_embedding_row(*token, row);
            }
        }
        Ok(image_projection_ms)
    }

    /// Update the session and return the final row's logits or screened token.
    /// Probe the exact top-two logit margin when `probe_margin` is set.
    /// Tracing always evaluates and records the full logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_next<'s>(
        &self,
        h: &mut [f32],
        positions: &[usize],
        positions_hw: &[[f32; 2]],
        session: &'s mut Session,
        trace: &mut dyn Trace,
        phase: &str,
        screen: bool,
        probe_margin: bool,
    ) -> Result<Next<'s>> {
        self.forward_layers(h, positions, positions_hw, None, session, trace, phase)?;
        let c = &self.config;
        let rows = positions.len();
        // Decode steps only (prefill reports its own phases).
        let _head_clock = if rows == 1 {
            HeadClock::new(rows, session.tuning.phases)
        } else {
            None
        };
        let simd = session.simd;
        let work = &mut session.workspace;
        // Generation needs only the final token's vocabulary projection.
        let last = &h[(rows - 1) * c.dim..];
        let norm = &mut work.normalized[..c.dim];
        kernels::rms_norm(last, norm, c.dim, c.norm_eps, Some(self.w(&self.norm)));
        if screen
            && !trace.enabled()
            && let Some(head) = self.screened.get()
        {
            if self.output.quantized.is_some() {
                if !probe_margin {
                    if work.selected.is_empty() {
                        work.selected.resize(1, 0);
                    }
                    if head.argmax_w8_direct(norm, 1, simd, &mut work.selected[..1]).is_ok() {
                        trace.head_screen(0, false);
                        return Ok(Next::Tokens(&work.selected[..1]));
                    }
                }
            } else {
                let dot = kernels::dot_kernel(simd.resolved());
                let screened = head.select(
                    norm,
                    self.head_weights(&self.output),
                    simd,
                    dot,
                    &mut work.head,
                    probe_margin,
                );
                match screened {
                    Screened::Token {
                        token,
                        verified,
                        margin,
                    } => {
                        trace.head_screen(verified, false);
                        if work.selected.is_empty() {
                            work.selected.resize(1, 0);
                        }
                        work.selected[0] = token;
                        if probe_margin {
                            if work.margins.is_empty() {
                                work.margins.resize(1, f32::NAN);
                            }
                            work.margins[0] = margin.unwrap_or(f32::NAN);
                            return Ok(Next::ProbedTokens {
                                tokens: &work.selected[..1],
                                margins: &work.margins[..1],
                            });
                        }
                        return Ok(Next::Tokens(&work.selected[..1]));
                    }
                    Screened::Fallback { verified } => trace.head_screen(verified, true),
                }
            }
        }
        self.project_logits(work, 0..1, None, simd)?;
        if trace.enabled() {
            trace.tensor(&format!("{phase}.logits"), &[c.vocab_size], &work.logits)?;
        }
        Ok(Next::Logits(&work.logits))
    }

    /// Project the specified normalized hidden rows into `work.logits`.
    fn project_logits(
        &self,
        work: &mut cache::Workspace,
        rows: Range<usize>,
        packed: Option<&PhasePackedLinear>,
        simd: kernels::Simd,
    ) -> Result<()> {
        let c = &self.config;
        let count = rows.len();
        work.logits.resize(count * c.vocab_size, 0.);
        self.linear(
            &work.normalized[rows.start * c.dim..rows.end * c.dim],
            count,
            c.dim,
            &self.output,
            packed,
            c.vocab_size,
            &mut work.logits,
            &mut work.quant_scratch,
            simd,
        )
    }

    /// RMS norm of `h` and the fused QKV projection into `work.qkv`.
    fn project_qkv(
        &self,
        layer: &Layer,
        h: &[f32],
        rows: usize,
        work: &mut cache::Workspace,
        step: &LayerStep<'_>,
        trace: &mut dyn Trace,
    ) -> Result<()> {
        let c = &self.config;
        kernels::rms_norm(h, &mut work.normalized, c.dim, f32::EPSILON, None);
        if step.capture {
            trace.linear_input(step.index, "qkv", rows, &work.normalized);
        }
        self.linear(
            &work.normalized,
            rows,
            c.dim,
            &layer.qkv,
            step.packed.map(|p| &p.qkv),
            c.query_dim() + 2 * c.kv_dim(),
            &mut work.qkv,
            &mut work.quant_scratch,
            step.simd,
        )
    }

    /// The output projection of `work.attn` with its residual, then the
    /// gated FFN with its residual, both into `h`.
    fn attention_out_ffn(
        &self,
        layer: &Layer,
        h: &mut [f32],
        rows: usize,
        work: &mut cache::Workspace,
        step: &LayerStep<'_>,
        trace: &mut dyn Trace,
        clock: &mut PhaseClock,
    ) -> Result<()> {
        let c = &self.config;
        if step.capture {
            trace.linear_input(step.index, "wo", rows, &work.attn);
        }
        self.linear(
            &work.attn,
            rows,
            c.query_dim(),
            &layer.wo,
            step.packed.map(|p| &p.wo),
            c.dim,
            &mut work.projected,
            &mut work.quant_scratch,
            step.simd,
        )?;
        add_residual(h, &work.projected, c.dim);
        clock.mark(5);
        kernels::rms_norm(h, &mut work.normalized, c.dim, f32::EPSILON, None);
        if step.capture {
            trace.linear_input(step.index, "w13", rows, &work.normalized);
        }
        if step.sparse_ffn
            && rows == 1
            && !step.capture
            && step.packed.is_none()
            && let (Some(w13_q), Some(w2_q)) = (&layer.w13.quantized, &layer.w2.quantized)
        {
            w13_q.linear_glu_sparse(&work.normalized, 1, &mut work.gated, &mut work.quant_scratch, step.simd)?;
            clock.mark(6);
            w2_q.linear_sparse_w2(&work.gated, 1, &mut work.projected, &mut work.quant_scratch, step.simd)?;
            add_residual(h, &work.projected, c.dim);
            clock.mark(7);
            return Ok(());
        }
        self.linear_glu(
            &work.normalized,
            rows,
            &layer.w13,
            step.packed.map(|p| &p.w13),
            &mut work.ffn_packed,
            &mut work.gated,
            &mut work.quant_scratch,
            step.simd,
        )?;
        clock.mark(6);
        if step.capture {
            trace.linear_input(step.index, "w2", rows, &work.gated);
        }
        self.linear(
            &work.gated,
            rows,
            c.ffn_dim,
            &layer.w2,
            step.packed.map(|p| &p.w2),
            c.dim,
            &mut work.projected,
            &mut work.quant_scratch,
            step.simd,
        )?;
        add_residual(h, &work.projected, c.dim);
        clock.mark(7);
        Ok(())
    }

    /// Execute all transformer layers for `h` (`rows` rows, optionally masked by `tree_masks`).
    #[allow(clippy::too_many_arguments)]
    fn forward_layers(
        &self,
        h: &mut [f32],
        positions: &[usize],
        positions_hw: &[[f32; 2]],
        tree_masks: Option<&[u8]>,
        session: &mut Session,
        trace: &mut dyn Trace,
        phase: &str,
    ) -> Result<()> {
        let (c, rows) = (&self.config, positions.len());
        ensure!(
            rows > 0 && h.len() == rows * c.dim && positions_hw.len() == rows,
            "invalid forward dimensions"
        );
        ensure!(
            session.len.checked_add(rows).is_some_and(|n| n <= session.capacity),
            "KV context exhausted"
        );
        ensure!(
            positions.iter().all(|&p| p < c.max_seq_len),
            "RoPE position exceeds context"
        );
        let qdim = c.query_dim();
        let (offset, simd, exp, mut tuning) = (session.len, session.simd, session.exp, session.tuning);
        let seal = session.seal && offset == 0;
        if seal {
            tuning.apply_qat_overlay(self.qat_overlay, self.profile.kv)?;
            tuning.check_kv_layers(self.profile.kv, c.n_layers)?;
        }
        ensure!(
            !seal || session.layers[0].compact_prefix_len() == Some(rows),
            "a sealing session must forward its whole prefix first"
        );
        let (mut before, mut after, mut seal_ms) = (0, 0, 0.0);
        let work = &mut session.workspace;
        if let Some(capture) = session.features.as_mut() {
            capture.begin(rows, c.dim, offset == 0 && rows > 1);
        }
        if trace.enabled() {
            trace.tensor(&format!("{phase}.embedding"), &[rows, c.dim], h)?;
        }
        let mut clock = PhaseClock::new(rows, tuning.phases);
        // RoPE factors are shared by all transformer layers.
        rotary_factors(
            c,
            positions,
            positions_hw,
            self.w(&self.golden),
            &self.temporal,
            &mut work.rope,
        );
        clock.mark(0);
        let capture = trace.captures_linear_inputs();
        // Quantized prefill: the RMS norms fold into the GEMM's row packing and
        // the residual adds into its epilogue, with the same per-element
        // operations as the separate passes.
        // `kernels::prefill_plan` alone picks the prefill kernels (`auto::Resolved` reports it).
        let plan = kernels::prefill_plan(self.body_bits(), self.i16_misfit(), simd, &tuning);
        let panel = offset == 0
            && rows > crate::head_screen::MAX_ROWS
            && !capture
            && !trace.enabled()
            && plan.projection != kernels::PrefillProjection::GemmF32;
        // Exactly the whole-prefix fused path below. Other layouts need
        // materialized K/V or unfused projection intermediates.
        let fused_panel = panel
            && rows >= PARALLEL_ROWS
            && session
                .layers
                .iter()
                .all(|layer| layer.compact_prefix_len() == Some(rows));
        work.resize_for_kernel(rows, c, fused_panel);
        let (bf16_attention, fp32_softmax) = plan.softmaxes(panel);
        let geometry = kernels::Geometry::new(offset, session.image_start, session.image_end);
        let prefill_options = kernels::PrefillOptions {
            exp,
            profile: tuning.prefill_profile,
            softmax: bf16_attention.unwrap_or(crate::config::PrefillSoftmax::Online),
            fp32_softmax,
        };
        let bf16_only_attention = bf16_attention.is_some()
            && tree_masks.is_none()
            && kernels::prefill_bf16_only_available(
                rows,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                geometry,
                prefill_options.softmax,
            );
        let fast_exp = cache::layer_fast_exp(self.profile.kv, exp, &tuning);
        let mut stored_bf16;
        for (i, layer) in self.layers.iter().enumerate() {
            let step = LayerStep {
                index: i,
                packed: None,
                simd,
                capture,
                sparse_ffn: tuning.sparse_ffn,
            };
            if panel {
                panel_qkv(c, layer, h, rows, work, plan.projection);
            } else {
                self.project_qkv(layer, h, rows, work, &step, trace)?;
            }
            clock.mark(1);
            // Prefill rows into a compact cache: split, per-head norms, RoPE and
            // the cache append in one pass per row, each element's arithmetic
            // unchanged (`fused_prefix_rows`).
            let fused = rows >= PARALLEL_ROWS
                && !trace.enabled()
                && offset + rows <= session.layers[i].compact_prefix_len().unwrap_or(0);
            // A whole prefix in one call also gets its BF16 attention copies
            // from the same pass.
            stored_bf16 = fused
                && bf16_attention.is_some()
                && offset == 0
                && session.layers[i].compact_prefix_len() == Some(rows)
                && kernels::prefill_bf16_rows_available();
            let patch_range = self
                .lastkv
                .as_ref()
                .and_then(|lkv| lkv.maps.get(i).and_then(|m| m.as_ref()))
                .map(|_| {
                    let p_start = if session.image_end >= session.image_start + 5 {
                        session.image_start + 5
                    } else {
                        session.image_start
                    };
                    (p_start, session.image_end)
                });
            let layer_format = cache::layer_kv_format(i, self.profile.kv, &tuning);
            // When BF16 attention is guaranteed to handle every tile strictly from
            // the pre-converted buffers, seal straight into `LayerCache::Split`
            // from stack-local row scratch and skip FP32 `prefix_k`/`v` entirely.
            let direct_seal = seal
                && stored_bf16
                && bf16_only_attention
                && self.profile.kv != crate::quant::Kv::Compact
                && session.layers[i].is_empty_compact_prefix(rows)
                && crate::quant::kv::can_seal_shape(c, layer_format);
            if direct_seal {
                let started = Instant::now();
                let bytes = fused_prefix_rows_sealed(
                    c,
                    rows,
                    session.capacity,
                    &work.qkv,
                    &work.rope,
                    &mut work.q,
                    &mut session.layers[i],
                    Some((&mut work.bf16_keys, &mut work.bf16_values)),
                    layer_format,
                    tuning.split_chunks,
                    fast_exp,
                    simd,
                    patch_range,
                )?;
                before = before.max(after + bytes.0);
                after += bytes.1;
                seal_ms += started.elapsed().as_secs_f64() * 1000.0;
                clock.mark(9);
            } else if fused {
                let bf16 = stored_bf16.then_some((&mut work.bf16_keys, &mut work.bf16_values));
                fused_prefix_rows(
                    c,
                    rows,
                    &work.qkv,
                    &work.rope,
                    &mut work.q,
                    &mut session.layers[i],
                    bf16,
                    simd,
                );
                clock.mark(2);
            } else {
                split_norm_rope(c, rows, work, rows >= PARALLEL_ROWS);
                if trace.enabled() {
                    trace.tensor(&format!("{phase}.layer.{i}.q"), &[rows, c.n_heads, c.head_dim], &work.q)?;
                    trace.tensor(&format!("{phase}.layer.{i}.k"), &[rows, c.n_heads, c.head_dim], &work.k)?;
                    trace.tensor(&format!("{phase}.layer.{i}.v"), &[rows, c.n_heads, c.head_dim], &work.v)?;
                }
                clock.mark(2);
                session.layers[i].append(&work.k, &work.v, offset, c);
            }
            clock.mark(3);
            let cache = &mut session.layers[i];
            if direct_seal {
                kernels::attention_prefill_bf16_converted(
                    &work.q,
                    &work.bf16_keys,
                    &work.bf16_values,
                    rows,
                    c.n_heads,
                    c.n_kv_heads,
                    c.head_dim,
                    geometry,
                    self.w(&layer.sinks),
                    &mut work.attn,
                    prefill_options,
                );
            } else if let Some(masks) = tree_masks {
                cache.attention_tree(
                    &work.q,
                    rows,
                    masks,
                    geometry,
                    self.w(&layer.sinks),
                    &mut work.attn,
                    simd,
                );
            } else {
                let bf16_kv = if bf16_attention.is_none() {
                    None
                } else if stored_bf16 {
                    Some(Bf16Kv::Converted(&work.bf16_keys, &work.bf16_values))
                } else {
                    Some(Bf16Kv::Convert(&mut work.bf16_keys, &mut work.bf16_values))
                };
                cache.attention(
                    &work.q,
                    rows,
                    offset + rows,
                    c,
                    geometry,
                    self.w(&layer.sinks),
                    &mut work.attn,
                    simd,
                    bf16_kv,
                    prefill_options,
                );
            }
            clock.mark(4);
            if seal && !direct_seal {
                let started = Instant::now();
                let bytes = cache::seal_layer(
                    &mut session.layers,
                    i,
                    rows,
                    session.capacity,
                    c,
                    self.profile.kv,
                    exp,
                    &tuning,
                    simd,
                    patch_range,
                )?;
                before = before.max(after + bytes.0);
                after += bytes.1;
                seal_ms += started.elapsed().as_secs_f64() * 1000.0;
                clock.mark(8);
            }
            if trace.enabled() {
                trace.tensor(&format!("{phase}.layer.{i}.attention"), &[rows, qdim], &work.attn)?;
            }
            if panel {
                panel_out_ffn(c, layer, h, rows, work, plan.projection, &mut clock);
            } else {
                self.attention_out_ffn(layer, h, rows, work, &step, trace, &mut clock)?;
            }
            if let Some(capture) = session.features.as_mut() {
                capture.record(i, h, rows);
            }
            if trace.enabled() {
                trace.tensor(&format!("{phase}.layer.{i}.hidden"), &[rows, c.dim], h)?;
            }
            if tuning.phases && rows >= PARALLEL_ROWS && (i + 1) % 5 == 0 {
                report_memory(true, &format!("layer {}", i + 1));
            }
        }
        if seal {
            if let Some(lkv) = &self.lastkv
                && let Some(LayerCache::Split(donor_cache)) = session.layers.get(lkv.donor)
            {
                let donor_arc = donor_cache.records_arc();
                let donor_plen = donor_cache.prefix_len();
                let p_start = if session.image_end >= session.image_start + 5 {
                    session.image_start + 5
                } else {
                    session.image_start
                };
                let p_end = session.image_end;
                for (i, map_opt) in lkv.maps.iter().enumerate() {
                    if let Some(map_arc) = map_opt
                        && let Some(LayerCache::Split(reader)) = session.layers.get_mut(i)
                    {
                        reader.attach_shared_donor(
                            Arc::clone(&donor_arc),
                            donor_plen,
                            p_start,
                            p_end,
                            Arc::clone(map_arc),
                        )?;
                    }
                }
            }
            trace.prefix_sealed(before, after, seal_ms);
        }
        session.len += rows;
        session.next_position = positions[rows - 1] + 1;
        if offset == 0 && rows > crate::head_screen::MAX_ROWS {
            kernels::report_prefill_stage_cycles(tuning.prefill_profile);
        }
        Ok(())
    }

    /// Verify a chain or tree of drafts after the last accepted token.
    /// Tree rows use per-node RoPE positions and ancestor masks. Each row
    /// matches single-row decode along its path. If any screen falls back,
    /// return full logits for the entire verification step.
    pub(crate) fn verify_next<'s>(
        &self,
        h: &mut [f32],
        positions: &[usize],
        tree_masks: Option<&[u8]>,
        session: &'s mut Session,
        screen: bool,
        probe_mask: u16,
        trace: &mut dyn Trace,
    ) -> Result<Next<'s>> {
        let rows = positions.len();
        ensure!(
            (2..=crate::head_screen::MAX_ROWS).contains(&rows),
            "verification needs 2..=12 rows"
        );
        if let Some(masks) = tree_masks {
            ensure!(masks.len() == rows, "tree mask count mismatch");
            ensure!(
                rows <= crate::draft_head::MAX_TREE,
                "tree verification needs at most {} rows",
                crate::draft_head::MAX_TREE
            );
        }
        let text = [[f32::NAN; 2]; crate::head_screen::MAX_ROWS];
        self.forward_layers(
            h,
            positions,
            &text[..rows],
            tree_masks,
            session,
            &mut crate::trace::NoTrace,
            "",
        )?;
        let _head_clock = HeadClock::new(rows, session.tuning.phases);
        let c = &self.config;
        let simd = session.simd;
        let work = &mut session.workspace;
        let norm = &mut work.normalized[..rows * c.dim];
        kernels::rms_norm(h, norm, c.dim, c.norm_eps, Some(self.w(&self.norm)));
        if screen && let Some(head) = self.screened.get() {
            if self.output.quantized.is_some() {
                if probe_mask == 0 {
                    if work.selected.len() < rows {
                        work.selected.resize(rows, 0);
                    }
                    if head
                        .argmax_w8_direct(norm, rows, simd, &mut work.selected[..rows])
                        .is_ok()
                    {
                        for _ in 0..rows {
                            trace.head_screen(0, false);
                        }
                        return Ok(Next::Tokens(&work.selected[..rows]));
                    }
                }
            } else {
                if work.head_rows.len() < crate::head_screen::MAX_ROWS {
                    work.head_rows
                        .resize_with(crate::head_screen::MAX_ROWS, Default::default);
                }
                let mut results = [Screened::Fallback { verified: 0 }; crate::head_screen::MAX_ROWS];
                let dot = kernels::dot_kernel(simd.resolved());
                head.select_rows(
                    norm,
                    rows,
                    probe_mask,
                    self.head_weights(&self.output),
                    simd,
                    dot,
                    &mut work.head_rows,
                    &mut results,
                );
                for result in &results[..rows] {
                    match *result {
                        Screened::Token { verified, .. } => trace.head_screen(verified, false),
                        Screened::Fallback { verified } => trace.head_screen(verified, true),
                    }
                }
                if results[..rows].iter().all(|r| matches!(r, Screened::Token { .. })) {
                    if work.selected.len() < rows {
                        work.selected.resize(rows, 0);
                    }
                    if probe_mask != 0 && work.margins.len() < rows {
                        work.margins.resize(rows, f32::NAN);
                    }
                    for (r, result) in results[..rows].iter().enumerate() {
                        if let Screened::Token { token, margin, .. } = result {
                            work.selected[r] = *token;
                            if probe_mask != 0 {
                                work.margins[r] = margin.unwrap_or(f32::NAN);
                            }
                        }
                    }
                    return Ok(if probe_mask != 0 {
                        Next::ProbedTokens {
                            tokens: &work.selected[..rows],
                            margins: &work.margins[..rows],
                        }
                    } else {
                        Next::Tokens(&work.selected[..rows])
                    });
                }
            }
        }
        self.project_logits(work, 0..rows, None, simd)?;
        Ok(Next::Logits(&work.logits))
    }

    /// Advance one generated token per active request. Linear projections share
    /// one matrix operation, while attention and KV storage remain per request.
    /// `decode_batch`, optionally selecting every row's greedy token through
    /// the exact screened head. Any row outside the screen's assumptions makes
    /// the whole step evaluate full logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_batch_next<'w>(
        &self,
        tokens: &[u32],
        active: &[usize],
        sessions: &mut [Session],
        batch: &'w mut BatchWorkspace,
        weight_layout: WeightLayout,
        trace: &mut dyn Trace,
        phase: &str,
        screen: bool,
        probe_rows: &[bool],
    ) -> Result<Next<'w>> {
        let c = &self.config;
        let rows = tokens.len();
        debug_assert!(probe_rows.is_empty() || probe_rows.len() == rows);
        let packed = if weight_layout == WeightLayout::PhasePacked && rows > 1 {
            Some(
                self.packed
                    .get()
                    .context("phase-packed weights must be prepared before decoding")?,
            )
        } else {
            None
        };
        ensure!(rows > 0 && active.len() == rows, "invalid batch decode dimensions");
        ensure!(
            active
                .iter()
                .enumerate()
                .all(|(i, &index)| index < sessions.len() && !active[..i].contains(&index)),
            "active session indices must be unique and in range"
        );
        let simd = sessions[active[0]].simd;
        batch.positions.resize(rows, 0);
        batch.spatial.resize(rows, [f32::NAN; 2]);
        for (row, &index) in active.iter().enumerate() {
            let session = &sessions[index];
            ensure!(session.len < session.capacity, "KV context exhausted");
            ensure!(session.next_position < c.max_seq_len, "RoPE position exceeds context");
            ensure!(session.simd == simd, "mixed vector backends in one batch");
            batch.positions[row] = session.next_position;
        }
        self.embed(tokens, None, simd, &mut batch.hidden)?;
        let h = &mut batch.hidden;
        let work = &mut batch.work;
        work.resize(rows, c);
        let mut clock = PhaseClock::new(rows, sessions[active[0]].tuning.phases);
        rotary_factors(
            c,
            &batch.positions,
            &batch.spatial,
            self.w(&self.golden),
            &self.temporal,
            &mut work.rope,
        );
        if trace.enabled() {
            trace.tensor(&format!("{phase}.embedding"), &[rows, c.dim], h)?;
        }
        let qdim = c.query_dim();
        for &index in active {
            if let Some(capture) = sessions[index].features.as_mut() {
                capture.begin(1, c.dim, false);
            }
        }
        clock.mark(0);
        for (i, layer) in self.layers.iter().enumerate() {
            let step = LayerStep {
                index: i,
                packed: packed.map(|p| &p.layers[i]),
                simd,
                capture: false,
                sparse_ffn: false,
            };
            self.project_qkv(layer, h, rows, work, &step, trace)?;
            clock.mark(1);
            split_norm_rope(c, rows, work, false);
            clock.mark(2);
            if trace.enabled() {
                trace.tensor(&format!("{phase}.layer.{i}.q"), &[rows, c.n_heads, c.head_dim], &work.q)?;
                trace.tensor(&format!("{phase}.layer.{i}.k"), &[rows, c.n_heads, c.head_dim], &work.k)?;
                trace.tensor(&format!("{phase}.layer.{i}.v"), &[rows, c.n_heads, c.head_dim], &work.v)?;
            }
            for (row, &index) in active.iter().enumerate() {
                let session = &mut sessions[index];
                let offset = session.len;
                let range = row * qdim..(row + 1) * qdim;
                session.layers[i].append(&work.k[range.clone()], &work.v[range], offset, c);
            }
            clock.mark(3);
            let all_split = rows > 1
                && rows <= crate::head_screen::MAX_ROWS
                && active.iter().all(|&index| {
                    let s = &sessions[index];
                    s.len >= s.image_end && matches!(s.layers[i], LayerCache::Split(_))
                });
            if all_split {
                let first_cache = match &sessions[active[0]].layers[i] {
                    LayerCache::Split(cache) => cache,
                    _ => unreachable!(),
                };
                let mut caches = [first_cache; crate::head_screen::MAX_ROWS];
                let mut lens = [0_usize; crate::head_screen::MAX_ROWS];
                for (row, &index) in active.iter().enumerate() {
                    let LayerCache::Split(cache) = &sessions[index].layers[i] else {
                        unreachable!()
                    };
                    caches[row] = cache;
                    lens[row] = sessions[index].len + 1;
                }
                crate::quant::kv::SplitPrefix::attention_decode_batch(
                    &caches[..rows],
                    &work.q[..rows * qdim],
                    crate::quant::kv::BatchRows::Single(&lens[..rows]),
                    self.w(&layer.sinks),
                    &mut work.attn[..rows * qdim],
                    simd,
                );
            } else {
                for (row, &index) in active.iter().enumerate() {
                    let session = &sessions[index];
                    let offset = session.len;
                    let range = row * qdim..(row + 1) * qdim;
                    session.layers[i].attention(
                        &work.q[range.clone()],
                        1,
                        offset + 1,
                        c,
                        kernels::Geometry::new(offset, session.image_start, session.image_end),
                        self.w(&layer.sinks),
                        &mut work.attn[range],
                        simd,
                        None,
                        kernels::PrefillOptions {
                            exp: session.exp,
                            ..kernels::PrefillOptions::EXACT
                        },
                    );
                }
            }
            if trace.enabled() {
                trace.tensor(&format!("{phase}.layer.{i}.attention"), &[rows, qdim], &work.attn)?;
            }
            clock.mark(4);
            self.attention_out_ffn(layer, h, rows, work, &step, trace, &mut clock)?;
            for (row, &index) in active.iter().enumerate() {
                if let Some(capture) = sessions[index].features.as_mut() {
                    capture.record(i, &h[row * c.dim..(row + 1) * c.dim], 1);
                }
            }
            if trace.enabled() {
                trace.tensor(&format!("{phase}.layer.{i}.hidden"), &[rows, c.dim], h)?;
            }
        }
        for &index in active {
            sessions[index].len += 1;
            sessions[index].next_position += 1;
        }
        kernels::rms_norm(h, &mut work.normalized, c.dim, c.norm_eps, Some(self.w(&self.norm)));
        if screen
            && !trace.enabled()
            && let Some(head) = self.screened.get()
        {
            if work.selected.len() < rows {
                work.selected.resize(rows, 0);
            }
            let probing = !probe_rows.is_empty();
            if probing && work.margins.len() < rows {
                work.margins.resize(rows, f32::NAN);
            }
            let slots = rows.min(crate::head_screen::MAX_ROWS);
            if work.head_rows.len() < slots {
                work.head_rows.resize_with(slots, Default::default);
            }
            if self.output.quantized.is_some() && !probing {
                let mut ok = true;
                let mut offset = 0;
                while offset < rows {
                    let chunk = (rows - offset).min(crate::head_screen::MAX_ROWS);
                    if head
                        .argmax_w8_direct(
                            &work.normalized[offset * c.dim..(offset + chunk) * c.dim],
                            chunk,
                            simd,
                            &mut work.selected[offset..offset + chunk],
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    offset += chunk;
                }
                if ok {
                    for _ in 0..rows {
                        trace.head_screen(0, false);
                    }
                    return Ok(Next::Tokens(&work.selected[..rows]));
                }
            } else if self.output.quantized.is_none() {
                let dot = kernels::dot_kernel(simd.resolved());
                let head_weights = self.head_weights(&self.output);
                let mut complete = true;
                let mut offset = 0;
                while offset < rows {
                    let chunk = (rows - offset).min(crate::head_screen::MAX_ROWS);
                    let mut chunk_mask = 0_u16;
                    if probing {
                        for r in 0..chunk {
                            if probe_rows[offset + r] {
                                chunk_mask |= 1_u16 << r;
                            }
                        }
                    }
                    let mut results = [Screened::Fallback { verified: 0 }; crate::head_screen::MAX_ROWS];
                    head.select_rows(
                        &work.normalized[offset * c.dim..(offset + chunk) * c.dim],
                        chunk,
                        chunk_mask,
                        head_weights,
                        simd,
                        dot,
                        &mut work.head_rows,
                        &mut results,
                    );
                    for (r, &result) in results[..chunk].iter().enumerate() {
                        match result {
                            Screened::Token {
                                token,
                                verified,
                                margin,
                            } => {
                                trace.head_screen(verified, false);
                                work.selected[offset + r] = token;
                                if probing {
                                    work.margins[offset + r] = margin.unwrap_or(f32::NAN);
                                }
                            }
                            Screened::Fallback { verified } => {
                                trace.head_screen(verified, true);
                                complete = false;
                            }
                        }
                    }
                    if !complete {
                        break;
                    }
                    offset += chunk;
                }
                if complete {
                    return Ok(if probing {
                        Next::ProbedTokens {
                            tokens: &work.selected[..rows],
                            margins: &work.margins[..rows],
                        }
                    } else {
                        Next::Tokens(&work.selected[..rows])
                    });
                }
            }
        }
        self.project_logits(work, 0..rows, packed.and_then(|p| p.output.as_ref()), simd)?;
        if trace.enabled() {
            trace.tensor(&format!("{phase}.logits"), &[rows, c.vocab_size], &work.logits)?;
        }
        Ok(Next::Logits(&work.logits))
    }

    /// Joint speculative verification across multiple active split-cache
    /// requests: `tokens`, `positions`, and `masks` pack `row_counts[p]` tree
    /// rows for each request `active[p]` (`sum(row_counts) <= MAX_ROWS`).
    /// Projections, tree attention, and the screened LM head each run once
    /// across all packed rows; caller compacts each session after walking its
    /// tree.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_batch_trees_next<'w>(
        &self,
        tokens: &[u32],
        positions: &[usize],
        row_counts: &[usize],
        masks: &[u8],
        active: &[usize],
        sessions: &mut [Session],
        batch: &'w mut BatchWorkspace,
        weight_layout: WeightLayout,
        screen: bool,
        probe_mask: u16,
    ) -> Result<Next<'w>> {
        let c = &self.config;
        let pages = active.len();
        let total_rows = tokens.len();
        ensure!(
            (1..=crate::head_screen::MAX_ROWS).contains(&pages)
                && row_counts.len() == pages
                && (1..=crate::head_screen::MAX_ROWS).contains(&total_rows)
                && positions.len() == total_rows
                && masks.len() == total_rows
                && row_counts.iter().sum::<usize>() == total_rows,
            "invalid speculative batch decode dimensions"
        );
        let packed = if weight_layout == WeightLayout::PhasePacked && total_rows > 1 {
            Some(
                self.packed
                    .get()
                    .context("phase-packed weights must be prepared before decoding")?,
            )
        } else {
            None
        };
        let simd = sessions[active[0]].simd;
        let mut row_off = [0_usize; crate::head_screen::MAX_ROWS];
        let mut off = 0;
        for (p, &index) in active.iter().enumerate() {
            let n = row_counts[p];
            ensure!(
                (1..=crate::draft_head::MAX_TREE).contains(&n),
                "per-page tree rows {n} must be in 1..={}",
                crate::draft_head::MAX_TREE
            );
            row_off[p] = off;
            let session = &mut sessions[index];
            ensure!(session.simd == simd, "batched sessions must share one SIMD backend");
            ensure!(
                session.len.checked_add(n).is_some_and(|len| len <= session.capacity),
                "KV context exhausted"
            );
            ensure!(
                session.len >= session.image_end && session.is_split(),
                "speculative batch decode requires split caches past the image prefix"
            );
            for &pos in &positions[off..off + n] {
                ensure!(pos < c.max_seq_len, "RoPE position exceeds context");
            }
            if let Some(capture) = session.features.as_mut() {
                capture.begin(n, c.dim, false);
            }
            off += n;
        }
        batch.spatial.resize(total_rows, [f32::NAN; 2]);
        batch.spatial.fill([f32::NAN; 2]);
        self.embed(tokens, None, simd, &mut batch.hidden)?;
        let h = &mut batch.hidden;
        let work = &mut batch.work;
        work.resize(total_rows, c);
        let mut clock = PhaseClock::new(total_rows, sessions[active[0]].tuning.phases);
        rotary_factors(
            c,
            positions,
            &batch.spatial,
            self.w(&self.golden),
            &self.temporal,
            &mut work.rope,
        );
        let qdim = c.query_dim();
        clock.mark(0);
        let mut no_trace = crate::trace::NoTrace;
        for (i, layer) in self.layers.iter().enumerate() {
            let step = LayerStep {
                index: i,
                packed: packed.map(|p| &p.layers[i]),
                simd,
                capture: false,
                sparse_ffn: false,
            };
            self.project_qkv(layer, h, total_rows, work, &step, &mut no_trace)?;
            clock.mark(1);
            split_norm_rope(c, total_rows, work, false);
            clock.mark(2);
            for (p, &index) in active.iter().enumerate() {
                let n = row_counts[p];
                let start = row_off[p] * qdim;
                let end = (row_off[p] + n) * qdim;
                let session = &mut sessions[index];
                let offset = session.len;
                session.layers[i].append(&work.k[start..end], &work.v[start..end], offset, c);
            }
            clock.mark(3);
            let first_cache = match &sessions[active[0]].layers[i] {
                LayerCache::Split(cache) => cache,
                _ => unreachable!(),
            };
            let mut caches = [first_cache; crate::head_screen::MAX_ROWS];
            for (p, &index) in active.iter().enumerate() {
                let LayerCache::Split(cache) = &sessions[index].layers[i] else {
                    unreachable!()
                };
                caches[p] = cache;
            }
            crate::quant::kv::SplitPrefix::attention_decode_batch(
                &caches[..pages],
                &work.q[..total_rows * qdim],
                crate::quant::kv::BatchRows::Trees(row_counts, masks),
                self.w(&layer.sinks),
                &mut work.attn[..total_rows * qdim],
                simd,
            );
            clock.mark(4);
            self.attention_out_ffn(layer, h, total_rows, work, &step, &mut no_trace, &mut clock)?;
            for (p, &index) in active.iter().enumerate() {
                if let Some(capture) = sessions[index].features.as_mut() {
                    let n = row_counts[p];
                    let start = row_off[p] * c.dim;
                    capture.record(i, &h[start..start + n * c.dim], n);
                }
            }
        }
        for (p, &index) in active.iter().enumerate() {
            sessions[index].len += row_counts[p];
        }
        kernels::rms_norm(h, &mut work.normalized, c.dim, c.norm_eps, Some(self.w(&self.norm)));
        if screen && let Some(head) = self.screened.get() {
            if work.selected.len() < total_rows {
                work.selected.resize(total_rows, 0);
            }
            if probe_mask != 0 && work.margins.len() < total_rows {
                work.margins.resize(total_rows, f32::NAN);
            }
            if work.head_rows.len() < crate::head_screen::MAX_ROWS {
                work.head_rows
                    .resize_with(crate::head_screen::MAX_ROWS, Default::default);
            }
            if self.output.quantized.is_some()
                && probe_mask == 0
                && head
                    .argmax_w8_direct(
                        &work.normalized[..total_rows * c.dim],
                        total_rows,
                        simd,
                        &mut work.selected[..total_rows],
                    )
                    .is_ok()
            {
                return Ok(Next::Tokens(&work.selected[..total_rows]));
            }
            let mut results = [Screened::Fallback { verified: 0 }; crate::head_screen::MAX_ROWS];
            if self.output.quantized.is_none() {
                let dot = kernels::dot_kernel(simd.resolved());
                let head_weights = self.head_weights(&self.output);
                head.select_rows(
                    &work.normalized[..total_rows * c.dim],
                    total_rows,
                    probe_mask,
                    head_weights,
                    simd,
                    dot,
                    &mut work.head_rows,
                    &mut results,
                );
            }
            // If only a subset of rows fell back (e.g., 1 ambiguous row out of 12),
            // evaluate full FP32 logits only for those fallback rows instead of
            // discarding the other screened tokens.
            let mut all_ok = true;
            for (r, &result) in results[..total_rows].iter().enumerate() {
                match result {
                    Screened::Token { token, margin, .. } => {
                        work.selected[r] = token;
                        if probe_mask != 0 {
                            work.margins[r] = margin.unwrap_or(f32::NAN);
                        }
                    }
                    Screened::Fallback { .. } => {
                        let x_row = &work.normalized[r * c.dim..(r + 1) * c.dim];
                        if !x_row.iter().all(|v| v.is_finite()) {
                            all_ok = false;
                            break;
                        }
                        self.project_logits(work, r..r + 1, None, simd)?;
                        let mut best = (0usize, f32::NEG_INFINITY);
                        let mut second_val = f32::NEG_INFINITY;
                        let mut finite = true;
                        for (idx, &v) in work.logits[..c.vocab_size].iter().enumerate() {
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            if v > best.1 {
                                second_val = best.1;
                                best = (idx, v);
                            } else if v > second_val {
                                second_val = v;
                            }
                        }
                        if !finite {
                            all_ok = false;
                            break;
                        }
                        work.selected[r] = best.0 as u32;
                        if probe_mask != 0 {
                            work.margins[r] = if (probe_mask >> r) & 1 != 0 {
                                if c.vocab_size > 1 {
                                    (best.1 - second_val).max(0.0)
                                } else {
                                    0.0
                                }
                            } else {
                                f32::NAN
                            };
                        }
                    }
                }
            }
            if all_ok {
                return Ok(if probe_mask != 0 {
                    Next::ProbedTokens {
                        tokens: &work.selected[..total_rows],
                        margins: &work.margins[..total_rows],
                    }
                } else {
                    Next::Tokens(&work.selected[..total_rows])
                });
            }
        }
        self.project_logits(work, 0..total_rows, None, simd)?;
        Ok(Next::Logits(&work.logits))
    }
}

/// Greedy decision input produced by one forward step.
pub(crate) enum Next<'a> {
    /// Full FP32 logits, `[rows][vocab]`; the caller selects the token.
    Logits(&'a [f32]),
    /// Exact FP32 argmax per row, selected through the screened head.
    Tokens(&'a [u32]),
    /// Exact FP32 argmax per row and `L_top1 - L_top2` margin (`NaN` when unprobed).
    ProbedTokens {
        /// Selected greedy token per row.
        tokens: &'a [u32],
        /// Exact or conservative lower-bound margin per row (`f32::NAN` if not probed).
        margins: &'a [f32],
    },
}

/// Dispatch an FP32 linear projection through phase-packed AVX2 (for `2..=8` rows) or `kernels::linear_with_simd`.
#[allow(clippy::too_many_arguments)]
fn decode_linear(
    input: &[f32],
    rows: usize,
    input_dim: usize,
    weights: &[f32],
    packed: Option<&PhasePackedLinear>,
    output_dim: usize,
    output: &mut [f32],
    simd: kernels::Simd,
) {
    if let Some(packed) = packed.filter(|_| (2..=crate::packed_kernels::MAX_ROWS).contains(&rows)) {
        debug_assert_eq!(simd.resolved(), kernels::Simd::Avx2);
        packed.linear_avx2(input, rows, output);
    } else {
        kernels::linear_with_simd(input, rows, input_dim, weights, output_dim, output, simd);
    }
}

/// Per-layer context of the projection helpers.
struct LayerStep<'a> {
    /// Zero-based transformer layer index.
    index: usize,
    /// Phase-packed FP32 copies for AVX2 batch decode, when prepared.
    packed: Option<&'a PackedLayer>,
    /// Requested SIMD backend for this forward step.
    simd: kernels::Simd,
    /// Record the linear inputs (`Trace::captures_linear_inputs`).
    capture: bool,
    /// Enable exact `ReLU^2` zero-skipping FFN on single-row decode (`rows == 1`).
    sparse_ffn: bool,
}

/// Row count from which per-row elementwise prefill work uses the pool.
/// Decode (one to twelve rows) stays serial; arithmetic is identical either way.
const PARALLEL_ROWS: usize = 64;

impl crate::draft_head::EmbedRow for Model {
    /// Borrow or unpack the input embedding row of `token`.
    fn embed_row<'a>(&'a self, token: u32, scratch: &'a mut [f32; 768]) -> &'a [f32] {
        Model::embed_row(self, token, scratch)
    }
}
