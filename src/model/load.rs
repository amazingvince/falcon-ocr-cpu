//! Checkpoint loading: the pinned reference loader and the labelled attempt
//! (quantized) loaders.
use std::{
    collections::HashMap,
    fs::File,
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::config::{CONFIG_SHA256, ModelConfig, WEIGHTS_SHA256};

use super::{Layer, Model, Store, Weight, rope::temporal_factors};

/// Format of W8 overlays (`tools/convert_w8.py`, `tools/w8_variants.py`):
/// per body matrix `{name}.__w8_codes` (I8 `[out, in]`) and
/// `{name}.__w8_scales` (F32 `[out, in / group]`).
const W8_FORMAT: &str = "falcon-ocr-attempt3-w8g64-v1";
/// [`W8_FORMAT`] plus exception columns for any matrix:
/// `{name}.__w8_exc_cols` (I32 `[k]`, sorted, unique) and
/// `{name}.__w8_exc_vals` (F32 `[out, k]`, the unquantized weights), the codes at
/// those columns zero. Its own format string makes binaries that predate
/// exception columns refuse such overlays instead of computing with the
/// columns zeroed.
const W8_FORMAT_EXCEPTIONS: &str = "falcon-ocr-attempt3-w8g64-v2";
/// Overlay tensor suffixes: codes, scales, exception columns and values.
const W8_SUFFIXES: [&str; 4] = [".__w8_codes", ".__w8_scales", ".__w8_exc_cols", ".__w8_exc_vals"];
/// Format of W4G32 asymmetric overlays written by `research/qat/train_qat.py`:
/// per body matrix `{base}.qweight` (U8 `[out, in / 2]`), `{base}.scales`
/// (BF16 `[out, in / 32]`), and `{base}.zeros` (BF16 `[out, in / 32]`).
const W4G32_ASYM_FORMAT: &str = "falcon-ocr-w4g32-asym-v1";
/// Mixed-precision V2 QAT overlay written by `research/qat/train_qat_v2.py`:
/// each body matrix is either W4G32 asymmetric (`qweight`/`scales`/`zeros`) or
/// W8G64 symmetric (`w8_codes`/`w8_scales`), and the overlay may optionally
/// include QAT-updated `img_projector.weight`, `norm.weight`, and
/// `layers.{i}.attention.sinks`.
const W4G32_ASYM_V2_FORMAT: &str = "falcon-ocr-w4g32-asym-v2";

/// Deployment policy and actual streamed tensor bytes of a mixed QAT body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QatOverlayFacts {
    /// Bitmask of transformer layers using 8-bit KV cache instead of Q4Rot.
    pub kv_q8_layers: u32,
    /// Total byte payload of the body linear matrices.
    pub body_bytes: usize,
    /// Whether any body matrix uses 8-bit (`W8G64`) quantization.
    pub has_w8: bool,
    /// Total byte payload of `tok_embeddings` when known from a packed W4 header or model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_bytes: Option<usize>,
}

impl QatOverlayFacts {
    /// Read QAT overlay metadata and body byte counts from a safetensors header
    /// without loading tensor payloads.
    pub(crate) fn read(path: &Path, layers: usize) -> Result<Self> {
        Self::parse(&super::packed::safetensors_header(path)?, layers)
    }

    /// Parse QAT overlay metadata and body byte counts from a parsed safetensors header.
    fn parse(header: &serde_json::Map<String, serde_json::Value>, layers: usize) -> Result<Self> {
        let meta = header.get("__metadata__").context("missing W4 overlay metadata")?;
        ensure!(
            matches!(meta["format"].as_str(), Some(W4G32_ASYM_FORMAT | W4G32_ASYM_V2_FORMAT)),
            "unrecognized W4 overlay format"
        );
        if let Some(group_size) = meta.get("group_size").and_then(|v| v.as_str()) {
            ensure!(group_size == "32", "W4 metadata group_size must be 32");
        }
        if let Some(packing) = meta.get("packing").and_then(|v| v.as_str()) {
            ensure!(packing == "split16", "W4 metadata packing must be split16");
        }
        let mut mask = 0u32;
        if let Some(list) = meta.get("kv_q8_layers") {
            let list = list.as_str().context("kv_q8_layers must be a comma-separated string")?;
            for id in list.split(',').filter(|id| !id.trim().is_empty()) {
                let i: usize = id.trim().parse().context("invalid kv_q8_layers")?;
                ensure!(i < layers && i < u32::BITS as usize, "invalid Q8 KV layer {i}");
                mask |= 1 << i;
            }
        }
        Ok(Self {
            kv_q8_layers: mask,
            body_bytes: super::packed::tensor_bytes_with_suffix(
                header,
                &[".qweight", ".scales", ".zeros", ".w8_codes", ".w8_scales"],
            ),
            has_w8: header.keys().any(|k| k.ends_with(".w8_codes")),
            embedding_bytes: None,
        })
    }
}

impl Model {
    /// The FP32 checkpoint's weights, in the folder the checkpoint loader
    /// reads.
    pub const CHECKPOINT: &'static str = "model.safetensors";
    /// The checkpoint's model configuration, beside [`Model::CHECKPOINT`].
    pub const CHECKPOINT_CONFIG: &'static str = "config.json";
    /// Every file the checkpoint loader reads from its folder (an overlay
    /// is named on its own).
    pub const CHECKPOINT_FILES: [&'static str; 2] = [Self::CHECKPOINT, Self::CHECKPOINT_CONFIG];

    /// Loads and verifies the pinned v1.5 checkpoint before exposing tensor views.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_checkpoint(dir.as_ref(), true)
    }

    /// Loads an unverified local checkpoint (for QAT experiments): accepts both
    /// FP32 and BF16 `model.safetensors` without enforcing the pinned v1.5
    /// SHA-256 digests, while still enforcing all structural, tensor-set, and
    /// weight-finiteness contracts. BF16 tensors are upcast losslessly to FP32
    /// in owned RAM.
    pub fn load_unverified(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_checkpoint(dir.as_ref(), false)
    }

    /// Load a checkpoint directory, enforcing pinned SHA-256 digests when
    /// `verified` or validating weight finiteness when `!verified`.
    fn load_checkpoint(dir: &Path, verified: bool) -> Result<Self> {
        let config_path = dir.join(Self::CHECKPOINT_CONFIG);
        let config_bytes = std::fs::read(&config_path).with_context(|| format!("reading {}", config_path.display()))?;
        if verified {
            ensure!(
                format!("{:x}", Sha256::digest(&config_bytes)) == CONFIG_SHA256,
                "{} SHA-256 mismatch",
                config_path.display()
            );
        }
        let config: ModelConfig =
            serde_json::from_slice(&config_bytes).with_context(|| format!("parsing {}", config_path.display()))?;
        config.validate()?;
        let path = dir.join(Self::CHECKPOINT);
        let file = File::open(&path).with_context(|| {
            format!(
                "opening {}; run {} first",
                path.display(),
                crate::published::fetch_reference_command(dir)
            )
        })?;
        // SAFETY: read-only mapping lives with Model (when mapped); API documents
        // that backing files must remain unchanged. Every typed tensor view is
        // checked for alignment and size.
        let map = unsafe { Mmap::map(&file).with_context(|| format!("mapping {}", path.display()))? };
        let hash = format!("{:x}", Sha256::digest(&map));
        if verified {
            ensure!(
                hash == WEIGHTS_SHA256,
                "{}: checkpoint SHA-256 mismatch: expected {WEIGHTS_SHA256}, found {hash}",
                path.display()
            );
        }
        let tensors = SafeTensors::deserialize(&map).with_context(|| format!("reading {}", path.display()))?;
        let all_f32 = verified || tensors.tensors().iter().all(|(_, t)| t.dtype() == Dtype::F32);
        let mut owned_words: Vec<u32> = Vec::new();
        let mut weights = HashMap::new();
        if all_f32 {
            for (name, tensor) in tensors.tensors() {
                ensure!(
                    tensor.dtype() == Dtype::F32,
                    "{name}: expected F32, found {:?}",
                    tensor.dtype()
                );
                let slice: &[f32] = bytemuck::try_cast_slice(tensor.data())
                    .map_err(|e| anyhow::anyhow!("unaligned tensor {name}: {e}"))?;
                if !verified {
                    ensure!(slice.iter().all(|x| x.is_finite()), "{name}: non-finite F32 weight");
                }
                let start = tensor.data().as_ptr() as usize - map.as_ptr() as usize;
                weights.insert(
                    name,
                    (
                        tensor.shape().to_vec(),
                        Weight {
                            range: start..start + tensor.data().len(),
                            quantized: None,
                            bf16: false,
                        },
                    ),
                );
            }
        } else {
            for (name, tensor) in tensors.tensors() {
                let start_word = owned_words.len();
                match tensor.dtype() {
                    Dtype::F32 => {
                        ensure!(tensor.data().len().is_multiple_of(4), "{name}: truncated F32 tensor");
                        for chunk in tensor.data().chunks_exact(4) {
                            let bits = u32::from_le_bytes(chunk.try_into().unwrap());
                            ensure!(f32::from_bits(bits).is_finite(), "{name}: non-finite F32 weight");
                            owned_words.push(bits);
                        }
                    }
                    Dtype::BF16 => {
                        ensure!(tensor.data().len().is_multiple_of(2), "{name}: truncated BF16 tensor");
                        for chunk in tensor.data().chunks_exact(2) {
                            let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                            ensure!((bits & 0x7F80) != 0x7F80, "{name}: non-finite BF16 weight");
                            owned_words.push((bits as u32) << 16);
                        }
                    }
                    other => anyhow::bail!("{name}: expected F32 or BF16, found {other:?}"),
                }
                let end_word = owned_words.len();
                weights.insert(
                    name,
                    (
                        tensor.shape().to_vec(),
                        Weight {
                            range: start_word * 4..end_word * 4,
                            quantized: None,
                            bf16: false,
                        },
                    ),
                );
            }
        }
        let mut take = |name: &str, shape: &[usize]| -> Result<Weight> {
            let (actual, w) = weights.remove(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(actual == shape, "{name}: shape {actual:?}, expected {shape:?}");
            Ok(w)
        };
        let c = &config;
        let embedding = super::EmbeddingWeight::Dense(take("tok_embeddings.weight", &[c.vocab_size, c.dim])?);
        let projector = take("img_projector.weight", &[c.dim, c.patch_dim()])?;
        let norm = take("norm.weight", &[c.dim])?;
        let output = take("output.weight", &[c.vocab_size, c.dim])?;
        let golden = take("freqs_cis_golden", &[c.n_heads, c.head_dim / 4, 2])?;
        let mut layers = Vec::new();
        for i in 0..c.n_layers {
            layers.push(Layer {
                qkv: take(
                    &format!("layers.{i}.attention.wqkv.weight"),
                    &[c.query_dim() + 2 * c.kv_dim(), c.dim],
                )?,
                wo: take(&format!("layers.{i}.attention.wo.weight"), &[c.dim, c.query_dim()])?,
                w13: take(&format!("layers.{i}.feed_forward.w13.weight"), &[2 * c.ffn_dim, c.dim])?,
                w2: take(&format!("layers.{i}.feed_forward.w2.weight"), &[c.dim, c.ffn_dim])?,
                sinks: take(&format!("layers.{i}.attention.sinks"), &[c.n_heads])?,
            });
        }
        ensure!(
            weights.is_empty(),
            "unexpected checkpoint tensors: {:?}",
            weights.keys().collect::<Vec<_>>()
        );
        let store = if all_f32 {
            Store::Mapped(Arc::new(map))
        } else {
            Store::Owned(owned_words)
        };
        let temporal = temporal_factors(&config);
        Ok(Self {
            config,
            map: store,
            embedding,
            projector,
            norm,
            output,
            golden,
            temporal,
            layers,
            packed: OnceLock::new(),
            screened: OnceLock::new(),
            profile: crate::quant::Profile::REFERENCE,
            quantize_ms: 0.0,
            qat_overlay: None,
            overlay_sha256: None,
            source: super::WeightsSource::Checkpoint {
                dir: dir.to_path_buf(),
                overlay: None,
                rtn: false,
            },
            weights_sha256: hash,
            unverified_weights: !verified,
        })
    }

    /// Loads a QAT or research checkpoint with arbitrary `profile` (including
    /// `Weights::Int4` via a `falcon-ocr-w4g32-asym-v1` / `-v2` overlay or
    /// on-the-fly W4G32-Asym quantization), skipping only the pinned digest
    /// comparisons when `allow_unverified` is true.
    pub fn load_qat_profile(
        dir: impl AsRef<Path>,
        profile: crate::quant::Profile,
        overlay: Option<&Path>,
        allow_unverified: bool,
    ) -> Result<Self> {
        Self::load_profile_checked(dir, profile, overlay, &[], false, !allow_unverified)
    }

    /// Load a separately labelled experiment without changing the reference loader.
    /// Source weights remain mmap-backed for protected tensors and the oracle.
    /// The mapping length is NOT equivalent to additional committed/resident RAM.
    /// Round every checkpoint tensor to BF16 precision (round to nearest,
    /// ties to even; the values stay FP32). Production serves this model in
    /// BF16: FP32 arithmetic on these weights is several times closer to its
    /// outputs than FP32 arithmetic on the original weights. Copies the
    /// checkpoint into memory; call before any W8 overlay or screened head.
    pub fn round_weights_to_bf16(&mut self) {
        let mut words = self.map.to_words();
        let emb_range = match &self.embedding {
            super::EmbeddingWeight::Dense(w) if !w.bf16 => Some(w.range.clone()),
            _ => None,
        };
        let ranges = emb_range
            .into_iter()
            .chain(
                [&self.projector, &self.norm, &self.output, &self.golden]
                    .into_iter()
                    .filter(|w| !w.bf16)
                    .map(|w| w.range.clone()),
            )
            .chain(
                self.layers
                    .iter()
                    .flat_map(|l| [&l.qkv, &l.wo, &l.w13, &l.w2, &l.sinks])
                    .filter(|w| !w.bf16)
                    .map(|w| w.range.clone()),
            )
            .collect::<Vec<_>>();
        for range in ranges {
            debug_assert!(range.start % 4 == 0 && range.end % 4 == 0);
            for bits in &mut words[range.start / 4..range.end / 4] {
                *bits = round_bf16_bits(*bits);
            }
        }
        self.map = Store::Owned(words);
    }

    /// Round `tok_embeddings.weight` and `output.weight` to BF16 precision
    /// (kept as rounded FP32), matching the BF16 storage
    /// [`Model::write_packed`] emits for `MixedW4` so direct `--w4-artifact`
    /// runs and packed W4 runs use bit-identical effective weights and
    /// screened heads. Only these two tensors are copied ([`Store::put`]):
    /// the rest of a mapped checkpoint stays in its file.
    pub(super) fn round_w4_embedding_and_head_to_bf16(&mut self) {
        let Self {
            map, embedding, output, ..
        } = self;
        let embedding = match embedding {
            super::EmbeddingWeight::Dense(weight) => Some(weight),
            super::EmbeddingWeight::Int8G64 { .. } => None,
        };
        for weight in embedding.into_iter().chain([output]).filter(|weight| !weight.bf16) {
            let rounded: Vec<u32> = bytemuck::cast_slice::<u8, u32>(map.slice(weight.range.clone()))
                .iter()
                .map(|&bits| round_bf16_bits(bits))
                .collect();
            map.put(&mut weight.range, &rounded);
        }
    }

    /// Overwrite optional QAT-updated non-body tensors (`img_projector.weight`,
    /// `norm.weight`, `layers.{i}.attention.sinks`) from a V2 W4 overlay so the
    /// overlay is self-contained on top of the stock checkpoint.
    fn apply_overlay_non_body(&mut self, tensors: &SafeTensors<'_>) -> Result<()> {
        let names = tensors.names();
        let has = |key: &str| names.iter().any(|n| **n == *key);
        let any_present = has("img_projector.weight")
            || has("norm.weight")
            || (0..self.config.n_layers).any(|i| has(&format!("layers.{i}.attention.sinks")));
        if !any_present {
            return Ok(());
        }
        // The words of one overlay tensor, widened to FP32 bits.
        let read = |key: &str, expected_shape: &[usize]| -> Result<Option<Vec<u32>>> {
            if !has(key) {
                return Ok(None);
            }
            let t = tensors.tensor(key)?;
            ensure!(
                t.shape() == expected_shape,
                "{key}: shape {:?}, expected {expected_shape:?}",
                t.shape()
            );
            let len: usize = expected_shape.iter().product();
            let words: Vec<u32> = match t.dtype() {
                Dtype::F32 => {
                    ensure!(t.data().len() == len * 4, "{key}: byte length mismatch");
                    t.data()
                        .chunks_exact(4)
                        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                        .collect()
                }
                Dtype::BF16 => {
                    ensure!(t.data().len() == len * 2, "{key}: byte length mismatch");
                    t.data()
                        .chunks_exact(2)
                        .map(|chunk| (u16::from_le_bytes(chunk.try_into().unwrap()) as u32) << 16)
                        .collect()
                }
                other => anyhow::bail!("{key}: expected F32 or BF16, found {other:?}"),
            };
            ensure!(
                words.iter().all(|&bits| f32::from_bits(bits).is_finite()),
                "{key}: non-finite value in overlay"
            );
            Ok(Some(words))
        };
        // Every tensor is read and checked before the first one is replaced.
        let c = &self.config;
        let projector = read("img_projector.weight", &[c.dim, c.patch_dim()])?;
        let norm = read("norm.weight", &[c.dim])?;
        let sinks = (0..c.n_layers)
            .map(|i| read(&format!("layers.{i}.attention.sinks"), &[c.n_heads]))
            .collect::<Result<Vec<_>>>()?;
        // These tensors are small: only they are copied ([`Store::put`]).
        if let Some(words) = projector {
            self.map.put(&mut self.projector.range, &words);
        }
        if let Some(words) = norm {
            self.map.put(&mut self.norm.range, &words);
        }
        for (layer, words) in self.layers.iter_mut().zip(sinks) {
            if let Some(words) = words {
                self.map.put(&mut layer.sinks.range, &words);
            }
        }
        Ok(())
    }

    /// Load the pinned checkpoint and prepare its body for `profile`.
    /// An overlay is accepted only for an 8-bit body; without one, integer
    /// weights use round-to-nearest quantization at load.
    pub fn load_profile(
        dir: impl AsRef<Path>,
        profile: crate::quant::Profile,
        artifact: Option<&Path>,
    ) -> Result<Self> {
        Self::load_profile_with(dir, profile, artifact, &[])
    }

    /// [`Model::load_profile`] that also keeps every body matrix whose name
    /// matches one of `keep_fp32` (`*` matches any run of characters) in
    /// FP32, whatever the overlay holds: mixed precision without writing a
    /// new overlay.
    pub fn load_profile_with(
        dir: impl AsRef<Path>,
        profile: crate::quant::Profile,
        artifact: Option<&Path>,
        keep_fp32: &[String],
    ) -> Result<Self> {
        Self::load_profile_bf16(dir, profile, artifact, keep_fp32, false)
    }

    /// [`Model::load_profile_with`], optionally on BF16-rounded weights
    /// ([`Model::round_weights_to_bf16`]), which unquantized matrices,
    /// embeddings, norms and the head then use.
    pub fn load_profile_bf16(
        dir: impl AsRef<Path>,
        profile: crate::quant::Profile,
        artifact: Option<&Path>,
        keep_fp32: &[String],
        weights_bf16: bool,
    ) -> Result<Self> {
        Self::load_profile_checked(dir, profile, artifact, keep_fp32, weights_bf16, true)
    }

    /// Shared implementation of checkpoint plus optional overlay or RTN profile loading.
    fn load_profile_checked(
        dir: impl AsRef<Path>,
        profile: crate::quant::Profile,
        artifact: Option<&Path>,
        keep_fp32: &[String],
        weights_bf16: bool,
        verified: bool,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let mut model = Self::load_checkpoint(dir, verified)?;
        if weights_bf16 {
            model.round_weights_to_bf16();
        }
        model.profile = profile;
        ensure!(
            artifact.is_none() || profile.quantizes_body(),
            "W8 artifact supplied to an FP32 profile"
        );
        model.source = super::WeightsSource::Checkpoint {
            dir: dir.to_path_buf(),
            overlay: artifact.map(Path::to_path_buf),
            rtn: artifact.is_none() && profile.quantizes_body() && profile.weight_bits() <= 8,
        };
        if !profile.quantizes_body() {
            return Ok(model);
        }
        let started = Instant::now();
        ensure!(
            artifact.is_none() || profile.weight_bits() <= 8,
            "W8 artifacts apply only to 8-bit profiles; 16-bit weights are quantized at load"
        );
        let bytes = artifact.map(std::fs::read).transpose()?;
        let tensors = bytes.as_ref().map(|b| SafeTensors::deserialize(b)).transpose()?;
        // Overlay options: group size 32 or 64; `partial` overlays leave every
        // matrix they omit in FP32 (mixed precision).
        let mut group_size = 64;
        let mut partial = false;
        if let Some(bytes) = &bytes {
            ensure!(bytes.len() >= 8, "short overlay artifact");
            let len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
            let end = 8usize.checked_add(len).context("overlay header overflow")?;
            ensure!(end <= bytes.len(), "overlay header out of bounds");
            let header: serde_json::Value = serde_json::from_slice(&bytes[8..end])?;
            let meta = header.get("__metadata__").context("overlay metadata missing")?;
            let format = meta.get("format").and_then(|v| v.as_str());
            if profile.weights == crate::quant::Weights::Int4 {
                model.qat_overlay = Some(QatOverlayFacts::parse(
                    header.as_object().context("invalid overlay header")?,
                    model.config.n_layers,
                )?);
                if verified {
                    check_w4_overlay_source(meta.get("source_sha256").and_then(|v| v.as_str()))?;
                }
                let names = tensors.as_ref().unwrap().names();
                check_w4_overlay_tensors(&names, model.config.n_layers, format == Some(W4G32_ASYM_V2_FORMAT))?;
            } else {
                let check = |key: &str, expected: &str| -> Result<()> {
                    ensure!(
                        meta.get(key).and_then(|v| v.as_str()) == Some(expected),
                        "W8 metadata {key} mismatch"
                    );
                    Ok(())
                };
                ensure!(
                    format == Some(W8_FORMAT) || format == Some(W8_FORMAT_EXCEPTIONS),
                    "W8 metadata format must be {W8_FORMAT} or {W8_FORMAT_EXCEPTIONS}"
                );
                if verified {
                    check("source_sha256", WEIGHTS_SHA256)?;
                }
                check("model_revision", crate::config::MODEL_REVISION)?;
                check("include_head", "false")?;
                group_size = match meta.get("group_size").and_then(|v| v.as_str()) {
                    Some("32") => 32,
                    Some("64") => 64,
                    _ => anyhow::bail!("W8 metadata group_size must be 32 or 64"),
                };
                partial = meta.get("partial").and_then(|v| v.as_str()) == Some("true");
                check("scale_dtype", "f32")?;
                ensure!(
                    meta.get("rounding").and_then(|v| v.as_str()).is_some(),
                    "W8 metadata rounding missing"
                );
                check("activation_dtype", "f32")?;
                let names = tensors.as_ref().unwrap().names();
                check_overlay_tensors(
                    &names,
                    &body_matrix_names(model.config.n_layers),
                    partial,
                    format == Some(W8_FORMAT_EXCEPTIONS),
                )?;
            }
            model.overlay_sha256 = Some(format!("{:x}", Sha256::digest(bytes)));
        }
        if profile.weights == crate::quant::Weights::Int4 && !weights_bf16 {
            model.round_w4_embedding_and_head_to_bf16();
        }
        if let Some(tensors) = &tensors
            && profile.weights == crate::quant::Weights::Int4
        {
            model.apply_overlay_non_body(tensors)?;
        }
        // Build separately before mutating Weight handles (and their source views).
        let mut prepared = Vec::new();
        let make = |name: &str,
                    w: &Weight,
                    input: usize,
                    output: usize|
         -> Result<Option<Arc<crate::quant::linear::QuantLinear>>> {
            use crate::quant::linear::QuantLinear;
            if kept_fp32(keep_fp32, name) {
                return Ok(None);
            }
            let q = match profile.weights {
                crate::quant::Weights::Int4 => {
                    if let Some(tensors) = &tensors {
                        overlay_w4g32_matrix(tensors, name, (output, input))?
                    } else {
                        QuantLinear::quantize_w4g32_asym(model.w(w), output, input).map_err(anyhow::Error::msg)?
                    }
                }
                _ => {
                    if let Some(tensors) = &tensors {
                        let Some(q) = overlay_matrix(tensors, name, (output, input), group_size, partial)? else {
                            return Ok(None);
                        };
                        q
                    } else {
                        QuantLinear::quantize_bits(model.w(w), output, input, 64, profile.weight_bits())
                            .map_err(anyhow::Error::msg)?
                    }
                }
            };
            Ok(Some(Arc::new(q)))
        };
        let c = &model.config;
        for (i, l) in model.layers.iter().enumerate() {
            prepared.push(make(
                &format!("layers.{i}.attention.wqkv.weight"),
                &l.qkv,
                c.dim,
                c.query_dim() + 2 * c.kv_dim(),
            )?);
            prepared.push(make(
                &format!("layers.{i}.attention.wo.weight"),
                &l.wo,
                c.query_dim(),
                c.dim,
            )?);
            prepared.push(make(
                &format!("layers.{i}.feed_forward.w13.weight"),
                &l.w13,
                c.dim,
                2 * c.ffn_dim,
            )?);
            prepared.push(make(
                &format!("layers.{i}.feed_forward.w2.weight"),
                &l.w2,
                c.ffn_dim,
                c.dim,
            )?);
        }
        let mut prepared = prepared.into_iter();
        for l in &mut model.layers {
            l.qkv.quantized = prepared.next().flatten();
            l.wo.quantized = prepared.next().flatten();
            l.w13.quantized = prepared.next().flatten();
            l.w2.quantized = prepared.next().flatten();
        }
        model.quantize_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(model)
    }
    /// Weight and KV storage profile selected for this model.
    pub fn profile(&self) -> crate::quant::Profile {
        self.profile
    }
    /// This model with the KV half of its profile replaced by `kv`. The
    /// weights do not depend on it: a runner builds the cache per page and
    /// seals it into the profile's storage (`auto::ModelRequest::kv_cache`).
    pub fn with_kv_cache(mut self, kv: crate::quant::Kv) -> Self {
        self.profile.kv = kv;
        self
    }
    /// Weight storage of this model (`focr eval` reports it).
    pub fn memory_report(&self) -> MemoryReport {
        let qbytes = |w: &Weight| w.quantized.as_ref().map_or(0, |q| q.payload_bytes());
        let effective = |w: &Weight| w.quantized.as_ref().map_or(w.range.len(), |q| q.payload_bytes());
        let body = |f: &dyn Fn(&Weight) -> usize| {
            self.layers
                .iter()
                .map(|l| f(&l.qkv) + f(&l.wo) + f(&l.w13) + f(&l.w2))
                .sum::<usize>()
        };
        MemoryReport {
            profile: self.profile,
            source_mapping_bytes: self.map.len(),
            quantized_weight_payload_bytes: body(&qbytes),
            logical_decode_weight_scan_bytes: body(&effective) + effective(&self.output),
            quantize_ms: self.quantize_ms,
            overlay_sha256: self.overlay_sha256.clone(),
        }
    }
}

/// Weight storage of a loaded model.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryReport {
    /// Weight and KV storage profile of the loaded model.
    pub profile: crate::quant::Profile,
    /// Bytes of the mapped (or owned) checkpoint or kernel-ready file, and
    /// of the tensors kept beside a mapping in place of its own.
    pub source_mapping_bytes: usize,
    /// Bytes of quantized body codes, scales and exception columns.
    pub quantized_weight_payload_bytes: usize,
    /// Bytes one decode step scans through the body and head matrices.
    pub logical_decode_weight_scan_bytes: usize,
    /// Time quantizing at load or importing the overlay took.
    pub quantize_ms: f64,
    /// SHA-256 digest of the imported weight overlay, if any.
    pub overlay_sha256: Option<String>,
}

/// Names of the body matrices a W8 overlay may hold, layer by layer.
fn body_matrix_names(layers: usize) -> Vec<String> {
    (0..layers)
        .flat_map(|i| super::packed::BODY.map(|name| format!("layers.{i}.{name}.weight")))
        .collect()
}

/// Checks that a W8 overlay holds nothing but complete tensor sets of known
/// body matrices: codes with scales; exception columns with their values,
/// only beside codes and only when `exceptions` (format v2) allows them; and
/// every matrix unless the overlay is `partial`.
fn check_overlay_tensors(names: &[&str], matrices: &[String], partial: bool, exceptions: bool) -> Result<()> {
    let mut present: HashMap<&str, [bool; 4]> = matrices.iter().map(|m| (m.as_str(), [false; 4])).collect();
    for name in names {
        let (matrix, slot) = W8_SUFFIXES
            .iter()
            .enumerate()
            .find_map(|(slot, suffix)| Some((name.strip_suffix(suffix)?, slot)))
            .with_context(|| format!("W8 artifact has an unexpected tensor {name}"))?;
        let found = present
            .get_mut(matrix)
            .with_context(|| format!("W8 artifact has an unexpected tensor {name}"))?;
        ensure!(
            slot < 2 || exceptions,
            "W8 exception columns ({name}) need the format {W8_FORMAT_EXCEPTIONS}"
        );
        found[slot] = true;
    }
    for (matrix, [codes, scales, columns, values]) in present {
        ensure!(
            codes == scales,
            "W8 artifact holds only one of the codes and scales of {matrix}"
        );
        ensure!(
            columns == values && (codes || !columns),
            "W8 exception columns of {matrix} need their values and the matrix codes"
        );
        ensure!(codes || partial, "W8 artifact lacks {matrix} and is not marked partial");
    }
    Ok(())
}

/// Ties a W4 QAT overlay to the pinned checkpoint on a verified load.
///
/// The overlay replaces the body, while the embeddings and LM head still come
/// from the checkpoint it is applied to, so the overlay must have been trained
/// on those same weights. `source` is the overlay's `source_sha256` metadata.
/// The key is required, as it is for W8 overlays: a check that only runs when
/// the key is present passes every overlay that omits it. Unverified loads
/// (`--allow-unverified-weights`) do not call this.
fn check_w4_overlay_source(source: Option<&str>) -> Result<()> {
    let Some(source) = source else {
        anyhow::bail!(
            "W4 overlay metadata lacks source_sha256, so it cannot be tied to the pinned checkpoint: re-export it \
             (research/qat/train_qat.py, train_qat_v2.py and train_qat_v3_sparse.py record it) or load it with \
             --allow-unverified-weights"
        );
    };
    ensure!(
        source == WEIGHTS_SHA256,
        "W4 metadata source_sha256 mismatch: the overlay was trained on another checkpoint ({source})"
    );
    Ok(())
}

/// Checks that a W4 or mixed-precision V2 QAT overlay holds only complete body
/// tensor sets (`qweight` + `scales` + `zeros`, or `w8_codes` + `w8_scales` when
/// `allow_w8`) plus optional non-body tensors (`img_projector.weight`,
/// `norm.weight`, `layers.{i}.attention.sinks`).
fn check_w4_overlay_tensors(names: &[&str], layers: usize, allow_w8: bool) -> Result<()> {
    /// Recognized W4G32 and mixed-precision W8G64 tensor suffixes.
    const SUFFIXES: [&str; 5] = [".qweight", ".scales", ".zeros", ".w8_codes", ".w8_scales"];
    let bases: Vec<String> = (0..layers)
        .flat_map(|i| super::packed::BODY.map(|name| format!("layers.{i}.{name}")))
        .collect();
    let sinks: std::collections::HashSet<String> = (0..layers).map(|i| format!("layers.{i}.attention.sinks")).collect();
    let mut present: HashMap<&str, [bool; 5]> = bases.iter().map(|b| (b.as_str(), [false; 5])).collect();
    for &name in names {
        if name == "img_projector.weight" || name == "norm.weight" || sinks.contains(name) {
            continue;
        }
        let (base, slot) = SUFFIXES
            .iter()
            .enumerate()
            .find_map(|(slot, suffix)| Some((name.strip_suffix(suffix)?, slot)))
            .with_context(|| format!("W4 artifact has an unexpected tensor {name}"))?;
        let found = present
            .get_mut(base)
            .with_context(|| format!("W4 artifact has an unexpected tensor {name}"))?;
        ensure!(
            slot < 3 || allow_w8,
            "W4 mixed W8 tensor ({name}) needs the format {W4G32_ASYM_V2_FORMAT}"
        );
        found[slot] = true;
    }
    for (base, [qw, sc, zr, w8c, w8s]) in present {
        let is_w4 = qw && sc && zr && !w8c && !w8s;
        let is_w8 = allow_w8 && !qw && !sc && !zr && w8c && w8s;
        ensure!(
            is_w4 || is_w8,
            "W4 artifact has an incomplete or conflicting tensor set for {base}"
        );
    }
    Ok(())
}

/// Body matrix `name` (`[output, input]`) from a `falcon-ocr-w4g32-asym-v1` or
/// mixed-precision `falcon-ocr-w4g32-asym-v2` overlay: either W8G64
/// (`w8_codes` + `w8_scales`) or packed split-half W4G32 asymmetric
/// (`qweight` + BF16 `scales` + BF16 `zeros`).
fn overlay_w4g32_matrix(
    tensors: &SafeTensors<'_>,
    name: &str,
    (output, input): (usize, usize),
) -> Result<crate::quant::linear::QuantLinear> {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    let w8_codes_name = format!("{base}.w8_codes");
    if tensors.names().iter().any(|n| **n == w8_codes_name) {
        let codes = tensors.tensor(&w8_codes_name)?;
        let scales = tensors.tensor(&format!("{base}.w8_scales"))?;
        ensure!(
            codes.dtype() == Dtype::I8 && codes.shape() == [output, input],
            "W8G64 codes dtype/shape for {name}"
        );
        ensure!(
            scales.dtype() == Dtype::F32 && scales.shape() == [output, input.div_ceil(64)],
            "W8G64 scales dtype/shape for {name}"
        );
        let codes = codes.data().iter().map(|&x| x as i8).collect();
        let scales = scales
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        return crate::quant::linear::QuantLinear::from_parts(output, input, 64, codes, scales);
    }
    packed_w4_matrix(tensors, name, (output, input))
}

/// Load a prepacked split-half W4G32 asymmetric matrix (`qweight`, `scales`,
/// `zeros`) from `tensors` into a [`crate::quant::linear::QuantLinear`].
pub(crate) fn packed_w4_matrix(
    tensors: &SafeTensors<'_>,
    name: &str,
    (output, input): (usize, usize),
) -> Result<crate::quant::linear::QuantLinear> {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    let qweight = tensors.tensor(&format!("{base}.qweight"))?;
    let scales = tensors.tensor(&format!("{base}.scales"))?;
    let zeros = tensors.tensor(&format!("{base}.zeros"))?;
    ensure!(
        qweight.dtype() == Dtype::U8 && qweight.shape() == [output, input / 2],
        "W4G32 qweight dtype/shape for {name}"
    );
    ensure!(
        scales.dtype() == Dtype::BF16 && scales.shape() == [output, input / 32],
        "W4G32 scales dtype/shape for {name}"
    );
    ensure!(
        zeros.dtype() == Dtype::BF16 && zeros.shape() == [output, input / 32],
        "W4G32 zeros dtype/shape for {name}"
    );
    let packed = qweight.data().to_vec();
    let sz: Vec<u32> = scales
        .data()
        .chunks_exact(2)
        .zip(zeros.data().chunks_exact(2))
        .map(|(s, z)| {
            let s16 = u16::from_le_bytes(s.try_into().unwrap()) as u32;
            let z16 = u16::from_le_bytes(z.try_into().unwrap()) as u32;
            s16 | (z16 << 16)
        })
        .collect();
    crate::quant::linear::QuantLinear::from_u4g32_asym_parts(output, input, packed, sz)
}

/// Body matrix `name` (`[output, input]`, one scale per `group_size`
/// inputs) from a W8 overlay: its codes and scales and any exception
/// columns; `None` when a `partial` overlay leaves it out (it stays FP32).
fn overlay_matrix(
    tensors: &SafeTensors<'_>,
    name: &str,
    (output, input): (usize, usize),
    group_size: usize,
    partial: bool,
) -> Result<Option<crate::quant::linear::QuantLinear>> {
    let codes_name = format!("{name}.__w8_codes");
    if partial && !tensors.names().iter().any(|n| **n == codes_name) {
        return Ok(None);
    }
    let codes = tensors.tensor(&codes_name)?;
    let scales = tensors.tensor(&format!("{name}.__w8_scales"))?;
    ensure!(
        codes.dtype() == Dtype::I8 && codes.shape() == [output, input],
        "W8 codes dtype/shape for {name}"
    );
    ensure!(
        scales.dtype() == Dtype::F32 && scales.shape() == [output, input.div_ceil(group_size)],
        "W8 scales dtype/shape for {name}"
    );
    let codes = codes.data().iter().map(|&x| x as i8).collect();
    let scales = scales
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let q = crate::quant::linear::QuantLinear::from_parts(output, input, group_size, codes, scales)?;
    Ok(Some(match overlay_exceptions(tensors, name, output)? {
        Some((columns, values)) => q
            .with_exceptions(columns, values)
            .with_context(|| format!("W8 exception columns of {name}"))?,
        None => q,
    }))
}

/// The exception columns and FP32 values a W8 overlay holds for matrix
/// `name` (`output` rows), if any; `QuantLinear::with_exceptions` checks
/// them.
fn overlay_exceptions(tensors: &SafeTensors<'_>, name: &str, output: usize) -> Result<Option<(Vec<i32>, Vec<f32>)>> {
    let columns_name = format!("{name}{}", W8_SUFFIXES[2]);
    if !tensors.names().iter().any(|n| **n == columns_name) {
        return Ok(None);
    }
    let columns = tensors.tensor(&columns_name)?;
    let values = tensors.tensor(&format!("{name}{}", W8_SUFFIXES[3]))?;
    let count = columns.shape().first().copied().unwrap_or(0);
    ensure!(
        columns.dtype() == Dtype::I32 && columns.shape() == [count],
        "W8 exception columns dtype/shape for {name}"
    );
    ensure!(
        values.dtype() == Dtype::F32 && values.shape() == [output, count],
        "W8 exception values dtype/shape for {name}"
    );
    let columns = columns
        .data()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let values = values
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Ok(Some((columns, values)))
}

/// Read the exception-column bytes, whether an overlay uses groups of 32,
/// and whether a partial overlay leaves any body matrices in FP32.
pub(crate) fn overlay_facts(path: &Path, layers: usize) -> Result<(usize, bool, bool)> {
    let header = super::packed::safetensors_header(path).with_context(|| format!("read {}", path.display()))?;
    let metadata = |key| {
        header
            .get("__metadata__")
            .and_then(|meta| meta.get(key))
            .and_then(serde_json::Value::as_str)
    };
    let mixed_body = metadata("partial") == Some("true")
        && body_matrix_names(layers)
            .iter()
            .any(|name| !header.contains_key(&format!("{name}{}", W8_SUFFIXES[0])));
    Ok((
        super::packed::tensor_bytes_with_suffix(&header, &W8_SUFFIXES[2..]),
        metadata("group_size") == Some("32"),
        mixed_body,
    ))
}

/// FP32 bits rounded to the nearest BF16 value (ties to even), as FP32 bits.
/// NaN and infinity are returned unchanged.
pub(super) fn round_bf16_bits(bits: u32) -> u32 {
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return bits;
    }
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000
}

/// Whether the loader keeps the body matrix `name` in FP32 for `keep_fp32`
/// (`--keep-fp32`): a pattern matches it.
fn kept_fp32(keep_fp32: &[String], name: &str) -> bool {
    keep_fp32.iter().any(|pattern| glob_match(pattern, name))
}

/// Whether the loader keeps any of the `layers` layers' body matrices in
/// FP32 for `keep_fp32`: the body is then not uniformly quantized
/// ([`Model::body_bits`] finds none), as a plan can tell from the names
/// alone.
pub(crate) fn keeps_body_fp32(keep_fp32: &[String], layers: usize) -> bool {
    body_matrix_names(layers).iter().any(|name| kept_fp32(keep_fp32, name))
}

/// `*` in `pattern` matches any run of characters; everything else literally.
fn glob_match(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if !name.starts_with(first) || !name[first.len()..].ends_with(last) {
        return false;
    }
    let mut rest = &name[first.len()..name.len() - last.len()];
    for part in &parts[1..parts.len() - 1] {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests;
