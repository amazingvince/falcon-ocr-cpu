//! Kernel-ready model files: writing a model with its screened head
//! and mapping one back in place.
use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    ops::Range,
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::{
    config::{ModelConfig, WEIGHTS_SHA256},
    quant::{Profile, Weights, linear::QuantLinear},
};

use super::{Layer, Model, Store, Weight, rope::temporal_factors};

/// Format tag of kernel-ready files with quantized bodies and no exception
/// columns.
pub const PACKED_FORMAT: &str = "falcon-ocr-kernel-v1";
/// Format tag of kernel-ready files whose body has exception columns (an
/// overlay of format `falcon-ocr-attempt3-w8g64-v2`): [`PACKED_FORMAT`] plus
/// `layers.{i}.{matrix}.__exc_cols` (I32 `[k]`) and `.__exc_vals` (F32
/// `[out, k]`), which the tensor digest takes after that matrix's scales
/// (the file stores tensors in the safetensors writer's own order). Binaries
/// that predate exception columns refuse it instead of computing with the
/// columns zeroed; files without exception columns keep [`PACKED_FORMAT`].
pub const PACKED_FORMAT_EXCEPTIONS: &str = "falcon-ocr-kernel-v2";
/// Format tag of kernel-ready files with unquantized FP32 body matrices.
pub const PACKED_FORMAT_FP32: &str = "falcon-ocr-kernel-fp32-v1";
/// Format tag of kernel-ready files with QAT W4G32 asymmetric / mixed W8G64
/// body matrices: each body matrix is either W4G32 asymmetric
/// (`__qweight` U8 `[out, in/2]` + `__sz` U32 `[out, in/32]`) or W8G64
/// symmetric (`__codes` I8 `[out, in]` + `__scales` F32 `[out, in/64]`).
pub const PACKED_FORMAT_W4: &str = "falcon-ocr-kernel-w4-v1";
/// The body matrices of a layer, in writer and digest order.
pub(super) const BODY: [&str; 4] = ["attention.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2"];
/// Tensor suffixes of a body matrix's exception columns and values.
const EXCEPTION_SUFFIXES: [&str; 2] = [".__exc_cols", ".__exc_vals"];

impl Model {
    /// Write a kernel-ready model file: every tensor this model
    /// reads, in the layout its kernels use (FP32 embedding, head, norms,
    /// projector and sinks; FP32 body matrices or 8/16-bit codes with FP32
    /// scales and any exception columns; the INT8 head screen and its bound
    /// constants), so `load_packed` maps it with no conversion. Needs a prepared
    /// screened head. FP32 bodies use [`PACKED_FORMAT_FP32`]; quantized bodies
    /// use [`PACKED_FORMAT_EXCEPTIONS`] with exception columns or
    /// [`PACKED_FORMAT`] without them.
    pub fn write_packed(&self, path: impl AsRef<Path>) -> Result<()> {
        let profile = self.profile;
        let format = if profile.weights == Weights::F32 {
            PackedFormat::Fp32
        } else if profile.weights == Weights::Int4 {
            PackedFormat::MixedW4
        } else {
            PackedFormat::Quantized {
                exceptions: self.exception_bytes() > 0,
            }
        };
        let prepared_screen = if format == PackedFormat::MixedW4 {
            self.screened.get()
        } else {
            Some(
                self.screened
                    .get()
                    .context("prepare the screened head before packing")?,
            )
        };
        let c = &self.config;
        let fp32 = |w: &Weight| -> &[u8] { self.map.slice(w.range.clone()) };
        let to_bf16 = |w: &Weight| -> Vec<u16> {
            self.w(w)
                .iter()
                .map(|&x| (super::load::round_bf16_bits(x.to_bits()) >> 16) as u16)
                .collect()
        };
        let emb_bf16_storage;
        let out_bf16_storage;
        let mut bf16_screen = None;
        let mut tensors: Vec<(String, Dtype, Vec<usize>, &[u8])> = Vec::new();
        match &self.embedding {
            super::EmbeddingWeight::Dense(w) => {
                let (emb_dtype, emb_bytes): (Dtype, &[u8]) = if format == PackedFormat::MixedW4 {
                    let bytes = if w.bf16 {
                        fp32(w)
                    } else {
                        emb_bf16_storage = to_bf16(w);
                        bytemuck::cast_slice(&emb_bf16_storage)
                    };
                    (Dtype::BF16, bytes)
                } else {
                    ensure!(!w.bf16, "non-MixedW4 packed files require FP32 embeddings");
                    (Dtype::F32, fp32(w))
                };
                tensors.push((
                    "tok_embeddings.weight".into(),
                    emb_dtype,
                    vec![c.vocab_size, c.dim],
                    emb_bytes,
                ));
            }
            super::EmbeddingWeight::Int8G64 {
                q_range,
                scale_range,
                scale_bf16,
                ..
            } => {
                ensure!(
                    format == PackedFormat::MixedW4,
                    "INT8 G=64 tok_embeddings is only supported in MixedW4 packed files"
                );
                tensors.push((
                    "tok_embeddings.qweight".into(),
                    Dtype::I8,
                    vec![c.vocab_size, c.dim],
                    self.map.slice(q_range.clone()),
                ));
                tensors.push((
                    "tok_embeddings.scales".into(),
                    if *scale_bf16 { Dtype::BF16 } else { Dtype::F32 },
                    vec![c.vocab_size, c.dim / 64],
                    self.map.slice(scale_range.clone()),
                ));
            }
        }
        let (out_dtype, out_bytes): (Dtype, &[u8]) = if format == PackedFormat::MixedW4 {
            let bytes = if self.output.bf16 {
                fp32(&self.output)
            } else {
                out_bf16_storage = to_bf16(&self.output);
                if prepared_screen.is_some() {
                    bf16_screen = Some(crate::head_screen::ScreenedHead::build_bf16(
                        &out_bf16_storage,
                        c.vocab_size,
                        c.dim,
                    )?);
                }
                bytemuck::cast_slice(&out_bf16_storage)
            };
            (Dtype::BF16, bytes)
        } else {
            (Dtype::F32, fp32(&self.output))
        };
        let screen = bf16_screen.as_ref().or(prepared_screen);
        tensors.extend([
            (
                "img_projector.weight".into(),
                Dtype::F32,
                vec![c.dim, c.patch_dim()],
                fp32(&self.projector),
            ),
            ("norm.weight".into(), Dtype::F32, vec![c.dim], fp32(&self.norm)),
            ("output.weight".into(), out_dtype, vec![c.vocab_size, c.dim], out_bytes),
            (
                "freqs_cis_golden".into(),
                Dtype::F32,
                vec![c.n_heads, c.head_dim / 4, 2],
                fp32(&self.golden),
            ),
        ]);
        let mut bits = None;
        let shapes = body_shapes(c);
        for (i, layer) in self.layers.iter().enumerate() {
            tensors.push((
                format!("layers.{i}.attention.sinks"),
                Dtype::F32,
                vec![c.n_heads],
                fp32(&layer.sinks),
            ));
            for ((name, weight), &(out, input)) in BODY
                .iter()
                .zip([&layer.qkv, &layer.wo, &layer.w13, &layer.w2])
                .zip(&shapes)
            {
                if format == PackedFormat::Fp32 {
                    tensors.push((
                        format!("layers.{i}.{name}.weight"),
                        Dtype::F32,
                        vec![out, input],
                        fp32(weight),
                    ));
                    continue;
                }
                let q = weight
                    .quantized
                    .as_ref()
                    .with_context(|| format!("layer {i} {name} is not quantized"))?;
                if format == PackedFormat::MixedW4 {
                    ensure!(
                        (q.bits() == 4 && q.group_size() == 32) || (q.bits() == 8 && q.group_size() == 64),
                        "unsupported mixed-W4 matrix format: bits={} group={}",
                        q.bits(),
                        q.group_size()
                    );
                } else {
                    ensure!(
                        *bits.get_or_insert(q.bits()) == q.bits() && q.group_size() == 64,
                        "mixed packing formats"
                    );
                }
                tensors.extend(matrix_tensors(&format!("layers.{i}.{name}"), q));
            }
        }
        let screen_constants = if let Some(screen) = screen {
            let (screen_codes, screen_scales, weight_abs_max, kappa) = screen.raw_parts();
            tensors.push((
                "output.__screen_codes".into(),
                Dtype::I8,
                vec![c.vocab_size, c.dim],
                screen_codes,
            ));
            tensors.push((
                "output.__screen_scales".into(),
                Dtype::F32,
                vec![c.vocab_size, c.dim / 64],
                screen_scales,
            ));
            Some((weight_abs_max, kappa))
        } else {
            None
        };
        let mut metadata = HashMap::new();
        metadata.insert("format".to_owned(), format.tag().to_owned());
        metadata.insert("profile".to_owned(), profile.label().to_owned());
        let weight_bits = if format == PackedFormat::Fp32 {
            32
        } else if format == PackedFormat::MixedW4 {
            4
        } else {
            bits.unwrap_or(8)
        };
        metadata.insert("weight_bits".to_owned(), weight_bits.to_string());
        if format == PackedFormat::MixedW4 {
            metadata.insert("group_size".to_owned(), "32".to_owned());
            if let Some(facts) = self.qat_overlay
                && facts.kv_q8_layers != 0
            {
                let kv_list: Vec<String> = (0..c.n_layers)
                    .filter(|&i| (facts.kv_q8_layers & (1u32 << i)) != 0)
                    .map(|i| i.to_string())
                    .collect();
                metadata.insert("kv_q8_layers".to_owned(), kv_list.join(","));
            }
        } else if matches!(format, PackedFormat::Quantized { .. }) {
            metadata.insert("group_size".to_owned(), "64".to_owned());
        }
        metadata.insert("source_sha256".to_owned(), self.weights_sha256.clone());
        metadata.insert("model_revision".to_owned(), crate::config::MODEL_REVISION.to_owned());
        metadata.insert("config".to_owned(), serde_json::to_string(&self.config)?);
        if let Some((weight_abs_max, kappa)) = screen_constants {
            metadata.insert(
                "screen_weight_abs_max".to_owned(),
                format!("{:08x}", weight_abs_max.to_bits()),
            );
            metadata.insert("screen_kappa".to_owned(), format!("{:08x}", kappa.to_bits()));
        }
        if let Some(sha) = &self.overlay_sha256 {
            let key = if format == PackedFormat::MixedW4 {
                "w4_artifact_sha256"
            } else {
                "w8_artifact_sha256"
            };
            metadata.insert(key.to_owned(), sha.clone());
        }
        metadata.insert(
            "tensors_sha256".to_owned(),
            packed_digest(tensors.iter().map(|(n, _, _, d)| (n.as_str(), *d))),
        );
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, data)| {
                Ok((
                    name.clone(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, Some(metadata), path.as_ref())?;
        Ok(())
    }

    /// The profile a kernel-ready model file holds, from its header alone
    /// (the tensors are not read).
    pub fn packed_profile(path: impl AsRef<Path>) -> Result<crate::quant::Profile> {
        let path = path.as_ref();
        let header = safetensors_header(path).with_context(|| format!("read {}", path.display()))?;
        let meta = metadata(&header)?;
        if meta.get("format").map(String::as_str) == Some(super::unified::UNIFIED_PACK_FORMAT) {
            return Ok(Model::unified_pack_profile_from_header(&header, &meta));
        }
        let format = packed_format(&meta).with_context(|| format!("{} is not a kernel-ready file", path.display()))?;
        packed_profile(&meta, format)
    }

    /// Map a kernel-ready model file written by [`Model::write_packed`] and
    /// use every tensor in place: no conversion, and no hash of the whole
    /// file unless `verify` (a digest of every tensor against the header).
    pub fn load_packed(path: impl AsRef<Path>, verify: bool) -> Result<Self> {
        Self::load_packed_checked(path, verify, true)
    }

    /// [`Model::load_packed`] with optional `check_source_digest = false` so
    /// `--allow-unverified-weights` skips only the pinned `WEIGHTS_SHA256`
    /// comparison while preserving every structural and metadata check.
    pub(crate) fn load_packed_checked(path: impl AsRef<Path>, verify: bool, check_source_digest: bool) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: read-only mapping shared by every tensor view; the file must
        // stay unchanged while the model is loaded (as for `Model::load`).
        let map = Arc::new(unsafe { Mmap::map(&file)? });
        Self::load_packed_from_map(map, path, verify, check_source_digest, true)
    }

    /// Map and validate a kernel-ready model from an existing `Mmap`,
    /// optionally skipping `ModelConfig::validate` in unit tests that use
    /// compact synthetic dimensions.
    fn load_packed_from_map(
        map: Arc<Mmap>,
        path: &Path,
        verify: bool,
        check_source_digest: bool,
        validate_config: bool,
    ) -> Result<Self> {
        let started = Instant::now();
        let tensors = SafeTensors::deserialize(&map)?;
        let (_, header) = SafeTensors::read_metadata(&map)?;
        let meta = header.metadata().as_ref().context("packed model metadata missing")?;
        let get = |key: &str| {
            meta.get(key)
                .map(String::as_str)
                .with_context(|| format!("packed metadata {key} missing"))
        };
        let format = packed_format(meta).context("not a kernel-ready file")?;
        let source_sha256 = get("source_sha256")?;
        if check_source_digest {
            ensure!(
                source_sha256 == WEIGHTS_SHA256,
                "packed file comes from another checkpoint"
            );
        }
        ensure!(
            get("model_revision")? == crate::config::MODEL_REVISION,
            "packed file comes from another revision"
        );
        let config: ModelConfig = serde_json::from_str(get("config")?)?;
        if validate_config {
            config.validate()?;
        }
        let profile = packed_profile(meta, format)?;
        validate_weight_format(meta, format, profile)?;
        let bits = profile.weight_bits();
        let constant = |key: &str| -> Result<f32> { Ok(f32::from_bits(u32::from_str_radix(get(key)?, 16)?)) };
        let find = |name: &str, dtype: Dtype, shape: &[usize]| tensor_range(&tensors, &map, name, dtype, shape);
        let fp32 =
            |name: &str, shape: &[usize]| -> Result<Weight> { map_packed_weight(&tensors, &map, name, shape, false) };
        let fp32_or_bf16 = |name: &str, shape: &[usize]| -> Result<Weight> {
            map_packed_weight(&tensors, &map, name, shape, format == PackedFormat::MixedW4)
        };
        let c = &config;
        let embedding = map_packed_embedding(&tensors, &map, c, format)?;
        let projector = fp32("img_projector.weight", &[c.dim, c.patch_dim()])?;
        let norm = fp32("norm.weight", &[c.dim])?;
        let output = fp32_or_bf16("output.weight", &[c.vocab_size, c.dim])?;
        let golden = fp32("freqs_cis_golden", &[c.n_heads, c.head_dim / 4, 2])?;
        let shapes = body_shapes(c);
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut mixed_body_bytes = 0usize;
        let mut mixed_has_w8 = false;
        for i in 0..c.n_layers {
            let mut body = Vec::with_capacity(4);
            for (name, &(out, input)) in BODY.iter().zip(&shapes) {
                let prefix = format!("layers.{i}.{name}");
                match format {
                    PackedFormat::Fp32 => {
                        body.push(fp32(&format!("{prefix}.weight"), &[out, input])?);
                    }
                    PackedFormat::Quantized { exceptions } => {
                        let q = map_matrix(&tensors, &map, &prefix, (out, input), bits, exceptions)?;
                        // Quantized matrices are only read through their codes.
                        body.push(Weight {
                            range: 0..0,
                            quantized: Some(Arc::new(q)),
                            bf16: false,
                        });
                    }
                    PackedFormat::MixedW4 => {
                        let q = map_mixed_w4_matrix(&tensors, &map, &prefix, (out, input))?;
                        mixed_body_bytes += q.payload_bytes();
                        if q.bits() == 8 {
                            mixed_has_w8 = true;
                        }
                        body.push(Weight {
                            range: 0..0,
                            quantized: Some(Arc::new(q)),
                            bf16: false,
                        });
                    }
                }
            }
            let mut body = body.into_iter();
            layers.push(Layer {
                qkv: body.next().unwrap(),
                wo: body.next().unwrap(),
                w13: body.next().unwrap(),
                w2: body.next().unwrap(),
                sinks: fp32(&format!("layers.{i}.attention.sinks"), &[c.n_heads])?,
            });
        }
        let qat_overlay = if format == PackedFormat::MixedW4 {
            let mut kv_q8_layers = 0u32;
            if let Some(list) = meta.get("kv_q8_layers") {
                for id in list.split(',').filter(|s| !s.trim().is_empty()) {
                    let i: usize = id.trim().parse().context("invalid packed kv_q8_layers")?;
                    ensure!(
                        i < c.n_layers && i < u32::BITS as usize,
                        "invalid packed Q8 KV layer {i}"
                    );
                    kv_q8_layers |= 1 << i;
                }
            }
            Some(super::QatOverlayFacts {
                kv_q8_layers,
                body_bytes: mixed_body_bytes,
                has_w8: mixed_has_w8,
                embedding_bytes: Some(match &embedding {
                    super::EmbeddingWeight::Dense(w) => w.range.len(),
                    super::EmbeddingWeight::Int8G64 {
                        q_range, scale_range, ..
                    } => q_range.len().saturating_add(scale_range.len()),
                }),
            })
        } else {
            None
        };
        let has_screen_codes = tensors.tensor("output.__screen_codes").is_ok();
        let has_screen_scales = tensors.tensor("output.__screen_scales").is_ok();
        ensure!(
            has_screen_codes == has_screen_scales,
            "packed file has incomplete output screen (expected both output.__screen_codes and output.__screen_scales)"
        );
        if format != PackedFormat::MixedW4 {
            ensure!(has_screen_codes, "packed tensor output.__screen_codes missing");
        }
        let screened = OnceLock::new();
        if has_screen_codes {
            let screen = crate::head_screen::ScreenedHead::from_mapped(
                c.vocab_size,
                c.dim,
                &map,
                find("output.__screen_codes", Dtype::I8, &[c.vocab_size, c.dim])?,
                find("output.__screen_scales", Dtype::F32, &[c.vocab_size, c.dim / 64])?,
                constant("screen_weight_abs_max")?,
                constant("screen_kappa")?,
            )?;
            let _ = screened.set(screen);
        }
        if verify {
            // Recompute in the tensor order `write_packed` hashes.
            let names = tensors.names();
            let embed_i8g64 = matches!(embedding, super::EmbeddingWeight::Int8G64 { .. });
            let order = packed_order(
                &config,
                format,
                |matrix| {
                    names
                        .iter()
                        .any(|n| n.strip_suffix(EXCEPTION_SUFFIXES[0]) == Some(matrix))
                },
                |matrix| names.iter().any(|n| n.strip_suffix(".__qweight") == Some(matrix)),
                embed_i8g64,
                has_screen_codes,
            );
            ensure!(names.len() == order.len(), "packed file has unexpected tensors");
            let digest = packed_digest(
                order
                    .iter()
                    .map(|n| (n.as_str(), tensors.tensor(n).map(|t| t.data()).unwrap_or(&[]))),
            );
            ensure!(digest == get("tensors_sha256")?, "packed tensor digest mismatch");
        }
        let temporal = temporal_factors(&config);
        Ok(Self {
            config,
            map: Store::Mapped(map),
            embedding,
            projector,
            norm,
            output,
            golden,
            temporal,
            layers,
            packed: OnceLock::new(),
            screened,
            profile,
            quantize_ms: started.elapsed().as_secs_f64() * 1000.0,
            qat_overlay,
            overlay_sha256: overlay_digest(meta, Some(format)),
            source: super::WeightsSource::Packed {
                path: path.to_path_buf(),
            },
            weights_sha256: source_sha256.to_owned(),
            unverified_weights: !check_source_digest,
            lastkv: None,
        })
    }
}

/// Body tensor layout identified by a kernel-ready file's format tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedFormat {
    /// Unquantized FP32 body matrices (`PACKED_FORMAT_FP32`).
    Fp32,
    /// Group-64 INT8/INT16 body matrices (`PACKED_FORMAT` / `PACKED_FORMAT_EXCEPTIONS`).
    Quantized {
        /// Whether FP32 exception-column tensors are permitted (`v2`).
        exceptions: bool,
    },
    /// Mixed W4G32 asymmetric and W8G64 symmetric body matrices (`PACKED_FORMAT_W4`).
    MixedW4,
}

impl PackedFormat {
    /// The public format string for this body layout.
    fn tag(self) -> &'static str {
        match self {
            Self::Fp32 => PACKED_FORMAT_FP32,
            Self::Quantized { exceptions: false } => PACKED_FORMAT,
            Self::Quantized { exceptions: true } => PACKED_FORMAT_EXCEPTIONS,
            Self::MixedW4 => PACKED_FORMAT_W4,
        }
    }
}

/// The body tensor layout a kernel-ready file's metadata identifies.
fn packed_format(meta: &HashMap<String, String>) -> Option<PackedFormat> {
    match meta.get("format").map(String::as_str) {
        Some(PACKED_FORMAT_FP32) => Some(PackedFormat::Fp32),
        Some(PACKED_FORMAT) => Some(PackedFormat::Quantized { exceptions: false }),
        Some(PACKED_FORMAT_EXCEPTIONS) => Some(PackedFormat::Quantized { exceptions: true }),
        Some(PACKED_FORMAT_W4) => Some(PackedFormat::MixedW4),
        _ => None,
    }
}

/// Parse the stored profile, requiring matching weight storage for the format.
fn packed_profile(meta: &HashMap<String, String>, format: PackedFormat) -> Result<Profile> {
    let label = meta.get("profile").context("packed metadata profile missing")?;
    let profile =
        <Profile as clap::ValueEnum>::from_str(label, false).map_err(|e| anyhow::anyhow!("packed profile: {e}"))?;
    ensure!(
        format != PackedFormat::Fp32 || profile.weights == Weights::F32,
        "packed weight format"
    );
    ensure!(
        format != PackedFormat::MixedW4 || profile.weights == Weights::Int4,
        "packed weight format"
    );
    Ok(profile)
}

/// Check the profile's weight bits and quantization group metadata.
fn validate_weight_format(meta: &HashMap<String, String>, format: PackedFormat, profile: Profile) -> Result<()> {
    let bits: u32 = meta
        .get("weight_bits")
        .context("packed metadata weight_bits missing")?
        .parse()?;
    let matches_format = match format {
        PackedFormat::Fp32 => profile.weights == Weights::F32 && !meta.contains_key("group_size"),
        PackedFormat::Quantized { .. } => {
            profile.quantizes_body() && meta.get("group_size").map(String::as_str) == Some("64")
        }
        PackedFormat::MixedW4 => {
            profile.weights == Weights::Int4 && meta.get("group_size").map(String::as_str) == Some("32")
        }
    };
    ensure!(bits == profile.weight_bits() && matches_format, "packed weight format");
    Ok(())
}

/// Output and input dimensions of each matrix in [`BODY`].
fn body_shapes(c: &ModelConfig) -> [(usize, usize); 4] {
    [
        (c.query_dim() + 2 * c.kv_dim(), c.dim),
        (c.dim, c.query_dim()),
        (2 * c.ffn_dim, c.dim),
        (c.dim, c.ffn_dim),
    ]
}

/// Map `tok_embeddings` from `tensors`, supporting `Dtype::F32` always and
/// either `Dtype::BF16` (`tok_embeddings.weight`) or symmetric group-64 INT8
/// (`tok_embeddings.qweight` + `tok_embeddings.scales`) in `MixedW4` files.
fn map_packed_embedding(
    tensors: &SafeTensors<'_>,
    map: &Arc<Mmap>,
    c: &ModelConfig,
    format: PackedFormat,
) -> Result<super::EmbeddingWeight> {
    let has_weight = tensors.tensor("tok_embeddings.weight").is_ok();
    let has_qweight = tensors.tensor("tok_embeddings.qweight").is_ok();
    let has_scales = tensors.tensor("tok_embeddings.scales").is_ok();
    ensure!(
        !(has_weight && (has_qweight || has_scales)),
        "packed file contains both tok_embeddings.weight and quantized tok_embeddings"
    );
    if format != PackedFormat::MixedW4 {
        ensure!(
            !has_qweight && !has_scales,
            "quantized tok_embeddings is only supported in {PACKED_FORMAT_W4} files"
        );
        return Ok(super::EmbeddingWeight::Dense(map_packed_weight(
            tensors,
            map,
            "tok_embeddings.weight",
            &[c.vocab_size, c.dim],
            false,
        )?));
    }
    if has_weight {
        return Ok(super::EmbeddingWeight::Dense(map_packed_weight(
            tensors,
            map,
            "tok_embeddings.weight",
            &[c.vocab_size, c.dim],
            true,
        )?));
    }
    ensure!(
        has_qweight && has_scales,
        "packed file lacks complete tok_embeddings (expected tok_embeddings.weight or tok_embeddings.qweight + tok_embeddings.scales)"
    );
    ensure!(
        c.dim > 0 && c.dim.is_multiple_of(64),
        "INT8 G=64 tok_embeddings requires dim to be a positive multiple of 64"
    );
    let q_range = tensor_range(
        tensors,
        map,
        "tok_embeddings.qweight",
        Dtype::I8,
        &[c.vocab_size, c.dim],
    )?;
    let expected_q_bytes = c
        .vocab_size
        .checked_mul(c.dim)
        .context("tok_embeddings.qweight byte count overflow")?;
    ensure!(
        q_range.len() == expected_q_bytes,
        "tok_embeddings.qweight byte length mismatch"
    );
    let groups = c.dim / 64;
    let sc_tensor = tensors.tensor("tok_embeddings.scales")?;
    let scale_bf16 = match sc_tensor.dtype() {
        Dtype::BF16 => true,
        Dtype::F32 => false,
        other => anyhow::bail!("packed tensor tok_embeddings.scales: unexpected dtype {other:?}"),
    };
    let scale_range = tensor_range(
        tensors,
        map,
        "tok_embeddings.scales",
        sc_tensor.dtype(),
        &[c.vocab_size, groups],
    )?;
    let scale_elem_bytes = if scale_bf16 { 2 } else { 4 };
    let expected_s_bytes = c
        .vocab_size
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(scale_elem_bytes))
        .context("tok_embeddings.scales byte count overflow")?;
    ensure!(
        scale_range.len() == expected_s_bytes,
        "tok_embeddings.scales byte length mismatch"
    );
    let scale_bytes = &map[scale_range.clone()];
    if scale_bf16 {
        for chunk in scale_bytes.chunks_exact(2) {
            let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
            let val = f32::from_bits(bits);
            ensure!(
                val.is_finite() && (128.0_f32 * val.abs()).is_finite(),
                "non-finite or overflowing BF16 scale in tok_embeddings.scales"
            );
        }
    } else {
        for chunk in scale_bytes.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(
                val.is_finite() && (128.0_f32 * val.abs()).is_finite(),
                "non-finite or overflowing F32 scale in tok_embeddings.scales"
            );
        }
    }
    Ok(super::EmbeddingWeight::Int8G64 {
        q_range,
        scale_range,
        scale_bf16,
        prot: None,
    })
}

/// Map an unquantized `Weight` from `tensors`, accepting `Dtype::F32` always and
/// `Dtype::BF16` when `allow_bf16` is true (`MixedW4` embeddings and LM head),
/// and validating that every element is finite.
fn map_packed_weight(
    tensors: &SafeTensors<'_>,
    map: &Arc<Mmap>,
    name: &str,
    shape: &[usize],
    allow_bf16: bool,
) -> Result<Weight> {
    let t = tensors
        .tensor(name)
        .with_context(|| format!("packed tensor {name} missing"))?;
    let count: usize = shape.iter().product();
    if allow_bf16 && t.dtype() == Dtype::BF16 {
        let range = tensor_range(tensors, map, name, Dtype::BF16, shape)?;
        let buf = crate::buf::Buf::<u16>::mapped(map, range.clone(), count)?;
        ensure!(
            buf.iter().all(|&u| (u & 0x7F80) != 0x7F80),
            "non-finite BF16 weight in packed tensor {name}"
        );
        Ok(Weight {
            range,
            quantized: None,
            bf16: true,
        })
    } else {
        let range = tensor_range(tensors, map, name, Dtype::F32, shape)?;
        let buf = crate::buf::Buf::<f32>::mapped(map, range.clone(), count)?;
        ensure!(
            buf.iter().all(|x| x.is_finite()),
            "non-finite F32 weight in packed tensor {name}"
        );
        Ok(Weight {
            range,
            quantized: None,
            bf16: false,
        })
    }
}

/// Byte range of tensor `name` in `map`, which must have `dtype` and `shape`.
fn tensor_range(
    tensors: &SafeTensors<'_>,
    map: &Mmap,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<Range<usize>> {
    let t = tensors
        .tensor(name)
        .with_context(|| format!("packed tensor {name} missing"))?;
    ensure!(
        t.dtype() == dtype && t.shape() == shape,
        "packed tensor {name}: {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    let start = t.data().as_ptr() as usize - map.as_ptr() as usize;
    Ok(start..start + t.data().len())
}

/// The tensors of body matrix `prefix` (`layers.{i}.{matrix}`), in the order
/// `write_packed` writes and hashes them: codes, scales, then any exception
/// columns and values.
fn matrix_tensors<'a>(prefix: &str, q: &'a QuantLinear) -> Vec<(String, Dtype, Vec<usize>, &'a [u8])> {
    let (out, input) = q.dimensions();
    let (codes, scales) = q.raw_parts();
    if q.bits() == 4 {
        return vec![
            (format!("{prefix}.__qweight"), Dtype::U8, vec![out, input / 2], codes),
            (format!("{prefix}.__sz"), Dtype::U32, vec![out, input / 32], scales),
        ];
    }
    let dtype = if q.bits() == 8 { Dtype::I8 } else { Dtype::I16 };
    let mut tensors = vec![
        (format!("{prefix}.__codes"), dtype, vec![out, input], codes),
        (format!("{prefix}.__scales"), Dtype::F32, vec![out, input / 64], scales),
    ];
    if let Some((columns, values)) = q.raw_exceptions() {
        let count = q.exception_columns().len();
        tensors.push((
            format!("{prefix}{}", EXCEPTION_SUFFIXES[0]),
            Dtype::I32,
            vec![count],
            columns,
        ));
        tensors.push((
            format!("{prefix}{}", EXCEPTION_SUFFIXES[1]),
            Dtype::F32,
            vec![out, count],
            values,
        ));
    }
    tensors
}

/// Map one body matrix of a mixed-W4 kernel-ready file (`PACKED_FORMAT_W4`):
/// either W4G32 asymmetric (`__qweight` + `__sz`) or W8G64 (`__codes` + `__scales`).
fn map_mixed_w4_matrix(
    tensors: &SafeTensors<'_>,
    map: &Arc<Mmap>,
    prefix: &str,
    (out, input): (usize, usize),
) -> Result<QuantLinear> {
    let qw_name = format!("{prefix}.__qweight");
    if tensors.tensor(&qw_name).is_ok() {
        let packed = tensor_range(tensors, map, &qw_name, Dtype::U8, &[out, input / 2])?;
        let sz = tensor_range(tensors, map, &format!("{prefix}.__sz"), Dtype::U32, &[out, input / 32])?;
        QuantLinear::from_mapped_u4g32(out, input, map, packed, sz)
    } else {
        map_matrix(tensors, map, prefix, (out, input), 8, false)
    }
}

/// Map body matrix `prefix` (`[out, input]`, `bits`-bit codes, G64) of a
/// kernel-ready file in place, with its exception columns when the file has
/// any (`exceptions`: only format v2 may).
fn map_matrix(
    tensors: &SafeTensors<'_>,
    map: &Arc<Mmap>,
    prefix: &str,
    (out, input): (usize, usize),
    bits: u32,
    exceptions: bool,
) -> Result<QuantLinear> {
    let code_dtype = if bits == 8 { Dtype::I8 } else { Dtype::I16 };
    let codes = tensor_range(tensors, map, &format!("{prefix}.__codes"), code_dtype, &[out, input])?;
    let scales = tensor_range(
        tensors,
        map,
        &format!("{prefix}.__scales"),
        Dtype::F32,
        &[out, input / 64],
    )?;
    let q = QuantLinear::from_mapped(out, input, 64, bits, map, codes, scales)?;
    let [columns_name, values_name] = EXCEPTION_SUFFIXES.map(|suffix| format!("{prefix}{suffix}"));
    let Ok(columns) = tensors.tensor(&columns_name) else {
        ensure!(
            tensors.tensor(&values_name).is_err(),
            "packed tensor {values_name} without {columns_name}"
        );
        return Ok(q);
    };
    ensure!(
        exceptions,
        "packed tensor {columns_name} needs the format {PACKED_FORMAT_EXCEPTIONS}"
    );
    let count = columns.shape().first().copied().unwrap_or(0);
    let columns = tensor_range(tensors, map, &columns_name, Dtype::I32, &[count])?;
    let values = tensor_range(tensors, map, &values_name, Dtype::F32, &[out, count])?;
    q.with_mapped_exceptions(map, columns, values, count)
        .with_context(|| format!("packed exception columns of {prefix}"))
}

impl Model {
    /// The tensor payload digest recorded by the loaded packed model.
    pub(crate) fn packed_tensors_sha256(&self) -> Option<String> {
        let (super::WeightsSource::Packed { .. }, Store::Mapped(map)) = (&self.source, &self.map) else {
            return None;
        };
        let (_, header) = SafeTensors::read_metadata(map).ok()?;
        header.metadata().as_ref()?.get("tensors_sha256").cloned()
    }
}

/// Header metadata extracted from a kernel-ready SafeTensors file without
/// mapping or reading its tensor payload.
pub(crate) struct PackedHeaderFacts {
    /// Validated model configuration embedded in the header.
    pub config: ModelConfig,
    /// Optional SHA-256 digest of the source checkpoint.
    pub weights_sha256: Option<String>,
    /// SHA-256 digest recorded for the packed tensor payload.
    pub tensors_sha256: Option<String>,
    /// Optional SHA-256 digest of the source W4 or W8 overlay.
    pub overlay_sha256: Option<String>,
    /// Total byte size of FP32 exception-column tensors, if any.
    pub exception_bytes: usize,
    /// Whether body weight quantization uses 32-element groups (`w4`).
    pub groups_of_32: bool,
    /// Whether `output.weight` is stored as `Dtype::BF16`.
    pub output_bf16: bool,
    /// Mixed W4/W8 body byte totals and per-layer KV precision policy for `w4` files.
    pub qat_overlay: Option<super::QatOverlayFacts>,
}

/// Optional source overlay SHA-256 recorded in a kernel-ready file's metadata.
fn overlay_digest(meta: &HashMap<String, String>, format: Option<PackedFormat>) -> Option<String> {
    match format {
        Some(PackedFormat::MixedW4) => meta.get("w4_artifact_sha256").cloned(),
        _ => meta.get("w8_artifact_sha256").cloned(),
    }
}

/// The model config, overlay digest, exception-column bytes and W4/mixed-QAT
/// header facts a kernel-ready file's header records (the tensors are not read).
pub(crate) fn packed_facts(path: &Path) -> Result<PackedHeaderFacts> {
    let header = safetensors_header(path).with_context(|| format!("read {}", path.display()))?;
    let meta = metadata(&header)?;
    if meta.get("format").map(String::as_str) == Some(super::unified::UNIFIED_PACK_FORMAT) {
        let config: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json"))?;
        config.validate()?;
        let body_bytes = header
            .iter()
            .filter(|(name, _)| {
                name.starts_with("layers.")
                    && [".qweight", ".sz", ".scales"]
                        .iter()
                        .any(|suffix| name.ends_with(suffix))
            })
            .filter_map(|(_, info)| tensor_info_bytes(info))
            .fold(0, usize::saturating_add);
        let embedding_bytes = header
            .iter()
            .filter(|(name, _)| name.starts_with("tok_embeddings."))
            .filter_map(|(_, info)| tensor_info_bytes(info))
            .fold(0, usize::saturating_add);
        let has_w4 = header.keys().any(|k| k.starts_with("layers.") && k.ends_with(".sz"));
        let has_w8 = header
            .keys()
            .any(|k| k.starts_with("layers.") && k.ends_with(".scales"));
        let mut kv_q8_layers = 0u32;
        if let Some(list) = meta.get("kv_q8_layers") {
            for id in list.split(',').filter(|s| !s.trim().is_empty()) {
                if let Ok(i) = id.trim().parse::<usize>()
                    && i < config.n_layers
                    && i < u32::BITS as usize
                {
                    kv_q8_layers |= 1 << i;
                }
            }
        }
        let all_q8_kv = kv_q8_layers == (1u32 << config.n_layers) - 1;
        return Ok(PackedHeaderFacts {
            config,
            weights_sha256: meta.get("teacher_sha256").cloned(),
            tensors_sha256: None,
            overlay_sha256: None,
            exception_bytes: 0,
            groups_of_32: has_w4,
            output_bf16: false,
            qat_overlay: Some(super::QatOverlayFacts {
                kv_q8_layers: if all_q8_kv { 0 } else { kv_q8_layers },
                body_bytes,
                has_w8,
                embedding_bytes: Some(embedding_bytes),
            }),
        });
    }
    let config: ModelConfig = serde_json::from_str(meta.get("config").context("packed metadata config missing")?)?;
    config.validate()?;
    let format = packed_format(&meta);
    let exception_bytes = tensor_bytes_with_suffix(&header, &EXCEPTION_SUFFIXES);
    let groups_of_32 = meta.get("group_size").map(String::as_str) == Some("32");
    let output_bf16 = format == Some(PackedFormat::MixedW4)
        && header
            .get("output.weight")
            .and_then(|info| info.get("dtype"))
            .and_then(serde_json::Value::as_str)
            == Some("BF16");
    let qat_overlay = if format == Some(PackedFormat::MixedW4) {
        let mut kv_q8_layers = 0u32;
        if let Some(list) = meta.get("kv_q8_layers") {
            for id in list.split(',').filter(|s| !s.trim().is_empty()) {
                let i: usize = id.trim().parse().context("invalid packed kv_q8_layers")?;
                ensure!(
                    i < config.n_layers && i < u32::BITS as usize,
                    "invalid packed Q8 KV layer {i}"
                );
                kv_q8_layers |= 1 << i;
            }
        }
        let body_bytes = header
            .iter()
            .filter(|(name, _)| {
                name.starts_with("layers.")
                    && [".__qweight", ".__sz", ".__codes", ".__scales"]
                        .iter()
                        .any(|suffix| name.ends_with(suffix))
            })
            .filter_map(|(_, info)| tensor_info_bytes(info))
            .fold(0, usize::saturating_add);
        let has_w8 = header
            .keys()
            .any(|name| name.starts_with("layers.") && name.ends_with(".__codes"));
        let has_w = header.contains_key("tok_embeddings.weight");
        let has_qw = header.contains_key("tok_embeddings.qweight");
        let has_sc = header.contains_key("tok_embeddings.scales");
        ensure!(
            !(has_w && (has_qw || has_sc)),
            "packed file contains both tok_embeddings.weight and quantized tok_embeddings"
        );
        ensure!(has_qw == has_sc, "packed file has incomplete quantized tok_embeddings");
        let embedding_bytes = if has_qw && has_sc {
            let qw_bytes = header
                .get("tok_embeddings.qweight")
                .and_then(tensor_info_bytes)
                .context("invalid tok_embeddings.qweight offsets")?;
            let sc_bytes = header
                .get("tok_embeddings.scales")
                .and_then(tensor_info_bytes)
                .context("invalid tok_embeddings.scales offsets")?;
            Some(qw_bytes.saturating_add(sc_bytes))
        } else if has_w {
            header.get("tok_embeddings.weight").and_then(tensor_info_bytes)
        } else {
            None
        };
        Some(super::QatOverlayFacts {
            kv_q8_layers,
            body_bytes,
            has_w8,
            embedding_bytes,
        })
    } else {
        None
    };
    Ok(PackedHeaderFacts {
        config,
        weights_sha256: meta.get("source_sha256").cloned(),
        tensors_sha256: meta.get("tensors_sha256").cloned(),
        overlay_sha256: overlay_digest(&meta, format),
        exception_bytes,
        groups_of_32,
        output_bf16,
        qat_overlay,
    })
}

/// The header JSON of a safetensors file (the 8-byte length prefix and the
/// JSON it announces), read without touching the tensors.
pub(super) fn safetensors_header(path: &Path) -> Result<serde_json::Map<String, serde_json::Value>> {
    let mut file = File::open(path)?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let length = usize::try_from(u64::from_le_bytes(prefix))?;
    ensure!(length <= 64 << 20, "safetensors header of {length} bytes");
    let mut bytes = vec![0u8; length];
    file.read_exact(&mut bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// The `__metadata__` map of a safetensors header (empty without one).
fn metadata(header: &serde_json::Map<String, serde_json::Value>) -> Result<HashMap<String, String>> {
    match header.get("__metadata__") {
        Some(meta) => Ok(serde_json::from_value(meta.clone())?),
        None => Ok(HashMap::new()),
    }
}

/// Byte length recorded by a safetensors header tensor entry's `data_offsets`.
fn tensor_info_bytes(info: &serde_json::Value) -> Option<usize> {
    let offsets = info.get("data_offsets")?.as_array()?;
    let (start, end) = (offsets.first()?.as_u64()?, offsets.get(1)?.as_u64()?);
    usize::try_from(end.checked_sub(start)?).ok()
}

/// Total data bytes of the tensors in a safetensors header whose names end
/// in one of `suffixes`.
pub(super) fn tensor_bytes_with_suffix(
    header: &serde_json::Map<String, serde_json::Value>,
    suffixes: &[&str],
) -> usize {
    header
        .iter()
        .filter(|(name, _)| suffixes.iter().any(|suffix| name.ends_with(suffix)))
        .filter_map(|(_, info)| tensor_info_bytes(info))
        .fold(0, usize::saturating_add)
}

/// Tensor names in the order `write_packed` pushes (and hashes) them;
/// `exceptions(prefix)` says whether body matrix `layers.{i}.{matrix}` has
/// exception columns, `is_w4(prefix)` says whether a `MixedW4` matrix
/// uses 4-bit asymmetric storage (`__qweight`/`__sz`) vs W8G64 (`__codes`/`__scales`),
/// `embed_i8g64` selects `tok_embeddings.qweight` + `tok_embeddings.scales`
/// over `tok_embeddings.weight` in `MixedW4`, and `include_screen` appends
/// `output.__screen_codes` + `output.__screen_scales` when present.
fn packed_order(
    c: &ModelConfig,
    format: PackedFormat,
    exceptions: impl Fn(&str) -> bool,
    is_w4: impl Fn(&str) -> bool,
    embed_i8g64: bool,
    include_screen: bool,
) -> Vec<String> {
    let mut names = if format == PackedFormat::MixedW4 && embed_i8g64 {
        vec!["tok_embeddings.qweight".to_owned(), "tok_embeddings.scales".to_owned()]
    } else {
        vec!["tok_embeddings.weight".to_owned()]
    };
    names.extend([
        "img_projector.weight".to_owned(),
        "norm.weight".to_owned(),
        "output.weight".to_owned(),
        "freqs_cis_golden".to_owned(),
    ]);
    for i in 0..c.n_layers {
        names.push(format!("layers.{i}.attention.sinks"));
        for name in BODY {
            let prefix = format!("layers.{i}.{name}");
            match format {
                PackedFormat::Fp32 => names.push(format!("{prefix}.weight")),
                PackedFormat::MixedW4 => {
                    if is_w4(&prefix) {
                        names.push(format!("{prefix}.__qweight"));
                        names.push(format!("{prefix}.__sz"));
                    } else {
                        names.push(format!("{prefix}.__codes"));
                        names.push(format!("{prefix}.__scales"));
                    }
                }
                PackedFormat::Quantized { .. } => {
                    names.push(format!("{prefix}.__codes"));
                    names.push(format!("{prefix}.__scales"));
                    if exceptions(&prefix) {
                        names.extend(EXCEPTION_SUFFIXES.map(|suffix| format!("{prefix}{suffix}")));
                    }
                }
            }
        }
    }
    if include_screen {
        names.push("output.__screen_codes".to_owned());
        names.push("output.__screen_scales".to_owned());
    }
    names
}

/// SHA-256 over every tensor's name and bytes, in the given order.
fn packed_digest<'a>(tensors: impl Iterator<Item = (&'a str, &'a [u8])>) -> String {
    let mut hash = Sha256::new();
    for (name, data) in tensors {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update((data.len() as u64).to_le_bytes());
        hash.update(data);
    }
    format!("{:x}", hash.finalize())
}

#[cfg(test)]
mod tests;
