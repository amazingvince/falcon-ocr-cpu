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
        let fp32 = |w: &Weight| -> &[u8] { &self.map.bytes()[w.range.clone()] };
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
            } => {
                ensure!(
                    format == PackedFormat::MixedW4,
                    "INT8 G=64 tok_embeddings is only supported in MixedW4 packed files"
                );
                let map_bytes = self.map.bytes();
                tensors.push((
                    "tok_embeddings.qweight".into(),
                    Dtype::I8,
                    vec![c.vocab_size, c.dim],
                    &map_bytes[q_range.clone()],
                ));
                tensors.push((
                    "tok_embeddings.scales".into(),
                    if *scale_bf16 { Dtype::BF16 } else { Dtype::F32 },
                    vec![c.vocab_size, c.dim / 64],
                    &map_bytes[scale_range.clone()],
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
        let meta = packed_metadata(path).with_context(|| format!("read {}", path.display()))?;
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
                embedding_bytes: Some(embedding.byte_len()),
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
        })
    }
}

/// Body tensor layout identified by a kernel-ready file's format tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedFormat {
    Fp32,
    Quantized { exceptions: bool },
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
            ensure!(
                f32::from_bits(bits).is_finite(),
                "non-finite BF16 scale in tok_embeddings.scales"
            );
        }
    } else {
        for chunk in scale_bytes.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(val.is_finite(), "non-finite F32 scale in tok_embeddings.scales");
        }
    }
    Ok(super::EmbeddingWeight::Int8G64 {
        q_range,
        scale_range,
        scale_bf16,
    })
}

/// Map an unquantized `Weight` from `tensors`, accepting `Dtype::F32` always and
/// `Dtype::BF16` when `allow_bf16` is true (`MixedW4` embeddings and LM head).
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
        crate::buf::Buf::<u16>::mapped(map, range.clone(), count)?;
        Ok(Weight {
            range,
            quantized: None,
            bf16: true,
        })
    } else {
        let range = tensor_range(tensors, map, name, Dtype::F32, shape)?;
        crate::buf::Buf::<f32>::mapped(map, range.clone(), count)?;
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

/// Header metadata extracted from a kernel-ready SafeTensors file without
/// mapping or reading its tensor payload.
pub(crate) struct PackedHeaderFacts {
    /// Validated model configuration embedded in the header.
    pub config: ModelConfig,
    /// Optional SHA-256 digest of the source checkpoint.
    pub weights_sha256: Option<String>,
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

/// The `__metadata__` map of a safetensors file, read without touching the
/// tensors.
fn packed_metadata(path: &Path) -> Result<HashMap<String, String>> {
    metadata(&safetensors_header(path)?)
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
mod tests {
    use super::*;
    use crate::{kernels::Simd, quant::linear::Scratch};

    /// Body matrices written as `write_packed` writes them and mapped back
    /// as `load_packed` maps them (without a whole model): the same bytes
    /// and bitwise the same products, exception columns included.
    #[test]
    fn body_matrices_round_trip_with_and_without_exception_columns() {
        let (out, input) = (16, 128);
        let w: Vec<f32> = (0..out * input)
            .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
            .collect();
        let plain = QuantLinear::quantize(&w, out, input, 64).unwrap();
        let columns = [5, 64, 127];
        let (mut zeroed, mut values) = (w.clone(), Vec::new());
        for row in 0..out {
            for &column in &columns {
                values.push(100.0 * w[row * input + column as usize]);
                zeroed[row * input + column as usize] = 0.0;
            }
        }
        let exceptions = QuantLinear::quantize(&zeroed, out, input, 64)
            .unwrap()
            .with_exceptions(columns.to_vec(), values)
            .unwrap();
        let (w2, wo) = ("layers.0.feed_forward.w2", "layers.0.attention.wo");
        let mut tensors = matrix_tensors(w2, &exceptions);
        let names: Vec<&str> = tensors.iter().map(|t| t.0.as_str()).collect();
        assert_eq!(
            names,
            [
                "layers.0.feed_forward.w2.__codes",
                "layers.0.feed_forward.w2.__scales",
                "layers.0.feed_forward.w2.__exc_cols",
                "layers.0.feed_forward.w2.__exc_vals"
            ]
        );
        tensors.extend(matrix_tensors(wo, &plain));
        assert_eq!(tensors.len(), 6);
        let config = include_str!("../../tests/fixtures/model-config.json");
        let metadata = HashMap::from([("config".to_owned(), config.to_owned())]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("matrices.safetensors");
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, data)| {
                (
                    name.clone(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        safetensors::serialize_to_file(views, Some(metadata), &path).unwrap();
        let facts = packed_facts(&path).unwrap();
        assert_eq!(
            (facts.overlay_sha256, facts.exception_bytes),
            (None, exceptions.exception_bytes())
        );
        let file = File::open(&path).unwrap();
        // SAFETY: the temporary file is not modified while it is mapped.
        let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let parsed = SafeTensors::deserialize(&map).unwrap();
        let mapped = map_matrix(&parsed, &map, w2, (out, input), 8, true).unwrap();
        let mapped_plain = map_matrix(&parsed, &map, wo, (out, input), 8, false).unwrap();
        // Format v1 refuses exception columns; shapes are checked.
        let error = map_matrix(&parsed, &map, w2, (out, input), 8, false).unwrap_err();
        assert!(error.to_string().contains(PACKED_FORMAT_EXCEPTIONS), "{error}");
        assert!(map_matrix(&parsed, &map, w2, (out, 2 * input), 8, true).is_err());
        for (original, mapped) in [(&exceptions, &mapped), (&plain, &mapped_plain)] {
            assert_eq!(original.raw_parts(), mapped.raw_parts());
            assert_eq!(original.raw_exceptions(), mapped.raw_exceptions());
            assert_eq!(original.payload_bytes(), mapped.payload_bytes());
            for rows in [1, 3, 9] {
                let x: Vec<f32> = (0..rows * input)
                    .map(|i| ((i * 31 % 151) as f32 - 75.0) / 97.0)
                    .collect();
                let (mut a, mut b) = (vec![0.0; rows * out], vec![f32::NAN; rows * out]);
                original
                    .linear(&x, rows, &mut a, &mut Scratch::default(), Simd::Auto)
                    .unwrap();
                mapped
                    .linear(&x, rows, &mut b, &mut Scratch::default(), Simd::Auto)
                    .unwrap();
                assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "rows {rows}");
            }
        }
        assert_eq!(mapped.exception_columns(), &columns);
        assert!(mapped_plain.exception_columns().is_empty());
    }

    /// Malformed exception tensors in a packed file are refused with an
    /// error (never mapped, never a panic), including values without columns.
    #[test]
    fn malformed_exception_columns_in_packed_files_are_refused() {
        let (out, input) = (16, 128);
        let w: Vec<f32> = (0..out * input)
            .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
            .collect();
        let plain = QuantLinear::quantize(&w, out, input, 64).unwrap();
        let prefix = "layers.0.feed_forward.w2";
        let i32s = |v: &[i32]| v.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>();
        let f32s = |n: usize| (0..n).flat_map(|i| (i as f32 * 0.5).to_le_bytes()).collect::<Vec<u8>>();
        let columns = |v: &[i32]| Some((Dtype::I32, vec![v.len()], i32s(v)));
        let values = |rows: usize, k: usize| Some((Dtype::F32, vec![rows, k], f32s(rows * k)));
        let i64s: Vec<u8> = [5i64, 64].iter().flat_map(|c| c.to_le_bytes()).collect();
        let cases = [
            ("valid", columns(&[5, 64]), values(out, 2), true),
            ("unsorted", columns(&[64, 5]), values(out, 2), false),
            ("duplicate", columns(&[5, 5]), values(out, 2), false),
            ("negative", columns(&[-1, 5]), values(out, 2), false),
            ("out of range", columns(&[5, 128]), values(out, 2), false),
            ("i32 max", columns(&[5, i32::MAX]), values(out, 2), false),
            ("empty", columns(&[]), values(out, 0), false),
            (
                "more than the inputs",
                columns(&(0..129).collect::<Vec<_>>()),
                values(out, 129),
                false,
            ),
            ("values k", columns(&[5, 64]), values(out, 3), false),
            ("values rows", columns(&[5, 64]), values(out + 1, 2), false),
            (
                "values 1-d",
                columns(&[5, 64]),
                Some((Dtype::F32, vec![out * 2], f32s(out * 2))),
                false,
            ),
            (
                "values F16",
                columns(&[5, 64]),
                Some((Dtype::F16, vec![out, 2], vec![0; out * 4])),
                false,
            ),
            ("values missing", columns(&[5, 64]), None, false),
            ("columns missing", None, values(out, 2), false),
            ("columns I64", Some((Dtype::I64, vec![2], i64s)), values(out, 2), false),
            (
                "columns 2-d",
                Some((Dtype::I32, vec![1, 2], i32s(&[5, 64]))),
                values(out, 2),
                false,
            ),
            (
                "columns 0-d",
                Some((Dtype::I32, vec![], i32s(&[5]))),
                values(out, 1),
                false,
            ),
        ];
        for (label, columns, values, ok) in cases {
            let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = matrix_tensors(prefix, &plain)
                .into_iter()
                .map(|(name, dtype, shape, data)| (name, dtype, shape, data.to_vec()))
                .collect();
            for (suffix, tensor) in EXCEPTION_SUFFIXES.iter().zip([columns, values]) {
                if let Some((dtype, shape, data)) = tensor {
                    tensors.push((format!("{prefix}{suffix}"), dtype, shape, data));
                }
            }
            let views = tensors.iter().map(|(name, dtype, shape, data)| {
                (
                    name.clone(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
                )
            });
            let bytes = safetensors::serialize(views, None).unwrap();
            let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
            map.copy_from_slice(&bytes);
            let map = Arc::new(map.make_read_only().unwrap());
            let parsed = SafeTensors::deserialize(&map).unwrap();
            let result = map_matrix(&parsed, &map, prefix, (out, input), 8, true);
            assert_eq!(result.is_ok(), ok, "{label}: {:?}", result.err());
        }
    }

    #[test]
    fn formats_and_the_digest_order_follow_the_exception_columns() {
        let format = |value: &str| packed_format(&HashMap::from([("format".to_owned(), value.to_owned())]));
        assert_eq!(
            format(PACKED_FORMAT),
            Some(PackedFormat::Quantized { exceptions: false })
        );
        assert_eq!(
            format(PACKED_FORMAT_EXCEPTIONS),
            Some(PackedFormat::Quantized { exceptions: true })
        );
        assert_eq!(format(PACKED_FORMAT_FP32), Some(PackedFormat::Fp32));
        assert_eq!(format(PACKED_FORMAT_W4), Some(PackedFormat::MixedW4));
        assert_eq!(format("falcon-ocr-kernel-v3"), None);
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        // Without exception columns: the v1 order, unchanged.
        let v1 = packed_order(
            &c,
            PackedFormat::Quantized { exceptions: false },
            |_| false,
            |_| false,
            false,
            true,
        );
        assert_eq!(v1.len(), 5 + 22 * 9 + 2);
        assert_eq!(
            v1[5..8],
            [
                "layers.0.attention.sinks",
                "layers.0.attention.wqkv.__codes",
                "layers.0.attention.wqkv.__scales"
            ]
        );
        let v2 = packed_order(
            &c,
            PackedFormat::Quantized { exceptions: true },
            |matrix| matrix == "layers.3.feed_forward.w2",
            |_| false,
            false,
            true,
        );
        assert_eq!(v2.len(), v1.len() + 2);
        let at = v2
            .iter()
            .position(|n| n == "layers.3.feed_forward.w2.__scales")
            .unwrap();
        assert_eq!(
            v2[at + 1..at + 4],
            [
                "layers.3.feed_forward.w2.__exc_cols",
                "layers.3.feed_forward.w2.__exc_vals",
                "layers.4.attention.sinks"
            ]
        );
        let fp32 = packed_order(
            &c,
            PackedFormat::Fp32,
            |_| panic!("FP32 has no exception columns"),
            |_| false,
            false,
            true,
        );
        assert_eq!(fp32.len(), 5 + 22 * 5 + 2);
        let w4 = packed_order(
            &c,
            PackedFormat::MixedW4,
            |_| false,
            |m| !m.starts_with("layers.5."),
            false,
            true,
        );
        assert_eq!(w4.len(), v1.len());
        let w4_i8 = packed_order(
            &c,
            PackedFormat::MixedW4,
            |_| false,
            |m| !m.starts_with("layers.5."),
            true,
            true,
        );
        assert_eq!(w4_i8.len(), v1.len() + 1);
        let w4_i8_no_screen = packed_order(
            &c,
            PackedFormat::MixedW4,
            |_| false,
            |m| !m.starts_with("layers.5."),
            true,
            false,
        );
        assert_eq!(w4_i8_no_screen.len(), w4_i8.len() - 2);
        assert!(!w4_i8_no_screen.iter().any(|n| n.starts_with("output.__screen_")));
        assert_eq!(
            &w4_i8[..3],
            [
                "tok_embeddings.qweight",
                "tok_embeddings.scales",
                "img_projector.weight"
            ]
        );
        assert_eq!(
            w4[5..8],
            [
                "layers.0.attention.sinks",
                "layers.0.attention.wqkv.__qweight",
                "layers.0.attention.wqkv.__sz"
            ]
        );
        assert_eq!(
            fp32[5..11],
            [
                "layers.0.attention.sinks",
                "layers.0.attention.wqkv.weight",
                "layers.0.attention.wo.weight",
                "layers.0.feed_forward.w13.weight",
                "layers.0.feed_forward.w2.weight",
                "layers.1.attention.sinks"
            ]
        );
        assert_eq!(
            fp32[fp32.len() - 2..],
            ["output.__screen_codes", "output.__screen_scales"]
        );
    }

    /// Header-only inspection accepts FP32 storage with each supported cache
    /// profile; full loading refuses contradictory body metadata.
    #[test]
    fn fp32_header_profiles_require_fp32_body_metadata() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.safetensors");
        let config = include_str!("../../tests/fixtures/model-config.json");
        for profile in Profile::ALL {
            let meta = HashMap::from([
                ("format", PACKED_FORMAT_FP32.to_owned()),
                ("profile", profile.label().to_owned()),
                ("weight_bits", profile.weight_bits().to_string()),
                ("config", config.to_owned()),
            ]);
            let header = serde_json::to_vec(&serde_json::json!({"__metadata__": meta})).unwrap();
            let mut file = File::create(&path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&header).unwrap();
            let parsed = Model::packed_profile(&path);
            assert_eq!(parsed.is_ok(), profile.weights == Weights::F32, "{profile}");
            if let Ok(parsed) = parsed {
                assert_eq!(parsed, profile);
                assert_eq!(packed_facts(&path).unwrap().exception_bytes, 0);
            }
        }
        let meta = HashMap::from([
            ("profile".to_owned(), "reference".to_owned()),
            ("weight_bits".to_owned(), "32".to_owned()),
        ]);
        assert_eq!(packed_profile(&meta, PackedFormat::Fp32).unwrap(), Profile::REFERENCE);
        assert!(
            validate_weight_format(&meta, PackedFormat::Quantized { exceptions: false }, Profile::REFERENCE).is_err()
        );
        let mut wrong_bits = meta.clone();
        wrong_bits.insert("weight_bits".to_owned(), "16".to_owned());
        assert!(validate_weight_format(&wrong_bits, PackedFormat::Fp32, Profile::REFERENCE).is_err());
        let mut grouped = meta;
        grouped.insert("group_size".to_owned(), "64".to_owned());
        assert!(validate_weight_format(&grouped, PackedFormat::Fp32, Profile::REFERENCE).is_err());
        let minimal = HashMap::from([("profile".to_owned(), "w16-body-kv-q16".to_owned())]);
        assert_eq!(
            packed_profile(&minimal, PackedFormat::Quantized { exceptions: false }).unwrap(),
            Profile::W16_BODY_KV_Q16
        );
    }

    /// Raw FP32 body tensors map without changing any bits, and their name,
    /// payload and order all contribute to the packed tensor digest.
    #[test]
    fn fp32_body_tensor_mapping_preserves_bits_and_digest() {
        let name = "layers.0.attention.wo.weight";
        let data: Vec<u8> = [0, 0x8000_0000, 0x7fc0_0123, 0x7f80_0000, 0x3f80_0000, 0xbf80_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 3], &data).unwrap();
        let bytes = safetensors::serialize([(name, view)], None).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        let map = Arc::new(map.make_read_only().unwrap());
        let tensors = SafeTensors::deserialize(&map).unwrap();
        let range = tensor_range(&tensors, &map, name, Dtype::F32, &[2, 3]).unwrap();
        assert_eq!(&map[range.clone()], data);
        crate::buf::Buf::<f32>::mapped(&map, range.clone(), 6).unwrap();
        assert!(tensor_range(&tensors, &map, name, Dtype::I16, &[2, 3]).is_err());
        assert!(tensor_range(&tensors, &map, name, Dtype::F32, &[3, 2]).is_err());
        let digest = packed_digest([(name, data.as_slice())].into_iter());
        assert_eq!(digest, packed_digest([(name, &map[range])].into_iter()));
        assert_ne!(
            digest,
            packed_digest([("layers.0.attention.wo.__codes", data.as_slice())].into_iter())
        );
        let mut changed = data.clone();
        changed[0] ^= 1;
        assert_ne!(digest, packed_digest([(name, changed.as_slice())].into_iter()));
        assert_ne!(
            packed_digest([(name, data.as_slice()), ("norm.weight", changed.as_slice())].into_iter()),
            packed_digest([("norm.weight", changed.as_slice()), (name, data.as_slice())].into_iter())
        );
    }

    #[test]
    fn mixed_w4_body_matrices_round_trip_bitwise() {
        let (out, input) = (32, 128);
        let w: Vec<f32> = (0..out * input)
            .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
            .collect();
        let q4 = QuantLinear::quantize_w4g32_asym(&w, out, input).unwrap();
        let q8 = QuantLinear::quantize(&w, out, input, 64).unwrap();
        let (p4, p8) = ("layers.0.attention.wqkv", "layers.5.attention.wqkv");
        let mut tensors = matrix_tensors(p4, &q4);
        tensors.extend(matrix_tensors(p8, &q8));
        let views: Vec<_> = tensors
            .iter()
            .map(|(n, dt, sh, d)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap(),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, None).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        let map = Arc::new(map.make_read_only().unwrap());
        let parsed = SafeTensors::deserialize(&map).unwrap();
        let m4 = map_mixed_w4_matrix(&parsed, &map, p4, (out, input)).unwrap();
        let m8 = map_mixed_w4_matrix(&parsed, &map, p8, (out, input)).unwrap();
        assert_eq!(q4.raw_parts(), m4.raw_parts());
        assert_eq!(q8.raw_parts(), m8.raw_parts());
        let x: Vec<f32> = (0..2 * input).map(|i| ((i * 31 % 151) as f32 - 75.0) / 97.0).collect();
        for (orig, mapped) in [(&q4, &m4), (&q8, &m8)] {
            let (mut a, mut b) = (vec![0.0; 2 * out], vec![f32::NAN; 2 * out]);
            orig.linear(&x, 2, &mut a, &mut Scratch::default(), Simd::Auto).unwrap();
            mapped
                .linear(&x, 2, &mut b, &mut Scratch::default(), Simd::Auto)
                .unwrap();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn mixed_w4_write_packed_uses_bf16_head_and_embeddings_and_loads_both_bf16_and_f32() {
        let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        c.vocab_size = 128;
        c.n_layers = 1;
        c.n_heads = 2;
        c.n_kv_heads = 1;
        c.ffn_dim = 128;
        let dim = c.dim;
        let qdim = c.query_dim();
        let kdim = c.kv_dim();

        let mut stored = Vec::<u32>::new();
        let mut store_f32 = |data: &[f32]| -> Weight {
            let start = stored.len() * 4;
            stored.extend(data.iter().map(|v| v.to_bits()));
            Weight {
                range: start..stored.len() * 4,
                quantized: None,
                bf16: false,
            }
        };
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
                .collect()
        };
        let emb_data = fill(c.vocab_size * dim, 1);
        let out_data = fill(c.vocab_size * dim, 2);
        let proj_data = fill(dim * c.patch_dim(), 3);
        let norm_data = fill(dim, 4);
        let golden_data = fill(c.n_heads * (c.head_dim / 4) * 2, 5);
        let sinks_data = fill(c.n_heads, 6);

        let emb_w = store_f32(&emb_data);
        let proj_w = store_f32(&proj_data);
        let norm_w = store_f32(&norm_data);
        let out_w = store_f32(&out_data);
        let golden_w = store_f32(&golden_data);
        let sinks_w = store_f32(&sinks_data);

        let q4 = |o: usize, i: usize, seed: usize| Weight {
            range: 0..0,
            quantized: Some(Arc::new(
                QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
            )),
            bf16: false,
        };
        let layer = Layer {
            qkv: q4(qdim + 2 * kdim, dim, 10),
            wo: q4(dim, qdim, 11),
            w13: q4(2 * c.ffn_dim, dim, 12),
            w2: q4(dim, c.ffn_dim, 13),
            sinks: sinks_w,
        };
        let model = Model {
            config: c.clone(),
            map: Store::Owned(stored),
            embedding: crate::model::EmbeddingWeight::Dense(emb_w),
            projector: proj_w,
            norm: norm_w,
            output: out_w,
            golden: golden_w,
            temporal: temporal_factors(&c),
            layers: vec![layer],
            packed: OnceLock::new(),
            screened: OnceLock::new(),
            profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: Some(super::super::QatOverlayFacts {
                kv_q8_layers: 1,
                body_bytes: 0,
                has_w8: false,
                embedding_bytes: None,
            }),
            overlay_sha256: None,
            source: super::super::WeightsSource::Checkpoint {
                dir: "unused".into(),
                overlay: None,
                rtn: false,
            },
            weights_sha256: WEIGHTS_SHA256.to_owned(),
            unverified_weights: false,
        };
        model.prepare_screened_head().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let bf16_path = dir.path().join("packed-w4-bf16.safetensors");
        model.write_packed(&bf16_path).unwrap();

        let bf16_hdr = safetensors_header(&bf16_path).unwrap();
        assert_eq!(bf16_hdr["output.weight"]["dtype"], "BF16");
        assert_eq!(bf16_hdr["tok_embeddings.weight"]["dtype"], "BF16");

        // `packed_facts` validates the pinned v1.5 config and reports `output_bf16`
        // accurately for both BF16 and legacy F32 `PACKED_FORMAT_W4` headers.
        let v15_config = include_str!("../../tests/fixtures/model-config.json");
        let write_hdr_probe = |name: &str, dtype: Dtype, data: &[u8]| {
            let p = dir.path().join(name);
            let meta = HashMap::from([
                ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
                ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
                ("weight_bits".to_owned(), "4".to_owned()),
                ("group_size".to_owned(), "32".to_owned()),
                ("config".to_owned(), v15_config.to_owned()),
            ]);
            safetensors::serialize_to_file(
                [(
                    "output.weight",
                    safetensors::tensor::TensorView::new(dtype, vec![1], data).unwrap(),
                )],
                Some(meta),
                &p,
            )
            .unwrap();
            p
        };
        assert!(
            packed_facts(&write_hdr_probe("hdr-bf16.safetensors", Dtype::BF16, &[0, 0]))
                .unwrap()
                .output_bf16
        );
        assert!(
            !packed_facts(&write_hdr_probe("hdr-f32.safetensors", Dtype::F32, &[0, 0, 0, 0]))
                .unwrap()
                .output_bf16
        );

        let file = File::open(&bf16_path).unwrap();
        // SAFETY: temporary file is read-only for the duration of this test.
        let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let parsed = SafeTensors::deserialize(&map).unwrap();
        let emb_t = parsed.tensor("tok_embeddings.weight").unwrap();
        let out_t = parsed.tensor("output.weight").unwrap();
        assert_eq!(emb_t.dtype(), Dtype::BF16);
        assert_eq!(out_t.dtype(), Dtype::BF16);

        let expected_emb_bf16: Vec<u16> = emb_data
            .iter()
            .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
            .collect();
        let expected_out_bf16: Vec<u16> = out_data
            .iter()
            .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
            .collect();
        assert_eq!(emb_t.data(), bytemuck::cast_slice::<u16, u8>(&expected_emb_bf16));
        assert_eq!(out_t.data(), bytemuck::cast_slice::<u16, u8>(&expected_out_bf16));

        let expected_screen =
            crate::head_screen::ScreenedHead::build_bf16(&expected_out_bf16, c.vocab_size, dim).unwrap();
        let (exp_codes, exp_scales, exp_max, exp_kappa) = expected_screen.raw_parts();
        assert_eq!(parsed.tensor("output.__screen_codes").unwrap().data(), exp_codes);
        assert_eq!(parsed.tensor("output.__screen_scales").unwrap().data(), exp_scales);
        let (_, header) = SafeTensors::read_metadata(&map).unwrap();
        let meta = header.metadata().as_ref().unwrap();
        assert_eq!(meta["screen_weight_abs_max"], format!("{:08x}", exp_max.to_bits()));
        assert_eq!(meta["screen_kappa"], format!("{:08x}", exp_kappa.to_bits()));

        // Mapping helper accepts both BF16 (when MixedW4) and F32 (backward-compat),
        // while non-MixedW4 refuses BF16.
        let mapped_emb = map_packed_weight(&parsed, &map, "tok_embeddings.weight", &[c.vocab_size, dim], true).unwrap();
        let mapped_out = map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], true).unwrap();
        assert!(mapped_emb.bf16 && mapped_out.bf16);
        assert_eq!(mapped_emb.range.len(), c.vocab_size * dim * 2);
        assert_eq!(mapped_out.range.len(), c.vocab_size * dim * 2);
        assert!(map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], false).is_err());

        // Legacy F32 W4 packed files remain 100% compatible.
        let f32_path = dir.path().join("packed-w4-f32.safetensors");
        let f32_meta = HashMap::from([
            ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
            ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
            ("weight_bits".to_owned(), "4".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            ("config".to_owned(), serde_json::to_string(&c).unwrap()),
        ]);
        safetensors::serialize_to_file(
            [
                (
                    "tok_embeddings.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.vocab_size, dim],
                        bytemuck::cast_slice(&emb_data),
                    )
                    .unwrap(),
                ),
                (
                    "output.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.vocab_size, dim],
                        bytemuck::cast_slice(&out_data),
                    )
                    .unwrap(),
                ),
            ],
            Some(f32_meta),
            &f32_path,
        )
        .unwrap();
        let f32_file = File::open(&f32_path).unwrap();
        let f32_map = Arc::new(unsafe { Mmap::map(&f32_file).unwrap() });
        let f32_parsed = SafeTensors::deserialize(&f32_map).unwrap();
        let legacy_emb = map_packed_weight(
            &f32_parsed,
            &f32_map,
            "tok_embeddings.weight",
            &[c.vocab_size, dim],
            true,
        )
        .unwrap();
        let legacy_out = map_packed_weight(&f32_parsed, &f32_map, "output.weight", &[c.vocab_size, dim], true).unwrap();
        assert!(!legacy_emb.bf16 && !legacy_out.bf16);
        assert_eq!(legacy_out.range.len(), c.vocab_size * dim * 4);

        // Exercise BF16 Model methods directly: embed_row, embed, linear,
        // prepare_screened_head, round_weights_to_bf16, memory_report, and
        // Screened vs Full argmax parity.
        let mapped_proj =
            map_packed_weight(&parsed, &map, "img_projector.weight", &[dim, c.patch_dim()], false).unwrap();
        let mapped_norm = map_packed_weight(&parsed, &map, "norm.weight", &[dim], false).unwrap();
        let mapped_golden = map_packed_weight(
            &parsed,
            &map,
            "freqs_cis_golden",
            &[c.n_heads, c.head_dim / 4, 2],
            false,
        )
        .unwrap();
        let mapped_sinks = map_packed_weight(&parsed, &map, "layers.0.attention.sinks", &[c.n_heads], false).unwrap();
        let mut model_bf16 = Model {
            config: c.clone(),
            map: Store::Mapped(map),
            embedding: crate::model::EmbeddingWeight::Dense(mapped_emb),
            projector: mapped_proj,
            norm: mapped_norm,
            output: mapped_out,
            golden: mapped_golden,
            temporal: temporal_factors(&c),
            layers: vec![Layer {
                qkv: q4(qdim + 2 * kdim, dim, 10),
                wo: q4(dim, qdim, 11),
                w13: q4(2 * c.ffn_dim, dim, 12),
                w2: q4(dim, c.ffn_dim, 13),
                sinks: mapped_sinks,
            }],
            packed: OnceLock::new(),
            screened: OnceLock::new(),
            profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: None,
            overlay_sha256: None,
            source: super::super::WeightsSource::Packed {
                path: bf16_path.clone(),
            },
            weights_sha256: WEIGHTS_SHA256.to_owned(),
            unverified_weights: false,
        };
        assert!(model_bf16.output_bf16());
        let report = model_bf16.memory_report();
        let body_bytes = model_bf16.layers[0].qkv.quantized.as_ref().unwrap().payload_bytes()
            + model_bf16.layers[0].wo.quantized.as_ref().unwrap().payload_bytes()
            + model_bf16.layers[0].w13.quantized.as_ref().unwrap().payload_bytes()
            + model_bf16.layers[0].w2.quantized.as_ref().unwrap().payload_bytes();
        assert_eq!(
            report.logical_decode_weight_scan_bytes,
            body_bytes + c.vocab_size * dim * 2
        );

        let mut emb_scratch = [0.0_f32; 768];
        let row7 = model_bf16.embed_row(7, &mut emb_scratch);
        let expected_row7: Vec<f32> = expected_emb_bf16[7 * dim..8 * dim]
            .iter()
            .map(|&u| f32::from_bits((u as u32) << 16))
            .collect();
        assert_eq!(row7, &expected_row7[..]);
        let mut h = Vec::new();
        model_bf16.embed(&[7, 3], None, Simd::Auto, &mut h).unwrap();
        assert_eq!(&h[..dim], &expected_row7[..]);

        model_bf16.prepare_screened_head().unwrap();
        let screened_head = model_bf16.screened.get().unwrap();
        let mut head_scratch = crate::head_screen::HeadScratch::default();
        let mut quant_scratch = Scratch::default();
        let x = fill(2 * dim, 99);
        let mut full_logits = vec![0.0_f32; 2 * c.vocab_size];
        model_bf16
            .linear(
                &x,
                2,
                dim,
                &model_bf16.output,
                None,
                c.vocab_size,
                &mut full_logits,
                &mut quant_scratch,
                Simd::Auto,
            )
            .unwrap();
        let dot = crate::kernels::dot_kernel(Simd::Auto.resolved());
        for r in 0..2 {
            let row_logits = &full_logits[r * c.vocab_size..(r + 1) * c.vocab_size];
            let full_best = row_logits
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .unwrap()
                .0 as u32;
            match screened_head.select(
                &x[r * dim..(r + 1) * dim],
                model_bf16.head_weights(&model_bf16.output),
                Simd::Auto,
                dot,
                &mut head_scratch,
            ) {
                crate::head_screen::Screened::Token { token, .. } => assert_eq!(token, full_best),
                crate::head_screen::Screened::Fallback { .. } => panic!("unexpected fallback"),
            }
        }

        model_bf16.round_weights_to_bf16();
        assert_eq!(model_bf16.embed_row(7, &mut emb_scratch), &expected_row7[..]);
    }

    #[test]
    fn mixed_w4_i8g64_embeddings_round_trip_and_validate() {
        let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        c.vocab_size = 64;
        c.n_layers = 1;
        c.n_heads = 2;
        c.n_kv_heads = 1;
        c.ffn_dim = 128;
        let dim = c.dim;
        let groups = dim / 64;
        let qdim = c.query_dim();
        let kdim = c.kv_dim();
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
                .collect()
        };
        let emb_f32 = fill(c.vocab_size * dim, 11);
        let q_bytes: Vec<i8> = (0..c.vocab_size * dim)
            .map(|i| ((i % 251) as i32 - 125) as i8)
            .collect();
        let q_raw: Vec<u8> = q_bytes.iter().map(|&v| v as u8).collect();
        let scales_f32: Vec<f32> = (0..c.vocab_size * groups)
            .map(|i| 0.0025 * ((i % 17) as f32 + 1.0))
            .collect();
        let scales_bf16_u16: Vec<u16> = scales_f32
            .iter()
            .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
            .collect();

        // Validation rejects neither, both, missing partner, non-MixedW4, and non-finite scales.
        let serialize_map = |entries: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>| {
            let views = entries
                .iter()
                .map(|(n, dt, sh, d)| (*n, safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap()));
            let bytes = safetensors::serialize(views, None).unwrap();
            let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
            map.copy_from_slice(&bytes);
            Arc::new(map.make_read_only().unwrap())
        };
        let w_bytes: Vec<u8> = bytemuck::cast_slice(&emb_f32).to_vec();
        let sf32_bytes: Vec<u8> = bytemuck::cast_slice(&scales_f32).to_vec();
        let sbf16_bytes: Vec<u8> = bytemuck::cast_slice(&scales_bf16_u16).to_vec();
        let mut nan_f32 = scales_f32.clone();
        nan_f32[3] = f32::NAN;
        let mut inf_bf16 = scales_bf16_u16.clone();
        inf_bf16[5] = 0x7F80;

        let bad_cases = [
            ("neither", vec![]),
            (
                "both",
                vec![
                    (
                        "tok_embeddings.weight",
                        Dtype::F32,
                        vec![c.vocab_size, dim],
                        w_bytes.clone(),
                    ),
                    (
                        "tok_embeddings.qweight",
                        Dtype::I8,
                        vec![c.vocab_size, dim],
                        q_raw.clone(),
                    ),
                    (
                        "tok_embeddings.scales",
                        Dtype::F32,
                        vec![c.vocab_size, groups],
                        sf32_bytes.clone(),
                    ),
                ],
            ),
            (
                "only qweight",
                vec![(
                    "tok_embeddings.qweight",
                    Dtype::I8,
                    vec![c.vocab_size, dim],
                    q_raw.clone(),
                )],
            ),
            (
                "only scales",
                vec![(
                    "tok_embeddings.scales",
                    Dtype::BF16,
                    vec![c.vocab_size, groups],
                    sbf16_bytes.clone(),
                )],
            ),
            (
                "non-finite f32 scale",
                vec![
                    (
                        "tok_embeddings.qweight",
                        Dtype::I8,
                        vec![c.vocab_size, dim],
                        q_raw.clone(),
                    ),
                    (
                        "tok_embeddings.scales",
                        Dtype::F32,
                        vec![c.vocab_size, groups],
                        bytemuck::cast_slice(&nan_f32).to_vec(),
                    ),
                ],
            ),
            (
                "non-finite bf16 scale",
                vec![
                    (
                        "tok_embeddings.qweight",
                        Dtype::I8,
                        vec![c.vocab_size, dim],
                        q_raw.clone(),
                    ),
                    (
                        "tok_embeddings.scales",
                        Dtype::BF16,
                        vec![c.vocab_size, groups],
                        bytemuck::cast_slice(&inf_bf16).to_vec(),
                    ),
                ],
            ),
        ];
        for (label, entries) in bad_cases {
            let map = serialize_map(entries);
            let st = SafeTensors::deserialize(&map).unwrap();
            assert!(
                map_packed_embedding(&st, &map, &c, PackedFormat::MixedW4).is_err(),
                "{label} must be rejected"
            );
        }
        // Non-MixedW4 rejects INT8 G=64 embeddings.
        let valid_i8_map = serialize_map(vec![
            (
                "tok_embeddings.qweight",
                Dtype::I8,
                vec![c.vocab_size, dim],
                q_raw.clone(),
            ),
            (
                "tok_embeddings.scales",
                Dtype::BF16,
                vec![c.vocab_size, groups],
                sbf16_bytes.clone(),
            ),
        ]);
        let valid_i8_st = SafeTensors::deserialize(&valid_i8_map).unwrap();
        assert!(
            map_packed_embedding(
                &valid_i8_st,
                &valid_i8_map,
                &c,
                PackedFormat::Quantized { exceptions: false }
            )
            .is_err()
        );

        // Full write_packed + load_packed(..., verify=true) round-trip for both BF16 and F32 scales.
        for scale_bf16 in [true, false] {
            let mut stored = Vec::<u8>::new();
            let push_bytes = |buf: &mut Vec<u8>, data: &[u8]| -> Range<usize> {
                while !buf.len().is_multiple_of(4) {
                    buf.push(0);
                }
                let start = buf.len();
                buf.extend_from_slice(data);
                start..buf.len()
            };
            let q_range = push_bytes(&mut stored, &q_raw);
            let scale_range = push_bytes(&mut stored, if scale_bf16 { &sbf16_bytes } else { &sf32_bytes });
            let store_f32 = |buf: &mut Vec<u8>, data: &[f32]| -> Weight {
                Weight {
                    range: push_bytes(buf, bytemuck::cast_slice(data)),
                    quantized: None,
                    bf16: false,
                }
            };
            let proj_w = store_f32(&mut stored, &fill(dim * c.patch_dim(), 3));
            let norm_w = store_f32(&mut stored, &fill(dim, 4));
            let out_w = store_f32(&mut stored, &fill(c.vocab_size * dim, 2));
            let golden_w = store_f32(&mut stored, &fill(c.n_heads * (c.head_dim / 4) * 2, 5));
            let sinks_w = store_f32(&mut stored, &fill(c.n_heads, 6));
            while !stored.len().is_multiple_of(4) {
                stored.push(0);
            }
            let words: Vec<u32> = bytemuck::cast_slice(&stored).to_vec();
            let q4 = |o: usize, i: usize, seed: usize| Weight {
                range: 0..0,
                quantized: Some(Arc::new(
                    QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
                )),
                bf16: false,
            };
            let model = Model {
                config: c.clone(),
                map: Store::Owned(words),
                embedding: crate::model::EmbeddingWeight::Int8G64 {
                    q_range,
                    scale_range,
                    scale_bf16,
                },
                projector: proj_w,
                norm: norm_w,
                output: out_w,
                golden: golden_w,
                temporal: temporal_factors(&c),
                layers: vec![Layer {
                    qkv: q4(qdim + 2 * kdim, dim, 10),
                    wo: q4(dim, qdim, 11),
                    w13: q4(2 * c.ffn_dim, dim, 12),
                    w2: q4(dim, c.ffn_dim, 13),
                    sinks: sinks_w,
                }],
                packed: OnceLock::new(),
                screened: OnceLock::new(),
                profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
                quantize_ms: 0.0,
                qat_overlay: Some(super::super::QatOverlayFacts {
                    kv_q8_layers: 1,
                    body_bytes: 0,
                    has_w8: false,
                    embedding_bytes: None,
                }),
                overlay_sha256: None,
                source: super::super::WeightsSource::Checkpoint {
                    dir: "unused".into(),
                    overlay: None,
                    rtn: false,
                },
                weights_sha256: WEIGHTS_SHA256.to_owned(),
                unverified_weights: false,
            };
            model.prepare_screened_head().unwrap();
            let dir = tempfile::tempdir().unwrap();
            let out_path = dir.path().join(format!("packed-i8-{scale_bf16}.safetensors"));
            model.write_packed(&out_path).unwrap();

            // Verify header-only `packed_facts` on pinned v1.5 config.
            let v15_config = include_str!("../../tests/fixtures/model-config.json");
            let probe_path = dir.path().join(format!("probe-i8-{scale_bf16}.safetensors"));
            let meta = HashMap::from([
                ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
                ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
                ("weight_bits".to_owned(), "4".to_owned()),
                ("group_size".to_owned(), "32".to_owned()),
                ("config".to_owned(), v15_config.to_owned()),
            ]);
            safetensors::serialize_to_file(
                [
                    (
                        "tok_embeddings.qweight",
                        safetensors::tensor::TensorView::new(Dtype::I8, vec![c.vocab_size, dim], &q_raw).unwrap(),
                    ),
                    (
                        "tok_embeddings.scales",
                        safetensors::tensor::TensorView::new(
                            if scale_bf16 { Dtype::BF16 } else { Dtype::F32 },
                            vec![c.vocab_size, groups],
                            if scale_bf16 { &sbf16_bytes } else { &sf32_bytes },
                        )
                        .unwrap(),
                    ),
                ],
                Some(meta),
                &probe_path,
            )
            .unwrap();
            let facts = packed_facts(&probe_path).unwrap();
            let expected_emb_bytes = c.vocab_size * dim + c.vocab_size * groups * if scale_bf16 { 2 } else { 4 };
            assert_eq!(facts.qat_overlay.unwrap().embedding_bytes, Some(expected_emb_bytes));

            let file = File::open(&out_path).unwrap();
            // SAFETY: temporary file is read-only for the duration of this test.
            let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
            let parsed = SafeTensors::deserialize(&map).unwrap();
            let (_, header) = SafeTensors::read_metadata(&map).unwrap();
            let out_meta = header.metadata().as_ref().unwrap();
            let names = parsed.names();
            let order = packed_order(
                &c,
                PackedFormat::MixedW4,
                |_| false,
                |m| names.iter().any(|n| n.strip_suffix(".__qweight") == Some(m)),
                true,
                true,
            );
            assert_eq!(names.len(), order.len());
            let digest = packed_digest(order.iter().map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())));
            assert_eq!(digest, out_meta["tensors_sha256"]);

            let mapped_emb = map_packed_embedding(&parsed, &map, &c, PackedFormat::MixedW4).unwrap();
            assert_eq!(mapped_emb.byte_len(), expected_emb_bytes);
            let mapped_proj =
                map_packed_weight(&parsed, &map, "img_projector.weight", &[dim, c.patch_dim()], false).unwrap();
            let mapped_norm = map_packed_weight(&parsed, &map, "norm.weight", &[dim], false).unwrap();
            let mapped_out = map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], true).unwrap();
            let mapped_golden = map_packed_weight(
                &parsed,
                &map,
                "freqs_cis_golden",
                &[c.n_heads, c.head_dim / 4, 2],
                false,
            )
            .unwrap();
            let mapped_sinks =
                map_packed_weight(&parsed, &map, "layers.0.attention.sinks", &[c.n_heads], false).unwrap();
            let mut reloaded = Model {
                config: c.clone(),
                map: Store::Mapped(map.clone()),
                embedding: mapped_emb,
                projector: mapped_proj,
                norm: mapped_norm,
                output: mapped_out,
                golden: mapped_golden,
                temporal: temporal_factors(&c),
                layers: vec![Layer {
                    qkv: Weight {
                        range: 0..0,
                        quantized: Some(Arc::new(
                            map_mixed_w4_matrix(&parsed, &map, "layers.0.attention.wqkv", (qdim + 2 * kdim, dim))
                                .unwrap(),
                        )),
                        bf16: false,
                    },
                    wo: Weight {
                        range: 0..0,
                        quantized: Some(Arc::new(
                            map_mixed_w4_matrix(&parsed, &map, "layers.0.attention.wo", (dim, qdim)).unwrap(),
                        )),
                        bf16: false,
                    },
                    w13: Weight {
                        range: 0..0,
                        quantized: Some(Arc::new(
                            map_mixed_w4_matrix(&parsed, &map, "layers.0.feed_forward.w13", (2 * c.ffn_dim, dim))
                                .unwrap(),
                        )),
                        bf16: false,
                    },
                    w2: Weight {
                        range: 0..0,
                        quantized: Some(Arc::new(
                            map_mixed_w4_matrix(&parsed, &map, "layers.0.feed_forward.w2", (dim, c.ffn_dim)).unwrap(),
                        )),
                        bf16: false,
                    },
                    sinks: mapped_sinks,
                }],
                packed: OnceLock::new(),
                screened: OnceLock::new(),
                profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
                quantize_ms: 0.0,
                qat_overlay: Some(super::super::QatOverlayFacts {
                    kv_q8_layers: 1,
                    body_bytes: 0,
                    has_w8: false,
                    embedding_bytes: Some(expected_emb_bytes),
                }),
                overlay_sha256: None,
                source: super::super::WeightsSource::Packed { path: out_path },
                weights_sha256: WEIGHTS_SHA256.to_owned(),
                unverified_weights: false,
            };

            let mut scratch = [0.0_f32; 768];
            let mut h = Vec::new();
            reloaded.embed(&[5, 19], None, Simd::Auto, &mut h).unwrap();
            for (row_idx, &tok) in [5_u32, 19].iter().enumerate() {
                let row = reloaded.embed_row(tok, &mut scratch);
                let mut expected = vec![0.0_f32; dim];
                for g in 0..groups {
                    let s = if scale_bf16 {
                        f32::from_bits((scales_bf16_u16[tok as usize * groups + g] as u32) << 16)
                    } else {
                        scales_f32[tok as usize * groups + g]
                    };
                    for j in 0..64 {
                        expected[g * 64 + j] = q_bytes[tok as usize * dim + g * 64 + j] as f32 * s;
                    }
                }
                assert_eq!(row, &expected[..]);
                assert_eq!(&h[row_idx * dim..(row_idx + 1) * dim], &expected[..]);
            }
            // round_weights_to_bf16 preserves Int8G64 embedding bytes untouched.
            reloaded.round_weights_to_bf16();
            let row5 = reloaded.embed_row(5, &mut scratch);
            assert_eq!(row5, &h[..dim]);
        }
    }

    /// `MixedW4` (`BF16` `output.weight` + `I8 G=64` `tok_embeddings`) loads
    /// both with and without `output.__screen_codes` / `output.__screen_scales`,
    /// passes `verify = true` (`tensors_sha256`), rejects partial screen pairs
    /// and non-`MixedW4` omissions, and lazily rebuilds a bit-for-bit identical
    /// `ScreenedHead`.
    #[test]
    fn mixed_w4_optional_screen_cache_loads_verifies_and_rebuilds_bitwise_identical() {
        let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        c.vocab_size = 64;
        c.n_layers = 1;
        c.n_heads = 2;
        c.n_kv_heads = 1;
        c.ffn_dim = 128;
        let dim = c.dim;
        let groups = dim / 64;
        let qdim = c.query_dim();
        let kdim = c.kv_dim();
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
                .collect()
        };
        let q_raw: Vec<u8> = (0..c.vocab_size * dim)
            .map(|i| (((i % 251) as i32 - 125) as i8) as u8)
            .collect();
        let scales_bf16_u16: Vec<u16> = (0..c.vocab_size * groups)
            .map(|i| 0.0025 * ((i % 17) as f32 + 1.0))
            .map(|v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
            .collect();
        let sbf16_bytes: Vec<u8> = bytemuck::cast_slice(&scales_bf16_u16).to_vec();

        let mut stored = Vec::<u8>::new();
        let push_bytes = |buf: &mut Vec<u8>, data: &[u8]| -> Range<usize> {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let start = buf.len();
            buf.extend_from_slice(data);
            start..buf.len()
        };
        let q_range = push_bytes(&mut stored, &q_raw);
        let scale_range = push_bytes(&mut stored, &sbf16_bytes);
        let store_f32 = |buf: &mut Vec<u8>, data: &[f32]| -> Weight {
            Weight {
                range: push_bytes(buf, bytemuck::cast_slice(data)),
                quantized: None,
                bf16: false,
            }
        };
        let proj_w = store_f32(&mut stored, &fill(dim * c.patch_dim(), 3));
        let norm_w = store_f32(&mut stored, &fill(dim, 4));
        let out_w = store_f32(&mut stored, &fill(c.vocab_size * dim, 2));
        let golden_w = store_f32(&mut stored, &fill(c.n_heads * (c.head_dim / 4) * 2, 5));
        let sinks_w = store_f32(&mut stored, &fill(c.n_heads, 6));
        while !stored.len().is_multiple_of(4) {
            stored.push(0);
        }
        let words: Vec<u32> = bytemuck::cast_slice(&stored).to_vec();
        let q4 = |o: usize, i: usize, seed: usize| Weight {
            range: 0..0,
            quantized: Some(Arc::new(
                QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
            )),
            bf16: false,
        };
        let model = Model {
            config: c.clone(),
            map: Store::Owned(words),
            embedding: crate::model::EmbeddingWeight::Int8G64 {
                q_range,
                scale_range,
                scale_bf16: true,
            },
            projector: proj_w,
            norm: norm_w,
            output: out_w,
            golden: golden_w,
            temporal: temporal_factors(&c),
            layers: vec![Layer {
                qkv: q4(qdim + 2 * kdim, dim, 10),
                wo: q4(dim, qdim, 11),
                w13: q4(2 * c.ffn_dim, dim, 12),
                w2: q4(dim, c.ffn_dim, 13),
                sinks: sinks_w,
            }],
            packed: OnceLock::new(),
            screened: OnceLock::new(),
            profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: Some(super::super::QatOverlayFacts {
                kv_q8_layers: 1,
                body_bytes: 0,
                has_w8: false,
                embedding_bytes: None,
            }),
            overlay_sha256: None,
            source: super::super::WeightsSource::Checkpoint {
                dir: "unused".into(),
                overlay: None,
                rtn: false,
            },
            weights_sha256: WEIGHTS_SHA256.to_owned(),
            unverified_weights: false,
        };
        model.prepare_screened_head().unwrap();

        let dir = tempfile::tempdir().unwrap();
        let cached_path = dir.path().join("cached-w4.safetensors");
        model.write_packed(&cached_path).unwrap();

        let cached_file = File::open(&cached_path).unwrap();
        // SAFETY: temporary file is read-only for the duration of this test.
        let cached_map = Arc::new(unsafe { Mmap::map(&cached_file).unwrap() });
        let cached_model = Model::load_packed_from_map(cached_map.clone(), &cached_path, true, true, false).unwrap();
        assert!(cached_model.output_bf16());
        let cached_screen = cached_model.screened.get().expect("pre-cached screen must be loaded");

        // Strip `output.__screen_codes`, `output.__screen_scales`,
        // `screen_weight_abs_max`, and `screen_kappa`, and recompute `tensors_sha256`.
        let parsed = SafeTensors::deserialize(&cached_map).unwrap();
        let (_, header) = SafeTensors::read_metadata(&cached_map).unwrap();
        let cached_meta = header.metadata().as_ref().unwrap();
        let names = parsed.names();
        let slim_order = packed_order(
            &c,
            PackedFormat::MixedW4,
            |_| false,
            |m| names.iter().any(|n| n.strip_suffix(".__qweight") == Some(m)),
            true,
            false,
        );
        let mut slim_meta = cached_meta.clone();
        slim_meta.remove("screen_weight_abs_max");
        slim_meta.remove("screen_kappa");
        slim_meta.insert(
            "tensors_sha256".to_owned(),
            packed_digest(
                slim_order
                    .iter()
                    .map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())),
            ),
        );
        let slim_views: Vec<_> = slim_order
            .iter()
            .map(|n| {
                let t = parsed.tensor(n).unwrap();
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(t.dtype(), t.shape().to_vec(), t.data()).unwrap(),
                )
            })
            .collect();
        let slim_path = dir.path().join("slim-w4.safetensors");
        safetensors::serialize_to_file(slim_views, Some(slim_meta), &slim_path).unwrap();

        let slim_file = File::open(&slim_path).unwrap();
        // SAFETY: temporary file is read-only for the duration of this test.
        let slim_map = Arc::new(unsafe { Mmap::map(&slim_file).unwrap() });
        let slim_model = Model::load_packed_from_map(slim_map, &slim_path, true, true, false).unwrap();
        assert!(slim_model.output_bf16());
        assert!(slim_model.screened.get().is_none());
        assert_eq!(slim_model.screened_head_bytes(), 0);
        slim_model.prepare_screened_head().unwrap();
        let rebuilt_screen = slim_model.screened.get().expect("lazy screened head must be built");
        let (cached_codes, cached_scales, cached_max, cached_kappa) = cached_screen.raw_parts();
        let (rebuilt_codes, rebuilt_scales, rebuilt_max, rebuilt_kappa) = rebuilt_screen.raw_parts();
        assert_eq!(rebuilt_codes, cached_codes);
        assert_eq!(rebuilt_scales, cached_scales);
        assert_eq!(rebuilt_max.to_bits(), cached_max.to_bits());
        assert_eq!(rebuilt_kappa.to_bits(), cached_kappa.to_bits());

        // Partial screen tensor pairs (only codes or only scales) must be rejected.
        for only_tensor in ["output.__screen_codes", "output.__screen_scales"] {
            let mut partial_order = slim_order.clone();
            partial_order.push(only_tensor.to_owned());
            let mut partial_meta = cached_meta.clone();
            partial_meta.insert(
                "tensors_sha256".to_owned(),
                packed_digest(
                    partial_order
                        .iter()
                        .map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())),
                ),
            );
            let partial_views: Vec<_> = partial_order
                .iter()
                .map(|n| {
                    let t = parsed.tensor(n).unwrap();
                    (
                        n.clone(),
                        safetensors::tensor::TensorView::new(t.dtype(), t.shape().to_vec(), t.data()).unwrap(),
                    )
                })
                .collect();
            let bytes = safetensors::serialize(partial_views, Some(partial_meta)).unwrap();
            let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
            map.copy_from_slice(&bytes);
            let map = Arc::new(map.make_read_only().unwrap());
            let err = Model::load_packed_from_map(map, &slim_path, true, true, false)
                .err()
                .expect("partial screen pair must be rejected");
            assert!(
                err.to_string().contains("incomplete output screen"),
                "unexpected error for {only_tensor}: {err}"
            );
        }

        // Non-MixedW4 formats must still reject omitted screen tensors.
        let non_w4_bytes = safetensors::serialize(
            [
                (
                    "tok_embeddings.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.vocab_size, dim],
                        bytemuck::cast_slice(&fill(c.vocab_size * dim, 7)),
                    )
                    .unwrap(),
                ),
                (
                    "img_projector.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![dim, c.patch_dim()],
                        bytemuck::cast_slice(&fill(dim * c.patch_dim(), 8)),
                    )
                    .unwrap(),
                ),
                (
                    "norm.weight",
                    safetensors::tensor::TensorView::new(Dtype::F32, vec![dim], bytemuck::cast_slice(&fill(dim, 9)))
                        .unwrap(),
                ),
                (
                    "output.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.vocab_size, dim],
                        bytemuck::cast_slice(&fill(c.vocab_size * dim, 10)),
                    )
                    .unwrap(),
                ),
                (
                    "freqs_cis_golden",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.n_heads, c.head_dim / 4, 2],
                        bytemuck::cast_slice(&fill(c.n_heads * (c.head_dim / 4) * 2, 11)),
                    )
                    .unwrap(),
                ),
                (
                    "layers.0.attention.sinks",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![c.n_heads],
                        bytemuck::cast_slice(&fill(c.n_heads, 12)),
                    )
                    .unwrap(),
                ),
                (
                    "layers.0.attention.wqkv.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![qdim + 2 * kdim, dim],
                        bytemuck::cast_slice(&fill((qdim + 2 * kdim) * dim, 13)),
                    )
                    .unwrap(),
                ),
                (
                    "layers.0.attention.wo.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![dim, qdim],
                        bytemuck::cast_slice(&fill(dim * qdim, 14)),
                    )
                    .unwrap(),
                ),
                (
                    "layers.0.feed_forward.w13.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![2 * c.ffn_dim, dim],
                        bytemuck::cast_slice(&fill(2 * c.ffn_dim * dim, 15)),
                    )
                    .unwrap(),
                ),
                (
                    "layers.0.feed_forward.w2.weight",
                    safetensors::tensor::TensorView::new(
                        Dtype::F32,
                        vec![dim, c.ffn_dim],
                        bytemuck::cast_slice(&fill(dim * c.ffn_dim, 16)),
                    )
                    .unwrap(),
                ),
            ],
            Some(HashMap::from([
                ("format".to_owned(), PACKED_FORMAT_FP32.to_owned()),
                ("profile".to_owned(), "reference".to_owned()),
                ("weight_bits".to_owned(), "32".to_owned()),
                ("source_sha256".to_owned(), WEIGHTS_SHA256.to_owned()),
                ("model_revision".to_owned(), crate::config::MODEL_REVISION.to_owned()),
                ("config".to_owned(), serde_json::to_string(&c).unwrap()),
            ])),
        )
        .unwrap();
        let mut non_w4_map = memmap2::MmapMut::map_anon(non_w4_bytes.len()).unwrap();
        non_w4_map.copy_from_slice(&non_w4_bytes);
        let non_w4_map = Arc::new(non_w4_map.make_read_only().unwrap());
        let non_w4_err = Model::load_packed_from_map(non_w4_map, &slim_path, false, true, false)
            .err()
            .expect("Fp32 without screen tensors must be rejected");
        assert!(
            non_w4_err.to_string().contains("output.__screen_codes"),
            "unexpected non-MixedW4 error: {non_w4_err}"
        );
    }
}
