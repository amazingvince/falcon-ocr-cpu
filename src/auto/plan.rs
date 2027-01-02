//! Header-only [`ModelFacts`], byte budgets, and resolved execution plans ([`Resolved`]).
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::{HostInfo, Mode, WeightsPlan};
use crate::{
    config::{DecodeThreads, Drafter, ExpMode, HeadMode, ModelConfig, RunnerConfig, Speculation, Tuning},
    kernels::PrefillPlan,
    model::{Model, WeightsSource},
    quant::{Kv, Profile, Weights},
};

/// What [`Resolved`] needs to know about a model, from the loaded model or
/// from a plan alone (headers only).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelFacts {
    /// Underlying weight source (packed file or checkpoint + overlay).
    pub source: WeightsSource,
    /// Weight and KV quantization profile.
    pub profile: Profile,
    /// Validated architecture configuration.
    pub config: ModelConfig,
    /// `Model::body_bits`: the profile's width for a plan with a uniform body.
    pub body_bits: Option<u32>,
    /// QAT overlay header summary when reading 4-bit or mixed 4/8-bit weights.
    #[serde(default)]
    pub qat_overlay: Option<crate::model::QatOverlayFacts>,
    /// SHA-256 of the source FP32 checkpoint when verified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    /// Digest recorded for the packed tensor payload, if packed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed_tensors_sha256: Option<String>,
    /// Whether checkpoint SHA-256 verification was skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unverified_weights: bool,
    /// SHA-256 of the quantization overlay when recorded in packed metadata.
    pub overlay_sha256: Option<String>,
    /// `Model::exception_bytes`: the body's exception columns, read per
    /// token on top of the codes (zero without any).
    #[serde(default)]
    pub exception_bytes: usize,
    /// `Model::i16_misfit`: a body matrix the INT16 prefill panels cannot
    /// hold: its code width, group size or dimensions do not fill panels.
    #[serde(default)]
    pub i16_misfit: bool,
    /// Whether `output.weight` is stored as BF16 (`2` bytes per weight).
    #[serde(default)]
    pub output_bf16: bool,
}

impl ModelFacts {
    /// From a plan without reading tensors: the checkpoint's `config.json`
    /// or the packed file's header (which also names its overlay digest),
    /// and the exception columns the packed file or overlay header lists
    /// and the overlay's group size and body coverage. An overlay whose
    /// header cannot be read counts no exception columns and groups of 64:
    /// loading it fails, and `doctor` reports why.
    pub fn from_plan(plan: &WeightsPlan) -> Result<Self> {
        Self::from_plan_with_overlay_error(plan).map(|(facts, _)| facts)
    }

    /// Inspect `plan` headers, returning both [`ModelFacts`] and any deferred
    /// W8/W4 overlay-header read error for `doctor`.
    pub(super) fn from_plan_with_overlay_error(plan: &WeightsPlan) -> Result<(Self, Option<anyhow::Error>)> {
        let mut qat_overlay = None;
        let mut output_bf16 = false;
        let mut packed_tensors_sha256 = None;
        let (config, weights_sha256, overlay_sha256, overlay_facts) = match &plan.source {
            WeightsSource::Packed { path } => {
                let packed = crate::model::packed_facts(path)?;
                qat_overlay = packed.qat_overlay;
                output_bf16 = packed.output_bf16;
                packed_tensors_sha256 = packed.tensors_sha256;
                (
                    packed.config,
                    packed.weights_sha256,
                    packed.overlay_sha256,
                    Ok(Some((packed.exception_bytes, packed.groups_of_32, false))),
                )
            }
            WeightsSource::Checkpoint { dir, overlay, .. } => {
                let path = dir.join(Model::CHECKPOINT_CONFIG);
                let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                let config: ModelConfig =
                    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
                config.validate()?;
                let facts = overlay
                    .as_deref()
                    .map(|path| {
                        if plan.profile.weights == Weights::Int4 {
                            qat_overlay = Some(crate::model::QatOverlayFacts::read(path, config.n_layers)?);
                            Ok((0, true, false))
                        } else {
                            crate::model::overlay_facts(path, config.n_layers)
                        }
                    })
                    .transpose();
                let weights_sha256 = (!plan.allow_unverified_weights).then(|| crate::config::WEIGHTS_SHA256.to_owned());
                (config, weights_sha256, None, facts)
            }
        };
        let ((exception_bytes, groups_of_32, mixed_body), overlay_error) = match overlay_facts {
            Ok(facts) => (facts.unwrap_or_default(), None),
            Err(error) => ((0, false, false), Some(error)),
        };
        let body_bits = (plan.profile.quantizes_body() && !mixed_body).then(|| {
            if qat_overlay.is_some_and(|facts| facts.has_w8) {
                8
            } else {
                plan.profile.weight_bits()
            }
        });
        let group_size = if groups_of_32 { 32 } else { 64 };
        let dimensions = [
            (config.query_dim() + 2 * config.kv_dim(), config.dim),
            (config.dim, config.query_dim()),
            (2 * config.ffn_dim, config.dim),
            (config.dim, config.ffn_dim),
        ];
        let i16_misfit = plan.profile.quantizes_body()
            && dimensions.iter().any(|&(out, inputs)| {
                !crate::quant::linear::fits_i16_panels(plan.profile.weight_bits(), group_size, out, inputs)
            });
        let facts = Self {
            source: plan.source.clone(),
            profile: plan.profile,
            config,
            body_bits,
            qat_overlay,
            weights_sha256,
            packed_tensors_sha256,
            unverified_weights: plan.allow_unverified_weights,
            overlay_sha256,
            exception_bytes,
            i16_misfit,
            output_bf16,
        };
        Ok((facts, overlay_error))
    }

    /// These facts for a load that keeps the body matrices `keep_fp32`
    /// names in FP32 (`--keep-fp32`): the body is then not uniformly
    /// quantized, so the prefill takes the FP32 panels, as it does on the
    /// loaded model ([`Model::facts`]), and a checkpoint that keeps every
    /// body matrix rounds none to nearest (`rtn`). Names and patterns alone
    /// decide both ([`crate::model::keeps_body_fp32`],
    /// [`crate::model::rounds_body_to_nearest`]), the rules the loader
    /// applies.
    pub(super) fn keeping_fp32(mut self, keep_fp32: &[String]) -> Self {
        let layers = self.config.n_layers;
        if self.body_bits.is_some() && crate::model::keeps_body_fp32(keep_fp32, layers) {
            self.body_bits = None;
        }
        if let WeightsSource::Checkpoint { overlay, rtn, .. } = &mut self.source {
            *rtn = crate::model::rounds_body_to_nearest(self.profile, overlay.is_some(), keep_fp32, layers);
        }
        self
    }
}

impl Model {
    /// The facts `Resolved` reports about this model.
    pub fn facts(&self) -> ModelFacts {
        ModelFacts {
            source: self.source().clone(),
            profile: self.profile(),
            config: self.config().clone(),
            body_bits: self.body_bits(),
            qat_overlay: self.qat_overlay,
            weights_sha256: Some(self.weights_sha256.clone()),
            packed_tensors_sha256: self.packed_tensors_sha256(),
            unverified_weights: self.unverified_weights,
            overlay_sha256: self.overlay_sha256().map(str::to_owned),
            exception_bytes: self.exception_bytes(),
            i16_misfit: self.i16_misfit(),
            output_bf16: self.output_bf16(),
        }
    }
}

/// Thread plan: the prefill pool and the decode team.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadPlan {
    /// Prefill Rayon thread-pool size.
    pub prefill: usize,
    /// Decode spin-team sizing policy.
    pub decode: DecodePlan,
}

/// A fixed decode team or the candidates measured before selecting one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodePlan {
    /// Fixed decode spin-team thread count.
    Fixed(usize),
    /// Candidate team sizes the tuner times, and the one it starts on; and
    /// the size held in reserve for `--pipeline`, which becomes a candidate
    /// when the pipeline's limit to half of the threads excludes every one.
    Auto {
        /// Candidate team sizes in ascending order.
        candidates: Vec<usize>,
        /// Index into `candidates` used during initial warm-up steps.
        start: usize,
        /// Optional smaller team size held in reserve for `--pipeline`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reserve: Option<usize>,
    },
}

/// Bytes one decode step streams (what memory bandwidth must deliver).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteBudget {
    /// Body weights (codes, scales and any exception columns) read per token.
    pub weights_per_token: usize,
    /// Vocabulary head read per token (the INT8 screen, or the FP32 head).
    pub head_per_token: usize,
    /// KV cache bytes per cached position, summed over layers.
    pub kv_per_position: usize,
    /// Total `tok_embeddings` payload bytes (`qweight` + `scales`, BF16, or FP32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_bytes: Option<usize>,
}

/// The plan a runner executes for a host, config and model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resolved {
    /// `None` for a research profile (one `focr eval --profile` names, or
    /// one `focr --kv-cache` makes).
    pub mode: Option<Mode>,
    /// True when executing an experimental mode without a qualified held-out gate (`Mode::W4`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub experimental: bool,
    /// Weight and KV quantization profile.
    pub profile: Profile,
    /// Underlying weight source.
    pub weights: WeightsSource,
    /// SHA-256 of the source FP32 checkpoint when verified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    /// Digest recorded for the packed tensor payload, if packed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed_tensors_sha256: Option<String>,
    /// True when checkpoint SHA-256 verification was skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unverified_weights: bool,
    /// SHA-256 of the quantization overlay when present.
    pub overlay_sha256: Option<String>,
    /// Directory containing `tokenizer.json`.
    #[serde(serialize_with = "crate::lossy::path")]
    pub tokenizer_dir: PathBuf,
    /// Instruction set of the decode GEMV and attention kernels.
    pub decode_isa: String,
    /// Whether speculation's verification rows over a split cache run the
    /// AVX-512 kernels (`kernels::wide_rows`), bitwise those of
    /// `decode_isa`'s.
    #[serde(default)]
    pub wide_rows: bool,
    /// Prefill projection and attention kernel dispatch plan.
    pub prefill: PrefillPlan,
    /// Prefill of a fast run's near-exact escalation, resolved with a
    /// uniform 16-bit body and this run's configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_prefill: Option<PrefillPlan>,
    /// Prefill vector `exp` mode.
    pub exp: ExpMode,
    /// Vocabulary head evaluation mode.
    pub head: HeadMode,
    /// Speculative decoding settings, or `None` when disabled.
    pub speculation: Option<Speculation>,
    /// The draft source, and the draft head file when it drafts.
    #[serde(default)]
    pub drafter: Drafter,
    /// Active draft head file path when a head-based drafter is enabled.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::lossy::option"
    )]
    pub draft_head: Option<PathBuf>,
    /// Cross-page n-gram document drafting toggle.
    pub document_drafts: bool,
    /// Degenerate repetition-loop stop toggle.
    pub repetition_stop: bool,
    /// The repetition stop also ends counting loops (`repetition`'s
    /// counting rule): whenever the stop is on. Plans written before the
    /// field existed read as false, so a `--resume` with the stop on warns
    /// about their records.
    #[serde(default)]
    pub repetition_counting: bool,
    /// Prefill and decode thread-count plan.
    pub threads: ThreadPlan,
    /// Effective concurrent page limit, absent in older result plans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    /// KV cache record format after the prefix is sealed.
    pub kv_cache: String,
    /// Per-token and per-position memory-bandwidth byte budget.
    pub bytes: ByteBudget,
    /// Active JPEG decoder implementation label.
    pub image_decoder: String,
    /// Fine-grained tuning and diagnostic knobs.
    pub tuning: Tuning,
}

impl Resolved {
    /// The plan for `config` on `host` for a model with `facts`. `config`
    /// must be valid ([`RunnerConfig::validate`]).
    pub fn new(host: &HostInfo, config: &RunnerConfig, facts: &ModelFacts, tokenizer_dir: &Path) -> Self {
        let profile = facts.profile;
        let simd = config.backend.simd();
        let threads = host.pool_threads(config.threads);
        let decode = match config.decode_threads {
            DecodeThreads::Fixed(n) => DecodePlan::Fixed(n),
            DecodeThreads::Pool => DecodePlan::Fixed(threads),
            DecodeThreads::Auto => {
                let (candidates, start) = crate::tune::auto_candidates(host, threads, config.speculation.is_some());
                let reserve = crate::tune::pipeline_reserve(&candidates, threads);
                DecodePlan::Auto {
                    candidates,
                    start,
                    reserve,
                }
            }
        };
        let is_unified =
            matches!(&facts.source, WeightsSource::Packed { path } if Model::is_unified_pack(path).unwrap_or(false));
        let mode = if is_unified {
            Some(Mode::Unified)
        } else {
            Mode::of_profile(profile)
        };
        Self {
            mode,
            experimental: mode == Some(Mode::W4),
            profile,
            weights: facts.source.clone(),
            weights_sha256: facts.weights_sha256.clone(),
            packed_tensors_sha256: facts.packed_tensors_sha256.clone(),
            unverified_weights: facts.unverified_weights,
            overlay_sha256: facts.overlay_sha256.clone(),
            tokenizer_dir: tokenizer_dir.to_path_buf(),
            decode_isa: format!("{:?}", simd.resolved()).to_lowercase(),
            wide_rows: profile.kv != Kv::Compact && crate::kernels::wide_rows(simd),
            prefill: crate::kernels::prefill_plan(facts.body_bits, facts.i16_misfit, simd, &config.tuning),
            escalation_prefill: matches!(mode, Some(Mode::Fast | Mode::W4))
                .then(|| crate::kernels::prefill_plan(Some(16), true, simd, &config.tuning)),
            exp: config.exp,
            head: config.head,
            speculation: config.speculation,
            drafter: config.drafter,
            draft_head: config.draft_head.clone().filter(|_| config.drafter != Drafter::Ngram),
            document_drafts: config.document_drafts,
            repetition_stop: config.repetition_stop,
            repetition_counting: config.repetition_stop,
            threads: ThreadPlan {
                prefill: threads,
                decode,
            },
            batch_size: Some(config.batch_size),
            kv_cache: kv_cache_label(profile).to_owned(),
            bytes: {
                let mut budget = byte_budget(&facts.config, profile, config.head, facts.output_bf16);
                if let Some(overlay) = facts.qat_overlay {
                    budget.weights_per_token = overlay.body_bytes;
                    if let Some(embedding_bytes) = overlay.embedding_bytes {
                        budget.embedding_bytes = Some(embedding_bytes);
                    }
                }
                if profile.kv == Kv::Q4Rot {
                    budget.kv_per_position +=
                        facts.config.n_kv_heads * 80 * config.tuning.kv_q8_layers.count_ones() as usize;
                }
                if profile.kv == Kv::Q16 {
                    // A Q8 layer stores 96 fewer key and 64 fewer value bytes
                    // per position and KV group. This constructor requires
                    // a validated config, so the mask names real layers.
                    let layers = config.tuning.kv_q8_layers.count_ones() as usize;
                    budget.kv_per_position -= facts.config.n_kv_heads * (96 + 64) * layers;
                }
                ByteBudget {
                    weights_per_token: budget.weights_per_token.saturating_add(facts.exception_bytes),
                    ..budget
                }
            },
            image_decoder: crate::preprocess::JPEG_DECODER.to_owned(),
            tuning: config.tuning,
        }
    }
}

/// Short display label for a [`Profile`]'s KV cache layout.
fn kv_cache_label(profile: Profile) -> &'static str {
    match profile.kv {
        Kv::Compact => "f32-compact",
        Kv::F32Split => "f32-split",
        Kv::Q16 => "q16",
        Kv::Q8 => "q8",
        Kv::Q8Rot => "q8r",
        Kv::Q4Rot => "q4r",
    }
}

/// Bytes a decode step streams for this model and profile. The body's size
/// is the profile's: a load that keeps body matrices in FP32
/// (`--keep-fp32`) still counts them quantized, so for such a research run
/// the figure is an estimate.
pub(super) fn byte_budget(c: &ModelConfig, profile: Profile, head: HeadMode, output_bf16: bool) -> ByteBudget {
    let (qdim, kdim) = (c.query_dim(), c.kv_dim());
    let body_params = c.n_layers * (c.dim * (qdim + 2 * kdim) + qdim * c.dim + 3 * c.ffn_dim * c.dim);
    let weights_per_token = if profile.weights == Weights::Int4 {
        // Split-half U4G32 codes plus one 4-byte packed (scale, zero) word per 32 inputs.
        body_params / 2 + body_params / 32 * 4
    } else if profile.quantizes_body() {
        // One FP32 scale per 64 codes.
        body_params * profile.weight_bits() as usize / 8 + body_params / 64 * 4
    } else {
        body_params * 4
    };
    let head_params = c.vocab_size * c.dim;
    let head_per_token = match head {
        HeadMode::Screened => head_params + head_params / 64 * 4,
        HeadMode::Full => head_params * if output_bf16 { 2 } else { 4 },
    };
    // Split records hold 160 elements per KV group and position (the shared
    // temporal key half, both heads' spatial halves and the value); the coded
    // formats add one 16-bit scale per 32 elements. Rotation adds no bytes.
    let record = match profile.kv {
        Kv::Compact => (qdim + kdim) * 4 / c.n_kv_heads,
        Kv::F32Split => 160 * 4,
        Kv::Q16 => 160 * 2 + 5 * 2,
        Kv::Q8 | Kv::Q8Rot => 160 + 5 * 2,
        Kv::Q4Rot => 160 / 2 + 5 * 2,
    };
    ByteBudget {
        weights_per_token,
        head_per_token,
        kv_per_position: c.n_layers * c.n_kv_heads * record,
        embedding_bytes: Some(head_params * 4),
    }
}

/// One labelled fact of a [`Resolved`] plan, as [`Resolved::rows`] lists
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanRow {
    /// What the fact is about: `mode`, `weights`, `prefill`, `decode`, ...
    pub label: &'static str,
    /// The fact, as the one-line form prints it after the label.
    pub value: String,
    /// What joins the label and the value in the one-line form: a space,
    /// or `=` in `batch_size=4`.
    pub join: char,
}

impl Resolved {
    /// The mode as the plan names it: its label, `w4 [experimental]`, or
    /// `research` for a research profile.
    pub fn mode_label(&self) -> &'static str {
        match self.mode {
            Some(Mode::W4) => "w4 [experimental]",
            Some(mode) => mode.label(),
            None => "research",
        }
    }

    /// The plan as labelled rows, one fact each, in the order of the
    /// one-line form; the `Display` form joins them with ` | `. The batch
    /// size, the routed margin floor and the strict digits appear only when
    /// set.
    pub fn rows(&self) -> Vec<PlanRow> {
        let row = |label, value| PlanRow {
            label,
            value,
            join: ' ',
        };
        let decode = match &self.threads.decode {
            DecodePlan::Fixed(n) => n.to_string(),
            DecodePlan::Auto {
                candidates, reserve, ..
            } => format!(
                "auto {{{}{}}}",
                candidates.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
                reserve.map_or_else(String::new, |size| format!("; {size} with --pipeline"))
            ),
        };
        let speculation = match self.speculation {
            Some(s) => format!(
                "{} drafts (min match {}){}",
                s.max_draft,
                s.min_match,
                match (&self.draft_head, self.drafter) {
                    (Some(path), Drafter::Head) => format!(", draft head {}", path.display()),
                    (Some(path), _) => format!(", n-gram then draft head {}", path.display()),
                    (None, _) => ", n-gram".to_owned(),
                }
            ),
            None => "off".to_owned(),
        };
        let weights = match &self.weights {
            WeightsSource::Packed { path } => format!("packed {}", path.display()),
            WeightsSource::Checkpoint { dir, overlay, rtn } => format!(
                "checkpoint {}{}",
                dir.display(),
                match (overlay, rtn) {
                    (Some(o), _) => format!(" + overlay {}", o.display()),
                    (None, true) => " (round-to-nearest)".to_owned(),
                    (None, false) => String::new(),
                }
            ),
        };
        let q8_layers = match self.tuning.kv_q8_layers {
            0 => String::new(),
            mask if matches!(self.profile.kv, Kv::Q16 | Kv::Q4Rot) => {
                format!(" (q8 layers {})", Tuning::kv_layer_list(mask))
            }
            _ => String::new(),
        };
        let unverified = if self.unverified_weights { " [unverified]" } else { "" };
        let mut rows = vec![
            row("mode", format!("{} ({})", self.mode_label(), self.profile.label())),
            row("weights", format!("{weights}{unverified}")),
            row(
                "prefill",
                format!(
                    "{} threads, projections {}, attention {}",
                    self.threads.prefill, self.prefill.projection, self.prefill.attention
                ),
            ),
            row(
                "decode",
                format!(
                    "{decode} threads, {} kernels{}, kv {}{q8_layers}",
                    self.decode_isa,
                    if self.wide_rows { " (avx512 decode)" } else { "" },
                    self.kv_cache
                ),
            ),
            row("head", format!("{:?}", self.head)),
            row("speculation", speculation),
            row(
                "repetition stop",
                if self.repetition_stop { "on" } else { "off" }.to_owned(),
            ),
            row("exp", format!("{:?}", self.exp)),
        ];
        if let Some(size) = self.batch_size {
            rows.push(PlanRow {
                join: '=',
                ..row("batch_size", size.to_string())
            });
        }
        if let Some(floor) = self.tuning.routed_margin_floor.filter(|&v| v.is_finite() && v > 0.0) {
            rows.push(row("routed margin floor", floor.to_string()));
        }
        if let Some(digits) = self.tuning.strict_digits.filter(|&n| n > 0) {
            rows.push(row("strict digits", digits.to_string()));
        }
        rows
    }
}

impl std::fmt::Display for Resolved {
    /// One line for the terminal, [`Resolved::rows`] joined with ` | ` (the
    /// JSON form is `serde`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (index, row) in self.rows().iter().enumerate() {
            let separator = if index == 0 { "" } else { " | " };
            write!(f, "{separator}{}{}{}", row.label, row.join, row.value)?;
        }
        Ok(())
    }
}

/// Plans with every host-dependent field fixed, and the one-line form of
/// each pinned.
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kernels::{PrefillAttention, PrefillProjection};

    /// A plan with every host-dependent field fixed: near-exact from the
    /// packed file, a draft head, an automatic decode team with a pipeline
    /// reserve, and AVX2 decode kernels widened to AVX-512 verification.
    pub(crate) fn near_exact_plan() -> Resolved {
        let config = RunnerConfig {
            speculation: Some(Speculation {
                max_draft: 6,
                min_match: 2,
            }),
            drafter: Drafter::Head,
            draft_head: Some(PathBuf::from("models/falcon-ocr-v1.5-draft-head.safetensors")),
            head: HeadMode::Screened,
            exp: ExpMode::Fast,
            batch_size: 1,
            ..RunnerConfig::default()
        };
        let facts = ModelFacts {
            source: WeightsSource::Packed {
                path: PathBuf::from("models/falcon-ocr-v1.5-int16-g64.safetensors"),
            },
            profile: Profile::W16_BODY_KV_Q16,
            config: serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap(),
            body_bits: Some(16),
            qat_overlay: None,
            weights_sha256: None,
            packed_tensors_sha256: None,
            unverified_weights: false,
            overlay_sha256: None,
            exception_bytes: 0,
            i16_misfit: false,
            output_bf16: false,
        };
        Resolved {
            decode_isa: "avx2".to_owned(),
            wide_rows: true,
            prefill: PrefillPlan {
                projection: PrefillProjection::PanelAvx2,
                attention: PrefillAttention::Avx2Static,
            },
            threads: ThreadPlan {
                prefill: 16,
                decode: DecodePlan::Auto {
                    candidates: vec![8, 12, 16],
                    start: 1,
                    reserve: Some(6),
                },
            },
            ..Resolved::new(HostInfo::detect(), &config, &facts, Path::new("models"))
        }
    }

    /// A plan that sets every optional part of the line: an experimental
    /// w4 checkpoint with an overlay and Q8 layers, unverified, no
    /// speculation, a fixed decode team, a batch size and the routed
    /// escalation's margin floor and strict digits.
    pub(crate) fn w4_research_plan() -> Resolved {
        let mut plan = near_exact_plan();
        plan.mode = Some(Mode::W4);
        plan.profile = Profile::new(Weights::Int4, Kv::Q4Rot);
        plan.kv_cache = "q4r".to_owned();
        plan.weights = WeightsSource::Checkpoint {
            dir: PathBuf::from("models"),
            overlay: Some(PathBuf::from("models/w4.safetensors")),
            rtn: false,
        };
        plan.unverified_weights = true;
        plan.wide_rows = false;
        plan.speculation = None;
        plan.draft_head = None;
        plan.threads = ThreadPlan {
            prefill: 8,
            decode: DecodePlan::Fixed(6),
        };
        plan.batch_size = Some(4);
        plan.head = HeadMode::Full;
        plan.exp = ExpMode::Exact;
        plan.repetition_stop = false;
        plan.tuning.kv_q8_layers = (1 << 0) | (1 << 21);
        plan.tuning.routed_margin_floor = Some(3.0);
        plan.tuning.strict_digits = Some(10);
        plan
    }

    #[test]
    fn the_plan_line_is_pinned() {
        assert_eq!(
            near_exact_plan().to_string(),
            "mode near-exact (w16-body-kv-q16) | weights packed models/falcon-ocr-v1.5-int16-g64.safetensors | \
             prefill 16 threads, projections panel-avx2, attention avx2-static | decode auto {8,12,16; 6 with \
             --pipeline} threads, avx2 kernels (avx512 decode), kv q16 | head Screened | speculation 6 drafts (min \
             match 2), draft head models/falcon-ocr-v1.5-draft-head.safetensors | repetition stop on | exp Fast | \
             batch_size=1"
        );
        assert_eq!(
            w4_research_plan().to_string(),
            "mode w4 [experimental] (w4-body-kv-q4r) | weights checkpoint models + overlay models/w4.safetensors \
             [unverified] | prefill 8 threads, projections panel-avx2, attention avx2-static | decode 6 threads, \
             avx2 kernels, kv q4r (q8 layers 0,21) | head Full | speculation off | repetition stop off | exp Exact | \
             batch_size=4 | routed margin floor 3 | strict digits 10"
        );
        assert_eq!(
            research_plan().to_string(),
            "mode research (w8-body-kv-q8r) | weights checkpoint models (round-to-nearest) | prefill 16 threads, \
             projections panel-avx2, attention avx2-static | decode auto {8,12,16; 6 with --pipeline} threads, avx2 \
             kernels (avx512 decode), kv q8r | head Screened | speculation 6 drafts (min match 2), n-gram then draft \
             head models/falcon-ocr-v1.5-draft-head.safetensors | repetition stop on | exp Fast"
        );
    }

    #[test]
    fn the_rows_are_the_facts_of_the_plan_line() {
        let plan = near_exact_plan();
        let rows = plan.rows();
        let labels: Vec<&str> = rows.iter().map(|row| row.label).collect();
        assert_eq!(
            labels,
            [
                "mode",
                "weights",
                "prefill",
                "decode",
                "head",
                "speculation",
                "repetition stop",
                "exp",
                "batch_size"
            ]
        );
        assert_eq!(rows[0].value, "near-exact (w16-body-kv-q16)");
        assert_eq!(
            rows[3].value,
            "auto {8,12,16; 6 with --pipeline} threads, avx2 kernels (avx512 decode), kv q16"
        );
        assert_eq!((rows[8].join, rows[8].value.as_str()), ('=', "1"));
        assert_eq!(w4_research_plan().rows().len(), 11);
        assert_eq!(research_plan().rows().len(), 8);
    }

    /// A research profile from a checkpoint quantized round-to-nearest,
    /// drafting n-gram first, without a batch size.
    fn research_plan() -> Resolved {
        let mut plan = near_exact_plan();
        plan.mode = None;
        plan.profile = Profile::W8_BODY_KV_Q8R;
        plan.kv_cache = "q8r".to_owned();
        plan.weights = WeightsSource::Checkpoint {
            dir: PathBuf::from("models"),
            overlay: None,
            rtn: true,
        };
        plan.drafter = Drafter::Both;
        plan.batch_size = None;
        plan
    }
}
