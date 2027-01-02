//! Inference modes, published draft-head discovery, and model weight resolution.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    config::{Drafter, RunnerConfig},
    model::{Model, WeightsSource},
    published::{Published, fetch_reference_command, files_for, manual_command, packed_file, tokenizer_command},
    quant::{Kv, Profile, Weights},
    tokenizer::OcrTokenizer,
};

/// Tests of what a folder must hold for a request; `auto`'s tests share
/// its stand-in checkpoint.
#[cfg(test)]
pub(super) mod tests;

/// What the runner optimizes for. `unified` is the default: a self-contained
/// 302 MB QAT-retrained W8G64 + Q8 KV pack with learned resolution routing
/// (`ResRouterMLP`), Pre-Block-0 `PatchRanker`, W8A8 prefill, and an embedded
/// W4G32 EAGLE-3 speculative draft head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Self-contained 302 MB unified QAT pack (W8G64 body, Q8 KV cache,
    /// learned `ResRouterMLP` + Pre-Block-0 `PatchRanker`, embedded W4G32
    /// EAGLE-3 draft head).
    Unified,
    /// FP32 weights and caches: matches the FP32 reference's measured tokens.
    Exact,
    /// 16-bit body weights and 16-bit KV cache (absmax scale per 64 weights
    /// or 32 cache values), and the static softmax in the FP32 prefill tiles
    /// on x86: about 1.8x faster than exact, 1 changed token in 24,262
    /// teacher-forced steps (KL 9e-8, with the online softmax; the static
    /// one flips the same single step on the 7700X anchor).
    NearExact,
    /// 8-bit GPTQ body weights and an 8-bit KV cache, INT16-activation
    /// prefill projections on x86 CPUs with AVX2 and BF16 prefill attention
    /// with a static softmax on AVX512-BF16 CPUs: about 3x faster than exact,
    /// 63 changed tokens in 24,262 (with FP32 projections and the online
    /// softmax); failed its held-out budget on handwriting loops and degraded
    /// scans.
    Fast,
    /// Experimental QAT-retrained 4-bit model: mixed W4G32 asymmetric body
    /// weights (W8G64 on layers 5-8), BF16 embeddings and LM head (INT8
    /// head screen built at load), and a 4-bit rotated KV cache (Q8 on
    /// layers 13, 14 and 16), 323 MB packed. Retrained weights produce
    /// different text from the other three modes and have no registered
    /// held-out quality gate yet (docs/MODES.md, research/qat/EXPERIMENT_LOG.md).
    W4,
}

/// The GPTQ overlay `Mode::Fast` reads from the model directory by default.
pub const DEFAULT_OVERLAY: &str = "w8-gptq.safetensors";
/// The published FP32 draft head (quantized to INT8 group-64 at load), used
/// automatically for `exact`, `near-exact`, and `fast` when it sits next to the
/// model files ([`with_default_draft_head`]).
pub const DRAFT_HEAD_FILE: &str = "falcon-ocr-v1.5-draft-head.safetensors";
/// The published prepacked W4G32 draft head (14.8 MB, ~8 ms load), trained
/// against the W4 QAT target and preferred over [`DRAFT_HEAD_FILE`] in
/// [`Mode::W4`].
pub const DRAFT_HEAD_W4_FILE: &str = "falcon-ocr-v1.5-draft-head-w4.safetensors";

/// The folder that holds the model files of `request`: the model file's
/// folder, else the model directory.
pub fn model_files_dir(request: &ModelRequest<'_>) -> PathBuf {
    request
        .model_file
        .and_then(Path::parent)
        .map(|dir| {
            if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            }
        })
        .unwrap_or(request.model_dir)
        .to_path_buf()
}

/// Whether the mode or research profile flags select the W4 draft head
/// when there is no resolved plan. An explicit mode takes precedence.
pub(crate) fn w4_requested_by_flags(request: &ModelRequest<'_>) -> bool {
    Mode::selected(request.mode, request.w4_artifact).map_or_else(
        || request.profile.is_some_and(|p| p.weights == Weights::Int4),
        |mode| mode == Mode::W4,
    )
}

/// Whether `request` reads [`DEFAULT_OVERLAY`] from its model folder when the
/// file is there: only fast mode's load from the FP32 checkpoint does, with
/// no model file, research profile, W4 overlay or named W8 overlay in the
/// way, and no published fast file in the folder, which [`resolve_weights`]
/// takes first unless the request reads the checkpoint (`from_checkpoint`).
/// A research profile quantizes round-to-nearest without `--w8-artifact`,
/// and no other mode has an overlay.
pub fn reads_default_overlay(request: &ModelRequest<'_>) -> bool {
    request.model_file.is_none()
        && request.profile.is_none()
        && request.w4_artifact.is_none()
        && request.w8_artifact.is_none()
        && request_mode(request).is_ok_and(|mode| mode == Mode::Fast)
        && (request.from_checkpoint || !packed_path(request.model_dir, Mode::Fast).is_file())
}

/// Where the published kernel-ready file of `mode` lies in `dir`, whether or
/// not it is there.
pub(super) fn packed_path(dir: &Path, mode: Mode) -> PathBuf {
    dir.join(mode.packed_file_name().unwrap_or_default())
}

/// Where the published draft head lies in `dir`, whether or not it is
/// there: [`DRAFT_HEAD_W4_FILE`] when `w4` is true, else [`DRAFT_HEAD_FILE`].
pub fn draft_head_path(dir: &Path, w4: bool) -> PathBuf {
    dir.join(if w4 { DRAFT_HEAD_W4_FILE } else { DRAFT_HEAD_FILE })
}

/// Default published draft head in `dir` ([`draft_head_path`]) when it is
/// there, without falling back across modes.
pub fn default_draft_head_path(dir: &Path, w4: bool) -> Option<PathBuf> {
    Some(draft_head_path(dir, w4)).filter(|path| path.is_file())
}

/// `config` with the mode's published draft head in `dir`
/// ([`DRAFT_HEAD_W4_FILE`] for [`Mode::W4`], [`DRAFT_HEAD_FILE`] otherwise),
/// unless it names a head file. A head drafter (`Drafter::Head` or
/// `Drafter::Both`) takes the head's path, or none when `dir` lacks it,
/// which [`RunnerConfig::validate`] refuses. Otherwise the head drafts when
/// `dir` holds it, speculation is on and the caller chose no drafter
/// (`!explicit`).
pub fn with_default_draft_head(config: RunnerConfig, dir: &Path, mode: Option<Mode>, explicit: bool) -> RunnerConfig {
    if config.draft_head.is_some() || mode == Some(Mode::Unified) {
        return config;
    }
    let path = default_draft_head_path(dir, mode == Some(Mode::W4));
    if config.drafter != Drafter::Ngram {
        return RunnerConfig {
            draft_head: path,
            ..config
        };
    }
    if explicit || config.speculation.is_none() {
        return config;
    }
    let Some(path) = path else {
        return config;
    };
    RunnerConfig {
        drafter: Drafter::Head,
        draft_head: Some(path),
        ..config
    }
}

impl Mode {
    /// Stable mode name used by the CLI and serialized plans.
    pub fn label(self) -> &'static str {
        match self {
            Self::Unified => "unified",
            Self::Exact => "exact",
            Self::NearExact => "near-exact",
            Self::Fast => "fast",
            Self::W4 => "w4",
        }
    }

    /// The weight/cache profile: `split_exact` picks the split FP32 cache for
    /// exact runs (bitwise equal to the compact reference cache, about 7%
    /// faster decode).
    pub fn profile(self, split_exact: bool) -> Profile {
        match self {
            Self::Unified => Profile::W8_BODY_KV_Q8,
            Self::Exact if split_exact => Profile::SPLIT_F32,
            Self::Exact => Profile::REFERENCE,
            Self::NearExact => Profile::W16_BODY_KV_Q16,
            Self::Fast => Profile::W8_BODY_KV_Q8,
            Self::W4 => Profile::new(Weights::Int4, Kv::Q4Rot),
        }
    }

    /// The mode a profile belongs to, if it is one of the shipped ones.
    pub fn of_profile(profile: Profile) -> Option<Self> {
        match (profile.weights, profile.kv) {
            (Weights::F32, Kv::Compact | Kv::F32Split) => Some(Self::Exact),
            (Weights::Int16, Kv::Q16) => Some(Self::NearExact),
            (Weights::Int8, Kv::Q8) => Some(Self::Fast),
            (Weights::Int4, Kv::Q4Rot) => Some(Self::W4),
            _ => None,
        }
    }

    /// The mode whose own profile has `weights`, whatever the KV cache: the
    /// mode of a kernel-ready file's weights.
    pub fn of_weights(weights: Weights) -> Option<Self> {
        [Self::Exact, Self::NearExact, Self::Fast, Self::W4]
            .into_iter()
            .find(|mode| mode.profile(false).weights == weights)
    }

    /// The mode that `--mode` (`mode`) and `--w4-artifact` select together:
    /// `mode`, else w4 when a W4 overlay is named, else `None` (the caller's
    /// default, near-exact). Every place that needs the mode before a
    /// request's folder is read takes it here.
    pub fn selected(mode: Option<Self>, w4_artifact: Option<&Path>) -> Option<Self> {
        mode.or(w4_artifact.map(|_| Self::W4))
    }

    /// File name of the published kernel-ready model file for this mode.
    pub fn packed_file_name(self) -> Option<&'static str> {
        match self {
            Self::Unified => Some("falcon-ocr-v1.5-unified.safetensors"),
            Self::Exact => Some("falcon-ocr-v1.5-fp32.safetensors"),
            Self::NearExact => Some("falcon-ocr-v1.5-int16-g64.safetensors"),
            Self::Fast => Some("falcon-ocr-v1.5-int8-gptq-g64.safetensors"),
            Self::W4 => Some("falcon-ocr-v1.5-int4-qat-g32.safetensors"),
        }
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

impl WeightsPlan {
    /// Every file a model of this plan loads from: the kernel-ready file, or
    /// the checkpoint's files ([`Model::CHECKPOINT_FILES`]) and its overlay;
    /// then the tokenizer files ([`OcrTokenizer::FILES`]) that serve them,
    /// `model_dir` being the folder of the request
    /// ([`WeightsSource::tokenizer_dir`]).
    pub fn files(&self, model_dir: &Path) -> Vec<PathBuf> {
        let mut files = match &self.source {
            WeightsSource::Packed { path } => vec![path.clone()],
            WeightsSource::Checkpoint { dir, overlay, .. } => Model::CHECKPOINT_FILES
                .map(|name| dir.join(name))
                .into_iter()
                .chain(overlay.clone())
                .collect(),
        };
        let tokenizer = self.source.tokenizer_dir(model_dir);
        files.extend(OcrTokenizer::FILES.map(|name| tokenizer.join(name)));
        files
    }
}

/// Which weights a run loads: the source, and the mode and profile it yields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightsPlan {
    /// Whether unverified checkpoint digests are permitted.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_unverified_weights: bool,
    /// Packed file or checkpoint directory + optional quantization overlay.
    pub source: WeightsSource,
    /// `None` for a research profile (`ModelRequest::profile`, or a
    /// `ModelRequest::kv_cache` other than the mode's).
    pub mode: Option<Mode>,
    /// Resolved weight and KV quantization profile.
    pub profile: Profile,
}

/// What the caller asked for; everything else is looked up.
#[derive(Clone, Debug)]
pub struct ModelRequest<'a> {
    /// W4 or mixed W4/W8 QAT overlay on the checkpoint.
    pub w4_artifact: Option<&'a Path>,
    /// Permit a local research checkpoint with a different digest.
    pub allow_unverified_weights: bool,
    /// Directory holding the checkpoint (`model.safetensors`, `config.json`,
    /// tokenizer files) and, optionally, the published packed files.
    pub model_dir: &'a Path,
    /// An explicit kernel-ready file; it decides the mode.
    pub model_file: Option<&'a Path>,
    /// `None` means unified (the default product mode).
    pub mode: Option<Mode>,
    /// An explicit W8 overlay for fast mode, applied to the checkpoint (a
    /// packed fast file in `model_dir` is then not used).
    pub w8_artifact: Option<&'a Path>,
    /// Let fast mode quantize round-to-nearest at load when no overlay exists
    /// (about three times the changed tokens of GPTQ).
    pub allow_rtn: bool,
    /// Product exact mode uses the split FP32 cache with compact layout and
    /// unpacked weights, including kernel-ready files.
    pub split_exact: bool,
    /// Skip the packed files and read the checkpoint (`pack` writes them).
    pub from_checkpoint: bool,
    /// Research: load this profile from the checkpoint whatever the mode
    /// (8-bit profiles take `w8_artifact`, else round-to-nearest; the
    /// folder's [`DEFAULT_OVERLAY`] is not used). With `model_file` it must
    /// name the file's weights (`kv_cache` picks the cache).
    pub profile: Option<Profile>,
    /// Research: accept a kernel-ready file of any profile and preserve its
    /// cache unless `kv_cache` overrides it.
    pub allow_research: bool,
    /// Research: replace the KV half of the profile the rest of the request
    /// resolves to (`falcon-ocr --kv-cache`). The cache is built at run time,
    /// so this works with kernel-ready files too; the plan (and so `doctor`
    /// and every result) then names the profile that runs, a research
    /// profile unless it is a mode's own.
    pub kv_cache: Option<Kv>,
    /// Check every tensor digest of a kernel-ready file when
    /// [`load_requested`] loads it (`--verify-model-file`, and always for
    /// `inspect`).
    pub verify: bool,
    /// Research: body matrices the checkpoint loader keeps in FP32 whatever
    /// an 8-bit overlay holds, by name (`--keep-fp32`; `*` matches any run
    /// of characters). Only a checkpoint's 8- or 16-bit profile takes them.
    pub keep_fp32: &'a [String],
    /// Research: the checkpoint loader rounds every tensor to BF16 first
    /// (`--weights-bf16`). Only a checkpoint's 8- or 16-bit profile, or the
    /// reference one, takes it.
    pub weights_bf16: bool,
}

impl Default for ModelRequest<'_> {
    /// Unified mode from `artifacts/model`, the reference cache for exact.
    fn default() -> Self {
        Self {
            model_dir: Path::new("artifacts/model"),
            w4_artifact: None,
            allow_unverified_weights: false,
            model_file: None,
            mode: None,
            w8_artifact: None,
            allow_rtn: false,
            split_exact: false,
            from_checkpoint: false,
            profile: None,
            allow_research: false,
            kv_cache: None,
            verify: false,
            keep_fp32: &[],
            weights_bf16: false,
        }
    }
}

/// Decide where the weights come from. Without `model_file`: the published
/// packed file for the mode in `model_dir`, then the FP32 checkpoint (fast
/// mode also needs the GPTQ overlay unless `allow_rtn`). An explicit
/// `w8_artifact` always reads the checkpoint, so the overlay asked for is
/// the one used. `kv_cache` then replaces the KV half of the profile.
pub fn resolve_weights(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    if request.model_file.is_none() {
        check_model_folder(request.model_dir, None)?;
    }
    let plan = recorded_plan(request)?;
    ensure!(
        (request.keep_fp32.is_empty() && !request.weights_bf16)
            || (matches!(plan.source, WeightsSource::Checkpoint { .. })
                && plan.profile.weights != Weights::Int4
                && !plan.allow_unverified_weights),
        "--keep-fp32 and --weights-bf16 apply to the research checkpoint loader, not to a kernel-ready model \
         file, 4-bit weights or --allow-unverified-weights"
    );
    Ok(match request.kv_cache {
        Some(kv) => {
            let profile = Profile::new(plan.profile.weights, kv);
            WeightsPlan {
                mode: Mode::of_profile(profile),
                profile,
                ..plan
            }
        }
        None => plan,
    })
}

/// [`resolve_weights`] for a command that builds a runner: the folder the
/// tokenizer comes from ([`WeightsSource::tokenizer_dir`]) must hold both
/// tokenizer files too, which is asked before any weights load, whichever
/// way the folder was chosen. The error names the files and the command that
/// fetches them ([`MissingTokenizer::advice`]).
pub fn resolve_runner_weights(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    let plan = resolve_weights(request)?;
    check_tokenizer(&plan.source, request.model_dir).map_err(|lacking| lacking.advice())?;
    Ok(plan)
}

/// Fail when `dir`, the model folder a request names, exists and is not a
/// folder: no advice that fetches files into it can be followed. `named_by`
/// says what named it (`--model`), where the caller knows.
pub fn check_model_folder(dir: &Path, named_by: Option<&str>) -> Result<()> {
    ensure!(
        !dir.exists() || dir.is_dir(),
        "{}{} is not a folder: name the folder that holds the model files",
        dir.display(),
        named_by.map_or_else(String::new, |by| format!(" ({by})"))
    );
    Ok(())
}

/// What `--allow-rtn` with a w4 model is refused for, in the wording both
/// refusals of it start with (a w4 model file, and a w4 request).
const RTN_ONLY_FAST: &str = "--allow-rtn applies to --mode fast; w4 mode requires QAT weights";

/// A named overlay (`label`: W4 or W8) must be a file, before the folder it
/// is read with is looked at.
fn named_overlay(label: &str, path: &Path) -> Result<()> {
    ensure!(path.is_file(), "{label} overlay missing: {}", path.display());
    Ok(())
}

/// The refusal of a 4-bit research profile with no QAT weights: only `focr
/// eval` names a profile, so it names the flag that supplies them.
pub(crate) fn qat_profile_needs_weights(profile: Profile) -> anyhow::Error {
    anyhow::anyhow!(
        "4-bit profile {} requires QAT weights: pass --model-file <packed-w4>",
        profile.label()
    )
}

/// [`resolve_weights`] without the KV override: the profile the model file
/// records (product exact uses the requested FP32 cache), or the mode or
/// research profile names.
fn recorded_plan(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    let dir = request.model_dir;
    if let Some(path) = request.w4_artifact {
        ensure!(
            request.model_file.is_none() && request.w8_artifact.is_none(),
            "choose one weight artifact"
        );
        ensure!(
            request.mode.is_none_or(|m| m == Mode::W4),
            "--w4-artifact applies to --mode w4"
        );
        ensure!(
            request.profile.is_none_or(|p| p.weights == Weights::Int4),
            "--w4-artifact applies to 4-bit profiles"
        );
        ensure!(
            !request.allow_rtn,
            "--allow-rtn applies to --mode fast, not --w4-artifact"
        );
        named_overlay("W4", path)?;
        if !dir.join(Model::CHECKPOINT).is_file() {
            return Err(artifact_needs_checkpoint("--w4-artifact", path, dir, "w4"));
        }
        // The overlay supplies what w4 needs beyond the checkpoint's files.
        require_checkpoint(dir, None, None)?;
        let profile = request.profile.unwrap_or_else(|| Mode::W4.profile(false));
        return Ok(WeightsPlan {
            allow_unverified_weights: request.allow_unverified_weights,
            source: WeightsSource::Checkpoint {
                dir: dir.into(),
                overlay: Some(path.into()),
                rtn: false,
            },
            mode: Mode::of_profile(profile),
            profile,
        });
    }
    if let Some(path) = request.model_file {
        let profile = Model::packed_profile(path)?;
        let is_unified = Model::is_unified_pack(path).unwrap_or(false);
        if is_unified && let Some(kv) = request.kv_cache {
            ensure!(
                kv == profile.kv,
                "{} is a unified QAT pack ({}) whose KV cache cannot be overridden with --kv-cache {kv:?}",
                path.display(),
                profile.label()
            );
        }
        if let Some(requested) = request.profile {
            ensure!(
                requested.weights == profile.weights,
                "{} holds {} weights, not those of {}",
                path.display(),
                profile.label(),
                requested.label()
            );
        }
        let mode = if is_unified {
            Some(Mode::Unified)
        } else {
            Mode::of_profile(profile)
        };
        ensure!(
            mode.is_some() || request.allow_research,
            "{} holds the research profile {}",
            path.display(),
            profile.label()
        );
        if let Some(requested) = request.mode {
            ensure!(
                mode == Some(requested),
                "{} is a {} model file, but --mode {requested} was requested",
                path.display(),
                mode.map_or("research", Mode::label),
            );
        }
        ensure!(
            !(matches!(mode, Some(Mode::W4 | Mode::Unified)) && request.allow_rtn),
            "{RTN_ONLY_FAST}"
        );
        ensure!(
            request.w8_artifact.is_none(),
            "--w8-artifact applies to the checkpoint loader, not to a kernel-ready model file"
        );
        return Ok(WeightsPlan {
            allow_unverified_weights: request.allow_unverified_weights,
            source: WeightsSource::Packed {
                path: path.to_path_buf(),
            },
            mode,
            profile: if mode == Some(Mode::Exact) && !request.allow_research {
                Mode::Exact.profile(request.split_exact)
            } else {
                profile
            },
        });
    }
    if let Some(profile) = request.profile {
        // Research: a named profile from the checkpoint.
        if profile.weights == Weights::Int4 {
            return Err(qat_profile_needs_weights(profile));
        }
        if let Some(requested) = request.mode {
            ensure!(
                Mode::of_profile(profile) == Some(requested),
                "profile {} is not the {requested} mode's",
                profile.label()
            );
        }
        let eight_bit = profile.quantizes_body() && profile.weight_bits() == 8;
        // Only a named overlay: the folder's default one is fast mode's, and
        // `focr eval` quantizes an 8-bit profile without --w8-artifact
        // round-to-nearest. What the flags decide comes before the folder.
        let overlay = if eight_bit {
            request.w8_artifact.map(Path::to_path_buf)
        } else {
            ensure!(request.w8_artifact.is_none(), "--w8-artifact applies to 8-bit profiles");
            None
        };
        if let Some(overlay) = &overlay {
            named_overlay("W8", overlay)?;
        }
        require_checkpoint(dir, None, None)?;
        return Ok(WeightsPlan {
            allow_unverified_weights: request.allow_unverified_weights,
            source: WeightsSource::Checkpoint {
                dir: dir.to_path_buf(),
                rtn: eight_bit && overlay.is_none(),
                overlay,
            },
            mode: Mode::of_profile(profile),
            profile,
        });
    }
    let mode = request_mode(request)?;
    if !request.from_checkpoint && request.w8_artifact.is_none() {
        let packed = packed_path(dir, mode);
        if packed.is_file() {
            let profile = Model::packed_profile(&packed)?;
            let is_unified = Model::is_unified_pack(&packed).unwrap_or(false);
            if mode == Mode::Unified {
                ensure!(
                    is_unified,
                    "{} is not a unified QAT pack (expected {})",
                    packed.display(),
                    crate::model::UNIFIED_PACK_FORMAT,
                );
                if let Some(kv) = request.kv_cache {
                    ensure!(
                        kv == profile.kv,
                        "{} is a unified QAT pack ({}) whose KV cache cannot be overridden with --kv-cache {kv:?}",
                        packed.display(),
                        profile.label()
                    );
                }
            } else {
                ensure!(
                    !is_unified && Mode::of_profile(profile) == Some(mode),
                    "{} holds the {} profile, not a {mode} model",
                    packed.display(),
                    profile.label(),
                );
            }
            return Ok(WeightsPlan {
                allow_unverified_weights: request.allow_unverified_weights,
                source: WeightsSource::Packed { path: packed },
                mode: Some(mode),
                profile: if mode == Mode::Exact && !request.allow_research {
                    mode.profile(request.split_exact)
                } else {
                    profile
                },
            });
        }
    }
    if let Some(overlay) = request.w8_artifact {
        named_overlay("W8", overlay)?;
        if !dir.join(Model::CHECKPOINT).is_file() {
            return Err(artifact_needs_checkpoint("--w8-artifact", overlay, dir, "fast"));
        }
    }
    // What the mode still needs once the checkpoint is whole: the folder's
    // own files decide it, and the checkpoint check below says it too.
    let overlay = request
        .w8_artifact
        .map(Path::to_path_buf)
        .or_else(|| Some(dir.join(DEFAULT_OVERLAY)).filter(|p| p.is_file()));
    let beyond = beyond_checkpoint(mode, dir, overlay.is_some() || request.allow_rtn);
    // `pack` reads the checkpoint whatever the mode: no packed file serves it.
    require_checkpoint(dir, (!request.from_checkpoint).then_some(mode), beyond.as_deref())?;
    let profile = mode.profile(request.split_exact);
    if let Some(needs) = beyond {
        bail!("{needs}");
    }
    // The only place that reads the default overlay ([`reads_default_overlay`]).
    let overlay = overlay.filter(|_| mode == Mode::Fast);
    Ok(WeightsPlan {
        allow_unverified_weights: request.allow_unverified_weights,
        source: WeightsSource::Checkpoint {
            dir: dir.to_path_buf(),
            rtn: mode == Mode::Fast && overlay.is_none(),
            overlay,
        },
        mode: Some(mode),
        profile,
    })
}

/// The mode of a request without `model_file`, `w4_artifact` or `profile`,
/// after the checks that hold whatever its folder holds: `w8_artifact`
/// belongs to fast mode, and w4 mode has no round-to-nearest.
/// [`resolve_weights`] makes them before it looks in the folder, so such a
/// request that passes them can fail there only over the folder's files.
pub fn request_mode(request: &ModelRequest<'_>) -> Result<Mode> {
    let mode = request.mode.unwrap_or(Mode::Unified);
    ensure!(
        request.w8_artifact.is_none() || mode == Mode::Fast,
        "--w8-artifact applies to --mode fast"
    );
    ensure!(
        !(mode == Mode::W4 && request.allow_rtn),
        "{RTN_ONLY_FAST} (falcon-ocr-v1.5-int4-qat-g32.safetensors or --w4-artifact)"
    );
    ensure!(
        !(mode == Mode::Unified && request.allow_rtn),
        "{RTN_ONLY_FAST} (falcon-ocr-v1.5-unified.safetensors)"
    );
    Ok(mode)
}

/// Whether a folder that holds only what `scripts/fetch_reference.py` writes
/// (the FP32 checkpoint, its config and the tokenizer: no packed file, no
/// overlay, no draft head) serves a run in `mode`, as far as its weights
/// go. Exact and near-exact read the checkpoint, near-exact quantizing at
/// load; fast needs a GPTQ overlay, so only `allow_rtn` lets it quantize
/// round-to-nearest; unified and w4 have no round-to-nearest, only QAT packs.
pub fn checkpoint_serves(mode: Mode, allow_rtn: bool) -> bool {
    match mode {
        Mode::Exact | Mode::NearExact => true,
        Mode::Fast => allow_rtn,
        Mode::Unified | Mode::W4 => false,
    }
}

/// What a run in `mode` still needs from `dir` once the FP32 checkpoint is
/// whole, as the sentence that tells the user what to fetch or do; `None`
/// when the checkpoint serves it. Fast mode needs a GPTQ overlay (the
/// `has_overlay` of the request: one is named or sits in the folder, or
/// `--allow-rtn` lets the weights quantize round-to-nearest), and unified/w4
/// modes need QAT weights, which no checkpoint holds.
fn beyond_checkpoint(mode: Mode, dir: &Path, has_overlay: bool) -> Option<String> {
    match mode {
        Mode::Exact | Mode::NearExact => None,
        Mode::Fast if has_overlay => None,
        Mode::Fast => Some(format!(
            "fast mode needs the GPTQ overlay {} (round-to-nearest quantization triples the changed tokens): \
             build the overlay with tools/make_gptq_overlay.sh, pass --allow-rtn, or download the packed fast file \
             with: {}",
            dir.join(DEFAULT_OVERLAY).display(),
            manual_command(dir, &[packed_file(Mode::Fast)])
        )),
        Mode::Unified => Some(format!(
            "unified mode needs the packed unified QAT file (cannot be built from the FP32 checkpoint): \
             download it with: {}",
            manual_command(dir, &[packed_file(Mode::Unified)])
        )),
        Mode::W4 => Some(format!(
            "w4 mode needs QAT weights (4-bit round-to-nearest is not supported): pass --w4-artifact <overlay> with \
             the FP32 checkpoint, or download the packed w4 file with: {}",
            manual_command(dir, &[packed_file(Mode::W4)])
        )),
    }
}

/// The error of an overlay (`flag`, `artifact`) that is read with the FP32
/// checkpoint, in a folder `dir` that holds none of it: how to fetch the
/// checkpoint, or to drop the flag for the packed file of mode `instead`.
fn artifact_needs_checkpoint(flag: &str, artifact: &Path, dir: &Path, instead: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{flag} {} applies to the FP32 checkpoint, which {} lacks: drop {flag} to use a packed {instead} file, or \
         download the checkpoint with: {}",
        artifact.display(),
        dir.display(),
        fetch_reference_command(dir)
    )
}

/// Fail unless `dir` holds the FP32 checkpoint the loader reads
/// ([`Model::CHECKPOINT_FILES`]). Without its weights it fails with
/// [`MissingModel`]. With one of the two files and not the other, it says
/// what the folder holds and that [`fetch_reference_command`] fetches both,
/// and then, as [`beyond_checkpoint`] gives it as `beyond`, what the run's
/// mode needs besides: a whole checkpoint alone does not serve it.
fn require_checkpoint(dir: &Path, mode: Option<Mode>, beyond: Option<&str>) -> Result<()> {
    match Model::CHECKPOINT_FILES.map(|name| dir.join(name).is_file()) {
        [true, true] => Ok(()),
        [true, false] => {
            let held = format!(
                "{} holds {} but not its {}",
                dir.display(),
                Model::CHECKPOINT,
                Model::CHECKPOINT_CONFIG,
            );
            let fetch = format!("to fetch both checkpoint files: {}", fetch_reference_command(dir));
            match beyond {
                Some(needs) => bail!("{held}, and {needs}; {fetch}"),
                None => bail!("{held}; {fetch}"),
            }
        }
        [false, _] => Err(MissingModel {
            mode,
            dir: dir.to_path_buf(),
        }
        .into()),
    }
}

/// The error of a request whose folder holds neither the mode's kernel-ready
/// file nor the FP32 checkpoint. Its message names the commands that
/// download them; `focr`, which downloads the published files itself,
/// recognises it to say what it does instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingModel {
    /// The requested mode; `None` when only the FP32 checkpoint serves the
    /// request (a research profile, or `pack`).
    pub mode: Option<Mode>,
    /// The folder that lacks the model.
    pub dir: PathBuf,
}

impl MissingModel {
    /// The message, with `files` as the published files to download:
    /// `no <mode> model in <dir>: ` and the download remedies, the pinned
    /// `hf download` command for `files` ([`manual_command`]) and, when
    /// `checkpoint` says the FP32 checkpoint alone would serve the run, its
    /// command. Without a mode, `no FP32 checkpoint (…) in <dir>` and its
    /// command. `focr`'s lookup passes the files the folder lacks of those
    /// a run reads, and whether the checkpoint serves the run as given
    /// ([`checkpoint_serves`], and no draft head required);
    /// [`Display`](std::fmt::Display) passes all the mode's files and
    /// `checkpoint_serves` without `--allow-rtn`.
    pub(crate) fn advice(&self, files: &[&Published], checkpoint: bool) -> String {
        let dir = self.dir.display();
        let command = fetch_reference_command(&self.dir);
        let Some(mode) = self.mode else {
            return format!(
                "no FP32 checkpoint ({} and {}) in {dir}: download it with {command}",
                Model::CHECKPOINT,
                Model::CHECKPOINT_CONFIG
            );
        };
        let mut message = format!(
            "no {mode} model in {dir}: pass --model-file, or download the packed files: {}",
            manual_command(&self.dir, files)
        );
        if checkpoint {
            message.push_str(&format!("; or download the FP32 checkpoint: {command}"));
        }
        message
    }
}

impl std::fmt::Display for MissingModel {
    /// [`MissingModel::advice`] with every published file a run in the mode
    /// reads ([`files_for`]).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let files = self.mode.map_or_else(Vec::new, files_for);
        let checkpoint = self.mode.is_some_and(|mode| checkpoint_serves(mode, false));
        f.write_str(&self.advice(&files, checkpoint))
    }
}

impl std::error::Error for MissingModel {}

/// The error of a run whose tokenizer folder lacks tokenizer files
/// ([`OcrTokenizer::FILES`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingTokenizer {
    /// The folder the runner reads the tokenizer from.
    pub dir: PathBuf,
    /// The files it lacks.
    pub files: Vec<&'static str>,
}

impl std::fmt::Display for MissingTokenizer {
    /// `<dir> lacks <files>, which recognition reads`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} lacks {}, which recognition reads",
            self.dir.display(),
            self.files.join(" and ")
        )
    }
}

impl std::error::Error for MissingTokenizer {}

impl MissingTokenizer {
    /// The tokenizer files `dir` lacks ([`OcrTokenizer::FILES`]), if any.
    pub(crate) fn lacking(dir: &Path) -> Option<Self> {
        let files: Vec<_> = OcrTokenizer::FILES
            .into_iter()
            .filter(|name| !dir.join(name).is_file())
            .collect();
        (!files.is_empty()).then(|| Self {
            dir: dir.to_path_buf(),
            files,
        })
    }

    /// The message with the command that fetches the files into the folder,
    /// for a run that reads the tokenizer from it and goes no further.
    pub(crate) fn advice(&self) -> anyhow::Error {
        let them = if self.files.len() == 1 { "it" } else { "them" };
        anyhow::anyhow!(
            "{self}; fetch {them} with: {}",
            tokenizer_command(&self.dir, &self.files)
        )
    }
}

/// An error loading one of the files a model folder supplies (the weights
/// in [`load_model`], the tokenizer files, the draft head), marked with the
/// folder it was read from. Its text is the error's own. `focr` finds it
/// in an error ([`anyhow::Error::downcast_ref`]) to say, for a file of the
/// folder its lookup chose, how to read another folder or replace the file,
/// and leaves every other error as it is.
#[derive(Debug)]
pub struct FolderFile {
    /// The folder the file was read from.
    pub dir: PathBuf,
    /// Why it did not load.
    error: anyhow::Error,
}

impl FolderFile {
    /// `error`, from loading a file that `dir` supplies, marked with `dir`.
    pub fn mark(dir: &Path, error: anyhow::Error) -> anyhow::Error {
        Self {
            dir: dir.to_path_buf(),
            error,
        }
        .into()
    }
}

impl std::fmt::Display for FolderFile {
    /// The error's outermost message; its causes follow it as the error's
    /// own sources.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for FolderFile {
    /// The error's causes after its outermost message.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.error.source()
    }
}

/// Check that the folder a runner reads `source`'s tokenizer from
/// ([`WeightsSource::tokenizer_dir`] with `model_dir`) holds every tokenizer
/// file; return that folder.
pub fn check_tokenizer(source: &WeightsSource, model_dir: &Path) -> Result<PathBuf, MissingTokenizer> {
    let dir = source.tokenizer_dir(model_dir);
    match MissingTokenizer::lacking(&dir) {
        None => Ok(dir),
        Some(lacking) => Err(lacking),
    }
}

/// Load the weights a plan names. `verify` checks every tensor digest of a
/// kernel-ready file. Every error names the file it is about, and is a
/// [`FolderFile`] of the folder that holds the weights.
pub fn load_model(plan: &WeightsPlan, verify: bool) -> Result<Model> {
    load_checked(plan, verify, &[], false)
}

/// [`load_model`] under the loader options of `request` for the plan it
/// resolved to ([`resolve_weights`]): `verify`, and for a checkpoint the
/// matrices `keep_fp32` names and `weights_bf16`, as `focr eval` loads it.
pub fn load_requested(request: &ModelRequest<'_>, plan: &WeightsPlan) -> Result<Model> {
    load_checked(plan, request.verify, request.keep_fp32, request.weights_bf16)
}

/// [`load_model`] with the research checkpoint loader's options.
fn load_checked(plan: &WeightsPlan, verify: bool, keep_fp32: &[String], weights_bf16: bool) -> Result<Model> {
    let dir = match &plan.source {
        WeightsSource::Packed { path } => path.parent().unwrap_or(Path::new("")),
        WeightsSource::Checkpoint { dir, .. } => dir,
    };
    load_weights(plan, verify, keep_fp32, weights_bf16).map_err(|error| FolderFile::mark(dir, error))
}

/// [`load_checked`]'s work, its errors unmarked.
fn load_weights(plan: &WeightsPlan, verify: bool, keep_fp32: &[String], weights_bf16: bool) -> Result<Model> {
    match &plan.source {
        WeightsSource::Packed { path } => {
            if Model::is_unified_pack(path).unwrap_or(false) {
                let (model, _) =
                    Model::load_unified_pack(path).with_context(|| format!("loading {}", path.display()))?;
                return Ok(model);
            }
            // The file records its mode's profile; the plan may name another
            // KV cache for the same weights (`ModelRequest::kv_cache`).
            let model = Model::load_packed_checked(path, verify, !plan.allow_unverified_weights)
                .with_context(|| format!("loading {}", path.display()))?;
            ensure!(
                model.profile().weights == plan.profile.weights,
                "{} holds {} weights, not those of the planned {}",
                path.display(),
                model.profile().label(),
                plan.profile.label()
            );
            Ok(model.with_kv_cache(plan.profile.kv))
        }
        WeightsSource::Checkpoint { dir, overlay, .. } => {
            if plan.allow_unverified_weights || plan.profile.weights == Weights::Int4 {
                Model::load_qat_profile(dir, plan.profile, overlay.as_deref(), plan.allow_unverified_weights)
            } else if plan.profile == Profile::REFERENCE && keep_fp32.is_empty() && !weights_bf16 {
                Model::load(dir)
            } else {
                Model::load_profile_bf16(dir, plan.profile, overlay.as_deref(), keep_fp32, weights_bf16)
            }
            .with_context(|| match overlay {
                Some(overlay) => format!(
                    "loading the FP32 checkpoint in {} with the overlay {}",
                    dir.display(),
                    overlay.display()
                ),
                None => format!("loading the FP32 checkpoint in {}", dir.display()),
            })
        }
    }
}

impl Model {
    /// Load `mode` from `dir`: the published packed file when present, else
    /// the FP32 checkpoint (fast mode then needs the GPTQ overlay). Exact mode
    /// uses the split FP32 cache, as `falcon-ocr run` does.
    pub fn load_mode(dir: impl AsRef<Path>, mode: Mode) -> Result<Self> {
        let request = ModelRequest {
            model_dir: dir.as_ref(),
            mode: Some(mode),
            split_exact: true,
            ..ModelRequest::default()
        };
        load_requested(&request, &resolve_weights(&request)?)
    }
}
