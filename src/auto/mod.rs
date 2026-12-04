//! Automatic configuration: what this host can run, where the weights come
//! from, and the plan a [`crate::Runner`] executes. The CLI, the library and
//! the eval binary all resolve through here, so defaults cannot drift, and
//! `doctor` and every result report the same [`Resolved`] plan.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    config::{DecodeThreads, Drafter, ExpMode, HeadMode, ModelConfig, RunnerConfig, Speculation, Tuning},
    kernels::PrefillPlan,
    model::{Model, WeightsSource},
    quant::{Kv, Profile, Weights},
};

/// What the runner optimizes for. `near-exact` is the default: 16-bit body
/// weights and a 16-bit KV cache changed 1 token in 24,262 against FP32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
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
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(request.model_dir)
        .to_path_buf()
}

/// Whether `request` targets 4-bit QAT weights (`--mode w4`, `--w4-artifact`,
/// a 4-bit research profile, or a packed W4 model file).
pub fn request_uses_w4(request: &ModelRequest<'_>) -> bool {
    request.mode == Some(Mode::W4)
        || request.w4_artifact.is_some()
        || request.profile.is_some_and(|p| p.weights == Weights::Int4)
        || request
            .model_file
            .is_some_and(|path| Model::packed_profile(path).is_ok_and(|p| p.weights == Weights::Int4))
}

/// Default published draft head in `dir`: [`DRAFT_HEAD_W4_FILE`] when `w4` is
/// true, else [`DRAFT_HEAD_FILE`], without falling back across modes.
pub fn default_draft_head_path(dir: &Path, w4: bool) -> Option<PathBuf> {
    let path = dir.join(if w4 { DRAFT_HEAD_W4_FILE } else { DRAFT_HEAD_FILE });
    path.is_file().then_some(path)
}

/// `config` drafting with the mode's published draft head ([`DRAFT_HEAD_W4_FILE`]
/// for [`Mode::W4`], [`DRAFT_HEAD_FILE`] otherwise) when `dir` holds it,
/// speculation is on and the caller chose no drafter (`!explicit`).
pub fn with_default_draft_head(config: RunnerConfig, dir: &Path, mode: Option<Mode>, explicit: bool) -> RunnerConfig {
    if explicit || config.speculation.is_none() || config.draft_head.is_some() {
        return config;
    }
    let Some(path) = default_draft_head_path(dir, mode == Some(Mode::W4)) else {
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
            Self::Exact => "exact",
            Self::NearExact => "near-exact",
            Self::Fast => "fast",
            Self::W4 => "w4",
        }
    }
    /// The weight/cache profile: `split_exact` picks the split FP32 cache for
    /// exact single-page runs (bitwise equal to the compact reference cache,
    /// about 7% faster decode).
    pub fn profile(self, split_exact: bool) -> Profile {
        match self {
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
    /// File name of the published kernel-ready model file for this mode.
    pub fn packed_file_name(self) -> Option<&'static str> {
        match self {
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

/// CPU instruction sets the kernels dispatch on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    #[serde(default)]
    pub avx512vl: bool,
    pub avx512bw: bool,
    #[serde(default)]
    pub avx512vnni: bool,
    pub avx512bf16: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub bf16: bool,
}

impl CpuFeatures {
    /// Names of the features present, for reports.
    pub fn names(&self) -> Vec<&'static str> {
        let all = [
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
            ("avx512f", self.avx512f),
            ("avx512vl", self.avx512vl),
            ("avx512bw", self.avx512bw),
            ("avx512vnni", self.avx512vnni),
            ("avx512bf16", self.avx512bf16),
            ("neon", self.neon),
            ("dotprod", self.dotprod),
            ("i8mm", self.i8mm),
            ("bf16", self.bf16),
        ];
        all.into_iter().filter(|&(_, on)| on).map(|(name, _)| name).collect()
    }
    /// The running CPU's features.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                f16c: std::is_x86_feature_detected!("f16c"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512vl: std::is_x86_feature_detected!("avx512vl"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
                avx512bf16: std::is_x86_feature_detected!("avx512bf16"),
                ..Self::default()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: true,
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                bf16: std::arch::is_aarch64_feature_detected!("bf16"),
                ..Self::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::default()
        }
    }
}

/// The host as the runner sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    pub os: String,
    pub arch: String,
    pub logical_cpus: usize,
    pub physical_cores: usize,
    /// More logical CPUs than physical cores (SMT).
    pub smt: bool,
    /// Performance cores on a hybrid CPU (`None` when all cores are alike or
    /// the OS does not say).
    pub performance_cores: Option<usize>,
    pub features: CpuFeatures,
}

impl HostInfo {
    /// The running host, detected once.
    pub fn detect() -> &'static HostInfo {
        static HOST: std::sync::OnceLock<HostInfo> = std::sync::OnceLock::new();
        HOST.get_or_init(|| {
            let logical_cpus = crate::cpu::logical_cpus();
            let physical_cores = crate::cpu::physical_cores();
            HostInfo {
                os: std::env::consts::OS.to_owned(),
                arch: std::env::consts::ARCH.to_owned(),
                logical_cpus,
                physical_cores,
                smt: logical_cpus > physical_cores,
                performance_cores: crate::cpu::performance_cores(),
                features: CpuFeatures::detect(),
            }
        })
    }
}

/// Choose a host-aware continuous-batch size (`1..=8`) for `--batch-size auto`
/// and `--adaptive` from CPU topology, SIMD width, active model mode,
/// speculation, available physical RAM, and optional input page count.
///
/// Small CPUs (<= 3 effective cores) or RAM-constrained hosts fall back to `1`
/// or `2` instead of thrashing L3 cache or swapping; mid-range 6-11 core hosts
/// use `2..=3`; workstation 12-23 core hosts use `4` for W4/Fast; and 24+ core
/// servers cap at `4` when speculating (preserving draft slots within the
/// 8-row joint tree ceiling) or `6` when speculation is disabled.
pub fn recommend_batch_size(
    host: &HostInfo,
    threads: usize,
    mode: Option<Mode>,
    speculating: bool,
    available_ram_bytes: Option<u64>,
    pages: Option<usize>,
) -> usize {
    let eff_threads = if threads == 0 { host.logical_cpus } else { threads };
    let eff_cores = host
        .performance_cores
        .unwrap_or(host.physical_cores)
        .min(eff_threads)
        .max(1);
    let fast_simd = host.features.avx512f || host.features.neon;
    let light_model = matches!(mode, Some(Mode::W4 | Mode::Fast));

    let by_cores: usize = match eff_cores {
        0..=3 => 1,
        4..=5 => {
            if light_model {
                2
            } else {
                1
            }
        }
        6..=7 => {
            if light_model && fast_simd {
                3
            } else {
                2
            }
        }
        8..=11 => {
            if light_model {
                3
            } else {
                2
            }
        }
        12..=23 => match mode {
            Some(Mode::W4 | Mode::Fast) => 4,
            Some(Mode::NearExact) => 3,
            _ => 2,
        },
        _ => match mode {
            // Joint draft-tree verification shares MAX_ROWS = 8 across active pages:
            // cap speculative runs at 4 so every page averages at least 1 draft slot,
            // while non-speculative runs (--speculate 0) can scale up to 6.
            Some(Mode::W4 | Mode::Fast) if speculating => 4,
            Some(Mode::W4 | Mode::Fast) => 6,
            Some(Mode::NearExact) => 4,
            _ => 3,
        },
    };

    // Approximate resident base + per-active-row KV/workspace bytes.
    const MIB: u64 = 1024 * 1024;
    let (base_bytes, per_row_bytes): (u64, u64) = match mode {
        Some(Mode::W4) => (1100 * MIB, 160 * MIB),
        Some(Mode::Fast) => (1250 * MIB, 280 * MIB),
        Some(Mode::NearExact) => (1550 * MIB, 520 * MIB),
        Some(Mode::Exact) | None => (2200 * MIB, 960 * MIB),
    };
    let by_ram: usize = match available_ram_bytes {
        Some(avail) => {
            // Leave at least 20% headroom (minimum 512 MiB) so the OS never swaps.
            let headroom = (avail / 5).max(512 * MIB);
            let usable = avail.saturating_sub(headroom);
            if usable <= base_bytes + per_row_bytes {
                1
            } else {
                ((usable - base_bytes) / per_row_bytes).clamp(1, 8) as usize
            }
        }
        None => 8,
    };

    let by_pages = pages.unwrap_or(8).max(1);
    by_cores.min(by_ram).min(by_pages).clamp(1, 8)
}

/// Which weights a run loads: the source, and the mode and profile it yields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightsPlan {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_unverified_weights: bool,
    pub source: WeightsSource,
    /// `None` for a research profile (`ModelRequest::profile`, or a
    /// `ModelRequest::kv_cache` other than the mode's).
    pub mode: Option<Mode>,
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
    /// `None` means near-exact.
    pub mode: Option<Mode>,
    /// An explicit W8 overlay for fast mode, applied to the checkpoint (a
    /// packed fast file in `model_dir` is then not used).
    pub w8_artifact: Option<&'a Path>,
    /// Let fast mode quantize round-to-nearest at load when no overlay exists
    /// (about three times the changed tokens of GPTQ).
    pub allow_rtn: bool,
    /// Product exact mode uses the split FP32 cache for single pages with
    /// compact layout and unpacked weights, including kernel-ready files.
    pub split_exact: bool,
    /// Skip the packed files and read the checkpoint (`pack` writes them).
    pub from_checkpoint: bool,
    /// Research: load this profile from the checkpoint whatever the mode
    /// (8-bit profiles take the overlay when present, else round-to-nearest).
    /// With `model_file` it must name the file's weights (`kv_cache` picks the
    /// cache).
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
}

impl Default for ModelRequest<'_> {
    /// Near-exact from `artifacts/model`, the reference cache for exact.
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
        }
    }
}

/// Decide where the weights come from. Without `model_file`: the published
/// packed file for the mode in `model_dir`, then the FP32 checkpoint (fast
/// mode also needs the GPTQ overlay unless `allow_rtn`). An explicit
/// `w8_artifact` always reads the checkpoint, so the overlay asked for is
/// the one used. `kv_cache` then replaces the KV half of the profile.
pub fn resolve_weights(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    let plan = recorded_plan(request)?;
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
        if !dir.join("model.safetensors").is_file() {
            bail!(
                "--w4-artifact {} applies to the FP32 checkpoint, which {} lacks: download it with \
                 python scripts/fetch_reference.py --output {}, or drop --w4-artifact to use a packed w4 file",
                path.display(),
                dir.display(),
                dir.display()
            );
        }
        ensure!(path.is_file(), "W4 overlay missing: {}", path.display());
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
        if let Some(requested) = request.profile {
            ensure!(
                requested.weights == profile.weights,
                "{} holds {} weights, not those of {}",
                path.display(),
                profile.label(),
                requested.label()
            );
        }
        let mode = Mode::of_profile(profile);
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
            !(mode == Some(Mode::W4) && request.allow_rtn),
            "--allow-rtn applies to --mode fast; w4 mode requires QAT weights"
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
        ensure!(
            profile.weights != Weights::Int4,
            "4-bit profile {} requires QAT weights: pass --model-file <packed-w4> or --w4-artifact <overlay>",
            profile.label()
        );
        if let Some(requested) = request.mode {
            ensure!(
                Mode::of_profile(profile) == Some(requested),
                "profile {} is not the {requested} mode's",
                profile.label()
            );
        }
        require_checkpoint(dir, None)?;
        let eight_bit = profile.quantizes_body() && profile.weight_bits() == 8;
        let overlay = if eight_bit {
            request
                .w8_artifact
                .map(Path::to_path_buf)
                .or_else(|| Some(dir.join(DEFAULT_OVERLAY)).filter(|p| p.is_file()))
        } else {
            ensure!(request.w8_artifact.is_none(), "--w8-artifact applies to 8-bit profiles");
            None
        };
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
    let mode = request.mode.unwrap_or(Mode::NearExact);
    ensure!(
        request.w8_artifact.is_none() || mode == Mode::Fast,
        "--w8-artifact applies to --mode fast"
    );
    ensure!(
        !(mode == Mode::W4 && request.allow_rtn),
        "--allow-rtn applies to --mode fast; w4 mode requires QAT weights (falcon-ocr-v1.5-int4-qat-g32.safetensors or --w4-artifact)"
    );
    if let Some(name) = mode.packed_file_name()
        && !request.from_checkpoint
        && request.w8_artifact.is_none()
    {
        let packed = dir.join(name);
        if packed.is_file() {
            let profile = Model::packed_profile(&packed)?;
            ensure!(
                Mode::of_profile(profile) == Some(mode),
                "{} holds the {} profile, not a {mode} model",
                packed.display(),
                profile.label(),
            );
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
    if let Some(overlay) = request.w8_artifact
        && !dir.join("model.safetensors").is_file()
    {
        bail!(
            "--w8-artifact {} applies to the FP32 checkpoint, which {} lacks: download it with \
             python scripts/fetch_reference.py --output {}, or drop --w8-artifact to use a packed fast file",
            overlay.display(),
            dir.display(),
            dir.display()
        );
    }
    require_checkpoint(dir, Some(mode))?;
    let profile = mode.profile(request.split_exact);
    let mut overlay = None;
    if mode == Mode::Fast {
        overlay = request
            .w8_artifact
            .map(Path::to_path_buf)
            .or_else(|| Some(dir.join(DEFAULT_OVERLAY)).filter(|p| p.is_file()));
        ensure!(
            overlay.is_some() || request.allow_rtn,
            "fast mode needs the GPTQ overlay {} (round-to-nearest quantization triples the changed tokens): \
             download falcon-ocr-v1.5-int8-gptq-g64.safetensors from BEE-spoke-data/falcon-ocr-v1.5-cpu into the model \
             directory, build the overlay with tools/make_gptq_overlay.sh, or pass --allow-rtn",
            dir.join(DEFAULT_OVERLAY).display()
        );
    }
    if mode == Mode::W4 {
        bail!(
            "w4 mode needs QAT weights (4-bit round-to-nearest is not supported): download \
             falcon-ocr-v1.5-int4-qat-g32.safetensors from BEE-spoke-data/falcon-ocr-v1.5-cpu into {}, \
             or pass --w4-artifact <overlay> with the FP32 checkpoint",
            dir.display()
        );
    }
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

/// Fail with the download remedies when `dir` holds no FP32 checkpoint.
fn require_checkpoint(dir: &Path, mode: Option<Mode>) -> Result<()> {
    if dir.join("model.safetensors").is_file() {
        return Ok(());
    }
    let mut remedies = vec![format!(
        "download the FP32 checkpoint: python scripts/fetch_reference.py --output {}",
        dir.display()
    )];
    if let Some(name) = mode.and_then(Mode::packed_file_name) {
        remedies.insert(
            0,
            format!(
                "download the packed file: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu {name} \
                 --local-dir {} (or pass --model-file)",
                dir.display()
            ),
        );
    }
    bail!(
        "no {} model in {}: {}",
        mode.map_or("checkpoint".to_owned(), |m| m.label().to_owned()),
        dir.display(),
        remedies.join("; or ")
    )
}

/// Load the weights a plan names. `verify` checks every tensor digest of a
/// kernel-ready file.
pub fn load_model(plan: &WeightsPlan, verify: bool) -> Result<Model> {
    match &plan.source {
        WeightsSource::Packed { path } => {
            // The file records its mode's profile; the plan may name another
            // KV cache for the same weights (`ModelRequest::kv_cache`).
            let model = Model::load_packed_checked(path, verify, !plan.allow_unverified_weights)?;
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
            } else if plan.profile == Profile::REFERENCE {
                Model::load(dir)
            } else {
                Model::load_profile(dir, plan.profile, overlay.as_deref())
            }
        }
    }
}

impl Model {
    /// Load `mode` from `dir`: the published packed file when present, else
    /// the FP32 checkpoint (fast mode then needs the GPTQ overlay). Exact mode
    /// uses the split FP32 cache, as `falcon-ocr run` does.
    pub fn load_mode(dir: impl AsRef<Path>, mode: Mode) -> Result<Self> {
        let plan = resolve_weights(&ModelRequest {
            model_dir: dir.as_ref(),
            mode: Some(mode),
            split_exact: true,
            ..ModelRequest::default()
        })?;
        load_model(&plan, false)
    }
}

/// What [`Resolved`] needs to know about a model, from the loaded model or
/// from a plan alone (headers only).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelFacts {
    pub source: WeightsSource,
    pub profile: Profile,
    pub config: ModelConfig,
    /// `Model::body_bits`: the profile's width for a plan with a uniform body.
    pub body_bits: Option<u32>,
    #[serde(default)]
    pub qat_overlay: Option<crate::model::QatOverlayFacts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unverified_weights: bool,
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

    fn from_plan_with_overlay_error(plan: &WeightsPlan) -> Result<(Self, Option<anyhow::Error>)> {
        let mut qat_overlay = None;
        let mut output_bf16 = false;
        let (config, weights_sha256, overlay_sha256, overlay_facts) = match &plan.source {
            WeightsSource::Packed { path } => {
                let packed = crate::model::packed_facts(path)?;
                qat_overlay = packed.qat_overlay;
                output_bf16 = packed.output_bf16;
                (
                    packed.config,
                    packed.weights_sha256,
                    packed.overlay_sha256,
                    Ok(Some((packed.exception_bytes, packed.groups_of_32, false))),
                )
            }
            WeightsSource::Checkpoint { dir, overlay, .. } => {
                let path = dir.join("config.json");
                let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                let config: ModelConfig = serde_json::from_slice(&bytes)?;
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
            unverified_weights: plan.allow_unverified_weights,
            overlay_sha256,
            exception_bytes,
            i16_misfit,
            output_bf16,
        };
        Ok((facts, overlay_error))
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
    pub prefill: usize,
    pub decode: DecodePlan,
}

/// A fixed decode team or the candidates measured before selecting one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodePlan {
    Fixed(usize),
    /// Candidate team sizes the tuner times, and the one it starts on; and
    /// the size held in reserve for `--pipeline`, which becomes a candidate
    /// when the pipeline's limit to half of the threads excludes every one.
    Auto {
        candidates: Vec<usize>,
        start: usize,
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
    /// `None` for a research profile (the eval binary's, or one
    /// `falcon-ocr --kv-cache` makes).
    pub mode: Option<Mode>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub experimental: bool,
    pub profile: Profile,
    pub weights: WeightsSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unverified_weights: bool,
    pub overlay_sha256: Option<String>,
    pub tokenizer_dir: PathBuf,
    /// Instruction set of the decode GEMV and attention kernels.
    pub decode_isa: String,
    /// Whether speculation's verification rows over a split cache run the
    /// AVX-512 kernels (`kernels::wide_rows`), bitwise those of
    /// `decode_isa`'s.
    #[serde(default)]
    pub wide_rows: bool,
    pub prefill: PrefillPlan,
    /// Prefill of a fast run's near-exact escalation, resolved with a
    /// uniform 16-bit body and this run's configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_prefill: Option<PrefillPlan>,
    pub exp: ExpMode,
    pub head: HeadMode,
    pub speculation: Option<Speculation>,
    /// The draft source, and the draft head file when it drafts.
    #[serde(default)]
    pub drafter: Drafter,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_head: Option<PathBuf>,
    pub document_drafts: bool,
    pub repetition_stop: bool,
    /// The repetition stop also ends counting loops (`repetition`'s
    /// counting rule): whenever the stop is on. Plans written before the
    /// field existed read as false, so a `--resume` with the stop on warns
    /// about their records.
    #[serde(default)]
    pub repetition_counting: bool,
    pub threads: ThreadPlan,
    /// KV cache record format after the prefix is sealed.
    pub kv_cache: String,
    pub bytes: ByteBudget,
    pub image_decoder: String,
    pub tuning: Tuning,
}

impl Resolved {
    /// The plan for `config` on `host` for a model with `facts`. `config`
    /// must be valid ([`RunnerConfig::validate`]).
    pub fn new(host: &HostInfo, config: &RunnerConfig, facts: &ModelFacts, tokenizer_dir: &Path) -> Self {
        let profile = facts.profile;
        let simd = config.backend.simd();
        let threads = if config.threads == 0 {
            host.logical_cpus
        } else {
            config.threads
        };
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
        let mode = Mode::of_profile(profile);
        Self {
            mode,
            experimental: mode == Some(Mode::W4),
            profile,
            weights: facts.source.clone(),
            weights_sha256: facts.weights_sha256.clone(),
            unverified_weights: facts.unverified_weights,
            overlay_sha256: facts.overlay_sha256.clone(),
            tokenizer_dir: tokenizer_dir.to_path_buf(),
            decode_isa: format!("{:?}", simd.resolved()).to_lowercase(),
            wide_rows: profile.kv != Kv::Compact && crate::kernels::wide_rows(simd),
            prefill: crate::kernels::prefill_plan(facts.body_bits, facts.i16_misfit, simd, &config.tuning),
            escalation_prefill: matches!(Mode::of_profile(profile), Some(Mode::Fast | Mode::W4))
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
                    // per position and KV group.
                    let layers = config.tuning.kv_q8_layers.count_ones() as usize;
                    budget.kv_per_position -= facts.config.n_kv_heads * (96 + 64) * layers;
                }
                ByteBudget {
                    weights_per_token: budget.weights_per_token.saturating_add(facts.exception_bytes),
                    ..budget
                }
            },
            image_decoder: if cfg!(feature = "turbojpeg") {
                "libjpeg-turbo (Pillow-exact)"
            } else {
                "image-rs (not Pillow-exact)"
            }
            .to_owned(),
            tuning: config.tuning,
        }
    }
}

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

/// Bytes a decode step streams for this model and profile.
fn byte_budget(c: &ModelConfig, profile: Profile, head: HeadMode, output_bf16: bool) -> ByteBudget {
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

impl std::fmt::Display for Resolved {
    /// One line for the terminal (the JSON form is `serde`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
        let mode_label = match self.mode {
            Some(Mode::W4) => "w4 [experimental]",
            Some(mode) => mode.label(),
            None => "research",
        };
        let unverified = if self.unverified_weights { " [unverified]" } else { "" };
        write!(
            f,
            "mode {mode_label} ({}) | weights {weights}{unverified} | prefill {} threads, projections {}, attention {} | decode {decode} \
             threads, {} kernels{}, kv {}{q8_layers} | head {:?} | speculation {speculation} | repetition stop {} | \
             exp {:?}",
            self.profile.label(),
            self.threads.prefill,
            self.prefill.projection,
            self.prefill.attention,
            self.decode_isa,
            if self.wide_rows { " (avx512 decode)" } else { "" },
            self.kv_cache,
            self.head,
            if self.repetition_stop { "on" } else { "off" },
            self.exp,
        )
    }
}

mod doctor;
#[cfg(test)]
mod tests;

pub use doctor::{Doctor, FileStatus, Files, LoadReport, ProbeReport, doctor};
