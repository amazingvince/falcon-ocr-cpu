//! `falcon-ocr doctor`: the host, the files found in the model directory, the
//! plan for a request, and optionally a load and a bandwidth probe.
use std::{
    borrow::Cow,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_OVERLAY, DRAFT_HEAD_FILE, HostInfo, Mode, ModelFacts, ModelRequest, Resolved, WeightsPlan, draft_head_path,
    load_requested, model_files_dir, reads_default_overlay, resolve_weights, w4_requested_by_flags,
    weights::packed_path,
};
use crate::{
    config::{Drafter, HeadMode, RunnerConfig},
    draft_head::DraftHead,
    model::{Model, WeightsSource},
    quant::Weights,
    tokenizer::OcrTokenizer,
};

/// One file `doctor` looked for, or a set of files its loader reads together
/// (the checkpoint's, the tokenizer's), shown as their first.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStatus {
    /// Checked file path: the first file of a set.
    #[serde(serialize_with = "crate::lossy::path")]
    pub path: PathBuf,
    /// Whether `path` exists as a regular file, and with it every other file
    /// of its set.
    pub present: bool,
    /// File length in bytes when `present` is true: the total of a set.
    pub bytes: Option<u64>,
    /// The files of a set that are not there, by name, beside `path`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lacks: Vec<String>,
}

impl FileStatus {
    /// Inspect `path` on disk without opening or reading its contents.
    fn of(path: PathBuf) -> Self {
        let bytes = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
        Self {
            present: bytes.is_some(),
            bytes,
            path,
            lacks: Vec::new(),
        }
    }

    /// Inspect the files `names` in `dir` that a loader reads together, as
    /// one row: present only when every one is there.
    fn of_set(dir: &Path, names: &[&str]) -> Self {
        let sizes: Vec<_> = names
            .iter()
            .map(|name| (*name, Self::of(dir.join(name)).bytes))
            .collect();
        let lacks: Vec<_> = sizes
            .iter()
            .filter(|(_, bytes)| bytes.is_none())
            .map(|(name, _)| (*name).to_owned())
            .collect();
        Self {
            path: dir.join(names[0]),
            present: lacks.is_empty(),
            bytes: lacks
                .is_empty()
                .then(|| sizes.iter().filter_map(|(_, bytes)| *bytes).sum()),
            lacks,
        }
    }
}

/// The model and tokenizer files inspected by `doctor`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Files {
    /// Explicit `--model-file` path when requested.
    pub model_file: Option<FileStatus>,
    /// The kernel-ready unified QAT file used by default unified mode.
    #[serde(default = "missing_packed_unified")]
    pub packed_unified: FileStatus,
    /// The kernel-ready FP32 file used by exact mode.
    pub packed_exact: FileStatus,
    /// The kernel-ready INT16 file used by near-exact mode.
    pub packed_near_exact: FileStatus,
    /// The kernel-ready INT8 GPTQ file used by fast mode.
    pub packed_fast: FileStatus,
    /// The kernel-ready INT4 QAT file used by experimental w4 mode.
    #[serde(default = "missing_packed_w4")]
    pub packed_w4: FileStatus,
    /// Upstream FP32 checkpoint: `model.safetensors` and its `config.json`
    /// ([`Model::CHECKPOINT_FILES`](crate::Model::CHECKPOINT_FILES)).
    pub checkpoint: FileStatus,
    /// Quantization overlay: the one the plan reads, when the request
    /// resolves; else the explicit `--w8-artifact` or `--w4-artifact`, or
    /// the folder's `w8-gptq.safetensors` when the request would read it
    /// ([`reads_default_overlay`]); none for a request that reads none.
    #[serde(default)]
    pub overlay: Option<FileStatus>,
    /// The tokenizer files ([`OcrTokenizer::FILES`]) in the folder that
    /// serves the active weights, shown as `tokenizer.json`.
    pub tokenizer: FileStatus,
    /// The published speculative draft head beside the model files for the
    /// active mode. Like the packed files, it is a row of the folder's
    /// inventory, shown whether or not the plan drafts from it (`--speculate
    /// 0`, `--drafter ngram`); the plan's own head, when it names another
    /// (`--draft-head`), replaces it.
    #[serde(default = "missing_draft_head")]
    pub draft_head: FileStatus,
}

/// Default `serde` fallback when deserializing older reports without `packed_unified`.
fn missing_packed_unified() -> FileStatus {
    FileStatus::of(PathBuf::from(Mode::Unified.packed_file_name().unwrap_or_default()))
}

/// Default `serde` fallback when deserializing older reports without `packed_w4`.
fn missing_packed_w4() -> FileStatus {
    FileStatus::of(PathBuf::from(Mode::W4.packed_file_name().unwrap_or_default()))
}

/// Default `serde` fallback when deserializing older reports without `draft_head`.
fn missing_draft_head() -> FileStatus {
    FileStatus::of(PathBuf::from(DRAFT_HEAD_FILE))
}

/// `doctor --load`: the tokenizer, the model and the draft head the plan
/// names were loaded and the model's screened head built.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadReport {
    /// Wall-clock milliseconds spent loading weights and building the screened head.
    pub load_ms: f64,
    /// Allocated byte size of the INT8 screened vocabulary head.
    pub screened_head_bytes: usize,
}

/// `doctor --probe`: memory read bandwidth and the decode floor it implies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeReport {
    /// Buffer size streamed per pass in bytes.
    pub bytes: usize,
    /// Worker threads used by the bandwidth probe.
    pub threads: usize,
    /// GB/s of each pass.
    pub gb_per_s: Vec<f64>,
    /// Median read bandwidth across passes in GB/s.
    pub median_gb_per_s: f64,
    /// Milliseconds the plan's per-token weight and head bytes take at the
    /// median bandwidth: no decode step can be faster.
    pub decode_floor_ms: Option<f64>,
}

/// What `doctor` reports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Doctor {
    /// Detected CPU topology and SIMD capabilities.
    pub host: HostInfo,
    /// Status of candidate model, overlay, tokenizer, and draft-head files.
    pub files: Files,
    /// The plan for the request, when its weights were found.
    pub plan: Option<Resolved>,
    /// Why there is no plan, or what the plan could not read (an overlay
    /// whose header is unreadable: its exception columns are not counted).
    pub error: Option<String>,
    /// Optional model-load timing report (`--load`).
    pub load: Option<LoadReport>,
    /// Optional memory-bandwidth probe report (`--probe`).
    pub probe: Option<ProbeReport>,
}

/// What `auto` would do for `request` and `config` on this host, without
/// reading tensors or the tokenizer unless `load`, which loads them (with
/// the tensor digests checked when `request.verify`) and the draft head
/// `config` drafts from as a run does; `probe` measures memory
/// bandwidth (up to 512 MiB capped to a quarter of available RAM, five
/// passes). A `config` that does not validate, or that the weights'
/// profile cannot take (a cache layout, a weight layout, `kv-layers` or a
/// QAT overlay's own cache policy), has no plan: the report's `error` says
/// why, and nothing loads.
pub fn doctor(request: &ModelRequest<'_>, config: &RunnerConfig, load: bool, probe: bool) -> Result<Doctor> {
    report(
        request,
        config,
        config.validate().err().map(|e| format!("{e:#}")),
        None,
        load,
        probe,
    )
}

/// Report a lookup result without resolving its weights again. Weight and
/// overlay metadata still supply the model facts for requests with a plan.
pub(crate) fn doctor_with_weights(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    weights: Option<&WeightsPlan>,
    refusal: Option<&anyhow::Error>,
    load: bool,
    probe: bool,
) -> Result<Doctor> {
    let refusal = refusal
        .map(|error| format!("{error:#}"))
        .or_else(|| config.validate().err().map(|error| format!("{error:#}")));
    report(request, config, refusal, weights, load, probe)
}

/// The report of a request that is refused for `refusal`, which the caller
/// found without the weights (a request the runner refuses before it looks
/// for a model, a folder that serves none, a missing draft head): no plan,
/// the refusal as the reason, nothing loaded, and nothing that derives from
/// a plan (the decode floor of `probe`, the files the plan would read). What
/// does not depend on one stays: the host, the files found in the folder and
/// the memory bandwidth.
pub fn doctor_refused(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    refusal: &anyhow::Error,
    probe: bool,
) -> Result<Doctor> {
    report(request, config, Some(format!("{refusal:#}")), None, false, probe)
}

/// The files `doctor` looks for in the folder of `request`, before any plan
/// replaces the rows the plan names.
fn files_of(request: &ModelRequest<'_>, weights: Option<&WeightsPlan>) -> Files {
    let dir = request.model_dir;
    let files_dir = model_files_dir(request);
    let w4 = weights.map_or_else(
        || w4_requested_by_flags(request),
        |plan| plan.profile.weights == Weights::Int4,
    );
    Files {
        model_file: request.model_file.map(|p| FileStatus::of(p.to_path_buf())),
        packed_unified: FileStatus::of(packed_path(dir, Mode::Unified)),
        packed_exact: FileStatus::of(packed_path(dir, Mode::Exact)),
        packed_near_exact: FileStatus::of(packed_path(dir, Mode::NearExact)),
        packed_fast: FileStatus::of(packed_path(dir, Mode::Fast)),
        packed_w4: FileStatus::of(packed_path(dir, Mode::W4)),
        checkpoint: FileStatus::of_set(dir, &Model::CHECKPOINT_FILES),
        // Replaced by the plan's own once the request resolves.
        overlay: request
            .w4_artifact
            .or(request.w8_artifact)
            .map(Path::to_path_buf)
            .or_else(|| {
                let overlay = dir.join(DEFAULT_OVERLAY);
                (overlay.is_file() && reads_default_overlay(request)).then_some(overlay)
            })
            .map(FileStatus::of),
        tokenizer: FileStatus::of_set(&files_dir, &OcrTokenizer::FILES),
        // An inventory row, as the packed files above are: the folder's head
        // is listed whether or not the plan drafts from it, so that a folder
        // without one shows it missing before `--drafter head` asks.
        draft_head: FileStatus::of(draft_head_path(&files_dir, w4)),
    }
}

/// The memory-bandwidth probe: it depends on the host and `threads`, not on
/// the request, so a refused request has it. `plan` gives the decode floor
/// (the plan's per-token bytes at the median bandwidth).
fn probe_memory(host: &HostInfo, threads: usize, plan: Option<&Resolved>) -> Result<ProbeReport> {
    const MIN_PROBE_BYTES: u64 = 16 << 20;
    const MAX_PROBE_BYTES: u64 = 512 << 20;
    let bytes = crate::cpu::available_memory_bytes().map_or(MAX_PROBE_BYTES, |avail| {
        (avail / 4).clamp(MIN_PROBE_BYTES, MAX_PROBE_BYTES)
    }) as usize;
    let threads = host.physical_cores.min(host.pool_threads(threads)).max(1);
    let gb_per_s = crate::cpu::read_bandwidth_gb_s(bytes, threads, 5)?;
    let median_gb_per_s = crate::median::median(&gb_per_s);
    Ok(ProbeReport {
        bytes,
        threads,
        decode_floor_ms: plan
            .map(|p| (p.bytes.weights_per_token + p.bytes.head_per_token) as f64 / (median_gb_per_s * 1e9) * 1e3),
        gb_per_s,
        median_gb_per_s,
    })
}

/// The report of [`doctor`] and [`doctor_refused`]: a `refusal` comes first
/// and is the report's reason, before the weights are looked at, so that
/// nothing else computed from a plan can contradict it.
fn report(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    refusal: Option<String>,
    weights: Option<&WeightsPlan>,
    load: bool,
    probe: bool,
) -> Result<Doctor> {
    let host = HostInfo::detect().clone();
    let dir = request.model_dir;
    let prepared = weights;
    let weights = refusal.is_none().then(|| match prepared {
        Some(plan) => Ok(Cow::Borrowed(plan)),
        None => resolve_weights(request).map(Cow::Owned),
    });
    let resolved = weights.as_ref().and_then(|plan| plan.as_ref().ok()).map(Cow::as_ref);
    let mut files = files_of(request, resolved.or(prepared));
    let (mut plan, mut load_report) = (None, None);
    let error = match weights {
        // A run refuses its configuration before it looks for weights.
        None => refusal,
        Some(weights) => 'resolve: {
            // A header or config.json that does not read is reported, not
            // fatal.
            let resolved = weights.and_then(|weights| {
                ModelFacts::from_plan_with_overlay_error(&weights)
                    .map(|(facts, error)| (weights, (facts.keeping_fp32(request.keep_fp32), error)))
            });
            let (weights, (facts, overlay_error)) = match resolved {
                Ok(resolved) => resolved,
                Err(error) => break 'resolve Some(format!("{error:#}")),
            };
            let tokenizer_dir = weights.source.tokenizer_dir(dir);
            files.tokenizer = FileStatus::of_set(&tokenizer_dir, &OcrTokenizer::FILES);
            files.overlay = match &weights.source {
                WeightsSource::Checkpoint {
                    overlay: Some(overlay), ..
                } => Some(FileStatus::of(overlay.clone())),
                _ => None,
            };
            // The files above are the request's, and a request that the
            // weights refuse (the overlay's cache policy, a layout its
            // profile cannot take) has no plan to show beside them.
            let mut config = config.clone();
            if let Some(refused) = config
                .tuning
                .apply_qat_overlay(facts.qat_overlay, facts.profile.kv)
                .and_then(|()| config.check_layouts(facts.profile, facts.config.n_layers))
                .err()
            {
                break 'resolve Some(format!("{refused:#}"));
            }
            let resolved = Resolved::new(&host, &config, &facts, &tokenizer_dir);
            // The head the plan drafts from, as the overlay row takes the
            // plan's own: --draft-head names a file other than the default.
            if let Some(head) = &resolved.draft_head {
                files.draft_head = FileStatus::of(head.clone());
            }
            plan = Some(resolved);
            if load {
                // A run loads the tokenizer too: a file of it that does not
                // load fails here as it would there. It is not timed.
                OcrTokenizer::load(&tokenizer_dir)?;
                let started = Instant::now();
                let model = load_requested(request, &weights)?;
                if config.head == HeadMode::Screened {
                    model.prepare_screened_head()?;
                }
                load_report = Some(LoadReport {
                    load_ms: started.elapsed().as_secs_f64() * 1000.0,
                    screened_head_bytes: model.screened_head_bytes(),
                });
                // And the draft head the plan names, after the weights it
                // must match; it is not timed either.
                if let (Some(path), Drafter::Head | Drafter::Both) = (&config.draft_head, config.drafter)
                    && !Model::is_unified_pack(path).unwrap_or(false)
                {
                    DraftHead::load(path)?.check_model(&model.config)?;
                }
                plan = Some(Resolved::new(&host, &config, &model.facts(), &tokenizer_dir));
            }
            overlay_error.map(|e| {
                format!(
                    "{} overlay header: {e:#}",
                    if request.w4_artifact.is_some() { "W4" } else { "W8" }
                )
            })
        }
    };
    let probe = probe
        .then(|| probe_memory(&host, config.threads, plan.as_ref()))
        .transpose()?;
    Ok(Doctor {
        host,
        files,
        plan,
        error,
        load: load_report,
        probe,
    })
}

impl std::fmt::Display for Doctor {
    /// The text form (`doctor`, or `eval doctor --text`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let h = &self.host;
        writeln!(
            f,
            "host: {} {}, {} logical / {} physical cores{}{}; {}",
            h.os,
            h.arch,
            h.logical_cpus,
            h.physical_cores,
            if h.smt { " (SMT)" } else { "" },
            h.performance_cores
                .map_or(String::new(), |p| format!(", {p} performance cores")),
            h.features.names().join(" ")
        )?;
        let files = [
            ("model file", self.files.model_file.as_ref()),
            ("packed unified", Some(&self.files.packed_unified)),
            ("packed exact", Some(&self.files.packed_exact)),
            ("packed near-exact", Some(&self.files.packed_near_exact)),
            ("packed fast", Some(&self.files.packed_fast)),
            ("packed w4", Some(&self.files.packed_w4)),
            ("checkpoint", Some(&self.files.checkpoint)),
            ("overlay", self.files.overlay.as_ref()),
            ("tokenizer", Some(&self.files.tokenizer)),
            ("draft head", Some(&self.files.draft_head)),
        ];
        for (name, file) in files.into_iter().filter_map(|(n, f)| f.map(|f| (n, f))) {
            let size = match (file.bytes, file.lacks.as_slice()) {
                (Some(b), _) => format!("({:.0} MB)", b as f64 / 1e6),
                (None, []) => "(missing)".to_owned(),
                (None, lacks) => format!("(missing {})", lacks.join(" and ")),
            };
            writeln!(f, "file: {name:18} {} {size}", file.path.display())?;
        }
        match (&self.plan, &self.error) {
            (Some(plan), error) => {
                writeln!(f, "plan: {plan}")?;
                if let Some(error) = error {
                    writeln!(f, "warning: {error}")?;
                }
            }
            (None, Some(error)) => writeln!(f, "plan: none ({error})")?,
            (None, None) => {}
        }
        if let Some(load) = &self.load {
            writeln!(
                f,
                "load: {:.0} ms, screened head {:.0} MB",
                load.load_ms,
                load.screened_head_bytes as f64 / 1e6
            )?;
        }
        if let Some(probe) = &self.probe {
            writeln!(
                f,
                "probe: {} MB x{} on {} threads: {:.1} GB/s median{}",
                probe.bytes >> 20,
                probe.gb_per_s.len(),
                probe.threads,
                probe.median_gb_per_s,
                probe
                    .decode_floor_ms
                    .map_or(String::new(), |ms| format!("; decode floor {ms:.2} ms/token"))
            )?;
        }
        Ok(())
    }
}
