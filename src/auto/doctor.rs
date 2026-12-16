//! `falcon-ocr doctor`: the host, the files found in the model directory, the
//! plan for a request, and optionally a load and a bandwidth probe.
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_OVERLAY, DRAFT_HEAD_FILE, HostInfo, Mode, ModelFacts, ModelRequest, Resolved, draft_head_path,
    load_requested, model_files_dir, reads_default_overlay, request_uses_w4, resolve_weights,
};
use crate::{
    config::{Drafter, HeadMode, RunnerConfig},
    draft_head::DraftHead,
    tokenizer::OcrTokenizer,
};

/// One file `doctor` looked for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStatus {
    /// Checked file path.
    #[serde(serialize_with = "crate::lossy::path")]
    pub path: PathBuf,
    /// Whether `path` exists as a regular file.
    pub present: bool,
    /// File length in bytes when `present` is true.
    pub bytes: Option<u64>,
}

impl FileStatus {
    /// Inspect `path` on disk without opening or reading its contents.
    fn of(path: PathBuf) -> Self {
        let bytes = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
        Self {
            present: bytes.is_some(),
            bytes,
            path,
        }
    }
}

/// The model and tokenizer files inspected by `doctor`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Files {
    /// Explicit `--model-file` path when requested.
    pub model_file: Option<FileStatus>,
    /// The kernel-ready FP32 file used by exact mode.
    pub packed_exact: FileStatus,
    /// The kernel-ready INT16 file used by near-exact mode.
    pub packed_near_exact: FileStatus,
    /// The kernel-ready INT8 GPTQ file used by fast mode.
    pub packed_fast: FileStatus,
    /// The kernel-ready INT4 QAT file used by experimental w4 mode.
    #[serde(default = "missing_packed_w4")]
    pub packed_w4: FileStatus,
    /// Upstream FP32 `model.safetensors` checkpoint.
    pub checkpoint: FileStatus,
    /// Quantization overlay: the explicit `--w8-artifact` or `--w4-artifact`,
    /// or the folder's `w8-gptq.safetensors` when the request reads it
    /// ([`reads_default_overlay`]); none for a request that cannot use one.
    #[serde(default)]
    pub overlay: Option<FileStatus>,
    /// `tokenizer.json` resolved for the active weights.
    pub tokenizer: FileStatus,
    /// Published speculative draft head resolved for the active mode.
    #[serde(default = "missing_draft_head")]
    pub draft_head: FileStatus,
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
/// passes).
pub fn doctor(request: &ModelRequest<'_>, config: &RunnerConfig, load: bool, probe: bool) -> Result<Doctor> {
    config.validate()?;
    let host = HostInfo::detect().clone();
    let dir = request.model_dir;
    let mut files = Files {
        model_file: request.model_file.map(|p| FileStatus::of(p.to_path_buf())),
        packed_exact: FileStatus::of(dir.join(Mode::Exact.packed_file_name().unwrap_or_default())),
        packed_near_exact: FileStatus::of(dir.join(Mode::NearExact.packed_file_name().unwrap_or_default())),
        packed_fast: FileStatus::of(dir.join(Mode::Fast.packed_file_name().unwrap_or_default())),
        packed_w4: FileStatus::of(dir.join(Mode::W4.packed_file_name().unwrap_or_default())),
        checkpoint: FileStatus::of(dir.join("model.safetensors")),
        overlay: request
            .w4_artifact
            .or(request.w8_artifact)
            .map(Path::to_path_buf)
            .or_else(|| reads_default_overlay(request).then(|| dir.join(DEFAULT_OVERLAY)))
            .map(FileStatus::of),
        tokenizer: FileStatus::of(dir.join("tokenizer.json")),
        draft_head: FileStatus::of(draft_head_path(&model_files_dir(request), request_uses_w4(request))),
    };
    let (mut plan, mut load_report) = (None, None);
    // A header or config.json that does not read is reported, not fatal.
    let resolved = resolve_weights(request).and_then(|weights| {
        ModelFacts::from_plan_with_overlay_error(&weights)
            .map(|(facts, error)| (weights, (facts.keeping_fp32(request.keep_fp32), error)))
    });
    let error = match resolved {
        Err(e) => Some(format!("{e:#}")),
        Ok((weights, (facts, overlay_error))) => {
            let tokenizer_dir = weights.source.tokenizer_dir(dir);
            files.tokenizer = FileStatus::of(tokenizer_dir.join("tokenizer.json"));
            let mut config = config.clone();
            config.tuning.apply_qat_overlay(facts.qat_overlay, facts.profile.kv)?;
            config.tuning.check_kv_layers(facts.profile.kv, facts.config.n_layers)?;
            plan = Some(Resolved::new(&host, &config, &facts, &tokenizer_dir));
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
                if let (Some(path), Drafter::Head | Drafter::Both) = (&config.draft_head, config.drafter) {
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
    let probe = if probe {
        const MIN_PROBE_BYTES: u64 = 16 << 20;
        const MAX_PROBE_BYTES: u64 = 512 << 20;
        let bytes = crate::cpu::available_memory_bytes().map_or(MAX_PROBE_BYTES, |avail| {
            (avail / 4).clamp(MIN_PROBE_BYTES, MAX_PROBE_BYTES)
        }) as usize;
        let threads = if config.threads == 0 {
            host.physical_cores
        } else {
            host.physical_cores.min(config.threads)
        }
        .max(1);
        let gb_per_s = crate::cpu::read_bandwidth_gb_s(bytes, threads, 5)?;
        let median_gb_per_s = crate::median::median(&gb_per_s);
        Some(ProbeReport {
            bytes,
            threads,
            decode_floor_ms: plan
                .as_ref()
                .map(|p| (p.bytes.weights_per_token + p.bytes.head_per_token) as f64 / (median_gb_per_s * 1e9) * 1e3),
            gb_per_s,
            median_gb_per_s,
        })
    } else {
        None
    };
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
            let size = match file.bytes {
                Some(b) => format!("({:.0} MB)", b as f64 / 1e6),
                None => "(missing)".to_owned(),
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
