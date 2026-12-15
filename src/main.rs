//! Product CLI for model diagnostics, packing, reference traces and page OCR.
use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::{Result, bail, ensure};
use clap::{Parser, Subcommand};
use falcon_ocr::{
    BatchSize, CacheLayout, MaxDimension, Mode, Runner, RunnerConfig, WeightLayout,
    auto::{
        HostInfo, ModelRequest, load_model, model_files_dir, recommend_batch_size, request_uses_w4, resolve_weights,
        with_default_draft_head,
    },
    cli::{RunnerArgs, print_doctor},
    model::WeightsSource,
    preprocess::BlankPatchPrune,
    quant::Kv,
    trace::TensorTrace,
};

/// `eprintln!` for a diagnostic that must not stop a run: when stderr is
/// closed (`run … 2>&1 | less`, and the pager quit) the message is dropped
/// instead of panicking.
macro_rules! note {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), $($arg)*);
    }};
}

mod cmd_run;
mod deferred_escalate;
#[cfg(test)]
mod main_tests;

use cmd_run::RunJob;
use deferred_escalate::{deferred_escalation, escalation_plans};

/// Top-level `falcon-ocr` command-line interface.
#[derive(Parser)]
#[command(version, about = "Falcon-OCR v1.5 CPU runner")]
pub(crate) struct Cli {
    /// Model directory: the FP32 checkpoint and/or the published kernel-ready
    /// files (fp32, int16-g64, int8-gptq-g64 or experimental int4-qat-g32).
    #[arg(long, default_value = "artifacts/model", global = true)]
    pub(crate) model: PathBuf,
    /// What to optimize for [default: near-exact]. Loads the kernel-ready
    /// file for the mode from --model when present, otherwise the FP32
    /// checkpoint. Near-exact and fast quantize at load (fast needs the
    /// GPTQ overlay); experimental `w4` requires the packed QAT file
    /// (`falcon-ocr-v1.5-int4-qat-g32.safetensors`).
    #[arg(long, value_enum, global = true)]
    pub(crate) mode: Option<Mode>,
    /// W8 overlay for `--mode fast` [default: `<model>/w8-gptq.safetensors`,
    /// built by tools/make_gptq_overlay.sh]. Applied to the FP32 checkpoint;
    /// given explicitly, it is used even when --model holds a packed fast file.
    #[arg(long, global = true)]
    pub(crate) w8_artifact: Option<PathBuf>,
    /// Let `--mode fast` quantize round-to-nearest at load when no GPTQ
    /// overlay exists (about three times the changed tokens of GPTQ).
    #[arg(long, global = true)]
    pub(crate) allow_rtn: bool,
    /// KV cache layout [default: compact].
    #[arg(long, value_enum, global = true, hide = true)]
    pub(crate) cache_layout: Option<CacheLayout>,
    /// Experimental extra weight copy for AVX2 batch decode; prefill/row1 unchanged.
    #[arg(long, value_enum, default_value = "unpacked", global = true, hide = true)]
    pub(crate) weight_layout: WeightLayout,
    /// Kernel-ready model file written by `pack` (exact, near-exact, fast or
    /// experimental w4; the file decides the mode). Mapped and used in place:
    /// fast startup, no FP32 checkpoint needed. The tokenizer is read from the
    /// file's folder when it holds tokenizer.json, otherwise from --model.
    #[arg(long, global = true)]
    pub(crate) model_file: Option<PathBuf>,
    /// Check every tensor of the kernel-ready file that loads (--model-file,
    /// or the mode's file in --model) against its recorded digest first.
    #[arg(long, global = true)]
    pub(crate) verify_model_file: bool,
    /// Research: the KV cache storage for run and doctor, replacing the
    /// mode's own (`--mode fast --kv-cache q8r` runs w8-body-kv-q8r); results
    /// name the profile that ran.
    #[arg(long, value_enum, global = true, hide = true)]
    pub(crate) kv_cache: Option<Kv>,
    /// Research: W4G32 asymmetric overlay (`falcon-ocr-w4g32-asym-v1`) produced
    /// by `research/qat/train_qat.py`; selects 4-bit body weights (defaulting
    /// KV cache to `q4r` unless `--kv-cache` is passed). Its metadata must
    /// carry the `source_sha256` of the pinned checkpoint, which the QAT
    /// exporters record; an overlay without it needs
    /// `--allow-unverified-weights`.
    #[arg(long, global = true, hide = true)]
    pub(crate) w4_artifact: Option<PathBuf>,
    /// Research: load a local unverified (e.g. QAT) `model.safetensors` from
    /// `--model` without enforcing the pinned v1.5 SHA-256 digest.
    #[arg(long, global = true, hide = true)]
    pub(crate) allow_unverified_weights: bool,
    /// Shared runner thread, backend, speculation, and tuning flags.
    #[command(flatten)]
    pub(crate) runner: RunnerArgs,
    /// Subcommand to execute.
    #[command(subcommand)]
    pub(crate) command: Command,
}

/// Subcommands supported by `falcon-ocr`.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// What `auto` does here: the host, the model files found and the plan
    /// the other flags produce. Reads no tensors unless --load.
    Doctor {
        /// Plain text instead of JSON.
        #[arg(long)]
        text: bool,
        /// Load the model (timed) and build the screened head.
        #[arg(long)]
        load: bool,
        /// Measure memory read bandwidth (up to 512 MB, five passes) and the
        /// decode floor it implies for the plan.
        #[arg(long)]
        probe: bool,
    },
    /// Load and verify the model the flags select, then print what it is.
    ///
    /// Verifies the checkpoint's pinned hash, or every tensor digest of a
    /// kernel-ready file, and prints the model config, weights digest, source,
    /// profile and mode as JSON.
    Inspect,
    /// Write a kernel-ready model file for --mode exact, near-exact (default),
    /// fast or w4.
    Pack {
        /// Output path for the kernel-ready `.safetensors` file.
        #[arg(long)]
        output: PathBuf,
    },
    /// Recognize full-page PNG/JPEG images: one JSON line per page, in input
    /// order, each printed as soon as its page and every earlier one are
    /// done.
    #[command(group(clap::ArgGroup::new("pipelined").args(["pipeline", "adaptive"]).multiple(true)))]
    Run {
        /// Page images, in order [required unless --list].
        #[arg(required_unless_present = "list")]
        images: Vec<PathBuf>,
        /// Also read input paths from FILE, after the positional images: one
        /// per line; blank lines and lines starting with `#` are skipped;
        /// relative paths resolve against the current directory.
        #[arg(long, value_name = "FILE")]
        list: Option<PathBuf>,
        /// Output token cap [default: 8192, lowered with a warning when the
        /// page's input tokens leave less room in the 16384-token context; an
        /// explicit value that does not fit is an error].
        #[arg(long)]
        max_new_tokens: Option<usize>,
        /// Smallest side in pixels: the first resize scales a page with a
        /// side below it so that its shorter side is this, then caps its
        /// longer side at --max-dimension.
        #[arg(long, default_value_t = 64)]
        min_dimension: u32,
        /// Resolution cap in pixels, `auto` (standard 3-tier `{768, 1024, 1536}`
        /// router), or `adaptive` (4-tier `{768, 1024, 1280, 1536}` resolution +
        /// per-page blank-patch pruning router with crop-first scale awareness)
        /// [default: 1536, or `adaptive` under `--adaptive`].
        /// Routed pages rerun at dense 1536 on repetition or length stops.
        #[arg(long)]
        max_dimension: Option<MaxDimension>,
        /// Adaptive throughput pipeline: enables `--max-dimension adaptive`,
        /// `--crop-margins=24` (unless `--crop-margins` or `--no-crop-margins`
        /// was given), and `--pipeline` overlapped prefill/decode in one flag.
        #[arg(long)]
        adaptive: bool,
        /// Cut blank page margins after the first resize, keeping PAD pixels
        /// around the content: `--crop-margins` keeps 24, `--crop-margins=PAD`
        /// (with `=`) sets PAD. Fewer image tokens, text at the same size.
        /// Changes the model input, so off by default; each result reports
        /// its crop (docs/MODES.md).
        #[arg(long, value_name = "PAD", num_args = 0..=1, require_equals = true, default_missing_value = "24")]
        crop_margins: Option<u32>,
        /// Disable margin cropping even when `--adaptive` is active.
        #[arg(long, conflicts_with = "crop_margins")]
        no_crop_margins: bool,
        /// Prune blank-background 16x16 patches while keeping exact 2D spatial
        /// RoPE positions: `safe`, `aggressive` or `scan-safe` (for tinted,
        /// colored or vignetted scans). Changes the model input and output,
        /// so off by default; each result reports `pruned_patches`.
        #[arg(long, value_enum)]
        prune_patches: Option<BlankPatchPrune>,
        /// Print each page's text instead of its JSON record (with --output,
        /// the records still go to the file, and the run goes on if stdout
        /// closes).
        #[arg(long)]
        text: bool,
        /// Append the JSON records to FILE instead of printing them, flushed
        /// after every page. An existing FILE must hold only records; a last
        /// record cut short by a crash is removed first.
        #[arg(long, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Skip inputs that already have a successful record in the --output
        /// file (a page whose record was cut short by a crash runs again),
        /// and take over the finished pages that an interrupted --escalate
        /// run saved in FILE.held instead of reading them again.
        #[arg(long, requires = "output")]
        resume: bool,
        /// Record a page that fails as {"path", "page", "error"} (with --text
        /// and no --output, only its error on stderr) and go on; the exit
        /// code is non-zero at the end if any page failed. Without it the
        /// run stops at the first failing page. Either way an input the run
        /// reads (any but those --resume skips) that is missing or not a PNG
        /// or JPEG stops the run before the model loads.
        #[arg(long)]
        keep_going: bool,
        /// Read, prepare and prefill the next page while the current pages
        /// decode (tokens unchanged).
        #[arg(long)]
        pipeline: bool,
        /// Threads that prefill the next page with --pipeline or --adaptive, at most
        /// --threads [default: --threads minus the decode team, an automatic
        /// team then taking at most half of 3 or more --threads; when that
        /// leaves fewer than 2, pages prefill between decodes instead]. Given
        /// explicitly, it leaves an automatic team unlimited.
        #[arg(long, requires = "pipelined")]
        prefill_threads: Option<usize>,
        /// Reread fast-mode or w4-mode pages that the repetition stop ended
        /// with the near-exact model (loaded when first needed; the packed
        /// near-exact file, else the checkpoint).
        #[arg(long)]
        escalate: bool,
        /// Print a one-line progress update to stderr after each completed
        /// page (useful on long multi-page runs writing to --output).
        #[arg(long)]
        progress: bool,
    },
    /// Capture tensors using canonical GPU-exported input patches.
    Trace {
        /// Canonical `.safetensors` patch/token fixture path.
        #[arg(long)]
        fixture: PathBuf,
        /// Output `.safetensors` tensor-trace path.
        #[arg(long)]
        output: PathBuf,
        /// Number of output decode steps to trace.
        #[arg(long, default_value_t = 4)]
        max_new_tokens: usize,
    },
}

/// Compute `(can_split_exact, split_exact)` for `cli`: exact recognition and
/// `doctor` use `Kv::F32Split` (bit-identical to compact, enabling speculation
/// and ~7% faster decode) whenever compact cache + unpacked weights are active
/// and `batch_size <= MAX_ROWS`; traces and `pack` keep the reference loader.
pub(crate) fn compute_split_exact(cli: &Cli) -> (bool, bool) {
    let can_split_exact = matches!(cli.command, Command::Run { .. } | Command::Doctor { .. })
        && cli.cache_layout.is_none_or(|layout| layout == CacheLayout::Compact)
        && cli.weight_layout == WeightLayout::Unpacked;
    let batch_fits_split = match cli.runner.batch_size {
        Some(BatchSize::Fixed(n)) => (1..=BatchSize::MAX).contains(&n),
        Some(BatchSize::Auto) | None => true,
    };
    (can_split_exact, can_split_exact && batch_fits_split)
}

/// Entry point for the `falcon-ocr` CLI binary.
fn main() -> Result<()> {
    falcon_ocr::cpu::return_large_frees_to_os();
    let cli = Cli::parse();
    let start = Instant::now();
    let (can_split_exact, split_exact) = compute_split_exact(&cli);
    let mode = match (&cli.command, cli.mode) {
        // Traces stay bit-comparable with the recorded FP32 references.
        (Command::Trace { .. }, Some(mode)) if mode != Mode::Exact => {
            bail!("trace compares tensors with the FP32 reference and runs in exact mode; drop --mode {mode}")
        }
        (Command::Trace { .. }, _) => Some(Mode::Exact),
        (Command::Pack { .. }, mode) => {
            ensure!(
                cli.model_file.is_none(),
                "pack reads the FP32 checkpoint, not a kernel-ready file"
            );
            if cli.w4_artifact.is_some() && mode.is_none() {
                Some(Mode::W4)
            } else {
                Some(mode.unwrap_or(Mode::NearExact))
            }
        }
        (_, mode) => mode,
    };
    ensure!(
        cli.kv_cache.is_none() || matches!(cli.command, Command::Run { .. } | Command::Doctor { .. }),
        "--kv-cache applies to run and doctor; trace, pack and inspect use the mode's own cache"
    );
    let mut request = ModelRequest {
        model_dir: &cli.model,
        model_file: cli.model_file.as_deref(),
        mode,
        w8_artifact: cli.w8_artifact.as_deref(),
        w4_artifact: cli.w4_artifact.as_deref(),
        allow_unverified_weights: cli.allow_unverified_weights,
        allow_rtn: cli.allow_rtn,
        split_exact,
        from_checkpoint: matches!(cli.command, Command::Pack { .. }),
        kv_cache: cli.kv_cache,
        ..ModelRequest::default()
    };
    let base_config = runner_config(&cli)?;
    // The published draft head next to the model files drafts unless a
    // drafter was chosen; traces run without speculation, so never use it.
    let explicit_drafter = cli.runner.drafter.is_some() || cli.runner.draft_head.is_some();
    let explicit_kv_layers = cli
        .runner
        .tune
        .iter()
        .any(|pair| pair.split_once('=').is_some_and(|(k, _)| k == "kv-layers"));
    let files_dir = model_files_dir(&request);
    let draft_mode = if request_uses_w4(&request) {
        Some(Mode::W4)
    } else {
        request.mode
    };
    let mut config = with_default_draft_head(base_config.clone(), &files_dir, draft_mode, explicit_drafter);
    apply_mode_defaults(&mut config, draft_mode, cli.runner.draft_confidence.is_none());
    if let Command::Doctor { text, load, probe } = &cli.command {
        if cli.runner.batch_size == Some(BatchSize::Auto) {
            let doc_mode = resolve_weights(&request).ok().and_then(|plan| plan.mode);
            config.batch_size = recommend_batch_size(
                HostInfo::detect(),
                config.threads,
                doc_mode,
                config.speculation.is_some(),
                falcon_ocr::cpu::available_memory_bytes(),
                None,
            );
            request.split_exact = can_split_exact && config.batch_size <= BatchSize::MAX;
        }
        return print_doctor(&request, &config, *text, *load, *probe);
    }
    // `run` checks its options and inputs, then the weights (and those
    // `--escalate` needs); the model loads and the runner checks its
    // configuration before the output file is created or repaired, so a
    // run that cannot start leaves no output.
    let job = RunJob::new(&cli.command, &config)?;
    if job.as_ref().is_some_and(|j| j.escalate)
        && cli.model_file.is_none()
        && cli.w4_artifact.is_none()
        && cli.kv_cache.is_none()
        && let Some(m) = mode
            .or(Some(Mode::NearExact))
            .filter(|m| !matches!(m, Mode::Fast | Mode::W4))
    {
        bail!(
            "--escalate rereads fast-mode or w4-mode pages in near-exact mode; this run is {} already",
            m.label()
        );
    }
    let mut plan = resolve_weights(&request)?;
    let auto_batch = cli.runner.batch_size == Some(BatchSize::Auto)
        || (cli.runner.batch_size.is_none() && job.as_ref().is_some_and(|j| j.adaptive.is_some()));
    if auto_batch {
        let host = HostInfo::detect();
        let raw_ram = falcon_ocr::cpu::available_memory_bytes();
        let pages = job.as_ref().map(|j| j.todo_count.max(1));
        let chosen = recommend_batch_size(
            host,
            config.threads,
            plan.mode,
            config.speculation.is_some(),
            raw_ram,
            pages,
        );
        config.batch_size = chosen;
        if chosen <= BatchSize::MAX && can_split_exact && !request.split_exact {
            request.split_exact = true;
            plan = resolve_weights(&request)?;
        }
        let ram_note = raw_ram.map_or_else(
            || "unknown RAM".to_owned(),
            |b| format!("{:.1} GiB available RAM", b as f64 / (1024.0 * 1024.0 * 1024.0)),
        );
        note!(
            "auto batch size: {chosen} ({} physical cores, {ram_note}, mode {}, {} pages)",
            host.performance_cores.unwrap_or(host.physical_cores),
            plan.mode.map_or("research", Mode::label),
            pages.unwrap_or(0)
        );
    }
    let escalation_plan = match &job {
        Some(job) if job.escalate => Some(escalation_plans(&plan, &request)?),
        _ => None,
    };
    if plan.allow_unverified_weights {
        note!("unverified weights: skipping pinned checkpoint SHA-256 check (--allow-unverified-weights)");
    }
    if plan.mode == Some(Mode::Fast) && matches!(plan.source, WeightsSource::Checkpoint { rtn: true, .. }) {
        note!("fast mode: quantizing round-to-nearest at load (--allow-rtn); the GPTQ overlay is closer to FP32");
    }
    // `inspect` verifies whatever it loads; a checkpoint load always does.
    let verify = cli.verify_model_file || matches!(cli.command, Command::Inspect);
    let model = Arc::new(load_model(&plan, verify)?);
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    if let Command::Pack { output } = &cli.command {
        model.prepare_screened_head()?;
        model.write_packed(output)?;
        note!(
            "wrote {} ({:.0} MB, {})",
            output.display(),
            std::fs::metadata(output)?.len() as f64 / 1e6,
            model.profile().label()
        );
        return Ok(());
    }
    if matches!(cli.command, Command::Inspect) {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({"config":model.config(),
            "weights_sha256":model.weights_sha256(),"load_ms":load_ms,"weights":plan.source,
            "profile":plan.profile,"mode":plan.mode}))?
        );
        return Ok(());
    }
    let tokenizer_dir = plan.source.tokenizer_dir(&cli.model);
    let runner = Runner::new(model, &tokenizer_dir, config)?;
    let escalation = escalation_plan.map(|(fast, near_exact)| {
        deferred_escalation(
            fast,
            near_exact,
            plan.mode,
            &base_config,
            &cli.model,
            &files_dir,
            cli.verify_model_file,
            runner.shared_draft_head(),
            explicit_drafter,
            explicit_kv_layers,
            cli.runner.draft_confidence.is_none(),
        )
    });
    note!("{} | loaded in {load_ms:.0} ms", runner.resolved());
    if let Some(job) = job {
        return job.run(runner, escalation, auto_batch);
    }
    match cli.command {
        Command::Trace {
            fixture,
            output,
            max_new_tokens,
        } => {
            let mut trace = TensorTrace::default();
            let result = runner.trace_reference(fixture, max_new_tokens, &mut trace)?;
            trace.save(&output)?;
            std::fs::write(output.with_extension("json"), serde_json::to_vec_pretty(&result)?)?;
            println!("{}", serde_json::to_string(&result)?);
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// The runner configuration the flags ask for. Traces stay bit-comparable
/// with the recorded references: the reference configuration (platform exp,
/// full head, no speculation) on every logical CPU. Recognition uses the
/// automatic one. The flags layer on top; the default draft head is added
/// later, where the model files are known.
pub(crate) fn runner_config(cli: &Cli) -> Result<RunnerConfig> {
    let base = if matches!(cli.command, Command::Trace { .. }) {
        RunnerConfig {
            threads: 0,
            ..RunnerConfig::reference()
        }
    } else {
        RunnerConfig::default()
    };
    let mut config = RunnerConfig {
        cache_layout: cli.cache_layout.unwrap_or(CacheLayout::Compact),
        weight_layout: cli.weight_layout,
        ..cli.runner.apply(base)?
    };
    if matches!(
        cli.command,
        Command::Run {
            adaptive: true,
            escalate: true,
            ..
        }
    ) {
        if config.tuning.routed_margin_floor.is_none() {
            config.tuning.routed_margin_floor = Some(3.0);
        }
        if config.tuning.strict_digits.is_none() {
            config.tuning.strict_digits = Some(10);
        }
    }
    Ok(config)
}

/// Apply mode-specific defaults after the default draft head has been chosen:
/// `Mode::W4` uses `draft_confidence = 0.45` unless `--draft-confidence` was passed.
pub(crate) fn apply_mode_defaults(config: &mut RunnerConfig, mode: Option<Mode>, default_confidence: bool) {
    if mode == Some(Mode::W4) && default_confidence {
        config.draft_confidence = 0.45;
    }
}
