//! The product commands' path to a model: the mode a command runs in, the
//! model request and runner configuration its flags make, the checks before
//! the model loads, and what each command does with the loaded model
//! (`pack`, `inspect` and `trace` here; `run` in [`RunJob`]).
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Result, bail, ensure};

use super::{
    args::{Cli, Command, RunArgs, TraceArgs},
    escalate::{deferred_escalation, escalation_plans},
    print_doctor,
    run::RunJob,
};
use crate::{
    BatchSize, CacheLayout, Mode, Model, Runner, RunnerConfig, WeightLayout,
    auto::{
        HostInfo, ModelRequest, WeightsPlan, load_model, model_files_dir, recommend_batch_size, request_uses_w4,
        resolve_weights, with_default_draft_head,
    },
    model::WeightsSource,
    trace::TensorTrace,
};

/// What a command does once its model has loaded.
enum Work {
    /// `pack`: write the model as a kernel-ready file at this path.
    Pack(PathBuf),
    /// `inspect`: print what loaded.
    Inspect,
    /// A command that runs the model.
    Runner(RunnerWork),
}

/// What a command that runs the model does with its runner.
enum RunnerWork {
    /// `trace`: capture the tensors of a fixture.
    Trace(TraceArgs),
    /// `run`: recognize the pages of a checked job.
    Recognize(Box<RunJob>),
}

/// Compute `(can_split_exact, split_exact)` for `cli`: exact recognition and
/// `doctor` use `Kv::F32Split` (bit-identical to compact, enabling speculation
/// and ~7% faster decode) whenever compact cache + unpacked weights are active
/// and `batch_size <= MAX_ROWS`; traces and `pack` keep the reference loader.
pub(crate) fn compute_split_exact(cli: &Cli) -> (bool, bool) {
    let can_split_exact = matches!(cli.command, Command::Run(_) | Command::Doctor(_))
        && cli.cache_layout.is_none_or(|layout| layout == CacheLayout::Compact)
        && cli.weight_layout == WeightLayout::Unpacked;
    let batch_fits_split = match cli.runner.batch_size {
        Some(BatchSize::Fixed(n)) => (1..=BatchSize::MAX).contains(&n),
        Some(BatchSize::Auto) | None => true,
    };
    (can_split_exact, can_split_exact && batch_fits_split)
}

/// The mode the command runs in: traces stay bit-comparable with the
/// recorded FP32 references, so they run in exact mode; `pack` writes
/// near-exact unless --mode says otherwise (or w4, from --w4-artifact).
fn command_mode(cli: &Cli) -> Result<Option<Mode>> {
    Ok(match (&cli.command, cli.mode) {
        (Command::Trace(_), Some(mode)) if mode != Mode::Exact => {
            bail!("trace compares tensors with the FP32 reference and runs in exact mode; drop --mode {mode}")
        }
        (Command::Trace(_), _) => Some(Mode::Exact),
        (Command::Pack(_), mode) => {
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
    })
}

/// Run the product command `cli` names.
pub(super) fn execute(cli: Cli) -> Result<()> {
    let start = Instant::now();
    let (can_split_exact, split_exact) = compute_split_exact(&cli);
    let mode = command_mode(&cli)?;
    ensure!(
        cli.kv_cache.is_none() || matches!(cli.command, Command::Run(_) | Command::Doctor(_)),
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
        from_checkpoint: matches!(cli.command, Command::Pack(_)),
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
    // `run` checks its options and inputs, then the weights (and those
    // `--escalate` needs); the model loads and the runner checks its
    // configuration before the output file is created or repaired, so a
    // run that cannot start leaves no output.
    let work = match cli.command {
        Command::Doctor(doctor) => {
            if cli.runner.batch_size == Some(BatchSize::Auto) {
                let doc_mode = resolve_weights(&request).ok().and_then(|plan| plan.mode);
                config.batch_size = recommend_batch_size(
                    HostInfo::detect(),
                    config.threads,
                    doc_mode,
                    config.speculation.is_some(),
                    crate::cpu::available_memory_bytes(),
                    None,
                );
                request.split_exact = can_split_exact && config.batch_size <= BatchSize::MAX;
            }
            return print_doctor(&request, &config, doctor.text, doctor.load, doctor.probe);
        }
        Command::Inspect => Work::Inspect,
        Command::Pack(pack) => Work::Pack(pack.output),
        Command::Trace(trace) => Work::Runner(RunnerWork::Trace(trace)),
        Command::Run(run) => Work::Runner(RunnerWork::Recognize(Box::new(RunJob::new(&run, &config)?))),
    };
    let job = match &work {
        Work::Runner(RunnerWork::Recognize(job)) => Some(job),
        _ => None,
    };
    if job.is_some_and(|j| j.escalate)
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
        || (cli.runner.batch_size.is_none() && job.is_some_and(|j| j.adaptive.is_some()));
    if auto_batch {
        let host = HostInfo::detect();
        let raw_ram = crate::cpu::available_memory_bytes();
        let pages = job.map(|j| j.todo_count.max(1));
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
    let escalation_plan = match job {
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
    let verify = cli.verify_model_file || matches!(work, Work::Inspect);
    let model = Arc::new(load_model(&plan, verify)?);
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let work = match work {
        Work::Pack(output) => return pack(&model, &output),
        Work::Inspect => return inspect(&model, &plan, load_ms),
        Work::Runner(work) => work,
    };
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
    match work {
        RunnerWork::Recognize(job) => job.run(runner, escalation, auto_batch),
        RunnerWork::Trace(trace) => trace_reference(&runner, trace),
    }
}

/// `pack`: write `model` as a kernel-ready file at `output`.
fn pack(model: &Model, output: &Path) -> Result<()> {
    model.prepare_screened_head()?;
    model.write_packed(output)?;
    note!(
        "wrote {} ({:.0} MB, {})",
        output.display(),
        std::fs::metadata(output)?.len() as f64 / 1e6,
        model.profile().label()
    );
    Ok(())
}

/// `inspect`: print what loaded from `plan`, and how long it took.
fn inspect(model: &Model, plan: &WeightsPlan, load_ms: f64) -> Result<()> {
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"config":model.config(),
        "weights_sha256":model.weights_sha256(),"load_ms":load_ms,"weights":plan.source,
        "profile":plan.profile,"mode":plan.mode}))?
    );
    Ok(())
}

/// `trace`: capture the tensors of the fixture, save them and the result,
/// and print the result.
fn trace_reference(runner: &Runner, trace: TraceArgs) -> Result<()> {
    let mut tensors = TensorTrace::default();
    let result = runner.trace_reference(trace.fixture, trace.max_new_tokens, &mut tensors)?;
    tensors.save(&trace.output)?;
    std::fs::write(trace.output.with_extension("json"), serde_json::to_vec_pretty(&result)?)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

/// The runner configuration the flags ask for. Traces stay bit-comparable
/// with the recorded references: the reference configuration (platform exp,
/// full head, no speculation) on every logical CPU. Recognition uses the
/// automatic one. The flags layer on top; the default draft head is added
/// later, where the model files are known.
pub(crate) fn runner_config(cli: &Cli) -> Result<RunnerConfig> {
    let base = if matches!(cli.command, Command::Trace(_)) {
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
        Command::Run(RunArgs {
            adaptive: true,
            escalate: true,
            ..
        })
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
