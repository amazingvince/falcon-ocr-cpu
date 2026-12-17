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
    args::{Cli, Format, ProductCommand, TraceArgs, Usage},
    config::Settings,
    escalate::{deferred_escalation, escalation_plans, escalation_refusal},
    lookup::{FolderCheck, LOCAL, Lookup},
    preflight::{Refusals, check_product_request, doctor_refusal},
    print_doctor,
    run::RunJob,
    run_args::RunArgs,
    sink, ui,
};
use crate::{
    CacheLayout, Mode, Model, Runner, RunnerConfig, WeightLayout,
    auto::{
        HostInfo, ModelRequest, WeightsPlan, auto_batch_size, draft_head_path, load_requested, model_files_dir,
        request_uses_w4, resolve_weights, with_default_draft_head,
    },
    config::Drafter,
    model::WeightsSource,
    published,
    quant::Profile,
    trace::TensorTrace,
};

/// What a command does once its model has loaded.
enum Work<'a> {
    /// `pack`: write the model as a kernel-ready file at this path.
    Pack(&'a Path),
    /// `inspect`: print what loaded.
    Inspect,
    /// A command that runs the model.
    Runner(RunnerWork<'a>),
}

/// What a command that runs the model does with its runner.
enum RunnerWork<'a> {
    /// `trace`: capture the tensors of a fixture.
    Trace(&'a TraceArgs),
    /// `run`: recognize the pages of a checked job, shown on its status
    /// line from the model's load on.
    Recognize(Box<RunJob>, ui::Status),
}

/// Whether exact mode uses `Kv::F32Split` for `command` under `cli`
/// (bit-identical to compact, enabling speculation and ~7% faster decode):
/// exact recognition and `doctor` do whenever compact cache + unpacked
/// weights are active, at every batch size `--batch-size` takes; traces and
/// `pack` keep the reference loader.
pub(crate) fn compute_split_exact(cli: &Cli, command: &ProductCommand) -> bool {
    matches!(command, ProductCommand::Run(_) | ProductCommand::Doctor(_))
        && cli
            .product
            .cache_layout
            .is_none_or(|layout| layout == CacheLayout::Compact)
        && cli.product.weight_layout.unwrap_or_default() == WeightLayout::Unpacked
}

/// The mode `command` runs in: traces stay bit-comparable with the
/// recorded FP32 references, so they run in exact mode; `pack` writes
/// near-exact unless --mode says otherwise (or w4, from --w4-artifact).
fn command_mode(cli: &Cli, command: &ProductCommand) -> Result<Option<Mode>> {
    Ok(match (command, cli.product.mode) {
        (ProductCommand::Trace(_), Some(mode)) if mode != Mode::Exact => {
            bail!("trace compares tensors with the FP32 reference and runs in exact mode; drop --mode {mode}")
        }
        (ProductCommand::Trace(_), _) => Some(Mode::Exact),
        (ProductCommand::Pack(_), mode) => {
            ensure!(
                cli.model.model_file.is_none(),
                "pack reads the FP32 checkpoint, not a kernel-ready file"
            );
            Some(Mode::selected(mode, cli.product.w4_artifact.as_deref()).unwrap_or(Mode::NearExact))
        }
        (_, mode) => mode,
    })
}

/// The profile that `request` ([`model_request`]) names before its folder
/// is read: its mode's (`--mode`, else the mode of `--w4-artifact`, else
/// near-exact) with `--kv-cache` in place of the mode's own cache, or
/// `None` for a `--model-file`, whose recorded profile is known once it is
/// read.
fn flag_profile(request: &ModelRequest<'_>) -> Option<Profile> {
    if request.model_file.is_some() {
        return None;
    }
    let mode = Mode::selected(request.mode, request.w4_artifact);
    let own = mode.unwrap_or(Mode::NearExact).profile(request.split_exact);
    Some(request.kv_cache.map_or(own, |kv| Profile::new(own.weights, kv)))
}

/// The model request of the product command `command` in `mode`
/// ([`command_mode`]) under the flags of `cli`, from the folder `model_dir`:
/// the weights the flags name, the split FP32 cache where
/// [`compute_split_exact`] says so, the checkpoint for `pack`, and the
/// tensor digests checked on load for `--verify-model-file` and always for
/// `inspect`. Every load of the command, the doctor's and the rereads'
/// included, reads its options from this one request.
pub(super) fn model_request<'a>(
    cli: &'a Cli,
    command: &ProductCommand,
    mode: Option<Mode>,
    model_dir: &'a Path,
) -> ModelRequest<'a> {
    let product = &cli.product;
    ModelRequest {
        model_dir,
        model_file: cli.model.model_file.as_deref(),
        mode,
        w8_artifact: cli.model.w8_artifact.as_deref(),
        w4_artifact: product.w4_artifact.as_deref(),
        allow_unverified_weights: product.allow_unverified_weights,
        allow_rtn: product.allow_rtn,
        split_exact: compute_split_exact(cli, command),
        from_checkpoint: matches!(command, ProductCommand::Pack(_)),
        kv_cache: product.kv_cache,
        verify: cli.model.verify_model_file || matches!(command, ProductCommand::Inspect),
        ..ModelRequest::default()
    }
}

/// Run the product command `command` with the flags of `cli`, as
/// [`parse`](super::args::parse) checked them, and the output format,
/// model folder and offline setting of `settings` (the flags over the
/// config file).
pub(super) fn execute(cli: &Cli, settings: &Settings, command: &ProductCommand) -> Result<()> {
    let start = Instant::now();
    let mode = command_mode(cli, command)?;
    // The request of every load the command makes: the lookup's, the
    // doctor's and the run's; the lookup replaces its folder.
    let local = model_request(cli, command, mode, Path::new(LOCAL));
    let base_config = runner_config(cli, command)?;
    // The mode of a --model-file is known once the file is read, and the
    // runner and `escalation_plans` check it then. Without one the flags
    // name the profile.
    let named_profile = flag_profile(&local);
    // A command that builds a runner or plans one refuses, before the
    // model is looked up, what the runner would refuse once it loaded: a
    // usage error (a team or prefill count above the pool) ends it, and
    // `doctor` reports any other as the reason there is no plan, as it does
    // a missing head.
    let refusal = match command {
        ProductCommand::Run(run) => {
            check_product_request(&base_config, named_profile, run.prefill_threads)?;
            None
        }
        ProductCommand::Trace(trace) => {
            check_product_request(&base_config, named_profile, None)?;
            // The trace's files, which its flags alone decide.
            check_trace(&trace.fixture, &trace.output)?;
            sink::check_tensor_output("trace --output", &trace.output)?;
            sink::check_writable("the trace's result", &trace_result(&trace.output))?;
            None
        }
        ProductCommand::Doctor(_) => doctor_refusal(check_product_request(&base_config, named_profile, None))?,
        // The packed file is written once the model has loaded and been
        // packed, which a file that cannot be written there would waste.
        ProductCommand::Pack(pack) => {
            sink::check_tensor_output("pack --output", &pack.output)?;
            None
        }
        ProductCommand::Inspect => None,
    };
    // `run` checks its options, its outputs and its inputs (reading and
    // decoding an image on stdin or the clipboard), and `--escalate` its
    // mode, before the model is looked up, so nothing is downloaded for a
    // run that cannot start. The lookup checks for required files before
    // choosing a folder.
    let job = match command {
        ProductCommand::Run(run) => Some(Box::new(RunJob::new(run, &base_config, settings.format(Format::Text))?)),
        _ => None,
    };
    // Before the lookup, with the profile the flags name, so that nothing
    // downloads for a refused run (a usage error); `escalation_plans`
    // checks a --model-file's once it is read.
    let escalate = job.as_ref().is_some_and(|job| job.escalate);
    if escalate
        && let Some(profile) = named_profile
        && let Some(refusal) = escalation_refusal(profile, &local)
    {
        bail!(Usage(refusal));
    }
    // A resumed run that has a record of every input reads no page. No
    // model is looked up for it, so it cannot say which records ran
    // otherwise than this run would (`book::resume_warning` compares them
    // with the resolved plan); it says only what its records file shows.
    if job.as_ref().is_some_and(|job| job.reads_nothing()) {
        if let Some(job) = job {
            job.skip();
        }
        return Ok(());
    }
    // The mode determines which head is required, independently of the
    // folder. Use the same check for candidates and the final selection
    // (including explicit paths and newly downloaded files).
    let draft_mode = if request_uses_w4(&local) { Some(Mode::W4) } else { mode };
    let required = required_heads(cli, draft_mode, escalate);
    let check_heads = required.as_ref().map(|check| check as FolderCheck<'_>);
    // Recognition's status line starts before the lookup, so that a
    // download draws its bar there.
    let mut recognition = job.map(|job| (job, ui::Status::start()));
    let mut lookup = Lookup::of(settings, &local, command, escalate, refusal.is_some(), check_heads);
    lookup.announce();
    if let Some((_, status)) = &recognition {
        lookup.download(status)?;
    }
    // The load time leaves out a download, and a wait for another
    // process's.
    let start = if lookup.downloaded { Instant::now() } else { start };
    let request = ModelRequest {
        model_dir: &lookup.dir,
        ..local
    };
    // The published draft head next to the model files drafts unless a
    // drafter was chosen (traces run without speculation, so never use
    // it); `--drafter head` or `both` without --draft-head drafts from it.
    let explicit_drafter = cli.runner.drafter.is_some() || cli.runner.draft_head.is_some();
    let explicit_kv_layers = cli
        .runner
        .tune
        .iter()
        .any(|pair| pair.split_once('=').is_some_and(|(k, _)| k == "kv-layers"));
    let files_dir = model_files_dir(&request);
    let mut config = with_default_draft_head(base_config.clone(), &files_dir, draft_mode, explicit_drafter);
    apply_mode_defaults(&mut config, draft_mode, cli.runner.draft_confidence.is_none());
    // `run` checked its options and inputs above; the weights (and those
    // `--escalate` needs) come next, and the model loads and the runner
    // checks its configuration before the records file is repaired or the
    // output created, so a run that cannot start leaves no output.
    let work = match command {
        ProductCommand::Doctor(doctor) => {
            // `doctor` reports a refusal, a missing head too, as the reason
            // there is no plan (the request's was checked before the lookup
            // above).
            let standing = Refusals {
                request: refusal,
                folder: lookup.resolve(&request).err(),
                head: check_heads.and_then(|check| check(&files_dir).err()),
            }
            .standing(lookup.names_its_weights());
            // The batch size is a plan's: a refused request has none, and
            // `doctor` has no run of pages to cap it with.
            let automatic = if standing.refused() {
                None
            } else {
                let doc_mode = resolve_weights(&request).ok().and_then(|plan| plan.mode);
                auto_batch_size(&config, cli.runner.batch_size, false, doc_mode, None)
            };
            if let Some(size) = automatic {
                config.batch_size = size;
            }
            let format = settings.format(Format::Text);
            let report = settings.report(format);
            return print_doctor(
                &request,
                &config,
                format,
                doctor,
                automatic,
                Some(&lookup),
                Some(&report),
                standing,
            );
        }
        ProductCommand::Inspect => Work::Inspect,
        ProductCommand::Pack(pack) => Work::Pack(&pack.output),
        ProductCommand::Trace(trace) => Work::Runner(RunnerWork::Trace(trace)),
        ProductCommand::Run(_) => {
            let (job, status) = recognition.take().expect("run checks its job first");
            Work::Runner(RunnerWork::Recognize(job, status))
        }
    };
    let job = match &work {
        Work::Runner(RunnerWork::Recognize(job, _)) => Some(job),
        _ => None,
    };
    let plan = lookup.resolve(&request)?;
    // The files a recognition loads: the model of the run and of its
    // rereads, the draft heads and the config file (also when it does not
    // exist yet). The rereads' plans are only computed here: a plan that
    // cannot be made is an error where the run needs it (below).
    let escalation_plan = match job {
        Some(job) if job.escalate => Some(escalation_plans(&plan, &request)),
        _ => None,
    };
    // A file `pack` or `trace` writes is none of those it reads: the
    // model's files, the config file and, for `trace`, the draft head the
    // runner loads.
    let mut read = plan.files(&lookup.dir);
    read.extend(settings.read_path().map(Path::to_owned));
    let rereads = escalation_plan.iter().flat_map(|plans| {
        plans
            .iter()
            .flat_map(|(fast, near_exact)| fast.iter().chain([near_exact]))
    });
    let mut loaded = read.clone();
    loaded.extend(rereads.flat_map(|plan| plan.files(&lookup.dir)));
    loaded.extend(config.draft_head.clone());
    loaded.extend([true, false].map(|w4| draft_head_path(&files_dir, w4)));
    match &work {
        Work::Pack(output) => check_written("pack", output, &read)?,
        Work::Runner(RunnerWork::Trace(trace)) => {
            let mut loaded = read;
            loaded.extend(config.draft_head.clone());
            for written in [&trace.output, &trace_result(&trace.output)] {
                check_written("trace", written, &loaded)?;
            }
        }
        _ => {}
    }
    if matches!(work, Work::Runner(_))
        && let Some(check) = check_heads
    {
        check(&files_dir)?;
    }
    // `run --adaptive` sizes its batch unless --batch-size says otherwise,
    // and a run caps it at its pages.
    let pages = job.map(|j| j.todo_count.max(1));
    let adaptive = job.is_some_and(|j| j.adaptive.is_some());
    let auto_batch = auto_batch_size(&config, cli.runner.batch_size, adaptive, plan.mode, pages);
    if let Some(chosen) = auto_batch {
        let host = HostInfo::detect();
        let raw_ram = crate::cpu::available_memory_bytes();
        config.batch_size = chosen;
        let ram_note = raw_ram.map_or_else(
            || "unknown RAM".to_owned(),
            |b| format!("{:.1} GiB available RAM", b as f64 / (1024.0 * 1024.0 * 1024.0)),
        );
        // The count `recommend_batch_size` sizes from, named for what it is.
        let (cores, kind) = match host.performance_cores {
            Some(cores) => (cores, "performance"),
            None => (host.physical_cores, "physical"),
        };
        detail!(
            "auto batch size: {chosen} ({cores} {kind} cores, {ram_note}, mode {}, {} pages)",
            plan.mode.map_or("research", Mode::label),
            pages.unwrap_or(0)
        );
    }
    let escalation_plan = escalation_plan.transpose()?;
    if let Some(job) = job {
        // A page's file, and the --records file, is none of the files the
        // run loads. `RunJob::new` refused a records file that holds
        // anything but records (`book::read_output`), but a file with no
        // bytes or only blank lines passes there: an empty config file, or
        // an empty file at the name of a head the run does not use.
        job.check_loaded(&loaded)?;
    }
    warn_of_looser_weights(&plan);
    // `inspect` verifies whatever it loads ([`model_request`]); a checkpoint
    // load always does.
    let model = Arc::new(load_requested(&request, &plan).map_err(|error| lookup.unloadable(error))?);
    let work = match work {
        Work::Pack(output) => return pack(&model, output),
        Work::Inspect => return inspect(&model, &plan, start.elapsed().as_secs_f64() * 1000.),
        Work::Runner(work) => work,
    };
    // The runner loads the tokenizer and the draft head from beside the
    // weights; a file of the lookup's folder that does not load says so.
    let tokenizer_dir = plan.source.tokenizer_dir(&lookup.dir);
    let runner = Runner::new(model, &tokenizer_dir, config).map_err(|error| lookup.unloadable(error))?;
    // The load the banner and the trace line report: the weights, the
    // tokenizer and the draft head the banner names.
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let escalation = escalation_plan.map(|(fast, near_exact)| {
        deferred_escalation(
            fast,
            near_exact,
            plan.mode,
            &base_config,
            &lookup.dir,
            &files_dir,
            request.verify,
            runner.shared_draft_head(),
            explicit_drafter,
            explicit_kv_layers,
            cli.runner.draft_confidence.is_none(),
        )
    });
    match work {
        RunnerWork::Recognize(job, status) => {
            // The banner and what goes where, and under -v the plan a row
            // per fact.
            note!("{}", ui::banner(runner.resolved(), load_ms / 1000.));
            note!("{}", ui::row(&job.flow()));
            for line in ui::plan_lines(runner.resolved()) {
                detail!("{line}");
            }
            job.run(runner, escalation, auto_batch.is_some(), status)
        }
        RunnerWork::Trace(trace) => {
            detail!("{} | loaded in {load_ms:.0} ms", runner.resolved());
            trace_reference(&runner, trace)
        }
    }
}

/// The check of the published heads the flags require, if any. The
/// lookup needs to know whether a head is required even before it has a
/// folder to check. A w4 run with escalation also needs the stock head
/// for its fast and near-exact rereads.
fn required_heads(cli: &Cli, draft_mode: Option<Mode>, escalate: bool) -> Option<impl Fn(&Path) -> Result<()>> {
    let drafter = match (cli.runner.drafter, &cli.runner.draft_head) {
        (Some(Drafter::Head), None) => "head",
        (Some(Drafter::Both), None) => "both",
        _ => return None,
    };
    Some(move |files_dir: &Path| {
        let w4 = draft_mode == Some(Mode::W4);
        let rereads = (escalate && w4).then_some(false);
        for w4 in std::iter::once(w4).chain(rereads) {
            let path = draft_head_path(files_dir, w4);
            ensure!(
                path.is_file(),
                "--drafter {drafter} drafts from a draft head, and there is none at {}: pass --draft-head FILE, or \
             download the published head with: {}",
                path.display(),
                published::draft_head_command(files_dir, w4)
            );
        }
        Ok(())
    })
}

/// Say, for `doctor --batch-size auto`, that the automatic batch `size` it
/// plans is a run's of many pages: a run decodes at most as many pages
/// together as it reads, so a run of fewer pages plans fewer.
pub(super) fn note_doctor_batch_size(size: usize) {
    note!(
        "batch_size={size} is the automatic size for a run of at least {} pages; a run of fewer pages decodes at \
         most that many together",
        crate::head_screen::MAX_ROWS
    );
}

/// Warn, before the model loads from `plan`, of each choice that loads
/// weights looser than the pinned model: a checkpoint whose SHA-256 is not
/// checked, and fast-mode weights quantized round-to-nearest at load. `-q`
/// still shows both.
pub(super) fn warn_of_looser_weights(plan: &WeightsPlan) {
    if plan.allow_unverified_weights {
        warning!("unverified weights: skipping pinned checkpoint SHA-256 check (--allow-unverified-weights)");
    }
    if plan.mode == Some(Mode::Fast) && matches!(plan.source, WeightsSource::Checkpoint { rtn: true, .. }) {
        warning!("fast mode: quantizing round-to-nearest at load (--allow-rtn); the GPTQ overlay is closer to FP32");
    }
}

/// Refuse `written`, a file that `command` (`pack` or `trace`) would replace,
/// when it is one of `read`, the files the command reads: its model's, the
/// config file and the draft head.
fn check_written(command: &str, written: &Path, read: &[PathBuf]) -> Result<()> {
    if let Some(file) = read.iter().find(|file| sink::same_file(file, written)) {
        bail!(
            "{command} would write {}, which is {}, a file the command reads",
            written.display(),
            file.display()
        );
    }
    Ok(())
}

/// The file a trace writes its result to beside its `--output` (product
/// and `eval`): the same name with the extension `.json`.
pub(super) fn trace_result(output: &Path) -> PathBuf {
    output.with_extension("json")
}

/// Refuse a `trace` whose files would replace one another: an `--output`
/// with the extension `.json`, which is the name its result takes, and a
/// trace or result that is the fixture. `focr eval trace` checks the same.
/// A stdout that is one of them, where the result is printed, was refused
/// before ([`streams::complete`](super::streams::complete)).
pub(super) fn check_trace(fixture: &Path, output: &Path) -> Result<()> {
    let result = trace_result(output);
    ensure!(
        !sink::same_file(output, &result),
        "trace --output {} is where the trace's result goes; give the trace another extension",
        output.display()
    );
    if let Some(written) = [output, &result]
        .into_iter()
        .find(|file| sink::same_file(file, fixture))
    {
        bail!("trace would write {}, which is the --fixture file", written.display());
    }
    Ok(())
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
    sink::print_line(serde_json::to_string_pretty(
        &serde_json::json!({"config":model.config(),
        "weights_sha256":model.weights_sha256(),"load_ms":load_ms,"weights":plan.source,
        "profile":plan.profile,"mode":plan.mode}),
    )?)
}

/// `trace`: capture the tensors of the fixture, save them and the result,
/// and print the result.
fn trace_reference(runner: &Runner, trace: &TraceArgs) -> Result<()> {
    let mut tensors = TensorTrace::default();
    let result = runner.trace_reference(&trace.fixture, trace.max_new_tokens, &mut tensors)?;
    tensors.save(&trace.output)?;
    std::fs::write(trace_result(&trace.output), serde_json::to_vec_pretty(&result)?)?;
    sink::print_line(serde_json::to_string(&result)?)
}

/// The runner configuration the flags of `cli` ask for `command`. Traces stay
/// bit-comparable with the recorded references: the reference configuration
/// (platform exp, full head, no speculation) on every logical CPU.
/// Recognition uses the automatic one. The flags layer on top; the default
/// draft head is added later, where the model files are known.
pub(crate) fn runner_config(cli: &Cli, command: &ProductCommand) -> Result<RunnerConfig> {
    let base = if matches!(command, ProductCommand::Trace(_)) {
        RunnerConfig {
            threads: 0,
            ..RunnerConfig::reference()
        }
    } else {
        RunnerConfig::default()
    };
    let mut config = RunnerConfig {
        cache_layout: cli.product.cache_layout.unwrap_or(CacheLayout::Compact),
        weight_layout: cli.product.weight_layout.unwrap_or_default(),
        ..cli.runner.apply(base)?
    };
    if matches!(
        command,
        ProductCommand::Run(RunArgs {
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

#[cfg(test)]
mod request_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_trace_refuse_an_output_that_is_a_file_they_read() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, b"").unwrap();
            path
        };
        let refusal = |result: Result<()>| format!("{:#}", result.unwrap_err());
        // pack: the checkpoint's two files and its overlay, the tokenizer
        // files, or the packed file, under any spelling of the path.
        let plan = |source| WeightsPlan {
            allow_unverified_weights: false,
            source,
            mode: Some(Mode::NearExact),
            profile: Profile::W16_BODY_KV_Q16,
        };
        let checkpoint = plan(WeightsSource::Checkpoint {
            dir: dir.path().to_owned(),
            overlay: Some(file("overlay.safetensors")),
            rtn: false,
        });
        file("model.safetensors");
        let loaded = checkpoint.files(dir.path());
        for name in [
            "model.safetensors",
            "./config.json",
            "overlay.safetensors",
            "tokenizer_config.json",
        ] {
            let message = refusal(check_written("pack", &dir.path().join(name), &loaded));
            assert!(message.starts_with("pack would write "), "{message}");
            assert!(message.contains("a file the command reads"), "{message}");
        }
        check_written("pack", &dir.path().join("packed.safetensors"), &loaded).unwrap();
        let packed = plan(WeightsSource::Packed {
            path: file("near.safetensors"),
        })
        .files(dir.path());
        assert!(check_written("trace", &dir.path().join("./near.safetensors"), &packed).is_err());
        check_written("trace", &dir.path().join("fast.safetensors"), &packed).unwrap();
        // trace: the trace or the result beside it is the fixture, and a
        // trace named as its own result.
        let fixture = file("fixture.safetensors");
        let message = refusal(check_trace(&fixture, &dir.path().join("./fixture.safetensors")));
        assert!(message.contains("which is the --fixture file"), "{message}");
        let message = refusal(check_trace(&file("smoke.json"), &dir.path().join("smoke.safetensors")));
        assert!(message.contains("smoke.json, which is the --fixture file"), "{message}");
        let message = refusal(check_trace(&fixture, &dir.path().join("trace.json")));
        assert!(message.contains("give the trace another extension"), "{message}");
        check_trace(&fixture, &dir.path().join("trace.safetensors")).unwrap();
    }
}
