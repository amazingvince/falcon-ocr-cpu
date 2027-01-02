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
    args::{Cli, Format, ProductCommand, TraceArgs},
    config::Settings,
    lookup::{FolderCheck, LOCAL, Lookup},
    preflight::{Refusals, check_product_request, doctor_refusal},
    print_doctor,
    run::RunJob,
    sink, ui,
};
use crate::{
    CacheLayout, Mode, Model, Runner, RunnerConfig, WeightLayout,
    auto::{
        ModelRequest, WeightsPlan, draft_head_path, load_requested, model_files_dir, resolve_weights,
        with_default_draft_head,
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
    /// `run`: recognize the image of a checked job, shown on its status
    /// line from the model's load on.
    Recognize(Box<RunJob>, ui::Status),
}

/// Whether exact mode uses `Kv::F32Split` for `command` under `cli`
/// (bit-identical to compact, enabling speculation and ~7% faster decode):
/// exact recognition and `doctor` do whenever compact cache + unpacked
/// weights are active; traces and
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
            ensure!(
                mode != Some(Mode::Unified),
                "pack builds from the FP32 checkpoint and does not support --mode unified; unified packs are exported by QAT training"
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
    let own = mode.unwrap_or(Mode::Unified).profile(request.split_exact);
    Some(request.kv_cache.map_or(own, |kv| Profile::new(own.weights, kv)))
}

/// The model request of the product command `command` in `mode`
/// ([`command_mode`]) under the flags of `cli`, from the folder `model_dir`:
/// the weights the flags name, the split FP32 cache where
/// [`compute_split_exact`] says so, the checkpoint for `pack`, and the
/// tensor digests checked on load for `--verify-model-file` and always for
/// `inspect`. The command and doctor read their options from this request.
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
    let mode = command_mode(cli, command)?;
    // The request of every load the command makes: the lookup's, the
    // doctor's and the run's; the lookup replaces its folder.
    let local = model_request(cli, command, mode, Path::new(LOCAL));
    let base_config = runner_config(cli, command)?;
    // The mode of a --model-file is known once the file is read. Without
    // one the flags name the profile.
    let named_profile = flag_profile(&local);
    // A command that builds a runner or plans one refuses, before the
    // model is looked up, what the runner would refuse once it loaded: a
    // usage error (a team or prefill count above the pool) ends it, and
    // `doctor` reports any other as the reason there is no plan, as it does
    // a missing head.
    let refusal = match command {
        ProductCommand::Run(_) => {
            check_product_request(&base_config, named_profile)?;
            None
        }
        ProductCommand::Trace(trace) => {
            check_product_request(&base_config, named_profile)?;
            // The trace's files, which its flags alone decide.
            check_trace(&trace.fixture, &trace.output)?;
            None
        }
        ProductCommand::Doctor(_) => doctor_refusal(check_product_request(&base_config, named_profile))?,
        ProductCommand::Pack(_) => None,
        ProductCommand::Inspect => None,
    };
    // Decode the input before lookup, so an invalid image needs no model.
    let job = match command {
        ProductCommand::Run(run) => Some(Box::new(RunJob::new(run, settings.format(Format::Text))?)),
        _ => None,
    };
    // The mode determines which head is required, independently of the
    // folder. Use the same check for candidates and the final selection
    // (including explicit paths and newly downloaded files).
    let file_plan = local.model_file.map(|_| resolve_weights(&local));
    let draft_mode = file_plan
        .as_ref()
        .and_then(|plan| plan.as_ref().ok())
        .and_then(|plan| plan.mode.or_else(|| Mode::of_weights(plan.profile.weights)))
        .or(Mode::selected(mode, local.w4_artifact));
    let is_unified_file = local
        .model_file
        .is_some_and(|path| Model::is_unified_pack(path).unwrap_or(false));
    let is_unified_mode =
        is_unified_file || (local.model_file.is_none() && draft_mode.unwrap_or(Mode::Unified) == Mode::Unified);
    let required = (!is_unified_mode).then(|| required_heads(cli, draft_mode)).flatten();
    let check_heads = required.as_ref().map(|check| check as FolderCheck<'_>);
    // Recognition's status line starts before the lookup, so that a
    // download draws its bar there.
    let mut recognition = job.map(|job| (job, ui::Status::start()));
    let mut lookup = Lookup::of(settings, &local, file_plan, command, refusal.is_some(), check_heads);
    lookup.announce();
    if let Some((_, status)) = &recognition {
        lookup.download(status)?;
    }
    let request = ModelRequest {
        model_dir: &lookup.dir,
        ..local
    };
    // The published draft head next to the model files drafts unless a
    // drafter was chosen (traces run without speculation, so never use
    // it); `--drafter head` or `both` without --draft-head drafts from it.
    let explicit_drafter = cli.runner.drafter.is_some() || cli.runner.draft_head.is_some();
    let files_dir = model_files_dir(&request);
    let mut config = if is_unified_mode {
        base_config
    } else {
        with_default_draft_head(base_config, &files_dir, draft_mode, explicit_drafter)
    };
    apply_mode_defaults(&mut config, draft_mode, cli.runner.draft_confidence.is_none());
    let unified_pack_path = if is_unified_file {
        local.model_file.map(Path::to_path_buf)
    } else if is_unified_mode {
        Mode::Unified.packed_file_name().map(|name| lookup.dir.join(name))
    } else {
        None
    };
    if let Some(path) = &unified_pack_path {
        let has_draft = Model::unified_pack_has_draft_head(path).unwrap_or(false);
        apply_unified_config_defaults(&mut config, path, cli, has_draft);
    }
    if cli.model.unified_tau.is_some() {
        ensure!(
            is_unified_mode,
            "--unified-tau applies only to unified QAT packs (--mode unified or --model-file <unified_pack.safetensors>)"
        );
        if let ProductCommand::Run(run) = command {
            ensure!(
                matches!(run.max_dimension, None | Some(crate::MaxDimension::Auto)),
                "--unified-tau cannot be combined with explicit --max-dimension (use --max-dimension auto or omit it)"
            );
        }
    }
    let work = match command {
        ProductCommand::Doctor(doctor) => {
            // `doctor` reports a refusal, a missing head too, as the reason
            // there is no plan (the request's was checked before the lookup
            // above).
            let (weights, folder) = match lookup.resolve(&request) {
                Ok(plan) => (Some(plan), None),
                Err(error) => (None, Some(error)),
            };
            let named_weights = lookup.named_weights();
            let standing = Refusals {
                request: refusal,
                folder,
                head: check_heads.and_then(|check| check(&files_dir).err()),
            }
            .standing(lookup.warn_about_tokenizer());
            let format = settings.format(Format::Text);
            let report = settings.report(format);
            return print_doctor(
                &request,
                &config,
                format,
                doctor,
                Some(&lookup),
                Some(&report),
                standing,
                weights.as_ref().or(named_weights),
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
    let plan = lookup.resolve(&request)?;
    // A file `pack` or `trace` writes is none of those it reads: the
    // model's files, the config file and, for `trace`, the draft head the
    // runner loads.
    let mut read = plan.files(&lookup.dir);
    read.extend(settings.read_path().map(Path::to_owned));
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
    warn_of_looser_weights(&plan);
    // `inspect` verifies whatever it loads ([`model_request`]); a checkpoint
    // load always does.
    let start = Instant::now();
    let (model, unified_extras) = load_model_and_unified(&request, &plan).map_err(|error| lookup.unloadable(error))?;
    let work = match work {
        Work::Pack(output) => return pack(&model, output),
        Work::Inspect => return inspect(&model, &plan, start.elapsed().as_secs_f64() * 1000.),
        Work::Runner(work) => work,
    };
    let shared_draft = if let Some(extras) = &unified_extras
        && let WeightsSource::Packed { path } = &plan.source
        && config.draft_head.as_deref() == Some(path.as_path())
    {
        extras.shared_draft_head()
    } else {
        None
    };
    // The runner loads the tokenizer and the draft head from beside the
    // weights; a file of the lookup's folder that does not load says so.
    let tokenizer_dir = plan.source.tokenizer_dir(&lookup.dir);
    let mut runner = Runner::new_with_draft_head(model, &tokenizer_dir, config, shared_draft)
        .map_err(|error| lookup.unloadable(error))?;
    if let Some(extras) = unified_extras
        && let Some(tau) = unified_routing_tau(cli, command)
    {
        runner.set_unified_routing(extras, tau, 768);
    }
    // The load the banner and the trace line report: the weights, the
    // tokenizer and the draft head the banner names.
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    match work {
        RunnerWork::Recognize(job, status) => {
            // The banner and what goes where, and under -v the plan a row
            // per fact.
            note!("{}", ui::banner(runner.resolved(), load_ms / 1000.));
            note!("{}", job.flow());
            for line in ui::plan_lines(runner.resolved()) {
                detail!("{line}");
            }
            job.run(runner, status)
        }
        RunnerWork::Trace(trace) => {
            detail!("{} | loaded in {load_ms:.0} ms", runner.resolved());
            trace_reference(&runner, trace)
        }
    }
}

/// The check of the published heads the flags require, if any. The
/// lookup needs to know whether a head is required even before it has a
/// folder to check.
fn required_heads(cli: &Cli, draft_mode: Option<Mode>) -> Option<impl Fn(&Path) -> Result<()>> {
    let drafter = match (cli.runner.drafter, &cli.runner.draft_head) {
        (Some(Drafter::Head), None) => "head",
        (Some(Drafter::Both), None) => "both",
        _ => return None,
    };
    Some(move |files_dir: &Path| {
        let w4 = draft_mode == Some(Mode::W4);
        let path = draft_head_path(files_dir, w4);
        ensure!(
            path.is_file(),
            "--drafter {drafter} drafts from a draft head, and there is none at {}: pass --draft-head FILE, or \
             download the published head with: {}",
            path.display(),
            published::draft_head_command(files_dir, w4)
        );
        Ok(())
    })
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
pub(super) fn check_written(command: &str, written: &Path, read: &[PathBuf]) -> Result<()> {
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
/// before ([`streams::check`](super::streams::check)).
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
    sink::print(format_args!(
        "{}\n",
        serde_json::to_string_pretty(&serde_json::json!({"config":model.config(),
        "weights_sha256":model.weights_sha256(),"load_ms":load_ms,"weights":plan.source,
        "profile":plan.profile,"mode":plan.mode}),)?
    ))
}

/// `trace`: capture the tensors of the fixture, save them and the result,
/// and print the result.
fn trace_reference(runner: &Runner, trace: &TraceArgs) -> Result<()> {
    let mut tensors = TensorTrace::default();
    let result = runner.trace_reference(&trace.fixture, trace.max_new_tokens, &mut tensors)?;
    tensors.save(&trace.output)?;
    // Creating the trace exposes aliases on case-insensitive file systems.
    // Compare actual files before the JSON writer can replace the trace.
    check_trace(&trace.fixture, &trace.output)?;
    std::fs::write(trace_result(&trace.output), serde_json::to_vec_pretty(&result)?)?;
    sink::print(format_args!("{}\n", serde_json::to_string(&result)?))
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
    let config = RunnerConfig {
        batch_size: 1,
        document_drafts: false,
        cache_layout: cli.product.cache_layout.unwrap_or(CacheLayout::Compact),
        weight_layout: cli.product.weight_layout.unwrap_or_default(),
        ..cli.runner.apply(base)?
    };
    Ok(config)
}

/// Apply mode-specific defaults after the default draft head has been chosen:
/// `Mode::W4` uses `draft_confidence = 0.45` unless `--draft-confidence` was passed.
pub(crate) fn apply_mode_defaults(config: &mut RunnerConfig, mode: Option<Mode>, default_confidence: bool) {
    if mode == Some(Mode::W4) && default_confidence {
        config.draft_confidence = 0.45;
    }
}

/// Load a model from `plan`, returning [`crate::model::UnifiedExtras`] when
/// `plan.source` is a self-contained `falcon-ocr-unified-qat-v1` pack.
pub(super) fn load_model_and_unified(
    request: &ModelRequest<'_>,
    plan: &WeightsPlan,
) -> Result<(Arc<Model>, Option<Arc<crate::model::UnifiedExtras>>)> {
    if let WeightsSource::Packed { path } = &plan.source
        && Model::is_unified_pack(path).unwrap_or(false)
    {
        let (model, extras) = Model::load_unified_pack(path)?;
        return Ok((Arc::new(model), Some(Arc::new(extras))));
    }
    Ok((Arc::new(load_requested(request, plan)?), None))
}

/// Apply a unified pack's `W8A8` prefill, `0.45` draft confidence, and embedded
/// W4G32 EAGLE-3 draft head defaults unless explicitly overridden by CLI flags.
pub(super) fn apply_unified_config_defaults(
    config: &mut RunnerConfig,
    pack_path: &Path,
    cli: &Cli,
    has_embedded_draft: bool,
) {
    let explicit_prefill_proj = cli
        .runner
        .tune
        .iter()
        .any(|s| s.starts_with("prefill-projections=") || s.starts_with("prefill_projections="));
    if !explicit_prefill_proj {
        config.tuning.prefill_projections = crate::config::PrefillProjections::I8;
    }
    if cli.runner.draft_confidence.is_none() {
        config.draft_confidence = 0.45;
    }
    let wants_embedded = has_embedded_draft
        && config.speculation.is_some()
        && cli.runner.draft_head.is_none()
        && cli.runner.drafter != Some(Drafter::Ngram);
    if wants_embedded {
        if cli.runner.drafter.is_none() {
            config.drafter = Drafter::Both;
        }
        config.draft_head = Some(pack_path.to_path_buf());
    }
}

/// Return the learned `ResRouterMLP` threshold `tau` to activate when running a
/// unified pack: explicit `--unified-tau`, or `DEFAULT_UNIFIED_TAU` (`1.05`)
/// when `--max-dimension` is omitted or `auto` (`--max-dimension adaptive` keeps
/// the legacy heuristic pipeline; explicit fixed `--max-dimension 1536` runs dense).
pub(super) fn unified_routing_tau(cli: &Cli, command: &ProductCommand) -> Option<f32> {
    let ProductCommand::Run(run) = command else {
        return None;
    };
    if let Some(tau) = cli.model.unified_tau {
        return Some(tau);
    }
    if matches!(run.max_dimension, None | Some(crate::MaxDimension::Auto)) {
        return Some(crate::model::DEFAULT_UNIFIED_TAU);
    }
    None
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

    #[test]
    fn trace_refuses_actual_aliases_of_its_fixture_and_sidecar() {
        for (original, alias, refusal) in [
            ("fixture.st", "trace.st", "which is the --fixture file"),
            ("fixture.st", "trace.json", "which is the --fixture file"),
            ("trace.st", "trace.json", "give the trace another extension"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let fixture = dir.path().join("fixture.st");
            let output = dir.path().join("trace.st");
            std::fs::write(&fixture, b"fixture").unwrap();
            if original == "trace.st" {
                std::fs::write(&output, b"trace").unwrap();
            }
            std::fs::hard_link(dir.path().join(original), dir.path().join(alias)).unwrap();
            let earlier_output = std::fs::read(&output).ok();
            let message = format!("{:#}", check_trace(&fixture, &output).unwrap_err());
            assert!(message.contains(refusal), "{message}");
            assert_eq!(std::fs::read(&fixture).unwrap(), b"fixture");
            assert_eq!(std::fs::read(&output).ok(), earlier_output);
        }
    }

    #[test]
    fn trace_checks_case_aliases_after_creating_the_tensor_file() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = dir.path().join("fixture.st");
        let output = dir.path().join("Trace.JSON");
        let sidecar = trace_result(&output);
        std::fs::write(&fixture, b"fixture").unwrap();
        check_trace(&fixture, &output).unwrap();
        TensorTrace::default().save(&output).unwrap();
        // This alias exists only on a case-insensitive file system.
        if !sidecar.exists() {
            return;
        }
        let tensors = std::fs::read(&output).unwrap();
        let message = format!("{:#}", check_trace(&fixture, &output).unwrap_err());
        assert!(message.contains("give the trace another extension"), "{message}");
        assert_eq!(std::fs::read(&output).unwrap(), tensors);
        assert_eq!(std::fs::read(&sidecar).unwrap(), tensors);
        assert_eq!(std::fs::read(&fixture).unwrap(), b"fixture");
    }
}
