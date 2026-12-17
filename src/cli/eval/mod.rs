//! `focr eval`: the research commands. Any weights x KV profile on the
//! reference runner configuration: the router's choice (`route`), the
//! doctor for a profile, tensor traces, timed reports (`bench.rs`), GPTQ
//! calibration Grams (`gram.rs`) and teacher-forced agreement
//! (`agree.rs`). `batch` instead preserves product-mode settings for
//! continuous-batching and pipeline experiments. None is qualified for OCR quality.
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Result, ensure};
use clap::{ArgAction, Args, Subcommand};
use sha2::{Digest, Sha256};

use super::{
    RunnerArgs,
    args::{DoctorArgs, Format, ModelArgs, Usage, number_in},
    files::Named,
    preflight::{Refusals, check_runner_request, doctor_refusal},
    print_doctor, sink,
};
use crate::{
    GenerationOptions, Model, Runner, RunnerConfig,
    auto::{ModelRequest, auto_batch_size, load_requested, qat_profile_needs_weights, resolve_runner_weights},
    config::BatchSize,
    model::{MemoryReport, WeightsSource},
    quant::{Profile, Weights},
    trace::TensorTrace,
};

mod agree;
mod batch;
mod bench;
mod gram;
mod telemetry;

/// The flags and the subcommand of `focr eval`.
#[derive(Args)]
pub(crate) struct EvalArgs {
    /// The options only `eval` takes.
    #[command(flatten)]
    pub(crate) opts: EvalOptions,
    /// The research command to run.
    #[command(subcommand)]
    pub(crate) command: EvalCommand,
}

/// The options only `eval` takes; each of its subcommands accepts them.
/// Help heading: Profile.
#[derive(Args)]
#[command(next_help_heading = "Profile")]
pub(crate) struct EvalOptions {
    /// Weights x KV profile [default: reference, or the --model-file's own].
    #[arg(long, value_enum, global = true)]
    pub(crate) profile: Option<Profile>,
    /// Body matrices kept in FP32 whatever the W8 overlay holds, by name
    /// (comma-separated; `*` matches any characters), e.g.
    /// `layers.3.feed_forward.w2.weight` or `layers.3.*`.
    #[arg(long, value_name = "NAMES", value_delimiter = ',', global = true)]
    pub(crate) keep_fp32: Vec<String>,
    /// Round every checkpoint tensor to BF16 precision first (production
    /// serves BF16); arithmetic stays FP32.
    #[arg(long, global = true)]
    pub(crate) weights_bf16: bool,
    /// Requests decoded jointly: `1..=12`, or `auto` to size concurrency
    /// from this host's CPU cores, available RAM and model footprint
    /// [default: 1].
    #[arg(long, value_name = "N|auto", global = true, help_heading = "Performance")]
    pub(crate) batch_size: Option<BatchSize>,
    /// Draft from full 4-token matches on earlier pages of the same run.
    /// Outputs are unchanged [default: false; true for eval batch].
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = ArgAction::Set,
        global = true,
        help_heading = "Performance"
    )]
    pub(crate) document_drafts: Option<bool>,
}

/// The research commands.
#[derive(Subcommand)]
pub(crate) enum EvalCommand {
    /// Run product-mode batch experiments, writing ordered JSONL page records.
    /// Requires --model DIR; supports continuous batching and --pipeline.
    Batch(batch::BatchArgs),
    /// Report the host, model files and resolved research profile (JSON
    /// unless --text).
    Doctor(DoctorArgs),
    /// Print the resolution router's choice for each image (no model).
    ///
    /// One JSON line per image with the route and, with --statistics, the
    /// 26 image statistics.
    Route(RouteArgs),
    /// Time recognition on page images and write a telemetry report.
    Bench(bench::BenchArgs),
    /// Capture tensors from a GPU-exported fixture under this profile.
    Trace(TraceArgs),
    /// Accumulate the GPTQ calibration Grams over free-running pages.
    ///
    /// Runs the pages with the FP32 reference profile (the only one it
    /// accepts) and accumulates the mean `XᵀX` of every body projection
    /// input.
    CaptureGram(gram::CaptureGramArgs),
    /// Count the steps where this profile's greedy choice differs from a
    /// reference.
    ///
    /// Teacher-forces each page's reference tokens (from a `bench` report of
    /// the same pages) and counts the steps where this profile's greedy
    /// choice differs: a per-step fidelity measure that one early divergence
    /// cannot inflate.
    Agree(agree::AgreeArgs),
}

/// The flags of `eval route`.
#[derive(Args)]
pub(crate) struct RouteArgs {
    /// Input page images to route.
    #[arg(required = true)]
    images: Vec<PathBuf>,
    /// Include the 26 raw router image statistics in each JSON line.
    #[arg(long)]
    statistics: bool,
}

/// The flags of `eval trace`.
#[derive(Args)]
pub(crate) struct TraceArgs {
    /// The canonical `.safetensors` fixture of input patches and tokens.
    #[arg(long, value_name = "FILE")]
    fixture: PathBuf,
    /// Where to write the `.safetensors` tensor trace, with a JSON sidecar
    /// of the result beside it; neither may exist yet.
    #[arg(long, value_name = "FILE")]
    output: PathBuf,
    // Bounded as `focr trace` bounds it (`args::TraceArgs`).
    /// Number of output decode steps to trace.
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(0..=*GenerationOptions::NEW_TOKENS.end()),
        default_value_t = 4
    )]
    max_new_tokens: usize,
}

/// A research command that loads a model.
enum Job<'a> {
    /// `bench`.
    Bench(&'a bench::BenchArgs),
    /// `trace`.
    Trace(&'a TraceArgs),
    /// `capture-gram`.
    CaptureGram(&'a gram::CaptureGramArgs),
    /// `agree`.
    Agree(&'a agree::AgreeArgs),
}

/// A [`Job`] whose request was checked before the model loaded, with what
/// the check read that the job runs on.
enum Checked<'a> {
    /// `bench`.
    Bench(&'a bench::BenchArgs),
    /// `trace`.
    Trace(&'a TraceArgs),
    /// `capture-gram`.
    CaptureGram(&'a gram::CaptureGramArgs),
    /// `agree`, with its pages and their reference tokens.
    Agree(&'a agree::AgreeArgs, Vec<agree::Page>),
}

/// A loaded research model and its runner, with what the reports record
/// about them.
struct Session<'a> {
    /// The model files the command line named.
    model_args: &'a ModelArgs,
    /// The `eval` options.
    opts: &'a EvalOptions,
    /// The runner configuration.
    config: RunnerConfig,
    /// The loaded model.
    model: Arc<Model>,
    /// The runner over `model`.
    runner: Runner,
    /// The profile that runs (a model file's weights with --profile's KV).
    profile: Profile,
    /// Load and import time in milliseconds.
    load_ms: f64,
    /// Weight storage of `model`, taken before the runner was built.
    memory: MemoryReport,
}

/// Run the research command `eval` with the model files `model` and the
/// runner flags `runner`, over [`RunnerConfig::reference`]; `doctor` prints
/// in the output format of `settings` (JSON unless they say otherwise),
/// with the config file and the settings that `eval` reads (the other
/// commands write their own reports).
pub(super) fn execute(cli: &super::args::Cli, settings: &super::config::Settings, eval: &EvalArgs) -> Result<()> {
    if let EvalCommand::Batch(batch) = &eval.command {
        return batch::run(cli, &eval.opts, batch, settings);
    }
    let model = &cli.model;
    let runner = &cli.runner;
    let opts = &eval.opts;
    let job = match &eval.command {
        EvalCommand::Batch(_) => unreachable!("batch runs with product-mode defaults above"),
        EvalCommand::Route(route) => return route_pages(route),
        EvalCommand::Doctor(doctor) => {
            let format = settings.format(Format::Json);
            let mut config = runner_config(runner, opts)?;
            // What the commands refuse before they look at the model is the
            // reason there is no plan, as `focr doctor` reports it: only a
            // usage error ends the command. A profile the commands refuse
            // has no mode to recommend for.
            let (profile, request) = match check_loader_options(model, opts)
                .and_then(|()| run_profile(model.model_file.as_deref(), opts.profile))
            {
                Ok(profile) => (
                    Some(profile),
                    doctor_refusal(check_runner_request(&config, Some(profile)))?,
                ),
                // The other eval commands stop here, before runner checks.
                Err(refused) => (None, Some(refused)),
            };
            apply_auto_batch_size(&mut config, opts, profile);
            // The same report as `focr doctor`, for the weights
            // `Session::load` reads: a folder that cannot serve them (no
            // checkpoint, no tokenizer) is the reason there is no plan.
            let loader = loader_request(model, opts);
            let folder = if request.is_none() {
                resolve_runner_weights(&loader).err()
            } else {
                None
            };
            return print_doctor(
                &loader,
                &config,
                format,
                doctor,
                None,
                Some(&settings.report(format)),
                Refusals {
                    request,
                    folder,
                    ..Refusals::default()
                }
                .standing(false),
            );
        }
        EvalCommand::Bench(bench) => Job::Bench(bench),
        EvalCommand::Trace(trace) => Job::Trace(trace),
        EvalCommand::CaptureGram(gram) => Job::CaptureGram(gram),
        EvalCommand::Agree(agree) => Job::Agree(agree),
    };
    let mut config = checked_config(model, runner, opts)?;
    let profile = run_profile(model.model_file.as_deref(), opts.profile)?;
    // The checks of the runner configuration are the product commands'.
    check_runner_request(&config, Some(profile))?;
    apply_auto_batch_size(&mut config, opts, Some(profile));
    // Fail invalid output/options before model allocation and any recognition.
    let job = match job {
        Job::Bench(bench) => {
            bench.check()?;
            Checked::Bench(bench)
        }
        Job::CaptureGram(gram) => {
            gram.check(profile)?;
            Checked::CaptureGram(gram)
        }
        Job::Agree(agree) => Checked::Agree(agree, agree.check()?),
        Job::Trace(trace) => {
            ensure!(trace.fixture.is_file(), "missing fixture");
            for file in [&trace.output, &super::product::trace_result(&trace.output)] {
                sink::check_new_output("trace or sidecar", file)?;
            }
            super::product::check_trace(&trace.fixture, &trace.output)?;
            Checked::Trace(trace)
        }
    };
    let session = Session::load(model, opts, config)?;
    match job {
        Checked::Bench(bench) => bench::run(&session, bench),
        Checked::Trace(trace) => trace_profile(&session, trace),
        Checked::CaptureGram(gram) => gram::run(&session, gram),
        Checked::Agree(agree, pages) => agree::run(&session, agree, pages),
    }
}

/// The files `command` reads and writes, as its flags name them: the
/// images, reports, fixtures and outputs.
pub(super) fn files(command: &EvalCommand) -> Vec<Named> {
    let files = match command {
        EvalCommand::Batch(batch) => {
            let Some(paths) = &batch.paths else {
                return vec![
                    Named::UnreadableList(batch.list.clone()),
                    Named::File(batch.records.clone()),
                ];
            };
            let mut files = paths.clone();
            files.extend([batch.list.clone(), batch.records.clone()]);
            files
        }
        EvalCommand::Doctor(_) => Vec::new(),
        EvalCommand::Route(route) => route.images.clone(),
        EvalCommand::Bench(bench) => bench.files(),
        EvalCommand::Trace(trace) => {
            return vec![
                Named::File(trace.fixture.clone()),
                Named::TraceOutput(trace.output.clone()),
            ];
        }
        EvalCommand::CaptureGram(gram) => gram.files(),
        EvalCommand::Agree(agree) => agree.files(),
    };
    files.into_iter().map(Named::File).collect()
}

/// `eval route`: one JSON line per image with the router's choice.
fn route_pages(route: &RouteArgs) -> Result<()> {
    for path in &route.images {
        let (source, decode_ms) = crate::preprocess::decode_file(path)?;
        let capped = source.first_resize(64, crate::router::CAP)?;
        let route_choice = crate::router::route(&capped);
        let mut line = serde_json::json!({"path":path,"decode_ms":decode_ms,"route":route_choice});
        if route.statistics {
            let statistics: crate::router::Statistics = crate::router::statistics(&capped);
            line["statistics"] = statistics.to_vec().into();
        }
        sink::print(format_args!("{}\n", line))?;
    }
    Ok(())
}

/// The runner configuration of the commands that use one: the flags over
/// the reference configuration, refused when `--threads 0` asks for every
/// logical CPU (a usage error) or when a checkpoint loader option meets a
/// kernel-ready file. The flags' own ranges are their parsers'.
fn checked_config(model: &ModelArgs, runner: &RunnerArgs, opts: &EvalOptions) -> Result<RunnerConfig> {
    let config = runner_config(runner, opts)?;
    check_loader_options(model, opts)?;
    Ok(config)
}

/// The runner configuration of `runner` over the reference one, refused
/// (as a usage error) when `--threads 0` asks for every logical CPU.
fn runner_config(runner: &RunnerArgs, opts: &EvalOptions) -> Result<RunnerConfig> {
    let base = RunnerConfig::reference();
    let mut config = runner.apply(RunnerConfig {
        batch_size: match opts.batch_size {
            Some(BatchSize::Fixed(n)) => n,
            Some(BatchSize::Auto) | None => base.batch_size,
        },
        document_drafts: opts.document_drafts.unwrap_or(base.document_drafts),
        ..base
    })?;
    // Resolve an automatic batch for the initial request check; the
    // profile-specific choice is applied once the weights are known.
    apply_auto_batch_size(&mut config, opts, None);
    ensure!(
        config.threads > 0,
        Usage(
            "eval takes an explicit thread count, and --threads 0 asks for every logical CPU; give --threads N"
                .to_owned()
        )
    );
    Ok(config)
}

/// Refuse a checkpoint loader option that meets a kernel-ready file: the
/// file carries its own weights, so the option would be ignored while the
/// reports record it.
fn check_loader_options(model: &ModelArgs, opts: &EvalOptions) -> Result<()> {
    ensure!(
        model.model_file.is_none() || (model.w8_artifact.is_none() && opts.keep_fp32.is_empty() && !opts.weights_bf16),
        "--w8-artifact, --keep-fp32 and --weights-bf16 apply to the checkpoint loader, not to --model-file"
    );
    Ok(())
}

/// Set `config`'s batch size to the automatic size ([`auto_batch_size`])
/// for `profile` (a mode's own, if it is one) when `--batch-size auto` asked
/// for it. `eval doctor` and the `eval` commands that run share it, and
/// neither caps the size at a page count, so the report names the batch
/// size the run uses.
fn apply_auto_batch_size(config: &mut RunnerConfig, opts: &EvalOptions, profile: Option<Profile>) {
    let mode = profile.and_then(crate::Mode::of_profile);
    if let Some(size) = auto_batch_size(config, opts.batch_size, false, mode, None) {
        config.batch_size = size;
    }
}

/// What the research loader reads, as a model request: this profile (a model
/// file's weights with --profile's KV cache; an 8-bit profile takes only the
/// overlay --w8-artifact names), whether `--verify-model-file` checks the
/// file's tensors, and the checkpoint options --keep-fp32 and
/// --weights-bf16. `eval doctor` reports it and [`Session::load`] resolves
/// and loads it the same way ([`resolve_weights`], [`load_requested`]), so
/// that the report is of the weights the commands load.
pub(super) fn loader_request<'a>(model: &'a ModelArgs, opts: &'a EvalOptions) -> ModelRequest<'a> {
    ModelRequest {
        model_dir: model.eval_dir(),
        model_file: model.model_file.as_deref(),
        profile: opts
            .profile
            .or(model.model_file.is_none().then_some(Profile::REFERENCE)),
        w8_artifact: model.w8_artifact.as_deref(),
        allow_research: true,
        kv_cache: opts.profile.map(|p| p.kv),
        verify: model.verify_model_file,
        keep_fp32: &opts.keep_fp32,
        weights_bf16: opts.weights_bf16,
        ..Default::default()
    }
}

impl<'a> Session<'a> {
    /// Load the model of [`loader_request`] (a kernel-ready file with the
    /// profile's KV cache, or the checkpoint with the loader options) as
    /// `eval doctor --load` does, and build its runner. An 8-bit profile
    /// without --w8-artifact quantizes round-to-nearest, with a warning.
    fn load(model_args: &'a ModelArgs, opts: &'a EvalOptions, config: RunnerConfig) -> Result<Self> {
        let request = loader_request(model_args, opts);
        let plan = resolve_runner_weights(&request)?;
        let started = Instant::now();
        let model = Arc::new(load_requested(&request, &plan)?);
        let load_ms = started.elapsed().as_secs_f64() * 1000.0;
        // The folder's default overlay is fast mode's: an 8-bit profile uses
        // only the one --w8-artifact names.
        if matches!(model.source(), WeightsSource::Checkpoint { rtn: true, .. }) {
            warning!(
                "{}: quantized round-to-nearest at load; --w8-artifact names a GPTQ overlay, which is closer to FP32",
                model.profile().label()
            );
        }
        let memory = model.memory_report();
        let tokenizer_dir = model.source().tokenizer_dir(model_args.eval_dir());
        let runner = Runner::new(model.clone(), &tokenizer_dir, config.clone())?;
        // Reports name the profile that runs (a model file's, with --profile's KV).
        let profile = model.profile();
        note!(
            "profile={} load/import={:.1}ms; experimental quality is NOT qualified",
            profile.label(),
            load_ms
        );
        Ok(Self {
            model_args,
            opts,
            config,
            model,
            runner,
            profile,
            load_ms,
            memory,
        })
    }
}

/// `eval trace`: capture the tensors of the fixture under the profile and
/// write them with a JSON sidecar.
fn trace_profile(session: &Session<'_>, trace: &TraceArgs) -> Result<()> {
    let mut tensors = TensorTrace::default();
    let result = session
        .runner
        .trace_reference(&trace.fixture, trace.max_new_tokens, &mut tensors)?;
    if let Some(parent) = trace.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    for file in [&trace.output, &super::product::trace_result(&trace.output)] {
        sink::check_new_output("trace or sidecar", file)?;
    }
    tensors.save(&trace.output)?;
    super::product::check_trace(&trace.fixture, &trace.output)?;
    write_new(
        &super::product::trace_result(&trace.output),
        &serde_json::json!({"profile":session.profile,"model_file":session.model_args.model_file,
            "quality_qualified":false,"output":result,"memory_policy":session.memory}),
    )
}

/// Page directory name of an input image path (the corpus page ID), read
/// with `/` or `\` separators, so a report written on Windows matches on any
/// host.
fn page_id(path: &Path) -> String {
    let path = path.to_string_lossy();
    let mut parts = path.rsplit(['/', '\\']);
    parts.next();
    parts.next().unwrap_or_default().to_owned()
}

/// Compute the hex-encoded SHA-256 digest of `path`.
fn digest(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

/// The profile a run uses: `requested` (default `reference`) or, with a
/// kernel-ready `model_file`, the file's weights with `requested`'s KV cache
/// (a requested profile must name the file's weights).
fn run_profile(model_file: Option<&Path>, requested: Option<Profile>) -> Result<Profile> {
    let Some(path) = model_file else {
        let profile = requested.unwrap_or(Profile::REFERENCE);
        if profile.weights == Weights::Int4 {
            return Err(qat_profile_needs_weights(profile));
        }
        return Ok(profile);
    };
    let recorded = Model::packed_profile(path)?;
    let Some(profile) = requested else {
        return Ok(recorded);
    };
    ensure!(
        profile.weights == recorded.weights,
        "{} holds {} weights, not those of --profile {}",
        path.display(),
        recorded.label(),
        profile.label()
    );
    Ok(profile)
}

/// Serialize `value` as pretty JSON to a newly created file at `path`.
fn write_new(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    Ok(())
}

/// Check that every image in `images` is a file.
fn check_images(images: &[PathBuf]) -> Result<()> {
    for p in images {
        ensure!(p.is_file(), "missing image {}", p.display());
    }
    Ok(())
}

#[cfg(test)]
mod request_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_ids_read_either_separator() {
        for path in [
            "artifacts/corpus/v3/4a756837/canonical-rgb.png",
            r"artifacts\corpus\v3\4a756837\canonical-rgb.png",
        ] {
            assert_eq!(page_id(Path::new(path)), "4a756837");
        }
        assert_eq!(page_id(Path::new("canonical-rgb.png")), "");
    }

    /// A kernel-ready file header naming `profile` (no tensor is read).
    fn packed_file(dir: &Path, profile: Profile) -> PathBuf {
        let path = dir.join(format!("{}.safetensors", profile.label()));
        let data = [0_u8; 4];
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &data).unwrap();
        let metadata = std::collections::HashMap::from([
            ("format".to_owned(), crate::model::PACKED_FORMAT.to_owned()),
            ("profile".to_owned(), profile.label().to_owned()),
        ]);
        safetensors::serialize_to_file(vec![("t", view)], Some(metadata), &path).unwrap();
        path
    }

    #[test]
    fn a_model_file_runs_its_weights_with_the_requested_kv_cache() {
        let dir = tempfile::tempdir().unwrap();
        let fast = packed_file(dir.path(), Profile::W8_BODY_KV_Q8);
        assert_eq!(run_profile(None, None).unwrap(), Profile::REFERENCE);
        assert_eq!(run_profile(None, Some(Profile::KV_Q8)).unwrap(), Profile::KV_Q8);
        assert_eq!(run_profile(None, Some(Profile::KV_Q8R)).unwrap(), Profile::KV_Q8R);
        assert_eq!(run_profile(Some(&fast), None).unwrap(), Profile::W8_BODY_KV_Q8);
        assert_eq!(
            run_profile(Some(&fast), Some(Profile::W8_BODY_KV_Q16)).unwrap(),
            Profile::W8_BODY_KV_Q16
        );
        assert_eq!(
            run_profile(Some(&fast), Some(Profile::W8_BODY_KV_Q8R)).unwrap(),
            Profile::W8_BODY_KV_Q8R
        );
        let error = run_profile(Some(&fast), Some(Profile::W16_BODY_KV_Q8))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("w8-body-kv-q8 weights, not those of --profile w16-body-kv-q8"),
            "{error}"
        );
        let error = run_profile(Some(&fast), Some(Profile::W16_BODY_KV_Q8R))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("w8-body-kv-q8 weights, not those of --profile w16-body-kv-q8r"),
            "{error}"
        );
    }
}
