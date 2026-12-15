//! The arguments of the command line: the model files every command reads
//! (`ModelArgs`), the weight and cache choices of the product commands
//! (`ProductArgs`), the runner flags, recognition without a subcommand, and
//! the subcommands with their own flags. [`parse`] turns them into an
//! [`Action`] and makes the checks the parser cannot.
use std::{ffi::OsString, path::PathBuf};

use clap::{
    ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand,
    error::{ContextKind, ContextValue, ErrorKind},
};

use super::{
    RunnerArgs,
    eval::EvalArgs,
    input::{self, StdinKind},
    ui::DisplayArgs,
};
use crate::{CacheLayout, MaxDimension, Mode, WeightLayout, preprocess::BlankPatchPrune, quant::Kv};

/// Top-level `focr` command-line interface. Help and usage say `focr` under
/// either executable name. Page images without a subcommand run `run`.
#[derive(Parser)]
#[command(
    name = "focr",
    bin_name = "focr",
    version,
    about = "Falcon-OCR v1.5 CPU runner",
    subcommand_negates_reqs = true,
    override_usage = "focr [OPTIONS] [IMAGES]...\n       focr [OPTIONS] <COMMAND>"
)]
pub(crate) struct Cli {
    /// The model files, for every command.
    #[command(flatten)]
    pub(crate) model: ModelArgs,
    /// The weights and cache of the product commands.
    #[command(flatten)]
    pub(crate) product: ProductArgs,
    /// Shared runner thread, backend, speculation, and tuning flags.
    #[command(flatten)]
    pub(crate) runner: RunnerArgs,
    /// What every command prints on stdout.
    #[command(flatten)]
    pub(crate) ui: UiArgs,
    /// How the lines on stderr show: --color, -q and -v.
    #[command(flatten)]
    pub(crate) display: DisplayArgs,
    /// Recognition without the `run` subcommand: `Some` when one of its
    /// arguments was given.
    #[command(flatten)]
    pub(crate) run: Option<RunArgs>,
    /// Subcommand to execute.
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

/// What the command line asks for, once its two forms of recognition are
/// one.
pub(crate) enum Action {
    /// A product command; `bare` when it is `run` given without the
    /// subcommand (`focr page.png`).
    Product {
        /// The command.
        command: ProductCommand,
        /// Whether `run` was implied by page images alone.
        bare: bool,
    },
    /// `focr eval`.
    Eval(EvalArgs),
}

impl Action {
    /// A line to print after a failure: for a bare `run` whose only input
    /// is missing and reads like a mistyped subcommand ([`subcommand_tip`]).
    pub(crate) fn tip(&self) -> Option<String> {
        match self {
            Action::Product {
                command: ProductCommand::Run(run),
                bare: true,
            } => subcommand_tip(run),
            _ => None,
        }
    }
}

/// Parse `args` (the program name first) into the flags and the [`Action`]:
/// clap's own errors first, then the checks it cannot make (recognition
/// flags before a subcommand, `--text` and `--json` on both sides of one, a
/// product-only flag under `eval`, `--kv-cache` outside `run` and `doctor`,
/// and recognition with no input). Every error here is a usage error, which
/// exits 2; help and version come back as errors that exit 0.
pub(crate) fn parse<I, T>(args: I) -> Result<(Cli, Action), clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    parse_with(args, input::stdin_kind)
}

/// [`parse`], with `stdin` saying what the process's stdin is. It is asked
/// only for recognition with neither images nor `--list`, which then reads
/// stdin as `-` does when it is piped or redirected ([`StdinKind::Data`])
/// and is a usage error otherwise, so that a run whose stdin is a
/// terminal, `/dev/null` or closed never waits on it.
pub(crate) fn parse_with<I, T>(args: I, stdin: impl FnOnce() -> StdinKind) -> Result<(Cli, Action), clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let mut command = Cli::command();
    let matches = command.try_get_matches_from_mut(&args)?;
    // The errors from here on follow --color; clap's own parse errors, help
    // and version cannot, as --color is unknown until the parse succeeds.
    let color = matches.get_one::<clap::ColorChoice>("color").copied();
    let mut command = command.color(color.unwrap_or_default());
    let mut cli = Cli::from_arg_matches(&matches).map_err(|error| error.format(&mut command))?;
    cli.display.settle(&args);
    let mut action = match (cli.run.take(), cli.command.take()) {
        (Some(_), Some(_)) => {
            let message = format!(
                "{} is a recognition option and cannot precede the {} subcommand; recognize with \
                 `focr [OPTIONS] [IMAGES]...` or `focr run [OPTIONS] [IMAGES]...`",
                first_run_flag(&command, &matches),
                matches.subcommand_name().unwrap_or_default()
            );
            return Err(command.error(ErrorKind::ArgumentConflict, message));
        }
        // Recognition without the subcommand: with arguments of its own, or
        // with none at all (then with their defaults).
        (run, None) => {
            let run = match run {
                Some(run) => run,
                None => RunArgs::from_arg_matches(&matches).map_err(|error| error.format(&mut command))?,
            };
            Action::Product {
                command: ProductCommand::Run(run),
                bare: true,
            }
        }
        (None, Some(Command::Product(product))) => Action::Product {
            command: product,
            bare: false,
        },
        (None, Some(Command::Eval(eval))) => Action::Eval(eval),
    };
    // Within one side the last of the two wins (`overrides_with_all`);
    // clap copies a global flag across the subcommand, so both are set only
    // when they were given on different sides.
    if cli.ui.text && cli.ui.json {
        return Err(command.error(
            ErrorKind::ArgumentConflict,
            "--text and --json were given on both sides of the subcommand; give one of them",
        ));
    }
    let scope =
        match &action {
            Action::Eval(_) => cli.product.given().map(|flag| {
                format!("{flag} applies to the product commands; eval chooses its weights and KV cache with --profile")
            }),
            Action::Product {
                command: ProductCommand::Run(_) | ProductCommand::Doctor(_),
                ..
            } => None,
            Action::Product { .. } => cli.product.kv_cache.is_some().then(|| {
                "--kv-cache applies to run and doctor; trace, pack and inspect use the mode's own cache".into()
            }),
        };
    if let Some(message) = scope {
        return Err(command.error(ErrorKind::ArgumentConflict, message));
    }
    if let Action::Product {
        command: ProductCommand::Run(run),
        ..
    } = &mut action
        && run.images.is_empty()
        && run.list.is_none()
    {
        if stdin() != StdinKind::Data {
            return Err(command.error(
                ErrorKind::MissingRequiredArgument,
                "no input: give page images or --list FILE, pipe in an image or a list of image paths \
                 (`focr < page.png`), or name a subcommand",
            ));
        }
        run.images.push(PathBuf::from("-"));
    }
    Ok((cli, action))
}

/// The first recognition argument given at the top level, as the command
/// line spells it (`--list`, or `<IMAGES>` for the positional).
fn first_run_flag(command: &clap::Command, matches: &ArgMatches) -> String {
    let group = <RunArgs as Args>::group_id().expect("RunArgs has an argument group");
    let Some(id) = matches
        .get_many::<clap::Id>(group.as_str())
        .and_then(|mut ids| ids.next())
    else {
        return "a recognition option".to_owned();
    };
    match command.get_arguments().find(|arg| arg.get_id() == id) {
        Some(arg) => match arg.get_long() {
            Some(long) => format!("--{long}"),
            None => format!("<{}>", id.as_str().to_uppercase()),
        },
        None => id.to_string(),
    }
}

/// A tip for `focr WORD` when `WORD`, the only input, does not exist and is
/// a bare word (no path separator, no extension), so likely a mistyped
/// subcommand: the subcommand clap would suggest for it, or else the list
/// of subcommands.
pub(crate) fn subcommand_tip(run: &RunArgs) -> Option<String> {
    let [image] = run.images.as_slice() else {
        return None;
    };
    let word = image.to_str()?;
    if run.list.is_some() || word == "-" || word.contains(['/', '\\']) || image.extension().is_some() || image.exists()
    {
        return None;
    }
    let cli = Cli::command();
    // clap suggests a subcommand only when no positional takes the word, so
    // ask a command that has the same subcommands and no arguments.
    let probe = clap::Command::new("focr").subcommands(cli.get_subcommands().cloned());
    let suggested = match probe.try_get_matches_from(["focr", word]) {
        Err(error) => match error.get(ContextKind::SuggestedSubcommand) {
            Some(ContextValue::Strings(names)) => names.first().cloned(),
            _ => None,
        },
        Ok(_) => None,
    };
    Some(match suggested {
        Some(name) => format!("tip: no file named '{word}'; a similar subcommand exists: '{name}'"),
        None => {
            let names: Vec<&str> = cli.get_subcommands().map(clap::Command::get_name).collect();
            format!("tip: no file named '{word}'; the subcommands are {}", names.join(", "))
        }
    })
}

/// The model files: where every command, `eval` included, reads the
/// weights and the tokenizer.
#[derive(Args)]
pub(crate) struct ModelArgs {
    /// Model directory: the FP32 checkpoint and/or the published kernel-ready
    /// files (fp32, int16-g64, int8-gptq-g64 or experimental int4-qat-g32),
    /// with the tokenizer and the GPTQ overlay.
    #[arg(
        id = "model",
        long = "model",
        value_name = "MODEL",
        default_value = "artifacts/model",
        global = true
    )]
    pub(crate) dir: PathBuf,
    /// Kernel-ready model file written by `pack` (exact, near-exact, fast or
    /// experimental w4; the file decides the mode). Mapped and used in place:
    /// fast startup, no FP32 checkpoint needed. The tokenizer is read from the
    /// file's folder when it holds tokenizer.json, otherwise from --model.
    /// Under `eval`, the file's weights run with the KV cache of --profile
    /// when one is given (it must name the file's weights).
    #[arg(long, global = true)]
    pub(crate) model_file: Option<PathBuf>,
    /// W8 overlay for `--mode fast` [default: `<model>/w8-gptq.safetensors`,
    /// built by tools/make_gptq_overlay.sh]. Applied to the FP32 checkpoint;
    /// given explicitly, it is used even when --model holds a packed fast file.
    /// Under `eval`, the overlay of an 8-bit --profile, which otherwise
    /// quantizes round-to-nearest (custom overlays: tools/convert_w8.py).
    #[arg(long, global = true)]
    pub(crate) w8_artifact: Option<PathBuf>,
    /// Check every tensor of the kernel-ready file that loads (--model-file,
    /// or the mode's file in --model) against its recorded digest first.
    #[arg(long, global = true)]
    pub(crate) verify_model_file: bool,
}

/// The weight and cache choices of the product commands; `eval` refuses
/// them ([`parse`]) and takes `--profile` instead.
#[derive(Args)]
pub(crate) struct ProductArgs {
    /// What to optimize for [default: near-exact]. Loads the kernel-ready
    /// file for the mode from --model when present, otherwise the FP32
    /// checkpoint. Near-exact and fast quantize at load (fast needs the
    /// GPTQ overlay); experimental `w4` requires the packed QAT file
    /// (`falcon-ocr-v1.5-int4-qat-g32.safetensors`).
    #[arg(long, value_enum, global = true)]
    pub(crate) mode: Option<Mode>,
    /// Let `--mode fast` quantize round-to-nearest at load when no GPTQ
    /// overlay exists (about three times the changed tokens of GPTQ).
    #[arg(long, global = true)]
    pub(crate) allow_rtn: bool,
    /// KV cache layout [default: compact].
    #[arg(long, value_enum, global = true, hide = true)]
    pub(crate) cache_layout: Option<CacheLayout>,
    /// Experimental extra weight copy for AVX2 batch decode; prefill/row1
    /// unchanged [default: unpacked].
    #[arg(long, value_enum, global = true, hide = true)]
    pub(crate) weight_layout: Option<WeightLayout>,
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
}

impl ProductArgs {
    /// The first of these flags the command line gives, by its name.
    pub(crate) fn given(&self) -> Option<&'static str> {
        [
            (self.mode.is_some(), "--mode"),
            (self.allow_rtn, "--allow-rtn"),
            (self.cache_layout.is_some(), "--cache-layout"),
            (self.weight_layout.is_some(), "--weight-layout"),
            (self.kv_cache.is_some(), "--kv-cache"),
            (self.w4_artifact.is_some(), "--w4-artifact"),
            (self.allow_unverified_weights, "--allow-unverified-weights"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
}

/// What every command prints on stdout: text or JSON. Each command has its
/// own default ([`UiArgs::format`]).
#[derive(Args)]
pub(crate) struct UiArgs {
    /// Print text: each page's recognized text (the default) and the
    /// doctor's report (the default of `doctor`, not of `eval doctor`).
    #[arg(long, global = true, overrides_with_all = ["text", "json"])]
    pub(crate) text: bool,
    /// Print JSON: one record per page (its text, token ids, stop reason,
    /// timings and plan) and the doctor's report.
    #[arg(long, global = true, overrides_with_all = ["text", "json"])]
    pub(crate) json: bool,
}

impl UiArgs {
    /// The format `--text` or `--json` asks for, else `default`.
    pub(crate) fn format(&self, default: Format) -> Format {
        match (self.text, self.json) {
            (_, true) => Format::Json,
            (true, false) => Format::Text,
            (false, false) => default,
        }
    }
}

/// What a command prints for a page or a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    /// Plain text: a page's recognized text, or the report for people.
    Text,
    /// JSON: a page's record, or the report as an object.
    Json,
}

/// Subcommands supported by `focr`.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// A product command.
    #[command(flatten)]
    Product(ProductCommand),
    /// Research commands (UNQUALIFIED): any weights x KV profile, timed
    /// benchmarks, teacher-forced agreement, traces and GPTQ calibration.
    ///
    /// The runner flags start from the reference configuration (16 threads,
    /// full head, exact exp, a pool-sized decode team, no speculation and no
    /// repetition stop), and --model-file keeps the file's weights with the
    /// KV cache of --profile.
    Eval(EvalArgs),
}

/// The product commands: the ones that recognize pages, report the plan
/// and handle the model files.
#[derive(Subcommand)]
pub(crate) enum ProductCommand {
    /// What `auto` does here: the host, the model files found and the plan
    /// the other flags produce, as a report (--json: as JSON). Reads no
    /// tensors unless --load.
    Doctor(DoctorArgs),
    /// Load and verify the model the flags select, then print what it is.
    ///
    /// Verifies the checkpoint's pinned hash, or every tensor digest of a
    /// kernel-ready file, and prints the model config, weights digest, source,
    /// profile and mode as JSON.
    Inspect,
    /// Write a kernel-ready model file for --mode exact, near-exact (default),
    /// fast or w4.
    Pack(PackArgs),
    /// Recognize full-page PNG/JPEG images: each page's text (--json: its
    /// JSON record), in input order, each printed as soon as its page and
    /// every earlier one are done.
    ///
    /// Page images without the subcommand (`focr page.png`) run it too.
    Run(RunArgs),
    /// Capture tensors using canonical GPU-exported input patches.
    Trace(TraceArgs),
}

/// The flags of `doctor` and `eval doctor`.
#[derive(Args)]
pub(crate) struct DoctorArgs {
    /// Load the model (timed) and build the screened head.
    #[arg(long)]
    pub(crate) load: bool,
    /// Measure memory read bandwidth (up to 512 MB, five passes) and the
    /// decode floor it implies for the plan.
    #[arg(long)]
    pub(crate) probe: bool,
}

/// The flags of `pack`.
#[derive(Args)]
pub(crate) struct PackArgs {
    /// Output path for the kernel-ready `.safetensors` file.
    #[arg(long)]
    pub(crate) output: PathBuf,
}

/// The inputs and flags of `run`, and of recognition without the
/// subcommand.
#[derive(Args)]
#[command(group(clap::ArgGroup::new("pipelined").args(["pipeline", "adaptive"]).multiple(true)))]
pub(crate) struct RunArgs {
    /// Page images, in order. `-` reads stdin: one PNG or JPEG image (then
    /// the only input), or a list of image paths as --list reads. With
    /// neither images nor --list, a piped or redirected stdin is read as
    /// `-` (`focr < page.png`, `ls *.png | focr`).
    pub(crate) images: Vec<PathBuf>,
    /// Also read input paths from FILE (`-`: stdin), after the positional
    /// images: one per line; blank lines and lines starting with `#` are
    /// skipped; relative paths resolve against the current directory.
    #[arg(long, value_name = "FILE")]
    pub(crate) list: Option<PathBuf>,
    /// Output token cap [default: 8192, lowered with a warning when the
    /// page's input tokens leave less room in the 16384-token context; an
    /// explicit value that does not fit is an error].
    #[arg(long)]
    pub(crate) max_new_tokens: Option<usize>,
    /// Smallest side in pixels: the first resize scales a page with a
    /// side below it so that its shorter side is this, then caps its
    /// longer side at --max-dimension.
    #[arg(long, default_value_t = 64)]
    pub(crate) min_dimension: u32,
    /// Resolution cap in pixels, `auto` (standard 3-tier `{768, 1024, 1536}`
    /// router), or `adaptive` (4-tier `{768, 1024, 1280, 1536}` resolution +
    /// per-page blank-patch pruning router with crop-first scale awareness)
    /// [default: 1536, or `adaptive` under `--adaptive`].
    /// Routed pages rerun at dense 1536 on repetition or length stops.
    #[arg(long)]
    pub(crate) max_dimension: Option<MaxDimension>,
    /// Adaptive throughput pipeline: enables `--max-dimension adaptive`,
    /// `--crop-margins=24` (unless `--crop-margins` or `--no-crop-margins`
    /// was given), and `--pipeline` overlapped prefill/decode in one flag.
    #[arg(long)]
    pub(crate) adaptive: bool,
    /// Cut blank page margins after the first resize, keeping PAD pixels
    /// around the content: `--crop-margins` keeps 24, `--crop-margins=PAD`
    /// (with `=`) sets PAD. Fewer image tokens, text at the same size.
    /// Changes the model input, so off by default; each result reports
    /// its crop (docs/MODES.md).
    #[arg(long, value_name = "PAD", num_args = 0..=1, require_equals = true, default_missing_value = "24")]
    pub(crate) crop_margins: Option<u32>,
    /// Disable margin cropping even when `--adaptive` is active.
    #[arg(long, conflicts_with = "crop_margins")]
    pub(crate) no_crop_margins: bool,
    /// Prune blank-background 16x16 patches while keeping exact 2D spatial
    /// RoPE positions: `safe`, `aggressive` or `scan-safe` (for tinted,
    /// colored or vignetted scans). Changes the model input and output,
    /// so off by default; each result reports `pruned_patches`.
    #[arg(long, value_enum)]
    pub(crate) prune_patches: Option<BlankPatchPrune>,
    /// Write what stdout would get to FILE instead, replacing FILE once the
    /// model has loaded. Text pages are separated by a form-feed line, as
    /// on a pipe.
    #[arg(short = 'o', long, value_name = "FILE", conflicts_with = "output_dir")]
    pub(crate) output: Option<PathBuf>,
    /// Write each page to its own file in DIR (created if missing), named
    /// after its input: `<name>.txt` holds its text, or `<name>.json` its
    /// record with --json. Inputs must have distinct names.
    #[arg(long, value_name = "DIR")]
    pub(crate) output_dir: Option<PathBuf>,
    /// Also append each page's JSON record to FILE, flushed after every
    /// page, whatever stdout shows. An existing FILE must hold only
    /// records; a last record cut short by a crash is removed first.
    #[arg(long, value_name = "FILE")]
    pub(crate) records: Option<PathBuf>,
    /// Skip inputs that already have a successful record in the --records
    /// file (a page whose record was cut short by a crash runs again),
    /// and take over the finished pages that an interrupted --escalate
    /// run saved in FILE.held instead of reading them again.
    #[arg(long, requires = "records")]
    pub(crate) resume: bool,
    /// Go on past a page that fails: its error goes to stderr, and its
    /// {"path", "page", "error"} record to the --records file and, with
    /// --json, to stdout (a text page on a pipe or file stays as an empty
    /// page). The exit code is non-zero at the end if any page failed.
    /// Without it the run stops at the first failing page. Either way an
    /// input the run reads (any but those --resume skips) that is missing
    /// or not a PNG or JPEG stops the run before the model loads.
    #[arg(long)]
    pub(crate) keep_going: bool,
    /// Read, prepare and prefill the next page while the current pages
    /// decode (tokens unchanged).
    #[arg(long)]
    pub(crate) pipeline: bool,
    /// Threads that prefill the next page with --pipeline or --adaptive, at most
    /// --threads [default: --threads minus the decode team, an automatic
    /// team then taking at most half of 3 or more --threads; when that
    /// leaves fewer than 2, pages prefill between decodes instead]. Given
    /// explicitly, it leaves an automatic team unlimited.
    #[arg(long, requires = "pipelined")]
    pub(crate) prefill_threads: Option<usize>,
    /// Reread fast-mode or w4-mode pages that the repetition stop ended
    /// with the near-exact model (loaded when first needed; the packed
    /// near-exact file, else the checkpoint).
    #[arg(long)]
    pub(crate) escalate: bool,
}

/// The flags of `trace`.
#[derive(Args)]
pub(crate) struct TraceArgs {
    /// Canonical `.safetensors` patch/token fixture path.
    #[arg(long)]
    pub(crate) fixture: PathBuf,
    /// Output `.safetensors` tensor-trace path.
    #[arg(long)]
    pub(crate) output: PathBuf,
    /// Number of output decode steps to trace.
    #[arg(long, default_value_t = 4)]
    pub(crate) max_new_tokens: usize,
}
