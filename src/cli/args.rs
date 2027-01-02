//! The arguments of the command line: the model files every command reads
//! (`ModelArgs`), the weight and cache choices of the product commands
//! (`ProductArgs`), the runner flags, recognition without a subcommand
//! (`RunArgs`, in `run_args.rs`), and the subcommands with their own flags.
//! [`parse`] turns them into an [`Action`] and makes the checks the parser
//! cannot.
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use anstyle::AnsiColor;
use clap::{
    ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand,
    builder::Styles,
    error::{ContextKind, ContextValue, ErrorKind},
};

use serde::Deserialize;

/// A command line read without parsing it.
mod given;
/// The command line cut into words as clap cuts it.
mod lex;
mod model_dir;
/// A usage error on stderr.
mod usage;

pub(crate) use given::given;
use lex::{Read, walk};
pub(crate) use model_dir::ModelDir;
use usage::print_usage;

use super::{
    RunnerArgs,
    config::ConfigArgs,
    eval::EvalArgs,
    input::{self, StdinKind},
    run_args::RunArgs,
    ui::DisplayArgs,
};
use crate::{CacheLayout, GenerationOptions, Mode, WeightLayout, quant::Kv};

/// Shared by the commands, their usage errors and the examples.
const STYLES: Styles = Styles::styled()
    .header(AnsiColor::Cyan.on_default().bold())
    .usage(AnsiColor::Cyan.on_default().bold())
    .literal(AnsiColor::Green.on_default().bold())
    .placeholder(AnsiColor::Cyan.on_default());

/// Top-level `focr` command-line interface. Help and usage say `focr` under
/// either executable name. An image without a subcommand runs `run`.
///
/// `-h` shows the everyday options under the headings Input, Output, Model,
/// Mode and Display, and the examples; `--help` adds Recognition and
/// Performance. A struct's heading comes from its fields, and the
/// headings appear in the order of their first argument here, which is why
/// recognition's arguments come first.
///
/// A flag may be given more than once, and an option that takes one value
/// takes its last (`args_override_self`, which every subcommand inherits),
/// so that `alias focr='focr -q'` still takes `-q`. clap's own check makes
/// only `Set`, `SetTrue` and `SetFalse` arguments override themselves: the
/// ones that collect values (`Append`: --tune, --keep-fp32) keep collecting.
/// Given on both sides of a subcommand, clap keeps only
/// the later side's values of --tune and --keep-fp32, so [`parse`] reads
/// them all from the arguments again ([`given_values`]).
#[derive(Parser)]
#[command(
    name = "focr",
    bin_name = "focr",
    version,
    about = "Falcon-OCR v1.5 · Extract text from an image on the CPU",
    long_about = None,
    styles = STYLES,
    args_override_self = true,
    subcommand_negates_reqs = true,
    override_usage = "focr [OPTIONS] [IMAGE]\n       focr [OPTIONS] <COMMAND>",
    after_help = examples_help(),
    max_term_width = 100
)]
pub(crate) struct Cli {
    /// Recognition without the `run` subcommand: `Some` when one of its
    /// arguments was given.
    #[command(flatten)]
    pub(crate) run: Option<RunArgs>,
    /// What every command prints on stdout.
    #[command(flatten)]
    pub(crate) ui: UiArgs,
    /// The model files, for every command.
    #[command(flatten)]
    pub(crate) model: ModelArgs,
    /// The weights and cache of the product commands.
    #[command(flatten)]
    pub(crate) product: ProductArgs,
    /// How the lines on stderr show: --color, -q and -v.
    #[command(flatten)]
    pub(crate) display: DisplayArgs,
    /// Shared runner thread, backend, speculation, and tuning flags.
    #[command(flatten)]
    pub(crate) runner: RunnerArgs,
    /// The config file: --config and --no-config.
    #[command(flatten)]
    pub(crate) config: ConfigArgs,
    /// Subcommand to execute.
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

/// The examples at the end of `focr -h` and `focr --help`, as `(command,
/// what it does)`: commands that work as written (the unit tests parse
/// each one).
pub(crate) const EXAMPLES: [(&str, &str); 6] = [
    ("focr page.png", "Print the text"),
    ("focr page.png > page.txt", "Save just the text"),
    ("focr page.png --json", "Show tokens, timings and plan"),
    ("focr < page.png", "Read an image from stdin"),
    ("focr -c", "Read the clipboard"),
    ("focr doctor", "Check the host and model files"),
];

/// [`EXAMPLES`] under a heading styled as clap styles its own.
fn examples_help() -> String {
    let header = STYLES.get_header();
    let literal = STYLES.get_literal();
    let width = EXAMPLES.iter().map(|(command, _)| command.len()).max().unwrap_or(0);
    let mut text = format!("{header}Examples:{header:#}");
    for (command, what) in EXAMPLES {
        text.push_str(&format!("\n  {literal}{command:width$}{literal:#}  {what}"));
    }
    text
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
    /// Whether this is `doctor` (not `eval doctor`).
    pub(crate) fn is_doctor(&self) -> bool {
        matches!(
            self,
            Action::Product {
                command: ProductCommand::Doctor(_),
                ..
            }
        )
    }

    /// Whether the config file's `model` and `offline` apply: to
    /// recognition and `doctor`, and to no other command.
    pub(crate) fn reads_model_settings(&self) -> bool {
        self.is_doctor()
            || matches!(
                self,
                Action::Product {
                    command: ProductCommand::Run(_),
                    ..
                }
            )
    }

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

/// A usage error that only a check after parsing finds: inputs or flags
/// that cannot go together. How the program was invoked rules the run out,
/// whatever the files hold, so it exits 2 as clap's usage errors do, and
/// prints as they do
/// ([`Usage::print`]). Failures of the files themselves (missing,
/// unreadable, not an image) and of the run are not usage errors.
#[derive(Debug)]
pub(crate) struct Usage(pub(crate) String);

impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Usage {}

impl Usage {
    /// Print the error on stderr as clap prints a usage error, coloured as
    /// `color` says, and return its exit code, 2.
    pub(crate) fn print(&self, color: clap::ColorChoice) -> std::process::ExitCode {
        let error = Cli::command().error(ErrorKind::ArgumentConflict, &self.0);
        print_usage(&error, color)
    }
}

/// Parse `args` (the program name first) into the flags and the [`Action`]:
/// clap's own errors first, then the checks it cannot make (recognition
/// flags before a subcommand, a product-only flag under `eval`, `--kv-cache`
/// outside `run` and `doctor`, and recognition with no input). Every error
/// here is a usage error, which exits 2, printed by [`exit`] in the colour
/// the command line and the config file ask for; help and version come
/// back as errors that exit 0. A flag given twice counts once, and of an
/// option given twice the later value wins, on one side of a subcommand or
/// across it; --tune and --keep-fp32 keep every value, from both sides. Of
/// two opposite flags given on both sides of a subcommand (`-q` and `-v`
/// or `--no-quiet`, `--text` and `--json`, `--offline` and `--no-offline`,
/// `--config` and `--no-config`) the later one wins, as it does on one
/// side.
pub(crate) fn parse<I, T>(args: I) -> Result<(Cli, Action), clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    parse_with(args, input::stdin_kind)
}

/// Print `error`, which [`parse`] returned for the command line `args`
/// (the program name first), and return its status: help and version as
/// clap prints them on stdout, with status 0, and a usage error on stderr
/// with status 2. Both honour --color. Only errors read the config file.
pub(crate) fn exit(error: clap::Error, args: &[OsString]) -> std::process::ExitCode {
    // Help and errors stop parsing early. Read --color on either side
    // of the argument that stopped it, just as for other global flags.
    let mut command = Cli::command();
    command.build();
    let color = given_values::<clap::ColorChoice>(&command, args, "color")
        .ok()
        .and_then(|mut colors| colors.pop());
    if !error.use_stderr() {
        let _ = error.with_cmd(&command.color(color.unwrap_or_default())).print();
        return std::process::ExitCode::SUCCESS;
    }
    let loaded = color
        .is_none()
        .then(|| super::config::load(&ConfigArgs::of_arguments(&command, args)));
    let color = color
        .or_else(|| loaded.as_ref().and_then(|loaded| loaded.values.color))
        .unwrap_or_default();
    if let Err(refusal) = super::streams::check_usage(args, &command, loaded)
        && let Some(refusal) = refusal.downcast_ref::<super::streams::StderrIsOutput>()
    {
        return refusal.exit();
    }
    print_usage(&error.format(&mut command), color)
}

/// [`parse`], with `stdin` saying what the process's stdin is. It is asked
/// only for recognition with neither an image nor `--clipboard`,
/// which then reads stdin as `-` does when it is piped or redirected
/// ([`StdinKind::Data`]) and is a usage error otherwise, so that a run
/// whose stdin is a terminal, `/dev/null` or closed never waits on it.
pub(crate) fn parse_with<I, T>(args: I, stdin: impl FnOnce() -> StdinKind) -> Result<(Cli, Action), clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let mut command = Cli::command();
    let matches = command.try_get_matches_from_mut(&args)?;
    let mut cli = Cli::from_arg_matches(&matches).map_err(|error| error.format(&mut command))?;
    cli.display.settle(&command, &args);
    cli.ui.settle(&command, &args);
    cli.model.settle(&command, &args);
    cli.config.settle(&command, &args);
    cli.runner.tune = given_values(&command, &args, "tune").map_err(|error| error.format(&mut command))?;
    let mut action = match (cli.run.take(), cli.command.take()) {
        (Some(_), Some(_)) => {
            let message = format!(
                "{} is a recognition option and cannot precede the {} subcommand; recognize with \
                 `focr [OPTIONS] [IMAGE]` or `focr run [OPTIONS] [IMAGE]`",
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
        (None, Some(Command::Eval(mut eval))) => {
            eval.opts.keep_fp32 =
                given_values(&command, &args, "keep_fp32").map_err(|error| error.format(&mut command))?;
            Action::Eval(eval)
        }
    };
    let scope = match &action {
        Action::Eval(eval) if matches!(eval.command, super::eval::EvalCommand::Batch(_)) => {
            if cli.model.explicit_dir().is_none() {
                Some("eval batch requires --model DIR; it never searches for or downloads weights".into())
            } else {
                (eval.opts.profile.is_some() || !eval.opts.keep_fp32.is_empty() || eval.opts.weights_bf16)
                        .then(|| "eval batch uses --mode and product-mode defaults; --profile, --keep-fp32 and --weights-bf16 belong to the other eval commands".into())
            }
        }
        Action::Eval(_) => cli.product.given().map(|flag| {
            format!("{flag} applies to the product commands; eval chooses its weights and KV cache with --profile")
        }),
        Action::Product {
            command: ProductCommand::Run(_) | ProductCommand::Doctor(_),
            ..
        } => None,
        Action::Product { .. } => {
            cli.product.kv_cache.is_some().then(|| {
                "--kv-cache applies to run and doctor; trace, pack and inspect use the mode's own cache".into()
            })
        }
    };
    if let Some(message) = scope {
        return Err(command.error(ErrorKind::ArgumentConflict, message));
    }
    if let Action::Product {
        command: ProductCommand::Run(run),
        ..
    } = &mut action
        && run.image.is_none()
        && !run.clipboard
    {
        if stdin() != StdinKind::Data {
            return Err(command.error(
                ErrorKind::MissingRequiredArgument,
                "no input: give one image path, pipe in an image \
                 (`focr < page.png`), use --clipboard, or name a subcommand",
            ));
        }
        run.image = Some(PathBuf::from("-"));
    }
    Ok((cli, action))
}

/// A value parser of numbers in `range`, a bound the library's checks of
/// its options state (`GenerationOptions::NEW_TOKENS`, for one), so that a
/// value outside it is clap's usage error naming the flag: `must be at
/// least 1`, or `must be in 0..=7`. The numbers are of the range's type,
/// which must be the field's: a literal range names it (`1_usize..`).
pub(crate) fn number_in<T, R>(range: R) -> impl Fn(&str) -> Result<T, String> + Clone + Send + Sync + 'static
where
    T: std::str::FromStr + PartialOrd + std::fmt::Display,
    T::Err: std::fmt::Display,
    R: std::ops::RangeBounds<T> + std::fmt::Debug + Clone + Send + Sync + 'static,
{
    use std::ops::Bound::{Included, Unbounded};
    move |value| {
        let number: T = value.parse().map_err(|error: T::Err| error.to_string())?;
        if range.contains(&number) {
            return Ok(number);
        }
        Err(match (range.start_bound(), range.end_bound()) {
            (Included(low), Unbounded) => format!("must be at least {low}"),
            (Included(low), Included(high)) => format!("must be in {low}..={high}"),
            _ => format!("must be in {range:?}"),
        })
    }
}

/// The first recognition argument given at the top level, as the command
/// line spells it (`--max-new-tokens`, or `<IMAGE>` for the positional).
fn first_run_flag(command: &clap::Command, matches: &ArgMatches) -> String {
    let group = <RunArgs as Args>::group_id().expect("RunArgs has an argument group");
    let Some(id) = matches
        .get_many::<clap::Id>(group.as_str())
        .and_then(|mut ids| ids.next())
    else {
        return "a recognition option".to_owned();
    };
    match command.get_arguments().find(|arg| arg.get_id() == id) {
        Some(arg) => match (arg.get_long(), arg.get_short()) {
            (Some(long), _) => format!("--{long}"),
            (None, Some(short)) => format!("-{short}"),
            (None, None) => format!("<{}>", id.as_str().to_uppercase()),
        },
        None => id.to_string(),
    }
}

/// Which of the flags `ids` (argument ids of `command`) the command line
/// `args`, program name first, gives last, by its index in `ids`; `None`
/// when it gives none of them. Global flags need this when they were given
/// on both sides of a subcommand: clap keeps both, and it numbers each
/// side's arguments from zero, so only the arguments tell which came last.
/// They are read as clap reads them ([`walk`]).
pub(crate) fn given_last(command: &clap::Command, args: &[OsString], ids: &[&str]) -> Option<usize> {
    let mut last = None;
    walk(command, args, |read| {
        if let Read::Option { arg: Some(arg), .. } = read
            && let Some(index) = ids.iter().position(|id| arg.get_id() == *id)
        {
            last = Some(index);
        }
    });
    last
}

/// Every value that the command line `args`, program name first, gives the
/// long option `id` of `command` or of a subcommand, in order, on both
/// sides of a subcommand: of a global option that collects values, clap
/// keeps only the side given last. They are read as clap reads them
/// ([`walk`]), and parsed by the command that owns the option, with its
/// value parser (its delimiter included), its relations and
/// `args_override_self`, as on the real command line: a value it refuses
/// is clap's usage error, and of an option that overrides itself the last
/// one counts.
pub(crate) fn given_values<T>(command: &clap::Command, args: &[OsString], id: &str) -> Result<Vec<T>, clap::Error>
where
    T: std::any::Any + Clone + Send + Sync + 'static,
{
    let mut given = Vec::new();
    walk(command, args, |read| {
        if let Read::Option {
            arg: Some(arg), words, ..
        } = read
            && arg.get_id() == id
        {
            given.extend_from_slice(words);
        }
    });
    // The arguments that gave the option, as they were given, to the command
    // that owns it, so that its relationships (`overrides_with`) and
    // `args_override_self` hold as they do on the real command line.
    let owner = owner(command, id).unwrap_or_else(|| panic!("no argument {id}"));
    let probe = owner.clone().subcommand_required(false).arg_required_else_help(false);
    let matches = probe.try_get_matches_from(std::iter::once(OsString::from("focr")).chain(given))?;
    Ok(matches.get_many::<T>(id).into_iter().flatten().cloned().collect())
}

/// The command, of `command` and its subcommands, that has the argument
/// `id`.
fn owner<'a>(command: &'a clap::Command, id: &str) -> Option<&'a clap::Command> {
    if command.get_arguments().any(|arg| arg.get_id() == id) {
        return Some(command);
    }
    command.get_subcommands().find_map(|subcommand| owner(subcommand, id))
}

/// A tip for `focr WORD` when `WORD`, the only input, does not exist and is
/// a bare word (no path separator, no extension, no leading `-`, which a
/// subcommand never has), so likely a mistyped subcommand: the subcommand
/// clap would suggest for it, or else the list of subcommands.
pub(crate) fn subcommand_tip(run: &RunArgs) -> Option<String> {
    let image = run.image.as_deref()?;
    let word = image.to_str()?;
    if word.starts_with('-') || word.contains(['/', '\\']) || image.extension().is_some() || image.exists() {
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
/// weights and the tokenizer. Help heading: Model.
#[derive(Args)]
#[command(next_help_heading = "Model")]
pub(crate) struct ModelArgs {
    /// Load from DIR or find a model automatically (default).
    ///
    /// A folder is used as it is: it holds the published kernel-ready files (fp32, int16-g64,
    /// int8-gptq-g64 or experimental int4-qat-g32) and/or the FP32
    /// checkpoint, with the tokenizer and the GPTQ overlay. `auto` uses the
    /// first of ./artifacts/model and the per-user cache folder that can
    /// serve the command (`doctor` names both, and why it passed one over),
    /// and recognition downloads the mode's published files into the cache
    /// folder on first use; a folder named auto is ./auto.
    /// For recognition and doctor, the config file's `model` replaces the
    /// default. `eval` reads ./artifacts/model unless given a folder.
    #[arg(
        id = "model",
        long = "model",
        value_name = "DIR|auto",
        global = true,
        value_parser = ModelDir::parser()
    )]
    pub(crate) dir: Option<ModelDir>,
    /// Never download the model.
    ///
    /// When recognition needs the published model files and neither
    /// ./artifacts/model nor the cache folder holds them, it fails and
    /// prints the command that fetches them.
    #[arg(long, global = true, overrides_with = "no_offline")]
    pub(crate) offline: bool,
    /// Let recognition download the model it needs, overriding `offline =
    /// true` in the config file.
    #[arg(long, global = true, overrides_with = "offline", hide_short_help = true)]
    pub(crate) no_offline: bool,
    /// A kernel-ready model file written by `pack`, which decides the mode.
    ///
    /// The file (exact, near-exact, fast or experimental w4) is mapped and
    /// used in place: fast startup, no FP32 checkpoint needed. The tokenizer
    /// is read from the file's folder when it holds tokenizer.json and
    /// tokenizer_config.json, otherwise from the model folder: with `auto`,
    /// the first of ./artifacts/model and the cache folder that holds them,
    /// which are not downloaded (`eval`: ./artifacts/model). Under `eval`,
    /// the file's weights run with the KV cache of --profile when one is
    /// given (it must name the file's weights).
    #[arg(long, value_name = "FILE", global = true, hide_short_help = true)]
    pub(crate) model_file: Option<PathBuf>,
    /// The W8 overlay for `--mode fast` [default:
    /// `<model folder>/w8-gptq.safetensors`].
    ///
    /// Built by tools/make_gptq_overlay.sh and applied to the FP32
    /// checkpoint; given explicitly, it is used even when the model folder
    /// holds a packed fast file. Under `eval`, the overlay of an 8-bit
    /// --profile, which otherwise quantizes round-to-nearest (custom
    /// overlays: tools/convert_w8.py).
    #[arg(long, value_name = "FILE", global = true, hide_short_help = true)]
    pub(crate) w8_artifact: Option<PathBuf>,
    /// Check every tensor of the kernel-ready file that loads (--model-file,
    /// or the mode's file in the model folder) against its recorded digest
    /// first.
    #[arg(long, global = true, hide_short_help = true)]
    pub(crate) verify_model_file: bool,
    /// Regret threshold `tau` for unified QAT pack (`falcon-ocr-unified-qat-v1`)
    /// learned `ResRouterMLP` + `PatchRanker` routing [default: 1.05 when
    /// `--max-dimension auto` is set; passing `--unified-tau` enables learned
    /// routing automatically].
    #[arg(long, value_name = "TAU", value_parser = parse_unified_tau, global = true, hide = true)]
    pub(crate) unified_tau: Option<f32>,
}

/// Parse `--unified-tau`: finite non-negative excess-regret threshold in `0..=100`.
fn parse_unified_tau(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid --unified-tau value '{s}'"))?;
    if !v.is_finite() || !(0.0..=100.0).contains(&v) {
        return Err(format!("--unified-tau must be a finite number in 0..=100, got {s}"));
    }
    Ok(v)
}

impl ModelArgs {
    /// The directory `--model` names, unless it asks for the lookup or is
    /// not given.
    pub(crate) fn explicit_dir(&self) -> Option<&Path> {
        match &self.dir {
            Some(ModelDir::Dir(dir)) => Some(dir),
            Some(ModelDir::Auto) | None => None,
        }
    }

    /// Settle `--offline` and `--no-offline` given on both sides of a
    /// subcommand of `command`, `args` being the parsed command line: the
    /// later one wins ([`given_last`]), as clap's override settles them on
    /// one side.
    pub(crate) fn settle(&mut self, command: &clap::Command, args: &[OsString]) {
        if self.offline && self.no_offline {
            let offline = given_last(command, args, &["offline", "no_offline"]) == Some(0);
            self.offline = offline;
            self.no_offline = !offline;
        }
    }

    /// The directory `eval` reads: the one `--model` names, else
    /// ./artifacts/model.
    pub(crate) fn eval_dir(&self) -> &Path {
        self.explicit_dir().unwrap_or(Path::new(super::lookup::LOCAL))
    }
}

/// The weight and cache choices of the product commands; `eval` refuses
/// them ([`parse`]) and takes `--profile` instead, as its about text says
/// of the Mode heading, under which `focr eval --help` lists them with
/// every other global flag. Help heading: Mode.
#[derive(Args)]
#[command(next_help_heading = "Mode")]
pub(crate) struct ProductArgs {
    /// Use unified (default), near-exact, fast, exact or experimental w4.
    ///
    /// Unified is a self-contained 302 MB QAT model (W8G64 body, Q8 KV cache,
    /// learned resolution router, Pre-Block-0 patch ranker, and embedded W4G32
    /// EAGLE-3 draft head). Exact uses FP32. Near-exact uses 16-bit weights and
    /// caches. Fast uses 8 bits for speed. The retrained w4 model can produce
    /// different text and has no held-out quality gate (docs/MODES.md).
    ///
    /// Loads the mode's kernel-ready file from the model folder when it is
    /// there, otherwise the FP32 checkpoint (near-exact and fast quantize it
    /// at load; unified and w4 require their packed QAT files). `pack` writes
    /// near-exact by default, and `trace` runs in exact mode.
    #[arg(long, value_enum, global = true, hide_possible_values = true)]
    pub(crate) mode: Option<Mode>,
    /// Let `--mode fast` quantize round-to-nearest at load when no GPTQ
    /// overlay exists (about three times the changed tokens of GPTQ).
    #[arg(long, global = true, hide_short_help = true)]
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
/// own default, which the config file's `output` replaces
/// ([`Settings::format`](super::config::Settings::format)); of the two
/// flags the later one wins.
#[derive(Args)]
#[command(next_help_heading = "Output")]
pub(crate) struct UiArgs {
    /// Print plain text (default for recognition and doctor).
    ///
    /// Each page's text, and the doctor's report as rows. Recognition and
    /// `doctor` print text unless the config file's `output` says
    /// otherwise; `eval doctor` prints JSON unless given --text. The other
    /// commands print the same whatever --text and --json say.
    #[arg(long, global = true, overrides_with = "json")]
    pub(crate) text: bool,
    /// Print the page or doctor report as JSON.
    ///
    /// Each page's record is one line holding its text, token ids, stop
    /// reason, timings and plan; the doctor's report is one JSON object.
    #[arg(long, global = true, overrides_with = "text")]
    pub(crate) json: bool,
}

impl UiArgs {
    /// Settle `--text` and `--json` given on both sides of a subcommand of
    /// `command`, `args` being the parsed command line: the later one wins
    /// ([`given_last`]), as clap's override settles them on one side.
    pub(crate) fn settle(&mut self, command: &clap::Command, args: &[OsString]) {
        if self.text && self.json {
            let text = given_last(command, args, &["text", "json"]) == Some(0);
            self.text = text;
            self.json = !text;
        }
    }

    /// The format `--text` or `--json` asks for, if either is given.
    pub(crate) fn given(&self) -> Option<Format> {
        match (self.text, self.json) {
            (_, true) => Some(Format::Json),
            (true, false) => Some(Format::Text),
            (false, false) => None,
        }
    }
}

/// What a command prints for a page or a report: the config file's
/// `output`, `"text"` or `"json"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Format {
    /// Plain text: a page's recognized text, or the report for people.
    Text,
    /// JSON: a page's record, or the report as an object.
    Json,
}

impl Format {
    /// The name the flags and the config file use: `text` or `json`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Format::Text => "text",
            Format::Json => "json",
        }
    }
}

/// Subcommands supported by `focr`.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// A product command.
    #[command(flatten)]
    Product(ProductCommand),
    /// Research commands, not qualified for OCR quality.
    ///
    /// Any weights x KV profile, timed benchmarks, teacher-forced agreement,
    /// traces and GPTQ calibration. Profile-based runner flags start from the
    /// reference configuration (16 threads, full head, exact exp, a
    /// pool-sized decode team, no speculation and no repetition stop), and
    /// --model-file keeps the file's weights with the KV cache of --profile.
    /// The flags under Mode apply only to batch, which uses product defaults,
    /// continuous batching and optional pipelined prefill with --model DIR.
    Eval(EvalArgs),
}

/// The product commands: the ones that recognize pages, report the plan
/// and handle the model files. `run` comes first in the list of commands.
#[derive(Subcommand)]
pub(crate) enum ProductCommand {
    /// Read one image (the default command).
    ///
    /// Prints its text, or the full OcrResult with --json, on stdout.
    Run(RunArgs),
    /// Check the host, model files, plan and configuration.
    ///
    /// Reports what `auto` does here: the host, where the model was looked
    /// for and the files found, the plan the other flags produce, and the
    /// config file with each setting's source. Prints rows, or JSON with
    /// --json. Reads no tensors unless --load, and never downloads.
    Doctor(DoctorArgs),
    /// Verify the model and print its details as JSON.
    ///
    /// Verifies the checkpoint's pinned hash, or every tensor digest of a
    /// kernel-ready file, and prints the model config, weights digest, source,
    /// profile and mode as JSON.
    Inspect,
    /// Write a kernel-ready model file for a mode (near-exact by default).
    Pack(PackArgs),
    /// Capture tensors from a GPU-exported fixture, in exact mode.
    ///
    /// Runs the fixture's canonical input patches with the reference
    /// configuration (on every logical CPU unless --threads), and writes
    /// the tensors and a JSON sidecar of the result.
    Trace(TraceArgs),
}

/// The flags of `doctor` and `eval doctor`.
#[derive(Args)]
pub(crate) struct DoctorArgs {
    /// Load the model (timed), the tokenizer and the draft head the plan
    /// names, and build the screened head when the plan uses it.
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
    /// Where to write the kernel-ready `.safetensors` file.
    #[arg(long, value_name = "FILE")]
    pub(crate) output: PathBuf,
}

/// The flags of `trace`.
#[derive(Args)]
pub(crate) struct TraceArgs {
    /// The canonical `.safetensors` fixture of input patches and tokens.
    #[arg(long, value_name = "FILE")]
    pub(crate) fixture: PathBuf,
    /// Where to write the `.safetensors` tensor trace; the result goes
    /// beside it, with the extension `.json`.
    #[arg(long, value_name = "FILE")]
    pub(crate) output: PathBuf,
    // Bounded above by the context, as a page's count is, so that a count no
    // page can fit fails here and not after the model loads. The lower bound
    // stays 0: a trace builds its own options (`Runner::trace_reference`) and
    // does not go through `GenerationOptions::validate`. A trace of 0 steps
    // is written like any other, with no output token and the finish reason
    // `length`.
    /// Number of output decode steps to trace.
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(0..=*GenerationOptions::NEW_TOKENS.end()),
        default_value_t = 4
    )]
    pub(crate) max_new_tokens: usize,
}
