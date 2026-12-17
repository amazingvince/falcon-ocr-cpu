//! The `focr` command line: its arguments (`args.rs`), recognition's flags
//! (`run_args.rs`) and the runner flags (`runner_args.rs`), the config file
//! that sets defaults for five of them (`config.rs`), the commands that
//! load a model (`product.rs`) from the folder the lookup finds
//! (`lookup.rs`, which downloads the published files through `fetch.rs`),
//! the checks of the runner configuration that need no model, which every
//! command that runs one asks first (`preflight.rs`), page recognition
//! (`run.rs`), its inputs (`input.rs`), where it writes
//! its text (`sink.rs`), the
//! files each command reads or writes (`files.rs`), which its stdout and
//! stderr must not be (`streams.rs`), and the research commands under
//! `focr eval` (`eval/`). The `focr` and
//! `falcon-ocr` executables are each one call to [`main`].
use std::process::ExitCode;

use anyhow::Result;
use serde::Serialize;

use crate::{
    auto::{self, Doctor, ModelRequest},
    config::RunnerConfig,
};

mod args;
#[cfg(test)]
mod args_tests;
mod config;
mod eval;
mod fetch;
mod files;
mod input;
mod lookup;
mod preflight;
mod product;
mod run;
mod run_args;
mod runner_args;
mod sink;
mod streams;
#[cfg(test)]
mod tests;
mod ui;

use args::{Action, Format, ProductCommand};
use config::Settings;
use preflight::Standing;
pub(crate) use runner_args::RunnerArgs;

/// Run the `focr` command line on the process arguments and return
/// its exit status. Help and version exit 0 and a usage error exits 2, both
/// through clap, as does a usage error that a command finds after parsing
/// ([`args::Usage`]). The usage errors of parsing are coloured as --color,
/// else the config file's `color`, says ([`args::exit`]), and come before a
/// broken config file's error. A command that fails prints one `error:`
/// line on stderr, with the causes of the failure after it (and, for page
/// images alone that look like a mistyped subcommand, a `tip:` line), and
/// exits 1, as does every command but `doctor` and `eval doctor`, which
/// report it, when the config file is broken. A command whose stdout pipe
/// was closed ([`sink::StdoutClosed`]) exits 1 quietly, and so does one whose
/// stderr is a file it reads or writes ([`streams::StderrIsOutput`]), which
/// writes no line to it and says why on stdout, when that is a terminal,
/// and nowhere else; a command whose stdout is such a file, where it would
/// print, is refused with an `error:` line. Every line on stderr is held
/// while stderr is a regular file, until the command knows it is none of
/// its files ([`streams`]). Every line goes through the writer that `ui.rs`
/// installs once the config file is read, which honours --color, -q and -v
/// and the file's `color` and `quiet`.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let args: Vec<_> = std::env::args_os().collect();
    // Before the arguments are parsed, so that a usage error of the parser
    // is held too while stderr is a file, and settled from the files the
    // arguments name ([`streams::finish`]).
    streams::start(&args);
    let code = command(&args);
    streams::finish(code)
}

/// [`main`] once the streams are known: parse `args`, read the config
/// file, and run the command.
fn command(args: &[std::ffi::OsString]) -> ExitCode {
    let (cli, mut action) = match args::parse(args) {
        Ok(parsed) => parsed,
        Err(error) => return args::exit(error, args),
    };
    streams::parsed();
    // The config file is read before anything is printed, so that its
    // colour and quiet hold from the first line on.
    let settings = Settings::new(&cli, &action, config::load(&cli.config));
    // A research list's members must be known even when a config/model
    // error ends the command. Keep this parsed list for the actual run.
    let input_error = match &mut action {
        Action::Eval(eval) => match &mut eval.command {
            eval::EvalCommand::Batch(batch) => match crate::book::read_list(&batch.list) {
                Ok(paths) => {
                    batch.paths = Some(paths);
                    None
                }
                Err(error) => Some(error),
            },
            _ => None,
        },
        _ => None,
    };
    // The files the arguments and the config file name: a command whose
    // stderr is one of them would put its messages into that file.
    if let Err(refusal) = streams::know(|| files::named(&cli, &action, &settings)) {
        return refusal.exit();
    }
    ui::install(&settings, cli.display.verbose, matches!(action, Action::Eval(_)));
    // Every command but recognition knows its files now; recognition knows
    // them once it has read its inputs (`RunJob::new`). `pack` prints
    // nothing on stdout.
    let known = match &action {
        Action::Product {
            command: ProductCommand::Run(_),
            ..
        } => Ok(()),
        Action::Eval(eval) if matches!(eval.command, eval::EvalCommand::Batch(_)) => streams::complete(false),
        Action::Product {
            command: ProductCommand::Pack(_),
            ..
        } => streams::complete(false),
        _ => streams::complete(true),
    };
    // `doctor` and `eval doctor` report a broken file instead.
    let reports_config = action.is_doctor()
        || matches!(&action, Action::Eval(eval) if matches!(eval.command, eval::EvalCommand::Doctor(_)));
    if let Some(error) = settings.error().filter(|_| !reports_config) {
        error!("{error:#}");
        return ExitCode::FAILURE;
    }
    // `eval` runs before any of the product path's mode, model request or
    // runner configuration code.
    let result = known
        .and_then(|()| input_error.map_or(Ok(()), Err))
        .and_then(|()| match &action {
            Action::Eval(eval) => eval::execute(&cli, &settings, eval),
            Action::Product { command, .. } => product::execute(&cli, &settings, command),
        });
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    if let Some(refusal) = streams::StderrIsOutput::caused(&error) {
        return refusal.exit();
    }
    if sink::StdoutClosed::caused(&error) {
        return ExitCode::FAILURE;
    }
    match error.downcast_ref::<args::Usage>() {
        Some(usage) => usage.print(settings.color.value),
        None => {
            error!("{error:#}");
            if let Some(tip) = action.tip() {
                note!("{tip}");
            }
            ExitCode::FAILURE
        }
    }
}

/// Print the doctor report for `request` and `config` in `format`, with
/// `doctor`'s load and probe flags. The product command adds its
/// `lookup`, where it looked for the model, the folders it passed over and
/// what the cache folder holds (rows, or the JSON field `model_lookup`).
/// `standing` says where the request stands ([`Standing`]): the plan is none,
/// with the refusal as the reason, for a request the runner refuses (which a
/// run refuses before it looks for the model), when no folder serves a run
/// (unless `--model-file` names the weights) and when a folder serves the
/// weights but lacks the head that `--drafter head` drafts from. The report
/// of a refused request is built from the refusal alone: no plan, and
/// nothing derived from one. Both `doctor` and `eval doctor` add their
/// config file and `settings` (rows, or the field `config`).
pub(crate) fn print_doctor(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    format: Format,
    doctor: &args::DoctorArgs,
    lookup: Option<&lookup::Lookup>,
    settings: Option<&config::Report>,
    standing: Standing,
) -> Result<()> {
    let args::DoctorArgs { load, probe } = *doctor;
    let mut report = match &standing {
        Standing::Refused(refusal) => auto::doctor_refused(request, config, refusal, probe)?,
        // A file of the lookup's folder that does not load says so, as in a
        // run.
        Standing::Planned | Standing::Warned(_) => {
            auto::doctor(request, config, load && matches!(standing, Standing::Planned), probe).map_err(|error| {
                match lookup {
                    Some(lookup) => lookup.unloadable(error),
                    None => error,
                }
            })?
        }
    };
    if let Standing::Warned(warning) = &standing {
        report.error = Some(format!("{warning:#}"));
    }
    let model_lookup = lookup.map(lookup::Lookup::report);
    match format {
        Format::Text => {
            let model_lookup = model_lookup.as_ref().map(ToString::to_string).unwrap_or_default();
            let settings = settings.map(ToString::to_string).unwrap_or_default();
            sink::print(format_args!("{report}{model_lookup}{settings}"))
        }
        Format::Json => {
            /// The JSON record: the report, the product command's lookup and
            /// the config file.
            #[derive(Serialize)]
            struct Record<'a> {
                /// The report.
                #[serde(flatten)]
                report: &'a Doctor,
                /// Where the model was looked for.
                #[serde(skip_serializing_if = "Option::is_none")]
                model_lookup: Option<&'a lookup::Report>,
                /// The config file and the settings in force.
                #[serde(skip_serializing_if = "Option::is_none")]
                config: Option<&'a config::Report>,
            }
            let record = Record {
                report: &report,
                model_lookup: model_lookup.as_ref(),
                config: settings,
            };
            sink::print(format_args!("{}\n", serde_json::to_string_pretty(&record)?))
        }
    }
}
