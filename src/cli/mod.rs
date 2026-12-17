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
    auto::{self, Doctor, ModelRequest, WeightsPlan},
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
/// and nowhere else. A command that prints on stdout refuses a collision
/// with it as an `error:` line. The writer that `ui.rs` installs after the
/// config is read honours --color, -q and -v and the file's `color` and
/// `quiet`.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let args: Vec<_> = std::env::args_os().collect();
    command(&args)
}

/// Parse `args`, read the config, check for redirected stream collisions,
/// and run the command.
fn command(args: &[std::ffi::OsString]) -> ExitCode {
    let (cli, action) = match args::parse(args) {
        Ok(parsed) => parsed,
        Err(error) => return args::exit(error, args),
    };
    // The config file is read before anything is printed, so that its
    // colour and quiet hold from the first line on.
    let settings = Settings::new(&cli, &action, config::load(&cli.config));
    // Check explicit paths before reporting errors. Commands that discover
    // inputs later, from a manifest or clipboard, check them when read.
    let prints = match &action {
        Action::Eval(eval) => !matches!(eval.command, eval::EvalCommand::Batch(_)),
        Action::Product {
            command: ProductCommand::Pack(_),
            ..
        } => false,
        _ => true,
    };
    let known = streams::check(prints, || files::named(&cli, &action, &settings));
    if let Err(error) = &known
        && let Some(refusal) = error.downcast_ref::<streams::StderrIsOutput>()
    {
        return refusal.exit();
    }
    ui::install(&settings, cli.display.verbose, matches!(action, Action::Eval(_)));
    // Doctors report a broken config in their output. Batch reports the
    // error after checking whether any listed input is redirected stderr.
    let checks_config = action.is_doctor()
        || matches!(&action, Action::Eval(eval) if matches!(eval.command,
            eval::EvalCommand::Doctor(_) | eval::EvalCommand::Batch(_)));
    if let Some(error) = settings.error().filter(|_| !checks_config) {
        error!("{error:#}");
        return ExitCode::FAILURE;
    }
    // `eval` runs before any of the product path's mode, model request or
    // runner configuration code.
    let result = known.and_then(|()| match &action {
        Action::Eval(eval) => eval::execute(&cli, &settings, eval),
        Action::Product { command, .. } => product::execute(&cli, &settings, command),
    });
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    if let Some(refusal) = error.downcast_ref::<streams::StderrIsOutput>() {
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
    weights: Option<&WeightsPlan>,
) -> Result<()> {
    let args::DoctorArgs { load, probe } = *doctor;
    let mut report = match &standing {
        Standing::Refused(refusal) => auto::doctor_with_weights(request, config, weights, Some(refusal), false, probe)?,
        // A file of the lookup's folder that does not load says so, as in a
        // run.
        Standing::Planned | Standing::Warned(_) => {
            let load = load && matches!(standing, Standing::Planned);
            let report = auto::doctor_with_weights(request, config, weights, None, load, probe);
            report.map_err(|error| match lookup {
                Some(lookup) => lookup.unloadable(error),
                None => error,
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
