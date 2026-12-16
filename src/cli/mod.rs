//! The `focr` command line: its arguments (`args.rs`), recognition's flags
//! (`run_args.rs`) and the runner flags (`runner_args.rs`), the config file
//! that sets defaults for five of them (`config.rs`), the commands that
//! load a model (`product.rs`) from the folder the lookup finds
//! (`lookup.rs`, which downloads the published files through `fetch.rs`),
//! the checks of the runner configuration that need no model, which every
//! command that runs one asks first (`preflight.rs`), page recognition
//! (`run.rs`), its inputs (`input.rs`), where it writes
//! each page (`sink.rs`) and its deferred escalation (`escalate.rs`), and
//! the research commands under `focr eval` (`eval/`). The `focr` and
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
mod escalate;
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
#[cfg(test)]
mod tests;
mod ui;

use args::{Action, Format};
use config::Settings;
use preflight::Refusals;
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
/// stderr is a file it reads or writes ([`sink::StderrIsOutput`]), which is
/// refused before any line is printed and says why on stdout, when that is a
/// terminal, and nowhere else.
/// Every other line on stderr goes through the writer that `ui.rs`
/// installs once the config file is read, which honours --color, -q and -v
/// and the file's `color` and `quiet`.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let args: Vec<_> = std::env::args_os().collect();
    // A usage error of the parser is printed on stderr here, before the
    // command and so the files it reads or writes are known: the stderr
    // guard below cannot cover it.
    let (cli, action) = args::parse(&args).unwrap_or_else(|error| args::exit(error, &args));
    // The config file is read before anything is printed, so that its
    // colour and quiet hold from the first line on.
    let settings = Settings::new(&cli, &action, config::load(&cli.config));
    // Before any line is printed: a command whose stderr is one of the files
    // it reads or writes would put its messages into that file.
    if let Err(refusal) = sink::guard_stderr(|| files::named(&cli, &action, &settings)) {
        return refusal.exit();
    }
    ui::install(&settings, cli.display.verbose, matches!(action, Action::Eval(_)));
    // `doctor` and `eval doctor` report a broken file instead.
    let reports_config = action.is_doctor()
        || matches!(&action, Action::Eval(eval) if matches!(eval.command, eval::EvalCommand::Doctor(_)));
    if let Some(error) = settings.error().filter(|_| !reports_config) {
        error!("{error:#}");
        return ExitCode::FAILURE;
    }
    // `eval` runs before any of the product path's mode, model request or
    // runner configuration code.
    let result = match &action {
        Action::Eval(eval) => eval::execute(&cli.model, &cli.runner, &settings, eval),
        Action::Product { command, .. } => product::execute(&cli, &settings, command),
    };
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    if let Some(refusal) = sink::StderrIsOutput::caused(&error) {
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

/// Print the doctor report for `request` and `config` in `format`; `load`
/// and `probe` as in [`auto::doctor`]. The product command adds its
/// `lookup`, where it looked for the model, the folders it passed over and
/// what the cache folder holds (rows, or the JSON field `model_lookup`):
/// when no folder serves a run, the error says why, as a run's would, and
/// the plan is none unless `--model-file` names the weights. The plan is
/// also none, with the error of `refusals` as the reason, for a request the
/// runner refuses (which a run refuses before it looks for the model) and
/// when a folder serves the weights but lacks the head that `--drafter
/// head` drafts from: a run fails there, and the report says what is
/// wrong or missing. Both `doctor` and
/// `eval doctor` add their config file and `settings` (rows, or the field
/// `config`).
pub(crate) fn print_doctor(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    format: Format,
    load: bool,
    probe: bool,
    lookup: Option<&lookup::Lookup>,
    settings: Option<&config::Report>,
    refusals: Refusals,
) -> Result<()> {
    let Refusals { request: refused, head } = refusals;
    let unserved = lookup.and_then(|lookup| lookup.resolve(request).err());
    // A --model-file's plan stands without the folder that would supply its
    // tokenizer; the error then reads as a warning beside it.
    let plan_stands = refused.is_none() && head.is_none() && lookup.is_some_and(lookup::Lookup::names_its_weights);
    // A request the runner refuses has no plan, whatever the folder holds,
    // as a run refuses it before it looks for the model. Then the folder's
    // own error comes first, as in a run: a folder that holds no model has
    // no head to miss.
    let unplanned = refused.or(unserved).or(head);
    // A file of the lookup's folder that does not load says so, as in a run.
    let mut report =
        auto::doctor(request, config, load && unplanned.is_none(), probe).map_err(|error| match lookup {
            Some(lookup) => lookup.unloadable(error),
            None => error,
        })?;
    if let Some(error) = unplanned {
        if !plan_stands {
            report.plan = None;
        }
        report.error = Some(format!("{error:#}"));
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
            sink::print_line(serde_json::to_string_pretty(&record)?)
        }
    }
}
