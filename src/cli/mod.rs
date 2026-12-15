//! The `focr` command line: its arguments (`args.rs`) and runner flags
//! (`runner_args.rs`), the commands that load a model (`product.rs`) from
//! the folder the lookup finds (`lookup.rs`, which downloads the published
//! files through `fetch.rs`), page recognition (`run.rs`), its inputs
//! (`input.rs`), where it writes each page (`sink.rs`) and its deferred
//! escalation (`escalate.rs`), and the research commands under `focr eval`
//! (`eval/`). The `focr` and `falcon-ocr` executables are each one call to
//! [`main`].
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
mod escalate;
mod eval;
mod fetch;
mod input;
mod lookup;
mod product;
mod run;
mod runner_args;
mod sink;
#[cfg(test)]
mod tests;
mod ui;

use args::{Action, Format};
pub(crate) use runner_args::RunnerArgs;

/// Run the `focr` command line on the process arguments and return
/// its exit status. Help and version exit 0 and a usage error exits 2, both
/// through clap; a command that fails prints one `error:` line on stderr,
/// with the causes of the failure after it (and, for page images alone
/// that look like a mistyped subcommand, a `tip:` line), and exits 1. A
/// command whose stdout pipe was closed ([`sink::StdoutClosed`]) exits 1
/// quietly.
/// Every other line on stderr goes through the writer that `ui.rs`
/// installs after parsing, which honours --color, -q and -v.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let (cli, action) = args::parse(std::env::args_os()).unwrap_or_else(|error| error.exit());
    ui::install(&cli.display, matches!(action, Action::Eval(_)));
    // `eval` runs before any of the product path's mode, model request or
    // runner configuration code.
    let result = match &action {
        Action::Eval(eval) => eval::execute(&cli.model, &cli.runner, cli.ui.format(Format::Json), eval),
        Action::Product { command, .. } => product::execute(&cli, command),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if sink::StdoutClosed::caused(&error) => ExitCode::FAILURE,
        Err(error) => {
            note!("error: {error:#}");
            if let Some(tip) = action.tip() {
                note!("{tip}");
            }
            ExitCode::FAILURE
        }
    }
}

/// Print the doctor report for `request` and `config` in `format`; `load`
/// and `probe` as in [`auto::doctor`]. The product command's `lookup` adds
/// where it looked for the model and what the cache folder holds (rows, or
/// the JSON field `model_lookup`), and explains a missing model.
pub(crate) fn print_doctor(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    format: Format,
    load: bool,
    probe: bool,
    lookup: Option<&lookup::Lookup>,
) -> Result<()> {
    let mut report = auto::doctor(request, config, load, probe)?;
    if let Some(lookup) = lookup
        && report.plan.is_none()
        && let Err(error) = auto::resolve_weights(request)
    {
        report.error = Some(format!("{:#}", lookup.explain(error)));
    }
    let model_lookup = lookup.map(lookup::Lookup::report);
    match format {
        Format::Text => match &model_lookup {
            Some(model_lookup) => sink::print(format_args!("{report}{model_lookup}")),
            None => sink::print(&report),
        },
        Format::Json => {
            /// The JSON record: the report, and the product command's lookup.
            #[derive(Serialize)]
            struct Record<'a> {
                /// The report.
                #[serde(flatten)]
                report: &'a Doctor,
                /// Where the model was looked for.
                #[serde(skip_serializing_if = "Option::is_none")]
                model_lookup: Option<&'a lookup::Report>,
            }
            let record = Record {
                report: &report,
                model_lookup: model_lookup.as_ref(),
            };
            sink::print_line(serde_json::to_string_pretty(&record)?)
        }
    }
}
