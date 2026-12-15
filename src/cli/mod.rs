//! The `focr` command line: its arguments (`args.rs`) and runner flags
//! (`runner_args.rs`), the commands that load a model (`product.rs`), page
//! recognition (`run.rs`) and its deferred escalation (`escalate.rs`), and
//! the research commands under `focr eval` (`eval/`). The `focr` and
//! `falcon-ocr` executables are each one call to [`main`].
use std::process::ExitCode;

use anyhow::Result;
use clap::Parser;

use crate::{
    auto::{self, ModelRequest},
    config::RunnerConfig,
};

mod args;
mod escalate;
mod eval;
mod product;
mod run;
mod runner_args;
#[cfg(test)]
mod tests;

use args::Command;
pub(crate) use runner_args::RunnerArgs;

/// Run the `focr` command line on the process arguments and return
/// its exit status. Help and version exit 0 and a usage error exits 2, both
/// through clap; a command that fails prints one `error:` line on stderr,
/// with the causes of the failure after it, and exits 1.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let cli = args::Cli::parse();
    if let Err(error) = cli.check() {
        error.exit();
    }
    // `eval` runs before any of the product path's mode, model request or
    // runner configuration code.
    let result = match &cli.command {
        Command::Eval(eval) => eval::execute(&cli.model, &cli.runner, eval),
        Command::Product(command) => product::execute(&cli, command),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            note!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Print the doctor report for `request` and `config`: JSON, or the text
/// form with `text`; `load` and `probe` as in [`auto::doctor`].
pub(crate) fn print_doctor(
    request: &ModelRequest<'_>,
    config: &RunnerConfig,
    text: bool,
    load: bool,
    probe: bool,
) -> Result<()> {
    let report = auto::doctor(request, config, load, probe)?;
    if text {
        print!("{report}");
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(())
}
