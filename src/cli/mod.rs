//! The `focr` command line: its arguments (`args.rs`) and runner flags
//! (`runner_args.rs`), the commands that load a model (`product.rs`), page
//! recognition (`run.rs`) and its deferred escalation (`escalate.rs`). The
//! `focr` and `falcon-ocr` executables are each one call to [`main`];
//! `falcon-ocr-eval` shares [`RunnerArgs`] and [`print_doctor`].
use std::process::ExitCode;

use anyhow::Result;
use clap::Parser;

use crate::{
    auto::{self, ModelRequest},
    config::RunnerConfig,
};

mod args;
mod escalate;
mod product;
mod run;
mod runner_args;
#[cfg(test)]
mod tests;

pub use runner_args::RunnerArgs;

/// Run the `focr` command line on the process arguments and return
/// its exit status. Help and version exit 0 and a usage error exits 2, both
/// through clap; a command that fails prints one `error:` line on stderr,
/// with the causes of the failure after it, and exits 1.
pub fn main() -> ExitCode {
    crate::cpu::return_large_frees_to_os();
    let cli = args::Cli::parse();
    match product::execute(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            note!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Print the doctor report for `request` and `config`: JSON, or the text
/// form with `text`; `load` and `probe` as in [`auto::doctor`].
pub fn print_doctor(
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
