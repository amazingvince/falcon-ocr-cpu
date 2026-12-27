//! A usage error on stderr.
use std::process::ExitCode;

use clap::ColorChoice;

/// Print the usage error `error` on stderr as clap words it, coloured as
/// `color` decides for stderr, and return its exit code, 2.
pub(super) fn print_usage(error: &clap::Error, color: ColorChoice) -> ExitCode {
    let rendered = error.render();
    let color = crate::cli::ui::stderr_colors(color);
    let text = match color {
        true => rendered.ansi().to_string(),
        false => rendered.to_string(),
    };
    crate::diag::emit_text(text, color);
    ExitCode::from(error.exit_code().clamp(0, 255) as u8)
}
