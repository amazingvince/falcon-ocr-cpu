//! Running the `focr` binary in a test of its input and error contracts.
use std::process::{Command, Output};

/// `focr --no-config --offline`, with no GPU, to add arguments to.
pub(crate) fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .args(["--no-config", "--offline"]);
    command
}

/// Assert that `output` is a failure with an exit code, nothing on stdout and `expected` on stderr.
pub(crate) fn assert_cli_error(output: Output, expected: &str) {
    assert!(!output.status.success(), "invalid input unexpectedly succeeded");
    assert!(output.status.code().is_some(), "CLI terminated without an exit code");
    assert!(
        output.stdout.is_empty(),
        "error path emitted a result: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains(expected), "expected {expected:?}, got {error:?}");
}
