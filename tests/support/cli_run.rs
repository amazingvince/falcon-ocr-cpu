//! Running the `focr` binary in a test of its input and error contracts.
use std::{
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

/// An offline command with explicit working directory, config and CUDA choice.
#[allow(dead_code, reason = "shared across separate integration test targets")]
pub(crate) fn cli(work: Option<&Path>, config: Option<&str>, cuda_visible: Option<&str>) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    if let Some(work) = work {
        command.current_dir(work);
    }
    if let Some(value) = cuda_visible {
        command.env("CUDA_VISIBLE_DEVICES", value);
    }
    match config {
        Some(file) => command.args(["--config", file]),
        None => command.arg("--no-config"),
    };
    command.arg("--offline");
    command
}

/// Remove the standard color overrides for display tests.
#[allow(dead_code, reason = "shared across separate integration test targets")]
pub(crate) fn colorless(mut command: Command) -> Command {
    command
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE");
    command
}

/// Environment settings shared by the commands that use a temporary root.
#[allow(dead_code, reason = "shared across separate integration test targets")]
pub(crate) struct Isolation {
    /// Cache folder relative to the root.
    pub(crate) cache: PathBuf,
    /// Config folder relative to the root, if the test redirects it.
    pub(crate) config: Option<&'static str>,
    /// Extra environment variables to remove.
    pub(crate) removals: &'static [&'static str],
}

impl Isolation {
    /// Run from the root's work directory with its home and cache, a refusing
    /// proxy and null stdin. The caller chooses all command-line flags.
    #[allow(dead_code, reason = "shared across separate integration test targets")]
    pub(crate) fn command(&self, root: &Path, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .current_dir(root.join("work"))
            .env("HOME", root.join("home"))
            .env("XDG_CACHE_HOME", root.join(&self.cache))
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .stdin(Stdio::null());
        if let Some(config) = self.config {
            command.env("XDG_CONFIG_HOME", root.join(config));
        }
        for name in self.removals {
            command.env_remove(name);
        }
        for proxy in [
            "ALL_PROXY",
            "all_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
        ] {
            command.env(proxy, "http://127.0.0.1:9");
        }
        command.args(args);
        command
    }
}

/// Check the exit code, empty stdout and optional message. Return UTF-8 stderr.
#[allow(dead_code, reason = "shared across separate integration test targets")]
pub(crate) fn failure(output: &Output, code: i32, expected: Option<&str>) -> String {
    let stderr = String::from_utf8(output.stderr.clone()).unwrap();
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(output.stdout.is_empty(), "{}", String::from_utf8_lossy(&output.stdout));
    if let Some(expected) = expected {
        assert!(stderr.contains(expected), "expected {expected:?}, got {stderr:?}");
    }
    stderr
}
