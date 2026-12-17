//! A working directory for the tests of the files a run reads and writes:
//! a page in it, `focr --offline` run from it with an absent model folder
//! or a stub, and the helpers that read what a run printed. The test files
//! that include it each use part of it.
#![allow(dead_code)]

use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

use super::cli_run::cli;
#[path = "files.rs"]
pub(crate) mod files;
#[path = "images.rs"]
mod images;
use files::write_file;
use images::white_png;

/// The error of a run that got past every path check to the absent model.
pub const NO_MODEL: &str = "no near-exact model in";
/// The error of a run that got past every path check to the stub's load.
pub const STUB_LOAD: &str = "checkpoint SHA-256 mismatch";

/// A temporary working directory with a page in it, `valid.png`.
pub struct Case {
    pub directory: tempfile::TempDir,
}

impl Case {
    pub fn new() -> Self {
        let case = Self {
            directory: tempfile::tempdir().unwrap(),
        };
        white_png(&case.path("valid.png"));
        case
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    /// A model folder whose checkpoint is found and fails its SHA-256 at
    /// the load: `--mode exact` gets past every path check with it.
    pub fn stub(&self) -> &'static str {
        write_file(self.directory.path(), "stub/model.safetensors", b"stub");
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model-config.json");
        fs::copy(config, self.path("stub/config.json")).unwrap();
        // A run asks for the tokenizer files before it loads any weights.
        write_file(self.directory.path(), "stub/tokenizer.json", b"{}");
        write_file(self.directory.path(), "stub/tokenizer_config.json", b"{}");
        "stub"
    }

    /// `focr --model <absent> ARGS`, with no config file.
    pub fn run(&self, args: &[&str]) -> Command {
        let mut command = cli(Some(self.directory.path()), None, None);
        command.args(["--model", "absent"]).args(args);
        command
    }

    /// The file `name` opened for appending, for a redirected stream.
    pub fn append(&self, name: &str) -> Stdio {
        Stdio::from(OpenOptions::new().append(true).open(self.path(name)).unwrap())
    }

    /// The file `name` opened for reading, for a redirected stdin.
    pub fn read(&self, name: &str) -> Stdio {
        Stdio::from(File::open(self.path(name)).unwrap())
    }
}

pub fn output(command: &mut Command) -> Output {
    command.output().unwrap()
}

pub fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}
