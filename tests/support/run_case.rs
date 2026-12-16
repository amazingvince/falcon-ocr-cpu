//! The case of a test of the `focr` command line: a temporary working
//! directory with one valid page, the program run from it with no config
//! file and no download, and the check of an error exit. The test files
//! that include it each use part of it.
#![allow(dead_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use image::{ImageFormat, Rgb, RgbImage};

pub(crate) struct Case {
    pub(crate) directory: tempfile::TempDir,
    pub(crate) valid: PathBuf,
}

impl Case {
    pub(crate) fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let valid = directory.path().join("valid.png");
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(&valid, ImageFormat::Png)
            .unwrap();
        Self { directory, valid }
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    pub(crate) fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    /// `focr --model <absent dir> [global] run [run]`, from the case's
    /// directory.
    pub(crate) fn run(&self, global: &[&str], run: &[&str]) -> Output {
        self.run_with(&self.path("no-model"), global, run)
    }

    /// [`Case::run`] with the model directory `model`.
    pub(crate) fn run_with(&self, model: &Path, global: &[&str], run: &[&str]) -> Output {
        focr()
            .current_dir(self.directory.path())
            .arg("--model")
            .arg(model)
            .args(global)
            .arg("run")
            .args(run)
            .output()
            .unwrap()
    }
}

/// The command-line program under test, which reads no config file and
/// never downloads the model.
pub(crate) fn focr() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command.args(["--no-config", "--offline"]);
    command
}

pub(crate) fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// A failure with an exit code, nothing on stdout, and `expected` on stderr.
pub(crate) fn assert_error(output: &Output, expected: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success(), "unexpectedly succeeded: {stderr}");
    assert!(output.status.code().is_some(), "terminated without an exit code");
    assert!(
        output.stdout.is_empty(),
        "error path emitted output: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(stderr.contains(expected), "expected {expected:?}, got {stderr:?}");
    stderr
}
