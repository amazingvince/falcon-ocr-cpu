//! The case of a test of the `focr` command line: a temporary working
//! directory with one valid page, the program run from it with no config
//! file and no download, and the check of an error exit. The test files
//! that include it each use part of it.
#![allow(dead_code)]

use std::{
    path::{Path, PathBuf},
    process::Output,
};

#[path = "files.rs"]
pub(crate) mod files;
#[path = "images.rs"]
mod images;
use super::cli_run::cli;
use images::white_png;

pub(crate) struct Case {
    pub(crate) directory: tempfile::TempDir,
    pub(crate) valid: PathBuf,
}

impl Case {
    pub(crate) fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let valid = directory.path().join("valid.png");
        white_png(&valid);
        Self { directory, valid }
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    /// `focr --model <absent dir> [global] run [run]`, from the case's
    /// directory.
    pub(crate) fn run(&self, global: &[&str], run: &[&str]) -> Output {
        self.run_with(&self.path("no-model"), global, run)
    }

    /// [`Case::run`] with the model directory `model`.
    pub(crate) fn run_with(&self, model: &Path, global: &[&str], run: &[&str]) -> Output {
        cli(Some(self.directory.path()), None, None)
            .arg("--model")
            .arg(model)
            .args(global)
            .arg("run")
            .args(run)
            .output()
            .unwrap()
    }
}

pub(crate) fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}
