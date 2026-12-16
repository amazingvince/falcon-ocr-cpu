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

use image::{ImageFormat, Rgb, RgbImage};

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
        case.page("valid.png");
        case
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    pub fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    /// A draft head file at `name`: its header is one the loader reads (the
    /// run checks it before it looks for a model), its tensors are not there.
    pub fn draft_head(&self, name: &str) -> PathBuf {
        let header = br#"{"__metadata__":{"format":"falcon-ocr-draft-head-v1","image":"false","layers":"0,1,2"}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        self.write(name, &bytes)
    }

    /// A small white PNG page at `name`.
    pub fn page(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(&path, ImageFormat::Png)
            .unwrap();
        path
    }

    /// A model folder whose checkpoint is found and fails its SHA-256 at
    /// the load: `--mode exact` gets past every path check with it.
    pub fn stub(&self) -> &'static str {
        self.write("stub/model.safetensors", b"stub");
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model-config.json");
        fs::copy(config, self.path("stub/config.json")).unwrap();
        // A run asks for the tokenizer files before it loads any weights.
        self.write("stub/tokenizer.json", b"{}");
        self.write("stub/tokenizer_config.json", b"{}");
        "stub"
    }

    /// `focr --offline` from the case's directory, reading the config file
    /// `config` (none: `--no-config`).
    pub fn focr(&self, config: Option<&str>) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command.current_dir(self.directory.path());
        match config {
            Some(config) => command.args(["--config", config]),
            None => command.arg("--no-config"),
        };
        command.arg("--offline");
        command
    }

    /// `focr --model <absent> ARGS`, with no config file.
    pub fn run(&self, args: &[&str]) -> Command {
        let mut command = self.focr(None);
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

/// The stderr of `output`, which failed with exit 1 and said `expected`.
pub fn fails(output: &Output, expected: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains(expected), "expected {expected:?}, got {stderr:?}");
    stderr
}

pub fn output(command: &mut Command) -> Output {
    command.output().unwrap()
}

/// A successful record of `path`.
pub fn record(path: &str) -> String {
    format!("{{\"path\":\"{path}\",\"page\":0,\"text\":\"t\"}}\n")
}

pub fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}
