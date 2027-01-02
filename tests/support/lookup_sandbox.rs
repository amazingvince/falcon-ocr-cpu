//! A sandbox for running `focr` without weights or the network: an empty
//! working directory (so no ./artifacts/model), a temporary per-user cache
//! folder on Unix, and a proxy that refuses every connection, so a download that
//! should not happen fails instead of reaching the network. The test files
//! that include it each use part of it. Windows names the empty model folder
//! explicitly because its known-folder cache lookup cannot be redirected.
#![allow(dead_code)]

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Output, Stdio},
};

#[path = "images.rs"]
mod images;
use serde_json::Value;

use super::packed_fixture::fabricate_packed;

#[path = "cli_run.rs"]
pub(crate) mod cli_run;

/// Keep Windows runs out of the real model cache; Unix redirects its cache.
const FLAGS: &[&str] = if cfg!(windows) {
    &["--no-config", "--model", "artifacts/model"]
} else {
    &["--no-config"]
};

/// The published unified files, in the order `focr` names them.
pub(crate) const UNIFIED: [&str; 3] = [
    "falcon-ocr-v1.5-unified.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// The published sizes of [`UNIFIED`].
pub(crate) const UNIFIED_SIZES: [u64; 3] = [301_764_616, 5_063_163, 4_352];

/// The published near-exact files, in the order `focr` names them.
pub(crate) const NEAR_EXACT: [&str; 4] = [
    "falcon-ocr-v1.5-int16-g64.safetensors",
    "falcon-ocr-v1.5-draft-head.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// The published sizes of [`NEAR_EXACT`].
pub(crate) const NEAR_EXACT_SIZES: [u64; 4] = [806_440_736, 94_438_476, 5_063_163, 4_352];

/// An empty working directory with a page in it, and a temporary home and
/// cache folder.
pub(crate) struct Sandbox {
    /// Holds everything.
    root: tempfile::TempDir,
    isolation: cli_run::Isolation,
}

impl Sandbox {
    pub(crate) fn new() -> Self {
        Self::with_cache_home(Path::new("xdg-cache"))
    }

    /// A sandbox whose `XDG_CACHE_HOME` is `name` inside it.
    pub(crate) fn with_cache_home(name: &Path) -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "home"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        let xdg_cache = root.path().join(name);
        fs::create_dir(&xdg_cache).unwrap();
        images::white_png(&root.path().join("work/page.png"));
        let isolation = cli_run::Isolation {
            cache: name.to_owned(),
            config: None,
            removals: &["RAYON_NUM_THREADS", "RAYON_RS_NUM_CPUS"],
        };
        Self { root, isolation }
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    /// The near-exact files in `cache` at their published sizes, as sparse
    /// files of zeros; with `header`, the packed file starts with a valid
    /// kernel-ready header (whose tensors are not there).
    pub(crate) fn fill_cache(&self, cache: &Path, header: bool) {
        fs::create_dir_all(cache).unwrap();
        for (name, size) in NEAR_EXACT.into_iter().zip(NEAR_EXACT_SIZES) {
            let path = cache.join(name);
            if header && name == NEAR_EXACT[0] {
                fabricate_packed(&path, "w16-body-kv-q16");
            }
            let file = fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
            file.set_len(size).unwrap();
        }
    }

    /// `focr` run from the working directory with the sandbox's cache
    /// folder and the refusing proxy, no config file, stdin `/dev/null`.
    pub(crate) fn focr(&self, arguments: &[&str]) -> Output {
        self.isolation
            .command(self.root.path(), FLAGS)
            .args(arguments)
            .output()
            .unwrap()
    }

    /// [`Sandbox::focr`] with each `(name, value)` of `environment` set
    /// after the sandbox's own variables.
    pub(crate) fn focr_with(&self, environment: &[(&str, &str)], arguments: &[&str]) -> Output {
        self.isolation
            .command(self.root.path(), FLAGS)
            .args(arguments)
            .envs(environment.iter().copied())
            .output()
            .unwrap()
    }

    /// [`Sandbox::focr`] with `stdin` written to its stdin pipe.
    pub(crate) fn piped(&self, arguments: &[&str], stdin: &[u8]) -> Output {
        let mut child = self
            .isolation
            .command(self.root.path(), FLAGS)
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A write focr no longer reads fails, which is fine.
        let _ = child.stdin.take().unwrap().write_all(stdin);
        child.wait_with_output().unwrap()
    }

    /// `doctor --json`'s record for `arguments` before `doctor`.
    pub(crate) fn doctor(&self, arguments: &[&str]) -> Value {
        let output = self.focr(&[arguments, &["doctor", "--json"]].concat());
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    }

    /// The download folder `focr` names, after checking it is inside the
    /// sandbox's cache folder.
    pub(crate) fn cache(&self) -> PathBuf {
        let record = self.doctor(&["--offline"]);
        let cache = PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap());
        let base = if cfg!(target_os = "macos") {
            self.path("home/Library/Caches")
        } else {
            self.root.path().join(&self.isolation.cache)
        };
        assert!(cache.starts_with(&base), "{}", cache.display());
        cache
    }
}

/// The error of `--drafter DRAFTER` without a head at `missing`: it names
/// the flag and the command that fetches the published head into the folder.
pub(crate) fn no_head(drafter: &str, missing: &Path) -> String {
    let dir = missing.parent().unwrap();
    format!(
        "--drafter {drafter} drafts from a draft head, and there is none at {}: pass --draft-head FILE, or \
         download the published head with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu {} --revision {} \
         --local-dir {}",
        missing.display(),
        missing.file_name().unwrap().to_str().unwrap(),
        "ac2a99c688596ce9193a8a6bf8eb99789ac37e5e",
        dir.display()
    )
}
