//! Where `focr` looks for the model when `--model` is `auto`, and what it
//! says when nothing holds it, without weights or the network: each run
//! has an empty working directory (so no ./artifacts/model), a temporary
//! per-user cache folder, and a proxy that refuses every connection, so a
//! download that should not happen fails instead of reaching the network.
//!
//! Unix only: the cache folder is redirected through `XDG_CACHE_HOME` (and
//! `HOME` on macOS); Windows names it through a known-folder lookup that no
//! variable redirects.
#![cfg(unix)]

use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Output, Stdio},
};

use image::{ImageFormat, Rgb, RgbImage};
use serde_json::Value;

/// The published near-exact files, in the order `focr` names them.
const NEAR_EXACT: [&str; 4] = [
    "falcon-ocr-v1.5-int16-g64.safetensors",
    "falcon-ocr-v1.5-draft-head.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// An empty working directory with a page in it, and a temporary home and
/// cache folder.
struct Sandbox {
    /// Holds everything.
    root: tempfile::TempDir,
}

impl Sandbox {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "home", "xdg-cache"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(root.path().join("work/page.png"), ImageFormat::Png)
            .unwrap();
        Self { root }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    /// `focr` run from the working directory with the sandbox's cache
    /// folder and the refusing proxy, no config file, stdin `/dev/null`.
    fn focr(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }

    /// [`Sandbox::focr`] with `stdin` written to its stdin pipe.
    fn piped(&self, arguments: &[&str], stdin: &[u8]) -> Output {
        let mut child = self
            .command(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A write focr no longer reads fails, which is fine.
        let _ = child.stdin.take().unwrap().write_all(stdin);
        child.wait_with_output().unwrap()
    }

    /// The command of [`Sandbox::focr`].
    fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .current_dir(self.path("work"))
            .env("HOME", self.path("home"))
            .env("XDG_CACHE_HOME", self.path("xdg-cache"))
            .env_remove("NO_PROXY")
            .env_remove("no_proxy");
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
        command.arg("--no-config").args(arguments);
        command
    }

    /// `doctor --json`'s record for `arguments` before `doctor`.
    fn doctor(&self, arguments: &[&str]) -> Value {
        let output = self.focr(&[arguments, &["doctor", "--json"]].concat());
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    }

    /// The download folder `focr` names, after checking it is inside the
    /// sandbox's cache folder.
    fn cache(&self) -> PathBuf {
        let record = self.doctor(&["--offline"]);
        let cache = PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap());
        let base = if cfg!(target_os = "macos") {
            self.path("home/Library/Caches")
        } else {
            self.path("xdg-cache")
        };
        assert!(cache.starts_with(&base), "{}", cache.display());
        cache
    }
}

/// A failure with exit code 1 and nothing on stdout; its stderr.
fn failure(output: &Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(output.stdout.is_empty(), "{}", String::from_utf8_lossy(&output.stdout));
    stderr
}

/// The manual command for `files`, up to its revision.
fn manual(files: &[&str]) -> String {
    format!(
        "hf download BEE-spoke-data/falcon-ocr-v1.5-cpu {} --revision ",
        files.join(" ")
    )
}

#[test]
fn offline_with_no_model_anywhere_fails_naming_the_files_and_the_command() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    for arguments in [&["--offline", "page.png"][..], &["--offline", "run", "page.png"]] {
        let stderr = failure(&sandbox.focr(arguments));
        assert!(
            stderr.contains(&format!(
                "error: no near-exact model in artifacts/model or {}, and --offline rules out downloading 4 files \
                 (906 MB); fetch them with: {}",
                cache.display(),
                manual(&NEAR_EXACT)
            )),
            "{stderr}"
        );
        assert!(
            stderr.trim_end().ends_with(&format!("--local-dir {}", cache.display())),
            "{stderr}"
        );
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // --escalate adds the near-exact file to the fast mode's.
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "page.png", "--escalate"]));
    assert!(
        stderr.contains(&manual(&[
            "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
            "falcon-ocr-v1.5-draft-head.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "falcon-ocr-v1.5-int16-g64.safetensors",
        ])),
        "{stderr}"
    );
    assert!(!cache.exists(), "--offline created {}", cache.display());
}

#[test]
fn an_explicit_model_folder_fails_with_the_manual_command_and_never_downloads() {
    let sandbox = Sandbox::new();
    let empty = sandbox.path("empty");
    fs::create_dir(&empty).unwrap();
    let cache = sandbox.cache();
    let stderr = failure(&sandbox.focr(&["--model", empty.to_str().unwrap(), "page.png"]));
    assert!(
        stderr.contains(&format!(
            "error: no near-exact model in {}: download the packed files: {}",
            empty.display(),
            manual(&NEAR_EXACT)
        )),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "--local-dir {} (or pass --model-file); or download the FP32 checkpoint: python \
             scripts/fetch_reference.py --output {}",
            empty.display(),
            empty.display()
        )),
        "{stderr}"
    );
    for word in ["downloading", "recognition", &cache.display().to_string()] {
        assert!(!stderr.contains(word), "{word:?} in {stderr}");
    }
    assert!(!cache.exists());
}

/// Without --offline: a run that fails its option, output or input checks
/// (an image on stdin included, which is read and decoded first) fails
/// before the lookup could download anything.
#[test]
fn nothing_is_downloaded_for_a_run_that_fails_its_checks() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let png = fs::read(sandbox.path("work/page.png")).unwrap();
    let failures = [
        (sandbox.focr(&["absent.png"]), "absent.png".to_owned()),
        (
            sandbox.focr(&["page.png", "--max-new-tokens", "0"]),
            "max_new_tokens must be positive".to_owned(),
        ),
        (
            sandbox.focr(&["page.png", "-o", "absent/page.txt"]),
            "-o absent/page.txt: the folder absent does not exist".to_owned(),
        ),
        (
            sandbox.focr(&["page.png", "--output-dir", "page.png"]),
            "--output-dir page.png is not a directory".to_owned(),
        ),
        (sandbox.piped(&[], &png[..40]), "decoding the image on stdin".to_owned()),
    ];
    for (output, expected) in failures {
        let stderr = failure(&output);
        assert!(stderr.contains(&expected), "{expected:?} not in {stderr}");
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // An image on stdin with --output-dir: a usage error, exit 2.
    let output = sandbox.piped(&["--output-dir", "pages"], &png);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.starts_with("error: stdin has no file name; use -o FILE"),
        "{stderr}"
    );
    // A whole image on stdin is decoded, and only then is the model looked
    // up.
    let stderr = failure(&sandbox.piped(&["--offline"], &png));
    assert!(stderr.contains("--offline rules out downloading"), "{stderr}");
    assert!(!cache.exists());
}

#[test]
fn doctor_reports_the_lookup_the_cache_and_what_recognition_downloads() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert_eq!(lookup["dir"], Value::Null);
    assert_eq!(lookup["looked_in"], serde_json::json!(["artifacts/model", cache]));
    let files: Vec<_> = lookup["cache"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| (file["name"].as_str().unwrap(), file["present"].as_bool().unwrap()))
        .collect();
    assert_eq!(files, NEAR_EXACT.map(|name| (name, false)));
    let download = &lookup["download"];
    assert_eq!(download["automatic"], false);
    assert_eq!(
        download["from"],
        "https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu"
    );
    assert_eq!(download["into"], serde_json::json!(cache));
    assert_eq!(download["bytes"], 905_946_727);
    assert!(
        record["error"].as_str().unwrap().contains("--offline rules out"),
        "{record}"
    );
    // Without --offline, recognition would download them.
    let record = sandbox.doctor(&[]);
    assert_eq!(record["model_lookup"]["download"]["automatic"], true);
    let error = record["error"].as_str().unwrap();
    assert!(
        error.starts_with(&format!(
            "no near-exact model in artifacts/model or {}: recognition (focr <image>) downloads 4 files (906 MB) \
             from https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu into {} on first use; or fetch them \
             with: {}",
            cache.display(),
            cache.display(),
            manual(&NEAR_EXACT)
        )),
        "{error}"
    );
    // The text rows, which doctor prints by default.
    let output = sandbox.focr(&["--offline", "doctor"]);
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(serde_json::from_str::<Value>(&text).is_err(), "{text}");
    for row in [
        format!("model: none (looked in artifacts/model, then {})", cache.display()),
        format!("cache: {} (0 of the 4 near-exact files)", cache.display()),
        format!("cache: {:41} (missing, 806 MB)", NEAR_EXACT[0]),
        "plan: none (no near-exact model in artifacts/model or".to_owned(),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!cache.exists(), "doctor created {}", cache.display());
}

#[test]
fn cache_files_of_the_right_names_and_wrong_sizes_count_as_missing() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    fs::create_dir_all(&cache).unwrap();
    for name in NEAR_EXACT {
        fs::write(cache.join(name), b"short").unwrap();
    }
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert!(
        lookup["cache"]["files"]
            .as_array()
            .unwrap()
            .iter()
            .all(|file| file["present"] == false),
        "{lookup}"
    );
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    assert!(
        stderr.contains("--offline rules out downloading 4 files (906 MB)"),
        "{stderr}"
    );
    // Nothing in the cache folder was touched.
    for name in NEAR_EXACT {
        assert_eq!(fs::read(cache.join(name)).unwrap(), b"short");
    }
}
