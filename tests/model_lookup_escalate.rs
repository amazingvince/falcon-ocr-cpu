//! More of where `focr` looks for the model and what it says, in the
//! sandbox of `tests/model_lookup.rs` (no weights, no network): the folder
//! an escalating run reads, the files `doctor` counts for a packed file run
//! with another cache, and the recognition a command that never downloads
//! points to.
//!
//! Unix only, as `tests/model_lookup.rs` is.
#![cfg(unix)]

use std::{fs, path::Path};

use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};
use serde_json::Value;

#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;
#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
use lookup_sandbox::{NEAR_EXACT, NEAR_EXACT_SIZES, Sandbox, failure};

/// The published packed file of fast mode.
const FAST: &str = "falcon-ocr-v1.5-int8-gptq-g64.safetensors";
/// The published packed file of w4 mode.
const W4: &str = "falcon-ocr-v1.5-int4-qat-g32.safetensors";

/// The names and sizes of the published files of `mode`, as `doctor` lists
/// them.
fn published(sandbox: &Sandbox, mode: &str) -> Vec<(String, u64)> {
    let record = sandbox.doctor(&["--offline", "--mode", mode]);
    record["model_lookup"]["cache"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| {
            (
                file["name"].as_str().unwrap().to_owned(),
                file["bytes"].as_u64().unwrap(),
            )
        })
        .collect()
}

/// The profile of the packed file `name`, if it is one.
fn profile(name: &str) -> Option<&'static str> {
    match name {
        W4 => Some("w4-body-kv-q4r"),
        FAST => Some("w8-body-kv-q8"),
        _ if name == NEAR_EXACT[0] => Some("w16-body-kv-q16"),
        _ => None,
    }
}

/// `name` in `dir`: a kernel-ready header when it is a packed file, else
/// `{}`; with `size`, padded with zeros to that many bytes.
fn put(dir: &Path, name: &str, size: Option<u64>) {
    fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    match profile(name) {
        Some(profile) => fabricate_packed(&path, profile),
        None => fs::write(&path, b"{}").unwrap(),
    }
    if let Some(size) = size {
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .set_len(size)
            .unwrap();
    }
}

/// A w4 run with `--escalate` passes over a ./artifacts/model whose fast
/// file does not read, naming why, and reads the complete cache folder
/// (where the header-only weights then fail to load); without a fast file
/// the folder serves, and the rereads go straight to near-exact.
#[test]
fn an_escalating_w4_run_passes_over_a_folder_whose_fast_file_does_not_read() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let mut files = published(&sandbox, "w4");
    files.extend(published(&sandbox, "fast").into_iter().filter(|(name, _)| name == FAST));
    files.extend(NEAR_EXACT.iter().map(|name| name.to_string()).zip(NEAR_EXACT_SIZES));
    for (name, size) in &files {
        put(&cache, name, Some(*size));
    }
    let local = sandbox.path("work/artifacts/model");
    for name in [W4, NEAR_EXACT[0], NEAR_EXACT[2], NEAR_EXACT[3]] {
        put(&local, name, None);
    }
    fs::write(local.join(FAST), b"garbage").unwrap();
    let arguments = ["--offline", "--mode", "w4", "page.png", "--escalate"];
    let stderr = failure(&sandbox.focr(&arguments));
    assert!(
        stderr.starts_with(&format!(
            "warning: passed over artifacts/model: --escalate fast model is invalid: read {}: ",
            Path::new("artifacts/model").join(FAST).display()
        )) && stderr.contains(&format!("error: loading the model from {}", cache.display())),
        "{stderr}"
    );
    fs::remove_file(local.join(FAST)).unwrap();
    let stderr = failure(&sandbox.focr(&arguments));
    assert!(
        !stderr.contains("passed over")
            && stderr
                .contains("note: no fast-mode weights found; --escalate will escalate w4 pages directly to near-exact")
            && stderr.contains("error: loading the model from artifacts/model"),
        "{stderr}"
    );
}

/// `doctor` counts the files of the mode a packed file's weights belong
/// to, whatever cache `--kv-cache` gives the profile that runs.
#[test]
fn doctor_counts_the_files_of_the_packed_file_s_weights() {
    let sandbox = Sandbox::new();
    let file = sandbox.path("fast.safetensors");
    fabricate_packed(&file, "w8-body-kv-q8");
    let fast: Vec<_> = published(&sandbox, "fast")
        .into_iter()
        .map(|(name, _)| Value::from(name))
        .collect();
    for (kv, profile) in [(None, "w8-body-kv-q8"), (Some("q8r"), "w8-body-kv-q8r")] {
        let mut arguments = vec!["--offline", "--model-file", file.to_str().unwrap()];
        arguments.extend(kv.iter().flat_map(|kv| ["--kv-cache", *kv]));
        let record = sandbox.doctor(&arguments);
        assert_eq!(record["plan"]["profile"], profile, "{record}");
        let lookup = &record["model_lookup"];
        assert_eq!(lookup["mode"], "fast", "{record}");
        let names: Vec<_> = lookup["cache"]["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|file| file["name"].clone())
            .collect();
        assert_eq!(names, fast, "{record}");
    }
}

/// A command that never downloads points to the recognition that
/// downloads the files it lists: that of their mode. A build without the
/// downloader has no such recognition to point to.
#[cfg(feature = "download")]
#[test]
fn a_command_that_never_downloads_names_the_recognition_of_its_mode() {
    let sandbox = Sandbox::new();
    for (mode, recognition) in [
        (None, "focr <image>"),
        (Some("fast"), "focr --mode fast <image>"),
        (Some("w4"), "focr --mode w4 <image>"),
    ] {
        let mut arguments: Vec<&str> = mode.iter().flat_map(|mode| ["--mode", *mode]).collect();
        arguments.push("inspect");
        let stderr = failure(&sandbox.focr(&arguments));
        assert!(
            stderr.contains(&format!(
                "(recognition, {recognition}, downloads the model files on first use); fetch "
            )),
            "{stderr}"
        );
    }
}
