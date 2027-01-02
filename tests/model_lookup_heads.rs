//! Where `focr` finds the draft head of `--drafter head` and `both`: beside
//! the model files, in the folder that serves the run, or named by
//! `--draft-head`; and what a run and `doctor` say when it is not there.
//! The sandbox is that of `tests/model_lookup.rs`.
//!
//! Unix only: the cache folder is redirected through `XDG_CACHE_HOME`.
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
use lookup_sandbox::cli_run::failure;
use lookup_sandbox::{NEAR_EXACT, Sandbox, no_head};
#[path = "support/downloader.rs"]
mod downloader;
use downloader::downloads;

/// `--drafter head` or `both` without --draft-head drafts from the head the
/// automatic choice would take (the w4 one in w4 mode), and without it a
/// run fails naming where it looked and --draft-head; doctor reports it as
/// the reason there is no plan.
#[test]
fn an_explicit_head_drafter_drafts_from_the_published_head() {
    let sandbox = Sandbox::new();
    let model = sandbox.path("model");
    fs::create_dir(&model).unwrap();
    fabricate_packed(&model.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    packed_fixture::fabricate_tokenizer(&model);
    let head = model.join(NEAR_EXACT[1]);
    let w4_head = model.join("falcon-ocr-v1.5-draft-head-w4.safetensors");
    let with = |drafter: &str, mode: &str, command: &str| {
        let arguments = [
            "--model",
            model.to_str().unwrap(),
            "--mode",
            mode,
            "--drafter",
            drafter,
            command,
        ];
        sandbox.focr(&arguments)
    };
    let stderr = failure(&with("head", "near-exact", "page.png"), 1, None);
    assert_eq!(stderr, format!("error: {}\n", no_head("head", &head)));
    for (drafter, mode, missing) in [
        ("head", "near-exact", &head),
        ("both", "near-exact", &head),
        ("head", "w4", &w4_head),
    ] {
        // The folder holds no w4 weights, which the plan's reason names
        // before the head, as a run would.
        let reason = if mode == "w4" {
            format!("no w4 model in {}", model.display())
        } else {
            no_head(drafter, missing)
        };
        let output = with(drafter, mode, "doctor");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(report.contains(&format!("plan: none ({reason}")), "{report}");
        assert!(report.contains(&format!("{} (missing)", missing.display())), "{report}");
        fs::write(missing, b"stub").unwrap();
        // doctor reads no tensor of it; the folder holds no w4 weights, so
        // that plan is none.
        let output = with(drafter, mode, "doctor");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report = String::from_utf8_lossy(&output.stdout);
        let source = if drafter == "both" { "n-gram then " } else { ", " };
        let planned = format!("{source}draft head {}", missing.display());
        assert_eq!(report.contains(&planned), mode != "w4", "{report}");
        fs::remove_file(missing).unwrap();
    }
    // The w4 head is not the stock modes' fallback.
    fs::write(&w4_head, b"stub").unwrap();
    let report = String::from_utf8(with("head", "near-exact", "doctor").stdout).unwrap();
    assert!(
        report.contains(&format!("plan: none ({}", no_head("head", &head))),
        "{report}"
    );
}

/// A head is optional until explicitly requested. The same folder can
/// serve a default run and be passed over for a run with a head drafter.
#[test]
fn a_required_draft_head_can_move_the_lookup_to_the_cache() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let local = sandbox.path("work/artifacts/model");
    fs::create_dir_all(&local).unwrap();
    fabricate_packed(&local.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    for name in &NEAR_EXACT[2..] {
        fs::write(local.join(name), b"{}").unwrap();
    }
    let missing = Path::new("artifacts/model").join(NEAR_EXACT[1]);
    let record = sandbox.doctor(&["--mode", "near-exact", "--drafter", "head"]);
    assert_eq!(record["model_lookup"]["found"], "none");
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .contains(&downloads("with these options"))
    );
    assert_eq!(
        record["model_lookup"]["passed_over"][0]["reason"],
        no_head("head", &missing)
    );
    assert_eq!(
        record["model_lookup"]["download"]["files"],
        serde_json::json!(NEAR_EXACT)
    );
    assert!(record["plan"].is_null());
    assert!(!cache.exists());

    sandbox.fill_cache(&cache, true);
    for drafter in ["head", "both"] {
        let record = sandbox.doctor(&["--offline", "--mode", "near-exact", "--drafter", drafter]);
        let lookup = &record["model_lookup"];
        assert_eq!(lookup["found"], "cache", "{record}");
        assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
        assert_eq!(lookup["passed_over"][0]["reason"], no_head(drafter, &missing));
        assert_eq!(
            record["plan"]["draft_head"],
            serde_json::json!(cache.join(NEAR_EXACT[1]))
        );
        // The sparse weights fail at load, after the run chose the same folder.
        let stderr = failure(
            &sandbox.focr(&["--offline", "--mode", "near-exact", "--drafter", drafter, "page.png"]),
            1,
            None,
        );
        assert!(
            stderr.starts_with(&format!(
                "warning: passed over artifacts/model: {}\n",
                no_head(drafter, &missing)
            )),
            "{stderr}"
        );
        assert!(
            stderr.contains(&format!("loading the model from {}", cache.display())),
            "{stderr}"
        );
    }
    // A head that a flag names is looked for where the flag says, and a
    // run refuses one that is not a file before it looks for a model.
    packed_fixture::fabricate_draft_head_with(&sandbox.path("work/mine"), packed_fixture::DRAFT_HEAD_HEADER);
    for args in [
        &["--mode", "near-exact"][..],
        &["--mode", "near-exact", "--drafter", "ngram"],
        &["--mode", "near-exact", "--drafter", "head", "--draft-head", "mine"],
    ] {
        let record = sandbox.doctor(args);
        assert_eq!(record["model_lookup"]["found"], "local", "{record}");
        assert!(record["plan"].is_object(), "{record}");
    }
    fs::write(local.join(NEAR_EXACT[1]), b"stub").unwrap();
    assert_eq!(
        sandbox.doctor(&["--mode", "near-exact", "--drafter", "head"])["model_lookup"]["found"],
        "local"
    );
}

/// W4 drafts from its own head; the stock modes' head is not needed.
#[test]
fn w4_uses_its_own_head_before_choosing_a_folder() {
    let sandbox = Sandbox::new();
    let local = sandbox.path("work/artifacts/model");
    fs::create_dir_all(&local).unwrap();
    fabricate_packed(
        &local.join("falcon-ocr-v1.5-int4-qat-g32.safetensors"),
        "w4-body-kv-q4r",
    );
    fabricate_packed(&local.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    for name in &NEAR_EXACT[2..] {
        fs::write(local.join(name), b"{}").unwrap();
    }
    let args = ["--offline", "--mode", "w4", "--drafter", "both"];
    let w4_head = "falcon-ocr-v1.5-draft-head-w4.safetensors";
    let record = sandbox.doctor(&args);
    assert_eq!(
        record["model_lookup"]["passed_over"][0]["reason"],
        no_head("both", &Path::new("artifacts/model").join(w4_head))
    );
    fs::write(local.join(w4_head), b"stub").unwrap();
    assert_eq!(sandbox.doctor(&args)["model_lookup"]["found"], "local");
    assert!(!local.join(NEAR_EXACT[1]).exists());
}

/// `doctor --drafter head` in a folder that serves the weights but lacks the
/// head reports what is missing as the reason there is no plan, in the text
/// and in the JSON record, and loads nothing; `run` and `trace` fail
/// there.
#[test]
fn doctor_reports_a_folder_that_lacks_the_head_it_drafts_from() {
    let sandbox = Sandbox::new();
    let model = sandbox.path("model");
    fs::create_dir(&model).unwrap();
    fabricate_packed(&model.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    packed_fixture::fabricate_tokenizer(&model);
    let message = no_head("head", &model.join(NEAR_EXACT[1]));
    let folder = model.to_str().unwrap();
    let text = sandbox.focr(&[
        "--mode",
        "near-exact",
        "--model",
        folder,
        "--drafter",
        "head",
        "doctor",
        "--load",
    ]);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let text = String::from_utf8(text.stdout).unwrap();
    for row in [
        format!("plan: none ({message})"),
        format!("model: {} (--model)", model.display()),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!text.contains("load:"), "{text}");
    let json = sandbox.focr(&[
        "--mode",
        "near-exact",
        "--model",
        folder,
        "--drafter",
        "head",
        "doctor",
        "--load",
        "--json",
    ]);
    assert!(json.status.success(), "{}", String::from_utf8_lossy(&json.stderr));
    let record: Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(record["plan"], Value::Null, "{record}");
    assert_eq!(record["error"], message.as_str(), "{record}");
    assert_eq!(record["load"], Value::Null, "{record}");
    assert_eq!(record["model_lookup"]["found"], "explicit", "{record}");
    // The head named by --draft-head is not looked for beside the weights.
    let stub = sandbox.path("stub-head.safetensors");
    packed_fixture::fabricate_draft_head_with(&stub, packed_fixture::DRAFT_HEAD_HEADER);
    let record = sandbox.doctor(&[
        "--mode",
        "near-exact",
        "--model",
        folder,
        "--drafter",
        "head",
        "--draft-head",
        stub.to_str().unwrap(),
    ]);
    assert!(record["plan"].is_object(), "{record}");
    assert_eq!(record["error"], Value::Null, "{record}");
    // A run fails there, with the same message.
    let stderr = failure(
        &sandbox.focr(&[
            "--mode",
            "near-exact",
            "--model",
            folder,
            "--drafter",
            "head",
            "page.png",
        ]),
        1,
        None,
    );
    assert_eq!(stderr, format!("error: {message}\n"));
}

/// `doctor --drafter head` with no folder that serves the model reports the
/// lookup, as plain `doctor` does: the folder's own reason comes first, as
/// in a run, because a folder that holds no model has no head to miss (the
/// download brings it).
#[test]
fn doctor_with_a_head_drafter_and_no_model_anywhere_reports_the_lookup() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let text = sandbox.focr(&["--offline", "--drafter", "head", "doctor"]);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let text = String::from_utf8(text.stdout).unwrap();
    for row in [
        "plan: none (no unified model in artifacts/model or ".to_owned(),
        format!("model: none (looked in artifacts/model, then {})", cache.display()),
        format!("cache: {} (0 of the 3 unified files)", cache.display()),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!text.contains("drafts from a draft head"), "{text}");
    let record = sandbox.doctor(&["--offline", "--drafter", "both"]);
    assert_eq!(record["plan"], Value::Null, "{record}");
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .starts_with("no unified model in artifacts/model or "),
        "{record}"
    );
    assert_eq!(record["model_lookup"]["found"], "none", "{record}");
    assert!(!cache.exists(), "doctor created {}", cache.display());
}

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
        let stderr = failure(&sandbox.focr(&arguments), 1, None);
        assert!(
            stderr.contains(&format!(
                "(recognition, {recognition}, downloads the model files on first use); fetch "
            )),
            "{stderr}"
        );
    }
}
