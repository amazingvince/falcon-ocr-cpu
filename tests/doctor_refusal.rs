//! A request the runner refuses is the whole `doctor` report: no plan, and
//! nothing computed from one (the decode floor of `--probe`, the download a
//! run would make, the batch size a plan would take), whatever the folder
//! holds, in `focr doctor` and `focr eval doctor`, in text and in JSON. What
//! does not depend on the plan (the host, the files found, the memory probe,
//! the folder lookup) stays. Each run is in the sandbox of
//! `tests/model_lookup.rs`, with a kernel-ready header in place of weights.
use std::{collections::HashMap, fs, path::Path, process::Output};

use serde_json::Value;

// The sandbox's helper reads these through `super`.
use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use lookup_sandbox::Sandbox;

/// The near-exact file of a folder.
const NEAR_EXACT_FILE: &str = "falcon-ocr-v1.5-int16-g64.safetensors";

/// A draft head that is not there: a refusal that is no usage error.
const NO_SUCH_HEAD: &[&str] = &["--drafter", "head", "--draft-head", "missing-head.safetensors"];

/// What that refusal says.
const NO_SUCH_HEAD_MESSAGE: &str = "--draft-head missing-head.safetensors does not exist";

/// A folder named `model` in the sandbox's working directory that the
/// weights resolve from: a kernel-ready near-exact header, whose tensors are
/// not there (`doctor` reads no tensors).
fn model_folder(sandbox: &Sandbox) -> &'static str {
    let dir = sandbox.path("work/model");
    fs::create_dir(&dir).unwrap();
    packed_fixture::fabricate_packed(&dir.join(NEAR_EXACT_FILE), "w16-body-kv-q16");
    packed_fixture::fabricate_tokenizer(&dir);
    "model"
}

/// The JSON record of `output`, which succeeded.
fn record(output: &Output) -> Value {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A report that carries the reason there is no plan and no value derived
/// from a plan: the plan is null, the error says `message`, the memory probe
/// ran (it depends on the host and `--threads`, not on a plan) without a
/// decode floor.
fn assert_refused(report: &Value, message: &str, context: &str) {
    assert_eq!(report["plan"], Value::Null, "{context}: {report}");
    let error = report["error"].as_str().unwrap_or_default();
    assert!(error.contains(message), "{context}: {report}");
    let probe = &report["probe"];
    assert!(
        probe["median_gb_per_s"].as_f64().is_some_and(|rate| rate > 0.0),
        "{context}: {report}"
    );
    assert_eq!(probe["decode_floor_ms"], Value::Null, "{context}: {report}");
    assert_eq!(report["load"], Value::Null, "{context}: {report}");
}

/// With weights that resolve, a refused request has no plan and so no decode
/// floor: the floor derives from the plan's bytes. The same flags without the
/// refusal have both (the control).
#[test]
fn a_refused_request_has_no_plan_and_no_decode_floor() {
    let sandbox = Sandbox::new();
    let model = model_folder(&sandbox);
    let base = ["--offline", "--model", model, "--threads", "2"];
    let control = record(&sandbox.focr(&[&base[..], &["doctor", "--json", "--probe"]].concat()));
    assert!(control["plan"].is_object(), "{control}");
    assert!(
        control["probe"]["decode_floor_ms"].as_f64().is_some_and(|ms| ms > 0.0),
        "{control}"
    );
    let refused = sandbox.focr(&[&base[..], NO_SUCH_HEAD, &["doctor", "--json", "--probe"]].concat());
    assert_refused(&record(&refused), NO_SUCH_HEAD_MESSAGE, "doctor --json");
    // The text report reads the same report.
    let text = sandbox.focr(&[&base[..], NO_SUCH_HEAD, &["doctor", "--probe"]].concat());
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains(&format!("plan: none ({NO_SUCH_HEAD_MESSAGE})")), "{text}");
    assert!(text.contains("probe: "), "{text}");
    assert!(!text.contains("decode floor"), "{text}");
    // The host and the files found stay.
    assert!(text.starts_with("host: "), "{text}");
    assert!(text.contains(&format!("file: packed near-exact  {model}")), "{text}");
}

/// `eval doctor` reports a refused request the same way.
#[test]
fn eval_doctor_reports_a_refused_request_without_a_plan() {
    let sandbox = Sandbox::new();
    let model = model_folder(&sandbox);
    let file = format!("{model}/{NEAR_EXACT_FILE}");
    let flags = ["eval", "--model-file", &file, "--threads", "2"];
    let control = record(&sandbox.focr(&[&flags[..], &["doctor", "--probe"]].concat()));
    assert!(control["plan"].is_object(), "{control}");
    assert!(control["probe"]["decode_floor_ms"].as_f64().is_some(), "{control}");
    let refused = sandbox.focr(&[&flags[..], NO_SUCH_HEAD, &["doctor", "--probe"]].concat());
    assert_refused(&record(&refused), NO_SUCH_HEAD_MESSAGE, "eval doctor");
    // A head drafter without a draft head is refused by the preflight.
    let refused = sandbox.focr(&[&flags[..], &["--drafter", "both", "doctor", "--probe"]].concat());
    assert_refused(
        &record(&refused),
        "the draft-head drafters need a draft head file",
        "eval doctor --drafter both",
    );
}

/// A refused request recommends no download: the lookup is reported (the
/// folders looked in, the cache folder), but not what recognition would fetch
/// for a run that is refused before it looks for a model.
#[test]
fn a_refused_request_recommends_no_download() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    // The control: with nothing anywhere, the published files would download.
    let control = sandbox.doctor(&[]);
    assert!(control["model_lookup"]["download"].is_object(), "{control}");
    let report = sandbox.doctor(NO_SUCH_HEAD);
    assert_eq!(report["plan"], Value::Null, "{report}");
    assert!(
        report["error"].as_str().unwrap().contains(NO_SUCH_HEAD_MESSAGE),
        "{report}"
    );
    let lookup = &report["model_lookup"];
    assert!(lookup["download"].is_null(), "{report}");
    assert_eq!(lookup["found"], "none", "{report}");
    assert_eq!(lookup["looked_in"], serde_json::json!(["artifacts/model", cache]));
    let text = sandbox.focr(&[NO_SUCH_HEAD, &["doctor"]].concat());
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains(&format!("plan: none ({NO_SUCH_HEAD_MESSAGE})")), "{text}");
}

/// The automatic batch size is part of a plan: `doctor --batch-size auto`
/// says nothing of it for a refused request.
#[test]
fn a_refused_request_says_nothing_of_a_batch_size() {
    let sandbox = Sandbox::new();
    let model = model_folder(&sandbox);
    let base = ["--offline", "--model", model, "--batch-size", "auto"];
    let control = sandbox.focr(&[&base[..], &["doctor", "--json"]].concat());
    assert!(String::from_utf8_lossy(&control.stderr).contains("automatic size"));
    let refused = sandbox.focr(&[&base[..], NO_SUCH_HEAD, &["doctor", "--json"]].concat());
    let report = record(&refused);
    assert_eq!(report["plan"], Value::Null, "{report}");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(!stderr.contains("automatic size"), "{stderr}");

    // A model file supplies its profile after the initial request check.
    // Only then can the doctor refuse kv-layers on an FP32 cache.
    packed_fixture::fabricate_packed(&sandbox.path("work/model/exact.st"), "reference");
    let base = ["--offline", "--model-file", "model/exact.st", "--batch-size", "auto"];
    let control = sandbox.focr(&[&base[..], &["doctor", "--json"]].concat());
    assert!(record(&control)["plan"].is_object());
    assert!(String::from_utf8_lossy(&control.stderr).contains("automatic size"));
    let refused = sandbox.focr(&[&base[..], &["--tune", "kv-layers=0", "doctor", "--json"]].concat());
    let report = record(&refused);
    assert_eq!(report["plan"], Value::Null, "{report}");
    assert!(report["error"].as_str().unwrap().contains("kv-layers"));
    assert!(!String::from_utf8_lossy(&refused.stderr).contains("automatic size"));
}

/// A 4-bit overlay of the stand-in checkpoint that keeps layers 2 and 11 at
/// Q8 in its cache: `--tune kv-layers=1` conflicts with it once the overlay
/// is read.
fn w4_checkpoint(sandbox: &Sandbox) -> (&'static str, String) {
    let dir = sandbox.path("work/checkpoint");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    fs::write(dir.join("config.json"), include_str!("fixtures/model-config.json")).unwrap();
    packed_fixture::fabricate_tokenizer(&dir);
    let overlay = dir.join("mixed.safetensors");
    let data = [0u8; 64];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::I8, vec![64], &data).unwrap();
    let metadata = HashMap::from([
        ("format".to_owned(), "falcon-ocr-w4g32-asym-v2".to_owned()),
        ("kv_q8_layers".to_owned(), "2,11".to_owned()),
    ]);
    safetensors::serialize_to_file(vec![("layers.2.attention.wo.w8_codes", view)], Some(metadata), &overlay).unwrap();
    assert!(Path::new(&overlay).is_file());
    ("checkpoint", "checkpoint/mixed.safetensors".to_owned())
}

/// A request that is refused once the overlay is read is reported, not
/// failed, and a refusal known before it comes first: a missing draft head is
/// the reason there is no plan, and the overlay is not looked at.
#[test]
fn an_overlay_that_refuses_the_request_is_reported_and_the_earlier_refusal_wins() {
    let sandbox = Sandbox::new();
    let (model, overlay) = w4_checkpoint(&sandbox);
    let base = [
        "--offline",
        "--model",
        model,
        "--mode",
        "w4",
        "--w4-artifact",
        &overlay,
        "--tune",
        "kv-layers=1",
    ];
    let report = record(&sandbox.focr(&[&base[..], &["doctor", "--json", "--probe"]].concat()));
    assert_refused(&report, "kv-layers conflicts with the QAT overlay", "overlay conflict");
    // The files the request names stay in the report.
    assert!(report["files"]["overlay"]["present"].as_bool().unwrap(), "{report}");
    let report = record(&sandbox.focr(&[&base[..], NO_SUCH_HEAD, &["doctor", "--json", "--probe"]].concat()));
    assert_refused(&report, NO_SUCH_HEAD_MESSAGE, "missing head and overlay conflict");
    assert!(!report["error"].as_str().unwrap().contains("QAT overlay"), "{report}");
}
