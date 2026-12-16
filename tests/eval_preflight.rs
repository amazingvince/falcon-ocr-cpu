//! `focr eval agree` and `eval capture-gram` refuse a bad request before
//! the model is looked for, and before any page runs, as `eval bench` does.
//! Each run is in the sandbox of `tests/model_lookup.rs`, whose working
//! directory has no `./artifacts/model`, so a request that is not refused
//! first fails with the missing-model error.
use std::{fs, process::Output};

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

/// What the missing model of `eval` says, which a refusal comes before.
const NO_MODEL: &str = "artifacts/model";

/// `output` is a failure (exit 1) with `message` on stderr, and not the
/// missing model.
fn failure(output: &Output, message: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{message}: {stderr}");
    assert!(stderr.contains(message), "{message}: {stderr}");
    assert!(!stderr.contains(NO_MODEL), "{message}: {stderr}");
}

/// A reference report without a page, a `--reference-topk` file that is not
/// there, two pages with one ID and options no page can run with are
/// refused by `agree` before anything loads, and the options by
/// `capture-gram`.
#[test]
fn eval_agree_and_capture_gram_refuse_bad_requests_before_the_load() {
    let sandbox = Sandbox::new();
    for folder in ["d1", "d2", "d3", "other/d1"] {
        fs::create_dir_all(sandbox.path(&format!("work/{folder}"))).unwrap();
        fs::copy(
            sandbox.path("work/page.png"),
            sandbox.path(&format!("work/{folder}/p.png")),
        )
        .unwrap();
    }
    let report = serde_json::json!({
        "inputs": [{"path": "d1/p.png"}, {"path": "d2/p.png"}],
        "samples": [{"outputs": [{"token_ids": [1, 2, 3]}, {"token_ids": [1, 2, 3]}]}],
    });
    fs::write(sandbox.path("work/reference.json"), report.to_string()).unwrap();
    let agree = |flags: &[&str], pages: &[&str]| {
        sandbox.focr(
            &[
                &["eval", "agree", "--reference", "reference.json", "--report", "r.json"],
                flags,
                pages,
            ]
            .concat(),
        )
    };
    failure(&agree(&[], &["d1/p.png", "d2/p.png", "d3/p.png"]), "page d3");
    failure(
        &agree(&["--reference-topk", "absent-topk.json"], &["d1/p.png"]),
        "absent-topk.json",
    );
    failure(&agree(&[], &["d1/p.png", "other/d1/p.png"]), "are both page \"d1\"");
    failure(
        &agree(&["--max-dimension", "1000"], &["d1/p.png"]),
        "max_dimension must be a multiple of 16",
    );
    failure(
        &agree(&["--max-steps", "0"], &["d1/p.png"]),
        "page d1 has no reference tokens to force",
    );
    // The options of capture-gram.
    for (flags, message) in [
        (
            &["--max-dimension", "1000"][..],
            "max_dimension must be a multiple of 16",
        ),
        (&["--max-new-tokens", "0"], "max_new_tokens must be in 1..=16383"),
        (&["--max-new-tokens", "20000"], "max_new_tokens must be in 1..=16383"),
    ] {
        let output = sandbox.focr(&[&["eval", "capture-gram", "--output", "grams"], flags, &["d1/p.png"]].concat());
        failure(&output, message);
    }
    // Nothing was created by the refused runs.
    assert!(!sandbox.path("work/r.json").exists());
    assert!(!sandbox.path("work/grams").exists());
}
