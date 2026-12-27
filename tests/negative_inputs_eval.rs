//! What `focr eval` refuses before it loads a model, and the research
//! profile it plans: a model file's KV cache, an 8-bit profile's overlay and
//! the product weight flags. No test loads weights.
use std::fs;

#[path = "support/cli_run.rs"]
mod cli_run;
use cli_run::{cli, failure};

#[test]
fn eval_profile_picks_the_kv_cache_of_a_model_file() {
    let temporary = tempfile::tempdir().unwrap();
    // A kernel-ready file header (the doctor reads no tensor).
    let file = temporary.path().join("fast.safetensors");
    let data = [0_u8; 4];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &data).unwrap();
    let metadata = std::collections::HashMap::from([
        ("format".to_owned(), falcon_ocr::model::PACKED_FORMAT.to_owned()),
        ("profile".to_owned(), "w8-body-kv-q8".to_owned()),
        (
            "config".to_owned(),
            include_str!("fixtures/model-config.json").to_owned(),
        ),
    ]);
    safetensors::serialize_to_file(vec![("t", view)], Some(metadata), &file).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(temporary.path().join(name), b"{}").unwrap();
    }
    let doctor = |profile: &str| -> serde_json::Value {
        let output = cli(None, None, Some("-1"))
            .args(["eval", "--model"])
            .arg(temporary.path())
            .arg("--model-file")
            .arg(&file)
            .args(["--profile", profile, "doctor", "--json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    };
    // The file's weights with the profile's cache, or a refusal.
    let report = doctor("w8-body-kv-q16");
    assert_eq!(report["plan"]["profile"], "w8-body-kv-q16");
    assert_eq!(report["plan"]["kv_cache"], "q16");
    let report = doctor("w16-body-kv-q8");
    assert!(report["plan"].is_null());
    let error = report["error"].as_str().unwrap();
    assert!(error.contains("w8-body-kv-q8 weights"), "{error}");
    let report = doctor("w8-body-kv-q8r");
    assert_eq!(report["plan"]["profile"], "w8-body-kv-q8r");
    assert_eq!(report["plan"]["kv_cache"], "q8r");
    let report = doctor("w16-body-kv-q8r");
    assert!(report["plan"].is_null());
    let error = report["error"].as_str().unwrap();
    assert!(error.contains("w8-body-kv-q8 weights"), "{error}");
    // The checkpoint loader's options are refused, not silently ignored,
    // by the doctor as by the commands that run.
    for flag in [
        &["--w8-artifact", "overlay.safetensors"][..],
        &["--keep-fp32", "layers.3.*"],
        &["--weights-bf16"],
    ] {
        let eval = |command: &[&str]| {
            cli(None, None, Some("-1"))
                .args(["eval", "--model"])
                .arg(temporary.path())
                .arg("--model-file")
                .arg(&file)
                .args(flag)
                .args(command)
                .output()
                .unwrap()
        };
        let message = "apply to the checkpoint loader, not to --model-file";
        failure(
            &eval(&["bench", "page.png", "--report", "report.json"]),
            1,
            Some(message),
        );
        // `doctor` ends only for a usage error: this is the reason there is no plan.
        let output = eval(&["doctor"]);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(report["plan"].is_null(), "{report}");
        assert!(report["error"].as_str().unwrap().contains(message), "{report}");
    }
    // A packed W4 file succeeds in `focr eval doctor`, while a 4-bit
    // profile without `--model-file` is rejected by both `bench` and `doctor`.
    let w4_file = temporary.path().join("w4.safetensors");
    let w4_view = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![384], &[0; 384]).unwrap();
    let w4_meta = std::collections::HashMap::from([
        ("format".to_owned(), falcon_ocr::model::PACKED_FORMAT_W4.to_owned()),
        ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
        ("weight_bits".to_owned(), "4".to_owned()),
        ("group_size".to_owned(), "32".to_owned()),
        ("kv_q8_layers".to_owned(), "13,14,16".to_owned()),
        (
            "config".to_owned(),
            include_str!("fixtures/model-config.json").to_owned(),
        ),
    ]);
    safetensors::serialize_to_file(
        vec![("layers.0.attention.wo.__qweight", w4_view)],
        Some(w4_meta),
        &w4_file,
    )
    .unwrap();
    let w4_doc_out = cli(None, None, Some("-1"))
        .args(["eval", "--model"])
        .arg(temporary.path())
        .arg("--model-file")
        .arg(&w4_file)
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert!(
        w4_doc_out.status.success(),
        "{}",
        String::from_utf8_lossy(&w4_doc_out.stderr)
    );
    let w4_doc: serde_json::Value = serde_json::from_slice(&w4_doc_out.stdout).unwrap();
    assert!(w4_doc["error"].is_null(), "{w4_doc}");
    assert_eq!(w4_doc["plan"]["profile"], "w4-body-kv-q4r");
    assert_eq!(w4_doc["plan"]["mode"], "w4");
    assert_eq!(w4_doc["plan"]["experimental"], true);

    let w4_bench_err = cli(None, None, Some("-1"))
        .args(["eval", "--model"])
        .arg(temporary.path())
        .args(["--profile", "w4-body-kv-q4r", "bench", "page.png", "--report", "r.json"])
        .output()
        .unwrap();
    failure(
        &w4_bench_err,
        1,
        Some("4-bit profile w4-body-kv-q4r requires QAT weights"),
    );

    let w4_rtn_doc_out = cli(None, None, Some("-1"))
        .args(["eval", "--model"])
        .arg(temporary.path())
        .args(["--profile", "w4-body-kv-q4r", "doctor", "--json"])
        .output()
        .unwrap();
    assert!(w4_rtn_doc_out.status.success());
    let w4_rtn_doc: serde_json::Value = serde_json::from_slice(&w4_rtn_doc_out.stdout).unwrap();
    assert!(w4_rtn_doc["plan"].is_null());
    assert!(
        w4_rtn_doc["error"]
            .as_str()
            .unwrap()
            .contains("4-bit profile w4-body-kv-q4r requires QAT weights")
    );
}

/// `eval doctor` reports the weights the runs load: an 8-bit profile takes
/// only the overlay --w8-artifact names, and without one quantizes
/// round-to-nearest even beside the folder's default overlay, which is
/// fast mode's.
#[test]
fn eval_doctor_reports_an_8_bit_profile_s_overlay_as_the_runs_load_it() {
    let temporary = tempfile::tempdir().unwrap();
    let model = temporary.path();
    fs::write(model.join("model.safetensors"), b"stub").unwrap();
    fs::write(model.join("config.json"), include_str!("fixtures/model-config.json")).unwrap();
    fs::write(model.join("w8-gptq.safetensors"), b"stub").unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(model.join(name), b"{}").unwrap();
    }
    let doctor = |flags: &[&str], format: &str| -> String {
        let output = cli(None, None, Some("-1"))
            .args(["eval", "--model"])
            .arg(model)
            .args(["--profile", "w8-body-kv-q8"])
            .args(flags)
            .args(["doctor", format])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    };
    let report: serde_json::Value = serde_json::from_str(&doctor(&[], "--json")).unwrap();
    let weights = &report["plan"]["weights"];
    assert_eq!(weights["source"], "checkpoint", "{report}");
    assert!(weights["overlay"].is_null(), "{report}");
    assert_eq!(weights["rtn"], true, "{report}");
    let text = doctor(&[], "--text");
    assert!(
        text.contains(" (round-to-nearest)") && !text.contains("+ overlay"),
        "{text}"
    );
    // A named overlay is the one used (this stub's header does not read,
    // which the report adds as a warning).
    let overlay = model.join("w8-named.safetensors");
    fs::write(&overlay, b"stub").unwrap();
    let named = ["--w8-artifact", overlay.to_str().unwrap()];
    let report: serde_json::Value = serde_json::from_str(&doctor(&named, "--json")).unwrap();
    let weights = &report["plan"]["weights"];
    assert_eq!(weights["overlay"], overlay.to_str().unwrap(), "{report}");
    assert_eq!(weights["rtn"], false, "{report}");
    let text = doctor(&named, "--text");
    assert!(
        text.contains(&format!("+ overlay {}", overlay.display())) && !text.contains("round-to-nearest"),
        "{text}"
    );
}

#[test]
fn eval_refuses_the_product_weight_flags() {
    let temporary = tempfile::tempdir().unwrap();
    // `eval` chooses weights with --profile: the product commands' flags
    // are usage errors, before or after `eval`, naming the flag.
    for (flags, flag) in [
        (&["eval", "--mode", "fast", "doctor"][..], "--mode"),
        (&["--mode", "fast", "eval", "doctor"], "--mode"),
        (&["eval", "--kv-cache", "q16", "doctor"], "--kv-cache"),
        (&["eval", "doctor", "--kv-cache", "q8r"], "--kv-cache"),
    ] {
        let output = cli(None, None, Some("-1"))
            .arg("--model")
            .arg(temporary.path())
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{flags:?}");
        failure(&output, 2, Some(&format!("{flag} applies to the product commands")));
    }
}
