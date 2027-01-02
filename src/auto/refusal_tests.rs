//! Tests of `doctor` for a request that is refused or whose overlay is not
//! a file or cannot be read: the refusal is the whole report, and a plan that
//! reads an overlay says what it could not read beside it.
use super::*;
use weights::tests::write_checkpoint_stub;

/// A refusal known before the weights are read is the whole report: no
/// plan, nothing planned from the overlay and no decode floor, though the
/// request resolves.
#[test]
fn doctor_refused_reports_the_refusal_without_planning() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_checkpoint_stub(dir);
    let request = ModelRequest {
        model_dir: dir,
        mode: Some(Mode::NearExact),
        ..Default::default()
    };
    let config = RunnerConfig::default();
    let planned = doctor(&request, &config, false, true).unwrap();
    assert!(planned.plan.is_some() && planned.probe.unwrap().decode_floor_ms.is_some());
    let refusal = anyhow::anyhow!("no such head");
    let refused = doctor_refused(&request, &config, &refusal, true).unwrap();
    assert!(refused.plan.is_none() && refused.load.is_none(), "{refused:?}");
    assert_eq!(refused.error.as_deref(), Some("no such head"));
    let probe = refused.probe.unwrap();
    assert!(
        probe.median_gb_per_s > 0.0 && probe.decode_floor_ms.is_none(),
        "{probe:?}"
    );
    assert!(refused.files.checkpoint.present, "{:?}", refused.files);
    assert!(refused.host.logical_cpus > 0);
}

/// A `--w8-artifact` that is not a file is the reason there is no plan; one
/// that cannot be read still gets a plan (counting no exception columns),
/// and the report says why instead of failing.
#[test]
fn doctor_reports_an_unreadable_overlay_and_still_plans() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("model.safetensors"), b"stub").unwrap();
    std::fs::write(
        root.join("config.json"),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    let stub = root.join("stub.safetensors");
    std::fs::write(&stub, b"not safetensors").unwrap();
    let missing = root.join("missing.safetensors");
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::Fast),
        w8_artifact: Some(&missing),
        ..ModelRequest::default()
    };
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.plan.is_none());
    assert_eq!(
        report.error.as_deref(),
        Some(format!("W8 overlay missing: {}", missing.display()).as_str())
    );
    assert_eq!(report.files.overlay.as_ref().map(|file| file.present), Some(false));
    let request = ModelRequest {
        w8_artifact: Some(&stub),
        ..request
    };
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert_eq!(report.plan.as_ref().unwrap().bytes.weights_per_token, 179_232_768);
    assert_eq!(report.files.overlay.as_ref().map(|file| file.present), Some(true));
    let error = report.error.as_deref().unwrap();
    assert!(error.contains(&stub.display().to_string()), "{error}");
    assert!(report.to_string().contains("warning: W8 overlay header"));
}
