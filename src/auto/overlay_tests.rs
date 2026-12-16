//! Tests of which requests read the folder's default overlay, and that
//! `doctor` lists it for those alone.
use super::*;
use weights::tests::{packed_fixture::fabricate_packed, write_checkpoint_stub};

/// The overlay file of `plan`'s checkpoint source, if it names one.
fn plan_overlay(request: &ModelRequest<'_>) -> Option<std::path::PathBuf> {
    match resolve_weights(request).unwrap().source {
        WeightsSource::Checkpoint { overlay, .. } => overlay,
        WeightsSource::Packed { .. } => None,
    }
}

/// A request reads the default overlay when it can use the file, and so
/// does the plan that resolves it; `doctor`'s inventory lists the file for
/// those requests alone, and a named overlay in its place.
#[test]
fn only_fast_mode_s_checkpoint_load_reads_the_default_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_checkpoint_stub(root);
    let default = root.join(DEFAULT_OVERLAY);
    std::fs::write(&default, b"stub").unwrap();
    let named = root.join("named.safetensors");
    std::fs::write(&named, b"stub").unwrap();
    let packed = root.join("packed.safetensors");
    fabricate_packed(&packed, "w8-body-kv-q8");
    let base = ModelRequest {
        model_dir: root,
        allow_research: true,
        ..ModelRequest::default()
    };
    let cases = [
        (
            "fast mode",
            ModelRequest {
                mode: Some(Mode::Fast),
                ..base.clone()
            },
            true,
        ),
        (
            "near-exact",
            ModelRequest {
                mode: Some(Mode::NearExact),
                ..base.clone()
            },
            false,
        ),
        ("default mode", base.clone(), false),
        (
            "exact",
            ModelRequest {
                mode: Some(Mode::Exact),
                ..base.clone()
            },
            false,
        ),
        (
            "8-bit profile",
            ModelRequest {
                profile: Some(Profile::W8_BODY_KV_Q8),
                ..base.clone()
            },
            false,
        ),
        (
            "16-bit profile",
            ModelRequest {
                profile: Some(Profile::W16_BODY_KV_Q16),
                ..base.clone()
            },
            false,
        ),
        (
            "reference profile",
            ModelRequest {
                profile: Some(Profile::REFERENCE),
                ..base.clone()
            },
            false,
        ),
        (
            "model file",
            ModelRequest {
                model_file: Some(&packed),
                ..base.clone()
            },
            false,
        ),
    ];
    for (name, request, reads) in cases {
        assert_eq!(reads_default_overlay(&request), reads, "{name}");
        assert_eq!(plan_overlay(&request) == Some(default.clone()), reads, "{name}");
        if request.model_file.is_none() {
            let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
            assert!(report.plan.is_some(), "{name}");
            assert_eq!(report.files.overlay.is_some(), reads, "{name}");
            assert_eq!(report.to_string().contains("file: overlay"), reads, "{name}");
        }
    }
    // A named overlay is the one used and listed, whatever else is there.
    let request = ModelRequest {
        mode: Some(Mode::Fast),
        w8_artifact: Some(&named),
        ..base.clone()
    };
    assert!(!reads_default_overlay(&request));
    assert_eq!(plan_overlay(&request), Some(named.clone()));
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert_eq!(report.files.overlay.map(|file| file.path), Some(named));
}
