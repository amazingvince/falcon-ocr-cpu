//! Tests of which requests read the folder's default overlay, and that
//! `doctor` lists it for those alone; and of `doctor`'s rows for the sets of
//! files a loader reads together.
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
    // Beside the published fast file, fast mode reads that file and no
    // overlay; `pack`, which reads the checkpoint, still reads it.
    fabricate_packed(&root.join(Mode::Fast.packed_file_name().unwrap()), "w8-body-kv-q8");
    let fast = ModelRequest {
        mode: Some(Mode::Fast),
        ..base.clone()
    };
    assert!(!reads_default_overlay(&fast));
    assert_eq!(plan_overlay(&fast), None);
    let report = doctor(&fast, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.plan.is_some());
    assert_eq!(report.files.overlay, None);
    assert!(!report.to_string().contains("file: overlay"));
    let pack = ModelRequest {
        from_checkpoint: true,
        ..fast
    };
    assert!(reads_default_overlay(&pack));
    assert_eq!(plan_overlay(&pack), Some(default.clone()));
}

/// `doctor`'s draft head row is the file the plan drafts from: the one
/// `--draft-head` names, whatever lies beside the model; with an n-gram
/// drafter the plan uses no head, and the row stays the default one.
#[test]
fn doctor_lists_the_draft_head_the_plan_uses() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_checkpoint_stub(root);
    let named = root.join("named-head.safetensors");
    std::fs::write(&named, b"stub").unwrap();
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::NearExact),
        ..ModelRequest::default()
    };
    let default = root.join(DRAFT_HEAD_FILE);
    let head_row = |drafter, draft_head: Option<&std::path::Path>| {
        let config = RunnerConfig {
            drafter,
            draft_head: draft_head.map(std::path::Path::to_path_buf),
            ..RunnerConfig::default()
        };
        let report = doctor(&request, &config, false, false).unwrap();
        assert_eq!(report.error, None);
        let row = report.files.draft_head.clone();
        assert_eq!(
            report.plan.unwrap().draft_head.is_some(),
            drafter != Drafter::Ngram && draft_head.is_some()
        );
        row
    };
    let named_row = head_row(Drafter::Head, Some(&named));
    assert_eq!((named_row.path.as_path(), named_row.present), (named.as_path(), true));
    let both = head_row(Drafter::Both, Some(&named));
    assert_eq!(both.path, named);
    let ngram = head_row(Drafter::Ngram, Some(&named));
    assert_eq!((ngram.path.as_path(), ngram.present), (default.as_path(), false));
    let none = head_row(Drafter::Ngram, None);
    assert_eq!(none.path, default);

    let conflicting = ModelRequest {
        mode: Some(Mode::Fast),
        w4_artifact: Some(&named),
        ..request
    };
    assert!(!w4_requested_by_flags(&conflicting));
    let report = doctor(&conflicting, &RunnerConfig::default(), false, false).unwrap();
    assert_eq!(report.files.draft_head.path, default);
    assert_eq!(report.error.as_deref(), Some("--w4-artifact applies to --mode w4"));
}

/// `doctor` reports the tokenizer, and the checkpoint, present only when
/// every file its loader reads is there, and names the ones that are not.
#[test]
fn doctor_reports_a_file_set_present_only_when_whole() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_checkpoint_stub(root);
    std::fs::write(root.join("tokenizer.json"), b"{}").unwrap();
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::NearExact),
        ..ModelRequest::default()
    };
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    let tokenizer = &report.files.tokenizer;
    assert_eq!(tokenizer.path, root.join("tokenizer.json"));
    assert!(!tokenizer.present && tokenizer.bytes.is_none());
    assert_eq!(tokenizer.lacks, ["tokenizer_config.json"]);
    assert!(report.to_string().contains("(missing tokenizer_config.json)"));
    assert!(report.files.checkpoint.present && report.files.checkpoint.lacks.is_empty());
    std::fs::write(root.join("tokenizer_config.json"), b"{}").unwrap();
    std::fs::remove_file(root.join("config.json")).unwrap();
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.files.tokenizer.present && report.files.tokenizer.bytes == Some(4));
    assert_eq!(report.files.checkpoint.lacks, ["config.json"]);
    assert!(!report.files.checkpoint.present);

    let empty = root.join("empty");
    std::fs::create_dir(&empty).unwrap();
    let fast = ModelRequest {
        model_dir: &empty,
        mode: Some(Mode::Fast),
        ..request
    };
    let report = doctor(&fast, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.plan.is_none());
    assert_eq!(report.files.overlay, None);
    assert_eq!(
        report.files.packed_fast.path,
        empty.join(Mode::Fast.packed_file_name().unwrap())
    );
}
