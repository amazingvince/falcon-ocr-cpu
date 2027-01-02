//! Tests of what a folder must hold for a request: the checks that come
//! before the folder, the FP32 checkpoint's two files, the tokenizer files a
//! run reads, and the missing-model message of each mode; and of which of the
//! folder's files a request reads: packed files, the checkpoint, an overlay,
//! a draft head.
use std::path::{Path, PathBuf};

use super::{
    DEFAULT_OVERLAY, DRAFT_HEAD_FILE, DRAFT_HEAD_W4_FILE, MissingModel, MissingTokenizer, Mode, ModelRequest,
    WeightsSource, check_tokenizer, request_mode, resolve_weights, with_default_draft_head,
};
use crate::{
    auto::doctor,
    config::{Drafter, RunnerConfig},
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    published::quoted,
    quant::Profile,
};

/// Kernel-ready headers for tests that load no tensors, which `auto`'s tests
/// share.
#[path = "../../../tests/support/packed_fixture.rs"]
pub(in crate::auto) mod packed_fixture;
use packed_fixture::fabricate_packed;

/// A stand-in FP32 checkpoint in `dir`: a stub `model.safetensors` beside
/// the real `config.json`.
pub(in crate::auto) fn write_checkpoint_stub(dir: &Path) {
    std::fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    std::fs::write(
        dir.join("config.json"),
        include_str!("../../../tests/fixtures/model-config.json"),
    )
    .unwrap();
}

/// The checkpoint is `model.safetensors` with its `config.json`: one
/// without the other is named, not left for the loader to fail on, and
/// `doctor` reports it, or a `config.json` that does not parse, instead of
/// failing.
#[test]
fn a_checkpoint_without_its_config_is_named_before_the_load() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("model.safetensors"), b"stub").unwrap();
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::NearExact),
        ..ModelRequest::default()
    };
    let error = resolve_weights(&request).unwrap_err();
    assert!(error.downcast_ref::<MissingModel>().is_none());
    assert_eq!(
        error.to_string(),
        format!(
            "{} holds model.safetensors but not its config.json; to fetch both checkpoint files: python \
             scripts/fetch_reference.py --output {}",
            root.display(),
            quoted(root)
        )
    );
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.plan.is_none());
    assert!(report.error.unwrap().contains("but not its config.json"));
    std::fs::write(root.join("config.json"), b"{}").unwrap();
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert!(report.plan.is_none());
    let error = report.error.unwrap();
    assert!(
        error.contains(&root.join("config.json").display().to_string()),
        "{error}"
    );
}

/// `pack` reads the checkpoint even beside the packed files, and without
/// it says so, not that a packed file would do.
#[test]
fn pack_without_a_checkpoint_asks_for_the_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join(Mode::NearExact.packed_file_name().unwrap()), b"x").unwrap();
    let pack = ModelRequest {
        model_dir: root,
        mode: Some(Mode::NearExact),
        from_checkpoint: true,
        ..ModelRequest::default()
    };
    let error = resolve_weights(&pack).unwrap_err();
    assert_eq!(
        error.downcast_ref::<MissingModel>(),
        Some(&MissingModel {
            mode: None,
            dir: root.to_path_buf()
        })
    );
    assert_eq!(
        error.to_string(),
        format!(
            "no FP32 checkpoint (model.safetensors and config.json) in {}: download it with python \
             scripts/fetch_reference.py --output {}",
            root.display(),
            quoted(root)
        )
    );
    write_checkpoint_stub(root);
    assert_eq!(resolve_weights(&pack).unwrap().profile, Profile::W16_BODY_KV_Q16);
}

/// w4 reads its QAT weights: a missing w4 model is not pointed at the FP32
/// checkpoint, which it cannot use alone.
#[test]
fn a_missing_w4_model_names_only_its_packed_file() {
    let message = MissingModel {
        mode: Some(Mode::W4),
        dir: PathBuf::from("models"),
    }
    .to_string();
    assert_eq!(
        message,
        "no w4 model in models: pass --model-file, or download the packed files: hf download \
         BEE-spoke-data/falcon-ocr-v1.5-cpu falcon-ocr-v1.5-int4-qat-g32.safetensors \
         falcon-ocr-v1.5-draft-head-w4.safetensors tokenizer.json tokenizer_config.json --revision \
         ac2a99c688596ce9193a8a6bf8eb99789ac37e5e --local-dir models"
    );
}

/// The checks of a request that hold in every folder come before the
/// folder is looked in.
#[test]
fn a_request_s_own_checks_come_before_its_folder() {
    let request = |mode, allow_rtn, w8_artifact| ModelRequest {
        model_dir: Path::new("/nonexistent"),
        mode,
        allow_rtn,
        w8_artifact,
        ..ModelRequest::default()
    };
    assert_eq!(request_mode(&request(None, false, None)).unwrap(), Mode::Unified);
    assert_eq!(
        request_mode(&request(Some(Mode::Fast), true, None)).unwrap(),
        Mode::Fast
    );
    for bad in [
        request(Some(Mode::Unified), true, None),
        request(Some(Mode::W4), true, None),
        request(Some(Mode::NearExact), false, Some(Path::new("w8.safetensors"))),
    ] {
        let error = request_mode(&bad).unwrap_err().to_string();
        assert_eq!(resolve_weights(&bad).unwrap_err().to_string(), error);
    }
    let fine = request(Some(Mode::Fast), false, None);
    assert!(resolve_weights(&fine).unwrap_err().is::<MissingModel>());
}

/// A run reads both tokenizer files from the folder `tokenizer_dir` names:
/// a packed file's own folder only when it holds both.
#[test]
fn the_tokenizer_check_names_the_files_the_runner_would_miss() {
    let dir = tempfile::tempdir().unwrap();
    let (beside, model) = (dir.path().join("beside"), dir.path().join("model"));
    std::fs::create_dir_all(&beside).unwrap();
    std::fs::create_dir_all(&model).unwrap();
    let source = WeightsSource::Packed {
        path: beside.join("near.safetensors"),
    };
    assert_eq!(
        check_tokenizer(&source, &model).unwrap_err(),
        MissingTokenizer {
            dir: model.clone(),
            files: vec!["tokenizer.json", "tokenizer_config.json"],
        }
    );
    std::fs::write(beside.join("tokenizer.json"), b"{}").unwrap();
    std::fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let error = check_tokenizer(&source, &model).unwrap_err();
    assert_eq!((&error.dir, &error.files[..]), (&model, &["tokenizer_config.json"][..]));
    assert_eq!(
        error.to_string(),
        format!(
            "{} lacks tokenizer_config.json, which recognition reads",
            model.display()
        )
    );
    std::fs::write(beside.join("tokenizer_config.json"), b"{}").unwrap();
    assert_eq!(check_tokenizer(&source, &model).unwrap(), beside);
}

/// Every error of a checkpoint load names the file it is about.
#[test]
fn a_checkpoint_load_names_the_file_it_could_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let error = format!("{:#}", crate::Model::load(root).err().unwrap());
    assert!(
        error.starts_with(&format!("reading {}: ", root.join("config.json").display())),
        "{error}"
    );
    std::fs::write(root.join("config.json"), b"{}").unwrap();
    let error = format!("{:#}", crate::Model::load(root).err().unwrap());
    assert!(
        error.starts_with(&format!("{} SHA-256 mismatch", root.join("config.json").display())),
        "{error}"
    );
    write_checkpoint_stub(root);
    std::fs::remove_file(root.join("model.safetensors")).unwrap();
    let error = format!("{:#}", crate::Model::load(root).err().unwrap());
    assert!(
        error.starts_with(&format!("opening {}", root.join("model.safetensors").display())),
        "{error}"
    );
}

#[test]
fn lookup_prefers_packed_files_then_the_checkpoint_and_names_remedies() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // Nothing there: every mode fails with a remedy.
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::NearExact),
        ..ModelRequest::default()
    };
    let error = resolve_weights(&request).unwrap_err().to_string();
    assert!(error.contains("no near-exact model"), "{error}");
    assert!(
        error.contains("hf download BEE-spoke-data/falcon-ocr-v1.5-cpu") && error.contains("fetch_reference"),
        "{error}"
    );
    // A checkpoint alone: near-exact quantizes at load, fast needs the overlay.
    write_checkpoint_stub(root);
    let plan = resolve_weights(&request).unwrap();
    assert_eq!(
        (plan.mode, plan.profile),
        (Some(Mode::NearExact), Profile::W16_BODY_KV_Q16)
    );
    assert!(matches!(
        plan.source,
        WeightsSource::Checkpoint {
            overlay: None,
            rtn: false,
            ..
        }
    ));
    let fast = ModelRequest {
        model_dir: root,
        mode: Some(Mode::Fast),
        ..ModelRequest::default()
    };
    let error = resolve_weights(&fast).unwrap_err().to_string();
    assert!(
        error.contains("--allow-rtn") && error.contains("make_gptq_overlay"),
        "{error}"
    );
    let rtn = ModelRequest {
        allow_rtn: true,
        ..fast.clone()
    };
    assert!(matches!(
        resolve_weights(&rtn).unwrap().source,
        WeightsSource::Checkpoint {
            rtn: true,
            overlay: None,
            ..
        }
    ));
    std::fs::write(root.join(DEFAULT_OVERLAY), b"stub").unwrap();
    assert!(matches!(
        resolve_weights(&fast).unwrap().source,
        WeightsSource::Checkpoint {
            rtn: false,
            overlay: Some(_),
            ..
        }
    ));
    assert!(
        resolve_weights(&ModelRequest {
            w8_artifact: Some(Path::new("x")),
            ..request.clone()
        })
        .is_err()
    );
    // Exact: the split cache when the request asks for it, the reference
    // cache otherwise.
    let exact = ModelRequest {
        model_dir: root,
        mode: Some(Mode::Exact),
        split_exact: true,
        ..ModelRequest::default()
    };
    assert_eq!(resolve_weights(&exact).unwrap().profile, Profile::SPLIT_F32);
    let exact = ModelRequest {
        split_exact: false,
        ..exact
    };
    assert_eq!(resolve_weights(&exact).unwrap().profile, Profile::REFERENCE);
    // A packed file next to the checkpoint wins for its mode, unless the
    // caller wants the checkpoint (pack).
    let packed = root.join(Mode::NearExact.packed_file_name().unwrap());
    fabricate_packed(&packed, "w16-body-kv-q16");
    let plan = resolve_weights(&request).unwrap();
    assert_eq!(plan.source, WeightsSource::Packed { path: packed.clone() });
    assert_eq!(
        (plan.mode, plan.profile),
        (Some(Mode::NearExact), Profile::W16_BODY_KV_Q16)
    );
    assert!(matches!(
        resolve_weights(&ModelRequest {
            from_checkpoint: true,
            ..request.clone()
        })
        .unwrap()
        .source,
        WeightsSource::Checkpoint { .. }
    ));
    // A mislabelled packed file is refused.
    fabricate_packed(&packed, "w8-body-kv-q8");
    let error = resolve_weights(&request).unwrap_err().to_string();
    assert!(error.contains("not a near-exact"), "{error}");
    // An explicit file decides the mode; a disagreeing --mode is an error.
    let file = root.join("custom.safetensors");
    fabricate_packed(&file, "w8-body-kv-q8");
    let explicit = ModelRequest {
        model_dir: root,
        model_file: Some(&file),
        ..ModelRequest::default()
    };
    let plan = resolve_weights(&explicit).unwrap();
    assert_eq!(plan.mode, Some(Mode::Fast));
    let conflict = ModelRequest {
        mode: Some(Mode::NearExact),
        ..explicit.clone()
    };
    let error = resolve_weights(&conflict).unwrap_err().to_string();
    assert!(error.contains("--mode near-exact"), "{error}");
    fabricate_packed(&file, "w8-body");
    let error = resolve_weights(&explicit).unwrap_err().to_string();
    assert!(error.contains("research profile"), "{error}");
    let research = resolve_weights(&ModelRequest {
        allow_research: true,
        ..explicit.clone()
    })
    .unwrap();
    assert_eq!((research.mode, research.profile), (None, Profile::W8_BODY));
    // A named research profile reads the checkpoint (8-bit: the overlay
    // named, or RTN even beside the folder's default overlay).
    let named = ModelRequest {
        model_dir: root,
        profile: Some(Profile::KV_Q8),
        ..ModelRequest::default()
    };
    let named_plan = resolve_weights(&named).unwrap();
    assert_eq!((named_plan.mode, named_plan.profile), (None, Profile::KV_Q8));
    assert!(matches!(
        named_plan.source,
        WeightsSource::Checkpoint {
            rtn: false,
            overlay: None,
            ..
        }
    ));
    let named = ModelRequest {
        profile: Some(Profile::W8_BODY_KV_Q8),
        ..named
    };
    assert!(root.join(DEFAULT_OVERLAY).is_file());
    let named_plan = resolve_weights(&named).unwrap();
    assert_eq!(named_plan.mode, Some(Mode::Fast));
    assert!(matches!(
        named_plan.source,
        WeightsSource::Checkpoint {
            rtn: true,
            overlay: None,
            ..
        }
    ));
    let overlay = root.join("w8-other.safetensors");
    std::fs::write(&overlay, b"stub").unwrap();
    let named_plan = resolve_weights(&ModelRequest {
        w8_artifact: Some(&overlay),
        ..named.clone()
    })
    .unwrap();
    assert_eq!(
        named_plan.source,
        WeightsSource::Checkpoint {
            dir: root.to_path_buf(),
            overlay: Some(overlay.clone()),
            rtn: false
        }
    );
    assert!(
        resolve_weights(&ModelRequest {
            mode: Some(Mode::Exact),
            ..named
        })
        .is_err()
    );
    // The tokenizer comes from the file's folder only when it holds both
    // tokenizer files.
    assert_eq!(
        plan.source.tokenizer_dir(Path::new("elsewhere")),
        PathBuf::from("elsewhere")
    );
    std::fs::write(root.join("tokenizer.json"), b"{}").unwrap();
    assert_eq!(
        plan.source.tokenizer_dir(Path::new("elsewhere")),
        PathBuf::from("elsewhere")
    );
    std::fs::write(root.join("tokenizer_config.json"), b"{}").unwrap();
    assert_eq!(plan.source.tokenizer_dir(Path::new("elsewhere")), root.to_path_buf());
}

/// `--w8-artifact` is used even when a packed fast file, which would
/// otherwise win, sits in the model directory.
#[test]
fn an_explicit_overlay_reads_the_checkpoint_over_a_packed_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fabricate_packed(&root.join(Mode::Fast.packed_file_name().unwrap()), "w8-body-kv-q8");
    let fast = ModelRequest {
        model_dir: root,
        mode: Some(Mode::Fast),
        ..ModelRequest::default()
    };
    assert!(matches!(
        resolve_weights(&fast).unwrap().source,
        WeightsSource::Packed { .. }
    ));
    let overlay = root.join("w8-gptq-other.safetensors");
    let with_overlay = ModelRequest {
        w8_artifact: Some(&overlay),
        ..fast
    };
    // A named overlay that is not a file is refused first, whatever the
    // folder holds.
    let error = resolve_weights(&with_overlay).unwrap_err().to_string();
    assert_eq!(error, format!("W8 overlay missing: {}", overlay.display()));
    std::fs::write(&overlay, b"stub").unwrap();
    // Without a checkpoint the overlay has nothing to apply to.
    let error = resolve_weights(&with_overlay).unwrap_err().to_string();
    assert!(
        error.contains("applies to the FP32 checkpoint") && error.contains("drop --w8-artifact"),
        "{error}"
    );
    write_checkpoint_stub(root);
    let plan = resolve_weights(&with_overlay).unwrap();
    assert_eq!(
        plan.source,
        WeightsSource::Checkpoint {
            dir: root.to_path_buf(),
            overlay: Some(overlay.clone()),
            rtn: false
        }
    );
    assert_eq!((plan.mode, plan.profile), (Some(Mode::Fast), Profile::W8_BODY_KV_Q8));
}

/// A head drafter without a head file takes the mode's published head,
/// with speculation off and a drafter chosen too, without falling back
/// across modes; a named head stays.
#[test]
fn a_head_drafter_takes_the_mode_s_published_head() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let (stock, w4) = (root.join(DRAFT_HEAD_FILE), root.join(DRAFT_HEAD_W4_FILE));
    for drafter in [Drafter::Head, Drafter::Both] {
        let config = RunnerConfig {
            drafter,
            speculation: None,
            ..RunnerConfig::default()
        };
        let head = |mode| with_default_draft_head(config.clone(), root, mode, true).draft_head;
        assert_eq!(head(None), None);
        std::fs::write(&w4, b"w4").unwrap();
        assert_eq!((head(None), head(Some(Mode::W4))), (None, Some(w4.clone())));
        std::fs::write(&stock, b"stock").unwrap();
        for mode in [None, Some(Mode::Exact), Some(Mode::NearExact), Some(Mode::Fast)] {
            assert_eq!(head(mode), Some(stock.clone()), "{mode:?}");
        }
        let named = RunnerConfig {
            draft_head: Some(PathBuf::from("mine")),
            ..config.clone()
        };
        let named = with_default_draft_head(named, root, Some(Mode::W4), true);
        assert_eq!(
            (named.drafter, named.draft_head),
            (drafter, Some(PathBuf::from("mine")))
        );
        assert_eq!(with_default_draft_head(config, root, None, true).drafter, drafter);
        std::fs::remove_file(&stock).unwrap();
        std::fs::remove_file(&w4).unwrap();
    }
}
