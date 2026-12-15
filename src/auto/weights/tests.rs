//! Tests of what a folder must hold for a request: the checks that come
//! before the folder, the FP32 checkpoint's two files, the tokenizer files a
//! run reads, and the missing-model message of each mode.
use std::path::{Path, PathBuf};

use super::{
    MissingModel, MissingTokenizer, Mode, ModelRequest, WeightsSource, check_tokenizer, request_mode, resolve_weights,
};
use crate::{auto::doctor, config::RunnerConfig, quant::Profile};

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
        ..ModelRequest::default()
    };
    let error = resolve_weights(&request).unwrap_err();
    assert!(error.downcast_ref::<MissingModel>().is_none());
    assert_eq!(
        error.to_string(),
        format!(
            "{} holds model.safetensors but not its config.json; python scripts/fetch_reference.py --output {} \
             fetches both",
            root.display(),
            root.display()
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
            root.display()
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
        "no w4 model in models: download the packed file: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu \
         falcon-ocr-v1.5-int4-qat-g32.safetensors --local-dir models (or pass --model-file)"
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
    assert_eq!(request_mode(&request(None, false, None)).unwrap(), Mode::NearExact);
    assert_eq!(
        request_mode(&request(Some(Mode::Fast), true, None)).unwrap(),
        Mode::Fast
    );
    for bad in [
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
