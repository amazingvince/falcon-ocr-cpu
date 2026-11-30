//! Integration tests use the pinned checkpoint and recorded GPU smoke output.
//! Fetch the recording with `python scripts/fetch_fixtures.py`, then run
//! `cargo test --release --locked --test gpu_parity -- --ignored`.
use falcon_ocr::{Backend, FinishReason, GenerationOptions, Model, Runner, RunnerConfig, kernels::Simd};
use std::{path::Path, sync::Arc};

#[test]
#[ignore = "requires pinned model and downloaded GPU smoke recording"]
fn free_running_cpu_matches_gpu_smoke_tokens_and_stop() {
    let model_dir = Path::new("artifacts/model");
    let reference = Path::new("artifacts/reference/smoke-fp32");
    let metadata: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(reference.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(metadata["precision"], "fp32");
    assert_eq!(metadata["tf32"], false);
    assert_eq!(metadata["teacher_forced"], false);
    assert_eq!(metadata["model_revision"], falcon_ocr::config::MODEL_REVISION);
    let expected: Vec<u32> = serde_json::from_value(metadata["token_ids"].clone()).unwrap();
    let model = Arc::new(Model::load(model_dir).unwrap());
    let runner = Runner::new(
        model.clone(),
        model_dir,
        RunnerConfig {
            threads: 4,
            batch_size: 1,
            ..RunnerConfig::reference()
        },
    )
    .unwrap();
    let options = GenerationOptions {
        max_dimension: metadata["max_dimension"].as_u64().unwrap() as u32,
        min_dimension: metadata["min_dimension"].as_u64().unwrap() as u32,
        max_new_tokens: metadata["max_new_tokens"].as_u64().unwrap() as usize,
        fit_budget: false,
        route: false,
        crop_margins: None,
        prune_patches: None,
    };
    let result = runner
        .recognize_file(reference.join("canonical-rgb.png"), &options)
        .unwrap();
    assert_eq!(result.token_ids, expected);
    assert_eq!(result.finish_reason, FinishReason::Eos);
    let projection = result.timings.image_projection_ms.unwrap();
    let transformer = result.timings.transformer_prefill_ms.unwrap();
    assert!(projection.is_finite() && projection >= 0.0);
    assert!(transformer.is_finite() && transformer >= 0.0);
    assert!(projection + transformer <= result.timings.prefill_ms + 1e-6);
    let limited = runner
        .recognize_file(
            reference.join("canonical-rgb.png"),
            &GenerationOptions {
                max_new_tokens: 3,
                ..options.clone()
            },
        )
        .unwrap();
    assert_eq!(limited.token_ids, &expected[..3]);
    assert_eq!(limited.finish_reason, FinishReason::Length);
    // The explicit 8-lane backend (no AVX-512 prefill tiles) is bit-identical.
    if Simd::Avx2.validate().is_ok() {
        let runner = Runner::new(
            model.clone(),
            model_dir,
            RunnerConfig {
                threads: 1,
                backend: Backend::Avx2,
                ..RunnerConfig::reference()
            },
        )
        .unwrap();
        let result = runner
            .recognize_file(reference.join("canonical-rgb.png"), &options)
            .unwrap();
        assert_eq!(result.token_ids, expected, "explicit backend avx2");
        assert_eq!(result.backend, "avx2");
        assert_eq!(result.precision, "fp32");
    }
}
