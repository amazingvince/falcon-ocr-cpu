//! Tests of the automatic configuration: modes, the plan and `doctor`. Which
//! files a request reads is tested in `weights/tests.rs`.
use super::*;

use weights::tests::{packed_fixture::fabricate_packed, write_checkpoint_stub};

#[test]
fn mode_labels_profiles_and_packed_names_round_trip() {
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast, Mode::W4] {
        assert_eq!(Mode::of_profile(mode.profile(true)), Some(mode));
        assert_eq!(Mode::of_profile(mode.profile(false)), Some(mode));
        assert_eq!(serde_json::to_value(mode).unwrap(), serde_json::json!(mode.label()));
    }
    assert_eq!(Mode::Exact.profile(true), Profile::SPLIT_F32);
    assert_eq!(Mode::Exact.profile(false), Profile::REFERENCE);
    assert_eq!(Mode::W4.profile(false), Profile::new(Weights::Int4, Kv::Q4Rot));
    assert_eq!(Mode::of_profile(Profile::W8_BODY), None);
    assert_eq!(Mode::Exact.packed_file_name(), Some("falcon-ocr-v1.5-fp32.safetensors"));
    assert_eq!(
        Mode::NearExact.packed_file_name(),
        Some("falcon-ocr-v1.5-int16-g64.safetensors")
    );
    assert_eq!(
        Mode::Fast.packed_file_name(),
        Some("falcon-ocr-v1.5-int8-gptq-g64.safetensors")
    );
    assert_eq!(
        Mode::W4.packed_file_name(),
        Some("falcon-ocr-v1.5-int4-qat-g32.safetensors")
    );
}

#[test]
fn doctor_reads_projection_bytes_and_kv_policy_from_a_qat_overlay() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    std::fs::write(
        dir.join("config.json"),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    let path = dir.join("mixed.safetensors");
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::I8, vec![64], &[0; 64]).unwrap();
    let meta = std::collections::HashMap::from([
        ("format".into(), "falcon-ocr-w4g32-asym-v2".into()),
        ("kv_q8_layers".into(), "2,11".into()),
    ]);
    safetensors::serialize_to_file(vec![("layers.2.attention.wo.w8_codes", view)], Some(meta), &path).unwrap();
    let request = ModelRequest {
        model_dir: dir,
        w4_artifact: Some(&path),
        ..Default::default()
    };
    let mut config = RunnerConfig::default();
    let report = doctor(&request, &config, false, false).unwrap();
    assert_eq!(report.error, None);
    let plan = report.plan.unwrap();
    assert_eq!(plan.profile, Profile::new(Weights::Int4, Kv::Q4Rot));
    assert_eq!(plan.bytes.weights_per_token, 64);
    assert_eq!(plan.bytes.kv_per_position, 8 * (20 * 90 + 2 * 170));
    assert_eq!(plan.tuning.kv_q8_layers, (1 << 2) | (1 << 11));
    // A cache policy that conflicts with the overlay's is the request's
    // refusal, reported as the reason there is no plan, like any other.
    config.tuning.kv_q8_layers = 1;
    let report = doctor(&request, &config, false, true).unwrap();
    assert!(report.plan.is_none(), "{report:?}");
    assert_eq!(
        report.error.as_deref(),
        Some("kv-layers conflicts with the QAT overlay")
    );
    assert_eq!(report.probe.unwrap().decode_floor_ms, None);
}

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

#[test]
fn the_published_draft_head_drafts_unless_a_drafter_was_chosen() {
    let dir = tempfile::tempdir().unwrap();
    let base = RunnerConfig::default();
    assert!(base.speculation.is_some() && base.draft_head.is_none());
    // No head file: nothing changes.
    let config = with_default_draft_head(base.clone(), dir.path(), None, false);
    assert_eq!((config.drafter, config.draft_head), (base.drafter, None));
    // With only the W4 head present, stock modes do not fall back across modes.
    std::fs::write(dir.path().join(DRAFT_HEAD_W4_FILE), b"stub-w4").unwrap();
    for mode in [None, Some(Mode::Exact), Some(Mode::NearExact), Some(Mode::Fast)] {
        assert_eq!(
            with_default_draft_head(base.clone(), dir.path(), mode, false).draft_head,
            None,
            "stock mode {mode:?} must not fall back to DRAFT_HEAD_W4_FILE"
        );
    }
    assert_eq!(
        with_default_draft_head(base.clone(), dir.path(), Some(Mode::W4), false).draft_head,
        Some(dir.path().join(DRAFT_HEAD_W4_FILE)),
    );
    // Likewise, with only the FP32 head present, Mode::W4 does not fall back to it.
    std::fs::remove_file(dir.path().join(DRAFT_HEAD_W4_FILE)).unwrap();
    std::fs::write(dir.path().join(DRAFT_HEAD_FILE), b"stub").unwrap();
    assert_eq!(
        with_default_draft_head(base.clone(), dir.path(), Some(Mode::W4), false).draft_head,
        None,
        "Mode::W4 must not fall back to DRAFT_HEAD_FILE"
    );
    std::fs::write(dir.path().join(DRAFT_HEAD_W4_FILE), b"stub-w4").unwrap();
    let config = with_default_draft_head(base.clone(), dir.path(), None, false);
    assert_eq!(config.drafter, Drafter::Head);
    assert_eq!(config.draft_head, Some(dir.path().join(DRAFT_HEAD_FILE)));
    for mode in [None, Some(Mode::Exact), Some(Mode::NearExact), Some(Mode::Fast)] {
        let chosen = with_default_draft_head(base.clone(), dir.path(), mode, false);
        assert_eq!(
            chosen.draft_head,
            Some(dir.path().join(DRAFT_HEAD_FILE)),
            "stock mode {mode:?} must prefer DRAFT_HEAD_FILE"
        );
    }
    let w4_chosen = with_default_draft_head(base.clone(), dir.path(), Some(Mode::W4), false);
    assert_eq!(
        w4_chosen.draft_head,
        Some(dir.path().join(DRAFT_HEAD_W4_FILE)),
        "Mode::W4 must prefer DRAFT_HEAD_W4_FILE"
    );
    // An explicit --drafter/--draft-head, or no speculation, keeps the choice.
    assert_eq!(
        with_default_draft_head(base.clone(), dir.path(), None, true).draft_head,
        None
    );
    let off = RunnerConfig {
        speculation: None,
        ..base
    };
    assert_eq!(with_default_draft_head(off, dir.path(), None, false).draft_head, None);
    // The folder of --model-file, else --model.
    let file = dir.path().join(Mode::Fast.packed_file_name().unwrap());
    let request = ModelRequest {
        model_dir: Path::new("elsewhere"),
        model_file: Some(&file),
        ..ModelRequest::default()
    };
    assert_eq!(model_files_dir(&request), dir.path());
    let request = ModelRequest {
        model_file: Some(Path::new("model.safetensors")),
        ..request
    };
    assert_eq!(model_files_dir(&request), Path::new("."));
    let request = ModelRequest {
        model_dir: dir.path(),
        ..ModelRequest::default()
    };
    assert_eq!(model_files_dir(&request), dir.path());
}

#[test]
fn packed_fp32_uses_exact_cache_defaults_and_explicit_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let packed = root.join(Mode::Exact.packed_file_name().unwrap());
    let request = ModelRequest {
        model_dir: root,
        mode: Some(Mode::Exact),
        ..ModelRequest::default()
    };
    let error = resolve_weights(&request).unwrap_err().to_string();
    assert!(error.contains("falcon-ocr-v1.5-fp32.safetensors"), "{error}");
    for recorded in [Profile::REFERENCE, Profile::SPLIT_F32] {
        fabricate_packed(&packed, recorded.label());
        for explicit in [false, true] {
            for split_exact in [false, true] {
                let selected = ModelRequest {
                    model_file: explicit.then_some(packed.as_path()),
                    split_exact,
                    ..request.clone()
                };
                let plan = resolve_weights(&selected).unwrap();
                assert_eq!(plan.source, WeightsSource::Packed { path: packed.clone() });
                assert_eq!(plan.mode, Some(Mode::Exact));
                assert_eq!(plan.profile, Mode::Exact.profile(split_exact));
                let facts = ModelFacts::from_plan(&plan).unwrap();
                assert_eq!(facts.body_bits, None);
                let report = doctor(&selected, &RunnerConfig::default(), false, false).unwrap();
                assert!(report.files.packed_exact.present);
                assert_eq!(report.files.packed_exact.path, packed);
                let resolved = report.plan.unwrap();
                assert_eq!(resolved.bytes.weights_per_token, 4 * 168_689_664);
                assert_eq!(resolved.kv_cache, if split_exact { "f32-split" } else { "f32-compact" });
                let research = ModelRequest {
                    allow_research: true,
                    ..selected.clone()
                };
                assert_eq!(resolve_weights(&research).unwrap().profile, recorded);
                let research_report = doctor(&research, &RunnerConfig::reference(), false, false).unwrap();
                assert_eq!(
                    research_report.plan.unwrap().kv_cache,
                    if recorded == Profile::SPLIT_F32 {
                        "f32-split"
                    } else {
                        "f32-compact"
                    }
                );
                let replaced = resolve_weights(&ModelRequest {
                    kv_cache: Some(Kv::Q8),
                    ..selected
                })
                .unwrap();
                assert_eq!((replaced.mode, replaced.profile), (None, Profile::KV_Q8));
            }
        }
    }
    // Explicit selection infers exact mode and refuses another mode's weights.
    let selected = ModelRequest {
        model_file: Some(&packed),
        mode: None,
        ..request.clone()
    };
    assert_eq!(resolve_weights(&selected).unwrap().mode, Some(Mode::Exact));
    assert!(
        resolve_weights(&ModelRequest {
            mode: Some(Mode::NearExact),
            ..selected
        })
        .is_err()
    );
    // Packing reads the original checkpoint even when the FP32 file exists.
    write_checkpoint_stub(root);
    let plan = resolve_weights(&ModelRequest {
        from_checkpoint: true,
        ..request
    })
    .unwrap();
    assert!(matches!(plan.source, WeightsSource::Checkpoint { .. }));
    assert_eq!(plan.profile, Profile::REFERENCE);
}

#[test]
fn byte_budget_matches_the_documented_figures() {
    let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    let fast = byte_budget(&c, Profile::W8_BODY_KV_Q8, HeadMode::Screened, false);
    // 168.7M body parameters as INT8 plus FP32 scales per 64; the INT8
    // screen of the 50.3M-parameter head plus its scales.
    assert_eq!(fast.weights_per_token, 179_232_768);
    assert_eq!(fast.head_per_token, 53_477_376);
    // 22 layers x 8 groups x 170 bytes: 196 MB at the 6,544-token journal page.
    assert_eq!(fast.kv_per_position, 29_920);
    let near = byte_budget(&c, Profile::W16_BODY_KV_Q16, HeadMode::Screened, false);
    assert_eq!(near.weights_per_token, 2 * 168_689_664 + 10_543_104);
    assert_eq!(near.kv_per_position, 22 * 8 * 330);
    let exact = byte_budget(&c, Profile::SPLIT_F32, HeadMode::Full, false);
    assert_eq!(exact.weights_per_token, 4 * 168_689_664);
    assert_eq!(exact.head_per_token, 4 * 65536 * 768);
    assert_eq!(
        byte_budget(&c, Profile::new(Weights::Int4, Kv::Q4Rot), HeadMode::Full, true).head_per_token,
        2 * 65536 * 768
    );
    assert_eq!(exact.kv_per_position, 22 * 8 * 640);
    assert_eq!(
        byte_budget(&c, Profile::REFERENCE, HeadMode::Full, false).kv_per_position,
        22 * 1536 * 4
    );
    // Rotation adds no bytes; 4-bit codes take half a byte per element.
    let rotated = byte_budget(&c, Profile::W8_BODY_KV_Q8R, HeadMode::Screened, false);
    assert_eq!(rotated, fast);
    assert_eq!(
        byte_budget(&c, Profile::W8_BODY_KV_Q4R, HeadMode::Screened, false).kv_per_position,
        22 * 8 * 90
    );
    // Near-exact with the rotated 8-bit cache at the 6,544-position journal
    // page: 23% fewer bytes per decode step.
    let cheaper = byte_budget(&c, Profile::W16_BODY_KV_Q8R, HeadMode::Screened, false);
    let step = |b: &ByteBudget| b.weights_per_token + b.head_per_token + 6544 * b.kv_per_position;
    let saved = 1.0 - step(&cheaper) as f64 / step(&near) as f64;
    assert!((0.23..0.24).contains(&saved), "{saved}");
}

#[test]
fn kv_cache_replaces_the_kv_half_of_the_resolved_profile() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_checkpoint_stub(root);
    let request = |mode, kv_cache| ModelRequest {
        model_dir: root,
        mode,
        kv_cache,
        allow_rtn: true,
        split_exact: true,
        ..ModelRequest::default()
    };
    // A mode's own cache keeps the mode; any other makes a research profile.
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q8))).unwrap();
    assert_eq!((plan.mode, plan.profile), (Some(Mode::Fast), Profile::W8_BODY_KV_Q8));
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q16))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W8_BODY_KV_Q16));
    assert!(matches!(plan.source, WeightsSource::Checkpoint { rtn: true, .. }));
    let plan = resolve_weights(&request(None, Some(Kv::Q8))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W16_BODY_KV_Q8));
    let plan = resolve_weights(&request(Some(Mode::Exact), Some(Kv::Compact))).unwrap();
    assert_eq!((plan.mode, plan.profile), (Some(Mode::Exact), Profile::REFERENCE));
    let plan = resolve_weights(&request(Some(Mode::Exact), Some(Kv::Q8))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::KV_Q8));
    let plan = resolve_weights(&request(Some(Mode::Exact), Some(Kv::Q8Rot))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::KV_Q8R));
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q8Rot))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W8_BODY_KV_Q8R));
    assert!(matches!(plan.source, WeightsSource::Checkpoint { rtn: true, .. }));
    let plan = resolve_weights(&request(None, Some(Kv::Q4Rot))).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W16_BODY_KV_Q4R));
    // The plan reports the profile that runs.
    std::fs::write(
        root.join("config.json"),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q16))).unwrap();
    let facts = ModelFacts::from_plan(&plan).unwrap();
    let resolved = Resolved::new(HostInfo::detect(), &RunnerConfig::default(), &facts, root);
    assert_eq!((resolved.mode, resolved.profile), (None, Profile::W8_BODY_KV_Q16));
    assert_eq!(resolved.kv_cache, "q16");
    assert_eq!(resolved.bytes.kv_per_position, 22 * 8 * 330);
    assert!(resolved.to_string().contains("mode research (w8-body-kv-q16)"));
    // The rotated cache is the same size as the plain 8-bit one.
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q8Rot))).unwrap();
    let facts = ModelFacts::from_plan(&plan).unwrap();
    let resolved = Resolved::new(HostInfo::detect(), &RunnerConfig::default(), &facts, root);
    assert_eq!((resolved.mode, resolved.profile), (None, Profile::W8_BODY_KV_Q8R));
    assert_eq!(resolved.kv_cache, "q8r");
    assert_eq!(resolved.bytes.kv_per_position, 22 * 8 * 170);
    assert!(resolved.to_string().contains("mode research (w8-body-kv-q8r)"));
    // A kernel-ready file keeps its weights and takes the requested cache.
    let packed = root.join(Mode::Fast.packed_file_name().unwrap());
    fabricate_packed(&packed, "w8-body-kv-q8");
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q16))).unwrap();
    assert_eq!(plan.source, WeightsSource::Packed { path: packed.clone() });
    assert_eq!((plan.mode, plan.profile), (None, Profile::W8_BODY_KV_Q16));
    let plan = resolve_weights(&request(Some(Mode::Fast), Some(Kv::Q8Rot))).unwrap();
    assert_eq!(plan.source, WeightsSource::Packed { path: packed.clone() });
    assert_eq!((plan.mode, plan.profile), (None, Profile::W8_BODY_KV_Q8R));
    let explicit = ModelRequest {
        model_file: Some(&packed),
        ..request(None, Some(Kv::Q16))
    };
    let plan = resolve_weights(&explicit).unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W8_BODY_KV_Q16));
    // A research profile with a model file (`focr eval doctor`)
    // must name the file's weights; its cache comes from `kv_cache`.
    let research = |profile| ModelRequest {
        profile: Some(profile),
        allow_research: true,
        ..explicit.clone()
    };
    let plan = resolve_weights(&ModelRequest {
        kv_cache: Some(Kv::F32Split),
        ..research(Profile::W8_BODY_SPLIT_F32)
    })
    .unwrap();
    assert_eq!(plan.profile, Profile::W8_BODY_SPLIT_F32);
    let plan = resolve_weights(&ModelRequest {
        kv_cache: Some(Kv::Q8Rot),
        ..research(Profile::W8_BODY_KV_Q8R)
    })
    .unwrap();
    assert_eq!(plan.profile, Profile::W8_BODY_KV_Q8R);
    let error = resolve_weights(&research(Profile::W16_BODY_KV_Q8))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("w8-body-kv-q8 weights, not those of w16-body-kv-q8"),
        "{error}"
    );
    let error = resolve_weights(&research(Profile::W16_BODY_KV_Q8R))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("w8-body-kv-q8 weights, not those of w16-body-kv-q8r"),
        "{error}"
    );
}

/// Exception columns (indices and FP32 weights) add to the body bytes a
/// decode step reads, whether the plan comes from an overlay header or a
/// packed file header.
#[test]
fn plans_count_exception_columns_from_headers() {
    use safetensors::{Dtype, tensor::TensorView};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let config_json = include_str!("../../tests/fixtures/model-config.json");
    std::fs::write(root.join("config.json"), config_json).unwrap();
    let (columns, values) = ([0u8; 4 * 2], [0u8; 4 * 768 * 2]);
    let write = |path: &Path, prefix: &str, metadata: std::collections::HashMap<String, String>| {
        let views = [
            (
                format!("{prefix}exc_cols"),
                TensorView::new(Dtype::I32, vec![2], &columns).unwrap(),
            ),
            (
                format!("{prefix}exc_vals"),
                TensorView::new(Dtype::F32, vec![768, 2], &values).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, Some(metadata), path).unwrap();
    };
    let exception_bytes = 4 * 2 + 4 * 768 * 2;
    let overlay = root.join("exceptions.safetensors");
    write(&overlay, "layers.3.feed_forward.w2.weight.__w8_", Default::default());
    let checkpoint = WeightsPlan {
        allow_unverified_weights: false,
        source: WeightsSource::Checkpoint {
            dir: root.to_path_buf(),
            overlay: Some(overlay),
            rtn: false,
        },
        mode: Some(Mode::Fast),
        profile: Profile::W8_BODY_KV_Q8,
    };
    let facts = ModelFacts::from_plan(&checkpoint).unwrap();
    assert_eq!(facts.exception_bytes, exception_bytes);
    // Exception columns fit the INT16 panels; groups of 32 still do not.
    assert!(!facts.i16_misfit);
    for (group_size, partial, misfit) in [("32", "false", true), ("64", "false", false), ("64", "true", false)] {
        let grouped = root.join(format!("g{group_size}.safetensors"));
        safetensors::serialize_to_file(
            [(
                "layers.0.attention.wo.weight.__w8_scales",
                TensorView::new(Dtype::F32, vec![1], &[0u8; 4]).unwrap(),
            )],
            Some(
                [
                    ("group_size".to_owned(), group_size.to_owned()),
                    ("partial".to_owned(), partial.to_owned()),
                ]
                .into(),
            ),
            &grouped,
        )
        .unwrap();
        let plan = WeightsPlan {
            source: WeightsSource::Checkpoint {
                dir: root.to_path_buf(),
                overlay: Some(grouped),
                rtn: false,
            },
            ..checkpoint.clone()
        };
        let facts = ModelFacts::from_plan(&plan).unwrap();
        assert_eq!((facts.exception_bytes, facts.i16_misfit), (0, misfit), "{group_size}");
        assert_eq!(facts.body_bits, (partial == "false").then_some(8));
        let projection = Resolved::new(HostInfo::detect(), &RunnerConfig::default(), &facts, root)
            .prefill
            .projection;
        let i16 = matches!(
            projection,
            crate::kernels::PrefillProjection::PanelI16Vnni | crate::kernels::PrefillProjection::PanelI16Avx2
        );
        assert!(!(misfit && i16), "{group_size}: {projection}");
        if partial == "true" {
            assert_eq!(projection, crate::kernels::PrefillProjection::GemmF32);
        }
    }
    let packed = root.join("packed.safetensors");
    write(
        &packed,
        "layers.3.feed_forward.w2.__",
        [
            ("format".to_owned(), crate::model::PACKED_FORMAT_EXCEPTIONS.to_owned()),
            ("config".to_owned(), config_json.to_owned()),
        ]
        .into(),
    );
    let plan = WeightsPlan {
        source: WeightsSource::Packed { path: packed },
        ..checkpoint
    };
    assert_eq!(ModelFacts::from_plan(&plan).unwrap().exception_bytes, exception_bytes);
    let config = RunnerConfig::default();
    let with = Resolved::new(HostInfo::detect(), &config, &facts, root);
    let without = Resolved::new(
        HostInfo::detect(),
        &config,
        &ModelFacts {
            exception_bytes: 0,
            ..facts
        },
        root,
    );
    assert_eq!(without.bytes.weights_per_token, 179_232_768);
    assert_eq!(with.bytes.weights_per_token, 179_232_768 + exception_bytes);
    assert_eq!(with.bytes.head_per_token, without.bytes.head_per_token);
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

#[test]
fn doctor_reports_files_and_a_plan_without_reading_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let config = RunnerConfig::default();
    let request = ModelRequest {
        model_dir: root,
        ..ModelRequest::default()
    };
    let report = doctor(&request, &config, false, false).unwrap();
    assert!(report.plan.is_none() && report.error.as_deref().unwrap().contains("no near-exact model"));
    assert!(!report.files.checkpoint.present && report.files.model_file.is_none());
    assert!(report.to_string().contains("plan: none"));
    // A checkpoint directory: the plan comes from config.json.
    std::fs::write(root.join("model.safetensors"), b"stub").unwrap();
    std::fs::write(
        root.join("config.json"),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    let report = doctor(&request, &config, false, false).unwrap();
    let plan = report.plan.as_ref().unwrap();
    assert_eq!(plan.mode, Some(Mode::NearExact));
    assert_eq!(plan.kv_cache, "q16");
    assert_eq!(plan.bytes.weights_per_token, 2 * 168_689_664 + 10_543_104);
    assert!(report.files.checkpoint.present && report.error.is_none());
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["plan"]["profile"], "w16-body-kv-q16");
    assert!(report.to_string().starts_with("host: "));
    // A replaced cache shows in the plan.
    let replaced = ModelRequest {
        kv_cache: Some(Kv::Q8),
        ..request.clone()
    };
    let plan = doctor(&replaced, &config, false, false).unwrap().plan.unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W16_BODY_KV_Q8));
    assert_eq!(plan.kv_cache, "q8");
    assert_eq!(plan.bytes.kv_per_position, 22 * 8 * 170);
    let rotated = ModelRequest {
        kv_cache: Some(Kv::Q8Rot),
        ..request.clone()
    };
    let plan = doctor(&rotated, &config, false, false).unwrap().plan.unwrap();
    assert_eq!((plan.mode, plan.profile), (None, Profile::W16_BODY_KV_Q8R));
    assert_eq!(plan.kv_cache, "q8r");
    assert_eq!(plan.bytes.kv_per_position, 22 * 8 * 170);
}

#[test]
fn host_info_is_consistent() {
    let host = HostInfo::detect();
    assert!(host.physical_cores >= 1 && host.physical_cores <= host.logical_cpus);
    assert_eq!(host.smt, host.logical_cpus > host.physical_cores);
    if let Some(p) = host.performance_cores {
        assert!(p >= 1 && p < host.physical_cores);
    }
    #[cfg(target_arch = "x86_64")]
    assert_eq!(host.features.avx2, std::is_x86_feature_detected!("avx2"));
    assert!(serde_json::to_string(host).unwrap().contains("\"logical_cpus\""));
}

#[test]
fn escalation_prefill_matches_a_near_exact_runner_across_tuning_choices() {
    use crate::config::{Backend, PrefillBf16, PrefillProjections, PrefillSoftmax};

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let [facts, near] = [(Mode::Fast, "w8-body-kv-q8"), (Mode::NearExact, "w16-body-kv-q16")].map(|(mode, profile)| {
        fabricate_packed(&root.join(mode.packed_file_name().unwrap()), profile);
        let plan = resolve_weights(&ModelRequest {
            model_dir: root,
            mode: Some(mode),
            ..ModelRequest::default()
        })
        .unwrap();
        ModelFacts::from_plan(&plan).unwrap()
    });
    let host = HostInfo::detect();
    for backend in [Backend::Auto, Backend::Avx2, Backend::Scalar, Backend::Neon] {
        if backend.simd().validate().is_err() {
            continue;
        }
        for bf16 in [PrefillBf16::Off, PrefillBf16::Attention] {
            for projections in [PrefillProjections::Fp32, PrefillProjections::I16] {
                for softmax in [PrefillSoftmax::Online, PrefillSoftmax::Static] {
                    for fp32 in [None, Some(PrefillSoftmax::Online), Some(PrefillSoftmax::Static)] {
                        let config = RunnerConfig {
                            backend,
                            tuning: Tuning {
                                prefill_bf16: bf16,
                                prefill_projections: projections,
                                prefill_softmax: softmax,
                                prefill_softmax_fp32: fp32,
                                ..Tuning::default()
                            },
                            ..RunnerConfig::default()
                        };
                        config.validate().unwrap();
                        config
                            .tuning
                            .check_kv_layers(facts.profile.kv, facts.config.n_layers)
                            .unwrap();
                        let rerun = Resolved::new(host, &config, &near, root);
                        assert_eq!(rerun.escalation_prefill, None);
                        for body_bits in [Some(8), None] {
                            let fast = Resolved::new(
                                host,
                                &config,
                                &ModelFacts {
                                    body_bits,
                                    ..facts.clone()
                                },
                                root,
                            );
                            assert_eq!(
                                fast.escalation_prefill,
                                Some(rerun.prefill),
                                "{config:?}, {body_bits:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn recommend_batch_size_adapts_to_cores_ram_mode_and_pages() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let mk_host = |physical: usize, perf: Option<usize>, avx512: bool| HostInfo {
        os: "test".into(),
        arch: "x86_64".into(),
        logical_cpus: physical * 2,
        physical_cores: physical,
        smt: true,
        performance_cores: perf,
        features: CpuFeatures {
            avx2: true,
            avx512f: avx512,
            ..CpuFeatures::default()
        },
    };
    assert_eq!(
        recommend_batch_size(
            &mk_host(2, None, false),
            0,
            Some(Mode::W4),
            true,
            Some(8 * GIB),
            Some(50)
        ),
        1
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(4, None, false),
            0,
            Some(Mode::W4),
            true,
            Some(8 * GIB),
            Some(50)
        ),
        2
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(4, None, false),
            0,
            Some(Mode::Exact),
            true,
            Some(8 * GIB),
            Some(50)
        ),
        1
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(8, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(32 * GIB),
            Some(50)
        ),
        3
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(16, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(64 * GIB),
            Some(118)
        ),
        4
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(64, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(128 * GIB),
            Some(500)
        ),
        4
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(64, None, true),
            0,
            Some(Mode::W4),
            false,
            Some(128 * GIB),
            Some(500)
        ),
        6
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(16, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(2 * GIB),
            Some(50)
        ),
        2
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(16, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(1536 * 1024 * 1024),
            Some(50)
        ),
        1
    );
    assert_eq!(
        recommend_batch_size(
            &mk_host(16, None, true),
            0,
            Some(Mode::W4),
            true,
            Some(64 * GIB),
            Some(2)
        ),
        2
    );
}

#[test]
fn w4_cli_plumbing_accepts_artifact_rejects_rtn_and_reads_packed_w4_facts() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    std::fs::write(
        dir.join("config.json"),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    let overlay = dir.join("qat.safetensors");
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![384], &[0; 384]).unwrap();
    safetensors::serialize_to_file(
        vec![("layers.0.attention.wo.qweight", view)],
        Some(std::collections::HashMap::from([
            ("format".to_owned(), "falcon-ocr-w4g32-asym-v1".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            ("kv_q8_layers".to_owned(), "0,21".to_owned()),
        ])),
        &overlay,
    )
    .unwrap();

    // 1. `--mode w4 --w4-artifact <overlay>` resolves cleanly to `Some(Mode::W4)`.
    let plan = resolve_weights(&ModelRequest {
        model_dir: dir,
        mode: Some(Mode::W4),
        w4_artifact: Some(&overlay),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(plan.mode, Some(Mode::W4));
    assert_eq!(plan.profile, Profile::new(Weights::Int4, Kv::Q4Rot));

    // 2. `--mode w4 --allow-rtn` is rejected instead of falling back to 4-bit RTN.
    let err = resolve_weights(&ModelRequest {
        model_dir: dir,
        mode: Some(Mode::W4),
        allow_rtn: true,
        ..Default::default()
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("--allow-rtn applies to --mode fast"), "{err}");

    let err_no_qat = resolve_weights(&ModelRequest {
        model_dir: dir,
        mode: Some(Mode::W4),
        ..Default::default()
    })
    .unwrap_err()
    .to_string();
    assert!(err_no_qat.contains("w4 mode needs QAT weights"), "{err_no_qat}");

    // 3. `doctor` on a `PACKED_FORMAT_W4` file reads group_size=32, kv_q8_layers,
    //    body bytes, and `w4_artifact_sha256` without loading tensors (`!i16_misfit`).
    let packed_w4 = dir.join(Mode::W4.packed_file_name().unwrap());
    let qw = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![384], &[0; 384]).unwrap();
    let sz = safetensors::tensor::TensorView::new(safetensors::Dtype::U32, vec![24], &[0; 96]).unwrap();
    let w8 = safetensors::tensor::TensorView::new(safetensors::Dtype::I8, vec![64], &[0; 64]).unwrap();
    safetensors::serialize_to_file(
        vec![
            ("layers.0.attention.wo.__qweight", qw),
            ("layers.0.attention.wo.__sz", sz),
            ("layers.5.attention.wo.__codes", w8),
        ],
        Some(std::collections::HashMap::from([
            ("format".to_owned(), crate::model::PACKED_FORMAT_W4.to_owned()),
            ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
            ("weight_bits".to_owned(), "4".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            ("kv_q8_layers".to_owned(), "0,21".to_owned()),
            ("w4_artifact_sha256".to_owned(), "deadbeefcafe".to_owned()),
            (
                "config".to_owned(),
                include_str!("../../tests/fixtures/model-config.json").to_owned(),
            ),
        ])),
        &packed_w4,
    )
    .unwrap();

    let report = doctor(
        &ModelRequest {
            model_dir: dir,
            mode: Some(Mode::W4),
            ..Default::default()
        },
        &RunnerConfig::default(),
        false,
        false,
    )
    .unwrap();
    assert_eq!(report.error, None);
    let resolved = report.plan.unwrap();
    assert_eq!(resolved.mode, Some(Mode::W4));
    assert!(resolved.experimental);
    assert_eq!(resolved.overlay_sha256.as_deref(), Some("deadbeefcafe"));
    assert_eq!(resolved.bytes.weights_per_token, 384 + 96 + 64);
    assert_eq!(resolved.tuning.kv_q8_layers, (1 << 0) | (1 << 21));
    let rendered = resolved.to_string();
    assert!(
        rendered.starts_with("mode w4 [experimental] (w4-body-kv-q4r)"),
        "{rendered}"
    );
    assert!(rendered.contains("(q8 layers 0,21)"), "{rendered}");
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let proj = resolved.prefill.projection.to_string();
        assert!(
            proj == "panel-i16-vnni" || proj == "panel-i16-avx2",
            "packed W4 header must select INT16 panels without --load, got {proj}"
        );
    }

    // 4. 4-bit research profile without `--model-file` or `--w4-artifact` is rejected.
    let err_w4_profile = resolve_weights(&ModelRequest {
        model_dir: dir,
        profile: Some(Profile::new(Weights::Int4, Kv::Q4Rot)),
        ..Default::default()
    })
    .unwrap_err()
    .to_string();
    assert!(err_w4_profile.contains("4-bit profile"), "{err_w4_profile}");

    // 5. `--mode fast --allow-unverified-weights` still requires `--allow-rtn` when
    //    `w8-gptq.safetensors` is absent, and uses `w8-gptq.safetensors` when present.
    assert!(
        resolve_weights(&ModelRequest {
            model_dir: dir,
            mode: Some(Mode::Fast),
            allow_unverified_weights: true,
            ..Default::default()
        })
        .is_err()
    );
    let gptq_path = dir.join(DEFAULT_OVERLAY);
    std::fs::write(&gptq_path, b"stub-gptq").unwrap();
    let fast_unverified = resolve_weights(&ModelRequest {
        model_dir: dir,
        mode: Some(Mode::Fast),
        allow_unverified_weights: true,
        ..Default::default()
    })
    .unwrap();
    assert!(fast_unverified.allow_unverified_weights);
    assert_eq!(
        fast_unverified.source,
        WeightsSource::Checkpoint {
            dir: dir.to_path_buf(),
            overlay: Some(gptq_path),
            rtn: false,
        }
    );
    let unverified_facts = ModelFacts::from_plan(&fast_unverified).unwrap();
    assert!(unverified_facts.unverified_weights);
    assert_eq!(unverified_facts.weights_sha256, None);
    let unverified_resolved = Resolved::new(HostInfo::detect(), &RunnerConfig::default(), &unverified_facts, dir);
    assert!(unverified_resolved.unverified_weights);
    assert!(
        unverified_resolved.to_string().contains("[unverified]"),
        "{unverified_resolved}"
    );
}

#[test]
fn doctor_accounts_for_mixed_w4_i8g64_bf16_and_f32_embeddings() {
    use std::io::Write;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let v15_config = include_str!("../../tests/fixtures/model-config.json");

    let write_header = |name: &str, tensors: serde_json::Map<String, serde_json::Value>| {
        let path = dir.join(name);
        let meta = serde_json::json!({
            "format": crate::model::PACKED_FORMAT_W4,
            "profile": "w4-body-kv-q4r",
            "weight_bits": "4",
            "group_size": "32",
            "config": v15_config,
        });
        let mut root = serde_json::Map::new();
        root.insert("__metadata__".to_owned(), meta);
        root.extend(tensors);
        let bytes = serde_json::to_vec(&serde_json::Value::Object(root)).unwrap();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        path
    };

    let entry = |dtype: &str, shape: Vec<usize>, start: u64, end: u64| {
        serde_json::json!({
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        })
    };

    // 1. INT8 G=64 with BF16 scales (50,331,648 + 1,572,864 = 51,904,512 bytes) + BF16 head.
    let i8_bf16 = write_header(
        "i8-bf16.safetensors",
        serde_json::Map::from_iter([
            (
                "tok_embeddings.qweight".to_owned(),
                entry("I8", vec![65536, 768], 0, 50_331_648),
            ),
            (
                "tok_embeddings.scales".to_owned(),
                entry("BF16", vec![65536, 12], 50_331_648, 50_331_648 + 1_572_864),
            ),
            (
                "output.weight".to_owned(),
                entry("BF16", vec![65536, 768], 51_904_512, 51_904_512 + 100_663_296),
            ),
        ]),
    );
    let report = doctor(
        &ModelRequest {
            model_dir: dir,
            model_file: Some(&i8_bf16),
            ..Default::default()
        },
        &RunnerConfig::default(),
        false,
        false,
    )
    .unwrap();
    let resolved = report.plan.unwrap();
    assert_eq!(resolved.bytes.embedding_bytes, Some(51_904_512));
    assert_eq!(resolved.bytes.head_per_token, 53_477_376);

    // 2. INT8 G=64 with F32 scales (50,331,648 + 3,145,728 = 53,477,376 bytes).
    let i8_f32 = write_header(
        "i8-f32.safetensors",
        serde_json::Map::from_iter([
            (
                "tok_embeddings.qweight".to_owned(),
                entry("I8", vec![65536, 768], 0, 50_331_648),
            ),
            (
                "tok_embeddings.scales".to_owned(),
                entry("F32", vec![65536, 12], 50_331_648, 50_331_648 + 3_145_728),
            ),
        ]),
    );
    let resolved_f32 = doctor(
        &ModelRequest {
            model_dir: dir,
            model_file: Some(&i8_f32),
            ..Default::default()
        },
        &RunnerConfig::default(),
        false,
        false,
    )
    .unwrap()
    .plan
    .unwrap();
    assert_eq!(resolved_f32.bytes.embedding_bytes, Some(53_477_376));

    // 3. BF16 dense embedding (100,663,296 bytes).
    let bf16_dense = write_header(
        "bf16.safetensors",
        serde_json::Map::from_iter([(
            "tok_embeddings.weight".to_owned(),
            entry("BF16", vec![65536, 768], 0, 100_663_296),
        )]),
    );
    let resolved_bf16 = doctor(
        &ModelRequest {
            model_dir: dir,
            model_file: Some(&bf16_dense),
            ..Default::default()
        },
        &RunnerConfig::default(),
        false,
        false,
    )
    .unwrap()
    .plan
    .unwrap();
    assert_eq!(resolved_bf16.bytes.embedding_bytes, Some(100_663_296));

    // 4. Conflicting or incomplete tok_embeddings in header is rejected.
    let both = write_header(
        "both.safetensors",
        serde_json::Map::from_iter([
            (
                "tok_embeddings.weight".to_owned(),
                entry("BF16", vec![65536, 768], 0, 100_663_296),
            ),
            (
                "tok_embeddings.qweight".to_owned(),
                entry("I8", vec![65536, 768], 0, 50_331_648),
            ),
            (
                "tok_embeddings.scales".to_owned(),
                entry("BF16", vec![65536, 12], 50_331_648, 51_904_512),
            ),
        ]),
    );
    // doctor reports it as the reason there is no plan.
    let rejected = doctor(
        &ModelRequest {
            model_dir: dir,
            model_file: Some(&both),
            ..Default::default()
        },
        &RunnerConfig::default(),
        false,
        false,
    )
    .unwrap();
    assert!(rejected.plan.is_none() && rejected.error.is_some(), "{rejected:?}");

    // 5. Non-zero `routed_margin_floor` and `strict_digits` appear in `Resolved::Display`,
    //    while zero / None stay omitted; `doctor --probe` respects explicit `config.threads`.
    let tuned_cfg = RunnerConfig {
        threads: 2,
        tuning: Tuning::from_pairs(["routed-margin-floor=2.5", "strict-digits=10"]).unwrap(),
        ..RunnerConfig::default()
    };
    let probed = doctor(
        &ModelRequest {
            model_dir: dir,
            model_file: Some(&bf16_dense),
            ..Default::default()
        },
        &tuned_cfg,
        false,
        true,
    )
    .unwrap();
    let plan_str = probed.plan.unwrap().to_string();
    assert!(plan_str.contains("routed margin floor 2.5"), "{plan_str}");
    assert!(plan_str.contains("strict digits 10"), "{plan_str}");
    let probe_rep = probed.probe.unwrap();
    assert!(probe_rep.threads <= 2 && probe_rep.threads >= 1, "{probe_rep:?}");
    assert!(
        (16 << 20..=512 << 20).contains(&probe_rep.bytes),
        "probe bytes={}",
        probe_rep.bytes
    );
}
