//! Tests of the research loader's `--keep-fp32` and `--weights-bf16` in a
//! request: which matrices a pattern keeps, what a plan without a load says
//! of them, and which weights take them.
use super::*;
use crate::{kernels::PrefillProjection, model::keeps_body_fp32};
use weights::tests::{packed_fixture::fabricate_packed, write_checkpoint_stub};

/// `patterns` as the owned strings a request carries.
fn patterns(list: &[&str]) -> Vec<String> {
    list.iter().map(|&pattern| pattern.to_owned()).collect()
}

#[test]
fn a_pattern_keeps_the_body_matrices_it_names_and_no_other_tensor() {
    for (list, kept) in [
        (&[][..], false),
        (&["*"], true),
        (&["layers.3.feed_forward.w2.weight"], true),
        (&["layers.3.*"], true),
        (&["*.attention.wo.weight"], true),
        (&["layers.0.attention.wo.weight", "unrelated"], true),
        // Past the last layer, or not a body matrix.
        (&["layers.4.*"], false),
        (&["layers.3.attention.sinks"], false),
        (&["output.weight", "tok_embeddings.weight"], false),
        (&["layers.3"], false),
    ] {
        assert_eq!(keeps_body_fp32(&patterns(list), 4), kept, "{list:?}");
    }
}

/// The projection kernel of the plan `doctor` makes for the 8-bit research
/// profile of a checkpoint folder, without loading it.
fn planned_projection(root: &Path, keep_fp32: &[String]) -> PrefillProjection {
    let request = ModelRequest {
        model_dir: root,
        profile: Some(Profile::W8_BODY_KV_Q8),
        allow_research: true,
        keep_fp32,
        ..ModelRequest::default()
    };
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    assert_eq!(report.error, None);
    report.plan.unwrap().prefill.projection
}

/// A plan from headers alone takes the FP32 projection kernel of a body
/// with a kept matrix, as the loaded model does, and only for a matrix of
/// the body.
#[test]
fn a_plan_without_a_load_follows_the_matrices_kept_in_fp32() {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint_stub(dir.path());
    let quantized = planned_projection(dir.path(), &[]);
    assert_ne!(quantized, PrefillProjection::GemmF32);
    for list in [&["*"][..], &["layers.3.feed_forward.w2.weight"], &["*.wo.weight"]] {
        assert_eq!(
            planned_projection(dir.path(), &patterns(list)),
            PrefillProjection::GemmF32,
            "{list:?}"
        );
    }
    for list in [&["output.weight"][..], &["layers.99.*"], &["layers.0.attention.sinks"]] {
        assert_eq!(planned_projection(dir.path(), &patterns(list)), quantized, "{list:?}");
    }
}

/// Whether the plan `doctor` makes without a load says the checkpoint is
/// quantized round-to-nearest.
fn planned_rtn(root: &Path, keep_fp32: &[String]) -> bool {
    let request = ModelRequest {
        model_dir: root,
        profile: Some(Profile::W8_BODY_KV_Q8),
        allow_research: true,
        keep_fp32,
        ..ModelRequest::default()
    };
    let report = doctor(&request, &RunnerConfig::default(), false, false).unwrap();
    match report.plan.unwrap().weights {
        WeightsSource::Checkpoint { rtn, .. } => rtn,
        WeightsSource::Packed { .. } => panic!("a checkpoint request planned a packed file"),
    }
}

/// An 8-bit profile without an overlay is round-to-nearest, unless every
/// body matrix stays in FP32; keeping only some leaves the rest rounded.
#[test]
fn a_plan_says_round_to_nearest_only_when_a_body_matrix_is_quantized() {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint_stub(dir.path());
    assert!(planned_rtn(dir.path(), &[]));
    for list in [&["layers.3.*"][..], &["*.wo.weight"], &["output.weight"]] {
        assert!(planned_rtn(dir.path(), &patterns(list)), "{list:?}");
    }
    for list in [&["*"][..], &["layers.*"], &["*.weight"]] {
        assert!(!planned_rtn(dir.path(), &patterns(list)), "{list:?}");
    }
}

/// The options belong to the checkpoint loader of 8- and 16-bit profiles
/// (and the reference): a kernel-ready file, 4-bit weights and unverified
/// weights refuse them, naming the flags.
#[test]
fn the_checkpoint_loader_options_are_refused_by_weights_that_cannot_take_them() {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint_stub(dir.path());
    let packed = dir.path().join("fast.safetensors");
    fabricate_packed(&packed, "w8-body-kv-q8");
    let keep = patterns(&["*"]);
    let refused = |request: ModelRequest<'_>| {
        let error = resolve_weights(&request).unwrap_err().to_string();
        assert!(error.starts_with("--keep-fp32 and --weights-bf16 apply to"), "{error}");
    };
    refused(ModelRequest {
        model_file: Some(&packed),
        allow_research: true,
        keep_fp32: &keep,
        ..ModelRequest::default()
    });
    refused(ModelRequest {
        model_file: Some(&packed),
        allow_research: true,
        weights_bf16: true,
        ..ModelRequest::default()
    });
    refused(ModelRequest {
        model_dir: dir.path(),
        profile: Some(Profile::W8_BODY_KV_Q8),
        allow_research: true,
        allow_unverified_weights: true,
        weights_bf16: true,
        ..ModelRequest::default()
    });
    for (keep_fp32, weights_bf16) in [(&keep[..], false), (&[][..], true), (&keep[..], true)] {
        let plan = resolve_weights(&ModelRequest {
            model_dir: dir.path(),
            profile: Some(Profile::W16_BODY_KV_Q16),
            allow_research: true,
            keep_fp32,
            weights_bf16,
            ..ModelRequest::default()
        })
        .unwrap();
        assert!(matches!(plan.source, WeightsSource::Checkpoint { .. }));
    }
}
