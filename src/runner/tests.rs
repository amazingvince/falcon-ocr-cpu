//! Unit tests for runner helpers, routing safety-net predicates, and gutter token merging.
use super::*;
use crate::preprocess::prepare_rgb;
use crate::router::{self, Route, RoutePolicy};
use routed::{GutterTileTokens, merge_gutter_tile_tokens, safety_net_rerun_options};

#[test]
fn argmax_handles_ties_and_rejects_nan() {
    assert_eq!(argmax(&[2., 3., 3.]).unwrap(), 1);
    assert!(argmax(&[f32::NAN]).is_err());
}

/// Timings on an attempt's own clock: `prep` and `prefill` to its first
/// token, `decode` after it.
fn own_clock(prep: f64, prefill: f64, decode: f64) -> Timings {
    Timings {
        preprocessing_ms: prep,
        prefill_ms: prefill,
        decode_ms: decode,
        time_to_first_token_ms: prep + prefill,
        total_ms: prep + prefill + decode,
        ..Timings::default()
    }
}

#[test]
fn a_rerun_counts_the_file_decoding_once_and_before_its_first_token() {
    // A first attempt after 30 s of file decoding: 2 s to its first token,
    // 5 s in all.
    let mut first = own_clock(500., 1500., 3000.);
    first.count_from_page_start(30_000., 30_000.);
    assert_eq!(first.image_decode_ms, 30_000.);
    assert_eq!(first.time_to_first_token_ms, 32_000.);
    assert_eq!(first.total_ms, 35_000.);
    // The safety net's rerun, on a clock of its own: its first token comes
    // 3 s after the decoding, and the page took both attempts' time.
    let mut rerun = own_clock(1000., 2000., 5000.);
    rerun.count_from_page_start(first.image_decode_ms, first.total_ms);
    assert_eq!(rerun.image_decode_ms, 30_000.);
    assert_eq!(rerun.time_to_first_token_ms, 33_000.);
    assert_eq!(rerun.total_ms, 43_000.);
    assert_eq!(
        (rerun.preprocessing_ms, rerun.prefill_ms, rerun.decode_ms),
        (1000., 2000., 5000.)
    );
}

#[test]
fn counting_stages_replaces_the_sums_then_counts_from_the_page_start() {
    // 1 s of preprocessing and 2 s of prefill, then 5 s of decode, after
    // 30 s of file decoding: the stage sum is replaced, not added to.
    let mut stages = own_clock(1000., 2000., 5000.);
    stages.time_to_first_token_ms = 1.;
    stages.total_ms = 1.;
    stages.count_stages(30_000., 30_000.);
    assert_eq!(stages.image_decode_ms, 30_000.);
    assert_eq!(stages.time_to_first_token_ms, 33_000.);
    assert_eq!(stages.total_ms, 38_000.);
    // It is `count_from_page_start` on the attempt's own stage sum: the
    // safety net's rerun adds the earlier attempt's total, not the decoding.
    let mut rerun = own_clock(1000., 2000., 5000.);
    rerun.count_stages(30_000., stages.total_ms);
    let mut expected = own_clock(1000., 2000., 5000.);
    expected.count_from_page_start(30_000., stages.total_ms);
    assert_eq!(rerun.time_to_first_token_ms, expected.time_to_first_token_ms);
    assert_eq!(rerun.total_ms, 8_000. + 38_000.);
    assert_eq!(rerun.total_ms, expected.total_ms);
}

#[test]
#[ignore = "requires packed W4 weights and smoke input PNG"]
fn results_report_the_decode_team_reclaimed_after_prefill() {
    let packed = std::path::Path::new("artifacts/packed");
    let model = Arc::new(Model::load_packed(packed.join("falcon-ocr-v1.5-int4-qat-g32.safetensors"), false).unwrap());
    let mut runner = Runner::new(
        model,
        packed,
        RunnerConfig {
            threads: 2,
            batch_size: 2,
            speculation: None,
            ..RunnerConfig::default()
        },
    )
    .unwrap();
    let mut tuner = crate::tune::Tuner::new(vec![1, 2], 0);
    tuner.limit(1);
    while tuner.chosen().is_none() {
        let index = tuner.current();
        tuner.record(index, if index == 0 { 10.0 } else { 5.0 }, 2);
    }
    assert_eq!((tuner.chosen(), tuner.unconstrained_best()), (Some(1), Some(2)));
    runner.decode = Decode::Auto(Box::new(AutoThreads {
        team: crate::team::Team::new(2).unwrap(),
        tuner: std::sync::Mutex::new(tuner),
    }));
    let image = "artifacts/reference/smoke-fp32/canonical-rgb.png";
    let options = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 4,
        ..GenerationOptions::default()
    };
    let mut results = 0;
    runner
        .recognize_files_streaming(&[image; 2], &options, |_, result| {
            let result = result.unwrap();
            assert_eq!(result.output_tokens, 4);
            assert_eq!(result.decode_threads, Some(2));
            results += 1;
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(results, 2);
}

#[test]
fn minimum_area_alignment_cannot_exceed_runtime_image_bound() {
    let options = GenerationOptions {
        min_dimension: 16,
        max_dimension: 32,
        max_new_tokens: 1,
        fit_budget: false,
        route: false,
        route_policy: RoutePolicy::Standard,
        crop_margins: None,
        prune_patches: None,
    };
    options.validate().unwrap();
    let prepared = prepare_rgb(&RgbImage::new(33, 49), 16, 32).unwrap();
    assert!(prepared.width > 32 || prepared.height > 32);
    let error = validate_prepared_bounds(&prepared, &options).unwrap_err().to_string();
    assert!(error.contains("minimum-area alignment conflicts"));
    assert!(error.contains("max_dimension=32"));
    assert!(
        validate_prepared_bounds(
            &prepared,
            &GenerationOptions {
                max_dimension: 128,
                ..options
            }
        )
        .is_ok()
    );
}

#[test]
fn results_report_a_crop_only_when_one_was_applied() {
    let record = serde_json::json!({
        "text": "", "token_ids": [11], "finish_reason": "eos", "width": 544, "height": 544,
        "input_tokens": 1173, "output_tokens": 1, "precision": "fp32", "backend": "avx2",
        "teacher_forced": false, "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0,
        "prefill_ms": 0.0, "decode_ms": 0.0, "total_ms": 0.0, "time_to_first_token_ms": 0.0}
    });
    // Records written before the field existed, and uncropped pages, carry no crop.
    let mut result: OcrResult = serde_json::from_value(record).unwrap();
    assert_eq!(result.crop, None);
    assert!(serde_json::to_value(&result).unwrap().get("crop").is_none());
    result.crop = Some(Crop {
        x: 126,
        y: 176,
        width: 548,
        height: 548,
        first_width: 800,
        first_height: 1000,
    });
    let value = serde_json::to_value(&result).unwrap();
    assert_eq!(
        value["crop"],
        serde_json::json!({"x": 126, "y": 176, "width": 548, "height": 548, "first_width": 800, "first_height": 1000})
    );
    assert_eq!(serde_json::from_value::<OcrResult>(value).unwrap().crop, result.crop);
}

#[test]
fn traces_and_teacher_scoring_refuse_the_margin_crop() {
    require_uncropped(&GenerationOptions::default(), "a tensor trace").unwrap();
    let cropped = GenerationOptions {
        crop_margins: Some(24),
        ..GenerationOptions::default()
    };
    let error = require_uncropped(&cropped, "teacher scoring").unwrap_err().to_string();
    assert!(
        error.starts_with("teacher scoring compares with the uncropped page"),
        "{error}"
    );
    assert!(error.contains("--crop-margins"), "{error}");
    let pruned = GenerationOptions {
        prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
        ..GenerationOptions::default()
    };
    let prune_err = require_uncropped(&pruned, "a tensor trace").unwrap_err().to_string();
    assert!(prune_err.contains("--prune-patches"), "{prune_err}");
}

#[test]
fn has_broken_structure_detects_unclosed_html_and_latex_tables() {
    assert!(!has_broken_structure("plain text without tables"));
    assert!(!has_broken_structure(
        "<table><tbody><tr><td>1</td></tr></tbody></table>"
    ));
    assert!(!has_broken_structure(
        "<table><tr><td><table><tr><td>nested</td></tr></table></td></tr></table>"
    ));
    assert!(!has_broken_structure("\\begin{tabular}{ll}a & b\\end{tabular}"));
    assert!(!has_broken_structure("\\begin{array}{cc}1 & 2\\end{array}"));

    assert!(has_broken_structure("<table><tr><td>truncated"));
    assert!(has_broken_structure("<table class=\"t\"><tbody><tr><td>1"));
    assert!(has_broken_structure("<table><tbody><tr><td>1</td></tr></table>"));
    assert!(has_broken_structure(
        "<table><tr><td><table><tr><td>1</td></tr></table>"
    ));
    assert!(has_broken_structure("\\begin{tabular}{ll}a & b"));
    assert!(has_broken_structure("\\begin{array}{cc}1 & 2"));
}

#[test]
fn needs_safety_net_rerun_checks_adaptive_structural_eos_and_small_length_caps() {
    let make_route = |max_dimension: u32, prune_patches: Option<crate::preprocess::BlankPatchPrune>| Route {
        max_dimension,
        score_768: 0.0,
        score_1024: 0.0,
        line_height_px: 12.0,
        statistics_ms: 0.0,
        prune_patches,
        safety_net: None,
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    };
    let adaptive = GenerationOptions {
        route: true,
        route_policy: RoutePolicy::Adaptive,
        ..GenerationOptions::default()
    };
    let standard = GenerationOptions {
        route: true,
        route_policy: RoutePolicy::Standard,
        ..GenerationOptions::default()
    };

    let r1024_safe = make_route(1024, Some(crate::preprocess::BlankPatchPrune::Safe));
    let r1280_safe = make_route(1280, Some(crate::preprocess::BlankPatchPrune::Safe));
    let r1536_safe = make_route(router::CAP, Some(crate::preprocess::BlankPatchPrune::Safe));
    let r1536_dense = make_route(router::CAP, None);

    let broken = "<table><tbody><tr><td>cut off";
    let closed = "<table><tbody><tr><td>ok</td></tr></tbody></table>";

    // Adaptive + Eos + eligible fallback + broken table triggers rerun.
    assert!(needs_safety_net_rerun(
        &r1024_safe,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        broken
    ));
    assert!(needs_safety_net_rerun(
        &r1280_safe,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        "\\begin{tabular}{ll}a & b"
    ));
    assert!(needs_safety_net_rerun(
        &r1536_safe,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        "\\begin{array}{cc}1"
    ));
    assert!(needs_safety_net_rerun(
        &r1536_dense,
        &adaptive,
        true,
        false,
        FinishReason::Eos,
        broken
    ));

    // Closed tables or already dense uncropped CAP do not rerun on Eos.
    assert!(!needs_safety_net_rerun(
        &r1024_safe,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        closed
    ));
    assert!(!needs_safety_net_rerun(
        &r1536_dense,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        broken
    ));

    // Standard route policy must never trigger structural Eos reruns.
    assert!(!needs_safety_net_rerun(
        &r1024_safe,
        &standard,
        false,
        false,
        FinishReason::Eos,
        broken
    ));
    assert!(!needs_safety_net_rerun(
        &make_route(768, None),
        &standard,
        true,
        false,
        FinishReason::Eos,
        broken
    ));

    // Existing Repetition / Length (>= 128) / LowConfidence behavior stays unchanged.
    assert!(needs_safety_net_rerun(
        &r1024_safe,
        &standard,
        false,
        false,
        FinishReason::Repetition,
        closed
    ));
    assert!(needs_safety_net_rerun(
        &r1280_safe,
        &adaptive,
        false,
        false,
        FinishReason::LowConfidence,
        closed
    ));
    assert!(!needs_safety_net_rerun(
        &r1536_dense,
        &adaptive,
        false,
        false,
        FinishReason::Length,
        closed
    ));

    // Small intentional max_new_tokens (< 128) does NOT trigger Length safety-net reruns
    // unless `budget_clamped` is true; Repetition and LowConfidence still trigger.
    let small_cap = GenerationOptions {
        max_new_tokens: 24,
        ..adaptive.clone()
    };
    assert!(!needs_safety_net_rerun(
        &r1024_safe,
        &small_cap,
        true,
        false,
        FinishReason::Length,
        closed
    ));
    assert!(needs_safety_net_rerun(
        &r1024_safe,
        &small_cap,
        true,
        true,
        FinishReason::Length,
        closed
    ));
    assert!(needs_safety_net_rerun(
        &r1024_safe,
        &small_cap,
        true,
        false,
        FinishReason::LowConfidence,
        closed
    ));

    // Standard safety-net fallback clears `prune_patches` so 1536 + safe reruns densely.
    let std_pruned = GenerationOptions {
        prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
        crop_margins: Some(24),
        ..standard.clone()
    };
    let std_rerun = safety_net_rerun_options(&std_pruned);
    assert_eq!(std_rerun.max_dimension, router::CAP);
    assert_eq!(std_rerun.prune_patches, None);
    assert_eq!(std_rerun.crop_margins, Some(24));

    // Optical premature-EOS coverage guard triggers adaptive safety net when
    // non-whitespace character count falls below `expected_min_chars`.
    let mut dense_newspaper = r1280_safe;
    dense_newspaper.expected_min_chars = Some(4000);
    dense_newspaper.multicol_tile = true;
    assert!(needs_safety_net_rerun(
        &dense_newspaper,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        "Only column one read before early EOS."
    ));
    let full_cols = "a".repeat(4200);
    assert!(!needs_safety_net_rerun(
        &dense_newspaper,
        &adaptive,
        false,
        false,
        FinishReason::Eos,
        &full_cols
    ));

    // A dense multi-column page is kept for tiles only. A rejected
    // rescue must leave the ordinary repetition window intact.
    let mut multicol_cap = make_route(router::CAP, None);
    multicol_cap.multicol_tile = true;
    // Its loops still go to the gutter rescue rather than an identical rerun.
    assert!(!needs_safety_net_rerun(
        &multicol_cap,
        &adaptive,
        false,
        false,
        FinishReason::Repetition,
        closed
    ));

    let mode = |route: &Route, kept, cropped| {
        let capped = if kept { Some(RgbImage::new(1, 1)) } else { None };
        RoutedStop::for_page(&adaptive, Some(&(route.clone(), capped)), cropped)
    };
    assert_eq!(mode(&multicol_cap, true, false), RoutedStop::Probe);
    assert_eq!(mode(&multicol_cap, true, true), RoutedStop::Retry);
    assert_eq!(mode(&r1024_safe, false, false), RoutedStop::Probe);
    assert_eq!(mode(&r1024_safe, true, false), RoutedStop::Retry);
    let mut rerun = multicol_cap;
    rerun.safety_net = Some(crate::router::RoutedAttempt {
        max_dimension: router::CAP,
        finish_reason: FinishReason::LowConfidence,
        output_tokens: 64,
        total_ms: 1.0,
    });
    assert_eq!(mode(&rerun, true, true), RoutedStop::Off);
}

#[test]
fn merge_gutter_tile_tokens_strips_interior_stops_splices_separators_and_keeps_one_final_stop() {
    let stops = [11_u32, 263_u32];
    let sep = [198_u32, 198_u32];
    let tiles = [
        GutterTileTokens {
            non_empty: true,
            token_ids: &[198, 400, 401, 198, 11],
        },
        GutterTileTokens {
            non_empty: false,
            token_ids: &[11],
        },
        GutterTileTokens {
            non_empty: true,
            token_ids: &[500, 501, 263],
        },
    ];
    let merged_eos = merge_gutter_tile_tokens(&tiles, &stops, &sep, true, |t| t == 198);
    assert_eq!(merged_eos, vec![400, 401, 198, 198, 500, 501, 263]);
    assert!(
        merged_eos[..merged_eos.len() - 1].iter().all(|t| !stops.contains(t)),
        "merged EOS stream must contain zero interior stop tokens"
    );

    // Non-EOS merge (e.g. FinishReason::Length) omits the trailing stop token completely.
    let merged_len = merge_gutter_tile_tokens(&tiles, &stops, &sep, false, |t| t == 198);
    assert_eq!(merged_len, vec![400, 401, 198, 198, 500, 501]);
    assert!(merged_len.iter().all(|t| !stops.contains(t)));
}

/// A fast reread whose multi-column rescue fails is still the fast reread:
/// rung 2 falls back on it and counts its time, instead of losing it.
#[test]
fn a_failed_multicol_rescue_keeps_the_fast_reread() {
    let fast: OcrResult = serde_json::from_value(serde_json::json!({
        "text": "fast", "token_ids": [11], "finish_reason": "repetition", "width": 64, "height": 64,
        "input_tokens": 16, "output_tokens": 1, "precision": "w8-body-kv-q8", "backend": "avx2",
        "mode": "fast", "teacher_forced": false,
        "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0, "prefill_ms": 0.0,
                    "decode_ms": 0.0, "total_ms": 7.0, "time_to_first_token_ms": 0.0}
    }))
    .unwrap();
    let path = std::path::PathBuf::from("page.png");

    let kept = routed::rescue_or_keep(fast.clone(), &path, |_| anyhow::bail!("decode the page for tiling"));
    assert_eq!((kept.text.as_str(), kept.timings.total_ms), ("fast", 7.0));
    assert_eq!(kept.finish_reason, FinishReason::Repetition);

    let rescued = routed::rescue_or_keep(fast, &path, |mut attempt| {
        attempt.text = "rescued".to_owned();
        Ok(attempt)
    });
    assert_eq!(rescued.text, "rescued");
}
