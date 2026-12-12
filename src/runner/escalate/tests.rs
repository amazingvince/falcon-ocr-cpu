//! Unit tests for single- and two-rung escalation, `rerun_options`, and `Eos` monotonicity.
use super::*;
use crate::router::{Route, RoutePolicy, RoutedAttempt};

/// A result as `mode` would report it, ending with `finish_reason`.
fn result(mode: Option<Mode>, finish_reason: FinishReason, total_ms: f64) -> OcrResult {
    serde_json::from_value(serde_json::json!({
        "text": "x", "token_ids": [7, 7], "finish_reason": finish_reason, "width": 64, "height": 32,
        "input_tokens": 20, "output_tokens": 2, "precision": "w8-body-kv-q8", "backend": "avx2",
        "mode": mode, "teacher_forced": false,
        "timings": {"image_decode_ms": 1.0, "preprocessing_ms": 2.0, "prefill_ms": 3.0, "decode_ms": 4.0,
                    "total_ms": total_ms, "time_to_first_token_ms": 6.0}
    }))
    .unwrap()
}

fn route(max_dimension: u32, safety_net: bool) -> Route {
    Route {
        max_dimension,
        score_768: 0.5,
        score_1024: 0.5,
        line_height_px: 12.0,
        statistics_ms: 12.0,
        prune_patches: None,
        safety_net: safety_net.then_some(RoutedAttempt {
            max_dimension,
            finish_reason: FinishReason::Length,
            output_tokens: 9,
            total_ms: 5.0,
        }),
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    }
}

#[test]
fn only_fast_or_w4_repetition_stops_escalate() {
    use FinishReason::*;
    for (mode, reason, expected) in [
        (Some(Mode::Fast), Repetition, true),
        (Some(Mode::W4), Repetition, true),
        (Some(Mode::Fast), Length, false),
        (Some(Mode::W4), Length, false),
        (Some(Mode::Fast), Eos, false),
        (Some(Mode::W4), Eos, false),
        (Some(Mode::NearExact), Repetition, false),
        (Some(Mode::Exact), Repetition, false),
        (None, Repetition, false),
    ] {
        assert_eq!(
            needs_escalation(&result(mode, reason, 1.0)),
            expected,
            "{mode:?} {reason:?}"
        );
    }
}

#[test]
fn w4_escalation_always_rereads_full_dense_cap_and_preserves_explicit_crop() {
    let options = GenerationOptions {
        route: true,
        crop_margins: Some(24),
        prune_patches: Some(crate::preprocess::BlankPatchPrune::Aggressive),
        ..GenerationOptions::default()
    };
    let mut w4 = result(Some(Mode::W4), FinishReason::Repetition, 1.0);
    w4.route = Some(route(1024, false));
    let rerun = rerun_options(&options, &w4);
    assert!(!rerun.route);
    assert_eq!(rerun.max_dimension, crate::router::CAP);
    assert_eq!(rerun.route_policy, RoutePolicy::Standard);
    assert_eq!(rerun.crop_margins, Some(24));
    assert_eq!(rerun.prune_patches, None);

    let uncropped = GenerationOptions {
        crop_margins: None,
        ..options
    };
    assert_eq!(rerun_options(&uncropped, &w4).crop_margins, None);
}

#[test]
fn a_routed_page_is_reread_at_its_final_size_without_routing() {
    let options = GenerationOptions {
        route: true,
        ..GenerationOptions::default()
    };
    let mut fast = result(Some(Mode::Fast), FinishReason::Repetition, 1.0);
    assert_eq!(rerun_options(&options, &fast).route, options.route);
    fast.route = Some(route(768, false));
    let rerun = rerun_options(&options, &fast);
    assert!(!rerun.route && rerun.max_dimension == 768);
    // The safety net reran the page at the cap: that is the final size.
    fast.route = Some(route(768, true));
    let rerun = rerun_options(&options, &fast);
    assert!(!rerun.route && rerun.max_dimension == crate::router::CAP);
    // Under RoutePolicy::Adaptive, the safety net already dropped crop_margins,
    // so escalation preserves uncropped CAP rather than re-cropping.
    let adaptive_opts = GenerationOptions {
        route: true,
        route_policy: RoutePolicy::Adaptive,
        crop_margins: Some(24),
        ..GenerationOptions::default()
    };
    let adaptive_rerun = rerun_options(&adaptive_opts, &fast);
    assert_eq!(adaptive_rerun.crop_margins, None);
    assert_eq!(adaptive_rerun.max_dimension, crate::router::CAP);
}

#[test]
fn the_rerun_records_the_fast_attempt_and_keeps_the_route() {
    let mut fast = result(Some(Mode::Fast), FinishReason::Repetition, 100.0);
    fast.route = Some(route(1024, false));
    let rerun = result(Some(Mode::NearExact), FinishReason::Eos, 250.0);
    let merged = escalated(fast.clone(), rerun);
    assert_eq!(
        merged.escalated_from,
        Some(EscalatedAttempt {
            mode: Some(Mode::Fast),
            finish_reason: FinishReason::Repetition,
            output_tokens: 2,
            total_ms: 100.0,
            precision: Some("w8-body-kv-q8".to_owned()),
            weights_sha256: None,
            packed_tensors_sha256: None,
            overlay_sha256: None,
            prefill: None,
            routed_margin_floor: None,
            strict_digits: None,
            fast_available: None,
        })
    );
    assert_eq!(
        (merged.mode, merged.finish_reason),
        (Some(Mode::NearExact), FinishReason::Eos)
    );
    assert_eq!(merged.timings.total_ms, 350.0);
    assert_eq!(merged.route, fast.route);
    let json = serde_json::to_value(&merged).unwrap();
    assert_eq!(json["escalated_from"]["mode"], "fast");
    assert_eq!(json["escalated_from"]["finish_reason"], "repetition");
    assert!(serde_json::to_value(&fast).unwrap().get("escalated_from").is_none());
}

#[test]
fn a_failed_escalation_keeps_the_fast_result_and_loads_only_once() {
    let mut loads = 0;
    let mut escalation = Escalation::new(|| {
        loads += 1;
        bail!("no near-exact model here")
    });
    let options = GenerationOptions::default();
    let page = Path::new("page.png");
    let eos = result(Some(Mode::Fast), FinishReason::Eos, 1.0);
    let passed = escalation.escalate(page, &options, eos.clone());
    assert_eq!((&passed.token_ids, &passed.escalation_error), (&eos.token_ids, &None));
    let looping = result(Some(Mode::Fast), FinishReason::Repetition, 7.0);
    for attempt in [
        "load the near-exact model: no near-exact model here",
        "did not load: no near-exact model here",
    ] {
        let kept = escalation.escalate(page, &options, looping.clone());
        assert_eq!(kept.token_ids, looping.token_ids);
        assert_eq!(
            (kept.mode, kept.finish_reason),
            (Some(Mode::Fast), FinishReason::Repetition)
        );
        assert_eq!((kept.escalated_from, kept.timings.total_ms), (None, 7.0));
        let error = kept.escalation_error.unwrap();
        assert!(error.contains(attempt), "{error}");
    }
    drop(escalation);
    assert_eq!(loads, 1);
    let mut kept = looping;
    kept.escalation_error = Some("the near-exact model did not load: gone".to_owned());
    assert_eq!(
        serde_json::to_value(&kept).unwrap()["escalation_error"],
        "the near-exact model did not load: gone"
    );
    assert!(serde_json::to_value(&eos).unwrap().get("escalation_error").is_none());
}

/// Build a `W4` repetition-stop result with a realistic `plan` and `route`.
fn w4_loop_result(total_ms: f64) -> OcrResult {
    let mut r = result(Some(Mode::W4), FinishReason::Repetition, total_ms);
    r.precision = "w4-body-kv-q4r".to_owned();
    r.route = Some(route(1024, false));
    let facts = crate::auto::ModelFacts {
        source: crate::WeightsSource::Packed {
            path: "model/falcon-ocr-v1.5-int4-qat-g32.safetensors".into(),
        },
        profile: crate::quant::Profile::new(crate::quant::Weights::Int4, crate::quant::Kv::Q4Rot),
        config: serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap(),
        body_bits: Some(4),
        qat_overlay: None,
        weights_sha256: Some(crate::config::WEIGHTS_SHA256.to_owned()),
        packed_tensors_sha256: None,
        overlay_sha256: Some("w4overlay123".to_owned()),
        unverified_weights: false,
        exception_bytes: 0,
        i16_misfit: false,
        output_bf16: false,
    };
    r.plan = Some(crate::auto::Resolved::new(
        crate::auto::HostInfo::detect(),
        &crate::config::RunnerConfig::default(),
        &facts,
        Path::new("model"),
    ));
    r
}

#[test]
fn w4_escalation_resolved_by_fast_does_not_load_near_exact() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let options = GenerationOptions {
        route: true,
        crop_margins: Some(24),
        prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
        ..GenerationOptions::default()
    };
    let page = Path::new("page.png");
    let primary = w4_loop_result(120.0);
    let expected_prefill = primary.plan.as_ref().unwrap().prefill;
    let expected_route = primary.route.clone();

    let out = ladder.escalate_with(page, &options, primary, |runner, _path, opts| {
        assert_eq!(*runner, "fast-runner");
        assert!(!opts.route);
        assert_eq!(opts.max_dimension, crate::router::CAP);
        assert_eq!(opts.crop_margins, Some(24));
        assert_eq!(opts.prune_patches, None);
        Ok(result(Some(Mode::Fast), FinishReason::Eos, 200.0))
    });

    assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
    assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
    assert_eq!(out.timings.total_ms, 320.0);
    assert_eq!(out.route, expected_route);
    assert_eq!(out.escalation_error, None);
    let from = out.escalated_from.expect("must record primary W4 attempt");
    assert_eq!(from.mode, Some(Mode::W4));
    assert_eq!(from.precision.as_deref(), Some("w4-body-kv-q4r"));
    assert_eq!(from.overlay_sha256.as_deref(), Some("w4overlay123"));
    assert_eq!(from.prefill, Some(expected_prefill));
    assert_eq!(from.total_ms, 120.0);

    // Second W4 repetition page reuses the already-loaded fast runner.
    let out2 = ladder.escalate_with(page, &options, w4_loop_result(80.0), |runner, _, _| {
        assert_eq!(*runner, "fast-runner");
        Ok(result(Some(Mode::Fast), FinishReason::Eos, 150.0))
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
    assert_eq!(out2.timings.total_ms, 230.0);
}

#[test]
fn w4_escalation_fast_repetition_escalates_to_near_exact_and_sums_timings() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let options = GenerationOptions {
        route: true,
        ..GenerationOptions::default()
    };
    let page = Path::new("hard.png");
    let primary = w4_loop_result(100.0);
    let expected_prefill = primary.plan.as_ref().unwrap().prefill;
    let expected_route = primary.route.clone();

    let out = ladder.escalate_with(page, &options, primary, |runner, _path, opts| {
        assert_eq!(opts.max_dimension, crate::router::CAP);
        match *runner {
            "fast-runner" => Ok(result(Some(Mode::Fast), FinishReason::Repetition, 210.0)),
            "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Eos, 400.0)),
            other => unreachable!("unexpected runner {other}"),
        }
    });

    assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
    assert_eq!(
        (out.mode, out.finish_reason),
        (Some(Mode::NearExact), FinishReason::Eos)
    );
    assert_eq!(out.timings.total_ms, 710.0);
    assert_eq!(out.route, expected_route);
    assert_eq!(out.escalation_error, None);
    let from = out.escalated_from.expect("must record original W4 attempt");
    assert_eq!(from.mode, Some(Mode::W4));
    assert_eq!(from.precision.as_deref(), Some("w4-body-kv-q4r"));
    assert_eq!(from.overlay_sha256.as_deref(), Some("w4overlay123"));
    assert_eq!(from.prefill, Some(expected_prefill));
    assert_eq!(from.total_ms, 100.0);

    // When Rung 2 fails to load after Fast hits Repetition on a Repetition primary,
    // keep Fast's result with escalation_error.
    let mut ladder_near_fails = EscalationLadder::with_fast(
        || Ok("fast-runner"),
        || -> Result<&'static str> { bail!("near-exact missing") },
    );
    let kept = ladder_near_fails.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| {
        assert_eq!(*runner, "fast-runner");
        Ok(result(Some(Mode::Fast), FinishReason::Repetition, 210.0))
    });
    assert_eq!(
        (kept.mode, kept.finish_reason),
        (Some(Mode::Fast), FinishReason::Repetition)
    );
    assert_eq!(kept.timings.total_ms, 310.0);
    assert_eq!(kept.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
    assert!(kept.escalation_error.as_deref().unwrap().contains("near-exact missing"));
}

#[test]
fn w4_escalation_fast_load_failure_falls_through_to_near_exact() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || -> Result<&'static str> {
            fast_loads.set(fast_loads.get() + 1);
            bail!("no fast model here")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let options = GenerationOptions::default();
    let page = Path::new("fallback.png");

    for _ in 0..2 {
        let out = ladder.escalate_with(page, &options, w4_loop_result(90.0), |runner, _, _| {
            assert_eq!(*runner, "near-runner");
            Ok(result(Some(Mode::NearExact), FinishReason::Eos, 300.0))
        });
        assert_eq!(
            (out.mode, out.finish_reason),
            (Some(Mode::NearExact), FinishReason::Eos)
        );
        assert_eq!(out.timings.total_ms, 390.0);
        assert_eq!(out.escalation_error, None);
        assert_eq!(out.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
    }
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
}

#[test]
fn fast_clean_eos_stays_at_rung1_without_loading_near_exact() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let mut primary = w4_loop_result(110.0);
    primary.text = (0..100)
        .map(|i| format!("line-{i:03}: abcdefghijklmnopqrstuvwxyz"))
        .collect::<Vec<_>>()
        .join("\n");
    let options = GenerationOptions::default();
    let page = Path::new("clean_table.png");
    let out = ladder.escalate_with(page, &options, primary, |runner, _, _| {
        assert_eq!(*runner, "fast-runner");
        let mut r = result(Some(Mode::Fast), FinishReason::Eos, 200.0);
        r.output_tokens = 900;
        r.text = format!(
            "<table><tbody><tr><td>ok</td></tr></tbody></table>\n{}",
            (0..95)
                .map(|i| format!("line-{i:03}: abcdefghijklmnopqrstuvwxyz"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        Ok(r)
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
    assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
}

#[test]
fn fast_eos_with_unclosed_html_or_latex_table_promotes_to_rung2() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let options = GenerationOptions::default();
    let page = Path::new("unclosed_table.png");

    // Unclosed <table> promotes to Rung 2.
    let out_table = ladder.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 180.0);
            r.text = "<table><tbody><tr><td>cell</td></tr></tbody>".to_owned();
            Ok(r)
        }
        "near-runner" => {
            let mut r = result(Some(Mode::NearExact), FinishReason::Eos, 350.0);
            r.text = "<table><tbody><tr><td>cell</td></tr></tbody></table>".to_owned();
            Ok(r)
        }
        other => unreachable!("unexpected runner {other}"),
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
    assert_eq!(out_table.mode, Some(Mode::NearExact));
    assert_eq!(out_table.timings.total_ms, 630.0);

    // Closed <table> with unclosed <tbody> also promotes to Rung 2.
    let out_tbody = ladder.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 150.0);
            r.text = "<table><tbody><tr><td>cell</td></tr></table>".to_owned();
            Ok(r)
        }
        "near-runner" => {
            let mut r = result(Some(Mode::NearExact), FinishReason::Eos, 320.0);
            r.text = "<table><tbody><tr><td>cell</td></tr></tbody></table>".to_owned();
            Ok(r)
        }
        other => unreachable!("unexpected runner {other}"),
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
    assert_eq!(out_tbody.mode, Some(Mode::NearExact));

    // Unclosed LaTeX \begin{tabular} also promotes to Rung 2 via shared `has_broken_structure`.
    let out_latex = ladder.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 140.0);
            r.text = "\\begin{tabular}{ll}a & b".to_owned();
            Ok(r)
        }
        "near-runner" => {
            let mut r = result(Some(Mode::NearExact), FinishReason::Eos, 310.0);
            r.text = "\\begin{tabular}{ll}a & b\\end{tabular}".to_owned();
            Ok(r)
        }
        other => unreachable!("unexpected runner {other}"),
    });
    assert_eq!(out_latex.mode, Some(Mode::NearExact));
}

#[test]
fn fast_severe_premature_eos_truncation_promotes_to_rung2() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    );
    let mut primary = w4_loop_result(120.0);
    let mut lines: Vec<String> = (0..100).map(|i| format!("row{i:03}abcdefghij0123456789")).collect();
    for _ in 0..150 {
        lines.push("loop_row_repeated_forever".to_owned());
    }
    primary.text = lines.join("\n");
    let options = GenerationOptions::default();
    let page = Path::new("truncated_giant.png");
    let out = ladder.escalate_with(page, &options, primary, |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 190.0);
            r.output_tokens = 128;
            r.text = (0..20)
                .map(|i| format!("short{i:02}abcdefghijklm"))
                .collect::<Vec<_>>()
                .join("\n");
            Ok(r)
        }
        "near-runner" => {
            let mut r = result(Some(Mode::NearExact), FinishReason::Eos, 410.0);
            r.text = (0..100)
                .map(|i| format!("row{i:03}abcdefghij0123456789"))
                .collect::<Vec<_>>()
                .join("\n");
            Ok(r)
        }
        other => unreachable!("unexpected runner {other}"),
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
    assert_eq!(out.mode, Some(Mode::NearExact));
    assert_eq!(out.timings.total_ms, 720.0);
}

#[test]
fn strict_digits_escalates_w4_low_margin_table_to_rung1_fast_only() {
    let fast_loads = std::cell::Cell::new(0usize);
    let near_loads = std::cell::Cell::new(0usize);
    let mut ladder = EscalationLadder::with_fast(
        || {
            fast_loads.set(fast_loads.get() + 1);
            Ok("fast-runner")
        },
        || {
            near_loads.set(near_loads.get() + 1);
            Ok("near-runner")
        },
    )
    .with_strict_digits(Some(6));

    let options = GenerationOptions {
        route: true,
        ..GenerationOptions::default()
    };
    let page = Path::new("ledger.png");

    let mut table_low_margin = w4_loop_result(95.0);
    table_low_margin.finish_reason = FinishReason::Eos;
    table_low_margin.text = "<table><tbody><tr><td>1,234.56</td></tr></tbody></table>".to_owned();
    table_low_margin.low_margin_digits = Some(6);
    assert!(!needs_escalation(&table_low_margin));
    assert!(needs_escalation_with_tuning(&table_low_margin, Some(6)));
    let expected_route = table_low_margin.route.clone();

    let out = ladder.escalate_with(page, &options, table_low_margin, |runner, _, opts| {
        assert_eq!(*runner, "fast-runner");
        assert_eq!(opts.max_dimension, crate::router::CAP);
        let mut r = result(Some(Mode::Fast), FinishReason::Eos, 180.0);
        r.text = "<table><tbody><tr><td>1,234.56</td></tr></tbody></table>".to_owned();
        Ok(r)
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
    assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
    assert_eq!(out.timings.total_ms, 275.0);
    assert_eq!(out.route, expected_route);
    assert_eq!(out.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
    assert_eq!(
        out.escalated_from.as_ref().map(|f| f.finish_reason),
        Some(FinishReason::Eos)
    );

    // Numeric-heavy non-HTML page (`output_tokens >= 96 && digit_count >= 24`) also escalates.
    let mut dense_numeric = w4_loop_result(90.0);
    dense_numeric.finish_reason = FinishReason::Eos;
    dense_numeric.output_tokens = 96;
    dense_numeric.text = "20240101 20240202 20240303 20240404".to_owned();
    dense_numeric.low_margin_digits = Some(7);
    let out_numeric = ladder.escalate_with(page, &options, dense_numeric, |runner, _, _| {
        assert_eq!(*runner, "fast-runner");
        let mut r = result(Some(Mode::Fast), FinishReason::Eos, 160.0);
        r.text = "20240101 20240202 20240303 20240404".to_owned();
        Ok(r)
    });
    assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
    assert_eq!(out_numeric.mode, Some(Mode::Fast));

    // Prose with low-margin digits and `< 24` digits does NOT escalate.
    let mut prose = w4_loop_result(80.0);
    prose.finish_reason = FinishReason::Eos;
    prose.output_tokens = 120;
    prose.text = "Chapter 12: plain narrative prose without tables.".to_owned();
    prose.low_margin_digits = Some(10);
    let out_prose = ladder.escalate_with(page, &options, prose, |_, _, _| {
        panic!("prose must not escalate");
    });
    assert_eq!(out_prose.mode, Some(Mode::W4));
    assert!(out_prose.escalated_from.is_none());

    // High-margin table (`low_margin_digits < 6` or `None`) does NOT escalate.
    let mut high_margin_table = w4_loop_result(85.0);
    high_margin_table.finish_reason = FinishReason::Eos;
    high_margin_table.text = "<table><tr><td>99.95</td></tr></table>".to_owned();
    high_margin_table.low_margin_digits = Some(5);
    let out_high = ladder.escalate_with(page, &options, high_margin_table, |_, _, _| {
        panic!("high-margin table must not escalate");
    });
    assert_eq!(out_high.mode, Some(Mode::W4));
    assert!(out_high.escalated_from.is_none());

    // Fast-mode `Eos` tables and `strict-digits=0` / `None` never escalate.
    let mut fast_table = result(Some(Mode::Fast), FinishReason::Eos, 100.0);
    fast_table.text = "<table><tr><td>123</td></tr></table>".to_owned();
    fast_table.low_margin_digits = Some(12);
    assert!(!needs_escalation_with_tuning(&fast_table, Some(6)));

    let mut w4_table = w4_loop_result(85.0);
    w4_table.finish_reason = FinishReason::Eos;
    w4_table.text = "<table><tr><td>123</td></tr></table>".to_owned();
    w4_table.low_margin_digits = Some(12);
    assert!(!needs_escalation_with_tuning(&w4_table, None));
    assert!(!needs_escalation_with_tuning(&w4_table, Some(0)));
}

#[test]
fn w4_adaptive_escalation_preserves_bezel_crop_until_safety_net_drops_it() {
    let adaptive_opts = GenerationOptions {
        route: true,
        route_policy: RoutePolicy::Adaptive,
        crop_margins: Some(24),
        prune_patches: Some(crate::preprocess::BlankPatchPrune::Aggressive),
        ..GenerationOptions::default()
    };
    let w4 = w4_loop_result(100.0);
    let rerun = rerun_options(&adaptive_opts, &w4);
    assert!(!rerun.route);
    assert_eq!(rerun.max_dimension, crate::router::CAP);
    assert_eq!(rerun.route_policy, RoutePolicy::Adaptive);
    assert_eq!(rerun.crop_margins, Some(24));
    assert_eq!(rerun.prune_patches, None);

    // Once `safety_net` already fell back to uncropped CAP, escalation also drops `crop_margins`.
    let mut w4_after_sn = w4;
    w4_after_sn.route = Some(route(1024, true));
    let rerun_sn = rerun_options(&adaptive_opts, &w4_after_sn);
    assert_eq!(rerun_sn.crop_margins, None);
    assert_eq!(rerun_sn.route_policy, RoutePolicy::Adaptive);
}

#[test]
fn eos_monotonicity_protects_primary_and_rung1_from_loops_and_severe_truncation() {
    let mut ladder =
        EscalationLadder::with_fast(|| Ok("fast-runner"), || Ok("near-runner")).with_strict_digits(Some(6));
    let options = GenerationOptions::default();
    let page = Path::new("three_col.png");

    // 1. Primary W4 `Eos` (e.g. 3-column gutter-rescued table with 3,000 chars) escalated
    //    via `strict_digits`, where both `Fast` and `NearExact` truncate to 1 column (900 chars)
    //    or hit `Repetition`: must keep the 3,000-char `Eos` primary!
    let mut primary_eos = w4_loop_result(100.0);
    primary_eos.finish_reason = FinishReason::Eos;
    primary_eos.text = format!("<table><tr><td>{}</td></tr></table>", "1".repeat(3000));
    primary_eos.low_margin_digits = Some(8);
    primary_eos.route.as_mut().unwrap().gutter_rescued = true;

    let kept_over_trunc = ladder.escalate_with(page, &options, primary_eos.clone(), |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 150.0);
            r.text = "1".repeat(900);
            Ok(r)
        }
        "near-runner" => {
            let mut r = result(Some(Mode::NearExact), FinishReason::Eos, 250.0);
            r.text = "1".repeat(950);
            Ok(r)
        }
        other => unreachable!("{other}"),
    });
    assert_eq!(kept_over_trunc.mode, Some(Mode::W4));
    assert_eq!(kept_over_trunc.finish_reason, FinishReason::Eos);
    assert_eq!(kept_over_trunc.escalated_from, None);
    assert!(kept_over_trunc.route.as_ref().unwrap().gutter_rescued);
    assert_eq!(kept_over_trunc.timings.total_ms, 500.0);

    let kept_over_loop = ladder.escalate_with(page, &options, primary_eos, |runner, _, _| match *runner {
        "fast-runner" => Ok(result(Some(Mode::Fast), FinishReason::Repetition, 120.0)),
        "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Repetition, 200.0)),
        other => unreachable!("{other}"),
    });
    assert_eq!(kept_over_loop.mode, Some(Mode::W4));
    assert_eq!(kept_over_loop.finish_reason, FinishReason::Eos);
    assert_eq!(kept_over_loop.timings.total_ms, 420.0);

    // 2. Primary W4 `Repetition` -> Rung 1 `Fast` reaches `Eos` (with unclosed table so it tries Rung 2)
    //    -> Rung 2 `NearExact` hits `Repetition`: must keep Rung 1 `Eos` rather than Rung 2 `Repetition`!
    let kept_r1 = ladder.escalate_with(page, &options, w4_loop_result(80.0), |runner, _, _| match *runner {
        "fast-runner" => {
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 140.0);
            r.text = format!("<table><tr><td>{}", "a".repeat(1200));
            Ok(r)
        }
        "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Repetition, 300.0)),
        other => unreachable!("{other}"),
    });
    assert_eq!(kept_r1.mode, Some(Mode::Fast));
    assert_eq!(kept_r1.finish_reason, FinishReason::Eos);
    assert_eq!(kept_r1.timings.total_ms, 520.0);
}

#[test]
fn strict_digits_escalates_low_margin_formula_and_table_drift() {
    let mut formula = w4_loop_result(90.0);
    formula.finish_reason = FinishReason::Eos;
    formula.text = "$$\\frac{a}{b} = 1.23$$".to_owned();
    formula.low_margin_digits = Some(8);
    formula.route.as_mut().unwrap().margin64 = Some(6.56);
    assert!(needs_escalation_with_tuning(&formula, Some(10)));

    let mut low_margin_table = w4_loop_result(90.0);
    low_margin_table.finish_reason = FinishReason::Eos;
    low_margin_table.text = "<table><tr><td>42.5</td></tr></table>".to_owned();
    low_margin_table.low_margin_digits = Some(8);
    low_margin_table.route.as_mut().unwrap().margin64 = Some(3.73);
    assert!(needs_escalation_with_tuning(&low_margin_table, Some(10)));

    let mut clean_table = low_margin_table.clone();
    clean_table.route.as_mut().unwrap().margin64 = Some(9.2);
    assert!(!needs_escalation_with_tuning(&clean_table, Some(10)));

    let mut prose = formula;
    prose.text = "Plain narrative text with 2024 date.".to_owned();
    assert!(!needs_escalation_with_tuning(&prose, Some(10)));

    let mut truncated_newspaper = w4_loop_result(95.0);
    truncated_newspaper.finish_reason = FinishReason::Eos;
    truncated_newspaper.text = "Column 1 only".to_owned();
    truncated_newspaper.route.as_mut().unwrap().expected_min_chars = Some(5000);
    assert!(needs_escalation_with_tuning(&truncated_newspaper, Some(10)));
    let mut fast_still_short = result(Some(Mode::Fast), FinishReason::Eos, 120.0);
    fast_still_short.text = "Still only column 1".to_owned();
    assert!(needs_rung2_for_attempt(&truncated_newspaper, &fast_still_short));
    let mut fast_recovered = fast_still_short;
    fast_recovered.text = "x".repeat(5200);
    assert!(!needs_rung2_for_attempt(&truncated_newspaper, &fast_recovered));
}

#[test]
fn escalation_ladder_forwards_strongest_prior_transcript_to_each_rung() {
    let options = GenerationOptions::default();
    let page = Path::new("page.png");

    let mut primary = w4_loop_result(100.0);
    primary.token_ids = vec![1, 2, 3, 4, 4, 4];
    let mut seen = Vec::new();
    let mut ladder = EscalationLadder::with_fast(|| Ok("fast"), || Ok("near"));
    let _ = ladder.escalate_with_prior(page, &options, primary.clone(), |runner, _, _, prior| {
        seen.push((*runner, prior.token_ids.to_vec(), prior.trim_repetition));
        if *runner == "fast" {
            let mut fast = result(Some(Mode::Fast), FinishReason::Eos, 120.0);
            fast.text = "<table><tr><td>unclosed".to_owned();
            fast.token_ids = vec![1, 2, 3, 5, 6];
            Ok(fast)
        } else {
            Ok(result(Some(Mode::NearExact), FinishReason::Eos, 150.0))
        }
    });
    assert_eq!(
        seen,
        vec![
            ("fast", vec![1, 2, 3, 4, 4, 4], true),
            ("near", vec![1, 2, 3, 5, 6], false),
        ]
    );

    seen.clear();
    let mut ladder_r1_err = EscalationLadder::with_fast(|| Ok("fast"), || Ok("near"));
    let _ = ladder_r1_err.escalate_with_prior(page, &options, primary, |runner, _, _, prior| {
        seen.push((*runner, prior.token_ids.to_vec(), prior.trim_repetition));
        if *runner == "fast" {
            bail!("fast boom")
        }
        Ok(result(Some(Mode::NearExact), FinishReason::Eos, 150.0))
    });
    assert_eq!(
        seen,
        vec![
            ("fast", vec![1, 2, 3, 4, 4, 4], true),
            ("near", vec![1, 2, 3, 4, 4, 4], true),
        ]
    );
}
