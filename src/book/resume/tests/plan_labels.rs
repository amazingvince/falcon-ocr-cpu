//! Resume comparisons of the kernels and runner choices a record's plan labels.
use super::*;

/// The FP32 tiles' softmax is a runner choice: records with the static
/// softmax (either tile width) match only runs with it. A fast run's own
/// BF16 records ignore `prefill-softmax-fp32`, but its escalated ones reran
/// on the FP32 tiles with a 16-bit body's softmax (static unless the knob
/// says online, also where the fast run's own FP32 tiles are online) and
/// match only runs that would rerun them alike.
#[test]
fn a_resume_compares_the_fp32_softmax() {
    // `fp32` is the plan's `prefill_softmax_fp32`: `None` serializes as the
    // default's null.
    let plan = |attention: &str, fp32: Option<&str>| {
        serde_json::json!({
            "repetition_stop": true, "repetition_counting": true, "exp": "fast",
            "prefill": {"projection": "panel-avx2", "attention": attention},
            "escalation_prefill": {
                "projection": "panel-avx2",
                "attention": if fp32 == Some("online") { "avx2" } else { "avx2-static" }
            },
            "tuning": {"decode_fast_exp": null, "prefill_softmax_fp32": fp32}
        })
    };
    let record = |attention: &str, fp32: Option<&str>| {
        serde_json::json!({
            "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8",
            "plan": plan(attention, fp32)
        })
    };
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let warning = |record: &Value, attention: &str, fp32: Option<&str>| {
        let existing = scan_output(&line_with_options(record, &fixed));
        let kernels = Kernels::from_plan(&plan(attention, fp32));
        resume_warning(
            &existing,
            &this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, kernels, true),
        )
    };
    let (fixed_static, online) = (Some("static"), Some("online"));
    for (saved, current, matches) in [
        (
            ("avx2-static", fixed_static),
            ("avx512-wide-static", fixed_static),
            true,
        ),
        (
            ("avx512-wide-static", fixed_static),
            ("avx2-static", fixed_static),
            true,
        ),
        (("avx2-static", fixed_static), ("avx2", online), false),
        (("avx512-wide", online), ("avx512-wide-static", fixed_static), false),
        (("bf16-static", online), ("bf16-static", fixed_static), true),
        (("bf16", fixed_static), ("bf16", online), true),
        // Fast mode's FP32 fallback stays online by default.
        (("avx512-wide", online), ("avx2", None), true),
        (("bf16-static", None), ("bf16-static", online), true),
    ] {
        let found = warning(&record(saved.0, saved.1), current.0, current.1);
        assert_eq!(found.is_none(), matches, "{saved:?} against {current:?}: {found:?}");
    }
    let found = warning(&record("avx2", online), "avx2-static", fixed_static).unwrap();
    assert!(found.contains("fp32-static attention"), "{found}");
    // (record's rerun, its knob, the rerun's static softmax).
    for (rerun, knob, rerun_static) in [
        ("avx512-wide-static", fixed_static, true),
        ("avx2", online, false),
        ("avx512-wide-static", None, true),
    ] {
        let mut escalated = record(rerun, knob);
        escalated["mode"] = "near-exact".into();
        escalated["precision"] = "w16-body-kv-q16".into();
        escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
        // (fast run's attention, its knob, its rerun's static softmax).
        for (attention, fp32, reruns_static) in [
            ("bf16-static", fixed_static, true),
            ("bf16", fixed_static, true),
            ("avx2-static", fixed_static, true),
            ("bf16-static", online, false),
            ("avx512-wide", online, false),
            ("bf16-static", None, true),
            ("avx512-wide", None, true),
        ] {
            let found = warning(&escalated, attention, fp32);
            assert_eq!(
                found.is_none(),
                reruns_static == rerun_static,
                "rerun {rerun} against {attention} {fp32:?}: {found:?}"
            );
        }
    }
    let mut escalated = record("avx2", online);
    escalated["mode"] = "near-exact".into();
    escalated["precision"] = "w16-body-kv-q16".into();
    escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
    let found = warning(&escalated, "avx512-wide", None).unwrap();
    assert!(found.contains("fp32-static attention for escalated pages"), "{found}");
    // Older records do not predict reruns. A current plan carries the
    // resolver's answer even when its fast body uses GEMM projections.
    let mut older = plan("bf16-static", online);
    older.as_object_mut().unwrap().remove("escalation_prefill");
    assert_eq!(Kernels::from_plan(&older).unwrap().escalation_attention, None);
    let mut mixed = plan("avx2", None);
    mixed["prefill"]["projection"] = "gemm-f32".into();
    assert_eq!(
        Kernels::from_plan(&mixed).unwrap().escalation_attention.as_deref(),
        Some("fp32-static")
    );
}

/// Plans record whether the repetition stop ends counting loops. A record
/// whose plan predates the field ran a stop without this build's counting
/// rule, so it warns when resumed with the stop on; with the stop off on
/// both sides, neither ran it.
#[test]
fn a_resume_tells_a_stop_without_counting_loops_apart() {
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let plan = |stop: bool, counting: Option<bool>| {
        let mut plan = serde_json::json!({
            "repetition_stop": stop, "exp": "fast",
            "prefill": {"projection": "panel-avx2", "attention": "avx2"},
            "tuning": {"decode_fast_exp": null}
        });
        if let Some(counting) = counting {
            plan["repetition_counting"] = counting.into();
        }
        plan
    };
    let warning = |saved: Value, current: Value| {
        let record = serde_json::json!({
            "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8", "plan": saved
        });
        let kernels = Kernels::from_plan(&current);
        resume_warning(
            &scan_output(&line_with_options(&record, &fixed)),
            &this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, kernels, true),
        )
    };
    let found = warning(plan(true, None), plan(true, Some(true))).expect("an older stop must warn");
    let shown = "1 in fast (w8-body-kv-q8, round-to-nearest, repetition stop without counting loops);";
    assert!(found.contains(shown), "{found}");
    assert_eq!(warning(plan(true, Some(true)), plan(true, Some(true))), None);
    assert_eq!(warning(plan(false, None), plan(false, Some(false))), None);
    assert!(warning(plan(true, Some(true)), plan(false, Some(false))).is_some());
}

/// Records written on aarch64 by a build that labelled the NEON FP32
/// panels `panel-avx2` resume under `panel-neon` without a warning: both are
/// the FP32 projection kind.
#[test]
fn an_aarch64_record_with_the_older_fp32_panel_label_resumes_quietly() {
    use crate::kernels::PrefillProjection::{self, PanelAvx2, PanelNeon};
    let options = GenerationOptions::default();
    let plan = |projection: PrefillProjection| {
        let prefill = serde_json::json!({"projection": projection, "attention": "neon"});
        serde_json::json!({
            "repetition_stop": true, "repetition_counting": true, "exp": "fast",
            "prefill": prefill, "escalation_prefill": prefill, "tuning": {"decode_fast_exp": null}
        })
    };
    let (saved, current) = (plan(PanelAvx2), plan(PanelNeon));
    assert_eq!(current["prefill"]["projection"], "panel-neon");
    let kernels = Kernels::from_plan(&current);
    assert_eq!(Kernels::from_plan(&saved), kernels);
    for (mode, precision) in [(Mode::NearExact, "w16-body-kv-q16"), (Mode::Fast, "w8-body-kv-q8")] {
        let record = serde_json::json!({
            "path": "a.png", "text": "t", "mode": mode.label(), "precision": precision, "plan": saved
        });
        let existing = scan_output(&line_with_options(&record, &options));
        let this = this_run(
            Some(mode),
            precision,
            None,
            &options,
            kernels.clone(),
            mode == Mode::Fast,
        );
        assert_eq!(resume_warning(&existing, &this), None, "{precision}");
    }
}

/// Records' plans hold the runner's token-changing choices: a resume
/// with another repetition stop, exp or prefill rounding warns, and the
/// AVX2 and AVX-512 FP32 tiles, which agree bitwise, count as one.
#[test]
fn a_resume_with_other_runner_choices_warns() {
    // Plans without `prefill_softmax_fp32` predate the knob: their FP32
    // tiles and their near-exact reruns ran the online softmax.
    let plan = |repetition_stop: bool, exp: &str, attention: &str, projection: &str| {
        serde_json::json!({
            "repetition_stop": repetition_stop, "repetition_counting": repetition_stop, "exp": exp,
            "prefill": {"projection": projection, "attention": attention},
            "escalation_prefill": {
                "projection": "panel-avx2",
                "attention": if matches!(attention, "neon" | "scalar") { attention } else { "avx2" }
            },
            "tuning": {"decode_fast_exp": null}
        })
    };
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let record = serde_json::json!({
        "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8",
        "plan": plan(true, "fast", "avx512-wide", "panel-avx2")
    });
    let existing = scan_output(&line_with_options(&record, &fixed));
    let run = |plan: Value| {
        let this = this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan),
            true,
        );
        resume_warning(&existing, &this)
    };
    assert_eq!(run(plan(true, "fast", "avx2", "panel-avx2")), None);
    let mut pinned = plan(true, "fast", "avx2", "panel-avx2");
    pinned["tuning"]["decode_fast_exp"] = true.into();
    for (other, flag) in [
        (plan(false, "fast", "avx2", "panel-avx2"), "--stop-repetition=false"),
        (plan(true, "exact", "avx2", "panel-avx2"), "--exp exact"),
        (plan(true, "fast", "bf16", "panel-avx2"), "BF16 attention"),
        (plan(true, "fast", "neon", "panel-avx2"), "neon attention"),
        (plan(true, "fast", "avx2", "panel-bf16"), "BF16 projections"),
        (plan(true, "fast", "avx2", "panel-i16-vnni"), "INT16 projections"),
        (plan(true, "fast", "avx2", "panel-i16-avx2"), "INT16 projections"),
        (pinned, "--tune decode-exp=fast"),
    ] {
        let warning = run(other).unwrap();
        assert!(
            warning.contains(&format!(
                "this run, fast (w8-body-kv-q8, round-to-nearest, {flag}): 1 in fast (w8-body-kv-q8, round-to-nearest);"
            )),
            "{warning}"
        );
    }
    // Projections compare by kind: the INT16 VNNI and AVX2 kernels agree
    // bitwise, and a record written with the removed BF16 panels matches
    // no current run.
    for (saved, current, matches) in [
        ("panel-i16-vnni", "panel-i16-avx2", true),
        ("panel-i16-avx2", "panel-i16-vnni", true),
        ("panel-bf16", "panel-avx2", false),
        ("panel-bf16", "panel-i16-vnni", false),
        ("panel-bf16", "panel-i16-avx2", false),
        ("panel-avx2", "panel-i16-vnni", false),
        ("panel-i16-avx2", "panel-avx2", false),
    ] {
        let mut kind = record.clone();
        kind["plan"] = plan(true, "fast", "avx2", saved);
        let existing = scan_output(&line_with_options(&kind, &fixed));
        let this = this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan(true, "fast", "avx2", current)),
            true,
        );
        let warning = resume_warning(&existing, &this);
        assert_eq!(warning.is_none(), matches, "{saved} against {current}: {warning:?}");
    }
    // Escalation keeps the near-exact plan. Its FP32 prefill is
    // expected even when fast mode uses BF16 attention or INT16
    // projections, but exp, the stop and pinned decode exp still have to
    // agree with the resumed run. A record that does not name its fast
    // attempt's prefill matches a run with any.
    let mut escalated = record.clone();
    escalated["mode"] = "near-exact".into();
    escalated["precision"] = "w16-body-kv-q16".into();
    escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    assert_eq!(
        existing.runs.keys().next().unwrap().kernels,
        Kernels::from_plan(&escalated["plan"])
    );
    let resumed = |plan: Value| {
        this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan),
            true,
        )
    };
    for attention in ["avx2", "avx512-wide", "bf16", "bf16-static"] {
        for projection in ["panel-avx2", "panel-bf16", "panel-i16-vnni", "panel-i16-avx2"] {
            assert_eq!(
                resume_warning(&existing, &resumed(plan(true, "fast", attention, projection))),
                None
            );
        }
    }
    // One that names them matches only runs whose prefill kinds are its
    // fast attempt's (the INT16 kernels agree bitwise): a fast run with
    // other kernels would have reached the page otherwise.
    let mut named = escalated.clone();
    named["escalated_from"]["prefill"] =
        serde_json::json!({"projection": "panel-i16-vnni", "attention": "bf16-static"});
    let existing_named = scan_output(&line_with_options(&named, &fixed));
    for (attention, projection, matches) in [
        ("bf16-static", "panel-i16-vnni", true),
        ("bf16-static", "panel-i16-avx2", true),
        ("bf16", "panel-i16-vnni", false),
        ("bf16-static", "panel-avx2", false),
        ("avx512-wide", "panel-avx2", false),
    ] {
        let warning = resume_warning(&existing_named, &resumed(plan(true, "fast", attention, projection)));
        assert_eq!(warning.is_none(), matches, "{attention} {projection}: {warning:?}");
        if let Some(warning) = warning {
            let shown = "1 escalated from fast (fast attempt: bf16-static attention and INT16 projections);";
            assert!(warning.contains(shown), "{warning}");
        }
    }
    let mut pinned = plan(true, "fast", "bf16", "panel-avx2");
    pinned["tuning"]["decode_fast_exp"] = true.into();
    for other in [
        plan(false, "fast", "bf16", "panel-avx2"),
        plan(true, "exact", "bf16", "panel-avx2"),
        plan(true, "fast", "neon", "panel-avx2"),
        plan(true, "fast", "scalar", "panel-avx2"),
        pinned,
    ] {
        assert!(resume_warning(&existing, &resumed(other)).is_some());
    }
    escalated["plan"]["exp"] = "exact".into();
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    assert_eq!(
        resume_warning(&existing, &resumed(plan(true, "exact", "bf16", "panel-avx2"))),
        None
    );
    let warning = resume_warning(&existing, &resumed(plan(true, "fast", "bf16", "panel-avx2"))).unwrap();
    assert!(warning.contains("1 escalated from fast (--exp exact)"), "{warning}");
    // Plans also name the decoder and the effective split-cache chunking.
    // Explicit defaults match automatic choices; compact caches do not
    // use the split-cache knob at all.
    for (cache, default_chunks) in [
        ("f32-compact", None),
        ("f32-split", Some(1)),
        ("q16", Some(4)),
        ("q8", Some(4)),
        ("q8r", Some(4)),
        ("q4r", Some(4)),
    ] {
        let mut saved = record.clone();
        saved["path"] = "page.jpg".into();
        saved["plan"]["kv_cache"] = cache.into();
        saved["plan"]["image_decoder"] = "libjpeg-turbo (Pillow-exact)".into();
        let compare = |saved: &Value, current: &Value| {
            resume_warning(
                &scan_output(&line_with_options(saved, &fixed)),
                &resumed(current.clone()),
            )
        };
        let mut current = saved["plan"].clone();
        assert_eq!(compare(&saved, &current), None);
        // The decoders are different programs, so a resume across builds
        // warns even where they give the same pixels.
        current["image_decoder"] = "zune-jpeg (matches libjpeg-turbo on tested files)".into();
        let warning = compare(&saved, &current).expect("a changed decoder must warn");
        assert!(
            warning.contains("zune-jpeg") && warning.contains("libjpeg-turbo"),
            "{warning}"
        );
        // Records of older builds name the `image` crate's decoder, whose
        // pixels did differ: they warn against any current decoder.
        let mut older = saved.clone();
        older["plan"]["image_decoder"] = "image-rs (not Pillow-exact)".into();
        let warning = compare(&older, &current).expect("an older decoder must warn");
        assert!(
            warning.contains("image-rs") && warning.contains("zune-jpeg"),
            "{warning}"
        );
        current = saved["plan"].clone();
        current["tuning"]["split_chunks"] = default_chunks.into();
        assert_eq!(compare(&saved, &current), None, "{cache}: explicit default");
        let different = if default_chunks == Some(4) { 1 } else { 4 };
        current["tuning"]["split_chunks"] = different.into();
        let warning = compare(&saved, &current);
        assert_eq!(warning.is_some(), default_chunks.is_some(), "{cache}: {warning:?}");
        if let Some(warning) = warning {
            assert!(
                warning.contains(&format!("--tune split-chunks={different}")),
                "{warning}"
            );
        }
        // A saved override must also warn when resuming with defaults.
        let automatic = saved["plan"].clone();
        saved["plan"] = current;
        assert_eq!(compare(&saved, &automatic).is_some(), default_chunks.is_some());
    }
    // The same metadata survives successful escalation to a 16-bit body.
    escalated["plan"]["exp"] = "fast".into();
    escalated["plan"]["kv_cache"] = "q16".into();
    escalated["plan"]["image_decoder"] = "libjpeg-turbo (Pillow-exact)".into();
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    let mut current = escalated["plan"].clone();
    current["kv_cache"] = "q8".into();
    current["prefill"]["attention"] = "bf16".into();
    current["tuning"]["split_chunks"] = 4.into();
    assert_eq!(resume_warning(&existing, &resumed(current.clone())), None);
    current["tuning"]["split_chunks"] = 1.into();
    assert!(resume_warning(&existing, &resumed(current.clone())).is_some());
    current["tuning"]["split_chunks"] = 4.into();
    current["image_decoder"] = "zune-jpeg (matches libjpeg-turbo on tested files)".into();
    assert!(resume_warning(&existing, &resumed(current)).is_some());
    // A runner's own plan reads the same way.
    let facts = crate::auto::ModelFacts {
        source: crate::WeightsSource::Checkpoint {
            dir: "model".into(),
            overlay: None,
            rtn: true,
        },
        profile: crate::quant::Profile::W8_BODY_KV_Q8,
        config: serde_json::from_str(include_str!("../../../../tests/fixtures/model-config.json")).unwrap(),
        body_bits: Some(8),
        qat_overlay: None,
        weights_sha256: None,
        packed_tensors_sha256: None,
        unverified_weights: false,
        overlay_sha256: None,
        exception_bytes: 0,
        i16_misfit: false,
        output_bf16: false,
    };
    let config = crate::RunnerConfig {
        repetition_stop: false,
        exp: crate::ExpMode::Exact,
        ..crate::RunnerConfig::default()
    };
    let resolved = crate::Resolved::new(crate::HostInfo::detect(), &config, &facts, Path::new("model"));
    let kernels = Kernels::of(&resolved).unwrap();
    assert_eq!(
        (
            kernels.repetition_stop,
            kernels.repetition_counting,
            kernels.exp.as_str()
        ),
        (false, false, "exact")
    );
    // This build's stop always ends counting loops too.
    let stopping = crate::Resolved::new(
        crate::HostInfo::detect(),
        &crate::RunnerConfig::default(),
        &facts,
        Path::new("model"),
    );
    assert!(Kernels::of(&stopping).unwrap().repetition_counting);
    assert!(["fp32", "bf16", "bf16-static", "neon", "scalar"].contains(&kernels.attention.as_str()));
    // Its near-exact reruns take the 16-bit body's default plan, which is
    // what a near-exact runner on this host plans.
    let near_exact = crate::auto::ModelFacts {
        profile: crate::quant::Profile::W16_BODY_KV_Q16,
        body_bits: Some(16),
        ..facts.clone()
    };
    let rerun = Kernels::of(&crate::Resolved::new(
        crate::HostInfo::detect(),
        &config,
        &near_exact,
        Path::new("model"),
    ))
    .unwrap();
    assert_eq!(rerun.escalation_attention, None);
    let expected = kernels.escalation_attention.as_ref().unwrap_or(&kernels.attention);
    assert_eq!(&rerun.attention, expected);
    // Fast mode's INT16 projections where this host runs them.
    let i16 = matches!(
        resolved.prefill.projection,
        crate::kernels::PrefillProjection::PanelI16Vnni | crate::kernels::PrefillProjection::PanelI16Avx2
    );
    assert_eq!(kernels.projection, if i16 { "i16" } else { "fp32" });
    assert_eq!(kernels.split_chunks, Some(4));
    assert_eq!(kernels.image_decoder.as_deref(), Some(resolved.image_decoder.as_str()));
    // A partial overlay makes the fast body mixed and selects GEMM, but
    // the near-exact rerun still has a uniform 16-bit body. Its own output
    // must match the run that produced it. Fast's Q8 cache does not accept
    // a mixed-layer mask.
    let config = crate::RunnerConfig::default();
    config.validate().unwrap();
    config
        .tuning
        .check_kv_layers(facts.profile.kv, facts.config.n_layers)
        .unwrap();
    for body_bits in [Some(8), None] {
        let fast = crate::Resolved::new(
            crate::HostInfo::detect(),
            &config,
            &crate::auto::ModelFacts {
                body_bits,
                ..facts.clone()
            },
            Path::new("model"),
        );
        let near = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let record = serde_json::json!({
            "path": "mixed.png", "text": "t", "mode": "near-exact",
            "precision": "w16-body-kv-q16", "plan": near,
            "escalated_from": {"mode": "fast", "prefill": fast.prefill}
        });
        let existing = scan_output(&line_with_options(&record, &fixed));
        let current = |plan| this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, Kernels::of(plan), true);
        assert_eq!(resume_warning(&existing, &current(&fast)), None, "{body_bits:?}");
    }
    // Compare masks on valid near-exact/Q16 runs, in both directions.
    for mask in [0, 0b101] {
        let mut config = config.clone();
        config.tuning.kv_q8_layers = mask;
        config
            .tuning
            .check_kv_layers(near_exact.profile.kv, near_exact.config.n_layers)
            .unwrap();
        if mask != 0 {
            assert!(
                config
                    .tuning
                    .check_kv_layers(facts.profile.kv, facts.config.n_layers)
                    .is_err()
            );
        }
        let near = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let record = serde_json::json!({
            "path": "mixed-kv.png", "text": "t", "mode": "near-exact",
            "precision": "w16-body-kv-q16", "plan": near
        });
        let existing = scan_output(&line_with_options(&record, &fixed));
        let current = |plan| {
            this_run(
                Some(Mode::NearExact),
                "w16-body-kv-q16",
                None,
                &fixed,
                Kernels::of(plan),
                false,
            )
        };
        assert_eq!(resume_warning(&existing, &current(&near)), None);
        config.tuning.kv_q8_layers = if mask == 0 { 0b101 } else { 0 };
        config
            .tuning
            .check_kv_layers(near_exact.profile.kv, near_exact.config.n_layers)
            .unwrap();
        let changed = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let warning = resume_warning(&existing, &current(&changed)).expect("changed Q8 layers must warn");
        assert!(warning.contains("--tune kv-layers="), "{warning}");
    }

    // Resuming a pinned-checkpoint book on a different source checkpoint warns.
    let pinned_near = crate::auto::ModelFacts {
        weights_sha256: Some(crate::config::WEIGHTS_SHA256.to_owned()),
        ..near_exact.clone()
    };
    let pinned_plan = crate::Resolved::new(crate::HostInfo::detect(), &config, &pinned_near, Path::new("model"));
    let pinned_record = serde_json::json!({
        "path": "pinned.png", "text": "t", "mode": "near-exact",
        "precision": "w16-body-kv-q16", "plan": pinned_plan
    });
    let existing = scan_output(&line_with_options(&pinned_record, &fixed));
    let same_weights = this_run(
        Some(Mode::NearExact),
        "w16-body-kv-q16",
        None,
        &fixed,
        Kernels::of(&pinned_plan),
        false,
    )
    .with_weights_sha256(Some(crate::config::WEIGHTS_SHA256));
    assert_eq!(resume_warning(&existing, &same_weights), None);
    let other_weights = same_weights
        .clone()
        .with_weights_sha256(Some("deadbeefcafebabe0000000000000000"));
    let warning = resume_warning(&existing, &other_weights).expect("different weights_sha256 must warn");
    assert!(warning.contains("weights deadbeefcafe"), "{warning}");

    // Records that differ only in their source checkpoint are counted apart,
    // whichever comes first: a record of the pinned checkpoint must not stand
    // for the ones another checkpoint wrote after it.
    let other_near = crate::auto::ModelFacts {
        weights_sha256: Some("deadbeefcafebabe0000000000000000".to_owned()),
        ..near_exact.clone()
    };
    let other_plan = crate::Resolved::new(crate::HostInfo::detect(), &config, &other_near, Path::new("model"));
    let other_record = serde_json::json!({
        "path": "other.png", "text": "t", "mode": "near-exact",
        "precision": "w16-body-kv-q16", "plan": other_plan
    });
    let mut second_record = other_record.clone();
    second_record["path"] = "second.png".into();
    let (pinned_line, other_line, second_line) = (
        line_with_options(&pinned_record, &fixed),
        line_with_options(&other_record, &fixed),
        line_with_options(&second_record, &fixed),
    );
    for text in [
        format!("{pinned_line}{other_line}{second_line}"),
        format!("{other_line}{second_line}{pinned_line}"),
    ] {
        let existing = scan_output(&text);
        assert_eq!(existing.runs.len(), 2, "{:?}", existing.runs);
        let warning = resume_warning(&existing, &same_weights).expect("pages read on other weights must warn");
        assert!(
            warning.contains("2 in") && warning.contains("weights deadbeefcafe"),
            "{warning}"
        );
        let warning = resume_warning(&existing, &other_weights).expect("pages read on the pinned weights must warn");
        assert!(warning.contains("1 in") && !warning.contains("2 in"), "{warning}");
    }
}
