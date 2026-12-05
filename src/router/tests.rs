//! Unit tests for 26- and 30-feature layout statistics, embedded GBDTs, and adaptive routing guards.
use super::*;

/// The synthetic page of tests/generate_router_fixtures.py.
pub(crate) fn synthetic(width: u32, height: u32, seed: u32) -> RgbImage {
    let pitch = 18 + 5 * seed;
    let glyph = 9 + 3 * seed;
    RgbImage::from_fn(width, height, |x, y| {
        let paper = (250 - (x * 7 + y * 13 + seed) % 6) as u8;
        if (20..60).contains(&y) && (x / 40) % 2 == 0 {
            return image::Rgb([200, 40 + (seed * 30) as u8, 40]);
        }
        let text = (60..width.saturating_sub(60)).contains(&x) && (80..height.saturating_sub(80)).contains(&y);
        let gutter = seed == 2 && x.abs_diff(width / 2) < 20;
        if text && !gutter && (y - 80) % pitch < glyph {
            let (row, col) = ((y - 80) / pitch, (x - 60) / 7);
            let blank = (col + row * 3) % 11 == 0;
            if !blank && (x * 31 + y * 17 + row * 7 + col * 13 + seed) % 23 < 11 {
                let v = (20 + (x + y) % 30) as u8;
                return image::Rgb([v, v, v + (seed as u8) * 10]);
            }
        }
        image::Rgb([paper, paper, paper])
    })
}

fn fixtures() -> serde_json::Value {
    serde_json::from_str(include_str!("../../tests/fixtures/router.json")).unwrap()
}

fn check(case: &serde_json::Value, page: &RgbImage) {
    let name = case["name"].as_str().unwrap();
    let got = statistics(page);
    let want: Vec<f64> = case["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{name}: {} = {g}, Python {w}", FEATURES[i]);
    }
    let r = route(page);
    assert_eq!(
        r.score_768.to_bits(),
        case["raw_768"].as_f64().unwrap().to_bits(),
        "{name}"
    );
    assert_eq!(
        r.score_1024.to_bits(),
        case["raw_1024"].as_f64().unwrap().to_bits(),
        "{name}"
    );
    assert_eq!(r.max_dimension as u64, case["route"].as_u64().unwrap(), "{name}");
    assert!(!r.gutter_rescued);
}

#[test]
fn statistics_and_scores_match_python_on_synthetic_pages() {
    let fixtures = fixtures();
    let cases = fixtures["synthetic"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let n = |k: &str| case[k].as_u64().unwrap() as u32;
        check(case, &synthetic(n("width"), n("height"), n("seed")));
    }
}

#[cfg(feature = "turbojpeg")]
#[test]
fn statistics_and_scores_match_python_on_decoded_files() {
    let fixtures = fixtures();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    for case in fixtures["files"].as_array().unwrap() {
        let (source, _) = crate::preprocess::decode_file(&root.join(case["name"].as_str().unwrap())).unwrap();
        check(case, &source.first_resize(64, CAP).unwrap());
    }
}

#[test]
fn routes_are_distinct_on_the_fixtures() {
    // The fixtures exercise every outcome, so the parity test covers each branch.
    let fixtures = fixtures();
    let routes: std::collections::BTreeSet<u64> = fixtures["synthetic"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["route"].as_u64().unwrap())
        .collect();
    assert!(routes.len() >= 2, "{routes:?}");
}

#[test]
fn a_route_does_not_depend_on_the_pool() {
    // The page reader of a pipelined run routes on a one-thread pool of
    // its own, other runs on the runner's pool.
    let page = synthetic(1100, 1536, 1);
    let on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| (statistics(&page), route(&page)))
    };
    let (want_statistics, want) = on(1);
    for threads in [2, 3, 7] {
        let (statistics, mut got) = on(threads);
        let bits = |x: &Statistics| x.map(f64::to_bits);
        assert_eq!(bits(&statistics), bits(&want_statistics), "{threads} threads");
        got.statistics_ms = want.statistics_ms;
        assert_eq!(got, want, "{threads} threads");
    }
}

#[test]
fn choice_takes_the_smallest_routable_size_above_the_line_floor() {
    // 16-px lines on a 1536-px page: 8 px at 768, 10.7 px at 1024.
    assert_eq!(choose(&[0.0, 1.0], 16.0, 1536.0), 768);
    assert_eq!(choose(&[-0.1, 1.0], 16.0, 1536.0), 1024);
    assert_eq!(choose(&[-0.1, -0.1], 16.0, 1536.0), CAP);
    // 15-px lines fall under the floor at 768 but not at 1024.
    assert_eq!(choose(&[2.0, -0.1], 15.0, 1536.0), CAP);
    assert_eq!(choose(&[2.0, 2.0], 15.0, 1536.0), 1024);
    // A page already smaller than the target keeps its lines.
    assert_eq!(choose(&[2.0, 2.0], 8.0, 700.0), 768);
    assert_eq!(choose(&[2.0, 2.0], 7.9, 700.0), CAP);
}

#[test]
fn embedded_trees_parse() {
    let t = trees();
    assert_eq!(t.models.len(), SIZES.len());
    assert!(t.models.iter().all(|m| !m.trees.is_empty()));
    let w4 = w4_trees();
    assert_eq!(w4.models.len(), W4_TIER_KEYS.len());
    assert!(w4.models.iter().all(|m| !m.trees.is_empty()));
}

#[test]
fn feature_index_constants_match_feature_names() {
    assert_eq!(&LAYOUT_FEATURES[..FEATURES.len()], &FEATURES);
    assert_eq!(FEATURES[ASPECT], "aspect");
    assert_eq!(FEATURES[GRAY_MEAN], "gray_mean");
    assert_eq!(FEATURES[GRAY_STD], "gray_std");
    assert_eq!(FEATURES[INK_RATIO], "ink");
    assert_eq!(FEATURES[SATURATION], "saturation");
    assert_eq!(FEATURES[ROW_COVERAGE], "row_coverage");
    assert_eq!(FEATURES[LINES], "lines");
    assert_eq!(FEATURES[LINE_HEIGHT_P10], "line_height_p10");
    assert_eq!(FEATURES[LINE_HEIGHT_PX], "line_height_px");
    assert_eq!(FEATURES[SMALL_BLOBS], "small_blobs");
    assert_eq!(FEATURES[LOSS_1024], "loss_1024");
    assert_eq!(LAYOUT_FEATURES[COL_GUTTER_VALLEYS], "col_gutter_valleys");
    assert_eq!(LAYOUT_FEATURES[H_RULE_RATIO], "h_rule_ratio");
    assert_eq!(LAYOUT_FEATURES[V_RULE_RATIO], "v_rule_ratio");
    assert_eq!(LAYOUT_FEATURES[ROW_CELL_GAPS], "row_cell_gaps");
}

#[test]
fn adaptive_policy_routes_tiers_guards_and_safety_net() {
    let mut clean = [0.0; LAYOUT_FEATURES.len()];
    clean[0] = 1100.0;
    clean[1] = 1536.0;
    clean[ASPECT] = 1100.0 / 1536.0;
    clean[GRAY_MEAN] = 245.0;
    clean[SATURATION] = 2.0;
    clean[LINE_HEIGHT_P10] = 0.008;
    clean[LINE_HEIGHT_PX] = 22.0;
    clean[SMALL_BLOBS] = 0.2;
    clean[LOSS_1024] = 12.0;

    // Tier 0: confident clean large-text page routes to 768 + Safe.
    assert_eq!(
        choose_adaptive(&clean, &[1.0, 1.5], 1536.0),
        (768, Some(BlankPatchPrune::Safe))
    );
    // Tier 1: confident clean page at 1024 gets Aggressive pruning.
    assert_eq!(
        choose_adaptive(&clean, &[-0.2, 1.0], 1536.0),
        (1024, Some(BlankPatchPrune::Aggressive))
    );
    // Tier 2: borderline 1024 clean prose lands on 1280 + Aggressive.
    assert_eq!(
        choose_adaptive(&clean, &[-1.0, 0.0], 1536.0),
        (1280, Some(BlankPatchPrune::Aggressive))
    );
    // Landscape colorful slide stays unpruned (None) and skips 1280.
    let mut slide = clean;
    slide[ASPECT] = 1.33;
    slide[SATURATION] = 24.0;
    assert_eq!(choose_adaptive(&slide, &[-1.0, 0.0], 1536.0), (CAP, None));

    // Portrait high-saturation page uses chroma-aware ScanSafe instead of luma-only Safe.
    let mut portrait_color = clean;
    portrait_color[ASPECT] = 0.75;
    portrait_color[SATURATION] = 24.0;
    assert_eq!(
        choose_adaptive(&portrait_color, &[1.0, 1.5], 1536.0),
        (768, Some(BlankPatchPrune::ScanSafe))
    );

    // Dense light-background formula/tiny-blob page keeps Safe halo pruning (never Aggressive),
    // medium-gray scans (down to 85.0) use ScanSafe, and dark pages (< 85.0) stay 100% Dense.
    let mut math = clean;
    math[SMALL_BLOBS] = 1.4;
    math[LOSS_1024] = 52.0;
    assert_eq!(
        choose_adaptive(&math, &[-1.0, 0.0], 1536.0),
        (1280, Some(BlankPatchPrune::Safe))
    );
    assert_eq!(
        choose_adaptive(&math, &[-2.0, -1.0], 1536.0),
        (CAP, Some(BlankPatchPrune::Safe))
    );
    let mut gray_scan = math;
    gray_scan[GRAY_MEAN] = 85.0;
    assert_eq!(
        choose_adaptive(&gray_scan, &[-2.0, -1.0], 1536.0),
        (CAP, Some(BlankPatchPrune::ScanSafe))
    );
    let mut inverted = math;
    inverted[GRAY_MEAN] = 84.9;
    assert_eq!(choose_adaptive(&inverted, &[-2.0, -1.0], 1536.0), (CAP, None));

    // Safety net triggers even at CAP when adaptive pruning was applied.
    let pruned_cap = Route {
        max_dimension: CAP,
        score_768: -2.0,
        score_1024: -1.0,
        line_height_px: 14.0,
        statistics_ms: 5.0,
        prune_patches: Some(BlankPatchPrune::Safe),
        safety_net: None,
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    };
    assert!(needs_rerun(&pruned_cap, crate::runner::FinishReason::Repetition));
    assert!(needs_rerun(&pruned_cap, crate::runner::FinishReason::LowConfidence));
    assert!(!needs_rerun(&pruned_cap, crate::runner::FinishReason::Eos));
}

#[test]
fn w4_adaptive_policy_routes_all_six_tiers_and_guards() {
    let mut clean = [0.0; LAYOUT_FEATURES.len()];
    clean[0] = 1100.0;
    clean[1] = 1536.0;
    clean[ASPECT] = 1100.0 / 1536.0;
    clean[GRAY_MEAN] = 245.0;
    clean[SATURATION] = 2.0;
    clean[LINE_HEIGHT_P10] = 0.008;
    clean[LINE_HEIGHT_PX] = 22.0;
    clean[SMALL_BLOBS] = 0.2;
    clean[LOSS_1024] = 12.0;

    // 1. High-confidence 768_safe.
    assert_eq!(
        choose_w4_adaptive(&clean, &[2.0, 2.0, 2.0, 2.0, 2.0, 2.0], &[0.5, 1.0], 1536.0),
        (768, Some(BlankPatchPrune::Safe))
    );
    // 2. 1024_agg on clean prose when 768 head is below 0.80.
    assert_eq!(
        choose_w4_adaptive(&clean, &[0.0, 2.0, 2.0, 2.0, 2.0, 2.0], &[0.0, 0.5], 1536.0),
        (1024, Some(BlankPatchPrune::Aggressive))
    );
    // 3. 1024_safe when dense_or_math blocks Aggressive.
    let mut math = clean;
    math[SMALL_BLOBS] = 1.3;
    assert_eq!(
        choose_w4_adaptive(&math, &[2.0, 2.0, 2.0, 2.0, 2.0, 2.0], &[0.5, 0.5], 1536.0),
        (1024, Some(BlankPatchPrune::Safe))
    );
    // 4. 1280_agg on clean prose when 1024 heads are low.
    assert_eq!(
        choose_w4_adaptive(&clean, &[-2.0, -2.0, -2.0, 2.0, 2.0, 2.0], &[-1.0, 0.0], 1536.0),
        (1280, Some(BlankPatchPrune::Aggressive))
    );
    // 5. 1280_safe when dense_or_math blocks Aggressive.
    assert_eq!(
        choose_w4_adaptive(&math, &[-2.0, -2.0, -2.0, 2.0, 2.0, 2.0], &[-1.0, -0.4], 1536.0),
        (1280, Some(BlankPatchPrune::Safe))
    );
    // 6. 1536_safe vs 1536 dense fallback vs ScanSafe on gray scans & portrait high-saturation.
    assert_eq!(
        choose_w4_adaptive(&math, &[-2.0, -2.0, -2.0, -2.0, -2.0, 1.0], &[-2.0, -2.0], 1536.0),
        (CAP, Some(BlankPatchPrune::Safe))
    );
    assert_eq!(
        choose_w4_adaptive(&math, &[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0], &[-2.0, -2.0], 1536.0),
        (CAP, None)
    );
    let mut gray_scan = math;
    gray_scan[GRAY_MEAN] = 85.0;
    assert_eq!(
        choose_w4_adaptive(&gray_scan, &[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0], &[-2.0, -2.0], 1536.0),
        (CAP, Some(BlankPatchPrune::ScanSafe))
    );
    let mut inverted = math;
    inverted[GRAY_MEAN] = 84.9;
    assert_eq!(
        choose_w4_adaptive(&inverted, &[2.0; 6], &[2.0, 2.0], 1536.0),
        (CAP, None)
    );
    // Landscape colorful slide stays unpruned (None).
    let mut slide = clean;
    slide[ASPECT] = 1.35;
    slide[SATURATION] = 25.0;
    assert_eq!(
        choose_w4_adaptive(&slide, &[2.0, 2.0, -2.0, 2.0, 2.0, 2.0], &[1.0, -2.0], 1536.0),
        (CAP, None)
    );
    // Portrait colorful page uses chroma-aware ScanSafe.
    let mut portrait_color = clean;
    portrait_color[ASPECT] = 0.72;
    portrait_color[SATURATION] = 25.0;
    assert_eq!(
        choose_w4_adaptive(&portrait_color, &[-2.0; 6], &[-2.0, -2.0], 1536.0),
        (CAP, Some(BlankPatchPrune::ScanSafe))
    );
}

#[test]
fn route_adaptive_clears_pruning_on_non_w4_modes() {
    let page = synthetic(1100, 1536, 1);
    for mode in [None, Some(Mode::Exact), Some(Mode::NearExact), Some(Mode::Fast)] {
        let r = route_adaptive(&page, mode, Some(24), Some(BlankPatchPrune::Safe));
        assert_eq!(
            r.prune_patches, None,
            "non-W4 mode {mode:?} must keep contiguous patch grid (prune_patches == None)"
        );
        assert!(!r.gutter_rescued);
    }
    let w4_explicit = route_adaptive(&page, Some(Mode::W4), Some(24), Some(BlankPatchPrune::ScanSafe));
    assert_eq!(w4_explicit.prune_patches, Some(BlankPatchPrune::ScanSafe));
}

#[test]
fn layout_statistics_base_26_match_statistics_bit_for_bit() {
    for (w, h, seed) in [(1187, 1536, 0), (1536, 1086, 1), (1200, 1553, 2), (700, 950, 1)] {
        let page = synthetic(w, h, seed);
        let base = statistics(&page);
        let layout = layout_statistics(&page);
        for i in 0..FEATURES.len() {
            assert_eq!(
                base[i].to_bits(),
                layout[i].to_bits(),
                "mismatch at feature {i} ({}) for {w}x{h}-{seed}",
                FEATURES[i]
            );
        }
    }
}

#[test]
fn tabular_and_multicol_guards_on_synthetic_tables_and_gray_scans() {
    // 1. Synthetic ruled table: horizontal rules, vertical column borders, and cell text.
    let ruled = RgbImage::from_fn(1100, 1536, |x, y| {
        let in_box = (80..1020).contains(&x) && (120..1360).contains(&y);
        if in_box {
            let h_rule = (y - 120) % 60 < 3;
            let v_rule = x == 80 || x == 81 || x == 380 || x == 381 || x == 680 || x == 681 || x == 1018 || x == 1019;
            if h_rule || v_rule {
                return image::Rgb([20, 20, 20]);
            }
            let in_cell_text = ((y - 120) % 60 >= 18 && (y - 120) % 60 < 34)
                && ((110..260).contains(&x) || (410..560).contains(&x) || (710..880).contains(&x));
            if in_cell_text && (x + y) % 3 != 0 {
                return image::Rgb([30, 30, 30]);
            }
        }
        image::Rgb([252, 252, 252])
    });
    let ruled_stats = layout_statistics(&ruled);
    assert!(
        ruled_stats[H_RULE_RATIO] >= 0.008,
        "expected h_rule_ratio >= 0.008, got {}",
        ruled_stats[H_RULE_RATIO]
    );
    assert!(
        ruled_stats[V_RULE_RATIO] >= 0.006,
        "expected v_rule_ratio >= 0.006, got {}",
        ruled_stats[V_RULE_RATIO]
    );
    assert!(is_tabular_or_multicol(&ruled_stats));

    let (dim_a, prune_a) = choose_adaptive(&ruled_stats, &[2.0, 2.0], 1536.0);
    assert_ne!(dim_a, 768);
    assert_ne!(prune_a, Some(BlankPatchPrune::Aggressive));
    assert_eq!(prune_a, Some(BlankPatchPrune::Safe));

    let (dim_w4, prune_w4) = choose_w4_adaptive(&ruled_stats, &[2.0; 6], &[2.0, 2.0], 1536.0);
    assert_ne!(dim_w4, 768);
    assert_ne!(prune_w4, Some(BlankPatchPrune::Aggressive));
    assert_eq!(prune_w4, Some(BlankPatchPrune::Safe));

    // 2. Uniform medium-gray scans (128 and 155) saturate h_rule_ratio = 1.0, v_rule_ratio = 1.0
    // because INK = 160, and MUST NOT be misclassified as tabular/multicol!
    for g in [128u8, 155] {
        let gray_img = RgbImage::from_pixel(512, 512, image::Rgb([g, g, g]));
        let gray_stats = layout_statistics(&gray_img);
        assert_eq!(gray_stats[H_RULE_RATIO], 1.0);
        assert_eq!(gray_stats[V_RULE_RATIO], 1.0);
        assert!(
            !is_tabular_or_multicol(&gray_stats),
            "uniform gray ({g}) must not be misclassified as tabular/multicol"
        );
    }

    // 3. Synthetic borderless multi-column financial table (wide column gutters + row cell gaps).
    let borderless = RgbImage::from_fn(1100, 1536, |x, y| {
        let in_rows = (120..1380).contains(&y) && (y - 120) % 44 < 22;
        let in_col =
            (80..260).contains(&x) || (380..540).contains(&x) || (660..810).contains(&x) || (910..1020).contains(&x);
        if in_rows && in_col && (x * 5 + y * 3) % 7 < 4 {
            return image::Rgb([25, 25, 25]);
        }
        image::Rgb([252, 252, 252])
    });
    let borderless_stats = layout_statistics(&borderless);
    assert!(
        borderless_stats[COL_GUTTER_VALLEYS] >= 2.0,
        "expected col_gutter_valleys >= 2.0, got {}",
        borderless_stats[COL_GUTTER_VALLEYS]
    );
    assert!(
        borderless_stats[ROW_CELL_GAPS] >= 1.8,
        "expected row_cell_gaps >= 1.8, got {}",
        borderless_stats[ROW_CELL_GAPS]
    );
    assert!(is_tabular_or_multicol(&borderless_stats));

    let (dim_a, prune_a) = choose_adaptive(&borderless_stats, &[2.0, 2.0], 1536.0);
    assert!(dim_a >= 1024 && dim_a != 768);
    assert_eq!(prune_a, Some(BlankPatchPrune::Safe));

    let (dim_w4, prune_w4) = choose_w4_adaptive(&borderless_stats, &[2.0; 6], &[2.0, 2.0], 1536.0);
    assert!(dim_w4 >= 1024 && dim_w4 != 768);
    assert_eq!(prune_w4, Some(BlankPatchPrune::Safe));

    // 4. Dense small-blob or small-line tabular page floors at 1280; colored slide gets None pruning.
    let mut dense_table = [0.0; LAYOUT_FEATURES.len()];
    dense_table[0] = 1100.0;
    dense_table[1] = 1536.0;
    dense_table[ASPECT] = 1100.0 / 1536.0;
    dense_table[GRAY_MEAN] = 245.0;
    dense_table[SATURATION] = 2.0;
    dense_table[LINE_HEIGHT_P10] = 0.008;
    dense_table[LINE_HEIGHT_PX] = 20.0;
    dense_table[SMALL_BLOBS] = 1.15;
    dense_table[LOSS_1024] = 12.0;
    dense_table[H_RULE_RATIO] = 0.04;
    dense_table[V_RULE_RATIO] = 0.02;
    assert_eq!(
        choose_adaptive(&dense_table, &[2.0, 2.0], 1536.0),
        (1280, Some(BlankPatchPrune::Safe))
    );
    assert_eq!(
        choose_w4_adaptive(&dense_table, &[2.0; 6], &[2.0, 2.0], 1536.0),
        (1280, Some(BlankPatchPrune::Safe))
    );

    let mut colored_slide_table = dense_table;
    colored_slide_table[SMALL_BLOBS] = 0.15;
    colored_slide_table[ASPECT] = 1.35;
    colored_slide_table[SATURATION] = 25.0;
    assert_eq!(choose_adaptive(&colored_slide_table, &[2.0, 2.0], 1536.0), (1024, None));
    assert_eq!(
        choose_w4_adaptive(&colored_slide_table, &[2.0; 6], &[2.0, 2.0], 1536.0),
        (1024, None)
    );
}

#[test]
fn parse_w4_supports_v3_and_v4_models() {
    let tier_json = r#"{"baseline": 0.0, "trees": [[[29, 1.5, 1, 2], [0.5], [-0.5]]]}"#;
    let models: serde_json::Map<String, serde_json::Value> = W4_TIER_KEYS
        .iter()
        .map(|&k| (k.to_string(), serde_json::from_str(tier_json).unwrap()))
        .collect();
    let v4_json = serde_json::json!({
        "version": 4,
        "cap": CAP,
        "features": LAYOUT_FEATURES,
        "models": models,
    })
    .to_string();
    let parsed = parse_w4(&v4_json).expect("v4 30-feature W4 model should parse");
    let mut x = [0.0; LAYOUT_FEATURES.len()];
    x[ROW_CELL_GAPS] = 1.0;
    assert_eq!(parsed.models[0].raw(&x), 0.5);
    x[ROW_CELL_GAPS] = 2.0;
    assert_eq!(parsed.models[0].raw(&x), -0.5);

    // Version 3 cannot reference feature index 29.
    let v3_bad = serde_json::json!({
        "version": 3,
        "cap": CAP,
        "features": FEATURES,
        "models": models,
    })
    .to_string();
    assert!(parse_w4(&v3_bad).is_err());
}

#[test]
fn promote_tier_prevents_sub_16px_truncation_on_boundary_aspects() {
    // 1536 x 20 cropped strip: 768 -> 10px (<16), 1024 -> 13px (<16), 1280 -> 16px (>=16).
    assert_eq!(promote_tier_for_min_patch_side(768, 1536, 20), 1280);
    assert_eq!(promote_tier_for_min_patch_side(1024, 1536, 20), 1280);
    assert_eq!(promote_tier_for_min_patch_side(1280, 1536, 20), 1280);
    // 1536 x 16 cropped strip: only 1536 keeps short side >= 16px.
    assert_eq!(promote_tier_for_min_patch_side(768, 1536, 16), CAP);
    // Normal page stays at chosen tier.
    assert_eq!(promote_tier_for_min_patch_side(768, 1100, 1536), 768);

    // [G-B3] (4096, 83): CAP first-resize is (1536, 31); at 768, bounded_dimensions(4096, 83, 64, 768)
    // truncates 15.5625 -> 15 (< 16!), whereas .round() previously rounded 15.5 -> 16!
    let (cap_w, cap_h) = crate::preprocess::bounded_dimensions(4096, 83, 64, CAP);
    assert_eq!((cap_w, cap_h), (1536, 31));
    assert_eq!(crate::preprocess::bounded_dimensions(4096, 83, 64, 768), (768, 15));
    let promoted_4096 = promote_tier_for_min_patch_side(768, cap_w, cap_h);
    assert_eq!(promoted_4096, 1024);
    assert_eq!(promote_tier_for_min_patch_side(768, 4096, 83), 1024);
    let (tw, th) = crate::preprocess::bounded_dimensions(4096, 83, 64, promoted_4096);
    assert!(tw >= 16 && th >= 16, "promoted (4096, 83) gave ({tw}, {th})");

    // [G-B3] (1500, 23): at 1024, 23 * 1024 / 1500 = 15.701 -> truncates to 15 (< 16!),
    // so both 768 and 1024 must promote to 1280 (where 23 * 1280 / 1500 = 19 >= 16).
    assert_eq!(crate::preprocess::bounded_dimensions(1500, 23, 64, 1024), (1024, 15));
    assert_eq!(promote_tier_for_min_patch_side(768, 1500, 23), 1280);
    assert_eq!(promote_tier_for_min_patch_side(1024, 1500, 23), 1280);
    let (tw2, th2) = crate::preprocess::bounded_dimensions(1500, 23, 64, 1280);
    assert!(tw2 >= 16 && th2 >= 16, "promoted (1500, 23) gave ({tw2}, {th2})");
}

#[test]
fn zero_dimension_images_never_panic_or_produce_nan_or_inf() {
    for (w, h) in [(0u32, 0u32), (0, 2000), (2000, 0)] {
        let empty = RgbImage::new(w, h);
        let sat = saturation(&empty);
        assert_eq!(sat, 0.0);
        assert!(sat.is_finite());

        let s26 = statistics(&empty);
        assert_eq!(s26, [0.0; FEATURES.len()]);
        assert!(s26.iter().all(|v| v.is_finite()));

        let s30 = layout_statistics(&empty);
        assert_eq!(s30, [0.0; LAYOUT_FEATURES.len()]);
        assert!(s30.iter().all(|v| v.is_finite()));

        for r in [
            route(&empty),
            route_adaptive(&empty, Some(Mode::W4), Some(24), None),
            route_adaptive(&empty, Some(Mode::Fast), Some(24), None),
        ] {
            assert_eq!(r.max_dimension, CAP);
            assert!(r.score_768.is_finite());
            assert!(r.score_1024.is_finite());
            assert!(r.line_height_px.is_finite());
            assert!(r.statistics_ms.is_finite());
            assert_eq!(r.prune_patches, None);
            assert!(!r.multicol_tile);
            assert_eq!(r.expected_min_chars, None);
            assert!(!r.gutter_rescued);
        }
    }
}

#[test]
#[ignore = "timing probe"]
fn statistics_breakdown() {
    let page = synthetic(1187, 1536, 0);
    let g = gray(&page);
    let time = |label: &str, f: &mut dyn FnMut()| {
        let started = std::time::Instant::now();
        for _ in 0..10 {
            f();
        }
        eprintln!("{label}: {:.2} ms", started.elapsed().as_secs_f64() * 100.0);
    };
    time("gray", &mut || _ = std::hint::black_box(gray(&page)));
    time("analysis", &mut || {
        _ = std::hint::black_box(resize_gray(&g, 1187, 1536, 791, 1024, Filter::Bilinear))
    });
    time("loss 1024", &mut || {
        _ = std::hint::black_box(resample_loss(&g, 1187, 1536, 1, 1024))
    });
    time("loss 768", &mut || {
        _ = std::hint::black_box(resample_loss(&g, 1187, 1536, 1, 768))
    });
    time("down 768", &mut || {
        _ = std::hint::black_box(resize_gray(&g, 1187, 1536, 593, 768, Filter::Bicubic))
    });
    time("statistics", &mut || _ = std::hint::black_box(statistics(&page)));
    time("trees", &mut || {
        _ = std::hint::black_box(trees().models[0].raw(&statistics(&page)))
    });
}

#[test]
#[ignore = "timing probe"]
fn statistics_profile() {
    let page = synthetic(1187, 1536, 0);
    let _ = route(&page);
    let started = std::time::Instant::now();
    for _ in 0..10 {
        std::hint::black_box(route(&page));
    }
    eprintln!("route: {:.2} ms", started.elapsed().as_secs_f64() * 100.0);
}
