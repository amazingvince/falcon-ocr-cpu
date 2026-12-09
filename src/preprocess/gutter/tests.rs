//! Unit tests for 3-zone multi-column gutter detection, ink guards, and gap-clamped padding.
use super::*;

/// Fill a rectangle `[x0..x1) x [y0..y1)` with synthetic dark text-like stripes on paper.
fn draw_text_block(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, line_pitch: u32) {
    let ink = image::Rgb([22, 24, 28]);
    for y in y0..y1 {
        if y % line_pitch < (line_pitch / 2).max(2) {
            for x in x0..x1 {
                if x % 5 != 0 {
                    img.put_pixel(x, y, ink);
                }
            }
        }
    }
}

#[test]
fn normal_prose_returns_no_splits() {
    let mut img = RgbImage::from_pixel(1200, 1500, image::Rgb([250, 248, 244]));
    draw_text_block(&mut img, 80, 150, 560, 1350, 12);
    draw_text_block(&mut img, 640, 150, 1120, 1350, 12);
    let cfg = GutterSplitConfig::default();
    assert!(plan_gutter_tiles(&img, 14.0, &cfg).is_empty());
    assert!(plan_gutter_tiles(&img, 9.2, &cfg).is_empty());
    assert!(plan_gutter_tiles(&img, 0.0, &cfg).is_empty());
    assert!(plan_gutter_tiles(&img, f64::NAN, &cfg).is_empty());
}

#[test]
fn two_column_dense_newspaper_splits_left_to_right_with_padding() {
    let mut img = RgbImage::from_pixel(1200, 1536, image::Rgb([248, 246, 240]));
    // Pure two dense columns separated by a 40 px central gutter [580..620) with no spanning header/footer.
    draw_text_block(&mut img, 60, 160, 580, 1380, 8);
    draw_text_block(&mut img, 620, 160, 1140, 1380, 8);

    let cfg = GutterSplitConfig::default();
    let crops = plan_gutter_tiles(&img, 7.5, &cfg);
    assert_eq!(crops.len(), 2, "expected 2 column tiles, got {crops:?}");
    assert_eq!(crops[0].x, 0);
    assert!(crops[0].width > 580 && crops[0].x + crops[0].width <= 1200);
    assert!(crops[1].x < 620 && crops[1].x > 0);
    assert_eq!(crops[1].x + crops[1].width, 1200);
    assert!(crops[0].x < crops[1].x, "crops must be ordered left-to-right");
    assert!(crops.iter().all(|c| c.y == 0 && c.height == 1536));

    let tiles = crop_tiles(&img, &crops);
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].dimensions(), (crops[0].width, crops[0].height));
    assert_eq!(tiles[1].dimensions(), (crops[1].width, crops[1].height));
}

#[test]
fn two_column_newspaper_with_masthead_and_footer_produces_three_zone_crops() {
    let mut img = RgbImage::from_pixel(1000, 1400, image::Rgb([249, 248, 244]));
    // Spanning top masthead (y = 40..140 crossing center x = 500).
    draw_text_block(&mut img, 60, 40, 940, 140, 10);
    // Two dense columns separated by a 40 px central gutter [480..520) around x = 500.
    draw_text_block(&mut img, 50, 180, 480, 1260, 8);
    draw_text_block(&mut img, 520, 180, 950, 1260, 8);
    // Spanning bottom summary bar (y = 1300..1360 crossing center x = 500).
    draw_text_block(&mut img, 60, 1300, 940, 1360, 10);

    let cfg = GutterSplitConfig::default();
    let zones = plan_gutter_zones(&img, 7.5, &cfg);
    assert!(zones.len() <= cfg.max_tiles);
    assert_eq!(
        zones.iter().map(|z| z.zone).collect::<Vec<_>>(),
        vec![
            ZoneKind::TopHeader,
            ZoneKind::Column,
            ZoneKind::Column,
            ZoneKind::BottomFooter,
        ],
        "expected [TopHeader, Column, Column, BottomFooter], got {zones:?}"
    );

    let crops = plan_gutter_tiles(&img, 7.5, &cfg);
    assert_eq!(crops.len(), 4, "expected 4 ordered crops, got {crops:?}");
    let [top_masthead, left_col, right_col, bottom_summary] = [crops[0], crops[1], crops[2], crops[3]];

    // Top masthead is full-width and encloses [40..140) without vertical slicing.
    assert_eq!((top_masthead.x, top_masthead.y, top_masthead.width), (0, 0, 1000));
    assert!(top_masthead.height >= 140 && top_masthead.height <= 180);

    // Columns are left-to-right and bounded vertically between masthead and bottom bar.
    assert_eq!(left_col.x, 0);
    assert!(left_col.width > 480 && left_col.width < 1000);
    assert!(right_col.x < 520 && right_col.x > 0);
    assert_eq!(right_col.x + right_col.width, 1000);
    assert!(left_col.x < right_col.x);
    for col in [left_col, right_col] {
        assert!(col.y >= 135 && col.y <= 180, "column top {} must clear masthead", col.y);
        assert!(
            col.y + col.height <= 1300 && col.y + col.height >= 1260,
            "column bottom {} must stop before summary bar",
            col.y + col.height
        );
    }

    // Bottom summary bar is full-width and encloses [1300..1360) without vertical slicing.
    assert_eq!(bottom_summary.x, 0);
    assert_eq!(bottom_summary.width, 1000);
    assert!(bottom_summary.y <= 1300 && bottom_summary.y >= 1260);
    assert_eq!(bottom_summary.y + bottom_summary.height, 1400);
}

#[test]
fn header_only_and_footer_only_two_column_pages_emit_three_ordered_crops() {
    let cfg = GutterSplitConfig::default();

    // Header-only 2-column page -> [TopHeader, Column, Column].
    let mut header_only = RgbImage::from_pixel(1000, 1400, image::Rgb([250, 250, 248]));
    draw_text_block(&mut header_only, 60, 40, 940, 140, 10);
    draw_text_block(&mut header_only, 50, 180, 480, 1340, 8);
    draw_text_block(&mut header_only, 520, 180, 950, 1340, 8);
    let h_zones = plan_gutter_zones(&header_only, 7.5, &cfg);
    assert_eq!(
        h_zones.iter().map(|z| z.zone).collect::<Vec<_>>(),
        vec![ZoneKind::TopHeader, ZoneKind::Column, ZoneKind::Column]
    );
    assert_eq!(h_zones[1].crop.y + h_zones[1].crop.height, 1400);

    // Footer-only 2-column page -> [Column, Column, BottomFooter].
    let mut footer_only = RgbImage::from_pixel(1000, 1400, image::Rgb([250, 250, 248]));
    draw_text_block(&mut footer_only, 50, 80, 480, 1260, 8);
    draw_text_block(&mut footer_only, 520, 80, 950, 1260, 8);
    draw_text_block(&mut footer_only, 60, 1300, 940, 1360, 10);
    let f_zones = plan_gutter_zones(&footer_only, 7.5, &cfg);
    assert_eq!(
        f_zones.iter().map(|z| z.zone).collect::<Vec<_>>(),
        vec![ZoneKind::Column, ZoneKind::Column, ZoneKind::BottomFooter]
    );
    assert_eq!(f_zones[0].crop.y, 0);
}

#[test]
fn three_column_dense_page_splits_into_three_ordered_crops() {
    let mut img = RgbImage::from_pixel(1500, 1536, image::Rgb([252, 252, 250]));
    // Three columns with ~36 px gutters around x=500 and x=1000.
    draw_text_block(&mut img, 50, 140, 482, 1400, 8);
    draw_text_block(&mut img, 518, 140, 982, 1400, 8);
    draw_text_block(&mut img, 1018, 140, 1450, 1400, 8);

    let cfg = GutterSplitConfig::default();
    let crops = plan_gutter_tiles(&img, 7.2, &cfg);
    assert_eq!(crops.len(), 3, "expected 3 column tiles, got {crops:?}");
    assert_eq!(crops[0].x, 0);
    assert!(crops[0].width >= 482);
    assert!(crops[1].x <= 518 && crops[1].x + crops[1].width >= 982);
    assert!(crops[2].x <= 1018 && crops[2].x + crops[2].width == 1500);
    assert!(crops[0].x < crops[1].x && crops[1].x < crops[2].x);

    // A short heading crosses only the first gutter in the body.
    draw_text_block(&mut img, 440, 744, 560, 756, 8);
    let crops = plan_gutter_tiles(&img, 7.2, &cfg);
    assert_eq!(crops.len(), 2);
    assert!(crops[0].width >= 982);
    assert!(crops[1].x <= 1018);
}

#[test]
fn spanning_horizontal_table_rules_reject_vertical_split() {
    let mut img = RgbImage::from_pixel(1200, 1500, image::Rgb([250, 250, 250]));
    // Two text columns separated by a center gap, BUT a dense table grid draws
    // 1-px horizontal rules every 10 px across the entire width (> 6% of rows).
    draw_text_block(&mut img, 80, 150, 560, 1350, 8);
    draw_text_block(&mut img, 640, 150, 1120, 1350, 8);
    for y in (200..1300).step_by(10) {
        for x in 80..1120 {
            img.put_pixel(x, y, image::Rgb([30, 30, 30]));
        }
    }

    let cfg = GutterSplitConfig::default();
    let crops = plan_gutter_tiles(&img, 7.5, &cfg);
    assert!(
        crops.is_empty(),
        "spanning horizontal rules must reject vertical split, got {crops:?}"
    );
}

#[test]
fn single_column_ultra_tall_two_section_page_splits_horizontally() {
    let mut img = RgbImage::from_pixel(1000, 2200, image::Rgb([249, 249, 247]));
    // Wide single-column content (spans across 50%, so no vertical gutter)
    // split cleanly around y = 1080..1140 into two stacked sections.
    draw_text_block(&mut img, 80, 120, 920, 1080, 8);
    draw_text_block(&mut img, 80, 1140, 920, 2080, 8);

    let cfg = GutterSplitConfig::default();
    let crops = plan_gutter_tiles(&img, 7.8, &cfg);
    assert_eq!(crops.len(), 2, "expected 2 horizontal band tiles, got {crops:?}");
    assert_eq!(crops[0].x, 0);
    assert_eq!(crops[0].width, 1000);
    assert_eq!(crops[0].y, 0);
    assert!(crops[0].height >= 1080);
    assert_eq!(crops[1].x, 0);
    assert_eq!(crops[1].width, 1000);
    assert!(crops[1].y < 1140 && crops[1].y > 0);
    assert_eq!(crops[1].y + crops[1].height, 2200);
    assert!(crops[0].y < crops[1].y, "bands must be ordered top-to-bottom");
}

#[test]
fn dark_background_and_tiny_images_never_split() {
    let mut dark = RgbImage::from_pixel(1200, 1500, image::Rgb([35, 35, 40]));
    for y in 200..1300 {
        for x in 100..500 {
            dark.put_pixel(x, y, image::Rgb([240, 240, 240]));
        }
        for x in 700..1100 {
            dark.put_pixel(x, y, image::Rgb([240, 240, 240]));
        }
    }
    let cfg = GutterSplitConfig::default();
    assert!(plan_gutter_tiles(&dark, 7.5, &cfg).is_empty());

    let tiny = RgbImage::from_pixel(400, 800, image::Rgb([250, 250, 250]));
    assert!(plan_gutter_tiles(&tiny, 7.5, &cfg).is_empty());
}

#[test]
fn blank_and_half_blank_pages_never_split_into_blank_tiles() {
    let cfg = GutterSplitConfig::default();

    // 1. Completely blank white page (vertical + tall horizontal).
    let blank = RgbImage::from_pixel(1200, 2200, image::Rgb([252, 252, 250]));
    assert!(plan_gutter_tiles(&blank, 7.0, &cfg).is_empty());

    // 2. Single narrow column on the left with wide blank right margin.
    let mut left_only = RgbImage::from_pixel(1200, 1536, image::Rgb([250, 250, 248]));
    draw_text_block(&mut left_only, 80, 140, 440, 1400, 8);
    assert!(
        plan_gutter_tiles(&left_only, 7.0, &cfg).is_empty(),
        "half-blank single-column page must not split off blank margin"
    );

    // 3. Tall single-column page with text only in the top third and blank bottom two-thirds.
    let mut top_only_tall = RgbImage::from_pixel(1000, 2200, image::Rgb([250, 250, 248]));
    draw_text_block(&mut top_only_tall, 80, 120, 920, 700, 8);
    assert!(
        plan_gutter_tiles(&top_only_tall, 7.0, &cfg).is_empty(),
        "half-blank tall page must not split off blank lower half"
    );
}

#[test]
fn narrow_gutter_and_header_footer_gaps_clamp_padding_without_slicing_ink() {
    // 600 x 1000 page with:
    // - Top masthead ink on y = 32..116 (112..116 is ink), tight 10-px blank gap [116..126)
    // - Two columns x = 40..295 and x = 305..560 separated by a tight 10-px gutter [295..305)
    //   with ink running y = 126..872 (126 % 6 == 0, 870..872 is ink)
    // - Tight 8-px blank gap [872..880), bottom footer ink starting at y = 880 (880 % 8 == 0)
    let mut img = RgbImage::from_pixel(600, 1000, image::Rgb([250, 250, 248]));
    draw_text_block(&mut img, 40, 32, 560, 116, 8);
    draw_text_block(&mut img, 40, 126, 295, 872, 6);
    draw_text_block(&mut img, 305, 126, 560, 872, 6);
    draw_text_block(&mut img, 40, 880, 560, 950, 8);

    let cfg = GutterSplitConfig {
        max_line_height_px: 9.2,
        max_tiles: 4,
        pad_px: 16,
    };
    let zones = plan_gutter_zones(&img, 7.0, &cfg);
    assert_eq!(zones.len(), 4, "expected 4 zones, got {zones:?}");
    let [top, left_col, right_col, bot] = [zones[0].crop, zones[1].crop, zones[2].crop, zones[3].crop];

    // TopHeader must NOT reach into column ink starting at y = 126.
    assert!(
        top.height >= 116 && top.height <= 126,
        "top header height {} must stay inside [116..=126]",
        top.height
    );
    // Columns must NOT reach into masthead (y < 116), footer (y >= 880), or neighbor column ink!
    assert!(
        left_col.y >= 116 && left_col.y <= 126,
        "left_col.y={} must stay in [116..=126]",
        left_col.y
    );
    assert!(
        left_col.y + left_col.height >= 872 && left_col.y + left_col.height <= 880,
        "left_col bottom {} must stay in [872..=880]",
        left_col.y + left_col.height
    );
    assert!(
        left_col.x + left_col.width >= 295 && left_col.x + left_col.width <= 305,
        "left_col right {} must stay inside narrow gutter [295..=305]",
        left_col.x + left_col.width
    );
    assert!(
        right_col.x >= 295 && right_col.x <= 305,
        "right_col.x={} must stay inside narrow gutter [295..=305]",
        right_col.x
    );
    // BottomFooter must NOT reach into column ink ending at y = 872.
    assert!(
        bot.y >= 872 && bot.y <= 880,
        "bottom footer y={} must stay inside [872..=880]",
        bot.y
    );
}

#[test]
fn max_tiles_budget_and_aspect_ratio_guard_are_strictly_enforced() {
    // 3-column newspaper WITH spanning top header AND spanning bottom footer (up to 5 potential zones).
    let mut img = RgbImage::from_pixel(1500, 1536, image::Rgb([250, 250, 248]));
    draw_text_block(&mut img, 60, 40, 1440, 150, 10);
    draw_text_block(&mut img, 50, 200, 480, 1320, 8);
    draw_text_block(&mut img, 520, 200, 980, 1320, 8);
    draw_text_block(&mut img, 1020, 200, 1450, 1320, 8);
    draw_text_block(&mut img, 60, 1370, 1440, 1480, 10);

    for max_tiles in [0usize, 1] {
        let cfg = GutterSplitConfig {
            max_tiles,
            ..GutterSplitConfig::default()
        };
        assert!(plan_gutter_zones(&img, 7.2, &cfg).is_empty());
    }

    for max_tiles in [2usize, 3, 4, 5] {
        let cfg = GutterSplitConfig {
            max_tiles,
            ..GutterSplitConfig::default()
        };
        let zones = plan_gutter_zones(&img, 7.2, &cfg);
        assert!(
            zones.len() >= 2 && zones.len() <= max_tiles,
            "max_tiles={max_tiles} violated by {} zones: {zones:?}",
            zones.len()
        );
    }

    // Direct check of 200:1 aspect ratio rejection in validate_planned_tiles.
    let extreme = [
        PlannedTile {
            zone: ZoneKind::HorizontalBand,
            crop: Crop {
                x: 0,
                y: 0,
                width: 4000,
                height: 18,
                first_width: 4000,
                first_height: 1000,
            },
        },
        PlannedTile {
            zone: ZoneKind::HorizontalBand,
            crop: Crop {
                x: 0,
                y: 18,
                width: 4000,
                height: 982,
                first_width: 4000,
                first_height: 1000,
            },
        },
    ];
    assert!(!validate_planned_tiles(&extreme, 4));
}

#[test]
fn should_tile_multicol_page_gates_on_size_gutters_line_height_and_ink() {
    assert!(should_tile_multicol_page(1200, 1500, 2.0, 9.0, 0.06));
    assert!(should_tile_multicol_page(900, 900, 3.5, 12.4, 0.055));
    // Reject too small, too few gutters, legible/non-positive line height, sparse ink, or NaN.
    assert!(!should_tile_multicol_page(899, 1500, 2.5, 9.0, 0.08));
    assert!(!should_tile_multicol_page(1200, 899, 2.5, 9.0, 0.08));
    assert!(!should_tile_multicol_page(1200, 1500, 1.9, 9.0, 0.08));
    assert!(!should_tile_multicol_page(1200, 1500, 2.5, 12.5, 0.08));
    assert!(!should_tile_multicol_page(1200, 1500, 2.5, 0.0, 0.08));
    assert!(!should_tile_multicol_page(1200, 1500, 2.5, 9.0, 0.054));
    assert!(!should_tile_multicol_page(1200, 1500, f64::NAN, 9.0, 0.08));
    assert!(!should_tile_multicol_page(1200, 1500, 2.5, f64::INFINITY, 0.08));
}

#[test]
fn expected_min_non_ws_chars_separates_sparse_prose_and_dense_multicol() {
    // Sparse / short / small / non-finite pages must return 0.
    assert_eq!(expected_min_non_ws_chars(1200, 1536, 0.08, 27.9, 0.55), 0);
    assert_eq!(expected_min_non_ws_chars(1200, 1536, 0.08, 40.0, 0.41), 0);
    assert_eq!(expected_min_non_ws_chars(1200, 1536, 0.054, 40.0, 0.55), 0);
    assert_eq!(expected_min_non_ws_chars(699, 1200, 0.10, 55.0, 0.65), 0);
    assert_eq!(expected_min_non_ws_chars(1200, 1536, f64::NAN, 55.0, 0.65), 0);

    // Normal 1-page ~3,200-char prose stays <= 1,400 (< 45% of true chars).
    let prose_portrait = expected_min_non_ws_chars(1085, 1536, 0.07, 38.0, 0.55);
    let prose_square = expected_min_non_ws_chars(1536, 1536, 0.07, 38.0, 0.55);
    assert!(
        prose_portrait > 0 && prose_portrait <= 1400,
        "prose_portrait={prose_portrait}"
    );
    assert!(prose_square <= 1400, "prose_square={prose_square}");

    // 6-column ~13,692-char newspaper yields >= 5,500 while staying well below 13,692.
    let news_min = expected_min_non_ws_chars(1000, 1400, 0.10, 55.0, 0.65);
    let news_std = expected_min_non_ws_chars(1100, 1536, 0.10, 55.0, 0.65);
    let news_heavy = expected_min_non_ws_chars(1200, 1536, 0.14, 75.0, 0.78);
    assert!((5500..13_692).contains(&news_min), "news_min={news_min}");
    assert!((5500..13_692).contains(&news_std), "news_std={news_std}");
    assert!((5500..11_000).contains(&news_heavy), "news_heavy={news_heavy}");
}
