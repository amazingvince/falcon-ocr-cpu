//! Fast adaptive sub-page gutter and horizontal-band tiler for ultra-dense pages.
//!
//! When a multi-column newspaper or tall stacked financial statement would shrink
//! below ~9.2 px line height at the 1536 px cap, splitting along clean interior
//! whitespace gutters (or horizontal section bands on tall single-column pages)
//! preserves legible character resolution without cutting through tables or ink.

use super::{Crop, luma};
use image::RgbImage;

/// Minimum image side (in pixels) eligible for sub-page gutter tiling.
const MIN_PAGE_SIDE: u32 = 512;
/// Minimum crop side (in pixels) required for every emitted tile.
const MIN_TILE_SIDE_PX: u32 = 16;
/// Maximum aspect ratio (`long / short <= 200`) accepted by [`super::prepare_rgb`].
const MAX_TILE_ASPECT_RATIO: u64 = 200;
/// Maximum sampling steps along either axis for luminance statistics.
const MAX_GRID_STEPS: u32 = 512;
/// Minimum 75th-percentile paper luma required to treat a page as light-background.
const LIGHT_BACKGROUND: u8 = 160;
/// Maximum luma drop below estimated paper background still classified as paper.
const PAPER_TOLERANCE: u8 = 22;
/// Minimum luma drop below estimated paper background required to count a pixel as real ink.
const INK_DROP: u8 = 28;
/// Minimum per-mille (`0.5%`) of dark ink pixels required on both sides of any split.
const MIN_ZONE_INK_MILLE: u64 = 5;

/// Top percentage bound of the central band used for vertical gutter detection.
const V_BAND_TOP_PCT: u64 = 12;
/// Bottom percentage bound of the central band used for vertical gutter detection.
const V_BAND_BOT_PCT: u64 = 88;
/// Left percentage bound of the interior search zone for vertical gutters.
const V_SEARCH_LEFT_PCT: u64 = 20;
/// Right percentage bound of the interior search zone for vertical gutters.
const V_SEARCH_RIGHT_PCT: u64 = 80;
/// Required per-mille fraction of paper-background rows inside a vertical gutter.
const V_PAPER_MILLE: u64 = 975;
/// Minimum vertical gutter width divisor (`width / 75`).
const V_MIN_GUTTER_DIV: u32 = 75;
/// Hard floor on vertical gutter width in pixels.
const V_MIN_GUTTER_PX: u32 = 8;
/// Maximum percentage of central-band rows allowed to draw continuous ink across a gutter center.
const MAX_SPAN_RULE_PCT: u64 = 6;

/// Minimum tile share percentage along the split axis (`22%`).
const MIN_TILE_SHARE_PCT: u64 = 22;

/// Top percentage height anchor from which we scan upward to locate spanning header ink.
const V_ZONE_SCAN_TOP_PCT: u64 = 18;
/// Bottom percentage height anchor from which we scan downward to locate spanning footer ink.
const V_ZONE_SCAN_BOT_PCT: u64 = 82;
/// Minimum vertical extent (in pixels) required to emit a spanning header or footer zone.
const MIN_SPAN_ZONE_HEIGHT: u32 = 32;
/// Minimum gutter-blocking rows that count as spanning ink.
const MIN_SPAN_INK_ROWS: usize = 4;
/// Minimum dark pixels inside the gutter probe on a row to treat that row as blocking the gutter.
const MIN_GUTTER_ROW_INK_PX: usize = 2;
/// Minimum half-width in pixels for the gutter-center row probe.
const GUTTER_PROBE_HALF_MIN: u32 = 3;
/// Maximum half-width in pixels for the gutter-center row probe.
const GUTTER_PROBE_HALF_MAX: u32 = 6;

/// Numerator for the tall-page aspect ratio threshold (`height * 10 > width * 17`).
const H_TALL_NUM: u64 = 10;
/// Denominator for the tall-page aspect ratio threshold (`height * 10 > width * 17`).
const H_TALL_DEN: u64 = 17;
/// Top percentage bound of the interior search zone for horizontal whitespace bands.
const H_BAND_TOP_PCT: u64 = 22;
/// Bottom percentage bound of the interior search zone for horizontal whitespace bands.
const H_BAND_BOT_PCT: u64 = 78;
/// Left percentage bound of the horizontal band width check.
const H_SEARCH_LEFT_PCT: u64 = 8;
/// Right percentage bound of the horizontal band width check.
const H_SEARCH_RIGHT_PCT: u64 = 92;
/// Required per-mille fraction of paper-background columns in a horizontal band.
const H_PAPER_MILLE: u64 = 985;
/// Minimum horizontal band height divisor (`height / 80`).
const H_MIN_BAND_DIV: u32 = 80;
/// Hard floor on horizontal band height in pixels.
const H_MIN_BAND_PX: u32 = 10;

/// Configuration for adaptive sub-page gutter and horizontal-band tiling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GutterSplitConfig {
    /// Only consider splitting when estimated line height at the 1536 px cap is strictly below this threshold.
    pub max_line_height_px: f64,
    /// Maximum number of tiles to split a single page into (must be `>= 2` to split).
    pub max_tiles: usize,
    /// Maximum overlap padding in pixels added around each split boundary (clamped to half the gap width).
    pub pad_px: u32,
}

impl Default for GutterSplitConfig {
    fn default() -> Self {
        Self {
            max_line_height_px: 9.2,
            max_tiles: 4,
            pad_px: 16,
        }
    }
}

/// Candidate interior whitespace gap along either the horizontal or vertical axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WhitespaceGap {
    /// Center coordinate of the whitespace valley in source pixels.
    center: u32,
    /// Verified paper width or height of the contiguous whitespace valley in source pixels.
    span: u32,
}

/// Reading-order zone role for a planned sub-page tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneKind {
    /// Full-width spanning header or masthead above the multi-column body.
    TopHeader,
    /// Vertical column tile restricted to the open-gutter body `[y_body_start..y_body_end)`.
    Column,
    /// Full-width spanning footer or summary bar below the multi-column body.
    BottomFooter,
    /// Full-width horizontal band on a tall single-column page.
    HorizontalBand,
}

/// A planned sub-page tile paired with its reading-order [`ZoneKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedTile {
    /// Reading-order zone classification for this tile.
    pub zone: ZoneKind,
    /// Crop rectangle in first-resized page pixel coordinates.
    pub crop: Crop,
}

/// Plan reading-order sub-page [`Crop`] tiles when a dense page would crush text below
/// `config.max_line_height_px` at the 1536 px cap.
///
/// When interior column gutters exist, spans above and/or below the open-gutter
/// interval (`[y_col_top..y_col_bot)`) that hold significant spanning ink are
/// emitted as full-width top header / bottom footer crops before/after the
/// vertically restricted columns: `[top_header?, col_1, col_2, ..., bottom_footer?]`.
///
/// Returns an empty `Vec` (leaving the whole-page path active) whenever the page is already
/// legible, too small (`< 512` px on either side), dark/inverted (`p75 < 160`), blank/margin-only,
/// or lacks clean interior gutters / tall-page horizontal whitespace bands.
pub fn plan_gutter_tiles(image: &RgbImage, line_height_px_at_cap: f64, config: &GutterSplitConfig) -> Vec<Crop> {
    plan_gutter_zones(image, line_height_px_at_cap, config)
        .into_iter()
        .map(|tile| tile.crop)
        .collect()
}

/// Plan reading-order [`PlannedTile`] entries (zone classification + [`Crop`])
/// when a dense page would crush text below `config.max_line_height_px` at the 1536 px cap.
pub fn plan_gutter_zones(image: &RgbImage, line_height_px_at_cap: f64, config: &GutterSplitConfig) -> Vec<PlannedTile> {
    if !(line_height_px_at_cap > 0.0 && line_height_px_at_cap < config.max_line_height_px) {
        return Vec::new();
    }
    let (width, height) = image.dimensions();
    if width < MIN_PAGE_SIDE || height < MIN_PAGE_SIDE || config.max_tiles < 2 {
        return Vec::new();
    }

    let step_x = width.div_ceil(MAX_GRID_STEPS).max(1);
    let step_y = height.div_ceil(MAX_GRID_STEPS).max(1);
    let raw = image.as_raw();
    let Some(bg) = estimate_paper_background(raw, width, height, step_x, step_y) else {
        return Vec::new();
    };
    if bg < LIGHT_BACKGROUND {
        return Vec::new();
    }
    let paper_thresh = bg.saturating_sub(PAPER_TOLERANCE);
    let ink_thresh = bg.saturating_sub(INK_DROP);
    let max_splits = config.max_tiles - 1;

    let v_candidates = find_vertical_candidates(raw, width, height, step_x, step_y, paper_thresh);
    if !v_candidates.is_empty() {
        let tiles = build_three_zone_column_tiles(
            raw,
            width,
            height,
            step_x,
            step_y,
            &v_candidates,
            config,
            paper_thresh,
            ink_thresh,
        );
        if validate_planned_tiles(&tiles, config.max_tiles) {
            return tiles;
        }
    }

    if (height as u64) * H_TALL_NUM > (width as u64) * H_TALL_DEN {
        let mut h_splits = find_horizontal_splits(raw, width, height, step_x, step_y, paper_thresh, max_splits);
        filter_horizontal_splits_by_ink(raw, width, height, step_x, step_y, ink_thresh, &mut h_splits);
        if !h_splits.is_empty() {
            let tiles = build_horizontal_band_tiles(width, height, &h_splits, config.pad_px);
            if validate_planned_tiles(&tiles, config.max_tiles) {
                return tiles;
            }
        }
    }

    Vec::new()
}

/// Return `true` when a dense, multi-column full page has tiny text that
/// benefits from sub-page column tiling.
///
/// Triggers when `width >= 900`, `height >= 900`, `col_gutter_valleys >= 2.0`,
/// `0.0 < line_height_px < 12.5`, and `ink_ratio >= 0.055`.
pub fn should_tile_multicol_page(
    width: u32,
    height: u32,
    col_gutter_valleys: f64,
    line_height_px: f64,
    ink_ratio: f64,
) -> bool {
    width >= 900
        && height >= 900
        && col_gutter_valleys.is_finite()
        && col_gutter_valleys >= 2.0
        && line_height_px.is_finite()
        && line_height_px > 0.0
        && line_height_px < 12.5
        && ink_ratio.is_finite()
        && ink_ratio >= 0.055
}

/// Conservative lower bound on expected non-whitespace characters for dense
/// multi-line text pages so silent early-`Eos` column or half-page drops can
/// be flagged without false positives on slides, diagrams, or sparse pages.
///
/// Returns `0` unless `lines >= 28.0`, `row_coverage >= 0.42`,
/// `ink_ratio >= 0.055`, and `width.min(height) >= 700`.
pub fn expected_min_non_ws_chars(width: u32, height: u32, ink_ratio: f64, lines: f64, row_coverage: f64) -> usize {
    if !ink_ratio.is_finite() || !lines.is_finite() || !row_coverage.is_finite() {
        return 0;
    }
    if !(lines >= 28.0 && row_coverage >= 0.42 && ink_ratio >= 0.055 && width.min(height) >= 700) {
        return 0;
    }
    let eff_ink = ink_ratio.min(0.115);
    let ink_pixels = (width as f64) * (height as f64) * eff_ink;
    let line_factor = ((lines - 28.0) / 27.0).clamp(0.0, 1.35);
    let cov_factor = ((row_coverage - 0.42) / 0.23).clamp(0.0, 1.25);
    let ink_factor = ((ink_ratio - 0.055) / 0.045).clamp(0.0, 1.25);
    let dense_score = (line_factor * cov_factor * ink_factor).clamp(0.0, 1.05);
    let chars_per_ink_px = 0.006 + 0.034 * dense_score;
    (ink_pixels * chars_per_ink_px).floor() as usize
}

/// Materialize sub-page [`RgbImage`] tiles for a planned slice of [`Crop`] rectangles.
pub fn crop_tiles(image: &RgbImage, tiles: &[Crop]) -> Vec<RgbImage> {
    let (img_w, img_h) = image.dimensions();
    tiles
        .iter()
        .map(|tile| {
            let x = tile.x.min(img_w);
            let y = tile.y.min(img_h);
            let w = tile.width.min(img_w - x);
            let h = tile.height.min(img_h - y);
            image::imageops::crop_imm(image, x, y, w, h).to_image()
        })
        .collect()
}

/// Verify that `tiles` is non-trivial (`2..=max_tiles`) and every tile meets
/// `preprocess`'s minimum patch size (`>= 16` px) and `200:1` aspect-ratio limit.
fn validate_planned_tiles(tiles: &[PlannedTile], max_tiles: usize) -> bool {
    if tiles.len() < 2 || tiles.len() > max_tiles {
        return false;
    }
    tiles.iter().all(|tile| {
        let w = u64::from(tile.crop.width);
        let h = u64::from(tile.crop.height);
        w >= u64::from(MIN_TILE_SIDE_PX)
            && h >= u64::from(MIN_TILE_SIDE_PX)
            && w <= h * MAX_TILE_ASPECT_RATIO
            && h <= w * MAX_TILE_ASPECT_RATIO
    })
}

/// Return `true` when `[x0..x1) x [y0..y1)` contains at least `0.5%` dark ink
/// pixels (`luma <= ink_thresh`) on the `(step_x, step_y)` sampling grid.
#[allow(clippy::too_many_arguments)]
fn rect_has_min_ink(
    raw: &[u8],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    step_x: u32,
    step_y: u32,
    ink_thresh: u8,
) -> bool {
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let row_stride = width as usize * 3;
    let mut total = 0u64;
    let mut ink = 0u64;
    let mut y = y0;
    while y < y1 {
        let row_off = y as usize * row_stride;
        let mut x = x0;
        while x < x1 {
            let px = row_off + x as usize * 3;
            if luma(&raw[px..px + 3]) <= ink_thresh {
                ink += 1;
            }
            total += 1;
            x += step_x;
        }
        y += step_y;
    }
    total > 0 && ink * 1000 >= total * MIN_ZONE_INK_MILLE
}

/// Drop any vertical split whose adjacent left or right column within `[y0..y1)`
/// lacks at least `0.5%` dark ink (`luma <= ink_thresh`).
#[allow(clippy::too_many_arguments)]
fn filter_vertical_splits_by_ink(
    raw: &[u8],
    width: u32,
    y0: u32,
    y1: u32,
    step_x: u32,
    step_y: u32,
    ink_thresh: u8,
    splits: &mut Vec<WhitespaceGap>,
) {
    loop {
        let mut drop_idx = None;
        for i in 0..splits.len() {
            let prev_x = if i == 0 { 0 } else { splits[i - 1].center };
            let cur_x = splits[i].center;
            let next_x = if i + 1 == splits.len() {
                width
            } else {
                splits[i + 1].center
            };
            if !rect_has_min_ink(raw, width, prev_x, y0, cur_x, y1, step_x, step_y, ink_thresh)
                || !rect_has_min_ink(raw, width, cur_x, y0, next_x, y1, step_x, step_y, ink_thresh)
            {
                drop_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = drop_idx {
            splits.remove(idx);
        } else {
            break;
        }
    }
}

/// Drop any horizontal split whose adjacent upper or lower band lacks at least
/// `0.5%` dark ink (`luma <= ink_thresh`).
fn filter_horizontal_splits_by_ink(
    raw: &[u8],
    width: u32,
    height: u32,
    step_x: u32,
    step_y: u32,
    ink_thresh: u8,
    splits: &mut Vec<WhitespaceGap>,
) {
    loop {
        let mut drop_idx = None;
        for i in 0..splits.len() {
            let prev_y = if i == 0 { 0 } else { splits[i - 1].center };
            let cur_y = splits[i].center;
            let next_y = if i + 1 == splits.len() {
                height
            } else {
                splits[i + 1].center
            };
            if !rect_has_min_ink(raw, width, 0, prev_y, width, cur_y, step_x, step_y, ink_thresh)
                || !rect_has_min_ink(raw, width, 0, cur_y, width, next_y, step_x, step_y, ink_thresh)
            {
                drop_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = drop_idx {
            splits.remove(idx);
        } else {
            break;
        }
    }
}

/// Estimate the 75th-percentile luma across a `<= 512 x 512` strided pixel grid.
fn estimate_paper_background(raw: &[u8], width: u32, height: u32, step_x: u32, step_y: u32) -> Option<u8> {
    let row_stride = width as usize * 3;
    let mut hist = [0u64; 256];
    let mut total = 0u64;
    let mut y = 0u32;
    while y < height {
        let row_off = y as usize * row_stride;
        let mut x = 0u32;
        while x < width {
            let px = row_off + x as usize * 3;
            hist[luma(&raw[px..px + 3]) as usize] += 1;
            total += 1;
            x += step_x;
        }
        y += step_y;
    }
    if total == 0 {
        return None;
    }
    let rank = total * 3 / 4;
    let mut below = 0u64;
    hist.iter()
        .position(|&count| {
            below += count;
            below > rank
        })
        .map(|idx| idx as u8)
}

/// Detect candidate vertical column gutters inside `[20%..80%]` width over the central `[12%..88%]` height band.
fn find_vertical_candidates(
    raw: &[u8],
    width: u32,
    height: u32,
    step_x: u32,
    step_y: u32,
    paper_thresh: u8,
) -> Vec<WhitespaceGap> {
    let y_lo = ((height as u64 * V_BAND_TOP_PCT) / 100) as u32;
    let y_hi = ((height as u64 * V_BAND_BOT_PCT) / 100) as u32;
    let x_lo = ((width as u64 * V_SEARCH_LEFT_PCT) / 100) as u32;
    let x_hi = ((width as u64 * V_SEARCH_RIGHT_PCT) / 100) as u32;
    if y_hi <= y_lo || x_hi <= x_lo {
        return Vec::new();
    }

    let sy_lo = y_lo.div_ceil(step_y) as usize;
    let sy_hi = y_hi.div_ceil(step_y).min(MAX_GRID_STEPS) as usize;
    let sx_lo = x_lo.div_ceil(step_x) as usize;
    let sx_hi = x_hi.div_ceil(step_x).min(MAX_GRID_STEPS) as usize;
    if sy_hi <= sy_lo || sx_hi <= sx_lo {
        return Vec::new();
    }

    let n_band_rows = (sy_hi - sy_lo) as u64;
    let row_stride = width as usize * 3;
    let mut col_paper = [0u32; MAX_GRID_STEPS as usize];

    for sy in sy_lo..sy_hi {
        let row_off = (sy as u32 * step_y) as usize * row_stride;
        for (sx, slot) in col_paper.iter_mut().enumerate().take(sx_hi).skip(sx_lo) {
            let px = row_off + (sx as u32 * step_x) as usize * 3;
            if luma(&raw[px..px + 3]) >= paper_thresh {
                *slot += 1;
            }
        }
    }

    let min_gutter_w = (width / V_MIN_GUTTER_DIV).max(V_MIN_GUTTER_PX);
    let mut candidates = Vec::new();
    let mut run_start: Option<usize> = None;

    for (offset, paper_count) in col_paper[sx_lo..sx_hi]
        .iter()
        .copied()
        .chain(std::iter::once(0))
        .enumerate()
    {
        let sx = sx_lo + offset;
        let is_paper = sx < sx_hi && (paper_count as u64) * 1000 >= n_band_rows * V_PAPER_MILLE;
        match (run_start, is_paper) {
            (None, true) => run_start = Some(sx),
            (Some(start), false) => {
                let end = sx - 1;
                let gutter_w = (end - start + 1) as u32 * step_x;
                if gutter_w >= min_gutter_w {
                    let first_x = start as u32 * step_x;
                    let last_x = (end as u32 * step_x).min(x_hi.saturating_sub(1));
                    let center_x = (first_x + last_x) / 2;
                    let safe_span = last_x.saturating_sub(first_x) + 1;
                    if !has_spanning_horizontal_rules(raw, width, y_lo, y_hi, center_x, gutter_w, paper_thresh) {
                        candidates.push(WhitespaceGap {
                            center: center_x,
                            span: safe_span,
                        });
                    }
                }
                run_start = None;
            }
            _ => {}
        }
    }

    candidates
}

/// Return `true` when more than 6% of rows in `[y_lo..y_hi)` draw continuous ink across `center_x`.
fn has_spanning_horizontal_rules(
    raw: &[u8],
    width: u32,
    y_lo: u32,
    y_hi: u32,
    center_x: u32,
    gutter_w: u32,
    paper_thresh: u8,
) -> bool {
    let total_rows = (y_hi - y_lo) as u64;
    if total_rows == 0 {
        return false;
    }
    let probe_half = (gutter_w / 4).clamp(2, 6);
    let probe_l = center_x.saturating_sub(probe_half);
    let probe_r = (center_x + probe_half).min(width - 1);
    let row_stride = width as usize * 3;
    let mut spanning_rows = 0u64;

    for y in y_lo..y_hi {
        let row_off = y as usize * row_stride;
        let continuous_ink = (probe_l..=probe_r).all(|x| {
            let px = row_off + x as usize * 3;
            luma(&raw[px..px + 3]) < paper_thresh
        });
        if continuous_ink {
            spanning_rows += 1;
        }
    }

    spanning_rows * 100 > total_rows * MAX_SPAN_RULE_PCT
}

/// Detect full-width horizontal whitespace bands in `[22%..78%]` height on tall single-column pages.
fn find_horizontal_splits(
    raw: &[u8],
    width: u32,
    height: u32,
    step_x: u32,
    step_y: u32,
    paper_thresh: u8,
    max_splits: usize,
) -> Vec<WhitespaceGap> {
    let y_lo = ((height as u64 * H_BAND_TOP_PCT) / 100) as u32;
    let y_hi = ((height as u64 * H_BAND_BOT_PCT) / 100) as u32;
    let x_lo = ((width as u64 * H_SEARCH_LEFT_PCT) / 100) as u32;
    let x_hi = ((width as u64 * H_SEARCH_RIGHT_PCT) / 100) as u32;
    if y_hi <= y_lo || x_hi <= x_lo {
        return Vec::new();
    }

    let sy_lo = y_lo.div_ceil(step_y) as usize;
    let sy_hi = y_hi.div_ceil(step_y).min(MAX_GRID_STEPS) as usize;
    let sx_lo = x_lo.div_ceil(step_x) as usize;
    let sx_hi = x_hi.div_ceil(step_x).min(MAX_GRID_STEPS) as usize;
    if sy_hi <= sy_lo || sx_hi <= sx_lo {
        return Vec::new();
    }

    let n_band_cols = (sx_hi - sx_lo) as u64;
    let row_stride = width as usize * 3;
    let min_band_h = (height / H_MIN_BAND_DIV).max(H_MIN_BAND_PX);
    let mut candidates = Vec::new();
    let mut run_start: Option<usize> = None;

    for sy in sy_lo..=sy_hi {
        let is_paper = if sy < sy_hi {
            let row_off = (sy as u32 * step_y) as usize * row_stride;
            let mut paper_cols = 0u64;
            for sx in sx_lo..sx_hi {
                let px = row_off + (sx as u32 * step_x) as usize * 3;
                if luma(&raw[px..px + 3]) >= paper_thresh {
                    paper_cols += 1;
                }
            }
            paper_cols * 1000 >= n_band_cols * H_PAPER_MILLE
        } else {
            false
        };

        match (run_start, is_paper) {
            (None, true) => run_start = Some(sy),
            (Some(start), false) => {
                let end = sy - 1;
                let band_h = (end - start + 1) as u32 * step_y;
                if band_h >= min_band_h {
                    let first_y = start as u32 * step_y;
                    let last_y = (end as u32 * step_y).min(y_hi.saturating_sub(1));
                    candidates.push(WhitespaceGap {
                        center: (first_y + last_y) / 2,
                        span: last_y.saturating_sub(first_y) + 1,
                    });
                }
                run_start = None;
            }
            _ => {}
        }
    }

    let min_band_tile_h = ((height as u64 * MIN_TILE_SHARE_PCT) / 100) as u32;
    select_balanced_splits(&candidates, height, max_splits, min_band_tile_h)
}

/// Greedily pick up to `max_splits` widest gaps keeping every resulting tile `>= min_tile_extent`.
fn select_balanced_splits(
    candidates: &[WhitespaceGap],
    total_extent: u32,
    max_splits: usize,
    min_tile_extent: u32,
) -> Vec<WhitespaceGap> {
    if max_splits == 0 {
        return Vec::new();
    }
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| b.span.cmp(&a.span).then_with(|| a.center.cmp(&b.center)));
    let mut splits: Vec<WhitespaceGap> = Vec::new();
    for cand in sorted {
        if splits.len() >= max_splits {
            break;
        }
        if cand.center < min_tile_extent || total_extent - cand.center < min_tile_extent {
            continue;
        }
        if splits.iter().all(|s| s.center.abs_diff(cand.center) >= min_tile_extent) {
            splits.push(cand);
        }
    }
    splits.sort_by_key(|s| s.center);
    splits
}

/// Return `true` when row `y` is predominantly clean paper (`>= 98.5%` columns `>= paper_thresh`)
/// across the `[8%..92%]` interior width band.
fn is_full_width_paper_row(raw: &[u8], width: u32, y: u32, step_x: u32, paper_thresh: u8) -> bool {
    let x_lo = ((width as u64 * H_SEARCH_LEFT_PCT) / 100) as u32;
    let x_hi = ((width as u64 * H_SEARCH_RIGHT_PCT) / 100) as u32;
    if x_hi <= x_lo {
        return false;
    }
    let row_off = y as usize * width as usize * 3;
    let mut total = 0u64;
    let mut paper = 0u64;
    let mut x = x_lo;
    while x < x_hi {
        let px = row_off + x as usize * 3;
        if luma(&raw[px..px + 3]) >= paper_thresh {
            paper += 1;
        }
        total += 1;
        x += step_x;
    }
    total > 0 && paper * 1000 >= total * H_PAPER_MILLE
}

/// Measure the contiguous full-width horizontal whitespace gap starting at `y_start`
/// and extending downward toward `y_limit`.
fn measure_horizontal_gap_down(
    raw: &[u8],
    width: u32,
    y_start: u32,
    y_limit: u32,
    step_x: u32,
    paper_thresh: u8,
) -> WhitespaceGap {
    let mut y = y_start;
    while y < y_limit && is_full_width_paper_row(raw, width, y, step_x, paper_thresh) {
        y += 1;
    }
    let span = y.saturating_sub(y_start);
    WhitespaceGap {
        center: y_start + span / 2,
        span,
    }
}

/// Measure the contiguous full-width horizontal whitespace gap ending at `y_end`
/// and extending upward toward `y_limit`.
fn measure_horizontal_gap_up(
    raw: &[u8],
    width: u32,
    y_limit: u32,
    y_end: u32,
    step_x: u32,
    paper_thresh: u8,
) -> WhitespaceGap {
    let mut y = y_end;
    while y > y_limit && is_full_width_paper_row(raw, width, y - 1, step_x, paper_thresh) {
        y -= 1;
    }
    let span = y_end.saturating_sub(y);
    WhitespaceGap {
        center: y + span / 2,
        span,
    }
}

/// Return `true` when at least [`MIN_GUTTER_ROW_INK_PX`] pixels inside the horizontal
/// probe centered on any chosen column split `x` at row `y` are non-paper (`luma < paper_thresh`).
fn row_blocks_any_gutter(raw: &[u8], width: u32, y: u32, splits: &[WhitespaceGap], paper_thresh: u8) -> bool {
    let probe_half =
        ((width / V_MIN_GUTTER_DIV).max(V_MIN_GUTTER_PX) / 2).clamp(GUTTER_PROBE_HALF_MIN, GUTTER_PROBE_HALF_MAX);
    let row_off = y as usize * width as usize * 3;
    splits.iter().any(|split| {
        let probe_l = split.center.saturating_sub(probe_half);
        let probe_r = (split.center + probe_half).min(width - 1);
        let ink_px = (probe_l..=probe_r)
            .filter(|&x| {
                let px = row_off + x as usize * 3;
                luma(&raw[px..px + 3]) < paper_thresh
            })
            .take(MIN_GUTTER_ROW_INK_PX)
            .count();
        ink_px >= MIN_GUTTER_ROW_INK_PX
    })
}

/// Ignore isolated specks when checking for text across a proposed cut.
fn spanning_ink(raw: &[u8], width: u32, rows: std::ops::Range<u32>, splits: &[WhitespaceGap], paper: u8) -> bool {
    rows.filter(|&y| row_blocks_any_gutter(raw, width, y, splits, paper))
        .nth(MIN_SPAN_INK_ROWS - 1)
        .is_some()
}

/// Scan upward from 18% height and downward from 82% height to find the vertical
/// interval `[y_col_top..y_col_bot)` where the chosen column gutters stay open,
/// plus whether significant spanning ink occupies the top/bottom zones.
fn find_column_vertical_bounds(
    raw: &[u8],
    width: u32,
    height: u32,
    splits: &[WhitespaceGap],
    paper_thresh: u8,
) -> (u32, u32, bool, bool) {
    let scan_top = ((height as u64 * V_ZONE_SCAN_TOP_PCT) / 100).min((height - 1) as u64) as u32;
    let scan_bot = ((height as u64 * V_ZONE_SCAN_BOT_PCT) / 100).min(height as u64) as u32;

    let mut y_col_top = 0u32;
    for y in (0..=scan_top).rev() {
        if row_blocks_any_gutter(raw, width, y, splits, paper_thresh) {
            y_col_top = y + 1;
            break;
        }
    }

    let mut y_col_bot = height;
    for y in scan_bot..height {
        if row_blocks_any_gutter(raw, width, y, splits, paper_thresh) {
            y_col_bot = y;
            break;
        }
    }

    let top_has_spanning_ink =
        y_col_top >= MIN_SPAN_ZONE_HEIGHT && spanning_ink(raw, width, 0..y_col_top, splits, paper_thresh);
    let bot_has_spanning_ink = height.saturating_sub(y_col_bot) >= MIN_SPAN_ZONE_HEIGHT
        && spanning_ink(raw, width, y_col_bot..height, splits, paper_thresh);

    (y_col_top, y_col_bot, top_has_spanning_ink, bot_has_spanning_ink)
}

/// Emit reading-order `[top_header?, col_1, col_2, ..., bottom_footer?]` tiles
/// around the detected vertical column splits while enforcing `config.max_tiles`,
/// `>= 0.5%` ink presence on both sides of every split, and gap-clamped overlap padding.
#[allow(clippy::too_many_arguments)]
fn build_three_zone_column_tiles(
    raw: &[u8],
    width: u32,
    height: u32,
    step_x: u32,
    step_y: u32,
    candidates: &[WhitespaceGap],
    config: &GutterSplitConfig,
    paper_thresh: u8,
    ink_thresh: u8,
) -> Vec<PlannedTile> {
    let min_col_w = ((width as u64 * MIN_TILE_SHARE_PCT) / 100) as u32;
    let mut splits = select_balanced_splits(candidates, width, config.max_tiles - 1, min_col_w);
    if splits.is_empty() {
        return Vec::new();
    }

    let (y_col_top, y_col_bot, raw_top_ink, raw_bot_ink) =
        find_column_vertical_bounds(raw, width, height, &splits, paper_thresh);

    let (mut use_top, mut use_bot) = {
        let prelim_start = if raw_top_ink { y_col_top } else { 0 };
        let prelim_end = if raw_bot_ink { y_col_bot } else { height };
        if prelim_end.saturating_sub(prelim_start) < MIN_SPAN_ZONE_HEIGHT {
            (false, false)
        } else {
            let top_ok = raw_top_ink
                && rect_has_min_ink(raw, width, 0, 0, width, y_col_top, step_x, step_y, ink_thresh)
                && rect_has_min_ink(raw, width, 0, y_col_top, width, prelim_end, step_x, step_y, ink_thresh);
            let bot_ok = raw_bot_ink
                && rect_has_min_ink(raw, width, 0, y_col_bot, width, height, step_x, step_y, ink_thresh)
                && rect_has_min_ink(
                    raw,
                    width,
                    0,
                    prelim_start,
                    width,
                    y_col_bot,
                    step_x,
                    step_y,
                    ink_thresh,
                );
            (top_ok, bot_ok)
        }
    };

    // Enforce `num_HeadersFooters + num_Columns <= config.max_tiles` with `num_Columns >= 1`.
    if config.max_tiles == 2 && use_top && use_bot {
        if y_col_top >= height.saturating_sub(y_col_bot) {
            use_bot = false;
        } else {
            use_top = false;
        }
    }
    let num_headers_footers = usize::from(use_top) + usize::from(use_bot);
    let max_cols = config.max_tiles.saturating_sub(num_headers_footers);
    if max_cols == 0 {
        return Vec::new();
    }
    let allowed_col_splits = max_cols - 1;
    if splits.len() > allowed_col_splits {
        splits = select_balanced_splits(candidates, width, allowed_col_splits, min_col_w);
    }

    let raw_body_top = if use_top { y_col_top } else { 0 };
    let raw_body_bot = if use_bot { y_col_bot } else { height };
    let top_gap =
        use_top.then(|| measure_horizontal_gap_down(raw, width, y_col_top, raw_body_bot, step_x, paper_thresh));
    let bot_gap = use_bot.then(|| measure_horizontal_gap_up(raw, width, raw_body_top, y_col_bot, step_x, paper_thresh));

    let y_body_start = top_gap.map_or(0, |gap| {
        let pad = (gap.span / 2).min(config.pad_px);
        gap.center.saturating_sub(pad)
    });
    let y_body_end = bot_gap.map_or(height, |gap| {
        let pad = (gap.span / 2).min(config.pad_px);
        gap.center.saturating_add(pad).min(height)
    });
    if y_body_end.saturating_sub(y_body_start) < MIN_SPAN_ZONE_HEIGHT {
        return Vec::new();
    }

    // A heading can bridge an otherwise clean gutter anywhere in the body.
    splits.retain(|split| {
        !spanning_ink(
            raw,
            width,
            y_body_start..y_body_end,
            std::slice::from_ref(split),
            paper_thresh,
        )
    });
    filter_vertical_splits_by_ink(
        raw,
        width,
        y_body_start,
        y_body_end,
        step_x,
        step_y,
        ink_thresh,
        &mut splits,
    );
    if splits.is_empty() && !use_top && !use_bot {
        return Vec::new();
    }
    if splits.is_empty()
        && !rect_has_min_ink(
            raw,
            width,
            0,
            y_body_start,
            width,
            y_body_end,
            step_x,
            step_y,
            ink_thresh,
        )
    {
        return Vec::new();
    }

    let mut tiles = Vec::with_capacity(splits.len() + 1 + num_headers_footers);
    if let Some(gap) = top_gap {
        let pad = (gap.span / 2).min(config.pad_px);
        let header_end = gap.center.saturating_add(pad).min(height);
        tiles.push(PlannedTile {
            zone: ZoneKind::TopHeader,
            crop: Crop {
                x: 0,
                y: 0,
                width,
                height: header_end,
                first_width: width,
                first_height: height,
            },
        });
    }

    let body_h = y_body_end - y_body_start;
    for idx in 0..=splits.len() {
        let start = if idx == 0 {
            0
        } else {
            let left_gap = splits[idx - 1];
            let pad_l = (left_gap.span / 2).min(config.pad_px);
            left_gap.center.saturating_sub(pad_l)
        };
        let end = if idx == splits.len() {
            width
        } else {
            let right_gap = splits[idx];
            let pad_r = (right_gap.span / 2).min(config.pad_px);
            right_gap.center.saturating_add(pad_r).min(width)
        };
        if end <= start {
            return Vec::new();
        }
        tiles.push(PlannedTile {
            zone: ZoneKind::Column,
            crop: Crop {
                x: start,
                y: y_body_start,
                width: end - start,
                height: body_h,
                first_width: width,
                first_height: height,
            },
        });
    }

    if let Some(gap) = bot_gap {
        let pad = (gap.span / 2).min(config.pad_px);
        let bot_y = gap.center.saturating_sub(pad);
        tiles.push(PlannedTile {
            zone: ZoneKind::BottomFooter,
            crop: Crop {
                x: 0,
                y: bot_y,
                width,
                height: height - bot_y,
                first_width: width,
                first_height: height,
            },
        });
    }

    tiles
}

/// Convert sorted horizontal [`WhitespaceGap`] splits along Y into gap-clamped [`PlannedTile`] bands.
fn build_horizontal_band_tiles(width: u32, height: u32, splits: &[WhitespaceGap], pad_px: u32) -> Vec<PlannedTile> {
    let mut tiles = Vec::with_capacity(splits.len() + 1);
    for idx in 0..=splits.len() {
        let start = if idx == 0 {
            0
        } else {
            let top_gap = splits[idx - 1];
            let pad_t = (top_gap.span / 2).min(pad_px);
            top_gap.center.saturating_sub(pad_t)
        };
        let end = if idx == splits.len() {
            height
        } else {
            let bot_gap = splits[idx];
            let pad_b = (bot_gap.span / 2).min(pad_px);
            bot_gap.center.saturating_add(pad_b).min(height)
        };
        if end <= start {
            return Vec::new();
        }
        tiles.push(PlannedTile {
            zone: ZoneKind::HorizontalBand,
            crop: Crop {
                x: 0,
                y: start,
                width,
                height: end - start,
                first_width: width,
                first_height: height,
            },
        });
    }
    tiles
}

#[cfg(test)]
mod tests;
