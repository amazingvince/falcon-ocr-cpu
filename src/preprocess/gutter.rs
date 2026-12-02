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
/// Maximum sampling steps along either axis for luminance statistics.
const MAX_GRID_STEPS: u32 = 512;
/// Minimum 75th-percentile paper luma required to treat a page as light-background.
const LIGHT_BACKGROUND: u8 = 160;
/// Maximum luma drop below estimated paper background still classified as paper.
const PAPER_TOLERANCE: u8 = 22;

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
/// Minimum gutter-blocking rows required inside a top/bottom zone to classify it as spanning ink.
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
    /// Padding in pixels added around each split boundary and clamped to image bounds.
    pub pad_px: u32,
}

impl Default for GutterSplitConfig {
    fn default() -> Self {
        Self {
            max_line_height_px: 9.2,
            max_tiles: 3,
            pad_px: 16,
        }
    }
}

/// Candidate interior whitespace gap along either the horizontal or vertical axis.
#[derive(Clone, Copy, Debug)]
struct WhitespaceGap {
    /// Center coordinate of the whitespace valley in source pixels.
    center: u32,
    /// Width or height of the contiguous whitespace valley in source pixels.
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
/// legible, too small (`< 512` px on either side), dark/inverted (`p75 < 160`), or lacks
/// clean interior gutters / tall-page horizontal whitespace bands.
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
    let Some(bg) = estimate_paper_background(image.as_raw(), width, height, step_x, step_y) else {
        return Vec::new();
    };
    if bg < LIGHT_BACKGROUND {
        return Vec::new();
    }
    let paper_thresh = bg.saturating_sub(PAPER_TOLERANCE);
    let max_splits = config.max_tiles - 1;

    let vertical_splits = find_vertical_splits(image.as_raw(), width, height, step_x, step_y, paper_thresh, max_splits);
    if !vertical_splits.is_empty() {
        return build_three_zone_column_tiles(
            image.as_raw(),
            width,
            height,
            &vertical_splits,
            config.pad_px,
            paper_thresh,
        );
    }

    if (height as u64) * H_TALL_NUM > (width as u64) * H_TALL_DEN {
        let horizontal_splits =
            find_horizontal_splits(image.as_raw(), width, height, step_x, step_y, paper_thresh, max_splits);
        if !horizontal_splits.is_empty() {
            return build_horizontal_band_tiles(width, height, &horizontal_splits, config.pad_px);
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

/// Detect clean vertical column gutters inside `[20%..80%]` width over the central `[12%..88%]` height band.
fn find_vertical_splits(
    raw: &[u8],
    width: u32,
    height: u32,
    step_x: u32,
    step_y: u32,
    paper_thresh: u8,
    max_splits: usize,
) -> Vec<u32> {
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
                    let left_x = start as u32 * step_x;
                    let right_x = ((end as u32 + 1) * step_x).min(x_hi);
                    let center_x = (left_x + right_x) / 2;
                    if !has_spanning_horizontal_rules(raw, width, y_lo, y_hi, center_x, gutter_w, paper_thresh) {
                        candidates.push(WhitespaceGap {
                            center: center_x,
                            span: gutter_w,
                        });
                    }
                }
                run_start = None;
            }
            _ => {}
        }
    }

    let min_col_w = ((width as u64 * MIN_TILE_SHARE_PCT) / 100) as u32;
    select_balanced_splits(candidates, width, max_splits, min_col_w)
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
) -> Vec<u32> {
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
                    let top_y = start as u32 * step_y;
                    let bot_y = ((end as u32 + 1) * step_y).min(y_hi);
                    candidates.push(WhitespaceGap {
                        center: (top_y + bot_y) / 2,
                        span: band_h,
                    });
                }
                run_start = None;
            }
            _ => {}
        }
    }

    let min_band_tile_h = ((height as u64 * MIN_TILE_SHARE_PCT) / 100) as u32;
    select_balanced_splits(candidates, height, max_splits, min_band_tile_h)
}

/// Greedily pick up to `max_splits` widest gaps keeping every resulting tile `>= min_tile_extent`.
fn select_balanced_splits(
    mut candidates: Vec<WhitespaceGap>,
    total_extent: u32,
    max_splits: usize,
    min_tile_extent: u32,
) -> Vec<u32> {
    candidates.sort_by(|a, b| b.span.cmp(&a.span).then_with(|| a.center.cmp(&b.center)));
    let mut splits: Vec<u32> = Vec::new();
    for cand in candidates {
        if splits.len() >= max_splits {
            break;
        }
        if cand.center < min_tile_extent || total_extent - cand.center < min_tile_extent {
            continue;
        }
        if splits.iter().all(|&s| s.abs_diff(cand.center) >= min_tile_extent) {
            splits.push(cand.center);
        }
    }
    splits.sort_unstable();
    splits
}

/// Return `true` when at least [`MIN_GUTTER_ROW_INK_PX`] pixels inside the horizontal
/// probe centered on any chosen column split `x` at row `y` are non-paper (`luma < paper_thresh`).
fn row_blocks_any_gutter(raw: &[u8], width: u32, y: u32, splits: &[u32], probe_half: u32, paper_thresh: u8) -> bool {
    let row_off = y as usize * width as usize * 3;
    splits.iter().any(|&center_x| {
        let probe_l = center_x.saturating_sub(probe_half);
        let probe_r = (center_x + probe_half).min(width - 1);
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

/// Scan upward from 18% height and downward from 82% height to find the vertical
/// interval `[y_col_top..y_col_bot)` where the chosen column gutters stay open,
/// plus whether significant spanning ink occupies the top/bottom zones.
fn find_column_vertical_bounds(
    raw: &[u8],
    width: u32,
    height: u32,
    splits: &[u32],
    paper_thresh: u8,
) -> (u32, u32, bool, bool) {
    let probe_half =
        ((width / V_MIN_GUTTER_DIV).max(V_MIN_GUTTER_PX) / 2).clamp(GUTTER_PROBE_HALF_MIN, GUTTER_PROBE_HALF_MAX);
    let scan_top = ((height as u64 * V_ZONE_SCAN_TOP_PCT) / 100).min((height - 1) as u64) as u32;
    let scan_bot = ((height as u64 * V_ZONE_SCAN_BOT_PCT) / 100).min(height as u64) as u32;

    let mut y_col_top = 0u32;
    for y in (0..=scan_top).rev() {
        if row_blocks_any_gutter(raw, width, y, splits, probe_half, paper_thresh) {
            y_col_top = y + 1;
            break;
        }
    }

    let mut y_col_bot = height;
    for y in scan_bot..height {
        if row_blocks_any_gutter(raw, width, y, splits, probe_half, paper_thresh) {
            y_col_bot = y;
            break;
        }
    }

    let top_has_spanning_ink = y_col_top >= MIN_SPAN_ZONE_HEIGHT
        && (0..y_col_top)
            .filter(|&y| row_blocks_any_gutter(raw, width, y, splits, probe_half, paper_thresh))
            .take(MIN_SPAN_INK_ROWS)
            .count()
            >= MIN_SPAN_INK_ROWS;

    let bot_has_spanning_ink = height.saturating_sub(y_col_bot) >= MIN_SPAN_ZONE_HEIGHT
        && (y_col_bot..height)
            .filter(|&y| row_blocks_any_gutter(raw, width, y, splits, probe_half, paper_thresh))
            .take(MIN_SPAN_INK_ROWS)
            .count()
            >= MIN_SPAN_INK_ROWS;

    (y_col_top, y_col_bot, top_has_spanning_ink, bot_has_spanning_ink)
}

/// Emit reading-order `[top_header?, col_1, col_2, ..., bottom_footer?]` tiles
/// around the detected vertical column splits.
fn build_three_zone_column_tiles(
    raw: &[u8],
    width: u32,
    height: u32,
    splits: &[u32],
    pad_px: u32,
    paper_thresh: u8,
) -> Vec<PlannedTile> {
    let (y_col_top, y_col_bot, top_has_ink, bot_has_ink) =
        find_column_vertical_bounds(raw, width, height, splits, paper_thresh);

    let (use_top, use_bot, y_body_start, y_body_end) = {
        let start = if top_has_ink { y_col_top } else { 0 };
        let end = if bot_has_ink { y_col_bot } else { height };
        if end.saturating_sub(start) < MIN_SPAN_ZONE_HEIGHT {
            (false, false, 0, height)
        } else {
            (top_has_ink, bot_has_ink, start, end)
        }
    };

    let mut tiles = Vec::with_capacity(splits.len() + 1 + usize::from(use_top) + usize::from(use_bot));
    if use_top {
        tiles.push(PlannedTile {
            zone: ZoneKind::TopHeader,
            crop: Crop {
                x: 0,
                y: 0,
                width,
                height: y_col_top.saturating_add(pad_px).min(height),
                first_width: width,
                first_height: height,
            },
        });
    }

    let body_h = y_body_end - y_body_start;
    for idx in 0..=splits.len() {
        let raw_start = if idx == 0 { 0 } else { splits[idx - 1] };
        let raw_end = if idx == splits.len() { width } else { splits[idx] };
        let start = raw_start.saturating_sub(pad_px);
        let end = raw_end.saturating_add(pad_px).min(width);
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

    if use_bot {
        let bot_y = y_col_bot.saturating_sub(pad_px);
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

/// Convert sorted horizontal split coordinates along Y into padded [`PlannedTile`] bands.
fn build_horizontal_band_tiles(width: u32, height: u32, splits: &[u32], pad_px: u32) -> Vec<PlannedTile> {
    let mut tiles = Vec::with_capacity(splits.len() + 1);
    for idx in 0..=splits.len() {
        let raw_start = if idx == 0 { 0 } else { splits[idx - 1] };
        let raw_end = if idx == splits.len() { height } else { splits[idx] };
        let start = raw_start.saturating_sub(pad_px);
        let end = raw_end.saturating_add(pad_px).min(height);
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
mod tests {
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
}
