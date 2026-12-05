//! Per-page resolution routing for fast mode (research/resolution-router).
//!
//! Most English pages read as well at a lower image resolution, and prefill
//! and decode both scale with the image token count. The router computes 26
//! image statistics on the page after the processor's first resize at the
//! 1536-px cap, scores two gradient-boosted tree models (routable at 768 and
//! at 1024) and picks the smallest resolution whose model says yes and at
//! which the median text line stays at least 8 px tall. A routed page is the
//! same input a fixed `--max-dimension` run of that size sees.
//!
//! The statistics are specified by research/resolution-router/router_features.py
//! and reproduced here bit for bit: integer counts and sums, Pillow's 8-bit
//! resampling, and the same few float64 operations in the same order. The
//! trees (trees.json) come from train_trees.py.

use crate::{
    auto::Mode,
    preprocess::{
        BlankPatchPrune, Filter, expected_min_non_ws_chars, luma, margin_crop_adaptive, resize_gray,
        should_tile_multicol_page,
    },
};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// The resolution cap the router starts from and falls back to.
pub const CAP: u32 = 1536;
/// The candidate resolutions of the standard router, smallest first.
pub const SIZES: [u32; 2] = [768, 1024];
/// The candidate resolutions below `CAP` of the adaptive router, smallest first.
pub const ADAPTIVE_SIZES: [u32; 3] = [768, 1024, 1280];
/// Median text-line height, in pixels at the target resolution, below which
/// a page is never routed there.
pub const LINE_FLOOR_PX: f64 = 8.0;

/// How the resolution router chooses per-page resolution (and optional pruning).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutePolicy {
    /// Existing 3-tier `{768, 1024, 1536}` GBDT router (`--max-dimension auto`).
    #[default]
    Standard,
    /// 4-tier `{768, 1024, 1280, 1536}` resolution + per-page blank-patch pruning
    /// router with crop-aware scale estimation and layout/math guards (`--max-dimension adaptive`).
    Adaptive,
}

/// Names of the router statistics in model input order.
pub const FEATURES: [&str; 26] = [
    "width",
    "height",
    "aspect",
    "megapixels",
    "gray_mean",
    "gray_std",
    "ink",
    "dark",
    "saturation",
    "edge",
    "row_coverage",
    "lines",
    "line_height",
    "line_height_p10",
    "line_gap",
    "line_height_px",
    "col_gaps",
    "col_coverage",
    "ink_rows_std",
    "small_blobs",
    "loss_1024",
    "loss_768",
    "lossy_ink_1024",
    "lossy_ink_768",
    "ink_edge_ratio",
    "laplacian",
];
/// Names of the 30 layout-aware router statistics in v4 model input order.
///
/// Indices `0..26` match [`FEATURES`] verbatim; indices `26..30` add fast
/// integer/float64 table and multi-column layout indicators.
pub const LAYOUT_FEATURES: [&str; 30] = [
    "width",
    "height",
    "aspect",
    "megapixels",
    "gray_mean",
    "gray_std",
    "ink",
    "dark",
    "saturation",
    "edge",
    "row_coverage",
    "lines",
    "line_height",
    "line_height_p10",
    "line_gap",
    "line_height_px",
    "col_gaps",
    "col_coverage",
    "ink_rows_std",
    "small_blobs",
    "loss_1024",
    "loss_768",
    "lossy_ink_1024",
    "lossy_ink_768",
    "ink_edge_ratio",
    "laplacian",
    "col_gutter_valleys",
    "h_rule_ratio",
    "v_rule_ratio",
    "row_cell_gaps",
];
const ASPECT: usize = 2;
const GRAY_MEAN: usize = 4;
const GRAY_STD: usize = 5;
const INK_RATIO: usize = 6;
const SATURATION: usize = 8;
const ROW_COVERAGE: usize = 10;
const LINES: usize = 11;
const LINE_HEIGHT_P10: usize = 13;
const LINE_HEIGHT_PX: usize = 15;
const SMALL_BLOBS: usize = 19;
const LOSS_1024: usize = 20;
/// Feature index of `col_gutter_valleys` in [`LAYOUT_FEATURES`].
const COL_GUTTER_VALLEYS: usize = 26;
/// Feature index of `h_rule_ratio` in [`LAYOUT_FEATURES`].
const H_RULE_RATIO: usize = 27;
/// Feature index of `v_rule_ratio` in [`LAYOUT_FEATURES`].
const V_RULE_RATIO: usize = 28;
/// Feature index of `row_cell_gaps` in [`LAYOUT_FEATURES`].
const ROW_CELL_GAPS: usize = 29;

/// Minimum mean luma required for adaptive routing/pruning (aligned with `SCAN_SAFE_MIN_MEDIAN_LUMA = 85`).
const DARK_PAGE_MEAN_FLOOR: f64 = 85.0;

const ANALYSIS: u32 = 1024;
const INK: u8 = 160;
const DARK: u8 = 80;
const LOSS_DIFF: i32 = 60;
const EDGE: i32 = 40;

/// Page statistics in the order named by [`FEATURES`].
pub type Statistics = [f64; FEATURES.len()];
/// Layout-aware page statistics in the order named by [`LAYOUT_FEATURES`].
pub type LayoutStatistics = [f64; LAYOUT_FEATURES.len()];

/// Pillow's `convert("L")` of the page.
fn gray(page: &RgbImage) -> Vec<u8> {
    page.as_raw().chunks_exact(3).map(luma).collect()
}

/// Median of a non-empty sorted `u64` slice.
fn median(sorted: &[u64]) -> f64 {
    let n = sorted.len();
    if !n.is_multiple_of(2) {
        sorted[n / 2] as f64
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) as f64 / 2.0
    }
}

/// Linearly interpolated 10th percentile of a non-empty sorted `u64` slice.
fn percentile10(sorted: &[u64]) -> f64 {
    let position = 0.1 * (sorted.len() - 1) as f64;
    let low = position as usize;
    let high = (low + 1).min(sorted.len() - 1);
    sorted[low] as f64 + (sorted[high] - sorted[low]) as f64 * (position - low as f64)
}

/// Population standard deviation from `(count, sum, sum_of_squares)`.
fn std(count: u64, sum: u64, squares: u64) -> f64 {
    let mean = sum as f64 / count as f64;
    (squares as f64 / count as f64 - mean * mean).max(0.0).sqrt()
}

/// Mean absolute change and the share changing by more than LOSS_DIFF over
/// the ink pixels when the page is scaled so its long side is `size`
/// (bicubic) and back (bilinear).
fn resample_loss(page: &[u8], width: u32, height: u32, ink_count: u64, size: u32) -> (f64, f64) {
    let scale = size as f64 / width.max(height) as f64;
    if scale >= 1.0 || ink_count == 0 {
        return (0.0, 0.0);
    }
    let (dw, dh) = (
        ((width as f64 * scale) as u32).max(1),
        ((height as f64 * scale) as u32).max(1),
    );
    let down = resize_gray(page, width, height, dw, dh, Filter::Bicubic);
    let up = resize_gray(&down, dw, dh, width, height, Filter::Bilinear);
    let (mut sum, mut lossy) = (0u64, 0u64);
    for (&g, &u) in page.iter().zip(&up) {
        if g < INK {
            let diff = (g as i32 - u as i32).abs();
            sum += diff as u64;
            lossy += u64::from(diff > LOSS_DIFF);
        }
    }
    (sum as f64 / ink_count as f64, lossy as f64 / ink_count as f64)
}

/// The 26 router statistics of a page after the first resize at `CAP`.
/// The page-resolution passes run beside the analysis-image pass (rayon).
pub fn statistics(page: &RgbImage) -> Statistics {
    let (width, height) = page.dimensions();
    if width == 0 || height == 0 {
        return [0.0; FEATURES.len()];
    }
    let page_gray = gray(page);
    let ((analysis, saturation), native) = rayon::join(
        || rayon::join(|| analysis_statistics(&page_gray, width, height), || saturation(page)),
        || native_statistics(&page_gray, width, height),
    );
    let mut x = [0.0; FEATURES.len()];
    x[0] = width as f64;
    x[1] = height as f64;
    x[2] = width as f64 / height as f64;
    x[3] = (width as u64 * height as u64) as f64 / 1e6;
    x[4..8].copy_from_slice(&analysis[..4]);
    x[8] = saturation;
    x[9..20].copy_from_slice(&analysis[4..]);
    x[20..].copy_from_slice(&native);
    x
}

/// The 30 layout-aware router statistics of a page after the first resize at `CAP`.
///
/// Indices `0..26` are bit-for-bit identical to [`statistics`]; indices `26..30`
/// add `col_gutter_valleys`, `h_rule_ratio`, `v_rule_ratio`, and `row_cell_gaps`.
pub fn layout_statistics(page: &RgbImage) -> LayoutStatistics {
    let (width, height) = page.dimensions();
    if width == 0 || height == 0 {
        return [0.0; LAYOUT_FEATURES.len()];
    }
    let page_gray = gray(page);
    let ((analysis, saturation), native) = rayon::join(
        || {
            rayon::join(
                || analysis_statistics_core::<true>(&page_gray, width, height),
                || saturation(page),
            )
        },
        || native_statistics(&page_gray, width, height),
    );
    let mut x = [0.0; LAYOUT_FEATURES.len()];
    x[0] = width as f64;
    x[1] = height as f64;
    x[2] = width as f64 / height as f64;
    x[3] = (width as u64 * height as u64) as f64 / 1e6;
    x[4..8].copy_from_slice(&analysis[..4]);
    x[8] = saturation;
    x[9..20].copy_from_slice(&analysis[4..15]);
    x[20..26].copy_from_slice(&native);
    x[26..30].copy_from_slice(&analysis[15..19]);
    x
}

/// Mean saturation, (max - min) * 255 / max in integers, on a 4-px grid.
fn saturation(page: &RgbImage) -> f64 {
    let (mut total, mut samples) = (0u64, 0u64);
    for y in (0..page.height()).step_by(4) {
        for x in (0..page.width()).step_by(4) {
            let p = page.get_pixel(x, y).0;
            let (hi, lo) = (p[0].max(p[1]).max(p[2]) as u64, p[0].min(p[1]).min(p[2]) as u64);
            if hi > 0 {
                total += (hi - lo) * 255 / hi;
            }
            samples += 1;
        }
    }
    if samples == 0 {
        return 0.0;
    }
    total as f64 / samples as f64
}

/// Statistics 4-7 and 9-19 on the page scaled (bilinear) to a 1024-px long side.
fn analysis_statistics(page: &[u8], width: u32, height: u32) -> [f64; 15] {
    let core = analysis_statistics_core::<false>(page, width, height);
    core[..15].try_into().expect("15 base analysis statistics")
}

/// Core analysis-scale (1024-px long side) statistics pass.
///
/// When `WITH_LAYOUT` is `false`, skips the four extra layout counters and
/// preserves the exact operations of [`statistics`].
fn analysis_statistics_core<const WITH_LAYOUT: bool>(page: &[u8], width: u32, height: u32) -> [f64; 19] {
    let scale = ANALYSIS as f64 / width.max(height) as f64;
    let aw = ((width as f64 * scale).round_ties_even() as u32).max(1);
    let ah = ((height as f64 * scale).round_ties_even() as u32).max(1);
    let a = resize_gray(page, width, height, aw, ah, Filter::Bilinear);
    let (aw, ah) = (aw as usize, ah as usize);
    let n = (aw * ah) as u64;

    let (mut sum, mut squares, mut ink_count, mut dark) = (0u64, 0u64, 0u64, 0u64);
    let mut row_ink = vec![0u64; ah];
    let mut col_ink = vec![0u64; aw];
    let (mut dx, mut dy, mut transitions) = (0u64, 0u64, 0u64);
    let mut cur_v_run = if WITH_LAYOUT { vec![0u32; aw] } else { Vec::new() };
    let mut max_v_run = if WITH_LAYOUT { vec![0u32; aw] } else { Vec::new() };
    let min_h_rule = (aw / 4).max(16);
    let min_v_rule = (ah / 6).max(16);
    let mut h_rule_rows = 0u64;
    for y in 0..ah {
        let row = &a[y * aw..][..aw];
        let (mut cur_h_run, mut max_h_run) = (0usize, 0usize);
        for (x, &v) in row.iter().enumerate() {
            sum += v as u64;
            squares += v as u64 * v as u64;
            dark += u64::from(v < DARK);
            if v < INK {
                ink_count += 1;
                row_ink[y] += 1;
                col_ink[x] += 1;
                if WITH_LAYOUT {
                    cur_h_run += 1;
                    if cur_h_run > max_h_run {
                        max_h_run = cur_h_run;
                    }
                    cur_v_run[x] += 1;
                    if cur_v_run[x] > max_v_run[x] {
                        max_v_run[x] = cur_v_run[x];
                    }
                }
            } else if WITH_LAYOUT {
                cur_h_run = 0;
                cur_v_run[x] = 0;
            }
        }
        if WITH_LAYOUT && max_h_run >= min_h_rule {
            h_rule_rows += 1;
        }
        for pair in row.windows(2) {
            dx += pair[0].abs_diff(pair[1]) as u64;
            transitions += u64::from((pair[0] < INK) != (pair[1] < INK));
        }
        if y + 1 < ah {
            dy += row
                .iter()
                .zip(&a[(y + 1) * aw..][..aw])
                .map(|(&p, &q)| p.abs_diff(q) as u64)
                .sum::<u64>();
        }
    }
    let mut edge = if aw > 1 {
        dx as f64 / (ah * (aw - 1)) as f64
    } else {
        0.0
    };
    edge += if ah > 1 {
        dy as f64 / ((ah - 1) * aw) as f64
    } else {
        0.0
    };

    // Runs of inked rows are text lines.
    let text_rows: Vec<bool> = row_ink.iter().map(|&c| c as f64 / aw as f64 > 0.01).collect();
    let (mut runs, mut gaps, mut start, mut last_end) = (Vec::new(), Vec::new(), None, None);
    for (i, &on) in text_rows.iter().chain([false].iter()).enumerate() {
        if on && start.is_none() {
            start = Some(i);
            if let Some(end) = last_end {
                gaps.push((i - end) as u64);
            }
        } else if !on && let Some(s) = start {
            runs.push((i - s) as u64);
            last_end = Some(i);
            start = None;
        }
    }
    runs.retain(|&r| r >= 2);
    if runs.is_empty() {
        runs.push(0);
    }
    runs.sort_unstable();
    gaps.sort_unstable();

    // Interior blank column gaps at least 1% of the width wide.
    let band: Vec<bool> = col_ink.iter().map(|&c| c as f64 / ah as f64 > 0.005).collect();
    let mut col_gaps = 0u32;
    if let (Some(first), Some(last)) = (band.iter().position(|&b| b), band.iter().rposition(|&b| b)) {
        let mut run = 0usize;
        for &on in &band[first..=last] {
            run = if on { 0 } else { run + 1 };
            if run == (aw / 100).max(3) {
                col_gaps += 1;
            }
        }
    }

    let (col_gutter_valleys, h_rule_ratio, v_rule_ratio, row_cell_gaps) = if WITH_LAYOUT {
        let col_active: Vec<bool> = col_ink.iter().map(|&c| c * 200 >= ah as u64).collect();
        let mut valleys = 0u64;
        if let (Some(first_x), Some(last_x)) = (col_active.iter().position(|&b| b), col_active.iter().rposition(|&b| b))
            && last_x > first_x
        {
            let min_valley = (aw / 64).max(6);
            let mut run = 0usize;
            for &active in &col_active[(first_x + 1)..last_x] {
                if active {
                    run = 0;
                } else {
                    run += 1;
                    if run == min_valley {
                        valleys += 1;
                    }
                }
            }
        }
        let v_rule_cols = max_v_run.iter().filter(|&&r| r as usize >= min_v_rule).count();
        let min_cell_gap = (aw / 64).max(8);
        let (mut total_cell_gaps, mut text_row_count) = (0u64, 0u64);
        for (y, &is_text) in text_rows.iter().enumerate() {
            if !is_text {
                continue;
            }
            text_row_count += 1;
            let row = &a[y * aw..][..aw];
            if let (Some(rx0), Some(rx1)) = (row.iter().position(|&v| v < INK), row.iter().rposition(|&v| v < INK))
                && rx1 > rx0
            {
                let mut run = 0usize;
                for &v in &row[(rx0 + 1)..rx1] {
                    if v < INK {
                        run = 0;
                    } else {
                        run += 1;
                        if run == min_cell_gap {
                            total_cell_gaps += 1;
                        }
                    }
                }
            }
        }
        (
            valleys as f64,
            h_rule_rows as f64 / ah as f64,
            v_rule_cols as f64 / aw as f64,
            if text_row_count > 0 {
                total_cell_gaps as f64 / text_row_count as f64
            } else {
                0.0
            },
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let line = median(&runs);
    let row_sum: u64 = row_ink.iter().sum();
    let row_squares: u64 = row_ink.iter().map(|c| c * c).sum();
    [
        sum as f64 / n as f64,
        std(n, sum, squares),
        ink_count as f64 / n as f64,
        dark as f64 / n as f64,
        edge,
        text_rows.iter().filter(|&&t| t).count() as f64 / ah as f64,
        runs.len() as f64,
        line / ah as f64,
        percentile10(&runs) / ah as f64,
        if gaps.is_empty() {
            0.0
        } else {
            median(&gaps) / ah as f64
        },
        line / scale,
        col_gaps as f64,
        band.iter().filter(|&&b| b).count() as f64 / aw as f64,
        std(ah as u64, row_sum, row_squares) / aw as f64,
        transitions as f64 / ink_count.max(1) as f64,
        col_gutter_valleys,
        h_rule_ratio,
        v_rule_ratio,
        row_cell_gaps,
    ]
}

/// Statistics 20-25 at page resolution: the resampling losses at 1024 and
/// 768, ink per strong edge and the mean Laplacian over interior ink.
fn native_statistics(page: &[u8], width: u32, height: u32) -> [f64; 6] {
    let (w, h) = (width as usize, height as usize);
    let ink = page.iter().filter(|&&g| g < INK).count() as u64;
    let (((l1024, f1024), (l768, f768)), (edges, laplacian, inner)) = rayon::join(
        || {
            rayon::join(
                || resample_loss(page, width, height, ink, 1024),
                || resample_loss(page, width, height, ink, 768),
            )
        },
        || {
            let (mut edges, mut laplacian, mut inner) = (0u64, 0u64, 0u64);
            for y in 0..h {
                let row = &page[y * w..][..w];
                edges += row.windows(2).filter(|p| p[0].abs_diff(p[1]) as i32 > EDGE).count() as u64;
                if y + 1 < h {
                    let below = &page[(y + 1) * w..][..w];
                    edges += row
                        .iter()
                        .zip(below)
                        .filter(|(p, q)| p.abs_diff(**q) as i32 > EDGE)
                        .count() as u64;
                }
                if y == 0 || y + 1 == h {
                    continue;
                }
                let (above, below) = (&page[(y - 1) * w..][..w], &page[(y + 1) * w..][..w]);
                for x in 1..w.saturating_sub(1) {
                    let g = row[x] as i32;
                    if g < INK as i32 {
                        let around = above[x] as i32 + below[x] as i32 + row[x - 1] as i32 + row[x + 1] as i32;
                        laplacian += (4 * g - around).unsigned_abs() as u64;
                        inner += 1;
                    }
                }
            }
            (edges, laplacian, inner)
        },
    );
    [
        l1024,
        l768,
        f1024,
        f768,
        ink as f64 / edges.max(1) as f64,
        if inner > 0 {
            laplacian as f64 / inner as f64
        } else {
            0.0
        },
    ]
}

/// Decision-tree node inside a GBDT [`Model`].
enum Node {
    /// Terminal leaf additive logit contribution.
    Leaf(f64),
    /// `x[feature] <= threshold` goes left.
    Split {
        /// Index into [`FEATURES`] or [`LAYOUT_FEATURES`].
        feature: usize,
        /// Split threshold compared via `<=`.
        threshold: f64,
        /// Child node index when `x[feature] <= threshold`.
        left: usize,
        /// Child node index when `x[feature] > threshold`.
        right: usize,
    },
}

/// Binary gradient-boosted decision tree ensemble.
struct Model {
    /// Prior log-odds baseline added before tree leaf values.
    baseline: f64,
    /// Ordered decision trees summed in scikit-learn order.
    trees: Vec<Vec<Node>>,
}

impl Model {
    /// scikit-learn's raw score, summed in its order: the baseline, then each tree.
    fn raw(&self, x: &[f64]) -> f64 {
        let mut raw = self.baseline;
        for nodes in &self.trees {
            let mut node = &nodes[0];
            loop {
                match *node {
                    Node::Leaf(value) => {
                        raw += value;
                        break;
                    }
                    Node::Split {
                        feature,
                        threshold,
                        left,
                        right,
                    } => node = &nodes[if x[feature] <= threshold { left } else { right }],
                }
            }
        }
        raw
    }
}

/// Deserialized JSON container for embedded GBDT router models.
#[derive(Deserialize)]
struct ModelFile {
    /// Schema version (`2` for standard router, `3` or `4` for W4 router).
    version: u32,
    /// Resolution cap at which features were extracted (`1536`).
    cap: u32,
    /// Ordered feature names expected by every model in `models`.
    features: Vec<String>,
    /// Named GBDT heads keyed by resolution or tier name.
    models: std::collections::BTreeMap<String, RawModel>,
}

/// Raw serialized GBDT model inside [`ModelFile`].
#[derive(Deserialize)]
struct RawModel {
    /// Initial log-odds bias.
    baseline: f64,
    /// Trees encoded as compact `[leaf]` or `[feature, threshold, left, right]` arrays.
    trees: Vec<Vec<Vec<f64>>>,
}

/// Parsed standard two-head (`768`, `1024`) router models.
struct Trees {
    /// In `SIZES` order.
    models: Vec<Model>,
}

/// Parse and validate one [`RawModel`] against `num_features`.
fn parse_model(raw: &RawModel, num_features: usize) -> Result<Model> {
    let mut trees = Vec::with_capacity(raw.trees.len());
    for tree in &raw.trees {
        let nodes = tree
            .iter()
            .map(|node| match node[..] {
                [value] => Ok(Node::Leaf(value)),
                [feature, threshold, left, right] => {
                    let index = |v: f64, bound: usize| {
                        ensure!(
                            v >= 0.0 && v.fract() == 0.0 && (v as usize) < bound,
                            "bad router tree node"
                        );
                        Ok(v as usize)
                    };
                    Ok(Node::Split {
                        feature: index(feature, num_features)?,
                        threshold,
                        left: index(left, tree.len())?,
                        right: index(right, tree.len())?,
                    })
                }
                _ => anyhow::bail!("bad router tree node"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!nodes.is_empty(), "empty router tree");
        trees.push(nodes);
    }
    Ok(Model {
        baseline: raw.baseline,
        trees,
    })
}

/// Parse and validate the embedded standard `trees.json` file.
fn parse(json: &str) -> Result<Trees> {
    let file: ModelFile = serde_json::from_str(json).context("parsing the router trees")?;
    ensure!(file.version == 2 && file.cap == CAP, "unsupported router trees");
    ensure!(file.features == FEATURES, "router trees use different statistics");
    let mut models = Vec::new();
    for size in SIZES {
        let raw = file.models.get(&size.to_string()).context("router trees lack a size")?;
        models.push(parse_model(raw, FEATURES.len())?);
    }
    Ok(Trees { models })
}

/// Ordered tier keys inside `trees_w4.json` (cheapest to most expensive).
const W4_TIER_KEYS: [&str; 6] = [
    "768_safe",
    "1024_aggr",
    "1024_safe",
    "1280_aggr",
    "1280_safe",
    "1536_safe",
];

/// Parsed six-head W4 adaptive router models (`trees_w4.json`).
struct W4Trees {
    /// Six binary GBDTs in [`W4_TIER_KEYS`] order.
    models: [Model; 6],
}

/// Parse and validate a v3 (26-feature) or v4 (30-feature) `trees_w4.json` payload.
fn parse_w4(json: &str) -> Result<W4Trees> {
    let file: ModelFile = serde_json::from_str(json).context("parsing the W4 router trees")?;
    ensure!(file.cap == CAP, "unsupported W4 router trees");
    let valid_features =
        (file.version == 3 && file.features == FEATURES) || (file.version == 4 && file.features == LAYOUT_FEATURES);
    ensure!(valid_features, "unsupported W4 router trees or statistics");
    let num_features = file.features.len();
    let mut models = Vec::with_capacity(W4_TIER_KEYS.len());
    for key in W4_TIER_KEYS {
        let raw = file
            .models
            .get(key)
            .with_context(|| format!("W4 router trees lack tier {key}"))?;
        models.push(parse_model(raw, num_features)?);
    }
    Ok(W4Trees {
        models: models.try_into().ok().expect("6 W4 router models"),
    })
}

/// Lazily initialized singleton for the embedded standard router trees.
fn trees() -> &'static Trees {
    static TREES: OnceLock<Trees> = OnceLock::new();
    TREES.get_or_init(|| parse(include_str!("trees.json")).expect("the embedded router trees are valid"))
}

/// Lazily initialized singleton for the embedded W4 adaptive router trees.
fn w4_trees() -> &'static W4Trees {
    static TREES: OnceLock<W4Trees> = OnceLock::new();
    TREES.get_or_init(|| parse_w4(include_str!("trees_w4.json")).expect("the embedded W4 router trees are valid"))
}

/// The router's choice for one page.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Route {
    /// The chosen maximum dimension: 768, 1024, 1280 or `CAP`.
    pub max_dimension: u32,
    /// Raw (logit) scores of the 768 and 1024 models; routable when >= 0.
    pub score_768: f64,
    /// Raw (logit) score of the 1024 model; routable when >= 0.
    pub score_1024: f64,
    /// Median text-line height in pixels of the capped page.
    pub line_height_px: f64,
    /// Wall-clock milliseconds spent computing router statistics.
    pub statistics_ms: f64,
    /// Blank-patch pruning chosen by the adaptive router for this page, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune_patches: Option<BlankPatchPrune>,
    /// Set when the routed run stopped by repetition, length, or low
    /// confidence and the page was rerun at `CAP` (the result is the rerun's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_net: Option<RoutedAttempt>,
    /// Mean `L_top1 - L_top2` logit margin over steps 1..=64 of an adaptive
    /// routed attempt, recorded for confidence-floor calibration and gating.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin64: Option<f32>,
    /// Conservative lower bound on expected non-whitespace characters for dense
    /// multi-line pages (`None` when sparse or non-prose).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_min_chars: Option<usize>,
    /// Whether optical layout indicates a dense multi-column page eligible for
    /// sub-page gutter tiling if full-page `CAP` still truncates early at `Eos`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multicol_tile: bool,
    /// Set when full-page `CAP` output truncated below `expected_min_chars`
    /// and the page was rescued via adaptive sub-page gutter tiling.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gutter_rescued: bool,
}

/// The routed run that the safety net replaced.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RoutedAttempt {
    /// Target maximum dimension used on the replaced routed attempt.
    pub max_dimension: u32,
    /// Stop reason that triggered the `CAP` safety-net rerun.
    pub finish_reason: crate::runner::FinishReason,
    /// Generated token count of the replaced routed attempt.
    pub output_tokens: usize,
    /// Wall-clock milliseconds spent on the replaced routed attempt.
    pub total_ms: f64,
}

/// Conservative fallback [`Route`] returned for degenerate zero-dimension images.
fn empty_route() -> Route {
    Route {
        max_dimension: CAP,
        score_768: 0.0,
        score_1024: 0.0,
        line_height_px: 0.0,
        statistics_ms: 0.0,
        prune_patches: None,
        safety_net: None,
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    }
}

/// A routed page's result that the safety net reruns at `CAP` (dense).
pub fn needs_rerun(route: &Route, finish_reason: crate::runner::FinishReason) -> bool {
    use crate::runner::FinishReason;
    (route.max_dimension != CAP || route.prune_patches.is_some())
        && matches!(
            finish_reason,
            FinishReason::Repetition | FinishReason::Length | FinishReason::LowConfidence
        )
}

/// Choose the resolution for a page after the first resize at `CAP`.
pub fn route(page: &RgbImage) -> Route {
    if page.width() == 0 || page.height() == 0 {
        return empty_route();
    }
    let started = std::time::Instant::now();
    let x = statistics(page);
    let scores: Vec<f64> = trees().models.iter().map(|m| m.raw(&x)).collect();
    let line = x[LINE_HEIGHT_PX];
    Route {
        max_dimension: choose(&scores, line, x[0].max(x[1])),
        score_768: scores[0],
        score_1024: scores[1],
        line_height_px: line,
        statistics_ms: started.elapsed().as_secs_f64() * 1000.0,
        prune_patches: None,
        safety_net: None,
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    }
}

/// Promote `chosen` up through `[768, 1024, 1280, CAP]` when downscaling
/// `(width, height)` to `chosen` would truncate the shorter side below the
/// 16-pixel patch size (`aligned_dimensions` minimum).
pub(crate) fn promote_tier_for_min_patch_side(chosen: u32, width: u32, height: u32) -> u32 {
    let long = width.max(height);
    let short = width.min(height);
    if long <= chosen || short == 0 {
        return chosen;
    }
    for tier in [768_u32, 1024, 1280, CAP] {
        if tier < chosen {
            continue;
        }
        if long <= tier {
            return tier;
        }
        let (bw, bh) = crate::preprocess::bounded_dimensions(width, height, 1, tier);
        let int_short = (u64::from(short) * u64::from(tier)) / u64::from(long);
        if bw >= 16 && bh >= 16 && int_short >= 16 {
            return tier;
        }
    }
    CAP
}

/// Choose both resolution (`768`, `1024`, `1280` or `CAP`) and optional
/// per-page blank-patch pruning from the `CAP`-resized page, taking an
/// optional margin crop and active model mode into account.
///
/// When `crop_margins` is `Some(pad)` and a margin crop exists on `page`,
/// effective line heights are computed against the cropped content box's
/// longer side (matching crop-first preparation), so pages with wide white
/// margins keep sharper text at lower target dimensions. When `mode == Some(Mode::W4)`,
/// `explicit_prune` (if `Some`) or the adaptive policy's per-page choice
/// (`Aggressive`, `Safe`, `ScanSafe`, or `None`) is returned; when
/// `mode != Some(Mode::W4)`, `prune_patches` is always `None` because stock
/// weights were trained on contiguous 2D patch grids without interior holes.
pub fn route_adaptive(
    page: &RgbImage,
    mode: Option<Mode>,
    crop_margins: Option<u32>,
    explicit_prune: Option<BlankPatchPrune>,
) -> Route {
    let crop = crop_margins.and_then(|pad| margin_crop_adaptive(page, pad));
    route_adaptive_with_crop(page, mode, crop, explicit_prune)
}

/// [`route_adaptive`] reusing a precomputed `CAP`-space [`crate::preprocess::Crop`]
/// so `Runner::plan_route` does not compute `margin_crop_adaptive` twice per page.
pub(crate) fn route_adaptive_with_crop(
    page: &RgbImage,
    mode: Option<Mode>,
    crop: Option<crate::preprocess::Crop>,
    explicit_prune: Option<BlankPatchPrune>,
) -> Route {
    if page.width() == 0 || page.height() == 0 {
        return empty_route();
    }
    let started = std::time::Instant::now();
    let stats = layout_statistics(page);
    let line = stats[LINE_HEIGHT_PX];
    let content_long = crop.map_or_else(|| stats[0].max(stats[1]), |crop| crop.width.max(crop.height) as f64);
    let (raw_dim, adaptive_prune, score_768, score_1024) = if mode == Some(Mode::W4) {
        let std_scores: Vec<f64> = trees().models.iter().map(|m| m.raw(&stats[..FEATURES.len()])).collect();
        let w4 = w4_trees();
        let w4_scores: [f64; 6] = std::array::from_fn(|i| w4.models[i].raw(&stats));
        let (dim, prune) = choose_w4_adaptive(&stats, &w4_scores, &std_scores, content_long);
        (dim, prune, std_scores[0], std_scores[1])
    } else {
        let scores: Vec<f64> = trees().models.iter().map(|m| m.raw(&stats[..FEATURES.len()])).collect();
        let (dim, _prune) = choose_adaptive(&stats, &scores, content_long);
        // Stock Exact/NearExact/Fast weights were trained on contiguous 2D patch grids without interior holes.
        (dim, None, scores[0], scores[1])
    };
    let (pw, ph) = page.dimensions();
    let max_dimension = promote_tier_for_min_patch_side(raw_dim, pw, ph);
    let prune_patches = if mode == Some(Mode::W4) {
        explicit_prune.or(adaptive_prune)
    } else {
        None
    };
    let multicol_tile = should_tile_multicol_page(pw, ph, stats[COL_GUTTER_VALLEYS], line, stats[INK_RATIO]);
    let raw_min_chars = expected_min_non_ws_chars(pw, ph, stats[INK_RATIO], stats[LINES], stats[ROW_COVERAGE]);
    let adj_min_chars = if multicol_tile {
        raw_min_chars
    } else if line > 0.0 && line <= 12.5 {
        raw_min_chars * 60 / 100
    } else {
        0
    };
    let expected_min_chars = (adj_min_chars >= 2200).then_some(adj_min_chars);
    Route {
        max_dimension,
        score_768,
        score_1024,
        line_height_px: line,
        statistics_ms: started.elapsed().as_secs_f64() * 1000.0,
        prune_patches,
        safety_net: None,
        margin64: None,
        expected_min_chars,
        multicol_tile,
        gutter_rescued: false,
    }
}

/// Estimate a lower-bounded 75th-percentile paper luma from `(gray_mean, gray_std)`.
#[inline]
fn estimated_gray_p75(x: &LayoutStatistics) -> f64 {
    x[GRAY_MEAN] + 0.6745 * x[GRAY_STD]
}

/// Returns `true` when optical layout statistics indicate ruled tables,
/// borderless tabular grids, or multi-column layouts (calibrated against
/// empirical 440-page layout percentiles so prose word-gaps, single header
/// underlines, and medium-gray `120..160` background scans do not trigger table floors).
fn is_tabular_or_multicol(x: &LayoutStatistics) -> bool {
    let non_inverted_bg = x[GRAY_MEAN] >= 120.0 && estimated_gray_p75(x) >= 176.0 && x[INK_RATIO] < 0.65;
    (non_inverted_bg && x[H_RULE_RATIO] >= 0.030 && x[V_RULE_RATIO] >= 0.008)
        || (x[INK_RATIO] < 0.65 && x[COL_GUTTER_VALLEYS] >= 3.0)
        || (non_inverted_bg && x[ROW_CELL_GAPS] >= 8.5)
}

/// Minimum allowed resolution tier under the optical table/multi-column guard.
fn tabular_min_dimension(x: &LayoutStatistics) -> u32 {
    if !is_tabular_or_multicol(x) {
        768
    } else if x[SMALL_BLOBS] >= 1.05 || x[LINE_HEIGHT_PX] < 14.0 {
        1280
    } else {
        1024
    }
}

/// Upgrade `Aggressive` pruning to `Safe` on tabular or multi-column pages
/// so table borders, minus signs, and column gutters keep their 16-px halo.
fn guard_tabular_prune(tabular: bool, prune: Option<BlankPatchPrune>) -> Option<BlankPatchPrune> {
    if tabular && prune == Some(BlankPatchPrune::Aggressive) {
        Some(BlankPatchPrune::Safe)
    } else {
        prune
    }
}

/// Select the default 16-px-halo blank-patch pruning mode for `x`:
/// - `None` on inverted/dark backgrounds (`GRAY_MEAN < 85`) or landscape colorful slides (`ASPECT > 1.15 && SATURATION > 15`),
/// - `Safe` on clean bright low-saturation paper (`GRAY_MEAN >= 200 && SATURATION <= 15`),
/// - `ScanSafe` on portrait high-saturation pages (`SATURATION > 15`) and gray/tinted scans (`85 <= GRAY_MEAN < 200`).
fn default_halo_prune(x: &LayoutStatistics) -> Option<BlankPatchPrune> {
    let gray_mean = x[GRAY_MEAN];
    let slide_like = x[ASPECT] > 1.15 && x[SATURATION] > 15.0;
    if gray_mean < DARK_PAGE_MEAN_FLOOR || slide_like {
        None
    } else if gray_mean >= 200.0 && x[SATURATION] <= 15.0 {
        Some(BlankPatchPrune::Safe)
    } else {
        Some(BlankPatchPrune::ScanSafe)
    }
}

/// Ensemble adaptive router for `Mode::W4` combining the W4-native 6-head GBDT
/// (`trees_w4.json`, trained on W4 decode-flip + numeric-flip outcomes) with
/// the free-running multi-resolution GBDTs (`trees.json`) and optical
/// prose/slide/density/table guards calibrated on `router-dev` multi-resolution sweeps.
fn choose_w4_adaptive(
    x: &LayoutStatistics,
    w4_scores: &[f64; 6],
    std_scores: &[f64],
    content_long: f64,
) -> (u32, Option<BlankPatchPrune>) {
    if x[GRAY_MEAN] < DARK_PAGE_MEAN_FLOOR {
        return (CAP, None);
    }
    let pw = w4_scores.map(sigmoid);
    let p768_std = sigmoid(std_scores[0]);
    let p1024_std = sigmoid(std_scores[1]);
    let line = x[LINE_HEIGHT_PX];
    let eff_line = |size: u32| line * (size as f64 / content_long.max(1.0)).min(1.0);
    let slide_like = x[ASPECT] > 1.15 && x[SATURATION] > 15.0;
    let dense_or_math =
        x[SMALL_BLOBS] >= 1.1 || x[LOSS_1024] >= 45.0 || x[LINE_HEIGHT_P10] < 0.0035 || x[GRAY_MEAN] < 190.0;
    let clean_prose = !dense_or_math && !slide_like && x[SATURATION] < 12.0 && x[GRAY_MEAN] >= 200.0;
    let tabular = is_tabular_or_multicol(x);
    let min_dim = tabular_min_dimension(x);
    let halo_prune = default_halo_prune(x);

    if min_dim <= 768 && pw[0] >= 0.52 && p768_std >= 0.50 && eff_line(768) >= 9.0 && !slide_like && !dense_or_math {
        return (768, halo_prune);
    }
    if min_dim <= 1024 && pw[1] >= 0.56 && p1024_std >= 0.55 && eff_line(1024) >= LINE_FLOOR_PX && clean_prose {
        return (1024, guard_tabular_prune(tabular, Some(BlankPatchPrune::Aggressive)));
    }
    if min_dim <= 1024 && pw[2] >= 0.30 && p1024_std >= 0.48 && eff_line(1024) >= LINE_FLOOR_PX {
        return (1024, halo_prune);
    }
    if pw[3] >= 0.50 && p1024_std >= 0.38 && eff_line(1280) >= LINE_FLOOR_PX && clean_prose {
        return (1280, guard_tabular_prune(tabular, Some(BlankPatchPrune::Aggressive)));
    }
    if pw[4] >= 0.26 && p1024_std >= 0.30 && eff_line(1280) >= LINE_FLOOR_PX && !slide_like {
        return (1280, halo_prune);
    }
    let allow_cap_prune = pw[5] >= 0.24 || (!tabular && (x[GRAY_MEAN] < 200.0 || x[SATURATION] > 15.0));
    let prune = allow_cap_prune.then_some(halo_prune).flatten();
    (CAP, prune)
}

/// Logistic sigmoid converting raw log-odds score into `[0, 1]` probability.
fn sigmoid(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

/// Adaptive 4-tier `{768, 1024, 1280, 1536}` resolution + per-page pruning
/// policy calibrated on `router-dev` (389 English OmniDocBench pages).
fn choose_adaptive(x: &LayoutStatistics, scores: &[f64], content_long: f64) -> (u32, Option<BlankPatchPrune>) {
    if x[GRAY_MEAN] < DARK_PAGE_MEAN_FLOOR {
        return (CAP, None);
    }
    let p768 = sigmoid(scores[0]);
    let p1024 = sigmoid(scores[1]);
    let line = x[LINE_HEIGHT_PX];
    let eff_line = |size: u32| line * (size as f64 / content_long.max(1.0)).min(1.0);

    let aspect = x[ASPECT];
    let gray_mean = x[GRAY_MEAN];
    let saturation = x[SATURATION];
    let line_p10 = x[LINE_HEIGHT_P10];
    let small_blobs = x[SMALL_BLOBS];
    let loss_1024 = x[LOSS_1024];

    // Landscape colorful slides/charts stay unpruned (`None`) and skip 1280.
    let slide_like = aspect > 1.15 && saturation > 15.0;
    // Dense formulas, tiny subscripts/footnotes, tight tables, or dark/low-contrast
    // scans avoid aggressive (no-halo) pruning and keep higher pixel resolution.
    let dense_or_math = small_blobs >= 1.1 || loss_1024 >= 45.0 || line_p10 < 0.0035 || gray_mean < 190.0;
    let clean_prose = !dense_or_math && !slide_like && saturation < 12.0 && gray_mean >= 200.0;
    let tabular = is_tabular_or_multicol(x);
    let min_dim = tabular_min_dimension(x);
    let halo_prune = default_halo_prune(x);

    if min_dim <= 768 && p768 >= 0.55 && eff_line(768) >= LINE_FLOOR_PX && !slide_like {
        return (768, halo_prune);
    }

    if min_dim <= 1024 && p1024 >= 0.60 && eff_line(1024) >= LINE_FLOOR_PX {
        let prune = if clean_prose {
            guard_tabular_prune(tabular, Some(BlankPatchPrune::Aggressive))
        } else {
            halo_prune
        };
        return (1024, prune);
    }

    if p1024 >= 0.40 && eff_line(1280) >= LINE_FLOOR_PX && !slide_like {
        let prune = if clean_prose && gray_mean >= 210.0 {
            guard_tabular_prune(tabular, Some(BlankPatchPrune::Aggressive))
        } else {
            halo_prune
        };
        return (1280, prune);
    }

    (CAP, halo_prune)
}

/// The smallest size whose model says routable (score >= 0, i.e. p >= 0.5)
/// and at which the median text line of the capped page (`line` px, long side
/// `long_side` px) keeps at least `LINE_FLOOR_PX`; else `CAP`.
fn choose(scores: &[f64], line: f64, long_side: f64) -> u32 {
    SIZES
        .iter()
        .zip(scores)
        .find(|&(&size, &score)| score >= 0.0 && line * (size as f64 / long_side).min(1.0) >= LINE_FLOOR_PX)
        .map_or(CAP, |(&size, _)| size)
}

#[cfg(test)]
mod tests;
