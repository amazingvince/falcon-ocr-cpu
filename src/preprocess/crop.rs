//! The opt-in margin crop (`GenerationOptions::crop_margins`): the content
//! box of a first-resized page from integer luma statistics, and the page's
//! preparation cut to it.
use super::{BlankPatchPrune, PreparedImage, aligned_dimensions, luma, prepare_resized_rgb_pruned, round_to_patch};
use anyhow::Result;
use image::RgbImage;
use serde::{Deserialize, Serialize};

/// A margin crop of a first-resized page (`GenerationOptions::crop_margins`):
/// the rectangle kept and the size of the page it was cut from, all in
/// first-resize pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Crop {
    /// Left coordinate of the kept rectangle in first-resize pixels.
    pub x: u32,
    /// Top coordinate of the kept rectangle in first-resize pixels.
    pub y: u32,
    /// Width of the kept rectangle in first-resize pixels.
    pub width: u32,
    /// Height of the kept rectangle in first-resize pixels.
    pub height: u32,
    /// Width of the full first-resized page this crop was cut from.
    pub first_width: u32,
    /// Height of the full first-resized page this crop was cut from.
    pub first_height: u32,
}

/// [`super::prepare_first`] of the page cut to its [`margin_crop`] with `pad`
/// pixels of padding when `crop_margins` is `Some(pad)` and the page has a crop
/// worth taking; the crop is reported in `PreparedImage::crop`. Text keeps its
/// size in first-resize pixels and only the image token count drops, but the
/// model input changes, so the runner does this only on request. `None`, or a
/// page that stays whole, gives exactly `prepare_first(first)`.
pub fn prepare_first_cropped(first: &RgbImage, crop_margins: Option<u32>) -> Result<PreparedImage> {
    prepare_first_cropped_pruned(first, crop_margins, None)
}

/// [`prepare_first_cropped`] with optional blank-patch pruning
/// ([`BlankPatchPrune`]), preserving exact original 2D spatial RoPE positions.
pub fn prepare_first_cropped_pruned(
    first: &RgbImage,
    crop_margins: Option<u32>,
    prune_patches: Option<BlankPatchPrune>,
) -> Result<PreparedImage> {
    let Some(crop) = crop_margins.and_then(|pad| margin_crop(first, pad)) else {
        return prepare_resized_rgb_pruned(first, prune_patches);
    };
    let cropped = image::imageops::crop_imm(first, crop.x, crop.y, crop.width, crop.height).to_image();
    Ok(PreparedImage {
        crop: Some(crop),
        ..prepare_resized_rgb_pruned(&cropped, prune_patches)?
    })
}

/// [`prepare_first_cropped_pruned`] using [`margin_crop_adaptive`] so outer
/// dark scanner bezels or photocopy frames are peeled before margin cropping.
pub fn prepare_first_cropped_pruned_adaptive(
    first: &RgbImage,
    crop_margins: Option<u32>,
    prune_patches: Option<BlankPatchPrune>,
) -> Result<PreparedImage> {
    let Some(crop) = crop_margins.and_then(|pad| margin_crop_adaptive(first, pad)) else {
        return prepare_resized_rgb_pruned(first, prune_patches);
    };
    let cropped = image::imageops::crop_imm(first, crop.x, crop.y, crop.width, crop.height).to_image();
    Ok(PreparedImage {
        crop: Some(crop),
        ..prepare_resized_rgb_pruned(&cropped, prune_patches)?
    })
}

/// Ink is at least this many luma levels darker than the background.
const INK_CONTRAST: u8 = 64;
/// The background, the 90th luma percentile, must be at least this light.
const LIGHT_BACKGROUND: u8 = 160;
/// A row or column with fewer ink pixels is blank.
const MIN_INK_PIXELS: u32 = 2;
/// Content rows (columns) come in runs of at least this many: lines and
/// columns of text are longer at the first resize's scale, dust specks and
/// hairlines are not.
const MIN_CONTENT_RUN: usize = 4;
/// A crop must remove at least this percentage of the page area.
const MIN_SAVING_PERCENT: u64 = 10;
/// Maximum fraction (`1 / 7`) of either page dimension inspected for an outer dark bezel.
const BEZEL_MAX_DIV: u32 = 7;
/// Mean luma drop below paper background classifying a border line as dark bezel.
const BEZEL_MEAN_DROP: u8 = 40;
/// Per-pixel luma drop below paper background used to count dark bezel pixels.
const BEZEL_DARK_DROP: u8 = 48;
/// Hard ceiling on dark bezel luma so light/medium-gray header boxes (`luma >= 115`) are never peeled.
const BEZEL_MAX_LUMA: u8 = 115;
/// Minimum percentage of dark pixels on a border line to classify it as bezel.
const BEZEL_MIN_DARK_PCT: u64 = 35;
/// Consecutive light-paper lines (`< 2%` ink) required inward of a bezel to confirm a moat.
const BEZEL_MOAT_RUN: usize = 4;
/// Maximum percentage of dark ink pixels allowed inside a clear light-paper moat line.
const BEZEL_MOAT_MAX_INK_PCT: u64 = 2;
/// Maximum anti-aliased transition lines tolerated between a dark bezel and its light moat.
const BEZEL_MAX_TRANSITION: usize = 2;
/// Minimum adjacent pixel luma jump (`|luma[i] - luma[i - 1]|`) counted as a sharp glyph stroke edge.
const REVERSE_VIDEO_EDGE_STEP: u8 = 70;
/// Minimum sharp dark-bright transitions on a single row/column to count as a glyph-bearing line.
const REVERSE_VIDEO_MIN_TRANSITIONS: usize = 6;
/// Minimum number of scan lines that must show strokes.
const REVERSE_VIDEO_MIN_LINES: usize = 3;

/// The content of a first-resized page (light background, dark ink) padded by
/// `pad` pixels and clamped to the page, or `None` when the page stays whole.
///
/// The background is the 90th percentile of the page's luma (Pillow's
/// `convert("L")`); ink is any pixel at least `INK_CONTRAST` levels darker; a
/// row or column is content when it holds at least `MIN_INK_PIXELS` ink pixels
/// and lies in a run of at least `MIN_CONTENT_RUN` such rows or columns, so
/// isolated specks up to 3 pixels across are ignored. The crop is the box from
/// the first to the last content row and column. No crop when the page has no
/// content, when the background is darker than `LIGHT_BACKGROUND` (inverted or
/// dark pages; dark scan borders and gutter shadows are ink, so they keep their
/// side of the page), when the crop would remove less than `MIN_SAVING_PERCENT`
/// of the area, when the processor's second resize of the crop would be more
/// than rounding each side to whole patches (the minimum- or maximum-area
/// rescale, fewer than 16 pixels, an aspect ratio above 200), or when the crop
/// would keep as many patches as the whole page (on small pages only, where
/// rounding to patches takes back what the crop removed). Integer arithmetic
/// throughout.
pub fn margin_crop(first: &RgbImage, pad: u32) -> Option<Crop> {
    let (width, height) = first.dimensions();
    if width == 0 || height == 0 {
        return None;
    }
    let mut histogram = [0u64; 256];
    for pixel in first.as_raw().chunks_exact(3) {
        histogram[luma(pixel) as usize] += 1;
    }
    let rank = width as u64 * height as u64 * 9 / 10;
    let mut below = 0;
    let background = histogram.iter().position(|&count| {
        below += count;
        below > rank
    })? as u8;
    if background < LIGHT_BACKGROUND {
        return None;
    }
    let ink = background - INK_CONTRAST;
    let mut rows = vec![0u32; height as usize];
    let mut columns = vec![0u32; width as usize];
    for (row, pixels) in rows.iter_mut().zip(first.as_raw().chunks_exact(width as usize * 3)) {
        for (column, pixel) in columns.iter_mut().zip(pixels.chunks_exact(3)) {
            if luma(pixel) <= ink {
                *row += 1;
                *column += 1;
            }
        }
    }
    let (left, right) = content_span(&columns)?;
    let (top, bottom) = content_span(&rows)?;
    let (x, y) = (left.saturating_sub(pad), top.saturating_sub(pad));
    let crop_width = right.saturating_add(pad).min(width) - x;
    let crop_height = bottom.saturating_add(pad).min(height) - y;
    finalize_crop(x, y, crop_width, crop_height, width, height)
}

/// Bezel-aware variant of [`margin_crop`] for scanned or photographed pages
/// framed by dark scanner-lid borders, photocopy edges, or desk strips.
///
/// First attempts [`margin_crop`]; if it returns a crop that does not touch any
/// detected outer dark bezel, that crop is returned directly. Otherwise, outer
/// contiguous dark bezel strips up to `width / 7` (left/right) and `height / 7`
/// (top/bottom) followed by a clear light-paper moat (`>= 4` lines with `< 2%`
/// ink) are peeled inward before running [`margin_crop`]'s exact content-span
/// logic inside the paper box, clamping `pad` so the bezel is never re-included.
pub fn margin_crop_adaptive(first: &RgbImage, pad: u32) -> Option<Crop> {
    let (width, height) = first.dimensions();
    if width < 16 || height < 16 {
        return None;
    }
    let pixel_count = (width as usize).checked_mul(height as usize)?;
    let rgb = first.as_raw().get(..pixel_count.checked_mul(3)?)?;
    let mut luma_buf = Vec::with_capacity(pixel_count);
    for pixel in rgb.chunks_exact(3) {
        luma_buf.push(luma(pixel));
    }

    let w = width as usize;
    let h = height as usize;
    let max_bx = (width / BEZEL_MAX_DIV) as usize;
    let max_by = (height / BEZEL_MAX_DIV) as usize;
    let (cx0, cx1) = if w > max_bx * 2 { (max_bx, w - max_bx) } else { (0, w) };
    let (cy0, cy1) = if h > max_by * 2 { (max_by, h - max_by) } else { (0, h) };
    let core_bg = percentile_90_rect(&luma_buf, w, cx0, cy0, cx1, cy1)?;
    if core_bg < LIGHT_BACKGROUND {
        return None;
    }

    let mut left_peel = detect_edge_bezel(w, max_bx, |step| col_line_class(&luma_buf, w, step, cy0, cy1, core_bg));
    if left_peel > 0 && strip_has_reverse_video_text(&luma_buf, w, 0, 0, left_peel, h) {
        left_peel = 0;
    }
    let mut right_peel = detect_edge_bezel(w, max_bx, |step| {
        col_line_class(&luma_buf, w, w - 1 - step, cy0, cy1, core_bg)
    });
    if right_peel > 0 && strip_has_reverse_video_text(&luma_buf, w, w - right_peel, 0, w, h) {
        right_peel = 0;
    }
    let mut top_peel = detect_edge_bezel(h, max_by, |step| row_line_class(&luma_buf, w, step, cx0, cx1, core_bg));
    if top_peel > 0 && strip_has_reverse_video_text(&luma_buf, w, 0, 0, w, top_peel) {
        top_peel = 0;
    }
    let mut bottom_peel = detect_edge_bezel(h, max_by, |step| {
        row_line_class(&luma_buf, w, h - 1 - step, cx0, cx1, core_bg)
    });
    if bottom_peel > 0 && strip_has_reverse_video_text(&luma_buf, w, 0, h - bottom_peel, w, h) {
        bottom_peel = 0;
    }

    let x0 = left_peel as u32;
    let x1 = width.saturating_sub(right_peel as u32);
    let y0 = top_peel as u32;
    let y1 = height.saturating_sub(bottom_peel as u32);

    let direct = margin_crop(first, pad);
    if x0 == 0 && y0 == 0 && x1 == width && y1 == height {
        return direct;
    }
    if let Some(crop) = direct
        && crop.x >= x0
        && crop.y >= y0
        && crop.x + crop.width <= x1
        && crop.y + crop.height <= y1
    {
        return Some(crop);
    }

    if x1.saturating_sub(x0) < 16 || y1.saturating_sub(y0) < 16 {
        return None;
    }
    let background = percentile_90_rect(&luma_buf, w, x0 as usize, y0 as usize, x1 as usize, y1 as usize)?;
    if background < LIGHT_BACKGROUND {
        return None;
    }
    let ink = background - INK_CONTRAST;
    let peeled_w = (x1 - x0) as usize;
    let peeled_h = (y1 - y0) as usize;
    let mut rows = vec![0u32; peeled_h];
    let mut columns = vec![0u32; peeled_w];
    for (ry, row_out) in rows.iter_mut().enumerate() {
        let row_slice = &luma_buf[(y0 as usize + ry) * w + x0 as usize..(y0 as usize + ry) * w + x1 as usize];
        for (rx, &v) in row_slice.iter().enumerate() {
            if v <= ink {
                *row_out += 1;
                columns[rx] += 1;
            }
        }
    }
    let (rel_left, rel_right) = content_span(&columns)?;
    let (rel_top, rel_bottom) = content_span(&rows)?;
    let left = x0 + rel_left;
    let right = x0 + rel_right;
    let top = y0 + rel_top;
    let bottom = y0 + rel_bottom;
    let x = left.saturating_sub(pad).max(x0);
    let y = top.saturating_sub(pad).max(y0);
    let crop_width = right.saturating_add(pad).min(x1) - x;
    let crop_height = bottom.saturating_add(pad).min(y1) - y;
    finalize_crop(x, y, crop_width, crop_height, width, height)
}

/// Verify savings, patch alignment, and patch-count reduction before returning a [`Crop`].
fn finalize_crop(x: u32, y: u32, crop_width: u32, crop_height: u32, width: u32, height: u32) -> Option<Crop> {
    let area = width as u64 * height as u64;
    let removed = area - crop_width as u64 * crop_height as u64;
    if removed * 100 < area * MIN_SAVING_PERCENT {
        return None;
    }
    let plain = (round_to_patch(crop_width), round_to_patch(crop_height));
    if aligned_dimensions(crop_width, crop_height).ok()? != plain {
        return None;
    }
    let whole = aligned_dimensions(width, height).ok()?;
    if plain.0 as u64 * plain.1 as u64 >= whole.0 as u64 * whole.1 as u64 {
        return None;
    }
    Some(Crop {
        x,
        y,
        width: crop_width,
        height: crop_height,
        first_width: width,
        first_height: height,
    })
}

/// Compute the 90th-percentile luma inside `[x0..x1) x [y0..y1)` of `luma_buf`.
fn percentile_90_rect(luma_buf: &[u8], width: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Option<u8> {
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let mut histogram = [0u64; 256];
    for y in y0..y1 {
        let row = &luma_buf[y * width + x0..y * width + x1];
        for &v in row {
            histogram[v as usize] += 1;
        }
    }
    let rank = ((x1 - x0) as u64 * (y1 - y0) as u64) * 9 / 10;
    let mut below = 0u64;
    histogram
        .iter()
        .position(|&count| {
            below += count;
            below > rank
        })
        .map(|idx| idx as u8)
}

/// Classify a single row/column sample `(sum, dark_48, ink_64, len)` as `(is_dark_bezel, is_light_moat)`.
#[inline]
fn classify_bezel_moat(sum: u64, dark_count: u64, ink_count: u64, span_len: u64, bg: u8) -> (bool, bool) {
    if span_len == 0 {
        return (false, false);
    }
    let mean_limit = bg.saturating_sub(BEZEL_MEAN_DROP).min(BEZEL_MAX_LUMA) as u64;
    let is_bezel = sum < span_len * mean_limit || dark_count * 100 >= span_len * BEZEL_MIN_DARK_PCT;
    let is_moat = ink_count * 100 < span_len * BEZEL_MOAT_MAX_INK_PCT;
    (is_bezel, is_moat)
}

/// Classify row `y` across `[x0..x1)` as `(is_dark_bezel, is_light_moat)`.
fn row_line_class(luma_buf: &[u8], width: usize, y: usize, x0: usize, x1: usize, bg: u8) -> (bool, bool) {
    let dark_48 = bg.saturating_sub(BEZEL_DARK_DROP).min(BEZEL_MAX_LUMA);
    let ink_64 = bg.saturating_sub(INK_CONTRAST);
    let mut sum = 0u64;
    let mut dark_count = 0u64;
    let mut ink_count = 0u64;
    for &v in &luma_buf[y * width + x0..y * width + x1] {
        sum += v as u64;
        if v <= dark_48 {
            dark_count += 1;
        }
        if v <= ink_64 {
            ink_count += 1;
        }
    }
    classify_bezel_moat(sum, dark_count, ink_count, (x1 - x0) as u64, bg)
}

/// Classify column `x` across `[y0..y1)` as `(is_dark_bezel, is_light_moat)`.
fn col_line_class(luma_buf: &[u8], width: usize, x: usize, y0: usize, y1: usize, bg: u8) -> (bool, bool) {
    let dark_48 = bg.saturating_sub(BEZEL_DARK_DROP).min(BEZEL_MAX_LUMA);
    let ink_64 = bg.saturating_sub(INK_CONTRAST);
    let mut sum = 0u64;
    let mut dark_count = 0u64;
    let mut ink_count = 0u64;
    for y in y0..y1 {
        let v = luma_buf[y * width + x];
        sum += v as u64;
        if v <= dark_48 {
            dark_count += 1;
        }
        if v <= ink_64 {
            ink_count += 1;
        }
    }
    classify_bezel_moat(sum, dark_count, ink_count, (y1 - y0) as u64, bg)
}

/// Look for contrast within the strip, independently of the paper color.
/// A run of letters can cross many edges on just one axis. A single glyph
/// can have only one stroke, but unlike a straight scanner reflection it
/// has edges across both rows and columns.
fn strip_has_reverse_video_text(luma_buf: &[u8], width: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> bool {
    let strokes = |start: usize, step: usize, len: usize| {
        (1..len)
            .filter(|&i| {
                let pos = start + i * step;
                luma_buf[pos].abs_diff(luma_buf[pos - step]) >= REVERSE_VIDEO_EDGE_STEP
            })
            .take(REVERSE_VIDEO_MIN_TRANSITIONS)
            .count()
    };
    let evidence = |start: usize, stride: usize, lines: usize, step: usize, len: usize| {
        let mut single = 0;
        let mut repeated = 0;
        for i in 0..lines {
            let edges = strokes(start + i * stride, step, len);
            single += usize::from(edges >= 2);
            repeated += usize::from(edges >= REVERSE_VIDEO_MIN_TRANSITIONS);
            if repeated >= REVERSE_VIDEO_MIN_LINES {
                break;
            }
        }
        (single >= REVERSE_VIDEO_MIN_LINES, repeated >= REVERSE_VIDEO_MIN_LINES)
    };
    let origin = y0 * width + x0;
    let (rows, row_text) = evidence(origin, width, y1 - y0, 1, x1 - x0);
    if row_text {
        return true;
    }
    let (cols, col_text) = evidence(origin, 1, x1 - x0, width, y1 - y0);
    col_text || (rows && cols)
}

/// Detect how many contiguous outer lines (up to `max_bezel`, followed by a
/// `>= BEZEL_MOAT_RUN` light-paper moat) belong to a dark bezel strip.
fn detect_edge_bezel(len: usize, max_bezel: usize, mut line_class: impl FnMut(usize) -> (bool, bool)) -> usize {
    let mut bezel_end = 0usize;
    while bezel_end < max_bezel && bezel_end < len {
        let (is_bezel, _) = line_class(bezel_end);
        if !is_bezel {
            break;
        }
        bezel_end += 1;
    }
    if bezel_end == 0 {
        return 0;
    }
    let search_end = (bezel_end + BEZEL_MAX_TRANSITION).min(len.saturating_sub(BEZEL_MOAT_RUN));
    for moat_start in bezel_end..=search_end {
        if (0..BEZEL_MOAT_RUN).all(|off| line_class(moat_start + off).1) {
            return moat_start;
        }
    }
    0
}

/// The first content line and the one after the last, given the ink pixels of
/// each row (or column): lines with at least `MIN_INK_PIXELS` in runs of at
/// least `MIN_CONTENT_RUN`.
fn content_span(ink_per_line: &[u32]) -> Option<(u32, u32)> {
    let mut span: Option<(usize, usize)> = None;
    let mut run_start = 0;
    // A blank line after the last one closes the final run.
    for (index, &ink) in ink_per_line.iter().chain(std::iter::once(&0)).enumerate() {
        if ink >= MIN_INK_PIXELS {
            continue;
        }
        if index - run_start >= MIN_CONTENT_RUN {
            span = Some((span.map_or(run_start, |(first, _)| first), index));
        }
        run_start = index + 1;
    }
    span.map(|(first, end)| (first as u32, end as u32))
}

#[cfg(test)]
mod tests {
    use super::super::prepare_first;
    use super::*;

    /// An off-white page with dark diagonal hatching over `content` (x0, y0,
    /// x1, y1): every row and column of that box holds ink, nothing else does.
    fn page(width: u32, height: u32, content: (u32, u32, u32, u32)) -> RgbImage {
        let (x0, y0, x1, y1) = content;
        RgbImage::from_fn(width, height, |x, y| {
            let ink = (x0..x1).contains(&x) && (y0..y1).contains(&y) && (x + y) % 3 == 0;
            image::Rgb(if ink { [20, 20, 30] } else { [250, 248, 240] })
        })
    }

    fn crop(x: u32, y: u32, width: u32, height: u32, first_width: u32, first_height: u32) -> Option<Crop> {
        Some(Crop {
            x,
            y,
            width,
            height,
            first_width,
            first_height,
        })
    }

    #[test]
    fn margin_crop_pads_the_content_box_and_ignores_specks() {
        let first = page(800, 1000, (150, 200, 650, 700));
        assert_eq!(margin_crop(&first, 24), crop(126, 176, 548, 548, 800, 1000));
        assert_eq!(margin_crop(&first, 0), crop(150, 200, 500, 500, 800, 1000));
        // The padding stops at the page's edges.
        let corner = page(800, 1000, (10, 5, 400, 500));
        assert_eq!(margin_crop(&corner, 24), crop(0, 0, 424, 524, 800, 1000));
        // Specks: single ink pixels, a 2-pixel dash and a 3 x 3 blot are
        // ignored; a 4 x 4 mark is content and the crop grows to keep it.
        let mut specked = first.clone();
        let blots = [
            (3, 3, 1),
            (790, 40, 1),
            (40, 990, 1),
            (700, 900, 1),
            (4, 3, 1),
            (60, 60, 3),
        ];
        for (x0, y0, size) in blots {
            for (x, y) in (x0..x0 + size).flat_map(|x| (y0..y0 + size).map(move |y| (x, y))) {
                specked.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        assert_eq!(margin_crop(&specked, 24), margin_crop(&first, 24));
        for (x, y) in (60..64).flat_map(|x| (60..64).map(move |y| (x, y))) {
            specked.put_pixel(x, y, image::Rgb([0, 0, 0]));
        }
        assert_eq!(margin_crop(&specked, 24), crop(36, 36, 638, 688, 800, 1000));
        // Runs: lines 1-4 and 10-14 hold content, the run 6-8 is too short.
        assert_eq!(
            content_span(&[0, 5, 5, 5, 5, 0, 2, 2, 2, 0, 9, 9, 9, 9, 9]),
            Some((1, 15))
        );
        assert_eq!(content_span(&[1, 1, 1, 1, 1, 1]), None);
    }

    #[test]
    fn margin_crop_leaves_blank_dark_and_nearly_full_pages_whole() {
        assert_eq!(margin_crop(&page(800, 1000, (0, 0, 0, 0)), 24), None);
        // Inverted and mid-gray pages: the background is not light.
        let on = |background: u8, ink: u8| {
            RgbImage::from_fn(800, 1000, |x, y| {
                let text = (300..500).contains(&x) && (400..600).contains(&y) && (x + y) % 3 == 0;
                image::Rgb([if text { ink } else { background }; 3])
            })
        };
        assert_eq!(margin_crop(&on(30, 240), 24), None);
        assert_eq!(margin_crop(&on(140, 20), 24), None);
        assert!(margin_crop(&on(200, 20), 24).is_some());
        // Removing 9.9% of the area is not worth it; 10% is.
        assert_eq!(margin_crop(&page(1000, 1000, (0, 0, 1000, 901)), 0), None);
        assert_eq!(
            margin_crop(&page(1000, 1000, (0, 0, 1000, 900)), 0),
            crop(0, 0, 1000, 900, 1000, 1000)
        );
        // The second resize must stay a rounding to whole patches: 40 x 40
        // pixels would be scaled up to the minimum area, 600 x 6 is too thin.
        let small = page(800, 1000, (380, 480, 420, 520));
        assert_eq!(margin_crop(&small, 0), None);
        assert_eq!(margin_crop(&small, 24), crop(356, 456, 88, 88, 800, 1000));
        assert_eq!(margin_crop(&page(800, 1000, (100, 500, 700, 506)), 0), None);
        assert_eq!(margin_crop(&RgbImage::new(0, 0), 24), None);
        // A crop must save patches: 90 x 58 pixels round to the 96 x 64 of
        // the whole 90 x 70 page.
        let short = page(90, 70, (0, 0, 90, 34));
        assert_eq!(margin_crop(&short, 24), None);
        assert_eq!(margin_crop(&short, 8), crop(0, 0, 90, 42, 90, 70));
    }

    #[test]
    fn cropped_preparation_is_the_uncropped_one_unless_a_crop_applies() {
        let bits = |prepared: &PreparedImage| {
            let patches: Vec<u32> = prepared.patches.iter().map(|v| v.to_bits()).collect();
            let positions: Vec<[u32; 2]> = prepared.positions_hw.iter().map(|p| p.map(f32::to_bits)).collect();
            (prepared.width, prepared.height, patches, positions)
        };
        let first = page(800, 1000, (150, 200, 650, 700));
        let whole = prepare_first(&first).unwrap();
        // Off (the default): bitwise the uncropped input, and no crop reported.
        let off = prepare_first_cropped(&first, None).unwrap();
        assert_eq!((bits(&off), off.crop), (bits(&whole), None));
        // On, for a page that stays whole: the same.
        let full = page(800, 1000, (10, 10, 790, 990));
        let kept = prepare_first_cropped(&full, Some(24)).unwrap();
        assert_eq!((bits(&kept), kept.crop), (bits(&prepare_first(&full).unwrap()), None));
        // A crop is the unchanged second resize and packing of the cut page:
        // 34 x 34 patches instead of 50 x 62.
        let cropped = prepare_first_cropped(&first, Some(24)).unwrap();
        assert_eq!(cropped.crop, crop(126, 176, 548, 548, 800, 1000));
        let cut = image::imageops::crop_imm(&first, 126, 176, 548, 548).to_image();
        assert_eq!(bits(&cropped), bits(&prepare_first(&cut).unwrap()));
        assert_eq!(
            (cropped.positions_hw.len(), whole.positions_hw.len()),
            (34 * 34, 50 * 62)
        );
    }

    #[test]
    fn cropped_preparation_forwards_scan_safe_pruning() {
        // Gray-shaded page with sparse ink blocks separated by a wide blank interior.
        let mut img = RgbImage::from_fn(512, 512, |x, y| {
            let v = (204u32.saturating_sub((x.abs_diff(256) + y.abs_diff(256)) / 16)) as u8;
            image::Rgb([v, v, v])
        });
        for y in 160..200u32 {
            for x in 160..352u32 {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([30, 30, 30]));
                }
            }
        }
        let prepared = prepare_first_cropped_pruned(&img, Some(24), Some(BlankPatchPrune::ScanSafe)).unwrap();
        assert!(prepared.crop.is_some());
        assert!(prepared.pruned_patches.is_some());
        let unpruned = prepare_first_cropped_pruned(&img, None, Some(BlankPatchPrune::ScanSafe)).unwrap();
        assert!(unpruned.pruned_patches.unwrap() > 0);
    }

    #[test]
    fn adaptive_margin_crop_peels_outer_scanner_bezel_while_legacy_stays_whole() {
        // 800x1000 page with 12-px black scanner bezel on all 4 edges,
        // 80-px white margin [12..92), and interior text in [92..708) x [92..908).
        let mut img = page(800, 1000, (92, 92, 708, 908));
        for y in 0..1000u32 {
            for x in 0..800u32 {
                if !(12..788).contains(&x) || !(12..988).contains(&y) {
                    img.put_pixel(x, y, image::Rgb([12, 12, 14]));
                }
            }
        }
        // Legacy margin_crop treats row/col 0..12 as ink -> returns None.
        assert_eq!(margin_crop(&img, 24), None);

        // Adaptive margin crop peels the 12-px black bezel and crops to text + 24px pad.
        assert_eq!(margin_crop_adaptive(&img, 24), crop(68, 68, 664, 864, 800, 1000));
        // On a page with generous top/bottom margins and large padding (pad=120),
        // horizontal padding clamps at the peeled bezel boundary (x=12) and never
        // re-includes the dark bezel.
        let mut wide_tb = page(800, 1000, (92, 220, 708, 780));
        for y in 0..1000u32 {
            for x in 0..800u32 {
                if !(12..788).contains(&x) || !(12..988).contains(&y) {
                    wide_tb.put_pixel(x, y, image::Rgb([12, 12, 14]));
                }
            }
        }
        assert_eq!(margin_crop_adaptive(&wide_tb, 120), crop(12, 100, 776, 800, 800, 1000));

        let prepared = prepare_first_cropped_pruned_adaptive(&img, Some(24), Some(BlankPatchPrune::ScanSafe)).unwrap();
        assert_eq!(prepared.crop, crop(68, 68, 664, 864, 800, 1000));
    }

    #[test]
    fn adaptive_margin_crop_excludes_single_edge_bezel_and_preserves_clean_pages() {
        // Left-only 12-px black bezel + 80-px white margin, generous white margins elsewhere.
        let mut left_bezel = page(800, 1000, (92, 200, 580, 750));
        for y in 0..1000u32 {
            for x in 0..12u32 {
                left_bezel.put_pixel(x, y, image::Rgb([10, 10, 10]));
            }
        }
        // Legacy margin_crop crops top/bottom/right but includes the left bezel at x=0!
        let legacy = margin_crop(&left_bezel, 24).expect("legacy crops other sides");
        assert_eq!(legacy.x, 0);
        // Adaptive margin crop peels the left bezel too.
        assert_eq!(
            margin_crop_adaptive(&left_bezel, 24),
            crop(68, 176, 536, 598, 800, 1000)
        );

        // Clean page without bezel matches legacy margin_crop identically.
        let clean = page(800, 1000, (150, 200, 650, 700));
        assert_eq!(margin_crop_adaptive(&clean, 24), margin_crop(&clean, 24));

        // Dark/inverted page remains None.
        let dark = RgbImage::from_fn(800, 1000, |x, y| {
            let text = (300..500).contains(&x) && (400..600).contains(&y) && (x + y) % 3 == 0;
            image::Rgb([if text { 240 } else { 30 }; 3])
        });
        assert_eq!(margin_crop_adaptive(&dark, 24), None);
    }

    #[test]
    fn adaptive_margin_crop_protects_reverse_video_banners_and_gray_headers_while_peeling_bezels() {
        // 1. Dark scanner bezel WITH a single bright specular reflection line (<= 2 transitions)
        // around a white page MUST still be peeled.
        let mut bezel_with_glint = page(800, 1000, (92, 92, 708, 908));
        for y in 0..1000u32 {
            for x in 0..800u32 {
                if !(12..788).contains(&x) || !(12..988).contains(&y) {
                    let glint = (x == 400 && y < 12) || (y == 500 && x < 12);
                    let c = if glint { [248, 248, 248] } else { [16, 16, 18] };
                    bezel_with_glint.put_pixel(x, y, image::Rgb(c));
                }
            }
        }
        assert_eq!(
            margin_crop_adaptive(&bezel_with_glint, 24),
            crop(68, 68, 664, 864, 800, 1000),
            "dark scanner bezel with single reflection line must still be peeled"
        );

        // 2. Dark reverse-video title banner (y = 0..56, dark navy/black) containing white
        // glyph-like character strokes ("INVOICE #94821") above a white gap (56..140) + body
        // text (140..700) + generous bottom white margin (700..1000) MUST NOT be peeled!
        let mut invoice = page(800, 1000, (80, 140, 720, 700));
        for y in 0..56u32 {
            for x in 0..800u32 {
                invoice.put_pixel(x, y, image::Rgb([18, 22, 32]));
            }
        }
        // Render 12 white character-like glyph boxes across x = 48..288, y = 14..42.
        for glyph_idx in 0..12u32 {
            let gx = 48 + glyph_idx * 20;
            for y in 14..42u32 {
                for dx in 0..12u32 {
                    let stroke = !(3..9).contains(&dx) || (14..17).contains(&y) || (26..29).contains(&y);
                    if stroke {
                        invoice.put_pixel(gx + dx, y, image::Rgb([248, 248, 248]));
                    }
                }
            }
        }
        let invoice_crop = margin_crop_adaptive(&invoice, 24).expect("bottom blank margin should crop");
        assert_eq!(
            invoice_crop.y, 0,
            "reverse-video top header banner must NOT be guillotined: {invoice_crop:?}"
        );
        assert_eq!(Some(invoice_crop), crop(0, 0, 800, 724, 800, 1000));

        // Three glyphs occupy less than 1.5% of the banner.
        for y in 14..42 {
            for x in 108..288 {
                invoice.put_pixel(x, y, image::Rgb([18, 22, 32]));
            }
        }
        assert_eq!(margin_crop_adaptive(&invoice, 24), Some(invoice_crop));

        // Amber letters contrast with the banner even below paper white.
        for pixel in invoice.pixels_mut() {
            if pixel.0 == [248, 248, 248] {
                *pixel = image::Rgb([249, 217, 117]);
            }
        }
        assert_eq!(margin_crop_adaptive(&invoice, 24), Some(invoice_crop));

        // A lone page number has too few strokes for a line of text.
        for y in 14..42 {
            for x in 48..108 {
                let digit = (56..60).contains(&x) || y >= 39 && (50..66).contains(&x);
                let color = if digit { [255; 3] } else { [18, 22, 32] };
                invoice.put_pixel(x, y, image::Rgb(color));
            }
        }
        assert_eq!(margin_crop_adaptive(&invoice, 24), Some(invoice_crop));

        // 3. Medium-gray header box (luma = 130 >= 115) above white gap + body text MUST NOT be peeled.
        let mut gray_header = page(800, 1000, (80, 140, 720, 700));
        for y in 0..52u32 {
            for x in 0..800u32 {
                gray_header.put_pixel(x, y, image::Rgb([130, 130, 130]));
            }
        }
        let gray_crop = margin_crop_adaptive(&gray_header, 24).expect("bottom blank margin should crop");
        assert_eq!(
            gray_crop.y, 0,
            "medium-gray header box (luma >= 115) must never be peeled as a bezel: {gray_crop:?}"
        );
    }
}
