//! Image preparation for the pinned Falcon-OCR v1.5 processor.
//!
//! The two resizing stages are intentional. Each performs uint8 bicubic
//! resampling, including quantization between the horizontal and vertical passes.
//! Replacing them with a single float resize changes the model input.
//!
//! The Pillow resampling port is in `resample`, the opt-in margin crop in
//! `crop`.
mod crop;
/// Adaptive sub-page gutter and horizontal-band tiler for ultra-dense pages.
pub mod gutter;
mod resample;

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageFormat, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub use crop::{
    Crop, margin_crop, margin_crop_adaptive, prepare_first_cropped, prepare_first_cropped_pruned,
    prepare_first_cropped_pruned_adaptive,
};
pub use gutter::{
    GutterSplitConfig, PlannedTile, ZoneKind, crop_tiles, expected_min_non_ws_chars, plan_gutter_tiles,
    plan_gutter_zones, should_tile_multicol_page,
};
pub(crate) use resample::{Filter, resize_gray};
use resample::{resize_bicubic, resize_gray16, resize_nearest, resize_premultiplied};

/// Opt-in pruning of uniform blank-background 16x16 patches while preserving
/// every kept patch's exact original 2D spatial RoPE coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BlankPatchPrune {
    /// Keep every ink patch (`min_luma <= bg - 24` or `max_luma - min_luma >= 24`),
    /// an 8-connected 1-patch (16 px) safety halo around ink, and a stride-4 spatial anchor grid.
    Safe,
    /// Keep every ink patch (`min_luma <= bg - 24` or `max_luma - min_luma >= 24`)
    /// plus a stride-3 spatial anchor grid (no halo).
    Aggressive,
    /// Noise- and chroma-tolerant pruning for gray-tinted, colored-slide, or
    /// vignetted scans (median luma `>= 85`): classifies a 16x16 patch as blank
    /// when its 90th-to-10th percentile luma spread is `<= 16`, its
    /// 2x2-smoothed local luma gradient is `<= 18` (after suppressing isolated
    /// 1-pixel dust impulses), and its 2x2 opponent chroma gradients (`R - G`,
    /// `B - G`) stay flat, keeping an 8-connected 1-patch safety halo and a
    /// stride-4 spatial anchor grid.
    ScanSafe,
}

impl BlankPatchPrune {
    /// CLI flag value string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Aggressive => "aggressive",
            Self::ScanSafe => "scan-safe",
        }
    }
}

impl std::str::FromStr for BlankPatchPrune {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "safe" => Ok(Self::Safe),
            "aggressive" => Ok(Self::Aggressive),
            "scan-safe" => Ok(Self::ScanSafe),
            _ => anyhow::bail!("unknown blank-patch prune mode `{s}` (expected safe, aggressive, or scan-safe)"),
        }
    }
}

/// Side length in pixels of a square image patch.
pub const PATCH_SIZE: usize = 16;
/// Number of RGB values in one patch.
pub const PATCH_VALUES: usize = PATCH_SIZE * PATCH_SIZE * 3;
const MIN_PIXELS: u64 = 56 * 56;
const MAX_PIXELS: u64 = 28 * 28 * 1280 * 10;
/// The most pixels the pinned Pillow opens (`2 * 89_478_485`).
const PILLOW_MAX_PIXELS: u64 = 2 * 89_478_485;

/// Resized image dimensions, normalized patches and their positions.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub width: usize,
    pub height: usize,
    /// Grid row-major patches, each containing row-major RGB pixels.
    pub patches: Vec<f32>,
    /// Per-patch [height, width] positions. FP32 sqrt uses IEEE rounding; the
    /// reference PyTorch MKL sqrt can differ by an ULP (see frozen fixtures).
    pub positions_hw: Vec<[f32; 2]>,
    /// The margin crop this input was cut to after the first resize
    /// ([`prepare_first_cropped`]), if one was applied.
    pub crop: Option<Crop>,
    /// Blank 16x16 patches dropped when [`BlankPatchPrune`] was requested
    /// (`Some(0)` when pruning left the page whole, `None` when not requested).
    pub pruned_patches: Option<usize>,
}

/// Apply both resize stages, normalization and patch packing to an RGB image.
/// Dimensions must be nonzero and satisfy `0 < min_dimension <= max_dimension`;
/// an aspect ratio that produces a zero-sized first resize is rejected.
pub fn prepare_rgb(image: &RgbImage, min_dimension: u32, max_dimension: u32) -> Result<PreparedImage> {
    prepare_resized_rgb(&first_resize_rgb(image, min_dimension, max_dimension)?)
}

/// The processor's first (aspect-preserving) resize of an RGB image.
pub fn first_resize_rgb(image: &RgbImage, min_dimension: u32, max_dimension: u32) -> Result<RgbImage> {
    let (width, height) = image.dimensions();
    ensure!(width > 0 && height > 0, "image dimensions must be nonzero");
    ensure!(
        min_dimension > 0 && min_dimension <= max_dimension,
        "expected 0 < min_dimension <= max_dimension"
    );

    let (first_width, first_height) = bounded_dimensions(width, height, min_dimension, max_dimension);
    ensure!(
        first_width > 0 && first_height > 0,
        "the upstream aspect-preserving resize produces a zero dimension"
    );
    ensure!(
        (first_width as u64) * (first_height as u64) <= PILLOW_MAX_PIXELS,
        "first resize {first_width} x {first_height} exceeds maximum {PILLOW_MAX_PIXELS} pixels"
    );
    Ok(resize_bicubic(image, first_width, first_height))
}

/// The second resize, normalization and patch packing of a first-resized page.
pub fn prepare_first(first: &RgbImage) -> Result<PreparedImage> {
    prepare_resized_rgb(first)
}

/// Pillow's `convert("L")` of one RGB pixel: ITU-R 601-2 luma in 16-bit fixed
/// point. The margin crop and the router's statistics both use it.
pub(crate) fn luma(pixel: &[u8]) -> u8 {
    ((pixel[0] as u32 * 19595 + pixel[1] as u32 * 38470 + pixel[2] as u32 * 7471 + 0x8000) >> 16) as u8
}

/// Decode a PNG or JPEG and preserve Pillow's source-mode first resize.
/// Metadata orientation and color profiles are not applied, matching upstream.
pub fn prepare_file(path: &Path, min_dimension: u32, max_dimension: u32) -> Result<PreparedImage> {
    prepare_file_timed(path, min_dimension, max_dimension).map(|(image, _)| image)
}

/// Return prepared image and milliseconds spent reading/decoding the file,
/// excluding resizing, normalization, and patch packing.
pub fn prepare_file_timed(path: &Path, min_dimension: u32, max_dimension: u32) -> Result<(PreparedImage, f64)> {
    let (source, decode_ms) = decode_file(path)?;
    Ok((
        prepare_resized_rgb(&source.first_resize(min_dimension, max_dimension)?)?,
        decode_ms,
    ))
}

/// A decoded PNG or JPEG in the form the processor's first resize starts
/// from (its source mode), so one decode can serve several resizes.
pub struct SourceImage {
    pixels: SourcePixels,
    /// PNG bit depth and colour type from IHDR.
    png: Option<(u8, u8)>,
}

enum SourcePixels {
    Dynamic(DynamicImage),
    /// The inverted CMYK samples of a four-component JPEG.
    #[cfg_attr(not(feature = "turbojpeg"), allow(dead_code))]
    Cmyk(RgbaImage),
}

/// Read and decode a PNG or JPEG; also returns the milliseconds spent.
pub fn decode_file(path: &Path) -> Result<(SourceImage, f64)> {
    let decode_started = std::time::Instant::now();
    let bytes = std::fs::read(path).with_context(|| format!("reading image {}", path.display()))?;
    let format = image::guess_format(&bytes)?;
    ensure!(
        matches!(format, ImageFormat::Png | ImageFormat::Jpeg),
        "only PNG and JPEG files are supported"
    );
    let pixels = if format == ImageFormat::Jpeg {
        decode_jpeg(&bytes)?
    } else {
        SourcePixels::Dynamic(image::load_from_memory_with_format(&bytes, format)?)
    };
    let png = if format == ImageFormat::Png {
        ensure!(bytes.len() >= 29 && &bytes[12..16] == b"IHDR", "missing PNG IHDR");
        Some((bytes[24], bytes[25]))
    } else {
        None
    };
    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    Ok((SourceImage { pixels, png }, decode_ms))
}

impl SourceImage {
    /// Original decoded width and height in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        match &self.pixels {
            SourcePixels::Dynamic(decoded) => (decoded.width(), decoded.height()),
            SourcePixels::Cmyk(cmyk) => cmyk.dimensions(),
        }
    }

    /// The processor's first resize in the source mode, then RGB (Pillow-exact).
    pub fn first_resize(&self, min_dimension: u32, max_dimension: u32) -> Result<RgbImage> {
        let (width, height) = self.dimensions();
        ensure!(
            min_dimension > 0 && min_dimension <= max_dimension,
            "expected 0 < min_dimension <= max_dimension"
        );
        ensure!(width > 0 && height > 0, "image dimensions must be nonzero");
        let (w, h) = bounded_dimensions(width, height, min_dimension, max_dimension);
        ensure!(
            w > 0 && h > 0,
            "the upstream aspect-preserving resize produces a zero dimension"
        );
        ensure!(
            (w as u64) * (h as u64) <= PILLOW_MAX_PIXELS,
            "first resize {w} x {h} exceeds maximum {PILLOW_MAX_PIXELS} pixels"
        );
        let resize = (w, h) != (width, height);
        Ok(match &self.pixels {
            SourcePixels::Cmyk(cmyk) => {
                let colors = RgbImage::from_fn(width, height, |x, y| {
                    let p = cmyk.get_pixel(x, y);
                    image::Rgb([p[0], p[1], p[2]])
                });
                let blacks = RgbImage::from_fn(width, height, |x, y| image::Rgb([cmyk.get_pixel(x, y)[3]; 3]));
                let colors = resize_bicubic(&colors, w, h);
                let blacks = resize_bicubic(&blacks, w, h);
                let resized = RgbaImage::from_fn(w, h, |x, y| {
                    let c = colors.get_pixel(x, y);
                    image::Rgba([c[0], c[1], c[2], blacks.get_pixel(x, y)[0]])
                });
                cmyk_to_rgb(&resized)
            }
            SourcePixels::Dynamic(decoded) => {
                if let Some((depth, color)) = self.png {
                    if color == 0 && depth == 16 {
                        let values = decoded.to_luma16();
                        let values = resize_gray16(values.as_raw(), width, height, w, h);
                        RgbImage::from_fn(w, h, |x, y| {
                            image::Rgb([values[(y * w + x) as usize].min(255) as u8; 3])
                        })
                    } else if color == 3 || (color == 0 && depth == 1) {
                        let rgb = decoded.to_rgb8();
                        // Pillow always uses nearest for modes P and 1 on this first call.
                        resize_nearest(&rgb, w, h)?
                    } else if matches!(color, 4 | 6) && resize {
                        let rgba = pillow_rgba8(decoded, depth);
                        resize_premultiplied(&rgba, w, h)
                    } else {
                        // tRNS metadata on RGB/L is ignored by PIL.convert("RGB"); do not
                        // mistakenly treat expanded tRNS pixels as an original RGBA mode.
                        let rgba = pillow_rgba8(decoded, depth);
                        let rgb = DynamicImage::ImageRgba8(rgba).to_rgb8();
                        resize_bicubic(&rgb, w, h)
                    }
                } else {
                    resize_bicubic(&decoded.to_rgb8(), w, h)
                }
            }
        })
    }
}

/// Without the `turbojpeg` feature: the `image` crate's JPEG decoder, which
/// converts CMYK itself. Not Pillow-exact (`auto::Resolved::image_decoder`
/// says so).
#[cfg(not(feature = "turbojpeg"))]
fn decode_jpeg(bytes: &[u8]) -> Result<SourcePixels> {
    Ok(SourcePixels::Dynamic(DynamicImage::ImageRgb8(
        image::load_from_memory_with_format(bytes, ImageFormat::Jpeg)?.to_rgb8(),
    )))
}

#[cfg(feature = "turbojpeg")]
fn decode_jpeg(bytes: &[u8]) -> Result<SourcePixels> {
    let info = check_jpeg_size(bytes)?;
    if info.components == 4 {
        let mut decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::CMYK)?;
        ensure!(decoded.pitch == decoded.width * 4, "unexpected CMYK row stride");
        // Pillow raw mode CMYK;I inverts libjpeg's CMYK samples before resizing.
        for value in &mut decoded.pixels {
            *value = 255 - *value;
        }
        let cmyk = RgbaImage::from_raw(decoded.width.try_into()?, decoded.height.try_into()?, decoded.pixels)
            .context("inconsistent CMYK dimensions")?;
        return Ok(SourcePixels::Cmyk(cmyk));
    }
    // libjpeg-turbo uses the accurate integer IDCT and fancy chroma upsampling
    // by default, as does the pinned Pillow JPEG decoder.
    let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB)?;
    ensure!(decoded.pitch == decoded.width * 3, "unexpected JPEG row stride");
    let rgb = RgbImage::from_raw(decoded.width.try_into()?, decoded.height.try_into()?, decoded.pixels)
        .context("inconsistent JPEG dimensions")?;
    Ok(SourcePixels::Dynamic(DynamicImage::ImageRgb8(rgb)))
}

#[cfg(all(test, feature = "turbojpeg"))]
fn decode_jpeg_rgb(bytes: &[u8]) -> Result<RgbImage> {
    match decode_jpeg(bytes)? {
        SourcePixels::Dynamic(img) => Ok(img.into_rgb8()),
        SourcePixels::Cmyk(cmyk) => Ok(cmyk_to_rgb(&cmyk)),
    }
}

fn cmyk_to_rgb(source: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(source.width(), source.height(), |x, y| {
        let cmyk = source.get_pixel(x, y);
        let nonblack = 255 - cmyk[3] as u32;
        image::Rgb(std::array::from_fn(|channel| {
            let product = cmyk[channel] as u32 * nonblack + 128;
            (nonblack - ((product + (product >> 8)) >> 8)) as u8
        }))
    })
}

fn pillow_rgba8(decoded: &DynamicImage, depth: u8) -> RgbaImage {
    if depth != 16 {
        return decoded.to_rgba8();
    }
    // Pillow truncates the low byte of truecolor/alpha 16-bit PNG samples.
    // image::to_rgba8 instead rescales, which differs for some channel values.
    let source = decoded.to_rgba16();
    RgbaImage::from_fn(source.width(), source.height(), |x, y| {
        image::Rgba(source.get_pixel(x, y).0.map(|value| (value >> 8) as u8))
    })
}

#[cfg(feature = "turbojpeg")]
struct JpegInfo {
    components: u8,
}

/// Refuse a JPEG whose header claims more pixels than the pinned Pillow
/// opens ([`PILLOW_MAX_PIXELS`]): the `turbojpeg` crate allocates the output
/// buffer the header claims before decoding, and a failed allocation aborts
/// the process instead of failing the page.
#[cfg(feature = "turbojpeg")]
fn check_jpeg_size(bytes: &[u8]) -> Result<JpegInfo> {
    let frame = jpeg_frame(bytes)?;
    let dimension = |at: usize| u16::from_be_bytes([bytes[frame + at], bytes[frame + at + 1]]) as u64;
    let (height, width) = (dimension(3), dimension(5));
    ensure!(
        width * height <= PILLOW_MAX_PIXELS,
        "the JPEG is {width} x {height} pixels, more than the {PILLOW_MAX_PIXELS} Pillow opens"
    );
    Ok(JpegInfo {
        components: bytes[frame + 7],
    })
}

/// The offset of a JPEG frame header's length field, followed by the
/// precision, the height, the width and the component count.
#[cfg(feature = "turbojpeg")]
fn jpeg_frame(bytes: &[u8]) -> Result<usize> {
    let mut offset = 2;
    while offset + 1 < bytes.len() {
        ensure!(bytes[offset] == 255, "invalid JPEG marker");
        while offset < bytes.len() && bytes[offset] == 255 {
            offset += 1;
        }
        let marker = *bytes.get(offset).context("truncated JPEG marker")?;
        offset += 1;
        if matches!(marker, 0xd8 | 0x01 | 0xd0..=0xd7) {
            continue;
        }
        ensure!(!matches!(marker, 0xd9 | 0xda), "JPEG frame header is missing");
        let length_bytes: [u8; 2] = bytes
            .get(offset..offset + 2)
            .context("truncated JPEG length")?
            .try_into()?;
        let length = u16::from_be_bytes(length_bytes) as usize;
        ensure!(
            length >= 2 && offset + length <= bytes.len(),
            "invalid JPEG segment length"
        );
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            ensure!(length >= 8, "truncated JPEG frame");
            return Ok(offset);
        }
        offset += length;
    }
    anyhow::bail!("JPEG frame header is missing")
}

fn prepare_resized_rgb(first: &RgbImage) -> Result<PreparedImage> {
    prepare_resized_rgb_pruned(first, None)
}

/// Maximum 90th-to-10th percentile luma spread allowed inside a blank `ScanSafe` patch.
const SCAN_SAFE_MAX_SPREAD: u8 = 16;
/// Maximum 2x2-smoothed local luma gradient allowed inside a blank `ScanSafe` patch.
const SCAN_SAFE_MAX_GRAD: u8 = 18;
/// Four times [`SCAN_SAFE_MAX_GRAD`] so 2x2 box sums avoid integer rounding loss.
const SCAN_SAFE_MAX_GRAD_X4: i32 = SCAN_SAFE_MAX_GRAD as i32 * 4;
/// Minimum median (50th-percentile) luma required by [`BlankPatchPrune::ScanSafe`].
/// Allows medium-gray forms and colored slide backgrounds while rejecting dark/inverted pages.
const SCAN_SAFE_MIN_MEDIAN_LUMA: u8 = 85;
/// Four times the maximum 2x2 opponent-chroma (`R - G`, `B - G`) box-sum step
/// allowed inside a blank [`BlankPatchPrune::ScanSafe`] patch.
const SCAN_SAFE_MAX_CHROMA_X4: i32 = 96;

/// Return `true` if any `dx=1, dy=1, dx=2, dy=2` difference in a 15x15 grid of 2x2 box sums exceeds `limit`.
#[inline]
fn has_box2_step(grid: &[[i32; PATCH_SIZE - 1]; PATCH_SIZE - 1], limit: i32) -> bool {
    for y in 0..(PATCH_SIZE - 1) {
        for x in 0..(PATCH_SIZE - 1) {
            let cur = grid[y][x];
            if x + 1 < PATCH_SIZE - 1 && (grid[y][x + 1] - cur).abs() > limit {
                return true;
            }
            if y + 1 < PATCH_SIZE - 1 && (grid[y + 1][x] - cur).abs() > limit {
                return true;
            }
            if x + 2 < PATCH_SIZE - 1 && (grid[y][x + 2] - cur).abs() > limit {
                return true;
            }
            if y + 2 < PATCH_SIZE - 1 && (grid[y + 2][x] - cur).abs() > limit {
                return true;
            }
        }
    }
    false
}

/// Classify a single 16x16 patch at grid `(px, py)` as ink (`true`) or blank
/// (`false`) for [`BlankPatchPrune::ScanSafe`] using a precomputed linear `luma_buf`
/// and a chroma guard over `raw`.
fn is_scan_safe_ink_patch(raw: &[u8], luma_buf: &[u8], width: usize, height: usize, px: usize, py: usize) -> bool {
    let mut clean = [[0u8; PATCH_SIZE]; PATCH_SIZE];
    let mut hist = [0u16; 256];
    let x_base = px * PATCH_SIZE;
    let y_base = py * PATCH_SIZE;

    for (y, row) in clean.iter_mut().enumerate() {
        let gy = y_base + y;
        let ny0 = gy.saturating_sub(1);
        let ny1 = (gy + 1).min(height - 1);
        let row_off = gy * width;
        for (x, slot) in row.iter_mut().enumerate() {
            let gx = x_base + x;
            let center = luma_buf[row_off + gx];
            let nx0 = gx.saturating_sub(1);
            let nx1 = (gx + 1).min(width - 1);

            let mut nbr_min = 255u8;
            let mut nbr_max = 0u8;
            let mut nbr_sum = 0u32;
            let mut nbr_count = 0u32;
            for ny in ny0..=ny1 {
                let n_row = &luma_buf[ny * width..];
                for (dx, &v) in n_row[nx0..=nx1].iter().enumerate() {
                    if nx0 + dx == gx && ny == gy {
                        continue;
                    }
                    nbr_min = nbr_min.min(v);
                    nbr_max = nbr_max.max(v);
                    nbr_sum += v as u32;
                    nbr_count += 1;
                }
            }
            let val = if nbr_count > 0 {
                let nbr_mean = ((nbr_sum + nbr_count / 2) / nbr_count) as u8;
                if nbr_max - nbr_min <= SCAN_SAFE_MAX_GRAD && center.abs_diff(nbr_mean) > SCAN_SAFE_MAX_GRAD {
                    nbr_mean
                } else {
                    center
                }
            } else {
                center
            };
            *slot = val;
            hist[val as usize] += 1;
        }
    }

    const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;
    const RANK_10: usize = PATCH_AREA * 10 / 100;
    const RANK_90: usize = PATCH_AREA * 90 / 100;
    let mut below = 0usize;
    let mut p10 = 0u8;
    let mut p90 = 255u8;
    let mut found_p10 = false;
    for (val, &count) in hist.iter().enumerate() {
        below += count as usize;
        if !found_p10 && below > RANK_10 {
            p10 = val as u8;
            found_p10 = true;
        }
        if below > RANK_90 {
            p90 = val as u8;
            break;
        }
    }
    if p90.saturating_sub(p10) > SCAN_SAFE_MAX_SPREAD {
        return true;
    }

    let mut sum2 = [[0i32; PATCH_SIZE - 1]; PATCH_SIZE - 1];
    for y in 0..(PATCH_SIZE - 1) {
        for x in 0..(PATCH_SIZE - 1) {
            sum2[y][x] =
                clean[y][x] as i32 + clean[y][x + 1] as i32 + clean[y + 1][x] as i32 + clean[y + 1][x + 1] as i32;
        }
    }
    if has_box2_step(&sum2, SCAN_SAFE_MAX_GRAD_X4) {
        return true;
    }

    // Chroma guard: protect isoluminant colored rules/text (e.g. red/blue lines on gray)
    // via 2x2 box-sum steps on opponent chroma channels (R - G, B - G).
    let mut rg = [[0i16; PATCH_SIZE]; PATCH_SIZE];
    let mut bg = [[0i16; PATCH_SIZE]; PATCH_SIZE];
    for y in 0..PATCH_SIZE {
        let row_off = ((y_base + y) * width + x_base) * 3;
        let row_rgb = &raw[row_off..row_off + PATCH_SIZE * 3];
        for (x, pixel) in row_rgb.chunks_exact(3).enumerate() {
            let g = pixel[1] as i16;
            rg[y][x] = pixel[0] as i16 - g;
            bg[y][x] = pixel[2] as i16 - g;
        }
    }
    let mut rg2 = [[0i32; PATCH_SIZE - 1]; PATCH_SIZE - 1];
    let mut bg2 = [[0i32; PATCH_SIZE - 1]; PATCH_SIZE - 1];
    for y in 0..(PATCH_SIZE - 1) {
        for x in 0..(PATCH_SIZE - 1) {
            rg2[y][x] = rg[y][x] as i32 + rg[y][x + 1] as i32 + rg[y + 1][x] as i32 + rg[y + 1][x + 1] as i32;
            bg2[y][x] = bg[y][x] as i32 + bg[y][x + 1] as i32 + bg[y + 1][x] as i32 + bg[y + 1][x + 1] as i32;
        }
    }
    has_box2_step(&rg2, SCAN_SAFE_MAX_CHROMA_X4) || has_box2_step(&bg2, SCAN_SAFE_MAX_CHROMA_X4)
}

/// Compute the noise-tolerant [`BlankPatchPrune::ScanSafe`] patch keep mask
/// for a pre-resized RGB buffer (`width * height * 3` bytes).
pub fn blank_patch_keep_mask_scan_safe(raw: &[u8], width: usize, height: usize) -> Option<Vec<bool>> {
    if raw.len() < width.checked_mul(height)?.checked_mul(3)? {
        return None;
    }
    blank_patch_keep_mask(raw, width, height, BlankPatchPrune::ScanSafe)
}

fn blank_patch_keep_mask(raw: &[u8], width: usize, height: usize, mode: BlankPatchPrune) -> Option<Vec<bool>> {
    let gw = width / PATCH_SIZE;
    let gh = height / PATCH_SIZE;
    let n_patches = gw * gh;
    if n_patches == 0 {
        return None;
    }
    let mut ink = vec![false; n_patches];
    if mode == BlankPatchPrune::ScanSafe {
        let pixel_count = width.checked_mul(height)?;
        let rgb = raw.get(..pixel_count.checked_mul(3)?)?;
        let mut histogram = [0u64; 256];
        let mut luma_buf = Vec::with_capacity(pixel_count);
        for pixel in rgb.chunks_exact(3) {
            let y = luma(pixel);
            histogram[y as usize] += 1;
            luma_buf.push(y);
        }
        let rank_50 = (pixel_count as u64) / 2;
        let mut below = 0u64;
        let p50 = histogram.iter().position(|&c| {
            below += c;
            below > rank_50
        })? as u8;
        if p50 < SCAN_SAFE_MIN_MEDIAN_LUMA {
            return None;
        }
        for py in 0..gh {
            for px in 0..gw {
                if is_scan_safe_ink_patch(rgb, &luma_buf, width, height, px, py) {
                    ink[py * gw + px] = true;
                }
            }
        }
    } else {
        let mut histogram = [0u64; 256];
        for pixel in raw.chunks_exact(3) {
            histogram[luma(pixel) as usize] += 1;
        }
        let rank = (width as u64 * height as u64) * 9 / 10;
        let mut below = 0u64;
        let bg = histogram.iter().position(|&c| {
            below += c;
            below > rank
        })? as u8;
        if bg < 160 {
            return None;
        }
        const DELTA: u8 = 24;
        let dark_thresh = bg.saturating_sub(DELTA);
        for py in 0..gh {
            for px in 0..gw {
                let mut min_v = 255u8;
                let mut max_v = 0u8;
                for y in 0..PATCH_SIZE {
                    let row_start = ((py * PATCH_SIZE + y) * width + px * PATCH_SIZE) * 3;
                    for pixel in raw[row_start..row_start + PATCH_SIZE * 3].chunks_exact(3) {
                        let v = luma(pixel);
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
                if min_v <= dark_thresh || max_v.saturating_sub(min_v) >= DELTA {
                    ink[py * gw + px] = true;
                }
            }
        }
    }
    let (halo, stride) = match mode {
        BlankPatchPrune::Safe | BlankPatchPrune::ScanSafe => (1usize, 4usize),
        BlankPatchPrune::Aggressive => (0usize, 3usize),
    };
    let mut keep = if halo == 0 {
        ink
    } else {
        let mut out = ink.clone();
        for py in 0..gh {
            for px in 0..gw {
                if !ink[py * gw + px] {
                    continue;
                }
                let y0 = py.saturating_sub(halo);
                let y1 = (py + halo + 1).min(gh);
                let x0 = px.saturating_sub(halo);
                let x1 = (px + halo + 1).min(gw);
                for ny in y0..y1 {
                    for nx in x0..x1 {
                        out[ny * gw + nx] = true;
                    }
                }
            }
        }
        out
    };
    if stride > 0 {
        for py in (0..gh).step_by(stride) {
            for px in (0..gw).step_by(stride) {
                keep[py * gw + px] = true;
            }
        }
    }
    let kept = keep.iter().filter(|&&k| k).count();
    if kept == 0 || kept == n_patches {
        return None;
    }
    Some(keep)
}

/// Align, resize, normalize, and optionally prune uniform blank-background
/// 16×16 patches from a pre-resized RGB image while keeping exact 2D spatial
/// coordinates.
pub(crate) fn prepare_resized_rgb_pruned(first: &RgbImage, prune: Option<BlankPatchPrune>) -> Result<PreparedImage> {
    let (first_width, first_height) = first.dimensions();
    let (final_width, final_height) = aligned_dimensions(first_width, first_height)?;
    let resized = resize_bicubic(first, final_width, final_height);
    let width = final_width as usize;
    let height = final_height as usize;
    let grid_width = width / PATCH_SIZE;
    let grid_height = height / PATCH_SIZE;
    let total_patches = grid_width * grid_height;

    // Transformers rescales in FP64, casts to FP32, then normalizes in FP32.
    // A lookup preserves those rounding boundaries without per-pixel divisions.
    let normalized = std::array::from_fn::<_, 256, _>(|v| {
        let scaled = (v as f64 * (1.0 / 255.0)) as f32;
        (scaled - 0.5_f32) / 0.5_f32
    });
    let raw = resized.as_raw();
    let keep = prune.and_then(|mode| blank_patch_keep_mask(raw, width, height, mode));
    let kept_count = keep
        .as_ref()
        .map_or(total_patches, |m| m.iter().filter(|&&k| k).count());
    let pruned_patches = prune.map(|_| total_patches - kept_count);

    let xlim = (grid_width as f32 / grid_height as f32).sqrt();
    let ylim = (grid_height as f32 / grid_width as f32).sqrt();
    let xpos = torch_linspace(-xlim, xlim, grid_width);
    let ypos = torch_linspace(-ylim, ylim, grid_height);

    let mut patches = Vec::with_capacity(kept_count * PATCH_VALUES);
    let mut positions_hw = Vec::with_capacity(kept_count);
    for (patch_y, &h) in ypos.iter().enumerate() {
        for (patch_x, &w) in xpos.iter().enumerate() {
            if let Some(mask) = &keep
                && !mask[patch_y * grid_width + patch_x]
            {
                continue;
            }
            for y in 0..PATCH_SIZE {
                let start = ((patch_y * PATCH_SIZE + y) * width + patch_x * PATCH_SIZE) * 3;
                patches.extend(
                    raw[start..start + PATCH_SIZE * 3]
                        .iter()
                        .map(|&v| normalized[v as usize]),
                );
            }
            positions_hw.push([h, w]);
        }
    }
    Ok(PreparedImage {
        width,
        height,
        patches,
        positions_hw,
        crop: None,
        pruned_patches,
    })
}

// Deliberately retain Python's operation order and truncation. Merely scaling
// by min(max/min_extent, ...) is not equivalent on all integer boundaries.
fn bounded_dimensions(width: u32, height: u32, minimum: u32, maximum: u32) -> (u32, u32) {
    if (minimum..=maximum).contains(&width) && (minimum..=maximum).contains(&height) {
        return (width, height);
    }
    let aspect = width as f64 / height as f64;
    let bound = if width < minimum || height < minimum {
        minimum
    } else {
        maximum
    };
    let (mut w, mut h) = if width < height {
        (bound, (bound as f64 / aspect) as u32)
    } else {
        ((bound as f64 * aspect) as u32, bound)
    };
    if w > maximum {
        w = maximum;
        h = (w as f64 / aspect) as u32;
    }
    if h > maximum {
        h = maximum;
        w = (h as f64 * aspect) as u32;
    }
    (w, h)
}

fn round_to_patch(value: u32) -> u32 {
    // round(value / 16) is ties-to-even in Python, not ties-away-from-zero.
    let quotient = value / PATCH_SIZE as u32;
    let remainder = value % PATCH_SIZE as u32;
    (quotient + u32::from(remainder > 8 || (remainder == 8 && quotient % 2 == 1))) * 16
}

fn aligned_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
    ensure!(
        width >= 16 && height >= 16,
        "image width and height must be at least one 16-pixel patch after resizing"
    );
    ensure!(
        width.max(height) as f64 / width.min(height) as f64 <= 200.0,
        "image absolute aspect ratio must be at most 200"
    );
    let (mut w, mut h) = (round_to_patch(width), round_to_patch(height));
    let pixels = w as u64 * h as u64;
    if pixels > MAX_PIXELS {
        let beta = ((height as f64 * width as f64) / MAX_PIXELS as f64).sqrt();
        h = ((height as f64 / beta / 16.0).floor() * 16.0) as u32;
        w = ((width as f64 / beta / 16.0).floor() * 16.0) as u32;
    } else if pixels < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / (height as f64 * width as f64)).sqrt();
        h = ((height as f64 * beta / 16.0).ceil() * 16.0) as u32;
        w = ((width as f64 * beta / 16.0).ceil() * 16.0) as u32;
    }
    ensure!(w > 0 && h > 0, "smart resize produced an empty image");
    Ok((w, h))
}

fn torch_linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    // Explicit FMA matches the endpoint-anchored CPU reference while preserving
    // the same rounding in scalar/AVX builds and across Windows and Linux.
    (0..steps)
        .map(|i| {
            if i < steps / 2 {
                step.mul_add(i as f32, start)
            } else {
                (-step).mul_add((steps - i - 1) as f32, end)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::resample::{nearest_positions, tall_first};
    use super::*;
    use sha2::{Digest, Sha256};

    fn pattern(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            image::Rgb(std::array::from_fn(|c| {
                ((x * 73 + y * 151 + c as u32 * 97 + x * y * 11) % 256) as u8
            }))
        })
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn png_source_modes_match_pillow() {
        let data: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/decode.json")).unwrap();
        let mut failures = Vec::new();
        for case in data["cases"].as_array().unwrap() {
            let filename = case["file"].as_str().unwrap();
            if !filename.ends_with(".png") {
                continue;
            }
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/images")
                .join(filename);
            let minimum = case["minimum"].as_u64().unwrap() as u32;
            let maximum = case["maximum"].as_u64().unwrap() as u32;
            let result = prepare_file(&path, minimum, maximum);
            let result = result.unwrap();
            let bytes: Vec<_> = result.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
            if sha256(&bytes) != case["patches_sha256"].as_str().unwrap() {
                failures.push(format!("{filename} min={minimum} max={maximum}"));
            }
        }
        assert!(failures.is_empty(), "PNG parity failures: {failures:?}");
    }

    #[test]
    fn nearest_positions_match_pillow() {
        // Pillow 12.3.0 (the pinned processor's) resizing a one-row mode I image
        // that holds its own column indices, `Image.fromarray(np.arange(n,
        // dtype=np.int32)[None], "I").resize((m, 1), Image.Resampling.NEAREST)`,
        // the `ImagingScaleAffine` call that modes P and 1 get: n, m, the number
        // of positions where the direct product `(k + 0.5) * n / m` (this runner
        // before 2026-09-30) differs, and the SHA-256 of the positions as
        // little-endian u32.
        let cases = "
            16 12 1 382dc8a9be37675bf3f538be84c3ca7068e57750b44fe9d7bb5f314d114308e4
            44 33 5 07d5fd49027f17c5bee31f81a3b8878c9f3a72582825ac714c5242a7a7d73b5a
            5 13 0 ed365afe9d5c66e1174dd65cbadea1340e7fa59bb466be1f506db5273b0ce7d9
            2048 1536 303 a67bd0ea1108d155e2667355332893e2c1f87182b416e66df149fd687dcdb4cd
            2480 1085 97 8d62d0033758fddec05c4cf7bce4cd33ea38da5ca34eda113ab8889dd0f35d91
            4096 3072 405 c1e3342a0447005f975bb6912894b5838d3587c7d24995022c2dd7b293e01a4c
            3508 1536 0 8c800de18e29891c3b7bd92cc392b09be06c2f0f18e7b377db2b648242acc166
            1536 1536 0 57c372795f4a7d1f49185aa616ab07e32b7c75f35222d5a0996b9cbcd3f92ff4
            1085 2480 0 040dad2ae6274dad54a20a6b77bba75d348c054c78da0e848d05d16f2320725d
            7 1 0 9d9f290527a6be626a8f5985b26e19b237b44872b03631811df4416fc1713178
            1 7 0 3addfb141cd7c9c4c6543a82191a3707ac29c7a041217782e61d4d91c691aee8";
        for case in cases.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let fields: Vec<_> = case.split_whitespace().collect();
            let [input, output, differs] = [0, 1, 2].map(|i| fields[i].parse::<u32>().unwrap());
            let positions = nearest_positions(input, output).unwrap();
            let bytes: Vec<_> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
            assert_eq!(sha256(&bytes), fields[3], "{case}");
            let scale = input as f64 / output as f64;
            let direct = (0..output).map(|k| (((k as f64 + 0.5) * scale) as u32).min(input - 1));
            let changed = positions.iter().zip(direct).filter(|&(&p, d)| p != d).count();
            assert_eq!(changed, differs as usize, "{case}");
        }
        assert_eq!(
            nearest_positions(16, 12).unwrap(),
            [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 14, 15]
        );
        assert_eq!(
            nearest_positions(5, 13).unwrap(),
            [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4]
        );
        // Above 2^24 the f32 box rounds sizes: 2,147,483,777 becomes 2,147,483,904,
        // and 9,000,000 outputs would read 7 pixels past the source. An error, not a clamp.
        assert!(nearest_positions(2_147_483_777, 9_000_000).is_err());
    }

    #[test]
    fn tall_pages_resize_vertically_first_like_pillow() {
        // Pillow 12.3.0 on this pattern as a uint16 array (mode I;16):
        // `Image.fromarray(values).resize((16, 1700), Image.Resampling.BICUBIC)`,
        // hashed as little-endian u16. The one-call core resize (horizontal first,
        // the order this runner used before 2026-09-30) differs in 9,234 of the
        // 27,200 values. The pattern spans the full 16-bit range, so overshoots
        // also check the clip to 65535. The RGB path is covered by
        // `tall-17x1800.png` in the decode fixtures.
        let pattern = |width: u64, height: u64| -> Vec<u16> {
            (0..height)
                .flat_map(|y| (0..width).map(move |x| ((x * 40503 + y * 9973 + x * y * 17) % 65536) as u16))
                .collect()
        };
        let hash = |values: Vec<u16>| sha256(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(
            hash(resize_gray16(&pattern(17, 1800), 17, 1800, 16, 1700)),
            "bc1a4abf9ea909e60792f27ae40c7d41a08fe17c790f3bb6b597f3ce7f40f681"
        );
        // At most 100 times taller than wide: horizontal first, as before.
        assert_eq!(
            hash(resize_gray16(&pattern(17, 40), 17, 40, 16, 30)),
            "abe47940ea5d785cc9ed6741b3f8d80cd4a8a85cb1250ec27e9dd55d760c04fc"
        );
        assert!(tall_first(17, 1701, 1700) && !tall_first(17, 1700, 1600) && !tall_first(17, 1800, 1800));
    }

    #[cfg(feature = "turbojpeg")]
    #[test]
    fn jpeg_decoder_matches_pillow() {
        let data: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/decode.json")).unwrap();
        let mut failures = Vec::new();
        for case in data["cases"].as_array().unwrap() {
            let filename = case["file"].as_str().unwrap();
            if !filename.ends_with(".jpg") || case["minimum"] != 16 || case["maximum"] != 128 {
                continue;
            }
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/images")
                .join(filename);
            let rgb = decode_jpeg_rgb(&std::fs::read(&path).unwrap()).unwrap();
            let expected = std::fs::read(path.with_extension("jpg.rgb")).unwrap();
            let changed = rgb.as_raw().iter().zip(&expected).filter(|(a, b)| a != b).count();
            let max_abs = rgb
                .as_raw()
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap();
            if changed > 0 {
                failures.push(format!("{filename}: {changed} changed bytes, max={max_abs}"));
            }
        }
        assert!(failures.is_empty(), "JPEG parity failures: {failures:?}");
    }

    #[cfg(feature = "turbojpeg")]
    #[test]
    fn a_jpeg_too_large_to_decode_fails_instead_of_aborting() {
        let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
        for name in ["gray.jpg", "cmyk.jpg"] {
            let mut bytes = std::fs::read(images.join(name)).unwrap();
            let frame = jpeg_frame(&bytes).unwrap();
            // 40000 x 40000: 4.8 GB of RGB, 6.4 GB of CMYK.
            bytes[frame + 3..frame + 7].copy_from_slice(&[0x9c, 0x40, 0x9c, 0x40]);
            let error = decode_jpeg_rgb(&bytes).unwrap_err().to_string();
            assert!(error.contains("40000 x 40000 pixels"), "{name}: {error}");
            // Pillow's limit is in pixels, whatever the components: it
            // opens 13376 x 13376 and refuses 13380 x 13380.
            for (side, opens) in [(13376_u16, true), (13380, false)] {
                let side = side.to_be_bytes();
                bytes[frame + 3..frame + 7].copy_from_slice(&[side[0], side[1], side[0], side[1]]);
                assert_eq!(check_jpeg_size(&bytes).is_ok(), opens, "{name}");
            }
        }
    }

    #[test]
    fn jpeg_source_modes_match_pillow() {
        let data: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/decode.json")).unwrap();
        for case in data["cases"].as_array().unwrap() {
            let filename = case["file"].as_str().unwrap();
            if !filename.ends_with(".jpg") {
                continue;
            }
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/images")
                .join(filename);
            let result = prepare_file(
                &path,
                case["minimum"].as_u64().unwrap() as u32,
                case["maximum"].as_u64().unwrap() as u32,
            )
            .unwrap();
            let bytes: Vec<_> = result.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(sha256(&bytes), case["patches_sha256"].as_str().unwrap(), "{case}");
        }
    }

    #[test]
    fn pixel_exact_pillow_resize_fixtures() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/preprocess.json")).unwrap();
        for case in fixtures["resizes"].as_array().unwrap() {
            let number = |key: &str| case[key].as_u64().unwrap() as u32;
            let image = pattern(number("width"), number("height"));
            let result = resize_bicubic(&image, number("target_width"), number("target_height"));
            assert_eq!(sha256(result.as_raw()), case["sha256"].as_str().unwrap(), "{case}");
        }
    }

    #[test]
    fn upstream_two_stage_patches_and_torch_positions() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/preprocess.json")).unwrap();
        for case in fixtures["prepared"].as_array().unwrap() {
            let number = |key: &str| case[key].as_u64().unwrap() as u32;
            let image = pattern(number("width"), number("height"));
            let result = prepare_rgb(&image, number("minimum"), number("maximum")).unwrap();
            assert_eq!(
                (result.width, result.height),
                (number("output_width") as usize, number("output_height") as usize),
                "{case}"
            );
            let patch_bytes: Vec<_> = result.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
            let position_bytes: Vec<_> = result
                .positions_hw
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                sha256(&patch_bytes),
                case["patches_sha256"].as_str().unwrap(),
                "patches {case}"
            );
            assert_eq!(
                sha256(&position_bytes),
                case["independent_positions_sha256"].as_str().unwrap(),
                "independent positions {case}"
            );
            let x = case["positions_x_bits"].as_array().unwrap();
            let y = case["positions_y_bits"].as_array().unwrap();
            let bound = case["reference_spatial_max_absolute_error"].as_f64().unwrap();
            for (index, position) in result.positions_hw.iter().enumerate() {
                let reference = [
                    f32::from_bits(y[index / x.len()].as_u64().unwrap() as u32),
                    f32::from_bits(x[index % x.len()].as_u64().unwrap() as u32),
                ];
                for axis in 0..2 {
                    let error = (position[axis] as f64 - reference[axis] as f64).abs();
                    assert!(
                        error <= bound,
                        "position {index}, axis {axis}: {error} > independent reference bound {bound}"
                    );
                }
            }
        }
    }

    #[test]
    fn python_half_even_alignment() {
        assert_eq!(round_to_patch(24), 32);
        assert_eq!(round_to_patch(40), 32);
        assert_eq!(round_to_patch(56), 64);
        assert_eq!(round_to_patch(72), 64);
        assert_eq!(round_to_patch(73), 80);
    }

    #[test]
    fn bounds_preserve_upstream_operation_order() {
        assert_eq!(bounded_dimensions(1600, 1000, 64, 1536), (1536, 960));
        assert_eq!(bounded_dimensions(1000, 1600, 64, 1536), (960, 1536));
        assert_eq!(bounded_dimensions(32, 2000, 64, 1536), (24, 1536));
        assert_eq!(bounded_dimensions(65, 73, 64, 1536), (65, 73));
        assert_eq!(aligned_dimensions(65, 73).unwrap(), (64, 80));
        assert_eq!(aligned_dimensions(16, 16).unwrap(), (64, 64));
    }

    #[test]
    fn rejects_degenerate_shapes_and_configuration() {
        assert!(prepare_rgb(&RgbImage::new(0, 0), 64, 1536).is_err());
        assert!(prepare_rgb(&RgbImage::new(64, 64), 1536, 64).is_err());
        assert!(prepare_rgb(&RgbImage::new(1, 10000), 64, 1536).is_err());
        assert!(aligned_dimensions(16, 3216).is_err());
    }

    #[test]
    fn patches_are_grid_then_pixel_row_major_rgb() {
        let image = RgbImage::from_fn(64, 64, |x, y| image::Rgb([x as u8, y as u8, (x ^ y) as u8]));
        let prepared = prepare_rgb(&image, 64, 1536).unwrap();
        assert_eq!(prepared.patches.len(), 64 * 64 * 3);
        let normalize = |v: u8| ((v as f64 / 255.0) as f32 - 0.5) / 0.5;
        for patch in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let pixel = image.get_pixel((patch % 4 * 16 + x) as u32, (patch / 4 * 16 + y) as u32);
                    let index = patch * PATCH_VALUES + (y * 16 + x) * 3;
                    for c in 0..3 {
                        assert_eq!(prepared.patches[index + c], normalize(pixel[c]));
                    }
                }
            }
        }
        assert_eq!(prepared.positions_hw[0], [-1.0, -1.0]);
        assert_eq!(prepared.positions_hw[15], [1.0, 1.0]);
    }

    #[test]
    fn blank_patch_pruning_drops_white_patches_and_keeps_exact_coordinates() {
        // 256x256 white page (16x16 patches) with a 2-line ink band in the upper half
        let mut img = RgbImage::from_pixel(256, 256, image::Rgb([255, 255, 255]));
        for y in 36..52 {
            for x in 16..240 {
                img.put_pixel(x, y, image::Rgb([10, 10, 10]));
            }
        }
        for y in 100..116 {
            for x in 16..240 {
                img.put_pixel(x, y, image::Rgb([10, 10, 10]));
            }
        }
        let full = prepare_resized_rgb_pruned(&img, None).unwrap();
        let safe = prepare_resized_rgb_pruned(&img, Some(BlankPatchPrune::Safe)).unwrap();
        let aggr = prepare_resized_rgb_pruned(&img, Some(BlankPatchPrune::Aggressive)).unwrap();
        assert_eq!(full.positions_hw.len(), 256);
        assert_eq!(full.pruned_patches, None);
        assert!(safe.positions_hw.len() < full.positions_hw.len());
        assert!(aggr.positions_hw.len() < safe.positions_hw.len());
        assert_eq!(safe.pruned_patches, Some(256 - safe.positions_hw.len()));
        assert_eq!(aggr.pruned_patches, Some(256 - aggr.positions_hw.len()));
        assert_eq!(safe.patches.len(), safe.positions_hw.len() * PATCH_VALUES);
        assert_eq!(aggr.patches.len(), aggr.positions_hw.len() * PATCH_VALUES);
        // Every kept coordinate AND its 768 normalized pixel values must match
        // the exact grid cell in `full` (not merely `contains`).
        for pruned in [&safe, &aggr] {
            let mut cursor = 0usize;
            for (k, &pos) in pruned.positions_hw.iter().enumerate() {
                let idx = full.positions_hw[cursor..]
                    .iter()
                    .position(|&p| p == pos)
                    .expect("kept coordinate must appear in ascending scan order")
                    + cursor;
                cursor = idx + 1;
                let got_patch = &pruned.patches[k * PATCH_VALUES..(k + 1) * PATCH_VALUES];
                let ref_patch = &full.patches[idx * PATCH_VALUES..(idx + 1) * PATCH_VALUES];
                assert_eq!(
                    got_patch.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    ref_patch.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "patch {k} pixels did not match full patch {idx} at {pos:?}"
                );
            }
        }
        // Very sparse white page (< 15% kept) still prunes down to its anchor + ink + halo mask.
        let sparse = RgbImage::from_pixel(256, 256, image::Rgb([255, 255, 255]));
        let sparse_safe = prepare_resized_rgb_pruned(&sparse, Some(BlankPatchPrune::Safe)).unwrap();
        assert_eq!(
            sparse_safe.positions_hw.len(),
            16,
            "4x4 stride-4 anchor grid on 16x16 patches"
        );
        assert_eq!(sparse_safe.pruned_patches, Some(240));
        // Dark background page must remain untouched and report Some(0) pruned patches.
        let dark = RgbImage::from_pixel(256, 256, image::Rgb([40, 40, 40]));
        let dark_pruned = prepare_resized_rgb_pruned(&dark, Some(BlankPatchPrune::Safe)).unwrap();
        assert_eq!(dark_pruned.positions_hw.len(), 256);
        assert_eq!(dark_pruned.pruned_patches, Some(0));

        // Exact 4x4 grid fixture cross-checked bit-for-bit in `research/qat/test_qat_regressions.py`:
        // 64x64 background (245, 245, 245) with one ink pixel (20, 20, 20) at (x=36, y=20) -> patch (1, 2).
        let mut grid64 = RgbImage::from_pixel(64, 64, image::Rgb([245, 245, 245]));
        grid64.put_pixel(36, 20, image::Rgb([20, 20, 20]));
        assert_eq!(
            blank_patch_keep_mask(grid64.as_raw(), 64, 64, BlankPatchPrune::Safe).unwrap(),
            vec![
                true, true, true, true, false, true, true, true, false, true, true, true, false, false, false, false,
            ]
        );
        assert_eq!(
            blank_patch_keep_mask(grid64.as_raw(), 64, 64, BlankPatchPrune::Aggressive).unwrap(),
            vec![
                true, false, false, true, false, false, true, false, false, false, false, false, true, false, false,
                true,
            ]
        );
    }

    /// Build a 256x256 gray-shaded scan (`luma ~ 195..208` in interior, smoothly
    /// vignetted toward corners) with isolated 1-pixel salt-and-pepper dust specks.
    fn noisy_gray_scan_256() -> RgbImage {
        let mut img = RgbImage::from_fn(256, 256, |x, y| {
            let dx = x.abs_diff(128);
            let dy = y.abs_diff(128);
            let vignette = (dx + dy) / 8;
            let grain = (x * 17 + y * 31) % 5;
            let v = (208u32.saturating_sub(vignette + grain)).clamp(172, 208) as u8;
            image::Rgb([v, v, v])
        });
        // Scatter isolated 1-pixel salt-and-pepper scanner dust across every patch so
        // `BlankPatchPrune::Safe` (`max_v - min_v >= 24`) cannot prune any patch.
        for py in 0..16u32 {
            for px in 0..16u32 {
                let x = px * 16 + 7 + (py % 3);
                let y = py * 16 + 7 + (px % 3);
                let speck = if (px + py) % 2 == 0 { 12 } else { 250 };
                img.put_pixel(x, y, image::Rgb([speck, speck, speck]));
            }
        }
        img
    }

    #[test]
    fn scan_safe_prunes_noisy_vignetted_gray_scan_where_safe_drops_nothing() {
        assert_eq!(BlankPatchPrune::ScanSafe.as_str(), "scan-safe");
        assert_eq!(
            "scan-safe".parse::<BlankPatchPrune>().unwrap(),
            BlankPatchPrune::ScanSafe
        );
        assert_eq!("safe".parse::<BlankPatchPrune>().unwrap(), BlankPatchPrune::Safe);
        assert_eq!(
            "aggressive".parse::<BlankPatchPrune>().unwrap(),
            BlankPatchPrune::Aggressive
        );
        assert!("unknown".parse::<BlankPatchPrune>().is_err());

        let mut img = noisy_gray_scan_256();
        // Small text-like ink block in the center [100..156) x [104..136).
        for y in 104..136u32 {
            if y % 6 < 3 {
                for x in 100..156u32 {
                    if x % 4 != 0 {
                        img.put_pixel(x, y, image::Rgb([35, 35, 35]));
                    }
                }
            }
        }

        let full = prepare_resized_rgb_pruned(&img, None).unwrap();
        let safe = prepare_resized_rgb_pruned(&img, Some(BlankPatchPrune::Safe)).unwrap();
        let scan_safe = prepare_resized_rgb_pruned(&img, Some(BlankPatchPrune::ScanSafe)).unwrap();

        assert_eq!(full.positions_hw.len(), 256);
        assert_eq!(
            safe.pruned_patches,
            Some(0),
            "Safe must drop 0 patches on vignetted speckled scan"
        );
        assert_eq!(safe.positions_hw.len(), 256);

        let pruned_count = scan_safe.pruned_patches.expect("ScanSafe must report pruned count");
        assert!(
            pruned_count * 100 > 256 * 40,
            "ScanSafe should prune > 40% of blank noisy patches, pruned {pruned_count}/256"
        );
        assert_eq!(scan_safe.positions_hw.len(), 256 - pruned_count);
        assert_eq!(
            blank_patch_keep_mask(img.as_raw(), 256, 256, BlankPatchPrune::ScanSafe),
            blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256)
        );

        // Kept coordinates and pixel payloads must match `full` bit-for-bit.
        let mut cursor = 0usize;
        for (k, &pos) in scan_safe.positions_hw.iter().enumerate() {
            let idx = full.positions_hw[cursor..]
                .iter()
                .position(|&p| p == pos)
                .expect("kept coordinate must appear in ascending scan order")
                + cursor;
            cursor = idx + 1;
            let got = &scan_safe.patches[k * PATCH_VALUES..(k + 1) * PATCH_VALUES];
            let expected = &full.patches[idx * PATCH_VALUES..(idx + 1) * PATCH_VALUES];
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn scan_safe_preserves_faint_pencil_periods_minus_and_thin_rules() {
        let mut img = noisy_gray_scan_256();

        // 1) Faint pencil stroke inside patch (px=2, py=2) -> [32..48) x [32..48).
        for step in 2..14u32 {
            img.put_pixel(32 + step, 32 + step / 2 + 4, image::Rgb([148, 148, 148]));
            img.put_pixel(32 + step, 32 + step / 2 + 5, image::Rgb([148, 148, 148]));
        }
        // 2) Single period '.' (2x2) inside patch (px=6, py=2) -> [96..112) x [32..48).
        for dy in 0..2u32 {
            for dx in 0..2u32 {
                img.put_pixel(102 + dx, 40 + dy, image::Rgb([125, 125, 125]));
            }
        }
        // 3) Minus sign '-' (1x6) inside patch (px=10, py=2) -> [160..176) x [32..48).
        for dx in 5..11u32 {
            img.put_pixel(160 + dx, 40, image::Rgb([135, 135, 135]));
        }
        // 4) Thin 1-px table rule across patch (px=14, py=6) -> [224..240) x [96..112).
        for dx in 0..16u32 {
            img.put_pixel(224 + dx, 104, image::Rgb([138, 138, 138]));
        }

        let mask = blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256)
            .expect("ScanSafe should prune blank margin patches while keeping subtle ink");
        let pruned = mask.iter().filter(|&&k| !k).count();
        assert!(
            pruned * 100 > 256 * 40,
            "expected > 40% blank noisy patches pruned, got {pruned}/256"
        );

        let feature_patches = [(2usize, 2usize), (6, 2), (10, 2), (14, 6)];
        for (fpx, fpy) in feature_patches {
            for ny in fpy.saturating_sub(1)..=(fpy + 1).min(15) {
                for nx in fpx.saturating_sub(1)..=(fpx + 1).min(15) {
                    assert!(
                        mask[ny * 16 + nx],
                        "feature patch ({fpx}, {fpy}) and its 1-patch halo ({nx}, {ny}) must be preserved"
                    );
                }
            }
        }
    }

    #[test]
    fn scan_safe_prunes_medium_gray_shaded_scan_with_dust_and_keeps_text_halo() {
        // Medium-gray shaded scan (luma ~ 135 < 160) with 1-px salt-and-pepper dust
        // specks and a small dark text block at patches (6..10, 6..8).
        let mut img = RgbImage::from_fn(256, 256, |x, y| {
            let shade = ((x.abs_diff(128) + y.abs_diff(128)) / 16) as u8;
            let v = 140u8.saturating_sub(shade);
            image::Rgb([v, v, v])
        });
        for py in 0..16u32 {
            for px in 0..16u32 {
                let speck = if (px + py) % 2 == 0 { 15 } else { 245 };
                img.put_pixel(px * 16 + 7, py * 16 + 7, image::Rgb([speck, speck, speck]));
            }
        }
        for y in 98..126u32 {
            if y % 5 < 3 {
                for x in 100..156u32 {
                    if x % 4 != 0 {
                        img.put_pixel(x, y, image::Rgb([20, 20, 20]));
                    }
                }
            }
        }
        // Legacy Safe must leave bg < 160 untouched.
        assert!(blank_patch_keep_mask(img.as_raw(), 256, 256, BlankPatchPrune::Safe).is_none());

        let mask = blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256)
            .expect("ScanSafe should prune medium-gray shaded scan with p50 >= 85");
        let pruned = mask.iter().filter(|&&k| !k).count();
        assert!(
            pruned * 100 > 256 * 50,
            "ScanSafe should prune >50% of blank medium-gray patches, pruned {pruned}/256"
        );
        // Every text patch (px=6..=9, py=6..=7) plus 1-patch halo must be kept.
        for py in 5..=8usize {
            for px in 5..=10usize {
                assert!(mask[py * 16 + px], "text/halo patch ({px}, {py}) must be kept");
            }
        }
    }

    #[test]
    fn scan_safe_prunes_solid_colored_slide_and_keeps_text_patches() {
        // Solid blue slide background RGB(45, 95, 165) -> luma ~ 88 >= 85.
        let mut img = RgbImage::from_pixel(256, 256, image::Rgb([45, 95, 165]));
        // White text block inside patches (5..10, 6..8).
        for y in 100..124u32 {
            if y % 6 < 3 {
                for x in 84..156u32 {
                    if x % 4 != 0 {
                        img.put_pixel(x, y, image::Rgb([245, 245, 245]));
                    }
                }
            }
        }
        let mask = blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256)
            .expect("ScanSafe should prune solid colored slide background with luma >= 85");
        let pruned = mask.iter().filter(|&&k| !k).count();
        assert!(
            pruned * 100 > 256 * 50,
            "expected >50% blank slide patches pruned, pruned {pruned}/256"
        );
        for py in 5..=8usize {
            for px in 4..=10usize {
                assert!(mask[py * 16 + px], "slide text/halo patch ({px}, {py}) must be kept");
            }
        }
    }

    #[test]
    fn scan_safe_chroma_guard_keeps_isoluminant_colored_rules() {
        // Neutral gray background RGB(140, 140, 140) with an isoluminant red horizontal
        // rule RGB(185, 110, 110) (luma ~ 132 vs 140) across patch row py=7.
        let mut img = RgbImage::from_pixel(256, 256, image::Rgb([140, 140, 140]));
        for x in 64..192u32 {
            img.put_pixel(x, 118, image::Rgb([185, 110, 110]));
        }
        let mask = blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256)
            .expect("ScanSafe should prune blank background while keeping isoluminant colored line");
        for px in 4..12usize {
            assert!(
                mask[7 * 16 + px],
                "isoluminant red rule patch ({px}, 7) must be kept by chroma guard"
            );
        }
        let pruned = mask.iter().filter(|&&k| !k).count();
        assert!(pruned > 100, "blank gray patches outside rule halo must be pruned");
    }

    #[test]
    fn scan_safe_rejects_inverted_dark_terminal_page() {
        // Dark terminal RGB(25, 25, 25) with sparse white text -> median luma p50 < 85 -> None.
        let mut img = RgbImage::from_pixel(256, 256, image::Rgb([25, 25, 25]));
        for y in 40..80u32 {
            if y % 6 < 3 {
                for x in 32..160u32 {
                    if x % 4 != 0 {
                        img.put_pixel(x, y, image::Rgb([235, 235, 235]));
                    }
                }
            }
        }
        assert!(blank_patch_keep_mask_scan_safe(img.as_raw(), 256, 256).is_none());
    }
}
