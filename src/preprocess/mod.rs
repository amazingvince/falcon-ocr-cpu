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

pub use crop::{Crop, margin_crop, margin_crop_adaptive, prepare_first_cropped};
pub use gutter::{
    GutterSplitConfig, PlannedTile, ZoneKind, crop_tiles, expected_min_non_ws_chars, plan_gutter_tiles,
    plan_gutter_zones, should_tile_multicol_page,
};
pub(crate) use resample::{Filter, resize_gray};
use resample::{resize_bicubic, resize_gray16, resize_nearest, resize_premultiplied};

/// Opt-in pruning of uniform blank-background 16x16 patches while preserving
/// every kept patch's exact original 2D spatial RoPE coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, clap::ValueEnum)]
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
    /// Final patch-aligned image width in pixels.
    pub width: usize,
    /// Final patch-aligned image height in pixels.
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

/// Decode a page and preserve the processor's source-mode first resize.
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

/// A decoded image in the form the processor's first resize starts
/// from (its source mode), so one decode can serve several resizes.
pub struct SourceImage {
    /// Decoded source pixels in their pre-resize color mode.
    pixels: SourcePixels,
    /// PNG bit depth and colour type from IHDR.
    png: Option<(u8, u8)>,
}

/// Source pixel buffer preserved prior to Pillow-compatible first resize.
enum SourcePixels {
    /// Standard `image`-crate decoded image.
    Dynamic(DynamicImage),
    /// The inverted CMYK samples of a four-component JPEG.
    Cmyk(RgbaImage),
}

/// Read and decode one image as [`decode_bytes`] does and return the milliseconds spent.
pub fn decode_file(path: &Path) -> Result<(SourceImage, f64)> {
    let decode_started = std::time::Instant::now();
    let bytes = std::fs::read(path).with_context(|| format!("reading image {}", path.display()))?;
    let source = decode(&bytes)?;
    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    Ok((source, decode_ms))
}

/// Decode PNG, JPEG, WebP, TIFF, BMP, GIF, ICO or PNM bytes in memory.
/// A TIFF supplies its first page and an animation its first frame.
/// Also returns the time spent decoding in milliseconds.
pub fn decode_bytes(bytes: &[u8]) -> Result<(SourceImage, f64)> {
    let decode_started = std::time::Instant::now();
    let source = decode(bytes)?;
    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    Ok((source, decode_ms))
}

/// The formats listed in help and in an unsupported input's diagnostic.
pub(crate) const IMAGE_FORMATS: &str = "PNG, JPEG, WebP, TIFF, BMP, GIF, ICO or PNM";

/// Identify a supported image by its signature for both input checks and decoding.
pub(crate) fn image_format(bytes: &[u8]) -> Result<ImageFormat> {
    use ImageFormat::{Bmp, Gif, Ico, Jpeg, Png, Pnm, Tiff, WebP};
    match image::guess_format(bytes) {
        Ok(format @ (Png | Jpeg | WebP | Tiff | Bmp | Gif | Ico | Pnm)) => Ok(format),
        _ => anyhow::bail!("unsupported image format: expected {IMAGE_FORMATS}"),
    }
}

/// Keep PNG's source mode for the first resize. Other formats with alpha
/// follow the same premultiplied resize path as clipboard images.
fn decode(bytes: &[u8]) -> Result<SourceImage> {
    let format = image_format(bytes)?;
    let pixels = if format == ImageFormat::Jpeg {
        decode_jpeg(bytes)?
    } else {
        let decoded = image::load_from_memory_with_format(bytes, format)?;
        if format != ImageFormat::Png && decoded.color().has_alpha() {
            return Ok(SourceImage::from_rgba8(decoded.into_rgba8()));
        }
        SourcePixels::Dynamic(decoded)
    };
    let png = if format == ImageFormat::Png {
        ensure!(bytes.len() >= 29 && &bytes[12..16] == b"IHDR", "missing PNG IHDR");
        Some((bytes[24], bytes[25]))
    } else {
        None
    };
    Ok(SourceImage { pixels, png })
}

impl SourceImage {
    /// 8-bit RGBA pixels (from a clipboard, say) as a source image: exactly
    /// what [`decode_bytes`] returns for the same pixels saved as an 8-bit
    /// RGBA PNG (IHDR colour type 6). The first resize therefore treats the
    /// alpha as Pillow does for such a PNG: premultiplied when resizing,
    /// dropped (not composited) by the RGB conversion.
    pub fn from_rgba8(image: RgbaImage) -> Self {
        Self {
            pixels: SourcePixels::Dynamic(DynamicImage::ImageRgba8(image)),
            png: Some((8, 6)),
        }
    }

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

/// What decodes JPEG in this build, as the plan reports it: libjpeg-turbo.
#[cfg(feature = "turbojpeg")]
pub const JPEG_DECODER: &str = "libjpeg-turbo (Pillow-exact)";

/// What decodes JPEG in this build, as the plan reports it: `zune-jpeg`.
#[cfg(not(feature = "turbojpeg"))]
pub const JPEG_DECODER: &str = "zune-jpeg (matches libjpeg-turbo on tested files)";

/// Decode a JPEG buffer with libjpeg-turbo, matching Pillow's source mode.
#[cfg(feature = "turbojpeg")]
fn decode_jpeg(bytes: &[u8]) -> Result<SourcePixels> {
    decode_jpeg_turbo(bytes)
}

/// Decode a JPEG buffer with `zune-jpeg`, which gives the same pixels and
/// source modes as libjpeg-turbo.
#[cfg(not(feature = "turbojpeg"))]
fn decode_jpeg(bytes: &[u8]) -> Result<SourcePixels> {
    decode_jpeg_zune(bytes)
}

/// Decoded CMYK samples as libjpeg hands them over, as the source pixels of a
/// page: Pillow's raw mode `CMYK;I` inverts them before resizing.
fn cmyk_source(width: usize, height: usize, mut samples: Vec<u8>) -> Result<SourcePixels> {
    for value in &mut samples {
        *value = 255 - *value;
    }
    let cmyk =
        RgbaImage::from_raw(width.try_into()?, height.try_into()?, samples).context("inconsistent CMYK dimensions")?;
    Ok(SourcePixels::Cmyk(cmyk))
}

/// Decoded interleaved RGB samples as the source pixels of a page.
fn rgb_source(width: usize, height: usize, samples: Vec<u8>) -> Result<SourcePixels> {
    let rgb =
        RgbImage::from_raw(width.try_into()?, height.try_into()?, samples).context("inconsistent JPEG dimensions")?;
    Ok(SourcePixels::Dynamic(DynamicImage::ImageRgb8(rgb)))
}

/// Decode a JPEG buffer with `zune-jpeg` in strict mode. The pinned 0.5.17
/// gives libjpeg-turbo's bytes (accurate integer IDCT, fancy chroma
/// upsampling, colour conversion) on every file the tests hold it to, so
/// this is a tested property of that version, not a promise of the crate.
/// Gray files come out as one plane and CMYK and YCCK files as inverted CMYK
/// samples, as the libjpeg-turbo decoder hands them on. Compiled in tests of
/// every build, so that the Pillow fixtures check it with the default
/// features too.
#[cfg(any(test, not(feature = "turbojpeg")))]
fn decode_jpeg_zune(bytes: &[u8]) -> Result<SourcePixels> {
    use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let info = check_jpeg_size(bytes)?;
    let colorspace = match info.components {
        1 => ColorSpace::Luma,
        4 => ColorSpace::CMYK,
        _ => ColorSpace::RGB,
    };
    let options = DecoderOptions::default()
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(colorspace);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let mut pixels = decoder.decode().map_err(|error| {
        let hint = if info.arithmetic { ARITHMETIC_HINT } else { "" };
        anyhow::anyhow!("decoding JPEG: {}{hint}", error.to_string().trim_end())
    })?;
    let (width, height) = decoder.dimensions().context("JPEG dimensions")?;
    if colorspace == ColorSpace::CMYK {
        return cmyk_source(width, height, pixels);
    }
    if colorspace == ColorSpace::Luma {
        pixels = pixels.iter().flat_map(|&gray| [gray; 3]).collect();
    }
    rgb_source(width, height, pixels)
}

/// What the fallback decoder's error says of an arithmetic-coded file, which
/// libjpeg-turbo reads and `zune-jpeg` (without its `arith` feature) does not.
#[cfg(any(test, not(feature = "turbojpeg")))]
const ARITHMETIC_HINT: &str = ": this build reads JPEG without libjpeg-turbo, which cannot read an \
     arithmetic-coded file; a build with the turbojpeg feature (the default) can";

/// Decode a JPEG buffer using libjpeg-turbo directly matching Pillow's source mode.
#[cfg(feature = "turbojpeg")]
fn decode_jpeg_turbo(bytes: &[u8]) -> Result<SourcePixels> {
    let info = check_jpeg_size(bytes)?;
    if info.components == 4 {
        let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::CMYK)?;
        ensure!(decoded.pitch == decoded.width * 4, "unexpected CMYK row stride");
        return cmyk_source(decoded.width, decoded.height, decoded.pixels);
    }
    // libjpeg-turbo uses the accurate integer IDCT and fancy chroma upsampling
    // by default, as does the pinned Pillow JPEG decoder.
    let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB)?;
    ensure!(decoded.pitch == decoded.width * 3, "unexpected JPEG row stride");
    rgb_source(decoded.width, decoded.height, decoded.pixels)
}

/// Convert Pillow-inverted CMYK (`CMYK;I`) pixels to RGB8 matching Pillow's integer formula.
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

/// Convert decoded PNG pixels to RGBA8, truncating 16-bit samples to high bytes like Pillow.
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

/// Parsed JPEG SOF frame header metadata.
struct JpegInfo {
    /// Number of color components declared in the JPEG frame header.
    components: u8,
    /// True for an arithmetic-coded sequential or progressive frame (SOF9 or
    /// SOF10), the kinds libjpeg-turbo reads and the fallback does not.
    #[cfg(any(test, not(feature = "turbojpeg")))]
    arithmetic: bool,
}

/// Refuse a JPEG whose header claims more pixels than the pinned Pillow
/// opens ([`PILLOW_MAX_PIXELS`]): a decoder allocates the output buffer the
/// header claims before decoding, and a failed allocation aborts the process
/// instead of failing the page.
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
        // The marker byte just before the frame's length field.
        #[cfg(any(test, not(feature = "turbojpeg")))]
        arithmetic: matches!(bytes[frame - 1], 0xc9 | 0xca),
    })
}

/// The offset of a JPEG frame header's length field, followed by the
/// precision, the height, the width and the component count.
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

/// Prepare a pre-resized RGB image without blank-patch pruning.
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

/// Compute the per-patch keep mask (`true` = kept, `false` = pruned) for `mode`,
/// or `None` when the image cannot or need not be pruned.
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

/// Compute the processor's aspect-preserving first-resize dimensions within
/// `[minimum..=maximum]`, retaining Python's exact operation order and integer
/// truncation (merely scaling by `min(max/min_extent, ...)` differs on integer boundaries).
pub(crate) fn bounded_dimensions(width: u32, height: u32, minimum: u32, maximum: u32) -> (u32, u32) {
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

/// Round `value` to the nearest multiple of [`PATCH_SIZE`] (`16`) using Python's ties-to-even rule.
fn round_to_patch(value: u32) -> u32 {
    // round(value / 16) is ties-to-even in Python, not ties-away-from-zero.
    let quotient = value / PATCH_SIZE as u32;
    let remainder = value % PATCH_SIZE as u32;
    (quotient + u32::from(remainder > 8 || (remainder == 8 && quotient % 2 == 1))) * 16
}

/// Compute patch-aligned second-resize dimensions within `[MIN_PIXELS..=MAX_PIXELS]`.
pub(crate) fn aligned_dimensions(width: u32, height: u32) -> Result<(u32, u32)> {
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

/// Endpoint-anchored `torch.linspace(start, end, steps)` matching PyTorch CPU FP32 rounding.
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
mod tests;
