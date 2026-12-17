//! Raster format selection and decoding before the first resize.

use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageFormat, ImageReader};

use super::{PILLOW_MAX_PIXELS, ResizeMode, SourceImage, SourcePixels, decode_jpeg};

/// Read and decode one image as [`decode_bytes`] does and return the milliseconds spent.
pub fn decode_file(path: &Path) -> Result<(SourceImage, f64)> {
    let decode_started = std::time::Instant::now();
    let context = || format!("reading image {}", path.display());
    let file = File::open(path).with_context(context)?;
    let source = decode_reader(file).with_context(context)?;
    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    Ok((source, decode_ms))
}

/// Decode PNG, JPEG, WebP, TIFF, BMP, GIF, ICO or PNM bytes in memory.
/// A TIFF supplies its first page and an animation its first frame.
/// Also returns the time spent decoding in milliseconds.
pub fn decode_bytes(bytes: &[u8]) -> Result<(SourceImage, f64)> {
    let decode_started = std::time::Instant::now();
    let source = decode(bytes, image_format(bytes)?)?;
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

/// Reject an unknown signature before reading the rest. One open handle
/// works for ordinary files and streams such as shell process substitution.
pub(super) fn decode_reader(mut reader: impl Read) -> Result<SourceImage> {
    let mut bytes = Vec::with_capacity(16);
    reader.by_ref().take(16).read_to_end(&mut bytes)?;
    let format = image_format(&bytes)?;
    reader.read_to_end(&mut bytes)?;
    decode(&bytes, format)
}

/// Check native dimensions before allocating the output buffer.
fn decode(bytes: &[u8], format: ImageFormat) -> Result<SourceImage> {
    if format == ImageFormat::Jpeg {
        return Ok(SourceImage {
            pixels: decode_jpeg(bytes)?,
            resize_mode: ResizeMode::Rgb,
        });
    }
    let mut decoder = ImageReader::with_format(Cursor::new(bytes), format).into_decoder()?;
    let (width, height) = decoder.dimensions();
    check_decode_size(format, width, height)?;

    // Keep ImageReader::decode's allocation budget alongside the pixel limit.
    // Formats differ in how they apply it to scratch buffers.
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let resize_mode = resize_mode(
        bytes,
        format,
        decoder.original_color_type(),
        decoder.color_type().has_alpha(),
    )?;
    let decoded = DynamicImage::from_decoder(decoder)?;
    Ok(SourceImage {
        pixels: SourcePixels::Dynamic(decoded),
        resize_mode,
    })
}

/// Choose the first resize from the source mode, before palette or alpha expansion.
fn resize_mode(bytes: &[u8], format: ImageFormat, color: ExtendedColorType, has_alpha: bool) -> Result<ResizeMode> {
    use ResizeMode::{Alpha, Alpha16, Gray16, Gray32, Nearest, Rgb, Rgb16};
    if format == ImageFormat::Png {
        ensure!(bytes.len() >= 29 && &bytes[12..16] == b"IHDR", "missing PNG IHDR");
        // PNG can use tRNS without changing the source mode of a palette,
        // gray or RGB image. The decoder may already have expanded it to alpha.
        return Ok(match (bytes[24], bytes[25]) {
            (_, 3) | (1, 0) => Nearest,
            (16, 0) => Gray16,
            (16, 4 | 6) => Alpha16,
            (16, _) => Rgb16,
            (_, 4 | 6) => Alpha,
            _ => Rgb,
        });
    }
    Ok(match color {
        _ if format == ImageFormat::Gif && gif_first_color_table(bytes).is_some_and(is_identity_gray) => Rgb,
        _ if format == ImageFormat::Gif => Nearest,
        ExtendedColorType::L1 => Nearest,
        ExtendedColorType::L16 if format == ImageFormat::Pnm && matches!(bytes.get(1), Some(b'2' | b'5')) => Gray32,
        ExtendedColorType::L16 => Gray16,
        ExtendedColorType::La16 | ExtendedColorType::Rgba16 => Alpha16,
        ExtendedColorType::Rgb16 if format == ImageFormat::Tiff => Rgb16,
        _ if has_alpha => Alpha,
        _ => Rgb,
    })
}

/// Inspect the first frame's local table, or the global table it inherits.
/// The image decoder already handles pixels and validation, but exposes
/// expanded RGBA without the original palette.
fn gif_first_color_table(bytes: &[u8]) -> Option<&[u8]> {
    fn table_size(flags: u8) -> usize {
        if flags & 0x80 != 0 { 3 << ((flags & 7) + 1) } else { 0 }
    }

    // The header and logical screen descriptor are 13 bytes together.
    let global_end = 13 + table_size(*bytes.get(10)?);
    let global = bytes.get(13..global_end)?;
    let mut blocks = bytes.get(global_end..)?;
    loop {
        match *blocks.first()? {
            b',' => {
                // The separator and image descriptor precede the local table.
                let local_size = table_size(*blocks.get(9)?);
                return if local_size == 0 {
                    Some(global)
                } else {
                    blocks.get(10..10 + local_size)
                };
            }
            b'!' => {
                // Skip the extension label and its length-prefixed sub-blocks.
                blocks = blocks.get(2..)?;
                loop {
                    let (&len, rest) = blocks.split_first()?;
                    blocks = rest.get(usize::from(len)..)?;
                    if len == 0 {
                        break;
                    }
                }
            }
            _ => return None,
        }
    }
}

/// Pillow reads a GIF with identity grayscale entries as L, even if the
/// graphic control extension names a transparent index.
fn is_identity_gray(table: &[u8]) -> bool {
    table
        .chunks_exact(3)
        .enumerate()
        .all(|(index, rgb)| rgb == [index as u8; 3])
}

/// Both JPEG and the other raster decoders must fit Pillow's source pixel ceiling.
pub(super) fn check_decode_size(format: ImageFormat, width: u32, height: u32) -> Result<()> {
    ensure!(
        u64::from(width) * u64::from(height) <= PILLOW_MAX_PIXELS,
        "the {format:?} image is {width} x {height} pixels, more than the {PILLOW_MAX_PIXELS} Pillow opens"
    );
    Ok(())
}
