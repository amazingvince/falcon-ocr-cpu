//! Image fixtures shared by CLI tests.
use image::{ImageFormat, Rgb, RgbImage};
use std::path::Path;

/// Write a small white PNG page.
pub(crate) fn white_png(path: &Path) {
    RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
        .save_with_format(path, ImageFormat::Png)
        .unwrap();
}
