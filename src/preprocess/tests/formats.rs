//! Regression cases for raster signatures, dimensions and source modes.

use std::io::{Cursor, Read};

use image::{DynamicImage, ExtendedColorType, ImageFormat, RgbImage};

use super::super::{PILLOW_MAX_PIXELS, decode::decode_reader, decode_bytes};
use super::FIRST_RESIZE_BOUNDS;
#[cfg(feature = "turbojpeg")]
use super::{decode_jpeg_turbo, decode_jpeg_zune, rgb_of};

#[test]
fn a_raster_over_the_source_pixel_limit_fails_before_decoding_pixels() {
    // An L8 page can exceed the pixel ceiling while fitting the byte budget.
    let bytes = b"P5\n13400 13400\n255\n";
    let error = decode_bytes(bytes).err().expect("a raster over the limit").to_string();
    assert!(
        error.contains("13400 x 13400 pixels") && error.contains(&PILLOW_MAX_PIXELS.to_string()),
        "{error}"
    );
}

#[cfg(feature = "turbojpeg")]
#[test]
fn both_jpeg_decoders_accept_long_sides_above_zunes_default() {
    use turbojpeg::{Image, PixelFormat, Subsamp};

    for (width, height) in [(20_000, 8), (8, 20_000)] {
        let pixels: Vec<u8> = (0..width * height).map(|i| (i % 127) as u8).collect();
        let image = Image {
            pixels: pixels.as_slice(),
            width,
            pitch: width,
            height,
            format: PixelFormat::GRAY,
        };
        let bytes = turbojpeg::compress(image, 90, Subsamp::Gray).unwrap();
        let turbo = rgb_of(decode_jpeg_turbo(&bytes).unwrap());
        let zune = rgb_of(decode_jpeg_zune(&bytes).unwrap());
        assert_eq!(zune.dimensions(), (width as u32, height as u32));
        assert_eq!(zune, turbo);
    }
}

#[test]
fn an_unknown_file_signature_does_not_read_the_rest() {
    struct PrefixOnly(usize);

    impl Read for PrefixOnly {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            assert!(self.0 + buf.len() <= 16, "read past the signature probe");
            // Exercise short reads as when a FIFO's writer sends the prefix in parts.
            let read = buf.len().min(5);
            buf[..read].fill(b'x');
            self.0 += read;
            Ok(read)
        }
    }

    let error = decode_reader(PrefixOnly(0)).err().expect("unknown signature");
    assert!(error.to_string().contains("unsupported image format"));
}

#[test]
fn gif_palette_pixels_resize_by_nearest_neighbour() {
    // The 2:1 shrink samples the second column and row of each 2x2 block.
    // A bicubic resize of these sharp colour boundaries yields blended pixels.
    let source = RgbImage::from_fn(4, 4, |x, y| {
        image::Rgb([64 * x as u8, 64 * y as u8, 255 - 64 * x as u8])
    });
    let mut bytes = Vec::new();
    image::codecs::gif::GifEncoder::new(&mut bytes)
        .encode(source.as_raw(), 4, 4, ExtendedColorType::Rgb8)
        .unwrap();
    let (decoded, _) = decode_bytes(&bytes).unwrap();
    let expected = RgbImage::from_fn(2, 2, |x, y| *source.get_pixel(2 * x + 1, 2 * y + 1));
    assert_eq!(decoded.first_resize(1, 2).unwrap(), expected);
    assert_eq!(decoded.first_resize(1, 4).unwrap(), source);
}

#[test]
fn gif_identity_gray_uses_bicubic_even_with_a_transparent_index() {
    let palette: Vec<_> = (0..=u8::MAX).flat_map(|value| [value; 3]).collect();
    for (local, transparent) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut gif = b"GIF89a\x04\x00\x04\x00\x07\x00\x00".to_vec();
        if !local {
            gif[10] |= 0x80;
            gif.extend_from_slice(&palette);
        }
        gif.extend_from_slice(b"!\xfe\x07palette\x00");
        if transparent {
            // Graphic control extension with transparent index 255.
            gif.extend_from_slice(b"!\xf9\x04\x01\x00\x00\xff\x00");
        }
        gif.extend_from_slice(b",\x00\x00\x00\x00\x04\x00\x04\x00");
        gif.push(if local { 0x87 } else { 0 });
        if local {
            gif.extend_from_slice(&palette);
        }
        // The 4x4 grayscale frame's LZW data and the trailer.
        gif.extend_from_slice(b"\x08\x12\x00\x01\xfc\x13\xf8\x0e\xc2\x3f\x08\x0c\xbe\x85\x68\x21\x90\xc1\xbf\x80\x00;");
        let (decoded, _) = decode_bytes(&gif).unwrap();
        let resized = decoded.first_resize(1, 2).unwrap();
        let expected = [126, 123, 114, 107].map(|gray| image::Rgb([gray; 3]));
        assert_eq!(resized.pixels().copied().collect::<Vec<_>>(), expected);
    }
}

#[test]
fn lossless_sixteen_bit_sources_match_their_png_source_modes() {
    let gray = image::ImageBuffer::from_fn(97, 61, |x, y| image::Luma([((x * 2 + y) % 320) as u16]));
    let rgba = image::ImageBuffer::from_fn(97, 61, |x, y| {
        let byte = |i: u32| ((x * 257 + y * 353 + i * 16_003) % 65_536) as u16;
        image::Rgba([byte(0), byte(1), byte(2), byte(3)])
    });
    for source in [DynamicImage::ImageLuma16(gray), DynamicImage::ImageRgba16(rgba)] {
        let from = |format| {
            let mut bytes = Cursor::new(Vec::new());
            source.write_to(&mut bytes, format).unwrap();
            decode_bytes(bytes.get_ref()).unwrap().0
        };
        let png = from(ImageFormat::Png);
        for format in [ImageFormat::Tiff, ImageFormat::Pnm] {
            let page = from(format);
            for (min, max) in FIRST_RESIZE_BOUNDS {
                assert_eq!(
                    page.first_resize(min, max).unwrap(),
                    png.first_resize(min, max).unwrap(),
                    "{format:?} {:?} at {min}..={max}",
                    source.color()
                );
            }
        }
    }
}

#[test]
fn high_depth_pgm_keeps_signed_bicubic_intermediates() {
    let mut bytes = b"P5\n3 3\n65535\n".to_vec();
    for sample in [50_u16, 2000, 150, 50, 50, 150, 50, 0, 2000] {
        bytes.extend_from_slice(&sample.to_be_bytes());
    }
    let page = decode_bytes(&bytes).unwrap().0.first_resize(6, 6).unwrap();
    // Pillow opens this PGM as mode I. At (0, 2) the unsigned I;16 path's
    // early clipping would produce 39 instead of 12.
    let expected = [
        0, 255, 255, 255, 255, 0, 0, 255, 255, 255, 255, 0, 12, 143, 255, 255, 120, 0, 63, 8, 0, 40, 255, 255, 57, 0,
        0, 255, 255, 255, 54, 0, 0, 255, 255, 255,
    ];
    assert_eq!(page.dimensions(), (6, 6));
    assert_eq!(page.pixels().map(|p| p.0[0]).collect::<Vec<_>>(), expected);
}
