//! Unit tests for Pillow-exact image resizing, patch packing, and blank-patch pruning.
use super::resample::{nearest_positions, tall_first};
use super::*;
use sha2::{Digest, Sha256};

mod formats;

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

type JpegDecoder = fn(&[u8]) -> Result<SourcePixels>;

/// The JPEG decoders this build holds to the Pillow fixtures: `zune-jpeg`
/// always, and libjpeg-turbo with the `turbojpeg` feature.
#[cfg(feature = "turbojpeg")]
fn jpeg_decoders() -> Vec<(&'static str, JpegDecoder)> {
    vec![("zune-jpeg", decode_jpeg_zune), ("libjpeg-turbo", decode_jpeg_turbo)]
}

/// The JPEG decoders this build holds to the Pillow fixtures: `zune-jpeg`
/// always, and libjpeg-turbo with the `turbojpeg` feature.
#[cfg(not(feature = "turbojpeg"))]
fn jpeg_decoders() -> Vec<(&'static str, JpegDecoder)> {
    vec![("zune-jpeg", decode_jpeg_zune)]
}

/// The JPEG fixtures, by file name.
fn jpeg_fixtures() -> Vec<std::path::PathBuf> {
    let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut paths: Vec<_> = std::fs::read_dir(images)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "jpg"))
        .collect();
    paths.sort();
    paths
}

/// A decoded JPEG as RGB8, converting CMYK as the first resize does at full size.
fn rgb_of(pixels: SourcePixels) -> RgbImage {
    match pixels {
        SourcePixels::Dynamic(img) => img.into_rgb8(),
        SourcePixels::Cmyk(cmyk) => cmyk_to_rgb(&cmyk),
    }
}

#[test]
fn jpeg_decoders_match_pillow() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for path in jpeg_fixtures() {
        let Ok(expected) = std::fs::read(path.with_extension("jpg.rgb")) else {
            continue;
        };
        checked += 1;
        let bytes = std::fs::read(&path).unwrap();
        for (name, decode) in jpeg_decoders() {
            let rgb = rgb_of(decode(&bytes).unwrap());
            let changed = rgb.as_raw().iter().zip(&expected).filter(|(a, b)| a != b).count();
            let max_abs = rgb
                .as_raw()
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap();
            if changed > 0 || rgb.as_raw().len() != expected.len() {
                failures.push(format!(
                    "{name} on {}: {changed} changed bytes, max={max_abs}",
                    path.display()
                ));
            }
        }
    }
    assert!(checked >= 16, "JPEG fixtures with a Pillow decode: {checked}");
    assert!(failures.is_empty(), "JPEG parity failures: {failures:?}");
}

/// A decoded JPEG's mode, size and samples, to compare decodes exactly.
fn raw_pixels(pixels: SourcePixels) -> (&'static str, u32, u32, Vec<u8>) {
    match pixels {
        SourcePixels::Dynamic(img) => ("rgb", img.width(), img.height(), img.into_rgb8().into_raw()),
        SourcePixels::Cmyk(cmyk) => ("cmyk", cmyk.width(), cmyk.height(), cmyk.into_raw()),
    }
}

/// The decoders agree with each other on every JPEG fixture, those without a
/// Pillow decode included, whatever the component layout.
#[cfg(feature = "turbojpeg")]
#[test]
fn the_jpeg_decoders_give_identical_pixels() {
    let fixtures = jpeg_fixtures();
    assert!(fixtures.len() >= 16, "{} JPEG fixtures", fixtures.len());
    for path in fixtures {
        let bytes = std::fs::read(&path).unwrap();
        let zune = raw_pixels(decode_jpeg_zune(&bytes).unwrap());
        let turbo = raw_pixels(decode_jpeg_turbo(&bytes).unwrap());
        assert!(zune == turbo, "{}: zune-jpeg and libjpeg-turbo differ", path.display());
    }
}

/// A baseline fixture, by file name.
fn baseline_fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/images")
            .join(name),
    )
    .unwrap()
}

/// An extended sequential file (SOF1, 8-bit) is a baseline file with another
/// frame marker, and both decoders read it as the baseline file.
#[test]
fn an_extended_sequential_jpeg_decodes_as_its_baseline_original() {
    for name in ["rgb-q75-s2.jpg", "gray.jpg", "cmyk.jpg", "rgb-restart.jpg"] {
        let baseline = baseline_fixture(name);
        let mut extended = baseline.clone();
        let marker = jpeg_frame(&extended).unwrap() - 1;
        assert_eq!(extended[marker], 0xc0, "{name} is baseline");
        extended[marker] = 0xc1;
        for (decoder, decode) in jpeg_decoders() {
            let expected = raw_pixels(decode(&baseline).unwrap());
            match decode(&extended) {
                Ok(pixels) => assert!(raw_pixels(pixels) == expected, "{decoder} on {name} as SOF1"),
                Err(error) => panic!("{decoder} on {name} as SOF1: {error}"),
            }
        }
    }
}

/// An arithmetic-coded file (SOF9 sequential, SOF10 progressive), made by
/// libjpeg-turbo's lossless transform of a fixture, is read as the original
/// by libjpeg-turbo, and refused by the fallback with a line saying what to
/// build instead.
#[cfg(feature = "turbojpeg")]
#[test]
fn an_arithmetic_coded_jpeg_is_read_by_libjpeg_turbo_and_refused_by_the_fallback() {
    for (name, progressive, marker) in [("rgb-q75-s2.jpg", false, 0xc9), ("progressive.jpg", true, 0xca)] {
        let original = baseline_fixture(name);
        let mut transform = turbojpeg::Transform::op(turbojpeg::TransformOp::None);
        transform.arithmetic = true;
        transform.progressive = progressive;
        let arithmetic = turbojpeg::transform(&transform, &original).unwrap();
        assert_eq!(arithmetic[jpeg_frame(&arithmetic).unwrap() - 1], marker, "{name}");
        let expected = raw_pixels(decode_jpeg_turbo(&original).unwrap());
        assert!(
            raw_pixels(decode_jpeg_turbo(&arithmetic).unwrap()) == expected,
            "{name}"
        );
        let error = decode_jpeg_zune(&arithmetic)
            .err()
            .expect("an arithmetic-coded JPEG")
            .to_string();
        assert!(error.starts_with("decoding JPEG: "), "{name}: {error}");
        assert!(error.ends_with(ARITHMETIC_HINT), "{name}: {error}");
    }
}

#[test]
fn a_truncated_jpeg_is_an_error_for_every_decoder() {
    let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    for name in [
        "gray.jpg",
        "cmyk.jpg",
        "progressive.jpg",
        "rgb-q75-s2.jpg",
        "rgb-restart.jpg",
    ] {
        let bytes = std::fs::read(images.join(name)).unwrap();
        for (decoder, decode) in jpeg_decoders() {
            let error = decode(&bytes[..bytes.len() / 2]).err();
            assert!(error.is_some(), "{decoder} decoded half of {name}");
        }
    }
}

#[test]
fn a_jpeg_too_large_to_decode_fails_instead_of_aborting() {
    let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    for name in ["gray.jpg", "cmyk.jpg"] {
        let mut bytes = std::fs::read(images.join(name)).unwrap();
        let frame = jpeg_frame(&bytes).unwrap();
        // 40000 x 40000: 4.8 GB of RGB, 6.4 GB of CMYK.
        bytes[frame + 3..frame + 7].copy_from_slice(&[0x9c, 0x40, 0x9c, 0x40]);
        for (decoder, decode) in jpeg_decoders() {
            let error = decode(&bytes).err().expect("a JPEG over the limit").to_string();
            assert!(error.contains("40000 x 40000 pixels"), "{decoder} on {name}: {error}");
        }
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
    let hash = |image: &PreparedImage| sha256(&image.patches.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    for case in data["cases"].as_array().unwrap() {
        let filename = case["file"].as_str().unwrap();
        if !filename.ends_with(".jpg") {
            continue;
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/images")
            .join(filename);
        let (minimum, maximum) = (
            case["minimum"].as_u64().unwrap() as u32,
            case["maximum"].as_u64().unwrap() as u32,
        );
        let expected = case["patches_sha256"].as_str().unwrap();
        // The decoder the build uses, from the file ...
        assert_eq!(
            hash(&prepare_file(&path, minimum, maximum).unwrap()),
            expected,
            "{case}"
        );
        // ... and each decoder the build holds to the fixtures.
        let bytes = std::fs::read(&path).unwrap();
        for (decoder, decode) in jpeg_decoders() {
            let source = SourceImage {
                pixels: decode(&bytes).unwrap(),
                resize_mode: ResizeMode::Rgb,
            };
            let first = source.first_resize(minimum, maximum).unwrap();
            assert_eq!(
                hash(&prepare_resized_rgb(&first).unwrap()),
                expected,
                "{decoder}: {case}"
            );
        }
    }
}

/// First-resize bounds for the 33 x 49 fixtures and the 97 x 61 synthetic
/// images below: one that shrinks, one that keeps and one that grows them.
const FIRST_RESIZE_BOUNDS: [(u32, u32); 3] = [(16, 32), (16, 1536), (64, 1536)];

#[test]
fn decoded_bytes_match_the_decoded_file() {
    let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut checked = [0; 2];
    for entry in std::fs::read_dir(&images).unwrap() {
        let path = entry.unwrap().path();
        let kind = match path.extension().and_then(|extension| extension.to_str()) {
            Some("png") => 0,
            Some("jpg") => 1,
            _ => continue,
        };
        let (from_file, _) = decode_file(&path).unwrap();
        let (from_bytes, _) = decode_bytes(&std::fs::read(&path).unwrap()).unwrap();
        for (minimum, maximum) in FIRST_RESIZE_BOUNDS {
            // tall-17x1800.png cannot shrink to 32 rows: both refuse it alike.
            let first = |source: &SourceImage| source.first_resize(minimum, maximum).map_err(|e| e.to_string());
            assert_eq!(
                first(&from_bytes),
                first(&from_file),
                "{} at {minimum}..={maximum}",
                path.display()
            );
        }
        checked[kind] += 1;
    }
    assert!(
        checked[0] > 0 && checked[1] > 0,
        "PNG and JPEG files checked: {checked:?}"
    );
}

/// The pixels `raw` encoded as an 8-bit PNG of `color` (`Rgb8` or `Rgba8`).
fn png_bytes(raw: &[u8], width: u32, height: u32, color: image::ExtendedColorType) -> Vec<u8> {
    use image::ImageEncoder;
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(raw, width, height, color)
        .unwrap();
    png
}

/// Partial alpha across the pattern, including fully transparent and opaque pixels.
fn translucent_pattern() -> RgbaImage {
    let rgb = pattern(97, 61);
    RgbaImage::from_fn(97, 61, |x, y| {
        let [r, g, b] = rgb.get_pixel(x, y).0;
        image::Rgba([r, g, b, ((x * 37 + y * 11) % 256) as u8])
    })
}

#[test]
fn lossless_formats_match_png_with_and_without_alpha() {
    use ImageFormat::{Bmp, Ico, Png, Pnm, Tiff, WebP};
    for source in [
        DynamicImage::ImageRgb8(pattern(97, 61)),
        DynamicImage::ImageRgba8(translucent_pattern()),
    ] {
        let from = |format| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            source.write_to(&mut bytes, format).unwrap();
            decode_bytes(bytes.get_ref()).unwrap().0
        };
        let png = from(Png);
        for format in [WebP, Tiff, Bmp, Ico, Pnm] {
            // The ICO decoder requires embedded PNGs to carry an alpha channel.
            if format == Ico && !source.color().has_alpha() {
                continue;
            }
            let decoded = from(format);
            for (min, max) in FIRST_RESIZE_BOUNDS {
                assert_eq!(
                    decoded.first_resize(min, max).unwrap(),
                    png.first_resize(min, max).unwrap(),
                    "{format:?} {:?} at {min}..={max}",
                    source.color()
                );
            }
        }
    }
}

#[test]
fn rgba8_pixels_are_the_source_of_their_rgba_png() {
    let rgba = translucent_pattern();
    let png = png_bytes(rgba.as_raw(), 97, 61, image::ExtendedColorType::Rgba8);
    assert_eq!(png[24..26], [8, 6], "an 8-bit RGBA PNG");
    let (decoded, _) = decode_bytes(&png).unwrap();
    let direct = SourceImage::from_rgba8(rgba);
    for (minimum, maximum) in FIRST_RESIZE_BOUNDS {
        let expected = decoded.first_resize(minimum, maximum).unwrap();
        // Only 16..=1536 keeps the size; the others take the premultiplied resize.
        assert_eq!(expected.dimensions() == (97, 61), maximum > 97 && minimum < 61);
        assert_eq!(
            direct.first_resize(minimum, maximum).unwrap(),
            expected,
            "{minimum}..={maximum}"
        );
    }
}

#[test]
fn opaque_rgba8_pixels_read_like_their_rgb_png() {
    let rgb = pattern(97, 61);
    let rgba = RgbaImage::from_fn(97, 61, |x, y| {
        let [r, g, b] = rgb.get_pixel(x, y).0;
        image::Rgba([r, g, b, 255])
    });
    let png = png_bytes(rgb.as_raw(), 97, 61, image::ExtendedColorType::Rgb8);
    let (decoded, _) = decode_bytes(&png).unwrap();
    let direct = SourceImage::from_rgba8(rgba);
    for (minimum, maximum) in FIRST_RESIZE_BOUNDS {
        assert_eq!(
            direct.first_resize(minimum, maximum).unwrap(),
            decoded.first_resize(minimum, maximum).unwrap(),
            "{minimum}..={maximum}"
        );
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
            true, false, false, true, false, false, true, false, false, false, false, false, true, false, false, true,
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
