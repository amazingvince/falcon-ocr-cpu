use image::RgbImage;

/// The synthetic page of tests/generate_router_fixtures.py.
pub(crate) fn synthetic(width: u32, height: u32, seed: u32) -> RgbImage {
    let pitch = 18 + 5 * seed;
    let glyph = 9 + 3 * seed;
    RgbImage::from_fn(width, height, |x, y| {
        let paper = (250 - (x * 7 + y * 13 + seed) % 6) as u8;
        if (20..60).contains(&y) && (x / 40) % 2 == 0 {
            return image::Rgb([200, 40 + (seed * 30) as u8, 40]);
        }
        let text = (60..width.saturating_sub(60)).contains(&x) && (80..height.saturating_sub(80)).contains(&y);
        let gutter = seed == 2 && x.abs_diff(width / 2) < 20;
        if text && !gutter && (y - 80) % pitch < glyph {
            let (row, col) = ((y - 80) / pitch, (x - 60) / 7);
            let blank = (col + row * 3) % 11 == 0;
            if !blank && (x * 31 + y * 17 + row * 7 + col * 13 + seed) % 23 < 11 {
                let v = (20 + (x + y) % 30) as u8;
                return image::Rgb([v, v, v + (seed as u8) * 10]);
            }
        }
        image::Rgb([paper, paper, paper])
    })
}
