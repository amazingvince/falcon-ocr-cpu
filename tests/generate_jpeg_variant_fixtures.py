"""Write the JPEG variant fixtures of tests/fixtures/images and their Pillow decodes.

Four 33 x 49 files cover bitstream classes that the other JPEG fixtures lack:
`rgb-411.jpg` (4:1:1 chroma subsampling), `rgb-440.jpg` (4:4:0),
`rgb-restart.jpg` (restart markers every two MCUs, 4:2:0) and `ycck.jpg` (a
CMYK file whose Adobe transform byte is patched to 2, so the four components
are Y, Cb, Cr, K). Each has the `.jpg.rgb` beside it that the other fixtures
have: Pillow's decode, converted to RGB.

Pillow cannot encode 4:1:1 or 4:4:0, so `rgb-411.jpg` and `rgb-440.jpg` are
inputs of this script: they were made with libjpeg-turbo 3.1.0 through the
`turbojpeg` crate's `Compressor` (quality 75, `Subsamp::Sub4x1` and
`Subsamp::Sub1x2`) from a 33 x 49 sinusoid-plus-noise RGB pattern. The script
writes the other two files and all four references. Run it from the
repository root with Pillow and NumPy installed:

    python tests/generate_jpeg_variant_fixtures.py

The checked-in files were made with Pillow 11.3.0 (libjpeg-turbo), not the
Pillow 12.3.0 of the other fixtures; `cargo test --lib preprocess` also
compares every decoder with the others on them.
"""

from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "fixtures" / "images"
WIDTH, HEIGHT = 33, 49
RNG = np.random.default_rng(411)


def photo(channels):
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    base = np.stack([128 + 100 * np.sin(x / 9.0 + c) * np.cos(y / 13.0 - c) for c in range(channels)], -1)
    return np.clip(base + RNG.normal(0, 12, base.shape), 0, 255).astype(np.uint8)


def save_reference(path):
    decoded = Image.open(path)
    decoded.load()
    path.with_name(path.name + ".rgb").write_bytes(np.asarray(decoded.convert("RGB")).tobytes())


for name in ("rgb-411", "rgb-440"):
    save_reference(OUT / f"{name}.jpg")

path = OUT / "rgb-restart.jpg"
Image.fromarray(photo(3)).save(path, "JPEG", quality=75, subsampling=2, restart_marker_blocks=2)
save_reference(path)

path = OUT / "ycck.jpg"
Image.fromarray(photo(4), "CMYK").save(path, "JPEG", quality=75)
data = bytearray(path.read_bytes())
adobe = data.find(b"Adobe")
# APP14 payload: "Adobe", version (2), flags 0 (2), flags 1 (2), transform (1).
assert adobe >= 0 and data[adobe + 11] == 0
data[adobe + 11] = 2
path.write_bytes(data)
save_reference(path)
