from pathlib import Path

import numpy as np

from geocera.config import load_config
from geocera.generation.color import linear, reference, rgb_bytes
from geocera.generation.composite import composite
from geocera.generation.runner import png_bytes, read_png


def test_color_and_compositing_stay_at_native_size_and_preserve_keep(tmp_path):
    cfg = load_config(Path("configs/base.json")).scientific
    src = np.full((40, 48, 3), 100, dtype=np.uint8)
    ui = np.zeros(src.shape[:2], dtype=bool)
    ui[:, 0] = True
    base = reference(src, .5, ui)
    assert base[0, 1, 0] == 71
    assert np.all(base[ui] == src[ui])
    proposal = np.ones(src.shape, dtype=np.float32)
    caps = np.zeros(ui.shape, dtype=np.uint8)
    caps[1:39, 1:24] = 1
    caps[1:39, 24:47] = 2
    owners = np.where(caps == 1, 0, -1)
    output = composite(base, proposal, caps, owners, cfg)
    png = tmp_path / "sample.png"
    png.write_bytes(png_bytes(output))
    pixels = read_png(png, ui.shape)
    assert np.array_equal(pixels[caps == 0], base[caps == 0])
    assert np.array_equal(pixels[20, 1], base[20, 1])
    assert pixels[20, 13, 0] == rgb_bytes(linear(base[20, 13] / np.float32(255)) * 1.2)[0]
    assert np.all(pixels[20, 35] == 255)
