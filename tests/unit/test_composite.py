from pathlib import Path

import numpy as np

from geocera.config import load_config
from geocera.generation.color import linear, reference, rgb_bytes
from geocera.generation.composite import composite, grid_inpaint_feather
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


def test_grid_inpaint_feather_respects_keep_and_geographic_boundaries():
    cfg = load_config(Path("configs/base.json")).scientific
    height, width = 90, 120  # 3x3 cuts at y=30,60 and x=40,80
    base = np.full((height, width, 3), 40, dtype=np.uint8)
    proposal = np.ones((height, width, 3), dtype=np.float32)

    # Tiled sky (parent "sky0") spans y=0..60, x=0..120:
    #   tile [0,0] (x=0..40) is LIGHT; tile [0,1] (x=40..80) is INPAINT (artificial XAI cut at x=40!)
    # Separate geographic object "road0" (different parent) is KEEP at y=60..90, x=40..80
    # Thin KEEP pole inside tile [0,1] at x=48..50 blocks geodesic bleeding through it.
    mask_t00 = np.zeros((height, width), dtype=bool)
    mask_t00[5:60, 5:40] = True
    mask_t01 = np.zeros((height, width), dtype=bool)
    mask_t01[5:60, 40:115] = True
    mask_t01[5:60, 48:50] = False  # thin Keep pole cuts tile [0,1] vertically

    mask_geo = np.zeros((height, width), dtype=bool)
    mask_geo[60:85, 40:115] = True

    regions = [
        {"region_id": "sky0:0:0", "parent_region_id": "sky0", "tile": [0, 0]},
        {"region_id": "sky0:0:1", "parent_region_id": "sky0", "tile": [0, 1]},
        {"region_id": "road0:2:1", "parent_region_id": "road0", "tile": [2, 1]},
    ]
    masks = np.stack([mask_t00, mask_t01, mask_geo])

    caps = np.zeros((height, width), dtype=np.uint8)
    caps[mask_t00] = 1  # LIGHT
    caps[mask_t01] = 2  # INPAINT
    caps[mask_geo] = 0  # KEEP (different geographic parent at y=60 cut)
    owners = np.where(caps == 1, 0, -1)

    blend_12 = grid_inpaint_feather(caps, regions, masks, 3, 12)[..., 0]
    blend_24 = grid_inpaint_feather(caps, regions, masks, 3, 24)[..., 0]

    # At x=40 (1px inside R from artificial grid cut), blend is 0; ramps inward up to x=47 before pole
    assert blend_12[30, 40] == 0.0
    assert 0.0 < blend_24[30, 45] < blend_12[30, 45] < 1.0
    # Behind the thin Keep pole (x=52, disconnected geodesically from x=40), NO feathering crossed the pole!
    assert blend_12[30, 52] == 1.0
    assert blend_24[30, 52] == 1.0
    # Along geographic cut y=59 (sky0 vs road0, different parent_region_id), NO grid feathering applied!
    assert blend_12[59, 65] == 1.0
    assert blend_24[59, 65] == 1.0

    out_base = composite(base, proposal, caps, owners, cfg)
    out_12 = composite(base, proposal, caps, owners, cfg, regions=regions, masks=masks, grid_feather_radius=12)
    out_24 = composite(base, proposal, caps, owners, cfg, regions=regions, masks=masks, grid_feather_radius=24)

    # Keep bytes strictly untouched (error == 0) and Light-only bytes unchanged vs baseline
    assert np.array_equal(out_12[caps == 0], base[caps == 0])
    assert np.array_equal(out_24[caps == 0], base[caps == 0])
    assert np.array_equal(out_12[caps == 1], out_base[caps == 1])
    assert np.array_equal(out_24[caps == 1], out_base[caps == 1])
    # Behind the thin pole (x=55) and near geographic boundary (y=58, x=65), output equals baseline
    assert np.array_equal(out_24[30, 55], out_base[30, 55])
    assert np.array_equal(out_24[58, 65], out_base[58, 65])
    # Inside artificial grid feather band (x=45), 24px is closer to T (darker) than 12px, which is closer than 3px base
    assert out_24[30, 45, 0] < out_12[30, 45, 0] < out_base[30, 45, 0]

    # When no tiled regions exist, output is bit-for-bit identical to baseline
    untiled_regions = [{**r, "tile": None} for r in regions]
    out_untiled = composite(base, proposal, caps, owners, cfg,
                            regions=untiled_regions, masks=masks, grid_feather_radius=24)
    assert np.array_equal(out_untiled, out_base)
