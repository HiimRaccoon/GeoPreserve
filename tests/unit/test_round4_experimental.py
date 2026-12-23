from pathlib import Path
import numpy as np
import pytest

from geocera.experimental.round3 import build_strength_map
from geocera.experimental.round4 import (
    R4_VARIANTS,
    active_steps_summary,
    build_smoothed_strength_map_r4,
    build_strength_map_r4,
    region_strength_r4,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT


def test_r4_region_strength_formulas_and_missing_fallback():
    # Missing / NaN always fall back conservatively to (u_norm=1.0, s=0.0) across ALL variants
    for v in R4_VARIANTS:
        for bad in (None, float("nan"), float("inf")):
            assert region_strength_r4(v, "sky", bad) == (1.0, 0.0)
            assert region_strength_r4(v, "road", bad) == (1.0, 0.0)

    # At u = 0.0 -> all 4 variants hit exact semantic s_max
    for v in R4_VARIANTS:
        assert region_strength_r4(v, "sky", 0.0) == (0.0, pytest.approx(0.80))
        assert region_strength_r4(v, "cloud", 0.0) == (0.0, pytest.approx(0.80))
        assert region_strength_r4(v, "road", 0.0) == (0.0, pytest.approx(0.35))
        assert region_strength_r4(v, "sidewalk", 0.0) == (0.0, pytest.approx(0.30))

    # At mid-u (u = 0.25 -> u_norm = 0.5)
    assert region_strength_r4("R4.0", "sky", 0.25)[1] == pytest.approx(0.40, abs=1e-6)
    assert region_strength_r4("R4.1", "sky", 0.25)[1] == pytest.approx(0.80, abs=1e-6)
    assert region_strength_r4("R4.2", "sky", 0.25)[1] == pytest.approx(0.45 + 0.35 * 0.5, abs=1e-6)
    assert region_strength_r4("R4.3", "sky", 0.25)[1] == pytest.approx(0.80 * (0.5 ** 0.5), abs=1e-6)

    # At boundary u = 0.50 -> u_norm = 1.0
    assert region_strength_r4("R4.0", "sky", 0.50)[1] == pytest.approx(0.0, abs=1e-6)
    assert region_strength_r4("R4.1", "sky", 0.50)[1] == pytest.approx(0.80, abs=1e-6)
    assert region_strength_r4("R4.2", "sky", 0.50)[1] == pytest.approx(0.45, abs=1e-6)
    assert region_strength_r4("R4.3", "sky", 0.50)[1] == pytest.approx(0.0, abs=1e-6)

    # Road & sidewalk in R4.2 and R4.3 match R4.0 strictly; R4.1 stays semantic-only
    for lbl, s_max in (("road", 0.35), ("sidewalk", 0.30)):
        s40 = region_strength_r4("R4.0", lbl, 0.25)[1]
        assert s40 == pytest.approx(s_max * 0.5, abs=1e-6)
        assert region_strength_r4("R4.2", lbl, 0.25)[1] == pytest.approx(s40, abs=1e-6)
        assert region_strength_r4("R4.3", lbl, 0.25)[1] == pytest.approx(s40, abs=1e-6)
        assert region_strength_r4("R4.1", lbl, 0.25)[1] == pytest.approx(s_max, abs=1e-6)


def test_r4_strength_map_keep_light_zero_and_r40_matches_r3():
    h, w = 24, 48
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[:, :12] = KEEP
    caps[:, 12:24] = LIGHT
    caps[:, 24:36] = INPAINT  # sky
    caps[:, 36:48] = INPAINT  # road

    m_sky = np.zeros((h, w), dtype=bool); m_sky[:, 24:36] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[:, 36:48] = True
    m_light = np.zeros((h, w), dtype=bool); m_light[:, 12:24] = True

    def mk(rid, lbl, perm, u):
        return {"region_id": rid, "parent_region_id": rid, "semantic_label": lbl, "tile": None,
                "permissions": {"A": {"B3": perm}}, "B3": {"u": u}}

    regions = [
        mk("r1", "sky", "inpaint", 0.40),       # u_norm = 0.80
        mk("r2", "road", "inpaint", 0.20),      # u_norm = 0.40
        mk("r3", "building", "light_only", 0.0),
    ]
    masks = np.stack([m_sky, m_road, m_light])

    s_r3, _ = build_strength_map(caps, regions, masks, "A", light_boundary=0.5, gamma=1.0)
    s_r40, _ = build_strength_map_r4("R4.0", caps, regions, masks, "A", light_boundary=0.5)
    assert np.array_equal(s_r40, s_r3)

    s_maps = {}
    for v in R4_VARIANTS:
        _, sm, _ = build_smoothed_strength_map_r4(v, caps, regions, masks, "A", light_boundary=0.5)
        assert np.all(sm[caps != INPAINT] == 0.0)
        s_maps[v] = sm

    # Strict ordering on sky with u=0.40 (u_norm=0.80): R4.0 (0.16) < R4.3 (0.3578) < R4.2 (0.52) < R4.1 (0.80)
    assert s_maps["R4.0"][10, 30] < s_maps["R4.3"][10, 30] < s_maps["R4.2"][10, 30] < s_maps["R4.1"][10, 30]
    # Road unchanged across R4.0, R4.2, R4.3; higher in R4.1
    assert np.allclose(s_maps["R4.0"][:, 36:48], s_maps["R4.2"][:, 36:48])
    assert np.allclose(s_maps["R4.0"][:, 36:48], s_maps["R4.3"][:, 36:48])
    assert np.allclose(s_maps["R4.1"][:, 36:48], 0.35)


def test_r4_active_steps_summary_matches_schedule():
    h, w = 16, 32
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[:, :16] = KEEP
    caps[:, 16:24] = INPAINT  # sky
    caps[:, 24:32] = INPAINT  # road
    m_sky = np.zeros((h, w), dtype=bool); m_sky[:, 16:24] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[:, 24:32] = True
    regions = [
        {"region_id": "s", "parent_region_id": "s", "semantic_label": "sky", "tile": None,
         "permissions": {"D": {"B3": "inpaint"}}, "B3": {"u": 0.0}},
        {"region_id": "r", "parent_region_id": "r", "semantic_label": "road", "tile": None,
         "permissions": {"D": {"B3": "inpaint"}}, "B3": {"u": 0.0}},
    ]
    masks = np.stack([m_sky, m_road])
    _, s_map, _ = build_smoothed_strength_map_r4("R4.1", caps, regions, masks, "D")
    info = active_steps_summary(s_map, caps, regions, masks, "D", total_steps=50)
    assert info["pixel_max_active_steps"] == 40
    assert info["latent_active_steps"] == 40
    assert info["non_inpaint_max_steps"] == 0
    assert info["by_label"]["sky"]["mean_steps"] == pytest.approx(40.0)
    assert info["by_label"]["road"]["mean_steps"] == pytest.approx(17.0)


def test_r4_gallery_rejects_non_native_images(tmp_path):
    import importlib.util
    import json
    import sys
    from PIL import Image

    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "refinement_round4_gallery", Path("scripts/refinement_round4_gallery.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad_jpg = tmp_path / "native" / "A01" / "Original.jpg"
    bad_jpg.parent.mkdir(parents=True)
    Image.new("RGB", (800, 345), "#000000").save(bad_jpg, format="JPEG")
    staged = tmp_path / "staged"
    staged.mkdir()
    for i in range(40):
        (staged / f"S{i:02d}.json").write_text("{}", encoding="utf-8")
    slot_entry = {v: {"path": "native/A01/Original.jpg", "dedup_of": None} for v in mod.GALLERY_VARIANTS}
    (tmp_path / "native-manifest.json").write_text(
        json.dumps({"native_size": [1536, 662], "missing": [], "slots": {"A01": slot_entry}, "highlights": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-native image"):
        mod.publish_local(tmp_path)
