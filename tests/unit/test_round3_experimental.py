from pathlib import Path
import numpy as np

from geocera.config import load_config
from geocera.experimental.round3 import (
    build_strength_map, differential_schedule_steps, light_aware_composite,
    normalize_xai_u, smooth_strength_map,
)
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.policy import INPAINT, KEEP, LIGHT


def test_normalize_xai_u_and_missing_fallback():
    assert normalize_xai_u(0.0, 0.5) == 0.0
    assert normalize_xai_u(0.25, 0.5) == 0.5
    assert normalize_xai_u(0.5, 0.5) == 1.0
    assert normalize_xai_u(0.9, 0.5) == 1.0
    assert normalize_xai_u(-0.1, 0.5) == 0.0
    assert normalize_xai_u(None, 0.5) == 1.0
    assert normalize_xai_u(float("nan"), 0.5) == 1.0


def test_build_strength_map_enforces_inpaint_only_and_semantic_caps():
    h, w = 30, 60
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[:, :15] = KEEP
    caps[:, 15:30] = LIGHT
    caps[:, 30:45] = INPAINT  # sky + overlapping cloud
    caps[:, 45:55] = INPAINT  # road
    caps[:, 55:60] = INPAINT  # sidewalk

    m_sky = np.zeros((h, w), dtype=bool); m_sky[:, 30:45] = True
    m_cloud = np.zeros((h, w), dtype=bool); m_cloud[10:20, 30:45] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[:, 45:55] = True
    m_sw = np.zeros((h, w), dtype=bool); m_sw[:, 55:60] = True
    m_light = np.zeros((h, w), dtype=bool); m_light[:, 15:30] = True

    def mk(rid, pid, lbl, perm, u):
        return {"region_id": rid, "parent_region_id": pid, "semantic_label": lbl, "tile": None,
                "permissions": {"B": {"B3": perm}}, "B3": {"u": u}}

    regions = [
        mk("r1", "r1", "sky", "inpaint", 0.0),
        mk("r2", "r2", "cloud", "inpaint", 0.25),   # s = 0.80 * (1 - 0.5) = 0.40
        mk("r3", "r3", "road", "inpaint", 0.0),     # s = 0.35
        mk("r4", "r4", "sidewalk", "inpaint", None),  # missing -> 0.0
        mk("r5", "r5", "building", "light_only", 0.0),
    ]
    masks = np.stack([m_sky, m_cloud, m_road, m_sw, m_light])
    s_map, _ = build_strength_map(caps, regions, masks, "B", light_boundary=0.5, gamma=1.0)

    assert np.all(s_map[caps != INPAINT] == 0.0)
    assert np.allclose(s_map[0, 35], 0.80)
    # Overlap takes conservative minimum (0.40 < 0.80)
    assert np.allclose(s_map[15, 35], 0.40)
    assert np.allclose(s_map[15, 50], 0.35)
    assert np.allclose(s_map[15, 57], 0.0)


def test_differential_schedule_exact_step_counts():
    grid = np.array([[0.80, 0.35, 0.30, 0.0]], dtype=np.float32)
    active_total, start_idx, thresholds = differential_schedule_steps(grid, total_steps=50)
    assert (active_total, start_idx) == (40, 10)
    counts = np.zeros_like(grid, dtype=np.int32)
    for tau in thresholds:
        counts += (grid >= tau - 1e-6).astype(np.int32)
    assert counts.tolist() == [[40, 17, 15, 0]]


def test_spatial_smoothing_bridges_xai_sky_tiles_without_crossing_keep_or_road():
    h, w = 60, 90
    caps = np.full((h, w), INPAINT, dtype=np.uint8)
    caps[:, 44:46] = KEEP          # thin 2px Keep pole separating left and right sky halves
    caps[40:, :] = INPAINT         # bottom is road (different semantic object!)
    caps[:20, :15] = LIGHT         # Light-only patch

    m_sky_tl = np.zeros((h, w), dtype=bool); m_sky_tl[:40, :30] = True
    m_sky_tm = np.zeros((h, w), dtype=bool); m_sky_tm[:40, 30:44] = True
    m_sky_tr = np.zeros((h, w), dtype=bool); m_sky_tr[:40, 46:90] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[40:, :] = True
    m_light = np.zeros((h, w), dtype=bool); m_light[:20, :15] = True

    def mk(rid, pid, lbl, tile, perm, u):
        return {"region_id": rid, "parent_region_id": pid, "semantic_label": lbl, "tile": tile,
                "permissions": {"A": {"B3": perm}}, "B3": {"u": u}}

    regions = [
        mk("s:0:0", "s", "sky", [0, 0], "inpaint", 0.0),   # 0.80
        mk("s:0:1", "s", "sky", [0, 1], "inpaint", 0.25),  # 0.40 (adjacent to s:0:0 at x=30)
        mk("s:0:2", "s", "sky", [0, 2], "inpaint", 0.40),  # 0.16 (isolated behind 2px Keep pole!)
        mk("rd", "rd", "road", None, "inpaint", 0.0),      # 0.35
        mk("lg", "lg", "building", None, "light_only", 0.0),
    ]
    masks = np.stack([m_sky_tl, m_sky_tm, m_sky_tr, m_road, m_light])
    s_raw, _ = build_strength_map(caps, regions, masks, "A")
    s_smooth = smooth_strength_map(s_raw, caps, regions, masks, "A", sky_steps=120, road_steps=40)

    # Smooth transition across x=30 (between s:0:0=0.80 and s:0:1=0.40)
    assert s_smooth[30, 29] < 0.80 and s_smooth[30, 30] > 0.40
    assert abs(float(s_smooth[30, 29]) - float(s_smooth[30, 30])) < 0.10
    # Zero leakage across the 2px Keep pole (x=44..46): right sky stays strictly 0.16!
    assert np.allclose(s_smooth[:40, 46:], 0.16, atol=1e-6)
    # Zero leakage into Keep, Light-only, or Road (road stays strictly 0.35!)
    assert np.all(s_smooth[caps != INPAINT] == 0.0)
    assert np.allclose(s_smooth[40:, :44], 0.35, atol=1e-6)
    assert np.allclose(s_smooth[40:, 46:], 0.35, atol=1e-6)


def test_light_aware_composite_feathers_rl_to_ratio_l_and_preserves_keep():
    cfg = load_config(Path("configs/base.json")).scientific
    h, w = 90, 120  # 3x3 cuts at y=30,60 and x=40,80
    # Base T = 160 everywhere; proposal = dark (0.20) everywhere so L gets ratio = 0.80 (lower clamp)
    base = np.full((h, w, 3), 160, dtype=np.uint8)
    proposal = np.full((h, w, 3), 0.20, dtype=np.float32)

    m_t00 = np.zeros((h, w), dtype=bool); m_t00[5:60, 5:40] = True     # LIGHT (ratio 0.80)
    m_t01 = np.zeros((h, w), dtype=bool); m_t01[5:60, 40:80] = True    # INPAINT
    m_t02 = np.zeros((h, w), dtype=bool); m_t02[5:60, 80:115] = True   # KEEP (equals T=160)

    regions = [
        {"region_id": "sky:0:0", "parent_region_id": "sky", "tile": [0, 0]},
        {"region_id": "sky:0:1", "parent_region_id": "sky", "tile": [0, 1]},
        {"region_id": "sky:0:2", "parent_region_id": "sky", "tile": [0, 2]},
    ]
    masks = np.stack([m_t00, m_t01, m_t02])
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[m_t00] = LIGHT
    caps[m_t01] = INPAINT
    caps[m_t02] = KEEP
    owners = np.where(caps == LIGHT, 0, -1)

    out = light_aware_composite(base, proposal, caps, owners, cfg,
                                regions=regions, masks=masks, grid_feather_radius=24)

    # Keep pixel error strictly 0
    assert np.array_equal(out[caps == KEEP], base[caps == KEEP])
    # Expected illumination-adjusted L byte (ratio=0.80 on linear(160/255))
    expected_l_byte = int(rgb_bytes(linear(np.array([160 / 255.0], dtype=np.float32)) * 0.80)[0])
    # At R-L cut (x=39 in L and x=40 in R): BOTH meet smoothly at expected_l_byte (NO dip back up to 160!)
    assert abs(int(out[30, 39, 0]) - expected_l_byte) <= 1
    assert abs(int(out[30, 40, 0]) - expected_l_byte) <= 1
    assert int(out[30, 40, 0]) < 150  # distinctly darker than raw T=160!
    # At R-K cut (x=79 in R touching x=80 in K): feathers toward raw T=160!
    assert abs(int(out[30, 79, 0]) - 160) <= 1
    assert int(out[30, 75, 0]) > int(out[30, 44, 0])  # R-K side brighter (toward 160) than R-L side (toward ~144)


def test_round3_gallery_rejects_non_native_and_renders_strength_rgb(tmp_path):
    import importlib.util
    import json
    import pytest
    from PIL import Image

    spec = importlib.util.spec_from_file_location(
        "refinement_round3_gallery", Path("scripts/refinement_round3_gallery.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Strength RGB rendering distinguishes Keep, Light-only, and Inpaint without error
    caps = np.array([[KEEP, LIGHT, INPAINT]], dtype=np.uint8)
    s_map = np.array([[0.0, 0.0, 0.80]], dtype=np.float32)
    vis = mod.render_strength_rgb(s_map, caps)
    assert vis.shape == (1, 3, 3)
    assert not np.array_equal(vis[0, 0], vis[0, 1])
    assert int(vis[0, 2].max()) > 200

    # Reject non-native top panel in highlight composer (never upscale!)
    small = np.zeros((331, 768, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Refusing non-native"):
        mod._compose_highlight("t", "s", [("bad", small)])

    # Reject non-native JPEG in publish_local
    bad_jpg = tmp_path / "native" / "A01" / "Original.jpg"
    bad_jpg.parent.mkdir(parents=True)
    Image.new("RGB", (640, 276), "#000000").save(bad_jpg, format="JPEG")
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
