"""Unit tests for experimental Phase 5 Round 5 (Weather Intensity Calibration & Light-only Diagnostics)."""

import json
from pathlib import Path

import numpy as np
import pytest

from geocera.artifacts import canonical_bytes, digest
from geocera.experimental.round3 import light_aware_composite
from geocera.experimental.round4 import build_smoothed_strength_map_r4
from geocera.experimental.round5 import (
    R5_BASE_VARIANTS,
    R5_BASELINE_BY_COND,
    build_smoothed_strength_map_r5,
    counterfactual_composite_h1,
    diagnose_light_only,
    make_r5_spec,
    r5_diffusion_config,
    r5_proposal_key,
    region_strength_r5,
    road_strength_diagnostics,
)
from geocera.generation.color import reference
from geocera.generation.policy import INPAINT, KEEP, LIGHT, light_owners


def _base_scientific():
    return json.loads(Path("configs/base.json").read_text(encoding="utf-8"))["scientific"]


def _synthetic_scene():
    """Small 32x64 synthetic scene with Keep, Light (building & tree), Sky R, Road R, Sidewalk R, and UI."""
    h, w = 32, 64
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[:, :12] = KEEP
    caps[:, 12:28] = LIGHT     # building (12:20), tree (20:28)
    caps[:16, 28:48] = INPAINT  # sky
    caps[16:, 28:48] = INPAINT  # road (tiled parent across grid cut)
    caps[:, 48:60] = INPAINT    # sidewalk
    caps[:, 60:] = KEEP         # UI strip

    ui = np.zeros((h, w), dtype=bool)
    ui[:, 60:] = True

    m_bld = np.zeros((h, w), dtype=bool); m_bld[:, 12:20] = True
    m_tree = np.zeros((h, w), dtype=bool); m_tree[:, 20:28] = True
    m_sky = np.zeros((h, w), dtype=bool); m_sky[:16, 28:48] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[16:, 28:48] = True
    m_sw = np.zeros((h, w), dtype=bool); m_sw[:, 48:60] = True

    def mk(rid, lbl, perm, u, score=0.9, tile=None):
        return {
            "region_id": rid, "parent_region_id": rid, "semantic_label": lbl,
            "tile": tile, "detector_score": score,
            "permissions": {"B": {"B3": perm}, "D": {"B3": perm}},
            "B3": {"u": u},
        }

    regions = [
        mk("r_bld", "building", "light_only", 0.70, score=0.95),
        mk("r_tree", "tree", "light_only", 0.65, score=0.90),
        mk("r_sky", "sky", "inpaint", 0.25, score=0.88),
        mk("r_road", "road", "inpaint", 0.15, score=0.92),
        mk("r_sw", "sidewalk", "inpaint", 0.10, score=0.85),
    ]
    masks = np.stack([m_bld, m_tree, m_sky, m_road, m_sw])
    rng = np.random.default_rng(42)
    origin = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    origin[ui] = 128
    return origin, caps, regions, masks, ui


def test_r50_parity_with_r42_strength_and_config():
    sci = _base_scientific()
    origin, caps, regions, masks, ui = _synthetic_scene()

    for cond in ("B", "D"):
        spec50 = make_r5_spec("R5.0")
        assert spec50["road_max"][cond] == pytest.approx(0.35)
        assert spec50["cfg"][cond] == pytest.approx(R5_BASELINE_BY_COND[cond]["cfg"])

        cfg50 = r5_diffusion_config(sci, cond, cfg_value=spec50["cfg"][cond])
        assert cfg50["diffusion"]["conditions"][cond]["cfg"] == pytest.approx(R5_BASELINE_BY_COND[cond]["cfg"])
        assert type(cfg50["diffusion"]["conditions"][cond]["cfg"]) is type(sci["diffusion"]["conditions"][cond]["cfg"])
        assert cfg50["diffusion"]["conditions"][cond]["depth_scale"] == pytest.approx(R5_BASELINE_BY_COND[cond]["depth_scale"])
        assert cfg50["diffusion"]["conditions"][cond]["gain"] == pytest.approx(R5_BASELINE_BY_COND[cond]["gain"])

        s42_raw, s42_sm, _ = build_smoothed_strength_map_r4("R4.2", caps, regions, masks, cond)
        s50_raw, s50_sm, _ = build_smoothed_strength_map_r5(caps, regions, masks, cond, road_max=0.35)
        assert np.array_equal(s50_raw, s42_raw)
        assert np.array_equal(s50_sm, s42_sm)


def test_r5_only_target_hyperparameter_changes_and_cache_isolation():
    sci = _base_scientific()
    origin, caps, regions, masks, ui = _synthetic_scene()

    # CFG-only (R5.3, R5.4) keeps exact R5.0 strength map, but produces distinct proposal_key
    _, s50, _ = build_smoothed_strength_map_r5(caps, regions, masks, "B", road_max=0.35)
    s50_hash = digest(s50.astype(np.float32).tobytes())

    cfg50 = r5_diffusion_config(sci, "B", cfg_value=7.0)
    cfg53 = r5_diffusion_config(sci, "B", cfg_value=8.0)
    cfg54 = r5_diffusion_config(sci, "B", cfg_value=9.0)

    k50 = r5_proposal_key(cfg50["diffusion"], "mhash", "dhash", 123, "B", 0.68, "bhash", s50_hash)
    k53 = r5_proposal_key(cfg53["diffusion"], "mhash", "dhash", 123, "B", 0.68, "bhash", s50_hash)
    k54 = r5_proposal_key(cfg54["diffusion"], "mhash", "dhash", 123, "B", 0.68, "bhash", s50_hash)
    assert len({k50, k53, k54}) == 3  # CFG change MUST invalidate proposal cache

    # Road-only (R5.1, R5.2) keeps exact CFG, sky/cloud and sidewalk strengths, only increases road strength
    _, s51, _ = build_smoothed_strength_map_r5(caps, regions, masks, "B", road_max=0.45)
    _, s52, _ = build_smoothed_strength_map_r5(caps, regions, masks, "B", road_max=0.55)
    assert np.array_equal(s51[masks[2]], s50[masks[2]])  # sky untouched
    assert np.array_equal(s52[masks[2]], s50[masks[2]])  # sky untouched
    assert np.array_equal(s51[masks[4]], s50[masks[4]])  # sidewalk untouched
    assert np.array_equal(s52[masks[4]], s50[masks[4]])  # sidewalk untouched
    assert np.all(s51[caps != INPAINT] == 0.0)
    assert np.all(s52[caps != INPAINT] == 0.0)
    assert s50[masks[3]].mean() < s51[masks[3]].mean() < s52[masks[3]].mean()

    k51 = r5_proposal_key(cfg50["diffusion"], "mhash", "dhash", 123, "B", 0.68, "bhash", digest(s51.tobytes()))
    assert k51 != k50

    # Slot WITHOUT road inpaint keeps exact same S hash across R5.0/R5.1/R5.2 -> safe cache reuse
    caps_no_road = caps.copy()
    caps_no_road[masks[3]] = LIGHT
    regions_no_road = [
        {**r, "permissions": {"B": {"B3": "light_only" if r["semantic_label"] == "road" else r["permissions"]["B"]["B3"]}}}
        for r in regions
    ]
    _, s_nr_50, _ = build_smoothed_strength_map_r5(caps_no_road, regions_no_road, masks, "B", road_max=0.35)
    _, s_nr_52, _ = build_smoothed_strength_map_r5(caps_no_road, regions_no_road, masks, "B", road_max=0.55)
    assert np.array_equal(s_nr_50, s_nr_52)


def test_r5_road_strength_xai_modulation_and_diagnostics():
    # u_norm = clip(u / 0.5, 0, 1); s_road = road_max * (1 - u_norm)
    assert region_strength_r5("road", 0.0, road_max=0.45) == (0.0, pytest.approx(0.45))
    assert region_strength_r5("road", 0.25, road_max=0.45) == (0.5, pytest.approx(0.225))
    assert region_strength_r5("road", 0.50, road_max=0.55) == (1.0, pytest.approx(0.0))
    assert region_strength_r5("road", None, road_max=0.55) == (1.0, 0.0)
    assert region_strength_r5("road", float("nan"), road_max=0.55) == (1.0, 0.0)

    origin, caps, regions, masks, ui = _synthetic_scene()
    s50_raw, s50_sm, _ = build_smoothed_strength_map_r5(caps, regions, masks, "B", road_max=0.35)
    s52_raw, s52_sm, _ = build_smoothed_strength_map_r5(caps, regions, masks, "B", road_max=0.55)
    diag = road_strength_diagnostics(s52_raw, s52_sm, s50_sm, caps, regions, masks, "B", masks[3], total_steps=50)
    assert diag["has_road_inpaint"] is True
    assert diag["strength_changed_vs_r50"] is True
    assert diag["road_inpaint_pixels"] == int(masks[3].sum())
    assert diag["smooth"]["mean"] == pytest.approx(0.55 * (1.0 - 0.15 / 0.5), abs=1e-4)
    assert diag["by_xai_bin"]["u_0_to_015"]["pixels"] == int(masks[3].sum())


def test_light_only_diagnostics_and_counterfactual_h1_invariants():
    sci = _base_scientific()
    origin, caps, regions, masks, ui = _synthetic_scene()
    owners = light_owners(regions, masks, caps, "B3", "B")
    base = reference(origin, 0.68, ui)

    # Case 1: Proposal identical to base in L (simulating Differential Diffusion S_L = 0) -> h_i == 1.0 everywhere
    prop_same = base.astype(np.float32) / 255.0
    final_same = light_aware_composite(base, prop_same, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)
    cf_same = counterfactual_composite_h1(base, prop_same, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)
    assert np.array_equal(final_same, cf_same)
    assert np.array_equal(final_same[caps == KEEP], base[caps == KEEP])
    assert np.array_equal(final_same[ui], origin[ui])

    diag_same, reg_rows_same, _, _, _ = diagnose_light_only(
        origin, base, prop_same, final_same, caps, owners, regions, masks, ui, sci, counterfactual_rgb=cf_same,
    )
    assert diag_same["pixel_weighted"]["ratio_stats"]["clipped"]["mad_from_1"] < 1e-5
    assert diag_same["pixel_weighted"]["rgb_diff_final_vs_T"] == pytest.approx(0.0)
    assert diag_same["counterfactual_h1"]["L_all"]["mean_abs_rgb_diff"] == pytest.approx(0.0)
    assert diag_same["counterfactual_h1"]["K_max_diff"] == 0
    assert diag_same["counterfactual_h1"]["UI_max_diff"] == 0
    assert len(reg_rows_same) == 2  # building & tree

    # Case 2: Proposal darkened by 50% in building L (hitting lower clip 0.80) and brightened by 50% in tree L (hitting 1.20)
    prop_shift = prop_same.copy()
    prop_shift[masks[0]] = np.clip(prop_shift[masks[0]] * 0.5, 0.0, 1.0)
    prop_shift[masks[1]] = np.clip(prop_shift[masks[1]] * 1.5, 0.0, 1.0)
    final_shift = light_aware_composite(base, prop_shift, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)
    cf_shift = counterfactual_composite_h1(base, prop_shift, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)

    # Keep error == 0 and UI preserved
    assert np.array_equal(final_shift[caps == KEEP], base[caps == KEEP])
    assert np.array_equal(cf_shift[caps == KEEP], base[caps == KEEP])
    assert np.array_equal(final_shift[ui], origin[ui])
    assert np.array_equal(cf_shift[ui], origin[ui])

    diag_shift, reg_rows_shift, h_raw, h_clip, _ = diagnose_light_only(
        origin, base, prop_shift, final_shift, caps, owners, regions, masks, ui, sci, counterfactual_rgb=cf_shift,
    )
    assert diag_shift["pixel_weighted"]["ratio_stats"]["raw"]["frac_clipped"] > 0.5
    assert diag_shift["pixel_weighted"]["ratio_stats"]["clipped"]["min"] >= 0.80 - 1e-6
    assert diag_shift["pixel_weighted"]["ratio_stats"]["clipped"]["max"] <= 1.20 + 1e-6
    assert diag_shift["counterfactual_h1"]["L_all"]["mean_abs_rgb_diff"] > 1.0
    assert "building" in diag_shift["by_label"] and "tree" in diag_shift["by_label"]
    # Verify interior vs near-R zones partition L cleanly
    n_near16 = (diag_shift["zones"]["near_r_16px"] or {}).get("pixels", 0)
    n_int16 = (diag_shift["zones"]["interior_gt_16px"] or {}).get("pixels", 0)
    assert n_near16 + n_int16 == diag_shift["light_pixels"]


def test_r5_counterfactual_rl_bridge_spillover_and_r55_spec():
    sci = _base_scientific()
    # Create a 32x48 tiled sky/road parent split across x_cut = 16 where left is L and right is R
    h, w = 32, 48
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[:, 4:16] = LIGHT
    caps[:, 16:40] = INPAINT
    ui = np.zeros((h, w), dtype=bool)
    ui[:, 44:] = True

    m_l = np.zeros((h, w), dtype=bool); m_l[:, 4:16] = True
    m_r = np.zeros((h, w), dtype=bool); m_r[:, 16:40] = True
    regions = [
        {"region_id": "sky#0", "parent_region_id": "sky", "semantic_label": "sky", "tile": 0,
         "detector_score": 0.9, "permissions": {"B": {"B3": "light_only"}}, "B3": {"u": 0.6}},
        {"region_id": "sky#1", "parent_region_id": "sky", "semantic_label": "sky", "tile": 1,
         "detector_score": 0.9, "permissions": {"B": {"B3": "inpaint"}}, "B3": {"u": 0.1}},
    ]
    masks = np.stack([m_l, m_r])
    owners = light_owners(regions, masks, caps, "B3", "B")
    origin = np.full((h, w, 3), 150, dtype=np.uint8)
    origin[ui] = 128
    base = reference(origin, 0.68, ui)
    prop = base.astype(np.float32) / 255.0
    prop[m_l] = np.clip(prop[m_l] * 0.6, 0.0, 1.0)  # strong darkening in L -> h_i hits 0.80

    final = light_aware_composite(base, prop, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)
    cf = counterfactual_composite_h1(base, prop, caps, owners, sci, regions=regions, masks=masks, grid_feather_radius=24)
    diag, _, _, _, _ = diagnose_light_only(origin, base, prop, final, caps, owners, regions, masks, ui, sci, counterfactual_rgb=cf)
    # R-L bridge propagates h_i=0.80 into R -> counterfactual h_i=1 detects spillover into R!
    assert diag["counterfactual_h1"]["L_all"]["mean_abs_rgb_diff"] > 0.5
    assert diag["counterfactual_h1"]["R_spillover"]["mean_abs_rgb_diff"] > 0.1
    assert diag["counterfactual_h1"]["K_max_diff"] == 0
    assert diag["counterfactual_h1"]["UI_max_diff"] == 0

    # R5.5 validation
    with pytest.raises(ValueError, match="R5.5 requires explicit"):
        make_r5_spec("R5.5")
    s55 = make_r5_spec("R5.5", road_max_b=0.45, road_max_d=0.35, cfg_b=8.0, cfg_d=8.5)
    assert s55["road_max"] == {"B": 0.45, "D": 0.35}
    assert s55["cfg"] == {"B": 8.0, "D": 8.5}
