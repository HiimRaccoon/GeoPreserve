"""Unit & contract tests for experimental Phase 5 Round 11.3:
Decoupled fusion parity, conservative missing-evidence safety, attainable post-CC coverage matching,
general road paint/nav guard, mutually exclusive 6-stratum 480-pt blinded sampling, and exact HT Leak_precision/Leak_recall.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    aggregate_dense_scores_to_taxonomy,
    fuse_h2_with_dense_fallback,
    load_round11_2_config,
)
from geocera.experimental.round11_3 import (
    apply_conservative_missing_evidence_policy,
    build_road_paint_nav_guard,
    compute_ht_leak_metrics,
    find_attainable_coverage_matched_tau_add,
    fuse_stage1_with_dense_decoupled,
    load_round11_3_config,
    sample_mutually_exclusive_blinded_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


REPO = Path(__file__).resolve().parents[2]


def _cfg():
    return load_round11_3_config(REPO / "configs" / "round11_3_experimental.json")


def _ev_cfg():
    return {"grid": 3, "large_fraction": 0.25, "tiny_fraction": 0.0025}


def test_round11_3_config_structure_and_ade_taxonomy():
    cfg = _cfg()
    assert cfg["main_variants"] == ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    assert len(cfg["taxonomy_mappings"]["ade20k_150"]) == 150
    assert cfg["blinded_visual_audit"]["points_per_slot"] == 12
    assert cfg["blinded_visual_audit"]["total_points"] == 480
    assert len(cfg["blinded_visual_audit"]["mutually_exclusive_priority_strata"]) == 6


def test_decoupled_fusion_bit_exact_parity_with_round11_2_and_tau_monotonicity():
    cfg = _cfg()
    r11_2_cfg = load_round11_2_config(REPO / "configs" / "round11_2_experimental.json")
    h, w = 120, 160
    ug = np.zeros((h, w), dtype=bool)
    ug[:10, :20] = True
    prot = np.zeros((h, w), dtype=bool)
    s1_m = np.zeros((1, h, w), dtype=bool)
    s1_m[0, 10:40, 20:140] = True  # Stage 1 sky
    s1_rows = [{
        "region_id": "r0000", "tier": "T3", "semantic_label": "sky",
        "box_xyxy": [20, 10, 140, 40], "detector_score": 0.8,
        "empty_mask_action": "none", "mask_pixels": int(s1_m[0].sum()),
    }]

    # Build synthetic dense scores (building 0.80 on left unseg, protected 0.60 on right unseg + part of sky)
    b_idx = {b: i for i, b in enumerate(GEOCERA_DENSE_BUCKETS)}
    mpred = np.full((h, w), b_idx["unknown_keep"], dtype=np.uint8)
    mconf = np.full((h, w), 0.50, dtype=np.float32)
    mpred[50:110, 10:80] = b_idx["building"]
    mconf[50:110, 10:80] = 0.80
    mpred[50:110, 90:140] = b_idx["protected"]
    mconf[50:110, 90:140] = 0.60
    dagg = {"mapped_pred": mpred, "mapped_p_max": mconf}

    ref = fuse_h2_with_dense_fallback(
        "H5", s1_rows, s1_m, prot, ug, dagg, 0.70, r11_2_cfg["dense_fusion"], _ev_cfg(),
    )
    new = fuse_stage1_with_dense_decoupled(
        "S5", s1_rows, s1_m, prot, ug, dagg,
        tau_add=0.70, tau_guard=0.70, fusion_cfg=cfg["dense_fusion"], evidence_cfg=_ev_cfg(),
        region_id_prefix="h5",
    )
    assert np.array_equal(ref["m_add_accepted"], new["m_add_accepted"])
    assert np.array_equal(ref["m_guard"], new["m_guard"])
    assert np.array_equal(ref["protected_union"], new["protected_union"])
    assert [r["region_id"] for r in ref["s2_rows"]] == [r["region_id"] for r in new["s2_rows"]]

    # Decoupled tau_guard=0.50 catches the 0.60 protected region WITHOUT touching M_add!
    low_guard = fuse_stage1_with_dense_decoupled(
        "S5_tg50", s1_rows, s1_m, prot, ug, dagg,
        tau_add=0.70, tau_guard=0.50, fusion_cfg=cfg["dense_fusion"], evidence_cfg=_ev_cfg(),
    )
    assert low_guard["m_guard"].sum() == 60 * 50
    assert np.array_equal(low_guard["m_add_accepted"], new["m_add_accepted"])


def test_conservative_missing_evidence_locks_only_dense_missing_u():
    h, w = 100, 100
    prot = np.zeros((h, w), dtype=bool)
    m_s1 = np.zeros((h, w), dtype=bool); m_s1[0:10, 0:10] = True
    m_d_valid = np.zeros((h, w), dtype=bool); m_d_valid[20:60, 20:60] = True
    m_d_small = np.zeros((h, w), dtype=bool); m_d_small[80:85, 80:85] = True

    scored = [
        {"region_id": "r0000", "parent_region_id": "r0000", "too_small": True,
         "B3": {"u": None}, "permissions": {"A": {"B3": "light_only"}}},
        {"region_id": "d_s3_building_000", "parent_region_id": "d_s3_building_000", "too_small": False,
         "B3": {"u": 0.25}, "permissions": {"A": {"B3": "light_only"}}},
        {"region_id": "d_s3_building_001", "parent_region_id": "d_s3_building_001", "too_small": True,
         "B3": {"u": None}, "permissions": {"A": {"B3": "light_only"}}},
    ]
    out = apply_conservative_missing_evidence_policy(scored, np.stack([m_s1, m_d_valid, m_d_small]), prot, "A")
    caps = out["caps_b3_cons"]
    # Stage 1 small region stays light_only; valid dense region stays light_only; tiny dense region becomes KEEP!
    assert (caps[m_s1] == CAP_LIGHT).all()
    assert (caps[m_d_valid] == CAP_LIGHT).all()
    assert (caps[m_d_small] == KEEP).all()
    assert out["n_locked_regions"] == 1
    assert out["locked_px"] == 25


def test_attainable_post_cc_coverage_matched_binary_search():
    h, w = 100, 120
    b_idx = {b: i for i, b in enumerate(GEOCERA_DENSE_BUCKETS)}
    mpred = np.full((h, w), b_idx["building"], dtype=np.uint8)
    # Create linear confidence ramp across 12,000 pixels
    mconf = np.linspace(0.20, 0.99, h * w, dtype=np.float32).reshape(h, w)
    u_unseg = np.ones((h, w), dtype=bool)
    p_ex = np.zeros((h, w), dtype=bool)
    res = find_attainable_coverage_matched_tau_add(
        {"mapped_pred": mpred, "mapped_p_max": mconf}, u_unseg, p_ex,
        target_accepted_px=5000, min_cc_px=64, tau_guard=0.70, steps=24,
    )
    assert abs(res["realized_px"] - 5000) <= 5
    assert abs(res["residual_rel"]) < 0.002


def test_road_paint_nav_guard_detects_white_chevron_and_colored_stripe_not_asphalt():
    cfg = _cfg()["ablations"]["E_geographic_protection_guard"]["road_paint_nav_guard"]
    h, w = 120, 160
    rgb = np.full((h, w, 3), 75, dtype=np.uint8)  # neutral dark asphalt
    # Bright white StreetView chevron (10x20)
    rgb[80:86, 60:80] = 245
    # Saturated teal/yellow track border (6x30)
    rgb[95:101, 100:130] = (30, 170, 160)
    road_m = np.zeros((h, w), dtype=bool)
    road_m[40:115, 10:150] = True

    out = build_road_paint_nav_guard(rgb, road_m, cfg)
    assert out["nav_white_mask"][82, 70]
    assert out["colored_paint_mask"][97, 115]
    assert not out["combined_guard"][55, 40]  # normal asphalt untouched!


def test_mutually_exclusive_6_stratum_sampler_and_ht_leak_metrics():
    cfg = _cfg()["blinded_visual_audit"]
    h, w = 100, 120
    ug = np.zeros((h, w), dtype=bool); ug[:10, :] = True
    non_ui_px = int((~ug).sum())
    s1 = np.zeros((h, w), dtype=bool); s1[20:30, 10:30] = True
    s2 = np.zeros((h, w), dtype=bool); s2[25:45, 20:50] = True  # intentionally overlaps s1!
    s3 = np.zeros((h, w), dtype=bool); s3[50:60, 10:30] = True
    s4 = np.zeros((h, w), dtype=bool); s4[60:80, 10:40] = True
    s5 = np.zeros((h, w), dtype=bool); s5[20:90, 50:110] = True

    pts = sample_mutually_exclusive_blinded_points(
        "A01", "src1", ug, s1, s2, s3, s4, s5, cfg, root_seed=42,
    )
    assert len(pts) == 12
    # Exact HT partition: sum of point weights across all 12 points MUST equal |~U_guard|!
    assert abs(sum(p["point_pixel_weight"] for p in pts) - non_ui_px) < 1e-6
    # Deterministic reproducibility
    pts2 = sample_mutually_exclusive_blinded_points(
        "A01", "src1", ug, s1, s2, s3, s4, s5, cfg, root_seed=42,
    )
    assert pts == pts2

    # Verify exact HT Leak_precision & Leak_recall split by K->L and K->R!
    meta = [
        {"sample_id": "A01", "point_index": 1, "point_pixel_weight": 100.0, "base": "keep", "var": "inpaint"},
        {"sample_id": "A01", "point_index": 2, "point_pixel_weight": 300.0, "base": "keep", "var": "light_only"},
        {"sample_id": "A01", "point_index": 3, "point_pixel_weight": 600.0, "base": "keep", "var": "light_only"},
        {"sample_id": "A01", "point_index": 4, "point_pixel_weight": 400.0, "base": "keep", "var": "keep"},
    ]
    ann = {
        ("A01", 1): {"category": "sign_text_marking_geo"},  # leaked to R (w=100)
        ("A01", 2): {"category": "vehicle_person"},         # leaked to L (w=300)
        ("A01", 3): {"category": "building_house_storefront"},  # true editable L (w=600)
        ("A01", 4): {"category": "vehicle_person"},         # protected sensitive (w=400)
    }
    res = compute_ht_leak_metrics(meta, ann, "var", "base")
    # Opened = 100 + 300 + 600 = 1000; sens opened = 100 + 300 = 400 -> precision = 0.40
    # Total sensitive = 100 + 300 + 400 = 800 -> recall = 400 / 800 = 0.50 (R recall = 100/800 = 0.125, L recall = 300/800 = 0.375)
    assert abs(res["leak_precision_all"] - 0.40) < 1e-9
    assert abs(res["leak_precision_R"] - 1.00) < 1e-9
    assert abs(res["leak_precision_L"] - (300.0 / 900.0)) < 1e-9
    assert abs(res["leak_recall_all_vs_all_sens"] - 0.50) < 1e-9
    assert abs(res["leak_recall_R_vs_all_sens"] - 0.125) < 1e-9
    assert abs(res["leak_recall_L_vs_all_sens"] - 0.375) < 1e-9
