"""Unit tests for experimental Phase 5 Round 11.8 Independent Generalization Validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.experimental.round11_8 import (
    R11_8_ALL_VARIANTS,
    R11_8_MANDATORY_VARIANTS,
    analyze_r11_8_xai_pair,
    clopper_pearson_upper_95,
    compute_ht_ess_and_loso,
    compute_r11_8_denominators,
    compute_r11_8_fragmentation,
    compute_semantic_coverage_row,
    country_clustered_paired_bootstrap,
    load_round11_8_config,
    sample_r11_8_blinded_audit_points,
    select_r11_8_components,
    verify_frozen_checksums,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_frozen_config_and_checksums_integrity() -> None:
    cfg = load_round11_8_config(REPO_ROOT / "configs" / "round11_8_validation.json")
    assert cfg["validation_round"] is True
    assert cfg["tuning_prohibited"] is True
    assert cfg["frozen_candidate_source"]["variant_id"] == "I6"
    assert cfg["frozen_candidate_source"]["ocr_enabled"] is False
    assert cfg["frozen_candidate_source"]["stage3_generation_enabled"] is False
    assert tuple(cfg["mandatory_variants"]) == R11_8_MANDATORY_VARIANTS

    chk = verify_frozen_checksums(
        REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "preregistration" / "frozen-config-checksums.json",
        REPO_ROOT,
    )
    assert chk["all_verified"], f"Frozen config/code checksum mismatch: {chk['mismatches']}"
    assert chk["n_verified"] >= 10


def test_common_denominators_and_zero_road_is_na() -> None:
    h, w = 40, 60
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[10:20, 10:30] = CAP_LIGHT
    caps[20:30, 10:30] = INPAINT
    u0 = np.zeros((h, w), dtype=bool)
    u0[:5, :] = True
    u_union = u0.copy()
    u_union[5:10, :] = True

    zero_road = np.zeros((h, w), dtype=bool)
    sky = np.zeros((h, w), dtype=bool)
    sky[10:30, 10:30] = True
    den = compute_r11_8_denominators(caps, u0, u_union, zero_road, zero_road, sky)
    assert den["road_ref_px"] == 0
    assert den["road_editable_frac"] == ""
    assert den["sidewalk_editable_frac"] == ""
    assert den["sky_editable_frac"] == 1.0
    assert den["E_u_union_frac"] > den["E_u0_frac"] > den["E_full_frac"]


def test_road_fragmentation_five_size_bins_and_zero_road() -> None:
    h, w = 80, 120
    road = np.zeros((h, w), dtype=bool)
    u0 = np.zeros((h, w), dtype=bool)
    caps = np.full((h, w), CAP_LIGHT, dtype=np.uint8)
    mk = np.zeros((h, w), dtype=bool)

    fr0 = compute_r11_8_fragmentation(road, caps, mk, u0)
    assert fr0["road_px"] == 0
    assert fr0["cc_per_mp_road"] == ""

    road[20:75, 10:110] = True
    # Add 3 distinct Keep components in different size bins: 16px (bin1), 64px (bin2), 300px (bin3)
    caps[22:26, 12:16] = KEEP
    caps[22:30, 30:38] = KEEP
    caps[35:50, 20:40] = KEEP
    mk[22:26, 12:16] = True
    fr = compute_r11_8_fragmentation(road, caps, mk, u0)
    assert fr["road_keep_cc"] == 3
    assert fr["cc_bin_1_25"] == 1
    assert fr["cc_bin_26_100"] == 1
    assert fr["cc_bin_101_500"] == 1
    assert fr["cc_bin_501_2500"] == 0
    assert fr["marking_cc_in_road"] == 1
    assert fr["cc_per_mp_road"] > 0


def test_semantic_coverage_accounting() -> None:
    h, w = 20, 30
    u0 = np.zeros((h, w), dtype=bool)
    m_sky = np.zeros((h, w), dtype=bool); m_sky[:8, :] = True
    m_bld = np.zeros((h, w), dtype=bool); m_bld[8:16, :15] = True
    prot = np.zeros((h, w), dtype=bool); prot[16:, :5] = True
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[8:16, :15] = CAP_LIGHT
    rows = [{"semantic_label": "sky"}, {"semantic_label": "building"}]
    out = compute_semantic_coverage_row("V-A01", "I6", rows, [m_sky, m_bld], prot, u0, caps)
    assert out["n_semantic_regions"] == 2
    assert abs(out["cov_sky_frac"] - 0.4) < 1e-4
    assert abs(out["building_light_frac"] - 1.0) < 1e-4
    assert abs(out["segmented_frac"] + out["unsegmented_frac"] - 1.0) < 1e-4


def test_xai_pair_analyzer_detects_tiny_merge_low_tau_and_flip() -> None:
    h, w = 30, 30
    ma0 = np.zeros((h, w), dtype=bool); ma0[2:14, 2:14] = True
    ma1 = np.zeros((h, w), dtype=bool); ma1[14:16, 2:6] = True  # tiny 8px region
    mb0 = ma0 | ma1  # merged in B!
    fused_a = {
        "s2_rows": [
            {"region_id": "r0", "semantic_label": "road", "too_small": False},
            {"region_id": "r1", "semantic_label": "road", "too_small": True},
        ],
        "s2_masks": [ma0, ma1],
    }
    fused_b = {
        "s2_rows": [{"region_id": "r0b", "semantic_label": "road", "too_small": False}],
        "s2_masks": [mb0],
    }
    res_a = {
        "scored_rows_cons": [
            {"B3": {"u": 1.15, "raw_importance": 0.05, "tau": 0.02, "n_controls": 32}, "permissions": {"A": {"B3": "keep"}}},
            {"B3": {"u": None}, "permissions": {"A": {"B3": "keep"}}},
        ]
    }
    res_b = {
        "scored_rows_cons": [
            {"B3": {"u": 0.42, "raw_importance": -0.01, "tau": 0.002, "n_controls": 32}, "permissions": {"A": {"B3": "light_only"}}},
        ]
    }
    diag = analyze_r11_8_xai_pair(
        "V-A01", "I0_to_I6", "A",
        fused_a, res_a, {0: {"offsets": [(1, 0)]}},
        fused_b, res_b, {0: {"offsets": [(2, 0)]}},
    )
    assert len(diag["threshold_crossings"]) == 1
    assert len(diag["high_sensitivity"]) == 1
    assert len(diag["tiny_merges"]) == 1
    assert len(diag["low_tau"]) == 1
    assert len(diag["neg_imp"]) == 1


def test_blinded_sampling_disjoint_20pts_and_ht_ess_loso() -> None:
    h, w = 80, 120
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    u0 = np.zeros((h, w), dtype=bool); u0[:4, :] = True
    u_nav = np.zeros((h, w), dtype=bool); u_nav[60:66, 55:65] = True
    p_imm = np.zeros((h, w), dtype=bool); p_imm[10:20, 10:20] = True
    rd = np.zeros((h, w), dtype=bool); rd[45:78, :] = True
    sw = np.zeros((h, w), dtype=bool); sw[40:45, :] = True
    sky = np.zeros((h, w), dtype=bool); sky[4:25, :] = True
    bld = np.zeros((h, w), dtype=bool); bld[25:40, :60] = True
    veg = np.zeros((h, w), dtype=bool); veg[25:40, 60:] = True
    veh = p_imm.copy()
    mk0 = np.zeros((h, w), dtype=bool); mk0[50:65, 20:50] = True
    mk1 = np.zeros((h, w), dtype=bool); mk1[50:58, 20:40] = True
    wf = np.zeros((h, w), dtype=bool); wf[58:62, 20:30] = True
    mk6 = mk1 | wf
    thin = np.zeros((h, w), dtype=bool); thin[8:11, 30:90] = True
    caps_b = np.full((h, w), KEEP, dtype=np.uint8)
    caps_i0 = np.full((h, w), CAP_LIGHT, dtype=np.uint8); caps_i0[mk0 | p_imm | u0] = KEEP
    caps_i1 = np.full((h, w), CAP_LIGHT, dtype=np.uint8); caps_i1[mk1 | p_imm | u0] = KEEP
    caps_i6 = np.full((h, w), CAP_LIGHT, dtype=np.uint8); caps_i6[mk6 | p_imm | u0 | u_nav | thin] = KEEP

    pts1 = sample_r11_8_blinded_audit_points("V-A01", rgb, u0, u_nav, p_imm, rd, sw, sky, bld, veg, veh, mk0, mk1, mk6, wf, thin, caps_b, caps_i0, caps_i1, caps_i6)
    pts2 = sample_r11_8_blinded_audit_points("V-A01", rgb, u0, u_nav, p_imm, rd, sw, sky, bld, veg, veh, mk0, mk1, mk6, wf, thin, caps_b, caps_i0, caps_i1, caps_i6)
    assert pts1 == pts2  # 100% deterministic!
    assert len(pts1) == 20
    assert sum(1 for p in pts1 if p["audit_set"] == "probability_stratified") == 15
    assert sum(1 for p in pts1 if p["audit_set"] == "targeted_failure") == 5
    # Strictly disjoint pixel coordinates across Set A and Set B!
    assert len({(p["x"], p["y"]) for p in pts1}) == 20
    # Zero U0 leakage!
    assert all(not u0[p["y"], p["x"]] for p in pts1)

    # Test HT-ratio + ESS + LOSO
    for i, p in enumerate(pts1):
        p["fine_label"] = "TRUE_WHITE_MARKING" if (i % 3 == 0) else "ASPHALT"
    set_a = [p for p in pts1 if p["audit_set"] == "probability_stratified"]
    ht = compute_ht_ess_and_loso(set_a, "I6_cap", {"TRUE_WHITE_MARKING"}, {"ASPHALT"}, weighted=True)
    assert ht["pos_ess"] >= 1.0
    assert 0.0 <= float(ht["recall"]) <= 1.0

    # Test component selection
    comps = select_r11_8_components("V-A01", "A", mk1, wf, thin, u_nav, mk0 & (~mk6), target_per_slot=3)
    assert 1 <= len(comps) <= 3


def test_clopper_pearson_and_country_clustered_bootstrap() -> None:
    u95 = clopper_pearson_upper_95(0, 160)
    assert 0.017 < u95 < 0.020  # Rule-of-three ~ 3/160 = 0.01875
    deltas = np.array([0.10, 0.12, 0.08, 0.15, 0.09, 0.11], dtype=np.float64)
    countries = ["A", "A", "B", "B", "C", "D"]
    lo, hi = country_clustered_paired_bootstrap(deltas, countries, n_boot=500, seed=42)
    assert math.isfinite(lo) and math.isfinite(hi) and lo <= float(deltas.mean()) <= hi
