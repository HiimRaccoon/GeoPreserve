"""Unit and regression tests for Round 11.11 Final Stage 1 Ablation (`I6` vs `I6_noWF`)."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round11_11 import (
    analyze_exp_d_direct_and_indirect_impact,
    compose_i6_nowf_caps,
    compute_marking_protection_and_leakage,
    compute_slot_r11_11_metrics,
    compute_transition_matrix_for_group,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def test_compose_i6_nowf_is_strictly_monotonic_from_i1() -> None:
    caps_i1 = np.full((20, 20), INPAINT, dtype=np.uint8)
    caps_i1[:5, :] = KEEP
    caps_i1[5:10, :] = CAP_LIGHT
    u_nav = np.zeros((20, 20), dtype=bool)
    u_nav[15:18, 15:18] = True
    thin_b0 = np.zeros((20, 20), dtype=bool)
    thin_b0[12, 2:12] = True

    caps_nw = compose_i6_nowf_caps(caps_i1, u_nav, thin_b0)
    # Monotonicity: never upgrades KEEP -> LIGHT/INPAINT or LIGHT -> INPAINT!
    assert np.all(caps_nw <= caps_i1)
    assert np.all(caps_nw[u_nav | thin_b0] == KEEP)
    # Pixels outside guards remain bit-exact equal to I1!
    outside = ~(u_nav | thin_b0)
    assert np.array_equal(caps_nw[outside], caps_i1[outside])


def test_analyze_exp_d_direct_vs_indirect_impact_exact() -> None:
    h, w = 20, 20
    non_u0 = np.ones((h, w), dtype=bool)
    wf_new = np.zeros((h, w), dtype=bool)
    wf_new[10:12, 2:10] = True  # 16 px directly added by Exp D

    caps_nw = np.full((h, w), CAP_LIGHT, dtype=np.uint8)
    caps_nw[0:4, 0:4] = INPAINT
    caps_i6 = caps_nw.copy()
    caps_i6[wf_new] = KEEP  # direct L->K (16 px)
    caps_i6[0:2, 0:4] = KEEP  # indirect R->K outside wf_new (8 px)
    caps_i6[18:20, 0:5] = INPAINT  # indirect L->R outside wf_new (10 px)

    m1 = np.zeros((2, h, w), dtype=bool)
    m1[0, 0:10, :] = True
    m1[1, 10:20, :] = True
    r1 = [{"region_id": "reg0", "semantic_label": "sky"}, {"region_id": "reg1", "semantic_label": "road"}]

    m6 = m1.copy()
    m6[1] &= ~wf_new  # road mask shrunk by Exp D -> different SHA!
    r6 = [{"region_id": "reg0", "semantic_label": "sky"}, {"region_id": "reg1", "semantic_label": "road"}]

    res = analyze_exp_d_direct_and_indirect_impact(caps_nw, caps_i6, wf_new, non_u0, r1, m1, r6, m6)
    assert res["wf_new_dilated_px"] == 16
    assert res["direct_changed_px"] == 16
    assert res["direct_L_to_K_px"] == 16
    assert res["indirect_changed_px"] == 18
    assert res["indirect_R_to_K_px"] == 8
    assert res["indirect_L_to_R_px"] == 10
    assert res["n_s2_regions_unchanged"] == 1
    assert res["n_s2_regions_removed_from_i1"] == 1
    assert res["n_s2_regions_added_in_i6"] == 1


def test_slot_metrics_and_marking_leakage_and_transitions() -> None:
    h, w = 20, 20
    u0 = np.zeros((h, w), dtype=bool)
    u0[0:2, 0:2] = True
    non_u0 = ~u0
    sky = np.zeros((h, w), dtype=bool); sky[2:10, :] = True
    road = np.zeros((h, w), dtype=bool); road[10:20, :] = True
    sw = np.zeros((h, w), dtype=bool)
    ot1 = np.zeros((h, w), dtype=bool); ot1[4:6, 4:6] = True
    imm = ot1.copy()
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[sky & (~ot1)] = INPAINT
    caps[road] = CAP_LIGHT
    m = compute_slot_r11_11_metrics(caps, non_u0, sky, road, sw, u0, ot1, imm)
    assert m["all_invariants_pass"] is True
    assert m["road_L_pct"] == pytest.approx(100.0)
    assert m["road_R_pct"] == pytest.approx(0.0)

    pts = [
        {"sample_id": "S1", "eval_label": "TRUE_WHITE_MARKING", "point_pixel_weight": "100.0", "I6_noWF_cap": "KEEP", "I6_cap": "LIGHT"},
        {"sample_id": "S2", "eval_label": "TRUE_WIDE_PAINT", "point_pixel_weight": "300.0", "I6_noWF_cap": "INPAINT", "I6_cap": "KEEP"},
    ]
    lk_nw = compute_marking_protection_and_leakage(pts, "I6_noWF", {"TRUE_WHITE_MARKING", "TRUE_WIDE_PAINT"}, weighted=True)
    assert lk_nw["keep_recall_pct"] == pytest.approx(25.0)
    assert lk_nw["inpaint_leakage_pct"] == pytest.approx(75.0)
    tm = compute_transition_matrix_for_group(pts, "I6_noWF", "I6", {"TRUE_WHITE_MARKING", "TRUE_WIDE_PAINT"})
    assert tm["K_to_L"] == 1 and tm["R_to_K"] == 1
