"""Unit tests for Round 12.3 Road Permission Consistency (`R0–R3`)."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round12_3 import (
    apply_r2_road_evidence_aggregation,
    apply_r3_spatial_road_consistency,
    build_connected_road_regions,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def _mock_road_fixture(*, caution: bool = False) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    h, w = 30, 30
    # Two adjacent road tiles on LEFT (road_0:0:0 u=0.2, road_0:0:1 u=0.75) + one STRONG KEEP road tile (u=1.8)
    # PLUS a physically DISCONNECTED road tile on RIGHT (u=1.4 -> MUST NOT merge with left!)
    # PLUS 1 sky tile (MUST stay untouched!)
    m_r0 = np.zeros((h, w), dtype=bool); m_r0[10:20, 0:8] = True
    m_r1 = np.zeros((h, w), dtype=bool); m_r1[10:20, 8:16] = True
    m_r2 = np.zeros((h, w), dtype=bool); m_r2[20:30, 0:8] = True   # strong KEEP u=1.8
    m_rd = np.zeros((h, w), dtype=bool); m_rd[10:20, 22:30] = True # disconnected road KEEP u=1.4
    m_sky = np.zeros((h, w), dtype=bool); m_sky[0:10, 0:30] = True # sky INPAINT
    s2_masks = np.stack([m_r0, m_r1, m_r2, m_rd, m_sky], axis=0)
    rows = [
        {"region_id": "road_0:0:0", "parent_region_id": "road_0", "semantic_label": "road", "tile": [0, 0], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 0.2, "cap": "semantic", "na_reason": None}, "permissions": {"A": {"B3": "light_only"}, "B": {"B3": "inpaint"}, "C": {"B3": "inpaint"}, "D": {"B3": "inpaint"}}},
        {"region_id": "road_0:0:1", "parent_region_id": "road_0", "semantic_label": "road", "tile": [0, 1], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 0.75, "cap": "light_only", "na_reason": None}, "permissions": {c: {"B3": "light_only"} for c in "ABCD"}},
        {"region_id": "road_0:1:0", "parent_region_id": "road_0", "semantic_label": "road", "tile": [1, 0], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 1.8, "cap": "keep", "na_reason": None}, "permissions": {c: {"B3": "keep"} for c in "ABCD"}},
        {"region_id": "road_1", "parent_region_id": "road_1", "semantic_label": "road", "tile": None, "too_small": False, "detector_score": 0.9,
         "B3": {"u": 1.4, "cap": "keep", "na_reason": None}, "permissions": {c: {"B3": "keep"} for c in "ABCD"}},
        {"region_id": "sky_0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": None, "too_small": False, "detector_score": 0.9,
         "B3": {"u": 0.1, "cap": "semantic", "na_reason": None}, "permissions": {c: {"B3": "inpaint"} for c in "ABCD"}},
    ]
    prot = np.zeros((h, w), dtype=bool)
    post_g = np.zeros((h, w), dtype=bool)
    post_g[14:16, 2:14] = True  # Road marking guard G3 -> MUST STAY KEEP ALWAYS!
    flags = {"all_scores_uninformative": False, "caution": caution}
    ev_cfg = {"keep_boundary": 1.0, "light_boundary": 0.5}
    return rows, s2_masks, prot, post_g, flags, ev_cfg


def test_r1_never_merges_disconnected_roads_and_r2_r3_preserve_keep_and_c2() -> None:
    rows, s2_masks, prot, post_g, flags, ev_cfg = _mock_road_fixture(caution=False)
    r1_rows, r1_masks = build_connected_road_regions(rows, s2_masks)
    # 1 sky + 2 disconnected road CCs = 3 regions!
    assert len(r1_rows) == 3
    assert sum(1 for r in r1_rows if r["semantic_label"] == "road") == 2

    # R2 preserves strong Keep (m_r2 u=1.8), disconnected road Keep (m_rd u=1.4), markings (post_g), and sky!
    r2 = apply_r2_road_evidence_aggregation(rows, s2_masks, prot, post_g, flags, "B", ev_cfg)
    assert np.all(r2["caps_final"][post_g] == KEEP)
    assert np.all(r2["caps_final"][s2_masks[2]] == KEEP)
    assert np.all(r2["caps_final"][s2_masks[3]] == KEEP)
    assert np.all(r2["caps_final"][s2_masks[4]] == INPAINT)

    # R3 never downgrades baseline KEEP to INPAINT and preserves markings & sky!
    r3 = apply_r3_spatial_road_consistency(rows, s2_masks, prot, post_g, flags, "B", ev_cfg)
    assert np.all(r3["caps_final"][post_g] == KEEP)
    assert np.all(r3["caps_final"][s2_masks[2]] == KEEP)
    assert np.all(r3["caps_final"][s2_masks[3]] == KEEP)
    assert np.all(r3["caps_final"][s2_masks[4]] == INPAINT)

    # C2 Caution (`margin <= 0`): road MUST be capped at LIGHT even in condition B!
    rows_c, s2_masks_c, prot_c, post_g_c, flags_c, ev_cfg_c = _mock_road_fixture(caution=True)
    r2_c = apply_r2_road_evidence_aggregation(rows_c, s2_masks_c, prot_c, post_g_c, flags_c, "B", ev_cfg_c)
    r3_c = apply_r3_spatial_road_consistency(rows_c, s2_masks_c, prot_c, post_g_c, flags_c, "B", ev_cfg_c)
    road_all = s2_masks_c[0] | s2_masks_c[1] | s2_masks_c[2] | s2_masks_c[3]
    assert not np.any(r2_c["caps_final"][road_all] == INPAINT)
    assert not np.any(r3_c["caps_final"][road_all] == INPAINT)
    # Sky STILL allowed INPAINT under C2!
    assert np.all(r2_c["caps_final"][s2_masks_c[4]] == INPAINT)
