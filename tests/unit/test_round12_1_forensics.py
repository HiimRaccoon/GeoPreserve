"""Unit tests for Round 12.1 Stage 2 XAI Forensics & Grid Boundary Audit."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round12_1 import (
    analyze_grid_and_permission_boundaries,
    classify_xai_replay_attribution_v2,
    grid_cut_coordinates,
    verify_control_offset_validity,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def test_grid_forensics_separates_artificial_grid_from_coincidental_real_object() -> None:
    # 30x30 image -> exact 3x3 cuts at y in {10, 20}, x in {10, 20}
    h, w = 30, 30
    y_cuts, x_cuts = grid_cut_coordinates((h, w), grid=3)
    assert y_cuts == [10, 20] and x_cuts == [10, 20]

    non_u0 = np.ones((h, w), dtype=bool)
    sky_ref = np.zeros((h, w), dtype=bool); sky_ref[0:20, :] = True
    road_ref = np.zeros((h, w), dtype=bool); road_ref[20:30, :] = True

    # Parent sky_0 spans rows 0..19, split along y=10 into tile (0,0) [INPAINT] and tile (1,0) [LIGHT]
    # Parent road_0 spans rows 20..29 (real object boundary at y=20! MUST NOT count as artificial grid!)
    m_sky_t0 = np.zeros((h, w), dtype=bool); m_sky_t0[0:10, 0:10] = True
    m_sky_t1 = np.zeros((h, w), dtype=bool); m_sky_t1[10:20, 0:10] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[20:30, 0:10] = True

    s2_rows = [
        {"region_id": "sky_0:0:0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": [0, 0], "too_small": False},
        {"region_id": "sky_0:1:0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": [1, 0], "too_small": False},
        {"region_id": "road_0", "parent_region_id": "road_0", "semantic_label": "road", "tile": None, "too_small": False},
    ]
    scored_rows = [
        {**s2_rows[0], "B3": {"u": 0.2}, "permissions": {"C": {"B3": "inpaint"}}},
        {**s2_rows[1], "B3": {"u": 0.7}, "permissions": {"C": {"B3": "light_only"}}},
        {**s2_rows[2], "B3": {"u": 1.3}, "permissions": {"C": {"B3": "keep"}}},
    ]
    s2_masks = np.stack([m_sky_t0, m_sky_t1, m_road], axis=0)

    caps_pre = np.full((h, w), KEEP, dtype=np.uint8)
    caps_pre[m_sky_t0] = INPAINT
    caps_pre[m_sky_t1] = CAP_LIGHT
    caps_pre[m_road] = KEEP
    caps_fin = caps_pre.copy()

    res = analyze_grid_and_permission_boundaries(
        caps_fin, caps_pre, non_u0, sky_ref, road_ref, s2_rows, s2_masks, scored_rows, "C"
    )
    # Cut y=10 (10 px) is TRUE artificial grid boundary (same parent sky_0, L<->R)!
    # Cut y=20 (10 px) is REAL OBJECT boundary (sky_0 vs road_0, L<->K) -> MUST NOT count as artificial!
    # Cut x=10 (20 px) is REAL OBJECT boundary (sky_0 vs unseg KEEP) -> MUST NOT count as artificial!
    assert res["artificial_grid_boundary_length_px"] == 10
    assert res["artificial_grid_LR_px"] == 10
    assert res["artificial_grid_sky_px"] == 10
    assert res["longest_artificial_H_px"] == 10
    assert res["longest_artificial_V_px"] == 0
    assert res["coincidental_real_object_on_grid_px"] == 30
    assert res["grid_aligned_permission_discontinuity_px"] == 40


def test_control_offset_validity_and_replay_attribution_fixes_r119_bugs() -> None:
    m = np.zeros((20, 20), dtype=bool)
    m[0:4, 0:4] = True
    ui = np.zeros((20, 20), dtype=bool)
    ui[10:15, 10:15] = True

    assert verify_control_offset_validity(m, (-1, 0), ui)["reason"] == "out_of_bounds_wrap"
    assert verify_control_offset_validity(m, (10, 10), ui)["reason"] == "overlaps_excluded_ui"
    assert verify_control_offset_validity(m, (0, 0), ui)["reason"] == "zero_offset"
    assert verify_control_offset_validity(m, (5, 0), ui)["valid"] is True

    # Zero-effect tie must NOT divide by zero or mislabel
    tie = classify_xai_replay_attribution_v2(0.0, "inpaint", 0.0, "inpaint", 0.0, "inpaint", True)
    assert tie["attribution"] == "ZERO_EFFECT_TIE"
    # Invalid offset reuse must be flagged explicitly
    inv = classify_xai_replay_attribution_v2(0.4, "inpaint", 1.2, "keep", 1.3, "keep", False)
    assert inv["attribution"] == "INVALID_OFFSET_REUSE"
    # Pure control-driven flip
    ctrl = classify_xai_replay_attribution_v2(0.95, "light_only", 0.98, "light_only", 1.05, "keep", True)
    assert ctrl["attribution"] == "CONTROL_DRIVEN_FLIP" and ctrl["flipped"] is True
