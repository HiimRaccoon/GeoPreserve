"""Unit tests for Round 12.2 Sky Permission Consistency (`S0–S3`)."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round12_2 import (
    apply_s2_regional_sky_aggregation,
    apply_s3_spatial_sky_consistency,
    audit_control_placement_validity,
    build_unified_sky_regions,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def _mock_sky_fixture() -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    h, w = 30, 30
    # 3 adjacent sky tiles of SAME parent sky_0 + 1 road tile (must stay untouched!)
    m0 = np.zeros((h, w), dtype=bool); m0[0:10, 0:15] = True   # u=0.2 (INPAINT)
    m1 = np.zeros((h, w), dtype=bool); m1[0:10, 15:30] = True  # u=0.8 (LIGHT -> noisy grid jump!)
    m2 = np.zeros((h, w), dtype=bool); m2[10:20, 0:15] = True  # u=2.5 (STRONG localized KEEP!)
    m3 = np.zeros((h, w), dtype=bool); m3[20:30, 0:30] = True  # road u=0.1 (INPAINT -> must NOT change!)
    s2_masks = np.stack([m0, m1, m2, m3], axis=0)
    rows = [
        {"region_id": "sky_0:0:0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": [0, 0], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 0.2, "cap": "semantic", "na_reason": None}, "permissions": {c: {"B3": "inpaint"} for c in "ABCD"}},
        {"region_id": "sky_0:0:1", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": [0, 1], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 0.8, "cap": "light_only", "na_reason": None}, "permissions": {c: {"B3": "light_only"} for c in "ABCD"}},
        {"region_id": "sky_0:1:0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": [1, 0], "too_small": False, "detector_score": 0.9,
         "B3": {"u": 2.5, "cap": "keep", "na_reason": None}, "permissions": {c: {"B3": "keep"} for c in "ABCD"}},
        {"region_id": "road_0", "parent_region_id": "road_0", "semantic_label": "road", "tile": None, "too_small": False, "detector_score": 0.95,
         "B3": {"u": 0.1, "cap": "semantic", "na_reason": None}, "permissions": {"A": {"B3": "light_only"}, "B": {"B3": "inpaint"}, "C": {"B3": "inpaint"}, "D": {"B3": "inpaint"}}},
    ]
    prot = np.zeros((h, w), dtype=bool)
    post_g = np.zeros((h, w), dtype=bool)
    post_g[2:4, 2:10] = True  # Simulated Thin-B0 overhead wire -> MUST STAY KEEP ALWAYS!
    flags = {"all_scores_uninformative": False, "caution": False}
    ev_cfg = {"keep_boundary": 1.0, "light_boundary": 0.5}
    return rows, s2_masks, prot, post_g, flags, ev_cfg


def test_s2_and_s3_preserve_strong_localized_evidence_wires_and_road() -> None:
    rows, s2_masks, prot, post_g, flags, ev_cfg = _mock_sky_fixture()
    s2 = apply_s2_regional_sky_aggregation(rows, s2_masks, prot, post_g, flags, "C", ev_cfg, agg_mode="wmed_guard", tau_strong=1.5)
    # Wire pixels strictly KEEP!
    assert np.all(s2["caps_final"][post_g] == KEEP)
    # Strong localized tile m2 (u=2.5 > 1.5) strictly preserved as KEEP!
    assert np.all(s2["caps_final"][s2_masks[2]] == KEEP)
    assert s2["n_vetoed_high_evidence_tiles"] == 1
    # Road strictly untouched (INPAINT in cond C)!
    assert np.all(s2["caps_final"][s2_masks[3]] == INPAINT)

    # S3 damped adjacency diffusion: strong tile m2 (u=2.5) stays KEEP (damping exp(-1.5^2/0.5)=0.011)!
    s3 = apply_s3_spatial_sky_consistency(rows, s2_masks, prot, post_g, flags, "C", ev_cfg)
    assert np.all(s3["caps_final"][post_g] == KEEP)
    assert np.all(s3["caps_final"][s2_masks[2]] == KEEP)
    assert np.all(s3["caps_final"][s2_masks[3]] == INPAINT)


def test_s1_unified_sky_regions_and_control_starvation_audit() -> None:
    rows, s2_masks, prot, post_g, flags, ev_cfg = _mock_sky_fixture()
    u_rows, u_masks = build_unified_sky_regions(rows, s2_masks, mode="whole")
    # 1 road + 1 unified sky = 2 regions
    assert len(u_rows) == 2
    assert u_rows[0]["semantic_label"] == "road" and u_rows[1]["semantic_label"] == "sky"
    assert int(u_masks[1].sum()) == int((s2_masks[0] | s2_masks[1] | s2_masks[2]).sum())

    # Full-width sky spanning entire width with bottom UI -> audit MUST report insufficient/starved controls honestly!
    full_w_sky = np.zeros((30, 30), dtype=bool); full_w_sky[0:10, 0:30] = True
    ui = np.zeros((30, 30), dtype=bool); ui[12:30, 26:30] = True
    aud = audit_control_placement_validity(full_w_sky, "src1", 0, 42, "test-stream", 32, ui)
    assert aud["n_valid_controls"] < 4
    assert aud["insufficient_controls"] is True
    assert aud["failed_full_quota"] is True
