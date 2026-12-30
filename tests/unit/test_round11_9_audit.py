"""Unit and regression tests for Phase 5 Round 11.9 Independent Evidence Audit."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round11_9 import (
    POS_MARKING_LABELS,
    POS_THIN_LABELS,
    R11_9_SEED,
    classify_replay_attribution,
    clopper_pearson_ci_95,
    compute_group_recall_and_uncertainty,
    compute_transition_matrix,
    evaluate_text_invariant_non_vacuous,
    extract_original_text_t1_mask,
    reconcile_dual_adjudication,
)


def test_extract_original_text_t1_matches_space_separated_groundingdino_labels() -> None:
    """Regression test for R11.8 bug (scripts/refinement_round11_8.py:259) where underscore-only
    label matching missed GroundingDINO's space-separated T1 prompts (`written text`, `shop sign`,
    `street sign`, `traffic sign`, `license plate`)."""
    h, w = 64, 64
    u_guard = np.zeros((h, w), dtype=bool)
    m_wt = np.zeros((h, w), dtype=bool)
    m_wt[10:15, 10:15] = True
    m_sign = np.zeros((h, w), dtype=bool)
    m_sign[30:35, 30:35] = True
    m_bollard = np.zeros((h, w), dtype=bool)
    m_bollard[50:55, 50:55] = True
    m_t2 = np.zeros((h, w), dtype=bool)
    m_t2[0:5, 0:5] = True

    rows = [
        {"tier": "T1", "semantic_label": "written text"},
        {"tier": "T1", "semantic_label": "shop sign"},
        {"tier": "T1", "semantic_label": "bollard"},
        {"tier": "T2", "semantic_label": "street sign"},  # non-T1 must NOT match
    ]
    res = extract_original_text_t1_mask(rows, [m_wt, m_sign, m_bollard, m_t2], u_guard)
    assert res["written_text_only_px"] > 0
    assert res["text_and_signs_px"] > res["written_text_only_px"]
    assert res["mask_written_text_only"][12, 12]
    assert not res["mask_written_text_only"][32, 32]
    assert res["mask_text_and_signs"][32, 32]
    assert not res["mask_text_and_signs"][52, 52]
    assert not res["mask_text_and_signs"][2, 2]


def test_text_invariant_rejects_vacuous_empty_mask_as_proven_pass() -> None:
    """Zero-loss on an empty mask MUST be flagged VACUOUS_EMPTY_MASK, never PASS_NON_VACUOUS."""
    h, w = 32, 32
    empty = np.zeros((h, w), dtype=bool)
    caps = np.zeros((h, w), dtype=np.uint8)  # all KEEP=0
    u_guard = np.zeros((h, w), dtype=bool)

    r_empty = evaluate_text_invariant_non_vacuous(empty, caps, u_guard)
    assert r_empty["status"] == "VACUOUS_EMPTY_MASK"
    assert r_empty["valid_evidence"] is False

    non_empty = np.zeros((h, w), dtype=bool)
    non_empty[5:10, 5:10] = True
    r_ok = evaluate_text_invariant_non_vacuous(non_empty, caps, u_guard)
    assert r_ok["status"] == "PASS_NON_VACUOUS"
    assert r_ok["valid_evidence"] is True
    assert r_ok["loss_px"] == 0

    caps_bad = caps.copy()
    caps_bad[6, 6] = 2  # INPAINT
    r_fail = evaluate_text_invariant_non_vacuous(non_empty, caps_bad, u_guard)
    assert r_fail["status"] == "FAIL_PROTECTION_LOSS"
    assert r_fail["loss_px"] == 1


def test_replay_attribution_separates_no_effect_tie_geometry_control_and_perm_flips() -> None:
    """Regression test for R11.7/R11.8 bug where `abs(0.0) >= abs(0.0)` labeled 7 zero-effect
    regions as `geometry`."""
    # Case 1: 0/0 zero effect must NEVER be labeled geometry!
    r_zero = classify_replay_attribution(0.0, 0.0, 0.0, "light_only", "light_only", "light_only")
    assert r_zero["numeric_driver"] == "no_effect"
    assert r_zero["actual_permission_flip"] is False
    assert r_zero["permission_flip_driver"] == "no_perm_flip"

    # Case 2: Near-50/50 split (like V-A12 r0007:2:2: dg=-1.06372, dc=-1.06186) -> mixed_tie,
    # while actual permission flip happened ONLY in control step!
    r_tie = classify_replay_attribution(2.48466, 1.42094, 0.35908, "keep", "keep", "light_only", iou=0.252)
    assert r_tie["numeric_driver"] == "mixed_tie"
    assert r_tie["actual_permission_flip"] is True
    assert r_tie["permission_flip_driver"] == "flip_by_control_only"
    assert r_tie["offset_replay_validity_risk"] is True

    # Case 3: Pure geometry-driven flip
    r_geom = classify_replay_attribution(0.0, 20.567, 20.567, "light_only", "keep", "keep", iou=0.977)
    assert r_geom["numeric_driver"] == "geometry_dominant"
    assert r_geom["permission_flip_driver"] == "flip_by_geometry_only"
    assert r_geom["offset_replay_validity_risk"] is False

    # Case 4: Missing u with permission flip
    r_miss = classify_replay_attribution(None, None, 1.15, "light_only", "light_only", "keep", iou=0.33)
    assert r_miss["numeric_driver"] == "missing_invalid_u"
    assert r_miss["actual_permission_flip"] is True
    assert r_miss["permission_flip_driver"] == "flip_under_missing_u"


def test_source_clustered_bootstrap_and_ess_deterministic() -> None:
    pts = [
        {"sample_id": "S1", "fine_label": "TRUE_WHITE_MARKING", "point_pixel_weight": "100.0", "I6_cap": "KEEP", "I0_cap": "KEEP"},
        {"sample_id": "S2", "fine_label": "TRUE_WHITE_MARKING", "point_pixel_weight": "100.0", "I6_cap": "KEEP", "I0_cap": "LIGHT"},
        {"sample_id": "S3", "fine_label": "TRUE_WHITE_MARKING", "point_pixel_weight": "1000.0", "I6_cap": "LIGHT", "I0_cap": "KEEP"},
        {"sample_id": "S4", "fine_label": "ASPHALT", "point_pixel_weight": "500.0", "I6_cap": "LIGHT", "I0_cap": "LIGHT"},
    ]
    c_map = {"S1": "C1", "S2": "C1", "S3": "C2", "S4": "C3"}
    r1 = compute_group_recall_and_uncertainty(
        pts, "I6", "I0", POS_MARKING_LABELS, weighted=True, n_boot=500, seed=R11_9_SEED,
        country_by_sid=c_map, all_source_ids=["S1", "S2", "S3", "S4"],
    )
    r2 = compute_group_recall_and_uncertainty(
        pts, "I6", "I0", POS_MARKING_LABELS, weighted=True, n_boot=500, seed=R11_9_SEED,
        country_by_sid=c_map, all_source_ids=["S1", "S2", "S3", "S4"],
    )
    assert r1 == r2
    assert r1["n_pos_pts"] == 3
    assert r1["n_pos_sources"] == 3
    assert r1["top1_source"] == "S3"
    assert abs(r1["top1_weight_share"] - 1000.0 / 1200.0) < 1e-5
    # Point ESS == Source ESS here since 1 pt/source: (1200^2) / (100^2 + 100^2 + 1000^2) = 1.44e6 / 1.02e6 = 1.41
    assert abs(r1["source_ess"] - 1.41) < 0.02
    assert r1["recall_a"] == pytest.approx(200.0 / 1200.0, abs=1e-5)
    assert r1["recall_b"] == pytest.approx(1100.0 / 1200.0, abs=1e-5)


def test_transition_matrix_and_dual_adjudication_reconciliation() -> None:
    pts = [
        {"sample_id": "S1", "fine_label": "TRUE_OVERHEAD_CABLE_OR_THIN", "B_original_cap": "KEEP", "I6_cap": "INPAINT"},
        {"sample_id": "S2", "fine_label": "TRUE_OVERHEAD_CABLE_OR_THIN", "B_original_cap": "LIGHT", "I6_cap": "KEEP"},
        {"sample_id": "S3", "fine_label": "ASPHALT", "B_original_cap": "KEEP", "I6_cap": "INPAINT"},
    ]
    tm = compute_transition_matrix(pts, "B_original", "I6", POS_THIN_LABELS, weighted=False)
    assert tm["n_pts"] == 2
    assert tm["K_to_R"] == 1.0
    assert tm["L_to_K"] == 1.0
    assert tm["n_inpaint_reg_sources"] == 1
    assert tm["n_rec_sources"] == 1

    # Dual adjudication: disagreement or LOW confidence MUST route to human review
    rec_ok = reconcile_dual_adjudication("TRUE_WHITE_MARKING", "HIGH", "TRUE_WHITE_MARKING", "MEDIUM")
    assert rec_ok["adjudication_status"] == "CONFIRMED_EXACT"
    assert not rec_ok["needs_human_review"]

    rec_grp = reconcile_dual_adjudication("TRUE_WHITE_MARKING", "HIGH", "TRUE_FADED_MARKING", "MEDIUM")
    assert rec_grp["adjudication_status"] == "CONFIRMED_GROUP"
    assert rec_grp["adjudicated_group"] == "marking"

    rec_dis = reconcile_dual_adjudication("ASPHALT", "HIGH", "TRUE_WHITE_MARKING", "HIGH")
    assert rec_dis["adjudication_status"] == "AMBIGUOUS_FOR_HUMAN_REVIEW"
    assert rec_dis["needs_human_review"] is True

    rec_low = reconcile_dual_adjudication("ASPHALT", "LOW", "ASPHALT", "HIGH")
    assert rec_low["adjudication_status"] == "AMBIGUOUS_FOR_HUMAN_REVIEW"

    lo, hi = clopper_pearson_ci_95(2, 2)
    assert lo < 0.25 and hi == 1.0
