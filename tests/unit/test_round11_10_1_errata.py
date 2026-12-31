"""Unit and regression tests for Round 11.10.1 Methodology Errata & Fixes."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, extract_original_text_t1_mask
from geocera.experimental.round11_10 import (
    R11_10_SEED,
    check_stratified_allocation_feasibility,
    compute_imperfect_detection_upper_bound,
    parse_strict_bool,
    reallocate_r118_image_quotas,
    simulate_allocation_ess_comparison,
    simulate_power_and_sample_size,
    validate_human_annotation_export,
)


def test_strict_csv_boolean_parsing_fixes_bool_false_bug() -> None:
    assert parse_strict_bool(True) is True
    assert parse_strict_bool(False) is False
    assert parse_strict_bool("true") is True
    assert parse_strict_bool("TRUE") is True
    assert parse_strict_bool("1") is True
    assert parse_strict_bool("false") is False
    assert parse_strict_bool("False") is False
    assert parse_strict_bool("0") is False
    assert parse_strict_bool("") is False
    with pytest.raises(ValueError):
        parse_strict_bool("maybe")


def test_validator_rejects_human_gt_on_unlabeled_and_enforces_completeness_uniqueness() -> None:
    valid_labels = set(CRITICAL_GEO_LABELS) | {"ASPHALT", "AMBIGUOUS"}
    # CSV string "false" must NOT count as uncertain!
    ok = validate_human_annotation_export(
        [
            {
                "human_review_id": "H001",
                "sample_id": "V-C33",
                "point_index": 6,
                "human_label": "TRUE_WIDE_PAINT",
                "human_uncertain": "false",
                "annotation_provenance": "HUMAN_GROUND_TRUTH",
            },
            {
                "human_review_id": "H002",
                "sample_id": "V-B19",
                "point_index": 15,
                "human_label": "",
                "human_uncertain": "False",
                "annotation_provenance": "PENDING_HUMAN_GROUND_TRUTH",
            },
        ],
        valid_labels,
        expected_keys={("V-C33", 6), ("V-B19", 15)},
        expected_review_ids={"H001", "H002"},
    )
    assert ok["valid"], ok["errors"]
    assert ok["n_labeled"] == 1
    assert ok["n_unlabeled"] == 1
    assert ok["n_uncertain"] == 0

    # Unlabeled row claiming HUMAN_GROUND_TRUTH must FAIL
    bad_prov = validate_human_annotation_export(
        [
            {
                "human_review_id": "H001",
                "sample_id": "V-C33",
                "point_index": 6,
                "human_label": "",
                "human_uncertain": "false",
                "annotation_provenance": "HUMAN_GROUND_TRUTH",
            }
        ],
        valid_labels,
    )
    assert not bad_prov["valid"]
    assert any("unlabeled row must NOT claim HUMAN_GROUND_TRUTH" in e for e in bad_prov["errors"])

    # Duplicate key + missing expected key must FAIL
    bad_dup = validate_human_annotation_export(
        [
            {
                "human_review_id": "H001",
                "sample_id": "V-C33",
                "point_index": 6,
                "human_label": "ASPHALT",
                "human_uncertain": "false",
                "annotation_provenance": "HUMAN_GROUND_TRUTH",
            },
            {
                "human_review_id": "H001",
                "sample_id": "V-C33",
                "point_index": 6,
                "human_label": "ASPHALT",
                "human_uncertain": "false",
                "annotation_provenance": "HUMAN_GROUND_TRUTH",
            },
        ],
        valid_labels,
        expected_keys={("V-C33", 6), ("V-B19", 15)},
    )
    assert not bad_dup["valid"]
    assert bad_dup["n_duplicate_keys"] == 1
    assert bad_dup["n_duplicate_review_ids"] == 1
    assert bad_dup["n_missing_keys"] == 1


def test_r118_quota_redistribution_reproduces_exact_2400_budget() -> None:
    # Image with missing A1, A2, A4 should redistribute 1+1+2 = 4 spare pts into fill_order
    q = reallocate_r118_image_quotas({
        "A1_nav_ui_union": 0,
        "A2_thin_union": 0,
        "A3_road_marking_union": 5000,
        "A4_road_released_union": 0,
        "A5_unprotected_road": 50000,
        "A6_vehicle_person_imm": 3000,
        "A7_nonroad_sky_bld_veg_bg": 800000,
    })
    assert sum(q.values()) == 15
    assert q["A1_nav_ui_union"] == 0 and q["A2_thin_union"] == 0 and q["A4_road_released_union"] == 0
    assert q["A3_road_marking_union"] == 4  # 3 + 1
    assert q["A5_unprotected_road"] == 4    # 3 + 1
    assert q["A6_vehicle_person_imm"] == 3  # 2 + 1
    assert q["A7_nonroad_sky_bld_veg_bg"] == 4  # 3 + 1

    # Across 160 synthetic images with missing rare strata, exact redistribution totals 2,400!
    strata_list = [
        {
            "A1_nav_ui_union": 0.0 if i % 2 == 0 else 2000.0,
            "A2_thin_union": 0.0 if i % 3 == 0 else 1000.0,
            "A3_road_marking_union": 15000.0,
            "A4_road_released_union": 0.0 if i % 4 == 0 else 20000.0,
            "A5_unprotected_road": 100000.0,
            "A6_vehicle_person_imm": 25000.0,
            "A7_nonroad_sky_bld_veg_bg": 800000.0,
        }
        for i in range(160)
    ]
    rates = {k: 0.1 for k in strata_list[0].keys()}
    sim = simulate_allocation_ess_comparison(strata_list, rates, total_points_budget=2400)
    assert sim["r11_8_fixed_per_image"]["total_allocated_pts"] == 2400
    assert sim["r11_8_legacy_no_redistribution"]["total_allocated_pts"] < 2400
    assert sim["pooled_pps"]["total_allocated_pts"] == 2400
    assert sim["pooled_neyman"]["total_allocated_pts"] == 2400


def test_allocation_feasibility_catches_infeasible_min_quota_and_weight_ratio() -> None:
    # Real Val-160-like stratum proportions where A7/A2 ~ 939x!
    areas = {
        "A1_nav_ui_union": 176_000.0,
        "A2_thin_union": 135_000.0,
        "A3_road_marking_union": 2_520_000.0,
        "A4_road_released_union": 5_260_000.0,
        "A5_unprotected_road": 20_700_000.0,
        "A6_vehicle_person_imm": 5_330_000.0,
        "A7_nonroad_sky_bld_veg_bg": 127_200_000.0,
    }
    rates = {k: 0.05 for k in areas}
    chk = check_stratified_allocation_feasibility(
        areas, rates, total_points_budget=1920, min_quota=40, max_weight_ratio=15.0, min_expected_ess=30.0
    )
    assert not chk["feasible_any_allocation"]
    assert chk["min_achievable_weight_ratio_continuous"] > 20.0
    assert chk["min_budget_required_for_target_ratio"] > 1920

    # At the computed minimum required budget, it MUST become feasible!
    chk_ok = check_stratified_allocation_feasibility(
        areas, rates, total_points_budget=chk["min_budget_required_for_target_ratio"] + 20, min_quota=40, max_weight_ratio=15.0, min_expected_ess=30.0
    )
    assert chk_ok["feasible_any_allocation"]


def test_imperfect_detection_and_power_provenance_tagging() -> None:
    rows = compute_imperfect_detection_upper_bound(96, 0, [0.01, 0.05], [20, None])
    r_pt = next(r for r in rows if r["samples_per_source"] == 20 and r["failure_area_fraction_pct"] == 1.0)
    r_full = next(r for r in rows if r["samples_per_source"] == "FULL_IMAGE" and r["failure_area_fraction_pct"] == 1.0)
    assert r_full["implied_true_rate_upper_pct"] == pytest.approx(3.07, abs=0.05)
    assert r_pt["per_source_detection_prob_pct"] < 20.0
    assert r_pt["implied_true_rate_upper_pct"] > 15.0

    p = simulate_power_and_sample_size(
        [96],
        design_specs=[{
            "name": "Dense_Hypothetical",
            "parameter_provenance": "assumed_hypothetical",
            "sd_source": "assumed_hypothetical",
            "deff_source": "theoretical_dense_mask",
            "prevalence_source": "assumed_hypothetical",
            "true_delta_pp": 0.0,
            "threshold_pp": -3.0,
            "per_source_sd_pp": 8.5,
            "design_effect": 1.0,
            "prevalence": 0.75,
            "mode": "non_inferiority",
        }],
        n_mc=400,
        seed=R11_10_SEED,
    )
    assert p[0]["parameter_provenance"] == "assumed_hypothetical"
    assert p[0]["sd_source"] == "assumed_hypothetical"


def test_extract_original_text_t1_mask_non_vacuous() -> None:
    u = np.zeros((100, 100), dtype=bool)
    m_txt = np.zeros((100, 100), dtype=bool)
    m_txt[20:30, 20:40] = True
    m_sign = np.zeros((100, 100), dtype=bool)
    m_sign[50:60, 50:70] = True
    res = extract_original_text_t1_mask(
        [
            {"tier": "T1", "semantic_label": "written text"},
            {"tier": "T1", "semantic_label": "traffic sign"},
            {"tier": "T2", "semantic_label": "road"},
        ],
        [m_txt, m_sign, np.ones((100, 100), dtype=bool)],
        u,
    )
    assert res["written_text_only_px"] >= 200
    assert res["text_and_signs_px"] >= 400
    assert res["text_and_signs_px"] > res["written_text_only_px"]
