"""Unit and regression tests for Phase 5 Round 11.10 Methodology, Bounds & Annotation Tooling."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, POS_MARKING_LABELS
from geocera.experimental.round11_10 import (
    R11_10_SEED,
    compute_group_sensitivity_bounds,
    compute_lopo_and_weight_diagnostics,
    exact_fractional_bounds_for_delta,
    gini_coefficient,
    simulate_allocation_ess_comparison,
    simulate_power_and_sample_size,
    validate_human_annotation_export,
)


def test_dinkelbach_fractional_bounds_matches_bruteforce_enumeration_exact() -> None:
    """Verify Dinkelbach's algorithm matches exhaustive 2^m enumeration to 1e-12."""
    base_num = -2000.0
    base_den = 50000.0
    amb_items = [
        (-103866.5, 103866.5),
        (0.0, 75606.3),
        (25000.0, 25000.0),
        (-11236.0, 11236.0),
        (0.0, 251634.33),
        (-3429.0, 3429.0),
        (5000.0, 5000.0),
        (-6939.3, 6939.3),
    ]
    res = exact_fractional_bounds_for_delta(base_num, base_den, amb_items)

    # Brute-force over all 2^8 = 256 subsets
    vals = []
    for mask in itertools.product((0, 1), repeat=len(amb_items)):
        num = base_num + sum(m * x[0] for m, x in zip(mask, amb_items))
        den = base_den + sum(m * x[1] for m, x in zip(mask, amb_items))
        vals.append(num / den)

    assert res["worst_case_delta"] == pytest.approx(min(vals), abs=1e-12)
    assert res["best_case_delta"] == pytest.approx(max(vals), abs=1e-12)
    assert res["worst_case_delta"] <= res["base_delta"] <= res["best_case_delta"]


def test_sensitivity_bounds_and_lopo_never_clip_weights() -> None:
    """Verify LOPO & bounds preserve exact unclipped HT weights (e.g. 251634.33)."""
    pts = [
        {"sample_id": "S1", "point_index": 1, "eval_label": "TRUE_WHITE_MARKING", "point_pixel_weight": "1000.0", "I6_cap": "KEEP", "I0_cap": "LIGHT"},
        {"sample_id": "S2", "point_index": 2, "eval_label": "TRUE_WIDE_PAINT", "point_pixel_weight": "100000.0", "I6_cap": "LIGHT", "I0_cap": "KEEP"},
        {"sample_id": "S3", "point_index": 3, "eval_label": "AMBIGUOUS", "point_pixel_weight": "251634.33", "I6_cap": "LIGHT", "I0_cap": "KEEP"},
    ]
    unres = {("S3", 3)}
    b = compute_group_sensitivity_bounds(pts, "I6", "I0", POS_MARKING_LABELS, unres, weighted=True)
    # Base: (1000 - 100000) / 101000 = -0.980198
    assert b["base_delta"] == pytest.approx(-99000.0 / 101000.0, abs=1e-6)
    # Including S3 (-251634.33 / 251634.33) pushes worst-case even lower toward -1.0!
    assert b["worst_case_delta"] < b["base_delta"]
    assert b["best_case_delta"] == pytest.approx(b["base_delta"], abs=1e-6)

    lopo = compute_lopo_and_weight_diagnostics(pts, "I6", "I0", POS_MARKING_LABELS, weighted=True)
    assert lopo["n_pos_pts"] == 2
    assert lopo["lopo_rows"][0]["sample_id"] == "S2"
    assert lopo["lopo_rows"][0]["delta_without_point"] == pytest.approx(1.0, abs=1e-6)
    assert lopo["weight_stats"]["w_max"] == 100000.0
    assert gini_coefficient(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.0, abs=1e-9)
    assert gini_coefficient(np.array([1.0, 1.0, 100000.0])) > 0.6


def test_pps_allocation_raises_ess_and_power_sim_is_deterministic() -> None:
    strata_by_src = [
        {"A3_road_marking_union": 5000.0, "A4_road_released_union": 200000.0 if i == 0 else 2000.0, "A5_unprotected_road": 50000.0}
        for i in range(40)
    ]
    rates = {"A3_road_marking_union": 0.4, "A4_road_released_union": 0.05, "A5_unprotected_road": 0.02}
    alloc = simulate_allocation_ess_comparison(strata_by_src, rates, total_points_budget=600)
    assert alloc["pooled_pps"]["expected_ess"] > alloc["r11_8_fixed_per_image"]["expected_ess"]
    assert alloc["pooled_pps"]["w_max_over_min"] < alloc["r11_8_fixed_per_image"]["w_max_over_min"]

    specs = [{"name": "marking_dense", "true_delta_pp": 0.0, "threshold_pp": -3.0, "per_source_sd_pp": 8.0, "design_effect": 1.0, "prevalence": 0.7, "mode": "non_inferiority"}]
    p1 = simulate_power_and_sample_size([24, 60, 96], design_specs=specs, n_mc=500, seed=R11_10_SEED)
    p2 = simulate_power_and_sample_size([24, 60, 96], design_specs=specs, n_mc=500, seed=R11_10_SEED)
    assert p1 == p2
    assert p1[2]["power_ci95_pass"] > p1[0]["power_ci95_pass"]


def test_human_annotation_export_validator_enforces_provenance() -> None:
    valid_labels = set(CRITICAL_GEO_LABELS) | {"ASPHALT", "AMBIGUOUS"}
    ok = validate_human_annotation_export(
        [{"sample_id": "V-C33", "point_index": 6, "annotation_provenance": "HUMAN_GROUND_TRUTH", "human_label": "TRUE_WIDE_PAINT", "human_uncertain": False}],
        valid_labels,
    )
    assert ok["valid"] and ok["n_labeled"] == 1
    bad = validate_human_annotation_export(
        [{"sample_id": "V-C33", "point_index": 6, "annotation_provenance": "AI_ADJUDICATION", "human_label": "BAD_LBL"}],
        valid_labels,
    )
    assert not bad["valid"] and len(bad["errors"]) == 2
