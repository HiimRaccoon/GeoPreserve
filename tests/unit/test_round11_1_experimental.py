"""Unit tests for experimental Phase 5 Round 11.1 Stage 1 coverage & recoverability audit."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from geocera.experimental.round11_1 import (
    E2_UNSEG_CAUSE_ORDER,
    E3_CATEGORIES,
    analyze_slot_coverage_and_failures,
    audit_depth_normal_scale_degeneracy,
    audit_mask_quality_and_holes,
    classify_stage1_phrase,
    compute_recoverability_scenarios,
    estimate_e3_horvitz_thompson,
    load_round11_1_config,
    sample_unsegmented_stratified_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT


def _cfg():
    return load_round11_1_config(Path("configs/round11_1_experimental.json"))


def test_e5_deterministic_compound_and_safety_policy():
    tax = _cfg()["e5_taxonomy"]

    # Compatible compound labels in T2 -> recoverable LIGHT
    bh = classify_stage1_phrase("T2", "unknown:building house", tax)
    assert bh["s2_recovers_editable"] is True
    assert bh["s2_policy_group"] == "editable_light"
    assert bh["s1_recovers_editable"] is False

    tv = classify_stage1_phrase("T2", "unknown:tree vegetation", tax)
    assert tv["s2_recovers_editable"] is True
    assert tv["s2_policy_group"] == "editable_light"

    # T1 unknown:road MUST NEVER be auto-promoted to editable!
    t1r = classify_stage1_phrase("T1", "unknown:road", tax)
    assert t1r["s1_recovers_editable"] is False
    assert t1r["s2_recovers_editable"] is False
    assert t1r["s2_policy_group"] == "T1_keep"

    # T1 synonym (`unknown:text` -> `written text`) stays T1 KEEP
    t1t = classify_stage1_phrase("T1", "unknown:text", tax)
    assert t1t["s1_remapped_label"] == "written text"
    assert t1t["s2_recovers_editable"] is False

    # Mixed safety policy in T2 (`car` + `building`) -> strictest wins (KEEP)
    mix = classify_stage1_phrase("T2", "unknown:car building", tax)
    assert mix["s2_recovers_editable"] is False
    assert mix["s2_policy_group"] == "conflict_keep"

    # Scene tier stays diagnostic only
    sc = classify_stage1_phrase("scene", "unknown:parking lot", tax)
    assert sc["s2_recovers_editable"] is False


def test_e2_exact_unsegmented_partition_and_e4_hole_classification():
    cfg = _cfg()
    h, w = 80, 120
    ui = np.zeros((h, w), dtype=bool)
    ui[:10, :10] = True

    # Editable house mask with TWO internal holes:
    # - Hole A (rows 20..26, cols 20..26): contains a T1 sign -> hole_protected_object
    # - Hole B (rows 20..26, cols 40..46): empty unsegmented interior -> hole_suspected_sam2_miss
    m_house = np.zeros((h, w), dtype=bool)
    m_house[10:40, 10:60] = True
    m_house[20:26, 20:26] = False
    m_house[20:26, 40:46] = False

    m_t1 = np.zeros((h, w), dtype=bool)
    m_t1[21:25, 21:25] = True
    prot_seg = m_t1.copy()

    # Compound T2 unknown:building house on right side
    m_comp = np.zeros((h, w), dtype=bool)
    m_comp[10:30, 80:100] = True

    s1_rows = [
        {"region_id": "r0000", "tier": "T2", "semantic_label": "house", "box_xyxy": [10.0, 10.0, 70.0, 45.0],
         "detector_score": 0.8, "empty_mask_action": "none", "mask_pixels": int(m_house.sum())},
        {"region_id": "r0001", "tier": "T1", "semantic_label": "street sign", "box_xyxy": [21.0, 21.0, 25.0, 25.0],
         "detector_score": 0.7, "empty_mask_action": "none", "mask_pixels": int(m_t1.sum())},
        {"region_id": "r0002", "tier": "T2", "semantic_label": "unknown:building house", "box_xyxy": [80.0, 10.0, 100.0, 30.0],
         "detector_score": 0.6, "empty_mask_action": "none", "mask_pixels": int(m_comp.sum())},
    ]
    s1_masks = np.stack([m_house, m_t1, m_comp], axis=0)

    s2_rows = [{
        "region_id": "r0000", "parent_region_id": "r0000", "semantic_label": "house",
        "area_fraction": float(m_house.mean()), "too_small": False,
        "B3": {"u": 0.2}, "permissions": {"A": {"B3": "light_only"}},
    }]
    s2_masks = np.stack([m_house & (~ui) & (~prot_seg)], axis=0)

    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[s2_masks[0]] = LIGHT

    e2 = analyze_slot_coverage_and_failures(
        caps, ui, prot_seg, s1_rows, s1_masks, s2_rows, s2_masks, "A", cfg["e5_taxonomy"],
    )
    assert e2["reconstructs_unseg_bit_exact"] is True
    assert sum(e2["unseg_disjoint_px"][c] for c in E2_UNSEG_CAUSE_ORDER) == e2["unseg_px"]
    # Hole B (6x6 = 36 px) is caught in unseg_internal_hole_editable; Hole A has T1 overlap!
    assert e2["unseg_disjoint_px"]["unseg_internal_hole_editable"] >= 36
    # Box extends x=60..70, y=40..45 -> inside editable box outside mask > 0
    assert e2["unseg_disjoint_px"]["unseg_inside_editable_box_outside_mask"] > 0
    # S2 recovers exactly the 20x20=400 px unknown:building house!
    assert int(e2["s2_recov_light_mask"].sum()) == 400
    assert int(e2["s2_recov_mask"].sum()) == 400

    e4 = audit_mask_quality_and_holes(
        s1_rows, s1_masks, s2_rows, s2_masks, ui, prot_seg, caps, "A",
        {"t1_radius_factor": 0.004, "t1_radius_min": 2}, cfg["e4_mask_quality"],
    )
    cats = {hr["hole_category"] for hr in e4["hole_records"]}
    assert "hole_suspected_sam2_miss" in cats
    # Hole B (36 px) recovered cleanly, Hole A NOT recovered (protected!)
    assert int(e4["verified_miss_holes_light_mask"].sum()) == 36
    assert not np.any(e4["verified_miss_holes_mask"] & (ui | prot_seg))


def test_e3_stratified_horvitz_thompson_and_e6_zero_double_counting():
    cfg = _cfg()
    h, w = 100, 100
    unseg = np.zeros((h, w), dtype=bool)
    unseg[0:50, 0:60] = True    # Large CC: 3000 px
    unseg[80:90, 80:90] = True  # Small CC: 100 px

    samp = sample_unsegmented_stratified_points(unseg, "A01", "src1", cfg["e3_unsegmented_sampling"], root_seed=42)
    assert samp["unseg_px"] == 3100
    assert samp["large_px"] == 3000 and samp["small_px"] == 100
    assert samp["n_sampled_large"] == 9 and samp["n_sampled_small"] == 3
    # Sum of point pixel weights MUST equal exact unseg_px!
    assert abs(sum(p["point_pixel_weight"] for p in samp["points"]) - 3100.0) < 1e-6

    # Annotate all large points as building_house_storefront, all small as wall_fence
    anns = []
    for p in samp["points"]:
        anns.append({
            **p,
            "category": "building_house_storefront" if p["stratum"] == "large" else "wall_fence",
            "confidence": "high",
        })
    slot_info = {"A01": {"condition": "A", "group": "Tail", "non_ui_px": 10000, "unseg_px": 3100}}
    ht = estimate_e3_horvitz_thompson(anns, slot_info, bootstrap_resamples=200, bootstrap_seed=42)
    r0 = ht["per_slot"][0]
    assert abs(r0["building_house_storefront_est_px"] - 3000.0) < 1e-6
    assert abs(r0["wall_fence_est_px"] - 100.0) < 1e-6
    assert sum(r0[f"{c}_est_px"] for c in E3_CATEGORIES) == 3100.0

    # E6 zero double-counting check: suppose 310 px of unseg is ALREADY in S3 verified holes!
    e2_rec = {
        "A01": {
            "non_ui_px": 10000, "unseg_px": 3100, "L_px": 2000, "R_px": 1000,
            "s1_recov_px": 0, "s2_recov_light_px": 500, "s2_recov_road_px": 0, "s2_recov_sky_px": 0,
            "s3_hole_light_px": 310, "s3_hole_road_px": 0, "s3_hole_sky_px": 0, "s3_hole_in_unseg_px": 310,
        }
    }
    e6 = compute_recoverability_scenarios(
        {"A01": {"condition": "A", "group": "Tail"}},
        e2_rec, {"A01": r0}, bootstrap_resamples=200, bootstrap_seed=42,
    )
    row = e6["per_slot"][0]
    # S5_cons = S2(500) + S3(310) + ((3100-310)/3100)*S4_cons(3000) = 500 + 310 + 0.9*3000 = 3510 px (0.351)
    assert abs(row["S5_cons_recov_frac"] - 0.351) < 1e-6
    # S5_opt = 500 + 310 + 0.9*(3000+100) = 3600 px (0.360) — strictly <= (S2 + unseg) / non_ui!
    assert abs(row["S5_opt_recov_frac"] - 0.360) < 1e-6
    assert row["S5_opt_total_potential_edit_frac"] <= 1.0


def test_e7_normal_cos_sim_scale_degeneracy_proof():
    """Verify mathematically that Round 11.0 unscaled normal_cos_sim collapses to ~1.0 even on a 90-degree corner."""
    h, w = 100, 100
    ui = np.zeros((h, w), dtype=bool)
    # Create a steep depth ramp on the left (wall) and flat plane on the right (floor) in [0, 1]
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    depth = np.where(xx < 0.5, xx * 0.8, 0.4 + 0.0 * yy).astype(np.float32)
    lit = np.zeros((h, w), dtype=bool)
    lit[10:90, 10:40] = True   # sloped plane
    shade = np.zeros((h, w), dtype=bool)
    shade[10:90, 60:90] = True  # orthogonal flat plane

    diag = audit_depth_normal_scale_degeneracy(depth, ui, lit_mask=lit, shade_mask=shade)
    # Unscaled normal collapses to ~0.9999+ even across genuinely different slopes!
    assert diag["pair_cos_unscaled"] > 0.9999
    # Resolution-scaled normal properly distinguishes the two planes!
    assert diag["pair_cos_res_scaled"] < 0.85
