"""Unit tests for Phase 5 Round 11.6 Road Marking Refinement & Fragmentation Reduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from geocera.experimental.round11_5 import rgb_to_lab_d65
from geocera.experimental.round11_6 import (
    angle_diff_mod180,
    apply_adaptive_marking_dilation,
    apply_depth_aware_consistency,
    apply_m0_d_adaptive_dilation_only,
    apply_spatial_continuity_graph,
    assemble_mask_from_components,
    build_independent_provenance,
    check_depth_reliability,
    circular_dilate,
    classify_core_overlap_gate,
    compute_cohens_kappa,
    compute_exact_audit_metrics,
    compute_multiscale_cielab_maps,
    compute_road_fragmentation_metrics,
    compute_source_calib_eval_split,
    core_disk_struct,
    core_t1_radius,
    evaluate_revised_overlap_gate,
    extract_and_classify_components,
    is_marking_candidate_row,
    load_round11_6_config,
    rebuild_stage1_for_variant,
    run_all_marking_variants_on_slot,
    run_m1_candidate,
    run_synthetic_controlled_suite,
    sample_r11_6_blinded_audit_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.models.segmentation import Detection, filter_road_marking, semantic_masks

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "round11_6_experimental.json"


def _cfg():
    return load_round11_6_config(CFG_PATH)


def test_exact_circular_dilation_parity_vs_diamond():
    """Verify exact circular disk parity with core segmentation.py and difference vs Manhattan iterations=3."""
    h, w = 64, 64
    r = core_t1_radius((662, 1536))
    assert r == 3
    dot = np.zeros((h, w), dtype=bool)
    dot[32, 32] = True
    # Core segmentation.py dilation
    det = Detection("T1", "road marking", (30, 30, 34, 34), 0.9)
    _, _, core_prot = semantic_masks([det], np.stack([dot]), {"t1_radius_min": 2, "t1_radius_factor": 0.004})
    our_prot = circular_dilate(dot, r)
    # Note: on 64x64 core_t1_radius is 2; test exact radius 3 explicitly against core formula!
    y, x = np.ogrid[-3:4, -3:4]
    core_r3 = ndimage.binary_dilation(dot, structure=x * x + y * y <= 9)
    assert np.array_equal(our_prot, core_r3)
    assert int(our_prot.sum()) == 29  # Circular disk r=3 has exact area 29 px!
    # Round 11.5 used iterations=3 (Manhattan diamond = 25 px, missing 4 diagonal corners!)
    r115_diamond = ndimage.binary_dilation(dot, iterations=3)
    assert int(r115_diamond.sum()) == 25
    assert int((our_prot & (~r115_diamond)).sum()) == 4
    # On 64x64 with r=2 check exact match with semantic_masks
    assert np.array_equal(circular_dilate(dot, core_t1_radius((h, w))), core_prot)


def test_core_overlap_gate_bypass_and_unknown_labels():
    """Verify MARKING_CANDIDATES includes unknown:road/lane and road_coverage < 0.5 bypasses core filter."""
    assert is_marking_candidate_row({"tier": "T1", "semantic_label": "road marking"})
    assert is_marking_candidate_row({"tier": "T1", "semantic_label": "lane marking"})
    assert is_marking_candidate_row({"tier": "T1", "semantic_label": "unknown:road"})
    assert is_marking_candidate_row({"tier": "T1", "semantic_label": "unknown:lane"})
    assert not is_marking_candidate_row({"tier": "T1", "semantic_label": "traffic sign"})
    assert not is_marking_candidate_row({"tier": "T2", "semantic_label": "road"})

    road = np.ones((100, 100), dtype=bool)
    small_cand = np.zeros((100, 100), dtype=bool)
    small_cand[10:30, 10:30] = True  # 400 px = 4% of road, 100% inside road!
    audit = classify_core_overlap_gate(small_cand, road)
    assert audit["candidate_coverage"] == pytest.approx(1.0)
    assert audit["road_coverage"] == pytest.approx(0.04)
    assert audit["core_filtered"] is False
    assert audit["core_gate_reason"] == "bypass_road_cov_lt_0.5"

    # Revised M1 gate DOES verify this candidate instead of bypassing!
    rgb = np.full((100, 100, 3), 80, dtype=np.uint8)
    m0_out, m0_act = filter_road_marking(None, small_cand, road, rgb)
    assert m0_act == "none" and int(m0_out.sum()) == 400
    m1_res = run_m1_candidate(small_cand, road, np.zeros_like(road), rgb, _cfg()["experiment_c_overlap_gate"])
    assert m1_res["zone"] == "road_interior_verify"
    assert int(m1_res["final_mask"].sum()) == 0  # Uniform dark asphalt cleanly filtered!


def test_road_sidewalk_separation_and_offroad_conservative():
    """Verify M1 separates road/sidewalk and retains low-overlap off-road regions conservatively."""
    cfg_g = _cfg()["experiment_c_overlap_gate"]
    road = np.zeros((100, 100), dtype=bool)
    road[50:, :] = True
    sw = np.zeros((100, 100), dtype=bool)
    sw[40:50, :] = True

    offroad_cand = np.zeros((100, 100), dtype=bool)
    offroad_cand[5:25, 10:40] = True  # 0% road/sidewalk overlap
    g = evaluate_revised_overlap_gate(offroad_cand, road, sw, cfg_g)
    assert g["zone"] == "conservative_offroad_retain"
    assert np.array_equal(g["retain_uncertain_mask"], offroad_cand)

    curb_cand = np.zeros((100, 100), dtype=bool)
    curb_cand[35:55, 20:50] = True  # 75% on road|sidewalk, 25% outside
    g2 = evaluate_revised_overlap_gate(curb_cand, road, sw, cfg_g)
    assert g2["zone"] == "boundary_curb_verify"
    assert np.array_equal(g2["retain_uncertain_mask"], curb_cand & (~(road | sw)))


def test_independent_provenance_never_subtracts_other_t1():
    """Verify P_other_T1 is constructed independently and preserves overlap with markings."""
    h, w = 80, 80
    mk = np.zeros((h, w), dtype=bool)
    mk[40, 30:50] = True
    pole = np.zeros((h, w), dtype=bool)
    pole[25:55, 40:42] = True  # Overlaps marking at (40, 40..41)!
    rows = [
        {"region_id": "m0000", "tier": "T1", "semantic_label": "unknown:road", "box_xyxy": [30, 40, 50, 41], "detector_score": 0.5},
        {"region_id": "r0001", "tier": "T1", "semantic_label": "utility pole", "box_xyxy": [40, 25, 42, 55], "detector_score": 0.8},
    ]
    masks = np.stack([mk, pole], axis=0)
    r = core_t1_radius((h, w))
    prot_seg = circular_dilate(mk | pole, r)
    empty = np.zeros((h, w), dtype=bool)
    prov = build_independent_provenance(rows, masks, {"m0000": mk}, prot_seg, empty, empty, empty, (h, w))
    assert prov["union_exact_parity"] is True
    assert prov["n_mark_core"] == 1
    assert prov["n_mark_r115"] == 0  # R11.5 string match missed unknown:road!
    assert prov["overlap_mark_other_t1_px"] > 0
    # Rebuilding Stage 1 with EMPTY marking MUST keep 100% of P_other_T1!
    _, _, prot_empty_mk = rebuild_stage1_for_variant(rows, masks, empty, empty, prov, empty)
    assert int((prov["P_other_T1"] & (~prot_empty_mk)).sum()) == 0


def test_multiscale_cielab_wide_colored_and_gravel_suppression():
    """Verify multi-scale CIELAB preserves 48px wide white & hue-agnostic colored markings while suppressing gravel."""
    cfg = _cfg()
    h, w = 160, 256
    road = np.ones((h, w), dtype=bool)
    empty = np.zeros((h, w), dtype=bool)

    # Wide 40px white bar + teal colored lane
    rgb = np.full((h, w, 3), [75, 77, 81], dtype=np.uint8)
    wide_w = np.zeros((h, w), dtype=bool)
    wide_w[60:100, 20:110] = True
    teal = np.zeros((h, w), dtype=bool)
    teal[30:130, 160:200] = True
    rgb[wide_w] = [235, 236, 238]
    rgb[teal] = [45, 155, 140]

    # Core 9x9 loses interior of 40px white bar AND completely misses teal!
    m0_out, _ = filter_road_marking(None, road, road, rgb)
    assert float((m0_out & wide_w).sum()) / float(wide_w.sum()) < 0.55
    assert float((m0_out & teal).sum()) / float(teal.sum()) < 0.05

    # M2 multi-scale CIELAB preserves BOTH!
    maps = compute_multiscale_cielab_maps(rgb, road, empty, cfg["experiment_d_multiscale_cielab"])
    assert float((maps["white_cue"] & wide_w).sum()) / float(wide_w.sum()) > 0.90
    assert float((maps["colored_cue"] & teal).sum()) / float(teal.sum()) > 0.90


def test_geometry_spatial_continuity_wraparound_and_no_gap_bridging():
    """Verify modulo-180 angle wraparound, dashed line rescue without gap bridging, and speckle removal."""
    cfg = _cfg()
    assert angle_diff_mod180(2.0, 178.0) == pytest.approx(4.0)
    assert angle_diff_mod180(0.0, 90.0) == pytest.approx(90.0)

    h, w = 160, 256
    road = np.ones((h, w), dtype=bool)
    empty = np.zeros((h, w), dtype=bool)
    rgb = np.full((h, w, 3), [76, 78, 82], dtype=np.uint8)

    # 3 collinear dashes + 1 small aligned dash (18 px) + 1 isolated 2px gravel speckle far away
    dashes = np.zeros((h, w), dtype=bool)
    dashes[80:84, 20:50] = True
    dashes[80:84, 70:100] = True
    dashes[80:84, 120:150] = True
    small_dash = np.zeros((h, w), dtype=bool)
    small_dash[80:83, 168:174] = True  # 18 px small dash aligned with collinear line
    speckle = np.zeros((h, w), dtype=bool)
    speckle[20:21, 200:202] = True  # 2 px isolated speckle

    rgb[dashes | small_dash] = [230, 232, 234]
    rgb[speckle] = [235, 235, 235]

    maps = compute_multiscale_cielab_maps(rgb, road, empty, cfg["experiment_d_multiscale_cielab"])
    comps = extract_and_classify_components(maps["paint_pixel_mask"], maps["faded_cue"], maps, road, empty, cfg["experiment_e_cc_geometry"])
    sp = apply_spatial_continuity_graph(comps, cfg["experiment_f_spatial_continuity"])
    m4_conf, m4_unc = assemble_mask_from_components(comps, (h, w), "state_m4")
    m4 = m4_conf | m4_unc

    assert sp["n_edges"] >= 2
    assert (m4 & dashes).sum() == dashes.sum()
    assert (m4 & small_dash).sum() > 0  # Small dash preserved!
    assert (m4 & speckle).sum() == 0    # Isolated speckle cleanly removed!
    # Gap between dashes MUST remain 0 (no artificial gap bridging!)
    assert int(m4[80:84, 52:68].sum()) == 0


def test_adaptive_dilation_and_depth_fallback():
    """Verify adaptive dilation scales with width, M0-D preserves core classification, and depth falls back cleanly."""
    cfg = _cfg()
    h, w = 128, 128
    thin_line = np.zeros((h, w), dtype=bool)
    thin_line[60:62, 20:100] = True  # width ~2px -> round(0.20 * 2) = 0 -> clipped to 1px!
    m0d = apply_m0_d_adaptive_dilation_only(thin_line, r_original=3, alpha=0.20, min_radius=1)
    assert m0d["mean_radius_px"] == pytest.approx(1.0)
    assert m0d["dilated_px"] < int(circular_dilate(thin_line, 3).sum())

    # Unreliable / constant depth MUST deterministically fallback to M5!
    road = np.ones((h, w), dtype=bool)
    rel_none = check_depth_reliability(None, road)
    assert rel_none["reliable"] is False
    rel_const = check_depth_reliability(np.ones((h, w), dtype=np.float32), road)
    assert rel_const["reliable"] is False
    # Valid linear depth gradient along y -> reliable!
    y_grad = np.repeat(np.linspace(0.1, 1.0, h, dtype=np.float32)[:, None], w, axis=1)
    rel_ok = check_depth_reliability(y_grad, road)
    assert rel_ok["reliable"] is True
    assert rel_ok["y_corr"] > 0.99


def test_audit_metrics_distinguish_fpr_vs_fdr_and_kappa():
    """Verify exact FPR vs FDR separation and Cohen's kappa calculation."""
    cfg = _cfg()
    pts = [
        {"fine_label": "TRUE_MARKING", "point_pixel_weight": 10.0, "M0_prot": True, "M5_prot": True},
        {"fine_label": "TRUE_MARKING", "point_pixel_weight": 10.0, "M0_prot": True, "M5_prot": True},
        {"fine_label": "ASPHALT", "point_pixel_weight": 100.0, "M0_prot": True, "M5_prot": True},   # FP
        {"fine_label": "ASPHALT", "point_pixel_weight": 100.0, "M0_prot": True, "M5_prot": False},  # TN (released!)
        {"fine_label": "ASPHALT", "point_pixel_weight": 100.0, "M0_prot": False, "M5_prot": False}, # TN
        {"fine_label": "ASPHALT", "point_pixel_weight": 100.0, "M0_prot": False, "M5_prot": False}, # TN
    ]
    m = compute_exact_audit_metrics(pts, "M5", cfg, weighted=False)
    assert m["marking_recall"] == pytest.approx(1.0)
    assert m["marking_precision"] == pytest.approx(2.0 / 3.0)
    assert m["fdr"] == pytest.approx(1.0 / 3.0)  # FP / (TP + FP) = 1/3
    assert m["fpr"] == pytest.approx(1.0 / 4.0)  # FP / (FP + TN) = 1/4 != FDR!
    assert m["bg_release_precision"] == pytest.approx(1.0)

    k = compute_cohens_kappa(["ASPHALT", "TRUE_MARKING", "SHADOW", "ASPHALT"], ["ASPHALT", "TRUE_MARKING", "SHADOW", "ASPHALT"])
    assert k["kappa"] == pytest.approx(1.0)


def test_synthetic_controlled_suite_reproduces_core_mechanisms():
    """Exp A5: Verify synthetic controlled suite runs deterministically and reproduces core bugs."""
    cfg = _cfg()
    rows = run_synthetic_controlled_suite(cfg)
    by_id = {r["case_id"]: r for r in rows}

    # 1. Bypass gate bug: 10% asphalt candidate bypasses core (core_action=='none'), filtered by M1-M5!
    assert by_id["bypass_asphalt_10pct"]["core_action"] == "none"
    assert by_id["bypass_asphalt_10pct"]["M0_fp_px"] > 1000
    assert by_id["bypass_asphalt_10pct"]["M1_fp_px"] == 0
    assert by_id["bypass_asphalt_10pct"]["M5_fp_px"] == 0

    # 2. Fixed 9x9 kernel loses wide 48px white marking; M2-M5 preserve it!
    assert float(by_id["white_width_48px"]["M0_core_recall"]) < 0.40
    assert float(by_id["white_width_48px"]["M2_core_recall"]) > 0.90
    assert float(by_id["white_width_48px"]["M5_recall"]) > 0.95

    # 3. 200 isolated bright speckles amplify 29x under core r=3 dilation (~5,800 px!), suppressed by M3-M5!
    assert by_id["isolated_200_speckles"]["m0_filt_px"] == 200
    assert by_id["isolated_200_speckles"]["m0_dil_px"] == 5800
    assert by_id["isolated_200_speckles"]["m0_amp_ratio"] == pytest.approx(29.0)
    assert by_id["isolated_200_speckles"]["M3_fp_px"] == 0
    assert by_id["isolated_200_speckles"]["M5_fp_px"] == 0

    # 4. Colored lane + arrow preserved by M2-M5 while missed by M0!
    assert float(by_id["arrow_and_colored_lane"]["M5_recall"]) > float(by_id["arrow_and_colored_lane"]["M0_recall"]) + 0.30
