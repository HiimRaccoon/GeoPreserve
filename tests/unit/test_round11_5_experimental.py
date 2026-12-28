"""Unit tests for Phase 5 Round 11.5 experimental module (Guards, C2 Fragmentation, Scene Eligibility, Audit)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from geocera.experimental.round11_5 import (
    analyze_road_fragmentation,
    apply_r11_5_post_xai_guard,
    build_road_paint_guard_cielab,
    build_sky_support_mask,
    build_text_guard_from_polygons,
    classify_scene_eligibility,
    filter_and_rasterize_thin_segments,
    load_round11_5_config,
    rgb_to_lab_d65,
    sample_r11_5_blinded_audit_points,
    t1_dilation_radius_px,
    verify_r11_5_post_xai_invariants,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def test_post_xai_guard_monotonic_invariants():
    caps_v4 = np.array([[KEEP, CAP_LIGHT, INPAINT], [KEEP, CAP_LIGHT, INPAINT]], dtype=np.uint8)
    u_guard = np.array([[True, False, False], [False, False, False]], dtype=bool)
    extra = np.array([[True, True, True], [False, False, False]], dtype=bool)
    caps_new = apply_r11_5_post_xai_guard(caps_v4, extra, u_guard)
    inv = verify_r11_5_post_xai_invariants(caps_v4, caps_new, extra, u_guard)
    assert inv["all_invariants_pass"] is True
    assert inv["k_to_lr_px"] == 0
    assert inv["ui_changed_px"] == 0
    assert inv["newly_locked_L_px"] == 1
    assert inv["newly_locked_R_px"] == 1


def test_text_guard_dilation_and_threshold_sensitivity():
    h, w = 200, 400
    assert t1_dilation_radius_px(662, 1536) == 3
    u_guard = np.zeros((h, w), dtype=bool)
    u_guard[0:30, 0:60] = True
    polys = [
        [[100, 50], [160, 50], [160, 70], [100, 70]],  # valid score 0.85
        [[200, 50], [240, 50], [240, 70], [200, 70]],  # borderline score 0.55
        [[5, 5], [50, 5], [50, 25], [5, 25]],          # inside UI -> must skip
        [[0, 0], [390, 0], [390, 190], [0, 190]],      # oversized whole-image -> must skip
    ]
    scores = [0.85, 0.55, 0.95, 0.90]
    r0 = build_text_guard_from_polygons(polys, scores, h, w, u_guard, box_thresh=0.60, dilation_px=0)
    r3 = build_text_guard_from_polygons(polys, scores, h, w, u_guard, box_thresh=0.60, dilation_px=3)
    r55 = build_text_guard_from_polygons(polys, scores, h, w, u_guard, box_thresh=0.50, dilation_px=0)
    assert r0["n_kept_polys"] == 1
    assert r0["n_ui_skipped"] == 1
    assert r0["n_oversize_skipped"] == 1
    assert r3["guard_px"] > r0["guard_px"]
    assert r55["n_kept_polys"] == 2
    assert not (r3["guard_mask"] & u_guard).any()


def test_thin_structure_ridge_separates_wire_from_step_edge():
    cfg = load_round11_5_config(Path("configs/round11_5_experimental.json"))["experiment_b_thin_structure_guard"]
    h, w = 120, 200
    # Bright sky with a dark 1-px horizontal wire at y=30 and a roof step-edge at y=80
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)
    rgb[29:32, 20:180] = 35   # dark thin wire on bright sky (ridge!)
    rgb[80:, :] = 40          # roof step edge (dark below, bright above)
    sky_mask = np.zeros((h, w), dtype=bool)
    sky_mask[:80, :] = True
    u_guard = np.zeros((h, w), dtype=bool)
    sky_sup = build_sky_support_mask(sky_mask, u_guard, collar_frac=0.05)

    segs = np.array([
        [20.0, 30.0, 180.0, 30.0],  # true wire
        [20.0, 80.0, 180.0, 80.0],  # roof step edge
    ], dtype=np.float32)
    res = filter_and_rasterize_thin_segments(segs, rgb, sky_sup, u_guard, cfg, radius_px=2, apply_ridge_filter=True)
    assert res["n_kept_segments"] == 1
    assert res["n_step_edge_rejected"] == 1
    assert res["guard_mask"][30, 100]
    assert not res["guard_mask"][80, 100]


def test_road_paint_guard_and_fragmentation_diagnostic():
    cfg = load_round11_5_config(Path("configs/round11_5_experimental.json"))["experiment_c_road_paint_and_fragmentation"]
    h, w = 160, 240
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    # Draw white lane stripe and cyan/yellow colored curb stripe on road
    rgb[75:81, 30:190] = (235, 235, 235)
    rgb[120:127, 40:180] = (230, 190, 30)
    road = np.zeros((h, w), dtype=bool)
    road[40:150, 10:230] = True
    g3 = np.zeros((h, w), dtype=bool)
    u_guard = np.zeros((h, w), dtype=bool)

    res = build_road_paint_guard_cielab(rgb, road, g3, u_guard, cfg["c1_paint_guard"])
    assert res["paint_extra_mask"][78, 100]
    assert res["paint_extra_mask"][123, 100]
    assert not res["paint_extra_mask"][55, 100]

    # C2 fragmentation diagnostic
    caps_v4 = np.full((h, w), KEEP, dtype=np.uint8)
    caps_v4[road] = INPAINT
    orig_t1_m = np.zeros((h, w), dtype=bool)
    orig_t1_m[50:56, 50:56] = True  # low-contrast gravel micro-hole
    caps_v4[orig_t1_m] = KEEP
    frag = analyze_road_fragmentation(
        rgb, road, caps_v4, orig_t1_m, np.zeros_like(road), np.zeros_like(road),
        np.zeros_like(road), g3, res["paint_extra_mask"], u_guard, cfg["c2_fragmentation_diagnostic"],
    )
    assert frag["keep_cc_count"] == 1
    assert frag["origin_orig_t1_marking_cc"] == 1
    assert frag["diag_asphalt_microhole_cc"] == 1


def test_scene_eligibility_and_blinded_sampler():
    cfg = load_round11_5_config(Path("configs/round11_5_experimental.json"))
    rules = cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"]
    # Dense forest outdoor (sky=0, yet s_out >> s_in and indoor_ade=0) MUST stay open_outdoor!
    r_forest = classify_scene_eligibility(0.05, 0.22, 0.12, 0.14, {"sky_frac": 0.0, "road_frac": 0.15, "indoor_ade_frac": 0.0, "overhead_ade_frac": 0.0}, rules)
    assert r_forest["d3_scene_type"] == "open_outdoor"
    assert r_forest["elig_B"] == "eligible"

    # Indoor museum -> ineligible for all A/B/C/D
    r_in = classify_scene_eligibility(-0.05, 0.14, 0.21, 0.16, {"sky_frac": 0.0, "road_frac": 0.0, "indoor_ade_frac": 0.45, "overhead_ade_frac": 0.12}, rules)
    assert r_in["d3_scene_type"] == "indoor"
    assert all(r_in[f"elig_{c}"] == "ineligible" for c in ("A", "B", "C", "D"))

    # Underpass -> eligible A/C/D, ineligible B
    r_up = classify_scene_eligibility(0.02, 0.16, 0.12, 0.20, {"sky_frac": 0.02, "road_frac": 0.30, "indoor_ade_frac": 0.0, "overhead_ade_frac": 0.25}, rules)
    assert r_up["d3_scene_type"] == "underpass"
    assert r_up["elig_B"] == "ineligible" and r_up["elig_D"] == "eligible"

    # Stratified blinded audit sampler returns exact 10 deterministic points
    h, w = 100, 150
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    caps = np.full((h, w), CAP_LIGHT, dtype=np.uint8)
    u = np.zeros((h, w), dtype=bool)
    tg = np.zeros((h, w), dtype=bool); tg[10:20, 10:30] = True
    wb = np.zeros((h, w), dtype=bool); wb[5:8, 40:90] = True
    pg = np.zeros((h, w), dtype=bool); pg[70:80, 20:80] = True
    rd = np.zeros((h, w), dtype=bool); rd[60:95, :] = True
    sk = np.zeros((h, w), dtype=bool); sk[:30, :] = True
    pts = sample_r11_5_blinded_audit_points("A01", rgb, caps, u, tg, wb, wb, pg, np.zeros_like(u), rd, sk, 42, cfg["independent_blinded_audit"])
    assert len(pts) == 10
    assert sorted(p["point_index"] for p in pts) == list(range(1, 11))
    assert all(p["point_pixel_weight"] > 0 for p in pts)
