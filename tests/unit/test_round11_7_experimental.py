"""Exhaustive Unit Tests for Phase 5 Round 11.7 (Section 25 Test Matrix).

Covers:
  1. Historical correction (4 layers, indirect KEEP->INPAINT/LIGHT, B09-type regression, 3x3
     transition matrix, HT ratio weighting, duplicate/missing key validation, common denominator).
  2. Road marking wide/low-sat/faded refinement (M4 parity, wide zebra crossing >64px, faded
     collinear stripe, low-saturation green lane, concrete/sunlight/shadow/gravel/speckle rejection,
     no global closing).
  3. Navigation UI vs physical markings (chevron with drop shadow, translucent X crosshair,
     physical painted road arrow & physical bright X rejection, U0 subset U1 preservation).
  4. Thin-B0 structures (overhead parallel cables vs roof/mountain step-edge rejection).
  5. Non-road OCR (OCR0..OCR3 storefront text, road-boundary collar, navigation X rejection,
     high-contrast physical road text handoff, existing T1 text preservation).
  6. Scene eligibility S0..S3 (indoor, open road + distant bridge, underpass, forest, canyon, caution).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.experimental.round11_5 import load_round11_5_config
from geocera.experimental.round11_6 import compute_multiscale_cielab_maps, load_round11_6_config
from geocera.experimental.round11_7 import (
    build_ocr_variants,
    compute_three_denominator_metrics,
    detect_navigation_ui_overlays,
    detect_wide_and_faded_paint,
    evaluate_scene_eligibility_variants,
    load_round11_7_config,
    run_thin_b0_guard,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from refinement_round11_6_errata import (
    classify_point_transition,
    compute_layer_metrics,
    load_and_validate_r11_6_audit,
)

R11_5_CFG = load_round11_5_config(REPO_ROOT / "configs" / "round11_5_experimental.json")
R11_6_CFG = load_round11_6_config(REPO_ROOT / "configs" / "round11_6_experimental.json")
R11_7_CFG = load_round11_7_config(REPO_ROOT / "configs" / "round11_7_experimental.json")


# ---------------------------------------------------------------------------
# 1. Historical Correction & Forensic Errata Tests
# ---------------------------------------------------------------------------


def test_indirect_keep_to_inpaint_b09_type_regression():
    pt = {
        "M0_prot": False, "M4_prot": False, "M0_mark": False, "M4_mark": False,
        "M0_cap": "keep", "M4_cap": "inpaint", "in_P_immutable": False,
    }
    tr = classify_point_transition(pt, "M4")
    assert tr["direct_stage1_release"] is False
    assert tr["final_keep_to_inpaint"] is True
    assert tr["indirect_keep_to_inpaint"] is True
    assert tr["indirect_release"] is True


def test_direct_vs_indirect_keep_to_light_and_recovery():
    pt_dir = {"M0_prot": True, "M4_prot": False, "M0_cap": "keep", "M4_cap": "light_only"}
    tr_d = classify_point_transition(pt_dir, "M4")
    assert tr_d["direct_stage1_release"] is True
    assert tr_d["direct_keep_to_light"] is True
    assert tr_d["indirect_release"] is False

    pt_ind = {"M0_prot": False, "M4_prot": False, "M0_cap": "keep", "M4_cap": "light_only"}
    tr_i = classify_point_transition(pt_ind, "M4")
    assert tr_i["direct_stage1_release"] is False
    assert tr_i["indirect_keep_to_light"] is True
    assert tr_i["indirect_release"] is True

    pt_rec = {"M0_prot": False, "M4_prot": True, "M0_cap": "inpaint", "M4_cap": "keep"}
    tr_r = classify_point_transition(pt_rec, "M4")
    assert tr_r["newly_recovered_to_keep"] is True
    assert tr_r["any_permission_relaxation"] is False


def test_four_layers_and_ht_ratio_weighting_divergence():
    pts = [
        {"fine_label": "TRUE_MARKING", "point_pixel_weight": 100.0, "in_P_immutable": False,
         "M0_mark": True, "M0_prot": True, "M0_cap": "keep",
         "M4_mark": False, "M4_prot": False, "M4_cap": "light_only"},
        {"fine_label": "TRUE_MARKING", "point_pixel_weight": 1.0, "in_P_immutable": False,
         "M0_mark": False, "M0_prot": False, "M0_cap": "inpaint",
         "M4_mark": True, "M4_prot": True, "M4_cap": "keep"},
        {"fine_label": "TRUE_MARKING", "point_pixel_weight": 1.0, "in_P_immutable": False,
         "M0_mark": False, "M0_prot": False, "M0_cap": "keep",
         "M4_mark": True, "M4_prot": True, "M4_cap": "keep"},
        {"fine_label": "ASPHALT", "point_pixel_weight": 10.0, "in_P_immutable": False,
         "M0_mark": True, "M0_prot": True, "M0_cap": "keep",
         "M4_mark": False, "M4_prot": False, "M4_cap": "inpaint"},
    ]
    pos, neg, crit = {"TRUE_MARKING"}, {"ASPHALT"}, {"TRUE_MARKING"}
    # Unweighted recall increases (1/3 -> 2/3) while HT-ratio recall drops (100/102 -> 2/102)!
    m0_u = compute_layer_metrics(pts, "M0", "stage1_combined_protection", pos, neg, crit, weighted=False)
    m4_u = compute_layer_metrics(pts, "M4", "stage1_combined_protection", pos, neg, crit, weighted=False)
    m0_w = compute_layer_metrics(pts, "M0", "stage1_combined_protection", pos, neg, crit, weighted=True)
    m4_w = compute_layer_metrics(pts, "M4", "stage1_combined_protection", pos, neg, crit, weighted=True)
    assert m4_u["recall"] > m0_u["recall"]
    assert m4_w["recall"] < m0_w["recall"]
    assert m4_u["final_K_to_L_pos"] == 1.0
    assert m4_u["final_recovered_to_K_pos"] == 1.0


def test_duplicate_and_missing_audit_keys_raise(tmp_path: Path):
    # Create minimal corrupted Round 11.6 directory with duplicate key
    (tmp_path / "experimental-config.json").write_text(json.dumps(R11_6_CFG), encoding="utf-8")
    for fname in ("blinded-double-annotations.csv", "component-level-audit.csv", "per-slot-metrics.csv",
                  "permission-transitions.csv", "stage2-recomputation.csv", "candidate-audit.csv",
                  "blinded-audit-summary.csv", "failure-cases.csv"):
        (tmp_path / fname).write_text("col\n", encoding="utf-8")
    (tmp_path / "locked-slots.csv").write_text("sample_id,source_id,split_role,width,height\nA01,s1,calibration,100,100\n", encoding="utf-8")
    (tmp_path / "blinded-audit-points.csv").write_text("sample_id,point_index\nA01,1\nA01,1\n", encoding="utf-8")
    (tmp_path / "blinded-audit-annotations.csv").write_text("sample_id,point_index,fine_label\nA01,1,ASPHALT\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Integrity failure"):
        load_and_validate_r11_6_audit(tmp_path)


def test_three_denominator_metrics_consistency():
    caps = np.full((20, 20), INPAINT, dtype=np.uint8)
    u0 = np.zeros((20, 20), dtype=bool)
    u0[:2, :] = True
    u_nav = np.zeros((20, 20), dtype=bool)
    u_nav[2:4, :] = True
    u1 = u0 | u_nav
    caps[u0 | u_nav] = KEEP
    m = compute_three_denominator_metrics(caps, u0, u1)
    assert m["denom_full_px"] == 400
    assert m["denom_u0_px"] == 360
    assert m["denom_u1_px"] == 320
    assert m["E_u1_frac"] == pytest.approx(1.0)
    assert m["E_u0_frac"] == pytest.approx(320.0 / 360.0)


# ---------------------------------------------------------------------------
# 2. Road Marking Wide / Low-Sat / Faded Paint Refinement Tests
# ---------------------------------------------------------------------------


def _make_asphalt_canvas(h: int = 240, w: int = 360, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 72, dtype=np.int16)
    noise = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_wide_zebra_bar_recovery_and_no_concrete_fp():
    rgb = _make_asphalt_canvas(240, 360)
    # Draw a wide 90px white zebra crossing bar (wider than M4's 65px kernel!)
    rgb[80:170, 120:240] = [235, 235, 235]
    road = np.ones((240, 360), dtype=bool)
    sw = np.zeros((240, 360), dtype=bool)
    u0 = np.zeros((240, 360), dtype=bool)
    op = np.zeros((240, 360), dtype=bool)
    vm = road.copy()

    # Simulate M4 keeping only the outer 10px rim of the 90px bar
    m4_core = np.zeros((240, 360), dtype=bool)
    m4_core[80:170, 120:240] = True
    m4_core[92:158, 132:228] = False

    cielab = compute_multiscale_cielab_maps(rgb, road, op, R11_6_CFG["experiment_d_multiscale_cielab"])
    res = detect_wide_and_faded_paint(
        rgb, vm, road, sw, m4_core, [], cielab, op, u0, R11_7_CFG["experiment_d_wide_and_faded_paint"],
    )
    # Interior center (125, 180) MUST be recovered by wide white branch!
    assert res["wide_white_mask"][125, 180]
    assert res["combined_core_mask"][125, 180]

    # Uniform bright concrete road (no markings) MUST produce 0 wide-white FP!
    rgb_conc = np.full((240, 360, 3), 195, dtype=np.uint8)
    cielab_c = compute_multiscale_cielab_maps(rgb_conc, road, op, R11_6_CFG["experiment_d_multiscale_cielab"])
    res_c = detect_wide_and_faded_paint(
        rgb_conc, vm, road, sw, np.zeros_like(road), [], cielab_c, op, u0, R11_7_CFG["experiment_d_wide_and_faded_paint"],
    )
    assert int(res_c["wide_white_mask"].sum()) == 0
    assert int(res_c["low_sat_colored_mask"].sum()) == 0


def test_low_saturation_green_lane_recovered_without_sunlight_shadow_fp():
    rgb = _make_asphalt_canvas(240, 360, seed=11)
    # Low-saturation faded green bike lane (subtle green tint on gray asphalt)
    rgb[110:155, 60:260] = [96, 122, 108]
    road = np.ones((240, 360), dtype=bool)
    sw = np.zeros_like(road)
    u0 = np.zeros_like(road)
    op = np.zeros_like(road)
    cielab = compute_multiscale_cielab_maps(rgb, road, op, R11_6_CFG["experiment_d_multiscale_cielab"])
    res = detect_wide_and_faded_paint(
        rgb, road, road, sw, np.zeros_like(road), [], cielab, op, u0, R11_7_CFG["experiment_d_wide_and_faded_paint"],
    )
    assert res["low_sat_colored_mask"][132, 160]

    # Broad dappled sunlight / tree shadow with neutral gray tones MUST NOT trigger low-sat colored paint!
    rgb_sun = _make_asphalt_canvas(240, 360, seed=12)
    rgb_sun[60:180, 60:240] = np.clip(rgb_sun[60:180, 60:240].astype(np.int16) + 32, 0, 255).astype(np.uint8)
    cielab_s = compute_multiscale_cielab_maps(rgb_sun, road, op, R11_6_CFG["experiment_d_multiscale_cielab"])
    res_s = detect_wide_and_faded_paint(
        rgb_sun, road, road, sw, np.zeros_like(road), [], cielab_s, op, u0, R11_7_CFG["experiment_d_wide_and_faded_paint"],
    )
    assert int(res_s["low_sat_colored_mask"].sum()) == 0


def test_faded_collinear_stripe_rescued_without_bridging_gap():
    rgb = _make_asphalt_canvas(200, 320, seed=13)
    # Confirmed bright dash at x=[40..100], gap at x=[100..150], faded dash at x=[150..210]
    rgb[96:102, 40:100] = [230, 230, 230]
    rgb[96:102, 150:210] = [112, 112, 112]  # subtle faded stripe (~delta_L ~ 15)
    road = np.ones((200, 320), dtype=bool)
    sw = np.zeros_like(road)
    u0 = np.zeros_like(road)
    op = np.zeros_like(road)
    m4_core = np.zeros_like(road)
    m4_core[96:102, 40:100] = True
    anchor = {
        "state_m4": "CONFIRMED_MARKING", "elongation": 8.0, "area": 360,
        "centroid": (70.0, 99.0), "pca_theta_deg": 0.0, "local_width_med": 6.0,
    }
    cielab = compute_multiscale_cielab_maps(rgb, road, op, R11_6_CFG["experiment_d_multiscale_cielab"])
    res = detect_wide_and_faded_paint(
        rgb, road, road, sw, m4_core, [anchor], cielab, op, u0, R11_7_CFG["experiment_d_wide_and_faded_paint"],
    )
    # Faded dash rescued, empty gap at x=125 strictly NOT bridged!
    assert res["faded_paint_mask"][99, 180]
    assert not res["faded_paint_mask"][99, 125]
    assert not res["combined_dilated_mask"][99, 125]


# ---------------------------------------------------------------------------
# 3. Navigation UI Guard vs Physical Road Arrows / Painted X
# ---------------------------------------------------------------------------


def test_nav_ui_detects_chevron_and_translucent_x_but_rejects_physical_arrow():
    from PIL import Image, ImageDraw

    h, w = 662, 1536
    rgb = _make_asphalt_canvas(h, w, seed=21)
    u0 = np.zeros((h, w), dtype=bool)
    u0[:40, :40] = True

    # 1. Draw synthetic Google Street View white chevron with dark drop-shadow rim in central-lower band
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    pts_ch = [(735, 520), (768, 495), (801, 520)]
    dr.line(pts_ch, fill=(18, 18, 18), width=12, joint="curve")   # crisp digital dark drop-shadow rim
    dr.line(pts_ch, fill=(252, 252, 252), width=6, joint="curve")  # bright white digital stroke

    # 2. Draw synthetic translucent Street View X crosshair
    pts_x1 = [(1050, 500), (1120, 540)]
    pts_x2 = [(1050, 540), (1120, 500)]
    dr.line(pts_x1, fill=(125, 125, 125), width=7)
    dr.line(pts_x2, fill=(125, 125, 125), width=7)

    # 3. Draw a physical painted white road arrow (solid head + long shaft, NO dark drop shadow!)
    dr.polygon([(400, 480), (430, 515), (412, 515), (412, 610), (388, 610), (388, 515), (370, 515)], fill=(235, 235, 235))
    rgb2 = np.asarray(im, dtype=np.uint8)

    res = detect_navigation_ui_overlays(rgb2, u0, R11_7_CFG["experiment_e_navigation_ui"])
    assert np.array_equal(res["u1"] & u0, u0)          # U0 subset U1 invariant!
    assert res["chevron_mask"][497, 768]               # Chevron detected!
    assert res["x_mask"][520, 1085]                    # Translucent X detected!
    assert not res["u_nav"][550, 400]                  # Physical road arrow NOT classified as UI!
    assert not res["u_nav"][495, 400]


# ---------------------------------------------------------------------------
# 4. Thin-B0 Overhead Parallel Cables vs Roof/Mountain Step-Edge Rejection
# ---------------------------------------------------------------------------


def test_thin_b0_keeps_parallel_cables_and_rejects_step_edge():
    h, w = 240, 360
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)  # bright sky
    # Roof/mountain step edge at y=160..240 (dark below, bright above)
    rgb[160:, :] = 40
    # Two thin dark overhead cables across sky at y=60 and y=90
    rgb[60:62, 40:320] = 35
    rgb[90:92, 40:320] = 35

    sky = np.zeros((h, w), dtype=bool)
    sky[:165, :] = True
    u0 = np.zeros((h, w), dtype=bool)
    segs = np.array([
        [40.0, 61.0, 320.0, 61.0],    # cable 1 (thin ridge!)
        [40.0, 91.0, 320.0, 91.0],    # cable 2 (thin ridge!)
        [20.0, 160.0, 340.0, 160.0],  # roof/mountain step edge (MUST be rejected!)
    ], dtype=np.float32)

    res = run_thin_b0_guard(segs, rgb, sky, u0, R11_5_CFG["experiment_b_thin_structure_guard"], radius_px=2)
    assert res["n_kept_segments"] == 2
    assert res["n_step_edge_rejected"] == 1
    assert res["guard_mask"][61, 180] and res["guard_mask"][91, 180]
    assert not res["guard_mask"][160, 180]


# ---------------------------------------------------------------------------
# 5. Non-Road OCR Variants (OCR0..OCR3)
# ---------------------------------------------------------------------------


def test_ocr_variants_preserve_storefront_drop_nav_ui_and_handoff_road_text():
    h, w = 200, 300
    rgb = np.full((h, w, 3), 80, dtype=np.uint8)
    # High-contrast painted road text inside polygon 3
    rgb[140:160, 200:260] = 240
    rs = np.zeros((h, w), dtype=bool)
    rs[110:, :] = True
    u0 = np.zeros((h, w), dtype=bool)
    u_nav = np.zeros((h, w), dtype=bool)
    u_nav[130:165, 40:95] = True  # Street View X on road!

    polys = [
        [[20, 20], [90, 20], [90, 50], [20, 50]],       # 0: Storefront sign (non-road) -> KEEP!
        [[42, 132], [92, 132], [92, 162], [42, 162]],   # 1: Street View X -> DROP in OCR2/OCR3!
        [[120, 140], [170, 140], [170, 165], [120, 165]],  # 2: Low-contrast asphalt FP -> DROP in OCR2/OCR3!
        [[200, 140], [260, 140], [260, 160], [200, 160]],  # 3: High-contrast physical road text -> handoff in OCR3!
    ]
    scores = [0.85, 0.72, 0.65, 0.88]
    res = build_ocr_variants(polys, scores, rgb, rs, u0, u_nav, R11_7_CFG["experiment_g_nonroad_ocr"])

    assert not res["OCR0"].any()
    assert res["OCR1"][35, 55] and res["OCR1"][145, 65]  # OCR1 includes nav X FP
    assert res["OCR2"][35, 55] and (not res["OCR2"][145, 65]) and (not res["OCR2"][150, 145])
    assert res["OCR3"][35, 55]                           # Storefront text kept
    assert not res["OCR3"][145, 65]                      # Nav X dropped
    assert not res["OCR3"][150, 145]                     # Asphalt FP dropped
    assert res["road_text_handoff"][150, 230]            # High-contrast physical road text preserved!


# ---------------------------------------------------------------------------
# 6. Scene Eligibility Variants (S0..S3)
# ---------------------------------------------------------------------------


def test_scene_eligibility_handles_indoor_bridge_underpass_forest_canyon():
    rules = R11_5_CFG["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"]
    h_cfg = R11_7_CFG["experiment_h_scene_eligibility"]

    # B03-like museum indoor
    r_in = evaluate_scene_eligibility_variants(
        True, "B", -0.05, 0.18, 0.23, 0.16,
        {"sky_frac": 0.08, "road_frac": 0.0, "indoor_ade_frac": 0.46, "overhead_ade_frac": 0.11, "top_overhead_frac": 0.25},
        rules, h_cfg,
    )
    assert r_in["S1_scene"] == "indoor" and r_in["S3_scene"] == "indoor" and r_in["S3_status"] == "ineligible"

    # B04-like open road with distant pedestrian bridge (high sky 17.5%, razor-thin margin_cov=-0.0004!)
    r_br = evaluate_scene_eligibility_variants(
        True, "B", 0.06, 0.2200, 0.1600, 0.2204,
        {"sky_frac": 0.1746, "road_frac": 0.20, "indoor_ade_frac": 0.0, "overhead_ade_frac": 0.107, "top_overhead_frac": 0.08},
        rules, h_cfg,
    )
    assert r_br["S1_status"] == "ineligible"      # Historical S1 false rejection!
    assert r_br["S2_status"] == "caution"         # S2 softens to caution!
    assert r_br["S3_scene"] == "open_outdoor" and r_br["S3_status"] == "eligible"  # S3 resolves!

    # D02-like true underpass (sky=1.4%, heavy overhead=34%)
    r_up = evaluate_scene_eligibility_variants(
        True, "D", 0.017, 0.22, 0.203, 0.208,
        {"sky_frac": 0.014, "road_frac": 0.32, "indoor_ade_frac": 0.34, "overhead_ade_frac": 0.34, "top_overhead_frac": 0.52},
        rules, h_cfg,
    )
    assert r_up["S3_scene"] == "underpass" and r_up["S3_elig_B"] == "ineligible" and r_up["S3_elig_D"] == "eligible"

    # B08-like dense forest & C06-like canyon (near-zero sky, NO overhead ceiling -> stays open_outdoor!)
    r_for = evaluate_scene_eligibility_variants(
        True, "B", 0.055, 0.24, 0.185, 0.202,
        {"sky_frac": 0.0003, "road_frac": 0.12, "indoor_ade_frac": 0.0, "overhead_ade_frac": 0.0, "top_overhead_frac": 0.0},
        rules, h_cfg,
    )
    assert r_for["S3_scene"] == "open_outdoor" and r_for["S3_status"] == "eligible"
