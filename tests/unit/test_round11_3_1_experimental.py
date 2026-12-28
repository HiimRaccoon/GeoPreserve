"""Unit & contract tests for experimental Phase 5 Round 11.3.1:
Nested control stability (Exp A), Pre/Post-XAI monotonic guard & OF-only road union (Exp B),
SAM4UDASS semantic conflict classification & upper bound (Exp C), full-map SHA-256 parity,
and mutually exclusive 6-stratum independent guard audit + HT metrics.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from geocera.experimental.round11_2 import GEOCERA_DENSE_BUCKETS, mask_sha256
from geocera.experimental.round11_3_1 import (
    apply_post_xai_guard,
    build_road_sidewalk_union,
    classify_semantic_conflict_point,
    compute_independent_guard_metrics,
    compute_slot_conflict_upper_bound,
    compute_slot_stability_metrics,
    derive_s4_cons_for_prefix,
    load_round11_3_1_config,
    permission_map_sha256,
    sample_independent_guard_audit_points,
    sample_nested_control_offsets,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

REPO = Path(__file__).resolve().parents[2]


def _cfg():
    return load_round11_3_1_config(REPO / "configs" / "round11_3_1_experimental.json")


def test_round11_3_1_config_locked_structure():
    cfg = _cfg()
    assert cfg["locked_candidate_base"] == "S4_cons"
    assert cfg["scope"]["n_slots"] == 40
    assert cfg["scope"]["stage3_diffusion_enabled"] is False
    assert cfg["scope"]["heldout_48_touched"] is False
    assert [v["controls_max"] for v in cfg["experiment_a_xai_stability"]["controls_variants"]] == [8, 16, 32, 64]
    assert cfg["experiment_a_xai_stability"]["replicate_seeds"] == [0, 1, 2, 3, 4]
    assert [v["variant"] for v in cfg["experiment_b_geographic_guard"]["variants"]] == ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
    assert len(cfg["experiment_c_semantic_conflict"]["cause_categories"]) == 7
    assert cfg["independent_blinded_audit"]["points_per_slot"] == 8
    assert cfg["independent_blinded_audit"]["total_points"] == 320


def test_nested_control_offsets_unique_no_duplicate_padding_and_nested():
    h, w = 80, 120
    mask = np.zeros((h, w), dtype=bool)
    mask[10:20, 10:25] = True
    ui = np.zeros((h, w), dtype=bool)
    ui[:, 110:] = True
    msha = mask_sha256(mask)

    res64 = sample_nested_control_offsets(mask, "src_001", msha, 0, 42, "area-control-r11-3-1-stability", 64, ui)
    assert res64["n_valid_controls"] == 64
    assert len(set(res64["offsets"])) == 64  # strict uniqueness, zero duplicate padding!

    # Re-running with same inputs is bit-exact deterministic
    res64_b = sample_nested_control_offsets(mask, "src_001", msha, 0, 42, "area-control-r11-3-1-stability", 64, ui)
    assert res64["offsets"] == res64_b["offsets"]

    # Different replicate seed gives distinct draws
    res64_s1 = sample_nested_control_offsets(mask, "src_001", msha, 1, 42, "area-control-r11-3-1-stability", 64, ui)
    assert res64["offsets"] != res64_s1["offsets"]

    # Large mask with < 64 legal shifts NEVER pads with duplicates!
    big = np.zeros((h, w), dtype=bool)
    big[2:77, 2:105] = True
    res_big = sample_nested_control_offsets(big, "src_001", mask_sha256(big), 0, 42, "area-control-r11-3-1-stability", 64, ui)
    assert res_big["n_valid_controls"] < 64
    assert len(set(res_big["offsets"])) == res_big["n_valid_controls"]


def test_post_xai_guard_strictly_monotonic_and_full_map_hash():
    caps = np.full((30, 40), KEEP, dtype=np.uint8)
    caps[5:20, 5:20] = CAP_LIGHT
    caps[10:25, 22:35] = INPAINT
    guard = np.zeros((30, 40), dtype=bool)
    guard[8:15, 10:30] = True

    out = apply_post_xai_guard(caps, guard)
    assert np.all(out[guard] == KEEP)
    assert np.all(out[~guard] == caps[~guard])
    assert not np.any(out > caps)

    # Hash changes even if two pixels swap permissions with identical total counts!
    c1 = np.array([[KEEP, CAP_LIGHT], [INPAINT, KEEP]], dtype=np.uint8)
    c2 = np.array([[CAP_LIGHT, KEEP], [INPAINT, KEEP]], dtype=np.uint8)
    assert int((c1 == KEEP).sum()) == int((c2 == KEEP).sum())
    assert permission_map_sha256(c1) != permission_map_sha256(c2)


def test_build_road_sidewalk_union_of_only_vs_g4_m2f():
    h, w = 20, 20
    non_ui = np.ones((h, w), dtype=bool)
    s1_rows = [{"semantic_label": "road"}, {"semantic_label": "building"}]
    s1_masks = np.zeros((2, h, w), dtype=bool)
    s1_masks[0, 15:, :] = True
    s1_masks[1, :10, :] = True

    rd_idx = GEOCERA_DENSE_BUCKETS.index("road")
    sw_idx = GEOCERA_DENSE_BUCKETS.index("sidewalk")
    bld_idx = GEOCERA_DENSE_BUCKETS.index("building")
    of_pred = np.full((h, w), bld_idx, dtype=np.int32)
    of_pred[12:15, :10] = sw_idx
    m2f_pred = np.full((h, w), bld_idx, dtype=np.int32)
    m2f_pred[12:15, 10:] = rd_idx

    rs_of = build_road_sidewalk_union(s1_rows, s1_masks, {"mapped_pred": of_pred}, non_ui, m2f_agg=None)
    rs_g4 = build_road_sidewalk_union(s1_rows, s1_masks, {"mapped_pred": of_pred}, non_ui, m2f_agg={"mapped_pred": m2f_pred})
    assert rs_of[13, 5] and not rs_of[13, 15]
    assert rs_g4[13, 5] and rs_g4[13, 15]


def test_stability_metrics_and_nested_prefix_derivation():
    h, w = 40, 60
    non_ui = np.ones((h, w), dtype=bool)
    m0 = np.zeros((h, w), dtype=bool); m0[5:15, 5:20] = True
    m1 = np.zeros((h, w), dtype=bool); m1[20:35, 30:55] = True
    s2_masks = np.stack([m0, m1], axis=0)
    prot = np.zeros((h, w), dtype=bool)
    s2_rows = [
        {"region_id": "r0", "parent_region_id": "r0", "semantic_label": "building", "too_small": False, "area_fraction": 0.06},
        {"region_id": "d_s4_road_000", "parent_region_id": "d_s4_road_000", "semantic_label": "road", "too_small": True, "area_fraction": 0.001},
    ]
    ev_cfg = {"controls_min": 4, "controls_max": 8, "control_quantile": 0.75, "threshold_floor": 0.005, "keep_boundary": 1.0, "light_boundary": 0.5, "caution_policy": "hierarchical"}
    base_cos = np.array([0.80, 0.30], dtype=np.float32)
    m0_sha = mask_sha256(m0)
    reg_cos = {m0_sha: np.array([0.70, 0.30], dtype=np.float32)}  # contrast drop = 0.10
    offs = [(i, 0) for i in range(1, 17)]
    ctrl_cos = {(m0_sha, dx, dy): np.array([0.78 if dx <= 8 else 0.65, 0.30], dtype=np.float32) for dx, dy in offs}
    off_info = {0: {"offsets": offs, "iou_to_region": [0.1] * 16}}

    out8 = derive_s4_cons_for_prefix(base_cos, reg_cos, ctrl_cos, off_info, s2_rows, s2_masks, prot, "B", 0, {"confuser_id": 1, "weak_flag": False}, ev_cfg, 8)
    out16 = derive_s4_cons_for_prefix(base_cos, reg_cos, ctrl_cos, off_info, s2_rows, s2_masks, prot, "B", 0, {"confuser_id": 1, "weak_flag": False}, ev_cfg, 16)
    # Dense too_small region MUST be locked to KEEP under S4_cons!
    assert out8["n_locked_too_small"] == 1
    assert np.all(out8["caps_b3_cons"][m1] == KEEP)
    # At 8 controls (ctrl drop=0.02 -> u=5.0 -> keep), at 16 controls (ctrl drop=0.15 at 75% -> u=0.67 -> light_only)
    assert out8["scored_rows_cons"][0]["permissions"]["B"]["B3"] == "keep"
    assert out16["scored_rows_cons"][0]["permissions"]["B"]["B3"] == "light_only"

    stab = compute_slot_stability_metrics(
        [out8["caps_b3_cons"], out16["caps_b3_cons"]],
        [out8["scored_rows_cons"], out16["scored_rows_cons"]],
        s2_masks, non_ui, "B",
    )
    assert stab["slot_has_any_flip"] is True
    assert stab["n_flipped_regions"] == 1
    assert stab["pixel_disagree_kl"] > 0.0


def test_semantic_conflict_and_independent_audit_ht_weights():
    cfg = _cfg()
    res = classify_semantic_conflict_point(
        s1_label="building", s1_tier="T2", in_s1_prot=False,
        of_bucket="protected", of_conf=0.62, s4_raw_perm="light_only", s4_cons_perm="light_only",
        region_too_small=False, u_b3=0.35, true_e3_cat="sign_text_marking_geo", tau_guard=0.70,
    )
    assert res["cause_category"] == "4_fusion_policy_loss"
    assert res["observability"] == "directly_observed"
    assert res["sam4udass_fixable_p50"] is True and res["sam4udass_fixable_p70"] is False

    # Independent 6-stratum audit mutual exclusivity + exact HT weights!
    h, w = 60, 80
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    rgb[40:50, 10:30] = [250, 250, 250]  # bright white stripe
    rgb[40:50, 35:55] = [240, 220, 20]   # yellow paint
    u_guard = np.zeros((h, w), dtype=bool); u_guard[:5, :] = True
    nav_m = np.zeros((h, w), dtype=bool); nav_m[40:50, 10:25] = True
    col_m = np.zeros((h, w), dtype=bool); col_m[40:50, 35:55] = True
    m_road = np.zeros((h, w), dtype=bool); m_road[35:, :] = True
    s1_edit = np.zeros((h, w), dtype=bool); s1_edit[10:35, :] = True
    prot_idx = GEOCERA_DENSE_BUCKETS.index("protected")
    of_pred = np.full((h, w), GEOCERA_DENSE_BUCKETS.index("road"), dtype=np.int32)
    of_pred[15:25, 10:25] = prot_idx
    of_conf = np.full((h, w), 0.60, dtype=np.float32)
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[10:55, 5:75] = CAP_LIGHT
    caps[40:50, 10:25] = INPAINT

    pts = sample_independent_guard_audit_points(
        "A01", "src1", rgb, u_guard, nav_m, col_m, m_road, s1_edit,
        {"mapped_pred": of_pred, "mapped_p_max": of_conf}, caps, cfg["independent_blinded_audit"],
    )
    assert len(pts) == 8
    assert sorted(p["point_index"] for p in pts) == list(range(1, 9))
    assert len({(p["x"], p["y"]) for p in pts}) == 8

    # Check HT guard metrics
    meta = [{**p, "G0_perm": "inpaint" if p["stratum"] == "T1_nav_detector_hit" else "light_only", "in_of_photometric_guard": str(p["stratum"] in ("T1_nav_detector_hit", "T2_paint_detector_hit"))} for p in pts]
    ann = {(p["sample_id"], p["point_index"]): {"fine_category": "nav_ui_chevron" if p["stratum"] == "T1_nav_detector_hit" else "road_asphalt"} for p in pts}
    gm = compute_independent_guard_metrics(meta, ann, "G0_perm", cfg["independent_blinded_audit"]["fine_to_e3_map"], set(cfg["independent_blinded_audit"]["nav_marking_paint_categories"]))
    assert gm["n_domain_pts"] == 8
    assert gm["n_nav_only_total"] == 2
    assert gm["n_nav_only_open_R"] == 2
    assert gm["det_recall_nav_mark_w"] == 1.0

    # Conflict upper bound check
    ub = compute_slot_conflict_upper_bound(
        [{"tier": "T2", "semantic_label": "building"}],
        s1_edit[None, ...], np.zeros((h, w), dtype=bool), u_guard,
        {"mapped_pred": of_pred, "mapped_p_max": of_conf}, caps,
    )
    assert ub["s1_edit_of_prot_50_70_incremental_frac"] > 0.0
    assert ub["s1_edit_of_prot_open_in_s4cons_px"] > 0
