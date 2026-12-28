"""Integration tests for Phase 5 Round 11.6: end-to-end M0-M6 pipeline, XAI cache invalidation,
immutable protection enforcement, deterministic split/audit sampling, and empty-road negative control."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geocera.evidence.regions import scoring_regions
from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_6 import (
    R11_6_VARIANTS,
    build_independent_provenance,
    circular_dilate,
    compute_road_fragmentation_metrics,
    compute_source_calib_eval_split,
    core_t1_radius,
    load_round11_6_config,
    rebuild_stage1_for_variant,
    run_all_marking_variants_on_slot,
    sample_r11_6_blinded_audit_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.models.segmentation import filter_road_marking

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "round11_6_experimental.json"


def test_end_to_end_variants_immutable_invariants_and_xai_invalidation():
    """Verify full M0..M6+controls execution, 0 immutable release, and Stage 2 mask_sha256 invalidation."""
    cfg = load_round11_6_config(CFG_PATH)
    h, w = 180, 280
    rng = np.random.default_rng(7)
    rgb = np.full((h, w, 3), [74, 76, 80], dtype=np.int16)
    rgb += rng.integers(-4, 5, size=(h, w, 3))
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # Sky top 50px, road bottom 130px
    sky_m = np.zeros((h, w), dtype=bool)
    sky_m[:50, :] = True
    road_m = np.zeros((h, w), dtype=bool)
    road_m[50:, :] = True
    sw_m = np.zeros((h, w), dtype=bool)
    ui_m = np.zeros((h, w), dtype=bool)
    ui_m[:10, :20] = True
    other_t1_m = np.zeros((h, w), dtype=bool)
    other_t1_m[70:110, 230:240] = True  # Utility pole on road

    # Add true white dashed line + 25 isolated bright gravel speckles
    dash_gt = np.zeros((h, w), dtype=bool)
    for x0 in (30, 85, 140):
        dash_gt[110:115, x0 : x0 + 32] = True
    rgb[dash_gt] = [234, 235, 238]
    for k in range(25):
        sy = 65 + (k // 5) * 20
        sx = 25 + (k % 5) * 42
        rgb[sy, sx] = [238, 238, 238]

    # Raw marking candidate covers entire road (classic Stage 1 behavior!)
    raw_mk = road_m.copy()
    filt_mk, _ = filter_road_marking(None, raw_mk, road_m, rgb)
    r_t1 = core_t1_radius((h, w))
    prot_seg = ui_m | circular_dilate(filt_mk | other_t1_m, r_t1)

    s1_rows = [
        {"region_id": "r0000", "tier": "T3", "semantic_label": "sky", "box_xyxy": [0, 0, w, 50], "detector_score": 0.9},
        {"region_id": "r0001", "tier": "T2", "semantic_label": "road", "box_xyxy": [0, 50, w, h], "detector_score": 0.9},
        {"region_id": "r0002", "tier": "T1", "semantic_label": "utility pole", "box_xyxy": [230, 70, 240, 110], "detector_score": 0.8},
        {"region_id": "m0000", "tier": "T1", "semantic_label": "road marking", "box_xyxy": [0, 50, w, h], "detector_score": 0.6},
    ]
    s1_masks = np.stack([sky_m, road_m, other_t1_m, filt_mk], axis=0)
    empty = np.zeros((h, w), dtype=bool)

    prov = build_independent_provenance(s1_rows, s1_masks, {"m0000": raw_mk}, prot_seg, ui_m, empty, empty, (h, w))
    assert prov["union_exact_parity"] is True

    y_depth = np.repeat(np.linspace(0.05, 1.0, h, dtype=np.float32)[:, None], w, axis=1)
    res = run_all_marking_variants_on_slot(rgb, s1_rows, s1_masks, {"m0000": raw_mk}, road_m, sw_m, prov, y_depth, cfg)

    ev_cfg = {"grid": 3, "large_fraction": 0.25, "tiny_fraction": 0.0025}
    _, s2_m0 = scoring_regions(s1_rows, s1_masks, prot_seg, ev_cfg)
    s2_m0_shas = {mask_sha256(m) for m in s2_m0}

    for v in R11_6_VARIANTS:
        vr_rows, vr_masks, vr_prot = rebuild_stage1_for_variant(
            s1_rows, s1_masks, res["variants_marking_core"][v], res["variants_marking_dilated"][v], prov, ui_m,
        )
        # Immutable protection invariant: UI and independent P_other_T1 NEVER lose a single pixel!
        assert int((prov["P_UI"] & (~vr_prot)).sum()) == 0
        assert int((prov["P_other_T1"] & (~vr_prot)).sum()) == 0

    # Verify M5 reduces speckles while keeping dashes AND changes Stage 2 road mask_sha256 (forcing XAI recompute!)
    m5_rows, m5_masks, m5_prot = rebuild_stage1_for_variant(
        s1_rows, s1_masks, res["variants_marking_core"]["M5"], res["variants_marking_dilated"]["M5"], prov, ui_m,
    )
    assert int((res["variants_marking_dilated"]["M5"] & dash_gt).sum()) == int(dash_gt.sum())
    assert int(res["variants_marking_dilated"]["M5"].sum()) < int(res["variants_marking_dilated"]["M0"].sum())
    _, s2_m5 = scoring_regions(m5_rows, m5_masks, m5_prot, ev_cfg)
    s2_m5_shas = {mask_sha256(m) for m in s2_m5}
    # Sky tile unchanged -> cache hit! Road tiles changed -> cache invalidated!
    assert len(s2_m0_shas & s2_m5_shas) >= 1
    assert s2_m0_shas != s2_m5_shas


def test_empty_road_negative_control_and_blind_sampler_determinism():
    """Verify zero-road slots do not crash and blinded sampler is 100% deterministic."""
    cfg = load_round11_6_config(CFG_PATH)
    h, w = 64, 96
    empty = np.zeros((h, w), dtype=bool)
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    frag = compute_road_fragmentation_metrics(empty, caps, empty, ~empty, (h, w))
    assert frag["road_px"] == 0 and frag["keep_cc_total"] == 0

    # Stratified split determinism on 40 mock slots
    mock_samples = [{"sample_id": f"{c}{i:02d}", "executed_condition": c} for c in "ABCD" for i in range(1, 11)]
    sp1 = compute_source_calib_eval_split(mock_samples, cfg)
    sp2 = compute_source_calib_eval_split(mock_samples, cfg)
    assert sp1 == sp2
    assert sum(v == "calibration" for v in sp1.values()) == 12
    assert sum(v == "locked_eval" for v in sp1.values()) == 28

    # Blind sampler determinism on road vs zero-road
    road = np.ones((h, w), dtype=bool)
    prov = {"P_UI": empty, "P_immutable": empty, "P_other_T1": empty, "P_G3": empty}
    v_caps = {v: caps for v in R11_6_VARIANTS}
    v_mk = {v: empty.copy() for v in R11_6_VARIANTS}
    v_mk["M0"][10:30, 10:40] = True
    v_mk["M5"][10:15, 10:40] = True
    cielab = {"colored_cue": empty, "white_cue": empty, "faded_cue": empty}
    p1 = sample_r11_6_blinded_audit_points("A01", road, prov, v_caps, v_mk, cielab, 42, "test", 20)
    p2 = sample_r11_6_blinded_audit_points("A01", road, prov, v_caps, v_mk, cielab, 42, "test", 20)
    assert p1 == p2 and len(p1) == 20
    # Zero-road negative control draws <= 4 points without forcing road points!
    p_nr = sample_r11_6_blinded_audit_points("A03", empty, prov, v_caps, v_mk, cielab, 42, "test", 20)
    assert len(p_nr) <= 4
