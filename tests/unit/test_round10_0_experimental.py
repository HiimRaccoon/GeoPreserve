"""Unit and integration tests for Phase 5 Round 10.0:
SOLO Light Source Detection & Geographic Permission Feasibility Study.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from geocera.experimental.round10_0 import (
    SOLO_CLASSES,
    SOLO_PRED_TO_NAME,
    SOLO_PRED_TO_NEW,
    SoloSegFormerSegmentor,
    aggregate_feasibility_tables,
    analyze_slot_light_feasibility,
    compute_keep_ratio_size,
    condition_d_light_only_physics,
    extract_solo_instances,
    load_round10_0_config,
    load_solo_cache,
    map_pred_id_to_new_id,
    preprocess_solo_rgb,
    run_solo_inference,
    save_solo_cache,
    solo_cache_key,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT


@pytest.fixture()
def r10_cfg() -> dict:
    return load_round10_0_config(Path("configs/round10_0_experimental.json"))


def test_class_mapping_matches_official_solo_tools_infer(r10_cfg: dict) -> None:
    # Exact official mapping from light-source-segmentation/tools/infer.py and LightDataset
    assert len(SOLO_CLASSES) == 10
    assert SOLO_PRED_TO_NEW == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 9, 7: 10, 8: 11, 9: 13}
    assert SOLO_PRED_TO_NAME[1] == "window_building"
    assert SOLO_PRED_TO_NAME[5] == "street_light"
    assert SOLO_PRED_TO_NAME[6] == "front_light"
    assert SOLO_PRED_TO_NAME[7] == "rear_light"
    assert SOLO_PRED_TO_NAME[8] == "advertisement"
    assert SOLO_PRED_TO_NAME[9] == "clock_inferred"

    pred = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=np.uint8)
    mapped = map_pred_id_to_new_id(pred)
    assert mapped.tolist() == [[0, 1, 2, 3, 4], [5, 9, 10, 11, 13]]
    # Must not mutate original array
    assert pred[1, 1] == 6
    assert len(r10_cfg["solo_reference"]["classes"]) == 10


def test_keep_ratio_resize_and_native_alignment() -> None:
    # Native GeoCERA resolution: H=662, W=1536 -> scale (1920, 1080) with keep_ratio=True
    new_h, new_w = compute_keep_ratio_size((662, 1536), scale_wh=(1920, 1080))
    assert (new_h, new_w) == (828, 1920)

    rgb = np.full((662, 1536, 3), 128, dtype=np.uint8)
    tensor, prep = preprocess_solo_rgb(rgb)
    assert tuple(tensor.shape) == (1, 3, 828, 1920)
    assert prep["native_hw"] == [662, 1536]
    assert prep["resized_hw"] == [828, 1920]
    assert prep["aspect_rel_error"] < 0.001

    # Verify tiny SegFormer model produces exact native output shape via slide_inference
    tiny = SoloSegFormerSegmentor(
        embed_dims=8,
        num_layers=(1, 1, 1, 1),
        num_heads=(1, 2, 2, 4),
        in_channels=(8, 16, 16, 32),
        channels=16,
        num_classes=13,
    ).eval()
    small_rgb = np.zeros((48, 80, 3), dtype=np.uint8)
    out = run_solo_inference(tiny, small_rgb, device="cpu", scale_wh=(96, 64), crop_size_hw=(64, 64), stride_hw=(32, 32))
    assert out["pred_id"].shape == (48, 80)
    assert out["new_id"].shape == (48, 80)
    assert out["pred_conf"].shape == (48, 80)
    assert out["logits_f16"].shape == (13, 48, 80)
    assert np.all((out["pred_conf"] >= 0.0) & (out["pred_conf"] <= 1.0 + 1e-6))


def test_instance_extraction_per_class_and_multiclass_merge_audit() -> None:
    pred = np.zeros((10, 12), dtype=np.uint8)
    # Two separate window_building components
    pred[1:3, 1:4] = 1  # area 6
    pred[6:9, 1:4] = 1  # area 9
    # One street_light directly adjacent (4-connected) to traffic_light -> raw SOLO merges them, per-class separates
    pred[2:4, 7:9] = 4  # traffic_light, area 4
    pred[2:4, 9:11] = 5  # street_light, area 4

    instances, inst_map, audit = extract_solo_instances(pred)
    assert len(instances) == 4
    assert audit["per_class_instance_count"] == 4
    assert audit["raw_solo_script_component_count"] == 3
    assert audit["raw_solo_multiclass_merges"] == 1
    # Deterministic ordering: class 1 larger area (9) before smaller area (6)
    assert instances[0].pred_id == 1 and instances[0].area_px == 9
    assert instances[1].pred_id == 1 and instances[1].area_px == 6
    assert instances[2].pred_id == 4 and instances[2].area_px == 4
    assert instances[3].pred_id == 5 and instances[3].area_px == 4
    assert int(np.count_nonzero(inst_map > 0)) == 23


def test_permission_intersection_coverage_levels_and_invariants(r10_cfg: dict) -> None:
    h, w = 20, 30
    rgb_x = np.full((h, w, 3), 120, dtype=np.uint8)
    rgb_t = np.full((h, w, 3), 50, dtype=np.uint8)
    rgb_r42 = np.full((h, w, 3), 51, dtype=np.uint8)
    depth = np.full((h, w), 0.5, dtype=np.float32)

    # K everywhere by default, L on rows 0..9 cols 0..14 (building), R on rows 0..9 cols 15..29 (sky), UI on rows 18..19
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[0:10, 0:15] = LIGHT
    caps[0:10, 15:30] = INPAINT
    ui_mask = np.zeros((h, w), dtype=bool)
    ui_mask[18:20, :] = True
    prot_t1 = np.zeros((h, w), dtype=bool)
    prot_t1[12:16, 2:6] = True  # T1 traffic light

    # Stage 1 semantic masks: building in L, sky in R, traffic light in T1
    m_bldg = np.zeros((h, w), dtype=bool)
    m_bldg[0:12, 0:15] = True
    m_sky = np.zeros((h, w), dtype=bool)
    m_sky[0:10, 15:30] = True
    m_tl = prot_t1.copy()
    stage1_regions = [
        {"region_id": "r0", "tier": "T2", "semantic_label": "building"},
        {"region_id": "r1", "tier": "T3", "semantic_label": "sky"},
        {"region_id": "r2", "tier": "T1", "semantic_label": "traffic light"},
    ]
    stage1_masks = np.stack([m_bldg, m_sky, m_tl], axis=0)

    # Stage 2 XAI region on building with u = 0.65
    stage2_rows = [{"region_id": "r0", "parent_region_id": "r0", "semantic_label": "building", "B3": {"u": 0.65}}]
    stage2_masks = np.stack([caps == LIGHT], axis=0)

    # SOLO predictions:
    # Inst 1: window_building fully inside L building (fully_editable, Level C, Level E, NOT Level D)
    # Inst 2: window_building straddling L and K (partially_editable 50%, Level C)
    # Inst 3: traffic_light fully inside T1 K (fully_protected, NOT Level B/C)
    # Inst 4: street_light inside R sky (spatially editable Level B, NOT semantically compatible Level C)
    pred = np.zeros((h, w), dtype=np.uint8)
    pred[2:6, 2:6] = 1     # 16 px all L (building)
    pred[8:12, 8:12] = 1   # 16 px: rows 8..9 L (8 px), rows 10..11 K (8 px) -> cov=0.50
    pred[12:16, 2:6] = 4   # 16 px all K (T1 traffic light)
    pred[2:6, 20:24] = 5   # 16 px all R (sky) -> street_light protrusion
    conf = np.full((h, w), 0.9, dtype=np.float32)

    res = analyze_slot_light_feasibility(
        sample_id="D01",
        slot_id="64:27",
        source_id="src01",
        country="Macao",
        group="Tail",
        rgb_x=rgb_x,
        rgb_t=rgb_t,
        rgb_r42=rgb_r42,
        pred_id=pred,
        pred_conf=conf,
        caps=caps,
        ui_mask=ui_mask,
        protected_t1_dilated=prot_t1,
        stage1_regions=stage1_regions,
        stage1_masks=stage1_masks,
        stage2_rows=stage2_rows,
        stage2_masks=stage2_masks,
        depth_norm=depth,
        cfg=r10_cfg,
    )

    insts = res["instances"]
    assert len(insts) == 4
    for r in insts:
        assert abs((r["f_K"] + r["f_L"] + r["f_R"]) - 1.0) < 1e-12

    by_y0 = {(r["class_name"], r["bbox_y0"]): r for r in insts}
    w_full = by_y0[("window_building", 2)]
    w_part = by_y0[("window_building", 8)]
    tl_prot = by_y0[("traffic_light", 12)]
    sl_r = by_y0[("street_light", 2)]

    assert w_full["edit_category"] == "fully_editable"
    assert math.isclose(w_full["coverage_edit"], 1.0)
    assert w_full["level_C_semantically_compatible"] is True
    assert w_full["level_D_r42_compatible"] is False
    assert w_full["level_E_potential_experimental"] is True
    assert math.isclose(w_full["xai_u_mean"], 0.65, rel_tol=1e-5)

    assert w_part["edit_category"] == "partially_editable"
    assert math.isclose(w_part["coverage_edit"], 0.5)
    assert w_part["cov_ge_50"] is True and w_part["cov_ge_75"] is False
    assert w_part["level_C_semantically_compatible"] is True

    assert tl_prot["edit_category"] == "fully_protected"
    assert math.isclose(tl_prot["coverage_edit"], 0.0)
    assert tl_prot["level_B_spatially_editable"] is False
    assert tl_prot["overlap_t1_raw_frac"] == 1.0

    assert sl_r["edit_category"] == "fully_editable"
    assert sl_r["level_B_spatially_editable"] is True
    assert sl_r["level_C_semantically_compatible"] is False
    assert sl_r["streetlight_protrusion_edit"] is True

    tables = aggregate_feasibility_tables([res["slot_summary"]], insts, r10_cfg)
    perm_by_lvl = {r["level"]: r for r in tables["permission_summary"]}
    assert perm_by_lvl["A"]["n_instances"] == 4
    assert perm_by_lvl["B"]["n_instances"] == 3
    assert perm_by_lvl["C"]["n_instances"] == 2
    assert perm_by_lvl["D"]["n_instances"] == 0
    assert perm_by_lvl["E"]["n_instances"] == 2


def test_empty_prediction_mask_and_ui_invariant(r10_cfg: dict) -> None:
    h, w = 16, 24
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    pred = np.zeros((h, w), dtype=np.uint8)
    conf = np.ones((h, w), dtype=np.float32)
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    ui_mask = np.zeros((h, w), dtype=bool)
    ui_mask[-2:, :] = True
    empty_masks = np.empty((0, h, w), dtype=bool)

    res = analyze_slot_light_feasibility(
        sample_id="D02",
        slot_id="118:40",
        source_id="src02",
        country="UAE",
        group="Medium",
        rgb_x=rgb,
        rgb_t=rgb,
        rgb_r42=None,
        pred_id=pred,
        pred_conf=conf,
        caps=caps,
        ui_mask=ui_mask,
        protected_t1_dilated=np.zeros((h, w), dtype=bool),
        stage1_regions=[],
        stage1_masks=empty_masks,
        stage2_rows=[],
        stage2_masks=empty_masks,
        depth_norm=np.zeros((h, w), dtype=np.float32),
        cfg=r10_cfg,
    )
    assert res["slot_summary"]["n_instances_A_detected"] == 0
    assert res["instances"] == []

    # Violating UI subset of K must raise immediately
    bad_caps = caps.copy()
    bad_caps[-1, 0] = LIGHT
    with pytest.raises(ValueError, match="UI mask contains non-Keep"):
        analyze_slot_light_feasibility(
            sample_id="D02",
            slot_id="118:40",
            source_id="src02",
            country="UAE",
            group="Medium",
            rgb_x=rgb,
            rgb_t=rgb,
            rgb_r42=None,
            pred_id=pred,
            pred_conf=conf,
            caps=bad_caps,
            ui_mask=ui_mask,
            protected_t1_dilated=np.zeros((h, w), dtype=bool),
            stage1_regions=[],
            stage1_masks=empty_masks,
            stage2_rows=[],
            stage2_masks=empty_masks,
            depth_norm=np.zeros((h, w), dtype=np.float32),
            cfg=r10_cfg,
        )


def test_solo_cache_roundtrip_and_invalidation(r10_cfg: dict) -> None:
    key1 = solo_cache_key("abc123", "ckpt_sha_1", r10_cfg)
    key2 = solo_cache_key("abc123", "ckpt_sha_2", r10_cfg)
    assert key1 != key2

    fake_result = {
        "logits_f16": np.zeros((13, 8, 12), dtype=np.float16),
        "pred_id": np.ones((8, 12), dtype=np.uint8),
        "new_id": np.ones((8, 12), dtype=np.uint8),
        "pred_conf": np.full((8, 12), 0.75, dtype=np.float32),
        "fg_prob": np.full((8, 12), 0.75, dtype=np.float32),
        "preprocess": {"native_hw": [8, 12], "resized_hw": [8, 12]},
        "unused_channel_pixels": 0,
        "max_unused_channel_prob": 0.0,
    }
    inst_map = np.ones((8, 12), dtype=np.int32)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "D01.bin"
        sha = save_solo_cache(p, key1, fake_result, inst_map, {"per_class_instance_count": 1}, {"sample_id": "D01"})
        loaded = load_solo_cache(p, key1)
        assert loaded is not None
        meta, arrs, got_sha = loaded
        assert got_sha == sha
        assert meta["sample_id"] == "D01"
        assert np.array_equal(arrs["pred_id"], fake_result["pred_id"])
        # Wrong cache key must miss
        assert load_solo_cache(p, key2) is None
        # Corrupted byte must miss
        raw = bytearray(p.read_bytes())
        raw[-1] ^= 0xFF
        p.write_bytes(bytes(raw))
        assert load_solo_cache(p, key1) is None


def test_condition_d_light_only_physics() -> None:
    phys = condition_d_light_only_physics(exposure_gain=0.18, light_ratio_bounds=(0.80, 1.20), glow_target_linear_y=0.35)
    assert math.isclose(phys["max_effective_linear_scale_vs_original"], 0.216, rel_tol=1e-6)
    # Even pure white (1.0) reaches only 0.216 linear < 0.35 diagnostic glow target
    assert all(not row["reachable_under_r42_clamp"] for row in phys["reference_levels"])
