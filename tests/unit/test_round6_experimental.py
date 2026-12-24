"""Comprehensive unit & regression tests for experimental Round 6 (A/C)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from geocera.experimental.round6 import (
    apply_combiner,
    apply_log_field_on_F,
    build_domains,
    compute_albedo_shadow_attenuation,
    compute_round6_diagnostics,
    compute_sky_harmonization,
    compute_uniform_gates,
    edge_weight,
    load_round6_config,
    luminance,
    score_r64_photometric_evidence,
    smooth_xai_gates,
)
from geocera.experimental.round6_albedo import pad_to_square, unpad_and_resample
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.policy import INPAINT, KEEP, LIGHT, light_owners, permissions

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "round6_experimental.json"


def _load_cfg():
    cfg, sha = load_round6_config(CONFIG_PATH)
    assert len(sha) == 64
    return cfg


def _make_synthetic_scene(H=96, W=144, condition="C"):
    """Build a deterministic scene with sky (R), building (L), tiled road (P=M&R), K, and UI."""
    rng = np.random.default_rng(12345)
    X = rng.integers(50, 200, size=(H, W, 3), dtype=np.uint8)
    # UI box in top-right corner
    ui = np.zeros((H, W), dtype=bool)
    ui[0:10, W - 20 : W] = True
    X[ui] = 128

    gain = np.float32(0.42 if condition == "C" else 0.80)
    T = rgb_bytes(linear(X / np.float32(255.0)) * gain)
    T[ui] = X[ui]

    # Sky: rows 0..30 (R), Building: rows 30..64 left half (L), Road: rows 64..96 split into 2 tiles (R in C, L in A),
    # Keep object: rows 30..64 right half
    sky_m = np.zeros((H, W), dtype=bool)
    sky_m[0:30, :] = True
    sky_m &= ~ui

    bld_m = np.zeros((H, W), dtype=bool)
    bld_m[30:64, 0 : W // 2] = True

    road_t0 = np.zeros((H, W), dtype=bool)
    road_t0[64:H, 0 : W // 3] = True
    road_t1 = np.zeros((H, W), dtype=bool)
    road_t1[64:H, W // 3 : 2 * W // 3] = True
    road_t2 = np.zeros((H, W), dtype=bool)
    road_t2[64:H, 2 * W // 3 : W] = True

    road_perm = "inpaint" if condition == "C" else "light_only"
    rows = [
        {"region_id": "sky_0", "parent_region_id": "sky_0", "semantic_label": "sky", "tile": None,
         "detector_score": 0.95, "permissions": {condition: {"B3": "inpaint"}}, "controls": []},
        {"region_id": "bld_0", "parent_region_id": "bld_0", "semantic_label": "building", "tile": None,
         "detector_score": 0.90, "permissions": {condition: {"B3": "light_only"}}, "controls": []},
        {"region_id": "road_0:2:0", "parent_region_id": "road_0", "semantic_label": "road", "tile": [2, 0],
         "detector_score": 0.88, "permissions": {condition: {"B3": road_perm}}, "controls": []},
        {"region_id": "road_0:2:1", "parent_region_id": "road_0", "semantic_label": "road", "tile": [2, 1],
         "detector_score": 0.88, "permissions": {condition: {"B3": road_perm}}, "controls": []},
        {"region_id": "road_0:2:2", "parent_region_id": "road_0", "semantic_label": "road", "tile": [2, 2],
         "detector_score": 0.88, "permissions": {condition: {"B3": road_perm}}, "controls": []},
    ]
    masks = np.stack([sky_m, bld_m, road_t0, road_t1, road_t2])
    protected = ui.copy()
    caps = permissions(rows, masks, protected, "B3", condition)
    owners = light_owners(rows, masks, caps, "B3", condition)

    # Final R4.2 F: shift sky cooler & slightly brighter than T while keeping K == T and UI == X
    F_lin = linear(T / np.float32(255.0))
    F_lin[sky_m, 0] = np.clip(F_lin[sky_m, 0] * 0.85, 0.0, 1.0)
    F_lin[sky_m, 1] = np.clip(F_lin[sky_m, 1] * 0.95, 0.0, 1.0)
    F_lin[sky_m, 2] = np.clip(F_lin[sky_m, 2] * 1.35, 0.0, 1.0)
    F = rgb_bytes(F_lin)
    F[caps == KEEP] = T[caps == KEEP]
    F[ui] = X[ui]
    return X, T, F, rows, masks, caps, owners, ui


def test_r61_sky_formulas_and_invariants():
    cfg = _load_cfg()
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(condition="C")
    dom = build_domains(rows, masks, caps, owners, ui, "C", cfg)
    F_lin = linear(F / np.float32(255.0))
    T_lin = linear(T / np.float32(255.0))

    # 1. When F == T on sky -> b == 0, c == 0
    same = compute_sky_harmonization(T_lin, T_lin, dom.S, cfg)
    assert not same["sky_unavailable"]
    assert float(same["b"]) == 0.0
    assert np.allclose(same["c"], 0.0, atol=1e-7)

    # 2. Cool blue-shifted sky produces positive c_B and bounded |b|, |c|
    sky = compute_sky_harmonization(F_lin, T_lin, dom.S, cfg)
    assert not sky["sky_unavailable"]
    assert abs(float(sky["b"])) <= math.log(1.15) + 1e-6
    assert np.all(np.abs(sky["c"]) <= math.log(1.08) + 1e-6)
    assert sky["c"][2] > sky["c"][0]  # Blue shift > Red shift

    # 3. Tiny sky (< 1% of image) -> sky_unavailable, b=0, c=0
    tiny_S = np.zeros_like(dom.S)
    tiny_S[2:6, 2:6] = True
    unavail = compute_sky_harmonization(F_lin, T_lin, tiny_S, cfg)
    assert unavail["sky_unavailable"]
    assert float(unavail["b"]) == 0.0
    assert np.all(unavail["c"] == 0.0)


def test_r62_albedo_constant_shading_and_no_cross_component_leakage():
    cfg = _load_cfg()
    H, W = 120, 160
    # Two disjoint parent objects inside M
    M = np.zeros((H, W), dtype=bool)
    parent_map = np.full((H, W), -1, dtype=np.int32)
    M[10:55, 10:150] = True
    parent_map[10:55, 10:150] = 0
    M[65:110, 10:150] = True
    parent_map[65:110, 10:150] = 1

    # 1. Constant albedo & constant shading -> d ~ 0 everywhere
    X_const = np.full((H, W, 3), 0.4, dtype=np.float32)
    A_const = np.full((H, W, 3), 0.5, dtype=np.float32)
    res_const = compute_albedo_shadow_attenuation(X_const, A_const, M, parent_map, cfg)
    assert np.max(np.abs(res_const["d_map"])) < 1e-4

    # 2. Shadow strip ONLY in parent 0 -> parent 0 lifts shadow (d > 0 in shadow),
    #    parent 1 stays ~0 (strictly zero leakage across parents), outside M == 0.
    X_shad = X_const.copy()
    X_shad[10:55, 68:76, :] = 0.12  # harsh local shadow inside parent 0 (comparable to sigma_local=4.8px)
    res_shad = compute_albedo_shadow_attenuation(X_shad, A_const, M, parent_map, cfg)
    d = res_shad["d_map"]
    assert np.all(d[~M] == 0.0)
    assert float(d[30, 72]) > 0.05  # shadow interior lifted (positive d)
    assert np.max(np.abs(d[parent_map == 1])) < 1e-4  # no leak into parent 1
    assert np.max(np.abs(d)) <= math.log(1.20) + 1e-6


def test_combiner_invariants_color_luminance_and_byte_locks():
    cfg = _load_cfg()
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(condition="C")
    dom = build_domains(rows, masks, caps, owners, ui, "C", cfg)
    assert dom.M.any() and dom.P.any()

    # 1. Zero-change bit-exact (R6.0 behavior)
    out0, st0 = apply_combiner(F, T, X, 0.0, np.zeros(3, dtype=np.float32), dom, cfg)
    assert np.array_equal(out0, F)
    assert st0["changed_pixels"] == 0

    # 2. Color-only shift preserves luminance before clipping & never touches L/K/UI/S
    c_vec = np.array([-0.05, 0.01, 0.06], dtype=np.float32)
    out_c, st_c = apply_combiner(F, T, X, 0.0, c_vec, dom, cfg)
    assert st_c["keep_max_error"] == 0 and st_c["ui_max_error"] == 0 and st_c["outside_M_max_error"] == 0
    # L pixels unchanged byte-for-byte when l=0 and allow_color_on_M=False
    assert np.array_equal(out_c[dom.L], F[dom.L])
    assert np.array_equal(out_c[dom.S], F[dom.S])
    assert np.array_equal(out_c[dom.K], T[dom.K])
    assert np.array_equal(out_c[dom.UI], X[dom.UI])
    # Check luminance preservation in linear domain on non-clipped P interior
    F_lin = linear(F / np.float32(255.0))
    O_lin = linear(out_c / np.float32(255.0))
    interior_P = dom.P & (dom.w_P >= 0.99) & (F_lin.max(axis=-1) < 0.8) & (F_lin.min(axis=-1) > 0.05)
    assert interior_P.any()
    assert np.max(np.abs(luminance(O_lin)[interior_P] - luminance(F_lin)[interior_P])) < 0.012

    # 3. Light shift on L respects [min(0.80 Y(T), Y(F)), max(1.20 Y(T), Y(F))]
    out_l, _ = apply_combiner(F, T, X, np.float32(0.50), np.zeros(3, dtype=np.float32), dom, cfg)
    Y_T = luminance(linear(T / np.float32(255.0)))
    Y_F = luminance(F_lin)
    Y_O = luminance(linear(out_l / np.float32(255.0)))
    M_L = dom.M & dom.L
    y_hi = np.maximum(1.20 * Y_T, Y_F)
    assert float(np.max(Y_O[M_L] - y_hi[M_L])) < 0.015  # uint8 sRGB quantization tolerance

    # 4. Empty M returns F byte-for-byte
    empty_dom = build_domains(
        [rows[0]], masks[:1], permissions([rows[0]], masks[:1], ui, "B3", "C"),
        light_owners([rows[0]], masks[:1], permissions([rows[0]], masks[:1], ui, "B3", "C"), "B3", "C"),
        ui, "C", cfg,
    )
    assert not empty_dom.M.any()
    out_e, st_e = apply_combiner(F, T, X, np.float32(0.1), c_vec, empty_dom, cfg)
    assert np.array_equal(out_e, F) and st_e["empty_M"]

    # 5. Condition A has P empty (road is Light-only in A)
    Xa, Ta, Fa, rows_a, masks_a, caps_a, owners_a, uia = _make_synthetic_scene(condition="A")
    dom_a = build_domains(rows_a, masks_a, caps_a, owners_a, uia, "A", cfg)
    assert dom_a.M.any() and not dom_a.P.any()

    # 6. R6.3-Lstar applies color on L while keeping K, UI, and S byte-exact
    out_ls, st_ls = apply_combiner(F, T, X, 0.0, c_vec, dom, cfg, allow_color_on_M=True)
    assert st_ls["keep_max_error"] == 0 and st_ls["ui_max_error"] == 0 and st_ls["outside_M_max_error"] == 0
    assert not np.array_equal(out_ls[dom.L], F[dom.L])
    assert np.array_equal(out_ls[dom.S], F[dom.S])


def test_geodesic_tile_smoothing_constant_and_no_leak():
    cfg = _load_cfg()
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(condition="C")
    dom = build_domains(rows, masks, caps, owners, ui, "C", cfg)

    # Constant field invariant
    const_g = np.where(dom.M, np.float32(0.73), np.float32(0.0))
    na_none = np.zeros_like(dom.M)
    sm_const = smooth_xai_gates(
        const_g, dom.M, rows, masks, dom.parent_id_map, dom.label_map, dom.parent_ids, na_none, grid=3, radius=24.0
    )
    assert np.allclose(sm_const[dom.M], 0.73, atol=1e-6)
    assert np.all(sm_const[~dom.M] == 0.0)

    # Step across tile 0 (g=0.2) and tile 1 (g=0.8), tile 2 locked NA (g=0.0)
    raw = np.zeros_like(const_g)
    raw[masks[1]] = 0.9  # building (different parent)
    raw[masks[2]] = 0.2  # road tile 0
    raw[masks[3]] = 0.8  # road tile 1
    na_mask = masks[4].copy()  # road tile 2 locked NA
    sm = smooth_xai_gates(
        raw, dom.M, rows, masks, dom.parent_id_map, dom.label_map, dom.parent_ids, na_mask, grid=3, radius=24.0
    )
    # Building untouched (different parent)
    assert np.allclose(sm[masks[1]], 0.9, atol=1e-6)
    # Locked NA tile stays strictly 0
    assert np.all(sm[na_mask] == 0.0)
    # Cut between tile 0 and tile 1 meets continuously near midpoint 0.5
    x_cut = dom.M.shape[1] // 3
    assert abs(float(sm[80, x_cut - 1]) - 0.5) < 0.03
    assert abs(float(sm[80, x_cut]) - 0.5) < 0.03


def test_r64_scoring_monotonicity_na_controls_and_uniform_budget():
    cfg = _load_cfg()
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(condition="C")
    dom = build_domains(rows, masks, caps, owners, ui, "C", cfg)
    l_field = np.full(dom.M.shape, 0.12, dtype=np.float32)
    c_vec = np.array([-0.04, 0.00, 0.05], dtype=np.float32)

    # Deterministic mock StreetCLIP: class 0 score drops linearly with mean brightness shift
    # inside building (left middle), whereas road shifts cause zero drop.
    def mock_streetclip(images):
        scores = np.zeros((len(images), 3), dtype=np.float32)
        ref_b = float(F[30:64, 0:72].mean())
        for i, img in enumerate(images):
            delta_b = abs(float(img[30:64, 0:72].mean()) - ref_b) / 255.0
            scores[i, 0] = 0.80 - 0.50 * delta_b  # target
            scores[i, 1] = 0.40 + 0.10 * delta_b  # confuser
            scores[i, 2] = 0.10
        return scores

    res = score_r64_photometric_evidence(
        F, T, X, l_field, c_vec, dom, rows, masks,
        class_id=0, confuser_id=1, source_id="Test/img.jpg",
        streetclip_fn=mock_streetclip, cfg=cfg, batch_size=4,
    )
    recs = {(r["region_id"], r["branch"]): r for r in res["records"]}
    bld_rec = recs[("bld_0", "light")]
    road0_rec = recs[("road_0:2:0", "light")]
    assert bld_rec["status"] == "active"
    assert road0_rec["status"] == "active"
    # Building drops target score strongly -> lower gate than road tile (zero drop -> g=1)
    assert bld_rec["I"] > road0_rec["I"]
    assert bld_rec["g"] < road0_rec["g"]
    assert abs(road0_rec["g"] - 1.0) < 1e-6
    assert len(bld_rec["offsets"]) >= 4

    # R6.4-Uniform matches exact weighted mean gate & preserves locked NA
    uni = compute_uniform_gates(
        res["g_light_smooth"], res["g_color_smooth"], dom, l_field, c_vec, res["na_light"], res["na_color"]
    )
    assert not uni["light_noop"]
    M_elig = dom.M & (~res["na_light"])
    w = np.abs(dom.w_M[M_elig] * l_field[M_elig])
    expected_uni = float((w * res["g_light_smooth"][M_elig]).sum() / w.sum())
    assert abs(uni["g_uniform_light"] - expected_uni) < 1e-6

    # Zero denominator returns no-op
    uni_zero = compute_uniform_gates(
        res["g_light_smooth"], res["g_color_smooth"], dom, np.zeros_like(l_field),
        np.zeros(3, dtype=np.float32), res["na_light"], res["na_color"],
    )
    assert uni_zero["light_noop"] and uni_zero["color_noop"]

    # Non-finite StreetCLIP output raises ValueError
    def bad_streetclip(images):
        arr = np.zeros((len(images), 3), dtype=np.float32)
        arr[0, 0] = np.nan
        return arr

    with pytest.raises(ValueError):
        score_r64_photometric_evidence(
            F, T, X, l_field, c_vec, dom, rows, masks, 0, 1, "Test/img.jpg", bad_streetclip, cfg
        )


def test_albedo_512_geometry_pad_unpad_roundtrip_and_diagnostics():
    cfg = _load_cfg()
    H, W = 662, 1536
    # Smooth gradient + distinct landmark rectangle -> verify alignment after pad/unpad
    yy, xx = np.indices((H, W))
    img = np.stack([(xx * 255 // W), (yy * 255 // H), ((xx + yy) * 127 // (W + H))], axis=-1).astype(np.uint8)
    sq, meta = pad_to_square(img, target_size=512, pad_mode="reflect", resample="bicubic")
    assert sq.shape == (512, 512, 3)
    assert meta["resized_width"] == 512 and meta["resized_height"] == 221
    assert meta["pad_top"] == 145 and meta["pad_bottom"] == 146
    rec = unpad_and_resample(sq, meta)
    assert rec.shape == (H, W, 3)
    # Alignment check: smooth ramp error < 1.5 RGB
    assert float(np.abs(rec.astype(np.float32) - img.astype(np.float32)).mean()) < 1.5

    # Diagnostics smoke on synthetic scene
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(condition="C")
    dom = build_domains(rows, masks, caps, owners, ui, "C", cfg)
    sky = compute_sky_harmonization(linear(F / np.float32(255.0)), linear(T / np.float32(255.0)), dom.S, cfg)
    diag = compute_round6_diagnostics(X, T, F, F, linear(X / np.float32(255.0)), dom, dom.M, sky, cfg)
    assert diag["M"]["rgb_mae"] == 0.0
    assert "building" in diag["by_class"]


def test_r64_tiny_region_insufficient_controls_noop_and_log_shift_controls(tmp_path):
    cfg = _load_cfg()
    H, W = 96, 144
    X, T, F, rows, masks, caps, owners, ui = _make_synthetic_scene(H=H, W=W, condition="C")

    # Add a tiny building (< 0.25% of image: 10 pixels out of 13824 = 0.072%)
    tiny_m = np.zeros((H, W), dtype=bool)
    tiny_m[32:34, 80:85] = True
    rows_ext = list(rows) + [{
        "region_id": "tiny_bld", "parent_region_id": "tiny_bld", "semantic_label": "building",
        "tile": None, "detector_score": 0.99, "permissions": {"C": {"B3": "light_only"}}, "controls": [],
    }]
    masks_ext = np.concatenate([masks, tiny_m[None, ...]], axis=0)
    caps_ext = permissions(rows_ext, masks_ext, ui, "B3", "C")
    owners_ext = light_owners(rows_ext, masks_ext, caps_ext, "B3", "C")
    dom_ext = build_domains(rows_ext, masks_ext, caps_ext, owners_ext, ui, "C", cfg)

    calls = {"images": 0}

    def counting_clip(images):
        calls["images"] += len(images)
        return np.tile(np.array([[0.7, 0.5, 0.1]], dtype=np.float32), (len(images), 1))

    # 1. Zero l and zero c -> all eligible regions become inactive_noop -> only F itself scored (1 image!)
    res_noop = score_r64_photometric_evidence(
        F, T, X, np.zeros((H, W), dtype=np.float32), np.zeros(3, dtype=np.float32),
        dom_ext, rows_ext, masks_ext, 0, 1, "Test/noop.jpg", counting_clip, cfg,
    )
    recs = {(r["region_id"], r["branch"]): r for r in res_noop["records"]}
    assert recs[("tiny_bld", "light")]["na_reason"] == "too_small"
    assert recs[("tiny_bld", "light")]["g"] == 0.0
    assert recs[("bld_0", "light")]["status"] == "inactive_noop"
    assert calls["images"] == 1  # only baseline F was evaluated!

    # 2. Region occupying nearly full width/height cannot shift >= 4 legal positions off UI -> insufficient_controls
    huge_m = np.ones((H, W), dtype=bool)
    huge_m[ui] = False
    rows_huge = [{
        "region_id": "huge_bld", "parent_region_id": "huge_bld", "semantic_label": "building",
        "tile": None, "detector_score": 0.9, "permissions": {"C": {"B3": "light_only"}}, "controls": [],
    }]
    caps_h = permissions(rows_huge, huge_m[None, ...], ui, "B3", "C")
    owners_h = light_owners(rows_huge, huge_m[None, ...], caps_h, "B3", "C")
    dom_h = build_domains(rows_huge, huge_m[None, ...], caps_h, owners_h, ui, "C", cfg)
    res_h = score_r64_photometric_evidence(
        F, T, X, np.full((H, W), 0.15, dtype=np.float32), np.zeros(3, dtype=np.float32),
        dom_h, rows_huge, huge_m[None, ...], 0, 1, "Test/huge.jpg", counting_clip, cfg,
    )
    assert res_h["records"][0]["na_reason"] == "insufficient_controls"
    assert res_h["records"][0]["g"] == 0.0

    # 3. apply_log_field_on_F shifts log field without copying RGB content from source patch
    F_lin = linear(F / np.float32(255.0))
    a_sh = np.zeros((H, W), dtype=np.float32)
    a_sh[10:20, 10:20] = 0.15
    ctrl_img = apply_log_field_on_F(F_lin, F, a_sh, None, cfg)
    assert np.array_equal(ctrl_img[a_sh == 0], F[a_sh == 0])
    assert float(ctrl_img[10:20, 10:20].mean()) > float(F[10:20, 10:20].mean())
