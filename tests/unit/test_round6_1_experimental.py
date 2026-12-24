"""Unit tests for experimental Phase 5 Round 6.1 (Albedo Ablation & Sensitivity)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from geocera.experimental.round6 import (
    apply_combiner,
    build_domains,
    compute_albedo_shadow_attenuation,
    compute_sky_harmonization,
    load_round6_config,
    luminance,
)
from geocera.experimental.round6_1 import (
    apply_combiner_r61,
    build_independent_shadow_masks,
    compute_round6_1_diagnostics,
    enumerate_round6_1_specs,
    evaluate_d_map,
    evaluate_sky_shift,
    load_round6_1_config,
    precompute_shading_field,
    precompute_sky_stats,
    solve_matched_beta,
)
from geocera.generation.color import linear
from geocera.generation.policy import INPAINT, KEEP, LIGHT


def _synthetic_scene():
    H, W = 120, 160
    r6_cfg, _ = load_round6_config(Path("configs/round6_experimental.json"))
    r61_cfg, _ = load_round6_1_config(Path("configs/round6_1_experimental.json"))

    X = np.full((H, W, 3), 150, dtype=np.uint8)
    X[:35, :] = [140, 175, 220]  # sky
    X[35:90, 20:140] = [165, 155, 145]  # building wall (lit)
    X[50:80, 68:78] = [55, 50, 45]  # narrow hard shadow band on wall
    X[90:120, 20:140] = [110, 110, 115]  # road
    X[95:115, 70:80] = [38, 38, 40]  # road shadow

    # Albedo: wall is uniform reflectance (shadow removed); also make a dark corner with Y_A < 0.02
    A = X.copy()
    A[50:80, 68:78] = [165, 155, 145]
    A[95:115, 70:80] = [110, 110, 115]
    A[36:48, 22:36] = [10, 10, 10]  # dark albedo patch to test shared vs standalone mask

    ui = np.zeros((H, W), dtype=bool)
    ui[0:10, 0:15] = True

    T = np.clip((X.astype(np.float32) * 0.8), 0, 255).astype(np.uint8)
    T[ui] = X[ui]
    F = T.copy()
    F[:35, :] = [135, 125, 145]  # twilight sky shift

    caps = np.full((H, W), KEEP, dtype=np.int32)
    caps[:35, :] = INPAINT
    caps[35:90, 20:140] = LIGHT
    caps[90:120, 20:140] = INPAINT
    caps[ui] = KEEP

    rows = [
        {"region_id": "sky0", "parent_region_id": "sky0", "semantic_label": "sky", "detector_score": 0.9, "permissions": {"C": {"B3": "inpaint"}}},
        {"region_id": "b0", "parent_region_id": "b0", "semantic_label": "building", "detector_score": 0.9, "permissions": {"C": {"B3": "light_only"}}},
        {"region_id": "r0", "parent_region_id": "r0", "semantic_label": "road", "detector_score": 0.9, "permissions": {"C": {"B3": "inpaint"}}},
    ]
    masks = np.zeros((3, H, W), dtype=bool)
    masks[0, :35, :] = True
    masks[1, 35:90, 20:140] = True
    masks[2, 90:120, 20:140] = True

    owners_L = np.full((H, W), -1, dtype=np.int32)
    owners_L[caps == LIGHT] = 1
    F[caps == KEEP] = T[caps == KEEP]
    F[ui] = X[ui]

    dom = build_domains(rows, masks, caps, owners_L, ui, "C", r6_cfg, method="B3")
    return X, T, F, A, dom, r6_cfg, r61_cfg


def test_r61_bit_exact_parity_with_round6():
    X, T, F, A, dom, r6_cfg, _ = _synthetic_scene()
    X_lin = linear(X / np.float32(255.0))
    T_lin = linear(T / np.float32(255.0))
    F_lin = linear(F / np.float32(255.0))
    A_lin = linear(A / np.float32(255.0))
    Y_F, Y_T = luminance(F_lin), luminance(T_lin)

    # Sky parity at alpha = 0.25
    sky_r6 = compute_sky_harmonization(F_lin, T_lin, dom.S, r6_cfg)
    sky_cache = precompute_sky_stats(F_lin, T_lin, dom.S, r6_cfg)
    sky_r61 = evaluate_sky_shift(sky_cache, 0.25, r6_cfg)
    assert math.isclose(float(sky_r6["b"]), float(sky_r61["b"]), abs_tol=1e-7)
    assert np.allclose(sky_r6["c"], sky_r61["c"], atol=1e-7)

    # Albedo d_map parity at beta = 0.50, d_bound = 1.20
    r62_r6 = compute_albedo_shadow_attenuation(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg)
    alb_cache = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="albedo")
    d_r61, _ = evaluate_d_map(alb_cache, 0.50, 1.20)
    assert np.allclose(r62_r6["d_map"], d_r61, atol=1e-7)

    # R6.3 combiner bit-exact parity
    l_r6 = (sky_r6["b"] + r62_r6["d_map"]).astype(np.float32)
    out_r6, _ = apply_combiner(F, T, X, l_r6, sky_r6["c"], dom, r6_cfg)
    out_r61, st = apply_combiner_r61(
        F, T, X, F_lin, T_lin, Y_F, Y_T,
        (sky_r61["b"] + d_r61).astype(np.float32), sky_r61["c"], dom, r6_cfg,
        a_ratio_bound=1.20,
    )
    assert np.array_equal(out_r6, out_r61)
    assert st["keep_max_error"] == 0 and st["ui_max_error"] == 0 and st["outside_M_max_error"] == 0


def test_albedo_free_shared_vs_standalone_masks_and_matched_budget():
    X, T, F, A, dom, r6_cfg, _ = _synthetic_scene()
    X_lin = linear(X / np.float32(255.0))
    A_lin = linear(A / np.float32(255.0))

    alb = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="albedo")
    f_shared = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="free_shared")
    f_stand = precompute_shading_field(X_lin, None, dom.M, dom.parent_id_map, r6_cfg, mode="free_standalone")

    # Shared free mask must equal albedo valid mask identically
    assert np.array_equal(alb.valid_mask, f_shared.valid_mask)
    # Standalone free mask includes the dark-albedo patch (Y_X >= 0.02, Y_A < 0.02), so strictly >= shared
    assert f_stand.valid_pixels > f_shared.valid_pixels
    assert np.all(f_stand.valid_mask | (~f_shared.valid_mask))

    # Matched budget bisection brings Free weighted |d| close to Albedo
    d_alb, _ = evaluate_d_map(alb, 0.50, 1.20)
    mb = solve_matched_beta(d_alb, f_shared, dom.w_M, dom.M, 1.20)
    assert mb["beta_matched"] > 0.0
    assert abs(mb["matched_budget"] - mb["target_budget"]) <= 1e-4 * max(1.0, mb["target_budget"])


def test_sensitivity_saturation_and_ofat_bounds():
    X, T, F, A, dom, r6_cfg, r61_cfg = _synthetic_scene()
    X_lin = linear(X / np.float32(255.0))
    T_lin = linear(T / np.float32(255.0))
    F_lin = linear(F / np.float32(255.0))
    A_lin = linear(A / np.float32(255.0))
    Y_F, Y_T = luminance(F_lin), luminance(T_lin)

    alb = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="albedo")
    d_lo, sat_lo = evaluate_d_map(alb, 1.0, 1.10)
    d_hi, sat_hi = evaluate_d_map(alb, 1.0, 1.40)
    # Tighter bound (1.10) must saturate at least as many pixels as wider bound (1.40)
    assert sat_lo >= sat_hi
    assert float(np.max(np.abs(d_lo))) <= math.log(1.10) + 1e-5
    assert float(np.max(np.abs(d_hi))) <= math.log(1.40) + 1e-5

    # Combiner hard invariants hold even at widest bound (1.40)
    sky = precompute_sky_stats(F_lin, T_lin, dom.S, r6_cfg)
    sk = evaluate_sky_shift(sky, 1.0, r6_cfg)
    out, st = apply_combiner_r61(
        F, T, X, F_lin, T_lin, Y_F, Y_T,
        (sk["b"] + d_hi).astype(np.float32), sk["c"], dom, r6_cfg,
        a_ratio_bound=1.40,
    )
    assert st["keep_max_error"] == 0 and st["ui_max_error"] == 0 and st["outside_M_max_error"] == 0
    assert np.array_equal(out[dom.K], T[dom.K])
    assert np.array_equal(out[dom.UI], X[dom.UI])
    assert np.array_equal(out[~dom.M], F[~dom.M])

    # Albedo-independent shadow metrics detect shadow attenuation
    f_stand = precompute_shading_field(X_lin, None, dom.M, dom.parent_id_map, r6_cfg, mode="free_standalone")
    dark, lit = build_independent_shadow_masks(f_stand, r61_cfg)
    diag0 = compute_round6_1_diagnostics(F, F_lin, Y_F, F, dom, sky, f_stand, dark, lit, r6_cfg, r61_cfg)
    diag1 = compute_round6_1_diagnostics(F, F_lin, Y_F, out, dom, sky, f_stand, dark, lit, r6_cfg, r61_cfg)
    assert diag1["indep_local_luma_contrast"] < diag0["indep_local_luma_contrast"]
    assert diag1["indep_shadow_gap"] < diag0["indep_shadow_gap"]


def test_enumerate_specs_deduplication_and_completeness():
    r61_cfg, _ = load_round6_1_config(Path("configs/round6_1_experimental.json"))
    specs = enumerate_round6_1_specs(r61_cfg)
    ids = {s["config_id"] for s in specs}
    all_names = set(ids)
    for s in specs:
        all_names.update(s["aliases"])

    # Every required ablation point exists
    for req in ("R6.0", "R6.1", "R6.2", "R6.2-Free-Shared", "R6.2-Free", "R6.3", "R6.3-Free-Shared", "R6.3-Free"):
        assert req in ids
    # Every factorial grid point exists (either canonical or deduplicated alias)
    for tag in ("albedo", "free"):
        for a in (0.0, 0.25, 0.5, 1.0):
            for b in (0.0, 0.25, 0.5, 0.75, 1.0):
                assert f"grid_{tag}_a{a:.2f}_b{b:.2f}" in all_names
    # Every OFAT clipping point exists
    for tag in ("albedo", "free"):
        for anch in ("orig", "full"):
            for db in (1.1, 1.2, 1.4):
                assert f"clip_{tag}_{anch}_d{db:.2f}_a1.20" in all_names
            for ab in (1.1, 1.2, 1.4):
                assert f"clip_{tag}_{anch}_d1.20_a{ab:.2f}" in all_names
    # Deduplication reduces 20*2 + 12 + 24 = 76 raw points down to 58 canonical configs
    assert len(specs) == 58
