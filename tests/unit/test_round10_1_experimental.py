"""Unit and integration tests for Phase 5 Round 10.1:
Ambient Night Relighting & Semantic Window Emission under Hard Geographic Preservation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from geocera.experimental.round10_0 import SOLO_PRED_TO_NEW, map_pred_id_to_new_id
from geocera.experimental.round10_1 import (
    EligibleWindow,
    apply_ambient_relighting,
    apply_control_c1_brightness_matched,
    apply_control_c3_uniform_matched,
    apply_control_c4_neutral_matched,
    apply_headroom_preserving_emission,
    build_ambient_domain,
    cie_illuminant_a_fallback,
    compute_factorial_2x2,
    deterministic_rng,
    enforce_hard_keep_and_verify,
    exact_paired_permutation_pvalue,
    generate_control_c2_shuffled_shifts,
    holm_bonferroni,
    inward_feather_smoothstep,
    linear_f32_to_srgb_u8,
    load_round10_1_config,
    load_solo_window_illuminants,
    luminance_linear,
    masked_bilateral_exact_reference,
    masked_bilateral_fast,
    precompute_ambient_decomposition,
    render_window_emission,
    sample_window_activations,
    srgb_u8_to_linear_f32,
    xyz_e_to_normalized_srgb,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT


@pytest.fixture()
def r101_cfg() -> dict:
    return load_round10_1_config(Path("configs/round10_1_experimental.json"))


def test_linear_srgb_roundtrip_and_luminance() -> None:
    vals = np.arange(256, dtype=np.uint8)[:, None, None]
    rgb = np.repeat(vals, 3, axis=2)
    lin = srgb_u8_to_linear_f32(rgb)
    assert lin.dtype == np.float32
    assert float(lin.min()) == 0.0 and math.isclose(float(lin.max()), 1.0, rel_tol=1e-6)
    back = linear_f32_to_srgb_u8(lin)
    assert np.array_equal(back, rgb)
    y = luminance_linear(lin)
    assert np.allclose(y, lin[..., 0], atol=1e-6)


def test_masked_bilateral_matches_exact_reference_and_isolates_components() -> None:
    rng = np.random.default_rng(7)
    h, w = 24, 32
    log_lum = rng.normal(-3.0, 0.8, size=(h, w)).astype(np.float32)
    # Two separate components with a sharp K barrier between them
    m1 = np.zeros((h, w), dtype=bool)
    m1[2:12, 2:12] = True
    log_lum[2:12, 7:12] += 2.5  # strong internal edge inside component 1
    log_lum[:, 14:] += 20.0  # huge sentinel outside m1 that must NEVER leak into m1!

    ref = masked_bilateral_exact_reference(log_lum, m1, sigma_s=3.0, sigma_r=1.0, radius=9)
    fast = masked_bilateral_fast(log_lum, m1, sigma_s=3.0, sigma_r=1.0, radius=9, range_step_ev=0.05)

    max_err = float(np.max(np.abs(fast[m1] - ref[m1])))
    assert max_err < 2e-3, f"Fast masked bilateral deviated from exact reference: max_err={max_err}"
    # Outside m1 must stay untouched
    assert np.array_equal(fast[~m1], log_lum[~m1])
    # Sentinel +20.0 outside m1 must not contaminate m1
    assert float(fast[m1].max()) < 5.0


def test_ambient_identity_kappa_1_and_empty_mask(r101_cfg: dict) -> None:
    h, w = 24, 32
    rng = np.random.default_rng(11)
    rgb_f = rng.integers(5, 180, size=(h, w, 3), dtype=np.uint8)
    rgb_t = rng.integers(5, 180, size=(h, w, 3), dtype=np.uint8)
    f_lin = srgb_u8_to_linear_f32(rgb_f)
    t_lin = srgb_u8_to_linear_f32(rgb_t)

    # Empty M_A -> bit-exact F
    empty_ma = np.zeros((h, w), dtype=bool)
    empty_pid = np.full((h, w), -1, dtype=np.int32)
    dec_empty = precompute_ambient_decomposition(f_lin, empty_ma, empty_pid, r101_cfg)
    out_empty, st_empty = apply_ambient_relighting(f_lin, t_lin, empty_ma, dec_empty, kappa=0.5, cfg=r101_cfg)
    assert np.array_equal(out_empty, f_lin)
    assert st_empty["m_a_px"] == 0

    # Non-empty M_A with kappa=1.0 -> bit-exact F even if Y(F) != Y(T)
    m_a = np.zeros((h, w), dtype=bool)
    m_a[4:20, 4:28] = True
    pid = np.where(m_a, 0, -1).astype(np.int32)
    dec = precompute_ambient_decomposition(f_lin, m_a, pid, r101_cfg)
    out_k1, st_k1 = apply_ambient_relighting(f_lin, t_lin, m_a, dec, kappa=1.0, cfg=r101_cfg)
    assert np.array_equal(out_k1, f_lin)
    assert st_k1["clamped_px"] == 0

    # kappa=0.0 compresses base std toward 0 on M_A
    out_k0, st_k0 = apply_ambient_relighting(f_lin, t_lin, m_a, dec, kappa=0.0, cfg=r101_cfg)
    assert st_k0["base_std_after"] < 1e-6
    assert np.array_equal(out_k0[~m_a], f_lin[~m_a])


def test_deterministic_rng_and_solo_class_mapping() -> None:
    r1 = deterministic_rng("64:27", 0, 5, "window_activation").random(5)
    r2 = deterministic_rng("64:27", 0, 5, "window_activation").random(5)
    r3 = deterministic_rng("64:27", 1, 5, "window_activation").random(5)
    assert np.array_equal(r1, r2)
    assert not np.array_equal(r1, r3)
    assert SOLO_PRED_TO_NEW[1] == 1 and SOLO_PRED_TO_NEW[8] == 11
    assert map_pred_id_to_new_id(np.array([[1, 8]], dtype=np.uint8)).tolist() == [[1, 11]]


def test_illuminant_chromaticity_ev_scaling_and_headroom() -> None:
    # Equal-energy white E=(1,1,1) adapted to D65 must map to neutral (1,1,1)
    neutral = xyz_e_to_normalized_srgb(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(neutral["rgb_linear_norm"], [1.0, 1.0, 1.0], atol=1e-4)
    assert math.isclose(neutral["luminance_check"], 1.0, rel_tol=1e-6)

    fb = cie_illuminant_a_fallback()
    assert math.isclose(fb["luminance_check"], 1.0, rel_tol=1e-6)
    # Warm illuminant has R > G > B
    c_a = fb["rgb_linear_norm"]
    assert c_a[0] > c_a[1] > c_a[2] > 0.0

    # Fallback when file does not exist
    ills, meta = load_solo_window_illuminants(None)
    assert meta["used_fallback"] is True and len(ills) == 1

    # Headroom scaling preserves emission hue ratios (E_eff_R / E_eff_G == E_R / E_G)
    base = np.array([[[0.7, 0.7, 0.7]]], dtype=np.float32)
    em = np.array([[[0.6, 0.3, 0.15]]], dtype=np.float32)  # R overflows 0.7+0.6=1.3 -> scale=0.5
    out, eff, st = apply_headroom_preserving_emission(base, em)
    assert st["headroom_clamped_px"] == 1
    assert math.isclose(float(out[0, 0, 0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(eff[0, 0, 0] / eff[0, 0, 1]), 2.0, rel_tol=1e-5)
    assert math.isclose(float(eff[0, 0, 1] / eff[0, 0, 2]), 2.0, rel_tol=1e-5)


def test_zero_activation_identity_controls_and_hard_keep_invariants(r101_cfg: dict) -> None:
    h, w = 40, 60
    rgb_x = np.full((h, w, 3), 180, dtype=np.uint8)
    rgb_t = np.full((h, w, 3), 60, dtype=np.uint8)
    rgb_f = np.full((h, w, 3), 62, dtype=np.uint8)
    rgb_f[:5, :] = 180  # UI strip matches X
    rgb_f[35:, :] = 60  # K strip matches T

    caps = np.full((h, w), LIGHT, dtype=np.uint8)
    caps[:5, :] = KEEP
    caps[35:, :] = KEEP
    caps[5:12, 50:] = INPAINT
    ui_mask = np.zeros((h, w), dtype=bool)
    ui_mask[:5, :] = True

    f_lin = srgb_u8_to_linear_f32(rgb_f)
    t_lin = srgb_u8_to_linear_f32(rgb_t)

    # Single window inside L facade
    w_mask = np.zeros((h, w), dtype=bool)
    w_mask[10:20, 10:20] = True
    parent_mask = np.zeros((h, w), dtype=bool)
    parent_mask[5:35, 0:50] = True
    win = EligibleWindow(
        instance_id=1,
        solo_area_px=100,
        w_mask=w_mask,
        w_area_px=100,
        a_i=1.0,
        bbox_xyxy=(10, 10, 20, 20),
        parent_region_id="r0",
        parent_semantic_label="building",
        parent_mask=parent_mask,
        prob_map_crop=np.full((10, 10), 0.8, dtype=np.float32),
        feather_crop=inward_feather_smoothstep(w_mask[10:20, 10:20], 3),
        y_ref_i=0.05,
        y_ref_source="local_ring",
        n_ref_px=200,
    )
    ill = cie_illuminant_a_fallback()
    draw_off = [{"instance_id": 1, "z_i": 0, "c_i": ill["rgb_linear_norm"]}]
    draw_on = [{"instance_id": 1, "z_i": 1, "c_i": ill["rgb_linear_norm"]}]

    # Zero activation -> exact identity F
    out_off, _, st_off = render_window_emission(f_lin, [win], draw_off, delta_ev=2.0)
    assert np.array_equal(out_off, f_lin) and st_off["n_active_windows"] == 0

    # Active window + EV monotonicity (EV 3 > EV 2 > EV 1)
    out_ev1, _, st_ev1 = render_window_emission(f_lin, [win], draw_on, delta_ev=1.0)
    out_ev2, _, st_ev2 = render_window_emission(f_lin, [win], draw_on, delta_ev=2.0)
    out_ev3, _, st_ev3 = render_window_emission(f_lin, [win], draw_on, delta_ev=3.0)
    assert st_ev3["total_emission_luminance"] > st_ev2["total_emission_luminance"] > st_ev1["total_emission_luminance"] > 0.0

    # C3 Uniform Matched & C4 Neutral Matched match W-only total emission luminance
    _, _, st_c3 = apply_control_c3_uniform_matched(f_lin, [win], draw_on, 2.0, st_ev2["total_emission_luminance"], r101_cfg)
    _, _, st_c4 = apply_control_c4_neutral_matched(f_lin, [win], draw_on, 2.0, st_ev2["total_emission_luminance"], r101_cfg)
    assert st_c3["rel_err"] < 1e-4
    assert st_c4["rel_err"] < 1e-4

    # C2 Spatially Shuffled finds valid shifts disjoint from K, U, and original window
    shifts, c2_meta = generate_control_c2_shuffled_shifts(
        slot_id="64:27", seed=0, f_lin=f_lin, windows=[win], draws=draw_on,
        all_solo_windows=w_mask, caps=caps, ui_mask=ui_mask, delta_ev=2.0,
        target_emission_lum=st_ev2["total_emission_luminance"], cfg=r101_cfg,
    )
    assert c2_meta["n_valid_shifts"] >= 1
    for sh in shifts:
        assert not np.any(sh["allowed_mask"] & w_mask)
        assert not np.any(sh["allowed_mask"] & (caps == KEEP))
        assert not np.any(sh["allowed_mask"] & ui_mask)

    # C1 Ambient Brightness-Matched matches Ambient mean luminance on M_A
    m_a = parent_mask & (caps == LIGHT)
    pid = np.where(m_a, 0, -1).astype(np.int32)
    f_grad = f_lin.copy()
    f_grad[:, :25] *= 0.6
    f_grad[:, 25:] *= 1.4
    dec = precompute_ambient_decomposition(f_grad, m_a, pid, r101_cfg)
    out_amb, _ = apply_ambient_relighting(f_grad, t_lin, m_a, dec, kappa=0.5, cfg=r101_cfg)
    target_mean = float(luminance_linear(out_amb)[m_a].mean())
    _, st_c1 = apply_control_c1_brightness_matched(f_grad, t_lin, m_a, dec["feather_w"], target_mean, r101_cfg)
    assert st_c1["abs_err"] < 1e-5

    # Hard Keep / UI / outside-mask / R enforcement
    out_u8, inv = enforce_hard_keep_and_verify(
        out_ev2, rgb_x=rgb_x, rgb_t=rgb_t, rgb_f=rgb_f, caps=caps, ui_mask=ui_mask, allowed_edit_mask=w_mask,
    )
    assert inv == {"keep_pixel_error": 0, "ui_byte_error": 0, "outside_allowed_error": 0, "r_unchanged_error": 0}
    assert np.array_equal(out_u8[ui_mask], rgb_x[ui_mask])


def test_statistical_helpers_exact_perm_holm_and_factorial() -> None:
    # For n=5 all positive deltas, exact two-sided permutation p = 2 / 2^5 = 0.0625
    p = exact_paired_permutation_pvalue(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert math.isclose(p, 0.0625, rel_tol=1e-9)

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert [round(x, 4) for x in adj] == [0.03, 0.08, 0.2]

    fac = compute_factorial_2x2(["S1", "S2", "S3"], [0, 0, 0], [1, 1, 1], [2, 2, 2], [4, 4, 4])
    assert math.isclose(fac["ambient_main"]["mean_delta"], 1.5)
    assert math.isclose(fac["window_main"]["mean_delta"], 2.5)
    assert math.isclose(fac["ambient_x_window_interaction"]["mean_delta"], 1.0)
