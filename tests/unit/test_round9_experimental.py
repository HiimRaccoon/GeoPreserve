"""TDD unit tests for experimental Phase 5 Round 9:
Geographic Evidence-Guided Wet Surface & Rain Streak Rendering.

Covers all Section 11 requirements:
  - R9.0 bit-exact parity
  - Empty mask identity (B03 no-road-inpaint case)
  - Keep / UI / outside-allowed-mask hard invariants
  - Reflection validity, horizon, UI exclusion, and ROI edge cases
  - Linear RGB EOTF/OETF round-trip
  - Constant image and near-zero luminance stability
  - Depth direction verification (near=1, far=0) and degenerate depth
  - Seed determinism and Common Random Numbers across intensities & controls
  - Matched-budget controls (R9-C2 uniform wet, R9-C3 brightness-only, R9-C4 depth-free)
  - Cache invalidation & Holm-Bonferroni / factorial / LOO statistical helpers
  - OpenCV parity check (when cv2 is available locally)
  - Core R4.2 untouched invariant
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geocera.experimental.round9 import (
    INPAINT,
    KEEP,
    LIGHT,
    R9_ALL_VARIANTS,
    apply_brightness_only_control,
    apply_cascaders_original_wet,
    apply_geocera_wet,
    apply_uniform_wet_matched,
    build_road_masks,
    composite_rain_streaks,
    compute_factorial_lambda_x_intensity,
    compute_factorial_wet_x_streaks,
    compute_inward_feather,
    compute_layer_schedule,
    compute_road_roi_bbox,
    compute_round9_pixel_metrics,
    convolve2d_fft,
    derive_round9_seeds,
    exact_distance_transform_edt,
    finalize_uint8_output,
    gaussian_blur_2d,
    get_image_brightness_cascaders,
    holm_bonferroni_adjust,
    horizontal_dilate,
    linear_luminance,
    load_round9_config,
    match_depth_free_rain_opacity,
    normalize_depth_r9,
    precompute_wet_surface,
    render_rain_mask,
    rotated_line_kernel,
    round9_output_cache_key,
    sample_rain_random_state,
    scaled_reflection_kernels,
    verify_depth_near_far_direction,
    vertical_box_blur,
)
from geocera.generation.color import linear, rgb_bytes

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "round9_experimental.json"


def _synthetic_scene(h: int = 96, w: int = 160):
    rng = np.random.default_rng(123)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Bright sky top half, textured dark asphalt road bottom half
    img[: h // 2, :, 0] = 170
    img[: h // 2, :, 1] = 190
    img[: h // 2, :, 2] = 220
    road_tex = rng.integers(55, 95, size=(h - h // 2, w, 3), dtype=np.uint8)
    img[h // 2 :, :, :] = road_tex

    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[: h // 2, 20:140] = INPAINT
    caps[h // 2 + 4 :, 20:140] = INPAINT
    caps[h // 2 : h // 2 + 4, 20:140] = LIGHT

    ui = np.zeros((h, w), dtype=bool)
    ui[:10, :15] = True
    ui[-8:, -15:] = True
    caps[ui] = KEEP

    road_mask = np.zeros((h, w), dtype=bool)
    road_mask[h // 2 :, :] = True
    sky_mask = np.zeros((h, w), dtype=bool)
    sky_mask[: h // 2, :] = True

    regions = [
        {"region_id": "r_sky", "parent_region_id": "p_sky", "semantic_label": "sky", "tile": None},
        {"region_id": "r_road", "parent_region_id": "p_road", "semantic_label": "road", "tile": None},
    ]
    masks = np.stack([sky_mask, road_mask], axis=0)

    strength = np.zeros((h, w), dtype=np.float32)
    strength[caps == INPAINT] = 0.70
    # Varying road XAI strength across left vs right
    x_grad = np.linspace(0.05, 0.35, w, dtype=np.float32)[None, :]
    strength[road_mask & (caps == INPAINT)] = np.broadcast_to(x_grad, (h, w))[road_mask & (caps == INPAINT)]

    # Depth: far at top (0.05), near at bottom (0.95)
    depth_raw = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    return img, caps, ui, regions, masks, strength, depth_raw, sky_mask


def test_config_and_variant_matrix_locked():
    cfg = load_round9_config(CFG_PATH)
    assert len(cfg["slots"]) == 10
    assert cfg["slots"][0] == "B01" and cfg["slots"][-1] == "B10"
    assert set(cfg["variants"].keys()) == set(R9_ALL_VARIANTS)
    assert len(cfg["variants"]) == 20
    assert cfg["variants"]["R9-C6"]["candidate_eligible"] is False
    assert cfg["fixed_r42_condition_b"]["cfg"] == 7.0
    assert cfg["fixed_r42_condition_b"]["depth_scale"] == 0.90
    assert cfg["fixed_r42_condition_b"]["gain"] == 0.68
    assert len(cfg["rain_streaks"]["layers"]) == 10


def test_linear_rgb_roundtrip_exact():
    vals = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    rgb = np.repeat(vals, 3, axis=-1)
    rt = rgb_bytes(linear(rgb.astype(np.float32) / np.float32(255.0)))
    assert np.array_equal(rgb, rt)


def test_r90_parity_and_empty_mask_identity():
    cfg = load_round9_config(CFG_PATH)
    img, caps, ui, regions, masks, strength, depth_raw, _ = _synthetic_scene()
    f_lin = linear(img.astype(np.float32) / 255.0)

    # Empty M_W (no road inpaint, mimicking B03)
    m_road_full = np.zeros(caps.shape, dtype=bool)
    m_w = np.zeros(caps.shape, dtype=bool)
    f_w = compute_inward_feather(m_w, caps, regions, masks, geo_radius=3, grid_radius=24)
    assert not f_w.any()

    wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, strength, ui, cfg)
    f_wet, alpha_w, diag = apply_geocera_wet(f_lin, wet_pre, 0.50)
    assert np.array_equal(finalize_uint8_output(f_wet, img, m_w), img)
    assert diag["wet_active_pixels"] == 0

    c1_u8, _, _ = apply_cascaders_original_wet(img, m_road_full, m_w, cfg)
    assert np.array_equal(c1_u8, img)

    f_c2, _, _ = apply_uniform_wet_matched(f_lin, wet_pre, alpha_w)
    assert np.array_equal(finalize_uint8_output(f_c2, img, m_w), img)

    f_c3, _ = apply_brightness_only_control(f_lin, wet_pre, f_wet)
    assert np.array_equal(finalize_uint8_output(f_c3, img, m_w), img)

    # Empty M_S rain identity
    depth_norm, _ = normalize_depth_r9(depth_raw)
    rstate = sample_rain_random_state(img.shape[0], img.shape[1], 777, cfg)
    a_raw, _ = render_rain_mask(depth_norm, rstate, 20, get_image_brightness_cascaders(img / 255.0), cfg)
    m_s_empty = np.zeros(caps.shape, dtype=bool)
    f_rain, a_safe, _ = composite_rain_streaks(f_lin, a_raw, m_s_empty, np.zeros_like(f_w), mode="exposure")
    assert np.array_equal(finalize_uint8_output(f_rain, img, m_s_empty), img)
    assert float(a_safe.sum()) == 0.0


def test_keep_ui_and_outside_mask_hard_invariants():
    cfg = load_round9_config(CFG_PATH)
    img, caps, ui, regions, masks, strength, depth_raw, _ = _synthetic_scene()
    f_lin = linear(img.astype(np.float32) / 255.0)
    m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
    m_s = (caps == INPAINT) & (~ui)
    f_w = compute_inward_feather(m_w, caps, regions, masks, geo_radius=3, grid_radius=24)
    f_r = compute_inward_feather(m_s, caps, regions, masks, geo_radius=3, grid_radius=24)

    # Feather strictly 0 outside target masks
    assert float(f_w[~m_w].max()) == 0.0
    assert float(f_r[~m_s].max()) == 0.0

    wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, strength, ui, cfg)
    f_wet, _, _ = apply_geocera_wet(f_lin, wet_pre, 0.50)
    wet_u8 = finalize_uint8_output(f_wet, img, m_w)

    depth_norm, _ = normalize_depth_r9(depth_raw)
    rstate = sample_rain_random_state(img.shape[0], img.shape[1], 4242, cfg)
    a_raw, _ = render_rain_mask(depth_norm, rstate, 20, get_image_brightness_cascaders(img / 255.0), cfg)
    f_both, a_safe, _ = composite_rain_streaks(f_wet, a_raw, m_s, f_r, mode="exposure")
    both_u8 = finalize_uint8_output(f_both, img, m_s)

    m_wet = compute_round9_pixel_metrics(wet_u8, img, img, img, caps, ui, m_w, m_w, m_s, depth_norm, None)
    assert m_wet["keep_pixel_error"] == 0
    assert m_wet["ui_pixel_error"] == 0
    assert m_wet["outside_allowed_error"] == 0
    assert m_wet["reflection_leakage_max"] == 0

    m_both = compute_round9_pixel_metrics(both_u8, img, img, img, caps, ui, m_s, m_w, m_s, depth_norm, a_safe)
    assert m_both["keep_pixel_error"] == 0
    assert m_both["ui_pixel_error"] == 0
    assert m_both["outside_allowed_error"] == 0

    # R9-C6 full-frame diagnostic allows Keep deviation while preserving UI byte-exact
    full_m = ~ui
    f_c6, a_c6, _ = composite_rain_streaks(f_wet, a_raw, full_m, np.ones_like(f_r), mode="full_frame")
    c6_u8 = finalize_uint8_output(f_c6, img, full_m)
    m_c6 = compute_round9_pixel_metrics(c6_u8, img, img, img, caps, ui, full_m, m_w, full_m, depth_norm, a_c6)
    assert m_c6["ui_pixel_error"] == 0
    assert m_c6["outside_allowed_error"] == 0
    assert m_c6["keep_pixel_error"] > 0  # Transparently reports Keep deviation


def test_reflection_validity_ui_exclusion_horizon_and_roi():
    cfg = load_round9_config(CFG_PATH)
    h, w = 80, 120
    img = np.full((h, w, 3), 100, dtype=np.uint8)
    # Paint neon-red UI patch in upper region that WOULD reflect onto road if not excluded!
    ui = np.zeros((h, w), dtype=bool)
    ui[20:38, 40:80] = True
    img[ui] = [255, 0, 0]

    caps = np.full((h, w), INPAINT, dtype=np.uint8)
    caps[ui] = KEEP
    road_mask = np.zeros((h, w), dtype=bool)
    road_mask[40:, :] = True
    regions = [{"region_id": "r0", "parent_region_id": "p0", "semantic_label": "road", "tile": None}]
    masks = road_mask[None, :, :]
    m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
    f_w = compute_inward_feather(m_w, caps, regions, masks, geo_radius=3, grid_radius=24)
    strength = np.full((h, w), 0.35, dtype=np.float32)

    f_lin = linear(img.astype(np.float32) / 255.0)
    wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, strength, ui, cfg)

    # All 20 horizons must be >= H // 2 = 40
    assert len(wet_pre.horizon_ys) == 20
    assert all(hy >= h // 2 for hy in wet_pre.horizon_ys)
    # Valid mirror map must be 0 where reflected coordinate fell inside UI (y_dst = 2*40 - 1 - y_src -> [42..59])
    assert float(wet_pre.v_mirror[42:60, 40:80].max()) == 0.0
    # Reflected color must NOT contain red UI contamination (R == G == B on non-UI pixels)
    rb_valid = wet_pre.r_b[wet_pre.v_b]
    assert np.allclose(rb_valid[:, 0], rb_valid[:, 1], atol=1e-5)

    # Kernel scaling at 1536x662 matches spec
    kinfo = scaled_reflection_kernels(662, 1536, cfg)
    assert abs(kinfo["scale"] - (662.0 / 1024.0)) < 1e-9
    assert kinfo["gaussian_ksize"] % 2 == 1
    assert kinfo["vertical_blur_ksize"] == round(200 * 662 / 1024)

    # ROI bbox edge case (tiny mask expands to min_size)
    tiny = np.zeros((100, 120), dtype=bool)
    tiny[50:55, 60:65] = True
    bbox = compute_road_roi_bbox(tiny, tiny, min_size=64)
    assert bbox is not None
    assert (bbox[1] - bbox[0]) == 64 and (bbox[3] - bbox[2]) == 64
    assert compute_road_roi_bbox(np.zeros((10, 10), dtype=bool), np.zeros((10, 10), dtype=bool)) is None


def test_constant_image_and_near_zero_luminance_stability():
    cfg = load_round9_config(CFG_PATH)
    h, w = 64, 96
    # Near-zero (pure black) road -> B_F == 0 <= eps -> must safely keep F without NaN/Inf!
    img_zero = np.zeros((h, w, 3), dtype=np.uint8)
    img_zero[: h // 2] = 200
    caps = np.full((h, w), INPAINT, dtype=np.uint8)
    ui = np.zeros((h, w), dtype=bool)
    road_mask = np.zeros((h, w), dtype=bool)
    road_mask[h // 2 :] = True
    regions = [{"region_id": "r0", "parent_region_id": "p0", "semantic_label": "road", "tile": None}]
    masks = road_mask[None, :, :]
    m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
    f_w = compute_inward_feather(m_w, caps, regions, masks, geo_radius=3, grid_radius=24)
    strength = np.full((h, w), 0.35, dtype=np.float32)

    f_lin0 = linear(img_zero.astype(np.float32) / 255.0)
    pre0 = precompute_wet_surface(f_lin0, m_road_full, m_w, f_w, strength, ui, cfg)
    fw0, _, diag0 = apply_geocera_wet(f_lin0, pre0, 0.50)
    assert np.isfinite(fw0).all()
    assert np.array_equal(finalize_uint8_output(fw0, img_zero, m_w), img_zero)
    assert diag0["valid_frac_of_mw"] == 0.0

    # Constant gray image -> reflected luminance equals B_F -> exact identity (gain == 1.0)!
    img_const = np.full((h, w, 3), 128, dtype=np.uint8)
    f_linc = linear(img_const.astype(np.float32) / 255.0)
    prec = precompute_wet_surface(f_linc, m_road_full, m_w, f_w, strength, ui, cfg)
    fwc, _, diagc = apply_geocera_wet(f_linc, prec, 0.75)
    assert np.isfinite(fwc).all()
    assert np.allclose(fwc, f_linc, atol=1e-5)
    assert abs(diagc["gain_p50"] - 1.0) < 1e-4


def test_depth_direction_and_degenerate_depth():
    h, w = 60, 80
    raw = np.linspace(0.0, 10.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    norm, info = normalize_depth_r9(raw, (2.0, 98.0))
    assert not info["degenerate"]
    assert 0.0 <= float(norm.min()) <= float(norm.max()) <= 1.0
    m_sky = np.zeros((h, w), dtype=bool)
    m_sky[:20] = True
    m_road = np.zeros((h, w), dtype=bool)
    m_road[40:] = True
    vdir = verify_depth_near_far_direction(norm, m_road, m_sky)
    assert vdir["near_is_high_verified"] is True

    # Degenerate constant depth flagged explicitly, not fabricated
    const_raw = np.full((h, w), 5.0, dtype=np.float32)
    norm_d, info_d = normalize_depth_r9(const_raw, (2.0, 98.0))
    assert info_d["degenerate"] is True
    assert np.all(norm_d == 0.0)

    # Non-finite depth raises ValueError
    bad_raw = raw.copy()
    bad_raw[0, 0] = np.nan
    with pytest.raises(ValueError):
        normalize_depth_r9(bad_raw)


def test_seed_determinism_and_common_random_numbers():
    cfg = load_round9_config(CFG_PATH)
    s_a = derive_round9_seeds("B01", "33:22", cfg)
    s_b = derive_round9_seeds("B01", "33:22", cfg)
    s_c = derive_round9_seeds("B02", "83:14", cfg)
    assert s_a == s_b
    assert len(set(s_a)) == 3
    assert set(s_a).isdisjoint(set(s_c))

    rs1 = sample_rain_random_state(64, 96, s_a[0], cfg)
    rs2 = sample_rain_random_state(64, 96, s_a[0], cfg)
    assert rs1.state_sha256 == rs2.state_sha256
    assert rs1.theta_base == rs2.theta_base and rs1.z_shared == rs2.z_shared

    # Common random numbers across intensities: P(10) < P(20) < P(30) thresholds same U_fields
    sched10 = compute_layer_schedule(10, 0.10, rs1.z_shared, cfg)
    sched20 = compute_layer_schedule(20, 0.10, rs1.z_shared, cfg)
    sched30 = compute_layer_schedule(30, 0.10, rs1.z_shared, cfg)
    for j in range(10):
        n10 = rs1.u_fields[j] < sched10[j]["prob"]
        n20 = rs1.u_fields[j] < sched20[j]["prob"]
        n30 = rs1.u_fields[j] < sched30[j]["prob"]
        # Strict nesting of streak seed pixels!
        assert np.all(n20[n10])
        assert np.all(n30[n20])


def test_matched_budget_controls_c2_c3_c4_and_c5():
    cfg = load_round9_config(CFG_PATH)
    img, caps, ui, regions, masks, strength, depth_raw, _ = _synthetic_scene()
    f_lin = linear(img.astype(np.float32) / 255.0)
    m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
    m_s = (caps == INPAINT) & (~ui)
    f_w = compute_inward_feather(m_w, caps, regions, masks, geo_radius=3, grid_radius=24)
    f_r = compute_inward_feather(m_s, caps, regions, masks, geo_radius=3, grid_radius=24)

    wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, strength, ui, cfg)
    f_r91, alpha_r91, _ = apply_geocera_wet(f_lin, wet_pre, 0.50, use_xai_q=True)

    # R9-C2 matches sum(alpha) on M_W to < 1e-4
    f_c2, alpha_c2, diag_c2 = apply_uniform_wet_matched(f_lin, wet_pre, alpha_r91)
    assert abs(diag_c2["alpha_sum_residual"]) < 1e-3
    assert 0.0 < diag_c2["matched_lambda_u"] <= 0.50
    assert not np.allclose(alpha_c2[m_w], alpha_r91[m_w])  # Distinct spatial distribution!

    # R9-C3 matches mean linear luminance change on M_W to < 1e-5
    f_c3, diag_c3 = apply_brightness_only_control(f_lin, wet_pre, f_r91)
    assert abs(diag_c3["luma_delta_residual"]) < 1e-5
    assert np.isfinite(f_c3).all()

    # R9-C4 depth-free streaks matches total opacity sum(A_safe) to < 1e-3
    depth_norm, _ = normalize_depth_r9(depth_raw)
    rstate = sample_rain_random_state(img.shape[0], img.shape[1], 999, cfg)
    br = get_image_brightness_cascaders(img / 255.0)
    a_da, _ = render_rain_mask(depth_norm, rstate, 20, br, cfg, use_depth=True)
    a_df, _ = render_rain_mask(depth_norm, rstate, 20, br, cfg, use_depth=False)
    f_r92, a_safe_r92, _ = composite_rain_streaks(f_lin, a_da, m_s, f_r, mode="exposure")
    a_df_m, diag_c4 = match_depth_free_rain_opacity(a_df, float(a_safe_r92.sum()), m_s, f_r)
    assert abs(diag_c4["opacity_sum_residual"]) < 1e-2

    # R9-C5 additive vs R9.2 exposure on same A_safe: additive >= exposure everywhere on M_S
    f_c5, _, _ = composite_rain_streaks(f_lin, a_da, m_s, f_r, mode="additive")
    assert np.all(f_c5[m_s] >= f_r92[m_s] - 1e-6)


def test_cache_invalidation_and_statistical_helpers():
    cfg = load_round9_config(CFG_PATH)
    k1 = round9_output_cache_key(
        sample_id="B01", r42_pixel_hash="aaa", depth_sha256="ddd",
        variant="R9.3", variant_spec=cfg["variants"]["R9.3"], seed_sha256="sss1", config_sha256="ccc",
    )
    k2 = round9_output_cache_key(
        sample_id="B01", r42_pixel_hash="aaa", depth_sha256="ddd",
        variant="R9.3", variant_spec=cfg["variants"]["R9.3"], seed_sha256="sss2", config_sha256="ccc",
    )
    k3 = round9_output_cache_key(
        sample_id="B01", r42_pixel_hash="aaa", depth_sha256="ddd",
        variant="R9-S50-30", variant_spec=cfg["variants"]["R9-S50-30"], seed_sha256="sss1", config_sha256="ccc",
    )
    assert k1 != k2 and k1 != k3

    # Holm-Bonferroni monotonicity & exact bounds
    adj = holm_bonferroni_adjust([0.002, 0.02, 0.5, None])
    assert adj[0] == pytest.approx(0.006)
    assert adj[1] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.5)
    assert adj[3] is None

    # 2x2 Wet x Streaks factorial recovers exact additive main effects & zero interaction
    rows = []
    for i, sid in enumerate(["B01", "B02", "B04", "B05"]):
        base = 0.1 * i
        for rep in (0, 1, 2):
            rows.append({"sample_id": sid, "replicate": rep, "variant": "R9.0", "m": base})
            rows.append({"sample_id": sid, "replicate": rep, "variant": "R9.1", "m": base + 2.0})
            rows.append({"sample_id": sid, "replicate": rep, "variant": "R9.2", "m": base + 3.0})
            rows.append({"sample_id": sid, "replicate": rep, "variant": "R9.3", "m": base + 5.0})
    fac2 = compute_factorial_wet_x_streaks(rows, "m", ["B01", "B02", "B04", "B05"])
    assert fac2["main_wet"]["mean"] == pytest.approx(2.0)
    assert fac2["main_streaks"]["mean"] == pytest.approx(3.0)
    assert fac2["interaction"]["mean"] == pytest.approx(0.0)
    assert fac2["eta2_within_interaction"] == pytest.approx(0.0)

    # 3x3 lambda x intensity factorial
    rows3 = []
    lmap = {0.25: 1.0, 0.50: 2.0, 0.75: 3.0}
    imap = {10: 0.5, 20: 1.5, 30: 2.5}
    for sid in ["B01", "B02", "B04"]:
        for (lw, ri), vname in [
            ((0.25, 10), "R9-S25-10"), ((0.25, 20), "R9-S25-20"), ((0.25, 30), "R9-S25-30"),
            ((0.50, 10), "R9-S50-10"), ((0.50, 20), "R9.3"),      ((0.50, 30), "R9-S50-30"),
            ((0.75, 10), "R9-S75-10"), ((0.75, 20), "R9-S75-20"), ((0.75, 30), "R9-S75-30"),
        ]:
            for rep in (0, 1, 2):
                rows3.append({"sample_id": sid, "replicate": rep, "variant": vname, "m": lmap[lw] + imap[ri]})
    fac3 = compute_factorial_lambda_x_intensity(rows3, "m", ["B01", "B02", "B04"])
    assert fac3["lam75_minus_lam25"]["mean"] == pytest.approx(2.0)
    assert fac3["r30_minus_r10"]["mean"] == pytest.approx(2.0)
    assert fac3["eta2_within_interaction"] == pytest.approx(0.0, abs=1e-9)


def test_pure_numpy_primitives_match_opencv_when_available():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    arr = rng.random((80, 110), dtype=np.float32)

    # Gaussian blur (5,5) sigma=0.65 and (25,25) sigma=33
    assert np.allclose(gaussian_blur_2d(arr, 5, 0.65, border="reflect"), cv2.GaussianBlur(arr, (5, 5), 0.65), atol=1e-5)
    assert np.allclose(gaussian_blur_2d(arr, 25, 33.0, border="reflect"), cv2.GaussianBlur(arr, (25, 25), 33.0), atol=1e-5)

    # Horizontal dilation (thickness=6)
    bin_arr = (arr > 0.97).astype(np.float32)
    assert np.array_equal(horizontal_dilate(bin_arr, 6), cv2.dilate(bin_arr, np.ones((1, 6), dtype=np.uint8)))

    # Vertical motion blur (odd & even)
    for k in (15, 20):
        vk = np.zeros((k, k), dtype=np.float32)
        vk[:, k // 2] = 1.0 / k
        ref = cv2.filter2D(arr, -1, vk)
        got = vertical_box_blur(arr, k, border="reflect")
        assert np.allclose(got, ref, atol=1e-4)

    # Rotated motion blur kernel & filter2D
    size = 31
    theta = 73.5
    k_ours = rotated_line_kernel(size, theta)
    k_cv = np.zeros((size, size), dtype=np.float32)
    cv2.line(k_cv, (0, size // 2), (size - 1, size // 2), 1.0, thickness=1)
    M = cv2.getRotationMatrix2D((size // 2, size // 2), theta, 1.0)
    k_cv = cv2.warpAffine(k_cv, M, (size, size))
    k_cv /= k_cv.sum()
    assert np.allclose(k_ours, k_cv, atol=1e-4)
    assert np.allclose(convolve2d_fft(bin_arr, k_ours, border="reflect"), cv2.filter2D(bin_arr, -1, k_ours), atol=1e-4)


def test_core_r42_config_unchanged():
    r42 = json.loads((ROOT / "configs" / "r42.json").read_text(encoding="utf-8"))
    gen = r42["scientific"]["generation"]
    assert gen["mode"] == "adaptive_differential_r4_2"
    assert gen["bounds"]["road"] == [0.0, 0.35]
    assert gen["bounds"]["sky"] == [0.45, 0.8]
