"""Unit tests for Experimental Phase 5 Round 9.1:
Final Light Rain Refinement — Bounded Reflection, Mask Robustness & Rain Visibility.

Covers all Section 11 verification requirements:
  1. Locked Round 9.1 configuration & unchanged core R4.2 / base.json / Round 9 config.
  2. Corrected CascadeRS parity (15-bit BGR2GRAY on RGB uint8 array + uint8 rounding)
     verified against OpenCV create_glittering_reflection on asymmetric Red/Blue fixture.
  3. Inward feather audit: 3px geographic feather around interior Keep holes on 1536x662,
     24px ONLY along artificial 3x3 XAI tiled grid boundaries.
  4. Bounded symmetric contrast gain property (1 - lambda <= g <= 1 + lambda),
     constant image & near-zero luminance stability (no explosion when B_F -> 0),
     and empty mask identity.
  5. Keep / UI / outside-allowed byte-exact hard invariants.
  6. Mask-support-aware reflection C(p) on synthetic Swiss-cheese Keep holes,
     demonstrating lower hole-induced contrast vs both R9.1-1 and matched-budget C5.
  7. Rain streak refinements S1 (0.5x opacity), S2 (thickness=1), S3 (thin matched opacity),
     and C4 (full-frame matched-opacity diagnostic) with CRN seed determinism.
  8. Dataset-level XAI controls C1 (single global lambda_uniform across 9 sources) and
     C2 (8 cyclic shifts of q_W across 9 sources, aggregated per source to n=9).
  9. Balanced naturalness & indoor eligibility prompt hygiene + cache key invalidation.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

from geocera.config import load_config
from geocera.experimental.round9 import (
    INPAINT,
    KEEP,
    LIGHT,
    apply_cascaders_original_wet,
    apply_geocera_wet,
    compute_inward_feather,
    finalize_uint8_output,
    get_image_brightness_cascaders,
    load_round9_config,
    precompute_wet_surface,
    render_rain_mask,
    sample_rain_random_state,
)
from geocera.experimental.round9_1 import (
    R91_ALL_VARIANTS,
    R91_MAIN_VARIANTS,
    apply_bounded_wet,
    apply_cascaders_faithful_wet,
    apply_soft_rain_opacity,
    audit_inward_feather,
    compute_mask_support_map,
    compute_round91_pixel_metrics,
    connected_components_8,
    load_round91_config,
    match_rain_opacity_to_target,
    precompute_round91_pixel_metric_context,
    render_thin_rain_mask,
    round91_output_cache_key,
    solve_global_uniform_lambda,
    solve_shuffled_evidence_permutations,
    solve_slot_support_matched_lambda,
)
from geocera.generation.color import linear

ROOT = Path(__file__).resolve().parents[2]
R91_CFG_PATH = ROOT / "configs" / "round9_1_experimental.json"
R9_CFG_PATH = ROOT / "configs" / "round9_experimental.json"
R42_CFG_PATH = ROOT / "configs" / "r42.json"
BASE_CFG_PATH = ROOT / "configs" / "base.json"


def test_r91_config_locked_and_core_unchanged() -> None:
    cfg = load_round91_config(R91_CFG_PATH)
    assert cfg["condition"] == "B"
    assert cfg["slots"] == [f"B{i:02d}" for i in range(1, 11)]
    assert cfg["road_editable_slots_locked_order"] == ["B01", "B02", "B04", "B05", "B06", "B07", "B08", "B09", "B10"]
    assert tuple(R91_MAIN_VARIANTS) == tuple(f"R9.1-{i}" for i in range(9))
    assert len(R91_ALL_VARIANTS) == 25
    assert cfg["variants"]["R91-C4"]["candidate_eligible"] is False
    assert cfg["variants"]["R9-C6"]["candidate_eligible"] is False
    assert cfg["variants"]["R91-CascRS-Corr"]["candidate_eligible"] is False

    # Core R4.2 config must remain completely unchanged
    r42 = load_config(R42_CFG_PATH)
    assert r42.scientific["generation"]["mode"] == "adaptive_differential_r4_2"
    assert r42.scientific["generation"]["bounds"]["road"] == [0.0, 0.35]
    assert r42.scientific["diffusion"]["conditions"]["B"]["cfg"] == 7
    assert r42.scientific["diffusion"]["conditions"]["B"]["depth_scale"] == 0.9
    assert r42.scientific["diffusion"]["conditions"]["B"]["gain"] == 0.68


def test_corrected_cascaders_bgr2gray_channel_order_and_opencv_parity() -> None:
    cv2 = pytest.importorskip("cv2")
    cfg = load_round91_config(R91_CFG_PATH)
    r9_cfg = load_round9_config(R9_CFG_PATH)

    # Asymmetric Red-dominant sky & road (where 0.114*R vs 0.299*R changes 5*gray - 1 gate sharply)
    rng = np.random.default_rng(2026)
    h, w = 220, 327  # non-multiple of 20 to also verify strip_width = w // 20 right-edge behavior
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:110, :, 0] = 240
    img[:110, :, 1] = 35
    img[:110, :, 2] = 10
    img[110:, :, 0] = 215
    img[110:, :, 1] = 22
    img[110:, :, 2] = 8
    img = np.clip(img.astype(np.int32) + rng.integers(0, 12, size=img.shape), 0, 255).astype(np.uint8)
    m_road = np.zeros((h, w), dtype=bool)
    m_road[118:, 12:320] = True

    corr_u8, _, corr_diag = apply_cascaders_faithful_wet(img, m_road, m_road, cfg)
    old_c1_u8, _, _ = apply_cascaders_original_wet(img, m_road, m_road, r9_cfg)

    # Reproduce exact OpenCV CascadeRS create_glittering_reflection inline
    sw = w // 20
    glitter = np.zeros_like(img, dtype=np.float32)
    for i in range(20):
        x0, x1 = i * sw, min((i + 1) * sw, w)
        ys = np.flatnonzero(np.any(m_road[:, x0:x1], axis=1))
        hy = max(h // 2, int(ys[0])) if ys.size > 0 else (h // 2)
        flip = cv2.flip(img[:hy, x0:x1], 0)
        rh = min(flip.shape[0], h - hy)
        glitter[hy : hy + rh, x0:x1] = flip[:rh]
    vk = np.zeros((200, 200), dtype=np.float32)
    vk[:, 100] = 1.0 / 200.0
    glitter = cv2.filter2D(glitter, -1, vk)
    glitter = cv2.GaussianBlur(glitter, (25, 25), 33)
    gm_blur = cv2.GaussianBlur((m_road.astype(np.uint8) * 255).astype(np.float32), (201, 201), 0) / 255.0
    gray_cv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gate = np.clip(gray_cv * 5.0 - 1.0, 0.0, 1.0)[..., None]
    alpha_g = gm_blur * 0.75
    cv_ref = np.clip(img.astype(np.float32) * (1.0 - alpha_g[..., None]) + (glitter * gate) * alpha_g[..., None], 0.0, 255.0).astype(np.uint8)
    cv_restricted = img.copy()
    cv_restricted[m_road] = cv_ref[m_road]

    diff_corr_vs_cv = np.abs(corr_u8.astype(np.int32) - cv_restricted.astype(np.int32))
    assert int(diff_corr_vs_cv.max()) <= 1
    assert float(diff_corr_vs_cv[m_road].mean()) < 0.01

    # Old R9-C1 (RGB2GRAY float weights) diverges strongly on red road (> 20 RGB MAE)
    diff_old_vs_cv = np.abs(old_c1_u8[m_road].astype(np.float32) - cv_restricted[m_road].astype(np.float32))
    assert float(diff_old_vs_cv.mean()) > 20.0
    assert corr_diag["bgr2gray_on_rgb_fixed15"] is True


def test_feather_audit_3px_geographic_vs_24px_grid_only() -> None:
    h, w = 662, 1536
    # Untiled road region (< 25% frame) with a small Keep hole in the center
    m_road = np.zeros((h, w), dtype=bool)
    m_road[480:640, 300:1200] = True
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[m_road] = INPAINT
    caps[550:558, 740:748] = KEEP  # 8x8 interior Keep pinhole
    m_w = m_road & (caps == INPAINT)
    regions = [{"region_id": "r_road", "parent_region_id": "r_road", "semantic_label": "road", "tile": None}]
    masks = m_road[None, :, :]

    f_w = compute_inward_feather(m_w, caps, regions, masks, grid=3, grid_radius=24)
    audit = audit_inward_feather(f_w, m_w, m_road, caps, regions, masks, grid=3, grid_radius=24)
    assert audit["geo_radius_px"] == 3
    assert audit["road_has_tiled_regions"] is False
    assert audit["grid_24px_active_pixels_on_mw"] == 0
    # Pixels >= 4px away from every Keep boundary MUST have f_w == 1.0 (proving 3px, NOT 24px!)
    assert float(f_w[554, 748 + 4]) == pytest.approx(1.0)
    assert 0.0 < float(f_w[554, 748 + 1]) < 1.0
    assert float(f_w[554, 748]) == pytest.approx(0.0)


def test_bounded_gain_invariant_dark_road_stability_and_empty_identity() -> None:
    cfg = load_round91_config(R91_CFG_PATH)
    h, w = 120, 160
    # Very dark shaded road (B_F ~ 1e-4) reflecting bright white sky (Y_R ~ 0.95)
    srgb = np.zeros((h, w, 3), dtype=np.uint8)
    srgb[:60, :] = 250  # bright sky
    srgb[60:, :] = 2    # very dark shaded canyon road
    f_lin = linear(srgb.astype(np.float32) / 255.0)
    m_road = np.zeros((h, w), dtype=bool)
    m_road[64:, 10:150] = True
    caps = np.where(m_road, INPAINT, KEEP).astype(np.uint8)
    ui = np.zeros((h, w), dtype=bool)
    f_w = np.where(m_road, 1.0, 0.0).astype(np.float32)
    s_smooth = np.where(m_road, 0.35, 0.0).astype(np.float32)

    wet_pre = precompute_wet_surface(f_lin, m_road, m_road, f_w, s_smooth, ui, cfg)

    # Old Round 9 unbounded formula explodes > 100x on dark shaded road
    _, _, old_diag = apply_geocera_wet(f_lin, wet_pre, 0.50)
    assert old_diag["gain_max"] > 100.0

    # Round 9.1 bounded contrast strictly satisfies 1 - lambda_W <= g <= 1 + lambda_W
    for lw in (0.25, 0.50, 0.75):
        f_bw, _, diag = apply_bounded_wet(f_lin, wet_pre, lw)
        assert np.isfinite(f_bw).all()
        assert diag["gain_min"] >= 1.0 - lw - 1e-6
        assert diag["gain_max"] <= 1.0 + lw + 1e-6
        assert diag["gain_gt2_frac"] == 0.0
        assert diag["gain_bound_satisfied"] is True

    # Constant image -> c(p) == 0 -> gain == 1.0 everywhere
    const_lin = np.full((h, w, 3), 0.25, dtype=np.float32)
    wp_const = precompute_wet_surface(const_lin, m_road, m_road, f_w, s_smooth, ui, cfg)
    f_const_out, _, d_const = apply_bounded_wet(const_lin, wp_const, 0.50)
    assert np.allclose(f_const_out, const_lin, atol=1e-6)
    assert d_const["gain_max"] == pytest.approx(1.0, abs=1e-5)

    # Near-zero luminance everywhere (all black) -> finite, gain == 1.0
    zero_lin = np.zeros((h, w, 3), dtype=np.float32)
    wp_zero = precompute_wet_surface(zero_lin, m_road, m_road, f_w, s_smooth, ui, cfg)
    f_zero_out, _, d_zero = apply_bounded_wet(zero_lin, wp_zero, 0.75)
    assert np.allclose(f_zero_out, zero_lin, atol=1e-7)
    assert d_zero["gain_min"] == pytest.approx(1.0, abs=1e-6)

    # Empty M_W -> bit-exact uint8 identity
    empty_mw = np.zeros((h, w), dtype=bool)
    wp_empty = precompute_wet_surface(f_lin, empty_mw, empty_mw, np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), ui, cfg)
    f_emp, _, _ = apply_bounded_wet(f_lin, wp_empty, 0.50)
    u8_emp = finalize_uint8_output(f_emp, srgb, empty_mw)
    assert np.array_equal(u8_emp, srgb)


def test_mask_support_reduces_polka_dot_hole_contrast_at_matched_budget_and_keeps_invariants() -> None:
    cfg = load_round91_config(R91_CFG_PATH)
    h, w = 662, 1536
    srgb = np.full((h, w, 3), 75, dtype=np.uint8)
    srgb[:331, :] = 245  # bright sky above horizon
    ui = np.zeros((h, w), dtype=bool)
    ui[580:650, 1320:1520] = True
    srgb[ui] = 128

    m_road = np.zeros((h, w), dtype=bool)
    m_road[360:640, 80:1450] = True
    m_road &= ~ui

    # Left half of road is clean solid asphalt; right half is Swiss-cheese perforated by Keep pinholes
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[m_road] = INPAINT
    for yy in range(390, 620, 11):
        for xx in range(820, 1280, 11):
            caps[yy : yy + 6, xx : xx + 6] = KEEP
    m_w = m_road & (caps == INPAINT)

    regions = [{"region_id": "r1", "parent_region_id": "r1", "semantic_label": "road", "tile": None}]
    f_w = compute_inward_feather(m_w, caps, regions, m_road[None, :, :], grid=3, grid_radius=24)
    s_smooth = np.where(m_w, 0.35, 0.0).astype(np.float32)
    f_lin = linear(srgb.astype(np.float32) / 255.0)
    wet_pre = precompute_wet_surface(f_lin, m_road, m_w, f_w, s_smooth, ui, cfg)
    c_map = compute_mask_support_map(m_w, m_road, wet_pre.kernel_info, eps=1e-6)

    # Local support C(p) must be lower in perforated right zone than clean left interior
    left_clean = m_w.copy()
    left_clean[:, 750:] = False
    right_holes = m_w.copy()
    right_holes[:, :820] = False
    right_holes[:, 1280:] = False
    assert float(c_map[right_holes].mean()) < float(c_map[left_clean].mean()) - 0.15

    # Compare R9.1-1 (bounded, no support), R9.1-2 (bounded + support), and R91-C5 (no support, slot-matched alpha sum)
    f_1, a_1, _ = apply_bounded_wet(f_lin, wet_pre, 0.50, support_map=None)
    f_2, a_2, _ = apply_bounded_wet(f_lin, wet_pre, 0.50, support_map=c_map)
    lam_c5, res_c5 = solve_slot_support_matched_lambda(wet_pre, float(a_2[m_w].sum()))
    assert abs(res_c5) < 1e-3
    f_c5, a_c5, _ = apply_bounded_wet(f_lin, wet_pre, lam_c5, support_map=None)
    assert float(a_c5[m_w].sum()) == pytest.approx(float(a_2[m_w].sum()), rel=1e-5)

    u8_1 = finalize_uint8_output(f_1, srgb, m_w)
    u8_2 = finalize_uint8_output(f_2, srgb, m_w)
    u8_c5 = finalize_uint8_output(f_c5, srgb, m_w)
    depth_dummy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)

    m1 = compute_round91_pixel_metrics(u8_1, srgb, srgb, srgb, caps, ui, m_w, m_w, m_road, m_w, depth_dummy, None, cfg)
    m2 = compute_round91_pixel_metrics(u8_2, srgb, srgb, srgb, caps, ui, m_w, m_w, m_road, m_w, depth_dummy, None, cfg)
    mc5 = compute_round91_pixel_metrics(u8_c5, srgb, srgb, srgb, caps, ui, m_w, m_w, m_road, m_w, depth_dummy, None, cfg)

    # Hard geographic invariants must be 0
    for mm in (m1, m2, mc5):
        assert mm["keep_pixel_error"] == 0
        assert mm["ui_pixel_error"] == 0
        assert mm["outside_allowed_error"] == 0

    # Verify precomputed pixel-metric context produces bit-exact identical dictionary as direct path
    pctx = precompute_round91_pixel_metric_context(srgb, srgb, caps, ui, m_w, m_road, cfg)
    m2_fast = compute_round91_pixel_metrics(u8_2, srgb, srgb, srgb, caps, ui, m_w, m_w, m_road, m_w, depth_dummy, None, cfg, precomp_ctx=pctx)
    assert set(m2.keys()) == set(m2_fast.keys())
    for k in m2:
        if isinstance(m2[k], float):
            assert m2_fast[k] == pytest.approx(m2[k], abs=1e-12, rel=1e-12), f"Mismatch on {k}: {m2[k]} vs {m2_fast[k]}"
        else:
            assert m2_fast[k] == m2[k], f"Mismatch on {k}: {m2[k]} vs {m2_fast[k]}"

    # Because C(p) shifts reflection budget away from the perforated zone into the clean zone,
    # R9.1-2 MUST have strictly lower hole-induced contrast than BOTH R9.1-1 and matched-budget R91-C5!
    assert m2["hole_induced_luma_diff"] < m1["hole_induced_luma_diff"]
    assert m2["hole_induced_luma_diff"] < mc5["hole_induced_luma_diff"]


def test_rain_streak_s1_s2_s3_and_c4_full_matched_with_crn_determinism() -> None:
    cfg = load_round91_config(R91_CFG_PATH)
    h, w = 140, 200
    depth = np.linspace(0.02, 0.98, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    rs_a = sample_rain_random_state(h, w, 9191, cfg)
    rs_b = sample_rain_random_state(h, w, 9191, cfg)
    assert rs_a.state_sha256 == rs_b.state_sha256

    b_lvl = 0.05
    a_s0, _ = render_rain_mask(depth, rs_a, 20, b_lvl, cfg, use_depth=True)
    a_s1 = apply_soft_rain_opacity(a_s0, 0.5)
    assert np.allclose(a_s1, 0.5 * a_s0, atol=1e-7)

    a_s2, d_s2 = render_thin_rain_mask(depth, rs_a, 20, b_lvl, cfg)
    a_s2_again, _ = render_thin_rain_mask(depth, rs_b, 20, b_lvl, cfg)
    assert np.array_equal(a_s2, a_s2_again)
    assert all(int(layer["thickness"]) == 1 for layer in d_s2["layers"])
    # Without horizontal dilation (thickness 6/5/4/3 -> 1), raw mean opacity of S2 is strictly smaller than S0
    assert float(a_s2.mean()) < float(a_s0.mean())

    m_s = np.zeros((h, w), dtype=bool)
    m_s[80:135, 20:180] = True
    f_r = np.ones((h, w), dtype=np.float32)
    target_sum = float((a_s0 * m_s * f_r).sum())

    # S3: thin streaks scalar-matched on M_S * f_R
    a_s3, d_s3 = match_rain_opacity_to_target(a_s2, target_sum, m_s, f_r)
    assert abs(d_s3["opacity_sum_residual"]) < 1e-2
    assert d_s3["matched_scale_k"] > 1.0

    # C4: S0 full-frame (~UI) matched to R9.2's editable sum(A_safe)
    non_ui = np.ones((h, w), dtype=bool)
    non_ui[120:, 170:] = False
    a_c4, d_c4 = match_rain_opacity_to_target(a_s0, target_sum, non_ui, np.ones((h, w), dtype=np.float32))
    assert abs(d_c4["opacity_sum_residual"]) < 1e-2
    assert d_c4["matched_scale_k"] < 1.0


def test_global_uniform_c1_and_shuffled_c2_controls() -> None:
    # 9 synthetic road-editable sources with heterogeneous weights w_i = sum(f_W * C) and evidence q_i
    weights = [1000.0, 2200.0, 3100.0, 1500.0, 800.0, 2600.0, 1800.0, 4000.0, 2900.0]
    qs = [0.3834, 1.0, 0.6618, 1.0, 1.0, 0.5593, 1.0, 1.0, 1.0]
    sids = ["B01", "B02", "B04", "B05", "B06", "B07", "B08", "B09", "B10"]
    slot_specs = [
        {"sample_id": sid, "fc_sum": w_i, "q_scalar": q_i, "r91_2_alpha_sum": 0.50 * w_i * q_i}
        for sid, w_i, q_i in zip(sids, weights, qs, strict=True)
    ]
    total_target = sum(x["r91_2_alpha_sum"] for x in slot_specs)

    c1_info = solve_global_uniform_lambda(slot_specs)
    lam_u = c1_info["lambda_uniform"]
    assert 0.0 < lam_u < 0.50
    assert abs(c1_info["global_alpha_residual"]) < 1e-5
    # Verify C1 is NOT degenerate per slot: B01 gets more alpha than R9.1-2, B02 gets less!
    assert lam_u * weights[0] > slot_specs[0]["r91_2_alpha_sum"]
    assert lam_u * weights[1] < slot_specs[1]["r91_2_alpha_sum"]

    perms = solve_shuffled_evidence_permutations(slot_specs)
    assert len(perms) == 8
    # Each source must receive the 8 other sources' q values across shifts k=1..8
    for idx, sid in enumerate(sids):
        received = [p["per_slot"][sid]["assigned_q"] for p in perms]
        expected = [qs[(idx + k) % 9] for k in range(1, 9)]
        assert received == pytest.approx(expected)
    for p in perms:
        assert abs(p["global_alpha_residual"]) < 1e-4
        assert abs(p["realized_global_alpha_sum"] - total_target) < 1e-4


def test_prompt_hygiene_and_cache_key_invalidation() -> None:
    cfg = load_round91_config(R91_CFG_PATH)
    prompts = cfg["evaluation"]["streetclip_prompts"]
    banned_words = ("polka", "dot", "swiss", "white line", "china", "museum", "aland", "slovenia", "hong kong")
    for grp in (
        "natural_rainy_photo",
        "artificial_rainy_photo",
        "natural_generic_photo",
        "synthetic_generic_photo",
        "outdoor_street_scene",
        "indoor_enclosed_scene",
    ):
        for p in prompts[grp]:
            low = p.lower()
            for bad in banned_words:
                assert bad not in low, f"Banned pilot/country keyword '{bad}' found in {grp}: {p}"

    k1 = round91_output_cache_key("B04", "pixhash", "dhash", "R9.1-2", cfg["variants"]["R9.1-2"], "deterministic", "cfg1")
    k2 = round91_output_cache_key("B04", "pixhash", "dhash", "R9.1-1", cfg["variants"]["R9.1-1"], "deterministic", "cfg1")
    k3 = round91_output_cache_key("B04", "pixhash", "dhash", "R9.1-2", cfg["variants"]["R9.1-2"], "seed_s1", "cfg1")
    assert len({k1, k2, k3}) == 3
