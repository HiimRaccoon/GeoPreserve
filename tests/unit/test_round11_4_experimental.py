"""Unit tests for experimental Phase 5 Round 11.4 (End-to-End Generation Validation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geocera.config import load_config
from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.experimental.round11_4 import (
    R11_4_VARIANTS,
    compute_factorial_interaction,
    compute_light_only_diagnostics,
    compute_permission_transition_zones,
    compute_physical_weather_and_preservation,
    compute_zone_change_stats,
    load_round11_4_config,
    r42_proposal_identity_key,
    verify_output_hard_invariants,
    verify_post_xai_guard_invariants,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT


def test_round11_4_config_locked_and_core_unchanged() -> None:
    cfg = load_round11_4_config(Path("configs/round11_4_experimental.json"))
    assert tuple(v["variant"] for v in cfg["variants"]) == R11_4_VARIANTS
    assert list(cfg["dense_models"].keys()) == ["OF_ADE"]
    assert cfg["stage2_xai"]["replicate_seed"] == 0
    assert cfg["stage2_xai"]["nested_prefixes"] == [8, 32]
    assert cfg["stage2_xai"]["allow_duplicate_controls"] is False
    assert cfg["evaluation"]["streetclip_primary_preproc"] == "P2"
    assert cfg["evaluation"]["streetclip_sensitivity_preproc"] == "P3"
    # Verify frozen Stage 3 matches core configs/r42.json
    r42 = load_config(Path("configs/r42.json")).scientific
    assert r42["generation"]["mode"] == "adaptive_differential_r4_2"
    for cond, spec in cfg["stage3_r42_frozen"]["conditions"].items():
        c_core = r42["diffusion"]["conditions"][cond]
        assert float(c_core["cfg"]) == float(spec["cfg"])
        assert float(c_core["depth_scale"]) == float(spec["depth_scale"])
        assert float(c_core["gain"]) == float(spec["gain"])


def test_post_xai_guard_monotonic_superset_and_hard_invariants() -> None:
    rng = np.random.default_rng(7)
    h, w = 48, 64
    caps_v3 = rng.choice([KEEP, LIGHT, INPAINT], size=(h, w)).astype(np.uint8)
    guard = np.zeros((h, w), dtype=bool)
    guard[10:25, 15:40] = True
    caps_v4 = apply_post_xai_guard(caps_v3, guard)
    inv = verify_post_xai_guard_invariants(caps_v3, caps_v4, guard)
    assert inv["exact_post_xai_formula"] is True
    assert inv["k_superset_holds"] is True
    assert inv["k_opened_px"] == 0
    assert inv["total_locked_by_guard_px"] == int(((caps_v3 != KEEP) & guard).sum())

    # Check hard Keep & UI invariants
    orig_x = rng.integers(20, 230, size=(h, w, 3), dtype=np.uint8)
    ui = np.zeros((h, w), dtype=bool)
    ui[:5, :5] = True
    caps_v4[ui] = KEEP
    base_t = (orig_x // 2).astype(np.uint8)
    base_t[ui] = orig_x[ui]
    syn = base_t.copy()
    syn[caps_v4 != KEEP] = np.clip(syn[caps_v4 != KEEP].astype(np.int16) + 15, 0, 255).astype(np.uint8)
    chk = verify_output_hard_invariants(syn, base_t, orig_x, caps_v4, ui)
    assert chk["invariants_pass"] is True
    assert chk["keep_pixel_error"] == 0
    assert chk["ui_byte_error"] == 0
    # Mutate 1 Keep pixel -> must fail!
    ky, kx = np.argwhere((caps_v4 == KEEP) & (~ui))[0]
    syn_bad = syn.copy()
    syn_bad[ky, kx, 0] ^= 1
    chk_bad = verify_output_hard_invariants(syn_bad, base_t, orig_x, caps_v4, ui)
    assert chk_bad["invariants_pass"] is False
    assert chk_bad["keep_pixel_error"] >= 1


def test_r42_proposal_key_sensitive_to_strength_and_seed() -> None:
    r42 = load_config(Path("configs/r42.json")).scientific
    base = np.full((32, 48, 3), 120, dtype=np.uint8)
    s1 = np.zeros((32, 48), dtype=np.float32)
    s1[:10, :] = 0.65
    s2 = s1.copy()
    s2[0, 0] = 0.66
    k1, sh1, _ = r42_proposal_identity_key(
        r42, method="B3", condition="A", gain=0.80, noise_seed=123,
        depth_sha256="abc", base_rgb=base, smoothed_strength=s1, model_lock_hash="lock",
    )
    k1_same, sh1_same, _ = r42_proposal_identity_key(
        r42, method="B3", condition="A", gain=0.80, noise_seed=123,
        depth_sha256="abc", base_rgb=base, smoothed_strength=s1.copy(), model_lock_hash="lock",
    )
    k2, sh2, _ = r42_proposal_identity_key(
        r42, method="B3", condition="A", gain=0.80, noise_seed=123,
        depth_sha256="abc", base_rgb=base, smoothed_strength=s2, model_lock_hash="lock",
    )
    k3, _, _ = r42_proposal_identity_key(
        r42, method="B3", condition="A", gain=0.80, noise_seed=124,
        depth_sha256="abc", base_rgb=base, smoothed_strength=s1, model_lock_hash="lock",
    )
    assert k1 == k1_same and sh1 == sh1_same
    assert k1 != k2 and sh1 != sh2
    assert k1 != k3


def test_transition_zones_and_light_only_vae_isolation() -> None:
    h, w = 40, 60
    non_ui = np.ones((h, w), dtype=bool)
    caps_v0 = np.full((h, w), KEEP, dtype=np.uint8)
    caps_v0[:10, :] = INPAINT
    caps_v0[10:20, :] = LIGHT
    caps_v4 = caps_v0.copy()
    caps_v4[20:30, :] = LIGHT   # M_new_L
    caps_v4[30:35, :] = INPAINT # M_new_R
    caps_v4[0:2, :] = KEEP      # M_removed

    zones = compute_permission_transition_zones(caps_v0, caps_v4, non_ui)
    assert int(zones["M_new_L"].sum()) == 10 * w
    assert int(zones["M_new_R"].sum()) == 5 * w
    assert int(zones["M_removed"].sum()) == 2 * w
    assert int(zones["M_common"].sum()) == 18 * w

    base_t = np.full((h, w, 3), 100, dtype=np.uint8)
    orig_x = np.full((h, w, 3), 120, dtype=np.uint8)
    syn_v0 = base_t.copy()
    syn_v4 = base_t.copy()
    syn_v4[20:30, :] = 96  # -4 RGB shift in M_new_L
    syn_v4[30:35, :] = 120 # +20 RGB shift in M_new_R

    st_l = compute_zone_change_stats(syn_v4, syn_v0, base_t, orig_x, zones["M_new_L"], non_ui)
    assert abs(st_l["rgb_mae_vs_T"] - 4.0) < 1e-6
    assert st_l["changed_ge4_vs_T_frac"] == 1.0
    assert st_l["changed_ge8_vs_T_frac"] == 0.0

    # VAE-only exact match -> vae_explained_shift_ratio == 1.0
    ratios_cur = np.where(caps_v4 == LIGHT, 0.94, 1.0).astype(np.float32)
    ratios_vae = ratios_cur.copy()
    regs = [{"semantic_label": "building"}]
    msks = np.ones((1, h, w), dtype=bool)
    lo = compute_light_only_diagnostics(
        syn_v4, syn_v4, base_t, caps_v4, ratios_cur, ratios_vae, regs, msks, non_ui, caps_ref_v0=caps_v0,
    )
    assert abs(lo["h_mean"] - 0.94) < 1e-5
    assert lo["rgb_mae_L_vs_vae"] == 0.0
    assert abs(lo["vae_explained_shift_ratio"] - 1.0) < 1e-6
    assert lo["new_L_px"] == 10 * w


def test_physical_weather_and_factorial_interaction() -> None:
    cfg = load_round11_4_config(Path("configs/round11_4_experimental.json"))
    h, w = 36, 48
    rng = np.random.default_rng(11)
    orig_x = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    base_t = (orig_x * 0.8).astype(np.uint8)
    syn = base_t.copy()
    sky_m = np.zeros((h, w), dtype=bool); sky_m[:15, :] = True
    road_m = np.zeros((h, w), dtype=bool); road_m[25:, :] = True
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[sky_m] = INPAINT
    caps[road_m] = LIGHT
    non_ui = np.ones((h, w), dtype=bool)
    # Paint grey overcast sky
    syn[sky_m] = 170
    m = compute_physical_weather_and_preservation(syn, orig_x, base_t, caps, sky_m, road_m, non_ui, "A", cfg["evaluation"])
    assert m["A_blue_sky_frac"] == 0.0
    assert m["A_cloud_coverage_proxy"] == 1.0

    # Factorial interaction: (V3 - V2) - (V1 - V0) = +2.0 everywhere
    v0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    v1 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  # +1
    v2 = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    v3 = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5]  # +3 -> interaction = +2.0!
    inter = compute_factorial_interaction(v0, v1, v2, v3, bootstrap_resamples=500, permutation_resamples=500, seed=42)
    assert abs(inter["delta_mean"] - 2.0) < 1e-9
    assert inter["p_perm"] < 0.05
