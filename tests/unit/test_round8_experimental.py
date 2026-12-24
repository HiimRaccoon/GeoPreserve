"""Unit tests for experimental Phase 5 Round 8: CFG Sensitivity & Spatial ControlNet Conditioning."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from geocera.config import load_config
from geocera.experimental.round7 import load_round7_config, resolve_variant_diffusion, round7_proposal_key
from geocera.experimental.round8 import (
    R8_VARIANTS,
    build_sky_inpaint_mask,
    compute_cfg_noise_diagnostics,
    compute_factorial_3x3_effects,
    compute_nonsky_and_boundary_metrics,
    load_round8_config,
    modulate_controlnet_residuals,
    pad_mask_to_8,
    resolve_r8_variant_diffusion,
    round8_proposal_key,
)
KEEP, LIGHT, INPAINT = 0, 1, 2


def test_round8_config_matrix_and_r72_prompt_parity():
    r8_cfg = load_round8_config(REPO / "configs" / "round8_experimental.json")
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    r42 = load_config(REPO / "configs" / "r42.json").scientific

    assert len(r8_cfg["variants"]) == 10
    assert r8_cfg["fixed_condition_c"]["relighting_enabled"] is False

    # R8.0 must exactly match R7.2 prompt, negative, CFG=7, depth_scale=0.90, steps=50
    d7, c7, p7, n7 = resolve_variant_diffusion(r42, r7_cfg, "R7.2")
    d8, c8, p8, n8, v8 = resolve_r8_variant_diffusion(r42, r8_cfg, "R8.0")
    assert p8 == p7 and n8 == n7
    assert c8["cfg"] == 7.0 and c8["depth_scale"] == 0.90 and v8["rho"] == 1.0
    assert d8["steps"] == d7["steps"] == 50

    # Verify exact 10-variant CFG / sky / non-sky table and no double scaling setup
    expected_table = {
        "R8.0": (7.0, 0.90, 0.90, 1.0),
        "R8.1": (4.0, 0.90, 0.90, 1.0),
        "R8.2": (4.0, 0.45, 0.90, 0.5),
        "R8.3": (4.0, 0.00, 0.90, 0.0),
        "R8.4": (7.0, 0.45, 0.90, 0.5),
        "R8.5": (7.0, 0.00, 0.90, 0.0),
        "R8.6": (10.0, 0.90, 0.90, 1.0),
        "R8.7": (10.0, 0.45, 0.90, 0.5),
        "R8.8": (10.0, 0.00, 0.90, 0.0),
        "R8.9": (7.0, 0.45, 0.45, 1.0),
    }
    for v, (cfg, sky_s, non_s, rho) in expected_table.items():
        _, cond, pos, neg, vspec = resolve_r8_variant_diffusion(r42, r8_cfg, v)
        assert pos == p7 and neg == n7
        assert cond["cfg"] == cfg
        assert cond["depth_scale"] == non_s
        assert abs(non_s * rho - sky_s) < 1e-9
        assert vspec["sky_depth_scale"] == sky_s
        assert vspec["non_sky_depth_scale"] == non_s
        assert vspec["rho"] == rho


def test_build_sky_inpaint_mask_excludes_keep_light_and_ui():
    h, w = 16, 16
    objects = np.zeros((3, h, w), dtype=bool)
    objects[0, :8, :] = True     # sky
    objects[1, 4:10, :8] = True  # cloud
    objects[2, 10:, :] = True    # road
    labels = ["sky", "cloud", "road"]
    caps = np.full((h, w), INPAINT, dtype=np.uint8)
    caps[:2, :] = KEEP
    caps[2:4, :] = LIGHT
    ui = np.zeros((h, w), dtype=bool)
    ui[:, :2] = True

    sky_all, m_sky = build_sky_inpaint_mask(objects, labels, caps, ui)
    assert not m_sky[caps == KEEP].any()
    assert not m_sky[caps == LIGHT].any()
    assert not m_sky[ui].any()
    assert not m_sky[10:, :].any()  # road excluded
    assert m_sky[5, 5] and sky_all[1, 5] and not m_sky[1, 5]

    padded = pad_mask_to_8(np.ones((662, 1536), dtype=bool))
    assert padded.shape == (664, 1536)
    assert padded[:662, :].all()
    assert not padded[662:, :].any()


def test_spatial_controlnet_modulation_identities_and_multires_alignment():
    torch = pytest.importorskip("torch")

    # Simulate exact SD1.5 ControlNet 12 down blocks + 1 mid block for padded 664x1536 -> latent 83x192
    shapes = [
        (2, 320, 83, 192), (2, 320, 83, 192), (2, 320, 83, 192),
        (2, 320, 42, 96),  (2, 640, 42, 96),  (2, 640, 42, 96),
        (2, 640, 21, 48),  (2, 1280, 21, 48), (2, 1280, 21, 48),
        (2, 1280, 11, 24), (2, 1280, 11, 24), (2, 1280, 11, 24),
    ]
    g = torch.Generator().manual_seed(7)
    downs = [torch.randn(s, generator=g, dtype=torch.float32) * 0.90 for s in shapes]
    mid = torch.randn((2, 1280, 11, 24), generator=g, dtype=torch.float32) * 0.90

    # 1. Empty sky mask -> exact identity for rho=0.0, 0.5, 1.0 + E_sky is None (NA)
    empty_m = torch.zeros((1, 1, 664, 1536), dtype=torch.float32)
    for rho in (0.0, 0.5, 1.0):
        nd, nm, diag = modulate_controlnet_residuals(
            downs, mid, empty_m, rho, mask_has_any=False, record_diagnostics=True
        )
        assert len(nd) == 12 and len(diag) == 13
        for a, b in zip(downs, nd):
            assert torch.equal(a, b)
        assert torch.equal(mid, nm)
        assert all(d["pre_sky_uncond"] is None and d["post_sky_cond"] is None for d in diag)
        assert all(d["pre_nonsky_uncond"] is not None for d in diag)

    # 2. Full sky mask -> exact scaling (0.5x for rho=0.5, 0.0x for rho=0.0, 1.0x for rho=1.0), NO double scaling
    full_m = torch.ones((1, 1, 664, 1536), dtype=torch.float32)
    nd1, nm1, d1 = modulate_controlnet_residuals(downs, mid, full_m, 1.0, mask_has_any=True, record_diagnostics=True)
    for a, b in zip(downs, nd1):
        assert torch.equal(a, b)
    assert torch.equal(mid, nm1)

    nd05, nm05, d05 = modulate_controlnet_residuals(downs, mid, full_m, 0.5, mask_has_any=True, record_diagnostics=True)
    for a, b in zip(downs, nd05):
        assert torch.allclose(b, a * 0.5, atol=1e-6)
    assert torch.allclose(nm05, mid * 0.5, atol=1e-6)
    # Check ratio post/pre == 0.5 (NOT 0.5*0.9 = 0.45 double-scaled!)
    for rec in d05:
        assert abs(rec["post_sky_uncond"] / rec["pre_sky_uncond"] - 0.5) < 1e-5
        assert abs(rec["post_sky_cond"] / rec["pre_sky_cond"] - 0.5) < 1e-5

    nd0, nm0, d0 = modulate_controlnet_residuals(downs, mid, full_m, 0.0, mask_has_any=True, record_diagnostics=True)
    for b in nd0:
        assert torch.count_nonzero(b) == 0
    assert torch.count_nonzero(nm0) == 0
    assert all(rec["post_sky_uncond"] == 0.0 and rec["post_sky_cond"] == 0.0 for rec in d0)

    # 3. Mixed mask (top half sky, bottom half non-sky) + CFG branch consistency
    mixed_m = torch.zeros((1, 1, 664, 1536), dtype=torch.float32)
    mixed_m[:, :, :332, :] = 1.0
    # Use constant tensor per branch (branch 0 = 2.0, branch 1 = 4.0) to verify both branches scaled identically
    const_downs = [torch.cat([torch.full((1, s[1], s[2], s[3]), 2.0), torch.full((1, s[1], s[2], s[3]), 4.0)], dim=0) for s in shapes]
    const_mid = torch.cat([torch.full((1, 1280, 11, 24), 2.0), torch.full((1, 1280, 11, 24), 4.0)], dim=0)
    md, mm, mdiag = modulate_controlnet_residuals(const_downs, const_mid, mixed_m, 0.5, mask_has_any=True, record_diagnostics=True)
    # Pure sky top row scaled by 0.5 on both branches; pure non-sky bottom row untouched (1.0) on both branches
    for blk in [*md, mm]:
        assert torch.allclose(blk[0, :, 0, :], torch.tensor(1.0), atol=1e-5)
        assert torch.allclose(blk[1, :, 0, :], torch.tensor(2.0), atol=1e-5)
        assert torch.allclose(blk[0, :, -1, :], torch.tensor(2.0), atol=1e-5)
        assert torch.allclose(blk[1, :, -1, :], torch.tensor(4.0), atol=1e-5)
    # CFG branch ratio preserved identically across all 13 blocks
    for rec in mdiag:
        assert abs(rec["post_sky_cond"] / rec["post_sky_uncond"] - 2.0) < 1e-5
        assert abs(rec["post_nonsky_cond"] / rec["post_nonsky_uncond"] - 2.0) < 1e-5

    # 4. CFG noise delta diagnostics
    uncond = torch.zeros((1, 4, 83, 192))
    cond = torch.ones((1, 4, 83, 192)) * 3.0
    lat_m = torch.nn.functional.interpolate(mixed_m, size=(83, 192), mode="area")
    cd = compute_cfg_noise_diagnostics(uncond, cond, lat_m, float(lat_m.sum()), float((1 - lat_m).sum()))
    assert abs(cd["rms_eps_delta_all"] - 3.0) < 1e-5
    assert abs(cd["rms_eps_delta_sky"] - 3.0) < 1e-5
    assert abs(cd["rms_eps_delta_nonsky"] - 3.0) < 1e-5


def test_round8_cache_key_r72_reuse_and_invalidation():
    r8_cfg = load_round8_config(REPO / "configs" / "round8_experimental.json")
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    r42 = load_config(REPO / "configs" / "r42.json").scientific

    # R8.0 key must match R7.2 key identically for direct cache reuse
    d7, c7, p7, n7 = resolve_variant_diffusion(r42, r7_cfg, "R7.2")
    k_r72, _ = round7_proposal_key(
        r42_science=r42, diffusion=d7, condition_cfg=c7,
        full_positive=p7, full_negative=n7, strength_map_hash="sh",
        executed_condition="C", gain=0.42, noise_seed=999,
        depth_sha256="dh", base_pixel_hash="bh", model_lock_hash="mh",
    )

    keys_nonempty = {}
    keys_empty = {}
    for v in R8_VARIANTS:
        d8, c8, p8, n8, vs = resolve_r8_variant_diffusion(r42, r8_cfg, v)
        kn, _, is_r72_n = round8_proposal_key(
            r42_science=r42, diffusion=d8, condition_cfg=c8, full_positive=p8, full_negative=n8,
            strength_map_hash="sh", executed_condition="C", gain=0.42, noise_seed=999,
            depth_sha256="dh", base_pixel_hash="bh", model_lock_hash="mh",
            vspec=vs, sky_mask_hash="maskA", sky_mask_empty=False, allow_empty_mask_dedup=True,
        )
        ke, _, is_r72_e = round8_proposal_key(
            r42_science=r42, diffusion=d8, condition_cfg=c8, full_positive=p8, full_negative=n8,
            strength_map_hash="sh", executed_condition="C", gain=0.42, noise_seed=999,
            depth_sha256="dh", base_pixel_hash="bh", model_lock_hash="mh",
            vspec=vs, sky_mask_hash="empty", sky_mask_empty=True, allow_empty_mask_dedup=True,
        )
        keys_nonempty[v] = kn
        keys_empty[v] = ke
        if v == "R8.0":
            assert kn == k_r72 and is_r72_n is True
            assert ke == k_r72 and is_r72_e is True

    # Non-empty sky mask: all 10 variants have 10 DISTINCT cache keys!
    assert len(set(keys_nonempty.values())) == 10

    # Changing sky_mask_hash invalidates R8.4 cache key
    d8, c8, p8, n8, vs4 = resolve_r8_variant_diffusion(r42, r8_cfg, "R8.4")
    k_maskB, _, _ = round8_proposal_key(
        r42_science=r42, diffusion=d8, condition_cfg=c8, full_positive=p8, full_negative=n8,
        strength_map_hash="sh", executed_condition="C", gain=0.42, noise_seed=999,
        depth_sha256="dh", base_pixel_hash="bh", model_lock_hash="mh",
        vspec=vs4, sky_mask_hash="maskB", sky_mask_empty=False, allow_empty_mask_dedup=True,
    )
    assert k_maskB != keys_nonempty["R8.4"]

    # Empty sky mask (C03/C06): spatial variants at same CFG collapse to exact same key; R8.9 stays distinct
    assert keys_empty["R8.0"] == keys_empty["R8.4"] == keys_empty["R8.5"] == k_r72
    assert keys_empty["R8.1"] == keys_empty["R8.2"] == keys_empty["R8.3"]
    assert keys_empty["R8.6"] == keys_empty["R8.7"] == keys_empty["R8.8"]
    assert len(set(keys_empty.values())) == 4  # CFG7-0.9, CFG4-0.9, CFG10-0.9, CFG7-0.45


def test_nonsky_boundary_and_factorial_3x3():
    ref = np.full((24, 24, 3), 100, dtype=np.uint8)
    syn = ref.copy()
    sky = np.zeros((24, 24), dtype=bool)
    sky[:12, :] = True
    ui = np.zeros((24, 24), dtype=bool)
    syn[:12, :, :] = 150  # only sky changed -> non-sky MAE must be 0
    m = compute_nonsky_and_boundary_metrics(syn, ref, sky, ui, band_px=4)
    assert m["nonsky_rgb_mae_vs_T"] == 0.0
    assert m["boundary_nonsky_rgb_mae_vs_T"] == 0.0

    # Synthetic 3x3 factorial with pure additive CFG effect (+1 per step) + Spatial effect (+2 at rho=0)
    rows = []
    grid = {
        "R8.1": (4, 1.0), "R8.2": (4, 0.5), "R8.3": (4, 0.0),
        "R8.0": (7, 1.0), "R8.4": (7, 0.5), "R8.5": (7, 0.0),
        "R8.6": (10, 1.0), "R8.7": (10, 0.5), "R8.8": (10, 0.0),
    }
    for si, sid in enumerate(("C01", "C02", "C04", "C05")):
        for rep in (0, 1, 2):
            for v, (cfg, rho) in grid.items():
                val = 10.0 + si + 0.5 * cfg + 2.0 * (1.0 - rho)
                rows.append({"sample_id": sid, "variant": v, "replicate": rep, "y": val})
    fac = compute_factorial_3x3_effects(rows, "y", ["C01", "C02", "C04", "C05"])
    assert fac["n_sources"] == 4
    assert fac["cfg10_minus_cfg4"]["mean"] == pytest.approx(3.0)
    assert fac["rho0_minus_rho1"]["mean"] == pytest.approx(2.0)
    assert abs(fac["interaction_cfg10_vs_cfg4_rho0_minus_rho1"]["mean"]) < 1e-9
    assert fac["ss_interaction"] < 1e-9
