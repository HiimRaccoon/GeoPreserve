"""Unit tests for experimental Phase 5 Round 8.1 (Overcast Prompt x CFG Sensitivity & Seed Robustness)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from geocera.config import load_config
from geocera.experimental.round7 import round7_proposal_key
from geocera.experimental.round8_1 import (
    R81_FACTORIAL_GRID,
    R81_PROMPTS,
    R81_VARIANTS,
    compute_factorial_prompt_x_cfg,
    compute_leave_one_source_out,
    compute_overcast_and_zone_metrics,
    derive_round8_1_seeds,
    load_round8_1_config,
    resolve_r81_variant_diffusion,
    round8_1_proposal_key,
)
from geocera.randomness import child_seed

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_round8_1_config_and_r42_condition_a_resolution():
    r81 = load_round8_1_config(REPO_ROOT / "configs/round8_1_experimental.json")
    r42 = load_config(REPO_ROOT / "configs/r42.json").scientific

    # Verify A8.0 inherits core R4.2 Condition A bit-for-bit
    diff0, cond0, pos0, neg0, vs0 = resolve_r81_variant_diffusion(r42, r81, "A8.0")
    assert vs0["prompt_id"] == "P0"
    assert cond0["cfg"] == 6.5
    assert cond0["depth_scale"] == 0.85
    assert cond0["gain"] == 0.8
    assert diff0["steps"] == 50
    assert r42["generation"]["prompts"]["A"]["positive"] in pos0
    assert r42["generation"]["prompts"]["A"]["negative"] in neg0

    # Verify all 9 variants keep depth_scale=0.85, gain=0.80, same negative, and distinct (prompt, cfg)
    seen_pairs = set()
    for v in R81_VARIANTS:
        d, c, pos, neg, vs = resolve_r81_variant_diffusion(r42, r81, v)
        assert float(c["depth_scale"]) == 0.85
        assert float(c["gain"]) == 0.80
        assert neg == neg0
        assert d["steps"] == 50
        seen_pairs.add((vs["prompt_id"], float(c["cfg"])))
    assert len(seen_pairs) == 9


def test_round8_1_deterministic_seed_derivation():
    r81 = load_round8_1_config(REPO_ROOT / "configs/round8_1_experimental.json")
    lines = (REPO_ROOT / "reports/phase5-qualitative-b3/sample.jsonl").read_text(encoding="utf-8").splitlines()
    a_rows = [json.loads(ln) for ln in lines if ln.strip() and json.loads(ln)["sample_id"] in set(r81["slots"])]
    assert len(a_rows) == 10

    m1 = derive_round8_1_seeds(a_rows, r81)
    m2 = derive_round8_1_seeds(a_rows, r81)
    assert m1 == m2
    assert len(m1) == 30
    assert len({e["noise_seed"] for e in m1}) == 30

    # Replicate 0 == locked R4.2 seed; replicate 1 & 2 == child_seed(42, 'round8-1-overcast-seed', [sid, slot_id, rep])
    by_sid = {r["sample_id"]: r for r in a_rows}
    for e in m1:
        row = by_sid[e["sample_id"]]
        if e["replicate"] == 0:
            assert e["noise_seed"] == int(row["noise_seed"])
        else:
            exp = int(child_seed(42, "round8-1-overcast-seed", [e["sample_id"], e["slot_id"], e["replicate"]]))
            assert e["noise_seed"] == exp


def test_round8_1_cache_key_r42_reuse_and_invalidation():
    r81 = load_round8_1_config(REPO_ROOT / "configs/round8_1_experimental.json")
    r42 = load_config(REPO_ROOT / "configs/r42.json").scientific

    common = dict(
        r42_science=r42,
        strength_map_hash="s_hash_123",
        executed_condition="A",
        gain=0.8,
        noise_seed=2425395394175857777,
        depth_sha256="d_hash_123",
        base_pixel_hash="b_hash_123",
        model_lock_hash="m_hash_123",
    )

    # A8.0 must match core R4.2 key (round7_proposal_key) bit-exact
    d0, c0, p0, n0, _ = resolve_r81_variant_diffusion(r42, r81, "A8.0")
    k_a80, _, eq0 = round8_1_proposal_key(diffusion=d0, condition_cfg=c0, full_positive=p0, full_negative=n0, **common)
    k_core, _ = round7_proposal_key(diffusion=d0, condition_cfg=c0, full_positive=p0, full_negative=n0, **common)
    assert k_a80 == k_core
    assert eq0 is True

    # Every other variant MUST produce a distinct cache key (no accidental reuse across prompt or CFG)
    keys = {k_a80}
    for v in R81_VARIANTS[1:]:
        dv, cv, pv, nv, _ = resolve_r81_variant_diffusion(r42, r81, v)
        kv, _, eqv = round8_1_proposal_key(diffusion=dv, condition_cfg=cv, full_positive=pv, full_negative=nv, **common)
        assert eqv is False
        keys.add(kv)
    assert len(keys) == 9

    # Different noise seed must invalidate key
    k_s1, _, _ = round8_1_proposal_key(
        diffusion=d0, condition_cfg=c0, full_positive=p0, full_negative=n0,
        **{**common, "noise_seed": 999999},
    )
    assert k_s1 != k_a80


def test_overcast_and_permission_zone_metrics():
    r81 = load_round8_1_config(REPO_ROOT / "configs/round8_1_experimental.json")
    thr = r81["overcast_evaluation"]["cielab_thresholds"]
    h, w = 64, 64
    ui = np.zeros((h, w), dtype=bool)
    ui[-4:, :] = True
    sky = np.zeros((h, w), dtype=bool)
    sky[:28, :] = True
    caps = np.zeros((h, w), dtype=np.uint8)
    caps[:28, :] = 2     # R_sky
    caps[28:44, :] = 0   # K (with dark shadow!)
    caps[44:54, :] = 1   # L
    caps[54:60, :] = 2   # R_nonsky

    # Reference T: bright blue sky + dark shadow band in K + bright foreground in L/R_nonsky
    ref_t = np.full((h, w, 3), 170, dtype=np.uint8)
    ref_t[:28, :] = [70, 145, 240]   # vivid blue sky
    ref_t[28:44, :] = [15, 15, 15]   # deep harsh shadow inside K (L* < 25)

    # Synthetic overcast: neutral layered grey sky, K identical to T!
    syn = ref_t.copy()
    grad = np.linspace(135, 165, 28, dtype=np.uint8)[:, None, None]
    syn[:28, :] = np.broadcast_to(grad, (28, w, 3))

    m_t = compute_overcast_and_zone_metrics(ref_t, ref_t, sky, sky, caps, ui, thr)
    m_s = compute_overcast_and_zone_metrics(syn, ref_t, sky, sky, caps, ui, thr)

    assert m_t["sky_blue_sky_frac"] > 0.99
    assert m_s["sky_blue_sky_frac"] == 0.0
    assert m_s["sky_cloud_coverage_proxy"] > 0.99
    assert m_s["zone_K_rgb_mae_vs_T"] == 0.0
    assert m_s["zone_K_changed_frac"] == 0.0
    assert m_s["zone_K_share_of_fg_dark"] == 1.0  # 100% of deep shadows are locked inside K!
    assert m_s["zone_R_sky_rgb_mae_vs_T"] > 0.1


def test_factorial_prompt_x_cfg_and_leave_one_out():
    # Synthetic exact additive model: y(s, P, CFG) = base_s + prompt_eff(P) + cfg_eff(CFG)
    p_eff = {"P0": 0.0, "P1": 0.02, "P2": 0.01}
    c_eff = {4.0: -0.01, 6.5: 0.0, 9.0: 0.03}
    rows = []
    for si in range(6):
        sid = f"A0{si+1}"
        for p in R81_PROMPTS:
            for c in (4.0, 6.5, 9.0):
                v = R81_FACTORIAL_GRID[(p, c)]
                for rep in (0, 1, 2):
                    rows.append({
                        "sample_id": sid, "variant": v, "replicate": rep,
                        "metric_x": 0.5 + 0.1 * si + p_eff[p] + c_eff[c],
                    })
    fac = compute_factorial_prompt_x_cfg(rows, "metric_x", [f"A0{i+1}" for i in range(6)])
    assert fac["n_sources"] == 6
    assert abs(fac["P1_minus_P0"]["mean"] - 0.02) < 1e-9
    assert abs(fac["P2_minus_P0"]["mean"] - 0.01) < 1e-9
    assert abs(fac["cfg9_minus_cfg4"]["mean"] - 0.04) < 1e-9
    assert fac["eta2_within_interaction"] < 1e-12
    assert abs((fac["eta2_within_prompt"] + fac["eta2_within_cfg"]) - 1.0) < 1e-9

    loo = compute_leave_one_source_out({"A01": 0.10, "A02": 0.02, "A03": 0.00})
    assert len(loo) == 3
    a01 = [x for x in loo if x["omitted_sample_id"] == "A01"][0]
    assert abs(a01["share_of_total_delta"] - (0.10 / 0.12)) < 1e-9
    assert abs(a01["loo_mean"] - 0.01) < 1e-9


def test_independent_eval_prompts_disjoint_from_generation():
    r81 = load_round8_1_config(REPO_ROOT / "configs/round8_1_experimental.json")
    gen_texts = [r81["prompts"][p]["positive"].lower() for p in R81_PROMPTS]
    eval_groups = r81["overcast_evaluation"]["independent_clip_prompts"]
    for gname in ("overcast_natural", "sunny_clear", "artificial_overcast"):
        for ep in eval_groups[gname]:
            assert ep.lower() not in gen_texts
            for forbidden in ("stratiform", "continuous blanket", "uniform diffuse", "indistinct shadows"):
                assert forbidden not in ep.lower()
