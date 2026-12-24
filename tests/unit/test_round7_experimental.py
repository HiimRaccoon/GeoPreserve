"""Unit tests for experimental Phase 5 Round 7 (Twilight Prompt Conditioning & Seed Robustness)."""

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
from geocera.experimental.round7 import (
    R7_VARIANTS,
    aggregate_per_source_paired,
    compute_original_cloud_structure,
    compute_twilight_lab_metrics,
    derive_round7_seeds,
    exact_sign_test_pvalue,
    load_round7_config,
    resolve_variant_diffusion,
    rgb_to_lab,
    round7_proposal_key,
)


def _sample_c_rows():
    p = REPO / "reports" / "phase5-qualitative-b3" / "sample.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["executed_condition"] == "C"]


def test_round7_config_and_r42_prompt_parity():
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    r42 = load_config(REPO / "configs" / "r42.json").scientific

    assert r7_cfg["slots"] == [f"C{i:02d}" for i in range(1, 11)]
    assert r7_cfg["fixed_r42_condition_c"]["relighting_enabled"] is False

    # R7.0 must match core R4.2 condition C prompts, CFG, depth_scale, steps exactly
    diff0, cond0, pos0, neg0 = resolve_variant_diffusion(r42, r7_cfg, "R7.0")
    assert cond0["cfg"] == 7.0
    assert cond0["depth_scale"] == 0.90
    assert diff0["steps"] == 50
    assert cond0["prompt"] == r42["generation"]["prompts"]["C"]["positive"]
    assert neg0.endswith(r42["generation"]["prompts"]["C"]["negative"])

    # R7.1 shares R7.0 negative, changes positive
    _, cond1, pos1, neg1 = resolve_variant_diffusion(r42, r7_cfg, "R7.1")
    assert cond1["cfg"] == 7.0 and cond1["depth_scale"] == 0.90
    assert pos1 != pos0 and neg1 == neg0

    # R7.2 changes positive from R7.0/R7.1, shares R7.0 negative
    _, cond2, pos2, neg2 = resolve_variant_diffusion(r42, r7_cfg, "R7.2")
    assert cond2["cfg"] == 7.0 and cond2["depth_scale"] == 0.90
    assert pos2 != pos0 and pos2 != pos1 and neg2 == neg0

    # R7.3 shares R7.2 positive, changes negative
    _, cond3, pos3, neg3 = resolve_variant_diffusion(r42, r7_cfg, "R7.3")
    assert cond3["cfg"] == 7.0 and cond3["depth_scale"] == 0.90
    assert pos3 == pos2 and neg3 != neg2
    assert "oversaturated colors" in neg3 and "unnatural orange tint" in neg3 and "fantasy sky" in neg3

    # All variants share identical prefix, suffix, and common negative prefix
    for v in R7_VARIANTS:
        d, _, p, n = resolve_variant_diffusion(r42, r7_cfg, v)
        assert p.startswith(r42["diffusion"]["prefix"])
        assert p.endswith(r42["diffusion"]["suffix"])
        assert n.startswith(r42["diffusion"]["negative"])
        assert d["steps"] == 50


def test_evaluation_prompts_disjoint_from_generation_prompts():
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    gen_texts = set()
    for v in R7_VARIANTS:
        gen_texts.add(r7_cfg["variants"][v]["positive"].lower())
        gen_texts.add(r7_cfg["variants"][v]["negative"].lower())
    eval_groups = r7_cfg["twilight_evaluation"]["independent_clip_prompts"]
    for gname in ("twilight_natural", "daytime_midday", "artificial_orange", "blue_hour_cool"):
        for prompt in eval_groups[gname]:
            p_low = prompt.lower()
            for g in gen_texts:
                assert p_low not in g and g not in p_low


def test_deterministic_seed_derivation():
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    rows = _sample_c_rows()
    assert len(rows) == 10
    m1 = derive_round7_seeds(rows, r7_cfg)
    m2 = derive_round7_seeds(rows, r7_cfg)
    assert m1 == m2
    assert len(m1) == 30
    assert len({entry["noise_seed"] for entry in m1}) == 30
    # Seed 0 equals locked R4.2 slot seed
    by_sid = {r["sample_id"]: int(r["noise_seed"]) for r in rows}
    for entry in m1:
        if entry["replicate"] == 0:
            assert entry["noise_seed"] == by_sid[entry["sample_id"]]
        else:
            assert entry["noise_seed"] != by_sid[entry["sample_id"]]
            assert 0 <= entry["noise_seed"] < 2**63


def test_proposal_cache_key_sensitive_to_prompt_and_seed():
    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    r42 = load_config(REPO / "configs" / "r42.json").scientific
    keys = {}
    for v in R7_VARIANTS:
        diff, cond, pos, neg = resolve_variant_diffusion(r42, r7_cfg, v)
        k0, _ = round7_proposal_key(
            r42_science=r42, diffusion=diff, condition_cfg=cond,
            full_positive=pos, full_negative=neg, strength_map_hash="s_hash",
            executed_condition="C", gain=0.42, noise_seed=12345,
            depth_sha256="d_hash", base_pixel_hash="b_hash", model_lock_hash="m_hash",
        )
        k1, _ = round7_proposal_key(
            r42_science=r42, diffusion=diff, condition_cfg=cond,
            full_positive=pos, full_negative=neg, strength_map_hash="s_hash",
            executed_condition="C", gain=0.42, noise_seed=67890,
            depth_sha256="d_hash", base_pixel_hash="b_hash", model_lock_hash="m_hash",
        )
        assert k0 != k1
        keys[v] = k0
    # All 4 variants produce 4 distinct keys for the same slot & seed
    assert len(set(keys.values())) == 4


def test_cielab_conversion_and_twilight_metrics_including_no_sky():
    # Pure white -> L*=100, a*~=0, b*~=0; pure black -> L*=0
    wb = np.array([[[255, 255, 255], [0, 0, 0], [255, 180, 50], [40, 80, 200]]], dtype=np.uint8)
    lab = rgb_to_lab(wb)
    assert abs(float(lab[0, 0, 0]) - 100.0) < 1e-2
    assert abs(float(lab[0, 0, 1])) < 1e-2 and abs(float(lab[0, 0, 2])) < 1e-2
    assert abs(float(lab[0, 1, 0])) < 1e-4
    # Warm golden pixel has positive b*, cool blue pixel has negative b*
    assert float(lab[0, 2, 2]) > 40.0
    assert float(lab[0, 3, 2]) < -30.0

    r7_cfg = load_round7_config(REPO / "configs" / "round7_experimental.json")
    thr = r7_cfg["twilight_evaluation"]["cielab_thresholds"]

    # Synthetic scene with half warm/cool twilight sky, half neutral foreground
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[:4, :, :] = [40, 75, 160]      # cool blue upper sky
    img[4:8, :, :] = [235, 175, 85]    # warm amber horizon clouds
    img[8:, :, :] = [70, 75, 80]       # foreground
    ref_t = np.full((16, 16, 3), 80, dtype=np.uint8)
    sky = np.zeros((16, 16), dtype=bool)
    sky[:8, :] = True
    ui = np.zeros((16, 16), dtype=bool)

    m = compute_twilight_lab_metrics(img, ref_t, sky, sky, ui, thr)
    assert m["has_editable_sky"] is True
    assert abs(m["sky_warm_frac"] - 0.5) < 1e-6
    assert abs(m["sky_cool_frac"] - 0.5) < 1e-6
    assert abs(m["sky_warm_cool_balance"] - 1.0) < 1e-6
    assert m["sky_warm_cool_contrast"] > 60.0
    assert m["sky_fg_delta_E"] is not None

    # No-sky case (like C03 / C06): sky metrics must cleanly return None
    empty_sky = np.zeros((16, 16), dtype=bool)
    m_nosky = compute_twilight_lab_metrics(img, ref_t, empty_sky, empty_sky, ui, thr)
    assert m_nosky["has_editable_sky"] is False
    assert m_nosky["sky_b_mean"] is None
    assert m_nosky["sky_fg_delta_E"] is None

    orig_cld = compute_original_cloud_structure(img, empty_sky, empty_sky, ui)
    assert orig_cld["orig_sky_pixels"] == 0 and orig_cld["orig_sky_L_std"] is None


def test_per_source_aggregation_avoids_pseudo_replication():
    # 2 sources x 3 seeds: source 1 improves slightly on all 3 seeds, source 2 drops on all 3 seeds
    rows = []
    for rep in (0, 1, 2):
        rows.append({"variant": "R7.0", "sample_id": "C01", "replicate": rep, "score": 0.50})
        rows.append({"variant": "R7.1", "sample_id": "C01", "replicate": rep, "score": 0.60})
        rows.append({"variant": "R7.0", "sample_id": "C02", "replicate": rep, "score": 0.50})
        rows.append({"variant": "R7.1", "sample_id": "C02", "replicate": rep, "score": 0.45})
    agg = aggregate_per_source_paired(rows, "R7.1", "R7.0", "score")
    assert agg["n_sources"] == 2
    assert agg["n_seed_pairs"] == 6
    assert agg["source_wins"] == 1 and agg["source_losses"] == 1
    assert agg["source_sign_p"] == pytest.approx(1.0)
    assert agg["seed_wins_descriptive"] == 3 and agg["seed_losses_descriptive"] == 3
    assert exact_sign_test_pvalue(8, 0) == pytest.approx(2.0 / 256.0)


def test_publish_pipeline_end_to_end(tmp_path):
    """Verify CSV, matplotlib plot, and interactive HTML publisher without scipy."""
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import argparse
    from refinement_round7_gallery import cmd_publish

    slots = []
    for idx, sid in enumerate(("C01", "C02", "C03")):
        has_sky = sid != "C03"
        runs = []
        for rep in (0, 1, 2):
            for v_i, v in enumerate(R7_VARIANTS):
                runs.append({
                    "sample_id": sid, "source_id": f"Country{idx}/img.jpg", "slot_id": f"{idx}:0",
                    "class_id": idx, "group": "Tail", "executed_condition": "C", "gain": 0.42,
                    "variant": v, "replicate": rep, "noise_seed": 100 + idx * 10 + rep,
                    "seed_origin": "test", "noise_sha256": f"noise_{sid}_{rep}",
                    "reused_proposal": False, "r42_parity_bit_exact": (v == "R7.0" and rep == 0) or None,
                    "output_pixel_hash": f"pix_{sid}_{v}_{rep}",
                    "keep_pixel_error": 0, "ui_pixel_error": 0,
                    "latent_active_steps": 40, "inpaint_mean_steps": 30.0,
                    "dino_cosine": 0.91 - 0.002 * v_i, "depth_consistency": 0.96,
                    "lpips_original": 0.14 + 0.01 * v_i, "lpips_T": 0.05 + 0.01 * v_i,
                    "lpips_vs_r70_same_seed": 0.0 if v == "R7.0" else 0.03 * v_i,
                    "grid_residual_on": 0.01, "grid_residual_near": 0.01, "road_R_lap_ratio": 1.0,
                    "sky_L_mean": 45.0 if has_sky else None, "sky_a_mean": 2.0 * v_i if has_sky else None,
                    "sky_b_mean": (-5.0 + 4.0 * v_i) if has_sky else None,
                    "sky_C_mean": (12.0 + 3.0 * v_i) if has_sky else None,
                    "sky_warm_cool_contrast": (18.0 + 5.0 * v_i) if has_sky else None,
                    "sky_warm_frac": (0.1 + 0.1 * v_i) if has_sky else None,
                    "sky_cool_frac": 0.4 if has_sky else None,
                    "sky_warm_cool_balance": (0.2 + 0.1 * v_i) if has_sky else None,
                    "sky_oversat_frac": 0.02 * v_i if has_sky else None,
                    "sky_orange_cast_frac": 0.01 * v_i if has_sky else None,
                    "sky_delta_b_from_T": 3.0 * v_i if has_sky else None,
                    "sky_fg_delta_E": 25.0 if has_sky else None,
                    "sky_fg_delta_L": 15.0 if has_sky else None,
                    "sky_fg_delta_b": 4.0 if has_sky else None,
                    "clip_twilight_natural_mean": 0.24 + 0.01 * v_i,
                    "clip_daytime_midday_mean": 0.18,
                    "clip_artificial_orange_mean": 0.16 + 0.005 * v_i,
                    "clip_blue_hour_cool_mean": 0.23,
                    "clip_twilight_minus_day": 0.06 + 0.01 * v_i,
                    "clip_natural_minus_artificial": 0.08 + 0.005 * v_i,
                    "diffusion_runtime_seconds": 15.0, "diffusion_peak_vram_bytes": 5_000_000_000,
                })
        slots.append({
            "sample_id": sid, "source_id": f"Country{idx}/img.jpg", "slot_id": f"{idx}:0",
            "class_id": idx, "group": "Tail", "gain": 0.42, "width": 1536, "height": 662,
            "has_editable_sky": has_sky, "sky_strength_mean": 0.72 if has_sky else None,
            "r42_expected_pixel_hash": f"pix_{sid}_R7.0_0",
            "orig_cloud_structure": {"orig_sky_fraction": 0.35 if has_sky else 0.0, "orig_sky_L_std": 12.0 if has_sky else None},
            "orig_clip": {"clip_twilight_minus_day": -0.04},
            "T_clip": {"clip_twilight_minus_day": 0.01},
            "runs": runs,
        })

    (tmp_path / "all-slot-results.json").write_text(json.dumps(slots), encoding="utf-8")
    has_mpl = True
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        has_mpl = False
    cmd_publish(argparse.Namespace(
        r7_config=REPO / "configs" / "round7_experimental.json",
        report_dir=tmp_path,
        skip_plots=not has_mpl,
    ))
    expected = [
        "per-slot-per-seed.csv", "summary.csv", "paired-comparisons.csv",
        "configuration.csv", "reproducibility.csv", "index.html",
    ]
    if has_mpl:
        expected.extend([
            "figures/robustness_heatmap.png", "figures/tradeoff_twilight_preservation.png",
            "figures/seed_stability_strip.png", "figures/cloud_structure_correlation.png",
        ])
    for fname in expected:
        assert (tmp_path / fname).exists(), f"Missing published file: {fname}"
