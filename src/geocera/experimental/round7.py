"""Experimental Phase 5 Round 7: Twilight Prompt Conditioning & Seed Robustness.

Pure helpers for:
  - Locked protocol config loading and R4.2 condition-C diffusion resolution
  - Deterministic multi-seed derivation (seed 0 = locked R4.2 slot seed;
    seeds 1..2 via `geocera.randomness.child_seed`)
  - Content-addressed proposal cache keys sensitive to prompt, negative, and seed
  - Exact sRGB -> CIE L*a*b* (D65) sky/foreground twilight & artifact metrics
  - Independent StreetCLIP image-text alignment on locked evaluation prompts
  - Per-source aggregation BEFORE statistical inference (exact two-sided sign test)
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geocera.artifacts import canonical_bytes, digest
from geocera.config import ADAPTIVE_GENERATION, resolved_diffusion
from geocera.randomness import child_seed

R7_VARIANTS = ("R7.0", "R7.1", "R7.2", "R7.3")
R7_ALGORITHM_VERSION = "r7-twilight-v1"


def load_round7_config(path: Path | str) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["variants"].keys()) != R7_VARIANTS:
        raise ValueError(f"Expected variants {R7_VARIANTS}, got {tuple(cfg['variants'].keys())}")
    return cfg


def resolve_variant_diffusion(
    r42_science: dict[str, Any],
    r7_cfg: dict[str, Any],
    variant: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    """Resolve SD1.5 + ControlNet diffusion settings for Round 7 variant on condition C.

    Inherits prefix, suffix, common negative, CFG, depth_scale, scheduler, and 50 steps
    strictly from verified core R4.2 (`configs/r42.json`), modifying ONLY condition C's
    condition-specific positive and negative prompt clauses.
    """
    if variant not in r7_cfg["variants"]:
        raise ValueError(f"Unknown Round 7 variant: {variant}")
    fixed = r7_cfg["fixed_r42_condition_c"]
    code = fixed["condition"]
    science_copy = deepcopy(r42_science)
    vspec = r7_cfg["variants"][variant]
    science_copy["generation"]["prompts"][code] = {
        "positive": vspec["positive"],
        "negative": vspec["negative"],
    }
    diff = resolved_diffusion(science_copy, code)
    cond = diff["conditions"][code]
    if abs(float(cond["cfg"]) - float(fixed["cfg"])) > 1e-9:
        raise ValueError(f"Condition {code} CFG mismatch: {cond['cfg']} vs {fixed['cfg']}")
    if abs(float(cond["depth_scale"]) - float(fixed["depth_scale"])) > 1e-9:
        raise ValueError(f"Condition {code} depth_scale mismatch: {cond['depth_scale']} vs {fixed['depth_scale']}")
    if int(diff["steps"]) != int(fixed["steps"]):
        raise ValueError(f"Steps mismatch: {diff['steps']} vs {fixed['steps']}")
    full_positive = " ".join((diff["prefix"], cond["prompt"], diff["suffix"]))
    full_negative = diff["negative"]
    return diff, cond, full_positive, full_negative


def derive_round7_seeds(
    sample_rows: list[dict[str, Any]],
    r7_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministically build the 10-slot x 3-replicate seed manifest.

    - replicate 0: exact locked `noise_seed` of each slot from R4.2 (`sample.jsonl`)
    - replicate 1, 2: `child_seed(root_seed=42, stream='round7-twilight-seed', [sample_id, slot_id, replicate])`
    """
    scfg = r7_cfg["seeds"]
    root_seed = int(scfg["root_seed"])
    stream = str(scfg["stream"])
    replicates = [int(r) for r in scfg["replicates"]]
    if replicates != [0, 1, 2]:
        raise ValueError(f"Expected replicates [0, 1, 2], got {replicates}")

    manifest: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for row in sample_rows:
        sid = str(row["sample_id"])
        slot_id = str(row["slot_id"])
        orig_seed = int(row["noise_seed"])
        for rep in replicates:
            if rep == 0:
                seed_val = orig_seed
                origin = "locked_r42_slot_noise_seed"
            else:
                seed_val = int(child_seed(root_seed, stream, [sid, slot_id, rep]))
                origin = f"child_seed({root_seed},{stream},[{sid},{slot_id},{rep}])"
            if seed_val in seen_seeds:
                raise ValueError(f"Seed collision detected on {sid} rep={rep}: {seed_val}")
            seen_seeds.add(seed_val)
            manifest.append({
                "sample_id": sid,
                "source_id": str(row["source_id"]),
                "slot_id": slot_id,
                "group": str(row["group"]),
                "replicate": rep,
                "noise_seed": seed_val,
                "seed_origin": origin,
            })
    return manifest


def round7_proposal_key(
    *,
    r42_science: dict[str, Any],
    diffusion: dict[str, Any],
    condition_cfg: dict[str, Any],
    full_positive: str,
    full_negative: str,
    strength_map_hash: str,
    executed_condition: str,
    gain: float,
    noise_seed: int,
    depth_sha256: str,
    base_pixel_hash: str,
    model_lock_hash: str,
) -> tuple[str, dict[str, Any]]:
    """Build a content-addressed proposal cache key matching core R4.2 dependencies.

    Crucially includes `resolved_prompt`, `resolved_negative`, `noise_seed`, `cfg`,
    `depth_scale`, and `strength_map_hash` so proposals are NEVER reused across
    different prompts or noise seeds.
    """
    settings = r42_science["generation"]
    deps = {
        "algorithm_version": "r4.2-v1",
        "generation_mode": ADAPTIVE_GENERATION,
        "method": "B3",
        "strength_map_hash": strength_map_hash,
        "strength_policy": {k: settings[k] for k in ("bounds", "gamma", "tau_light")},
        "smoothing_config": settings["smoothing"],
        "total_steps": diffusion["steps"],
        "scheduler_config": diffusion["scheduler"],
        "token_limit": diffusion["token_limit"],
        "resolved_prompt": full_positive,
        "resolved_negative": full_negative,
        "cfg": condition_cfg["cfg"],
        "depth_scale": condition_cfg["depth_scale"],
        "executed_condition": executed_condition,
        "gain": gain,
        "noise_seed": int(noise_seed),
        "depth_sha256": depth_sha256,
        "depth_percentiles": r42_science["metrics"]["depth_percentiles"],
        "base_pixel_hash": base_pixel_hash,
        "model_lock_hash": model_lock_hash,
    }
    return digest(canonical_bytes(deps)), deps


def srgb_to_linear_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB uint8 -> linear RGB float32 in [0, 1]."""
    x = rgb_u8.astype(np.float32) / np.float32(255.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact sRGB uint8 -> CIE L*a*b* (D65 illuminant) float32 array of shape (H, W, 3)."""
    lin = srgb_to_linear_rgb(rgb_u8)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # sRGB to XYZ (D65)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    # Normalize by D65 reference white
    xn = x / np.float32(0.95047)
    yn = y / np.float32(1.00000)
    zn = z / np.float32(1.08883)
    eps = np.float32(216.0 / 24389.0)
    kappa = np.float32(24389.0 / 27.0)

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(xn), _f(yn), _f(zn)
    L = np.float32(116.0) * fy - np.float32(16.0)
    a = np.float32(500.0) * (fx - fy)
    b_ch = np.float32(200.0) * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _safe_stats(arr: np.ndarray) -> dict[str, float | None]:
    if arr.size == 0:
        return {"mean": None, "std": None, "median": None, "p10": None, "p90": None}
    v = arr.astype(np.float64)
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
    }


def compute_twilight_lab_metrics(
    rgb_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    sky_mask: np.ndarray,
    sky_edit_mask: np.ndarray,
    ui_mask: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute locked CIELAB twilight color, warm/cool contrast, oversat/orange-cast,
    and sky-foreground consistency metrics.

    Returns None for sky-dependent metrics when `sky_mask` is empty (e.g. C03, C06).
    """
    lab = rgb_to_lab(rgb_u8)
    lab_t = rgb_to_lab(ref_t_u8)
    valid = ~ui_mask
    sky_all = sky_mask & valid
    sky_ed = sky_edit_mask & valid
    fg = valid & ~sky_all

    chroma = np.hypot(lab[..., 1], lab[..., 2])

    out: dict[str, Any] = {
        "sky_pixels": int(sky_all.sum()),
        "sky_fraction": float(sky_all.sum() / max(1, int(valid.sum()))),
        "sky_edit_pixels": int(sky_ed.sum()),
        "sky_edit_fraction": float(sky_ed.sum() / max(1, int(valid.sum()))),
        "has_editable_sky": bool(sky_ed.any()),
    }

    # Evaluate on all visible sky pixels (sky_all) and editable sky pixels (sky_ed)
    for prefix, m in (("sky", sky_all), ("sky_edit", sky_ed)):
        if not m.any():
            for k in (
                "L_mean", "L_std", "a_mean", "b_mean", "b_median", "b_p10", "b_p90",
                "C_mean", "C_p90", "warm_cool_contrast", "warm_frac", "cool_frac",
                "warm_cool_balance", "oversat_frac", "orange_cast_frac",
                "delta_b_from_T", "delta_a_from_T", "delta_L_from_T",
            ):
                out[f"{prefix}_{k}"] = None
            continue
        L_v = lab[..., 0][m]
        a_v = lab[..., 1][m]
        b_v = lab[..., 2][m]
        C_v = chroma[m]
        Lt_v = lab_t[..., 0][m]
        at_v = lab_t[..., 1][m]
        bt_v = lab_t[..., 2][m]

        st_L = _safe_stats(L_v)
        st_b = _safe_stats(b_v)
        st_C = _safe_stats(C_v)
        warm = (b_v > thresholds["warm_b_min"]) & (L_v > thresholds["warm_L_min"])
        cool = b_v < thresholds["cool_b_max"]
        oversat = C_v > thresholds["oversat_chroma_min"]
        orange = (a_v > thresholds["orange_cast_a_min"]) & (b_v > thresholds["orange_cast_b_min"])
        warm_f = float(warm.mean())
        cool_f = float(cool.mean())
        out[f"{prefix}_L_mean"] = st_L["mean"]
        out[f"{prefix}_L_std"] = st_L["std"]
        out[f"{prefix}_a_mean"] = float(a_v.mean(dtype=np.float64))
        out[f"{prefix}_b_mean"] = st_b["mean"]
        out[f"{prefix}_b_median"] = st_b["median"]
        out[f"{prefix}_b_p10"] = st_b["p10"]
        out[f"{prefix}_b_p90"] = st_b["p90"]
        out[f"{prefix}_C_mean"] = st_C["mean"]
        out[f"{prefix}_C_p90"] = st_C["p90"]
        out[f"{prefix}_warm_cool_contrast"] = float(st_b["p90"] - st_b["p10"])
        out[f"{prefix}_warm_frac"] = warm_f
        out[f"{prefix}_cool_frac"] = cool_f
        out[f"{prefix}_warm_cool_balance"] = float(2.0 * min(warm_f, cool_f))
        out[f"{prefix}_oversat_frac"] = float(oversat.mean())
        out[f"{prefix}_orange_cast_frac"] = float(orange.mean())
        out[f"{prefix}_delta_b_from_T"] = float(b_v.mean(dtype=np.float64) - bt_v.mean(dtype=np.float64))
        out[f"{prefix}_delta_a_from_T"] = float(a_v.mean(dtype=np.float64) - at_v.mean(dtype=np.float64))
        out[f"{prefix}_delta_L_from_T"] = float(L_v.mean(dtype=np.float64) - Lt_v.mean(dtype=np.float64))

    # Foreground and sky-foreground consistency
    if fg.any():
        fg_L_med = float(np.median(lab[..., 0][fg]))
        fg_a_med = float(np.median(lab[..., 1][fg]))
        fg_b_med = float(np.median(lab[..., 2][fg]))
        out["fg_L_median"] = fg_L_med
        out["fg_a_median"] = fg_a_med
        out["fg_b_median"] = fg_b_med
        if sky_all.any():
            sky_L_med = float(np.median(lab[..., 0][sky_all]))
            sky_a_med = float(np.median(lab[..., 1][sky_all]))
            sky_b_med = float(np.median(lab[..., 2][sky_all]))
            out["sky_fg_delta_L"] = float(sky_L_med - fg_L_med)
            out["sky_fg_delta_a"] = float(sky_a_med - fg_a_med)
            out["sky_fg_delta_b"] = float(sky_b_med - fg_b_med)
            out["sky_fg_delta_E"] = float(
                math.sqrt((sky_L_med - fg_L_med) ** 2 + (sky_a_med - fg_a_med) ** 2 + (sky_b_med - fg_b_med) ** 2)
            )
        else:
            out["sky_fg_delta_L"] = None
            out["sky_fg_delta_a"] = None
            out["sky_fg_delta_b"] = None
            out["sky_fg_delta_E"] = None
    else:
        for k in ("fg_L_median", "fg_a_median", "fg_b_median",
                  "sky_fg_delta_L", "sky_fg_delta_a", "sky_fg_delta_b", "sky_fg_delta_E"):
            out[k] = None
    return out


def compute_original_cloud_structure(
    orig_u8: np.ndarray,
    sky_mask: np.ndarray,
    cloud_mask: np.ndarray,
    ui_mask: np.ndarray,
) -> dict[str, float | int | None]:
    """Quantify original sky/cloud texture & coverage BEFORE generation (for Q6)."""
    valid = ~ui_mask
    sky_all = sky_mask & valid
    cld = cloud_mask & valid
    if not sky_all.any():
        return {
            "orig_sky_pixels": 0,
            "orig_sky_fraction": 0.0,
            "orig_cloud_pixels": 0,
            "orig_cloud_in_sky_ratio": None,
            "orig_sky_L_std": None,
            "orig_sky_b_mean": None,
            "orig_sky_grad_mean": None,
        }
    lab = rgb_to_lab(orig_u8)
    L = lab[..., 0]
    gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    grad = np.hypot(gx, gy)
    return {
        "orig_sky_pixels": int(sky_all.sum()),
        "orig_sky_fraction": float(sky_all.sum() / max(1, int(valid.sum()))),
        "orig_cloud_pixels": int(cld.sum()),
        "orig_cloud_in_sky_ratio": float((cld & sky_all).sum() / max(1, int(sky_all.sum()))),
        "orig_sky_L_std": float(L[sky_all].std(dtype=np.float64)),
        "orig_sky_b_mean": float(lab[..., 2][sky_all].mean(dtype=np.float64)),
        "orig_sky_grad_mean": float(grad[sky_all].mean(dtype=np.float64)),
    }


class IndependentTwilightCLIP:
    """Frozen StreetCLIP (CLIPModel) scorer using locked evaluation prompts strictly
    disjoint from R7.0-R7.3 generation prompts."""

    def __init__(self, models_runtime: Any, base_cfg: dict[str, Any], prompt_groups: dict[str, list[str]]):
        from transformers import CLIPModel, CLIPProcessor
        from geocera.models.preprocess import PreprocessSpec, prepare_image

        self.torch = models_runtime.torch
        self._prepare = prepare_image
        self.model = models_runtime.frozen("streetclip", CLIPModel)
        processor = models_runtime.processor("streetclip", CLIPProcessor)
        pre = processor.image_processor
        self.spec = PreprocessSpec(
            tuple(base_cfg["preprocess"]["streetclip"]),
            tuple(pre.image_mean),
            tuple(pre.image_std),
        )
        self.groups: dict[str, tuple[int, int]] = {}
        flat_prompts: list[str] = []
        for gname in ("twilight_natural", "daytime_midday", "artificial_orange", "blue_hour_cool"):
            plist = list(prompt_groups[gname])
            start = len(flat_prompts)
            flat_prompts.extend(plist)
            self.groups[gname] = (start, len(flat_prompts))
        tokens = processor.tokenizer(
            flat_prompts, padding=True, truncation=False, return_tensors="pt"
        ).to("cuda")
        max_pos = self.model.config.text_config.max_position_embeddings
        if tokens.input_ids.shape[1] > max_pos:
            raise ValueError(f"Evaluation CLIP prompt exceeds token limit {max_pos}")
        with self.torch.inference_mode():
            self.text_embeds = self._unit(self.model.get_text_features(**tokens))

    def _unit(self, features: Any) -> Any:
        norms = self.torch.linalg.vector_norm(features, dim=-1, keepdim=True)
        if not self.torch.isfinite(features).all() or (norms <= 0).any():
            raise ValueError("StreetCLIP returned invalid embeddings")
        return features / norms

    def score_image(self, rgb_u8: np.ndarray) -> dict[str, float]:
        tensor = self.torch.from_numpy(
            np.stack([self._prepare(rgb_u8, self.spec)])
        ).to("cuda")
        with self.torch.inference_mode():
            img = self._unit(self.model.get_image_features(pixel_values=tensor))
            sims = (img @ self.text_embeds.T)[0].cpu().numpy().astype(np.float64)
        if not np.isfinite(sims).all():
            raise ValueError("Nonfinite CLIP similarity")
        out: dict[str, float] = {}
        for gname, (s, e) in self.groups.items():
            out[f"clip_{gname}_mean"] = float(sims[s:e].mean())
        out["clip_twilight_minus_day"] = float(out["clip_twilight_natural_mean"] - out["clip_daytime_midday_mean"])
        out["clip_natural_minus_artificial"] = float(
            out["clip_twilight_natural_mean"] - out["clip_artificial_orange_mean"]
        )
        return out


def exact_sign_test_pvalue(wins: int, losses: int) -> float | None:
    """Exact two-sided binomial sign test p-value (scipy-free)."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def aggregate_per_source_paired(
    rows: list[dict[str, Any]],
    variant: str,
    baseline: str,
    metric: str,
    subset_ids: list[str] | None = None,
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Aggregate 3 replicates per source image BEFORE statistical inference.

    Strictly avoids treating 30 slot-seed pairs as 30 independent sources:
      - Unit of inference = source image (`n_sources`).
      - Seed-level counts (`n_seed_pairs`) are reported strictly as descriptive.
    """
    allowed = set(subset_ids) if subset_ids is not None else None
    by_key: dict[tuple[str, str, int], float] = {}
    sources: set[str] = set()
    for r in rows:
        sid = str(r["sample_id"])
        if allowed is not None and sid not in allowed:
            continue
        v = r.get(metric)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            continue
        by_key[(str(r["variant"]), sid, int(r["replicate"]))] = float(v)
        sources.add(sid)

    src_deltas: list[float] = []
    src_var_means: list[float] = []
    src_base_means: list[float] = []
    src_var_stds: list[float] = []
    seed_deltas: list[float] = []
    per_source_detail: dict[str, dict[str, float]] = {}

    for sid in sorted(sources):
        v_vals = []
        b_vals = []
        d_vals = []
        for rep in (0, 1, 2):
            vk = (variant, sid, rep)
            bk = (baseline, sid, rep)
            if vk in by_key and bk in by_key:
                vv = by_key[vk]
                bv = by_key[bk]
                v_vals.append(vv)
                b_vals.append(bv)
                d_vals.append(vv - bv)
                seed_deltas.append(vv - bv)
        if not d_vals:
            continue
        arr_v = np.asarray(v_vals, dtype=np.float64)
        arr_b = np.asarray(b_vals, dtype=np.float64)
        arr_d = np.asarray(d_vals, dtype=np.float64)
        src_var_means.append(float(arr_v.mean()))
        src_base_means.append(float(arr_b.mean()))
        src_var_stds.append(float(arr_v.std(ddof=0)))
        src_deltas.append(float(arr_d.mean()))
        per_source_detail[sid] = {
            "variant_mean": float(arr_v.mean()),
            "variant_std": float(arr_v.std(ddof=0)),
            "variant_median": float(np.median(arr_v)),
            "baseline_mean": float(arr_b.mean()),
            "delta_mean": float(arr_d.mean()),
            "delta_median": float(np.median(arr_d)),
            "n_seeds": len(d_vals),
        }

    n_src = len(src_deltas)
    if n_src == 0:
        return {
            "variant": variant,
            "baseline": baseline,
            "metric": metric,
            "n_sources": 0,
            "n_seed_pairs": 0,
            "variant_source_mean": None,
            "variant_source_std": None,
            "variant_source_median": None,
            "within_source_seed_std_mean": None,
            "delta_source_mean": None,
            "delta_source_std": None,
            "delta_source_median": None,
            "delta_source_min": None,
            "delta_source_max": None,
            "source_wins": 0,
            "source_ties": 0,
            "source_losses": 0,
            "source_sign_p": None,
            "seed_wins_descriptive": 0,
            "seed_ties_descriptive": 0,
            "seed_losses_descriptive": 0,
            "per_source": {},
        }

    arr_sd = np.asarray(src_deltas, dtype=np.float64)
    arr_vm = np.asarray(src_var_means, dtype=np.float64)
    arr_vs = np.asarray(src_var_stds, dtype=np.float64)
    s_wins = int(np.sum(arr_sd > tie_eps))
    s_losses = int(np.sum(arr_sd < -tie_eps))
    s_ties = n_src - s_wins - s_losses

    arr_kd = np.asarray(seed_deltas, dtype=np.float64)
    k_wins = int(np.sum(arr_kd > tie_eps))
    k_losses = int(np.sum(arr_kd < -tie_eps))
    k_ties = len(seed_deltas) - k_wins - k_losses

    return {
        "variant": variant,
        "baseline": baseline,
        "metric": metric,
        "n_sources": n_src,
        "n_seed_pairs": len(seed_deltas),
        "variant_source_mean": float(arr_vm.mean()),
        "variant_source_std": float(arr_vm.std(ddof=0)),
        "variant_source_median": float(np.median(arr_vm)),
        "within_source_seed_std_mean": float(arr_vs.mean()),
        "delta_source_mean": float(arr_sd.mean()),
        "delta_source_std": float(arr_sd.std(ddof=0)),
        "delta_source_median": float(np.median(arr_sd)),
        "delta_source_min": float(arr_sd.min()),
        "delta_source_max": float(arr_sd.max()),
        "source_wins": s_wins,
        "source_ties": s_ties,
        "source_losses": s_losses,
        "source_sign_p": exact_sign_test_pvalue(s_wins, s_losses),
        "seed_wins_descriptive": k_wins,
        "seed_ties_descriptive": k_ties,
        "seed_losses_descriptive": k_losses,
        "per_source": per_source_detail,
    }
