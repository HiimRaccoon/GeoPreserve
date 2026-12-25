"""Experimental Phase 5 Round 8.1: Overcast Prompt x CFG Sensitivity & Seed Robustness.

Pure scipy-free helpers for:
  - Locked protocol config loading and R4.2 Condition-A diffusion resolution
  - Deterministic 10-slot x 3-replicate seed derivation (`seed 0 = R4.2 locked seed`,
    `seeds 1..2` via `geocera.randomness.child_seed(42, 'round8-1-overcast-seed', [sample_id, slot_id, rep])`)
  - Content-addressed proposal cache keys (matching core R4.2 bit-exact for A8.0)
  - Locked Overcast CIELAB, cloud coverage proxy, cloud structure, texture preservation,
    foreground directional shadow contrast proxy, and K/L/R-sky/R-nonsky zone diagnostics
  - Frozen independent StreetCLIP Overcast-Sunny and Natural-Artificial scorer
  - Source-aggregated 3x3 factorial (Prompt x CFG) decomposition, exact paired sign tests,
    and leave-one-source-out sensitivity analysis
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
from geocera.experimental.round7 import exact_sign_test_pvalue, rgb_to_lab, round7_proposal_key
from geocera.randomness import child_seed

SKY_LABELS = frozenset({"sky", "cloud"})
KEEP_CODE = 0
LIGHT_CODE = 1
INPAINT_CODE = 2

R81_PROMPTS = ("P0", "P1", "P2")
R81_CFGS = (4.0, 6.5, 9.0)
R81_VARIANTS = ("A8.0", "A8.1", "A8.2", "A8.3", "A8.4", "A8.5", "A8.6", "A8.7", "A8.8")
R81_FACTORIAL_GRID = {
    ("P0", 4.0): "A8.1", ("P0", 6.5): "A8.0", ("P0", 9.0): "A8.2",
    ("P1", 4.0): "A8.3", ("P1", 6.5): "A8.4", ("P1", 9.0): "A8.5",
    ("P2", 4.0): "A8.6", ("P2", 6.5): "A8.7", ("P2", 9.0): "A8.8",
}
R81_ALGORITHM_VERSION = "r8.1-overcast-prompt-cfg-v1"


def load_round8_1_config(path: Path | str) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["variants"].keys()) != R81_VARIANTS:
        raise ValueError(f"Expected variants {R81_VARIANTS}, got {tuple(cfg['variants'].keys())}")
    if tuple(cfg["prompts"].keys()) != R81_PROMPTS:
        raise ValueError(f"Expected prompts {R81_PROMPTS}, got {tuple(cfg['prompts'].keys())}")
    return cfg


def resolve_r81_variant_diffusion(
    r42_science: dict[str, Any],
    r81_cfg: dict[str, Any],
    variant: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str, dict[str, Any]]:
    """Resolve SD1.5 + ControlNet settings for a Round 8.1 variant on Condition A.

    Strictly inherits prefix, suffix, common negative, Condition-A negative, global
    depth_scale=0.85, gain=0.80, scheduler, and 50 steps from verified core R4.2
    (`configs/r42.json`), modifying ONLY Condition A's positive prompt and CFG.
    """
    if variant not in r81_cfg["variants"]:
        raise ValueError(f"Unknown Round 8.1 variant: {variant}")
    fixed = r81_cfg["fixed_r42_condition_a"]
    vspec = r81_cfg["variants"][variant]
    code = fixed["condition"]
    prompt_id = str(vspec["prompt_id"])
    pos_clause = str(r81_cfg["prompts"][prompt_id]["positive"])
    neg_clause = str(fixed["negative"])

    science_copy = deepcopy(r42_science)
    science_copy["generation"]["prompts"][code] = {
        "positive": pos_clause,
        "negative": neg_clause,
    }
    diff = resolved_diffusion(science_copy, code)
    cond = dict(diff["conditions"][code])
    if abs(float(cond["depth_scale"]) - float(fixed["depth_scale"])) > 1e-9:
        raise ValueError(f"Condition {code} depth_scale mismatch: {cond['depth_scale']} vs {fixed['depth_scale']}")
    if abs(float(cond["gain"]) - float(fixed["gain"])) > 1e-9:
        raise ValueError(f"Condition {code} gain mismatch: {cond['gain']} vs {fixed['gain']}")
    if int(diff["steps"]) != int(fixed["steps"]):
        raise ValueError(f"Steps mismatch: {diff['steps']} vs {fixed['steps']}")

    # Preserve exact R4.2 CFG value type when unchanged (6.5) so A8.0 matches R4.2 cache key bit-exact
    if abs(float(vspec["cfg"]) - float(cond["cfg"])) > 1e-9:
        cond["cfg"] = float(vspec["cfg"])
    diff["conditions"][code] = cond

    full_positive = " ".join((diff["prefix"], cond["prompt"], diff["suffix"]))
    full_negative = diff["negative"]
    return diff, cond, full_positive, full_negative, {**vspec, "prompt_clause": pos_clause}


def derive_round8_1_seeds(
    sample_rows: list[dict[str, Any]],
    r81_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministically build the 10-slot (A01-A10) x 3-replicate seed manifest.

    - replicate 0: exact locked `noise_seed` of each slot from R4.2 (`sample.jsonl`)
    - replicate 1, 2: `child_seed(42, 'round8-1-overcast-seed', [sample_id, slot_id, replicate])`
    """
    scfg = r81_cfg["seeds"]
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


def round8_1_proposal_key(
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
) -> tuple[str, dict[str, Any], bool]:
    """Content-addressed proposal cache key sensitive to prompt, negative, CFG, and seed.

    Uses the exact core R4.2 schema (`round7_proposal_key` -> `algorithm_version='r4.2-v1'`),
    so A8.0 (P0, CFG=6.5) matches verified R4.2 proposals bit-exact while every distinct
    `(prompt, cfg, seed)` maps to a strictly disjoint key.
    """
    key, deps = round7_proposal_key(
        r42_science=r42_science,
        diffusion=diffusion,
        condition_cfg=condition_cfg,
        full_positive=full_positive,
        full_negative=full_negative,
        strength_map_hash=strength_map_hash,
        executed_condition=executed_condition,
        gain=gain,
        noise_seed=noise_seed,
        depth_sha256=depth_sha256,
        base_pixel_hash=base_pixel_hash,
        model_lock_hash=model_lock_hash,
    )
    r42_cond = r42_science["diffusion"]["conditions"][executed_condition]
    r42_prompt = " ".join((
        r42_science["diffusion"]["prefix"],
        r42_science["generation"]["prompts"][executed_condition]["positive"],
        r42_science["diffusion"]["suffix"],
    ))
    is_r42_equiv = (
        full_positive == r42_prompt
        and abs(float(condition_cfg["cfg"]) - float(r42_cond["cfg"])) < 1e-9
        and abs(float(condition_cfg["depth_scale"]) - float(r42_cond["depth_scale"])) < 1e-9
    )
    return key, deps, is_r42_equiv


def _box_blur_5(img: np.ndarray) -> np.ndarray:
    """Fast separable 5x5 reflect-padded box blur (pure numpy, scipy-free)."""
    p = np.pad(img.astype(np.float32), ((2, 2), (0, 0)), mode="reflect")
    v = (p[0:-4] + p[1:-3] + p[2:-2] + p[3:-1] + p[4:]) / np.float32(5.0)
    q = np.pad(v, ((0, 0), (2, 2)), mode="reflect")
    return ((q[:, 0:-4] + q[:, 1:-3] + q[:, 2:-2] + q[:, 3:-1] + q[:, 4:]) / np.float32(5.0)).astype(np.float32)


def _laplacian_abs(img: np.ndarray) -> np.ndarray:
    """Pure-numpy 4-neighbor |Laplacian| magnitude."""
    p = np.pad(img.astype(np.float32), 1, mode="reflect")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - np.float32(4.0) * p[1:-1, 1:-1]
    return np.abs(lap)


def _block_local_shadow_contrast(L: np.ndarray, mask: np.ndarray, block_px: int = 64) -> float | None:
    """Median over non-overlapping `block_px x block_px` blocks with >=20% mask coverage
    of within-block P90(L*) - P10(L*). Proxy for local directional shadow contrast."""
    h, w = L.shape
    min_px = max(32, int(0.20 * block_px * block_px))
    vals: list[float] = []
    for y0 in range(0, h, block_px):
        y1 = min(h, y0 + block_px)
        for x0 in range(0, w, block_px):
            x1 = min(w, x0 + block_px)
            sub_m = mask[y0:y1, x0:x1]
            if int(sub_m.sum()) < min_px:
                continue
            sub_l = L[y0:y1, x0:x1][sub_m].astype(np.float64)
            vals.append(float(np.percentile(sub_l, 90) - np.percentile(sub_l, 10)))
    return float(np.median(vals)) if vals else None


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 16:
        return None
    xf = x.astype(np.float64) - float(x.mean(dtype=np.float64))
    yf = y.astype(np.float64) - float(y.mean(dtype=np.float64))
    denom = math.sqrt(float(np.dot(xf, xf)) * float(np.dot(yf, yf)))
    if denom <= 1e-12:
        return None
    return float(np.dot(xf, yf) / denom)


def compute_overcast_and_zone_metrics(
    rgb_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    sky_all: np.ndarray,
    sky_edit: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute locked Overcast CIELAB, cloud coverage & structure proxies, texture
    preservation, foreground shadow contrast proxies, and K/L/R-sky/R-nonsky breakdown."""
    lab = rgb_to_lab(rgb_u8)
    lab_t = rgb_to_lab(ref_t_u8)
    L = lab[..., 0]
    a_ch = lab[..., 1]
    b_ch = lab[..., 2]
    C = np.hypot(a_ch, b_ch)
    Lt = lab_t[..., 0]

    valid = ~ui_mask
    valid_px = max(1, int(valid.sum()))
    sky_a = sky_all & valid
    sky_e = sky_edit & valid
    fg = valid & ~sky_a

    # Gradient and Laplacian on L*
    gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    grad_L = np.hypot(gx, gy)
    lap_syn = _laplacian_abs(L)
    lap_t = _laplacian_abs(Lt)
    hp_syn = L - _box_blur_5(L)
    hp_t = Lt - _box_blur_5(Lt)

    out: dict[str, Any] = {
        "sky_pixels": int(sky_a.sum()),
        "sky_fraction": float(sky_a.sum() / valid_px),
        "sky_edit_pixels": int(sky_e.sum()),
        "sky_edit_fraction": float(sky_e.sum() / valid_px),
        "has_editable_sky": bool(sky_e.any()),
    }

    blue_b_max = float(thresholds["blue_sky_b_max"])
    blue_c_min = float(thresholds["blue_sky_chroma_min"])
    cloud_c_max = float(thresholds["cloud_chroma_max"])
    cloud_b_min = float(thresholds["cloud_b_min"])
    dark_L_max = float(thresholds["dark_shadow_L_max"])
    block_px = int(thresholds["shadow_block_px"])

    for prefix, m in (("sky", sky_a), ("sky_edit", sky_e)):
        if not m.any():
            for k in (
                "L_mean", "L_std", "L_iqr", "a_mean", "b_mean", "C_mean", "C_p90",
                "blue_sky_frac", "cloud_coverage_proxy", "cloud_structure_energy",
                "laplacian_ratio", "delta_L_from_T", "delta_b_from_T", "delta_C_from_T",
            ):
                out[f"{prefix}_{k}"] = None
            continue
        Lv = L[m].astype(np.float64)
        av = a_ch[m].astype(np.float64)
        bv = b_ch[m].astype(np.float64)
        Cv = C[m].astype(np.float64)
        Ltv = Lt[m].astype(np.float64)
        btv = lab_t[..., 2][m].astype(np.float64)
        Ctv = np.hypot(lab_t[..., 1][m], lab_t[..., 2][m]).astype(np.float64)

        blue = (bv < blue_b_max) & (Cv > blue_c_min)
        cloud = (Cv <= cloud_c_max) & (bv >= cloud_b_min)
        lap_ref = float(lap_t[m].mean(dtype=np.float64))
        lap_cur = float(lap_syn[m].mean(dtype=np.float64))

        out[f"{prefix}_L_mean"] = float(Lv.mean())
        out[f"{prefix}_L_std"] = float(Lv.std())
        out[f"{prefix}_L_iqr"] = float(np.percentile(Lv, 75) - np.percentile(Lv, 25))
        out[f"{prefix}_a_mean"] = float(av.mean())
        out[f"{prefix}_b_mean"] = float(bv.mean())
        out[f"{prefix}_C_mean"] = float(Cv.mean())
        out[f"{prefix}_C_p90"] = float(np.percentile(Cv, 90))
        out[f"{prefix}_blue_sky_frac"] = float(blue.mean())
        out[f"{prefix}_cloud_coverage_proxy"] = float(cloud.mean())
        out[f"{prefix}_cloud_structure_energy"] = float(grad_L[m].mean(dtype=np.float64))
        out[f"{prefix}_laplacian_ratio"] = float(lap_cur / lap_ref) if lap_ref > 1e-6 else None
        out[f"{prefix}_delta_L_from_T"] = float(Lv.mean() - Ltv.mean())
        out[f"{prefix}_delta_b_from_T"] = float(bv.mean() - btv.mean())
        out[f"{prefix}_delta_C_from_T"] = float(Cv.mean() - Ctv.mean())

    # Sky-foreground illumination consistency & foreground directional shadow contrast proxy
    if fg.any():
        fg_L = L[fg].astype(np.float64)
        fg_Lt = Lt[fg].astype(np.float64)
        fg_L_med = float(np.median(fg_L))
        fg_a_med = float(np.median(a_ch[fg].astype(np.float64)))
        fg_b_med = float(np.median(b_ch[fg].astype(np.float64)))
        out["fg_L_median"] = fg_L_med
        out["fg_a_median"] = fg_a_med
        out["fg_b_median"] = fg_b_med
        fg_sh = float(np.percentile(fg_L, 90) - np.percentile(fg_L, 10))
        fg_sh_t = float(np.percentile(fg_Lt, 90) - np.percentile(fg_Lt, 10))
        out["fg_shadow_contrast_p90_p10"] = fg_sh
        out["fg_delta_shadow_contrast_vs_T"] = float(fg_sh - fg_sh_t)
        loc_syn = _block_local_shadow_contrast(L, fg, block_px=block_px)
        loc_t = _block_local_shadow_contrast(Lt, fg, block_px=block_px)
        out["fg_local_shadow_contrast"] = loc_syn
        out["fg_delta_local_shadow_vs_T"] = (
            float(loc_syn - loc_t) if (loc_syn is not None and loc_t is not None) else None
        )
        out["fg_dark_shadow_frac"] = float((fg_L < dark_L_max).mean())
        out["fg_highpass_corr"] = _pearson_corr(hp_syn[fg], hp_t[fg])
        if sky_a.any():
            sky_L_med = float(np.median(L[sky_a].astype(np.float64)))
            sky_a_med = float(np.median(a_ch[sky_a].astype(np.float64)))
            sky_b_med = float(np.median(b_ch[sky_a].astype(np.float64)))
            out["sky_fg_delta_L"] = float(sky_L_med - fg_L_med)
            out["sky_fg_delta_b"] = float(sky_b_med - fg_b_med)
            out["sky_fg_delta_E"] = float(
                math.sqrt((sky_L_med - fg_L_med) ** 2 + (sky_a_med - fg_a_med) ** 2 + (sky_b_med - fg_b_med) ** 2)
            )
        else:
            out["sky_fg_delta_L"] = None
            out["sky_fg_delta_b"] = None
            out["sky_fg_delta_E"] = None
    else:
        for k in (
            "fg_L_median", "fg_a_median", "fg_b_median",
            "fg_shadow_contrast_p90_p10", "fg_delta_shadow_contrast_vs_T",
            "fg_local_shadow_contrast", "fg_delta_local_shadow_vs_T",
            "fg_dark_shadow_frac", "fg_highpass_corr",
            "sky_fg_delta_L", "sky_fg_delta_b", "sky_fg_delta_E",
        ):
            out[k] = None

    # Permission-zone breakdown: K, L, R_sky, R_nonsky
    syn_f = rgb_u8.astype(np.float32) / np.float32(255.0)
    ref_f = ref_t_u8.astype(np.float32) / np.float32(255.0)
    rgb_diff = np.abs(syn_f - ref_f).mean(axis=-1)
    changed = np.any(rgb_u8 != ref_t_u8, axis=-1)
    zones = {
        "K": (caps == KEEP_CODE) & valid,
        "L": (caps == LIGHT_CODE) & valid,
        "R_sky": sky_e,
        "R_nonsky": (caps == INPAINT_CODE) & valid & ~sky_a,
    }
    fg_dark_total = int(((L < dark_L_max) & fg).sum())
    for zname, zm in zones.items():
        zpx = int(zm.sum())
        out[f"zone_{zname}_area_frac"] = float(zpx / valid_px)
        if zpx == 0:
            out[f"zone_{zname}_rgb_mae_vs_T"] = None
            out[f"zone_{zname}_luma_mae_vs_T"] = None
            out[f"zone_{zname}_changed_frac"] = None
            out[f"zone_{zname}_shadow_contrast"] = None
            out[f"zone_{zname}_delta_shadow_vs_T"] = None
            out[f"zone_{zname}_dark_shadow_frac"] = None
            out[f"zone_{zname}_share_of_fg_dark"] = 0.0
            continue
        Lz = L[zm].astype(np.float64)
        Ltz = Lt[zm].astype(np.float64)
        sh_z = float(np.percentile(Lz, 90) - np.percentile(Lz, 10))
        sh_tz = float(np.percentile(Ltz, 90) - np.percentile(Ltz, 10))
        dark_z = Lz < dark_L_max
        out[f"zone_{zname}_rgb_mae_vs_T"] = float(rgb_diff[zm].mean(dtype=np.float64))
        out[f"zone_{zname}_luma_mae_vs_T"] = float(np.abs(Lz - Ltz).mean())
        out[f"zone_{zname}_changed_frac"] = float(changed[zm].mean(dtype=np.float64))
        out[f"zone_{zname}_shadow_contrast"] = sh_z
        out[f"zone_{zname}_delta_shadow_vs_T"] = float(sh_z - sh_tz)
        out[f"zone_{zname}_dark_shadow_frac"] = float(dark_z.mean())
        out[f"zone_{zname}_share_of_fg_dark"] = (
            float(((L < dark_L_max) & zm & fg).sum() / fg_dark_total) if fg_dark_total > 0 else 0.0
        )
    return out


class IndependentOvercastCLIP:
    """Frozen StreetCLIP scorer using locked Overcast evaluation prompts strictly
    disjoint from P0/P1/P2 generation prompts."""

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
        for gname in ("overcast_natural", "sunny_clear", "artificial_overcast"):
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
        out["clip_overcast_minus_sunny"] = float(out["clip_overcast_natural_mean"] - out["clip_sunny_clear_mean"])
        out["clip_natural_minus_artificial"] = float(
            out["clip_overcast_natural_mean"] - out["clip_artificial_overcast_mean"]
        )
        return out


def compute_factorial_prompt_x_cfg(
    rows: list[dict[str, Any]],
    metric: str,
    subset_ids: list[str],
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute source-aggregated 3x3 repeated-measures factorial decomposition
    for Prompt in {P0, P1, P2} x CFG in {4.0, 6.5, 9.0}.

    Unit of inference = source image (`n_sources`). Never treats 3 seeds as independent.
    """
    allowed = set(subset_ids)
    by_sv: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        sid = str(r["sample_id"])
        v = str(r["variant"])
        if sid not in allowed or v not in R81_FACTORIAL_GRID.values():
            continue
        val = r.get(metric)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            continue
        by_sv.setdefault((sid, v), []).append(float(val))

    valid_sources = [
        sid for sid in sorted(allowed)
        if all((sid, R81_FACTORIAL_GRID[(p, c)]) in by_sv for p in R81_PROMPTS for c in R81_CFGS)
    ]
    n = len(valid_sources)
    if n == 0:
        return {"metric": metric, "n_sources": 0}

    # Cube shape: (n_sources, 3_prompt, 3_cfg)
    cube = np.zeros((n, 3, 3), dtype=np.float64)
    for si, sid in enumerate(valid_sources):
        for pi, p in enumerate(R81_PROMPTS):
            for ci, c in enumerate(R81_CFGS):
                cube[si, pi, ci] = float(np.mean(by_sv[(sid, R81_FACTORIAL_GRID[(p, c)])]))

    src_mean = cube.mean(axis=(1, 2), keepdims=True)
    grand = cube.mean()
    p_means = cube.mean(axis=(0, 2))   # (3,) P0, P1, P2
    c_means = cube.mean(axis=(0, 1))   # (3,) 4.0, 6.5, 9.0
    cell_means = cube.mean(axis=0)     # (3, 3)

    ss_prompt = float(n * 3 * np.sum((p_means - grand) ** 2))
    ss_cfg = float(n * 3 * np.sum((c_means - grand) ** 2))
    inter_mat = cell_means - p_means[:, None] - c_means[None, :] + grand
    ss_inter = float(n * np.sum(inter_mat ** 2))
    ss_within = float(np.sum((cube - src_mean) ** 2))
    ss_err = max(0.0, ss_within - ss_prompt - ss_cfg - ss_inter)

    def _contrast(vec: np.ndarray) -> dict[str, Any]:
        mean_v = float(vec.mean())
        std_v = float(vec.std(ddof=1)) if vec.size > 1 else 0.0
        med_v = float(np.median(vec))
        dz = float(mean_v / std_v) if std_v > 1e-12 else 0.0
        wins = int(np.sum(vec > tie_eps))
        losses = int(np.sum(vec < -tie_eps))
        ties = int(vec.size - wins - losses)
        return {
            "mean": mean_v, "std": std_v, "median": med_v, "cohens_dz": dz,
            "wins": wins, "ties": ties, "losses": losses,
            "sign_p": exact_sign_test_pvalue(wins, losses),
        }

    p0_src, p1_src, p2_src = cube[:, 0, :].mean(axis=1), cube[:, 1, :].mean(axis=1), cube[:, 2, :].mean(axis=1)
    c4_src, c65_src, c9_src = cube[:, :, 0].mean(axis=1), cube[:, :, 1].mean(axis=1), cube[:, :, 2].mean(axis=1)
    # Interaction: does prompt gain (P1-P0) or (P2-P0) change from CFG=4.0 to CFG=9.0?
    p1_p0_at_c4 = cube[:, 1, 0] - cube[:, 0, 0]
    p1_p0_at_c9 = cube[:, 1, 2] - cube[:, 0, 2]
    p2_p0_at_c4 = cube[:, 2, 0] - cube[:, 0, 0]
    p2_p0_at_c9 = cube[:, 2, 2] - cube[:, 0, 2]

    return {
        "metric": metric,
        "n_sources": n,
        "marginal_P0": float(p_means[0]), "marginal_P1": float(p_means[1]), "marginal_P2": float(p_means[2]),
        "marginal_cfg4": float(c_means[0]), "marginal_cfg65": float(c_means[1]), "marginal_cfg9": float(c_means[2]),
        "ss_prompt": ss_prompt, "ss_cfg": ss_cfg, "ss_interaction": ss_inter, "ss_within_error": ss_err,
        "eta2_within_prompt": float(ss_prompt / ss_within) if ss_within > 1e-12 else 0.0,
        "eta2_within_cfg": float(ss_cfg / ss_within) if ss_within > 1e-12 else 0.0,
        "eta2_within_interaction": float(ss_inter / ss_within) if ss_within > 1e-12 else 0.0,
        "P1_minus_P0": _contrast(p1_src - p0_src),
        "P2_minus_P0": _contrast(p2_src - p0_src),
        "P2_minus_P1": _contrast(p2_src - p1_src),
        "cfg9_minus_cfg4": _contrast(c9_src - c4_src),
        "cfg9_minus_cfg65": _contrast(c9_src - c65_src),
        "cfg4_minus_cfg65": _contrast(c4_src - c65_src),
        "inter_P1_vs_P0_cfg9_vs_4": _contrast(p1_p0_at_c9 - p1_p0_at_c4),
        "inter_P2_vs_P0_cfg9_vs_4": _contrast(p2_p0_at_c9 - p2_p0_at_c4),
    }


def compute_leave_one_source_out(
    per_source_deltas: dict[str, float],
) -> list[dict[str, Any]]:
    """Compute exact leave-one-source-out mean/median and per-source share of total delta."""
    sids = sorted(per_source_deltas.keys())
    vals = np.asarray([per_source_deltas[s] for s in sids], dtype=np.float64)
    full_mean = float(vals.mean()) if vals.size else 0.0
    total_sum = float(vals.sum())
    rows: list[dict[str, Any]] = []
    for idx, sid in enumerate(sids):
        rem = np.delete(vals, idx)
        rows.append({
            "omitted_sample_id": sid,
            "source_delta": float(vals[idx]),
            "share_of_total_delta": float(vals[idx] / total_sum) if abs(total_sum) > 1e-12 else None,
            "full_mean": full_mean,
            "loo_mean": float(rem.mean()) if rem.size else None,
            "loo_median": float(np.median(rem)) if rem.size else None,
            "mean_shift_when_omitted": float((rem.mean() - full_mean) if rem.size else 0.0),
        })
    return rows
