"""Experimental Phase 5 Round 8: CFG Sensitivity & Spatial ControlNet Conditioning.

Pure helpers for:
  - Locked protocol config loading and R7.2-inherited condition-C diffusion resolution
  - Exact M_sky = (sky U cloud) intersect R (excluding K, L, UI) construction & pad-to-8
  - Multi-resolution AreaResize spatial ControlNet residual modulation without double scaling
  - Per-block, per-timestep, per-CFG-branch ControlNet residual RMS & (cond-uncond) diagnostics
  - Content-addressed cache key with verified empty-sky-mask equivalence
  - Non-sky & sky-foreground boundary preservation metrics (scipy-free)
  - Source-aggregated 3x3 factorial main/interaction effects & exact paired inference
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
from geocera.experimental.round7 import exact_sign_test_pvalue, round7_proposal_key

SKY_LABELS = frozenset({"sky", "cloud"})
INPAINT_CODE = 2

R8_VARIANTS = ("R8.0", "R8.1", "R8.2", "R8.3", "R8.4", "R8.5", "R8.6", "R8.7", "R8.8", "R8.9")
R8_FACTORIAL_GRID = {
    (4.0, 1.0): "R8.1", (4.0, 0.5): "R8.2", (4.0, 0.0): "R8.3",
    (7.0, 1.0): "R8.0", (7.0, 0.5): "R8.4", (7.0, 0.0): "R8.5",
    (10.0, 1.0): "R8.6", (10.0, 0.5): "R8.7", (10.0, 0.0): "R8.8",
}
R8_ALGORITHM_VERSION = "r8-cfg-spatial-controlnet-v1"


def load_round8_config(path: Path | str) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["variants"].keys()) != R8_VARIANTS:
        raise ValueError(f"Expected variants {R8_VARIANTS}, got {tuple(cfg['variants'].keys())}")
    return cfg


def resolve_r8_variant_diffusion(
    r42_science: dict[str, Any],
    r8_cfg: dict[str, Any],
    variant: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str, dict[str, Any]]:
    """Resolve diffusion settings for a Round 8 variant inheriting R7.2 prompts & core R4.2."""
    if variant not in r8_cfg["variants"]:
        raise ValueError(f"Unknown Round 8 variant: {variant}")
    fixed = r8_cfg["fixed_condition_c"]
    vspec = r8_cfg["variants"][variant]
    code = fixed["condition"]
    science_copy = deepcopy(r42_science)
    science_copy["generation"]["prompts"][code] = {
        "positive": fixed["positive"],
        "negative": fixed["negative"],
    }
    diff = resolved_diffusion(science_copy, code)
    cond = dict(diff["conditions"][code])
    cond["cfg"] = float(vspec["cfg"])
    # IMPORTANT: conditioning_scale passed to pipe.controlnet() is `non_sky_depth_scale`
    # (0.90 for R8.0-R8.8, 0.45 for R8.9). Spatial modulation then multiplies ONLY by
    # `[1 - (1 - rho) * M_l]` so there is NEVER double scaling!
    cond["depth_scale"] = float(vspec["non_sky_depth_scale"])
    diff["conditions"][code] = cond

    if int(diff["steps"]) != int(fixed["steps"]):
        raise ValueError(f"Steps mismatch: {diff['steps']} vs {fixed['steps']}")
    full_positive = " ".join((diff["prefix"], cond["prompt"], diff["suffix"]))
    full_negative = diff["negative"]
    return diff, cond, full_positive, full_negative, vspec


def build_sky_inpaint_mask(
    objects: np.ndarray,
    labels: list[str],
    caps: np.ndarray,
    ui_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build native-resolution sky masks:
      - sky_all = (sky U cloud) & ~ui
      - M_sky   = (sky U cloud) & (caps == INPAINT) & ~ui   (strictly excludes K, L, UI)
    """
    shape = caps.shape
    sky_idx = [i for i, lbl in enumerate(labels) if lbl in SKY_LABELS]
    raw_sky = objects[sky_idx].any(axis=0) if sky_idx else np.zeros(shape, dtype=bool)
    sky_all = raw_sky & ~ui_mask
    m_sky = sky_all & (caps == INPAINT_CODE)
    return sky_all, m_sky


def pad_mask_to_8(mask_bool: np.ndarray) -> np.ndarray:
    """Zero-pad bottom/right to multiple of 8, matching `diffusion._pad_inputs`."""
    h, w = mask_bool.shape
    pad = ((0, -h % 8), (0, -w % 8))
    return np.pad(mask_bool.astype(np.float32), pad, mode="constant", constant_values=0.0)


def _weighted_rms_2branch(
    tensor_f32: Any,
    weight_hw: Any,
    weight_sum: float,
) -> tuple[float | None, float | None]:
    """Compute E = sqrt(sum_p w(p) * ||R(p)||^2 / (C * sum_p w(p))) for uncond (idx 0) and cond (idx 1)."""
    if weight_sum <= 1e-8:
        return None, None
    c = float(tensor_f32.shape[1])
    # tensor_f32: (2, C, H, W), weight_hw: (1, 1, H, W)
    sq_sum_c = (tensor_f32 * tensor_f32).sum(dim=1, keepdim=True)  # (2, 1, H, W)
    weighted = (sq_sum_c * weight_hw).sum(dim=(1, 2, 3))           # (2,)
    denom = c * weight_sum
    vals = (weighted / denom).clamp_min(0.0).sqrt().detach().cpu().tolist()
    return float(vals[0]), float(vals[1])


def modulate_controlnet_residuals(
    down_residuals: list[Any] | tuple[Any, ...],
    mid_residual: Any,
    padded_sky_mask_4d: Any,
    rho: float,
    *,
    mask_has_any: bool,
    record_diagnostics: bool = False,
) -> tuple[list[Any], Any, list[dict[str, Any]] | None]:
    """Apply multi-resolution AreaResize spatial ControlNet modulation WITHOUT double scaling.

    Assumes `down_residuals` and `mid_residual` were returned by `pipe.controlnet(..., conditioning_scale=non_sky_scale)`
    (already scaled by 0.90 for R8.0-R8.8, or 0.45 for R8.9).
    Applies ONLY:
      M_l = AreaResize(M_sky_padded, H_l, W_l)
      R'_l(p) = [1 - (1 - rho) * M_l(p)] * R_l(p)
    uniformly across both CFG branches (batch dim 0 and 1).

    When `rho == 1.0` or `not mask_has_any`, returns exact unmodified tensors (bit-exact identity),
    while still computing diagnostics if `record_diagnostics=True`.
    """
    import torch
    import torch.nn.functional as F

    apply_mod = (abs(float(rho) - 1.0) > 1e-12) and bool(mask_has_any)
    mask_cache: dict[tuple[int, int], tuple[Any, float, float]] = {}

    def _get_m_l(h_l: int, w_l: int) -> tuple[Any, float, float]:
        key = (h_l, w_l)
        if key not in mask_cache:
            m_l = F.interpolate(padded_sky_mask_4d, size=(h_l, w_l), mode="area").clamp(0.0, 1.0)
            s_sky = float(m_l.sum().item())
            s_non = float((1.0 - m_l).sum().item())
            mask_cache[key] = (m_l, s_sky, s_non)
        return mask_cache[key]

    diags: list[dict[str, Any]] | None = [] if record_diagnostics else None

    def _process(name: str, r: Any) -> Any:
        h_l, w_l = int(r.shape[-2]), int(r.shape[-1])
        m_l, s_sky, s_non = _get_m_l(h_l, w_l)
        if apply_mod:
            mod = (1.0 - (1.0 - float(rho)) * m_l).to(dtype=r.dtype)
            r_out = r * mod
        else:
            r_out = r
        if record_diagnostics and diags is not None:
            r_pre_f32 = r.float()
            r_post_f32 = r_out.float() if apply_mod else r_pre_f32
            pre_sky_u, pre_sky_c = _weighted_rms_2branch(r_pre_f32, m_l, s_sky)
            pre_non_u, pre_non_c = _weighted_rms_2branch(r_pre_f32, 1.0 - m_l, s_non)
            if apply_mod:
                post_sky_u, post_sky_c = _weighted_rms_2branch(r_post_f32, m_l, s_sky)
                post_non_u, post_non_c = _weighted_rms_2branch(r_post_f32, 1.0 - m_l, s_non)
            else:
                post_sky_u, post_sky_c = pre_sky_u, pre_sky_c
                post_non_u, post_non_c = pre_non_u, pre_non_c
            diags.append({
                "block": name,
                "H": h_l,
                "W": w_l,
                "C": int(r.shape[1]),
                "sky_mass": s_sky,
                "nonsky_mass": s_non,
                "pre_sky_uncond": pre_sky_u,
                "pre_sky_cond": pre_sky_c,
                "post_sky_uncond": post_sky_u,
                "post_sky_cond": post_sky_c,
                "pre_nonsky_uncond": pre_non_u,
                "pre_nonsky_cond": pre_non_c,
                "post_nonsky_uncond": post_non_u,
                "post_nonsky_cond": post_non_c,
            })
        return r_out

    new_down = [_process(f"down_{idx:02d}", r) for idx, r in enumerate(down_residuals)]
    new_mid = _process("mid", mid_residual)
    return new_down, new_mid, diags


def compute_cfg_noise_diagnostics(
    uncond_f32: Any,
    cond_f32: Any,
    lat_sky_mask_4d: Any,
    lat_sky_sum: float,
    lat_nonsky_sum: float,
) -> dict[str, float | None]:
    """Compute RMS of (cond - uncond) noise prediction globally, on sky, and on non-sky latents."""
    delta = cond_f32 - uncond_f32  # (1, 4, H/8, W/8)
    c = float(delta.shape[1])
    rms_all = float((delta * delta).mean().sqrt().item())
    rms_u = float((uncond_f32 * uncond_f32).mean().sqrt().item())
    rms_c = float((cond_f32 * cond_f32).mean().sqrt().item())
    sq_c = (delta * delta).sum(dim=1, keepdim=True)
    rms_sky = (
        float(((sq_c * lat_sky_mask_4d).sum() / (c * lat_sky_sum)).clamp_min(0.0).sqrt().item())
        if lat_sky_sum > 1e-8 else None
    )
    rms_non = (
        float(((sq_c * (1.0 - lat_sky_mask_4d)).sum() / (c * lat_nonsky_sum)).clamp_min(0.0).sqrt().item())
        if lat_nonsky_sum > 1e-8 else None
    )
    return {
        "rms_eps_delta_all": rms_all,
        "rms_eps_delta_sky": rms_sky,
        "rms_eps_delta_nonsky": rms_non,
        "rms_eps_uncond": rms_u,
        "rms_eps_cond": rms_c,
    }


def round8_proposal_key(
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
    vspec: dict[str, Any],
    sky_mask_hash: str,
    sky_mask_empty: bool,
    allow_empty_mask_dedup: bool = True,
) -> tuple[str, dict[str, Any], bool]:
    """Build content-addressed proposal cache key for Round 8.

    - When `(cfg == 7.0, non_sky == 0.90)` AND (`rho == 1.0` OR (`allow_empty_mask_dedup` and `sky_mask_empty`)):
      returns the EXACT Round 7 (`R7.2`) proposal key so all 30 verified `R7.2` proposals
      are reused directly!
    - When `allow_empty_mask_dedup` and `sky_mask_empty`, spatial variants sharing the same
      `(cfg, non_sky_depth_scale)` map to the exact same effective key (`effective_rho = 1.0`).
    - Returns `(key, deps_dict, is_r72_compatible)`.
    """
    cfg_val = float(vspec["cfg"])
    non_sky = float(vspec["non_sky_depth_scale"])
    rho = float(vspec["rho"])
    eff_rho = 1.0 if (allow_empty_mask_dedup and sky_mask_empty) else rho
    eff_sky_scale = non_sky * eff_rho

    is_r72_equiv = (
        abs(cfg_val - 7.0) < 1e-9
        and abs(non_sky - 0.90) < 1e-9
        and abs(eff_rho - 1.0) < 1e-9
    )
    if is_r72_equiv:
        cond_r72 = dict(r42_science["diffusion"]["conditions"][executed_condition])
        key, deps = round7_proposal_key(
            r42_science=r42_science,
            diffusion=diffusion,
            condition_cfg=cond_r72,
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
        return key, deps, True

    settings = r42_science["generation"]
    deps = {
        "algorithm_version": R8_ALGORITHM_VERSION,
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
        "cfg": cfg_val,
        "non_sky_depth_scale": non_sky,
        "sky_depth_scale": eff_sky_scale,
        "effective_rho": eff_rho,
        "spatial_mask_hash": "none" if abs(eff_rho - 1.0) < 1e-9 else sky_mask_hash,
        "executed_condition": executed_condition,
        "gain": gain,
        "noise_seed": int(noise_seed),
        "depth_sha256": depth_sha256,
        "depth_percentiles": r42_science["metrics"]["depth_percentiles"],
        "base_pixel_hash": base_pixel_hash,
        "model_lock_hash": model_lock_hash,
    }
    return digest(canonical_bytes(deps)), deps, False


def _dilate_bool_numpy(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact Chebyshev box dilation using pure numpy (scipy-free)."""
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[1:-1, 1:-1]
            | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        )
    return out


def compute_nonsky_and_boundary_metrics(
    syn_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    sky_mask: np.ndarray,
    ui_mask: np.ndarray,
    band_px: int = 6,
) -> dict[str, float | int | None]:
    """Measure non-sky preservation and sky-foreground boundary integrity (scipy-free)."""
    valid = ~ui_mask
    sky = sky_mask & valid
    nonsky = valid & ~sky

    syn_f = syn_u8.astype(np.float32) / 255.0
    ref_f = ref_t_u8.astype(np.float32) / 255.0
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    syn_y = syn_f @ w
    ref_y = ref_f @ w

    out: dict[str, float | int | None] = {
        "nonsky_pixels": int(nonsky.sum()),
        "nonsky_rgb_mae_vs_T": float(np.abs(syn_f[nonsky] - ref_f[nonsky]).mean()) if nonsky.any() else None,
        "nonsky_luma_mae_vs_T": float(np.abs(syn_y[nonsky] - ref_y[nonsky]).mean()) if nonsky.any() else None,
    }

    if not sky.any() or not nonsky.any():
        out.update({
            "boundary_band_pixels": 0,
            "boundary_nonsky_rgb_mae_vs_T": None,
            "boundary_grad_ratio": None,
        })
        return out

    # Non-sky pixels within `band_px` of sky boundary (detects halo / bleeding across skyline!)
    sky_dil = _dilate_bool_numpy(sky, band_px)
    band_nonsky = sky_dil & nonsky
    # Exact 1px edge band on both sides for gradient jump comparison
    edge_band = (_dilate_bool_numpy(sky, 2) & nonsky) | (_dilate_bool_numpy(nonsky, 2) & sky)
    gy_s = np.abs(np.diff(syn_y, axis=0, prepend=syn_y[:1, :]))
    gx_s = np.abs(np.diff(syn_y, axis=1, prepend=syn_y[:, :1]))
    grad_s = np.hypot(gx_s, gy_s)
    gy_r = np.abs(np.diff(ref_y, axis=0, prepend=ref_y[:1, :]))
    gx_r = np.abs(np.diff(ref_y, axis=1, prepend=ref_y[:, :1]))
    grad_r = np.hypot(gx_r, gy_r)

    g_ref = float(grad_r[edge_band].mean()) if edge_band.any() else 0.0
    g_syn = float(grad_s[edge_band].mean()) if edge_band.any() else 0.0
    out["boundary_band_pixels"] = int(band_nonsky.sum())
    out["boundary_nonsky_rgb_mae_vs_T"] = (
        float(np.abs(syn_f[band_nonsky] - ref_f[band_nonsky]).mean()) if band_nonsky.any() else None
    )
    out["boundary_grad_ratio"] = float(g_syn / g_ref) if g_ref > 1e-6 else None
    return out


def compute_factorial_3x3_effects(
    rows: list[dict[str, Any]],
    metric: str,
    subset_ids: list[str],
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute source-aggregated 3x3 repeated-measures factorial decomposition for R8.0-R8.8.

    Unit of statistical inference = source image (`n_sources`). Never treats 3 seeds as
    independent samples.
    """
    allowed = set(subset_ids)
    # Build source x (cfg, rho) -> mean over 3 seeds
    cfgs = (4.0, 7.0, 10.0)
    rhos = (1.0, 0.5, 0.0)
    by_sv: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        sid = str(r["sample_id"])
        v = str(r["variant"])
        if sid not in allowed or v not in R8_FACTORIAL_GRID.values():
            continue
        val = r.get(metric)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            continue
        by_sv.setdefault((sid, v), []).append(float(val))

    valid_sources = [
        sid for sid in sorted(allowed)
        if all((sid, R8_FACTORIAL_GRID[(c, rh)]) in by_sv for c in cfgs for rh in rhos)
    ]
    n = len(valid_sources)
    if n == 0:
        return {"metric": metric, "n_sources": 0}

    # Cube shape: (n_sources, 3_cfg, 3_rho)
    cube = np.zeros((n, 3, 3), dtype=np.float64)
    for si, sid in enumerate(valid_sources):
        for ci, c in enumerate(cfgs):
            for ri, rh in enumerate(rhos):
                cube[si, ci, ri] = float(np.mean(by_sv[(sid, R8_FACTORIAL_GRID[(c, rh)])]))

    # Within-source SS decomposition (repeated-measures 3x3)
    src_mean = cube.mean(axis=(1, 2), keepdims=True)
    grand = cube.mean()
    cfg_means = cube.mean(axis=(0, 2))   # (3,)
    rho_means = cube.mean(axis=(0, 1))   # (3,)
    cell_means = cube.mean(axis=0)       # (3, 3)

    ss_cfg = float(n * 3 * np.sum((cfg_means - grand) ** 2))
    ss_rho = float(n * 3 * np.sum((rho_means - grand) ** 2))
    inter_mat = cell_means - cfg_means[:, None] - rho_means[None, :] + grand
    ss_inter = float(n * np.sum(inter_mat ** 2))
    # Residual within-source SS (total within-source minus main + interaction)
    ss_within = float(np.sum((cube - src_mean) ** 2))
    ss_err = max(0.0, ss_within - ss_cfg - ss_rho - ss_inter)

    def _contrast(vec: np.ndarray) -> dict[str, Any]:
        mean_v = float(vec.mean())
        std_v = float(vec.std(ddof=1)) if vec.size > 1 else 0.0
        med_v = float(np.median(vec))
        dz = float(mean_v / std_v) if std_v > 1e-12 else 0.0
        wins = int(np.sum(vec > tie_eps))
        losses = int(np.sum(vec < -tie_eps))
        ties = int(vec.size - wins - losses)
        return {
            "mean": mean_v,
            "std": std_v,
            "median": med_v,
            "cohens_dz": dz,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "sign_p": exact_sign_test_pvalue(wins, losses),
        }

    # Main effect contrasts per source
    # CFG main effect averaged across 3 spatial levels
    c4_src = cube[:, 0, :].mean(axis=1)
    c7_src = cube[:, 1, :].mean(axis=1)
    c10_src = cube[:, 2, :].mean(axis=1)
    # Spatial main effect averaged across 3 CFG levels
    r1_src = cube[:, :, 0].mean(axis=1)
    r05_src = cube[:, :, 1].mean(axis=1)
    r0_src = cube[:, :, 2].mean(axis=1)
    # Interaction: does spatial effect (rho=0 - rho=1) change between CFG=10 and CFG=4?
    spatial_at_c4 = cube[:, 0, 2] - cube[:, 0, 0]
    spatial_at_c7 = cube[:, 1, 2] - cube[:, 1, 0]
    spatial_at_c10 = cube[:, 2, 2] - cube[:, 2, 0]

    return {
        "metric": metric,
        "n_sources": n,
        "marginal_cfg4": float(cfg_means[0]),
        "marginal_cfg7": float(cfg_means[1]),
        "marginal_cfg10": float(cfg_means[2]),
        "marginal_rho1": float(rho_means[0]),
        "marginal_rho05": float(rho_means[1]),
        "marginal_rho0": float(rho_means[2]),
        "ss_cfg": ss_cfg,
        "ss_spatial": ss_rho,
        "ss_interaction": ss_inter,
        "ss_within_error": ss_err,
        "eta2_within_cfg": float(ss_cfg / ss_within) if ss_within > 1e-12 else 0.0,
        "eta2_within_spatial": float(ss_rho / ss_within) if ss_within > 1e-12 else 0.0,
        "eta2_within_interaction": float(ss_inter / ss_within) if ss_within > 1e-12 else 0.0,
        "cfg10_minus_cfg4": _contrast(c10_src - c4_src),
        "cfg10_minus_cfg7": _contrast(c10_src - c7_src),
        "cfg4_minus_cfg7": _contrast(c4_src - c7_src),
        "rho0_minus_rho1": _contrast(r0_src - r1_src),
        "rho05_minus_rho1": _contrast(r05_src - r1_src),
        "interaction_cfg10_vs_cfg4_rho0_minus_rho1": _contrast(spatial_at_c10 - spatial_at_c4),
        "interaction_cfg10_vs_cfg7_rho0_minus_rho1": _contrast(spatial_at_c10 - spatial_at_c7),
        "interaction_cfg7_vs_cfg4_rho0_minus_rho1": _contrast(spatial_at_c7 - spatial_at_c4),
    }
