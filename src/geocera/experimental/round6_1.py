"""Experimental Phase 5 Round 6.1: Albedo Ablation & Sensitivity Analysis (A/C).

Strictly isolated inside ``src/geocera/experimental/``. Reuses Round 6 domains,
sky math, Gaussian connected-component filtering, and combiner invariants without
modifying ``round6.py``, core pipeline, configs, or Phase 6 artifacts.

Implements:
  1. Albedo-free ablation (``s_free = log(Y_X + eps)`` vs ``s_albedo = log(Y_X + eps) - log(Y_A + eps)``),
     both with shared valid mask (isolating albedo) and standalone Free mask
     (no albedo required at inference), plus deterministic matched-edit-budget
     counterfactuals.
  2. Precomputed sky and multi-scale shading residual caches per slot so the
     full ``alpha x beta`` factorial sweep and OFAT clipping sensitivity run
     purely on CPU in milliseconds per configuration.
  3. Detailed pre-clipping saturation logging (``b``, ``c``, ``d``, ``a``),
     ``L`` luminance clamp, RGB gamut clipping, and post-quantization changed
     pixel fractions.
  4. Albedo-independent local luminance contrast, dark-shadow gap, and
     sky-foreground consistency metrics.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, label as cc_label

from geocera.artifacts import canonical_bytes, digest
from geocera.experimental.round6 import (
    Round6Domains,
    _disk_structure,
    _highpass_corr,
    _laplacian_energy,
    compute_sky_harmonization,
    luminance,
)
from geocera.generation.color import linear, rgb_bytes


def load_round6_1_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load immutable Round 6.1 experimental config and return (cfg, sha256)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported Round 6.1 config schema_version")
    return raw, digest(canonical_bytes(raw))


@dataclass
class ShadingFieldCache:
    """Precomputed connected-component residual ``s_local - s_fine`` for one mode."""

    mode: str
    residual: np.ndarray  # float32 (H, W), 0 outside valid_mask
    s_fine: np.ndarray
    s_local: np.ndarray
    valid_mask: np.ndarray  # bool (H, W)
    sigma_fine: float
    sigma_local: float
    component_count: int
    valid_pixels: int
    valid_fraction_of_M: float


@dataclass
class SkyStatsCache:
    """Precomputed unscaled sky medians from S' for fast alpha sweep."""

    sky_unavailable: bool
    sky_raw_fraction: float
    sky_eroded_fraction: float
    sky_valid_fraction: float
    sky_valid_pixels: int
    raw_delta_log_y_median: float
    raw_v: np.ndarray  # float64 (3,)
    raw_v_centered: np.ndarray  # float64 (3,)
    valid_sky_mask: np.ndarray  # bool (H, W)


def precompute_sky_stats(
    F_lin: np.ndarray,
    T_lin: np.ndarray,
    S: np.ndarray,
    r6_cfg: dict[str, Any],
) -> SkyStatsCache:
    """Precompute raw sky medians once per slot (bit-exact with R6.1 at alpha=0.25)."""
    info = compute_sky_harmonization(F_lin, T_lin, S, r6_cfg)
    r61 = r6_cfg["r61_sky"]
    struct = _disk_structure(int(r61["erosion_radius_px"]))
    eroded = binary_erosion(
        np.asarray(S, dtype=bool),
        structure=struct,
        border_value=int(r61.get("erosion_border_value", 0)),
    )
    Y_F = luminance(F_lin)
    Y_T = luminance(T_lin)
    valid = (
        eroded
        & (np.minimum(Y_F, Y_T) >= float(r61["min_luminance"]))
        & (F_lin.max(axis=-1) < float(r61["max_channel"]))
        & (T_lin.max(axis=-1) < float(r61["max_channel"]))
    )
    v = np.asarray(info["raw_v"], dtype=np.float64)
    v_centered = v - float(np.mean(v)) if not info["sky_unavailable"] else np.zeros(3, dtype=np.float64)
    return SkyStatsCache(
        sky_unavailable=bool(info["sky_unavailable"]),
        sky_raw_fraction=float(info["sky_raw_fraction"]),
        sky_eroded_fraction=float(info["sky_eroded_fraction"]),
        sky_valid_fraction=float(info["sky_valid_fraction"]),
        sky_valid_pixels=int(info["sky_valid_pixels"]),
        raw_delta_log_y_median=float(info["raw_delta_log_y_median"]),
        raw_v=v,
        raw_v_centered=v_centered,
        valid_sky_mask=valid,
    )


def evaluate_sky_shift(
    sky: SkyStatsCache,
    alpha: float,
    r6_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute b, c, and saturation flags for any scalar alpha."""
    r61 = r6_cfg["r61_sky"]
    b_bound = math.log(float(r61["b_ratio_bound"]))
    c_bound = math.log(float(r61["c_ratio_bound"]))
    if sky.sky_unavailable or alpha == 0.0:
        return {
            "b": np.float32(0.0),
            "c": np.zeros(3, dtype=np.float32),
            "b_raw": 0.0,
            "c_raw": [0.0, 0.0, 0.0],
            "b_saturated": False,
            "c_saturated": False,
            "c_saturated_channels": 0,
        }
    b_raw = float(alpha) * sky.raw_delta_log_y_median
    b_val = float(np.clip(b_raw, -b_bound, b_bound))
    c_raw = float(alpha) * sky.raw_v_centered
    c_val = np.clip(c_raw, -c_bound, c_bound).astype(np.float32)
    c_sat_ch = int(np.count_nonzero(np.abs(c_raw) > c_bound + 1e-12))
    return {
        "b": np.float32(b_val),
        "c": c_val,
        "b_raw": b_raw,
        "c_raw": [float(x) for x in c_raw],
        "b_saturated": bool(abs(b_raw) > b_bound + 1e-12),
        "c_saturated": bool(c_sat_ch > 0),
        "c_saturated_channels": c_sat_ch,
    }


def precompute_shading_field(
    X_lin: np.ndarray,
    A_lin: np.ndarray | None,
    M: np.ndarray,
    parent_id_map: np.ndarray,
    r6_cfg: dict[str, Any],
    *,
    mode: str,
) -> ShadingFieldCache:
    """Precompute ``s_local - s_fine`` per connected component of each parent in M.

    Modes:
      - ``"albedo"``: ``s = log(Y_X + eps) - log(Y_A + eps)``,
        valid mask ``M & (Y_X >= min_lum) & (Y_A >= min_lum) & (max(X) < max_ch)``.
      - ``"free_shared"``: ``s = log(Y_X + eps)``,
        using the EXACT same valid mask as ``"albedo"`` to isolate albedo's signal.
      - ``"free_standalone"``: ``s = log(Y_X + eps)``,
        valid mask ``M & (Y_X >= min_lum) & (max(X) < max_ch)`` (no albedo needed).
    """
    if mode not in ("albedo", "free_shared", "free_standalone"):
        raise ValueError(f"Unknown shading mode: {mode}")
    r62 = r6_cfg["r62_albedo"]
    eps = np.float32(r6_cfg["color_math"]["eps"])
    H, W = M.shape

    Y_X = luminance(X_lin)
    if not np.isfinite(Y_X).all():
        raise ValueError("Non-finite X luminance")

    min_lum = float(r62["min_luminance"])
    max_ch = float(r62["max_channel"])

    if mode in ("albedo", "free_shared"):
        if A_lin is None:
            raise ValueError(f"Mode {mode!r} requires A_lin")
        Y_A = luminance(A_lin)
        if not np.isfinite(Y_A).all():
            raise ValueError("Non-finite albedo luminance")
        valid_global = M & (Y_X >= min_lum) & (Y_A >= min_lum) & (X_lin.max(axis=-1) < max_ch)
        if mode == "albedo":
            s_raw = (np.log(Y_X + eps) - np.log(Y_A + eps)).astype(np.float32)
        else:
            s_raw = np.log(Y_X + eps).astype(np.float32)
    else:
        valid_global = M & (Y_X >= min_lum) & (X_lin.max(axis=-1) < max_ch)
        s_raw = np.log(Y_X + eps).astype(np.float32)

    sigma_fine = float(r62["sigma_fine_px"])
    sigma_local = float(r62["sigma_local_factor"]) * float(min(H, W))
    min_mass = float(r62["min_gaussian_mass"])

    residual = np.zeros((H, W), dtype=np.float32)
    s_fine_map = np.zeros((H, W), dtype=np.float32)
    s_local_map = np.zeros((H, W), dtype=np.float32)
    valid_mask = np.zeros((H, W), dtype=bool)

    struct8 = np.ones((3, 3), dtype=np.int32)
    pad_margin = int(math.ceil(4.0 * sigma_local)) + 2
    cc_count = 0

    for pidx in np.unique(parent_id_map[M]):
        pi = int(pidx)
        if pi < 0:
            continue
        p_mask = M & (parent_id_map == pi)
        labeled, n_cc = cc_label(p_mask, structure=struct8)
        for cid in range(1, n_cc + 1):
            cc_count += 1
            m_cc = (labeled == cid) & valid_global
            if not m_cc.any():
                continue

            ys, xs = np.nonzero(m_cc)
            y0 = max(0, int(ys.min()) - pad_margin)
            y1 = min(H, int(ys.max()) + 1 + pad_margin)
            x0 = max(0, int(xs.min()) - pad_margin)
            x1 = min(W, int(xs.max()) + 1 + pad_margin)

            sub_m = m_cc[y0:y1, x0:x1]
            sub_mf = sub_m.astype(np.float32)
            sub_s = s_raw[y0:y1, x0:x1]

            w_fine = gaussian_filter(sub_mf, sigma=sigma_fine, mode="constant", cval=0.0).astype(np.float32)
            num_fine = gaussian_filter(sub_mf * sub_s, sigma=sigma_fine, mode="constant", cval=0.0).astype(np.float32)
            s_fine = num_fine / (w_fine + np.float32(1e-6))

            w_local = gaussian_filter(sub_mf, sigma=sigma_local, mode="constant", cval=0.0).astype(np.float32)
            num_local = gaussian_filter(sub_mf * s_fine, sigma=sigma_local, mode="constant", cval=0.0).astype(np.float32)
            s_local = num_local / (w_local + np.float32(1e-6))

            ok = sub_m & (w_fine >= min_mass) & (w_local >= min_mass)
            if not ok.any():
                continue

            sub_res = (s_local - s_fine).astype(np.float32)
            residual[y0:y1, x0:x1] = np.where(ok, sub_res, residual[y0:y1, x0:x1])
            s_fine_map[y0:y1, x0:x1] = np.where(ok, s_fine, s_fine_map[y0:y1, x0:x1])
            s_local_map[y0:y1, x0:x1] = np.where(ok, s_local, s_local_map[y0:y1, x0:x1])
            valid_mask[y0:y1, x0:x1] |= ok

    valid_px = int(np.count_nonzero(valid_mask))
    return ShadingFieldCache(
        mode=mode,
        residual=residual,
        s_fine=s_fine_map,
        s_local=s_local_map,
        valid_mask=valid_mask,
        sigma_fine=sigma_fine,
        sigma_local=sigma_local,
        component_count=cc_count,
        valid_pixels=valid_px,
        valid_fraction_of_M=float(valid_px / max(1, int(np.count_nonzero(M)))),
    )


def evaluate_d_map(
    cache: ShadingFieldCache,
    beta: float,
    d_ratio_bound: float,
) -> tuple[np.ndarray, float]:
    """Compute clipped d map and pre-clipping saturation fraction over valid pixels."""
    if beta == 0.0 or cache.valid_pixels == 0:
        return np.zeros_like(cache.residual), 0.0
    d_bound = np.float32(math.log(float(d_ratio_bound)))
    raw = (np.float32(beta) * cache.residual).astype(np.float32)
    sat = cache.valid_mask & (np.abs(raw) > d_bound + np.float32(1e-7))
    sat_frac = float(np.count_nonzero(sat) / cache.valid_pixels)
    d_map = np.where(cache.valid_mask, np.clip(raw, -d_bound, d_bound), np.float32(0.0)).astype(np.float32)
    return d_map, sat_frac


def solve_matched_beta(
    target_d_map: np.ndarray,
    free_cache: ShadingFieldCache,
    w_M: np.ndarray,
    M: np.ndarray,
    d_ratio_bound: float,
    *,
    beta_max: float = 4.0,
    iters: int = 28,
) -> dict[str, Any]:
    """Deterministically match the w_M-weighted |d| budget of Free to Albedo via bisection.

    Purely photometric budget matching (no access to DINO/LPIPS/Depth).
    """
    target_budget = float(np.sum(np.where(M, w_M * np.abs(target_d_map), 0.0), dtype=np.float64))
    if target_budget <= 1e-12 or free_cache.valid_pixels == 0:
        return {
            "beta_matched": 0.0,
            "target_budget": target_budget,
            "matched_budget": 0.0,
            "saturated_at_max": False,
        }

    def _budget(b: float) -> float:
        dm, _ = evaluate_d_map(free_cache, b, d_ratio_bound)
        return float(np.sum(np.where(M, w_M * np.abs(dm), 0.0), dtype=np.float64))

    max_budget = _budget(beta_max)
    if max_budget <= target_budget:
        return {
            "beta_matched": float(beta_max),
            "target_budget": target_budget,
            "matched_budget": max_budget,
            "saturated_at_max": True,
        }

    lo, hi = 0.0, float(beta_max)
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if _budget(mid) < target_budget:
            lo = mid
        else:
            hi = mid
    beta_sol = 0.5 * (lo + hi)
    return {
        "beta_matched": float(beta_sol),
        "target_budget": target_budget,
        "matched_budget": _budget(beta_sol),
        "saturated_at_max": False,
    }


def apply_combiner_r61(
    F_bytes: np.ndarray,
    T_bytes: np.ndarray,
    X_bytes: np.ndarray,
    F_lin: np.ndarray,
    T_lin: np.ndarray,
    Y_F: np.ndarray,
    Y_T: np.ndarray,
    l_field: np.ndarray | float,
    c_vec: np.ndarray,
    domains: Round6Domains,
    r6_cfg: dict[str, Any],
    *,
    a_ratio_bound: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fast CPU Round 6 combiner with configurable ``a_ratio_bound`` and full saturation telemetry.

    Bit-exact with ``round6.apply_combiner`` when ``a_ratio_bound == 1.20`` and gates == 1.
    """
    H, W = F_bytes.shape[:2]
    if not domains.M.any():
        return F_bytes.copy(), {
            "empty_M": True,
            "a_sat_fraction_of_M": 0.0,
            "pre_clip_fraction": 0.0,
            "post_clip_fraction": 0.0,
            "l_clamp_fraction": 0.0,
            "changed_pixels": 0,
            "changed_fraction": 0.0,
            "M_changed_fraction": 0.0,
            "keep_max_error": 0,
            "ui_max_error": 0,
            "outside_M_max_error": 0,
        }

    a_bound = np.float32(math.log(float(a_ratio_bound)))
    y_eps = np.float32(r6_cfg["color_math"]["y_min_eps"])
    l_lo_mul, l_hi_mul = [np.float32(x) for x in r6_cfg["combiner"]["l_luminance_bounds"]]

    l_arr = np.broadcast_to(np.asarray(l_field, dtype=np.float32), (H, W))
    c_arr = np.asarray(c_vec, dtype=np.float32).reshape(3)

    a_raw = (domains.w_M * l_arr).astype(np.float32)
    M_count = max(1, int(np.count_nonzero(domains.M)))
    a_sat = domains.M & (np.abs(a_raw) > a_bound + np.float32(1e-7))
    a_sat_frac = float(np.count_nonzero(a_sat) / M_count)

    a = np.where(domains.M, np.clip(a_raw, -a_bound, a_bound), np.float32(0.0)).astype(np.float32)
    k_scalar = np.where(domains.P, domains.w_P, np.float32(0.0)).astype(np.float32)
    k = k_scalar[..., None] * c_arr[None, None, :]

    no_color = np.all(k == 0.0, axis=-1)
    if no_color.all():
        U = F_lin
    else:
        V = F_lin * np.exp(k)
        Y_V = luminance(V)
        valid_v = (~no_color) & (Y_V > y_eps)
        scale_v = np.where(valid_v, Y_F / np.maximum(Y_V, y_eps), np.float32(1.0))
        U = np.where(valid_v[..., None], V * scale_v[..., None], F_lin)

    raw_out = U * np.exp(a)[..., None]
    pre_clip = domains.M & np.any((raw_out < 0.0) | (raw_out > 1.0), axis=-1)
    out_lin = np.clip(raw_out, 0.0, 1.0).astype(np.float32)

    M_L = domains.M & domains.L
    l_clamped = np.zeros((H, W), dtype=bool)
    post_clip = np.zeros((H, W), dtype=bool)
    if M_L.any():
        y_out = luminance(out_lin)
        y_lo = np.minimum(l_lo_mul * Y_T, Y_F)
        y_hi = np.maximum(l_hi_mul * Y_T, Y_F)
        need_clamp = M_L & (y_out > y_eps) & ((y_out < y_lo - 1e-7) | (y_out > y_hi + 1e-7))
        l_clamped = need_clamp
        if need_clamp.any():
            y_target = np.clip(y_out, y_lo, y_hi)
            s_achrom = np.where(need_clamp, y_target / np.maximum(y_out, y_eps), np.float32(1.0))
            scaled = out_lin * s_achrom[..., None]
            post_clip = need_clamp & np.any((scaled < 0.0) | (scaled > 1.0), axis=-1)
            out_lin = np.where(need_clamp[..., None], np.clip(scaled, 0.0, 1.0), out_lin)

    out_bytes = rgb_bytes(out_lin)
    no_change = (~domains.M) | ((a == 0.0) & no_color)
    out_bytes[no_change] = F_bytes[no_change]
    out_bytes[domains.K] = T_bytes[domains.K]
    out_bytes[domains.UI] = X_bytes[domains.UI]

    keep_err = int(np.max(np.abs(out_bytes[domains.K].astype(np.int16) - T_bytes[domains.K].astype(np.int16)))) if domains.K.any() else 0
    ui_err = int(np.max(np.abs(out_bytes[domains.UI].astype(np.int16) - X_bytes[domains.UI].astype(np.int16)))) if domains.UI.any() else 0
    out_m = ~domains.M
    outside_err = int(np.max(np.abs(out_bytes[out_m].astype(np.int16) - F_bytes[out_m].astype(np.int16)))) if out_m.any() else 0
    if keep_err != 0 or ui_err != 0 or outside_err != 0:
        raise ValueError(f"Round 6.1 combiner invariant violated: keep={keep_err}, ui={ui_err}, outside={outside_err}")

    changed_mask = np.any(out_bytes != F_bytes, axis=-1)
    changed_px = int(np.count_nonzero(changed_mask))
    m_changed_px = int(np.count_nonzero(changed_mask & domains.M))
    L_count = max(1, int(np.count_nonzero(M_L)))
    return out_bytes, {
        "empty_M": False,
        "a_sat_fraction_of_M": a_sat_frac,
        "pre_clip_fraction": float(np.count_nonzero(pre_clip) / M_count),
        "post_clip_fraction": float(np.count_nonzero(post_clip) / L_count) if M_L.any() else 0.0,
        "l_clamp_fraction": float(np.count_nonzero(l_clamped) / L_count) if M_L.any() else 0.0,
        "changed_pixels": changed_px,
        "changed_fraction": float(changed_px / (H * W)),
        "M_changed_fraction": float(m_changed_px / M_count),
        "keep_max_error": keep_err,
        "ui_max_error": ui_err,
        "outside_M_max_error": outside_err,
    }


def build_independent_shadow_masks(
    free_cache: ShadingFieldCache,
    r61_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Albedo-independent dark/lit shadow masks on M derived purely from X luminance.

    Uses ``s_fine - s_local`` on ``free_standalone`` (zero DiffusionRenderer input):
      - dark_mask: ``(s_fine - s_local) < -thresh`` (local shadow troughs)
      - lit_mask:  ``(s_fine - s_local) > +thresh`` (locally sunlit regions)
    """
    thr = float(r61_cfg["independent_metrics"]["shadow_delta_threshold"])
    # Remember free_cache.residual = s_local - s_fine, so dark troughs have residual > +thr
    dark = free_cache.valid_mask & (free_cache.residual > thr)
    lit = free_cache.valid_mask & (free_cache.residual < -thr)
    return dark, lit


def prepare_diagnostics_context(
    F_lin: np.ndarray,
    Y_F: np.ndarray,
    domains: Round6Domains,
    free_cache: ShadingFieldCache,
    r6_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Precompute invariant reference arrays once per slot for fast CPU diagnostics."""
    eps = np.float32(r6_cfg["color_math"]["eps"])
    M = domains.M
    n_m = int(np.count_nonzero(M))
    if n_m == 0:
        return {"empty": True}

    qf = np.log(F_lin[M] + eps) - np.log(Y_F[M] + eps)[..., None]
    lap_f = _laplacian_energy(Y_F, M)
    hp_f_full = Y_F.astype(np.float32) - gaussian_filter(Y_F.astype(np.float32), sigma=3.0)
    hp_f_m = hp_f_full[M]
    hp_f_std = float(hp_f_m.std())

    bbox = None
    wf_sub = None
    wl_sub = None
    vm_sub = None
    if free_cache.valid_pixels >= 32:
        vm = free_cache.valid_mask
        H, W = vm.shape
        ys, xs = np.nonzero(vm)
        pad = int(math.ceil(3.0 * free_cache.sigma_local)) + 2
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(H, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(W, int(xs.max()) + 1 + pad)
        bbox = (y0, y1, x0, x1)
        vm_sub = vm[y0:y1, x0:x1]
        mf_sub = vm_sub.astype(np.float32)
        wf_sub = gaussian_filter(mf_sub, sigma=free_cache.sigma_fine, mode="constant", cval=0.0).astype(np.float32) + np.float32(1e-6)
        wl_sub = gaussian_filter(mf_sub, sigma=free_cache.sigma_local, mode="constant", cval=0.0).astype(np.float32) + np.float32(1e-6)

    return {
        "empty": False,
        "qf": qf,
        "lap_f": lap_f,
        "hp_f_m": hp_f_m,
        "hp_f_std": hp_f_std,
        "bbox": bbox,
        "vm_sub": vm_sub,
        "wf_sub": wf_sub,
        "wl_sub": wl_sub,
    }


def compute_round6_1_diagnostics(
    F_bytes: np.ndarray,
    F_lin: np.ndarray,
    Y_F: np.ndarray,
    out_bytes: np.ndarray,
    domains: Round6Domains,
    sky: SkyStatsCache,
    free_cache: ShadingFieldCache,
    dark_mask: np.ndarray,
    lit_mask: np.ndarray,
    r6_cfg: dict[str, Any],
    r61_cfg: dict[str, Any],
    *,
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute CPU photometric, texture, and ALBEDO-INDEPENDENT shadow & sky metrics."""
    eps = np.float32(r6_cfg["color_math"]["eps"])
    M = domains.M
    n_m = int(np.count_nonzero(M))

    if n_m == 0:
        return {
            "M_rgb_mae": None,
            "M_log_y_shift_mean": None,
            "M_log_y_shift_abs": None,
            "M_chroma_l2": None,
            "M_lap_ratio": None,
            "M_highpass_corr": None,
            "indep_local_luma_contrast": None,
            "indep_luma_iqr": None,
            "indep_shadow_gap": None,
            "sky_fg_chroma_dist": None,
            "indep_sky_fg_luma_gap": None,
        }

    if ctx is None:
        ctx = prepare_diagnostics_context(F_lin, Y_F, domains, free_cache, r6_cfg)

    O_lin = linear(out_bytes / np.float32(255.0))
    Y_O = luminance(O_lin)

    diff_rgb = np.abs(out_bytes[M].astype(np.float32) - F_bytes[M].astype(np.float32))
    dlogy = np.log(Y_O[M] + eps) - np.log(Y_F[M] + eps)
    qf = ctx["qf"]
    qo = np.log(O_lin[M] + eps) - np.log(Y_O[M] + eps)[..., None]
    chroma_l2 = np.linalg.norm(qo - qf, axis=-1)

    lap_f = ctx["lap_f"]
    lap_o = _laplacian_energy(Y_O, M)
    lap_ratio = (lap_o / lap_f) if (lap_f is not None and lap_f > 1e-8 and lap_o is not None) else None

    hp_corr = None
    if n_m >= 32 and ctx["hp_f_std"] >= 1e-7:
        hp_o_m = (Y_O.astype(np.float32) - gaussian_filter(Y_O.astype(np.float32), sigma=3.0))[M]
        if float(hp_o_m.std()) >= 1e-7:
            hp_corr = float(np.corrcoef(ctx["hp_f_m"], hp_o_m)[0, 1])

    # Albedo-independent local log-luminance contrast over cropped valid bbox
    log_yo = np.log(Y_O + eps).astype(np.float32)
    indep_local = None
    indep_iqr = None
    if ctx["bbox"] is not None:
        y0, y1, x0, x1 = ctx["bbox"]
        vm_sub = ctx["vm_sub"]
        mf_sub = vm_sub.astype(np.float32)
        sub_log = log_yo[y0:y1, x0:x1]
        sf = gaussian_filter(mf_sub * sub_log, sigma=free_cache.sigma_fine, mode="constant", cval=0.0) / ctx["wf_sub"]
        sl = gaussian_filter(mf_sub * sf, sigma=free_cache.sigma_local, mode="constant", cval=0.0) / ctx["wl_sub"]
        indep_local = float(np.mean(np.abs((sf - sl)[vm_sub])))
        vals = sub_log[vm_sub]
        indep_iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))

    min_sh = int(r61_cfg["independent_metrics"]["min_shadow_pixels"])
    indep_gap = None
    if int(np.count_nonzero(dark_mask)) >= min_sh and int(np.count_nonzero(lit_mask)) >= min_sh:
        indep_gap = float(np.median(log_yo[lit_mask]) - np.median(log_yo[dark_mask]))

    sky_fg_chroma = None
    sky_fg_luma = None
    if not sky.sky_unavailable and sky.valid_sky_mask.any():
        sv = sky.valid_sky_mask
        q_sky = np.median(np.log(O_lin[sv] + eps) - np.log(Y_O[sv] + eps)[..., None], axis=0)
        q_fg = np.median(qo, axis=0)
        sky_fg_chroma = float(np.linalg.norm(q_fg - q_sky))
        sky_fg_luma = float(abs(np.median(log_yo[M]) - np.median(log_yo[sv])))

    return {
        "M_rgb_mae": float(diff_rgb.mean()),
        "M_log_y_shift_mean": float(dlogy.mean()),
        "M_log_y_shift_abs": float(np.abs(dlogy).mean()),
        "M_chroma_l2": float(chroma_l2.mean()),
        "M_lap_ratio": lap_ratio,
        "M_highpass_corr": hp_corr,
        "indep_local_luma_contrast": indep_local,
        "indep_luma_iqr": indep_iqr,
        "indep_shadow_gap": indep_gap,
        "sky_fg_chroma_dist": sky_fg_chroma,
        "indep_sky_fg_luma_gap": sky_fg_luma,
    }


def enumerate_round6_1_specs(r61_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the full deduplicated list of Round 6.1 experimental configurations.

    Deduplicates mathematically identical configurations (e.g. ``alpha=0, beta=0``
    and all ``beta=0`` sky-only points shared across albedo/free, as well as the
    OFAT baseline ``d=1.20, a=1.20`` already in the factorial grid).
    """
    ab = r61_cfg["ablation"]
    grid = r61_cfg["sensitivity_grid"]
    ofat = r61_cfg["clipping_ofat"]

    specs: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(
        config_id: str,
        group: str,
        mode: str,
        alpha: float,
        beta: float,
        d_bound: float,
        a_bound: float,
        *,
        matched_to: str | None = None,
        anchor: str | None = None,
        aliases: list[str] | None = None,
    ) -> None:
        key = (mode if beta > 0 or matched_to else "shared", float(alpha), float(beta), float(d_bound), float(a_bound), matched_to)
        if key in seen_keys:
            # Attach alias to existing canonical spec
            for sp in specs:
                if sp["_dedup_key"] == key:
                    sp["aliases"].append(config_id)
                    if group not in sp["groups"]:
                        sp["groups"].append(group)
                    break
            return
        seen_keys.add(key)
        specs.append({
            "config_id": config_id,
            "groups": [group],
            "mode": mode if (beta > 0 or matched_to) else "shared",
            "alpha": float(alpha),
            "beta": float(beta),
            "d_ratio_bound": float(d_bound),
            "a_ratio_bound": float(a_bound),
            "matched_to": matched_to,
            "anchor": anchor,
            "aliases": list(aliases or []),
            "_dedup_key": key,
        })

    a0 = float(ab["baseline_alpha"])
    b0 = float(ab["baseline_beta"])
    db0 = float(ab["baseline_d_ratio_bound"])
    ab0 = float(ab["baseline_a_ratio_bound"])

    # 1. Core Ablation configurations (R6.0, R6.1, R6.2, R6.2-Free*, R6.3, R6.3-Free*)
    _add("R6.0", "ablation", "shared", 0.0, 0.0, db0, ab0)
    _add("R6.1", "ablation", "shared", a0, 0.0, db0, ab0)
    _add("R6.2", "ablation", "albedo", 0.0, b0, db0, ab0)
    _add("R6.2-Free-Shared", "ablation", "free_shared", 0.0, b0, db0, ab0)
    _add("R6.2-Free", "ablation", "free_standalone", 0.0, b0, db0, ab0)
    _add("R6.2-Free-Shared-Matched", "ablation_matched", "free_shared", 0.0, b0, db0, ab0, matched_to="R6.2")
    _add("R6.2-Free-Matched", "ablation_matched", "free_standalone", 0.0, b0, db0, ab0, matched_to="R6.2")
    _add("R6.3", "ablation", "albedo", a0, b0, db0, ab0)
    _add("R6.3-Free-Shared", "ablation", "free_shared", a0, b0, db0, ab0)
    _add("R6.3-Free", "ablation", "free_standalone", a0, b0, db0, ab0)
    _add("R6.3-Free-Shared-Matched", "ablation_matched", "free_shared", a0, b0, db0, ab0, matched_to="R6.3")
    _add("R6.3-Free-Matched", "ablation_matched", "free_standalone", a0, b0, db0, ab0, matched_to="R6.3")

    # 2. Factorial alpha x beta grid for albedo and free_standalone
    gdb = float(grid["d_ratio_bound"])
    gab = float(grid["a_ratio_bound"])
    for mode in grid["modes"]:
        tag = "albedo" if mode == "albedo" else "free"
        for alpha in grid["alphas"]:
            for beta in grid["betas"]:
                cid = f"grid_{tag}_a{alpha:.2f}_b{beta:.2f}"
                _add(cid, "sensitivity_grid", mode, alpha, beta, gdb, gab)

    # 3. OFAT clipping sensitivity (d_ratio_bound and a_ratio_bound) at orig and full anchors
    for anch in ofat["anchors"]:
        aname = anch["name"]
        aa = float(anch["alpha"])
        bb = float(anch["beta"])
        for mode in ofat["modes"]:
            tag = "albedo" if mode == "albedo" else "free"
            for db in ofat["d_ratio_bounds"]:
                cid = f"clip_{tag}_{aname}_d{db:.2f}_a{ab0:.2f}"
                _add(cid, "clipping_ofat", mode, aa, bb, db, ab0, anchor=aname)
            for abnd in ofat["a_ratio_bounds"]:
                cid = f"clip_{tag}_{aname}_d{db0:.2f}_a{abnd:.2f}"
                _add(cid, "clipping_ofat", mode, aa, bb, db0, abnd, anchor=aname)

    for sp in specs:
        sp.pop("_dedup_key", None)
    return specs
