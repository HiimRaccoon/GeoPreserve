"""Experimental Phase 5 Round 10.1:
Ambient Night Relighting & Semantic Window Emission under Hard Geographic Preservation.

Strictly isolated experimental module:
- Preserves R4.2 baseline, core pipeline, configs/base.json, configs/r42.json,
  Hard Keep (K), UI (U), Inpaint (R), and all historical Round 1-10.0 artifacts.
- Implements:
  1. Module A (Ambient Night Relighting): masked edge-aware bilateral base/detail
     decomposition in log2-luminance (inspired by Durand & Dorsey SIGGRAPH 2002)
     per connected component of each GeoCERA semantic parent in M_A ⊂ L, with
     base contrast compression kappa, strict R4.2 Light-only bounds [0.80, 1.20]*Y(T)
     (preserving exact identity at kappa=1), and r=3px inward feathering.
  2. Module W (Semantic Window Emission): probabilistic activation (SOLO Table 2
     p_i ~ U(0.30, 0.60), z_i ~ Bern(p_i)), measured SOLO Nighttime Illuminants
     (Bradford CIE E -> D65 -> linear sRGB, Y(c_i)=1; CIE Illuminant A fallback),
     local facade luminance reference Y_ref_i from T, continuous confidence/support
     q_i = P_i * a_i, smoothstep inward feather r=3px, and hue-preserving RGB
     headroom scaling.
  3. Scientific Controls: C1 (Ambient Brightness-Matched), C2 (Spatially Shuffled
     Window up to 8 valid deterministic shifts), C3 (Uniform Window Matched),
     C4 (Neutral Window Matched).
  4. Hard Keep / UI / Outside-mask / R byte-exact enforcement, photometric
     diagnostics, and source-level statistical inference (exact paired sign-flip
     permutation, Holm correction, 2x2 factorial effects, leave-one-source-out).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geocera.artifacts import canonical_bytes, digest
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.policy import INPAINT, KEEP, LIGHT

R10_1_ALGORITHM_VERSION = "round10.1-ambient-window-hard-keep-v1"
EPSILON = 1e-6
LUM_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# CIE Colorimetry matrices (Bradford E -> D65 chromatic adaptation + IEC 61966-2-1 XYZ_D65 -> linear sRGB)
_M_BRADFORD = np.array([
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
], dtype=np.float64)
_M_BRADFORD_INV = np.linalg.inv(_M_BRADFORD)
_WP_E = np.array([1.0, 1.0, 1.0], dtype=np.float64)
_WP_D65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_M_E_TO_D65 = _M_BRADFORD_INV @ np.diag((_M_BRADFORD @ _WP_D65) / (_M_BRADFORD @ _WP_E)) @ _M_BRADFORD
_M_XYZ_D65_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)

# CIE Standard Illuminant A (2856 K) xy = (0.44757, 0.40745), normalized Y = 1.0
_CIE_A_XY = (0.44757, 0.40745)
_CIE_A_XYZ_D65_REF = np.array([
    _CIE_A_XY[0] / _CIE_A_XY[1],
    1.0,
    (1.0 - _CIE_A_XY[0] - _CIE_A_XY[1]) / _CIE_A_XY[1],
], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Config, Deterministic RNG & Illuminant Color Conversion
# ---------------------------------------------------------------------------


def load_round10_1_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("experiment_id") != "phase5-refinement-round10-1":
        raise ValueError(f"Unexpected Round 10.1 config experiment_id: {cfg.get('experiment_id')}")
    if cfg.get("slots") != [f"D{i:02d}" for i in range(1, 11)]:
        raise ValueError(f"Round 10.1 must use locked D01-D10 slots, got {cfg.get('slots')}")
    return cfg


def deterministic_rng(slot_id: str, seed: int, instance_id: int | str, purpose: str, root_seed: int = 42) -> np.random.Generator:
    """Deterministic RNG derived strictly from SHA-256 of (root_seed, slot_id, seed, instance_id, purpose)."""
    raw = canonical_bytes([int(root_seed), str(slot_id), int(seed), str(instance_id), str(purpose)])
    h = hashlib.sha256(raw).digest()
    seed_int = int.from_bytes(h[:16], "big", signed=False)
    return np.random.default_rng(seed_int)


def luminance_linear(rgb_lin: np.ndarray) -> np.ndarray:
    """Linear Rec.709 / sRGB luminance Y = 0.2126 R + 0.7152 G + 0.0722 B."""
    return (
        np.float32(0.2126) * rgb_lin[..., 0]
        + np.float32(0.7152) * rgb_lin[..., 1]
        + np.float32(0.0722) * rgb_lin[..., 2]
    ).astype(np.float32)


def srgb_u8_to_linear_f32(rgb_u8: np.ndarray) -> np.ndarray:
    return linear(np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0)).astype(np.float32)


def linear_f32_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    return rgb_bytes(np.asarray(rgb_lin, dtype=np.float32))


def xyz_e_to_normalized_srgb(xyz_e: np.ndarray) -> dict[str, Any]:
    """Convert CIE XYZ (Illuminant E reference white) -> Bradford D65 -> linear sRGB normalized to Y(c)=1."""
    xyz_e_arr = np.asarray(xyz_e, dtype=np.float64)
    if xyz_e_arr.shape != (3,) or not np.isfinite(xyz_e_arr).all():
        raise ValueError(f"Invalid XYZ vector: {xyz_e}")
    xyz_d65 = _M_E_TO_D65 @ xyz_e_arr
    rgb_raw = _M_XYZ_D65_TO_SRGB @ xyz_d65
    clipped_neg = bool(np.any(rgb_raw < 0.0))
    rgb_pos = np.clip(rgb_raw, 0.0, None)
    y_val = float(rgb_pos @ LUM_WEIGHTS.astype(np.float64))
    if y_val <= 1e-12:
        raise ValueError(f"Degenerate zero-luminance XYZ conversion: {xyz_e}")
    c_norm = (rgb_pos / y_val).astype(np.float64)
    return {
        "xyz_e": [float(v) for v in xyz_e_arr],
        "xyz_d65": [float(v) for v in xyz_d65],
        "rgb_linear_raw": [float(v) for v in rgb_raw],
        "rgb_linear_norm": [float(v) for v in c_norm],
        "clipped_negative_channel": clipped_neg,
        "luminance_check": float(c_norm @ LUM_WEIGHTS.astype(np.float64)),
        "conversion_method": "bradford_CIE_E_to_D65_then_IEC61966_XYZ_to_linear_sRGB_normY1",
    }


def cie_illuminant_a_fallback() -> dict[str, Any]:
    """Fixed CIE Illuminant A (~2856 K) fallback normalized to Y(c)=1 in linear sRGB (D65)."""
    rgb_raw = _M_XYZ_D65_TO_SRGB @ _CIE_A_XYZ_D65_REF
    clipped_neg = bool(np.any(rgb_raw < 0.0))
    rgb_pos = np.clip(rgb_raw, 0.0, None)
    y_val = float(rgb_pos @ LUM_WEIGHTS.astype(np.float64))
    c_norm = (rgb_pos / y_val).astype(np.float64)
    return {
        "name": "CIE_Illuminant_A_2856K_fallback",
        "cat": "fallback_warm_reference",
        "source": "fallback_CIE_A",
        "cct": 2856,
        "xy": list(_CIE_A_XY),
        "xyz_e": None,
        "xyz_d65": [float(v) for v in _CIE_A_XYZ_D65_REF],
        "rgb_linear_raw": [float(v) for v in rgb_raw],
        "rgb_linear_norm": [float(v) for v in c_norm],
        "clipped_negative_channel": clipped_neg,
        "luminance_check": float(c_norm @ LUM_WEIGHTS.astype(np.float64)),
        "conversion_method": "CIE_Illuminant_A_xy_to_XYZ_then_IEC61966_XYZ_to_linear_sRGB_normY1",
    }


def load_solo_window_illuminants(
    json_path: str | Path | None,
    allowed_categories: tuple[str, ...] = ("window_building",),
    expected_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load real measured window illuminants from SOLO Nighttime Illuminants JSON, or return CIE A fallback."""
    if json_path is None or not Path(json_path).is_file():
        fb = cie_illuminant_a_fallback()
        return [fb], {"used_fallback": True, "reason": "dataset_file_unavailable", "n_samples": 1, "dataset_sha256": None}

    p = Path(json_path)
    raw_bytes = p.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"SOLO illuminants dataset SHA-256 mismatch: got {actual_sha} != {expected_sha256}")

    entries = json.loads(raw_bytes.decode("utf-8"))
    allowed = set(allowed_categories)
    samples: list[dict[str, Any]] = []
    for item in entries:
        if item.get("cat") in allowed:
            conv = xyz_e_to_normalized_srgb(np.asarray(item["XYZ"], dtype=np.float64))
            samples.append({
                "name": str(item["name"]),
                "cat": str(item["cat"]),
                "source": "SOLO_nighttime_illuminants",
                "cct": float(item.get("cct", float("nan"))),
                "xy": [float(v) for v in item["xy"]],
                **conv,
            })
    # Deterministic ordering by sample name
    samples.sort(key=lambda s: s["name"])
    if not samples:
        fb = cie_illuminant_a_fallback()
        return [fb], {"used_fallback": True, "reason": "no_matching_category", "n_samples": 1, "dataset_sha256": actual_sha}
    return samples, {
        "used_fallback": False,
        "reason": None,
        "n_samples": len(samples),
        "dataset_sha256": actual_sha,
        "categories": sorted(allowed),
    }


# ---------------------------------------------------------------------------
# 2. Module A — Masked Edge-Aware Bilateral Ambient Night Relighting
# ---------------------------------------------------------------------------


def _gaussian_1d_kernel(sigma: float, radius: int) -> np.ndarray:
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / float(sigma)) ** 2)
    return k.astype(np.float32)


def masked_bilateral_exact_reference(
    log_lum: np.ndarray,
    mask: np.ndarray,
    sigma_s: float,
    sigma_r: float,
    radius: int | None = None,
) -> np.ndarray:
    """Exact direct-summation masked bilateral filter (reference for unit-test verification)."""
    h, w = log_lum.shape
    rad = int(math.ceil(3.0 * sigma_s)) if radius is None else int(radius)
    m = mask.astype(bool)
    out = log_lum.astype(np.float32).copy()
    if not m.any():
        return out
    ys, xs = np.nonzero(m)
    inv_2s2 = 1.0 / (2.0 * float(sigma_s) ** 2)
    inv_2r2 = 1.0 / (2.0 * float(sigma_r) ** 2)
    for y, x in zip(ys, xs, strict=True):
        y0, y1 = max(0, y - rad), min(h, y + rad + 1)
        x0, x1 = max(0, x - rad), min(w, x + rad + 1)
        patch_m = m[y0:y1, x0:x1]
        patch_l = log_lum[y0:y1, x0:x1].astype(np.float64)
        dy = np.arange(y0, y1, dtype=np.float64)[:, None] - float(y)
        dx = np.arange(x0, x1, dtype=np.float64)[None, :] - float(x)
        ws = np.exp(-(dy * dy + dx * dx) * inv_2s2)
        dl = patch_l - float(log_lum[y, x])
        wr = np.exp(-(dl * dl) * inv_2r2)
        wt = ws * wr * patch_m
        denom = float(wt.sum())
        if denom > 0.0:
            out[y, x] = np.float32(float((wt * patch_l).sum()) / denom)
    return out


def masked_bilateral_fast(
    log_lum: np.ndarray,
    mask: np.ndarray,
    sigma_s: float,
    sigma_r: float,
    radius: int | None = None,
    range_step_ev: float = 0.05,
) -> np.ndarray:
    """Fast Durand & Dorsey (SIGGRAPH 2002) piecewise-linear range-binned masked bilateral filter.

    Strictly masks all spatial convolutions by `mask` (zero leakage outside `mask`),
    uses exact truncated separable Gaussian spatial kernel of radius `ceil(3 * sigma_s)`,
    and achieves < 5e-4 EV error vs exact direct summation.
    """
    from scipy.ndimage import convolve1d

    m = mask.astype(bool)
    out = log_lum.astype(np.float32).copy()
    if not m.any():
        return out

    rad = int(math.ceil(3.0 * sigma_s)) if radius is None else int(radius)
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    sub_l = log_lum[y0:y1, x0:x1].astype(np.float32)
    sub_m = m[y0:y1, x0:x1]
    sub_mf = sub_m.astype(np.float32)

    vals = sub_l[sub_m]
    l_min = float(vals.min())
    l_max = float(vals.max())
    if l_max - l_min < 1e-6:
        out[y0:y1, x0:x1][sub_m] = np.float32(l_min)
        return out

    step = max(float(range_step_ev), (l_max - l_min) / 256.0)
    n_knots = max(2, int(math.ceil((l_max - l_min) / step)) + 1)
    knots = np.linspace(l_min, l_max, n_knots, dtype=np.float32)
    actual_step = float(knots[1] - knots[0])

    kern = _gaussian_1d_kernel(sigma_s, rad)
    inv_2r2 = np.float32(1.0 / (2.0 * float(sigma_r) ** 2))

    # Precompute interpolated numerator & denominator on the fly (O(H*W) memory!)
    sh, sw = sub_l.shape
    num_acc = np.zeros((sh, sw), dtype=np.float32)
    den_acc = np.zeros((sh, sw), dtype=np.float32)

    pos = np.clip((sub_l - knots[0]) / np.float32(actual_step), 0.0, float(n_knots - 1))
    idx_lo = np.floor(pos).astype(np.int32)
    idx_lo = np.minimum(idx_lo, n_knots - 2)
    frac = (pos - idx_lo).astype(np.float32)

    def _gauss_2d(arr: np.ndarray) -> np.ndarray:
        tmp = convolve1d(arr, kern, axis=0, mode="constant", cval=0.0)
        return convolve1d(tmp, kern, axis=1, mode="constant", cval=0.0)

    # Zero out non-mask pixels in sub_l for numerical safety
    safe_l = np.where(sub_m, sub_l, np.float32(l_min))
    for k_idx, k_val in enumerate(knots):
        diff = safe_l - k_val
        wr = np.exp(-(diff * diff) * inv_2r2) * sub_mf
        den_k = _gauss_2d(wr)
        num_k = _gauss_2d(wr * safe_l)

        w_lo = sub_m & (idx_lo == k_idx)
        if w_lo.any():
            wt = np.float32(1.0) - frac[w_lo]
            num_acc[w_lo] += wt * num_k[w_lo]
            den_acc[w_lo] += wt * den_k[w_lo]
        if k_idx > 0:
            w_hi = sub_m & (idx_lo == (k_idx - 1))
            if w_hi.any():
                wt = frac[w_hi]
                num_acc[w_hi] += wt * num_k[w_hi]
                den_acc[w_hi] += wt * den_k[w_hi]

    res = np.where(sub_m & (den_acc > 1e-12), num_acc / np.maximum(den_acc, np.float32(1e-12)), sub_l)
    out[y0:y1, x0:x1][sub_m] = res[sub_m]
    return out


def inward_feather_linear(mask: np.ndarray, radius: int) -> np.ndarray:
    """Inward linear feather ramp matching GeoCERA's geographic boundary feather `clip((d - 1)/r, 0, 1)`."""
    from scipy.ndimage import distance_transform_edt

    m = mask.astype(bool)
    if not m.any() or radius <= 0:
        return m.astype(np.float32)
    padded = np.pad(m, 1, constant_values=False)
    dist = distance_transform_edt(padded)[1:-1, 1:-1]
    return np.where(m, np.clip((dist - 1.0) / float(radius), 0.0, 1.0), 0.0).astype(np.float32)


def inward_feather_smoothstep(mask: np.ndarray, radius: int) -> np.ndarray:
    """Smoothstep inward feather `t^2 (3 - 2t)` with `t = clip(d / r, 0, 1)` strictly inside `mask`."""
    from scipy.ndimage import distance_transform_edt

    m = mask.astype(bool)
    if not m.any():
        return np.zeros(m.shape, dtype=np.float32)
    if radius <= 0:
        return m.astype(np.float32)
    padded = np.pad(m, 1, constant_values=False)
    dist = distance_transform_edt(padded)[1:-1, 1:-1]
    t = np.clip(dist / float(radius), 0.0, 1.0)
    ramp = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return np.where(m, ramp, np.float32(0.0)).astype(np.float32)


def build_ambient_domain(
    caps: np.ndarray,
    ui_mask: np.ndarray,
    owners: np.ndarray,
    stage2_rows: list[dict[str, Any]],
    allowed_labels: set[str],
) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Build M_A = L ∩ allowed_labels \\ (K ∪ U) and deterministic parent_region_id ownership map."""
    h, w = caps.shape
    mask_l_clean = (caps == LIGHT) & (~ui_mask.astype(bool)) & (caps != KEEP)
    parent_id_map = np.full((h, w), -1, dtype=np.int32)
    parent_key_to_int: dict[str, int] = {}
    int_to_label: dict[int, str] = {}

    for idx, row in enumerate(stage2_rows):
        lbl = str(row.get("semantic_label", ""))
        if lbl not in allowed_labels:
            continue
        m = mask_l_clean & (owners == idx)
        if not m.any():
            continue
        pkey = str(row["parent_region_id"])
        if pkey not in parent_key_to_int:
            pid = len(parent_key_to_int)
            parent_key_to_int[pkey] = pid
            int_to_label[pid] = lbl
        parent_id_map[m] = parent_key_to_int[pkey]

    m_a = parent_id_map >= 0
    return m_a, parent_id_map, int_to_label


def precompute_ambient_decomposition(
    f_lin: np.ndarray,
    m_a: np.ndarray,
    parent_id_map: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Precompute masked bilateral base B_j, detail D_j, and component medians m_j on M_A."""
    from scipy.ndimage import label as cc_label

    h, w = m_a.shape
    amb_cfg = cfg["module_a_ambient"]
    sigma_s = float(amb_cfg["sigma_s_factor"]) * float(min(h, w))
    sigma_r = float(amb_cfg["sigma_r_ev"])
    radius = int(math.ceil(float(amb_cfg["kernel_radius_sigmas"]) * sigma_s))
    range_step = float(amb_cfg["bilateral_range_step_ev"])
    feather_r = max(int(amb_cfg["feather_radius_min"]), round(float(amb_cfg["feather_radius_factor"]) * min(h, w)))
    eps = float(amb_cfg["epsilon"])

    y_f = luminance_linear(f_lin)
    log_lum = np.log2(np.maximum(y_f, np.float32(0.0)) + np.float32(eps)).astype(np.float32)

    base_map = log_lum.copy()
    median_map = log_lum.copy()
    component_id_map = np.zeros((h, w), dtype=np.int32)
    component_stats: list[dict[str, Any]] = []

    comp_counter = 0
    for pid in sorted(int(v) for v in np.unique(parent_id_map) if v >= 0):
        pmask = m_a & (parent_id_map == pid)
        cc_map, n_cc = cc_label(pmask)  # 4-connected components per semantic parent
        for ci in range(1, int(n_cc) + 1):
            cmask = cc_map == ci
            comp_counter += 1
            component_id_map[cmask] = comp_counter
            b_comp = masked_bilateral_fast(log_lum, cmask, sigma_s=sigma_s, sigma_r=sigma_r, radius=radius, range_step_ev=range_step)
            b_vals = b_comp[cmask]
            med_val = float(np.median(b_vals))
            base_map[cmask] = b_vals
            median_map[cmask] = np.float32(med_val)
            component_stats.append({
                "component_id": comp_counter,
                "parent_int_id": pid,
                "area_px": int(cmask.sum()),
                "base_median_ev": med_val,
                "base_std_ev": float(b_vals.std()),
            })

    detail_map = (log_lum - base_map).astype(np.float32)
    feather_w = inward_feather_linear(m_a, feather_r)
    return {
        "y_f": y_f,
        "log_lum": log_lum,
        "base_map": base_map,
        "detail_map": detail_map,
        "median_map": median_map,
        "component_id_map": component_id_map,
        "component_stats": component_stats,
        "feather_w": feather_w,
        "sigma_s": sigma_s,
        "sigma_r": sigma_r,
        "kernel_radius": radius,
        "feather_radius": feather_r,
    }


def apply_ambient_relighting(
    f_lin: np.ndarray,
    t_lin: np.ndarray,
    m_a: np.ndarray,
    decomp: dict[str, Any],
    kappa: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Module A base contrast compression in linear RGB with strict R4.2 Light-only bounds."""
    h, w = m_a.shape
    amb_cfg = cfg["module_a_ambient"]
    lo_mult, hi_mult = float(amb_cfg["light_ratio_bounds"][0]), float(amb_cfg["light_ratio_bounds"][1])
    eps = float(amb_cfg["epsilon"])

    if not m_a.any() or abs(float(kappa) - 1.0) <= 1e-12:
        return f_lin.copy(), {
            "m_a_px": int(m_a.sum()),
            "kappa": float(kappa),
            "clamped_px": 0,
            "clamped_frac": 0.0,
            "preexisting_outside_bounds_px": 0,
            "mean_gain_on_m_a": 1.0,
            "base_std_before": float(decomp["base_map"][m_a].std()) if m_a.any() else 0.0,
            "base_std_after": float(decomp["base_map"][m_a].std()) if m_a.any() else 0.0,
            "gain_map": np.ones((h, w), dtype=np.float32),
            "base_after_map": decomp["base_map"].copy(),
        }

    y_f = decomp["y_f"]
    y_t = luminance_linear(t_lin)
    base_before = decomp["base_map"]
    med = decomp["median_map"]
    detail = decomp["detail_map"]
    log_lum = decomp["log_lum"]
    feather_w = decomp["feather_w"]

    base_after = (med + np.float32(kappa) * (base_before - med)).astype(np.float32)
    l_prime = base_after + detail
    g_raw = np.power(np.float32(2.0), l_prime - log_lum).astype(np.float32)

    valid_lum = m_a & (y_f > np.float32(eps))
    y_target_raw = y_f * g_raw
    lo_bound = np.float32(lo_mult) * y_t
    hi_bound = np.float32(hi_mult) * y_t

    preexisting_out = valid_lum & ((y_f < lo_bound) | (y_f > hi_bound))
    # Preserve kappa=1 identity and never push further outside [0.80, 1.20]*Y(T)
    eff_lo = np.minimum(lo_bound, y_f)
    eff_hi = np.maximum(hi_bound, y_f)
    y_bounded = np.clip(y_target_raw, eff_lo, eff_hi)
    clamped_mask = valid_lum & (np.abs(y_bounded - y_target_raw) > np.float32(1e-7))

    g_bounded = np.where(valid_lum, y_bounded / np.maximum(y_f, np.float32(eps)), np.float32(1.0)).astype(np.float32)
    # Apply scalar gain & hue-safe [0, 1] clip, then feather residual back toward F
    proposed = np.clip(f_lin * g_bounded[..., None], np.float32(0.0), np.float32(1.0))
    # Ensure feather is 0 outside M_A
    fw = np.where(valid_lum, feather_w, np.float32(0.0))[..., None]
    out_lin = (f_lin + fw * (proposed - f_lin)).astype(np.float32)
    # Effective luminance ratio map for diagnostics
    y_out = luminance_linear(out_lin)
    eff_gain = np.where(valid_lum, y_out / np.maximum(y_f, np.float32(eps)), np.float32(1.0)).astype(np.float32)

    m_a_px = int(m_a.sum())
    return out_lin, {
        "m_a_px": m_a_px,
        "kappa": float(kappa),
        "clamped_px": int(clamped_mask.sum()),
        "clamped_frac": float(clamped_mask.sum() / max(m_a_px, 1)),
        "preexisting_outside_bounds_px": int(preexisting_out.sum()),
        "mean_gain_on_m_a": float(eff_gain[valid_lum].mean()) if valid_lum.any() else 1.0,
        "base_std_before": float(base_before[m_a].std()) if m_a_px > 0 else 0.0,
        "base_std_after": float(base_after[m_a].std()) if m_a_px > 0 else 0.0,
        "gain_map": eff_gain,
        "base_after_map": base_after,
    }


def apply_control_c1_brightness_matched(
    f_lin: np.ndarray,
    t_lin: np.ndarray,
    m_a: np.ndarray,
    feather_w: np.ndarray,
    target_mean_y_m_a: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """C1 — Ambient Brightness-Matched: uniform scalar gain in M_A matching Ambient mean Y."""
    amb_cfg = cfg["module_a_ambient"]
    lo_mult, hi_mult = float(amb_cfg["light_ratio_bounds"][0]), float(amb_cfg["light_ratio_bounds"][1])
    eps = float(amb_cfg["epsilon"])
    iters = int(cfg["controls"]["c1_bisection_iters"])

    if not m_a.any():
        return f_lin.copy(), {"scalar_gain": 1.0, "target_mean_y": target_mean_y_m_a, "achieved_mean_y": 0.0, "abs_err": 0.0}

    y_f = luminance_linear(f_lin)
    y_t = luminance_linear(t_lin)
    valid_lum = m_a & (y_f > np.float32(eps))
    eff_lo = np.minimum(np.float32(lo_mult) * y_t, y_f)
    eff_hi = np.maximum(np.float32(hi_mult) * y_t, y_f)
    fw = np.where(valid_lum, feather_w, np.float32(0.0))[..., None]

    def _eval(g_scalar: float) -> tuple[np.ndarray, float]:
        y_b = np.clip(y_f * np.float32(g_scalar), eff_lo, eff_hi)
        g_eff = np.where(valid_lum, y_b / np.maximum(y_f, np.float32(eps)), np.float32(1.0)).astype(np.float32)
        prop = np.clip(f_lin * g_eff[..., None], np.float32(0.0), np.float32(1.0))
        out = (f_lin + fw * (prop - f_lin)).astype(np.float32)
        return out, float(luminance_linear(out)[m_a].mean())

    lo, hi = 0.5, 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, mean_y = _eval(mid)
        if mean_y < target_mean_y_m_a:
            lo = mid
        else:
            hi = mid
    best_g = 0.5 * (lo + hi)
    out_lin, achieved = _eval(best_g)
    return out_lin, {
        "scalar_gain": float(best_g),
        "target_mean_y": float(target_mean_y_m_a),
        "achieved_mean_y": float(achieved),
        "abs_err": float(abs(achieved - target_mean_y_m_a)),
    }


# ---------------------------------------------------------------------------
# 3. Module W — Semantic Window Emission & Controls C2 / C3 / C4
# ---------------------------------------------------------------------------


@dataclass
class EligibleWindow:
    instance_id: int
    solo_area_px: int
    w_mask: np.ndarray  # W_i = SOLO_win_i ∩ compat_parent ∩ L \ (K ∪ U)
    w_area_px: int
    a_i: float  # |W_i| / |SOLO_win_i|
    bbox_xyxy: tuple[int, int, int, int]
    parent_region_id: str
    parent_semantic_label: str
    parent_mask: np.ndarray  # exact Stage 1 mask of this parent_region_id
    prob_map_crop: np.ndarray  # P_i(p) cropped to bbox
    feather_crop: np.ndarray  # f_i(p) smoothstep(0, r, d) cropped to bbox
    y_ref_i: float
    y_ref_source: str  # "local_ring" | "parent_fallback" | "empty_skipped"
    n_ref_px: int


def extract_level_c_windows(
    *,
    pred_id: np.ndarray,
    prob_window_building: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    stage1_regions: list[dict[str, Any]],
    stage1_masks: np.ndarray,
    t_lin: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[list[EligibleWindow], np.ndarray]:
    """Extract exact Round 10.0 Level C windows W_i with local facade Y_ref_i from T."""
    from scipy.ndimage import binary_dilation
    from geocera.experimental.round10_0 import extract_solo_instances

    h, w = pred_id.shape
    w_cfg = cfg["module_w_window"]
    amb_cfg = cfg["module_a_ambient"]
    compat_labels = set(w_cfg["compatible_geocera_parents"])
    feather_r = max(int(w_cfg["feather_radius_min"]), round(float(w_cfg["feather_radius_factor"]) * min(h, w)))
    sigma_s = float(amb_cfg["sigma_s_factor"]) * float(min(h, w))
    ring_rad = int(math.ceil(float(amb_cfg["kernel_radius_sigmas"]) * sigma_s))

    mask_l_clean = (caps == LIGHT) & (~ui_mask.astype(bool)) & (caps != KEEP)
    compat_union_parent = np.zeros((h, w), dtype=bool)
    parent_entries: list[tuple[str, str, np.ndarray]] = []
    for reg, m in zip(stage1_regions, stage1_masks, strict=True):
        if reg.get("tier") == "scene":
            continue
        lbl = str(reg.get("semantic_label", ""))
        if lbl in compat_labels:
            mb = m.astype(bool)
            if mb.any():
                compat_union_parent |= mb
                parent_entries.append((str(reg["region_id"]), lbl, mb))

    instances, _, _ = extract_solo_instances(pred_id)
    all_solo_windows = pred_id == int(w_cfg["allowed_solo_pred_id"])
    y_t = luminance_linear(t_lin)

    # Precompute circular structuring element for dilate(W_i, ceil(3*sigma_s))
    yy, xx = np.ogrid[-ring_rad:ring_rad + 1, -ring_rad:ring_rad + 1]
    disk = (xx * xx + yy * yy) <= (ring_rad * ring_rad)

    eligible: list[EligibleWindow] = []
    for inst in instances:
        if inst.pred_id != int(w_cfg["allowed_solo_pred_id"]):
            continue
        w_mask = inst.mask & compat_union_parent & mask_l_clean
        w_area = int(w_mask.sum())
        if w_area <= 0:
            continue

        # Assign dominant Stage 1 compatible parent region
        best_ov = -1
        best_pid, best_lbl, best_pmask = "", "", compat_union_parent
        for pid, lbl, pmask in parent_entries:
            ov = int(np.count_nonzero(w_mask & pmask))
            if ov > best_ov:
                best_ov = ov
                best_pid, best_lbl, best_pmask = pid, lbl, pmask

        ys, xs = np.nonzero(w_mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

        # Local facade reference N_i = (dilate(W_i, ring_rad) \ union_all_windows) ∩ same_parent ∩ L \ (K ∪ U)
        ry0, ry1 = max(0, y0 - ring_rad), min(h, y1 + ring_rad)
        rx0, rx1 = max(0, x0 - ring_rad), min(w, x1 + ring_rad)
        dil_local = binary_dilation(w_mask[ry0:ry1, rx0:rx1], structure=disk)
        n_local = dil_local & (~all_solo_windows[ry0:ry1, rx0:rx1]) & best_pmask[ry0:ry1, rx0:rx1] & mask_l_clean[ry0:ry1, rx0:rx1]
        n_px = int(n_local.sum())
        if n_px > 0:
            y_ref = float(np.median(y_t[ry0:ry1, rx0:rx1][n_local]))
            y_ref_src = "local_ring"
        else:
            fallback_mask = (~all_solo_windows) & best_pmask & mask_l_clean
            n_px = int(fallback_mask.sum())
            if n_px > 0:
                y_ref = float(np.median(y_t[fallback_mask]))
                y_ref_src = "parent_fallback"
            else:
                y_ref = 0.0
                y_ref_src = "empty_skipped"

        f_crop = inward_feather_smoothstep(w_mask[y0:y1, x0:x1], feather_r)
        p_crop = prob_window_building[y0:y1, x0:x1].astype(np.float32)

        eligible.append(
            EligibleWindow(
                instance_id=inst.instance_id,
                solo_area_px=inst.area_px,
                w_mask=w_mask,
                w_area_px=w_area,
                a_i=w_area / float(inst.area_px),
                bbox_xyxy=(x0, y0, x1, y1),
                parent_region_id=best_pid,
                parent_semantic_label=best_lbl,
                parent_mask=best_pmask,
                prob_map_crop=p_crop,
                feather_crop=f_crop,
                y_ref_i=y_ref,
                y_ref_source=y_ref_src,
                n_ref_px=n_px,
            )
        )
    return eligible, all_solo_windows


def sample_window_activations(
    slot_id: str,
    seed: int,
    windows: list[EligibleWindow],
    illuminants: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Sample deterministic (p_i, z_i, illuminant_i) shared across ALL window variants for (slot_id, seed)."""
    w_cfg = cfg["module_w_window"]
    p_lo, p_hi = float(w_cfg["bernoulli_p_range"][0]), float(w_cfg["bernoulli_p_range"][1])
    root_seed = int(cfg["root_seed"])

    draws: list[dict[str, Any]] = []
    for win in windows:
        rng_act = deterministic_rng(slot_id, seed, win.instance_id, "window_activation", root_seed=root_seed)
        p_i = float(rng_act.uniform(p_lo, p_hi))
        z_i = int(rng_act.random() < p_i)

        rng_ill = deterministic_rng(slot_id, seed, win.instance_id, "window_illuminant", root_seed=root_seed)
        ill_idx = int(rng_ill.integers(0, len(illuminants)))
        ill = illuminants[ill_idx]

        skip_reason = None
        if win.y_ref_source == "empty_skipped" or win.y_ref_i <= 0.0:
            skip_reason = "no_valid_facade_reference"
            z_eff = 0
        else:
            z_eff = z_i

        draws.append({
            "instance_id": win.instance_id,
            "p_i": p_i,
            "z_i": z_eff,
            "z_raw": z_i,
            "skip_reason": skip_reason,
            "illuminant_index": ill_idx,
            "illuminant_name": ill["name"],
            "illuminant_source": ill["source"],
            "illuminant_cct": ill["cct"],
            "illuminant_xy": ill["xy"],
            "illuminant_xyz_e": ill["xyz_e"],
            "illuminant_rgb_raw": ill["rgb_linear_raw"],
            "c_i": ill["rgb_linear_norm"],
            "conversion_method": ill["conversion_method"],
        })
    return draws


def apply_headroom_preserving_emission(
    base_lin: np.ndarray,
    emission_lin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Add emission_lin to base_lin with a single per-pixel scalar across RGB preserving hue."""
    pos_e = np.maximum(emission_lin, np.float32(0.0))
    active = np.any(pos_e > np.float32(1e-9), axis=-1)
    if not active.any():
        return base_lin.copy(), np.zeros_like(base_lin), {"emitted_px": 0, "headroom_clamped_px": 0, "headroom_clamped_frac": 0.0}

    headroom = np.maximum(np.float32(0.0), np.float32(1.0) - base_lin)
    # ratio per channel where pos_e > 0, else +inf
    ratio = np.where(pos_e > np.float32(1e-9), headroom / np.maximum(pos_e, np.float32(1e-9)), np.float32(1.0))
    scale = np.minimum(np.float32(1.0), np.min(ratio, axis=-1))
    clamped = active & (scale < np.float32(1.0 - 1e-6))
    eff_emission = pos_e * scale[..., None]
    out_lin = np.clip(base_lin + eff_emission, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    emitted_px = int(active.sum())
    clamped_px = int(clamped.sum())
    return out_lin, eff_emission, {
        "emitted_px": emitted_px,
        "headroom_clamped_px": clamped_px,
        "headroom_clamped_frac": float(clamped_px / max(emitted_px, 1)),
    }


def render_window_emission(
    base_lin: np.ndarray,
    windows: list[EligibleWindow],
    draws: list[dict[str, Any]],
    delta_ev: float,
    *,
    use_q_modulation: bool = True,
    uniform_q_scalar: float = 1.0,
    neutral_white: bool = False,
    neutral_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render additive semantic window emission E = sum_i E_i on top of base_lin with headroom preservation."""
    h, w = base_lin.shape[:2]
    emission = np.zeros((h, w, 3), dtype=np.float32)
    ev_factor = float(2.0 ** float(delta_ev) - 1.0)

    n_active = 0
    active_px = 0
    if ev_factor > 0.0:
        for win, dr in zip(windows, draws, strict=True):
            if dr["z_i"] != 1:
                continue
            n_active += 1
            active_px += win.w_area_px
            x0, y0, x1, y1 = win.bbox_xyxy
            m_crop = win.w_mask[y0:y1, x0:x1]
            if use_q_modulation:
                q_crop = win.prob_map_crop * np.float32(win.a_i)
            else:
                q_crop = np.full_like(win.prob_map_crop, np.float32(uniform_q_scalar))
            c_vec = np.ones(3, dtype=np.float32) * np.float32(neutral_scale) if neutral_white else np.asarray(dr["c_i"], dtype=np.float32)
            coeff = (q_crop * win.feather_crop * np.float32(ev_factor * win.y_ref_i)) * m_crop.astype(np.float32)
            emission[y0:y1, x0:x1] += coeff[..., None] * c_vec[None, None, :]

    out_lin, eff_emission, hr_stats = apply_headroom_preserving_emission(base_lin, emission)
    y_eff = luminance_linear(eff_emission)
    return out_lin, eff_emission, {
        "delta_ev": float(delta_ev),
        "n_active_windows": n_active,
        "active_window_px": active_px,
        "total_emission_luminance": float(y_eff.sum()),
        **hr_stats,
    }


def apply_control_c3_uniform_matched(
    f_lin: np.ndarray,
    windows: list[EligibleWindow],
    draws: list[dict[str, Any]],
    delta_ev: float,
    target_emission_lum: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """C3 — Uniform Window Matched: replace spatial q_i(p) with scalar matched to W-only post-compositing luminance."""
    iters = int(cfg["controls"]["c3_bisection_iters"])
    if target_emission_lum <= 1e-9 or not any(d["z_i"] == 1 for d in draws):
        return f_lin.copy(), np.zeros_like(f_lin), {
            "matched_scalar": 0.0,
            "target_emission_lum": float(target_emission_lum),
            "achieved_emission_lum": 0.0,
            "abs_err": 0.0,
            "rel_err": 0.0,
            "headroom_clamped_frac": 0.0,
        }

    lo, hi = 0.0, 2.0
    # Expand hi if needed
    for _ in range(10):
        _, _, st = render_window_emission(f_lin, windows, draws, delta_ev, use_q_modulation=False, uniform_q_scalar=hi)
        if st["total_emission_luminance"] >= target_emission_lum or hi > 64.0:
            break
        hi *= 2.0

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, _, st = render_window_emission(f_lin, windows, draws, delta_ev, use_q_modulation=False, uniform_q_scalar=mid)
        if st["total_emission_luminance"] < target_emission_lum:
            lo = mid
        else:
            hi = mid
    best = 0.5 * (lo + hi)
    out_lin, eff_e, st = render_window_emission(f_lin, windows, draws, delta_ev, use_q_modulation=False, uniform_q_scalar=best)
    ach = st["total_emission_luminance"]
    return out_lin, eff_e, {
        "matched_scalar": float(best),
        "target_emission_lum": float(target_emission_lum),
        "achieved_emission_lum": float(ach),
        "abs_err": float(abs(ach - target_emission_lum)),
        "rel_err": float(abs(ach - target_emission_lum) / max(target_emission_lum, 1e-9)),
        "headroom_clamped_frac": st["headroom_clamped_frac"],
    }


def apply_control_c4_neutral_matched(
    f_lin: np.ndarray,
    windows: list[EligibleWindow],
    draws: list[dict[str, Any]],
    delta_ev: float,
    target_emission_lum: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """C4 — Neutral Window Matched: c_i=(1,1,1) matched to W-only post-compositing luminance after headroom."""
    iters = int(cfg["controls"]["c4_bisection_iters"])
    if target_emission_lum <= 1e-9 or not any(d["z_i"] == 1 for d in draws):
        return f_lin.copy(), np.zeros_like(f_lin), {
            "matched_scalar": 0.0,
            "target_emission_lum": float(target_emission_lum),
            "achieved_emission_lum": 0.0,
            "abs_err": 0.0,
            "rel_err": 0.0,
            "headroom_clamped_frac": 0.0,
        }

    lo, hi = 0.0, 2.0
    for _ in range(10):
        _, _, st = render_window_emission(f_lin, windows, draws, delta_ev, neutral_white=True, neutral_scale=hi)
        if st["total_emission_luminance"] >= target_emission_lum or hi > 64.0:
            break
        hi *= 2.0

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, _, st = render_window_emission(f_lin, windows, draws, delta_ev, neutral_white=True, neutral_scale=mid)
        if st["total_emission_luminance"] < target_emission_lum:
            lo = mid
        else:
            hi = mid
    best = 0.5 * (lo + hi)
    out_lin, eff_e, st = render_window_emission(f_lin, windows, draws, delta_ev, neutral_white=True, neutral_scale=best)
    ach = st["total_emission_luminance"]
    return out_lin, eff_e, {
        "matched_scalar": float(best),
        "target_emission_lum": float(target_emission_lum),
        "achieved_emission_lum": float(ach),
        "abs_err": float(abs(ach - target_emission_lum)),
        "rel_err": float(abs(ach - target_emission_lum) / max(target_emission_lum, 1e-9)),
        "headroom_clamped_frac": st["headroom_clamped_frac"],
    }


def generate_control_c2_shuffled_shifts(
    *,
    slot_id: str,
    seed: int,
    f_lin: np.ndarray,
    windows: list[EligibleWindow],
    draws: list[dict[str, Any]],
    all_solo_windows: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    delta_ev: float,
    target_emission_lum: float,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """C2 — Spatially Shuffled Window: up to 8 valid deterministic shifts strictly inside same facade L \\ (K ∪ U ∪ windows)."""
    h, w = f_lin.shape[:2]
    max_shifts = int(cfg["controls"]["c2_max_shifts"])
    max_trials = int(cfg["controls"]["c2_max_search_trials"])
    root_seed = int(cfg["root_seed"])
    ev_factor = float(2.0 ** float(delta_ev) - 1.0)
    mask_l_clean = (caps == LIGHT) & (~ui_mask.astype(bool)) & (caps != KEEP)

    active_items = [(win, dr) for win, dr in zip(windows, draws, strict=True) if dr["z_i"] == 1]
    if not active_items or ev_factor <= 0.0:
        return [], {"status": "no_active_windows", "n_valid_shifts": 0, "n_active_windows": 0}

    # Sort largest windows first so packing non-overlapping shifts succeeds more often
    active_items.sort(key=lambda item: (-item[0].w_area_px, item[0].instance_id))

    # Precompute valid non-window placement canvas per parent_region_id
    parent_canvas: dict[str, np.ndarray] = {}
    for win, _ in active_items:
        if win.parent_region_id not in parent_canvas:
            parent_canvas[win.parent_region_id] = win.parent_mask & mask_l_clean & (~all_solo_windows)

    rng = deterministic_rng(slot_id, seed, "all", "c2_shuffled_window", root_seed=root_seed)
    valid_shifts: list[dict[str, Any]] = []
    seen_signatures: set[tuple[tuple[int, int, int], ...]] = set()

    for _ in range(max_trials):
        if len(valid_shifts) >= max_shifts:
            break
        occupied = np.zeros((h, w), dtype=bool)
        emission = np.zeros((h, w, 3), dtype=np.float32)
        placements: list[tuple[int, int, int]] = []
        all_placed = True

        for win, dr in active_items:
            canvas = parent_canvas[win.parent_region_id] & (~occupied)
            x0, y0, x1, y1 = win.bbox_xyxy
            bh, bw = y1 - y0, x1 - x0
            m_crop = win.w_mask[y0:y1, x0:x1]

            # Valid top-left anchor bounds inside canvas bbox
            cy, cx = np.nonzero(canvas)
            if cy.size < win.w_area_px:
                all_placed = False
                break
            min_y, max_y = int(cy.min()), int(cy.max()) - bh + 1
            min_x, max_x = int(cx.min()), int(cx.max()) - bw + 1
            if max_y < min_y or max_x < min_x:
                all_placed = False
                break

            placed_this = False
            for _try in range(40):
                ny0 = int(rng.integers(min_y, max_y + 1))
                nx0 = int(rng.integers(min_x, max_x + 1))
                if ny0 == y0 and nx0 == x0:
                    continue
                if np.all(canvas[ny0:ny0 + bh, nx0:nx0 + bw][m_crop]):
                    # Place exact emission patch of this window at (ny0, nx0)
                    q_crop = win.prob_map_crop * np.float32(win.a_i)
                    c_vec = np.asarray(dr["c_i"], dtype=np.float32)
                    coeff = (q_crop * win.feather_crop * np.float32(ev_factor * win.y_ref_i)) * m_crop.astype(np.float32)
                    emission[ny0:ny0 + bh, nx0:nx0 + bw] += coeff[..., None] * c_vec[None, None, :]
                    occupied[ny0:ny0 + bh, nx0:nx0 + bw] |= m_crop
                    placements.append((win.instance_id, ny0 - y0, nx0 - x0))
                    placed_this = True
                    break
            if not placed_this:
                all_placed = False
                break

        if all_placed:
            sig = tuple(placements)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            out_lin, eff_e, hr_st = apply_headroom_preserving_emission(f_lin, emission)
            ach = float(luminance_linear(eff_e).sum())
            valid_shifts.append({
                "shift_index": len(valid_shifts),
                "placements": placements,
                "allowed_mask": occupied,
                "out_lin": out_lin,
                "eff_emission": eff_e,
                "achieved_emission_lum": ach,
                "target_emission_lum": float(target_emission_lum),
                "abs_err": float(abs(ach - target_emission_lum)),
                "rel_err": float(abs(ach - target_emission_lum) / max(target_emission_lum, 1e-9)),
                "headroom_clamped_frac": hr_st["headroom_clamped_frac"],
            })

    status = "ok" if valid_shifts else "NA_insufficient_nonwindow_facade_space"
    return valid_shifts, {
        "status": status,
        "n_valid_shifts": len(valid_shifts),
        "n_active_windows": len(active_items),
        "max_shifts_requested": max_shifts,
    }


# ---------------------------------------------------------------------------
# 4. Hard Keep / UI / Outside-Mask Enforcement & Photometric Diagnostics
# ---------------------------------------------------------------------------


def enforce_hard_keep_and_verify(
    proposed_lin: np.ndarray,
    *,
    rgb_x: np.ndarray,
    rgb_t: np.ndarray,
    rgb_f: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    allowed_edit_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert to sRGB uint8, enforce Hard Keep/UI/outside-mask invariants, and verify zero errors."""
    if not np.isfinite(proposed_lin).all():
        raise ValueError("Non-finite values in linear composite before quantization")
    out = linear_f32_to_srgb_u8(proposed_lin)
    mask_k = caps == KEEP
    mask_r = caps == INPAINT
    mask_u = ui_mask.astype(bool)
    mask_k_no_u = mask_k & (~mask_u)
    allowed = allowed_edit_mask.astype(bool) & (~mask_k) & (~mask_u) & (~mask_r)

    # Strict byte copy enforcement (Section 7)
    out[~allowed] = rgb_f[~allowed]
    out[mask_k_no_u] = rgb_t[mask_k_no_u]
    out[mask_u] = rgb_x[mask_u]

    # Exact verification
    keep_err = int(np.max(np.abs(out[mask_k_no_u].astype(np.int16) - rgb_t[mask_k_no_u].astype(np.int16)))) if mask_k_no_u.any() else 0
    ui_err = int(np.max(np.abs(out[mask_u].astype(np.int16) - rgb_x[mask_u].astype(np.int16)))) if mask_u.any() else 0
    outside_err = int(np.max(np.abs(out[~allowed].astype(np.int16) - rgb_f[~allowed].astype(np.int16)))) if (~allowed).any() else 0
    r_err = int(np.max(np.abs(out[mask_r].astype(np.int16) - rgb_f[mask_r].astype(np.int16)))) if mask_r.any() else 0

    if keep_err != 0 or ui_err != 0 or outside_err != 0 or r_err != 0:
        raise AssertionError(
            f"Hard invariant violation: keep_err={keep_err}, ui_err={ui_err}, outside_err={outside_err}, r_err={r_err}"
        )

    return out, {
        "keep_pixel_error": keep_err,
        "ui_byte_error": ui_err,
        "outside_allowed_error": outside_err,
        "r_unchanged_error": r_err,
    }


def _highpass_correlation(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray, sigma: float = 2.0) -> float:
    from scipy.ndimage import gaussian_filter

    m = mask.astype(bool)
    if int(m.sum()) < 16:
        return float("nan")
    ya = luminance_linear(srgb_u8_to_linear_f32(img_a))
    yb = luminance_linear(srgb_u8_to_linear_f32(img_b))
    ha = (ya - gaussian_filter(ya, sigma=sigma))[m].astype(np.float64)
    hb = (yb - gaussian_filter(yb, sigma=sigma))[m].astype(np.float64)
    sa, sb = float(ha.std()), float(hb.std())
    if sa < 1e-9 or sb < 1e-9:
        return 1.0 if abs(sa - sb) < 1e-9 else 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def compute_photometric_diagnostics(
    *,
    rgb_syn: np.ndarray,
    rgb_f: np.ndarray,
    rgb_t: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    m_a: np.ndarray,
    w_union: np.ndarray,
    active_w_union: np.ndarray,
    decomp_f: dict[str, Any],
) -> dict[str, Any]:
    """Compute comprehensive photometric, boundary, chroma-drift, and high-frequency preservation metrics."""
    from scipy.ndimage import binary_dilation, binary_erosion

    syn_lin = srgb_u8_to_linear_f32(rgb_syn)
    f_lin = srgb_u8_to_linear_f32(rgb_f)
    y_syn = luminance_linear(syn_lin)
    y_f = luminance_linear(f_lin)

    non_ui = ~ui_mask.astype(bool)
    mask_k = (caps == KEEP) & non_ui
    mask_l = (caps == LIGHT) & non_ui
    mask_r = (caps == INPAINT) & non_ui
    fg_eval = m_a if m_a.any() else mask_l

    # High-frequency correlation on foreground (M_A or L)
    hf_corr = _highpass_correlation(rgb_f, rgb_syn, fg_eval)

    # Boundary MAE and gradient discontinuity along boundary of M_A (or W)
    edit_region = m_a | active_w_union
    if edit_region.any():
        ring_in = edit_region & (~binary_erosion(edit_region))
        ring_out = binary_dilation(edit_region) & (~edit_region) & non_ui
        ring_all = ring_in | ring_out
        boundary_mae = float(np.abs(rgb_syn[ring_all].astype(np.float32) - rgb_f[ring_all].astype(np.float32)).mean()) if ring_all.any() else 0.0
        # Gradient discontinuity: |grad(syn) - grad(F)| across edit boundary
        gx_s = np.abs(np.diff(y_syn, axis=1, prepend=y_syn[:, :1]))
        gy_s = np.abs(np.diff(y_syn, axis=0, prepend=y_syn[:1, :]))
        gx_f = np.abs(np.diff(y_f, axis=1, prepend=y_f[:, :1]))
        gy_f = np.abs(np.diff(y_f, axis=0, prepend=y_f[:1, :]))
        grad_disc = float(np.abs((gx_s + gy_s) - (gx_f + gy_f))[ring_all].mean()) if ring_all.any() else 0.0
    else:
        boundary_mae = 0.0
        grad_disc = 0.0

    # Window boundary artifact specifically around active_w_union
    if active_w_union.any():
        w_ring = (active_w_union & (~binary_erosion(active_w_union))) | (binary_dilation(active_w_union) & (~active_w_union) & non_ui)
        win_boundary_mae = float(np.abs(rgb_syn[w_ring].astype(np.float32) - rgb_f[w_ring].astype(np.float32)).mean())
    else:
        win_boundary_mae = 0.0

    # Chroma drift outside W (L2 of normalized RGB chromaticity difference on M_A \ W)
    outside_w = m_a & (~w_union) & (y_f > np.float32(1e-3)) & (y_syn > np.float32(1e-3))
    if outside_w.any():
        ch_f = f_lin[outside_w] / np.maximum(f_lin[outside_w].sum(axis=-1, keepdims=True), np.float32(1e-6))
        ch_s = syn_lin[outside_w] / np.maximum(syn_lin[outside_w].sum(axis=-1, keepdims=True), np.float32(1e-6))
        chroma_drift_outside_w = float(np.linalg.norm(ch_s - ch_f, axis=-1).mean())
    else:
        chroma_drift_outside_w = 0.0

    # Window-to-facade contrast (on active windows vs non-window L facade)
    non_w_l = mask_l & (~w_union)
    if active_w_union.any() and non_w_l.any():
        w_med_y = float(np.median(y_syn[active_w_union]))
        fac_med_y = float(np.median(y_syn[non_w_l]))
        w_to_fac_ratio = float((w_med_y + EPSILON) / (fac_med_y + EPSILON))
        w_to_fac_ev = float(math.log2(max(w_to_fac_ratio, 1e-6)))
    else:
        w_to_fac_ratio = float("nan")
        w_to_fac_ev = float("nan")

    # Foreground illumination contrast (IQR in EV on M_A)
    if fg_eval.any():
        log_y_syn = np.log2(y_syn[fg_eval] + np.float32(EPSILON))
        fg_contrast_ev_iqr = float(np.quantile(log_y_syn, 0.75) - np.quantile(log_y_syn, 0.25))
        fg_contrast_ev_std = float(log_y_syn.std())
        detail_pres = _highpass_correlation(rgb_f, rgb_syn, fg_eval, sigma=1.5)
    else:
        fg_contrast_ev_iqr = float("nan")
        fg_contrast_ev_std = float("nan")
        detail_pres = float("nan")

    diff_f = np.abs(rgb_syn.astype(np.float32) - rgb_f.astype(np.float32))
    changed_frac = float(np.any(rgb_syn != rgb_f, axis=-1)[non_ui].mean())

    return {
        "mean_lum_non_ui": float(y_syn[non_ui].mean()),
        "median_lum_non_ui": float(np.median(y_syn[non_ui])),
        "mean_lum_m_a": float(y_syn[m_a].mean()) if m_a.any() else float("nan"),
        "fg_contrast_ev_iqr": fg_contrast_ev_iqr,
        "fg_contrast_ev_std": fg_contrast_ev_std,
        "fg_highpass_corr": hf_corr,
        "detail_preservation_corr": detail_pres,
        "boundary_mae": boundary_mae,
        "boundary_grad_disc": grad_disc,
        "win_boundary_mae": win_boundary_mae,
        "chroma_drift_outside_w": chroma_drift_outside_w,
        "window_to_facade_ratio": w_to_fac_ratio,
        "window_to_facade_ev": w_to_fac_ev,
        "rgb_mae_all_non_ui": float(diff_f[non_ui].mean()),
        "rgb_mae_K": float(diff_f[mask_k].mean()) if mask_k.any() else 0.0,
        "rgb_mae_L": float(diff_f[mask_l].mean()) if mask_l.any() else 0.0,
        "rgb_mae_R": float(diff_f[mask_r].mean()) if mask_r.any() else 0.0,
        "rgb_mae_W": float(diff_f[active_w_union].mean()) if active_w_union.any() else 0.0,
        "changed_pixel_frac_non_ui": changed_frac,
    }


# ---------------------------------------------------------------------------
# 5. Source-Level Statistical Analysis (Exact Permutation, Holm, 2x2 Factorial)
# ---------------------------------------------------------------------------


def exact_paired_permutation_pvalue(deltas: np.ndarray) -> float:
    """Two-sided exact paired sign-flip permutation p-value over n <= 16 sources."""
    d = np.asarray(deltas, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n == 0:
        return float("nan")
    obs = abs(float(d.mean()))
    if obs <= 1e-15:
        return 1.0
    if n > 16:
        raise ValueError("Exact enumeration intended for small n <= 16")
    total = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(float(np.dot(d, signs)) / n)
        if val >= obs - 1e-12:
            extreme += 1
    return float(extreme / total)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving NaN entries)."""
    indexed = [(i, p) for i, p in enumerate(p_values) if math.isfinite(p)]
    m = len(indexed)
    out = [float("nan")] * len(p_values)
    if m == 0:
        return out
    indexed.sort(key=lambda t: t[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def summarize_paired_deltas(source_ids: list[str], a_vals: list[float], b_vals: list[float], eps_tie: float = 1e-9) -> dict[str, Any]:
    """Paired summary of (a - b) aggregated at source level with W/T/L, LOSO, and exact permutation p."""
    pairs = [
        (sid, float(a) - float(b))
        for sid, a, b in zip(source_ids, a_vals, b_vals, strict=True)
        if math.isfinite(a) and math.isfinite(b)
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n_sources": 0, "mean_delta": float("nan"), "std_delta": float("nan"),
            "median_delta": float("nan"), "min_delta": float("nan"), "max_delta": float("nan"),
            "wins": 0, "ties": 0, "losses": 0, "p_exact_perm": float("nan"),
            "loso_min_mean": float("nan"), "loso_max_mean": float("nan"),
        }
    deltas = np.array([p[1] for p in pairs], dtype=np.float64)
    wins = int(np.sum(deltas > eps_tie))
    losses = int(np.sum(deltas < -eps_tie))
    ties = n - wins - losses
    loso_means = [float(np.delete(deltas, i).mean()) for i in range(n)] if n > 1 else [float(deltas[0])]
    return {
        "n_sources": n,
        "mean_delta": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=1)) if n > 1 else 0.0,
        "median_delta": float(np.median(deltas)),
        "min_delta": float(deltas.min()),
        "max_delta": float(deltas.max()),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_exact_perm": exact_paired_permutation_pvalue(deltas),
        "loso_min_mean": float(min(loso_means)),
        "loso_max_mean": float(max(loso_means)),
    }


def compute_factorial_2x2(
    source_ids: list[str],
    y00: list[float],
    y10: list[float],
    y01: list[float],
    y11: list[float],
) -> dict[str, dict[str, Any]]:
    """Compute source-level 2x2 factorial Ambient main, Window main, and Ambient x Window interaction."""
    amb_main, win_main, inter = [], [], []
    valid_ids = []
    for sid, v00, v10, v01, v11 in zip(source_ids, y00, y10, y01, y11, strict=True):
        if all(math.isfinite(v) for v in (v00, v10, v01, v11)):
            valid_ids.append(sid)
            amb_main.append(0.5 * ((v10 - v00) + (v11 - v01)))
            win_main.append(0.5 * ((v01 - v00) + (v11 - v10)))
            inter.append((v11 - v10) - (v01 - v00))
    zeros = [0.0] * len(valid_ids)
    return {
        "ambient_main": summarize_paired_deltas(valid_ids, amb_main, zeros),
        "window_main": summarize_paired_deltas(valid_ids, win_main, zeros),
        "ambient_x_window_interaction": summarize_paired_deltas(valid_ids, inter, zeros),
    }
