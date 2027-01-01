"""Experimental Phase 5 Round 12.4 — Generation Impact Evaluation & Global Illumination (`S_L=0`) Diagnostic Library.

Pure, unit-tested pixel/region metrics for Section 9 (Image-Level Evaluation) and Section 10
(Global Illumination — Diagnostic Only; ZERO changes to Stage 3 R4.2 hyperparameters or S_L=0!):
  - Region-specific change / luminance / color-temperature / gradient-texture diagnostics for Sky,
    Road, Building, Vegetation, and Light-only (`L`) regions.
  - 5-way spatial artifact attribution along grid/internal boundaries (comparing Original X, Exposure T,
    Diffusion Proposal P, and Final Synthetic F at the EXACT same pixel coordinates!).
  - Section 10 Global Illumination (`S_L = 0`) diagnostic quantifying:
      * Sky/Road vs Building/Vegetation/Light luminance contrast drift (`Delta_Y`),
      * Color temperature (warm-cool `R-B` / CIE-b* opponent axis) inconsistency between Sky/Road and Light,
      * Shadow contrast preservation / inconsistency proxy on Light vs Inpaint regions,
      * Effective Light diversity vs Exposure-only `T` (`mean_abs_diff(F_L, T_L)` & fraction of `L` pixels
        differing from `T` by >= 3/255 or >= 8/255!).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def rgb_to_linear_luma(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact sRGB -> linear luminance Y in [0, 1] (FP32)."""
    s = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, np.power(np.clip((s + 0.055) / 1.055, 0.0, 1.0), 2.4))
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def rgb_to_warm_cool_index(rgb_u8: np.ndarray) -> np.ndarray:
    """Normalized chromatic warmth index `(R - B) / (R + G + B + eps)` in [-1, 1] (color-temp proxy)."""
    f = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    denom = f[..., 0] + f[..., 1] + f[..., 2] + 1e-4
    return (f[..., 0] - f[..., 2]) / denom


def compute_road_texture_ratio(rgb_orig: np.ndarray, rgb_syn: np.ndarray, road_mask: np.ndarray) -> float | str:
    """Ratio of high-frequency Laplacian energy inside `road_mask` (Synthetic / Original).

    Values >> 1.0 indicate abnormal high-frequency speckle/grain/fake-texture generation on roads;
    values << 1.0 indicate over-smoothing/blurring of natural pavement texture.
    """
    m = np.asarray(road_mask, dtype=bool)
    if int(m.sum()) < 64:
        return ""

    def _hf_energy(im: np.ndarray) -> float:
        y = rgb_to_linear_luma(im)
        # 4-neighbor discrete Laplacian magnitude inside interior pixels
        lap = np.abs(4.0 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
        mi = m[1:-1, 1:-1]
        return float(lap[mi].mean()) if mi.any() else 0.0

    e_orig = _hf_energy(rgb_orig)
    e_syn = _hf_energy(rgb_syn)
    if e_orig < 1e-7:
        return ""
    return round(e_syn / e_orig, 4)


def compute_boundary_gradient_step_attribution(
    rgb_orig: np.ndarray,
    rgb_t: np.ndarray,
    rgb_prop: np.ndarray,
    rgb_final: np.ndarray,
    boundary_edges_h: list[tuple[int, np.ndarray]],
    boundary_edges_v: list[tuple[int, np.ndarray]],
) -> dict[str, Any]:
    """Measure paired luminance/RGB jump across the EXACT same spatial coordinates in Original X,
    Exposure T, Diffusion Proposal P, and Final Synthetic F to attribute artifacts across:
      A. Present in source X
      D. Introduced in Diffusion Proposal P
      E. Introduced in Compositing (Final F minus Proposal P)
    """
    def _mean_jump(im: np.ndarray) -> float:
        f = np.asarray(im, dtype=np.float32) / 255.0
        diffs: list[np.ndarray] = []
        for yc, mask_1d in boundary_edges_h:
            if mask_1d.any():
                d = np.linalg.norm(f[yc - 1, mask_1d] - f[yc, mask_1d], axis=-1)
                diffs.append(d)
        for xc, mask_1d in boundary_edges_v:
            if mask_1d.any():
                d = np.linalg.norm(f[mask_1d, xc - 1] - f[mask_1d, xc], axis=-1)
                diffs.append(d)
        if not diffs:
            return float("nan")
        return float(np.concatenate(diffs).mean())

    n_px = sum(int(m.sum()) for _, m in boundary_edges_h) + sum(int(m.sum()) for _, m in boundary_edges_v)
    if n_px == 0:
        return {
            "n_boundary_px": 0,
            "jump_orig": "", "jump_T": "", "jump_prop": "", "jump_final": "",
            "excess_final_over_T": "", "excess_prop_over_T": "", "compositing_jump_delta": "",
        }
    jo = _mean_jump(rgb_orig)
    jt = _mean_jump(rgb_t)
    jp = _mean_jump(rgb_prop)
    jf = _mean_jump(rgb_final)
    return {
        "n_boundary_px": n_px,
        "jump_orig": round(jo, 5),
        "jump_T": round(jt, 5),
        "jump_prop": round(jp, 5),
        "jump_final": round(jf, 5),
        "excess_final_over_T": round(jf - jt, 5),
        "excess_prop_over_T": round(jp - jt, 5),
        "compositing_jump_delta": round(jf - jp, 5),
    }


def compute_global_illumination_sl0_diagnostic(
    rgb_orig: np.ndarray,
    rgb_t: np.ndarray,
    rgb_final: np.ndarray,
    caps: np.ndarray,
    sky_mask: np.ndarray,
    road_mask: np.ndarray,
    bld_mask: np.ndarray,
    veg_mask: np.ndarray,
    non_u0: np.ndarray,
) -> dict[str, Any]:
    """Section 10 — Global Illumination (`S_L = 0`) Diagnostic ONLY (ZERO changes to Stage 3!).

    Measures:
    1. Mean linear luminance Y of Sky-Inpaint, Road-Inpaint, Building-Light, Vegetation-Light, and all Light `L`.
    2. Sky-to-Light & Road-to-Light luminance mismatch drift relative to Exposure-only `T`
       (detects "night sky + daytime building" or "dark wet road + mismatched vegetation").
    3. Chromatic warmth (color-temperature proxy `R-B`) gap between Inpaint Sky/Road and Light `L` regions.
    4. Shadow-contrast proxy (90th-10th percentile luminance spread) in `L` vs `T`.
    5. Effective `Light` diversity vs `T`: mean |F - T| (0..255) on `L`, and fraction of `L` pixels
       changing by >= 3/255 or >= 8/255 relative to `T`!
    """
    nu0 = np.asarray(non_u0, dtype=bool)
    c = np.asarray(caps, dtype=np.uint8)
    m_l = (c == CAP_LIGHT) & nu0
    m_r = (c == INPAINT) & nu0
    m_sky_r = np.asarray(sky_mask, dtype=bool) & m_r
    m_rd_r = np.asarray(road_mask, dtype=bool) & m_r
    m_bld_l = np.asarray(bld_mask, dtype=bool) & m_l
    m_veg_l = np.asarray(veg_mask, dtype=bool) & m_l

    y_o = rgb_to_linear_luma(rgb_orig)
    y_t = rgb_to_linear_luma(rgb_t)
    y_f = rgb_to_linear_luma(rgb_final)

    w_t = rgb_to_warm_cool_index(rgb_t)
    w_f = rgb_to_warm_cool_index(rgb_final)

    def _m(arr: np.ndarray, mask: np.ndarray) -> float | None:
        return float(arr[mask].mean()) if int(mask.sum()) >= 16 else None

    def _r(v: float | None, nd: int = 4) -> float | str:
        return round(v, nd) if (v is not None and math.isfinite(v)) else ""

    y_sky_f, y_sky_t = _m(y_f, m_sky_r), _m(y_t, m_sky_r)
    y_rd_f, y_rd_t = _m(y_f, m_rd_r), _m(y_t, m_rd_r)
    y_l_f, y_l_t = _m(y_f, m_l), _m(y_t, m_l)
    y_bld_f, y_bld_t = _m(y_f, m_bld_l), _m(y_t, m_bld_l)
    y_veg_f, y_veg_t = _m(y_f, m_veg_l), _m(y_t, m_veg_l)

    w_sky_f, w_sky_t = _m(w_f, m_sky_r), _m(w_t, m_sky_r)
    w_l_f, w_l_t = _m(w_f, m_l), _m(w_t, m_l)
    w_bld_f = _m(w_f, m_bld_l)

    # Luminance drift of Sky/Road relative to Light (0 = perfectly harmonized with T; negative = Sky darkened more than Light!)
    sky_vs_l_drift = ((y_sky_f - y_l_f) - (y_sky_t - y_l_t)) if (None not in (y_sky_f, y_l_f, y_sky_t, y_l_t)) else None
    sky_vs_bld_drift = ((y_sky_f - y_bld_f) - (y_sky_t - y_bld_t)) if (None not in (y_sky_f, y_bld_f, y_sky_t, y_bld_t)) else None
    rd_vs_veg_drift = ((y_rd_f - y_veg_f) - (y_rd_t - y_veg_t)) if (None not in (y_rd_f, y_veg_f, y_rd_t, y_veg_t)) else None
    colortemp_sky_vs_l_drift = ((w_sky_f - w_l_f) - (w_sky_t - w_l_t)) if (None not in (w_sky_f, w_l_f, w_sky_t, w_l_t)) else None

    # Effective Light diversity vs T (`S_L = 0` check!)
    n_l = int(m_l.sum())
    if n_l > 0:
        diff_l_u8 = np.abs(rgb_final.astype(np.float32) - rgb_t.astype(np.float32)).mean(axis=-1)[m_l]
        light_mae_vs_t_u8 = float(diff_l_u8.mean())
        light_frac_gt3_pct = float((diff_l_u8 >= 3.0).mean() * 100.0)
        light_frac_gt8_pct = float((diff_l_u8 >= 8.0).mean() * 100.0)
        # Shadow contrast spread (P90 - P10 luma) ratio F / T inside L
        sp_t = float(np.percentile(y_t[m_l], 90) - np.percentile(y_t[m_l], 10))
        sp_f = float(np.percentile(y_f[m_l], 90) - np.percentile(y_f[m_l], 10))
        shadow_spread_ratio_l = (sp_f / sp_t) if sp_t > 1e-5 else None
    else:
        light_mae_vs_t_u8 = None
        light_frac_gt3_pct = None
        light_frac_gt8_pct = None
        shadow_spread_ratio_l = None

    return {
        "light_area_pct": round(100.0 * n_l / max(int(nu0.sum()), 1), 3),
        "inpaint_area_pct": round(100.0 * int(m_r.sum()) / max(int(nu0.sum()), 1), 3),
        "y_sky_inpaint_F": _r(y_sky_f),
        "y_road_inpaint_F": _r(y_rd_f),
        "y_light_F": _r(y_l_f),
        "y_bld_light_F": _r(y_bld_f),
        "y_veg_light_F": _r(y_veg_f),
        "luma_drift_sky_vs_light": _r(sky_vs_l_drift),
        "luma_drift_sky_vs_bld": _r(sky_vs_bld_drift),
        "luma_drift_road_vs_veg": _r(rd_vs_veg_drift),
        "warmth_sky_F": _r(w_sky_f),
        "warmth_light_F": _r(w_l_f),
        "warmth_bld_F": _r(w_bld_f),
        "colortemp_drift_sky_vs_light": _r(colortemp_sky_vs_l_drift),
        "shadow_spread_ratio_light_F_over_T": _r(shadow_spread_ratio_l),
        "light_mae_vs_T_u8": _r(light_mae_vs_t_u8, 3),
        "light_pct_diff_ge3_u8": _r(light_frac_gt3_pct, 2),
        "light_pct_diff_ge8_u8": _r(light_frac_gt8_pct, 2),
    }
