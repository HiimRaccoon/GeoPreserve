"""Experimental Phase 5 Round 9.1:
Final Light Rain Refinement — Bounded Reflection, Mask Robustness & Rain Visibility.

Strictly isolated inside ``src/geocera/experimental/``. Does not modify core
R4.2 generation, configs/base.json, configs/r42.json, Stage 0-2 artifacts,
candidates A8.2/R8.6, historical Round 9 artifacts, or Phase 6 training.

CascadeRS Attribution & License Notice:
  Selected procedural wet-reflection and depth-aware rain-streak mechanics
  are adapted from CascadeRS (CascadeRainSynthesis, commit
  7c480e11f93fc008dc824ed272cddec8522bb135,
  https://github.com/nis-research/CascadeRainSynthesis), licensed under the
  MIT License — Copyright (c) 2026 Nicola Strisciuglio's team @UTwente.

  Round 9.1 introduces:
    - Scientific audit helpers for inward feather (3px geographic vs 24px 3x3 XAI
      grid-only) and faithful CascadeRS channel-order parity (15-bit OpenCV
      COLOR_BGR2GRAY applied to RGB uint8 array after weather_render.py's BGR->RGB
      flip, with uint8 rounding).
    - Symmetric normalized reflection contrast c = (Y_R - B_F) / (Y_R + B_F + eps)
      yielding mathematically bounded gain g = 1 + alpha * c in [1 - lambda_W, 1 + lambda_W].
    - Mask-support-aware reflection C(p) = clip(G(M_W) / (G(M_road) + eps), 0, 1)
      using the locked reflection Gaussian kernel to attenuate polka-dot contrast
      around perforated Keep holes without modifying any Keep pixel.
    - Rain streak refinements S1 (0.5x opacity), S2 (1px thin streaks), and S3
      (1px thin streaks scalar-matched to S0 editable opacity), plus scientific
      controls C1 (global uniform XAI across 9 sources), C2 (8 cyclic shifts of
      inter-source q_W), C3 (brightness-only matched to R9.1-2), C4 (full-frame
      matched-opacity diagnostic), and C5 (per-slot matched-budget without C(p)).
    - Two balanced weather-matched & weather-agnostic StreetCLIP naturalness
      ensembles plus an outdoor-vs-indoor eligibility diagnostic ensemble.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geocera.artifacts import canonical_bytes, digest
from geocera.experimental.round9 import (
    INPAINT,
    KEEP,
    LIGHT,
    RainRandomState,
    WetPrecomputed,
    _dilate_binary,
    _geodesic_distance_in_mask,
    _grad_mag,
    _laplacian_abs,
    compute_layer_schedule,
    compute_round9_pixel_metrics,
    convolve2d_fft,
    exact_distance_transform_edt,
    gaussian_blur_2d,
    linear_luminance,
    rotated_line_kernel,
    srgb_u8_to_lab,
    vertical_box_blur,
)
from geocera.generation.color import linear

R91_ALGORITHM_VERSION = "r9.1-bounded-wet-support-rain-v1"

R91_MAIN_VARIANTS = (
    "R9.1-0",
    "R9.1-1",
    "R9.1-2",
    "R9.1-3",
    "R9.1-4",
    "R9.1-5",
    "R9.1-6",
    "R9.1-7",
    "R9.1-8",
)
R91_SENSITIVITY_VARIANTS = (
    "R91-BW25",
    "R91-BW75",
    "R91-BWS25",
    "R91-BWS75",
)
R91_AUDIT_VARIANTS = ("R91-CascRS-Corr",)
R91_CONTROL_VARIANTS = (
    "R91-C1",
    "R91-C2",
    "R91-C3",
    "R91-C4",
    "R91-C5",
)
R91_R9_REF_VARIANTS = (
    "R9.1",
    "R9.2",
    "R9.3",
    "R9-C1",
    "R9-W75",
    "R9-C6",
)
R91_ALL_VARIANTS = (
    R91_MAIN_VARIANTS
    + R91_SENSITIVITY_VARIANTS
    + R91_AUDIT_VARIANTS
    + R91_CONTROL_VARIANTS
    + R91_R9_REF_VARIANTS
)


def load_round91_config(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported Round 9.1 config schema_version")
    return raw


# ---------------------------------------------------------------------------
# Pure-NumPy 8-connected components (for interior Keep-hole diagnostics)
# ---------------------------------------------------------------------------


def connected_components_8(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Deterministic 8-connected component labeling in pure NumPy/Python.

    Returns ``(labels, areas)`` where ``labels`` has shape (H, W) int32
    (0 = background, 1..K = components) and ``areas[c-1]`` is pixel count of component ``c``.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not m.any():
        return labels, []

    ys, xs = np.nonzero(m)
    areas: list[int] = []
    comp_id = 0
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        comp_id += 1
        labels[y0, x0] = comp_id
        q = deque([(y0, x0)])
        cnt = 0
        while q:
            cy, cx = q.popleft()
            cnt += 1
            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = comp_id
                    q.append((ny, nx))
        areas.append(cnt)
    return labels, areas


def extract_small_keep_holes(m_road_full: np.ndarray, m_w: np.ndarray, max_area_px: int = 2500) -> tuple[np.ndarray, dict[str, Any]]:
    """Identify small non-editable holes (``m_road_full & ~m_w``, area <= max_area_px)."""
    road_non_edit = np.asarray(m_road_full, dtype=bool) & (~np.asarray(m_w, dtype=bool))
    if not road_non_edit.any():
        return np.zeros_like(road_non_edit), {
            "total_non_edit_road_pixels": 0,
            "small_hole_count": 0,
            "small_hole_pixels": 0,
            "small_hole_median_area": 0.0,
            "small_hole_max_area": 0,
        }
    labels, areas = connected_components_8(road_non_edit)
    small_ids = [idx + 1 for idx, area in enumerate(areas) if 1 <= area <= int(max_area_px)]
    small_areas = [areas[cid - 1] for cid in small_ids]
    if small_ids:
        lut = np.zeros(len(areas) + 1, dtype=bool)
        for cid in small_ids:
            lut[cid] = True
        small_mask = lut[labels]
    else:
        small_mask = np.zeros_like(road_non_edit)
    return small_mask, {
        "total_non_edit_road_pixels": int(road_non_edit.sum()),
        "small_hole_count": len(small_ids),
        "small_hole_pixels": int(small_mask.sum()),
        "small_hole_median_area": float(np.median(small_areas)) if small_areas else 0.0,
        "small_hole_max_area": int(max(small_areas)) if small_areas else 0,
    }


# ---------------------------------------------------------------------------
# Section 2.1 & 2.2: Scientific Audit Helpers (Feather + Faithful CascadeRS)
# ---------------------------------------------------------------------------


def audit_inward_feather(
    f_w: np.ndarray,
    m_w: np.ndarray,
    m_road_full: np.ndarray,
    caps: np.ndarray,
    regions: list[dict[str, Any]],
    masks: np.ndarray,
    *,
    grid: int = 3,
    geo_radius: int | None = None,
    grid_radius: int = 24,
    hole_max_area_px: int = 2500,
) -> dict[str, Any]:
    """Directly measure geographic vs 3x3 XAI grid feather contributions on ``M_W``."""
    h, w = m_w.shape
    if geo_radius is None:
        geo_radius = max(3, round(0.005 * min(h, w)))

    road_tiled = any(
        (r.get("semantic_label") == "road" and r.get("tile") is not None)
        for r in regions
    )

    # Recompute grid_blend alone to count exact pixels on M_W affected by 24px grid feather
    grid_blend = np.ones((h, w), dtype=np.float32)
    if grid_radius > 0 and len(regions) > 0:
        by_parent: dict[str, np.ndarray] = {}
        for row, rmask in zip(regions, masks, strict=True):
            if row.get("tile") is not None:
                pid = row["parent_region_id"]
                by_parent[pid] = rmask.copy() if pid not in by_parent else (by_parent[pid] | rmask)
        repaint = caps == INPAINT
        steps = int(math.ceil(grid_radius)) + 1
        for parent_mask in by_parent.values():
            active = m_w & parent_mask
            other = (~repaint) & parent_mask
            if not active.any() or not other.any():
                continue
            seeds = np.zeros((h, w), dtype=bool)
            for number in range(1, grid):
                y_cut = number * h // grid
                if 0 < y_cut < h:
                    seeds[y_cut - 1, :] |= active[y_cut - 1, :] & other[y_cut, :]
                    seeds[y_cut, :] |= active[y_cut, :] & other[y_cut - 1, :]
                x_cut = number * w // grid
                if 0 < x_cut < w:
                    seeds[:, x_cut - 1] |= active[:, x_cut - 1] & other[:, x_cut]
                    seeds[:, x_cut] |= active[:, x_cut] & other[:, x_cut - 1]
            if seeds.any():
                gdist = _geodesic_distance_in_mask(active, seeds, steps)
                grid_blend = np.minimum(grid_blend, np.clip((gdist - 1.0) / float(grid_radius), 0.0, 1.0).astype(np.float32))

    _, hole_info = extract_small_keep_holes(m_road_full, m_w, max_area_px=hole_max_area_px)
    if not m_w.any():
        return {
            "geo_radius_px": int(geo_radius),
            "grid_radius_px": int(grid_radius),
            "road_has_tiled_regions": bool(road_tiled),
            "grid_24px_active_pixels_on_mw": 0,
            "fw_mean_on_mw": None,
            "fw_frac_eq_1_on_mw": None,
            "fw_frac_feathered_lt_1_on_mw": None,
            **hole_info,
        }

    fw_vals = f_w[m_w]
    grid_active_mw = int(np.sum(grid_blend[m_w] < 1.0 - 1e-6))
    return {
        "geo_radius_px": int(geo_radius),
        "grid_radius_px": int(grid_radius),
        "road_has_tiled_regions": bool(road_tiled),
        "grid_24px_active_pixels_on_mw": grid_active_mw,
        "fw_mean_on_mw": float(fw_vals.mean()),
        "fw_frac_eq_1_on_mw": float(np.mean(fw_vals >= 1.0 - 1e-6)),
        "fw_frac_feathered_lt_1_on_mw": float(np.mean(fw_vals < 1.0 - 1e-6)),
        **hole_info,
    }


def apply_cascaders_faithful_wet(
    f_srgb_u8: np.ndarray,
    m_road_full: np.ndarray,
    m_w: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """R91-CascRS-Corr: Exact faithful reproduction of CascadeRS wet surface reflection
    at commit 7c480e11 (weather_render.py:72 + puddles.py:create_glittering_reflection),
    restricted to M_W to preserve GeoCERA geographic invariants.

    Key audit fix vs Round 9 R9-C1:
      In CascadeRS weather_render.py:72, ``img = cv2.imread(...)[..., ::-1]`` converts BGR
      to RGB uint8, and ``puddles.py:377`` then invokes ``cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)``
      on that RGB array — applying OpenCV's 15-bit fixed-point BGR weights ``(0.114, 0.587, 0.299)``
      to ``(R, G, B)`` with uint8 rounding before ``/ 255.0``.
    """
    h, w = f_srgb_u8.shape[:2]
    if not m_w.any():
        zeros = np.zeros((h, w), dtype=np.float32)
        return f_srgb_u8.copy(), zeros, {
            "bgr2gray_on_rgb_fixed15": True,
            "cascaders_alpha_mean_mw": 0.0,
            "cascaders_alpha_sum_mw": 0.0,
            "cascaders_gate_mean_mw": 0.0,
            "cascaders_gate_zero_frac_mw": 0.0,
        }

    wcfg = cfg["wet_surface"]
    num_strips = int(wcfg["num_strips"])
    strip_width = max(1, w // num_strips)
    img_f = f_srgb_u8.astype(np.float32)
    glitter = np.zeros_like(img_f, dtype=np.float32)

    for i in range(num_strips):
        x0 = i * strip_width
        x1 = min((i + 1) * strip_width, w)
        if x1 <= x0:
            continue
        ys_hit = np.flatnonzero(np.any(m_road_full[:, x0:x1], axis=1))
        h_j = max(h // 2, int(ys_hit[0])) if ys_hit.size > 0 else (h // 2)
        if h_j <= 0 or h_j >= h:
            continue
        flipped = img_f[:h_j, x0:x1][::-1, :, :]
        r_h = min(flipped.shape[0], h - h_j)
        glitter[h_j : h_j + r_h, x0:x1] = flipped[:r_h]

    glitter = vertical_box_blur(glitter, int(wcfg["vertical_blur_ref_px"]), border="reflect")
    glitter = gaussian_blur_2d(glitter, int(wcfg["gaussian_ksize_ref_px"]), float(wcfg["gaussian_sigma_ref"]), border="reflect")

    ground_u8 = m_road_full.astype(np.float32) * 255.0
    mask_blurred = gaussian_blur_2d(ground_u8, int(wcfg["cascaders_mask_blur_ksize"]), 0.0, border="reflect") / 255.0
    mask_blurred = np.clip(mask_blurred, 0.0, 1.0)

    # Exact OpenCV 15-bit fixed-point cv2.COLOR_BGR2GRAY applied to RGB uint8 (ch0=R, ch1=G, ch2=B)
    gray_u8 = (
        (
            3735 * f_srgb_u8[..., 0].astype(np.int32)
            + 19235 * f_srgb_u8[..., 1].astype(np.int32)
            + 9798 * f_srgb_u8[..., 2].astype(np.int32)
            + 16384
        )
        >> 15
    ).astype(np.uint8)
    image_gray = gray_u8.astype(np.float32) / 255.0
    refl_gate = np.clip(image_gray * 5.0 - 1.0, 0.0, 1.0).astype(np.float32)
    glitter_gated = glitter * refl_gate[..., None]

    alpha_glitter = (mask_blurred * float(wcfg["cascaders_original_alpha"])).astype(np.float32)
    blended = np.clip(img_f * (1.0 - alpha_glitter[..., None]) + glitter_gated * alpha_glitter[..., None], 0.0, 255.0)
    blended_u8 = blended.astype(np.uint8)

    out_u8 = f_srgb_u8.copy()
    out_u8[m_w] = blended_u8[m_w]
    alpha_mw = np.where(m_w, alpha_glitter, 0.0).astype(np.float32)
    diag = {
        "bgr2gray_on_rgb_fixed15": True,
        "cascaders_alpha_mean_mw": float(alpha_glitter[m_w].mean()),
        "cascaders_alpha_sum_mw": float(alpha_glitter[m_w].sum()),
        "cascaders_gate_mean_mw": float(refl_gate[m_w].mean()),
        "cascaders_gate_zero_frac_mw": float(np.mean(refl_gate[m_w] <= 1e-6)),
    }
    return out_u8, alpha_mw, diag


# ---------------------------------------------------------------------------
# Section 3: Experiment A — Bounded Reflection & Mask-Support-Aware Reflection
# ---------------------------------------------------------------------------


def compute_mask_support_map(
    m_w: np.ndarray,
    m_road_full: np.ndarray,
    kernel_info: dict[str, Any],
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute local editable road support C(p) = clip(G(M_W) / (G(M_road) + eps), 0, 1)
    using the exact locked reflection Gaussian kernel (k_g, sigma_g)."""
    if not m_road_full.any():
        return np.zeros(m_w.shape, dtype=np.float32)
    kg = int(kernel_info["gaussian_ksize"])
    sg = float(kernel_info["gaussian_sigma"])
    num = gaussian_blur_2d(np.asarray(m_w, dtype=np.float32), kg, sg, border="zero")
    den = gaussian_blur_2d(np.asarray(m_road_full, dtype=np.float32), kg, sg, border="zero")
    c_map = np.clip(num / (den + float(eps)), 0.0, 1.0).astype(np.float32)
    return np.where(m_road_full, c_map, 0.0).astype(np.float32)


def apply_bounded_wet(
    f_linear: np.ndarray,
    wet_pre: WetPrecomputed,
    lambda_w: float,
    *,
    support_map: np.ndarray | None = None,
    q_override: float | np.ndarray | None = None,
    use_xai_q: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply symmetric normalized reflection contrast in linear RGB:

      c(p) = (Y_R(p) - B_F(p)) / (Y_R(p) + B_F(p) + eps)  in [-1, 1]
      alpha(p) = lambda_W * M_W(p) * f_W(p) * q_eff(p) * C_eff(p)
      g_new(p) = 1 + alpha(p) * c(p)                        in [1 - lambda_eff, 1 + lambda_eff]
      F_W(p)   = F(p) * g_new(p)
    """
    m_w = wet_pre.m_w
    h, w = m_w.shape
    lw = float(lambda_w)
    if not m_w.any() or lw <= 0.0:
        zeros = np.zeros((h, w), dtype=np.float32)
        return f_linear.copy(), zeros, {
            "wet_active_pixels": 0,
            "alpha_mean": 0.0,
            "alpha_std": 0.0,
            "alpha_max": 0.0,
            "alpha_sum": 0.0,
            "pre_clip_frac": 0.0,
            "sat_high_frac": 0.0,
            "sat_low_frac": 0.0,
            "gain_min": None,
            "gain_p01": None,
            "gain_p05": None,
            "gain_p50": None,
            "gain_p95": None,
            "gain_p99": None,
            "gain_max": None,
            "gain_gt2_frac": 0.0,
            "gain_bound_satisfied": True,
            "support_c_mean": float(support_map[m_w].mean()) if (support_map is not None and m_w.any()) else None,
        }

    if q_override is not None:
        if np.ndim(q_override) == 0:
            q_eff = np.full((h, w), float(q_override), dtype=np.float32)
        else:
            q_eff = np.asarray(q_override, dtype=np.float32)
    elif use_xai_q:
        q_eff = wet_pre.q_w
    else:
        q_eff = np.ones((h, w), dtype=np.float32)

    c_supp = np.asarray(support_map, dtype=np.float32) if support_map is not None else np.ones((h, w), dtype=np.float32)
    alpha = np.where(m_w, lw * wet_pre.f_w * q_eff * c_supp, 0.0).astype(np.float32)

    valid = m_w & wet_pre.v_b
    y_r = np.maximum(wet_pre.y_r, 0.0)
    b_f = np.maximum(wet_pre.b_f, 0.0)
    contrast = ((y_r - b_f) / (y_r + b_f + float(eps))).astype(np.float32)
    gain = np.where(valid, 1.0 + alpha * contrast, 1.0).astype(np.float32)

    if not np.isfinite(gain).all():
        raise RuntimeError("Non-finite gain encountered in apply_bounded_wet")

    max_alpha_bound = float(max(lw, float(alpha[m_w].max())))
    g_vals = gain[valid] if valid.any() else np.array([1.0], dtype=np.float32)
    g_min = float(g_vals.min())
    g_max = float(g_vals.max())
    bound_ok = bool((g_min >= 1.0 - max_alpha_bound - 1e-5) and (g_max <= 1.0 + max_alpha_bound + 1e-5))
    if not bound_ok:
        raise RuntimeError(f"Bounded gain invariant violated: [{g_min}, {g_max}] outside [1-{max_alpha_bound}, 1+{max_alpha_bound}]")

    f_pre = np.where(valid[..., None], f_linear * gain[..., None], f_linear).astype(np.float32)
    pre_mw = f_pre[m_w]
    over = np.any(pre_mw > 1.0, axis=-1)
    under = np.any(pre_mw < 0.0, axis=-1)
    qs = np.percentile(g_vals, [1, 5, 50, 95, 99]).tolist()

    supp_diag: dict[str, Any] = {}
    if support_map is not None:
        sv = c_supp[m_w]
        sq = np.percentile(sv, [5, 50, 95]).tolist()
        supp_diag = {
            "support_c_mean": float(sv.mean()),
            "support_c_std": float(sv.std()),
            "support_c_min": float(sv.min()),
            "support_c_p05": sq[0],
            "support_c_p50": sq[1],
            "support_c_p95": sq[2],
        }
    else:
        supp_diag = {
            "support_c_mean": 1.0,
            "support_c_std": 0.0,
            "support_c_min": 1.0,
            "support_c_p05": 1.0,
            "support_c_p50": 1.0,
            "support_c_p95": 1.0,
        }

    a_vals = alpha[m_w]
    diag = {
        "wet_active_pixels": int(m_w.sum()),
        "alpha_mean": float(a_vals.mean()),
        "alpha_std": float(a_vals.std()),
        "alpha_max": float(a_vals.max()),
        "alpha_sum": float(a_vals.sum()),
        "pre_clip_frac": float(np.mean(over | under)),
        "sat_high_frac": float(np.mean(over)),
        "sat_low_frac": float(np.mean(under)),
        "gain_min": g_min,
        "gain_p01": qs[0],
        "gain_p05": qs[1],
        "gain_p50": qs[2],
        "gain_p95": qs[3],
        "gain_p99": qs[4],
        "gain_max": g_max,
        "gain_gt2_frac": float(np.mean(g_vals > 2.0)),
        "gain_bound_satisfied": bound_ok,
        **supp_diag,
    }
    f_clipped = np.where(m_w[..., None], np.clip(f_pre, 0.0, 1.0), f_linear).astype(np.float32)
    return f_clipped, alpha, diag


# ---------------------------------------------------------------------------
# Section 4: Experiment B — Rain Streak Refinement (S1, S2, S3)
# ---------------------------------------------------------------------------


def apply_soft_rain_opacity(a_old: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """S1: Reduced opacity A_soft = factor * A_old (default 0.5)."""
    return np.clip(float(factor) * np.asarray(a_old, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def render_thin_rain_mask(
    depth_norm: np.ndarray | None,
    rand_state: RainRandomState,
    intensity: float,
    brightness_r42: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """S2: Thin streaks — exact 10-layer CascadeRS schedule with thickness_j = 1 for all j."""
    rcfg = cfg["rain_streaks"]
    schedule = compute_layer_schedule(intensity, brightness_r42, rand_state.z_shared, cfg)
    h, w = rand_state.u_fields[0].shape
    g_ksize = int(rcfg["gaussian_ksize"])

    dep_masks: list[np.ndarray | None] = []
    if depth_norm is not None:
        for item in schedule:
            dep_masks.append(depth_norm > float(item["depth_threshold"]))
    else:
        dep_masks = [None] * len(schedule)

    accum = np.zeros((h, w), dtype=np.float32)
    layer_stats: list[dict[str, Any]] = []

    for j, item in enumerate(schedule):
        # thickness_j = 1 -> no horizontal dilation
        noise = (rand_state.u_fields[j] < float(item["prob"])).astype(np.float32)
        if dep_masks[j] is not None:
            noise = np.where(dep_masks[j], 0.0, noise).astype(np.float32)

        mk = rotated_line_kernel(int(item["kernel_size"]), rand_state.theta_layers[j])
        layer_mask = convolve2d_fft(noise, mk, border="reflect")
        if float(item["blur_sigma"]) > 0:
            layer_mask = gaussian_blur_2d(layer_mask, g_ksize, float(item["blur_sigma"]), border="reflect")
        layer_mask = np.maximum(layer_mask, 0.0) * float(item["transparency_factor"])

        if j > 0 and dep_masks[j - 1] is not None:
            layer_mask = np.where(dep_masks[j - 1], 0.0, layer_mask).astype(np.float32)

        accum += layer_mask
        layer_stats.append({
            "layer": int(item["layer"]),
            "thickness": 1,
            "prob": float(item["prob"]),
            "kernel_size": int(item["kernel_size"]),
            "theta_deg": float(rand_state.theta_layers[j]),
            "transparency_factor": float(item["transparency_factor"]),
            "mean_opacity": float(layer_mask.mean()),
            "max_opacity": float(layer_mask.max()),
        })

    a_clipped = np.clip(accum, 0.0, 1.0).astype(np.float32)
    return a_clipped, {
        "intensity": float(intensity),
        "brightness_r42": float(brightness_r42),
        "thin_all_1px": True,
        "pre_clip_frac": float(np.mean(accum > 1.0)),
        "mean_opacity_raw": float(a_clipped.mean()),
        "p95_opacity_raw": float(np.percentile(a_clipped, 95)),
        "max_opacity_raw": float(a_clipped.max()),
        "layers": layer_stats,
    }


def match_rain_opacity_to_target(
    a_raw: np.ndarray,
    target_a_safe_sum: float,
    m_target: np.ndarray,
    f_target: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve scalar k >= 0 so sum(clip(k * a_raw, 0, 1) * m_target * f_target) matches target_a_safe_sum.

    Used for:
      - S3 (Thin Matched Streaks): ``m_target = M_S, f_target = f_R``, target = S0 editable sum(A_safe).
      - R91-C4 (Full-frame Matched Diagnostic): ``m_target = ~UI, f_target = 1.0``, target = R9.2 sum(A_safe).
    """
    m = np.asarray(m_target, dtype=bool)
    f = np.asarray(f_target, dtype=np.float32)
    base_sum = float((a_raw[m] * f[m]).sum()) if m.any() else 0.0
    if not m.any() or target_a_safe_sum <= 1e-12 or base_sum <= 1e-12:
        zeros = np.zeros_like(a_raw, dtype=np.float32)
        return zeros, {
            "matched_scale_k": 0.0,
            "target_sum": float(target_a_safe_sum),
            "realized_sum": 0.0,
            "opacity_sum_residual": -float(target_a_safe_sum),
        }

    a_m = a_raw[m].astype(np.float64)
    f_m = f[m].astype(np.float64)
    tgt = float(target_a_safe_sum)

    lo, hi = 0.0, 2.0
    while float((np.clip(hi * a_m, 0.0, 1.0) * f_m).sum()) < tgt and hi < 128.0:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float((np.clip(mid * a_m, 0.0, 1.0) * f_m).sum()) < tgt:
            lo = mid
        else:
            hi = mid
    k_star = 0.5 * (lo + hi)
    a_scaled = np.clip(k_star * a_raw, 0.0, 1.0).astype(np.float32)
    realized = float((a_scaled[m] * f[m]).sum())
    return a_scaled, {
        "matched_scale_k": float(k_star),
        "target_sum": tgt,
        "realized_sum": realized,
        "opacity_sum_residual": float(realized - tgt),
    }


# ---------------------------------------------------------------------------
# Section 6: Scientific Controls (C1 Global Uniform, C2 Shuffled 8-Shift, C5)
# ---------------------------------------------------------------------------


def solve_global_uniform_lambda(slot_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """R91-C1: Solve ONE global lambda_uniform across all 9 road-editable sources
    matching total dataset effective alpha of R9.1-2 (no per-slot matching).

    Each item in ``slot_specs`` has keys: ``sample_id, fc_sum, q_scalar, r91_2_alpha_sum``
    where ``fc_sum = sum_{p in M_W} f_W(p) * C(p)``.
    """
    total_target = float(sum(float(x["r91_2_alpha_sum"]) for x in slot_specs))
    total_fc = float(sum(float(x["fc_sum"]) for x in slot_specs))
    if total_fc <= 1e-12:
        return {"lambda_uniform": 0.0, "target_global_alpha_sum": total_target, "realized_global_alpha_sum": 0.0, "global_alpha_residual": -total_target, "per_slot": {}}
    lam_u = total_target / total_fc
    per_slot = {}
    realized_total = 0.0
    for x in slot_specs:
        sid = x["sample_id"]
        s_alpha = lam_u * float(x["fc_sum"])
        realized_total += s_alpha
        per_slot[sid] = {
            "lambda_uniform": float(lam_u),
            "true_q": float(x["q_scalar"]),
            "r91_2_alpha_sum": float(x["r91_2_alpha_sum"]),
            "c1_alpha_sum": float(s_alpha),
            "slot_alpha_diff_vs_r91_2": float(s_alpha - float(x["r91_2_alpha_sum"])),
        }
    return {
        "lambda_uniform": float(lam_u),
        "target_global_alpha_sum": total_target,
        "realized_global_alpha_sum": float(realized_total),
        "global_alpha_residual": float(realized_total - total_target),
        "per_slot": per_slot,
    }


def solve_shuffled_evidence_permutations(slot_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """R91-C2: 8 cyclic shifts on the locked order of the 9 road-editable sources.

    For shift k in 1..8, source i receives q_{(i + k) mod N}, and a global scalar
    ``lambda_perm_k`` matches total dataset effective alpha to R9.1-2.
    """
    n = len(slot_specs)
    if n < 2:
        raise ValueError("Need at least 2 road-editable sources for cyclic shift permutation")
    total_target = float(sum(float(x["r91_2_alpha_sum"]) for x in slot_specs))
    qs = [float(x["q_scalar"]) for x in slot_specs]

    out: list[dict[str, Any]] = []
    for k in range(1, n):
        shifted_qs = [qs[(i + k) % n] for i in range(n)]
        denom = float(sum(shifted_qs[i] * float(slot_specs[i]["fc_sum"]) for i in range(n)))
        lam_k = (total_target / denom) if denom > 1e-12 else 0.0
        per_slot = {}
        realized_total = 0.0
        for i, x in enumerate(slot_specs):
            sid = x["sample_id"]
            q_assigned = shifted_qs[i]
            donor_sid = slot_specs[(i + k) % n]["sample_id"]
            s_alpha = lam_k * q_assigned * float(x["fc_sum"])
            realized_total += s_alpha
            per_slot[sid] = {
                "shift_k": k,
                "donor_sample_id": donor_sid,
                "true_q": qs[i],
                "assigned_q": float(q_assigned),
                "lambda_perm": float(lam_k),
                "effective_slot_scale": float(lam_k * q_assigned),
                "c2_alpha_sum": float(s_alpha),
            }
        out.append({
            "shift_k": k,
            "lambda_perm": float(lam_k),
            "target_global_alpha_sum": total_target,
            "realized_global_alpha_sum": float(realized_total),
            "global_alpha_residual": float(realized_total - total_target),
            "per_slot": per_slot,
        })
    return out


def solve_slot_support_matched_lambda(wet_pre: WetPrecomputed, target_alpha_sum: float) -> tuple[float, float]:
    """R91-C5: Per-slot bounded Wet WITHOUT support C(p), matching sum(alpha) on M_W to R9.1-2."""
    m_w = wet_pre.m_w
    if not m_w.any() or target_alpha_sum <= 1e-12:
        return 0.0, 0.0
    denom = float((wet_pre.f_w[m_w] * wet_pre.q_w[m_w]).sum())
    if denom <= 1e-12:
        return 0.0, -float(target_alpha_sum)
    lam_c5 = float(target_alpha_sum / denom)
    realized = lam_c5 * denom
    return lam_c5, float(realized - target_alpha_sum)


# ---------------------------------------------------------------------------
# Section 8: Extended Round 9.1 Pixel, Interior/Boundary, Hole & Rain Metrics
# ---------------------------------------------------------------------------


def precompute_round91_pixel_metric_context(
    r42_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    m_w: np.ndarray,
    m_road_full: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Precompute all per-slot constant masks, EDTs, Keep-hole BFS, and R4.2 reference fields ONCE
    so ``compute_round91_pixel_metrics(..., precomp_ctx=ctx)`` is ~15x faster while bit-exact."""
    wcfg = cfg["wet_surface"]
    hole_max_area = int(wcfg.get("hole_max_area_px", 2500))
    ring_px = int(wcfg.get("boundary_ring_px", 4))
    keep = caps == KEEP
    light = caps == LIGHT
    repaint = caps == INPAINT
    ui = np.asarray(ui_mask, dtype=bool)
    mw = np.asarray(m_w, dtype=bool)

    y_r42 = linear_luminance(linear(r42_u8.astype(np.float32) / 255.0))
    y_t = linear_luminance(linear(ref_t_u8.astype(np.float32) / 255.0))
    g_r42_map = _grad_mag(y_r42)

    kr_bnd = ((_dilate_binary(repaint, 2) & keep) | (repaint & _dilate_binary(keep, 2))) & (~ui)
    lr_bnd = ((_dilate_binary(repaint, 2) & light) | (repaint & _dilate_binary(light, 2))) & (~ui)
    kr_r_edge = repaint & _dilate_binary(keep, 4) & (~ui)
    lr_r_edge = repaint & _dilate_binary(light, 4) & (~ui)

    ctx: dict[str, Any] = {
        "keep": keep,
        "light": light,
        "repaint": repaint,
        "ui": ui,
        "y_r42": y_r42,
        "g_r42_map": g_r42_map,
        "kr_bnd": kr_bnd,
        "lr_bnd": lr_bnd,
        "kr_r42_mean": float(g_r42_map[kr_bnd].mean()) if kr_bnd.any() else 0.0,
        "lr_r42_mean": float(g_r42_map[lr_bnd].mean()) if lr_bnd.any() else 0.0,
        "kr_r_edge": kr_r_edge,
        "lr_r_edge": lr_r_edge,
    }

    if mw.any():
        hp_r42_full = y_r42 - gaussian_blur_2d(y_r42, 7, 1.5, border="reflect")
        hp_r42_mw = hp_r42_full[mw]
        lab_r42 = srgb_u8_to_lab(r42_u8)
        ext_ring = _dilate_binary(mw, 4) & (~mw) & (~ui)
        bnd_ring = ((_dilate_binary(mw, 2) & (~mw)) | (mw & _dilate_binary(~mw, 2))) & (~ui)
        bnd_ring_mw = mw & _dilate_binary(~mw, ring_px)
        int_mw = mw & (~bnd_ring_mw)
        small_holes, hinfo = extract_small_keep_holes(m_road_full, mw, max_area_px=hole_max_area)
        hole_bnd = (
            ((_dilate_binary(small_holes, 2) & mw) | (small_holes & _dilate_binary(mw, 2))) & (~ui)
            if small_holes.any()
            else np.zeros_like(mw)
        )
        hole_ring_mw = (_dilate_binary(small_holes, ring_px) & mw) if small_holes.any() else np.zeros_like(mw)
        ctx.update({
            "hp_r42_full": hp_r42_full,
            "hp_r42_mw": hp_r42_mw,
            "s_r42_mw": float(hp_r42_mw.std()),
            "lap_r42_mean": float(_laplacian_abs(y_r42)[mw].mean()),
            "lap_t_mean": float(_laplacian_abs(y_t)[mw].mean()),
            "lab_r42_mw_a": lab_r42[mw, 1].copy(),
            "lab_r42_mw_b": lab_r42[mw, 2].copy(),
            "ext_ring": ext_ring,
            "bnd_ring": bnd_ring,
            "gr_bnd_mean": float(g_r42_map[bnd_ring].mean()) if bnd_ring.any() else 0.0,
            "bnd_ring_mw": bnd_ring_mw,
            "int_mw": int_mw,
            "small_holes": small_holes,
            "hole_info": hinfo,
            "hole_bnd": hole_bnd,
            "gr_hole_mean": float(g_r42_map[hole_bnd].mean()) if hole_bnd.any() else 0.0,
            "hole_ring_mw": hole_ring_mw,
            "c_r42_hole": float(y_r42[hole_ring_mw].mean() - y_r42[small_holes].mean()) if hole_ring_mw.any() else None,
        })
    return ctx


def compute_round91_pixel_metrics(
    syn_u8: np.ndarray,
    r42_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    orig_u8: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    allowed_edit_mask: np.ndarray,
    m_w: np.ndarray,
    m_road_full: np.ndarray,
    m_s: np.ndarray,
    depth_norm: np.ndarray,
    a_safe: np.ndarray | None,
    cfg: dict[str, Any],
    *,
    precomp_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all Round 9 metrics PLUS Round 9.1 interior/boundary HP correlation,
    Keep-hole polka-dot gradient/luminance contrast (subtracting intrinsic R4.2 contrast),
    editing budget, and rain boundary truncation jumps."""
    if precomp_ctx is None:
        base_metrics = compute_round9_pixel_metrics(
            syn_u8=syn_u8,
            r42_u8=r42_u8,
            ref_t_u8=ref_t_u8,
            orig_u8=orig_u8,
            caps=caps,
            ui_mask=ui_mask,
            allowed_edit_mask=allowed_edit_mask,
            m_w=m_w,
            m_s=m_s,
            depth_norm=depth_norm,
            a_safe=a_safe,
        )

        wcfg = cfg["wet_surface"]
        hole_max_area = int(wcfg.get("hole_max_area_px", 2500))
        ring_px = int(wcfg.get("boundary_ring_px", 4))
        ui = np.asarray(ui_mask, dtype=bool)
        keep = caps == KEEP
        light = caps == LIGHT
        repaint = caps == INPAINT

        y_syn = linear_luminance(linear(syn_u8.astype(np.float32) / 255.0))
        y_r42 = linear_luminance(linear(r42_u8.astype(np.float32) / 255.0))

        extra: dict[str, Any] = {
            "road_abs_luma_mae_vs_r42": None,
            "road_hp_corr_interior": None,
            "road_hp_corr_boundary": None,
            "keep_hole_count": 0,
            "keep_hole_pixels": 0,
            "hole_grad_discontinuity_ratio": None,
            "hole_grad_delta_vs_r42": None,
            "hole_induced_luma_diff": None,
            "hole_contrast_amp_vs_r42": None,
            "kr_rain_truncation_jump": None,
            "lr_rain_truncation_jump": None,
        }

        if m_w.any():
            extra["road_abs_luma_mae_vs_r42"] = float(np.abs(y_syn[m_w] - y_r42[m_w]).mean())

            hp_syn_full = y_syn - gaussian_blur_2d(y_syn, 7, 1.5, border="reflect")
            hp_r42_full = y_r42 - gaussian_blur_2d(y_r42, 7, 1.5, border="reflect")

            bnd_ring_mw = m_w & _dilate_binary(~m_w, ring_px)
            int_mw = m_w & (~bnd_ring_mw)

            for key_name, sub_mask in (("road_hp_corr_interior", int_mw), ("road_hp_corr_boundary", bnd_ring_mw)):
                if int(sub_mask.sum()) >= 16:
                    hs = hp_syn_full[sub_mask]
                    hr = hp_r42_full[sub_mask]
                    ss, sr = float(hs.std()), float(hr.std())
                    if ss > 1e-8 and sr > 1e-8:
                        extra[key_name] = float(np.corrcoef(hs, hr)[0, 1])
                    else:
                        extra[key_name] = 1.0 if np.allclose(hs, hr) else 0.0

            small_holes, hinfo = extract_small_keep_holes(m_road_full, m_w, max_area_px=hole_max_area)
            extra["keep_hole_count"] = hinfo["small_hole_count"]
            extra["keep_hole_pixels"] = hinfo["small_hole_pixels"]

            if small_holes.any():
                hole_bnd = ((_dilate_binary(small_holes, 2) & m_w) | (small_holes & _dilate_binary(m_w, 2))) & (~ui)
                if hole_bnd.any():
                    gs = _grad_mag(y_syn)[hole_bnd]
                    gr = _grad_mag(y_r42)[hole_bnd]
                    gr_m = float(gr.mean())
                    gs_m = float(gs.mean())
                    extra["hole_grad_discontinuity_ratio"] = float(gs_m / gr_m) if gr_m > 1e-8 else 1.0
                    extra["hole_grad_delta_vs_r42"] = float(gs_m - gr_m)

                hole_ring_mw = _dilate_binary(small_holes, ring_px) & m_w
                if hole_ring_mw.any():
                    # Subtract intrinsic R4.2 hole-to-surround contrast
                    c_syn = float(y_syn[hole_ring_mw].mean() - y_syn[small_holes].mean())
                    c_r42 = float(y_r42[hole_ring_mw].mean() - y_r42[small_holes].mean())
                    extra["hole_induced_luma_diff"] = float(abs(c_syn - c_r42))
                    extra["hole_contrast_amp_vs_r42"] = float(abs(c_syn) - abs(c_r42))

        if a_safe is not None:
            kr_r_edge = repaint & _dilate_binary(keep, 4) & (~ui)
            lr_r_edge = repaint & _dilate_binary(light, 4) & (~ui)
            extra["kr_rain_truncation_jump"] = float(a_safe[kr_r_edge].mean()) if kr_r_edge.any() else None
            extra["lr_rain_truncation_jump"] = float(a_safe[lr_r_edge].mean()) if lr_r_edge.any() else None

        return {**base_metrics, **extra}

    # Fast bit-exact path using precomputed per-slot reference context
    keep = precomp_ctx["keep"]
    ui = precomp_ctx["ui"]
    y_r42 = precomp_ctx["y_r42"]
    allowed = np.asarray(allowed_edit_mask, dtype=bool)

    diff_r42 = np.abs(syn_u8.astype(np.int16) - r42_u8.astype(np.int16))
    diff_orig = np.abs(syn_u8.astype(np.int16) - orig_u8.astype(np.int16))

    keep_err = int(diff_r42[keep].max()) if keep.any() else 0
    keep_changed_frac = float(np.mean(np.any(diff_r42[keep] > 0, axis=-1))) if keep.any() else 0.0
    keep_rgb_mae = float(diff_r42[keep].mean()) if keep.any() else 0.0
    ui_err = int(diff_orig[ui].max()) if ui.any() else 0
    outside = ~allowed
    outside_err = int(diff_r42[outside].max()) if outside.any() else 0

    y_syn = linear_luminance(linear(syn_u8.astype(np.float32) / 255.0))
    g_syn_map = _grad_mag(y_syn)

    res: dict[str, Any] = {
        "keep_pixel_error": keep_err,
        "keep_changed_frac": keep_changed_frac,
        "keep_rgb_mae": keep_rgb_mae,
        "ui_pixel_error": ui_err,
        "outside_allowed_error": outside_err,
        "road_rgb_mae_vs_r42": None,
        "road_highpass_corr": None,
        "road_lap_ratio_vs_r42": None,
        "road_lap_ratio_vs_T": None,
        "road_chroma_drift": None,
        "road_luma_mean": None,
        "road_luma_std": None,
        "road_luma_delta_vs_r42": None,
        "road_texture_retention": None,
        "reflection_leakage_mae": 0.0,
        "reflection_leakage_max": 0,
        "mw_boundary_discontinuity": None,
        "kr_boundary_grad_ratio": (
            float(g_syn_map[precomp_ctx["kr_bnd"]].mean() / precomp_ctx["kr_r42_mean"])
            if (precomp_ctx["kr_bnd"].any() and precomp_ctx["kr_r42_mean"] > 1e-8)
            else None
        ),
        "lr_boundary_grad_ratio": (
            float(g_syn_map[precomp_ctx["lr_bnd"]].mean() / precomp_ctx["lr_r42_mean"])
            if (precomp_ctx["lr_bnd"].any() and precomp_ctx["lr_r42_mean"] > 1e-8)
            else None
        ),
        "road_abs_luma_mae_vs_r42": None,
        "road_hp_corr_interior": None,
        "road_hp_corr_boundary": None,
        "keep_hole_count": 0,
        "keep_hole_pixels": 0,
        "hole_grad_discontinuity_ratio": None,
        "hole_grad_delta_vs_r42": None,
        "hole_induced_luma_diff": None,
        "hole_contrast_amp_vs_r42": None,
        "kr_rain_truncation_jump": None,
        "lr_rain_truncation_jump": None,
    }

    if m_w.any():
        res["road_rgb_mae_vs_r42"] = float(diff_r42[m_w].mean())
        res["road_abs_luma_mae_vs_r42"] = float(np.abs(y_syn[m_w] - y_r42[m_w]).mean())

        hp_syn_full = y_syn - gaussian_blur_2d(y_syn, 7, 1.5, border="reflect")
        hp_syn_mw = hp_syn_full[m_w]
        hp_r42_mw = precomp_ctx["hp_r42_mw"]
        s_syn = float(hp_syn_mw.std())
        s_r42 = precomp_ctx["s_r42_mw"]
        if s_syn > 1e-8 and s_r42 > 1e-8:
            res["road_highpass_corr"] = float(np.corrcoef(hp_syn_mw, hp_r42_mw)[0, 1])
            res["road_texture_retention"] = float(s_syn / s_r42)
        else:
            res["road_highpass_corr"] = 1.0 if np.allclose(hp_syn_mw, hp_r42_mw) else 0.0
            res["road_texture_retention"] = 1.0 if s_r42 <= 1e-8 else 0.0

        lap_syn = float(_laplacian_abs(y_syn)[m_w].mean())
        lap_r42 = precomp_ctx["lap_r42_mean"]
        lap_t = precomp_ctx["lap_t_mean"]
        res["road_lap_ratio_vs_r42"] = float(lap_syn / lap_r42) if lap_r42 > 1e-8 else 1.0
        res["road_lap_ratio_vs_T"] = float(lap_syn / lap_t) if lap_t > 1e-8 else 1.0

        lab_syn = srgb_u8_to_lab(syn_u8)
        da = lab_syn[m_w, 1] - precomp_ctx["lab_r42_mw_a"]
        db = lab_syn[m_w, 2] - precomp_ctx["lab_r42_mw_b"]
        res["road_chroma_drift"] = float(np.hypot(da, db).mean())
        res["road_luma_mean"] = float(y_syn[m_w].mean())
        res["road_luma_std"] = float(y_syn[m_w].std())
        res["road_luma_delta_vs_r42"] = float((y_syn[m_w] - y_r42[m_w]).mean())

        ext_ring = precomp_ctx["ext_ring"]
        if ext_ring.any():
            res["reflection_leakage_mae"] = float(diff_r42[ext_ring].mean())
            res["reflection_leakage_max"] = int(diff_r42[ext_ring].max())

        bnd_ring = precomp_ctx["bnd_ring"]
        if bnd_ring.any():
            gs = float(g_syn_map[bnd_ring].mean())
            gr = precomp_ctx["gr_bnd_mean"]
            res["mw_boundary_discontinuity"] = float(gs / gr) if gr > 1e-8 else 1.0

        hp_r42_full = precomp_ctx["hp_r42_full"]
        for key_name, sub_mask in (("road_hp_corr_interior", precomp_ctx["int_mw"]), ("road_hp_corr_boundary", precomp_ctx["bnd_ring_mw"])):
            if int(sub_mask.sum()) >= 16:
                hs = hp_syn_full[sub_mask]
                hr = hp_r42_full[sub_mask]
                ss, sr = float(hs.std()), float(hr.std())
                if ss > 1e-8 and sr > 1e-8:
                    res[key_name] = float(np.corrcoef(hs, hr)[0, 1])
                else:
                    res[key_name] = 1.0 if np.allclose(hs, hr) else 0.0

        hinfo = precomp_ctx["hole_info"]
        small_holes = precomp_ctx["small_holes"]
        res["keep_hole_count"] = hinfo["small_hole_count"]
        res["keep_hole_pixels"] = hinfo["small_hole_pixels"]
        if small_holes.any():
            hole_bnd = precomp_ctx["hole_bnd"]
            if hole_bnd.any():
                gs_m = float(g_syn_map[hole_bnd].mean())
                gr_m = precomp_ctx["gr_hole_mean"]
                res["hole_grad_discontinuity_ratio"] = float(gs_m / gr_m) if gr_m > 1e-8 else 1.0
                res["hole_grad_delta_vs_r42"] = float(gs_m - gr_m)
            hole_ring_mw = precomp_ctx["hole_ring_mw"]
            if hole_ring_mw.any():
                c_syn = float(y_syn[hole_ring_mw].mean() - y_syn[small_holes].mean())
                c_r42 = float(precomp_ctx["c_r42_hole"])
                res["hole_induced_luma_diff"] = float(abs(c_syn - c_r42))
                res["hole_contrast_amp_vs_r42"] = float(abs(c_syn) - abs(c_r42))

    if a_safe is not None:
        active_region = m_s & (~ui)
        near_m = active_region & (depth_norm > (2.0 / 3.0))
        mid_m = active_region & (depth_norm > (1.0 / 3.0)) & (depth_norm <= (2.0 / 3.0))
        far_m = active_region & (depth_norm <= (1.0 / 3.0))
        res.update({
            "rain_opacity_mean": float(a_safe[active_region].mean()) if active_region.any() else 0.0,
            "rain_opacity_p95": float(np.percentile(a_safe[active_region], 95)) if active_region.any() else 0.0,
            "rain_opacity_max": float(a_safe[active_region].max()) if active_region.any() else 0.0,
            "rain_streak_coverage": float(np.mean(a_safe[active_region] > 0.01)) if active_region.any() else 0.0,
            "rain_depth_near_mean": float(a_safe[near_m].mean()) if near_m.any() else None,
            "rain_depth_mid_mean": float(a_safe[mid_m].mean()) if mid_m.any() else None,
            "rain_depth_far_mean": float(a_safe[far_m].mean()) if far_m.any() else None,
            "kr_rain_truncation_jump": float(a_safe[precomp_ctx["kr_r_edge"]].mean()) if precomp_ctx["kr_r_edge"].any() else None,
            "lr_rain_truncation_jump": float(a_safe[precomp_ctx["lr_r_edge"]].mean()) if precomp_ctx["lr_r_edge"].any() else None,
        })
    else:
        res.update({
            "rain_opacity_mean": 0.0,
            "rain_opacity_p95": 0.0,
            "rain_opacity_max": 0.0,
            "rain_streak_coverage": 0.0,
            "rain_depth_near_mean": 0.0,
            "rain_depth_mid_mean": 0.0,
            "rain_depth_far_mean": 0.0,
        })
    return res


# ---------------------------------------------------------------------------
# Section 2.4 & Section 7: Extended StreetCLIP Naturalness & Indoor Diagnostics
# ---------------------------------------------------------------------------


class IndependentRainCLIPRound91:
    """Locked fixed English StreetCLIP scorer for Round 9.1:
      - Historical Round 9 metrics (Rainy−Clear, Wet−Dry Full & Road ROI, Natural−Art Filter)
      - Balanced Weather-matched Rain Naturalness (NatRain − ArtRain)
      - Balanced Weather-agnostic Generic Naturalness (NatGeneric − SynGeneric)
      - Section 7 Outdoor vs Indoor Eligibility Diagnostic (margin > 0.0)
    """

    GROUP_KEYS = (
        "rainy_weather",
        "clear_dry",
        "wet_road",
        "dry_road",
        "natural_photo",
        "artificial_filter",
        "natural_rainy_photo",
        "artificial_rainy_photo",
        "natural_generic_photo",
        "synthetic_generic_photo",
        "outdoor_street_scene",
        "indoor_enclosed_scene",
    )

    def __init__(self, models: Any, cfg: dict[str, Any]):
        from transformers import CLIPModel, CLIPProcessor

        self.torch = models.torch
        self.processor = models.processor("streetclip", CLIPProcessor)
        self.model = models.frozen("streetclip", CLIPModel)
        self.prompt_groups = cfg["evaluation"]["streetclip_prompts"]
        self._text_embeds: dict[str, Any] = {}
        self.token_lengths: dict[str, Any] = {}

        for key in self.GROUP_KEYS:
            prompts = list(self.prompt_groups[key])
            tok = self.processor.tokenizer(prompts, truncation=False)
            lens = [len(ids) for ids in tok.input_ids]
            self.token_lengths[key] = {"lengths": lens, "max": max(lens), "within_77": max(lens) <= 77}
            if max(lens) > 77:
                raise ValueError(f"StreetCLIP eval prompt group '{key}' exceeds 77 tokens: {lens}")
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.inference_mode():
                feats = self.model.get_text_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                self._text_embeds[key] = feats

    def _encode_image(self, rgb_u8: np.ndarray):
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(rgb_u8), return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            feats = self.model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def score_image(
        self,
        rgb_u8: np.ndarray,
        road_roi: tuple[int, int, int, int] | None,
        *,
        cached_r9_clip: dict[str, Any] | None = None,
    ) -> dict[str, float | None]:
        feats = self._encode_image(rgb_u8)
        scores: dict[str, float | None] = {}
        for key in (
            "rainy_weather",
            "clear_dry",
            "wet_road",
            "dry_road",
            "natural_photo",
            "artificial_filter",
            "natural_rainy_photo",
            "artificial_rainy_photo",
            "natural_generic_photo",
            "synthetic_generic_photo",
        ):
            sim = (feats @ self._text_embeds[key].T).squeeze(0)
            scores[f"clip_{key}_mean"] = float(sim.mean().item())

        scores["clip_rainy_minus_clear"] = float(scores["clip_rainy_weather_mean"] - scores["clip_clear_dry_mean"])
        scores["clip_wet_minus_dry_full"] = float(scores["clip_wet_road_mean"] - scores["clip_dry_road_mean"])
        scores["clip_natural_minus_artificial"] = float(scores["clip_natural_photo_mean"] - scores["clip_artificial_filter_mean"])
        scores["clip_nat_rain_minus_art_rain"] = float(scores["clip_natural_rainy_photo_mean"] - scores["clip_artificial_rainy_photo_mean"])
        scores["clip_nat_generic_minus_syn_generic"] = float(scores["clip_natural_generic_photo_mean"] - scores["clip_synthetic_generic_photo_mean"])

        if cached_r9_clip is not None and "clip_wet_minus_dry_roi" in cached_r9_clip:
            scores["clip_wet_road_roi_mean"] = cached_r9_clip.get("clip_wet_road_roi_mean")
            scores["clip_dry_road_roi_mean"] = cached_r9_clip.get("clip_dry_road_roi_mean")
            scores["clip_wet_minus_dry_roi"] = cached_r9_clip.get("clip_wet_minus_dry_roi")
        elif road_roi is not None:
            y0, y1, x0, x1 = road_roi
            crop = rgb_u8[y0:y1, x0:x1]
            c_feats = self._encode_image(crop)
            wet_r = float((c_feats @ self._text_embeds["wet_road"].T).mean().item())
            dry_r = float((c_feats @ self._text_embeds["dry_road"].T).mean().item())
            scores["clip_wet_road_roi_mean"] = wet_r
            scores["clip_dry_road_roi_mean"] = dry_r
            scores["clip_wet_minus_dry_roi"] = float(wet_r - dry_r)
        else:
            scores["clip_wet_road_roi_mean"] = None
            scores["clip_dry_road_roi_mean"] = None
            scores["clip_wet_minus_dry_roi"] = None
        return scores

    def score_indoor_eligibility(self, rgb_u8: np.ndarray) -> dict[str, Any]:
        """Section 7 diagnostic: Outdoor street scene vs indoor enclosed scene (margin > 0.0)."""
        feats = self._encode_image(rgb_u8)
        out_m = float((feats @ self._text_embeds["outdoor_street_scene"].T).mean().item())
        in_m = float((feats @ self._text_embeds["indoor_enclosed_scene"].T).mean().item())
        margin = float(out_m - in_m)
        return {
            "clip_outdoor_mean": out_m,
            "clip_indoor_mean": in_m,
            "clip_outdoor_minus_indoor": margin,
            "predicted_outdoor_eligible": bool(margin > 0.0),
        }


# ---------------------------------------------------------------------------
# Cache keys & B08/B09 DINO influence diagnostics
# ---------------------------------------------------------------------------


def round91_output_cache_key(
    sample_id: str,
    r42_pixel_hash: str,
    depth_sha256: str,
    variant: str,
    variant_spec: dict[str, Any],
    seed_sha256: str,
    config_sha256: str,
    *,
    extra_tag: str = "",
) -> str:
    payload = {
        "algo": R91_ALGORITHM_VERSION,
        "sample_id": sample_id,
        "r42_pixel_hash": r42_pixel_hash,
        "depth_sha256": depth_sha256,
        "variant": variant,
        "wet_mode": variant_spec["wet_mode"],
        "lambda_w": float(variant_spec["lambda_w"]),
        "rain_mode": variant_spec["rain_mode"],
        "intensity": int(variant_spec["intensity"]),
        "seed_sha256": seed_sha256,
        "config_sha256": config_sha256,
        "extra_tag": extra_tag,
    }
    return digest(canonical_bytes(payload))


def compute_b08_b09_dino_influence(
    rows: list[dict[str, Any]],
    variant: str,
    baseline: str,
    road_ids: list[str],
) -> dict[str, Any]:
    """Quantify B08 and B09 contribution to aggregate ΔDINO on Road_editable (n=9)."""
    per_src: dict[str, float] = {}
    for sid in road_ids:
        va = [float(r["dino_cosine"]) for r in rows if r["sample_id"] == sid and r["variant"] == variant and r.get("dino_cosine") is not None]
        vb = [float(r["dino_cosine"]) for r in rows if r["sample_id"] == sid and r["variant"] == baseline and r.get("dino_cosine") is not None]
        if va and vb:
            per_src[sid] = float(np.mean(va) - np.mean(vb))
    vals_all = list(per_src.values())
    vals_no_b08 = [v for k, v in per_src.items() if k != "B08"]
    vals_no_b09 = [v for k, v in per_src.items() if k != "B09"]
    vals_no_both = [v for k, v in per_src.items() if k not in ("B08", "B09")]
    tot = float(sum(vals_all))
    d08 = per_src.get("B08", 0.0)
    d09 = per_src.get("B09", 0.0)
    return {
        "comparison": f"{variant} - {baseline}",
        "full_n9_mean": float(np.mean(vals_all)) if vals_all else None,
        "full_n9_median": float(np.median(vals_all)) if vals_all else None,
        "b08_delta": float(d08),
        "b09_delta": float(d09),
        "mean_excl_b08": float(np.mean(vals_no_b08)) if vals_no_b08 else None,
        "mean_excl_b09": float(np.mean(vals_no_b09)) if vals_no_b09 else None,
        "mean_excl_b08_b09": float(np.mean(vals_no_both)) if vals_no_both else None,
        "b08_b09_share_of_total_delta": float((d08 + d09) / tot) if abs(tot) > 1e-12 else 0.0,
    }
