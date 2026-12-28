"""Experimental Phase 5 Round 11.5: Fine-grained Geographic Protection & Scene Eligibility.

Pure, deterministic, config-driven building blocks (zero core pipeline modifications):
  - Exp A: Text Detection Guard from cached PP-OCRv5_server_det polygons + T1 dilation
  - Exp B: Thin Structure Guard (B0 LSD & B1 DeepLSD) with sky-support & thin-ridge filter
  - Exp C1: CIELAB local-contrast + chromaticity + geometric Road Paint Guard (additive on G3)
  - Exp C2: Strictly diagnostic Road Mask Fragmentation attribution & micro-hole audit
  - Exp D: Scene Eligibility (D0-D3) combining StreetCLIP P2/P3 & cached semantic evidence
  - Post-XAI Guard composition & hard invariants (K_new >= K_V4, K->L/R == 0)
  - Stratified 400-point independent blinded audit sampler with Horvitz-Thompson weights
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from geocera.generation.color import linear
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

R11_5_ALGORITHM_VERSION = "r11.5-v1"
R11_5_VARIANTS = ("F0", "F1", "F2", "F3", "F4", "F5", "F6")


def load_round11_5_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Perceptual Color Space: Exact CIE 1976 L*a*b* (D65) in pure NumPy
# ---------------------------------------------------------------------------


def rgb_to_lab_d65(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB [H, W, 3] to CIE 1976 L*a*b* (D65) float32."""
    lin = linear(rgb_u8.astype(np.float32) / np.float32(255.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = np.float32(216.0 / 24389.0)
    kappa = np.float32(24389.0 / 27.0)

    def _f(t: np.ndarray) -> np.ndarray:
        t_pos = np.maximum(t, np.float32(0.0))
        return np.where(t_pos > eps, np.cbrt(t_pos), (kappa * t_pos + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def _disk_struct(radius: int) -> np.ndarray:
    r = int(max(0, radius))
    if r == 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


# ---------------------------------------------------------------------------
# Post-XAI Guard Composition & Hard Invariants (Section 8)
# ---------------------------------------------------------------------------


def apply_r11_5_post_xai_guard(
    caps_v4: np.ndarray,
    extra_guard: np.ndarray,
    u_guard: np.ndarray,
) -> np.ndarray:
    """Strictly monotonic Post-XAI guard: K_new = K_V4 U G, L_new = L_V4 \\ G, R_new = R_V4 \\ G."""
    g = np.asarray(extra_guard, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    out = np.asarray(caps_v4, dtype=np.uint8).copy()
    out[g] = KEEP
    return out


def verify_r11_5_post_xai_invariants(
    caps_v4: np.ndarray,
    caps_new: np.ndarray,
    extra_guard: np.ndarray,
    u_guard: np.ndarray,
) -> dict[str, Any]:
    """Verify K_new >= K_V4, K->L/R == 0, exact L/R subtraction, and UI preservation."""
    c0 = np.asarray(caps_v4, dtype=np.uint8)
    c1 = np.asarray(caps_new, dtype=np.uint8)
    g = np.asarray(extra_guard, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    u = np.asarray(u_guard, dtype=bool)

    k0, l0, r0 = (c0 == KEEP), (c0 == CAP_LIGHT), (c0 == INPAINT)
    k1, l1, r1 = (c1 == KEEP), (c1 == CAP_LIGHT), (c1 == INPAINT)

    k_to_lr = int((k0 & (l1 | r1)).sum())
    l_to_r = int((l0 & r1).sum())
    r_to_l = int((r0 & l1).sum())
    ui_changed = int(((c0 != c1) & u).sum())
    exact_formula = bool(
        np.array_equal(k1, k0 | g)
        and np.array_equal(l1, l0 & (~g))
        and np.array_equal(r1, r0 & (~g))
    )
    return {
        "k_superset_holds": bool(k_to_lr == 0),
        "k_to_lr_px": k_to_lr,
        "l_to_r_px": l_to_r,
        "r_to_l_px": r_to_l,
        "ui_changed_px": ui_changed,
        "exact_post_xai_formula": exact_formula,
        "newly_locked_L_px": int((l0 & k1).sum()),
        "newly_locked_R_px": int((r0 & k1).sum()),
        "newly_locked_total_px": int(((l0 | r0) & k1).sum()),
        "all_invariants_pass": bool(exact_formula and k_to_lr == 0 and l_to_r == 0 and r_to_l == 0 and ui_changed == 0),
    }


# ---------------------------------------------------------------------------
# Experiment A — Text Detection Guard (PP-OCRv5_server_det polygons)
# ---------------------------------------------------------------------------


def t1_dilation_radius_px(h: int, w: int) -> int:
    """GeoCERA inherited T1 protection dilation radius: max(2, round(0.004 * min(H, W)))."""
    return max(2, int(round(0.004 * float(min(h, w)))))


def build_text_guard_from_polygons(
    polys: list[list[list[float]]],
    scores: list[float],
    h: int,
    w: int,
    u_guard: np.ndarray,
    box_thresh: float = 0.60,
    dilation_px: int = 3,
    max_single_poly_area_frac: float = 0.15,
) -> dict[str, Any]:
    """Rasterize cached text polygons above box_thresh, exclude UI & degenerate boxes, dilate by dilation_px."""
    u = np.asarray(u_guard, dtype=bool)
    non_ui = ~u
    img_area = float(max(h * w, 1))
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)

    n_total = len(polys)
    n_kept = 0
    n_ui_skipped = 0
    n_oversize_skipped = 0
    kept_scores: list[float] = []

    for poly, sc in zip(polys, scores, strict=True):
        if float(sc) < float(box_thresh):
            continue
        pts = [(float(p[0]), float(p[1])) for p in poly]
        if len(pts) < 3:
            continue
        # Quick per-polygon mask to check UI overlap and area cap
        tmp = Image.new("L", (w, h), 0)
        ImageDraw.Draw(tmp).polygon(pts, fill=255)
        pm = np.asarray(tmp, dtype=np.uint8) > 0
        p_area = int(pm.sum())
        if p_area == 0:
            continue
        if (float(p_area) / img_area) > float(max_single_poly_area_frac):
            n_oversize_skipped += 1
            continue
        if float((pm & u).sum()) / float(p_area) >= 0.50:
            n_ui_skipped += 1
            continue
        draw.polygon(pts, fill=255)
        n_kept += 1
        kept_scores.append(float(sc))

    raw_mask = (np.asarray(canvas, dtype=np.uint8) > 0) & non_ui
    if int(dilation_px) > 0 and raw_mask.any():
        guard_mask = ndimage.binary_dilation(raw_mask, structure=_disk_struct(int(dilation_px))) & non_ui
    else:
        guard_mask = raw_mask.copy()

    return {
        "raw_mask": raw_mask,
        "guard_mask": guard_mask,
        "n_raw_polys": n_total,
        "n_kept_polys": n_kept,
        "n_ui_skipped": n_ui_skipped,
        "n_oversize_skipped": n_oversize_skipped,
        "mean_kept_score": float(np.mean(kept_scores)) if kept_scores else float("nan"),
        "raw_px": int(raw_mask.sum()),
        "guard_px": int(guard_mask.sum()),
    }


# ---------------------------------------------------------------------------
# Experiment B — Thin Structure Guard (B0 LSD & B1 DeepLSD)
# ---------------------------------------------------------------------------


def build_sky_support_mask(
    sky_cloud_mask: np.ndarray,
    u_guard: np.ndarray,
    collar_frac: float = 0.009,
) -> np.ndarray:
    """Sky/cloud semantic support dilated by a thin boundary collar (default ~6px at 662h), minus UI."""
    h, w = sky_cloud_mask.shape[:2]
    r_col = max(2, int(round(float(collar_frac) * float(min(h, w)))))
    base = np.asarray(sky_cloud_mask, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    if not base.any():
        return base
    return ndimage.binary_dilation(base, structure=_disk_struct(r_col)) & (~np.asarray(u_guard, dtype=bool))


def filter_and_rasterize_thin_segments(
    segments_xyxy: np.ndarray,
    rgb_x: np.ndarray,
    sky_support: np.ndarray,
    u_guard: np.ndarray,
    cfg: dict[str, Any],
    radius_px: int | None = None,
    apply_ridge_filter: bool = True,
) -> dict[str, Any]:
    """Filter line segments inside sky_support using length + perpendicular thin-ridge test, then rasterize.

    A true wire/cable on sky is a thin ridge (both sides perpendicular to the segment differ
    from the center in the SAME sign: dark wire against brighter sky, or bright wire against
    darker sky), whereas a cloud boundary or roof/horizon edge is a step edge (one side darker,
    one side brighter). This photometric ridge criterion suppresses cloud/roof/horizon FPs
    without assuming every straight line in sky is a wire.
    """
    h, w = rgb_x.shape[:2]
    scale = float(min(h, w)) / 662.0
    min_len = float(cfg["min_segment_length_frac"]) * float(min(h, w))
    probe_d = max(2, int(round(float(cfg["ridge_probe_offset_px"]) * scale)))
    min_sky_frac = float(cfg["ridge_min_sky_support_frac"])
    min_contrast = float(cfg["ridge_min_signed_contrast_l"])
    max_asym = float(cfg["ridge_max_step_asymmetry_ratio"])
    r_wire = int(radius_px) if radius_px is not None else max(1, int(round(float(cfg["primary_radius_px_at_662"]) * scale)))

    # Luma [0..100] for fast perpendicular profile sampling
    lab_l = rgb_to_lab_d65(rgb_x)[..., 0]
    sky_sup = np.asarray(sky_support, dtype=bool)
    non_ui = ~np.asarray(u_guard, dtype=bool)

    segs = np.asarray(segments_xyxy, dtype=np.float32).reshape(-1, 4) if len(segments_xyxy) else np.empty((0, 4), dtype=np.float32)

    kept_segs: list[tuple[float, float, float, float]] = []
    sky_raw_segs: list[tuple[float, float, float, float]] = []
    est_half_widths: list[float] = []
    n_short = 0
    n_outside_sky = 0
    n_step_edge_rejected = 0

    for x0, y0, x1, y1 in segs:
        dx, dy = float(x1 - x0), float(y1 - y0)
        length = math.hypot(dx, dy)
        if length < min_len:
            n_short += 1
            continue
        n_samp = max(8, int(round(length)))
        ts = np.linspace(0.0, 1.0, n_samp, dtype=np.float32)
        xs = np.clip(np.rint(x0 + ts * dx).astype(np.int32), 0, w - 1)
        ys = np.clip(np.rint(y0 + ts * dy).astype(np.int32), 0, h - 1)

        if float(sky_sup[ys, xs].mean()) < min_sky_frac or float(non_ui[ys, xs].mean()) < 0.80:
            n_outside_sky += 1
            continue
        sky_raw_segs.append((float(x0), float(y0), float(x1), float(y1)))

        if apply_ridge_filter:
            nx, ny = -dy / length, dx / length
            xp = np.clip(np.rint(x0 + ts * dx + probe_d * nx).astype(np.int32), 0, w - 1)
            yp = np.clip(np.rint(y0 + ts * dy + probe_d * ny).astype(np.int32), 0, h - 1)
            xm = np.clip(np.rint(x0 + ts * dx - probe_d * nx).astype(np.int32), 0, w - 1)
            ym = np.clip(np.rint(y0 + ts * dy - probe_d * ny).astype(np.int32), 0, h - 1)

            lc = lab_l[ys, xs]
            lp = lab_l[yp, xp]
            lm = lab_l[ym, xm]

            # Ridge strength: min of (lp - lc, lm - lc) for dark wire, or (lc - lp, lc - lm) for bright wire
            dark_ridge = float(np.median(np.minimum(lp - lc, lm - lc)))
            bright_ridge = float(np.median(np.minimum(lc - lp, lc - lm)))
            ridge_score = max(dark_ridge, bright_ridge)
            step_mag = float(np.median(np.abs(lp - lm)))
            # Step-edge rejection: for a step edge, lp and lm are on opposite sides of lc -> ridge_score <= 0!
            # Also reject highly asymmetric roof/tree-sky edges where step >> ridge.
            asym_ratio = step_mag / max(step_mag + max(ridge_score, 0.0), 1e-6)
            if ridge_score < min_contrast or asym_ratio > max_asym:
                n_step_edge_rejected += 1
                continue
            # Estimate local half-width from 1..probe_d perpendicular profile
            hw = 1.0
            for d_try in range(1, probe_d + 1):
                xpt = np.clip(np.rint(x0 + ts * dx + d_try * nx).astype(np.int32), 0, w - 1)
                ypt = np.clip(np.rint(y0 + ts * dy + d_try * ny).astype(np.int32), 0, h - 1)
                xmt = np.clip(np.rint(x0 + ts * dx - d_try * nx).astype(np.int32), 0, w - 1)
                ymt = np.clip(np.rint(y0 + ts * dy - d_try * ny).astype(np.int32), 0, h - 1)
                if dark_ridge >= bright_ridge:
                    diff_d = float(np.median(np.minimum(lab_l[ypt, xpt] - lc, lab_l[ymt, xmt] - lc)))
                else:
                    diff_d = float(np.median(np.minimum(lc - lab_l[ypt, xpt], lc - lab_l[ymt, xmt])))
                if diff_d >= 0.5 * ridge_score:
                    hw = float(d_try)
                    break
            est_half_widths.append(hw)

        kept_segs.append((float(x0), float(y0), float(x1), float(y1)))

    def _raster(seg_list: list[tuple[float, float, float, float]], dil: int) -> tuple[np.ndarray, np.ndarray]:
        im = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in seg_list:
            dr.line([(x0, y0), (x1, y1)], fill=255, width=1)
        m_line = (np.asarray(im, dtype=np.uint8) > 0) & sky_sup & non_ui
        if dil > 0 and m_line.any():
            m_g = ndimage.binary_dilation(m_line, structure=_disk_struct(dil)) & sky_sup & non_ui
        else:
            m_g = m_line.copy()
        return m_line, m_g

    line_mask, guard_mask = _raster(kept_segs, r_wire)
    _, raw_sky_guard_mask = _raster(sky_raw_segs, r_wire)

    raw_sky_len = float(sum(math.hypot(x1 - x0, y1 - y0) for x0, y0, x1, y1 in sky_raw_segs))
    kept_len = float(sum(math.hypot(x1 - x0, y1 - y0) for x0, y0, x1, y1 in kept_segs))
    _, n_cc = ndimage.label(guard_mask, structure=np.ones((3, 3), dtype=int))

    return {
        "line_mask": line_mask,
        "guard_mask": guard_mask,
        "raw_sky_guard_mask": raw_sky_guard_mask,
        "n_total_segments": int(len(segs)),
        "n_sky_raw_segments": len(sky_raw_segs),
        "n_kept_segments": len(kept_segs),
        "n_short_rejected": n_short,
        "n_outside_sky_rejected": n_outside_sky,
        "n_step_edge_rejected": n_step_edge_rejected,
        "sky_raw_total_length_px": raw_sky_len,
        "kept_total_length_px": kept_len,
        "guard_px": int(guard_mask.sum()),
        "raw_sky_guard_px": int(raw_sky_guard_mask.sum()),
        "guard_cc_count": int(n_cc),
        "fragmentation_cc_per_100px_len": float(n_cc) / max(kept_len / 100.0, 1e-6) if kept_len > 0 else 0.0,
        "mean_est_half_width_px": float(np.mean(est_half_widths)) if est_half_widths else float("nan"),
        "radius_px": r_wire,
    }


# ---------------------------------------------------------------------------
# Experiment C1 — CIELAB Road Paint Protection Guard (Additive on G3)
# ---------------------------------------------------------------------------


def build_road_paint_guard_cielab(
    rgb_x: np.ndarray,
    m_road_sidewalk: np.ndarray,
    g3_mask: np.ndarray,
    u_guard: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Slot/country/hue-agnostic CIELAB local contrast + chromaticity + geometry road paint guard.

    Strictly restricted to road/sidewalk support \\ U_guard and strictly additive on G3.
    Separates white/yellow lane markings, crosswalks, symbols, and colored curb/road paint
    from smooth asphalt/gravel texture without hardcoding any hue or location.
    """
    rs = np.asarray(m_road_sidewalk, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    g3 = np.asarray(g3_mask, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    h, w = rgb_x.shape[:2]

    if not rs.any():
        empty = np.zeros((h, w), dtype=bool)
        return {
            "paint_extra_mask": empty, "combined_mask": g3.copy(),
            "bright_cand_px": 0, "colored_cand_px": 0, "kept_cc_count": 0, "paint_extra_px": 0,
        }

    lab = rgb_to_lab_d65(rgb_x)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_ch, b_ch)

    # Local masked mean background over road/sidewalk support via normalized box filter (fast & exact!)
    win = int(cfg["local_bg_window_px"])
    rs_f = rs.astype(np.float32)
    denom = np.maximum(ndimage.uniform_filter(rs_f, size=win, mode="nearest"), 1e-4)
    bg_l = ndimage.uniform_filter(l_ch * rs_f, size=win, mode="nearest") / denom
    bg_a = ndimage.uniform_filter(a_ch * rs_f, size=win, mode="nearest") / denom
    bg_b = ndimage.uniform_filter(b_ch * rs_f, size=win, mode="nearest") / denom
    bg_c = ndimage.uniform_filter(chroma * rs_f, size=win, mode="nearest") / denom

    delta_l = l_ch - bg_l
    delta_c = chroma - bg_c
    delta_e = np.sqrt((l_ch - bg_l) ** 2 + (a_ch - bg_a) ** 2 + (b_ch - bg_b) ** 2)

    # Branch 1: Bright achromatic markings (white lane lines, crosswalks, road arrows/symbols)
    bright_cand = (
        rs
        & (delta_l >= float(cfg["bright_marking_delta_L_min"]))
        & (l_ch >= float(cfg["bright_marking_L_min"]))
        & (chroma <= float(cfg["bright_marking_chroma_max"]))
    )
    # Branch 2: Colored road/curb paint (yellow lines, red/blue/green curb or bike lane paint — hue-agnostic!)
    colored_cand = (
        rs
        & (chroma >= float(cfg["colored_paint_chroma_min"]))
        & (delta_c >= float(cfg["colored_paint_delta_C_min"]))
        & (delta_e >= float(cfg["colored_paint_delta_E_min"]))
    )

    cand = bright_cand | colored_cand
    lbl, n_cc = ndimage.label(cand, structure=np.ones((3, 3), dtype=int))

    rs_area = float(max(int(rs.sum()), 1))
    min_area = int(cfg["min_component_area_px"])
    max_area = float(cfg["max_component_road_area_frac"]) * rs_area
    geom = cfg["min_elongation_or_compact_area_px"]
    min_aspect = float(geom["min_aspect"])
    compact_area = int(geom["compact_area_min"])
    compact_dl = float(geom["compact_delta_L_min"])
    compact_dc = float(geom["compact_delta_C_min"])

    kept = np.zeros((h, w), dtype=bool)
    kept_cc = 0
    if n_cc > 0:
        slices = ndimage.find_objects(lbl)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub = lbl[sl] == idx
            area = int(sub.sum())
            if area < min_area or float(area) > max_area:
                continue
            ys_l, xs_l = np.nonzero(sub)
            # PCA elongation (orientation-invariant aspect ratio for diagonal lane lines & curbs!)
            if area >= 6:
                pts = np.stack([xs_l.astype(np.float64), ys_l.astype(np.float64)], axis=1)
                pts -= pts.mean(axis=0, keepdims=True)
                cov = (pts.T @ pts) / float(area)
                evals = np.linalg.eigvalsh(cov)
                aspect = math.sqrt(max(float(evals[-1]), 1e-6) / max(float(evals[0]), 0.25))
            else:
                aspect = 1.0
            med_dl = float(np.median(delta_l[sl][sub]))
            med_dc = float(np.median(delta_c[sl][sub]))
            is_elongated = aspect >= min_aspect
            is_strong_compact = (area >= compact_area) and (med_dl >= compact_dl or med_dc >= compact_dc)
            if is_elongated or is_strong_compact:
                kept[sl] |= sub
                kept_cc += 1

    r_dil = int(cfg["dilation_radius_px"])
    if r_dil > 0 and kept.any():
        paint_extra = ndimage.binary_dilation(kept, structure=_disk_struct(r_dil)) & rs
    else:
        paint_extra = kept.copy()

    combined = (g3 | paint_extra) & (~np.asarray(u_guard, dtype=bool))
    return {
        "paint_extra_mask": paint_extra,
        "combined_mask": combined,
        "bright_cand_px": int(bright_cand.sum()),
        "colored_cand_px": int(colored_cand.sum()),
        "kept_cc_count": kept_cc,
        "paint_extra_px": int(paint_extra.sum()),
        "new_over_g3_px": int((paint_extra & (~g3)).sum()),
    }


# ---------------------------------------------------------------------------
# Experiment C2 — Road Mask Fragmentation Diagnostic (STRICTLY DIAGNOSTIC!)
# ---------------------------------------------------------------------------


def analyze_road_fragmentation(
    rgb_x: np.ndarray,
    m_road_union: np.ndarray,
    caps_v4: np.ndarray,
    orig_t1_marking: np.ndarray,
    orig_t1_other: np.ndarray,
    dense_prot: np.ndarray,
    xai_keep: np.ndarray,
    g3_mask: np.ndarray,
    paint_extra: np.ndarray,
    u_guard: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Trace every Keep connected component inside road back to its origin & quantify fragmentation.

    STRICTLY DIAGNOSTIC: never modifies F0-F6 or opens K in generation.
    """
    non_ui = ~np.asarray(u_guard, dtype=bool)
    road = np.asarray(m_road_union, dtype=bool) & non_ui
    road_px = int(road.sum())
    h, w = rgb_x.shape[:2]

    if road_px == 0:
        return {
            "road_px": 0, "road_editable_px": 0, "road_keep_px": 0,
            "keep_cc_count": 0, "hole_density_per_mp_road": 0.0, "hole_density_per_mp_img": 0.0,
            "boundary_len_per_1k_editable": 0.0, "largest_editable_cc_frac": float("nan"),
            "road_fragmentation_ratio": float("nan"),
            "cc_le25": 0, "cc_26_100": 0, "cc_101_500": 0, "cc_501_2500": 0, "cc_gt2500": 0,
            "origin_orig_t1_marking_px": 0, "origin_orig_t1_other_px": 0,
            "origin_dense_prot_px": 0, "origin_xai_keep_px": 0, "origin_g3_px": 0, "origin_unseg_px": 0,
            "origin_orig_t1_marking_cc": 0, "origin_orig_t1_other_cc": 0,
            "origin_dense_prot_cc": 0, "origin_xai_keep_cc": 0, "origin_g3_cc": 0, "origin_unseg_cc": 0,
            "diag_asphalt_microhole_px": 0, "diag_asphalt_microhole_cc": 0,
            "diag_true_marking_hole_px": 0, "diag_morph_r3_recoverable_px": 0,
            "diag_morph_r5_recoverable_px": 0,
        }

    road_edit = road & (caps_v4 != KEEP)
    road_keep = road & (caps_v4 == KEEP)
    edit_px = int(road_edit.sum())
    keep_px = int(road_keep.sum())

    # Editable road connectivity & boundary length
    if edit_px > 0:
        elbl, n_ecc = ndimage.label(road_edit, structure=np.ones((3, 3), dtype=int))
        ecc_sizes = np.bincount(elbl.ravel())[1:]
        largest_edit = int(ecc_sizes.max()) if ecc_sizes.size else 0
        largest_edit_frac = float(largest_edit) / float(edit_px)
        frag_ratio = 1.0 - largest_edit_frac
        eroded = ndimage.binary_erosion(road_edit, structure=np.ones((3, 3), dtype=bool))
        bnd_len = int((road_edit & (~eroded)).sum())
        bnd_per_1k = 1000.0 * float(bnd_len) / float(edit_px)
    else:
        largest_edit_frac = 0.0
        frag_ratio = 1.0
        bnd_per_1k = 0.0

    # Local CIELAB contrast for distinguishing asphalt/gravel micro-holes vs true road markings
    lab = rgb_to_lab_d65(rgb_x)
    l_ch, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    rf = road.astype(np.float32)
    denom = np.maximum(ndimage.uniform_filter(rf, size=45, mode="nearest"), 1e-4)
    dl_abs = np.abs(l_ch - ndimage.uniform_filter(l_ch * rf, size=45, mode="nearest") / denom)
    dc_abs = np.abs(chroma - ndimage.uniform_filter(chroma * rf, size=45, mode="nearest") / denom)

    # Connected components of Keep holes inside road
    klbl, n_kcc = ndimage.label(road_keep, structure=np.ones((3, 3), dtype=int))
    bins = [0, 0, 0, 0, 0]  # <=25, 26-100, 101-500, 501-2500, >2500
    orig_px = {"orig_t1_marking": 0, "orig_t1_other": 0, "dense_prot": 0, "xai_keep": 0, "g3": 0, "unseg": 0}
    orig_cc = {k: 0 for k in orig_px}

    diag_asphalt_px = 0
    diag_asphalt_cc = 0
    diag_marking_px = 0
    max_micro = int(cfg["asphalt_texture_microhole_max_area_px"])
    max_dl = float(cfg["asphalt_texture_max_delta_L"])
    max_dc = float(cfg["asphalt_texture_max_delta_C"])

    if n_kcc > 0:
        slices = ndimage.find_objects(klbl)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub = klbl[sl] == idx
            a = int(sub.sum())
            if a <= 25:
                bins[0] += 1
            elif a <= 100:
                bins[1] += 1
            elif a <= 500:
                bins[2] += 1
            elif a <= 2500:
                bins[3] += 1
            else:
                bins[4] += 1

            # Dominant causal origin of this Keep component (priority order by causal stage)
            o_t1m = int((sub & orig_t1_marking[sl]).sum())
            o_t1o = int((sub & orig_t1_other[sl]).sum())
            o_dp = int((sub & dense_prot[sl]).sum())
            o_g3 = int((sub & g3_mask[sl]).sum())
            o_xai = int((sub & xai_keep[sl]).sum())
            scores_o = [
                ("orig_t1_marking", o_t1m),
                ("orig_t1_other", o_t1o),
                ("dense_prot", o_dp),
                ("g3", o_g3),
                ("xai_keep", o_xai),
            ]
            best_o, best_v = max(scores_o, key=lambda kv: kv[1])
            if best_v == 0:
                best_o = "unseg"
            orig_px[best_o] += a
            orig_cc[best_o] += 1

            # Controlled diagnostic separation: low-contrast asphalt/gravel micro-hole vs true marking
            is_protected_paint_or_obj = bool(
                (sub & g3_mask[sl]).any()
                or (sub & paint_extra[sl]).any()
                or (sub & orig_t1_other[sl]).any()
                or (sub & dense_prot[sl]).any()
            )
            med_dl = float(np.median(dl_abs[sl][sub]))
            med_dc = float(np.median(dc_abs[sl][sub]))
            if (a <= max_micro) and (not is_protected_paint_or_obj) and (med_dl < max_dl) and (med_dc < max_dc):
                diag_asphalt_px += a
                diag_asphalt_cc += 1
            elif (best_o in ("orig_t1_marking", "g3")) or (med_dl >= max_dl) or (med_dc >= max_dc):
                diag_marking_px += a

    # Controlled diagnostic morphology closing on road_edit minus hard objects/paint (estimate only!)
    hard_road_keep = orig_t1_other | dense_prot | g3_mask | paint_extra | xai_keep
    morph_rec = {}
    for r_m in cfg["morphology_close_radii_px"]:
        closed = ndimage.binary_closing(road_edit, structure=_disk_struct(int(r_m))) & road & (~hard_road_keep)
        morph_rec[int(r_m)] = int((closed & (~road_edit)).sum())

    return {
        "road_px": road_px,
        "road_editable_px": edit_px,
        "road_keep_px": keep_px,
        "keep_cc_count": int(n_kcc),
        "hole_density_per_mp_road": float(n_kcc) / (float(road_px) / 1e6),
        "hole_density_per_mp_img": float(n_kcc) / (float(h * w) / 1e6),
        "boundary_len_per_1k_editable": bnd_per_1k,
        "largest_editable_cc_frac": largest_edit_frac,
        "road_fragmentation_ratio": frag_ratio,
        "cc_le25": bins[0], "cc_26_100": bins[1], "cc_101_500": bins[2], "cc_501_2500": bins[3], "cc_gt2500": bins[4],
        "origin_orig_t1_marking_px": orig_px["orig_t1_marking"],
        "origin_orig_t1_other_px": orig_px["orig_t1_other"],
        "origin_dense_prot_px": orig_px["dense_prot"],
        "origin_xai_keep_px": orig_px["xai_keep"],
        "origin_g3_px": orig_px["g3"],
        "origin_unseg_px": orig_px["unseg"],
        "origin_orig_t1_marking_cc": orig_cc["orig_t1_marking"],
        "origin_orig_t1_other_cc": orig_cc["orig_t1_other"],
        "origin_dense_prot_cc": orig_cc["dense_prot"],
        "origin_xai_keep_cc": orig_cc["xai_keep"],
        "origin_g3_cc": orig_cc["g3"],
        "origin_unseg_cc": orig_cc["unseg"],
        "diag_asphalt_microhole_px": diag_asphalt_px,
        "diag_asphalt_microhole_cc": diag_asphalt_cc,
        "diag_true_marking_hole_px": diag_marking_px,
        "diag_morph_r3_recoverable_px": morph_rec.get(3, 0),
        "diag_morph_r5_recoverable_px": morph_rec.get(5, 0),
    }


# ---------------------------------------------------------------------------
# Experiment D — Scene Eligibility (D0-D3)
# ---------------------------------------------------------------------------


def classify_scene_eligibility(
    d1_margin_in: float,
    s_out: float,
    s_in: float,
    s_cov: float,
    sem_stats: dict[str, float],
    rules: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate D1 (zero-margin out vs in), D2 (3-way out/in/cov), and D3 (StreetCLIP + semantic evidence).

    Never assumes sky == 0 implies indoor; distinguishes open_outdoor, partially_covered_outdoor,
    underpass, tunnel, and indoor with explicit per-condition A/B/C/D eligibility.
    """
    margin_in = float(s_out - s_in)
    margin_cov = float(s_out - s_cov)

    # D1: R9.1 inherited zero-margin outdoor vs indoor
    d1_pred = "outdoor" if float(d1_margin_in) >= 0.0 else "indoor"

    # D2: Three-way StreetCLIP argmax
    if s_in >= s_out and s_in >= s_cov:
        d2_pred = "indoor"
    elif s_cov >= s_out and s_cov >= s_in:
        d2_pred = "covered"
    else:
        d2_pred = "outdoor"

    # D3: Combine StreetCLIP margins with cached Stage 1 + OneFormer semantic evidence
    sky_frac = float(sem_stats.get("sky_frac", 0.0))
    road_frac = float(sem_stats.get("road_frac", 0.0))
    indoor_ade_frac = float(sem_stats.get("indoor_ade_frac", 0.0))
    overhead_ade_frac = float(sem_stats.get("overhead_ade_frac", 0.0))

    cov_caut = float(rules["covered_margin_caution"])
    min_sky = float(rules["min_sky_for_open_sky_confirm"])
    in_ade_thr = float(rules["indoor_ade_support_thresh"])

    if d2_pred == "indoor" or (d1_pred == "indoor" and indoor_ade_frac >= in_ade_thr):
        d3_scene = "indoor"
    elif d2_pred == "covered":
        if sky_frac < 0.005 and overhead_ade_frac >= 0.10:
            d3_scene = "tunnel"
        elif road_frac >= 0.10:
            d3_scene = "underpass"
        else:
            d3_scene = "partially_covered_outdoor"
    elif margin_cov < cov_caut and (sky_frac < min_sky or overhead_ade_frac >= 0.05):
        # Borderline covered outdoor (e.g. wide bridge/overpass canopy with road visible)
        d3_scene = "underpass" if (road_frac >= 0.10 and overhead_ade_frac >= 0.05) else "partially_covered_outdoor"
    else:
        d3_scene = "open_outdoor"

    elig_map = rules["eligibility_matrix_by_scene_type"][d3_scene]
    return {
        "d1_margin_in": float(d1_margin_in),
        "d1_pred": d1_pred,
        "d2_s_out": float(s_out),
        "d2_s_in": float(s_in),
        "d2_s_cov": float(s_cov),
        "d2_margin_in": margin_in,
        "d2_margin_cov": margin_cov,
        "d2_pred": d2_pred,
        "d3_scene_type": d3_scene,
        "elig_A": elig_map["A"],
        "elig_B": elig_map["B"],
        "elig_C": elig_map["C"],
        "elig_D": elig_map["D"],
    }


# ---------------------------------------------------------------------------
# Independent Stratified 400-Point Blinded Audit Sampler (Section 9.3)
# ---------------------------------------------------------------------------


def sample_r11_5_blinded_audit_points(
    sid: str,
    rgb_x: np.ndarray,
    caps_v4: np.ndarray,
    u_guard: np.ndarray,
    text_guard: np.ndarray,
    wire_b0: np.ndarray,
    wire_b1: np.ndarray,
    paint_extra: np.ndarray,
    g3_mask: np.ndarray,
    m_road_union: np.ndarray,
    m_sky_support: np.ndarray,
    root_seed: int,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Sample 10 deterministic stratified points per slot (400 total) with exact HT sampling weights.

    Strictly covers:
      - S1: Text guard detections (prioritizing newly locked over V4)
      - S2: Thin structure detections OR B0!=B1 detector disagreements
      - S3: Road paint guard detections (paint_extra or G3)
      - S4: Road Keep holes & ordinary asphalt/gravel NOT hit by paint guards
      - S5: Editable background (L_V4 U R_V4) NOT hit by ANY new guard (captures FNs!)
      - S6: High-gradient / boundary / indoor / covered hard edges missed by guards
    """
    non_ui = ~np.asarray(u_guard, dtype=bool)
    edit_v4 = (caps_v4 != KEEP) & non_ui
    any_new_guard = (text_guard | wire_b1 | wire_b0 | paint_extra) & non_ui

    # Edge magnitude on Original X for hard-edge stratum S6
    gray = rgb_to_lab_d65(rgb_x)[..., 0]
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    gmag = np.hypot(gx, gy)
    edge_thr = float(np.quantile(gmag[non_ui], 0.85)) if non_ui.any() else 10.0
    hard_edge_unhit = (gmag >= edge_thr) & edit_v4 & (~any_new_guard)

    # Disjoint priority strata so Horvitz-Thompson probabilities are exact!
    s1 = text_guard & edit_v4
    if not s1.any():
        s1 = text_guard & non_ui
    s2 = ((wire_b1 | wire_b0) & edit_v4) & (~s1)
    if not s2.any():
        s2 = ((wire_b1 | wire_b0) & non_ui) & (~s1)
    s3 = (paint_extra & edit_v4) & (~s1) & (~s2)
    if not s3.any():
        s3 = ((paint_extra | g3_mask) & non_ui) & (~s1) & (~s2)
    s4 = (m_road_union & non_ui) & (~s1) & (~s2) & (~s3)
    s6 = hard_edge_unhit & (~s1) & (~s2) & (~s3) & (~s4)
    s5 = edit_v4 & (~s1) & (~s2) & (~s3) & (~s4) & (~s6)

    strata_masks = [
        ("S1_text_guard_hit", s1, 2),
        ("S2_thin_guard_hit_or_disagree", s2, 2),
        ("S3_paint_guard_hit", s3, 2),
        ("S4_road_holes_and_texture", s4, 1),
        ("S5_editable_background_non_hit", s5, 2),
        ("S6_indoor_covered_and_hard_edge", s6, 1),
    ]

    seed_bytes = hashlib.sha256(f"{root_seed}|{cfg['sampling_seed_stream']}|{sid}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    target_n = int(cfg["points_per_slot"])

    chosen: list[dict[str, Any]] = []
    used_xy: set[tuple[int, int]] = set()

    # Pass 1: draw target quota from each non-empty stratum
    for sname, smask, quota in strata_masks:
        ys, xs = np.nonzero(smask)
        n_avail = int(len(xs))
        if n_avail == 0:
            continue
        k = min(quota, n_avail)
        idxs = rng.choice(n_avail, size=k, replace=False)
        for ii in idxs:
            px, py = int(xs[ii]), int(ys[ii])
            used_xy.add((px, py))
            chosen.append({
                "sample_id": sid, "stratum": sname, "x": px, "y": py,
                "stratum_area_px": n_avail, "stratum_n_drawn": k,
                "sampling_prob": float(k) / float(n_avail),
                "point_pixel_weight": float(n_avail) / float(k),
            })

    # Pass 2: if some guard strata were empty on this image, top up to exactly 10 points from S5/S4/S6/non_ui
    fallback_order = [
        ("S5_editable_background_non_hit", s5),
        ("S4_road_holes_and_texture", s4),
        ("S6_indoor_covered_and_hard_edge", s6),
        ("S5_editable_background_non_hit", non_ui),
    ]
    for sname, smask in fallback_order:
        if len(chosen) >= target_n:
            break
        ys, xs = np.nonzero(smask)
        n_avail = int(len(xs))
        if n_avail == 0:
            continue
        need = target_n - len(chosen)
        perm = rng.permutation(n_avail)
        added = 0
        for ii in perm:
            if added >= need:
                break
            px, py = int(xs[ii]), int(ys[ii])
            if (px, py) in used_xy:
                continue
            used_xy.add((px, py))
            chosen.append({
                "sample_id": sid, "stratum": sname, "x": px, "y": py,
                "stratum_area_px": n_avail, "stratum_n_drawn": 1,
                "sampling_prob": 1.0 / float(n_avail),
                "point_pixel_weight": float(n_avail),
            })
            added += 1

    # Recompute exact stratum_n_drawn & HT weights per stratum after any top-ups
    by_s: dict[str, list[dict[str, Any]]] = {}
    for pt in chosen:
        by_s.setdefault(pt["stratum"], []).append(pt)
    for sname, pts in by_s.items():
        k_tot = len(pts)
        for pt in pts:
            area = int(pt["stratum_area_px"])
            pt["stratum_n_drawn"] = k_tot
            pt["sampling_prob"] = float(k_tot) / float(max(area, 1))
            pt["point_pixel_weight"] = float(area) / float(max(k_tot, 1))

    # Shuffle point order so point_index 1..10 gives ZERO hint about stratum during blinded review!
    order = rng.permutation(len(chosen))
    out: list[dict[str, Any]] = []
    for p_idx, oi in enumerate(order, start=1):
        rec = dict(chosen[int(oi)])
        rec["point_index"] = p_idx
        out.append(rec)
    return out
