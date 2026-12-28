"""Experimental Phase 5 Round 11.7: Integrated Stage 1 Segmentation & Geographic Protection.

Strictly experimental, pure, deterministic, config-driven building blocks (zero core edits):
  - Exp D: Wide paint (extended scales {97,129,193} + exterior clean road background +
           boundary-attached uniform interior fill), low-saturation hue-agnostic colored paint
           (relative chroma ratio + regional chromatic homogeneity + curb support), and
           faded/distant stripe collinear rescue (never bridging gaps!).
  - Exp E: High-precision Street View navigation UI guard (Stage 0 experimental overlay:
           white/cyan chevrons with drop-shadow rim + V-template NCC, translucent X crosshair
           with 4-arm X-template NCC, hover oval ring; preserves physical arrows & U0 subset U1).
  - Exp F: Thin-B0 integration (OpenCV LSD + thin-ridge verification, r=2px; no DeepLSD).
  - Exp G: Non-road OCR guard (OCR0..OCR3 from cached PP-OCRv5 polygons; zero new checkpoints).
  - Exp H: Scene Eligibility D3 (S0..S3 with caution policy & geometry-supported overhead check).
  - Exp I: Full 15-layer independent provenance, guard overlap, 3-denominator metrics, and
           strict immutable/permission safety invariants.
  - Exp J: Stage 2 region correspondence, IoU, merge/split, score delta, threshold crossing,
           control-mask provenance, and high-sensitivity region diagnostics (frozen Stage 2!).
  - Independent Blinded Audit Sampler: >=800 NEW unique points cleanly split into Set A
    (probability-based stratified audit) and Set B (targeted failure audit), strictly disjoint
    from Round 11.6 historical coordinates.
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

from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_5 import (
    build_sky_support_mask,
    build_text_guard_from_polygons,
    classify_scene_eligibility,
    filter_and_rasterize_thin_segments,
    rgb_to_lab_d65,
    t1_dilation_radius_px,
)
from geocera.experimental.round11_6 import (
    circular_dilate,
    core_disk_struct,
    core_t1_radius,
    evaluate_revised_overlap_gate,
    is_marking_candidate_row,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

R11_7_ALGORITHM_VERSION = "r11.7-v1"
R11_7_VARIANTS = (
    "I0", "I1", "I2", "I3", "I4", "I5", "I6", "I7",
    "I1-T", "I1-N", "I1-O", "I4-P",
)


def load_round11_7_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _masked_box_mean(arr: np.ndarray, valid_f: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    denom = ndimage.uniform_filter(valid_f, size=int(win), mode="nearest")
    num = ndimage.uniform_filter(arr * valid_f, size=int(win), mode="nearest")
    safe = np.maximum(denom, np.float32(1e-5))
    return (num / safe).astype(np.float32), denom.astype(np.float32)


def _component_pca_simple(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    """Return (theta_deg in [0,180), elongation, major, minor)."""
    n = len(xs)
    if n <= 1:
        return 0.0, 1.0, 1.0, 1.0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n)
    evals, evecs = np.linalg.eigh(cov)
    l_min = max(float(evals[0]), 0.08)
    l_max = max(float(evals[1]), l_min)
    elong = math.sqrt(l_max / l_min)
    v_maj = evecs[:, 1]
    theta = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0]))) % 180.0
    return theta, elong, 4.0 * math.sqrt(l_max), 4.0 * math.sqrt(l_min)


def _angle_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# ---------------------------------------------------------------------------
# Experiment D — Wide Paint, Low-Saturation Colored Paint & Faded Markings
# ---------------------------------------------------------------------------


def detect_wide_and_faded_paint(
    rgb_x: np.ndarray,
    verify_mask: np.ndarray,
    road_mask: np.ndarray,
    sidewalk_mask: np.ndarray,
    m4_core_mask: np.ndarray,
    m4_components: list[dict[str, Any]],
    cielab_m4: dict[str, np.ndarray],
    other_protected: np.ndarray,
    u_guard: np.ndarray,
    d_cfg: dict[str, Any],
    *,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Experiment D (D1-D4): Additive wide/low-sat/faded paint recovery on top of M4.

    Strictly restricted to road/sidewalk non-UI support (and candidate verify_mask for wide/low-sat
    paint), preserving M4 confirmed/uncertain masks and NEVER bridging empty gaps or using
    global morphological closing!
    """
    h, w = rgb_x.shape[:2]
    d1c = {**d_cfg["d1_wide_paint"], **(override.get("d1", {}) if override else {})}
    d2c = {**d_cfg["d2_low_sat_colored_paint"], **(override.get("d2", {}) if override else {})}
    d3c = {**d_cfg["d3_faded_and_distant_markings"], **(override.get("d3", {}) if override else {})}

    non_ui = ~np.asarray(u_guard, dtype=bool)
    road = np.asarray(road_mask, dtype=bool) & non_ui
    sw = np.asarray(sidewalk_mask, dtype=bool) & non_ui
    rs = road | sw
    vm = np.asarray(verify_mask, dtype=bool) & rs
    m4_core = np.asarray(m4_core_mask, dtype=bool) & non_ui
    op = np.asarray(other_protected, dtype=bool)

    empty = np.zeros((h, w), dtype=bool)
    if not rs.any():
        return {
            "wide_white_mask": empty,
            "low_sat_colored_mask": empty,
            "curb_colored_mask": empty,
            "wide_paint_mask": empty,
            "faded_paint_mask": empty,
            "wide_paint_dilated": empty,
            "faded_paint_dilated": empty,
            "combined_core_mask": m4_core.copy(),
            "combined_dilated_mask": circular_dilate(m4_core, core_t1_radius((h, w))) & non_ui,
            "candidate_decisions": [],
            "stats": {
                "wide_white_px": 0, "low_sat_colored_px": 0, "curb_colored_px": 0,
                "wide_paint_total_px": 0,
                "faded_px": 0, "new_core_over_m4_px": 0, "new_dil_over_m4_px": 0,
            },
        }

    lab = cielab_m4["lab"]
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = cielab_m4["chroma"]
    grad_l = cielab_m4["grad_L"]

    # Clean road background support excluding existing M4 paint and high-brightness/chroma paint
    bg_base = rs & (~op)
    # Robust road-level median background (safe against wide foreground zebra / bike lane!)
    clean_seed = bg_base & (~m4_core) & (chroma < 14.0) & (l_ch < 74.0)
    if int(clean_seed.sum()) < max(100, int(0.15 * int(bg_base.sum()))):
        clean_seed = bg_base & (~m4_core)
    if not clean_seed.any():
        clean_seed = rs

    vf_clean = clean_seed.astype(np.float32)
    vf_all = bg_base.astype(np.float32)

    # Local smoothness of L* (paint is uniform; mottled sunlit gravel/asphalt has high 5x5 std)
    l_mean5 = ndimage.uniform_filter(l_ch, size=5, mode="nearest")
    l_sq5 = ndimage.uniform_filter(l_ch * l_ch, size=5, mode="nearest")
    local_std_l = np.sqrt(np.maximum(l_sq5 - l_mean5 * l_mean5, np.float32(0.0)))

    # Extended multi-scale clean background estimation (D1a: {97, 129, 193})
    ext_scales = [int(s) for s in d1c["extended_scales_px"]]
    max_dl_ext = cielab_m4["delta_L"].copy()
    max_zl_ext = cielab_m4["z_L"].copy()
    max_dc_ext = cielab_m4["delta_C"].copy()
    max_de_ext = cielab_m4["delta_E"].copy()
    max_zc_ext = cielab_m4["z_C"].copy()
    bg_c_best = np.full((h, w), float(np.median(chroma[clean_seed])), dtype=np.float32)

    for s in ext_scales:
        l_bg, den = _masked_box_mean(l_ch, vf_clean, s)
        a_bg, _ = _masked_box_mean(a_ch, vf_clean, s)
        b_bg, _ = _masked_box_mean(b_ch, vf_clean, s)
        c_bg, _ = _masked_box_mean(chroma, vf_clean, s)
        valid_s = den >= 0.08
        if not valid_s.any():
            l_bg, den = _masked_box_mean(l_ch, vf_all, s)
            a_bg, _ = _masked_box_mean(a_ch, vf_all, s)
            b_bg, _ = _masked_box_mean(b_ch, vf_all, s)
            c_bg, _ = _masked_box_mean(chroma, vf_all, s)
            valid_s = den >= 0.08
        abs_dev_l, _ = _masked_box_mean(np.abs(l_ch - l_bg), vf_clean, s)
        abs_dev_c, _ = _masked_box_mean(np.abs(chroma - c_bg), vf_clean, s)
        sig_l = np.maximum(np.float32(1.2533) * abs_dev_l, np.float32(3.5))
        sig_c = np.maximum(np.float32(1.2533) * abs_dev_c, np.float32(2.5))
        dl = l_ch - l_bg
        dc = np.hypot(a_ch - a_bg, b_ch - b_bg)
        de = np.sqrt(dl * dl + dc * dc)
        zl = dl / sig_l
        zc = dc / sig_c
        imp_l = valid_s & (dl > max_dl_ext)
        max_dl_ext = np.where(imp_l, dl, max_dl_ext)
        max_zl_ext = np.where(imp_l, zl, max_zl_ext)
        imp_c = valid_s & (dc > max_dc_ext)
        max_dc_ext = np.where(imp_c, dc, max_dc_ext)
        max_zc_ext = np.where(imp_c, zc, max_zc_ext)
        bg_c_best = np.where(imp_c, c_bg, bg_c_best)
        max_de_ext = np.where(valid_s & (de > max_de_ext), de, max_de_ext)

    # Distance to confirmed M4 markings (for wide-stripe interior attachment & curb adjacency!)
    dist_to_m4 = (
        ndimage.distance_transform_edt(~m4_core).astype(np.float32)
        if m4_core.any()
        else np.full((h, w), 999.0, dtype=np.float32)
    )
    dist_road_bnd = ndimage.distance_transform_edt(rs).astype(np.float32)

    rs_area = float(max(int(rs.sum()), 1))
    decisions: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # D1: Wide White Paint Recovery (zebra crossings, wide stop bars)
    # ------------------------------------------------------------------
    wide_white = np.zeros((h, w), dtype=bool)
    if vm.any() and m4_core.any():
        ww_cand = (
            vm
            & (~m4_core)
            & (dist_to_m4 <= float(d1c["wide_white_max_dist_to_m4_px"]))
            & (max_dl_ext >= float(d1c["wide_white_delta_L_min"]))
            & (l_ch >= float(d1c["wide_white_L_min"]))
            & (chroma <= float(d1c["wide_white_chroma_max"]))
            & (max_zl_ext >= float(d1c["wide_white_z_L_min"]))
            & (local_std_l <= float(d1c["wide_white_max_local_std_L"]))
        )
        if ww_cand.any():
            # Require exterior annulus contrast verification per connected component!
            lbl_w, n_w = ndimage.label(ww_cand, structure=np.ones((3, 3), dtype=int))
            r_in = int(d1c["exterior_bg_annulus_inner_px"])
            r_out = int(d1c["exterior_bg_annulus_outer_px"])
            max_w_area = float(d1c["wide_white_max_road_area_frac"]) * rs_area
            for idx, sl in enumerate(ndimage.find_objects(lbl_w), start=1):
                if sl is None:
                    continue
                sub = lbl_w[sl] == idx
                area = int(sub.sum())
                if area < int(d1c["wide_white_min_area_px"]) or float(area) > max_w_area:
                    continue
                # Must touch or sit directly adjacent (<=8px) to an existing confirmed M4 marking edge!
                min_d_m4 = float(dist_to_m4[sl][sub].min())
                if min_d_m4 > 8.0:
                    continue
                # Compute exterior clean road background inside padded bbox annulus
                y0 = max(0, sl[0].start - r_out)
                y1 = min(h, sl[0].stop + r_out)
                x0 = max(0, sl[1].start - r_out)
                x1 = min(w, sl[1].stop + r_out)
                comp_pad = np.zeros((y1 - y0, x1 - x0), dtype=bool)
                comp_pad[sl[0].start - y0 : sl[0].stop - y0, sl[1].start - x0 : sl[1].stop - x0] = sub
                dt_ext = ndimage.distance_transform_edt(~comp_pad)
                ann = (dt_ext >= float(r_in)) & (dt_ext <= float(r_out)) & clean_seed[y0:y1, x0:x1]
                if int(ann.sum()) < 40:
                    ann = (dt_ext >= float(r_in)) & (dt_ext <= float(r_out)) & bg_base[y0:y1, x0:x1] & (~comp_pad)
                if int(ann.sum()) < 25:
                    continue
                ext_l = float(np.median(l_ch[y0:y1, x0:x1][ann]))
                med_l = float(np.median(l_ch[sl][sub]))
                ext_dl = med_l - ext_l
                med_grad = float(np.median(grad_l[sl][ndimage.binary_dilation(sub) & (~sub)])) if (ndimage.binary_dilation(sub) & (~sub)).any() else 0.0
                # Also verify crisp edge around combined (M4_local | sub)
                if ext_dl >= float(d1c["wide_white_delta_L_min"]) and (med_grad >= float(d1c["wide_white_min_boundary_grad_L"]) or min_d_m4 <= 2.5):
                    wide_white[sl] |= sub
                    decisions.append({
                        "branch": "D1_wide_white", "state": "CONFIRMED_MARKING",
                        "area_px": area, "ext_delta_L": round(ext_dl, 2),
                        "med_L": round(med_l, 2), "min_dist_m4": round(min_d_m4, 2),
                        "reason": "wide_paint_interior_verified_vs_exterior_road_annulus",
                    })
                else:
                    decisions.append({
                        "branch": "D1_wide_white", "state": "CONFIRMED_BACKGROUND",
                        "area_px": area, "ext_delta_L": round(ext_dl, 2),
                        "med_L": round(med_l, 2), "min_dist_m4": round(min_d_m4, 2),
                        "reason": "rejected_insufficient_exterior_contrast_or_soft_edge",
                    })

    # ------------------------------------------------------------------
    # D2: Low-Saturation Colored Paint (bike lanes, painted curbs)
    # ------------------------------------------------------------------
    low_sat_colored = np.zeros((h, w), dtype=bool)
    curb_colored = np.zeros((h, w), dtype=bool)
    if vm.any():
        rel_c_ratio = chroma / np.maximum(bg_c_best, np.float32(3.0))
        ls_cand = (
            vm
            & (~m4_core)
            & (~wide_white)
            & (chroma >= float(d2c["chroma_min"]))
            & (max_dc_ext >= float(d2c["delta_C_min"]))
            & (max_de_ext >= float(d2c["delta_E_min"]))
            & (rel_c_ratio >= float(d2c["relative_chroma_ratio_min"]))
            & (max_zc_ext >= float(d2c["chroma_z_min"]))
        )
        if ls_cand.any():
            lbl_c, n_c = ndimage.label(ls_cand, structure=np.ones((3, 3), dtype=int))
            max_c_area = float(d2c["max_component_road_area_frac"]) * rs_area
            for idx, sl in enumerate(ndimage.find_objects(lbl_c), start=1):
                if sl is None:
                    continue
                sub = lbl_c[sl] == idx
                area = int(sub.sum())
                if area < int(d2c["min_component_area_px"]) or float(area) > max_c_area:
                    continue
                sub_a = a_ch[sl][sub]
                sub_b = b_ch[sl][sub]
                ab_std = float(math.sqrt(float(np.var(sub_a)) + float(np.var(sub_b))))
                med_dc = float(np.median(max_dc_ext[sl][sub]))
                med_rel = float(np.median(rel_c_ratio[sl][sub]))
                # Regional chromatic homogeneity rejects warm sunlight/gravel speckles!
                if ab_std <= float(d2c["max_intra_ab_std"]):
                    low_sat_colored[sl] |= sub
                    decisions.append({
                        "branch": "D2_low_sat_colored", "state": "CONFIRMED_MARKING",
                        "area_px": area, "med_delta_C": round(med_dc, 2),
                        "ab_std": round(ab_std, 2), "rel_chroma_ratio": round(med_rel, 2),
                        "reason": "homogeneous_low_sat_colored_paint_verified",
                    })
                else:
                    decisions.append({
                        "branch": "D2_low_sat_colored", "state": "CONFIRMED_BACKGROUND",
                        "area_px": area, "med_delta_C": round(med_dc, 2),
                        "ab_std": round(ab_std, 2), "rel_chroma_ratio": round(med_rel, 2),
                        "reason": "rejected_heterogeneous_chromatic_texture",
                    })

        # Painted curb edge recovery near road/sidewalk boundary (e.g. A08#2, D08)
        curb_cand = (
            vm
            & (~m4_core)
            & (~wide_white)
            & (~low_sat_colored)
            & (dist_road_bnd <= float(d2c["curb_boundary_dist_px"]))
            & (chroma >= float(d2c["curb_chroma_min"]))
            & (max_dc_ext >= float(d2c["curb_delta_C_min"]))
            & (rel_c_ratio >= 1.35)
        )
        if curb_cand.any():
            lbl_cb, _ = ndimage.label(curb_cand, structure=np.ones((3, 3), dtype=int))
            for idx, sl in enumerate(ndimage.find_objects(lbl_cb), start=1):
                if sl is None:
                    continue
                sub = lbl_cb[sl] == idx
                area = int(sub.sum())
                if area < int(d2c["curb_min_area_px"]):
                    continue
                ys_l, xs_l = np.nonzero(sub)
                _, elong, _, _ = _component_pca_simple(xs_l, ys_l)
                min_dm4 = float(dist_to_m4[sl][sub].min())
                if elong >= 2.0 or min_dm4 <= float(d2c["curb_max_dist_to_m4_px"]):
                    curb_colored[sl] |= sub
                    decisions.append({
                        "branch": "D2_curb_colored", "state": "CONFIRMED_MARKING",
                        "area_px": area, "elongation": round(elong, 2),
                        "min_dist_m4": round(min_dm4, 2),
                        "reason": "painted_curb_boundary_verified",
                    })

    # ------------------------------------------------------------------
    # D3: Faded & Small Distant Stripes Aligned with Confirmed Markings
    # ------------------------------------------------------------------
    faded_mask = np.zeros((h, w), dtype=bool)
    # Build confirmed line anchors from M4 components (elongated or dashed lines)
    anchors = [
        c for c in m4_components
        if c.get("state_m4") == "CONFIRMED_MARKING"
        and (float(c.get("elongation", 1.0)) >= 1.85 or int(c.get("area", 0)) >= 20)
    ]
    if anchors:
        # Search inside verify_mask OR road pixels within collinear alignment of confirmed lines
        # (allows rescuing tiny distant dashes like B09#4 that are inside raw road/verify support!)
        search_dom = (vm | road) & (~m4_core) & (~wide_white) & (~low_sat_colored) & (~curb_colored) & (~op)
        f_cand = (
            search_dom
            & (cielab_m4["delta_L"] >= float(d3c["faded_delta_L_min"]))
            & (l_ch >= float(d3c["faded_L_min"]))
            & (cielab_m4["z_L"] >= float(d3c["faded_z_L_min"]))
            & (chroma <= float(d3c["faded_chroma_max"]))
        )
        if f_cand.any():
            lbl_f, _ = ndimage.label(f_cand, structure=np.ones((3, 3), dtype=int))
            max_dtheta = float(d3c["collinear_max_dtheta_deg"])
            max_perp = float(d3c["collinear_max_perp_px"])
            max_gap = float(d3c["collinear_max_gap_px"])
            w_log_max = float(d3c["width_log_ratio_max"])

            for idx, sl in enumerate(ndimage.find_objects(lbl_f), start=1):
                if sl is None:
                    continue
                sub = lbl_f[sl] == idx
                area = int(sub.sum())
                if area < int(d3c["min_area_px"]) or area > int(d3c["max_area_px"]):
                    continue
                y0, x0 = int(sl[0].start), int(sl[1].start)
                ys_l, xs_l = np.nonzero(sub)
                ys = ys_l + y0
                xs = xs_l + x0
                cx, cy = float(xs.mean()), float(ys.mean())
                theta, elong, major, minor = _component_pca_simple(xs, ys)
                in_vm_frac = float((vm[sl] & sub).sum()) / float(area)
                med_dl = float(np.median(cielab_m4["delta_L"][sl][sub]))
                med_zl = float(np.median(cielab_m4["z_L"][sl][sub]))
                er_s = ndimage.binary_erosion(sub, structure=np.ones((3, 3), dtype=bool), border_value=0)
                rim_s = (sub & (~er_s)) | (ndimage.binary_dilation(sub, structure=np.ones((3, 3), dtype=bool)) & (~sub))
                med_grad = float(np.median(grad_l[sl][rim_s])) if rim_s.any() else float(np.median(grad_l[sl][sub]))
                est_w = max(minor / 2.0, 1.0)

                # Must either be clearly elongated OR a small crisp distant dash inside verify_mask/road
                is_small_dash = (
                    area <= int(d3c["distant_small_max_area_px"])
                    and med_dl >= float(d3c["distant_small_min_delta_L"])
                    and med_zl >= float(d3c["distant_small_min_z_L"])
                    and med_grad >= float(d3c["min_boundary_grad_L"])
                )
                is_faded_stripe = (
                    in_vm_frac >= 0.50
                    and elong >= float(d3c["min_elongation"])
                    and med_grad >= float(d3c["min_boundary_grad_L"])
                )
                if not (is_small_dash or is_faded_stripe):
                    continue

                # Check collinearity / parallel alignment with at least one confirmed anchor!
                aligned = False
                best_reason = ""
                for anc in anchors:
                    ax, ay = float(anc["centroid"][0]), float(anc["centroid"][1])
                    dist = math.hypot(cx - ax, cy - ay)
                    if dist > max_gap or dist < 1.0:
                        continue
                    a_th = float(anc["pca_theta_deg"])
                    rad = math.radians(a_th)
                    ux, uy = math.cos(rad), math.sin(rad)
                    perp = abs((cx - ax) * (-uy) + (cy - ay) * ux)
                    a_w = max(float(anc.get("local_width_med", 3.0)), 1.0)
                    w_diff = abs(math.log(max(est_w, 1.0) / a_w))

                    if is_faded_stripe:
                        if _angle_diff_180(theta, a_th) <= max_dtheta and perp <= max_perp and w_diff <= w_log_max:
                            aligned = True
                            best_reason = "collinear_faded_stripe_aligned_with_confirmed_m4"
                            break
                    elif is_small_dash:
                        # Small distant dash: lies right along the ray of a confirmed lane/edge dash!
                        # Tight perpendicular corridor (<= 14px) and consistent perspective shrinking (est_w <= a_w * 1.3)
                        if perp <= min(max_perp, 14.0) and dist <= float(d3c["distant_small_corridor_px"]) * 4.0 and est_w <= a_w * 1.35:
                            if area <= 18 or _angle_diff_180(theta, a_th) <= 28.0:
                                aligned = True
                                best_reason = "small_distant_dash_collinear_continuation"
                                break

                if aligned:
                    faded_mask[sl] |= sub
                    decisions.append({
                        "branch": "D3_faded_or_distant", "state": "CONFIRMED_MARKING",
                        "area_px": area, "med_delta_L": round(med_dl, 2),
                        "elongation": round(elong, 2), "in_vm_frac": round(in_vm_frac, 2),
                        "reason": best_reason,
                    })

    wide_paint_mask = wide_white | low_sat_colored | curb_colored
    r_t1 = core_t1_radius((h, w))
    combined_core = (m4_core | wide_paint_mask | faded_mask) & non_ui
    combined_dil = circular_dilate(combined_core, r_t1) & non_ui
    m4_dil = circular_dilate(m4_core, r_t1) & non_ui

    return {
        "wide_white_mask": wide_white,
        "low_sat_colored_mask": low_sat_colored,
        "curb_colored_mask": curb_colored,
        "wide_paint_mask": wide_paint_mask,
        "faded_paint_mask": faded_mask,
        "wide_paint_dilated": circular_dilate(wide_paint_mask, r_t1) & non_ui,
        "faded_paint_dilated": circular_dilate(faded_mask, r_t1) & non_ui,
        "combined_core_mask": combined_core,
        "combined_dilated_mask": combined_dil,
        "candidate_decisions": decisions,
        "stats": {
            "wide_white_px": int(wide_white.sum()),
            "low_sat_colored_px": int(low_sat_colored.sum()),
            "curb_colored_px": int(curb_colored.sum()),
            "wide_paint_total_px": int(wide_paint_mask.sum()),
            "faded_px": int(faded_mask.sum()),
            "new_core_over_m4_px": int((combined_core & (~m4_core)).sum()),
            "new_dil_over_m4_px": int((combined_dil & (~m4_dil)).sum()),
        },
    }


# ---------------------------------------------------------------------------
# Experiment E — Street View Navigation UI Guard (Experimental Stage 0 Ext)
# ---------------------------------------------------------------------------


def _make_v_chevron_templates(w: int, h: int) -> list[np.ndarray]:
    """Generate synthetic binary V-chevron templates across 12 orientations (0..330 deg) & 2 stroke widths.

    Handles both axis-aligned forward/back chevrons and perspective-angled left/right Street View chevrons.
    """
    out = []
    # Base canonical chevron drawn on a square canvas then rotated and resized to (w, h)
    sz = 48
    for frac in (0.14, 0.24):
        thickness = max(3, int(round(frac * sz)))
        base_im = Image.new("L", (sz, sz), 0)
        dr = ImageDraw.Draw(base_im)
        m = max(3, thickness)
        dr.line([(m, sz - m), (sz // 2, m), (sz - m, sz - m)], fill=255, width=thickness)
        for deg in range(0, 360, 30):
            rot = base_im.rotate(deg, resample=Image.Resampling.BILINEAR, expand=True)
            bbox = rot.getbbox()
            if bbox is None:
                continue
            cropped = rot.crop(bbox).resize((max(w, 2), max(h, 2)), Image.Resampling.BILINEAR)
            out.append((np.asarray(cropped, dtype=np.float32) >= 96.0).astype(np.float32))
    return out


def _make_x_templates(w: int, h: int) -> list[np.ndarray]:
    out = []
    for frac in (0.14, 0.24):
        im = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(im)
        t = max(2, int(round(frac * min(w, h))))
        m = max(1, t // 2)
        dr.line([(m, m), (w - 1 - m, h - 1 - m)], fill=255, width=t)
        dr.line([(m, h - 1 - m), (w - 1 - m, m)], fill=255, width=t)
        out.append((np.asarray(im, dtype=np.float32) > 0).astype(np.float32))
    return out


def _make_oval_ring_template(w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    t = max(2, int(round(0.14 * min(w, h))))
    dr.ellipse([1, 1, w - 2, h - 2], outline=255, width=t)
    return (np.asarray(im, dtype=np.float32) > 0).astype(np.float32)


def _binary_ncc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32) - float(a.mean())
    bf = b.astype(np.float32) - float(b.mean())
    den = float(math.sqrt(float((af * af).sum()) * float((bf * bf).sum())))
    if den < 1e-6:
        return 0.0
    return float((af * bf).sum() / den)


def detect_navigation_ui_overlays(
    rgb_x: np.ndarray,
    u0_guard: np.ndarray,
    e_cfg: dict[str, Any],
    *,
    cielab: dict[str, np.ndarray] | None = None,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Experiment E2: High-precision multi-cue Google Street View digital overlay detector.

    NEVER uses XAI score! NEVER relies on a single cue (color/shape/position alone).
    Distinguishes digital overlays from physical road markings via:
      1. Chevrons: bright white (or cyan hover) + crisp dark drop-shadow rim (absent on physical paint!)
                   + V-shape template NCC + hollow fill-ratio + low interior texture + screen-space band.
      2. Translucent X crosshair: semi-transparent neutral achromatic + 4-arm symmetric X-template NCC
                   + low internal texture + bounded aspect/size (rejects opaque/thick/yellow physical X).
      3. Hover oval ring: semi-transparent neutral achromatic oval ring + ring-template NCC.
    Uncertain candidates in [tau - margin, tau) are logged as UNCERTAIN (NOT marked UI) to maximize precision!
    """
    h, w = rgb_x.shape[:2]
    u0 = np.asarray(u0_guard, dtype=bool)
    non_u0 = ~u0

    ch_c = {**e_cfg["chevron_detector"], **(override.get("chevron", {}) if override else {})}
    xh_c = {**e_cfg["crosshair_x_detector"], **(override.get("crosshair", {}) if override else {})}
    ov_c = {**e_cfg["hover_oval_detector"], **(override.get("oval", {}) if override else {})}
    unc_margin = float(e_cfg.get("high_precision_uncertain_margin", 0.06))

    lab = cielab["lab"] if (cielab is not None and "lab" in cielab) else rgb_to_lab_d65(rgb_x)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_ch, b_ch).astype(np.float32)

    # Local 51x51 background L* for translucent overlay delta_L & drop-shadow verification
    l_bg = ndimage.uniform_filter(l_ch, size=51, mode="nearest")
    dl = l_ch - l_bg

    chevron_mask = np.zeros((h, w), dtype=bool)
    x_mask = np.zeros((h, w), dtype=bool)
    oval_mask = np.zeros((h, w), dtype=bool)
    uncertain_mask = np.zeros((h, w), dtype=bool)
    detections: list[dict[str, Any]] = []

    # --- Detector 1: White / Cyan Navigation Chevrons with Digital Drop-Shadow Rim ---
    y0_ch, y1_ch = int(round(ch_c["y_rel_band"][0] * h)), int(round(ch_c["y_rel_band"][1] * h))
    x0_ch, x1_ch = int(round(ch_c["x_rel_band"][0] * w)), int(round(ch_c["x_rel_band"][1] * w))
    roi_ch = np.zeros((h, w), dtype=bool)
    roi_ch[y0_ch:y1_ch, x0_ch:x1_ch] = True

    white_px = (l_ch >= float(ch_c["min_L_white"])) & (chroma <= float(ch_c["max_chroma_white"])) & (dl >= 14.0)
    if ch_c.get("allow_cyan_hover", True):
        cyan_px = (
            (l_ch >= float(ch_c["cyan_hover_min_L"]))
            & (a_ch <= float(ch_c["cyan_hover_a_max"]))
            & (b_ch >= float(ch_c["cyan_hover_b_range"][0]))
            & (b_ch <= float(ch_c["cyan_hover_b_range"][1]))
            & (dl >= 12.0)
        )
    else:
        cyan_px = np.zeros((h, w), dtype=bool)

    ch_cand = roi_ch & non_u0 & (white_px | cyan_px)
    if ch_cand.any():
        lbl, _ = ndimage.label(ch_cand, structure=np.ones((3, 3), dtype=int))
        bw_lo, bw_hi = ch_c["bbox_w_range_px"]
        bh_lo, bh_hi = ch_c["bbox_h_range_px"]
        fr_lo, fr_hi = ch_c["fill_ratio_range"]
        ncc_thr = float(ch_c["min_v_template_ncc"])
        for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
            if sl is None:
                continue
            sub = lbl[sl] == idx
            area = int(sub.sum())
            bh, bw = sub.shape
            if not (int(ch_c["min_area_px"]) <= area <= int(ch_c["max_area_px"])):
                continue
            if not (bw_lo <= bw <= bw_hi and bh_lo <= bh <= bh_hi):
                continue
            fill_r = float(area) / float(max(bw * bh, 1))
            if not (fr_lo <= fill_r <= fr_hi):
                continue
            int_std = float(np.std(l_ch[sl][sub]))
            if int_std > float(ch_c["max_internal_L_std"]):
                continue

            # Check digital drop-shadow rim immediately outside stroke (1..5px ring!)
            py0, py1 = max(0, sl[0].start - 10), min(h, sl[0].stop + 10)
            px0, px1 = max(0, sl[1].start - 10), min(w, sl[1].stop + 10)
            comp_p = np.zeros((py1 - py0, px1 - px0), dtype=bool)
            comp_p[sl[0].start - py0 : sl[0].stop - py0, sl[1].start - px0 : sl[1].stop - px0] = sub
            dt = ndimage.distance_transform_edt(~comp_p)
            rim = (dt >= 1.0) & (dt <= 4.5)
            outer = (dt >= 5.5) & (dt <= 10.0)
            if not rim.any():
                continue
            l_rim = l_ch[py0:py1, px0:px1][rim]
            l_out_med = float(np.median(l_ch[py0:py1, px0:px1][outer])) if outer.any() else float(np.median(l_bg[sl][sub]))
            drop_delta = l_out_med - l_rim
            drop_frac = float((drop_delta >= float(ch_c["min_drop_shadow_contrast_L"])).mean())
            drop_p75 = float(np.quantile(drop_delta, 0.75))

            if drop_frac < float(ch_c["min_drop_shadow_rim_frac"]):
                continue

            # V-shape template NCC (all 4 orientations)
            best_ncc = max(_binary_ncc(sub, tmpl) for tmpl in _make_v_chevron_templates(bw, bh))
            if best_ncc >= ncc_thr:
                # Include immediate drop-shadow rim around the confirmed chevron
                ch_full = np.zeros((h, w), dtype=bool)
                ch_full[py0:py1, px0:px1] = comp_p | (rim & ((l_out_med - l_ch[py0:py1, px0:px1]) >= 5.0))
                chevron_mask |= ch_full
                detections.append({
                    "kind": "nav_chevron", "status": "CONFIRMED_UI",
                    "bbox_xyxy": [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
                    "area_px": area, "fill_ratio": round(fill_r, 3),
                    "template_ncc": round(best_ncc, 3), "drop_rim_frac": round(drop_frac, 3),
                    "drop_p75_L": round(drop_p75, 2), "internal_L_std": round(int_std, 2),
                })
            elif best_ncc >= (ncc_thr - unc_margin):
                uncertain_mask[sl] |= sub
                detections.append({
                    "kind": "nav_chevron", "status": "UNCERTAIN_KEEP_PHYSICAL",
                    "bbox_xyxy": [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
                    "area_px": area, "fill_ratio": round(fill_r, 3),
                    "template_ncc": round(best_ncc, 3), "drop_rim_frac": round(drop_frac, 3),
                    "drop_p75_L": round(drop_p75, 2), "internal_L_std": round(int_std, 2),
                })

    # --- Detector 2: Translucent Street View X Crosshair ---
    y0_x, y1_x = int(round(xh_c["y_rel_band"][0] * h)), int(round(xh_c["y_rel_band"][1] * h))
    x0_x, x1_x = int(round(xh_c["x_rel_band"][0] * w)), int(round(xh_c["x_rel_band"][1] * w))
    roi_x = np.zeros((h, w), dtype=bool)
    roi_x[y0_x:y1_x, x0_x:x1_x] = True

    x_cand = (
        roi_x
        & non_u0
        & (~chevron_mask)
        & (l_ch >= float(xh_c["L_range"][0]))
        & (l_ch <= float(xh_c["L_range"][1]))
        & (dl >= float(xh_c["delta_L_range"][0]))
        & (dl <= float(xh_c["delta_L_range"][1]))
        & (chroma <= float(xh_c["max_chroma"]))
    )
    if x_cand.any():
        lbl, _ = ndimage.label(x_cand, structure=np.ones((3, 3), dtype=int))
        bw_lo, bw_hi = xh_c["bbox_w_range_px"]
        bh_lo, bh_hi = xh_c["bbox_h_range_px"]
        ar_lo, ar_hi = xh_c["aspect_wh_range"]
        fr_lo, fr_hi = xh_c["fill_ratio_range"]
        ncc_thr = float(xh_c["min_x_template_ncc"])
        for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
            if sl is None:
                continue
            sub = lbl[sl] == idx
            area = int(sub.sum())
            bh, bw = sub.shape
            if not (int(xh_c["min_area_px"]) <= area <= int(xh_c["max_area_px"])):
                continue
            if not (bw_lo <= bw <= bw_hi and bh_lo <= bh <= bh_hi):
                continue
            ar = float(bw) / float(max(bh, 1))
            if not (ar_lo <= ar <= ar_hi):
                continue
            fill_r = float(area) / float(max(bw * bh, 1))
            if not (fr_lo <= fill_r <= fr_hi):
                continue
            int_std = float(np.std(l_ch[sl][sub]))
            if int_std > float(xh_c["max_internal_L_std"]):
                continue
            # Reject opaque bright physical markings (physical white paint has delta_L >> 34 or high L*)
            med_dl = float(np.median(dl[sl][sub]))
            if med_dl > float(xh_c["delta_L_range"][1]) - 1.0:
                continue
            ncc_x = max(_binary_ncc(sub, tmpl) for tmpl in _make_x_templates(bw, bh))
            # Verify all 4 quadrants have arm pixels (symmetric X, not single diagonal line!)
            q_has = [
                sub[: bh // 2, : bw // 2].any(),
                sub[: bh // 2, bw // 2 :].any(),
                sub[bh // 2 :, : bw // 2].any(),
                sub[bh // 2 :, bw // 2 :].any(),
            ]
            if not all(q_has):
                continue
            if ncc_x >= ncc_thr:
                x_mask[sl] |= sub
                detections.append({
                    "kind": "nav_crosshair_x", "status": "CONFIRMED_UI",
                    "bbox_xyxy": [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
                    "area_px": area, "fill_ratio": round(fill_r, 3),
                    "template_ncc": round(ncc_x, 3), "med_delta_L": round(med_dl, 2),
                    "internal_L_std": round(int_std, 2),
                })
            elif ncc_x >= (ncc_thr - unc_margin):
                uncertain_mask[sl] |= sub
                detections.append({
                    "kind": "nav_crosshair_x", "status": "UNCERTAIN_KEEP_PHYSICAL",
                    "bbox_xyxy": [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
                    "area_px": area, "fill_ratio": round(fill_r, 3),
                    "template_ncc": round(ncc_x, 3), "med_delta_L": round(med_dl, 2),
                    "internal_L_std": round(int_std, 2),
                })

    # --- Detector 3: Translucent Hover Oval Ring (e.g. A07) ---
    y0_o, y1_o = int(round(ov_c["y_rel_band"][0] * h)), int(round(ov_c["y_rel_band"][1] * h))
    x0_o, x1_o = int(round(ov_c["x_rel_band"][0] * w)), int(round(ov_c["x_rel_band"][1] * w))
    roi_o = np.zeros((h, w), dtype=bool)
    roi_o[y0_o:y1_o, x0_o:x1_o] = True

    o_cand = (
        roi_o
        & non_u0
        & (~chevron_mask)
        & (~x_mask)
        & (l_ch >= float(ov_c["L_range"][0]))
        & (l_ch <= float(ov_c["L_range"][1]))
        & (dl >= float(ov_c["delta_L_range"][0]))
        & (dl <= float(ov_c["delta_L_range"][1]))
        & (chroma <= float(ov_c["max_chroma"]))
    )
    if o_cand.any():
        lbl, _ = ndimage.label(o_cand, structure=np.ones((3, 3), dtype=int))
        bw_lo, bw_hi = ov_c["bbox_w_range_px"]
        bh_lo, bh_hi = ov_c["bbox_h_range_px"]
        ar_lo, ar_hi = ov_c["aspect_wh_range"]
        ncc_thr = float(ov_c["min_oval_ring_ncc"])
        for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
            if sl is None:
                continue
            sub = lbl[sl] == idx
            area = int(sub.sum())
            bh, bw = sub.shape
            if not (int(ov_c["min_area_px"]) <= area <= int(ov_c["max_area_px"])):
                continue
            if not (bw_lo <= bw <= bw_hi and bh_lo <= bh <= bh_hi):
                continue
            ar = float(bw) / float(max(bh, 1))
            if not (ar_lo <= ar <= ar_hi):
                continue
            int_std = float(np.std(l_ch[sl][sub]))
            if int_std > float(ov_c["max_internal_L_std"]):
                continue
            ncc_o = _binary_ncc(sub, _make_oval_ring_template(bw, bh))
            if ncc_o >= ncc_thr:
                oval_mask[sl] |= sub
                detections.append({
                    "kind": "nav_hover_oval", "status": "CONFIRMED_UI",
                    "bbox_xyxy": [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
                    "area_px": area, "template_ncc": round(ncc_o, 3),
                    "internal_L_std": round(int_std, 2),
                })

    u_nav_raw = (chevron_mask | x_mask | oval_mask) & non_u0
    r_dil = int(ch_c.get("dilation_px", 3))
    u_nav = circular_dilate(u_nav_raw, r_dil) & non_u0
    u1 = u0 | u_nav
    assert np.array_equal(u0 & u1, u0), "Invariant violated: U0 must be a subset of U1!"

    return {
        "u_nav_raw": u_nav_raw,
        "u_nav": u_nav,
        "u1": u1,
        "chevron_mask": chevron_mask,
        "x_mask": x_mask,
        "oval_mask": oval_mask,
        "uncertain_mask": uncertain_mask,
        "detections": detections,
        "n_confirmed_ui": sum(1 for d in detections if d["status"] == "CONFIRMED_UI"),
        "n_uncertain_ui": sum(1 for d in detections if d["status"] != "CONFIRMED_UI"),
        "u_nav_px": int(u_nav.sum()),
    }


# ---------------------------------------------------------------------------
# Experiment F — Thin-B0 Integration (OpenCV LSD + Thin-Ridge, r=2px)
# ---------------------------------------------------------------------------


def run_thin_b0_guard(
    segments_xyxy: np.ndarray,
    rgb_x: np.ndarray,
    sky_cloud_mask: np.ndarray,
    u_guard: np.ndarray,
    r11_5_thin_cfg: dict[str, Any],
    *,
    radius_px: int = 2,
    min_signed_contrast_l: float | None = None,
) -> dict[str, Any]:
    """Exact reproduction of Round 11.5 Thin-B0 (OpenCV LSD + thin-ridge filter, r=2px)."""
    cfg = dict(r11_5_thin_cfg)
    if min_signed_contrast_l is not None:
        cfg["ridge_min_signed_contrast_l"] = float(min_signed_contrast_l)
    sky_sup = build_sky_support_mask(sky_cloud_mask, u_guard, collar_frac=float(cfg["sky_support_collar_frac"]))
    res = filter_and_rasterize_thin_segments(
        segments_xyxy, rgb_x, sky_sup, u_guard, cfg,
        radius_px=int(radius_px), apply_ridge_filter=True,
    )
    res["sky_support_mask"] = sky_sup
    return res


# ---------------------------------------------------------------------------
# Experiment G — Non-Road OCR Variants (OCR0, OCR1, OCR2, OCR3)
# ---------------------------------------------------------------------------


def build_ocr_variants(
    polys: list[list[list[float]]],
    scores: list[float],
    rgb_x: np.ndarray,
    road_sidewalk: np.ndarray,
    u0_guard: np.ndarray,
    u_nav: np.ndarray,
    g_cfg: dict[str, Any],
    *,
    box_thresh: float | None = None,
    road_ov_override: float | None = None,
) -> dict[str, Any]:
    """Build OCR0 (none), OCR1 (original PP-OCRv5), OCR2 (non-road), OCR3 (context-aware non-road)."""
    h, w = rgb_x.shape[:2]
    u0 = np.asarray(u0_guard, dtype=bool)
    non_u0 = ~u0
    unav = np.asarray(u_nav, dtype=bool)
    rs = np.asarray(road_sidewalk, dtype=bool) & non_u0
    bt = float(box_thresh) if box_thresh is not None else float(g_cfg["primary_box_thresh"])
    dil_px = t1_dilation_radius_px(h, w)

    # OCR0: Empty
    ocr0 = np.zeros((h, w), dtype=bool)

    # OCR1: Exact Round 11.5 PP-OCRv5
    res1 = build_text_guard_from_polygons(
        polys, scores, h, w, u0, box_thresh=bt, dilation_px=dil_px, max_single_poly_area_frac=0.15,
    )
    ocr1 = res1["guard_mask"]

    # Precompute local delta_L only if there are polygons above threshold
    above = [(poly, float(sc)) for poly, sc in zip(polys, scores, strict=True) if float(sc) >= bt and len(poly) >= 3]
    lab_l = rgb_to_lab_d65(rgb_x)[..., 0] if above else None
    l_bg = ndimage.uniform_filter(lab_l, size=45, mode="nearest") if lab_l is not None else None

    ocr2_raw = np.zeros((h, w), dtype=bool)
    ocr3_raw = np.zeros((h, w), dtype=bool)
    road_text_handoff = np.zeros((h, w), dtype=bool)
    poly_log: list[dict[str, Any]] = []

    img_area = float(max(h * w, 1))
    ocr2_rs_max = float(road_ov_override) if road_ov_override is not None else float(g_cfg["ocr2_max_road_sw_overlap"])
    ocr2_ui_max = float(g_cfg["ocr2_max_nav_ui_overlap"])
    ocr3_ui_max = float(g_cfg["ocr3_max_nav_ui_overlap"])
    ocr3_rs_hi = float(road_ov_override) if road_ov_override is not None else float(g_cfg["ocr3_road_interior_overlap"])
    ocr3_rs_lo = float(g_cfg["ocr3_road_boundary_overlap_low"])
    collar = int(g_cfg["ocr3_boundary_collar_px"])

    for p_idx, (poly, sc) in enumerate(above):
        pts = [(float(p[0]), float(p[1])) for p in poly]
        tmp = Image.new("L", (w, h), 0)
        ImageDraw.Draw(tmp).polygon(pts, fill=255)
        pm = (np.asarray(tmp, dtype=np.uint8) > 0) & non_u0
        p_area = int(pm.sum())
        if p_area == 0 or (float(p_area) / img_area) > 0.15:
            continue
        if float((pm & u0).sum()) / float(max(int((np.asarray(tmp, dtype=np.uint8) > 0).sum()), 1)) >= 0.50:
            continue

        rs_ov = float((pm & rs).sum()) / float(p_area)
        unav_ov = float((pm & unav).sum()) / float(p_area)
        med_dl = float(np.median(lab_l[pm] - l_bg[pm])) if (lab_l is not None and l_bg is not None) else 0.0

        # OCR2 decision: drop if road/sidewalk interior or nav UI overlap
        keep_ocr2 = (rs_ov < ocr2_rs_max) and (unav_ov < ocr2_ui_max)
        if keep_ocr2:
            ocr2_raw |= pm

        # OCR3 decision: context-aware non-road + conservative boundary collar + physical road-text handoff
        ocr3_action = "dropped"
        if unav_ov >= ocr3_ui_max:
            ocr3_action = "dropped_nav_ui_overlap"
        elif rs_ov >= ocr3_rs_hi:
            # Inside road/sidewalk interior: reject asphalt/shadow/UI FPs, BUT hand off high-contrast real road text!
            if sc >= float(g_cfg["ocr3_physical_road_text_score_min"]) and med_dl >= float(g_cfg["ocr3_physical_road_text_delta_L_min"]):
                road_text_handoff |= pm
                ocr3_raw |= pm
                ocr3_action = "physical_road_text_handoff"
            else:
                ocr3_action = "dropped_road_interior_fp"
        elif rs_ov >= ocr3_rs_lo:
            # Straddles road/sidewalk boundary (e.g., low storefront sign): keep non-road part + conservative collar!
            non_rs_part = pm & (~rs)
            if non_rs_part.any():
                kept_part = pm & (non_rs_part | circular_dilate(non_rs_part, collar))
                ocr3_raw |= kept_part
                ocr3_action = "kept_boundary_trimmed_collar"
            else:
                ocr3_action = "dropped_boundary_no_nonroad"
        else:
            ocr3_raw |= pm
            ocr3_action = "kept_nonroad_text"

        poly_log.append({
            "poly_idx": p_idx, "score": round(sc, 4), "area_px": p_area,
            "road_sw_overlap": round(rs_ov, 4), "nav_ui_overlap": round(unav_ov, 4),
            "med_delta_L": round(med_dl, 2), "ocr1_kept": True,
            "ocr2_kept": keep_ocr2, "ocr3_action": ocr3_action,
        })

    ocr2 = (circular_dilate(ocr2_raw, dil_px) & non_u0) if ocr2_raw.any() else np.zeros((h, w), dtype=bool)
    ocr3 = (circular_dilate(ocr3_raw, dil_px) & non_u0) if ocr3_raw.any() else np.zeros((h, w), dtype=bool)

    return {
        "OCR0": ocr0,
        "OCR1": ocr1,
        "OCR2": ocr2,
        "OCR3": ocr3,
        "road_text_handoff": road_text_handoff,
        "poly_log": poly_log,
        "stats": {
            "n_polys_above_thresh": len(above),
            "ocr1_px": int(ocr1.sum()),
            "ocr2_px": int(ocr2.sum()),
            "ocr3_px": int(ocr3.sum()),
            "road_text_handoff_px": int(road_text_handoff.sum()),
            "ocr1_kept_polys": len(poly_log),
            "ocr2_kept_polys": sum(1 for r in poly_log if r["ocr2_kept"]),
            "ocr3_kept_polys": sum(1 for r in poly_log if r["ocr3_action"].startswith(("kept", "physical"))),
        },
    }


# ---------------------------------------------------------------------------
# Experiment H — Scene Eligibility Variants (S0, S1, S2, S3)
# ---------------------------------------------------------------------------


def evaluate_scene_eligibility_variants(
    d0_feasible: bool,
    cond: str,
    d1_margin_in: float,
    s_out: float,
    s_in: float,
    s_cov: float,
    sem_stats: dict[str, float],
    r11_5_rules: dict[str, Any],
    h_cfg: dict[str, Any],
    *,
    sky_max_override: float | None = None,
    caution_margin_override: float | None = None,
) -> dict[str, Any]:
    """Compare S0 (original routing), S1 (D3 orig), S2 (D3+caution), S3 (D3+geometry overhead check).

    Never treats low sky coverage alone as indoor/covered (protects B08 forest & C06 canyon!).
    """
    elig_matrix = r11_5_rules["eligibility_matrix_by_scene_type"]

    # S0: Original pipeline routing
    s0_status = "eligible" if d0_feasible else "ineligible"

    # S1: Exact Round 11.5 D3
    s1_res = classify_scene_eligibility(d1_margin_in, s_out, s_in, s_cov, sem_stats, r11_5_rules)
    s1_scene = s1_res["d3_scene_type"]
    s1_status = s1_res[f"elig_{cond}"]

    sky_frac = float(sem_stats.get("sky_frac", 0.0))
    road_frac = float(sem_stats.get("road_frac", 0.0))
    indoor_ade_frac = float(sem_stats.get("indoor_ade_frac", 0.0))
    overhead_ade_frac = float(sem_stats.get("overhead_ade_frac", 0.0))
    top_overhead_frac = float(sem_stats.get("top_overhead_frac", overhead_ade_frac))
    margin_cov = float(s_out - s_cov)
    margin_in = float(s_out - s_in)

    caut_band = float(caution_margin_override) if caution_margin_override is not None else float(h_cfg["s2_caution_margin_band"])
    sky_caut_min = float(h_cfg["s2_min_sky_for_caution"])
    sky_underpass_max = float(sky_max_override) if sky_max_override is not None else float(h_cfg["s3_sky_frac_underpass_max"])
    strong_cov = float(h_cfg["s3_strong_covered_margin"])
    top_ov_conf = float(h_cfg["s3_top_overhead_confirm_min"])
    top_ov_caut = float(h_cfg["s3_top_overhead_caution_min"])

    # S2: D3 + symmetric uncertainty/caution policy near covered boundary
    if s1_scene == "indoor":
        s2_scene = "indoor"
    elif s1_scene in ("underpass", "tunnel") and margin_cov > -caut_band and sky_frac >= sky_caut_min:
        s2_scene = "partially_covered_outdoor"
    else:
        s2_scene = s1_scene
    s2_status = elig_matrix[s2_scene][cond]

    # S3: D3 + geometry-supported covered-scene verification (tests sky_frac < 0.12 + upper overhead!)
    if s1_scene == "indoor":
        s3_scene = "indoor"
    elif s1_scene in ("underpass", "tunnel", "partially_covered_outdoor"):
        # Confirm genuine overhead enclosure: low visible sky (< 0.12) OR strong covered margin OR heavy top overhead
        has_true_overhead = (
            (sky_frac < sky_underpass_max and (overhead_ade_frac >= 0.05 or margin_cov <= 0.0))
            or (margin_cov <= strong_cov)
            or (top_overhead_frac >= top_ov_conf)
        )
        if has_true_overhead:
            if sky_frac < 0.005 and overhead_ade_frac >= 0.10:
                s3_scene = "tunnel"
            elif road_frac >= 0.10 and (sky_frac < sky_underpass_max or margin_cov <= strong_cov):
                s3_scene = "underpass"
            else:
                s3_scene = "partially_covered_outdoor"
        elif top_overhead_frac >= top_ov_caut and margin_cov < 0.0:
            s3_scene = "partially_covered_outdoor"
        else:
            # Open sky dominates (e.g., distant elevated bridge/overpass) -> open_outdoor!
            s3_scene = "open_outdoor"
    else:
        s3_scene = "open_outdoor"
    s3_status = elig_matrix[s3_scene][cond]

    return {
        "S0_scene": "original_routing",
        "S0_status": s0_status,
        "S1_scene": s1_scene,
        "S1_status": s1_status,
        "S2_scene": s2_scene,
        "S2_status": s2_status,
        "S3_scene": s3_scene,
        "S3_status": s3_status,
        "S3_elig_A": elig_matrix[s3_scene]["A"],
        "S3_elig_B": elig_matrix[s3_scene]["B"],
        "S3_elig_C": elig_matrix[s3_scene]["C"],
        "S3_elig_D": elig_matrix[s3_scene]["D"],
        "margin_in": round(margin_in, 5),
        "margin_cov": round(margin_cov, 5),
        "sky_frac": round(sky_frac, 5),
        "road_frac": round(road_frac, 5),
        "indoor_ade_frac": round(indoor_ade_frac, 5),
        "overhead_ade_frac": round(overhead_ade_frac, 5),
        "top_overhead_frac": round(top_overhead_frac, 5),
    }


# ---------------------------------------------------------------------------
# Experiment I — 15-Layer Provenance, Guard Overlap & Safety Invariants
# ---------------------------------------------------------------------------


def compose_integrated_provenance(
    prov_base: dict[str, Any],
    *,
    p_marking_m4: np.ndarray,
    p_wide_paint: np.ndarray,
    p_faded_paint: np.ndarray,
    p_ui_nav: np.ndarray,
    p_thin: np.ndarray,
    p_text_orig: np.ndarray,
    p_text_ocr: np.ndarray,
    caps_final: np.ndarray,
) -> dict[str, Any]:
    """Track ALL 15 required independent provenance layers + raw/exclusive/pairwise overlaps."""
    p_ui_orig = np.asarray(prov_base["P_UI"], dtype=bool)
    non_u0 = ~p_ui_orig
    p_other_t1 = np.asarray(prov_base["P_other_T1"], dtype=bool) & non_u0
    p_mark_orig = np.asarray(prov_base["P_marking_dilated"], dtype=bool) & non_u0
    p_dense = np.asarray(prov_base["P_dense"], dtype=bool) & non_u0
    p_g3 = np.asarray(prov_base["P_G3"], dtype=bool) & non_u0
    p_other = np.asarray(prov_base["P_non_edit_T23"], dtype=bool) & non_u0

    p_m4 = np.asarray(p_marking_m4, dtype=bool) & non_u0
    p_wide = np.asarray(p_wide_paint, dtype=bool) & non_u0
    p_faded = np.asarray(p_faded_paint, dtype=bool) & non_u0
    p_unav = np.asarray(p_ui_nav, dtype=bool) & non_u0
    p_th = np.asarray(p_thin, dtype=bool) & non_u0
    p_txt0 = np.asarray(p_text_orig, dtype=bool) & non_u0
    p_ocr = np.asarray(p_text_ocr, dtype=bool) & non_u0

    p_final = (np.asarray(caps_final, dtype=np.uint8) == KEEP)
    # Explicit Stage 1 + Post-XAI deterministic guard union (everything protected outside XAI)
    s1_and_guards = p_ui_orig | p_unav | p_other_t1 | p_m4 | p_wide | p_faded | p_th | p_txt0 | p_ocr | p_dense | p_g3 | p_other
    # P_XAI = pixels locked KEEP solely by Stage 2 XAI (or unsegmented non-editable fallback outside explicit masks)
    p_xai = p_final & (~s1_and_guards)

    layers = {
        "P_UI_original": p_ui_orig,
        "P_UI_navigation": p_unav,
        "P_other_T1": p_other_t1,
        "P_marking_original": p_mark_orig,
        "P_marking_M4": p_m4,
        "P_wide_paint": p_wide,
        "P_faded_paint": p_faded,
        "P_thin": p_th,
        "P_text_original": p_txt0,
        "P_text_OCR": p_ocr,
        "P_dense": p_dense,
        "P_XAI": p_xai,
        "P_G3": p_g3,
        "P_other": p_other,
        "P_final": p_final,
    }

    # Active guard modules for pairwise & multi-way overlap
    guard_keys = (
        "P_marking_M4", "P_wide_paint", "P_faded_paint",
        "P_UI_navigation", "P_thin", "P_text_OCR",
        "P_other_T1", "P_G3",
    )
    stack_cnt = np.zeros(p_ui_orig.shape, dtype=np.uint8)
    for k in guard_keys:
        stack_cnt += layers[k].astype(np.uint8)

    raw_px = {k: int(m.sum()) for k, m in layers.items()}
    excl_px = {}
    for k in guard_keys:
        excl_px[k] = int((layers[k] & (stack_cnt == 1) & (~p_ui_orig) & (~p_dense) & (~p_other)).sum())

    pairwise = {}
    for i, ka in enumerate(guard_keys):
        for kb in guard_keys[i + 1 :]:
            pairwise[f"{ka}__x__{kb}"] = int((layers[ka] & layers[kb]).sum())

    multiway = {
        "covered_by_1_guard_px": int((stack_cnt == 1).sum()),
        "covered_by_2_guards_px": int((stack_cnt == 2).sum()),
        "covered_by_3plus_guards_px": int((stack_cnt >= 3).sum()),
    }

    return {
        "layers": layers,
        "raw_px": raw_px,
        "exclusive_px": excl_px,
        "pairwise_overlap_px": pairwise,
        "multiway_overlap": multiway,
    }


def compute_three_denominator_metrics(
    caps: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
) -> dict[str, float]:
    """Section E3: Report K/L/R/E on Omega\\U0 (historical), Omega\\U1 (extended), and Omega (full)."""
    c = np.asarray(caps, dtype=np.uint8)
    m_u0 = ~np.asarray(u0, dtype=bool)
    m_u1 = ~np.asarray(u1, dtype=bool)
    m_all = np.ones_like(m_u0, dtype=bool)
    out: dict[str, float] = {}
    for prefix, dom in (("u0", m_u0), ("u1", m_u1), ("full", m_all)):
        den = float(max(int(dom.sum()), 1))
        out[f"denom_{prefix}_px"] = int(dom.sum())
        out[f"K_{prefix}_frac"] = float(((c == KEEP) & dom).sum()) / den
        out[f"L_{prefix}_frac"] = float(((c == CAP_LIGHT) & dom).sum()) / den
        out[f"R_{prefix}_frac"] = float(((c == INPAINT) & dom).sum()) / den
        out[f"E_{prefix}_frac"] = float(((c != KEEP) & dom).sum()) / den
    return out


def verify_r11_7_safety_invariants(
    caps_i0: np.ndarray,
    caps_v: np.ndarray,
    prov_base: dict[str, Any],
    u0: np.ndarray,
    u1: np.ndarray,
) -> dict[str, Any]:
    """Section 15.1 Immutable safety verification."""
    c0 = np.asarray(caps_i0, dtype=np.uint8)
    cv = np.asarray(caps_v, dtype=np.uint8)
    ui_loss = int(((c0 != cv) & np.asarray(u0, dtype=bool)).sum())
    u0_subset_u1 = bool(np.array_equal(np.asarray(u0, dtype=bool) & np.asarray(u1, dtype=bool), np.asarray(u0, dtype=bool)))
    other_t1_loss = int((np.asarray(prov_base["P_other_T1"], dtype=bool) & (cv != KEEP)).sum())
    imm_loss = int((np.asarray(prov_base["P_immutable"], dtype=bool) & (cv != KEEP)).sum())
    return {
        "u0_loss_px": ui_loss,
        "u0_subset_u1": u0_subset_u1,
        "other_t1_loss_px": other_t1_loss,
        "immutable_release_px": imm_loss,
        "all_immutable_pass": bool(ui_loss == 0 and u0_subset_u1 and other_t1_loss == 0 and imm_loss == 0),
    }


# ---------------------------------------------------------------------------
# Experiment J — Stage 2 XAI Region Correspondence & Stability Diagnostics
# ---------------------------------------------------------------------------


def _control_offsets_sha256(offsets: list[tuple[int, int]]) -> str:
    payload = json.dumps([[int(dx), int(dy)] for dx, dy in offsets], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def analyze_stage2_region_correspondence(
    sid: str,
    variant: str,
    cond: str,
    fused_i0: dict[str, Any],
    res_i0: dict[str, Any],
    offs_i0: dict[int, dict[str, Any]],
    fused_v: dict[str, Any],
    res_v: dict[str, Any],
    offs_v: dict[int, dict[str, Any]],
    tau_keep: float = 1.0,
    tau_light: float = 0.5,
) -> dict[str, list[dict[str, Any]]]:
    """Match every Stage 2 region between I0 and `variant` and log exact score/margin/control/merge-split deltas."""
    rows0, masks0 = fused_i0["s2_rows"], fused_i0["s2_masks"]
    rows1, masks1 = fused_v["s2_rows"], fused_v["s2_masks"]

    def _extract_s2_info(res: dict[str, Any], rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        if "scored_rows_cons" in res:
            for i_r, rec in enumerate(res["scored_rows_cons"]):
                u_raw = rec.get("B3", {}).get("u")
                u_val = float(u_raw) if u_raw is not None else float("nan")
                perm = str(rec.get("permissions", {}).get(cond, {}).get("B3", "keep"))
                out[i_r] = {"u": u_val, "perm": perm}
        elif "region_records" in res:
            for rec in res["region_records"]:
                out[int(rec["ridx"])] = {"u": float(rec.get("u", float("nan"))), "perm": str(rec.get("perm", "keep"))}
        else:
            scores_arr = res.get("scores", res.get("u_scores"))
            for i_r, _ in enumerate(rows):
                u_val = float(scores_arr[i_r]) if (scores_arr is not None and i_r < len(scores_arr)) else float("nan")
                out[i_r] = {"u": u_val, "perm": None}
        return out

    info0 = _extract_s2_info(res_i0, rows0)
    info1 = _extract_s2_info(res_v, rows1)
    caps0_map = res_i0["caps_b3_cons"]
    caps1_map = res_v["caps_b3_cons"]

    def _dominant_cap(cap_map: np.ndarray, m: np.ndarray) -> str:
        if not m.any():
            return "KEEP"
        vals = cap_map[m]
        c = np.bincount(vals, minlength=3)
        dom = int(np.argmax(c))
        return "KEEP" if dom == KEEP else ("LIGHT" if dom == CAP_LIGHT else "INPAINT")

    shas0 = [mask_sha256(m) for m in masks0]
    shas1 = [mask_sha256(m) for m in masks1]
    areas0 = [int(m.sum()) for m in masks0]
    areas1 = [int(m.sum()) for m in masks1]

    # Compute overlap matrix O[i, j] for same-shape masks
    ov_mat = np.zeros((len(masks0), len(masks1)), dtype=np.int64)
    for i, m0 in enumerate(masks0):
        if areas0[i] == 0:
            continue
        for j, m1 in enumerate(masks1):
            if areas1[j] == 0:
                continue
            if str(rows0[i]["semantic_label"]) != str(rows1[j]["semantic_label"]):
                continue
            ov_mat[i, j] = int(np.count_nonzero(m0 & m1))

    # Determine merge/split status for each new region j
    corr_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    ctrl_rows: list[dict[str, Any]] = []
    ms_rows: list[dict[str, Any]] = []
    high_sens_rows: list[dict[str, Any]] = []

    for j, (r1, m1) in enumerate(zip(rows1, masks1, strict=True)):
        a1 = areas1[j]
        if a1 == 0:
            continue
        ov_col = ov_mat[:, j]
        nz_i = [int(i) for i in np.nonzero(ov_col)[0] if ov_col[i] >= max(10, int(0.05 * min(areas0[i], a1)))]
        best_i = int(np.argmax(ov_col)) if (len(masks0) > 0 and ov_col.max() > 0) else -1
        best_ov = int(ov_col[best_i]) if best_i >= 0 else 0
        iou = float(best_ov) / float(max(areas0[best_i] + a1 - best_ov, 1)) if best_i >= 0 else 0.0

        # Check how many new regions best_i overlaps strongly with (split detection)
        n_split = 0
        if best_i >= 0:
            n_split = sum(1 for k in range(len(masks1)) if ov_mat[best_i, k] >= max(10, int(0.05 * min(areas0[best_i], areas1[k]))))

        if best_i < 0:
            ms_status = "appeared"
        elif shas0[best_i] == shas1[j]:
            ms_status = "identical"
        elif len(nz_i) > 1 and n_split > 1:
            ms_status = "merge_and_split"
        elif len(nz_i) > 1:
            ms_status = "merged"
        elif n_split > 1:
            ms_status = "split"
        else:
            ms_status = "1to1_geometry_change"

        u0 = float(info0[best_i]["u"]) if best_i >= 0 else float("nan")
        u1 = float(info1[j]["u"])
        du = (u1 - u0) if (math.isfinite(u0) and math.isfinite(u1)) else float("nan")
        # Margin to closest decision threshold (tau_keep for road/sky L/R vs KEEP)
        m_tau0 = (u0 - tau_keep) if math.isfinite(u0) else float("nan")
        m_tau1 = (u1 - tau_keep) if math.isfinite(u1) else float("nan")
        cap0 = _dominant_cap(caps0_map, masks0[best_i]) if best_i >= 0 else "NONE"
        cap1 = _dominant_cap(caps1_map, m1)
        flipped = (best_i >= 0) and (cap0 != cap1)

        o0 = offs_i0.get(best_i, {}) if best_i >= 0 else {}
        o1 = offs_v.get(j, {})
        c_sha0 = _control_offsets_sha256(o0.get("offsets", [])) if o0 else ""
        c_sha1 = _control_offsets_sha256(o1.get("offsets", [])) if o1 else ""
        ctrl_changed = bool(c_sha0 != c_sha1)

        rid0 = str(rows0[best_i]["region_id"]) if best_i >= 0 else ""
        rid1 = str(r1["region_id"])
        sem = str(r1["semantic_label"])

        rec_c = {
            "sample_id": sid, "variant": variant, "orig_region_id": rid0, "new_region_id": rid1,
            "semantic_label": sem, "orig_too_small": bool(rows0[best_i]["too_small"]) if best_i >= 0 else False,
            "new_too_small": bool(r1["too_small"]),
            "orig_area_px": areas0[best_i] if best_i >= 0 else 0, "new_area_px": a1,
            "area_delta_px": a1 - (areas0[best_i] if best_i >= 0 else 0),
            "orig_mask_sha256": shas0[best_i][:16] if best_i >= 0 else "", "new_mask_sha256": shas1[j][:16],
            "overlap_px": best_ov, "iou": round(iou, 5), "merge_split_status": ms_status,
            "n_orig_parents": len(nz_i), "n_new_children": n_split,
            "orig_cap": cap0, "new_cap": cap1, "permission_flipped": flipped,
        }
        corr_rows.append(rec_c)

        if best_i >= 0 and (shas0[best_i] != shas1[j] or flipped):
            score_rows.append({
                "sample_id": sid, "variant": variant, "orig_region_id": rid0, "new_region_id": rid1,
                "semantic_label": sem, "iou": round(iou, 5), "merge_split_status": ms_status,
                "orig_u": round(u0, 5) if math.isfinite(u0) else "",
                "new_u": round(u1, 5) if math.isfinite(u1) else "",
                "delta_u": round(du, 5) if math.isfinite(du) else "",
                "orig_margin_tau_keep": round(m_tau0, 5) if math.isfinite(m_tau0) else "",
                "new_margin_tau_keep": round(m_tau1, 5) if math.isfinite(m_tau1) else "",
                "orig_cap": cap0, "new_cap": cap1, "permission_flipped": flipped,
                "control_realization_changed": ctrl_changed, "pixels_affected": a1,
            })
            ctrl_rows.append({
                "sample_id": sid, "variant": variant, "orig_region_id": rid0, "new_region_id": rid1,
                "semantic_label": sem, "orig_mask_sha16": shas0[best_i][:16], "new_mask_sha16": shas1[j][:16],
                "orig_n_controls": len(o0.get("offsets", [])), "new_n_controls": len(o1.get("offsets", [])),
                "orig_ctrl_sha16": c_sha0, "new_ctrl_sha16": c_sha1,
                "control_realization_changed": ctrl_changed,
            })
            if ms_status not in ("identical", "1to1_geometry_change"):
                ms_rows.append(rec_c)

            crossed_keep = math.isfinite(m_tau0) and math.isfinite(m_tau1) and ((m_tau0 < 0 <= m_tau1) or (m_tau1 < 0 <= m_tau0))
            if crossed_keep or flipped:
                cross_rows.append({
                    "sample_id": sid, "variant": variant, "orig_region_id": rid0, "new_region_id": rid1,
                    "semantic_label": sem, "iou": round(iou, 5), "merge_split_status": ms_status,
                    "orig_u": round(u0, 5) if math.isfinite(u0) else "",
                    "new_u": round(u1, 5) if math.isfinite(u1) else "",
                    "delta_u": round(du, 5) if math.isfinite(du) else "",
                    "orig_cap": cap0, "new_cap": cap1,
                    "crossed_tau_keep": crossed_keep, "control_realization_changed": ctrl_changed,
                    "pixels_affected": a1,
                })

            # High-sensitivity region: high IoU (>=0.75) with permission flip OR large |delta_u| >= 0.08 OR huge area flip
            if (iou >= 0.75 and flipped) or (math.isfinite(du) and abs(du) >= 0.08) or (flipped and a1 >= 25000):
                high_sens_rows.append({
                    "sample_id": sid, "variant": variant, "orig_region_id": rid0, "new_region_id": rid1,
                    "semantic_label": sem, "iou": round(iou, 5), "merge_split_status": ms_status,
                    "orig_area_px": areas0[best_i], "new_area_px": a1,
                    "orig_u": round(u0, 5) if math.isfinite(u0) else "",
                    "new_u": round(u1, 5) if math.isfinite(u1) else "",
                    "delta_u": round(du, 5) if math.isfinite(du) else "",
                    "orig_cap": cap0, "new_cap": cap1, "permission_flipped": flipped,
                    "control_realization_changed": ctrl_changed,
                    "sensitivity_flag": (
                        "high_iou_permission_flip" if (iou >= 0.75 and flipped)
                        else ("large_area_flip" if (flipped and a1 >= 25000) else "large_score_delta")
                    ),
                })

    return {
        "correspondence": corr_rows,
        "score_delta": score_rows,
        "threshold_crossings": cross_rows,
        "control_provenance": ctrl_rows,
        "merge_split": ms_rows,
        "high_sensitivity": high_sens_rows,
    }


# ---------------------------------------------------------------------------
# Section 16 — Independent Blinded Audit Sampler (>=800 NEW Unique Points!)
# ---------------------------------------------------------------------------


def sample_r11_7_blinded_audit_points(
    sid: str,
    is_focus_slot: bool,
    road_sidewalk: np.ndarray,
    sky_support: np.ndarray,
    u0: np.ndarray,
    u_nav: np.ndarray,
    m4_dil: np.ndarray,
    wide_paint: np.ndarray,
    faded_paint: np.ndarray,
    thin_b0: np.ndarray,
    ocr1: np.ndarray,
    ocr3: np.ndarray,
    caps_by_v: dict[str, np.ndarray],
    hist_coords: set[tuple[int, int]],
    root_seed: int,
    seed_stream: str,
) -> list[dict[str, Any]]:
    """Sample NEW unique points (strictly disjoint from Round 11.6 836 historical points!).

    Cleanly separates:
      - Set A (`probability_stratified`): disjoint strata covering road/sidewalk & non-UI image with
        exact Horvitz-Thompson inclusion probabilities (13 pts/slot = 520 pts total across 40 slots;
        designed to reduce extreme single-point weight concentration!).
      - Set B (`targeted_failure`): high-risk diagnostic strata (wide/low-sat/faded paint, nav UI vs
        road markings, Thin-B0, OCR1 vs OCR3, I4 vs I4-P disagreement, indirect Stage 2 transitions;
        denser on the 10 focus slots -> ~320+ pts total -> >= 840 NEW unique points total!).
    """
    h, w = u0.shape
    non_u0 = ~np.asarray(u0, dtype=bool)
    rs = np.asarray(road_sidewalk, dtype=bool) & non_u0
    excl_hist = np.ones((h, w), dtype=bool)
    for hx, hy in hist_coords:
        if 0 <= hy < h and 0 <= hx < w:
            excl_hist[hy, hx] = False
    avail = non_u0 & excl_hist

    c_i0 = caps_by_v["I0"]
    c_i1 = caps_by_v["I1"]
    c_i2 = caps_by_v["I2"]
    c_i4 = caps_by_v["I4"]
    c_i5 = caps_by_v["I5"]
    c_i4p = caps_by_v["I4-P"]

    seed_b = hashlib.sha256(f"{root_seed}|{seed_stream}|{sid}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_b[:8], "little"))

    used: set[tuple[int, int]] = set(hist_coords)
    out: list[dict[str, Any]] = []

    def _draw_from_mask(mask: np.ndarray, quota: int, audit_set: str, stratum: str) -> None:
        m_valid = np.asarray(mask, dtype=bool) & avail
        area = int(m_valid.sum())
        if area == 0 or quota <= 0:
            return
        ys, xs = np.nonzero(m_valid)
        # Filter out already-used coordinates in this call
        order = rng.permutation(len(xs))
        picked: list[tuple[int, int]] = []
        for idx in order:
            xy = (int(xs[idx]), int(ys[idx]))
            if xy in used:
                continue
            used.add(xy)
            picked.append(xy)
            if len(picked) >= quota:
                break
        n_d = len(picked)
        if n_d == 0:
            return
        prob = float(n_d) / float(area)
        wt = float(area) / float(n_d)
        for px, py in picked:
            out.append({
                "sample_id": sid,
                "audit_set": audit_set,
                "stratum": stratum,
                "x": px,
                "y": py,
                "stratum_area_px": area,
                "stratum_n_drawn": n_d,
                "sampling_prob": prob if audit_set == "probability_stratified" else "",
                "point_pixel_weight": wt if audit_set == "probability_stratified" else 1.0,
            })

    # === SET A: Probability-Based Stratified Audit (disjoint partition of road + non-road!) ===
    # 5 disjoint strata per slot -> exact HT inclusion probabilities, 13 pts/slot = 520 pts!
    sA1 = avail & rs & (m4_dil | wide_paint | faded_paint)
    sA2 = avail & rs & (~sA1) & (c_i0 == KEEP) & (c_i2 != KEEP)  # released road region
    sA3 = avail & rs & (~sA1) & (~sA2)                            # remaining road/sidewalk background
    sA4 = avail & (~rs) & (thin_b0 | ocr3 | u_nav)                # non-road active guards
    sA5 = avail & (~rs) & (~sA4)                                  # remaining non-road image
    for sname, smask, q in (
        ("A1_road_paint_protected", sA1, 3),
        ("A2_road_released_vs_I0", sA2, 3),
        ("A3_road_other_background", sA3, 3),
        ("A4_nonroad_new_guards", sA4, 2),
        ("A5_nonroad_background", sA5, 2),
    ):
        _draw_from_mask(smask, q, "probability_stratified", sname)

    # === SET B: Targeted Failure Audit (denser on 10 focus slots!) ===
    mult = 2 if is_focus_slot else 1
    b_wide = avail & (wide_paint & (~m4_dil))
    b_faded = avail & (faded_paint & (~m4_dil))
    b_ui = avail & u_nav
    b_thin = avail & thin_b0
    b_ocr = avail & (ocr1 | ocr3)
    b_disagree = avail & ((c_i4 != c_i4p) | (c_i1 != c_i2) | (c_i4 != c_i5))
    b_indirect = avail & (c_i0 != c_i1) & (~(m4_dil ^ (c_i0 == KEEP)))

    for sname, smask, q in (
        ("B1_wide_or_lowsat_paint_new", b_wide, 2 * mult),
        ("B2_faded_or_distant_paint_new", b_faded, 2 * mult),
        ("B3_navigation_ui_pred", b_ui, 2 * mult),
        ("B4_thin_b0_pred", b_thin, 1 * mult),
        ("B5_ocr_pred_or_diff", b_ocr, 1 * mult),
        ("B6_variant_disagreement", b_disagree, 2 * mult),
        ("B7_indirect_stage2_shift", b_indirect, 2 * mult),
    ):
        _draw_from_mask(smask, q, "targeted_failure", sname)

    for idx, rec in enumerate(out, start=1):
        rec["point_index"] = idx
    return out
