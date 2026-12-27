"""Experimental Phase 5 Round 11.2 — Hybrid Semantic Segmentation & Geographic Evidence Re-evaluation.

Implements strictly isolated, deterministic experimental modules for:
  - E0: Geometric UI Guard (`U_extra`, `U_guard = U0 | U_extra`) without per-slot hardcoding.
  - H1: Deterministic compound-label normalization (strictest-wins; zero T1/safety demotion).
  - H2: Road-marking refinement separated into H2a (untrimmed T1 unknown:road bulk separation,
        never auto-demoting T1 to editable road) and H2b (r_geo-scaled polka-dot suppression
        with geometry/contrast/continuity rescue and uncertain candidate-only protection).
  - H4-H6: Official query-based dense semantic score aggregation (`S_c = sum_q P_q(c) * M_q(p)`),
           taxonomy-preserving denominator normalization, confidence/margin/entropy diagnostics,
           strictest-wins fusion (`M_add`, `M_guard`), and coverage-matched calibration utilities.
  - Statistics: Source-level paired bootstrap CI (10,000 resamples), paired permutation test,
                Holm-Bonferroni correction, effect size, win/tie/loss, and LOSO sensitivity.
  - Blinded Visual Audit: Deterministic stratified sampling across newly opened, newly protected,
                          H4/H5/H6 disagreement, and road-marking/geo-sensitive regions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    label as nd_label,
    maximum_filter,
    minimum_filter,
)

from geocera.evidence.regions import EDITABLE, LIGHT, PRIOR_ORDER, ROADS, SKY, scoring_regions
from geocera.experimental.round11_0 import geo_feather_radius, holm_bonferroni, source_level_summary
from geocera.experimental.round11_1 import classify_stage1_phrase
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.models.segmentation import MARKING_CANDIDATES, box_mask
from geocera.randomness import child_seed

R11_2_ALGORITHM_VERSION = "round11-2-v1"

GEOCERA_DENSE_BUCKETS = (
    "sky",
    "road",
    "sidewalk",
    "building",
    "house",
    "tree",
    "vegetation",
    "protected",
    "semantic_keep",
    "unknown_keep",
)
GEOCERA_EDITABLE_BUCKETS = frozenset({"sky", "road", "sidewalk", "building", "house", "tree", "vegetation"})


def load_round11_2_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _disk_struct(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= (r * r)


def mask_sha256(mask: np.ndarray) -> str:
    m = np.ascontiguousarray(mask, dtype=bool)
    return hashlib.sha256(np.packbits(m).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# E0 — General Geometric UI Guard (U0, U_extra, U_guard)
# ---------------------------------------------------------------------------


def build_ui_guard(ui_u0: np.ndarray, e0_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build U_extra and U_guard = U0 | U_extra using the locked geometric profile for (W, H).

    Never hardcodes slot IDs or countries; if no extra profile exists for a shape, U_extra is empty.
    """
    u0 = np.asarray(ui_u0, dtype=bool)
    h, w = u0.shape
    profile = e0_cfg.get(f"{w}x{h}")
    u_extra_raw = np.zeros((h, w), dtype=bool)
    parts: dict[str, int] = {}

    if profile is not None:
        yy, xx = np.ogrid[:h, :w]
        for cap in profile.get("extra_capsules", []):
            x0, x1 = float(cap["x0"]), float(cap["x1"])
            yc, rad = float(cap["y"]), float(cap["radius"])
            dx = (xx + 0.5) - np.clip(xx + 0.5, x0, x1)
            dy = (yy + 0.5) - yc
            m = (dx * dx + dy * dy) <= (rad * rad)
            u_extra_raw |= m
            parts[str(cap["name"])] = int((m & (~u0)).sum())
        for rect in profile.get("extra_rects", []):
            x0, y0, x1, y1 = [int(v) for v in rect["xyxy"]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            m = np.zeros((h, w), dtype=bool)
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = True
            u_extra_raw |= m
            parts[str(rect["name"])] = int((m & (~u0)).sum())

    u_extra = u_extra_raw & (~u0)
    u_guard = u0 | u_extra
    return {
        "u0": u0,
        "u_extra": u_extra,
        "u_guard": u_guard,
        "u0_px": int(u0.sum()),
        "u_extra_px": int(u_extra.sum()),
        "u_guard_px": int(u_guard.sum()),
        "parts_px": parts,
    }


# ---------------------------------------------------------------------------
# H1 — Deterministic Compound-Label Correction
# ---------------------------------------------------------------------------


def apply_h1_compound_correction(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    h1_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically normalize compatible T2/T3 compound unknown labels (strictest-wins).

    Preserves original masks, boxes, detector scores, region_ids, and records provenance.
    NEVER demotes T1, person/vehicle, semantic_keep, or conflicting compounds to editable.
    """
    new_rows: list[dict[str, Any]] = []
    remapped_events: list[dict[str, Any]] = []
    remapped_union = np.zeros(s1_masks.shape[1:], dtype=bool)

    for i, row in enumerate(s1_rows):
        tier = str(row["tier"])
        lbl = str(row["semantic_label"])
        pinfo = classify_stage1_phrase(tier, lbl, h1_cfg)
        updated = dict(row)
        updated["original_semantic_label"] = lbl
        if pinfo["s2_recovers_editable"] and tier in {"T2", "T3"}:
            new_lbl = str(pinfo["s2_remapped_label"])
            updated["semantic_label"] = new_lbl
            updated["h1_remapped"] = True
            updated["h1_rule"] = pinfo["phrase_kind"]
            m = np.asarray(s1_masks[i], dtype=bool)
            remapped_union |= m
            remapped_events.append({
                "region_id": str(row["region_id"]),
                "tier": tier,
                "original_label": lbl,
                "new_label": new_lbl,
                "mask_px": int(m.sum()),
                "rule": pinfo["phrase_kind"],
            })
        else:
            updated["h1_remapped"] = False
            updated["h1_rule"] = "unchanged"
        new_rows.append(updated)

    return {
        "rows": new_rows,
        "masks": s1_masks.copy(),
        "remapped_events": remapped_events,
        "remapped_union": remapped_union,
        "n_remapped": len(remapped_events),
        "remapped_px": int(remapped_union.sum()),
    }


# ---------------------------------------------------------------------------
# H2 — Experimental Road-Marking Refinement (H2a + H2b)
# ---------------------------------------------------------------------------


def _local_paint_fields(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact filter_road_marking local contrast & white/yellow paint mask inside bbox."""
    y0, y1, x0, x1 = bbox
    patch = rgb[y0:y1, x0:x1].astype(np.int16)
    red, green, blue = np.moveaxis(patch, -1, 0)
    bright = (red + 2 * green + blue) // 4
    background = maximum_filter(minimum_filter(bright, size=9), size=9)
    contrast = (bright - background).astype(np.float32)
    white = (patch.min(axis=2) >= 115) & (patch.max(axis=2) - patch.min(axis=2) <= 60)
    yellow = (red >= 115) & (green >= 90) & (green - blue >= 18)
    paint = (contrast >= 18.0) & (white | yellow)
    return contrast, paint


def _hsv_median_saturation(rgb: np.ndarray, mask: np.ndarray) -> float:
    px = rgb[mask].astype(np.float32) / 255.0
    if px.size == 0:
        return 1.0
    cmax = px.max(axis=1)
    cmin = px.min(axis=1)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    return float(np.median(sat))


def _filter_marking_components_h2b(
    mask: np.ndarray,
    rgb: np.ndarray,
    r_geo: int,
    h2b_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Distinguish real road paint markings from gravel/cobblestone/asphalt polka-dot speckles.

    Uses r_geo-scaled area, eigenvalue elongation, orientation, local contrast, width consistency,
    distance to confident anchors, and collinear chain alignment. Uncertain medium blobs remain
    STRICTLY PROTECTED in T1 and are only recorded in `candidate_only_mask`.
    """
    h, w = mask.shape
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        empty = np.zeros((h, w), dtype=bool)
        return {
            "retained_mask": empty,
            "suppressed_mask": empty,
            "candidate_only_mask": empty,
            "n_cc_in": 0,
            "n_cc_retained": 0,
            "n_cc_suppressed": 0,
            "n_cc_candidate_only": 0,
            "n_cc_anchors": 0,
        }

    ys, xs = np.nonzero(m)
    y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
    contrast_sub, _ = _local_paint_fields(rgb, (y0, y1, x0, x1))

    m_sub = m[y0:y1, x0:x1]
    # 8-connectivity for connected paint strokes
    cc_lbl, n_cc = nd_label(m_sub, structure=np.ones((3, 3), dtype=np.int8))
    if n_cc == 0:
        empty = np.zeros((h, w), dtype=bool)
        return {
            "retained_mask": empty, "suppressed_mask": empty, "candidate_only_mask": empty,
            "n_cc_in": 0, "n_cc_retained": 0, "n_cc_suppressed": 0, "n_cc_candidate_only": 0, "n_cc_anchors": 0,
        }

    r = float(r_geo)
    r2 = r * r

    # Vectorized per-component feature extraction via flat index sorting (fast even for 4,500 CCs!)
    flat_lbl = cc_lbl.ravel()
    nz_idx = np.flatnonzero(flat_lbl > 0)
    nz_lbl = flat_lbl[nz_idx]
    order = np.argsort(nz_lbl, kind="mergesort")
    nz_idx = nz_idx[order]
    nz_lbl = nz_lbl[order]
    counts = np.bincount(nz_lbl, minlength=n_cc + 1)
    starts = np.cumsum(counts)
    sub_w = x1 - x0
    nz_y = (nz_idx // sub_w).astype(np.float64)
    nz_x = (nz_idx % sub_w).astype(np.float64)
    nz_c = contrast_sub.ravel()[nz_idx].astype(np.float64)

    feats: list[dict[str, Any]] = []
    anchor_ids: set[int] = set()

    for cid in range(1, n_cc + 1):
        s0, s1 = int(starts[cid - 1]), int(starts[cid])
        area = s1 - s0
        if area == 0:
            continue
        cy = float(nz_y[s0:s1].mean())
        cx = float(nz_x[s0:s1].mean())
        mean_c = float(nz_c[s0:s1].mean())
        if area >= 3:
            dy = nz_y[s0:s1] - cy
            dx = nz_x[s0:s1] - cx
            c_yy = float((dy * dy).mean()) + 1.0 / 12.0
            c_xx = float((dx * dx).mean()) + 1.0 / 12.0
            c_xy = float((dx * dy).mean())
            tr = c_xx + c_yy
            det = max(0.0, c_xx * c_yy - c_xy * c_xy)
            disc = math.sqrt(max(0.0, (tr * 0.5) ** 2 - det))
            lam1 = max(1e-4, tr * 0.5 + disc)
            lam2 = max(1e-4, tr * 0.5 - disc)
            elong = math.sqrt(lam1 / lam2)
            major_len = 4.0 * math.sqrt(lam1)
            angle = 0.5 * math.atan2(2.0 * c_xy, c_xx - c_yy)  # radians in [-pi/2, pi/2]
        else:
            elong = 1.0
            major_len = float(area)
            angle = 0.0

        is_anchor = (
            (area >= float(h2b_cfg["anchor_macro_area_r2"]) * r2 and mean_c >= float(h2b_cfg["anchor_macro_min_contrast"]))
            or (
                elong >= float(h2b_cfg["anchor_elong_min"])
                and major_len >= float(h2b_cfg["anchor_elong_len_r"]) * r
                and area >= float(h2b_cfg["anchor_elong_area_r2"]) * r2
                and mean_c >= float(h2b_cfg["anchor_elong_min_contrast"])
            )
            or (area >= float(h2b_cfg["anchor_bright_small_area_r2"]) * r2 and mean_c >= float(h2b_cfg["anchor_bright_small_min_contrast"]))
        )
        if is_anchor:
            anchor_ids.add(cid)
        feats.append({
            "cid": cid, "area": area, "cx": cx, "cy": cy,
            "mean_c": mean_c, "elong": elong, "major_len": major_len,
            "angle": angle, "is_anchor": is_anchor,
        })

    # Distance to confident anchor mask
    anchor_sub = np.isin(cc_lbl, list(anchor_ids)) if anchor_ids else np.zeros_like(m_sub)
    if anchor_sub.any():
        dist_to_anchor = distance_transform_edt(~anchor_sub)
    else:
        dist_to_anchor = np.full(m_sub.shape, 1e6, dtype=np.float32)

    rescue_dist = float(h2b_cfg["rescue_anchor_dist_r"]) * r
    chain_rad = float(h2b_cfg["rescue_chain_radius_r"]) * r
    chain_min_nb = int(h2b_cfg["rescue_chain_min_neighbors"])
    chain_max_ang = math.radians(float(h2b_cfg["rescue_chain_max_angle_deg"]))

    # Precompute centroid arrays for collinear chain check among elongated non-anchor strokes
    el_feats = [f for f in feats if f["elong"] >= 1.8 and f["area"] >= 4]
    el_cids = [f["cid"] for f in el_feats]
    el_xy = np.array([[f["cx"], f["cy"]] for f in el_feats], dtype=np.float64) if el_feats else np.empty((0, 2))
    el_ang = np.array([f["angle"] for f in el_feats], dtype=np.float64) if el_feats else np.empty((0,))
    chain_rescued: set[int] = set()
    if len(el_feats) >= chain_min_nb + 1:
        for i_e, f in enumerate(el_feats):
            dvec = el_xy - el_xy[i_e]
            dists = np.hypot(dvec[:, 0], dvec[:, 1])
            cand = np.where((dists > 1e-3) & (dists <= chain_rad))[0]
            if len(cand) < chain_min_nb:
                continue
            # Check orientation consistency with both neighbor's own angle and connecting vector!
            line_ang = np.arctan2(dvec[cand, 1], dvec[cand, 0])
            ang_diff_1 = np.abs(np.arctan2(np.sin(2.0 * (el_ang[cand] - f["angle"])), np.cos(2.0 * (el_ang[cand] - f["angle"])))) * 0.5
            ang_diff_2 = np.abs(np.arctan2(np.sin(2.0 * (line_ang - f["angle"])), np.cos(2.0 * (line_ang - f["angle"])))) * 0.5
            aligned = int(np.count_nonzero((ang_diff_1 <= chain_max_ang) & (ang_diff_2 <= chain_max_ang)))
            if aligned >= chain_min_nb:
                chain_rescued.add(f["cid"])

    sup_max_area = float(h2b_cfg["suppress_speckle_max_area_r2"]) * r2
    sup_max_elong = float(h2b_cfg["suppress_speckle_max_elong"])
    sup_max_c = float(h2b_cfg["suppress_speckle_max_contrast"])

    retained_ids: list[int] = []
    suppressed_ids: list[int] = []
    candidate_ids: list[int] = []

    for f in feats:
        cid = f["cid"]
        iy = min(m_sub.shape[0] - 1, max(0, int(round(f["cy"]))))
        ix = min(m_sub.shape[1] - 1, max(0, int(round(f["cx"]))))
        near_anchor = float(dist_to_anchor[iy, ix]) <= rescue_dist
        if f["is_anchor"] or near_anchor or (cid in chain_rescued):
            retained_ids.append(cid)
        elif f["area"] < sup_max_area and f["elong"] < sup_max_elong and f["mean_c"] < sup_max_c:
            suppressed_ids.append(cid)
        else:
            # Uncertain medium component: keep strictly protected in T1 AND mark as candidate-only!
            retained_ids.append(cid)
            candidate_ids.append(cid)

    ret_sub = np.isin(cc_lbl, retained_ids) if retained_ids else np.zeros_like(m_sub)
    sup_sub = np.isin(cc_lbl, suppressed_ids) if suppressed_ids else np.zeros_like(m_sub)
    cand_sub = np.isin(cc_lbl, candidate_ids) if candidate_ids else np.zeros_like(m_sub)

    retained_full = np.zeros((h, w), dtype=bool)
    suppressed_full = np.zeros((h, w), dtype=bool)
    candidate_full = np.zeros((h, w), dtype=bool)
    retained_full[y0:y1, x0:x1] = ret_sub
    suppressed_full[y0:y1, x0:x1] = sup_sub
    candidate_full[y0:y1, x0:x1] = cand_sub

    return {
        "retained_mask": retained_full,
        "suppressed_mask": suppressed_full,
        "candidate_only_mask": candidate_full,
        "n_cc_in": int(n_cc),
        "n_cc_retained": len(retained_ids),
        "n_cc_suppressed": len(suppressed_ids),
        "n_cc_candidate_only": len(candidate_ids),
        "n_cc_anchors": len(anchor_ids),
    }


def apply_h2_road_marking_refinement(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    rgb: np.ndarray,
    base_seg_cfg: dict[str, Any],
    h2_cfg: dict[str, Any],
    trimmed_region_ids: set[str],
    *,
    enable_h2a: bool = True,
    enable_h2b: bool = True,
) -> dict[str, Any]:
    """Apply deterministic H2a (untrimmed T1 unknown:road bulk separation) and/or H2b (polka-dot suppression).

    Strict invariants:
      - NEVER automatically demotes T1 unknown:road to editable T2:road.
      - NEVER drops uncertain medium T1 components (keeps protected + marks candidate_only_mask).
      - Recomputes exact core r_geo circular dilation on all remaining T1 masks.
    """
    h, w = rgb.shape[:2]
    r_geo = geo_feather_radius((h, w), base_seg_cfg)
    h2a_cfg = h2_cfg["h2a_untrimmed_unknown_road"]
    h2b_cfg = h2_cfg["h2b_polka_dot_suppression"]

    new_rows: list[dict[str, Any]] = []
    new_masks_list: list[np.ndarray] = []

    h2a_released_union = np.zeros((h, w), dtype=bool)
    h2a_retained_paint_union = np.zeros((h, w), dtype=bool)
    h2b_suppressed_union = np.zeros((h, w), dtype=bool)
    h2b_candidate_union = np.zeros((h, w), dtype=bool)
    t1_raw_after = np.zeros((h, w), dtype=bool)
    t1_raw_before = np.zeros((h, w), dtype=bool)

    h2a_events: list[dict[str, Any]] = []
    h2b_cc_before = 0
    h2b_cc_after = 0
    h2b_cc_suppressed = 0
    h2b_cc_candidate = 0

    for i, row in enumerate(s1_rows):
        tier = str(row["tier"])
        lbl = str(row["semantic_label"])
        rid = str(row["region_id"])
        m = np.asarray(s1_masks[i], dtype=bool).copy()
        if tier == "T1":
            t1_raw_before |= m

        # Case H2a: Untrimmed T1 bulk road-asphalt under any MARKING_CANDIDATES prompt
        # (e.g., unknown:road, lane marking, road marking when T2:road was missed so protect_scene never trimmed it!)
        if enable_h2a and tier == "T1" and (lbl in MARKING_CANDIDATES) and (rid not in trimmed_region_ids) and m.any():
            area = int(m.sum())
            area_frac = area / float(h * w)
            ys, xs = np.nonzero(m)
            cy_frac = float(ys.mean()) / float(h)
            bbox_area = max(1, (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1))
            fill_ratio = area / float(bbox_area)
            cc_l, cc_n = nd_label(m)
            lcr = float(np.bincount(cc_l.ravel())[1:].max()) / float(area) if cc_n else 0.0
            med_sat = _hsv_median_saturation(rgb, m)

            is_road_bulk = (
                area_frac >= float(h2a_cfg["min_area_frac_full"])
                and cy_frac >= float(h2a_cfg["min_centroid_y_frac"])
                and lcr >= float(h2a_cfg["min_largest_cc_ratio"])
                and fill_ratio >= float(h2a_cfg["min_bbox_fill_ratio"])
                and med_sat <= float(h2a_cfg["max_median_saturation"])
            )
            if is_road_bulk:
                y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
                x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
                _, paint_sub = _local_paint_fields(rgb, (y0, y1, x0, x1))
                paint_full = np.zeros((h, w), dtype=bool)
                paint_full[y0:y1, x0:x1] = paint_sub
                paint_in_m = m & paint_full
                if enable_h2b and paint_in_m.any():
                    h2b_p = _filter_marking_components_h2b(paint_in_m, rgb, r_geo, h2b_cfg)
                    retained_p = h2b_p["retained_mask"]
                    h2b_candidate_union |= h2b_p["candidate_only_mask"]
                else:
                    retained_p = paint_in_m
                released = m & (~retained_p)
                h2a_released_union |= released
                h2a_retained_paint_union |= retained_p
                h2a_events.append({
                    "region_id": rid, "action": "bulk_separated_to_unsegmented",
                    "before_px": area, "retained_paint_px": int(retained_p.sum()),
                    "released_bulk_px": int(released.sum()),
                    "area_frac": area_frac, "cy_frac": cy_frac, "lcr": lcr,
                    "fill_ratio": fill_ratio, "med_sat": med_sat,
                })
                if retained_p.any():
                    upd = dict(row)
                    upd["mask_pixels"] = int(retained_p.sum())
                    upd["h2_action"] = "h2a_paint_retained"
                    new_rows.append(upd)
                    new_masks_list.append(retained_p)
                    t1_raw_after |= retained_p
                continue
            else:
                h2a_events.append({
                    "region_id": rid, "action": "kept_protected_insufficient_road_bulk_evidence",
                    "before_px": area, "retained_paint_px": area, "released_bulk_px": 0,
                    "area_frac": area_frac, "cy_frac": cy_frac, "lcr": lcr,
                    "fill_ratio": fill_ratio, "med_sat": med_sat,
                })

        # Case H2b: Trimmed T1 road/lane marking polka-dot suppression
        if enable_h2b and tier == "T1" and (lbl in MARKING_CANDIDATES) and (rid in trimmed_region_ids) and m.any():
            res = _filter_marking_components_h2b(m, rgb, r_geo, h2b_cfg)
            h2b_cc_before += res["n_cc_in"]
            h2b_cc_after += res["n_cc_retained"]
            h2b_cc_suppressed += res["n_cc_suppressed"]
            h2b_cc_candidate += res["n_cc_candidate_only"]
            h2b_suppressed_union |= res["suppressed_mask"]
            h2b_candidate_union |= res["candidate_only_mask"]
            ret_m = res["retained_mask"]
            if ret_m.any():
                upd = dict(row)
                upd["mask_pixels"] = int(ret_m.sum())
                upd["h2_action"] = "h2b_speckles_suppressed" if res["n_cc_suppressed"] > 0 else "h2b_unchanged"
                new_rows.append(upd)
                new_masks_list.append(ret_m)
                t1_raw_after |= ret_m
            continue

        # All other regions unchanged
        upd = dict(row)
        upd.setdefault("h2_action", "unchanged")
        new_rows.append(upd)
        new_masks_list.append(m)
        if tier == "T1":
            t1_raw_after |= m

    if t1_raw_after.any():
        prot_seg_after = binary_dilation(t1_raw_after, structure=_disk_struct(r_geo))
    else:
        prot_seg_after = np.zeros((h, w), dtype=bool)

    stacked = np.stack(new_masks_list, axis=0) if new_masks_list else np.empty((0, h, w), dtype=bool)
    return {
        "rows": new_rows,
        "masks": stacked,
        "protected_seg": prot_seg_after,
        "t1_raw_before": t1_raw_before,
        "t1_raw_after": t1_raw_after,
        "h2a_released_mask": h2a_released_union,
        "h2a_retained_paint_mask": h2a_retained_paint_union,
        "h2b_suppressed_mask": h2b_suppressed_union,
        "h2b_candidate_only_mask": h2b_candidate_union,
        "h2a_events": h2a_events,
        "h2b_cc_before": h2b_cc_before,
        "h2b_cc_after": h2b_cc_after,
        "h2b_cc_suppressed": h2b_cc_suppressed,
        "h2b_cc_candidate_only": h2b_cc_candidate,
    }


# ---------------------------------------------------------------------------
# H4-H6 — Dense Query-Based Semantic Aggregation & Strictest-Wins Fusion
# ---------------------------------------------------------------------------


def aggregate_dense_scores_to_taxonomy(
    raw_scores_chw: np.ndarray,
    taxonomy_map: dict[str, dict[str, str]],
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Map native-resolution dense scores `S_c(p)` (C_raw, H, W) to GeoCERA taxonomy buckets.

    CRITICAL: Retains `protected`, `semantic_keep`, and `unknown_keep` inside the normalization
    denominator `sum_j S_j(p) + eps`, preventing artificial false confidence!
    Also computes both raw-class and mapped-bucket confidence, top1-top2 margin, and normalized entropy.
    """
    scores = np.asarray(raw_scores_chw, dtype=np.float32)
    c_raw, h, w = scores.shape
    assert c_raw == len(taxonomy_map), f"Raw channels {c_raw} != taxonomy size {len(taxonomy_map)}"

    # Raw-taxonomy normalized scores & diagnostics
    raw_sum = scores.sum(axis=0, keepdims=True) + np.float32(eps)
    raw_prob = np.clip(scores / raw_sum, 0.0, 1.0)
    raw_pred = np.argmax(scores, axis=0).astype(np.int16)
    # Top-2 via partition along axis=0 (O(C) instead of full sort!)
    top2_raw = np.partition(raw_prob, c_raw - 2, axis=0)[-2:]
    raw_p_max = top2_raw.max(axis=0).astype(np.float32)
    raw_p_2nd = top2_raw.min(axis=0).astype(np.float32)
    raw_margin = (raw_p_max - raw_p_2nd).astype(np.float32)
    raw_h_norm = (-np.sum(raw_prob * np.log(raw_prob + np.float32(eps)), axis=0) / math.log(float(c_raw))).astype(np.float32)

    # Collapse into the 10 GeoCERA buckets (retaining protected, semantic_keep, unknown_keep!)
    bucket_idx = {b: i for i, b in enumerate(GEOCERA_DENSE_BUCKETS)}
    c_map = len(GEOCERA_DENSE_BUCKETS)
    mapped_scores = np.zeros((c_map, h, w), dtype=np.float32)
    for raw_id in range(c_raw):
        glbl = str(taxonomy_map[str(raw_id)]["geocera_label"])
        mapped_scores[bucket_idx[glbl]] += scores[raw_id]

    mapped_sum = mapped_scores.sum(axis=0, keepdims=True) + np.float32(eps)
    mapped_prob = np.clip(mapped_scores / mapped_sum, 0.0, 1.0)
    mapped_pred = np.argmax(mapped_scores, axis=0).astype(np.uint8)
    top2_map = np.partition(mapped_prob, c_map - 2, axis=0)[-2:]
    mapped_p_max = top2_map.max(axis=0).astype(np.float32)
    mapped_p_2nd = top2_map.min(axis=0).astype(np.float32)
    mapped_margin = (mapped_p_max - mapped_p_2nd).astype(np.float32)
    mapped_h_norm = (-np.sum(mapped_prob * np.log(mapped_prob + np.float32(eps)), axis=0) / math.log(float(c_map))).astype(np.float32)

    return {
        "raw_pred": raw_pred,
        "raw_p_max": raw_p_max,
        "raw_margin": raw_margin,
        "raw_h_norm": raw_h_norm,
        "mapped_pred": mapped_pred,
        "mapped_p_max": mapped_p_max,
        "mapped_margin": mapped_margin,
        "mapped_h_norm": mapped_h_norm,
    }


def fuse_h2_with_dense_fallback(
    variant_name: str,
    h2_rows: list[dict[str, Any]],
    h2_masks: np.ndarray,
    h2_prot_seg: np.ndarray,
    u_guard: np.ndarray,
    dense_agg: dict[str, Any],
    tau_conf: float,
    fusion_cfg: dict[str, Any],
    evidence_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Apply strict Hybrid Stage 1 fusion policy (`M_add`, `M_guard`) on top of H2.

    Strict invariants (Section 9.5):
      - U = K_hard_unsegmented of H2 (strictly outside U_guard, T1_dilated, and ALL non-scene Stage 1 masks).
      - P_existing = U_guard | h2_prot_seg | person_vehicle | non_editable_unknown (existing protection).
      - M_guard = D_protect & (~P_existing)  [strictest-wins: dense can ONLY ADD protection, NEVER remove it!].
      - M_add   = U & D_edit & (mapped_p_max >= tau_conf) & (~P_existing) & (~D_protect).
      - NEVER overwrites Stage 1 editable masks, K_semantic, or existing protection.
      - Connected components of M_add per class get stable parent_region_id and go through exact core `scoring_regions()`.
    """
    h, w = u_guard.shape
    ug = np.asarray(u_guard, dtype=bool)
    p_seg = np.asarray(h2_prot_seg, dtype=bool)
    min_cc_px = int(fusion_cfg["min_new_cc_pixels"])

    # Compute exact H2 Stage 1 unions (excluding tier=='scene')
    s1_any_non_scene = np.zeros((h, w), dtype=bool)
    p_existing = ug | p_seg
    for i, row in enumerate(h2_rows):
        if row["tier"] == "scene":
            continue
        m = np.asarray(h2_masks[i], dtype=bool)
        s1_any_non_scene |= m
        lbl = str(row["semantic_label"])
        if row["tier"] == "T1" or lbl not in EDITABLE or not m.any():
            p_existing |= m if m.any() else box_mask(row["box_xyxy"], (h, w))

    # U = H2 K_hard_unsegmented (disjoint from all non-scene Stage 1 masks & existing protection)
    u_unseg = (~ug) & (~p_existing) & (~s1_any_non_scene)

    mapped_pred = dense_agg["mapped_pred"]
    mapped_p_max = dense_agg["mapped_p_max"]
    conf_ok = mapped_p_max >= np.float32(tau_conf)

    prot_bidx = GEOCERA_DENSE_BUCKETS.index("protected")
    d_protect = (mapped_pred == prot_bidx) & conf_ok
    d_protect_any_conf = (mapped_pred == prot_bidx)

    # M_guard: dense adds protection where not already protected (strictest-wins!)
    m_guard = d_protect & (~p_existing)
    m_guard_in_s1_edit = m_guard & s1_any_non_scene
    m_guard_in_unseg = m_guard & u_unseg

    # M_add: ONLY inside U_unseg, editable bucket, confident, not protected!
    editable_bidxs = [GEOCERA_DENSE_BUCKETS.index(b) for b in GEOCERA_DENSE_BUCKETS if b in GEOCERA_EDITABLE_BUCKETS]
    d_edit_any = np.isin(mapped_pred, editable_bidxs)
    m_add_raw = u_unseg & d_edit_any & conf_ok & (~p_existing) & (~d_protect)

    # Build stable connected-component parent regions for M_add per editable class
    fused_rows = [dict(r) for r in h2_rows]
    fused_masks_list = [np.asarray(h2_masks[i], dtype=bool) for i in range(len(h2_rows))]
    m_add_accepted = np.zeros((h, w), dtype=bool)
    m_add_dropped_tiny_px = 0
    added_class_px: dict[str, int] = {}
    new_parent_ids: list[str] = []

    for bname in GEOCERA_DENSE_BUCKETS:
        if bname not in GEOCERA_EDITABLE_BUCKETS:
            continue
        bidx = GEOCERA_DENSE_BUCKETS.index(bname)
        cls_m = m_add_raw & (mapped_pred == bidx)
        if not cls_m.any():
            continue
        cc_l, cc_n = nd_label(cls_m)
        sizes = np.bincount(cc_l.ravel())[1:]
        # Deterministic ordering: largest area first, tie-broken by top-left coordinate
        order_cc = sorted(range(1, cc_n + 1), key=lambda c: (-int(sizes[c - 1]), c))
        kept_idx = 0
        cls_px_tot = 0
        for cid in order_cc:
            sz = int(sizes[cid - 1])
            if sz < min_cc_px:
                m_add_dropped_tiny_px += sz
                continue
            cm = (cc_l == cid)
            ys, xs = np.nonzero(cm)
            rid = f"d_{variant_name.lower()}_{bname}_{kept_idx:03d}"
            kept_idx += 1
            cls_px_tot += sz
            m_add_accepted |= cm
            new_parent_ids.append(rid)
            fused_rows.append({
                "region_id": rid,
                "tier": "T3" if bname in SKY else "T2",
                "semantic_label": bname,
                "original_semantic_label": f"dense:{variant_name}:{bname}",
                "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                "detector_score": float(mapped_p_max[cm].mean()),
                "empty_mask_action": "none",
                "mask_pixels": sz,
                "source_kind": f"dense_fallback_{variant_name}",
            })
            fused_masks_list.append(cm)
        if cls_px_tot > 0:
            added_class_px[bname] = cls_px_tot

    # Protected union passed to core scoring_regions: existing protection + M_guard!
    protected_fused = ug | p_seg | m_guard
    stacked_masks = np.stack(fused_masks_list, axis=0) if fused_masks_list else np.empty((0, h, w), dtype=bool)
    s2_rows, s2_masks = scoring_regions(fused_rows, stacked_masks, protected_fused, evidence_cfg)

    return {
        "rows": fused_rows,
        "masks": stacked_masks,
        "protected_union": protected_fused,
        "s2_rows": s2_rows,
        "s2_masks": s2_masks,
        "u_unseg_h2": u_unseg,
        "m_add_raw": m_add_raw,
        "m_add_accepted": m_add_accepted,
        "m_add_dropped_tiny_px": m_add_dropped_tiny_px,
        "m_guard": m_guard,
        "m_guard_in_s1_edit": m_guard_in_s1_edit,
        "m_guard_in_unseg": m_guard_in_unseg,
        "d_protect_any_conf": d_protect_any_conf,
        "added_class_px": added_class_px,
        "new_parent_ids": new_parent_ids,
    }


def find_coverage_matched_tau(
    dense_agg: dict[str, Any],
    u_unseg: np.ndarray,
    p_existing: np.ndarray,
    target_add_px: int,
) -> dict[str, float]:
    """Find the single confidence threshold tau on a model that matches a target M_add pixel budget."""
    editable_bidxs = [GEOCERA_DENSE_BUCKETS.index(b) for b in GEOCERA_DENSE_BUCKETS if b in GEOCERA_EDITABLE_BUCKETS]
    cand_m = u_unseg & (~p_existing) & np.isin(dense_agg["mapped_pred"], editable_bidxs)
    scores = dense_agg["mapped_p_max"][cand_m]
    if scores.size == 0 or target_add_px <= 0:
        return {"matched_tau": 1.0, "available_px": int(scores.size), "realized_px": 0}
    if target_add_px >= scores.size:
        return {"matched_tau": float(scores.min()), "available_px": int(scores.size), "realized_px": int(scores.size)}
    # Pick exact k-th largest confidence value
    k = int(scores.size - target_add_px)
    tau = float(np.partition(scores, k)[k])
    realized = int(np.count_nonzero(scores >= tau))
    return {"matched_tau": tau, "available_px": int(scores.size), "realized_px": realized}


# ---------------------------------------------------------------------------
# Blinded Stratified Visual Audit Point Sampling (Section 11.3)
# ---------------------------------------------------------------------------


def sample_blinded_audit_points(
    sample_id: str,
    source_id: str,
    u_guard: np.ndarray,
    newly_opened_union: np.ndarray,
    newly_protected_union: np.ndarray,
    disagree_h456_mask: np.ndarray,
    marking_or_geo_mask: np.ndarray,
    audit_cfg: dict[str, Any],
    *,
    root_seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample 8 stratified points per slot across 4 audit strata (320 total / 40 slots).

    All sampling is locked BEFORE visual inspection; blinded contact sheets show ONLY clean native 1:1 RGB.
    """
    n_tot = int(audit_cfg["points_per_slot"])
    valid = ~np.asarray(u_guard, dtype=bool)
    strata_masks = [
        ("newly_opened_k_to_lr", np.asarray(newly_opened_union, dtype=bool) & valid),
        ("newly_protected_m_guard", np.asarray(newly_protected_union, dtype=bool) & valid),
        ("h456_disagreement", np.asarray(disagree_h456_mask, dtype=bool) & valid),
        ("road_marking_or_geo_sensitive", np.asarray(marking_or_geo_mask, dtype=bool) & valid),
    ]
    # Allocate 2 points per non-empty stratum, reallocating surplus to non-empty strata in priority order
    avail = [(name, m, int(m.sum())) for name, m in strata_masks]
    alloc = [min(2, cnt) for _, _, cnt in avail]
    rem = n_tot - sum(alloc)
    for idx in range(len(avail)):
        if rem <= 0:
            break
        cap = avail[idx][2] - alloc[idx]
        if cap > 0:
            add = min(rem, cap)
            alloc[idx] += add
            rem -= add

    seed = child_seed(int(root_seed), str(audit_cfg["seed_stream"]), [sample_id, source_id])
    rng = np.random.default_rng(seed)

    points: list[dict[str, Any]] = []
    pt_idx = 1
    for (sname, smask, cnt), n_draw in zip(avail, alloc, strict=True):
        if n_draw <= 0 or cnt <= 0:
            continue
        ys, xs = np.nonzero(smask)
        chosen = np.sort(rng.choice(cnt, size=n_draw, replace=False))
        px_w = float(cnt) / float(n_draw)
        for ci in chosen:
            points.append({
                "sample_id": sample_id,
                "point_index": pt_idx,
                "audit_stratum": sname,
                "x": int(xs[ci]),
                "y": int(ys[ci]),
                "stratum_total_px": cnt,
                "stratum_n_sampled": int(n_draw),
                "point_pixel_weight": px_w,
            })
            pt_idx += 1
    return points


# ---------------------------------------------------------------------------
# Source-Level Paired Statistical Protocol (Section 12)
# ---------------------------------------------------------------------------


def paired_source_comparison(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    bootstrap_resamples: int = 10000,
    permutation_resamples: int = 10000,
    seed: int = 42,
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute paired delta (A - B) at the independent source level with bootstrap CI,
    exact/Monte-Carlo paired sign-flip permutation p-value, Cohen's d_z, win/tie/loss, and LOSO.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = len(a)
    if n == 0:
        return {"n": 0, "delta_mean": float("nan"), "p_perm": float("nan")}

    d = a - b
    st = source_level_summary(d)
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(st["mean"] / sd) if sd > 1e-12 else (0.0 if abs(st["mean"]) <= 1e-12 else math.copysign(float("inf"), st["mean"]))

    wins = int(np.count_nonzero(d > tie_eps))
    losses = int(np.count_nonzero(d < -tie_eps))
    ties = n - wins - losses

    rng = np.random.default_rng(int(seed))
    b_idx = rng.integers(0, n, size=(int(bootstrap_resamples), n))
    b_means = d[b_idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))

    # Exact paired sign-flip permutation if n <= 12 (2^10 = 1,024!), else 10,000 Monte-Carlo sign-flips
    obs_abs = abs(float(d.mean()))
    if obs_abs <= 1e-15:
        p_perm = 1.0
    elif n <= 12:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64) * 2.0 - 1.0
        perm_means = np.abs((bits * d[None, :]).mean(axis=1))
        p_perm = float(np.count_nonzero(perm_means >= obs_abs - 1e-15)) / float(len(perm_means))
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(int(permutation_resamples), n))
        perm_means = np.abs((signs * d[None, :]).mean(axis=1))
        p_perm = float(np.count_nonzero(perm_means >= obs_abs - 1e-15) + 1) / float(len(perm_means) + 1)

    if n > 1:
        loso = [(float(d.sum()) - float(d[k])) / float(n - 1) for k in range(n)]
        loso_min, loso_max = min(loso), max(loso)
    else:
        loso_min = loso_max = float(st["mean"])

    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta_mean": st["mean"],
        "delta_sd": st["sd"],
        "delta_median": st["median"],
        "delta_iqr": st["iqr"],
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_perm": p_perm,
        "cohen_dz": dz,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "loso_min": loso_min,
        "loso_max": loso_max,
    }
