"""Experimental Phase 5 Round 11.6: Road Marking Refinement & Fragmentation Reduction.

Pure, deterministic, config-driven experimental primitives (zero core pipeline modifications):
  - Exp A: Forensic audit of core GroundingDINO+SAM2 road marking candidates, overlap gate,
           local RGB paint filter, circular dilation amplification, and synthetic controlled suite.
  - Exp B: Exact baseline M0 reconstruction & independent provenance masks (P_marking_raw,
           P_marking_filtered, P_marking_dilated, P_other_T1, P_dense, P_G3, P_UI, P_immutable)
           plus Round 11.5 attribution correction audit.
  - Exp C (M1): Revised semantic overlap gate (eliminating road_coverage < 0.5 bypass).
  - Exp D (M2): Multi-scale masked CIELAB D65 paint verification across S={5,9,17,33,65}
                with local MAD normalization & shadow-boundary resistance.
  - Exp E (M3): 17-feature connected-component geometry verification & 3-state safety policy
                (CONFIRMED_MARKING / UNCERTAIN / CONFIRMED_BACKGROUND; never pure area<100 drop).
  - Exp F (M4 & M2-S): Spatial continuity & parallel/collinear structure consistency graph
                       (modulo-180 orientation, curved tolerance; never bridges gaps).
  - Exp G (M5 & M0-D): Component-width-adaptive circular dilation exclusively on marking branch.
  - Exp H (M6): Auxiliary Depth-Anything-V2 perspective-scale consistency with M5 fallback.
  - Stratified >=840-point blinded audit sampler (with 20% double-annotation kappa) &
    exact protection/fragmentation/FDR/FPR metrics.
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
from scipy.spatial import ConvexHull

from geocera.experimental.round11_5 import rgb_to_lab_d65
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.models.segmentation import (
    MARKINGS,
    MARKING_CANDIDATES,
    box_mask,
    filter_road_marking,
)

R11_6_ALGORITHM_VERSION = "r11.6-v1"
R11_6_VARIANTS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M0-D", "M2-S", "M0-U")


def load_round11_6_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def core_t1_radius(shape: tuple[int, int], settings: dict[str, Any] | None = None) -> int:
    """Exact core T1 dilation radius: max(t1_radius_min, round(t1_radius_factor * min(H, W)))."""
    r_min = int(settings.get("t1_radius_min", 2)) if settings else 2
    r_fac = float(settings.get("t1_radius_factor", 0.004)) if settings else 0.004
    return max(r_min, int(round(r_fac * float(min(shape[0], shape[1])))))


def core_disk_struct(radius: int) -> np.ndarray:
    """Exact core circular structuring element: x*x + y*y <= r*r (segmentation.py:82-83)."""
    r = int(max(0, radius))
    if r == 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def circular_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius <= 0 or not m.any():
        return m.copy()
    return ndimage.binary_dilation(m, structure=core_disk_struct(int(radius)))


def is_marking_candidate_row(row: dict[str, Any]) -> bool:
    """Exact core Stage 1 condition for road-marking T1 candidates (segmentation.py:115)."""
    return str(row.get("tier", "")) == "T1" and str(row.get("semantic_label", "")) in MARKING_CANDIDATES


def compute_source_calib_eval_split(
    samples: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, str]:
    """Deterministic hash-stratified 12-calibration / 28-locked-eval split (3 per condition A/B/C/D)."""
    sp_cfg = cfg["dataset_scope"]["source_split_policy"]
    root_seed = int(sp_cfg["root_seed"])
    stream = str(sp_cfg["seed_stream"])
    k_per = int(sp_cfg["calibration_per_condition"])
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_cond.setdefault(str(s["executed_condition"]), []).append(s)
    split_map: dict[str, str] = {}
    for cond, items in sorted(by_cond.items()):
        scored = []
        for it in items:
            sid = str(it["sample_id"])
            h = hashlib.sha256(f"{root_seed}|{stream}|{cond}|{sid}".encode("utf-8")).hexdigest()
            scored.append((h, sid))
        scored.sort()
        calib_ids = {sid for _, sid in scored[:k_per]}
        for _, sid in scored:
            split_map[sid] = "calibration" if sid in calib_ids else "locked_eval"
    return split_map


# ---------------------------------------------------------------------------
# Exp A & B: Independent Provenance, Forensic Overlap Gate & R11.5 Attribution Correction
# ---------------------------------------------------------------------------


def build_independent_provenance(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    raw_marking_masks_by_rid: dict[str, np.ndarray],
    prot_seg_h0: np.ndarray,
    u_guard: np.ndarray,
    dense_prot_guard: np.ndarray,
    g3_mask: np.ndarray,
    shape: tuple[int, int],
    t1_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strictly independent provenance masks (never P_other_T1 = P_orig & ~P_marking!).

    Also computes Round 11.5 attribution discrepancies:
      1) Missing unknown:road / unknown:lane candidates in R11.5 string match.
      2) Manhattan iterations=3 diamond (25 px/pt) vs exact core circular disk (29 px/pt).
      3) Overlap pixels between marking T1 and independent other T1.
    """
    h, w = shape
    r_t1 = core_t1_radius((h, w), t1_settings)
    u = np.asarray(u_guard, dtype=bool)
    non_ui = ~u

    p_mark_raw = np.zeros((h, w), dtype=bool)
    p_mark_filt = np.zeros((h, w), dtype=bool)
    p_other_t1_raw = np.zeros((h, w), dtype=bool)
    p_r115_mark_filt = np.zeros((h, w), dtype=bool)

    n_mark_core = 0
    n_mark_r115 = 0
    n_other_t1 = 0

    for row, mask in zip(s1_rows, s1_masks, strict=True):
        m = np.asarray(mask, dtype=bool)
        if not m.any() and str(row.get("tier")) == "T1":
            m = box_mask(row["box_xyxy"], (h, w))
        rid = str(row["region_id"])
        lbl = str(row.get("semantic_label", ""))
        if is_marking_candidate_row(row):
            n_mark_core += 1
            p_mark_filt |= m
            if rid in raw_marking_masks_by_rid:
                p_mark_raw |= np.asarray(raw_marking_masks_by_rid[rid], dtype=bool)
            else:
                p_mark_raw |= m
            if "marking" in lbl.lower():
                n_mark_r115 += 1
                p_r115_mark_filt |= m
        elif str(row.get("tier", "")) == "T1":
            n_other_t1 += 1
            p_other_t1_raw |= m

    # Exact core circular dilation on each independent T1 branch!
    p_mark_dil = circular_dilate(p_mark_filt, r_t1) & non_ui
    p_other_t1_dil = circular_dilate(p_other_t1_raw, r_t1) & non_ui
    p_union_reconstructed = (p_mark_dil | p_other_t1_dil) & non_ui
    prot_s1_non_ui = np.asarray(prot_seg_h0, dtype=bool) & non_ui
    union_exact_parity = bool(np.array_equal(p_union_reconstructed, prot_s1_non_ui))

    # Round 11.5 attribution reconstruction (for exact errata delta!)
    if p_r115_mark_filt.any():
        p_r115_mark_dil = ndimage.binary_dilation(p_r115_mark_filt, iterations=r_t1) & prot_s1_non_ui
    else:
        p_r115_mark_dil = np.zeros((h, w), dtype=bool)
    # Also isolate the kernel-only diff (same core marking set, diamond vs disk)
    p_mark_diamond = (
        ndimage.binary_dilation(p_mark_filt, iterations=r_t1) & prot_s1_non_ui
        if p_mark_filt.any()
        else np.zeros((h, w), dtype=bool)
    )

    p_dense = np.asarray(dense_prot_guard, dtype=bool) & non_ui
    p_g3 = np.asarray(g3_mask, dtype=bool) & non_ui

    # Non-editable T2/T3 objects (vehicles, pedestrians, mountain, soil, etc.) are also immutable!
    p_non_edit_t23 = np.zeros((h, w), dtype=bool)
    from geocera.evidence.regions import EDITABLE
    for row, mask in zip(s1_rows, s1_masks, strict=True):
        if str(row.get("tier", "")) in ("T2", "T3"):
            lbl = str(row.get("semantic_label", ""))
            m = np.asarray(mask, dtype=bool)
            if lbl not in EDITABLE or not m.any():
                p_non_edit_t23 |= m if m.any() else box_mask(row["box_xyxy"], (h, w))
    p_non_edit_t23 &= non_ui

    p_immutable = u | p_other_t1_dil | p_non_edit_t23 | p_dense | p_g3
    p_mark_exclusive = p_mark_dil & (~p_immutable)
    p_mark_overlap_other_t1 = p_mark_dil & p_other_t1_dil

    return {
        "r_t1": r_t1,
        "P_marking_raw": p_mark_raw & non_ui,
        "P_marking_filtered": p_mark_filt & non_ui,
        "P_marking_dilated": p_mark_dil,
        "P_marking_exclusive": p_mark_exclusive,
        "P_other_T1_raw": p_other_t1_raw & non_ui,
        "P_other_T1": p_other_t1_dil,
        "P_non_edit_T23": p_non_edit_t23,
        "P_dense": p_dense,
        "P_G3": p_g3,
        "P_UI": u,
        "P_immutable": p_immutable,
        "P_marking_overlap_other_T1": p_mark_overlap_other_t1,
        "P_r115_marking_dil": p_r115_mark_dil,
        "P_mark_diamond_dil": p_mark_diamond,
        "union_exact_parity": union_exact_parity,
        "n_mark_core": n_mark_core,
        "n_mark_r115": n_mark_r115,
        "n_other_t1": n_other_t1,
        "dilation_amp_ratio": float(p_mark_dil.sum()) / float(max(int((p_mark_filt & non_ui).sum()), 1))
        if (p_mark_filt & non_ui).any()
        else 1.0,
        "r115_missing_label_px": int((p_mark_dil & (~p_r115_mark_dil)).sum()),
        "r115_kernel_only_diff_px": int((p_mark_dil & (~p_mark_diamond)).sum()),
        "overlap_mark_other_t1_px": int(p_mark_overlap_other_t1.sum()),
    }


def classify_core_overlap_gate(
    raw_mask: np.ndarray,
    road_t2_mask: np.ndarray,
) -> dict[str, Any]:
    """Exact forensic audit of core filter_road_marking() gate (segmentation.py:89-91)."""
    m = np.asarray(raw_mask, dtype=bool)
    r = np.asarray(road_t2_mask, dtype=bool)
    m_px = int(m.sum())
    r_px = int(r.sum())
    ov = int(np.count_nonzero(m & r))
    cand_cov = float(ov) / float(max(m_px, 1)) if m_px > 0 else 0.0
    road_cov = float(ov) / float(max(r_px, 1)) if r_px > 0 else 0.0

    if ov == 0:
        reason = "bypass_zero_overlap"
        filtered = False
    elif 2 * ov < m_px and 2 * ov < r_px:
        reason = "bypass_both_cov_lt_0.5"
        filtered = False
    elif 2 * ov < m_px:
        reason = "bypass_cand_cov_lt_0.5"
        filtered = False
    elif 2 * ov < r_px:
        reason = "bypass_road_cov_lt_0.5"
        filtered = False
    else:
        reason = "filtered_by_core_gate"
        filtered = True

    return {
        "raw_px": m_px,
        "road_t2_px": r_px,
        "overlap_px": ov,
        "candidate_coverage": cand_cov,
        "road_coverage": road_cov,
        "core_filtered": filtered,
        "core_gate_reason": reason,
    }


# ---------------------------------------------------------------------------
# Exp C (M1): Revised Semantic Overlap Gate (Isolating Gate from Paint Filter)
# ---------------------------------------------------------------------------


def core_local_paint_filter_on_road(mask: np.ndarray, road: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Exact core local RGB paint cue (segmentation.py:93-103) WITHOUT the road_coverage>=0.5 gate."""
    ov = mask & road
    if not ov.any():
        return mask.copy()
    y, x = np.nonzero(ov)
    ry, rx = slice(max(0, int(y.min()) - 8), int(y.max()) + 9), slice(max(0, int(x.min()) - 8), int(x.max()) + 9)
    patch = rgb[ry, rx].astype(np.int16)
    red, green, blue = np.moveaxis(patch, -1, 0)
    bright = (red + 2 * green + blue) // 4
    background = ndimage.maximum_filter(ndimage.minimum_filter(bright, size=9), size=9)
    white = (patch.min(axis=2) >= 115) & (patch.max(axis=2) - patch.min(axis=2) <= 60)
    yellow = (red >= 115) & (green >= 90) & (green - blue >= 18)
    paint = (bright - background >= 18) & (white | yellow)
    trimmed = mask & (~road)
    trimmed[ry, rx] |= mask[ry, rx] & road[ry, rx] & paint
    return trimmed


def evaluate_revised_overlap_gate(
    raw_mask: np.ndarray,
    road_mask: np.ndarray,
    sidewalk_mask: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Exp C revised gate using S_rs = |C & (road | sidewalk)| / |C|, removing road_coverage >= 0.5."""
    m = np.asarray(raw_mask, dtype=bool)
    r_int = np.asarray(road_mask, dtype=bool)
    sw_int = np.asarray(sidewalk_mask, dtype=bool)
    rs = r_int | sw_int
    m_px = int(m.sum())
    if m_px == 0:
        return {
            "s_road": 0.0, "s_sidewalk": 0.0, "s_rs": 0.0,
            "zone": "empty", "verify_mask": np.zeros_like(m), "retain_uncertain_mask": np.zeros_like(m),
        }

    s_road = float((m & r_int).sum()) / float(m_px)
    s_sw = float((m & sw_int).sum()) / float(m_px)
    s_rs = float((m & rs).sum()) / float(m_px)
    t_high = float(cfg["road_interior_s_min"])
    t_low = float(cfg["boundary_s_min"])

    if s_rs >= t_high:
        zone = "road_interior_verify"
        verify_m = m & rs
        retain_m = m & (~rs)
    elif s_rs >= t_low:
        zone = "boundary_curb_verify"
        verify_m = m & rs
        retain_m = m & (~rs)
    else:
        # Conservative off-road handling: retain original candidate as UNCERTAIN
        zone = "conservative_offroad_retain"
        verify_m = np.zeros_like(m)
        retain_m = m.copy()

    return {
        "s_road": s_road,
        "s_sidewalk": s_sw,
        "s_rs": s_rs,
        "zone": zone,
        "verify_mask": verify_m,
        "retain_uncertain_mask": retain_m,
    }


def run_m1_candidate(
    raw_mask: np.ndarray,
    road_mask: np.ndarray,
    sidewalk_mask: np.ndarray,
    rgb: np.ndarray,
    gate_cfg: dict[str, Any],
) -> dict[str, Any]:
    """M1: Revised semantic overlap gate + original core RGB paint filter (isolates Exp C)."""
    g = evaluate_revised_overlap_gate(raw_mask, road_mask, sidewalk_mask, gate_cfg)
    rs = np.asarray(road_mask, dtype=bool) | np.asarray(sidewalk_mask, dtype=bool)
    if g["verify_mask"].any():
        verified = core_local_paint_filter_on_road(g["verify_mask"], rs, rgb)
        final_m = verified | g["retain_uncertain_mask"]
    else:
        final_m = g["retain_uncertain_mask"].copy()
    return {
        **g,
        "confirmed_mask": final_m & (~g["retain_uncertain_mask"]),
        "uncertain_mask": g["retain_uncertain_mask"],
        "final_mask": final_m,
    }


# ---------------------------------------------------------------------------
# Exp D (M2): Multi-Scale Masked CIELAB D65 Paint Verification
# ---------------------------------------------------------------------------


def _masked_box_mean(arr: np.ndarray, valid_f: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """O(HW) normalized box mean over valid support mask."""
    denom = ndimage.uniform_filter(valid_f, size=int(win), mode="nearest")
    num = ndimage.uniform_filter(arr * valid_f, size=int(win), mode="nearest")
    safe = np.maximum(denom, np.float32(1e-5))
    return (num / safe).astype(np.float32), denom.astype(np.float32)


def compute_multiscale_cielab_maps(
    rgb_x: np.ndarray,
    road_sidewalk: np.ndarray,
    bg_exclude: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Two-pass multi-scale masked CIELAB D65 background estimation across S={5,9,17,33,65}.

    Pass 1 estimates local road background and robust local MAD across S.
    Pass 2 excludes strong provisional paint pixels from background sampling (while preserving
    sufficient reference support >= min_valid_bg_frac so wide crosswalks/colored lanes never
    contaminate their own background or lose reference support).
    """
    h, w = rgb_x.shape[:2]
    rs = np.asarray(road_sidewalk, dtype=bool)
    excl = np.asarray(bg_exclude, dtype=bool)
    bg_support = rs & (~excl)

    lab = rgb_to_lab_d65(rgb_x)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_ch, b_ch).astype(np.float32)

    # Local boundary gradient on L* (sharp painted edges vs smooth shadow/sunlight ramps)
    gx = ndimage.sobel(l_ch, axis=1)
    gy = ndimage.sobel(l_ch, axis=0)
    grad_l = (np.hypot(gx, gy) / np.float32(4.0)).astype(np.float32)

    scales = [int(s) for s in cfg["scales_px"]]
    min_bg_frac = float(cfg["min_valid_bg_frac"])
    mad_floor_l = np.float32(cfg["mad_floor_L"])
    mad_floor_c = np.float32(cfg["mad_floor_C"])

    if not bg_support.any():
        zeros = np.zeros((h, w), dtype=np.float32)
        return {
            "lab": lab, "L": l_ch, "chroma": chroma, "grad_L": grad_l,
            "delta_L": zeros, "delta_C": zeros, "delta_E": zeros,
            "z_L": zeros, "z_C": zeros, "best_scale": zeros,
            "sufficient_bg": np.zeros((h, w), dtype=bool),
            "white_cue": np.zeros((h, w), dtype=bool),
            "colored_cue": np.zeros((h, w), dtype=bool),
            "faded_cue": np.zeros((h, w), dtype=bool),
            "paint_pixel_mask": np.zeros((h, w), dtype=bool),
            "uncertain_bg_mask": rs.copy(),
        }

    # Pass 1: provisional paint detection at largest scale to prevent wide paint contaminating bg
    vf0 = bg_support.astype(np.float32)
    l_bg0, den0 = _masked_box_mean(l_ch, vf0, max(scales))
    a_bg0, _ = _masked_box_mean(a_ch, vf0, max(scales))
    b_bg0, _ = _masked_box_mean(b_ch, vf0, max(scales))
    prov_paint = (
        ((l_ch - l_bg0) >= 15.0) & (l_ch >= 52.0)
    ) | (
        (np.hypot(a_ch - a_bg0, b_ch - b_bg0) >= 11.0) & (chroma >= 15.0)
    )
    # Never let provisional exclusion wipe out >75% of road support on huge colored zones
    clean_bg = bg_support & (~prov_paint)
    if int(clean_bg.sum()) < int(0.25 * int(bg_support.sum())):
        clean_bg = bg_support
    vf = clean_bg.astype(np.float32)

    max_dl = np.full((h, w), -1e6, dtype=np.float32)
    max_dc = np.zeros((h, w), dtype=np.float32)
    max_de = np.zeros((h, w), dtype=np.float32)
    max_zl = np.full((h, w), -1e6, dtype=np.float32)
    max_zc = np.zeros((h, w), dtype=np.float32)
    best_sc = np.zeros((h, w), dtype=np.float32)
    suff_bg_any = np.zeros((h, w), dtype=bool)
    # Track fine-to-medium scale vs coarse-only contrast (distinguishes crisp markings from broad sun patches)
    dl_fine_max = np.full((h, w), -1e6, dtype=np.float32)
    fine_cap = int(cfg.get("white_fine_scale_max_px", 33))

    for s in scales:
        l_bg, den = _masked_box_mean(l_ch, vf, s)
        # Fallback to unmasked road support if local clean_bg density is low (e.g., center of huge stripe)
        low_den = den < min_bg_frac
        if low_den.any():
            l_bg_fb, den_fb = _masked_box_mean(l_ch, vf0, s)
            a_bg_fb, _ = _masked_box_mean(a_ch, vf0, s)
            b_bg_fb, _ = _masked_box_mean(b_ch, vf0, s)
        else:
            l_bg_fb = a_bg_fb = b_bg_fb = None
            den_fb = den
        a_bg, _ = _masked_box_mean(a_ch, vf, s)
        b_bg, _ = _masked_box_mean(b_ch, vf, s)
        if low_den.any():
            l_bg = np.where(low_den, l_bg_fb, l_bg)
            a_bg = np.where(low_den, a_bg_fb, a_bg)
            b_bg = np.where(low_den, b_bg_fb, b_bg)
            den = np.where(low_den, den_fb, den)

        valid_s = den >= min_bg_frac
        suff_bg_any |= valid_s

        # Robust local BACKGROUND dispersion proxy on clean_bg (never inflate sigma with the marking itself!)
        abs_dev_l, _ = _masked_box_mean(np.abs(l_ch - l_bg), vf, s)
        abs_dev_c, _ = _masked_box_mean(np.abs(chroma - np.hypot(a_bg, b_bg)), vf, s)
        if low_den.any():
            abs_dev_l_fb, _ = _masked_box_mean(np.abs(l_ch - l_bg), vf0, s)
            abs_dev_c_fb, _ = _masked_box_mean(np.abs(chroma - np.hypot(a_bg, b_bg)), vf0, s)
            abs_dev_l = np.where(low_den, abs_dev_l_fb, abs_dev_l)
            abs_dev_c = np.where(low_den, abs_dev_c_fb, abs_dev_c)
        sig_l = np.maximum(np.float32(1.2533) * abs_dev_l, mad_floor_l)
        dl = l_ch - l_bg
        dc = np.hypot(a_ch - a_bg, b_ch - b_bg)
        de = np.sqrt(dl * dl + dc * dc)
        zl = dl / sig_l
        sig_c = np.maximum(np.float32(1.2533) * abs_dev_c, mad_floor_c)
        zc = dc / sig_c

        imp = valid_s & (dl > max_dl)
        max_dl = np.where(imp, dl, max_dl)
        max_zl = np.where(imp, zl, max_zl)
        best_sc = np.where(imp, np.float32(s), best_sc)
        if s <= fine_cap:
            dl_fine_max = np.where(valid_s & (dl > dl_fine_max), dl, dl_fine_max)

        imp_c = valid_s & (dc > max_dc)
        max_dc = np.where(imp_c, dc, max_dc)
        max_zc = np.where(imp_c, zc, max_zc)
        max_de = np.where(valid_s & (de > max_de), de, max_de)

    max_dl = np.where(suff_bg_any, max_dl, np.float32(0.0))
    max_zl = np.where(suff_bg_any, max_zl, np.float32(0.0))
    dl_fine_max = np.where(suff_bg_any & (dl_fine_max > -1e5), dl_fine_max, max_dl)

    # White achromatic markings (multi-scale positive contrast + local MAD z-score + absolute brightness)
    white_cue = (
        rs
        & suff_bg_any
        & (max_dl >= float(cfg["white_delta_L_min"]))
        & (l_ch >= float(cfg["white_L_min"]))
        & (chroma <= float(cfg["white_chroma_max"]))
        & (max_zl >= float(cfg["white_z_score_min"]))
    )

    # Hue-agnostic colored markings (yellow lanes, green bike lanes, teal borders, red/blue curbs)
    colored_cue = (
        rs
        & suff_bg_any
        & (chroma >= float(cfg["colored_chroma_min"]))
        & (max_dc >= float(cfg["colored_delta_C_min"]))
        & (max_de >= float(cfg["colored_delta_E_min"]))
    )

    # Faded / shadowed markings (lower threshold, kept as auxiliary/uncertain cue for M3/M4!)
    faded_cue = (
        rs
        & suff_bg_any
        & (~white_cue)
        & (~colored_cue)
        & (max_dl >= float(cfg["faded_delta_L_min"]))
        & (l_ch >= float(cfg["faded_L_min"]))
        & (chroma <= float(cfg["white_chroma_max"]) + 4.0)
        & (max_zl >= float(cfg["faded_z_score_min"]))
    )

    paint_mask = white_cue | colored_cue
    uncertain_bg = rs & (~suff_bg_any)

    return {
        "lab": lab,
        "L": l_ch,
        "chroma": chroma,
        "grad_L": grad_l,
        "delta_L": max_dl,
        "delta_C": max_dc,
        "delta_E": max_de,
        "z_L": max_zl,
        "z_C": max_zc,
        "best_scale": best_sc,
        "sufficient_bg": suff_bg_any,
        "white_cue": white_cue,
        "colored_cue": colored_cue,
        "faded_cue": faded_cue,
        "paint_pixel_mask": paint_mask,
        "uncertain_bg_mask": uncertain_bg,
    }


def run_m2_candidate(
    raw_mask: np.ndarray,
    road_mask: np.ndarray,
    sidewalk_mask: np.ndarray,
    cielab_maps: dict[str, np.ndarray],
    gate_cfg: dict[str, Any],
) -> dict[str, Any]:
    """M2: Revised overlap gate + multi-scale CIELAB verification (strictly inside candidate)."""
    g = evaluate_revised_overlap_gate(raw_mask, road_mask, sidewalk_mask, gate_cfg)
    vm = g["verify_mask"]
    confirmed = vm & cielab_maps["paint_pixel_mask"]
    # Pixels in candidate lacking valid road background -> conservative UNCERTAIN (never assume asphalt!)
    uncertain = g["retain_uncertain_mask"] | (vm & cielab_maps["uncertain_bg_mask"])
    faded_pool = vm & cielab_maps["faded_cue"] & (~uncertain)
    return {
        **g,
        "confirmed_mask": confirmed,
        "uncertain_mask": uncertain,
        "faded_pool_mask": faded_pool,
        "final_mask": confirmed | uncertain,
    }


# ---------------------------------------------------------------------------
# Exp E (M3): 17-Feature Connected Component Geometry & 3-State Safety Policy
# ---------------------------------------------------------------------------


def _component_pca_and_box(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Compute PCA orientation (deg in [0, 180)), major/minor axis, elongation, min-rect area & aspect."""
    n = len(xs)
    if n <= 1:
        return 0.0, 1.0, 1.0, 1.0, 1.0, 1.0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    mean = pts.mean(axis=0, keepdims=True)
    centered = pts - mean
    cov = (centered.T @ centered) / float(n)
    evals, evecs = np.linalg.eigh(cov)
    # Largest eigenvalue is index 1
    l_min = max(float(evals[0]), 0.08)
    l_max = max(float(evals[1]), l_min)
    major = 4.0 * math.sqrt(l_max)
    minor = 4.0 * math.sqrt(l_min)
    elong = math.sqrt(l_max / l_min)

    v_maj = evecs[:, 1]
    theta_deg = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0]))) % 180.0

    # Oriented bounding box along PCA axes
    proj = centered @ evecs
    span_min = float(proj[:, 0].max() - proj[:, 0].min()) + 1.0
    span_maj = float(proj[:, 1].max() - proj[:, 1].min()) + 1.0
    mbb_area = max(span_maj * span_min, float(n))
    aspect = span_maj / max(span_min, 1.0)
    return theta_deg, major, minor, elong, mbb_area, aspect


def extract_and_classify_components(
    candidate_paint_mask: np.ndarray,
    candidate_faded_mask: np.ndarray,
    cielab_maps: dict[str, np.ndarray],
    road_sidewalk: np.ndarray,
    other_protected: np.ndarray,
    geom_cfg: dict[str, Any],
    *,
    source_cid: str = "all",
) -> list[dict[str, Any]]:
    """Extract 8-connected components and compute ALL 17 geometric + photometric features.

    Implements 3-state safety policy:
      - CONFIRMED_MARKING: elongated lines, crisp bars/crosswalks, colored paint, sharp symbols, curb paint.
      - UNCERTAIN: ambiguous medium/worn/curb-adjacent fragments without clear background evidence -> KEEP.
      - BORDERLINE_SMALL: small/faded candidate fragments dropped by geometry-only (M3),
                          eligible for rescue by spatial continuity (M4) or depth perspective (M6)!
      - CONFIRMED_BACKGROUND: isolated bright gravel speckles (area<=6, low elong/chroma) and
                              irregular low-sharpness asphalt/cobblestone/shadow blobs.
    """
    pm = np.asarray(candidate_paint_mask, dtype=bool)
    fm = np.asarray(candidate_faded_mask, dtype=bool)
    pool = pm | fm
    if not pool.any():
        return []

    h, w = pool.shape
    rs = np.asarray(road_sidewalk, dtype=bool)
    op = np.asarray(other_protected, dtype=bool)

    # Precompute distance transforms once per image call
    dist_road_bnd = ndimage.distance_transform_edt(rs) if rs.any() else np.zeros((h, w), dtype=np.float32)
    dist_other_prot = ndimage.distance_transform_edt(~op) if op.any() else np.full((h, w), 999.0, dtype=np.float32)

    struct8 = np.ones((3, 3), dtype=int)
    lbl, n_cc = ndimage.label(pool, structure=struct8)
    slices = ndimage.find_objects(lbl)

    lab = cielab_maps["lab"]
    dl_map = cielab_maps["delta_L"]
    dc_map = cielab_maps["delta_C"]
    de_map = cielab_maps["delta_E"]
    zl_map = cielab_maps["z_L"]
    grad_l = cielab_maps["grad_L"]
    white_m = cielab_maps["white_cue"]
    color_m = cielab_maps["colored_cue"]

    comps: list[dict[str, Any]] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = lbl[sl] == idx
        area = int(sub.sum())
        if area == 0:
            continue
        y0, x0 = int(sl[0].start), int(sl[1].start)
        ys_l, xs_l = np.nonzero(sub)
        ys = ys_l + y0
        xs = xs_l + x0

        # Check whether this CC has strong M2 paint support or faded-only support
        n_strong = int((pm[sl] & sub).sum())
        is_faded_only = n_strong == 0

        # 1-2. Area & Perimeter (8-connected boundary pixels)
        eroded = ndimage.binary_erosion(sub, structure=np.ones((3, 3), dtype=bool), border_value=0)
        bnd = sub & (~eroded)
        perimeter = float(max(int(bnd.sum()), 1))
        compactness = float(4.0 * math.pi * area) / float(max(perimeter * perimeter, 1.0))

        # 3-6, 15. PCA orientation, major/minor, elongation, rectangularity, aspect_ratio
        theta_deg, major, minor, elong, mbb_area, aspect = _component_pca_and_box(xs, ys)
        rectangularity = float(area) / float(max(mbb_area, 1.0))

        # 7. Solidity via ConvexHull (fast fallback for collinear / <4 pts)
        if area >= 4 and (xs.max() > xs.min()) and (ys.max() > ys.min()):
            try:
                pts_2d = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
                hull_area = float(ConvexHull(pts_2d).volume)  # in 2D, .volume == area
                solidity = min(1.0, float(area) / max(hull_area + 0.5 * perimeter, float(area)))
            except Exception:
                solidity = 1.0
        else:
            solidity = 1.0

        # 9-11. Distance transform -> local width, width_cv, and skeleton/medial-axis length proxy
        edt = ndimage.distance_transform_edt(np.pad(sub, 1, mode="constant", constant_values=0))[1:-1, 1:-1]
        edt_vals = edt[sub]
        # Medial ridge pixels: local maxima of EDT inside component
        edt_max_loc = ndimage.maximum_filter(edt, size=3)
        skel_mask = sub & (edt >= edt_max_loc - 1e-5) & (edt > 0)
        skel_len = float(max(int(skel_mask.sum()), 1))
        skel_radii = edt[skel_mask] if skel_mask.any() else edt_vals
        local_w_med = float(2.0 * np.median(skel_radii))
        local_w_mean = float(2.0 * np.mean(skel_radii))
        width_cv = float(np.std(skel_radii) / max(float(np.mean(skel_radii)), 1e-4)) if len(skel_radii) > 1 else 0.0

        # 12-14. Photometric consistency, contrast, boundary sharpness
        sub_lab = lab[sl][sub]
        color_std = float(np.sqrt(np.var(sub_lab[:, 0]) + np.var(sub_lab[:, 1]) + np.var(sub_lab[:, 2]))) if area > 1 else 0.0
        med_dl = float(np.median(dl_map[sl][sub]))
        med_dc = float(np.median(dc_map[sl][sub]))
        med_de = float(np.median(de_map[sl][sub]))
        med_zl = float(np.median(zl_map[sl][sub]))
        bg_contrast = max(med_dl, med_dc)
        # Boundary sharpness: median Sobel gradient along outer rim of component
        dil1 = ndimage.binary_dilation(sub, structure=np.ones((3, 3), dtype=bool)) & (~sub)
        rim = bnd | dil1
        bnd_sharp = float(np.median(grad_l[sl][rim])) if rim.any() else float(np.median(grad_l[sl][sub]))

        # 16-17. Distances from road boundary and other protected objects
        d_road_bnd = float(np.median(dist_road_bnd[sl][sub]))
        d_other_p = float(np.min(dist_other_prot[sl][sub]))

        # Endpoints along PCA major axis (for Exp F spatial continuity graph!)
        cx, cy = float(xs.mean()), float(ys.mean())
        rad = math.radians(theta_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        t_proj = (xs - cx) * ux + (ys - cy) * uy
        t_min, t_max = float(t_proj.min()), float(t_proj.max())
        ep0 = (cx + t_min * ux, cy + t_min * uy)
        ep1 = (cx + t_max * ux, cy + t_max * uy)
        mean_lab = (float(sub_lab[:, 0].mean()), float(sub_lab[:, 1].mean()), float(sub_lab[:, 2].mean()))

        frac_colored = float((color_m[sl] & sub).sum()) / float(area)
        frac_white = float((white_m[sl] & sub).sum()) / float(area)

        # --- 3-State Geometry + Photometric Safety Classification (Exp E) ---
        is_speckle = (
            (area <= 4 and elong < float(geom_cfg["speckle_max_elongation"]) and med_dc < float(geom_cfg["speckle_max_delta_C"]))
            or (
                area <= int(geom_cfg["speckle_max_area_px"])
                and elong < float(geom_cfg["speckle_max_elongation"])
                and med_dc < float(geom_cfg["speckle_max_delta_C"])
                and med_dl < float(geom_cfg["speckle_max_delta_L"])
            )
        )
        is_colored_paint = (
            area >= int(geom_cfg["confirmed_colored_min_area_px"])
            and med_dc >= float(geom_cfg["confirmed_colored_min_delta_C"])
            and frac_colored >= 0.35
        )
        is_curb_paint = (
            d_road_bnd <= float(geom_cfg["curb_boundary_dist_px"])
            and area >= 10
            and (med_dc >= 8.5 or (med_dl >= 16.0 and elong >= 1.9))
        )
        is_elongated_line = (
            area >= int(geom_cfg["confirmed_line_min_area_px"])
            and elong >= float(geom_cfg["confirmed_line_min_elongation"])
            and width_cv <= float(geom_cfg["confirmed_line_max_width_cv"])
            and (med_dl >= 13.0 or med_dc >= 8.5)
            and bnd_sharp >= 4.0
        )
        is_zebra_or_bar = (
            area >= int(geom_cfg["confirmed_bar_min_area_px"])
            and rectangularity >= float(geom_cfg["confirmed_bar_min_rectangularity"])
            and solidity >= float(geom_cfg["confirmed_bar_min_solidity"])
            and (med_dl >= 15.0 or med_dc >= 9.0)
            and bnd_sharp >= 4.5
        )
        is_sharp_symbol = (
            area >= int(geom_cfg["confirmed_symbol_min_area_px"])
            and med_dl >= float(geom_cfg["confirmed_symbol_min_delta_L"])
            and bnd_sharp >= float(geom_cfg["confirmed_symbol_min_sharpness"])
            and solidity >= 0.45
        )
        is_shadow_sun_blob = (
            area >= int(geom_cfg["bg_shadow_blob_min_area_px"])
            and elong < float(geom_cfg["bg_shadow_blob_max_elongation"])
            and rectangularity < float(geom_cfg["bg_shadow_blob_max_rectangularity"])
            and med_dc < float(geom_cfg["bg_shadow_blob_max_delta_C"])
            and bnd_sharp < float(geom_cfg["bg_shadow_blob_max_sharpness"])
        )
        is_irregular_texture = (
            (not is_colored_paint)
            and (not is_curb_paint)
            and med_dc < float(geom_cfg["bg_irregular_max_delta_C"])
            and elong < float(geom_cfg["bg_irregular_max_elongation"])
            and (
                solidity < float(geom_cfg["bg_irregular_max_solidity"])
                or bnd_sharp < float(geom_cfg["bg_irregular_max_sharpness"])
            )
            and med_dl < 24.0
        )

        if is_faded_only:
            # Faded-only components are not promoted by M2/M3 alone, only via M4 spatial or M6 depth!
            state_m3 = "BORDERLINE_SMALL" if (area >= 6 and (elong >= 2.0 or bnd_sharp >= 4.5)) else "CONFIRMED_BACKGROUND"
            struct_kind = "faded_fragment"
        elif is_speckle:
            state_m3 = "CONFIRMED_BACKGROUND"
            struct_kind = "isolated_speckle"
        elif is_colored_paint:
            state_m3 = "CONFIRMED_MARKING"
            struct_kind = "colored_paint"
        elif is_curb_paint:
            state_m3 = "CONFIRMED_MARKING"
            struct_kind = "painted_curb"
        elif is_elongated_line:
            state_m3 = "CONFIRMED_MARKING"
            struct_kind = "elongated_line"
        elif is_zebra_or_bar:
            state_m3 = "CONFIRMED_MARKING"
            struct_kind = "zebra_or_bar"
        elif is_sharp_symbol:
            state_m3 = "CONFIRMED_MARKING"
            struct_kind = "road_symbol"
        elif is_shadow_sun_blob:
            state_m3 = "CONFIRMED_BACKGROUND"
            struct_kind = "shadow_sunlight_blob"
        elif is_irregular_texture:
            state_m3 = "CONFIRMED_BACKGROUND"
            struct_kind = "irregular_asphalt_texture"
        elif area <= 35 and elong < 2.1 and med_dc < 9.0 and med_dl < 21.0:
            # Small borderline dashes/dots: dropped by geometry-only M3, rescuable by M4 spatial / M6 depth!
            state_m3 = "BORDERLINE_SMALL"
            struct_kind = "small_borderline_fragment"
        else:
            # Genuine ambiguity (complex shape, moderate contrast, worn large symbol): retain conservatively!
            state_m3 = "UNCERTAIN"
            struct_kind = "ambiguous_structure"

        comps.append({
            "comp_id": f"{source_cid}_c{idx:04d}",
            "slice": sl,
            "submask": sub,
            "area": area,
            "perimeter": perimeter,
            "pca_theta_deg": theta_deg,
            "major_axis": major,
            "minor_axis": minor,
            "elongation": elong,
            "solidity": solidity,
            "rectangularity": rectangularity,
            "compactness": compactness,
            "skeleton_len": skel_len,
            "local_width_med": local_w_med,
            "local_width_mean": local_w_mean,
            "width_cv": width_cv,
            "color_std": color_std,
            "bg_contrast_med": bg_contrast,
            "delta_L_med": med_dl,
            "delta_C_med": med_dc,
            "delta_E_med": med_de,
            "z_L_med": med_zl,
            "boundary_sharpness": bnd_sharp,
            "aspect_ratio": aspect,
            "dist_road_bnd": d_road_bnd,
            "dist_other_prot": d_other_p,
            "centroid": (cx, cy),
            "ep0": ep0,
            "ep1": ep1,
            "mean_lab": mean_lab,
            "frac_colored": frac_colored,
            "frac_white": frac_white,
            "is_faded_only": is_faded_only,
            "struct_kind": struct_kind,
            "state_m3": state_m3,
            "state_m4": state_m3,
            "state_m6": state_m3,
            "rescued_by_spatial": False,
            "rescued_by_depth": False,
            "graph_degree": 0,
            "graph_max_weight": 0.0,
        })

    return comps


def assemble_mask_from_components(
    components: list[dict[str, Any]],
    shape: tuple[int, int],
    state_key: str,
    keep_states: tuple[str, ...] = ("CONFIRMED_MARKING", "UNCERTAIN"),
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (confirmed_mask, uncertain_mask) from component states without gap bridging."""
    conf = np.zeros(shape, dtype=bool)
    unc = np.zeros(shape, dtype=bool)
    for c in components:
        st = c[state_key]
        if st not in keep_states:
            continue
        if st == "CONFIRMED_MARKING":
            conf[c["slice"]] |= c["submask"]
        elif st == "UNCERTAIN":
            unc[c["slice"]] |= c["submask"]
    return conf, unc


# ---------------------------------------------------------------------------
# Exp F (M4 & M2-S): Spatial Continuity & Structure Consistency Graph
# ---------------------------------------------------------------------------


def angle_diff_mod180(theta_a: float, theta_b: float) -> float:
    """Exact orientation difference modulo 180 degrees in [0, 90]."""
    d = abs(float(theta_a) - float(theta_b)) % 180.0
    return min(d, 180.0 - d)


def _min_endpoint_gap(c1: dict[str, Any], c2: dict[str, Any]) -> float:
    e1 = (c1["ep0"], c1["ep1"])
    e2 = (c2["ep0"], c2["ep1"])
    return min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in e1 for q in e2)


def apply_spatial_continuity_graph(
    components: list[dict[str, Any]],
    sp_cfg: dict[str, Any],
    *,
    source_state_key: str = "state_m3",
    target_state_key: str = "state_m4",
    depth_norm_by_cid: dict[str, float] | None = None,
    depth_sigma: float = 0.70,
) -> dict[str, Any]:
    """Build spatial graph G=(V,E) among marking components to rescue aligned small/dashed/zebra marks.

    Strictly verifies real candidate components: NEVER draws synthetic pixels across gaps.
    Supports:
      - Collinear dashed lines & curved lane continuations (orientation + perpendicular alignment + gap).
      - Parallel double lines & zebra crosswalk bars (parallel orientation + regular spacing).
      - Optional auxiliary perspective width-scale compatibility when depth_norm_by_cid is supplied.
    """
    n = len(components)
    for c in components:
        c[target_state_key] = c[source_state_key]
        c["rescued_by_spatial"] = False
        c["graph_degree"] = 0
        c["graph_max_weight"] = 0.0

    if n < 2:
        return {"n_nodes": n, "n_edges": 0, "n_rescued": 0, "edges": []}

    sig_th = float(sp_cfg["sigma_theta_deg"])
    relax_th = float(sp_cfg["curved_tangent_relax_deg"])
    max_perp_fac = float(sp_cfg["max_collinear_perp_factor"])
    max_perp_px = float(sp_cfg["max_collinear_perp_px"])
    max_gap_fac = float(sp_cfg["max_collinear_gap_factor"])
    max_gap_px = float(sp_cfg["max_collinear_gap_px"])
    par_dth = float(sp_cfg["parallel_max_dtheta_deg"])
    par_smin = float(sp_cfg["parallel_min_spacing_factor"])
    par_smax = float(sp_cfg["parallel_max_spacing_factor"])
    par_spx = float(sp_cfg["parallel_max_spacing_px"])
    sig_lab = float(sp_cfg["sigma_lab"])
    sig_w = float(sp_cfg["sigma_log_width"])
    min_w = float(sp_cfg["min_edge_weight"])
    min_cl = int(sp_cfg["min_peer_cluster_size"])

    # Only include non-speckle nodes in graph (avoid chaining 1-px gravel dots!)
    active_idxs = [
        i for i, c in enumerate(components)
        if c["struct_kind"] != "isolated_speckle"
        and c["struct_kind"] != "shadow_sunlight_blob"
        and c["area"] >= 4
    ]

    edges: list[tuple[int, int, float, str]] = []
    adj: dict[int, list[tuple[int, float]]] = {i: [] for i in active_idxs}

    # Pre-extract centroids for fast spatial distance culling
    for ai in range(len(active_idxs)):
        i = active_idxs[ai]
        ci = components[i]
        cxi, cyi = ci["centroid"]
        wi = max(ci["local_width_med"], 1.5)
        li = max(ci["major_axis"], 4.0)
        ti = ci["pca_theta_deg"]
        ui = (math.cos(math.radians(ti)), math.sin(math.radians(ti)))
        lab_i = ci["mean_lab"]

        for aj in range(ai + 1, len(active_idxs)):
            j = active_idxs[aj]
            cj = components[j]
            cxj, cyj = cj["centroid"]
            dx, dy = cxj - cxi, cyj - cyi
            cdist = math.hypot(dx, dy)
            if cdist > max_gap_px + 0.5 * (li + max(cj["major_axis"], 4.0)):
                continue

            wj = max(cj["local_width_med"], 1.5)
            lj = max(cj["major_axis"], 4.0)
            tj = cj["pca_theta_deg"]
            dtheta = angle_diff_mod180(ti, tj)

            # Appearance compatibility
            dlab = math.sqrt(sum((lab_i[k] - cj["mean_lab"][k]) ** 2 for k in range(3)))
            s_app = math.exp(-0.5 * (dlab / sig_lab) ** 2)

            # Scale compatibility (perspective-adjusted if depth supplied)
            if depth_norm_by_cid and ci["comp_id"] in depth_norm_by_cid and cj["comp_id"] in depth_norm_by_cid:
                di = max(depth_norm_by_cid[ci["comp_id"]], 0.08)
                dj = max(depth_norm_by_cid[cj["comp_id"]], 0.08)
                log_wr = math.log((wi / di) / max(wj / dj, 1e-4))
                s_scale = math.exp(-0.5 * (log_wr / depth_sigma) ** 2)
            else:
                log_wr = math.log(wi / wj)
                s_scale = math.exp(-0.5 * (log_wr / sig_w) ** 2)

            # Mode 1: Collinear dashed / curved continuation
            gap = _min_endpoint_gap(ci, cj)
            w_mean = 0.5 * (wi + wj)
            l_mean = 0.5 * (li + lj)
            gap_lim = min(max_gap_px, max(28.0, max_gap_fac * max(l_mean, w_mean)))
            perp_lim = min(max_perp_px, max(6.0, max_perp_fac * w_mean))

            # Direction between centroids
            pair_angle = math.degrees(math.atan2(dy, dx)) % 180.0 if cdist > 1e-3 else ti
            # Small isotropic dots (<1.8 elong) don't have reliable own orientation; borrow pair direction
            dth_eff = dtheta if (ci["elongation"] >= 1.8 and cj["elongation"] >= 1.8) else min(
                angle_diff_mod180(ti if ci["elongation"] >= 1.8 else pair_angle, pair_angle),
                angle_diff_mod180(tj if cj["elongation"] >= 1.8 else pair_angle, pair_angle),
            )
            # Perpendicular offset from i's axis (or j's axis if j is longer)
            ref_u = ui if li >= lj else (math.cos(math.radians(tj)), math.sin(math.radians(tj)))
            perp_dist = abs(-ref_u[1] * dx + ref_u[0] * dy)

            s_col = 0.0
            if gap <= gap_lim and perp_dist <= perp_lim and dth_eff <= relax_th:
                s_ori = math.exp(-0.5 * (dth_eff / sig_th) ** 2)
                s_ali = math.exp(-0.5 * (perp_dist / max(perp_lim * 0.5, 2.0)) ** 2) * math.exp(
                    -0.5 * (gap / max(gap_lim * 0.7, 10.0)) ** 2
                )
                s_col = s_ori * s_ali * s_app * s_scale

            # Mode 2: Parallel double lines / zebra crosswalk bars
            s_par = 0.0
            if (
                ci["elongation"] >= 1.8
                and cj["elongation"] >= 1.8
                and dtheta <= par_dth
            ):
                along_dist = abs(ref_u[0] * dx + ref_u[1] * dy)
                if (
                    par_smin * w_mean <= perp_dist <= min(par_spx, par_smax * w_mean)
                    and along_dist <= max(l_mean * 1.2, 20.0)
                ):
                    s_ori_p = math.exp(-0.5 * (dtheta / max(par_dth * 0.6, 5.0)) ** 2)
                    s_par = s_ori_p * s_app * s_scale * 0.90

            w_edge = max(s_col, s_par)
            if w_edge >= min_w:
                ekind = "collinear" if s_col >= s_par else "parallel"
                edges.append((i, j, w_edge, ekind))
                adj[i].append((j, w_edge))
                adj[j].append((i, w_edge))

    for i, nbrs in adj.items():
        components[i]["graph_degree"] = len(nbrs)
        components[i]["graph_max_weight"] = max((w for _, w in nbrs), default=0.0)

    # Connected components of graph G to identify peer clusters (e.g., 3+ aligned small dashes/zebra bars)
    visited: set[int] = set()
    n_rescued = 0
    for i in active_idxs:
        if i in visited:
            continue
        stack = [i]
        cluster = []
        visited.add(i)
        while stack:
            u = stack.pop()
            cluster.append(u)
            for v, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)

        has_confirmed = any(components[u][source_state_key] == "CONFIRMED_MARKING" for u in cluster)
        strong_peer_cluster = len(cluster) >= min_cl
        if has_confirmed or strong_peer_cluster:
            for u in cluster:
                st0 = components[u][source_state_key]
                if st0 in ("BORDERLINE_SMALL", "UNCERTAIN"):
                    components[u][target_state_key] = "CONFIRMED_MARKING"
                    components[u]["rescued_by_spatial"] = True
                    n_rescued += 1

    return {"n_nodes": len(active_idxs), "n_edges": len(edges), "n_rescued": n_rescued, "edges": edges}


# ---------------------------------------------------------------------------
# Exp G (M5 & M0-D): Adaptive Component-Width Dilation (Marking Branch Only)
# ---------------------------------------------------------------------------


def apply_adaptive_marking_dilation(
    components: list[dict[str, Any]],
    uncertain_extra_mask: np.ndarray,
    shape: tuple[int, int],
    r_original: int,
    alpha: float,
    state_key: str,
    *,
    min_radius_confirmed: int = 1,
    uncertain_retains_original: bool = True,
    fixed_radius_override: int | None = None,
) -> dict[str, Any]:
    """Component-width-adaptive circular dilation exclusively on the road-marking branch.

    r_i = clip(round(alpha * w_i), min_radius_confirmed, r_original) for CONFIRMED_MARKING.
    UNCERTAIN components retain r_original conservatively.
    """
    h, w = shape
    by_r: dict[int, np.ndarray] = {}
    core_mask = np.zeros((h, w), dtype=bool)
    radii_used: list[int] = []

    for c in components:
        st = c[state_key]
        if st not in ("CONFIRMED_MARKING", "UNCERTAIN"):
            continue
        core_mask[c["slice"]] |= c["submask"]
        if fixed_radius_override is not None:
            r_i = int(fixed_radius_override)
        elif st == "UNCERTAIN" and uncertain_retains_original:
            r_i = int(r_original)
        else:
            r_i = int(np.clip(round(float(alpha) * float(c["local_width_med"])), min_radius_confirmed, r_original))
        radii_used.append(r_i)
        if r_i not in by_r:
            by_r[r_i] = np.zeros((h, w), dtype=bool)
        by_r[r_i][c["slice"]] |= c["submask"]

    if uncertain_extra_mask.any():
        r_u = int(fixed_radius_override) if fixed_radius_override is not None else int(r_original)
        core_mask |= uncertain_extra_mask
        if r_u not in by_r:
            by_r[r_u] = np.zeros((h, w), dtype=bool)
        by_r[r_u] |= uncertain_extra_mask

    dilated = np.zeros((h, w), dtype=bool)
    for r_val, m_r in by_r.items():
        dilated |= circular_dilate(m_r, r_val)

    core_px = int(core_mask.sum())
    dil_px = int(dilated.sum())
    return {
        "core_mask": core_mask,
        "dilated_mask": dilated,
        "core_px": core_px,
        "dilated_px": dil_px,
        "amplification_ratio": float(dil_px) / float(max(core_px, 1)) if core_px > 0 else 1.0,
        "mean_radius_px": float(np.mean(radii_used)) if radii_used else 0.0,
    }


def apply_m0_d_adaptive_dilation_only(
    orig_marking_filtered: np.ndarray,
    r_original: int,
    alpha: float,
    min_radius: int = 1,
) -> dict[str, Any]:
    """M0-D Control: preserve M0 marking classification 100%, apply adaptive dilation only."""
    m = np.asarray(orig_marking_filtered, dtype=bool)
    if not m.any():
        return {"core_mask": m, "dilated_mask": m.copy(), "core_px": 0, "dilated_px": 0, "amplification_ratio": 1.0, "mean_radius_px": 0.0}
    lbl, n_cc = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
    slices = ndimage.find_objects(lbl)
    by_r: dict[int, np.ndarray] = {}
    radii: list[int] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = lbl[sl] == idx
        edt = ndimage.distance_transform_edt(np.pad(sub, 1, mode="constant", constant_values=0))[1:-1, 1:-1]
        w_est = float(2.0 * np.median(edt[sub]))
        r_i = int(np.clip(round(float(alpha) * w_est), min_radius, r_original))
        radii.append(r_i)
        if r_i not in by_r:
            by_r[r_i] = np.zeros_like(m)
        by_r[r_i][sl] |= sub
    dil = np.zeros_like(m)
    for rv, mr in by_r.items():
        dil |= circular_dilate(mr, rv)
    cpx, dpx = int(m.sum()), int(dil.sum())
    return {
        "core_mask": m, "dilated_mask": dil, "core_px": cpx, "dilated_px": dpx,
        "amplification_ratio": float(dpx) / float(max(cpx, 1)),
        "mean_radius_px": float(np.mean(radii)) if radii else 0.0,
    }


# ---------------------------------------------------------------------------
# Exp H (M6): Auxiliary Depth-Aware Perspective Consistency (Fallback to M5)
# ---------------------------------------------------------------------------


def check_depth_reliability(depth_raw: np.ndarray | None, road_mask: np.ndarray, min_corr: float = 0.25) -> dict[str, Any]:
    """Verify Depth Anything V2 relative inverse depth validity on road (higher = closer -> higher y)."""
    if depth_raw is None:
        return {"reliable": False, "reason": "depth_missing", "y_corr": float("nan"), "d_norm": None}
    d = np.asarray(depth_raw, dtype=np.float32)
    if not np.isfinite(d).all():
        return {"reliable": False, "reason": "nonfinite_depth", "y_corr": float("nan"), "d_norm": None}
    r = np.asarray(road_mask, dtype=bool)
    if int(r.sum()) < 200:
        return {"reliable": False, "reason": "insufficient_road_px", "y_corr": float("nan"), "d_norm": None}
    ys, _ = np.nonzero(r)
    dv = d[r]
    p2, p98 = float(np.percentile(dv, 2)), float(np.percentile(dv, 98))
    if p98 - p2 <= 1e-5:
        return {"reliable": False, "reason": "degenerate_depth_range", "y_corr": 0.0, "d_norm": None}
    # Check correlation with vertical coordinate y (for inverse depth, bottom of road y=H has higher depth value)
    yv = ys.astype(np.float64)
    dv64 = dv.astype(np.float64)
    yv -= yv.mean()
    dv64 -= dv64.mean()
    denom = math.sqrt(float((yv * yv).sum() * (dv64 * dv64).sum()))
    corr = float((yv * dv64).sum()) / denom if denom > 1e-9 else 0.0
    if abs(corr) < float(min_corr):
        return {"reliable": False, "reason": f"weak_road_plane_corr:{corr:.3f}", "y_corr": corr, "d_norm": None}
    # Orient so d_norm in [0, 1] is strictly higher = closer to camera
    d_oriented = d if corr > 0 else -d
    lo, hi = float(np.percentile(d_oriented[r], 2)), float(np.percentile(d_oriented[r], 98))
    d_norm = np.clip((d_oriented - lo) / max(hi - lo, 1e-5), 0.0, 1.0).astype(np.float32)
    return {"reliable": True, "reason": "ok", "y_corr": abs(corr), "d_norm": d_norm}


def apply_depth_aware_consistency(
    components: list[dict[str, Any]],
    depth_raw: np.ndarray | None,
    road_mask: np.ndarray,
    sp_cfg: dict[str, Any],
    depth_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Exp H: Auxiliary perspective width consistency + distant small-marking rescue.

    Strictly additive auxiliary evidence on top of M4/M5: NEVER removes confirmed markings on depth alone.
    Deterministically falls back to M5 if depth is unavailable or unreliable.
    """
    for c in components:
        c["state_m6"] = c["state_m4"]
        c["rescued_by_depth"] = False

    rel = check_depth_reliability(depth_raw, road_mask, float(depth_cfg["min_road_depth_y_corr"]))
    if not rel["reliable"]:
        return {"fallback_to_m5": True, "reason": rel["reason"], "y_corr": rel["y_corr"], "n_depth_rescued": 0}

    d_norm = rel["d_norm"]
    depth_by_cid: dict[str, float] = {}
    for c in components:
        depth_by_cid[c["comp_id"]] = float(np.median(d_norm[c["slice"]][c["submask"]]))

    # Re-evaluate spatial continuity graph with perspective-normalized width ratio w/d_norm
    sp_depth = apply_spatial_continuity_graph(
        components, sp_cfg,
        source_state_key="state_m3", target_state_key="state_m6",
        depth_norm_by_cid=depth_by_cid,
        depth_sigma=float(depth_cfg["perspective_scale_sigma"]),
    )
    # Never downgrade any component already confirmed/uncertain in M4!
    n_rescued = 0
    dist_q = float(depth_cfg["distant_depth_quantile_max"])
    min_dl = float(depth_cfg["distant_rescue_min_delta_L"])
    min_a = int(depth_cfg["distant_rescue_min_area_px"])
    max_w = float(depth_cfg["distant_rescue_max_width_px"])

    for c in components:
        if c["state_m4"] in ("CONFIRMED_MARKING", "UNCERTAIN") and c["state_m6"] not in ("CONFIRMED_MARKING", "UNCERTAIN"):
            c["state_m6"] = c["state_m4"]
        elif c["state_m4"] not in ("CONFIRMED_MARKING", "UNCERTAIN") and c["state_m6"] == "CONFIRMED_MARKING":
            c["rescued_by_depth"] = True
            n_rescued += 1

        # Distant small-marking perspective rescue (thin distant stripes near horizon shrink to 4-20 px)
        if c["state_m6"] == "BORDERLINE_SMALL":
            d_c = depth_by_cid[c["comp_id"]]
            if (
                d_c <= dist_q
                and c["area"] >= min_a
                and c["local_width_med"] <= max_w
                and (c["delta_L_med"] >= min_dl or c["delta_C_med"] >= 8.5)
                and (c["elongation"] >= 1.7 or c["boundary_sharpness"] >= 4.8)
            ):
                c["state_m6"] = "CONFIRMED_MARKING"
                c["rescued_by_depth"] = True
                n_rescued += 1

    return {
        "fallback_to_m5": False,
        "reason": "ok",
        "y_corr": rel["y_corr"],
        "n_depth_rescued": n_rescued,
        "n_depth_edges": sp_depth["n_edges"],
    }


# ---------------------------------------------------------------------------
# Full Unified Marking Refinement Pipeline (Produces M0..M6 + M0-D, M2-S, M0-U)
# ---------------------------------------------------------------------------


def run_all_marking_variants_on_slot(
    rgb_x: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    raw_marking_masks_by_rid: dict[str, np.ndarray],
    road_only_mask: np.ndarray,
    sidewalk_only_mask: np.ndarray,
    provenance: dict[str, Any],
    depth_raw: np.ndarray | None,
    cfg: dict[str, Any],
    *,
    override_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Stage 1 road-marking masks (pre-dilation & post-dilation) for all 10 variants."""
    h, w = rgb_x.shape[:2]
    r_t1 = int(provenance["r_t1"])
    non_ui = ~provenance["P_UI"]
    rs = (road_only_mask | sidewalk_only_mask) & non_ui

    gate_cfg = {**cfg["experiment_c_overlap_gate"], **(override_cfg.get("gate", {}) if override_cfg else {})}
    lab_cfg = {**cfg["experiment_d_multiscale_cielab"], **(override_cfg.get("lab", {}) if override_cfg else {})}
    geom_cfg = {**cfg["experiment_e_cc_geometry"], **(override_cfg.get("geom", {}) if override_cfg else {})}
    sp_cfg = {**cfg["experiment_f_spatial_continuity"], **(override_cfg.get("spatial", {}) if override_cfg else {})}
    dil_cfg = {**cfg["experiment_g_adaptive_dilation"], **(override_cfg.get("dilation", {}) if override_cfg else {})}
    dep_cfg = {**cfg["experiment_h_depth_consistency"], **(override_cfg.get("depth", {}) if override_cfg else {})}

    # Background exclusion: UI | other T1 | non-editable T2/T3
    bg_excl = provenance["P_UI"] | provenance["P_other_T1"] | provenance["P_non_edit_T23"]
    cielab = compute_multiscale_cielab_maps(rgb_x, rs, bg_excl, lab_cfg)

    m1_core = np.zeros((h, w), dtype=bool)
    m2_conf = np.zeros((h, w), dtype=bool)
    m2_unc = np.zeros((h, w), dtype=bool)
    m2_faded = np.zeros((h, w), dtype=bool)

    for row, mask in zip(s1_rows, s1_masks, strict=True):
        if not is_marking_candidate_row(row):
            continue
        rid = str(row["region_id"])
        raw_m = raw_marking_masks_by_rid.get(rid, np.asarray(mask, dtype=bool))
        if not raw_m.any():
            raw_m = box_mask(row["box_xyxy"], (h, w))
        raw_m = raw_m & non_ui

        r_m1 = run_m1_candidate(raw_m, road_only_mask & non_ui, sidewalk_only_mask & non_ui, rgb_x, gate_cfg)
        m1_core |= r_m1["final_mask"]

        r_m2 = run_m2_candidate(raw_m, road_only_mask & non_ui, sidewalk_only_mask & non_ui, cielab, gate_cfg)
        m2_conf |= r_m2["confirmed_mask"]
        m2_unc |= r_m2["uncertain_mask"]
        m2_faded |= r_m2["faded_pool_mask"]

    # Exp E (M3): Geometry over M2 paint + faded pool (faded only rescuable by M4/M6)
    other_prot = provenance["P_other_T1"] | provenance["P_non_edit_T23"] | provenance["P_dense"]
    comps = extract_and_classify_components(m2_conf, m2_faded, cielab, rs, other_prot, geom_cfg)
    m3_conf, m3_unc_cc = assemble_mask_from_components(comps, (h, w), "state_m3")
    m3_unc = m2_unc | m3_unc_cc

    # Exp F (M4): Spatial continuity over M3 components
    sp_res = apply_spatial_continuity_graph(comps, sp_cfg, source_state_key="state_m3", target_state_key="state_m4")
    m4_conf, m4_unc_cc = assemble_mask_from_components(comps, (h, w), "state_m4")
    m4_unc = m2_unc | m4_unc_cc

    # Control M2-S: Spatial continuity directly on M2 without full M3 geometry filtering
    # (Mark all non-faded M2 CCs >6 px as UNCERTAIN and promote via spatial graph; drop unlinked speckles <=6px)
    for c in comps:
        c["state_m2s_in"] = "CONFIRMED_MARKING" if (not c["is_faded_only"] and c["area"] > 12) else (
            "BORDERLINE_SMALL" if not c["is_faded_only"] else "CONFIRMED_BACKGROUND"
        )
    sp_m2s = apply_spatial_continuity_graph(comps, sp_cfg, source_state_key="state_m2s_in", target_state_key="state_m2s_out")
    m2s_conf, m2s_unc_cc = assemble_mask_from_components(comps, (h, w), "state_m2s_out")
    m2s_unc = m2_unc | m2s_unc_cc

    # Exp G (M5): Adaptive dilation on M4
    alpha = float(dil_cfg["alpha_primary"])
    min_r = int(dil_cfg["min_radius_confirmed"])
    unc_orig = bool(dil_cfg["uncertain_retains_original_radius"])
    m5_dil_info = apply_adaptive_marking_dilation(
        comps, m2_unc, (h, w), r_t1, alpha, "state_m4",
        min_radius_confirmed=min_r, uncertain_retains_original=unc_orig,
    )

    # Exp H (M6): Depth-aware consistency + adaptive dilation
    depth_res = apply_depth_aware_consistency(comps, depth_raw, road_only_mask & non_ui, sp_cfg, dep_cfg)
    m6_dil_info = apply_adaptive_marking_dilation(
        comps, m2_unc, (h, w), r_t1, alpha, "state_m6",
        min_radius_confirmed=min_r, uncertain_retains_original=unc_orig,
    )

    # Control M0-D: Original M0 classification + adaptive dilation only
    m0d_dil_info = apply_m0_d_adaptive_dilation_only(provenance["P_marking_filtered"] & non_ui, r_t1, alpha, min_r)

    # Assemble dilated marking masks for all 10 variants (strictly clipped to non_ui)
    variants_marking_core: dict[str, np.ndarray] = {
        "M0": provenance["P_marking_filtered"] & non_ui,
        "M1": m1_core & non_ui,
        "M2": (m2_conf | m2_unc) & non_ui,
        "M3": (m3_conf | m3_unc) & non_ui,
        "M4": (m4_conf | m4_unc) & non_ui,
        "M5": m5_dil_info["core_mask"] & non_ui,
        "M6": m6_dil_info["core_mask"] & non_ui,
        "M0-D": m0d_dil_info["core_mask"] & non_ui,
        "M2-S": (m2s_conf | m2s_unc) & non_ui,
        "M0-U": np.zeros((h, w), dtype=bool),
    }
    variants_marking_dilated: dict[str, np.ndarray] = {
        "M0": provenance["P_marking_dilated"] & non_ui,
        "M1": circular_dilate(m1_core, r_t1) & non_ui,
        "M2": circular_dilate(m2_conf | m2_unc, r_t1) & non_ui,
        "M3": circular_dilate(m3_conf | m3_unc, r_t1) & non_ui,
        "M4": circular_dilate(m4_conf | m4_unc, r_t1) & non_ui,
        "M5": m5_dil_info["dilated_mask"] & non_ui,
        "M6": m6_dil_info["dilated_mask"] & non_ui,
        "M0-D": m0d_dil_info["dilated_mask"] & non_ui,
        "M2-S": circular_dilate(m2s_conf | m2s_unc, r_t1) & non_ui,
        "M0-U": np.zeros((h, w), dtype=bool),
    }

    return {
        "variants_marking_core": variants_marking_core,
        "variants_marking_dilated": variants_marking_dilated,
        "cielab": cielab,
        "components": comps,
        "spatial_res": sp_res,
        "m2s_spatial_res": sp_m2s,
        "m5_dilation_info": m5_dil_info,
        "m6_dilation_info": m6_dil_info,
        "m0d_dilation_info": m0d_dil_info,
        "depth_res": depth_res,
        "m2_uncertain_mask": m2_unc,
        "m4_confirmed_mask": m4_conf,
        "m4_uncertain_mask": m4_unc,
    }


def rebuild_stage1_for_variant(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    variant_marking_core: np.ndarray,
    variant_marking_dilated: np.ndarray,
    provenance: dict[str, Any],
    ui_u0: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Construct authentic Stage 1 (rows, masks, prot_seg) for downstream Stage 2 recomputation.

    Preserves EVERY non-marking T1/T2/T3/scene mask untouched, replaces ONLY the road-marking T1
    branch with the variant's verified marking mask, and reconstructs prot_seg using independent
    P_other_T1 | variant_marking_dilated | ui_u0 (guaranteeing P_other_T1 loss == 0 px!).
    """
    h, w = ui_u0.shape
    new_rows: list[dict[str, Any]] = []
    new_masks: list[np.ndarray] = []
    for row, mask in zip(s1_rows, s1_masks, strict=True):
        if is_marking_candidate_row(row):
            continue
        new_rows.append(dict(row))
        new_masks.append(np.asarray(mask, dtype=bool))

    mc = np.asarray(variant_marking_core, dtype=bool)
    if mc.any():
        ys, xs = np.nonzero(mc)
        new_rows.append({
            "region_id": "m_refined_0000",
            "tier": "T1",
            "semantic_label": "road marking",
            "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
            "detector_score": 1.0,
            "empty_mask_action": "none",
            "mask_pixels": int(mc.sum()),
        })
        new_masks.append(mc)

    prot_seg_new = (
        np.asarray(ui_u0, dtype=bool)
        | provenance["P_other_T1"]
        | np.asarray(variant_marking_dilated, dtype=bool)
    )
    stacked = np.stack(new_masks, axis=0) if new_masks else np.empty((0, h, w), dtype=bool)
    return new_rows, stacked, prot_seg_new


# ---------------------------------------------------------------------------
# Exp A5: Deterministic Synthetic Controlled Test Suite (Zero SD)
# ---------------------------------------------------------------------------


def _draw_line_mask(h: int, w: int, p0: tuple[int, int], p1: tuple[int, int], width: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).line([p0, p1], fill=255, width=max(1, int(width)))
    return np.asarray(im, dtype=np.uint8) > 0


def run_synthetic_controlled_suite(
    cfg: dict[str, Any],
    out_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministic synthetic benchmark testing core filter_road_marking vs M1-M6 across 20 controlled scenarios."""
    h, w = 256, 384
    rng = np.random.default_rng(42)
    r_dil = 3  # Same radius as 1536x662 native images

    def _base_asphalt() -> np.ndarray:
        img = np.full((h, w, 3), [78, 80, 84], dtype=np.int16)
        noise = rng.integers(-4, 5, size=(h, w, 3))
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    cases: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    full_road = np.ones((h, w), dtype=bool)

    # 1-6. Candidate road coverage bypass test (1%, 5%, 10%, 25%, 50%, 75% pure asphalt candidate)
    for frac_pct in (1, 5, 10, 25, 50, 75):
        rgb = _base_asphalt()
        cw = max(8, int(round(math.sqrt(frac_pct / 100.0) * w)))
        ch = max(8, int(round(math.sqrt(frac_pct / 100.0) * h)))
        cand = np.zeros((h, w), dtype=bool)
        cand[20 : min(h, 20 + ch), 20 : min(w, 20 + cw)] = True
        gt = np.zeros((h, w), dtype=bool)
        cases.append((f"bypass_asphalt_{frac_pct:02d}pct", "bypass_gate", rgb, full_road, cand, gt))

    # 7-13. White line widths (1, 3, 5, 9, 16, 32, 48, 64 px)
    for lw in (1, 3, 5, 9, 16, 32, 48, 64):
        rgb = _base_asphalt()
        gt = np.zeros((h, w), dtype=bool)
        y0 = h // 2 - lw // 2
        gt[max(0, y0) : min(h, y0 + lw), 40 : w - 40] = True
        rgb[gt] = [232, 234, 236]
        cases.append((f"white_width_{lw:02d}px", "width_sweep", rgb, full_road, full_road.copy(), gt))

    # 14. Diagonal & curved white markings
    rgb = _base_asphalt()
    gt = _draw_line_mask(h, w, (30, 220), (350, 40), 6)
    xs_c = np.arange(50, 330)
    ys_c = np.clip((180 + 35 * np.sin((xs_c - 50) / 55.0)).astype(int), 5, h - 6)
    for xk, yk in zip(xs_c, ys_c):
        gt[yk - 2 : yk + 3, xk - 1 : xk + 2] = True
    rgb[gt] = [230, 232, 235]
    cases.append(("diagonal_and_curved", "geometry", rgb, full_road, full_road.copy(), gt))

    # 15. Double yellow + dashed white lane
    rgb = _base_asphalt()
    gt_y = _draw_line_mask(h, w, (30, 70), (350, 70), 5) | _draw_line_mask(h, w, (30, 82), (350, 82), 5)
    gt_w = np.zeros((h, w), dtype=bool)
    for x0 in range(30, 340, 45):
        gt_w[150:155, x0 : x0 + 22] = True
    rgb[gt_y] = [225, 195, 55]
    rgb[gt_w] = [230, 230, 232]
    cases.append(("double_yellow_and_dashed", "spatial_structure", rgb, full_road, full_road.copy(), gt_y | gt_w))

    # 16. Zebra crossing (wide 18px bars)
    rgb = _base_asphalt()
    gt = np.zeros((h, w), dtype=bool)
    for y0 in range(40, 220, 34):
        gt[y0 : y0 + 18, 90:290] = True
    rgb[gt] = [230, 232, 234]
    cases.append(("zebra_crossing_18px", "wide_periodic", rgb, full_road, full_road.copy(), gt))

    # 17. Arrow symbol + colored teal/green bike lane
    rgb = _base_asphalt()
    gt_a = _draw_line_mask(h, w, (100, 190), (100, 90), 8) | _draw_line_mask(h, w, (100, 90), (80, 120), 6) | _draw_line_mask(h, w, (100, 90), (120, 120), 6)
    gt_c = np.zeros((h, w), dtype=bool)
    gt_c[40:220, 250:295] = True
    rgb[gt_a] = [230, 232, 234]
    rgb[gt_c] = [48, 152, 138]  # Hue-agnostic teal bike/track lane!
    cases.append(("arrow_and_colored_lane", "colored_symbol", rgb, full_road, full_road.copy(), gt_a | gt_c))

    # 18. 200 isolated bright gravel speckles (verifying 29x circular dilation amplification -> 5,800 px!)
    rgb = _base_asphalt()
    sp_pts = []
    gy, gx = np.meshgrid(np.arange(12, h - 12, 16), np.arange(12, w - 12, 18))
    coords = list(zip(gy.ravel(), gx.ravel()))[:200]
    for yy, xx in coords:
        rgb[yy, xx] = [235, 235, 235]
        sp_pts.append((yy, xx))
    cases.append(("isolated_200_speckles", "dilation_amplification", rgb, full_road, full_road.copy(), np.zeros((h, w), dtype=bool)))

    # 19. Random gravel texture noise
    rgb = _base_asphalt()
    g_noise = rng.integers(-26, 27, size=(h, w))
    rgb = np.clip(rgb.astype(np.int16) + g_noise[..., None], 0, 255).astype(np.uint8)
    cases.append(("gravel_high_texture", "noise_rejection", rgb, full_road, full_road.copy(), np.zeros((h, w), dtype=bool)))

    # 20. Shadow & sunlit dapple patch + white dashed line crossing shadow
    rgb = _base_asphalt()
    rgb[:, : w // 2] = np.clip(rgb[:, : w // 2].astype(np.int16) - 32, 0, 255).astype(np.uint8)
    # Soft sunlit patch on shaded side
    yy_g, xx_g = np.ogrid[:h, :w]
    dapple = ((yy_g - 150) ** 2 + (xx_g - 100) ** 2) <= 28 ** 2
    rgb[dapple] = np.clip(rgb[dapple].astype(np.int16) + 28, 0, 255).astype(np.uint8)
    gt = np.zeros((h, w), dtype=bool)
    for x0 in range(25, 355, 42):
        gt[65:70, x0 : x0 + 20] = True
    rgb[gt] = np.clip(rgb[gt].astype(np.int16) + 120, 0, 255).astype(np.uint8)
    cases.append(("shadow_dapple_and_dashed", "shadow_robustness", rgb, full_road, full_road.copy(), gt))

    # 21. Faded distant perspective dashes
    rgb = _base_asphalt()
    gt = np.zeros((h, w), dtype=bool)
    for k, y0 in enumerate([35, 55, 82, 118, 165, 215]):
        lw_k = max(2, 2 + k)
        lh_k = max(6, 6 + 3 * k)
        gt[y0 : min(h, y0 + lh_k), w // 2 - lw_k // 2 : w // 2 + (lw_k + 1) // 2] = True
    rgb[gt] = [128, 130, 134]  # Faded (~+50 RGB -> ~+18 L*)
    cases.append(("faded_perspective_dashes", "perspective_faded", rgb, full_road, full_road.copy(), gt))

    results: list[dict[str, Any]] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for cname, group, rgb, road, cand, gt in cases:
        # Core baseline M0 (filter_road_marking + circular dilation r=3)
        m0_filt, act0 = filter_road_marking(None, cand, road, rgb)
        m0_dil = circular_dilate(m0_filt, r_dil)

        # Our M1..M5 pipeline
        fake_rows = [{"region_id": "s0000", "tier": "T1", "semantic_label": "road marking", "box_xyxy": [0, 0, w, h], "detector_score": 0.9}]
        fake_masks = np.stack([m0_filt], axis=0)
        empty_m = np.zeros((h, w), dtype=bool)
        prov = {
            "r_t1": r_dil,
            "P_marking_raw": cand,
            "P_marking_filtered": m0_filt,
            "P_marking_dilated": m0_dil,
            "P_other_T1": empty_m,
            "P_non_edit_T23": empty_m,
            "P_dense": empty_m,
            "P_G3": empty_m,
            "P_UI": empty_m,
            "P_immutable": empty_m,
        }
        res = run_all_marking_variants_on_slot(
            rgb, fake_rows, fake_masks, {"s0000": cand}, road, empty_m, prov, None, cfg,
        )

        gt_px = int(gt.sum())
        bg = ~gt
        bg_px = int(bg.sum())
        row_out: dict[str, Any] = {
            "case_id": cname,
            "group": group,
            "gt_px": gt_px,
            "cand_px": int(cand.sum()),
            "core_action": act0,
            "m0_filt_px": int(m0_filt.sum()),
            "m0_dil_px": int(m0_dil.sum()),
            "m0_amp_ratio": round(float(m0_dil.sum()) / float(max(int(m0_filt.sum()), 1)), 2),
        }
        for v in ("M0", "M1", "M2", "M3", "M4", "M5"):
            vm = res["variants_marking_dilated"][v]
            vc = res["variants_marking_core"][v]
            rec = float((vm & gt).sum()) / float(gt_px) if gt_px > 0 else float("nan")
            rec_core = float((vc & gt).sum()) / float(gt_px) if gt_px > 0 else float("nan")
            fp_px = int((vm & bg).sum())
            fp_core = int((vc & bg).sum())
            _, n_cc = ndimage.label(vm, structure=np.ones((3, 3), dtype=int))
            row_out[f"{v}_recall"] = round(rec, 4) if math.isfinite(rec) else ""
            row_out[f"{v}_core_recall"] = round(rec_core, 4) if math.isfinite(rec_core) else ""
            row_out[f"{v}_fp_px"] = fp_px
            row_out[f"{v}_core_fp_px"] = fp_core
            row_out[f"{v}_cc"] = int(n_cc)
        results.append(row_out)

        if out_dir is not None and cname in (
            "bypass_asphalt_10pct", "white_width_32px", "double_yellow_and_dashed",
            "zebra_crossing_18px", "arrow_and_colored_lane", "isolated_200_speckles",
            "gravel_high_texture", "shadow_dapple_and_dashed", "faded_perspective_dashes",
        ):
            # Render 4-panel visual proof: Original RGB | M0 Dilated | M2 CIELAB | M5 Final
            panels = []
            for p_lbl, m_ov, col in [
                ("RGB + GT", gt, (46, 204, 113)),
                (f"M0 ({int(m0_dil.sum())}px)", m0_dil, (231, 76, 60)),
                (f"M2 ({int(res['variants_marking_dilated']['M2'].sum())}px)", res["variants_marking_dilated"]["M2"], (241, 196, 15)),
                (f"M5 ({int(res['variants_marking_dilated']['M5'].sum())}px)", res["variants_marking_dilated"]["M5"], (52, 152, 219)),
            ]:
                arr = rgb.copy().astype(np.float32)
                arr[m_ov] = 0.45 * arr[m_ov] + 0.55 * np.array(col, dtype=np.float32)
                im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                dr = ImageDraw.Draw(im)
                dr.rectangle([(0, 0), (w, 18)], fill=(18, 22, 30))
                dr.text((6, 3), f"{cname} | {p_lbl}", fill=(240, 244, 248))
                panels.append(im)
            strip = Image.new("RGB", (w * 4, h), (15, 18, 24))
            for idx_p, im in enumerate(panels):
                strip.paste(im, (idx_p * w, 0))
            strip.save(out_dir / f"synth_{cname}.png")

    return results


# ---------------------------------------------------------------------------
# Section 14 & 15: Stratified >=840-pt Blinded Audit Sampler & Exact Metrics
# ---------------------------------------------------------------------------


def sample_r11_6_blinded_audit_points(
    sid: str,
    road_sidewalk: np.ndarray,
    provenance: dict[str, Any],
    variants_caps: dict[str, np.ndarray],
    variants_mark_dil: dict[str, np.ndarray],
    cielab: dict[str, np.ndarray],
    root_seed: int,
    stream: str,
    quota_total: int,
) -> list[dict[str, Any]]:
    """Sample deterministic stratified points on a slot with exact Horvitz-Thompson weights.

    Does NOT force road points from slots with zero/negligible road support.
    Covers original marking protected, newly released (M0->M5), variant disagreements,
    colored/curb paint cues, bright/shadow road, unprotected road background, and UI/other T1.
    """
    non_ui = ~provenance["P_UI"]
    rs = np.asarray(road_sidewalk, dtype=bool) & non_ui
    p_m0 = variants_mark_dil["M0"] & non_ui
    p_m1 = variants_mark_dil["M1"] & non_ui
    p_m2 = variants_mark_dil["M2"] & non_ui
    p_m3 = variants_mark_dil["M3"] & non_ui
    p_m4 = variants_mark_dil["M4"] & non_ui
    p_m5 = variants_mark_dil["M5"] & non_ui
    p_m6 = variants_mark_dil["M6"] & non_ui

    # Disagreement across M0..M6
    stack_v = np.stack([p_m0, p_m1, p_m2, p_m3, p_m4, p_m5, p_m6], axis=0)
    disagree = (stack_v.any(axis=0)) & (~stack_v.all(axis=0)) & non_ui

    released_m5 = p_m0 & (~p_m5) & (~provenance["P_immutable"]) & non_ui
    retained_m5 = p_m0 & p_m5 & non_ui
    colored_rs = rs & cielab["colored_cue"]
    bright_rs = rs & (cielab["white_cue"] | cielab["faded_cue"])
    unprot_rs = rs & (~p_m0) & (~provenance["P_immutable"])
    other_imm = (provenance["P_other_T1"] | provenance["P_G3"]) & rs

    # Strictly disjoint priority strata for exact Horvitz-Thompson weights!
    s1 = retained_m5
    s2 = released_m5 & (~s1)
    s3 = disagree & (~s1) & (~s2)
    s4 = colored_rs & (~s1) & (~s2) & (~s3)
    s5 = bright_rs & (~s1) & (~s2) & (~s3) & (~s4)
    s6 = other_imm & (~s1) & (~s2) & (~s3) & (~s4) & (~s5)
    s7 = unprot_rs & (~s1) & (~s2) & (~s3) & (~s4) & (~s5) & (~s6)

    # Proportional quotas summing to quota_total (scaled gracefully for low/zero road slots)
    if int(rs.sum()) < 500:
        # Negative-control slot (e.g. A03, A10, C08, D07): only draw 4 points if marking exists else 2
        strata_spec = [
            ("S1_retained_marking", s1, 2),
            ("S2_released_by_M5", s2, 2),
            ("S3_variant_disagree", s3, 1),
        ]
        target_n = min(quota_total, 4)
    else:
        q_rem = quota_total
        strata_spec = [
            ("S1_retained_marking", s1, max(3, round(0.24 * q_rem))),
            ("S2_released_by_M5", s2, max(4, round(0.28 * q_rem))),
            ("S3_variant_disagree", s3, max(2, round(0.14 * q_rem))),
            ("S4_colored_paint_cue", s4, max(1, round(0.08 * q_rem))),
            ("S5_bright_faded_road", s5, max(1, round(0.08 * q_rem))),
            ("S6_other_immutable_on_road", s6, max(1, round(0.06 * q_rem))),
            ("S7_unprotected_road_bg", s7, max(2, round(0.12 * q_rem))),
        ]
        target_n = quota_total

    seed_bytes = hashlib.sha256(f"{root_seed}|{stream}|{sid}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))

    chosen: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    for sname, smask, quota in strata_spec:
        if len(chosen) >= target_n:
            break
        ys, xs = np.nonzero(smask)
        n_av = int(len(xs))
        if n_av == 0:
            continue
        k = min(quota, n_av, target_n - len(chosen))
        idxs = rng.choice(n_av, size=k, replace=False)
        for ii in idxs:
            px, py = int(xs[ii]), int(ys[ii])
            used.add((px, py))
            chosen.append({
                "sample_id": sid, "stratum": sname, "x": px, "y": py,
                "stratum_area_px": n_av, "stratum_n_drawn": k,
            })

    # Top up from non-empty road strata if target_n not yet met (only on road slots!)
    if int(rs.sum()) >= 500 and len(chosen) < target_n:
        for sname, smask in [
            ("S2_released_by_M5", s2),
            ("S1_retained_marking", s1),
            ("S7_unprotected_road_bg", s7),
            ("S3_variant_disagree", s3),
            ("S5_bright_faded_road", s5),
        ]:
            if len(chosen) >= target_n:
                break
            ys, xs = np.nonzero(smask)
            n_av = int(len(xs))
            if n_av == 0:
                continue
            perm = rng.permutation(n_av)
            for ii in perm:
                if len(chosen) >= target_n:
                    break
                px, py = int(xs[ii]), int(ys[ii])
                if (px, py) in used:
                    continue
                used.add((px, py))
                chosen.append({
                    "sample_id": sid, "stratum": sname, "x": px, "y": py,
                    "stratum_area_px": n_av, "stratum_n_drawn": 1,
                })

    # Exact HT weights after top-up
    by_s: dict[str, list[dict[str, Any]]] = {}
    for pt in chosen:
        by_s.setdefault(pt["stratum"], []).append(pt)
    for sname, pts in by_s.items():
        kt = len(pts)
        for pt in pts:
            area = int(pt["stratum_area_px"])
            pt["stratum_n_drawn"] = kt
            pt["sampling_prob"] = float(kt) / float(max(area, 1))
            pt["point_pixel_weight"] = float(area) / float(max(kt, 1))

    # Shuffle point order so point_index reveals ZERO stratum info!
    order = rng.permutation(len(chosen))
    out: list[dict[str, Any]] = []
    for pidx, oi in enumerate(order, start=1):
        rec = dict(chosen[int(oi)])
        rec["point_index"] = pidx
        out.append(rec)
    return out


def compute_exact_audit_metrics(
    annotated_points: list[dict[str, Any]],
    variant_key: str,
    cfg: dict[str, Any],
    *,
    weighted: bool = False,
) -> dict[str, Any]:
    """Compute exact Protection Quality metrics (strictly distinguishing FPR vs FDR!).

    - Positive (marking): TRUE_MARKING | TRUE_COLORED_PAINT | TRUE_CURB_PAINT | TRUE_ROAD_SYMBOL
    - Negative (background): ASPHALT | GRAVEL | COBBLESTONE | SHADOW | SUNLIGHT | CONCRETE
    - Critical geo (for safety regression): Positive | TRUE_OTHER_GEO_FEATURE | UI | OTHER_PROTECTED
    - Excluded from binary P/R: AMBIGUOUS (reported explicitly as n_ambiguous).
    """
    pos_set = set(cfg["independent_blinded_audit"]["positive_marking_labels"])
    neg_set = set(cfg["independent_blinded_audit"]["negative_background_labels"])
    crit_set = set(cfg["independent_blinded_audit"]["critical_geo_labels"])

    tp = fp = fn = tn = 0.0
    rel_bg = rel_all = rel_pos = rel_crit = 0.0
    m0_neg_prot = 0.0
    n_amb = 0
    per_cat: dict[str, dict[str, float]] = {}

    for pt in annotated_points:
        lbl = str(pt["fine_label"])
        if lbl == "AMBIGUOUS" or not lbl:
            n_amb += 1
            continue
        w = float(pt["point_pixel_weight"]) if weighted else 1.0
        # Protected by variant (either via marking mask or downstream KEEP)
        is_prot = bool(pt[f"{variant_key}_prot"])
        was_m0_prot = bool(pt["M0_prot"])
        is_released = was_m0_prot and (not is_prot)

        pc = per_cat.setdefault(lbl, {"total": 0.0, "prot": 0.0, "released": 0.0})
        pc["total"] += w
        if is_prot:
            pc["prot"] += w
        if is_released:
            pc["released"] += w

        if lbl in pos_set:
            if is_prot:
                tp += w
            else:
                fn += w
            if is_released:
                rel_pos += w
        elif lbl in neg_set:
            if is_prot:
                fp += w
            else:
                tn += w
            if was_m0_prot:
                m0_neg_prot += w
            if is_released:
                rel_bg += w

        if is_released:
            rel_all += w
            if lbl in crit_set:
                rel_crit += w

    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2.0 * precision * recall / (precision + recall)) if (math.isfinite(precision) and math.isfinite(recall) and (precision + recall) > 0) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fdr = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
    true_mark_rel_rate = rel_pos / (tp + fn) if (tp + fn) > 0 else float("nan")
    bg_rel_prec = rel_bg / rel_all if rel_all > 0 else float("nan")
    bg_recov_recall = rel_bg / m0_neg_prot if m0_neg_prot > 0 else float("nan")

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_ambiguous": n_amb,
        "marking_recall": recall,
        "marking_precision": precision,
        "f1_score": f1,
        "fpr": fpr,
        "fdr": fdr,
        "true_marking_release_rate": true_mark_rel_rate,
        "bg_release_precision": bg_rel_prec,
        "bg_recovery_recall": bg_recov_recall,
        "n_released_all": rel_all,
        "n_released_bg": rel_bg,
        "n_released_pos": rel_pos,
        "n_released_critical_geo": rel_crit,
        "per_category": per_cat,
    }


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> dict[str, float]:
    """Exact Cohen's kappa and raw agreement for double annotation quality check."""
    assert len(labels_a) == len(labels_b)
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan")}
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / float(n)
    pe = sum(
        (sum(1 for a in labels_a if a == c) / float(n)) * (sum(1 for b in labels_b if b == c) / float(n))
        for c in cats
    )
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return {"n": n, "agreement": po, "kappa": kappa}


def compute_road_fragmentation_metrics(
    road_mask: np.ndarray,
    caps: np.ndarray,
    marking_dilated: np.ndarray,
    non_ui: np.ndarray,
    shape: tuple[int, int],
) -> dict[str, Any]:
    """Observed mask-level road fragmentation statistics (strictly separated from audit estimates)."""
    h, w = shape
    r = np.asarray(road_mask, dtype=bool) & np.asarray(non_ui, dtype=bool)
    r_px = int(r.sum())
    if r_px == 0:
        return {
            "road_px": 0, "road_editable_px": 0, "road_keep_px": 0,
            "road_K_frac": float("nan"), "road_L_frac": float("nan"), "road_R_frac": float("nan"),
            "road_editable_frac": float("nan"),
            "keep_cc_total": 0, "marking_cc_in_road": 0,
            "cc_le25": 0, "cc_26_100": 0, "cc_101_500": 0, "cc_501_2500": 0, "cc_gt2500": 0,
            "isolated_cc_le50": 0,
            "cc_density_per_mp_road": 0.0, "cc_density_per_mp_img": 0.0,
            "boundary_len_per_1k_editable": 0.0,
            "largest_editable_cc_frac": float("nan"), "road_fragmentation_ratio": float("nan"),
            "marking_area_in_road_px": 0,
        }

    rk = r & (caps == KEEP)
    rl = r & (caps == CAP_LIGHT)
    rr = r & (caps == INPAINT)
    re = rl | rr
    re_px = int(re.sum())

    if re_px > 0:
        elbl, _ = ndimage.label(re, structure=np.ones((3, 3), dtype=int))
        esizes = np.bincount(elbl.ravel())[1:]
        largest_e_frac = float(esizes.max()) / float(re_px) if esizes.size else 0.0
        frag_ratio = 1.0 - largest_e_frac
        eroded = ndimage.binary_erosion(re, structure=np.ones((3, 3), dtype=bool))
        bnd_len = int((re & (~eroded)).sum())
        bnd_1k = 1000.0 * float(bnd_len) / float(re_px)
    else:
        largest_e_frac = 0.0
        frag_ratio = 1.0
        bnd_1k = 0.0

    klbl, n_kcc = ndimage.label(rk, structure=np.ones((3, 3), dtype=int))
    bins = [0, 0, 0, 0, 0]
    iso_50 = 0
    if n_kcc > 0:
        ksizes = np.bincount(klbl.ravel())[1:]
        for sz in ksizes:
            szi = int(sz)
            if szi <= 25:
                bins[0] += 1
            elif szi <= 100:
                bins[1] += 1
            elif szi <= 500:
                bins[2] += 1
            elif szi <= 2500:
                bins[3] += 1
            else:
                bins[4] += 1
            if szi <= 50:
                iso_50 += 1

    mk_in_r = r & np.asarray(marking_dilated, dtype=bool)
    _, n_mcc = ndimage.label(mk_in_r, structure=np.ones((3, 3), dtype=int))

    return {
        "road_px": r_px,
        "road_editable_px": re_px,
        "road_keep_px": int(rk.sum()),
        "road_K_frac": float(rk.sum()) / float(r_px),
        "road_L_frac": float(rl.sum()) / float(r_px),
        "road_R_frac": float(rr.sum()) / float(r_px),
        "road_editable_frac": float(re_px) / float(r_px),
        "keep_cc_total": int(n_kcc),
        "marking_cc_in_road": int(n_mcc),
        "cc_le25": bins[0], "cc_26_100": bins[1], "cc_101_500": bins[2],
        "cc_501_2500": bins[3], "cc_gt2500": bins[4],
        "isolated_cc_le50": iso_50,
        "cc_density_per_mp_road": float(n_kcc) / (float(r_px) / 1e6),
        "cc_density_per_mp_img": float(n_kcc) / (float(h * w) / 1e6),
        "boundary_len_per_1k_editable": bnd_1k,
        "largest_editable_cc_frac": largest_e_frac,
        "road_fragmentation_ratio": frag_ratio,
        "marking_area_in_road_px": int(mk_in_r.sum()),
    }
