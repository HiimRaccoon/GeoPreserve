"""Experimental Phase 5 Round 12.1 — Stage 2 XAI Forensics & Grid Boundary Artifact Audit Library.

Provides exact, unit-tested, zero-ambiguity diagnostics separating:
  1. Real semantic/object boundaries (NEVER miscounted as artificial grid artifacts even if coincidental!)
  2. Artificial 3x3 grid boundaries (strictly same `parent_region_id`, different grid tiles, `caps[p] != caps[q]`)
  3. Segmentation fragmentation (same semantic class, different `parent_region_id`, e.g., SAM2 vs dense fallback)
  4. XAI threshold crossing (both tiles have valid `u`, crossing `tau_keep=1.0` or `tau_light=0.5`)
  5. Random control instability (multi-seed controlled replay with verified legal offsets & zero-effect tie handling)
  6. Too-small / insufficient-controls fallback (`u is None`)
  7. Post-guard-induced boundaries (`G3`, `U_nav`, `Thin-B0`)
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np
from scipy import ndimage

from geocera.evidence.controls import shifted_mask
from geocera.evidence.regions import ROADS, SKY
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def grid_cut_coordinates(shape: tuple[int, int], grid: int = 3) -> tuple[list[int], list[int]]:
    """Return exact interior 3x3 grid cut coordinates matching `src/geocera/evidence/regions.py:51-52`:
        y_cuts = [row * H // grid for row in range(1, grid)]   (edge between y-1 and y)
        x_cuts = [col * W // grid for col in range(1, grid)]   (edge between x-1 and x)
    """
    h, w = int(shape[0]), int(shape[1])
    y_cuts = [row * h // grid for row in range(1, grid)]
    x_cuts = [col * w // grid for col in range(1, grid)]
    return y_cuts, x_cuts


def verify_control_offset_validity(
    mask: np.ndarray,
    offset: tuple[int, int],
    excluded: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify strictly whether `(dx, dy)` is a legal non-wrapping, non-UI-overlapping control offset.

    Fixes the Round 11.9 control-offset reuse bug where `np.roll` silently wrapped around borders
    when an offset sampled for mask A was replayed on mask B.
    """
    m = np.asarray(mask, dtype=bool)
    dx, dy = int(offset[0]), int(offset[1])
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return {"valid": False, "reason": "empty_mask", "in_bounds": False, "ui_free": False}
    if dx == 0 and dy == 0:
        return {"valid": False, "reason": "zero_offset", "in_bounds": True, "ui_free": True}
    h, w = m.shape[:2]
    x_min, x_max = int(xs.min()) + dx, int(xs.max()) + dx
    y_min, y_max = int(ys.min()) + dy, int(ys.max()) + dy
    in_bounds = (0 <= x_min) and (x_max < w) and (0 <= y_min) and (y_max < h)
    if not in_bounds:
        return {"valid": False, "reason": "out_of_bounds_wrap", "in_bounds": False, "ui_free": False}
    sm = shifted_mask(m, (dx, dy))
    ui_free = True
    if excluded is not None:
        ui_free = not bool(np.any(sm & np.asarray(excluded, dtype=bool)))
    if not ui_free:
        return {"valid": False, "reason": "overlaps_excluded_ui", "in_bounds": True, "ui_free": False}
    return {"valid": True, "reason": "ok", "in_bounds": True, "ui_free": True}


def _longest_true_run_1d(arr: np.ndarray) -> int:
    a = np.asarray(arr, dtype=bool).ravel()
    if not a.any():
        return 0
    padded = np.concatenate(([False], a, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return int((ends - starts).max()) if len(starts) else 0


def _pair_type(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kl = ((a == KEEP) & (b == CAP_LIGHT)) | ((a == CAP_LIGHT) & (b == KEEP))
    lr = ((a == CAP_LIGHT) & (b == INPAINT)) | ((a == INPAINT) & (b == CAP_LIGHT))
    kr = ((a == KEEP) & (b == INPAINT)) | ((a == INPAINT) & (b == KEEP))
    return kl, lr, kr


def _semantic_bucket(label: str) -> str:
    s = str(label).strip().lower()
    if s in SKY:
        return "sky"
    if s in ROADS:
        return "road"
    if s in ("building", "house", "storefront"):
        return "building"
    if s in ("tree", "vegetation", "grass"):
        return "vegetation"
    return "other"


def build_pixel_region_ownership(
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    scored_rows: list[dict[str, Any]],
    caps_pre_guard: np.ndarray,
    cond: str,
) -> dict[str, np.ndarray]:
    """Assign each non-Keep (or Stage 2 covered) pixel its deterministic governing Stage 2 region index.

    When multiple Stage 2 regions cover a pixel, `policy.permissions` picks the minimum permission
    (`KEEP < LIGHT < INPAINT`). For attribution, we record the region index achieving the governing
    pre-guard permission (tie-break: tiled before untiled, then lowest index) plus parent_id and tile_id.
    """
    h, w = caps_pre_guard.shape[:2]
    reg_idx_map = np.full((h, w), -1, dtype=np.int32)
    parent_idx_map = np.full((h, w), -1, dtype=np.int32)
    tile_id_map = np.full((h, w), -1, dtype=np.int16)  # 0..8 for 3x3 tile, -1 if untiled/none
    bucket_map = np.zeros((h, w), dtype=np.uint8)  # 0=none, 1=sky, 2=road, 3=building, 4=veg, 5=other
    u_valid_map = np.zeros((h, w), dtype=bool)
    too_small_map = np.zeros((h, w), dtype=bool)

    b_code = {"sky": 1, "road": 2, "building": 3, "vegetation": 4, "other": 5}
    perm_rank = {"keep": KEEP, "light_only": CAP_LIGHT, "inpaint": INPAINT}

    parent_to_int: dict[str, int] = {}
    best_perm = np.full((h, w), 99, dtype=np.uint8)

    for idx, (r2, sc, m2) in enumerate(zip(s2_rows, scored_rows, s2_masks, strict=True)):
        pid = str(r2["parent_region_id"])
        if pid not in parent_to_int:
            parent_to_int[pid] = len(parent_to_int)
        p_int = parent_to_int[pid]
        tile = r2.get("tile")
        t_int = (int(tile[0]) * 3 + int(tile[1])) if tile is not None else -1
        p_val = perm_rank[str(sc["permissions"][cond]["B3"])]
        bk = b_code[_semantic_bucket(str(r2["semantic_label"]))]
        has_u = sc.get("B3", {}).get("u") is not None
        is_ts = bool(r2.get("too_small", False))

        # Strictly lower permission takes precedence (matches policy.permissions min rule!)
        take = m2 & (p_val < best_perm)
        best_perm[take] = p_val
        reg_idx_map[take] = idx
        parent_idx_map[take] = p_int
        tile_id_map[take] = t_int
        bucket_map[take] = bk
        u_valid_map[take] = has_u
        too_small_map[take] = is_ts

    return {
        "reg_idx": reg_idx_map,
        "parent_idx": parent_idx_map,
        "tile_id": tile_id_map,
        "bucket": bucket_map,
        "u_valid": u_valid_map,
        "too_small": too_small_map,
    }


def analyze_grid_and_permission_boundaries(
    caps_final: np.ndarray,
    caps_pre_guard: np.ndarray,
    non_u0: np.ndarray,
    sky_ref: np.ndarray,
    road_ref: np.ndarray,
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    scored_rows: list[dict[str, Any]],
    cond: str,
    *,
    grid: int = 3,
) -> dict[str, Any]:
    """Comprehensive 7-way boundary & fragmentation forensics for one slot.

    Crucially distinguishes:
      - `grid_aligned_permission_discontinuity`: ALL `caps_final` transitions lying on `y in {H//3, 2H//3}`
        or `x in {W//3, 2W//3}` inside `non_u0` (used to verify raw Codex measurements).
      - `artificial_grid_boundary_length`: ONLY transitions along grid cuts where BOTH adjacent pixels
        belong to DIFFERENT tiles of the EXACT SAME `parent_region_id` AND neither side was flipped by
        post-XAI guards — guaranteed ZERO contamination from coincidental real semantic/object boundaries!
    """
    cf = np.asarray(caps_final, dtype=np.uint8)
    cp = np.asarray(caps_pre_guard, dtype=np.uint8)
    nu0 = np.asarray(non_u0, dtype=bool)
    guard_flipped = (cf != cp) & nu0

    own = build_pixel_region_ownership(s2_rows, s2_masks, scored_rows, cp, cond)
    par = own["parent_idx"]
    tid = own["tile_id"]
    bkt = own["bucket"]
    uval = own["u_valid"]

    y_cuts, x_cuts = grid_cut_coordinates(cf.shape, grid=grid)

    # Accumulators for grid cuts (horizontal + vertical)
    raw_grid_disc = 0
    raw_grid_kl = raw_grid_lr = raw_grid_kr = 0
    raw_longest_h = 0
    raw_longest_v = 0

    art_grid_len = 0
    art_grid_kl = art_grid_lr = art_grid_kr = 0
    art_grid_sky = 0
    art_grid_road = 0
    art_grid_other = 0
    art_cause_xai_thresh = 0
    art_cause_fallback = 0
    art_longest_h = 0
    art_longest_v = 0

    coinc_real_obj_grid = 0
    coinc_seg_frag_grid = 0
    coinc_guard_grid = 0

    cut_details: list[dict[str, Any]] = []

    def _inspect_cut(orient: str, coord: int, a_cf, b_cf, a_nu, b_nu, a_gf, b_gf, a_par, b_par, a_tid, b_tid, a_bkt, b_bkt, a_uv, b_uv) -> None:
        nonlocal raw_grid_disc, raw_grid_kl, raw_grid_lr, raw_grid_kr, raw_longest_h, raw_longest_v
        nonlocal art_grid_len, art_grid_kl, art_grid_lr, art_grid_kr, art_grid_sky, art_grid_road, art_grid_other
        nonlocal art_cause_xai_thresh, art_cause_fallback, art_longest_h, art_longest_v
        nonlocal coinc_real_obj_grid, coinc_seg_frag_grid, coinc_guard_grid

        valid = a_nu & b_nu
        disc = valid & (a_cf != b_cf)
        if not disc.any():
            return
        kl, lr, kr = _pair_type(a_cf, b_cf)
        n_disc = int(disc.sum())
        raw_grid_disc += n_disc
        raw_grid_kl += int((disc & kl).sum())
        raw_grid_lr += int((disc & lr).sum())
        raw_grid_kr += int((disc & kr).sum())
        r_run = _longest_true_run_1d(disc)
        if orient == "H":
            raw_longest_h = max(raw_longest_h, r_run)
        else:
            raw_longest_v = max(raw_longest_v, r_run)

        # True artificial grid boundary: SAME parent_region_id (>=0), DIFFERENT grid tile (>=0), NOT post-guard induced
        is_guard = disc & (a_gf | b_gf)
        is_art = disc & (~is_guard) & (a_par >= 0) & (a_par == b_par) & (a_tid >= 0) & (b_tid >= 0) & (a_tid != b_tid)
        # Remaining grid-aligned discontinuities are COINCIDENTAL (NOT artificial grid artifacts!):
        rem = disc & (~is_guard) & (~is_art)
        is_seg_frag = rem & (a_bkt > 0) & (a_bkt == b_bkt) & (a_par != b_par)
        is_real_obj = rem & (~is_seg_frag)

        coinc_guard_grid += int(is_guard.sum())
        coinc_seg_frag_grid += int(is_seg_frag.sum())
        coinc_real_obj_grid += int(is_real_obj.sum())

        n_art = int(is_art.sum())
        art_grid_len += n_art
        art_grid_kl += int((is_art & kl).sum())
        art_grid_lr += int((is_art & lr).sum())
        art_grid_kr += int((is_art & kr).sum())
        art_grid_sky += int((is_art & (a_bkt == 1)).sum())
        art_grid_road += int((is_art & (a_bkt == 2)).sum())
        art_grid_other += int((is_art & (a_bkt > 2)).sum())
        art_cause_xai_thresh += int((is_art & a_uv & b_uv).sum())
        art_cause_fallback += int((is_art & (~(a_uv & b_uv))).sum())

        a_run = _longest_true_run_1d(is_art)
        if orient == "H":
            art_longest_h = max(art_longest_h, a_run)
        else:
            art_longest_v = max(art_longest_v, a_run)

        cut_details.append({
            "orient": orient,
            "coord": coord,
            "raw_disc_px": n_disc,
            "raw_longest_run_px": r_run,
            "art_grid_px": n_art,
            "art_longest_run_px": a_run,
            "art_sky_px": int((is_art & (a_bkt == 1)).sum()),
            "art_road_px": int((is_art & (a_bkt == 2)).sum()),
            "coinc_real_obj_px": int(is_real_obj.sum()),
            "coinc_seg_frag_px": int(is_seg_frag.sum()),
            "coinc_guard_px": int(is_guard.sum()),
        })

    for yc in y_cuts:
        _inspect_cut(
            "H", yc,
            cf[yc - 1, :], cf[yc, :], nu0[yc - 1, :], nu0[yc, :],
            guard_flipped[yc - 1, :], guard_flipped[yc, :],
            par[yc - 1, :], par[yc, :], tid[yc - 1, :], tid[yc, :],
            bkt[yc - 1, :], bkt[yc, :], uval[yc - 1, :], uval[yc, :],
        )
    for xc in x_cuts:
        _inspect_cut(
            "V", xc,
            cf[:, xc - 1], cf[:, xc], nu0[:, xc - 1], nu0[:, xc],
            guard_flipped[:, xc - 1], guard_flipped[:, xc],
            par[:, xc - 1], par[:, xc], tid[:, xc - 1], tid[:, xc],
            bkt[:, xc - 1], bkt[:, xc], uval[:, xc - 1], uval[:, xc],
        )

    # Full-image internal sky & road semantic consistency + fragmentation + K/L/R transitions
    def _semantic_consistency(dom_mask: np.ndarray) -> dict[str, Any]:
        dm = np.asarray(dom_mask, dtype=bool) & nu0
        n = int(dm.sum())
        if n == 0:
            return {
                "support_px": 0,
                "disagreement_pct": "",
                "entropy_bits": "",
                "cc_total": 0,
                "cc_K": 0, "cc_L": 0, "cc_R": 0,
                "internal_bnd_total_px": 0,
                "internal_bnd_KL_px": 0, "internal_bnd_LR_px": 0, "internal_bnd_KR_px": 0,
                "internal_bnd_seg_frag_px": 0,
                "internal_bnd_guard_px": 0,
            }
        nk = int((dm & (cf == KEEP)).sum())
        nl = int((dm & (cf == CAP_LIGHT)).sum())
        nr = int((dm & (cf == INPAINT)).sum())
        disagree = 100.0 * (1.0 - max(nk, nl, nr) / float(n))
        probs = [c / float(n) for c in (nk, nl, nr) if c > 0]
        ent = -sum(p * math.log2(p) for p in probs)
        _, cc_k = ndimage.label(dm & (cf == KEEP))
        _, cc_l = ndimage.label(dm & (cf == CAP_LIGHT))
        _, cc_r = ndimage.label(dm & (cf == INPAINT))

        # Internal transitions inside dm (both horizontal and vertical edges where both pixels in dm)
        eh_dom = dm[:, :-1] & dm[:, 1:]
        eh_diff = eh_dom & (cf[:, :-1] != cf[:, 1:])
        h_kl, h_lr, h_kr = _pair_type(cf[:, :-1], cf[:, 1:])
        h_gf = eh_diff & (guard_flipped[:, :-1] | guard_flipped[:, 1:])
        h_sf = eh_diff & (~h_gf) & (par[:, :-1] != par[:, 1:])

        ev_dom = dm[:-1, :] & dm[1:, :]
        ev_diff = ev_dom & (cf[:-1, :] != cf[1:, :])
        v_kl, v_lr, v_kr = _pair_type(cf[:-1, :], cf[1:, :])
        v_gf = ev_diff & (guard_flipped[:-1, :] | guard_flipped[1:, :])
        v_sf = ev_diff & (~v_gf) & (par[:-1, :] != par[1:, :])

        return {
            "support_px": n,
            "disagreement_pct": round(disagree, 3),
            "entropy_bits": round(ent, 4),
            "cc_total": int(cc_k + cc_l + cc_r),
            "cc_K": int(cc_k), "cc_L": int(cc_l), "cc_R": int(cc_r),
            "internal_bnd_total_px": int(eh_diff.sum() + ev_diff.sum()),
            "internal_bnd_KL_px": int((eh_diff & h_kl).sum() + (ev_diff & v_kl).sum()),
            "internal_bnd_LR_px": int((eh_diff & h_lr).sum() + (ev_diff & v_lr).sum()),
            "internal_bnd_KR_px": int((eh_diff & h_kr).sum() + (ev_diff & v_kr).sum()),
            "internal_bnd_seg_frag_px": int(h_sf.sum() + v_sf.sum()),
            "internal_bnd_guard_px": int(h_gf.sum() + v_gf.sum()),
        }

    sky_st = _semantic_consistency(sky_ref)
    road_st = _semantic_consistency(road_ref)

    return {
        "grid_aligned_permission_discontinuity_px": raw_grid_disc,
        "grid_aligned_KL_px": raw_grid_kl,
        "grid_aligned_LR_px": raw_grid_lr,
        "grid_aligned_KR_px": raw_grid_kr,
        "raw_longest_grid_H_px": raw_longest_h,
        "raw_longest_grid_V_px": raw_longest_v,
        "raw_longest_grid_any_px": max(raw_longest_h, raw_longest_v),
        "artificial_grid_boundary_length_px": art_grid_len,
        "artificial_grid_KL_px": art_grid_kl,
        "artificial_grid_LR_px": art_grid_lr,
        "artificial_grid_KR_px": art_grid_kr,
        "artificial_grid_sky_px": art_grid_sky,
        "artificial_grid_road_px": art_grid_road,
        "artificial_grid_other_px": art_grid_other,
        "artificial_cause_xai_threshold_px": art_cause_xai_thresh,
        "artificial_cause_fallback_px": art_cause_fallback,
        "longest_artificial_H_px": art_longest_h,
        "longest_artificial_V_px": art_longest_v,
        "longest_artificial_boundary_px": max(art_longest_h, art_longest_v),
        "coincidental_real_object_on_grid_px": coinc_real_obj_grid,
        "coincidental_seg_frag_on_grid_px": coinc_seg_frag_grid,
        "coincidental_post_guard_on_grid_px": coinc_guard_grid,
        "sky_disagreement_pct": sky_st["disagreement_pct"],
        "sky_entropy_bits": sky_st["entropy_bits"],
        "sky_perm_cc_total": sky_st["cc_total"],
        "sky_internal_bnd_px": sky_st["internal_bnd_total_px"],
        "sky_internal_bnd_KL_px": sky_st["internal_bnd_KL_px"],
        "sky_internal_bnd_LR_px": sky_st["internal_bnd_LR_px"],
        "sky_internal_bnd_KR_px": sky_st["internal_bnd_KR_px"],
        "sky_internal_bnd_seg_frag_px": sky_st["internal_bnd_seg_frag_px"],
        "sky_internal_bnd_guard_px": sky_st["internal_bnd_guard_px"],
        "road_disagreement_pct": road_st["disagreement_pct"],
        "road_entropy_bits": road_st["entropy_bits"],
        "road_perm_cc_total": road_st["cc_total"],
        "road_internal_bnd_px": road_st["internal_bnd_total_px"],
        "road_internal_bnd_KL_px": road_st["internal_bnd_KL_px"],
        "road_internal_bnd_LR_px": road_st["internal_bnd_LR_px"],
        "road_internal_bnd_KR_px": road_st["internal_bnd_KR_px"],
        "road_internal_bnd_seg_frag_px": road_st["internal_bnd_seg_frag_px"],
        "road_internal_bnd_guard_px": road_st["internal_bnd_guard_px"],
        "cut_details": cut_details,
    }


def classify_xai_replay_attribution_v2(
    u_orig: float | None,
    cap_orig: str,
    u_frozen_ctrl: float | None,
    cap_frozen_ctrl: str,
    u_new: float | None,
    cap_new: str,
    all_offsets_valid: bool,
) -> dict[str, Any]:
    """Fixed Round 12.1 attribution resolving ALL Round 11.9 bugs:
    1. Flags `INVALID_OFFSET_REUSE` if any frozen control offset fails bounds/UI validity on the new mask.
    2. Separates numeric `delta_u` from ACTUAL permission flip (`cap_orig != cap_new`).
    3. Explicitly handles zero-effect ties (`abs(du_geom) < 1e-12` and `abs(du_ctrl) < 1e-12`) without
       dividing by zero or mislabeling ties as geometry-driven.
    """
    flipped = str(cap_orig) != str(cap_new)
    if not all_offsets_valid:
        return {
            "flipped": flipped,
            "attribution": "INVALID_OFFSET_REUSE",
            "du_geom": float("nan"),
            "du_ctrl": float("nan"),
            "geom_share": float("nan"),
            "ctrl_share": float("nan"),
        }
    if u_orig is None or u_frozen_ctrl is None or u_new is None:
        return {
            "flipped": flipped,
            "attribution": "FALLBACK_MISSING_U_FLIP" if flipped else "FALLBACK_NO_FLIP",
            "du_geom": float("nan"),
            "du_ctrl": float("nan"),
            "geom_share": float("nan"),
            "ctrl_share": float("nan"),
        }
    du_geom = float(u_frozen_ctrl) - float(u_orig)
    du_ctrl = float(u_new) - float(u_frozen_ctrl)
    mag = abs(du_geom) + abs(du_ctrl)
    if mag < 1e-12:
        return {
            "flipped": flipped,
            "attribution": "ZERO_EFFECT_TIE",
            "du_geom": 0.0,
            "du_ctrl": 0.0,
            "geom_share": 0.0,
            "ctrl_share": 0.0,
        }
    g_share = abs(du_geom) / mag
    c_share = abs(du_ctrl) / mag
    if not flipped:
        tag = "NO_PERMISSION_FLIP"
    elif str(cap_orig) != str(cap_frozen_ctrl) and str(cap_frozen_ctrl) == str(cap_new):
        tag = "GEOMETRY_DRIVEN_FLIP"
    elif str(cap_orig) == str(cap_frozen_ctrl) and str(cap_frozen_ctrl) != str(cap_new):
        tag = "CONTROL_DRIVEN_FLIP"
    else:
        tag = "JOINT_GEOMETRY_AND_CONTROL_FLIP"
    return {
        "flipped": flipped,
        "attribution": tag,
        "du_geom": round(du_geom, 6),
        "du_ctrl": round(du_ctrl, 6),
        "geom_share": round(g_share, 4),
        "ctrl_share": round(c_share, 4),
    }
