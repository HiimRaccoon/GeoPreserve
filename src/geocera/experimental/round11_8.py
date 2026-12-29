"""Experimental Phase 5 Round 11.8 — Independent Generalization Validation Library.

Strict Validation Wrapper:
- Calls frozen Round 11.7 (`I6`, `I1`, `I0`) and core production (`B_original`) logic
  WITHOUT altering a single threshold, semantic mapping, dilation rule, or Stage 2 formula.
- Provides 4-denominator accounting, semantic coverage, size-binned road fragmentation,
  3-pair XAI stability diagnostics (`I0<->I1`, `I1<->I6`, `I0<->I6`), disjoint 3,200-point
  probability + targeted audit sampling with exact inclusion weights & ESS, component
  audit sampling, source/country-clustered bootstrap, and generalization-gap tables.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy import ndimage, stats

from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.experimental.round11_0 import holm_bonferroni
from geocera.experimental.round11_2 import mask_sha256, paired_source_comparison
from geocera.experimental.round11_6 import compute_cohens_kappa

R11_8_ALGORITHM_VERSION = "r11.8-val-v1"
R11_8_MANDATORY_VARIANTS = ("B_original", "I0", "I1", "I6")
R11_8_ALL_VARIANTS = ("B_original", "B_original_32", "I0", "I1", "I6")

SEMANTIC_COVERAGE_GROUPS = {
    "building": {"building", "house", "storefront", "skyscraper"},
    "vegetation": {"tree", "vegetation", "grass", "plant", "palm"},
    "sky": {"sky", "cloud"},
    "road": {"road"},
    "sidewalk": {"sidewalk"},
    "terrain_mountain": {"mountain", "hill", "rock", "earth", "sand", "soil", "water", "sea", "river"},
    "vehicle_person": {"vehicle", "car", "bus", "truck", "motorcycle", "bicycle", "person", "pedestrian", "rider"},
    "sign_pole_text": {"sign", "traffic_sign", "street_sign", "pole", "traffic_light", "text", "billboard", "bollard"},
}


def load_round11_8_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_frozen_checksums(checksums_path: Path, repo_root: Path) -> dict[str, Any]:
    """Verify SHA-256 of every frozen config/code file recorded in pre-registration."""
    obj = json.loads(Path(checksums_path).read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    verified = 0
    for rel, expected in obj.get("sha256", {}).items():
        p = Path(repo_root) / rel
        if not p.is_file():
            mismatches.append({"file": rel, "expected": expected, "actual": "MISSING"})
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append({"file": rel, "expected": expected, "actual": actual})
        else:
            verified += 1
    return {
        "all_verified": len(mismatches) == 0,
        "n_verified": verified,
        "n_total": len(obj.get("sha256", {})),
        "mismatches": mismatches,
    }


def _cap_str(v: int) -> str:
    return "KEEP" if int(v) == KEEP else ("LIGHT" if int(v) == CAP_LIGHT else "INPAINT")


def compute_r11_8_denominators(
    caps: np.ndarray,
    u0: np.ndarray,
    u_union: np.ndarray,
    road_ref: np.ndarray,
    sw_ref: np.ndarray,
    sky_ref: np.ndarray,
) -> dict[str, Any]:
    """Common-denominator coverage metrics across fixed supports (Section 13).

    Road/sidewalk/sky metrics return empty string / NaN when denominator == 0 (never 0% or 100%).
    """
    h, w = caps.shape[:2]
    tot = float(h * w)
    nu0 = ~np.asarray(u0, dtype=bool)
    nuu = ~np.asarray(u_union, dtype=bool)
    a_u0 = float(max(int(nu0.sum()), 1))
    a_uu = float(max(int(nuu.sum()), 1))

    is_k = caps == KEEP
    is_l = caps == CAP_LIGHT
    is_r = caps == INPAINT
    is_e = is_l | is_r

    def _sup_stats(mask_ref: np.ndarray) -> tuple[int, float, float, float, float]:
        m = np.asarray(mask_ref, dtype=bool) & nu0
        n_px = int(m.sum())
        if n_px == 0:
            return 0, float("nan"), float("nan"), float("nan"), float("nan")
        nf = float(n_px)
        return (
            n_px,
            float((m & is_k).sum()) / nf,
            float((m & is_l).sum()) / nf,
            float((m & is_r).sum()) / nf,
            float((m & is_e).sum()) / nf,
        )

    rd_px, rd_k, rd_l, rd_r, rd_e = _sup_stats(road_ref)
    sw_px, sw_k, sw_l, sw_r, sw_e = _sup_stats(sw_ref)
    sk_px, sk_k, sk_l, sk_r, sk_e = _sup_stats(sky_ref)

    def _r(v: float) -> float | str:
        return round(v, 6) if math.isfinite(v) else ""

    return {
        "E_full_frac": round(float(is_e.sum()) / tot, 6),
        "K_u0_frac": round(float((is_k & nu0).sum()) / a_u0, 6),
        "L_u0_frac": round(float((is_l & nu0).sum()) / a_u0, 6),
        "R_u0_frac": round(float((is_r & nu0).sum()) / a_u0, 6),
        "E_u0_frac": round(float((is_e & nu0).sum()) / a_u0, 6),
        "E_u_union_frac": round(float((is_e & nuu).sum()) / a_uu, 6),
        "K_u_union_frac": round(float((is_k & nuu).sum()) / a_uu, 6),
        "road_ref_px": rd_px,
        "road_K_frac": _r(rd_k),
        "road_L_frac": _r(rd_l),
        "road_R_frac": _r(rd_r),
        "road_editable_frac": _r(rd_e),
        "sidewalk_ref_px": sw_px,
        "sidewalk_editable_frac": _r(sw_e),
        "sky_ref_px": sk_px,
        "sky_editable_frac": _r(sk_e),
    }


def compute_semantic_coverage_row(
    sid: str,
    variant: str,
    s2_rows: list[dict[str, Any]],
    s2_masks: list[np.ndarray],
    prot_union: np.ndarray,
    u0: np.ndarray,
    caps: np.ndarray,
) -> dict[str, Any]:
    """Per-image semantic segmentation coverage & region-count summary (Section 7.1)."""
    h, w = caps.shape[:2]
    nu0 = ~np.asarray(u0, dtype=bool)
    a_nu0 = float(max(int(nu0.sum()), 1))

    grp_masks = {g: np.zeros((h, w), dtype=bool) for g in SEMANTIC_COVERAGE_GROUPS}
    seg_any = np.zeros((h, w), dtype=bool)
    areas: list[int] = []

    for rinfo, m in zip(s2_rows, s2_masks, strict=True):
        mb = np.asarray(m, dtype=bool) & nu0
        area = int(mb.sum())
        if area == 0:
            continue
        seg_any |= mb
        areas.append(area)
        lbl = str(rinfo.get("semantic_label", "")).lower()
        for g, vocab in SEMANTIC_COVERAGE_GROUPS.items():
            if lbl in vocab or any(tok in lbl for tok in vocab):
                grp_masks[g] |= mb

    prot_nu = np.asarray(prot_union, dtype=bool) & nu0
    segmented_total = seg_any | prot_nu
    unseg_nu = nu0 & (~segmented_total)
    bld_m = grp_masks["building"]
    bld_light = float((bld_m & (caps == CAP_LIGHT)).sum()) / float(bld_m.sum()) if bld_m.any() else float("nan")

    out: dict[str, Any] = {
        "sample_id": sid,
        "variant": variant,
        "n_semantic_regions": len(areas),
        "median_region_area_px": round(float(np.median(areas)), 1) if areas else 0.0,
        "segmented_frac": round(float(segmented_total.sum()) / a_nu0, 5),
        "unsegmented_frac": round(float(unseg_nu.sum()) / a_nu0, 5),
        "protected_frac": round(float(prot_nu.sum()) / a_nu0, 5),
        "editable_candidate_frac": round(float((seg_any & (~prot_nu)).sum()) / a_nu0, 5),
        "building_light_frac": round(bld_light, 5) if math.isfinite(bld_light) else "",
    }
    for g, gm in grp_masks.items():
        out[f"cov_{g}_frac"] = round(float(gm.sum()) / a_nu0, 5)
    return out


def compute_r11_8_fragmentation(
    road_ref: np.ndarray,
    caps: np.ndarray,
    mark_dil: np.ndarray,
    u0: np.ndarray,
) -> dict[str, Any]:
    """Road fragmentation metrics with exact 5-tier CC size bins (Section 12.3)."""
    h, w = caps.shape[:2]
    nu0 = ~np.asarray(u0, dtype=bool)
    rd = np.asarray(road_ref, dtype=bool) & nu0
    rd_px = int(rd.sum())
    img_mp = float(h * w) / 1e6

    if rd_px == 0:
        return {
            "road_px": 0,
            "road_editable_frac": "",
            "road_keep_cc": 0,
            "marking_cc_in_road": 0,
            "cc_per_mp_road": "",
            "cc_per_mp_image": 0.0,
            "cc_bin_1_25": 0,
            "cc_bin_26_100": 0,
            "cc_bin_101_500": 0,
            "cc_bin_501_2500": 0,
            "cc_bin_gt_2500": 0,
            "boundary_len_per_1k_editable": "",
            "largest_editable_cc_frac": "",
            "marking_area_in_road_px": 0,
        }

    is_edit = (caps != KEEP) & rd
    is_keep = (caps == KEEP) & rd
    edit_px = int(is_edit.sum())

    lbl_k, n_k = ndimage.label(is_keep)
    sizes = np.bincount(lbl_k.ravel())[1:] if n_k > 0 else np.empty(0, dtype=np.int64)
    b1 = int(np.sum((sizes >= 1) & (sizes <= 25)))
    b2 = int(np.sum((sizes >= 26) & (sizes <= 100)))
    b3 = int(np.sum((sizes >= 101) & (sizes <= 500)))
    b4 = int(np.sum((sizes >= 501) & (sizes <= 2500)))
    b5 = int(np.sum(sizes > 2500))

    mk_rd = np.asarray(mark_dil, dtype=bool) & rd
    _, n_mk = ndimage.label(mk_rd)

    # Boundary transitions between editable and keep inside road
    bnd = 0
    if edit_px > 0:
        bnd += int(np.count_nonzero((is_edit[:, 1:] != is_edit[:, :-1]) & rd[:, 1:] & rd[:, :-1]))
        bnd += int(np.count_nonzero((is_edit[1:, :] != is_edit[:-1, :]) & rd[1:, :] & rd[:-1, :]))
        bnd_per_1k = 1000.0 * float(bnd) / float(edit_px)
        lbl_e, n_e = ndimage.label(is_edit)
        e_sizes = np.bincount(lbl_e.ravel())[1:] if n_e > 0 else np.empty(0, dtype=np.int64)
        largest_e_frac = float(e_sizes.max()) / float(edit_px) if e_sizes.size else 0.0
    else:
        bnd_per_1k = 0.0
        largest_e_frac = 0.0

    rd_mp = float(rd_px) / 1e6
    return {
        "road_px": rd_px,
        "road_editable_frac": round(float(edit_px) / float(rd_px), 6),
        "road_keep_cc": int(n_k),
        "marking_cc_in_road": int(n_mk),
        "cc_per_mp_road": round(float(n_k) / max(rd_mp, 1e-6), 2),
        "cc_per_mp_image": round(float(n_k) / max(img_mp, 1e-6), 2),
        "cc_bin_1_25": b1,
        "cc_bin_26_100": b2,
        "cc_bin_101_500": b3,
        "cc_bin_501_2500": b4,
        "cc_bin_gt_2500": b5,
        "boundary_len_per_1k_editable": round(bnd_per_1k, 2),
        "largest_editable_cc_frac": round(largest_e_frac, 5),
        "marking_area_in_road_px": int(mk_rd.sum()),
    }


def analyze_r11_8_xai_pair(
    sid: str,
    pair_name: str,
    cond: str,
    fused_a: dict[str, Any],
    res_a: dict[str, Any],
    offs_a: dict[int, dict[str, Any]],
    fused_b: dict[str, Any],
    res_b: dict[str, Any],
    offs_b: dict[int, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Full Section 9 XAI diagnostics between two Stage 2 bases (I0<->I1, I1<->I6, I0<->I6)."""
    rows_a, masks_a = fused_a["s2_rows"], fused_a["s2_masks"]
    rows_b, masks_b = fused_b["s2_rows"], fused_b["s2_masks"]
    sc_a = res_a["scored_rows_cons"]
    sc_b = res_b["scored_rows_cons"]

    sha_a = [mask_sha256(m) for m in masks_a]
    sha_b = [mask_sha256(m) for m in masks_b]

    # Map each B region to overlapping A regions of the same semantic label
    a_children_cnt: Counter[int] = Counter()
    b_parents_list: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for j, (rb, mb) in enumerate(zip(rows_b, masks_b, strict=True)):
        lb = str(rb["semantic_label"])
        for i, (ra, ma) in enumerate(zip(rows_a, masks_a, strict=True)):
            if str(ra["semantic_label"]) != lb:
                continue
            ov = int(np.count_nonzero(ma & mb))
            if ov > 0:
                b_parents_list[j].append((i, ov))
                a_children_cnt[i] += 1

    corr_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    high_sens_rows: list[dict[str, Any]] = []
    tiny_merge_rows: list[dict[str, Any]] = []
    low_tau_rows: list[dict[str, Any]] = []
    neg_imp_rows: list[dict[str, Any]] = []

    def _extract_b3_fields(sc_row: dict[str, Any]) -> tuple[float | None, float | None, float | None, int, str]:
        b3 = sc_row.get("B3", {})
        u = b3.get("u")
        raw_i = b3.get("raw_importance", b3.get("I", b3.get("delta_log_odds")))
        tau = b3.get("tau", b3.get("control_quantile"))
        n_ctrl = int(b3.get("n_controls", len(sc_row.get("controls", []))))
        cap = str(sc_row.get("permissions", {}).get(cond, {}).get("B3", "keep")).upper()
        if cap == "LIGHT_ONLY":
            cap = "LIGHT"
        return (
            float(u) if u is not None else None,
            float(raw_i) if raw_i is not None else None,
            float(tau) if tau is not None else None,
            n_ctrl,
            cap,
        )

    for j, (rb, mb) in enumerate(zip(rows_b, masks_b, strict=True)):
        area_b = int(mb.sum())
        if area_b == 0:
            continue
        ub, ib, taub, ncb, cap_b = _extract_b3_fields(sc_b[j])
        ts_b = bool(rb.get("too_small", False))

        # Low control quantile & negative raw importance flags on B
        if taub is not None and taub < 0.005:
            low_tau_rows.append({
                "sample_id": sid, "pair": pair_name, "region_id": rb["region_id"],
                "semantic_label": rb["semantic_label"], "area_px": area_b,
                "tau": round(taub, 6), "u": round(ub, 5) if ub is not None else "", "cap": cap_b,
            })
        if ib is not None and ib < 0.0:
            neg_imp_rows.append({
                "sample_id": sid, "pair": pair_name, "region_id": rb["region_id"],
                "semantic_label": rb["semantic_label"], "area_px": area_b,
                "raw_I": round(ib, 6), "u": round(ub, 5) if ub is not None else "", "cap": cap_b,
            })

        parents = sorted(b_parents_list.get(j, []), key=lambda t: -t[1])
        if not parents:
            corr_rows.append({
                "sample_id": sid, "pair": pair_name, "condition": cond,
                "orig_region_id": "", "new_region_id": rb["region_id"],
                "semantic_label": rb["semantic_label"],
                "orig_area_px": 0, "new_area_px": area_b, "overlap_px": 0, "iou": 0.0,
                "orig_too_small": "", "new_too_small": ts_b,
                "merge_split_status": "appeared", "n_orig_parents": 0, "n_new_children": 1,
                "orig_u": "", "new_u": round(ub, 5) if ub is not None else "",
                "orig_cap": "NONE", "new_cap": cap_b, "permission_flipped": False,
                "n_valid_controls_new": ncb,
            })
            continue

        best_i, best_ov = parents[0]
        ra, ma = rows_a[best_i], masks_a[best_i]
        area_a = int(ma.sum())
        union_ab = area_a + area_b - best_ov
        iou = float(best_ov) / float(max(union_ab, 1))
        ua, ia, taua, nca, cap_a = _extract_b3_fields(sc_a[best_i])
        ts_a = bool(ra.get("too_small", False))

        n_par = len(parents)
        n_chi = int(a_children_cnt[best_i])
        if sha_a[best_i] == sha_b[j]:
            ms_status = "identical"
        elif n_par > 1 and n_chi > 1:
            ms_status = "merge_and_split"
        elif n_par > 1:
            ms_status = "merged"
        elif n_chi > 1:
            ms_status = "split"
        else:
            ms_status = "1to1_geometry_change"

        flipped = cap_a != cap_b
        corr_rows.append({
            "sample_id": sid, "pair": pair_name, "condition": cond,
            "orig_region_id": ra["region_id"], "new_region_id": rb["region_id"],
            "semantic_label": rb["semantic_label"],
            "orig_area_px": area_a, "new_area_px": area_b, "overlap_px": best_ov, "iou": round(iou, 5),
            "orig_too_small": ts_a, "new_too_small": ts_b,
            "merge_split_status": ms_status, "n_orig_parents": n_par, "n_new_children": n_chi,
            "orig_u": round(ua, 5) if ua is not None else "",
            "new_u": round(ub, 5) if ub is not None else "",
            "orig_cap": cap_a, "new_cap": cap_b, "permission_flipped": flipped,
            "n_valid_controls_new": ncb,
        })

        # Detect B09-type tiny-region merge into editable parent!
        for pi, pov in parents:
            if bool(rows_a[pi].get("too_small", False)) and (not ts_b) and cap_b in ("LIGHT", "INPAINT"):
                tiny_merge_rows.append({
                    "sample_id": sid, "pair": pair_name, "condition": cond,
                    "tiny_orig_region_id": rows_a[pi]["region_id"],
                    "tiny_orig_area_px": int(masks_a[pi].sum()),
                    "merged_new_region_id": rb["region_id"],
                    "merged_new_area_px": area_b,
                    "semantic_label": rb["semantic_label"],
                    "overlap_px": pov,
                    "orig_cap": "KEEP",
                    "new_cap": cap_b,
                    "new_u": round(ub, 5) if ub is not None else "",
                })

        if ms_status != "identical":
            du = (ub - ua) if (ua is not None and ub is not None) else float("nan")
            ctrl_ch = (
                offs_a.get(best_i, {}).get("offsets") != offs_b.get(j, {}).get("offsets")
            ) if (best_i in offs_a and j in offs_b) else False
            drec = {
                "sample_id": sid, "pair": pair_name, "condition": cond,
                "orig_region_id": ra["region_id"], "new_region_id": rb["region_id"],
                "semantic_label": rb["semantic_label"],
                "iou": round(iou, 5), "area_ratio": round(float(area_b) / float(max(area_a, 1)), 4),
                "merge_split_status": ms_status,
                "orig_u": round(ua, 5) if ua is not None else "",
                "new_u": round(ub, 5) if ub is not None else "",
                "delta_u": round(du, 5) if math.isfinite(du) else "",
                "orig_cap": cap_a, "new_cap": cap_b,
                "permission_flipped": flipped,
                "control_realization_changed": ctrl_ch,
                "pixels_affected": area_b,
            }
            delta_rows.append(drec)
            if flipped:
                cross_rows.append(drec)
            if (iou >= 0.80 and flipped) or (iou >= 0.85 and math.isfinite(du) and abs(du) >= 0.25):
                high_sens_rows.append({
                    **drec,
                    "sensitivity_flag": "high_iou_permission_flip" if flipped else "high_iou_large_delta_u",
                })

    return {
        "correspondence": corr_rows,
        "score_deltas": delta_rows,
        "threshold_crossings": cross_rows,
        "high_sensitivity": high_sens_rows,
        "tiny_merges": tiny_merge_rows,
        "low_tau": low_tau_rows,
        "neg_imp": neg_imp_rows,
    }


def sample_r11_8_blinded_audit_points(
    sid: str,
    rgb_x: np.ndarray,
    u0: np.ndarray,
    u_nav: np.ndarray,
    p_imm: np.ndarray,
    road_ref: np.ndarray,
    sw_ref: np.ndarray,
    sky_ref: np.ndarray,
    bld_ref: np.ndarray,
    veg_ref: np.ndarray,
    veh_ref: np.ndarray,
    mark_i0: np.ndarray,
    mark_i1: np.ndarray,
    mark_i6: np.ndarray,
    wide_faded_new: np.ndarray,
    thin_b0: np.ndarray,
    caps_b: np.ndarray,
    caps_i0: np.ndarray,
    caps_i1: np.ndarray,
    caps_i6: np.ndarray,
    seed_stream: str = "r11.8-independent-blinded-audit-v1",
) -> list[dict[str, Any]]:
    """Sample EXACTLY 20 disjoint unique blinded audit points per source (15 Set A + 5 Set B).

    Across 160 sources -> 2,400 Set A probability-stratified + 800 Set B targeted = 3,200 unique points!
    Set A forms a STRICT DISJOINT PARTITION of Omega\\U0 so every eligible pixel has positive
    inclusion probability and exact Horvitz-Thompson weights without single-source blowout.
    """
    h, w = rgb_x.shape[:2]
    nu0 = ~np.asarray(u0, dtype=bool)
    rng = random.Random(int(hashlib.sha256(f"{seed_stream}:{sid}".encode("utf-8")).hexdigest()[:16], 16))

    rs_ref = (np.asarray(road_ref, dtype=bool) | np.asarray(sw_ref, dtype=bool)) & nu0
    mk_union = (np.asarray(mark_i0, dtype=bool) | np.asarray(mark_i1, dtype=bool) | np.asarray(mark_i6, dtype=bool)) & nu0
    rel_union = (np.asarray(mark_i0, dtype=bool) & (~np.asarray(mark_i6, dtype=bool))) & rs_ref
    thin_u = np.asarray(thin_b0, dtype=bool) & nu0
    unav_u = np.asarray(u_nav, dtype=bool) & nu0
    veh_imm = (np.asarray(veh_ref, dtype=bool) | np.asarray(p_imm, dtype=bool)) & nu0

    # STRICTLY DISJOINT 7-STRATUM PARTITION OF Omega\U0 (every pixel belongs to EXACTLY 1 stratum!)
    assigned = np.zeros((h, w), dtype=bool)

    def _claim(mask: np.ndarray) -> np.ndarray:
        nonlocal assigned
        m = np.asarray(mask, dtype=bool) & nu0 & (~assigned)
        assigned |= m
        return m

    s_a1_ui_nav = _claim(unav_u)
    s_a2_thin = _claim(thin_u)
    s_a3_mk_keep = _claim(mk_union & rs_ref & (~rel_union))
    s_a4_mk_rel = _claim(rel_union)
    s_a5_road_bg = _claim(rs_ref)
    s_a6_veh_prot = _claim(veh_imm)
    s_a7_nonroad_bg = _claim(nu0)  # catches ALL remaining non-U0 pixels (sky, building, veg, unseg)!

    set_a_strata = [
        ("A1_nav_ui_union", s_a1_ui_nav, 1),
        ("A2_thin_union", s_a2_thin, 1),
        ("A3_road_marking_union", s_a3_mk_keep, 3),
        ("A4_road_released_union", s_a4_mk_rel, 2),
        ("A5_unprotected_road", s_a5_road_bg, 3),
        ("A6_vehicle_person_imm", s_a6_veh_prot, 2),
        ("A7_nonroad_sky_bld_veg_bg", s_a7_nonroad_bg, 3),
    ]
    # Reallocate empty-stratum quotas deterministically to largest non-empty strata so Set A == 15 pts/source!
    quotas: dict[str, int] = {}
    spare = 0
    for sname, smask, q in set_a_strata:
        cnt = int(smask.sum())
        if cnt == 0:
            quotas[sname] = 0
            spare += q
        else:
            take = min(q, cnt)
            quotas[sname] = take
            spare += q - take

    # Distribute spare quota across road/non-road strata
    fill_order = ["A3_road_marking_union", "A5_unprotected_road", "A6_vehicle_person_imm", "A7_nonroad_sky_bld_veg_bg", "A4_road_released_union"]
    smask_map = {n: m for n, m, _ in set_a_strata}
    while spare > 0:
        progressed = False
        for fn in fill_order:
            if spare <= 0:
                break
            if int(smask_map[fn].sum()) > quotas[fn]:
                quotas[fn] += 1
                spare -= 1
                progressed = True
        if not progressed:
            break

    used_coords: set[tuple[int, int]] = set()
    points: list[dict[str, Any]] = []
    pt_idx = 0

    def _sample_from_mask(mask: np.ndarray, k: int) -> list[tuple[int, int]]:
        ys, xs = np.nonzero(mask)
        n = len(ys)
        if n == 0 or k <= 0:
            return []
        # Deterministic random draws with spatial spread preference
        idxs = list(range(n))
        chosen: list[tuple[int, int]] = []
        tries = 0
        while len(chosen) < min(k, n) and tries < k * 40:
            tries += 1
            ri = idxs[rng.randrange(n)]
            cand = (int(xs[ri]), int(ys[ri]))
            if cand in used_coords:
                continue
            if len(chosen) > 0 and tries < k * 20:
                if any((cand[0] - cx) ** 2 + (cand[1] - cy) ** 2 < 225 for cx, cy in chosen):
                    continue
            used_coords.add(cand)
            chosen.append(cand)
        if len(chosen) < min(k, n):
            rng.shuffle(idxs)
            for ri in idxs:
                if len(chosen) >= min(k, n):
                    break
                cand = (int(xs[ri]), int(ys[ri]))
                if cand not in used_coords:
                    used_coords.add(cand)
                    chosen.append(cand)
        return chosen

    def _make_record(x: int, y: int, audit_set: str, stratum: str, s_area: int, n_samp: int) -> dict[str, Any]:
        nonlocal pt_idx
        pt_idx += 1
        inc_p = (float(n_samp) / float(s_area)) if (audit_set == "probability_stratified" and s_area > 0) else float("nan")
        pw = (float(s_area) / float(n_samp)) if (audit_set == "probability_stratified" and n_samp > 0) else float("nan")
        return {
            "sample_id": sid,
            "point_index": pt_idx,
            "blind_point_id": f"{sid}_P{pt_idx:02d}",
            "audit_set": audit_set,
            "stratum": stratum,
            "x": x,
            "y": y,
            "stratum_area_px": s_area,
            "stratum_n_sampled": n_samp,
            "inclusion_prob": round(inc_p, 8) if math.isfinite(inc_p) else "",
            "point_pixel_weight": round(pw, 4) if math.isfinite(pw) else "",
            "B_original_cap": _cap_str(caps_b[y, x]),
            "I0_cap": _cap_str(caps_i0[y, x]),
            "I1_cap": _cap_str(caps_i1[y, x]),
            "I6_cap": _cap_str(caps_i6[y, x]),
            "I0_mark": bool(mark_i0[y, x]),
            "I1_mark": bool(mark_i1[y, x]),
            "I6_mark": bool(mark_i6[y, x]),
            "I6_wide_faded": bool(wide_faded_new[y, x]),
            "I6_thin_b0": bool(thin_b0[y, x]),
            "I6_u_nav": bool(u_nav[y, x]),
            "in_P_immutable": bool(p_imm[y, x]),
            "I0_prot": bool(mark_i0[y, x] | p_imm[y, x]),
            "I1_prot": bool(mark_i1[y, x] | p_imm[y, x]),
            "I6_prot": bool(mark_i6[y, x] | p_imm[y, x] | thin_b0[y, x] | u_nav[y, x]),
        }

    # Emit Set A (15 points)
    for sname, smask, _ in set_a_strata:
        q = quotas[sname]
        if q <= 0:
            continue
        area_s = int(smask.sum())
        pts = _sample_from_mask(smask, q)
        for px, py in pts:
            points.append(_make_record(px, py, "probability_stratified", sname, area_s, len(pts)))

    # Emit Set B Targeted Safety & Failure (5 points, strictly disjoint from Set A!)
    k2r_i6 = (caps_i0 == KEEP) & (caps_i6 == INPAINT) & nu0
    k2l_i6 = (caps_i0 == KEEP) & (caps_i6 == CAP_LIGHT) & nu0
    l2r_i6 = (caps_i0 == CAP_LIGHT) & (caps_i6 == INPAINT) & nu0
    wf_only = np.asarray(wide_faded_new, dtype=bool) & (~np.asarray(mark_i1, dtype=bool)) & nu0
    disagree_i1_i6 = (caps_i1 != caps_i6) & nu0
    sky_edge = np.asarray(sky_ref, dtype=bool) & nu0 & (thin_u | (caps_i6 == INPAINT))
    bld_text_cand = np.asarray(bld_ref, dtype=bool) & nu0
    veh_bnd = (ndimage.binary_dilation(veh_imm, iterations=3) & (~veh_imm)) & nu0

    set_b_specs = [
        ("B1_crit_K2R_or_L2R", k2r_i6 | l2r_i6),
        ("B2_wide_faded_or_I1_I6_disagree", wf_only | disagree_i1_i6),
        ("B3_K2L_or_road_release", k2l_i6 | rel_union),
        ("B4_veh_boundary_or_bld_text", veh_bnd | bld_text_cand),
        ("B5_thin_ui_or_sky", unav_u | thin_u | sky_edge),
    ]
    n_b_got = 0
    for bname, bmask in set_b_specs:
        pts = _sample_from_mask(bmask, 1)
        if pts:
            px, py = pts[0]
            points.append(_make_record(px, py, "targeted_failure", bname, int(bmask.sum()), 1))
            n_b_got += 1
    while n_b_got < 5:
        pts = _sample_from_mask(nu0, 1)
        if not pts:
            break
        px, py = pts[0]
        points.append(_make_record(px, py, "targeted_failure", "B_fallback_nonui", int(nu0.sum()), 1))
        n_b_got += 1

    return points


def select_r11_8_components(
    sid: str,
    cond: str,
    mark_i1: np.ndarray,
    wide_faded_new: np.ndarray,
    thin_b0: np.ndarray,
    u_nav: np.ndarray,
    released_bg: np.ndarray,
    seed_stream: str = "r11.8-comp-audit-v1",
    target_per_slot: int = 3,
) -> list[dict[str, Any]]:
    """Select up to 3 representative components per image -> ~480 component-level audit cases across 160 images."""
    rng = random.Random(int(hashlib.sha256(f"{seed_stream}:{sid}".encode("utf-8")).hexdigest()[:16], 16))
    sources = [
        ("wide_or_faded_new", wide_faded_new, 20),
        ("thin_b0_pred", thin_b0, 15),
        ("nav_ui_pred", u_nav, 30),
        ("large_released_bg", released_bg, 60),
        ("m4_road_marking", mark_i1, 20),
    ]
    cands: list[dict[str, Any]] = []
    for origin, mask, min_area in sources:
        mb = np.asarray(mask, dtype=bool)
        if not mb.any():
            continue
        lbl, n = ndimage.label(mb)
        valid = []
        for cid in range(1, n + 1):
            ys, xs = np.nonzero(lbl == cid)
            area = len(ys)
            if area < min_area:
                continue
            valid.append((area, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        if valid:
            # Prefer larger representative components deterministically with mild shuffle among top-5
            valid.sort(key=lambda t: -t[0])
            top = valid[: min(5, len(valid))]
            pick = top[rng.randrange(len(top))]
            cands.append({
                "sample_id": sid,
                "condition": cond,
                "origin_kind": origin,
                "area_px": pick[0],
                "x0": pick[1],
                "y0": pick[2],
                "x1": pick[3],
                "y1": pick[4],
            })
    rng.shuffle(cands)
    # Prioritize diverse origins
    return cands[:target_per_slot]


def compute_ht_ess_and_loso(
    points: list[dict[str, Any]],
    pred_key: str,
    pos_labels: set[str],
    neg_labels: set[str],
    positive_values: set[str] = frozenset({"KEEP", "TRUE", "True", "1"}),
    weighted: bool = True,
) -> dict[str, Any]:
    """Compute Recall, Precision, F1, FPR, FDR, ESS, Top-1 Source Weight Share & LOSO sensitivity."""
    tp = fp = fn = tn = 0.0
    pos_weights: list[float] = []
    pos_w_by_src: dict[str, float] = defaultdict(float)

    for p in points:
        lbl = str(p.get("fine_label", ""))
        if lbl not in pos_labels and lbl not in neg_labels:
            continue
        w = float(p["point_pixel_weight"]) if (weighted and str(p.get("point_pixel_weight", "")) != "") else 1.0
        pred_pos = str(p.get(pred_key, "")).strip() in positive_values
        if lbl in pos_labels:
            pos_weights.append(w)
            pos_w_by_src[str(p["sample_id"])] += w
            if pred_pos:
                tp += w
            else:
                fn += w
        else:
            if pred_pos:
                fp += w
            else:
                tn += w

    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2.0 * prec * rec / (prec + rec)) if (math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fdr = fp / (tp + fp) if (tp + fp) > 0 else float("nan")

    # Effective sample size on positive weights
    w_arr = np.asarray(pos_weights, dtype=np.float64)
    ess = float((w_arr.sum() ** 2) / max(float((w_arr ** 2).sum()), 1e-12)) if w_arr.size else 0.0
    tot_pos_w = float(w_arr.sum()) if w_arr.size else 0.0
    top_src, top_w = max(pos_w_by_src.items(), key=lambda kv: kv[1]) if pos_w_by_src else ("", 0.0)
    top1_share = (top_w / tot_pos_w) if tot_pos_w > 0 else float("nan")

    # Leave-one-source-out recall range
    loso_recs: list[float] = []
    for drop_s in pos_w_by_src:
        tp_d = fn_d = 0.0
        for p in points:
            if str(p["sample_id"]) == drop_s or str(p.get("fine_label", "")) not in pos_labels:
                continue
            w = float(p["point_pixel_weight"]) if (weighted and str(p.get("point_pixel_weight", "")) != "") else 1.0
            if str(p.get(pred_key, "")).strip() in positive_values:
                tp_d += w
            else:
                fn_d += w
        if (tp_d + fn_d) > 0:
            loso_recs.append(tp_d / (tp_d + fn_d))

    def _r(v: float) -> float | str:
        return round(v, 6) if math.isfinite(v) else ""

    return {
        "n_pos_pts": len(pos_weights),
        "tp": round(tp, 2),
        "fp": round(fp, 2),
        "fn": round(fn, 2),
        "tn": round(tn, 2),
        "recall": _r(rec),
        "precision": _r(prec),
        "f1": _r(f1),
        "fpr": _r(fpr),
        "fdr": _r(fdr),
        "pos_ess": round(ess, 2),
        "top1_pos_source": top_src,
        "top1_pos_weight_share": _r(top1_share),
        "loso_recall_min": _r(min(loso_recs)) if loso_recs else "",
        "loso_recall_max": _r(max(loso_recs)) if loso_recs else "",
    }


def clopper_pearson_upper_95(k: int, n: int) -> float:
    """Exact one-sided 95% upper confidence bound (Clopper-Pearson) for k failures in n trials."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(0.95, k + 1, n - k))


def country_clustered_paired_bootstrap(
    deltas: np.ndarray,
    countries: list[str],
    n_boot: int = 10000,
    seed: int = 118042,
) -> tuple[float, float]:
    """Country-clustered bootstrap 95% CI to account for intra-country correlation (Section 14)."""
    by_c: dict[str, list[float]] = defaultdict(list)
    for d, c in zip(deltas, countries, strict=True):
        if math.isfinite(float(d)):
            by_c[c].append(float(d))
    c_keys = sorted(by_c.keys())
    if len(c_keys) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    c_arrs = [np.asarray(by_c[c], dtype=np.float64) for c in c_keys]
    n_c = len(c_arrs)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picks = rng.integers(0, n_c, size=n_c)
        tot_s = 0.0
        tot_n = 0
        for pi in picks:
            tot_s += float(c_arrs[pi].sum())
            tot_n += int(c_arrs[pi].size)
        boot_means[b] = tot_s / max(tot_n, 1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)
