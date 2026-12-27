"""Experimental Phase 5 Round 11.3: Hybrid Segmentation Safety, Component Attribution &
Geographic Evidence Validation (S0-S8 + Ablations A-E + CRN/Parity + 480-pt Disjoint Blinded Audit).

Strictly isolated experimental namespace. Reuses locked deterministic primitives from Round 11.2
without modifying core Stage 1-3, configs/base.json, configs/r42.json, or historical artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, label as nd_label, maximum_filter, minimum_filter

from geocera.evidence.regions import EDITABLE, SKY, scoring_regions
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.models.segmentation import box_mask
from geocera.randomness import child_seed

from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    GEOCERA_EDITABLE_BUCKETS,
    _disk_struct,
    aggregate_dense_scores_to_taxonomy,
    apply_h1_compound_correction,
    apply_h2_road_marking_refinement,
    build_ui_guard,
    holm_bonferroni,
    mask_sha256,
    paired_source_comparison,
    source_level_summary,
)

R11_3_ALGORITHM_VERSION = "round11.3-safety-attribution-v1"

SENSITIVE_AUDIT_CATS = {"vehicle_person", "sign_text_marking_geo", "indoor_surface", "other_ambiguous"}
EDITABLE_AUDIT_CATS = {"sky_cloud", "road_asphalt", "sidewalk_pavement", "building_house_storefront", "tree_vegetation"}
OPTIONAL_AUDIT_CATS = {"wall_fence", "grass_field"}
SEM_KEEP_AUDIT_CATS = {"mountain_rock_soil", "water"}


def load_round11_3_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Decoupled Dense Fusion (Supports S3-S8, Ablation B OFAT, Ablation C, Ablation E)
# ---------------------------------------------------------------------------


def fuse_stage1_with_dense_decoupled(
    variant_name: str,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    s1_prot_seg: np.ndarray,
    u_guard: np.ndarray,
    dense_agg: dict[str, Any],
    *,
    tau_add: float,
    tau_guard: float,
    fusion_cfg: dict[str, Any],
    evidence_cfg: dict[str, Any],
    region_id_prefix: str | None = None,
    extra_guard_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Hybrid Stage 1 fusion with decoupled confidence thresholds `tau_add` and `tau_guard`.

    Invariants:
      - U_unseg = non-UI pixels outside ALL non-scene Stage 1 masks and existing protection.
      - P_existing = U_guard | s1_prot_seg | T1/non-editable/empty-box masks.
      - M_guard = (mapped_pred == protected) & (mapped_p_max >= tau_guard) & (~P_existing).
      - M_add   = U_unseg & editable & (mapped_p_max >= tau_add) & (~P_existing) & (~D_protect_guard) & (~extra_guard).
      - When `tau_add == tau_guard == 0.70`, `extra_guard_mask is None`, and `region_id_prefix` matches
        Round 11.2 (`'h5'` or `'h6'`), output is 100% BIT-EXACT with `fuse_h2_with_dense_fallback()`.
    """
    h, w = u_guard.shape
    ug = np.asarray(u_guard, dtype=bool)
    p_seg = np.asarray(s1_prot_seg, dtype=bool)
    min_cc_px = int(fusion_cfg["min_new_cc_pixels"])
    prefix = (region_id_prefix if region_id_prefix is not None else variant_name).lower()

    s1_any_non_scene = np.zeros((h, w), dtype=bool)
    p_existing = ug | p_seg
    for i, row in enumerate(s1_rows):
        if row["tier"] == "scene":
            continue
        m = np.asarray(s1_masks[i], dtype=bool)
        s1_any_non_scene |= m
        lbl = str(row["semantic_label"])
        if row["tier"] == "T1" or lbl not in EDITABLE or not m.any():
            p_existing |= m if m.any() else box_mask(row["box_xyxy"], (h, w))

    u_unseg = (~ug) & (~p_existing) & (~s1_any_non_scene)

    mapped_pred = dense_agg["mapped_pred"]
    mapped_p_max = dense_agg["mapped_p_max"]
    add_conf_ok = mapped_p_max >= np.float32(tau_add)
    guard_conf_ok = mapped_p_max >= np.float32(tau_guard)

    prot_bidx = GEOCERA_DENSE_BUCKETS.index("protected")
    d_protect = (mapped_pred == prot_bidx) & guard_conf_ok
    m_guard = d_protect & (~p_existing)
    if extra_guard_mask is not None:
        eg = np.asarray(extra_guard_mask, dtype=bool) & (~p_existing)
    else:
        eg = np.zeros((h, w), dtype=bool)
    total_guard = m_guard | eg
    m_guard_in_s1_edit = total_guard & s1_any_non_scene
    m_guard_in_unseg = total_guard & u_unseg

    editable_bidxs = [GEOCERA_DENSE_BUCKETS.index(b) for b in GEOCERA_DENSE_BUCKETS if b in GEOCERA_EDITABLE_BUCKETS]
    d_edit_any = np.isin(mapped_pred, editable_bidxs)
    m_add_raw = u_unseg & d_edit_any & add_conf_ok & (~p_existing) & (~d_protect) & (~eg)

    fused_rows = [dict(r) for r in s1_rows]
    fused_masks_list = [np.asarray(s1_masks[i], dtype=bool) for i in range(len(s1_rows))]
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
            rid = f"d_{prefix}_{bname}_{kept_idx:03d}"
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

    protected_fused = ug | p_seg | total_guard
    stacked_masks = np.stack(fused_masks_list, axis=0) if fused_masks_list else np.empty((0, h, w), dtype=bool)
    s2_rows, s2_masks = scoring_regions(fused_rows, stacked_masks, protected_fused, evidence_cfg)

    return {
        "rows": fused_rows,
        "masks": stacked_masks,
        "protected_union": protected_fused,
        "s2_rows": s2_rows,
        "s2_masks": s2_masks,
        "u_unseg": u_unseg,
        "p_existing": p_existing,
        "m_add_raw": m_add_raw,
        "m_add_accepted": m_add_accepted,
        "m_add_dropped_tiny_px": m_add_dropped_tiny_px,
        "m_guard": m_guard,
        "extra_guard": eg,
        "total_guard": total_guard,
        "m_guard_in_s1_edit": m_guard_in_s1_edit,
        "m_guard_in_unseg": m_guard_in_unseg,
        "added_class_px": added_class_px,
        "new_parent_ids": new_parent_ids,
    }


# ---------------------------------------------------------------------------
# Ablation A — Conservative Missing-Evidence Safety Policy (Dense-Added Only)
# ---------------------------------------------------------------------------


def apply_conservative_missing_evidence_policy(
    scored_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    cond: str,
) -> dict[str, Any]:
    """Force any newly added dense region lacking valid B3 evidence (`u is None`, i.e., too_small
    or insufficient_controls) to KEEP, while preserving Stage 1 regions and valid-u dense regions.
    """
    modified_rows: list[dict[str, Any]] = []
    n_locked_regions = 0
    n_locked_too_small = 0
    n_locked_insuff = 0
    locked_px = 0
    locked_areas: list[int] = []

    for r2, m2 in zip(scored_rows, s2_masks, strict=True):
        is_dense = str(r2["parent_region_id"]).startswith("d_")
        has_valid_u = r2["B3"]["u"] is not None
        if is_dense and (not has_valid_u):
            # Clone cleanly and set B3 cap to keep for this condition
            r_new = {**r2, "permissions": {c: dict(v) for c, v in r2["permissions"].items()}}
            r_new["permissions"][cond]["B3"] = "keep"
            modified_rows.append(r_new)
            n_locked_regions += 1
            if r2["too_small"]:
                n_locked_too_small += 1
            else:
                n_locked_insuff += 1
            apx = int(m2.sum())
            locked_px += apx
            locked_areas.append(apx)
        else:
            modified_rows.append(r2)

    caps_cons = permissions(modified_rows, s2_masks, prot_union, "B3", cond)
    return {
        "caps_b3_cons": caps_cons,
        "rows_cons": modified_rows,
        "n_locked_regions": n_locked_regions,
        "n_locked_too_small": n_locked_too_small,
        "n_locked_insuff": n_locked_insuff,
        "locked_px": locked_px,
        "locked_areas": locked_areas,
    }


# ---------------------------------------------------------------------------
# Ablation C — True Attainable Post-CC-Filtered Coverage-Matched Binary Search
# ---------------------------------------------------------------------------


def _post_cc_accepted_count(
    mapped_pred: np.ndarray,
    mapped_p_max: np.ndarray,
    eligible_mask: np.ndarray,
    tau_add: float,
    min_cc_px: int,
) -> int:
    m_raw = eligible_mask & (mapped_p_max >= np.float32(tau_add))
    if not m_raw.any():
        return 0
    tot = 0
    for bname in GEOCERA_DENSE_BUCKETS:
        if bname not in GEOCERA_EDITABLE_BUCKETS:
            continue
        bidx = GEOCERA_DENSE_BUCKETS.index(bname)
        cm = m_raw & (mapped_pred == bidx)
        if not cm.any():
            continue
        _, cn = nd_label(cm)
        if cn == 0:
            continue
        cc_l, _ = nd_label(cm)
        sizes = np.bincount(cc_l.ravel())[1:]
        tot += int(sizes[sizes >= min_cc_px].sum())
    return tot


def find_attainable_coverage_matched_tau_add(
    dense_agg: dict[str, Any],
    u_unseg: np.ndarray,
    p_existing: np.ndarray,
    target_accepted_px: int,
    *,
    min_cc_px: int = 64,
    tau_guard: float = 0.70,
    steps: int = 24,
) -> dict[str, Any]:
    """Binary search `tau_add` to match `target_accepted_px` AFTER `min_cc_px` filtering.

    Since `accepted_px(tau_add)` is monotonically non-increasing in `tau_add`, 24 iterations of
    binary search over `[0.0, 1.0]` achieves ~6e-8 threshold precision and finds the exact closest
    realizable post-CC pixel budget!
    """
    mapped_pred = dense_agg["mapped_pred"]
    mapped_p_max = dense_agg["mapped_p_max"]
    prot_bidx = GEOCERA_DENSE_BUCKETS.index("protected")
    d_protect = (mapped_pred == prot_bidx) & (mapped_p_max >= np.float32(tau_guard))
    editable_bidxs = [GEOCERA_DENSE_BUCKETS.index(b) for b in GEOCERA_DENSE_BUCKETS if b in GEOCERA_EDITABLE_BUCKETS]
    elig = u_unseg & (~p_existing) & (~d_protect) & np.isin(mapped_pred, editable_bidxs)

    max_att = _post_cc_accepted_count(mapped_pred, mapped_p_max, elig, 0.0, min_cc_px)
    if target_accepted_px <= 0 or max_att == 0:
        return {
            "matched_tau_add": 1.0,
            "target_px": int(target_accepted_px),
            "max_attainable_px": int(max_att),
            "realized_px": 0,
            "residual_px": -int(target_accepted_px),
            "residual_rel": 0.0 if target_accepted_px == 0 else -1.0,
        }
    if target_accepted_px >= max_att:
        return {
            "matched_tau_add": 0.0,
            "target_px": int(target_accepted_px),
            "max_attainable_px": int(max_att),
            "realized_px": int(max_att),
            "residual_px": int(max_att - target_accepted_px),
            "residual_rel": float(max_att - target_accepted_px) / float(target_accepted_px),
        }

    lo, hi = 0.0, 1.0
    best_tau = 0.70
    best_px = _post_cc_accepted_count(mapped_pred, mapped_p_max, elig, best_tau, min_cc_px)
    best_err = abs(best_px - target_accepted_px)

    for _ in range(int(steps)):
        mid = 0.5 * (lo + hi)
        px = _post_cc_accepted_count(mapped_pred, mapped_p_max, elig, mid, min_cc_px)
        err = abs(px - target_accepted_px)
        if err < best_err:
            best_err = err
            best_tau = mid
            best_px = px
        if px == target_accepted_px:
            break
        elif px > target_accepted_px:
            lo = mid
        else:
            hi = mid

    return {
        "matched_tau_add": float(best_tau),
        "target_px": int(target_accepted_px),
        "max_attainable_px": int(max_att),
        "realized_px": int(best_px),
        "residual_px": int(best_px - target_accepted_px),
        "residual_rel": float(best_px - target_accepted_px) / float(max(target_accepted_px, 1)),
    }


# ---------------------------------------------------------------------------
# Ablation E — General Photometric/Geometric Road Paint & Nav-Chevron Guard
# ---------------------------------------------------------------------------


def build_road_paint_nav_guard(
    rgb_x: np.ndarray,
    road_sidewalk_mask: np.ndarray,
    guard_cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Detect high-contrast white StreetView nav chevrons/stripes and saturated colored road paint
    uniformly across all images using purely general photometric + local-contrast rules.

    ZERO slot hardcoding, ZERO coordinate exceptions!
    """
    h, w = rgb_x.shape[:2]
    rs = np.asarray(road_sidewalk_mask, dtype=bool)
    if not rs.any():
        z = np.zeros((h, w), dtype=bool)
        return {"nav_white_mask": z, "colored_paint_mask": z, "combined_guard": z}

    arr = rgb_x.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    bright = (r + 2.0 * g + b) * 0.25
    bg = maximum_filter(minimum_filter(bright, size=11), size=11)
    contrast = bright - bg

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    span = cmax - cmin
    sat = np.where(cmax > 1e-6, span / np.maximum(cmax, 1e-6), 0.0)
    val = cmax / 255.0

    # 1. Crisp bright white StreetView navigation chevrons & high-contrast white road stripes
    nav_white = (
        rs
        & (cmin >= float(guard_cfg["white_nav_min_rgb"]))
        & (span <= float(guard_cfg["white_nav_max_chroma_span"]))
        & (contrast >= float(guard_cfg["white_nav_min_local_contrast"]))
    )

    # 2. Saturated colored road markings / yellow centerlines / red-teal circuit borders
    colored = (
        rs
        & (sat >= float(guard_cfg["colored_paint_min_sat"]))
        & (val >= float(guard_cfg["colored_paint_min_val"]))
        & (contrast >= float(guard_cfg["colored_paint_min_local_contrast"]))
    )

    raw = nav_white | colored
    rad = int(guard_cfg.get("dilate_radius_px", 2))
    if raw.any() and rad > 0:
        comb = binary_dilation(raw, structure=_disk_struct(rad)) & rs
    else:
        comb = raw
    return {
        "nav_white_mask": nav_white,
        "colored_paint_mask": colored,
        "combined_guard": comb,
    }


# ---------------------------------------------------------------------------
# Mutually Exclusive 6-Stratum Blinded Audit Sampler (12 pts/slot = 480 pts)
# ---------------------------------------------------------------------------


def sample_mutually_exclusive_blinded_points(
    sample_id: str,
    source_id: str,
    u_guard: np.ndarray,
    high_risk_marking_nav: np.ndarray,
    new_k_to_r: np.ndarray,
    new_m_guard: np.ndarray,
    backbone_disagree: np.ndarray,
    new_k_to_l: np.ndarray,
    audit_cfg: dict[str, Any],
    *,
    root_seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct an EXACT mutually exclusive & collectively exhaustive 6-stratum partition of `~U_guard`
    and draw `points_per_slot` (default 12) stratified points with exact Horvitz-Thompson weights!

    Because S1..S6 partition `~U_guard` without overlap:
      - Every pixel p in `~U_guard` belongs to EXACTLY ONE stratum s in {S1..S6}.
      - Inclusion probability pi_i = n_s / N_s is mathematically exact (ZERO overlap distortion!).
      - Horvitz-Thompson weight w_i = N_s / n_s sums over sampled points to `|~U_guard|` whenever all
        non-empty strata receive >= 1 sample!
    """
    n_tot = int(audit_cfg["points_per_slot"])
    target_per = int(audit_cfg.get("target_per_stratum", 2))
    valid = ~np.asarray(u_guard, dtype=bool)

    s1 = np.asarray(high_risk_marking_nav, dtype=bool) & valid
    taken = s1.copy()
    s2 = np.asarray(new_k_to_r, dtype=bool) & valid & (~taken)
    taken |= s2
    s3 = np.asarray(new_m_guard, dtype=bool) & valid & (~taken)
    taken |= s3
    s4 = np.asarray(backbone_disagree, dtype=bool) & valid & (~taken)
    taken |= s4
    s5 = np.asarray(new_k_to_l, dtype=bool) & valid & (~taken)
    taken |= s5
    s6 = valid & (~taken)

    # Verify exact partition invariant
    assert int(s1.sum() + s2.sum() + s3.sum() + s4.sum() + s5.sum() + s6.sum()) == int(valid.sum())

    strata = [
        ("S1_high_risk_marking_nav", s1),
        ("S2_new_k_to_r", s2),
        ("S3_new_m_guard", s3),
        ("S4_backbone_disagree", s4),
        ("S5_new_k_to_l", s5),
        ("S6_remaining_non_ui", s6),
    ]
    avail = [(name, m, int(m.sum())) for name, m in strata]

    # Allocate target_per (2) per non-empty stratum; reallocate unused quota to non-empty high-interest strata first
    alloc = [min(target_per, cnt) for _, _, cnt in avail]
    rem = n_tot - sum(alloc)
    # Round-robin redistribution across non-empty strata in priority order (S1..S6)
    while rem > 0:
        progressed = False
        for idx in range(len(avail)):
            if rem <= 0:
                break
            if avail[idx][2] - alloc[idx] > 0:
                alloc[idx] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    seed = child_seed(int(root_seed), str(audit_cfg["seed_stream"]), [sample_id, source_id])
    rng = np.random.default_rng(seed)

    points: list[dict[str, Any]] = []
    pt_idx = 1
    for (sname, smask, cnt), n_draw in zip(avail, alloc, strict=True):
        if n_draw <= 0 or cnt <= 0:
            continue
        ys, xs = np.nonzero(smask)
        chosen = np.sort(rng.choice(cnt, size=n_draw, replace=False))
        pi_i = float(n_draw) / float(cnt)
        w_i = float(cnt) / float(n_draw)
        for ci in chosen:
            points.append({
                "sample_id": sample_id,
                "point_index": pt_idx,
                "audit_stratum": sname,
                "x": int(xs[ci]),
                "y": int(ys[ci]),
                "stratum_total_px": cnt,
                "stratum_n_sampled": int(n_draw),
                "inclusion_prob": pi_i,
                "point_pixel_weight": w_i,
            })
            pt_idx += 1
    return points


# ---------------------------------------------------------------------------
# Exact Horvitz-Thompson Leak_precision & Leak_recall (Split by K->L & K->R)
# ---------------------------------------------------------------------------


def compute_ht_leak_metrics(
    meta_rows: list[dict[str, Any]],
    ann_by_key: dict[tuple[str, int], dict[str, Any]],
    perm_col: str,
    base_col: str,
    *,
    exclude_sids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute both `Leak_precision` and `Leak_recall` (overall, K->L only, K->R only)
    with raw counts, weighted rates, AND exact weighted denominators.

    Definitions (Section 6):
      - Newly opened by variant v: `base == 'keep'` and `perm in {'light_only', 'inpaint'}`
      - Leak_precision = weighted(sensitive & newly_opened) / weighted(all newly_opened)
      - Leak_recall    = weighted(sensitive & newly_opened) / weighted(all sensitive in domain)
      (Also reports `all_open_*` including baseline-already-open sensitive pixels for full transparency!)
    """
    ex = exclude_sids or set()
    n_tot = 0
    w_tot = 0.0
    n_sens_all = 0
    w_sens_all = 0.0
    n_sens_kbase = 0
    w_sens_kbase = 0.0

    # Newly opened (K_base -> L | R), split into K->L and K->R
    cnt = {k: 0 for k in [
        "open_all", "open_L", "open_R",
        "sens_open_all", "sens_open_L", "sens_open_R",
        "edit_open_all", "edit_open_L", "edit_open_R",
        "opt_open_all", "semk_open_all",
        "locked_all", "locked_sens",
    ]}
    wgt = {k: 0.0 for k in cnt}

    for m in meta_rows:
        sid = str(m["sample_id"])
        if sid in ex:
            continue
        if str(m.get("in_u_guard", "False")) == "True":
            continue
        pt_idx = int(m["point_index"])
        a = ann_by_key[(sid, pt_idx)]
        cat = str(a["category"]).strip()
        w_i = float(m["point_pixel_weight"])
        p_cur = str(m[perm_col])
        p_base = str(m[base_col])

        n_tot += 1
        w_tot += w_i
        is_sens = cat in SENSITIVE_AUDIT_CATS
        is_edit = cat in EDITABLE_AUDIT_CATS
        is_opt = cat in OPTIONAL_AUDIT_CATS
        is_semk = cat in SEM_KEEP_AUDIT_CATS

        if is_sens:
            n_sens_all += 1
            w_sens_all += w_i
            if p_base == "keep":
                n_sens_kbase += 1
                w_sens_kbase += w_i

        if p_base == "keep" and p_cur != "keep":
            cnt["open_all"] += 1; wgt["open_all"] += w_i
            if p_cur == "light_only":
                cnt["open_L"] += 1; wgt["open_L"] += w_i
            elif p_cur == "inpaint":
                cnt["open_R"] += 1; wgt["open_R"] += w_i
            if is_sens:
                cnt["sens_open_all"] += 1; wgt["sens_open_all"] += w_i
                if p_cur == "light_only":
                    cnt["sens_open_L"] += 1; wgt["sens_open_L"] += w_i
                elif p_cur == "inpaint":
                    cnt["sens_open_R"] += 1; wgt["sens_open_R"] += w_i
            elif is_edit:
                cnt["edit_open_all"] += 1; wgt["edit_open_all"] += w_i
                if p_cur == "light_only":
                    cnt["edit_open_L"] += 1; wgt["edit_open_L"] += w_i
                elif p_cur == "inpaint":
                    cnt["edit_open_R"] += 1; wgt["edit_open_R"] += w_i
            elif is_opt:
                cnt["opt_open_all"] += 1; wgt["opt_open_all"] += w_i
            elif is_semk:
                cnt["semk_open_all"] += 1; wgt["semk_open_all"] += w_i

        if p_base != "keep" and p_cur == "keep":
            cnt["locked_all"] += 1; wgt["locked_all"] += w_i
            if is_sens or is_semk:
                cnt["locked_sens"] += 1; wgt["locked_sens"] += w_i

    def _ratio(num: float, den: float) -> float:
        return num / den if den > 0.0 else float("nan")

    return {
        "n_domain_pts": n_tot,
        "w_domain_px": w_tot,
        "n_sensitive_all_pts": n_sens_all,
        "w_sensitive_all_px": w_sens_all,
        "n_sensitive_kbase_pts": n_sens_kbase,
        "w_sensitive_kbase_px": w_sens_kbase,
        "n_opened_all": cnt["open_all"],
        "n_opened_L": cnt["open_L"],
        "n_opened_R": cnt["open_R"],
        "w_opened_all_px": wgt["open_all"],
        "w_opened_L_px": wgt["open_L"],
        "w_opened_R_px": wgt["open_R"],
        "n_sens_leak_all": cnt["sens_open_all"],
        "n_sens_leak_L": cnt["sens_open_L"],
        "n_sens_leak_R": cnt["sens_open_R"],
        "w_sens_leak_all_px": wgt["sens_open_all"],
        "w_sens_leak_L_px": wgt["sens_open_L"],
        "w_sens_leak_R_px": wgt["sens_open_R"],
        "n_true_edit_opened": cnt["edit_open_all"],
        "n_opt_opened": cnt["opt_open_all"],
        "n_semk_opened": cnt["semk_open_all"],
        "true_edit_precision_all": _ratio(wgt["edit_open_all"], wgt["open_all"]),
        "leak_precision_all": _ratio(wgt["sens_open_all"], wgt["open_all"]),
        "leak_precision_L": _ratio(wgt["sens_open_L"], wgt["open_L"]),
        "leak_precision_R": _ratio(wgt["sens_open_R"], wgt["open_R"]),
        "leak_recall_all_vs_all_sens": _ratio(wgt["sens_open_all"], w_sens_all),
        "leak_recall_L_vs_all_sens": _ratio(wgt["sens_open_L"], w_sens_all),
        "leak_recall_R_vs_all_sens": _ratio(wgt["sens_open_R"], w_sens_all),
        "leak_recall_all_vs_kbase_sens": _ratio(wgt["sens_open_all"], w_sens_kbase),
        "n_newly_locked": cnt["locked_all"],
        "n_newly_locked_true_sens": cnt["locked_sens"],
    }
