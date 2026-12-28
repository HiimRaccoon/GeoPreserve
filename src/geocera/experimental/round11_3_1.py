"""Experimental Phase 5 Round 11.3.1:
Geographic XAI Stability (Exp A), Guard Verification (Exp B), Semantic Conflict Audit (Exp C),
and Independent Blinded Navigation-UI / Road-Marking / Thin-Structure Audit.

Strictly isolated experimental namespace. Reuses locked deterministic primitives from Round 11.2
and Round 11.3 without modifying core Stage 1-3, configs/base.json, configs/r42.json, or historical artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, maximum_filter, minimum_filter

from geocera.evidence.controls import control_positions, mask_iou, shifted_mask
from geocera.evidence.regions import EDITABLE
from geocera.evidence.scoring import derive_evidence
from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    mask_sha256,
)
from geocera.experimental.round11_3 import (
    SENSITIVE_AUDIT_CATS,
    apply_conservative_missing_evidence_policy,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.randomness import child_seed

R11_3_1_ALGORITHM_VERSION = "round11.3.1-xai-guard-conflict-v1"


def load_round11_3_1_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def permission_map_sha256(caps: np.ndarray) -> str:
    """Exact SHA-256 of the full native (H, W) uint8 K/L/R permission map (NOT pixel sum)."""
    arr = np.ascontiguousarray(caps, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Experiment A — Stage 2 XAI Nested Control Stability Primitives
# ---------------------------------------------------------------------------


def sample_nested_control_offsets(
    mask: np.ndarray,
    src_id: str,
    mask_sha: str,
    replicate_seed: int,
    root_seed: int,
    seed_stream: str,
    max_controls: int,
    excluded_ui: np.ndarray,
) -> dict[str, Any]:
    """Generate up to `max_controls` unique valid area-control offsets WITHOUT duplicate padding.

    Nested prefixes `offsets[:8]`, `offsets[:16]`, `offsets[:32]`, `offsets[:64]` share the exact
    same ordered draw for a given `(src_id, mask_sha, replicate_seed)`, independent of variant name.
    Also measures pairwise spatial overlap (mean IoU between sampled controls) to quantify crowding
    when `max_controls` increases on large masks.
    """
    seed = child_seed(int(root_seed), str(seed_stream), [str(src_id), str(mask_sha), int(replicate_seed)])
    offsets = control_positions(mask, seed, int(max_controls), excluded_ui)
    # Verify strict uniqueness (never duplicate to pad!)
    unique_offsets = []
    seen = set()
    for off in offsets:
        key = (int(off[0]), int(off[1]))
        if key not in seen:
            seen.add(key)
            unique_offsets.append(key)

    # Measure mean pairwise IoU among controls at each prefix size (using bounding-box fast check + exact overlap)
    iou_to_region = []
    shifted_list = []
    for off in unique_offsets:
        sm = shifted_mask(mask, off)
        iou_to_region.append(float(mask_iou(mask, sm)))
        shifted_list.append(sm)

    prefix_overlap: dict[int, float] = {}
    for k in (8, 16, 32, 64):
        n_k = min(k, len(shifted_list))
        if n_k < 2:
            prefix_overlap[k] = 0.0
            continue
        # Subsample up to 120 pairs deterministically if n_k > 16 to keep CPU fast, exact for n_k <= 16
        pair_ious = []
        step = 1 if n_k <= 16 else max(1, (n_k * (n_k - 1) // 2) // 120)
        p_idx = 0
        for i in range(n_k):
            mi = shifted_list[i]
            for j in range(i + 1, n_k):
                if p_idx % step == 0:
                    pair_ious.append(float(mask_iou(mi, shifted_list[j])))
                p_idx += 1
        prefix_overlap[k] = float(np.mean(pair_ious)) if pair_ious else 0.0

    return {
        "seed": int(seed),
        "offsets": unique_offsets,
        "iou_to_region": iou_to_region,
        "n_valid_controls": len(unique_offsets),
        "prefix_ctrl_pairwise_iou": prefix_overlap,
    }


def derive_s4_cons_for_prefix(
    base_cos: np.ndarray,
    region_cos_by_sha: dict[str, np.ndarray],
    ctrl_cos_by_key: dict[tuple[str, int, int], np.ndarray],
    offsets_by_ridx: dict[int, dict[str, Any]],
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    cond: str,
    class_id: int,
    confuser: dict[str, Any],
    ev_cfg: dict[str, Any],
    controls_limit: int,
) -> dict[str, Any]:
    """Assemble cached cosines for a nested prefix `[:controls_limit]`, run exact core `derive_evidence`,
    and apply `S4_cons` conservative missing-evidence policy (dense missing u -> KEEP).
    """
    cos_rows = [base_cos]
    descs = []
    next_idx = 1
    ev_local = {**ev_cfg, "controls_max": int(controls_limit)}

    for ridx, (r2, m2) in enumerate(zip(s2_rows, s2_masks, strict=True)):
        m_sha = mask_sha256(m2)
        if r2["too_small"]:
            # Zero-approximation: too_small regions use base_cos dummy or cached region cos (cap doesn't depend on u)
            c_reg = region_cos_by_sha.get(m_sha, base_cos)
            r_idx = next_idx
            cos_rows.append(c_reg)
            next_idx += 1
            descs.append({**r2, "variant_index": r_idx, "controls": []})
            continue

        c_reg = region_cos_by_sha[m_sha]
        r_idx = next_idx
        cos_rows.append(c_reg)
        next_idx += 1

        off_info = offsets_by_ridx[ridx]
        offs = off_info["offsets"][: int(controls_limit)]
        ious = off_info["iou_to_region"][: int(controls_limit)]
        ctrls_with_idx = []
        for (dx, dy), r_iou in zip(offs, ious, strict=True):
            c_vec = ctrl_cos_by_key[(m_sha, int(dx), int(dy))]
            ctrls_with_idx.append({"offset": [int(dx), int(dy)], "iou": float(r_iou), "variant_index": next_idx})
            cos_rows.append(c_vec)
            next_idx += 1
        descs.append({**r2, "variant_index": r_idx, "controls": ctrls_with_idx})

    cos_all = np.stack(cos_rows, axis=0)
    sc_out = derive_evidence(cos_all, descs, int(class_id), confuser, ev_local)
    scored_rows = sc_out["regions"]
    cons = apply_conservative_missing_evidence_policy(scored_rows, s2_masks, prot_union, cond)
    return {
        "scored_rows_raw": scored_rows,
        "scored_rows_cons": cons["rows_cons"],
        "caps_b3_cons": cons["caps_b3_cons"],
        "n_locked_regions": cons["n_locked_regions"],
        "n_locked_too_small": cons["n_locked_too_small"],
        "n_locked_insuff": cons["n_locked_insuff"],
        "locked_px": cons["locked_px"],
    }


def compute_slot_stability_metrics(
    caps_by_seed: list[np.ndarray],
    rows_by_seed: list[list[dict[str, Any]]],
    s2_masks: np.ndarray,
    non_ui_mask: np.ndarray,
    cond: str,
) -> dict[str, Any]:
    """Compute exact multi-seed stability metrics on a single slot across 5 independent control seeds."""
    n_seeds = len(caps_by_seed)
    assert n_seeds >= 2
    denom = float(max(int(non_ui_mask.sum()), 1))

    # 1. Coverage distribution across seeds
    covs = [float(((c != KEEP) & non_ui_mask).sum()) / denom for c in caps_by_seed]
    l_fracs = [float(((c == CAP_LIGHT) & non_ui_mask).sum()) / denom for c in caps_by_seed]
    r_fracs = [float(((c == INPAINT) & non_ui_mask).sum()) / denom for c in caps_by_seed]

    # 2. Pairwise pixel-weighted K/L/R disagreement across all C(n_seeds, 2) pairs
    pair_tot, pair_kl, pair_kr, pair_lr = [], [], [], []
    pair_k_to_l, pair_l_to_k, pair_k_to_r, pair_r_to_k, pair_l_to_r, pair_r_to_l = [], [], [], [], [], []
    for i in range(n_seeds):
        ci = caps_by_seed[i]
        for j in range(i + 1, n_seeds):
            cj = caps_by_seed[j]
            diff = (ci != cj) & non_ui_mask
            pair_tot.append(float(diff.sum()) / denom)
            kl = (((ci == KEEP) & (cj == CAP_LIGHT)) | ((ci == CAP_LIGHT) & (cj == KEEP))) & non_ui_mask
            kr = (((ci == KEEP) & (cj == INPAINT)) | ((ci == INPAINT) & (cj == KEEP))) & non_ui_mask
            lr = (((ci == CAP_LIGHT) & (cj == INPAINT)) | ((ci == INPAINT) & (cj == CAP_LIGHT))) & non_ui_mask
            pair_kl.append(float(kl.sum()) / denom)
            pair_kr.append(float(kr.sum()) / denom)
            pair_lr.append(float(lr.sum()) / denom)
            # Directional (symmetrized average across (i->j) and (j->i))
            pair_k_to_l.append(0.5 * (float(((ci == KEEP) & (cj == CAP_LIGHT) & non_ui_mask).sum()) + float(((cj == KEEP) & (ci == CAP_LIGHT) & non_ui_mask).sum())) / denom)
            pair_l_to_k.append(pair_k_to_l[-1])
            pair_k_to_r.append(0.5 * (float(((ci == KEEP) & (cj == INPAINT) & non_ui_mask).sum()) + float(((cj == KEEP) & (ci == INPAINT) & non_ui_mask).sum())) / denom)
            pair_r_to_k.append(pair_k_to_r[-1])
            pair_l_to_r.append(0.5 * (float(((ci == CAP_LIGHT) & (cj == INPAINT) & non_ui_mask).sum()) + float(((cj == CAP_LIGHT) & (ci == INPAINT) & non_ui_mask).sum())) / denom)
            pair_r_to_l.append(pair_l_to_r[-1])

    # 3. Per-region stability across seeds
    n_reg = len(rows_by_seed[0])
    region_stats = []
    n_non_ts = 0
    n_flipped_any = 0
    reg_pair_disagrees = []
    u_sds = []

    for ridx in range(n_reg):
        r0 = rows_by_seed[0][ridx]
        is_ts = bool(r0["too_small"])
        is_dense = str(r0["parent_region_id"]).startswith("d_")
        area_px = int((s2_masks[ridx] & non_ui_mask).sum())
        perms = [rows_by_seed[s][ridx]["permissions"][cond]["B3"] for s in range(n_seeds)]
        us = [rows_by_seed[s][ridx]["B3"]["u"] for s in range(n_seeds)]
        valid_us = [float(u) for u in us if u is not None]
        n_ctrls = [len(rows_by_seed[s][ridx]["controls"]) for s in range(n_seeds)]

        any_flip = len(set(perms)) > 1
        p_dis = []
        for i in range(n_seeds):
            for j in range(i + 1, n_seeds):
                p_dis.append(1.0 if perms[i] != perms[j] else 0.0)
        pair_flip_rate = float(np.mean(p_dis)) if p_dis else 0.0

        if valid_us:
            u_arr = np.array(valid_us, dtype=np.float64)
            u_mean = float(u_arr.mean())
            u_sd = float(u_arr.std(ddof=1)) if len(u_arr) > 1 else 0.0
            u_med = float(np.median(u_arr))
            u_iqr = float(np.percentile(u_arr, 75) - np.percentile(u_arr, 25))
            u_min, u_max = float(u_arr.min()), float(u_arr.max())
        else:
            u_mean = u_sd = u_med = u_iqr = u_min = u_max = float("nan")

        if not is_ts:
            n_non_ts += 1
            if any_flip:
                n_flipped_any += 1
            reg_pair_disagrees.append(pair_flip_rate)
            if math.isfinite(u_sd):
                u_sds.append(u_sd)

        region_stats.append({
            "region_id": str(r0["region_id"]),
            "parent_region_id": str(r0["parent_region_id"]),
            "semantic_label": str(r0["semantic_label"]),
            "is_dense_added": is_dense,
            "too_small": is_ts,
            "area_px": area_px,
            "area_frac": float(area_px) / denom,
            "n_controls_min": min(n_ctrls),
            "n_controls_mean": float(np.mean(n_ctrls)),
            "n_valid_u_seeds": len(valid_us),
            "u_mean": u_mean,
            "u_sd": u_sd,
            "u_median": u_med,
            "u_iqr": u_iqr,
            "u_min": u_min,
            "u_max": u_max,
            "near_05": bool(math.isfinite(u_med) and abs(u_med - 0.5) <= 0.15),
            "near_10": bool(math.isfinite(u_med) and abs(u_med - 1.0) <= 0.25),
            "any_perm_flip": any_flip,
            "pairwise_perm_disagree": pair_flip_rate,
            "perms_str": "|".join(perms),
            "has_kl_flip": ("keep" in perms and "light_only" in perms),
            "has_kr_flip": ("keep" in perms and "inpaint" in perms),
            "has_lr_flip": ("light_only" in perms and "inpaint" in perms),
        })

    return {
        "cov_mean": float(np.mean(covs)),
        "cov_sd": float(np.std(covs, ddof=1)),
        "cov_min": float(np.min(covs)),
        "cov_max": float(np.max(covs)),
        "cov_range": float(np.max(covs) - np.min(covs)),
        "l_mean": float(np.mean(l_fracs)),
        "l_sd": float(np.std(l_fracs, ddof=1)),
        "r_mean": float(np.mean(r_fracs)),
        "r_sd": float(np.std(r_fracs, ddof=1)),
        "pixel_disagree_mean": float(np.mean(pair_tot)),
        "pixel_disagree_max": float(np.max(pair_tot)),
        "pixel_disagree_kl": float(np.mean(pair_kl)),
        "pixel_disagree_kr": float(np.mean(pair_kr)),
        "pixel_disagree_lr": float(np.mean(pair_lr)),
        "n_non_too_small": n_non_ts,
        "n_flipped_regions": n_flipped_any,
        "region_any_flip_rate": float(n_flipped_any) / float(max(n_non_ts, 1)),
        "region_pairwise_flip_rate": float(np.mean(reg_pair_disagrees)) if reg_pair_disagrees else 0.0,
        "slot_has_any_flip": bool(n_flipped_any > 0),
        "u_sd_median": float(np.median(u_sds)) if u_sds else float("nan"),
        "u_sd_mean": float(np.mean(u_sds)) if u_sds else float("nan"),
        "region_stats": region_stats,
    }


# ---------------------------------------------------------------------------
# Experiment B — Road-Union Builder & Post-XAI Monotonic Guard
# ---------------------------------------------------------------------------


def build_road_sidewalk_union(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    of_agg: dict[str, np.ndarray],
    non_ui_guard: np.ndarray,
    *,
    m2f_agg: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Build exact road+sidewalk support mask for `build_road_paint_nav_guard`:
    - OF-only mode (`m2f_agg=None`, G2/G3/G5/G6): `M_SAM2(road,sidewalk) | M_OneFormer(road,sidewalk)`.
    - G4 parity mode (`m2f_agg` provided): `M_SAM2 | M_M2F | M_OneFormer` (exact Round 11.3 `S4_Gdiag`).
    """
    h, w = non_ui_guard.shape
    rs = np.zeros((h, w), dtype=bool)
    for rr, mm in zip(s1_rows, s1_masks, strict=True):
        if str(rr["semantic_label"]) in {"road", "sidewalk"}:
            rs |= mm
    rd_idx = GEOCERA_DENSE_BUCKETS.index("road")
    sw_idx = GEOCERA_DENSE_BUCKETS.index("sidewalk")
    rs |= (of_agg["mapped_pred"] == rd_idx) | (of_agg["mapped_pred"] == sw_idx)
    if m2f_agg is not None:
        rs |= (m2f_agg["mapped_pred"] == rd_idx) | (m2f_agg["mapped_pred"] == sw_idx)
    return rs & non_ui_guard


def apply_post_xai_guard(caps_b3: np.ndarray, guard_mask: np.ndarray) -> np.ndarray:
    """Exact Post-XAI Guard:
      K_final = K_B3 | G
      L_final = L_B3 \\ G
      R_final = R_B3 \\ G
    Strictly monotonic shrink: never alters Stage 2 evidence or opens any KEEP pixel.
    """
    out = np.array(caps_b3, dtype=np.uint8, copy=True)
    g = np.asarray(guard_mask, dtype=bool)
    out[g] = KEEP
    # Invariant: every pixel in out has permission <= original caps_b3 (KEEP=0 <= LIGHT=1 <= INPAINT=2)
    assert not np.any(out > caps_b3), "Post-XAI guard violated strict monotonicity!"
    return out


# ---------------------------------------------------------------------------
# Experiment C — SAM4UDASS Semantic Conflict Attribution & Upper Bound
# ---------------------------------------------------------------------------


def classify_semantic_conflict_point(
    *,
    s1_label: str,
    s1_tier: str,
    in_s1_prot: bool,
    of_bucket: str,
    of_conf: float,
    s4_raw_perm: str,
    s4_cons_perm: str,
    region_too_small: bool,
    u_b3: float | None,
    true_e3_cat: str,
    tau_guard: float = 0.70,
) -> dict[str, Any]:
    """Deterministically classify a leaked/conflict point into the 7 locked Experiment C causal buckets,
    strictly distinguishing directly observable causes from uncertain inferences, and checking
    whether SAM4UDASS Semantic Similarity Matrix + Confidence-aware Fusion could plausibly fix it.
    """
    is_true_sens = true_e3_cat in SENSITIVE_AUDIT_CATS
    s1_is_unseg = s1_label == "unsegmented"
    s1_is_edit = (not in_s1_prot) and (s1_label in EDITABLE)
    of_is_prot = of_bucket == "protected"
    of_is_edit = of_bucket in EDITABLE

    # Default fields
    cause = "7_insufficient_evidence"
    obs = "inferred_uncertain"
    sam4udass_p50 = False
    sam4udass_p70 = False
    detail = ""

    if is_true_sens:
        # Point is truly sensitive (leaked or protected)
        if region_too_small and s4_raw_perm != "keep" and s4_cons_perm == "keep":
            cause = "5_too_small_or_missing_xai"
            obs = "directly_observed"
            detail = "Dense region had too_small/missing u; opened in S4_raw and locked by S4_cons"
        elif of_is_prot and s1_is_edit:
            # OneFormer detected protected while SAM2 had coarse editable mask!
            if of_conf < tau_guard:
                cause = "4_fusion_policy_loss"
                obs = "directly_observed"
                detail = f"OF predicted protected (p={of_conf:.2f} < tau_guard={tau_guard:.2f}) over coarse S1 editable '{s1_label}'"
                sam4udass_p50 = of_conf >= 0.50
                sam4udass_p70 = of_conf >= 0.70
            else:
                # OF predicted protected >= tau_guard, so M_guard already caught it (if still open, fusion bug!)
                cause = "2_of_correct_s1_wrong"
                obs = "directly_observed"
                detail = f"OF predicted protected (p={of_conf:.2f} >= tau_guard) correcting coarse S1 '{s1_label}'"
                sam4udass_p50 = True
                sam4udass_p70 = True
        elif in_s1_prot and of_is_edit:
            cause = "1_s1_correct_of_wrong"
            obs = "directly_observed"
            detail = f"S1 protected ({s1_tier}:{s1_label}) while OF predicted editable '{of_bucket}' (p={of_conf:.2f})"
        elif (s1_is_unseg or s1_is_edit) and of_is_edit:
            # Neither SAM2 nor OneFormer detected it as protected; if Stage 2 gave valid u <= 1, both models missed it AND XAI did not flag it!
            if (u_b3 is not None) and (u_b3 <= 1.0) and (s4_cons_perm != "keep"):
                cause = "3_both_wrong_or_missed"
                obs = "directly_observed"
                detail = f"Both S1 ({s1_label}) and OF ({of_bucket}, p={of_conf:.2f}) missed sensitive class; Stage 2 B3 u={u_b3:.2f} <= 1"
            elif region_too_small and s4_cons_perm != "keep":
                cause = "5_too_small_or_missing_xai"
                obs = "directly_observed"
                detail = f"Stage 1 small region without valid u (u=None); both models missed sensitive class"
            else:
                cause = "3_both_wrong_or_missed"
                obs = "directly_observed"
                detail = f"Both S1 ({s1_label}) and OF ({of_bucket}, p={of_conf:.2f}) missed sensitive class"
        elif of_is_prot and s1_is_unseg:
            if of_conf < tau_guard and s4_cons_perm != "keep":
                cause = "4_fusion_policy_loss"
                obs = "directly_observed"
                detail = f"OF predicted protected (p={of_conf:.2f} < tau_guard) in unsegmented area"
                sam4udass_p50 = of_conf >= 0.50
                sam4udass_p70 = of_conf >= 0.70
            else:
                cause = "2_of_correct_s1_wrong"
                obs = "directly_observed"
                detail = f"OF protected unsegmented sensitive pixel (p={of_conf:.2f})"
                sam4udass_p50 = of_conf >= 0.50
                sam4udass_p70 = of_conf >= 0.70
        else:
            cause = "7_insufficient_evidence"
            obs = "inferred_uncertain"
            detail = f"Ambiguous S1={s1_label}, OF={of_bucket}(p={of_conf:.2f})"
    else:
        # True editable / optional / sem_keep pixel
        if s1_is_edit and of_is_prot:
            cause = "1_s1_correct_of_wrong"
            obs = "directly_observed"
            detail = f"S1 editable '{s1_label}' over true '{true_e3_cat}', OF false-positive protected (p={of_conf:.2f})"
        elif s1_is_unseg and of_is_edit:
            if (u_b3 is not None) and (u_b3 > 1.0):
                cause = "6_stage2_xai_permission_change"
                obs = "directly_observed"
                detail = f"OF recovered true '{true_e3_cat}' as '{of_bucket}', locked by Stage 2 XAI (u={u_b3:.2f} > 1)"
            elif region_too_small and s4_cons_perm == "keep":
                cause = "5_too_small_or_missing_xai"
                obs = "directly_observed"
                detail = f"OF recovered true '{true_e3_cat}', locked by conservative missing-evidence (too_small)"
            else:
                cause = "2_of_correct_s1_wrong"
                obs = "directly_observed"
                detail = f"OF recovered true '{true_e3_cat}' missed by S1"
        elif in_s1_prot and of_is_edit:
            cause = "2_of_correct_s1_wrong"
            obs = "inferred_uncertain"
            detail = f"S1 protected '{s1_label}' over visually '{true_e3_cat}'; OF predicted '{of_bucket}' (p={of_conf:.2f})"
        else:
            cause = "7_insufficient_evidence"
            obs = "inferred_uncertain"
            detail = f"No clean model conflict on non-sensitive '{true_e3_cat}'"

    return {
        "cause_category": cause,
        "observability": obs,
        "sam4udass_fixable_p50": sam4udass_p50,
        "sam4udass_fixable_p70": sam4udass_p70,
        "detail": detail,
    }


def compute_slot_conflict_upper_bound(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    prot_seg: np.ndarray,
    u_guard: np.ndarray,
    of_agg: dict[str, np.ndarray],
    caps_s4_cons: np.ndarray,
) -> dict[str, Any]:
    """Quantify pixel-level SAM2 vs OneFormer semantic conflicts over `non_ui_guard`."""
    non_ui = ~u_guard
    denom = float(max(int(non_ui.sum()), 1))
    h, w = non_ui.shape

    s1_edit = np.zeros((h, w), dtype=bool)
    s1_non_scene = np.zeros((h, w), dtype=bool)
    for rr, mm in zip(s1_rows, s1_masks, strict=True):
        if rr["tier"] == "scene":
            continue
        s1_non_scene |= mm
        if rr["tier"] in {"T2", "T3"} and str(rr["semantic_label"]) in EDITABLE:
            s1_edit |= mm
    s1_edit &= non_ui & (~prot_seg)
    s1_prot_only = (prot_seg & non_ui)
    s1_unseg = non_ui & (~prot_seg) & (~s1_non_scene)

    prot_bidx = GEOCERA_DENSE_BUCKETS.index("protected")
    edit_bidxs = [GEOCERA_DENSE_BUCKETS.index(b) for b in GEOCERA_DENSE_BUCKETS if b in EDITABLE]
    of_pred = of_agg["mapped_pred"]
    of_conf = of_agg["mapped_p_max"]
    of_is_prot = of_pred == prot_bidx
    of_is_edit = np.isin(of_pred, edit_bidxs)

    # Dissimilar conflict type 1: S1_editable vs OF_protected (SAM4UDASS over-merge of sensitive object in coarse SAM mask!)
    c_s1e_ofp_all = s1_edit & of_is_prot
    c_s1e_ofp_70 = c_s1e_ofp_all & (of_conf >= 0.70)        # ALREADY protected by M_guard@0.70!
    c_s1e_ofp_50_70 = c_s1e_ofp_all & (of_conf >= 0.50) & (of_conf < 0.70)  # Incremental upper bound if lowered to 0.50!
    c_s1e_ofp_30_50 = c_s1e_ofp_all & (of_conf >= 0.30) & (of_conf < 0.50)  # Low-confidence tail
    c_s1e_ofp_open_s4c = c_s1e_ofp_all & (caps_s4_cons != KEEP)             # Currently OPEN in S4_cons!

    # Dissimilar conflict type 2: S1_protected vs OF_editable (potential false-positive S1 protection, NOT demoted under Hard Keep)
    c_s1p_ofe_70 = s1_prot_only & of_is_edit & (of_conf >= 0.70)

    # Unsegmented OF_protected sub-threshold
    c_unseg_ofp_50_70 = s1_unseg & of_is_prot & (of_conf >= 0.50) & (of_conf < 0.70)

    return {
        "denom_non_ui_px": int(non_ui.sum()),
        "s1_edit_of_prot_all_frac": float(c_s1e_ofp_all.sum()) / denom,
        "s1_edit_of_prot_ge70_already_guarded_frac": float(c_s1e_ofp_70.sum()) / denom,
        "s1_edit_of_prot_50_70_incremental_frac": float(c_s1e_ofp_50_70.sum()) / denom,
        "s1_edit_of_prot_30_50_lowconf_frac": float(c_s1e_ofp_30_50.sum()) / denom,
        "s1_edit_of_prot_open_in_s4cons_frac": float(c_s1e_ofp_open_s4c.sum()) / denom,
        "s1_edit_of_prot_open_in_s4cons_px": int(c_s1e_ofp_open_s4c.sum()),
        "s1_prot_of_edit_ge70_frac": float(c_s1p_ofe_70.sum()) / denom,
        "unseg_of_prot_50_70_frac": float(c_unseg_ofp_50_70.sum()) / denom,
    }


# ---------------------------------------------------------------------------
# Independent 320-Point (8 pts/slot) 6-Stratum Guard & Conflict Sampler
# ---------------------------------------------------------------------------


def sample_independent_guard_audit_points(
    sample_id: str,
    source_id: str,
    rgb_x: np.ndarray,
    u_guard: np.ndarray,
    nav_white_of: np.ndarray,
    colored_paint_of: np.ndarray,
    m_road_of: np.ndarray,
    s1_editable_mask: np.ndarray,
    of_agg: dict[str, np.ndarray],
    caps_s4_cons: np.ndarray,
    audit_cfg: dict[str, Any],
    root_seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample 8 strictly mutually exclusive points/slot across 6 strata (`T1..T6`):
      - T1: `nav_white_of` (detector-hit nav chevrons / white stripes) [quota 2]
      - T2: `colored_paint_of \\ nav_white_of` (detector-hit colored paint) [quota 1]
      - T3: `M_road_of \\ (nav_white_of | colored_paint_of)` with broader independent brightness/chroma proposal
            (catches detector FALSE NEGATIVES / missed nav chevrons & faint road markings!) [quota 2]
      - T4: `S1_editable & (OF == protected, p >= 0.30)` (SAM2 vs OneFormer semantic conflicts!) [quota 1]
      - T5: `S4_cons (L|R)` within `<= 12 px` of `K` (thin poles, signs, vehicles near boundaries) [quota 1]
      - T6: remaining `S4_cons (L|R)` [quota 1]

    Exact Horvitz-Thompson weights `w_j = |T_k| / n_k` over the exact disjoint stratum domain!
    """
    non_ui = ~u_guard
    arr = rgb_x.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    bright = (r + 2.0 * g + b) * 0.25
    bg_local = maximum_filter(minimum_filter(bright, size=15), size=15)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)

    g_any = (nav_white_of | colored_paint_of) & non_ui
    open_s4c = (caps_s4_cons != KEEP) & non_ui
    keep_s4c = (caps_s4_cons == KEEP) | u_guard
    dist_to_k = distance_transform_edt(~keep_s4c)

    prot_bidx = GEOCERA_DENSE_BUCKETS.index("protected")
    of_prot_30 = (of_agg["mapped_pred"] == prot_bidx) & (of_agg["mapped_p_max"] >= 0.30)

    # Strictly mutually exclusive sequential partition!
    t1 = nav_white_of & non_ui
    used = t1.copy()

    t2 = colored_paint_of & non_ui & (~used)
    used |= t2

    # Broad independent physical proposal on road/sidewalk NOT flagged by detector:
    # either elevated local luminance contrast (>= 15) OR moderate saturation (>= 0.18)
    broad_road_prop = m_road_of & non_ui & (~g_any) & (((bright - bg_local) >= 15.0) | (sat >= 0.18))
    t3 = broad_road_prop & (~used)
    used |= t3

    t4 = s1_editable_mask & of_prot_30 & non_ui & (~used)
    used |= t4

    t5 = open_s4c & (dist_to_k <= 12.0) & (~used)
    used |= t5

    t6 = open_s4c & (~used)
    used |= t6

    strata_order = [
        ("T1_nav_detector_hit", t1, 2),
        ("T2_paint_detector_hit", t2, 1),
        ("T3_missed_road_bright_chroma", t3, 2),
        ("T4_s1_of_conflict", t4, 1),
        ("T5_thin_or_boundary_open", t5, 1),
        ("T6_remaining_open_editable", t6, 1),
    ]
    n_target = int(audit_cfg.get("points_per_slot", 8))

    # Reallocate unused quota cleanly to non-empty strata in priority order (T3, T5, T6, T4, T1, T2)
    alloc: dict[str, int] = {}
    avail: dict[str, int] = {}
    for sid_k, mk, q in strata_order:
        cnt = int(mk.sum())
        avail[sid_k] = cnt
        alloc[sid_k] = min(q, cnt)
    deficit = n_target - sum(alloc.values())
    if deficit > 0:
        for sid_k in ("T3_missed_road_bright_chroma", "T5_thin_or_boundary_open", "T6_remaining_open_editable", "T4_s1_of_conflict", "T1_nav_detector_hit", "T2_paint_detector_hit"):
            if deficit <= 0:
                break
            extra = min(deficit, avail[sid_k] - alloc[sid_k])
            if extra > 0:
                alloc[sid_k] += extra
                deficit -= extra

    seed = child_seed(int(root_seed), str(audit_cfg["seed_stream"]), [str(sample_id), str(source_id)])
    rng = np.random.default_rng(seed)

    sampled: list[dict[str, Any]] = []
    for sid_k, mk, _ in strata_order:
        n_take = alloc[sid_k]
        if n_take <= 0:
            continue
        ys, xs = np.nonzero(mk)
        n_stratum = len(xs)
        chosen = rng.choice(n_stratum, size=n_take, replace=False)
        wt = float(n_stratum) / float(n_take)
        for ci in chosen:
            sampled.append({
                "sample_id": sample_id,
                "x": int(xs[ci]),
                "y": int(ys[ci]),
                "stratum": sid_k,
                "stratum_area_px": int(n_stratum),
                "stratum_n_sampled": int(n_take),
                "point_pixel_weight": wt,
            })

    # Shuffle display order so point numbers 1..8 NEVER reveal stratum identity to the blinded annotator!
    perm = rng.permutation(len(sampled))
    out: list[dict[str, Any]] = []
    for disp_idx, orig_i in enumerate(perm, start=1):
        rec = dict(sampled[int(orig_i)])
        rec["point_index"] = disp_idx
        out.append(rec)
    return out


def compute_independent_guard_metrics(
    points_meta: list[dict[str, Any]],
    ann_map: dict[tuple[str, int], dict[str, str]],
    variant_perm_col: str,
    fine_to_e3: dict[str, str],
    nav_marking_cats: set[str],
    *,
    guard_hit_col: str = "in_of_photometric_guard",
    scope_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Compute exact HT Leak_precision, Leak_recall (All, K->L, K->R) AND detector-independent
    Navigation-UI / Road-Marking protection rate (Guard Recall & Guard Precision) without circularity.
    """
    n_domain = 0
    w_domain = 0.0
    n_sens = 0
    w_sens = 0.0
    n_nav_mark = 0
    w_nav_mark = 0.0
    n_nav_only = 0
    w_nav_only = 0.0
    n_mark_paint = 0
    w_mark_paint = 0.0

    # Variant leakage (opened relative to K — here we track ANY open in variant, AND K_S0 -> open!)
    n_open_all = n_open_L = n_open_R = 0
    w_open_all = w_open_L = w_open_R = 0.0
    n_leak_all = n_leak_L = n_leak_R = 0
    w_leak_all = w_leak_L = w_leak_R = 0.0
    n_nav_mark_open = n_nav_mark_open_R = 0
    w_nav_mark_open = w_nav_mark_open_R = 0.0
    n_nav_only_open = n_nav_only_open_R = 0
    w_nav_only_open = w_nav_only_open_R = 0.0
    n_mark_paint_open = n_mark_paint_open_R = 0
    w_mark_paint_open = w_mark_paint_open_R = 0.0

    # Detector-independent Guard Precision & Recall (evaluated strictly against visual fine labels!)
    n_det_hit = 0
    w_det_hit = 0.0
    n_det_tp_nav_mark = 0
    w_det_tp_nav_mark = 0.0
    n_det_tp_any_sens = 0
    w_det_tp_any_sens = 0.0

    for m in points_meta:
        sid = str(m["sample_id"])
        if scope_filter is not None and sid not in scope_filter:
            continue
        pidx = int(m["point_index"])
        ann = ann_map.get((sid, pidx))
        if ann is None:
            continue
        fine = str(ann["fine_category"])
        e3 = fine_to_e3[fine]
        wt = float(m["point_pixel_weight"])
        perm = str(m[variant_perm_col])
        in_g = str(m.get(guard_hit_col, "False")) == "True"

        n_domain += 1
        w_domain += wt
        is_sens = e3 in SENSITIVE_AUDIT_CATS
        is_nm = fine in nav_marking_cats
        is_nav = fine == "nav_ui_chevron"
        is_mp = fine in {"road_marking_white_yellow", "colored_road_paint"}

        if is_sens:
            n_sens += 1
            w_sens += wt
        if is_nm:
            n_nav_mark += 1
            w_nav_mark += wt
        if is_nav:
            n_nav_only += 1
            w_nav_only += wt
        if is_mp:
            n_mark_paint += 1
            w_mark_paint += wt

        if in_g:
            n_det_hit += 1
            w_det_hit += wt
            if is_nm:
                n_det_tp_nav_mark += 1
                w_det_tp_nav_mark += wt
            if is_sens:
                n_det_tp_any_sens += 1
                w_det_tp_any_sens += wt

        if perm in ("light_only", "inpaint"):
            n_open_all += 1
            w_open_all += wt
            if perm == "light_only":
                n_open_L += 1
                w_open_L += wt
            else:
                n_open_R += 1
                w_open_R += wt
            if is_sens:
                n_leak_all += 1
                w_leak_all += wt
                if perm == "light_only":
                    n_leak_L += 1
                    w_leak_L += wt
                else:
                    n_leak_R += 1
                    w_leak_R += wt
            if is_nm:
                n_nav_mark_open += 1
                w_nav_mark_open += wt
                if perm == "inpaint":
                    n_nav_mark_open_R += 1
                    w_nav_mark_open_R += wt
            if is_nav:
                n_nav_only_open += 1
                w_nav_only_open += wt
                if perm == "inpaint":
                    n_nav_only_open_R += 1
                    w_nav_only_open_R += wt
            if is_mp:
                n_mark_paint_open += 1
                w_mark_paint_open += wt
                if perm == "inpaint":
                    n_mark_paint_open_R += 1
                    w_mark_paint_open_R += wt

    def _div(a: float, b: float) -> float:
        return (a / b) if b > 0 else float("nan")

    return {
        "n_domain_pts": n_domain,
        "w_domain_px": w_domain,
        "n_sens_pts": n_sens,
        "w_sens_px": w_sens,
        "n_open_all": n_open_all,
        "n_open_L": n_open_L,
        "n_open_R": n_open_R,
        "w_open_all_px": w_open_all,
        "w_open_L_px": w_open_L,
        "w_open_R_px": w_open_R,
        "n_leak_all": n_leak_all,
        "n_leak_L": n_leak_L,
        "n_leak_R": n_leak_R,
        "w_leak_all_px": w_leak_all,
        "w_leak_L_px": w_leak_L,
        "w_leak_R_px": w_leak_R,
        "leak_precision_all": _div(w_leak_all, w_open_all),
        "leak_precision_L": _div(w_leak_L, w_open_L),
        "leak_precision_R": _div(w_leak_R, w_open_R),
        "leak_recall_all": _div(w_leak_all, w_sens),
        "leak_recall_L": _div(w_leak_L, w_sens),
        "leak_recall_R": _div(w_leak_R, w_sens),
        "n_nav_mark_total": n_nav_mark,
        "n_nav_mark_protected": n_nav_mark - n_nav_mark_open,
        "n_nav_mark_open": n_nav_mark_open,
        "n_nav_mark_open_R": n_nav_mark_open_R,
        "nav_mark_protection_rate_w": _div(w_nav_mark - w_nav_mark_open, w_nav_mark),
        "nav_mark_R_protection_rate_w": _div(w_nav_mark - w_nav_mark_open_R, w_nav_mark),
        "n_nav_only_total": n_nav_only,
        "n_nav_only_protected": n_nav_only - n_nav_only_open,
        "n_nav_only_open_R": n_nav_only_open_R,
        "nav_only_protection_rate_w": _div(w_nav_only - w_nav_only_open, w_nav_only),
        "n_mark_paint_total": n_mark_paint,
        "n_mark_paint_protected": n_mark_paint - n_mark_paint_open,
        "n_mark_paint_open_R": n_mark_paint_open_R,
        "mark_paint_protection_rate_w": _div(w_mark_paint - w_mark_paint_open, w_mark_paint),
        "det_hit_pts": n_det_hit,
        "det_tp_nav_mark_pts": n_det_tp_nav_mark,
        "det_tp_any_sens_pts": n_det_tp_any_sens,
        "det_precision_nav_mark_w": _div(w_det_tp_nav_mark, w_det_hit),
        "det_precision_any_sens_w": _div(w_det_tp_any_sens, w_det_hit),
        "det_recall_nav_mark_w": _div(w_det_tp_nav_mark, w_nav_mark),
    }
