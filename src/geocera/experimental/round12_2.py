"""Experimental Phase 5 Round 12.2 — Sky Permission Consistency (`S0–S3`) Library.

Controlled ablation modifying ONLY Sky (`sky`, `cloud`) Stage 2 XAI permission logic while holding
Road, Sidewalk, Building, Vegetation, T1, UI, Thin-B0, U_nav, G3, and Stage 1 masks 100% FIXED.

Variants:
  - S0        : Current XAI baseline (3x3 grid when >25% frame, independent tiles, 32 controls).
  - S1_whole  : Unified Whole-Sky XAI (single non-protected sky union mask, 32 controls, audited for
                control starvation / failed placement / overlap / fallback — NEVER forcing invalid controls!).
  - S1_cc     : Connected-Component Sky XAI (each 8-connected sky component scored without 3x3 grid).
  - S2        : Regional Sky Evidence Aggregation (reuses S0 raw baseline XAI; area-weighted median
                consensus within each 8-connected sky component + localized high-evidence guardrail
                preserving tiles with strong unambiguous evidence `u > tau_strong = 1.5`, plus safe
                parent-sibling inheritance for 3x3-sliced `too_small` sky slivers).
  - S2_wmean  : Diagnostic sub-ablation of S2 using pure area-weighted mean without strong-evidence veto
                (quantifies exact localized-evidence preservation trade-off!).
  - S3        : Evidence-Aware Sky Spatial Consistency (4-connected adjacency-graph diffusion within
                same semantic sky region with exponential high-evidence damping; ZERO smoothing across
                buildings, trees, roads, T1, wires, or UI!).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy import ndimage

from geocera.evidence.controls import control_positions, mask_iou, shifted_mask
from geocera.evidence.regions import SKY, permission_ceiling
from geocera.evidence.scoring import ORDER
from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.randomness import child_seed

R12_2_VARIANTS: tuple[str, ...] = ("S0", "S1_whole", "S1_cc", "S2", "S2_wmean", "S3")


def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    """Exact linear-interpolated weighted quantile over positive weights."""
    assert 0.0 <= q <= 1.0
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights, strict=True) if float(w) > 0.0 and math.isfinite(float(v)))
    if not pairs:
        return float("nan")
    if len(pairs) == 1:
        return pairs[0][0]
    vs = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ws = np.asarray([p[1] for p in pairs], dtype=np.float64)
    cdf = np.cumsum(ws) - 0.5 * ws
    cdf /= float(ws.sum())
    return float(np.interp(q, cdf, vs))


def build_unified_sky_regions(
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    *,
    mode: str = "whole",
    tiny_fraction: float = 0.0025,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Construct unified sky regions (`S1_whole` or `S1_cc`) strictly from the exact Stage 2 sky pixels
    (`(sky | cloud) & ~blocked & ~lower`), preserving ALL Stage 1 protections, buildings, trees, roads, and UI!

    Non-sky Stage 2 regions are kept 100% unchanged!
    """
    assert mode in ("whole", "cc")
    h, w = s2_masks.shape[1:] if len(s2_masks) else (0, 0)
    non_sky_rows: list[dict[str, Any]] = []
    non_sky_masks: list[np.ndarray] = []
    sky_union = np.zeros((h, w), dtype=bool)
    sky_has_s1 = False
    sky_max_det = 0.0

    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        if str(r2["semantic_label"]).lower() in SKY:
            sky_union |= np.asarray(m2, dtype=bool)
            if not str(r2["parent_region_id"]).startswith("d_"):
                sky_has_s1 = True
            sky_max_det = max(sky_max_det, float(r2.get("detector_score", 0.0)))
        else:
            non_sky_rows.append(dict(r2))
            non_sky_masks.append(np.asarray(m2, dtype=bool))

    new_sky_rows: list[dict[str, Any]] = []
    new_sky_masks: list[np.ndarray] = []
    if sky_union.any():
        if mode == "whole":
            comps = [sky_union]
        else:
            lbl, n_cc = ndimage.label(sky_union, structure=np.ones((3, 3), dtype=int))
            comps = [lbl == cid for cid in range(1, n_cc + 1)]
            # Sort deterministically by descending area then top-left coord
            comps.sort(key=lambda m: (-int(m.sum()), int(np.nonzero(m)[0][0]), int(np.nonzero(m)[1][0])))

        prefix = "s1_sky_unified" if sky_has_s1 else "d_s1_sky_unified"
        for idx, cm in enumerate(comps):
            frac = float(cm.mean())
            rid = f"{prefix}_{mode}_{idx:03d}"
            new_sky_rows.append({
                "region_id": rid,
                "parent_region_id": rid,
                "semantic_label": "sky",
                "tile": None,
                "area_fraction": frac,
                "too_small": frac < float(tiny_fraction),
                "detector_score": sky_max_det,
            })
            new_sky_masks.append(cm)

    out_rows = non_sky_rows + new_sky_rows
    out_masks = np.stack(non_sky_masks + new_sky_masks, axis=0) if (non_sky_masks or new_sky_masks) else np.empty((0, h, w), dtype=bool)
    return out_rows, out_masks


def audit_control_placement_validity(
    mask: np.ndarray,
    src_id: str,
    replicate_seed: int,
    root_seed: int,
    seed_stream: str,
    max_controls: int,
    excluded_ui: np.ndarray,
) -> dict[str, Any]:
    """Audit EXACT legal control availability for a mask WITHOUT ever forcing invalid placements."""
    m = np.asarray(mask, dtype=bool)
    m_sha = mask_sha256(m)
    seed = child_seed(int(root_seed), str(seed_stream), [str(src_id), str(m_sha), int(replicate_seed)])
    offsets = control_positions(m, seed, int(max_controls), excluded_ui)
    n_valid = len(offsets)
    ious_to_reg: list[float] = []
    shifted: list[np.ndarray] = []
    for off in offsets:
        sm = shifted_mask(m, off)
        ious_to_reg.append(float(mask_iou(m, sm)))
        shifted.append(sm)
    pair_ious: list[float] = []
    if n_valid >= 2:
        step = max(1, (n_valid * (n_valid - 1) // 2) // 100)
        k = 0
        for i in range(n_valid):
            for j in range(i + 1, n_valid):
                if k % step == 0:
                    pair_ious.append(float(mask_iou(shifted[i], shifted[j])))
                k += 1
    ys, xs = np.nonzero(m)
    bbox_w_frac = float(int(xs.max()) - int(xs.min()) + 1) / float(m.shape[1]) if len(xs) else 0.0
    bbox_h_frac = float(int(ys.max()) - int(ys.min()) + 1) / float(m.shape[0]) if len(ys) else 0.0
    return {
        "mask_sha": m_sha,
        "seed": int(seed),
        "offsets": [(int(dx), int(dy)) for dx, dy in offsets],
        "iou_to_region": ious_to_reg,
        "n_valid_controls": n_valid,
        "n_requested_controls": int(max_controls),
        "failed_full_quota": n_valid < int(max_controls),
        "insufficient_controls": n_valid < 4,
        "mean_iou_to_region": round(float(np.mean(ious_to_reg)), 4) if ious_to_reg else float("nan"),
        "mean_pairwise_iou": round(float(np.mean(pair_ious)), 4) if pair_ious else float("nan"),
        "area_fraction": round(float(m.mean()), 5),
        "bbox_width_frac": round(bbox_w_frac, 4),
        "bbox_height_frac": round(bbox_h_frac, 4),
    }


def _u_to_cap(u: float, ev_cfg: dict[str, Any]) -> str:
    if u > float(ev_cfg["keep_boundary"]):
        return "keep"
    if u > float(ev_cfg["light_boundary"]):
        return "light_only"
    return "semantic"


def _apply_sky_u_overrides(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    new_u_by_ridx: dict[int, float | None],
) -> dict[str, Any]:
    """Rebuild sky permissions cleanly from overridden `u` values while respecting C2, Uninformative,
    Conservative Missing-Evidence (for still-None dense regions), and Post-XAI guards (G3, U_nav, Thin-B0).
    """
    uninformative = bool(flags.get("all_scores_uninformative", False))
    updated_raw: list[dict[str, Any]] = []
    for idx, row in enumerate(scored_rows_raw):
        if idx not in new_u_by_ridx:
            updated_raw.append(row)
            continue
        u_new = new_u_by_ridx[idx]
        b3_old = dict(row["B3"])
        perms_new = {c: dict(v) for c, v in row["permissions"].items()}
        if u_new is None:
            b3_new = {**b3_old, "u": None, "cap": "light_only"}
        else:
            cap_b3 = _u_to_cap(float(u_new), ev_cfg)
            b3_new = {**b3_old, "u": float(u_new), "cap": cap_b3, "na_reason": None}
        for c in "ABCD":
            common = permission_ceiling(row["semantic_label"], c)
            if uninformative:
                common = min(common, "light_only", key=ORDER.__getitem__)
            perms_new[c]["B3"] = min(common, b3_new["cap"], key=ORDER.__getitem__)
        updated_raw.append({**row, "B3": b3_new, "permissions": perms_new})

    cons = apply_conservative_missing_evidence_policy(updated_raw, s2_masks, prot_union, cond)
    caps_final = apply_post_xai_guard(cons["caps_b3_cons"], post_guard)
    return {
        "scored_rows_raw": updated_raw,
        "scored_rows_cons": cons["rows_cons"],
        "caps_pre_guard": cons["caps_b3_cons"],
        "caps_final": caps_final,
    }


def apply_s2_regional_sky_aggregation(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    *,
    agg_mode: str = "wmed_guard",
    tau_strong: float = 1.5,
    inherit_sliced_fallback: bool = True,
) -> dict[str, Any]:
    """`S2` — Regional Sky Evidence Aggregation on existing baseline raw XAI (`0` new StreetCLIP calls!).

    Groups sky/cloud Stage 2 subregions by 8-connected sky component `C` (strictly inside non-protected sky).
    - `agg_mode == 'wmed_guard'` (primary S2): area-weighted median `u_reg(C)` across valid-u tiles in `C`,
      preserving localized strong evidence (`u_k > tau_strong = 1.5` keeps its own `u_k`!).
    - `agg_mode == 'wmean'` (diagnostic S2_wmean): pure area-weighted mean `u_reg(C)` without veto.
    - `inherit_sliced_fallback=True`: if a 3x3-sliced sky tile (`tile is not None`) fell into `too_small` or
      `insufficient_controls`, it inherits `u_reg(C)` from its valid same-parent siblings (never unlocking
      standalone dense tiny regions that lack valid same-parent siblings!).
    """
    assert agg_mode in ("wmed_guard", "wmean")
    sky_idxs = [i for i, r in enumerate(scored_rows_raw) if str(r["semantic_label"]).lower() in SKY]
    if not sky_idxs:
        return _apply_sky_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, {})

    h, w = s2_masks.shape[1:]
    sky_union = np.zeros((h, w), dtype=bool)
    for i in sky_idxs:
        sky_union |= s2_masks[i]
    cc_lbl, _ = ndimage.label(sky_union, structure=np.ones((3, 3), dtype=int))

    # Map each sky subregion to its dominant connected component ID
    comp_members: dict[int, list[int]] = defaultdict(list)
    for i in sky_idxs:
        vals = cc_lbl[s2_masks[i]]
        vals = vals[vals > 0]
        if len(vals):
            cid = int(np.bincount(vals).argmax())
            comp_members[cid].append(i)

    # Also track which parent_region_ids have >=1 valid-u tile
    valid_parents: set[str] = {
        str(scored_rows_raw[i]["parent_region_id"])
        for i in sky_idxs
        if scored_rows_raw[i]["B3"]["u"] is not None
    }

    new_u: dict[int, float | None] = {}
    n_vetoed_high_ev = 0
    n_inherited_sliced = 0

    for cid, idxs in comp_members.items():
        valid_u: list[float] = []
        valid_w: list[float] = []
        for i in idxs:
            u_i = scored_rows_raw[i]["B3"]["u"]
            if u_i is not None and math.isfinite(float(u_i)):
                valid_u.append(float(u_i))
                valid_w.append(float(int(s2_masks[i].sum())))
        if not valid_u:
            continue
        if agg_mode == "wmean":
            u_reg = float(np.sum(np.asarray(valid_u) * np.asarray(valid_w)) / max(float(np.sum(valid_w)), 1.0))
        else:
            u_reg = weighted_quantile(valid_u, valid_w, 0.5)

        for i in idxs:
            r = scored_rows_raw[i]
            u_orig = r["B3"]["u"]
            if u_orig is None:
                # Only inherit if it was a 3x3-sliced tile whose SAME parent has valid evidence!
                if inherit_sliced_fallback and (r.get("tile") is not None) and (str(r["parent_region_id"]) in valid_parents):
                    new_u[i] = u_reg
                    n_inherited_sliced += 1
                else:
                    new_u[i] = None
            else:
                if agg_mode == "wmed_guard" and float(u_orig) > float(tau_strong):
                    new_u[i] = float(u_orig)
                    n_vetoed_high_ev += 1
                else:
                    new_u[i] = u_reg

    res = _apply_sky_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, new_u)
    res["n_vetoed_high_evidence_tiles"] = n_vetoed_high_ev
    res["n_inherited_sliced_fallback_tiles"] = n_inherited_sliced
    return res


def compute_region_adjacency_weights(masks: list[np.ndarray]) -> dict[tuple[int, int], int]:
    """Compute exact 4-connected shared pixel boundary lengths L_{ij} between pairs of region masks."""
    n = len(masks)
    if n < 2:
        return {}
    h, w = masks[0].shape[:2]
    # Assign disjoint pixel owner index (for tiling/partitioned regions) or pairwise check
    # Pairwise 1-pixel dilated overlap is exact even when masks touch or slightly overlap!
    adj: dict[tuple[int, int], int] = {}
    for i in range(n):
        mi = masks[i]
        if not mi.any():
            continue
        # Horizontal & vertical 1-step neighbor indicators of mi
        for j in range(i + 1, n):
            mj = masks[j]
            if not mj.any():
                continue
            # Count 4-connected adjacent pixel pairs (p in mi, q in mj)
            cnt = (
                int(np.count_nonzero(mi[:, :-1] & mj[:, 1:]))
                + int(np.count_nonzero(mi[:, 1:] & mj[:, :-1]))
                + int(np.count_nonzero(mi[:-1, :] & mj[1:, :]))
                + int(np.count_nonzero(mi[1:, :] & mj[:-1, :]))
            )
            if cnt > 0:
                adj[(i, j)] = cnt
                adj[(j, i)] = cnt
    return adj


def apply_s3_spatial_sky_consistency(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    *,
    lambda_0: float = 0.50,
    sigma_u: float = 0.50,
    n_steps: int = 2,
) -> dict[str, Any]:
    """`S3` — Evidence-Aware Sky Adjacency-Graph Regularization (ZERO new StreetCLIP calls!).

    Smooths normalized evidence `u_i` strictly along shared sky-to-sky borders `L_{ij}` with
    exponential high-evidence damping:
        lambda_i = lambda_0 * exp(-max(0, u_i - tau_keep)^2 / (2 * sigma_u^2))
        u_i^{new} = (1 - lambda_i) * u_i + lambda_i * (sum_j L_{ij} u_j / sum_j L_{ij})
    Never crosses semantic/object/building/tree/road/T1/UI boundaries.
    """
    sky_idxs = [i for i, r in enumerate(scored_rows_raw) if str(r["semantic_label"]).lower() in SKY]
    if len(sky_idxs) < 2:
        return _apply_sky_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, {})

    sky_masks = [np.asarray(s2_masks[i], dtype=bool) for i in sky_idxs]
    adj = compute_region_adjacency_weights(sky_masks)
    tau_keep = float(ev_cfg["keep_boundary"])

    # Initialize current u values
    cur_u: list[float | None] = [
        (float(scored_rows_raw[i]["B3"]["u"]) if scored_rows_raw[i]["B3"]["u"] is not None else None)
        for i in sky_idxs
    ]
    # Handle 3x3-sliced fallback tiles adjacent to valid same-parent siblings first
    for local_i, global_i in enumerate(sky_idxs):
        if cur_u[local_i] is not None:
            continue
        ri = scored_rows_raw[global_i]
        if ri.get("tile") is None:
            continue
        pid_i = str(ri["parent_region_id"])
        nbr_vals = [
            (cur_u[local_j], adj[(local_i, local_j)])
            for local_j in range(len(sky_idxs))
            if (local_i, local_j) in adj
            and cur_u[local_j] is not None
            and str(scored_rows_raw[sky_idxs[local_j]]["parent_region_id"]) == pid_i
        ]
        if nbr_vals:
            num = sum(float(v) * float(w) for v, w in nbr_vals)
            den = sum(float(w) for _, w in nbr_vals)
            cur_u[local_i] = num / max(den, 1.0)

    # Run n_steps of damped adjacency-graph regularization over valid sky nodes
    for _ in range(int(n_steps)):
        nxt_u = list(cur_u)
        for local_i in range(len(sky_idxs)):
            ui = cur_u[local_i]
            if ui is None:
                continue
            nbrs = [
                (cur_u[local_j], adj[(local_i, local_j)])
                for local_j in range(len(sky_idxs))
                if (local_i, local_j) in adj and cur_u[local_j] is not None
            ]
            if not nbrs:
                continue
            u_nbr = sum(float(v) * float(w) for v, w in nbrs) / max(sum(float(w) for _, w in nbrs), 1.0)
            excess = max(0.0, float(ui) - tau_keep)
            lam = float(lambda_0) * math.exp(-(excess ** 2) / (2.0 * (float(sigma_u) ** 2)))
            nxt_u[local_i] = (1.0 - lam) * float(ui) + lam * u_nbr
        cur_u = nxt_u

    new_u = {sky_idxs[li]: cur_u[li] for li in range(len(sky_idxs))}
    return _apply_sky_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, new_u)
