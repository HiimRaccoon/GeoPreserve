"""Experimental Phase 5 Round 12.3 — Road Permission Consistency (`R0–R3`) Library.

Controlled ablation modifying ONLY Road/Sidewalk (`road`, `sidewalk`) Stage 2 XAI permission logic while
holding Sky, Building, Vegetation, T1, UI, Stage 1 road markings, G3, U_nav, Thin-B0, C2 policy
(`margin <= 0` caps road/sidewalk at `LIGHT`), Uninformative Flag, and routing thresholds 100% FIXED.

Variants:
  - R0 : Current road XAI baseline (3x3 grid when >25% frame, independent tiles, 32 controls).
  - R1 : Connected Road Region XAI (each 8-connected editable road/sidewalk component scored as one
         region without 3x3 grid; NEVER merges physically disconnected roads; audited for control
         starvation, overlap, and Gaussian blur area bias!).
  - R2 : Road Evidence Aggregation (reuses R0 raw baseline XAI; groups ONLY within same connected
         component AND same semantic label; conservative upper-quantile `q=0.60` consensus across
         non-strong tiles while HARD-PROTECTING localized Keep tiles `u_k > 1.25` and NEVER allowing
         `KEEP -> INPAINT` downgrade!).
  - R3 : Evidence-Aware Road Spatial Consistency (4-connected adjacency-graph regularization within
         same connected road component & same semantic label; asymmetric safety-first damping:
         `u_i > 1.0` strongly damped and NEVER downgraded to `INPAINT`, while `u_i <= 1.0` reconciles
         non-physical `L <-> R` patchwork; `too_small` 3x3-sliced siblings inherit conservative max
         of adjacent same-parent siblings!).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy import ndimage

from geocera.evidence.regions import ROADS, permission_ceiling
from geocera.evidence.scoring import ORDER
from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.experimental.round12_2 import compute_region_adjacency_weights, weighted_quantile
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

R12_3_VARIANTS: tuple[str, ...] = ("R0", "R1", "R2", "R3")


def build_connected_road_regions(
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    *,
    tiny_fraction: float = 0.0025,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Construct `R1` connected-component road/sidewalk regions strictly preserving semantic separation
    (`road` vs `sidewalk` NEVER merged!) and physical disconnection (separate connected components
    NEVER merged!). Non-road regions remain 100% untouched!
    """
    h, w = s2_masks.shape[1:] if len(s2_masks) else (0, 0)
    non_road_rows: list[dict[str, Any]] = []
    non_road_masks: list[np.ndarray] = []
    unions_by_lbl: dict[str, np.ndarray] = {}
    has_s1_by_lbl: dict[str, bool] = {}
    max_det_by_lbl: dict[str, float] = {}

    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        lbl = str(r2["semantic_label"]).lower()
        if lbl in ROADS:
            if lbl not in unions_by_lbl:
                unions_by_lbl[lbl] = np.zeros((h, w), dtype=bool)
                has_s1_by_lbl[lbl] = False
                max_det_by_lbl[lbl] = 0.0
            unions_by_lbl[lbl] |= np.asarray(m2, dtype=bool)
            if not str(r2["parent_region_id"]).startswith("d_"):
                has_s1_by_lbl[lbl] = True
            max_det_by_lbl[lbl] = max(max_det_by_lbl[lbl], float(r2.get("detector_score", 0.0)))
        else:
            non_road_rows.append(dict(r2))
            non_road_masks.append(np.asarray(m2, dtype=bool))

    new_road_rows: list[dict[str, Any]] = []
    new_road_masks: list[np.ndarray] = []
    for lbl in sorted(unions_by_lbl.keys()):
        um = unions_by_lbl[lbl]
        if not um.any():
            continue
        cc_l, n_cc = ndimage.label(um, structure=np.ones((3, 3), dtype=int))
        comps = [cc_l == cid for cid in range(1, n_cc + 1)]
        comps.sort(key=lambda m: (-int(m.sum()), int(np.nonzero(m)[0][0]), int(np.nonzero(m)[1][0])))
        prefix = f"s1_{lbl}_conn" if has_s1_by_lbl[lbl] else f"d_s1_{lbl}_conn"
        for idx, cm in enumerate(comps):
            frac = float(cm.mean())
            rid = f"{prefix}_{idx:03d}"
            new_road_rows.append({
                "region_id": rid,
                "parent_region_id": rid,
                "semantic_label": lbl,
                "tile": None,
                "area_fraction": frac,
                "too_small": frac < float(tiny_fraction),
                "detector_score": max_det_by_lbl[lbl],
            })
            new_road_masks.append(cm)

    out_rows = non_road_rows + new_road_rows
    out_masks = np.stack(non_road_masks + new_road_masks, axis=0) if (non_road_masks or new_road_masks) else np.empty((0, h, w), dtype=bool)
    return out_rows, out_masks


def _u_to_cap_road(u: float, ev_cfg: dict[str, Any], *, forbid_inpaint: bool = False) -> str:
    if u > float(ev_cfg["keep_boundary"]):
        return "keep"
    if u > float(ev_cfg["light_boundary"]) or forbid_inpaint:
        return "light_only"
    return "semantic"


def _apply_road_u_overrides(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    new_u_by_ridx: dict[int, float | None],
    forbid_inpaint_ridxs: set[int],
) -> dict[str, Any]:
    """Rebuild road permissions strictly enforcing:
    - C2 Hierarchical Caution (`margin <= 0` -> road/sidewalk capped at `light_only`),
    - Uninformative Flag (`all_scores_uninformative` -> capped at `light_only`),
    - `forbid_inpaint_ridxs` (any tile that was `KEEP` in baseline `R0` can NEVER become `INPAINT`!),
    - Conservative Missing-Evidence for dense `u is None`,
    - Post-XAI guards (`G3`, `U_nav`, `Thin-B0`).
    """
    uninformative = bool(flags.get("all_scores_uninformative", False))
    caution_active = bool(flags.get("caution", False))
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
            cap_b3 = _u_to_cap_road(float(u_new), ev_cfg, forbid_inpaint=(idx in forbid_inpaint_ridxs))
            b3_new = {**b3_old, "u": float(u_new), "cap": cap_b3, "na_reason": None}
        for c in "ABCD":
            common = permission_ceiling(row["semantic_label"], c)
            if uninformative or (caution_active and str(row["semantic_label"]).lower() in ROADS):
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


def apply_r2_road_evidence_aggregation(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    *,
    agg_quantile: float = 0.60,
    keep_hard_lock_u: float = 1.25,
    borderline_relax_consensus_max: float = 0.35,
) -> dict[str, Any]:
    """`R2` — Conservative Road Evidence Aggregation (ZERO new StreetCLIP calls!).

    Groups ONLY subregions with the SAME semantic label (`road` OR `sidewalk`) belonging to the SAME
    8-connected physical road component (NEVER merges disconnected road pieces or road with sidewalk!).
    - Preserves localized geographic evidence:
        * Any tile with `u_k > keep_hard_lock_u (1.25)` is HARD-LOCKED `KEEP` (`u_k` untouched).
        * Any tile with baseline `u_k > 1.0` (`KEEP`) is NEVER allowed to downgrade to `INPAINT`; it may
          step down to `LIGHT` ONLY if `1.0 < u_k <= 1.25` (borderline) AND the rest of its connected road
          component has strong low-evidence consensus `u_reg <= 0.35`.
        * Non-Keep tiles (`u_k <= 1.0`) share conservative area-weighted quantile `q = 0.60` consensus `u_reg`.
        * 3x3-sliced `too_small` road slivers (`tile is not None`) with valid same-parent siblings inherit
          `max(u_reg, 0.51)` if any sibling was Keep else `u_reg` (never unlocking standalone dense tiny regions!).
    """
    road_idxs = [i for i, r in enumerate(scored_rows_raw) if str(r["semantic_label"]).lower() in ROADS]
    if not road_idxs:
        return _apply_road_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, {}, set())

    h, w = s2_masks.shape[1:]
    tau_keep = float(ev_cfg["keep_boundary"])
    new_u: dict[int, float | None] = {}
    forbid_inpaint: set[int] = set()
    n_hard_locked = 0
    n_borderline_k_to_l = 0

    for sem_lbl in sorted({str(scored_rows_raw[i]["semantic_label"]).lower() for i in road_idxs}):
        sub_idxs = [i for i in road_idxs if str(scored_rows_raw[i]["semantic_label"]).lower() == sem_lbl]
        um = np.zeros((h, w), dtype=bool)
        for i in sub_idxs:
            um |= s2_masks[i]
        cc_l, _ = ndimage.label(um, structure=np.ones((3, 3), dtype=int))
        by_cc: dict[int, list[int]] = defaultdict(list)
        for i in sub_idxs:
            vals = cc_l[s2_masks[i]]
            vals = vals[vals > 0]
            if len(vals):
                by_cc[int(np.bincount(vals).argmax())].append(i)

        valid_parents = {
            str(scored_rows_raw[i]["parent_region_id"])
            for i in sub_idxs
            if scored_rows_raw[i]["B3"]["u"] is not None
        }

        for cid, idxs in by_cc.items():
            valid_u, valid_w = [], []
            for i in idxs:
                u_i = scored_rows_raw[i]["B3"]["u"]
                if u_i is not None and math.isfinite(float(u_i)):
                    valid_u.append(float(u_i))
                    valid_w.append(float(int(s2_masks[i].sum())))
            if not valid_u:
                continue
            u_reg = weighted_quantile(valid_u, valid_w, float(agg_quantile))
            any_keep_in_cc = any(v > tau_keep for v in valid_u)

            for i in idxs:
                r = scored_rows_raw[i]
                u_orig = r["B3"]["u"]
                if u_orig is None:
                    if (r.get("tile") is not None) and (str(r["parent_region_id"]) in valid_parents):
                        new_u[i] = max(u_reg, float(ev_cfg["light_boundary"]) + 0.01) if any_keep_in_cc else u_reg
                    else:
                        new_u[i] = None
                    continue
                u_val = float(u_orig)
                if u_val > tau_keep:
                    forbid_inpaint.add(i)
                    if u_val > float(keep_hard_lock_u):
                        new_u[i] = u_val
                        n_hard_locked += 1
                    elif u_reg <= float(borderline_relax_consensus_max):
                        # Step at most from borderline KEEP -> LIGHT (NEVER INPAINT!)
                        new_u[i] = 0.5 * (float(ev_cfg["light_boundary"]) + tau_keep)
                        n_borderline_k_to_l += 1
                    else:
                        new_u[i] = u_val
                        n_hard_locked += 1
                else:
                    new_u[i] = u_reg

    res = _apply_road_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, new_u, forbid_inpaint)
    res["n_hard_locked_keep_tiles"] = n_hard_locked
    res["n_borderline_keep_to_light"] = n_borderline_k_to_l
    return res


def apply_r3_spatial_road_consistency(
    scored_rows_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_union: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
    *,
    lambda_edit: float = 0.50,
    lambda_keep: float = 0.20,
    sigma_keep: float = 0.25,
    n_steps: int = 2,
) -> dict[str, Any]:
    """`R3` — Asymmetric Evidence-Aware Road Spatial Consistency (ZERO new StreetCLIP calls!).

    Operates strictly on 4-connected shared physical borders between subregions of the SAME semantic
    label (`road` or `sidewalk`).
    - Any baseline `KEEP` tile (`u_i > 1.0`) is added to `forbid_inpaint` (NEVER downgraded to `INPAINT`)
      and heavily damped (`lambda_keep=0.20`, sharp `sigma_keep=0.25`), preserving genuine localized Keep!
    - Non-Keep road tiles (`u_i <= 1.0`) reconcile artificial `L <-> R` jumps along shared borders (`lambda_edit=0.50`).
    - 3x3-sliced fallback slivers inherit the conservative MAX `u` of adjacent same-parent siblings.
    """
    road_idxs = [i for i, r in enumerate(scored_rows_raw) if str(r["semantic_label"]).lower() in ROADS]
    if len(road_idxs) < 2:
        return _apply_road_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, {}, set())

    tau_keep = float(ev_cfg["keep_boundary"])
    new_u: dict[int, float | None] = {}
    forbid_inpaint: set[int] = set()

    for sem_lbl in sorted({str(scored_rows_raw[i]["semantic_label"]).lower() for i in road_idxs}):
        sub_idxs = [i for i in road_idxs if str(scored_rows_raw[i]["semantic_label"]).lower() == sem_lbl]
        if len(sub_idxs) < 2:
            continue
        sub_masks = [np.asarray(s2_masks[i], dtype=bool) for i in sub_idxs]
        adj = compute_region_adjacency_weights(sub_masks)

        cur_u: list[float | None] = []
        orig_keep: list[bool] = []
        for gi in sub_idxs:
            u_raw = scored_rows_raw[gi]["B3"]["u"]
            if u_raw is not None and math.isfinite(float(u_raw)):
                uv = float(u_raw)
                cur_u.append(uv)
                is_k = uv > tau_keep
                orig_keep.append(is_k)
                if is_k:
                    forbid_inpaint.add(gi)
            else:
                cur_u.append(None)
                orig_keep.append(False)

        # Conservative max-sibling inheritance ONLY for 3x3-sliced fallback tiles
        for li, gi in enumerate(sub_idxs):
            if cur_u[li] is not None:
                continue
            ri = scored_rows_raw[gi]
            if ri.get("tile") is None:
                continue
            pid_i = str(ri["parent_region_id"])
            nbr_vals = [
                float(cur_u[lj])
                for lj in range(len(sub_idxs))
                if (li, lj) in adj
                and cur_u[lj] is not None
                and str(scored_rows_raw[sub_idxs[lj]]["parent_region_id"]) == pid_i
            ]
            if nbr_vals:
                cur_u[li] = max(nbr_vals)  # Conservative!

        for _ in range(int(n_steps)):
            nxt_u = list(cur_u)
            for li in range(len(sub_idxs)):
                ui = cur_u[li]
                if ui is None:
                    continue
                nbrs = [
                    (float(cur_u[lj]), float(adj[(li, lj)]))
                    for lj in range(len(sub_idxs))
                    if (li, lj) in adj and cur_u[lj] is not None
                ]
                if not nbrs:
                    continue
                u_nbr = sum(v * w for v, w in nbrs) / max(sum(w for _, w in nbrs), 1.0)
                if orig_keep[li] or ui > tau_keep:
                    excess = max(0.0, float(ui) - tau_keep)
                    lam = float(lambda_keep) * math.exp(-(excess ** 2) / (2.0 * (float(sigma_keep) ** 2)))
                else:
                    lam = float(lambda_edit)
                nxt_u[li] = (1.0 - lam) * float(ui) + lam * u_nbr
            cur_u = nxt_u

        for li, gi in enumerate(sub_idxs):
            new_u[gi] = cur_u[li]

    return _apply_road_u_overrides(scored_rows_raw, s2_masks, prot_union, post_guard, flags, cond, ev_cfg, new_u, forbid_inpaint)
