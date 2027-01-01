"""Experimental Phase 5 Round 11.11 — Final Stage 1 Ablation (`I6` vs `I6_noWF`) Library.

Provides pure, unit-tested helpers for:
- Exact composition of `I6_noWF = I1 + U_nav + Thin-B0 + S3` without stale XAI reuse.
- Full Global / Sky / Road K/L/R coverage & road fragmentation metrics on fixed common denominators.
- Exact Direct vs Indirect attribution of Experiment D (Wide/Low-Sat/Faded Paint) between `I6_noWF` and `I6`
  at BOTH pixel level AND Stage 2 region level.
- Critical-group transition matrices & marking recall / Inpaint leakage / Light exposure evaluation
  on retrospective Val-160 (3,200 adjudicated points) and Dev-40 (800 & 836 blind points).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.experimental.round11_8 import compute_r11_8_fragmentation
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

R11_11_VARIANTS: tuple[str, ...] = (
    "B_original",
    "B_original_32",
    "I0",
    "I1",
    "I6_noWF",
    "I6",
)


def load_round11_11_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compose_i6_nowf_caps(caps_i1: np.ndarray, u_nav: np.ndarray, thin_b0: np.ndarray) -> np.ndarray:
    """Compose exact `I6_noWF = I1 + Post-XAI (U_nav | Thin-B0)` permission map.

    Because `U_nav` and `Thin-B0` are monotonic post-XAI guards and `S3` is strictly routing-only,
    `I6_noWF` shares `I1`'s EXACT Stage 1 segmentation and Stage 2 XAI (32 controls) with ZERO
    mask modification prior to Stage 2 (zero stale XAI reuse!).
    """
    return apply_post_xai_guard(caps_i1, np.asarray(u_nav, dtype=bool) | np.asarray(thin_b0, dtype=bool))


def compute_klr_domain_metrics(caps: np.ndarray, domain: np.ndarray) -> dict[str, float | int | str]:
    """Compute exact K / L / R / Editable fractions within a fixed boolean domain mask."""
    c = np.asarray(caps, dtype=np.uint8)
    d = np.asarray(domain, dtype=bool)
    n = int(d.sum())
    if n == 0:
        return {
            "support_px": 0,
            "keep_pct": "",
            "light_pct": "",
            "inpaint_pct": "",
            "editable_pct": "",
        }
    k_px = int((d & (c == KEEP)).sum())
    l_px = int((d & (c == CAP_LIGHT)).sum())
    r_px = int((d & (c == INPAINT)).sum())
    return {
        "support_px": n,
        "keep_pct": round(100.0 * k_px / n, 4),
        "light_pct": round(100.0 * l_px / n, 4),
        "inpaint_pct": round(100.0 * r_px / n, 4),
        "editable_pct": round(100.0 * (l_px + r_px) / n, 4),
    }


def compute_slot_r11_11_metrics(
    caps: np.ndarray,
    non_u0: np.ndarray,
    sky_ref: np.ndarray,
    road_ref: np.ndarray,
    sidewalk_ref: np.ndarray,
    u0: np.ndarray,
    other_t1: np.ndarray,
    p_immutable: np.ndarray,
) -> dict[str, Any]:
    """Compute unified Global / Sky / Road K/L/R + Road fragmentation + Hard invariants for one variant."""
    c = np.asarray(caps, dtype=np.uint8)
    g = compute_klr_domain_metrics(c, non_u0)
    sk = compute_klr_domain_metrics(c, sky_ref & non_u0)
    rd = compute_klr_domain_metrics(c, road_ref & non_u0)
    rd_dom = np.asarray(road_ref, dtype=bool) & np.asarray(non_u0, dtype=bool)
    frag = compute_r11_8_fragmentation(rd_dom, c, np.zeros_like(rd_dom), ~np.asarray(non_u0, dtype=bool))
    is_edit_rd = (c != KEEP) & rd_dom
    rd_bnd_px = (
        int(np.count_nonzero((is_edit_rd[:, 1:] != is_edit_rd[:, :-1]) & rd_dom[:, 1:] & rd_dom[:, :-1]))
        + int(np.count_nonzero((is_edit_rd[1:, :] != is_edit_rd[:-1, :]) & rd_dom[1:, :] & rd_dom[:-1, :]))
    ) if rd_dom.any() else 0

    u0_loss = int((np.asarray(u0, dtype=bool) & (c != KEEP)).sum())
    ot1_loss = int((np.asarray(other_t1, dtype=bool) & (c != KEEP)).sum())
    imm_loss = int((np.asarray(p_immutable, dtype=bool) & (c != KEEP)).sum())

    return {
        "global_support_px": g["support_px"],
        "global_K_pct": g["keep_pct"],
        "global_L_pct": g["light_pct"],
        "global_R_pct": g["inpaint_pct"],
        "global_E_pct": g["editable_pct"],
        "sky_support_px": sk["support_px"],
        "sky_K_pct": sk["keep_pct"],
        "sky_L_pct": sk["light_pct"],
        "sky_R_pct": sk["inpaint_pct"],
        "sky_E_pct": sk["editable_pct"],
        "road_support_px": rd["support_px"],
        "road_K_pct": rd["keep_pct"],
        "road_L_pct": rd["light_pct"],
        "road_R_pct": rd["inpaint_pct"],
        "road_E_pct": rd["editable_pct"],
        "road_keep_cc": int(frag["road_keep_cc"]),
        "road_keep_cc_per_mp": frag["cc_per_mp_road"],
        "road_boundary_px": rd_bnd_px,
        "road_boundary_per_1k_edit": frag["boundary_len_per_1k_editable"],
        "road_largest_edit_cc_frac": frag["largest_editable_cc_frac"],
        "u0_loss_px": u0_loss,
        "other_t1_loss_px": ot1_loss,
        "immutable_loss_px": imm_loss,
        "all_invariants_pass": (u0_loss == 0 and ot1_loss == 0 and imm_loss == 0),
    }


def analyze_exp_d_direct_and_indirect_impact(
    caps_i6_nowf: np.ndarray,
    caps_i6: np.ndarray,
    wf_new_dilated: np.ndarray,
    non_u0: np.ndarray,
    s2_rows_i1: list[dict[str, Any]],
    s2_masks_i1: np.ndarray,
    s2_rows_i6: list[dict[str, Any]],
    s2_masks_i6: np.ndarray,
) -> dict[str, Any]:
    """Quantify EXACT direct vs indirect Stage 1/2 changes caused by Experiment D (`I6` vs `I6_noWF`).

    - Direct pixel changes: pixels inside `wf_new_dilated & non_u0` whose final permission differs
      between `I6_noWF` and `I6` (expected: `L->K` or `R->K` locking newly detected wide/faded paint).
    - Indirect pixel changes: pixels OUTSIDE `wf_new_dilated` (`non_u0 & ~wf_new_dilated`) whose final
      permission differs between `I6_noWF` and `I6` due to Stage 2 mask geometry/split/control shifts!
    - Region-level changes: compares Stage 2 region mask SHA-256 sets between `I1` (stage 2 of `I6_noWF`)
      and `I6_base` (stage 2 of `I6`) to count exact added, removed, and unchanged Stage 2 regions.
    """
    c_nw = np.asarray(caps_i6_nowf, dtype=np.uint8)
    c_i6 = np.asarray(caps_i6, dtype=np.uint8)
    wf = np.asarray(wf_new_dilated, dtype=bool) & np.asarray(non_u0, dtype=bool)
    outside = np.asarray(non_u0, dtype=bool) & (~wf)

    diff = (c_nw != c_i6) & np.asarray(non_u0, dtype=bool)
    direct_diff = diff & wf
    indirect_diff = diff & outside

    def _trans_counts(mask: np.ndarray) -> dict[str, int]:
        names = {KEEP: "K", CAP_LIGHT: "L", INPAINT: "R"}
        out: dict[str, int] = {}
        for a_v, a_n in names.items():
            for b_v, b_n in names.items():
                if a_v == b_v:
                    continue
                out[f"{a_n}_to_{b_n}"] = int((mask & (c_nw == a_v) & (c_i6 == b_v)).sum())
        return out

    def _region_shas(rows: list[dict[str, Any]], masks: np.ndarray) -> dict[str, str]:
        out: dict[str, str] = {}
        for r, m in zip(rows, masks, strict=True):
            h_hex = hashlib.sha256(np.packbits(np.asarray(m, dtype=bool).ravel()).tobytes()).hexdigest()[:16]
            out[f"{r['semantic_label']}:{h_hex}:{int(m.sum())}"] = str(r["region_id"])
        return out

    s1_set = set(_region_shas(s2_rows_i1, s2_masks_i1).keys())
    s6_set = set(_region_shas(s2_rows_i6, s2_masks_i6).keys())
    n_unchanged = len(s1_set & s6_set)
    n_removed_from_i1 = len(s1_set - s6_set)
    n_added_in_i6 = len(s6_set - s1_set)

    d_tr = _trans_counts(direct_diff)
    i_tr = _trans_counts(indirect_diff)
    nu0_px = max(int(np.asarray(non_u0, dtype=bool).sum()), 1)

    return {
        "wf_new_dilated_px": int(wf.sum()),
        "wf_new_dilated_pct": round(100.0 * int(wf.sum()) / nu0_px, 4),
        "total_perm_changed_px": int(diff.sum()),
        "total_perm_changed_pct": round(100.0 * int(diff.sum()) / nu0_px, 4),
        "direct_changed_px": int(direct_diff.sum()),
        "direct_L_to_K_px": d_tr["L_to_K"],
        "direct_R_to_K_px": d_tr["R_to_K"],
        "indirect_changed_px": int(indirect_diff.sum()),
        "indirect_changed_pct": round(100.0 * int(indirect_diff.sum()) / nu0_px, 4),
        "indirect_K_to_L_px": i_tr["K_to_L"],
        "indirect_K_to_R_px": i_tr["K_to_R"],
        "indirect_L_to_R_px": i_tr["L_to_R"],
        "indirect_L_to_K_px": i_tr["L_to_K"],
        "indirect_R_to_K_px": i_tr["R_to_K"],
        "indirect_R_to_L_px": i_tr["R_to_L"],
        "n_s2_regions_i1": len(s2_rows_i1),
        "n_s2_regions_i6": len(s2_rows_i6),
        "n_s2_regions_unchanged": n_unchanged,
        "n_s2_regions_removed_from_i1": n_removed_from_i1,
        "n_s2_regions_added_in_i6": n_added_in_i6,
        "n_s2_regions_changed_union": n_removed_from_i1 + n_added_in_i6,
        "slot_has_any_exp_d_mask": int(wf.sum()) > 0,
        "slot_has_indirect_perm_change": int(indirect_diff.sum()) > 0,
    }


def compute_marking_protection_and_leakage(
    points: list[dict[str, Any]],
    variant: str,
    pos_labels: set[str] | frozenset[str],
    *,
    label_key: str = "eval_label",
    weighted: bool = True,
) -> dict[str, Any]:
    """Compute exact Keep Recall, Light Exposure, and Inpaint Leakage on positive points."""
    cap_col = f"{variant}_cap"
    sum_w = 0.0
    w_k = w_l = w_r = 0.0
    n_pts = 0
    srcs: set[str] = set()
    for p in points:
        if str(p.get(label_key, "")).strip() not in pos_labels:
            continue
        w_str = str(p.get("point_pixel_weight", "")).strip()
        w = float(w_str) if (weighted and w_str != "") else 1.0
        cap = str(p[cap_col]).strip().upper()
        n_pts += 1
        srcs.add(str(p["sample_id"]))
        sum_w += w
        if cap == "KEEP":
            w_k += w
        elif cap == "LIGHT":
            w_l += w
        elif cap == "INPAINT":
            w_r += w
    if sum_w <= 0.0:
        return {"n_pos_pts": 0, "n_pos_sources": 0, "keep_recall_pct": "", "light_exposure_pct": "", "inpaint_leakage_pct": ""}
    return {
        "n_pos_pts": n_pts,
        "n_pos_sources": len(srcs),
        "keep_recall_pct": round(100.0 * w_k / sum_w, 2),
        "light_exposure_pct": round(100.0 * w_l / sum_w, 2),
        "inpaint_leakage_pct": round(100.0 * w_r / sum_w, 2),
    }


def compute_transition_matrix_for_group(
    points: list[dict[str, Any]],
    variant_from: str,
    variant_to: str,
    pos_labels: set[str] | frozenset[str],
    *,
    label_key: str = "eval_label",
) -> dict[str, int]:
    """Count unweighted permission transitions (K->L, K->R, L->R, L->K, R->K, R->L) for a semantic group."""
    cf = f"{variant_from}_cap"
    ct = f"{variant_to}_cap"
    cnt: Counter[str] = Counter()
    for p in points:
        if str(p.get(label_key, "")).strip() not in pos_labels:
            continue
        a = str(p[cf]).strip().upper()[0]  # K, L, or I
        b = str(p[ct]).strip().upper()[0]
        a = "R" if a == "I" else a
        b = "R" if b == "I" else b
        cnt[f"{a}_to_{b}"] += 1
    keys = ("K_to_K", "K_to_L", "K_to_R", "L_to_K", "L_to_L", "L_to_R", "R_to_K", "R_to_L", "R_to_R")
    return {k: int(cnt[k]) for k in keys}


def paired_cluster_bootstrap_delta(
    deltas: np.ndarray | list[float],
    cluster_ids: list[str],
    *,
    n_boot: int = 10_000,
    seed: int = 118042,
) -> dict[str, float]:
    """Deterministic cluster-resampled bootstrap 95% CI for paired deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    by_cl: dict[str, list[float]] = {}
    for d, cid in zip(arr.tolist(), cluster_ids, strict=True):
        by_cl.setdefault(str(cid), []).append(float(d))
    cl_keys = sorted(by_cl.keys())
    cl_sums = np.asarray([sum(by_cl[k]) for k in cl_keys], dtype=np.float64)
    cl_cnts = np.asarray([len(by_cl[k]) for k in cl_keys], dtype=np.float64)
    n_cl = len(cl_keys)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_cl, size=(int(n_boot), n_cl))
    boot_means = cl_sums[idx].sum(axis=1) / np.maximum(cl_cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}
