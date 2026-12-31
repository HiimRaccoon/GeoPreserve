"""Experimental Phase 5 Round 11.10 — Annotation Completeness, Statistical Sensitivity &
Evaluation Methodology Redesign Library.

Strictly read-only on Round 11.8 and Round 11.9 historical artifacts.
Provides:
- Exact global best-case / worst-case bounds over unresolved AMBIGUOUS points via
  Dinkelbach fractional programming (verified against brute-force enumeration).
- Leave-One-Point-Out (LOPO) and Leave-One-Source-Out (LOSO) influence ranking
  without ever clipping or dropping HT weights.
- HT weight concentration diagnostics (Gini, max/median ratio, point & source ESS).
- Retrospective stratum variance & PPS / Neyman allocation simulation on Val-160 masks.
- Monte Carlo power & sample-size simulator for targeted validation pre-registration.
- Strictly separated AI-adjudication vs human-ground-truth schema helpers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

import numpy as np
from scipy import ndimage, stats

from geocera.experimental.round11_9 import (
    CRITICAL_GEO_LABELS,
    POS_MARKING_LABELS,
    R11_9_BOOTSTRAPS,
    R11_9_SEED,
    SEMANTIC_AUDIT_GROUPS,
    clopper_pearson_upper_95,
    compute_group_recall_and_uncertainty,
)

R11_10_SEED = R11_9_SEED  # 118042


# ---------------------------------------------------------------------------
# 1. Exact Best-Case / Worst-Case Bounds over Unresolved Ambiguous Points
# ---------------------------------------------------------------------------


def exact_fractional_bounds_for_delta(
    base_num: float,
    base_den: float,
    amb_items: list[tuple[float, float]],
    *,
    max_iter: int = 40,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute MATHEMATICALLY EXACT global min (worst-case) and max (best-case) of:

        Delta(x) = (base_num + sum_i x_i * n_i) / (base_den + sum_i x_i * d_i)

    over all x in {0, 1}^m (where x_i = 1 includes unresolved item i in the target semantic group,
    with weight d_i > 0 and signed delta contribution n_i = d_i * (a_i - b_i) in {-d_i, 0, +d_i}),
    using Dinkelbach's exact parametric fractional programming algorithm.
    """
    items = [(float(n_i), float(d_i)) for n_i, d_i in amb_items if float(d_i) > 0.0]
    m = len(items)
    if base_den <= 0.0 and m == 0:
        return {
            "base_delta": float("nan"),
            "worst_case_delta": float("nan"),
            "best_case_delta": float("nan"),
            "worst_selected_idx": [],
            "best_selected_idx": [],
        }

    base_delta = (base_num / base_den) if base_den > 0.0 else float("nan")

    def _solve(maximize: bool) -> tuple[float, list[int]]:
        # Initialize lambda safely
        if base_den > 0.0:
            lam = base_num / base_den
        else:
            lam = max(n / d for n, d in items) if maximize else min(n / d for n, d in items)

        best_sel: list[int] = []
        for _ in range(max_iter):
            sel: list[int] = []
            num = base_num
            den = base_den
            for i, (n_i, d_i) in enumerate(items):
                score = (n_i - lam * d_i) if maximize else (lam * d_i - n_i)
                if score > 0.0:
                    sel.append(i)
                    num += n_i
                    den += d_i
            if den <= 0.0:
                # If base_den == 0 and nothing chosen, pick single best/worst item
                idx_opt = max(range(m), key=lambda i: items[i][0] / items[i][1]) if maximize else min(range(m), key=lambda i: items[i][0] / items[i][1])
                return items[idx_opt][0] / items[idx_opt][1], [idx_opt]
            new_lam = num / den
            best_sel = sel
            if abs(new_lam - lam) <= tol:
                return new_lam, best_sel
            lam = new_lam
        return lam, best_sel

    best_val, best_idx = _solve(maximize=True)
    worst_val, worst_idx = _solve(maximize=False)
    return {
        "base_delta": base_delta,
        "worst_case_delta": worst_val,
        "best_case_delta": best_val,
        "worst_selected_idx": worst_idx,
        "best_selected_idx": best_idx,
    }


def compute_group_sensitivity_bounds(
    points: list[dict[str, Any]],
    variant_a: str,
    variant_b: str,
    pos_labels: set[str] | frozenset[str],
    unresolved_keys: set[tuple[str, int]],
    *,
    label_key: str = "eval_label",
    weighted: bool = True,
    restrict_unresolved_to_plausible: bool = False,
    plausible_unresolved_keys: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Compute base delta plus mathematically exact worst-case / best-case bounds
    when unresolved points may either belong to `pos_labels` or be background.
    """
    ka = f"{variant_a}_cap"
    kb = f"{variant_b}_cap"

    base_num = 0.0
    base_den = 0.0
    amb_pts: list[dict[str, Any]] = []
    amb_items: list[tuple[float, float]] = []

    active_unres = (
        (unresolved_keys & plausible_unresolved_keys)
        if (restrict_unresolved_to_plausible and plausible_unresolved_keys is not None)
        else unresolved_keys
    )

    for p in points:
        k = (str(p["sample_id"]), int(p["point_index"]))
        w_str = str(p.get("point_pixel_weight", "")).strip()
        w = float(w_str) if (weighted and w_str != "") else 1.0
        a_k = 1.0 if str(p[ka]).strip().upper() == "KEEP" else 0.0
        b_k = 1.0 if str(p[kb]).strip().upper() == "KEEP" else 0.0
        if k in active_unres:
            amb_pts.append(p)
            amb_items.append((w * (a_k - b_k), w))
        elif str(p.get(label_key, "")).strip() in pos_labels:
            base_num += w * (a_k - b_k)
            base_den += w

    bnds = exact_fractional_bounds_for_delta(base_num, base_den, amb_items)
    worst_ids = [f"{amb_pts[i]['sample_id']}#{amb_pts[i]['point_index']}" for i in bnds["worst_selected_idx"]]
    best_ids = [f"{amb_pts[i]['sample_id']}#{amb_pts[i]['point_index']}" for i in bnds["best_selected_idx"]]
    return {
        "n_unresolved_considered": len(amb_pts),
        "base_delta": bnds["base_delta"],
        "worst_case_delta": bnds["worst_case_delta"],
        "best_case_delta": bnds["best_case_delta"],
        "bound_width": (bnds["best_case_delta"] - bnds["worst_case_delta"])
        if (math.isfinite(bnds["best_case_delta"]) and math.isfinite(bnds["worst_case_delta"]))
        else float("nan"),
        "worst_case_drivers": ";".join(worst_ids[:8]),
        "best_case_drivers": ";".join(best_ids[:8]),
    }


# ---------------------------------------------------------------------------
# 2. Leave-One-Point-Out (LOPO), LOSO & HT Weight Concentration Diagnostics
# ---------------------------------------------------------------------------


def gini_coefficient(weights: np.ndarray) -> float:
    """Exact Gini coefficient of positive weights (0 = uniform, ->1 = extreme concentration)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0)]
    n = w.size
    if n <= 1:
        return 0.0
    w_sorted = np.sort(w)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * w_sorted)) / (n * np.sum(w_sorted)) - (n + 1.0) / n)


def compute_lopo_and_weight_diagnostics(
    points: list[dict[str, Any]],
    variant_a: str,
    variant_b: str,
    pos_labels: set[str] | frozenset[str],
    *,
    label_key: str = "eval_label",
    weighted: bool = True,
) -> dict[str, Any]:
    """Compute Leave-One-Point-Out (LOPO) influence for every positive point in `pos_labels`,
    plus Leave-One-Source-Out (LOSO) and full HT weight concentration metrics (NEVER clipping weights).
    """
    ka = f"{variant_a}_cap"
    kb = f"{variant_b}_cap"
    pos_pts: list[tuple[dict[str, Any], float, float, float]] = []
    tot_a = tot_b = tot_w = 0.0
    by_src: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    for p in points:
        if str(p.get(label_key, "")).strip() not in pos_labels:
            continue
        w_str = str(p.get("point_pixel_weight", "")).strip()
        w = float(w_str) if (weighted and w_str != "") else 1.0
        ak = 1.0 if str(p[ka]).strip().upper() == "KEEP" else 0.0
        bk = 1.0 if str(p[kb]).strip().upper() == "KEEP" else 0.0
        pos_pts.append((p, w, ak, bk))
        tot_a += w * ak
        tot_b += w * bk
        tot_w += w
        by_src[str(p["sample_id"])].append((w, ak, bk))

    if not pos_pts or tot_w <= 0.0:
        return {"n_pos_pts": 0, "lopo_rows": [], "lopo_min": float("nan"), "lopo_max": float("nan"), "weight_stats": {}}

    full_delta = (tot_a - tot_b) / tot_w
    lopo_rows: list[dict[str, Any]] = []
    lopo_deltas: list[float] = []
    for p, w, ak, bk in pos_pts:
        rem_w = tot_w - w
        if rem_w <= 0.0:
            continue
        d_wo = ((tot_a - w * ak) - (tot_b - w * bk)) / rem_w
        infl = full_delta - d_wo
        lopo_deltas.append(d_wo)
        lopo_rows.append({
            "sample_id": p["sample_id"],
            "point_index": int(p["point_index"]),
            "blind_point_id": p.get("blind_point_id", f"{p['sample_id']}_P{int(p['point_index']):02d}"),
            "stratum": p.get("stratum", ""),
            "label": str(p.get(label_key, "")),
            "weight": round(w, 4),
            "weight_share": round(w / tot_w, 6),
            "cap_a": p[ka],
            "cap_b": p[kb],
            "full_delta": round(full_delta, 6),
            "delta_without_point": round(d_wo, 6),
            "lopo_influence": round(infl, 6),
            "abs_lopo_influence": round(abs(infl), 6),
        })
    lopo_rows.sort(key=lambda r: -float(r["abs_lopo_influence"]))

    loso_deltas: list[float] = []
    src_weights: list[float] = []
    for sid, items in by_src.items():
        sw = sum(x[0] for x in items)
        sa = sum(x[0] * x[1] for x in items)
        sb = sum(x[0] * x[2] for x in items)
        src_weights.append(sw)
        if tot_w - sw > 0.0:
            loso_deltas.append(((tot_a - sa) - (tot_b - sb)) / (tot_w - sw))

    w_arr = np.asarray([x[1] for x in pos_pts], dtype=np.float64)
    sw_arr = np.sort(np.asarray(src_weights, dtype=np.float64))[::-1]
    pt_ess = float((w_arr.sum() ** 2) / max(float((w_arr ** 2).sum()), 1e-12))
    src_ess = float((sw_arr.sum() ** 2) / max(float((sw_arr ** 2).sum()), 1e-12))
    w_med = float(np.median(w_arr))
    weight_stats = {
        "n_pos_pts": len(pos_pts),
        "n_pos_sources": len(by_src),
        "point_ess": round(pt_ess, 2),
        "source_ess": round(src_ess, 2),
        "w_min": round(float(w_arr.min()), 2),
        "w_median": round(w_med, 2),
        "w_max": round(float(w_arr.max()), 2),
        "w_max_over_median": round(float(w_arr.max()) / max(w_med, 1e-12), 2),
        "w_max_over_min": round(float(w_arr.max()) / max(float(w_arr.min()), 1e-12), 2),
        "weight_gini": round(gini_coefficient(w_arr), 4),
        "top1_src_share": round(float(sw_arr[0]) / max(tot_w, 1e-12), 5),
        "top5_src_share": round(float(sw_arr[:5].sum()) / max(tot_w, 1e-12), 5),
        "top10_src_share": round(float(sw_arr[:10].sum()) / max(tot_w, 1e-12), 5),
        "lopo_min": round(min(lopo_deltas), 6) if lopo_deltas else "",
        "lopo_max": round(max(lopo_deltas), 6) if lopo_deltas else "",
        "loso_min": round(min(loso_deltas), 6) if loso_deltas else "",
        "loso_max": round(max(loso_deltas), 6) if loso_deltas else "",
    }
    return {
        "n_pos_pts": len(pos_pts),
        "full_delta": full_delta,
        "lopo_rows": lopo_rows,
        "weight_stats": weight_stats,
    }


# ---------------------------------------------------------------------------
# 3. PPS / Neyman Allocation & Monte Carlo Power / Sample-Size Simulation
# ---------------------------------------------------------------------------


R11_8_NOMINAL_QUOTAS: dict[str, int] = {
    "A1_nav_ui_union": 1,
    "A2_thin_union": 1,
    "A3_road_marking_union": 3,
    "A4_road_released_union": 2,
    "A5_unprotected_road": 3,
    "A6_vehicle_person_imm": 2,
    "A7_nonroad_sky_bld_veg_bg": 3,
}

R11_8_REDISTRIBUTION_FILL_ORDER: tuple[str, ...] = (
    "A3_road_marking_union",
    "A5_unprotected_road",
    "A6_vehicle_person_imm",
    "A7_nonroad_sky_bld_veg_bg",
    "A4_road_released_union",
)


def reallocate_r118_image_quotas(
    stratum_areas: dict[str, float],
    nominal_quotas: dict[str, int] | None = None,
    fill_order: tuple[str, ...] = R11_8_REDISTRIBUTION_FILL_ORDER,
) -> dict[str, int]:
    """Reproduce Round 11.8's EXACT empty-stratum quota redistribution (`round11_8.py:524-549`).

    Guarantees sum(quotas.values()) == sum(nominal_quotas.values()) (15 pts/source) whenever
    total non-zero pixels across fill_order strata >= nominal budget.
    """
    nom = nominal_quotas or R11_8_NOMINAL_QUOTAS
    quotas: dict[str, int] = {}
    spare = 0
    for sname, q in nom.items():
        cnt = int(round(max(0.0, float(stratum_areas.get(sname, 0.0)))))
        if cnt == 0:
            quotas[sname] = 0
            spare += q
        else:
            take = min(q, cnt)
            quotas[sname] = take
            spare += q - take

    while spare > 0:
        progressed = False
        for fn in fill_order:
            if spare <= 0:
                break
            cnt = int(round(max(0.0, float(stratum_areas.get(fn, 0.0)))))
            if cnt > quotas.get(fn, 0):
                quotas[fn] = quotas.get(fn, 0) + 1
                spare -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def simulate_allocation_ess_comparison(
    stratum_areas_by_src: list[dict[str, float]],
    stratum_pos_rates: dict[str, float],
    total_points_budget: int = 2400,
    *,
    use_r118_redistribution: bool = True,
) -> dict[str, Any]:
    """Compare R11.8's fixed per-image stratum quota (WITH exact empty-stratum redistribution!)
    against pooled PPS (area-proportional) and Neyman-optimal allocation across the SAME real
    Val-160 stratum pixel areas at IDENTICAL total point budget (2,400 points for 160 images).
    """
    n_src = len(stratum_areas_by_src)
    strata = sorted(stratum_pos_rates.keys())
    A_h = {s: float(sum(r.get(s, 0.0) for r in stratum_areas_by_src)) for s in strata}
    A_tot = sum(A_h.values())

    # 1. R11.8 per-image quotas (exact empty-stratum redistribution vs legacy non-redistributed)
    nom_q = {s: R11_8_NOMINAL_QUOTAS.get(s, 1) for s in strata}
    fill_ord = tuple(s for s in R11_8_REDISTRIBUTION_FILL_ORDER if s in nom_q) + tuple(
        s for s in strata if s not in R11_8_REDISTRIBUTION_FILL_ORDER
    )

    def _eval_r118_per_image(redistribute: bool) -> dict[str, Any]:
        r118_sw = 0.0
        r118_sw2 = 0.0
        r118_pos = 0.0
        r118_ws: list[float] = []
        tot_alloc = 0
        alloc_by_stratum: Counter[str] = Counter()
        for r in stratum_areas_by_src:
            if redistribute:
                q_map = reallocate_r118_image_quotas(r, nominal_quotas=nom_q, fill_order=fill_ord)
            else:
                q_map = {s: (min(nom_q[s], int(round(r.get(s, 0.0)))) if r.get(s, 0.0) > 0 else 0) for s in strata}
            for s in strata:
                a = float(r.get(s, 0.0))
                q = int(q_map.get(s, 0))
                if a > 0.0 and q > 0:
                    tot_alloc += q
                    alloc_by_stratum[s] += q
                    if stratum_pos_rates[s] > 0.0:
                        w = a / float(q)
                        ep = q * stratum_pos_rates[s]
                        r118_pos += ep
                        r118_sw += ep * w
                        r118_sw2 += ep * (w ** 2)
                        r118_ws.append(w)
        return {
            "total_allocated_pts": int(tot_alloc),
            "allocation": {s: int(alloc_by_stratum[s]) for s in strata},
            "expected_pos_pts": round(r118_pos, 1),
            "expected_ess": round((r118_sw ** 2) / max(r118_sw2, 1e-12), 2),
            "w_max_over_min": round(max(r118_ws) / max(min(r118_ws), 1e-12), 2) if r118_ws else 0.0,
        }

    r118_exact = _eval_r118_per_image(redistribute=use_r118_redistribution)
    r118_no_redist = _eval_r118_per_image(redistribute=False)

    # 2. Pooled PPS (equal pixel weight across the entire population: n_h proportional to A_h)
    n_pps = {s: max(1, int(round(total_points_budget * A_h[s] / max(A_tot, 1.0)))) for s in strata}
    # Adjust largest stratum so sum(n_pps) == total_points_budget EXACTLY
    diff_pps = total_points_budget - sum(n_pps.values())
    if diff_pps != 0 and strata:
        top_s = max(strata, key=lambda s: n_pps[s])
        n_pps[top_s] = max(1, n_pps[top_s] + diff_pps)
    w_pps_by_s = {s: A_h[s] / float(n_pps[s]) for s in strata}

    # 3. Neyman allocation for rare-feature recall (n_h proportional to A_h * sqrt(p_h * (1 - p_h)), floor 20)
    ney_score = {s: A_h[s] * math.sqrt(max(stratum_pos_rates[s] * (1.0 - stratum_pos_rates[s]), 1e-4)) for s in strata}
    ney_tot = sum(ney_score.values())
    n_ney = {s: max(20, int(round(total_points_budget * ney_score[s] / max(ney_tot, 1e-9)))) for s in strata}
    scale = float(total_points_budget) / float(sum(n_ney.values()))
    n_ney = {s: max(10, int(round(v * scale))) for s, v in n_ney.items()}
    diff_ney = total_points_budget - sum(n_ney.values())
    if diff_ney != 0 and strata:
        top_s = max(strata, key=lambda s: n_ney[s])
        n_ney[top_s] = max(10, n_ney[top_s] + diff_ney)
    w_ney_by_s = {s: A_h[s] / float(n_ney[s]) for s in strata}

    def _expected_ess(n_alloc: dict[str, int], w_map: dict[str, float]) -> dict[str, Any]:
        sum_w = sum(n_alloc[s] * stratum_pos_rates[s] * w_map[s] for s in strata)
        sum_w2 = sum(n_alloc[s] * stratum_pos_rates[s] * (w_map[s] ** 2) for s in strata)
        tot_pos = sum(n_alloc[s] * stratum_pos_rates[s] for s in strata)
        ws_pos = [w_map[s] for s in strata if stratum_pos_rates[s] > 0 and n_alloc[s] > 0]
        ws_all = [w_map[s] for s in strata if n_alloc[s] > 0 and A_h[s] > 0]
        return {
            "total_allocated_pts": int(sum(n_alloc.values())),
            "expected_pos_pts": round(tot_pos, 1),
            "expected_ess": round((sum_w ** 2) / max(sum_w2, 1e-12), 2),
            "w_max_over_min": round(max(ws_pos) / max(min(ws_pos), 1e-12), 2) if ws_pos else 0.0,
            "w_max_over_min_all_strata": round(max(ws_all) / max(min(ws_all), 1e-12), 2) if ws_all else 0.0,
        }

    return {
        "n_sources": n_src,
        "budget_pts": total_points_budget,
        "r11_8_fixed_per_image": r118_exact,
        "r11_8_legacy_no_redistribution": r118_no_redist,
        "pooled_pps": {**_expected_ess(n_pps, w_pps_by_s), "allocation": n_pps},
        "pooled_neyman": {**_expected_ess(n_ney, w_ney_by_s), "allocation": n_ney},
    }


def check_stratified_allocation_feasibility(
    stratum_total_areas: dict[str, float],
    stratum_pos_rates: dict[str, float],
    *,
    total_points_budget: int = 1920,
    min_quota: int = 40,
    max_weight_ratio: float = 15.0,
    min_expected_ess: float = 30.0,
) -> dict[str, Any]:
    """Mathematically verify whether (min_quota, max_weight_ratio, min_expected_ess, total_points_budget)
    can be SIMULTANEOUSLY satisfied across the given strata.

    For any allocation n_h >= min_quota with sum(n_h) == B and stratum weight w_h = A_h / n_h:
      To minimize R = max_h (A_h / n_h) / min_h (A_h / n_h), set w_h = c for all strata where
      A_h / c >= min_quota, and n_h = min_quota for small strata where A_h / c < min_quota.
      Then max(w) = c = A_large / (B - k_clamped * min_quota) and min(w) = min(A_h) / min_quota.
    """
    strata = sorted(k for k, v in stratum_total_areas.items() if float(v) > 0.0)
    k = len(strata)
    if k == 0 or total_points_budget < k * min_quota:
        return {
            "feasible": False,
            "reason": "budget_below_k_times_min_quota",
            "min_achievable_weight_ratio": float("inf"),
            "min_budget_for_target_ratio": float("inf"),
        }

    areas = {s: float(stratum_total_areas[s]) for s in strata}
    # Exact water-filling solution that minimizes max(w) / min(w) subject to n_h >= min_quota, sum(n_h) == B
    # Sort strata by ascending area; find number m of smallest strata clamped at min_quota
    ordered = sorted(strata, key=lambda s: areas[s])
    best_alloc: dict[str, float] = {}
    for m in range(k):
        clamped = ordered[:m]
        free = ordered[m:]
        rem_budget = float(total_points_budget - m * min_quota)
        if rem_budget <= 0:
            break
        free_area = sum(areas[s] for s in free)
        # Water level c = free_area / rem_budget; check if smallest free stratum gets >= min_quota
        n_smallest_free = rem_budget * (areas[free[0]] / free_area)
        if n_smallest_free >= float(min_quota) - 1e-9:
            alloc = {s: float(min_quota) for s in clamped}
            for s in free:
                alloc[s] = rem_budget * (areas[s] / free_area)
            best_alloc = alloc
            break
    if not best_alloc:
        best_alloc = {s: float(total_points_budget) / float(k) for s in strata}

    # Integerize while preserving >= min_quota and exact total_points_budget
    int_alloc = {s: max(min_quota, int(round(best_alloc[s]))) for s in strata}
    diff = total_points_budget - sum(int_alloc.values())
    if diff != 0:
        largest_s = ordered[-1]
        int_alloc[largest_s] = max(min_quota, int_alloc[largest_s] + diff)

    w_cont = {s: areas[s] / best_alloc[s] for s in strata}
    w_int = {s: areas[s] / float(int_alloc[s]) for s in strata}
    min_ratio_cont = max(w_cont.values()) / min(w_cont.values())
    min_ratio_int = max(w_int.values()) / min(w_int.values())

    # Exact minimum budget B* needed so that n_h >= min_quota AND max(w)/min(w) <= max_weight_ratio:
    # We need c <= max_weight_ratio * (A_min / min_quota) = w_cap, so n_h >= max(min_quota, A_h / w_cap).
    a_min = areas[ordered[0]]
    w_cap = max_weight_ratio * (a_min / float(min_quota))
    min_budget_exact = sum(max(float(min_quota), areas[s] / w_cap) for s in strata)

    # Also compute actual Neyman allocation with floor=min_quota at this budget
    ney_sc = {s: areas[s] * math.sqrt(max(float(stratum_pos_rates.get(s, 0.01)) * (1.0 - float(stratum_pos_rates.get(s, 0.01))), 1e-4)) for s in strata}
    ney_sum = sum(ney_sc.values())
    # Water-fill Neyman with floor=min_quota
    n_ney = {s: max(min_quota, int(round(total_points_budget * ney_sc[s] / max(ney_sum, 1e-9)))) for s in strata}
    rem = total_points_budget - sum(n_ney.values())
    while rem != 0:
        step = 1 if rem > 0 else -1
        cands = [s for s in strata if (n_ney[s] + step) >= min_quota]
        if not cands:
            break
        pick = max(cands, key=lambda s: ney_sc[s] / max(n_ney[s], 1)) if step > 0 else max(cands, key=lambda s: n_ney[s])
        n_ney[pick] += step
        rem -= step
    w_ney = {s: areas[s] / float(n_ney[s]) for s in strata}
    ney_ratio_all = max(w_ney.values()) / min(w_ney.values())
    sum_w = sum(n_ney[s] * float(stratum_pos_rates.get(s, 0.0)) * w_ney[s] for s in strata)
    sum_w2 = sum(n_ney[s] * float(stratum_pos_rates.get(s, 0.0)) * (w_ney[s] ** 2) for s in strata)
    ney_ess = (sum_w ** 2) / max(sum_w2, 1e-12) if sum_w2 > 0 else 0.0

    feasible_ratio = min_ratio_cont <= max_weight_ratio + 1e-9
    feasible_ney_all = (ney_ratio_all <= max_weight_ratio + 1e-9) and (ney_ess >= min_expected_ess)
    return {
        "n_strata": k,
        "smallest_stratum": ordered[0],
        "largest_stratum": ordered[-1],
        "area_ratio_max_over_min": round(areas[ordered[-1]] / a_min, 2),
        "total_points_budget": int(total_points_budget),
        "min_quota": int(min_quota),
        "target_max_weight_ratio": float(max_weight_ratio),
        "target_min_ess": float(min_expected_ess),
        "min_achievable_weight_ratio_continuous": round(min_ratio_cont, 2),
        "min_achievable_weight_ratio_integer": round(min_ratio_int, 2),
        "feasible_any_allocation": bool(feasible_ratio),
        "min_budget_required_for_target_ratio": int(math.ceil(min_budget_exact)),
        "neyman_weight_ratio_all_strata": round(ney_ratio_all, 2),
        "neyman_expected_ess": round(ney_ess, 2),
        "feasible_neyman_all_constraints": bool(feasible_ney_all),
        "min_ratio_allocation": int_alloc,
        "neyman_allocation": n_ney,
    }


def compute_imperfect_detection_upper_bound(
    n_sources: int,
    k_detected: int,
    failure_area_fractions: list[float],
    samples_per_source: list[int | None],
    *,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Quantify the gap between observed source-level failure detection and true source failure rate
    when only `m` pixels per source are audited (instead of dense full-image inspection).

    If a failing source has failure area fraction `f` inside the audited domain and `m` independent
    pixels are drawn uniformly, per-source detection sensitivity is:
        p_det = 1 - (1 - f)^m   (for finite m), or 1.0 for dense full-image inspection (m is None).
    Observing `k_detected` failures in `n_sources` gives Clopper-Pearson upper bound U_obs on
    (p_true * p_det), hence the implied upper bound on true failure prevalence is:
        U_true = min(1.0, U_obs / p_det).
    """
    u_obs = clopper_pearson_upper_95(k_detected, n_sources) if abs(alpha - 0.05) < 1e-9 else float(
        stats.beta.ppf(1.0 - alpha, k_detected + 1, n_sources - k_detected) if k_detected < n_sources else 1.0
    )
    rows: list[dict[str, Any]] = []
    for m in samples_per_source:
        for f in failure_area_fractions:
            if m is None:
                p_det = 1.0
                mode_lbl = "dense_full_image"
            else:
                p_det = 1.0 - ((1.0 - float(f)) ** int(m))
                mode_lbl = f"point_sample_m={int(m)}"
            u_true = min(1.0, u_obs / p_det) if p_det > 1e-12 else 1.0
            rows.append({
                "n_sources": int(n_sources),
                "k_detected": int(k_detected),
                "audit_mode": mode_lbl,
                "samples_per_source": "FULL_IMAGE" if m is None else int(m),
                "failure_area_fraction_pct": round(float(f) * 100.0, 3),
                "per_source_detection_prob_pct": round(p_det * 100.0, 2),
                "observed_cp95_upper_pct": round(u_obs * 100.0, 2),
                "implied_true_rate_upper_pct": round(u_true * 100.0, 2),
                "inflation_factor": round(u_true / max(u_obs, 1e-12), 2),
            })
    return rows


def simulate_power_and_sample_size(
    sample_sizes: list[int],
    *,
    design_specs: list[dict[str, Any]],
    n_mc: int = 4000,
    seed: int = R11_10_SEED,
) -> list[dict[str, Any]]:
    """Monte Carlo power & precision simulator with EXPLICIT separation of empirical vs assumed parameters.

    Each entry in `design_specs` specifies:
      - `name`: endpoint/design name
      - `true_delta_pp`, `threshold_pp`, `per_source_sd_pp`, `design_effect`, `prevalence`, `mode`
      - `parameter_provenance` (optional, default 'unspecified'): 'empirical_val160' | 'mixed_empirical_assumed' | 'assumed_hypothetical'
      - `sd_source`, `deff_source`, `prevalence_source` (optional metadata strings)
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for sp in design_specs:
        deff = float(sp["design_effect"])
        prev = float(sp["prevalence"])
        sd_src = float(sp["per_source_sd_pp"])
        true_d = float(sp["true_delta_pp"])
        thr = float(sp["threshold_pp"])
        prov = str(sp.get("parameter_provenance", "assumed_hypothetical"))
        for n in sample_sizes:
            n_pos_src = max(2.0, n * prev)
            eff_n = max(1.5, n_pos_src / deff)
            se = sd_src / math.sqrt(eff_n)
            df = max(1.0, eff_n - 1.0)
            est = rng.normal(loc=true_d, scale=se, size=n_mc)
            sim_se = se * np.sqrt(rng.chisquare(df, size=n_mc) / df)
            t_crit = float(stats.t.ppf(0.975, df=df))
            ci_lo = est - t_crit * sim_se
            power = float(np.mean(ci_lo >= thr))
            half_width_med = float(np.median(t_crit * sim_se))
            cp_zero_upper = clopper_pearson_upper_95(0, n)
            rows.append({
                "endpoint_design": sp["name"],
                "parameter_provenance": prov,
                "sd_source": str(sp.get("sd_source", prov)),
                "deff_source": str(sp.get("deff_source", prov)),
                "prevalence_source": str(sp.get("prevalence_source", prov)),
                "n_sources": n,
                "expected_pos_sources": round(n_pos_src, 1),
                "per_source_sd_pp": round(sd_src, 2),
                "prevalence": round(prev, 3),
                "design_effect_deff": round(deff, 2),
                "expected_source_ess": round(eff_n, 2),
                "true_delta_pp": true_d,
                "threshold_pp": thr,
                "se_pp": round(se, 2),
                "median_ci95_half_width_pp": round(half_width_med, 2),
                "power_ci95_pass": round(power, 4),
                "zero_failure_cp95_upper_pct": round(cp_zero_upper * 100.0, 2),
            })
    return rows


# ---------------------------------------------------------------------------
# 4. Human Annotation Export Schema Validator (Strict AI vs Human Separation)
# ---------------------------------------------------------------------------


def parse_strict_bool(value: Any, *, allow_blank: bool = True) -> bool:
    """Strictly parse boolean values from JSON or CSV strings without Python's `bool('false') == True` bug."""
    if isinstance(value, bool):
        return value
    if value is None:
        if allow_blank:
            return False
        raise ValueError("None is not a valid boolean")
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "" and allow_blank:
            return False
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def validate_human_annotation_export(
    records: list[dict[str, Any]],
    valid_labels: set[str] | frozenset[str],
    *,
    expected_keys: set[tuple[str, int]] | None = None,
    expected_review_ids: set[str] | None = None,
    require_all_labeled: bool = False,
) -> dict[str, Any]:
    """Strictly validate exported human-ground-truth JSON/CSV records from the R11.10 gallery.

    Fixes all Round 11.10 bugs:
    1. Strict CSV boolean parsing (`'false'` -> False, never True; rejects malformed booleans).
    2. Never allows `annotation_provenance == 'HUMAN_GROUND_TRUTH'` on unlabeled (`human_label == ''`) rows;
       unlabeled rows MUST carry `'PENDING_HUMAN_GROUND_TRUTH'`.
    3. Enforces uniqueness of `(sample_id, point_index)` and `human_review_id`, plus completeness
       against `expected_keys` / `expected_review_ids` when supplied.
    """
    errors: list[str] = []
    n_labeled = 0
    n_unlabeled = 0
    n_uncertain = 0
    seen_keys: set[tuple[str, int]] = set()
    seen_review_ids: set[str] = set()
    dup_keys: list[tuple[str, int]] = []
    dup_rids: list[str] = []

    for idx, r in enumerate(records):
        sid = str(r.get("sample_id", "")).strip()
        try:
            pti = int(str(r.get("point_index", "")).strip())
        except Exception:
            errors.append(f"row {idx}: invalid point_index {r.get('point_index')!r}")
            pti = -1
        if not sid or pti < 0:
            errors.append(f"row {idx}: missing sample_id/point_index")
        else:
            key = (sid, pti)
            if key in seen_keys:
                dup_keys.append(key)
                errors.append(f"row {idx}: duplicate (sample_id, point_index)={key}")
            seen_keys.add(key)

        rid = str(r.get("human_review_id", "")).strip()
        if rid:
            if rid in seen_review_ids:
                dup_rids.append(rid)
                errors.append(f"row {idx}: duplicate human_review_id={rid}")
            seen_review_ids.add(rid)

        lbl = str(r.get("human_label", "")).strip()
        prov = str(r.get("annotation_provenance", "")).strip()
        try:
            unc = parse_strict_bool(r.get("human_uncertain", False), allow_blank=True)
        except ValueError as exc:
            errors.append(f"row {idx}: {exc}")
            unc = False

        if lbl:
            if prov != "HUMAN_GROUND_TRUTH":
                errors.append(f"row {idx}: labeled row must have provenance HUMAN_GROUND_TRUTH, got {prov!r}")
            if lbl not in valid_labels:
                errors.append(f"row {idx}: invalid label {lbl!r}")
            else:
                n_labeled += 1
        else:
            n_unlabeled += 1
            if prov == "HUMAN_GROUND_TRUTH":
                errors.append(f"row {idx}: unlabeled row must NOT claim HUMAN_GROUND_TRUTH")
            elif prov != "PENDING_HUMAN_GROUND_TRUTH":
                errors.append(f"row {idx}: unlabeled row must have provenance PENDING_HUMAN_GROUND_TRUTH, got {prov!r}")
            if require_all_labeled:
                errors.append(f"row {idx}: missing required human_label")

        if unc:
            n_uncertain += 1

    missing_keys = sorted(expected_keys - seen_keys) if expected_keys is not None else []
    extra_keys = sorted(seen_keys - expected_keys) if expected_keys is not None else []
    for mk in missing_keys:
        errors.append(f"missing expected key {mk}")
    for ek in extra_keys:
        errors.append(f"unexpected extra key {ek}")

    missing_rids = sorted(expected_review_ids - seen_review_ids) if expected_review_ids is not None else []
    extra_rids = sorted(seen_review_ids - expected_review_ids) if expected_review_ids is not None else []
    for mr in missing_rids:
        errors.append(f"missing expected human_review_id {mr}")
    for er in extra_rids:
        errors.append(f"unexpected extra human_review_id {er}")

    return {
        "valid": len(errors) == 0,
        "n_records": len(records),
        "n_labeled": n_labeled,
        "n_unlabeled": n_unlabeled,
        "n_uncertain": n_uncertain,
        "n_duplicate_keys": len(dup_keys),
        "n_duplicate_review_ids": len(dup_rids),
        "n_missing_keys": len(missing_keys),
        "n_extra_keys": len(extra_keys),
        "errors": errors,
    }
