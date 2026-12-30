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


def simulate_allocation_ess_comparison(
    stratum_areas_by_src: list[dict[str, float]],
    stratum_pos_rates: dict[str, float],
    total_points_budget: int = 2400,
) -> dict[str, Any]:
    """Compare R11.8's fixed per-image stratum quota against pooled PPS (area-proportional)
    and Neyman-optimal allocation across the SAME real Val-160 stratum pixel areas.

    Demonstrates mathematically why R11.8 suffered weight explosion and how PPS/Neyman
    restores high ESS and low max/min weight ratios at identical annotation cost.
    """
    n_src = len(stratum_areas_by_src)
    strata = sorted(stratum_pos_rates.keys())
    # Pooled total pixel area per stratum across all images
    A_h = {s: float(sum(r.get(s, 0.0) for r in stratum_areas_by_src)) for s in strata}
    A_tot = sum(A_h.values())

    # 1. R11.8 fixed per-image quotas (approximate expected positive weights per stratum)
    r118_q = {
        "A1_nav_ui_union": 1, "A2_thin_union": 1, "A3_road_marking_union": 3,
        "A4_road_released_union": 2, "A5_unprotected_road": 3,
        "A6_vehicle_person_imm": 2, "A7_nonroad_sky_bld_veg_bg": 3,
    }
    r118_w: list[float] = []
    for r in stratum_areas_by_src:
        for s in strata:
            a = r.get(s, 0.0)
            q = r118_q.get(s, 1)
            if a > 0 and q > 0:
                p_s = stratum_pos_rates[s]
                w = a / float(q)
                # Expected number of positive hits proportional to q * p_s
                r118_w.extend([w] * max(0, int(round(q * p_s * 10))))

    # 2. Pooled PPS (equal pixel weight across the entire population: n_h ∝ A_h)
    n_pps = {s: max(1, int(round(total_points_budget * A_h[s] / max(A_tot, 1.0)))) for s in strata}
    w_pps_by_s = {s: A_h[s] / float(n_pps[s]) for s in strata}

    # 3. Neyman allocation for rare-feature recall (n_h ∝ A_h * sqrt(p_h * (1 - p_h)), with floor 20/stratum)
    ney_score = {s: A_h[s] * math.sqrt(max(stratum_pos_rates[s] * (1.0 - stratum_pos_rates[s]), 1e-4)) for s in strata}
    ney_tot = sum(ney_score.values())
    n_ney = {s: max(20, int(round(total_points_budget * ney_score[s] / max(ney_tot, 1e-9)))) for s in strata}
    # Rescale to exact budget
    scale = float(total_points_budget) / float(sum(n_ney.values()))
    n_ney = {s: max(10, int(round(v * scale))) for s, v in n_ney.items()}
    w_ney_by_s = {s: A_h[s] / float(n_ney[s]) for s in strata}

    def _expected_ess(n_alloc: dict[str, int], w_map: dict[str, float]) -> dict[str, float]:
        # Expected positive count E[m_h] = n_h * p_h, each with constant weight w_h
        sum_w = sum(n_alloc[s] * stratum_pos_rates[s] * w_map[s] for s in strata)
        sum_w2 = sum(n_alloc[s] * stratum_pos_rates[s] * (w_map[s] ** 2) for s in strata)
        tot_pos = sum(n_alloc[s] * stratum_pos_rates[s] for s in strata)
        ws_pos = [w_map[s] for s in strata if stratum_pos_rates[s] > 0 and n_alloc[s] > 0]
        return {
            "expected_pos_pts": round(tot_pos, 1),
            "expected_ess": round((sum_w ** 2) / max(sum_w2, 1e-12), 2),
            "w_max_over_min": round(max(ws_pos) / max(min(ws_pos), 1e-12), 2) if ws_pos else 0.0,
        }

    # For R11.8 empirical expected ESS over per-image stratum weights
    r118_sw = 0.0
    r118_sw2 = 0.0
    r118_pos = 0.0
    r118_ws = []
    for r in stratum_areas_by_src:
        for s in strata:
            a = r.get(s, 0.0)
            q = r118_q.get(s, 1)
            if a > 0 and q > 0 and stratum_pos_rates[s] > 0:
                w = a / float(q)
                ep = q * stratum_pos_rates[s]
                r118_pos += ep
                r118_sw += ep * w
                r118_sw2 += ep * (w ** 2)
                r118_ws.append(w)

    return {
        "n_sources": n_src,
        "budget_pts": total_points_budget,
        "r11_8_fixed_per_image": {
            "expected_pos_pts": round(r118_pos, 1),
            "expected_ess": round((r118_sw ** 2) / max(r118_sw2, 1e-12), 2),
            "w_max_over_min": round(max(r118_ws) / max(min(r118_ws), 1e-12), 2) if r118_ws else 0.0,
        },
        "pooled_pps": {**_expected_ess(n_pps, w_pps_by_s), "allocation": n_pps},
        "pooled_neyman": {**_expected_ess(n_ney, w_ney_by_s), "allocation": n_ney},
    }


def simulate_power_and_sample_size(
    sample_sizes: list[int],
    *,
    design_specs: list[dict[str, Any]],
    n_mc: int = 4000,
    seed: int = R11_10_SEED,
) -> list[dict[str, Any]]:
    """Monte Carlo power & precision simulator for targeted validation protocol design.

    Each entry in `design_specs` specifies:
      - `name`: endpoint/design name
      - `true_delta_pp`: assumed true effect (e.g., 0.0 pp for non-inferiority, +10.0 pp for thin)
      - `threshold_pp`: pass threshold (e.g., -3.0 pp for NI lower CI bound, +5.0 pp for thin)
      - `per_source_sd_pp`: empirical source-level SD of paired delta (pp)
      - `design_effect`: Kish design effect (DEFF = n / ESS >= 1.0; 1.0 for dense mask annotation!)
      - `prevalence`: fraction of sources containing >=1 positive feature of this class
      - `mode`: 'non_inferiority' (CI_lo >= threshold) or 'superiority' (CI_lo >= threshold)
    """
    rng = np.random.default_rng(seed)
    z95 = 1.959963984540054
    rows: list[dict[str, Any]] = []

    for sp in design_specs:
        deff = float(sp["design_effect"])
        prev = float(sp["prevalence"])
        sd_src = float(sp["per_source_sd_pp"])
        true_d = float(sp["true_delta_pp"])
        thr = float(sp["threshold_pp"])
        for n in sample_sizes:
            n_pos_src = max(2.0, n * prev)
            eff_n = max(1.5, n_pos_src / deff)
            se = sd_src / math.sqrt(eff_n)
            # Simulate sample means and empirical SEs (chi-square variance uncertainty for small eff_n!)
            df = max(1.0, eff_n - 1.0)
            est = rng.normal(loc=true_d, scale=se, size=n_mc)
            sim_se = se * np.sqrt(rng.chisquare(df, size=n_mc) / df)
            t_crit = float(stats.t.ppf(0.975, df=df))
            ci_lo = est - t_crit * sim_se
            ci_hi = est + t_crit * sim_se
            power = float(np.mean(ci_lo >= thr))
            half_width_med = float(np.median(t_crit * sim_se))
            cp_zero_upper = clopper_pearson_upper_95(0, n)
            rows.append({
                "endpoint_design": sp["name"],
                "n_sources": n,
                "expected_pos_sources": round(n_pos_src, 1),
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


def validate_human_annotation_export(records: list[dict[str, Any]], valid_labels: set[str] | frozenset[str]) -> dict[str, Any]:
    """Validate exported human-ground-truth JSON/CSV records from the R11.10 gallery."""
    errors: list[str] = []
    n_labeled = 0
    n_uncertain = 0
    for idx, r in enumerate(records):
        if str(r.get("annotation_provenance", "")) != "HUMAN_GROUND_TRUTH":
            errors.append(f"row {idx}: invalid provenance {r.get('annotation_provenance')}")
        lbl = str(r.get("human_label", "")).strip()
        unc = bool(r.get("human_uncertain", False))
        if lbl:
            if lbl not in valid_labels:
                errors.append(f"row {idx}: invalid label {lbl}")
            else:
                n_labeled += 1
        if unc:
            n_uncertain += 1
    return {
        "valid": len(errors) == 0,
        "n_records": len(records),
        "n_labeled": n_labeled,
        "n_uncertain": n_uncertain,
        "errors": errors,
    }
