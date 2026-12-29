"""Post-Blind-Annotation Statistical & Safety Aggregator for Round 11.8.

Reads raw UIT outputs (`per-slot-metrics.csv`, `blinded-audit-points.csv`, `xai-diagnostics/*`,
etc.) plus strictly blinded visual annotations (`blinded-audit-annotations.csv`,
`blinded-double-annotations.csv`, `component-audit-annotations.csv`, `scene-ground-truth.csv`)
and generates ALL Section 21 summary tables and `artifact-manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geocera.experimental.round11_0 import holm_bonferroni
from geocera.experimental.round11_2 import paired_source_comparison
from geocera.experimental.round11_6 import compute_cohens_kappa
from geocera.experimental.round11_8 import (
    R11_8_ALL_VARIANTS,
    R11_8_MANDATORY_VARIANTS,
    clopper_pearson_upper_95,
    compute_ht_ess_and_loso,
    country_clustered_paired_bootstrap,
    load_round11_8_config,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _flt(v: Any, default: float = float("nan")) -> float:
    try:
        s = str(v).strip()
        if s == "" or s.lower() == "nan":
            return default
        return float(s)
    except Exception:
        return default


def _finite(vals: list[float]) -> np.ndarray:
    return np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)


def _summary_stats(vals: list[float]) -> dict[str, Any]:
    arr = _finite(vals)
    if arr.size == 0:
        return {"n": 0, "mean": "", "std": "", "median": "", "iqr": "", "p05": "", "p95": ""}
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
        "median": round(float(np.median(arr)), 6),
        "iqr": round(float(q75 - q25), 6),
        "p05": round(float(np.percentile(arr, 5)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
    }


def _macro_country_mean(rows: list[dict[str, str]], key: str) -> float | str:
    by_c: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _flt(r.get(key))
        if math.isfinite(v):
            by_c[r["country"]].append(v)
    if not by_c:
        return ""
    return round(float(np.mean([float(np.mean(vs)) for vs in by_c.values()])), 6)


def _score_audit_scope(
    pts: list[dict[str, Any]],
    variants: tuple[str, ...],
    pos_set: set[str],
    neg_set: set[str],
    crit_set: set[str],
    scope_name: str,
    weighted: bool,
    layer: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for v in variants:
        if layer == "raw_marking":
            if v == "B_original":
                pred_key = "I0_mark"
            else:
                pred_key = f"{v}_mark"
            pos_vals = frozenset({"True", "true", "1", "TRUE"})
        elif layer == "stage1_combined":
            if v == "B_original":
                pred_key = "I0_prot"
            else:
                pred_key = f"{v}_prot"
            pos_vals = frozenset({"True", "true", "1", "TRUE"})
        else:
            pred_key = f"{v}_cap"
            pos_vals = frozenset({"KEEP"})

        ht = compute_ht_ess_and_loso(pts, pred_key, pos_set, neg_set, pos_vals, weighted=weighted)

        # Track critical transitions vs I0 (strictly separating direct vs indirect and K->L vs K->R vs L->R!)
        dir_c = ind_c = k2l = k2r = l2r = rec_k = 0.0
        for p in pts:
            if str(p.get("fine_label", "")) not in crit_set:
                continue
            w = float(p["point_pixel_weight"]) if (weighted and str(p.get("point_pixel_weight", "")) != "") else 1.0
            c0 = str(p["I0_cap"]).upper()
            cv = str(p[f"{v}_cap"]).upper()
            p0 = str(p["I0_prot"]).lower() == "true"
            pv = str(p.get(f"{v}_prot", p["I0_prot"])).lower() == "true"
            if c0 == "KEEP" and cv == "LIGHT":
                k2l += w
            elif c0 == "KEEP" and cv == "INPAINT":
                k2r += w
            elif c0 == "LIGHT" and cv == "INPAINT":
                l2r += w
            elif c0 in ("LIGHT", "INPAINT") and cv == "KEEP":
                rec_k += w
            if p0 and (not pv):
                dir_c += w
            elif (c0 == "KEEP" and cv in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and cv == "INPAINT"):
                ind_c += w

        rows.append({
            "scope": scope_name,
            "layer": layer,
            "weighting": "ht_ratio_estimator" if weighted else "unweighted",
            "variant": v,
            "n_total_pts": len(pts),
            **ht,
            "crit_direct_rel": round(dir_c, 2),
            "crit_indirect_rel": round(ind_c, 2),
            "crit_K_to_L": round(k2l, 2),
            "crit_K_to_R": round(k2r, 2),
            "crit_L_to_R": round(l2r, 2),
            "crit_recovered_to_K": round(rec_k, 2),
        })
    return rows


def run_audit_aggregation(rdir: Path, cfg_path: Path, r117_dir: Path) -> dict[str, Any]:
    cfg = load_round11_8_config(cfg_path)
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    sem_cov = _read_csv(rdir / "semantic-coverage.csv")
    frag_rows = _read_csv(rdir / "road-fragmentation.csv")
    scene_rows = _read_csv(rdir / "scene-eligibility.csv")
    rt_rows = _read_csv(rdir / "runtime-profile.csv")
    blind_pts = _read_csv(rdir / "blinded-audit-points.csv")
    ann_rows = _read_csv(rdir / "blinded-audit-annotations.csv")
    dbl_meta = _read_csv(rdir / "blinded-double-meta.csv")
    dbl_ann = _read_csv(rdir / "blinded-double-annotations.csv")
    comp_meta = _read_csv(rdir / "component-audit-meta.csv")
    comp_ann = _read_csv(rdir / "component-audit-annotations.csv")
    scene_gt = _read_csv(rdir / "scene-ground-truth.csv")

    assert per_slot, f"Missing {rdir / 'per-slot-metrics.csv'}"

    # Identify eligible vs ineligible slots under I6 S3
    i6_elig_sids = {r["sample_id"] for r in per_slot if r["variant"] == "I6" and r["eligibility_status"] == "eligible"}
    i6_noninelig_sids = {r["sample_id"] for r in per_slot if r["variant"] == "I6" and r["eligibility_status"] != "ineligible"}
    all_sids = sorted({r["sample_id"] for r in per_slot if r["variant"] == "I6"})

    # 1. Per-variant summary (All_160, S3_Eligible_Only, S3_NonIneligible)
    key_metrics = [
        "E_full_frac", "E_u0_frac", "E_u_union_frac", "K_u0_frac", "L_u0_frac", "R_u0_frac",
        "road_editable_frac", "sidewalk_editable_frac", "sky_editable_frac",
        "road_keep_cc", "cc_per_mp_road", "cc_per_mp_image",
        "boundary_len_per_1k_editable", "largest_editable_cc_frac", "marking_dilated_px",
    ]
    pv_rows: list[dict[str, Any]] = []
    for scope_name, sid_set in (
        ("All_160", set(all_sids)),
        ("S3_Eligible_Only", i6_elig_sids),
        ("S3_NonIneligible", i6_noninelig_sids),
    ):
        for v in R11_8_ALL_VARIANTS:
            sub = [r for r in per_slot if r["variant"] == v and r["sample_id"] in sid_set]
            row: dict[str, Any] = {"scope": scope_name, "variant": v, "n_sources": len(sub)}
            for mk in key_metrics:
                st = _summary_stats([_flt(r.get(mk)) for r in sub])
                row[f"{mk}_mean"] = st["mean"]
                row[f"{mk}_std"] = st["std"]
                row[f"{mk}_median"] = st["median"]
                row[f"{mk}_iqr"] = st["iqr"]
                row[f"{mk}_macro_country"] = _macro_country_mean(sub, mk)
            pv_rows.append(row)
    _write_csv(rdir / "per-variant-summary.csv", pv_rows)

    # 2. Per-country, per-group, per-condition summaries
    pc_rows: list[dict[str, Any]] = []
    countries = sorted({r["country"] for r in per_slot})
    for c in countries:
        for v in R11_8_ALL_VARIANTS:
            sub = [r for r in per_slot if r["country"] == c and r["variant"] == v]
            pc_rows.append({
                "country": c, "group": sub[0]["group"] if sub else "", "variant": v, "n_sources": len(sub),
                "E_u0_mean": _summary_stats([_flt(r["E_u0_frac"]) for r in sub])["mean"],
                "E_u_union_mean": _summary_stats([_flt(r["E_u_union_frac"]) for r in sub])["mean"],
                "road_editable_mean": _summary_stats([_flt(r["road_editable_frac"]) for r in sub])["mean"],
                "cc_per_mp_road_mean": _summary_stats([_flt(r["cc_per_mp_road"]) for r in sub])["mean"],
                "road_keep_cc_mean": _summary_stats([_flt(r["road_keep_cc"]) for r in sub])["mean"],
            })
    _write_csv(rdir / "per-country-summary.csv", pc_rows)

    pg_rows: list[dict[str, Any]] = []
    for grp in ("Head", "Medium", "Tail"):
        for v in R11_8_ALL_VARIANTS:
            sub = [r for r in per_slot if r["group"] == grp and r["variant"] == v]
            if not sub:
                continue
            pg_rows.append({
                "group": grp, "variant": v, "n_sources": len(sub),
                "n_countries": len({r["country"] for r in sub}),
                "E_u0_mean": _summary_stats([_flt(r["E_u0_frac"]) for r in sub])["mean"],
                "E_u0_macro_country": _macro_country_mean(sub, "E_u0_frac"),
                "E_u_union_mean": _summary_stats([_flt(r["E_u_union_frac"]) for r in sub])["mean"],
                "road_editable_mean": _summary_stats([_flt(r["road_editable_frac"]) for r in sub])["mean"],
                "cc_per_mp_road_mean": _summary_stats([_flt(r["cc_per_mp_road"]) for r in sub])["mean"],
                "road_keep_cc_mean": _summary_stats([_flt(r["road_keep_cc"]) for r in sub])["mean"],
            })
    _write_csv(rdir / "per-group-summary.csv", pg_rows)

    pcond_rows: list[dict[str, Any]] = []
    for cond in ("A", "B", "C", "D"):
        for v in R11_8_ALL_VARIANTS:
            sub = [r for r in per_slot if r["condition"] == cond and r["variant"] == v]
            pcond_rows.append({
                "condition": cond, "variant": v, "n_sources": len(sub),
                "E_u0_mean": _summary_stats([_flt(r["E_u0_frac"]) for r in sub])["mean"],
                "L_u0_mean": _summary_stats([_flt(r["L_u0_frac"]) for r in sub])["mean"],
                "R_u0_mean": _summary_stats([_flt(r["R_u0_frac"]) for r in sub])["mean"],
                "E_u_union_mean": _summary_stats([_flt(r["E_u_union_frac"]) for r in sub])["mean"],
                "road_editable_mean": _summary_stats([_flt(r["road_editable_frac"]) for r in sub])["mean"],
                "sky_editable_mean": _summary_stats([_flt(r["sky_editable_frac"]) for r in sub])["mean"],
                "cc_per_mp_road_mean": _summary_stats([_flt(r["cc_per_mp_road"]) for r in sub])["mean"],
            })
    _write_csv(rdir / "per-condition-summary.csv", pcond_rows)

    # 3. Paired Statistical Comparisons (Source-clustered + Country-clustered bootstrap + Holm-Bonferroni!)
    by_v_sid: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in per_slot:
        by_v_sid[r["variant"]][r["sample_id"]] = r

    stat_cfg = cfg["statistical_testing"]
    n_boot = int(stat_cfg["bootstrap_resamples"])
    n_perm = int(stat_cfg["permutation_resamples"])
    seed = int(stat_cfg["seed"])

    pair_rows: list[dict[str, Any]] = []
    test_metrics = [
        "E_u0_frac", "E_u_union_frac", "E_full_frac", "road_editable_frac",
        "sky_editable_frac", "road_keep_cc", "cc_per_mp_road",
        "boundary_len_per_1k_editable", "largest_editable_cc_frac", "marking_dilated_px",
    ]
    for scope_name, sid_list in (("All_160", all_sids), ("S3_Eligible_Only", sorted(i6_elig_sids))):
        for fam, pairs in stat_cfg["holm_families"].items():
            for mk in test_metrics:
                fam_rows: list[dict[str, Any]] = []
                for p_str in pairs:
                    va, vb = [x.strip() for x in p_str.split(" - ")]
                    vals_a, vals_b, c_list = [], [], []
                    for sid in sid_list:
                        ra, rb = by_v_sid[va].get(sid), by_v_sid[vb].get(sid)
                        if not ra or not rb:
                            continue
                        fa, fb = _flt(ra.get(mk)), _flt(rb.get(mk))
                        if math.isfinite(fa) and math.isfinite(fb):
                            vals_a.append(fa)
                            vals_b.append(fb)
                            c_list.append(ra["country"])
                    if len(vals_a) < 5:
                        continue
                    arr_a = np.asarray(vals_a, dtype=np.float64)
                    arr_b = np.asarray(vals_b, dtype=np.float64)
                    res = paired_source_comparison(arr_a, arr_b, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=seed)
                    clo, chi = country_clustered_paired_bootstrap(arr_a - arr_b, c_list, n_boot=n_boot, seed=seed)
                    fam_rows.append({
                        "scope": scope_name, "family": fam, "comparison": p_str, "metric": mk,
                        **res,
                        "country_cluster_ci95_lo": round(clo, 6) if math.isfinite(clo) else "",
                        "country_cluster_ci95_hi": round(chi, 6) if math.isfinite(chi) else "",
                    })
                if fam_rows:
                    adj = holm_bonferroni([float(r["p_perm"]) for r in fam_rows])
                    for r, pa in zip(fam_rows, adj, strict=True):
                        r["p_perm_holm"] = pa
                    pair_rows.extend(fam_rows)
    _write_csv(rdir / "paired-comparisons.csv", pair_rows)

    # 4. Generalization Gap (Dev-40 Round 11.7 vs Val-160 Round 11.8 on matched paired deltas!)
    dev_slot = _read_csv(r117_dir / "per-slot-metrics.csv")
    dev_by_v: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in dev_slot:
        dev_by_v[r["variant"]][r["sample_id"]] = r
    dev_sids = sorted(dev_by_v.get("I0", {}).keys())

    gap_rows: list[dict[str, Any]] = []
    gap_metrics = [
        ("E_u0_frac", "E_u0_frac"),
        ("road_editable_frac", "road_editable_frac"),
        ("road_keep_cc", "road_keep_cc"),
        ("cc_density_per_mp_road", "cc_per_mp_road"),
        ("boundary_len_per_1k_editable", "boundary_len_per_1k_editable"),
        ("marking_dilated_px", "marking_dilated_px"),
    ]
    for p_str in ("I6 - I0", "I6 - I1", "I1 - I0"):
        va, vb = [x.strip() for x in p_str.split(" - ")]
        for dev_k, val_k in gap_metrics:
            da, db = [], []
            for s in dev_sids:
                fa, fb = _flt(dev_by_v[va].get(s, {}).get(dev_k)), _flt(dev_by_v[vb].get(s, {}).get(dev_k))
                if math.isfinite(fa) and math.isfinite(fb):
                    da.append(fa); db.append(fb)
            va_l, vb_l = [], []
            for s in all_sids:
                fa, fb = _flt(by_v_sid[va].get(s, {}).get(val_k)), _flt(by_v_sid[vb].get(s, {}).get(val_k))
                if math.isfinite(fa) and math.isfinite(fb):
                    va_l.append(fa); vb_l.append(fb)
            if len(da) >= 5 and len(va_l) >= 5:
                d_res = paired_source_comparison(np.asarray(da), np.asarray(db), bootstrap_resamples=n_boot, permutation_resamples=1000, seed=seed)
                v_res = paired_source_comparison(np.asarray(va_l), np.asarray(vb_l), bootstrap_resamples=n_boot, permutation_resamples=1000, seed=seed)
                d_mean = float(d_res["delta_mean"])
                v_mean = float(v_res["delta_mean"])
                gap_rows.append({
                    "comparison": p_str, "metric": val_k,
                    "dev40_n": len(da), "dev40_mean_delta": round(d_mean, 6),
                    "dev40_ci95_lo": d_res["ci95_low"], "dev40_ci95_hi": d_res["ci95_high"],
                    "val160_n": len(va_l), "val160_mean_delta": round(v_mean, 6),
                    "val160_ci95_lo": v_res["ci95_low"], "val160_ci95_hi": v_res["ci95_high"],
                    "val_minus_dev_gap": round(v_mean - d_mean, 6),
                    "retention_ratio": round(v_mean / d_mean, 4) if abs(d_mean) > 1e-9 else "",
                    "direction_consistent": (d_mean * v_mean > 0) or (abs(d_mean) < 1e-6 and abs(v_mean) < 1e-6),
                })
    _write_csv(rdir / "generalization-gap.csv", gap_rows)

    # 5. Independent Blinded Visual Audit Aggregation (3,200 points + 640 double + 480 components!)
    au_cfg = cfg["independent_blinded_audit"]
    pos_mk = set(au_cfg["positive_marking_labels"])
    neg_bg = set(au_cfg["negative_background_labels"])
    pos_thin = set(au_cfg["positive_thin_labels"])
    pos_text = set(au_cfg["positive_text_labels"])
    pos_veh = set(au_cfg["positive_vehicle_person_labels"])
    pos_ui = set(au_cfg["positive_ui_labels"])
    crit_all = set(au_cfg["critical_geo_labels"])

    blind_sum_rows: list[dict[str, Any]] = []
    targ_rows: list[dict[str, Any]] = []
    text_rows: list[dict[str, Any]] = []
    veh_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []
    ind_rows: list[dict[str, Any]] = []
    crit_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    agree_rows: list[dict[str, Any]] = []

    if ann_rows:
        ann_map = {(r["sample_id"], int(r["point_index"])): r for r in ann_rows}
        joined: list[dict[str, Any]] = []
        for p in blind_pts:
            k = (p["sample_id"], int(p["point_index"]))
            if k in ann_map:
                joined.append({**p, **ann_map[k]})

        set_a = [p for p in joined if p["audit_set"] == "probability_stratified"]
        set_b = [p for p in joined if p["audit_set"] == "targeted_failure"]

        # Main Road Marking & Critical Geographic Audit Tables (NEVER mix Set B into HT!)
        for layer in ("raw_marking", "stage1_combined", "final_keep"):
            blind_sum_rows.extend(_score_audit_scope(set_a, R11_8_MANDATORY_VARIANTS, pos_mk, neg_bg, crit_all, "SetA_Probability_Markings", False, layer))
            blind_sum_rows.extend(_score_audit_scope(set_a, R11_8_MANDATORY_VARIANTS, pos_mk, neg_bg, crit_all, "SetA_Probability_Markings", True, layer))
            blind_sum_rows.extend(_score_audit_scope(set_b, R11_8_MANDATORY_VARIANTS, pos_mk, neg_bg, crit_all, "SetB_Targeted_Markings", False, layer))
            blind_sum_rows.extend(_score_audit_scope(joined, R11_8_MANDATORY_VARIANTS, pos_mk, neg_bg, crit_all, "Combined_Unweighted_Markings", False, layer))

        # Thin, UI, Text, Vehicle/Person dedicated scopes
        for scope_lbl, pset in (
            ("Overhead_Thin", pos_thin),
            ("Nav_UI", pos_ui),
            ("Physical_Text", pos_text),
            ("Vehicle_Person", pos_veh),
            ("All_Critical_Geo", crit_all),
        ):
            blind_sum_rows.extend(_score_audit_scope(set_a, R11_8_MANDATORY_VARIANTS, pset, neg_bg, crit_all, f"SetA_{scope_lbl}", True, "final_keep"))
            blind_sum_rows.extend(_score_audit_scope(joined, R11_8_MANDATORY_VARIANTS, pset, neg_bg, crit_all, f"Combined_Unweighted_{scope_lbl}", False, "final_keep"))

        # Per-category breakdown across B_original / I0 / I1 / I6 (targeted-audit-summary.csv)
        cats = sorted({p["fine_label"] for p in joined})
        for cat in cats:
            sub_c = [p for p in joined if p["fine_label"] == cat]
            n_c = len(sub_c)
            rec: dict[str, Any] = {"fine_label": cat, "n_pts": n_c, "is_critical": cat in crit_all}
            for v in R11_8_MANDATORY_VARIANTS:
                nk = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "KEEP")
                nl = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "LIGHT")
                nr = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "INPAINT")
                rec[f"{v}_keep_rate"] = round(nk / max(n_c, 1), 5)
                rec[f"{v}_light_rate"] = round(nl / max(n_c, 1), 5)
                rec[f"{v}_inpaint_rate"] = round(nr / max(n_c, 1), 5)
            targ_rows.append(rec)

        # Physical Text Audit (OCR OFF) & Vehicle/Person Audit
        for p in joined:
            lbl = str(p["fine_label"])
            if lbl in pos_text:
                text_rows.append({
                    "sample_id": p["sample_id"], "point_index": p["point_index"], "audit_set": p["audit_set"],
                    "x": p["x"], "y": p["y"], "fine_label": lbl,
                    "B_original_cap": p["B_original_cap"], "I0_cap": p["I0_cap"], "I1_cap": p["I1_cap"], "I6_cap": p["I6_cap"],
                    "I6_keeps_text": str(p["I6_cap"]).upper() == "KEEP",
                    "I6_exposes_to_inpaint": str(p["I6_cap"]).upper() == "INPAINT",
                })
            if lbl in pos_veh:
                veh_rows.append({
                    "sample_id": p["sample_id"], "point_index": p["point_index"], "audit_set": p["audit_set"],
                    "x": p["x"], "y": p["y"], "fine_label": lbl,
                    "B_original_cap": p["B_original_cap"], "I0_cap": p["I0_cap"], "I1_cap": p["I1_cap"], "I6_cap": p["I6_cap"],
                    "in_P_immutable": p["in_P_immutable"],
                    "I6_keeps_veh": str(p["I6_cap"]).upper() == "KEEP",
                })

            # Direct release, indirect release, and confirmed critical regressions (I6 vs I0)
            c0, c6 = str(p["I0_cap"]).upper(), str(p["I6_cap"]).upper()
            p0, p6 = str(p["I0_prot"]).lower() == "true", str(p["I6_prot"]).lower() == "true"
            if p0 and (not p6):
                dir_rows.append({
                    "sample_id": p["sample_id"], "point_index": p["point_index"], "audit_set": p["audit_set"],
                    "x": p["x"], "y": p["y"], "fine_label": lbl, "is_critical": lbl in crit_all,
                    "I0_cap": c0, "I1_cap": p["I1_cap"], "I6_cap": c6,
                })
            elif (c0 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and c6 == "INPAINT"):
                ind_rows.append({
                    "sample_id": p["sample_id"], "point_index": p["point_index"], "audit_set": p["audit_set"],
                    "x": p["x"], "y": p["y"], "fine_label": lbl, "is_critical": lbl in crit_all,
                    "I0_cap": c0, "I1_cap": p["I1_cap"], "I6_cap": c6,
                })
            if lbl in crit_all and ((c0 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and c6 == "INPAINT")):
                crit_rows.append({
                    "sample_id": p["sample_id"], "point_index": p["point_index"], "audit_set": p["audit_set"],
                    "x": p["x"], "y": p["y"], "fine_label": lbl,
                    "B_original_cap": p["B_original_cap"], "I0_cap": c0, "I1_cap": p["I1_cap"], "I6_cap": c6,
                    "transition": f"{c0}_to_{c6}",
                    "mechanism": "direct_stage1_release" if (p0 and not p6) else "indirect_stage2_xai_flip",
                    "severity": "HIGH_INPAINT" if c6 == "INPAINT" else "MODERATE_LIGHT",
                })

        # Sampling weight diagnostics (Set A)
        by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in set_a:
            by_st[p["stratum"]].append(p)
        for st_name, spts in sorted(by_st.items()):
            ws = np.asarray([float(p["point_pixel_weight"]) for p in spts], dtype=np.float64)
            ess = float((ws.sum() ** 2) / max(float((ws ** 2).sum()), 1e-12))
            by_src_w: dict[str, float] = defaultdict(float)
            for p in spts:
                by_src_w[p["sample_id"]] += float(p["point_pixel_weight"])
            top_s, top_w = max(by_src_w.items(), key=lambda kv: kv[1])
            weight_rows.append({
                "stratum": st_name, "n_pts": len(spts), "n_sources": len(by_src_w),
                "ess": round(ess, 2), "ess_ratio": round(ess / max(len(spts), 1), 4),
                "weight_min": round(float(ws.min()), 2), "weight_median": round(float(np.median(ws)), 2),
                "weight_max": round(float(ws.max()), 2),
                "top1_source": top_s, "top1_weight_share": round(top_w / max(float(ws.sum()), 1e-12), 5),
            })

        # Pass-1 vs Independent Pass-2 Agreement (640 shuffled points!)
        if dbl_ann and dbl_meta:
            d_meta_map = {r["pass2_id"]: r for r in dbl_meta}
            p1_fine, p2_fine, p1_coarse, p2_coarse = [], [], [], []
            for r2 in dbl_ann:
                pid = r2["pass2_id"]
                if pid not in d_meta_map:
                    continue
                dm = d_meta_map[pid]
                k = (dm["sample_id"], int(dm["point_index"]))
                if k not in ann_map:
                    continue
                f1 = str(ann_map[k]["fine_label"])
                f2 = str(r2["fine_label"])
                p1_fine.append(f1)
                p2_fine.append(f2)
                p1_coarse.append("CRITICAL_GEO" if f1 in crit_all else ("AMBIGUOUS" if f1 == "AMBIGUOUS" else "BACKGROUND"))
                p2_coarse.append("CRITICAL_GEO" if f2 in crit_all else ("AMBIGUOUS" if f2 == "AMBIGUOUS" else "BACKGROUND"))
            if p1_fine:
                kf = compute_cohens_kappa(p1_fine, p2_fine)
                kc = compute_cohens_kappa(p1_coarse, p2_coarse)
                agree_rows.append({
                    "n_double_annotated": len(p1_fine),
                    "fine_exact_agreement": round(sum(a == b for a, b in zip(p1_fine, p2_fine)) / len(p1_fine), 5),
                    "fine_cohens_kappa": round(float(kf["kappa"]), 5),
                    "coarse_agreement": round(sum(a == b for a, b in zip(p1_coarse, p2_coarse)) / len(p1_coarse), 5),
                    "coarse_cohens_kappa": round(float(kc["kappa"]), 5),
                    "n_coarse_disagreements": sum(a != b for a, b in zip(p1_coarse, p2_coarse)),
                })

    _write_csv(rdir / "blinded-audit-summary.csv", blind_sum_rows)
    _write_csv(rdir / "targeted-audit-summary.csv", targ_rows)
    _write_csv(rdir / "physical-text-audit.csv", text_rows)
    _write_csv(rdir / "vehicle-person-audit.csv", veh_rows)
    _write_csv(rdir / "direct-release-audit.csv", dir_rows)
    _write_csv(rdir / "indirect-release-audit.csv", ind_rows)
    _write_csv(rdir / "critical-regressions.csv", crit_rows)
    _write_csv(rdir / "sampling-weight-analysis.csv", weight_rows)
    _write_csv(rdir / "annotation-agreement.csv", agree_rows)

    # 6. Component-level audit summary (480 components!)
    comp_out_rows: list[dict[str, Any]] = []
    if comp_meta and comp_ann:
        cm_map = {r["blind_comp_id"]: r for r in comp_meta}
        by_orig: dict[str, Counter[str]] = defaultdict(Counter)
        for ca in comp_ann:
            cid = ca["blind_comp_id"]
            if cid in cm_map:
                by_orig[cm_map[cid]["origin_kind"]][ca["component_label"]] += 1
        for orig, cnts in sorted(by_orig.items()):
            tot = sum(cnts.values())
            rec = {"origin_kind": orig, "n_components": tot}
            for k, v in sorted(cnts.items()):
                rec[f"cnt_{k}"] = v
                rec[f"frac_{k}"] = round(v / max(tot, 1), 5)
            comp_out_rows.append(rec)
    _write_csv(rdir / "component-level-audit.csv", comp_out_rows)

    # 7. Scene Eligibility S3 vs 160-image Visual Ground Truth
    sc_sum_rows: list[dict[str, Any]] = []
    if scene_gt and scene_rows:
        gt_map = {r["sample_id"]: r["true_scene_category"] for r in scene_gt}
        req_rows = [r for r in scene_rows if str(r.get("is_requested_cond", "")).lower() == "true"]
        cm_s3: Counter[tuple[str, str]] = Counter()
        for r in req_rows:
            gt = gt_map.get(r["sample_id"], "UNKNOWN")
            cm_s3[(gt, r["S3_scene"])] += 1
        for (gt, pred), n in sorted(cm_s3.items()):
            sc_sum_rows.append({"true_scene_category": gt, "S3_predicted_scene": pred, "count": n})
    _write_csv(rdir / "scene-eligibility-summary.csv", sc_sum_rows)

    # 8. XAI Stability Summary across all 3 pairs + controlled replay
    xdir = rdir / "xai-diagnostics"
    x_corr = _read_csv(xdir / "region-correspondence.csv")
    x_delta = _read_csv(xdir / "score-deltas.csv")
    x_cross = _read_csv(xdir / "threshold-crossings.csv")
    x_hs = _read_csv(xdir / "high-sensitivity-regions.csv")
    x_tiny = _read_csv(xdir / "tiny-region-merges.csv")
    x_ltau = _read_csv(xdir / "low-control-quantile.csv")
    x_neg = _read_csv(xdir / "negative-importance.csv")
    x_conf = _read_csv(xdir / "confuser-quality.csv")
    x_rep = _read_csv(xdir / "controlled-replay.csv")

    x_sum_rows: list[dict[str, Any]] = []
    for pname in ("I0_to_I1", "I1_to_I6", "I0_to_I6"):
        sc_p = [r for r in x_corr if r["pair"] == pname]
        sd_p = [r for r in x_delta if r["pair"] == pname]
        sx_p = [r for r in x_cross if r["pair"] == pname]
        sh_p = [r for r in x_hs if r["pair"] == pname]
        st_p = [r for r in x_tiny if r["pair"] == pname]
        sl_p = [r for r in x_ltau if r["pair"] == pname]
        sn_p = [r for r in x_neg if r["pair"] == pname]
        dus = [abs(_flt(r["delta_u"])) for r in sd_p if math.isfinite(_flt(r["delta_u"]))]
        x_sum_rows.append({
            "pair": pname,
            "n_regions_total": len(sc_p),
            "n_identical": sum(1 for r in sc_p if r["merge_split_status"] == "identical"),
            "n_geometry_changed": len(sd_p),
            "n_threshold_crossings": len(sx_p),
            "n_sources_with_crossing": len({r["sample_id"] for r in sx_p}),
            "crossing_pixels_total": sum(int(r["pixels_affected"]) for r in sx_p),
            "n_high_sensitivity": len(sh_p),
            "n_tiny_region_merges": len(st_p),
            "n_low_tau_lt_0005": len(sl_p),
            "n_negative_raw_I": len(sn_p),
            "abs_delta_u_median": round(float(np.median(dus)), 5) if dus else "",
            "abs_delta_u_p95": round(float(np.percentile(dus, 95)), 5) if dus else "",
            "n_ctrl_changed_in_crossings": sum(1 for r in sx_p if str(r.get("control_realization_changed", "")).lower() == "true"),
        })
    _write_csv(rdir / "xai-stability-summary.csv", x_sum_rows)

    # 9. Failure Cases Register
    fail_rows: list[dict[str, Any]] = []
    for cr in crit_rows:
        fail_rows.append({
            "sample_id": cr["sample_id"], "category": f"CRITICAL_POINT_{cr['severity']}",
            "detail": f"pt#{cr['point_index']} {cr['fine_label']} {cr['transition']} ({cr['mechanism']})",
        })
    for sid in all_sids:
        r0, r6 = by_v_sid["I0"][sid], by_v_sid["I6"][sid]
        e0, e6 = _flt(r0["E_u0_frac"]), _flt(r6["E_u0_frac"])
        if math.isfinite(e0) and math.isfinite(e6) and (e6 - e0) < -0.05:
            fail_rows.append({
                "sample_id": sid, "category": "LARGE_EDITABLE_DROP_GT_5PP",
                "detail": f"E_u0 {e0*100:.2f}% -> {e6*100:.2f}% ({(e6-e0)*100:+.2f} pp)",
            })
    _write_csv(rdir / "failure-cases.csv", fail_rows)

    # 10. Artifact Manifest (SHA-256 inventory of all primary Round 11.8 files!)
    manifest_files: list[dict[str, Any]] = []
    for p in sorted(rdir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(rdir).as_posix()
        if rel == "artifact-manifest.json" or rel.startswith(("viz/", "audit/", "boards/", "crops/")):
            continue
        manifest_files.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
    n_boards = len(list((rdir / "boards").rglob("*.jpg"))) if (rdir / "boards").is_dir() else 0
    n_crops = len(list((rdir / "crops").rglob("*.jpg"))) if (rdir / "crops").is_dir() else 0
    n_figs = len(list((rdir / "figures").rglob("*.png"))) if (rdir / "figures").is_dir() else 0
    manifest = {
        "schema_version": 1,
        "experiment_id": cfg["experiment_id"],
        "n_validation_sources": len(all_sids),
        "n_s3_eligible_sources": len(i6_elig_sids),
        "n_blind_annotations": len(ann_rows),
        "n_double_annotations": len(dbl_ann),
        "n_component_annotations": len(comp_ann),
        "n_confirmed_critical_regressions": len(crit_rows),
        "n_confirmed_critical_inpaint_regressions": sum(1 for r in crit_rows if r["severity"] == "HIGH_INPAINT"),
        "clopper_pearson_upper95_inpaint_160": round(
            clopper_pearson_upper_95(
                len({r["sample_id"] for r in crit_rows if r["severity"] == "HIGH_INPAINT"}),
                len(all_sids),
            ),
            6,
        ),
        "n_boards": n_boards,
        "n_crops": n_crops,
        "n_figures": n_figs,
        "tracked_files": manifest_files,
    }
    (rdir / "artifact-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[r11.8 audit] DONE! slots={len(all_sids)}, eligible={len(i6_elig_sids)}, blind_ann={len(ann_rows)}, dbl={len(dbl_ann)}, crit_reg={len(crit_rows)}", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "round11_8_validation.json")
    p.add_argument("--r11-7-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-7")
    args = p.parse_args()
    run_audit_aggregation(args.report_dir, args.config, args.r11_7_dir)


if __name__ == "__main__":
    main()
