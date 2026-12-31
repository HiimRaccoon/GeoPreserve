"""Phase 5 Generation Refinement Round 11.10 — Annotation Completion, Sensitivity,
Retrospective Methodology Diagnostics, Power Simulation & Human Annotation Gallery Builder.

Strictly read-only on Round 11.8 and Round 11.9 historical artifacts.
Outputs everything exclusively into `reports/phase5-refinement-round11-10/`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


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


def _save_native_crop_png(im: np.ndarray, px: int, py: int, sz: int, out_path: Path) -> tuple[int, int, int]:
    """Save EXACT lossless native-resolution crop (NO crosshair baked in!) and return center RGB."""
    h, w = im.shape[:2]
    half = sz // 2
    pad = np.full((sz, sz, 3), 18, dtype=np.uint8)
    x0, y0 = px - half, py - half
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + sz), min(h, y0 + sz)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = im[sy0:sy1, sx0:sx1]
    Image.fromarray(pad).save(out_path, format="PNG")
    r, g, b = [int(v) for v in im[min(max(py, 0), h - 1), min(max(px, 0), w - 1)]]
    return r, g, b


def _save_overview_jpg(im: np.ndarray, px: int, py: int, out_path: Path) -> None:
    """Save full panorama overview (768x331) with crisp non-occluding location box."""
    h, w = im.shape[:2]
    tw, th = 768, max(1, int(round(768 * h / w)))
    ov = Image.fromarray(im).resize((tw, th), Image.Resampling.LANCZOS)
    sx, sy = tw / float(w), th / float(h)
    cx, cy = int(round(px * sx)), int(round(py * sy))
    dr = ImageDraw.Draw(ov)
    rad = 22
    dr.rectangle([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 60, 60), width=3)
    dr.rectangle([cx - 5, cy - 5, cx + 5, cy + 5], outline=(255, 235, 0), width=2)
    ov.save(out_path, quality=86)


def _save_klr_strip(r118_dir: Path, sid: str, px: int, py: int, caps: dict[str, str], out_path: Path) -> None:
    strip = Image.new("RGB", (624, 174), (14, 18, 26))
    dr = ImageDraw.Draw(strip)
    for idx_v, v in enumerate(("B_original", "I0", "I1", "I6")):
        im = np.asarray(Image.open(r118_dir / "viz" / sid / f"{v}_klr.jpg").convert("RGB"))
        h, w = im.shape[:2]
        sz = 180
        half = sz // 2
        pad = np.full((sz, sz, 3), 20, dtype=np.uint8)
        x0, y0 = px - half, py - half
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + sz), min(h, y0 + sz)
        if sx1 > sx0 and sy1 > sy0:
            pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = im[sy0:sy1, sx0:sx1]
        cim = Image.fromarray(pad).resize((148, 148), Image.Resampling.LANCZOS)
        dc = ImageDraw.Draw(cim)
        m = 74
        dc.line([(m - 14, m), (m - 4, m)], fill=(255, 235, 0), width=2)
        dc.line([(m + 4, m), (m + 14, m)], fill=(255, 235, 0), width=2)
        dc.line([(m, m - 14), (m, m - 4)], fill=(255, 235, 0), width=2)
        dc.line([(m, m + 4), (m, m + 14)], fill=(255, 235, 0), width=2)
        dr.text((6 + idx_v * 155, 4), f"{v}: {caps[v]}", fill=(255, 235, 130))
        strip.paste(cim, (6 + idx_v * 155, 22))
    strip.save(out_path, quality=85)


def run_round11_10(r118_dir: Path, r119_dir: Path, out_dir: Path, *, skip_figures: bool = False) -> dict[str, Any]:
    from scipy import ndimage
    from geocera.experimental.round11_9 import (
        CRITICAL_GEO_LABELS,
        NEG_BACKGROUND_LABELS,
        POS_MARKING_LABELS,
        POS_NAV_UI_LABELS,
        POS_OTHER_PROTECTED_LABELS,
        POS_OTHER_UI_LABELS,
        POS_TEXT_LABELS,
        POS_THIN_LABELS,
        POS_VEHICLE_PERSON_LABELS,
        R11_9_BOOTSTRAPS,
        R11_9_SEED,
        SEMANTIC_AUDIT_GROUPS,
        compute_group_recall_and_uncertainty,
        semantic_group_of_label,
    )
    from geocera.experimental.round11_10 import (
        R11_10_SEED,
        compute_group_sensitivity_bounds,
        compute_lopo_and_weight_diagnostics,
        simulate_allocation_ess_comparison,
        simulate_power_and_sample_size,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    crop_h_dir = out_dir / "crops" / "human"
    fig_dir.mkdir(parents=True, exist_ok=True)
    crop_h_dir.mkdir(parents=True, exist_ok=True)

    # Load read-only R11.8 + R11.9 tables
    pts_raw = _read_csv(r118_dir / "blinded-audit-points.csv")
    ann1_raw = _read_csv(r118_dir / "blinded-audit-annotations.csv")
    dbl_meta = _read_csv(r118_dir / "blinded-double-meta.csv")
    dbl_ann = _read_csv(r118_dir / "blinded-double-annotations.csv")
    per_slot = _read_csv(r118_dir / "per-slot-metrics.csv")
    adj_119 = _read_csv(r119_dir / "adjudication-annotations.csv")
    pool_raw = _read_csv(r118_dir / "eligible-source-pool.csv")
    locked_160 = _read_csv(r118_dir / "locked-160-sources.csv")
    reserve_24 = [json.loads(ln) for ln in (r118_dir / "reserve-24-sources.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    a1_map = {(r["sample_id"], int(r["point_index"])): r for r in ann1_raw}
    dm_map = {r["pass2_id"]: r for r in dbl_meta}
    p2_map = {(dm_map[r["pass2_id"]]["sample_id"], int(dm_map[r["pass2_id"]]["point_index"])): r for r in dbl_ann}
    adj_map = {(r["sample_id"], int(r["point_index"])): r for r in adj_119}

    all_sids = sorted({r["sample_id"] for r in per_slot if r["variant"] == "I6"})
    country_by_sid = {r["sample_id"]: r["country"] for r in per_slot if r["variant"] == "I6"}
    cond_by_sid = {r["sample_id"]: r["condition"] for r in per_slot if r["variant"] == "I6"}
    group_by_sid = {r["sample_id"]: r["group"] for r in per_slot if r["variant"] == "I6"}

    joined: list[dict[str, Any]] = []
    for p in pts_raw:
        k = (p["sample_id"], int(p["point_index"]))
        a1 = a1_map[k]
        ad = adj_map.get(k)
        p2 = p2_map.get(k)
        eval_lbl = ad["adjudicated_label"] if ad else a1["fine_label"]
        joined.append({
            **p,
            "pass1_label": a1["fine_label"],
            "pass2_label": p2["fine_label"] if p2 else "",
            "adj_label": ad["adjudicated_label"] if ad else "",
            "adj_status": ad["adjudication_status"] if ad else "NOT_IN_R119_ADJ",
            "alpha_label": ad["alpha_label"] if ad else "",
            "beta_label": ad["beta_label"] if ad else "",
            "eval_label": eval_lbl,
            "country": country_by_sid.get(p["sample_id"], ""),
            "condition": cond_by_sid.get(p["sample_id"], ""),
            "group": group_by_sid.get(p["sample_id"], ""),
        })

    by_key = {(p["sample_id"], int(p["point_index"])): p for p in joined}
    set_a = [p for p in joined if p["audit_set"] == "probability_stratified"]

    # -----------------------------------------------------------------------
    # 1. Annotation Completeness Audit across ALL 3,200 points
    # -----------------------------------------------------------------------
    r119_amb_20 = {k for k, r in adj_map.items() if r["needs_human_review"] == "True"}
    r118_p1_amb_8 = {
        (p["sample_id"], int(p["point_index"]))
        for p in joined
        if p["pass1_label"] == "AMBIGUOUS" and (p["sample_id"], int(p["point_index"])) not in adj_map
    }
    unresolved_28 = r119_amb_20 | r118_p1_amb_8
    r118_p2_amb_14 = {
        k for k, r2 in p2_map.items()
        if r2["fine_label"] == "AMBIGUOUS" and k not in adj_map and k not in unresolved_28
    }
    assert len(r119_amb_20) == 20 and len(r118_p1_amb_8) == 8 and len(unresolved_28) == 28

    completeness_rows: list[dict[str, Any]] = []
    for k in sorted(unresolved_28 | r118_p2_amb_14):
        p = by_key[k]
        src_bucket = (
            "R11_9_AMBIGUOUS_HUMAN_REVIEW_20" if k in r119_amb_20
            else ("R11_8_PASS1_AMBIGUOUS_MISSED_8" if k in r118_p1_amb_8 else "R11_8_PASS2_AMBIGUOUS_P1_BG_14")
        )
        completeness_rows.append({
            "sample_id": p["sample_id"],
            "point_index": int(p["point_index"]),
            "blind_point_id": p["blind_point_id"],
            "country": p["country"],
            "condition": p["condition"],
            "audit_set": p["audit_set"],
            "stratum": p["stratum"],
            "x": int(p["x"]),
            "y": int(p["y"]),
            "point_pixel_weight": p["point_pixel_weight"],
            "ambiguity_source": src_bucket,
            "in_core_28_unresolved": k in unresolved_28,
            "pass1_label": p["pass1_label"],
            "pass2_label": p["pass2_label"],
            "r11_9_adj_status": p["adj_status"],
            "alpha_label": p["alpha_label"],
            "beta_label": p["beta_label"],
            "B_original_cap": p["B_original_cap"],
            "I0_cap": p["I0_cap"],
            "I1_cap": p["I1_cap"],
            "I6_cap": p["I6_cap"],
            "diff_B_vs_I6": p["B_original_cap"] != p["I6_cap"],
            "diff_I0_vs_I6": p["I0_cap"] != p["I6_cap"],
        })
    completeness_rows.sort(key=lambda r: (0 if r["in_core_28_unresolved"] else 1, -_flt(r["point_pixel_weight"], 0.0)))
    _write_csv(out_dir / "annotation-completeness-audit.csv", completeness_rows)

    # -----------------------------------------------------------------------
    # 2. Statistical Sensitivity: Best/Worst Bounds, LOPO, LOSO, Weight Stats
    # -----------------------------------------------------------------------
    TARGET_GROUPS = ["marking", "thin", "physical_text", "vehicle_person", "navigation_ui", "all_critical"]
    # Build plausible-group map for each of the 28 unresolved points
    plausible_by_grp: dict[str, set[tuple[str, int]]] = {g: set() for g in TARGET_GROUPS}
    stratum_to_plausible = {
        "A1_nav_ui_union": {"navigation_ui", "all_critical"},
        "A2_thin_union": {"thin", "all_critical"},
        "A3_road_marking_union": {"marking", "navigation_ui", "all_critical"},
        "A4_road_released_union": {"marking", "navigation_ui", "vehicle_person", "all_critical"},
        "A5_unprotected_road": {"marking", "vehicle_person", "all_critical"},
        "A6_vehicle_person_imm": {"vehicle_person", "physical_text", "all_critical"},
        "A7_nonroad_sky_bld_veg_bg": {"thin", "physical_text", "vehicle_person", "all_critical"},
    }
    for k in unresolved_28:
        p = by_key[k]
        votes = {p["pass1_label"], p["pass2_label"], p["alpha_label"], p["beta_label"]}
        for g in TARGET_GROUPS:
            gset = SEMANTIC_AUDIT_GROUPS[g]
            if any(v in gset for v in votes):
                plausible_by_grp[g].add(k)
        # If Pass-1 was AMBIGUOUS and never adjudicated (the 8 missed points), allow stratum-compatible groups
        if k in r118_p1_amb_8:
            for g in stratum_to_plausible.get(p["stratum"], {"all_critical"}):
                plausible_by_grp[g].add(k)
        plausible_by_grp["all_critical"].add(k)

    sens_rows: list[dict[str, Any]] = []
    top_infl_rows: list[dict[str, Any]] = []
    high_influence_keys: dict[tuple[str, int], set[str]] = defaultdict(set)

    for gname in TARGET_GROUPS:
        gset = SEMANTIC_AUDIT_GROUPS[gname]
        for scope_lbl, p_sub, w_flag in (
            ("SetA_HT_Weighted", set_a, True),
            ("SetA_Unweighted", set_a, False),
            ("Combined_3200_Unweighted", joined, False),
        ):
            for va, vb in (("I6", "I0"), ("I6", "B_original"), ("I6", "I1")):
                st = compute_group_recall_and_uncertainty(
                    p_sub, va, vb, gset,
                    label_key="eval_label", weighted=w_flag,
                    n_boot=R11_9_BOOTSTRAPS, seed=R11_10_SEED,
                    country_by_sid=country_by_sid, all_source_ids=all_sids,
                )
                lopo = compute_lopo_and_weight_diagnostics(
                    p_sub, va, vb, gset, label_key="eval_label", weighted=w_flag,
                )
                b_plaus = compute_group_sensitivity_bounds(
                    p_sub, va, vb, gset, unresolved_28,
                    label_key="eval_label", weighted=w_flag,
                    restrict_unresolved_to_plausible=True,
                    plausible_unresolved_keys=plausible_by_grp[gname],
                )
                b_all28 = compute_group_sensitivity_bounds(
                    p_sub, va, vb, gset, unresolved_28,
                    label_key="eval_label", weighted=w_flag,
                    restrict_unresolved_to_plausible=False,
                )
                ws = lopo["weight_stats"]

                def _pp(x: Any) -> float | str:
                    f = _flt(x)
                    return round(f * 100.0, 2) if math.isfinite(f) else ""

                sens_rows.append({
                    "semantic_group": gname,
                    "scope": scope_lbl,
                    "comparison": f"{va} - {vb}",
                    "n_pos_pts": st["n_pos_pts"],
                    "n_pos_sources": st["n_pos_sources"],
                    "recall_a_pct": _pp(st["recall_a"]),
                    "recall_b_pct": _pp(st["recall_b"]),
                    "base_delta_pp": _pp(st["delta_a_minus_b"]),
                    "src_ci95_lo_pp": _pp(st["src_boot_ci95_lo"]),
                    "src_ci95_hi_pp": _pp(st["src_boot_ci95_hi"]),
                    "country_ci95_lo_pp": _pp(st["country_boot_ci95_lo"]),
                    "country_ci95_hi_pp": _pp(st["country_boot_ci95_hi"]),
                    "n_plausible_unres_28": b_plaus["n_unresolved_considered"],
                    "plausible_worst_delta_pp": _pp(b_plaus["worst_case_delta"]),
                    "plausible_best_delta_pp": _pp(b_plaus["best_case_delta"]),
                    "plausible_bound_width_pp": _pp(b_plaus["bound_width"]),
                    "all28_worst_delta_pp": _pp(b_all28["worst_case_delta"]),
                    "all28_best_delta_pp": _pp(b_all28["best_case_delta"]),
                    "lopo_min_pp": _pp(ws.get("lopo_min", "")),
                    "lopo_max_pp": _pp(ws.get("lopo_max", "")),
                    "loso_min_pp": _pp(ws.get("loso_min", "")),
                    "loso_max_pp": _pp(ws.get("loso_max", "")),
                    "point_ess": ws.get("point_ess", ""),
                    "source_ess": ws.get("source_ess", ""),
                    "w_median": ws.get("w_median", ""),
                    "w_max": ws.get("w_max", ""),
                    "w_max_over_median": ws.get("w_max_over_median", ""),
                    "weight_gini": ws.get("weight_gini", ""),
                    "top1_src_share_pct": _pp(ws.get("top1_src_share", "")),
                    "top5_src_share_pct": _pp(ws.get("top5_src_share", "")),
                    "top10_src_share_pct": _pp(ws.get("top10_src_share", "")),
                    "worst_case_drivers": b_plaus["worst_case_drivers"],
                    "best_case_drivers": b_plaus["best_case_drivers"],
                })

                if scope_lbl == "SetA_HT_Weighted" and (va, vb) in (("I6", "I0"), ("I6", "B_original")):
                    for rank_i, lr in enumerate(lopo["lopo_rows"][:12], start=1):
                        top_infl_rows.append({
                            "semantic_group": gname,
                            "comparison": f"{va} - {vb}",
                            "rank": rank_i,
                            **lr,
                            "lopo_influence_pp": round(float(lr["lopo_influence"]) * 100.0, 2),
                            "abs_lopo_influence_pp": round(float(lr["abs_lopo_influence"]) * 100.0, 2),
                            "delta_without_point_pp": round(float(lr["delta_without_point"]) * 100.0, 2),
                        })
                        if rank_i <= 6 and float(lr["abs_lopo_influence"]) >= 0.005:
                            high_influence_keys[(lr["sample_id"], int(lr["point_index"]))].add(
                                f"high_lopo_{gname}_{va}_vs_{vb}"
                            )

    _write_csv(out_dir / "statistical-sensitivity.csv", sens_rows)
    _write_csv(out_dir / "top-influential-points.csv", top_infl_rows)

    # -----------------------------------------------------------------------
    # 3. Confirmed vs Unresolved vs Label-Overturned Regressions Register
    # -----------------------------------------------------------------------
    reg_cls_rows: list[dict[str, Any]] = []
    for p in joined:
        k = (p["sample_id"], int(p["point_index"]))
        l1, l2, la = p["pass1_label"], p["pass2_label"], p["eval_label"]
        ever_crit_or_amb = (
            (l1 in CRITICAL_GEO_LABELS)
            or (l2 in CRITICAL_GEO_LABELS)
            or (la in CRITICAL_GEO_LABELS)
            or (k in unresolved_28)
        )
        if not ever_crit_or_amb:
            continue
        cb, c0, c1, c6 = p["B_original_cap"], p["I0_cap"], p["I1_cap"], p["I6_cap"]
        reg_b = (cb == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (cb == "LIGHT" and c6 == "INPAINT")
        reg_0 = (c0 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and c6 == "INPAINT")
        reg_1 = (c1 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c1 == "LIGHT" and c6 == "INPAINT")
        if not (reg_b or reg_0 or reg_1):
            continue
        if la in CRITICAL_GEO_LABELS:
            status_cls = "CONFIRMED_REGRESSION_AI_ADJ"
        elif k in unresolved_28 or la == "AMBIGUOUS":
            status_cls = "UNRESOLVED_REGRESSION_AMBIGUOUS"
        else:
            status_cls = "LABEL_OVERTURNED_BACKGROUND"
        reg_cls_rows.append({
            "sample_id": p["sample_id"],
            "point_index": int(p["point_index"]),
            "country": p["country"],
            "condition": p["condition"],
            "audit_set": p["audit_set"],
            "stratum": p["stratum"],
            "x": int(p["x"]),
            "y": int(p["y"]),
            "point_pixel_weight": p["point_pixel_weight"],
            "regression_status": status_cls,
            "transition_B_to_I6": f"{cb}_to_{c6}",
            "transition_I0_to_I6": f"{c0}_to_{c6}",
            "reg_vs_B_original": reg_b,
            "reg_vs_I0": reg_0,
            "reg_vs_I1": reg_1,
            "severity_I6": "HIGH_INPAINT" if c6 == "INPAINT" else "MODERATE_LIGHT",
            "pass1_label": l1,
            "pass2_label": l2,
            "ai_adjudicated_label": la,
            "annotation_provenance": "AI_DUAL_ADJUDICATION" if k in adj_map else "AI_PASS1_ONLY",
        })
        if reg_b and c6 == "INPAINT":
            high_influence_keys[k].add(f"K2R_{status_cls}")
    reg_cls_rows.sort(key=lambda r: (r["regression_status"], 0 if r["severity_I6"] == "HIGH_INPAINT" else 1, -_flt(r["point_pixel_weight"], 0.0)))
    _write_csv(out_dir / "regression-classification.csv", reg_cls_rows)

    # -----------------------------------------------------------------------
    # 4. Human Review Queue (ALL 28 Unresolved + High-Influence Adjudicated + V-D25#8!)
    # -----------------------------------------------------------------------
    queue_reasons: dict[tuple[str, int], set[str]] = defaultdict(set)
    for k in r119_amb_20:
        queue_reasons[k].add("MANDATORY_R11_9_AMBIGUOUS_20")
    for k in r118_p1_amb_8:
        queue_reasons[k].add("MANDATORY_R11_8_P1_AMBIGUOUS_8")
    # Explicitly ensure Codex-highlighted key points & V-D25#8 (P2 AMBIGUOUS K->L)
    for k_sp, tag_sp in (
        (("V-C33", 6), "CRITICAL_IMPACT_MARKING_VC33"),
        (("V-C38", 14), "CRITICAL_IMPACT_PHYSICAL_TEXT_VC38"),
        (("V-B19", 15), "MANDATORY_HIGH_WEIGHT_VB19"),
        (("V-B25", 15), "CRITICAL_IMPACT_VB25"),
        (("V-D01", 13), "CRITICAL_IMPACT_VD01"),
        (("V-D25", 8), "P2_AMBIGUOUS_K2L_VD25"),
    ):
        queue_reasons[k_sp].add(tag_sp)
    for k, tags in high_influence_keys.items():
        queue_reasons[k].update(tags)

    # Deterministic shuffle for Blind Mode IDs (H001..HNNN) while keeping priority tier metadata
    q_keys = sorted(queue_reasons.keys())
    rng_h = random.Random(11102026)
    rng_h.shuffle(q_keys)

    rgb_cache: dict[str, np.ndarray] = {}
    human_queue: list[dict[str, Any]] = []
    for i, k in enumerate(q_keys, start=1):
        p = by_key[k]
        sid, pti, px, py = p["sample_id"], int(p["point_index"]), int(p["x"]), int(p["y"])
        hid = f"H{i:03d}"
        if sid not in rgb_cache:
            if len(rgb_cache) > 25:
                rgb_cache.clear()
            rgb_cache[sid] = np.asarray(Image.open(r118_dir / "viz" / sid / "orig_X.jpg").convert("RGB"))
        im = rgb_cache[sid]
        r_v, g_v, b_v = _save_native_crop_png(im, px, py, 160, crop_h_dir / f"{hid}_native160.png")
        _save_overview_jpg(im, px, py, crop_h_dir / f"{hid}_overview.jpg")
        _save_klr_strip(
            r118_dir, sid, px, py,
            {"B_original": p["B_original_cap"], "I0": p["I0_cap"], "I1": p["I1_cap"], "I6": p["I6_cap"]},
            crop_h_dir / f"{hid}_klr.jpg",
        )
        priority = (
            "P0_MANDATORY_UNRESOLVED_28" if k in unresolved_28
            else ("P1_HIGH_IMPACT_AI_ADJUDICATED" if k in adj_map else "P2_HIGH_INFLUENCE_OR_P2_AMB")
        )
        human_queue.append({
            "human_review_id": hid,
            "priority_tier": priority,
            "in_unresolved_28": k in unresolved_28,
            "sample_id": sid,
            "point_index": pti,
            "blind_point_id": p["blind_point_id"],
            "country": p["country"],
            "condition": p["condition"],
            "audit_set": p["audit_set"],
            "stratum": p["stratum"],
            "x": px,
            "y": py,
            "rgb_source_note": "orig_X.jpg (JPEG q=88 from R11.8 viz cache; lossless PNG on UIT)",
            "pixel_rgb": f"({r_v},{g_v},{b_v})",
            "pixel_hex": f"#{r_v:02x}{g_v:02x}{b_v:02x}",
            "point_pixel_weight": p["point_pixel_weight"],
            "B_original_cap": p["B_original_cap"],
            "I0_cap": p["I0_cap"],
            "I1_cap": p["I1_cap"],
            "I6_cap": p["I6_cap"],
            "ai_pass1_label": p["pass1_label"],
            "ai_pass2_label": p["pass2_label"],
            "ai_alpha_label": p["alpha_label"],
            "ai_beta_label": p["beta_label"],
            "ai_adjudicated_label": p["eval_label"],
            "ai_adjudication_status": p["adj_status"],
            "selection_reasons": ";".join(sorted(queue_reasons[k])),
            # Strictly blank human ground truth fields (NEVER auto-filled by AI!)
            "human_label": "",
            "human_uncertain": "",
            "human_note": "",
            "annotation_provenance": "PENDING_HUMAN_GROUND_TRUTH",
        })
    # Sort display order: P0 first (still shuffled within P0), then P1, then P2
    human_queue.sort(key=lambda r: (r["priority_tier"], r["human_review_id"]))
    _write_csv(out_dir / "human-review-queue.csv", human_queue)

    # -----------------------------------------------------------------------
    # 5. Retrospective Evaluation Methodology Diagnostics (Val-160 Real Masks)
    # -----------------------------------------------------------------------
    # 5a. Stratum area & weight explosion forensics directly from blinded-audit-points.csv!
    strata_by_src_map: dict[str, dict[str, float]] = defaultdict(dict)
    st_weights: dict[str, list[float]] = defaultdict(list)
    st_pos_mk: dict[str, list[int]] = defaultdict(list)
    st_pos_crit: dict[str, list[int]] = defaultdict(list)
    st_pos_thin: dict[str, list[int]] = defaultdict(list)
    for p in set_a:
        st = p["stratum"]
        a = _flt(p["stratum_area_px"], 0.0)
        w = _flt(p["point_pixel_weight"], 0.0)
        strata_by_src_map[p["sample_id"]][st] = a
        st_weights[st].append(w)
        lbl = p["eval_label"]
        st_pos_mk[st].append(1 if lbl in POS_MARKING_LABELS else 0)
        st_pos_crit[st].append(1 if lbl in CRITICAL_GEO_LABELS else 0)
        st_pos_thin[st].append(1 if lbl in POS_THIN_LABELS else 0)

    stratum_diag_rows: list[dict[str, Any]] = []
    mk_rates, crit_rates, thin_rates = {}, {}, {}
    for st in sorted(st_weights.keys()):
        ws = np.asarray(st_weights[st], dtype=np.float64)
        areas = [strata_by_src_map[s].get(st, 0.0) for s in all_sids]
        mk_r = float(np.mean(st_pos_mk[st]))
        cr_r = float(np.mean(st_pos_crit[st]))
        th_r = float(np.mean(st_pos_thin[st]))
        mk_rates[st], crit_rates[st], thin_rates[st] = mk_r, cr_r, th_r
        stratum_diag_rows.append({
            "stratum": st,
            "n_pts_setA": len(ws),
            "n_sources_present": sum(1 for a in areas if a > 0),
            "total_area_px_160": int(sum(areas)),
            "area_share_pct": round(100.0 * sum(areas) / max(sum(sum(d.values()) for d in strata_by_src_map.values()), 1.0), 3),
            "w_min": round(float(ws.min()), 1),
            "w_median": round(float(np.median(ws)), 1),
            "w_p95": round(float(np.percentile(ws, 95)), 1),
            "w_max": round(float(ws.max()), 1),
            "w_max_over_min": round(float(ws.max()) / max(float(ws.min()), 1e-9), 1),
            "pos_rate_marking_pct": round(mk_r * 100.0, 2),
            "pos_rate_thin_pct": round(th_r * 100.0, 2),
            "pos_rate_all_critical_pct": round(cr_r * 100.0, 2),
        })
    _write_csv(out_dir / "retrospective-stratum-diagnostics.csv", stratum_diag_rows)

    # 5b. Compare R11.8 Fixed vs Pooled PPS vs Pooled Neyman at SAME 2,400-point budget!
    strata_list = [strata_by_src_map[s] for s in all_sids]
    alloc_rows: list[dict[str, Any]] = []
    for target_lbl, rate_map in (("marking", mk_rates), ("thin", thin_rates), ("all_critical", crit_rates)):
        sim = simulate_allocation_ess_comparison(strata_list, rate_map, total_points_budget=2400)
        for design_k in ("r11_8_fixed_per_image", "pooled_pps", "pooled_neyman"):
            alloc_rows.append({
                "target_group": target_lbl,
                "allocation_design": design_k,
                "budget_pts": 2400,
                "expected_pos_pts": sim[design_k]["expected_pos_pts"],
                "expected_ess": sim[design_k]["expected_ess"],
                "w_max_over_min": sim[design_k]["w_max_over_min"],
            })
    _write_csv(out_dir / "retrospective-allocation-comparison.csv", alloc_rows)

    # 5c. Retrospective Mask/Component/Length Feasibility Proxy on Val-160 (NOT GT!)
    feas_rows: list[dict[str, Any]] = []
    for sid in all_sids:
        sv = r118_dir / "viz" / sid
        m_road = np.asarray(Image.open(sv / "mask_road.png")) > 0
        m_sky = np.asarray(Image.open(sv / "mask_sky.png")) > 0
        m_m0 = np.asarray(Image.open(sv / "mask_orig_mark.png")) > 0
        m_m4 = np.asarray(Image.open(sv / "mask_m4_mark.png")) > 0
        m_i6m = np.asarray(Image.open(sv / "mask_final_mark.png")) > 0
        m_th = np.asarray(Image.open(sv / "mask_thin_b0.png")) > 0
        m_ot1 = np.asarray(Image.open(sv / "mask_other_t1.png")) > 0
        m_veh = np.asarray(Image.open(sv / "mask_veh.png")) > 0
        m_fk = np.asarray(Image.open(sv / "mask_final_K.png")) > 0
        m_fl = np.asarray(Image.open(sv / "mask_final_L.png")) > 0
        m_fr = np.asarray(Image.open(sv / "mask_final_R.png")) > 0

        def _bnd(m: np.ndarray) -> int:
            if not m.any():
                return 0
            return int(np.count_nonzero(m[:, 1:] != m[:, :-1]) + np.count_nonzero(m[1:, :] != m[:-1, :]))

        _, n_cc_m0 = ndimage.label(m_m0 & m_road)
        _, n_cc_i6 = ndimage.label(m_i6m & m_road)
        _, n_cc_th = ndimage.label(m_th)
        _, n_cc_ot1 = ndimage.label(m_ot1)
        _, n_cc_veh = ndimage.label(m_veh)

        # Length proxy for thin structures & markings: boundary / 2 (well-defined morphological perimeter/2 proxy)
        m0_in_rd = m_m0 & m_road
        i6_in_rd = m_i6m & m_road
        feas_rows.append({
            "sample_id": sid,
            "road_px": int(m_road.sum()),
            "sky_px": int(m_sky.sum()),
            "m0_mark_in_road_px": int(m0_in_rd.sum()),
            "m0_mark_cc": int(n_cc_m0),
            "m0_mark_bnd_px": _bnd(m0_in_rd),
            "i6_mark_in_road_px": int(i6_in_rd.sum()),
            "i6_mark_cc": int(n_cc_i6),
            "i6_mark_bnd_px": _bnd(i6_in_rd),
            "m0_to_i6_L_leak_px": int((m0_in_rd & m_fl).sum()),
            "m0_to_i6_R_leak_px": int((m0_in_rd & m_fr).sum()),
            "thin_b0_px": int(m_th.sum()),
            "thin_b0_cc": int(n_cc_th),
            "thin_b0_len_proxy_px": round(_bnd(m_th) / 2.0, 1),
            "thin_sky_frac_pct": round(100.0 * float((m_th & m_sky).sum()) / float(max(int(m_sky.sum()), 1)), 4) if m_sky.any() else "",
            "other_t1_cc": int(n_cc_ot1),
            "other_t1_px": int(m_ot1.sum()),
            "other_t1_keep_frac": round(float((m_ot1 & m_fk).sum()) / float(max(int(m_ot1.sum()), 1)), 5) if m_ot1.any() else "",
            "veh_s1_cc": int(n_cc_veh),
            "veh_s1_px": int(m_veh.sum()),
            "veh_s1_inpaint_leak_px": int((m_veh & m_fr).sum()),
            "veh_s1_light_exp_px": int((m_veh & m_fl).sum()),
        })
    _write_csv(out_dir / "retrospective-metric-feasibility.csv", feas_rows)

    # -----------------------------------------------------------------------
    # 6. Power & Sample Size Simulation (Section 4)
    # -----------------------------------------------------------------------
    # Calibrated directly from Val-160 empirical DEFFs & source-level SDs
    design_specs = [
        {"name": "Marking_NI(-3pp)_R11.8_FixedQuota", "true_delta_pp": 0.0, "threshold_pp": -3.0, "per_source_sd_pp": 22.0, "design_effect": 4.00, "prevalence": 0.21, "mode": "non_inferiority"},
        {"name": "Marking_NI(-3pp)_Pooled_PPS_Points", "true_delta_pp": 0.0, "threshold_pp": -3.0, "per_source_sd_pp": 14.0, "design_effect": 1.30, "prevalence": 0.35, "mode": "non_inferiority"},
        {"name": "Marking_NI(-3pp)_Dense_Mask_Subpanel", "true_delta_pp": 0.0, "threshold_pp": -3.0, "per_source_sd_pp": 8.5, "design_effect": 1.00, "prevalence": 0.75, "mode": "non_inferiority"},
        {"name": "Thin_Gain(+5pp)_R11.8_FixedQuota", "true_delta_pp": 12.0, "threshold_pp": 5.0, "per_source_sd_pp": 28.0, "design_effect": 5.60, "prevalence": 0.15, "mode": "superiority"},
        {"name": "Thin_Gain(+5pp)_Dense_Polyline_Subpanel", "true_delta_pp": 12.0, "threshold_pp": 5.0, "per_source_sd_pp": 16.0, "design_effect": 1.00, "prevalence": 0.35, "mode": "superiority"},
        {"name": "AllCritical_NI(-2pp_vs_Borig)_R11.8_Fixed", "true_delta_pp": 0.0, "threshold_pp": -2.0, "per_source_sd_pp": 12.0, "design_effect": 3.20, "prevalence": 0.85, "mode": "non_inferiority"},
        {"name": "AllCritical_NI(-2pp_vs_Borig)_Pooled_PPS", "true_delta_pp": 0.0, "threshold_pp": -2.0, "per_source_sd_pp": 7.5, "design_effect": 1.25, "prevalence": 0.85, "mode": "non_inferiority"},
    ]
    power_rows = simulate_power_and_sample_size(
        [24, 48, 64, 96, 120, 160, 240, 400],
        design_specs=design_specs,
        n_mc=4000,
        seed=R11_10_SEED,
    )
    _write_csv(out_dir / "power-sample-size-simulation.csv", power_rows)

    # Pool availability JSON
    used_160 = {r["source_id"] for r in locked_160}
    res_24_ids = {r["source_id"] for r in reserve_24}
    rem_all = [r for r in pool_raw if r["source_id"] not in used_160]
    pool_summary = {
        "eligible_unseen_pool_r118": len(pool_raw),
        "locked_val_160_now_tainted": len(used_160),
        "reserve_24_count": len(res_24_ids),
        "reserve_24_countries": len({r["country"] for r in reserve_24}),
        "remaining_untouched_total_incl_reserve": len(rem_all),
        "remaining_untouched_excl_reserve": len([r for r in rem_all if r["source_id"] not in res_24_ids]),
        "remaining_medium": sum(1 for r in rem_all if r.get("group") == "Medium"),
        "remaining_tail": sum(1 for r in rem_all if r.get("group") == "Tail"),
        "remaining_unique_countries": len({r["country"] for r in rem_all}),
        "reserve_24_sufficient": False,
        "recommended_fresh_n_sources": 96,
        "recommended_dense_subpanel_n": 48,
    }
    (out_dir / "pool-availability-summary.json").write_text(json.dumps(pool_summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 7. Generate Figures & Interactive Pixel-Level Human Annotation Gallery
    # -----------------------------------------------------------------------
    if not skip_figures:
        _make_figures(fig_dir, sens_rows, top_infl_rows, alloc_rows, power_rows, reg_cls_rows)

    _build_human_gallery(out_dir, human_queue, sens_rows, pool_summary)

    summary = {
        "n_total_audit_points": len(joined),
        "n_r119_ambiguous": len(r119_amb_20),
        "n_r118_p1_ambiguous_missed": len(r118_p1_amb_8),
        "n_unresolved_core_28": len(unresolved_28),
        "n_r118_p2_ambiguous_p1_bg": len(r118_p2_amb_14),
        "n_human_review_queue": len(human_queue),
        "n_confirmed_k2r": sum(1 for r in reg_cls_rows if r["reg_vs_B_original"] and r["severity_I6"] == "HIGH_INPAINT" and r["regression_status"] == "CONFIRMED_REGRESSION_AI_ADJ"),
        "n_unresolved_k2r": sum(1 for r in reg_cls_rows if r["reg_vs_B_original"] and r["severity_I6"] == "HIGH_INPAINT" and r["regression_status"] == "UNRESOLVED_REGRESSION_AMBIGUOUS"),
        "n_overturned_k2r": sum(1 for r in reg_cls_rows if r["reg_vs_B_original"] and r["severity_I6"] == "HIGH_INPAINT" and r["regression_status"] == "LABEL_OVERTURNED_BACKGROUND"),
        "pool_summary": pool_summary,
    }
    (out_dir / "round11-10-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r11.10] DONE!", json.dumps(summary, indent=2), flush=True)
    return summary


def _make_figures(
    fig_dir: Path,
    sens_rows: list[dict[str, Any]],
    top_infl_rows: list[dict[str, Any]],
    alloc_rows: list[dict[str, Any]],
    power_rows: list[dict[str, Any]],
    reg_cls_rows: list[dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Ambiguity Plausible Bounds + 95% CI + LOPO across Semantic Groups (Set A HT)
    grps = ["marking", "thin", "vehicle_person", "navigation_ui", "all_critical"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), sharey=True)
    for ax, comp in ((axes[0], "I6 - I0"), (axes[1], "I6 - B_original")):
        ys = np.arange(len(grps))
        for i, g in enumerate(grps):
            r = next(x for x in sens_rows if x["semantic_group"] == g and x["scope"] == "SetA_HT_Weighted" and x["comparison"] == comp)
            bd = _flt(r["base_delta_pp"])
            ci_lo, ci_hi = _flt(r["src_ci95_lo_pp"]), _flt(r["src_ci95_hi_pp"])
            pw_lo, pw_hi = _flt(r["plausible_worst_delta_pp"]), _flt(r["plausible_best_delta_pp"])
            lp_lo, lp_hi = _flt(r["lopo_min_pp"]), _flt(r["lopo_max_pp"])
            ax.plot([ci_lo, ci_hi], [i - 0.16, i - 0.16], color="#2563eb", lw=2.8, label="95% Source Bootstrap CI" if i == 0 else None)
            ax.plot([pw_lo, pw_hi], [i + 0.04, i + 0.04], color="#dc2626", lw=3.2, label="Exact Plausible Bounds (28 Amb.)" if i == 0 else None)
            ax.plot([lp_lo, lp_hi], [i + 0.22, i + 0.22], color="#475569", lw=1.6, ls="--", label="LOPO Range" if i == 0 else None)
            ax.scatter([bd], [i + 0.04], color="#0f172a", s=50, zorder=5)
            ax.text(max(ci_hi, pw_hi, lp_hi) + 1.2, i, f"{bd:+.1f} [{pw_lo:+.1f}, {pw_hi:+.1f}]", va="center", fontsize=8.0)
        ax.axvline(0.0, color="#0f172a", lw=1.0)
        ax.axvline(-3.0, color="#dc2626", lw=1.1, ls=":")
        ax.set_yticks(ys)
        ax.set_yticklabels([g.replace("_", "\n") for g in grps])
        ax.invert_yaxis()
        ax.set_xlim(-52, 54)
        ax.set_xlabel("Paired Delta Set A HT (pp)")
        ax.set_title(f"{comp} (Set A Probability HT)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=7.6)
    fig.suptitle("Round 11.10 — Exact Best/Worst Ambiguity Bounds, Bootstrap 95% CI & LOPO Sensitivity", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_ambiguity_bounds_and_lopo.png", dpi=160)
    plt.close(fig)

    # Fig 2: Top Most Influential Single Points (LOPO Swing on Set A HT)
    sub_inf = [r for r in top_infl_rows if (r["semantic_group"] == "marking" and r["comparison"] == "I6 - I0") or (r["semantic_group"] == "all_critical" and r["comparison"] == "I6 - B_original")]
    mk_top = [r for r in sub_inf if r["semantic_group"] == "marking"][:8]
    ac_top = [r for r in sub_inf if r["semantic_group"] == "all_critical"][:8]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    for ax, rows, ttl in (
        (ax1, mk_top, "Top-8 LOPO Points: Marking (I6 − I0 HT)"),
        (ax2, ac_top, "Top-8 LOPO Points: All Critical (I6 − B_original HT)"),
    ):
        lbls = [f"{r['sample_id']}#{r['point_index']}\n(w={float(r['weight']):,.0f})" for r in rows]
        vals = [float(r["lopo_influence_pp"]) for r in rows]
        cols = ["#dc2626" if v < 0 else "#16a34a" for v in vals]
        y = np.arange(len(rows))
        ax.barh(y, vals, color=cols, alpha=0.88)
        ax.axvline(0.0, color="#0f172a", lw=1.0)
        for i, v in enumerate(vals):
            ax.text(v + (0.4 if v >= 0 else -0.4), i, f"{v:+.2f} pp", va="center", ha="left" if v >= 0 else "right", fontsize=8.0)
        ax.set_yticks(y); ax.set_yticklabels(lbls, fontsize=8.0); ax.invert_yaxis()
        ax.set_xlabel("Single-Point LOPO Influence (Full − Without Point, pp)")
        ax.set_title(ttl, fontweight="bold")
        mx = max(abs(v) for v in vals) if vals else 5.0
        ax.set_xlim(-mx * 1.35, mx * 1.35)
    fig.suptitle("Round 11.10 — Single-Point Dominance Diagnostics (Unclipped HT Weights)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_top_influential_points.png", dpi=160)
    plt.close(fig)

    # Fig 3: Allocation Redesign — R11.8 Fixed Per-Image vs Pooled PPS vs Pooled Neyman (Same 2,400-pt Budget!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    tgrps = ["marking", "thin", "all_critical"]
    designs = [("r11_8_fixed_per_image", "R11.8 Fixed/Image", "#ef4444"), ("pooled_pps", "Pooled PPS", "#2563eb"), ("pooled_neyman", "Pooled Neyman", "#10b981")]
    x = np.arange(len(tgrps))
    w = 0.25
    for idx_d, (dk, dlbl, col) in enumerate(designs):
        ess_v = [float(next(r for r in alloc_rows if r["target_group"] == g and r["allocation_design"] == dk)["expected_ess"]) for g in tgrps]
        wr_v = [float(next(r for r in alloc_rows if r["target_group"] == g and r["allocation_design"] == dk)["w_max_over_min"]) for g in tgrps]
        ax1.bar(x + (idx_d - 1) * w, ess_v, width=w, label=dlbl, color=col, alpha=0.9)
        ax2.bar(x + (idx_d - 1) * w, wr_v, width=w, label=dlbl, color=col, alpha=0.9)
        for i, v in enumerate(ess_v):
            ax1.text(i + (idx_d - 1) * w, v + 4, f"{v:.0f}", ha="center", fontsize=7.8)
    ax1.set_xticks(x); ax1.set_xticklabels(tgrps)
    ax1.set_ylabel("Expected Positive Effective Sample Size (ESS)")
    ax1.set_title("Expected ESS at Identical 2,400-Point Budget", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax2.set_yscale("log")
    ax2.set_xticks(x); ax2.set_xticklabels(tgrps)
    ax2.set_ylabel("Weight Ratio max(w) / min(w) (log scale)")
    ax2.set_title("HT Weight Explosion Ratio (Lower is Better)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Round 11.10 — Retrospective Allocation Simulation on Real Val-160 Stratum Areas", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_weight_explosion_vs_pps.png", dpi=160)
    plt.close(fig)

    # Fig 4: Power & Sample Size Curves + Clopper-Pearson 0-Failure Upper Bound
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    curves = [
        ("Marking_NI(-3pp)_R11.8_FixedQuota", "Marking NI — R11.8 Fixed", "#ef4444", "--"),
        ("Marking_NI(-3pp)_Pooled_PPS_Points", "Marking NI — Pooled PPS", "#f59e0b", "-."),
        ("Marking_NI(-3pp)_Dense_Mask_Subpanel", "Marking NI — Dense Mask Subpanel", "#10b981", "-"),
        ("Thin_Gain(+5pp)_R11.8_FixedQuota", "Thin (+5pp) — R11.8 Fixed", "#9333ea", "--"),
        ("Thin_Gain(+5pp)_Dense_Polyline_Subpanel", "Thin (+5pp) — Dense Polyline", "#2563eb", "-"),
    ]
    ns = sorted({int(r["n_sources"]) for r in power_rows})
    for ck, clbl, col, ls in curves:
        sub = {int(r["n_sources"]): float(r["power_ci95_pass"]) * 100.0 for r in power_rows if r["endpoint_design"] == ck}
        ax1.plot(ns, [sub[n] for n in ns], marker="o", lw=2.0, color=col, ls=ls, label=clbl)
    ax1.axhline(80.0, color="#0f172a", ls=":", lw=1.3, label="80% Power Target")
    ax1.axvline(24, color="#dc2626", ls=":", lw=1.2)
    ax1.text(28, 12, "Reserve=24\n(Underpowered)", color="#dc2626", fontsize=8)
    ax1.axvline(96, color="#16a34a", ls=":", lw=1.2)
    ax1.text(100, 12, "Proposed\nN=96", color="#16a34a", fontsize=8)
    ax1.set_xlabel("Independent Validation Sources (N)")
    ax1.set_ylabel("Power to Pass 95% CI Criterion (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Statistical Power vs Sample Size (MC=4,000, seed=118042)", fontweight="bold")
    ax1.legend(loc="center right", fontsize=7.6)

    cp_by_n = {int(r["n_sources"]): float(r["zero_failure_cp95_upper_pct"]) for r in power_rows if r["endpoint_design"] == "Marking_NI(-3pp)_Dense_Mask_Subpanel"}
    ax2.plot(ns, [cp_by_n[n] for n in ns], marker="s", lw=2.2, color="#1d4ed8", label="0/N Clopper-Pearson 95% Upper Bound (%)")
    for n_pt in (24, 48, 64, 96, 120, 160):
        ax2.annotate(f"{cp_by_n[n_pt]:.1f}%", (n_pt, cp_by_n[n_pt]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2)
    ax2.axhline(5.0, color="#f59e0b", ls="--", lw=1.2, label="5% Safety Ceiling")
    ax2.axhline(3.1, color="#16a34a", ls="--", lw=1.2, label="~3.1% Ceiling (N=96)")
    ax2.set_xlabel("Independent Validation Sources (N)")
    ax2.set_ylabel("95% Upper Confidence Bound for 0 Failures (%)")
    ax2.set_ylim(0, 14)
    ax2.set_title("Zero-Event Safety Bound vs Sample Size", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0)
    fig.suptitle("Round 11.10 — Sample Size & Power Analysis: Why Reserve-24 Fails and Proposed N=96 / Dense-48", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_power_and_sample_size_curves.png", dpi=160)
    plt.close(fig)

    # Fig 5: Regression Classification (Confirmed vs Unresolved vs Overturned, I6 vs B_original)
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    b_regs = [r for r in reg_cls_rows if str(r["reg_vs_B_original"]).lower() == "true"]
    cats = ["CONFIRMED_REGRESSION_AI_ADJ", "UNRESOLVED_REGRESSION_AMBIGUOUS", "LABEL_OVERTURNED_BACKGROUND"]
    lbls = ["Confirmed\n(AI Dual Adj.)", "Unresolved\n(AMBIGUOUS — Needs Human)", "Label-Overturned\n(Background)"]
    kr_c = [sum(1 for r in b_regs if r["regression_status"] == c and r["severity_I6"] == "HIGH_INPAINT") for c in cats]
    kl_c = [sum(1 for r in b_regs if r["regression_status"] == c and r["severity_I6"] == "MODERATE_LIGHT") for c in cats]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, kr_c, width=0.34, label="KEEP → INPAINT (HIGH_INPAINT)", color="#dc2626")
    ax.bar(x + 0.18, kl_c, width=0.34, label="KEEP → LIGHT (MODERATE_LIGHT)", color="#f59e0b")
    for i, (r_v, l_v) in enumerate(zip(kr_c, kl_c)):
        ax.text(i - 0.18, r_v + 0.25, str(r_v), ha="center", fontweight="bold")
        ax.text(i + 0.18, l_v + 0.25, str(l_v), ha="center", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylim(0, max(kr_c + kl_c) + 3)
    ax.set_ylabel("Audit Points (n)")
    ax.set_title("Round 11.10 — Production Regression Status (I6 vs B_original)", fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_regression_status_breakdown.png", dpi=160)
    plt.close(fig)


def _build_human_gallery(
    out_dir: Path,
    human_queue: list[dict[str, Any]],
    sens_rows: list[dict[str, Any]],
    pool_summary: dict[str, Any],
) -> None:
    css = """
    body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:18px 24px}
    h1,h2{color:#f8fafc;margin:0 0 10px} a{color:#38bdf8;text-decoration:none} a:hover{text-decoration:underline}
    .bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#1e293b;padding:12px;border-radius:10px;margin:12px 0;position:sticky;top:0;z-index:20;border:1px solid #334155}
    select,input,button,textarea{background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:6px 10px;font-size:13px}
    button{cursor:pointer;background:#2563eb;border-color:#3b82f6;font-weight:600}
    button.grn{background:#15803d;border-color:#22c55e} button.amb{background:#b45309;border-color:#f59e0b} button.sec{background:#334155;border-color:#475569}
    .card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:14px;margin-bottom:16px}
    .card.p0{border-left:4px solid #f59e0b} .card.p1{border-left:4px solid #3b82f6} .card.done{border-color:#22c55e}
    .row{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}
    .panel{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:8px}
    .panel h4{margin:0 0 6px;font-size:12px;color:#94a3b8;font-weight:600}
    canvas{display:block;border:1px solid #475569;image-rendering:pixelated;image-rendering:crisp-edges;background:#121212}
    .ovimg{max-width:440px;height:auto;border-radius:4px;border:1px solid #475569;cursor:zoom-in}
    .klrimg{width:100%;max-width:624px;height:auto;border-radius:4px;border:1px solid #475569;margin-top:8px}
    .badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:700;margin-right:4px}
    .b-amb{background:#78350f;color:#fde68a} .b-blu{background:#1e3a8a;color:#bfdbfe} .b-grn{background:#14532d;color:#bbf7d0} .b-red{background:#7f1d1d;color:#fecaca}
    .swatch{display:inline-block;width:14px;height:14px;border:1px solid #fff;vertical-align:middle;margin-right:4px;border-radius:3px}
    .ctrl{margin-top:10px;padding-top:10px;border-top:1px solid #1f2937;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
    .qbtns{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
    .qbtns button{padding:3px 7px;font-size:11px;background:#1e293b;border-color:#475569;font-weight:500}
    .qbtns button.active{background:#16a34a;border-color:#4ade80;color:#fff;font-weight:700}
    .ai-box{margin-top:8px;padding:8px 10px;background:#1e293b;border-radius:6px;font-size:12.5px;line-height:1.5;color:#cbd5e1}
    .modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:99;justify-content:center;align-items:center;padding:20px}
    .modal img{max-width:96vw;max-height:92vh;width:auto;cursor:zoom-out}
    .grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
    """

    labels_list = [
        "TRUE_WHITE_MARKING", "TRUE_YELLOW_MARKING", "TRUE_WIDE_PAINT",
        "TRUE_LOW_SAT_COLORED_PAINT", "TRUE_FADED_MARKING", "TRUE_CURB_PAINT",
        "TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL", "TRUE_OVERHEAD_CABLE_OR_THIN",
        "TRUE_PHYSICAL_TEXT", "TRUE_VEHICLE_OR_PERSON",
        "NAV_UI_ARROW_OR_CHEVRON", "NAV_UI_CROSSHAIR_X_OR_OVAL",
        "OTHER_UI", "OTHER_PROTECTED",
        "ASPHALT", "CONCRETE_OR_CURB", "GRAVEL", "COBBLESTONE",
        "SUNLIGHT", "TREE_SHADOW", "SKY_OR_CLOUD", "BUILDING_EDGE_OR_WALL",
        "VEGETATION_OR_TERRAIN", "INDOOR_OR_COVERED_SURFACE", "AMBIGUOUS",
    ]
    quick_labels = [
        "TRUE_WHITE_MARKING", "TRUE_YELLOW_MARKING", "TRUE_WIDE_PAINT", "TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL",
        "TRUE_VEHICLE_OR_PERSON", "TRUE_OVERHEAD_CABLE_OR_THIN", "TRUE_PHYSICAL_TEXT",
        "NAV_UI_CROSSHAIR_X_OR_OVAL", "OTHER_UI", "OTHER_PROTECTED",
        "ASPHALT", "CONCRETE_OR_CURB", "GRAVEL", "BUILDING_EDGE_OR_WALL", "AMBIGUOUS",
    ]

    q_json = json.dumps(human_queue, ensure_ascii=False)
    lbl_json = json.dumps(labels_list, ensure_ascii=False)
    qlbl_json = json.dumps(quick_labels, ensure_ascii=False)

    gallery_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>GeoCERA R11.10 — Interactive Human Ground-Truth Annotation Gallery ({len(human_queue)} Points)</title>
<style>{css}</style></head><body>
<h1>GeoCERA Round 11.10 — Interactive Human Ground-Truth Annotation Gallery ({len(human_queue)} Points)</h1>
<p><a href="index.html">← Hub R11.10</a> |
Bao gồm <b>đủ 28 điểm bất định bắt buộc</b> (<code>20</code> R11.9 + <code>8</code> R11.8 Pass-1 gồm <code>V-B19#15</code>) + <b>{len(human_queue)-28} điểm AI-adjudicated có ảnh hưởng thống kê lớn</b> (gồm <code>V-C33#6</code>, <code>V-C38#14</code>, toàn bộ <code>K→R</code> và top LOPO).
<b>Blind Mode được BẬT MẶC ĐỊNH</b>: ẩn hoàn toàn <code>sample_id</code>, variant, permission, trọng số và nhãn AI cho tới khi bạn chủ động bật Reveal. Dữ liệu gắn nhãn được lưu cục bộ (<code>localStorage</code>) và xuất JSON/CSV với <code>annotation_provenance="HUMAN_GROUND_TRUTH"</code>.</p>

<div class="bar">
  <label>Nhóm ưu tiên:
    <select id="fTier">
      <option value="P0_MANDATORY_UNRESOLVED_28">28 điểm AMBIGUOUS bắt buộc (P0)</option>
      <option value="ALL">Tất cả ({len(human_queue)} điểm)</option>
      <option value="P1_HIGH_IMPACT_AI_ADJUDICATED">Điểm AI-adj ảnh hưởng lớn (P1)</option>
      <option value="P2_HIGH_INFLUENCE_OR_P2_AMB">Điểm LOPO / P2-Amb (P2)</option>
      <option value="UNLABELED">Chưa gán nhãn người</option>
      <option value="UNCERTAIN">Đánh dấu Uncertain</option>
    </select>
  </label>
  <label>Zoom pixel (Nearest-Neighbor):
    <select id="fZoom">
      <option value="4">4× (vùng 40×40 px)</option>
      <option value="8" selected>8× (vùng 20×20 px)</option>
      <option value="16">16× (vùng 10×10 px)</option>
    </select>
  </label>
  <button id="btnCross" class="sec">Crosshair: BẬT (không che tâm)</button>
  <button id="btnBlind" class="amb">Blind Mode: ĐANG BẬT (Nhấn để Reveal)</button>
  <button id="btnExportJson" class="grn">Export JSON</button>
  <button id="btnExportCsv" class="grn">Export CSV</button>
  <span id="prog" style="font-weight:700;color:#fde68a"></span>
</div>

<div id="list"></div>
<div id="modal" class="modal" onclick="this.style.display='none'"><img id="mimg" src=""></div>

<script>
const QUEUE = {q_json};
const ALL_LABELS = {lbl_json};
const QUICK_LABELS = {qlbl_json};
const STORE_KEY = 'geocera_r11_10_human_annotations_v1';

let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}'); }} catch(e) {{ state = {{}}; }}
let blindMode = true;
let showCrosshair = true;
let zoomFactor = 8;

function saveState() {{
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch(e) {{}}
  updateProgress();
}}
function updateProgress() {{
  const nAll = QUEUE.length;
  const nP0 = QUEUE.filter(r => r.in_unresolved_28).length;
  const doneAll = QUEUE.filter(r => state[r.human_review_id] && state[r.human_review_id].human_label).length;
  const doneP0 = QUEUE.filter(r => r.in_unresolved_28 && state[r.human_review_id] && state[r.human_review_id].human_label).length;
  const nUnc = QUEUE.filter(r => state[r.human_review_id] && state[r.human_review_id].human_uncertain).length;
  document.getElementById('prog').textContent = `Tiến độ: P0=${{doneP0}}/${{nP0}} | Tổng=${{doneAll}}/${{nAll}} | Uncertain=${{nUnc}}`;
}}
function zoomImg(src) {{
  document.getElementById('mimg').src = src;
  document.getElementById('modal').style.display = 'flex';
}}
function drawCanvasesForCard(hid) {{
  const img = new Image();
  img.onload = () => {{
    // 1. Native 1:1 160x160 canvas
    const c1 = document.getElementById('c1_' + hid);
    if (c1) {{
      const ctx1 = c1.getContext('2d');
      ctx1.imageSmoothingEnabled = false;
      ctx1.clearRect(0, 0, 160, 160);
      ctx1.drawImage(img, 0, 0, 160, 160);
      if (showCrosshair) {{
        // Center pixel is at (80, 80); draw non-occluding gapped lines + 1px hollow box!
        ctx1.strokeStyle = '#ffeb00';
        ctx1.lineWidth = 1;
        ctx1.beginPath();
        ctx1.moveTo(64, 80.5); ctx1.lineTo(76, 80.5);
        ctx1.moveTo(85, 80.5); ctx1.lineTo(97, 80.5);
        ctx1.moveTo(80.5, 64); ctx1.lineTo(80.5, 76);
        ctx1.moveTo(80.5, 85); ctx1.lineTo(80.5, 97);
        ctx1.stroke();
      }}
    }}
    // 2. Pixel-level nearest-neighbor zoom canvas (160x160 display!)
    const cz = document.getElementById('cz_' + hid);
    if (cz) {{
      const ctxz = cz.getContext('2d');
      ctxz.imageSmoothingEnabled = false;
      ctxz.clearRect(0, 0, 160, 160);
      const srcSpan = Math.round(160 / zoomFactor);
      const half = Math.floor(srcSpan / 2);
      const sx = 80 - half;
      const sy = 80 - half;
      ctxz.drawImage(img, sx, sy, srcSpan, srcSpan, 0, 0, 160, 160);
      if (showCrosshair) {{
        // Hollow box strictly AROUND the exact center pixel (never covers center pixel!)
        const pxX = (80 - sx) * zoomFactor;
        const pxY = (80 - sy) * zoomFactor;
        ctxz.strokeStyle = '#ffeb00';
        ctxz.lineWidth = 2;
        ctxz.strokeRect(pxX - 1, pxY - 1, zoomFactor + 2, zoomFactor + 2);
        // Outer guide ticks
        ctxz.lineWidth = 1;
        ctxz.beginPath();
        ctxz.moveTo(0, pxY + zoomFactor / 2); ctxz.lineTo(Math.max(0, pxX - 4), pxY + zoomFactor / 2);
        ctxz.moveTo(pxX + zoomFactor + 4, pxY + zoomFactor / 2); ctxz.lineTo(160, pxY + zoomFactor / 2);
        ctxz.moveTo(pxX + zoomFactor / 2, 0); ctxz.lineTo(pxX + zoomFactor / 2, Math.max(0, pxY - 4));
        ctxz.moveTo(pxX + zoomFactor / 2, pxY + zoomFactor + 4); ctxz.lineTo(pxX + zoomFactor / 2, 160);
        ctxz.stroke();
      }}
    }}
  }};
  img.src = 'crops/human/' + hid + '_native160.png';
}}
function setLabel(hid, val) {{
  state[hid] = state[hid] || {{ human_label: '', human_uncertain: false, human_note: '' }};
  state[hid].human_label = val;
  saveState();
  const sel = document.getElementById('sel_' + hid);
  if (sel) sel.value = val;
  const card = document.getElementById('card_' + hid);
  if (card) card.classList.toggle('done', !!val);
  document.querySelectorAll('#qb_' + hid + ' button').forEach(b => b.classList.toggle('active', b.dataset.lbl === val));
}}
function setUnc(hid, chk) {{
  state[hid] = state[hid] || {{ human_label: '', human_uncertain: false, human_note: '' }};
  state[hid].human_uncertain = !!chk;
  saveState();
}}
function setNote(hid, txt) {{
  state[hid] = state[hid] || {{ human_label: '', human_uncertain: false, human_note: '' }};
  state[hid].human_note = txt;
  saveState();
}}
function buildExportRows() {{
  const ts = new Date().toISOString();
  return QUEUE.map(r => {{
    const st = state[r.human_review_id] || {{ human_label: '', human_uncertain: false, human_note: '' }};
    return {{
      human_review_id: r.human_review_id,
      sample_id: r.sample_id,
      point_index: r.point_index,
      blind_point_id: r.blind_point_id,
      x: r.x,
      y: r.y,
      in_unresolved_28: r.in_unresolved_28,
      human_label: st.human_label || '',
      human_uncertain: !!st.human_uncertain,
      human_note: (st.human_note || '').replace(/[\\r\\n,]+/g, '; '),
      annotation_provenance: st.human_label ? 'HUMAN_GROUND_TRUTH' : 'PENDING_HUMAN_GROUND_TRUTH',
      annotated_at_utc: st.human_label ? ts : '',
    }};
  }});
}}
function downloadBlob(content, filename, mime) {{
  const blob = new Blob([content], {{ type: mime }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}}
function render() {{
  const ft = document.getElementById('fTier').value;
  const list = QUEUE.filter(r => {{
    const st = state[r.human_review_id] || {{}};
    if (ft === 'UNLABELED') return !st.human_label;
    if (ft === 'UNCERTAIN') return !!st.human_uncertain;
    if (ft !== 'ALL' && r.priority_tier !== ft) return false;
    return true;
  }});
  const container = document.getElementById('list');
  container.innerHTML = list.map(r => {{
    const st = state[r.human_review_id] || {{ human_label: '', human_uncertain: false, human_note: '' }};
    const tierCls = r.in_unresolved_28 ? 'p0' : 'p1';
    const doneCls = st.human_label ? ' done' : '';
    const hdr = blindMode
      ? `<b>${{r.human_review_id}}</b> <span class="badge b-amb">BLIND MODE</span> | Pixel: <code>(${{r.x}}, ${{r.y}})</code> | RGB (orig_X.jpg): <span class="swatch" style="background:${{r.pixel_hex}}"></span><code>${{r.pixel_rgb}} ${{r.pixel_hex}}</code>`
      : `<b>${{r.human_review_id}}</b> → <b>${{r.sample_id}}#${{r.point_index}}</b> (${{r.country}}, ${{r.condition}}, ${{r.stratum}}, w=<b>${{r.point_pixel_weight || 'targ'}}</b>) <span class="badge ${{r.in_unresolved_28 ? 'b-amb' : 'b-blu'}}">${{r.priority_tier}}</span> | Pixel: <code>(${{r.x}}, ${{r.y}})</code> <span class="swatch" style="background:${{r.pixel_hex}}"></span><code>${{r.pixel_rgb}}</code>`;
    const aiHtml = blindMode ? '' : `
      <div class="ai-box">
        <b>AI Labels (chỉ tham khảo sau khi đã tự đánh giá — KHÔNG phải human GT):</b>
        Pass-1=<code>${{r.ai_pass1_label}}</code> | Pass-2=<code>${{r.ai_pass2_label || '—'}}</code> |
        Alpha=<code>${{r.ai_alpha_label || '—'}}</code> | Beta=<code>${{r.ai_beta_label || '—'}}</code> |
        AI-Adj=<code>${{r.ai_adjudicated_label}}</code> (${{r.ai_adjudication_status}})<br>
        <b>Permissions:</b> B_orig=<b>${{r.B_original_cap}}</b> | I0=<b>${{r.I0_cap}}</b> | I1=<b>${{r.I1_cap}}</b> | I6=<b>${{r.I6_cap}}</b> |
        <b>Lý do chọn:</b> <code>${{r.selection_reasons}}</code>
        <img class="klrimg" src="crops/human/${{r.human_review_id}}_klr.jpg" loading="lazy" onclick="zoomImg(this.src)">
      </div>`;
    const opts = '<option value="">-- Chọn nhãn Human Ground Truth --</option>' + ALL_LABELS.map(l => `<option value="${{l}}" ${{st.human_label === l ? 'selected' : ''}}>${{l}}</option>`).join('');
    const qbtns = QUICK_LABELS.map(l => `<button type="button" data-lbl="${{l}}" class="${{st.human_label === l ? 'active' : ''}}" onclick="setLabel('${{r.human_review_id}}','${{l}}')">${{l.replace('TRUE_','')}}</button>`).join('');
    return `<div id="card_${{r.human_review_id}}" class="card ${{tierCls}}${{doneCls}}">
      <div style="margin-bottom:8px;font-size:13.5px">${{hdr}}</div>
      <div class="row">
        <div class="panel"><h4>1. Toàn cảnh (Overview — click để phóng to)</h4><img class="ovimg" src="crops/human/${{r.human_review_id}}_overview.jpg" loading="lazy" onclick="zoomImg(this.src)"></div>
        <div class="panel"><h4>2. Native 1:1 (160×160 PNG)</h4><canvas id="c1_${{r.human_review_id}}" width="160" height="160"></canvas></div>
        <div class="panel"><h4>3. Pixel Zoom (${{zoomFactor}}× Nearest-Neighbor)</h4><canvas id="cz_${{r.human_review_id}}" width="160" height="160"></canvas></div>
      </div>
      <div class="ctrl">
        <label><b>Human Label:</b> <select id="sel_${{r.human_review_id}}" onchange="setLabel('${{r.human_review_id}}', this.value)">${{opts}}</select></label>
        <label><input type="checkbox" ${{st.human_uncertain ? 'checked' : ''}} onchange="setUnc('${{r.human_review_id}}', this.checked)"> Đánh dấu Uncertain</label>
        <input placeholder="Ghi chú ngắn (tùy chọn)..." size="34" value="${{(st.human_note || '').replace(/"/g, '&quot;')}}" oninput="setNote('${{r.human_review_id}}', this.value)">
      </div>
      <div id="qb_${{r.human_review_id}}" class="qbtns">${{qbtns}}</div>
      ${{aiHtml}}
    </div>`;
  }}).join('');
  list.forEach(r => drawCanvasesForCard(r.human_review_id));
  updateProgress();
}}
document.getElementById('fTier').onchange = render;
document.getElementById('fZoom').onchange = (e) => {{ zoomFactor = parseInt(e.target.value, 10); render(); }};
document.getElementById('btnCross').onclick = () => {{
  showCrosshair = !showCrosshair;
  document.getElementById('btnCross').textContent = showCrosshair ? 'Crosshair: BẬT (không che tâm)' : 'Crosshair: ĐÃ TẮT';
  render();
}};
document.getElementById('btnBlind').onclick = () => {{
  blindMode = !blindMode;
  const b = document.getElementById('btnBlind');
  b.textContent = blindMode ? 'Blind Mode: ĐANG BẬT (Nhấn để Reveal)' : 'Blind Mode: ĐÃ TẮT (Đang hiện metadata & nhãn AI)';
  b.className = blindMode ? 'amb' : 'sec';
  render();
}};
document.getElementById('btnExportJson').onclick = () => {{
  downloadBlob(JSON.stringify(buildExportRows(), null, 2), 'human-annotations-r11-10.json', 'application/json');
}};
document.getElementById('btnExportCsv').onclick = () => {{
  const rows = buildExportRows();
  const cols = Object.keys(rows[0]);
  const lines = [cols.join(',')].concat(rows.map(r => cols.map(c => JSON.stringify(String(r[c] ?? ''))).join(',')));
  downloadBlob(lines.join('\\n'), 'human-annotations-r11-10.csv', 'text/csv');
}};
render();
</script></body></html>"""
    (out_dir / "human-annotation-gallery.html").write_text(gallery_html, encoding="utf-8")

    # Unified R11.10 Index Hub
    idx_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>GeoCERA Round 11.10 — Annotation Completion & Evaluation Redesign Hub</title>
<style>{css}</style></head><body>
<h1>GeoCERA Phase 5 — Round 11.10: Annotation Completion & Evaluation Methodology Redesign</h1>
<div class="bar" style="position:static">
  <a href="human-annotation-gallery.html"><button class="grn">Mở Interactive Human Annotation Gallery ({len(human_queue)} điểm, Blind Mode + Pixel Zoom + Export)</button></a>
</div>
<p>Phán quyết giữ nguyên: <b>HOLD FOR TARGETED VALIDATION</b>. Pool Train chưa chạm tới còn <b>{pool_summary['remaining_untouched_total_incl_reserve']}</b> nguồn ({pool_summary['remaining_unique_countries']} quốc gia; Reserve-24 không đủ lực thống kê).</p>
<h2>5 Biểu đồ phân tích độ nhạy, trọng số HT, phân bổ PPS/Neyman & Power Simulation</h2>
<div class="grid2">
  <div class="card"><img style="width:100%" src="figures/fig01_ambiguity_bounds_and_lopo.png"></div>
  <div class="card"><img style="width:100%" src="figures/fig02_top_influential_points.png"></div>
  <div class="card"><img style="width:100%" src="figures/fig03_weight_explosion_vs_pps.png"></div>
  <div class="card"><img style="width:100%" src="figures/fig04_power_and_sample_size_curves.png"></div>
  <div class="card"><img style="width:100%" src="figures/fig05_regression_status_breakdown.png"></div>
</div>
</body></html>"""
    (out_dir / "index.html").write_text(idx_html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--r11-8-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--r11-9-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-9")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-10")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--figures-only", action="store_true")
    args = p.parse_args()
    if args.figures_only:
        _make_figures(
            args.out_dir / "figures",
            _read_csv(args.out_dir / "statistical-sensitivity.csv"),
            _read_csv(args.out_dir / "top-influential-points.csv"),
            _read_csv(args.out_dir / "retrospective-allocation-comparison.csv"),
            _read_csv(args.out_dir / "power-sample-size-simulation.csv"),
            _read_csv(args.out_dir / "regression-classification.csv"),
        )
        print("[r11.10] Figures generated successfully!", flush=True)
    else:
        run_round11_10(args.r11_8_dir, args.r11_9_dir, args.out_dir, skip_figures=args.skip_figures)


if __name__ == "__main__":
    main()
