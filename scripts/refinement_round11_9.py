"""Phase 5 Generation Refinement Round 11.9 — Independent Evidence Audit Runner & Gallery Builder.

Read-only on ALL Round 11.8 historical artifacts (`reports/phase5-refinement-round11-8/`).
Generates all corrected CSVs, diagnostic PNG figures, native crops, and offline interactive
HTML galleries into `reports/phase5-refinement-round11-9/`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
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


def _crop_with_crosshair(im: np.ndarray, px: int, py: int, sz: int, out_sz: int, draw_cross: bool = True) -> Image.Image:
    h, w = im.shape[:2]
    half = sz // 2
    pad = np.full((sz, sz, 3), 20, dtype=np.uint8)
    x0, y0 = px - half, py - half
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + sz), min(h, y0 + sz)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = im[sy0:sy1, sx0:sx1]
    cim = Image.fromarray(pad).resize((out_sz, out_sz), Image.Resampling.LANCZOS)
    if draw_cross:
        dc = ImageDraw.Draw(cim)
        m = out_sz // 2
        dc.line([(m - 16, m), (m - 5, m)], fill=(255, 235, 0), width=2)
        dc.line([(m + 5, m), (m + 16, m)], fill=(255, 235, 0), width=2)
        dc.line([(m, m - 16), (m, m - 5)], fill=(255, 235, 0), width=2)
        dc.line([(m, m + 5), (m, m + 16)], fill=(255, 235, 0), width=2)
    return cim


def _classify_regression_mechanism(
    p: dict[str, Any],
    masks_active: set[str],
    adj_status: str,
    adj_group: str,
    s3_scene: str,
) -> tuple[str, str]:
    """Distinguish segmentation, protection, XAI, Stage-0 UI gap, routing, or label dispute."""
    from geocera.experimental.round11_9 import POS_MARKING_LABELS, POS_NAV_UI_LABELS
    lbl = str(p["fine_label"])
    cb, c0, c1, c6 = p["B_original_cap"], p["I0_cap"], p["I1_cap"], p["I6_cap"]
    px, py = int(p["x"]), int(p["y"])

    if adj_status in ("CONFIRMED_EXACT", "CONFIRMED_GROUP") and adj_group == "background":
        return "label_overturned_background", "Blind dual adjudication reclassified point as background (not critical geo)"

    # Stage-0 UI bottom-right gap (x >= 1300, y >= 590)
    if lbl == "OTHER_UI" and px >= 1280 and py >= 580:
        if c0 == "KEEP" and c6 == "INPAINT":
            return "ui_stage0_gap_plus_protection_release", "10px Stage-0 U0 gap between minimap & GUESS button; I0 kept via marking blob, M4/I6 released to INPAINT"
        return "ui_stage0_gap_plus_segmentation", "10px Stage-0 U0 gap exposed as road by OneFormer dense fallback (I0=INPAINT, I6=INPAINT)"

    # Capture car nadir / roof-rack blur at bottom of frame
    if lbl == "TRUE_VEHICLE_OR_PERSON" and py >= 560 and "road" in masks_active:
        if cb == "KEEP" and c0 in ("LIGHT", "INPAINT"):
            return "segmentation_dense_nadir_misclass", "OneFormer dense fallback misclassified Street View capture-car bottom/nadir as road (B_orig kept as unsegmented)"
        if c0 == "KEEP" and c6 == "INPAINT" and "orig_mark" in masks_active:
            return "segmentation_plus_protection_release", "Capture-car nadir misclassified as road; I0 kept via raw marking blob, M4/I6 released to INPAINT"
        return "segmentation_plus_xai_flip", "Capture-car nadir misclassified as road and flipped to INPAINT by Stage 2 XAI"

    # Overhead wire missed by Thin-B0 after OneFormer exposed sky
    if lbl == "TRUE_OVERHEAD_CABLE_OR_THIN" and cb == "KEEP" and c0 == "INPAINT":
        return "segmentation_plus_thin_miss", "OneFormer expanded sky mask (B_orig kept unsegmented) and Thin-B0 missed thin cable"

    # Road marking released by M4/I6 or missed by OneFormer/Stage1
    if lbl in POS_MARKING_LABELS:
        if cb == "KEEP" and c0 == "INPAINT" and c6 == "LIGHT":
            return "segmentation_unsegmented_miss_plus_xai", "Stage 1 GDINO missed yellow marking; B_orig kept unsegmented, OneFormer exposed road (I0=INPAINT, I6=LIGHT via XAI)"
        if c0 == "KEEP" and c6 in ("LIGHT", "INPAINT") and "orig_mark" in masks_active:
            if c1 == "LIGHT" and c6 == "INPAINT":
                return "protection_release_plus_xai_flip", "M4/I6 released low-contrast marking from Stage 1 protection AND Stage 2 XAI flipped road from LIGHT to INPAINT"
            return "protection_marking_release", "M4/I6 marking verifier released marking pixel previously kept in I0"
        if c0 == "INPAINT" and c1 == "LIGHT" and c6 == "INPAINT":
            return "xai_flip_only", "Unprotected marking pixel flipped LIGHT (I1) -> INPAINT (I6) via Stage 2 XAI"

    # Nav UI crosshair X in dark tunnel V-D27
    if lbl in POS_NAV_UI_LABELS and s3_scene == "open_outdoor":
        return "protection_nav_ui_miss_plus_routing_s3_miss", "Translucent crosshair X missed by U_nav in dark tunnel; S3 routing also missed tunnel (classified open_outdoor)"

    # Distant vehicle/person or OTHER_PROTECTED exposed when OneFormer filled unsegmented region
    if cb == "KEEP" and c0 in ("LIGHT", "INPAINT") and c6 == c0:
        return "segmentation_dense_fallback_exposure", "B_original kept as unsegmented; OneFormer dense fallback (I0/I6) absorbed object into editable semantic class"
    if c0 == "KEEP" and c6 == "INPAINT" and "ind_flip" in masks_active:
        return "xai_indirect_flip", "Unprotected object pixel flipped KEEP -> INPAINT solely via indirect Stage 2 XAI score shift"

    return "mixed_or_other", f"B={cb}, I0={c0}, I1={c1}, I6={c6}, masks={sorted(masks_active)}"


def run_round11_9_audit(
    r118_dir: Path,
    r117_dir: Path,
    out_dir: Path,
    adj_key_csv: Path,
    alpha_csvs: list[Path],
    beta_csvs: list[Path],
    *,
    skip_figures: bool = False,
) -> dict[str, Any]:
    from geocera.experimental.round11_6 import compute_cohens_kappa
    from geocera.experimental.round11_9 import (
        CRITICAL_GEO_LABELS,
        POS_MARKING_LABELS,
        R11_9_BOOTSTRAPS,
        R11_9_SEED,
        SEMANTIC_AUDIT_GROUPS,
        classify_replay_attribution,
        clopper_pearson_ci_95,
        compute_group_recall_and_uncertainty,
        compute_transition_matrix,
        reconcile_dual_adjudication,
        semantic_group_of_label,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    crop_adj_dir = out_dir / "crops" / "adj"
    crop_reg_dir = out_dir / "crops" / "reg"
    fig_dir.mkdir(parents=True, exist_ok=True)
    crop_adj_dir.mkdir(parents=True, exist_ok=True)
    crop_reg_dir.mkdir(parents=True, exist_ok=True)

    # Load all R11.8 read-only tables
    pts_raw = _read_csv(r118_dir / "blinded-audit-points.csv")
    ann_raw = _read_csv(r118_dir / "blinded-audit-annotations.csv")
    dbl_meta = _read_csv(r118_dir / "blinded-double-meta.csv")
    dbl_ann = _read_csv(r118_dir / "blinded-double-annotations.csv")
    per_slot = _read_csv(r118_dir / "per-slot-metrics.csv")
    prov_118 = _read_csv(r118_dir / "independent-provenance.csv")
    prov_117 = _read_csv(r117_dir / "independent-provenance.csv")
    imm_118 = _read_csv(r118_dir / "immutable-protection-audit.csv")
    replay_118 = _read_csv(r118_dir / "xai-diagnostics" / "controlled-replay.csv")
    comp_meta = _read_csv(r118_dir / "component-audit-meta.csv")
    comp_ann = _read_csv(r118_dir / "component-audit-annotations.csv")
    mod_c = _read_csv(r118_dir / "module-contribution.csv")
    scene_rows = _read_csv(r118_dir / "scene-eligibility.csv")
    scene_gt = _read_csv(r118_dir / "scene-ground-truth.csv")
    paired_118 = _read_csv(r118_dir / "paired-comparisons.csv")
    rt_118 = _read_csv(r118_dir / "runtime-profile.csv")

    ann_map = {(r["sample_id"], int(r["point_index"])): r for r in ann_raw}
    joined = [{**p, **ann_map[(p["sample_id"], int(p["point_index"]))]} for p in pts_raw]
    by_key = {(p["sample_id"], int(p["point_index"])): p for p in joined}
    set_a = [p for p in joined if p["audit_set"] == "probability_stratified"]
    set_b = [p for p in joined if p["audit_set"] == "targeted_failure"]

    all_sids = sorted({r["sample_id"] for r in per_slot if r["variant"] == "I6"})
    country_by_sid = {r["sample_id"]: r["country"] for r in per_slot if r["variant"] == "I6"}
    cond_by_sid = {r["sample_id"]: r["condition"] for r in per_slot if r["variant"] == "I6"}
    s3_scene_by_sid = {r["sample_id"]: r["S3_scene"] for r in scene_rows if str(r.get("is_requested_cond", "")).lower() == "true"}
    scene_gt_by_sid = {r["sample_id"]: r["true_scene_category"] for r in scene_gt}

    dm_map = {r["pass2_id"]: r for r in dbl_meta}
    p2_map = {(dm_map[r["pass2_id"]]["sample_id"], int(dm_map[r["pass2_id"]]["point_index"])): r for r in dbl_ann}

    # -----------------------------------------------------------------------
    # A. Load & Reconcile Dual Independent Blind Adjudication (144 points)
    # -----------------------------------------------------------------------
    adj_key_rows = _read_csv(adj_key_csv)
    alpha_map: dict[str, dict[str, str]] = {}
    for p in alpha_csvs:
        for r in _read_csv(p):
            alpha_map[r["adj_id"].strip()] = r
    beta_map: dict[str, dict[str, str]] = {}
    for p in beta_csvs:
        for r in _read_csv(p):
            beta_map[r["adj_id"].strip()] = r

    assert len(alpha_map) == len(adj_key_rows), f"Alpha count mismatch: {len(alpha_map)} vs {len(adj_key_rows)}"
    assert len(beta_map) == len(adj_key_rows), f"Beta count mismatch: {len(beta_map)} vs {len(adj_key_rows)}"

    adj_ledger: list[dict[str, Any]] = []
    adj_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    a_fine_list, b_fine_list, a_grp_list, b_grp_list = [], [], [], []
    a_mk_list, b_mk_list = [], []

    for kr in adj_key_rows:
        aid = kr["adj_id"]
        ar = alpha_map[aid]
        br = beta_map[aid]
        al, ac, an = ar["fine_label"].strip(), ar["confidence"].strip().upper(), ar.get("visual_note", "").strip()
        bl, bc, bn = br["fine_label"].strip(), br["confidence"].strip().upper(), br.get("visual_note", "").strip()
        rec = reconcile_dual_adjudication(al, ac, bl, bc)

        a_fine_list.append(al); b_fine_list.append(bl)
        a_grp_list.append(semantic_group_of_label(al)); b_grp_list.append(semantic_group_of_label(bl))
        a_mk_list.append("MARKING" if al in POS_MARKING_LABELS else "NON_MARKING")
        b_mk_list.append("MARKING" if bl in POS_MARKING_LABELS else "NON_MARKING")

        k = (kr["sample_id"], int(kr["point_index"]))
        row = {
            **kr,
            "country": country_by_sid.get(kr["sample_id"], ""),
            "condition": cond_by_sid.get(kr["sample_id"], ""),
            "alpha_label": al,
            "alpha_conf": ac,
            "alpha_note": an,
            "beta_label": bl,
            "beta_conf": bc,
            "beta_note": bn,
            **rec,
            "pass1_group": semantic_group_of_label(kr["pass1_label"]),
            "pass2_group": semantic_group_of_label(kr["pass2_label"]) if kr["pass2_label"] else "",
            "changed_vs_pass1_group": (
                (rec["adjudicated_group"] != semantic_group_of_label(kr["pass1_label"]))
                and (not rec["needs_human_review"])
            ),
        }
        adj_ledger.append(row)
        adj_by_key[k] = row

    _write_csv(out_dir / "adjudication-annotations.csv", adj_ledger)

    # Inter-adjudicator reliability (Alpha vs Beta)
    adj_agree = {
        "n_adjudicated": len(adj_ledger),
        "alpha_beta_fine_exact": round(sum(a == b for a, b in zip(a_fine_list, b_fine_list)) / len(adj_ledger), 5),
        "alpha_beta_fine_kappa": round(float(compute_cohens_kappa(a_fine_list, b_fine_list)["kappa"]), 5),
        "alpha_beta_group_exact": round(sum(a == b for a, b in zip(a_grp_list, b_grp_list)) / len(adj_ledger), 5),
        "alpha_beta_group_kappa": round(float(compute_cohens_kappa(a_grp_list, b_grp_list)["kappa"]), 5),
        "alpha_beta_marking_exact": round(sum(a == b for a, b in zip(a_mk_list, b_mk_list)) / len(adj_ledger), 5),
        "alpha_beta_marking_kappa": round(float(compute_cohens_kappa(a_mk_list, b_mk_list)["kappa"]), 5),
        "n_confirmed_exact": sum(1 for r in adj_ledger if r["adjudication_status"] == "CONFIRMED_EXACT"),
        "n_confirmed_group": sum(1 for r in adj_ledger if r["adjudication_status"] == "CONFIRMED_GROUP"),
        "n_ambiguous_human_review": sum(1 for r in adj_ledger if r["needs_human_review"]),
    }

    # Build label-regime views over ALL 3,200 points (NEVER mutating original R11.8 CSVs!)
    def _with_labels(pts_in: list[dict[str, Any]], override_fn) -> list[dict[str, Any]]:
        out = []
        for p in pts_in:
            k = (p["sample_id"], int(p["point_index"]))
            out.append({**p, "eval_label": override_fn(p, k)})
        return out

    pts_p1 = _with_labels(joined, lambda p, k: p["fine_label"])
    pts_vc33 = _with_labels(joined, lambda p, k: "TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL" if k == ("V-C33", 6) else p["fine_label"])
    pts_p2_640 = _with_labels(joined, lambda p, k: p2_map[k]["fine_label"] if k in p2_map else p["fine_label"])
    pts_adj_strict = _with_labels(
        joined,
        lambda p, k: adj_by_key[k]["adjudicated_label"] if k in adj_by_key else p["fine_label"],
    )
    pts_adj_amb_mk = _with_labels(
        joined,
        lambda p, k: (
            ("TRUE_FADED_MARKING" if (adj_by_key[k]["needs_human_review"] and (p["fine_label"] in POS_MARKING_LABELS or (k in p2_map and p2_map[k]["fine_label"] in POS_MARKING_LABELS) or adj_by_key[k]["alpha_label"] in POS_MARKING_LABELS or adj_by_key[k]["beta_label"] in POS_MARKING_LABELS)) else adj_by_key[k]["adjudicated_label"])
            if k in adj_by_key else p["fine_label"]
        ),
    )
    pts_adj_amb_bg = _with_labels(
        joined,
        lambda p, k: (
            ("ASPHALT" if adj_by_key[k]["needs_human_review"] else adj_by_key[k]["adjudicated_label"])
            if k in adj_by_key else p["fine_label"]
        ),
    )

    # -----------------------------------------------------------------------
    # B. Section 1: Transition Matrices & Production Safety Regressions
    # -----------------------------------------------------------------------
    trans_rows: list[dict[str, Any]] = []
    comp_pairs = [
        ("B_original", "I6"),
        ("I0", "I6"),
        ("I1", "I6"),
        ("B_original", "I0"),
        ("B_original", "I1"),
        ("I0", "I1"),
    ]
    for regime_name, pts_reg in (("Pass1_Original", pts_p1), ("Adjudicated_Strict", pts_adj_strict)):
        sa_reg = [p for p in pts_reg if p["audit_set"] == "probability_stratified"]
        for base_v, targ_v in comp_pairs:
            for gname, gset in SEMANTIC_AUDIT_GROUPS.items():
                tm_uw = compute_transition_matrix(pts_reg, base_v, targ_v, gset, label_key="eval_label", weighted=False)
                trans_rows.append({"label_regime": regime_name, "scope": "Combined_3200_Unweighted", "base_variant": base_v, "target_variant": targ_v, "semantic_group": gname, **tm_uw})
                tm_ht = compute_transition_matrix(sa_reg, base_v, targ_v, gset, label_key="eval_label", weighted=True)
                trans_rows.append({"label_regime": regime_name, "scope": "SetA_2400_HT_Weighted", "base_variant": base_v, "target_variant": targ_v, "semantic_group": gname, **tm_ht})
    _write_csv(out_dir / "transition-matrices.csv", trans_rows)

    # Detailed register of EVERY serious regression across I6 vs {B_original, I0, I1}
    reg_register: list[dict[str, Any]] = []
    mask_names_check = (
        "mask_road", "mask_sidewalk", "mask_sky", "mask_bld", "mask_veg", "mask_veh",
        "mask_orig_mark", "mask_m4_mark", "mask_wide_faded", "mask_final_mark",
        "mask_thin_b0", "mask_ui_orig", "mask_ui_nav", "mask_other_t1", "mask_g3",
        "mask_rel_bg", "mask_dir_k2l", "mask_dir_k2r", "mask_ind_flip",
    )
    mask_cache: dict[tuple[str, str], np.ndarray] = {}

    def _get_mask(sid: str, mn: str) -> np.ndarray:
        ck = (sid, mn)
        if ck not in mask_cache:
            if len(mask_cache) > 400:
                mask_cache.clear()
            mask_cache[ck] = np.asarray(Image.open(r118_dir / "viz" / sid / f"{mn}.png")) > 0
        return mask_cache[ck]

    for p in joined:
        k = (p["sample_id"], int(p["point_index"]))
        lbl_p1 = p["fine_label"]
        adj_r = adj_by_key.get(k)
        lbl_adj = adj_r["adjudicated_label"] if adj_r else lbl_p1
        is_crit_any = (lbl_p1 in CRITICAL_GEO_LABELS) or (lbl_adj in CRITICAL_GEO_LABELS)
        if not is_crit_any:
            continue
        cb, c0, c1, c6 = p["B_original_cap"], p["I0_cap"], p["I1_cap"], p["I6_cap"]
        reg_b = (cb == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (cb == "LIGHT" and c6 == "INPAINT")
        reg_0 = (c0 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and c6 == "INPAINT")
        reg_1 = (c1 == "KEEP" and c6 in ("LIGHT", "INPAINT")) or (c1 == "LIGHT" and c6 == "INPAINT")
        if not (reg_b or reg_0 or reg_1):
            continue
        sid, px, py = p["sample_id"], int(p["x"]), int(p["y"])
        active = {mn.replace("mask_", "") for mn in mask_names_check if _get_mask(sid, mn)[py, px]}
        mech, mech_note = _classify_regression_mechanism(
            p, active,
            adj_r["adjudication_status"] if adj_r else "NOT_ADJUDICATED",
            adj_r["adjudicated_group"] if adj_r else semantic_group_of_label(lbl_p1),
            s3_scene_by_sid.get(sid, ""),
        )
        reg_register.append({
            "sample_id": sid,
            "point_index": p["point_index"],
            "blind_point_id": p["blind_point_id"],
            "country": country_by_sid.get(sid, ""),
            "condition": cond_by_sid.get(sid, ""),
            "audit_set": p["audit_set"],
            "stratum": p["stratum"],
            "x": px,
            "y": py,
            "point_pixel_weight": p["point_pixel_weight"],
            "pass1_label": lbl_p1,
            "pass1_group": semantic_group_of_label(lbl_p1),
            "pass2_label": p2_map[k]["fine_label"] if k in p2_map else "",
            "adjudicated_label": lbl_adj,
            "adjudication_status": adj_r["adjudication_status"] if adj_r else "NOT_ADJUDICATED",
            "needs_human_review": adj_r["needs_human_review"] if adj_r else False,
            "B_original_cap": cb,
            "I0_cap": c0,
            "I1_cap": c1,
            "I6_cap": c6,
            "reg_vs_B_original": reg_b,
            "reg_vs_I0": reg_0,
            "reg_vs_I1": reg_1,
            "severity_I6": "HIGH_INPAINT" if c6 == "INPAINT" else "MODERATE_LIGHT",
            "s3_scene_pred": s3_scene_by_sid.get(sid, ""),
            "scene_gt": scene_gt_by_sid.get(sid, ""),
            "active_masks": ";".join(sorted(active)),
            "root_cause_category": mech,
            "root_cause_explanation": mech_note,
            "adj_id": adj_r["adj_id"] if adj_r else "",
            "alpha_label": adj_r["alpha_label"] if adj_r else "",
            "beta_label": adj_r["beta_label"] if adj_r else "",
        })
    reg_register.sort(key=lambda r: (0 if r["severity_I6"] == "HIGH_INPAINT" else 1, -_flt(r["point_pixel_weight"], 0.0), r["sample_id"], int(r["point_index"])))
    _write_csv(out_dir / "safety-regressions-production.csv", reg_register)

    # -----------------------------------------------------------------------
    # C. Section 2 & Section 4: Marking Sensitivity + Full Group Uncertainty
    # -----------------------------------------------------------------------
    marking_sens_rows: list[dict[str, Any]] = []
    regimes = [
        ("Pass1_Original", pts_p1),
        ("Pass1_Flip_VC33_Only", pts_vc33),
        ("Pass2_Replace_640", pts_p2_640),
        ("Adjudicated_Strict", pts_adj_strict),
        ("Adjudicated_Ambiguous_As_Marking", pts_adj_amb_mk),
        ("Adjudicated_Ambiguous_As_Background", pts_adj_amb_bg),
    ]
    for rname, pts_r in regimes:
        sa_r = [p for p in pts_r if p["audit_set"] == "probability_stratified"]
        for scope_lbl, p_sub, w_flag in (
            ("SetA_HT_Weighted", sa_r, True),
            ("SetA_Unweighted", sa_r, False),
            ("Combined_3200_Unweighted", pts_r, False),
        ):
            for va, vb in (("I6", "I0"), ("I6", "I1"), ("I6", "B_original")):
                st = compute_group_recall_and_uncertainty(
                    p_sub, va, vb, POS_MARKING_LABELS,
                    label_key="eval_label", weighted=w_flag,
                    n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED,
                    country_by_sid=country_by_sid, all_source_ids=all_sids,
                )
                marking_sens_rows.append({
                    "label_regime": rname,
                    "scope": scope_lbl,
                    "comparison": f"{va} - {vb}",
                    "variant_a": va,
                    "variant_b": vb,
                    **st,
                })
    _write_csv(out_dir / "marking-sensitivity.csv", marking_sens_rows)

    # Full LOSO table for Marking Set A HT (Pass-1, Pass-2_640, Adjudicated_Strict)
    loso_rows: list[dict[str, Any]] = []
    for rname, pts_r in (("Pass1_Original", pts_p1), ("Pass2_Replace_640", pts_p2_640), ("Adjudicated_Strict", pts_adj_strict)):
        sa_r = [p for p in pts_r if p["audit_set"] == "probability_stratified" and p["eval_label"] in POS_MARKING_LABELS]
        by_src = defaultdict(list)
        for p in sa_r:
            by_src[p["sample_id"]].append(p)
        tot_w = sum(float(p["point_pixel_weight"]) for p in sa_r)
        tot_i6 = sum(float(p["point_pixel_weight"]) for p in sa_r if p["I6_cap"] == "KEEP")
        tot_i0 = sum(float(p["point_pixel_weight"]) for p in sa_r if p["I0_cap"] == "KEEP")
        tot_b0 = sum(float(p["point_pixel_weight"]) for p in sa_r if p["B_original_cap"] == "KEEP")
        for sid, spts in sorted(by_src.items(), key=lambda kv: -sum(float(x["point_pixel_weight"]) for x in kv[1])):
            sw = sum(float(x["point_pixel_weight"]) for x in spts)
            si6 = sum(float(x["point_pixel_weight"]) for x in spts if x["I6_cap"] == "KEEP")
            si0 = sum(float(x["point_pixel_weight"]) for x in spts if x["I0_cap"] == "KEEP")
            sb0 = sum(float(x["point_pixel_weight"]) for x in spts if x["B_original_cap"] == "KEEP")
            rem_w = tot_w - sw
            if rem_w <= 0:
                continue
            r6_d = (tot_i6 - si6) / rem_w
            r0_d = (tot_i0 - si0) / rem_w
            rb_d = (tot_b0 - sb0) / rem_w
            loso_rows.append({
                "label_regime": rname,
                "dropped_source": sid,
                "country": country_by_sid.get(sid, ""),
                "n_pos_pts_in_source": len(spts),
                "source_weight_share": round(sw / max(tot_w, 1e-12), 5),
                "loso_I6_recall": round(r6_d, 6),
                "loso_I0_recall": round(r0_d, 6),
                "loso_B_original_recall": round(rb_d, 6),
                "loso_delta_I6_minus_I0": round(r6_d - r0_d, 6),
                "loso_delta_I6_minus_B_original": round(r6_d - rb_d, 6),
            })
    _write_csv(out_dir / "marking-loso.csv", loso_rows)

    # Section 4: Full semantic group metrics & uncertainty across ALL 9 groups
    sem_group_rows: list[dict[str, Any]] = []
    for rname, pts_r in (("Pass1_Original", pts_p1), ("Adjudicated_Strict", pts_adj_strict)):
        sa_r = [p for p in pts_r if p["audit_set"] == "probability_stratified"]
        sb_r = [p for p in pts_r if p["audit_set"] == "targeted_failure"]
        for gname, gset in SEMANTIC_AUDIT_GROUPS.items():
            for scope_lbl, p_sub, w_flag in (
                ("SetA_HT_Weighted", sa_r, True),
                ("SetA_Unweighted", sa_r, False),
                ("SetB_Targeted_Unweighted", sb_r, False),
                ("Combined_3200_Unweighted", pts_r, False),
            ):
                for va, vb in (("I6", "I0"), ("I6", "I1"), ("I6", "B_original"), ("I0", "B_original")):
                    st = compute_group_recall_and_uncertainty(
                        p_sub, va, vb, gset,
                        label_key="eval_label", weighted=w_flag,
                        n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED,
                        country_by_sid=country_by_sid, all_source_ids=all_sids,
                    )
                    # Add exact Clopper-Pearson for unweighted recall of variant_a
                    cp_lo = cp_hi = ""
                    if (not w_flag) and st["n_pos_pts"] > 0:
                        k_pos = sum(1 for p in p_sub if p["eval_label"] in gset and p[f"{va}_cap"] == "KEEP")
                        lo, hi = clopper_pearson_ci_95(k_pos, int(st["n_pos_pts"]))
                        cp_lo, cp_hi = round(lo, 6), round(hi, 6)
                    sem_group_rows.append({
                        "label_regime": rname,
                        "semantic_group": gname,
                        "scope": scope_lbl,
                        "sampling_nature": "probability" if scope_lbl.startswith("SetA") else ("targeted_nonprobability" if scope_lbl.startswith("SetB") else "mixed_nonprobability"),
                        "comparison": f"{va} - {vb}",
                        **st,
                        "cp95_unweighted_rec_a_lo": cp_lo,
                        "cp95_unweighted_rec_a_hi": cp_hi,
                    })
    _write_csv(out_dir / "semantic-group-metrics.csv", sem_group_rows)

    # -----------------------------------------------------------------------
    # D. Section 3: Original Text Protection Invariant Forensic Audit
    # -----------------------------------------------------------------------
    text_inv_rows: list[dict[str, Any]] = []
    prov_by_sid = {r["sample_id"]: r for r in prov_118}
    imm_i6_by_sid = {r["sample_id"]: r for r in imm_118 if r["variant"] == "I6"}
    for sid in all_sids:
        sv = r118_dir / "viz" / sid
        m_txt = np.asarray(Image.open(sv / "mask_text_orig.png")) > 0
        m_ot1 = np.asarray(Image.open(sv / "mask_other_t1.png")) > 0
        m_fk = np.asarray(Image.open(sv / "mask_final_K.png")) > 0
        m_u0 = np.asarray(Image.open(sv / "mask_ui_orig.png")) > 0
        txt_px = int(m_txt.sum())
        ot1_px = int(m_ot1.sum())
        ot1_loss_png = int((m_ot1 & (~m_fk) & (~m_u0)).sum())
        text_inv_rows.append({
            "sample_id": sid,
            "country": country_by_sid[sid],
            "condition": cond_by_sid[sid],
            "r11_8_csv_P_text_original_px": int(prov_by_sid[sid]["P_text_original"]),
            "r11_8_png_mask_text_orig_px": txt_px,
            "r11_8_text_invariant_status": "VACUOUS_EMPTY_MASK" if txt_px == 0 else "NON_EMPTY",
            "r11_8_csv_P_other_T1_px": int(prov_by_sid[sid]["P_other_T1"]),
            "r11_8_png_mask_other_t1_px": ot1_px,
            "png_other_t1_outside_final_K_px": ot1_loss_png,
            "csv_other_t1_loss_px": int(imm_i6_by_sid[sid]["other_t1_loss_px"]),
            "csv_immutable_release_px": int(imm_i6_by_sid[sid]["immutable_release_px"]),
        })
    _write_csv(out_dir / "text-invariant-audit.csv", text_inv_rows)

    # -----------------------------------------------------------------------
    # E. Section 5: XAI Controlled Replay Re-attribution (All 34 Rows)
    # -----------------------------------------------------------------------
    replay_out: list[dict[str, Any]] = []
    for r in replay_118:
        u0 = _flt(r["u_I0_orig_ctrl"])
        ufc = _flt(r["u_I1_frozen_I0_ctrl"])
        u1 = _flt(r["u_I1_new_ctrl"])
        attr = classify_replay_attribution(
            u0 if math.isfinite(u0) else None,
            ufc if math.isfinite(ufc) else None,
            u1 if math.isfinite(u1) else None,
            r["perm_I0"], r["perm_I1_frozen_ctrl"], r["perm_I1_new_ctrl"],
            iou=_flt(r["iou"]),
            orig_area_px=int(r["orig_area_px"]),
            new_area_px=int(r["new_area_px"]),
        )
        replay_out.append({
            "sample_id": r["sample_id"],
            "actual_pair_executed": "I0_vs_I6_base",
            "r11_8_csv_column_label_bug": "columns_misnamed_I1_actually_I6_base",
            "orig_region_id": r["orig_region_id"],
            "new_region_id": r["new_region_id"],
            "semantic_label": r["semantic_label"],
            "iou": r["iou"],
            "orig_area_px": r["orig_area_px"],
            "new_area_px": r["new_area_px"],
            "u_I0_orig_ctrl": r["u_I0_orig_ctrl"],
            "u_I6base_frozen_I0_ctrl": r["u_I1_frozen_I0_ctrl"],
            "u_I6base_new_ctrl": r["u_I1_new_ctrl"],
            "perm_I0": r["perm_I0"],
            "perm_I6base_frozen_ctrl": r["perm_I1_frozen_ctrl"],
            "perm_I6base_new_ctrl": r["perm_I1_new_ctrl"],
            "r11_8_dominant_driver": r["dominant_driver"],
            "r11_9_numeric_driver": attr["numeric_driver"],
            "delta_total": attr["delta_total"],
            "delta_geometry_only": attr["delta_geometry_only"],
            "delta_control_realization_only": attr["delta_control_realization_only"],
            "actual_permission_flip": attr["actual_permission_flip"],
            "permission_flip_driver": attr["permission_flip_driver"],
            "area_ratio_new_over_orig": attr["area_ratio_new_over_orig"],
            "offset_replay_validity_risk": attr["offset_replay_validity_risk"],
            "offset_risk_reasons": attr["offset_risk_reasons"],
            "reclassified_from_r11_8": (
                (r["dominant_driver"] == "geometry" and attr["numeric_driver"] != "geometry_dominant")
                or (r["dominant_driver"] == "control_realization" and attr["numeric_driver"] != "control_dominant")
            ),
        })
    _write_csv(out_dir / "xai-replay-reattribution.csv", replay_out)

    # -----------------------------------------------------------------------
    # F. Section 6: Scientific Decomposition & Trade-off CSV
    # -----------------------------------------------------------------------
    by_v_slot: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in per_slot:
        by_v_slot[r["variant"]].append(r)

    decomp_rows: list[dict[str, Any]] = []
    for va, vb in (("I6", "B_original"), ("I6", "B_original_32"), ("B_original_32", "B_original"), ("I0", "B_original"), ("I0", "B_original_32"), ("I1", "I0"), ("I6", "I1"), ("I6", "I0")):
        ma = {r["sample_id"]: r for r in by_v_slot[va]}
        mb = {r["sample_id"]: r for r in by_v_slot[vb]}
        dE = np.mean([_flt(ma[s]["E_u0_frac"]) - _flt(mb[s]["E_u0_frac"]) for s in all_sids])
        dL = np.mean([_flt(ma[s]["L_u0_frac"]) - _flt(mb[s]["L_u0_frac"]) for s in all_sids])
        dR = np.mean([_flt(ma[s]["R_u0_frac"]) - _flt(mb[s]["R_u0_frac"]) for s in all_sids])
        dRd = np.mean([_flt(ma[s]["road_editable_frac"]) - _flt(mb[s]["road_editable_frac"]) for s in all_sids if math.isfinite(_flt(ma[s]["road_editable_frac"])) and math.isfinite(_flt(mb[s]["road_editable_frac"]))])
        decomp_rows.append({
            "comparison": f"{va} - {vb}",
            "delta_E_u0_pp": round(dE * 100.0, 4),
            "delta_L_u0_pp": round(dL * 100.0, 4),
            "delta_R_u0_pp": round(dR * 100.0, 4),
            "light_share_of_delta_E_pct": round((dL / dE) * 100.0, 2) if abs(dE) > 1e-6 else "",
            "inpaint_share_of_delta_E_pct": round((dR / dE) * 100.0, 2) if abs(dE) > 1e-6 else "",
            "delta_road_editable_pp": round(dRd * 100.0, 4),
        })
    _write_csv(out_dir / "scientific-decomposition.csv", decomp_rows)

    # -----------------------------------------------------------------------
    # G. Helper lookups for Acceptance Matrix & Figures
    # -----------------------------------------------------------------------
    def _find_ms(regime: str, scope: str, comp: str) -> dict[str, Any]:
        return next(r for r in marking_sens_rows if r["label_regime"] == regime and r["scope"] == scope and r["comparison"] == comp)

    def _find_sg(regime: str, grp: str, scope: str, comp: str) -> dict[str, Any]:
        return next(r for r in sem_group_rows if r["label_regime"] == regime and r["semantic_group"] == grp and r["scope"] == scope and r["comparison"] == comp)

    # Acceptance matrix (9 hard gates + 6 research targets strictly vs preregistration!)
    mk_p1 = _find_ms("Pass1_Original", "SetA_HT_Weighted", "I6 - I0")
    mk_adj = _find_ms("Adjudicated_Strict", "SetA_HT_Weighted", "I6 - I0")
    mk_p2 = _find_ms("Pass2_Replace_640", "SetA_HT_Weighted", "I6 - I0")
    th_ht_p1 = _find_sg("Pass1_Original", "thin", "SetA_HT_Weighted", "I6 - I0")
    th_ht_adj = _find_sg("Adjudicated_Strict", "thin", "SetA_HT_Weighted", "I6 - I0")
    th_cmb_p1 = _find_sg("Pass1_Original", "thin", "Combined_3200_Unweighted", "I6 - I0")
    th_cmb_adj = _find_sg("Adjudicated_Strict", "thin", "Combined_3200_Unweighted", "I6 - I0")

    # CPU runtime check
    cpu_mean_s = float(np.mean([_flt(r["total_stage1_new_cpu_s"]) for r in rt_118])) + 0.2399
    cpu_h_1323 = cpu_mean_s * 1323.0 / 3600.0

    # Determine honest verdicts for marking NI and thin
    mk_adj_lo_pp = _flt(mk_adj["src_boot_ci95_lo"]) * 100.0
    mk_adj_d_pp = _flt(mk_adj["delta_a_minus_b"]) * 100.0
    mk_p1_lo_pp = _flt(mk_p1["src_boot_ci95_lo"]) * 100.0
    mk_verdict = (
        "PASS" if (mk_adj_lo_pp >= -3.0 and mk_p1_lo_pp >= -3.0 and _flt(mk_adj["source_ess"]) >= 15.0)
        else "UNDERPOWERED_INCONCLUSIVE"
    )
    th_ht_d_pp = _flt(th_ht_adj["delta_a_minus_b"]) * 100.0
    th_ht_ess = _flt(th_ht_adj["source_ess"])
    th_verdict = (
        "PASS" if (th_ht_d_pp >= 5.0 and _flt(th_ht_adj["src_boot_ci95_lo"]) * 100.0 > 0.0)
        else "ESTIMATOR_AMBIGUOUS_AND_UNDERPOWERED_ON_SETA"
    )

    acc_rows = [
        # 9 Hard Engineering Gates
        {"category": "Hard_Gate", "id": "HG1", "criterion": "Exact 160 unique validation sources", "prereg_target": "160", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "160 unique unseen sources verified (63/63 countries, 40/40/40/40 conditions)"},
        {"category": "Hard_Gate", "id": "HG2", "criterion": "Development-40 overlap", "prereg_target": "0", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 overlap with Dev-40 verified"},
        {"category": "Hard_Gate", "id": "HG3", "criterion": "Validation/Test split leakage", "prereg_target": "0", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 val/test sources (100% train split)"},
        {"category": "Hard_Gate", "id": "HG4", "criterion": "Mandatory evaluations (4 x 160)", "prereg_target": "640", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "640 mandatory + 160 B_original_32 (note: B_original_32 lacks point-level audit column)"},
        {"category": "Hard_Gate", "id": "HG5", "criterion": "Existing U0 preservation loss (px)", "prereg_target": "0 px", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 px U0 loss across 480/480 checks (caveat: 10px gap outside U0 at bottom-right exists in Stage 0)"},
        {"category": "Hard_Gate", "id": "HG6", "criterion": "Independent immutable T1 loss (px)", "prereg_target": "0 px", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 px loss across 437,081 P_other_T1 px (62/160 sources verified directly from PNG masks)"},
        {"category": "Hard_Gate", "id": "HG7", "criterion": "Original text protection loss (px)", "prereg_target": "0 px", "r11_8_status": "PASS", "r11_9_status": "VACUOUS_UNVERIFIED_DIRECTLY", "r11_9_evidence": "BUG CONFIRMED: scripts/refinement_round11_8.py:259 used underscore set matching 0/160 sources (mask_text_orig empty 160/160). Indirectly subsumed by P_other_T1 (0/437,081 px loss), but dedicated text-subset audit is vacuous; OCR OFF & n=2 text audit pts."},
        {"category": "Hard_Gate", "id": "HG8", "criterion": "Stale XAI cache reuse", "prereg_target": "0", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 stale XAI reuse (content-addressed SHA-256 key per RGB + masks + controls)"},
        {"category": "Hard_Gate", "id": "HG9", "criterion": "Core pipeline files modified", "prereg_target": "0", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "0 core pipeline files modified"},
        # 6 Research Targets
        {"category": "Research_Target", "id": "RT1", "criterion": "Global Editable gain I6 - B_original (Omega\\U0)", "prereg_target": ">= +8.0 pp", "r11_8_status": "PASS", "r11_9_status": "PASS_WITH_CAVEAT", "r11_9_evidence": "+12.56 pp [+10.63, +14.67], p_H=0.0003. Caveat: 66.5% (+8.36 pp) is Light-only (weak Stage 3 impact); Stage 1 vs 32-ctrl split (83.4%/16.6%) lacks factorial cell I6_8ctrl."},
        {"category": "Research_Target", "id": "RT2", "criterion": "Road Editable gain I6 - I0", "prereg_target": ">= +5.0 pp", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": "+7.91 pp (57.39% -> 65.30%), p_H=0.0026; note I1 already achieves +8.55 pp (65.94%)."},
        {"category": "Research_Target", "id": "RT3", "criterion": "Road Keep CC density reduction I6 vs I0", "prereg_target": ">= 25.0% reduction", "r11_8_status": "MISS", "r11_9_status": "MISS", "r11_9_evidence": "-7.2% (-41.32 CC/MP, p_H=0.6596); missed -25% target (21.0% Dev-40 retention)."},
        {"category": "Research_Target", "id": "RT4", "criterion": "Marking recall non-inferiority I6 vs I0 (margin -3.0 pp)", "prereg_target": "delta >= -3.0 pp (with CI check)", "r11_8_status": "PASS", "r11_9_status": mk_verdict, "r11_9_evidence": f"Set A HT: Pass-1={_flt(mk_p1['delta_a_minus_b'])*100:+.2f} pp (CI [{mk_p1_lo_pp:+.2f}, {_flt(mk_p1['src_boot_ci95_hi'])*100:+.2f}], src_ESS={mk_p1['source_ess']}); Pass-2_640={_flt(mk_p2['delta_a_minus_b'])*100:+.2f} pp; Adjudicated_Strict={mk_adj_d_pp:+.2f} pp (CI [{mk_adj_lo_pp:+.2f}, {_flt(mk_adj['src_boot_ci95_hi'])*100:+.2f}], src_ESS={mk_adj['source_ess']}). CI lower bound breaches -3.0 pp -> UNDERPOWERED/INCONCLUSIVE per acceptance-criteria.json line 28!"},
        {"category": "Research_Target", "id": "RT5", "criterion": "Thin-structure recall improvement I6 vs I0", "prereg_target": ">= +5.0 pp (estimator unspecified in prereg)", "r11_8_status": "PASS", "r11_9_status": th_verdict, "r11_9_evidence": f"Prereg did NOT specify Set A HT vs Combined. Combined unweighted (targeted, non-probability): Pass-1 +43.24 pp / Adj {_flt(th_cmb_adj['delta_a_minus_b'])*100:+.2f} pp. Probability Set A HT: Pass-1 {_flt(th_ht_p1['delta_a_minus_b'])*100:+.2f} pp (src_ESS={th_ht_p1['source_ess']}) / Adj {th_ht_d_pp:+.2f} pp (CI [{_flt(th_ht_adj['src_boot_ci95_lo'])*100:+.2f}, {_flt(th_ht_adj['src_boot_ci95_hi'])*100:+.2f}], src_ESS={th_ht_ess}). Cannot generalize Combined to population."},
        {"category": "Research_Target", "id": "RT6", "criterion": "Stage 1 incremental CPU cost (1,323 sources)", "prereg_target": "<= 3.0 CPU-h", "r11_8_status": "PASS", "r11_9_status": "PASS", "r11_9_evidence": f"{cpu_h_1323:.3f} CPU-h ({cpu_mean_s:.3f} s/img including OpenCV LSD)."},
    ]
    _write_csv(out_dir / "acceptance-matrix.csv", acc_rows)

    # -----------------------------------------------------------------------
    # H. Render Native Crops for Adjudication (144) & Safety Regressions (all)
    # -----------------------------------------------------------------------
    rgb_cache: dict[str, np.ndarray] = {}
    klr_cache: dict[tuple[str, str], np.ndarray] = {}

    def _get_rgb(sid: str) -> np.ndarray:
        if sid not in rgb_cache:
            if len(rgb_cache) > 25:
                rgb_cache.clear()
            rgb_cache[sid] = np.asarray(Image.open(r118_dir / "viz" / sid / "orig_X.jpg").convert("RGB"))
        return rgb_cache[sid]

    def _get_klr(sid: str, var: str) -> np.ndarray:
        ck = (sid, var)
        if ck not in klr_cache:
            if len(klr_cache) > 40:
                klr_cache.clear()
            klr_cache[ck] = np.asarray(Image.open(r118_dir / "viz" / sid / f"{var}_klr.jpg").convert("RGB"))
        return klr_cache[ck]

    # 1. Adjudication 3-scale RGB crops + 4-variant KLR crops
    for r in adj_ledger:
        sid, px, py = r["sample_id"], int(r["x"]), int(r["y"])
        im = _get_rgb(sid)
        strip = Image.new("RGB", (488, 174), (16, 20, 28))
        dr = ImageDraw.Draw(strip)
        dr.text((8, 4), f"{r['adj_id']} | 80px Zoom (left) | 180px Mid (center) | 480px Wide (right)", fill=(235, 240, 250))
        strip.paste(_crop_with_crosshair(im, px, py, 80, 152), (6, 20))
        strip.paste(_crop_with_crosshair(im, px, py, 180, 152), (168, 20))
        strip.paste(_crop_with_crosshair(im, px, py, 480, 152), (330, 20))
        strip.save(crop_adj_dir / f"{r['adj_id']}_rgb.jpg", quality=90)

        kstrip = Image.new("RGB", (624, 174), (16, 20, 28))
        dk = ImageDraw.Draw(kstrip)
        for idx_v, v in enumerate(("B_original", "I0", "I1", "I6")):
            dk.text((6 + idx_v * 155, 4), f"{v}: {r[f'{v}_cap']}", fill=(255, 235, 130))
            kstrip.paste(_crop_with_crosshair(_get_klr(sid, v), px, py, 180, 148), (6 + idx_v * 155, 22))
        kstrip.save(crop_adj_dir / f"{r['adj_id']}_klr.jpg", quality=86)

    # 2. Safety Regression crops (all regressions across B_original / I0 / I1)
    for r in reg_register:
        sid, pti, px, py = r["sample_id"], int(r["point_index"]), int(r["x"]), int(r["y"])
        im = _get_rgb(sid)
        fname = f"{sid}_p{pti:02d}_strip.jpg"
        canvas = Image.new("RGB", (936, 182), (14, 18, 26))
        dr = ImageDraw.Draw(canvas)
        panels = [
            ("Orig 80px", _crop_with_crosshair(im, px, py, 80, 148)),
            ("Orig 360px", _crop_with_crosshair(im, px, py, 360, 148)),
            (f"B_orig: {r['B_original_cap']}", _crop_with_crosshair(_get_klr(sid, "B_original"), px, py, 180, 148)),
            (f"I0: {r['I0_cap']}", _crop_with_crosshair(_get_klr(sid, "I0"), px, py, 180, 148)),
            (f"I1: {r['I1_cap']}", _crop_with_crosshair(_get_klr(sid, "I1"), px, py, 180, 148)),
            (f"I6: {r['I6_cap']}", _crop_with_crosshair(_get_klr(sid, "I6"), px, py, 180, 148)),
        ]
        for idx_p, (ttl, pim) in enumerate(panels):
            dr.text((8 + idx_p * 155, 5), ttl, fill=(245, 240, 150) if idx_p >= 2 else (210, 230, 255))
            canvas.paste(pim, (6 + idx_p * 155, 26))
        canvas.save(crop_reg_dir / fname, quality=88)

    # -----------------------------------------------------------------------
    # I. Generate 5 High-Resolution Diagnostic Figures
    # -----------------------------------------------------------------------
    if not skip_figures:
        _make_figures(fig_dir, sem_group_rows, marking_sens_rows, replay_out, decomp_rows, by_v_slot, all_sids)

    # -----------------------------------------------------------------------
    # J. Generate Offline Interactive HTML Galleries (ZERO CDN!)
    # -----------------------------------------------------------------------
    _build_galleries(out_dir, adj_ledger, reg_register, adj_agree, acc_rows)

    summary = {
        "n_adjudicated": len(adj_ledger),
        "adj_agree": adj_agree,
        "n_reg_register": len(reg_register),
        "reg_vs_B_orig_p1": sum(1 for r in reg_register if r["reg_vs_B_original"] and r["pass1_label"] in CRITICAL_GEO_LABELS),
        "reg_vs_B_orig_adj_confirmed": sum(1 for r in reg_register if r["reg_vs_B_original"] and r["adjudicated_label"] in CRITICAL_GEO_LABELS),
        "mk_p1_delta_pp": round(_flt(mk_p1["delta_a_minus_b"]) * 100.0, 2),
        "mk_p2_delta_pp": round(_flt(mk_p2["delta_a_minus_b"]) * 100.0, 2),
        "mk_adj_delta_pp": round(mk_adj_d_pp, 2),
        "mk_adj_ci95_pp": [round(mk_adj_lo_pp, 2), round(_flt(mk_adj["src_boot_ci95_hi"]) * 100.0, 2)],
        "replay_numeric_counts": dict(Counter(r["r11_9_numeric_driver"] for r in replay_out)),
        "replay_perm_flip_counts": dict(Counter(r["permission_flip_driver"] for r in replay_out)),
    }
    (out_dir / "audit-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r11.9] DONE!", json.dumps(summary, indent=2), flush=True)
    return summary


def _make_figures(
    fig_dir: Path,
    sem_group_rows: list[dict[str, Any]],
    marking_sens_rows: list[dict[str, Any]],
    replay_out: list[dict[str, Any]],
    decomp_rows: list[dict[str, Any]],
    by_v_slot: dict[str, list[dict[str, str]]],
    all_sids: list[str],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Production (B_original) vs I0 / I1 / I6 Final KEEP Recall across Semantic Groups (Set A HT, Pass-1 vs Adjudicated)
    grps = ["all_critical", "marking", "vehicle_person", "thin", "navigation_ui", "other_ui", "other_protected"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, rname, ttl in ((axes[0], "Pass1_Original", "Pass-1 Original (R11.8)"), (axes[1], "Adjudicated_Strict", "Dual Blind Adjudicated (R11.9)")):
        x = np.arange(len(grps))
        w = 0.20
        for off, var, col in ((-1.5, "B_original", "#334155"), (-0.5, "I0", "#3b82f6"), (0.5, "I1", "#f59e0b"), (1.5, "I6", "#10b981")):
            vals = []
            for g in grps:
                row = next((r for r in sem_group_rows if r["label_regime"] == rname and r["semantic_group"] == g and r["scope"] == "SetA_HT_Weighted" and r["comparison"] == "I6 - B_original"), None)
                if var == "I6":
                    v = _flt(row["recall_a"]) * 100.0 if row else float("nan")
                elif var == "B_original":
                    v = _flt(row["recall_b"]) * 100.0 if row else float("nan")
                else:
                    r2 = next((r for r in sem_group_rows if r["label_regime"] == rname and r["semantic_group"] == g and r["scope"] == "SetA_HT_Weighted" and r["comparison"] == f"I6 - {var}"), None)
                    v = _flt(r2["recall_b"]) * 100.0 if r2 else float("nan")
                vals.append(v if math.isfinite(v) else 0.0)
            ax.bar(x + off * w, vals, width=w, label=var, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("_", "\n") for g in grps], fontsize=8.5)
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Set A HT Final KEEP Recall (%)")
    axes[1].legend(loc="lower right", ncol=2)
    fig.suptitle("Round 11.9 — Production (B_original) vs I0 / I1 / I6 Final KEEP Recall (Set A Probability HT)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_production_safety_transitions.png", dpi=160)
    plt.close(fig)

    # Fig 2: Marking Sensitivity & Label Uncertainty (I6 - I0 Set A HT Recall with 95% Source-Clustered CI & -3.0 pp NI Margin)
    reg_order = [
        ("Pass1_Original", "Pass-1\n(R11.8)"),
        ("Pass1_Flip_VC33_Only", "Flip V-C33#6\nOnly"),
        ("Pass2_Replace_640", "Pass-2\n(640 Sub)"),
        ("Adjudicated_Strict", "Blind Adj.\n(Strict)"),
        ("Adjudicated_Ambiguous_As_Marking", "Adj. Amb=\nMarking"),
        ("Adjudicated_Ambiguous_As_Background", "Adj. Amb=\nBackground"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ys = np.arange(len(reg_order))
    for i, (rk, rlbl) in enumerate(reg_order):
        r = next(x for x in marking_sens_rows if x["label_regime"] == rk and x["scope"] == "SetA_HT_Weighted" and x["comparison"] == "I6 - I0")
        d = _flt(r["delta_a_minus_b"]) * 100.0
        lo = _flt(r["src_boot_ci95_lo"]) * 100.0
        hi = _flt(r["src_boot_ci95_hi"]) * 100.0
        l_lo = _flt(r["loso_delta_min"]) * 100.0
        l_hi = _flt(r["loso_delta_max"]) * 100.0
        col = "#dc2626" if d < -3.0 else ("#d97706" if lo < -3.0 else "#16a34a")
        ax.plot([lo, hi], [i, i], color=col, lw=3.0, label="95% Source-Clustered Bootstrap CI" if i == 0 else None)
        ax.plot([l_lo, l_hi], [i + 0.18, i + 0.18], color="#475569", lw=1.6, ls="--", label="LOSO Range" if i == 0 else None)
        ax.scatter([d], [i], color=col, s=65, zorder=5)
        ax.text(hi + 0.8, i, f"{d:+.2f} pp  [{lo:+.1f}, {hi:+.1f}]  (srcESS={r['source_ess']})", va="center", fontsize=8.5)
    ax.axvline(-3.0, color="#dc2626", lw=1.8, ls=":", label="Pre-registered NI margin (-3.0 pp)")
    ax.axvline(0.0, color="#0f172a", lw=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[1] for x in reg_order])
    ax.invert_yaxis()
    ax.set_xlabel("Paired Delta: I6 − I0 Set A HT Marking Recall (pp)")
    ax.set_xlim(-50, 56)
    ax.set_title("Round 11.9 — Road Marking Non-Inferiority Sensitivity & Label Uncertainty (Seed=118042, B=10,000)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_marking_sensitivity_and_vc33.png", dpi=160)
    plt.close(fig)

    # Fig 3: Semantic Group Uncertainty — Source ESS, Top-1/Top-5 Weight Share, & Thin Set A HT vs Combined
    g_list = ["all_critical", "marking", "vehicle_person", "thin", "navigation_ui", "other_ui", "other_protected"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    ess_s, top1_s, top5_s = [], [], []
    for g in g_list:
        r = next(x for x in sem_group_rows if x["label_regime"] == "Adjudicated_Strict" and x["semantic_group"] == g and x["scope"] == "SetA_HT_Weighted" and x["comparison"] == "I6 - I0")
        ess_s.append(_flt(r["source_ess"], 0.0))
        top1_s.append(_flt(r["top1_weight_share"], 0.0) * 100.0)
        top5_s.append(_flt(r["top5_weight_share"], 0.0) * 100.0)
    xg = np.arange(len(g_list))
    ax1.bar(xg, ess_s, color="#2563eb", alpha=0.88)
    ax1.axhline(15.0, color="#dc2626", ls="--", lw=1.2, label="Heuristic power floor (ESS=15)")
    for i, v in enumerate(ess_s):
        ax1.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=8.5)
    ax1.set_xticks(xg); ax1.set_xticklabels([g.replace("_", "\n") for g in g_list], fontsize=8.5)
    ax1.set_ylabel("Source-Level Effective Sample Size (ESS)")
    ax1.set_title("Set A HT Positive Source ESS (Adjudicated)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.bar(xg - 0.18, top1_s, width=0.35, color="#ef4444", label="Top-1 Source Share (%)")
    ax2.bar(xg + 0.18, top5_s, width=0.35, color="#f59e0b", label="Top-5 Sources Share (%)")
    for i, (t1, t5) in enumerate(zip(top1_s, top5_s)):
        ax2.text(i - 0.18, t1 + 1.2, f"{t1:.0f}%", ha="center", fontsize=7.5)
        ax2.text(i + 0.18, t5 + 1.2, f"{t5:.0f}%", ha="center", fontsize=7.5)
    ax2.set_xticks(xg); ax2.set_xticklabels([g.replace("_", "\n") for g in g_list], fontsize=8.5)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Share of Total HT Positive Weight (%)")
    ax2.set_title("Weight Concentration (Top-1 & Top-5 Sources)", fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, fontsize=8)
    fig.suptitle("Round 11.9 — Statistical Power & Weight Concentration Diagnostics (Set A Probability Audit)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_semantic_group_uncertainty_ess.png", dpi=160)
    plt.close(fig)

    # Fig 4: XAI Controlled Replay Re-attribution (R11.8 flawed vs R11.9 5-way numeric vs Actual Permission Flip)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    c_old = Counter(r["r11_8_dominant_driver"] for r in replay_out)
    c_num = Counter(r["r11_9_numeric_driver"] for r in replay_out)
    c_flp = Counter(r["permission_flip_driver"] for r in replay_out if str(r["actual_permission_flip"]).strip().lower() == "true")

    k1 = ["geometry", "control_realization", "missing_u"]
    axes[0].bar(k1, [c_old.get(k, 0) for k in k1], color=["#2563eb", "#f59e0b", "#64748b"])
    axes[0].set_title("R11.8 Flawed Attribution\n(All 34 Rows; >= Bug)", fontweight="bold")
    for i, k in enumerate(k1):
        axes[0].text(i, c_old.get(k, 0) + 0.4, str(c_old.get(k, 0)), ha="center", fontweight="bold")
    axes[0].set_ylim(0, 26)
    axes[0].set_ylabel("Regions (n)")

    k2 = ["geometry_dominant", "control_dominant", "mixed_tie", "no_effect", "missing_invalid_u"]
    lbl2 = ["Geom\ndom.", "Ctrl\ndom.", "Mixed/\ntie", "No effect\n(0/0)", "Missing\nu"]
    axes[1].bar(lbl2, [c_num.get(k, 0) for k in k2], color=["#2563eb", "#f59e0b", "#a855f7", "#94a3b8", "#64748b"])
    axes[1].set_title("R11.9 Corrected Numeric Driver\n(All 34 Rows)", fontweight="bold")
    for i, k in enumerate(k2):
        axes[1].text(i, c_num.get(k, 0) + 0.4, str(c_num.get(k, 0)), ha="center", fontweight="bold")
    axes[1].set_ylim(0, 26)

    k3 = ["flip_by_geometry_only", "flip_by_control_only", "flip_under_missing_u"]
    lbl3 = ["Flip by\nGeom only", "Flip by\nCtrl only", "Flip under\nMissing u"]
    axes[2].bar(lbl3, [c_flp.get(k, 0) for k in k3], color=["#1d4ed8", "#d97706", "#475569"])
    axes[2].set_title(f"Actual Permission Flips Only\n(n={sum(c_flp.values())} of 34 Rows)", fontweight="bold")
    for i, k in enumerate(k3):
        axes[2].text(i, c_flp.get(k, 0) + 0.4, str(c_flp.get(k, 0)), ha="center", fontweight="bold")
    axes[2].set_ylim(0, 16)
    fig.suptitle("Round 11.9 — XAI Controlled Replay Audit: Fixing the 0/0 >= Bug & Separating Permission Flips", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_xai_replay_reattribution.png", dpi=160)
    plt.close(fig)

    # Fig 5: Light vs Inpaint Decomposition & Coverage vs Preservation Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    vs = ["B_original", "B_original_32", "I0", "I1", "I6"]
    ls = [np.mean([_flt(r["L_u0_frac"]) * 100.0 for r in by_v_slot[v]]) for v in vs]
    rs = [np.mean([_flt(r["R_u0_frac"]) * 100.0 for r in by_v_slot[v]]) for v in vs]
    x = np.arange(len(vs))
    ax1.bar(x, ls, label="Light-only (L)", color="#60a5fa")
    ax1.bar(x, rs, bottom=ls, label="Inpaint (R)", color="#10b981")
    for i, (lv, rv) in enumerate(zip(ls, rs)):
        ax1.text(i, lv / 2, f"L={lv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax1.text(i, lv + rv / 2, f"R={rv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax1.text(i, lv + rv + 1.0, f"E={lv+rv:.2f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax1.set_xticks(x); ax1.set_xticklabels(vs)
    ax1.set_ylim(0, 70)
    ax1.set_ylabel("Share of Non-UI Image Area (%)")
    ax1.set_title("Editable Gain Breakdown (66.5% Light vs 33.5% Inpaint)", fontweight="bold")
    ax1.legend(loc="upper left")

    # Trade-off scatter: Editable E_u0 vs All_Critical Set A HT Keep Recall (Pass-1 & Adjudicated)
    for rname, marker, ls_st, lbl_s in (("Pass1_Original", "o", "-", "Pass-1 Original"), ("Adjudicated_Strict", "s", "--", "Blind Adjudicated")):
        xs_t, ys_t = [], []
        for v in ("B_original", "I0", "I1", "I6"):
            eu = np.mean([_flt(r["E_u0_frac"]) * 100.0 for r in by_v_slot[v]])
            if v == "I6":
                rec = _flt(next(r for r in sem_group_rows if r["label_regime"] == rname and r["semantic_group"] == "all_critical" and r["scope"] == "SetA_HT_Weighted" and r["comparison"] == "I6 - B_original")["recall_a"]) * 100.0
            else:
                rec = _flt(next(r for r in sem_group_rows if r["label_regime"] == rname and r["semantic_group"] == "all_critical" and r["scope"] == "SetA_HT_Weighted" and r["comparison"] == f"I6 - {v}")["recall_b"]) * 100.0
            xs_t.append(eu); ys_t.append(rec)
            if rname == "Adjudicated_Strict":
                ax2.annotate(v, (eu, rec), textcoords="offset points", xytext=(6, 4), fontweight="bold", fontsize=8.5)
        ax2.plot(xs_t, ys_t, marker=marker, ls=ls_st, lw=2.0, markersize=7, label=lbl_s)
    ax2.set_xlabel("Editable Coverage E_u0 (%)")
    ax2.set_ylabel("All Critical Geo Set A HT Final KEEP Recall (%)")
    ax2.set_title("Coverage vs Critical Geographic Preservation Trade-off", fontweight="bold")
    ax2.legend(loc="lower left")
    fig.suptitle("Round 11.9 — Scientific Interpretation: Light-Dominated Gain & Coverage–Safety Trade-off", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_light_vs_inpaint_and_tradeoff.png", dpi=160)
    plt.close(fig)


def _build_galleries(
    out_dir: Path,
    adj_ledger: list[dict[str, Any]],
    reg_register: list[dict[str, Any]],
    adj_agree: dict[str, Any],
    acc_rows: list[dict[str, Any]],
) -> None:
    css = """
    body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:18px 24px}
    h1,h2{color:#f8fafc;margin:0 0 10px} a{color:#38bdf8;text-decoration:none} a:hover{text-decoration:underline}
    .bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#1e293b;padding:12px;border-radius:10px;margin:12px 0}
    select,input,button{background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:6px 10px;font-size:13px}
    button{cursor:pointer;background:#2563eb;border-color:#3b82f6;font-weight:600}
    button.sec{background:#334155;border-color:#475569}
    .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(540px,1fr));gap:14px}
    .card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px}
    .card.amb{border-color:#f59e0b} .card.high{border-color:#ef4444}
    .meta{font-size:12.5px;line-height:1.5;margin-top:8px;color:#cbd5e1}
    .badge{display:inline-block;padding:2px 7px;border-radius:99px;font-size:11px;font-weight:700;margin-right:4px}
    .b-red{background:#7f1d1d;color:#fecaca} .b-amb{background:#78350f;color:#fde68a}
    .b-grn{background:#14532d;color:#bbf7d0} .b-blu{background:#1e3a8a;color:#bfdbfe}
    img{width:100%;height:auto;border-radius:6px;border:1px solid #334155;margin-top:6px;cursor:zoom-in}
    .modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.9);z-index:99;justify-content:center;align-items:center;padding:20px}
    .modal img{max-width:96vw;max-height:92vh;width:auto;cursor:zoom-out}
    .hidden{display:none}
    table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}
    th,td{border:1px solid #334155;padding:6px 8px;text-align:left} th{background:#1e293b}
    """

    # 1. Adjudication Gallery (with Blind Mode toggle so user can review uncertain points WITHOUT seeing labels first!)
    adj_json = json.dumps(adj_ledger, ensure_ascii=False)
    adj_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>GeoCERA R11.9 — Blind Adjudication & Disagreement Gallery (144 Points)</title>
<style>{css}</style></head><body>
<h1>GeoCERA Round 11.9 — Annotation Disagreement & Blind Adjudication Gallery (144 Points)</h1>
<p><a href="index.html">← Hub R11.9</a> | <a href="safety-regression-gallery.html">Safety Regression Gallery →</a> |
Dual AI Blind Panel Alpha vs Beta: Fine κ = <b>{adj_agree['alpha_beta_fine_kappa']}</b>, Group κ = <b>{adj_agree['alpha_beta_group_kappa']}</b>,
Confirmed = <b>{adj_agree['n_confirmed_exact'] + adj_agree['n_confirmed_group']}</b>,
<span class="badge b-amb">AMBIGUOUS_FOR_HUMAN_REVIEW = {adj_agree['n_ambiguous_human_review']}</span>
(AI blind adjudication ≠ human ground truth; hãy dùng nút <b>Blind Review Mode</b> bên dưới để kiểm tra thủ công không bị mớm nhãn).</p>
<div class="bar">
  <label>Trạng thái: <select id="fStatus"><option value="ALL">Tất cả (144)</option><option value="AMBIGUOUS_FOR_HUMAN_REVIEW">Cần người kiểm tra (AMBIGUOUS)</option><option value="CONFIRMED_EXACT">Confirmed Exact</option><option value="CONFIRMED_GROUP">Confirmed Group</option></select></label>
  <label>Lý do chọn: <select id="fReason"><option value="ALL">Tất cả</option><option value="double_marking_disagree">Marking Disagreement (19)</option><option value="double_critical_disagree">Critical Disagreement (94)</option><option value="crit_reg_vs_B_original">Reg vs B_original (23)</option><option value="crit_reg_vs_I0">Reg vs I0 (12)</option><option value="top_weight_setA_marking">Top Weight Set A Marking</option><option value="top_weight_A4_released">Top Weight A4 Released</option></select></label>
  <input id="fSearch" placeholder="Tìm ADJ_ID / sample_id / label..." size="24">
  <button id="btnBlind">Bật Blind Review Mode (Ẩn nhãn & KLR)</button>
  <span id="cnt"></span>
</div>
<div id="grid" class="grid"></div>
<div id="modal" class="modal" onclick="this.style.display='none'"><img id="mimg" src=""></div>
<script>
const DATA = {adj_json};
let blindMode = false;
function zoom(src){{ document.getElementById('mimg').src=src; document.getElementById('modal').style.display='flex'; }}
function render(){{
  const fs = document.getElementById('fStatus').value;
  const fr = document.getElementById('fReason').value;
  const q = document.getElementById('fSearch').value.trim().toLowerCase();
  const list = DATA.filter(r => {{
    if (fs !== 'ALL' && r.adjudication_status !== fs) return false;
    if (fr !== 'ALL' && !r.selection_reasons.includes(fr)) return false;
    if (q && !(r.adj_id.toLowerCase().includes(q) || r.sample_id.toLowerCase().includes(q) || r.pass1_label.toLowerCase().includes(q) || r.pass2_label.toLowerCase().includes(q) || r.adjudicated_label.toLowerCase().includes(q))) return false;
    return true;
  }});
  document.getElementById('cnt').textContent = `Hiển thị ${{list.length}} / ${{DATA.length}} điểm`;
  const g = document.getElementById('grid');
  g.innerHTML = list.map(r => {{
    const cls = r.needs_human_review ? 'card amb' : 'card';
    const stBadge = r.needs_human_review ? '<span class="badge b-amb">HUMAN REVIEW</span>' : `<span class="badge b-grn">${{r.adjudication_status}}</span>`;
    const metaHtml = blindMode
      ? `<div class="meta"><b>${{r.adj_id}}</b> — Chế độ mù đang bật (nhấn tắt để xem Pass-1 / Pass-2 / Alpha / Beta / Permissions).</div>`
      : `<div class="meta">
          <b>${{r.adj_id}}</b> | <b>${{r.sample_id}}#${{r.point_index}}</b> (${{r.country}}, ${{r.condition}}) (${{r.x}},${{r.y}}) | w=<b>${{r.point_pixel_weight || 'targ'}}</b> ${{stBadge}}<br>
          <b>Pass-1:</b> ${{r.pass1_label}} | <b>Pass-2:</b> ${{r.pass2_label || '—'}} | <b>Adj:</b> <b>${{r.adjudicated_label}}</b><br>
          <b>Alpha:</b> ${{r.alpha_label}} (${{r.alpha_conf}}) — <i>${{r.alpha_note}}</i><br>
          <b>Beta:</b> ${{r.beta_label}} (${{r.beta_conf}}) — <i>${{r.beta_note}}</i><br>
          <b>Perms:</b> B=${{r.B_original_cap}} | I0=${{r.I0_cap}} | I1=${{r.I1_cap}} | I6=${{r.I6_cap}} | <b>Tags:</b> ${{r.selection_reasons}}
         </div>`;
    const klrImg = blindMode ? '' : `<img src="crops/adj/${{r.adj_id}}_klr.jpg" loading="lazy" onclick="zoom(this.src)" alt="${{r.adj_id}} KLR">`;
    return `<div class="${{cls}}"><img src="crops/adj/${{r.adj_id}}_rgb.jpg" loading="lazy" onclick="zoom(this.src)" alt="${{r.adj_id}} RGB">${{klrImg}}${{metaHtml}}</div>`;
  }}).join('');
}}
document.getElementById('fStatus').onchange = render;
document.getElementById('fReason').onchange = render;
document.getElementById('fSearch').oninput = render;
document.getElementById('btnBlind').onclick = () => {{
  blindMode = !blindMode;
  document.getElementById('btnBlind').textContent = blindMode ? 'Tắt Blind Review Mode (Hiện nhãn & KLR)' : 'Bật Blind Review Mode (Ẩn nhãn & KLR)';
  render();
}};
render();
</script></body></html>"""
    (out_dir / "adjudication-gallery.html").write_text(adj_html, encoding="utf-8")

    # 2. Safety Regression Gallery (ALL regressions vs B_original / I0 / I1)
    reg_json = json.dumps(reg_register, ensure_ascii=False)
    reg_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>GeoCERA R11.9 — Production & Baseline Safety Regression Gallery</title>
<style>{css} .grid{{grid-template-columns:1fr;}}</style></head><body>
<h1>GeoCERA Round 11.9 — Safety Regression Gallery (I6 vs B_original, I0, I1)</h1>
<p><a href="index.html">← Hub R11.9</a> | <a href="adjudication-gallery.html">Adjudication Gallery →</a> |
Hiển thị toàn bộ <b>{len(reg_register)}</b> điểm hồi quy địa lý quan trọng (mọi chuyển trạng thái bất lợi đối với <code>B_original</code>, <code>I0</code> hoặc <code>I1</code>), kèm ảnh gốc 80px/360px, 4 bản đồ quyền KLR và phân định nguyên nhân (segmentation / protection / XAI / UI gap / routing / nhãn bất đồng).</p>
<div class="bar">
  <label>So sánh: <select id="fComp"><option value="ALL">Tất cả ({len(reg_register)})</option><option value="B">Hồi quy vs B_original</option><option value="I0">Hồi quy vs I0</option><option value="I1">Hồi quy vs I1</option></select></label>
  <label>Mức độ: <select id="fSev"><option value="ALL">Tất cả</option><option value="HIGH_INPAINT">HIGH_INPAINT</option><option value="MODERATE_LIGHT">MODERATE_LIGHT</option></select></label>
  <label>Nhóm: <select id="fGrp"><option value="ALL">Tất cả</option><option value="marking">marking</option><option value="vehicle_person">vehicle_person</option><option value="thin">thin</option><option value="navigation_ui">navigation_ui</option><option value="other_ui">other_ui</option><option value="other_protected">other_protected</option></select></label>
  <span id="cnt"></span>
</div>
<div id="grid" class="grid"></div>
<div id="modal" class="modal" onclick="this.style.display='none'"><img id="mimg" src=""></div>
<script>
const DATA = {reg_json};
function zoom(src){{ document.getElementById('mimg').src=src; document.getElementById('modal').style.display='flex'; }}
function render(){{
  const fc = document.getElementById('fComp').value;
  const fs = document.getElementById('fSev').value;
  const fg = document.getElementById('fGrp').value;
  const list = DATA.filter(r => {{
    if (fc === 'B' && !r.reg_vs_B_original) return false;
    if (fc === 'I0' && !r.reg_vs_I0) return false;
    if (fc === 'I1' && !r.reg_vs_I1) return false;
    if (fs !== 'ALL' && r.severity_I6 !== fs) return false;
    if (fg !== 'ALL' && r.pass1_group !== fg) return false;
    return true;
  }});
  document.getElementById('cnt').textContent = `Hiển thị ${{list.length}} / ${{DATA.length}} trường hợp`;
  document.getElementById('grid').innerHTML = list.map(r => {{
    const pti = String(r.point_index).padStart(2, '0');
    const sevB = r.severity_I6 === 'HIGH_INPAINT' ? '<span class="badge b-red">HIGH_INPAINT</span>' : '<span class="badge b-amb">MODERATE_LIGHT</span>';
    const adjB = r.needs_human_review ? '<span class="badge b-amb">ADJ: HUMAN REVIEW</span>' : `<span class="badge b-blu">ADJ: ${{r.adjudicated_label}}</span>`;
    return `<div class="card ${{r.severity_I6 === 'HIGH_INPAINT' ? 'high' : 'amb'}}">
      <div><b>${{r.sample_id}}#${{r.point_index}}</b> (${{r.country}}, ${{r.condition}}, ${{r.audit_set}}, w=${{r.point_pixel_weight || 'targ'}}) ${{sevB}} ${{adjB}} <span class="badge b-blu">${{r.root_cause_category}}</span></div>
      <img src="crops/reg/${{r.sample_id}}_p${{pti}}_strip.jpg" loading="lazy" onclick="zoom(this.src)" alt="${{r.sample_id}}#${{r.point_index}}">
      <div class="meta">
        <b>Pass-1:</b> ${{r.pass1_label}} | <b>Pass-2:</b> ${{r.pass2_label || '—'}} | <b>Alpha:</b> ${{r.alpha_label || '—'}} | <b>Beta:</b> ${{r.beta_label || '—'}}<br>
        <b>Permissions:</b> B_original=<b>${{r.B_original_cap}}</b> → I0=<b>${{r.I0_cap}}</b> → I1=<b>${{r.I1_cap}}</b> → I6=<b>${{r.I6_cap}}</b> | <b>Active masks:</b> <code>${{r.active_masks || 'none'}}</code><br>
        <b>Phân tích nguyên nhân:</b> ${{r.root_cause_explanation}}
      </div>
    </div>`;
  }}).join('');
}}
document.getElementById('fComp').onchange = render;
document.getElementById('fSev').onchange = render;
document.getElementById('fGrp').onchange = render;
render();
</script></body></html>"""
    (out_dir / "safety-regression-gallery.html").write_text(reg_html, encoding="utf-8")

    # 3. Unified Index Hub
    acc_rows_html = "".join(
        f"<tr><td>{r['id']}</td><td>{r['criterion']}</td><td>{r['prereg_target']}</td><td>{r['r11_8_status']}</td><td><b>{r['r11_9_status']}</b></td><td>{r['r11_9_evidence']}</td></tr>"
        for r in acc_rows
    )
    idx_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>GeoCERA Round 11.9 — Independent Evidence Audit Hub</title>
<style>{css}</style></head><body>
<h1>GeoCERA Phase 5 — Round 11.9: Independent Evidence Audit & Acceptance Reassessment</h1>
<div class="bar">
  <a href="adjudication-gallery.html"><button>Mở Blind Adjudication Gallery (144 điểm)</button></a>
  <a href="safety-regression-gallery.html"><button>Mở Safety Regression Gallery ({len(reg_register)} điểm)</button></a>
</div>
<h2>Biểu đồ chẩn đoán chính</h2>
<div class="grid">
  <div class="card"><img src="figures/fig01_production_safety_transitions.png" onclick="window.open(this.src)"></div>
  <div class="card"><img src="figures/fig02_marking_sensitivity_and_vc33.png" onclick="window.open(this.src)"></div>
  <div class="card"><img src="figures/fig03_semantic_group_uncertainty_ess.png" onclick="window.open(this.src)"></div>
  <div class="card"><img src="figures/fig04_xai_replay_reattribution.png" onclick="window.open(this.src)"></div>
  <div class="card"><img src="figures/fig05_light_vs_inpaint_and_tradeoff.png" onclick="window.open(this.src)"></div>
</div>
<h2>Ma trận tiêu chí nghiệm thu cập nhật (9 Hard Gates + 6 Research Targets)</h2>
<table><thead><tr><th>ID</th><th>Tiêu chí</th><th>Mục tiêu</th><th>R11.8</th><th>R11.9</th><th>Bằng chứng kiểm toán</th></tr></thead>
<tbody>{acc_rows_html}</tbody></table>
</body></html>"""
    (out_dir / "index.html").write_text(idx_html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--r11-8-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--r11-7-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-7")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-9")
    p.add_argument("--adj-key", type=Path, required=False)
    p.add_argument("--alpha", type=Path, nargs="+", required=False)
    p.add_argument("--beta", type=Path, nargs="+", required=False)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--figures-only", action="store_true")
    args = p.parse_args()
    if args.figures_only:
        per_slot = _read_csv(args.r11_8_dir / "per-slot-metrics.csv")
        by_v: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in per_slot:
            by_v[r["variant"]].append(r)
        all_sids = sorted({r["sample_id"] for r in per_slot if r["variant"] == "I6"})
        _make_figures(
            args.out_dir / "figures",
            _read_csv(args.out_dir / "semantic-group-metrics.csv"),
            _read_csv(args.out_dir / "marking-sensitivity.csv"),
            _read_csv(args.out_dir / "xai-replay-reattribution.csv"),
            _read_csv(args.out_dir / "scientific-decomposition.csv"),
            by_v,
            all_sids,
        )
        print("[r11.9] Figures generated successfully!", flush=True)
    else:
        run_round11_9_audit(
            args.r11_8_dir, args.r11_7_dir, args.out_dir, args.adj_key, args.alpha, args.beta,
            skip_figures=args.skip_figures,
        )


if __name__ == "__main__":
    main()
