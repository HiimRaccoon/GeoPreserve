"""Publish all 8 required scientific figures, 40 diagnostic boards, native 1:1 focus highlight strips,
and the 12-view interactive HTML gallery for Phase 5 Round 11.1.

Runs cleanly on local CPU from finalized CSVs + JSON + JPEGs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _flt(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# 8 Required Scientific Figures
# ---------------------------------------------------------------------------


def make_fig1_stage1_funnel(funnel: list[dict[str, str]], e2_slots: list[dict[str, str]], out_path: Path) -> None:
    """Figure 1: Stage 1 -> Stage 2 object/region funnel & pixel coverage funnel."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=160)

    # Panel A: Count funnel across 40 slots
    acc_tot = sum(int(r["accepted_boxes_total"]) for r in funnel)
    acc_non_scene = sum(int(r["accepted_non_scene_total"]) for r in funnel)
    sam_nonempty = sum(int(r["sam2_nonempty_masks"]) for r in funnel)
    s2_tot = sum(int(r["stage2_regions_total"]) for r in funnel)
    s2_elig = s2_tot - sum(int(r["stage2_too_small_regions"]) for r in funnel)
    s2_edit = sum(int(r["stage2_final_light_regions"]) + int(r["stage2_final_inpaint_regions"]) for r in funnel)

    labels_a = [
        "Raw GDINO\nPre-Thresh\n(NA: uncached)",
        "Accepted\nBoxes\n(All 4 tiers)",
        "Non-Scene\nBoxes\n(T1+T2+T3)",
        "SAM2 Non-\nEmpty Masks\n(All tiers)",
        "Stage 2\nScored\nRegions",
        "Stage 2\nNon-Small\nRegions",
        "Final Editable\nRegions\n(L or R)",
    ]
    vals_a = [0, acc_tot, acc_non_scene, sam_nonempty, s2_tot, s2_elig, s2_edit]
    cols_a = ["#bdc3c7", "#34495e", "#2980b9", "#16a085", "#8e44ad", "#f39c12", "#27ae60"]
    xa = np.arange(len(labels_a))
    bars = ax1.bar(xa, vals_a, width=0.62, color=cols_a, edgecolor="white", linewidth=0.8)
    for i, b in enumerate(bars):
        if i == 0:
            ax1.text(b.get_x() + b.get_width() / 2, 22, "NA\n(not cached)", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold", color="#7f8c8d")
        else:
            ax1.text(b.get_x() + b.get_width() / 2, vals_a[i] + 12, f"{vals_a[i]}", ha="center", va="bottom",
                     fontsize=9, fontweight="bold", color="#222")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.3)
    ax1.set_ylabel("Total Count Across 40 Locked B3 Slots")
    ax1.set_title("A. Stage 1 -> Stage 2 Detection & Region Funnel (n=40)")
    ax1.set_ylim(0, max(vals_a) * 1.18)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Exact Non-UI Pixel Funnel (100% -> Covered by S1 -> Editable Sem -> Final L+R)
    tot_nui = sum(float(r["non_ui_px"]) for r in e2_slots)
    seg_cov = sum(float(r["non_ui_px"]) - float(r["unseg_px"]) for r in e2_slots) / tot_nui * 100.0
    edit_pot = sum(float(r["L_px"]) + float(r["R_px"]) + float(r["K_xai_px"]) for r in e2_slots) / tot_nui * 100.0
    final_lr = sum(float(r["L_px"]) + float(r["R_px"]) for r in e2_slots) / tot_nui * 100.0
    final_r = sum(float(r["R_px"]) for r in e2_slots) / tot_nui * 100.0

    labels_b = [
        "Non-UI\nFrame\n(100%)",
        "Any Stage 1\nMask\n(Non-Unseg)",
        "Editable Sem.\nAfter Safety\n(L+R+K_xai)",
        "Final Allowed\nAfter B3 XAI\n(L + R)",
        "Final Inpaint\nAllowed\n(R only)",
    ]
    vals_b = [100.0, seg_cov, edit_pot, final_lr, final_r]
    cols_b = ["#7f8c8d", "#3498db", "#f39c12", "#2ecc71", "#1e8449"]
    xb = np.arange(len(labels_b))
    bars_b = ax2.bar(xb, vals_b, width=0.58, color=cols_b, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars_b, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#222")
    ax2.annotate(
        f"Unsegmented Drop:\n-{100.0 - seg_cov:.1f}% Non-UI",
        xy=(1, seg_cov), xytext=(1.55, 86),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4),
        fontsize=8.6, fontweight="bold", color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fadbd8", ec="#c0392b"),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    ax2.set_ylabel("Pooled Share of Non-UI Pixels (%)")
    ax2.set_title("B. Exact Pixel Coverage Funnel Across 40 Slots (Non-UI Denominator)")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 1 (E1) — Stage 1 Segmentation to Final Permission Funnel (40 Locked B3 Slots)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig2_k_decomp_by_condition(e2_slots: list[dict[str, str]], out_path: Path) -> None:
    """Figure 2: Exact 100% Non-UI allocation + detailed K_non_ui cause breakdown across All, A/B/C/D, Tail/Medium."""
    scopes = [
        ("All (40)", lambda r: True),
        ("Cond A", lambda r: r["condition"] == "A"),
        ("Cond B", lambda r: r["condition"] == "B"),
        ("Cond C", lambda r: r["condition"] == "C"),
        ("Cond D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]
    x = np.arange(len(scopes))

    def _pooled(col_px: str, flt) -> float:
        sub = [r for r in e2_slots if flt(r)]
        return sum(float(r[col_px]) for r in sub) / max(sum(float(r["non_ui_px"]) for r in sub), 1.0) * 100.0

    parts = [
        ("R_px", "R (Inpaint)", "#27ae60"),
        ("L_px", "L (Light-only)", "#2980b9"),
        ("K_xai_candidate_px", "K_xai_candidate (Soft Keep)", "#f39c12"),
        ("K_xai_sky_px", "K_xai_sky", "#f1c40f"),
        ("K_semantic_px", "K_semantic (Mountain/Soil)", "#8e44ad"),
        ("K_hard_t1_px", "K_hard: T1 + Dilation", "#c0392b"),
        ("K_hard_person_vehicle_px", "K_hard: Person/Vehicle", "#e67e22"),
        ("K_hard_unknown_empty_px", "K_hard: Unknown/Compound", "#d35400"),
        ("unseg_px", "K_hard: Unsegmented (DOMINANT)", "#e84393"),
    ]

    fig, ax = plt.subplots(figsize=(14.0, 6.2), dpi=160)
    bot = np.zeros(len(scopes))
    for col_px, lbl, col in parts:
        vals = np.array([_pooled(col_px, flt) for _, flt in scopes])
        ax.bar(x, vals, bottom=bot, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        if col_px == "unseg_px":
            for i, v in enumerate(vals):
                ax.text(i, bot[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center",
                        fontsize=8.8, fontweight="bold", color="white")
        bot += vals

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in scopes], fontsize=9.2)
    ax.set_ylabel("Pooled Share of Non-UI Image Area (%) — Sums to 100.0%")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.6)
    ax.set_title("Figure 2 (E2) — Exact Non-UI Image Allocation & K Cause Decomposition Across Conditions & Groups", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig3_e3_unseg_composition(e3_sum: list[dict[str, str]], out_path: Path) -> None:
    """Figure 3: E3 Stratified Horvitz-Thompson semantic composition of unsegmented pixels (with 95% cluster bootstrap CI)."""
    all_rows = [r for r in e3_sum if r["scope"] == "All"]
    all_rows.sort(key=lambda r: _flt(r["pooled_non_ui_frac"]), reverse=True)

    cats = [r["category"] for r in all_rows]
    pooled_nui = np.array([_flt(r["pooled_non_ui_frac"]) * 100.0 for r in all_rows])
    lo = np.array([_flt(r["pooled_boot_ci95_low"]) * 100.0 for r in all_rows])
    hi = np.array([_flt(r["pooled_boot_ci95_high"]) * 100.0 for r in all_rows])
    unseg_pct = np.array([_flt(r["pooled_unseg_frac"]) * 100.0 for r in all_rows])
    pts_cnt = [int(r["n_points_cat"]) for r in all_rows]

    cons_set = {"sky_cloud", "road_asphalt", "sidewalk_pavement", "building_house_storefront", "tree_vegetation"}
    opt_set = {"wall_fence", "grass_field"}
    sem_set = {"mountain_rock_soil", "water"}

    def _bar_col(c: str) -> str:
        if c in cons_set:
            return "#27ae60"
        if c in opt_set:
            return "#f39c12"
        if c in sem_set:
            return "#8e44ad"
        return "#c0392b"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(cats))
    cols = [_bar_col(c) for c in cats]
    ax1.barh(y, pooled_nui, color=cols, alpha=0.88, edgecolor="white")
    ax1.errorbar(
        pooled_nui, y,
        xerr=[np.maximum(0.0, pooled_nui - lo), np.maximum(0.0, hi - pooled_nui)],
        fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3,
    )
    for i, (v, u_v, nc) in enumerate(zip(pooled_nui, unseg_pct, pts_cnt)):
        ax1.text(hi[i] + 0.35, i, f"{v:.2f}% NUI ({u_v:.1f}% unseg, n={nc})", va="center", fontsize=8.0, color="#222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Horvitz-Thompson Pooled Estimate (% of Non-UI Area) with 95% Source-Cluster Bootstrap CI")
    ax1.set_xlim(0, max(hi.max() * 1.48, 10.0))
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_title("A. Semantic Composition of Unsegmented Area (480 Stratified Points, 40 Slots)")

    # Legend patches
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor="#27ae60", label="Conservative Editable Taxonomy (S4 cons)"),
        Patch(facecolor="#f39c12", label="Optimistic Extra Light (wall/fence, grass/field)"),
        Patch(facecolor="#8e44ad", label="Semantic Keep (mountain/rock/soil, water)"),
        Patch(facecolor="#c0392b", label="Absolute Keep / Ambiguous (vehicle/sign/indoor/other)"),
    ], loc="lower right", fontsize=7.8)

    # Panel B: Grouped by Condition A/B/C/D into the 4 policy buckets
    conds = ["A", "B", "C", "D"]
    by_sc = defaultdict(dict)
    for r in e3_sum:
        by_sc[r["scope"]][r["category"]] = _flt(r["pooled_non_ui_frac"]) * 100.0

    xc = np.arange(len(conds))
    b_cons = [sum(by_sc[c].get(k, 0.0) for k in cons_set) for c in conds]
    b_opt = [sum(by_sc[c].get(k, 0.0) for k in opt_set) for c in conds]
    b_sem = [sum(by_sc[c].get(k, 0.0) for k in sem_set) for c in conds]
    b_abs = [sum(v for k, v in by_sc[c].items() if k not in cons_set | opt_set | sem_set) for c in conds]

    bot = np.zeros(len(conds))
    for vals, lbl, col in [
        (b_cons, "Editable Taxonomy (S4 cons)", "#27ae60"),
        (b_opt, "Wall/Fence & Grass/Field", "#f39c12"),
        (b_sem, "Mountain/Rock/Soil & Water", "#8e44ad"),
        (b_abs, "Vehicle/Sign/Indoor/Other", "#c0392b"),
    ]:
        arr = np.array(vals)
        ax2.bar(xc, arr, bottom=bot, width=0.52, label=lbl, color=col, edgecolor="white")
        bot += arr
    for i in range(len(conds)):
        ax2.text(i, bot[i] + 0.8, f"{bot[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["Cond A\nOvercast", "Cond B\nLight Rain", "Cond C\nTwilight", "Cond D\nNight"])
    ax2.set_ylabel("Unsegmented Area Breakdown (% of Non-UI)")
    ax2.set_ylim(0, max(bot.max() * 1.18, 45))
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0)
    ax2.set_title("B. Unsegmented Policy Buckets by Condition")

    fig.suptitle(
        "Figure 3 (E3) — What Is Inside K_hard_unsegmented? (Agent Stratified Visual Annotation — NOT Human Ground Truth)",
        fontsize=12.2, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig4_failure_attribution(e2_slots: list[dict[str, str]], out_path: Path) -> None:
    """Figure 4: Detection vs Segmentation vs Taxonomy vs Safety failure attribution."""
    scopes = ["All", "A", "B", "C", "D"]
    x = np.arange(len(scopes))

    def _pool_pct(col: str, sc: str) -> float:
        sub = e2_slots if sc == "All" else [r for r in e2_slots if r["condition"] == sc]
        return sum(float(r[col]) for r in sub) / max(sum(float(r["non_ui_px"]) for r in sub), 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=160)

    # Panel A: 5-way disjoint breakdown of K_hard_unsegmented (% Non-UI)
    unseg_parts = [
        ("unseg_internal_hole_editable_px", "Internal Holes Inside Editable Masks (SAM2)", "#00bcd4"),
        ("unseg_inside_editable_box_outside_mask_px", "Inside Editable GDINO Box, Outside SAM2 Mask", "#ff7043"),
        ("unseg_inside_noneditable_box_outside_mask_px", "Inside Non-Editable T1/T2 Box, Outside Mask", "#ab47bc"),
        ("unseg_scene_box_only_px", "Covered Only by Scene-Tier Box (No T1/T2/T3 Box)", "#ec407a"),
        ("unseg_outside_all_boxes_px", "Outside ALL Detection Boxes (Detector Miss / Bg)", "#c0392b"),
    ]
    bot = np.zeros(len(scopes))
    for col_px, lbl, col in unseg_parts:
        vals = np.array([_pool_pct(col_px, s) for s in scopes])
        ax1.bar(x, vals, bottom=bot, width=0.55, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bot += vals
    for i in range(len(scopes)):
        ax1.text(i, bot[i] + 0.8, f"{bot[i]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["All (40)", "Cond A", "Cond B", "Cond C", "Cond D"])
    ax1.set_ylabel("Pooled Share of Non-UI Pixels (%)")
    ax1.set_ylim(0, max(bot.max() * 1.22, 42))
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8.0)
    ax1.set_title("A. Disjoint Cause Decomposition of K_hard_unsegmented")

    # Panel B: Detection vs SAM2 vs Taxonomy vs T1-Dilation vs Intentional Policy (All 40 slots, % Non-UI)
    tot_nui = sum(float(r["non_ui_px"]) for r in e2_slots)
    cats_b = [
        "Outside T1/T2/T3 Boxes\n(GDINO Miss + Bg)",
        "Inside T1/T2/T3 Box,\nOutside SAM2 Mask",
        "Internal Holes in\nEditable SAM2 Masks",
        "Taxonomy / Compound\nUnknown (K_unknown)",
        "T1 Protection\n(Raw Mask)",
        "T1 Protection\n(3px Dilation Only)",
        "Semantic Policy\n(Mountain/Soil)",
        "B3 XAI Policy\n(u > 1.0 Keep)",
    ]
    vals_b = [
        sum(float(r["unseg_scene_box_only_px"]) + float(r["unseg_outside_all_boxes_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["unseg_inside_editable_box_outside_mask_px"]) + float(r["unseg_inside_noneditable_box_outside_mask_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["unseg_internal_hole_editable_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["K_hard_unknown_empty_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["t1_raw_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["t1_dilation_only_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["K_semantic_px"]) for r in e2_slots) / tot_nui * 100.0,
        sum(float(r["K_xai_px"]) for r in e2_slots) / tot_nui * 100.0,
    ]
    cols_b = ["#c0392b", "#ff7043", "#00bcd4", "#f1c40f", "#7f0000", "#e57373", "#8e44ad", "#2980b9"]
    yb = np.arange(len(cats_b))
    ax2.barh(yb, vals_b, color=cols_b, edgecolor="white")
    for i, v in enumerate(vals_b):
        ax2.text(v + 0.4, i, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(cats_b, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Pooled Share of Non-UI Image Area (%)")
    ax2.set_xlim(0, max(vals_b) * 1.25)
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_title("B. Pipeline Failure Mechanisms vs Intentional Geographic Policy (All 40)")

    fig.suptitle("Figure 4 (E2/E5) — Attribution: Detection Miss vs SAM2 Mask Gap vs Taxonomy vs Safety Policy", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig5_e4_fragmentation_and_holes(
    e4_masks: list[dict[str, str]], e4_holes: list[dict[str, str]], e4_slots: list[dict[str, str]], out_path: Path
) -> None:
    """Figure 5: Mask fragmentation (CC counts) & hole taxonomy + morphology closing sensitivity."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.5), dpi=160)

    # Panel A: CC count distribution by major semantic class (editable + T1)
    by_cls = defaultdict(list)
    for r in e4_masks:
        lbl = r["semantic_label"]
        if lbl in {"road", "sky", "cloud", "house", "building", "tree", "road marking", "lane marking", "unknown:road"}:
            by_cls[lbl].append(int(r["cc_count"]))
    cls_order = [c for c in ["road marking", "lane marking", "unknown:road", "road", "tree", "house", "building", "sky", "cloud"] if by_cls[c]]
    data_a = [by_cls[c] for c in cls_order]
    ax1.boxplot(data_a, orientation="horizontal", showfliers=True, patch_artist=True,
                boxprops=dict(facecolor="#5dade2", alpha=0.75), medianprops=dict(color="#c0392b", lw=1.6))
    ax1.set_yticklabels([f"{c} (n={len(by_cls[c])})" for c in cls_order], fontsize=8.3)
    ax1.set_xscale("symlog", linthresh=5)
    ax1.set_xlabel("Connected Components per Mask (symlog scale)")
    ax1.set_title("A. Mask Fragmentation by Class")
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Hole taxonomy count & pixel share across editable masks
    h_cats = ["hole_protected_object", "hole_other_semantic_occluder", "hole_suspected_sam2_miss", "hole_uncertain"]
    h_lbls = ["Protected\n(T1/UI/Veh)", "Other Sem.\nOccluder", "Suspected\nSAM2 Miss", "Uncertain\n/ Large"]
    h_cols = ["#e74c3c", "#9b59b6", "#00bcd4", "#f1c40f"]
    cnts = [sum(1 for r in e4_holes if r["hole_category"] == c) for c in h_cats]
    pxs = [sum(int(r["hole_px"]) for r in e4_holes if r["hole_category"] == c) / 1e3 for c in h_cats]
    xb = np.arange(len(h_cats))
    w = 0.36
    b1 = ax2.bar(xb - w / 2, cnts, width=w, color=h_cols, alpha=0.9, label="Hole Count")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(xb + w / 2, pxs, width=w, color=h_cols, alpha=0.45, hatch="//", edgecolor="#222", label="Total Area (kpx)")
    for b, v in zip(b1, cnts):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(cnts) * 0.02, f"{v}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for b, v in zip(b2, pxs):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + max(pxs) * 0.02, f"{v:.0f}k", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(h_lbls, fontsize=8.2)
    ax2.set_ylabel("Hole Component Count")
    ax2_r.set_ylabel("Total Hole Area (thousand px)")
    ax2.set_ylim(0, max(cnts) * 1.20 if max(cnts) > 0 else 10)
    ax2_r.set_ylim(0, max(pxs) * 1.24 if max(pxs) > 0 else 10)
    ax2.set_title("B. Editable Mask Internal Hole Taxonomy")
    ax2.grid(axis="y", alpha=0.2)
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(facecolor="#5dade2", label="Solid: Hole Count (left)"),
        Patch(facecolor="#5dade2", alpha=0.45, hatch="//", edgecolor="#222", label="Hatched: Total Area kpx (right)"),
    ], loc="upper right", fontsize=7.5)

    # Panel C: Diagnostic morphology closing sensitivity (r = 3, 6, 12 px, never crossing T1/UI/Veh)
    m1 = np.mean([_flt(r["morph_r1x_added_frac_non_ui"]) * 100.0 for r in e4_slots])
    m2 = np.mean([_flt(r["morph_r2x_added_frac_non_ui"]) * 100.0 for r in e4_slots])
    m4 = np.mean([_flt(r["morph_r4x_added_frac_non_ui"]) * 100.0 for r in e4_slots])
    s3m = np.mean([_flt(r["s3_clean_miss_holes_frac_non_ui"]) * 100.0 for r in e4_slots])
    xc = np.arange(4)
    vals_c = [s3m, m1, m2, m4]
    bars_c = ax3.bar(xc, vals_c, width=0.52, color=["#00bcd4", "#5dade2", "#3498db", "#1b4f72"], edgecolor="white")
    for b, v in zip(bars_c, vals_c):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["S3 Verified\nMiss Holes", "Closing\nr=3px (1x)", "Closing\nr=6px (2x)", "Closing\nr=12px (4x)"], fontsize=8.3)
    ax3.set_ylabel("Mean Non-UI Area Added (%)\n(Never Crossing T1/UI/Veh)")
    ax3.set_ylim(0, max(vals_c) * 1.28 if max(vals_c) > 0 else 1.0)
    ax3.set_title("C. Safe Hole/Closing Sensitivity")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 5 (E4) — Stage 1 Mask Fragmentation, Hole Taxonomy & Safe Morphology Closing Audit", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig6_recoverability_s0_s5(e6_sum: list[dict[str, str]], out_path: Path) -> None:
    """Figure 6: Counterfactual recoverability S0-S5 (Verified vs Estimated vs Optimistic Upper Bound)."""
    by_all = {r["scenario_metric"]: r for r in e6_sum if r["scope"] == "All"}
    by_cond = defaultdict(dict)
    for r in e6_sum:
        by_cond[r["scope"]][r["scenario_metric"]] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.0), dpi=160)

    # Panel A: Incremental & cumulative Non-UI coverage across S0..S5 (All 40)
    s0_l = _flt(by_all["S0_current_L_frac"]["pooled_frac"]) * 100.0
    s0_r = _flt(by_all["S0_current_R_frac"]["pooled_frac"]) * 100.0
    s1 = _flt(by_all["S1_synonym_recov_frac"]["pooled_frac"]) * 100.0
    s2 = _flt(by_all["S2_compound_recov_frac"]["pooled_frac"]) * 100.0
    s3 = _flt(by_all["S3_holes_recov_frac"]["pooled_frac"]) * 100.0
    s4_c = _flt(by_all["S4_cons_recov_frac"]["pooled_frac"]) * 100.0
    s4_o = _flt(by_all["S4_opt_recov_frac"]["pooled_frac"]) * 100.0
    s5_c = _flt(by_all["S5_cons_total_potential_edit_frac"]["pooled_frac"]) * 100.0
    s5_o = _flt(by_all["S5_opt_total_potential_edit_frac"]["pooled_frac"]) * 100.0
    s5_c_lo = _flt(by_all["S5_cons_total_potential_edit_frac"]["pooled_boot_ci95_low"]) * 100.0
    s5_c_hi = _flt(by_all["S5_cons_total_potential_edit_frac"]["pooled_boot_ci95_high"]) * 100.0
    s5_o_lo = _flt(by_all["S5_opt_total_potential_edit_frac"]["pooled_boot_ci95_low"]) * 100.0
    s5_o_hi = _flt(by_all["S5_opt_total_potential_edit_frac"]["pooled_boot_ci95_high"]) * 100.0

    labels = [
        "S0 Current\n(L+R)",
        "+S1\nSynonym\n(Verified)",
        "+S2\nCompound\n(Verified)",
        "+S3\nSAM2 Holes\n(Verified)",
        "S0+S4 Cons\n(Est. Tax.)",
        "S5 Cons\nUnion\n(Pending XAI)",
        "S5 Opt\nUpper Bound\n(+Wall/Grass)",
    ]
    s0_tot = s0_l + s0_r
    base_h = [s0_tot, s0_tot, s0_tot, s0_tot, s0_tot, s0_tot, s0_tot]
    add_h = [0.0, s1, s2, s3, s4_c, s5_c - s0_tot, s5_o - s0_tot]
    add_cols = ["#2ecc71", "#f1c40f", "#f39c12", "#00bcd4", "#5dade2", "#2980b9", "#8e44ad"]
    xa = np.arange(len(labels))
    ax1.bar(xa, base_h, width=0.56, color="#27ae60", alpha=0.82, label="S0 Current Allowed (L + R)")
    ax1.bar(xa, add_h, bottom=base_h, width=0.56, color=add_cols, alpha=0.90, edgecolor="white")
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor="#27ae60", alpha=0.82, label="S0 Current Allowed (L + R)"),
        Patch(facecolor="#f39c12", alpha=0.90, label="Verified Zero-Model Gain (S2/S3)"),
        Patch(facecolor="#2980b9", alpha=0.90, label="S4/S5 Conservative Gain (Pending XAI)"),
        Patch(facecolor="#8e44ad", alpha=0.90, label="S5 Optimistic Upper Bound (+Wall/Grass)"),
    ], loc="upper left", fontsize=7.8)
    ax1.errorbar([5, 6], [s5_c, s5_o], yerr=[[s5_c - s5_c_lo, s5_o - s5_o_lo], [s5_c_hi - s5_c, s5_o_hi - s5_o]],
                 fmt="none", ecolor="#111", capsize=4, lw=1.4)
    hi_tops = {5: s5_c_hi, 6: s5_o_hi}
    for i, (bh, ah) in enumerate(zip(base_h, add_h)):
        tot_v = bh + ah
        tag = f"{tot_v:.1f}%" if i == 0 else f"{tot_v:.1f}%\n(+{ah:.2f}%)"
        y_pos = (hi_tops[i] + 1.6) if i in hi_tops else (tot_v + 1.2)
        ax1.text(i, y_pos, tag, ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylabel("Pooled Potential Editable Share (% Non-UI)")
    ax1.set_ylim(0, 106)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("A. Cumulative Potential Editable Coverage S0 -> S5 (Zero Double-Counting)")

    # Panel B: S5 Conservative Breakdown by Condition A/B/C/D (Light-only ceiling vs Inpaint ceiling)
    conds = ["A", "B", "C", "D"]
    xb = np.arange(len(conds))
    c_s0l = np.array([_flt(by_cond[c]["S0_current_L_frac"]["pooled_frac"]) * 100.0 for c in conds])
    c_s0r = np.array([_flt(by_cond[c]["S0_current_R_frac"]["pooled_frac"]) * 100.0 for c in conds])
    c_s5l = np.array([_flt(by_cond[c]["S5_cons_L_frac"]["pooled_frac"]) * 100.0 for c in conds])
    c_s5r = np.array([_flt(by_cond[c]["S5_cons_R_frac"]["pooled_frac"]) * 100.0 for c in conds])

    bot = np.zeros(len(conds))
    for vals, lbl, col, hatch in [
        (c_s0r, "S0 Current R (Inpaint)", "#1e8449", ""),
        (c_s0l, "S0 Current L (Light-only)", "#2980b9", ""),
        (c_s5r, "+S5 Cons Potential R (Pending XAI)", "#82e0aa", "//"),
        (c_s5l, "+S5 Cons Potential L (Pending XAI)", "#85c1e9", "//"),
    ]:
        ax2.bar(xb, vals, bottom=bot, width=0.52, label=lbl, color=col, hatch=hatch, edgecolor="white")
        bot += vals
    for i in range(len(conds)):
        ax2.text(i, bot[i] + 1.2, f"{bot[i]:.1f}%\n(+{c_s5l[i]+c_s5r[i]:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Cond A\nOvercast", "Cond B\nLight Rain", "Cond C\nTwilight", "Cond D\nNight"])
    ax2.set_ylabel("Pooled Share of Non-UI Area (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.set_title("B. S5 Conservative Ceiling Split (L vs R) by Condition")

    fig.suptitle("Figure 6 (E6) — Counterfactual Recoverability S0-S5 (All Recovered Pixels Strictly Pending Stage 2 XAI)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig7_protection_vs_potential_edit(e2_slots: list[dict[str, str]], e6_slots: list[dict[str, str]], out_path: Path) -> None:
    """Figure 7: Per-slot scatter of Geographic Protection (K_absolute + K_sem + K_xai) vs Potential Editable Gain (S5 cons)."""
    e2_by = {r["sample_id"]: r for r in e2_slots}
    cond_col = {"A": "#3498db", "B": "#27ae60", "C": "#f39c12", "D": "#8e44ad"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=160)

    # Panel A: Current Editable S0 vs S5 Conservative Potential Editable (40 slots)
    for c, col in cond_col.items():
        sub = [r for r in e6_slots if r["condition"] == c]
        xs = [_flt(r["S0_current_total_frac"]) * 100.0 for r in sub]
        ys = [_flt(r["S5_cons_total_potential_edit_frac"]) * 100.0 for r in sub]
        ax1.scatter(xs, ys, s=62, c=col, alpha=0.85, edgecolors="#111", lw=0.6, label=f"Cond {c}")
        for r, xv, yv in zip(sub, xs, ys):
            if (yv - xv) >= 22.0 or r["sample_id"] in {"A03", "B08", "B09", "C01", "D01", "D08", "D09"}:
                off = (4, -11) if r["sample_id"] == "A09" else ((-26, 4) if r["sample_id"] == "B06" else (4, 3))
                ax1.annotate(r["sample_id"], (xv, yv), xytext=off, textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax1.plot([0, 100], [0, 100], "--", color="#7f8c8d", lw=1.2, label="No Recovery (y = x)")
    ax1.set_xlabel("Current Stage 1 Editable Coverage S0 = L + R (% Non-UI)")
    ax1.set_ylabel("S5 Conservative Potential Editable Coverage (% Non-UI, Pending XAI)")
    ax1.set_xlim(0, 98)
    ax1.set_ylim(0, 98)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.3)
    ax1.set_title("A. Per-Slot S0 vs S5 Conservative Potential Coverage (40 Slots)")

    # Panel B: Remaining Unrecoverable/Protected Floor vs Potential Gain (+S5 cons)
    for c, col in cond_col.items():
        sub = [r for r in e6_slots if r["condition"] == c]
        # Hard/Intentional floor = 1 - S5_cons_total_potential_edit_frac
        xs = [(1.0 - _flt(r["S5_cons_total_potential_edit_frac"])) * 100.0 for r in sub]
        ys = [_flt(r["S5_cons_recov_frac"]) * 100.0 for r in sub]
        ax2.scatter(xs, ys, s=62, c=col, alpha=0.85, edgecolors="#111", lw=0.6, label=f"Cond {c}")
        for r, xv, yv in zip(sub, xs, ys):
            if yv >= 22.0 or xv >= 75.0 or r["sample_id"] in {"A03", "A04", "C03", "D08"}:
                off = (5, -10) if r["sample_id"] in {"A09", "D04"} else ((4, 5) if r["sample_id"] == "B07" else (4, 3))
                ax2.annotate(r["sample_id"], (xv, yv), xytext=off, textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax2.set_xlabel("Preserved Protection Floor After S5 Cons (T1+Veh+Sem+XAI+Unrecov, % Non-UI)")
    ax2.set_ylabel("Potential Editable Gain +S5 Cons (% Non-UI, Pending XAI)")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, max([_flt(r["S5_cons_recov_frac"]) * 100.0 for r in e6_slots]) * 1.15)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.set_title("B. Protection Floor vs Recoverable Gain Trade-Off (Zero K_absolute Violation)")

    fig.suptitle("Figure 7 (E6) — Geographic Protection Floor vs Potential Stage 1 Editable Coverage Gain", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig8_e7_cross_round_and_normal_audit(
    e7_cross: list[dict[str, str]], e7_shadow: list[dict[str, str]], e7_norm: list[dict[str, str]], out_path: Path
) -> None:
    """Figure 8: Cross-Round failure attribution + shadow-edge attribution + Round 11.0 normal_cos_sim degeneracy proof."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

    # Panel A: Where do Round 11.0 shadow-edge proxies fall across 40 slots?
    tot_sh = sum(float(r["shadow_edge_total_px"]) for r in e7_shadow)
    sh_parts = [
        ("K_hard_unsegmented\n(Stage 1 Miss)", sum(float(r["shadow_edge_in_unseg_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#e84393"),
        ("L (Light-only\nAlready Editable)", sum(float(r["shadow_edge_in_L_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#2980b9"),
        ("R (Inpaint\nAlready Editable)", sum(float(r["shadow_edge_in_R_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#27ae60"),
        ("K_hard Other\n(T1/Veh/Unk)", sum(float(r["shadow_edge_in_k_hard_other_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#c0392b"),
        ("K_xai_candidate\n(Soft Keep Cand.)", sum(float(r["shadow_edge_in_k_candidate_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#f39c12"),
        ("K_semantic\n(Mtn/Soil)", sum(float(r["shadow_edge_in_k_semantic_px"]) for r in e7_shadow) / max(tot_sh, 1.0) * 100.0, "#8e44ad"),
    ]
    xa = np.arange(len(sh_parts))
    bars = ax1.bar(xa, [p[1] for p in sh_parts], width=0.58, color=[p[2] for p in sh_parts], edgecolor="white")
    for b, p in zip(bars, sh_parts):
        ax1.text(b.get_x() + b.get_width() / 2, p[1] + 0.8, f"{p[1]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([p[0] for p in sh_parts], fontsize=8.0)
    ax1.set_ylabel("Share of All Detected Shadow-Edge Pixels (%)")
    ax1.set_ylim(0, max(p[1] for p in sh_parts) * 1.24)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("A. Round 11.0 Shadow-Edge Proxy Distribution Across Permission Buckets")

    # Panel B: Round 11.0 normal_cos_sim Scale-Collapse Proof (Unscaled vs Resolution-Scaled)
    valid_n = [r for r in e7_norm if math.isfinite(_flt(r["sample_pair_cos_unscaled"])) and math.isfinite(_flt(r["sample_pair_cos_res_scaled"]))]
    sids_n = [r["sample_id"] for r in valid_n]
    unsc = [_flt(r["sample_pair_cos_unscaled"]) for r in valid_n]
    res_sc = [_flt(r["sample_pair_cos_res_scaled"]) for r in valid_n]
    xn = np.arange(len(sids_n))
    ax2.plot(xn, unsc, "o-", color="#c0392b", lw=1.8, markersize=5, label="Round 11.0 Unscaled normal_cos_sim (Collapsed ~1.0000)")
    ax2.plot(xn, res_sc, "s-", color="#2980b9", lw=1.8, markersize=5, label="Resolution-Scaled normal_cos_sim (k = min(H,W) = 662)")
    ax2.axhline(0.70, color="#27ae60", linestyle="--", lw=1.2, label="Round 11.0 Coplanarity Threshold (0.70)")
    for xi, (sn, rv) in enumerate(zip(sids_n, res_sc)):
        if rv < 0.70:
            ax2.annotate(f"{sn}: {rv:.3f} (<0.70!)", (xi, rv), xytext=(-78, -16), textcoords="offset points",
                         fontsize=8.2, fontweight="bold", color="#c0392b",
                         arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0))
    ax2.set_xticks(xn)
    ax2.set_xticklabels(sids_n, rotation=55, ha="right", fontsize=7.6)
    ax2.set_ylabel("Lit vs Shade Median Surface Normal Cosine Similarity")
    ax2.set_ylim(0.0, 1.06)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.set_title(f"B. Proof of Round 11.0 normal_cos_sim Scale Collapse ({len(valid_n)} Slots w/ Finite Surfaces)")

    fig.suptitle("Figure 8 (E7) — Cross-Round Stage 1 Attribution & Round 11.0 normal_cos_sim Degeneracy Proof", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 40 Diagnostic Boards + Focus 1:1 Highlight Strips + Interactive 12-View HTML
# ---------------------------------------------------------------------------


def build_40_boards_and_highlights(
    rdir: Path, repro: dict[str, Any], e2_slots: list[dict[str, str]], e4_slots: list[dict[str, str]], e6_slots: list[dict[str, str]]
) -> None:
    bdir = rdir / "boards"
    hdir = rdir / "highlights"
    bdir.mkdir(parents=True, exist_ok=True)
    hdir.mkdir(parents=True, exist_ok=True)

    e2_by = {r["sample_id"]: r for r in e2_slots}
    e4_by = {r["sample_id"]: r for r in e4_slots}
    e6_by = {r["sample_id"]: r for r in e6_slots}

    tw, th = 512, 221
    panel_specs = [
        ("orig_X.jpg", "1. Original X"),
        ("gdino_boxes.jpg", "2. GroundingDINO Boxes & Phrases"),
        ("sam2_instances.jpg", "3. SAM2 Instance Masks"),
        ("semantic_map.jpg", "4. Semantic Label Map"),
        ("t1_protected.jpg", "5. T1 / Protected Union"),
        ("klr_map.jpg", "6. Final K / L / R"),
        ("failure_attr.jpg", "7. Failure Attribution"),
        ("holes_map.jpg", "8. Internal Holes Taxonomy"),
    ]

    for sid, meta in sorted(repro["slot_meta"].items()):
        vdir = rdir / "viz" / sid
        board = Image.new("RGB", (tw * 4 + 18, th * 2 + 78), (15, 19, 27))
        draw = ImageDraw.Draw(board)
        r2 = e2_by[sid]
        r4 = e4_by[sid]
        r6 = e6_by[sid]

        hdr = (
            f"{sid} ({meta['country']} | Cond {meta['condition']} | {meta['group']}) | "
            f"Unseg={_flt(r2['unseg_frac_non_ui'])*100:.1f}% NUI | S0(L+R)={_flt(r6['S0_current_total_frac'])*100:.1f}% | "
            f"S1-3 Verif=+{_flt(r6['Verified_S123_recov_frac'])*100:.2f}% | S5 Cons Pot={_flt(r6['S5_cons_total_potential_edit_frac'])*100:.1f}% (Pending XAI) | "
            f"Holes(Miss/Prot)={r4['hole_sam2_miss_count']}/{r4['hole_protected_count']}"
        )
        draw.rectangle([0, 0, board.width, 28], fill=(24, 30, 44))
        draw.text((10, 7), hdr, fill=(245, 245, 250))

        for idx, (fname, title) in enumerate(panel_specs):
            rr = idx // 4
            cc = idx % 4
            ox = 3 + cc * (tw + 4)
            oy = 32 + rr * (th + 22)
            draw.rectangle([ox, oy, ox + tw, oy + 20], fill=(28, 35, 50))
            draw.text((ox + 6, oy + 4), title, fill=(170, 210, 255))
            im = Image.open(vdir / fname).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
            board.paste(im, (ox, oy + 20))

        board.save(bdir / f"{sid}_board.jpg", format="JPEG", quality=84, subsampling=0)

        # Save native 1:1 highlight copy for E4 focus slots + extreme unsegmented slots
        if meta.get("is_focus_slot") or sid in {"A03", "A04", "A06", "A09", "C03", "D07"}:
            crop_src = vdir / "crop_1to1.jpg"
            if crop_src.is_file():
                Image.open(crop_src).save(hdir / f"{sid}_crop_1to1.jpg", format="JPEG", quality=86, subsampling=0)


def build_interactive_html(
    rdir: Path,
    repro: dict[str, Any],
    e2_slots: list[dict[str, str]],
    e4_slots: list[dict[str, str]],
    e6_slots: list[dict[str, str]],
) -> None:
    """Build self-contained 12-view interactive HTML gallery with before/after slider and native 1:1 zoom."""
    e2_by = {r["sample_id"]: r for r in e2_slots}
    e4_by = {r["sample_id"]: r for r in e4_slots}
    e6_by = {r["sample_id"]: r for r in e6_slots}

    slots_payload = []
    for sid, meta in sorted(repro["slot_meta"].items()):
        r2 = e2_by[sid]
        r4 = e4_by[sid]
        r6 = e6_by[sid]
        slots_payload.append({
            "sid": sid,
            "cond": meta["condition"],
            "group": meta["group"],
            "country": meta["country"],
            "focus": bool(meta.get("is_focus_slot")),
            "unseg_pct": round(_flt(r2["unseg_frac_non_ui"]) * 100.0, 1),
            "s0_pct": round(_flt(r6["S0_current_total_frac"]) * 100.0, 1),
            "s123_pct": round(_flt(r6["Verified_S123_recov_frac"]) * 100.0, 2),
            "s5c_pct": round(_flt(r6["S5_cons_total_potential_edit_frac"]) * 100.0, 1),
            "miss_holes": int(r4["hole_sam2_miss_count"]),
            "prot_holes": int(r4["hole_protected_count"]),
        })

    views = [
        ("orig_X.jpg", "1. Original X"),
        ("r42_F.jpg", "2. R4.2 Final F (Baseline)"),
        ("gdino_boxes.jpg", "3. GroundingDINO Boxes & Raw Phrases"),
        ("sam2_instances.jpg", "4. SAM2 Instance Masks"),
        ("semantic_map.jpg", "5. Semantic Label Map"),
        ("t1_protected.jpg", "6. T1 / Protected Union"),
        ("klr_map.jpg", "7. Final K / L / R"),
        ("unseg_overlay.jpg", "8. Unsegmented Overlay"),
        ("failure_attr.jpg", "9. Failure Attribution"),
        ("holes_map.jpg", "10. Internal Holes"),
        ("recoverability_s123.jpg", "11. Potential Recoverability (S1-S3 + Unseg)"),
        ("shadow_edges.jpg", "12. Shadow-Edge Overlay"),
    ]
    opts_left = "\n".join(
        f'      <option value="{fn}"{" selected" if fn == "orig_X.jpg" else ""}>{lbl}</option>' for fn, lbl in views
    )
    opts_right = "\n".join(
        f'      <option value="{fn}"{" selected" if fn == "failure_attr.jpg" else ""}>{lbl}</option>' for fn, lbl in views
    )

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>GeoCERA Round 11.1 — Stage 1 Segmentation Coverage, Failure Attribution & Recoverability Audit</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0f1218; color: #e8ecf2; }}
  header {{ padding: 14px 22px; background: #171c26; border-bottom: 1px solid #2a3242; }}
  h1 {{ margin: 0 0 6px; font-size: 1.22rem; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.78rem; background:#1f6f50; color:#fff; font-weight:600; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; padding:12px 22px; background:#141923; border-bottom:1px solid #262e3d; }}
  select, button, input[type=range] {{ background:#1f2636; color:#e8ecf2; border:1px solid #364156; border-radius:6px; padding:6px 10px; font-size:0.86rem; }}
  .main {{ padding:16px 22px; max-width:1620px; margin:0 auto; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; font-size:0.85rem; }}
  .pill {{ background:#1a2130; border:1px solid #2e384d; padding:6px 12px; border-radius:6px; }}
  .slider-wrap {{ position:relative; overflow:auto; border:1px solid #303a4f; border-radius:8px; background:#090b10; }}
  .slider-box {{ position:relative; display:inline-block; width:100%; }}
  .slider-box.zoom11 {{ width:1536px; }}
  .slider-box img {{ display:block; width:100%; height:auto; user-select:none; }}
  .slider-top {{ position:absolute; top:0; left:0; height:100%; overflow:hidden; border-right:2px solid #f39c12; }}
  .slider-top img {{ width:100%; max-width:none; }}
  .grid-maps {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:12px; margin-top:16px; }}
  .card {{ background:#161b26; border:1px solid #2a3347; border-radius:8px; padding:10px; }}
  .card h3 {{ margin:0 0 8px; font-size:0.88rem; color:#9ec5fe; }}
  .card img {{ width:100%; border-radius:4px; display:block; }}
  .figs {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(560px, 1fr)); gap:14px; margin-top:20px; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 Round 11.1 — Stage 1 Segmentation Coverage, Failure Attribution & Recoverability Audit (40 Slots)</h1>
  <span class="badge">CPU-ONLY CACHE AUDIT (0.0000 GPU-h) · ZERO NEW MODEL INFERENCE · R4.2 BASELINE & HARD KEEP UNCHANGED</span>
</header>
<div class="controls">
  <label>Slot: <select id="slotSel"></select></label>
  <label>Left (Before):
    <select id="leftSel">
{opts_left}
    </select>
  </label>
  <label>Right (After / Layer):
    <select id="rightSel">
{opts_right}
    </select>
  </label>
  <label>Split: <input id="splitRange" type="range" min="0" max="100" value="50" /></label>
  <button id="zoomBtn" type="button">Toggle 1:1 Native (1536×662)</button>
</div>
<div class="main">
  <div id="statsBar" class="stats"></div>
  <div class="slider-wrap">
    <div id="sliderBox" class="slider-box">
      <img id="imgRight" src="" alt="Right layer" />
      <div id="sliderTop" class="slider-top" style="width:50%;">
        <img id="imgLeft" src="" alt="Left layer" />
      </div>
    </div>
  </div>
  <div class="grid-maps">
    <div class="card"><h3>GroundingDINO Boxes & Raw Phrases</h3><img id="mGdino" src="" /></div>
    <div class="card"><h3>SAM2 Instance Masks</h3><img id="mSam2" src="" /></div>
    <div class="card"><h3>Semantic Label Map</h3><img id="mSem" src="" /></div>
    <div class="card"><h3>T1 / Protected Union (Red=Raw, Yellow=3px Dilation, Orange=Veh)</h3><img id="mT1" src="" /></div>
    <div class="card"><h3>Final K / L / R (Pink=Unseg, Red=T1, Orange=XAI, Blue=L, Green=R)</h3><img id="mKlr" src="" /></div>
    <div class="card"><h3>Failure Attribution (Cyan=Hole, Orange=In Edit Box, Red=No Box)</h3><img id="mFail" src="" /></div>
    <div class="card"><h3>Internal Holes (Red=Prot, Purple=Other Sem, Cyan=SAM2 Miss, Yellow=Uncert)</h3><img id="mHoles" src="" /></div>
    <div class="card"><h3>Potential Recoverability (Yellow=S1/S2, Cyan=S3 Holes, Orange=Unseg Pending E3/XAI)</h3><img id="mRecov" src="" /></div>
    <div class="card"><h3>Shadow-Edge Overlay (Cyan=Chromatic, Yellow=Achromatic, Red=Material)</h3><img id="mShad" src="" /></div>
    <div class="card"><h3>Native 1:1 Crop Strip (Original X | Failure Attribution | Holes)</h3><img id="mCrop" src="" /></div>
    <div class="card"><h3>E3 Stratified 12-Point Visual Annotation Contact Sheet</h3><img id="mE3pts" src="" /></div>
  </div>
  <h2 style="margin-top:24px;">Aggregate Scientific Figures (8 Required Figures, 40 Locked B3 Slots)</h2>
  <div class="figs">
    <div class="card"><h3>Fig 1 — Stage 1 Coverage Funnel</h3><img src="figures/fig1_stage1_coverage_funnel.png" /></div>
    <div class="card"><h3>Fig 2 — K Decomposition by Condition & Group</h3><img src="figures/fig2_k_decomposition_by_condition.png" /></div>
    <div class="card"><h3>Fig 3 — E3 Unsegmented Semantic Composition (Agent Annotation)</h3><img src="figures/fig3_e3_unsegmented_semantic_composition.png" /></div>
    <div class="card"><h3>Fig 4 — Failure Attribution: Detection vs SAM2 vs Taxonomy vs Safety</h3><img src="figures/fig4_failure_attribution_det_vs_seg_vs_tax.png" /></div>
    <div class="card"><h3>Fig 5 — E4 Fragmentation, Hole Taxonomy & Closing Sensitivity</h3><img src="figures/fig5_e4_fragmentation_and_hole_distribution.png" /></div>
    <div class="card"><h3>Fig 6 — E6 Counterfactual Recoverability Scenarios S0-S5</h3><img src="figures/fig6_e6_recoverability_scenarios_s0_s5.png" /></div>
    <div class="card"><h3>Fig 7 — Protection Floor vs Potential Editable Coverage</h3><img src="figures/fig7_protection_vs_potential_edit_coverage.png" /></div>
    <div class="card"><h3>Fig 8 — E7 Cross-Round Attribution & normal_cos_sim Proof</h3><img src="figures/fig8_e7_cross_round_failure_attribution.png" /></div>
  </div>
</div>
<script>
const SLOTS = {json.dumps(slots_payload)};
const slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const splitRange = document.getElementById('splitRange');
const sliderTop = document.getElementById('sliderTop');
const sliderBox = document.getElementById('sliderBox');
const imgLeft = document.getElementById('imgLeft');
const imgRight = document.getElementById('imgRight');

SLOTS.forEach((s, i) => {{
  const o = document.createElement('option');
  o.value = i;
  o.textContent = `${{s.sid}} (${{s.country}} | ${{s.cond}} | Unseg=${{s.unseg_pct}}%${{s.focus ? ' | E4-Focus' : ''}})`;
  slotSel.appendChild(o);
}});

function syncWidth() {{
  imgLeft.style.width = sliderBox.clientWidth + 'px';
}}

function render() {{
  const s = SLOTS[Number(slotSel.value)];
  const base = `viz/${{s.sid}}/`;
  imgLeft.src = base + leftSel.value;
  imgRight.src = base + rightSel.value;
  document.getElementById('mGdino').src = base + 'gdino_boxes.jpg';
  document.getElementById('mSam2').src = base + 'sam2_instances.jpg';
  document.getElementById('mSem').src = base + 'semantic_map.jpg';
  document.getElementById('mT1').src = base + 't1_protected.jpg';
  document.getElementById('mKlr').src = base + 'klr_map.jpg';
  document.getElementById('mFail').src = base + 'failure_attr.jpg';
  document.getElementById('mHoles').src = base + 'holes_map.jpg';
  document.getElementById('mRecov').src = base + 'recoverability_s123.jpg';
  document.getElementById('mShad').src = base + 'shadow_edges.jpg';
  document.getElementById('mCrop').src = base + 'crop_1to1.jpg';
  document.getElementById('mE3pts').src = `e3_points/${{s.sid}}_points.jpg`;
  document.getElementById('statsBar').innerHTML =
    `<span class="pill"><b>${{s.sid}}</b> (${{s.country}}, ${{s.group}}, Cond ${{s.cond}})</span>` +
    `<span class="pill">Unsegmented: <b>${{s.unseg_pct}}% NUI</b></span>` +
    `<span class="pill">S0 Current (L+R): <b>${{s.s0_pct}}%</b></span>` +
    `<span class="pill">Verified S1-S3: <b>+${{s.s123_pct}}%</b></span>` +
    `<span class="pill">S5 Cons Potential (Pending XAI): <b>${{s.s5c_pct}}%</b></span>` +
    `<span class="pill">Holes (Miss / Prot): <b>${{s.miss_holes}} / ${{s.prot_holes}}</b></span>`;
  setTimeout(syncWidth, 60);
}}

splitRange.addEventListener('input', () => {{
  sliderTop.style.width = splitRange.value + '%';
  syncWidth();
}});
document.getElementById('zoomBtn').addEventListener('click', () => {{
  sliderBox.classList.toggle('zoom11');
  syncWidth();
}});
slotSel.addEventListener('change', render);
leftSel.addEventListener('change', render);
rightSel.addEventListener('change', render);
window.addEventListener('resize', syncWidth);
render();
</script>
</body>
</html>
"""
    (rdir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Publish Round 11.1 8 figures, 40 boards, highlights & 12-view index.html")
    p.add_argument("--report-dir", type=Path, required=True)
    args = p.parse_args()

    rdir = args.report_dir
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    repro = json.loads((rdir / "reproducibility.json").read_text(encoding="utf-8"))
    funnel = _read_csv(rdir / "e1-pipeline-funnel.csv")
    e2_slots = _read_csv(rdir / "e2-per-slot.csv")
    e3_sum = _read_csv(rdir / "e3-summary-ht.csv")
    e4_masks = _read_csv(rdir / "e4-per-mask.csv")
    e4_holes = _read_csv(rdir / "e4-per-hole.csv")
    e4_slots = _read_csv(rdir / "e4-per-slot-summary.csv")
    e6_slots = _read_csv(rdir / "e6-per-slot-recoverability.csv")
    e6_sum = _read_csv(rdir / "e6-summary-recoverability.csv")
    e7_cross = _read_csv(rdir / "e7-cross-round-matrix.csv")
    e7_shadow = _read_csv(rdir / "e7-shadow-unseg-attribution.csv")
    e7_norm = _read_csv(rdir / "e7-normal-cos-audit.csv")

    make_fig1_stage1_funnel(funnel, e2_slots, fdir / "fig1_stage1_coverage_funnel.png")
    make_fig2_k_decomp_by_condition(e2_slots, fdir / "fig2_k_decomposition_by_condition.png")
    make_fig3_e3_unseg_composition(e3_sum, fdir / "fig3_e3_unsegmented_semantic_composition.png")
    make_fig4_failure_attribution(e2_slots, fdir / "fig4_failure_attribution_det_vs_seg_vs_tax.png")
    make_fig5_e4_fragmentation_and_holes(e4_masks, e4_holes, e4_slots, fdir / "fig5_e4_fragmentation_and_hole_distribution.png")
    make_fig6_recoverability_s0_s5(e6_sum, fdir / "fig6_e6_recoverability_scenarios_s0_s5.png")
    make_fig7_protection_vs_potential_edit(e2_slots, e6_slots, fdir / "fig7_protection_vs_potential_edit_coverage.png")
    make_fig8_e7_cross_round_and_normal_audit(e7_cross, e7_shadow, e7_norm, fdir / "fig8_e7_cross_round_failure_attribution.png")

    build_40_boards_and_highlights(rdir, repro, e2_slots, e4_slots, e6_slots)
    build_interactive_html(rdir, repro, e2_slots, e4_slots, e6_slots)
    print(f"[round11.1 gallery] Published 8 figures, 40 diagnostic boards, focus 1:1 highlights, and 12-view index.html under {rdir}")


if __name__ == "__main__":
    main()
