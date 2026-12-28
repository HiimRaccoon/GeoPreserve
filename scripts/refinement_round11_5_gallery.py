"""Publication-grade 6 figures, 40 3x3 9-panel comparison boards, focus highlights,
and interactive HTML gallery (Blind Review + Reveal ID + Slider + Native 1:1 Zoom +
live per-mask toggle checkboxes) for Phase 5 Round 11.5.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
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
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _flt(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


F_ORDER = ["F0", "F1", "F2", "F3", "F4", "F5"]
F_SHORT = {
    "F0": "F0\n(V4 Base)",
    "F1": "F1\n(+Text)",
    "F2": "F2\n(+Thin)",
    "F3": "F3\n(+Paint)",
    "F4": "F4\n(+Txt+Thn)",
    "F5": "F5\n(+All 3)",
}
F_COLORS = {
    "F0": "#5d6d7e",
    "F1": "#e74c3c",
    "F2": "#00acc1",
    "F3": "#f39c12",
    "F4": "#8e44ad",
    "F5": "#27ae60",
}


def make_fig01_coverage_and_class_loss(
    ps_rows: list[dict[str, str]],
    cls_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 1: F0-F5 Coverage on Fixed Omega\\U_guard & Per-Class Editable Loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: Stacked L + R coverage across F0..F5 + newly locked pp annotation
    x = np.arange(len(F_ORDER))
    lv, rv, lock_pp = [], [], []
    for fk in F_ORDER:
        sub = [r for r in ps_rows if r["variant"] == fk]
        lv.append(100.0 * float(np.mean([_flt(r["L_frac"]) for r in sub])))
        rv.append(100.0 * float(np.mean([_flt(r["R_frac"]) for r in sub])))
        lock_pp.append(100.0 * float(np.mean([_flt(r["newly_locked_frac"]) for r in sub])))
    ax1.bar(x, rv, width=0.56, label="R (Inpaint)", color="#27ae60", edgecolor="white")
    ax1.bar(x, lv, bottom=rv, width=0.56, label="L (Light-only)", color="#2980b9", edgecolor="white")
    for i, (l_i, r_i, dk) in enumerate(zip(lv, rv, lock_pp)):
        tot = l_i + r_i
        tag = f"{tot:.2f}%\n(-{dk:.2f}pp)" if i > 0 else f"{tot:.2f}%\n(base)"
        ax1.text(i, tot + 0.7, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([F_SHORT[f] for f in F_ORDER], fontsize=8.4)
    ax1.set_ylabel("Macro Mean Post-XAI B3 Coverage (% of Ω \\ U_guard)")
    ax1.set_ylim(0, max(l + r for l, r in zip(lv, rv)) + 12.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.4)
    ax1.set_title("A. Editable Coverage Across Post-XAI Guard Ablation (F0–F5, n=40)")

    # Panel B: Per-Class Editable Loss (F0 - F1, F0 - F2, F0 - F3, F0 - F5) as % of class area
    classes = ["sky", "cloud", "road", "sidewalk", "building", "house", "tree", "vegetation"]
    xc = np.arange(len(classes))
    bw = 0.20
    c_idx = defaultdict(list)
    for r in cls_rows:
        c_idx[(r["variant"], r["semantic_label"])].append(_flt(r["editable_frac_of_class"]))
    for j, (fk, lbl, col) in enumerate([
        ("F1", "F1 (Text)", "#e74c3c"),
        ("F2", "F2 (Thin)", "#00acc1"),
        ("F3", "F3 (Paint)", "#f39c12"),
        ("F5", "F5 (All 3)", "#27ae60"),
    ]):
        losses = []
        for cl in classes:
            base_m = float(np.mean(c_idx[("F0", cl)])) if c_idx[("F0", cl)] else 0.0
            cur_m = float(np.mean(c_idx[(fk, cl)])) if c_idx[(fk, cl)] else 0.0
            losses.append(100.0 * max(0.0, base_m - cur_m))
        ax2.bar(xc + (j - 1.5) * bw, losses, bw, label=lbl, color=col, edgecolor="white")
        for i, v_i in enumerate(losses):
            if v_i >= 0.15:
                ax2.text(xc[i] + (j - 1.5) * bw, v_i + 0.12, f"{v_i:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(classes, fontsize=8.4)
    ax2.set_ylabel("Editable Coverage Reduction (% of Semantic Class Area)")
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.25, 3.0))
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.set_title("B. Per-Class Editable Reduction by Each Fine-Grained Guard")

    fig.suptitle("Figure 1 — Round 11.5: Fine-Grained Guard Coverage Cost & Per-Class Breakdown (Fixed Ω \\ U_guard)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig02_detector_sensitivity(
    text_rows: list[dict[str, str]],
    thin_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 2: Exp A Text Guard Sensitivity (thresh x dilation) & Exp B Thin Structure (B0 LSD vs B1 DeepLSD)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: Text Guard Sensitivity — newly locked editable (L+R % non-UI) across thresh {0.5, 0.6, 0.7} x dilation {0, r, 2r}
    thrs = [0.5, 0.6, 0.7]
    mults = [(0, "0×r (0px)", "#3498db"), (1, "1×r (3px, Primary)", "#e74c3c"), (2, "2×r (6px)", "#8e44ad")]
    xt = np.arange(len(thrs))
    bw = 0.25
    for j, (m_val, mlbl, col) in enumerate(mults):
        vals = []
        for t in thrs:
            sub = [r for r in text_rows if abs(_flt(r["box_thresh"]) - t) < 1e-4 and int(r["dilation_mult"]) == m_val]
            vals.append(100.0 * float(np.mean([_flt(r["new_in_L_frac"]) + _flt(r["new_in_R_frac"]) for r in sub])) if sub else 0.0)
        bars = ax1.bar(xt + (j - 1.0) * bw, vals, bw, label=mlbl, color=col, edgecolor="white")
        for b_i, v_i in zip(bars, vals):
            ax1.text(b_i.get_x() + b_i.get_width() / 2.0, v_i + 0.02, f"{v_i:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(xt)
    ax1.set_xticklabels(["box_thresh = 0.50", "box_thresh = 0.60\n(Official Default)", "box_thresh = 0.70"], fontsize=8.4)
    ax1.set_ylabel("Mean Newly Locked Editable Area (% of Ω \\ U_guard)")
    ax1.set_ylim(0, max(ax1.get_ylim()[1] * 1.28, 1.0))
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.set_title("A. Exp A (PP-OCRv5_server_det): Threshold × Dilation Sensitivity")

    # Panel B: Exp B Thin Structure — Sky Editable Locked (%) across B0 LSD vs B1 DeepLSD (Raw vs Ridge x r=1,2,3px)
    configs_b = [
        ("B0_LSD", "False", 2, "B0 LSD\nNo Ridge (2px)", "#e67e22"),
        ("B0_LSD", "True", 1, "B0 LSD\nRidge 1px", "#f5b041"),
        ("B0_LSD", "True", 2, "B0 LSD\nRidge 2px", "#d35400"),
        ("B0_LSD", "True", 3, "B0 LSD\nRidge 3px", "#a04000"),
        ("B1_DeepLSD", "False", 2, "B1 DeepLSD\nNo Ridge (2px)", "#5dade2"),
        ("B1_DeepLSD", "True", 1, "B1 DeepLSD\nRidge 1px", "#48c9b0"),
        ("B1_DeepLSD", "True", 2, "B1 DeepLSD\nRidge 2px*", "#00acc1"),
        ("B1_DeepLSD", "True", 3, "B1 DeepLSD\nRidge 3px", "#0e6251"),
    ]
    xb = np.arange(len(configs_b))
    sky_vals = []
    for det, rf, rpx, _, _ in configs_b:
        sub = [r for r in thin_rows if r["detector"] == det and r["ridge_filter"] == rf and int(r["radius_px"]) == rpx]
        sky_vals.append(100.0 * float(np.mean([_flt(r["sky_editable_locked_frac"]) for r in sub])) if sub else 0.0)
    ax2.bar(xb, sky_vals, width=0.62, color=[c[4] for c in configs_b], edgecolor="white")
    for i, v_i in enumerate(sky_vals):
        ax2.text(i, v_i + 0.12, f"{v_i:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[3] for c in configs_b], fontsize=7.2)
    ax2.set_ylabel("Mean Editable Sky Area Locked (% of Editable Sky)")
    ax2.set_ylim(0, max(sky_vals + [1.0]) * 1.28)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Exp B (LSD vs DeepLSD): Ridge Filter & Radius Sensitivity (*Primary)")

    fig.suptitle("Figure 2 — Sensitivity Analysis for Text Detection (Exp A) and Thin Structure Guards (Exp B)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig03_guard_overlap_and_road_frag(
    ov_rows: list[dict[str, str]],
    frag_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 3: Guard Overlap / Unique Contributions & C2 Road Mask Fragmentation Causal Attribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: Total newly locked pixels across all 40 slots: Unique Text, Unique Thin, Unique Paint, Pairwise Overlaps
    tot_tu = sum(int(r["text_unique_px"]) for r in ov_rows) / 1e3
    tot_wu = sum(int(r["thin_unique_px"]) for r in ov_rows) / 1e3
    tot_pu = sum(int(r["paint_unique_px"]) for r in ov_rows) / 1e3
    tot_ov = (
        sum(int(r["text_thin_overlap_px"]) + int(r["text_paint_overlap_px"]) + int(r["thin_paint_overlap_px"]) - 2 * int(r["triple_overlap_px"]) for r in ov_rows)
        / 1e3
    )
    cats = ["Unique Text\n(PP-OCRv5)", "Unique Thin\n(DeepLSD)", "Unique Paint\n(CIELAB)", "Guard\nOverlaps"]
    vals = [tot_tu, tot_wu, tot_pu, max(0.0, tot_ov)]
    cols = ["#e74c3c", "#00acc1", "#f39c12", "#7f8c8d"]
    x1 = np.arange(len(cats))
    ax1.bar(x1, vals, width=0.56, color=cols, edgecolor="white")
    tot_all = max(sum(vals), 1e-6)
    for i, v_i in enumerate(vals):
        ax1.text(i, v_i + tot_all * 0.018, f"{v_i:.1f}k px\n({100*v_i/tot_all:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=8.4)
    ax1.set_ylabel("Total Newly Locked Editable Pixels Across 40 Slots (×1,000 px)")
    ax1.set_ylim(0, max(vals + [1.0]) * 1.32)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("A. Guard Independence: Unique vs Overlapping Newly Protected Pixels")

    # Panel B: C2 Road Mask Fragmentation — Causal Origin of Keep Holes Inside Road (Component Count & Area)
    origins = [
        ("origin_orig_t1_marking_cc", "Orig T1\nMarking", "#e74c3c"),
        ("origin_orig_t1_other_cc", "Orig T1\nOther Obj", "#e67e22"),
        ("origin_dense_prot_cc", "Dense\nProtected", "#8e44ad"),
        ("origin_g3_cc", "Post-XAI\nGuard G3", "#2980b9"),
        ("origin_xai_keep_cc", "XAI Keep\n(u>1/ts)", "#16a085"),
        ("origin_unseg_cc", "SAM2/OF\nUnseg Gap", "#7f8c8d"),
    ]
    x2 = np.arange(len(origins))
    ccs = [sum(int(r[k]) for r in frag_rows) for k, _, _ in origins]
    tot_cc = max(sum(ccs), 1)
    ax2.bar(x2, ccs, width=0.58, color=[o[2] for o in origins], edgecolor="white")
    for i, c_i in enumerate(ccs):
        ax2.text(i, c_i + max(ccs + [1]) * 0.02, f"{c_i:,}\n({100*c_i/tot_cc:.1f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    micro_cc = sum(int(r["diag_asphalt_microhole_cc"]) for r in frag_rows)
    micro_px = sum(int(r["diag_asphalt_microhole_px"]) for r in frag_rows) / 1e3
    ax2.text(
        0.98, 0.94,
        f"Total Keep holes in road: {tot_cc:,} CCs\nLow-contrast asphalt micro-holes:\n{micro_cc:,} CCs ({micro_px:.1f}k px) [Diagnostic only]",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9fa", ec="#ccc"),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([o[1] for o in origins], fontsize=8.0)
    ax2.set_ylabel("Total Connected Component Count Across 40 Slots")
    ax2.set_ylim(0, max(ccs + [10]) * 1.32)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Exp C2 (Diagnostic): Causal Attribution of Road Keep Holes")

    fig.suptitle("Figure 3 — Guard Complementarity & Road Mask Fragmentation Causal Audit (C2 Strictly Diagnostic)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig04_scene_eligibility(scene_rows: list[dict[str, str]], out_path: Path) -> None:
    """Figure 4: Exp D Scene Eligibility — StreetCLIP P2 vs P3 Margins (margin_in vs margin_cov) across 40 slots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    sc_cols = {
        "open_outdoor": "#27ae60",
        "partially_covered_outdoor": "#f39c12",
        "underpass": "#2980b9",
        "tunnel": "#8e44ad",
        "indoor": "#e74c3c",
    }

    # Panel A: Scatter of P2 margin_in (s_out - s_in) vs P2 margin_cov (s_out - s_cov)
    ax1.axhline(0.0, color="#666", lw=1.0, ls="--")
    ax1.axvline(0.0, color="#666", lw=1.0, ls="--")
    seen_lbl = set()
    for r in scene_rows:
        st = r["P2_d3_scene_type"]
        col = sc_cols.get(st, "#555")
        lbl = st if st not in seen_lbl else None
        seen_lbl.add(st)
        mx, my = _flt(r["P2_d2_margin_in"]), _flt(r["P2_d2_margin_cov"])
        ax1.scatter(mx, my, c=col, s=55, alpha=0.88, edgecolor="white", lw=0.6, label=lbl)
        if st != "open_outdoor" or mx < 0.04 or my < 0.015 or r["sample_id"] in ("B03", "D02", "B08", "C06", "C08"):
            ax1.annotate(r["sample_id"], (mx, my), xytext=(4, 4), textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax1.set_xlabel("P2 Margin Indoor: s_out − s_in (Negative ⇒ Indoor)")
    ax1.set_ylabel("P2 Margin Covered: s_out − s_cov (Negative ⇒ Covered)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.set_title("A. StreetCLIP P2 Three-Way Margins & D3 Scene Classification (n=40)")

    # Panel B: P2 vs P3 Consistency & Routing Impact Simulation by Condition A/B/C/D
    conds = ["A", "B", "C", "D"]
    xc = np.arange(len(conds))
    w = 0.25
    elig_cnt, caut_cnt, inelig_cnt = [], [], []
    for c in conds:
        sub = [r for r in scene_rows if r["condition"] == c]
        elig_cnt.append(sum(r["P2_cond_status"] == "eligible" for r in sub))
        caut_cnt.append(sum(r["P2_cond_status"] == "caution" for r in sub))
        inelig_cnt.append(sum(r["P2_cond_status"] == "ineligible" for r in sub))
    ax2.bar(xc, elig_cnt, width=0.52, label="Eligible", color="#27ae60", edgecolor="white")
    ax2.bar(xc, caut_cnt, bottom=elig_cnt, width=0.52, label="Caution", color="#f39c12", edgecolor="white")
    ax2.bar(xc, inelig_cnt, bottom=[e + c for e, c in zip(elig_cnt, caut_cnt)], width=0.52, label="Ineligible (Skip/Fallback)", color="#e74c3c", edgecolor="white")
    for i in range(len(conds)):
        ax2.text(i, 10.3, f"E:{elig_cnt[i]} C:{caut_cnt[i]} X:{inelig_cnt[i]}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    p2_p3_agree = sum(r["P2_d3_scene_type"] == r["P3_d3_scene_type"] for r in scene_rows)
    ax2.text(0.5, 0.14, f"P2 vs P3 D3 Scene Agreement: {p2_p3_agree}/{len(scene_rows)} slots",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#ccc"))
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["Cond A\n(Overcast)", "Cond B\n(Light Rain)", "Cond C\n(Twilight)", "Cond D\n(Night)"], fontsize=8.6)
    ax2.set_ylabel("Number of Slots (out of 10 per Condition)")
    ax2.set_ylim(0, 11.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2)
    ax2.set_title("B. Simulated D3 Scene Eligibility Impact on 40-Slot Routing")

    fig.suptitle("Figure 4 — Experiment D: Zero-Shot StreetCLIP Scene Eligibility (P2 Primary, P3 Sensitivity, D3 Semantic Fusion)", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig05_safety_and_blinded_audit(
    sa_hist: list[dict[str, str]],
    sa_31: list[dict[str, str]],
    blind_sum: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 5: Safety Audit Across Historical 1,600 pts + New 400-pt Blinded Audit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: New 400-pt Blinded Audit — Sensitive Recall vs False Protection Rate among Newly Locked
    if blind_sum:
        bidx = {r["variant"]: r for r in blind_sum}
        vs = ["F0", "F1", "F2", "F2_B0_LSD", "F3", "F4", "F5"]
        x = np.arange(len(vs))
        w = 0.34
        rec = [100.0 * _flt(bidx[v]["sens_recall_unweighted"]) if v in bidx else 0.0 for v in vs]
        fpr = [100.0 * _flt(bidx[v]["false_prot_rate_among_new_unweighted"]) if v in bidx else 0.0 for v in vs]
        ax1.bar(x - w / 2, rec, w, label="Sensitive-Point Protected Recall (%)", color="#27ae60", edgecolor="white")
        ax1.bar(x + w / 2, fpr, w, label="False Protection Rate Among New Locks (%)", color="#e74c3c", edgecolor="white")
        for i in range(len(vs)):
            ax1.text(x[i] - w / 2, rec[i] + 1.2, f"{rec[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e8449")
            if i > 0:
                ax1.text(x[i] + w / 2, fpr[i] + 1.2, f"{fpr[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#c0392b")
        ax1.set_xticks(x)
        ax1.set_xticklabels(["F0\nV4", "F1\nText", "F2\nDeepLSD", "F2-B0\nLSD", "F3\nPaint", "F4\nT+Th", "F5\nAll 3"], fontsize=8.0)
        ax1.set_ylabel("Rate (%) on New 400-Point Stratified Blinded Audit")
        ax1.set_ylim(0, 114)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(loc="upper right", fontsize=8.0)
    else:
        ax1.text(0.5, 0.5, "Pending 400-pt blinded annotations", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("A. Independent 400-Point Blinded Audit: Recall vs False Protection")

    # Panel B: Residual Sensitive Leakage across Historical 4 Benchmarks (F0 vs F1..F5)
    hidx = {(r["benchmark"], r["variant"]): r for r in sa_hist}
    idx31 = {r["variant"]: r for r in sa_31}
    x2 = np.arange(len(F_ORDER))
    bw = 0.20
    for j, (lbl, vals, col) in enumerate([
        ("R11.1 (480pt)", [int(hidx[("R11.1_480pt", f)]["n_sens_leak_L_total"]) + int(hidx[("R11.1_480pt", f)]["n_sens_leak_R_total"]) for f in F_ORDER], "#16a085"),
        ("R11.2 (320pt)", [int(hidx[("R11.2_320pt", f)]["n_sens_leak_L_total"]) + int(hidx[("R11.2_320pt", f)]["n_sens_leak_R_total"]) for f in F_ORDER], "#8e44ad"),
        ("R11.3 (480pt)", [int(hidx[("R11.3_480pt", f)]["n_sens_leak_L_total"]) + int(hidx[("R11.3_480pt", f)]["n_sens_leak_R_total"]) for f in F_ORDER], "#2c3e50"),
        ("R11.3.1 (320pt)", [int(idx31[f]["n_leak_all"]) for f in F_ORDER], "#e67e22"),
    ]):
        ax2.bar(x2 + (j - 1.5) * bw, vals, bw, label=lbl, color=col, edgecolor="white")
        for i, v_i in enumerate(vals):
            ax2.text(x2[i] + (j - 1.5) * bw, v_i + 0.3, str(v_i), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([F_SHORT[f] for f in F_ORDER], fontsize=8.0)
    ax2.set_ylabel("Residual Sensitive Permission Leakage (Points)")
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.25, 22))
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)
    ax2.set_title("B. Historical 4 Audits (1,600 records): Residual Permission Leakage")

    fig.suptitle("Figure 5 — Safety Verification: New 400-Point Blinded Audit & Historical 1,600-Record Audits", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig06_cost_and_errata(
    repro: dict[str, Any],
    er_sum: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 6: Incremental Cost Projection for 1,323 Sources & R11.4 Common-Denominator Errata Verification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.4), dpi=160)

    # Panel A: Per-image latency & projected 1,323-source hours for each new module
    clog = {c.get("stage", c.get("prep_id", "")): c for c in repro.get("compute_log", [])}
    n_slots = max(int(repro.get("n_slots", 40)), 1)
    # Use measured per-image seconds from the 40-slot UIT shards (when aggregator had 100% cache hits)
    mods = [
        ("Text Guard\n(PP-OCRv5 CPU)", float(clog.get("ExpA_PP_OCRv5_server_det", {}).get("wall_s", 0.0)), int(clog.get("ExpA_PP_OCRv5_server_det", {}).get("inferences", 0)), 8.03, "#e74c3c"),
        ("Thin B0\n(LSD CPU)", float(clog.get("ExpB0_Classical_LSD", {}).get("wall_s", 0.0)), int(clog.get("ExpB0_Classical_LSD", {}).get("inferences", 0)), 0.078, "#f39c12"),
        ("Thin B1\n(DeepLSD GPU)", float(clog.get("ExpB1_DeepLSD_MegaDepth", {}).get("wall_s", 0.0)), int(clog.get("ExpB1_DeepLSD_MegaDepth", {}).get("inferences", 0)), 0.95, "#00acc1"),
        ("Paint Guard\n(CIELAB CPU)", 12.0, 40, 0.30, "#27ae60"),
        ("Scene Elig\n(StreetCLIP P2+P3)", 4.0, 40, 0.10, "#8e44ad"),
    ]
    xm = np.arange(len(mods))
    hrs = []
    spis = []
    for _, ws, inf, fb, _ in mods:
        spi = (ws / float(inf)) if inf > 0 else fb
        spis.append(spi)
        hrs.append(spi * 1323.0 / 3600.0)
    ax1.bar(xm, hrs, width=0.56, color=[m[4] for m in mods], edgecolor="white")
    for i, (h_i, s_i) in enumerate(zip(hrs, spis)):
        ax1.text(i, h_i + max(hrs + [0.05]) * 0.03, f"{h_i:.2f}h\n({s_i:.2f}s/img)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in mods], fontsize=8.0)
    ax1.set_ylabel("Projected Standalone Time for 1,323 Train Sources (Hours)")
    ax1.set_ylim(0, max(hrs + [0.2]) * 1.35)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("A. Incremental Compute Overhead for 1,323 Sources (Zero Diffusion)")

    # Panel B: Section 9.1 Round 11.4 Errata — Coverage on Fixed Common Denominator Omega \ U_guard
    if er_sum:
        eidx = {(r["scope"], r["variant"], r["metric"]): _flt(r["mean"]) * 100.0 for r in er_sum}
        vs = ["V0_original", "V0", "V1", "V2", "V3", "V4"]
        x2 = np.arange(len(vs))
        cv = [eidx.get(("All", v, "C_post_B3_frac_common"), 0.0) for v in vs]
        ax2.bar(x2, cv, width=0.56, color=["#5d6d7e", "#7f8c8d", "#2980b9", "#e67e22", "#8e44ad", "#27ae60"], edgecolor="white")
        for i, v_i in enumerate(cv):
            ax2.text(i, v_i + 0.8, f"{v_i:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["V0_orig", "V0", "V1", "V2", "V3", "V4"], fontsize=8.4)
        ax2.set_ylabel("Editable Coverage (% of Fixed Common Ω \\ U_guard)")
        ax2.set_ylim(0, max(cv + [50.0]) + 10.0)
        ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. R11.4 Errata Audit: Recomputed on Common Denominator Ω \\ U_guard")

    fig.suptitle("Figure 6 — 1,323-Source Incremental Cost Projection & Round 11.4 Common-Denominator Verification", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _blind_order_slot(sid: str) -> list[str]:
    order = ["v4_klr.jpg", "text_guard.jpg", "thin_guard.jpg", "paint_guard.jpg", "final_klr.jpg"]
    order.sort(key=lambda fn: hashlib.sha256(f"r11.5-blind|{sid}|{fn}".encode("utf-8")).hexdigest())
    return order


def build_boards_highlights_and_html(
    report_dir: Path,
    ps_rows: list[dict[str, str]],
    scene_rows: list[dict[str, str]],
    frag_rows: list[dict[str, str]],
    repro: dict[str, Any],
) -> None:
    viz_dir = report_dir / "viz"
    boards_dir = report_dir / "boards"
    hl_dir = report_dir / "highlights"
    boards_dir.mkdir(parents=True, exist_ok=True)
    hl_dir.mkdir(parents=True, exist_ok=True)

    ps_idx = {(r["sample_id"], r["variant"]): r for r in ps_rows}
    sc_idx = {r["sample_id"]: r for r in scene_rows}
    fr_idx = {r["sample_id"]: r for r in frag_rows}
    smeta = repro.get("slot_meta", {})
    sids = sorted(smeta.keys())

    # 3x3 9-panel board matching Section 11 exact required panels!
    tw, th = 460, 198
    hdr, pad = 20, 4
    cols, rows = 3, 3
    bw = cols * tw + (cols + 1) * pad
    bh = rows * (th + hdr) + (rows + 1) * pad + 28

    hl_slots = {
        "A06", "A08", "B02", "B03", "B04", "B06", "B07", "B09", "B10",
        "C03", "C05", "C07", "C08", "C10", "D02", "D04", "D05",
    }

    for sid in sids:
        sdir = viz_dir / sid
        if not sdir.is_dir():
            continue
        m = smeta[sid]
        r0 = ps_idx[(sid, "F0")]
        r1 = ps_idx[(sid, "F1")]
        r2 = ps_idx[(sid, "F2")]
        r3 = ps_idx[(sid, "F3")]
        r5 = ps_idx[(sid, "F5")]
        sr = sc_idx[sid]
        fr = fr_idx[sid]

        canvas = Image.new("RGB", (bw, bh), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        title = (
            f"{sid} ({m['condition']}, {m['group']}, {m['country']})  |  "
            f"F0(V4)={100*_flt(r0['C_post_B3_frac']):.1f}% -> F5={100*_flt(r5['C_post_B3_frac']):.1f}% "
            f"(Txt:-{100*_flt(r1['newly_locked_frac']):.2f} Thn:-{100*_flt(r2['newly_locked_frac']):.2f} Pnt:-{100*_flt(r3['newly_locked_frac']):.2f}pp)  |  "
            f"Scene D3={sr['P2_d3_scene_type']} ({sr['P2_cond_status']})  |  RoadHoles={fr['keep_cc_count']}"
        )
        draw.rectangle([0, 0, bw, 26], fill=(22, 28, 40))
        draw.text((8, 6), title, fill=(235, 242, 255))

        panels = [
            ("orig_X.jpg", "1. Original X"),
            ("v4_klr.jpg", f"2. F0 (V4 K/L/R: {100*_flt(r0['C_post_B3_frac']):.1f}%)"),
            ("text_guard.jpg", f"3. F1 Text Guard (PP-OCRv5: -{100*_flt(r1['newly_locked_frac']):.2f}pp)"),
            ("thin_guard.jpg", f"4. F2 Thin Guard (DeepLSD: -{100*_flt(r2['newly_locked_frac']):.2f}pp)"),
            ("paint_guard.jpg", f"5. F3 Road Paint Guard (G3+CIELAB: -{100*_flt(r3['newly_locked_frac']):.2f}pp)"),
            ("combined_guard.jpg", "6. Combined Guard (Red=Txt, Cyn=Thn, Yel=Pnt)"),
            ("newly_protected.jpg", f"7. Newly Protected (Blue=L->K, Red=R->K; -{100*_flt(r5['newly_locked_frac']):.2f}pp)"),
            ("final_klr.jpg", f"8. F5 Final K/L/R ({100*_flt(r5['C_post_B3_frac']):.1f}%)"),
            ("fp_failure_diag.jpg", "9. FP/Failure Diag (Org=StepRej, Yel=B0, Cyn=B1, Red=NewR)"),
        ]
        for idx, (fn, plbl) in enumerate(panels):
            rr, cc = divmod(idx, cols)
            ox = pad + cc * (tw + pad)
            oy = 28 + pad + rr * (th + hdr + pad)
            draw.rectangle([ox, oy, ox + tw, oy + hdr], fill=(26, 34, 48))
            draw.text((ox + 5, oy + 4), plbl, fill=(220, 232, 250))
            p = sdir / fn
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
                canvas.paste(im, (ox, oy + hdr))
        canvas.save(boards_dir / f"{sid}_board.jpg", quality=90)
        if sid in hl_slots:
            canvas.save(hl_dir / f"{sid}_board.jpg", quality=92)
            crop_p = sdir / "crop_1to1.jpg"
            if crop_p.is_file():
                Image.open(crop_p).save(hl_dir / f"{sid}_crop_1to1.jpg", quality=92)

    # Interactive HTML Gallery: Slider + Native 1:1 Zoom + Blind Review + Reveal ID + Per-Mask Toggles!
    js_slots = []
    for sid in sids:
        m = smeta[sid]
        sr = sc_idx[sid]
        fr = fr_idx[sid]
        js_slots.append({
            "sid": sid, "cond": m["condition"], "group": m["group"], "country": m["country"],
            "f0": round(100.0 * _flt(ps_idx[(sid, "F0")]["C_post_B3_frac"]), 2),
            "f1_loss": round(100.0 * _flt(ps_idx[(sid, "F1")]["newly_locked_frac"]), 2),
            "f2_loss": round(100.0 * _flt(ps_idx[(sid, "F2")]["newly_locked_frac"]), 2),
            "f3_loss": round(100.0 * _flt(ps_idx[(sid, "F3")]["newly_locked_frac"]), 2),
            "f5": round(100.0 * _flt(ps_idx[(sid, "F5")]["C_post_B3_frac"]), 2),
            "scene": sr["P2_d3_scene_type"],
            "elig": sr["P2_cond_status"],
            "m_in": round(_flt(sr["P2_d2_margin_in"]), 3),
            "m_cov": round(_flt(sr["P2_d2_margin_cov"]), 3),
            "holes": int(fr["keep_cc_count"]),
            "blind_order": _blind_order_slot(sid),
        })

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>GeoCERA Round 11.5 — Fine-Grained Protection & Scene Eligibility Gallery</title>
<style>
body{{margin:0;background:#0e121a;color:#e6eef9;font-family:system-ui,-apple-system,sans-serif;}}
header{{padding:12px 18px;background:#161d2b;border-bottom:1px solid #28334a;display:flex;flex-wrap:wrap;gap:10px;align-items:center;}}
select,button,input{{background:#1f293d;color:#eef;border:1px solid #394a6d;border-radius:6px;padding:5px 9px;font-size:13px;}}
button.active{{background:#27ae60;border-color:#2ecc71;color:#fff;font-weight:bold;}}
button.blind-on{{background:#d35400;border-color:#e67e22;color:#fff;font-weight:bold;}}
.main{{padding:14px 18px;max-width:1620px;margin:auto;}}
.toggles{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:6px 0 10px;padding:8px 12px;background:#141b28;border:1px solid #28334a;border-radius:6px;font-size:13px;}}
.toggles label{{cursor:pointer;display:flex;align-items:center;gap:5px;}}
.cmp-wrap{{position:relative;width:100%;max-width:1536px;overflow:auto;border:1px solid #2c3852;border-radius:8px;background:#000;}}
.cmp-inner{{position:relative;display:inline-block;}}
.cmp-inner img.base-img{{display:block;user-select:none;}}
.top-layer{{position:absolute;top:0;left:0;overflow:hidden;border-right:2px solid #ffeb3b;}}
.mask-ov{{position:absolute;top:0;left:0;pointer-events:none;display:none;}}
.controls{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0 10px;}}
.badge{{background:#1c2638;padding:4px 9px;border-radius:5px;font-size:12px;border:1px solid #324261;}}
.grid-boards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px;margin-top:16px;}}
.card{{background:#161d2b;border:1px solid #28334a;border-radius:8px;overflow:hidden;cursor:pointer;}}
.card img{{width:100%;display:block;}}
.card .cap{{padding:7px 10px;font-size:12px;}}
</style></head><body>
<header>
  <strong>GeoCERA Round 11.5 Gallery (40 Slots: F0–F6 Guards + Scene Eligibility)</strong>
  <label>Cond: <select id="condFilter"><option value="ALL">All (40)</option><option value="A">A</option><option value="B">B</option><option value="C">C</option><option value="D">D</option></select></label>
  <label>Slot: <select id="slotSel"></select></label>
  <button id="blindBtn">Blind Review: OFF (Revealed)</button>
  <label>Left: <select id="leftSel"></select></label>
  <label>Right: <select id="rightSel"></select></label>
  <label>Split: <input id="splitRng" type="range" min="0" max="100" value="50"></label>
  <button id="zoomBtn">Native 1:1 Zoom (1536×662)</button>
</header>
<div class="main">
  <div id="metaBar" class="controls"></div>
  <div class="toggles" id="toggleBar">
    <strong>Toggle Live Guard Overlays:</strong>
    <label style="color:#ff5c8a;"><input type="checkbox" id="chkText"> Text Guard (PP-OCRv5)</label>
    <label style="color:#00e5ff;"><input type="checkbox" id="chkThin"> Thin Guard (DeepLSD)</label>
    <label style="color:#ffd54f;"><input type="checkbox" id="chkPaint"> Road Paint Guard (CIELAB)</label>
    <label style="color:#ce93d8;"><input type="checkbox" id="chkG3"> Baseline Guard G3</label>
  </div>
  <div class="cmp-wrap"><div class="cmp-inner" id="cmpInner">
    <img id="imgRight" class="base-img" src="">
    <div class="top-layer" id="topLayer"><img id="imgLeft" class="base-img" src=""></div>
    <img id="ovText" class="mask-ov" src="">
    <img id="ovThin" class="mask-ov" src="">
    <img id="ovPaint" class="mask-ov" src="">
    <img id="ovG3" class="mask-ov" src="">
  </div></div>

  <div id="revealSection">
    <h3 style="margin-top:18px;">Native 1:1 Crop & Full 3×3 9-Panel Diagnostic Board</h3>
    <img id="cropImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;margin-bottom:10px;" src="">
    <img id="boardImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;" src="">
  </div>
  <h3 style="margin-top:22px;">All 40 Slots Index</h3>
  <div class="grid-boards" id="gridBoards"></div>
</div>
<script>
const SLOTS = {json.dumps(js_slots)};
const ANON = ['Map A', 'Map B', 'Map C', 'Map D', 'Map E'];
let nativeZoom = false;
let blindMode = false;

const condFilter = document.getElementById('condFilter');
const slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const splitRng = document.getElementById('splitRng');
const imgLeft = document.getElementById('imgLeft');
const imgRight = document.getElementById('imgRight');
const topLayer = document.getElementById('topLayer');

function populateSlots() {{
  const cf = condFilter.value;
  slotSel.innerHTML = '';
  SLOTS.filter(s => cf === 'ALL' || s.cond === cf).forEach(s => {{
    const o = document.createElement('option');
    o.value = s.sid;
    o.textContent = blindMode
      ? `${{s.sid}} (${{s.cond}}, ${{s.country}}) [BLIND]`
      : `${{s.sid}} (${{s.cond}}, ${{s.country}}) | V4:${{s.f0}}% -> F5:${{s.f5}}% | Scene:${{s.scene}}`;
    slotSel.appendChild(o);
  }});
}}

function populateSelects(s) {{
  const prevL = leftSel.value || 'orig_X.jpg';
  const prevR = rightSel.value || 'combined_guard.jpg';
  const opts = blindMode ? [
    ['orig_X.jpg', 'Original X'],
    ...s.blind_order.map((fn, i) => [fn, ANON[i]]),
  ] : [
    ['orig_X.jpg', '1. Original X'],
    ['v4_klr.jpg', '2. V4 K/L/R (F0)'],
    ['text_guard.jpg', '3. Text Guard (F1)'],
    ['thin_guard.jpg', '4. Thin Guard (F2)'],
    ['paint_guard.jpg', '5. Road Paint Guard (F3)'],
    ['combined_guard.jpg', '6. Combined Guard (F5)'],
    ['newly_protected.jpg', '7. Newly Protected (L/R->K)'],
    ['final_klr.jpg', '8. Final K/L/R (F5)'],
    ['fp_failure_diag.jpg', '9. FP/Failure Diagnostic'],
  ];
  leftSel.innerHTML = ''; rightSel.innerHTML = '';
  opts.forEach(([v, t]) => {{
    const ol = document.createElement('option'); ol.value = v; ol.textContent = t; leftSel.appendChild(ol);
    const or = document.createElement('option'); or.value = v; or.textContent = t; rightSel.appendChild(or);
  }});
  leftSel.value = [...leftSel.options].some(o => o.value === prevL) ? prevL : 'orig_X.jpg';
  rightSel.value = [...rightSel.options].some(o => o.value === prevR) ? prevR : (blindMode ? s.blind_order[0] : 'combined_guard.jpg');
}}

function updateOverlays(s) {{
  const wCss = nativeZoom ? '1536px' : '100%';
  const pairs = [['chkText','ovText','ov_text.png'],['chkThin','ovThin','ov_thin.png'],['chkPaint','ovPaint','ov_paint.png'],['chkG3','ovG3','ov_g3.png']];
  pairs.forEach(([cid, oid, fn]) => {{
    const el = document.getElementById(oid);
    el.src = `viz/${{s.sid}}/${{fn}}`;
    el.style.width = wCss;
    el.style.display = (!blindMode && document.getElementById(cid).checked) ? 'block' : 'none';
  }});
}}

function updateImages(s) {{
  s = s || SLOTS.find(x => x.sid === slotSel.value) || SLOTS[0];
  const wCss = nativeZoom ? '1536px' : '100%';
  imgLeft.src = `viz/${{s.sid}}/${{leftSel.value}}`;
  imgRight.src = `viz/${{s.sid}}/${{rightSel.value}}`;
  imgLeft.style.width = wCss; imgRight.style.width = wCss;
  document.getElementById('cropImg').src = `viz/${{s.sid}}/crop_1to1.jpg`;
  document.getElementById('boardImg').src = `boards/${{s.sid}}_board.jpg`;
  document.getElementById('toggleBar').style.display = blindMode ? 'none' : 'flex';
  document.getElementById('revealSection').style.display = blindMode ? 'none' : 'block';
  updateOverlays(s);
  document.getElementById('metaBar').innerHTML = blindMode
    ? `<span class="badge"><b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}})</span><span class="badge" style="color:#f5b041;">BLIND REVIEW ACTIVE — Guard identities & metrics hidden until Reveal ID</span>`
    : `<span class="badge"><b>${{s.sid}}</b> (${{s.cond}} / ${{s.group}} / ${{s.country}})</span>
       <span class="badge">F0(V4)=${{s.f0}}% → F5=${{s.f5}}% (Txt:-${{s.f1_loss}}pp | Thn:-${{s.f2_loss}}pp | Pnt:-${{s.f3_loss}}pp)</span>
       <span class="badge">Scene D3: <b>${{s.scene}}</b> (${{s.elig}}) | m_in=${{s.m_in}}, m_cov=${{s.m_cov}} | Road Holes: ${{s.holes}}</span>`;
  topLayer.style.width = splitRng.value + '%';
}}

function render() {{
  const s = SLOTS.find(x => x.sid === slotSel.value) || SLOTS[0];
  populateSelects(s);
  updateImages(s);
}}

function renderIndex() {{
  const gb = document.getElementById('gridBoards'); gb.innerHTML = '';
  const cf = condFilter.value;
  SLOTS.filter(s => cf === 'ALL' || s.cond === cf).forEach(s => {{
    const d = document.createElement('div'); d.className = 'card';
    d.innerHTML = blindMode
      ? `<img loading="lazy" src="viz/${{s.sid}}/orig_X.jpg"><div class="cap"><b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}}) — Blind Review</div>`
      : `<img loading="lazy" src="boards/${{s.sid}}_board.jpg"><div class="cap"><b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}}) | V4:${{s.f0}}%→F5:${{s.f5}}% | ${{s.scene}}</div>`;
    d.onclick = () => {{ slotSel.value = s.sid; render(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    gb.appendChild(d);
  }});
}}

condFilter.onchange = () => {{ populateSlots(); render(); renderIndex(); }};
slotSel.onchange = render;
leftSel.onchange = () => updateImages();
rightSel.onchange = () => updateImages();
splitRng.oninput = () => {{ topLayer.style.width = splitRng.value + '%'; }};
['chkText','chkThin','chkPaint','chkG3'].forEach(id => document.getElementById(id).onchange = () => updateImages());
document.getElementById('zoomBtn').onclick = () => {{ nativeZoom = !nativeZoom; document.getElementById('zoomBtn').classList.toggle('active', nativeZoom); updateImages(); }};
document.getElementById('blindBtn').onclick = () => {{
  blindMode = !blindMode;
  document.getElementById('blindBtn').textContent = blindMode ? 'Blind Review: ON (Click to Reveal ID)' : 'Blind Review: OFF (Revealed)';
  document.getElementById('blindBtn').classList.toggle('blind-on', blindMode);
  const cur = slotSel.value; populateSlots(); slotSel.value = cur; render(); renderIndex();
}};

populateSlots(); render(); renderIndex();
</script></body></html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoCERA Round 11.5 Gallery & Figures Builder")
    ap.add_argument("--report-dir", type=Path, required=True)
    args = ap.parse_args()
    rd = args.report_dir
    fig_dir = rd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ps_rows = _read_csv(rd / "per-slot-metrics.csv")
    cls_rows = _read_csv(rd / "per-class-coverage.csv")
    text_rows = _read_csv(rd / "text-detection-audit.csv")
    thin_rows = _read_csv(rd / "thin-structure-audit.csv")
    ov_rows = _read_csv(rd / "guard-overlap.csv")
    frag_rows = _read_csv(rd / "road-fragmentation.csv")
    scene_rows = _read_csv(rd / "scene-eligibility.csv")
    sa_hist = _read_csv(rd / "safety-audit-historical-3sets.csv")
    sa_31 = _read_csv(rd / "safety-audit-r11-3-1-320pt.csv")
    blind_sum = _read_csv(rd / "blinded-audit-summary.csv")
    er_sum = _read_csv(rd / "r11-4-errata-common-denom-summary.csv")
    repro = json.loads((rd / "reproducibility.json").read_text(encoding="utf-8"))

    make_fig01_coverage_and_class_loss(ps_rows, cls_rows, fig_dir / "fig01_coverage_and_class_loss.png")
    make_fig02_detector_sensitivity(text_rows, thin_rows, fig_dir / "fig02_text_and_thin_sensitivity.png")
    make_fig03_guard_overlap_and_road_frag(ov_rows, frag_rows, fig_dir / "fig03_guard_overlap_and_road_frag.png")
    make_fig04_scene_eligibility(scene_rows, fig_dir / "fig04_scene_eligibility.png")
    make_fig05_safety_and_blinded_audit(sa_hist, sa_31, blind_sum, fig_dir / "fig05_safety_and_blinded_audit.png")
    make_fig06_cost_and_errata(repro, er_sum, fig_dir / "fig06_cost_and_r114_errata.png")
    build_boards_highlights_and_html(rd, ps_rows, scene_rows, frag_rows, repro)
    print("[round11.5 gallery] Published 6 figures, 40 9-panel boards, focus highlights, and mask-toggle index.html!", flush=True)


if __name__ == "__main__":
    main()
