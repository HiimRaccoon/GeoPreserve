"""Publication-grade 6 scientific figures, 40 3x4 comparison boards, A/B/C/D highlights,
and interactive HTML gallery (with Blind Review + Reveal ID toggle, before/after slider,
diagnostic maps, and native 1:1 zoom) for Phase 5 Round 11.4.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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


V_ORDER = ["V0_original", "V0", "V1", "V2", "V3", "V4"]
V_SHORT = {
    "V0_original": "V0_orig\n(R4.2)",
    "V0": "V0\n(S1+8)",
    "V1": "V1\n(S1+32)",
    "V2": "V2\n(S4+8)",
    "V3": "V3\n(S4+32)",
    "V4": "V4\n(S4+32+G3)",
}
V_COLORS = {
    "V0_original": "#5d6d7e",
    "V0": "#7f8c8d",
    "V1": "#2980b9",
    "V2": "#e67e22",
    "V3": "#8e44ad",
    "V4": "#27ae60",
}


def make_fig01_coverage_vs_actual_edit(
    sum_rows: list[dict[str, str]],
    trans_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 1: Permission Coverage vs Actual Visual Edit Across V0_original..V4 and M_new_L / M_new_R."""
    sidx = {(r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.6), dpi=160)

    # Panel A: Stacked L + R coverage across V0_original..V4
    x = np.arange(len(V_ORDER))
    lv = [100.0 * _flt(sidx[("All", v, "L_frac")]["mean"]) for v in V_ORDER]
    rv = [100.0 * _flt(sidx[("All", v, "R_frac")]["mean"]) for v in V_ORDER]
    ax1.bar(x, rv, width=0.56, label="R (Inpaint)", color="#27ae60", edgecolor="white")
    ax1.bar(x, lv, bottom=rv, width=0.56, label="L (Light-only)", color="#2980b9", edgecolor="white")
    for i, (l_i, r_i) in enumerate(zip(lv, rv)):
        tot = l_i + r_i
        ax1.text(i, tot + 0.8, f"{tot:.2f}%\n(L:{l_i:.1f} R:{r_i:.1f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([V_SHORT[v] for v in V_ORDER], fontsize=8.4)
    ax1.set_ylabel("Macro Mean Post-XAI B3 Coverage (% Non-UI)")
    ax1.set_ylim(0, max(l + r for l, r in zip(lv, rv)) + 13.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.4)
    ax1.set_title("A. Post-XAI Permission Coverage Breakdown (All 40 Slots)")

    # Panel B: In V4 vs V0 newly opened zones (M_new_L, M_new_R), how much ACTUALLY changes >=1, >=2, >=4, >=8 RGB?
    zones = [("M_new_L", "Newly Opened L\n(K→L)", "#2980b9"), ("M_new_R", "Newly Opened R\n(K→R)", "#27ae60"), ("all_L", "All L\n(V4)", "#5499c7"), ("all_R", "All R\n(V4)", "#52be80")]
    ths = [("changed_ge1_vs_T_frac", "≥1 RGB"), ("changed_ge2_vs_T_frac", "≥2 RGB"), ("changed_ge4_vs_T_frac", "≥4 RGB"), ("changed_ge8_vs_T_frac", "≥8 RGB")]
    th_cols = ["#85c1e9", "#3498db", "#e67e22", "#c0392b"]
    xz = np.arange(len(zones))
    bw = 0.19
    for j, (tcol, tlbl) in enumerate(ths):
        vals = []
        for zname, _, _ in zones:
            sub = [r for r in trans_rows if r["variant"] == "V4" and r["ref_baseline"] == "vs_V0" and r["zone"] == zname and int(r["px"]) > 0]
            vs = [100.0 * _flt(r[tcol]) for r in sub if math.isfinite(_flt(r[tcol]))]
            vals.append(float(np.mean(vs)) if vs else 0.0)
        bars = ax2.bar(xz + (j - 1.5) * bw, vals, bw, label=f"|Syn − T| {tlbl}", color=th_cols[j], edgecolor="white")
        for b_i, v_i in zip(bars, vals):
            ax2.text(b_i.get_x() + b_i.get_width() / 2.0, v_i + 1.2, f"{v_i:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(xz)
    ax2.set_xticklabels([z[1] for z in zones], fontsize=8.5)
    ax2.set_ylabel("Mean % of Zone Pixels Actually Changed vs T")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)
    ax2.set_title("B. Permission vs Actual Visual Edit in V4 (vs Exposure Reference T)")

    fig.suptitle("Figure 1 — Round 11.4: Editable Coverage Gain vs Actual Pixel-Level Visual Utilization (n = 40 Slots)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig02_weather_vs_preservation(
    sum_rows: list[dict[str, str]],
    paired: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 2: Condition-specific Weather Fidelity (A/B/C/D) & Geographic Preservation across V0..V4."""
    sidx = {(r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    pidx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired}
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=160)

    panels = [
        (axes[0, 0], "A", "P2_A_overcast_vs_sunny", "A. Cond A: Overcast vs Sunny (P2)", "StreetCLIP P2 Margin", 1.0),
        (axes[0, 1], "B", "P2_B_rainy_vs_clear", "B. Cond B: Rainy vs Clear (P2)", "StreetCLIP P2 Margin", 1.0),
        (axes[0, 2], "C", "P2_C_twilight_vs_day", "C. Cond C: Twilight vs Day (P2)", "StreetCLIP P2 Margin", 1.0),
        (axes[1, 0], "D", "P2_D_night_vs_darkday", "D. Cond D: Night vs Darkened Day (P2)", "StreetCLIP P2 Margin", 1.0),
        (axes[1, 1], "All", "dino_cosine", "E. All 40: DINOv3 Preservation (↑)", "Cosine Similarity vs X", 1.0),
        (axes[1, 2], "All", "P2_margin", "F. All 40: StreetCLIP P2 Geo Margin (↑)", "Target − Confuser Cosine", 1.0),
    ]
    x = np.arange(len(V_ORDER))
    for ax, sc, m, ttl, ylab, scale in panels:
        means, lo, hi, cols = [], [], [], []
        for v in V_ORDER:
            r = sidx.get((sc, v, m))
            means.append(_flt(r["mean"]) * scale if r else 0.0)
            lo.append(_flt(r["ci95_low"]) * scale if r else 0.0)
            hi.append(_flt(r["ci95_high"]) * scale if r else 0.0)
            cols.append(V_COLORS[v])
        yerr = [np.maximum(0.0, np.array(means) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(means))]
        ax.bar(x, means, width=0.58, color=cols, edgecolor="white", yerr=yerr, capsize=3)
        raw_span = max(max(hi) - min(min(lo), 0.0), 0.02)
        ymin = min(min(lo) - raw_span * 0.22, 0.0) if min(lo) < 0 else max(0.0, min(lo) - raw_span * 0.20)
        ymax = max(hi) + raw_span * 0.28
        if m == "dino_cosine":
            ymin = max(0.955, min(lo) - 0.025)
            ymax = min(1.005, max(hi) + 0.015)
        vis_span = max(ymax - ymin, 0.01)
        for i, (m_i, h_i) in enumerate(zip(means, hi)):
            y_txt = h_i + vis_span * 0.03 if m_i >= 0 else min(lo[i], m_i) - vis_span * 0.09
            ax.text(i, y_txt, f"{m_i:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        pr = pidx.get((sc, "V4 - V0", m))
        if pr:
            ax.text(
                0.5, 0.96,
                f"V4−V0: {_flt(pr['delta_mean'])*scale:+.4f} (p_holm={_flt(pr['p_perm_holm']):.3g})",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#ccc"),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([V_SHORT[v] for v in V_ORDER], fontsize=7.6)
        ax.set_ylabel(ylab, fontsize=8.6)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(ttl, fontsize=9.8)

    fig.suptitle("Figure 2 — End-to-End Weather Fidelity (A/B/C/D) & Geographic Preservation Across V0_original–V4 (P2 Primary)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig03_factorial_effects(
    paired: list[dict[str, str]],
    fact_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 3: 2x2 Factorial Decomposition (Segmentation V2-V0/V3-V1, Controls V1-V0/V3-V2, Guard V4-V3, Interaction)."""
    pidx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired}
    fidx = {(r["scope"], r["metric"]): r for r in fact_rows}
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=160)

    specs = [
        (axes[0], "C_post_B3_frac", 100.0, "A. Δ Editable Coverage (pp Non-UI)", "Paired Δ (pp)"),
        (axes[1], "lpips_T", 1.0, "B. Δ LPIPS vs T (Visual Diversity)", "Paired Δ LPIPS"),
        (axes[2], "dino_cosine", 1.0, "C. Δ DINOv3 Cosine (Preservation)", "Paired Δ Cosine"),
    ]
    labels = ["Ctrl\n(V1−V0)", "Seg\n(V2−V0)", "Ctrl|S4\n(V3−V2)", "Seg|32\n(V3−V1)", "Guard\n(V4−V3)", "2×2 Inter\n(V3−V2)−(V1−V0)"]
    colors = ["#2980b9", "#e67e22", "#3498db", "#d35400", "#27ae60", "#8e44ad"]
    x = np.arange(len(labels))

    for ax, m, scale, ttl, ylab in specs:
        keys = ["V1 - V0", "V2 - V0", "V3 - V2", "V3 - V1", "V4 - V3"]
        vals, lo, hi, pvs = [], [], [], []
        for k in keys:
            r = pidx.get(("All", k, m))
            vals.append(_flt(r["delta_mean"]) * scale if r else 0.0)
            lo.append(_flt(r["ci95_low"]) * scale if r else 0.0)
            hi.append(_flt(r["ci95_high"]) * scale if r else 0.0)
            pvs.append(_flt(r["p_perm_holm"]) if r else 1.0)
        fr = fidx.get(("All", m))
        vals.append(_flt(fr["delta_mean"]) * scale if fr else 0.0)
        lo.append(_flt(fr["ci95_low"]) * scale if fr else 0.0)
        hi.append(_flt(fr["ci95_high"]) * scale if fr else 0.0)
        pvs.append(_flt(fr["p_perm"]) if fr else 1.0)

        yerr = [np.maximum(0.0, np.array(vals) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(vals))]
        ax.axhline(0.0, color="#333", lw=1.0, ls="--")
        ax.bar(x, vals, width=0.58, color=colors, edgecolor="white", yerr=yerr, capsize=3)
        span = max(max(hi) - min(lo), 0.005)
        for i, (v_i, h_i, l_i, p_i) in enumerate(zip(vals, hi, lo, pvs)):
            star = "*" if p_i < 0.05 else ""
            if v_i >= 0:
                ax.text(i, h_i + span * 0.03, f"{v_i:+.3f}{star}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            else:
                ax.text(i, l_i - span * 0.03, f"{v_i:+.3f}{star}", ha="center", va="top", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_ylabel(ylab)
        ax.set_ylim(min(lo) - span * 0.24, max(hi) + span * 0.24)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(ttl, fontsize=10.0)

    fig.suptitle("Figure 3 — 2×2 Factorial Decomposition (Segmentation × Controls) & Post-XAI Guard Effect (All 40 Slots, 95% Bootstrap CI)", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig04_light_only_and_vae(
    light_rows: list[dict[str, str]],
    light_cls_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 4: Section 6D Light-only Effectiveness — h_i vs VAE-only Control & Per-Class Breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: V4 Light-only |h_i - 1| & RGB MAE vs T compared to VAE-only Control across Conditions A/B/C/D!
    conds = ["A", "B", "C", "D"]
    xc = np.arange(len(conds))
    w = 0.26
    mae_diff, mae_vae, vae_share = [], [], []
    for c in conds:
        sub = [r for r in light_rows if r["variant"] == "V4" and r["condition"] == c]
        md = [v for v in (_flt(r["rgb_mae_L_vs_T"]) for r in sub) if math.isfinite(v)]
        mv = [v for v in (_flt(r["rgb_mae_vae_L_vs_T"]) for r in sub) if math.isfinite(v)]
        vs = [v for v in (_flt(r["vae_explained_shift_ratio"]) for r in sub) if math.isfinite(v)]
        mae_diff.append(float(np.mean(md)) if md else 0.0)
        mae_vae.append(float(np.mean(mv)) if mv else 0.0)
        vae_share.append(100.0 * float(np.mean(vs)) if vs else 0.0)
    ax1.bar(xc - w / 2, mae_diff, w, label="Full R4.2 Diff+Light-only (MAE vs T in L)", color="#2980b9", edgecolor="white")
    ax1.bar(xc + w / 2, mae_vae, w, label="Pure VAE-only Control (0 UNet steps)", color="#e67e22", edgecolor="white")
    for i, (d_i, v_i, sh_i) in enumerate(zip(mae_diff, mae_vae, vae_share)):
        ax1.text(xc[i] - w / 2, d_i + 0.08, f"{d_i:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1f618d")
        ax1.text(xc[i] + w / 2, v_i + 0.08, f"{v_i:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#a04000")
        ax1.text(xc[i], max(d_i, v_i) + 0.55, f"VAE share:\n{sh_i:.0f}%", ha="center", va="bottom", fontsize=7.6,
                 bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#ccc"))
    ax1.set_xticks(xc)
    ax1.set_xticklabels(["Cond A\n(Overcast)", "Cond B\n(Light Rain)", "Cond C\n(Twilight)", "Cond D\n(Night)"], fontsize=8.6)
    ax1.set_ylabel("Mean RGB MAE in Light-only Region L (0–255 scale)")
    ax1.set_ylim(0, max(max(mae_diff), max(mae_vae)) * 1.45 + 1.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.set_title("A. Light-only Actual Shift vs Pure VAE Reconstruction Shift (V4)")

    # Panel B: Per-Semantic-Class |h_i - 1| & RGB MAE vs T in V4 Light-only
    classes = ["building", "house", "tree", "vegetation", "road", "sidewalk", "sky", "cloud"]
    c_mae, c_hm1, c_cnt = [], [], []
    for cl in classes:
        sub = [r for r in light_cls_rows if r["variant"] == "V4" and r["semantic_label"] == cl and int(r["px"]) > 0]
        c_cnt.append(len(sub))
        ms = [v for v in (_flt(r["mae_vs_T"]) for r in sub) if math.isfinite(v)]
        hs = [v for v in (_flt(r["abs_h_minus_1"]) for r in sub) if math.isfinite(v)]
        c_mae.append(float(np.mean(ms)) if ms else 0.0)
        c_hm1.append(float(np.mean(hs)) if hs else 0.0)
    xk = np.arange(len(classes))
    ax2.bar(xk, c_mae, width=0.58, color="#16a085", edgecolor="white", label="RGB MAE vs T (0–255)")
    for i, (m_i, h_i, n_i) in enumerate(zip(c_mae, c_hm1, c_cnt)):
        ax2.text(i, m_i + 0.08, f"{m_i:.2f}\n|h-1|={h_i:.3f}\n(n={n_i})", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax2.set_xticks(xk)
    ax2.set_xticklabels(classes, fontsize=8.4)
    ax2.set_ylabel("Mean RGB MAE vs T in V4 Light-only (0–255)")
    ax2.set_ylim(0, max(c_mae) * 1.48 + 0.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Light-only Visual Magnitude by Semantic Class (V4, S_L = 0)")

    fig.suptitle("Figure 4 — Section 6D Light-only Effectiveness & VAE-Only Diagnostic Control (Why M_new_L Has Small RGB Change)", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig05_safety_permission_vs_actual(
    sa_hist: list[dict[str, str]],
    sa_31: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 5: Safety Audit Across All 4 Benchmarks — Permission Leakage vs Actual Pixel Change >=4 RGB."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.5), dpi=160)

    # Panel A: R11.3.1 Independent 320-pt (Nav/Marking Permission Leakage vs Actual Changed >=4 RGB)
    idx31 = {r["variant"]: r for r in sa_31}
    x = np.arange(len(V_ORDER))
    w = 0.26
    nav_perm = [int(idx31[v]["n_nav_only_total"]) - int(idx31[v]["n_nav_only_protected"]) if v in idx31 else 0 for v in V_ORDER]
    mrk_perm = [int(idx31[v]["n_mark_paint_total"]) - int(idx31[v]["n_mark_paint_protected"]) if v in idx31 else 0 for v in V_ORDER]
    sens_act = [int(idx31[v]["n_sens_actually_changed_ge4_vs_T"]) if v in idx31 else 0 for v in V_ORDER]
    ax1.bar(x - w, nav_perm, w, label="Nav UI Permitted (L/R)", color="#e74c3c", edgecolor="white")
    ax1.bar(x, mrk_perm, w, label="Markings/Paint Permitted (L/R)", color="#e67e22", edgecolor="white")
    ax1.bar(x + w, sens_act, w, label="Any Sensitive Pixel |Syn−T|≥4", color="#2980b9", edgecolor="white")
    for i in range(len(V_ORDER)):
        ax1.text(x[i] - w, nav_perm[i] + 0.3, str(nav_perm[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#c0392b")
        ax1.text(x[i], mrk_perm[i] + 0.3, str(mrk_perm[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#a04000")
        ax1.text(x[i] + w, sens_act[i] + 0.3, str(sens_act[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f618d")
    ax1.set_xticks(x)
    ax1.set_xticklabels([V_SHORT[v] for v in V_ORDER], fontsize=8.2)
    ax1.set_ylabel("Point Count (out of 320 Independent Audit Points)")
    ax1.set_ylim(0, max(max(nav_perm), max(mrk_perm), max(sens_act), 4) + 5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.set_title("A. R11.3.1 Independent 320-pt: Permission Open vs Actual Edit (≥4 RGB)")

    # Panel B: Historical 3 Benchmarks (R11.1 480pt, R11.2 320pt, R11.3 480pt) — Sensitive Points Changed >=4 RGB vs T
    hidx = {(r["benchmark"], r["variant"]): r for r in sa_hist}
    benches = [("R11.1_480pt", "R11.1 (480pt)", "#16a085"), ("R11.2_320pt", "R11.2 (320pt)", "#8e44ad"), ("R11.3_480pt", "R11.3 (480pt)", "#2c3e50")]
    for j, (bk, blbl, col) in enumerate(benches):
        vals = [int(hidx[(bk, v)]["n_sens_actually_changed_ge4_vs_T"]) if (bk, v) in hidx else 0 for v in V_ORDER]
        ax2.bar(x + (j - 1.0) * w, vals, w, label=f"{blbl}: Sensitive |Syn−T|≥4", color=col, edgecolor="white")
        for i, v_i in enumerate(vals):
            ax2.text(x[i] + (j - 1.0) * w, v_i + 0.25, str(v_i), ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([V_SHORT[v] for v in V_ORDER], fontsize=8.2)
    ax2.set_ylabel("Sensitive Audit Points Actually Edited (|Syn−T| ≥ 4 RGB)")
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.28, 8))
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.set_title("B. Historical 3 Audits (1,280 pts): Actual Sensitive Pixel Changes")

    fig.suptitle("Figure 5 — Safety Audit Across All 4 Benchmarks: Separating Permission Leakage from Actual Visual Degradation", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig06_runtime_and_dedup(
    ps_rows: list[dict[str, str]],
    repro: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 6: End-to-End Runtime, Proposal Deduplication & Active Denoising Steps Across V0_original..V4."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 5.4), dpi=160)

    # Panel A: Active Denoising Steps & Unique Proposals per Variant
    x = np.arange(len(V_ORDER))
    mean_steps, uniq_props = [], []
    seen_pkeys: set[str] = set()
    for v in V_ORDER:
        sub = [r for r in ps_rows if r["variant"] == v]
        mean_steps.append(float(np.mean([_flt(r["latent_active_steps"]) for r in sub])) if sub else 0.0)
        new_k = 0
        for r in sub:
            pk = r["proposal_key"]
            if pk not in seen_pkeys:
                seen_pkeys.add(pk)
                new_k += 1
        uniq_props.append(new_k)
    ax1.bar(x, mean_steps, width=0.56, color=[V_COLORS[v] for v in V_ORDER], edgecolor="white")
    for i, (ms, up) in enumerate(zip(mean_steps, uniq_props)):
        ax1.text(i, ms + 0.6, f"{ms:.1f} steps\n(+{up} new)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([V_SHORT[v] for v in V_ORDER], fontsize=8.2)
    ax1.set_ylabel("Mean Active Diffusion Steps (out of 50)")
    ax1.set_ylim(0, max(mean_steps) + 10.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("A. Active Denoising Steps & Incremental Unique Proposals (n=40)")

    # Panel B: Compute Wall Time & Peak VRAM by Pipeline Stage
    clog = repro.get("compute_log", [])
    stage_map = {
        "OF_640ap": "Stage 1\nOneFormer\n(cached)",
        "Stage2_StreetCLIP_P2_CRN": "Stage 2\nStreetCLIP P2\n(cached)",
        "Stage3_R42_Differential_Diffusion": "Stage 3\nR4.2 Composite\n(cached prop)",
        "Stage4_GPU_Metrics_LPIPS_DINO_Depth_StreetCLIP_P2P3": "Stage 4\nGPU Metrics\n(LPIPS/DINO/Depth/SC)",
    }
    stages = [stage_map.get(str(c.get("stage", c.get("prep_id", f"S{i}"))), str(c.get("stage", ""))) for i, c in enumerate(clog)]
    walls = [float(c.get("wall_s", 0.0)) / 60.0 for c in clog]
    vrams = [float(c.get("peak_vram_gb", 0.0)) for c in clog]
    xs = np.arange(len(stages))
    ax2.bar(xs, walls, width=0.48, color="#34495e", edgecolor="white", label="Wall Time (min)")
    for i, (w_i, vr_i) in enumerate(zip(walls, vrams)):
        ax2.text(i, w_i + max(walls + [0.5]) * 0.03, f"{w_i:.1f}m\n({vr_i:.1f}GB)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.8)
    ax2.set_ylabel("Aggregator Wall Time (minutes)")
    ax2.set_ylim(0, max(walls + [1.0]) * 1.35)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Final Run Stage Wall Time & Peak VRAM (MIG 18GB)")

    fig.suptitle("Figure 6 — Compute Efficiency, Proposal Deduplication & MIG-18GB Resource Profile", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _blind_order_for_slot(sid: str) -> list[str]:
    """Deterministic reproducible blind shuffle of V0_original..V4 per slot (keyed by SHA-256 of sid)."""
    order = list(V_ORDER)
    order.sort(key=lambda v: hashlib.sha256(f"r11.4-blind|{sid}|{v}".encode("utf-8")).hexdigest())
    return order


def build_boards_highlights_and_html(
    report_dir: Path,
    ps_rows: list[dict[str, str]],
    repro: dict[str, Any],
) -> None:
    viz_dir = report_dir / "viz"
    boards_dir = report_dir / "boards"
    hl_dir = report_dir / "highlights"
    boards_dir.mkdir(parents=True, exist_ok=True)
    hl_dir.mkdir(parents=True, exist_ok=True)

    ps_idx = {(r["sample_id"], r["variant"]): r for r in ps_rows}
    smeta = repro.get("slot_meta", {})
    sids = sorted(smeta.keys())

    # 3x4 board: Row1: Orig X, T, V0_orig, V0 | Row2: V1, V2, V3, V4 | Row3: V0 K/L/R, V4 K/L/R, Newly Editable, |ΔRGB|(V4-V0)
    tw, th = 420, 181
    hdr, pad = 20, 4
    cols, rows = 4, 3
    bw = cols * tw + (cols + 1) * pad
    bh = rows * (th + hdr) + (rows + 1) * pad + 28

    # Representative highlights covering all 4 conditions A/B/C/D (successes, neutral/L-only, and failures/guard saves!)
    hl_slots = {"A03", "A04", "A07", "A08", "B02", "B04", "B06", "B07", "B08", "C01", "C05", "C07", "C08", "D02", "D04", "D08"}

    for sid in sids:
        sdir = viz_dir / sid
        if not sdir.is_dir():
            continue
        m = smeta[sid]
        r_v0o = ps_idx[(sid, "V0_original")]
        r_v0 = ps_idx[(sid, "V0")]
        r_v1 = ps_idx[(sid, "V1")]
        r_v2 = ps_idx[(sid, "V2")]
        r_v3 = ps_idx[(sid, "V3")]
        r_v4 = ps_idx[(sid, "V4")]

        canvas = Image.new("RGB", (bw, bh), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        title = (
            f"{sid} ({m['condition']}, {m['group']}, {m['country']})  |  "
            f"Cov: V0o={100*_flt(r_v0o['C_post_B3_frac']):.1f}% V0={100*_flt(r_v0['C_post_B3_frac']):.1f}% "
            f"V1={100*_flt(r_v1['C_post_B3_frac']):.1f}% V2={100*_flt(r_v2['C_post_B3_frac']):.1f}% "
            f"V3={100*_flt(r_v3['C_post_B3_frac']):.1f}% V4={100*_flt(r_v4['C_post_B3_frac']):.1f}%  |  "
            f"DINO: V0={_flt(r_v0['dino_cosine']):.3f} V4={_flt(r_v4['dino_cosine']):.3f}  |  "
            f"LPIPS_T: V0={_flt(r_v0['lpips_T']):.3f} V4={_flt(r_v4['lpips_T']):.3f}"
        )
        draw.rectangle([0, 0, bw, 26], fill=(22, 28, 40))
        draw.text((8, 6), title, fill=(235, 242, 255))

        panels = [
            ("orig_X.jpg", "1. Original X"),
            ("base_T.jpg", "2. Exposure Reference T"),
            ("V0_original.jpg", f"3. V0_orig (R4.2 Core) | LPIPS_T={_flt(r_v0o['lpips_T']):.3f}"),
            ("V0.jpg", f"4. V0 (S1+8 CRN) | LPIPS_T={_flt(r_v0['lpips_T']):.3f}"),
            ("V1.jpg", f"5. V1 (S1+32 CRN) | LPIPS_T={_flt(r_v1['lpips_T']):.3f}"),
            ("V2.jpg", f"6. V2 (S4+8 CRN) | LPIPS_T={_flt(r_v2['lpips_T']):.3f}"),
            ("V3.jpg", f"7. V3 (S4+32 CRN) | LPIPS_T={_flt(r_v3['lpips_T']):.3f}"),
            ("V4.jpg", f"8. V4 (S4+32+G3) | LPIPS_T={_flt(r_v4['lpips_T']):.3f}"),
            ("v0_klr.jpg", f"9. V0 K/L/R ({100*_flt(r_v0['C_post_B3_frac']):.1f}%)"),
            ("v4_klr.jpg", f"10. V4 K/L/R ({100*_flt(r_v4['C_post_B3_frac']):.1f}%)"),
            ("newly_editable.jpg", "11. Transition (Cyn=NewL Grn=NewR Red=Rem)"),
            ("abs_rgb_diff_v4_v0.jpg", "12. |ΔRGB| V4 vs V0 (Uniform 0..40)"),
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
            for fn_copy in ("crop_1to1.jpg", "V0_original.jpg", "V4.jpg", "newly_editable.jpg", "abs_rgb_diff_v4_v0.jpg"):
                src_p = sdir / fn_copy
                if src_p.is_file():
                    Image.open(src_p).save(hl_dir / f"{sid}_{fn_copy}", quality=92)

    # Interactive HTML gallery with BLIND REVIEW MODE + REVEAL ID toggle + Slider + 1:1 Native Zoom!
    js_slots = []
    for sid in sids:
        m = smeta[sid]
        b_order = _blind_order_for_slot(sid)
        v_metrics = {}
        for vk in V_ORDER:
            r = ps_idx[(sid, vk)]
            v_metrics[vk] = {
                "cov": round(100.0 * _flt(r["C_post_B3_frac"]), 2),
                "L": round(100.0 * _flt(r["L_frac"]), 2),
                "R": round(100.0 * _flt(r["R_frac"]), 2),
                "dino": round(_flt(r["dino_cosine"]), 4),
                "lpips_T": round(_flt(r["lpips_T"]), 4),
                "lpips_X": round(_flt(r["lpips_X"]), 4),
                "p2_m": round(_flt(r["P2_margin"]), 4),
                "depth": round(_flt(r["depth_consistency"]), 4),
                "L_mae": round(_flt(r["L_mae_vs_T"]), 2),
            }
        js_slots.append({
            "sid": sid, "cond": m["condition"], "group": m["group"], "country": m["country"],
            "blind_order": b_order,
            "v": v_metrics,
        })

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>GeoCERA Round 11.4 — Interactive Generation Validation Gallery (Blind & Reveal Modes)</title>
<style>
body{{margin:0;background:#0e121a;color:#e6eef9;font-family:system-ui,-apple-system,sans-serif;}}
header{{padding:12px 18px;background:#161d2b;border-bottom:1px solid #28334a;display:flex;flex-wrap:wrap;gap:10px;align-items:center;}}
select,button,input{{background:#1f293d;color:#eef;border:1px solid #394a6d;border-radius:6px;padding:6px 10px;font-size:13px;}}
button.active{{background:#27ae60;border-color:#2ecc71;color:#fff;font-weight:bold;}}
button.blind-on{{background:#d35400;border-color:#e67e22;color:#fff;font-weight:bold;}}
.main{{padding:14px 18px;max-width:1620px;margin:auto;}}
.cmp-wrap{{position:relative;width:100%;max-width:1536px;overflow:auto;border:1px solid #2c3852;border-radius:8px;background:#000;}}
.cmp-inner{{position:relative;display:inline-block;}}
.cmp-inner img{{display:block;user-select:none;}}
.top-layer{{position:absolute;top:0;left:0;overflow:hidden;border-right:2px solid #ffeb3b;}}
.controls{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0 12px;}}
.badge{{background:#1c2638;padding:4px 9px;border-radius:5px;font-size:12px;border:1px solid #324261;}}
.blind-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0;}}
.blind-card{{background:#161d2b;border:1px solid #324261;border-radius:6px;overflow:hidden;}}
.blind-card img{{width:100%;display:block;cursor:pointer;}}
.blind-card .bcap{{padding:6px 10px;font-size:12px;display:flex;justify-content:space-between;}}
.grid-boards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px;margin-top:16px;}}
.card{{background:#161d2b;border:1px solid #28334a;border-radius:8px;overflow:hidden;cursor:pointer;}}
.card img{{width:100%;display:block;}}
.card .cap{{padding:7px 10px;font-size:12px;}}
</style></head><body>
<header>
  <strong>GeoCERA Round 11.4 Gallery (40 Slots × V0_orig, V0–V4)</strong>
  <label>Cond: <select id="condFilter"><option value="ALL">All (40)</option><option value="A">A (Overcast)</option><option value="B">B (Light Rain)</option><option value="C">C (Twilight)</option><option value="D">D (Night)</option></select></label>
  <label>Slot: <select id="slotSel"></select></label>
  <button id="blindBtn">Blind Review Mode: OFF (Revealed)</button>
  <label>Left: <select id="leftSel"></select></label>
  <label>Right: <select id="rightSel"></select></label>
  <label>Split: <input id="splitRng" type="range" min="0" max="100" value="50"></label>
  <button id="zoomBtn">Native 1:1 Zoom (1536×662)</button>
</header>
<div class="main">
  <div id="metaBar" class="controls"></div>
  <div class="cmp-wrap"><div class="cmp-inner" id="cmpInner">
    <img id="imgRight" src=""><div class="top-layer" id="topLayer"><img id="imgLeft" src=""></div>
  </div></div>

  <div id="blindSection" style="display:none;">
    <h3 style="margin-top:18px;">Blind Candidate Panel (Randomly Shuffled Per Slot — Click Any Candidate to Load in Right Slider)</h3>
    <div class="blind-grid" id="blindGrid"></div>
  </div>

  <div id="revealSection">
    <h3 style="margin-top:18px;">Native 1:1 Crop (Orig / V0_orig / V3 / V4) & Full 3×4 Comparison Board</h3>
    <img id="cropImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;margin-bottom:10px;" src="">
    <img id="boardImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;" src="">
  </div>

  <h3 style="margin-top:22px;">All Slots Quick Index</h3>
  <div class="grid-boards" id="gridBoards"></div>
</div>
<script>
const SLOTS = {json.dumps(js_slots)};
const ANON_LABELS = ['Candidate A', 'Candidate B', 'Candidate C', 'Candidate D', 'Candidate E', 'Candidate F'];
let nativeZoom = false;
let blindMode = false;

const condFilter = document.getElementById('condFilter');
const slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const splitRng = document.getElementById('splitRng');
const blindBtn = document.getElementById('blindBtn');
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
      : `${{s.sid}} (${{s.cond}}, ${{s.country}}) | V0:${{s.v.V0.cov}}% -> V4:${{s.v.V4.cov}}% | DINO:${{s.v.V4.dino}}`;
    slotSel.appendChild(o);
  }});
}}

function populateLayerSelects(s) {{
  const prevL = leftSel.value || 'V0_original.jpg';
  const prevR = rightSel.value || 'V4.jpg';
  const opts = blindMode ? [
    ['orig_X.jpg', 'Original X'],
    ['base_T.jpg', 'Exposure Reference T'],
    ...s.blind_order.map((vk, i) => [`${{vk}}.jpg`, ANON_LABELS[i]]),
  ] : [
    ['orig_X.jpg', 'Original X'],
    ['base_T.jpg', 'Exposure Reference T'],
    ['V0_original.jpg', 'V0_original (R4.2 Core)'],
    ['V0.jpg', 'V0 (Orig S1 + 8 ctrl)'],
    ['V1.jpg', 'V1 (Orig S1 + 32 ctrl)'],
    ['V2.jpg', 'V2 (S4_cons + 8 ctrl)'],
    ['V3.jpg', 'V3 (S4_cons + 32 ctrl)'],
    ['V4.jpg', 'V4 (S4_cons + 32 ctrl + G3)'],
    ['v0_klr.jpg', 'Map: V0 K/L/R'],
    ['v4_klr.jpg', 'Map: V4 K/L/R'],
    ['newly_editable.jpg', 'Map: Newly Editable (V4 vs V0)'],
    ['v4_strength.jpg', 'Map: V4 Strength [0..0.8]'],
    ['abs_rgb_diff_v4_v0.jpg', 'Map: |ΔRGB| V4−V0 [0..40]'],
    ['abs_ev_diff_v4_v0.jpg', 'Map: |ΔEV| V4−V0 [0..1.0]'],
  ];
  leftSel.innerHTML = ''; rightSel.innerHTML = '';
  opts.forEach(([val, txt]) => {{
    const ol = document.createElement('option'); ol.value = val; ol.textContent = txt; leftSel.appendChild(ol);
    const or = document.createElement('option'); or.value = val; or.textContent = txt; rightSel.appendChild(or);
  }});
  if ([...leftSel.options].some(o => o.value === prevL)) leftSel.value = prevL; else leftSel.value = 'orig_X.jpg';
  if ([...rightSel.options].some(o => o.value === prevR)) rightSel.value = prevR; else rightSel.value = blindMode ? `${{s.blind_order[0]}}.jpg` : 'V4.jpg';
}}

function render() {{
  const s = SLOTS.find(x => x.sid === slotSel.value) || SLOTS[0];
  populateLayerSelects(s);
  updateImages(s);
}}

function updateImages(s) {{
  s = s || SLOTS.find(x => x.sid === slotSel.value) || SLOTS[0];
  imgLeft.src = `viz/${{s.sid}}/${{leftSel.value}}`;
  imgRight.src = `viz/${{s.sid}}/${{rightSel.value}}`;
  const wCss = nativeZoom ? '1536px' : '100%';
  imgLeft.style.width = wCss; imgRight.style.width = wCss;
  document.getElementById('cropImg').src = `viz/${{s.sid}}/crop_1to1.jpg`;
  document.getElementById('boardImg').src = `boards/${{s.sid}}_board.jpg`;
  document.getElementById('blindSection').style.display = blindMode ? 'block' : 'none';
  document.getElementById('revealSection').style.display = blindMode ? 'none' : 'block';

  if (blindMode) {{
    document.getElementById('metaBar').innerHTML = `
      <span class="badge"><b>${{s.sid}}</b> (${{s.cond}} / ${{s.group}} / ${{s.country}})</span>
      <span class="badge" style="border-color:#e67e22;color:#f5b041;">BLIND REVIEW ACTIVE — Variant identities & metrics hidden until you click Reveal ID</span>`;
    const bg = document.getElementById('blindGrid');
    bg.innerHTML = '';
    s.blind_order.forEach((vk, i) => {{
      const d = document.createElement('div'); d.className = 'blind-card';
      d.innerHTML = `<img src="viz/${{s.sid}}/${{vk}}.jpg"><div class="bcap"><b>${{ANON_LABELS[i]}}</b><span>Click to compare</span></div>`;
      d.onclick = () => {{ rightSel.value = `${{vk}}.jpg`; updateImages(s); window.scrollTo({{top:0,behavior:'smooth'}}); }};
      bg.appendChild(d);
    }});
  }} else {{
    document.getElementById('metaBar').innerHTML = `
      <span class="badge"><b>${{s.sid}}</b> (${{s.cond}} / ${{s.group}} / ${{s.country}})</span>
      <span class="badge">Cov: V0o=${{s.v.V0_original.cov}}% | V0=${{s.v.V0.cov}}% | V1=${{s.v.V1.cov}}% | V2=${{s.v.V2.cov}}% | V3=${{s.v.V3.cov}}% | V4=${{s.v.V4.cov}}%</span>
      <span class="badge">DINO: V0=${{s.v.V0.dino}} V4=${{s.v.V4.dino}} | LPIPS_T: V0=${{s.v.V0.lpips_T}} V4=${{s.v.V4.lpips_T}} | L_MAE: V4=${{s.v.V4.L_mae}}</span>`;
  }}
  updateSplit();
}}

function renderIndex() {{
  const gb = document.getElementById('gridBoards');
  gb.innerHTML = '';
  const cf = condFilter.value;
  SLOTS.filter(s => cf === 'ALL' || s.cond === cf).forEach(s => {{
    const d = document.createElement('div'); d.className = 'card';
    const imgSrc = blindMode ? `viz/${{s.sid}}/orig_X.jpg` : `boards/${{s.sid}}_board.jpg`;
    const capTxt = blindMode
      ? `<b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}}) — Click for Blind Review`
      : `<b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}}) — V0:${{s.v.V0.cov}}% → V4:${{s.v.V4.cov}}% | DINO:${{s.v.V4.dino}}`;
    d.innerHTML = `<img loading="lazy" src="${{imgSrc}}"><div class="cap">${{capTxt}}</div>`;
    d.onclick = () => {{ slotSel.value = s.sid; render(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    gb.appendChild(d);
  }});
}}

function updateSplit() {{ topLayer.style.width = splitRng.value + '%'; }}
condFilter.onchange = () => {{ populateSlots(); render(); renderIndex(); }};
slotSel.onchange = render;
leftSel.onchange = () => updateImages();
rightSel.onchange = () => updateImages();
splitRng.oninput = updateSplit;
document.getElementById('zoomBtn').onclick = () => {{
  nativeZoom = !nativeZoom;
  document.getElementById('zoomBtn').classList.toggle('active', nativeZoom);
  updateImages();
}};
blindBtn.onclick = () => {{
  blindMode = !blindMode;
  blindBtn.textContent = blindMode ? 'Blind Review Mode: ON (Click to Reveal ID)' : 'Blind Review Mode: OFF (Revealed)';
  blindBtn.classList.toggle('blind-on', blindMode);
  const cur = slotSel.value;
  populateSlots();
  slotSel.value = cur;
  render();
  renderIndex();
}};

populateSlots();
render();
renderIndex();
</script></body></html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoCERA Round 11.4 Gallery & Figures Builder")
    ap.add_argument("--report-dir", type=Path, required=True)
    args = ap.parse_args()
    rd = args.report_dir
    fig_dir = rd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sum_rows = _read_csv(rd / "per-condition-summary.csv")
    paired = _read_csv(rd / "paired-comparisons.csv")
    fact_rows = _read_csv(rd / "factorial-effects.csv")
    ps_rows = _read_csv(rd / "per-slot-metrics.csv")
    trans_rows = _read_csv(rd / "permission-transitions.csv")
    light_rows = _read_csv(rd / "light-only-diagnostics.csv")
    light_cls_rows = _read_csv(rd / "light-only-by-class.csv")
    sa_hist = _read_csv(rd / "safety-audit-historical-3sets.csv")
    sa_31 = _read_csv(rd / "safety-audit-r11-3-1-320pt.csv")
    repro = json.loads((rd / "reproducibility.json").read_text(encoding="utf-8"))

    make_fig01_coverage_vs_actual_edit(sum_rows, trans_rows, fig_dir / "fig01_coverage_vs_actual_edit.png")
    make_fig02_weather_vs_preservation(sum_rows, paired, fig_dir / "fig02_weather_vs_preservation.png")
    make_fig03_factorial_effects(paired, fact_rows, fig_dir / "fig03_factorial_decomposition.png")
    make_fig04_light_only_and_vae(light_rows, light_cls_rows, fig_dir / "fig04_light_only_and_vae_control.png")
    make_fig05_safety_permission_vs_actual(sa_hist, sa_31, fig_dir / "fig05_safety_permission_vs_actual_edit.png")
    make_fig06_runtime_and_dedup(ps_rows, repro, fig_dir / "fig06_runtime_and_dedup.png")
    build_boards_highlights_and_html(rd, ps_rows, repro)
    print("[round11.4 gallery] Published 6 figures, 40 3x4 boards, highlights, and Blind/Reveal interactive index.html!", flush=True)


if __name__ == "__main__":
    main()
