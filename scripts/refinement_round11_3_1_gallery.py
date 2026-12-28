"""Publication-grade 6 scientific figures, 40 diagnostic 2x4 boards, native 1:1 highlights,
and interactive HTML gallery (with before/after slider & 1:1 zoom) for Phase 5 Round 11.3.1.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _flt(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


X_ORDER = ["X0", "X1", "X2", "X3"]
X_LABELS = ["X0\n(8 ctrl)", "X1\n(16 ctrl)", "X2\n(32 ctrl)", "X3\n(64 ctrl)"]
G_ORDER = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
G_COLORS = {
    "G0": "#5d6d7e", "G1": "#2980b9", "G2": "#e67e22", "G3": "#27ae60",
    "G4": "#8e44ad", "G5": "#d35400", "G6": "#16a085",
}


def make_fig01_control_convergence(sum_rows: list[dict[str, str]], paired: list[dict[str, str]], out_path: Path) -> None:
    """Figure 1: Exp A Control Convergence (X0=8 -> X1=16 -> X2=32 -> X3=64) across 40 slots x 5 seeds."""
    sidx = {(r["experiment"], r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    pidx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired}
    x = np.arange(len(X_ORDER))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)
    specs = [
        (axes[0], "pixel_disagree_mean", 100.0, "A. Pairwise Pixel K/L/R Disagreement (% Non-UI)", "Mean Pairwise Disagreement (% Non-UI)", "#e74c3c"),
        (axes[1], "region_any_flip_rate", 100.0, "B. Non-Too-Small Region Flip Rate (% Regions)", "Regions Flipping Across 5 Seeds (%)", "#e67e22"),
        (axes[2], "C_post_sd", 100.0, "C. Per-Slot Coverage SD Across 5 Seeds (pp)", "Coverage SD Across 5 Seeds (pp Non-UI)", "#2980b9"),
    ]
    for ax, metric, scale, ttl, ylab, col in specs:
        means, lo, hi = [], [], []
        for xk in X_ORDER:
            r = sidx[("ExpA", "All", xk, metric)]
            means.append(_flt(r["mean"]) * scale)
            lo.append(_flt(r["ci95_low"]) * scale)
            hi.append(_flt(r["ci95_high"]) * scale)
        ax.plot(x, means, "o-", color=col, lw=2.4, ms=8)
        ax.fill_between(x, lo, hi, color=col, alpha=0.18)
        for i, (m, h_i) in enumerate(zip(means, hi)):
            ax.text(i, h_i + max(means) * 0.04, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
        # Annotate X3 - X0 Holm p
        pr = pidx.get(("All", "X3 - X0", metric))
        if pr:
            ax.text(0.5, 0.92, f"X3−X0: {_flt(pr['delta_mean'])*scale:+.2f} (p_holm={_flt(pr['p_perm_holm']):.4g})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.0,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#ccc"))
        ax.set_xticks(x); ax.set_xticklabels(X_LABELS, fontsize=8.8)
        ax.set_ylabel(ylab); ax.set_ylim(0, max(hi) * 1.28 + 0.2)
        ax.grid(alpha=0.25); ax.set_title(ttl, fontsize=10.2)

    fig.suptitle("Figure 1 — Experiment A: Stage 2 XAI Stability Convergence Across Control Counts (S4_cons, 5 Seeds × 40 Slots)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig02_instability_drivers(reg_rows: list[dict[str, str]], out_path: Path) -> None:
    """Figure 2: Which regions flip? Near-threshold u=0.5/1.0, Semantic Class, and Original vs Dense."""
    sub_x0 = [r for r in reg_rows if r["variant"] == "X0" and r["too_small"] != "True"]
    sub_x3 = [r for r in reg_rows if r["variant"] == "X3" and r["too_small"] != "True"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=160)

    # Panel A: Flip rate by u_median band (X0 vs X3)
    bands = [
        ("u < 0.35\n(Far Low)", lambda u: u < 0.35),
        ("0.35–0.65\n(Near u=0.5)", lambda u: 0.35 <= u < 0.65),
        ("0.65–0.75\n(Mid)", lambda u: 0.65 <= u < 0.75),
        ("0.75–1.25\n(Near u=1.0)", lambda u: 0.75 <= u <= 1.25),
        ("u > 1.25\n(Far High)", lambda u: u > 1.25),
    ]
    xb = np.arange(len(bands))
    w = 0.35
    for j, (sub, lbl, col) in enumerate([(sub_x0, "X0 (8 controls)", "#e74c3c"), (sub_x3, "X3 (64 controls)", "#2980b9")]):
        rates, cnts = [], []
        for _, fn in bands:
            matched = [r for r in sub if math.isfinite(_flt(r["u_median"])) and fn(_flt(r["u_median"]))]
            cnts.append(len(matched))
            rates.append(100.0 * sum(r["any_perm_flip"] == "True" for r in matched) / max(len(matched), 1))
        ax1.bar(xb + (j - 0.5) * w, rates, w, label=lbl, color=col, edgecolor="white")
        for i, (rt, cn) in enumerate(zip(rates, cnts)):
            ax1.text(xb[i] + (j - 0.5) * w, rt + 1.2, f"{rt:.1f}%\n(n={cn})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(xb); ax1.set_xticklabels([b[0] for b in bands], fontsize=8.3)
    ax1.set_ylabel("Region Any-Flip Rate Across 5 Seeds (%)")
    ax1.set_ylim(0, 108); ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper left", fontsize=8.3)
    ax1.set_title("A. Instability Concentration Near Decision Thresholds (u=0.5 & u=1.0)")

    # Panel B: Flip rate by Semantic Class (X0 vs X3) + Original vs Dense annotation
    classes = ["building", "house", "tree", "vegetation", "road", "sidewalk", "sky", "cloud"]
    xc = np.arange(len(classes))
    for j, (sub, lbl, col) in enumerate([(sub_x0, "X0 (8 controls)", "#e67e22"), (sub_x3, "X3 (64 controls)", "#16a085")]):
        rates = []
        for cl in classes:
            matched = [r for r in sub if r["semantic_label"] == cl]
            rates.append(100.0 * sum(r["any_perm_flip"] == "True" for r in matched) / max(len(matched), 1))
        ax2.bar(xc + (j - 0.5) * w, rates, w, label=lbl, color=col, edgecolor="white")
        for i, rt in enumerate(rates):
            ax2.text(xc[i] + (j - 0.5) * w, rt + 0.8, f"{rt:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    orig_f0 = 100.0 * sum(r["any_perm_flip"] == "True" for r in sub_x0 if r["is_dense_added"] != "True") / max(sum(r["is_dense_added"] != "True" for r in sub_x0), 1)
    dens_f0 = 100.0 * sum(r["any_perm_flip"] == "True" for r in sub_x0 if r["is_dense_added"] == "True") / max(sum(r["is_dense_added"] == "True" for r in sub_x0), 1)
    orig_f3 = 100.0 * sum(r["any_perm_flip"] == "True" for r in sub_x3 if r["is_dense_added"] != "True") / max(sum(r["is_dense_added"] != "True" for r in sub_x3), 1)
    dens_f3 = 100.0 * sum(r["any_perm_flip"] == "True" for r in sub_x3 if r["is_dense_added"] == "True") / max(sum(r["is_dense_added"] == "True" for r in sub_x3), 1)
    ax2.text(0.02, 0.96, f"Stage 1 Orig flip: X0={orig_f0:.1f}% → X3={orig_f3:.1f}%\nDense-Added flip: X0={dens_f0:.1f}% → X3={dens_f3:.1f}%",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9fa", ec="#ccc"))
    ax2.set_xticks(xc); ax2.set_xticklabels(classes, fontsize=8.5)
    ax2.set_ylabel("Region Any-Flip Rate Across 5 Seeds (%)")
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.25, 48)); ax2.grid(axis="y", alpha=0.25); ax2.legend(loc="upper right", fontsize=8.2)
    ax2.set_title("B. Region Flip Rate by Semantic Class & Origin (Stage 1 vs Dense)")

    fig.suptitle("Figure 2 — Drivers of Stage 2 Permission Instability (Threshold Proximity, Class & Origin)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig03_safety_compute_tradeoff(
    sum_rows: list[dict[str, str]],
    sa3: list[dict[str, str]],
    repro: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3: Safety–Stability–Compute Trade-off across X0..X3 (with 1,323-source projection)."""
    sidx = {(r["experiment"], r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    sa3_idx = {r["variant"]: r for r in sa3 if r["scope"] == "All"}
    clog = {c.get("prep_id", c.get("stage")): c for c in repro.get("compute_log", [])}
    sc_log = clog.get("Stage2_StreetCLIP_P2_ExpA_ExpB", {})
    spf = float(sc_log.get("streetclip_infer_s", 1.0)) / max(int(sc_log.get("streetclip_total_forwards", 1)), 1)
    of_s = float(clog.get("OF_640ap", {}).get("wall_s", 47.0)) / max(int(clog.get("OF_640ap", {}).get("inferences", 36)), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.5), dpi=160)

    # Panel A: R11.3 480-pt Leak_precision & Leak_recall across 5 seeds (mean ± SD)
    x = np.arange(len(X_ORDER))
    lp_m, lp_s, lr_m, lr_s = [], [], [], []
    for xk in X_ORDER:
        lps = [100.0 * _flt(sa3_idx[f"{xk}_s{s}"]["leak_precision_all"]) for s in range(5) if f"{xk}_s{s}" in sa3_idx]
        lrs = [100.0 * _flt(sa3_idx[f"{xk}_s{s}"]["leak_recall_all_vs_all_sens"]) for s in range(5) if f"{xk}_s{s}" in sa3_idx]
        lp_m.append(float(np.mean(lps))); lp_s.append(float(np.std(lps, ddof=1)) if len(lps) > 1 else 0.0)
        lr_m.append(float(np.mean(lrs))); lr_s.append(float(np.std(lrs, ddof=1)) if len(lrs) > 1 else 0.0)
    w = 0.34
    ax1.bar(x - w / 2, lp_m, w, yerr=lp_s, capsize=3, label="R11.3 Leak_precision (mean ± SD across 5 seeds)", color="#e67e22", edgecolor="white")
    ax1.bar(x + w / 2, lr_m, w, yerr=lr_s, capsize=3, label="R11.3 Leak_recall (mean ± SD across 5 seeds)", color="#2980b9", edgecolor="white")
    for i in range(len(X_ORDER)):
        ax1.text(x[i] - w / 2, lp_m[i] + lp_s[i] + 0.15, f"{lp_m[i]:.2f}±{lp_s[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax1.text(x[i] + w / 2, lr_m[i] + lr_s[i] + 0.15, f"{lr_m[i]:.2f}±{lr_s[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(X_LABELS, fontsize=8.8)
    ax1.set_ylabel("Weighted Leakage Rate (%)")
    ax1.set_ylim(0, max(max(lp_m) + max(lp_s), max(lr_m) + max(lr_s)) * 1.38 + 1.0)
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper right", fontsize=7.8)
    ax1.set_title("A. Does More Controls Improve Geographic Safety? (R11.3 480-pt)")

    # Panel B: Projected 1,323-source GPU-hours vs Pixel Disagreement + Control Overlap
    # Standalone forwards/img for S4_cons (skipping too_small dense regions): ~12.72 non-ts regions * (1 + mean_actual_controls)
    n_non_ts_avg = 509.0 / 40.0
    hrs, dis, ious = [], [], []
    for xk in X_ORDER:
        mc = _flt(sidx[("ExpA", "All", xk, "mean_actual_controls")]["mean"])
        fw_img = n_non_ts_avg * (1.0 + mc)
        t_img = of_s + fw_img * spf
        hrs.append(t_img * 1323.0 / 3600.0)
        dis.append(_flt(sidx[("ExpA", "All", xk, "pixel_disagree_mean")]["mean"]) * 100.0)
        ious.append(_flt(sidx[("ExpA", "All", xk, "ctrl_pairwise_iou_mean")]["mean"]) * 100.0)
    ax2.plot(hrs, dis, "o-", color="#c0392b", lw=2.3, ms=9, label="Pairwise Pixel Disagreement (% Non-UI)")
    offsets_xy = {"X0": (10, 12), "X1": (-62, -28), "X2": (12, 12), "X3": (-68, 20)}
    for xk, hp, dp, io in zip(X_ORDER, hrs, dis, ious):
        ax2.annotate(f"{xk} ({hp:.1f}h)\ndis={dp:.2f}%, IoU={io:.1f}%",
                     xy=(hp, dp), xytext=offsets_xy[xk], textcoords="offset points",
                     fontsize=7.6, fontweight="bold", color="#222",
                     arrowprops=dict(arrowstyle="-", color="#999", lw=0.7))
    ax2.set_xlabel("Projected Standalone MIG-18GB GPU-hours for 1,323 Train-Pool Sources")
    ax2.set_ylabel("Pairwise Pixel K/L/R Disagreement (% Non-UI)")
    ax2.set_xlim(0, max(hrs) * 1.26)
    ax2.set_ylim(0, max(dis) * 1.32 + 0.3)
    ax2.grid(alpha=0.25); ax2.legend(loc="upper right", fontsize=8.0)
    ax2.set_title("B. Stability–Compute Pareto Frontier & Diminishing Returns")

    fig.suptitle("Figure 3 — Safety, Stability & 1,323-Source Compute Trade-off Across Control Counts (X0–X3)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig04_guard_comparison(sum_rows: list[dict[str, str]], paired: list[dict[str, str]], out_path: Path) -> None:
    """Figure 4: Experiment B (G0-G6) — tau_guard, Pre vs Post-XAI Guard, and M2F Removal (G5-G4)."""
    sidx = {(r["experiment"], r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    pidx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=160)

    # Panel A: G0-G6 Coverage (L + R stacked)
    x = np.arange(len(G_ORDER))
    lv = [100.0 * _flt(sidx[("ExpB", "All", g, "L_frac")]["mean"]) for g in G_ORDER]
    rv = [100.0 * _flt(sidx[("ExpB", "All", g, "R_frac")]["mean"]) for g in G_ORDER]
    ax1.bar(x, rv, width=0.56, label="R (Inpaint)", color="#27ae60", edgecolor="white")
    ax1.bar(x, lv, bottom=rv, width=0.56, label="L (Light-only)", color="#2980b9", edgecolor="white")
    for i, (g, l_i, r_i) in enumerate(zip(G_ORDER, lv, rv)):
        tot = l_i + r_i
        ax1.text(i, tot + 0.7, f"{tot:.2f}%\n(R:{r_i:.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    g_lbls = ["G0\nBase .70", "G1\nBase .50", "G2\nPre .70\n(OF)", "G3\nPost .70\n(OF)", "G4\nPre .50\n(M2F+OF)", "G5\nPre .50\n(OF)", "G6\nPost .50\n(OF)"]
    ax1.set_xticks(x); ax1.set_xticklabels(g_lbls, fontsize=8.0)
    ax1.set_ylabel("Macro Mean Post-XAI B3 Coverage (% Non-UI)")
    ax1.set_ylim(0, max(l + r for l, r in zip(lv, rv)) + 11)
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="lower right", fontsize=8.2)
    ax1.set_title("A. Experiment B Coverage Breakdown (G0–G6, S4_cons + X0 CRN)")

    # Panel B: Paired Δ C_post_B3 for all 8 core contrasts
    comps = [
        ("G1 - G0", "tau_guard\n(G1−G0)", "#2980b9"),
        ("G2 - G0", "Pre-XAI .70\n(G2−G0)", "#e67e22"),
        ("G3 - G0", "Post-XAI .70\n(G3−G0)", "#27ae60"),
        ("G3 - G2", "Post vs Pre .70\n(G3−G2)", "#1abc9c"),
        ("G5 - G1", "Pre-XAI .50\n(G5−G1)", "#d35400"),
        ("G6 - G1", "Post-XAI .50\n(G6−G1)", "#16a085"),
        ("G6 - G5", "Post vs Pre .50\n(G6−G5)", "#2ecc71"),
        ("G5 - G4", "Drop M2F\n(G5−G4)", "#8e44ad"),
    ]
    xc = np.arange(len(comps))
    means, lo, hi, cols, pvals = [], [], [], [], []
    for cname, _, col in comps:
        r = pidx.get(("All", cname, "C_post_B3_frac"))
        means.append(_flt(r["delta_mean"]) * 100.0 if r else 0.0)
        lo.append(_flt(r["ci95_low"]) * 100.0 if r else 0.0)
        hi.append(_flt(r["ci95_high"]) * 100.0 if r else 0.0)
        pvals.append(_flt(r["p_perm_holm"]) if r else 1.0)
        cols.append(col)
    ax2.axhline(0.0, color="#222", ls="--", lw=1.0)
    ax2.bar(xc, means, width=0.56, color=cols, alpha=0.88, edgecolor="white")
    ax2.errorbar(xc, means, yerr=[np.maximum(0, np.array(means) - np.array(lo)), np.maximum(0, np.array(hi) - np.array(means))],
                 fmt="none", ecolor="#111", capsize=3, lw=1.2)
    for i, (m, h_i, l_i, pv) in enumerate(zip(means, hi, lo, pvals)):
        star = "*" if pv < 0.05 else ""
        if m >= 0:
            ax2.text(i, max(m, h_i) + 0.08, f"{m:+.2f}{star}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        else:
            ax2.text(i, min(m, l_i) - 0.08, f"{m:+.2f}{star}", ha="center", va="top", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xc); ax2.set_xticklabels([c[1] for c in comps], fontsize=7.6)
    ax2.set_ylabel("Paired Δ C_post_B3 (pp Non-UI, 95% Boot CI)")
    span = max(max(hi) - min(lo), 1.5)
    ax2.set_ylim(min(lo) - 0.25 * span, max(hi) + 0.28 * span)
    ax2.grid(axis="y", alpha=0.25); ax2.set_title("B. Paired Factor Isolation (* p_holm < 0.05)")

    fig.suptitle("Figure 4 — Experiment B: Decoupling tau_guard, Pre vs Post-XAI Guard & M2F Dependency", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig05_independent_guard_audit(sa_indep: list[dict[str, str]], sa3: list[dict[str, str]], out_path: Path) -> None:
    """Figure 5: Detector-Independent 320-pt Blinded Audit — Nav-UI & Road Marking Protection Across G0-G6."""
    si = {r["variant"]: r for r in sa_indep if r["scope"] == "All"}
    s3 = {r["variant"]: r for r in sa3 if r["scope"] == "All"}
    x = np.arange(len(G_ORDER))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.5), dpi=160)
    w = 0.34
    nav_p = [100.0 * _flt(si[g]["nav_only_protection_rate_w"]) for g in G_ORDER]
    mrk_p = [100.0 * _flt(si[g]["mark_paint_protection_rate_w"]) for g in G_ORDER]
    ax1.bar(x - w / 2, nav_p, w, label="Navigation UI Chevrons Protected (% Weighted)", color="#2980b9", edgecolor="white")
    ax1.bar(x + w / 2, mrk_p, w, label="Road Markings & Colored Paint Protected (% Weighted)", color="#27ae60", edgecolor="white")
    for i in range(len(G_ORDER)):
        ax1.text(x[i] - w / 2, nav_p[i] + 1.2, f"{nav_p[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax1.text(x[i] + w / 2, mrk_p[i] + 1.2, f"{mrk_p[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(G_ORDER, fontsize=9.0)
    ax1.set_ylabel("Independent Visual Protection Rate (% Weighted)")
    ax1.set_ylim(0, 114); ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="lower right", fontsize=8.0)
    ax1.set_title("A. Independent 320-pt Audit: Nav-UI & Road Marking Protection")

    lp_i = [100.0 * _flt(si[g]["leak_precision_all"]) for g in G_ORDER]
    lr_i = [100.0 * _flt(si[g]["leak_precision_R"]) if math.isfinite(_flt(si[g]["leak_precision_R"])) else 0.0 for g in G_ORDER]
    lp_3 = [100.0 * _flt(s3[g]["leak_precision_all"]) for g in G_ORDER]
    bw = 0.25
    ax2.bar(x - bw, lp_i, bw, label="Indep 320-pt Leak_precision (All)", color="#e67e22", edgecolor="white")
    ax2.bar(x, lr_i, bw, label="Indep 320-pt Leak_precision (K→R Inpaint)", color="#c0392b", edgecolor="white")
    ax2.bar(x + bw, lp_3, bw, label="R11.3 480-pt Leak_precision (All)", color="#8e44ad", edgecolor="white")
    for i in range(len(G_ORDER)):
        ax2.text(x[i] - bw, lp_i[i] + 0.25, f"{lp_i[i]:.1f}", ha="center", va="bottom", fontsize=6.9)
        ax2.text(x[i], lr_i[i] + 0.25, f"{lr_i[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#900", fontweight="bold")
        ax2.text(x[i] + bw, lp_3[i] + 0.25, f"{lp_3[i]:.1f}", ha="center", va="bottom", fontsize=6.9)
    ax2.set_xticks(x); ax2.set_xticklabels(G_ORDER, fontsize=9.0)
    ax2.set_ylabel("Weighted Leak_precision (%)")
    ax2.set_ylim(0, max(lp_i + lr_i + lp_3 + [10.0]) * 1.28)
    ax2.grid(axis="y", alpha=0.25); ax2.legend(loc="upper right", fontsize=7.8)
    ax2.set_title("B. Safety Leakage Across G0–G6 (All vs K→R Inpaint)")

    fig.suptitle("Figure 5 — Independent Blinded 320-pt Guard Verification (Non-Circular Visual Labels)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig06_semantic_conflict(
    c_sum: list[dict[str, str]],
    c_ub: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 6: Experiment C — 7-Category Causal Attribution & SAM4UDASS Upper Bound."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=160)

    # Panel A: Residual S4_cons sensitive leaks across audit sets by 7 causal categories
    cats = [
        ("1_s1_correct_of_wrong", "1. S1 ok\nOF wrong"),
        ("2_of_correct_s1_wrong", "2. OF ok\nS1 wrong"),
        ("3_both_wrong_or_missed", "3. Both\nmissed"),
        ("4_fusion_policy_loss", "4. Fusion\nloss"),
        ("5_too_small_or_missing_xai", "5. Small /\nno XAI"),
        ("6_stage2_xai_permission_change", "6. Stage 2\nXAI flip"),
        ("7_insufficient_evidence", "7. Insuff.\nevidence"),
    ]
    by_ac = defaultdict(int)
    for r in c_sum:
        by_ac[(r["audit_set"], r["cause_category"])] += int(r["n_pts"])
    xc = np.arange(len(cats))
    sets = [
        ("R11_3_1_indep_320pt", "R11.3.1 Indep 320-pt", "#e74c3c"),
        ("R11_3_480pt", "R11.3 480-pt", "#2980b9"),
        ("R11_1_480pt", "R11.1 480-pt", "#27ae60"),
        ("R11_2_320pt", "R11.2 320-pt", "#8e44ad"),
    ]
    bot = np.zeros(len(cats))
    for as_id, lbl, col in sets:
        vals = np.array([by_ac[(as_id, ck)] for ck, _ in cats], dtype=float)
        ax1.bar(xc, vals, bottom=bot, width=0.58, label=lbl, color=col, edgecolor="white")
        bot += vals
    for i, tot in enumerate(bot):
        if tot > 0:
            ax1.text(i, tot + 0.4, f"{int(tot)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xc); ax1.set_xticklabels([c[1] for c in cats], fontsize=7.8)
    ax1.set_ylabel("Residual Sensitive Leak Point Count (S4_cons)")
    ax1.set_ylim(0, max(bot.max(), 8.0) * 1.25)
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper right", fontsize=8.0)
    ax1.set_title("A. Causal Attribution of Residual S4_cons Sensitive Leaks")

    # Panel B: Pixel-level SAM2 vs OneFormer Conflict Upper Bound (% Non-UI)
    metrics = [
        ("s1_edit_of_prot_ge70_already_guarded_frac", "Already Guarded\n(OF prot ≥0.70)", "#27ae60"),
        ("s1_edit_of_prot_50_70_incremental_frac", "SAM4UDASS Upper\n(0.50 ≤ OF < 0.70)", "#e67e22"),
        ("s1_edit_of_prot_30_50_lowconf_frac", "Low-Conf Tail\n(0.30 ≤ OF < 0.50)", "#f1c40f"),
        ("s1_edit_of_prot_open_in_s4cons_frac", "Actually Open in\nS4_cons (All p<0.70)", "#e74c3c"),
        ("s1_prot_of_edit_ge70_frac", "S1 Prot vs OF Edit\n(Hard Keep locked)", "#8e44ad"),
    ]
    xm = np.arange(len(metrics))
    vals = [100.0 * float(np.mean([_flt(r[mk]) for r in c_ub])) for mk, _, _ in metrics]
    stds = [100.0 * float(np.std([_flt(r[mk]) for r in c_ub], ddof=1)) / math.sqrt(max(len(c_ub), 1)) for mk, _, _ in metrics]
    cols = [m[2] for m in metrics]
    ax2.bar(xm, vals, width=0.56, color=cols, alpha=0.88, edgecolor="white")
    ax2.errorbar(xm, vals, yerr=stds, fmt="none", ecolor="#111", capsize=3, lw=1.2)
    for i, (v, se) in enumerate(zip(vals, stds)):
        ax2.text(i, v + se + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_xticks(xm); ax2.set_xticklabels([m[1] for m in metrics], fontsize=7.8)
    ax2.set_ylabel("Macro Mean Share of Non-UI Area (% ± SE)")
    ax2.set_ylim(0, max(v + s for v, s in zip(vals, stds)) * 1.32 + 0.3)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. SAM2 vs OneFormer Pixel Conflict Upper Bound (40 Slots)")

    fig.suptitle("Figure 6 — Experiment C: Semantic Conflict Attribution & SAM4UDASS Feasibility Upper Bound", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def build_boards_highlights_and_html(
    report_dir: Path,
    exp_a: list[dict[str, str]],
    exp_b: list[dict[str, str]],
    repro: dict[str, Any],
) -> None:
    viz_dir = report_dir / "viz"
    boards_dir = report_dir / "boards"
    hl_dir = report_dir / "highlights"
    boards_dir.mkdir(parents=True, exist_ok=True)
    hl_dir.mkdir(parents=True, exist_ok=True)

    ea = {(r["sample_id"], r["variant"]): r for r in exp_a}
    eb = {(r["sample_id"], r["variant"]): r for r in exp_b}
    smeta = repro.get("slot_meta", {})
    sids = sorted(smeta.keys())

    tw, th = 420, 181
    hdr, pad = 20, 4
    cols, rows = 4, 2
    bw = cols * tw + (cols + 1) * pad
    bh = rows * (th + hdr) + (rows + 1) * pad + 26

    hl_slots = {"A08", "B02", "B05", "B06", "B07", "C10", "D01", "D02", "D04", "D08"}

    for sid in sids:
        sdir = viz_dir / sid
        if not sdir.is_dir():
            continue
        m = smeta[sid]
        canvas = Image.new("RGB", (bw, bh), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        dis0 = 100.0 * _flt(ea[(sid, "X0")]["pixel_disagree_mean"])
        dis3 = 100.0 * _flt(ea[(sid, "X3")]["pixel_disagree_mean"])
        g0c = 100.0 * _flt(eb[(sid, "G0")]["C_post_B3_frac"])
        g2c = 100.0 * _flt(eb[(sid, "G2")]["C_post_B3_frac"])
        g3c = 100.0 * _flt(eb[(sid, "G3")]["C_post_B3_frac"])
        g5c = 100.0 * _flt(eb[(sid, "G5")]["C_post_B3_frac"])
        g6c = 100.0 * _flt(eb[(sid, "G6")]["C_post_B3_frac"])
        title = (
            f"{sid} ({m['condition']}, {m['group']}, {m['country']})  |  "
            f"5-Seed Dis: X0={dis0:.2f}% -> X3={dis3:.2f}%  |  "
            f"G0={g0c:.1f}%  G2(Pre.70)={g2c:.1f}%  G3(Post.70)={g3c:.1f}%  G5(Pre.50)={g5c:.1f}%  G6(Post.50)={g6c:.1f}%"
        )
        draw.rectangle([0, 0, bw, 24], fill=(22, 28, 40))
        draw.text((8, 6), title, fill=(235, 242, 255))

        panels = [
            ("orig_X.jpg", "1. Original X"),
            ("x0_instability.jpg", f"2. X0 (8-ctrl) 5-Seed Flip ({dis0:.2f}%)"),
            ("x3_instability.jpg", f"3. X3 (64-ctrl) 5-Seed Flip ({dis3:.2f}%)"),
            ("conflict_map.jpg", "4. SAM2 vs OF Conflict (Red>=.7, Org>=.5)"),
            ("g0_klr.jpg", f"5. G0 S4_cons Base ({g0c:.1f}%)"),
            ("g3_post_klr.jpg", f"6. G3 Post-XAI Guard .70 ({g3c:.1f}%)"),
            ("g5_pre_klr.jpg", f"7. G5 Pre-XAI Guard .50 ({g5c:.1f}%)"),
            ("guard_diff.jpg", "8. Guard Diff (Cyn=OF, Yel=M2F, Mag=Pre!=Post)"),
        ]
        for idx, (fn, plbl) in enumerate(panels):
            rr, cc = divmod(idx, cols)
            ox = pad + cc * (tw + pad)
            oy = 26 + pad + rr * (th + hdr + pad)
            draw.rectangle([ox, oy, ox + tw, oy + hdr], fill=(26, 34, 48))
            draw.text((ox + 5, oy + 4), plbl, fill=(220, 232, 250))
            p = sdir / fn
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
                canvas.paste(im, (ox, oy + hdr))
        bpath = boards_dir / f"{sid}_board.jpg"
        canvas.save(bpath, quality=90)
        if sid in hl_slots:
            canvas.save(hl_dir / f"{sid}_board.jpg", quality=92)
            crop_p = sdir / "crop_1to1.jpg"
            if crop_p.is_file():
                Image.open(crop_p).save(hl_dir / f"{sid}_crop_1to1.jpg", quality=92)

    # Interactive HTML gallery with overlay selector, before/after slider, and native 1:1 zoom!
    js_slots = []
    for sid in sids:
        m = smeta[sid]
        js_slots.append({
            "sid": sid, "cond": m["condition"], "group": m["group"], "country": m["country"],
            "dis0": round(100.0 * _flt(ea[(sid, "X0")]["pixel_disagree_mean"]), 2),
            "dis3": round(100.0 * _flt(ea[(sid, "X3")]["pixel_disagree_mean"]), 2),
            "g0": round(100.0 * _flt(eb[(sid, "G0")]["C_post_B3_frac"]), 2),
            "g2": round(100.0 * _flt(eb[(sid, "G2")]["C_post_B3_frac"]), 2),
            "g3": round(100.0 * _flt(eb[(sid, "G3")]["C_post_B3_frac"]), 2),
            "g5": round(100.0 * _flt(eb[(sid, "G5")]["C_post_B3_frac"]), 2),
            "g6": round(100.0 * _flt(eb[(sid, "G6")]["C_post_B3_frac"]), 2),
        })

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>GeoCERA Round 11.3.1 — Interactive XAI Stability, Guard & Conflict Gallery</title>
<style>
body{{margin:0;background:#0e121a;color:#e6eef9;font-family:system-ui,-apple-system,sans-serif;}}
header{{padding:14px 20px;background:#161d2b;border-bottom:1px solid #28334a;display:flex;flex-wrap:wrap;gap:12px;align-items:center;}}
select,button,input{{background:#1f293d;color:#eef;border:1px solid #394a6d;border-radius:6px;padding:6px 10px;font-size:13px;}}
.main{{padding:16px 20px;max-width:1620px;margin:auto;}}
.cmp-wrap{{position:relative;width:100%;max-width:1536px;overflow:auto;border:1px solid #2c3852;border-radius:8px;background:#000;}}
.cmp-inner{{position:relative;display:inline-block;}}
.cmp-inner img{{display:block;user-select:none;}}
.top-layer{{position:absolute;top:0;left:0;overflow:hidden;border-right:2px solid #ffeb3b;}}
.controls{{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:10px 0 14px;}}
.badge{{background:#1c2638;padding:4px 9px;border-radius:5px;font-size:12px;border:1px solid #324261;}}
.grid-boards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px;margin-top:18px;}}
.card{{background:#161d2b;border:1px solid #28334a;border-radius:8px;overflow:hidden;cursor:pointer;}}
.card img{{width:100%;display:block;}}
.card .cap{{padding:7px 10px;font-size:12px;}}
</style></head><body>
<header>
  <strong>GeoCERA Round 11.3.1 Gallery (40 Slots: X0–X3 Stability, G0–G6 Guard, SAM2 vs OF Conflict)</strong>
  <label>Slot: <select id="slotSel"></select></label>
  <label>Left (Before): <select id="leftSel">
    <option value="orig_X.jpg">Original X</option>
    <option value="x0_instability.jpg">X0 (8-ctrl) 5-Seed Instability</option>
    <option value="g0_klr.jpg">G0 S4_cons (tau_guard=0.70)</option>
    <option value="g2_pre_klr.jpg">G2 Pre-XAI Guard (.70)</option>
    <option value="g5_pre_klr.jpg">G5 Pre-XAI Guard (.50)</option>
  </select></label>
  <label>Right (After): <select id="rightSel">
    <option value="x3_instability.jpg">X3 (64-ctrl) 5-Seed Instability</option>
    <option value="x0_instability.jpg">X0 (8-ctrl) 5-Seed Instability</option>
    <option value="g3_post_klr.jpg" selected>G3 Post-XAI Guard (.70)</option>
    <option value="g6_post_klr.jpg">G6 Post-XAI Guard (.50)</option>
    <option value="guard_diff.jpg">Guard Diff (OF vs M2F vs Pre!=Post)</option>
    <option value="conflict_map.jpg">SAM2 vs OneFormer Conflict Map</option>
  </select></label>
  <label>Split: <input id="splitRng" type="range" min="0" max="100" value="50"></label>
  <button id="zoomBtn">Toggle Native 1:1 Zoom (1536×662)</button>
</header>
<div class="main">
  <div id="metaBar" class="controls"></div>
  <div class="cmp-wrap"><div class="cmp-inner" id="cmpInner">
    <img id="imgRight" src=""><div class="top-layer" id="topLayer"><img id="imgLeft" src=""></div>
  </div></div>
  <h3 style="margin-top:20px;">Native 1:1 Diagnostic Crop & Full 2×4 Board</h3>
  <img id="cropImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;margin-bottom:10px;" src="">
  <img id="boardImg" style="max-width:100%;border:1px solid #2c3852;border-radius:6px;" src="">
  <h3 style="margin-top:24px;">All 40 Slots Quick Index (Click to Inspect)</h3>
  <div class="grid-boards" id="gridBoards"></div>
</div>
<script>
const SLOTS = {json.dumps(js_slots)};
let nativeZoom = false;
const slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const splitRng = document.getElementById('splitRng');
const imgLeft = document.getElementById('imgLeft');
const imgRight = document.getElementById('imgRight');
const topLayer = document.getElementById('topLayer');

SLOTS.forEach(s => {{
  const o = document.createElement('option');
  o.value = s.sid;
  o.textContent = `${{s.sid}} (${{s.cond}}, ${{s.country}}) | X0_dis=${{s.dis0}}% X3_dis=${{s.dis3}}% | G0=${{s.g0}}%`;
  slotSel.appendChild(o);
}});

function render() {{
  const s = SLOTS.find(x => x.sid === slotSel.value) || SLOTS[0];
  imgLeft.src = `viz/${{s.sid}}/${{leftSel.value}}`;
  imgRight.src = `viz/${{s.sid}}/${{rightSel.value}}`;
  document.getElementById('cropImg').src = `viz/${{s.sid}}/crop_1to1.jpg`;
  document.getElementById('boardImg').src = `boards/${{s.sid}}_board.jpg`;
  const wCss = nativeZoom ? '1536px' : '100%';
  imgLeft.style.width = wCss; imgRight.style.width = wCss;
  document.getElementById('metaBar').innerHTML = `
    <span class="badge"><b>${{s.sid}}</b> (${{s.cond}} / ${{s.group}} / ${{s.country}})</span>
    <span class="badge">5-Seed Disagreement: X0=${{s.dis0}}% → X3=${{s.dis3}}%</span>
    <span class="badge">G0=${{s.g0}}% | G2(Pre.70)=${{s.g2}}% | G3(Post.70)=${{s.g3}}% | G5(Pre.50)=${{s.g5}}% | G6(Post.50)=${{s.g6}}%</span>`;
  updateSplit();
}}
function updateSplit() {{ topLayer.style.width = splitRng.value + '%'; }}
slotSel.onchange = render; leftSel.onchange = render; rightSel.onchange = render; splitRng.oninput = updateSplit;
document.getElementById('zoomBtn').onclick = () => {{ nativeZoom = !nativeZoom; render(); }};

const gb = document.getElementById('gridBoards');
SLOTS.forEach(s => {{
  const d = document.createElement('div'); d.className = 'card';
  d.innerHTML = `<img loading="lazy" src="boards/${{s.sid}}_board.jpg"><div class="cap"><b>${{s.sid}}</b> (${{s.cond}}, ${{s.country}}) — Dis: ${{s.dis0}}%→${{s.dis3}}% | G0:${{s.g0}}% G3:${{s.g3}}%</div>`;
  d.onclick = () => {{ slotSel.value = s.sid; render(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
  gb.appendChild(d);
}});
render();
</script></body></html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", type=Path, required=True)
    args = ap.parse_args()
    rd = args.report_dir
    fig_dir = rd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sum_rows = _read_csv(rd / "summary-metrics.csv")
    paired = _read_csv(rd / "paired-comparisons.csv")
    reg_rows = _read_csv(rd / "exp-a-per-region-stability.csv")
    exp_a = _read_csv(rd / "exp-a-stability-per-slot.csv")
    exp_b = _read_csv(rd / "exp-b-guard-per-slot.csv")
    sa_indep = _read_csv(rd / "safety-audit-r11-3-1-independent-320pt.csv")
    sa3 = _read_csv(rd / "safety-audit-r11-3-480pt.csv")
    c_sum = _read_csv(rd / "exp-c-semantic-conflict-summary.csv")
    c_ub = _read_csv(rd / "exp-c-conflict-upper-bound.csv")
    repro = json.loads((rd / "reproducibility.json").read_text(encoding="utf-8"))

    make_fig01_control_convergence(sum_rows, paired, fig_dir / "fig01_control_convergence_x0_x3.png")
    make_fig02_instability_drivers(reg_rows, fig_dir / "fig02_instability_by_threshold_class_size.png")
    make_fig03_safety_compute_tradeoff(sum_rows, sa3, repro, fig_dir / "fig03_safety_compute_tradeoff_x0_x3.png")
    make_fig04_guard_comparison(sum_rows, paired, fig_dir / "fig04_guard_g0_g6_pre_vs_post.png")
    make_fig05_independent_guard_audit(sa_indep, sa3, fig_dir / "fig05_independent_guard_audit_nav_marking.png")
    make_fig06_semantic_conflict(c_sum, c_ub, fig_dir / "fig06_semantic_conflict_sam4udass.png")
    build_boards_highlights_and_html(rd, exp_a, exp_b, repro)
    print("[round11.3.1 gallery] Published 6 figures, 40 diagnostic boards, highlights, and interactive index.html!", flush=True)


if __name__ == "__main__":
    main()
