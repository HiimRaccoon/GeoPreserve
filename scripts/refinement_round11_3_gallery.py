"""Publish all 9 required scientific figures, 40 diagnostic boards (2x5 S0-S8), native 1:1 highlight strips,
and the interactive S0-S8 HTML gallery for Phase 5 Round 11.3.

Runs cleanly on local CPU from finalized CSVs + reproducibility.json + viz JPEGs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


S_ORDER = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
S_COLORS = {
    "S0": "#5d6d7e",
    "S1": "#3498db",
    "S2": "#16a085",
    "S3": "#e67e22",
    "S4": "#e74c3c",
    "S5": "#d35400",
    "S6": "#c0392b",
    "S7": "#f39c12",
    "S8": "#8e44ad",
}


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
# 9 Required Scientific Figures
# ---------------------------------------------------------------------------


def make_fig01_funnel_and_lr(sum_idx: dict, out_path: Path) -> None:
    """Figure 1: S0-S8 Non-UI Partition Funnel + L vs R (R_sky / R_road / R_sidewalk) Decomposition."""
    vs = S_ORDER
    x = np.arange(len(vs))

    def _p(v: str, m: str) -> float:
        r = sum_idx.get(("All", v, m))
        return _flt(r["pooled"]) * 100.0 if r else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.2, 1.0]})

    r_v = np.array([_p(v, "R_frac") for v in vs])
    l_v = np.array([_p(v, "L_frac") for v in vs])
    kx_v = np.array([_p(v, "K_xai_frac") for v in vs])
    ks_v = np.array([_p(v, "K_semantic_frac") for v in vs])
    ku_v = np.array([_p(v, "K_unseg_frac") for v in vs])
    kh_v = np.clip(100.0 - (r_v + l_v + kx_v + ks_v + ku_v), 0.0, 100.0)

    bot = np.zeros(len(vs))
    for arr, lbl, col in [
        (r_v, "R (Inpaint)", "#27ae60"),
        (l_v, "L (Light-only)", "#2980b9"),
        (kx_v, "K_xai (Locked by Stage 2 B3)", "#f39c12"),
        (ks_v, "K_semantic (Mountain / Soil)", "#8e44ad"),
        (kh_v, "K_hard (T1 / PV / Guard / Other)", "#c0392b"),
        (ku_v, "K_hard: Unsegmented", "#e84393"),
    ]:
        ax1.bar(x, arr, bottom=bot, width=0.60, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bot += arr
    for i in range(len(vs)):
        lr = r_v[i] + l_v[i]
        ax1.text(i, lr / 2.0, f"{lr:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        if ku_v[i] >= 5.5:
            ax1.text(i, 100.0 - ku_v[i] / 2.0, f"{ku_v[i]:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.0)
    ax1.set_ylabel("Pooled Share of Unified Non-UI Area (% |Ω \\ U_guard|)")
    ax1.set_ylim(0, 106)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.1)
    ax1.set_title("A. Exact Non-UI Partition Across S0–S8 (Pooled, n=40)")

    # Panel B: L vs R_sky / R_road / R_sidewalk breakdown of newly opened gain (and total editable)
    r_sky = np.array([_p(v, "R_sky_frac") for v in vs])
    r_rd = np.array([_p(v, "R_road_frac") for v in vs])
    r_sw = np.array([_p(v, "R_sidewalk_frac") for v in vs])
    bot2 = np.zeros(len(vs))
    for arr, lbl, col in [
        (r_sky, "R: Sky/Cloud (Inpaint)", "#1abc9c"),
        (r_rd, "R: Road (Inpaint)", "#27ae60"),
        (r_sw, "R: Sidewalk (Inpaint)", "#52be80"),
        (l_v, "L: Light-only (Building/Tree/Road-A)", "#2980b9"),
    ]:
        ax2.bar(x, arr, bottom=bot2, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bot2 += arr
    for i in range(len(vs)):
        ax2.text(i, bot2[i] + 1.0, f"L:{l_v[i]:.1f}\nR:{r_v[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color="#222")
    ax2.set_xticks(x)
    ax2.set_xticklabels(vs, fontsize=9.0)
    ax2.set_ylabel("Pooled Post-XAI B3 Editable Coverage (% Non-UI)")
    ax2.set_ylim(0, max(bot2) + 12)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.set_title("B. L vs R (Sky / Road / Sidewalk) Decomposition Across S0–S8")

    fig.suptitle("Figure 1 — Round 11.3 Coverage Funnel & L/R Semantic Decomposition Across S0–S8", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig02_component_attribution(paired: list[dict[str, str]], out_path: Path) -> None:
    """Figure 2: Exact Component Attribution (Dense w/o H2, H2a, H2b, Backbone Comparison) with 95% Boot CI."""
    p_idx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired}
    comps = [
        ("S3 - S1", "Dense w/o H2\n(M2F: S3−S1)", "#e67e22"),
        ("S4 - S1", "Dense w/o H2\n(OneF: S4−S1)", "#e74c3c"),
        ("S7 - S3", "Pure H2a\n(M2F: S7−S3)", "#2980b9"),
        ("S8 - S4", "Pure H2a\n(OneF: S8−S4)", "#3498db"),
        ("S5 - S7", "Pure H2b\n(M2F: S5−S7)", "#16a085"),
        ("S6 - S8", "Pure H2b\n(OneF: S6−S8)", "#1abc9c"),
        ("S4 - S3", "Backbone\nno H2 (S4−S3)", "#8e44ad"),
        ("S8 - S7", "Backbone\n+H2a (S8−S7)", "#9b59b6"),
        ("S6 - S5", "Backbone\n+H2a+b (S6−S5)", "#af7ac5"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=160)
    for ax, mc, ttl, ylab in [
        (ax1, "C_post_B3_frac", "A. Paired Δ Post-XAI B3 Editable Coverage (pp, 95% Boot CI)", "Paired Δ C_post_B3 (pp Non-UI)"),
        (ax2, "R_frac", "B. Paired Δ Inpaint (R) Coverage Only (pp, 95% Boot CI)", "Paired Δ R Inpaint (pp Non-UI)"),
    ]:
        x = np.arange(len(comps))
        means, lo, hi, cols, pvals = [], [], [], [], []
        for cname, _, col in comps:
            r = p_idx.get(("All", cname, mc))
            if r:
                means.append(_flt(r["delta_mean"]) * 100.0)
                lo.append(_flt(r["ci95_low"]) * 100.0)
                hi.append(_flt(r["ci95_high"]) * 100.0)
                pvals.append(_flt(r["p_perm_holm"]))
            else:
                means.append(0.0); lo.append(0.0); hi.append(0.0); pvals.append(1.0)
            cols.append(col)
        ax.axhline(0.0, color="#222", lw=1.0, ls="--")
        ax.bar(x, means, width=0.58, color=cols, alpha=0.88, edgecolor="white")
        ax.errorbar(x, means,
                    yerr=[np.maximum(0.0, np.array(means) - np.array(lo)), np.maximum(0.0, np.array(hi) - np.array(means))],
                    fmt="none", ecolor="#111", capsize=3, lw=1.2)
        for i, (m, h_i, l_i, pv) in enumerate(zip(means, hi, lo, pvals)):
            star = "*" if pv < 0.05 else ""
            if m >= 0:
                ax.text(i, max(m, h_i) + 0.35, f"{m:+.2f}{star}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
            else:
                ax.text(i, min(m, l_i) - 0.35, f"{m:+.2f}{star}", ha="center", va="top", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in comps], fontsize=7.5)
        ax.set_ylabel(ylab)
        span = max(max(hi) - min(lo), 4.0)
        ax.set_ylim(min(lo) - 0.22 * span, max(hi) + 0.25 * span)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(ttl)

    fig.suptitle("Figure 2 — Component Attribution: Dense Fallback vs H2a vs H2b vs Backbone (* p_holm < 0.05)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig03_safety_pareto(
    sum_idx: dict,
    aud3: list[dict[str, str]],
    aud2: list[dict[str, str]],
    aud1: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 3: Safety vs Coverage Pareto across R11.3 (480pt disjoint) + Cross-Audit Stability (R11.1/R11.2/R11.3)."""
    a3 = {r["variant"]: r for r in aud3 if r["scope"] == "All"}
    a2 = {r["variant"]: r for r in aud2 if r["scope"] == "All"}
    a1 = {r["variant"]: r for r in aud1 if r["scope"] == "All"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=160)

    # Panel A: R11.3 480-pt Disjoint Audit — Coverage vs Leak_precision (All vs K->R annotated!)
    vs = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    offs = {
        "S1": (8, 5), "S2": (8, 6), "S3": (-85, 22), "S4": (-100, -14),
        "S5": (18, 22), "S6": (18, -24), "S7": (-80, -34), "S8": (-15, 34),
    }
    for vn in vs:
        sr = sum_idx.get(("All", vn, "C_post_B3_frac"))
        ar = a3.get(vn)
        if not sr or not ar:
            continue
        cov = _flt(sr["pooled"]) * 100.0
        lp = _flt(ar["leak_precision_all"])
        lp_pct = 0.0 if not math.isfinite(lp) else lp * 100.0
        n_l = int(ar["n_sens_leak_L"])
        n_r = int(ar["n_sens_leak_R"])
        ax1.scatter(cov, lp_pct, s=135, color=S_COLORS[vn], edgecolors="#111", lw=1.1, zorder=4)
        ax1.annotate(
            f"{vn} (L:{n_l}, R:{n_r})",
            xy=(cov, lp_pct), xytext=offs.get(vn, (6, 4)), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color=S_COLORS[vn],
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.7) if vn in ("S3","S4","S5","S6","S7","S8") else None,
        )
    ax1.set_xlabel("Pooled Post-XAI B3 Editable Coverage (% Non-UI)")
    ax1.set_ylabel("R11.3 480-pt Disjoint Leak_precision (% Weighted Opened)")
    ax1.set_xlim(44.5, 61.5)
    ax1.set_ylim(-1.0, max(12.0, ax1.get_ylim()[1] + 2.5))
    ax1.grid(alpha=0.25)
    ax1.set_title("A. New 480-pt Disjoint Blinded Audit: Coverage vs Leak_precision (L & R counts)")

    # Panel B: Grouped Bar of Leak_recall across ALL THREE Audit Sets (R11.3 480pt, R11.2 320pt, R11.1 480pt)
    vshow = ["S2", "S3", "S4", "S7", "S8", "S5", "S6"]
    xb = np.arange(len(vshow))
    bw = 0.25
    for j, (amap, lbl, col) in enumerate([
        (a3, "R11.3 New 480-pt Disjoint (Leak_recall vs all sens)", "#2980b9"),
        (a2, "R11.2 Historical 320-pt (Leak_recall vs all sens)", "#16a085"),
        (a1, "R11.1 Historical 480-pt Unseg (Leak_recall vs all sens)", "#e67e22"),
    ]):
        vals = []
        for vn in vshow:
            r = amap.get(vn)
            v = _flt(r["leak_recall_all_vs_all_sens"]) * 100.0 if r else 0.0
            vals.append(0.0 if not math.isfinite(v) else v)
        ax2.bar(xb + (j - 1.0) * bw, vals, width=bw, label=lbl, color=col, edgecolor="white")
        for i, v in enumerate(vals):
            ax2.text(xb[i] + (j - 1.0) * bw, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(vshow, fontsize=9.0)
    ax2.set_ylabel("Weighted Leak_recall (% of All Sensitive Pixels Opened)")
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.25, 14.0))
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.set_title("B. Cross-Audit Stability: Leak_recall Across R11.3, R11.2 & R11.1")

    fig.suptitle("Figure 3 — Safety vs Coverage Pareto & Cross-Audit Stability (Agent Qualitative Annotations)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig04_backbone_prep_and_cm(
    abl_d: list[dict[str, str]],
    abl_c: list[dict[str, str]],
    aud3: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 4: Ablation D 2x2 Preprocessing Factorial (Model x Input) + Ablation C True Coverage-Matched."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8), dpi=160)
    a3 = {r["variant"]: r for r in aud3 if r["scope"] == "All"}

    # Panel A: 2x2 Factorial on H1 base
    by_p = defaultdict(list)
    for r in abl_d:
        by_p[r["prep_id"]].append(r)
    pids = ["M2F_384sq", "M2F_640ap", "OF_384sq", "OF_640ap"]
    plbls = ["M2F-ADE\n384×384 (Official)", "M2F-ADE\n640×1484 (Matched)", "OneF-ADE\n384×384 (Matched)", "OneF-ADE\n640×1484 (Official)"]
    x = np.arange(len(pids))
    c_pre = [float(np.mean([_flt(r["C_pre_frac"]) * 100.0 for r in by_p[p]])) for p in pids]
    c_post = [float(np.mean([_flt(r["C_post_B3_frac"]) * 100.0 for r in by_p[p]])) for p in pids]
    mgrd = [float(np.mean([_flt(r["M_guard_total_frac"]) * 100.0 for r in by_p[p]])) for p in pids]
    w = 0.34
    ax1.bar(x - w / 2, c_pre, w, label="Pre-XAI Coverage (%)", color="#f5b041", edgecolor="white")
    ax1.bar(x + w / 2, c_post, w, label="Post-XAI B3 Coverage (%)", color="#2980b9", edgecolor="white")
    for i, (cp, cb, mg, pid) in enumerate(zip(c_pre, c_post, mgrd, pids)):
        ar = a3.get(f"D_{pid}", {})
        lp = _flt(ar.get("leak_precision_all", "nan")) * 100.0
        lp_s = f"{lp:.1f}%" if math.isfinite(lp) else "NA"
        ax1.text(i, max(cp, cb) + 1.0, f"B3={cb:.1f}%\nGuard={mg:.2f}%\nLeakP={lp_s}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plbls, fontsize=8.3)
    ax1.set_ylabel("Macro Mean Share of Non-UI Area (%)")
    ax1.set_ylim(0, max(c_pre + [65.0]) + 16)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.1)
    ax1.set_title("A. Ablation D: 2×2 Backbone × Preprocessing Factorial (H1 Base)")

    # Panel B: Ablation C True Post-CC Coverage-Matched (S3 vs S4 & S5 vs S6)
    by_cm = defaultdict(list)
    for r in abl_c:
        by_cm[(r["pair_name"], r["backbone_variant"])].append(r)
    cm_keys = [
        ("S3_vs_S4_noH2", "S3", "CM_S3_vs_S4_noH2_S3", "No-H2 Match\nM2F (S3)"),
        ("S3_vs_S4_noH2", "S4", "CM_S3_vs_S4_noH2_S4", "No-H2 Match\nOneF (S4)"),
        ("S5_vs_S6_withH2", "S5", "CM_S5_vs_S6_withH2_S5", "With-H2 Match\nM2F (S5)"),
        ("S5_vs_S6_withH2", "S6", "CM_S5_vs_S6_withH2_S6", "With-H2 Match\nOneF (S6)"),
    ]
    xc = np.arange(len(cm_keys))
    cm_pre, cm_post, cm_lpr = [], [], []
    for pn, bv, akey, _ in cm_keys:
        sub = by_cm[(pn, bv)]
        cm_pre.append(float(np.mean([_flt(r["C_pre_frac"]) * 100.0 for r in sub])))
        cm_post.append(float(np.mean([_flt(r["C_post_B3_frac"]) * 100.0 for r in sub])))
        ar = a3.get(akey, {})
        lp = _flt(ar.get("leak_precision_all", "nan")) * 100.0
        cm_lpr.append(lp if math.isfinite(lp) else 0.0)
    ax2.bar(xc - w / 2, cm_pre, w, label="Matched Pre-XAI (%)", color="#82e0aa", edgecolor="white")
    ax2.bar(xc + w / 2, cm_post, w, label="Matched Post-XAI B3 (%)", color="#1e8449", edgecolor="white")
    for i, ((pn, bv, akey, _), cp, cb, lp) in enumerate(zip(cm_keys, cm_pre, cm_post, cm_lpr)):
        sub = by_cm[(pn, bv)]
        m_res = float(np.mean([abs(_flt(r["residual_mismatch_rel"])) * 100.0 for r in sub]))
        ax2.text(i, max(cp, cb) + 1.0, f"B3={cb:.1f}%\nLeakP={lp:.1f}%\n|res|={m_res:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([k[3] for k in cm_keys], fontsize=8.3)
    ax2.set_ylabel("Macro Mean Coverage at Attainable Matched Budget (%)")
    ax2.set_ylim(0, max(cm_pre + [65.0]) + 16)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.1)
    ax2.set_title("B. Ablation C: True Attainable Post-CC Coverage-Matched Control")

    fig.suptitle("Figure 4 — Disentangling Backbone vs Preprocessing (2×2) & True Coverage-Matched Comparison", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig05_decoupled_tau(abl_b: list[dict[str, str]], aud3: list[dict[str, str]], out_path: Path) -> None:
    """Figure 5: Ablation B OFAT Decoupled tau_add vs tau_guard Sensitivity on S3 (M2F) & S4 (OneFormer)."""
    by_bt = defaultdict(list)
    for r in abl_b:
        by_bt[(r["base_variant"], r["ofat_tag"])].append(r)
    a3 = {r["variant"]: r for r in aud3 if r["scope"] == "All"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=160)
    taus = [0.50, 0.70, 0.90]
    add_tags = ["tau_add_50", "baseline_70_70", "tau_add_90"]
    grd_tags = ["tau_guard_50", "baseline_70_70", "tau_guard_90"]

    for bv, col, mk in [("S3", "#e67e22", "s"), ("S4", "#e74c3c", "D")]:
        c_add = [float(np.mean([_flt(r["C_post_B3_frac"]) * 100.0 for r in by_bt[(bv, t)]])) for t in add_tags]
        m_add = [float(np.mean([_flt(r["M_add_gross_frac"]) * 100.0 for r in by_bt[(bv, t)]])) for t in add_tags]
        ax1.plot(taus, c_add, f"{mk}-", color=col, lw=2.2, ms=7, label=f"{bv} Post-XAI C_post (tau_guard=0.70)")
        ax1.plot(taus, m_add, f"{mk}--", color=col, lw=1.4, alpha=0.65, label=f"{bv} Gross M_add")
        for t, yv in zip(taus, c_add):
            dy = 1.4 if bv == "S3" else -2.8
            ax1.text(t, yv + dy, f"{bv}:{yv:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=col)

        mg_g = [float(np.mean([_flt(r["M_guard_total_frac"]) * 100.0 for r in by_bt[(bv, t)]])) for t in grd_tags]
        lp_g = []
        for t in grd_tags:
            ar = a3.get(f"{bv}_{t}", {})
            v = _flt(ar.get("leak_precision_all", "nan")) * 100.0
            lp_g.append(v if math.isfinite(v) else 0.0)
        ax2.plot(taus, mg_g, f"{mk}-", color=col, lw=2.2, ms=7, label=f"{bv} M_guard % Non-UI (tau_add=0.70)")
        for t, yv, lv in zip(taus, mg_g, lp_g):
            dy = 0.14 if bv == "S3" else -0.22
            ax2.text(t, yv + dy, f"{yv:.2f}%\n(LeakP {lv:.1f}%)", ha="center", fontsize=7.4, fontweight="bold", color=col)

    ax1.axvline(0.70, color="#333", ls=":", lw=1.1)
    ax1.set_xticks(taus); ax1.set_xlim(0.45, 0.95); ax1.set_ylim(5, 67)
    ax1.set_xlabel("tau_add (tau_guard fixed at 0.70)")
    ax1.set_ylabel("Macro Mean Share of Non-UI Area (%)")
    ax1.grid(alpha=0.25); ax1.legend(loc="center left", fontsize=7.8)
    ax1.set_title("A. Sweep tau_add (Fixed tau_guard = 0.70)")

    ax2.axvline(0.70, color="#333", ls=":", lw=1.1)
    ax2.set_xticks(taus); ax2.set_xlim(0.45, 0.95); ax2.set_ylim(0.0, max(ax2.get_ylim()[1] + 0.65, 2.8))
    ax2.set_xlabel("tau_guard (tau_add fixed at 0.70)")
    ax2.set_ylabel("Macro Mean M_guard Protection Area (% Non-UI)")
    ax2.grid(alpha=0.25); ax2.legend(loc="upper right", fontsize=8.0)
    ax2.set_title("B. Sweep tau_guard (Fixed tau_add = 0.70) & Leak_precision")

    fig.suptitle("Figure 5 — Ablation B: Decoupled Confidence Threshold Sensitivity (OFAT on S3 & S4)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig06_missing_ev_and_guard(
    abl_a: list[dict[str, str]],
    abl_e: list[dict[str, str]],
    aud3: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 6: Ablation A Conservative Missing-Evidence Policy + Ablation E Diagnostic General Guard."""
    a3 = {r["variant"]: r for r in aud3 if r["scope"] == "All"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8), dpi=160)

    # Panel A: Ablation A coverage cost vs leak reduction across S3..S8
    vs_a = ["S3", "S4", "S7", "S8", "S5", "S6"]
    by_a = defaultdict(list)
    for r in abl_a:
        by_a[r["variant"]].append(r)
    x = np.arange(len(vs_a))
    cov_loss = [-float(np.mean([_flt(r["delta_C_post_B3_frac"]) * 100.0 for r in by_a[v]])) for v in vs_a]
    n_reg = [float(np.mean([int(r["n_locked_dense_regions"]) for r in by_a[v]])) for v in vs_a]
    lp_orig = [_flt(a3.get(v, {}).get("leak_precision_all", "nan")) * 100.0 for v in vs_a]
    lp_cons = [_flt(a3.get(f"{v}_cons", {}).get("leak_precision_all", "nan")) * 100.0 for v in vs_a]

    w = 0.35
    ax1.bar(x - w / 2, [v if math.isfinite(v) else 0.0 for v in lp_orig], w, label="Original Stage 2 (too_small -> L)", color="#e67e22", edgecolor="white")
    ax1.bar(x + w / 2, [v if math.isfinite(v) else 0.0 for v in lp_cons], w, label="Conservative Policy (missing u -> K)", color="#27ae60", edgecolor="white")
    for i, (cl, nr) in enumerate(zip(cov_loss, n_reg)):
        ym = max(lp_orig[i] if math.isfinite(lp_orig[i]) else 0.0, lp_cons[i] if math.isfinite(lp_cons[i]) else 0.0)
        ax1.text(i, ym + 0.35, f"ΔCov=-{cl:.2f}pp\n({nr:.1f} reg/img)", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(vs_a, fontsize=9.0)
    ax1.set_ylabel("R11.3 480-pt Leak_precision (%)")
    ax1.set_ylim(0, max(ax1.get_ylim()[1] * 1.35, 8.0))
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper right", fontsize=8.0)
    ax1.set_title("A. Ablation A: Conservative Missing-Evidence Policy (S3–S8)")

    # Panel B: Ablation E Diagnostic General Guard G_diag on S3, S4, S7, S8
    vs_e = ["S3", "S4", "S7", "S8"]
    by_e = defaultdict(list)
    for r in abl_e:
        by_e[r["base_variant"]].append(r)
    xe = np.arange(len(vs_e))
    cov_b = [float(np.mean([_flt(r["base_C_post_B3_frac"]) * 100.0 for r in by_e[v]])) for v in vs_e]
    cov_g = [float(np.mean([_flt(r["gdiag_C_post_B3_frac"]) * 100.0 for r in by_e[v]])) for v in vs_e]
    ax2.bar(xe - w / 2, cov_b, w, label="Base Variant Post-XAI (%)", color="#3498db", edgecolor="white")
    ax2.bar(xe + w / 2, cov_g, w, label="+ G_diag (tau_guard=0.50 + Cons + Paint/Nav)", color="#1e8449", edgecolor="white")
    for i, v in enumerate(vs_e):
        lp0 = _flt(a3.get(v, {}).get("leak_precision_all", "nan")) * 100.0
        lp1 = _flt(a3.get(f"{v}_Gdiag", {}).get("leak_precision_all", "nan")) * 100.0
        nr0 = int(a3.get(v, {}).get("n_sens_leak_R", 0))
        nr1 = int(a3.get(f"{v}_Gdiag", {}).get("n_sens_leak_R", 0))
        ax2.text(i, max(cov_b[i], cov_g[i]) + 1.0,
                 f"ΔCov={cov_g[i]-cov_b[i]:+.2f}pp\nLeakP:{lp0:.1f}%→{lp1:.1f}%\nR-leaks:{nr0}→{nr1}",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(xe); ax2.set_xticklabels(vs_e, fontsize=9.2)
    ax2.set_ylabel("Macro Mean Post-XAI B3 Coverage (%)")
    ax2.set_ylim(0, max(cov_b + [60.0]) + 16)
    ax2.grid(axis="y", alpha=0.25); ax2.legend(loc="lower right", fontsize=8.0)
    ax2.set_title("B. Ablation E: General-Rule Protection Guard G_diag (Diagnostic)")

    fig.suptitle("Figure 6 — Missing-Evidence Safety (Ablation A) & General-Rule Protection Guard (Ablation E)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig07_xai_rejection_and_crn(
    reg_rows: list[dict[str, str]],
    crn_rows: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 7: Stage 2 XAI Rejection Rate on Dense M_add by Semantic Class + CRN vs Parity Seed Sensitivity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.6), dpi=160)

    classes = ["building", "tree", "vegetation", "road", "sidewalk", "sky"]
    x = np.arange(len(classes))
    w = 0.35
    for j, (vn, col) in enumerate([("S3", "#e67e22"), ("S4", "#e74c3c")]):
        rej_rates = []
        tot_areas = []
        for cls in classes:
            sub = [r for r in reg_rows if r["variant"] == vn and r["is_dense_added"] == "True" and r["semantic_label"] == cls and r["too_small"] != "True"]
            a_tot = sum(_flt(r["area_fraction"]) for r in sub)
            a_rej = sum(_flt(r["area_fraction"]) for r in sub if r["perm_b3"] == "keep")
            rej_rates.append((a_rej / a_tot * 100.0) if a_tot > 0 else 0.0)
            tot_areas.append(a_tot / 40.0 * 100.0)
        ax1.bar(x + (j - 0.5) * w, rej_rates, w, label=f"{vn} Valid-u Dense M_add XAI Rejection (%)", color=col, edgecolor="white")
        for i, rr in enumerate(rej_rates):
            ax1.text(x[i] + (j - 0.5) * w, rr + 0.8, f"{rr:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(classes, fontsize=9.0)
    ax1.set_ylabel("Pixel-Area Share Rejected by Stage 2 B3 (u > 1, %)")
    ax1.set_ylim(0, max(ax1.get_ylim()[1] * 1.25, 45.0))
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper right", fontsize=8.0)
    ax1.set_title("A. Stage 2 B3 XAI Rejection Rate on Dense M_add by Semantic Class")

    # Panel B: CRN vs R11.2 Parity per-slot ΔC_post_B3 distribution on S5 & S6
    for vn, col, xo in [("S5", "#d35400", 0), ("S6", "#c0392b", 1)]:
        sub = [r for r in crn_rows if r["variant"] == vn]
        ds = np.array([_flt(r["delta_C_post_B3_frac"]) * 100.0 for r in sub])
        flips = sum(int(r["n_region_perm_flips"]) for r in sub)
        nz = int(np.count_nonzero(np.abs(ds) > 1e-4))
        ax2.boxplot([ds], positions=[xo], widths=0.35, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.55), medianprops=dict(color="#111", lw=1.8))
        ax2.scatter(np.full_like(ds, xo) + np.linspace(-0.1, 0.1, len(ds)), ds, s=22, color=col, alpha=0.8)
        ax2.text(xo, max(float(ds.max()), 0.5) + 0.4,
                 f"mean Δ={ds.mean():+.3f}pp\nSD={ds.std():.2f}pp\n{nz}/40 slots changed\n({flips} reg flips)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.axhline(0.0, color="#222", ls="--", lw=1.0)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["S5 (M2F-ADE)\nCRN − R11.2 Parity", "S6 (OneF-ADE)\nCRN − R11.2 Parity"], fontsize=9.0)
    ax2.set_ylabel("Per-Slot Δ C_post_B3 (CRN − Parity, pp)")
    ax2.set_ylim(-12.5, 24.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Common Random Numbers (CRN) vs R11.2 Variant-ID Seed Sensitivity")

    fig.suptitle("Figure 7 — Stage 2 XAI Rejection by Class & Area-Control Seed Sensitivity (CRN vs Parity)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig08_per_condition(sum_idx: dict, out_path: Path) -> None:
    """Figure 8: Per-Condition (A/B/C/D) Post-XAI Coverage & Shadow-Edge Editable Coverage Across S0-S8."""
    conds = ["A", "B", "C", "D"]
    vshow = ["S0", "S1", "S3", "S4", "S7", "S8", "S5", "S6"]
    xc = np.arange(len(conds))
    bw = 0.095
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=160)
    for ax, mc, ttl, ylab in [
        (ax1, "C_post_B3_frac", "A. Post-XAI B3 Editable Coverage by Condition (A/B/C/D)", "Pooled Post-XAI B3 Coverage (% Non-UI)"),
        (ax2, "shadow_edge_editable_frac", "B. Shadow-Edge Proxy Editable Coverage by Condition", "Macro Mean Shadow-Edge Editable (%)"),
    ]:
        for j, vn in enumerate(vshow):
            key_t = "pooled" if mc == "C_post_B3_frac" else "macro_mean"
            vals = [_flt(sum_idx[(c, vn, mc)][key_t]) * 100.0 if (c, vn, mc) in sum_idx else 0.0 for c in conds]
            ax.bar(xc + (j - 3.5) * bw, vals, width=bw, label=vn, color=S_COLORS[vn], edgecolor="white", linewidth=0.35)
        ax.set_xticks(xc)
        ax.set_xticklabels(["Cond A\n(Overcast)", "Cond B\n(Light Rain)", "Cond C\n(Twilight)", "Cond D\n(Night)"], fontsize=9.0)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 75 if mc == "C_post_B3_frac" else 60)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", ncol=4, fontsize=7.6)
        ax.set_title(ttl)

    fig.suptitle("Figure 8 — Condition-Level Breakdown (A/B/C/D): Editable Coverage & Shadow Relighting Reach", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig09_compute_cost(repro: dict[str, Any], sum_idx: dict, out_path: Path) -> None:
    """Figure 9: Marginal MIG-18GB Compute Cost & 1,323-Source Train-Pool Projection."""
    clog = {c.get("prep_id", c.get("variant")): c for c in repro.get("compute_log", [])}
    sc_log = clog.get("Stage2_StreetCLIP_P2_CRN_plus_Parity", {})
    sc_tel = sc_log.get("per_variant_telemetry", {})
    sc_spf = float(sc_log.get("streetclip_infer_s", 0.0)) / max(int(sc_log.get("streetclip_total_forwards", 1)), 1)
    n_slots = max(int(repro.get("n_slots", 40)), 1)

    # Compute standalone marginal time/image for S1, S2, S3, S4, S7, S8, S5, S6
    m2f_s = float(clog.get("M2F_384sq", {}).get("wall_s", 25.0)) / max(int(clog.get("M2F_384sq", {}).get("inferences", 40)), 1)
    of_s = float(clog.get("OF_640ap", {}).get("wall_s", 52.0)) / max(int(clog.get("OF_640ap", {}).get("inferences", 40)), 1)
    m2f_v = float(clog.get("M2F_384sq", {}).get("peak_vram_gb", 5.85))
    of_v = float(clog.get("OF_640ap", {}).get("peak_vram_gb", 6.50))

    # Approximate standalone Stage 2 new regions/image using n_dense_valid_u * 9 + n_dense_missing_u!
    vs = ["S1", "S2", "S3", "S4", "S7", "S8", "S5", "S6"]
    s0_cov = _flt(sum_idx[("All", "S0", "C_post_B3_frac")]["pooled"]) * 100.0
    s1_t, s2_t, gains, vrams = [], [], [], []
    for vn in vs:
        gains.append(_flt(sum_idx[("All", vn, "C_post_B3_frac")]["pooled"]) * 100.0 - s0_cov)
        if vn in ("S1", "S2"):
            s1_t.append(0.02); vrams.append(0.0)
            fw = int(sc_tel.get(vn, {}).get("streetclip_new_forwards", 0)) / n_slots
            s2_t.append(fw * sc_spf)
        else:
            is_of = vn in ("S4", "S6", "S8")
            s1_t.append(of_s if is_of else m2f_s)
            vrams.append(of_v if is_of else m2f_v)
            # Standalone extra Stage 2 forwards = 9 * mean(n_dense_valid_u) + mean(n_dense_missing_u) + H1/H2 delta
            nv = _flt(sum_idx[("All", vn, "n_dense_valid_u")]["macro_mean"])
            nm = _flt(sum_idx[("All", vn, "n_dense_missing_u")]["macro_mean"])
            s2_t.append((9.0 * nv + 1.0 * nm) * sc_spf)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=160)
    x = np.arange(len(vs))
    ax1.bar(x, s1_t, width=0.55, label="Marginal Stage 1 Dense GPU Time / Image (s)", color="#2980b9", edgecolor="white")
    ax1.bar(x, s2_t, bottom=s1_t, width=0.55, label="Standalone Extra Stage 2 StreetCLIP P2 Time / Image (s)", color="#e67e22", edgecolor="white")
    for i, (a, b, vr) in enumerate(zip(s1_t, s2_t, vrams)):
        tot = a + b
        ax1.text(i, tot + 0.12, f"{tot:.2f}s\n({vr:.1f}GB)" if vr > 0 else f"{tot:.2f}s\n(CPU)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(vs, fontsize=9.0)
    ax1.set_ylabel("Standalone Marginal MIG-18GB Time / Image (s)")
    ax1.set_ylim(0, max([a + b for a, b in zip(s1_t, s2_t)]) + 2.2)
    ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper left", fontsize=8.0)
    ax1.set_title("A. Standalone Marginal GPU Time & Peak VRAM per Image")

    hrs_pool = [(a + b) * 1323.0 / 3600.0 for a, b in zip(s1_t, s2_t)]
    offs = {
        "S1": (8, 4), "S2": (8, 6), "S3": (-128, -22), "S4": (18, -22),
        "S7": (-128, 2), "S8": (18, -2), "S5": (-128, 24), "S6": (18, 18),
    }
    for vn, hp, g in zip(vs, hrs_pool, gains):
        ax2.scatter(hp, g, s=135, color=S_COLORS[vn], edgecolors="#111", lw=1.1, zorder=4)
        ax2.annotate(
            f"{vn} ({hp:.2f}h, {g:+.1f}pp)", xy=(hp, g), xytext=offs.get(vn, (6, 4)), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color=S_COLORS[vn],
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.7) if vn in ("S3","S4","S5","S6","S7","S8") else None,
        )
    ax2.set_xlabel("Projected Marginal MIG-18GB Cost for 1,323 Train-Pool Sources (GPU-hours)")
    ax2.set_ylabel("Pooled Net Post-XAI B3 Coverage Gain vs S0 (pp)")
    ax2.set_xlim(-0.15, max(hrs_pool) + 1.15)
    ax2.set_ylim(0, max(gains) + 3.6)
    ax2.grid(alpha=0.25)
    ax2.set_title("B. Official Train-Pool (1,323 Sources) Marginal Cost vs Coverage Gain")

    fig.suptitle("Figure 9 — Standalone Marginal MIG-18GB Compute Cost & Train-Pool Projection", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 40 Diagnostic Boards (2x5 Layout: Orig X + S0..S8) & Highlights
# ---------------------------------------------------------------------------


def build_boards_and_highlights(report_dir: Path, per_slot: list[dict[str, str]], repro: dict[str, Any]) -> None:
    viz_dir = report_dir / "viz"
    boards_dir = report_dir / "boards"
    hl_dir = report_dir / "highlights"
    boards_dir.mkdir(parents=True, exist_ok=True)
    hl_dir.mkdir(parents=True, exist_ok=True)

    by_sv = {(r["sample_id"], r["variant"]): r for r in per_slot}
    slot_meta = repro.get("slot_meta", {})
    sids = sorted(slot_meta.keys())

    tw, th = 420, 181  # exact aspect 1536:662
    hdr, pad = 20, 4
    cols, rows = 5, 2
    bw = cols * tw + (cols + 1) * pad
    bh = rows * (th + hdr) + (rows + 1) * pad + 26

    for sid in sids:
        sdir = viz_dir / sid
        if not sdir.is_dir():
            continue
        meta = slot_meta[sid]
        canvas = Image.new("RGB", (bw, bh), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        vals = {v: _flt(by_sv.get((sid, v), {}).get("C_post_B3_frac", 0)) * 100.0 for v in S_ORDER}
        title = (
            f"{sid} ({meta['condition']}, {meta['group']}, {meta['country']})  |  Post-XAI B3: "
            f"S0={vals['S0']:.1f}%  S1={vals['S1']:.1f}%  S2={vals['S2']:.1f}%  "
            f"S3={vals['S3']:.1f}%  S4={vals['S4']:.1f}%  S7={vals['S7']:.1f}%  S8={vals['S8']:.1f}%  "
            f"S5={vals['S5']:.1f}%  S6={vals['S6']:.1f}%"
        )
        draw.rectangle([0, 0, bw, 24], fill=(22, 30, 46))
        draw.text((8, 6), title, fill=(238, 244, 255))

        panels = [
            ("1. Original X", "orig_X.jpg"),
            (f"2. S0 Baseline ({vals['S0']:.1f}%)", "s0_klr.jpg"),
            (f"3. S1 H1-Taxon ({vals['S1']:.1f}%)", "s1_klr.jpg"),
            (f"4. S2 H1+H2a+b ({vals['S2']:.1f}%)", "s2_klr.jpg"),
            ("5. S3 vs S4 Disagree (Org=M2F, Cyn=OF)", "s3_vs_s4_disagree.jpg"),
            (f"6. S3 H1+M2F ({vals['S3']:.1f}%)", "s3_klr.jpg"),
            (f"7. S4 H1+OneF ({vals['S4']:.1f}%)", "s4_klr.jpg"),
            (f"8. S7 H1+H2a+M2F ({vals['S7']:.1f}%)", "s7_klr.jpg"),
            (f"9. S8 H1+H2a+OneF ({vals['S8']:.1f}%)", "s8_klr.jpg"),
            (f"10. S6 H1+H2+OneF ({vals['S6']:.1f}%)", "s6_klr.jpg"),
        ]
        for idx, (lbl, fn) in enumerate(panels):
            rr, cc = divmod(idx, cols)
            x0 = pad + cc * (tw + pad)
            y0 = 26 + pad + rr * (th + hdr + pad)
            draw.rectangle([x0, y0, x0 + tw, y0 + hdr], fill=(28, 36, 52))
            draw.text((x0 + 5, y0 + 4), lbl, fill=(230, 236, 246))
            p_im = sdir / fn
            if p_im.is_file():
                im = Image.open(p_im).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
                canvas.paste(im, (x0, y0 + hdr))
        canvas.save(boards_dir / f"{sid}_board.jpg", format="JPEG", quality=84, optimize=True)

        if meta.get("is_diagnostic"):
            if (sdir / "crop_1to1.jpg").is_file():
                shutil.copy2(sdir / "crop_1to1.jpg", hl_dir / f"{sid}_crop_1to1.jpg")
            shutil.copy2(boards_dir / f"{sid}_board.jpg", hl_dir / f"{sid}_board.jpg")


# ---------------------------------------------------------------------------
# Interactive S0-S8 HTML Gallery (Slider + Native 1:1 Zoom + Blind Review)
# ---------------------------------------------------------------------------


def build_interactive_html(report_dir: Path, per_slot: list[dict[str, str]], repro: dict[str, Any]) -> None:
    slot_meta = repro.get("slot_meta", {})
    by_s: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in per_slot:
        by_s[r["sample_id"]][r["variant"]] = {
            "c_pre": round(_flt(r["C_pre_frac"]) * 100.0, 2),
            "c_b3": round(_flt(r["C_post_B3_frac"]) * 100.0, 2),
            "l": round(_flt(r["L_frac"]) * 100.0, 2),
            "r": round(_flt(r["R_frac"]) * 100.0, 2),
            "unseg": round(_flt(r["K_unseg_frac"]) * 100.0, 2),
            "m_add": round(_flt(r["M_add_gross_frac"]) * 100.0, 2),
            "m_grd": round(_flt(r["M_guard_total_frac"]) * 100.0, 2),
            "xret": None if not math.isfinite(_flt(r["XAI_retention_M_add"])) else round(_flt(r["XAI_retention_M_add"]) * 100.0, 1),
            "sh": None if not math.isfinite(_flt(r["shadow_edge_editable_frac"])) else round(_flt(r["shadow_edge_editable_frac"]) * 100.0, 1),
            "t1_cc": int(r["t1_marking_cc_count"]),
        }

    slots_payload = [
        {
            "sid": sid, "cond": m["condition"], "group": m["group"], "country": m["country"],
            "diag": bool(m.get("is_diagnostic")), "metrics": by_s.get(sid, {}),
        }
        for sid, m in sorted(slot_meta.items())
    ]

    overlays = [
        ("orig_X.jpg", "Original X (1536×662)"),
        ("s0_klr.jpg", "S0 Baseline H0_Guard K/L/R"),
        ("s1_klr.jpg", "S1 H1 Compound-Label K/L/R"),
        ("s2_klr.jpg", "S2 H1+H2a+H2b K/L/R"),
        ("s3_klr.jpg", "S3 H1+M2F-ADE (No H2) K/L/R"),
        ("s4_klr.jpg", "S4 H1+OneF-ADE (No H2) K/L/R"),
        ("s7_klr.jpg", "S7 H1+H2a+M2F-ADE K/L/R"),
        ("s8_klr.jpg", "S8 H1+H2a+OneF-ADE K/L/R"),
        ("s5_klr.jpg", "S5 H1+H2a+H2b+M2F-ADE K/L/R"),
        ("s6_klr.jpg", "S6 H1+H2a+H2b+OneF-ADE K/L/R"),
        ("s3_delta.jpg", "S3 Delta (Open / XAI-Rej / Guard)"),
        ("s4_delta.jpg", "S4 Delta (Open / XAI-Rej / Guard)"),
        ("s7_delta.jpg", "S7 Delta (Open / XAI-Rej / Guard)"),
        ("s8_delta.jpg", "S8 Delta (Open / XAI-Rej / Guard)"),
        ("s3_vs_s4_disagree.jpg", "S3 vs S4 Disagreement Map"),
        ("h2_marking_diag.jpg", "H2a/H2b Road-Marking Diagnostics"),
        ("d_m2f_640ap_klr.jpg", "Ablation D: M2F-ADE @ 640×1484"),
        ("d_of_384sq_klr.jpg", "Ablation D: OneF-ADE @ 384×384"),
        ("s4_gdiag_klr.jpg", "Ablation E: S4 + G_diag Safe Guard"),
        ("crop_1to1.jpg", "Native 1:1 Focus Strip (Orig | S3 | S4)"),
    ]

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GeoCERA Phase 5 Round 11.3 — Interactive S0–S8 Safety &amp; Attribution Gallery</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mut:#8b949e; --acc:#58a6ff; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--tx); }}
  header {{ padding:14px 20px; border-bottom:1px solid var(--bd); background:#11161f; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }}
  header h1 {{ margin:0; font-size:17px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:12px 20px; background:var(--card); border-bottom:1px solid var(--bd); }}
  select, button, input[type=range] {{ background:#0d1117; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:6px 10px; font-size:13px; }}
  button {{ cursor:pointer; }} button.active {{ background:#1f6feb; border-color:#58a6ff; }}
  .main {{ padding:16px 20px; max-width:1620px; margin:0 auto; }}
  .viewer-wrap {{ position:relative; overflow:auto; border:1px solid var(--bd); border-radius:8px; background:#05070a; max-height:76vh; }}
  .slider-stage {{ position:relative; display:inline-block; user-select:none; }}
  .slider-stage img {{ display:block; max-width:100%; height:auto; }}
  .slider-stage.zoom1to1 img {{ max-width:none; width:1536px; height:662px; }}
  .top-layer {{ position:absolute; top:0; left:0; bottom:0; overflow:hidden; border-right:2px solid #58a6ff; pointer-events:none; }}
  .top-layer img {{ max-width:none; }}
  table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:12.5px; background:var(--card); border-radius:8px; overflow:hidden; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--bd); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#1c2330; color:#c9d1d9; }}
  .legend {{ margin-top:10px; font-size:12px; color:var(--mut); line-height:1.5; }}
  .quick-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .links-bar {{ margin-left:auto; display:flex; gap:12px; font-size:13px; }}
  .links-bar a {{ color:#58a6ff; text-decoration:none; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 11.3 — S0–S8 Hybrid Segmentation Safety &amp; Component Attribution Gallery (40 Locked B3 Slots)</h1>
  <span style="font-size:12px;color:#8b949e;">S0–S8 CRN | Ablations A–E | 480-pt Disjoint Blinded Audit</span>
</header>

<div class="controls">
  <label>Filter:
    <select id="flt">
      <option value="ALL">All 40 Slots</option>
      <option value="DIAG">12 Diagnostic Slots</option>
      <option value="A">Cond A (Overcast)</option>
      <option value="B">Cond B (Light Rain)</option>
      <option value="C">Cond C (Twilight)</option>
      <option value="D">Cond D (Night)</option>
      <option value="Tail">Tail</option>
      <option value="Medium">Medium</option>
    </select>
  </label>
  <button id="prevBtn">&larr; Prev</button>
  <select id="slotSel"></select>
  <button id="nextBtn">Next &rarr;</button>
  <label>Left: <select id="leftSel"></select></label>
  <label>Right: <select id="rightSel"></select></label>
  <label>Split: <input id="splitRng" type="range" min="0" max="100" value="50" style="width:120px;padding:0;" /></label>
  <button id="zoomBtn">1:1 Native (1536×662)</button>
  <div class="links-bar">
    <a id="boardLink" href="#" target="_blank">2×5 Board</a>
    <a id="blindLink" href="#" target="_blank">12-pt Blinded Sheet</a>
  </div>
</div>

<div class="main">
  <div class="quick-bar">
    <button onclick="setPair('s0_klr.jpg','s4_klr.jpg')">S0 vs S4 (H1+OneF)</button>
    <button onclick="setPair('s3_klr.jpg','s4_klr.jpg')">S3 (M2F) vs S4 (OneF)</button>
    <button onclick="setPair('s3_klr.jpg','s7_klr.jpg')">H2a Effect: S3 vs S7</button>
    <button onclick="setPair('s7_klr.jpg','s5_klr.jpg')">H2b Effect: S7 vs S5</button>
    <button onclick="setPair('s4_klr.jpg','s8_klr.jpg')">H2a Effect: S4 vs S8</button>
    <button onclick="setPair('s8_klr.jpg','s6_klr.jpg')">H2b Effect: S8 vs S6</button>
    <button onclick="setPair('s3_klr.jpg','d_m2f_640ap_klr.jpg')">Abl D: M2F 384 vs 640ap</button>
    <button onclick="setPair('s4_klr.jpg','d_of_384sq_klr.jpg')">Abl D: OneF 640ap vs 384</button>
    <button onclick="setPair('s4_klr.jpg','s4_gdiag_klr.jpg')">Abl E: S4 vs S4+G_diag</button>
    <button onclick="setPair('orig_X.jpg','s3_vs_s4_disagree.jpg')">S3 vs S4 Disagreement</button>
    <button onclick="setPair('crop_1to1.jpg','crop_1to1.jpg')">1:1 Focus Strip</button>
  </div>

  <div class="viewer-wrap"><div class="slider-stage" id="stage">
    <img id="rightImg" alt="Right" />
    <div class="top-layer" id="topLayer"><img id="leftImg" alt="Left" /></div>
  </div></div>

  <div class="legend">
    <strong>Legend:</strong> K/L/R: <span style="color:#32c850">Green=R (Inpaint)</span>, <span style="color:#32a0f5">Blue=L (Light-only)</span>,
    <span style="color:#ffd228">Yellow=K_xai</span>, <span style="color:#a550dc">Purple=K_semantic</span>,
    <span style="color:#e63737">Red=K_hard protected</span>, <span style="color:#eb469b">Magenta=Unsegmented</span>, <span style="color:#888">Gray=U_guard</span>.
    | Disagreement: <span style="color:#32c86e">Green=Both Open</span>, <span style="color:#ff911e">Orange=M2F(S3) Only</span>, <span style="color:#2db9ff">Cyan=OneF(S4) Only</span>.
  </div>

  <table id="metricTbl">
    <thead><tr>
      <th>Variant</th><th>C_pre (%)</th><th>C_post B3 (%)</th><th>L (%)</th><th>R (%)</th>
      <th>K_unseg (%)</th><th>M_add (%)</th><th>XAI Ret (%)</th><th>M_guard (%)</th><th>Shadow (%)</th><th>T1 Mark CCs</th>
    </tr></thead>
    <tbody></tbody>
  </table>
</div>

<script>
const SLOTS = {json.dumps(slots_payload)};
const OVERLAYS = {json.dumps(overlays)};
let filtered = SLOTS.slice(), curIdx = 0;
const flt = document.getElementById('flt'), slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel'), rightSel = document.getElementById('rightSel');
const splitRng = document.getElementById('splitRng'), leftImg = document.getElementById('leftImg'), rightImg = document.getElementById('rightImg');
const topLayer = document.getElementById('topLayer'), stage = document.getElementById('stage'), zoomBtn = document.getElementById('zoomBtn');
const boardLink = document.getElementById('boardLink'), blindLink = document.getElementById('blindLink');
const tbody = document.querySelector('#metricTbl tbody');

for (const [fn, lbl] of OVERLAYS) {{ leftSel.add(new Option(lbl, fn)); rightSel.add(new Option(lbl, fn)); }}
leftSel.value = 's3_klr.jpg'; rightSel.value = 's4_klr.jpg';

function syncSplit() {{
  topLayer.style.width = splitRng.value + '%';
  leftImg.style.width = rightImg.clientWidth + 'px';
  leftImg.style.height = rightImg.clientHeight + 'px';
}}
function rebuildSlots() {{
  const v = flt.value;
  filtered = SLOTS.filter(s => v === 'ALL' || (v === 'DIAG' && s.diag) || s.cond === v || s.group === v);
  slotSel.innerHTML = '';
  for (const s of filtered) slotSel.add(new Option(`${{s.sid}} (${{s.cond}}, ${{s.group}}, ${{s.country}})${{s.diag ? ' ★' : ''}}`, s.sid));
  curIdx = 0; render();
}}
function fmt(x) {{ return x === null || x === undefined ? '—' : Number(x).toFixed(2); }}
function render() {{
  if (!filtered.length) return;
  const s = filtered[curIdx]; slotSel.value = s.sid;
  leftImg.src = `viz/${{s.sid}}/${{leftSel.value}}`;
  rightImg.src = `viz/${{s.sid}}/${{rightSel.value}}`;
  boardLink.href = `boards/${{s.sid}}_board.jpg`;
  blindLink.href = `blinded_audit/${{s.sid}}_blinded.jpg`;
  rightImg.onload = syncSplit; setTimeout(syncSplit, 60);
  tbody.innerHTML = '';
  for (const vn of {json.dumps(S_ORDER)}) {{
    const m = s.metrics[vn]; if (!m) continue;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><strong>${{vn}}</strong></td><td>${{fmt(m.c_pre)}}</td><td><strong>${{fmt(m.c_b3)}}</strong></td>`
      + `<td>${{fmt(m.l)}}</td><td>${{fmt(m.r)}}</td><td>${{fmt(m.unseg)}}</td><td>${{fmt(m.m_add)}}</td>`
      + `<td>${{m.xret === null ? '—' : m.xret.toFixed(1)}}</td><td>${{fmt(m.m_grd)}}</td>`
      + `<td>${{m.sh === null ? 'NA' : m.sh.toFixed(1)}}</td><td>${{m.t1_cc}}</td>`;
    tbody.appendChild(tr);
  }}
}}
window.setPair = (l, r) => {{ leftSel.value = l; rightSel.value = r; render(); }};
flt.onchange = rebuildSlots;
slotSel.onchange = () => {{ curIdx = Math.max(0, filtered.findIndex(s => s.sid === slotSel.value)); render(); }};
document.getElementById('prevBtn').onclick = () => {{ curIdx = (curIdx - 1 + filtered.length) % filtered.length; render(); }};
document.getElementById('nextBtn').onclick = () => {{ curIdx = (curIdx + 1) % filtered.length; render(); }};
leftSel.onchange = render; rightSel.onchange = render; splitRng.oninput = syncSplit; window.onresize = syncSplit;
zoomBtn.onclick = () => {{ stage.classList.toggle('zoom1to1'); zoomBtn.classList.toggle('active'); setTimeout(syncSplit, 50); }};
rebuildSlots();
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Publish Round 11.3 figures, 40 boards, highlights, and interactive HTML gallery")
    p.add_argument("--report-dir", type=Path, required=True)
    args = p.parse_args()

    rdir = args.report_dir
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    sum_rows = _read_csv(rdir / "summary-metrics.csv")
    sum_idx = {(r["scope"], r["variant"], r["metric"]): r for r in sum_rows}
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    paired = _read_csv(rdir / "paired-comparisons.csv")
    reg_rows = _read_csv(rdir / "per-region-xai.csv")
    crn_rows = _read_csv(rdir / "crn-vs-parity.csv")
    abl_a = _read_csv(rdir / "ablation-a-missing-evidence.csv")
    abl_b = _read_csv(rdir / "ablation-b-decoupled-tau.csv")
    abl_c = _read_csv(rdir / "ablation-c-coverage-matched.csv")
    abl_d = _read_csv(rdir / "ablation-d-preprocessing-2x2.csv")
    abl_e = _read_csv(rdir / "ablation-e-geographic-guard.csv")
    aud3 = _read_csv(rdir / "safety-audit-r11-3-480pt.csv")
    aud2 = _read_csv(rdir / "safety-audit-r11-2-320pt.csv")
    aud1 = _read_csv(rdir / "safety-audit-r11-1-480pt.csv")
    repro = json.loads((rdir / "reproducibility.json").read_text(encoding="utf-8"))

    make_fig01_funnel_and_lr(sum_idx, fdir / "fig01_s0_s8_coverage_funnel.png")
    make_fig02_component_attribution(paired, fdir / "fig02_h2_component_attribution.png")
    make_fig03_safety_pareto(sum_idx, aud3, aud2, aud1, fdir / "fig03_safety_coverage_pareto.png")
    make_fig04_backbone_prep_and_cm(abl_d, abl_c, aud3, fdir / "fig04_backbone_and_preprocessing_2x2.png")
    make_fig05_decoupled_tau(abl_b, aud3, fdir / "fig05_decoupled_tau_sensitivity.png")
    make_fig06_missing_ev_and_guard(abl_a, abl_e, aud3, fdir / "fig06_missing_evidence_and_guard.png")
    make_fig07_xai_rejection_and_crn(reg_rows, crn_rows, fdir / "fig07_xai_rejection_and_crn_parity.png")
    make_fig08_per_condition(sum_idx, fdir / "fig08_per_condition_lr_and_shadow.png")
    make_fig09_compute_cost(repro, sum_idx, fdir / "fig09_compute_cost_and_trainpool.png")

    build_boards_and_highlights(rdir, per_slot, repro)
    build_interactive_html(rdir, per_slot, repro)
    print("[round11.3 gallery] Published 9 figures, 40 diagnostic boards, highlights, and interactive index.html!")


if __name__ == "__main__":
    main()
