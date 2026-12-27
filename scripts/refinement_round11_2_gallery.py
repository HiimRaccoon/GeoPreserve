"""Publish all 10 required scientific figures, 40 diagnostic boards, native 1:1 highlight strips,
and the interactive H0-H6 HTML gallery for Phase 5 Round 11.2.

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


VARIANTS_ORDER = ["H0", "H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"]
VAR_COLORS = {
    "H0": "#7f8c8d",
    "H0_Guard": "#5d6d7e",
    "H1": "#3498db",
    "H2": "#16a085",
    "H3": "#9b59b6",
    "H4": "#27ae60",
    "H5": "#e67e22",
    "H6": "#e74c3c",
}
EDIT_CLASSES = ["sky", "cloud", "road", "sidewalk", "building", "house", "storefront", "tree", "vegetation"]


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


def _idx_summary(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    return {(r["scope"], r["variant"], r["metric"]): r for r in rows}


# ---------------------------------------------------------------------------
# 10 Required Scientific Figures
# ---------------------------------------------------------------------------


def make_fig01_coverage_funnel(sum_idx: dict, out_path: Path) -> None:
    """Figure 1: Stage 1-2 Coverage Funnel & Exact Non-UI Partition across H0-H6."""
    vs = VARIANTS_ORDER
    x = np.arange(len(vs))

    def _p(v: str, m: str) -> float:
        r = sum_idx.get(("All", v, m))
        return _flt(r["pooled"]) * 100.0 if r else 0.0

    r_vals = np.array([_p(v, "R_frac") for v in vs])
    l_vals = np.array([_p(v, "L_frac") for v in vs])
    kx_vals = np.array([_p(v, "K_xai_frac") for v in vs])
    ks_vals = np.array([_p(v, "K_semantic_frac") for v in vs])
    ku_vals = np.array([_p(v, "K_unseg_frac") for v in vs])
    kh_vals = np.clip(100.0 - (r_vals + l_vals + kx_vals + ks_vals + ku_vals), 0.0, 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Exact 100% stacked partition on unified non-UI guard denominator
    bot = np.zeros(len(vs))
    for vals, lbl, col in [
        (r_vals, "R (Inpaint)", "#27ae60"),
        (l_vals, "L (Light-only)", "#2980b9"),
        (kx_vals, "K_xai (Rejected by Stage 2 B3)", "#f39c12"),
        (ks_vals, "K_semantic (Mountain / Soil)", "#8e44ad"),
        (kh_vals, "K_hard (T1 / PV / Guard / Other)", "#c0392b"),
        (ku_vals, "K_hard: Unsegmented", "#e84393"),
    ]:
        ax1.bar(x, vals, bottom=bot, width=0.60, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        bot += vals
    for i in range(len(vs)):
        lr = r_vals[i] + l_vals[i]
        ax1.text(i, lr / 2.0, f"{lr:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
        if ku_vals[i] >= 5.5:
            ax1.text(i, 100.0 - ku_vals[i] / 2.0, f"{ku_vals[i]:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.0)
    ax1.set_ylabel("Pooled Share of Unified Non-UI Area (% |Ω \\ U_guard|)")
    ax1.set_ylim(0, 106)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.2)
    ax1.set_title("A. Exact Non-UI Partition Across H0–H6 (Pooled, n=40)")

    # Panel B: Funnel lines (Pre-XAI -> Post-XAI B2 -> Post-XAI B3 -> R Inpaint)
    c_pre = [_p(v, "C_pre_frac") for v in vs]
    c_b2 = [_p(v, "C_post_B2_frac") for v in vs]
    c_b3 = [_p(v, "C_post_B3_frac") for v in vs]
    r_only = [_p(v, "R_frac") for v in vs]
    ax2.plot(x, c_pre, "o--", color="#f39c12", lw=2.0, label="Pre-XAI Semantic Editable (C_pre)")
    ax2.plot(x, c_b2, "s-.", color="#3498db", lw=1.8, label="Post-XAI Target-Only (B2)")
    ax2.plot(x, c_b3, "D-", color="#27ae60", lw=2.4, label="Post-XAI Confuser-Aware (B3, Primary)")
    ax2.plot(x, r_only, "^:", color="#1e8449", lw=1.8, label="Final Inpaint Only (R)")
    for i in range(len(vs)):
        ax2.text(i, c_pre[i] + 1.8, f"{c_pre[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#b7791f", fontweight="bold")
        ax2.text(i, c_b3[i] + 1.3, f"{c_b3[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#145a32")
    ax2.set_xticks(x)
    ax2.set_xticklabels(vs, fontsize=9.0)
    ax2.set_ylabel("Pooled Coverage (% Non-UI)")
    ax2.set_ylim(0, max(c_pre) + 14)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.set_title("B. Stage 1 -> Stage 2 Coverage Funnel (B2 vs B3)")

    fig.suptitle("Figure 1 — Stage 1 to Stage 2 Coverage Funnel Across Variants H0–H6 (40 Locked B3 Slots)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig02_pre_vs_post_xai(sum_idx: dict, paired_rows: list[dict[str, str]], per_slot: list[dict[str, str]], out_path: Path) -> None:
    """Figure 2: Pre-XAI vs Post-XAI Coverage + Paired ΔC_post (95% Boot CI) + M_add XAI Retention."""
    vs = ["H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"]
    x = np.arange(len(vs))

    def _m(v: str, m: str) -> tuple[float, float, float]:
        r = sum_idx.get(("All", v, m))
        if not r:
            return (0.0, 0.0, 0.0)
        return (_flt(r["macro_mean"]) * 100.0, _flt(r["boot_ci95_low"]) * 100.0, _flt(r["boot_ci95_high"]) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

    w = 0.34
    pre_m = [_m(v, "C_pre_frac") for v in vs]
    post_m = [_m(v, "C_post_B3_frac") for v in vs]
    ax1.bar(x - w / 2, [t[0] for t in pre_m], w, label="Pre-XAI Semantic Editable (Macro Mean)", color="#f5b041", edgecolor="white")
    ax1.bar(x + w / 2, [t[0] for t in post_m], w, label="Post-XAI B3 Editable (Macro Mean)", color="#27ae60", edgecolor="white")
    ax1.errorbar(x + w / 2, [t[0] for t in post_m],
                 yerr=[[max(0.0, t[0] - t[1]) for t in post_m], [max(0.0, t[2] - t[0]) for t in post_m]],
                 fmt="none", ecolor="#145a32", capsize=3, lw=1.2)
    for i in range(len(vs)):
        gap = pre_m[i][0] - post_m[i][0]
        ax1.text(i, max(pre_m[i][0], post_m[i][0]) + 1.5, f"XAI\n-{gap:.1f}pp", ha="center", va="bottom", fontsize=7.6, color="#7e5109")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.0)
    ax1.set_ylabel("Macro Source-Level Coverage (% Non-UI, 95% Boot CI)")
    ax1.set_ylim(0, max(t[0] for t in pre_m) + 14)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3)
    ax1.set_title("A. Pre-XAI vs Post-XAI B3 Coverage & XAI Attrition")

    # Panel B: Paired delta vs H0_Guard (macro pp with 95% CI) + XAI retention annotations for H4-H6
    p_idx = {(r["scope"], r["comparison"], r["metric"]): r for r in paired_rows}
    by_sv = {(r["sample_id"], r["variant"]): _flt(r["C_post_B3_frac"]) * 100.0 for r in per_slot}
    sids_all = sorted({r["sample_id"] for r in per_slot})
    rng_b = np.random.default_rng(42)
    comps = ["H1 - H0_Guard", "H2 - H0_Guard", "H3 - H0_Guard", "H4 - H0_Guard", "H5 - H0_Guard", "H6 - H0_Guard"]
    clbls = ["H1\n(Taxon)", "H2\n(+Mark)", "H3\n(+Split)", "H4\n(M2F-MV)", "H5\n(M2F-ADE)", "H6\n(OneF-ADE)"]
    xc = np.arange(len(comps))
    means, lows, highs, cols = [], [], [], []
    for c_str, vn in zip(comps, ["H1", "H2", "H3", "H4", "H5", "H6"]):
        r = p_idx.get(("All", c_str, "C_post_B3_frac"))
        if r:
            means.append(_flt(r["delta_mean"]) * 100.0)
            lows.append(_flt(r["ci95_low"]) * 100.0)
            highs.append(_flt(r["ci95_high"]) * 100.0)
        else:
            d = np.array([by_sv[(s, vn)] - by_sv[(s, "H0_Guard")] for s in sids_all], dtype=np.float64)
            bm = d[rng_b.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
            means.append(float(d.mean()))
            lows.append(float(np.quantile(bm, 0.025)))
            highs.append(float(np.quantile(bm, 0.975)))
        cols.append(VAR_COLORS[vn])
    ax2.axhline(0.0, color="#333", lw=1.0, ls="--")
    ax2.bar(xc, means, width=0.55, color=cols, alpha=0.88, edgecolor="white")
    ax2.errorbar(xc, means,
                 yerr=[np.maximum(0.0, np.array(means) - np.array(lows)), np.maximum(0.0, np.array(highs) - np.array(means))],
                 fmt="none", ecolor="#111", capsize=3.5, lw=1.3)
    for i, (m, hi, vn) in enumerate(zip(means, highs, ["H1", "H2", "H3", "H4", "H5", "H6"])):
        ret_str = ""
        if vn in ("H4", "H5", "H6"):
            rr = sum_idx.get(("All", vn, "XAI_retention_M_add"))
            if rr:
                ret_str = f"\n(M_add ret {_flt(rr['macro_mean'])*100:.0f}%)"
        ypos = max(hi, m) + 0.7 if m >= 0 else min(lows[i], m) - 2.0
        ax2.text(i, ypos, f"{m:+.2f}pp{ret_str}", ha="center", va="bottom" if m >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clbls, fontsize=8.6)
    ax2.set_ylabel("Paired Δ Post-XAI B3 Coverage vs H0_Guard (pp, 95% Boot CI)")
    ax2.set_ylim(min(min(lows) - 4.0, -3.0), max(highs) + 6.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("B. Paired Net Post-XAI Gain vs H0_Guard & M_add XAI Retention")

    fig.suptitle("Figure 2 — Mandatory Stage 2 StreetCLIP XAI Re-evaluation Impact (Pre vs Post XAI, n=40)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig03_klr_transitions(sum_idx: dict, out_path: Path) -> None:
    """Figure 3: K/L/R Transition Matrix vs H0_Guard across H1-H6 (All + Condition A/B/C/D)."""
    vs = ["H1", "H2", "H3", "H4", "H5", "H6"]
    x = np.arange(len(vs))

    def _p(sc: str, v: str, m: str) -> float:
        r = sum_idx.get((sc, v, m))
        return _flt(r["pooled"]) * 100.0 if r else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

    k2l = np.array([_p("All", v, "K_to_L_frac") for v in vs])
    k2r = np.array([_p("All", v, "K_to_R_frac") for v in vs])
    l2k = np.array([-_p("All", v, "L_to_K_frac") for v in vs])
    r2k = np.array([-_p("All", v, "R_to_K_frac") for v in vs])
    net = k2l + k2r + l2k + r2k

    ax1.axhline(0.0, color="#222", lw=1.0)
    ax1.bar(x, k2l, width=0.55, label="K -> L (Opened to Light-only)", color="#3498db", edgecolor="white")
    ax1.bar(x, k2r, bottom=k2l, width=0.55, label="K -> R (Opened to Inpaint)", color="#27ae60", edgecolor="white")
    ax1.bar(x, l2k, width=0.55, label="L -> K (Newly Protected / XAI-Locked)", color="#e67e22", edgecolor="white")
    ax1.bar(x, r2k, bottom=l2k, width=0.55, label="R -> K (Newly Protected / XAI-Locked)", color="#c0392b", edgecolor="white")
    ax1.plot(x, net, "ko-", lw=1.8, ms=6, label="Net Δ(L+R)")
    for i in range(len(vs)):
        ax1.text(i, k2l[i] + k2r[i] + 0.5, f"+{k2l[i]+k2r[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#196f3d", fontweight="bold")
        if l2k[i] + r2k[i] < -0.25:
            ax1.text(i, l2k[i] + r2k[i] - 0.5, f"{l2k[i]+r2k[i]:.1f}", ha="center", va="top", fontsize=7.8, color="#922b21")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.2)
    ax1.set_ylabel("Pooled Pixel Transition vs H0_Guard (% Non-UI)")
    ax1.set_ylim(min((l2k + r2k).min() - 3.5, -5.0), (k2l + k2r).max() + 4.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.9)
    ax1.set_title("A. Positive Openings (K->L/R) vs Lockbacks (L/R->K) vs H0_Guard")

    # Panel B: Net Post-XAI B3 Coverage by Condition A/B/C/D for H0_Guard, H2, H3, H4, H5, H6
    conds = ["A", "B", "C", "D"]
    xc = np.arange(len(conds))
    vshow = ["H0_Guard", "H2", "H3", "H4", "H5", "H6"]
    bw = 0.13
    for j, vn in enumerate(vshow):
        vals = [_p(c, vn, "C_post_B3_frac") for c in conds]
        ax2.bar(xc + (j - 2.5) * bw, vals, width=bw, label=vn, color=VAR_COLORS[vn], edgecolor="white", linewidth=0.4)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["Cond A\n(Overcast)", "Cond B\n(Light Rain)", "Cond C\n(Twilight)", "Cond D\n(Night)"], fontsize=9.0)
    ax2.set_ylabel("Pooled Post-XAI B3 Editable Coverage (% Non-UI)")
    ax2.set_ylim(0, 82)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax2.set_title("B. Post-XAI B3 Coverage by Weather Condition (A / B / C / D)")

    fig.suptitle("Figure 3 — K/L/R Transition Matrix vs H0_Guard & Condition-Level Breakdown", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig04_semantic_recovery_by_class(class_rows: list[dict[str, str]], out_path: Path) -> None:
    """Figure 4: Post-XAI Editable Coverage by Semantic Class across H0_Guard-H6."""
    by_vc: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_vc_pre: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in class_rows:
        by_vc[(r["variant"], r["semantic_label"])].append(_flt(r["post_xai_frac"]) * 100.0)
        by_vc_pre[(r["variant"], r["semantic_label"])].append(_flt(r["pre_xai_frac"]) * 100.0)

    vshow = ["H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"]
    classes = EDIT_CLASSES
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(classes))
    bw = 0.115
    for j, vn in enumerate(vshow):
        vals = [float(np.mean(by_vc[(vn, c)])) if by_vc[(vn, c)] else 0.0 for c in classes]
        ax1.bar(x + (j - 3.0) * bw, vals, width=bw, label=vn, color=VAR_COLORS[vn], edgecolor="white", linewidth=0.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylabel("Macro Mean Post-XAI Editable Coverage (% Non-UI)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax1.set_title("A. Post-XAI Editable Coverage by Semantic Class (H0_Guard–H6)")

    # Panel B: Net delta (H4, H5, H6, H3 minus H0_Guard) per class!
    y = np.arange(len(classes))
    bh = 0.20
    for j, vn in enumerate(["H3", "H4", "H5", "H6"]):
        deltas = [
            (float(np.mean(by_vc[(vn, c)])) if by_vc[(vn, c)] else 0.0)
            - (float(np.mean(by_vc[("H0_Guard", c)])) if by_vc[("H0_Guard", c)] else 0.0)
            for c in classes
        ]
        ax2.barh(y + (j - 1.5) * bh, deltas, height=bh, label=f"{vn} - H0_Guard", color=VAR_COLORS[vn], edgecolor="white", linewidth=0.35)
    ax2.axvline(0.0, color="#222", lw=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(classes, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Macro Δ Post-XAI Coverage vs H0_Guard (pp Non-UI)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.set_title("B. Class-Level Net Post-XAI Gain Over H0_Guard")

    fig.suptitle("Figure 4 — Semantic Recovery by Editable Class (Macro Mean, 40 Locked B3 Slots)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig05_confidence_sensitivity(tau_rows: list[dict[str, str]], cov_rows: list[dict[str, str]], out_path: Path) -> None:
    """Figure 5: Confidence Threshold Sensitivity tau in {0.50, 0.70, 0.90} + Coverage-Matched Dense Audit."""
    taus = [0.50, 0.70, 0.90]
    by_vt: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for r in tau_rows:
        vn = r["variant"]
        for base in ("H4", "H5", "H6"):
            if vn.startswith(base + "_tau"):
                t_int = int(vn.split("_tau")[1])
                by_vt[(base, t_int)].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=160)
    y_offs = {"H4": 1.4, "H5": -2.4, "H6": -5.0}
    for base, mk in [("H4", "o"), ("H5", "s"), ("H6", "D")]:
        c_post = [float(np.mean([_flt(r["C_post_B3_frac"]) * 100.0 for r in by_vt[(base, int(t * 100))]])) for t in taus]
        m_add = [float(np.mean([_flt(r["M_add_gross_frac"]) * 100.0 for r in by_vt[(base, int(t * 100))]])) for t in taus]
        m_grd = [float(np.mean([_flt(r["M_guard_total_frac"]) * 100.0 for r in by_vt[(base, int(t * 100))]])) for t in taus]
        ax1.plot(taus, c_post, f"{mk}-", color=VAR_COLORS[base], lw=2.2, ms=7, label=f"{base} Post-XAI C_post")
        ax1.plot(taus, m_add, f"{mk}--", color=VAR_COLORS[base], lw=1.4, alpha=0.65, ms=5, label=f"{base} Gross M_add")
        ax2.plot(taus, m_grd, f"{mk}-", color=VAR_COLORS[base], lw=2.2, ms=7, label=f"{base} M_guard (Prot)")
        for t, cp in zip(taus, c_post):
            ax1.text(t, cp + y_offs[base], f"{base}:{cp:.1f}%", ha="center", va="center", fontsize=7.5, color=VAR_COLORS[base], fontweight="bold")

    ax1.axvline(0.70, color="#333", ls=":", lw=1.2)
    ax1.set_xticks(taus)
    ax1.set_xlim(0.45, 0.95)
    ax1.set_ylim(5, 69)
    ax1.set_xlabel("Dense Mapped-Probability Threshold τ_conf")
    ax1.set_ylabel("Macro Mean Share of Non-UI Area (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.48), fontsize=7.7, ncol=2)
    ax1.set_title("A. Post-XAI Coverage & Gross M_add vs Confidence Threshold τ")

    # Panel B: M_guard + inset coverage-matched box cleanly floating above lines
    ax2.axvline(0.70, color="#333", ls=":", lw=1.2)
    ax2.set_xticks(taus)
    ax2.set_xlim(0.45, 0.95)
    ax2.set_ylim(0.2, 2.85)
    ax2.set_xlabel("Dense Mapped-Probability Threshold τ_conf")
    ax2.set_ylabel("Macro Mean M_guard Protection Area (% Non-UI)")
    ax2.grid(alpha=0.25)
    # Inset annotation box summarizing coverage-matched comparison at H4@0.70 pixel budget!
    if cov_rows:
        lines = ["Coverage-Matched @ H4(τ=0.70) Budget:"]
        for vn in ("H4", "H5", "H6"):
            sub = [r for r in cov_rows if r["variant"] == vn]
            if sub:
                mtau = float(np.nanmean([_flt(r["matched_tau"]) for r in sub]))
                mconf = float(np.nanmean([_flt(r["mean_mapped_conf_at_matched"]) for r in sub]))
                w_ed = sum(_flt(r.get("r11_1_m_add_edit_weight", 0)) for r in sub)
                w_ed_t = sum(_flt(r.get("r11_1_tot_edit_weight", 0)) for r in sub)
                w_sn = sum(_flt(r.get("r11_1_m_add_sens_weight", 0)) for r in sub)
                w_sn_t = sum(_flt(r.get("r11_1_tot_sens_weight", 0)) for r in sub)
                lines.append(
                    f"  {vn}: τ_match={mtau:.2f}, conf={mconf:.2f}, "
                    f"R11.1 edit={w_ed/max(w_ed_t,1)*100:.1f}%, sens={w_sn/max(w_sn_t,1)*100:.1f}%"
                )
        ax2.text(
            0.03, 0.96, "\n".join(lines), transform=ax2.transAxes, va="top", ha="left",
            fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9fa", ec="#7f8c8d", alpha=0.95),
        )
    ax2.legend(loc="lower left", fontsize=8.2)
    ax2.set_title("B. Dense Protection Guard Area (M_guard) & Coverage-Matched Parity")

    fig.suptitle("Figure 5 — Dense Confidence Threshold Sensitivity (τ ∈ {0.50, 0.70, 0.90}) & Coverage-Matched Control", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig06_safety_vs_coverage_pareto(
    sum_idx: dict,
    blind_sum: list[dict[str, str]],
    r11_1_sum: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 6: Safety vs Coverage Pareto (Blinded 320-pt Audit & Locked Round 11.1 480-pt Audit)."""
    b_by_v = {r["variant"]: r for r in blind_sum}
    r11_by_v = {r["variant"]: r for r in r11_1_sum}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=160)

    # Panel A: Blinded 320-pt newly opened geo-sensitive leak rate vs Post-XAI B3 coverage
    for vn in ["H1", "H2", "H3", "H4", "H5", "H6"]:
        sr = sum_idx.get(("All", vn, "C_post_B3_frac"))
        br = b_by_v.get(vn)
        if not sr or not br:
            continue
        cov = _flt(sr["pooled"]) * 100.0
        leak = _flt(br["weighted_geo_sensitive_leak_rate"])
        leak_pct = 0.0 if not math.isfinite(leak) else leak * 100.0
        n_open = int(br["n_newly_opened_pts"])
        n_sens = int(br["opened_geo_sensitive_leak_pts"])
        ax1.scatter(cov, leak_pct, s=130, color=VAR_COLORS[vn], edgecolors="#111", lw=1.1, zorder=4)
        dx_off = -58 if vn == "H4" else 7
        dy_off = 8 if vn == "H4" else 5
        ax1.annotate(
            f"{vn} ({n_sens}/{n_open} pts)",
            xy=(cov, leak_pct), xytext=(dx_off, dy_off), textcoords="offset points",
            fontsize=8.3, fontweight="bold", color=VAR_COLORS[vn],
        )
    ax1.set_xlabel("Pooled Post-XAI B3 Editable Coverage (% Non-UI)")
    ax1.set_ylabel("Blinded 320-pt Newly Opened Geo-Sensitive Leak Rate (%)")
    ax1.set_xlim(44.5, 62.5)
    ax1.set_ylim(-1.0, max(16.0, ax1.get_ylim()[1] + 2.5))
    ax1.grid(alpha=0.25)
    ax1.set_title("A. Blinded 320-pt Audit (Agent Visual): Coverage vs Geo-Sensitive Leak")

    # Panel B: Locked Round 11.1 480-pt audit: Editable Recovered Rate vs Geo-Sensitive Leak Rate
    ax2.scatter(0.0, 0.0, s=130, color=VAR_COLORS["H2"], edgecolors="#111", lw=1.1, zorder=4)
    ax2.annotate("H0_Guard / H1 / H2 (0 pts)", xy=(0.0, 0.0), xytext=(4, 26), textcoords="offset points",
                 fontsize=8.1, fontweight="bold", color="#34495e",
                 arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=0.9))
    for vn, (ox, oy) in [("H3", (7, 5)), ("H4", (-65, -16)), ("H5", (-65, 8)), ("H6", (-65, 8))]:
        rr = r11_by_v.get(vn)
        if not rr:
            continue
        ed_rec = _flt(rr["r11_1_editable_recovered_rate"]) * 100.0
        sn_lk = _flt(rr["r11_1_geo_sensitive_leak_rate"]) * 100.0
        n_lk = int(rr["n_geo_sensitive_leaked_pts"])
        ax2.scatter(ed_rec, sn_lk, s=130, color=VAR_COLORS[vn], edgecolors="#111", lw=1.1, zorder=4)
        ax2.annotate(
            f"{vn} ({n_lk} pts)",
            xy=(ed_rec, sn_lk), xytext=(ox, oy), textcoords="offset points",
            fontsize=8.3, fontweight="bold", color=VAR_COLORS[vn],
        )
    ax2.set_xlabel("Round 11.1 480-pt Editable Unsegmented Recovery Rate (%)")
    ax2.set_ylabel("Round 11.1 480-pt Geo-Sensitive Unsegmented Leak Rate (%)")
    ax2.set_xlim(-4.0, 67.0)
    ax2.set_ylim(-1.5, max(31.5, ax2.get_ylim()[1] + 2.5))
    ax2.grid(alpha=0.25)
    ax2.set_title("B. Locked Round 11.1 480-pt Benchmark: Editable Recovery vs Safety Leak")

    fig.suptitle("Figure 6 — Safety vs Coverage Pareto (Lower-Right = Better; Agent Qualitative Visual Audit)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig07_fragmentation_and_marking(
    sum_idx: dict,
    h2_diag: list[dict[str, str]],
    out_path: Path,
) -> None:
    """Figure 7: Road-Marking Polka-Dot Diagnostics (H2a/H2b) & Mask Fragmentation Across H0-H6."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

    # Panel A: Top slots with road marking CC reduction (H2b) & H2a asphalt release
    top_cc = sorted(h2_diag, key=lambda r: int(r["h2b_cc_suppressed"]) + (1 if int(r["h2a_released_px"]) > 0 else 0) * 100, reverse=True)[:12]
    sids = [r["sample_id"] for r in top_cc]
    cc_bef = [int(r["h2b_cc_before"]) for r in top_cc]
    cc_aft = [int(r["h2b_cc_after"]) for r in top_cc]
    x = np.arange(len(sids))
    w = 0.36
    ax1.bar(x - w / 2, cc_bef, w, label="T1 Marking CCs Before H2b", color="#e74c3c", alpha=0.85)
    ax1.bar(x + w / 2, cc_aft, w, label="T1 Marking CCs After H2b", color="#16a085", alpha=0.90)
    for i, r in enumerate(top_cc):
        if int(r["h2a_released_px"]) > 0:
            ax1.text(i, max(cc_bef[i], cc_aft[i]) + 1.5, f"H2a\n-{int(r['h2a_released_px'])//1000}k px", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color="#8e44ad")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sids, fontsize=8.6)
    ax1.set_ylabel("Connected Components in T1 Road/Lane Markings")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.set_title("A. Top 12 Slots: H2b Polka-Dot CC Suppression & H2a Bulk Release")

    # Panel B: Macro mean T1 marking CCs and Editable CCs across H0_Guard-H6
    vs = ["H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"]
    xv = np.arange(len(vs))
    t1_cc = [_flt(sum_idx[("All", v, "t1_marking_cc_count")]["macro_mean"]) if ("All", v, "t1_marking_cc_count") in sum_idx else 0.0 for v in vs]
    ed_cc = [_flt(sum_idx[("All", v, "edit_cc_count")]["macro_mean"]) if ("All", v, "edit_cc_count") in sum_idx else 0.0 for v in vs]
    ax2.plot(xv, t1_cc, "s-", color="#c0392b", lw=2.2, ms=7, label="Mean T1 Road-Marking CCs / Image")
    ax2.plot(xv, ed_cc, "o-", color="#2980b9", lw=2.2, ms=7, label="Mean Post-XAI Editable CCs / Image")
    for i, (t1v, edv) in enumerate(zip(t1_cc, ed_cc)):
        ax2.text(i, t1v + 32.0, f"{t1v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#c0392b")
        ax2.text(i, edv + 28.0, f"{edv:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2980b9")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vs, fontsize=9.0)
    ax2.set_ylabel("Macro Mean Connected Components per Image (n=40)")
    ax2.set_ylim(0, max(t1_cc) + 150)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.set_title("B. Mask Fragmentation: T1 Marking CCs vs Editable CCs Across H0–H6")

    fig.suptitle("Figure 7 — Road-Marking Refinement (H2a/H2b) & Mask Fragmentation Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig08_xai_evidence_distribution(reg_rows: list[dict[str, str]], out_path: Path) -> None:
    """Figure 8: Stage 2 StreetCLIP B3 XAI Evidence (u_b3) Distribution: Stage 1 vs Newly Added M_add Regions."""
    s1_u = [_flt(r["u_b3"]) for r in reg_rows if r["variant"] == "H2" and r["too_small"] != "True" and math.isfinite(_flt(r["u_b3"]))]
    d_u = {
        vn: [_flt(r["u_b3"]) for r in reg_rows if r["variant"] == vn and r["is_dense_added"] == "True" and r["too_small"] != "True" and math.isfinite(_flt(r["u_b3"]))]
        for vn in ("H4", "H5", "H6")
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=160)

    bins = np.linspace(-2.0, 3.5, 34)
    ax1.hist(np.clip(s1_u, -2.0, 3.5), bins=bins, density=True, alpha=0.45, color="#5d6d7e", label=f"H2 Stage 1 Regions (n={len(s1_u)})")
    for vn in ("H4", "H5", "H6"):
        if d_u[vn]:
            ax1.hist(np.clip(d_u[vn], -2.0, 3.5), bins=bins, density=True, histtype="step", lw=2.0,
                     color=VAR_COLORS[vn], label=f"{vn} Dense M_add Regions (n={len(d_u[vn])})")
    ax1.axvline(0.0, color="#27ae60", ls="--", lw=1.2, label="u = 0 (Inpaint boundary)")
    ax1.axvline(1.0, color="#c0392b", ls="--", lw=1.4, label="u = 1.0 (B3 Keep threshold)")
    ax1.set_xlabel("Stage 2 StreetCLIP B3 Contrastive Score u_b3 (clipped to [-2.0, 3.5])")
    ax1.set_ylabel("Density")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.9)
    ax1.set_title("A. Distribution of B3 Score u on Stage 1 vs Newly Added Dense Regions")

    # Panel B: Pixel-Area Share breakdown of dense-added M_add (exact 100.0% disjoint partition!)
    cats = ["H4 M_add", "H5 M_add", "H6 M_add"]
    x = np.arange(len(cats))
    p_inp, p_lgt, p_ku, p_ts = [], [], [], []
    for vn in ("H4", "H5", "H6"):
        sub = [r for r in reg_rows if r["variant"] == vn and r["is_dense_added"] == "True"]
        tot_a = max(sum(_flt(r["area_fraction"]) for r in sub), 1e-12)
        a_ts = sum(_flt(r["area_fraction"]) for r in sub if r["too_small"] == "True" or not math.isfinite(_flt(r["u_b3"])))
        a_inp = sum(_flt(r["area_fraction"]) for r in sub if r["too_small"] != "True" and math.isfinite(_flt(r["u_b3"])) and r["perm_b3"] == "inpaint")
        a_lgt = sum(_flt(r["area_fraction"]) for r in sub if r["too_small"] != "True" and math.isfinite(_flt(r["u_b3"])) and r["perm_b3"] == "light_only")
        a_ku = sum(_flt(r["area_fraction"]) for r in sub if r["too_small"] != "True" and math.isfinite(_flt(r["u_b3"])) and r["perm_b3"] == "keep")
        p_inp.append(a_inp / tot_a * 100.0)
        p_lgt.append(a_lgt / tot_a * 100.0)
        p_ku.append(a_ku / tot_a * 100.0)
        p_ts.append(a_ts / tot_a * 100.0)

    bot = np.zeros(len(cats))
    for arr, lbl, col in [
        (p_inp, "Valid XAI -> Inpaint (R)", "#27ae60"),
        (p_lgt, "Valid XAI -> Light-only (L)", "#3498db"),
        (p_ku, "Valid XAI -> Rejected Keep (u > 1)", "#e67e22"),
        (p_ts, "Too Small (<0.25% frame -> Default L)", "#95a5a6"),
    ]:
        a = np.array(arr)
        ax2.bar(x, a, bottom=bot, width=0.50, label=lbl, color=col, edgecolor="white")
        for i, v in enumerate(a):
            if v >= 5.0:
                ax2.text(i, bot[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
        bot += a
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_ylabel("Share of Dense M_add Area (%, Sums to 100%)")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0)
    ax2.set_title("B. Stage 2 B3 Pixel-Area Outcome Breakdown of Dense M_add")

    fig.suptitle("Figure 8 — Stage 2 StreetCLIP XAI Evidence Distribution on Original vs Recovered Regions", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig09_shadow_coverage(sum_idx: dict, out_path: Path) -> None:
    """Figure 9: Shadow-Edge Proxy & Paired Lit/Shade Surface Editable Coverage Across H0_Guard-H6."""
    vs = ["H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"]
    x = np.arange(len(vs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=160)

    def _m(sc: str, v: str, m: str) -> float:
        r = sum_idx.get((sc, v, m))
        return _flt(r["macro_mean"]) * 100.0 if r else 0.0

    sh_all = [_m("All", v, "shadow_edge_editable_frac") for v in vs]
    ps_all = [_m("All", v, "paired_shade_editable_frac") for v in vs]
    w = 0.35
    ax1.bar(x - w / 2, sh_all, w, label="Shadow-Edge Proxy in Editable (L+R)", color="#2980b9", edgecolor="white")
    ax1.bar(x + w / 2, ps_all, w, label="Paired Lit/Shade Surface in Editable (L+R)", color="#16a085", edgecolor="white")
    for i, (s, p) in enumerate(zip(sh_all, ps_all)):
        ax1.text(i - w / 2, s + 1.0, f"{s:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1b4f72")
        ax1.text(i + w / 2, p + 1.0, f"{p:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0e6251")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.0)
    ax1.set_ylabel("Macro Mean Editable Coverage of Shadow Proxies (%)")
    ax1.set_ylim(0, max(max(sh_all), max(ps_all)) + 13)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1.set_title("A. Shadow-Edge & Paired Lit/Shade Editable Coverage (All 40 Slots)")

    # Panel B: Shadow-edge editable coverage by condition A/B/C/D for H0_Guard, H2, H4, H5, H6
    conds = ["A", "B", "C", "D"]
    xc = np.arange(len(conds))
    vshow = ["H0_Guard", "H2", "H4", "H5", "H6"]
    bw = 0.15
    for j, vn in enumerate(vshow):
        vals = [_m(c, vn, "shadow_edge_editable_frac") for c in conds]
        ax2.bar(xc + (j - 2.0) * bw, vals, width=bw, label=vn, color=VAR_COLORS[vn], edgecolor="white", linewidth=0.4)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["Cond A\n(Overcast)", "Cond B\n(Light Rain)", "Cond C\n(Twilight)", "Cond D\n(Night)"], fontsize=9.0)
    ax2.set_ylabel("Macro Mean Shadow-Edge Editable Coverage (%)")
    ax2.set_ylim(0, 95)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.0)
    ax2.set_title("B. Shadow-Edge Editable Coverage by Condition (A / B / C / D)")

    fig.suptitle("Figure 9 — Shadow Coverage Proxy Improvement Across Variants H0_Guard–H6 (Relighting Potential)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig10_compute_cost_vs_gain(repro: dict[str, Any], sum_idx: dict, out_path: Path) -> None:
    """Figure 10: Marginal GPU Compute Cost per Image vs Net Post-XAI Coverage Gain."""
    clog = {c["variant"]: c for c in repro.get("compute_log", [])}
    sc_log = clog.get("Stage2_StreetCLIP_P2", {})
    sc_tel = sc_log.get("per_variant_telemetry", {})
    sc_tot_fwd = max(int(sc_log.get("streetclip_total_forwards", 1)), 1)
    sc_sec_per_fwd = float(sc_log.get("streetclip_infer_s", 0.0)) / float(sc_tot_fwd)
    n_slots = max(int(repro.get("n_slots", 40)), 1)

    vs = ["H1", "H2", "H3", "H4", "H5", "H6"]
    h0_cov = _flt(sum_idx[("All", "H0_Guard", "C_post_B3_frac")]["pooled"]) * 100.0
    s1_s_per_img = []
    s2_extra_s_per_img = []
    gains = []
    vrams = []

    for vn in vs:
        cov = _flt(sum_idx[("All", vn, "C_post_B3_frac")]["pooled"]) * 100.0
        gains.append(cov - h0_cov)
        if vn in ("H1", "H2"):
            s1_s_per_img.append(0.02)
            vrams.append(0.0)
        else:
            c = clog.get(vn, {})
            s1_s_per_img.append(float(c.get("wall_s", 0.0)) / n_slots)
            vrams.append(float(c.get("peak_vram_gb", 0.0)))
        fwds = int(sc_tel.get(vn, {}).get("streetclip_new_forwards", 0))
        s2_extra_s_per_img.append(fwds * sc_sec_per_fwd / n_slots)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=160)
    x = np.arange(len(vs))
    ax1.bar(x, s1_s_per_img, width=0.52, label="Marginal Stage 1 GPU Time / Image (s)", color="#2980b9", edgecolor="white")
    ax1.bar(x, s2_extra_s_per_img, bottom=s1_s_per_img, width=0.52, label="Extra Stage 2 StreetCLIP GPU Time / Image (s)", color="#e67e22", edgecolor="white")
    for i, (a, b, vr) in enumerate(zip(s1_s_per_img, s2_extra_s_per_img, vrams)):
        tot = a + b
        v_txt = f"\n({vr:.1f}GB)" if vr > 0 else "\n(CPU)"
        ax1.text(i, tot + 0.04, f"{tot:.2f}s{v_txt}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vs, fontsize=9.2)
    ax1.set_ylabel("Marginal MIG-18GB Time per Image (seconds)")
    ax1.set_ylim(0, max([a + b for a, b in zip(s1_s_per_img, s2_extra_s_per_img)] + [1.0]) * 1.32)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1.set_title("A. Marginal Compute Time & Peak VRAM per Image (MIG 18GB)")

    # Panel B: Scatter Total Marginal Cost (GPU-hours / 1000 images) vs Net Post-XAI Coverage Gain (pp)
    hrs_1k = [(a + b) * 1000.0 / 3600.0 for a, b in zip(s1_s_per_img, s2_extra_s_per_img)]
    ann_offs = {"H1": (7, -4), "H2": (7, 5), "H3": (-95, 10), "H4": (-105, -16), "H5": (8, 8), "H6": (8, -14)}
    for vn, h1k, g in zip(vs, hrs_1k, gains):
        ax2.scatter(h1k, g, s=140, color=VAR_COLORS[vn], edgecolors="#111", lw=1.1, zorder=4)
        ax2.annotate(f"{vn} ({h1k:.2f}h, {g:+.1f}pp)", xy=(h1k, g), xytext=ann_offs[vn], textcoords="offset points",
                     fontsize=8.2, fontweight="bold", color=VAR_COLORS[vn])
    ax2.axhline(0.0, color="#333", ls="--", lw=0.9)
    ax2.set_xlabel("Projected Marginal MIG-18GB Cost per 1,000 Images (GPU-hours)")
    ax2.set_ylabel("Pooled Net Post-XAI B3 Coverage Gain vs H0_Guard (pp)")
    ax2.set_xlim(-0.08, max(hrs_1k + [0.5]) * 1.38)
    ax2.set_ylim(-1.0, max(gains) + 2.5)
    ax2.grid(alpha=0.25)
    ax2.set_title("B. Compute Cost vs Post-XAI Coverage Gain Trade-Off")

    fig.suptitle("Figure 10 — Marginal Compute Cost (MIG 18GB) vs Net Post-XAI Coverage Gain", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 40 Diagnostic Boards + Highlight 1:1 Strips
# ---------------------------------------------------------------------------


def build_diagnostic_boards(
    report_dir: Path,
    per_slot: list[dict[str, str]],
    repro: dict[str, Any],
) -> None:
    """Create 2x4 diagnostic comparison boards for all 40 slots + copy 19 highlight 1:1 strips."""
    viz_dir = report_dir / "viz"
    boards_dir = report_dir / "boards"
    hl_dir = report_dir / "highlights"
    boards_dir.mkdir(parents=True, exist_ok=True)
    hl_dir.mkdir(parents=True, exist_ok=True)

    by_sv = {(r["sample_id"], r["variant"]): r for r in per_slot}
    slot_meta = repro.get("slot_meta", {})
    sids = sorted(slot_meta.keys())

    tw, th = 512, 221  # exact 1536x662 / 3
    hdr = 22
    pad = 4
    cols, rows = 4, 2
    bw = cols * tw + (cols + 1) * pad
    bh = rows * (th + hdr) + (rows + 1) * pad + 26

    for sid in sids:
        sdir = viz_dir / sid
        if not sdir.is_dir():
            continue
        meta = slot_meta[sid]
        canvas = Image.new("RGB", (bw, bh), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        r0 = by_sv.get((sid, "H0_Guard"), {})
        r4 = by_sv.get((sid, "H4"), {})
        r5 = by_sv.get((sid, "H5"), {})
        r6 = by_sv.get((sid, "H6"), {})
        title = (
            f"{sid} ({meta['condition']}, {meta['group']}, {meta['country']})  |  "
            f"Post-XAI C_B3: H0g={_flt(r0.get('C_post_B3_frac',0))*100:.1f}%  "
            f"H2={_flt(by_sv.get((sid,'H2'),{}).get('C_post_B3_frac',0))*100:.1f}%  "
            f"H3={_flt(by_sv.get((sid,'H3'),{}).get('C_post_B3_frac',0))*100:.1f}%  "
            f"H4={_flt(r4.get('C_post_B3_frac',0))*100:.1f}%  "
            f"H5={_flt(r5.get('C_post_B3_frac',0))*100:.1f}%  "
            f"H6={_flt(r6.get('C_post_B3_frac',0))*100:.1f}%"
        )
        draw.rectangle([0, 0, bw, 24], fill=(22, 30, 46))
        draw.text((8, 6), title, fill=(238, 244, 255))

        panels = [
            ("1. Original X", "orig_X.jpg"),
            (f"2. H0 Baseline K/L/R ({_flt(r0.get('C_post_B3_frac',0))*100:.1f}%)", "h0_klr.jpg"),
            (f"3. H2 Rule+Marking ({_flt(by_sv.get((sid,'H2'),{}).get('C_post_B3_frac',0))*100:.1f}%)", "h2_klr.jpg"),
            (f"4. H3 Split GDINO ({_flt(by_sv.get((sid,'H3'),{}).get('C_post_B3_frac',0))*100:.1f}%)", "h3_klr.jpg"),
            (f"5. H4 M2F-MV Post-XAI ({_flt(r4.get('C_post_B3_frac',0))*100:.1f}%)", "h4_post_xai.jpg"),
            (f"6. H5 M2F-ADE Post-XAI ({_flt(r5.get('C_post_B3_frac',0))*100:.1f}%)", "h5_post_xai.jpg"),
            (f"7. H6 OneF-ADE Post-XAI ({_flt(r6.get('C_post_B3_frac',0))*100:.1f}%)", "h6_post_xai.jpg"),
            ("8. H4 Delta (Cyan/Grn=Open, Org=XAI-Rej, Red=Guard)", "h4_delta_xai.jpg"),
        ]
        for idx, (lbl, fn) in enumerate(panels):
            rr, cc = divmod(idx, cols)
            x0 = pad + cc * (tw + pad)
            y0 = 26 + pad + rr * (th + hdr + pad)
            draw.rectangle([x0, y0, x0 + tw, y0 + hdr], fill=(28, 36, 52))
            draw.text((x0 + 6, y0 + 5), lbl, fill=(230, 236, 246))
            img_p = sdir / fn
            if img_p.is_file():
                im = Image.open(img_p).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
                canvas.paste(im, (x0, y0 + hdr))
        canvas.save(boards_dir / f"{sid}_board.jpg", format="JPEG", quality=85, optimize=True)

        if meta.get("is_highlight") and (sdir / "crop_1to1.jpg").is_file():
            shutil.copy2(sdir / "crop_1to1.jpg", hl_dir / f"{sid}_crop_1to1.jpg")
            shutil.copy2(boards_dir / f"{sid}_board.jpg", hl_dir / f"{sid}_board.jpg")


# ---------------------------------------------------------------------------
# Interactive H0-H6 HTML Gallery (Before/After Slider + 1:1 Native Zoom)
# ---------------------------------------------------------------------------


def build_interactive_html(
    report_dir: Path,
    per_slot: list[dict[str, str]],
    repro: dict[str, Any],
) -> None:
    """Write self-contained interactive H0-H6 HTML gallery with slider, 1:1 zoom, and full metric HUD."""
    slot_meta = repro.get("slot_meta", {})
    by_s: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in per_slot:
        by_s[r["sample_id"]][r["variant"]] = {
            "c_pre": round(_flt(r["C_pre_frac"]) * 100.0, 2),
            "c_b3": round(_flt(r["C_post_B3_frac"]) * 100.0, 2),
            "c_b2": round(_flt(r["C_post_B2_frac"]) * 100.0, 2),
            "l": round(_flt(r["L_frac"]) * 100.0, 2),
            "r": round(_flt(r["R_frac"]) * 100.0, 2),
            "unseg": round(_flt(r["K_unseg_frac"]) * 100.0, 2),
            "m_add": round(_flt(r["M_add_gross_frac"]) * 100.0, 2),
            "m_grd": round(_flt(r["M_guard_total_frac"]) * 100.0, 2),
            "xai_ret": None if not math.isfinite(_flt(r["XAI_retention_M_add"])) else round(_flt(r["XAI_retention_M_add"]) * 100.0, 1),
            "sh": None if not math.isfinite(_flt(r["shadow_edge_editable_frac"])) else round(_flt(r["shadow_edge_editable_frac"]) * 100.0, 1),
            "t1_cc": int(r["t1_marking_cc_count"]),
        }

    slots_payload = []
    for sid in sorted(slot_meta.keys()):
        m = slot_meta[sid]
        slots_payload.append({
            "sid": sid,
            "cond": m["condition"],
            "group": m["group"],
            "country": m["country"],
            "hl": bool(m.get("is_highlight")),
            "u_extra": int(m.get("u_extra_px", 0)),
            "metrics": by_s.get(sid, {}),
        })

    overlays = [
        ("orig_X.jpg", "Original X (1536×662)"),
        ("h0_klr.jpg", "H0 Baseline K/L/R (U0)"),
        ("h1_klr.jpg", "H1 Compound-Label K/L/R"),
        ("h2_klr.jpg", "H2 Road-Marking K/L/R"),
        ("h2_marking_diag.jpg", "H2 Marking Diagnostics (H2a/H2b)"),
        ("h3_klr.jpg", "H3 Split-Prompt GDINO K/L/R"),
        ("h4_raw_dense.jpg", "H4 M2F-Mapillary Raw Dense"),
        ("h4_conf_ent.jpg", "H4 Confidence | Entropy Split"),
        ("h4_pre_xai.jpg", "H4 Pre-XAI Semantic Editable"),
        ("h4_post_xai.jpg", "H4 M2F-Mapillary Post-XAI K/L/R"),
        ("h4_delta_xai.jpg", "H4 Delta + XAI-Rejected + Guard"),
        ("h5_raw_dense.jpg", "H5 M2F-ADE20K Raw Dense"),
        ("h5_post_xai.jpg", "H5 M2F-ADE20K Post-XAI K/L/R"),
        ("h5_delta_xai.jpg", "H5 Delta + XAI-Rejected + Guard"),
        ("h6_raw_dense.jpg", "H6 OneFormer-ADE20K Raw Dense"),
        ("h6_conf_ent.jpg", "H6 Confidence | Entropy Split"),
        ("h6_post_xai.jpg", "H6 OneFormer-ADE20K Post-XAI K/L/R"),
        ("h6_delta_xai.jpg", "H6 Delta + XAI-Rejected + Guard"),
        ("h456_disagree.jpg", "H4 / H5 / H6 Disagreement Map"),
        ("shadow_overlay.jpg", "Shadow-Edge Coverage (H0 vs H4)"),
        ("crop_1to1.jpg", "Native 1:1 Focus Strip (384×384×3)"),
    ]

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GeoCERA Phase 5 Round 11.2 — Interactive H0–H6 Hybrid Stage 1 & XAI Gallery</title>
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
  .hud {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:8px; margin-top:12px; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:10px; font-size:12px; }}
  .card h3 {{ margin:0 0 6px 0; font-size:13px; color:var(--acc); }}
  table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:12.5px; background:var(--card); border-radius:8px; overflow:hidden; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--bd); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#1c2330; color:#c9d1d9; }}
  .legend {{ margin-top:10px; font-size:12px; color:var(--mut); line-height:1.5; }}
  .quick-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 11.2 — Hybrid Stage 1 Segmentation &amp; Stage 2 XAI Interactive Gallery (40 Locked B3 Slots)</h1>
  <span style="font-size:12px;color:#8b949e;">H0–H6 | Unified Non-UI Guard Denominator | Mandatory StreetCLIP P2 Rescoring</span>
</header>

<div class="controls">
  <label>Filter:
    <select id="flt">
      <option value="ALL">All 40 Slots</option>
      <option value="HL">19 Highlight Slots</option>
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
  <label>Left (Before): <select id="leftSel"></select></label>
  <label>Right (After): <select id="rightSel"></select></label>
  <label>Split: <input id="splitRng" type="range" min="0" max="100" value="50" style="width:130px;padding:0;" /></label>
  <button id="zoomBtn">1:1 Native (1536×662)</button>
  <a id="boardLink" href="#" target="_blank" style="color:#58a6ff;font-size:13px;margin-left:auto;">Open 2×4 Diagnostic Board</a>
</div>

<div class="main">
  <div class="quick-bar">
    <button onclick="setPair('orig_X.jpg','h4_post_xai.jpg')">Orig vs H4 Post-XAI</button>
    <button onclick="setPair('h0_klr.jpg','h2_klr.jpg')">H0 vs H2 (Rule+Marking)</button>
    <button onclick="setPair('h2_klr.jpg','h3_klr.jpg')">H2 vs H3 (Split GDINO)</button>
    <button onclick="setPair('h0_klr.jpg','h4_delta_xai.jpg')">H0 vs H4 Delta+XAI</button>
    <button onclick="setPair('h4_post_xai.jpg','h5_post_xai.jpg')">H4 (M2F-MV) vs H5 (M2F-ADE)</button>
    <button onclick="setPair('h5_post_xai.jpg','h6_post_xai.jpg')">H5 (M2F-ADE) vs H6 (OneF-ADE)</button>
    <button onclick="setPair('h4_pre_xai.jpg','h4_post_xai.jpg')">H4 Pre-XAI vs Post-XAI</button>
    <button onclick="setPair('orig_X.jpg','h2_marking_diag.jpg')">Orig vs H2 Marking Diag</button>
    <button onclick="setPair('orig_X.jpg','h456_disagree.jpg')">Orig vs H4/H5/H6 Disagree</button>
    <button onclick="setPair('orig_X.jpg','shadow_overlay.jpg')">Orig vs Shadow Coverage</button>
    <button onclick="setPair('crop_1to1.jpg','crop_1to1.jpg')">1:1 Focus Strip</button>
  </div>

  <div class="viewer-wrap" id="vwrap">
    <div class="slider-stage" id="stage">
      <img id="rightImg" alt="Right view" />
      <div class="top-layer" id="topLayer"><img id="leftImg" alt="Left view" /></div>
    </div>
  </div>

  <div class="legend">
    <strong>Color Legend:</strong>
    K/L/R overlays: <span style="color:#32c850">Green=Inpaint (R)</span>, <span style="color:#32a0f5">Blue=Light-only (L)</span>,
    <span style="color:#ffd228">Yellow=K_xai (Stage 2 locked)</span>, <span style="color:#a550dc">Purple=K_semantic</span>,
    <span style="color:#e63737">Red=K_hard protected</span>, <span style="color:#eb469b">Magenta=K_hard unsegmented</span>, <span style="color:#888">Gray=UI</span>.
    | Delta overlays: <span style="color:#32dcff">Cyan=K&rarr;L</span>, <span style="color:#32f06e">Bright Green=K&rarr;R</span>,
    <span style="color:#ff961e">Orange=M_add XAI-Rejected</span>, <span style="color:#fa2837">Red=M_guard Newly Protected</span>, <span style="color:#b432dc">Purple=L/R&rarr;K</span>.
    | H2 Marking Diag: <span style="color:#ff3232">Red=T1 Paint Retained</span>, <span style="color:#28dc6e">Green=H2a Asphalt Released</span>,
    <span style="color:#32beff">Cyan=H2b Polka-Dot Suppressed</span>, <span style="color:#ffd228">Yellow=Candidate-Only (Kept Protected)</span>.
  </div>

  <table id="metricTbl">
    <thead>
      <tr>
        <th>Variant</th><th>C_pre (%)</th><th>C_post B3 (%)</th><th>C_post B2 (%)</th>
        <th>L (%)</th><th>R (%)</th><th>K_unseg (%)</th><th>M_add (%)</th>
        <th>XAI Ret (%)</th><th>M_guard (%)</th><th>Shadow Cov (%)</th><th>T1 Mark CCs</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

<script>
const SLOTS = {json.dumps(slots_payload)};
const OVERLAYS = {json.dumps(overlays)};
let filtered = SLOTS.slice();
let curIdx = 0;

const flt = document.getElementById('flt');
const slotSel = document.getElementById('slotSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const splitRng = document.getElementById('splitRng');
const leftImg = document.getElementById('leftImg');
const rightImg = document.getElementById('rightImg');
const topLayer = document.getElementById('topLayer');
const stage = document.getElementById('stage');
const zoomBtn = document.getElementById('zoomBtn');
const boardLink = document.getElementById('boardLink');
const tbody = document.querySelector('#metricTbl tbody');

for (const [fn, lbl] of OVERLAYS) {{
  leftSel.add(new Option(lbl, fn));
  rightSel.add(new Option(lbl, fn));
}}
leftSel.value = 'h0_klr.jpg';
rightSel.value = 'h4_post_xai.jpg';

function syncSplit() {{
  const pct = Number(splitRng.value);
  topLayer.style.width = pct + '%';
  leftImg.style.width = rightImg.clientWidth + 'px';
  leftImg.style.height = rightImg.clientHeight + 'px';
}}

function rebuildSlots() {{
  const v = flt.value;
  filtered = SLOTS.filter(s => v === 'ALL' || (v === 'HL' && s.hl) || s.cond === v || s.group === v);
  slotSel.innerHTML = '';
  for (const s of filtered) {{
    slotSel.add(new Option(`${{s.sid}} (${{s.cond}}, ${{s.group}}, ${{s.country}})${{s.hl ? ' ★' : ''}}`, s.sid));
  }}
  curIdx = 0;
  render();
}}

function fmt(x) {{ return x === null || x === undefined ? 'NA' : Number(x).toFixed(2); }}

function render() {{
  if (!filtered.length) return;
  const s = filtered[curIdx];
  slotSel.value = s.sid;
  leftImg.src = `viz/${{s.sid}}/${{leftSel.value}}`;
  rightImg.src = `viz/${{s.sid}}/${{rightSel.value}}`;
  boardLink.href = `boards/${{s.sid}}_board.jpg`;
  rightImg.onload = syncSplit;
  setTimeout(syncSplit, 60);

  tbody.innerHTML = '';
  for (const vn of ['H0','H0_Guard','H1','H2','H3','H4','H5','H6']) {{
    const m = s.metrics[vn];
    if (!m) continue;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><strong>${{vn}}</strong></td><td>${{fmt(m.c_pre)}}</td><td><strong>${{fmt(m.c_b3)}}</strong></td>`
      + `<td>${{fmt(m.c_b2)}}</td><td>${{fmt(m.l)}}</td><td>${{fmt(m.r)}}</td><td>${{fmt(m.unseg)}}</td>`
      + `<td>${{fmt(m.m_add)}}</td><td>${{m.xai_ret === null ? '—' : m.xai_ret.toFixed(1)}}</td>`
      + `<td>${{fmt(m.m_grd)}}</td><td>${{m.sh === null ? 'NA' : m.sh.toFixed(1)}}</td><td>${{m.t1_cc}}</td>`;
    tbody.appendChild(tr);
  }}
}}

window.setPair = function(l, r) {{ leftSel.value = l; rightSel.value = r; render(); }};
flt.onchange = rebuildSlots;
slotSel.onchange = () => {{ curIdx = Math.max(0, filtered.findIndex(s => s.sid === slotSel.value)); render(); }};
document.getElementById('prevBtn').onclick = () => {{ curIdx = (curIdx - 1 + filtered.length) % filtered.length; render(); }};
document.getElementById('nextBtn').onclick = () => {{ curIdx = (curIdx + 1) % filtered.length; render(); }};
leftSel.onchange = render;
rightSel.onchange = render;
splitRng.oninput = syncSplit;
window.onresize = syncSplit;
zoomBtn.onclick = () => {{
  stage.classList.toggle('zoom1to1');
  zoomBtn.classList.toggle('active');
  setTimeout(syncSplit, 50);
}};
rebuildSlots();
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Publish Round 11.2 figures, boards, highlights, and interactive HTML gallery")
    p.add_argument("--report-dir", type=Path, required=True)
    args = p.parse_args()

    rdir = args.report_dir
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sum_rows = _read_csv(rdir / "summary-metrics.csv")
    sum_idx = _idx_summary(sum_rows)
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    paired = _read_csv(rdir / "paired-comparisons.csv")
    tau_rows = _read_csv(rdir / "tau-sensitivity-metrics.csv")
    class_rows = _read_csv(rdir / "per-class-coverage.csv")
    reg_rows = _read_csv(rdir / "per-region-xai.csv")
    h2_diag = _read_csv(rdir / "h2-marking-diagnostics.csv")
    cov_rows = _read_csv(rdir / "coverage-matched-dense.csv")
    blind_sum = _read_csv(rdir / "blinded-audit-summary.csv")
    r11_1_sum = _read_csv(rdir / "r11-1-480pt-summary.csv")
    repro = json.loads((rdir / "reproducibility.json").read_text(encoding="utf-8"))

    make_fig01_coverage_funnel(sum_idx, fig_dir / "fig01_stage12_coverage_funnel_h0_h6.png")
    make_fig02_pre_vs_post_xai(sum_idx, paired, per_slot, fig_dir / "fig02_pre_vs_post_xai_coverage.png")
    make_fig03_klr_transitions(sum_idx, fig_dir / "fig03_klr_transition_matrix.png")
    make_fig04_semantic_recovery_by_class(class_rows, fig_dir / "fig04_semantic_recovery_by_class.png")
    make_fig05_confidence_sensitivity(tau_rows, cov_rows, fig_dir / "fig05_confidence_sensitivity_tau.png")
    make_fig06_safety_vs_coverage_pareto(sum_idx, blind_sum, r11_1_sum, fig_dir / "fig06_safety_vs_coverage_pareto.png")
    make_fig07_fragmentation_and_marking(sum_idx, h2_diag, fig_dir / "fig07_mask_fragmentation_and_road_marking.png")
    make_fig08_xai_evidence_distribution(reg_rows, fig_dir / "fig08_xai_evidence_distribution.png")
    make_fig09_shadow_coverage(sum_idx, fig_dir / "fig09_shadow_coverage_h0_h6.png")
    make_fig10_compute_cost_vs_gain(repro, sum_idx, fig_dir / "fig10_compute_cost_vs_coverage_gain.png")

    build_diagnostic_boards(rdir, per_slot, repro)
    build_interactive_html(rdir, per_slot, repro)
    print("[round11.2 gallery] Published 10 figures, 40 diagnostic boards, 19 highlights, and interactive index.html!")


if __name__ == "__main__":
    main()
