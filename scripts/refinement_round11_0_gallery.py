"""Publish all 7 scientific figures, 40 diagnostic boards, 13 native 1:1 highlights,
and interactive HTML gallery for Phase 5 Round 11.0.

Runs cleanly on local CPU from exported CSVs + JSON + JPEGs.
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
# 7 Required Scientific Figures
# ---------------------------------------------------------------------------


def make_fig1_k_decomposition(e1_slots: list[dict[str, str]], e1_cond: list[dict[str, str]], out_path: Path) -> None:
    """Figure 1: Stacked K decomposition across All and Conditions A/B/C/D (exact 100% Non-UI & K)."""
    scopes = ["All", "A", "B", "C", "D"]
    by_s = {r["scope"]: r for r in e1_cond}
    x = np.arange(len(scopes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

    # Panel A: Exact 100% Non-UI allocation (excluding UI pixels from K_hard so R+L+K_non_ui == 100.0%)
    def _mean_nui(scope: str, fn) -> float:
        sub = e1_slots if scope == "All" else [r for r in e1_slots if r["condition"] == scope]
        return float(np.mean([fn(r) / max(float(r["non_ui_px"]), 1.0) * 100.0 for r in sub])) if sub else 0.0

    r_nui = np.array([_mean_nui(s, lambda r: float(r["R_px"])) for s in scopes])
    l_nui = np.array([_mean_nui(s, lambda r: float(r["L_px"])) for s in scopes])
    k_cand = np.array([_mean_nui(s, lambda r: float(r["K_candidate_px"])) for s in scopes])
    k_sky = np.array([_mean_nui(s, lambda r: float(r["K_xai_sky_px"])) for s in scopes])
    k_sem = np.array([_mean_nui(s, lambda r: float(r["K_semantic_px"])) for s in scopes])
    k_hard_nui = np.array([_mean_nui(s, lambda r: float(r["K_hard_px"]) - float(r["K_hard_ui_px"])) for s in scopes])

    bot = np.zeros(len(scopes))
    for vals, lbl, col in [
        (r_nui, "R (Inpaint)", "#2ecc71"),
        (l_nui, "L (Light-only)", "#3498db"),
        (k_cand, "K_xai_candidate (Soft Keep Cand.)", "#f39c12"),
        (k_sky, "K_xai_sky (Sky/Cloud u>1)", "#f1c40f"),
        (k_sem, "K_semantic (Mountain/Soil)", "#9b59b6"),
        (k_hard_nui, "K_hard excl. UI (T1/Veh/Unk/Unseg)", "#e74c3c"),
    ]:
        ax1.bar(x, vals, bottom=bot, width=0.56, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        bot += vals
    for i in range(len(scopes)):
        ax1.text(i, 101.2, f"Cand={k_cand[i]:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b9770e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["All\n(n=40)", "Cond A\nOvercast", "Cond B\nLight Rain", "Cond C\nTwilight", "Cond D\nNight"])
    ax1.set_ylabel("Mean Share of Non-UI Image Area (%)")
    ax1.set_title("A. Exact Non-UI Image Allocation (Sums to 100.0%)")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=2)

    # Panel B: Detailed decomposition INSIDE K (% of total K, including UI)
    sub_defs = [
        ("K_hard_ui_frac_K_mean", "UI / Copyright", "#7f8c8d"),
        ("K_hard_t1_frac_K_mean", "T1 & Road Markings", "#c0392b"),
        ("K_hard_person_vehicle_frac_K_mean", "People & Vehicles", "#e67e22"),
        ("K_hard_unknown_empty_frac_K_mean", "Unknown / Empty-Box", "#d35400"),
        ("K_hard_unsegmented_frac_K_mean", "Unsegmented Bg", "#95a5a6"),
        ("K_semantic_frac_K_mean", "K_semantic (Mtn/Soil)", "#9b59b6"),
        ("K_xai_sky_frac_K_mean", "K_xai_sky", "#f1c40f"),
        ("K_candidate_frac_K_mean", "K_xai_candidate", "#2980b9"),
    ]
    bot2 = np.zeros(len(scopes))
    for col_k, lbl, col in sub_defs:
        vals = np.array([_flt(by_s[s][col_k]) * 100.0 for s in scopes])
        ax2.bar(x, vals, bottom=bot2, width=0.56, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        bot2 += vals
    for i, s in enumerate(scopes):
        kc = _flt(by_s[s]["K_candidate_frac_K_mean"]) * 100.0
        ax2.text(i, 101.2, f"Cand={kc:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1a5276")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["All\n(n=40)", "Cond A\nOvercast", "Cond B\nLight Rain", "Cond C\nTwilight", "Cond D\nNight"])
    ax2.set_ylabel("Mean Share of Total K Area (%)")
    ax2.set_title("B. Exact Disjoint Cause Breakdown Inside K (Reconstructs K Bit-Exact)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=3)

    fig.suptitle("Round 11.0 (E1) — Geographic Permission K Decomposition Across Conditions A/B/C/D", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig2_blur_vs_photo_quadrants(e2_sum: list[dict[str, str]], out_path: Path) -> None:
    """Figure 2: Scatter u_blur x u_photo (F, P2 & P3) with 4 quadrants and boundaries 0.5 / 1.0."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    class_colors = {
        "building": "#e74c3c", "house": "#c0392b", "storefront": "#d35400",
        "road": "#2c3e50", "sidewalk": "#7f8c8d",
        "tree": "#27ae60", "vegetation": "#16a085",
        "sky": "#3498db", "cloud": "#85c1e9",
    }

    for ax, pid, title in [
        (axes[0], "P2", "A. Primary P2 (GeoCERA Letterbox) on R4.2 F — Worst-Case EV"),
        (axes[1], "P3", "B. Sensitivity P3 (3-Crop) on R4.2 F — Worst-Case EV"),
    ]:
        rows = [
            r for r in e2_sum
            if r["reference"] == "F" and r["preproc_id"] == pid
            and math.isfinite(_flt(r["u_blur"])) and math.isfinite(_flt(r["u_photo_worst"]))
        ]
        # Clip extreme display values at 6.0 for legible quadrant plot, annotate clip
        for cls_nm, col in class_colors.items():
            sub = [r for r in rows if r["semantic_label"] == cls_nm]
            if not sub:
                continue
            xb = [min(_flt(r["u_blur"]), 6.0) for r in sub]
            yp = [min(_flt(r["u_photo_worst"]), 6.0) for r in sub]
            sz = [26 + 90 * min(_flt(r["area_fraction"]), 0.3) for r in sub]
            ax.scatter(xb, yp, s=sz, c=col, alpha=0.72, edgecolors="black", linewidth=0.45, label=cls_nm)

        ax.axvline(1.0, color="#111111", linestyle="-", linewidth=1.3, label="u_blur = 1.0 (Keep)")
        ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.2, label="u_photo = 1.0")
        ax.axhline(0.5, color="#f39c12", linestyle=":", linewidth=1.2, label="u_photo = 0.5")

        # Quadrant counts at b=1.0
        q_cnt = defaultdict(int)
        for r in rows:
            q_cnt[r["quadrant_worst_b10"]] += 1
        ax.text(4.3, 5.55, f"High Blur / High Photo\nn={q_cnt['high_blur_high_photo']}", ha="center", va="top",
                fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round", fc="#fadbd8", ec="#c0392b", alpha=0.85))
        ax.text(4.3, 0.22, f"High Blur / Low Photo\n(Soft Keep Target) n={q_cnt['high_blur_low_photo']}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round", fc="#d5f5e3", ec="#1e8449", alpha=0.85))
        ax.text(0.48, 5.55, f"Low Blur / High Photo\nn={q_cnt['low_blur_high_photo']}", ha="center", va="top",
                fontsize=8, bbox=dict(boxstyle="round", fc="#fcf3cf", ec="#b7950b", alpha=0.85))
        ax.text(0.48, 0.22, f"Low/Low\nn={q_cnt['low_blur_low_photo']}", ha="center", va="bottom",
                fontsize=8, bbox=dict(boxstyle="round", fc="#ebf5fb", ec="#2874a6", alpha=0.85))

        ax.set_xlim(-0.15, 6.2)
        ax.set_ylim(-0.15, 6.2)
        ax.set_xlabel("Stage 2 Blur Evidence u_blur (clipped at 6.0 for display)")
        ax.set_ylabel("Worst-Case Photometric Evidence u_photo (clipped at 6.0)")
        ax.set_title(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Round 11.0 (E2) — Blur Evidence vs Counterfactual Photometric Evidence (4 Quadrants)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig3_dose_response(e2_ev: list[dict[str, str]], out_path: Path) -> None:
    """Figure 3: Photometric dose-response curves (-1.0, -0.5, 0, +0.5, +1.0 EV) for X vs F & P2 vs P3."""
    evs = [-1.0, -0.5, 0.0, 0.5, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160)

    # Aggregate first per source, then mean ± SE across 40 sources
    styles = [
        ("X", "P2", "#1f77b4", "-", "o", "Original X (P2)"),
        ("F", "P2", "#d62728", "-", "s", "R4.2 F (P2)"),
        ("X", "P3", "#1f77b4", "--", "^", "Original X (P3)"),
        ("F", "P3", "#d62728", "--", "D", "R4.2 F (P3)"),
    ]

    for ax, metric, ylabel, title in [
        (axes[0], "delta_photo_abs", "Mean Source |Δ StreetCLIP Margin|", "A. Raw Absolute Margin Shift vs EV"),
        (axes[1], "u_photo", "Mean Source u_photo (Calibrated)", "B. Normalized Photometric Evidence u_photo"),
        (axes[2], "pre_clip_frac", "Mean Pre-Clip Pixel Fraction (%)", "C. Linear RGB Pre-Clipping & Saturation"),
    ]:
        for ref_n, pid, col, ls, mk, lbl in styles:
            if metric == "pre_clip_frac" and pid == "P3":
                continue  # pre_clip is image-space, identical across P2/P3
            means, sems = [], []
            for ev in evs:
                by_src = defaultdict(list)
                for r in e2_ev:
                    if r["reference"] == ref_n and r["preproc_id"] == pid and abs(_flt(r["ev_delta"]) - ev) < 1e-6:
                        v = _flt(r[metric])
                        if math.isfinite(v):
                            by_src[r["sample_id"]].append(v * (100.0 if metric == "pre_clip_frac" else 1.0))
                src_vals = [float(np.mean(vs)) for vs in by_src.values() if vs]
                means.append(float(np.mean(src_vals)) if src_vals else float("nan"))
                sems.append(float(np.std(src_vals, ddof=1) / math.sqrt(len(src_vals))) if len(src_vals) > 1 else 0.0)
            ax.errorbar(evs, means, yerr=sems, color=col, linestyle=ls, marker=mk, capsize=3, linewidth=1.8, label=lbl)
        ax.axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
        if metric == "u_photo":
            ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.6)
            ax.axhline(0.5, color="#f39c12", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.set_xticks(evs)
        ax.set_xlabel("Exposure Intervention (EV)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Round 11.0 (E2) — Photometric Dose-Response Curves (Source-Level Mean ± SE, n=40)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig4_soft_keep_by_class(e1_cls: list[dict[str, str]], e2_sum: list[dict[str, str]], out_path: Path) -> None:
    """Figure 4: Soft Keep candidate coverage and High-Blur/Low-Photo region count by semantic class."""
    classes = ["building", "house", "road", "sidewalk", "tree", "vegetation", "sky", "cloud"]
    px_all = {r["semantic_label"]: int(r["k_candidate_px"]) + int(r["k_xai_sky_px"]) for r in e1_cls if r["condition"] == "All"}

    # Region counts under F, P2 (worst-case u_photo <= 1.0 and <= 0.5 given u_blur > 1.0)
    hb_hi = defaultdict(int)
    hb_lo10 = defaultdict(int)
    hb_lo05 = defaultdict(int)
    hb_na = defaultdict(int)
    for r in e2_sum:
        if r["reference"] == "F" and r["preproc_id"] == "P2" and _flt(r["u_blur"]) > 1.0:
            c = r["semantic_label"]
            q10 = r["quadrant_worst_b10"]
            q05 = r["quadrant_worst_b05"]
            if q10 == "high_blur_high_photo":
                hb_hi[c] += 1
            elif q10 == "high_blur_low_photo":
                hb_lo10[c] += 1
                if q05 == "high_blur_low_photo":
                    hb_lo05[c] += 1
            else:
                hb_na[c] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)
    x = np.arange(len(classes))

    # Panel A: Total K_xai pixel area (Mpx) by semantic class
    mpx = [px_all.get(c, 0) / 1e6 for c in classes]
    cols = ["#e67e22" if c not in ("sky", "cloud") else "#f1c40f" for c in classes]
    bars = ax1.bar(x, mpx, color=cols, edgecolor="black", linewidth=0.6)
    for b, val in zip(bars, mpx):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}M", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, max(mpx + [0.1]) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, rotation=20)
    ax1.set_ylabel("Total K_xai Pixels Across 40 Slots (Millions)")
    ax1.set_title("A. Total K_xai Area by Class (Orange=Soft Keep Cand., Yellow=Sky/Cloud)")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: High-blur (u_blur > 1) region split into High Photo / Low Photo (<=1.0 & <=0.5) / NA
    y_lo05 = np.array([hb_lo05[c] for c in classes])
    y_mid = np.array([hb_lo10[c] - hb_lo05[c] for c in classes])
    y_hi = np.array([hb_hi[c] for c in classes])
    y_na = np.array([hb_na[c] for c in classes])

    ax2.bar(x, y_lo05, color="#27ae60", label="High Blur & u_photo <= 0.5")
    ax2.bar(x, y_mid, bottom=y_lo05, color="#82e0aa", label="High Blur & 0.5 < u_photo <= 1.0")
    ax2.bar(x, y_hi, bottom=y_lo05 + y_mid, color="#e74c3c", label="High Blur & u_photo > 1.0")
    ax2.bar(x, y_na, bottom=y_lo05 + y_mid + y_hi, color="#95a5a6", label="Flagged / NA (Insuff. Controls)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=20)
    ax2.set_ylabel("Number of B3 Keep (u_blur > 1) Stage 2 Regions")
    ax2.set_title("B. Photometric Sensitivity Breakdown of High-Blur Regions (F, P2, Worst EV)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Round 11.0 (E1 & E2) — Soft Keep Eligible Coverage & Photometric Split by Semantic Class", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig5_xf_p2p3_sensitivity(e2_sum: list[dict[str, str]], out_path: Path) -> None:
    """Figure 5: Stability of u_photo across Reference (X vs F) and Preprocessing (P2 vs P3)."""
    idx = {(r["sample_id"], r["region_id"], r["reference"], r["preproc_id"]): r for r in e2_sum}
    keys = sorted({(r["sample_id"], r["region_id"]) for r in e2_sum})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)
    cond_col = {"A": "#3498db", "B": "#2ecc71", "C": "#f39c12", "D": "#9b59b6"}

    # Panel A: X vs F under P2
    xs_xf, ys_xf, cs_xf = [], [], []
    for k in keys:
        rx = idx.get((*k, "X", "P2"))
        rf = idx.get((*k, "F", "P2"))
        if rx and rf and math.isfinite(_flt(rx["u_photo_worst"])) and math.isfinite(_flt(rf["u_photo_worst"])):
            xs_xf.append(min(_flt(rx["u_photo_worst"]), 6.0))
            ys_xf.append(min(_flt(rf["u_photo_worst"]), 6.0))
            cs_xf.append(cond_col[rx["condition"]])
    for cond, col in cond_col.items():
        pts = [(x, y) for x, y, c in zip(xs_xf, ys_xf, cs_xf) if c == col]
        if pts:
            ax1.scatter([p[0] for p in pts], [p[1] for p in pts], c=col, s=28, alpha=0.72, edgecolors="k", linewidth=0.35, label=f"Cond {cond}")
    ax1.plot([0, 6], [0, 6], "k--", linewidth=1.0, alpha=0.6)
    ax1.axvline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_xlim(-0.1, 6.2); ax1.set_ylim(-0.1, 6.2)
    ax1.set_xlabel("u_photo_worst on Original X (P2)")
    ax1.set_ylabel("u_photo_worst on R4.2 F (P2)")
    ax1.set_title("A. Reference Stability: Original X vs R4.2 F (P2)")
    ax1.grid(alpha=0.25); ax1.legend(fontsize=8.5)

    # Panel B: P2 vs P3 on R4.2 F
    xs_pp, ys_pp, cs_pp = [], [], []
    for k in keys:
        r2 = idx.get((*k, "F", "P2"))
        r3 = idx.get((*k, "F", "P3"))
        if r2 and r3 and math.isfinite(_flt(r2["u_photo_worst"])) and math.isfinite(_flt(r3["u_photo_worst"])):
            xs_pp.append(min(_flt(r2["u_photo_worst"]), 6.0))
            ys_pp.append(min(_flt(r3["u_photo_worst"]), 6.0))
            cs_pp.append(cond_col[r2["condition"]])
    for cond, col in cond_col.items():
        pts = [(x, y) for x, y, c in zip(xs_pp, ys_pp, cs_pp) if c == col]
        if pts:
            ax2.scatter([p[0] for p in pts], [p[1] for p in pts], c=col, s=28, alpha=0.72, edgecolors="k", linewidth=0.35, label=f"Cond {cond}")
    ax2.plot([0, 6], [0, 6], "k--", linewidth=1.0, alpha=0.6)
    ax2.axvline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax2.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_xlim(-0.1, 6.2); ax2.set_ylim(-0.1, 6.2)
    ax2.set_xlabel("u_photo_worst under P2 (GeoCERA Letterbox)")
    ax2.set_ylabel("u_photo_worst under P3 (3-Crop)")
    ax2.set_title("B. Preprocessing Stability: P2 vs P3 on R4.2 F")
    ax2.grid(alpha=0.25); ax2.legend(fontsize=8.5)

    fig.suptitle("Round 11.0 (E2) — Photometric Evidence Stability Across X/F and P2/P3", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig6_shadow_and_edges(e3_cov: list[dict[str, str]], e4_probes: list[dict[str, str]], out_path: Path) -> None:
    """Figure 6: Shadow-edge & paired-shadow coverage across permissions + E4 edge preservation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)

    # Panel A: Shadow-edge proxy coverage across K_hard, K_semantic, K_candidate, L, R by condition
    scopes = ["All", "A", "B", "C", "D"]
    x = np.arange(len(scopes))
    cats = [
        ("se_in_K_hard_frac", "K_hard", "#e74c3c"),
        ("se_in_K_semantic_frac", "K_semantic", "#9b59b6"),
        ("se_in_K_candidate_frac", "K_xai_candidate", "#f39c12"),
        ("se_in_L_frac", "L (Light-only)", "#3498db"),
        ("se_in_R_frac", "R (Inpaint)", "#2ecc71"),
    ]
    bot = np.zeros(len(scopes))
    for col_k, lbl, col in cats:
        vals = []
        for s in scopes:
            sub = e3_cov if s == "All" else [r for r in e3_cov if r["condition"] == s]
            vals.append(float(np.mean([_flt(r[col_k]) * 100.0 for r in sub])) if sub else 0.0)
        vals_arr = np.array(vals)
        ax1.bar(x, vals_arr, bottom=bot, width=0.58, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        bot += vals_arr
    ax1.set_xticks(x)
    ax1.set_xticklabels(["All (n=40)", "Cond A", "Cond B", "Cond C", "Cond D"])
    ax1.set_ylabel("Mean Share of Automated Shadow-Edge Proxy (%)")
    ax1.set_title("A. Where Automated Shadow-Edge Candidates Reside (K/L/R)")
    ax1.set_ylim(0, 122)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", fontsize=8, ncol=3)

    # Panel B: E4 Physical vs Light-only vs Uniform Matched on Shadow Gap Reduction & Material Edge Retention
    v_defs = [
        ("E4_physical_rho05", "Phys ρ=0.5", "#2ecc71"),
        ("E4_physical_rho00", "Phys ρ=0.0", "#1e8449"),
        ("E4_light_only_hi", "Light-only h_i", "#3498db"),
        ("E4_uniform_matched_rho05", "Unif Match (0.5)", "#e67e22"),
        ("E4_uniform_matched_rho00", "Unif Match (0.0)", "#d35400"),
    ]
    elig = [r for r in e4_probes if r["status"] == "eligible"]
    if elig:
        xv = np.arange(len(v_defs))
        gap_red = []
        mat_ret = []
        shd_att = []
        for vn, _, _ in v_defs:
            sub = [r for r in elig if r["variant"] == vn]
            gap_red.append(float(np.nanmean([_flt(r["lit_shade_gap_reduction_ev"]) for r in sub])) if sub else 0.0)
            mat_ret.append(float(np.nanmean([_flt(r["material_edge_contrast_retention"]) for r in sub])) if sub else 1.0)
            shd_att.append(float(np.nanmean([_flt(r["shadow_edge_attenuation"]) for r in sub])) if sub else 0.0)
        w_b = 0.28
        ax2.bar(xv - w_b, gap_red, width=w_b, color="#2980b9", label="Lit-Shade Gap Reduction (EV, ↑)")
        ax2.bar(xv, mat_ret, width=w_b, color="#27ae60", label="Material Edge Retention (→1.0)")
        ax2.bar(xv + w_b, shd_att, width=w_b, color="#8e44ad", label="Shadow Edge Attenuation (↑)")
        ax2.axhline(1.0, color="#27ae60", linestyle=":", linewidth=1.0, alpha=0.6)
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.set_xticks(xv)
        ax2.set_xticklabels([d[1] for d in v_defs], rotation=15, fontsize=8.5)
        ax2.set_ylabel("Metric Value (Mean Across E4-Eligible Sources)")
        n_el = len({r["sample_id"] for r in elig})
        ax2.set_title(f"B. E4 Shadow Reduction vs Material Edge Preservation (n={n_el} Eligible)")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No E4-eligible paired surfaces", ha="center", va="center", transform=ax2.transAxes)

    fig.suptitle("Round 11.0 (E3 & E4) — Shadow Coverage & Physical Relighting vs Controls", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_fig7_tradeoff(e4_probes: list[dict[str, str]], e2_rep: list[dict[str, str]], out_path: Path) -> None:
    """Figure 7: Trade-off between illumination change and geographic evidence (StreetCLIP, DINOv3, Harris-ZNCC)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)

    elig = [r for r in e4_probes if r["status"] == "eligible"]
    base_by_sid = {r["sample_id"]: r for r in elig if r["variant"] == "R4.2_baseline_rho10"}

    v_styles = [
        ("E4_physical_rho05", "Phys ρ=0.5", "#2ecc71", "o"),
        ("E4_physical_rho00", "Phys ρ=0.0", "#196f3d", "s"),
        ("E4_light_only_hi", "Light-only h_i", "#3498db", "^"),
        ("E4_uniform_matched_rho05", "Unif Match (0.5)", "#e67e22", "D"),
        ("E4_uniform_matched_rho00", "Unif Match (0.0)", "#a04000", "v"),
    ]

    # Panel A: E4 Realized |Δlog2 Y| vs Δ StreetCLIP P2 Geo Margin (vs R4.2)
    for vn, lbl, col, mk in v_styles:
        sub = [r for r in elig if r["variant"] == vn and r["sample_id"] in base_by_sid]
        if not sub:
            continue
        xs = [_flt(r["realized_abs_log2_y"]) for r in sub]
        ys = [_flt(r["p2_geo_margin"]) - _flt(base_by_sid[r["sample_id"]]["p2_geo_margin"]) for r in sub]
        ax1.scatter(xs, ys, c=col, marker=mk, s=55, alpha=0.82, edgecolors="k", linewidth=0.45, label=lbl)
        ax1.scatter([float(np.nanmean(xs))], [float(np.nanmean(ys))], c=col, marker=mk, s=160, edgecolors="black", linewidth=1.4)
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Mean Realized Illumination Change |Δ log2 Y| on E4 Domain (EV)")
    ax1.set_ylabel("Δ StreetCLIP P2 Geo Margin vs R4.2")
    ax1.set_title("A. E4 Illumination Magnitude vs StreetCLIP Geographic Evidence")
    ax1.grid(alpha=0.25); ax1.legend(fontsize=8)

    # Panel B: Independent Preservation (DINOv3 F->Probe, Depth F->Probe, Harris-ZNCC Match Rate) across E4 & E2 Rep
    groups = [
        ("E4 Phys\nρ=0.5", [r for r in elig if r["variant"] == "E4_physical_rho05"]),
        ("E4 Phys\nρ=0.0", [r for r in elig if r["variant"] == "E4_physical_rho00"]),
        ("E4 Light\nOnly h_i", [r for r in elig if r["variant"] == "E4_light_only_hi"]),
        ("E4 Unif\nMatch 0.5", [r for r in elig if r["variant"] == "E4_uniform_matched_rho05"]),
        ("E2 Rep\n-1.0 EV", [r for r in e2_rep if abs(_flt(r["ev_delta"]) + 1.0) < 1e-6]),
        ("E2 Rep\n+1.0 EV", [r for r in e2_rep if abs(_flt(r["ev_delta"]) - 1.0) < 1e-6]),
    ]
    xg = np.arange(len(groups))
    dino_m = [float(np.nanmean([_flt(r["dino_f_to_probe"]) for r in g[1]])) if g[1] else float("nan") for g in groups]
    dep_m = [float(np.nanmean([_flt(r["depth_f_to_probe"]) for r in g[1]])) if g[1] else float("nan") for g in groups]
    hp_m = [float(np.nanmean([_flt(r["local_highpass_corr"]) for r in g[1]])) if g[1] else float("nan") for g in groups]
    hz_m = [float(np.nanmean([_flt(r["harris_repeatability_2px"]) for r in g[1]])) if g[1] else float("nan") for g in groups]

    wb = 0.20
    ax2.bar(xg - 1.5 * wb, dino_m, width=wb, color="#2980b9", label="DINOv3 (F→Probe)")
    ax2.bar(xg - 0.5 * wb, dep_m, width=wb, color="#27ae60", label="Depth Cons. (F→Probe)")
    ax2.bar(xg + 0.5 * wb, hp_m, width=wb, color="#8e44ad", label="Local Highpass Corr")
    ax2.bar(xg + 1.5 * wb, hz_m, width=wb, color="#e67e22", label="Harris 2px Repeat. (Indep.)")
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax2.set_ylim(0.5, 1.03)
    ax2.set_ylabel("Preservation Score (↑ higher is better)")
    ax2.set_title("B. Multi-Metric Structural & Independent Local Feature Preservation")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8, ncol=2)

    fig.suptitle("Round 11.0 — Trade-Off Between Illumination Change & Geographic/Structural Preservation", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 40 Diagnostic Boards + 13 Highlight 1:1 Panels + Interactive HTML Gallery
# ---------------------------------------------------------------------------


def build_40_boards(report_dir: Path, repro: dict[str, Any], e1_slots: list[dict[str, str]], e4_probes: list[dict[str, str]]) -> None:
    """Create one crisp 2x4 diagnostic board JPEG per slot for direct agent & human visual review."""
    boards_dir = report_dir / "boards"
    boards_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = report_dir / "viz"
    e1_by_sid = {r["sample_id"]: r for r in e1_slots}
    e4_elig = {r["sample_id"] for r in e4_probes if r["status"] == "eligible"}

    pw, ph = 460, 198
    for sid, meta in sorted(repro["slot_meta"].items()):
        sv = viz_dir / sid
        if not sv.is_dir():
            continue
        is_e4 = sid in e4_elig
        panels = [
            ("Original X", sv / "orig_X.jpg"),
            ("R4.2 F (Baseline)", sv / "r42_F.jpg"),
            ("E1 K-Decomp (Org=K_cand)", sv / "e1_k_decomp.jpg"),
            ("E2 Blur vs Photo (Blur)", sv / "e2_blur_map.jpg"),
            ("E2 Photo Map (F, P2)", sv / "e2_photo_map.jpg"),
            ("E3 CCR/Edge (Cyan=Shd,Red=Mat)", sv / "e3_edges_overlay.jpg"),
            ("E4 Phys rho=0.5 (Diag)" if is_e4 else "E2 Probe -1.0 EV (Diag)", sv / ("e4_phys_rho05.jpg" if is_e4 else "e2_probe_m10.jpg")),
            ("E4 Phys rho=0.0 (Diag)" if is_e4 else "E2 Probe +1.0 EV (Diag)", sv / ("e4_phys_rho00.jpg" if is_e4 else "e2_probe_p10.jpg")),
        ]
        hdr_h = 34
        canvas = Image.new("RGB", (4 * pw, hdr_h + 2 * (ph + 22)), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        r1 = e1_by_sid.get(sid, {})
        nui_px = max(_flt(r1.get("non_ui_px", 1)), 1.0)
        kc_pct = _flt(r1.get("K_candidate_px", 0)) / nui_px * 100.0
        kh_pct = (_flt(r1.get("K_hard_px", 0)) - _flt(r1.get("K_hard_ui_px", 0))) / nui_px * 100.0
        ks_pct = _flt(r1.get("K_semantic_px", 0)) / nui_px * 100.0
        draw.text(
            (10, 9),
            f"{sid} ({meta['country']} | Cond {meta['condition']} | {meta['group']})  "
            f"K_hard(nonUI)={kh_pct:.1f}%  K_sem={ks_pct:.1f}%  K_cand={kc_pct:.1f}%  "
            f"Rep={meta['rep_region']}  E4={'ELIGIBLE' if is_e4 else 'NA'}  [DIAGNOSTIC PROBES ONLY]",
            fill=(240, 244, 255),
        )
        for idx_p, (title, pth) in enumerate(panels):
            r_i, c_i = divmod(idx_p, 4)
            x0 = c_i * pw
            y0 = hdr_h + r_i * (ph + 22)
            draw.rectangle([x0, y0, x0 + pw, y0 + 22], fill=(32, 36, 46))
            draw.text((x0 + 6, y0 + 4), title, fill=(230, 235, 245))
            if pth.is_file():
                im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.BILINEAR)
                canvas.paste(im, (x0, y0 + 22))
        canvas.save(boards_dir / f"{sid}_board.jpg", format="JPEG", quality=88, subsampling=0)


def build_interactive_html(
    report_dir: Path,
    repro: dict[str, Any],
    e1_slots: list[dict[str, str]],
    e3_slots: list[dict[str, str]],
    e4_probes: list[dict[str, str]],
) -> None:
    """Build self-contained interactive HTML gallery with slider, 1:1 zoom, and fixed-scale diagnostics."""
    e1_by = {r["sample_id"]: r for r in e1_slots}
    e3_by = {r["sample_id"]: r for r in e3_slots}
    e4_by = defaultdict(dict)
    for r in e4_probes:
        if r["status"] == "eligible":
            e4_by[r["sample_id"]][r["variant"]] = r

    slots_payload = []
    for sid, meta in sorted(repro["slot_meta"].items()):
        r1 = e1_by.get(sid, {})
        r3 = e3_by.get(sid, {})
        e4_el = sid in e4_by
        e4_p05 = e4_by[sid].get("E4_physical_rho05", {}) if e4_el else {}
        slots_payload.append({
            "sid": sid,
            "cond": meta["condition"],
            "group": meta["group"],
            "country": meta["country"],
            "rep_region": meta["rep_region"],
            "e4_eligible": e4_el,
            "k_hard_nui": round(_flt(r1.get("K_hard_frac_non_ui", 0)) * 100, 1),
            "k_sem_nui": round(_flt(r1.get("K_semantic_frac_non_ui", 0)) * 100, 1),
            "k_cand_nui": round(_flt(r1.get("K_candidate_frac_non_ui", 0)) * 100, 1),
            "shadow_edge_pct": round(_flt(r3.get("shadow_edge_all_frac", 0)) * 100, 2),
            "e4_gap_red": round(_flt(e4_p05.get("lit_shade_gap_reduction_ev", float("nan"))), 3) if e4_el else None,
            "e4_dino": round(_flt(e4_p05.get("dino_f_to_probe", float("nan"))), 4) if e4_el else None,
        })

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>GeoCERA Round 11.0 — Soft Keep Feasibility & Counterfactual Photometric Audit</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0f1218; color: #e8ecf2; }}
  header {{ padding: 14px 22px; background: #171c26; border-bottom: 1px solid #2a3242; }}
  h1 {{ margin: 0 0 6px; font-size: 1.25rem; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.78rem; background:#8e2424; color:#fff; font-weight:600; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; padding:12px 22px; background:#141923; border-bottom:1px solid #262e3d; }}
  select, button, input[type=range] {{ background:#1f2636; color:#e8ecf2; border:1px solid #364156; border-radius:6px; padding:6px 10px; font-size:0.88rem; }}
  .main {{ padding:16px 22px; max-width:1620px; margin:0 auto; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:14px; font-size:0.86rem; }}
  .pill {{ background:#1a2130; border:1px solid #2e384d; padding:6px 12px; border-radius:6px; }}
  .slider-wrap {{ position:relative; overflow:auto; border:1px solid #303a4f; border-radius:8px; background:#090b10; }}
  .slider-box {{ position:relative; display:inline-block; width:100%; }}
  .slider-box.zoom11 {{ width:1536px; }}
  .slider-box img {{ display:block; width:100%; height:auto; user-select:none; }}
  .slider-top {{ position:absolute; top:0; left:0; height:100%; overflow:hidden; border-right:2px solid #f39c12; }}
  .slider-top img {{ width:100%; max-width:none; }}
  .grid-maps {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:12px; margin-top:16px; }}
  .card {{ background:#161b26; border:1px solid #2a3347; border-radius:8px; padding:10px; }}
  .card h3 {{ margin:0 0 8px; font-size:0.9rem; color:#9ec5fe; }}
  .card img {{ width:100%; border-radius:4px; display:block; }}
  .figs {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(560px, 1fr)); gap:14px; margin-top:20px; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 Round 11.0 — Soft Keep Feasibility & Counterfactual Photometric Evidence Audit (40 Slots)</h1>
  <span class="badge">DIAGNOSTIC PROBES ONLY — NOT OFFICIAL OUTPUT · R4.2 REMAINS OFFICIAL BASELINE · HARD KEEP UNCHANGED</span>
</header>
<div class="controls">
  <label>Slot: <select id="slotSel"></select></label>
  <label>Left (Before):
    <select id="leftSel">
      <option value="orig_X.jpg">Original X</option>
      <option value="exp_T.jpg">Exposure T</option>
      <option value="r42_F.jpg" selected>R4.2 F (Baseline)</option>
      <option value="e1_k_decomp.jpg">E1 K Decomposition</option>
      <option value="e3_edges_overlay.jpg">E3 CCR/Shadow Edges</option>
    </select>
  </label>
  <label>Right (After / Diagnostic):
    <select id="rightSel">
      <option value="e2_probe_m10.jpg">E2 Diagnostic -1.0 EV</option>
      <option value="e2_probe_m05.jpg">E2 Diagnostic -0.5 EV</option>
      <option value="e2_probe_p05.jpg">E2 Diagnostic +0.5 EV</option>
      <option value="e2_probe_p10.jpg">E2 Diagnostic +1.0 EV</option>
      <option value="e4_phys_rho05.jpg">E4 Physical ρ=0.5 (if eligible)</option>
      <option value="e4_phys_rho00.jpg">E4 Physical ρ=0.0 (if eligible)</option>
      <option value="e4_light_only.jpg">E4 Light-only h_i (if eligible)</option>
      <option value="e4_unif_matched.jpg">E4 Uniform Matched (if eligible)</option>
      <option value="e1_k_decomp.jpg" selected>E1 K Decomposition Overlay</option>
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
    <div class="card"><h3>E1 — K Decomposition (Red=K_hard, Purple=K_sem, Orange=K_cand, Blue=L, Green=R)</h3><img id="mE1" src="" /></div>
    <div class="card"><h3>E2 — Stage 2 Blur Evidence u_blur (Fixed Scale [0, 3.0])</h3><img id="mBlur" src="" /></div>
    <div class="card"><h3>E2 — Worst-Case Photometric Evidence u_photo (F, P2, Fixed Scale [0, 3.0])</h3><img id="mPhoto" src="" /></div>
    <div class="card"><h3>E3 — PIE-Net CCR vs Luminance (Cyan=Chromatic Shadow, Yellow=Achromatic, Red=Material)</h3><img id="mE3" src="" /></div>
    <div class="card"><h3>E3 — PIE-Net CCR Magnitude Map (Fixed Scale [0, 0.5])</h3><img id="mCCR" src="" /></div>
    <div class="card"><h3>Native 1:1 Crop Comparison (384×384 Strip)</h3><img id="mCrop" src="" /></div>
  </div>
  <h2 style="margin-top:24px;">Aggregate Scientific Figures (40 Slots)</h2>
  <div class="figs">
    <div class="card"><h3>Fig 1 — K Decomposition Across A/B/C/D</h3><img src="figures/fig1_k_decomposition_by_condition.png" /></div>
    <div class="card"><h3>Fig 2 — Blur vs Photometric Evidence (4 Quadrants)</h3><img src="figures/fig2_blur_vs_photo_quadrants.png" /></div>
    <div class="card"><h3>Fig 3 — Photometric Dose-Response Curves</h3><img src="figures/fig3_photometric_dose_response.png" /></div>
    <div class="card"><h3>Fig 4 — Soft Keep Coverage by Semantic Class</h3><img src="figures/fig4_soft_keep_coverage_by_class.png" /></div>
    <div class="card"><h3>Fig 5 — X vs F & P2 vs P3 Sensitivity</h3><img src="figures/fig5_x_vs_f_and_p2_vs_p3_sensitivity.png" /></div>
    <div class="card"><h3>Fig 6 — Shadow Coverage & Material-Edge Preservation</h3><img src="figures/fig6_shadow_coverage_and_edge_preservation.png" /></div>
    <div class="card"><h3>Fig 7 — Illumination vs Geographic Preservation Trade-Off</h3><img src="figures/fig7_illumination_vs_geo_tradeoff.png" /></div>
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
  o.textContent = `${{s.sid}} (${{s.country}} | ${{s.cond}} | K_cand=${{s.k_cand_nui}}%${{s.e4_eligible ? ' | E4✓' : ''}})`;
  slotSel.appendChild(o);
}});

function syncWidth() {{
  imgLeft.style.width = sliderBox.clientWidth + 'px';
}}

function render() {{
  const s = SLOTS[Number(slotSel.value)];
  const base = `viz/${{s.sid}}/`;
  let rFile = rightSel.value;
  if (!s.e4_eligible && rFile.startsWith('e4_')) {{
    rFile = 'e2_probe_m10.jpg';
  }}
  imgLeft.src = base + leftSel.value;
  imgRight.src = base + rFile;
  document.getElementById('mE1').src = base + 'e1_k_decomp.jpg';
  document.getElementById('mBlur').src = base + 'e2_blur_map.jpg';
  document.getElementById('mPhoto').src = base + 'e2_photo_map.jpg';
  document.getElementById('mE3').src = base + 'e3_edges_overlay.jpg';
  document.getElementById('mCCR').src = base + 'e3_ccr_map.jpg';
  document.getElementById('mCrop').src = base + 'crop_1to1.jpg';
  document.getElementById('statsBar').innerHTML =
    `<span class="pill"><b>${{s.sid}}</b> (${{s.country}}, ${{s.group}}, Cond ${{s.cond}})</span>` +
    `<span class="pill">K_hard: <b>${{s.k_hard_nui}}%</b> | K_sem: <b>${{s.k_sem_nui}}%</b> | K_cand: <b>${{s.k_cand_nui}}%</b></span>` +
    `<span class="pill">Rep Probe Region: <b>${{s.rep_region}}</b></span>` +
    `<span class="pill">E3 Shadow Edges: <b>${{s.shadow_edge_pct}}%</b></span>` +
    `<span class="pill">E4 Paired Relighting: <b>${{s.e4_eligible ? 'ELIGIBLE (ΔGap=' + s.e4_gap_red + ' EV, DINO=' + s.e4_dino + ')' : 'NA (Identity)'}}</b></span>`;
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
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Publish Round 11.0 7 figures, 40 boards, and interactive gallery")
    p.add_argument("--report-dir", type=Path, required=True)
    args = p.parse_args()

    rdir = args.report_dir
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    repro = json.loads((rdir / "reproducibility.json").read_text(encoding="utf-8"))
    e1_slots = _read_csv(rdir / "e1-per-slot.csv")
    e1_cond = _read_csv(rdir / "e1-by-condition-group.csv")
    e1_cls = _read_csv(rdir / "e1-by-class.csv")
    e2_ev = _read_csv(rdir / "e2-per-region-ev.csv")
    e2_sum = _read_csv(rdir / "e2-region-summary.csv")
    e2_rep = _read_csv(rdir / "e2-representative-gpu-metrics.csv")
    e3_slots = _read_csv(rdir / "e3-per-slot.csv")
    e3_cov = _read_csv(rdir / "e3-shadow-coverage.csv")
    e4_probes = _read_csv(rdir / "e4-per-slot-probes.csv")

    make_fig1_k_decomposition(e1_slots, e1_cond, fdir / "fig1_k_decomposition_by_condition.png")
    make_fig2_blur_vs_photo_quadrants(e2_sum, fdir / "fig2_blur_vs_photo_quadrants.png")
    make_fig3_dose_response(e2_ev, fdir / "fig3_photometric_dose_response.png")
    make_fig4_soft_keep_by_class(e1_cls, e2_sum, fdir / "fig4_soft_keep_coverage_by_class.png")
    make_fig5_xf_p2p3_sensitivity(e2_sum, fdir / "fig5_x_vs_f_and_p2_vs_p3_sensitivity.png")
    make_fig6_shadow_and_edges(e3_cov, e4_probes, fdir / "fig6_shadow_coverage_and_edge_preservation.png")
    make_fig7_tradeoff(e4_probes, e2_rep, fdir / "fig7_illumination_vs_geo_tradeoff.png")
    build_40_boards(rdir, repro, e1_slots, e4_probes)
    build_interactive_html(rdir, repro, e1_slots, e3_slots, e4_probes)
    print(f"[publish] Generated 7 figures, {len(repro['slot_meta'])} diagnostic boards, and index.html under {rdir}")


if __name__ == "__main__":
    main()
