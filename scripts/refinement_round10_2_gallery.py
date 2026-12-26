"""Local figure & interactive HTML gallery publisher for Phase 5 Round 10.2:
StreetCLIP Preprocessing Audit & Spatial Coverage Validation.

Generates all 7 required scientific figures:
  1. fig1_model_inputs_p0_p1_p2_p3.png          — Original vs actual model inputs P0/P1/P2/P3 (D08 s1 & D09 s1)
  2. fig2_native_fov_and_edit_masks.png         — Native FOV overlays & edit masks inside/outside P0 (D01,D04,D06,D08,D09)
  3. fig3_d08_d09_center_crop_failure.png       — D08 s1 & D09 s1 center-crop blindness failure visual + metric comparison
  4. fig4_coverage_vs_metric_sensitivity.png    — Edit energy coverage vs |Delta StreetCLIP| & blindness breakdown
  5. fig5_variant_ranking_comparison.png        — Variant paired deltas & ranking comparison across P0/P1/P2/P3
  6. fig6_cross_round_candidate_comparison.png  — Cross-round P0 vs P2 candidates (Cond A A8.2, Cond B R9.1, Cond C R7.2/R8.6)
  7. fig7_stage2_verification_and_cost.png      — Stage 2 XAI perturbation response & preprocessing throughput/cost

And builds interactive `index.html` with interactive P0/P1/P2/P3 model-input viewer,
native FOV overlay toggle, metric comparison tables, and Stage 2 / Cross-round tabs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _overlay_fov(rgb: np.ndarray, active_win: np.ndarray, m_a: np.ndarray, roi_bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Create crisp native 1536x662 overlay showing:
      - Darkened outside-P0 region (x < 436 or x >= 1098)
      - Cyan dashed/solid border for P0 center-crop FOV [436..1098]
      - Green tint for active windows INSIDE P0 FOV
      - Bright Red/Orange highlight for active windows OUTSIDE P0 FOV (blind!)
      - Yellow thin border for ROI bounding box
    """
    h, w = rgb.shape[:2]
    vis = rgb.astype(np.float32).copy()
    x0_p0, x1_p0 = 436, 1098
    outside = np.ones((h, w), dtype=bool)
    outside[:, x0_p0:x1_p0] = False

    # Slightly dim outside-P0 zone with cool tint so P0 FOV boundary pops immediately
    vis[outside] = vis[outside] * 0.55 + np.asarray([15.0, 20.0, 42.0], dtype=np.float32) * 0.45

    # Subtle blue tint on M_A
    ma_b = m_a.astype(bool)
    vis[ma_b] = vis[ma_b] * 0.85 + np.asarray([60.0, 130.0, 240.0], dtype=np.float32) * 0.15

    # Highlight active windows: bright green if visible to P0, blazing red-orange if cropped out!
    aw = active_win.astype(bool)
    aw_in = aw & (~outside)
    aw_out = aw & outside
    vis[aw_in] = vis[aw_in] * 0.25 + np.asarray([34.0, 235.0, 110.0], dtype=np.float32) * 0.75
    vis[aw_out] = vis[aw_out] * 0.15 + np.asarray([255.0, 55.0, 55.0], dtype=np.float32) * 0.85

    out = Image.fromarray(np.clip(np.rint(vis), 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(out)
    # Cyan vertical lines marking P0 FOV boundaries
    dr.rectangle([x0_p0, 0, x1_p0 - 1, h - 1], outline=(56, 225, 255), width=5)
    # Yellow rectangle marking ROI bbox
    rx0, ry0, rx1, ry1 = roi_bbox
    dr.rectangle([rx0, ry0, max(rx0 + 1, rx1 - 1), max(ry0 + 1, ry1 - 1)], outline=(250, 210, 45), width=3)
    return np.asarray(out)


def _generate_figures(report_dir: Path, masks_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig_dir = report_dir / "figures"
    viz_dir = report_dir / "viz"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    spatial_cov = _read_csv(report_dir / "spatial-coverage.csv")
    paired = _read_csv(report_dir / "paired-comparisons.csv")
    per_ss = _read_csv(report_dir / "per-slot-per-seed.csv")
    cross = _read_csv(report_dir / "cross-round-audit.csv")
    stage2 = _read_csv(report_dir / "stage2-verification.csv")
    repro = json.loads((report_dir / "reproducibility.json").read_text(encoding="utf-8"))

    # Export clean native FOV overlay JPEGs for interactive HTML gallery & Figure 2/3
    showcase = [("D01", 0), ("D04", 0), ("D06", 0), ("D08", 1), ("D09", 1)]
    overlays: dict[str, np.ndarray] = {}
    for sid, seed in showcase:
        orig_syn = np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_orig_syn.jpg").convert("RGB"))
        with np.load(masks_dir / f"{sid}_s{seed}_masks.npz", allow_pickle=False) as d:
            ov = _overlay_fov(orig_syn, d["active_win"], d["m_a"], tuple(int(v) for v in d["roi_bbox"]))
        overlays[sid] = ov
        Image.fromarray(ov, mode="RGB").save(viz_dir / f"{sid}_s{seed}_fov_overlay.jpg", quality=90, subsampling=0)

    # ------------------------------------------------------------------
    # Fig 1: Original vs Actual Reconstructed Model Inputs P0 / P1 / P2 / P3 (D08 s1 & D09 s1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 6, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.8, 1, 1, 1, 1, 1]})
    col_titles = [
        "Native 1536×662\n(Red = Active Window Outside P0)",
        "P0: Default Center Crop\n(336×336, 56.9% cropped)",
        "P1: Direct Resize\n(336×336, 2.32× stretched)",
        "P2: GeoCERA Letterbox\n(336×145 + mean pad)",
        "P3 Crop 0 (Left)\n(x=0..662 → 336²)",
        "P3 Crop 2 (Right)\n(x=874..1536 → 336²)",
    ]
    for ri, (sid, seed, label_s) in enumerate((("D08", 1, "D08 (Uruguay) s1\n13,265px win"), ("D09", 1, "D09 (Guam) s1\n8,883px win"))):
        imgs = [
            overlays[sid],
            np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P0.jpg").convert("RGB")),
            np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P1.jpg").convert("RGB")),
            np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P2.jpg").convert("RGB")),
            np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P3_c0.jpg").convert("RGB")),
            np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P3_c2.jpg").convert("RGB")),
        ]
        for ci, im in enumerate(imgs):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=8.8)
            if ci == 0:
                ax.set_ylabel(label_s, fontsize=9, fontweight="bold")
    fig.suptitle("Round 10.2 — Native Image vs Actual StreetCLIP Input Tensors (P0 / P1 / P2 / P3)", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_model_inputs_p0_p1_p2_p3.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Native FOV Overlays & Edit Mask Inside/Outside P0 across all 5 Window-Eligible Slots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 6.8))
    cov_lookup = {(r["sample_id"], r["preproc_id"], int(r["seed"])): r for r in spatial_cov}
    for idx, (sid, seed) in enumerate(showcase):
        r_ax = axes[idx // 3, idx % 3]
        r_ax.imshow(overlays[sid])
        r_ax.set_xticks([]); r_ax.set_yticks([])
        c0 = cov_lookup[(sid, "P0", seed)]
        w_cov = float(c0["active_win_cov_full"]) * 100.0
        e_cov = float(c0["win_energy_cov_full"]) * 100.0
        r_ax.set_title(
            f"{sid} ({c0['country']}) s{seed} | Active={c0['active_win_px']}px\n"
            f"P0 Visible: {w_cov:.1f}% px, {e_cov:.1f}% energy",
            fontsize=9.2,
        )
    # 6th panel: Bar summary of active-window coverage & energy inside P0 vs P2 across D01,D04,D06,D08,D09 (mean over 3 seeds)
    ax_bar = axes[1, 2]
    slots5 = ["D01", "D04", "D06", "D08", "D09"]
    x5 = np.arange(len(slots5))
    p0_full_e = [np.mean([float(cov_lookup[(s, "P0", sd)]["win_energy_cov_full"]) * 100 for sd in (0, 1, 2)]) for s in slots5]
    p0_roi_e = [np.mean([float(cov_lookup[(s, "P0", sd)]["win_energy_cov_roi"]) * 100 for sd in (0, 1, 2)]) for s in slots5]
    ax_bar.bar(x5 - 0.18, p0_full_e, width=0.35, color="#ef4444", label="P0 Full-Frame FOV (%)")
    ax_bar.bar(x5 + 0.18, p0_roi_e, width=0.35, color="#f59e0b", label="P0 ROI FOV (%)")
    ax_bar.axhline(100.0, color="#10b981", linestyle="--", linewidth=1.3, label="P1 / P2 / P3 (100%)")
    ax_bar.set_xticks(x5); ax_bar.set_xticklabels(slots5)
    ax_bar.set_ylim(0, 115)
    ax_bar.set_ylabel("Window Emission Energy Inside FOV (%)")
    ax_bar.set_title("Window Emission Energy Visible to P0 vs P1/P2/P3")
    ax_bar.legend(fontsize=8, loc="lower right")
    fig.suptitle("Round 10.2 — Native FOV Overlays (Cyan=P0 Crop, Green=Visible, Red=Cropped Out) & Energy Coverage", fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_native_fov_and_edit_masks.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Dedicated D08 s1 & D09 s1 Center-Crop Blindness Failure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 6.8), gridspec_kw={"width_ratios": [1.5, 0.9, 1.3]})
    for ri, (sid, seed, title_s) in enumerate((("D08", 1, "D08 (Uruguay) s1 — 13,265px Window"), ("D09", 1, "D09 (Guam) s1 — 8,883px Glass Window"))):
        axes[ri, 0].imshow(overlays[sid])
        axes[ri, 0].set_title(f"{title_s}\n(Red = 100% Outside P0 [436..1098])", fontsize=9.2)
        axes[ri, 0].set_xticks([]); axes[ri, 0].set_yticks([])

        axes[ri, 1].imshow(np.asarray(Image.open(viz_dir / f"{sid}_s{seed}_P0.jpg").convert("RGB")))
        axes[ri, 1].set_title(f"Actual P0 Model Input\n(Window Completely Missing!)", fontsize=9.2)
        axes[ri, 1].set_xticks([]); axes[ri, 1].set_yticks([])

        # Bar chart of |Delta sc_full_night_vs_darkened_day| and |Delta sc_full_natural_vs_artificial_night| for P0..P3
        ax_m = axes[ri, 2]
        pids = ["P0", "P1", "P2", "P3"]
        d_nd, d_nat, d_geo = [], [], []
        for pid in pids:
            rw = next(r for r in per_ss if r["preproc_id"] == pid and r["sample_id"] == sid and int(r["seed"]) == seed and r["variant_id"] == "R10.1-2")
            r0 = next(r for r in per_ss if r["preproc_id"] == pid and r["sample_id"] == sid and int(r["seed"]) == seed and r["variant_id"] == "R10.1-0")
            d_nd.append(float(rw["sc_full_night_vs_darkened_day"]) - float(r0["sc_full_night_vs_darkened_day"]))
            d_nat.append(float(rw["sc_full_natural_vs_artificial_night"]) - float(r0["sc_full_natural_vs_artificial_night"]))
            d_geo.append(float(rw["sc_geo_margin"]) - float(r0["sc_geo_margin"]))
        xp = np.arange(4)
        ax_m.bar(xp - 0.24, d_nd, width=0.24, label="Δ Night vs DarkDay", color="#3b82f6")
        ax_m.bar(xp,        d_nat, width=0.24, label="Δ Natural vs Artif", color="#ef4444")
        ax_m.bar(xp + 0.24, d_geo, width=0.24, label="Δ Geo Margin", color="#10b981")
        ax_m.axhline(0, color="#222", linewidth=0.9)
        ax_m.set_xticks(xp); ax_m.set_xticklabels(pids)
        ax_m.set_ylabel("Paired Δ (R10.1-2 − R4.2)")
        ax_m.set_title(f"{sid} s{seed}: Exact Zero Delta under P0 vs Live Signal in P1–P3", fontsize=9.2)
        if ri == 0:
            ax_m.legend(fontsize=7.8)
    fig.suptitle("Round 10.2 — Direct Proof of Center-Crop Metric Blindness on D08 (s1) & D09 (s1)", fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_d08_d09_center_crop_failure.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Edit Energy Coverage vs |Delta StreetCLIP| & Blindness Breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    pcols = {"P0": "#ef4444", "P1": "#f59e0b", "P2": "#3b82f6", "P3": "#10b981"}
    for pid in ("P0", "P1", "P2", "P3"):
        xs, ys = [], []
        for s in slots5:
            for sd in (0, 1, 2):
                cov_e = float(cov_lookup[(s, pid, sd)]["win_energy_cov_full"]) * 100.0
                rw = next(r for r in per_ss if r["preproc_id"] == pid and r["sample_id"] == s and int(r["seed"]) == sd and r["variant_id"] == "R10.1-2")
                r0 = next(r for r in per_ss if r["preproc_id"] == pid and r["sample_id"] == s and int(r["seed"]) == sd and r["variant_id"] == "R10.1-0")
                ad = abs(float(rw["sc_full_night_vs_darkened_day"]) - float(r0["sc_full_night_vs_darkened_day"]))
                xs.append(cov_e + ({"P0": -1.2, "P1": -0.4, "P2": 0.4, "P3": 1.2}[pid]))
                ys.append(ad)
        ax1.scatter(xs, ys, s=55, alpha=0.85, color=pcols[pid], edgecolor="#111", label=pid)
    ax1.set_xlabel("Window Emission Energy Inside Model FOV (%)")
    ax1.set_ylabel("|Δ StreetCLIP Night vs Darkened Day| (Full)")
    ax1.set_title("Emission Energy Coverage vs Metric Sensitivity (R10.1-2, 5 slots × 3 seeds)")
    ax1.legend(fontsize=8.5)

    # Right panel: Blindness rate among pixel-changed Round 10.1 outputs
    bs = repro["blindness_summary"]
    xp = np.arange(4)
    ft = [bs[p]["full_tensor_identical_frac"] * 100.0 for p in ("P0", "P1", "P2", "P3")]
    rt = [bs[p]["roi_tensor_identical_frac"] * 100.0 for p in ("P0", "P1", "P2", "P3")]
    fs = [bs[p]["full_scores_identical_frac"] * 100.0 for p in ("P0", "P1", "P2", "P3")]
    ax2.bar(xp - 0.25, ft, width=0.25, color="#ef4444", label="Full Input Tensor Identical to R4.2 (%)")
    ax2.bar(xp,        rt, width=0.25, color="#f59e0b", label="ROI Input Tensor Identical to R4.2 (%)")
    ax2.bar(xp + 0.25, fs, width=0.25, color="#8b5cf6", label="All Full StreetCLIP Scores Identical (%)")
    ax2.set_xticks(xp); ax2.set_xticklabels(["P0", "P1", "P2", "P3"])
    ax2.set_ylabel("Blind Outputs Among Pixel-Changed Images (%)")
    ax2.set_title(f"Metric Blindness Across Changed Round 10.1 Outputs (n={bs['P0']['n_changed_pixel_non_c2_outputs']})")
    ax2.legend(fontsize=8)
    fig.suptitle("Round 10.2 — Coverage vs Metric Sensitivity & Quantified Blindness Rate", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_coverage_vs_metric_sensitivity.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 5: Variant Paired Deltas & Ranking Comparison across P0 / P1 / P2 / P3 (Window-Eligible n=5)
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9))
    comp_list = [
        ("R10.1-1_vs_R10.1-0", "Amb\n(R10.1-1)"),
        ("R10.1-2_vs_R10.1-0", "Win\n(R10.1-2)"),
        ("R10.1-3_vs_R10.1-0", "Comb\n(R10.1-3)"),
        ("R10.1-1_vs_C1",      "Amb\nvs C1"),
        ("R10.1-2_vs_C2",      "Win\nvs C2"),
        ("R10.1-W30_vs_R10.1-0", "Win\nΔEV=3"),
    ]
    p_lkp = {(r["preproc_id"], r["scope"], r["metric"], r["comparison"]): float(r["mean_delta"]) for r in paired}
    xc = np.arange(len(comp_list))
    bw = 0.20
    for ax, met, ttl in (
        (ax1, "sc_full_night_vs_darkened_day", "Δ Night vs Darkened Day (Full, n=5)"),
        (ax2, "sc_full_natural_vs_artificial_night", "Δ Natural vs Artificial Night (Full, n=5)"),
        (ax3, "sc_geo_margin", "Δ StreetCLIP Geo Margin (Full, n=5)"),
    ):
        for pi, pid in enumerate(("P0", "P1", "P2", "P3")):
            vals = [p_lkp.get((pid, "window_eligible_n5", met, c[0]), 0.0) for c in comp_list]
            ax.bar(xc + (pi - 1.5) * bw, vals, width=bw, color=pcols[pid], label=pid)
        ax.axhline(0, color="#222", linewidth=0.9)
        ax.set_xticks(xc); ax.set_xticklabels([c[1] for c in comp_list], fontsize=8.2)
        ax.set_title(ttl)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax1.set_ylabel("Mean Source-Level Paired Δ")
    ax1.legend(fontsize=8)
    fig.suptitle("Round 10.2 — Does Preprocessing Change Round 10.1 Conclusions? (P0 vs P1 vs P2 vs P3)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_variant_ranking_comparison.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 6: Cross-Round Candidate Re-Evaluation (P0 vs P2) for Cond A, Cond B, Cond C
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9))
    cr_lkp = {(r["condition"], r["candidate_variant"], r["metric"], r["eval_preproc"]): float(r["mean_delta"]) for r in cross}

    # Panel 1: Condition A (A8.2 vs A8.0)
    m_a = [("clip_overcast_minus_sunny", "Overcast−Sunny"), ("clip_natural_minus_artificial", "Natural−Artif")]
    xa = np.arange(len(m_a))
    ax1.bar(xa - 0.18, [cr_lkp.get(("A_Overcast", "A8.2", m[0], "P0"), 0.0) for m in m_a], width=0.35, color="#ef4444", label="P0 (Center Crop)")
    ax1.bar(xa + 0.18, [cr_lkp.get(("A_Overcast", "A8.2", m[0], "P2"), 0.0) for m in m_a], width=0.35, color="#3b82f6", label="P2 (Letterbox, Hist)")
    ax1.axhline(0, color="#222", linewidth=0.9)
    ax1.set_xticks(xa); ax1.set_xticklabels([m[1] for m in m_a])
    ax1.set_ylabel("Paired Δ vs R4.2 (n=10, 3 seeds)")
    ax1.set_title("Condition A (Round 8.1): A8.2 vs R4.2")
    ax1.legend(fontsize=8)

    # Panel 2: Condition B (R9.1-2, R9.1-3, R9.1-6 vs R9.1-0) on Wet-Dry Full & NatRain-ArtRain
    b_items = [
        ("R9.1-2", "clip_wet_minus_dry_full", "R9.1-2\nWet−Dry"),
        ("R9.1-3", "clip_rainy_minus_clear", "R9.1-3\nRain−Clr"),
        ("R9.1-6", "clip_rainy_minus_clear", "R9.1-6\nRain−Clr"),
        ("R9.1-2", "clip_nat_rain_minus_art_rain", "R9.1-2\nNatRain"),
        ("R9.1-6", "clip_nat_rain_minus_art_rain", "R9.1-6\nNatRain"),
    ]
    xb = np.arange(len(b_items))
    ax2.bar(xb - 0.18, [cr_lkp.get(("B_LightRain", x[0], x[1], "P0"), 0.0) for x in b_items], width=0.35, color="#ef4444", label="P0 (Center Crop, Hist)")
    ax2.bar(xb + 0.18, [cr_lkp.get(("B_LightRain", x[0], x[1], "P2"), 0.0) for x in b_items], width=0.35, color="#3b82f6", label="P2 (Letterbox)")
    ax2.axhline(0, color="#222", linewidth=0.9)
    ax2.set_xticks(xb); ax2.set_xticklabels([x[2] for x in b_items], fontsize=8)
    ax2.set_title("Condition B (Round 9.1): P0 (Hist) vs P2")
    ax2.legend(fontsize=8)

    # Panel 3: Condition C (R7.2 & R8.6 vs R7.0)
    c_items = [
        ("R7.2", "clip_twilight_minus_day", "R7.2\nTwil−Day"),
        ("R8.6", "clip_twilight_minus_day", "R8.6\nTwil−Day"),
        ("R7.2", "clip_natural_minus_artificial", "R7.2\nNat−Art"),
        ("R8.6", "clip_natural_minus_artificial", "R8.6\nNat−Art"),
    ]
    xc3 = np.arange(len(c_items))
    ax3.bar(xc3 - 0.18, [cr_lkp.get(("C_Twilight", x[0], x[1], "P0"), 0.0) for x in c_items], width=0.35, color="#ef4444", label="P0 (Center Crop)")
    ax3.bar(xc3 + 0.18, [cr_lkp.get(("C_Twilight", x[0], x[1], "P2"), 0.0) for x in c_items], width=0.35, color="#3b82f6", label="P2 (Letterbox, Hist)")
    ax3.axhline(0, color="#222", linewidth=0.9)
    ax3.set_xticks(xc3); ax3.set_xticklabels([x[2] for x in c_items], fontsize=8.5)
    ax3.set_title("Condition C (Round 7/8): R7.2 & R8.6 vs R4.2")
    ax3.legend(fontsize=8)

    fig.suptitle("Round 10.2 — Cross-Round Candidate Audit (P0 Center Crop vs P2 GeoCERA Letterbox)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_cross_round_candidate_comparison.png", dpi=170)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 7: Stage 2 XAI Verification (Peripheral/Small Counterfactuals) & Inference Cost
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    s2_real = [r for r in stage2 if r["check_type"].startswith("stage2_real_counterfactual")]
    areas = [max(1, int(r["region_area_px"])) for r in s2_real]
    nz_px = [int(r["nonzero_336_pixels"]) for r in s2_real]
    out_f = [float(r["outside_p0_frac"]) for r in s2_real]
    sc_plot = ax1.scatter(areas, nz_px, c=out_f, cmap="coolwarm", s=65, edgecolor="#111", vmin=0, vmax=1)
    ax1.set_xscale("log")
    ax1.set_xlabel("Native Stage 2 Region Area (px, log scale)")
    ax1.set_ylabel("Non-Zero Diff Pixels in Stage 2 336×336 Tensor")
    ax1.set_title("Stage 2 Real Counterfactuals: Peripheral & Small Regions Survive P2")
    cbar = fig.colorbar(sc_plot, ax=ax1)
    cbar.set_label("Fraction Outside P0 Center Crop")

    perf = repro["preproc_performance"]
    pids = ["P0", "P1", "P2", "P3"]
    xp = np.arange(4)
    t_s = [perf[p]["elapsed_seconds"] for p in pids]
    fwds = [perf[p]["vision_forward_passes_full_plus_roi"] for p in pids]
    bars = ax2.bar(xp, t_s, color=[pcols[p] for p in pids], edgecolor="#111")
    for b, fcnt in zip(bars, fwds, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}s\n({fcnt} fwds)", ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(xp); ax2.set_xticklabels(pids)
    ax2.set_ylabel("GPU Evaluation Time for 236 Unique PNGs (s)")
    ax2.set_ylim(0, max(t_s) * 1.25)
    ax2.set_title("StreetCLIP Inference Runtime & Vision Forward Passes (H200 MIG 18GB)")
    fig.suptitle("Round 10.2 — Stage 2 XAI Verification & Preprocessing Compute Cost", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_stage2_verification_and_cost.png", dpi=170)
    plt.close(fig)


def _generate_html(report_dir: Path) -> None:
    preproc_audit = _read_csv(report_dir / "preprocessing-audit.csv")
    spatial_cov = _read_csv(report_dir / "spatial-coverage.csv")
    paired = _read_csv(report_dir / "paired-comparisons.csv")
    cross = _read_csv(report_dir / "cross-round-audit.csv")
    stage2 = _read_csv(report_dir / "stage2-verification.csv")
    repro = json.loads((report_dir / "reproducibility.json").read_text(encoding="utf-8"))

    payload = json.dumps({
        "preproc_audit": preproc_audit,
        "spatial_cov": [r for r in spatial_cov if r["preproc_id"] == "P0" and r["sample_id"] in ("D01", "D04", "D06", "D08", "D09")],
        "paired_n5": [r for r in paired if r["scope"] == "window_eligible_n5" and r["metric"] in ("sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night", "sc_geo_margin")],
        "cross": cross,
        "stage2_probes": [r for r in stage2 if r["check_type"] != "stage2_vs_p2_tensor_parity"],
        "repro": repro,
    })

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>GeoCERA Round 10.2 — StreetCLIP Preprocessing Audit & Spatial Coverage</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#0b1020; color:#e5ecf6; margin:0; padding:18px; }}
  h1 {{ margin:0 0 6px; font-size:20px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:14px; }}
  .tabs {{ display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap; }}
  .tab {{ background:#162038; color:#cbd5e1; border:1px solid #2b3a5c; border-radius:6px; padding:7px 14px; cursor:pointer; font-size:13px; }}
  .tab.active {{ background:#2563eb; color:#fff; border-color:#60a5fa; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .card {{ background:#11182c; border:1px solid #223050; border-radius:8px; padding:14px; margin-bottom:14px; }}
  .controls {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }}
  select, button {{ background:#18233d; color:#e5ecf6; border:1px solid #334770; border-radius:5px; padding:6px 10px; font-size:13px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; }}
  .imgbox {{ background:#0a0f1d; border:1px solid #223050; border-radius:6px; padding:8px; text-align:center; }}
  .imgbox img {{ max-width:100%; height:auto; border-radius:4px; }}
  .imgbox .cap {{ font-size:12px; color:#cbd5e1; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }}
  th, td {{ border:1px solid #233150; padding:5px 7px; text-align:left; }}
  th {{ background:#17223b; color:#93c5fd; }}
  .bad {{ color:#f87171; font-weight:600; }}
  .good {{ color:#34d399; font-weight:600; }}
  .figwrap img {{ max-width:100%; border-radius:6px; border:1px solid #243354; margin-bottom:10px; }}
</style>
</head>
<body>
<h1>GeoCERA Phase 5 Round 10.2 — StreetCLIP Preprocessing Audit &amp; Spatial Coverage Validation</h1>
<div class="sub">P0 (Default Center Crop, 56.9% cropped) vs P1 (Direct Resize) vs P2 (GeoCERA Stage 2 Letterbox) vs P3 (Aspect-Preserving 3-Crop) · 0 new generative inferences</div>

<div class="tabs">
  <button class="tab active" onclick="showTab('viewer', this)">1. Model Input &amp; FOV Viewer</button>
  <button class="tab" onclick="showTab('figures', this)">2. 7 Scientific Figures</button>
  <button class="tab" onclick="showTab('r101', this)">3. Round 10.1 Re-eval (P0–P3)</button>
  <button class="tab" onclick="showTab('cross', this)">4. Cross-Round Audit (Cond A/B/C)</button>
  <button class="tab" onclick="showTab('stage2', this)">5. Stage 2 XAI &amp; Call-Graph Audit</button>
</div>

<div id="tab-viewer" class="panel active">
  <div class="card">
    <div class="controls">
      <label>Slot: <select id="slotSel" onchange="renderViewer()">
        <option value="D08_s1">D08 (Uruguay) s1 — 13,265px Right Window (100% Outside P0!)</option>
        <option value="D09_s1">D09 (Guam) s1 — 8,883px Right Glass Window (100% Outside P0!)</option>
        <option value="D01_s0">D01 (Macao) s0 — Wide Residential Facade</option>
        <option value="D06_s0">D06 (Guatemala) s0 — Left Balcony False Positive</option>
        <option value="D04_s0">D04 (Montenegro) s0 — Small Distant Window</option>
      </select></label>
      <label><input type="checkbox" id="ovChk" checked onchange="renderViewer()"/> Show Native P0 FOV Overlay (Cyan=P0, Green=In-FOV, Red=Cropped Out)</label>
    </div>
    <div class="imgbox" style="margin-bottom:12px;">
      <img id="mainImg" src=""/>
      <div class="cap" id="mainCap"></div>
    </div>
    <div class="grid4">
      <div class="imgbox"><img id="imgP0"/><div class="cap"><b>P0 — Default Center Crop (336×336)</b><br/>56.87% native frame cropped out</div></div>
      <div class="imgbox"><img id="imgP1"/><div class="cap"><b>P1 — Direct Resize (336×336)</b><br/>100% FOV, 2.32× aspect distortion</div></div>
      <div class="imgbox"><img id="imgP2"/><div class="cap"><b>P2 — GeoCERA Letterbox (336×336)</b><br/>100% FOV, 336×145 + mean pad (Stage 2)</div></div>
      <div class="imgbox"><img id="imgP30"/><div class="cap"><b>P3 — Crop 0 (Left, x=0..662)</b><br/>Unit-norm averaged with Crops 1 &amp; 2</div></div>
      <div class="imgbox"><img id="imgP31"/><div class="cap"><b>P3 — Crop 1 (Center, x=437..1099)</b><br/>Matches center band</div></div>
      <div class="imgbox"><img id="imgP32"/><div class="cap"><b>P3 — Crop 2 (Right, x=874..1536)</b><br/>Captures D08/D09 windows at full scale!</div></div>
    </div>
  </div>
</div>

<div id="tab-figures" class="panel">
  <div class="card figwrap">
    <img src="figures/fig1_model_inputs_p0_p1_p2_p3.png"/>
    <img src="figures/fig2_native_fov_and_edit_masks.png"/>
    <img src="figures/fig3_d08_d09_center_crop_failure.png"/>
    <img src="figures/fig4_coverage_vs_metric_sensitivity.png"/>
    <img src="figures/fig5_variant_ranking_comparison.png"/>
    <img src="figures/fig6_cross_round_candidate_comparison.png"/>
    <img src="figures/fig7_stage2_verification_and_cost.png"/>
  </div>
</div>

<div id="tab-r101" class="panel">
  <div class="card"><h3>Round 10.1 Window-Eligible (n=5) Paired Deltas Across P0 / P1 / P2 / P3</h3><div id="tblR101"></div></div>
</div>

<div id="tab-cross" class="panel">
  <div class="card"><h3>Cross-Round Candidate Audit (P0 Center Crop vs P2 GeoCERA Letterbox)</h3><div id="tblCross"></div></div>
</div>

<div id="tab-stage2" class="panel">
  <div class="card"><h3>Codebase Call-Graph Preprocessing Audit (Stage 2 &amp; Rounds 6–10.1)</h3><div id="tblAudit"></div></div>
  <div class="card"><h3>Stage 2 Live XAI Probes &amp; Real Counterfactual Verification</h3><div id="tblS2"></div></div>
</div>

<script>
const DATA = {payload};
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
function renderViewer() {{
  const key = document.getElementById('slotSel').value;
  const ov = document.getElementById('ovChk').checked;
  document.getElementById('mainImg').src = 'viz/' + key + (ov ? '_fov_overlay.jpg' : '_orig_syn.jpg');
  document.getElementById('mainCap').textContent = key + (ov ? ' — Native 1536×662 with P0 FOV Overlay' : ' — Native 1536×662 R10.1-2 Output');
  document.getElementById('imgP0').src = 'viz/' + key + '_P0.jpg';
  document.getElementById('imgP1').src = 'viz/' + key + '_P1.jpg';
  document.getElementById('imgP2').src = 'viz/' + key + '_P2.jpg';
  document.getElementById('imgP30').src = 'viz/' + key + '_P3_c0.jpg';
  document.getElementById('imgP31').src = 'viz/' + key + '_P3_c1.jpg';
  document.getElementById('imgP32').src = 'viz/' + key + '_P3_c2.jpg';
}}
function mkTable(rows, cols) {{
  let h = '<table><thead><tr>' + cols.map(c => '<th>' + c + '</th>').join('') + '</tr></thead><tbody>';
  for (const r of rows) {{
    h += '<tr>' + cols.map(c => {{
      let v = r[c];
      if (v === undefined || v === null) v = '';
      if (!isNaN(parseFloat(v)) && String(v).includes('.') && String(v).length > 8) v = parseFloat(v).toFixed(5);
      return '<td>' + v + '</td>';
    }}).join('') + '</tr>';
  }}
  return h + '</tbody></table>';
}}
renderViewer();
document.getElementById('tblR101').innerHTML = mkTable(DATA.paired_n5, ['preproc_id','metric','comparison','mean_delta','delta_delta_vs_P0','wins','ties','losses','p_exact_perm','p_holm']);
document.getElementById('tblCross').innerHTML = mkTable(DATA.cross, ['condition','round_source','historical_preproc','eval_preproc','candidate_variant','metric','mean_delta','wins','losses','p_exact_perm','hist_parity_max_abs_diff']);
document.getElementById('tblAudit').innerHTML = mkTable(DATA.preproc_audit, ['stage_or_round','preproc_equivalent','affected_by_center_crop','native_spatial_coverage_1536x662','full_or_roi','code_path']);
document.getElementById('tblS2').innerHTML = mkTable(DATA.stage2_probes, ['check_type','sample_id','region_or_probe','region_area_px','outside_p0_frac','nonzero_336_pixels','stage2_margin_delta_abs','vanished_after_downsample']);
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Publish Round 10.2 figures and HTML gallery")
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--masks-dir", type=Path, required=True)
    args = p.parse_args(argv)
    _generate_figures(args.report_dir, args.masks_dir)
    _generate_html(args.report_dir)
    print(f"[publish] Generated 7 figures and interactive index.html under {args.report_dir}", flush=True)


if __name__ == "__main__":
    main()
