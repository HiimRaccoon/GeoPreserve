"""Round 11.8 Offline Interactive Gallery, 480 Comparison Boards, Native Crops & 20 Figures.

Pure NumPy + Matplotlib + PIL (ZERO scipy dependency so system Python runs cleanly!).
Generates:
  - 20 publication-quality diagnostic figures in `figures/` (covering all Section 22 plots)
  - 480 comparison boards (`160 × 3`: Board A Segmentation Evolution, Board B Final Permissions,
    Board C Geographic Safety) in `boards/{A,B,C,D}/`
  - >=320 native 1:1 crops (`2` representative crops per slot + all confirmed critical regression
    crops) in `crops/`
  - Compact 320px thumbnails in `thumbs/` for instant lazy-loading of 160 images
  - Rich offline dark-theme interactive `index.html` (zero CDN, lazy loading, filters by
    condition/country/group/scene/verdict/eligibility/critical-flag, sorting, before/after slider,
    side-by-side, synchronized 1:1 zoom/pan, live mask toggles, pixel inspector, blind mode,
    and 160 unique Vietnamese per-image explanations)
  - Automated `gallery-validation.json` checking all 160 sources, 480 boards, crops, figures & links!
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

VARIANTS = ("B_original", "B_original_32", "I0", "I1", "I6")
MANDATORY = ("B_original", "I0", "I1", "I6")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _flt(v: Any, default: float = float("nan")) -> float:
    try:
        s = str(v).strip()
        if s == "" or s.lower() == "nan":
            return default
        return float(s)
    except Exception:
        return default


def _load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        return np.zeros(shape, dtype=bool)
    return np.asarray(Image.open(path)) > 0


def _tint(rgb: np.ndarray, overlays: list[tuple[np.ndarray, tuple[int, int, int], float]], dim: float = 0.46) -> np.ndarray:
    out = rgb.astype(np.float32) * float(dim)
    for m, col, alpha in overlays:
        if m is not None and m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - alpha) * out[m] + alpha * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _compose_6panel(title: str, panels: list[tuple[str, np.ndarray]], out_path: Path, quality: int = 80) -> None:
    """Compact high-clarity 3x2 comparison board (~75-100 KB JPEG so 480 boards fit cleanly in Git!)."""
    cols, rows = 3, 2
    pw, ph = 420, 181
    hdr_h, pad = 26, 6
    cw = cols * (pw + pad) + pad
    ch = hdr_h + rows * (ph + 20 + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (14, 17, 24))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 6), title[:145], fill=(242, 246, 255))
    for idx, (label, img_arr) in enumerate(panels[:6]):
        r, c = idx // cols, idx % cols
        x = pad + c * (pw + pad)
        y = hdr_h + pad + r * (ph + 20 + pad)
        dr.rectangle([x, y, x + pw, y + ph + 18], fill=(22, 27, 38), outline=(58, 68, 86), width=1)
        dr.text((x + 5, y + 3), label[:58], fill=(225, 232, 244))
        im = Image.fromarray(img_arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=quality, optimize=True)


def _find_centroid_or_fallback(mask: np.ndarray, h: int, w: int, fallback: tuple[int, int]) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return fallback
    return int(np.median(xs)), int(np.median(ys))


def _save_native_crop_strip(
    rgb: np.ndarray,
    klr_b: np.ndarray,
    klr_i0: np.ndarray,
    klr_i6: np.ndarray,
    cx: int,
    cy: int,
    size: int,
    title: str,
    out_path: Path,
) -> None:
    h, w = rgb.shape[:2]
    half = size // 2
    x0 = max(0, min(w - size, cx - half))
    y0 = max(0, min(h - size, cy - half))
    x1, y1 = min(w, x0 + size), min(h, y0 + size)
    cw, ch = x1 - x0, y1 - y0
    pad, hdr = 6, 24
    out_w = 4 * (cw + pad) + pad
    out_h = hdr + ch + 18 + pad
    canvas = Image.new("RGB", (out_w, out_h), (14, 17, 24))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 5), f"{title} | native 1:1 box=({x0},{y0})-({x1},{y1})", fill=(242, 246, 255))
    for i, (lbl, arr) in enumerate([("Original X", rgb), ("B_original", klr_b), ("I0 (V4/M0)", klr_i0), ("I6 (Frozen)", klr_i6)]):
        px = pad + i * (cw + pad)
        dr.text((px + 2, hdr + 2), lbl, fill=(215, 224, 240))
        crop = Image.fromarray(arr[y0:y1, x0:x1])
        canvas.paste(crop, (px, hdr + 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=84, optimize=True)


def generate_boards_and_crops(rdir: Path) -> dict[str, Any]:
    """Generate 480 6-panel boards (160 x 3), 160 thumbnails, and >=320 native 1:1 crops."""
    viz_dir = rdir / "viz"
    boards_dir = rdir / "boards"
    crops_dir = rdir / "crops"
    thumbs_dir = rdir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    crit_rows = _read_csv(rdir / "critical-regressions.csv")
    by_v_sid: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in per_slot:
        by_v_sid[r["variant"]][r["sample_id"]] = r

    sids = sorted(by_v_sid.get("I6", {}).keys())
    n_boards = n_crops = 0

    for sid in sids:
        sv = viz_dir / sid
        if not (sv / "orig_X.jpg").is_file():
            continue
        r6 = by_v_sid["I6"][sid]
        r0 = by_v_sid["I0"][sid]
        rb = by_v_sid["B_original"][sid]
        cond = r6["condition"]
        country = r6["country"]

        rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
        h, w = rgb.shape[:2]
        klr_b = np.asarray(Image.open(sv / "B_original_klr.jpg").convert("RGB"))
        klr_i0 = np.asarray(Image.open(sv / "I0_klr.jpg").convert("RGB"))
        klr_i1 = np.asarray(Image.open(sv / "I1_klr.jpg").convert("RGB"))
        klr_i6 = np.asarray(Image.open(sv / "I6_klr.jpg").convert("RGB"))

        # Thumbnail (320px wide) for instant lazy gallery overview
        th_h = max(1, int(round(h * 320.0 / w)))
        Image.fromarray(rgb).resize((320, th_h), Image.Resampling.LANCZOS).save(thumbs_dir / f"{sid}_orig.jpg", quality=76)
        Image.fromarray(klr_i6).resize((320, th_h), Image.Resampling.LANCZOS).save(thumbs_dir / f"{sid}_i6.jpg", quality=76)

        m_rd = _load_mask(sv / "mask_road.png", (h, w))
        m_sw = _load_mask(sv / "mask_sidewalk.png", (h, w))
        m_sky = _load_mask(sv / "mask_sky.png", (h, w))
        m_bld = _load_mask(sv / "mask_bld.png", (h, w))
        m_veg = _load_mask(sv / "mask_veg.png", (h, w))
        m_veh = _load_mask(sv / "mask_veh.png", (h, w))
        m_mk0 = _load_mask(sv / "mask_orig_mark.png", (h, w))
        m_mk1 = _load_mask(sv / "mask_m4_mark.png", (h, w))
        m_wf = _load_mask(sv / "mask_wide_faded.png", (h, w))
        m_mk6 = _load_mask(sv / "mask_final_mark.png", (h, w))
        m_thin = _load_mask(sv / "mask_thin_b0.png", (h, w))
        m_u0 = _load_mask(sv / "mask_ui_orig.png", (h, w))
        m_unav = _load_mask(sv / "mask_ui_nav.png", (h, w))
        m_t1 = _load_mask(sv / "mask_other_t1.png", (h, w))
        m_txt = _load_mask(sv / "mask_text_orig.png", (h, w))
        m_rel = _load_mask(sv / "mask_rel_bg.png", (h, w))
        m_dk2l = _load_mask(sv / "mask_dir_k2l.png", (h, w))
        m_dk2r = _load_mask(sv / "mask_dir_k2r.png", (h, w))
        m_ind = _load_mask(sv / "mask_ind_flip.png", (h, w))

        # Board A: Segmentation & Mask Evolution
        sem_vis = _tint(rgb, [
            (m_sky, (70, 175, 255), 0.55), (m_rd, (150, 150, 165), 0.55), (m_sw, (210, 180, 140), 0.55),
            (m_bld, (220, 130, 80), 0.50), (m_veg, (60, 185, 95), 0.50), (m_veh, (235, 65, 95), 0.72),
        ])
        mk0_vis = _tint(rgb, [(m_rd, (90, 110, 140), 0.35), (m_mk0, (255, 195, 30), 0.80), (m_u0, (120, 70, 140), 0.70)])
        mk1_vis = _tint(rgb, [(m_rd, (90, 110, 140), 0.35), (m_mk1, (255, 220, 40), 0.82), (m_rel, (45, 220, 120), 0.65)])
        wf_vis = _tint(rgb, [(m_mk1, (255, 210, 40), 0.75), (m_wf, (255, 70, 210), 0.86), (m_rel, (45, 210, 130), 0.50)])
        guard_vis = _tint(rgb, [(m_mk6, (255, 200, 35), 0.78), (m_thin, (0, 230, 255), 0.85), (m_unav, (255, 60, 120), 0.88), (m_u0, (125, 75, 145), 0.72)])

        _compose_6panel(
            f"{sid} ({country} | {cond} | {r6['group']}) — Board A: Stage 1 Segmentation & Guard Evolution",
            [
                ("1. Original Native X (1536x662)", rgb),
                ("2. Semantic Support (Sky/Road/Bld/Veg/Veh)", sem_vis),
                (f"3. I0 Raw Markings ({int(m_mk0.sum()):,} px)", mk0_vis),
                (f"4. I1 M4 Markings (Yellow) + Released (Green)", mk1_vis),
                (f"5. I6 Wide/Faded Paint Added (Magenta: {int(m_wf.sum()):,} px)", wf_vis),
                (f"6. I6 All Guards: Mark + Thin-B0 (Cyan) + NavUI (Pink)", guard_vis),
            ],
            boards_dir / cond / f"{sid}_boardA_seg.jpg",
        )
        n_boards += 1

        # Board B: Final Permission Evolution (B_original -> I0 -> I1 -> I6 + Direct/Indirect Diff)
        diff_i0_i6 = _tint(rgb, [
            (m_dk2l, (45, 215, 125), 0.78),
            (m_dk2r, (35, 165, 255), 0.84),
            (m_ind, (255, 145, 25), 0.82),
            (m_unav | m_thin | m_wf, (255, 55, 130), 0.84),
        ])
        _compose_6panel(
            f"{sid} ({country} | {cond}) — Board B: Final Stage 2 Permissions (E_u0: B={_flt(rb['E_u0_frac'])*100:.1f}% -> I0={_flt(r0['E_u0_frac'])*100:.1f}% -> I6={_flt(r6['E_u0_frac'])*100:.1f}% | S3={r6['eligibility_status']})",
            [
                ("1. Original X", rgb),
                (f"2. B_original Prod (E={_flt(rb['E_u0_frac'])*100:.1f}%)", klr_b),
                (f"3. I0 Baseline (E={_flt(r0['E_u0_frac'])*100:.1f}%, CC={r0['road_keep_cc']})", klr_i0),
                (f"4. I1 M4 Fallback (E={_flt(by_v_sid['I1'][sid]['E_u0_frac'])*100:.1f}%, CC={by_v_sid['I1'][sid]['road_keep_cc']})", klr_i1),
                (f"5. I6 Frozen Candidate (E={_flt(r6['E_u0_frac'])*100:.1f}%, CC={r6['road_keep_cc']})", klr_i6),
                ("6. I6 vs I0 Delta: Dir-K->L(Grn) K->R(Blu) Ind(Org) NewK(Pink)", diff_i0_i6),
            ],
            boards_dir / cond / f"{sid}_boardB_perm.jpg",
        )
        n_boards += 1

        # Board C: Geographic Safety & Immutable Protection Audit
        imm_vis = _tint(rgb, [(m_t1, (255, 65, 65), 0.80), (m_txt, (255, 180, 30), 0.84), (m_veh, (220, 60, 210), 0.75), (m_u0, (125, 75, 145), 0.72)])
        road_frag_vis = _tint(rgb, [(m_rd & (klr_i6[:, :, 0] > 0), (80, 100, 125), 0.25), (m_mk6, (255, 210, 40), 0.85), (m_rel, (50, 225, 120), 0.60)])
        thin_vis = _tint(rgb, [(m_sky, (65, 140, 230), 0.35), (m_thin, (0, 240, 255), 0.90)])
        nav_vis = _tint(rgb, [(m_u0, (130, 80, 160), 0.72), (m_unav, (255, 50, 110), 0.92)])
        ind_vis = _tint(rgb, [(m_ind, (255, 140, 20), 0.88), (m_dk2r, (30, 160, 255), 0.82), (m_dk2l, (45, 220, 120), 0.72)])

        _compose_6panel(
            f"{sid} ({country} | {cond} | S3={r6['scene_type']}/{r6['eligibility_status']}) — Board C: Geographic Safety & Protection Layers",
            [
                ("1. Immutable T1(Red) + OrigText(Amber) + Veh(Purple)", imm_vis),
                (f"2. Road Paint(Yel) vs Released Road Bg(Grn)", road_frag_vis),
                (f"3. Overhead Thin-B0 Guard ({int(m_thin.sum()):,} px)", thin_vis),
                (f"4. Navigation UI Extension U_nav ({int(m_unav.sum()):,} px)", nav_vis),
                (f"5. Direct vs Indirect Stage 2 Transitions (Ind={r6['indirect_k_to_lr_px']}px)", ind_vis),
                (f"6. Final I6 K/L/R Map (Road Edit={_flt(r6['road_editable_frac'], 0.0)*100:.1f}%)", klr_i6),
            ],
            boards_dir / cond / f"{sid}_boardC_safety.jpg",
        )
        n_boards += 1

        # 2 Representative Native 1:1 Crops per source (-> 320 base crops across 160 sources!)
        c1_x, c1_y = _find_centroid_or_fallback(m_wf | m_mk6 | m_rel | m_rd, h, w, (w // 2, int(h * 0.72)))
        _save_native_crop_strip(
            rgb, klr_b, klr_i0, klr_i6, c1_x, c1_y, 200,
            f"{sid} Crop 1: Road & Marking Focus", crops_dir / cond / f"{sid}_crop1_road.jpg",
        )
        n_crops += 1

        c2_x, c2_y = _find_centroid_or_fallback(m_unav | m_thin | m_ind | m_sky, h, w, (w // 2, int(h * 0.28)))
        _save_native_crop_strip(
            rgb, klr_b, klr_i0, klr_i6, c2_x, c2_y, 200,
            f"{sid} Crop 2: Sky/Wire/UI/XAI Focus", crops_dir / cond / f"{sid}_crop2_upper.jpg",
        )
        n_crops += 1

    # Additional 1:1 native crops for EVERY confirmed critical regression point!
    seen_cr: set[tuple[str, int]] = set()
    for cr in crit_rows:
        sid = cr["sample_id"]
        pt_i = int(cr["point_index"])
        if (sid, pt_i) in seen_cr:
            continue
        seen_cr.add((sid, pt_i))
        sv = viz_dir / sid
        if not (sv / "orig_X.jpg").is_file():
            continue
        rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
        klr_b = np.asarray(Image.open(sv / "B_original_klr.jpg").convert("RGB"))
        klr_i0 = np.asarray(Image.open(sv / "I0_klr.jpg").convert("RGB"))
        klr_i6 = np.asarray(Image.open(sv / "I6_klr.jpg").convert("RGB"))
        _save_native_crop_strip(
            rgb, klr_b, klr_i0, klr_i6, int(cr["x"]), int(cr["y"]), 180,
            f"CRITICAL {sid}#{pt_i} {cr['fine_label']} {cr['transition']}",
            crops_dir / "critical" / f"{sid}_pt{pt_i:02d}_crit.jpg",
        )
        n_crops += 1

    return {"n_sources": len(sids), "n_boards": n_boards, "n_crops": n_crops}


def generate_all_figures(rdir: Path) -> list[str]:
    """Generate 20 publication-ready figures covering all Section 22 diagnostic plots."""
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.28})

    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    pv_sum = _read_csv(rdir / "per-variant-summary.csv")
    pc_sum = _read_csv(rdir / "per-country-summary.csv")
    pg_sum = _read_csv(rdir / "per-group-summary.csv")
    pcond_sum = _read_csv(rdir / "per-condition-summary.csv")
    sem_cov = _read_csv(rdir / "semantic-coverage.csv")
    frag = _read_csv(rdir / "road-fragmentation.csv")
    blind_sum = _read_csv(rdir / "blinded-audit-summary.csv")
    targ_sum = _read_csv(rdir / "targeted-audit-summary.csv")
    gap_rows = _read_csv(rdir / "generalization-gap.csv")
    wt_rows = _read_csv(rdir / "sampling-weight-analysis.csv")
    rt_rows = _read_csv(rdir / "runtime-profile.csv")
    sc_rows = _read_csv(rdir / "scene-eligibility.csv")
    x_delta = _read_csv(rdir / "xai-diagnostics" / "score-deltas.csv")
    x_cross = _read_csv(rdir / "xai-diagnostics" / "threshold-crossings.csv")
    x_rep = _read_csv(rdir / "xai-diagnostics" / "controlled-replay.csv")
    prov_rows = _read_csv(rdir / "independent-provenance.csv")
    overlap_rows = _read_csv(rdir / "guard-overlap.csv")
    mod_rows = _read_csv(rdir / "module-contribution.csv")
    vis_rows = _read_csv(rdir / "visual-review.csv")
    comp_rows = _read_csv(rdir / "component-level-audit.csv")

    saved: list[str] = []

    def _save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(fig_dir / name, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(name)

    by_v: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in per_slot:
        by_v[r["variant"]].append(r)

    # Fig 01: Country & Long-Tail Group Distribution of 160 Unseen Sources
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    c_cnts = Counter(r["country"] for r in by_v["I6"])
    top_c = sorted(c_cnts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
    axes[0].barh([k for k, _ in top_c][::-1], [v for _, v in top_c][::-1], color="#3b82f6")
    axes[0].set_title(f"Top 25 of {len(c_cnts)} Countries in Val-160 (max={max(c_cnts.values()) if c_cnts else 0}/country)")
    axes[0].set_xlabel("Unique Unseen Sources")
    g_cnts = Counter(r["group"] for r in by_v["I6"])
    axes[1].bar(["Head (0 in pool)", "Medium", "Tail"], [g_cnts.get("Head", 0), g_cnts.get("Medium", 0), g_cnts.get("Tail", 0)], color=["#94a3b8", "#3b82f6", "#f59e0b"])
    axes[1].set_title("Long-Tail Distribution (Val-160: Tail Boosted to 40%)")
    axes[1].set_ylabel("Number of Sources")
    _save("fig01_sampling_country_tail.png")

    # Fig 02: Global Editable Coverage Across 5 Variants & 3 Denominators
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pv_all = {r["variant"]: r for r in pv_sum if r["scope"] == "All_160"}
    x = np.arange(len(VARIANTS))
    w = 0.25
    for idx, (mk, lbl, col) in enumerate([("E_u0_frac_mean", "Omega\\U0", "#2563eb"), ("E_u_union_frac_mean", "Omega\\U_union", "#0ea5e9"), ("E_full_frac_mean", "Full Image", "#64748b")]):
        ys = [_flt(pv_all.get(v, {}).get(mk), 0.0) * 100.0 for v in VARIANTS]
        ax.bar(x + (idx - 1) * w, ys, width=w, label=lbl, color=col)
    ax.set_xticks(x); ax.set_xticklabels(VARIANTS)
    ax.set_ylabel("Editable Coverage (%)")
    ax.set_title("Global Editable Coverage Across 5 Variants & 3 Fixed Denominators (Val-160)")
    ax.legend()
    _save("fig02_global_editable_coverage.png")

    # Fig 03: Road Editable Coverage & Keep-CC Density Reduction
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rd_m = [_flt(pv_all.get(v, {}).get("road_editable_frac_mean"), 0.0) * 100.0 for v in VARIANTS]
    cc_m = [_flt(pv_all.get(v, {}).get("cc_per_mp_road_mean"), 0.0) for v in VARIANTS]
    axes[0].bar(VARIANTS, rd_m, color=["#64748b", "#94a3b8", "#f59e0b", "#10b981", "#2563eb"])
    axes[0].set_title("Mean Road Editable Coverage (%)")
    axes[0].set_ylabel("Road Editable (%)")
    axes[1].bar(VARIANTS, cc_m, color=["#64748b", "#94a3b8", "#f59e0b", "#10b981", "#2563eb"])
    axes[1].set_title("Mean Road Keep CC Density (CC / MP road)")
    axes[1].set_ylabel("Keep CCs per MP of Road")
    _save("fig03_road_editable_and_fragmentation.png")

    # Fig 04: Size-Binned Road Keep Component Distribution (5 Tiers)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bins = ["cc_bin_1_25", "cc_bin_26_100", "cc_bin_101_500", "cc_bin_501_2500", "cc_bin_gt_2500"]
    blbls = ["1-25px", "26-100px", "101-500px", "501-2500px", ">2500px"]
    xb = np.arange(len(bins))
    for i, (v, col) in enumerate([("B_original", "#64748b"), ("I0", "#f59e0b"), ("I1", "#10b981"), ("I6", "#2563eb")]):
        sub = [r for r in frag if r["variant"] == v]
        ys = [float(np.mean([_flt(r[b], 0.0) for r in sub])) if sub else 0.0 for b in bins]
        ax.bar(xb + (i - 1.5) * 0.2, ys, width=0.2, label=v, color=col)
    ax.set_xticks(xb); ax.set_xticklabels(blbls)
    ax.set_ylabel("Mean Keep CCs per Image")
    ax.set_title("5-Tier Road Keep Component Size Distribution (Val-160)")
    ax.legend()
    _save("fig04_road_cc_size_bins.png")

    # Fig 05: Semantic Coverage by Object Group (B_original vs I0 vs I6)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    grps = ["cov_sky_frac", "cov_road_frac", "cov_sidewalk_frac", "cov_building_frac", "cov_vegetation_frac", "cov_vehicle_person_frac", "cov_sign_pole_text_frac"]
    glbls = ["Sky", "Road", "Sidewalk", "Building", "Vegetation", "Veh/Person", "Sign/Pole/Text"]
    xg = np.arange(len(grps))
    for i, (v, col) in enumerate([("B_original", "#64748b"), ("I0", "#f59e0b"), ("I6", "#2563eb")]):
        sub = [r for r in sem_cov if r["variant"] == v]
        ys = [float(np.mean([_flt(r[g], 0.0) for r in sub])) * 100.0 if sub else 0.0 for g in grps]
        ax.bar(xg + (i - 1) * 0.25, ys, width=0.25, label=v, color=col)
    ax.set_xticks(xg); ax.set_xticklabels(glbls, rotation=15)
    ax.set_ylabel("Mean Non-UI Area Covered (%)")
    ax.set_title("Stage 1 Semantic Object Coverage Comparison (Val-160)")
    ax.legend()
    _save("fig05_semantic_coverage.png")

    # Fig 06: Paired Delta Distributions (I6 - I0 and I6 - B_original)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    b_map = {r["sample_id"]: r for r in by_v["B_original"]}
    i0_map = {r["sample_id"]: r for r in by_v["I0"]}
    i6_map = {r["sample_id"]: r for r in by_v["I6"]}
    d_i0 = [(_flt(i6_map[s]["E_u0_frac"]) - _flt(i0_map[s]["E_u0_frac"])) * 100.0 for s in i6_map if s in i0_map]
    d_bo = [(_flt(i6_map[s]["E_u0_frac"]) - _flt(b_map[s]["E_u0_frac"])) * 100.0 for s in i6_map if s in b_map]
    axes[0].hist(d_i0, bins=25, color="#2563eb", alpha=0.85, edgecolor="white")
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_title(f"Paired Delta E_u0: I6 - I0 (mean={np.mean(d_i0):+.2f} pp)")
    axes[0].set_xlabel("Delta Editable Coverage (pp)")
    axes[1].hist(d_bo, bins=25, color="#10b981", alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_title(f"Paired Delta E_u0: I6 - B_original (mean={np.mean(d_bo):+.2f} pp)")
    axes[1].set_xlabel("Delta Editable Coverage (pp)")
    _save("fig06_paired_delta_distributions.png")

    # Fig 07: Condition A/B/C/D Breakdown (K/L/R Editable)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    conds = ["A", "B", "C", "D"]
    xc = np.arange(len(conds))
    for i, (v, col) in enumerate([("B_original", "#64748b"), ("I0", "#f59e0b"), ("I1", "#10b981"), ("I6", "#2563eb")]):
        ys = []
        for c in conds:
            row = next((r for r in pcond_sum if r["condition"] == c and r["variant"] == v), {})
            ys.append(_flt(row.get("E_u0_mean"), 0.0) * 100.0)
        ax.bar(xc + (i - 1.5) * 0.2, ys, width=0.2, label=v, color=col)
    ax.set_xticks(xc); ax.set_xticklabels(["A (Overcast)", "B (Rain)", "C (Twilight)", "D (Night)"])
    ax.set_ylabel("Mean Editable Coverage (%)")
    ax.set_title("Editable Coverage by Weather Condition A/B/C/D (Val-160)")
    ax.legend()
    _save("fig07_condition_breakdown.png")

    # Fig 08: Long-Tail Medium vs Tail Performance
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax_i, (mk, title) in enumerate([("E_u0_mean", "Global Editable E_u0 (%)"), ("road_editable_mean", "Road Editable (%)")]):
        for i, (v, col) in enumerate([("B_original", "#64748b"), ("I0", "#f59e0b"), ("I6", "#2563eb")]):
            ys = [_flt(next((r.get(mk) for r in pg_sum if r["group"] == g and r["variant"] == v), 0.0), 0.0) * 100.0 for g in ("Medium", "Tail")]
            axes[ax_i].bar(np.arange(2) + (i - 1) * 0.25, ys, width=0.25, label=v, color=col)
        axes[ax_i].set_xticks([0, 1]); axes[ax_i].set_xticklabels(["Medium (96)", "Tail (64)"])
        axes[ax_i].set_title(title); axes[ax_i].legend()
    _save("fig08_medium_vs_tail.png")

    # Fig 09: Per-Country Scatter (I0 vs I6 E_u0 across 63 countries)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    c_i0 = {r["country"]: _flt(r["E_u0_mean"]) * 100.0 for r in pc_sum if r["variant"] == "I0"}
    c_i6 = {r["country"]: _flt(r["E_u0_mean"]) * 100.0 for r in pc_sum if r["variant"] == "I6"}
    c_grp = {r["country"]: r["group"] for r in pc_sum if r["variant"] == "I6"}
    xs_m, ys_m, xs_t, ys_t = [], [], [], []
    for c in c_i6:
        if c in c_i0 and math.isfinite(c_i0[c]) and math.isfinite(c_i6[c]):
            if c_grp.get(c) == "Tail":
                xs_t.append(c_i0[c]); ys_t.append(c_i6[c])
            else:
                xs_m.append(c_i0[c]); ys_m.append(c_i6[c])
    ax.scatter(xs_m, ys_m, c="#2563eb", label="Medium countries", alpha=0.8)
    ax.scatter(xs_t, ys_t, c="#f59e0b", marker="^", label="Tail countries", alpha=0.85)
    lim = [0, 100]
    ax.plot(lim, lim, "r--", alpha=0.6)
    ax.set_xlabel("I0 Country Mean Editable (%)"); ax.set_ylabel("I6 Country Mean Editable (%)")
    ax.set_title(f"Country-Level Generalization Across {len(c_i6)} Countries")
    ax.legend()
    _save("fig09_country_scatter.png")

    # Fig 10: Generalization Gap (Dev-40 vs Val-160 Paired Deltas I6 - I0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g_sub = [r for r in gap_rows if r["comparison"] == "I6 - I0" and r["metric"] in ("E_u0_frac", "road_editable_frac")]
    if g_sub:
        lbls = [r["metric"] for r in g_sub]
        d_v = [_flt(r["dev40_mean_delta"], 0.0) * 100.0 for r in g_sub]
        v_v = [_flt(r["val160_mean_delta"], 0.0) * 100.0 for r in g_sub]
        xg = np.arange(len(lbls))
        ax.bar(xg - 0.18, d_v, width=0.35, label="Dev-40 (Round 11.7)", color="#f59e0b")
        ax.bar(xg + 0.18, v_v, width=0.35, label="Val-160 (Round 11.8)", color="#2563eb")
        ax.set_xticks(xg); ax.set_xticklabels(lbls)
        ax.set_ylabel("Paired Gain I6 - I0 (pp)")
        ax.set_title("Generalization Gap: Dev-40 vs Unseen Val-160")
        ax.legend()
    _save("fig10_generalization_gap.png")

    # Fig 11: Blinded Audit Set A HT Recall vs Precision Across 3 Safety Layers
    fig, ax = plt.subplots(figsize=(10, 4.5))
    b_ht = [r for r in blind_sum if r["scope"] == "SetA_Probability_Markings" and r["weighting"] == "ht_ratio_estimator"]
    layers = ["raw_marking", "stage1_combined", "final_keep"]
    xl = np.arange(len(layers))
    for i, (v, col) in enumerate([("B_original", "#64748b"), ("I0", "#f59e0b"), ("I1", "#10b981"), ("I6", "#2563eb")]):
        ys = [_flt(next((r.get("recall") for r in b_ht if r["variant"] == v and r["layer"] == ly), 0.0), 0.0) * 100.0 for ly in layers]
        ax.bar(xl + (i - 1.5) * 0.2, ys, width=0.2, label=v, color=col)
    ax.set_xticks(xl); ax.set_xticklabels(["Layer 1: Raw Marking", "Layer 2: Stage 1 Prot", "Layer 3: Final Keep"])
    ax.set_ylabel("HT-Weighted Marking Recall (%)")
    ax.set_title("Independent Blinded Audit (Set A Probability, 2,400 pts): 3-Layer Marking Recall")
    ax.set_ylim(0, 108); ax.legend()
    _save("fig11_blinded_3layer_recall.png")

    # Fig 12: Per-Category Final Keep Protection Rate (25 Fine Labels)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    if targ_sum:
        ts_sorted = sorted(targ_sum, key=lambda r: -int(r["n_pts"]))[:18]
        yl = [f"{r['fine_label']} (n={r['n_pts']})" for r in ts_sorted][::-1]
        y0 = [_flt(r["I0_keep_rate"], 0.0) * 100.0 for r in ts_sorted][::-1]
        y6 = [_flt(r["I6_keep_rate"], 0.0) * 100.0 for r in ts_sorted][::-1]
        yy = np.arange(len(yl))
        ax.barh(yy - 0.18, y0, height=0.35, label="I0 Final Keep %", color="#f59e0b")
        ax.barh(yy + 0.18, y6, height=0.35, label="I6 Final Keep %", color="#2563eb")
        ax.set_yticks(yy); ax.set_yticklabels(yl, fontsize=8)
        ax.set_xlabel("Final Keep Rate (%)")
        ax.set_title("Blinded Audit Per-Category Final Keep Rate (Top 18 Labels, I0 vs I6)")
        ax.legend()
    _save("fig12_per_category_keep_rates.png")

    # Fig 13: Sampling Weight Diagnostics (ESS & Top-1 Source Weight Share vs R11.6)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if wt_rows:
        sn = [r["stratum"] for r in wt_rows]
        ess_v = [_flt(r["ess"], 0.0) for r in wt_rows]
        top1_v = [_flt(r["top1_weight_share"], 0.0) * 100.0 for r in wt_rows]
        axes[0].barh(sn, ess_v, color="#0ea5e9")
        axes[0].set_title("Effective Sample Size (ESS) by Set A Stratum")
        axes[1].barh(sn, top1_v, color="#f59e0b")
        axes[1].axvline(53.93, color="red", linestyle="--", label="R11.6 A08 max (53.93%)")
        axes[1].set_title("Top-1 Source Weight Share (%) per Stratum")
        axes[1].legend()
    _save("fig13_sampling_weights_ess.png")

    # Fig 14: Module Contribution & Exclusive Protection Pixels
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if mod_rows:
        mkeys = ["excl_P_marking_M4", "excl_P_wide_paint", "excl_P_faded_paint", "excl_P_UI_navigation", "excl_P_thin", "excl_P_other_T1"]
        mlbls = ["M4 Mark", "Wide Paint", "Faded Paint", "Nav UI", "Thin-B0", "Other T1"]
        vals = [float(np.mean([_flt(r.get(k), 0.0) for r in mod_rows])) for k in mkeys]
        ax.bar(mlbls, vals, color=["#f59e0b", "#ec4899", "#a855f7", "#ef4444", "#06b6d4", "#64748b"])
        ax.set_ylabel("Mean Exclusive Protected Pixels / Image")
        ax.set_title("Exclusive Geographic Protection Contribution by Module (Val-160)")
    _save("fig14_module_contribution.png")

    # Fig 15: XAI Stability — |delta_u| vs IoU Scatter (I0 -> I6)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    xd6 = [r for r in x_delta if r["pair"] == "I0_to_I6" and math.isfinite(_flt(r.get("delta_u")))]
    if xd6:
        ious = [_flt(r["iou"]) for r in xd6]
        dus = [abs(_flt(r["delta_u"])) for r in xd6]
        flips = [str(r["permission_flipped"]).lower() == "true" for r in xd6]
        ax.scatter([x for x, f in zip(ious, flips) if not f], [y for y, f in zip(dus, flips) if not f], s=14, alpha=0.45, c="#64748b", label="No permission flip")
        ax.scatter([x for x, f in zip(ious, flips) if f], [y for y, f in zip(dus, flips) if f], s=26, alpha=0.85, c="#ef4444", label="Permission flipped")
        ax.axvline(0.80, color="orange", linestyle="--", alpha=0.7)
        ax.set_xlabel("Stage 2 Region Mask IoU (I0 vs I6)"); ax.set_ylabel("|Delta u|")
        ax.set_title(f"Stage 2 XAI Perturbation Sensitivity Across Val-160 (n={len(xd6)} changed regions)")
        ax.legend()
    _save("fig15_xai_iou_vs_delta_u.png")

    # Fig 16: Controlled Frozen-Control Replay Attribution
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if x_rep:
        attr_c = Counter(r.get("dominant_driver", r.get("primary_driver", r.get("attribution", "unknown"))) for r in x_rep)
        lbls_a = list(attr_c.keys())
        vals_a = list(attr_c.values())
        cols_a = ["#2563eb" if k == "geometry" else ("#ef4444" if k == "control_realization" else "#94a3b8") for k in lbls_a]
        ax.bar(lbls_a, vals_a, color=cols_a)
        for xi, yi in enumerate(vals_a):
            ax.text(xi, yi + 0.5, str(yi), ha="center", va="bottom", fontweight="bold")
        ax.set_title(f"Controlled Frozen-Control Replay Attribution (n={len(x_rep)} regions across {len({r['sample_id'] for r in x_rep})} unseen sources)")
        ax.set_ylabel("Number of Changed Regions")
    else:
        ax.text(0.5, 0.5, "Zero controlled replay records", ha="center", va="center")
    _save("fig16_controlled_replay_attribution.png")

    # Fig 17: Scene Eligibility S3 Distribution Across 4 Conditions (160 x 4 = 640 decisions)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if sc_rows:
        conds = ["A", "B", "C", "D"]
        st_types = ["eligible", "caution", "ineligible"]
        cols = {"eligible": "#10b981", "caution": "#f59e0b", "ineligible": "#ef4444"}
        xc = np.arange(4)
        bottom = np.zeros(4)
        for st in st_types:
            ys = np.array([sum(1 for r in sc_rows if r["eval_condition"] == c and r["S3_status"] == st) for c in conds])
            ax.bar(xc, ys, bottom=bottom, label=st, color=cols[st])
            bottom += ys
        ax.set_xticks(xc); ax.set_xticklabels(["Cond A", "Cond B", "Cond C", "Cond D"])
        ax.set_ylabel("Number of Images (of 160)")
        ax.set_title("Scene Eligibility S3 Routing Across All 4 Conditions (640 Decisions)")
        ax.legend()
    _save("fig17_scene_eligibility_4cond.png")

    # Fig 18: Component-Level Audit Precision by Origin
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if comp_rows:
        origs = [r["origin_kind"] for r in comp_rows]
        n_cs = [int(r["n_components"]) for r in comp_rows]
        ax.barh(origs, n_cs, color="#6366f1")
        ax.set_xlabel("Audited Component Count")
        ax.set_title(f"Component-Level Blinded Audit Distribution (Total={sum(n_cs)})")
    _save("fig18_component_audit.png")

    # Fig 19: Runtime Breakdown & 1,323-Source CPU Projection
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if rt_rows:
        comps = [("m4_cpu_s", "M4 Marking"), ("wide_faded_cpu_s", "Wide/Faded"), ("nav_ui_cpu_s", "Nav UI"), ("thin_filter_cpu_s", "Thin-B0 Filter")]
        means = [float(np.mean([_flt(r[k], 0.0) for r in rt_rows])) for k, _ in comps]
        p95s = [float(np.percentile([_flt(r[k], 0.0) for r in rt_rows], 95)) for k, _ in comps]
        xr = np.arange(len(comps))
        ax.bar(xr - 0.18, means, width=0.35, label="Mean (s/img)", color="#2563eb")
        ax.bar(xr + 0.18, p95s, width=0.35, label="P95 (s/img)", color="#f59e0b")
        ax.set_xticks(xr); ax.set_xticklabels([l for _, l in comps])
        ax.set_ylabel("CPU Time per Image (seconds)")
        ax.set_title(f"Incremental Stage 1 CPU Overhead (Sum Mean={sum(means):.3f}s -> 1,323 imgs = {sum(means)*1323/3600:.2f} CPU-h)")
        ax.legend()
    _save("fig19_runtime_profile.png")

    # Fig 20: Visual Review 7-Class Verdict Breakdown (All 160 Unseen Sources)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    verdicts = ["STRONGLY_IMPROVED", "IMPROVED", "NEUTRAL", "CONDITIONAL", "STAGE1_REGRESSION", "STAGE2_REGRESSION", "SAFETY_REGRESSION"]
    vc = Counter(r["verdict"] for r in vis_rows)
    cols_v = ["#059669", "#10b981", "#64748b", "#f59e0b", "#f97316", "#ec4899", "#ef4444"]
    ax.bar(verdicts, [vc.get(v, 0) for v in verdicts], color=cols_v)
    plt.xticks(rotation=20, ha="right")
    ax.set_ylabel("Number of Sources (of 160)")
    ax.set_title("Direct Visual Review Verdict Distribution Across All 160 Unseen Sources")
    _save("fig20_visual_review_verdicts.png")

    return saved


def build_interactive_html(rdir: Path, board_info: dict[str, Any], fig_list: list[str]) -> dict[str, Any]:
    """Build offline dark-theme interactive HTML gallery for all 160 unseen sources (ZERO CDN!)."""
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    vis_rows = {r["sample_id"]: r for r in _read_csv(rdir / "visual-review.csv")}
    crit_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for cr in _read_csv(rdir / "critical-regressions.csv"):
        crit_by_sid[cr["sample_id"]].append(cr)

    by_v_sid: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in per_slot:
        by_v_sid[r["variant"]][r["sample_id"]] = r

    sids = sorted(by_v_sid.get("I6", {}).keys())
    items: list[dict[str, Any]] = []
    for sid in sids:
        rb = by_v_sid["B_original"][sid]
        r0 = by_v_sid["I0"][sid]
        r1 = by_v_sid["I1"][sid]
        r6 = by_v_sid["I6"][sid]
        cond = r6["condition"]
        vr = vis_rows.get(sid, {})
        c_list = crit_by_sid.get(sid, [])
        items.append({
            "sid": sid,
            "source_id": r6["source_id"],
            "condition": cond,
            "country": r6["country"],
            "group": r6["group"],
            "scene_bucket": r6.get("scene_bucket", ""),
            "s3_scene": r6["scene_type"],
            "s3_status": r6["eligibility_status"],
            "verdict": vr.get("verdict", "PENDING_REVIEW"),
            "review_vi": vr.get("explanation_vi", f"{sid} ({r6['country']}, {cond}): Chờ cập nhật nhận xét trực quan chi tiết."),
            "e_b": round(_flt(rb["E_u0_frac"], 0.0) * 100.0, 2),
            "e_i0": round(_flt(r0["E_u0_frac"], 0.0) * 100.0, 2),
            "e_i1": round(_flt(r1["E_u0_frac"], 0.0) * 100.0, 2),
            "e_i6": round(_flt(r6["E_u0_frac"], 0.0) * 100.0, 2),
            "de_i0": round((_flt(r6["E_u0_frac"], 0.0) - _flt(r0["E_u0_frac"], 0.0)) * 100.0, 2),
            "de_b": round((_flt(r6["E_u0_frac"], 0.0) - _flt(rb["E_u0_frac"], 0.0)) * 100.0, 2),
            "rd_i0": round(_flt(r0["road_editable_frac"], -1.0) * 100.0, 2) if _flt(r0["road_editable_frac"]) >= 0 else None,
            "rd_i6": round(_flt(r6["road_editable_frac"], -1.0) * 100.0, 2) if _flt(r6["road_editable_frac"]) >= 0 else None,
            "cc_i0": int(r0["road_keep_cc"]),
            "cc_i6": int(r6["road_keep_cc"]),
            "ind_px": int(r6["indirect_k_to_lr_px"]) + int(r6["indirect_lr_to_k_px"]),
            "n_crit": len(c_list),
            "has_crit_inpaint": any(c["severity"] == "HIGH_INPAINT" for c in c_list),
            "thumb_orig": f"thumbs/{sid}_orig.jpg",
            "thumb_i6": f"thumbs/{sid}_i6.jpg",
            "orig": f"viz/{sid}/orig_X.jpg",
            "klr_B": f"viz/{sid}/B_original_klr.jpg",
            "klr_I0": f"viz/{sid}/I0_klr.jpg",
            "klr_I1": f"viz/{sid}/I1_klr.jpg",
            "klr_I6": f"viz/{sid}/I6_klr.jpg",
            "boardA": f"boards/{cond}/{sid}_boardA_seg.jpg",
            "boardB": f"boards/{cond}/{sid}_boardB_perm.jpg",
            "boardC": f"boards/{cond}/{sid}_boardC_safety.jpg",
            "crop1": f"crops/{cond}/{sid}_crop1_road.jpg",
            "crop2": f"crops/{cond}/{sid}_crop2_upper.jpg",
            "masks": {
                "mark": f"viz/{sid}/mask_final_mark.png",
                "wf": f"viz/{sid}/mask_wide_faded.png",
                "thin": f"viz/{sid}/mask_thin_b0.png",
                "unav": f"viz/{sid}/mask_ui_nav.png",
                "rel": f"viz/{sid}/mask_rel_bg.png",
                "ind": f"viz/{sid}/mask_ind_flip.png",
            },
        })

    data_json = json.dumps(items, ensure_ascii=False)
    figs_json = json.dumps(fig_list)

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>GeoCERA Round 11.8 — 160-Source Independent Generalization Gallery</title>
<style>
:root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mut:#8b949e; --acc:#58a6ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--tx); }}
header {{ padding:14px 20px; border-bottom:1px solid var(--bd); background:#0b0f14; position:sticky; top:0; z-index:20; }}
h1 {{ margin:0 0 6px; font-size:18px; }}
.sub {{ color:var(--mut); font-size:12px; }}
.bar {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; align-items:center; }}
select,input,button {{ background:#1f242c; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:5px 9px; font-size:12px; }}
button:hover {{ border-color:var(--acc); cursor:pointer; }}
button.active {{ background:#1f6feb; border-color:#388bfd; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; padding:16px 20px; }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; cursor:pointer; transition:border-color .15s; }}
.card:hover {{ border-color:var(--acc); }}
.thumbs {{ display:grid; grid-template-columns:1fr 1fr; gap:2px; background:#000; }}
.thumbs img {{ width:100%; height:92px; object-fit:cover; display:block; }}
.meta {{ padding:8px 10px; font-size:12px; }}
.row {{ display:flex; justify-content:space-between; gap:6px; align-items:center; }}
.badge {{ padding:2px 6px; border-radius:4px; font-size:10px; font-weight:600; }}
.b-ok {{ background:#143622; color:#3fb950; }}
.b-warn {{ background:#3a2a0b; color:#e3b341; }}
.b-bad {{ background:#3d1619; color:#f85149; }}
.b-mut {{ background:#21262d; color:#8b949e; }}
.note {{ color:#c9d1d9; font-size:11px; margin-top:5px; line-height:1.35; max-height:46px; overflow:hidden; }}
#modal {{ display:none; position:fixed; inset:0; background:rgba(5,8,12,.92); z-index:50; overflow:auto; padding:18px; }}
.mbox {{ max-width:1460px; margin:0 auto; background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px; }}
.viewer {{ position:relative; overflow:auto; max-height:66vh; background:#000; border:1px solid var(--bd); border-radius:6px; }}
.stack {{ position:relative; display:inline-block; transform-origin:0 0; }}
.stack img.base {{ display:block; max-width:none; }}
.clip-top {{ position:absolute; inset:0; overflow:hidden; pointer-events:none; }}
.clip-top img {{ display:block; max-width:none; }}
.mask-ov {{ position:absolute; inset:0; pointer-events:none; mix-blend-mode:screen; opacity:0.65; }}
.boards-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:10px; margin-top:12px; }}
.boards-row img {{ width:100%; border:1px solid var(--bd); border-radius:6px; }}
.figs {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:12px; padding:16px 20px; }}
.figs img {{ width:100%; background:#fff; border-radius:6px; border:1px solid var(--bd); }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 Round 11.8 — Independent Generalization Validation (160 Unseen Sources)</h1>
  <div class="sub">Frozen Candidate I6 vs B_original / I0 / I1 | 100% Offline (Zero CDN) | Press Esc to close modal, Left/Right arrows to browse</div>
  <div class="bar">
    <button id="tabCards" class="active" onclick="showTab('cards')">160 Sources</button>
    <button id="tabFigs" onclick="showTab('figs')">20 Figures</button>
    <input id="qSearch" placeholder="Search ID / country / note..." oninput="renderGrid()"/>
    <select id="fCond" onchange="renderGrid()"><option value="">All Cond</option><option>A</option><option>B</option><option>C</option><option>D</option></select>
    <select id="fGroup" onchange="renderGrid()"><option value="">All Group</option><option>Medium</option><option>Tail</option></select>
    <select id="fElig" onchange="renderGrid()"><option value="">All S3</option><option>eligible</option><option>caution</option><option>ineligible</option></select>
    <select id="fVerdict" onchange="renderGrid()"><option value="">All Verdict</option><option>STRONGLY_IMPROVED</option><option>IMPROVED</option><option>NEUTRAL</option><option>CONDITIONAL</option><option>STAGE1_REGRESSION</option><option>STAGE2_REGRESSION</option><option>SAFETY_REGRESSION</option></select>
    <select id="fSort" onchange="renderGrid()"><option value="sid">Sort: Sample ID</option><option value="de_desc">Delta E_u0 (High->Low)</option><option value="de_asc">Delta E_u0 (Low->High)</option><option value="crit">Critical Regressions First</option><option value="ind">Indirect XAI Flip px</option></select>
    <label style="font-size:12px;"><input type="checkbox" id="chkBlind" onchange="renderGrid()"/> Blind Mode (hide metrics/variants)</label>
    <span id="cntLbl" class="sub"></span>
  </div>
</header>
<div id="grid" class="grid"></div>
<div id="figs" class="figs" style="display:none;"></div>

<div id="modal">
  <div class="mbox">
    <div class="row" style="margin-bottom:8px;">
      <strong id="mTitle"></strong>
      <div class="bar" style="margin:0;">
        <button onclick="stepModal(-1)">&larr; Prev</button>
        <button onclick="stepModal(1)">Next &rarr;</button>
        <button onclick="closeModal()">Close (Esc)</button>
      </div>
    </div>
    <div class="bar" style="margin-bottom:8px;">
      <label>Left:</label>
      <select id="selLeft" onchange="updateViewer()"><option value="orig">Original X</option><option value="klr_B">B_original</option><option value="klr_I0" selected>I0 Baseline</option><option value="klr_I1">I1 Fallback</option><option value="klr_I6">I6 Frozen</option></select>
      <label>Right (Slider):</label>
      <select id="selRight" onchange="updateViewer()"><option value="orig">Original X</option><option value="klr_B">B_original</option><option value="klr_I0">I0 Baseline</option><option value="klr_I1">I1 Fallback</option><option value="klr_I6" selected>I6 Frozen</option></select>
      <label>Split: <input id="rngSplit" type="range" min="0" max="100" value="50" oninput="updateSplit()"/></label>
      <label>Zoom: <select id="selZoom" onchange="updateZoom()"><option value="0.6">60%</option><option value="0.85" selected>85%</option><option value="1">100% Native 1:1</option><option value="1.5">150%</option><option value="2">200%</option></select></label>
      <label><input type="checkbox" id="ovMark" onchange="updateMasks()"/> Mark</label>
      <label><input type="checkbox" id="ovWf" onchange="updateMasks()"/> Wide/Faded</label>
      <label><input type="checkbox" id="ovThin" onchange="updateMasks()"/> Thin-B0</label>
      <label><input type="checkbox" id="ovNav" onchange="updateMasks()"/> NavUI</label>
      <label><input type="checkbox" id="ovInd" onchange="updateMasks()"/> XAI-Flip</label>
      <span id="pxCoord" class="sub">Hover image for (x,y)</span>
    </div>
    <div class="viewer" id="viewerBox">
      <div class="stack" id="imgStack" onmousemove="trackPx(event)">
        <img id="imgLeft" class="base" src=""/>
        <div class="clip-top" id="clipRight"><img id="imgRight" src=""/></div>
        <img id="mMark" class="mask-ov" style="display:none;filter:sepia(1) saturate(6) hue-rotate(10deg);"/>
        <img id="mWf" class="mask-ov" style="display:none;filter:sepia(1) saturate(8) hue-rotate(285deg);"/>
        <img id="mThin" class="mask-ov" style="display:none;filter:sepia(1) saturate(8) hue-rotate(155deg);"/>
        <img id="mNav" class="mask-ov" style="display:none;filter:sepia(1) saturate(8) hue-rotate(320deg);"/>
        <img id="mInd" class="mask-ov" style="display:none;filter:sepia(1) saturate(8) hue-rotate(350deg);"/>
      </div>
    </div>
    <p id="mNote" style="font-size:13px;line-height:1.45;margin:10px 0;"></p>
    <div class="boards-row">
      <img id="mBoardA" loading="lazy"/>
      <img id="mBoardB" loading="lazy"/>
      <img id="mBoardC" loading="lazy"/>
      <img id="mCrop1" loading="lazy"/>
      <img id="mCrop2" loading="lazy"/>
    </div>
  </div>
</div>

<script>
const ITEMS = {data_json};
const FIGS = {figs_json};
let FILTERED = ITEMS.slice();
let CUR_IDX = 0;

function showTab(t) {{
  document.getElementById('grid').style.display = t === 'cards' ? 'grid' : 'none';
  document.getElementById('figs').style.display = t === 'figs' ? 'grid' : 'none';
  document.getElementById('tabCards').classList.toggle('active', t === 'cards');
  document.getElementById('tabFigs').classList.toggle('active', t === 'figs');
  if (t === 'figs' && document.getElementById('figs').children.length === 0) {{
    document.getElementById('figs').innerHTML = FIGS.map(f => `<div class="card"><img loading="lazy" src="figures/${{f}}"/><div class="meta">${{f}}</div></div>`).join('');
  }}
}}

function badgeClass(v) {{
  if (v === 'STRONGLY_IMPROVED' || v === 'IMPROVED') return 'b-ok';
  if (v === 'NEUTRAL' || v === 'CONDITIONAL') return 'b-warn';
  if (v.includes('REGRESSION')) return 'b-bad';
  return 'b-mut';
}}

function renderGrid() {{
  const q = document.getElementById('qSearch').value.toLowerCase();
  const fc = document.getElementById('fCond').value;
  const fg = document.getElementById('fGroup').value;
  const fe = document.getElementById('fElig').value;
  const fv = document.getElementById('fVerdict').value;
  const srt = document.getElementById('fSort').value;
  const blind = document.getElementById('chkBlind').checked;

  FILTERED = ITEMS.filter(it => {{
    if (fc && it.condition !== fc) return false;
    if (fg && it.group !== fg) return false;
    if (fe && it.s3_status !== fe) return false;
    if (fv && it.verdict !== fv) return false;
    if (q && !(it.sid.toLowerCase().includes(q) || it.country.toLowerCase().includes(q) || it.review_vi.toLowerCase().includes(q))) return false;
    return true;
  }});

  if (srt === 'de_desc') FILTERED.sort((a,b) => b.de_i0 - a.de_i0);
  else if (srt === 'de_asc') FILTERED.sort((a,b) => a.de_i0 - b.de_i0);
  else if (srt === 'crit') FILTERED.sort((a,b) => (b.n_crit - a.n_crit) || (b.ind_px - a.ind_px));
  else if (srt === 'ind') FILTERED.sort((a,b) => b.ind_px - a.ind_px);
  else FILTERED.sort((a,b) => a.sid.localeCompare(b.sid));

  document.getElementById('cntLbl').textContent = `Showing ${{FILTERED.length}} / ${{ITEMS.length}} sources`;
  const g = document.getElementById('grid');
  g.innerHTML = FILTERED.map((it, idx) => `
    <div class="card" onclick="openModal(${{idx}})">
      <div class="thumbs">
        <img loading="lazy" src="${{it.thumb_orig}}" alt="${{it.sid}} orig"/>
        <img loading="lazy" src="${{blind ? it.thumb_orig : it.thumb_i6}}" alt="${{it.sid}} I6"/>
      </div>
      <div class="meta">
        <div class="row"><strong>${{it.sid}}</strong><span class="badge ${{badgeClass(it.verdict)}}">${{blind ? 'BLIND' : it.verdict}}</span></div>
        <div class="sub">${{blind ? 'Country hidden' : `${{it.country}} | ${{it.condition}} | ${{it.group}} | S3=${{it.s3_status}}`}}</div>
        ${{blind ? '' : `<div class="sub">E_u0: B=${{it.e_b}}% &rarr; I0=${{it.e_i0}}% &rarr; I6=${{it.e_i6}}% (${{it.de_i0>=0?'+':''}}${{it.de_i0}}pp) | CC:${{it.cc_i0}}&rarr;${{it.cc_i6}} ${{it.n_crit>0?`| CRIT:${{it.n_crit}}`:''}}</div>`}}
        <div class="note">${{blind ? '' : it.review_vi}}</div>
      </div>
    </div>
  `).join('');
}}

function openModal(idx) {{
  CUR_IDX = idx;
  const it = FILTERED[CUR_IDX];
  if (!it) return;
  document.getElementById('modal').style.display = 'block';
  document.getElementById('mTitle').textContent = `${{it.sid}} (${{it.source_id}}) — ${{it.country}} | Cond ${{it.condition}} | ${{it.group}} | S3=${{it.s3_scene}}/${{it.s3_status}} | ${{it.verdict}}`;
  document.getElementById('mNote').textContent = `E_u0: B_orig=${{it.e_b}}% -> I0=${{it.e_i0}}% -> I1=${{it.e_i1}}% -> I6=${{it.e_i6}}% (I6-I0=${{it.de_i0>=0?'+':''}}${{it.de_i0}}pp, Road CC ${{it.cc_i0}}->${{it.cc_i6}}, Indirect XAI=${{it.ind_px}}px). Nhận xét: ${{it.review_vi}}`;
  document.getElementById('mBoardA').src = it.boardA;
  document.getElementById('mBoardB').src = it.boardB;
  document.getElementById('mBoardC').src = it.boardC;
  document.getElementById('mCrop1').src = it.crop1;
  document.getElementById('mCrop2').src = it.crop2;
  document.getElementById('mMark').src = it.masks.mark;
  document.getElementById('mWf').src = it.masks.wf;
  document.getElementById('mThin').src = it.masks.thin;
  document.getElementById('mNav').src = it.masks.unav;
  document.getElementById('mInd').src = it.masks.ind;
  updateViewer();
  updateMasks();
  updateZoom();
}}

function closeModal() {{ document.getElementById('modal').style.display = 'none'; }}
function stepModal(d) {{ openModal((CUR_IDX + d + FILTERED.length) % FILTERED.length); }}
function updateViewer() {{
  const it = FILTERED[CUR_IDX];
  if (!it) return;
  document.getElementById('imgLeft').src = it[document.getElementById('selLeft').value];
  document.getElementById('imgRight').src = it[document.getElementById('selRight').value];
  updateSplit();
}}
function updateSplit() {{
  const pct = Number(document.getElementById('rngSplit').value);
  document.getElementById('clipRight').style.clipPath = `inset(0 0 0 ${{pct}}%)`;
}}
function updateZoom() {{
  const z = Number(document.getElementById('selZoom').value);
  document.getElementById('imgStack').style.transform = `scale(${{z}})`;
}}
function updateMasks() {{
  document.getElementById('mMark').style.display = document.getElementById('ovMark').checked ? 'block' : 'none';
  document.getElementById('mWf').style.display = document.getElementById('ovWf').checked ? 'block' : 'none';
  document.getElementById('mThin').style.display = document.getElementById('ovThin').checked ? 'block' : 'none';
  document.getElementById('mNav').style.display = document.getElementById('ovNav').checked ? 'block' : 'none';
  document.getElementById('mInd').style.display = document.getElementById('ovInd').checked ? 'block' : 'none';
}}
function trackPx(ev) {{
  const img = document.getElementById('imgLeft');
  const rect = img.getBoundingClientRect();
  const z = Number(document.getElementById('selZoom').value);
  const x = Math.max(0, Math.round((ev.clientX - rect.left) / z));
  const y = Math.max(0, Math.round((ev.clientY - rect.top) / z));
  document.getElementById('pxCoord').textContent = `Native (x=${{x}}, y=${{y}})`;
}}
document.addEventListener('keydown', e => {{
  if (document.getElementById('modal').style.display !== 'block') return;
  if (e.key === 'Escape') closeModal();
  else if (e.key === 'ArrowLeft') stepModal(-1);
  else if (e.key === 'ArrowRight') stepModal(1);
}});
renderGrid();
</script>
</body>
</html>
"""
    index_path = rdir / "index.html"
    index_path.write_text(html, encoding="utf-8")

    # Automated asset existence & zero-CDN check (NOT claimed as browser functional test!)
    missing_assets: list[str] = []
    for it in items:
        for k in ("thumb_orig", "thumb_i6", "orig", "klr_B", "klr_I0", "klr_I1", "klr_I6", "boardA", "boardB", "boardC", "crop1", "crop2"):
            if not (rdir / it[k]).is_file():
                missing_assets.append(it[k])
    for f in fig_list:
        if not (rdir / "figures" / f).is_file():
            missing_assets.append(f"figures/{f}")

    has_cdn = ("http://" in html) or ("https://" in html)
    unique_reviews = len({it["review_vi"] for it in items})
    val_rep = {
        "schema_version": 1,
        "n_sources_indexed": len(items),
        "n_boards": board_info["n_boards"],
        "n_crops": board_info["n_crops"],
        "n_figures": len(fig_list),
        "unique_vietnamese_explanations": unique_reviews,
        "zero_external_cdn_links": not has_cdn,
        "n_missing_assets": len(missing_assets),
        "missing_assets_sample": missing_assets[:20],
        "asset_check_passed": len(items) == 160 and board_info["n_boards"] == 480 and board_info["n_crops"] >= 320 and len(missing_assets) == 0 and (not has_cdn),
        "browser_functional_test_status": "not_run_here_run_separately",
    }
    (rdir / "gallery-validation.json").write_text(json.dumps(val_rep, indent=2), encoding="utf-8")
    print(f"[r11.8 gallery] DONE! sources={len(items)}, boards={board_info['n_boards']}, crops={board_info['n_crops']}, figs={len(fig_list)}, missing={len(missing_assets)}", flush=True)
    return val_rep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--skip-boards", action="store_true")
    args = p.parse_args()
    if args.skip_boards:
        board_info = {
            "n_sources": len(list((args.report_dir / "viz").glob("V-*"))),
            "n_boards": len(list((args.report_dir / "boards").rglob("*.jpg"))),
            "n_crops": len(list((args.report_dir / "crops").rglob("*.jpg"))),
        }
    else:
        board_info = generate_boards_and_crops(args.report_dir)
    figs = generate_all_figures(args.report_dir)
    build_interactive_html(args.report_dir, board_info, figs)


if __name__ == "__main__":
    main()
