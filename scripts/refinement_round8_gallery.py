"""Export native visuals/boards on UIT and publish CSVs, 5 plots & interactive gallery locally for Round 8."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from geocera.experimental.round7 import aggregate_per_source_paired
from geocera.experimental.round8 import (
    R8_FACTORIAL_GRID,
    R8_VARIANTS,
    compute_factorial_3x3_effects,
    load_round8_config,
)
from refinement_round7_gallery import _fit_tile, _font, _save_jpeg, _smart_sky_crop_box, _strength_to_rgb, _write_csv


def _m_sky_overlay(ref_t: np.ndarray, m_sky: np.ndarray) -> np.ndarray:
    """Visualize M_sky = (sky U cloud) intersect R as a cyan tint over Exposure T."""
    out = ref_t.astype(np.float32).copy()
    mask = m_sky.astype(bool)
    tint = np.array([30.0, 210.0, 255.0], dtype=np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * tint
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _render_slot_board_r8(slot_dir: Path, r42_img: Image.Image, meta: dict[str, Any], out_path: Path) -> None:
    """Render full 11-row x 3-col board:
      Row 0     : Original X | Exposure T | R4.2 (R7.0 s0) + M_sky inset
      Rows 1-10 : R8.0..R8.9 across Seed 0, Seed 1, Seed 2 (all 30 logical outputs visible).
    """
    tw, th = 500, 216
    orig = Image.open(slot_dir / "original.png").convert("RGB")
    ref_t = Image.open(slot_dir / "T.png").convert("RGB")
    m_sky = np.load(slot_dir / "m_sky.npy")
    ov_img = Image.fromarray(_m_sky_overlay(np.asarray(ref_t), m_sky))

    by_vr = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}
    rows_imgs: list[list[Image.Image]] = []

    sky_tag = f"M_sky={meta['m_sky_fraction']*100:.1f}%" if meta["has_editable_sky"] else "No-sky control"
    rows_imgs.append([
        _fit_tile(orig, tw, th, f"{meta['sample_id']} Original X ({meta['source_id'].split('/')[0]})",
                  f"{meta['group']} | {sky_tag}"),
        _fit_tile(r42_img, tw, th, "R4.2 Baseline (R7.0 s0)",
                  f"T gain={meta['gain']:.2f} | sky_s={meta['sky_strength_mean']:.3f}" if meta["sky_strength_mean"] else "road-only"),
        _fit_tile(ov_img, tw, th, "Spatial ControlNet Mask M_sky",
                  "Cyan = (sky U cloud) ∩ R (K, L, UI excluded)"),
    ])

    for v in R8_VARIANTS:
        row_v = []
        for rep in (0, 1, 2):
            rec = by_vr[(v, rep)]
            im = Image.open(slot_dir / f"{v}_s{rep}" / "synthetic.png").convert("RGB")
            b_str = f"b*={rec['sky_b_mean']:+.1f}" if rec["sky_b_mean"] is not None else "no-sky"
            sub = (
                f"DINO={rec['dino_cosine']:.3f} | {b_str} | "
                f"Twi-D={rec['clip_twilight_minus_day']:+.3f} | dR80={rec['lpips_vs_r80_same_seed']:.3f}"
            )
            lbl = f"{v} (CFG={int(rec['cfg'])}, sky={rec['sky_depth_scale']:.2f}, non={rec['non_sky_depth_scale']:.2f}) s{rep}"
            row_v.append(_fit_tile(im, tw, th, lbl, sub))
        rows_imgs.append(row_v)

    pad = 8
    tile_h = rows_imgs[0][0].height
    header_h = 42
    W = 3 * tw + 4 * pad
    H = header_h + len(rows_imgs) * (tile_h + pad) + pad
    board = Image.new("RGB", (W, H), (12, 14, 18))
    draw = ImageDraw.Draw(board)
    draw.text(
        (pad, 10),
        f"GeoCERA Round 8 — {meta['sample_id']} ({meta['source_id']}) | 10 Variants x 3 Seeds (30 Logical Outputs)",
        fill=(248, 250, 252), font=_font(18),
    )
    for r_i, r_tiles in enumerate(rows_imgs):
        for c_i, tile in enumerate(r_tiles):
            board.paste(tile, (pad + c_i * (tw + pad), header_h + pad + r_i * (tile_h + pad)))
    _save_jpeg(board, out_path, quality=88)


def _render_slot_highlight_r8(slot_dir: Path, meta: dict[str, Any], out_path: Path) -> None:
    """3x3 full scene (Original X, T, R8.0, R8.1, R8.4, R8.5, R8.6, R8.8, R8.9 at s0)
    + bottom 1x6 exact 1:1 native crops (Original X, R8.0, R8.4, R8.5, R8.8, R8.9)."""
    orig = Image.open(slot_dir / "original.png").convert("RGB")
    ref_t = Image.open(slot_dir / "T.png").convert("RGB")
    s_map = np.load(slot_dir / "strength.npy")
    by_vr = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}

    key_vars = [
        ("R8.0", "R8.0 (CFG7, 0.90/0.90)"),
        ("R8.1", "R8.1 (CFG4, 0.90/0.90)"),
        ("R8.4", "R8.4 (CFG7, 0.45/0.90)"),
        ("R8.5", "R8.5 (CFG7, 0.00/0.90)"),
        ("R8.6", "R8.6 (CFG10, 0.90/0.90)"),
        ("R8.8", "R8.8 (CFG10, 0.00/0.90)"),
        ("R8.9", "R8.9 (Global 0.45/0.45)"),
    ]
    loaded = {v: Image.open(slot_dir / f"{v}_s0" / "synthetic.png").convert("RGB") for v, _ in key_vars}

    grid_items = [
        ("Original X", f"{meta['source_id'].split('/')[0]} ({meta['group']})", orig),
        ("Exposure T", f"gain={meta['gain']:.2f}", ref_t),
    ]
    for v, title in key_vars:
        r = by_vr[(v, 0)]
        bs = f"b*={r['sky_b_mean']:+.1f}" if r["sky_b_mean"] is not None else "no-sky"
        grid_items.append((title, f"DINO={r['dino_cosine']:.3f} {bs} Twi-D={r['clip_twilight_minus_day']:+.3f}", loaded[v]))

    fw, fh = 680, 293
    full_tiles = [_fit_tile(im, fw, fh, t, sub) for t, sub, im in grid_items]

    box_11 = _smart_sky_crop_box(s_map, (meta["height"], meta["width"]), cw=340, ch=260)
    crop_specs = [
        ("Original X", orig),
        ("R8.0 (CFG7,0.9)", loaded["R8.0"]),
        ("R8.4 (CFG7,0.45)", loaded["R8.4"]),
        ("R8.5 (CFG7,0.0)", loaded["R8.5"]),
        ("R8.8 (CFG10,0.0)", loaded["R8.8"]),
        ("R8.9 (Glob 0.45)", loaded["R8.9"]),
    ]
    crop_tiles = [
        _fit_tile(im.crop(box_11), 340, 260, f"1:1 — {lbl}", f"x={box_11[0]}..{box_11[2]}, y={box_11[1]}..{box_11[3]}")
        for lbl, im in crop_specs
    ]

    pad = 10
    header_h = 46
    W = max(3 * fw + 4 * pad, 6 * 340 + 7 * pad)
    rfh = full_tiles[0].height
    rch = crop_tiles[0].height
    H = header_h + 3 * rfh + rch + 6 * pad
    canvas = Image.new("RGB", (W, H), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        f"Round 8 Highlight — {meta['sample_id']} ({meta['source_id']}) | CFG × Spatial ControlNet + 1:1 Native Crops",
        fill=(248, 250, 252), font=_font(20),
    )
    x_off = (W - (3 * fw + 2 * pad)) // 2
    for idx, tile in enumerate(full_tiles):
        r, c = divmod(idx, 3)
        canvas.paste(tile, (x_off + c * (fw + pad), header_h + pad + r * (rfh + pad)))
    y_crop = header_h + 4 * pad + 3 * rfh
    x_c_off = (W - (6 * 340 + 5 * pad)) // 2
    for idx, tile in enumerate(crop_tiles):
        canvas.paste(tile, (x_c_off + idx * (340 + pad), y_crop))
    _save_jpeg(canvas, out_path, quality=90)


def cmd_export(args: argparse.Namespace) -> None:
    r8_cfg = load_round8_config(args.r8_config)
    run_root = args.run_root
    r7_slots_root = args.r7_slots_root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for fname in ("protocol-manifest.json", "seed-manifest.json", "smoke-verification.json"):
        src = run_root / fname
        if src.exists():
            shutil.copy2(src, out / fname)
    for sf in sorted(run_root.glob("shard-stats-*.json")):
        shutil.copy2(sf, out / sf.name)

    all_slots: list[dict[str, Any]] = []
    all_diags: dict[str, Any] = {}
    unique_native_written = 0

    for sid in r8_cfg["slots"]:
        slot_dir = run_root / "slots" / sid
        res_file = slot_dir / "slot-result.json"
        if not res_file.exists():
            raise FileNotFoundError(f"Missing slot-result.json for {sid} in {slot_dir}")
        meta = json.loads(res_file.read_text(encoding="utf-8"))
        diag_file = slot_dir / "controlnet-diag.json"
        if diag_file.exists():
            all_diags[sid] = json.loads(diag_file.read_text(encoding="utf-8"))

        nat_dir = out / "native" / sid
        orig_im = Image.open(slot_dir / "original.png").convert("RGB")
        t_im = Image.open(slot_dir / "T.png").convert("RGB")
        r42_src = r7_slots_root / sid / "R7.0_s0" / "synthetic.png"
        r42_im = Image.open(r42_src).convert("RGB") if r42_src.exists() else t_im

        _save_jpeg(orig_im, nat_dir / "original.jpg", quality=88)
        _save_jpeg(t_im, nat_dir / "T.jpg", quality=88)
        _save_jpeg(r42_im, nat_dir / "r42.jpg", quality=88)
        _save_jpeg(_strength_to_rgb(np.load(slot_dir / "strength.npy")), nat_dir / "strength.jpg", quality=88)
        _save_jpeg(_m_sky_overlay(np.asarray(t_im), np.load(slot_dir / "m_sky.npy")), nat_dir / "m_sky.jpg", quality=88)

        # Deduplicate native JPEGs by output_pixel_hash within slot so identical C03/C06 outputs share 1 file
        hash_to_rel: dict[str, str] = {}
        for r in meta["runs"]:
            h = r["output_pixel_hash"]
            if h not in hash_to_rel:
                fname = f"{r['variant']}_s{r['replicate']}.jpg"
                im = Image.open(slot_dir / f"{r['variant']}_s{r['replicate']}" / "synthetic.png").convert("RGB")
                _save_jpeg(im, nat_dir / fname, quality=88)
                hash_to_rel[h] = f"native/{sid}/{fname}"
                unique_native_written += 1
            r["native_jpeg"] = hash_to_rel[h]

        all_slots.append(meta)
        _render_slot_board_r8(slot_dir, r42_im, meta, out / "boards" / f"{sid}.jpg")
        _render_slot_highlight_r8(slot_dir, meta, out / "highlights" / f"{sid}_highlight.jpg")
        print(f"[export] {sid}: {len(hash_to_rel)} unique native JPEGs + board + highlight done", flush=True)

    (out / "all-slot-results.json").write_text(json.dumps(all_slots, indent=2) + "\n", encoding="utf-8")
    (out / "all-controlnet-diags.json").write_text(json.dumps(all_diags) + "\n", encoding="utf-8")
    print(f"[export] Complete: 10 slots, {unique_native_written} unique native JPEGs exported to {out}", flush=True)


def _generate_plots_r8(
    all_slots: list[dict[str, Any]],
    flat_rows: list[dict[str, Any]],
    all_diags: dict[str, Any],
    out_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sky_ids = [s["sample_id"] for s in all_slots if s["has_editable_sky"]]
    sky_no_c01_c04 = [sid for sid in sky_ids if sid not in {"C01", "C04"}]
    nosky_ids = [s["sample_id"] for s in all_slots if not s["has_editable_sky"]]

    def _src_mean_se(variant: str, metric: str, sids: list[str]) -> tuple[float, float]:
        per_src = []
        for sid in sids:
            vals = [r[metric] for r in flat_rows if r["sample_id"] == sid and r["variant"] == variant and r.get(metric) is not None]
            if vals:
                per_src.append(float(np.mean(vals)))
        if not per_src:
            return float("nan"), 0.0
        arr = np.asarray(per_src, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0

    # 1. CFG x Sky Depth Heatmaps (3x3 + R8.9 bar annotation) on Sky-editable (n=8)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    cfgs = (4.0, 7.0, 10.0)
    rhos = (1.0, 0.5, 0.0)
    rho_labels = ["0.90 (ρ=1.0)", "0.45 (ρ=0.5)", "0.00 (ρ=0.0)"]
    panels = [
        ("dino_cosine", "DINOv3 Cosine (Higher = Better)", "viridis", ".4f"),
        ("depth_consistency", "Depth Consistency (Higher = Better)", "viridis", ".4f"),
        ("sky_b_mean", "Sky Mean b* (CIELAB Warmth)", "coolwarm", "+.2f"),
        ("sky_warm_frac", "Sky Warm Pixel Fraction", "YlOrRd", ".4f"),
        ("clip_twilight_minus_day", "CLIP (Twilight − Daytime)", "YlOrRd", "+.4f"),
        ("sky_oversat_frac", "Sky Oversaturation Fraction (C*>45)", "Reds", ".4f"),
    ]
    for ax, (m, title, cmap, fmt_s) in zip(axes.flat, panels):
        mat = np.zeros((3, 3), dtype=np.float64)
        for ci, c in enumerate(cfgs):
            for ri, rh in enumerate(rhos):
                v = R8_FACTORIAL_GRID[(c, rh)]
                mat[ci, ri], _ = _src_mean_se(v, m, sky_ids)
        r89_val, _ = _src_mean_se("R8.9", m, sky_ids)
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(rho_labels, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["CFG=4", "CFG=7", "CFG=10"], fontsize=9, fontweight="bold")
        ax.set_title(f"{title}\n(R8.9 Global 0.45/0.45 = {format(r89_val, fmt_s)})", fontsize=10, fontweight="bold")
        for ci in range(3):
            for ri in range(3):
                v = R8_FACTORIAL_GRID[(cfgs[ci], rhos[ri])]
                txt = f"{v}\n{format(mat[ci, ri], fmt_s)}"
                col = "white" if (cmap == "viridis" and mat[ci, ri] < np.nanmean(mat)) else "black"
                ax.text(ri, ci, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("GeoCERA Round 8 — 3×3 CFG × Spatial Sky Depth Heatmaps (Sky-Editable Sources, n=8)", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "heatmap_cfg_x_spatial.png", dpi=170)
    plt.close(fig)

    # 2. Interaction Plots: CFG x Spatial ControlNet (Sky-editable n=8 AND excl. C01/C04 n=6) + R8.9 marker
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    rho_styles = {
        1.0: ("#374151", "o", "Sky=0.90 (ρ=1.0)"),
        0.5: ("#2563eb", "s", "Sky=0.45 (ρ=0.5)"),
        0.0: ("#d97706", "^", "Sky=0.00 (ρ=0.0)"),
    }
    inter_panels = [
        ("clip_twilight_minus_day", sky_ids, "CLIP (Twilight − Day) | Sky-Editable (n=8)"),
        ("sky_b_mean", sky_ids, "Sky Mean b* | Sky-Editable (n=8)"),
        ("dino_cosine", sky_ids, "DINOv3 Cosine | Sky-Editable (n=8)"),
        ("clip_twilight_minus_day", sky_no_c01_c04, "CLIP (Twilight − Day) | Sensitivity excl. C01 & C04 (n=6)"),
    ]
    for ax, (m, sids, title) in zip(axes.flat, inter_panels):
        for rh, (col, mk, lbl) in rho_styles.items():
            ys, es = [], []
            for c in cfgs:
                mu, se = _src_mean_se(R8_FACTORIAL_GRID[(c, rh)], m, sids)
                ys.append(mu)
                es.append(se)
            ax.errorbar(cfgs, ys, yerr=es, color=col, marker=mk, linewidth=2, markersize=7, capsize=4, label=lbl)
        mu89, se89 = _src_mean_se("R8.9", m, sids)
        ax.errorbar([7.0], [mu89], yerr=[se89], color="#dc2626", marker="X", markersize=11, capsize=4, linestyle="none", label="R8.9 Global 0.45/0.45")
        ax.set_xticks([4, 7, 10])
        ax.set_xlabel("CFG Scale", fontsize=10)
        ax.set_ylabel(m, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("GeoCERA Round 8 — CFG × Spatial ControlNet Interaction & R8.4 vs R8.9 Comparison", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "interaction_plots.png", dpi=170)
    plt.close(fig)

    # 3. Pareto Trade-off Plots (All 10 variants on Sky-editable n=8)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6), constrained_layout=True)
    v_colors = {
        "R8.0": "#111827", "R8.1": "#60a5fa", "R8.2": "#3b82f6", "R8.3": "#1d4ed8",
        "R8.4": "#10b981", "R8.5": "#047857", "R8.6": "#fbbf24", "R8.7": "#f59e0b",
        "R8.8": "#b45309", "R8.9": "#dc2626",
    }
    pareto_specs = [
        ("dino_cosine", "DINOv3 Cosine (Higher = Stronger Preservation)",
         "clip_twilight_minus_day", "CLIP (Twilight − Daytime) Margin",
         "Pareto: Preservation (DINOv3) vs Twilight Alignment (CLIP)"),
        ("nonsky_rgb_mae_vs_T", "Non-Sky RGB MAE vs T (Lower = Cleaner Foreground)",
         "sky_warm_cool_contrast", "Sky Warm–Cool Contrast P90(b*) − P10(b*)",
         "Pareto: Non-Sky Stability vs Sky Warm–Cool Contrast"),
    ]
    for ax, (xm, xl, ym, yl, title) in zip(axes, pareto_specs):
        for v in R8_VARIANTS:
            mx, ex = _src_mean_se(v, xm, sky_ids)
            my, ey = _src_mean_se(v, ym, sky_ids)
            mk = "X" if v == "R8.9" else ("*" if v == "R8.0" else "o")
            ms = 12 if v in {"R8.0", "R8.9"} else 8
            ax.errorbar(mx, my, xerr=ex, yerr=ey, fmt=mk, color=v_colors[v], markersize=ms, capsize=3, alpha=0.9)
            ax.annotate(v, (mx, my), fontsize=8.5, fontweight="bold", color=v_colors[v], xytext=(5, 4), textcoords="offset points")
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
    fig.suptitle("GeoCERA Round 8 — Pareto Trade-off Across All 10 Variants (Sky-Editable n=8)", fontsize=12.5, fontweight="bold")
    fig.savefig(fig_dir / "pareto_tradeoff.png", dpi=170)
    plt.close(fig)

    # 4. ControlNet Diagnostics: Block-level E_sky vs E_nonsky & Timestep (cond-uncond) RMS
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    diag_vars = [("R8.4", "#2563eb", "R8.4 (CFG7, ρ=0.5)"), ("R8.5", "#d97706", "R8.5 (CFG7, ρ=0.0)"),
                 ("R8.9", "#dc2626", "R8.9 (Global 0.45)"), ("R8.1", "#6b7280", "R8.1 (CFG4, ρ=1.0)"),
                 ("R8.6", "#7c3aed", "R8.6 (CFG10, ρ=1.0)")]
    # Left: Block-level pre & post E_sky (cond branch) on R8.4/R8.5/R8.9/R8.6 averaged over sky-editable slots
    block_names = [f"down_{i:02d}" for i in range(12)] + ["mid"]
    x_b = np.arange(len(block_names))
    # Pre-modulation at 0.90 (from R8.4 pre)
    for key_field, v_name, col, ls, lbl in [
        ("pre_sky_cond", "R8.4", "#111827", "--", "Pre-mod Sky RMS (scale=0.90)"),
        ("pre_nonsky_cond", "R8.4", "#059669", ":", "Non-sky RMS (R8.4, scale=0.90)"),
        ("post_sky_cond", "R8.4", "#2563eb", "-", "Post-mod Sky RMS (R8.4, ρ=0.5)"),
        ("post_sky_cond", "R8.5", "#d97706", "-", "Post-mod Sky RMS (R8.5, ρ=0.0)"),
        ("post_nonsky_cond", "R8.9", "#dc2626", "-.", "Non-sky RMS (R8.9 Global 0.45)"),
    ]:
        vals_by_b = []
        for b_i in range(len(block_names)):
            b_vals = []
            for sid in sky_ids:
                d_slot = all_diags.get(sid, {})
                for rep in (0, 1, 2):
                    d_run = d_slot.get(f"{v_name}_s{rep}")
                    if d_run and "by_block" in d_run and b_i < len(d_run["by_block"]):
                        v_num = d_run["by_block"][b_i].get(key_field)
                        if v_num is not None:
                            b_vals.append(float(v_num))
            vals_by_b.append(float(np.mean(b_vals)) if b_vals else np.nan)
        axes[0].plot(x_b, vals_by_b, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8, label=lbl)
    axes[0].set_xticks(x_b)
    axes[0].set_xticklabels(block_names, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_ylabel("ControlNet Residual RMS (Cond Branch)", fontsize=9.5)
    axes[0].set_title("ControlNet Depth Residual RMS by Block (Sky-Editable n=8)", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Right: Normalized denoising step vs RMS(cond - uncond) on Sky latents across CFG & rho
    for v_name, col, lbl in diag_vars:
        # Collect step curves on slots with 39 steps (C01, C02, C04, C07, C08, C09) for aligned x-axis
        curves = []
        for sid in sky_ids:
            d_slot = all_diags.get(sid, {})
            for rep in (0, 1, 2):
                d_run = d_slot.get(f"{v_name}_s{rep}")
                if d_run and len(d_run.get("by_step", [])) == 39:
                    c_vals = [s.get("rms_eps_delta_sky") for s in d_run["by_step"]]
                    if all(x is not None for x in c_vals):
                        curves.append(c_vals)
        if curves:
            arr = np.asarray(curves, dtype=np.float64)
            axes[1].plot(np.arange(1, 40), arr.mean(axis=0), color=col, linewidth=2, label=lbl)
    axes[1].set_xlabel("Active Denoising Step (1..39 on 39-step sky slots)", fontsize=9.5)
    axes[1].set_ylabel("RMS(ε_cond − ε_uncond) on Sky Latents", fontsize=9.5)
    axes[1].set_title("CFG Noise-Delta RMS Trajectory on Sky vs ControlNet Scale", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)
    fig.savefig(fig_dir / "controlnet_diagnostics.png", dpi=170)
    plt.close(fig)

    # 5. Seed Robustness Strip across C01-C10 for key variants
    fig, axes = plt.subplots(2, 1, figsize=(15.5, 9), constrained_layout=True, sharex=True)
    slots = [s["sample_id"] for s in all_slots]
    key_v = [("R8.0", "#111827"), ("R8.1", "#3b82f6"), ("R8.4", "#10b981"), ("R8.5", "#047857"),
             ("R8.6", "#f59e0b"), ("R8.8", "#b45309"), ("R8.9", "#dc2626")]
    offs = np.linspace(-0.33, 0.33, len(key_v))
    for ax, (metric, yl, title) in zip(
        axes,
        [
            ("sky_b_mean", "Sky Mean b* (CIELAB)", "Seed Dispersion across C01–C10: Sky Warmth b* (3 seeds individually)"),
            ("clip_twilight_minus_day", "CLIP (Twilight − Day)", "Seed Dispersion across C01–C10: CLIP Twilight−Day Alignment"),
        ],
    ):
        for (v, col), dx in zip(key_v, offs):
            for i, sid in enumerate(slots):
                vals = [
                    r[metric] for r in sorted(
                        [r for r in flat_rows if r["sample_id"] == sid and r["variant"] == v],
                        key=lambda z: z["replicate"],
                    ) if r.get(metric) is not None
                ]
                if not vals:
                    continue
                x = i + dx
                ax.plot([x, x], [min(vals), max(vals)], color=col, linewidth=1.6, alpha=0.75)
                ax.scatter([x] * len(vals), vals, color=col, s=28, zorder=4, label=v if i == 0 else None)
                ax.scatter([x], [vals[0]], facecolors="none", edgecolors="black", s=46, linewidths=1.0, zorder=5)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", ncol=7, fontsize=8.5)
    axes[-1].set_xticks(range(len(slots)))
    axes[-1].set_xticklabels([f"{s}\n({'No-sky' if s in nosky_ids else 'Sky'})" for s in slots], fontsize=9)
    fig.savefig(fig_dir / "seed_robustness_c01_c10.png", dpi=170)
    plt.close(fig)


def _write_interactive_gallery_r8(
    all_slots: list[dict[str, Any]],
    r8_cfg: dict[str, Any],
    visual_reviews: dict[str, str],
    out_path: Path,
) -> None:
    payload = {
        "variants": list(R8_VARIANTS),
        "variant_labels": {v: r8_cfg["variants"][v]["label"] for v in R8_VARIANTS},
        "slots": [],
    }
    for s in all_slots:
        sid = s["sample_id"]
        runs_map = {}
        for r in s["runs"]:
            runs_map[f"{r['variant']}_s{r['replicate']}"] = {
                "variant": r["variant"], "replicate": r["replicate"],
                "cfg": r["cfg"], "sky_depth": r["sky_depth_scale"], "non_sky_depth": r["non_sky_depth_scale"],
                "native_jpeg": r.get("native_jpeg", f"native/{sid}/{r['variant']}_s{r['replicate']}.jpg"),
                "dino_cosine": r["dino_cosine"], "depth_consistency": r["depth_consistency"],
                "lpips_original": r["lpips_original"], "lpips_T": r["lpips_T"],
                "lpips_vs_r80": r["lpips_vs_r80_same_seed"],
                "nonsky_rgb_mae": r["nonsky_rgb_mae_vs_T"],
                "sky_b_mean": r["sky_b_mean"], "sky_warm_frac": r["sky_warm_frac"],
                "sky_warm_cool_contrast": r["sky_warm_cool_contrast"],
                "sky_oversat_frac": r["sky_oversat_frac"], "sky_orange_cast_frac": r["sky_orange_cast_frac"],
                "clip_twilight_minus_day": r["clip_twilight_minus_day"],
                "clip_natural_minus_artificial": r["clip_natural_minus_artificial"],
                "keep_err": r["keep_pixel_error"],
            }
        payload["slots"].append({
            "sample_id": sid, "source_id": s["source_id"], "group": s["group"],
            "has_editable_sky": s["has_editable_sky"], "m_sky_fraction": s["m_sky_fraction"],
            "sky_strength_mean": s["sky_strength_mean"],
            "agent_review": visual_reviews.get(sid, ""),
            "runs": runs_map,
        })

    data_json = json.dumps(payload)
    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GeoCERA Phase 5 Round 8 — CFG Sensitivity &amp; Spatial ControlNet Gallery</title>
<style>
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:#0f172a; color:#e2e8f0; }}
  header {{ padding:14px 20px; background:#1e293b; border-bottom:1px solid #334155; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }}
  h1 {{ margin:0; font-size:18px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; padding:12px 20px; background:#111827; border-bottom:1px solid #1f2937; align-items:center; }}
  select, button {{ background:#1e293b; color:#f8fafc; border:1px solid #475569; border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#2563eb; border-color:#60a5fa; }}
  .wrap {{ padding:16px 20px; }}
  .stage-box {{ position:relative; overflow:auto; border:1px solid #334155; border-radius:8px; background:#020617; max-height:76vh; }}
  .compare {{ position:relative; display:inline-block; user-select:none; }}
  .compare img {{ display:block; max-width:none; }}
  .compare.fit img {{ width:100%; height:auto; max-width:1536px; }}
  .overlay {{ position:absolute; top:0; left:0; bottom:0; overflow:hidden; border-right:2px solid #f59e0b; }}
  .slider-bar {{ margin:10px 0; display:flex; align-items:center; gap:12px; }}
  .slider-bar input {{ flex:1; }}
  .tag {{ position:absolute; top:10px; padding:4px 8px; background:rgba(15,23,42,.82); border:1px solid #475569; border-radius:4px; font-size:12px; font-weight:600; pointer-events:none; }}
  .tag-l {{ left:10px; }}
  .tag-r {{ right:10px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:12px; }}
  th, td {{ border:1px solid #334155; padding:5px 7px; text-align:right; }}
  th {{ background:#1e293b; text-align:center; }}
  td:first-child {{ text-align:left; font-weight:600; }}
  .note {{ margin-top:12px; padding:10px 14px; background:#1e293b; border-left:4px solid #f59e0b; border-radius:4px; font-size:13px; line-height:1.5; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 8 — CFG Sensitivity &amp; Spatial ControlNet (10 Slots × 10 Variants × 3 Seeds = 300 Outputs)</h1>
  <div style="font-size:12px;color:#94a3b8;">Native 1536×662 | Official Baseline: R4.2 | Experimental Ref: R7.2 (R8.0)</div>
</header>
<div class="controls">
  <label>Slot: <select id="slotSel"></select></label>
  <label>Left: <select id="leftSel"></select></label>
  <label>Right: <select id="rightSel"></select></label>
  <label>Seed: <select id="seedSel"><option value="0">Seed 0 (R4.2)</option><option value="1">Seed 1</option><option value="2">Seed 2</option></select></label>
  <button id="zoomBtn">Zoom: Fit</button>
  <button id="blindBtn">Blind Review: OFF</button>
  <button id="revealBtn" style="display:none;">Reveal ID</button>
</div>
<div class="wrap">
  <div class="slider-bar">
    <span style="font-size:12px;">Slider</span>
    <input type="range" id="splitRange" min="0" max="100" value="50"/>
    <span id="splitPct" style="font-size:12px;width:40px;">50%</span>
  </div>
  <div class="stage-box">
    <div id="compare" class="compare fit">
      <img id="imgRight" src="" alt="Right"/>
      <div id="overlay" class="overlay" style="width:50%;">
        <img id="imgLeft" src="" alt="Left"/>
      </div>
      <div id="tagL" class="tag tag-l"></div>
      <div id="tagR" class="tag tag-r"></div>
    </div>
  </div>
  <div id="slotMeta" class="note"></div>
  <div id="metricsTable"></div>
</div>
<script>
const DATA = {data_json};
let blindMode = false, revealed = false, zoomNative = false, blindMap = {{}};
const slotSel = document.getElementById("slotSel");
const leftSel = document.getElementById("leftSel");
const rightSel = document.getElementById("rightSel");
const seedSel = document.getElementById("seedSel");
const splitRange = document.getElementById("splitRange");
const overlay = document.getElementById("overlay");

function hashShuffle(str, items) {{
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {{ h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }}
  const arr = items.slice();
  for (let i = arr.length - 1; i > 0; i--) {{
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    const j = Math.abs(h) % (i + 1);
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }}
  return arr;
}}

function rebuildVariantSelects() {{
  const sid = slotSel.value;
  const order = hashShuffle(sid + "_r8_blind", DATA.variants);
  blindMap = {{}};
  order.forEach((v, idx) => {{ blindMap[v] = `Blind-${{idx + 1}}`; }});
  const curL = leftSel.value || "R8.0";
  const curR = rightSel.value || "R8.4";
  leftSel.innerHTML = "";
  rightSel.innerHTML = "";
  const baseOpts = [
    ["original", "Original X"], ["T", "Exposure Only T"], ["r42", "R4.2 (R7.0 s0)"],
    ["m_sky", "Spatial Mask M_sky"], ["strength", "R4.2 Strength Map"]
  ];
  const varOpts = (blindMode && !revealed)
    ? order.map((v, i) => [v, `Blind-${{i + 1}}`])
    : DATA.variants.map(v => [v, `${{v}} — ${{DATA.variant_labels[v]}}`]);
  [...baseOpts, ...varOpts].forEach(([val, txt]) => {{
    leftSel.add(new Option(txt, val));
    rightSel.add(new Option(txt, val));
  }});
  leftSel.value = curL;
  rightSel.value = curR;
}}

function fmt(x, d=3) {{ return (x === null || x === undefined) ? "NA" : Number(x).toFixed(d); }}

function imgSrc(slot, choice, seed) {{
  if (["original","T","r42","m_sky","strength"].includes(choice)) return `native/${{slot.sample_id}}/${{choice}}.jpg`;
  return slot.runs[`${{choice}}_s${{seed}}`].native_jpeg;
}}

function labelOf(choice, seed) {{
  if (choice === "original") return "Original X";
  if (choice === "T") return "Exposure Only T";
  if (choice === "r42") return "R4.2 (R7.0 s0)";
  if (choice === "m_sky") return "M_sky = (sky ∪ cloud) ∩ R";
  if (choice === "strength") return "R4.2 Strength Map";
  if (blindMode && !revealed) return `${{blindMap[choice]}} (Seed ${{seed}})`;
  return `${{choice}} (Seed ${{seed}})`;
}}

function render() {{
  const slot = DATA.slots.find(s => s.sample_id === slotSel.value);
  const seed = seedSel.value;
  const imgL = document.getElementById("imgLeft"), imgR = document.getElementById("imgRight");
  imgL.src = imgSrc(slot, leftSel.value, seed);
  imgR.src = imgSrc(slot, rightSel.value, seed);
  document.getElementById("tagL").textContent = labelOf(leftSel.value, seed);
  document.getElementById("tagR").textContent = labelOf(rightSel.value, seed);
  document.getElementById("compare").className = zoomNative ? "compare" : "compare fit";
  const syncSize = () => {{ imgL.style.width = imgR.clientWidth + "px"; imgL.style.height = imgR.clientHeight + "px"; }};
  imgR.onload = syncSize; setTimeout(syncSize, 60);

  const skyInfo = slot.has_editable_sky
    ? `M_sky=${{(slot.m_sky_fraction*100).toFixed(1)}}% | sky_strength_mean=${{fmt(slot.sky_strength_mean,3)}}`
    : "No-sky negative control (M_sky empty)";
  document.getElementById("slotMeta").innerHTML =
    `<b>${{slot.sample_id}}</b> — ${{slot.source_id}} (${{slot.group}}) | ${{skyInfo}}` +
    (slot.agent_review ? `<br/><i>Agent Visual Review (not independent human eval):</i> ${{slot.agent_review}}` : "");

  const rowsHtml = DATA.variants.map(v => {{
    const r = slot.runs[`${{v}}_s${{seed}}`];
    const nm = (blindMode && !revealed) ? blindMap[v] : `${{v}} (CFG=${{r.cfg}}, ${{r.sky_depth.toFixed(2)}}/${{r.non_sky_depth.toFixed(2)}})`;
    return `<tr><td>${{nm}}</td><td>${{fmt(r.dino_cosine,4)}}</td><td>${{fmt(r.depth_consistency,4)}}</td>` +
      `<td>${{fmt(r.lpips_original,4)}}</td><td>${{fmt(r.lpips_vs_r80,4)}}</td><td>${{fmt(r.nonsky_rgb_mae,4)}}</td>` +
      `<td>${{fmt(r.sky_b_mean,2)}}</td><td>${{fmt(r.sky_warm_frac,4)}}</td><td>${{fmt(r.sky_warm_cool_contrast,2)}}</td>` +
      `<td>${{fmt(r.sky_oversat_frac,4)}}</td><td>${{fmt(r.sky_orange_cast_frac,4)}}</td>` +
      `<td>${{fmt(r.clip_twilight_minus_day,4)}}</td><td>${{fmt(r.clip_natural_minus_artificial,4)}}</td><td>${{r.keep_err}}</td></tr>`;
  }}).join("");
  document.getElementById("metricsTable").innerHTML =
    `<table><thead><tr><th>Variant (s${{seed}})</th><th>DINOv3</th><th>Depth</th><th>LPIPS X</th><th>LPIPS vs R8.0</th><th>NonSky MAE</th>` +
    `<th>Sky b*</th><th>Warm Frac</th><th>Warm-Cool Δb*</th><th>Oversat</th><th>Orange</th>` +
    `<th>CLIP Twi−Day</th><th>CLIP Nat−Art</th><th>Keep</th></tr></thead><tbody>${{rowsHtml}}</tbody></table>`;
}}

DATA.slots.forEach(s => slotSel.add(new Option(`${{s.sample_id}} (${{s.source_id.split("/")[0]}}${{s.has_editable_sky ? "" : " — No-sky"}})`, s.sample_id)));
slotSel.value = "C01"; rebuildVariantSelects(); leftSel.value = "R8.0"; rightSel.value = "R8.4"; render();
slotSel.onchange = () => {{ revealed = false; rebuildVariantSelects(); render(); }};
leftSel.onchange = render; rightSel.onchange = render; seedSel.onchange = render;
splitRange.oninput = () => {{ overlay.style.width = splitRange.value + "%"; document.getElementById("splitPct").textContent = splitRange.value + "%"; }};
document.getElementById("zoomBtn").onclick = (e) => {{ zoomNative = !zoomNative; e.target.textContent = zoomNative ? "Zoom: 1:1 Native" : "Zoom: Fit"; e.target.classList.toggle("active", zoomNative); render(); }};
document.getElementById("blindBtn").onclick = (e) => {{ blindMode = !blindMode; revealed = false; e.target.textContent = blindMode ? "Blind Review: ON" : "Blind Review: OFF"; e.target.classList.toggle("active", blindMode); document.getElementById("revealBtn").style.display = blindMode ? "inline-block" : "none"; rebuildVariantSelects(); render(); }};
document.getElementById("revealBtn").onclick = () => {{ revealed = true; rebuildVariantSelects(); render(); }};
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    r8_cfg = load_round8_config(args.r8_config)
    report_dir = args.report_dir
    all_slots: list[dict[str, Any]] = json.loads((report_dir / "all-slot-results.json").read_text(encoding="utf-8"))
    diag_path = report_dir / "all-controlnet-diags.json"
    all_diags: dict[str, Any] = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}

    flat_rows: list[dict[str, Any]] = []
    for s in all_slots:
        for r in s["runs"]:
            flat_rows.append({
                **r,
                "has_editable_sky": s["has_editable_sky"],
                "m_sky_fraction": s["m_sky_fraction"],
                "sky_strength_mean": s["sky_strength_mean"],
            })

    # 1. per-slot-per-seed.csv (300 rows)
    per_cols = [
        "sample_id", "source_id", "slot_id", "group", "has_editable_sky", "m_sky_fraction",
        "variant", "cfg", "sky_depth_scale", "non_sky_depth_scale", "rho", "spatial_policy",
        "replicate", "noise_seed", "noise_sha256", "cache_kind", "r72_parity_bit_exact",
        "output_pixel_hash", "keep_pixel_error", "ui_pixel_error", "latent_active_steps",
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_r80_same_seed",
        "nonsky_rgb_mae_vs_T", "nonsky_luma_mae_vs_T", "boundary_nonsky_rgb_mae_vs_T", "boundary_grad_ratio",
        "grid_residual_on", "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_a_mean", "sky_b_mean", "sky_C_mean",
        "sky_warm_cool_contrast", "sky_warm_frac", "sky_cool_frac", "sky_warm_cool_balance",
        "sky_oversat_frac", "sky_orange_cast_frac", "sky_delta_b_from_T", "sky_fg_delta_E",
        "clip_twilight_natural_mean", "clip_daytime_midday_mean", "clip_artificial_orange_mean",
        "clip_blue_hour_cool_mean", "clip_twilight_minus_day", "clip_natural_minus_artificial",
        "cn_pre_sky_cond", "cn_post_sky_cond", "cn_pre_nonsky_cond", "cn_post_nonsky_cond",
        "cn_rms_eps_delta_all", "cn_rms_eps_delta_sky", "cn_rms_eps_delta_nonsky",
        "diffusion_runtime_seconds", "diag_overhead_seconds", "diffusion_peak_vram_bytes",
    ]
    _write_csv(report_dir / "per-slot-per-seed.csv", per_cols, flat_rows)

    all_ids = [s["sample_id"] for s in all_slots]
    sky_ids = [s["sample_id"] for s in all_slots if s["has_editable_sky"]]
    nosky_ids = [s["sample_id"] for s in all_slots if not s["has_editable_sky"]]
    subsets = [
        ("All", all_ids),
        ("Sky_editable", sky_ids),
        ("No_sky", nosky_ids),
        ("Sky_editable_excl_C01", [i for i in sky_ids if i != "C01"]),
        ("Sky_editable_excl_C01_C04", [i for i in sky_ids if i not in {"C01", "C04"}]),
    ]
    metrics_list = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_r80_same_seed",
        "nonsky_rgb_mae_vs_T", "boundary_nonsky_rgb_mae_vs_T", "boundary_grad_ratio",
        "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_a_mean", "sky_b_mean", "sky_C_mean",
        "sky_warm_cool_contrast", "sky_warm_frac", "sky_cool_frac", "sky_warm_cool_balance",
        "sky_oversat_frac", "sky_orange_cast_frac", "sky_fg_delta_E",
        "clip_twilight_natural_mean", "clip_daytime_midday_mean", "clip_artificial_orange_mean",
        "clip_twilight_minus_day", "clip_natural_minus_artificial",
    ]

    # 2. summary.csv
    summ_rows = []
    for sname, sids in subsets:
        for v in R8_VARIANTS:
            for m in metrics_list:
                agg = aggregate_per_source_paired(flat_rows, v, "R8.0", m, subset_ids=sids)
                summ_rows.append({
                    "subset": sname, "variant": v, "metric": m,
                    "n_sources": agg["n_sources"], "n_seed_pairs": agg["n_seed_pairs"],
                    "source_mean": agg["variant_source_mean"], "source_std": agg["variant_source_std"],
                    "source_median": agg["variant_source_median"],
                    "within_source_seed_std_mean": agg["within_source_seed_std_mean"],
                    "delta_vs_R80_source_mean": agg["delta_source_mean"],
                    "delta_vs_R80_source_median": agg["delta_source_median"],
                })
    _write_csv(
        report_dir / "summary.csv",
        ["subset", "variant", "metric", "n_sources", "n_seed_pairs", "source_mean", "source_std",
         "source_median", "within_source_seed_std_mean", "delta_vs_R80_source_mean", "delta_vs_R80_source_median"],
        summ_rows,
    )

    # 3. paired-comparisons.csv (primary vs exploratory, source-level dz & exact sign test)
    comp_specs = [
        ("primary", a, b) for a, b in r8_cfg["primary_comparisons"]
    ] + [
        ("exploratory", a, b) for a, b in r8_cfg["exploratory_comparisons"]
    ]
    paired_rows = []
    for sname, sids in subsets:
        for tier, va, vb in comp_specs:
            for m in metrics_list:
                agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=sids)
                dm = agg["delta_source_mean"]
                ds = agg["delta_source_std"]
                # Sample std for Cohen's dz (n_sources > 1)
                n_src = agg["n_sources"]
                sd_sample = (ds * math.sqrt(n_src / (n_src - 1))) if (ds is not None and n_src > 1) else None
                dz = (dm / sd_sample) if (dm is not None and sd_sample and sd_sample > 1e-12) else None
                paired_rows.append({
                    "subset": sname, "comparison_tier": tier, "comparison": f"{va} - {vb}",
                    "variant": va, "baseline": vb, "metric": m,
                    "n_sources": n_src, "n_seed_pairs_descriptive": agg["n_seed_pairs"],
                    "delta_source_mean": dm, "delta_source_std": ds,
                    "delta_source_median": agg["delta_source_median"],
                    "delta_source_min": agg["delta_source_min"], "delta_source_max": agg["delta_source_max"],
                    "cohens_dz": dz,
                    "source_wins": agg["source_wins"], "source_ties": agg["source_ties"], "source_losses": agg["source_losses"],
                    "source_sign_p": agg["source_sign_p"],
                    "seed_wins_descriptive": agg["seed_wins_descriptive"],
                    "seed_ties_descriptive": agg["seed_ties_descriptive"],
                    "seed_losses_descriptive": agg["seed_losses_descriptive"],
                })
    _write_csv(
        report_dir / "paired-comparisons.csv",
        ["subset", "comparison_tier", "comparison", "variant", "baseline", "metric",
         "n_sources", "n_seed_pairs_descriptive", "delta_source_mean", "delta_source_std",
         "delta_source_median", "delta_source_min", "delta_source_max", "cohens_dz",
         "source_wins", "source_ties", "source_losses", "source_sign_p",
         "seed_wins_descriptive", "seed_ties_descriptive", "seed_losses_descriptive"],
        paired_rows,
    )

    # 4. factorial-effects.csv (3x3 repeated-measures on R8.0-R8.8)
    fac_rows = []
    for sname, sids in subsets:
        for m in metrics_list:
            fac = compute_factorial_3x3_effects(flat_rows, m, sids)
            if fac.get("n_sources", 0) == 0:
                continue
            fac_rows.append({
                "subset": sname, "metric": m, "n_sources": fac["n_sources"],
                "marginal_cfg4": fac["marginal_cfg4"], "marginal_cfg7": fac["marginal_cfg7"], "marginal_cfg10": fac["marginal_cfg10"],
                "marginal_rho1": fac["marginal_rho1"], "marginal_rho05": fac["marginal_rho05"], "marginal_rho0": fac["marginal_rho0"],
                "eta2_within_cfg": fac["eta2_within_cfg"], "eta2_within_spatial": fac["eta2_within_spatial"],
                "eta2_within_interaction": fac["eta2_within_interaction"],
                "cfg10_minus_cfg4_mean": fac["cfg10_minus_cfg4"]["mean"],
                "cfg10_minus_cfg4_dz": fac["cfg10_minus_cfg4"]["cohens_dz"],
                "cfg10_minus_cfg4_sign_p": fac["cfg10_minus_cfg4"]["sign_p"],
                "cfg4_minus_cfg7_mean": fac["cfg4_minus_cfg7"]["mean"],
                "cfg10_minus_cfg7_mean": fac["cfg10_minus_cfg7"]["mean"],
                "rho0_minus_rho1_mean": fac["rho0_minus_rho1"]["mean"],
                "rho0_minus_rho1_dz": fac["rho0_minus_rho1"]["cohens_dz"],
                "rho0_minus_rho1_sign_p": fac["rho0_minus_rho1"]["sign_p"],
                "rho05_minus_rho1_mean": fac["rho05_minus_rho1"]["mean"],
                "rho05_minus_rho1_sign_p": fac["rho05_minus_rho1"]["sign_p"],
                "inter_cfg10_vs_cfg4_mean": fac["interaction_cfg10_vs_cfg4_rho0_minus_rho1"]["mean"],
                "inter_cfg10_vs_cfg4_dz": fac["interaction_cfg10_vs_cfg4_rho0_minus_rho1"]["cohens_dz"],
                "inter_cfg10_vs_cfg4_sign_p": fac["interaction_cfg10_vs_cfg4_rho0_minus_rho1"]["sign_p"],
            })
    _write_csv(
        report_dir / "factorial-effects.csv",
        ["subset", "metric", "n_sources", "marginal_cfg4", "marginal_cfg7", "marginal_cfg10",
         "marginal_rho1", "marginal_rho05", "marginal_rho0",
         "eta2_within_cfg", "eta2_within_spatial", "eta2_within_interaction",
         "cfg10_minus_cfg4_mean", "cfg10_minus_cfg4_dz", "cfg10_minus_cfg4_sign_p",
         "cfg4_minus_cfg7_mean", "cfg10_minus_cfg7_mean",
         "rho0_minus_rho1_mean", "rho0_minus_rho1_dz", "rho0_minus_rho1_sign_p",
         "rho05_minus_rho1_mean", "rho05_minus_rho1_sign_p",
         "inter_cfg10_vs_cfg4_mean", "inter_cfg10_vs_cfg4_dz", "inter_cfg10_vs_cfg4_sign_p"],
        fac_rows,
    )

    # 5. controlnet-diagnostics.csv (per-variant overall + per-block summary on Sky_editable)
    cn_rows = []
    for v in R8_VARIANTS:
        runs_v = [r for r in flat_rows if r["variant"] == v and r["has_editable_sky"] and r.get("cn_pre_sky_cond") is not None]
        if runs_v:
            cn_rows.append({
                "scope": "overall_sky_editable", "variant": v, "block": "ALL_13_BLOCKS",
                "n_runs_with_diag": len(runs_v),
                "pre_sky_cond_mean": float(np.mean([r["cn_pre_sky_cond"] for r in runs_v])),
                "post_sky_cond_mean": float(np.mean([r["cn_post_sky_cond"] for r in runs_v])),
                "pre_nonsky_cond_mean": float(np.mean([r["cn_pre_nonsky_cond"] for r in runs_v])),
                "post_nonsky_cond_mean": float(np.mean([r["cn_post_nonsky_cond"] for r in runs_v])),
                "rms_eps_delta_all_mean": float(np.mean([r["cn_rms_eps_delta_all"] for r in runs_v])),
                "rms_eps_delta_sky_mean": float(np.mean([r["cn_rms_eps_delta_sky"] for r in runs_v])),
                "rms_eps_delta_nonsky_mean": float(np.mean([r["cn_rms_eps_delta_nonsky"] for r in runs_v])),
                "diag_overhead_s_mean": float(np.mean([r["diag_overhead_seconds"] for r in runs_v])),
            })
        # Block-level breakdown for each variant with recorded diagnostics
        for b_i in range(13):
            b_name = f"down_{b_i:02d}" if b_i < 12 else "mid"
            b_recs = []
            for sid in sky_ids:
                d_slot = all_diags.get(sid, {})
                for rep in (0, 1, 2):
                    d_run = d_slot.get(f"{v}_s{rep}")
                    if d_run and "by_block" in d_run and b_i < len(d_run["by_block"]):
                        b_recs.append(d_run["by_block"][b_i])
            if b_recs:
                def _m(k: str) -> float | None:
                    vs = [x[k] for x in b_recs if x.get(k) is not None]
                    return float(np.mean(vs)) if vs else None
                cn_rows.append({
                    "scope": "by_block_sky_editable", "variant": v, "block": b_name,
                    "n_runs_with_diag": len(b_recs),
                    "pre_sky_cond_mean": _m("pre_sky_cond"), "post_sky_cond_mean": _m("post_sky_cond"),
                    "pre_nonsky_cond_mean": _m("pre_nonsky_cond"), "post_nonsky_cond_mean": _m("post_nonsky_cond"),
                    "rms_eps_delta_all_mean": None, "rms_eps_delta_sky_mean": None,
                    "rms_eps_delta_nonsky_mean": None, "diag_overhead_s_mean": None,
                })
    _write_csv(
        report_dir / "controlnet-diagnostics.csv",
        ["scope", "variant", "block", "n_runs_with_diag",
         "pre_sky_cond_mean", "post_sky_cond_mean", "pre_nonsky_cond_mean", "post_nonsky_cond_mean",
         "rms_eps_delta_all_mean", "rms_eps_delta_sky_mean", "rms_eps_delta_nonsky_mean", "diag_overhead_s_mean"],
        cn_rows,
    )

    # 6. configuration.csv, reproducibility.csv, cache-accounting.csv
    cfg_rows = [
        {"variant": v, **r8_cfg["variants"][v], "gain": r8_cfg["fixed_condition_c"]["gain"], "steps": r8_cfg["fixed_condition_c"]["steps"]}
        for v in R8_VARIANTS
    ]
    _write_csv(
        report_dir / "configuration.csv",
        ["variant", "label", "cfg", "sky_depth_scale", "non_sky_depth_scale", "rho", "spatial_policy", "in_factorial_3x3", "gain", "steps"],
        cfg_rows,
    )

    repro_rows = []
    for s in all_slots:
        for rep in (0, 1, 2):
            sub_r = {r["variant"]: r for r in s["runs"] if int(r["replicate"]) == rep}
            noise_hashes = {sub_r[v]["noise_sha256"] for v in R8_VARIANTS}
            repro_rows.append({
                "sample_id": s["sample_id"], "source_id": s["source_id"], "replicate": rep,
                "has_editable_sky": s["has_editable_sky"],
                "noise_seed": sub_r["R8.0"]["noise_seed"], "shared_noise_sha256": sub_r["R8.0"]["noise_sha256"],
                "all_10_variants_same_noise_tensor": len(noise_hashes) == 1,
                "r80_bit_exact_with_r72": sub_r["R8.0"]["r72_parity_bit_exact"],
                "unique_output_hashes_across_10_variants": len({sub_r[v]["output_pixel_hash"] for v in R8_VARIANTS}),
                "max_keep_error": max(sub_r[v]["keep_pixel_error"] for v in R8_VARIANTS),
                "max_ui_error": max(sub_r[v]["ui_pixel_error"] for v in R8_VARIANTS),
            })
    _write_csv(
        report_dir / "reproducibility.csv",
        ["sample_id", "source_id", "replicate", "has_editable_sky", "noise_seed", "shared_noise_sha256",
         "all_10_variants_same_noise_tensor", "r80_bit_exact_with_r72", "unique_output_hashes_across_10_variants",
         "max_keep_error", "max_ui_error"],
        repro_rows,
    )

    cache_rows = []
    for sf in sorted(report_dir.glob("shard-stats-*.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        cache_rows.append({**d, "slots": ",".join(d["slots"])})
    if cache_rows:
        _write_csv(
            report_dir / "cache-accounting.csv",
            ["job_id", "slots", "new_diffusion_runs", "reused_r7_proposals", "reused_r8_dedup_proposals",
             "diffusion_compute_seconds", "diag_overhead_seconds", "diffusion_peak_vram_bytes",
             "metrics_compute_seconds", "metrics_peak_vram_bytes",
             "unique_gpu_images_scored", "r7_metric_cache_hits", "r8_metric_dedup_hits"],
            cache_rows,
        )

    if not getattr(args, "skip_plots", False):
        _generate_plots_r8(all_slots, flat_rows, all_diags, report_dir)

    visual_reviews: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                visual_reviews[row["sample_id"]] = row.get("summary_observation", "")
    _write_interactive_gallery_r8(all_slots, r8_cfg, visual_reviews, report_dir / "index.html")
    print(f"[publish] Generated Round 8 CSVs, 5 figures, and index.html in {report_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 8 gallery export & local publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r8-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--r7-slots-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r8-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)
    p_pub.add_argument("--skip-plots", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
