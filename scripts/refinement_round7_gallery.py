"""Export native visuals/boards on UIT and publish CSVs, plots & interactive gallery locally for Round 7.

Subcommands:
  - export  : Runs on UIT worker where lossless PNGs reside. Creates native 1536x662 JPEGs (q=92),
              per-slot 4-variant x 3-seed comparison boards (with Original X, T, Strength Map),
              and full-resolution highlights + 1:1 sky/boundary crops for all 10 slots C01-C10.
  - publish : Runs locally (scipy-free: numpy + PIL + matplotlib only). Writes full CSVs,
              robustness heatmaps, trade-off charts, cloud-structure scatter, and interactive
              index.html (native 1536x662 slider, 1:1 zoom, Blind Review + Reveal ID).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.experimental.round7 import (
    R7_VARIANTS,
    aggregate_per_source_paired,
    load_round7_config,
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _save_jpeg(arr: np.ndarray | Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    tmp = path.with_suffix(path.suffix + ".tmp")
    img.save(tmp, format="JPEG", quality=quality, subsampling=0)
    tmp.replace(path)


def _strength_to_rgb(s_map: np.ndarray) -> np.ndarray:
    """Simple magma-like colormap for [0, 1] strength map (no matplotlib needed on UIT export)."""
    v = np.clip(s_map, 0.0, 1.0).astype(np.float32)
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r_c = np.array([10, 81, 182, 248, 252], dtype=np.float32)
    g_c = np.array([8, 18, 54, 134, 253], dtype=np.float32)
    b_c = np.array([20, 124, 121, 78, 191], dtype=np.float32)
    r = np.interp(v, stops, r_c)
    g = np.interp(v, stops, g_c)
    b = np.interp(v, stops, b_c)
    out = np.stack([r, g, b], axis=-1)
    out[v <= 1e-6] = [16, 18, 24]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _fit_tile(img: Image.Image, w: int, h: int, label: str, sublabel: str = "") -> Image.Image:
    banner_h = 34 if not sublabel else 48
    canvas = Image.new("RGB", (w, h + banner_h), (20, 22, 28))
    resized = img.resize((w, h), Image.Resampling.LANCZOS)
    canvas.paste(resized, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), label, fill=(242, 245, 250), font=_font(16))
    if sublabel:
        draw.text((8, 25), sublabel, fill=(175, 190, 210), font=_font(13))
    return canvas


def _smart_sky_crop_box(s_map: np.ndarray, shape: tuple[int, int], cw: int = 512, ch: int = 340) -> tuple[int, int, int, int]:
    """Center a 1:1 native crop on the highest-strength sky/horizon transition (or road if no sky)."""
    h, w = shape
    cw = min(cw, w)
    ch = min(ch, h)
    active = s_map > 0.05
    if active.any():
        ys, xs = np.nonzero(active)
        # Focus near lower-middle sky (horizon + cloud edge + sky-building border)
        cy = int(np.percentile(ys, 65))
        cx = int(np.median(xs))
    else:
        cy, cx = h // 2, w // 2
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return (x0, y0, x0 + cw, y0 + ch)


def _render_slot_board(slot_dir: Path, meta: dict[str, Any], out_path: Path) -> None:
    """Render full 5-row x 3-col board: Row 0 = Original X, Exposure T, Strength Map;
    Rows 1-4 = R7.0, R7.1, R7.2, R7.3 across Seed 0, Seed 1, Seed 2 (all 12 outputs visible)."""
    tw, th = 640, 276
    orig = Image.open(slot_dir / "original.png").convert("RGB")
    ref_t = Image.open(slot_dir / "T.png").convert("RGB")
    s_map = np.load(slot_dir / "strength.npy")
    s_img = Image.fromarray(_strength_to_rgb(s_map))

    by_vr = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}
    rows_imgs: list[list[Image.Image]] = []

    sky_tag = "Sky-editable" if meta["has_editable_sky"] else "No-sky (road-only)"
    row0 = [
        _fit_tile(orig, tw, th, f"{meta['sample_id']} Original X ({meta['source_id'].split('/')[0]})",
                  f"{meta['group']} | {sky_tag} | sky={meta['orig_cloud_structure']['orig_sky_fraction']*100:.1f}%"),
        _fit_tile(ref_t, tw, th, f"Exposure Only T (gain={meta['gain']:.2f})",
                  f"CLIP Twi-Day={meta['T_clip']['clip_twilight_minus_day']:+.3f}"),
        _fit_tile(s_img, tw, th, "R4.2 Smoothed Strength Map",
                  f"sky_mean={meta['sky_strength_mean']:.3f}" if meta["sky_strength_mean"] is not None else "no editable sky"),
    ]
    rows_imgs.append(row0)

    for v in R7_VARIANTS:
        row_v = []
        for rep in (0, 1, 2):
            rec = by_vr[(v, rep)]
            im = Image.open(slot_dir / f"{v}_s{rep}" / "synthetic.png").convert("RGB")
            sky_b = rec.get("sky_b_mean")
            b_str = f"b*={sky_b:+.1f}" if sky_b is not None else "no-sky"
            sub = (
                f"DINO={rec['dino_cosine']:.3f} | LPIPS_X={rec['lpips_original']:.3f} | "
                f"{b_str} | Twi-Day={rec['clip_twilight_minus_day']:+.3f}"
            )
            lbl = f"{v} — Seed {rep}" + (" (R4.2)" if (v == "R7.0" and rep == 0) else "")
            row_v.append(_fit_tile(im, tw, th, lbl, sub))
        rows_imgs.append(row_v)

    pad = 10
    tile_h = rows_imgs[0][0].height
    header_h = 46
    W = 3 * tw + 4 * pad
    H = header_h + 5 * tile_h + 6 * pad
    board = Image.new("RGB", (W, H), (12, 14, 18))
    draw = ImageDraw.Draw(board)
    draw.text(
        (pad, 12),
        f"GeoCERA Round 7 — {meta['sample_id']} ({meta['source_id']}) | 4 Variants x 3 Seeds (All 12 Outputs)",
        fill=(248, 250, 252), font=_font(20),
    )
    for r_i, r_tiles in enumerate(rows_imgs):
        for c_i, tile in enumerate(r_tiles):
            x = pad + c_i * (tw + pad)
            y = header_h + pad + r_i * (tile_h + pad)
            board.paste(tile, (x, y))
    _save_jpeg(board, out_path, quality=90)


def _render_slot_highlight(slot_dir: Path, meta: dict[str, Any], out_path: Path) -> None:
    """Render high-resolution highlight for GitHub README:
    Top 2x3: Full scene Original X, Exposure T, R7.0 s0, R7.1 s0, R7.2 s0, R7.3 s0.
    Bottom 1x6: Exact 1:1 native crops (512x340) of the sky/horizon/boundary region."""
    orig = Image.open(slot_dir / "original.png").convert("RGB")
    ref_t = Image.open(slot_dir / "T.png").convert("RGB")
    s_map = np.load(slot_dir / "strength.npy")
    box = _smart_sky_crop_box(s_map, (meta["height"], meta["width"]), cw=512, ch=340)

    by_vr = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}
    items = [
        ("Original X", f"{meta['source_id'].split('/')[0]} ({meta['group']})", orig),
        ("Exposure T", f"gain={meta['gain']:.2f}", ref_t),
    ]
    for v in R7_VARIANTS:
        rec = by_vr[(v, 0)]
        im = Image.open(slot_dir / f"{v}_s0" / "synthetic.png").convert("RGB")
        b_s = f"b*={rec['sky_b_mean']:+.1f}" if rec["sky_b_mean"] is not None else "no-sky"
        items.append((f"{v} (s0)", f"DINO={rec['dino_cosine']:.3f} {b_s}", im))

    # Full-frame 2x3 grid (720x310 each)
    fw, fh = 720, 310
    full_tiles = [_fit_tile(im, fw, fh, title, sub) for title, sub, im in items]
    # 1:1 native crops (360x240 display of 512x340 native? Better: keep exact 1:1 360x300 native crop!)
    box_11 = _smart_sky_crop_box(s_map, (meta["height"], meta["width"]), cw=360, ch=280)
    crop_tiles = [
        _fit_tile(im.crop(box_11), 360, 280, f"1:1 Crop — {title}", f"x={box_11[0]}..{box_11[2]}, y={box_11[1]}..{box_11[3]}")
        for title, _, im in items
    ]

    pad = 10
    header_h = 46
    W = max(3 * fw + 4 * pad, 6 * 360 + 7 * pad)
    row_f_h = full_tiles[0].height
    row_c_h = crop_tiles[0].height
    H = header_h + 2 * row_f_h + row_c_h + 5 * pad
    canvas = Image.new("RGB", (W, H), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        f"Round 7 Highlight — {meta['sample_id']} ({meta['source_id']}) | Full Scene + Exact 1:1 Native Crop",
        fill=(248, 250, 252), font=_font(20),
    )
    # Center the 2x3 grid
    x_off = (W - (3 * fw + 2 * pad)) // 2
    for idx, tile in enumerate(full_tiles):
        r, c = divmod(idx, 3)
        canvas.paste(tile, (x_off + c * (fw + pad), header_h + pad + r * (row_f_h + pad)))
    # Bottom 1x6 exact 1:1 native crops
    y_crop = header_h + 3 * pad + 2 * row_f_h
    x_crop_off = (W - (6 * 360 + 5 * pad)) // 2
    for idx, tile in enumerate(crop_tiles):
        canvas.paste(tile, (x_crop_off + idx * (360 + pad), y_crop))
    _save_jpeg(canvas, out_path, quality=92)


def cmd_export(args: argparse.Namespace) -> None:
    r7_cfg = load_round7_config(args.r7_config)
    run_root = args.run_root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for fname in ("protocol-manifest.json", "seed-manifest.json", "token-check.json"):
        src = run_root / fname
        if src.exists():
            shutil.copy2(src, out / fname)
    for shard_file in sorted(run_root.glob("shard-stats-*.json")):
        shutil.copy2(shard_file, out / shard_file.name)

    all_slots: list[dict[str, Any]] = []
    for sid in r7_cfg["slots"]:
        slot_dir = run_root / "slots" / sid
        res_file = slot_dir / "slot-result.json"
        if not res_file.exists():
            raise FileNotFoundError(f"Missing slot-result.json for {sid} in {slot_dir}")
        meta = json.loads(res_file.read_text(encoding="utf-8"))
        all_slots.append(meta)

        # Native 1536x662 JPEGs for interactive gallery
        nat_dir = out / "native" / sid
        _save_jpeg(Image.open(slot_dir / "original.png").convert("RGB"), nat_dir / "original.jpg", quality=92)
        _save_jpeg(Image.open(slot_dir / "T.png").convert("RGB"), nat_dir / "T.jpg", quality=92)
        _save_jpeg(_strength_to_rgb(np.load(slot_dir / "strength.npy")), nat_dir / "strength.jpg", quality=92)
        for v in R7_VARIANTS:
            for rep in (0, 1, 2):
                im = Image.open(slot_dir / f"{v}_s{rep}" / "synthetic.png").convert("RGB")
                _save_jpeg(im, nat_dir / f"{v}_s{rep}.jpg", quality=92)

        _render_slot_board(slot_dir, meta, out / "boards" / f"{sid}.jpg")
        _render_slot_highlight(slot_dir, meta, out / "highlights" / f"{sid}_highlight.jpg")
        print(f"[export] {sid}: native(15) + board + highlight done", flush=True)

    (out / "all-slot-results.json").write_text(json.dumps(all_slots, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Complete: {len(all_slots)} slots exported to {out}", flush=True)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _generate_plots(all_slots: list[dict[str, Any]], flat_rows: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    slots = [s["sample_id"] for s in all_slots]
    sky_slots = [s["sample_id"] for s in all_slots if s["has_editable_sky"]]
    nosky_slots = [s["sample_id"] for s in all_slots if not s["has_editable_sky"]]

    # 1. Robustness Heatmap: 10 slots x 4 variants (mean ± seed std) across 4 key metrics
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    panels = [
        ("sky_b_mean", "Sky Mean b* (CIELAB Warmth, NA on No-sky)", "coolwarm", (-18, 26)),
        ("clip_twilight_minus_day", "CLIP Alignment: Twilight − Daytime Margin", "YlOrRd", None),
        ("dino_cosine", "DINOv3 Cosine Similarity (Geographic Preservation)", "viridis", None),
        ("lpips_vs_r70_same_seed", "LPIPS vs R7.0 Baseline (Same Seed)", "magma", (0.0, 0.12)),
    ]
    for ax, (metric, title, cmap, vlim) in zip(axes.flat, panels):
        mat_mean = np.full((len(slots), len(R7_VARIANTS)), np.nan)
        mat_std = np.full((len(slots), len(R7_VARIANTS)), np.nan)
        for i, sid in enumerate(slots):
            for j, v in enumerate(R7_VARIANTS):
                vals = [
                    float(r[metric]) for r in flat_rows
                    if r["sample_id"] == sid and r["variant"] == v and r.get(metric) is not None
                ]
                if vals:
                    mat_mean[i, j] = float(np.mean(vals))
                    mat_std[i, j] = float(np.std(vals))
        kwargs = {"cmap": cmap, "aspect": "auto"}
        if vlim is not None:
            kwargs["vmin"], kwargs["vmax"] = vlim
        im = ax.imshow(mat_mean, **kwargs)
        ax.set_xticks(range(len(R7_VARIANTS)))
        ax.set_xticklabels(R7_VARIANTS, fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(slots)))
        ax.set_yticklabels([f"{s}{'*' if s in nosky_slots else ''}" for s in slots], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for i in range(len(slots)):
            for j in range(len(R7_VARIANTS)):
                if math.isnan(mat_mean[i, j]):
                    txt = "NA"
                    col = "black"
                else:
                    txt = f"{mat_mean[i, j]:.3f}\n±{mat_std[i, j]:.3f}"
                    col = "white" if cmap in ("viridis", "magma") else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, color=col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("GeoCERA Round 7 — Per-Slot × Variant Mean ± Seed-Std Robustness (* = No-sky slot)", fontsize=13, fontweight="bold")
    fig.savefig(fig_dir / "robustness_heatmap.png", dpi=170)
    plt.close(fig)

    # 2. Trade-off Plot: Twilight Quality vs Geographic Preservation (per-source aggregated, sky-editable n=8)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    colors = {"R7.0": "#4b5563", "R7.1": "#2563eb", "R7.2": "#d97706", "R7.3": "#dc2626"}
    markers = {"R7.0": "o", "R7.1": "s", "R7.2": "^", "R7.3": "D"}

    for ax, (xm, xl, ym, yl, title) in zip(
        axes,
        [
            ("dino_cosine", "DINOv3 Cosine (Higher = Stronger Preservation)",
             "clip_twilight_minus_day", "CLIP (Twilight − Daytime) Margin",
             "Sky-Editable Sources (n=8): Preservation vs CLIP Twilight Alignment"),
            ("depth_consistency", "Depth Consistency (Higher = Better Geometry)",
             "sky_warm_cool_contrast", "Sky Warm–Cool Contrast P90(b*) − P10(b*)",
             "Sky-Editable Sources (n=8): Geometry vs Sky Warm–Cool Contrast"),
        ],
    ):
        for v in R7_VARIANTS:
            # Source-level means for sky-editable slots
            xs, ys, c01_xy = [], [], None
            for sid in sky_slots:
                xvals = [r[xm] for r in flat_rows if r["sample_id"] == sid and r["variant"] == v and r.get(xm) is not None]
                yvals = [r[ym] for r in flat_rows if r["sample_id"] == sid and r["variant"] == v and r.get(ym) is not None]
                if xvals and yvals:
                    mx, my = float(np.mean(xvals)), float(np.mean(yvals))
                    xs.append(mx)
                    ys.append(my)
                    if sid == "C01":
                        c01_xy = (mx, my)
            ax.scatter(xs, ys, color=colors[v], marker=markers[v], alpha=0.35, s=45)
            ax.errorbar(
                float(np.mean(xs)), float(np.mean(ys)),
                xerr=float(np.std(xs)) / math.sqrt(len(xs)),
                yerr=float(np.std(ys)) / math.sqrt(len(ys)),
                fmt=markers[v], color=colors[v], markersize=10, capsize=4, linewidth=2,
                label=f"{v} mean (n=8)",
            )
            if c01_xy is not None:
                ax.annotate(f"C01:{v}", c01_xy, fontsize=7.5, color=colors[v], xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.savefig(fig_dir / "tradeoff_twilight_preservation.png", dpi=170)
    plt.close(fig)

    # 3. Seed Stability Strip across C01-C10 (showing individual seeds s0/s1/s2 for each variant)
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True, sharex=True)
    x_pos = np.arange(len(slots))
    offsets = {"R7.0": -0.27, "R7.1": -0.09, "R7.2": 0.09, "R7.3": 0.27}
    for ax, (metric, ylabel, title) in zip(
        axes,
        [
            ("sky_b_mean", "Sky Mean b* (CIELAB)", "Seed Dispersion per Slot — Sky Warmth b* (Seeds 0, 1, 2 plotted individually)"),
            ("clip_twilight_minus_day", "CLIP (Twilight − Daytime)", "Seed Dispersion per Slot — Independent CLIP Twilight Alignment"),
        ],
    ):
        for v in R7_VARIANTS:
            for i, sid in enumerate(slots):
                vals = [
                    r[metric] for r in sorted(
                        [r for r in flat_rows if r["sample_id"] == sid and r["variant"] == v],
                        key=lambda z: z["replicate"],
                    )
                    if r.get(metric) is not None
                ]
                if not vals:
                    continue
                x = i + offsets[v]
                ax.plot([x, x], [min(vals), max(vals)], color=colors[v], linewidth=1.8, alpha=0.7)
                ax.scatter([x] * len(vals), vals, color=colors[v], s=36, zorder=4,
                           label=v if i == 0 else None)
                # Highlight seed 0 with black edge
                ax.scatter([x], [vals[0]], facecolors="none", edgecolors="black", s=58, linewidths=1.2, zorder=5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", ncol=4, fontsize=9)
    axes[-1].set_xticks(x_pos)
    axes[-1].set_xticklabels([f"{s}\n({'No-sky' if s in nosky_slots else 'Sky'})" for s in slots], fontsize=9)
    fig.savefig(fig_dir / "seed_stability_strip.png", dpi=170)
    plt.close(fig)

    # 4. Q6: Original Cloud Structure, Sky Coverage & Strength vs Twilight Response
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    x_specs = [
        ("orig_sky_fraction", "Original Sky Coverage Fraction"),
        ("orig_sky_L_std", "Original Sky L* Std (Cloud Texture Proxy)"),
        ("sky_strength_mean", "Mean R4.2 Smoothed Strength on Editable Sky"),
    ]
    for ax, (xk, xl) in zip(axes, x_specs):
        for v in R7_VARIANTS:
            xs, ys, labels_p = [], [], []
            for s in all_slots:
                if not s["has_editable_sky"]:
                    continue
                xv = s["orig_cloud_structure"].get(xk) if xk.startswith("orig_") else s.get(xk)
                if xv is None:
                    continue
                yvals = [r["sky_warm_cool_contrast"] for r in s["runs"] if r["variant"] == v and r.get("sky_warm_cool_contrast") is not None]
                if yvals:
                    xs.append(float(xv))
                    ys.append(float(np.mean(yvals)))
                    labels_p.append(s["sample_id"])
            ax.scatter(xs, ys, color=colors[v], marker=markers[v], s=55, alpha=0.8, label=v)
            if v == "R7.2":
                for x0, y0, lbl in zip(xs, ys, labels_p):
                    ax.annotate(lbl, (x0, y0), fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(xl, fontsize=9.5)
        ax.set_ylabel("Mean Sky Warm–Cool Contrast (3-seed avg)", fontsize=9.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Q6 Mechanism: Original Sky/Cloud Structure & Strength vs Generated Warm–Cool Contrast (Sky-editable n=8)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "cloud_structure_correlation.png", dpi=170)
    plt.close(fig)


def _write_interactive_gallery(
    all_slots: list[dict[str, Any]],
    r7_cfg: dict[str, Any],
    visual_reviews: dict[str, str],
    out_path: Path,
) -> None:
    """Build interactive index.html with native 1536x662 slider, 1:1 zoom, and Blind Review + Reveal ID."""
    payload = {
        "variants": list(R7_VARIANTS),
        "variant_labels": {v: r7_cfg["variants"][v]["label"] for v in R7_VARIANTS},
        "variant_prompts": {v: r7_cfg["variants"][v] for v in R7_VARIANTS},
        "slots": [],
    }
    for s in all_slots:
        sid = s["sample_id"]
        runs_map = {}
        for r in s["runs"]:
            runs_map[f"{r['variant']}_s{r['replicate']}"] = {
                "variant": r["variant"],
                "replicate": r["replicate"],
                "noise_seed": str(r["noise_seed"]),
                "dino_cosine": r["dino_cosine"],
                "depth_consistency": r["depth_consistency"],
                "lpips_original": r["lpips_original"],
                "lpips_T": r["lpips_T"],
                "lpips_vs_r70": r["lpips_vs_r70_same_seed"],
                "keep_err": r["keep_pixel_error"],
                "sky_b_mean": r["sky_b_mean"],
                "sky_warm_cool_contrast": r["sky_warm_cool_contrast"],
                "sky_warm_frac": r["sky_warm_frac"],
                "sky_cool_frac": r["sky_cool_frac"],
                "sky_oversat_frac": r["sky_oversat_frac"],
                "sky_orange_cast_frac": r["sky_orange_cast_frac"],
                "clip_twilight_minus_day": r["clip_twilight_minus_day"],
                "clip_natural_minus_artificial": r["clip_natural_minus_artificial"],
                "grid_residual_near": r["grid_residual_near"],
                "road_R_lap_ratio": r["road_R_lap_ratio"],
                "r42_parity": r["r42_parity_bit_exact"],
            }
        payload["slots"].append({
            "sample_id": sid,
            "source_id": s["source_id"],
            "group": s["group"],
            "has_editable_sky": s["has_editable_sky"],
            "sky_fraction": s["orig_cloud_structure"]["orig_sky_fraction"],
            "sky_strength_mean": s["sky_strength_mean"],
            "orig_clip_twi_day": s["orig_clip"]["clip_twilight_minus_day"],
            "T_clip_twi_day": s["T_clip"]["clip_twilight_minus_day"],
            "agent_review": visual_reviews.get(sid, ""),
            "runs": runs_map,
        })

    data_json = json.dumps(payload)
    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GeoCERA Phase 5 Round 7 — Twilight Prompt &amp; Seed Robustness Gallery</title>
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
  table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:12.5px; }}
  th, td {{ border:1px solid #334155; padding:6px 8px; text-align:right; }}
  th {{ background:#1e293b; text-align:center; }}
  td:first-child {{ text-align:left; font-weight:600; }}
  .note {{ margin-top:12px; padding:10px 14px; background:#1e293b; border-left:4px solid #f59e0b; border-radius:4px; font-size:13px; line-height:1.5; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 7 — Twilight Prompt Conditioning &amp; Seed Robustness (C01–C10 × 4 Variants × 3 Seeds)</h1>
  <div style="font-size:12px;color:#94a3b8;">Native 1536×662 | Baseline chính thức vẫn là R4.2</div>
</header>
<div class="controls">
  <label>Slot: <select id="slotSel"></select></label>
  <label>Left: <select id="leftSel"></select></label>
  <label>Right: <select id="rightSel"></select></label>
  <label>Seed: <select id="seedSel"><option value="0">Seed 0 (R4.2)</option><option value="1">Seed 1</option><option value="2">Seed 2</option></select></label>
  <button id="zoomBtn">Zoom: Fit</button>
  <button id="blindBtn">Blind Review: OFF</button>
  <button id="revealBtn" style="display:none;">Reveal ID</button>
  <button id="strengthBtn">Toggle Strength Map</button>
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
let blindMode = false;
let revealed = false;
let zoomNative = false;
let showStrength = false;
let blindMap = {{}};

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
  const order = hashShuffle(sid + "_r7_blind", DATA.variants);
  blindMap = {{}};
  const labels = ["Blind-A", "Blind-B", "Blind-C", "Blind-D"];
  order.forEach((v, idx) => {{ blindMap[v] = labels[idx]; }});

  const curL = leftSel.value || "original";
  const curR = rightSel.value || "R7.2";
  leftSel.innerHTML = "";
  rightSel.innerHTML = "";
  const baseOpts = [["original", "Original X"], ["T", "Exposure Only T"]];
  const varOpts = (blindMode && !revealed)
    ? order.map((v, i) => [v, labels[i]])
    : DATA.variants.map(v => [v, v + " — " + DATA.variant_labels[v]]);
  [...baseOpts, ...varOpts].forEach(([val, txt]) => {{
    leftSel.add(new Option(txt, val));
    rightSel.add(new Option(txt, val));
  }});
  leftSel.value = curL;
  rightSel.value = curR;
}}

function fmt(x, d=3) {{ return (x === null || x === undefined) ? "NA" : Number(x).toFixed(d); }}

function imgSrc(sid, choice, seed) {{
  if (choice === "original") return `native/${{sid}}/original.jpg`;
  if (choice === "T") return `native/${{sid}}/T.jpg`;
  return `native/${{sid}}/${{choice}}_s${{seed}}.jpg`;
}}

function labelOf(choice, seed) {{
  if (choice === "original") return "Original X";
  if (choice === "T") return "Exposure Only T";
  if (blindMode && !revealed) return `${{blindMap[choice]}} (Seed ${{seed}})`;
  return `${{choice}} (Seed ${{seed}})`;
}}

function render() {{
  const slot = DATA.slots.find(s => s.sample_id === slotSel.value);
  const seed = seedSel.value;
  const lChoice = leftSel.value;
  const rChoice = rightSel.value;
  const imgL = document.getElementById("imgLeft");
  const imgR = document.getElementById("imgRight");
  imgL.src = showStrength ? `native/${{slot.sample_id}}/strength.jpg` : imgSrc(slot.sample_id, lChoice, seed);
  imgR.src = imgSrc(slot.sample_id, rChoice, seed);
  document.getElementById("tagL").textContent = showStrength ? "R4.2 Strength Map" : labelOf(lChoice, seed);
  document.getElementById("tagR").textContent = labelOf(rChoice, seed);
  document.getElementById("compare").className = zoomNative ? "compare" : "compare fit";

  const syncSize = () => {{ imgL.style.width = imgR.clientWidth + "px"; imgL.style.height = imgR.clientHeight + "px"; }};
  imgR.onload = syncSize;
  setTimeout(syncSize, 60);

  const skyInfo = slot.has_editable_sky ? `Sky-editable (coverage=${{(slot.sky_fraction*100).toFixed(1)}}%, mean strength=${{fmt(slot.sky_strength_mean,3)}})` : "No-sky slot (road-only inpaint)";
  document.getElementById("slotMeta").innerHTML =
    `<b>${{slot.sample_id}}</b> — ${{slot.source_id}} (${{slot.group}}) | ${{skyInfo}} | ` +
    `CLIP Twi−Day: Original=${{fmt(slot.orig_clip_twi_day,3)}}, T=${{fmt(slot.T_clip_twi_day,3)}}` +
    (slot.agent_review ? `<br/><i>Agent Visual Review (not independent human eval):</i> ${{slot.agent_review}}` : "");

  const rowsHtml = DATA.variants.map(v => {{
    const r = slot.runs[`${{v}}_s${{seed}}`];
    const name = (blindMode && !revealed) ? blindMap[v] : v;
    return `<tr><td>${{name}} (s${{seed}})</td><td>${{fmt(r.dino_cosine,4)}}</td><td>${{fmt(r.depth_consistency,4)}}</td>` +
      `<td>${{fmt(r.lpips_original,4)}}</td><td>${{fmt(r.lpips_T,4)}}</td><td>${{fmt(r.lpips_vs_r70,4)}}</td>` +
      `<td>${{fmt(r.sky_b_mean,2)}}</td><td>${{fmt(r.sky_warm_cool_contrast,2)}}</td><td>${{fmt(r.sky_warm_frac,3)}}</td>` +
      `<td>${{fmt(r.sky_oversat_frac,3)}}</td><td>${{fmt(r.sky_orange_cast_frac,3)}}</td>` +
      `<td>${{fmt(r.clip_twilight_minus_day,4)}}</td><td>${{fmt(r.clip_natural_minus_artificial,4)}}</td>` +
      `<td>${{r.keep_err}}</td></tr>`;
  }}).join("");
  document.getElementById("metricsTable").innerHTML =
    `<table><thead><tr><th>Variant</th><th>DINOv3</th><th>Depth</th><th>LPIPS X</th><th>LPIPS T</th><th>LPIPS vs R7.0</th>` +
    `<th>Sky b*</th><th>Warm-Cool Δb*</th><th>Warm Frac</th><th>Oversat Frac</th><th>Orange Cast</th>` +
    `<th>CLIP Twi−Day</th><th>CLIP Nat−Art</th><th>Keep Err</th></tr></thead><tbody>${{rowsHtml}}</tbody></table>`;
}}

DATA.slots.forEach(s => {{
  slotSel.add(new Option(`${{s.sample_id}} (${{s.source_id.split("/")[0]}}${{s.has_editable_sky ? "" : " — No-sky"}})`, s.sample_id));
}});
slotSel.value = "C01";
rebuildVariantSelects();
leftSel.value = "original";
rightSel.value = "R7.2";
render();

slotSel.onchange = () => {{ revealed = false; rebuildVariantSelects(); render(); }};
leftSel.onchange = render;
rightSel.onchange = render;
seedSel.onchange = render;
splitRange.oninput = () => {{
  overlay.style.width = splitRange.value + "%";
  document.getElementById("splitPct").textContent = splitRange.value + "%";
}};
document.getElementById("zoomBtn").onclick = (e) => {{
  zoomNative = !zoomNative;
  e.target.textContent = zoomNative ? "Zoom: 1:1 Native" : "Zoom: Fit";
  e.target.classList.toggle("active", zoomNative);
  render();
}};
document.getElementById("blindBtn").onclick = (e) => {{
  blindMode = !blindMode;
  revealed = false;
  e.target.textContent = blindMode ? "Blind Review: ON" : "Blind Review: OFF";
  e.target.classList.toggle("active", blindMode);
  document.getElementById("revealBtn").style.display = blindMode ? "inline-block" : "none";
  rebuildVariantSelects();
  render();
}};
document.getElementById("revealBtn").onclick = () => {{
  revealed = true;
  rebuildVariantSelects();
  render();
}};
document.getElementById("strengthBtn").onclick = (e) => {{
  showStrength = !showStrength;
  e.target.classList.toggle("active", showStrength);
  render();
}};
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    r7_cfg = load_round7_config(args.r7_config)
    report_dir = args.report_dir
    all_slots: list[dict[str, Any]] = json.loads((report_dir / "all-slot-results.json").read_text(encoding="utf-8"))

    # Flatten 120 slot-seed-variant rows
    flat_rows: list[dict[str, Any]] = []
    for s in all_slots:
        for r in s["runs"]:
            flat_rows.append({
                **r,
                "has_editable_sky": s["has_editable_sky"],
                "orig_sky_fraction": s["orig_cloud_structure"]["orig_sky_fraction"],
                "orig_sky_L_std": s["orig_cloud_structure"]["orig_sky_L_std"],
                "sky_strength_mean": s["sky_strength_mean"],
            })

    # 1. per-slot-per-seed.csv
    per_slot_cols = [
        "sample_id", "source_id", "slot_id", "group", "has_editable_sky", "variant", "replicate",
        "noise_seed", "noise_sha256", "reused_proposal", "r42_parity_bit_exact",
        "output_pixel_hash", "keep_pixel_error", "ui_pixel_error",
        "latent_active_steps", "inpaint_mean_steps",
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_r70_same_seed",
        "grid_residual_on", "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_a_mean", "sky_b_mean", "sky_C_mean",
        "sky_warm_cool_contrast", "sky_warm_frac", "sky_cool_frac", "sky_warm_cool_balance",
        "sky_oversat_frac", "sky_orange_cast_frac", "sky_delta_b_from_T",
        "sky_fg_delta_E", "sky_fg_delta_L", "sky_fg_delta_b",
        "clip_twilight_natural_mean", "clip_daytime_midday_mean", "clip_artificial_orange_mean",
        "clip_blue_hour_cool_mean", "clip_twilight_minus_day", "clip_natural_minus_artificial",
        "orig_sky_fraction", "orig_sky_L_std", "sky_strength_mean",
        "diffusion_runtime_seconds", "diffusion_peak_vram_bytes",
    ]
    _write_csv(report_dir / "per-slot-per-seed.csv", per_slot_cols, flat_rows)

    # 2. Subsets
    all_ids = [s["sample_id"] for s in all_slots]
    sky_ids = [s["sample_id"] for s in all_slots if s["has_editable_sky"]]
    nosky_ids = [s["sample_id"] for s in all_slots if not s["has_editable_sky"]]
    subsets = [
        ("All", all_ids),
        ("All_excl_C01", [i for i in all_ids if i != "C01"]),
        ("Sky_editable", sky_ids),
        ("Sky_editable_excl_C01", [i for i in sky_ids if i != "C01"]),
        ("No_sky", nosky_ids),
    ]
    metrics_list = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_r70_same_seed",
        "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_a_mean", "sky_b_mean", "sky_C_mean",
        "sky_warm_cool_contrast", "sky_warm_frac", "sky_cool_frac", "sky_warm_cool_balance",
        "sky_oversat_frac", "sky_orange_cast_frac", "sky_delta_b_from_T", "sky_fg_delta_E",
        "clip_twilight_natural_mean", "clip_daytime_midday_mean", "clip_artificial_orange_mean",
        "clip_blue_hour_cool_mean", "clip_twilight_minus_day", "clip_natural_minus_artificial",
    ]

    # 3. summary.csv (source-aggregated mean/std/median + mean within-source seed std)
    summary_rows = []
    for sub_name, sub_ids in subsets:
        for v in R7_VARIANTS:
            for m in metrics_list:
                agg = aggregate_per_source_paired(flat_rows, v, "R7.0", m, subset_ids=sub_ids)
                summary_rows.append({
                    "subset": sub_name,
                    "variant": v,
                    "metric": m,
                    "n_sources": agg["n_sources"],
                    "n_seed_pairs": agg["n_seed_pairs"],
                    "source_mean": agg["variant_source_mean"],
                    "source_std": agg["variant_source_std"],
                    "source_median": agg["variant_source_median"],
                    "within_source_seed_std_mean": agg["within_source_seed_std_mean"],
                    "delta_vs_R70_source_mean": agg["delta_source_mean"],
                    "delta_vs_R70_source_median": agg["delta_source_median"],
                })
    _write_csv(
        report_dir / "summary.csv",
        [
            "subset", "variant", "metric", "n_sources", "n_seed_pairs",
            "source_mean", "source_std", "source_median", "within_source_seed_std_mean",
            "delta_vs_R70_source_mean", "delta_vs_R70_source_median",
        ],
        summary_rows,
    )

    # 4. paired-comparisons.csv (source-level inference + descriptive seed counts)
    pairs = [
        ("R7.1", "R7.0"),
        ("R7.2", "R7.0"),
        ("R7.3", "R7.0"),
        ("R7.3", "R7.2"),
        ("R7.2", "R7.1"),
    ]
    paired_rows = []
    for sub_name, sub_ids in subsets:
        for var_a, var_b in pairs:
            for m in metrics_list:
                agg = aggregate_per_source_paired(flat_rows, var_a, var_b, m, subset_ids=sub_ids)
                paired_rows.append({
                    "subset": sub_name,
                    "comparison": f"{var_a} - {var_b}",
                    "variant": var_a,
                    "baseline": var_b,
                    "metric": m,
                    "n_sources": agg["n_sources"],
                    "n_seed_pairs_descriptive": agg["n_seed_pairs"],
                    "delta_source_mean": agg["delta_source_mean"],
                    "delta_source_std": agg["delta_source_std"],
                    "delta_source_median": agg["delta_source_median"],
                    "delta_source_min": agg["delta_source_min"],
                    "delta_source_max": agg["delta_source_max"],
                    "source_wins": agg["source_wins"],
                    "source_ties": agg["source_ties"],
                    "source_losses": agg["source_losses"],
                    "source_sign_p": agg["source_sign_p"],
                    "seed_wins_descriptive": agg["seed_wins_descriptive"],
                    "seed_ties_descriptive": agg["seed_ties_descriptive"],
                    "seed_losses_descriptive": agg["seed_losses_descriptive"],
                })
    _write_csv(
        report_dir / "paired-comparisons.csv",
        [
            "subset", "comparison", "variant", "baseline", "metric",
            "n_sources", "n_seed_pairs_descriptive",
            "delta_source_mean", "delta_source_std", "delta_source_median",
            "delta_source_min", "delta_source_max",
            "source_wins", "source_ties", "source_losses", "source_sign_p",
            "seed_wins_descriptive", "seed_ties_descriptive", "seed_losses_descriptive",
        ],
        paired_rows,
    )

    # 5. configuration.csv
    tok_path = report_dir / "token-check.json"
    tok_data = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.exists() else {}
    proto_path = report_dir / "protocol-manifest.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.exists() else {}
    cfg_rows = []
    for v in R7_VARIANTS:
        tv = tok_data.get("sd15_variants", {}).get(v, {})
        pv = proto.get("variants", {}).get(v, {})
        cfg_rows.append({
            "variant": v,
            "label": r7_cfg["variants"][v]["label"],
            "cfg": r7_cfg["fixed_r42_condition_c"]["cfg"],
            "depth_scale": r7_cfg["fixed_r42_condition_c"]["depth_scale"],
            "gain": r7_cfg["fixed_r42_condition_c"]["gain"],
            "steps": r7_cfg["fixed_r42_condition_c"]["steps"],
            "positive_tokens": tv.get("positive_tokens"),
            "negative_tokens": tv.get("negative_tokens"),
            "condition_positive": r7_cfg["variants"][v]["positive"],
            "condition_negative": r7_cfg["variants"][v]["negative"],
            "resolved_positive": pv.get("resolved_positive", ""),
            "resolved_negative": pv.get("resolved_negative", ""),
        })
    _write_csv(
        report_dir / "configuration.csv",
        [
            "variant", "label", "cfg", "depth_scale", "gain", "steps",
            "positive_tokens", "negative_tokens",
            "condition_positive", "condition_negative", "resolved_positive", "resolved_negative",
        ],
        cfg_rows,
    )

    # 6. reproducibility.csv (one row per slot x replicate checking shared noise_sha256 across all 4 variants + R7.0 s0 parity)
    repro_rows = []
    for s in all_slots:
        for rep in (0, 1, 2):
            sub_r = {r["variant"]: r for r in s["runs"] if int(r["replicate"]) == rep}
            noise_hashes = {sub_r[v]["noise_sha256"] for v in R7_VARIANTS}
            repro_rows.append({
                "sample_id": s["sample_id"],
                "source_id": s["source_id"],
                "replicate": rep,
                "noise_seed": sub_r["R7.0"]["noise_seed"],
                "shared_noise_sha256": sub_r["R7.0"]["noise_sha256"],
                "all_4_variants_same_noise_tensor": len(noise_hashes) == 1,
                "r42_expected_pixel_hash": s["r42_expected_pixel_hash"] if rep == 0 else "",
                "r70_pixel_hash": sub_r["R7.0"]["output_pixel_hash"],
                "r70_s0_bit_exact_with_r42": sub_r["R7.0"]["r42_parity_bit_exact"] if rep == 0 else "",
                "r71_pixel_hash": sub_r["R7.1"]["output_pixel_hash"],
                "r72_pixel_hash": sub_r["R7.2"]["output_pixel_hash"],
                "r73_pixel_hash": sub_r["R7.3"]["output_pixel_hash"],
                "max_keep_error": max(sub_r[v]["keep_pixel_error"] for v in R7_VARIANTS),
                "max_ui_error": max(sub_r[v]["ui_pixel_error"] for v in R7_VARIANTS),
            })
    _write_csv(
        report_dir / "reproducibility.csv",
        [
            "sample_id", "source_id", "replicate", "noise_seed", "shared_noise_sha256",
            "all_4_variants_same_noise_tensor", "r42_expected_pixel_hash", "r70_pixel_hash",
            "r70_s0_bit_exact_with_r42", "r71_pixel_hash", "r72_pixel_hash", "r73_pixel_hash",
            "max_keep_error", "max_ui_error",
        ],
        repro_rows,
    )

    # 7. Plots (requires matplotlib; runs locally where matplotlib is installed)
    if not getattr(args, "skip_plots", False):
        _generate_plots(all_slots, flat_rows, report_dir)

    # 8. Interactive HTML gallery
    visual_reviews: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                visual_reviews[row["sample_id"]] = row.get("summary_observation", "")
    _write_interactive_gallery(all_slots, r7_cfg, visual_reviews, report_dir / "index.html")
    print(f"[publish] Generated CSVs, 4 figures, and index.html in {report_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 7 gallery export & local publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r7-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r7-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
