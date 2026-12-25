"""Gallery, CSV, figure, and interactive HTML publisher for experimental Phase 5 Round 8.1.

Subcommands:
  - export  (UIT)  : Deduplicated native 1536x662 JPEGs + 10 full 29-image boards (X, T, 9x3)
                     + 10 native 1:1 highlights (X, T, A8.0-A8.8 + sky/boundary/shadow crops)
                     + compact results JSONs into `export.tar.gz`.
  - publish (local): Generates all Round 8.1 CSVs (`per-slot-per-seed.csv`, `summary.csv`,
                     `paired-comparisons.csv`, `factorial-effects.csv`, `leave-one-out.csv`,
                     `permission-zone-summary.csv`, `configuration.csv`, `reproducibility.csv`,
                     `cache-accounting.csv`), 4 matplotlib PNG figures, and interactive `index.html`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.experimental.round7 import aggregate_per_source_paired
from geocera.experimental.round8_1 import (
    R81_CFGS,
    R81_FACTORIAL_GRID,
    R81_PROMPTS,
    R81_VARIANTS,
    compute_factorial_prompt_x_cfg,
    compute_leave_one_source_out,
    load_round8_1_config,
)


def _load_font(size: int = 16):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _save_jpeg(arr_u8: np.ndarray, out_path: Path, quality: int = 92) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8).save(out_path, format="JPEG", quality=quality, optimize=True)


def _render_permissions_overlay(orig_u8: np.ndarray, caps_rgb: np.ndarray) -> np.ndarray:
    """Color-coded K (red), L (amber), R (cyan) overlay blended onto Original X."""
    caps = caps_rgb[..., 0]
    base = orig_u8.astype(np.float32)
    tint = np.zeros_like(base)
    tint[caps == 0] = [220.0, 50.0, 50.0]    # K = red (protected)
    tint[caps == 1] = [245.0, 180.0, 40.0]   # L = amber (light-only)
    tint[caps == 2] = [30.0, 195.0, 235.0]   # R = cyan (inpaint)
    out = 0.62 * base + 0.38 * tint
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_strength_map(strength: np.ndarray) -> np.ndarray:
    s = np.clip(strength.astype(np.float32) / 0.80, 0.0, 1.0)
    r = np.clip(1.6 * s, 0.0, 1.0)
    g = np.clip(1.6 * s - 0.5, 0.0, 1.0)
    b = np.clip(0.35 + 0.65 * (1.0 - s), 0.0, 1.0) * (s > 1e-4)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def _crop_box_centered(h: int, w: int, cy: int, cx: int, ch: int, cw: int) -> tuple[int, int, int, int]:
    y0 = max(0, min(h - ch, cy - ch // 2))
    x0 = max(0, min(w - cw, cx - cw // 2))
    return y0, y0 + ch, x0, x0 + cw


def _pick_highlight_crop(m_sky: np.ndarray, caps: np.ndarray, h: int, w: int, ch: int = 280, cw: int = 440) -> tuple[int, int, int, int]:
    """Pick an informative 1:1 native crop centered near the sky-foreground horizon & shadow transition."""
    ys, xs = np.nonzero(m_sky)
    if ys.size > 0:
        # Use 85th percentile Y of editable sky so crop spans BOTH clouds AND horizon/rooflines/foreground!
        cy = int(np.percentile(ys, 85))
        cx = int(np.median(xs))
    else:
        cy, cx = h // 2, w // 2
    return _crop_box_centered(h, w, cy, cx, ch, cw)


def _draw_panel(img_u8: np.ndarray, label: str, tw: int, th: int, font, header_h: int = 24) -> Image.Image:
    pil = Image.fromarray(img_u8)
    if pil.size != (tw, th):
        pil = pil.resize((tw, th), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (tw, th + header_h), (20, 24, 30))
    panel.paste(pil, (0, header_h))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 4), label, fill=(240, 244, 248), font=font)
    return panel


def _build_slot_board(slot_meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """Full 29-image comparison board for 1 slot:
      Row 0 (Refs): Original X | Exposure T | K/L/R Permissions | R4.2 Strength Map | Summary box
      Rows 1..3 (Seeds 0, 1, 2): 9 variants (A8.1, A8.0, A8.2 | A8.3, A8.4, A8.5 | A8.6, A8.7, A8.8)
    """
    font = _load_font(12)
    font_big = _load_font(16)
    tw, th, hh = 300, 130, 22
    pad = 4
    cols = 9
    rows_n = 4
    bw = cols * (tw + pad) + pad
    bh = 40 + rows_n * (th + hh + pad) + pad
    canvas = Image.new("RGB", (bw, bh), (12, 15, 20))
    draw = ImageDraw.Draw(canvas)

    sid = slot_meta["sample_id"]
    sm = slot_meta.get("sky_strength_mean")
    sm_str = f"{sm:.3f}" if sm is not None else "NA"
    title = (
        f"{sid} — {slot_meta['source_id']} ({slot_meta['group']}) | "
        f"M_sky={slot_meta['m_sky_fraction']*100:.1f}% | sky_strength={sm_str} | "
        f"Cols: P0 (CFG 4/6.5/9) | P1 CloudCov (4/6.5/9) | P2 DiffIllum (4/6.5/9)"
    )
    draw.text((10, 10), title, fill=(250, 204, 21), font=font_big)

    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
    caps_rgb = np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB"))
    strength = np.load(slot_dir / "strength.npy")
    perm_ov = _render_permissions_overlay(orig, caps_rgb)
    st_img = _render_strength_map(strength)

    # Row 0: references
    oc = slot_meta["orig_clip"]["clip_overcast_minus_sunny"]
    tc = slot_meta["ref_t_clip"]["clip_overcast_minus_sunny"]
    ob = slot_meta["orig_overcast"].get("sky_blue_sky_frac")
    ref_panels = [
        (orig, f"Original X | Ov-Sun={oc:+.3f} Blue={ob:.2f}" if ob is not None else f"Original X | Ov-Sun={oc:+.3f}"),
        (ref_t, f"Exposure T (g=0.80) | Ov-Sun={tc:+.3f}"),
        (perm_ov, "Permissions: Red=K Amber=L Cyan=R"),
        (st_img, f"R4.2 Strength Map (sky mean={sm_str})"),
    ]
    y0 = 40
    for ci, (arr, lbl) in enumerate(ref_panels):
        p = _draw_panel(arr, lbl, tw, th, font, hh)
        canvas.paste(p, (pad + ci * (tw + pad), y0))

    # Order columns by Prompt (P0, P1, P2) x CFG (4.0, 6.5, 9.0)
    col_variants = ["A8.1", "A8.0", "A8.2", "A8.3", "A8.4", "A8.5", "A8.6", "A8.7", "A8.8"]
    run_map = {(r["variant"], int(r["replicate"])): r for r in slot_meta["runs"]}
    img_cache: dict[str, np.ndarray] = {}
    for rep in (0, 1, 2):
        yr = 40 + (rep + 1) * (th + hh + pad)
        for ci, v in enumerate(col_variants):
            r = run_map[(v, rep)]
            hsh = r["output_pixel_hash"]
            if hsh not in img_cache:
                img_cache[hsh] = np.asarray(Image.open(slot_dir / f"{v}_s{rep}.png").convert("RGB"))
            os_v = r["clip_overcast_minus_sunny"]
            bl_v = r.get("sky_blue_sky_frac")
            bl_s = f"{bl_v:.2f}" if bl_v is not None else "NA"
            lbl = f"{v} s{rep} ({r['prompt_id']},C{r['cfg']:.1f}) OS={os_v:+.3f} B={bl_s}"
            p = _draw_panel(img_cache[hsh], lbl, tw, th, font, hh)
            canvas.paste(p, (pad + ci * (tw + pad), yr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)


def _build_slot_highlight(slot_meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """High-resolution highlight comparing Original X, T, and key variants (A8.0, A8.1, A8.2,
    A8.4, A8.5, A8.7, A8.8) on seed 0 with BOTH full-frame preview AND 1:1 native crop!"""
    font = _load_font(14)
    font_big = _load_font(18)

    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
    caps_rgb = np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB"))
    m_sky = np.load(slot_dir / "m_sky.npy").astype(bool)
    h, w = orig.shape[:2]
    y0, y1, x0, x1 = _pick_highlight_crop(m_sky, caps_rgb[..., 0], h, w, ch=260, cw=440)

    run_s0 = {r["variant"]: r for r in slot_meta["runs"] if int(r["replicate"]) == 0}
    items: list[tuple[str, np.ndarray]] = [
        ("Original X", orig),
        ("Exposure T (g=0.80)", ref_t),
        ("K/L/R Mask (R=Cyan)", _render_permissions_overlay(orig, caps_rgb)),
    ]
    for v in ("A8.0", "A8.1", "A8.2", "A8.4", "A8.5", "A8.7", "A8.8"):
        r = run_s0[v]
        arr = np.asarray(Image.open(slot_dir / f"{v}_s0.png").convert("RGB"))
        bl = r.get("sky_blue_sky_frac")
        bl_s = f"Blue={bl:.2f}" if bl is not None else "Blue=NA"
        lbl = f"{v} ({r['prompt_id']}, CFG={r['cfg']:.1f}) | OS={r['clip_overcast_minus_sunny']:+.3f} {bl_s} D={r['dino_cosine']:.3f}"
        items.append((lbl, arr))

    # 5 columns x 2 pairs (each item shows full frame 440x190 + native 1:1 crop 440x260)
    cols = 5
    fw, fh = 440, 190
    cw, ch = 440, 260
    hh = 24
    pad = 8
    pair_h = hh + fh + 4 + ch
    rows_n = math.ceil(len(items) / cols)
    bw = cols * (fw + pad) + pad
    bh = 44 + rows_n * (pair_h + pad) + pad
    canvas = Image.new("RGB", (bw, bh), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)
    sid = slot_meta["sample_id"]
    draw.text(
        (12, 10),
        f"{sid} Highlight (Seed 0) — {slot_meta['source_id']} | Top: Full Frame (crop box marked on X) | Bottom: Native 1:1 Crop [{x0}:{x1}, {y0}:{y1}]",
        fill=(250, 204, 21), font=font_big,
    )

    for idx, (lbl, arr) in enumerate(items):
        ri, ci = divmod(idx, cols)
        px = pad + ci * (fw + pad)
        py = 44 + ri * (pair_h + pad)
        full_img = Image.fromarray(arr).resize((fw, fh), Image.Resampling.LANCZOS)
        if idx == 0:
            d_f = ImageDraw.Draw(full_img)
            sx, sy = fw / w, fh / h
            d_f.rectangle([int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)], outline=(250, 204, 21), width=2)
        crop_img = Image.fromarray(arr[y0:y1, x0:x1])
        panel = Image.new("RGB", (fw, pair_h), (24, 29, 38))
        panel.paste(full_img, (0, hh))
        panel.paste(crop_img, (0, hh + fh + 4))
        d_p = ImageDraw.Draw(panel)
        d_p.text((6, 4), lbl, fill=(240, 244, 248), font=font)
        canvas.paste(panel, (px, py))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92, optimize=True)


def cmd_export(args: argparse.Namespace) -> None:
    r81_cfg = load_round8_1_config(args.r81_config)
    run_root = args.run_root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for fname in ("token-check.json", "protocol-manifest.json", "seed-manifest.json", "smoke-verification.json"):
        src = run_root / fname
        if src.exists():
            (out / fname).write_bytes(src.read_bytes())
    for sf in sorted(run_root.glob("shard-stats-*.json")):
        (out / sf.name).write_bytes(sf.read_bytes())

    all_slots: list[dict[str, Any]] = []
    for sid in r81_cfg["slots"]:
        slot_dir = run_root / "slots" / sid
        meta = json.loads((slot_dir / "slot-results.json").read_text(encoding="utf-8"))
        nat_dir = out / "native" / sid
        nat_dir.mkdir(parents=True, exist_ok=True)

        orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
        ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
        caps_rgb = np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB"))
        strength = np.load(slot_dir / "strength.npy")
        _save_jpeg(orig, nat_dir / "original.jpg", quality=92)
        _save_jpeg(ref_t, nat_dir / "T.jpg", quality=92)
        _save_jpeg(_render_permissions_overlay(orig, caps_rgb), nat_dir / "permissions.jpg", quality=90)
        _save_jpeg(_render_strength_map(strength), nat_dir / "strength.jpg", quality=90)

        saved_by_hash: dict[str, str] = {}
        for r in meta["runs"]:
            hsh = r["output_pixel_hash"]
            if hsh not in saved_by_hash:
                v, rep = r["variant"], int(r["replicate"])
                rel = f"native/{sid}/{v}_s{rep}.jpg"
                arr = np.asarray(Image.open(slot_dir / f"{v}_s{rep}.png").convert("RGB"))
                _save_jpeg(arr, out / rel, quality=92)
                saved_by_hash[hsh] = rel
            r["native_jpeg"] = saved_by_hash[hsh]
            r.pop("output_png", None)

        _build_slot_board(meta, slot_dir, out / "boards" / f"{sid}.jpg")
        _build_slot_highlight(meta, slot_dir, out / "highlights" / f"{sid}_highlight.jpg")
        all_slots.append(meta)
        print(f"[export] {sid}: {len(saved_by_hash)} unique native JPEGs + board + highlight", flush=True)

    (out / "all-slot-results.json").write_text(json.dumps(all_slots, indent=2) + "\n", encoding="utf-8")

    tar_path = out / "export.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(out.rglob("*")):
            if p == tar_path or p.is_dir():
                continue
            tf.add(p, arcname=p.relative_to(out).as_posix())
    print(f"[export] Wrote {tar_path} ({tar_path.stat().st_size:,} bytes)", flush=True)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _generate_plots_r81(all_slots: list[dict[str, Any]], flat_rows: list[dict[str, Any]], report_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sids = [s["sample_id"] for s in all_slots]

    # Helper: source-level mean per variant (averaging 3 seeds per source FIRST)
    def _src_vals(variant: str, metric: str) -> list[float]:
        out = []
        for sid in sids:
            vs = [float(r[metric]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == variant and r.get(metric) is not None]
            if vs:
                out.append(float(np.mean(vs)))
        return out

    # 1. Heatmap Prompt x CFG (6 metrics)
    hm_metrics = [
        ("clip_overcast_minus_sunny", "StreetCLIP Overcast−Sunny ↑", "YlGnBu", ".4f"),
        ("sky_blue_sky_frac", "Blue Sky Fraction ↓", "YlOrRd", ".3f"),
        ("sky_cloud_coverage_proxy", "Cloud Coverage Proxy ↑", "GnBu", ".3f"),
        ("sky_fg_delta_E", "Sky−FG ΔE76 ↓", "RdYlGn_r", ".2f"),
        ("dino_cosine", "DINOv3 Cosine ↑", "viridis", ".4f"),
        ("depth_consistency", "Depth Consistency ↑", "magma", ".4f"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (m, title, cmap, fmt_s) in zip(axes.flat, hm_metrics):
        mat = np.zeros((3, 3), dtype=np.float64)
        for pi, p in enumerate(R81_PROMPTS):
            for ci, c in enumerate(R81_CFGS):
                v = R81_FACTORIAL_GRID[(p, c)]
                vals = _src_vals(v, m)
                mat[pi, ci] = float(np.mean(vals)) if vals else np.nan
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["CFG 4.0", "CFG 6.5 (Base)", "CFG 9.0"], fontsize=9)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["P0 (G1 Base)", "P1 (CloudCov)", "P2 (DiffIllum)"], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        vmin, vmax = np.nanmin(mat), np.nanmax(mat)
        mid = 0.5 * (vmin + vmax)
        for pi in range(3):
            for ci in range(3):
                val = mat[pi, ci]
                vname = R81_FACTORIAL_GRID[(R81_PROMPTS[pi], R81_CFGS[ci])]
                txt_col = "white" if (val > mid if cmap not in ("YlGnBu", "GnBu", "YlOrRd", "RdYlGn_r") else val > mid) else "black"
                if cmap in ("viridis", "magma"):
                    txt_col = "black" if val > mid else "white"
                ax.text(ci, pi, f"{vname}\n{format(val, fmt_s)}", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Round 8.1 — 3×3 Factorial Heatmaps (Prompt × CFG, Source-Aggregated Mean over A01–A10, n=10)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "heatmap_prompt_x_cfg.png", dpi=150)
    plt.close(fig)

    # 2. Interaction Plots (Prompt x CFG)
    int_metrics = [
        ("clip_overcast_minus_sunny", "CLIP Overcast − Sunny ↑"),
        ("clip_natural_minus_artificial", "CLIP Natural − Artificial ↑"),
        ("sky_blue_sky_frac", "Blue Sky Fraction ↓"),
        ("sky_cloud_structure_energy", "Cloud Structure |∇L*|"),
        ("sky_fg_delta_E", "Sky − FG ΔE76 ↓"),
        ("dino_cosine", "DINOv3 Cosine ↑"),
    ]
    colors = {"P0": "#2563eb", "P1": "#059669", "P2": "#d97706"}
    markers = {"P0": "o", "P1": "s", "P2": "^"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    xs = np.array([4.0, 6.5, 9.0])
    for ax, (m, title) in zip(axes.flat, int_metrics):
        for p in R81_PROMPTS:
            means, sems = [], []
            for c in R81_CFGS:
                vals = _src_vals(R81_FACTORIAL_GRID[(p, c)], m)
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            ax.plot(xs, means, marker=markers[p], color=colors[p], linewidth=2.2, markersize=7, label=p)
            ax.fill_between(xs, np.array(means) - np.array(sems), np.array(means) + np.array(sems), color=colors[p], alpha=0.10)
        ax.axvline(6.5, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_xticks(xs)
        ax.set_xlabel("CFG Scale")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(title="Prompt", frameon=True)
    fig.suptitle("Round 8.1 — Prompt × CFG Interaction Plots (Mean ± 1 SEM across 10 sources)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "interaction_plots.png", dpi=150)
    plt.close(fig)

    # 3. Pareto Trade-off Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    for v in R81_VARIANTS:
        p = [r["prompt_id"] for r in flat_rows if r["variant"] == v][0]
        cfg = [r["cfg"] for r in flat_rows if r["variant"] == v][0]
        d_m = float(np.mean(_src_vals(v, "dino_cosine")))
        os_m = float(np.mean(_src_vals(v, "clip_overcast_minus_sunny")))
        bl_m = float(np.mean(_src_vals(v, "sky_blue_sky_frac")))
        sz = 70 + 18 * cfg
        ax1.scatter(d_m, os_m, s=sz, color=colors[p], marker=markers[p], edgecolor="black", linewidth=0.8, zorder=4)
        ax1.annotate(f"{v}\n({p},C{cfg:.1f})", (d_m, os_m), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax2.scatter(d_m, bl_m, s=sz, color=colors[p], marker=markers[p], edgecolor="black", linewidth=0.8, zorder=4)
        ax2.annotate(f"{v}\n({p},C{cfg:.1f})", (d_m, bl_m), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax1.set_xlabel("DINOv3 Cosine Similarity (Geographic Preservation ↑)")
    ax1.set_ylabel("StreetCLIP Overcast − Sunny (Overcast Fidelity ↑)")
    ax1.set_title("Overcast Fidelity vs Geographic Preservation")
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("DINOv3 Cosine Similarity (Geographic Preservation ↑)")
    ax2.set_ylabel("Remaining Blue Sky Fraction ↓")
    ax2.set_title("Blue Sky Removal vs Geographic Preservation")
    ax2.grid(alpha=0.3)
    fig.suptitle("Round 8.1 — Pareto Trade-off (Source Mean over A01–A10, marker size ∝ CFG)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "pareto_tradeoff.png", dpi=150)
    plt.close(fig)

    # 4. Seed Robustness & Permission-Zone Shadow Coverage per Slot (A01-A10)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)
    x = np.arange(len(sids))
    show_vs = [("A8.0", "#2563eb"), ("A8.2", "#1e3a8a"), ("A8.4", "#059669"), ("A8.5", "#065f46"), ("A8.7", "#d97706"), ("A8.8", "#92400e")]
    w_bar = 0.13
    for idx, (v, col) in enumerate(show_vs):
        means, stds = [], []
        for sid in sids:
            vs = [float(r["clip_overcast_minus_sunny"]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == v]
            means.append(float(np.mean(vs)))
            stds.append(float(np.std(vs, ddof=0)))
        ax1.bar(x + (idx - 2.5) * w_bar, means, width=w_bar, yerr=stds, capsize=2.5, color=col, alpha=0.88, label=v)
    ax1.axhline(0.0, color="#64748b", linewidth=0.9)
    ax1.set_ylabel("StreetCLIP Overcast − Sunny\n(Mean ± Seed SD)")
    ax1.set_title("Per-Slot Seed Robustness across Key Variants (A01–A10, 3 seeds each)", fontweight="bold")
    ax1.legend(ncol=6, fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Share of foreground dark shadow pixels (L*<25) locked inside K, L, R_nonsky (A8.0 s0)
    k_sh, l_sh, r_sh = [], [], []
    for sid in sids:
        r0 = [r for r in flat_rows if r["sample_id"] == sid and r["variant"] == "A8.0" and int(r["replicate"]) == 0][0]
        k_sh.append(float(r0.get("zone_K_share_of_fg_dark") or 0.0) * 100.0)
        l_sh.append(float(r0.get("zone_L_share_of_fg_dark") or 0.0) * 100.0)
        r_sh.append(float(r0.get("zone_R_nonsky_share_of_fg_dark") or 0.0) * 100.0)
    ax2.bar(x, k_sh, width=0.55, color="#dc2626", alpha=0.85, label="Keep (K, fixed pixel error=0)")
    ax2.bar(x, l_sh, width=0.55, bottom=k_sh, color="#f59e0b", alpha=0.85, label="Light-only (L, S_L=0)")
    ax2.bar(x, r_sh, width=0.55, bottom=np.array(k_sh) + np.array(l_sh), color="#06b6d4", alpha=0.85, label="Inpaint non-sky (R-nonsky)")
    ax2.set_ylabel("% of FG Dark Shadow Pixels\n(L* < 25) by Permission Zone")
    ax2.set_title("Where Foreground Deep Shadows Reside: K/L Permission Lock vs Editable R-nonsky", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s['sample_id']}\n({s['source_id'].split('/')[0][:10]})\nsky={s['m_sky_fraction']*100:.0f}%" for s in all_slots], fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.legend(ncol=3, fontsize=9)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "seed_robustness_a01_a10.png", dpi=150)
    plt.close(fig)


def _write_interactive_gallery_r81(
    all_slots: list[dict[str, Any]],
    r81_cfg: dict[str, Any],
    visual_reviews: dict[str, str],
    out_html: Path,
) -> None:
    payload = {
        "variants": list(R81_VARIANTS),
        "variant_labels": {v: r81_cfg["variants"][v]["label"] for v in R81_VARIANTS},
        "slots": [],
    }
    for s in all_slots:
        runs_dict = {}
        for r in s["runs"]:
            runs_dict[f"{r['variant']}_s{r['replicate']}"] = {
                "prompt_id": r["prompt_id"],
                "cfg": r["cfg"],
                "native_jpeg": r["native_jpeg"],
                "dino_cosine": r.get("dino_cosine"),
                "depth_consistency": r.get("depth_consistency"),
                "lpips_original": r.get("lpips_original"),
                "lpips_vs_a80": r.get("lpips_vs_a80_same_seed"),
                "sky_blue_sky_frac": r.get("sky_blue_sky_frac"),
                "sky_cloud_coverage_proxy": r.get("sky_cloud_coverage_proxy"),
                "sky_cloud_structure_energy": r.get("sky_cloud_structure_energy"),
                "sky_fg_delta_E": r.get("sky_fg_delta_E"),
                "fg_local_shadow_contrast": r.get("fg_local_shadow_contrast"),
                "clip_overcast_minus_sunny": r.get("clip_overcast_minus_sunny"),
                "clip_natural_minus_artificial": r.get("clip_natural_minus_artificial"),
                "keep_err": r.get("keep_pixel_error"),
            }
        payload["slots"].append({
            "sample_id": s["sample_id"],
            "source_id": s["source_id"],
            "group": s["group"],
            "m_sky_fraction": s["m_sky_fraction"],
            "sky_strength_mean": s.get("sky_strength_mean"),
            "agent_review": visual_reviews.get(s["sample_id"], ""),
            "runs": runs_dict,
        })

    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>GeoCERA Round 8.1 — Overcast Prompt × CFG Sensitivity Gallery (Native 1536×662)</title>
<style>
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:#0f172a; color:#e2e8f0; }}
  header {{ padding:14px 20px; background:#1e293b; border-bottom:1px solid #334155; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
  header h1 {{ margin:0; font-size:17px; color:#f8fafc; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; padding:12px 20px; background:#1e293b; border-bottom:1px solid #334155; align-items:center; }}
  select, button {{ background:#0f172a; color:#f8fafc; border:1px solid #475569; border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#2563eb; border-color:#3b82f6; }}
  .wrap {{ padding:16px 20px; }}
  .stage-box {{ overflow:auto; border:1px solid #334155; border-radius:8px; background:#020617; max-height:74vh; }}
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
  <h1>GeoCERA Round 8.1 — Overcast Prompt × CFG Sensitivity (10 Slots × 9 Variants × 3 Seeds = 270 Outputs)</h1>
  <div style="font-size:12px;color:#94a3b8;">Native 1536×662 | Official Baseline: R4.2 (A8.0) | Condition A (Overcast)</div>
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
  const order = hashShuffle(sid + "_r81_blind", DATA.variants);
  blindMap = {{}};
  order.forEach((v, idx) => {{ blindMap[v] = `Blind-${{idx + 1}}`; }});
  const curL = leftSel.value || "A8.0";
  const curR = rightSel.value || "A8.4";
  leftSel.innerHTML = "";
  rightSel.innerHTML = "";
  const baseOpts = [
    ["original", "Original X"], ["T", "Exposure Only T"],
    ["permissions", "K/L/R Permissions Overlay"], ["strength", "R4.2 Strength Map"]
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
  if (["original","T","permissions","strength"].includes(choice)) return `native/${{slot.sample_id}}/${{choice}}.jpg`;
  return slot.runs[`${{choice}}_s${{seed}}`].native_jpeg;
}}

function labelOf(choice, seed) {{
  if (choice === "original") return "Original X";
  if (choice === "T") return "Exposure Only T";
  if (choice === "permissions") return "K/L/R Permissions (R=Cyan)";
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

  const skyInfo = `M_sky=${{(slot.m_sky_fraction*100).toFixed(1)}}% | sky_strength_mean=${{fmt(slot.sky_strength_mean,3)}}`;
  document.getElementById("slotMeta").innerHTML =
    `<b>${{slot.sample_id}}</b> — ${{slot.source_id}} (${{slot.group}}) | ${{skyInfo}}` +
    (slot.agent_review ? `<br/><i>Agent Visual Review (not independent human eval):</i> ${{slot.agent_review}}` : "");

  const rowsHtml = DATA.variants.map(v => {{
    const r = slot.runs[`${{v}}_s${{seed}}`];
    const nm = (blindMode && !revealed) ? blindMap[v] : `${{v}} (${{r.prompt_id}}, CFG=${{r.cfg.toFixed(1)}})`;
    return `<tr><td>${{nm}}</td><td>${{fmt(r.dino_cosine,4)}}</td><td>${{fmt(r.depth_consistency,4)}}</td>` +
      `<td>${{fmt(r.lpips_original,4)}}</td><td>${{fmt(r.lpips_vs_a80,4)}}</td>` +
      `<td>${{fmt(r.sky_blue_sky_frac,3)}}</td><td>${{fmt(r.sky_cloud_coverage_proxy,3)}}</td>` +
      `<td>${{fmt(r.sky_cloud_structure_energy,2)}}</td><td>${{fmt(r.sky_fg_delta_E,2)}}</td>` +
      `<td>${{fmt(r.fg_local_shadow_contrast,2)}}</td>` +
      `<td>${{fmt(r.clip_overcast_minus_sunny,4)}}</td><td>${{fmt(r.clip_natural_minus_artificial,4)}}</td><td>${{r.keep_err}}</td></tr>`;
  }}).join("");
  document.getElementById("metricsTable").innerHTML =
    `<table><thead><tr><th>Variant (s${{seed}})</th><th>DINOv3</th><th>Depth</th><th>LPIPS X</th><th>LPIPS vs A8.0</th>` +
    `<th>Blue Sky</th><th>Cloud Proxy</th><th>Cloud |∇L*|</th><th>Sky−FG ΔE</th><th>FG Local Shadow</th>` +
    `<th>CLIP Ov−Sun</th><th>CLIP Nat−Art</th><th>Keep</th></tr></thead><tbody>${{rowsHtml}}</tbody></table>`;
}}

DATA.slots.forEach(s => slotSel.add(new Option(`${{s.sample_id}} (${{s.source_id.split("/")[0]}})`, s.sample_id)));
slotSel.value = "A03"; rebuildVariantSelects(); leftSel.value = "A8.0"; rightSel.value = "A8.4"; render();
slotSel.onchange = () => {{ revealed = false; rebuildVariantSelects(); render(); }};
leftSel.onchange = render; rightSel.onchange = render; seedSel.onchange = render;
splitRange.oninput = () => {{ overlay.style.width = splitRange.value + "%"; document.getElementById("splitPct").textContent = splitRange.value + "%"; }};
document.getElementById("zoomBtn").onclick = (e) => {{ zoomNative = !zoomNative; e.target.textContent = zoomNative ? "Zoom: Native 1:1" : "Zoom: Fit"; e.target.classList.toggle("active", zoomNative); render(); }};
document.getElementById("blindBtn").onclick = (e) => {{ blindMode = !blindMode; revealed = false; e.target.textContent = blindMode ? "Blind Review: ON" : "Blind Review: OFF"; e.target.classList.toggle("active", blindMode); document.getElementById("revealBtn").style.display = blindMode ? "inline-block" : "none"; rebuildVariantSelects(); render(); }};
document.getElementById("revealBtn").onclick = () => {{ revealed = true; rebuildVariantSelects(); render(); }};
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    r81_cfg = load_round8_1_config(args.r81_config)
    report_dir = args.report_dir
    all_slots = json.loads((report_dir / "all-slot-results.json").read_text(encoding="utf-8"))
    flat_rows: list[dict[str, Any]] = []
    for s in all_slots:
        for r in s["runs"]:
            flat_rows.append({
                **r,
                "m_sky_fraction": s["m_sky_fraction"],
                "sky_strength_mean": s.get("sky_strength_mean"),
            })

    # 1. per-slot-per-seed.csv
    per_cols = [
        "sample_id", "source_id", "slot_id", "group", "m_sky_fraction", "sky_strength_mean",
        "variant", "prompt_id", "cfg", "depth_scale", "replicate", "noise_seed", "noise_sha256",
        "cache_kind", "r42_s0_parity_bit_exact", "output_pixel_hash",
        "keep_pixel_error", "ui_pixel_error", "latent_active_steps",
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_a80_same_seed",
        "nonsky_rgb_mae_vs_T", "nonsky_luma_mae_vs_T", "boundary_nonsky_rgb_mae_vs_T", "boundary_grad_ratio",
        "fg_highpass_corr", "grid_residual_on", "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_L_std", "sky_L_iqr", "sky_a_mean", "sky_b_mean", "sky_C_mean",
        "sky_blue_sky_frac", "sky_cloud_coverage_proxy", "sky_cloud_structure_energy", "sky_laplacian_ratio",
        "sky_edit_blue_sky_frac", "sky_edit_cloud_coverage_proxy", "sky_edit_cloud_structure_energy",
        "sky_fg_delta_L", "sky_fg_delta_b", "sky_fg_delta_E",
        "fg_shadow_contrast_p90_p10", "fg_delta_shadow_contrast_vs_T",
        "fg_local_shadow_contrast", "fg_delta_local_shadow_vs_T", "fg_dark_shadow_frac",
        "zone_K_area_frac", "zone_L_area_frac", "zone_R_sky_area_frac", "zone_R_nonsky_area_frac",
        "zone_K_rgb_mae_vs_T", "zone_L_rgb_mae_vs_T", "zone_R_sky_rgb_mae_vs_T", "zone_R_nonsky_rgb_mae_vs_T",
        "zone_K_share_of_fg_dark", "zone_L_share_of_fg_dark", "zone_R_nonsky_share_of_fg_dark",
        "clip_overcast_natural_mean", "clip_sunny_clear_mean", "clip_artificial_overcast_mean",
        "clip_overcast_minus_sunny", "clip_natural_minus_artificial",
        "diffusion_runtime_seconds", "diffusion_peak_vram_bytes",
    ]
    _write_csv(report_dir / "per-slot-per-seed.csv", per_cols, flat_rows)

    all_ids = [s["sample_id"] for s in all_slots]
    high_sky_ids = [s["sample_id"] for s in all_slots if s["m_sky_fraction"] >= 0.15]
    low_sky_ids = [s["sample_id"] for s in all_slots if s["m_sky_fraction"] < 0.15]
    tail_ids = [s["sample_id"] for s in all_slots if s["group"] == "Tail"]
    med_ids = [s["sample_id"] for s in all_slots if s["group"] == "Medium"]
    subsets = [
        ("All", all_ids),
        ("High_sky_ge15pct", high_sky_ids),
        ("Low_sky_lt15pct", low_sky_ids),
        ("Tail", tail_ids),
        ("Medium", med_ids),
    ]

    metrics_list = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_vs_a80_same_seed",
        "nonsky_rgb_mae_vs_T", "boundary_nonsky_rgb_mae_vs_T", "boundary_grad_ratio", "fg_highpass_corr",
        "grid_residual_near", "road_R_lap_ratio",
        "sky_L_mean", "sky_L_std", "sky_b_mean", "sky_C_mean",
        "sky_blue_sky_frac", "sky_cloud_coverage_proxy", "sky_cloud_structure_energy", "sky_laplacian_ratio",
        "sky_fg_delta_E", "fg_shadow_contrast_p90_p10", "fg_local_shadow_contrast", "fg_dark_shadow_frac",
        "clip_overcast_minus_sunny", "clip_natural_minus_artificial",
    ]

    # 2. summary.csv (source-aggregated BEFORE averaging)
    sum_rows = []
    for sname, sids in subsets:
        if not sids:
            continue
        for v in R81_VARIANTS:
            for m in metrics_list:
                src_means, src_stds = [], []
                for sid in sids:
                    vs = [float(r[m]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == v and r.get(m) is not None]
                    if vs:
                        src_means.append(float(np.mean(vs)))
                        src_stds.append(float(np.std(vs, ddof=0)))
                if not src_means:
                    continue
                arr = np.asarray(src_means, dtype=np.float64)
                sum_rows.append({
                    "subset": sname, "variant": v, "metric": m, "n_sources": len(src_means),
                    "source_mean": float(arr.mean()),
                    "source_std": float(arr.std(ddof=0)),
                    "source_median": float(np.median(arr)),
                    "source_min": float(arr.min()),
                    "source_max": float(arr.max()),
                    "within_source_seed_std_mean": float(np.mean(src_stds)),
                })
    _write_csv(
        report_dir / "summary.csv",
        ["subset", "variant", "metric", "n_sources", "source_mean", "source_std",
         "source_median", "source_min", "source_max", "within_source_seed_std_mean"],
        sum_rows,
    )

    # 3. paired-comparisons.csv (Primary vs Exploratory clearly labeled)
    comparisons = [
        ("primary", "A8.4", "A8.0"),   # H1: P1 vs P0 @ CFG=6.5
        ("primary", "A8.5", "A8.2"),   # H1: P1 vs P0 @ CFG=9.0
        ("primary", "A8.7", "A8.0"),   # H2: P2 vs P0 @ CFG=6.5
        ("primary", "A8.8", "A8.2"),   # H2: P2 vs P0 @ CFG=9.0
        ("primary", "A8.7", "A8.4"),   # H2 vs H1: P2 vs P1 @ CFG=6.5
        ("primary", "A8.1", "A8.0"),   # H3: CFG 4.0 vs 6.5 @ P0
        ("primary", "A8.2", "A8.0"),   # H3: CFG 9.0 vs 6.5 @ P0
        ("exploratory", "A8.3", "A8.0"),
        ("exploratory", "A8.5", "A8.0"),
        ("exploratory", "A8.6", "A8.0"),
        ("exploratory", "A8.8", "A8.0"),
        ("exploratory", "A8.5", "A8.4"),
        ("exploratory", "A8.8", "A8.7"),
    ]
    paired_rows = []
    for sname, sids in subsets:
        if not sids:
            continue
        for tier, va, vb in comparisons:
            for m in metrics_list:
                agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=sids)
                dm, ds, n_src = agg["delta_source_mean"], agg["delta_source_std"], agg["n_sources"]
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

    # 4. factorial-effects.csv (3x3 repeated-measures Prompt x CFG)
    fac_rows = []
    for sname, sids in subsets:
        if len(sids) < 2:
            continue
        for m in metrics_list:
            fac = compute_factorial_prompt_x_cfg(flat_rows, m, sids)
            if fac.get("n_sources", 0) == 0:
                continue
            fac_rows.append({
                "subset": sname, "metric": m, "n_sources": fac["n_sources"],
                "marginal_P0": fac["marginal_P0"], "marginal_P1": fac["marginal_P1"], "marginal_P2": fac["marginal_P2"],
                "marginal_cfg4": fac["marginal_cfg4"], "marginal_cfg65": fac["marginal_cfg65"], "marginal_cfg9": fac["marginal_cfg9"],
                "eta2_within_prompt": fac["eta2_within_prompt"],
                "eta2_within_cfg": fac["eta2_within_cfg"],
                "eta2_within_interaction": fac["eta2_within_interaction"],
                "P1_minus_P0_mean": fac["P1_minus_P0"]["mean"], "P1_minus_P0_dz": fac["P1_minus_P0"]["cohens_dz"], "P1_minus_P0_sign_p": fac["P1_minus_P0"]["sign_p"],
                "P2_minus_P0_mean": fac["P2_minus_P0"]["mean"], "P2_minus_P0_dz": fac["P2_minus_P0"]["cohens_dz"], "P2_minus_P0_sign_p": fac["P2_minus_P0"]["sign_p"],
                "P2_minus_P1_mean": fac["P2_minus_P1"]["mean"], "P2_minus_P1_sign_p": fac["P2_minus_P1"]["sign_p"],
                "cfg9_minus_cfg4_mean": fac["cfg9_minus_cfg4"]["mean"], "cfg9_minus_cfg4_dz": fac["cfg9_minus_cfg4"]["cohens_dz"], "cfg9_minus_cfg4_sign_p": fac["cfg9_minus_cfg4"]["sign_p"],
                "cfg9_minus_cfg65_mean": fac["cfg9_minus_cfg65"]["mean"], "cfg9_minus_cfg65_dz": fac["cfg9_minus_cfg65"]["cohens_dz"], "cfg9_minus_cfg65_sign_p": fac["cfg9_minus_cfg65"]["sign_p"],
                "cfg4_minus_cfg65_mean": fac["cfg4_minus_cfg65"]["mean"], "cfg4_minus_cfg65_sign_p": fac["cfg4_minus_cfg65"]["sign_p"],
                "inter_P1_vs_P0_cfg9_vs_4_mean": fac["inter_P1_vs_P0_cfg9_vs_4"]["mean"],
                "inter_P1_vs_P0_cfg9_vs_4_sign_p": fac["inter_P1_vs_P0_cfg9_vs_4"]["sign_p"],
                "inter_P2_vs_P0_cfg9_vs_4_mean": fac["inter_P2_vs_P0_cfg9_vs_4"]["mean"],
                "inter_P2_vs_P0_cfg9_vs_4_sign_p": fac["inter_P2_vs_P0_cfg9_vs_4"]["sign_p"],
            })
    _write_csv(
        report_dir / "factorial-effects.csv",
        ["subset", "metric", "n_sources", "marginal_P0", "marginal_P1", "marginal_P2",
         "marginal_cfg4", "marginal_cfg65", "marginal_cfg9",
         "eta2_within_prompt", "eta2_within_cfg", "eta2_within_interaction",
         "P1_minus_P0_mean", "P1_minus_P0_dz", "P1_minus_P0_sign_p",
         "P2_minus_P0_mean", "P2_minus_P0_dz", "P2_minus_P0_sign_p",
         "P2_minus_P1_mean", "P2_minus_P1_sign_p",
         "cfg9_minus_cfg4_mean", "cfg9_minus_cfg4_dz", "cfg9_minus_cfg4_sign_p",
         "cfg9_minus_cfg65_mean", "cfg9_minus_cfg65_dz", "cfg9_minus_cfg65_sign_p",
         "cfg4_minus_cfg65_mean", "cfg4_minus_cfg65_sign_p",
         "inter_P1_vs_P0_cfg9_vs_4_mean", "inter_P1_vs_P0_cfg9_vs_4_sign_p",
         "inter_P2_vs_P0_cfg9_vs_4_mean", "inter_P2_vs_P0_cfg9_vs_4_sign_p"],
        fac_rows,
    )

    # 5. leave-one-out.csv
    loo_rows = []
    loo_pairs = [("A8.4", "A8.0"), ("A8.7", "A8.0"), ("A8.2", "A8.0"), ("A8.5", "A8.0"), ("A8.8", "A8.0"), ("A8.1", "A8.0")]
    loo_metrics = ["clip_overcast_minus_sunny", "sky_blue_sky_frac", "sky_cloud_coverage_proxy", "sky_fg_delta_E", "dino_cosine"]
    for va, vb in loo_pairs:
        for m in loo_metrics:
            agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=all_ids)
            psd = {sid: info["delta_mean"] for sid, info in agg["per_source"].items()}
            for rec in compute_leave_one_source_out(psd):
                loo_rows.append({"comparison": f"{va} - {vb}", "metric": m, **rec})
    _write_csv(
        report_dir / "leave-one-out.csv",
        ["comparison", "metric", "omitted_sample_id", "source_delta", "share_of_total_delta",
         "full_mean", "loo_mean", "loo_median", "mean_shift_when_omitted"],
        loo_rows,
    )

    # 6. permission-zone-summary.csv (K, L, R_sky, R_nonsky per slot & variant mean)
    pz_rows = []
    for s in all_slots:
        sid = s["sample_id"]
        for v in R81_VARIANTS:
            rs = [r for r in s["runs"] if r["variant"] == v]
            for z in ("K", "L", "R_sky", "R_nonsky"):
                def _m(k: str) -> float | None:
                    vs = [float(x[k]) for x in rs if x.get(k) is not None]
                    return float(np.mean(vs)) if vs else None
                pz_rows.append({
                    "sample_id": sid, "source_id": s["source_id"], "variant": v, "zone": z,
                    "area_frac": _m(f"zone_{z}_area_frac"),
                    "rgb_mae_vs_T": _m(f"zone_{z}_rgb_mae_vs_T"),
                    "luma_mae_vs_T": _m(f"zone_{z}_luma_mae_vs_T"),
                    "changed_frac": _m(f"zone_{z}_changed_frac"),
                    "shadow_contrast": _m(f"zone_{z}_shadow_contrast"),
                    "delta_shadow_vs_T": _m(f"zone_{z}_delta_shadow_vs_T"),
                    "dark_shadow_frac": _m(f"zone_{z}_dark_shadow_frac"),
                    "share_of_fg_dark": _m(f"zone_{z}_share_of_fg_dark"),
                })
    _write_csv(
        report_dir / "permission-zone-summary.csv",
        ["sample_id", "source_id", "variant", "zone", "area_frac", "rgb_mae_vs_T", "luma_mae_vs_T",
         "changed_frac", "shadow_contrast", "delta_shadow_vs_T", "dark_shadow_frac", "share_of_fg_dark"],
        pz_rows,
    )

    # 7. configuration.csv, reproducibility.csv, cache-accounting.csv
    cfg_rows = [
        {
            "variant": v,
            "label": r81_cfg["variants"][v]["label"],
            "prompt_id": r81_cfg["variants"][v]["prompt_id"],
            "prompt_name": r81_cfg["prompts"][r81_cfg["variants"][v]["prompt_id"]]["name"],
            "cfg": r81_cfg["variants"][v]["cfg"],
            "depth_scale": r81_cfg["fixed_r42_condition_a"]["depth_scale"],
            "gain": r81_cfg["fixed_r42_condition_a"]["gain"],
            "steps": r81_cfg["fixed_r42_condition_a"]["steps"],
        }
        for v in R81_VARIANTS
    ]
    _write_csv(report_dir / "configuration.csv", ["variant", "label", "prompt_id", "prompt_name", "cfg", "depth_scale", "gain", "steps"], cfg_rows)

    repro_rows = []
    for s in all_slots:
        for rep in (0, 1, 2):
            rs = [r for r in s["runs"] if int(r["replicate"]) == rep]
            nshas = {r["noise_sha256"] for r in rs}
            a80_r = [r for r in rs if r["variant"] == "A8.0"][0]
            repro_rows.append({
                "sample_id": s["sample_id"], "source_id": s["source_id"], "replicate": rep,
                "noise_seed": rs[0]["noise_seed"], "shared_noise_sha256": rs[0]["noise_sha256"],
                "all_9_variants_same_noise_tensor": len(nshas) == 1,
                "a80_s0_bit_exact_with_r42": a80_r["r42_s0_parity_bit_exact"],
                "unique_output_hashes_across_9_variants": len({r["output_pixel_hash"] for r in rs}),
                "max_keep_error": max(int(r["keep_pixel_error"]) for r in rs),
                "max_ui_error": max(int(r["ui_pixel_error"]) for r in rs),
            })
    _write_csv(
        report_dir / "reproducibility.csv",
        ["sample_id", "source_id", "replicate", "noise_seed", "shared_noise_sha256",
         "all_9_variants_same_noise_tensor", "a80_s0_bit_exact_with_r42",
         "unique_output_hashes_across_9_variants", "max_keep_error", "max_ui_error"],
        repro_rows,
    )

    cache_rows = []
    for sf in sorted(report_dir.glob("shard-stats-*.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        cache_rows.append({**d, "slots": ",".join(d["slots"])})
    if cache_rows:
        _write_csv(
            report_dir / "cache-accounting.csv",
            ["job_id", "slots", "new_diffusion_runs", "reused_r42_proposals", "reused_r81_proposals",
             "diffusion_compute_seconds", "diffusion_peak_vram_bytes",
             "metrics_compute_seconds", "metrics_peak_vram_bytes",
             "unique_gpu_images_scored", "metric_dedup_hits"],
            cache_rows,
        )

    if not getattr(args, "skip_plots", False):
        _generate_plots_r81(all_slots, flat_rows, report_dir)

    visual_reviews: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                visual_reviews[row["sample_id"]] = row.get("summary_observation", "")
    _write_interactive_gallery_r81(all_slots, r81_cfg, visual_reviews, report_dir / "index.html")
    print(f"[publish] Generated Round 8.1 CSVs, 4 figures, and index.html in {report_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 8.1 gallery export & local publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r81-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r81-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)
    p_pub.add_argument("--skip-plots", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
