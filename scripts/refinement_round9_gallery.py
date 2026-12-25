"""Round 9 gallery exporter (UIT) and local scientific publisher (CSVs, plots, HTML).

Subcommands:
  - export  : Runs on UIT; exports deduplicated native 1536x662 JPEGs, diagnostic maps
              (permissions, strength, q_W, alpha_W, reflection, base/detail, depth,
              rain mask), 10 full comparison boards, 10 high-res 1:1 highlights,
              all-slot-results.json, and export.tar.gz.
  - publish : Runs locally; writes all Round 9 CSVs (including raw & Holm-Bonferroni
              adjusted p-values, 95% CIs, controls, 2x2 & 3x3 factorials, LOO, XAI/zone
              diagnostics), 5 publication PNG figures, and interactive index.html.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.experimental.round9 import (
    R9_ALL_VARIANTS,
    R9_CONTROL_VARIANTS,
    R9_MAIN_VARIANTS,
    R9_SENSITIVITY_GRID,
    aggregate_per_source_paired,
    compute_factorial_lambda_x_intensity,
    compute_factorial_wet_x_streaks,
    compute_leave_one_source_out,
    holm_bonferroni_adjust,
    load_round9_config,
)


def _save_jpeg(arr: np.ndarray, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, format="JPEG", quality=quality, subsampling=0)


def _font(size: int) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _colormap_turbo_like(val01: np.ndarray) -> np.ndarray:
    x = np.clip(val01.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _render_overlay(orig: np.ndarray, overlay: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return np.clip(orig.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def _render_scalar_heatmap(field: np.ndarray, vmax: float, mask: np.ndarray | None = None) -> np.ndarray:
    norm = np.clip(field.astype(np.float32) / max(vmax, 1e-6), 0.0, 1.0)
    cm = _colormap_turbo_like(norm)
    if mask is not None:
        cm = np.where(mask[..., None], cm, np.array([18, 22, 30], dtype=np.uint8))
    return cm


def _render_base_detail_split(b_f: np.ndarray, d_f: np.ndarray, m_road: np.ndarray) -> np.ndarray:
    h, w = b_f.shape
    mid = w // 2
    # Left half: Base luminance B_F (scaled for visibility); Right half: Detail D_F centered around 1.0
    b_vis = np.clip(np.power(np.clip(b_f, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    d_vis = np.clip((d_f - 0.5) * 255.0, 0, 255).astype(np.uint8)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :mid] = b_vis[:, :mid, None]
    out[:, mid:] = d_vis[:, mid:, None]
    out = np.where(m_road[..., None], out, (out * 0.25).astype(np.uint8))
    out[:, max(0, mid - 2) : min(w, mid + 2)] = [255, 220, 40]
    return out


def _annotate_tile(arr: np.ndarray, title: str, subtitle: str, size: tuple[int, int]) -> Image.Image:
    im = Image.fromarray(arr.astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
    bar_h = 34
    canvas = Image.new("RGB", (size[0], size[1] + bar_h), (16, 20, 28))
    canvas.paste(im, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 3), title, fill=(240, 246, 255), font=_font(13))
    draw.text((6, 18), subtitle, fill=(165, 195, 225), font=_font(11))
    return canvas


def _build_slot_board(meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """Comprehensive 4x6 comparison board (24 panels) covering X, T, R9.0..R9.3,
    all 6 controls C1..C6, Wet sensitivity W25/W75, Rain sensitivity S50-10/S50-30/S75-30,
    and 3-seed check + diagnostic maps."""
    sid = meta["sample_id"]
    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
    perm = _render_overlay(orig, np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB")), 0.48)
    refl = np.asarray(Image.open(slot_dir / "reflection_rb.png").convert("RGB"))
    depth = _colormap_turbo_like(np.load(slot_dir / "depth_norm.npy"))
    rmask = _colormap_turbo_like(np.clip(np.load(slot_dir / "rain_mask_r20_s0.npy") * 3.0, 0.0, 1.0))

    run_by_vs = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}

    def _img(v: str, rep: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        r = run_by_vs[(v, rep)]
        arr = np.asarray(Image.open(Path(r["output_png"])).convert("RGB"))
        return arr, r

    def _sub(r: dict[str, Any]) -> str:
        dn = r.get("dino_cosine", 0.0)
        rc = r.get("clip_rainy_minus_clear", 0.0)
        wd = r.get("clip_wet_minus_dry_roi")
        wd_s = f" WR:{wd:+.3f}" if wd is not None else ""
        return f"D:{dn:.4f} R-C:{rc:+.3f}{wd_s}"

    panels: list[tuple[np.ndarray, str, str]] = [
        (orig, f"{sid} Original X", f"{meta['source_id'].split('/')[0]} ({meta['group']})"),
        (ref_t, "Exposure T (g=0.68)", f"M_W={meta['areas']['M_W_frac']*100:.1f}% M_R={meta['areas']['R_frac']*100:.1f}%"),
        (perm, "K/L/R + M_W (Blue)", "Red=K Yel=L Cyan=Sky Blue=RoadR"),
        (refl, "Reflection R_b", f"K_v={meta['kernel_info']['vertical_blur_ksize']} K_g={meta['kernel_info']['gaussian_ksize']}"),
        (depth, "Depth Norm (1=Near)", f"Road>{'Sky' if meta['depth_direction']['near_is_high_verified'] else 'FAIL'}"),
        (rmask, "Rain Mask A_safe (r=20 s0)", "x3 gain vis; depth+M_R+f_R"),
    ]

    ordered_specs = [
        ("R9.0", 0, "R9.0 Baseline R4.2"),
        ("R9.1", 0, "R9.1 Wet (0.50)"),
        ("R9.2", 0, "R9.2 Streaks (r=20 s0)"),
        ("R9.3", 0, "R9.3 Wet+Str (0.50/20 s0)"),
        ("R9-W25", 0, "R9-W25 Wet (0.25)"),
        ("R9-W75", 0, "R9-W75 Wet (0.75)"),
        ("R9-C1", 0, "C1: CascadeRS Orig Wet"),
        ("R9-C2", 0, "C2: Uniform Wet Matched"),
        ("R9-C3", 0, "C3: Brightness-only"),
        ("R9-C4", 0, "C4: Depth-free Str (s0)"),
        ("R9-C5", 0, "C5: Additive Str (s0)"),
        ("R9-C6", 0, "C6: Full-frame Diag (s0)"),
        ("R9-S25-10", 0, "S25-10 (0.25/r=10 s0)"),
        ("R9-S50-10", 0, "S50-10 (0.50/r=10 s0)"),
        ("R9-S50-30", 0, "S50-30 (0.50/r=30 s0)"),
        ("R9-S75-30", 0, "S75-30 (0.75/r=30 s0)"),
        ("R9.3", 1, "R9.3 Seed 1 (0.50/20)"),
        ("R9.3", 2, "R9.3 Seed 2 (0.50/20)"),
    ]
    for v, rep, lbl in ordered_specs:
        arr, r = _img(v, rep)
        panels.append((arr, lbl, _sub(r)))

    cols, rows_n = 6, 4
    tw, th = 384, 166
    pad = 8
    header_h = 42
    board = Image.new("RGB", (cols * tw + (cols + 1) * pad, header_h + rows_n * (th + 34) + (rows_n + 1) * pad), (10, 13, 18))
    draw = ImageDraw.Draw(board)
    draw.text(
        (12, 10),
        f"Round 9 Full Board — {sid} ({meta['source_id']}) | M_W={meta['areas']['M_W_frac']*100:.1f}% | "
        f"M_R={meta['areas']['R_frac']*100:.1f}% | brightness_R42={meta['brightness_r42']:.3f}",
        fill=(245, 248, 255),
        font=_font(18),
    )
    for idx, (arr, title, sub) in enumerate(panels):
        rr, cc = divmod(idx, cols)
        tile = _annotate_tile(arr, title, sub, (tw, th))
        board.paste(tile, (pad + cc * (tw + pad), header_h + pad + rr * (th + 34 + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=90)


def _pick_1to1_crop_box(m_w: np.ndarray, m_road_full: np.ndarray, h: int, w: int, cw: int = 384, ch: int = 240) -> tuple[int, int, int, int]:
    """Choose deterministic 1:1 native crop focusing on M_W road surface & horizon/boundary."""
    target = m_w if m_w.any() else m_road_full
    if target.any():
        ys, xs = np.nonzero(target)
        cy = int(np.percentile(ys, 45))
        cx = int(np.median(xs))
    else:
        cy, cx = int(h * 0.55), w // 2
    y0 = max(0, min(h - ch, cy - ch // 2))
    x0 = max(0, min(w - cw, cx - cw // 2))
    return (y0, y0 + ch, x0, x0 + cw)


def _build_slot_highlight(meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """High-res comparison highlight: top row full native context (Original, R9.0, R9.1, R9.3),
    middle & bottom rows 1:1 native pixel crops across R9.0, R9.1, R9-C1, R9-C2, R9-C3,
    R9.2, R9.3, R9-C4, R9-C5, R9-C6, R9-S50-30, R9-W75."""
    sid = meta["sample_id"]
    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    m_w = np.load(slot_dir / "m_w.npy")
    m_road = np.load(slot_dir / "m_road_full.npy")
    h, w = orig.shape[:2]
    y0, y1, x0, x1 = _pick_1to1_crop_box(m_w, m_road, h, w, cw=384, ch=240)

    run_by_vs = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}

    def _get(v: str, rep: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        r = run_by_vs[(v, rep)]
        return np.asarray(Image.open(Path(r["output_png"])).convert("RGB")), r

    r90, m90 = _get("R9.0", 0)
    r91, m91 = _get("R9.1", 0)
    r93, m93 = _get("R9.3", 0)

    # Top row: 4 wide panels with crop box drawn
    top_panels = []
    for arr, title, sub in (
        (orig, f"{sid} Original X (Full)", f"{meta['source_id']}"),
        (r90, "R9.0 Baseline R4.2", f"DINO={m90['dino_cosine']:.4f} R-C={m90['clip_rainy_minus_clear']:+.4f}"),
        (r91, "R9.1 Wet Only (0.50)", f"DINO={m91['dino_cosine']:.4f} R-C={m91['clip_rainy_minus_clear']:+.4f}"),
        (r93, "R9.3 Wet+Streaks (0.50/20 s0)", f"DINO={m93['dino_cosine']:.4f} R-C={m93['clip_rainy_minus_clear']:+.4f}"),
    ):
        im = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([x0, y0, x1, y1], outline=(255, 220, 40), width=4)
        top_panels.append(_annotate_tile(np.asarray(im), title, sub, (384, 166)))

    crop_specs = [
        ("R9.0", 0, "1:1 R9.0 (R4.2 Base)"),
        ("R9.1", 0, "1:1 R9.1 Wet (0.50)"),
        ("R9-W75", 0, "1:1 R9-W75 Wet (0.75)"),
        ("R9-C1", 0, "1:1 C1: CascadeRS Orig"),
        ("R9-C2", 0, "1:1 C2: Uniform Matched"),
        ("R9-C3", 0, "1:1 C3: Brightness-only"),
        ("R9.2", 0, "1:1 R9.2 Streaks (r=20)"),
        ("R9.3", 0, "1:1 R9.3 Wet+Str (0.50/20)"),
        ("R9-C4", 0, "1:1 C4: Depth-free Str"),
        ("R9-C5", 0, "1:1 C5: Additive Str"),
        ("R9-C6", 0, "1:1 C6: Full-frame Diag"),
        ("R9-S50-30", 0, "1:1 S50-30 (0.50/r=30)"),
    ]
    crop_tiles = []
    for v, rep, lbl in crop_specs:
        arr, r = _get(v, rep)
        crop = arr[y0:y1, x0:x1]
        hp = r.get("road_highpass_corr")
        hp_s = f" HP:{hp:.4f}" if hp is not None else ""
        sub = f"D:{r['dino_cosine']:.4f} LPIPS_R42:{r['lpips_r42']:.4f}{hp_s}"
        crop_tiles.append(_annotate_tile(crop, lbl, sub, (384, 240)))

    pad = 8
    header_h = 40
    bw = 4 * 384 + 5 * pad
    bh = header_h + (166 + 34 + pad) + 3 * (240 + 34 + pad) + pad
    canvas = Image.new("RGB", (bw, bh), (10, 13, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        f"Round 9 1:1 Native Highlight — {sid} ({meta['source_id']}) | Crop [{x0}:{x1}, {y0}:{y1}] | M_W={meta['areas']['M_W_frac']*100:.1f}%",
        fill=(245, 248, 255),
        font=_font(17),
    )
    y_cur = header_h + pad
    for i, t in enumerate(top_panels):
        canvas.paste(t, (pad + i * (384 + pad), y_cur))
    y_cur += 166 + 34 + pad
    for idx, t in enumerate(crop_tiles):
        rr, cc = divmod(idx, 4)
        canvas.paste(t, (pad + cc * (384 + pad), y_cur + rr * (240 + 34 + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)


def cmd_export(args: argparse.Namespace) -> None:
    r9_cfg = load_round9_config(args.r9_config)
    run_root = args.run_root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for fname in ("token-check.json", "protocol-manifest.json", "seed-manifest.json", "smoke-verification.json"):
        src = run_root / fname
        if src.exists():
            (out / fname).write_bytes(src.read_bytes())
    for sf in sorted(run_root.glob("run-stats-*.json")):
        (out / sf.name).write_bytes(sf.read_bytes())

    all_slots: list[dict[str, Any]] = []
    for sid in r9_cfg["slots"]:
        slot_dir = run_root / "slots" / sid
        meta = json.loads((slot_dir / "slot-results.json").read_text(encoding="utf-8"))
        nat_dir = out / "native" / sid
        nat_dir.mkdir(parents=True, exist_ok=True)

        orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
        ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
        perm_raw = np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB"))
        refl_rb = np.asarray(Image.open(slot_dir / "reflection_rb.png").convert("RGB"))
        strength = np.load(slot_dir / "strength.npy")
        q_w = np.load(slot_dir / "q_w.npy")
        alpha_w = np.load(slot_dir / "alpha_w_r91.npy")
        b_f = np.load(slot_dir / "base_bf.npy")
        d_f = np.load(slot_dir / "detail_df.npy")
        depth_n = np.load(slot_dir / "depth_norm.npy")
        rain_m = np.load(slot_dir / "rain_mask_r20_s0.npy")
        m_w = np.load(slot_dir / "m_w.npy")
        m_road = np.load(slot_dir / "m_road_full.npy")

        _save_jpeg(orig, nat_dir / "original.jpg", quality=92)
        _save_jpeg(ref_t, nat_dir / "T.jpg", quality=92)
        _save_jpeg(_render_overlay(orig, perm_raw, 0.48), nat_dir / "permissions.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(strength, 0.80), nat_dir / "strength.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(q_w, 1.0, mask=m_w), nat_dir / "q_w.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(alpha_w, 0.50, mask=m_w), nat_dir / "alpha_w.jpg", quality=88)
        _save_jpeg(refl_rb, nat_dir / "reflection.jpg", quality=88)
        _save_jpeg(_render_base_detail_split(b_f, d_f, m_road), nat_dir / "base_detail.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(depth_n), nat_dir / "depth.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(np.clip(rain_m * 3.0, 0.0, 1.0)), nat_dir / "rain_mask.jpg", quality=88)

        saved_by_hash: dict[str, str] = {}
        for r in meta["runs"]:
            hsh = r["output_pixel_hash"]
            if hsh not in saved_by_hash:
                v, rep = r["variant"], int(r["replicate"])
                rel = f"native/{sid}/{v}_s{rep}.jpg"
                arr = np.asarray(Image.open(Path(r["output_png"])).convert("RGB"))
                _save_jpeg(arr, out / rel, quality=92)
                saved_by_hash[hsh] = rel
            r["native_jpeg"] = saved_by_hash[hsh]

        _build_slot_board(meta, slot_dir, out / "boards" / f"{sid}.jpg")
        _build_slot_highlight(meta, slot_dir, out / "highlights" / f"{sid}_highlight.jpg")
        for r in meta["runs"]:
            r.pop("output_png", None)
        all_slots.append(meta)
        print(f"[export] {sid}: {len(saved_by_hash)} unique native JPEGs + 10 refs/diag + board + highlight", flush=True)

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


def _generate_plots_r9(all_slots: list[dict[str, Any]], flat_rows: list[dict[str, Any]], report_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    road_ids = [s["sample_id"] for s in all_slots if s["has_road_inpaint"]]
    all_ids = [s["sample_id"] for s in all_slots]

    def _src_mean(variant: str, metric: str, sids: list[str]) -> float:
        vals = []
        for sid in sids:
            vs = [float(r[metric]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == variant and r.get(metric) is not None]
            if vs:
                vals.append(float(np.mean(vs)))
        return float(np.mean(vals)) if vals else float("nan")

    # 1. Sensitivity Heatmaps (lambda_W x rain_intensity) on Road-editable (n=9)
    hm_specs = [
        ("clip_rainy_minus_clear", "StreetCLIP Rainy−Clear ↑", "YlGnBu", ".4f"),
        ("clip_wet_minus_dry_roi", "StreetCLIP Wet−Dry Road ROI ↑", "PuBuGn", ".4f"),
        ("clip_natural_minus_artificial", "StreetCLIP Natural−Artificial ↑", "YlGn", ".4f"),
        ("dino_cosine", "DINOv3 Cosine ↑", "viridis", ".4f"),
        ("depth_consistency", "Depth Consistency ↑", "magma", ".4f"),
        ("road_highpass_corr", "Road High-pass Corr ↑", "cividis", ".4f"),
    ]
    lams = (0.25, 0.50, 0.75)
    ints = (10, 20, 30)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (m, title, cmap, fmt_s) in zip(axes.flat, hm_specs):
        mat = np.zeros((3, 3), dtype=np.float64)
        for li, lw in enumerate(lams):
            for ii, ri in enumerate(ints):
                mat[li, ii] = _src_mean(R9_SENSITIVITY_GRID[(lw, ri)], m, road_ids)
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["r = 10", "r = 20 (Main)", "r = 30"], fontsize=9)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["λ_W = 0.25", "λ_W = 0.50 (Main)", "λ_W = 0.75"], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
        for li in range(3):
            for ii in range(3):
                val = mat[li, ii]
                norm = (val - vmin) / max(vmax - vmin, 1e-12)
                rgba = im.cmap(norm)
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                color = "black" if lum > 0.52 else "white"
                ax.text(ii, li, format(val, fmt_s), ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Round 9 Sensitivity Grid (λ_W × Rain Intensity) — Road-Editable Sources (n=9, 3-seed avg per source)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "sensitivity_heatmaps.png", dpi=150)
    plt.close(fig)

    # 2. 2x2 Interaction Plots (Wet x Streaks) on Road-editable (n=9)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    int_metrics = [
        ("clip_rainy_minus_clear", "StreetCLIP Rainy−Clear ↑"),
        ("clip_wet_minus_dry_roi", "StreetCLIP Wet−Dry ROI ↑"),
        ("clip_natural_minus_artificial", "StreetCLIP Natural−Art ↑"),
        ("dino_cosine", "DINOv3 Cosine ↑"),
    ]
    for ax, (m, title) in zip(axes, int_metrics):
        y_nowet = [_src_mean("R9.0", m, road_ids), _src_mean("R9.2", m, road_ids)]
        y_wet = [_src_mean("R9.1", m, road_ids), _src_mean("R9.3", m, road_ids)]
        ax.plot([0, 1], y_nowet, "o-", linewidth=2.2, markersize=7, label="No Wet", color="#3b82f6")
        ax.plot([0, 1], y_wet, "s-", linewidth=2.2, markersize=7, label="Wet (λ=0.50)", color="#10b981")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Streaks", "Streaks (r=20)"])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Round 9 Main 2×2 Factorial Interaction (Wet × Streaks, Road-Editable n=9)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(fig_dir / "interaction_wet_x_streaks.png", dpi=150)
    plt.close(fig)

    # 3. Pareto Trade-off (Weather Fidelity vs Geographic Preservation)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    colors = {"main": "#2563eb", "control": "#ea580c", "diagnostic": "#dc2626", "sensitivity": "#059669"}
    markers = {"main": "o", "control": "^", "diagnostic": "X", "sensitivity": "s"}
    # Group lookup
    vgroups = {v: ("main" if v in R9_MAIN_VARIANTS else ("diagnostic" if v == "R9-C6" else ("control" if v in R9_CONTROL_VARIANTS else "sensitivity"))) for v in R9_ALL_VARIANTS}
    for v in R9_ALL_VARIANTS:
        g = vgroups[v]
        x1 = _src_mean(v, "clip_rainy_minus_clear", road_ids)
        y1 = _src_mean(v, "dino_cosine", road_ids)
        ax1.scatter(x1, y1, s=75, color=colors[g], marker=markers[g], edgecolor="black", linewidth=0.6)
        ax1.annotate(v, (x1, y1), xytext=(4, 3), textcoords="offset points", fontsize=7.5)

        x2 = _src_mean(v, "clip_wet_minus_dry_roi", road_ids)
        y2 = _src_mean(v, "road_highpass_corr", road_ids)
        ax2.scatter(x2, y2, s=75, color=colors[g], marker=markers[g], edgecolor="black", linewidth=0.6)
        ax2.annotate(v, (x2, y2), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    ax1.set_xlabel("StreetCLIP Rainy−Clear ↑")
    ax1.set_ylabel("DINOv3 Cosine ↑")
    ax1.set_title("Global Rain Fidelity vs DINOv3 Preservation (n=9)", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("StreetCLIP Wet−Dry Road ROI ↑")
    ax2.set_ylabel("Road High-pass Correlation ↑")
    ax2.set_title("Wet Road Fidelity vs Road Micro-Texture Preservation (n=9)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_tradeoff.png", dpi=150)
    plt.close(fig)

    # 4. Scientific Controls Direct Bar Comparison (Road-editable n=9)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    wet_vs = ["R9.0", "R9.1", "R9-W75", "R9-C1", "R9-C2", "R9-C3"]
    rain_vs = ["R9.0", "R9.2", "R9-C4", "R9-C5", "R9.3", "R9-C6"]
    v0 = [_src_mean(v, "clip_wet_minus_dry_roi", road_ids) for v in wet_vs]
    axes[0].bar(wet_vs, v0, color=["#64748b", "#2563eb", "#059669", "#ea580c", "#d97706", "#ca8a04"])
    for idx_b, val in enumerate(v0):
        axes[0].text(idx_b, val + 0.0012, f"{val:+.3f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    axes[0].set_title("Wet Controls: Wet−Dry Road ROI ↑", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)

    v1 = [_src_mean(v, "road_highpass_corr", road_ids) for v in wet_vs]
    axes[1].bar(wet_vs, v1, color=["#64748b", "#2563eb", "#059669", "#ea580c", "#d97706", "#ca8a04"])
    axes[1].set_ylim(0.50, 1.06)
    for idx_b, val in enumerate(v1):
        axes[1].text(idx_b, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_title("Wet Controls: Road Texture HP Corr ↑", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    v2 = [_src_mean(v, "clip_rainy_minus_clear", road_ids) for v in rain_vs]
    axes[2].bar(rain_vs, v2, color=["#64748b", "#2563eb", "#ea580c", "#d97706", "#059669", "#dc2626"])
    for idx_b, val in enumerate(v2):
        va = "bottom" if val >= 0 else "top"
        off = 0.0005 if val >= 0 else -0.0005
        axes[2].text(idx_b, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=8, fontweight="bold")
    axes[2].set_title("Rain Controls: Rainy−Clear ↑", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Round 9 Scientific Controls Comparison (Road-Editable n=9)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "controls_comparison.png", dpi=150)
    plt.close(fig)

    # 5. Per-Slot Seed Robustness B01-B10 (R9.0, R9.1, R9.2, R9.3, R9-C6)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.2), sharex=True)
    xs = np.arange(len(all_ids))
    show_vs = [("R9.0", "#64748b", "o"), ("R9.1", "#059669", "s"), ("R9.2", "#2563eb", "^"), ("R9.3", "#7c3aed", "D"), ("R9-C6", "#dc2626", "X")]
    for idx_v, (v, col, mk) in enumerate(show_vs):
        off = (idx_v - 2) * 0.14
        rc_m, rc_sd, dn_m, dn_sd = [], [], [], []
        for sid in all_ids:
            rs_rc = [float(r["clip_rainy_minus_clear"]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == v]
            rs_dn = [float(r["dino_cosine"]) for r in flat_rows if r["sample_id"] == sid and r["variant"] == v]
            rc_m.append(float(np.mean(rs_rc)))
            rc_sd.append(float(np.std(rs_rc, ddof=0)))
            dn_m.append(float(np.mean(rs_dn)))
            dn_sd.append(float(np.std(rs_dn, ddof=0)))
        ax1.errorbar(xs + off, rc_m, yerr=rc_sd, fmt=mk, color=col, capsize=3, label=v, markersize=6)
        ax2.errorbar(xs + off, dn_m, yerr=dn_sd, fmt=mk, color=col, capsize=3, label=v, markersize=6)
    ax1.set_ylabel("StreetCLIP Rainy−Clear ↑")
    ax1.set_title("Per-Source Procedural Seed Robustness (Mean ± SD across 3 rain seeds, B01–B10)", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=5, fontsize=9)
    ax2.set_ylabel("DINOv3 Cosine ↑")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{s['sample_id']}\n({s['source_id'].split('/')[0][:10]})" for s in all_slots], fontsize=8.5)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "seed_robustness_b01_b10.png", dpi=150)
    plt.close(fig)


def _write_interactive_gallery_r9(
    all_slots: list[dict[str, Any]],
    r9_cfg: dict[str, Any],
    visual_reviews: dict[str, str],
    out_path: Path,
) -> None:
    """Self-contained interactive HTML gallery (native 1536x662, slider, zoom 1:1, Blind Review + Reveal ID, diagnostic maps)."""
    data_payload = []
    for s in all_slots:
        sid = s["sample_id"]
        by_vs = {}
        for r in s["runs"]:
            by_vs[f"{r['variant']}_s{int(r['replicate'])}"] = {
                "img": r["native_jpeg"],
                "dino": r.get("dino_cosine"),
                "depth": r.get("depth_consistency"),
                "lpips_x": r.get("lpips_original"),
                "lpips_r42": r.get("lpips_r42"),
                "clip_rc": r.get("clip_rainy_minus_clear"),
                "clip_wd_roi": r.get("clip_wet_minus_dry_roi"),
                "clip_na": r.get("clip_natural_minus_artificial"),
                "hp_corr": r.get("road_highpass_corr"),
                "lap_r": r.get("road_lap_ratio_vs_r42"),
                "chroma": r.get("road_chroma_drift"),
                "keep_err": r.get("keep_pixel_error"),
                "ui_err": r.get("ui_pixel_error"),
            }
        data_payload.append({
            "sid": sid,
            "source_id": s["source_id"],
            "group": s["group"],
            "has_road": s["has_road_inpaint"],
            "m_w_pct": round(s["areas"]["M_W_frac"] * 100.0, 2),
            "m_r_pct": round(s["areas"]["R_frac"] * 100.0, 2),
            "review": visual_reviews.get(sid, ""),
            "refs": {
                "Original X": f"native/{sid}/original.jpg",
                "Exposure T": f"native/{sid}/T.jpg",
                "Permissions K/L/R/M_W": f"native/{sid}/permissions.jpg",
                "Strength Map S": f"native/{sid}/strength.jpg",
                "XAI Road Map q_W": f"native/{sid}/q_w.jpg",
                "Effective Alpha_W": f"native/{sid}/alpha_w.jpg",
                "Reflection R_b": f"native/{sid}/reflection.jpg",
                "Base / Detail Split": f"native/{sid}/base_detail.jpg",
                "Depth Norm (1=Near)": f"native/{sid}/depth.jpg",
                "Rain Mask A_safe (s0)": f"native/{sid}/rain_mask.jpg",
            },
            "runs": by_vs,
        })

    variant_labels = {v: r9_cfg["variants"][v]["label"] for v in R9_ALL_VARIANTS}
    html_text = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>GeoCERA Phase 5 Round 9 — Wet Surface & Rain Streak Interactive Gallery</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0b0f17; color: #e2e8f0; }}
  header {{ padding: 14px 20px; background: #111827; border-bottom: 1px solid #1f2937; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }}
  h1 {{ margin: 0; font-size: 17px; color: #f8fafc; }}
  .controls {{ padding: 12px 20px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  select, button {{ background: #1e293b; color: #f1f5f9; border: 1px solid #334155; padding: 6px 10px; border-radius: 6px; font-size: 13px; cursor: pointer; }}
  button.active {{ background: #2563eb; border-color: #3b82f6; }}
  .stage-wrap {{ padding: 16px 20px; overflow: auto; }}
  .compare-box {{ position: relative; display: inline-block; border: 1px solid #334155; background: #000; user-select: none; }}
  .compare-box img {{ display: block; max-width: 100%; height: auto; }}
  .compare-box.zoom11 img {{ max-width: none; width: 1536px; height: 662px; }}
  .overlay-clip {{ position: absolute; top: 0; left: 0; height: 100%; overflow: hidden; border-right: 2px solid #facc15; }}
  .overlay-clip img {{ max-width: none; }}
  .badge {{ position: absolute; top: 8px; padding: 4px 8px; background: rgba(15,23,42,0.82); color: #f8fafc; font-size: 12px; border-radius: 4px; pointer-events: none; }}
  .badge-l {{ left: 8px; }} .badge-r {{ right: 8px; }}
  .slider-row {{ margin-top: 10px; display: flex; align-items: center; gap: 12px; max-width: 1536px; }}
  .slider-row input[type=range] {{ flex: 1; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 14px; max-width: 1536px; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 10px 14px; font-size: 12.5px; line-height: 1.5; }}
  .card h3 {{ margin: 0 0 6px 0; font-size: 13.5px; color: #93c5fd; }}
  .diag-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .links {{ margin-top: 10px; font-size: 12.5px; }}
  .links a {{ color: #60a5fa; margin-right: 14px; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 9 — Geographic Evidence-Guided Wet Surface &amp; Rain Streak Rendering (B01–B10, Native 1536×662)</h1>
</header>
<div class="controls">
  <label>Slot: <select id="selSlot"></select></label>
  <label>Left (Before): <select id="selLeft"></select></label>
  <label>Right (After): <select id="selRight"></select></label>
  <label>Rain Seed: <select id="selSeed"><option value="0">Seed 0</option><option value="1">Seed 1</option><option value="2">Seed 2</option></select></label>
  <button id="btnZoom">Zoom 1:1 (1536×662)</button>
  <button id="btnBlind">Blind Review Mode</button>
  <button id="btnReveal" style="display:none;">Reveal IDs</button>
</div>
<div class="stage-wrap">
  <div id="compareBox" class="compare-box">
    <img id="imgRight" src="" alt="Right"/>
    <div id="clipDiv" class="overlay-clip"><img id="imgLeft" src="" alt="Left"/></div>
    <div id="badgeL" class="badge badge-l"></div>
    <div id="badgeR" class="badge badge-r"></div>
  </div>
  <div class="slider-row">
    <span>Left</span>
    <input id="splitRange" type="range" min="0" max="100" value="50"/>
    <span>Right</span>
  </div>
  <div class="diag-row" id="diagBtns"></div>
  <div class="meta-grid">
    <div class="card" id="cardSlot"></div>
    <div class="card" id="cardLeft"></div>
    <div class="card" id="cardRight"></div>
  </div>
  <div class="links" id="slotLinks"></div>
</div>
<script>
const SLOTS = {json.dumps(data_payload)};
const VLABELS = {json.dumps(variant_labels)};
const VORDER = {json.dumps(list(R9_ALL_VARIANTS))};

const selSlot = document.getElementById('selSlot');
const selLeft = document.getElementById('selLeft');
const selRight = document.getElementById('selRight');
const selSeed = document.getElementById('selSeed');
const imgLeft = document.getElementById('imgLeft');
const imgRight = document.getElementById('imgRight');
const clipDiv = document.getElementById('clipDiv');
const compareBox = document.getElementById('compareBox');
const splitRange = document.getElementById('splitRange');
const badgeL = document.getElementById('badgeL');
const badgeR = document.getElementById('badgeR');
const btnZoom = document.getElementById('btnZoom');
const btnBlind = document.getElementById('btnBlind');
const btnReveal = document.getElementById('btnReveal');
const diagBtns = document.getElementById('diagBtns');

let blindMode = false;
let revealed = false;
let blindSwap = false;

SLOTS.forEach((s, i) => {{
  const o = document.createElement('option');
  o.value = i;
  o.textContent = `${{s.sid}} — ${{s.source_id.split('/')[0]}} (${{s.group}}, M_W=${{s.m_w_pct}}%)`;
  selSlot.appendChild(o);
}});

function populateChoice(sel, defVal) {{
  sel.innerHTML = '';
  ['Original X', 'Exposure T'].forEach(k => {{
    const o = document.createElement('option');
    o.value = 'ref:' + k; o.textContent = k; sel.appendChild(o);
  }});
  VORDER.forEach(v => {{
    const o = document.createElement('option');
    o.value = 'var:' + v; o.textContent = `${{v}} — ${{VLABELS[v]}}`; sel.appendChild(o);
  }});
  Object.keys(SLOTS[0].refs).forEach(k => {{
    if (k !== 'Original X' && k !== 'Exposure T') {{
      const o = document.createElement('option');
      o.value = 'ref:' + k; o.textContent = '[Map] ' + k; sel.appendChild(o);
    }}
  }});
  sel.value = defVal;
}}
populateChoice(selLeft, 'var:R9.0');
populateChoice(selRight, 'var:R9.3');

function resolveItem(slot, val, seed) {{
  if (val.startsWith('ref:')) {{
    const k = val.slice(4);
    return {{ label: k, src: slot.refs[k], metrics: null }};
  }}
  const v = val.slice(4);
  const rec = slot.runs[`${{v}}_s${{seed}}`];
  return {{ label: `${{v}} s${{seed}} — ${{VLABELS[v]}}`, src: rec.img, metrics: rec }};
}}

function fmtCard(title, item) {{
  if (!item.metrics) return `<h3>${{title}}</h3><div>Reference / Diagnostic Map</div>`;
  const m = item.metrics;
  const f4 = x => (x === null || x === undefined) ? 'NA' : Number(x).toFixed(4);
  return `<h3>${{title}}</h3>
    <div>DINOv3: <b>${{f4(m.dino)}}</b> | Depth: <b>${{f4(m.depth)}}</b></div>
    <div>LPIPS X: ${{f4(m.lpips_x)}} | LPIPS R4.2: ${{f4(m.lpips_r42)}}</div>
    <div>CLIP Rainy−Clear: <b>${{f4(m.clip_rc)}}</b> | Wet−Dry ROI: <b>${{f4(m.clip_wd_roi)}}</b></div>
    <div>CLIP Nat−Art: ${{f4(m.clip_na)}} | Road HP Corr: ${{f4(m.hp_corr)}} | Lap: ${{f4(m.lap_r)}}</div>
    <div>Road Chroma Drift: ${{f4(m.chroma)}} | Keep Err: ${{m.keep_err}} | UI Err: ${{m.ui_err}}</div>`;
}}

function syncSplit() {{
  const pct = Number(splitRange.value);
  const w = imgRight.clientWidth || 1536;
  imgLeft.style.width = w + 'px';
  clipDiv.style.width = (w * pct / 100.0) + 'px';
}}

function render() {{
  const slot = SLOTS[Number(selSlot.value)];
  const seed = Number(selSeed.value);
  let L = resolveItem(slot, selLeft.value, seed);
  let R = resolveItem(slot, selRight.value, seed);
  if (blindMode && blindSwap) {{ const tmp = L; L = R; R = tmp; }}

  imgLeft.src = L.src;
  imgRight.src = R.src;
  const hide = blindMode && !revealed;
  badgeL.textContent = hide ? 'Candidate A (Blind)' : L.label;
  badgeR.textContent = hide ? 'Candidate B (Blind)' : R.label;

  document.getElementById('cardSlot').innerHTML = `<h3>${{slot.sid}} — ${{slot.source_id}}</h3>
    <div>Group: <b>${{slot.group}}</b> | Road Inpaint M_W: <b>${{slot.m_w_pct}}%</b> | Total Inpaint M_R: <b>${{slot.m_r_pct}}%</b></div>
    <div style="margin-top:4px;color:#cbd5e1;">${{slot.review || 'Review summary available in visual-review.csv'}}</div>`;
  document.getElementById('cardLeft').innerHTML = hide ? '<h3>Candidate A (Blind)</h3><div>Click Reveal IDs to inspect metrics.</div>' : fmtCard('Left: ' + L.label, L);
  document.getElementById('cardRight').innerHTML = hide ? '<h3>Candidate B (Blind)</h3><div>Click Reveal IDs to inspect metrics.</div>' : fmtCard('Right: ' + R.label, R);

  document.getElementById('slotLinks').innerHTML =
    `<a href="boards/${{slot.sid}}.jpg" target="_blank">Open 24-panel Full Board (${{slot.sid}})</a>` +
    `<a href="highlights/${{slot.sid}}_highlight.jpg" target="_blank">Open 1:1 Native Highlight (${{slot.sid}})</a>`;

  diagBtns.innerHTML = '';
  Object.keys(slot.refs).forEach(k => {{
    const b = document.createElement('button');
    b.textContent = 'Left → ' + k;
    b.onclick = () => {{ selLeft.value = 'ref:' + k; render(); }};
    diagBtns.appendChild(b);
  }});
}}

imgRight.onload = syncSplit;
splitRange.oninput = syncSplit;
window.onresize = syncSplit;
[selSlot, selLeft, selRight, selSeed].forEach(el => el.onchange = () => {{
  if (blindMode) {{ blindSwap = Math.random() < 0.5; revealed = false; }}
  render();
}});
btnZoom.onclick = () => {{ compareBox.classList.toggle('zoom11'); btnZoom.classList.toggle('active'); setTimeout(syncSplit, 30); }};
btnBlind.onclick = () => {{
  blindMode = !blindMode; revealed = false; blindSwap = Math.random() < 0.5;
  btnBlind.classList.toggle('active', blindMode);
  btnReveal.style.display = blindMode ? 'inline-block' : 'none';
  render();
}};
btnReveal.onclick = () => {{ revealed = !revealed; render(); }};
render();
</script>
</body>
</html>
"""
    out_path.write_text(html_text, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    r9_cfg = load_round9_config(args.r9_config)
    report_dir = args.report_dir
    all_slots = json.loads((report_dir / "all-slot-results.json").read_text(encoding="utf-8"))
    flat_rows: list[dict[str, Any]] = []
    for s in all_slots:
        for r in s["runs"]:
            flat_rows.append({
                **r,
                "has_road_inpaint": s["has_road_inpaint"],
                "m_w_frac": s["areas"]["M_W_frac"],
                "m_r_frac": s["areas"]["R_frac"],
            })

    # 1. per-slot-per-seed.csv
    per_cols = [
        "sample_id", "source_id", "slot_id", "group", "has_road_inpaint", "m_w_frac", "m_r_frac",
        "variant", "variant_group", "wet_mode", "lambda_w", "rain_mode", "intensity", "deterministic", "candidate_eligible",
        "replicate", "rain_seed", "rain_state_sha256", "theta_base_deg", "z_shared",
        "cache_key", "cache_kind", "r90_parity_bit_exact", "output_pixel_hash",
        "keep_pixel_error", "keep_changed_frac", "keep_rgb_mae", "ui_pixel_error", "outside_allowed_error",
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_r42",
        "road_rgb_mae_vs_r42", "road_highpass_corr", "road_lap_ratio_vs_r42", "road_lap_ratio_vs_T",
        "road_chroma_drift", "road_luma_mean", "road_luma_std", "road_luma_delta_vs_r42", "road_texture_retention",
        "reflection_leakage_mae", "reflection_leakage_max", "mw_boundary_discontinuity",
        "kr_boundary_grad_ratio", "lr_boundary_grad_ratio",
        "wet_pre_clip_frac", "wet_sat_high_frac", "wet_gain_p05", "wet_gain_p50", "wet_gain_p95", "wet_gain_p99", "wet_gain_max", "wet_gain_gt2_frac",
        "wet_alpha_mean", "wet_alpha_sum", "rain_pre_clip_frac",
        "rain_opacity_mean", "rain_opacity_p95", "rain_opacity_max", "rain_streak_coverage",
        "rain_depth_near_mean", "rain_depth_mid_mean", "rain_depth_far_mean",
        "matched_param", "matched_residual",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi", "clip_natural_minus_artificial",
        "cpu_render_seconds",
    ]
    _write_csv(report_dir / "per-slot-per-seed.csv", per_cols, flat_rows)

    all_ids = [s["sample_id"] for s in all_slots]
    road_ids = [s["sample_id"] for s in all_slots if s["has_road_inpaint"]]
    no_road_ids = [s["sample_id"] for s in all_slots if not s["has_road_inpaint"]]
    subsets = [("All", all_ids), ("Road_editable", road_ids), ("No_road_B03", no_road_ids)]

    metrics_list = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_r42",
        "keep_pixel_error", "keep_changed_frac", "ui_pixel_error", "outside_allowed_error",
        "road_rgb_mae_vs_r42", "road_highpass_corr", "road_lap_ratio_vs_r42", "road_lap_ratio_vs_T",
        "road_chroma_drift", "road_luma_mean", "road_luma_std", "road_luma_delta_vs_r42", "road_texture_retention",
        "reflection_leakage_mae", "mw_boundary_discontinuity", "kr_boundary_grad_ratio", "lr_boundary_grad_ratio",
        "wet_pre_clip_frac", "wet_gain_p50", "wet_gain_p95", "wet_gain_max", "wet_gain_gt2_frac",
        "rain_pre_clip_frac", "rain_opacity_mean", "rain_streak_coverage",
        "rain_depth_near_mean", "rain_depth_mid_mean", "rain_depth_far_mean",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi", "clip_natural_minus_artificial",
    ]

    # 2. summary.csv (source-aggregated BEFORE averaging)
    sum_rows = []
    for sname, sids in subsets:
        if not sids:
            continue
        for v in R9_ALL_VARIANTS:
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
                    "source_mean": float(arr.mean()), "source_std": float(arr.std(ddof=0)),
                    "source_median": float(np.median(arr)), "source_min": float(arr.min()), "source_max": float(arr.max()),
                    "within_source_seed_std_mean": float(np.mean(src_stds)),
                })
    _write_csv(
        report_dir / "summary.csv",
        ["subset", "variant", "metric", "n_sources", "source_mean", "source_std", "source_median", "source_min", "source_max", "within_source_seed_std_mean"],
        sum_rows,
    )

    # 3. paired-comparisons.csv with pre-specified families + Holm-Bonferroni adjustment + 95% CI
    comparison_specs = [
        # (family, tier, var_a, var_b)
        ("F1_main_factorial", "primary", "R9.1", "R9.0"),      # Q1: Wet vs R4.2
        ("F1_main_factorial", "primary", "R9.2", "R9.0"),      # Rain vs R4.2
        ("F1_main_factorial", "primary", "R9.3", "R9.0"),      # Wet+Rain vs R4.2
        ("F1_main_factorial", "primary", "R9.3", "R9.1"),      # Q7: Adding Streaks to Wet
        ("F1_main_factorial", "primary", "R9.3", "R9.2"),      # Q7: Adding Wet to Streaks
        ("F2_wet_controls",   "primary", "R9.1", "R9-C3"),     # Q2: Reflection vs Brightness-only
        ("F2_wet_controls",   "primary", "R9-W75", "R9-C1"),   # Q3: GeoCERA 0.75 vs CascadeRS Orig Wet
        ("F2_wet_controls",   "primary", "R9.1", "R9-C1"),     # Q3: GeoCERA 0.50 vs CascadeRS Orig Wet
        ("F2_wet_controls",   "primary", "R9.1", "R9-C2"),     # Q4: XAI Adaptive vs Uniform Matched-Budget
        ("F3_rain_controls",  "primary", "R9.2", "R9-C4"),     # Q5: Depth-aware vs Depth-free Matched
        ("F3_rain_controls",  "primary", "R9.2", "R9-C5"),     # Q6: Exposure vs Additive
        ("F3_rain_controls",  "primary", "R9-C6", "R9.3"),     # Q8: Full-frame vs K/L/R Masked
        ("F4_sensitivity",    "exploratory", "R9-W25", "R9.0"),
        ("F4_sensitivity",    "exploratory", "R9-W75", "R9.0"),
        ("F4_sensitivity",    "exploratory", "R9-W75", "R9-W25"),
        ("F4_sensitivity",    "exploratory", "R9-S50-10", "R9.0"),
        ("F4_sensitivity",    "exploratory", "R9-S50-30", "R9.0"),
        ("F4_sensitivity",    "exploratory", "R9-S50-30", "R9-S50-10"),
        ("F4_sensitivity",    "exploratory", "R9-S25-10", "R9.0"),
        ("F4_sensitivity",    "exploratory", "R9-S75-30", "R9.0"),
    ]
    paired_metrics = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_r42",
        "road_rgb_mae_vs_r42", "road_highpass_corr", "road_lap_ratio_vs_r42", "road_chroma_drift", "road_texture_retention",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi", "clip_natural_minus_artificial",
    ]
    paired_rows: list[dict[str, Any]] = []
    for sname, sids in (("All", all_ids), ("Road_editable", road_ids)):
        for m in paired_metrics:
            by_fam: dict[str, list[dict[str, Any]]] = {}
            for fam, tier, va, vb in comparison_specs:
                agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=sids)
                rec = {
                    "subset": sname, "family": fam, "comparison_tier": tier,
                    "comparison": f"{va} - {vb}", "variant": va, "baseline": vb, "metric": m,
                    "n_sources": agg["n_sources"], "n_seed_pairs_descriptive": agg["n_seed_pairs_descriptive"],
                    "delta_source_mean": agg["mean"], "delta_source_std": agg["std"],
                    "delta_source_median": agg["median"], "delta_source_min": agg["min"], "delta_source_max": agg["max"],
                    "cohens_dz": agg["cohens_dz"], "ci95_low": agg["ci95_low"], "ci95_high": agg["ci95_high"],
                    "source_wins": agg["wins"], "source_ties": agg["ties"], "source_losses": agg["losses"],
                    "source_sign_p_raw": agg["sign_p"],
                    "seed_wins_descriptive": agg["seed_wins_descriptive"],
                    "seed_ties_descriptive": agg["seed_ties_descriptive"],
                    "seed_losses_descriptive": agg["seed_losses_descriptive"],
                }
                by_fam.setdefault(fam, []).append(rec)
            # Apply Holm-Bonferroni within each (subset, metric, family)
            for fam, recs in by_fam.items():
                adj_ps = holm_bonferroni_adjust([r["source_sign_p_raw"] for r in recs])
                for r, ap in zip(recs, adj_ps, strict=True):
                    r["source_sign_p_holm"] = ap
                    paired_rows.append(r)

    _write_csv(
        report_dir / "paired-comparisons.csv",
        ["subset", "family", "comparison_tier", "comparison", "variant", "baseline", "metric",
         "n_sources", "n_seed_pairs_descriptive", "delta_source_mean", "delta_source_std",
         "delta_source_median", "delta_source_min", "delta_source_max", "cohens_dz", "ci95_low", "ci95_high",
         "source_wins", "source_ties", "source_losses", "source_sign_p_raw", "source_sign_p_holm",
         "seed_wins_descriptive", "seed_ties_descriptive", "seed_losses_descriptive"],
        paired_rows,
    )

    # 4. factorial-wet-x-streaks.csv
    f2_rows = []
    for sname, sids in (("All", all_ids), ("Road_editable", road_ids)):
        for m in paired_metrics:
            f = compute_factorial_wet_x_streaks(flat_rows, m, sids)
            if f.get("n_sources", 0) == 0:
                continue
            f2_rows.append({
                "subset": sname, "metric": m, "n_sources": f["n_sources"],
                "mean_R9_0": f["mean_R9_0"], "mean_R9_1": f["mean_R9_1"], "mean_R9_2": f["mean_R9_2"], "mean_R9_3": f["mean_R9_3"],
                "eta2_within_wet": f["eta2_within_wet"], "eta2_within_streaks": f["eta2_within_streaks"], "eta2_within_interaction": f["eta2_within_interaction"],
                "main_wet_mean": f["main_wet"]["mean"], "main_wet_dz": f["main_wet"]["cohens_dz"], "main_wet_p": f["main_wet"]["sign_p"],
                "main_streaks_mean": f["main_streaks"]["mean"], "main_streaks_dz": f["main_streaks"]["cohens_dz"], "main_streaks_p": f["main_streaks"]["sign_p"],
                "interaction_mean": f["interaction"]["mean"], "interaction_dz": f["interaction"]["cohens_dz"], "interaction_p": f["interaction"]["sign_p"],
            })
    _write_csv(
        report_dir / "factorial-wet-x-streaks.csv",
        ["subset", "metric", "n_sources", "mean_R9_0", "mean_R9_1", "mean_R9_2", "mean_R9_3",
         "eta2_within_wet", "eta2_within_streaks", "eta2_within_interaction",
         "main_wet_mean", "main_wet_dz", "main_wet_p",
         "main_streaks_mean", "main_streaks_dz", "main_streaks_p",
         "interaction_mean", "interaction_dz", "interaction_p"],
        f2_rows,
    )

    # 5. sensitivity-factorial.csv (3x3 lambda_W x rain_intensity)
    f3_rows = []
    for sname, sids in (("All", all_ids), ("Road_editable", road_ids)):
        for m in paired_metrics:
            f = compute_factorial_lambda_x_intensity(flat_rows, m, sids)
            if f.get("n_sources", 0) == 0:
                continue
            f3_rows.append({
                "subset": sname, "metric": m, "n_sources": f["n_sources"],
                "marginal_lam25": f["marginal_lam25"], "marginal_lam50": f["marginal_lam50"], "marginal_lam75": f["marginal_lam75"],
                "marginal_r10": f["marginal_r10"], "marginal_r20": f["marginal_r20"], "marginal_r30": f["marginal_r30"],
                "eta2_within_lambda": f["eta2_within_lambda"], "eta2_within_intensity": f["eta2_within_intensity"], "eta2_within_interaction": f["eta2_within_interaction"],
                "lam75_minus_lam25_mean": f["lam75_minus_lam25"]["mean"], "lam75_minus_lam25_p": f["lam75_minus_lam25"]["sign_p"],
                "r30_minus_r10_mean": f["r30_minus_r10"]["mean"], "r30_minus_r10_p": f["r30_minus_r10"]["sign_p"],
                "inter_corner_mean": f["inter_corner"]["mean"], "inter_corner_p": f["inter_corner"]["sign_p"],
            })
    _write_csv(
        report_dir / "sensitivity-factorial.csv",
        ["subset", "metric", "n_sources", "marginal_lam25", "marginal_lam50", "marginal_lam75",
         "marginal_r10", "marginal_r20", "marginal_r30",
         "eta2_within_lambda", "eta2_within_intensity", "eta2_within_interaction",
         "lam75_minus_lam25_mean", "lam75_minus_lam25_p", "r30_minus_r10_mean", "r30_minus_r10_p",
         "inter_corner_mean", "inter_corner_p"],
        f3_rows,
    )

    # 6. leave-one-out.csv
    loo_rows = []
    loo_pairs = [("R9.1", "R9.0"), ("R9.2", "R9.0"), ("R9.3", "R9.0"), ("R9.1", "R9-C3"), ("R9-W75", "R9-C1"), ("R9.1", "R9-C2"), ("R9.2", "R9-C4"), ("R9.2", "R9-C5")]
    loo_metrics = ["clip_rainy_minus_clear", "clip_wet_minus_dry_roi", "clip_natural_minus_artificial", "dino_cosine", "road_highpass_corr"]
    for va, vb in loo_pairs:
        for m in loo_metrics:
            agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=road_ids)
            for rec in compute_leave_one_source_out(agg["per_source"]):
                loo_rows.append({"subset": "Road_editable", "comparison": f"{va} - {vb}", "metric": m, **rec})
    _write_csv(
        report_dir / "leave-one-out.csv",
        ["subset", "comparison", "metric", "omitted_sample_id", "source_delta", "share_of_total_delta", "full_mean", "loo_mean", "loo_median", "mean_shift_when_omitted"],
        loo_rows,
    )

    # 7. xai-permission-diagnostics.csv (per slot K/L/R/M_W, q_W, alpha_W, C1/C2/C3 budgets, depth verification)
    xai_rows = []
    for s in all_slots:
        xai_rows.append({
            "sample_id": s["sample_id"], "source_id": s["source_id"], "group": s["group"],
            "has_road_inpaint": s["has_road_inpaint"],
            "K_frac": s["areas"]["K_frac"], "L_frac": s["areas"]["L_frac"],
            "R_frac": s["areas"]["R_frac"], "R_sky_frac": s["areas"]["R_sky_frac"],
            "M_road_full_frac": s["areas"]["M_road_full_frac"], "M_W_frac": s["areas"]["M_W_frac"], "M_W_pixels": s["areas"]["M_W_pixels"],
            "brightness_r42": s["brightness_r42"],
            "depth_near_is_high": s["depth_direction"]["near_is_high_verified"],
            "depth_road_mean": s["depth_direction"]["road_depth_mean"],
            "depth_sky_mean": s["depth_direction"]["sky_depth_mean"],
            "q_w_mean": s["xai_road_q_w"]["mean"], "q_w_std": s["xai_road_q_w"]["std"],
            "q_w_min": s["xai_road_q_w"]["min"], "q_w_max": s["xai_road_q_w"]["max"],
            "r91_alpha_mean": s["r91_alpha_w"]["mean"], "r91_alpha_sum": s["r91_alpha_w"]["sum"],
            "c2_matched_lambda_u": s["c2_diag"].get("matched_lambda_u"),
            "c2_alpha_residual": s["c2_diag"].get("alpha_sum_residual"),
            "c3_matched_gain": s["c3_diag"].get("matched_scalar_gain"),
            "c3_luma_residual": s["c3_diag"].get("luma_delta_residual"),
            "c1_gate_zero_frac": s["c1_diag"].get("cascaders_gate_zero_frac_mw"),
        })
    _write_csv(
        report_dir / "xai-permission-diagnostics.csv",
        ["sample_id", "source_id", "group", "has_road_inpaint", "K_frac", "L_frac", "R_frac", "R_sky_frac",
         "M_road_full_frac", "M_W_frac", "M_W_pixels", "brightness_r42",
         "depth_near_is_high", "depth_road_mean", "depth_sky_mean",
         "q_w_mean", "q_w_std", "q_w_min", "q_w_max", "r91_alpha_mean", "r91_alpha_sum",
         "c2_matched_lambda_u", "c2_alpha_residual", "c3_matched_gain", "c3_luma_residual", "c1_gate_zero_frac"],
        xai_rows,
    )

    # 8. configuration.csv, reproducibility.csv, cache-accounting.csv
    cfg_rows = [
        {"variant": v, **r9_cfg["variants"][v]}
        for v in R9_ALL_VARIANTS
    ]
    _write_csv(
        report_dir / "configuration.csv",
        ["variant", "group", "label", "wet_mode", "lambda_w", "rain_mode", "intensity", "deterministic", "candidate_eligible"],
        cfg_rows,
    )

    repro_rows = []
    for s in all_slots:
        for rep in (0, 1, 2):
            rs = [r for r in s["runs"] if int(r["replicate"]) == rep]
            r90 = [r for r in rs if r["variant"] == "R9.0"][0]
            non_c6 = [r for r in rs if r["variant"] != "R9-C6"]
            c6 = [r for r in rs if r["variant"] == "R9-C6"][0]
            repro_rows.append({
                "sample_id": s["sample_id"], "source_id": s["source_id"], "replicate": rep,
                "rain_seed": rs[0]["rain_seed"],
                "shared_rain_state_sha256": rs[0]["rain_state_sha256"],
                "all_20_variants_same_rain_state": len({r["rain_state_sha256"] for r in rs}) == 1,
                "r90_bit_exact_with_r42": r90["r90_parity_bit_exact"],
                "depth_near_is_high": s["depth_direction"]["near_is_high_verified"],
                "unique_hashes_in_replicate": len({r["output_pixel_hash"] for r in rs}),
                "max_keep_error_non_c6": max(int(r["keep_pixel_error"]) for r in non_c6),
                "c6_keep_error_diagnostic": int(c6["keep_pixel_error"]),
                "max_ui_error_all": max(int(r["ui_pixel_error"]) for r in rs),
                "max_outside_error_all": max(int(r["outside_allowed_error"]) for r in rs),
            })
    _write_csv(
        report_dir / "reproducibility.csv",
        ["sample_id", "source_id", "replicate", "rain_seed", "shared_rain_state_sha256",
         "all_20_variants_same_rain_state", "r90_bit_exact_with_r42", "depth_near_is_high",
         "unique_hashes_in_replicate", "max_keep_error_non_c6", "c6_keep_error_diagnostic",
         "max_ui_error_all", "max_outside_error_all"],
        repro_rows,
    )

    cache_rows = []
    for sf in sorted(report_dir.glob("run-stats-*.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        cache_rows.append({**d, "slots": ",".join(d["slots"])})
    if cache_rows:
        _write_csv(
            report_dir / "cache-accounting.csv",
            ["job_id", "slots", "new_diffusion_runs", "new_segmentation_runs", "new_depth_runs",
             "r42_lossless_png_cache_hits", "total_logical_outputs", "cpu_render_new", "cpu_det_reuse_hits",
             "cpu_render_seconds", "unique_gpu_images_scored", "metric_dedup_hits",
             "gpu_metrics_seconds", "gpu_peak_vram_bytes"],
            cache_rows,
        )

    if not getattr(args, "skip_plots", False):
        _generate_plots_r9(all_slots, flat_rows, report_dir)

    visual_reviews: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                visual_reviews[row["sample_id"]] = row.get("summary_observation", "")
    _write_interactive_gallery_r9(all_slots, r9_cfg, visual_reviews, report_dir / "index.html")
    print(f"[publish] Generated Round 9 CSVs, 5 figures, and index.html in {report_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 9 gallery exporter & publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r9-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r9-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)
    p_pub.add_argument("--skip-plots", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
