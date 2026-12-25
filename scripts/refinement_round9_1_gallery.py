"""Round 9.1 gallery exporter (UIT) and local scientific publisher (CSVs, plots, HTML).

Subcommands:
  - export  : Runs on UIT; exports deduplicated native 1536x662 JPEGs, 16 diagnostic maps
              (Original X, Exposure T, K/L/R + white Keep holes, Reflection R_b, Strength S,
              XAI q_W, Local Support C(p), Inward Feather f_W, Gain Old R9.1, Gain R9.1-1,
              Gain R9.1-2, Depth Norm, Rain Opacity S0/S1/S2/S3), 10 24-panel full boards,
              10 16-crop 1:1 native pixel highlights, all-slot-results.json, and export.tar.gz.
  - publish : Runs locally; writes all Round 9.1 CSVs (per-slot-per-seed, C2 permutations,
              source-aggregated summary, Holm-Bonferroni paired comparisons across F1-F6,
              LOO, B08/B09 DINO influence, Section 2 Round 9 audit, Section 7 indoor
              eligibility, XAI/support diagnostics, configuration, reproducibility, cache
              accounting), 5 publication PNG figures, and interactive index.html.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.experimental.round9 import (
    aggregate_per_source_paired,
    compute_leave_one_source_out,
    holm_bonferroni_adjust,
)
from geocera.experimental.round9_1 import (
    R91_ALL_VARIANTS,
    compute_b08_b09_dino_influence,
    load_round91_config,
)

R91_VARIANT_LABELS: dict[str, str] = {
    "R9.1-0": "R4.2 Baseline (Reuse R9.0)",
    "R9.1-1": "Bounded Wet Only (λ=0.50)",
    "R9.1-2": "Bounded Wet + Mask Support C(p) (λ=0.50)",
    "R9.1-3": "Soft Rain Streaks Only (S1: 0.5× Opacity, r=20)",
    "R9.1-4": "Thin Rain Streaks Only (S2: 1px All Layers, r=20)",
    "R9.1-5": "Thin Matched Streaks Only (S3: 1px Matched to S0)",
    "R9.1-6": "Bounded Wet + Support + S1 Soft Streaks",
    "R9.1-7": "Bounded Wet + Support + S2 Thin Streaks",
    "R9.1-8": "Bounded Wet + Support + S3 Thin Matched Streaks",
    "R91-BW25": "Sensitivity: Bounded Wet (λ=0.25)",
    "R91-BW75": "Sensitivity: Bounded Wet (λ=0.75)",
    "R91-BWS25": "Sensitivity: Bounded Wet + Support (λ=0.25)",
    "R91-BWS75": "Sensitivity: Bounded Wet + Support (λ=0.75)",
    "R91-CascRS-Corr": "Audit: CascadeRS Faithful (BGR2GRAY on RGB, λ=0.75)",
    "R91-C1": "Control C1: Global Uniform XAI (1 Global λ across n=9)",
    "R91-C2": "Control C2: Shuffled XAI Evidence (8 Cyclic Shifts Agg)",
    "R91-C3": "Control C3: Brightness-Only Matched to R9.1-2",
    "R91-C4": "Diagnostic C4: Full-Frame Matched-Opacity S0 (Violates Keep)",
    "R91-C5": "Control C5: Bounded Wet No-Support (Slot Alpha-Matched to R9.1-2)",
    "R9.1": "Ref R9.1: Round 9 Unbounded Wet (λ=0.50)",
    "R9.2": "Ref R9.2: Round 9 Original Streaks (S0, r=20)",
    "R9.3": "Ref R9.3: Round 9 Unbounded Wet + Original Streaks",
    "R9-C1": "Ref R9-C1: Round 9 CascadeRS RGB-Grayscale Wet (λ=0.75)",
    "R9-W75": "Ref R9-W75: Round 9 Unbounded Wet (λ=0.75)",
    "R9-C6": "Ref R9-C6: Round 9 Full-Frame Unscaled Diagnostic",
}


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


def _colormap_diverging_gain(gain: np.ndarray, lo: float = 0.50, hi: float = 1.50, mask: np.ndarray | None = None) -> np.ndarray:
    """Map gain around 1.0: <1 cool blue, 1.0 dark neutral, >1 warm amber/red (>hi bright magenta/white)."""
    g = gain.astype(np.float32)
    t = np.clip((g - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # 0 -> blue (40,110,240), 0.5 -> neutral (45,52,65), 1.0 -> orange-red (245,95,40)
    low_w = np.clip(1.0 - 2.0 * t, 0.0, 1.0)
    high_w = np.clip(2.0 * t - 1.0, 0.0, 1.0)
    mid_w = 1.0 - low_w - high_w
    rgb = (
        low_w[..., None] * np.array([40.0, 115.0, 245.0])
        + mid_w[..., None] * np.array([48.0, 56.0, 70.0])
        + high_w[..., None] * np.array([245.0, 95.0, 35.0])
    )
    over = g > (hi + 0.25)
    if np.any(over):
        rgb[over] = np.array([255.0, 235.0, 250.0])
    out = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    if mask is not None:
        out = np.where(mask[..., None], out, np.array([18, 22, 30], dtype=np.uint8))
    return out


def _render_overlay(orig: np.ndarray, overlay: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    return np.clip(orig.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def _render_scalar_heatmap(field: np.ndarray, vmax: float, mask: np.ndarray | None = None) -> np.ndarray:
    norm = np.clip(field.astype(np.float32) / max(vmax, 1e-6), 0.0, 1.0)
    cm = _colormap_turbo_like(norm)
    if mask is not None:
        cm = np.where(mask[..., None], cm, np.array([18, 22, 30], dtype=np.uint8))
    return cm


def _annotate_tile(arr: np.ndarray, title: str, subtitle: str, size: tuple[int, int]) -> Image.Image:
    u8 = arr.astype(np.uint8)
    if u8.shape[1] == size[0] and u8.shape[0] == size[1]:
        im = Image.fromarray(u8)  # Exact 1:1 native pixel preservation!
    else:
        im = Image.fromarray(u8).resize(size, Image.Resampling.LANCZOS)
    bar_h = 34
    canvas = Image.new("RGB", (size[0], size[1] + bar_h), (16, 20, 28))
    canvas.paste(im, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 3), title, fill=(240, 246, 255), font=_font(13))
    draw.text((6, 18), subtitle, fill=(165, 195, 225), font=_font(11))
    return canvas


def _pick_1to1_crop_box(
    keep_holes: np.ndarray,
    m_w: np.ndarray,
    m_road_full: np.ndarray,
    m_s: np.ndarray,
    h: int,
    w: int,
    cw: int = 384,
    ch: int = 220,
) -> tuple[int, int, int, int]:
    """Deterministic 1:1 native crop focusing on Keep holes inside M_W when present,
    else M_W road surface, else leaked M_S inpaint region (e.g. B03 indoor)."""
    if keep_holes.any() and m_w.any():
        hy, hx = np.nonzero(keep_holes)
        cy, cx = int(np.median(hy)), int(np.median(hx))
    elif m_w.any():
        ys, xs = np.nonzero(m_w)
        cy, cx = int(np.percentile(ys, 48)), int(np.median(xs))
    elif m_road_full.any():
        ys, xs = np.nonzero(m_road_full)
        cy, cx = int(np.median(ys)), int(np.median(xs))
    elif m_s.any():
        ys, xs = np.nonzero(m_s)
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = int(h * 0.55), w // 2
    y0 = max(0, min(h - ch, cy - ch // 2))
    x0 = max(0, min(w - cw, cx - cw // 2))
    return (y0, y0 + ch, x0, x0 + cw)


def _build_slot_board(meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """24-panel (6x4) comparison board covering Original X, T, K/L/R+Holes, Support C(p),
    Gain R9.1-2, R9.1-0..R9.1-6, sensitivity BW/BWS, CascadeRS old vs fixed, controls C1/C2/C3/C5,
    and Round 9 references."""
    sid = meta["sample_id"]
    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    ref_t = np.asarray(Image.open(slot_dir / "T.png").convert("RGB"))
    perm = _render_overlay(orig, np.asarray(Image.open(slot_dir / "permissions.png").convert("RGB")), 0.52)
    m_w = np.load(slot_dir / "m_w.npy")
    supp_vis = _render_scalar_heatmap(np.load(slot_dir / "support_c.npy"), 1.0, mask=m_w)
    gain_b2_vis = _colormap_diverging_gain(np.load(slot_dir / "gain_r91_2.npy"), 0.50, 1.50, mask=m_w)

    run_by_vs = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}

    def _img(v: str, rep: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        r = run_by_vs[(v, rep)]
        arr = np.asarray(Image.open(Path(r["output_png"])).convert("RGB"))
        return arr, r

    def _sub(r: dict[str, Any]) -> str:
        dn = r.get("dino_cosine", 0.0)
        nr = r.get("clip_nat_rain_minus_art_rain", 0.0)
        wd = r.get("clip_wet_minus_dry_roi")
        wd_s = f" WR:{wd:+.3f}" if wd is not None else ""
        return f"D:{dn:.4f} NR:{nr:+.3f}{wd_s}"

    sc_mean = meta["support_c_stats"]["mean"]
    sc_str = f"mean C={sc_mean:.3f}" if sc_mean is not None else "M_W=0"
    fw_mean = meta["feather_audit"].get("fw_mean_on_mw")
    fw_str = f"f_W={fw_mean:.3f}" if fw_mean is not None else "f_W=NA"
    holes_n = meta["hole_info"]["small_hole_count"]

    panels: list[tuple[np.ndarray, str, str]] = [
        (orig, f"{sid} Original X", f"{meta['source_id'].split('/')[0]} ({meta['group']})"),
        (ref_t, "Exposure T (g=0.68)", f"M_W={meta['areas']['M_W_frac']*100:.1f}% M_R={meta['areas']['R_frac']*100:.1f}%"),
        (perm, "K/L/R + Holes (White)", f"Holes={holes_n} ({meta['hole_info']['small_hole_pixels']} px)"),
        (supp_vis, "Mask Support C(p)", f"{sc_str} | {fw_str}"),
        (gain_b2_vis, "Gain g_support (R9.1-2)", "Blue<1 Neutral=1 Amber>1 [0.5,1.5]"),
    ]

    ordered_specs = [
        ("R9.1-0", 0, "R9.1-0 Baseline R4.2"),
        ("R9.1", 0, "Ref R9.1 Old Unbounded"),
        ("R9.1-1", 0, "R9.1-1 Bounded Wet (0.50)"),
        ("R9.1-2", 0, "R9.1-2 Bounded+Supp (0.50)"),
        ("R91-BW25", 0, "R91-BW25 Bounded (0.25)"),
        ("R91-BW75", 0, "R91-BW75 Bounded (0.75)"),
        ("R91-BWS25", 0, "R91-BWS25 Bnd+Supp (0.25)"),
        ("R91-BWS75", 0, "R91-BWS75 Bnd+Supp (0.75)"),
        ("R9-C1", 0, "Ref R9-C1 CascRS (RGB)"),
        ("R91-CascRS-Corr", 0, "CascRS Faithful (BGR2GRAY)"),
        ("R91-C1", 0, "C1: Global Uniform XAI"),
        ("R91-C2", 0, "C2: Shuffled XAI (Shift1)"),
        ("R91-C3", 0, "C3: Brightness-only"),
        ("R91-C5", 0, "C5: No-Support Matched"),
        ("R9.2", 0, "Ref R9.2 S0 Streaks (s0)"),
        ("R9.1-3", 0, "R9.1-3 S1 Soft 0.5x (s0)"),
        ("R9.1-4", 0, "R9.1-4 S2 Thin 1px (s0)"),
        ("R9.1-5", 0, "R9.1-5 S3 Thin Match (s0)"),
        ("R9.1-6", 0, "R9.1-6 Wet+Supp + S1 (s0)"),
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
    elig = meta.get("indoor_eligibility", {})
    oi_m = elig.get("orig_outdoor_minus_indoor", 0.0)
    draw.text(
        (12, 10),
        f"Round 9.1 Full Board — {sid} ({meta['source_id']}) | M_W={meta['areas']['M_W_frac']*100:.1f}% | "
        f"Holes={holes_n} | CLIP Out−In={oi_m:+.3f} ({'OUTDOOR' if oi_m > 0 else 'INDOOR'})",
        fill=(245, 248, 255),
        font=_font(17),
    )
    for idx, (arr, title, sub) in enumerate(panels):
        rr, cc = divmod(idx, cols)
        tile = _annotate_tile(arr, title, sub, (tw, th))
        board.paste(tile, (pad + cc * (tw + pad), header_h + pad + rr * (th + 34 + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=90)


def _build_slot_highlight(meta: dict[str, Any], slot_dir: Path, out_path: Path) -> None:
    """High-res 1:1 native pixel highlight:
    Top row: 4 full-frame context tiles with yellow crop rectangle.
    Rows 2-5: 16 exact 1:1 native pixel crops (384x220, unscaled) comparing X, R4.2, old R9.1,
    R9.1-1, R9.1-2, C5, C3, CascRS-Corr, C1, R9.2, S1, S2, S3, R9.1-6, R9.1-7, R91-C4."""
    sid = meta["sample_id"]
    orig = np.asarray(Image.open(slot_dir / "original.png").convert("RGB"))
    m_w = np.load(slot_dir / "m_w.npy")
    m_road = np.load(slot_dir / "m_road_full.npy")
    keep_holes = np.load(slot_dir / "keep_holes.npy")
    rain_s0 = np.load(slot_dir / "rain_s0.npy")
    m_s_approx = rain_s0 > 0
    h, w = orig.shape[:2]
    cw, ch = 384, 220
    y0, y1, x0, x1 = _pick_1to1_crop_box(keep_holes, m_w, m_road, m_s_approx, h, w, cw=cw, ch=ch)

    run_by_vs = {(r["variant"], int(r["replicate"])): r for r in meta["runs"]}

    def _get(v: str, rep: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        r = run_by_vs[(v, rep)]
        return np.asarray(Image.open(Path(r["output_png"])).convert("RGB")), r

    r0, m0 = _get("R9.1-0", 0)
    r2, m2 = _get("R9.1-2", 0)
    r6, m6 = _get("R9.1-6", 0)

    top_panels = []
    for arr, title, sub in (
        (orig, f"{sid} Original X (Full)", f"{meta['source_id']}"),
        (r0, "R9.1-0 (R4.2 Baseline)", f"DINO={m0['dino_cosine']:.4f} NR={m0['clip_nat_rain_minus_art_rain']:+.3f}"),
        (r2, "R9.1-2 Bounded+Support Wet", f"DINO={m2['dino_cosine']:.4f} g_max={m2['wet_gain_max'] or 1.0:.2f}"),
        (r6, "R9.1-6 Wet+Supp + S1 Soft", f"DINO={m6['dino_cosine']:.4f} NR={m6['clip_nat_rain_minus_art_rain']:+.3f}"),
    ):
        im = Image.fromarray(arr.astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([x0, y0, x1, y1], outline=(255, 220, 40), width=4)
        top_panels.append(_annotate_tile(np.asarray(im), title, sub, (384, 166)))

    crop_tiles = [
        _annotate_tile(orig[y0:y1, x0:x1], "1:1 Original X", f"Crop [{x0}:{x1}, {y0}:{y1}]", (cw, ch))
    ]
    crop_specs = [
        ("R9.1-0", 0, "1:1 R9.1-0 (R4.2 Base)"),
        ("R9.1", 0, "1:1 Ref R9.1 (Old Unbnd)"),
        ("R9.1-1", 0, "1:1 R9.1-1 Bounded (0.50)"),
        ("R9.1-2", 0, "1:1 R9.1-2 Bnd+Support"),
        ("R91-C5", 0, "1:1 C5 No-Supp Matched"),
        ("R91-C3", 0, "1:1 C3 Brightness-only"),
        ("R91-CascRS-Corr", 0, "1:1 CascRS BGR2GRAY Fix"),
        ("R91-C1", 0, "1:1 C1 Global Unif XAI"),
        ("R9.2", 0, "1:1 Ref R9.2 (S0 Orig)"),
        ("R9.1-3", 0, "1:1 R9.1-3 (S1 Soft 0.5x)"),
        ("R9.1-4", 0, "1:1 R9.1-4 (S2 Thin 1px)"),
        ("R9.1-5", 0, "1:1 R9.1-5 (S3 Thin Match)"),
        ("R9.1-6", 0, "1:1 R9.1-6 (Wet+Supp+S1)"),
        ("R9.1-7", 0, "1:1 R9.1-7 (Wet+Supp+S2)"),
        ("R91-C4", 0, "1:1 C4 Full-Frame Match"),
    ]
    for v, rep, lbl in crop_specs:
        arr, r = _get(v, rep)
        crop = arr[y0:y1, x0:x1]
        gm = r.get("wet_gain_max")
        hd = r.get("hole_induced_luma_diff")
        extra_s = f" gmax:{gm:.2f}" if gm is not None else ""
        if hd is not None:
            extra_s += f" hΔ:{hd:.4f}"
        sub = f"D:{r['dino_cosine']:.4f} NR:{r['clip_nat_rain_minus_art_rain']:+.3f}{extra_s}"
        crop_tiles.append(_annotate_tile(crop, lbl, sub, (cw, ch)))

    pad = 8
    header_h = 40
    bw = 4 * cw + 5 * pad
    bh = header_h + (166 + 34 + pad) + 4 * (ch + 34 + pad) + pad
    canvas = Image.new("RGB", (bw, bh), (10, 13, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        f"Round 9.1 1:1 Native Pixel Highlight — {sid} ({meta['source_id']}) | Crop [{x0}:{x1}, {y0}:{y1}] | "
        f"M_W={meta['areas']['M_W_frac']*100:.1f}% | KeepHoles={meta['hole_info']['small_hole_count']}",
        fill=(245, 248, 255),
        font=_font(16),
    )
    y_cur = header_h + pad
    for i, t in enumerate(top_panels):
        canvas.paste(t, (pad + i * (cw + pad), y_cur))
    y_cur += 166 + 34 + pad
    for idx, t in enumerate(crop_tiles):
        rr, cc = divmod(idx, 4)
        canvas.paste(t, (pad + cc * (cw + pad), y_cur + rr * (ch + 34 + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)


def cmd_export(args: argparse.Namespace) -> None:
    cfg = load_round91_config(args.r91_config)
    run_root = args.run_root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    for fname in (
        "token-check.json",
        "protocol-manifest.json",
        "seed-manifest.json",
        "smoke-verification.json",
        "round9-scientific-audit.json",
        "global-controls-and-indoor.json",
    ):
        src = run_root / fname
        if src.exists():
            (out / fname).write_bytes(src.read_bytes())
    for sf in sorted(run_root.glob("run-stats-*.json")):
        (out / sf.name).write_bytes(sf.read_bytes())

    all_slots: list[dict[str, Any]] = []
    for sid in cfg["slots"]:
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
        support_c = np.load(slot_dir / "support_c.npy")
        f_w = np.load(slot_dir / "f_w.npy")
        gain_old = np.load(slot_dir / "gain_r9_old.npy")
        gain_b1 = np.load(slot_dir / "gain_r91_1.npy")
        gain_b2 = np.load(slot_dir / "gain_r91_2.npy")
        depth_n = np.load(slot_dir / "depth_norm.npy")
        rain_s0 = np.load(slot_dir / "rain_s0.npy")
        rain_s1 = np.load(slot_dir / "rain_s1.npy")
        rain_s2 = np.load(slot_dir / "rain_s2.npy")
        rain_s3 = np.load(slot_dir / "rain_s3.npy")
        m_w = np.load(slot_dir / "m_w.npy")

        _save_jpeg(orig, nat_dir / "original.jpg", quality=92)
        _save_jpeg(ref_t, nat_dir / "T.jpg", quality=92)
        _save_jpeg(_render_overlay(orig, perm_raw, 0.52), nat_dir / "permissions.jpg", quality=88)
        _save_jpeg(refl_rb, nat_dir / "reflection.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(strength, 0.80), nat_dir / "strength.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(q_w, 1.0, mask=m_w), nat_dir / "q_w.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(support_c, 1.0, mask=m_w), nat_dir / "support_c.jpg", quality=88)
        _save_jpeg(_render_scalar_heatmap(f_w, 1.0, mask=m_w), nat_dir / "f_w.jpg", quality=88)
        _save_jpeg(_colormap_diverging_gain(gain_old, 0.50, 1.50, mask=m_w), nat_dir / "gain_old.jpg", quality=88)
        _save_jpeg(_colormap_diverging_gain(gain_b1, 0.50, 1.50, mask=m_w), nat_dir / "gain_b1.jpg", quality=88)
        _save_jpeg(_colormap_diverging_gain(gain_b2, 0.50, 1.50, mask=m_w), nat_dir / "gain_b2.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(depth_n), nat_dir / "depth.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(np.clip(rain_s0 * 3.0, 0.0, 1.0)), nat_dir / "rain_s0.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(np.clip(rain_s1 * 3.0, 0.0, 1.0)), nat_dir / "rain_s1.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(np.clip(rain_s2 * 3.0, 0.0, 1.0)), nat_dir / "rain_s2.jpg", quality=88)
        _save_jpeg(_colormap_turbo_like(np.clip(rain_s3 * 3.0, 0.0, 1.0)), nat_dir / "rain_s3.jpg", quality=88)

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
        for p in meta.get("c2_permutation_runs", []):
            p.pop("output_png", None)
        all_slots.append(meta)
        print(f"[export] {sid}: {len(saved_by_hash)} unique native JPEGs + 16 diag maps + board + highlight", flush=True)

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


def _generate_plots_r91(all_slots: list[dict[str, Any]], flat_rows: list[dict[str, Any]], report_dir: Path) -> None:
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

    # 1. Experiment A Sensitivity Heatmaps (2x3: Bounded vs Bounded+Support across lambda=0.25, 0.50, 0.75)
    grid_a = [
        ["R91-BW25", "R9.1-1", "R91-BW75"],
        ["R91-BWS25", "R9.1-2", "R91-BWS75"],
    ]
    hm_specs = [
        ("wet_gain_max", "Max Reflection Gain ↓ (≤1+λ)", "YlOrRd", ".3f"),
        ("hole_induced_luma_diff", "Polka-Dot Hole Luma Diff ↓", "magma_r", ".4f"),
        ("hole_grad_delta_vs_r42", "Hole Boundary Grad Δ vs R4.2 ↓", "inferno_r", ".4f"),
        ("road_hp_corr_boundary", "Boundary Ring HP Corr ↑", "viridis", ".4f"),
        ("clip_wet_minus_dry_roi", "StreetCLIP Wet−Dry ROI ↑", "PuBuGn", ".4f"),
        ("dino_cosine", "DINOv3 Cosine ↑", "cividis", ".4f"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8))
    for ax, (m, title, cmap, fmt_s) in zip(axes.flat, hm_specs):
        mat = np.zeros((2, 3), dtype=np.float64)
        for r_i in range(2):
            for c_i in range(3):
                mat[r_i, c_i] = _src_mean(grid_a[r_i][c_i], m, road_ids)
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["λ_W = 0.25", "λ_W = 0.50 (Main)", "λ_W = 0.75"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Bounded\n(No Support)", "Bounded +\nSupport C(p)"], fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
        for r_i in range(2):
            for c_i in range(3):
                val = mat[r_i, c_i]
                norm = (val - vmin) / max(vmax - vmin, 1e-12)
                rgba = im.cmap(norm)
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                color = "black" if lum > 0.52 else "white"
                ax.text(c_i, r_i, format(val, fmt_s), ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Round 9.1 Experiment A: Bounded Reflection × Mask Support Sensitivity (Road-Editable n=9)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "wet_bounded_support_sensitivity.png", dpi=150)
    plt.close(fig)

    # 2. Gain Explosion & Polka-Dot Hole Ablation across Slots (R9.1 Old vs R9.1-1 vs R9.1-2 vs C5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2))
    x_pos = np.arange(len(road_ids))
    w_bar = 0.25
    for idx_v, (v, lbl, col) in enumerate((
        ("R9.1", "Ref R9.1 (Unbounded)", "#dc2626"),
        ("R9.1-1", "R9.1-1 (Bounded 0.50)", "#2563eb"),
        ("R9.1-2", "R9.1-2 (Bounded+Supp)", "#059669"),
    )):
        g_maxs = [_src_mean(v, "wet_gain_max", [sid]) for sid in road_ids]
        ax1.bar(x_pos + (idx_v - 1) * w_bar, g_maxs, width=w_bar, label=lbl, color=col)
    ax1.axhline(1.50, color="#0f172a", linestyle="--", linewidth=1.3, label="Theoretical Bound 1+λ = 1.50")
    ax1.set_yscale("log")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(road_ids)
    ax1.set_ylabel("Max Linear Luminance Gain (log scale) ↓")
    ax1.set_title("Per-Slot Gain Explosion: Old R9.1 vs Bounded R9.1-1 / R9.1-2", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    hole_slots = [s["sample_id"] for s in all_slots if s["has_road_inpaint"] and s["hole_info"]["small_hole_count"] > 0]
    xh = np.arange(len(hole_slots))
    wb2 = 0.20
    for idx_v, (v, lbl, col) in enumerate((
        ("R9.1", "Ref R9.1 (Old)", "#dc2626"),
        ("R9.1-1", "R9.1-1 (Bounded)", "#2563eb"),
        ("R91-C5", "C5 (No-Supp Matched)", "#d97706"),
        ("R9.1-2", "R9.1-2 (Bounded+Supp)", "#059669"),
    )):
        h_vals = [_src_mean(v, "hole_induced_luma_diff", [sid]) for sid in hole_slots]
        ax2.bar(xh + (idx_v - 1.5) * wb2, h_vals, width=wb2, label=lbl, color=col)
    ax2.set_xticks(xh)
    ax2.set_xticklabels(hole_slots)
    ax2.set_ylabel("Induced Keep-Hole Luminance Contrast |Δc vs R4.2| ↓")
    ax2.set_title("Polka-Dot Contrast Around Small Keep Holes (R9.1-2 vs Matched C5)", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "gain_and_polkadot_ablation.png", dpi=150)
    plt.close(fig)

    # 3. Experiment B & Q8: Rain Streak Profile Comparison & 3 Naturalness Ensembles (All n=10)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    streak_vs = ["R9.1-0", "R9.2", "R9.1-3", "R9.1-4", "R9.1-5", "R9.1-6", "R91-C4"]
    streak_lbls = ["R4.2\n(Base)", "R9.2\n(S0 Orig)", "R9.1-3\n(S1 0.5×)", "R9.1-4\n(S2 1px)", "R9.1-5\n(S3 Match)", "R9.1-6\n(Wet+S1)", "C4 Diag\n(Full Match)"]
    cols_s = ["#64748b", "#dc2626", "#059669", "#2563eb", "#7c3aed", "#0d9488", "#ea580c"]

    for ax, (m, title) in zip(axes, (
        ("clip_natural_minus_artificial", "Old R9 Metric: Nat−ArtFilter ↑\n(Mentions 'white rain lines')"),
        ("clip_nat_rain_minus_art_rain", "New Balanced 1: NatRain−ArtRain ↑\n(Weather-Matched Both Sides)"),
        ("clip_nat_generic_minus_syn_generic", "New Balanced 2: NatGen−SynGen ↑\n(Weather-Agnostic Both Sides)"),
    )):
        vals = [_src_mean(v, m, all_ids) for v in streak_vs]
        ax.bar(np.arange(len(streak_vs)), vals, color=cols_s)
        ylo, yhi = min(vals), max(vals)
        pad_y = max(0.008, 0.18 * (yhi - ylo))
        ax.set_ylim(ylo - pad_y, yhi + pad_y)
        for idx_b, val in enumerate(vals):
            va = "bottom" if val >= 0 else "top"
            off = 0.025 * (yhi - ylo + 1e-4) * (1.0 if val >= 0 else -1.0)
            ax.text(idx_b, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=8, fontweight="bold")
        ax.axhline(_src_mean("R9.1-0", m, all_ids), color="#334155", linestyle="--", linewidth=1.0)
        ax.set_xticks(np.arange(len(streak_vs)))
        ax.set_xticklabels(streak_lbls, fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Round 9.1 Experiment B & Naturalness Metric Audit (All Sources n=10, 3-seed avg)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(fig_dir / "rain_streaks_and_naturalness_audit.png", dpi=150)
    plt.close(fig)

    # 4. Pareto Trade-off: Weather Fidelity & Balanced Naturalness vs DINOv3 Preservation (Road-editable n=9)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    group_colors = {"main": "#2563eb", "sensitivity": "#059669", "control": "#d97706", "audit": "#9333ea", "diagnostic": "#dc2626", "r9_ref": "#64748b"}
    group_markers = {"main": "o", "sensitivity": "s", "control": "^", "audit": "P", "diagnostic": "X", "r9_ref": "d"}
    vgroup_map = {r["variant"]: r["variant_group"] for r in flat_rows}

    for v in R91_ALL_VARIANTS:
        g = vgroup_map[v]
        x1 = _src_mean(v, "clip_rainy_minus_clear", road_ids)
        y1 = _src_mean(v, "dino_cosine", road_ids)
        ax1.scatter(x1, y1, s=72, color=group_colors[g], marker=group_markers[g], edgecolor="black", linewidth=0.6)
        ax1.annotate(v, (x1, y1), xytext=(4, 3), textcoords="offset points", fontsize=7.3)

        x2 = _src_mean(v, "clip_nat_rain_minus_art_rain", road_ids)
        y2 = _src_mean(v, "dino_cosine", road_ids)
        ax2.scatter(x2, y2, s=72, color=group_colors[g], marker=group_markers[g], edgecolor="black", linewidth=0.6)
        ax2.annotate(v, (x2, y2), xytext=(4, 3), textcoords="offset points", fontsize=7.3)

    ax1.set_xlabel("StreetCLIP Rainy−Clear ↑")
    ax1.set_ylabel("DINOv3 Cosine Similarity ↑")
    ax1.set_title("Rain Fidelity vs Geographic Preservation (n=9)", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("Balanced Naturalness: NatRain−ArtRain ↑")
    ax2.set_ylabel("DINOv3 Cosine Similarity ↑")
    ax2.set_title("Weather-Matched Naturalness vs Geographic Preservation (n=9)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_fidelity_naturalness_dino.png", dpi=150)
    plt.close(fig)

    # 5. Section 7 Indoor Eligibility Diagnostic + Inter-Source XAI Controls (C1/C2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.0))
    oi_margins = [float(s["indoor_eligibility"]["orig_outdoor_minus_indoor"]) for s in all_slots]
    bar_cols = ["#dc2626" if m <= 0 else "#059669" for m in oi_margins]
    ax1.bar(np.arange(len(all_ids)), oi_margins, color=bar_cols)
    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.3, label="Zero-Margin Decision Boundary (0.0)")
    ylo, yhi = min(oi_margins), max(oi_margins)
    ax1.set_ylim(min(-0.05, ylo - 0.03), yhi + 0.035)
    for i, val in enumerate(oi_margins):
        va = "bottom" if val >= 0 else "top"
        off = 0.004 if val >= 0 else -0.004
        ax1.text(i, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=8, fontweight="bold")
    ax1.set_xticks(np.arange(len(all_ids)))
    ax1.set_xticklabels([f"{s['sample_id']}\n({'Indoor' if s['sample_id']=='B03' else 'Outdoor'})" for s in all_slots], fontsize=8)
    ax1.set_ylabel("StreetCLIP Outdoor − Indoor Margin")
    ax1.set_title("Section 7: Zero-Margin Outdoor vs Indoor Diagnostic (10/10)", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    xai_vs = ["R9.1-2", "R91-C1", "R91-C2", "R91-C3", "R91-C5", "R91-CascRS-Corr", "R9-C1"]
    xai_lbls = ["R9.1-2\n(XAI+Supp)", "C1\n(Global Unif)", "C2\n(8-Shift Shuf)", "C3\n(Bright-Only)", "C5\n(No-Supp Match)", "CascRS-Corr\n(BGR2GRAY)", "Old R9-C1\n(RGB)"]
    d_deltas = [_src_mean(v, "dino_cosine", road_ids) - _src_mean("R9.1-0", "dino_cosine", road_ids) for v in xai_vs]
    ax2.bar(np.arange(len(xai_vs)), d_deltas, color=["#059669", "#2563eb", "#7c3aed", "#ca8a04", "#d97706", "#9333ea", "#64748b"])
    dlo, dhi = min(d_deltas), max(0.0, max(d_deltas))
    pad_d = max(0.0008, 0.22 * (dhi - dlo + 1e-5))
    ax2.set_ylim(dlo - pad_d, dhi + pad_d)
    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    for i, val in enumerate(d_deltas):
        va = "bottom" if val >= 0 else "top"
        off = 0.04 * (dhi - dlo + 1e-4) * (1.0 if val >= 0 else -1.0)
        ax2.text(i, val + off, f"{val:+.4f}", ha="center", va=va, fontsize=8, fontweight="bold")
    ax2.set_xticks(np.arange(len(xai_vs)))
    ax2.set_xticklabels(xai_lbls, fontsize=8)
    ax2.set_ylabel("Mean ΔDINOv3 vs R4.2 Baseline (n=9) ↑")
    ax2.set_title("Wet Scientific Controls & Corrected CascadeRS: ΔDINOv3 (n=9)", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "indoor_and_xai_controls.png", dpi=150)
    plt.close(fig)


def _write_interactive_gallery_r91(
    all_slots: list[dict[str, Any]],
    visual_reviews: dict[str, str],
    out_path: Path,
) -> None:
    """Self-contained interactive HTML gallery (native 1536x662, slider, zoom 1:1, Blind Review + Reveal ID, 16 diagnostic maps)."""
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
                "clip_na_old": r.get("clip_natural_minus_artificial"),
                "clip_nat_rain": r.get("clip_nat_rain_minus_art_rain"),
                "clip_nat_gen": r.get("clip_nat_generic_minus_syn_generic"),
                "hp_int": r.get("road_hp_corr_interior"),
                "hp_bnd": r.get("road_hp_corr_boundary"),
                "hole_diff": r.get("hole_induced_luma_diff"),
                "g_max": r.get("wet_gain_max"),
                "keep_err": r.get("keep_pixel_error"),
                "ui_err": r.get("ui_pixel_error"),
            }
        elig = s.get("indoor_eligibility", {})
        data_payload.append({
            "sid": sid,
            "source_id": s["source_id"],
            "group": s["group"],
            "has_road": s["has_road_inpaint"],
            "m_w_pct": round(s["areas"]["M_W_frac"] * 100.0, 2),
            "m_r_pct": round(s["areas"]["R_frac"] * 100.0, 2),
            "holes": s["hole_info"]["small_hole_count"],
            "out_minus_in": elig.get("orig_outdoor_minus_indoor"),
            "review": visual_reviews.get(sid, ""),
            "refs": {
                "Original X": f"native/{sid}/original.jpg",
                "Exposure T": f"native/{sid}/T.jpg",
                "Permissions + White Keep Holes": f"native/{sid}/permissions.jpg",
                "Reflection R_b": f"native/{sid}/reflection.jpg",
                "Strength Map S": f"native/{sid}/strength.jpg",
                "XAI Road Map q_W": f"native/{sid}/q_w.jpg",
                "Mask Support C(p)": f"native/{sid}/support_c.jpg",
                "Inward Feather f_W (3px)": f"native/{sid}/f_w.jpg",
                "Gain Map: Old R9.1": f"native/{sid}/gain_old.jpg",
                "Gain Map: R9.1-1 Bounded": f"native/{sid}/gain_b1.jpg",
                "Gain Map: R9.1-2 Bounded+Support": f"native/{sid}/gain_b2.jpg",
                "Depth Norm (1=Near)": f"native/{sid}/depth.jpg",
                "Rain Opacity S0 (Orig)": f"native/{sid}/rain_s0.jpg",
                "Rain Opacity S1 (Soft 0.5x)": f"native/{sid}/rain_s1.jpg",
                "Rain Opacity S2 (Thin 1px)": f"native/{sid}/rain_s2.jpg",
                "Rain Opacity S3 (Thin Matched)": f"native/{sid}/rain_s3.jpg",
            },
            "runs": by_vs,
        })

    html_text = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>GeoCERA Phase 5 Round 9.1 — Bounded Reflection, Mask Support &amp; Rain Visibility Gallery</title>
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
  .badge {{ position: absolute; top: 8px; padding: 4px 8px; background: rgba(15,23,42,0.85); color: #f8fafc; font-size: 12px; border-radius: 4px; pointer-events: none; }}
  .badge-l {{ left: 8px; }} .badge-r {{ right: 8px; }}
  .slider-row {{ margin-top: 10px; display: flex; align-items: center; gap: 12px; max-width: 1536px; }}
  .slider-row input[type=range] {{ flex: 1; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-top: 14px; max-width: 1536px; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 10px 14px; font-size: 12.5px; line-height: 1.5; }}
  .card h3 {{ margin: 0 0 6px 0; font-size: 13.5px; color: #93c5fd; }}
  .diag-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; max-width: 1536px; }}
  .links {{ margin-top: 10px; font-size: 12.5px; }}
  .links a {{ color: #60a5fa; margin-right: 16px; }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 9.1 — Final Light Rain Refinement: Bounded Reflection, Mask Support &amp; Rain Visibility (Native 1536×662)</h1>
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
const VLABELS = {json.dumps(R91_VARIANT_LABELS)};
const VORDER = {json.dumps(list(R91_ALL_VARIANTS))};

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
  o.textContent = `${{s.sid}} — ${{s.source_id.split('/')[0]}} (${{s.group}}, M_W=${{s.m_w_pct}}%, Holes=${{s.holes}})`;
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
populateChoice(selLeft, 'var:R9.1-0');
populateChoice(selRight, 'var:R9.1-2');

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
    <div>DINOv3: <b>${{f4(m.dino)}}</b> | Depth: <b>${{f4(m.depth)}}</b> | LPIPS R4.2: ${{f4(m.lpips_r42)}}</div>
    <div>CLIP Rainy−Clear: <b>${{f4(m.clip_rc)}}</b> | Wet−Dry ROI: <b>${{f4(m.clip_wd_roi)}}</b></div>
    <div>Balanced NatRain: <b>${{f4(m.clip_nat_rain)}}</b> | NatGen: <b>${{f4(m.clip_nat_gen)}}</b> | Old Nat−Art: ${{f4(m.clip_na_old)}}</div>
    <div>Gain Max: ${{f4(m.g_max)}} | Hole Luma Δ: ${{f4(m.hole_diff)}} | HP Int/Bnd: ${{f4(m.hp_int)}} / ${{f4(m.hp_bnd)}}</div>
    <div>Keep Err: <b>${{m.keep_err}}</b> | UI Err: <b>${{m.ui_err}}</b></div>`;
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

  const oiStr = (slot.out_minus_in === null || slot.out_minus_in === undefined) ? 'NA' : Number(slot.out_minus_in).toFixed(4);
  document.getElementById('cardSlot').innerHTML = `<h3>${{slot.sid}} — ${{slot.source_id}}</h3>
    <div>Group: <b>${{slot.group}}</b> | M_W: <b>${{slot.m_w_pct}}%</b> | M_R: <b>${{slot.m_r_pct}}%</b> | Holes: <b>${{slot.holes}}</b></div>
    <div>CLIP Outdoor−Indoor: <b>${{oiStr}}</b> (${{Number(slot.out_minus_in) > 0 ? 'Outdoor' : 'Indoor Flagged'}})</div>
    <div style="margin-top:4px;color:#cbd5e1;">${{slot.review || 'Agent qualitative review available in visual-review.csv'}}</div>`;
  document.getElementById('cardLeft').innerHTML = hide ? '<h3>Candidate A (Blind)</h3><div>Click Reveal IDs to inspect metrics.</div>' : fmtCard('Left: ' + L.label, L);
  document.getElementById('cardRight').innerHTML = hide ? '<h3>Candidate B (Blind)</h3><div>Click Reveal IDs to inspect metrics.</div>' : fmtCard('Right: ' + R.label, R);

  document.getElementById('slotLinks').innerHTML =
    `<a href="boards/${{slot.sid}}.jpg" target="_blank">Open 24-Panel Full Board (${{slot.sid}})</a>` +
    `<a href="highlights/${{slot.sid}}_highlight.jpg" target="_blank">Open 1:1 Native Pixel Highlight (${{slot.sid}})</a>`;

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
    cfg = load_round91_config(args.r91_config)
    report_dir = args.report_dir
    all_slots = json.loads((report_dir / "all-slot-results.json").read_text(encoding="utf-8"))

    flat_rows: list[dict[str, Any]] = []
    c2_perm_flat: list[dict[str, Any]] = []
    for s in all_slots:
        for r in s["runs"]:
            flat_rows.append({
                **r,
                "has_road_inpaint": s["has_road_inpaint"],
                "m_w_frac": s["areas"]["M_W_frac"],
                "m_r_frac": s["areas"]["R_frac"],
            })
        for p in s.get("c2_permutation_runs", []):
            c2_perm_flat.append(p)

    # 1. per-slot-per-seed.csv
    per_cols = [
        "sample_id", "source_id", "slot_id", "group", "has_road_inpaint", "m_w_frac", "m_r_frac",
        "variant", "variant_group", "wet_mode", "lambda_w", "rain_mode", "intensity", "deterministic", "candidate_eligible",
        "replicate", "rain_seed", "rain_state_sha256", "theta_base_deg", "z_shared",
        "cache_key", "cache_kind", "r90_parity_bit_exact", "output_pixel_hash",
        "keep_pixel_error", "keep_changed_frac", "keep_rgb_mae", "ui_pixel_error", "outside_allowed_error",
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_r42",
        "road_rgb_mae_vs_r42", "road_abs_luma_mae_vs_r42",
        "road_highpass_corr", "road_hp_corr_interior", "road_hp_corr_boundary",
        "road_lap_ratio_vs_r42", "road_lap_ratio_vs_T", "road_chroma_drift",
        "road_luma_mean", "road_luma_std", "road_luma_delta_vs_r42", "road_texture_retention",
        "keep_hole_count", "keep_hole_pixels",
        "hole_grad_discontinuity_ratio", "hole_grad_delta_vs_r42",
        "hole_induced_luma_diff", "hole_contrast_amp_vs_r42",
        "reflection_leakage_mae", "reflection_leakage_max", "mw_boundary_discontinuity",
        "kr_boundary_grad_ratio", "lr_boundary_grad_ratio",
        "kr_rain_truncation_jump", "lr_rain_truncation_jump",
        "wet_pre_clip_frac", "wet_sat_high_frac",
        "wet_gain_min", "wet_gain_p01", "wet_gain_p05", "wet_gain_p50", "wet_gain_p95", "wet_gain_p99", "wet_gain_max", "wet_gain_gt2_frac",
        "wet_alpha_mean", "wet_alpha_sum", "support_c_mean", "rain_pre_clip_frac",
        "rain_opacity_mean", "rain_opacity_p95", "rain_opacity_max", "rain_streak_coverage",
        "rain_depth_near_mean", "rain_depth_mid_mean", "rain_depth_far_mean",
        "matched_param", "matched_residual",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi",
        "clip_natural_minus_artificial", "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic",
        "cpu_render_seconds",
    ]
    _write_csv(report_dir / "per-slot-per-seed.csv", per_cols, flat_rows)

    # 1b. shuffled-c2-permutations.csv (all 8 cyclic shifts per slot before source aggregation)
    if c2_perm_flat:
        c2_cols = [
            "sample_id", "source_id", "group", "shift_k", "donor_sample_id", "true_q", "assigned_q",
            "lambda_perm", "global_alpha_residual", "output_pixel_hash",
            "wet_alpha_mean", "wet_alpha_sum", "wet_gain_min", "wet_gain_p50", "wet_gain_max",
            "dino_cosine", "depth_consistency", "lpips_r42",
            "road_rgb_mae_vs_r42", "road_abs_luma_mae_vs_r42", "road_highpass_corr",
            "hole_induced_luma_diff", "clip_rainy_minus_clear", "clip_wet_minus_dry_roi",
            "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic",
            "keep_pixel_error", "ui_pixel_error", "outside_allowed_error",
        ]
        _write_csv(report_dir / "shuffled-c2-permutations.csv", c2_cols, c2_perm_flat)

    all_ids = [s["sample_id"] for s in all_slots]
    road_ids = [s["sample_id"] for s in all_slots if s["has_road_inpaint"]]
    no_road_ids = [s["sample_id"] for s in all_slots if not s["has_road_inpaint"]]
    subsets = [("All", all_ids), ("Road_editable", road_ids), ("No_road_B03", no_road_ids)]

    metrics_list = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_T", "lpips_r42",
        "keep_pixel_error", "keep_changed_frac", "ui_pixel_error", "outside_allowed_error",
        "road_rgb_mae_vs_r42", "road_abs_luma_mae_vs_r42",
        "road_highpass_corr", "road_hp_corr_interior", "road_hp_corr_boundary",
        "road_lap_ratio_vs_r42", "road_chroma_drift", "road_luma_mean", "road_luma_delta_vs_r42", "road_texture_retention",
        "hole_grad_discontinuity_ratio", "hole_grad_delta_vs_r42", "hole_induced_luma_diff", "hole_contrast_amp_vs_r42",
        "reflection_leakage_mae", "mw_boundary_discontinuity",
        "kr_boundary_grad_ratio", "lr_boundary_grad_ratio", "kr_rain_truncation_jump", "lr_rain_truncation_jump",
        "wet_pre_clip_frac", "wet_gain_min", "wet_gain_p01", "wet_gain_p05", "wet_gain_p50", "wet_gain_p95", "wet_gain_p99", "wet_gain_max", "wet_gain_gt2_frac",
        "wet_alpha_mean", "wet_alpha_sum", "support_c_mean",
        "rain_pre_clip_frac", "rain_opacity_mean", "rain_streak_coverage",
        "rain_depth_near_mean", "rain_depth_mid_mean", "rain_depth_far_mean",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi",
        "clip_natural_minus_artificial", "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic",
    ]

    # 2. summary.csv (source-aggregated BEFORE averaging across sources)
    sum_rows = []
    for sname, sids in subsets:
        if not sids:
            continue
        for v in R91_ALL_VARIANTS:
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
                    "subset": sname,
                    "variant": v,
                    "metric": m,
                    "n_sources": len(src_means),
                    "source_mean": float(arr.mean()),
                    "source_std": float(arr.std(ddof=0)),
                    "source_median": float(np.median(arr)),
                    "source_min": float(arr.min()),
                    "source_max": float(arr.max()),
                    "within_source_seed_std_mean": float(np.mean(src_stds)),
                })
    _write_csv(
        report_dir / "summary.csv",
        ["subset", "variant", "metric", "n_sources", "source_mean", "source_std", "source_median", "source_min", "source_max", "within_source_seed_std_mean"],
        sum_rows,
    )

    # 3. paired-comparisons.csv across pre-specified Holm-Bonferroni families F1-F6
    comparison_specs = [
        # F1: Experiment A Bounded Reflection & Mask Support
        ("F1_expA_bounded_support", "primary", "R9.1-1", "R9.1-0"),    # Bounded Wet vs R4.2
        ("F1_expA_bounded_support", "primary", "R9.1-2", "R9.1-0"),    # Bounded+Support vs R4.2
        ("F1_expA_bounded_support", "primary", "R9.1-1", "R9.1"),      # Q2: Bounded vs Old Unbounded R9.1
        ("F1_expA_bounded_support", "primary", "R9.1-2", "R9.1-1"),    # Q3: Support vs Unmasked Bounded
        ("F1_expA_bounded_support", "primary", "R9.1-2", "R91-C5"),    # Q3: Support vs Matched-Budget No-Support
        # F2: Wet Controls & Corrected CascadeRS Audit
        ("F2_wet_controls_xai",     "primary", "R9.1-2", "R91-C3"),    # Q4: Wet+Support vs Brightness-Only
        ("F2_wet_controls_xai",     "primary", "R9.1-2", "R91-C1"),    # Q5: Inter-source XAI vs Global Uniform
        ("F2_wet_controls_xai",     "primary", "R9.1-2", "R91-C2"),    # Q5: Inter-source XAI vs 8-Shift Shuffled
        ("F2_wet_controls_xai",     "primary", "R91-CascRS-Corr", "R9-C1"),  # Q1: Corrected CascadeRS vs Old R9-C1
        ("F2_wet_controls_xai",     "primary", "R9-W75", "R91-CascRS-Corr"), # Q1: GeoCERA Unbounded 0.75 vs Corrected CascadeRS
        ("F2_wet_controls_xai",     "primary", "R91-BW75", "R91-CascRS-Corr"),  # Q1: GeoCERA Bounded 0.75 vs Corrected CascadeRS
        # F3: Experiment B Rain Streak Refinement (S1/S2/S3 vs R4.2 & S0=R9.2)
        ("F3_expB_rain_streaks",    "primary", "R9.2", "R9.1-0"),      # S0 vs R4.2
        ("F3_expB_rain_streaks",    "primary", "R9.1-3", "R9.1-0"),    # S1 Soft vs R4.2
        ("F3_expB_rain_streaks",    "primary", "R9.1-4", "R9.1-0"),    # S2 Thin vs R4.2
        ("F3_expB_rain_streaks",    "primary", "R9.1-5", "R9.1-0"),    # S3 Thin Matched vs R4.2
        ("F3_expB_rain_streaks",    "primary", "R9.1-3", "R9.2"),      # Q6: S1 Soft vs S0
        ("F3_expB_rain_streaks",    "primary", "R9.1-4", "R9.2"),      # Q6: S2 Thin vs S0
        ("F3_expB_rain_streaks",    "primary", "R9.1-5", "R9.2"),      # Q6: S3 Thin Matched vs S0 (pure shape!)
        ("F3_expB_rain_streaks",    "primary", "R9.1-5", "R9.1-4"),    # Opacity boost on 1px thin
        # F4: Combined Wet+Support + Refined Streaks
        ("F4_combined_candidates",  "primary", "R9.1-6", "R9.1-0"),    # Wet+Supp + S1 vs R4.2
        ("F4_combined_candidates",  "primary", "R9.1-7", "R9.1-0"),    # Wet+Supp + S2 vs R4.2
        ("F4_combined_candidates",  "primary", "R9.1-8", "R9.1-0"),    # Wet+Supp + S3 vs R4.2
        ("F4_combined_candidates",  "primary", "R9.1-6", "R9.1-2"),    # Adding S1 to Wet+Supp
        ("F4_combined_candidates",  "primary", "R9.1-6", "R9.1-3"),    # Adding Wet+Supp to S1
        ("F4_combined_candidates",  "primary", "R9.1-6", "R9.3"),      # Refined Combined vs Old R9.3
        # F5: Full-Frame Matched-Opacity Diagnostic (Q7)
        ("F5_fullframe_diagnostic", "diagnostic", "R91-C4", "R9.2"),   # Q7: Full-Frame Matched vs K/L/R S0
        ("F5_fullframe_diagnostic", "diagnostic", "R91-C4", "R9-C6"),  # Matched Full-Frame vs Unscaled Full-Frame
        # F6: Wet Lambda Sensitivity (Exploratory)
        ("F6_wet_sensitivity",      "exploratory", "R91-BW25", "R9.1-0"),
        ("F6_wet_sensitivity",      "exploratory", "R91-BW75", "R9.1-0"),
        ("F6_wet_sensitivity",      "exploratory", "R91-BW75", "R91-BW25"),
        ("F6_wet_sensitivity",      "exploratory", "R91-BWS25", "R9.1-0"),
        ("F6_wet_sensitivity",      "exploratory", "R91-BWS75", "R9.1-0"),
        ("F6_wet_sensitivity",      "exploratory", "R91-BWS75", "R91-BWS25"),
    ]
    paired_metrics = [
        "dino_cosine", "depth_consistency", "lpips_original", "lpips_r42",
        "road_rgb_mae_vs_r42", "road_abs_luma_mae_vs_r42",
        "road_highpass_corr", "road_hp_corr_interior", "road_hp_corr_boundary",
        "road_chroma_drift", "road_texture_retention",
        "hole_grad_discontinuity_ratio", "hole_grad_delta_vs_r42", "hole_induced_luma_diff",
        "wet_gain_max", "wet_pre_clip_frac",
        "clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi",
        "clip_natural_minus_artificial", "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic",
    ]

    paired_rows: list[dict[str, Any]] = []
    for sname, sids in (("All", all_ids), ("Road_editable", road_ids)):
        for m in paired_metrics:
            by_fam: dict[str, list[dict[str, Any]]] = {}
            for fam, tier, va, vb in comparison_specs:
                agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=sids)
                if agg["n_sources"] == 0:
                    continue
                rec = {
                    "subset": sname,
                    "family": fam,
                    "comparison_tier": tier,
                    "comparison": f"{va} - {vb}",
                    "variant": va,
                    "baseline": vb,
                    "metric": m,
                    "n_sources": agg["n_sources"],
                    "n_seed_pairs_descriptive": agg["n_seed_pairs_descriptive"],
                    "delta_source_mean": agg["mean"],
                    "delta_source_std": agg["std"],
                    "delta_source_median": agg["median"],
                    "delta_source_min": agg["min"],
                    "delta_source_max": agg["max"],
                    "cohens_dz": agg["cohens_dz"],
                    "ci95_low": agg["ci95_low"],
                    "ci95_high": agg["ci95_high"],
                    "source_wins": agg["wins"],
                    "source_ties": agg["ties"],
                    "source_losses": agg["losses"],
                    "source_sign_p_raw": agg["sign_p"],
                    "seed_wins_descriptive": agg["seed_wins_descriptive"],
                    "seed_ties_descriptive": agg["seed_ties_descriptive"],
                    "seed_losses_descriptive": agg["seed_losses_descriptive"],
                }
                by_fam.setdefault(fam, []).append(rec)
            for fam, recs in by_fam.items():
                adj_ps = holm_bonferroni_adjust([r["source_sign_p_raw"] for r in recs])
                for r, ap in zip(recs, adj_ps, strict=True):
                    r["source_sign_p_holm"] = ap
                    paired_rows.append(r)

    _write_csv(
        report_dir / "paired-comparisons.csv",
        [
            "subset", "family", "comparison_tier", "comparison", "variant", "baseline", "metric",
            "n_sources", "n_seed_pairs_descriptive", "delta_source_mean", "delta_source_std",
            "delta_source_median", "delta_source_min", "delta_source_max", "cohens_dz", "ci95_low", "ci95_high",
            "source_wins", "source_ties", "source_losses", "source_sign_p_raw", "source_sign_p_holm",
            "seed_wins_descriptive", "seed_ties_descriptive", "seed_losses_descriptive",
        ],
        paired_rows,
    )

    # 4. leave-one-out.csv
    loo_rows = []
    loo_pairs = [
        ("R9.1-1", "R9.1-0"), ("R9.1-2", "R9.1-0"), ("R9.1-2", "R91-C5"),
        ("R9.1-2", "R91-C3"), ("R9.1-2", "R91-C1"), ("R9.1-2", "R91-C2"),
        ("R9.1-3", "R9.2"), ("R9.1-4", "R9.2"), ("R9.1-5", "R9.2"),
        ("R9.1-6", "R9.1-0"), ("R91-C4", "R9.2"),
    ]
    loo_metrics = [
        "dino_cosine", "clip_rainy_minus_clear", "clip_wet_minus_dry_roi",
        "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic", "hole_induced_luma_diff",
    ]
    for va, vb in loo_pairs:
        for m in loo_metrics:
            agg = aggregate_per_source_paired(flat_rows, va, vb, m, subset_ids=road_ids)
            if agg["n_sources"] >= 2:
                for rec in compute_leave_one_source_out(agg["per_source"]):
                    loo_rows.append({"subset": "Road_editable", "comparison": f"{va} - {vb}", "metric": m, **rec})
    _write_csv(
        report_dir / "leave-one-out.csv",
        ["subset", "comparison", "metric", "omitted_sample_id", "source_delta", "share_of_total_delta", "full_mean", "loo_mean", "loo_median", "mean_shift_when_omitted"],
        loo_rows,
    )

    # 5. b08-b09-dino-influence.csv (Section 9 mandatory B08/B09 DINO influence report)
    b08_b09_rows = []
    for va, vb in (
        ("R9.1", "R9.1-0"), ("R9.1-1", "R9.1-0"), ("R9.1-2", "R9.1-0"),
        ("R91-C1", "R9.1-0"), ("R91-C2", "R9.1-0"), ("R91-C3", "R9.1-0"), ("R91-C5", "R9.1-0"),
        ("R9.1-2", "R91-C1"), ("R9.1-2", "R91-C2"), ("R9.1-2", "R91-C3"), ("R9.1-2", "R91-C5"),
        ("R9.2", "R9.1-0"), ("R9.1-3", "R9.1-0"), ("R9.1-4", "R9.1-0"), ("R9.1-5", "R9.1-0"),
        ("R9.1-6", "R9.1-0"), ("R9.1-7", "R9.1-0"), ("R9.1-8", "R9.1-0"),
    ):
        b08_b09_rows.append(compute_b08_b09_dino_influence(flat_rows, va, vb, road_ids))
    _write_csv(
        report_dir / "b08-b09-dino-influence.csv",
        ["comparison", "full_n9_mean", "full_n9_median", "b08_delta", "b09_delta", "mean_excl_b08", "mean_excl_b09", "mean_excl_b08_b09", "b08_b09_share_of_total_delta"],
        b08_b09_rows,
    )

    # 6. round9-scientific-audit.csv (Section 2.1, 2.2, 2.3 combined per-slot audit table)
    audit_json_path = report_dir / "round9-scientific-audit.json"
    if audit_json_path.exists():
        aj = json.loads(audit_json_path.read_text(encoding="utf-8"))
        fa_map = {x["sample_id"]: x for x in aj["feather_audit_2_1"]}
        ca_map = {x["sample_id"]: x for x in aj["cascaders_channel_audit_2_2"]}
        xa_map = {x["sample_id"]: x for x in aj["xai_intra_vs_inter_audit_2_3"]}
        slot_by_id = {s["sample_id"]: s for s in all_slots}
        audit_rows = []
        for sid in all_ids:
            audit_rows.append({
                "sample_id": sid,
                "geo_radius_px": fa_map[sid]["geo_radius_px"],
                "grid_radius_px": fa_map[sid]["grid_radius_px"],
                "m_w_pixels": slot_by_id[sid]["areas"]["M_W_pixels"],
                "grid_24px_active_pixels_on_mw": fa_map[sid]["grid_24px_active_pixels_on_mw"],
                "fw_mean_on_mw": fa_map[sid]["fw_mean_on_mw"],
                "fw_frac_feathered_lt_1_on_mw": fa_map[sid]["fw_frac_feathered_lt_1_on_mw"],
                "small_hole_count": fa_map[sid].get("small_hole_count", 0),
                "small_hole_pixels": fa_map[sid].get("small_hole_pixels", 0),
                "cascaders_old_eq_corrected": ca_map[sid]["hashes_identical"],
                "cascaders_rgb_mae_on_mw": ca_map[sid]["rgb_mae_on_mw"],
                "cascaders_rgb_max_diff_on_mw": ca_map[sid]["rgb_max_diff_on_mw"],
                "cascaders_changed_frac_on_mw": ca_map[sid]["changed_pixel_frac_on_mw"],
                "old_gate_mean_mw": ca_map[sid]["old_gate_mean_mw"],
                "corr_gate_mean_mw": ca_map[sid]["corr_gate_mean_mw"],
                "old_gate_zero_frac_mw": ca_map[sid]["old_gate_zero_frac_mw"],
                "corr_gate_zero_frac_mw": ca_map[sid]["corr_gate_zero_frac_mw"],
                "q_w_mean": xa_map[sid]["q_w_mean"],
                "q_w_std": xa_map[sid]["q_w_std"],
                "q_w_ptp": xa_map[sid]["q_w_ptp"],
                "r91_eq_r9c2_bit_exact": xa_map[sid]["r91_eq_r9c2_bit_exact"],
            })
        _write_csv(report_dir / "round9-scientific-audit.csv", list(audit_rows[0].keys()), audit_rows)

    # 7. indoor-eligibility-diagnostics.csv (Section 7)
    indoor_rows = []
    for s in all_slots:
        el = s.get("indoor_eligibility", {})
        indoor_rows.append({
            "sample_id": s["sample_id"],
            "source_id": s["source_id"],
            "group": s["group"],
            "visual_gt_is_outdoor": el.get("visual_gt_is_outdoor"),
            "executed_condition": el.get("executed_condition"),
            "r_total_frac": el.get("r_total_frac"),
            "r_by_semantic_label_json": json.dumps(el.get("r_by_semantic_label", {})),
            "stage1_scene_fields_json": json.dumps(el.get("stage1_scene_fields", {})),
            "stage2_evidence_fields_json": json.dumps(el.get("stage2_evidence_fields", {})),
            "orig_outdoor_mean": el.get("orig_outdoor_mean"),
            "orig_indoor_mean": el.get("orig_indoor_mean"),
            "orig_outdoor_minus_indoor": el.get("orig_outdoor_minus_indoor"),
            "orig_predicted_outdoor": el.get("orig_predicted_outdoor"),
            "r42_outdoor_minus_indoor": el.get("r42_outdoor_minus_indoor"),
            "r42_predicted_outdoor": el.get("r42_predicted_outdoor"),
            "correct_at_zero_margin": el.get("correct_at_zero_margin"),
        })
    _write_csv(report_dir / "indoor-eligibility-diagnostics.csv", list(indoor_rows[0].keys()), indoor_rows)

    # 8. xai-support-diagnostics.csv (per-slot support C(p), keep holes, C1/C2/C3/C5 budgets)
    gc_path = report_dir / "global-controls-and-indoor.json"
    c1_per = json.loads(gc_path.read_text(encoding="utf-8"))["c1_global_uniform"]["per_slot"] if gc_path.exists() else {}
    xs_rows = []
    for s in all_slots:
        sid = s["sample_id"]
        by_v = {r["variant"]: r for r in s["runs"] if int(r["replicate"]) == 0}
        xs_rows.append({
            "sample_id": sid,
            "source_id": s["source_id"],
            "group": s["group"],
            "has_road_inpaint": s["has_road_inpaint"],
            "M_road_full_frac": s["areas"]["M_road_full_frac"],
            "M_W_frac": s["areas"]["M_W_frac"],
            "M_W_pixels": s["areas"]["M_W_pixels"],
            "small_hole_count": s["hole_info"]["small_hole_count"],
            "small_hole_pixels": s["hole_info"]["small_hole_pixels"],
            "q_w_mean": s["xai_road_q_w"]["mean"],
            "q_w_std": s["xai_road_q_w"]["std"],
            "support_c_mean": s["support_c_stats"]["mean"],
            "support_c_p05": s["support_c_stats"]["p05"],
            "support_c_p50": s["support_c_stats"]["p50"],
            "support_c_p95": s["support_c_stats"]["p95"],
            "r91_1_alpha_sum": by_v["R9.1-1"]["wet_alpha_sum"],
            "r91_2_alpha_sum": by_v["R9.1-2"]["wet_alpha_sum"],
            "c1_global_lambda": c1_per.get(sid, {}).get("lambda_uniform"),
            "c1_alpha_sum": by_v["R91-C1"]["wet_alpha_sum"],
            "c2_mean_alpha_sum": by_v["R91-C2"]["wet_alpha_sum"],
            "c3_matched_gain": by_v["R91-C3"]["matched_param"],
            "c3_luma_residual": by_v["R91-C3"]["matched_residual"],
            "c5_matched_lambda": by_v["R91-C5"]["matched_param"],
            "c5_alpha_residual": by_v["R91-C5"]["matched_residual"],
            "r91_2_abs_luma_mae": by_v["R9.1-2"]["road_abs_luma_mae_vs_r42"],
            "c1_abs_luma_mae": by_v["R91-C1"]["road_abs_luma_mae_vs_r42"],
            "c5_abs_luma_mae": by_v["R91-C5"]["road_abs_luma_mae_vs_r42"],
        })
    _write_csv(report_dir / "xai-support-diagnostics.csv", list(xs_rows[0].keys()), xs_rows)

    # 9. configuration.csv, reproducibility.csv, cache-accounting.csv
    cfg_rows = [
        {"variant": v, "label": R91_VARIANT_LABELS[v], **cfg["variants"][v]}
        for v in R91_ALL_VARIANTS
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
            r0 = [r for r in rs if r["variant"] == "R9.1-0"][0]
            cand_rs = [r for r in rs if r["variant"] not in ("R91-C4", "R9-C6")]
            c4 = [r for r in rs if r["variant"] == "R91-C4"][0]
            repro_rows.append({
                "sample_id": s["sample_id"],
                "source_id": s["source_id"],
                "replicate": rep,
                "rain_seed": rs[0]["rain_seed"],
                "shared_rain_state_sha256": rs[0]["rain_state_sha256"],
                "all_25_variants_same_rain_state": len({r["rain_state_sha256"] for r in rs}) == 1,
                "r91_0_bit_exact_with_r42": r0["r90_parity_bit_exact"],
                "depth_near_is_high": s["depth_direction"]["near_is_high_verified"],
                "unique_hashes_in_replicate": len({r["output_pixel_hash"] for r in rs}),
                "max_keep_error_candidates": max(int(r["keep_pixel_error"]) for r in cand_rs),
                "c4_keep_error_diagnostic": int(c4["keep_pixel_error"]),
                "max_ui_error_all": max(int(r["ui_pixel_error"]) for r in rs),
                "max_outside_error_all": max(int(r["outside_allowed_error"]) for r in rs),
            })
    _write_csv(report_dir / "reproducibility.csv", list(repro_rows[0].keys()), repro_rows)

    cache_rows = []
    for sf in sorted(report_dir.glob("run-stats-*.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        row_c = {k: v for k, v in d.items() if k != "streetclip_eval_tokens"}
        row_c["slots"] = ",".join(d["slots"])
        cache_rows.append(row_c)
    if cache_rows:
        _write_csv(report_dir / "cache-accounting.csv", list(cache_rows[0].keys()), cache_rows)

    if not getattr(args, "skip_plots", False):
        _generate_plots_r91(all_slots, flat_rows, report_dir)

    visual_reviews: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                visual_reviews[row["sample_id"]] = row.get("summary_observation", "")
    _write_interactive_gallery_r91(all_slots, visual_reviews, report_dir / "index.html")
    print(f"[publish] Generated Round 9.1 CSVs, 5 figures, and index.html in {report_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 9.1 gallery exporter & publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r91-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r91-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)
    p_pub.add_argument("--skip-plots", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
