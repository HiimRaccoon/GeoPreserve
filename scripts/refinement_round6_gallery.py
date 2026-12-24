"""Export Round 6 native 1536x662 gallery, diagnostic maps, highlights, blind mode, and CSVs.

Subcommands:
  - export (UIT): renders native 1536x662 JPEGs, fixed-scale maps, boards, 1:1 highlights, and staged JSONs.
  - publish (local): writes all Round 6 CSV tables and interactive index.html with slider + blind review mode.
"""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.artifacts import canonical_bytes, digest

MAIN_VARIANTS = ("R6.0", "R6.1", "R6.2", "R6.3", "R6.4")
_LIGHT_CAP = 1


def load_round6_config(path: str | Path) -> tuple[dict[str, Any], str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw, digest(canonical_bytes(raw))

HIGHLIGHT_IDS = ("A01", "A03", "A05", "A07", "A08", "C01", "C02", "C05", "C07", "C10")


def _font(size: int = 16):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _save_jpeg(arr: np.ndarray, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=quality, subsampling=0)


def _colorize_diverging(val: np.ndarray, mask: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Fixed-scale blue (-vmax) -> white (0) -> red (+vmax), dark slate outside mask."""
    H, W = val.shape
    out = np.full((H, W, 3), [22, 28, 38], dtype=np.uint8)
    mid = 0.5 * (vmin + vmax)
    half = max(1e-6, 0.5 * (vmax - vmin))
    t = np.clip((val - mid) / half, -1.0, 1.0)
    neg = mask & (t < 0)
    pos = mask & (t >= 0)
    if neg.any():
        u = -t[neg]
        out[neg, 0] = np.rint(245 * (1.0 - 0.85 * u)).astype(np.uint8)
        out[neg, 1] = np.rint(245 * (1.0 - 0.70 * u)).astype(np.uint8)
        out[neg, 2] = np.rint(245 + 10 * u).clip(0, 255).astype(np.uint8)
    if pos.any():
        u = t[pos]
        out[pos, 0] = np.rint(245 + 10 * u).clip(0, 255).astype(np.uint8)
        out[pos, 1] = np.rint(245 * (1.0 - 0.78 * u)).astype(np.uint8)
        out[pos, 2] = np.rint(245 * (1.0 - 0.85 * u)).astype(np.uint8)
    return out


def _colorize_gate(g: np.ndarray, domain: np.ndarray, na_mask: np.ndarray) -> np.ndarray:
    """Fixed-scale [0, 1] gate map: 0=red (blocked), 0.5=amber, 1.0=emerald, NA=purple, outside=dark."""
    H, W = g.shape
    out = np.full((H, W, 3), [20, 24, 32], dtype=np.uint8)
    act = domain & (~na_mask)
    if act.any():
        v = np.clip(g[act], 0.0, 1.0)
        # 0 -> (220,50,50), 0.5 -> (245,190,40), 1.0 -> (40,200,110)
        r = np.where(v < 0.5, 220 + 50 * v, 245 - 410 * (v - 0.5))
        gr = np.where(v < 0.5, 50 + 280 * v, 190 + 20 * (v - 0.5))
        b = np.where(v < 0.5, 50 - 20 * v, 40 + 140 * (v - 0.5))
        out[act, 0] = np.rint(r).clip(0, 255).astype(np.uint8)
        out[act, 1] = np.rint(gr).clip(0, 255).astype(np.uint8)
        out[act, 2] = np.rint(b).clip(0, 255).astype(np.uint8)
    na = domain & na_mask
    if na.any():
        out[na] = [145, 70, 210]  # locked NA
    return out


def _render_klr_mp_overlay(X: np.ndarray, caps: np.ndarray, M: np.ndarray, P: np.ndarray, S: np.ndarray, UI: np.ndarray) -> np.ndarray:
    """Overlay K (dim), S sky (blue), M&L (amber), P=M&R (cyan), UI (gray)."""
    base = X.astype(np.float32) * 0.45
    out = base.copy()
    m_l = M & (caps == _LIGHT_CAP)
    out[m_l] = base[m_l] * 0.55 + np.array([245, 190, 45], dtype=np.float32) * 0.45
    out[P] = base[P] * 0.50 + np.array([40, 220, 235], dtype=np.float32) * 0.50
    out[S] = base[S] * 0.55 + np.array([80, 150, 250], dtype=np.float32) * 0.45
    out[UI] = [110, 110, 110]
    return np.rint(out).clip(0, 255).astype(np.uint8)


def _stamp_legend(img: np.ndarray, title: str, scale_text: str) -> np.ndarray:
    pil = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil)
    f = _font(18)
    draw.rectangle([0, 0, pil.width, 32], fill=(12, 16, 24))
    draw.text((10, 6), f"{title}   |   {scale_text}", fill=(240, 245, 255), font=f)
    return np.asarray(pil, dtype=np.uint8)


def _make_board(title: str, subtitle: str, panels: list[tuple[str, np.ndarray]], cols: int = 3, tile_w: int = 640) -> np.ndarray:
    if not panels:
        raise ValueError("Empty panels")
    H, W = panels[0][1].shape[:2]
    tile_h = int(round(tile_w * H / W))
    rows = math.ceil(len(panels) / cols)
    header_h = 56
    cap_h = 26
    pad = 8
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_h + cap_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 22, 33))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 8), title, fill=(245, 248, 255), font=_font(20))
    draw.text((14, 34), subtitle, fill=(165, 195, 230), font=_font(14))
    f_cap = _font(14)
    for idx, (label, arr) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + cap_h + pad)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + cap_h], fill=(26, 36, 54))
        draw.text((x0 + 8, y0 + 5), label, fill=(235, 242, 255), font=f_cap)
        thumb = Image.fromarray(arr, mode="RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x0, y0 + cap_h))
    return np.asarray(canvas, dtype=np.uint8)


def _find_crop_box(M: np.ndarray, d_map: np.ndarray, crop_w: int = 480, crop_h: int = 270) -> tuple[int, int, int, int]:
    """Choose deterministic 1:1 crop centered around highest |d| inside M (or center of M)."""
    H, W = M.shape
    score = np.where(M, np.abs(d_map), 0.0)
    if float(score.max()) > 1e-4:
        # Smooth score to find strongest shadow-edit patch
        ys, xs = np.nonzero(score >= np.quantile(score[M], 0.90))
        cy, cx = int(np.median(ys)), int(np.median(xs))
    elif M.any():
        ys, xs = np.nonzero(M)
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = H // 2, W // 2
    y0 = max(0, min(H - crop_h, cy - crop_h // 2))
    x0 = max(0, min(W - crop_w, cx - crop_w // 2))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _make_highlight(sid: str, rec: dict[str, Any], imgs: dict[str, np.ndarray], M: np.ndarray, d_map: np.ndarray) -> np.ndarray:
    """High-res comparison sheet: top 2x2 native-scaled overview + bottom 4-way 1:1 native crops."""
    s = rec["sample"]
    cond = s["executed_condition"]
    show = ["R6.0", "R6.3", "R6.4", "R6.3-Lstar" if "R6.3-Lstar" in imgs else "R6.4-Uniform"]
    top_w = 768
    H, W = imgs["R6.0"].shape[:2]
    top_h = int(round(top_w * H / W))
    x0, y0, x1, y1 = _find_crop_box(M, d_map, crop_w=380, crop_h=240)
    cw, ch = x1 - x0, y1 - y0

    pad = 8
    header_h = 58
    cap_h = 26
    canvas_w = max(2 * top_w + 3 * pad, 4 * cw + 5 * pad)
    canvas_h = header_h + 2 * (top_h + cap_h + pad) + 34 + (ch + cap_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 20, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (14, 8),
        f"{sid} · {s['source_id']} ({s['group']} | cond {cond} | M={rec['coverage']['M_fraction']*100:.1f}%, P={rec['coverage']['P_fraction']*100:.1f}%)",
        fill=(245, 248, 255), font=_font(20),
    )
    draw.text(
        (14, 34),
        f"b={rec['sky']['b']:+.4f}, c=[{rec['sky']['c'][0]:+.3f},{rec['sky']['c'][1]:+.3f},{rec['sky']['c'][2]:+.3f}] | Crop 1:1 pixel goc ({x0}:{x1}, {y0}:{y1})",
        fill=(165, 200, 235), font=_font(14),
    )
    f_cap = _font(14)

    for idx, v in enumerate(show):
        r, c = divmod(idx, 2)
        px = pad + c * (top_w + pad)
        py = header_h + r * (top_h + cap_h + pad)
        vm = rec["variants"][v]
        lbl = f"{v} (DINO={vm['dino_cosine']:.4f}, Depth={vm['depth_consistency']:.4f}, LPIPS_F={vm['lpips_R42']:.4f})"
        draw.rectangle([px, py, px + top_w, py + cap_h], fill=(26, 36, 54))
        draw.text((px + 8, py + 5), lbl, fill=(235, 242, 255), font=f_cap)
        im = Image.fromarray(imgs[v], mode="RGB").resize((top_w, top_h), Image.Resampling.LANCZOS)
        # Draw yellow crop indicator box on scaled overview
        sx, sy = top_w / W, top_h / H
        d_im = ImageDraw.Draw(im)
        d_im.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(255, 220, 50), width=2)
        canvas.paste(im, (px, py + cap_h))

    sec_y = header_h + 2 * (top_h + cap_h + pad) + 4
    draw.text((14, sec_y + 4), "Can canh 1:1 native pixel (khong noi suy / khong upscale):", fill=(255, 220, 90), font=_font(15))
    crop_y = sec_y + 30
    for idx, v in enumerate(show):
        px = pad + idx * (cw + pad)
        draw.rectangle([px, crop_y, px + cw, crop_y + cap_h], fill=(26, 36, 54))
        draw.text((px + 8, crop_y + 5), f"{v} [1:1]", fill=(235, 242, 255), font=f_cap)
        crop = Image.fromarray(imgs[v][y0:y1, x0:x1], mode="RGB")
        canvas.paste(crop, (px, crop_y + cap_h))

    return np.asarray(canvas, dtype=np.uint8)


def cmd_export(args: argparse.Namespace) -> None:
    from geocera.generation.runner import read_png
    cfg, _ = load_round6_config(args.r6_config)
    run_root = Path(args.run_root)
    out_dir = Path(args.out)
    for sub in ("native", "boards", "highlights", "maps", "staged"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # Copy protocol manifest if present
    proto = run_root / "protocol-manifest.json"
    if proto.exists():
        (out_dir / "protocol-manifest.json").write_bytes(proto.read_bytes())

    manifest_slots: dict[str, Any] = {}
    for sid in cfg["reference_baseline"]["slots"]:
        sdir = run_root / "slots" / sid
        rec = json.loads((sdir / "slot-result.json").read_text(encoding="utf-8"))
        H, W = rec["dimensions"]
        (out_dir / "staged" / f"{sid}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

        imgs: dict[str, np.ndarray] = {
            "X": read_png(sdir / "X.png", (H, W)),
            "T": read_png(sdir / "T.png", (H, W)),
        }
        for v in rec["variants"]:
            imgs[v] = read_png(sdir / f"{v}.png", (H, W))

        maps = np.load(sdir / "maps.npz", allow_pickle=False)
        caps = maps["caps"]
        M = maps["M"]
        P = maps["P"]
        S = maps["S"]
        UI = maps["UI"]
        albedo_u8 = maps["albedo_u8"]
        s_fine = maps["s_fine"].astype(np.float32)
        d_map = maps["d_map"].astype(np.float32)
        a_r63 = maps["a_r63"].astype(np.float32)
        a_r64 = maps["a_r64"].astype(np.float32)
        g_l = maps["g_light_smooth"].astype(np.float32)
        g_c = maps["g_color_smooth"].astype(np.float32)
        na_l = maps["na_light"]
        na_c = maps["na_color"]
        valid_d = maps["valid_d"]

        klr_img = _stamp_legend(_render_klr_mp_overlay(imgs["X"], caps, M, P, S, UI), "K/L/R + M/P/S", "Amber=M&L, Cyan=P(M&R), Blue=Sky S, Dim=K")
        alb_img = _stamp_legend(albedo_u8, "DiffusionRenderer diffuse_albedo", "sRGB [0,255] -> linear EOTF")
        shad_img = _stamp_legend(_colorize_diverging(s_fine, valid_d, -1.5, 1.5), "Shading log(Y(X)/Y(A))", "Fixed scale [-1.5, +1.5] (Blue=shadow, Red=lit)")
        d_img = _stamp_legend(_colorize_diverging(d_map, M, -math.log(1.20), math.log(1.20)), "R6.2 Shadow Attenuation d", "Fixed [-ln(1.2), +ln(1.2)] (Red=lift shadow)")
        ill_img = _stamp_legend(_colorize_diverging(a_r63, M, -math.log(1.20), math.log(1.20)), "R6.3 Final Illumination a", "Fixed [-ln(1.2), +ln(1.2)] on M")
        gl_img = _stamp_legend(_colorize_gate(g_l, M, na_l), "R6.4 Photometric Gate (Light)", "Fixed [0=Red, 0.5=Amber, 1=Green, Purple=NA]")
        gc_img = _stamp_legend(_colorize_gate(g_c, P, na_c), "R6.4 Photometric Gate (Color on P)", "Fixed [0=Red, 0.5=Amber, 1=Green, Purple=NA]")

        slot_files: dict[str, str] = {}
        for key, arr in [
            ("X", imgs["X"]), ("T", imgs["T"]),
            *[(v, imgs[v]) for v in rec["variants"]],
            ("KLR", klr_img), ("Albedo", alb_img), ("Shading", shad_img),
            ("Illum_R63", ill_img), ("Corr_d", d_img), ("Gate_Light", gl_img), ("Gate_Color", gc_img),
        ]:
            rel = f"native/{sid}/{key}.jpg"
            _save_jpeg(arr, out_dir / rel, quality=92)
            slot_files[key] = rel

        # Comparison board (all variants)
        b_panels = [("Original X", imgs["X"]), ("Exposure T", imgs["T"])] + [
            (f"{v} (DINO {rec['variants'][v]['dino_cosine']:.4f})", imgs[v])
            for v in rec["variants"]
        ]
        board = _make_board(
            f"{sid} · {rec['sample']['source_id']} ({rec['sample']['group']} | cond {rec['sample']['executed_condition']})",
            f"M={rec['coverage']['M_fraction']*100:.1f}%, P={rec['coverage']['P_fraction']*100:.1f}%, S'={rec['sky']['sky_valid_fraction']*100:.1f}% | b={rec['sky']['b']:+.4f}",
            b_panels, cols=3, tile_w=640,
        )
        _save_jpeg(board, out_dir / "boards" / f"{sid}.jpg", quality=90)

        # Diagnostic maps sheet (2x3)
        m_board = _make_board(
            f"{sid} · Diagnostic Maps (Fixed Scales)",
            f"DiffusionRenderer diffuse_albedo + R6.2 shading + R6.3 illum + R6.4 gates",
            [("K/L/R + M/P/S", klr_img), ("Diffuse Albedo", alb_img), ("Shading s_fine", shad_img),
             ("R6.2 d_map", d_img), ("R6.3 Illum a", ill_img), ("R6.4 Gate Light", gl_img)],
            cols=3, tile_w=640,
        )
        _save_jpeg(m_board, out_dir / "maps" / f"maps-{sid}.jpg", quality=90)

        if sid in HIGHLIGHT_IDS:
            hl = _make_highlight(sid, rec, imgs, M, d_map)
            _save_jpeg(hl, out_dir / "highlights" / f"highlight-{sid}.jpg", quality=92)

        manifest_slots[sid] = slot_files
        print(f"[EXPORT] {sid} ({len(slot_files)} native JPEGs)")

    (out_dir / "native-manifest.json").write_text(
        json.dumps({"slots": manifest_slots}, indent=2), encoding="utf-8"
    )


def _mean_std_med(vals: list[float]) -> tuple[str, str, str]:
    if not vals:
        return "", "", ""
    arr = np.asarray(vals, dtype=np.float64)
    return f"{arr.mean():.6f}", f"{arr.std(ddof=0):.6f}", f"{np.median(arr):.6f}"


def cmd_publish(args: argparse.Namespace) -> None:
    report_dir = Path(args.report_dir)
    cfg, cfg_sha = load_round6_config(args.r6_config)
    manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    slot_ids = cfg["reference_baseline"]["slots"]
    records = [json.loads((report_dir / "staged" / f"{sid}.json").read_text(encoding="utf-8")) for sid in slot_ids]

    # 1. per-slot.csv
    ps_rows = []
    for rec in records:
        s = rec["sample"]
        cov = rec["coverage"]
        sky = rec["sky"]
        r60 = rec["variants"]["R6.0"]
        for v, vm in rec["variants"].items():
            d_m = vm["diagnostics"]["M"]
            d_l = vm["diagnostics"]["L"]
            d_p = vm["diagnostics"]["P"]
            sh = vm["diagnostics"]["shading"]
            ps_rows.append({
                "sample_id": s["sample_id"],
                "source_id": s["source_id"],
                "slot_id": s["slot_id"],
                "group": s["group"],
                "condition": s["executed_condition"],
                "gain": s["gain"],
                "variant": v,
                "is_diagnostic": v not in MAIN_VARIANTS,
                "M_fraction": cov["M_fraction"],
                "P_fraction": cov["P_fraction"],
                "S_valid_fraction": sky["sky_valid_fraction"],
                "sky_unavailable": sky["sky_unavailable"],
                "sky_b": sky["b"],
                "sky_c_norm": float(np.linalg.norm(sky["c"])),
                "lpips_original": vm["lpips_original"],
                "lpips_T": vm["lpips_T"],
                "lpips_R42": vm["lpips_R42"],
                "dino_cosine": vm["dino_cosine"],
                "delta_dino_vs_R60": vm["dino_cosine"] - r60["dino_cosine"],
                "depth_consistency": vm["depth_consistency"],
                "delta_depth_vs_R60": (vm["depth_consistency"] - r60["depth_consistency"]) if vm["depth_consistency"] is not None and r60["depth_consistency"] is not None else "",
                "keep_pixel_error": vm["keep_pixel_error"],
                "ui_pixel_error": vm["ui_pixel_error"],
                "outside_M_pixel_error": vm["outside_M_pixel_error"],
                "changed_fraction": vm["combiner"]["changed_fraction"],
                "pre_clip_fraction": vm["combiner"]["pre_clip_fraction"],
                "l_clamp_fraction": vm["combiner"]["l_clamp_fraction"],
                "M_rgb_mae": d_m["rgb_mae"],
                "M_log_y_shift_mean": d_m["log_y_shift_mean"],
                "M_log_y_shift_abs": d_m["log_y_shift_abs_mean"],
                "M_chroma_l2": d_m["chroma_shift_l2_mean"],
                "M_lap_ratio": d_m["lap_ratio"],
                "M_highpass_corr": d_m["highpass_corr"],
                "L_rgb_mae": d_l["rgb_mae"],
                "P_rgb_mae": d_p["rgb_mae"],
                "P_chroma_l2": d_p["chroma_shift_l2_mean"],
                "sky_fg_chroma_dist_F": vm["diagnostics"]["sky_fg_chroma_dist_F"],
                "sky_fg_chroma_dist_out": vm["diagnostics"]["sky_fg_chroma_dist_out"],
                "internal_shading_std_F": sh["internal_albedo_shading_std_F"],
                "internal_shading_std_out": sh["internal_albedo_shading_std_out"],
                "internal_shading_local_F": sh["internal_albedo_local_contrast_F"],
                "internal_shading_local_out": sh["internal_albedo_local_contrast_out"],
                "output_pixel_hash": vm["output_pixel_hash"],
            })

    with (report_dir / "per-slot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ps_rows[0].keys()))
        w.writeheader()
        w.writerows(ps_rows)

    # 2. summary.csv (All, A, C, Tail, Medium; paired deltas + improved/degraded/changed counts)
    metrics = (
        "lpips_original", "lpips_T", "lpips_R42", "dino_cosine", "depth_consistency",
        "keep_pixel_error", "ui_pixel_error", "changed_fraction", "pre_clip_fraction", "l_clamp_fraction",
        "M_rgb_mae", "M_log_y_shift_abs", "M_chroma_l2", "M_lap_ratio", "M_highpass_corr",
        "sky_fg_chroma_dist_out", "internal_shading_std_out", "internal_shading_local_out",
    )
    subsets = [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("C", lambda r: r["condition"] == "C"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]
    r60_by_slot = {r["sample_id"]: r for r in ps_rows if r["variant"] == "R6.0"}
    sum_rows = []
    for sub_name, pred in subsets:
        for v in ("R6.0", "R6.1", "R6.2", "R6.3", "R6.4", "R6.4-Uniform", "R6.3-Lstar"):
            vrows = [r for r in ps_rows if r["variant"] == v and pred(r)]
            if not vrows:
                continue
            changed_slots = sum(1 for r in vrows if float(r["changed_fraction"] or 0) > 0)
            for m in metrics:
                vals = [float(r[m]) for r in vrows if r[m] not in ("", None)]
                dvals = [
                    float(r[m]) - float(r60_by_slot[r["sample_id"]][m])
                    for r in vrows
                    if r[m] not in ("", None) and r60_by_slot[r["sample_id"]][m] not in ("", None)
                ]
                mean_s, std_s, med_s = _mean_std_med(vals)
                dmean_s, dstd_s, dmed_s = _mean_std_med(dvals) if v != "R6.0" else ("", "", "")
                n_pos = sum(1 for d in dvals if d > 1e-9) if v != "R6.0" else 0
                n_neg = sum(1 for d in dvals if d < -1e-9) if v != "R6.0" else 0
                sum_rows.append({
                    "subset": sub_name, "variant": v, "is_diagnostic": v not in MAIN_VARIANTS,
                    "metric": m, "n": len(vals), "slots_changed": changed_slots,
                    "mean": mean_s, "std": std_s, "median": med_s,
                    "delta_vs_R60_mean": dmean_s, "delta_vs_R60_std": dstd_s, "delta_vs_R60_median": dmed_s,
                    "n_increased": n_pos, "n_decreased": n_neg,
                })
    with (report_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 3. gate-diagnostics.csv (per region/branch in R6.4)
    g_rows = []
    for rec in records:
        s = rec["sample"]
        for gr in rec["r64_evidence"]["records"]:
            g_rows.append({
                "sample_id": s["sample_id"], "condition": s["executed_condition"],
                "region_id": gr["region_id"], "parent_region_id": gr["parent_region_id"],
                "semantic_label": gr["semantic_label"], "branch": gr["branch"],
                "area_fraction": gr["area_fraction"], "status": gr["status"],
                "na_reason": gr["na_reason"] or "", "g": gr["g"],
                "I": gr["I"] if gr["I"] is not None else "",
                "tau": gr["tau"] if gr["tau"] is not None else "",
                "u": gr["u"] if gr["u"] is not None else "",
                "control_source": gr["control_source"] or "",
                "n_controls": len(gr.get("offsets", [])),
                "offsets_sha256": gr["offsets_sha256"] or "",
            })
    with (report_dir / "gate-diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(g_rows[0].keys()))
        w.writeheader()
        w.writerows(g_rows)

    # 4. class-breakdown.csv
    cb_rows = []
    for rec in records:
        s = rec["sample"]
        for v, vm in rec["variants"].items():
            for lbl, st in vm["diagnostics"]["by_class"].items():
                cb_rows.append({
                    "sample_id": s["sample_id"], "condition": s["executed_condition"],
                    "variant": v, "semantic_label": lbl, **st,
                })
    with (report_dir / "class-breakdown.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cb_rows[0].keys()))
        w.writeheader()
        w.writerows(cb_rows)

    # 5. configuration.csv & reproducibility.csv
    cfg_rows = [
        {"section": "protocol", "key": "protocol_version", "value": cfg["protocol_version"]},
        {"section": "protocol", "key": "r6_config_sha256", "value": cfg_sha},
        {"section": "r61_sky", "key": "erosion_radius_px", "value": cfg["r61_sky"]["erosion_radius_px"]},
        {"section": "r61_sky", "key": "strength_scale", "value": cfg["r61_sky"]["strength_scale"]},
        {"section": "r61_sky", "key": "b_ratio_bound", "value": cfg["r61_sky"]["b_ratio_bound"]},
        {"section": "r61_sky", "key": "c_ratio_bound", "value": cfg["r61_sky"]["c_ratio_bound"]},
        {"section": "r62_albedo", "key": "checkpoint_id", "value": cfg["r62_albedo"]["checkpoint_id"]},
        {"section": "r62_albedo", "key": "checkpoint_revision", "value": cfg["r62_albedo"]["checkpoint_revision"]},
        {"section": "r62_albedo", "key": "pass_name", "value": cfg["r62_albedo"]["pass_name"]},
        {"section": "r62_albedo", "key": "denoising_steps", "value": cfg["r62_albedo"]["denoising_steps"]},
        {"section": "r62_albedo", "key": "num_frames", "value": cfg["r62_albedo"]["num_frames"]},
        {"section": "r62_albedo", "key": "sigma_fine_px", "value": cfg["r62_albedo"]["sigma_fine_px"]},
        {"section": "r62_albedo", "key": "sigma_local_factor", "value": cfg["r62_albedo"]["sigma_local_factor"]},
        {"section": "r62_albedo", "key": "attenuation_scale", "value": cfg["r62_albedo"]["attenuation_scale"]},
        {"section": "r62_albedo", "key": "d_ratio_bound", "value": cfg["r62_albedo"]["d_ratio_bound"]},
        {"section": "combiner", "key": "a_ratio_bound", "value": cfg["combiner"]["a_ratio_bound"]},
        {"section": "combiner", "key": "l_luminance_bounds", "value": str(cfg["combiner"]["l_luminance_bounds"])},
        {"section": "r64_evidence", "key": "min_region_fraction", "value": cfg["r64_photometric_evidence"]["min_region_fraction"]},
        {"section": "r64_evidence", "key": "controls_min_max", "value": f"{cfg['r64_photometric_evidence']['controls_min']}/{cfg['r64_photometric_evidence']['controls_max']}"},
        {"section": "r64_evidence", "key": "control_quantile", "value": cfg["r64_photometric_evidence"]["control_quantile"]},
        {"section": "r64_evidence", "key": "threshold_floor", "value": cfg["r64_photometric_evidence"]["threshold_floor"]},
    ]
    with (report_dir / "configuration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "key", "value"])
        w.writeheader()
        w.writerows(cfg_rows)

    rep_rows = []
    for rec in records:
        s = rec["sample"]
        rep_rows.append({
            "sample_id": s["sample_id"], "source_id": s["source_id"], "condition": s["executed_condition"],
            "r42_expected_pixel_hash": rec["r42_expected_pixel_hash"],
            "r60_pixel_hash": rec["variants"]["R6.0"]["output_pixel_hash"],
            "r60_bit_exact": rec["r42_expected_pixel_hash"] == rec["variants"]["R6.0"]["output_pixel_hash"],
            "albedo_pixel_hash": rec["albedo"]["albedo_native_pixel_hash"],
            "r63_pixel_hash": rec["variants"]["R6.3"]["output_pixel_hash"],
            "r64_pixel_hash": rec["variants"]["R6.4"]["output_pixel_hash"],
            "uniform_pixel_hash": rec["variants"]["R6.4-Uniform"]["output_pixel_hash"],
            "lstar_pixel_hash": rec["variants"].get("R6.3-Lstar", {}).get("output_pixel_hash", ""),
        })
    with (report_dir / "reproducibility.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)

    # 6. Interactive HTML Gallery with Slider + Blind Mode (fixed seed) + Reveal ID
    notes = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            notes = {r["sample_id"]: r.get("observation", "") for r in csv.DictReader(f)}

    rng_blind = random.Random(int(cfg["blind_review_seed"]))
    js_slots = {}
    cards = []
    for rec in records:
        s = rec["sample"]
        sid = s["sample_id"]
        cond = s["executed_condition"]
        files = manifest["slots"][sid]
        cand_variants = [v for v in ("R6.0", "R6.1", "R6.2", "R6.3", "R6.4", "R6.4-Uniform", "R6.3-Lstar") if v in files]
        shuffled = list(cand_variants)
        rng_blind.shuffle(shuffled)
        blind_map = {f"Option {chr(65 + i)}": v for i, v in enumerate(shuffled)}

        js_slots[sid] = {
            "source_id": s["source_id"], "group": s["group"], "condition": cond,
            "files": files, "blind_order": blind_map,
        }
        v0 = rec["variants"]["R6.0"]
        v3 = rec["variants"]["R6.3"]
        v4 = rec["variants"]["R6.4"]
        tiles = []
        for k in ["X", "T"] + cand_variants + ["KLR", "Albedo", "Shading", "Illum_R63", "Gate_Light", "Gate_Color"]:
            if k not in files:
                continue
            tiles.append(
                f'<figure class="tile"><a href="{escape(files[k])}" class="open-native" data-slot="{sid}" data-key="{k}">'
                f'<img src="{escape(files[k])}" alt="{sid} {k}" loading="lazy"></a>'
                f'<figcaption>{escape(k)}</figcaption></figure>'
            )
        note_html = f'<p class="note"><strong>Agent review:</strong> {escape(notes[sid])}</p>' if notes.get(sid) else ""
        cards.append(
            f'<section class="card" data-cond="{cond}" data-id="{sid}">'
            f'<div class="card-head"><h3>{sid} · {escape(s["source_id"])} <span class="badge">{cond}</span> <span class="badge">{s["group"]}</span></h3>'
            f'<div class="meta">M={rec["coverage"]["M_fraction"]*100:.1f}% · P={rec["coverage"]["P_fraction"]*100:.1f}% · '
            f'b={rec["sky"]["b"]:+.4f} · DINO(R6.0/6.3/6.4)={v0["dino_cosine"]:.4f}/{v3["dino_cosine"]:.4f}/{v4["dino_cosine"]:.4f} '
            f'· <button class="btn-slider" data-slot="{sid}">Slider 1536×662</button> '
            f'<button class="btn-blind" data-slot="{sid}">Blind Review</button></div></div>'
            f'<div class="grid">{"".join(tiles)}</div>{note_html}</section>'
        )

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>GeoCERA Phase 5 Round 6 — Evidence-Guided Scene Relighting (A/C)</title>
<style>
body{{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#0e131d;color:#e6edf7}}
header{{padding:18px 24px;background:#141c2b;border-bottom:1px solid #26344d;position:sticky;top:0;z-index:20}}
h1{{margin:0 0 6px;font-size:20px}} .sub{{font-size:13px;color:#9eb3cf}}
.controls{{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}}
button{{background:#1e2c44;color:#e6edf7;border:1px solid #354b70;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px}}
button.active,button:hover{{background:#2e5aa8;border-color:#5a8be0}}
main{{padding:18px 24px;display:flex;flex-direction:column;gap:20px}}
.card{{background:#151d2c;border:1px solid #26344d;border-radius:10px;padding:14px}}
.card-head{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px}}
.card-head h3{{margin:0;font-size:15px}} .badge{{background:#253754;padding:2px 7px;border-radius:4px;font-size:12px}}
.meta{{font-size:12px;color:#a8bdd8}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:8px}}
.tile{{margin:0;background:#0c1018;border:1px solid #223048;border-radius:6px;overflow:hidden}}
.tile img{{width:100%;display:block;aspect-ratio:1536/662;object-fit:cover}}
.tile figcaption{{padding:4px 7px;font-size:11px;color:#c7d6ec;text-align:center}}
.note{{margin:10px 0 0;font-size:12.5px;color:#cbd8ea;background:#101724;padding:8px 10px;border-left:3px solid #4c86e8}}
.modal{{display:none;position:fixed;inset:0;background:rgba(5,8,14,.94);z-index:100;padding:18px;overflow:auto}}
.modal.open{{display:block}}
.mbar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}}
.slider-wrap{{position:relative;max-width:1536px;margin:0 auto;overflow:hidden;border:1px solid #384e73;user-select:none}}
.slider-wrap img{{display:block;width:100%;height:auto}}
.slider-top{{position:absolute;inset:0;overflow:hidden;width:50%;border-right:2px solid #ffd54f}}
.slider-top img{{width:100%;max-width:none}}
input[type=range]{{width:100%;max-width:1536px;display:block;margin:8px auto}}
select{{background:#1c2940;color:#eef4ff;border:1px solid #3a5178;padding:5px 8px;border-radius:5px}}
.blind-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:12px;max-width:1540px;margin:0 auto}}
.blind-card{{background:#141c2b;border:1px solid #2a3a57;border-radius:8px;padding:8px}}
.blind-card img{{width:100%;display:block}}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 Round 6 — Evidence-Guided Scene Relighting (20 Locked A/C Slots)</h1>
  <div class="sub">Native 1536×662 · R6.0 (R4.2) · R6.1 (Sky) · R6.2 (DiffusionRenderer Albedo) · R6.3 (R6.1+R6.2) · R6.4 (StreetCLIP Gate) · Counterfactuals: R6.4-Uniform &amp; R6.3-Lstar (C only) · Blind seed={cfg['blind_review_seed']}</div>
  <div class="controls">
    <button class="flt active" data-flt="ALL">All (20)</button>
    <button class="flt" data-flt="A">Condition A — Overcast (10)</button>
    <button class="flt" data-flt="C">Condition C — Twilight (10)</button>
  </div>
</header>
<main>{"".join(cards)}</main>

<div id="sliderModal" class="modal">
  <div class="mbar">
    <strong id="sTitle"></strong>
    <label>Left: <select id="selL"></select></label>
    <label>Right: <select id="selR"></select></label>
    <button id="btnZoom">Toggle 1:1 Native (1536px)</button>
    <button id="btnCloseS">Close</button>
  </div>
  <div id="sWrap" class="slider-wrap">
    <img id="imgR" src=""><div id="sTop" class="slider-top"><img id="imgL" src=""></div>
  </div>
  <input id="sRange" type="range" min="0" max="100" value="50">
</div>

<div id="blindModal" class="modal">
  <div class="mbar">
    <strong id="bTitle"></strong>
    <button id="btnReveal">Reveal Variant IDs</button>
    <button id="btnCloseB">Close</button>
  </div>
  <div id="bGrid" class="blind-grid"></div>
</div>

<script>
const SLOTS = {json.dumps(js_slots)};
document.querySelectorAll('.flt').forEach(btn => btn.onclick = () => {{
  document.querySelectorAll('.flt').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  const f = btn.dataset.flt;
  document.querySelectorAll('.card').forEach(c => c.style.display = (f === 'ALL' || c.dataset.cond === f) ? '' : 'none');
}});
const sModal = document.getElementById('sliderModal'), selL = document.getElementById('selL'), selR = document.getElementById('selR');
const imgL = document.getElementById('imgL'), imgR = document.getElementById('imgR'), sTop = document.getElementById('sTop'), sRange = document.getElementById('sRange');
let curSlot = null, zoomed = false;
function syncSlider() {{
  const w = imgR.clientWidth; imgL.style.width = w + 'px'; sTop.style.width = (sRange.value) + '%';
}}
function openSlider(sid, leftKey='R6.0', rightKey='R6.4') {{
  curSlot = sid; const s = SLOTS[sid];
  document.getElementById('sTitle').textContent = sid + ' · ' + s.source_id + ' (' + s.condition + ')';
  selL.innerHTML = ''; selR.innerHTML = '';
  Object.keys(s.files).forEach(k => {{
    selL.add(new Option(k, k, false, k === leftKey));
    selR.add(new Option(k, k, false, k === rightKey));
  }});
  imgL.src = s.files[selL.value]; imgR.src = s.files[selR.value];
  sRange.value = 50; sModal.classList.add('open');
  imgR.onload = syncSlider; setTimeout(syncSlider, 80);
}}
selL.onchange = () => {{ imgL.src = SLOTS[curSlot].files[selL.value]; }};
selR.onchange = () => {{ imgR.src = SLOTS[curSlot].files[selR.value]; }};
sRange.oninput = syncSlider;
window.onresize = syncSlider;
document.getElementById('btnZoom').onclick = () => {{
  zoomed = !zoomed;
  document.getElementById('sWrap').style.maxWidth = zoomed ? 'none' : '1536px';
  imgR.style.width = zoomed ? '1536px' : '100%';
  setTimeout(syncSlider, 40);
}};
document.getElementById('btnCloseS').onclick = () => sModal.classList.remove('open');
document.querySelectorAll('.btn-slider').forEach(b => b.onclick = () => openSlider(b.dataset.slot, 'R6.0', 'R6.4'));
document.querySelectorAll('.open-native').forEach(a => a.onclick = e => {{ e.preventDefault(); openSlider(a.dataset.slot, 'R6.0', a.dataset.key); }});

const bModal = document.getElementById('blindModal'), bGrid = document.getElementById('bGrid');
let bRevealed = false, bSlot = null;
function renderBlind() {{
  const s = SLOTS[bSlot];
  bGrid.innerHTML = '<div class="blind-card"><strong>Reference: Original X</strong><img src="' + s.files.X + '"></div>';
  Object.entries(s.blind_order).forEach(([opt, v]) => {{
    const label = bRevealed ? (opt + ' → ' + v) : opt;
    bGrid.innerHTML += '<div class="blind-card"><strong>' + label + '</strong><img src="' + s.files[v] + '"></div>';
  }});
}}
document.querySelectorAll('.btn-blind').forEach(b => b.onclick = () => {{
  bSlot = b.dataset.slot; bRevealed = false;
  document.getElementById('bTitle').textContent = 'Blind Review · ' + bSlot + ' (fixed seed {cfg["blind_review_seed"]})';
  renderBlind(); bModal.classList.add('open');
}});
document.getElementById('btnReveal').onclick = () => {{ bRevealed = !bRevealed; renderBlind(); }};
document.getElementById('btnCloseB').onclick = () => bModal.classList.remove('open');
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Published Round 6 CSVs & interactive gallery ({len(records)} slots) -> {report_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("--r6-config", required=True)
    pe.add_argument("--run-root", required=True)
    pe.add_argument("--out", required=True)
    pe.set_defaults(func=cmd_export)

    pp = sub.add_parser("publish")
    pp.add_argument("--r6-config", required=True)
    pp.add_argument("--report-dir", required=True)
    pp.set_defaults(func=cmd_publish)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
