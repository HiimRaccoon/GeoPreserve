"""Export Round-5 native 1536x662 gallery, fixed-scale Light-only heatmaps, highlights, CSVs, and interactive HTML."""

import argparse
import csv
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from refinement_round3_gallery import (
    NATIVE_SIZE,
    SHA,
    _compose_highlight,
    _draw_colorbar,
    _grid_avg,
    _load_font,
    _mean_std,
    _save_jpeg,
    render_strength_rgb,
)

PRIORITY_IDS = ("B03", "B04", "B08", "B09", "D02", "D04", "D05", "D06", "D08", "D10")
R5_CONDITIONS = ("B", "D")


def render_ratio_heatmap(h_clip, caps, ui_mask, vmin=0.80, vmax=1.20):
    """Fixed-scale diverging blue (0.80) - white (1.00) - red (1.20) heatmap on L; dark slate outside L."""
    h, w = h_clip.shape
    out = np.full((h, w, 3), (24, 32, 46), dtype=np.uint8)
    light = (caps == 1) & ~ui_mask
    if not light.any():
        return out
    t = np.clip((h_clip[light] - 1.0) / ((vmax - vmin) * 0.5), -1.0, 1.0)
    r = np.where(t >= 0, 255.0, 255.0 * (1.0 + t))
    g = 255.0 * (1.0 - np.abs(t))
    b = np.where(t <= 0, 255.0, 255.0 * (1.0 - t))
    out[light, 0] = np.clip(np.rint(r), 0, 255).astype(np.uint8)
    out[light, 1] = np.clip(np.rint(g), 0, 255).astype(np.uint8)
    out[light, 2] = np.clip(np.rint(b), 0, 255).astype(np.uint8)
    # Mark INPAINT (R) lightly in charcoal-teal so R-L boundary is clearly visible
    out[(caps == 2) & ~ui_mask] = (14, 42, 48)
    return out


def render_abs_diff_heatmap(final_rgb, base_rgb, caps, ui_mask, vmax_rgb=25.0):
    """Fixed-scale inferno-like heatmap for mean(|Final - T|) across RGB in [0, vmax_rgb] strictly on L."""
    h, w = caps.shape
    out = np.full((h, w, 3), (20, 26, 38), dtype=np.uint8)
    light = (caps == 1) & ~ui_mask
    if not light.any():
        return out
    diff = np.abs(final_rgb[light].astype(np.float32) - base_rgb[light].astype(np.float32)).mean(axis=-1)
    t = np.clip(diff / float(vmax_rgb), 0.0, 1.0)
    # Fixed perceptual ramp: dark indigo -> magenta -> orange -> bright yellow (never auto-scaled!)
    stops_x = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    stops_r = np.array([15, 110, 205, 248, 255], dtype=np.float32)
    stops_g = np.array([18, 25, 65, 165, 245], dtype=np.float32)
    stops_b = np.array([42, 128, 88, 35, 140], dtype=np.float32)
    out[light, 0] = np.rint(np.interp(t, stops_x, stops_r)).astype(np.uint8)
    out[light, 1] = np.rint(np.interp(t, stops_x, stops_g)).astype(np.uint8)
    out[light, 2] = np.rint(np.interp(t, stops_x, stops_b)).astype(np.uint8)
    out[(caps == 2) & ~ui_mask] = (14, 42, 48)
    return out


def render_light_mask_overlay(base_rgb, caps, ui_mask):
    """Highlight L (yellow), R (cyan), K (dimmed original) for clear Light-only mask visualization."""
    out = (base_rgb.astype(np.float32) * 0.45).astype(np.uint8)
    l_mask = (caps == 1) & ~ui_mask
    r_mask = (caps == 2) & ~ui_mask
    out[l_mask] = np.clip(base_rgb[l_mask].astype(np.float32) * 0.4 + np.array([250, 205, 45]) * 0.6, 0, 255).astype(np.uint8)
    out[r_mask] = np.clip(base_rgb[r_mask].astype(np.float32) * 0.4 + np.array([50, 200, 225]) * 0.6, 0, 255).astype(np.uint8)
    return out


def _draw_diverging_colorbar(draw, x, y, w, h, label_left="0.80 (clip)", label_mid="1.00 (no change)", label_right="1.20 (clip)"):
    font = _load_font(14)
    for dx in range(w):
        t = (dx / max(1, w - 1)) * 2.0 - 1.0
        r = int(255 if t >= 0 else 255 * (1.0 + t))
        g = int(255 * (1.0 - abs(t)))
        b = int(255 if t <= 0 else 255 * (1.0 - t))
        draw.line([(x + dx, y), (x + dx, y + h)], fill=(r, g, b))
    draw.rectangle([x, y, x + w, y + h], outline="#8ea6c2")
    draw.text((x, y + h + 4), label_left, fill="#9bd0ff", font=font)
    draw.text((x + w // 2 - 60, y + h + 4), label_mid, fill="#ffffff", font=font)
    draw.text((x + w - 85, y + h + 4), label_right, fill="#ffb3b3", font=font)


def _draw_diff_colorbar(draw, x, y, w, h, vmax_rgb=25.0):
    font = _load_font(14)
    stops_x = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    stops_r = np.array([15, 110, 205, 248, 255], dtype=np.float32)
    stops_g = np.array([18, 25, 65, 165, 245], dtype=np.float32)
    stops_b = np.array([42, 128, 88, 35, 140], dtype=np.float32)
    for dx in range(w):
        t = dx / max(1, w - 1)
        r = int(np.interp(t, stops_x, stops_r))
        g = int(np.interp(t, stops_x, stops_g))
        b = int(np.interp(t, stops_x, stops_b))
        draw.line([(x + dx, y), (x + dx, y + h)], fill=(r, g, b))
    draw.rectangle([x, y, x + w, y + h], outline="#8ea6c2")
    draw.text((x, y + h + 4), "0.0 RGB", fill="#c8d8eb", font=font)
    draw.text((x + w // 2 - 36, y + h + 4), f"{vmax_rgb/2:.1f} RGB", fill="#ffd28a", font=font)
    draw.text((x + w - 90, y + h + 4), f">= {vmax_rgb:.0f} RGB (fixed)", fill="#fff59d", font=font)


def _compose_r5_board(key, route, imgs, metrics, r5_variants):
    """2x4 overview board comparing Original, T, R5.0..R5.4 (+ R5.5 or Strength R5.2)."""
    pw, ph = 620, 267
    pad, hdr_h, lbl_h = 12, 68, 26
    w = pad * 5 + pw * 4
    h = hdr_h + 2 * (lbl_h + ph + pad) + pad
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(22), _load_font(15), _load_font(15)

    cond = route["executed_condition"]
    draw.text(
        (pad, 8),
        f"{key} · {route['source_id']} | cond {cond} ({route['group']}, gain {route['gain']:.2f}, "
        f"road_R={'YES' if metrics['R5.0']['road_strength_diagnostics']['has_road_inpaint'] else 'NO'})",
        fill="#ffffff", font=f_title,
    )
    dino_s = " / ".join(f"{v}:{metrics[v]['dino_cosine']:.3f}" for v in r5_variants)
    lp_s = " / ".join(f"{v}:{metrics[v]['lpips_T_B3']:.3f}" for v in r5_variants)
    draw.text((pad, 38), f"DINO [{dino_s}]   |   LPIPS(T) [{lp_s}]", fill="#a5dcff", font=f_sub)

    if "R5.5" in r5_variants:
        panels = [
            ("Original", imgs["Original"]),
            ("T (Exposure Only)", imgs["T"]),
            (f"R5.0 (R4.2 · r=0.35, cfg={metrics['R5.0']['cfg']:.1f})", imgs["R5.0"]),
            (f"R5.1 (Road 0.45, cfg={metrics['R5.1']['cfg']:.1f})", imgs["R5.1"]),
            (f"R5.2 (Road 0.55, cfg={metrics['R5.2']['cfg']:.1f})", imgs["R5.2"]),
            (f"R5.3 (CFG {metrics['R5.3']['cfg']:.1f}, r=0.35)", imgs["R5.3"]),
            (f"R5.4 (CFG {metrics['R5.4']['cfg']:.1f}, r=0.35)", imgs["R5.4"]),
            (f"R5.5 (Combined r={metrics['R5.5']['road_max']:.2f}, cfg={metrics['R5.5']['cfg']:.1f})", imgs["R5.5"]),
        ]
    else:
        panels = [
            ("Original", imgs["Original"]),
            (f"R5.0 (R4.2 · r=0.35, cfg={metrics['R5.0']['cfg']:.1f})", imgs["R5.0"]),
            (f"R5.1 (Road 0.45, cfg={metrics['R5.1']['cfg']:.1f})", imgs["R5.1"]),
            (f"R5.2 (Road 0.55, cfg={metrics['R5.2']['cfg']:.1f})", imgs["R5.2"]),
            ("T (Exposure Only)", imgs["T"]),
            (f"R5.3 (CFG {metrics['R5.3']['cfg']:.1f}, r=0.35)", imgs["R5.3"]),
            (f"R5.4 (CFG {metrics['R5.4']['cfg']:.1f}, r=0.35)", imgs["R5.4"]),
            ("Strength Map R5.2 (road max 0.55)", imgs["S_R52"]),
        ]

    for idx, (label, arr) in enumerate(panels):
        c, r = idx % 4, idx // 4
        x = pad + c * (pw + pad)
        y = hdr_h + r * (lbl_h + ph + pad)
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 8, y + 4), label, fill="#ecf3ff", font=f_lbl)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))
    return canvas


def _compose_light_only_sheet(key, route, imgs, lo_g0, lo_r50):
    """3x4 Light-only diagnostic sheet comparing G0 vs R5.0 (R4.2) with fixed-scale colorbars."""
    pw, ph = 560, 241
    pad, hdr_h, lbl_h, bar_h = 12, 72, 26, 62
    w = pad * 5 + pw * 4
    h = hdr_h + 3 * (lbl_h + ph + pad) + bar_h
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(22), _load_font(15), _load_font(14)

    pw_g0 = lo_g0["summary"]["pixel_weighted"] or {}
    pw_50 = lo_r50["summary"]["pixel_weighted"] or {}
    g0_mad = (pw_g0.get("ratio_stats") or {}).get("clipped", {}).get("mad_from_1", 0.0)
    r50_mad = (pw_50.get("ratio_stats") or {}).get("clipped", {}).get("mad_from_1", 0.0)
    g0_rgb = pw_g0.get("rgb_diff_final_vs_T", 0.0)
    r50_rgb = pw_50.get("rgb_diff_final_vs_T", 0.0)
    l_pct = lo_r50["summary"]["light_image_fraction"] * 100.0

    draw.text(
        (pad, 8),
        f"{key} · {route['source_id']} ({route['executed_condition']}, L={l_pct:.1f}% img) — Light-only Diagnostics: G0 vs R5.0 (R4.2)",
        fill="#ffffff", font=f_title,
    )
    draw.text(
        (pad, 38),
        f"G0: mean|h-1|={g0_mad:.4f}, mean|Final-T|={g0_rgb:.2f} RGB   |   "
        f"R5.0 (R4.2): mean|h-1|={r50_mad:.5f}, mean|Final-T|={r50_rgb:.3f} RGB   |   Fixed scales: h in [0.80,1.20], |Final-T| in [0,25]",
        fill="#ffd98a", font=f_sub,
    )

    panels = [
        # Row 0: Shared references
        ("Original", imgs["Original"]),
        ("Exposure Only T (b_a)", imgs["T"]),
        ("Mask Overlay (Yellow=L, Cyan=R, Dim=K)", imgs["L_Mask"]),
        ("G0 Proposal (E = L U R edited)", imgs["G0_Prop"]),
        # Row 1: G0 Light-only
        ("G0 Final Synthetic", imgs["G0"]),
        ("G0 Counterfactual (h_i = 1)", imgs["CF_G0"]),
        ("G0 Illumination Ratio h_i [0.80..1.20]", imgs["H_G0"]),
        ("G0 |Final - T| on L [0..25 RGB]", imgs["D_G0"]),
        # Row 2: R5.0 (R4.2) Light-only
        ("R5.0 (R4.2) Final Synthetic", imgs["R5.0"]),
        ("R5.0 Counterfactual (h_i = 1)", imgs["CF_R50"]),
        ("R5.0 Illumination Ratio h_i [0.80..1.20]", imgs["H_R50"]),
        ("R5.0 |Final - T| on L [0..25 RGB]", imgs["D_R50"]),
    ]
    for idx, (label, arr) in enumerate(panels):
        c, r = idx % 4, idx // 4
        x = pad + c * (pw + pad)
        y = hdr_h + r * (lbl_h + ph + pad)
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 8, y + 5), label, fill="#ecf3ff", font=f_lbl)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))

    half_w = (w - 3 * pad) // 2
    by = h - bar_h + 10
    _draw_diverging_colorbar(draw, pad, by, half_w, 16)
    _draw_diff_colorbar(draw, pad * 2 + half_w, by, half_w, 16, vmax_rgb=25.0)
    return canvas


def _build_r5_highlight(key, route, imgs, metrics, r5_variants):
    """Priority highlight with 2x2 full native 1536x662 + 4x 1:1 road/lighting crops."""
    crops_box = {
        "B03": (342, 662, 340, 1080),
        "B04": (342, 662, 220, 960),
        "B08": (342, 662, 160, 900),
        "B09": (342, 662, 300, 1040),
        "D02": (342, 662, 380, 1120),
        "D04": (342, 662, 200, 940),
        "D05": (342, 662, 420, 1160),
        "D06": (120, 440, 380, 1120),
        "D08": (160, 480, 280, 1020),
        "D10": (60, 380, 560, 1300),
    }
    y0, y1, x0, x1 = crops_box[key]
    cond = route["executed_condition"]
    has_rd = metrics["R5.0"]["road_strength_diagnostics"]["has_road_inpaint"]
    top_variants = ["R5.0", "R5.1", "R5.2", "R5.4"] if has_rd else ["R5.0", "R5.3", "R5.4", "T"]
    if "R5.5" in r5_variants:
        top_variants = ["R5.0", "R5.2", "R5.4", "R5.5"]

    def _lbl(v):
        if v == "T":
            return "T · Exposure Only"
        m = metrics[v]
        return f"{v} (r={m['road_max']:.2f}, cfg={m['cfg']:.1f}, DINO={m['dino_cosine']:.3f})"

    title = f"{key} · {route['source_id']} ({route['group']} | cond {cond} | road_R={'YES' if has_rd else 'NO'}) — Round 5 Calibration"
    subtitle = "So sánh native 1536×662 (trên) và cận cảnh 1:1 mặt đường / ánh sáng (dưới) giữa baseline R5.0 (R4.2) và các cấu hình Road Strength / CFG."
    top_panels = [(_lbl(v) + " [1536×662]", imgs[v]) for v in top_variants]
    bot_crops = [(_lbl(v) + " [1:1]", imgs[v][y0:y1, x0:x1]) for v in top_variants]
    return _compose_highlight(title, subtitle, top_panels, bottom_crops=bot_crops)


def _compact_metric_r5(rec):
    g = rec.get("grid", {})
    rd = rec.get("road", {})
    rd_r = rd.get("R", {}) if isinstance(rd, dict) else {}
    g_near = _grid_avg(g, "B3_near") if isinstance(g, dict) else None
    t_lap = rd_r.get("T")
    b3_lap = rd_r.get("B3")
    st = rec.get("active_steps_summary") or {}
    by_lbl = st.get("by_label") or {}
    rd_diag = rec.get("road_strength_diagnostics") or {}
    road_steps = by_lbl["road"]["mean_steps"] if "road" in by_lbl else None
    return {
        "variant": rec.get("variant", "G0"),
        "road_max": rec.get("road_max"),
        "cfg": rec.get("cfg"),
        "depth_scale": rec.get("depth_scale"),
        "output_pixel_hash": rec["output_pixel_hash"],
        "keep_pixel_error": rec["keep_pixel_error"],
        "runtime_seconds": rec.get("runtime_seconds"),
        "peak_allocated_bytes": rec.get("peak_allocated_bytes"),
        "reused_proposal": rec.get("reused_proposal"),
        "same_s_as_r50": rec.get("same_s_as_r50"),
        "has_road_inpaint": rd_diag.get("has_road_inpaint", int(rd_r.get("pixels", 0)) > 0),
        "strength_changed_vs_r50": rd_diag.get("strength_changed_vs_r50", False),
        "latent_active_steps": st.get("latent_active_steps", (rec.get("observed") or {}).get("active_steps")),
        "inpaint_mean_steps": st.get("inpaint_mean_steps"),
        "road_mean_steps": road_steps,
        "lpips_original_B3": rec["lpips_original_B3"],
        "lpips_T_B3": rec["lpips_T_B3"],
        "lpips_proposal_B3": rec.get("lpips_proposal_B3"),
        "lpips_G0_B3": rec.get("lpips_G0_B3", 0.0),
        "lpips_R50_B3": rec.get("lpips_R50_B3", 0.0 if rec.get("variant") == "R5.0" else None),
        "dino_cosine": rec["dino_cosine"],
        "depth_consistency": rec["depth_consistency"],
        "grid_residual_near": g_near,
        "road_R_lap": b3_lap,
        "road_T_lap": t_lap,
        "road_texture_ratio": (b3_lap / t_lap) if (b3_lap is not None and t_lap) else None,
        "road_inpaint_pixels": int(rd_r.get("pixels", 0)),
    }


def export_round5(args):
    """Run on UIT h200node01 (CPU-only): export verified native 1536x662 JPEGs, boards, highlights, light-only sheets, and staged JSONs."""
    from geocera.generation.color import reference
    from geocera.generation.policy import permissions
    from geocera.generation.runner import LockedSources, pixel_hash, read_png

    sample_bytes = args.sample.read_bytes()
    if hashlib.sha256(sample_bytes).hexdigest() != SHA:
        raise ValueError("Sample lock SHA-256 mismatch")
    sample = [json.loads(line) for line in sample_bytes.splitlines()
              if line.strip() and json.loads(line)["executed_condition"] in R5_CONDITIONS]
    if len(sample) != 20:
        raise ValueError(f"Expected 20 B/D slots, found {len(sample)}")

    r5_variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    data = LockedSources(args)

    for sub in ("native", "boards", "highlights", "light-only", "staged"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    manifest = {"native_size": list(NATIVE_SIZE), "variants": r5_variants, "missing": [], "slots": {}, "highlights": {}}
    total_written = 0

    for route in sample:
        key = route["sample_id"]
        code = route["executed_condition"]
        origin, regions, masks, protected, ui = data.source(route["source_id"])
        shape = origin.shape[:2]
        if (shape[1], shape[0]) != NATIVE_SIZE:
            raise ValueError(f"Unexpected native size for {key}: {shape}")
        t_rgb = reference(origin, route["gain"], ui)
        caps = permissions(regions, masks, protected, "B3", code)

        g0_dir = args.baseline / "run" / "B3" / key
        g0_rec = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        g0_arr = read_png(g0_dir / "synthetic.png", shape)
        g0_prop = read_png(g0_dir / "proposal.png", shape)
        if pixel_hash(origin) != route["source_hash"] or pixel_hash(t_rgb) != g0_rec["T_pixel_hash"]:
            raise ValueError(f"Source or T pixel hash mismatch for {key}")

        g0_lo = json.loads((args.round5 / "G0_light_only" / "light_only" / f"{key}.json").read_text())
        g0_cf = read_png(args.round5 / "G0_light_only" / "run" / "B3" / key / "counterfactual_h1.png", shape)
        g0_hclip = np.load(args.round5 / "G0_light_only" / "run" / "B3" / key / "h_clip.npy")

        vae_lo = None
        vae_path = args.round5 / "VAE_only" / "light_only" / f"{key}.json"
        if vae_path.exists():
            vae_lo = json.loads(vae_path.read_text())

        imgs = {
            "Original": origin,
            "T": t_rgb,
            "G0": g0_arr,
            "G0_Prop": g0_prop,
            "CF_G0": g0_cf,
            "L_Mask": render_light_mask_overlay(t_rgb, caps, ui),
            "H_G0": render_ratio_heatmap(g0_hclip, caps, ui),
            "D_G0": render_abs_diff_heatmap(g0_arr, t_rgb, caps, ui),
        }
        metrics = {"G0": g0_rec}
        light_only = {"G0": g0_lo}
        if vae_lo is not None:
            light_only["VAE_only"] = vae_lo
        road_diags = {}

        for v in r5_variants:
            m_path = args.round5 / v / "metrics" / f"{key}.json"
            lo_path = args.round5 / v / "light_only" / f"{key}.json"
            v_dir = args.round5 / v / "run" / "B3" / key
            png_path = v_dir / "synthetic.png"
            s_path = v_dir / "strength.npy"
            h_path = v_dir / "h_clip.npy"
            cf_path = v_dir / "counterfactual_h1.png"
            if not all(p.exists() for p in (m_path, lo_path, png_path, s_path, h_path, cf_path)):
                manifest["missing"].append({"sample_id": key, "variant": v})
                continue
            rec = json.loads(m_path.read_text())
            arr = read_png(png_path, shape)
            if pixel_hash(arr) != rec["output_pixel_hash"]:
                raise ValueError(f"Output pixel hash mismatch: {key} {v}")
            imgs[v] = arr
            metrics[v] = rec
            light_only[v] = json.loads(lo_path.read_text())
            road_diags[v] = rec.get("road_strength_diagnostics")
            if v in ("R5.0", "R5.1", "R5.2"):
                imgs[f"S_{v.replace('.', '')}"] = render_strength_rgb(np.load(s_path), caps)
            if v == "R5.0":
                imgs["CF_R50"] = read_png(cf_path, shape)
                imgs["H_R50"] = render_ratio_heatmap(np.load(h_path), caps, ui)
                imgs["D_R50"] = render_abs_diff_heatmap(arr, t_rgb, caps, ui)

        # Save native 1536x662 JPEGs with bit-exact dedup
        slot_files = {}
        base_exports = ["Original", "T", "G0", "R5.0", "S_R50", "H_G0", "H_R50", "D_G0", "D_R50", "CF_R50"]
        for name in base_exports:
            rel = f"native/{key}/{name}.jpg"
            sha, size = _save_jpeg(imgs[name], args.out / rel, quality=88)
            slot_files[name] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        # Dedup R5.1..R5.5 images and S_R51/S_R52 strength maps
        for v in [x for x in r5_variants if x != "R5.0"]:
            dup_of = None
            for prev in r5_variants:
                if prev == v:
                    break
                if prev in slot_files and np.array_equal(imgs[v], imgs[prev]):
                    dup_of = slot_files[prev]["dedup_of"] or prev
                    slot_files[v] = {**slot_files[prev], "dedup_of": dup_of}
                    break
            if dup_of is None:
                rel = f"native/{key}/{v}.jpg"
                sha, size = _save_jpeg(imgs[v], args.out / rel, quality=88)
                slot_files[v] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                total_written += 1

        for sv, ref_v in (("S_R51", "S_R50"), ("S_R52", "S_R50")):
            if sv in imgs:
                if np.array_equal(imgs[sv], imgs[ref_v]):
                    slot_files[sv] = {**slot_files[ref_v], "dedup_of": ref_v}
                else:
                    rel = f"native/{key}/{sv}.jpg"
                    sha, size = _save_jpeg(imgs[sv], args.out / rel, quality=88)
                    slot_files[sv] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                    total_written += 1

        manifest["slots"][key] = slot_files

        # Board & Light-only diagnostic sheet for all 20 slots
        board = _compose_r5_board(key, route, imgs, metrics, r5_variants)
        _save_jpeg(board, args.out / f"boards/{key}.jpg", quality=86)

        lo_sheet = _compose_light_only_sheet(key, route, imgs, light_only["G0"], light_only["R5.0"])
        _save_jpeg(lo_sheet, args.out / f"light-only/light-only-{key}.jpg", quality=88)

        if key in PRIORITY_IDS:
            hl = _build_r5_highlight(key, route, imgs, metrics, r5_variants)
            rel_hl = f"highlights/highlight-{key}.jpg"
            sha_hl, size_hl = _save_jpeg(hl, args.out / rel_hl, quality=90)
            manifest["highlights"][key] = {
                "path": rel_hl, "width": hl.size[0], "height": hl.size[1], "sha256": sha_hl, "bytes": size_hl,
            }

        staged = {
            "sample": {
                **{k: route[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group",
                                         "gain", "executed_condition", "noise_seed")},
                "has_road_inpaint": bool(metrics["R5.0"]["road_strength_diagnostics"]["has_road_inpaint"]),
            },
            "variants": {v: _compact_metric_r5(metrics[v]) for v in ["G0", *r5_variants]},
            "road_diagnostics": road_diags,
            "light_only": light_only,
        }
        (args.out / "staged" / f"{key}.json").write_text(
            json.dumps(staged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Exported Round-5 native/boards/light-only for {key}", flush=True)

    (args.out / "native-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE: wrote {total_written} native 1536x662 JPEGs + 20 boards + 20 light-only sheets + "
          f"{len(manifest['highlights'])} highlights, missing={len(manifest['missing'])}", flush=True)


def publish_local(report_dir: Path):
    """Pure Python local publisher: writes all Round-5 CSVs and interactive native 1536x662 index.html."""
    staged_files = sorted((report_dir / "staged").glob("*.json"))
    if len(staged_files) != 20:
        raise ValueError(f"Expected 20 staged slot JSONs, found {len(staged_files)}")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in staged_files]
    manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("missing"):
        raise ValueError(f"Missing native artifacts: {manifest['missing']}")
    r5_variants = manifest["variants"]
    metric_variants = ["G0", *r5_variants]
    lo_variants = ["G0", *(["VAE_only"] if "VAE_only" in records[0]["light_only"] else []), *r5_variants]

    # Verify every native JPEG is strictly 1536x662 (never upscaled)
    verified = set()
    for key, files in manifest["slots"].items():
        for name, info in files.items():
            p = report_dir / info["path"]
            if p not in verified:
                with Image.open(p) as im:
                    if im.size != NATIVE_SIZE:
                        raise ValueError(f"Non-native image {p}: {im.size} != {NATIVE_SIZE}")
                verified.add(p)

    # 1. per-slot.csv
    m_cols = [
        "road_max", "cfg", "depth_scale", "has_road_inpaint", "strength_changed_vs_r50", "reused_proposal",
        "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3", "lpips_R50_B3",
        "dino_cosine", "depth_consistency", "keep_pixel_error", "grid_residual_near",
        "road_R_lap", "road_T_lap", "road_texture_ratio", "road_inpaint_pixels",
        "latent_active_steps", "inpaint_mean_steps", "road_mean_steps", "runtime_seconds", "peak_allocated_bytes",
    ]
    with (report_dir / "per-slot.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "source_id", "slot_id", "group", "condition", "gain", "variant", *m_cols])
        w.writeheader()
        for r in records:
            s = r["sample"]
            for v in metric_variants:
                vm = r["variants"][v]
                w.writerow({
                    "sample_id": s["sample_id"], "source_id": s["source_id"], "slot_id": s["slot_id"],
                    "group": s["group"], "condition": s["executed_condition"], "gain": s["gain"], "variant": v,
                    **{c: vm.get(c) for c in m_cols},
                })

    # 2. summary.csv (All, B, D, Road_Inpaint, B_Road_Inpaint, D_Road_Inpaint, Tail, Medium)
    summary_metrics = [
        "lpips_original_B3", "lpips_T_B3", "lpips_R50_B3", "lpips_G0_B3",
        "dino_cosine", "depth_consistency", "keep_pixel_error", "grid_residual_near",
        "road_texture_ratio", "road_mean_steps", "inpaint_mean_steps", "latent_active_steps", "runtime_seconds",
    ]
    subsets = [
        ("All", records),
        ("B", [r for r in records if r["sample"]["executed_condition"] == "B"]),
        ("D", [r for r in records if r["sample"]["executed_condition"] == "D"]),
        ("Road_Inpaint", [r for r in records if r["sample"]["has_road_inpaint"]]),
        ("B_Road_Inpaint", [r for r in records if r["sample"]["executed_condition"] == "B" and r["sample"]["has_road_inpaint"]]),
        ("D_Road_Inpaint", [r for r in records if r["sample"]["executed_condition"] == "D" and r["sample"]["has_road_inpaint"]]),
        ("Tail", [r for r in records if r["sample"]["group"] == "Tail"]),
        ("Medium", [r for r in records if r["sample"]["group"] == "Medium"]),
    ]
    with (report_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "subset", "variant", "metric", "n", "mean", "std", "median", "min", "max",
            "delta_vs_R50_mean", "delta_vs_R50_std", "delta_vs_R50_median",
        ])
        w.writeheader()
        for sub_name, sub_rows in subsets:
            for v in metric_variants:
                for m in summary_metrics:
                    vals = [r["variants"][v].get(m) for r in sub_rows if r["variants"][v].get(m) is not None]
                    deltas = [
                        r["variants"][v].get(m) - r["variants"]["R5.0"].get(m)
                        for r in sub_rows
                        if r["variants"][v].get(m) is not None and r["variants"]["R5.0"].get(m) is not None
                    ]
                    mean, std, n = _mean_std(vals)
                    dm, ds, _ = _mean_std(deltas)
                    w.writerow({
                        "subset": sub_name, "variant": v, "metric": m, "n": n,
                        "mean": "" if mean is None else f"{mean:.6f}",
                        "std": "" if std is None else f"{std:.6f}",
                        "median": "" if not vals else f"{float(np.median(vals)):.6f}",
                        "min": "" if not vals else f"{float(min(vals)):.6f}",
                        "max": "" if not vals else f"{float(max(vals)):.6f}",
                        "delta_vs_R50_mean": "" if dm is None else f"{dm:.6f}",
                        "delta_vs_R50_std": "" if ds is None else f"{ds:.6f}",
                        "delta_vs_R50_median": "" if not deltas else f"{float(np.median(deltas)):.6f}",
                    })

    # 3. road-strength-distribution.csv
    with (report_dir / "road-strength-distribution.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "condition", "group", "variant", "road_max", "has_road_inpaint", "strength_changed_vs_r50",
            "road_total_pixels", "road_inpaint_pixels", "road_inpaint_image_fraction", "road_inpaint_of_road_fraction",
            "road_positive_of_inpaint_fraction", "road_changed_vs_r50_fraction",
            "raw_mean", "raw_median", "raw_min", "raw_max",
            "smooth_mean", "smooth_median", "smooth_min", "smooth_max",
            "steps_mean", "steps_median", "steps_min", "steps_max",
            "latent_active_steps", "latent_active_steps_delta", "latent_strength_changed_cells", "latent_step_changed_cells",
        ])
        w.writeheader()
        for r in records:
            s = r["sample"]
            for v in r5_variants:
                rd = r["road_diagnostics"][v]
                raw = rd.get("raw") or {}
                sm = rd.get("smooth") or {}
                st = rd.get("active_steps") or {}
                w.writerow({
                    "sample_id": s["sample_id"], "condition": s["executed_condition"], "group": s["group"],
                    "variant": v, "road_max": r["variants"][v]["road_max"],
                    "has_road_inpaint": rd["has_road_inpaint"],
                    "strength_changed_vs_r50": rd["strength_changed_vs_r50"],
                    "road_total_pixels": rd["road_total_pixels"],
                    "road_inpaint_pixels": rd["road_inpaint_pixels"],
                    "road_inpaint_image_fraction": f"{rd['road_inpaint_image_fraction']:.6f}",
                    "road_inpaint_of_road_fraction": "" if rd["road_inpaint_of_road_fraction"] is None else f"{rd['road_inpaint_of_road_fraction']:.6f}",
                    "road_positive_of_inpaint_fraction": "" if rd["road_positive_of_inpaint_fraction"] is None else f"{rd['road_positive_of_inpaint_fraction']:.6f}",
                    "road_changed_vs_r50_fraction": "" if rd["road_changed_vs_r50_fraction"] is None else f"{rd['road_changed_vs_r50_fraction']:.6f}",
                    "raw_mean": "" if "mean" not in raw else f"{raw['mean']:.6f}",
                    "raw_median": "" if "median" not in raw else f"{raw['median']:.6f}",
                    "raw_min": "" if "min" not in raw else f"{raw['min']:.6f}",
                    "raw_max": "" if "max" not in raw else f"{raw['max']:.6f}",
                    "smooth_mean": "" if "mean" not in sm else f"{sm['mean']:.6f}",
                    "smooth_median": "" if "median" not in sm else f"{sm['median']:.6f}",
                    "smooth_min": "" if "min" not in sm else f"{sm['min']:.6f}",
                    "smooth_max": "" if "max" not in sm else f"{sm['max']:.6f}",
                    "steps_mean": "" if "mean" not in st else f"{st['mean']:.4f}",
                    "steps_median": "" if "median" not in st else f"{st['median']:.4f}",
                    "steps_min": "" if "min" not in st else f"{st['min']:.1f}",
                    "steps_max": "" if "max" not in st else f"{st['max']:.1f}",
                    "latent_active_steps": rd["latent_active_steps"],
                    "latent_active_steps_delta": rd["latent_active_steps_delta"],
                    "latent_strength_changed_cells": rd["latent_strength_changed_cells"],
                    "latent_step_changed_cells": rd["latent_step_changed_cells"],
                })

    # 4. light-only-per-slot.csv & light-only-per-region.csv
    with (report_dir / "light-only-per-slot.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "condition", "group", "variant", "light_pixels", "light_image_fraction", "region_count",
            "h_raw_mean", "h_raw_median", "h_raw_min", "h_raw_max", "h_raw_mad_from_1", "h_raw_frac_clipped",
            "h_clip_mean", "h_clip_std", "h_clip_median", "h_clip_p5", "h_clip_p25", "h_clip_p75", "h_clip_p95",
            "h_clip_mad_from_1", "frac_lt_001", "frac_lt_002", "frac_lt_005", "frac_hit_low", "frac_hit_high",
            "rgb_diff_final_vs_T", "rgb_diff_prefeather_vs_T", "rgb_diff_proposal_vs_T",
            "lum_diff_final_vs_T", "lum_diff_prefeather_vs_T", "frac_changed_final_vs_T", "frac_changed_prefeather_vs_T",
            "near_r_8px_rgb_diff", "near_r_16px_rgb_diff", "interior_gt_16px_rgb_diff",
            "near_r_16px_mad_from_1", "interior_gt_16px_mad_from_1",
            "cf_L_rgb_diff", "cf_L_max_rgb_diff", "cf_L_frac_changed",
            "cf_R_spill_rgb_diff", "cf_R_spill_max_rgb_diff", "cf_R_spill_frac_changed",
        ])
        w.writeheader()
        for r in records:
            s = r["sample"]
            for v in lo_variants:
                lo = r["light_only"][v]["summary"]
                pw = lo["pixel_weighted"] or {}
                rs_raw = (pw.get("ratio_stats") or {}).get("raw", {})
                rs_clp = (pw.get("ratio_stats") or {}).get("clipped", {})
                z = lo["zones"]
                z8 = z.get("near_r_8px") or {}
                z16 = z.get("near_r_16px") or {}
                zint = z.get("interior_gt_16px") or {}
                cf = lo.get("counterfactual_h1") or {}
                cfl = cf.get("L_all") or {}
                cfr = cf.get("R_spillover") or {}
                def _fmt(val, d=6):
                    return "" if val is None else f"{val:.{d}f}"
                w.writerow({
                    "sample_id": s["sample_id"], "condition": s["executed_condition"], "group": s["group"],
                    "variant": v, "light_pixels": lo["light_pixels"],
                    "light_image_fraction": f"{lo['light_image_fraction']:.6f}", "region_count": lo["region_count"],
                    "h_raw_mean": _fmt(rs_raw.get("mean")), "h_raw_median": _fmt(rs_raw.get("median")),
                    "h_raw_min": _fmt(rs_raw.get("min")), "h_raw_max": _fmt(rs_raw.get("max")),
                    "h_raw_mad_from_1": _fmt(rs_raw.get("mad_from_1")), "h_raw_frac_clipped": _fmt(rs_raw.get("frac_clipped")),
                    "h_clip_mean": _fmt(rs_clp.get("mean")), "h_clip_std": _fmt(rs_clp.get("std")),
                    "h_clip_median": _fmt(rs_clp.get("median")), "h_clip_p5": _fmt(rs_clp.get("p5")),
                    "h_clip_p25": _fmt(rs_clp.get("p25")), "h_clip_p75": _fmt(rs_clp.get("p75")), "h_clip_p95": _fmt(rs_clp.get("p95")),
                    "h_clip_mad_from_1": _fmt(rs_clp.get("mad_from_1")),
                    "frac_lt_001": _fmt(rs_clp.get("frac_lt_001")), "frac_lt_002": _fmt(rs_clp.get("frac_lt_002")),
                    "frac_lt_005": _fmt(rs_clp.get("frac_lt_005")),
                    "frac_hit_low": _fmt(rs_clp.get("frac_hit_low")), "frac_hit_high": _fmt(rs_clp.get("frac_hit_high")),
                    "rgb_diff_final_vs_T": _fmt(pw.get("rgb_diff_final_vs_T"), 4),
                    "rgb_diff_prefeather_vs_T": _fmt(pw.get("rgb_diff_prefeather_vs_T"), 4),
                    "rgb_diff_proposal_vs_T": _fmt(pw.get("rgb_diff_proposal_vs_T"), 4),
                    "lum_diff_final_vs_T": _fmt(pw.get("lum_diff_final_vs_T")),
                    "lum_diff_prefeather_vs_T": _fmt(pw.get("lum_diff_prefeather_vs_T")),
                    "frac_changed_final_vs_T": _fmt(pw.get("frac_changed_final_vs_T")),
                    "frac_changed_prefeather_vs_T": _fmt(pw.get("frac_changed_prefeather_vs_T")),
                    "near_r_8px_rgb_diff": _fmt(z8.get("rgb_diff_final_vs_T"), 4),
                    "near_r_16px_rgb_diff": _fmt(z16.get("rgb_diff_final_vs_T"), 4),
                    "interior_gt_16px_rgb_diff": _fmt(zint.get("rgb_diff_final_vs_T"), 4),
                    "near_r_16px_mad_from_1": _fmt(((z16.get("ratio_stats") or {}).get("clipped") or {}).get("mad_from_1")),
                    "interior_gt_16px_mad_from_1": _fmt(((zint.get("ratio_stats") or {}).get("clipped") or {}).get("mad_from_1")),
                    "cf_L_rgb_diff": _fmt(cfl.get("mean_abs_rgb_diff"), 4),
                    "cf_L_max_rgb_diff": "" if cfl.get("max_abs_rgb_diff") is None else cfl["max_abs_rgb_diff"],
                    "cf_L_frac_changed": _fmt(cfl.get("frac_pixels_changed")),
                    "cf_R_spill_rgb_diff": _fmt(cfr.get("mean_abs_rgb_diff"), 4),
                    "cf_R_spill_max_rgb_diff": "" if cfr.get("max_abs_rgb_diff") is None else cfr["max_abs_rgb_diff"],
                    "cf_R_spill_frac_changed": _fmt(cfr.get("frac_pixels_changed")),
                })

    with (report_dir / "light-only-per-region.csv").open("w", encoding="utf-8", newline="") as f:
        reg_fields = [
            "sample_id", "condition", "variant", "region_id", "semantic_label", "pixels", "image_fraction",
            "frac_near_r_8px", "frac_near_r_16px",
            "h_raw_mean", "h_raw_median", "h_raw_min", "h_raw_max",
            "h_clip_mean", "h_clip_std", "h_clip_median", "mad_from_1_raw", "mad_from_1_clip",
            "frac_lt_001", "frac_lt_002", "frac_lt_005", "frac_clipped",
            "rgb_diff_final_vs_T", "rgb_diff_prefeather_vs_T", "rgb_diff_proposal_vs_T",
            "lum_diff_final_vs_T", "frac_changed_final_vs_T",
        ]
        w = csv.DictWriter(f, fieldnames=reg_fields)
        w.writeheader()
        for r in records:
            s = r["sample"]
            for v in lo_variants:
                for reg in r["light_only"][v]["regions"]:
                    w.writerow({
                        "sample_id": s["sample_id"], "condition": s["executed_condition"], "variant": v,
                        **{k: reg[k] for k in reg_fields[3:]},
                    })

    # 5. light-only-summary.csv (slot-level, pixel-weighted, and region-level across All / B / D)
    with (report_dir / "light-only-summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "subset", "variant", "aggregation", "n", "total_pixels",
            "h_raw_mean", "h_raw_mad_from_1", "h_raw_frac_clipped",
            "h_clip_mean", "h_clip_mad_from_1", "frac_lt_001", "frac_lt_002", "frac_lt_005",
            "rgb_diff_final_vs_T", "rgb_diff_prefeather_vs_T", "rgb_diff_proposal_vs_T",
            "lum_diff_final_vs_T", "frac_changed_final_vs_T",
            "near_r_16px_rgb_diff", "interior_gt_16px_rgb_diff",
            "cf_L_rgb_diff", "cf_R_spill_rgb_diff",
        ])
        w.writeheader()
        for sub_name, sub_rows in (("All", records),
                                   ("B", [r for r in records if r["sample"]["executed_condition"] == "B"]),
                                   ("D", [r for r in records if r["sample"]["executed_condition"] == "D"])):
            for v in lo_variants:
                # Pixel-weighted across slots
                pxs = [r["light_only"][v]["summary"]["light_pixels"] for r in sub_rows]
                tot_px = sum(pxs)
                if tot_px > 0:
                    def _pw(fn):
                        return sum(p * fn(r["light_only"][v]["summary"]) for p, r in zip(pxs, sub_rows) if p > 0) / tot_px
                    z16_px = sum((r["light_only"][v]["summary"]["zones"]["near_r_16px"] or {}).get("pixels", 0) for r in sub_rows)
                    zint_px = sum((r["light_only"][v]["summary"]["zones"]["interior_gt_16px"] or {}).get("pixels", 0) for r in sub_rows)
                    cfr_px = sum(((r["light_only"][v]["summary"]["counterfactual_h1"] or {}).get("R_spillover") or {}).get("pixels", 0) for r in sub_rows)
                    z16_rgb = (sum(((r["light_only"][v]["summary"]["zones"]["near_r_16px"] or {}).get("pixels", 0)
                                    * (r["light_only"][v]["summary"]["zones"]["near_r_16px"] or {}).get("rgb_diff_final_vs_T", 0.0))
                                   for r in sub_rows) / z16_px) if z16_px else None
                    zint_rgb = (sum(((r["light_only"][v]["summary"]["zones"]["interior_gt_16px"] or {}).get("pixels", 0)
                                     * (r["light_only"][v]["summary"]["zones"]["interior_gt_16px"] or {}).get("rgb_diff_final_vs_T", 0.0))
                                    for r in sub_rows) / zint_px) if zint_px else None
                    cfr_rgb = (sum((((r["light_only"][v]["summary"]["counterfactual_h1"] or {}).get("R_spillover") or {}).get("pixels", 0)
                                    * ((r["light_only"][v]["summary"]["counterfactual_h1"] or {}).get("R_spillover") or {}).get("mean_abs_rgb_diff", 0.0))
                                   for r in sub_rows) / cfr_px) if cfr_px else None
                    w.writerow({
                        "subset": sub_name, "variant": v, "aggregation": "pixel_weighted",
                        "n": len([p for p in pxs if p > 0]), "total_pixels": tot_px,
                        "h_raw_mean": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['raw']['mean']):.6f}",
                        "h_raw_mad_from_1": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['raw']['mad_from_1']):.6f}",
                        "h_raw_frac_clipped": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['raw']['frac_clipped']):.6f}",
                        "h_clip_mean": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['clipped']['mean']):.6f}",
                        "h_clip_mad_from_1": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['clipped']['mad_from_1']):.6f}",
                        "frac_lt_001": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['clipped']['frac_lt_001']):.6f}",
                        "frac_lt_002": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['clipped']['frac_lt_002']):.6f}",
                        "frac_lt_005": f"{_pw(lambda s: s['pixel_weighted']['ratio_stats']['clipped']['frac_lt_005']):.6f}",
                        "rgb_diff_final_vs_T": f"{_pw(lambda s: s['pixel_weighted']['rgb_diff_final_vs_T']):.4f}",
                        "rgb_diff_prefeather_vs_T": f"{_pw(lambda s: s['pixel_weighted']['rgb_diff_prefeather_vs_T']):.4f}",
                        "rgb_diff_proposal_vs_T": f"{_pw(lambda s: s['pixel_weighted']['rgb_diff_proposal_vs_T']):.4f}",
                        "lum_diff_final_vs_T": f"{_pw(lambda s: s['pixel_weighted']['lum_diff_final_vs_T']):.6f}",
                        "frac_changed_final_vs_T": f"{_pw(lambda s: s['pixel_weighted']['frac_changed_final_vs_T']):.6f}",
                        "near_r_16px_rgb_diff": "" if z16_rgb is None else f"{z16_rgb:.4f}",
                        "interior_gt_16px_rgb_diff": "" if zint_rgb is None else f"{zint_rgb:.4f}",
                        "cf_L_rgb_diff": f"{_pw(lambda s: s['counterfactual_h1']['L_all']['mean_abs_rgb_diff']):.4f}",
                        "cf_R_spill_rgb_diff": "" if cfr_rgb is None else f"{cfr_rgb:.4f}",
                    })

                # Slot-level unweighted mean
                valid_s = [r["light_only"][v]["summary"] for r in sub_rows if r["light_only"][v]["summary"]["light_pixels"] > 0]
                if valid_s:
                    def _sm(fn):
                        vals = [fn(s) for s in valid_s]
                        vals = [x for x in vals if x is not None]
                        return "" if not vals else f"{sum(vals)/len(vals):.6f}"
                    w.writerow({
                        "subset": sub_name, "variant": v, "aggregation": "slot_level",
                        "n": len(valid_s), "total_pixels": tot_px,
                        "h_raw_mean": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["raw"]["mean"]),
                        "h_raw_mad_from_1": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["raw"]["mad_from_1"]),
                        "h_raw_frac_clipped": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["raw"]["frac_clipped"]),
                        "h_clip_mean": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["clipped"]["mean"]),
                        "h_clip_mad_from_1": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["clipped"]["mad_from_1"]),
                        "frac_lt_001": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["clipped"]["frac_lt_001"]),
                        "frac_lt_002": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["clipped"]["frac_lt_002"]),
                        "frac_lt_005": _sm(lambda s: s["pixel_weighted"]["ratio_stats"]["clipped"]["frac_lt_005"]),
                        "rgb_diff_final_vs_T": _sm(lambda s: s["pixel_weighted"]["rgb_diff_final_vs_T"]),
                        "rgb_diff_prefeather_vs_T": _sm(lambda s: s["pixel_weighted"]["rgb_diff_prefeather_vs_T"]),
                        "rgb_diff_proposal_vs_T": _sm(lambda s: s["pixel_weighted"]["rgb_diff_proposal_vs_T"]),
                        "lum_diff_final_vs_T": _sm(lambda s: s["pixel_weighted"]["lum_diff_final_vs_T"]),
                        "frac_changed_final_vs_T": _sm(lambda s: s["pixel_weighted"]["frac_changed_final_vs_T"]),
                        "near_r_16px_rgb_diff": _sm(lambda s: (s["zones"]["near_r_16px"] or {}).get("rgb_diff_final_vs_T")),
                        "interior_gt_16px_rgb_diff": _sm(lambda s: (s["zones"]["interior_gt_16px"] or {}).get("rgb_diff_final_vs_T")),
                        "cf_L_rgb_diff": _sm(lambda s: (s["counterfactual_h1"]["L_all"] or {}).get("mean_abs_rgb_diff")),
                        "cf_R_spill_rgb_diff": _sm(lambda s: (s["counterfactual_h1"]["R_spillover"] or {}).get("mean_abs_rgb_diff")),
                    })

                # Region-level unweighted mean
                regs = [reg for r in sub_rows for reg in r["light_only"][v]["regions"]]
                if regs:
                    def _rm(key_name):
                        return f"{sum(x[key_name] for x in regs)/len(regs):.6f}"
                    w.writerow({
                        "subset": sub_name, "variant": v, "aggregation": "region_level",
                        "n": len(regs), "total_pixels": tot_px,
                        "h_raw_mean": _rm("h_raw_mean"), "h_raw_mad_from_1": _rm("mad_from_1_raw"),
                        "h_raw_frac_clipped": _rm("frac_clipped"), "h_clip_mean": _rm("h_clip_mean"),
                        "h_clip_mad_from_1": _rm("mad_from_1_clip"),
                        "frac_lt_001": _rm("frac_lt_001"), "frac_lt_002": _rm("frac_lt_002"), "frac_lt_005": _rm("frac_lt_005"),
                        "rgb_diff_final_vs_T": _rm("rgb_diff_final_vs_T"),
                        "rgb_diff_prefeather_vs_T": _rm("rgb_diff_prefeather_vs_T"),
                        "rgb_diff_proposal_vs_T": _rm("rgb_diff_proposal_vs_T"),
                        "lum_diff_final_vs_T": _rm("lum_diff_final_vs_T"),
                        "frac_changed_final_vs_T": _rm("frac_changed_final_vs_T"),
                        "near_r_16px_rgb_diff": "", "interior_gt_16px_rgb_diff": "",
                        "cf_L_rgb_diff": "", "cf_R_spill_rgb_diff": "",
                    })

    build_html(report_dir, records, manifest)
    print(f"Published Round-5 CSVs and interactive index.html ({len(verified)} verified native 1536x662 JPEGs)", flush=True)


def build_html(report_dir: Path, records, manifest):
    r5_variants = manifest["variants"]
    gallery_order = ["Original", "T", "G0", *r5_variants, "S_R50", "S_R52", "H_G0", "H_R50", "D_G0", "D_R50", "CF_R50"]
    labels = {
        "Original": "Original", "T": "Exposure Only (T)", "G0": "G0 (Legacy)",
        "R5.0": "R5.0 (R4.2 Base)", "R5.1": "R5.1 (Road 0.45)", "R5.2": "R5.2 (Road 0.55)",
        "R5.3": "R5.3 (CFG +1.0)", "R5.4": "R5.4 (CFG +2.0)", "R5.5": "R5.5 (Combined)",
        "S_R50": "Strength R5.0", "S_R52": "Strength R5.2",
        "H_G0": "Light-only h_i (G0)", "H_R50": "Light-only h_i (R5.0)",
        "D_G0": "|Final-T| on L (G0)", "D_R50": "|Final-T| on L (R5.0)",
        "CF_R50": "Counterfactual h_i=1 (R5.0)",
    }
    notes = {}
    if (report_dir / "visual-review.csv").exists():
        with (report_dir / "visual-review.csv").open(newline="", encoding="utf-8") as f:
            notes = {r["sample_id"]: r.get("observation", "") for r in csv.DictReader(f)}

    js_slots = {}
    cards_html = []
    for rec in records:
        s = rec["sample"]
        key = s["sample_id"]
        cond = s["executed_condition"]
        files = manifest["slots"][key]
        v_map = {}
        thumbs = []
        for v in gallery_order:
            if v not in files:
                continue
            info = files[v]
            v_map[v] = {"path": info["path"], "label": labels.get(v, v), "dedup_of": info["dedup_of"]}
            dedup_tag = f' <span class="dedup">(= {info["dedup_of"]})</span>' if info["dedup_of"] else ""
            thumbs.append(
                f'<figure class="tile"><a href="{escape(info["path"])}" class="open-native" data-slot="{key}" data-variant="{v}">'
                f'<img src="{escape(info["path"])}" alt="{key} {labels.get(v, v)}" loading="lazy"></a>'
                f'<figcaption>{escape(labels.get(v, v))}{dedup_tag}</figcaption></figure>'
            )
        js_slots[key] = {"source_id": s["source_id"], "group": s["group"], "condition": cond, "gain": s["gain"], "variants": v_map}
        m50 = rec["variants"]["R5.0"]
        rd_tag = "Road R ✓" if s["has_road_inpaint"] else "No Road R"
        is_hl = key in PRIORITY_IDS
        dino_b = "/".join(f"{rec['variants'][v]['dino_cosine']:.3f}" for v in r5_variants)
        steps_b = "/".join(
            f"{rec['variants'][v]['road_mean_steps']:.1f}" if rec["variants"][v].get("road_mean_steps") is not None else "NA"
            for v in r5_variants[:3]
        )
        badges = [
            f'<span class="badge">Mã {cond}</span>',
            f'<span class="badge">{escape(s["group"])}</span>',
            f'<span class="badge {"skyu" if s["has_road_inpaint"] else ""}">{rd_tag}</span>',
            f'<span class="badge">CFG {m50["cfg"]:.1f}→{rec["variants"]["R5.4"]["cfg"]:.1f}</span>',
            f'<span class="badge">Road steps (0.35/0.45/0.55): {steps_b}</span>',
            f'<span class="badge">DINO: {dino_b}</span>',
        ]
        if is_hl:
            badges.append(f'<a class="badge hl" href="highlights/highlight-{key}.jpg" target="_blank">Highlight 1:1 ★</a>')
        cards_html.append(
            f'<article class="slot-card" id="{key}" data-cond="{cond}" data-road="{1 if s["has_road_inpaint"] else 0}" '
            f'data-hl="{1 if is_hl else 0}" data-search="{escape((key + " " + s["source_id"]).lower())}">'
            f'<div class="card-head"><div><h2>{key} · {escape(s["source_id"])}</h2>'
            f'<div class="badges">{"".join(badges)}</div></div>'
            f'<div class="actions">'
            f'<button type="button" class="btn-compare" data-slot="{key}" data-left="R5.0" data-right="R5.2">⇄ Slider 1536×662</button>'
            f'<a class="btn-board" href="light-only/light-only-{key}.jpg" target="_blank">Light-only 12-panel</a>'
            f'<a class="btn-board" href="boards/{key}.jpg" target="_blank">Board 8-panel</a>'
            f'</div></div><div class="tile-grid">{"".join(thumbs)}</div>'
            + (f'<p class="note">{escape(notes[key])}</p>' if key in notes and notes[key] else "")
            + '</article>'
        )

    hl_cards = [
        f'<div class="hl-card"><a href="{escape(manifest["highlights"][k]["path"])}" target="_blank">'
        f'<img src="{escape(manifest["highlights"][k]["path"])}" alt="Highlight {k}" loading="lazy"></a>'
        f'<div class="hl-meta"><strong>{k}</strong> · <a href="#{k}">Tới slot</a> · '
        f'<a href="light-only/light-only-{k}.jpg" target="_blank">Light-only heatmap</a></div></div>'
        for k in PRIORITY_IDS if k in manifest["highlights"]
    ]

    html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA Phase 5 Round 5 · Weather Intensity Calibration &amp; Light-only Diagnostics</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0e1722;color:#ecf3ff;font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1960px;margin:auto;padding:20px 24px 60px}}a{{color:#8fd3ff}}
header{{border-bottom:1px solid #2b3c54;padding-bottom:16px;margin-bottom:20px}}
h1{{font-size:clamp(1.4rem,3vw,2.1rem);margin:0 0 6px}}
.toolbar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}}
.toolbar button,.toolbar input{{background:#19283a;color:#ecf3ff;border:1px solid #445a78;border-radius:6px;padding:6px 12px;font:inherit;cursor:pointer}}
.toolbar button.active{{background:#2e6da4;border-color:#7ec2ff;font-weight:600}}
.hl-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px;margin:16px 0 32px}}
.hl-card{{background:#162334;border:1px solid #384d69;border-radius:8px;overflow:hidden}}
.hl-card img{{width:100%;display:block}}.hl-meta{{padding:10px 14px;font-size:.92rem}}
.slot-card{{margin:22px 0;background:#152233;border:1px solid #324661;border-radius:10px;padding:14px 16px}}
.card-head{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;margin-bottom:12px}}
.card-head h2{{margin:0 0 6px;font-size:1.06rem}}
.badges{{display:flex;flex-wrap:wrap;gap:6px}}
.badge{{font-size:.78rem;padding:2px 8px;border-radius:999px;background:#22344c;color:#c9dcf2;text-decoration:none}}
.badge.skyu{{background:#2f2b5c;color:#c8c2ff}}.badge.hl{{background:#1b4d3e;color:#9ff5ce}}
.actions{{display:flex;flex-wrap:wrap;gap:8px}}
.btn-compare,.btn-board{{background:#23466d;color:#fff;border:1px solid #598ec7;border-radius:6px;padding:6px 11px;font-size:.86rem;cursor:pointer;text-decoration:none}}
.btn-board{{background:#1b2c40;border-color:#445a78}}
.tile-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}}
.tile{{margin:0;background:#0f1926;border:1px solid #293a52;border-radius:6px;overflow:hidden}}
.tile img{{width:100%;aspect-ratio:1536/662;object-fit:cover;display:block}}
.tile figcaption{{padding:5px 8px;font-size:.79rem;color:#cde0f5;display:flex;justify-content:space-between}}
.dedup{{color:#8ea6c2;font-size:.73rem}}
.note{{margin:12px 0 0;padding:10px 12px;background:#101a28;border-left:3px solid #5ca8f0;color:#d0e0f2;font-size:.9rem}}
.modal{{position:fixed;inset:0;background:rgba(6,11,18,.94);z-index:999;display:none;flex-direction:column;padding:16px}}
.modal.open{{display:flex}}
.modal-bar{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;padding-bottom:10px;border-bottom:1px solid #304561}}
.modal-bar select,.modal-bar button,.modal-bar a{{background:#1b2d42;color:#fff;border:1px solid #526e91;border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer;text-decoration:none}}
.modal-body{{flex:1;overflow:auto;display:flex;align-items:center;justify-content:center;padding:12px 0;position:relative}}
.native-view img{{max-width:100%;max-height:82vh;display:block;border:1px solid #3d5675}}
.native-view.actual-size{{align-items:flex-start;justify-content:flex-start}}
.native-view.actual-size img{{max-width:none;max-height:none;width:1536px;height:662px}}
.cmp-wrap{{position:relative;user-select:none;line-height:0;border:1px solid #4c6788;max-width:1536px;width:100%}}
.cmp-wrap.actual-size{{width:1536px;max-width:none}}.cmp-wrap img{{display:block;width:100%;height:auto;pointer-events:none}}
.cmp-top{{position:absolute;inset:0;overflow:hidden}}.cmp-top img{{width:100%;height:100%;object-fit:fill}}
.cmp-handle{{position:absolute;top:0;bottom:0;width:3px;background:#ffd54f;box-shadow:0 0 8px #000;pointer-events:none}}
.cmp-tag{{position:absolute;top:10px;padding:4px 9px;background:rgba(12,20,30,.82);border:1px solid #6b88ab;border-radius:4px;font-size:.82rem;color:#fff;pointer-events:none}}
.cmp-tag.left{{left:10px}}.cmp-tag.right{{right:10px}}
.cmp-slider{{width:min(1536px,100%);margin-top:10px}}
</style></head><body><main>
<header>
<h1>GeoCERA · Phase 5 Round 5 — Weather Intensity Calibration &amp; Light-only Diagnostics (20 slot B &amp; D)</h1>
<p>Đủ <strong>20/20 nguồn khóa B01–B10 &amp; D01–D10</strong> ở độ phân giải gốc <code>1536×662</code>. Click bất kỳ ảnh nào để phóng to 1:1 hoặc kéo thanh so sánh trực tiếp.</p>
<p><a href="README.md">Báo cáo Round 5</a> · <a href="summary.csv">Summary</a> · <a href="per-slot.csv">Per-slot</a> · <a href="road-strength-distribution.csv">Road Strength</a> · <a href="light-only-summary.csv">Light-only Summary</a> · <a href="light-only-per-slot.csv">Light-only Per-slot</a> · <a href="computational-cost.csv">GPU Cost</a></p>
<div class="toolbar">
  <button class="filter-btn active" data-filter="all">Tất cả (20)</button>
  <button class="filter-btn" data-filter="B">B · Mưa nhẹ (10)</button>
  <button class="filter-btn" data-filter="D">D · Đêm (10)</button>
  <button class="filter-btn" data-filter="road">Có Road Inpaint (13)</button>
  <button class="filter-btn" data-filter="hl">10 ca trọng điểm ★</button>
  <input id="searchBox" type="search" placeholder="Tìm mã slot hoặc quốc gia...">
</div>
</header>
<section><h2>10 Ảnh So Sánh Trọng Điểm (Native 1536×662 + Crop 1:1)</h2><div class="hl-grid">{"".join(hl_cards)}</div></section>
<section><h2>Chi Tiết Đủ 20 Nguồn Khóa (B01–B10 &amp; D01–D10)</h2>{"".join(cards_html)}</section>
</main>
<div class="modal" id="modal">
  <div class="modal-bar">
    <div id="modalTitle" style="font-weight:600"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <select id="selLeft"></select><span id="vsSpan">⇄</span><select id="selRight"></select>
      <button id="btnZoom">1:1 (1536×662)</button>
      <a id="btnRaw" target="_blank">Mở file gốc</a>
      <button id="btnClose">Đóng (Esc)</button>
    </div>
  </div>
  <div class="modal-body" id="modalBody"></div>
</div>
<script>
const SLOTS = {json.dumps(js_slots, ensure_ascii=False)};
const modal = document.getElementById('modal'), body = document.getElementById('modalBody');
const title = document.getElementById('modalTitle'), selL = document.getElementById('selLeft'), selR = document.getElementById('selRight');
const vsSpan = document.getElementById('vsSpan'), btnZoom = document.getElementById('btnZoom'), btnRaw = document.getElementById('btnRaw');
let curSlot = null, curMode = 'single', actual = false, splitPct = 50;

function populateSelects(slotId, lKey, rKey) {{
  const vs = SLOTS[slotId].variants;
  selL.innerHTML = selR.innerHTML = Object.entries(vs).map(([k, v]) => `<option value="${{k}}">${{v.label}}</option>`).join('');
  selL.value = lKey; selR.value = rKey || lKey;
}}
function renderModal() {{
  const s = SLOTS[curSlot], L = s.variants[selL.value], R = s.variants[selR.value];
  title.textContent = `${{curSlot}} · ${{s.source_id}} (${{s.condition}}, ${{s.group}})`;
  btnRaw.href = L.path;
  body.className = 'modal-body ' + (curMode === 'single' ? 'native-view' : '') + (actual ? ' actual-size' : '');
  if (curMode === 'single') {{
    selR.style.display = vsSpan.style.display = 'none';
    body.innerHTML = `<img src="${{L.path}}" alt="${{L.label}}">`;
  }} else {{
    selR.style.display = vsSpan.style.display = '';
    body.innerHTML = `<div style="display:flex;flex-direction:column;align-items:center;width:100%">
      <div class="cmp-wrap ${{actual ? 'actual-size' : ''}}" id="cmpWrap">
        <img src="${{R.path}}" alt="${{R.label}}">
        <div class="cmp-top" id="cmpTop" style="clip-path:inset(0 ${{100-splitPct}}% 0 0)"><img src="${{L.path}}" alt="${{L.label}}"></div>
        <div class="cmp-handle" id="cmpHandle" style="left:${{splitPct}}%"></div>
        <div class="cmp-tag left">${{L.label}}</div><div class="cmp-tag right">${{R.label}}</div>
      </div>
      <input class="cmp-slider" id="cmpSlider" type="range" min="0" max="100" value="${{splitPct}}">
    </div>`;
    const sl = document.getElementById('cmpSlider');
    sl.oninput = () => {{ splitPct = +sl.value; document.getElementById('cmpTop').style.clipPath = `inset(0 ${{100-splitPct}}% 0 0)`; document.getElementById('cmpHandle').style.left = splitPct + '%'; }};
  }}
}}
document.querySelectorAll('.open-native').forEach(a => a.onclick = e => {{
  e.preventDefault(); curSlot = a.dataset.slot; curMode = 'single'; actual = false;
  populateSelects(curSlot, a.dataset.variant, 'R5.0'); modal.classList.add('open'); renderModal();
}});
document.querySelectorAll('.btn-compare').forEach(b => b.onclick = () => {{
  curSlot = b.dataset.slot; curMode = 'compare'; actual = false; splitPct = 50;
  populateSelects(curSlot, b.dataset.left, b.dataset.right); modal.classList.add('open'); renderModal();
}});
selL.onchange = selR.onchange = renderModal;
btnZoom.onclick = () => {{ actual = !actual; renderModal(); }};
document.getElementById('btnClose').onclick = () => modal.classList.remove('open');
window.onkeydown = e => {{ if (e.key === 'Escape') modal.classList.remove('open'); }};
const cards = [...document.querySelectorAll('.slot-card')];
let activeFilter = 'all';
function applyFilter() {{
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  cards.forEach(c => {{
    const mF = activeFilter === 'all' || (activeFilter === 'road' && c.dataset.road === '1') || (activeFilter === 'hl' && c.dataset.hl === '1') || c.dataset.cond === activeFilter;
    c.style.display = (mF && (!q || c.dataset.search.includes(q))) ? '' : 'none';
  }});
}}
document.querySelectorAll('.filter-btn').forEach(b => b.onclick = () => {{
  document.querySelectorAll('.filter-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active'); activeFilter = b.dataset.filter; applyFilter();
}});
document.getElementById('searchBox').oninput = applyFilter;
</script></body></html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export")
    for name in ("config", "model-lock", "stage0", "dataset", "shared-manifest", "sample", "baseline", "round5", "out"):
        p_exp.add_argument("--" + name, type=Path, required=True)
    p_exp.add_argument("--shared-sha256", required=True)
    p_exp.add_argument("--variants", default="R5.0,R5.1,R5.2,R5.3,R5.4")

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--report-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        export_round5(args)
    else:
        publish_local(args.report_dir)


if __name__ == "__main__":
    main()
