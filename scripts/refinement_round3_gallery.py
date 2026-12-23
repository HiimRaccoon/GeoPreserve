"""Export native 1536x662 Round-3 gallery, Strength Map visualizations, metrics CSVs, and interactive HTML."""

import argparse
import csv
import hashlib
import json
import math
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CODES = "ABCD"
SHA = "ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a"
NATIVE_SIZE = (1536, 662)
GALLERY_VARIANTS = ("Original", "T", "R3.0", "R3.1", "R3.2", "R3.3", "S_R31", "S_R32")
METRIC_VARIANTS = ("G0", "R3.0", "R3.1", "R3.2", "R3.3", "R3.3_R30")
HIGHLIGHT_IDS = ("A03", "A05", "B08", "B09", "C05", "D02", "D07", "D10")

VARIANT_LABELS = {
    "Original": "Original",
    "T": "Exposure Only (T)",
    "R3.0": "R3.0 (Baseline + G7-24px)",
    "R3.1": "R3.1 (+ Adaptive DiffDiff)",
    "R3.2": "R3.2 (+ Spatial Smooth)",
    "R3.3": "R3.3 (+ Light-aware)",
    "S_R31": "Strength Map R3.1",
    "S_R32": "Strength Map R3.2",
}


def _load_font(size):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _save_jpeg(array_or_img, path, quality=88):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = array_or_img if isinstance(array_or_img, Image.Image) else Image.fromarray(array_or_img)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def _inferno_lut():
    """256x3 Inferno-like perceptually uniform LUT for strength [0.00 .. 0.80]."""
    import numpy as np

    stops = np.array([
        [0.00, 12, 16, 28],
        [0.15, 56, 16, 98],
        [0.35, 140, 35, 110],
        [0.55, 212, 72, 66],
        [0.78, 248, 152, 28],
        [1.00, 252, 245, 164],
    ], dtype=np.float32)
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.rint(np.interp(xs, stops[:, 0], stops[:, c + 1])).astype(np.uint8)
    return lut


def render_strength_rgb(strength_map, caps, vmax=0.80):
    """Render native-resolution RGB visualization of strength map with K/L dimmed backdrop."""
    import numpy as np
    from geocera.generation.policy import INPAINT, LIGHT

    lut = _inferno_lut()
    idx = np.clip(np.rint(np.clip(strength_map / vmax, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    rgb = lut[idx].copy()
    # Distinguish Keep (dark slate) vs Light-only (muted olive-navy) where S == 0
    zero_r = (caps != INPAINT)
    keep_mask = zero_r & (caps != LIGHT)
    light_mask = zero_r & (caps == LIGHT)
    rgb[keep_mask] = np.array([18, 24, 34], dtype=np.uint8)
    rgb[light_mask] = np.array([34, 48, 44], dtype=np.uint8)
    return rgb


def _draw_colorbar(draw, x, y, w, h, vmax=0.80):
    lut = _inferno_lut()
    for i in range(w):
        ci = int(round(i / max(1, w - 1) * 255))
        color = tuple(int(v) for v in lut[ci])
        draw.line([(x + i, y), (x + i, y + h)], fill=color)
    draw.rectangle([x, y, x + w, y + h], outline="#9ab3cf", width=1)
    font = _load_font(15)
    for frac, label in ((0.0, "0.00"), (0.375, "0.30 (sw)"), (0.4375, "0.35 (road)"), (1.0, f"{vmax:.2f} (sky)")):
        tx = x + int(frac * w)
        draw.text((min(x + w - 80, max(x, tx - 14)), y + h + 3), label, fill="#dbe8f8", font=font)


def _compose_strength_sheet(key, route, origin, caps, s_r31, s_r32, s31_sum, s32_sum):
    """2x2 Strength Map diagnostic sheet comparing K/L/R, R3.1 raw S, R3.2 smoothed S, and |R3.2-R3.1|."""
    import numpy as np

    pw, ph = 768, 331
    pad, hdr_h, lbl_h, bar_h = 14, 72, 30, 56
    w = pad * 3 + pw * 2
    h = hdr_h + 2 * (lbl_h + ph + pad) + bar_h
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(16)
    f_lbl = _load_font(16)

    draw.text((pad, 8), f"{key} · {route['source_id']} (cond {route['executed_condition']}, {route['group']}) — Adaptive Strength Map",
              fill="#ffffff", font=f_title)
    parts = []
    for lbl in ("sky", "cloud", "road", "sidewalk"):
        if lbl in s31_sum["by_label"]:
            v31 = s31_sum["by_label"][lbl]
            v32 = s32_sum["by_label"].get(lbl, v31)
            parts.append(f"{lbl}: {v31['mean']:.3f}→{v32['mean']:.3f} [{v31['min']:.2f}..{v31['max']:.2f}]")
    draw.text((pad, 40), "Mean S (R3.1→R3.2): " + (" | ".join(parts) if parts else "no Inpaint"), fill="#a5dcff", font=f_sub)

    palette = np.array([[220, 68, 78], [244, 205, 58], [38, 198, 118]], dtype=np.uint8)
    klr = np.rint(origin * 0.55 + palette[caps] * 0.45).astype(np.uint8)
    s31_rgb = render_strength_rgb(s_r31, caps)
    s32_rgb = render_strength_rgb(s_r32, caps)
    diff = np.abs(s_r32 - s_r31)
    max_diff = float(diff.max())
    diff_vis = render_strength_rgb(np.clip(diff * 5.0, 0.0, 0.80), caps)

    panels = [
        ("Permissions: K (đỏ) / L (vàng) / R (xanh)", klr),
        (f"R3.1 Raw Adaptive S (mean R={s31_sum['inpaint_mean']:.3f}, max={s31_sum['inpaint_max']:.3f})", s31_rgb),
        (f"R3.2 Spatially Smoothed S (mean R={s32_sum['inpaint_mean']:.3f}, max={s32_sum['inpaint_max']:.3f})", s32_rgb),
        (f"|R3.2 − R3.1| ×5 (max Δ={max_diff:.4f}, non-R max={s32_sum['non_inpaint_max']:.4f})", diff_vis),
    ]
    for idx, (label, arr) in enumerate(panels):
        c, r = idx % 2, idx // 2
        x = pad + c * (pw + pad)
        y = hdr_h + r * (lbl_h + ph + pad)
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 8, y + 5), label, fill="#ecf3ff", font=f_lbl)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))

    _draw_colorbar(draw, pad, h - bar_h + 6, w - 2 * pad, 18, vmax=0.80)
    return canvas


def _compose_board(key, route, imgs, s31_rgb, s32_rgb, metrics):
    """2x4 overview board for inspecting all 40 sources directly."""
    pw, ph = 620, 267
    pad, hdr_h, lbl_h = 12, 62, 26
    w = pad * 5 + pw * 4
    h = hdr_h + 2 * (lbl_h + ph + pad) + pad
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(15)
    f_lbl = _load_font(15)

    r30, r31, r32, r33 = (metrics[v] for v in ("R3.0", "R3.1", "R3.2", "R3.3"))
    draw.text((pad, 8), f"{key} · {route['source_id']} | cond {route['executed_condition']} ({route['group']}, gain {route['gain']:.2f})",
              fill="#ffffff", font=f_title)
    draw.text(
        (pad, 36),
        f"DINO R3.0/3.1/3.2/3.3: {r30['dino_cosine']:.3f} / {r31['dino_cosine']:.3f} / {r32['dino_cosine']:.3f} / {r33['dino_cosine']:.3f}   |   "
        f"LPIPS(O→Syn): {r30['lpips_original_B3']:.3f} / {r31['lpips_original_B3']:.3f} / {r32['lpips_original_B3']:.3f} / {r33['lpips_original_B3']:.3f}   |   "
        f"SmoothΔ: {'YES' if r32.get('smoothed_changed') else 'no'}   |   R3.3Δ: {'YES' if r33.get('changed_vs_r32') else 'no'}",
        fill="#a5dcff", font=f_sub,
    )

    panels = [
        ("Original", imgs["Original"]),
        ("T (Exposure Only)", imgs["T"]),
        ("R3.0 (Baseline + G7-24px)", imgs["R3.0"]),
        ("R3.1 (+ Adaptive DiffDiff)", imgs["R3.1"]),
        ("R3.1 Strength Map (0→0.80)", s31_rgb),
        ("R3.2 Strength Map (Smoothed)", s32_rgb),
        ("R3.2 (+ Spatial Smooth)", imgs["R3.2"]),
        ("R3.3 (+ Light-aware)", imgs["R3.3"]),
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


def _compose_highlight(title, subtitle, top_panels, bottom_crops=None):
    """Native 1536x662 2x2 showcase sheet + optional 1:1 native pixel crops."""
    import numpy as np

    pad, hdr_h, lbl_h = 16, 84, 38
    pw, ph = NATIVE_SIZE
    total_w = pad * 3 + pw * 2  # 3120 px
    top_h = hdr_h + 2 * (lbl_h + ph + pad)
    bot_h = 0
    if bottom_crops:
        crop_h = max(arr.shape[0] for _, arr in bottom_crops)
        bot_h = 46 + lbl_h + crop_h + pad

    f_title, f_sub, f_lbl = _load_font(28), _load_font(20), _load_font(21)
    canvas = Image.new("RGB", (total_w, top_h + bot_h), "#101924")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, fill="#ffffff", font=f_title)
    draw.text((pad, 46), subtitle, fill="#a5dcff", font=f_sub)

    for idx, (label, rgb) in enumerate(top_panels):
        col, row = idx % 2, idx // 2
        x = pad + col * (pw + pad)
        y = hdr_h + row * (lbl_h + ph + pad)
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 12, y + 6), label, fill="#ecf3ff", font=f_lbl)
        im = Image.fromarray(np.asarray(rgb))
        if im.size != NATIVE_SIZE:
            raise ValueError(f"Refusing non-native top panel {label}: {im.size} != {NATIVE_SIZE}")
        canvas.paste(im, (x, y + lbl_h))

    if bottom_crops:
        by = top_h + 6
        draw.line([(pad, by), (total_w - pad, by)], fill="#3a4f6b", width=2)
        draw.text((pad, by + 10), "Cận cảnh 1:1 pixel gốc (không phóng đại / không nội suy):",
                  fill="#ffd580", font=f_sub)
        n = len(bottom_crops)
        crop_w = bottom_crops[0][1].shape[1]
        gap = (total_w - 2 * pad - n * crop_w) // max(1, n - 1) if n > 1 else 0
        start_x = pad if n > 1 else (total_w - crop_w) // 2
        cy = top_h + 46
        for idx, (label, patch) in enumerate(bottom_crops):
            x = start_x + idx * (crop_w + gap)
            w_p, h_p = patch.shape[1], patch.shape[0]
            draw.rectangle([x, cy, x + w_p - 1, cy + lbl_h - 1], fill="#243850")
            draw.text((x + 12, cy + 6), label, fill="#ffffff", font=f_lbl)
            canvas.paste(Image.fromarray(np.asarray(patch)), (x, cy + lbl_h))
    return canvas


def export_round3(args):
    """Run on UIT h200node01: verify and export all Round-3 native JPEGs, strength maps, boards, highlights, staged JSONs."""
    import numpy as np
    from geocera.generation.color import reference
    from geocera.generation.policy import permissions
    from geocera.generation.runner import LockedSources, pixel_hash, read_png

    sample_bytes = args.sample.read_bytes()
    if hashlib.sha256(sample_bytes).hexdigest() != SHA:
        raise ValueError("Sample lock SHA-256 mismatch")
    sample = [json.loads(line) for line in sample_bytes.splitlines() if line.strip()]
    data = LockedSources(args)

    for sub in ("native", "strength", "boards", "highlights", "staged"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    manifest = {"native_size": list(NATIVE_SIZE), "missing": [], "slots": {}, "highlights": {}}
    total_written = 0
    strength_overview_items = []
    overview_ids = ("A03", "A05", "B09", "C01", "C07", "D02", "D09", "D10")

    for route in sample:
        key = route["sample_id"]
        code = route["executed_condition"]
        origin, regions, masks, protected, ui = data.source(route["source_id"])
        shape = origin.shape[:2]
        if (shape[1], shape[0]) != NATIVE_SIZE:
            raise ValueError(f"Unexpected native size for {key}: {shape}")
        t_rgb = reference(origin, route["gain"], ui)
        caps = permissions(regions, masks, protected, "B3", code)

        g0_rec = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        if pixel_hash(origin) != route["source_hash"] or pixel_hash(t_rgb) != g0_rec["T_pixel_hash"]:
            raise ValueError(f"Source or T pixel hash mismatch for {key}")

        imgs = {"Original": origin, "T": t_rgb}
        metrics = {"G0": g0_rec}
        for v in ("R3.0", "R3.1", "R3.2", "R3.3", "R3.3_R30"):
            m_path = args.round3 / v / "metrics" / f"{key}.json"
            png_path = args.round3 / v / "run" / "B3" / key / "synthetic.png"
            if not m_path.exists() or not png_path.exists():
                manifest["missing"].append({"sample_id": key, "variant": v})
                continue
            rec = json.loads(m_path.read_text())
            arr = read_png(png_path, shape)
            if pixel_hash(arr) != rec["output_pixel_hash"]:
                raise ValueError(f"Output pixel hash mismatch: {key} {v}")
            imgs[v] = arr
            metrics[v] = rec

        s_r31 = np.load(args.round3 / "R3.1" / "run" / "B3" / key / "strength.npy")
        s_r32 = np.load(args.round3 / "R3.2" / "run" / "B3" / key / "strength.npy")
        s31_rgb = render_strength_rgb(s_r31, caps)
        s32_rgb = render_strength_rgb(s_r32, caps)
        imgs["S_R31"] = s31_rgb
        imgs["S_R32"] = s32_rgb

        # Save native 1536x662 JPEGs with exact bit-identical dedup
        slot_files = {}
        for v in ("Original", "T", "R3.0", "R3.1", "S_R31"):
            rel = f"native/{key}/{v}.jpg"
            sha, size = _save_jpeg(imgs[v], args.out / rel, quality=88)
            slot_files[v] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        if np.array_equal(s_r32, s_r31):
            slot_files["S_R32"] = {**slot_files["S_R31"], "dedup_of": "S_R31"}
        else:
            rel = f"native/{key}/S_R32.jpg"
            sha, size = _save_jpeg(s32_rgb, args.out / rel, quality=88)
            slot_files["S_R32"] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        if np.array_equal(imgs["R3.2"], imgs["R3.1"]):
            slot_files["R3.2"] = {**slot_files["R3.1"], "dedup_of": "R3.1"}
        else:
            rel = f"native/{key}/R3.2.jpg"
            sha, size = _save_jpeg(imgs["R3.2"], args.out / rel, quality=88)
            slot_files["R3.2"] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        if np.array_equal(imgs["R3.3"], imgs["R3.2"]):
            base_ref = slot_files["R3.2"]["dedup_of"] or "R3.2"
            slot_files["R3.3"] = {**slot_files["R3.2"], "dedup_of": base_ref}
        else:
            rel = f"native/{key}/R3.3.jpg"
            sha, size = _save_jpeg(imgs["R3.3"], args.out / rel, quality=88)
            slot_files["R3.3"] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        if "R3.3_R30" in imgs:
            if np.array_equal(imgs["R3.3_R30"], imgs["R3.0"]):
                slot_files["R3.3_R30"] = {**slot_files["R3.0"], "dedup_of": "R3.0"}
            else:
                rel = f"native/{key}/R3.3_R30.jpg"
                sha, size = _save_jpeg(imgs["R3.3_R30"], args.out / rel, quality=88)
                slot_files["R3.3_R30"] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                total_written += 1

        manifest["slots"][key] = slot_files

        # Strength sheet & overview board
        s_sheet = _compose_strength_sheet(
            key, route, origin, caps, s_r31, s_r32,
            metrics["R3.1"]["strength_summary"], metrics["R3.2"]["strength_summary"],
        )
        _save_jpeg(s_sheet, args.out / f"strength/{key}.jpg", quality=88)

        board = _compose_board(key, route, imgs, s31_rgb, s32_rgb, metrics)
        _save_jpeg(board, args.out / f"boards/{key}.jpg", quality=86)

        if key in overview_ids:
            strength_overview_items.append((key, route, s31_rgb, s32_rgb, metrics["R3.1"]["strength_summary"], metrics["R3.2"]["strength_summary"]))

        # Dedicated large native highlight sheets for key slots
        if key in HIGHLIGHT_IDS:
            sheet = _build_slot_highlight(key, route, imgs, s31_rgb, s32_rgb, metrics)
            rel_hl = f"highlights/highlight-{key}.jpg"
            sha_hl, size_hl = _save_jpeg(sheet, args.out / rel_hl, quality=90)
            manifest["highlights"][key] = {
                "path": rel_hl, "width": sheet.size[0], "height": sheet.size[1],
                "sha256": sha_hl, "bytes": size_hl,
            }

        # Compact staged JSON for local publish
        g0_grid = metrics["R3.0"]["grid"]
        r_edges = sum(int(item.get("edges", 0)) for item in g0_grid.values() if isinstance(item, dict))
        staged = {
            "sample": {
                **{k: route[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group",
                                         "gain", "executed_condition", "noise_seed")},
                "r_grid_edges": r_edges,
                "smoothed_changed": bool(metrics["R3.2"].get("smoothed_changed", False)),
                "r33_changed": bool(metrics["R3.3"].get("changed_vs_r32", False)),
            },
            "variants": {v: _compact_metric(metrics[v]) for v in METRIC_VARIANTS if v in metrics},
            "strength_r31": metrics["R3.1"]["strength_summary"],
            "strength_r32": metrics["R3.2"]["strength_summary"],
            "region_strengths_r31": metrics["R3.1"]["region_strengths"],
        }
        (args.out / "staged" / f"{key}.json").write_text(
            json.dumps(staged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Exported Round-3 native/boards/strength for {key}", flush=True)

    # Aggregate Strength Map overview highlight
    ov_img = _compose_strength_overview(strength_overview_items)
    rel_ov = "highlights/strength-maps-overview.jpg"
    sha_ov, size_ov = _save_jpeg(ov_img, args.out / rel_ov, quality=90)
    manifest["highlights"]["strength_overview"] = {
        "path": rel_ov, "width": ov_img.size[0], "height": ov_img.size[1],
        "sha256": sha_ov, "bytes": size_ov,
    }

    (args.out / "native-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE: wrote {total_written} native 1536x662 JPEGs + 40 boards + 40 strength sheets + {len(manifest['highlights'])} highlights, missing={len(manifest['missing'])}", flush=True)


def _grid_avg(grid, field):
    entries = [(item["edges"], item[field]) for item in grid.values()
               if isinstance(item, dict) and item.get("edges", 0) > 0 and item.get(field) is not None]
    if not entries:
        return None
    total = sum(e for e, _ in entries)
    return sum(e * v for e, v in entries) / total if total else None


def _compact_metric(rec):
    g = rec.get("grid", {})
    rd = rec.get("road", {})
    rd_r = rd.get("R", {}) if isinstance(rd, dict) else {}
    g_on = _grid_avg(g, "B3_on") if isinstance(g, dict) else None
    g_near = _grid_avg(g, "B3_near") if isinstance(g, dict) else None
    g_prop_near = _grid_avg(g, "proposal_near") if isinstance(g, dict) else None
    g_edges = sum(int(item.get("edges", 0)) for item in g.values() if isinstance(item, dict))
    t_lap = rd_r.get("T")
    b3_lap = rd_r.get("B3")
    prop_lap = rd_r.get("proposal")
    return {
        "variant": rec.get("variant", "G0"),
        "output_pixel_hash": rec["output_pixel_hash"],
        "T_pixel_hash": rec.get("T_pixel_hash"),
        "keep_pixel_error": rec["keep_pixel_error"],
        "runtime_seconds": rec.get("runtime_seconds"),
        "peak_allocated_bytes": rec.get("peak_allocated_bytes"),
        "reused_proposal": rec.get("reused_proposal"),
        "smoothed_changed": rec.get("smoothed_changed"),
        "changed_vs_r32": rec.get("changed_vs_r32"),
        "active_steps": (rec.get("observed") or {}).get("active_steps"),
        "lpips_original_B3": rec["lpips_original_B3"],
        "lpips_T_B3": rec["lpips_T_B3"],
        "lpips_proposal_B3": rec.get("lpips_proposal_B3"),
        "lpips_G0_B3": rec.get("lpips_G0_B3", 0.0),
        "dino_cosine": rec["dino_cosine"],
        "depth_consistency": rec["depth_consistency"],
        "grid_edges": g_edges,
        "grid_residual_on": g_on,
        "grid_residual_near": g_near,
        "grid_proposal_near": g_prop_near,
        "grid_jump_ratio": (g_on / g_near) if (g_on is not None and g_near) else None,
        "road_R_lap": b3_lap,
        "road_T_lap": t_lap,
        "road_texture_ratio": (b3_lap / t_lap) if (b3_lap is not None and t_lap) else None,
        "road_proposal_ratio": (prop_lap / t_lap) if (prop_lap is not None and t_lap) else None,
        "road_inpaint_pixels": int(rd_r.get("pixels", 0)),
    }


def _build_slot_highlight(key, route, imgs, s31_rgb, s32_rgb, metrics):
    if key == "A03":
        y0, y1, x0, x1 = 0, 320, 420, 1160
        return _compose_highlight(
            "A03 · Greenland (Tail | cond A · Âm u) — R3.0 vs R3.1/R3.2 Adaptive Strength & Sky Smoothing",
            "Bầu trời được làm mượt Strength Map giữa các ô XAI 3×3 ở R3.2; độ bảo toàn núi/đường ống và độ tự nhiên mây âm u.",
            [
                ("Original (1536×662)", imgs["Original"]),
                ("R3.0 · G6 + G7-24px baseline (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
                ("R3.2 · Adaptive + Spatial Smooth (1536×662)", imgs["R3.2"]),
            ],
            bottom_crops=[
                ("R3.0 sky (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.1 sky (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
                ("R3.2 sky (1:1)", imgs["R3.2"][y0:y1, x0:x1]),
                ("R3.2 Strength Map (1:1)", s32_rgb[y0:y1, x0:x1]),
            ],
        )
    if key == "A05":
        y0, y1, x0, x1 = 40, 360, 540, 1280
        return _compose_highlight(
            "A05 · Luxembourg (Tail | cond A | 1.201 cạnh XAI-R) — Biên XAI R↔L ở R3.0, R3.2, R3.3 và R3.3 trên R3.0",
            "Đối chiếu trực tiếp R3.0 (feather về T), R3.3_R30 (feather về ratio_L×T trên proposal R3.0), R3.2 và R3.3 (DiffDiff giữ L ở S=0).",
            [
                ("R3.0 · G6 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.3_R30 · Light-aware trên proposal R3.0 (1536×662)", imgs["R3.3_R30"]),
                ("R3.2 · DiffDiff + Smooth (1536×662)", imgs["R3.2"]),
                ("R3.3 · DiffDiff + Smooth + Light-aware (1536×662)", imgs["R3.3"]),
            ],
            bottom_crops=[
                ("R3.0 seam (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.3_R30 seam (1:1)", imgs["R3.3_R30"][y0:y1, x0:x1]),
                ("R3.2 seam (1:1)", imgs["R3.2"][y0:y1, x0:x1]),
                ("R3.3 seam (1:1)", imgs["R3.3"][y0:y1, x0:x1]),
            ],
        )
    if key == "B08":
        y0, y1, x0, x1 = 342, 662, 160, 900
        return _compose_highlight(
            "B08 · Slovenia (Medium | cond B · Mưa nhẹ) — Trần strength đường 0.35 trên mặt đường sỏi trắng",
            "So sánh texture mặt đường sỏi trắng giữa T, R3.0 (strength 0.65 toàn ảnh) và R3.1/R3.3 (road s_max = 0.35 qua Differential Diffusion).",
            [
                ("Original (1536×662)", imgs["Original"]),
                ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff · road ≤ 0.35 (1536×662)", imgs["R3.1"]),
                ("Strength Map R3.1 (sky≤0.80, road≤0.35)", s31_rgb),
            ],
            bottom_crops=[
                ("T road (1:1)", imgs["T"][y0:y1, x0:x1]),
                ("R3.0 road (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.1 road (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
                ("R3.3 road (1:1)", imgs["R3.3"][y0:y1, x0:x1]),
            ],
        )
    if key == "B09":
        ry0, ry1, rx0, rx1 = 342, 662, 400, 1140
        sy0, sy1, sx0, sx1 = 30, 350, 760, 1500
        return _compose_highlight(
            "B09 · Åland (Tail | cond B | 1.020 cạnh XAI-R) — Mặt đường & Biên trời XAI ở R3.0 → R3.3",
            "Kiểm tra đồng thời độ sạch mặt đường (road s_max=0.35) và biên chữ nhật góc trời phải sau Spatial Smoothing (R3.2) + Light-aware (R3.3).",
            [
                ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
                ("R3.2 · + Spatial Smooth (1536×662)", imgs["R3.2"]),
                ("R3.3 · + Light-aware (1536×662)", imgs["R3.3"]),
            ],
            bottom_crops=[
                ("R3.0 road (1:1)", imgs["R3.0"][ry0:ry1, rx0:rx1]),
                ("R3.3 road (1:1)", imgs["R3.3"][ry0:ry1, rx0:rx1]),
                ("R3.0 sky seam (1:1)", imgs["R3.0"][sy0:sy1, sx0:sx1]),
                ("R3.3 sky seam (1:1)", imgs["R3.3"][sy0:sy1, sx0:sx1]),
            ],
        )
    if key == "C05":
        y0, y1, x0, x1 = 342, 662, 200, 940
        return _compose_highlight(
            "C05 · Northern Mariana Islands (Tail | cond C · Chạng vạng) — Giảm hạt mặt đường bằng trần road 0.35",
            "Differential Diffusion giữ sky ở strength cao để đổi ánh sáng chạng vạng nhưng hạ road xuống ≤0.35 để triệt tiêu hạt trắng giả trên nhựa đường.",
            [
                ("Original (1536×662)", imgs["Original"]),
                ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
                ("Strength Map R3.1 (sky≤0.80, road≤0.35)", s31_rgb),
            ],
            bottom_crops=[
                ("T road (1:1)", imgs["T"][y0:y1, x0:x1]),
                ("R3.0 road (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.1 road (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
                ("R3.3 road (1:1)", imgs["R3.3"][y0:y1, x0:x1]),
            ],
        )
    if key == "D02":
        y0, y1, x0, x1 = 342, 662, 380, 1120
        return _compose_highlight(
            "D02 · United Arab Emirates (Medium | cond D · Đêm) — Đường đua & Trần strength road 0.35",
            "So sánh vạch đường giả và hạt nhựa đường ban đêm giữa T, R3.0 (strength 0.80 toàn vùng R) và R3.1/R3.2/R3.3 (road ≤ 0.35).",
            [
                ("T / Exposure Only (1536×662)", imgs["T"]),
                ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
                ("R3.2 · + Spatial Smooth (1536×662)", imgs["R3.2"]),
            ],
            bottom_crops=[
                ("T track (1:1)", imgs["T"][y0:y1, x0:x1]),
                ("R3.0 track (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.1 track (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
                ("R3.2 track (1:1)", imgs["R3.2"][y0:y1, x0:x1]),
            ],
        )
    if key == "D07":
        y0, y1, x0, x1 = 70, 390, 0, 740
        return _compose_highlight(
            "D07 · Pakistan (Tail | cond D · Đêm | 613 cạnh XAI-R) — Biên R↔K trên trời đêm ở R3.0 → R3.3",
            "Kiểm tra tính liên tục bầu trời đêm qua biên R↔K và giữ nguyên từng byte pháo đài cổ (Keep error = 0).",
            [
                ("Original (1536×662)", imgs["Original"]),
                ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
                ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
                ("R3.3 · + Smooth + Light-aware (1536×662)", imgs["R3.3"]),
            ],
            bottom_crops=[
                ("T sky (1:1)", imgs["T"][y0:y1, x0:x1]),
                ("R3.0 sky (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
                ("R3.1 sky (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
                ("R3.3 sky (1:1)", imgs["R3.3"][y0:y1, x0:x1]),
            ],
        )
    # D10
    y0, y1, x0, x1 = 40, 360, 576, 1316
    return _compose_highlight(
        "D10 · Ecuador (Medium | cond D · Đêm) — Bảo toàn địa lý & Kiểm tra hallucination trên trời đêm",
        "Đường chân trời phẳng không có núi cao; đối chiếu khả năng chống bịa địa hình giữa R3.0, R3.1, R3.2 và Strength Map.",
        [
            ("Original (1536×662)", imgs["Original"]),
            ("R3.0 · G1 + G7-24px (1536×662)", imgs["R3.0"]),
            ("R3.1 · Adaptive DiffDiff (1536×662)", imgs["R3.1"]),
            ("R3.2 · + Spatial Smooth (1536×662)", imgs["R3.2"]),
        ],
        bottom_crops=[
            ("Original horizon (1:1)", imgs["Original"][y0:y1, x0:x1]),
            ("R3.0 horizon (1:1)", imgs["R3.0"][y0:y1, x0:x1]),
            ("R3.1 horizon (1:1)", imgs["R3.1"][y0:y1, x0:x1]),
            ("R3.2 Strength Map (1:1)", s32_rgb[y0:y1, x0:x1]),
        ],
    )


def _compose_strength_overview(items):
    """4x4 grid showing R3.1 raw vs R3.2 smoothed Strength Maps for 8 representative slots."""
    pw, ph = 520, 224
    pad, hdr_h, lbl_h, bar_h = 12, 66, 26, 52
    w = pad * 5 + pw * 4
    h = hdr_h + 4 * (lbl_h + ph + pad) + bar_h
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(24), _load_font(16), _load_font(14)
    draw.text((pad, 8), "GeoCERA Round 3 — Bản đồ Adaptive Strength (R3.1 thô vs R3.2 làm mượt Neumann)", fill="#ffffff", font=f_title)
    draw.text((pad, 40), "Chỉ vùng Inpaint (R) có S > 0 (sky/cloud ≤ 0.80, road ≤ 0.35, sidewalk ≤ 0.30); Keep (xám đậm) & Light-only (xanh rêu tối) luôn giữ S = 0.00.", fill="#a5dcff", font=f_sub)

    for idx, (key, route, s31_rgb, s32_rgb, sum31, sum32) in enumerate(items[:8]):
        row = idx // 2
        col_pair = (idx % 2) * 2
        for sub_c, (tag, rgb, s_sum) in enumerate((("R3.1 Raw", s31_rgb, sum31), ("R3.2 Smooth", s32_rgb, sum32))):
            c = col_pair + sub_c
            x = pad + c * (pw + pad)
            y = hdr_h + row * (lbl_h + ph + pad)
            draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
            draw.text((x + 6, y + 5), f"{key} ({route['executed_condition']}) · {tag} · mean R={s_sum['inpaint_mean']:.3f}",
                      fill="#ecf3ff", font=f_lbl)
            im = Image.fromarray(rgb).resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + lbl_h))

    _draw_colorbar(draw, pad, h - bar_h + 6, w - 2 * pad, 16, vmax=0.80)
    return canvas


def _mean_std(values):
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None, None, 0
    m = sum(clean) / len(clean)
    if len(clean) == 1:
        return m, 0.0, 1
    var = sum((x - m) ** 2 for x in clean) / (len(clean) - 1)
    return m, math.sqrt(var), len(clean)


def publish_local(report_dir: Path):
    """Run locally (pure Python + PIL): generate CSVs, observations.jsonl, and interactive native index.html."""
    staged_dir = report_dir / "staged"
    staged_files = sorted(staged_dir.glob("*.json"))
    if len(staged_files) != 40:
        raise ValueError(f"Expected 40 staged slot JSONs in {staged_dir}, found {len(staged_files)}")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in staged_files]
    manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("missing"):
        raise ValueError(f"Missing native artifacts: {manifest['missing']}")

    # Strictly verify every referenced native JPEG exists and is 1536x662
    verified = set()
    for key, files in manifest["slots"].items():
        for v in GALLERY_VARIANTS:
            p = report_dir / files[v]["path"]
            if p not in verified:
                with Image.open(p) as im:
                    if im.size != NATIVE_SIZE:
                        raise ValueError(f"Non-native image {p}: {im.size} != {NATIVE_SIZE}")
                verified.add(p)

    # 1. observations.jsonl
    with (report_dir / "observations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 2. per-slot.csv
    metric_cols = [
        "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3",
        "dino_cosine", "depth_consistency", "keep_pixel_error",
        "grid_edges", "grid_residual_on", "grid_residual_near", "grid_proposal_near", "grid_jump_ratio",
        "road_R_lap", "road_T_lap", "road_texture_ratio", "road_proposal_ratio",
        "runtime_seconds", "active_steps",
    ]
    with (report_dir / "per-slot.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["sample_id", "source_id", "slot_id", "group", "condition", "gain",
                      "r_grid_edges", "variant", "reused_proposal", "smoothed_changed", "changed_vs_r32",
                      *metric_cols]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            s = rec["sample"]
            for v in METRIC_VARIANTS:
                vm = rec["variants"][v]
                w.writerow({
                    "sample_id": s["sample_id"], "source_id": s["source_id"], "slot_id": s["slot_id"],
                    "group": s["group"], "condition": s["executed_condition"], "gain": s["gain"],
                    "r_grid_edges": s["r_grid_edges"], "variant": v,
                    "reused_proposal": vm.get("reused_proposal"),
                    "smoothed_changed": vm.get("smoothed_changed"),
                    "changed_vs_r32": vm.get("changed_vs_r32"),
                    **{c: vm.get(c) for c in metric_cols},
                })

    # 3. summary.csv (mean, std, paired delta vs G0, paired delta vs R3.0)
    summary_metrics = [
        "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3",
        "dino_cosine", "depth_consistency",
        "grid_residual_on", "grid_residual_near", "grid_jump_ratio",
        "road_R_lap", "road_texture_ratio", "keep_pixel_error",
    ]
    groups = [(c, [r for r in records if r["sample"]["executed_condition"] == c]) for c in CODES]
    groups.append(("All", records))
    with (report_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "condition", "variant", "metric", "n", "mean", "std",
            "delta_vs_G0_mean", "delta_vs_G0_std", "delta_vs_R30_mean", "delta_vs_R30_std",
        ])
        w.writeheader()
        for cond, subset in groups:
            for v in METRIC_VARIANTS:
                for m in summary_metrics:
                    vals = [r["variants"][v].get(m) for r in subset]
                    d_g0 = [
                        (r["variants"][v].get(m) - r["variants"]["G0"].get(m))
                        if (r["variants"][v].get(m) is not None and r["variants"]["G0"].get(m) is not None) else None
                        for r in subset
                    ]
                    d_r30 = [
                        (r["variants"][v].get(m) - r["variants"]["R3.0"].get(m))
                        if (r["variants"][v].get(m) is not None and r["variants"]["R3.0"].get(m) is not None) else None
                        for r in subset
                    ]
                    mean, std, n = _mean_std(vals)
                    dg0_m, dg0_s, _ = _mean_std(d_g0)
                    dr30_m, dr30_s, _ = _mean_std(d_r30)
                    w.writerow({
                        "condition": cond, "variant": v, "metric": m, "n": n,
                        "mean": "" if mean is None else f"{mean:.6f}",
                        "std": "" if std is None else f"{std:.6f}",
                        "delta_vs_G0_mean": "" if dg0_m is None else f"{dg0_m:.6f}",
                        "delta_vs_G0_std": "" if dg0_s is None else f"{dg0_s:.6f}",
                        "delta_vs_R30_mean": "" if dr30_m is None else f"{dr30_m:.6f}",
                        "delta_vs_R30_std": "" if dr30_s is None else f"{dr30_s:.6f}",
                    })

    # 4. r-grid-subset.csv (7 slots with R-grid edges > 0)
    r_slots = [r for r in records if r["sample"]["r_grid_edges"] > 0]
    with (report_dir / "r-grid-subset.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "condition", "r_grid_edges", "variant",
            "grid_residual_on", "grid_residual_near", "grid_jump_ratio", "dino_cosine", "lpips_original_B3",
        ])
        w.writeheader()
        for r in r_slots:
            s = r["sample"]
            for v in METRIC_VARIANTS:
                vm = r["variants"][v]
                w.writerow({
                    "sample_id": s["sample_id"], "condition": s["executed_condition"],
                    "r_grid_edges": s["r_grid_edges"], "variant": v,
                    "grid_residual_on": vm.get("grid_residual_on"),
                    "grid_residual_near": vm.get("grid_residual_near"),
                    "grid_jump_ratio": vm.get("grid_jump_ratio"),
                    "dino_cosine": vm.get("dino_cosine"),
                    "lpips_original_B3": vm.get("lpips_original_B3"),
                })

    # 5. strength-distribution.csv
    with (report_dir / "strength-distribution.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "condition", "semantic_label", "slots_present", "total_inpaint_pixels",
            "r31_pix_weighted_mean", "r31_slot_mean", "r31_min", "r31_max",
            "r32_pix_weighted_mean", "r32_slot_mean", "r32_min", "r32_max",
        ])
        w.writeheader()
        for cond, subset in groups:
            for lbl in ("sky", "cloud", "road", "sidewalk"):
                p31, m31, mn31, mx31 = [], [], [], []
                p32, m32, mn32, mx32 = [], [], [], []
                for r in subset:
                    d31 = r["strength_r31"]["by_label"].get(lbl)
                    d32 = r["strength_r32"]["by_label"].get(lbl)
                    if d31:
                        p31.append(d31["pixels"]); m31.append(d31["mean"]); mn31.append(d31["min"]); mx31.append(d31["max"])
                    if d32:
                        p32.append(d32["pixels"]); m32.append(d32["mean"]); mn32.append(d32["min"]); mx32.append(d32["max"])
                if not p31:
                    continue
                tot_px = sum(p31)
                pw31 = sum(p * m for p, m in zip(p31, m31)) / tot_px
                pw32 = sum(p * m for p, m in zip(p32, m32)) / max(1, sum(p32))
                w.writerow({
                    "condition": cond, "semantic_label": lbl, "slots_present": len(p31),
                    "total_inpaint_pixels": tot_px,
                    "r31_pix_weighted_mean": f"{pw31:.6f}", "r31_slot_mean": f"{sum(m31)/len(m31):.6f}",
                    "r31_min": f"{min(mn31):.6f}", "r31_max": f"{max(mx31):.6f}",
                    "r32_pix_weighted_mean": f"{pw32:.6f}", "r32_slot_mean": f"{sum(m32)/len(m32):.6f}",
                    "r32_min": f"{min(mn32):.6f}", "r32_max": f"{max(mx32):.6f}",
                })

    # 6. Interactive HTML gallery
    build_html(report_dir, records, manifest)
    print(f"Published Round-3 CSVs, observations.jsonl, and index.html ({len(verified)} verified native 1536x662 JPEGs)", flush=True)


def build_html(report_dir: Path, records=None, manifest=None):
    if records is None:
        records = [json.loads(l) for l in (report_dir / "observations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if manifest is None:
        manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    notes = {}
    if (report_dir / "visual-review.csv").exists():
        with (report_dir / "visual-review.csv").open(newline="", encoding="utf-8") as f:
            notes = {r["sample_id"]: r["observation"] for r in csv.DictReader(f)}

    js_slots = {}
    cards_html = []
    for rec in records:
        s = rec["sample"]
        key = s["sample_id"]
        cond = s["executed_condition"]
        r_edges = s["r_grid_edges"]
        sm_chg = s["smoothed_changed"]
        files = manifest["slots"][key]

        v_map = {}
        thumbs = []
        for v in GALLERY_VARIANTS:
            info = files[v]
            v_map[v] = {"path": info["path"], "label": VARIANT_LABELS[v], "dedup_of": info["dedup_of"]}
            dedup_tag = f' <span class="dedup">(= {info["dedup_of"]})</span>' if info["dedup_of"] else ""
            thumbs.append(
                f'<figure class="tile">'
                f'<a href="{escape(info["path"])}" class="open-native" data-slot="{key}" data-variant="{v}" title="Click xem native 1536×662">'
                f'<img src="{escape(info["path"])}" alt="{key} {VARIANT_LABELS[v]}" loading="lazy"></a>'
                f'<figcaption>{escape(VARIANT_LABELS[v])}{dedup_tag}</figcaption></figure>'
            )

        r30, r31, r32, r33 = (rec["variants"][x] for x in ("R3.0", "R3.1", "R3.2", "R3.3"))
        is_hl = key in HIGHLIGHT_IDS
        js_slots[key] = {
            "source_id": s["source_id"], "group": s["group"], "condition": cond,
            "gain": s["gain"], "r_grid_edges": r_edges, "variants": v_map,
        }
        badges = [
            f'<span class="badge">Mã {cond}</span>',
            f'<span class="badge">{escape(s["group"])}</span>',
            f'<span class="badge">gain {s["gain"]:.2f}</span>',
            f'<span class="badge">DINO R3.0/3.1/3.2/3.3: {r30["dino_cosine"]:.3f}/{r31["dino_cosine"]:.3f}/{r32["dino_cosine"]:.3f}/{r33["dino_cosine"]:.3f}</span>',
            f'<span class="badge">S mean R: {rec["strength_r31"]["inpaint_mean"]:.3f}→{rec["strength_r32"]["inpaint_mean"]:.3f}</span>',
        ]
        if sm_chg:
            badges.append('<span class="badge smooth">Smooth R3.2 đổi S</span>')
        if r_edges > 0:
            badges.append(f'<span class="badge xai">Biên XAI-R: {r_edges} cạnh</span>')
        if is_hl:
            badges.append(f'<a class="badge hl" href="highlights/highlight-{key}.jpg" target="_blank">Ảnh so sánh lớn ★</a>')

        cards_html.append(
            f'<article class="slot-card" id="{key}" data-cond="{cond}" data-xai="{1 if r_edges > 0 else 0}" '
            f'data-smooth="{1 if sm_chg else 0}" data-hl="{1 if is_hl else 0}" '
            f'data-search="{escape((key + " " + s["source_id"]).lower())}">'
            f'<div class="card-head"><div><h2>{key} · {escape(s["source_id"])}</h2>'
            f'<div class="badges">{"".join(badges)}</div></div>'
            f'<div class="actions">'
            f'<button type="button" class="btn-compare" data-slot="{key}" data-left="R3.0" data-right="R3.3">⇄ So sánh Trước / Sau (1536×662)</button>'
            f'<a class="btn-board" href="strength/{key}.jpg" target="_blank">Bản đồ Strength</a>'
            f'<a class="btn-board" href="boards/{key}.jpg" target="_blank">Board 8-panel</a>'
            f'</div></div>'
            f'<div class="tile-grid">{"".join(thumbs)}</div>'
            + (f'<p class="note">{escape(notes[key])}</p>' if key in notes else "")
            + '</article>'
        )

    hl_cards = []
    if "strength_overview" in manifest["highlights"]:
        ov = manifest["highlights"]["strength_overview"]
        hl_cards.append(
            f'<div class="hl-card"><a href="{escape(ov["path"])}" target="_blank">'
            f'<img src="{escape(ov["path"])}" alt="Strength Maps Overview" loading="lazy"></a>'
            f'<div class="hl-meta"><strong>Tổng quan Strength Map R3.1 vs R3.2</strong> ({ov["width"]}×{ov["height"]})</div></div>'
        )
    for key in HIGHLIGHT_IDS:
        hl = manifest["highlights"][key]
        hl_cards.append(
            f'<div class="hl-card"><a href="{escape(hl["path"])}" target="_blank">'
            f'<img src="{escape(hl["path"])}" alt="Highlight {key}" loading="lazy"></a>'
            f'<div class="hl-meta"><strong>{key}</strong> ({hl["width"]}×{hl["height"]} native) · <a href="#{key}">Tới slot {key}</a></div></div>'
        )

    html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA Phase 5 Round 3 · Differential Diffusion Native 1536×662 Gallery</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0e1722;color:#ecf3ff;font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1960px;margin:auto;padding:20px 24px 60px}}a{{color:#8fd3ff}}
header{{border-bottom:1px solid #2b3c54;padding-bottom:16px;margin-bottom:20px}}
h1{{font-size:clamp(1.4rem,3vw,2.1rem);margin:0 0 6px}}
.toolbar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}}
.toolbar button,.toolbar input{{background:#19283a;color:#ecf3ff;border:1px solid #445a78;border-radius:6px;padding:6px 12px;font:inherit;cursor:pointer}}
.toolbar button.active{{background:#2e6da4;border-color:#7ec2ff;font-weight:600}}
.toolbar input{{min-width:220px;cursor:text}}
.hl-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px;margin:16px 0 32px}}
.hl-card{{background:#162334;border:1px solid #384d69;border-radius:8px;overflow:hidden}}
.hl-card img{{width:100%;display:block}}
.hl-meta{{padding:10px 14px;font-size:.92rem;color:#d6e4f5}}
.slot-card{{margin:22px 0;background:#152233;border:1px solid #324661;border-radius:10px;padding:14px 16px}}
.card-head{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:12px}}
.card-head h2{{margin:0 0 6px;font-size:1.06rem}}
.badges{{display:flex;flex-wrap:wrap;gap:6px}}
.badge{{font-size:.78rem;padding:2px 8px;border-radius:999px;background:#22344c;color:#c9dcf2;text-decoration:none}}
.badge.xai{{background:#4a3518;color:#ffd98a}}.badge.smooth{{background:#2f2b5c;color:#c8c2ff}}.badge.hl{{background:#1b4d3e;color:#9ff5ce}}
.actions{{display:flex;flex-wrap:wrap;gap:8px}}
.btn-compare,.btn-board{{background:#23466d;color:#fff;border:1px solid #598ec7;border-radius:6px;padding:6px 11px;font-size:.86rem;cursor:pointer;text-decoration:none}}
.btn-board{{background:#1b2c40;border-color:#445a78}}
.tile-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}}
.tile{{margin:0;background:#0f1926;border:1px solid #293a52;border-radius:6px;overflow:hidden}}
.tile img{{width:100%;aspect-ratio:1536/662;object-fit:cover;display:block;transition:transform .15s}}
.tile a:hover img{{transform:scale(1.02)}}
.tile figcaption{{padding:5px 8px;font-size:.8rem;color:#cde0f5;display:flex;justify-content:space-between}}
.dedup{{color:#8ea6c2;font-size:.74rem}}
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
.cmp-wrap.actual-size{{width:1536px;max-width:none}}
.cmp-wrap img{{display:block;width:100%;height:auto;pointer-events:none}}
.cmp-top{{position:absolute;inset:0;overflow:hidden}}
.cmp-top img{{width:100%;height:100%;object-fit:fill}}
.cmp-handle{{position:absolute;top:0;bottom:0;width:3px;background:#ffd54f;box-shadow:0 0 8px #000;pointer-events:none}}
.cmp-handle::after{{content:"⇄";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:#ffd54f;color:#111;width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700}}
.cmp-tag{{position:absolute;top:10px;padding:4px 9px;background:rgba(12,20,30,.82);border:1px solid #6b88ab;border-radius:4px;font-size:.82rem;color:#fff;pointer-events:none}}
.cmp-tag.left{{left:10px}}.cmp-tag.right{{right:10px}}
.cmp-slider{{width:min(1536px,100%);margin-top:10px}}
.presets{{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}}
</style></head><body><main>
<header>
<h1>GeoCERA · Phase 5 Round 3 — Differential Diffusion (R3.0 → R3.3) · Native 1536×662 Gallery</h1>
<p>Đủ <strong>40/40 nguồn khóa</strong> ở độ phân giải gốc <code>1536×662</code>. Click bất kỳ ảnh nào để phóng to 1:1 hoặc mở thanh kéo so sánh trực tiếp giữa <code>Original</code>, <code>T</code>, <code>R3.0</code>, <code>R3.1</code>, <code>R3.2</code>, <code>R3.3</code> và <code>Strength Map</code>.</p>
<p><a href="README.md">Báo cáo Round 3</a> · <a href="summary.csv">Summary &amp; Paired Deltas</a> · <a href="strength-distribution.csv">Phân bố Strength theo nhãn</a> · <a href="r-grid-subset.csv">7 slot biên XAI-R</a> · <a href="per-slot.csv">Per-slot (240 dòng)</a></p>
<div class="toolbar">
  <button class="filter-btn active" data-filter="all">Tất cả (40)</button>
  <button class="filter-btn" data-filter="A">A · Âm u (10)</button>
  <button class="filter-btn" data-filter="B">B · Mưa nhẹ (10)</button>
  <button class="filter-btn" data-filter="C">C · Chạng vạng (10)</button>
  <button class="filter-btn" data-filter="D">D · Đêm (10)</button>
  <button class="filter-btn" data-filter="smooth">R3.2 Smooth đổi S</button>
  <button class="filter-btn" data-filter="xai">7 slot biên XAI-R</button>
  <button class="filter-btn" data-filter="hl">8 ca tiêu biểu</button>
  <input id="searchBox" type="search" placeholder="Tìm mã slot hoặc quốc gia (vd: C05, Ecuador)...">
</div>
</header>
<section id="highlights">
<h2>Ảnh so sánh tiêu biểu &amp; Tổng quan Strength Map (Native 1536×662 + Cận cảnh 1:1)</h2>
<div class="hl-grid">{"".join(hl_cards)}</div>
</section>
<section id="all-slots">
<h2>Toàn bộ 40 nguồn khóa (Click ảnh để xem native 1536×662)</h2>
{"".join(cards_html)}
</section>
</main>

<div class="modal" id="nativeModal">
  <div class="modal-bar"><strong id="nativeTitle"></strong>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button id="prevVarBtn">← Trước</button><button id="nextVarBtn">Sau →</button>
      <button id="toggle11Btn">Chuyển 1:1 (1536×662)</button>
      <button id="switchToCmpBtn">⇄ So sánh Trước/Sau</button>
      <a id="rawLink" href="#" target="_blank">Mở file gốc ↗</a>
      <button id="closeNativeBtn">Đóng (Esc)</button>
    </div>
  </div>
  <div class="modal-body native-view" id="nativeBody"><img id="nativeImg" src="" alt=""></div>
</div>

<div class="modal" id="cmpModal">
  <div class="modal-bar"><strong id="cmpTitle"></strong>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <label>Trái: <select id="cmpLeftSel"></select></label>
      <label>Phải: <select id="cmpRightSel"></select></label>
      <button id="cmpSwapBtn">⇄ Đổi bên</button>
      <button id="cmp11Btn">Chuyển 1:1 (1536×662)</button>
      <button id="closeCmpBtn">Đóng (Esc)</button>
    </div>
  </div>
  <div class="presets" id="cmpPresets"></div>
  <div class="modal-body" id="cmpBody" style="flex-direction:column">
    <div class="cmp-wrap" id="cmpWrap">
      <img id="cmpRightImg" src="" alt="">
      <div class="cmp-top" id="cmpTop"><img id="cmpLeftImg" src="" alt=""></div>
      <div class="cmp-handle" id="cmpHandle"></div>
      <span class="cmp-tag left" id="cmpLeftTag"></span>
      <span class="cmp-tag right" id="cmpRightTag"></span>
    </div>
    <input type="range" min="0" max="100" value="50" class="cmp-slider" id="cmpRange">
  </div>
</div>

<script>
const SLOTS = {json.dumps(js_slots, ensure_ascii=False)};
const ORDER = {json.dumps(list(GALLERY_VARIANTS))};
let curSlot = null, curVar = null, activeFilter = "all";
function applyFilters() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  document.querySelectorAll(".slot-card").forEach(el => {{
    const mf = activeFilter === "all" || el.dataset.cond === activeFilter
      || (activeFilter === "xai" && el.dataset.xai === "1")
      || (activeFilter === "smooth" && el.dataset.smooth === "1")
      || (activeFilter === "hl" && el.dataset.hl === "1");
    el.style.display = (mf && (!q || el.dataset.search.includes(q))) ? "" : "none";
  }});
}}
document.querySelectorAll(".filter-btn").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll(".filter-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); activeFilter = b.dataset.filter; applyFilters();
}}));
document.getElementById("searchBox").addEventListener("input", applyFilters);

const nativeModal = document.getElementById("nativeModal"), nativeBody = document.getElementById("nativeBody");
function showNative(slot, variant) {{
  curSlot = slot; curVar = variant;
  const s = SLOTS[slot], v = s.variants[variant];
  document.getElementById("nativeTitle").textContent = `${{slot}} · ${{s.source_id}} · ${{v.label}} (1536×662 native)` + (v.dedup_of ? ` [trùng bit ${{v.dedup_of}}]` : "");
  document.getElementById("nativeImg").src = v.path; document.getElementById("rawLink").href = v.path;
  nativeModal.classList.add("open");
}}
document.querySelectorAll(".open-native").forEach(a => a.addEventListener("click", e => {{
  if (e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault(); showNative(a.dataset.slot, a.dataset.variant);
}}));
document.getElementById("prevVarBtn").onclick = () => showNative(curSlot, ORDER[(ORDER.indexOf(curVar) + ORDER.length - 1) % ORDER.length]);
document.getElementById("nextVarBtn").onclick = () => showNative(curSlot, ORDER[(ORDER.indexOf(curVar) + 1) % ORDER.length]);
document.getElementById("toggle11Btn").onclick = () => nativeBody.classList.toggle("actual-size");
document.getElementById("closeNativeBtn").onclick = () => nativeModal.classList.remove("open");
document.getElementById("switchToCmpBtn").onclick = () => {{ nativeModal.classList.remove("open"); showCmp(curSlot, "R3.0", curVar === "R3.0" ? "R3.3" : curVar); }};

const cmpModal = document.getElementById("cmpModal"), cmpLeftSel = document.getElementById("cmpLeftSel"), cmpRightSel = document.getElementById("cmpRightSel"), cmpRange = document.getElementById("cmpRange"), cmpWrap = document.getElementById("cmpWrap");
function setSplit(pct) {{ cmpRange.value = pct; document.getElementById("cmpTop").style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`; document.getElementById("cmpHandle").style.left = `${{pct}}%`; }}
function updateCmpImgs() {{
  const s = SLOTS[curSlot], lv = s.variants[cmpLeftSel.value], rv = s.variants[cmpRightSel.value];
  document.getElementById("cmpLeftImg").src = lv.path; document.getElementById("cmpRightImg").src = rv.path;
  document.getElementById("cmpLeftTag").textContent = lv.label; document.getElementById("cmpRightTag").textContent = rv.label;
}}
function showCmp(slot, leftV, rightV) {{
  curSlot = slot; const s = SLOTS[slot];
  document.getElementById("cmpTitle").textContent = `So sánh Trước / Sau · ${{slot}} (${{s.source_id}}) · 1536×662 native`;
  cmpLeftSel.innerHTML = cmpRightSel.innerHTML = ORDER.map(k => `<option value="${{k}}">${{s.variants[k].label}}</option>`).join("");
  cmpLeftSel.value = leftV; cmpRightSel.value = rightV;
  const presets = [["Original","R3.3"],["T","R3.3"],["R3.0","R3.1"],["R3.1","R3.2"],["R3.2","R3.3"],["S_R31","R3.1"],["S_R32","R3.2"]];
  const pDiv = document.getElementById("cmpPresets");
  pDiv.innerHTML = presets.map(([a,b]) => `<button type="button" data-a="${{a}}" data-b="${{b}}">${{a}} ↔ ${{b}}</button>`).join("");
  pDiv.querySelectorAll("button").forEach(btn => btn.onclick = () => {{ cmpLeftSel.value = btn.dataset.a; cmpRightSel.value = btn.dataset.b; updateCmpImgs(); }});
  updateCmpImgs(); setSplit(50); cmpModal.classList.add("open");
}}
document.querySelectorAll(".btn-compare").forEach(b => b.addEventListener("click", () => showCmp(b.dataset.slot, b.dataset.left, b.dataset.right)));
cmpLeftSel.onchange = cmpRightSel.onchange = updateCmpImgs;
cmpRange.oninput = () => setSplit(Number(cmpRange.value));
document.getElementById("cmpSwapBtn").onclick = () => {{ const t = cmpLeftSel.value; cmpLeftSel.value = cmpRightSel.value; cmpRightSel.value = t; updateCmpImgs(); }};
document.getElementById("cmp11Btn").onclick = () => cmpWrap.classList.toggle("actual-size");
document.getElementById("closeCmpBtn").onclick = () => cmpModal.classList.remove("open");
let dragging = false;
cmpWrap.addEventListener("pointerdown", e => {{ dragging = true; const r = cmpWrap.getBoundingClientRect(); setSplit(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100))); }});
window.addEventListener("pointermove", e => {{ if (!dragging) return; const r = cmpWrap.getBoundingClientRect(); setSplit(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100))); }});
window.addEventListener("pointerup", () => dragging = false);
window.addEventListener("keydown", e => {{
  if (e.key === "Escape") {{ nativeModal.classList.remove("open"); cmpModal.classList.remove("open"); }}
  if (nativeModal.classList.contains("open") && e.key === "ArrowLeft") document.getElementById("prevVarBtn").click();
  if (nativeModal.classList.contains("open") && e.key === "ArrowRight") document.getElementById("nextVarBtn").click();
}});
</script></body></html>"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "publish", "build-html"))
    for name in ("config", "model-lock", "stage0", "dataset", "shared-manifest", "sample",
                 "baseline", "round3", "out", "report-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shared-sha256")
    args = parser.parse_args()
    if args.action == "export":
        export_round3(args)
    elif args.action == "publish":
        publish_local(args.report_dir)
    else:
        build_html(args.report_dir)


if __name__ == "__main__":
    main()
