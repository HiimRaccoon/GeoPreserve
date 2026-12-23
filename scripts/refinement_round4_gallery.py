"""Export native 1536x662 Round-4 gallery, Strength Maps, 10+1 highlights, CSVs, and interactive HTML."""

import argparse
import csv
import hashlib
import json
import math
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw

from refinement_round3_gallery import (
    CODES,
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

GALLERY_VARIANTS = ("Original", "T", "R3.0", "R4.0", "R4.1", "R4.2", "R4.3", "S_R40", "S_R41", "S_R42", "S_R43")
METRIC_VARIANTS = ("G0", "R3.0", "R4.0", "R4.1", "R4.2", "R4.3")
R4_NAMES = ("R4.0", "R4.1", "R4.2", "R4.3")
HIGHLIGHT_IDS = ("A03", "A04", "A05", "A08", "B08", "B09", "C05", "D02", "D07", "D10")

VARIANT_LABELS = {
    "Original": "Original",
    "T": "Exposure Only (T)",
    "R3.0": "R3.0 (Baseline + 24px)",
    "R4.0": "R4.0 (R3.3 · Linear)",
    "R4.1": "R4.1 (Semantic-only)",
    "R4.2": "R4.2 (Bounded 0.45–0.80)",
    "R4.3": "R4.3 (Nonlinear γ=0.5)",
    "S_R40": "Strength R4.0",
    "S_R41": "Strength R4.1",
    "S_R42": "Strength R4.2",
    "S_R43": "Strength R4.3",
}


def _compose_r4_board(key, route, imgs, s42_rgb, metrics):
    """2x4 overview board comparing Original, T, R3.0, R4.0, R4.1, R4.2, R4.3, and Strength R4.2."""
    pw, ph = 620, 267
    pad, hdr_h, lbl_h = 12, 64, 26
    w = pad * 5 + pw * 4
    h = hdr_h + 2 * (lbl_h + ph + pad) + pad
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(22), _load_font(15), _load_font(15)

    m40, m41, m42, m43 = (metrics[v] for v in R4_NAMES)
    draw.text((pad, 8), f"{key} · {route['source_id']} | cond {route['executed_condition']} ({route['group']}, gain {route['gain']:.2f})",
              fill="#ffffff", font=f_title)
    draw.text(
        (pad, 36),
        f"DINO R4.0/4.1/4.2/4.3: {m40['dino_cosine']:.3f} / {m41['dino_cosine']:.3f} / {m42['dino_cosine']:.3f} / {m43['dino_cosine']:.3f}   |   "
        f"LPIPS(T→Syn): {m40['lpips_T_B3']:.3f} / {m41['lpips_T_B3']:.3f} / {m42['lpips_T_B3']:.3f} / {m43['lpips_T_B3']:.3f}   |   "
        f"Steps(R): {m40['active_steps_summary']['inpaint_mean_steps']:.1f}/{m41['active_steps_summary']['inpaint_mean_steps']:.1f}/"
        f"{m42['active_steps_summary']['inpaint_mean_steps']:.1f}/{m43['active_steps_summary']['inpaint_mean_steps']:.1f}",
        fill="#a5dcff", font=f_sub,
    )

    panels = [
        ("Original", imgs["Original"]),
        ("R3.0 (Baseline + G7-24px)", imgs["R3.0"]),
        ("R4.0 (R3.3 · Linear γ=1.0)", imgs["R4.0"]),
        ("R4.1 (Semantic-only)", imgs["R4.1"]),
        ("T (Exposure Only)", imgs["T"]),
        ("R4.2 (Bounded sky 0.45–0.80)", imgs["R4.2"]),
        ("R4.3 (Nonlinear sky γ=0.5)", imgs["R4.3"]),
        ("Strength Map R4.2 (0→0.80)", s42_rgb),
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


def _compose_r4_strength_sheet(key, route, s_rgbs, metrics):
    """2x2 Strength Map sheet comparing R4.0, R4.1, R4.2, and R4.3."""
    pw, ph = 768, 331
    pad, hdr_h, lbl_h, bar_h = 14, 72, 30, 56
    w = pad * 3 + pw * 2
    h = hdr_h + 2 * (lbl_h + ph + pad) + bar_h
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(22), _load_font(16), _load_font(16)

    draw.text((pad, 8), f"{key} · {route['source_id']} (cond {route['executed_condition']}, {route['group']}) — Strength Calibration R4.0–R4.3",
              fill="#ffffff", font=f_title)
    parts = [
        f"{v}: S̄={metrics[v]['strength_summary']['inpaint_mean']:.3f} ({metrics[v]['active_steps_summary']['inpaint_mean_steps']:.1f} steps)"
        for v in R4_NAMES
    ]
    draw.text((pad, 40), " | ".join(parts), fill="#a5dcff", font=f_sub)

    titles = {
        "R4.0": "R4.0 · Linear γ=1.0 (R3.3)",
        "R4.1": "R4.1 · Semantic-only (bỏ XAI mod.)",
        "R4.2": "R4.2 · Bounded sky [0.45, 0.80]",
        "R4.3": "R4.3 · Nonlinear sky γ=0.5",
    }
    for idx, v in enumerate(R4_NAMES):
        c, r = idx % 2, idx // 2
        x = pad + c * (pw + pad)
        y = hdr_h + r * (lbl_h + ph + pad)
        ss = metrics[v]["strength_summary"]
        st = metrics[v]["active_steps_summary"]
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 8, y + 5),
                  f"{titles[v]} | mean R={ss['inpaint_mean']:.3f}, steps={st['inpaint_mean_steps']:.1f}/{st['latent_active_steps']}",
                  fill="#ecf3ff", font=f_lbl)
        im = Image.fromarray(s_rgbs[v]).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))

    _draw_colorbar(draw, pad, h - bar_h + 6, w - 2 * pad, 18, vmax=0.80)
    return canvas


def _compose_calibration_overview(items):
    """6x4 grid comparing R4.0, R4.1, R4.2, R4.3 Strength Maps across 6 high-u sky slots."""
    pw, ph = 520, 224
    pad, hdr_h, lbl_h, bar_h = 12, 66, 26, 52
    n_rows = len(items)
    w = pad * 5 + pw * 4
    h = hdr_h + n_rows * (lbl_h + ph + pad) + bar_h
    canvas = Image.new("RGB", (w, h), "#101924")
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _load_font(24), _load_font(16), _load_font(14)
    draw.text((pad, 8), "GeoCERA Round 4 — Hiệu chuẩn Strength Map (R4.0 Linear | R4.1 Semantic | R4.2 Bounded | R4.3 Nonlinear γ=0.5)",
              fill="#ffffff", font=f_title)
    draw.text((pad, 40), "So sánh trực tiếp 4 chiến lược hiệu chuẩn trên 6 ca có u bầu trời cao (A03, A04, A05, A08, C05, D10); Keep & Light-only luôn S = 0.00.",
              fill="#a5dcff", font=f_sub)

    for r_idx, (key, route, s_rgbs, metrics) in enumerate(items):
        for c_idx, v in enumerate(R4_NAMES):
            x = pad + c_idx * (pw + pad)
            y = hdr_h + r_idx * (lbl_h + ph + pad)
            ss = metrics[v]["strength_summary"]
            st = metrics[v]["active_steps_summary"]
            draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
            draw.text((x + 6, y + 5),
                      f"{key} ({route['executed_condition']}) · {v} · S̄={ss['inpaint_mean']:.3f} ({st['inpaint_mean_steps']:.1f} st)",
                      fill="#ecf3ff", font=f_lbl)
            im = Image.fromarray(s_rgbs[v]).resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + lbl_h))

    _draw_colorbar(draw, pad, h - bar_h + 6, w - 2 * pad, 16, vmax=0.80)
    return canvas


def _build_r4_highlight(key, route, imgs, s_rgbs, metrics):
    def crop_pair(y0, y1, x0, x1):
        return [
            ("R4.0 · Linear (1:1)", imgs["R4.0"][y0:y1, x0:x1]),
            ("R4.1 · Semantic (1:1)", imgs["R4.1"][y0:y1, x0:x1]),
            ("R4.2 · Bounded (1:1)", imgs["R4.2"][y0:y1, x0:x1]),
            ("R4.3 · γ=0.5 (1:1)", imgs["R4.3"][y0:y1, x0:x1]),
        ]

    specs = {
        "A03": (
            "A03 · Greenland (Tail | cond A · Âm u) — Hiệu chuẩn độ đậm mây âm u R4.0 → R4.3",
            "Đối chiếu phục hồi mây âm u trên bầu trời có u>0 giữa R4.0 (linear), R4.1 (semantic 0.80), R4.2 (floor 0.45) và R4.3 (γ=0.5).",
            (0, 320, 420, 1160),
        ),
        "A04": (
            "A04 · Sri Lanka (Medium | cond A · Âm u) — Phục hồi chuyển đổi mây khi u bầu trời rất cao",
            "R4.0 hạ strength bầu trời xuống ~0.12 nên gần sát T; so sánh trực tiếp khả năng khôi phục mây âm u ở R4.1, R4.2 và R4.3.",
            (0, 320, 260, 1000),
        ),
        "A05": (
            "A05 · Luxembourg (Tail | cond A | 1.201 cạnh XAI-R) — Cân bằng mây âm u & biên lưới XAI R↔L",
            "So sánh mượt biên lưới XAI 3×3 và độ tự nhiên bầu trời khi tăng strength bầu trời bằng R4.1, R4.2 và R4.3.",
            (40, 360, 540, 1280),
        ),
        "A08": (
            "A08 · Costa Rica (Medium | cond A · Âm u) — Bầu trời hẹp có u cao trên tán cây đô thị",
            "Kiểm tra khả năng giữ sạch tán cây (Keep/L) trong khi khôi phục sắc mây âm u ở R4.1, R4.2 và R4.3 so với R4.0.",
            (0, 320, 380, 1120),
        ),
        "B08": (
            "B08 · Slovenia (Medium | cond B · Mưa nhẹ) — Kiểm chứng mặt đường sỏi trắng R4.0 vs R4.1",
            "R4.2 và R4.3 giữ nguyên công thức đường của R4.0; đối chiếu R4.1 (road cố định 0.35) để đánh giá đóng góp XAI modulation trên đường.",
            (342, 662, 160, 900),
        ),
        "B09": (
            "B09 · Åland (Tail | cond B | 1.020 cạnh XAI-R) — Mặt đường đỏ & biên trời XAI R4.0 → R4.3",
            "Đánh giá đồng thời độ sạch mặt đường nhựa đỏ đặc trưng vùng và tính liên tục bầu trời góc phải across R4.0–R4.3.",
            (30, 350, 760, 1500),
        ),
        "C05": (
            "C05 · Northern Mariana Islands (Tail | cond C · Chạng vạng) — Khôi phục ánh hoàng hôn mà giữ đường sạch",
            "Ở R4.0 trời có u≈0.48 (S≈0.03) nên mất sắc hoàng hôn; R4.2/R4.3 nâng riêng strength bầu trời trong khi vẫn khóa road ≤ 0.35.",
            (0, 320, 420, 1160),
        ),
        "D02": (
            "D02 · UAE đường đua F1 (Medium | cond D · Đêm) — Bảo toàn mặt đường đua & tác động R4.1 vs R4.0",
            "Kiểm chứng xem bỏ XAI modulation trên đường (R4.1 cố định 0.35) có làm xuất hiện lại vạch trắng giả hay vẫn sạch như R4.0.",
            (342, 662, 380, 1120),
        ),
        "D07": (
            "D07 · Pakistan (Tail | cond D · Đêm | 613 cạnh XAI-R) — Biên R↔K trời đêm & Keep error = 0",
            "Trời có u≈0 nên R4.0–R4.3 kiểm chứng tính ổn định nhất quán qua các biến thể và bảo toàn tuyệt đối pháo đài cổ.",
            (70, 390, 0, 740),
        ),
        "D10": (
            "D10 · Ecuador (Medium | cond D · Đêm) — Theo dõi bóng mây rìa phải & hallucination địa lý",
            "Kiểm tra sát rìa chân trời phải dưới hộp UI khi nâng strength vùng mây có u>0 từ R4.0 lên R4.1, R4.2 và R4.3.",
            (40, 360, 576, 1316),
        ),
    }
    title, subtitle, (y0, y1, x0, x1) = specs[key]
    return _compose_highlight(
        title,
        subtitle,
        [
            ("R4.0 · Baseline R3.3 Linear (1536×662)", imgs["R4.0"]),
            ("R4.1 · Semantic-only sky=0.80, road=0.35 (1536×662)", imgs["R4.1"]),
            ("R4.2 · Bounded sky [0.45, 0.80] (1536×662)", imgs["R4.2"]),
            ("R4.3 · Nonlinear sky γ=0.5 (1536×662)", imgs["R4.3"]),
        ],
        bottom_crops=crop_pair(y0, y1, x0, x1),
    )


def _compact_metric_r4(rec):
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
    st = rec.get("active_steps_summary") or {}
    by_lbl = st.get("by_label") or {}
    sky_px = (by_lbl.get("sky", {}).get("pixels", 0) + by_lbl.get("cloud", {}).get("pixels", 0))
    sky_steps = (
        (by_lbl.get("sky", {}).get("pixels", 0) * by_lbl.get("sky", {}).get("mean_steps", 0.0)
         + by_lbl.get("cloud", {}).get("pixels", 0) * by_lbl.get("cloud", {}).get("mean_steps", 0.0)) / sky_px
        if sky_px else None
    )
    road_steps = by_lbl["road"]["mean_steps"] if "road" in by_lbl else None
    return {
        "variant": rec.get("variant", "G0"),
        "output_pixel_hash": rec["output_pixel_hash"],
        "T_pixel_hash": rec.get("T_pixel_hash"),
        "keep_pixel_error": rec["keep_pixel_error"],
        "runtime_seconds": rec.get("runtime_seconds"),
        "peak_allocated_bytes": rec.get("peak_allocated_bytes"),
        "reused_proposal": rec.get("reused_proposal"),
        "same_s_as_r40": rec.get("same_s_as_r40"),
        "latent_active_steps": st.get("latent_active_steps", (rec.get("observed") or {}).get("active_steps")),
        "inpaint_mean_steps": st.get("inpaint_mean_steps"),
        "sky_mean_steps": sky_steps,
        "road_mean_steps": road_steps,
        "lpips_original_B3": rec["lpips_original_B3"],
        "lpips_T_B3": rec["lpips_T_B3"],
        "lpips_proposal_B3": rec.get("lpips_proposal_B3"),
        "lpips_G0_B3": rec.get("lpips_G0_B3", 0.0),
        "lpips_R40_B3": rec.get("lpips_R40_B3", 0.0 if rec.get("variant") == "R4.0" else None),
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


def export_round4(args):
    """Run on UIT h200node01 (CPU-only): verify and export native 1536x662 JPEGs, Strength Maps, boards, 10+1 highlights."""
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
    cal_overview_ids = ("A03", "A04", "A05", "A08", "C05", "D10")
    cal_overview_items = []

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

        r30_rec = json.loads((args.round3 / "R3.0" / "metrics" / f"{key}.json").read_text())
        r30_arr = read_png(args.round3 / "R3.0" / "run" / "B3" / key / "synthetic.png", shape)
        if pixel_hash(r30_arr) != r30_rec["output_pixel_hash"]:
            raise ValueError(f"R3.0 output pixel hash mismatch for {key}")

        imgs = {"Original": origin, "T": t_rgb, "R3.0": r30_arr}
        metrics = {"G0": g0_rec, "R3.0": r30_rec}
        s_arrays = {}
        s_rgbs = {}

        for v in R4_NAMES:
            m_path = args.round4 / v / "metrics" / f"{key}.json"
            png_path = args.round4 / v / "run" / "B3" / key / "synthetic.png"
            s_path = args.round4 / v / "run" / "B3" / key / "strength.npy"
            if not m_path.exists() or not png_path.exists() or not s_path.exists():
                manifest["missing"].append({"sample_id": key, "variant": v})
                continue
            rec = json.loads(m_path.read_text())
            arr = read_png(png_path, shape)
            if pixel_hash(arr) != rec["output_pixel_hash"]:
                raise ValueError(f"Output pixel hash mismatch: {key} {v}")
            s_arr = np.load(s_path)
            s_rgb = render_strength_rgb(s_arr, caps)
            imgs[v] = arr
            imgs[f"S_{v.replace('.', '')}"] = s_rgb
            s_arrays[v] = s_arr
            s_rgbs[v] = s_rgb
            metrics[v] = rec

        # Save native 1536x662 JPEGs with exact bit-identical dedup
        slot_files = {}
        for v in ("Original", "T", "R3.0", "R4.0", "S_R40"):
            rel = f"native/{key}/{v}.jpg"
            sha, size = _save_jpeg(imgs[v], args.out / rel, quality=88)
            slot_files[v] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        # Deduplicate R4.1/R4.2/R4.3 images & Strength Maps against earlier identical variants
        for v in ("R4.1", "R4.2", "R4.3"):
            s_tag = f"S_{v.replace('.', '')}"
            # Image dedup
            dup_img = None
            for prev in ("R4.0", "R4.1", "R4.2"):
                if prev == v:
                    break
                if prev in slot_files and np.array_equal(imgs[v], imgs[prev]):
                    dup_img = slot_files[prev]["dedup_of"] or prev
                    slot_files[v] = {**slot_files[prev], "dedup_of": dup_img}
                    break
            if dup_img is None:
                rel = f"native/{key}/{v}.jpg"
                sha, size = _save_jpeg(imgs[v], args.out / rel, quality=88)
                slot_files[v] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                total_written += 1

            # Strength Map dedup
            dup_s = None
            for prev_v in ("R4.0", "R4.1", "R4.2"):
                if prev_v == v:
                    break
                prev_tag = f"S_{prev_v.replace('.', '')}"
                if prev_tag in slot_files and np.array_equal(s_arrays[v], s_arrays[prev_v]):
                    dup_s = slot_files[prev_tag]["dedup_of"] or prev_tag
                    slot_files[s_tag] = {**slot_files[prev_tag], "dedup_of": dup_s}
                    break
            if dup_s is None:
                rel = f"native/{key}/{s_tag}.jpg"
                sha, size = _save_jpeg(imgs[s_tag], args.out / rel, quality=88)
                slot_files[s_tag] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                total_written += 1

        manifest["slots"][key] = slot_files

        # Strength sheet & 2x4 overview board
        s_sheet = _compose_r4_strength_sheet(key, route, s_rgbs, metrics)
        _save_jpeg(s_sheet, args.out / f"strength/{key}.jpg", quality=88)

        board = _compose_r4_board(key, route, imgs, s_rgbs["R4.2"], metrics)
        _save_jpeg(board, args.out / f"boards/{key}.jpg", quality=86)

        if key in cal_overview_ids:
            cal_overview_items.append((key, route, s_rgbs, metrics))

        if key in HIGHLIGHT_IDS:
            hl_sheet = _build_r4_highlight(key, route, imgs, s_rgbs, metrics)
            rel_hl = f"highlights/highlight-{key}.jpg"
            sha_hl, size_hl = _save_jpeg(hl_sheet, args.out / rel_hl, quality=90)
            manifest["highlights"][key] = {
                "path": rel_hl, "width": hl_sheet.size[0], "height": hl_sheet.size[1],
                "sha256": sha_hl, "bytes": size_hl,
            }

        has_nonzero_u_sky = any(
            reg["semantic_label"] in {"sky", "cloud"} and (reg["u_raw"] or 0.0) > 1e-6
            for reg in metrics["R4.0"]["region_strengths"]
        )
        has_nonzero_u_any = any(
            (reg["u_raw"] or 0.0) > 1e-6 for reg in metrics["R4.0"]["region_strengths"]
        )
        r_edges = sum(int(item.get("edges", 0)) for item in r30_rec["grid"].values() if isinstance(item, dict))
        staged = {
            "sample": {
                **{k: route[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group",
                                         "gain", "executed_condition", "noise_seed")},
                "r_grid_edges": r_edges,
                "has_nonzero_u_any": has_nonzero_u_any,
                "has_nonzero_u_sky": has_nonzero_u_sky,
                "r41_changed": not bool(metrics["R4.1"].get("same_s_as_r40", False)),
                "r42_changed": not bool(metrics["R4.2"].get("same_s_as_r40", False)),
                "r43_changed": not bool(metrics["R4.3"].get("same_s_as_r40", False)),
            },
            "variants": {v: _compact_metric_r4(metrics[v]) for v in METRIC_VARIANTS},
            "strength": {v: metrics[v]["strength_summary"] for v in R4_NAMES},
            "active_steps": {v: metrics[v]["active_steps_summary"] for v in R4_NAMES},
        }
        (args.out / "staged" / f"{key}.json").write_text(
            json.dumps(staged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Exported Round-4 native/boards/strength for {key}", flush=True)

    ov_img = _compose_calibration_overview(cal_overview_items)
    rel_ov = "highlights/strength-calibration-overview.jpg"
    sha_ov, size_ov = _save_jpeg(ov_img, args.out / rel_ov, quality=90)
    manifest["highlights"]["calibration_overview"] = {
        "path": rel_ov, "width": ov_img.size[0], "height": ov_img.size[1],
        "sha256": sha_ov, "bytes": size_ov,
    }

    (args.out / "native-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE: wrote {total_written} native 1536x662 JPEGs + 40 boards + 40 strength sheets + {len(manifest['highlights'])} highlights, missing={len(manifest['missing'])}", flush=True)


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
        "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3", "lpips_R40_B3",
        "dino_cosine", "depth_consistency", "keep_pixel_error",
        "grid_edges", "grid_residual_on", "grid_residual_near", "grid_proposal_near", "grid_jump_ratio",
        "road_R_lap", "road_T_lap", "road_texture_ratio", "road_proposal_ratio",
        "latent_active_steps", "inpaint_mean_steps", "sky_mean_steps", "road_mean_steps", "runtime_seconds",
    ]
    with (report_dir / "per-slot.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["sample_id", "source_id", "slot_id", "group", "condition", "gain",
                      "r_grid_edges", "has_nonzero_u_any", "has_nonzero_u_sky", "variant",
                      "reused_proposal", "same_s_as_r40", *metric_cols]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            s = rec["sample"]
            for v in METRIC_VARIANTS:
                vm = rec["variants"][v]
                w.writerow({
                    "sample_id": s["sample_id"], "source_id": s["source_id"], "slot_id": s["slot_id"],
                    "group": s["group"], "condition": s["executed_condition"], "gain": s["gain"],
                    "r_grid_edges": s["r_grid_edges"], "has_nonzero_u_any": s["has_nonzero_u_any"],
                    "has_nonzero_u_sky": s["has_nonzero_u_sky"], "variant": v,
                    "reused_proposal": vm.get("reused_proposal"), "same_s_as_r40": vm.get("same_s_as_r40"),
                    **{c: vm.get(c) for c in metric_cols},
                })

    # 3. summary.csv (mean ± std + paired deltas vs R4.0 and vs R3.0)
    summary_metrics = [
        "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3", "lpips_R40_B3",
        "dino_cosine", "depth_consistency", "keep_pixel_error",
        "grid_residual_on", "grid_residual_near", "grid_jump_ratio",
        "road_R_lap", "road_texture_ratio",
        "latent_active_steps", "inpaint_mean_steps", "sky_mean_steps", "road_mean_steps",
    ]
    groups = [(c, [r for r in records if r["sample"]["executed_condition"] == c]) for c in CODES]
    groups.append(("All", records))
    with (report_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "condition", "variant", "metric", "n", "mean", "std",
            "delta_vs_R40_mean", "delta_vs_R40_std", "delta_vs_R30_mean", "delta_vs_R30_std",
        ])
        w.writeheader()
        for cond, subset in groups:
            for v in METRIC_VARIANTS:
                for m in summary_metrics:
                    vals = [r["variants"][v].get(m) for r in subset]
                    d_r40 = [
                        (r["variants"][v].get(m) - r["variants"]["R4.0"].get(m))
                        if (r["variants"][v].get(m) is not None and r["variants"]["R4.0"].get(m) is not None) else None
                        for r in subset
                    ]
                    d_r30 = [
                        (r["variants"][v].get(m) - r["variants"]["R3.0"].get(m))
                        if (r["variants"][v].get(m) is not None and r["variants"]["R3.0"].get(m) is not None) else None
                        for r in subset
                    ]
                    mean, std, n = _mean_std(vals)
                    d40_m, d40_s, _ = _mean_std(d_r40)
                    d30_m, d30_s, _ = _mean_std(d_r30)
                    w.writerow({
                        "condition": cond, "variant": v, "metric": m, "n": n,
                        "mean": "" if mean is None else f"{mean:.6f}",
                        "std": "" if std is None else f"{std:.6f}",
                        "delta_vs_R40_mean": "" if d40_m is None else f"{d40_m:.6f}",
                        "delta_vs_R40_std": "" if d40_s is None else f"{d40_s:.6f}",
                        "delta_vs_R30_mean": "" if d30_m is None else f"{d30_m:.6f}",
                        "delta_vs_R30_std": "" if d30_s is None else f"{d30_s:.6f}",
                    })

    # 4. strength-distribution.csv (strength & active steps per semantic label across R4.0-R4.3)
    with (report_dir / "strength-distribution.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "condition", "variant", "semantic_label", "slots_present", "total_inpaint_pixels",
            "strength_pix_weighted_mean", "strength_min", "strength_max",
            "steps_pix_weighted_mean", "steps_min", "steps_max",
        ])
        w.writeheader()
        for cond, subset in groups:
            for v in R4_NAMES:
                for lbl in ("sky", "cloud", "road", "sidewalk"):
                    pxs, sm, smin, smax, stm, stmin, stmax = [], [], [], [], [], [], []
                    for r in subset:
                        sd = r["strength"][v]["by_label"].get(lbl)
                        std_d = r["active_steps"][v]["by_label"].get(lbl)
                        if sd and std_d:
                            pxs.append(sd["pixels"])
                            sm.append(sd["mean"]); smin.append(sd["min"]); smax.append(sd["max"])
                            stm.append(std_d["mean_steps"]); stmin.append(std_d["min_steps"]); stmax.append(std_d["max_steps"])
                    if not pxs:
                        continue
                    tot = sum(pxs)
                    w.writerow({
                        "condition": cond, "variant": v, "semantic_label": lbl,
                        "slots_present": len(pxs), "total_inpaint_pixels": tot,
                        "strength_pix_weighted_mean": f"{sum(p*x for p,x in zip(pxs, sm))/tot:.6f}",
                        "strength_min": f"{min(smin):.6f}", "strength_max": f"{max(smax):.6f}",
                        "steps_pix_weighted_mean": f"{sum(p*x for p,x in zip(pxs, stm))/tot:.4f}",
                        "steps_min": min(stmin), "steps_max": max(stmax),
                    })

    # 5. xai-ablation-r40-vs-r41.csv (R4.0 vs R4.1 on u>0 subset vs all)
    with (report_dir / "xai-ablation-r40-vs-r41.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "condition", "group", "has_nonzero_u_any", "has_nonzero_u_sky",
            "s_mean_R40", "s_mean_R41", "steps_R40", "steps_R41",
            "lpips_T_R40", "lpips_T_R41", "delta_lpips_T",
            "dino_R40", "dino_R41", "delta_dino",
            "depth_R40", "depth_R41", "delta_depth",
            "road_ratio_R40", "road_ratio_R41", "delta_road_ratio",
            "lpips_R40_R41",
        ])
        w.writeheader()
        for r in records:
            s = r["sample"]
            m40, m41 = r["variants"]["R4.0"], r["variants"]["R4.1"]
            rr40, rr41 = m40.get("road_texture_ratio"), m41.get("road_texture_ratio")
            w.writerow({
                "sample_id": s["sample_id"], "condition": s["executed_condition"], "group": s["group"],
                "has_nonzero_u_any": s["has_nonzero_u_any"], "has_nonzero_u_sky": s["has_nonzero_u_sky"],
                "s_mean_R40": f"{r['strength']['R4.0']['inpaint_mean']:.6f}",
                "s_mean_R41": f"{r['strength']['R4.1']['inpaint_mean']:.6f}",
                "steps_R40": f"{r['active_steps']['R4.0']['inpaint_mean_steps']:.3f}",
                "steps_R41": f"{r['active_steps']['R4.1']['inpaint_mean_steps']:.3f}",
                "lpips_T_R40": f"{m40['lpips_T_B3']:.6f}", "lpips_T_R41": f"{m41['lpips_T_B3']:.6f}",
                "delta_lpips_T": f"{m41['lpips_T_B3'] - m40['lpips_T_B3']:+.6f}",
                "dino_R40": f"{m40['dino_cosine']:.6f}", "dino_R41": f"{m41['dino_cosine']:.6f}",
                "delta_dino": f"{m41['dino_cosine'] - m40['dino_cosine']:+.6f}",
                "depth_R40": f"{m40['depth_consistency']:.6f}", "depth_R41": f"{m41['depth_consistency']:.6f}",
                "delta_depth": f"{m41['depth_consistency'] - m40['depth_consistency']:+.6f}",
                "road_ratio_R40": "" if rr40 is None else f"{rr40:.6f}",
                "road_ratio_R41": "" if rr41 is None else f"{rr41:.6f}",
                "delta_road_ratio": "" if (rr40 is None or rr41 is None) else f"{rr41 - rr40:+.6f}",
                "lpips_R40_R41": f"{m41['lpips_R40_B3']:.6f}",
            })

    build_html(report_dir, records, manifest)
    print(f"Published Round-4 CSVs, observations.jsonl, and index.html ({len(verified)} verified native 1536x662 JPEGs)", flush=True)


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
        files = manifest["slots"][key]
        v_map = {}
        thumbs = []
        for v in GALLERY_VARIANTS:
            info = files[v]
            v_map[v] = {"path": info["path"], "label": VARIANT_LABELS[v], "dedup_of": info["dedup_of"]}
            dedup_tag = f' <span class="dedup">(= {info["dedup_of"]})</span>' if info["dedup_of"] else ""
            thumbs.append(
                f'<figure class="tile"><a href="{escape(info["path"])}" class="open-native" data-slot="{key}" data-variant="{v}">'
                f'<img src="{escape(info["path"])}" alt="{key} {VARIANT_LABELS[v]}" loading="lazy"></a>'
                f'<figcaption>{escape(VARIANT_LABELS[v])}{dedup_tag}</figcaption></figure>'
            )

        m40, m41, m42, m43 = (rec["variants"][x] for x in R4_NAMES)
        is_hl = key in HIGHLIGHT_IDS
        js_slots[key] = {
            "source_id": s["source_id"], "group": s["group"], "condition": cond,
            "gain": s["gain"], "variants": v_map,
        }
        badges = [
            f'<span class="badge">Mã {cond}</span>',
            f'<span class="badge">{escape(s["group"])}</span>',
            f'<span class="badge">DINO R4.0/4.1/4.2/4.3: {m40["dino_cosine"]:.3f}/{m41["dino_cosine"]:.3f}/{m42["dino_cosine"]:.3f}/{m43["dino_cosine"]:.3f}</span>',
            f'<span class="badge">LPIPS(T): {m40["lpips_T_B3"]:.3f}/{m41["lpips_T_B3"]:.3f}/{m42["lpips_T_B3"]:.3f}/{m43["lpips_T_B3"]:.3f}</span>',
        ]
        if s["has_nonzero_u_sky"]:
            badges.append('<span class="badge skyu">Sky u &gt; 0</span>')
        if s["r41_changed"]:
            badges.append('<span class="badge xai">R4.1 ≠ R4.0</span>')
        if is_hl:
            badges.append(f'<a class="badge hl" href="highlights/highlight-{key}.jpg" target="_blank">Ảnh so sánh lớn ★</a>')

        cards_html.append(
            f'<article class="slot-card" id="{key}" data-cond="{cond}" '
            f'data-skyu="{1 if s["has_nonzero_u_sky"] else 0}" data-r41="{1 if s["r41_changed"] else 0}" '
            f'data-hl="{1 if is_hl else 0}" data-search="{escape((key + " " + s["source_id"]).lower())}">'
            f'<div class="card-head"><div><h2>{key} · {escape(s["source_id"])}</h2>'
            f'<div class="badges">{"".join(badges)}</div></div>'
            f'<div class="actions">'
            f'<button type="button" class="btn-compare" data-slot="{key}" data-left="R4.0" data-right="R4.2">⇄ So sánh Trước / Sau (1536×662)</button>'
            f'<a class="btn-board" href="strength/{key}.jpg" target="_blank">Strength 4 biến thể</a>'
            f'<a class="btn-board" href="boards/{key}.jpg" target="_blank">Board 8-panel</a>'
            f'</div></div>'
            f'<div class="tile-grid">{"".join(thumbs)}</div>'
            + (f'<p class="note">{escape(notes[key])}</p>' if key in notes else "")
            + '</article>'
        )

    hl_cards = []
    if "calibration_overview" in manifest["highlights"]:
        ov = manifest["highlights"]["calibration_overview"]
        hl_cards.append(
            f'<div class="hl-card"><a href="{escape(ov["path"])}" target="_blank">'
            f'<img src="{escape(ov["path"])}" alt="Strength Calibration Overview" loading="lazy"></a>'
            f'<div class="hl-meta"><strong>Tổng quan Strength Map R4.0–R4.3</strong> ({ov["width"]}×{ov["height"]})</div></div>'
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
<title>GeoCERA Phase 5 Round 4 · Strength Calibration &amp; XAI Ablation (1536×662 Native)</title>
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
.badge.xai{{background:#4a3518;color:#ffd98a}}.badge.skyu{{background:#2f2b5c;color:#c8c2ff}}.badge.hl{{background:#1b4d3e;color:#9ff5ce}}
.actions{{display:flex;flex-wrap:wrap;gap:8px}}
.btn-compare,.btn-board{{background:#23466d;color:#fff;border:1px solid #598ec7;border-radius:6px;padding:6px 11px;font-size:.86rem;cursor:pointer;text-decoration:none}}
.btn-board{{background:#1b2c40;border-color:#445a78}}
.tile-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:10px}}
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
<h1>GeoCERA · Phase 5 Round 4 — Strength Calibration &amp; XAI Ablation (R4.0 → R4.3) · Native 1536×662</h1>
<p>Đủ <strong>40/40 nguồn khóa</strong> ở độ phân giải gốc <code>1536×662</code>. Click bất kỳ ảnh nào để phóng to 1:1 hoặc mở thanh kéo so sánh trực tiếp giữa <code>Original</code>, <code>T</code>, <code>R3.0</code>, <code>R4.0</code>, <code>R4.1</code>, <code>R4.2</code>, <code>R4.3</code> và các bản đồ <code>Strength Map</code>.</p>
<p><a href="README.md">Báo cáo Round 4</a> · <a href="summary.csv">Summary &amp; Paired Deltas</a> · <a href="xai-ablation-r40-vs-r41.csv">Đối chiếu XAI R4.0 vs R4.1</a> · <a href="strength-distribution.csv">Phân bố Strength &amp; Steps</a> · <a href="per-slot.csv">Per-slot (240 dòng)</a></p>
<div class="toolbar">
  <button class="filter-btn active" data-filter="all">Tất cả (40)</button>
  <button class="filter-btn" data-filter="A">A · Âm u (10)</button>
  <button class="filter-btn" data-filter="B">B · Mưa nhẹ (10)</button>
  <button class="filter-btn" data-filter="C">C · Chạng vạng (10)</button>
  <button class="filter-btn" data-filter="D">D · Đêm (10)</button>
  <button class="filter-btn" data-filter="skyu">Sky u &gt; 0</button>
  <button class="filter-btn" data-filter="r41">R4.1 ≠ R4.0 (u &gt; 0)</button>
  <button class="filter-btn" data-filter="hl">10 ca trọng điểm</button>
  <input id="searchBox" type="search" placeholder="Tìm mã slot hoặc quốc gia (vd: A04, C05, D10)...">
</div>
</header>
<section id="highlights">
<h2>10 ảnh so sánh trọng điểm &amp; Tổng quan Strength Map R4.0–R4.3 (Native 1536×662 + 1:1)</h2>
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
      || (activeFilter === "skyu" && el.dataset.skyu === "1")
      || (activeFilter === "r41" && el.dataset.r41 === "1")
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
document.getElementById("switchToCmpBtn").onclick = () => {{ nativeModal.classList.remove("open"); showCmp(curSlot, "R4.0", curVar === "R4.0" ? "R4.2" : curVar); }};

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
  const presets = [["R4.0","R4.1"],["R4.0","R4.2"],["R4.0","R4.3"],["R4.2","R4.3"],["R4.1","R4.2"],["R3.0","R4.2"],["Original","R4.2"],["S_R40","S_R42"]];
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
                 "baseline", "round3", "round4", "out", "report-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shared-sha256")
    args = parser.parse_args()
    if args.action == "export":
        export_round4(args)
    elif args.action == "publish":
        publish_local(args.report_dir)
    else:
        build_html(args.report_dir)


if __name__ == "__main__":
    main()
