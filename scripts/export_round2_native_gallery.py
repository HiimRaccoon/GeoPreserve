"""Export true native 1536x662 Round-2 gallery assets, 8 large highlights, and interactive HTML."""

import argparse
from html import escape
from io import BytesIO
from pathlib import Path
import csv
import hashlib
import json

from PIL import Image, ImageDraw, ImageFont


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

CODES = "ABCD"
SHA = "ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a"
NATIVE_SIZE = (1536, 662)
CORE_VARIANTS = ("Original", "T", "G0", "G1", "G2", "G3", "G4", "G6")
G7_24_VARIANTS = ("G7_G0_24", "G7_G2_24", "G7_G6_24")
ALL_GALLERY_VARIANTS = (*CORE_VARIANTS, *G7_24_VARIANTS)
HIGHLIGHT_IDS = ("A03", "A05", "B08", "B09", "C05", "D02", "D07", "D10")

VARIANT_LABELS = {
    "Original": "Original",
    "T": "Exposure Only (T)",
    "G0": "G0 (Baseline)",
    "G1": "G1 (Prompt)",
    "G2": "G2 (Strength)",
    "G3": "G3 (CFG)",
    "G4": "G4 (Depth)",
    "G6": "G6 (G1+G2)",
    "G7_G0_24": "G7-G0 (24px)",
    "G7_G2_24": "G7-G2 (24px)",
    "G7_G6_24": "G7-G6 (24px)",
}


def _save_jpeg(array_or_img, path, quality=88):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = array_or_img if isinstance(array_or_img, Image.Image) else Image.fromarray(array_or_img)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def _compose_highlight(title, subtitle, top_panels, bottom_crops=None):
    """Compose a native-resolution 2x2 top grid (1536x662 each) + optional 1:1 native bottom crops."""
    import numpy as np

    pad = 16
    hdr_h = 84
    lbl_h = 38
    pw, ph = NATIVE_SIZE
    total_w = pad * 3 + pw * 2  # 3120 px
    top_h = hdr_h + 2 * (lbl_h + ph + pad)

    bot_h = 0
    if bottom_crops:
        crop_h = max(arr.shape[0] for _, arr in bottom_crops)
        bot_h = 46 + lbl_h + crop_h + pad

    font_title = _load_font(28)
    font_sub = _load_font(20)
    font_lbl = _load_font(21)

    canvas = Image.new("RGB", (total_w, top_h + bot_h), "#101924")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, fill="#ffffff", font=font_title)
    draw.text((pad, 46), subtitle, fill="#a5dcff", font=font_sub)

    for idx, (label, rgb) in enumerate(top_panels):
        col, row = idx % 2, idx // 2
        x = pad + col * (pw + pad)
        y = hdr_h + row * (lbl_h + ph + pad)
        draw.rectangle([x, y, x + pw - 1, y + lbl_h - 1], fill="#1b2c40")
        draw.text((x + 12, y + 6), label, fill="#ecf3ff", font=font_lbl)
        im = Image.fromarray(np.asarray(rgb))
        if im.size != NATIVE_SIZE:
            raise ValueError(f"Refusing non-native top panel {label}: {im.size} != {NATIVE_SIZE}")
        canvas.paste(im, (x, y + lbl_h))

    if bottom_crops:
        by = top_h + 6
        draw.line([(pad, by), (total_w - pad, by)], fill="#3a4f6b", width=2)
        draw.text((pad, by + 10), "Cận cảnh 1:1 pixel gốc (không phóng đại / không nội suy):",
                  fill="#ffd580", font=font_sub)
        n = len(bottom_crops)
        crop_w = bottom_crops[0][1].shape[1]
        gap = (total_w - 2 * pad - n * crop_w) // max(1, n - 1) if n > 1 else 0
        start_x = pad if n > 1 else (total_w - crop_w) // 2
        cy = top_h + 46
        for idx, (label, patch) in enumerate(bottom_crops):
            x = start_x + idx * (crop_w + gap)
            w_p, h_p = patch.shape[1], patch.shape[0]
            draw.rectangle([x, cy, x + w_p - 1, cy + lbl_h - 1], fill="#243850")
            draw.text((x + 12, cy + 6), label, fill="#ffffff", font=font_lbl)
            canvas.paste(Image.fromarray(np.asarray(patch)), (x, cy + lbl_h))
    return canvas


def _r_grid_overlay(origin, caps, regions, masks, grid):
    import numpy as np
    from geocera.generation.policy import INPAINT

    palette = np.array([[235, 72, 83], [250, 212, 61], [34, 206, 124]], dtype=np.uint8)
    overlay = np.rint(origin * .55 + palette[caps] * .45).astype(np.uint8)
    height, width = caps.shape
    repaint = caps == INPAINT
    by_parent = {}
    for row, mask in zip(regions, masks, strict=True):
        if row.get("tile") is not None:
            pid = row["parent_region_id"]
            by_parent[pid] = mask.copy() if pid not in by_parent else (by_parent[pid] | mask)
    seeds = np.zeros((height, width), dtype=bool)
    for parent_mask in by_parent.values():
        active = repaint & parent_mask
        other = (~repaint) & parent_mask
        if not active.any() or not other.any():
            continue
        for number in range(1, grid):
            y_cut = number * height // grid
            if 0 < y_cut < height:
                seeds[y_cut - 1, :] |= active[y_cut - 1, :] & other[y_cut, :]
                seeds[y_cut, :] |= active[y_cut, :] & other[y_cut - 1, :]
            x_cut = number * width // grid
            if 0 < x_cut < width:
                seeds[:, x_cut - 1] |= active[:, x_cut - 1] & other[:, x_cut]
                seeds[:, x_cut] |= active[:, x_cut] & other[:, x_cut - 1]
    overlay[seeds] = np.array([255, 255, 255], dtype=np.uint8)
    return overlay


def export_native(args):
    """Run on UIT h200node01: verify and export all native 1536x662 JPEGs + 8 large highlights."""
    import numpy as np
    from geocera.generation.color import reference
    from geocera.generation.policy import permissions
    from geocera.generation.runner import LockedSources, pixel_hash, read_png

    sample_bytes = args.sample.read_bytes()
    if hashlib.sha256(sample_bytes).hexdigest() != SHA:
        raise ValueError("Sample lock SHA-256 mismatch")
    sample = [json.loads(line) for line in sample_bytes.splitlines() if line.strip()]
    data = LockedSources(args)
    grid = data.config.scientific["evidence"]["grid"]

    native_root = args.out / "native"
    hl_root = args.out / "highlights"
    native_root.mkdir(parents=True, exist_ok=True)
    hl_root.mkdir(parents=True, exist_ok=True)

    variant_dirs = {
        "G0": args.baseline / "run" / "B3",
        "G1": args.round1 / "G1" / "run" / "B3",
        "G2": args.round1 / "G2" / "run" / "B3",
        "G4": args.round1 / "G4" / "run" / "B3",
        "G3": args.round2 / "G3" / "run" / "B3",
        "G6": args.round2 / "G6" / "run" / "B3",
        "G7_G0_12": args.round2 / "G7_G0_12" / "run" / "B3",
        "G7_G0_24": args.round2 / "G7_G0_24" / "run" / "B3",
        "G7_G2_24": args.round2 / "G7_G2_24" / "run" / "B3",
        "G7_G6_12": args.round2 / "G7_G6_12" / "run" / "B3",
        "G7_G6_24": args.round2 / "G7_G6_24" / "run" / "B3",
    }
    metric_dirs = {
        "G0": args.baseline / "gallery",
        "G1": args.round1 / "G1" / "metrics",
        "G2": args.round1 / "G2" / "metrics",
        "G4": args.round1 / "G4" / "metrics",
        "G3": args.round2 / "G3" / "metrics",
        "G6": args.round2 / "G6" / "metrics",
        "G7_G0_24": args.round2 / "G7_G0_24" / "metrics",
        "G7_G2_24": args.round2 / "G7_G2_24" / "metrics",
        "G7_G6_24": args.round2 / "G7_G6_24" / "metrics",
    }

    manifest = {"native_size": list(NATIVE_SIZE), "missing": [], "slots": {}, "highlights": {}}
    total_written = 0

    for route in sample:
        key = route["sample_id"]
        code = route["executed_condition"]
        origin, regions, masks, protected, ui = data.source(route["source_id"])
        shape = origin.shape[:2]
        if (shape[1], shape[0]) != NATIVE_SIZE:
            raise ValueError(f"Unexpected native size for {key}: {shape}")
        t_rgb = reference(origin, route["gain"], ui)
        g0_rec = json.loads((metric_dirs["G0"] / f"{key}.json").read_text())
        if pixel_hash(origin) != route["source_hash"] or pixel_hash(t_rgb) != g0_rec["T_pixel_hash"]:
            raise ValueError(f"Source or Exposure T pixel hash mismatch for {key}")

        imgs = {"Original": origin, "T": t_rgb}
        for v in ("G0", "G1", "G2", "G3", "G4", "G6", "G7_G0_24", "G7_G2_24", "G7_G6_24"):
            png_path = variant_dirs[v] / key / "synthetic.png"
            if not png_path.exists():
                manifest["missing"].append({"sample_id": key, "variant": v})
                continue
            arr = read_png(png_path, shape)
            rec = json.loads((metric_dirs[v] / f"{key}.json").read_text())
            if pixel_hash(arr) != rec["output_pixel_hash"]:
                raise ValueError(f"Output pixel hash mismatch: {key} {v}")
            imgs[v] = arr

        slot_files = {}
        # Export core 8 native 1536x662 JPEGs
        for v in CORE_VARIANTS:
            rel = f"native/{key}/{v}.jpg"
            sha, size = _save_jpeg(imgs[v], args.out / rel, quality=88)
            slot_files[v] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
            total_written += 1

        # Export G7-24px native JPEGs when distinct from base, or record exact bit-identical dedup
        for g7_name, base_name in (("G7_G0_24", "G0"), ("G7_G2_24", "G2"), ("G7_G6_24", "G6")):
            if np.array_equal(imgs[g7_name], imgs[base_name]):
                slot_files[g7_name] = {**slot_files[base_name], "dedup_of": base_name}
            else:
                rel = f"native/{key}/{g7_name}.jpg"
                sha, size = _save_jpeg(imgs[g7_name], args.out / rel, quality=88)
                slot_files[g7_name] = {"path": rel, "width": 1536, "height": 662, "sha256": sha, "bytes": size, "dedup_of": None}
                total_written += 1

        manifest["slots"][key] = slot_files

        # Build dedicated large native highlight figure for the 8 target showcase slots
        if key in HIGHLIGHT_IDS:
            caps = permissions(regions, masks, protected, "B3", code)
            if key == "A03":
                sheet = _compose_highlight(
                    "A03 · Greenland (Tail | cond A · Âm u | gain 0.80) — Chuyển đổi thời tiết âm u ở độ phân giải gốc 1536×662",
                    "G6 (prompt G1 + strength 0.80) phủ mây xám nhiều lớp thuyết phục nhất từ trời xanh mà bảo toàn đỉnh núi, vách đá và đường ống.",
                    [
                        ("Original (1536×662)", imgs["Original"]),
                        ("T / Exposure Only (1536×662)", imgs["T"]),
                        ("G2 final · strength 0.80 (1536×662)", imgs["G2"]),
                        ("G6 final · G1 prompt + strength 0.80 (1536×662)", imgs["G6"]),
                    ],
                )
            elif key == "A05":
                g7_12 = read_png(variant_dirs["G7_G6_12"] / key / "synthetic.png", shape)
                ov = _r_grid_overlay(origin, caps, regions, masks, grid)
                y0, y1, x0, x1 = 40, 360, 540, 1500
                sheet = _compose_highlight(
                    "A05 · Luxembourg (Tail | cond A | 1.201 cạnh XAI-R) — Biên chữ nhật lưới XAI 3×3 trước/sau G7",
                    "G7-24px làm mềm rõ cạnh sắc R↔L trên trời mà không chạm đường chân trời; dải sáng mảnh màu T còn lại là do R feather về T trong khi L điều biến về ratio×T.",
                    [
                        ("Original (1536×662)", imgs["Original"]),
                        ("G6 final · feather 3px gốc (1536×662)", imgs["G6"]),
                        ("G7-G6 · feather 24px lưới XAI (1536×662)", imgs["G7_G6_24"]),
                        ("Permissions K(đỏ) / L(vàng) / R(xanh) + đường cắt R-XAI (trắng)", ov),
                    ],
                    bottom_crops=[
                        ("G6 · 3px base (1:1 crop)", imgs["G6"][y0:y1, x0:x1]),
                        ("G7-G6 · 12px (1:1 crop)", g7_12[y0:y1, x0:x1]),
                        ("G7-G6 · 24px (1:1 crop)", imgs["G7_G6_24"][y0:y1, x0:x1]),
                    ],
                )
            elif key == "B08":
                y0, y1, x0, x1 = 342, 662, 160, 900
                sheet = _compose_highlight(
                    "B08 · Slovenia (Medium | cond B · Mưa nhẹ | gain 0.68) — Texture bất thường trên đường sỏi trắng",
                    "G2 sinh nhiều đốm tối/hạt giả trên mặt đường sỏi trắng; G6 giảm một phần nhờ negative prompt G1 nhưng vẫn loang hơn G1/T; chưa có phản xạ ướt thuyết phục.",
                    [
                        ("T / Exposure Only (1536×662)", imgs["T"]),
                        ("G1 final · sạch hơn trên sỏi (1536×662)", imgs["G1"]),
                        ("G2 final · đốm tối/hạt nhiều nhất (1536×662)", imgs["G2"]),
                        ("G6 final · G1 prompt + strength 0.78 (1536×662)", imgs["G6"]),
                    ],
                    bottom_crops=[
                        ("T road (1:1 crop)", imgs["T"][y0:y1, x0:x1]),
                        ("G1 road (1:1 crop)", imgs["G1"][y0:y1, x0:x1]),
                        ("G2 road (1:1 crop)", imgs["G2"][y0:y1, x0:x1]),
                        ("G6 road (1:1 crop)", imgs["G6"][y0:y1, x0:x1]),
                    ],
                )
            elif key == "B09":
                ry0, ry1, rx0, rx1 = 342, 662, 400, 1140
                sy0, sy1, sx0, sx1 = 30, 350, 760, 1500
                sheet = _compose_highlight(
                    "B09 · Åland (Tail | cond B | 1.020 cạnh XAI-R) — G6 xóa vạch trắng giả của G2 & G7-24px làm mượt biên trời",
                    "G2 tự vẽ vạch tim đường trắng dài giả ở giữa làn; G6 triệt tiêu hoàn toàn vạch giả nhờ negative prompt G1; G7-24px giảm mạnh cạnh chữ nhật góc trời phải.",
                    [
                        ("T / Exposure Only (1536×662)", imgs["T"]),
                        ("G2 final · sinh vạch trắng giả giữa đường (1536×662)", imgs["G2"]),
                        ("G6 final · xóa sạch vạch giả, giữ mây mưa đậm (1536×662)", imgs["G6"]),
                        ("G7-G6 · 24px làm mượt khung chữ nhật trời phải (1536×662)", imgs["G7_G6_24"]),
                    ],
                    bottom_crops=[
                        ("G2 road · có vạch giả (1:1)", imgs["G2"][ry0:ry1, rx0:rx1]),
                        ("G6 road · sạch vạch giả (1:1)", imgs["G6"][ry0:ry1, rx0:rx1]),
                        ("G6 sky · 3px seam (1:1)", imgs["G6"][sy0:sy1, sx0:sx1]),
                        ("G7-G6 sky · 24px mượt biên (1:1)", imgs["G7_G6_24"][sy0:sy1, sx0:sx1]),
                    ],
                )
            elif key == "C05":
                y0, y1, x0, x1 = 342, 662, 200, 940
                sheet = _compose_highlight(
                    "C05 · Northern Mariana Islands (Tail | cond C · Chạng vạng | gain 0.42) — Hạt mặt đường ở G2 và G6",
                    "G2 và G6 cùng làm tăng mạnh hạt/đốm trắng giả trên nhựa đường (Texture R/T ~3,24–3,26), trong khi G1 giữ bề mặt đường sạch hơn nhiều (2,44).",
                    [
                        ("T / Exposure Only (1536×662)", imgs["T"]),
                        ("G1 final · giữ mặt đường sạch (1536×662)", imgs["G1"]),
                        ("G2 final · hạt trắng mạnh trên đường (1536×662)", imgs["G2"]),
                        ("G6 final · sắc trời ấm nhưng vẫn nhiều hạt đường (1536×662)", imgs["G6"]),
                    ],
                    bottom_crops=[
                        ("T road (1:1 crop)", imgs["T"][y0:y1, x0:x1]),
                        ("G1 road (1:1 crop)", imgs["G1"][y0:y1, x0:x1]),
                        ("G2 road (1:1 crop)", imgs["G2"][y0:y1, x0:x1]),
                        ("G6 road (1:1 crop)", imgs["G6"][y0:y1, x0:x1]),
                    ],
                )
            elif key == "D02":
                y0, y1, x0, x1 = 342, 662, 380, 1120
                sheet = _compose_highlight(
                    "D02 · United Arab Emirates (Medium | cond D · Đêm | gain 0.18) — Vạch đường giả ở G0 vs G1 vs G6",
                    "G0 (và G2/G3/G4) vẽ thêm vạch trắng dài giả dọc mặt đường đua; G1 loại bỏ sạch nhất; G6 (strength 0.86) làm tái xuất hiện một phần vạch giả ở mép.",
                    [
                        ("T / Exposure Only (1536×662)", imgs["T"]),
                        ("G0 final · sinh vạch trắng giả dài (1536×662)", imgs["G0"]),
                        ("G1 final · triệt tiêu vạch giả sạch nhất (1536×662)", imgs["G1"]),
                        ("G6 final · strength 0.86 tái sinh một phần vạch giả (1536×662)", imgs["G6"]),
                    ],
                    bottom_crops=[
                        ("T track (1:1 crop)", imgs["T"][y0:y1, x0:x1]),
                        ("G0 track (1:1 crop)", imgs["G0"][y0:y1, x0:x1]),
                        ("G1 track (1:1 crop)", imgs["G1"][y0:y1, x0:x1]),
                        ("G6 track (1:1 crop)", imgs["G6"][y0:y1, x0:x1]),
                    ],
                )
            elif key == "D07":
                g7_12 = read_png(variant_dirs["G7_G0_12"] / key / "synthetic.png", shape)
                ov = _r_grid_overlay(origin, caps, regions, masks, grid)
                y0, y1, x0, x1 = 70, 390, 0, 960
                sheet = _compose_highlight(
                    "D07 · Pakistan (Tail | cond D · Đêm | 613 cạnh XAI-R) — G7-24px xóa gần hết biên chữ nhật R↔K trên trời đêm",
                    "Biên cắt ngang/đứng trên bầu trời trái biến mất gần như hoàn toàn ở G7-24px, trong khi đường viền pháo đài cổ (Keep) giữ nguyên từng byte (Keep error = 0).",
                    [
                        ("Original (1536×662)", imgs["Original"]),
                        ("G0 final · 3px lộ khung chữ nhật trên trời trái (1536×662)", imgs["G0"]),
                        ("G7-G0 · 24px xóa mượt biên R↔K (1536×662)", imgs["G7_G0_24"]),
                        ("Permissions K(đỏ) / R(xanh) + đường cắt R-XAI (trắng)", ov),
                    ],
                    bottom_crops=[
                        ("G0 · 3px base (1:1 crop)", imgs["G0"][y0:y1, x0:x1]),
                        ("G7-G0 · 12px (1:1 crop)", g7_12[y0:y1, x0:x1]),
                        ("G7-G0 · 24px (1:1 crop)", imgs["G7_G0_24"][y0:y1, x0:x1]),
                    ],
                )
            elif key == "D10":
                y0, y1, x0, x1 = 40, 360, 576, 1536
                sheet = _compose_highlight(
                    "D10 · Ecuador (Medium | cond D · Đêm | gain 0.18) — HALLUCINATION địa lý nghiêm trọng ở G6",
                    "G6 (prompt G1 + strength 0.86) tự bịa thêm cả dãy núi tuyết giả lớn ở vùng trời phải (kéo tụt DINOv3 và Depth). G1 (strength 0.80) giữ trời đêm sạch, không bịa địa hình.",
                    [
                        ("Original · đường chân trời phẳng không có núi cao (1536×662)", imgs["Original"]),
                        ("G1 final · trời đêm xanh tối sạch, bảo toàn địa lý (1536×662)", imgs["G1"]),
                        ("G2 final · mây tối, không bịa núi (1536×662)", imgs["G2"]),
                        ("G6 final · BỊA DÃY NÚI TUYẾT GIẢ ở vùng trời phải! (1536×662)", imgs["G6"]),
                    ],
                    bottom_crops=[
                        ("Original horizon (1:1 crop)", imgs["Original"][y0:y1, x0:x1]),
                        ("G1 final horizon (1:1 crop)", imgs["G1"][y0:y1, x0:x1]),
                        ("G6 final horizon · NÚI GIẢ (1:1 crop)", imgs["G6"][y0:y1, x0:x1]),
                    ],
                )
            rel_hl = f"highlights/highlight-{key}.jpg"
            sha_hl, size_hl = _save_jpeg(sheet, args.out / rel_hl, quality=90)
            manifest["highlights"][key] = {
                "path": rel_hl, "width": sheet.size[0], "height": sheet.size[1],
                "sha256": sha_hl, "bytes": size_hl,
            }
            print(f"Highlight {key}: {sheet.size[0]}x{sheet.size[1]} ({size_hl/1024:.0f} KB)", flush=True)

        print(f"Exported native 1536x662 for {key}", flush=True)

    (args.out / "native-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE: wrote {total_written} native 1536x662 JPEGs + {len(manifest['highlights'])} highlights, missing={len(manifest['missing'])}", flush=True)


def build_html(report_dir: Path):
    """Build interactive HTML gallery with native 1536x662 lightbox and Before/After split slider."""
    manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    obs = [json.loads(l) for l in (report_dir / "observations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    notes = {}
    if (report_dir / "visual-review.csv").exists():
        with (report_dir / "visual-review.csv").open(newline="", encoding="utf-8") as f:
            notes = {r["sample_id"]: r["observation"] for r in csv.DictReader(f)}

    if manifest.get("missing"):
        raise ValueError(f"Missing native artifacts recorded: {manifest['missing']}")

    # Verify every referenced native JPEG exists and is strictly 1536x662 (never upscaled)
    verified_paths = set()
    for key, files in manifest["slots"].items():
        for v in ALL_GALLERY_VARIANTS:
            entry = files[v]
            p = report_dir / entry["path"]
            if p not in verified_paths:
                with Image.open(p) as im:
                    if im.size != NATIVE_SIZE:
                        raise ValueError(f"Non-native image {p}: {im.size} != {NATIVE_SIZE}")
                verified_paths.add(p)

    # Compact JS metadata for all 40 slots
    js_slots = {}
    cards_html = []
    for rec in obs:
        s = rec["sample"]
        key = s["sample_id"]
        cond = s["executed_condition"]
        r_edges = s["r_grid_edges"]
        files = manifest["slots"][key]
        v_map = {}
        thumbs = []
        for v in ALL_GALLERY_VARIANTS:
            info = files[v]
            v_map[v] = {
                "path": info["path"],
                "label": VARIANT_LABELS[v],
                "dedup_of": info["dedup_of"],
            }
            dedup_tag = f' <span class="dedup">(= {info["dedup_of"]})</span>' if info["dedup_of"] else ""
            thumbs.append(
                f'<figure class="tile">'
                f'<a href="{escape(info["path"])}" class="open-native" data-slot="{key}" data-variant="{v}" '
                f'title="Click xem native 1536×662">'
                f'<img src="{escape(info["path"])}" alt="{key} {VARIANT_LABELS[v]}" loading="lazy"></a>'
                f'<figcaption>{escape(VARIANT_LABELS[v])}{dedup_tag}</figcaption></figure>'
            )

        g0m, g1m, g2m, g6m = (rec["variants"][x] for x in ("G0", "G1", "G2", "G6"))
        g7m = rec["variants"]["G7_G6_24"]
        is_hl = key in HIGHLIGHT_IDS
        js_slots[key] = {
            "source_id": s["source_id"],
            "group": s["group"],
            "condition": cond,
            "slot_id": s["slot_id"],
            "gain": s["gain"],
            "r_grid_edges": r_edges,
            "variants": v_map,
        }
        badges = [
            f'<span class="badge cond-{cond}">Mã {cond}</span>',
            f'<span class="badge">{escape(s["group"])}</span>',
            f'<span class="badge">gain {s["gain"]:.2f}</span>',
            f'<span class="badge">DINO G0/G1/G6: {g0m["dino_cosine"]:.3f} / {g1m["dino_cosine"]:.3f} / {g6m["dino_cosine"]:.3f}</span>',
        ]
        if r_edges > 0:
            badges.append(f'<span class="badge xai">Biên XAI-R: {r_edges} cạnh</span>')
        if is_hl:
            badges.append(f'<a class="badge hl" href="highlights/highlight-{key}.jpg" target="_blank">Ảnh so sánh lớn ★</a>')

        default_left = "G6" if r_edges > 0 else "Original"
        default_right = "G7_G6_24" if r_edges > 0 else ("G1" if cond in ("B", "C", "D") else "G6")
        cards_html.append(
            f'<article class="slot-card" id="{key}" data-cond="{cond}" data-xai="{1 if r_edges > 0 else 0}" '
            f'data-hl="{1 if is_hl else 0}" data-search="{escape((key + " " + s["source_id"]).lower())}">'
            f'<div class="card-head"><div><h2>{key} · {escape(s["source_id"])}</h2>'
            f'<div class="badges">{"".join(badges)}</div></div>'
            f'<div class="actions">'
            f'<button type="button" class="btn-compare" data-slot="{key}" data-left="{default_left}" data-right="{default_right}">⇄ So sánh Trước / Sau (1536×662)</button>'
            f'<a class="btn-board" href="{key}.jpg" target="_blank">Board 16-panel</a>'
            + (f'<a class="btn-board" href="seam-{key}.jpg" target="_blank">Cận cảnh XAI 1:1</a>' if s["has_seam_board"] else "")
            + f'</div></div>'
            f'<div class="tile-grid">{"".join(thumbs)}</div>'
            + (f'<p class="note">{escape(notes[key])}</p>' if key in notes else "")
            + '</article>'
        )

    hl_cards = []
    hl_captions = {
        "A03": "Thời tiết âm u: G6 phủ mây xám nhiều lớp thuyết phục nhất từ trời xanh",
        "A05": "Biên XAI 3×3 (R↔L): G7-24px làm mềm cạnh sắc và lộ giới hạn dải màu T",
        "B08": "Texture bất thường trên đường sỏi trắng: G2/G6 nhiều đốm hơn G1/T",
        "B09": "Vạch đường giả & Biên XAI: G6 xóa sạch vạch giả của G2, G7-24px làm mượt biên trời",
        "C05": "Hạt mặt đường ở chạng vạng: G1 giữ đường sạch hơn rõ rệt so với G2 và G6",
        "D02": "Vạch đường giả cảnh đêm: G1 triệt tiêu tốt nhất, G6 tái xuất hiện một phần",
        "D07": "Biên XAI 3×3 (R↔K): G7-24px xóa gần hết biên chữ nhật trời đêm, giữ Keep = 0",
        "D10": "Hallucination địa lý nghiêm trọng: G6 bịa dãy núi tuyết giả trên trời phải; G1 sạch",
    }
    for key in HIGHLIGHT_IDS:
        hl = manifest["highlights"][key]
        hl_cards.append(
            f'<div class="hl-card">'
            f'<a href="{escape(hl["path"])}" target="_blank">'
            f'<img src="{escape(hl["path"])}" alt="Highlight {key}" loading="lazy"></a>'
            f'<div class="hl-meta"><strong>{key}</strong> ({hl["width"]}×{hl["height"]} native) — '
            f'{escape(hl_captions[key])} · <a href="#{key}">Tới đủ 11 ảnh {key}</a></div></div>'
        )

    html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA Phase 5 Round 2 · Native 1536×662 Gallery &amp; Before/After Comparator</title>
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
.badge.xai{{background:#4a3518;color:#ffd98a}}.badge.hl{{background:#1b4d3e;color:#9ff5ce}}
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
<h1>GeoCERA · Phase 5 Round 2 — Native 1536×662 Gallery &amp; So sánh Trước / Sau</h1>
<p>Đủ <strong>40/40 nguồn khóa</strong> từ artifact PNG native <code>1536×662</code> (không upscale từ board). Click bất kỳ ảnh nào để xem độ phân giải gốc <code>1536×662</code> hoặc mở thanh kéo so sánh trực tiếp giữa hai biến thể bất kỳ.</p>
<p><a href="README.md">Báo cáo Round 2</a> · <a href="summary.csv">Summary 12 biến thể</a> · <a href="g7-grid-subset.csv">Tổng hợp 7 slot XAI-R</a> · <a href="per-slot.csv">Per-slot (480 dòng)</a></p>
<div class="toolbar">
  <button class="filter-btn active" data-filter="all">Tất cả (40)</button>
  <button class="filter-btn" data-filter="A">A · Âm u (10)</button>
  <button class="filter-btn" data-filter="B">B · Mưa nhẹ (10)</button>
  <button class="filter-btn" data-filter="C">C · Chạng vạng (10)</button>
  <button class="filter-btn" data-filter="D">D · Đêm (10)</button>
  <button class="filter-btn" data-filter="xai">7 slot biên XAI-R</button>
  <button class="filter-btn" data-filter="hl">8 ca tiêu biểu</button>
  <input id="searchBox" type="search" placeholder="Tìm mã slot hoặc quốc gia (vd: D10, Ecuador)...">
</div>
</header>

<section id="highlights">
<h2>8 ảnh so sánh kích thước lớn tiêu biểu (Native 1536×662 + Cận cảnh 1:1)</h2>
<div class="hl-grid">{"".join(hl_cards)}</div>
</section>

<section id="all-slots">
<h2>Toàn bộ 40 nguồn khóa (Click ảnh để xem native 1536×662)</h2>
{"".join(cards_html)}
</section>
</main>

<!-- Native Lightbox Modal -->
<div class="modal" id="nativeModal">
  <div class="modal-bar">
    <strong id="nativeTitle"></strong>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button id="prevVarBtn">← Biến thể trước</button>
      <button id="nextVarBtn">Biến thể sau →</button>
      <button id="toggle11Btn">Chuyển 1:1 (1536×662)</button>
      <button id="switchToCmpBtn">⇄ So sánh với biến thể khác</button>
      <a id="rawLink" href="#" target="_blank">Mở file gốc 1536×662 ↗</a>
      <button id="closeNativeBtn">Đóng (Esc)</button>
    </div>
  </div>
  <div class="modal-body native-view" id="nativeBody"><img id="nativeImg" src="" alt=""></div>
</div>

<!-- Before/After Comparator Modal -->
<div class="modal" id="cmpModal">
  <div class="modal-bar">
    <strong id="cmpTitle"></strong>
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
const ORDER = {json.dumps(list(ALL_GALLERY_VARIANTS))};
let curSlot = null, curVar = null;

// Filters & Search
let activeFilter = "all";
function applyFilters() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  document.querySelectorAll(".slot-card").forEach(el => {{
    const matchF = activeFilter === "all" || el.dataset.cond === activeFilter
      || (activeFilter === "xai" && el.dataset.xai === "1")
      || (activeFilter === "hl" && el.dataset.hl === "1");
    const matchQ = !q || el.dataset.search.includes(q);
    el.style.display = (matchF && matchQ) ? "" : "none";
  }});
}}
document.querySelectorAll(".filter-btn").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll(".filter-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); activeFilter = b.dataset.filter; applyFilters();
}}));
document.getElementById("searchBox").addEventListener("input", applyFilters);

// Native Lightbox
const nativeModal = document.getElementById("nativeModal");
const nativeBody = document.getElementById("nativeBody");
function showNative(slot, variant) {{
  curSlot = slot; curVar = variant;
  const s = SLOTS[slot], v = s.variants[variant];
  document.getElementById("nativeTitle").textContent = `${{slot}} · ${{s.source_id}} · ${{v.label}} (1536×662 native)` + (v.dedup_of ? ` [trùng bit ${{v.dedup_of}}]` : "");
  document.getElementById("nativeImg").src = v.path;
  document.getElementById("rawLink").href = v.path;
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
document.getElementById("switchToCmpBtn").onclick = () => {{ nativeModal.classList.remove("open"); showCmp(curSlot, "Original", curVar === "Original" ? "G6" : curVar); }};

// Before/After Comparator
const cmpModal = document.getElementById("cmpModal");
const cmpLeftSel = document.getElementById("cmpLeftSel");
const cmpRightSel = document.getElementById("cmpRightSel");
const cmpRange = document.getElementById("cmpRange");
const cmpWrap = document.getElementById("cmpWrap");
function setSplit(pct) {{
  cmpRange.value = pct;
  document.getElementById("cmpTop").style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
  document.getElementById("cmpHandle").style.left = `${{pct}}%`;
}}
function updateCmpImgs() {{
  const s = SLOTS[curSlot], lv = s.variants[cmpLeftSel.value], rv = s.variants[cmpRightSel.value];
  document.getElementById("cmpLeftImg").src = lv.path;
  document.getElementById("cmpRightImg").src = rv.path;
  document.getElementById("cmpLeftTag").textContent = lv.label;
  document.getElementById("cmpRightTag").textContent = rv.label;
}}
function showCmp(slot, leftV, rightV) {{
  curSlot = slot;
  const s = SLOTS[slot];
  document.getElementById("cmpTitle").textContent = `So sánh Trước / Sau · ${{slot}} (${{s.source_id}}) · 1536×662 native`;
  cmpLeftSel.innerHTML = cmpRightSel.innerHTML = ORDER.map(k => `<option value="${{k}}">${{s.variants[k].label}}</option>`).join("");
  cmpLeftSel.value = leftV; cmpRightSel.value = rightV;
  const presets = [["Original","G6"],["T","G6"],["G0","G1"],["G2","G6"],["G6","G7_G6_24"],["G0","G7_G0_24"]];
  const pDiv = document.getElementById("cmpPresets");
  pDiv.innerHTML = presets.map(([a,b]) => `<button type="button" data-a="${{a}}" data-b="${{b}}">${{a}} ↔ ${{b}}</button>`).join("");
  pDiv.querySelectorAll("button").forEach(btn => btn.onclick = () => {{ cmpLeftSel.value = btn.dataset.a; cmpRightSel.value = btn.dataset.b; updateCmpImgs(); }});
  updateCmpImgs(); setSplit(50);
  cmpModal.classList.add("open");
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
</script>
</body></html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Built interactive index.html verifying {len(verified_paths)} distinct native 1536x662 JPEGs and {len(HIGHLIGHT_IDS)} highlights", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "build-html"))
    for name in ("config", "model-lock", "stage0", "dataset", "shared-manifest", "sample",
                 "baseline", "round1", "round2", "out", "report-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shared-sha256")
    args = parser.parse_args()
    if args.action == "export":
        export_native(args)
    else:
        build_html(args.report_dir)


if __name__ == "__main__":
    main()
