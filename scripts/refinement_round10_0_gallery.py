"""Gallery, 12-panel boards, 1:1 native crops, figures & interactive HTML publisher
for Phase 5 Round 10.0: SOLO Light Source Detection & Geographic Permission Feasibility Study.

Subcommands:
  - export  : Runs on UIT after `refinement_round10_0.py run`. Renders 10 comprehensive
              12-panel boards (boards/D01.jpg..D10.jpg), 10 native 1:1 crop highlight sheets
              (highlights/D01_highlight.jpg..D10_highlight.jpg), native 1536x662 interactive
              overlay layers (layers/D01..D10/), and copies CSV/JSON outputs.
  - publish : Runs locally after downloading export.tar.gz into reports/phase5-refinement-round10-0/.
              Generates 4 publication figures (figures/*.png) and self-contained interactive
              index.html with live overlay toggles, 1:1 zoom, unified legend, and embedded tables.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Matches geocera.generation.policy constants without pulling scipy on local publish
KEEP, LIGHT, INPAINT = 0, 1, 2

SOLO_CLASSES: tuple[dict[str, Any], ...] = (
    {"pred_id": 0, "new_id": 0, "name": "unlabeled", "is_light_source": False, "color_rgb": (0, 0, 0)},
    {"pred_id": 1, "new_id": 1, "name": "window_building", "is_light_source": True, "color_rgb": (255, 215, 0)},
    {"pred_id": 2, "new_id": 2, "name": "window_parked", "is_light_source": True, "color_rgb": (255, 127, 0)},
    {"pred_id": 3, "new_id": 3, "name": "window_transport", "is_light_source": True, "color_rgb": (204, 153, 0)},
    {"pred_id": 4, "new_id": 4, "name": "traffic_light", "is_light_source": True, "color_rgb": (255, 48, 48)},
    {"pred_id": 5, "new_id": 5, "name": "street_light", "is_light_source": True, "color_rgb": (0, 229, 255)},
    {"pred_id": 6, "new_id": 9, "name": "front_light", "is_light_source": True, "color_rgb": (57, 255, 20)},
    {"pred_id": 7, "new_id": 10, "name": "rear_light", "is_light_source": True, "color_rgb": (255, 0, 170)},
    {"pred_id": 8, "new_id": 11, "name": "advertisement", "is_light_source": True, "color_rgb": (168, 85, 247)},
    {"pred_id": 9, "new_id": 13, "name": "clock_inferred", "is_light_source": True, "color_rgb": (152, 251, 152)},
)


def load_round10_0_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

# Unified palette (matches configs/round10_0_experimental.json)
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    c["pred_id"]: tuple(c["color_rgb"]) for c in SOLO_CLASSES
}
CLASS_NAMES: dict[int, str] = {c["pred_id"]: c["name"] for c in SOLO_CLASSES}

KLR_COLORS = {
    "K": (220, 48, 48),     # Red = Hard Keep
    "L": (245, 176, 40),    # Amber = Light-only
    "R": (36, 188, 224),    # Cyan = Inpaint
    "UI": (110, 110, 120),  # Gray = UI (subset of K)
}

FEAS_COLORS = {
    "protected": (235, 52, 52),   # Red = M_i ∩ K
    "editable": (34, 211, 102),   # Green = M_i ∩ (L ∪ R) \ UI
    "compatible": (255, 215, 0),  # Gold = Level C (building window in L)
}


def _load_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _colormap_magma(val01: np.ndarray) -> np.ndarray:
    """Compact deterministic magma-like LUT (no matplotlib dependency needed on export)."""
    stops = np.array([
        [0, 0, 4],
        [44, 17, 95],
        [114, 31, 129],
        [182, 54, 121],
        [241, 96, 93],
        [254, 176, 120],
        [252, 253, 191],
    ], dtype=np.float32)
    x = np.clip(val01, 0.0, 1.0) * (len(stops) - 1)
    idx0 = np.floor(x).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(stops) - 1)
    t = (x - idx0)[..., None]
    rgb = (1.0 - t) * stops[idx0] + t * stops[idx1]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _colormap_viridis(val01: np.ndarray) -> np.ndarray:
    stops = np.array([
        [68, 1, 84],
        [65, 68, 135],
        [42, 120, 142],
        [34, 168, 132],
        [122, 209, 81],
        [253, 231, 37],
    ], dtype=np.float32)
    x = np.clip(val01, 0.0, 1.0) * (len(stops) - 1)
    idx0 = np.floor(x).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(stops) - 1)
    t = (x - idx0)[..., None]
    rgb = (1.0 - t) * stops[idx0] + t * stops[idx1]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _blend_overlay(base_rgb: np.ndarray, overlay_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    out = base_rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    if m.any():
        out[m] = (1.0 - alpha) * out[m] + alpha * overlay_rgb[m].astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _mask_outline(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    m = mask.astype(bool)
    if not m.any():
        return m
    return m & ~binary_erosion(m)


def _render_solo_semantic_rgba(pred_id: np.ndarray) -> np.ndarray:
    h, w = pred_id.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for pid, color in CLASS_COLORS.items():
        if pid == 0:
            continue
        m = pred_id == pid
        if m.any():
            rgba[m, 0] = color[0]
            rgba[m, 1] = color[1]
            rgba[m, 2] = color[2]
            rgba[m, 3] = 215
    return rgba


def _render_instance_rgba(instance_map: np.ndarray, inst_rows: list[dict[str, str]]) -> np.ndarray:
    h, w = instance_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rng = np.random.default_rng(1000)
    max_id = int(instance_map.max())
    palette = rng.integers(70, 256, size=(max_id + 1, 3), dtype=np.uint8)
    palette[0] = 0
    fg = instance_map > 0
    if fg.any():
        rgba[fg, :3] = palette[instance_map[fg]]
        rgba[fg, 3] = 175
        # Crisp bright outlines per instance
        outline = np.zeros((h, w), dtype=bool)
        outline[:-1, :] |= (instance_map[:-1, :] != instance_map[1:, :]) & (instance_map[:-1, :] > 0)
        outline[1:, :] |= (instance_map[:-1, :] != instance_map[1:, :]) & (instance_map[1:, :] > 0)
        outline[:, :-1] |= (instance_map[:, :-1] != instance_map[:, 1:]) & (instance_map[:, :-1] > 0)
        outline[:, 1:] |= (instance_map[:, :-1] != instance_map[:, 1:]) & (instance_map[:, 1:] > 0)
        rgba[outline, :3] = 255
        rgba[outline, 3] = 255
    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    font = _load_font(12)
    # Annotate top 18 largest instances so overlay stays readable
    top = sorted(inst_rows, key=lambda r: -int(r["area_px"]))[:18]
    for r in top:
        x0, y0 = int(r["bbox_x0"]), int(r["bbox_y0"])
        tag = f"#{r['instance_id']}"
        ty = max(0, y0 - 13)
        draw.rectangle([x0, ty, x0 + len(tag) * 7 + 4, ty + 13], fill=(0, 0, 0, 195))
        draw.text((x0 + 2, ty), tag, fill=(255, 255, 255, 255), font=font)
    return np.asarray(img)


def _render_klr_rgba(caps: np.ndarray, ui_mask: np.ndarray) -> np.ndarray:
    h, w = caps.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for val, key in ((KEEP, "K"), (LIGHT, "L"), (INPAINT, "R")):
        m = caps == val
        rgba[m, :3] = KLR_COLORS[key]
        rgba[m, 3] = 135
    u = ui_mask.astype(bool)
    rgba[u, :3] = KLR_COLORS["UI"]
    rgba[u, 3] = 210
    return rgba


def _render_binary_rgba(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask.astype(bool)
    if m.any():
        rgba[m, :3] = color
        rgba[m, 3] = 215
        out = _mask_outline(m)
        rgba[out, :3] = 255
        rgba[out, 3] = 255
    return rgba


def _render_conf_rgba(pred_id: np.ndarray, pred_conf: np.ndarray) -> np.ndarray:
    h, w = pred_id.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg = pred_id > 0
    if fg.any():
        cm = _colormap_magma(pred_conf.astype(np.float32))
        rgba[fg, :3] = cm[fg]
        rgba[fg, 3] = 235
    return rgba


def _composite_rgba_on_rgb(base_rgb: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    alpha = (rgba[..., 3:4].astype(np.float32)) / 255.0
    out = base_rgb.astype(np.float32) * (1.0 - alpha) + rgba[..., :3].astype(np.float32) * alpha
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _select_representative_instances(inst_rows: list[dict[str, str]], max_crops: int = 4) -> list[dict[str, str]]:
    """Select up to 4 diverse representative instances per slot for 1:1 native crops."""
    if not inst_rows:
        return []
    chosen: list[dict[str, str]] = []
    used_ids: set[str] = set()

    def _pick(pred_fn, sort_key):
        cands = [r for r in inst_rows if r["instance_id"] not in used_ids and pred_fn(r)]
        if cands:
            cands.sort(key=sort_key)
            chosen.append(cands[0])
            used_ids.add(cands[0]["instance_id"])

    # 1. Largest semantically compatible (Level C) instance
    _pick(lambda r: r["level_C_semantically_compatible"] == "True", lambda r: (-int(r["compat_px"]), -int(r["area_px"])))
    # 2. Largest partially editable instance cut by K
    _pick(lambda r: r["edit_category"] == "partially_editable", lambda r: -int(r["area_px"]))
    # 3. Largest fully protected instance (T1/vehicle/sign/unknown)
    _pick(lambda r: r["edit_category"] == "fully_protected", lambda r: -int(r["area_px"]))
    # 4. Largest spatially editable but semantically incompatible (e.g., street_light protrusion or vehicle edge)
    _pick(
        lambda r: r["level_B_spatially_editable"] == "True" and r["level_C_semantically_compatible"] != "True",
        lambda r: -int(r["area_px"]),
    )
    # Fill remaining slots by largest area
    for r in sorted(inst_rows, key=lambda x: -int(x["area_px"])):
        if len(chosen) >= max_crops:
            break
        if r["instance_id"] not in used_ids:
            chosen.append(r)
            used_ids.add(r["instance_id"])
    return chosen[:max_crops]


def _crop_box_native(bbox: tuple[int, int, int, int], h: int, w: int, crop_h: int, crop_w: int) -> tuple[int, int, int, int]:
    """Compute exact 1:1 native pixel window centered on instance bbox (clamped to image bounds)."""
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    bw = max(x1 - x0, 1)
    bh = max(y1 - y0, 1)
    cw = min(w, max(crop_w, bw + 48))
    ch = min(h, max(crop_h, bh + 48))
    rx0 = max(0, min(w - cw, cx - cw // 2))
    ry0 = max(0, min(h - ch, cy - ch // 2))
    return rx0, ry0, rx0 + cw, ry0 + ch


def _draw_panel(img_rgb: np.ndarray, title: str, pw: int, ph: int, font: Any) -> Image.Image:
    bar_h = 28
    canvas = Image.new("RGB", (pw, ph + bar_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, pw, bar_h], fill=(24, 30, 40))
    draw.text((8, 5), title, fill=(238, 242, 248), font=font)
    resized = Image.fromarray(img_rgb, mode="RGB").resize((pw, ph), resample=Image.Resampling.LANCZOS)
    canvas.paste(resized, (0, bar_h))
    return canvas


def _draw_legend_strip(width: int, slot_row: dict[str, str]) -> Image.Image:
    h = 92
    canvas = Image.new("RGB", (width, h), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(14)
    f_leg = _load_font(13)

    sid = slot_row["sample_id"]
    header = (
        f"Round 10.0 SOLO Feasibility | {sid} ({slot_row['country']}, {slot_row['group']}, slot {slot_row['slot_id']}) | "
        f"A={slot_row['n_instances_A_detected']}  B(edit)={slot_row['n_instances_B_spatially_editable']}  "
        f"C(compat)={slot_row['n_instances_C_semantically_compatible']}  D(R4.2)={slot_row['n_instances_D_r42_compatible']}  "
        f"light_px={slot_row['light_total_px']} (K={float(slot_row['light_f_K'])*100:.1f}%, "
        f"L={float(slot_row['light_f_L'])*100:.1f}%, R={float(slot_row['light_f_R'])*100:.1f}%)"
    )
    draw.text((14, 8), header, fill=(248, 250, 252), font=f_title)

    # Row 1: SOLO 9 foreground classes
    x = 14
    y1 = 38
    draw.text((x, y1), "SOLO classes:", fill=(180, 192, 210), font=f_sub)
    x += 110
    for cls in SOLO_CLASSES:
        if not cls["is_light_source"]:
            continue
        col = tuple(cls["color_rgb"])
        draw.rectangle([x, y1 + 2, x + 14, y1 + 16], fill=col, outline=(255, 255, 255))
        lbl = f"{cls['pred_id']}:{cls['name']}"
        draw.text((x + 19, y1 + 1), lbl, fill=(230, 236, 245), font=f_leg)
        x += 26 + len(lbl) * 7 + 12

    # Row 2: GeoCERA K/L/R + Feasibility colors
    x = 14
    y2 = 64
    items = [
        ("K (Hard Keep)", KLR_COLORS["K"]),
        ("L (Light-only)", KLR_COLORS["L"]),
        ("R (Inpaint)", KLR_COLORS["R"]),
        ("UI (subset K)", KLR_COLORS["UI"]),
        ("Protected light (M∩K)", FEAS_COLORS["protected"]),
        ("Editable light (M∩(L∪R)\\UI)", FEAS_COLORS["editable"]),
        ("Compatible Level C (win∩bldg∩L)", FEAS_COLORS["compatible"]),
    ]
    for lbl, col in items:
        draw.rectangle([x, y2 + 2, x + 14, y2 + 16], fill=col, outline=(255, 255, 255))
        draw.text((x + 19, y2 + 1), lbl, fill=(224, 232, 242), font=f_leg)
        x += 26 + len(lbl) * 7 + 16
    return canvas


def _build_native_crops_panel(
    rgb_x: np.ndarray,
    rgb_r42: np.ndarray,
    sem_rgba: np.ndarray,
    prot_mask: np.ndarray,
    edit_mask: np.ndarray,
    compat_mask: np.ndarray,
    reps: list[dict[str, str]],
    pw: int,
    ph: int,
) -> Image.Image:
    """Build Panel 12: exact 1:1 native pixel crops strip inside the 12-panel board."""
    bar_h = 28
    canvas = Image.new("RGB", (pw, ph + bar_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(16)
    f_cap = _load_font(12)
    draw.rectangle([0, 0, pw, bar_h], fill=(24, 30, 40))
    draw.text((8, 5), "12. Native 1:1 Crops (Orig X | SOLO+Split | R4.2)", fill=(238, 242, 248), font=f_hdr)

    if not reps:
        draw.text((16, bar_h + 24), "No SOLO light instances detected on this slot.", fill=(200, 206, 216), font=f_hdr)
        return canvas

    h, w = rgb_x.shape[:2]
    n_show = min(len(reps), 3)
    row_h = ph // n_show
    col_w = (pw - 16) // 3

    # Build combined split overlay: red=protected, green=editable(non-C), gold=compatible C
    split_vis = rgb_x.copy()
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["protected"]), prot_mask, 0.55)
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["editable"]), edit_mask & ~compat_mask, 0.55)
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["compatible"]), compat_mask, 0.72)

    for idx in range(n_show):
        r = reps[idx]
        bbox = (int(r["bbox_x0"]), int(r["bbox_y0"]), int(r["bbox_x1"]), int(r["bbox_y1"]))
        # Native 1:1 crop window fitted into (col_w - 6, row_h - 22) without upscaling!
        cw_target = max(32, col_w - 6)
        ch_target = max(32, row_h - 22)
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        x0 = max(0, min(w - cw_target, cx - cw_target // 2))
        y0 = max(0, min(h - ch_target, cy - ch_target // 2))
        x1 = min(w, x0 + cw_target)
        y1 = min(h, y0 + ch_target)

        ry = bar_h + idx * row_h
        cap = (
            f"#{r['instance_id']} {r['class_name']} ({r['area_px']}px) "
            f"cov={float(r['coverage_edit'])*100:.0f}% C={r['level_C_semantically_compatible']} "
            f"parent={r['primary_semantic_parent']}"
        )
        draw.text((8, ry + 2), cap[:95], fill=(245, 224, 130), font=f_cap)
        for ci, src_img in enumerate((rgb_x, split_vis, rgb_r42)):
            crop = Image.fromarray(src_img[y0:y1, x0:x1], mode="RGB")
            canvas.paste(crop, (6 + ci * col_w, ry + 18))
    return canvas


def _build_highlight_sheet(
    slot_row: dict[str, str],
    rgb_x: np.ndarray,
    rgb_r42: np.ndarray,
    sem_vis: np.ndarray,
    klr_vis: np.ndarray,
    prot_mask: np.ndarray,
    edit_mask: np.ndarray,
    compat_mask: np.ndarray,
    reps: list[dict[str, str]],
) -> Image.Image:
    """Dedicated high-resolution 1:1 native crop sheet (5 columns x up to 4 instances) for direct review."""
    h, w = rgb_x.shape[:2]
    split_vis = rgb_x.copy()
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["protected"]), prot_mask, 0.58)
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["editable"]), edit_mask & ~compat_mask, 0.58)
    split_vis = _blend_overlay(split_vis, np.full_like(rgb_x, FEAS_COLORS["compatible"]), compat_mask, 0.78)

    col_titles = ["Original X (1:1)", "SOLO Semantic (1:1)", "GeoCERA K/L/R (1:1)", "Prot(R)/Edit(G)/Compat(Y)", "R4.2 Final (1:1)"]
    cell_w, cell_h = 260, 180
    pad = 8
    hdr_h = 56
    sub_h = 26
    n_rows = max(1, len(reps))
    total_w = pad + 5 * (cell_w + pad)
    total_h = hdr_h + n_rows * (sub_h + cell_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_sub = _load_font(13)

    draw.text(
        (pad, 8),
        f"{slot_row['sample_id']} ({slot_row['country']}) — Native 1:1 Pixel Crops of Representative SOLO Instances "
        f"(A={slot_row['n_instances_A_detected']}, B={slot_row['n_instances_B_spatially_editable']}, C={slot_row['n_instances_C_semantically_compatible']})",
        fill=(248, 250, 252),
        font=f_title,
    )
    for ci, ct in enumerate(col_titles):
        draw.text((pad + ci * (cell_w + pad), 34), ct, fill=(175, 195, 220), font=f_sub)

    if not reps:
        draw.text((pad, hdr_h + 40), "No SOLO light sources detected on this image.", fill=(220, 220, 230), font=f_title)
        return canvas

    sources = (rgb_x, sem_vis, klr_vis, split_vis, rgb_r42)
    for ri, r in enumerate(reps):
        y_top = hdr_h + ri * (sub_h + cell_h + pad)
        bbox = (int(r["bbox_x0"]), int(r["bbox_y0"]), int(r["bbox_x1"]), int(r["bbox_y1"]))
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        x0 = max(0, min(w - cell_w, cx - cell_w // 2))
        y0 = max(0, min(h - cell_h, cy - cell_h // 2))
        x1 = min(w, x0 + cell_w)
        y1 = min(h, y0 + cell_h)

        # Draw instance bounding box relative to crop on the split view
        cap = (
            f"Inst #{r['instance_id']} | {r['class_name']} | area={r['area_px']}px | "
            f"K={float(r['f_K'])*100:.0f}% L={float(r['f_L'])*100:.0f}% R={float(r['f_R'])*100:.0f}% | "
            f"cov_edit={float(r['coverage_edit'])*100:.1f}% | compat_C={r['level_C_semantically_compatible']} | "
            f"conf={float(r['conf_mean']):.2f} | parent={r['primary_semantic_parent']}"
        )
        draw.text((pad, y_top + 4), cap, fill=(250, 226, 130), font=f_sub)
        for ci, src in enumerate(sources):
            crop = Image.fromarray(src[y0:y1, x0:x1], mode="RGB")
            px = pad + ci * (cell_w + pad)
            py = y_top + sub_h
            canvas.paste(crop, (px, py))
            # Thin cyan indicator box on Original X and split panel showing exact bbox
            if ci in (0, 3):
                bx0 = px + max(0, bbox[0] - x0)
                by0 = py + max(0, bbox[1] - y0)
                bx1 = px + min(x1 - x0 - 1, bbox[2] - x0)
                by1 = py + min(y1 - y0 - 1, bbox[3] - y0)
                if bx1 > bx0 and by1 > by0:
                    draw.rectangle([bx0, by0, bx1, by1], outline=(0, 240, 255), width=1)
    return canvas


def cmd_export(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    run_root: Path = args.run_root
    out: Path = args.out
    (out / "boards").mkdir(parents=True, exist_ok=True)
    (out / "highlights").mkdir(parents=True, exist_ok=True)
    (out / "layers").mkdir(parents=True, exist_ok=True)

    # Copy tabular & metadata outputs
    for fname in (
        "per-slot.csv",
        "per-instance.csv",
        "per-class.csv",
        "permission-summary.csv",
        "coverage-sensitivity.csv",
        "protocol-manifest.json",
        "smoke-summary.json",
        "run-summary.json",
        "reproducibility.json",
    ):
        src = run_root / fname
        if src.is_file():
            shutil.copy2(src, out / fname)

    slot_rows = {r["sample_id"]: r for r in _read_csv(run_root / "per-slot.csv")}
    inst_rows_all = _read_csv(run_root / "per-instance.csv")
    inst_by_slot: dict[str, list[dict[str, str]]] = {sid: [] for sid in r10_cfg["slots"]}
    for r in inst_rows_all:
        inst_by_slot.setdefault(r["sample_id"], []).append(r)

    f_panel = _load_font(16)
    viz_dir = run_root / "slot_viz"

    for sid in r10_cfg["slots"]:
        srow = slot_rows[sid]
        iro = inst_by_slot.get(sid, [])
        rgb_x = np.asarray(Image.open(viz_dir / f"{sid}_orig.png").convert("RGB"))
        rgb_t = np.asarray(Image.open(viz_dir / f"{sid}_T.png").convert("RGB"))
        rgb_r42 = np.asarray(Image.open(viz_dir / f"{sid}_r42.png").convert("RGB"))
        with np.load(viz_dir / f"{sid}_masks.npz", allow_pickle=False) as m:
            pred_id = m["pred_id"]
            pred_conf = m["pred_conf"].astype(np.float32)
            instance_map = m["instance_map"]
            caps = m["caps"]
            ui_mask = m["ui_mask"].astype(bool)
            prot_union = m["protected_union"].astype(bool)
            edit_union = m["editable_union"].astype(bool)
            compat_union = m["compatible_union"].astype(bool)
            depth_norm = m["depth_norm"].astype(np.float32)

        sem_rgba = _render_solo_semantic_rgba(pred_id)
        inst_rgba = _render_instance_rgba(instance_map, iro)
        klr_rgba = _render_klr_rgba(caps, ui_mask)
        prot_rgba = _render_binary_rgba(prot_union, FEAS_COLORS["protected"])
        edit_rgba = _render_binary_rgba(edit_union, FEAS_COLORS["editable"])
        compat_rgba = _render_binary_rgba(compat_union, FEAS_COLORS["compatible"])
        conf_rgba = _render_conf_rgba(pred_id, pred_conf)
        depth_rgb = _colormap_viridis(depth_norm)

        # Save native 1536x662 interactive layers
        ldir = out / "layers" / sid
        ldir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_x, mode="RGB").save(ldir / "orig.jpg", quality=90, subsampling=0)
        Image.fromarray(rgb_t, mode="RGB").save(ldir / "T.jpg", quality=90, subsampling=0)
        Image.fromarray(rgb_r42, mode="RGB").save(ldir / "r42.jpg", quality=90, subsampling=0)
        Image.fromarray(depth_rgb, mode="RGB").save(ldir / "depth.jpg", quality=88)
        for lname, arr in (
            ("solo_sem.png", sem_rgba),
            ("solo_inst.png", inst_rgba),
            ("klr.png", klr_rgba),
            ("protected.png", prot_rgba),
            ("editable.png", edit_rgba),
            ("compatible.png", compat_rgba),
            ("conf.png", conf_rgba),
        ):
            Image.fromarray(arr, mode="RGBA").save(ldir / lname, optimize=True)

        # Build 12-panel board (4 rows x 3 cols)
        pw, ph = 768, 331
        sem_vis = _composite_rgba_on_rgb(rgb_x, sem_rgba)
        inst_vis = _composite_rgba_on_rgb(rgb_x, inst_rgba)
        klr_vis = _composite_rgba_on_rgb(rgb_x, klr_rgba)
        prot_vis = _composite_rgba_on_rgb(rgb_x, prot_rgba)
        edit_vis = _composite_rgba_on_rgb(rgb_x, edit_rgba)
        compat_vis = _composite_rgba_on_rgb(rgb_x, compat_rgba)
        conf_vis = _composite_rgba_on_rgb((rgb_x.astype(np.float32) * 0.45).astype(np.uint8), conf_rgba)

        reps = _select_representative_instances(iro, max_crops=4)
        panels = [
            _draw_panel(rgb_x, "1. Original X (UI-masked)", pw, ph, f_panel),
            _draw_panel(rgb_t, "2. Exposure-only T (gain=0.18)", pw, ph, f_panel),
            _draw_panel(rgb_r42, "3. R4.2 Final (Condition D)", pw, ph, f_panel),
            _draw_panel(sem_vis, f"4. SOLO Semantic Prediction (px={srow['light_total_px']})", pw, ph, f_panel),
            _draw_panel(inst_vis, f"5. SOLO Instances (A={srow['n_instances_A_detected']})", pw, ph, f_panel),
            _draw_panel(klr_vis, f"6. GeoCERA K/L/R (K={float(srow['image_K_frac'])*100:.1f}% L={float(srow['image_L_frac'])*100:.1f}% R={float(srow['image_R_frac'])*100:.1f}%)", pw, ph, f_panel),
            _draw_panel(prot_vis, f"7. Protected Light Sources (M∩K, full_K={srow['n_instances_fully_protected']})", pw, ph, f_panel),
            _draw_panel(edit_vis, f"8. Editable Light Sources (B={srow['n_instances_B_spatially_editable']}, cov={float(srow['light_coverage_edit'])*100:.1f}%)", pw, ph, f_panel),
            _draw_panel(compat_vis, f"9. Semantically Compatible (C={srow['n_instances_C_semantically_compatible']}, px={srow['light_compat_px']})", pw, ph, f_panel),
            _draw_panel(conf_vis, f"10. SOLO Confidence Map (mean={float(srow['mean_conf_fg']):.2f})", pw, ph, f_panel),
            _draw_panel(depth_rgb, "11. Depth Anything V2 (normalized)", pw, ph, f_panel),
            _build_native_crops_panel(rgb_x, rgb_r42, sem_rgba, prot_union, edit_union, compat_union, reps, pw, ph),
        ]

        gap = 8
        cols, rows_n = 3, 4
        panel_w, panel_h = panels[0].size
        board_w = gap + cols * (panel_w + gap)
        legend = _draw_legend_strip(board_w, srow)
        board_h = legend.size[1] + gap + rows_n * (panel_h + gap)
        board = Image.new("RGB", (board_w, board_h), (10, 12, 16))
        board.paste(legend, (0, 0))
        for idx, pimg in enumerate(panels):
            r_i, c_i = divmod(idx, cols)
            board.paste(pimg, (gap + c_i * (panel_w + gap), legend.size[1] + gap + r_i * (panel_h + gap)))
        board.save(out / "boards" / f"{sid}.jpg", quality=92, subsampling=0)

        # Save dedicated 1:1 native highlight crop sheet
        hl = _build_highlight_sheet(srow, rgb_x, rgb_r42, sem_vis, klr_vis, prot_union, edit_union, compat_union, reps)
        hl.save(out / "highlights" / f"{sid}_highlight.jpg", quality=93, subsampling=0)
        print(f"[export] Rendered board + 1:1 highlight + native layers for {sid}", flush=True)


def _generate_figures(report_dir: Path, r10_cfg: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_slot = _read_csv(report_dir / "per-slot.csv")
    per_class = [r for r in _read_csv(report_dir / "per-class.csv") if r["class_name"] != "ALL_LIGHT_SOURCES"]
    perm = _read_csv(report_dir / "permission-summary.csv")
    sens = _read_csv(report_dir / "coverage-sensitivity.csv")

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: Light source distribution by SOLO class (instances & pixels)
    names = [r["class_name"] for r in per_class]
    n_inst = [int(r["n_instances_A"]) for r in per_class]
    px_k = [int(r["total_px"]) / 1000.0 for r in per_class]
    colors = [tuple(c / 255.0 for c in CLASS_COLORS[int(r["pred_id"])]) for r in per_class]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    y = np.arange(len(names))
    ax1.barh(y, n_inst, color=colors, edgecolor="#222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Detected Instances (Level A)")
    ax1.set_title("SOLO Instances by Class (D01–D10)")
    for i, v in enumerate(n_inst):
        ax1.text(v + max(n_inst + [1]) * 0.015, i, str(v), va="center", fontsize=9)

    ax2.barh(y, px_k, color=colors, edgecolor="#222")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in names])
    ax2.invert_yaxis()
    ax2.set_xlabel("Total Area (thousands of pixels)")
    ax2.set_title("SOLO Pixel Area by Class (D01–D10)")
    for i, v in enumerate(px_k):
        ax2.text(v + max(px_k + [0.1]) * 0.015, i, f"{v:.1f}k", va="center", fontsize=9)
    fig.suptitle("Round 10.0 — SOLO Detected Light Source Distribution Across 10 Locked Condition D Slots", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_light_distribution.png", dpi=170)
    plt.close(fig)

    # Figure 2: Stacked K / L / R coverage by SOLO class and by slot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    active_cls = [r for r in per_class if int(r["total_px"]) > 0]
    if active_cls:
        cnames = [r["class_name"] for r in active_cls]
        fk = np.array([float(r["pixel_f_K"]) * 100 for r in active_cls])
        fl = np.array([float(r["pixel_f_L"]) * 100 for r in active_cls])
        fr = np.array([float(r["pixel_f_R"]) * 100 for r in active_cls])
        yc = np.arange(len(cnames))
        ax1.barh(yc, fk, color="#dc3030", label="K (Hard Keep)")
        ax1.barh(yc, fl, left=fk, color="#f5b028", label="L (Light-only)")
        ax1.barh(yc, fr, left=fk + fl, color="#24bce0", label="R (Inpaint)")
        ax1.set_yticks(yc)
        ax1.set_yticklabels(cnames)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 100)
        ax1.set_xlabel("Pixel Share (%)")
        ax1.set_title("K / L / R Breakdown by SOLO Class")
        ax1.legend(loc="lower right", fontsize=8)

    snames = [f"{r['sample_id']} ({r['country'][:10]})" for r in per_slot]
    sfk = np.array([float(r["light_f_K"]) * 100 for r in per_slot])
    sfl = np.array([float(r["light_f_L"]) * 100 for r in per_slot])
    sfr = np.array([float(r["light_f_R"]) * 100 for r in per_slot])
    ys = np.arange(len(snames))
    ax2.barh(ys, sfk, color="#dc3030", label="K (Hard Keep)")
    ax2.barh(ys, sfl, left=sfk, color="#f5b028", label="L (Light-only)")
    ax2.barh(ys, sfr, left=sfk + sfl, color="#24bce0", label="R (Inpaint)")
    ax2.set_yticks(ys)
    ax2.set_yticklabels(snames)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Light-Source Pixel Share (%)")
    ax2.set_title("K / L / R Breakdown of SOLO Light Pixels by Slot")
    fig.suptitle("Round 10.0 — Geographic Permission Partition (K / L / R) of SOLO Light Sources", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_klr_coverage_stacked.png", dpi=170)
    plt.close(fig)

    # Figure 3: Feasibility funnel (A -> E) + diagnostic coverage sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    levels = [r for r in perm if r["level"] in {"A", "B", "C", "D", "E"}]
    lvl_labels = [f"Level {r['level']}" for r in levels]
    lvl_inst = [int(r["n_instances"]) for r in levels]
    lvl_slots = [int(r["n_slots_with_ge1"]) for r in levels]
    lvl_cols = ["#4f86f7", "#22d366", "#f5b028", "#dc3030", "#a855f7"]
    xl = np.arange(len(levels))
    bars = ax1.bar(xl, lvl_inst, color=lvl_cols, edgecolor="#222")
    ax1.set_xticks(xl)
    ax1.set_xticklabels(lvl_labels)
    ax1.set_ylabel("Number of Instances")
    ax1.set_title("Instance Survival Across Feasibility Levels A → E")
    for b, cnt, nsl in zip(bars, lvl_inst, lvl_slots, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, cnt + max(lvl_inst + [1]) * 0.02, f"{cnt}\n({nsl}/10 slots)", ha="center", va="bottom", fontsize=8.5)

    sens_all = [r for r in sens if r["scope"] == "ALL_LIGHT_SOURCES"]
    sens_win = [r for r in sens if r["scope"] == "window_building"]
    th_labels = [r["threshold"] for r in sens_all]
    xt = np.arange(len(th_labels))
    ax2.plot(xt, [float(r["frac_spatial_B_surviving"]) * 100 for r in sens_all], marker="o", linewidth=2, color="#22d366", label="All classes — Spatial B")
    ax2.plot(xt, [float(r["frac_compat_C_surviving"]) * 100 for r in sens_all], marker="s", linewidth=2, color="#f5b028", label="All classes — Compat C")
    if sens_win:
        ax2.plot(xt, [float(r["frac_compat_C_surviving"]) * 100 for r in sens_win], marker="^", linestyle="--", linewidth=2, color="#d97706", label="window_building — Compat C")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(th_labels)
    ax2.set_ylim(-2, 105)
    ax2.set_xlabel("Diagnostic Coverage Threshold")
    ax2.set_ylabel("Surviving Instances (% of Scope)")
    ax2.set_title("Diagnostic Coverage Sensitivity Curve")
    ax2.legend(fontsize=8.5)
    fig.suptitle("Round 10.0 — Feasibility Funnel (A–E) & Coverage Threshold Sensitivity", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_feasibility_funnel_and_sensitivity.png", dpi=170)
    plt.close(fig)

    # Figure 4: Slot x Light Class heatmap + Condition D gain=0.18 Light-only ceiling
    cls_names = [c["name"] for c in SOLO_CLASSES if c["is_light_source"]]
    mat = np.zeros((len(per_slot), len(cls_names)), dtype=np.int32)
    for ri, sr in enumerate(per_slot):
        for ci, cn in enumerate(cls_names):
            mat[ri, ci] = int(sr.get(f"count_{cn}", 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})
    im = ax1.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax1.set_xticks(np.arange(len(cls_names)))
    ax1.set_xticklabels(cls_names, rotation=35, ha="right", fontsize=8.5)
    ax1.set_yticks(np.arange(len(per_slot)))
    ax1.set_yticklabels([f"{r['sample_id']} ({r['country'][:11]})" for r in per_slot], fontsize=8.5)
    ax1.set_title("Slot × SOLO Class Instance Count Heatmap")
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = mat[ri, ci]
            if v > 0:
                ax1.text(ci, ri, str(v), ha="center", va="center", color="white" if v > mat.max() * 0.55 else "black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02, label="Instances")

    # Right panel: Condition D gain=0.18 + R4.2 [0.80, 1.20] ceiling curve
    x_lin = np.linspace(0.0, 1.0, 200)
    t_lin = 0.18 * x_lin
    r42_max = 1.20 * t_lin
    r42_min = 0.80 * t_lin
    ax2.plot(x_lin, x_lin, "--", color="#94a3b8", label="Original daytime X (lin)")
    ax2.plot(x_lin, t_lin, color="#3b82f6", linewidth=2, label="Exposure-only T = 0.18·X")
    ax2.fill_between(x_lin, r42_min, r42_max, color="#f59e0b", alpha=0.35, label="R4.2 Light-only range [0.8, 1.2]·T")
    ax2.plot(x_lin, r42_max, color="#d97706", linewidth=2, label="R4.2 max = 0.216·X")
    ax2.axhline(0.35, color="#dc2626", linestyle=":", linewidth=2, label="Diagnostic glowing window (Y=0.35)")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Original Daytime Linear Luminance Y_X")
    ax2.set_ylabel("Output Linear Luminance Y")
    ax2.set_title("Condition D Light-only Luminance Ceiling (gain=0.18)")
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_slot_class_heatmap.png", dpi=170)
    plt.close(fig)


def _generate_html(report_dir: Path, r10_cfg: dict[str, Any]) -> None:
    per_slot = _read_csv(report_dir / "per-slot.csv")
    per_class = _read_csv(report_dir / "per-class.csv")
    perm = _read_csv(report_dir / "permission-summary.csv")
    per_inst = _read_csv(report_dir / "per-instance.csv")
    vis_rev = _read_csv(report_dir / "visual-review.csv")

    payload = {
        "slots": per_slot,
        "classes": per_class,
        "permission_summary": perm,
        "instances": per_inst,
        "visual_review": vis_rev,
        "solo_palette": [
            {"pred_id": c["pred_id"], "name": c["name"], "rgb": list(c["color_rgb"])}
            for c in SOLO_CLASSES
            if c["is_light_source"]
        ],
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoCERA Phase 5 Round 10.0 — SOLO Light Source Feasibility Gallery</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --muted:#8b949e; --acc:#58a6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--tx); }}
  header {{ padding:16px 22px; border-bottom:1px solid var(--bd); background:#11161f; }}
  h1 {{ margin:0 0 6px; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .wrap {{ max-width:1660px; margin:0 auto; padding:16px 20px 40px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:8px 14px; background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:12px; }}
  .sw {{ display:inline-block; width:12px; height:12px; border-radius:2px; vertical-align:middle; margin-right:5px; border:1px solid #fff4; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }}
  .tab {{ padding:6px 11px; border:1px solid var(--bd); background:var(--card); color:var(--tx); border-radius:6px; cursor:pointer; font-size:13px; }}
  .tab.active {{ background:#1f6feb; border-color:#388bfd; font-weight:600; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:10px 14px; margin-bottom:12px; font-size:13px; }}
  .controls label {{ display:inline-flex; align-items:center; gap:5px; cursor:pointer; }}
  .stage-box {{ position:relative; border:1px solid var(--bd); border-radius:8px; background:#000; overflow:auto; max-height:760px; }}
  .stage {{ position:relative; width:100%; display:inline-block; line-height:0; cursor:zoom-in; }}
  .stage.zoom1to1 {{ width:1536px; height:662px; cursor:zoom-out; }}
  .stage img.base {{ width:100%; height:auto; display:block; }}
  .stage.zoom1to1 img.base {{ width:1536px; height:662px; }}
  .stage img.ov {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:14px; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:12px 14px; margin-top:14px; }}
  .card h2 {{ margin:0 0 8px; font-size:15px; }}
  .card img.full {{ width:100%; height:auto; border-radius:6px; border:1px solid var(--bd); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:5px 8px; border-bottom:1px solid var(--bd); text-align:left; }}
  th {{ background:#1b2230; position:sticky; top:0; }}
  .scroll-tbl {{ max-height:360px; overflow:auto; border:1px solid var(--bd); border-radius:6px; }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600; }}
  .b-yes {{ background:#144620; color:#56d364; }}
  .b-no {{ background:#3d1d20; color:#f85149; }}
  .warn {{ background:#2a2210; border:1px solid #9e6a03; color:#e3b341; padding:8px 12px; border-radius:6px; font-size:12px; margin-bottom:12px; }}
  @media (max-width:1000px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 — Round 10.0: SOLO Light Source Detection &amp; Geographic Permission Feasibility</h1>
  <div class="sub">10 Locked B3 Condition D Slots (D01–D10) · Official SOLO SegFormer MiT-B5 (iter_128000) · Zero New Diffusion / Relighting · Native 1536×662</div>
</header>
<div class="wrap">
  <div class="warn">
    <strong>Audit Scope:</strong> Feasibility &amp; diagnostic study only. R4.2 remains the official baseline. Any qualitative annotations shown below are <code>agent_qualitative_review_not_human_eval</code> and are NOT ground-truth precision/recall.
  </div>
  <div class="legend" id="legend"></div>
  <div class="tabs" id="slotTabs"></div>
  <div class="controls">
    <strong>Base:</strong>
    <label><input type="radio" name="baseLayer" value="orig.jpg" checked> Original X</label>
    <label><input type="radio" name="baseLayer" value="T.jpg"> Exposure T (0.18)</label>
    <label><input type="radio" name="baseLayer" value="r42.jpg"> R4.2 Final</label>
    <label><input type="radio" name="baseLayer" value="depth.jpg"> Depth</label>
    <span style="color:#444">|</span>
    <strong>Overlays:</strong>
    <label><input type="checkbox" class="ov-chk" value="solo_sem.png" checked> SOLO Semantic</label>
    <label><input type="checkbox" class="ov-chk" value="solo_inst.png"> SOLO Instances</label>
    <label><input type="checkbox" class="ov-chk" value="klr.png"> GeoCERA K/L/R</label>
    <label><input type="checkbox" class="ov-chk" value="protected.png"> Protected (M∩K)</label>
    <label><input type="checkbox" class="ov-chk" value="editable.png"> Editable (B)</label>
    <label><input type="checkbox" class="ov-chk" value="compatible.png"> Compatible (C)</label>
    <label><input type="checkbox" class="ov-chk" value="conf.png"> Confidence</label>
    <span style="color:#444">|</span>
    <label>Opacity <input type="range" id="ovAlpha" min="0.1" max="1" step="0.05" value="0.75"></label>
    <button type="button" id="btnZoom" class="tab">Toggle 1:1 Native Zoom (1536×662)</button>
  </div>
  <div class="stage-box">
    <div class="stage" id="stage" title="Click to toggle 1:1 native pixel zoom">
      <img class="base" id="baseImg" alt="Base layer">
    </div>
  </div>
  <div class="card" id="slotMetaCard"></div>
  <div class="grid2">
    <div class="card">
      <h2>12-Panel Diagnostic Board</h2>
      <a id="boardLink" target="_blank"><img id="boardImg" class="full" alt="12-panel board"></a>
    </div>
    <div class="card">
      <h2>Native 1:1 Representative Light Crops</h2>
      <a id="hlLink" target="_blank"><img id="hlImg" class="full" alt="1:1 crops"></a>
    </div>
  </div>
  <div class="card">
    <h2>Instances on Current Slot (<span id="instCount">0</span>)</h2>
    <div class="scroll-tbl"><table id="instTable"></table></div>
  </div>
  <div class="card">
    <h2>Feasibility Summary (Levels A–E Across All 10 Condition D Slots)</h2>
    <div class="scroll-tbl"><table id="permTable"></table></div>
  </div>
</div>
<script>
const DATA = {data_json};
let currentSlot = DATA.slots[0]?.sample_id || "D01";
let zoom1to1 = false;

const legendEl = document.getElementById("legend");
DATA.solo_palette.forEach(c => {{
  legendEl.innerHTML += `<span><i class="sw" style="background:rgb(${{c.rgb.join(',')}})"></i>${{c.pred_id}}:${{c.name}}</span>`;
}});
[
  ["K (Keep)", "220,48,48"], ["L (Light-only)", "245,176,40"], ["R (Inpaint)", "36,188,224"],
  ["Protected (M∩K)", "235,52,52"], ["Editable (B)", "34,211,102"], ["Compatible (C)", "255,215,0"]
].forEach(([lbl, rgb]) => {{
  legendEl.innerHTML += `<span><i class="sw" style="background:rgb(${{rgb}})"></i>${{lbl}}</span>`;
}});

function renderTabs() {{
  const el = document.getElementById("slotTabs");
  el.innerHTML = "";
  DATA.slots.forEach(s => {{
    const b = document.createElement("button");
    b.className = "tab" + (s.sample_id === currentSlot ? " active" : "");
    b.textContent = `${{s.sample_id}} ${{s.country}} (A=${{s.n_instances_A_detected}}, C=${{s.n_instances_C_semantically_compatible}})`;
    b.onclick = () => {{ currentSlot = s.sample_id; renderAll(); }};
    el.appendChild(b);
  }});
}}

function renderStage() {{
  const stage = document.getElementById("stage");
  stage.className = "stage" + (zoom1to1 ? " zoom1to1" : "");
  const baseVal = document.querySelector('input[name="baseLayer"]:checked').value;
  document.getElementById("baseImg").src = `layers/${{currentSlot}}/${{baseVal}}`;
  stage.querySelectorAll("img.ov").forEach(n => n.remove());
  const alpha = document.getElementById("ovAlpha").value;
  document.querySelectorAll(".ov-chk:checked").forEach(chk => {{
    const im = document.createElement("img");
    im.className = "ov";
    im.src = `layers/${{currentSlot}}/${{chk.value}}`;
    im.style.opacity = alpha;
    stage.appendChild(im);
  }});
}}

function renderSlotDetails() {{
  const s = DATA.slots.find(x => x.sample_id === currentSlot);
  const rev = DATA.visual_review.find(x => x.sample_id === currentSlot);
  document.getElementById("boardImg").src = `boards/${{currentSlot}}.jpg`;
  document.getElementById("boardLink").href = `boards/${{currentSlot}}.jpg`;
  document.getElementById("hlImg").src = `highlights/${{currentSlot}}_highlight.jpg`;
  document.getElementById("hlLink").href = `highlights/${{currentSlot}}_highlight.jpg`;

  let revHtml = rev
    ? `<p style="margin:6px 0 0;font-size:12.5px;color:#c9d1d9"><strong>Agent Visual Review (not human eval):</strong> [${{rev.overall_quality_tag || ''}}] ${{rev.notes || ''}} | <em>Failure modes:</em> ${{rev.failure_modes_observed || 'none'}}</p>`
    : "";
  document.getElementById("slotMetaCard").innerHTML = `
    <h2>${{s.sample_id}} — ${{s.country}} (${{s.group}}, slot ${{s.slot_id}})</h2>
    <div style="font-size:13px;color:#c9d1d9">
      Image K/L/R: <strong>${{(+s.image_K_frac*100).toFixed(1)}}% / ${{(+s.image_L_frac*100).toFixed(1)}}% / ${{(+s.image_R_frac*100).toFixed(1)}}%</strong> ·
      SOLO light px: <strong>${{s.light_total_px}}</strong> (${{(+s.light_image_frac*100).toFixed(2)}}% of image) ·
      Light K/L/R: <strong>${{(+s.light_f_K*100).toFixed(1)}}% / ${{(+s.light_f_L*100).toFixed(1)}}% / ${{(+s.light_f_R*100).toFixed(1)}}%</strong> ·
      Levels A/B/C/D/E: <strong>${{s.n_instances_A_detected}} / ${{s.n_instances_B_spatially_editable}} / ${{s.n_instances_C_semantically_compatible}} / ${{s.n_instances_D_r42_compatible}} / ${{s.n_instances_E_potential_experimental}}</strong>
    </div>${{revHtml}}`;

  const insts = DATA.instances.filter(r => r.sample_id === currentSlot);
  document.getElementById("instCount").textContent = insts.length;
  const cols = ["instance_id","class_name","area_px","f_K","f_L","f_R","coverage_edit","compat_px","edit_category","conf_mean","primary_semantic_parent","level_C_semantically_compatible","level_D_r42_compatible"];
  let htmlStr = "<thead><tr>" + cols.map(c => `<th>${{c}}</th>`).join("") + "</tr></thead><tbody>";
  insts.forEach(r => {{
    htmlStr += "<tr>" + cols.map(c => {{
      let v = r[c];
      if (["f_K","f_L","f_R","coverage_edit","conf_mean"].includes(c)) v = (+v).toFixed(3);
      if (c.startsWith("level_")) v = v === "True" ? '<span class="badge b-yes">YES</span>' : '<span class="badge b-no">NO</span>';
      return `<td>${{v}}</td>`;
    }}).join("") + "</tr>";
  }});
  htmlStr += "</tbody>";
  document.getElementById("instTable").innerHTML = htmlStr;
}}

function renderPermTable() {{
  const cols = ["level","description","n_slots_with_ge1","n_instances","frac_of_A_instances","usable_px","frac_of_A_px"];
  let h = "<thead><tr>" + cols.map(c => `<th>${{c}}</th>`).join("") + "</tr></thead><tbody>";
  DATA.permission_summary.forEach(r => {{
    h += "<tr>" + cols.map(c => {{
      let v = r[c];
      if (c.startsWith("frac_")) v = ((+v)*100).toFixed(1) + "%";
      return `<td>${{v}}</td>`;
    }}).join("") + "</tr>";
  }});
  h += "</tbody>";
  document.getElementById("permTable").innerHTML = h;
}}

function renderAll() {{ renderTabs(); renderStage(); renderSlotDetails(); }}

document.querySelectorAll('input[name="baseLayer"], .ov-chk, #ovAlpha').forEach(el => el.addEventListener("change", renderStage));
document.getElementById("ovAlpha").addEventListener("input", renderStage);
document.getElementById("btnZoom").onclick = () => {{ zoom1to1 = !zoom1to1; renderStage(); }};
document.getElementById("stage").onclick = () => {{ zoom1to1 = !zoom1to1; renderStage(); }};

renderPermTable();
renderAll();
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(doc, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    report_dir: Path = args.report_dir
    _generate_figures(report_dir, r10_cfg)
    _generate_html(report_dir, r10_cfg)
    print(f"[publish] Generated 4 figures and interactive index.html under {report_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 10.0 Gallery & Figure Publisher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r10-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r10-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "publish":
        cmd_publish(args)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
