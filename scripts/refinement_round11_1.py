"""CPU-only audit runner for Phase 5 Generation Refinement Round 11.1:
Stage 1 Segmentation Coverage, Failure Attribution & Counterfactual Recoverability Audit
on all 40 locked B3 slots (A01-D10).

Two deterministic subcommands:
  1. `extract` (UIT CPU, 0.0000 GPU-hours):
     - Reads locked Stage 0, Stage 1-2 shared caches, depth cache, and Round 11.0 CSVs (strictly read-only).
     - Verifies bit-exact parity of K, L, R, and K_hard_unsegmented vs Round 11.0 on 40/40 slots.
     - Runs E1 (pipeline & config audit), E2 (pixel coverage & 5-way disjoint failure attribution),
       E3 stratified spatial point sampling + 40 native 1:1 visual contact sheets,
       E4 (mask quality, fragmentation, hole taxonomy, diagnostic morphology closing),
       E5 (taxonomy & compound-label inventory + S1/S2 counterfactual rules),
       E7 (shadow-edge unsegmented attribution + Round 11.0 normal_cos_sim degeneracy proof).
     - Exports 11 per-slot visual overlay JPEGs (12th view `r42_F.jpg` reused from Round 11.0 in `finalize`).
  2. `finalize` (local CPU after direct 40/40 visual point annotation):
     - Validates all 480 point annotations (`e3-point-annotations.csv`), computes exact E3 Horvitz-Thompson
       stratified estimates + 10,000-resample source-cluster bootstrap CIs + within-slot SE + LOSO.
     - Computes exact zero-double-counting E6 counterfactual recoverability scenarios S0-S5.
     - Builds E7 cross-round failure attribution matrix across Round 6/6.1, 8/8.1, 9/9.1, 10.0/10.1, 11.0.
     - Copies `r42_F.jpg` from Round 11.0 into `viz/{sid}/` and invokes `refinement_round11_1_gallery.py`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from geocera.config import load_config
from geocera.evidence.regions import EDITABLE, LIGHT, ROADS, SKY
from geocera.experimental.round11_0 import (
    E1_CAUSE_ORDER,
    compute_ccr_and_edge_cues,
    detect_paired_lit_shade_surfaces,
    geo_feather_radius,
    source_level_summary,
)
from geocera.experimental.round11_1 import (
    E2_UNSEG_CAUSE_ORDER,
    E3_CATEGORIES,
    R11_1_ALGORITHM_VERSION,
    analyze_slot_coverage_and_failures,
    audit_depth_normal_scale_degeneracy,
    audit_mask_quality_and_holes,
    classify_stage1_phrase,
    compute_recoverability_scenarios,
    estimate_e3_horvitz_thompson,
    load_round11_1_config,
    sample_unsegmented_stratified_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.models.depth import normalize_depth
from geocera.shared import blob_for, decode_masks


# ---------------------------------------------------------------------------
# Helpers & CSV I/O
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _flt(v: Any) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def _save_jpg(path: Path, rgb_u8: np.ndarray, quality: int = 82) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(path, format="JPEG", quality=quality, subsampling=0)


def _blend_mask(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = base.astype(np.float32)
    m = np.asarray(mask, dtype=bool)
    if m.any():
        col = np.array(color, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * col
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _contour(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    return binary_dilation(m, iterations=1) & (~m)


def _software_versions() -> dict[str, str]:
    import scipy
    out = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    try:
        import PIL
        out["pillow"] = PIL.__version__
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Visualization Renderers (11 Native-Resolution Views + E3 Contact Sheet)
# ---------------------------------------------------------------------------

SEM_PALETTE: dict[str, tuple[int, int, int]] = {
    "sky": (70, 165, 255),
    "cloud": (140, 210, 255),
    "road": (60, 200, 110),
    "sidewalk": (145, 225, 115),
    "building": (245, 155, 55),
    "house": (235, 115, 45),
    "storefront": (255, 195, 65),
    "tree": (45, 165, 75),
    "vegetation": (95, 190, 95),
    "mountain": (160, 90, 220),
    "soil": (190, 130, 195),
    "car": (245, 75, 155),
    "bus": (230, 50, 140),
    "truck": (215, 40, 125),
    "motorcycle": (255, 115, 180),
    "pedestrian": (255, 165, 210),
}


def _render_gdino_boxes(rgb_x: np.ndarray, s1_rows: list[dict[str, Any]]) -> np.ndarray:
    im = Image.fromarray(rgb_x.copy(), mode="RGB")
    draw = ImageDraw.Draw(im)
    tier_col = {
        "T1": (245, 55, 55),
        "T2": (60, 225, 125),
        "T3": (75, 175, 255),
        "scene": (235, 215, 75),
    }
    for row in s1_rows:
        tier = str(row["tier"])
        lbl = str(row["semantic_label"])
        sc = float(row["detector_score"])
        x0, y0, x1, y1 = [int(round(float(v))) for v in row["box_xyxy"]]
        col = (255, 130, 40) if lbl.startswith("unknown:") else tier_col.get(tier, (220, 220, 220))
        width = 2 if tier != "scene" else 1
        draw.rectangle([x0, y0, x1, y1], outline=col, width=width)
        tag = f"{tier}:{lbl} {sc:.2f}"
        ty = max(2, y0 - 13) if y0 > 15 else min(im.height - 14, y0 + 2)
        tw = min(im.width - x0 - 2, max(48, len(tag) * 6 + 6))
        draw.rectangle([x0, ty, x0 + tw, ty + 13], fill=(15, 18, 24))
        draw.text((x0 + 3, ty + 1), tag, fill=col)
    return np.asarray(im, dtype=np.uint8)


def _render_sam2_instances(rgb_x: np.ndarray, s1_rows: list[dict[str, Any]], s1_masks: np.ndarray) -> np.ndarray:
    canvas = (rgb_x.astype(np.float32) * 0.48).astype(np.float32)
    h, w = rgb_x.shape[:2]
    rng = np.random.default_rng(1337)
    colors = rng.integers(75, 250, size=(max(len(s1_rows), 1), 3))
    for i, row in enumerate(s1_rows):
        if row["tier"] == "scene":
            continue
        m = np.asarray(s1_masks[i], dtype=bool)
        if not m.any():
            continue
        c = colors[i].astype(np.float32)
        canvas[m] = 0.45 * canvas[m] + 0.55 * c
        b = _contour(m)
        canvas[b] = np.minimum(c + 40.0, 255.0)
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def _render_semantic_map(
    rgb_x: np.ndarray, s1_rows: list[dict[str, Any]], s1_masks: np.ndarray, ui_mask: np.ndarray
) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.42).astype(np.float32)
    # Paint T3 -> T2 -> unknown -> T1 -> UI so higher-priority semantics stay legible
    order = {"T3": 0, "T2": 1, "T1": 2}
    idxs = [i for i, r in enumerate(s1_rows) if r["tier"] != "scene"]
    idxs.sort(key=lambda i: (order.get(str(s1_rows[i]["tier"]), 0), str(s1_rows[i]["semantic_label"]).startswith("unknown:")))
    for i in idxs:
        row = s1_rows[i]
        m = np.asarray(s1_masks[i], dtype=bool)
        if not m.any():
            continue
        lbl = str(row["semantic_label"])
        if row["tier"] == "T1":
            col = (230, 45, 45)
        elif lbl.startswith("unknown:"):
            col = (255, 195, 40)
        else:
            col = SEM_PALETTE.get(lbl, (175, 175, 175))
        c = np.array(col, dtype=np.float32)
        out[m] = 0.35 * out[m] + 0.65 * c
    out[ui_mask] = 0.35 * out[ui_mask] + 0.65 * np.array([110, 115, 125], dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_t1_protected(
    rgb_x: np.ndarray,
    ui_mask: np.ndarray,
    t1_raw: np.ndarray,
    t1_dil_only: np.ndarray,
    pv_mask: np.ndarray,
) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.52).astype(np.float32)
    for m, col, a in [
        (ui_mask, (125, 130, 140), 0.72),
        (pv_mask, (245, 145, 45), 0.70),
        (t1_dil_only, (255, 225, 65), 0.78),
        (t1_raw, (235, 40, 40), 0.80),
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_klr_map(rgb_x: np.ndarray, e1: dict[str, Any], caps: np.ndarray) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.45).astype(np.float32)
    dm = e1["disjoint_masks"]
    layers = [
        (caps == INPAINT, (46, 204, 113), 0.58),
        (caps == CAP_LIGHT, (52, 152, 219), 0.58),
        (e1["k_xai"], (243, 156, 18), 0.66),
        (e1["k_semantic"], (155, 89, 182), 0.66),
        (dm["K_hard_unsegmented"], (235, 70, 95), 0.68),
        (dm["K_hard_unknown_empty"], (255, 210, 50), 0.72),
        (dm["K_hard_person_vehicle"], (230, 126, 34), 0.74),
        (dm["K_hard_t1"], (192, 57, 43), 0.78),
        (dm["K_hard_ui"], (110, 118, 128), 0.76),
    ]
    for m, col, a in layers:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_unseg_overlay(rgb_x: np.ndarray, unseg: np.ndarray, ui_mask: np.ndarray) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.58).astype(np.float32)
    if unseg.any():
        out[unseg] = 0.42 * out[unseg] + 0.58 * np.array([255, 55, 130], dtype=np.float32)
        c = _contour(unseg)
        out[c] = np.array([255, 240, 90], dtype=np.float32)
    if ui_mask.any():
        out[ui_mask] = 0.35 * out[ui_mask] + 0.65 * np.array([80, 85, 95], dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_failure_attr(rgb_x: np.ndarray, attr_map: np.ndarray) -> np.ndarray:
    # 0=R, 1=L, 2=K_safety, 3=K_taxonomy, 4=Unseg_hole, 5=Unseg_in_edit_box, 6=Unseg_in_other_box, 7=Unseg_no_box
    palette = {
        0: (46, 204, 113, 0.38),
        1: (52, 152, 219, 0.38),
        2: (100, 108, 122, 0.58),
        3: (255, 210, 45, 0.78),
        4: (0, 235, 245, 0.84),
        5: (255, 125, 35, 0.76),
        6: (195, 75, 235, 0.74),
        7: (235, 45, 85, 0.68),
    }
    out = (rgb_x.astype(np.float32) * 0.50).astype(np.float32)
    for code, (r, g, b, a) in palette.items():
        m = attr_map == code
        if m.any():
            c = np.array([r, g, b], dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_holes_map(rgb_x: np.ndarray, hole_overlay: np.ndarray) -> np.ndarray:
    # 1=protected_object (red), 2=other_semantic (purple), 3=suspected_sam2_miss (cyan), 4=uncertain (yellow)
    out = (rgb_x.astype(np.float32) * 0.56).astype(np.float32)
    for code, col in [
        (1, (240, 50, 50)),
        (2, (185, 85, 240)),
        (3, (0, 240, 255)),
        (4, (255, 220, 45)),
    ]:
        m = hole_overlay == code
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = 0.22 * out[m] + 0.78 * c
            # Dilate slightly for thin hole visibility at full-frame scale
            ring = _contour(m)
            out[ring] = c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_recoverability_map(
    rgb_x: np.ndarray,
    caps: np.ndarray,
    s1_mask: np.ndarray,
    s2_mask: np.ndarray,
    s3_mask: np.ndarray,
    unseg_rem: np.ndarray,
) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.48).astype(np.float32)
    for m, col, a in [
        ((caps == CAP_LIGHT) | (caps == INPAINT), (60, 180, 120), 0.36),
        (unseg_rem, (255, 145, 70), 0.48),       # Pending E3/S4 estimation
        (s2_mask | s1_mask, (255, 225, 45), 0.78),  # Verified S1/S2 taxonomy
        (s3_mask, (0, 245, 255), 0.85),             # Verified S3 SAM2 miss holes
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_shadow_edges(rgb_x: np.ndarray, cues: dict[str, np.ndarray], unseg: np.ndarray) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.56).astype(np.float32)
    if unseg.any():
        out[unseg] = 0.76 * out[unseg] + 0.24 * np.array([255, 90, 140], dtype=np.float32)
    for key, col in [
        ("material_edge", (240, 60, 60)),
        ("shadow_edge_achromatic", (255, 225, 40)),
        ("shadow_edge_chromatic", (0, 235, 255)),
    ]:
        m = cues[key]
        if m.any():
            out[m] = np.array(col, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_native_1to1_crop(
    rgb_x: np.ndarray,
    failure_img: np.ndarray,
    holes_img: np.ndarray,
    s3_mask: np.ndarray,
    unseg: np.ndarray,
    hole_overlay: np.ndarray,
    crop_sz: int = 384,
) -> tuple[np.ndarray, dict[str, int]]:
    """Create a 3-panel native 1:1 strip (Original X | Failure Attribution | Holes) centered on the most informative artifact."""
    h, w = rgb_x.shape[:2]
    # Pick focus center: prioritize verified SAM2 miss holes -> uncertain holes -> largest unsegmented CC
    target = s3_mask if s3_mask.any() else ((hole_overlay > 0) if (hole_overlay > 0).any() else unseg)
    if target.any():
        ys, xs = np.nonzero(target)
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = h // 2, w // 2
    y0 = max(0, min(h - crop_sz, cy - crop_sz // 2))
    x0 = max(0, min(w - crop_sz, cx - crop_sz // 2))
    y1, x1 = y0 + crop_sz, x0 + crop_sz

    panels = [
        ("Native 1:1 Original X", rgb_x[y0:y1, x0:x1]),
        ("Native 1:1 Failure Attribution", failure_img[y0:y1, x0:x1]),
        ("Native 1:1 Internal Holes", holes_img[y0:y1, x0:x1]),
    ]
    strip = Image.new("RGB", (crop_sz * 3 + 12, crop_sz + 26), (18, 22, 30))
    draw = ImageDraw.Draw(strip)
    for idx, (title, arr) in enumerate(panels):
        px = idx * (crop_sz + 6)
        draw.rectangle([px, 0, px + crop_sz, 24], fill=(24, 30, 42))
        draw.text((px + 8, 6), f"{title} [{x0}:{x1}, {y0}:{y1}]", fill=(235, 240, 250))
        strip.paste(Image.fromarray(arr, mode="RGB"), (px, 26))
    return np.asarray(strip, dtype=np.uint8), {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def _render_e3_contact_sheet(
    sid: str,
    country: str,
    cond: str,
    rgb_x: np.ndarray,
    unseg: np.ndarray,
    points: list[dict[str, Any]],
    e3_cfg: dict[str, Any],
) -> np.ndarray:
    """Render high-clarity E3 visual inspection sheet:
      - Top row: Clean Original X (768x331) + Unsegmented Overlay (768x331) with numbered point circles.
      - Bottom 2x6 grid: 12 native 1:1 192x192 crops with open-center crosshair (never occludes target pixel!).
    """
    h, w = rgb_x.shape[:2]
    crop_sz = int(e3_cfg["crop_size_px"])  # 192
    r_open = int(e3_cfg["crosshair_open_radius_px"])  # 4
    top_w, top_h = 768, int(round(h * (768.0 / w)))  # 768 x 331
    scale_x = top_w / float(w)
    scale_y = top_h / float(h)

    unseg_vis = _blend_mask(rgb_x, unseg, (255, 55, 130), 0.34)
    im_left = Image.fromarray(rgb_x, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)
    im_right = Image.fromarray(unseg_vis, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)

    for im_panel in (im_left, im_right):
        d = ImageDraw.Draw(im_panel)
        for pt in points:
            px = int(round(pt["x"] * scale_x))
            py = int(round(pt["y"] * scale_y))
            col = (255, 235, 45) if pt["stratum"] == "large" else (0, 245, 255)
            d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(0, 0, 0), width=3)
            d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=col, width=2)
            lbl = str(pt["point_index"])
            tx = min(top_w - 18, px + 8)
            ty = max(2, py - 10)
            d.rectangle([tx - 1, ty - 1, tx + 15, ty + 11], fill=(12, 14, 20))
            d.text((tx + 1, ty), lbl, fill=col)

    tile_w, tile_h = 256, crop_sz + 32
    sheet_w = max(top_w * 2, tile_w * 6)  # 1536
    sheet_h = 26 + top_h + 2 * tile_h + 8
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 20, 28))
    ds = ImageDraw.Draw(sheet)
    ds.rectangle([0, 0, sheet_w, 26], fill=(24, 30, 44))
    unseg_pct = 100.0 * float(unseg.sum()) / float(max(h * w, 1))
    ds.text(
        (10, 6),
        f"{sid} ({country} | Cond {cond}) — E3 Stratified Unsegmented Points (Yellow=Large>=2000px, Cyan=Small<2000px) | Unseg={unseg.sum():,}px ({unseg_pct:.1f}% full)",
        fill=(245, 245, 250),
    )
    sheet.paste(im_left, (0, 26))
    sheet.paste(im_right, (top_w, 26))

    # Draw 12 native 1:1 192x192 crops
    half = crop_sz // 2
    for idx, pt in enumerate(points[:12]):
        row_i = idx // 6
        col_i = idx % 6
        ox = col_i * tile_w
        oy = 26 + top_h + 4 + row_i * tile_h

        x, y = int(pt["x"]), int(pt["y"])
        # Extract crop with exact padding if near image border so target pixel stays dead-center!
        patch = np.full((crop_sz, crop_sz, 3), 24, dtype=np.uint8)
        sx0, sy0 = x - half, y - half
        sx1, sy1 = sx0 + crop_sz, sy0 + crop_sz
        dx0, dy0 = max(0, -sx0), max(0, -sy0)
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(w, sx1), min(h, sy1)
        patch[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = rgb_x[iy0:iy1, ix0:ix1]

        crop_im = Image.fromarray(patch, mode="RGB")
        dc = ImageDraw.Draw(crop_im)
        cx, cy = half, half
        col = (255, 235, 45) if pt["stratum"] == "large" else (0, 245, 255)
        # Open-center crosshair (black halo + colored arm, leaves exact center pixel untouched!)
        for arm_col, aw in [((0, 0, 0), 3), (col, 1)]:
            dc.line([(cx - 18, cy), (cx - r_open - 1, cy)], fill=arm_col, width=aw)
            dc.line([(cx + r_open + 1, cy), (cx + 18, cy)], fill=arm_col, width=aw)
            dc.line([(cx, cy - 18), (cx, cy - r_open - 1)], fill=arm_col, width=aw)
            dc.line([(cx, cy + r_open + 1), (cx, cy + 18)], fill=arm_col, width=aw)
        dc.ellipse([cx - r_open, cy - r_open, cx + r_open, cy + r_open], outline=(0, 0, 0), width=2)
        dc.ellipse([cx - r_open, cy - r_open, cx + r_open, cy + r_open], outline=col, width=1)

        ds.rectangle([ox + 2, oy, ox + tile_w - 2, oy + 26], fill=(26, 32, 46))
        st_tag = "L" if pt["stratum"] == "large" else "S"
        ds.text(
            (ox + 6, oy + 5),
            f"#{pt['point_index']} [{st_tag}] ({x},{y}) CC={pt['component_area_px']:,}px",
            fill=col,
        )
        sheet.paste(crop_im, (ox + (tile_w - crop_sz) // 2, oy + 28))

    return np.asarray(sheet, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Subcommand 1: EXTRACT (UIT CPU, 0.0000 GPU-hours)
# ---------------------------------------------------------------------------


def run_extract(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    base_cfg = load_config(args.config).scientific
    r11_1_cfg = load_round11_1_config(args.r11_1_config)
    r11_0_cfg = load_round11_1_config(args.r11_0_config)
    tax_cfg = r11_1_cfg["e5_taxonomy"]
    e3_cfg = r11_1_cfg["e3_unsegmented_sampling"]
    e4_cfg = r11_1_cfg["e4_mask_quality"]

    samples = [json.loads(line) for line in args.sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples.sort(key=lambda r: str(r["sample_id"]))
    assert len(samples) == 40, f"Expected 40 locked B3 slots, got {len(samples)}"

    # Load Round 11.0 baselines for bit-exact parity verification & E7 audit
    r11_0_e1 = {r["sample_id"]: r for r in _read_csv(args.r11_0_e1_csv)}
    r11_0_e4_surf = _read_csv(args.r11_0_e4_surfaces_csv)
    assert len(r11_0_e1) == 40, f"Expected 40 rows in Round 11.0 e1-per-slot.csv, got {len(r11_0_e1)}"

    model_lock = json.loads(args.model_lock.read_text(encoding="utf-8"))
    ns = SimpleNamespace(
        config=args.config,
        stage0=args.stage0,
        dataset=args.dataset,
        shared_manifest=args.shared_manifest,
        shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    labels_sorted = sorted(data.inputs.labels, key=lambda r: int(r["class_id"]))
    country_labels = [str(row["prompt_country"]) for row in labels_sorted]
    shared_meta = json.loads((args.shared_manifest.parent / "manifest.meta.json").read_text(encoding="utf-8")) \
        if (args.shared_manifest.parent / "manifest.meta.json").is_file() else {}

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    e3_dir = out_dir / "e3_points"
    viz_dir.mkdir(parents=True, exist_ok=True)
    e3_dir.mkdir(parents=True, exist_ok=True)

    # Accumulators
    e1_funnel_rows: list[dict[str, Any]] = []
    e2_slot_rows: list[dict[str, Any]] = []
    e3_comp_rows: list[dict[str, Any]] = []
    e3_point_rows: list[dict[str, Any]] = []
    e4_mask_rows: list[dict[str, Any]] = []
    e4_hole_rows: list[dict[str, Any]] = []
    e4_slot_rows: list[dict[str, Any]] = []
    e5_phrase_agg: dict[tuple[str, str], dict[str, Any]] = {}
    e5_slot_rows: list[dict[str, Any]] = []
    e7_shadow_rows: list[dict[str, Any]] = []
    e7_normal_rows: list[dict[str, Any]] = []

    slot_meta: dict[str, dict[str, Any]] = {}
    parity_checks = {"checked": 0, "k_exact": 0, "l_exact": 0, "r_exact": 0, "unseg_exact": 0}
    total_s1_dets = 0
    total_marking_trimmed = 0
    total_unknown_road_untrimmed = 0

    for srow in samples:
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        cond = str(srow["executed_condition"])
        group = str(srow["group"])
        slot_id = str(srow["slot_id"])

        rgb_x, s2_rows, s2_masks, prot_union, ui_mask = data.source(src_id)
        h, w = rgb_x.shape[:2]

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])

        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        target_country = country_labels[int(score_meta["class_id"])]

        depth_raw = data.depth(src_id)
        depth_norm, _, _ = normalize_depth(depth_raw, base_cfg["metrics"]["depth_percentiles"])
        caps = permissions(s2_rows, s2_masks, prot_union, "B3", cond)

        # ---- E2: Bit-exact K/L/R & Unsegmented Failure Attribution ----
        e2 = analyze_slot_coverage_and_failures(
            caps, ui_mask, prot_seg, s1_rows, s1_masks, s2_rows, s2_masks, cond, tax_cfg, method="B3"
        )
        assert e2["reconstructs_unseg_bit_exact"], f"Unsegmented disjoint check failed on {sid}"
        e1 = e2["e1"]

        # Verify BIT-EXACT parity against Round 11.0!
        ref11 = r11_0_e1[sid]
        parity_checks["checked"] += 1
        k_ok = int(e1["k_px"]) == int(ref11["K_px"])
        l_ok = int(e1["l_px"]) == int(ref11["L_px"])
        r_ok = int(e1["r_px"]) == int(ref11["R_px"])
        u_ok = int(e2["unseg_px"]) == int(ref11["K_hard_unsegmented_px"])
        if not (k_ok and l_ok and r_ok and u_ok):
            raise RuntimeError(
                f"Parity mismatch vs Round 11.0 on {sid}: "
                f"K={e1['k_px']}/{ref11['K_px']} L={e1['l_px']}/{ref11['L_px']} "
                f"R={e1['r_px']}/{ref11['R_px']} Unseg={e2['unseg_px']}/{ref11['K_hard_unsegmented_px']}"
            )
        parity_checks["k_exact"] += 1
        parity_checks["l_exact"] += 1
        parity_checks["r_exact"] += 1
        parity_checks["unseg_exact"] += 1

        # ---- E4: Mask Quality, Fragmentation, Hole Taxonomy & Morphology Sensitivity ----
        e4 = audit_mask_quality_and_holes(
            s1_rows, s1_masks, s2_rows, s2_masks, ui_mask, prot_seg, caps, cond,
            base_cfg["segmentation"], e4_cfg, method="B3"
        )

        # Make S3 verified SAM2 miss holes strictly disjoint from S1, S2, K_semantic, K_absolute
        excl_s3 = e2["s1_recov_mask"] | e2["s2_recov_mask"] | e1["k_semantic"] | e2["k_absolute_known"]
        s3_l_clean = e4["verified_miss_holes_light_mask"] & (~excl_s3)
        s3_r_clean = e4["verified_miss_holes_road_mask"] & (~excl_s3) & (~s3_l_clean)
        s3_s_clean = e4["verified_miss_holes_sky_mask"] & (~excl_s3) & (~s3_l_clean) & (~s3_r_clean)
        s3_all_clean = s3_l_clean | s3_r_clean | s3_s_clean
        s3_in_unseg = s3_all_clean & e2["unseg_mask"]

        # ---- E1: Per-slot Stage 1/2 Coverage Funnel ----
        tier_cnt = Counter(str(r["tier"]) for r in s1_rows)
        n_t123 = sum(1 for r in s1_rows if r["tier"] != "scene")
        n_unknown_t123 = sum(1 for r in s1_rows if r["tier"] != "scene" and str(r["semantic_label"]).startswith("unknown:"))
        n_empty = sum(1 for r in s1_rows if int(r["mask_pixels"]) == 0)
        mrev_list = list(seg_meta.get("marking_review") or [])
        trimmed_ids = {str(m["region_id"]) for m in mrev_list if m.get("decision") == "road_surface_trimmed"}
        n_mark_trim = len(trimmed_ids)
        n_unk_road_untrim = sum(
            1 for r in s1_rows
            if r["tier"] == "T1" and r["semantic_label"] == "unknown:road"
            and str(r["region_id"]) not in trimmed_ids
        )
        total_s1_dets += len(s1_rows)
        total_marking_trimmed += n_mark_trim
        total_unknown_road_untrimmed += n_unk_road_untrim

        n_s2_tot = len(s2_rows)
        n_s2_small = sum(1 for r2 in s2_rows if bool(r2.get("too_small")))
        n_s2_insuff = sum(1 for r2 in s2_rows if not bool(r2.get("too_small")) and r2["B3"]["u"] is None)
        n_s2_keep = sum(1 for r2 in s2_rows if r2["permissions"][cond]["B3"] == "keep")
        n_s2_light = sum(1 for r2 in s2_rows if r2["permissions"][cond]["B3"] == "light_only")
        n_s2_inpaint = sum(1 for r2 in s2_rows if r2["permissions"][cond]["B3"] == "inpaint")

        e1_funnel_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "raw_gdino_pre_threshold_boxes": "NA",
            "accepted_boxes_total": len(s1_rows),
            "accepted_T1": tier_cnt["T1"], "accepted_T2": tier_cnt["T2"],
            "accepted_T3": tier_cnt["T3"], "accepted_scene": tier_cnt["scene"],
            "accepted_non_scene_total": n_t123,
            "unknown_non_scene_count": n_unknown_t123,
            "sam2_nonempty_masks": len(s1_rows) - n_empty,
            "sam2_empty_masks": n_empty,
            "marking_road_surface_trimmed": n_mark_trim,
            "t1_unknown_road_untrimmed": n_unk_road_untrim,
            "stage2_regions_total": n_s2_tot,
            "stage2_too_small_regions": n_s2_small,
            "stage2_insufficient_controls": n_s2_insuff,
            "stage2_final_keep_regions": n_s2_keep,
            "stage2_final_light_regions": n_s2_light,
            "stage2_final_inpaint_regions": n_s2_inpaint,
        })

        # ---- E2 Row (unified Non-UI denominator A_nonUI = H*W - |UI|) ----
        tot_px = float(h * w)
        nui_px = float(e2["non_ui_px"])
        ui_px = int(ui_mask.sum())
        k_full_px = int(e1["k_px"])
        k_nui_px = k_full_px - ui_px
        k_hard_nui_px = int(e1["k_hard_px"]) - ui_px
        unseg_px = int(e2["unseg_px"])
        assert k_nui_px + int(e1["l_px"]) + int(e1["r_px"]) == int(nui_px), "Non-UI partition mismatch!"

        e2_row: dict[str, Any] = {
            "sample_id": sid, "slot_id": slot_id, "source_id": src_id,
            "condition": cond, "group": group, "country": target_country,
            "total_px": int(tot_px), "ui_px": ui_px, "non_ui_px": int(nui_px),
            "K_full_px": k_full_px, "K_full_frac": k_full_px / tot_px,
            "K_non_ui_px": k_nui_px, "K_non_ui_frac": k_nui_px / nui_px,
            "L_px": int(e1["l_px"]), "L_frac_non_ui": float(e1["l_px"]) / nui_px,
            "R_px": int(e1["r_px"]), "R_frac_non_ui": float(e1["r_px"]) / nui_px,
            "K_hard_non_ui_px": k_hard_nui_px, "K_hard_non_ui_frac": k_hard_nui_px / nui_px,
            "K_hard_t1_px": int(e1["cause_pixels"]["K_hard_t1"]),
            "K_hard_t1_frac_non_ui": float(e1["cause_pixels"]["K_hard_t1"]) / nui_px,
            "t1_raw_px": e2["t1_raw_px"], "t1_raw_frac_non_ui": e2["t1_raw_px"] / nui_px,
            "t1_dilation_only_px": e2["t1_dilation_only_px"],
            "t1_dilation_only_frac_non_ui": e2["t1_dilation_only_px"] / nui_px,
            "t1_unknown_road_raw_px": e2["t1_unknown_road_raw_px"],
            "K_hard_person_vehicle_px": int(e1["cause_pixels"]["K_hard_person_vehicle"]),
            "K_hard_person_vehicle_frac_non_ui": float(e1["cause_pixels"]["K_hard_person_vehicle"]) / nui_px,
            "K_hard_unknown_empty_px": int(e1["cause_pixels"]["K_hard_unknown_empty"]),
            "K_hard_unknown_empty_frac_non_ui": float(e1["cause_pixels"]["K_hard_unknown_empty"]) / nui_px,
            "K_hard_missing_evidence_px": int(e1["cause_pixels"]["K_hard_missing_evidence"]),
            "K_semantic_px": int(e1["k_semantic_px"]),
            "K_semantic_frac_non_ui": float(e1["k_semantic_px"]) / nui_px,
            "K_xai_px": int(e1["k_xai_px"]),
            "K_xai_frac_non_ui": float(e1["k_xai_px"]) / nui_px,
            "K_xai_candidate_px": int(e1["k_candidate_px"]),
            "K_xai_candidate_frac_non_ui": float(e1["k_candidate_px"]) / nui_px,
            "K_xai_sky_px": int(e1["cause_pixels"]["K_xai_sky"]),
            "K_xai_sky_frac_non_ui": float(e1["cause_pixels"]["K_xai_sky"]) / nui_px,
            "unseg_px": unseg_px,
            "unseg_frac_full": unseg_px / tot_px,
            "unseg_frac_non_ui": unseg_px / nui_px,
            "unseg_frac_K_non_ui": unseg_px / max(float(k_nui_px), 1.0),
            "s2_too_small_px": e2["s2_too_small_px"],
            "s2_too_small_in_k_px": e2["s2_too_small_in_k_px"],
            "s1_recov_px": int(e2["s1_recov_mask"].sum()),
            "s2_recov_px": int(e2["s2_recov_mask"].sum()),
            "s2_recov_light_px": int(e2["s2_recov_light_mask"].sum()),
            "s2_recov_road_px": int(e2["s2_recov_road_mask"].sum()),
            "s2_recov_sky_px": int(e2["s2_recov_sky_mask"].sum()),
            "s3_hole_total_px": int(s3_all_clean.sum()),
            "s3_hole_light_px": int(s3_l_clean.sum()),
            "s3_hole_road_px": int(s3_r_clean.sum()),
            "s3_hole_sky_px": int(s3_s_clean.sum()),
            "s3_hole_in_unseg_px": int(s3_in_unseg.sum()),
            "reconstructs_unseg_bit_exact": e2["reconstructs_unseg_bit_exact"],
        }
        for cname in E2_UNSEG_CAUSE_ORDER:
            cpx = int(e2["unseg_disjoint_px"][cname])
            e2_row[f"{cname}_px"] = cpx
            e2_row[f"{cname}_frac_non_ui"] = cpx / nui_px
            e2_row[f"{cname}_frac_unseg"] = cpx / max(float(unseg_px), 1.0)
        for rname, rpx in e2["raw_unseg_px"].items():
            e2_row[f"{rname}_px"] = int(rpx)
            e2_row[f"{rname}_frac_unseg"] = float(rpx) / max(float(unseg_px), 1.0)
        e2_slot_rows.append(e2_row)

        # ---- E3: Stratified Spatial Point Sampling + Contact Sheet ----
        samp = sample_unsegmented_stratified_points(
            e2["unseg_mask"], sid, src_id, e3_cfg, root_seed=int(r11_1_cfg["root_seed"])
        )
        for comp in samp["components"]:
            e3_comp_rows.append({"condition": cond, "group": group, "country": target_country, **comp})
        for pt in samp["points"]:
            e3_point_rows.append({
                "condition": cond, "group": group, "country": target_country,
                "unseg_px": samp["unseg_px"], "large_px": samp["large_px"], "small_px": samp["small_px"],
                "n_large_cc": samp["n_large_cc"], "n_small_cc": samp["n_small_cc"],
                **pt,
            })
        sheet = _render_e3_contact_sheet(sid, target_country, cond, rgb_x, e2["unseg_mask"], samp["points"], e3_cfg)
        _save_jpg(e3_dir / f"{sid}_points.jpg", sheet, quality=86)

        # ---- E4: Per-mask, Per-hole & Per-slot Summary ----
        for mr in e4["mask_records"]:
            e4_mask_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": target_country, **mr})
        for hr in e4["hole_records"]:
            e4_hole_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": target_country, **hr})

        h_by_cat_cnt = Counter(hr["hole_category"] for hr in e4["hole_records"])
        h_by_cat_px: dict[str, int] = defaultdict(int)
        for hr in e4["hole_records"]:
            h_by_cat_px[hr["hole_category"]] += int(hr["hole_px"])
        abn_masks = [mr for mr in e4["mask_records"] if mr["is_abnormal_fragmentation"]]
        e4_slot_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "is_focus_slot": sid in set(r11_1_cfg["e4_focus_slots"]),
            "r_geo_px": e4["r_geo_px"],
            "n_non_scene_masks": len(e4["mask_records"]),
            "n_abnormal_frag_masks": len(abn_masks),
            "total_editable_holes_count": len(e4["hole_records"]),
            "total_editable_holes_px": sum(h_by_cat_px.values()),
            "hole_protected_count": h_by_cat_cnt["hole_protected_object"],
            "hole_protected_px": h_by_cat_px["hole_protected_object"],
            "hole_other_sem_count": h_by_cat_cnt["hole_other_semantic_occluder"],
            "hole_other_sem_px": h_by_cat_px["hole_other_semantic_occluder"],
            "hole_sam2_miss_count": h_by_cat_cnt["hole_suspected_sam2_miss"],
            "hole_sam2_miss_px": h_by_cat_px["hole_suspected_sam2_miss"],
            "hole_uncertain_count": h_by_cat_cnt["hole_uncertain"],
            "hole_uncertain_px": h_by_cat_px["hole_uncertain"],
            "s3_clean_miss_holes_px": int(s3_all_clean.sum()),
            "s3_clean_miss_holes_frac_non_ui": float(s3_all_clean.sum()) / nui_px,
            "morph_r1x_added_px": e4["morph_gain_by_mult"][1],
            "morph_r2x_added_px": e4["morph_gain_by_mult"][2],
            "morph_r4x_added_px": e4["morph_gain_by_mult"][4],
            "morph_r1x_added_frac_non_ui": e4["morph_gain_by_mult"][1] / nui_px,
            "morph_r2x_added_frac_non_ui": e4["morph_gain_by_mult"][2] / nui_px,
            "morph_r4x_added_frac_non_ui": e4["morph_gain_by_mult"][4] / nui_px,
        })

        # ---- E5: Phrase Inventory & Taxonomy Recovery ----
        for i, row in enumerate(s1_rows):
            tier = str(row["tier"])
            lbl = str(row["semantic_label"])
            px = int(s1_masks[i].sum())
            pinfo = classify_stage1_phrase(tier, lbl, tax_cfg)
            key = (tier, lbl)
            if key not in e5_phrase_agg:
                e5_phrase_agg[key] = {
                    "tier": tier, "raw_label": lbl, "is_unknown": pinfo["is_unknown"],
                    "phrase_kind": pinfo["phrase_kind"],
                    "matched_terms": ";".join(pinfo["matched_terms"]),
                    "s1_remapped_label": pinfo["s1_remapped_label"],
                    "s1_recovers_editable": pinfo["s1_recovers_editable"],
                    "s2_remapped_label": pinfo["s2_remapped_label"],
                    "s2_policy_group": pinfo["s2_policy_group"],
                    "s2_recovers_editable": pinfo["s2_recovers_editable"],
                    "conflict_reason": pinfo["conflict_reason"],
                    "detection_count": 0, "slots_set": set(),
                    "total_mask_px": 0, "scores": [],
                }
            agg = e5_phrase_agg[key]
            agg["detection_count"] += 1
            agg["slots_set"].add(sid)
            agg["total_mask_px"] += px
            agg["scores"].append(float(row["detector_score"]))
        e5_slot_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "K_hard_unknown_empty_px": int(e1["cause_pixels"]["K_hard_unknown_empty"]),
            "s1_recov_px": int(e2["s1_recov_mask"].sum()),
            "s2_recov_px": int(e2["s2_recov_mask"].sum()),
            "s2_recov_frac_non_ui": float(e2["s2_recov_mask"].sum()) / nui_px,
            "t1_unknown_road_raw_px": e2["t1_unknown_road_raw_px"],
        })

        # ---- E7: Shadow-Edge Unsegmented Attribution + Round 11.0 normal_cos_sim Audit ----
        e3_r11_cfg = r11_0_cfg["e3_ccr_edge_audit"]
        cues = compute_ccr_and_edge_cues(rgb_x, depth_norm, s1_rows, s1_masks, ui_mask, e3_r11_cfg)
        sh_all = cues["shadow_edge_all"]
        sh_tot = int(sh_all.sum())
        sh_unseg = int((sh_all & e2["unseg_mask"]).sum())
        sh_k_cand = int((sh_all & e1["k_candidate"]).sum())
        sh_k_sem = int((sh_all & e1["k_semantic"]).sum())
        sh_k_hard_other = int((sh_all & (e1["k_hard"] & (~e2["unseg_mask"]) & (~ui_mask))).sum())
        sh_l = int((sh_all & (caps == CAP_LIGHT)).sum())
        sh_r = int((sh_all & (caps == INPAINT)).sum())
        e7_shadow_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "shadow_edge_total_px": sh_tot,
            "shadow_edge_in_unseg_px": sh_unseg,
            "shadow_edge_in_unseg_frac": sh_unseg / max(float(sh_tot), 1.0),
            "shadow_edge_in_k_candidate_px": sh_k_cand,
            "shadow_edge_in_k_candidate_frac": sh_k_cand / max(float(sh_tot), 1.0),
            "shadow_edge_in_k_semantic_px": sh_k_sem,
            "shadow_edge_in_k_hard_other_px": sh_k_hard_other,
            "shadow_edge_in_L_px": sh_l,
            "shadow_edge_in_L_frac": sh_l / max(float(sh_tot), 1.0),
            "shadow_edge_in_R_px": sh_r,
        })

        # Audit depth normal scale degeneracy on every slot (full non-UI + Round 11.0 eligible surfaces)
        nd = audit_depth_normal_scale_degeneracy(depth_norm, ui_mask)
        surf_rows_sid = [r for r in r11_0_e4_surf if r["sample_id"] == sid and math.isfinite(_flt(r.get("normal_cos_sim")))]
        r11_ncos_vals = [_flt(r["normal_cos_sim"]) for r in surf_rows_sid]
        pair_cos_unsc = float("nan")
        pair_cos_scaled = float("nan")
        pair_pid = ""
        if surf_rows_sid:
            p_res = detect_paired_lit_shade_surfaces(
                rgb_x, depth_norm, s1_rows, s1_masks, ui_mask, prot_seg,
                cues, e1, r11_0_cfg["e4_physical_relighting"],
            )
            if p_res["has_eligible"]:
                lit_m = p_res["m_e4"] & (~p_res["shadow_interior"])
                shade_m = p_res["shadow_interior"]
                if lit_m.any() and shade_m.any():
                    d_pair = audit_depth_normal_scale_degeneracy(
                        depth_norm, ui_mask, lit_mask=lit_m, shade_mask=shade_m
                    )
                    pair_cos_unsc = d_pair.get("pair_cos_unscaled", float("nan"))
                    pair_cos_scaled = d_pair.get("pair_cos_res_scaled", float("nan"))
                    elig_pids = [sr["parent_region_id"] for sr in p_res["surface_records"] if sr["status"] == "eligible"]
                    pair_pid = ";".join(elig_pids)

        e7_normal_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "n_r11_0_finite_surfaces": len(r11_ncos_vals),
            "r11_0_normal_cos_min": min(r11_ncos_vals) if r11_ncos_vals else float("nan"),
            "r11_0_normal_cos_max": max(r11_ncos_vals) if r11_ncos_vals else float("nan"),
            "sample_pair_parent_id": pair_pid,
            "sample_pair_cos_unscaled": pair_cos_unsc,
            "sample_pair_cos_res_scaled": pair_cos_scaled,
            **nd,
        })

        # ---- Export 11 Native-Resolution Visual Overlays per Slot ----
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        t1_raw_mask = e1["disjoint_masks"]["K_hard_t1"] & (~(e1["disjoint_masks"]["K_hard_t1"] & (~np.any([s1_masks[i] for i, r in enumerate(s1_rows) if r["tier"] == "T1"], axis=0)) if any(r["tier"] == "T1" for r in s1_rows) else np.zeros((h, w), dtype=bool)))
        t1_dil_mask = e1["disjoint_masks"]["K_hard_t1"] & (~t1_raw_mask)

        img_gdino = _render_gdino_boxes(rgb_x, s1_rows)
        img_sam2 = _render_sam2_instances(rgb_x, s1_rows, s1_masks)
        img_sem = _render_semantic_map(rgb_x, s1_rows, s1_masks, ui_mask)
        img_t1 = _render_t1_protected(rgb_x, ui_mask, t1_raw_mask, t1_dil_mask, e1["disjoint_masks"]["K_hard_person_vehicle"])
        img_klr = _render_klr_map(rgb_x, e1, caps)
        img_unseg = _render_unseg_overlay(rgb_x, e2["unseg_mask"], ui_mask)
        img_fail = _render_failure_attr(rgb_x, e2["attr_map"])
        img_holes = _render_holes_map(rgb_x, e4["hole_overlay_map"])
        img_recov = _render_recoverability_map(
            rgb_x, caps, e2["s1_recov_mask"], e2["s2_recov_mask"], s3_all_clean, e2["unseg_mask"] & (~s3_all_clean)
        )
        img_shadow = _render_shadow_edges(rgb_x, cues, e2["unseg_mask"])
        img_crop, crop_box = _render_native_1to1_crop(
            rgb_x, img_fail, img_holes, s3_all_clean, e2["unseg_mask"], e4["hole_overlay_map"]
        )

        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=84)
        _save_jpg(sdir / "gdino_boxes.jpg", img_gdino, quality=82)
        _save_jpg(sdir / "sam2_instances.jpg", img_sam2, quality=80)
        _save_jpg(sdir / "semantic_map.jpg", img_sem, quality=80)
        _save_jpg(sdir / "t1_protected.jpg", img_t1, quality=80)
        _save_jpg(sdir / "klr_map.jpg", img_klr, quality=80)
        _save_jpg(sdir / "unseg_overlay.jpg", img_unseg, quality=80)
        _save_jpg(sdir / "failure_attr.jpg", img_fail, quality=80)
        _save_jpg(sdir / "holes_map.jpg", img_holes, quality=80)
        _save_jpg(sdir / "recoverability_s123.jpg", img_recov, quality=80)
        _save_jpg(sdir / "shadow_edges.jpg", img_shadow, quality=80)
        _save_jpg(sdir / "crop_1to1.jpg", img_crop, quality=86)

        slot_meta[sid] = {
            "sample_id": sid, "slot_id": slot_id, "source_id": src_id,
            "condition": cond, "group": group, "country": target_country,
            "width": w, "height": h, "non_ui_px": int(nui_px), "unseg_px": unseg_px,
            "is_focus_slot": sid in set(r11_1_cfg["e4_focus_slots"]),
            "crop_box": crop_box,
        }

    # ---- Aggregate E2 Summary (Pooled + Macro + 10,000 Bootstrap CI + LOSO) ----
    rng = np.random.default_rng(int(r11_1_cfg["statistics"]["bootstrap_seed"]))
    n_boot = int(r11_1_cfg["statistics"]["bootstrap_resamples"])
    e2_summary_rows: list[dict[str, Any]] = []
    e2_metrics = [
        "K_non_ui_frac", "L_frac_non_ui", "R_frac_non_ui",
        "K_hard_non_ui_frac", "K_hard_t1_frac_non_ui", "t1_raw_frac_non_ui", "t1_dilation_only_frac_non_ui",
        "K_hard_person_vehicle_frac_non_ui", "K_hard_unknown_empty_frac_non_ui",
        "K_semantic_frac_non_ui", "K_xai_frac_non_ui", "K_xai_candidate_frac_non_ui", "K_xai_sky_frac_non_ui",
        "unseg_frac_non_ui", "unseg_frac_full",
        *[f"{c}_frac_non_ui" for c in E2_UNSEG_CAUSE_ORDER],
    ]
    for scope_name, flt in [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("B", lambda r: r["condition"] == "B"),
        ("C", lambda r: r["condition"] == "C"),
        ("D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]:
        sub = [r for r in e2_slot_rows if flt(r)]
        n_src = len(sub)
        nui_arr = np.array([float(r["non_ui_px"]) for r in sub], dtype=np.float64)
        tot_arr = np.array([float(r["total_px"]) for r in sub], dtype=np.float64)
        b_idx = rng.integers(0, n_src, size=(n_boot, n_src))
        for mcol in e2_metrics:
            vals = np.array([float(r[mcol]) for r in sub], dtype=np.float64)
            denom = tot_arr if mcol == "unseg_frac_full" else nui_arr
            px_v = vals * denom
            pooled = float(px_v.sum() / max(denom.sum(), 1.0))
            st = source_level_summary(vals)
            b_macro = vals[b_idx].mean(axis=1)
            b_pool = px_v[b_idx].sum(axis=1) / np.maximum(denom[b_idx].sum(axis=1), 1.0)
            loso = [(float(vals.sum()) - float(vals[k])) / float(n_src - 1) for k in range(n_src)] if n_src > 1 else [st["mean"]]
            e2_summary_rows.append({
                "scope": scope_name, "n_sources": n_src, "metric": mcol,
                "pooled_frac": pooled,
                "pooled_boot_ci95_low": float(np.quantile(b_pool, 0.025)),
                "pooled_boot_ci95_high": float(np.quantile(b_pool, 0.975)),
                "macro_mean": st["mean"], "macro_sd": st["sd"],
                "macro_median": st["median"], "macro_iqr": st["iqr"],
                "macro_boot_ci95_low": float(np.quantile(b_macro, 0.025)),
                "macro_boot_ci95_high": float(np.quantile(b_macro, 0.975)),
                "loso_min": min(loso), "loso_max": max(loso),
            })

    # ---- Finalize E5 Phrase Inventory Rows ----
    e5_phrase_rows: list[dict[str, Any]] = []
    for (_, _), agg in sorted(e5_phrase_agg.items(), key=lambda kv: (-kv[1]["detection_count"], kv[0])):
        sc = np.array(agg["scores"], dtype=np.float64)
        e5_phrase_rows.append({
            "tier": agg["tier"], "raw_label": agg["raw_label"], "is_unknown": agg["is_unknown"],
            "phrase_kind": agg["phrase_kind"], "matched_terms": agg["matched_terms"],
            "s1_remapped_label": agg["s1_remapped_label"], "s1_recovers_editable": agg["s1_recovers_editable"],
            "s2_remapped_label": agg["s2_remapped_label"], "s2_policy_group": agg["s2_policy_group"],
            "s2_recovers_editable": agg["s2_recovers_editable"], "conflict_reason": agg["conflict_reason"],
            "detection_count": agg["detection_count"], "slot_count": len(agg["slots_set"]),
            "total_mask_px": agg["total_mask_px"],
            "score_min": float(sc.min()), "score_median": float(np.median(sc)), "score_max": float(sc.max()),
        })

    # ---- E1 Config Audit JSON ----
    gd_lock = model_lock["grounding_dino"]
    sam_lock = model_lock["sam2"]
    seg_cfg = base_cfg["segmentation"]
    ev_cfg = base_cfg["evidence"]
    e1_config_audit = {
        "algorithm_version": R11_1_ALGORITHM_VERSION,
        "grounding_dino": {
            "model_id": gd_lock["model_id"],
            "revision": gd_lock["revision"],
            "config_short_edge": seg_cfg["short_edge"],
            "config_long_edge_max": seg_cfg["long_edge_max"],
            "config_box_threshold": seg_cfg["box_threshold"],
            "config_text_threshold": seg_cfg["text_threshold"],
            "config_nms_iou": seg_cfg["nms_iou"],
            "nms_scope_in_code": "per_label_only_not_class_agnostic",
            "input_resize_in_code": "prepare_gdino_input -> short_edge=800, long_edge_max=1333 (1333x574 for 1536x662)",
            "prompt_groups_executed": ["T1_main", "T1_isolated_road_marking", "T1_isolated_lane_marking", "T2", "T3", "scene"],
            "prompts": seg_cfg["prompts"],
            "marking_prompts": seg_cfg["marking_prompts"],
            "marking_mask_policy": seg_cfg["marking_mask_policy"],
            "raw_pre_threshold_boxes_cached": False,
            "raw_pre_nms_logits_cached": False,
        },
        "sam2": {
            "model_id": sam_lock["model_id"],
            "revision": sam_lock["revision"],
            "multimask_output_in_code": False,
            "postprocess_max_hole_area": 0,
            "postprocess_max_sprinkle_area": 0,
            "mask_threshold_in_code": "native > 0",
            "raw_float_logits_cached": False,
            "empty_mask_count_40slots": sum(r["sam2_empty_masks"] for r in e1_funnel_rows),
        },
        "protection_and_stage2": {
            "t1_dilation_radius_formula": "max(t1_radius_min, round(t1_radius_factor * min(H, W)))",
            "t1_dilation_radius_1536x662_px": geo_feather_radius((662, 1536), seg_cfg),
            "road_marking_trim_active": True,
            "road_marking_trimmed_count_40slots": total_marking_trimmed,
            "t1_unknown_road_untrimmed_count_40slots": total_unknown_road_untrimmed,
            "conflict_priority_order": ["UI", "T1_dilated", "person_vehicle", "non_editable_or_unknown", "road/sidewalk(1)", "building/house/storefront/tree/vegetation(2)", "sky/cloud(3)"],
            "stage2_large_fraction": ev_cfg["large_fraction"],
            "stage2_tiny_fraction": ev_cfg["tiny_fraction"],
            "stage2_grid": ev_cfg["grid"],
        },
        "cache_provenance": {
            "shared_manifest": str(args.shared_manifest),
            "shared_sha256": str(args.shared_sha256),
            "shared_meta": shared_meta,
            "total_s1_detections_40slots": total_s1_dets,
            "parity_vs_round11_0": parity_checks,
        },
    }

    # Write all extracted CSVs & JSON
    _write_csv(out_dir / "e1-pipeline-funnel.csv", e1_funnel_rows)
    (out_dir / "e1-config-audit.json").write_text(json.dumps(e1_config_audit, indent=2), encoding="utf-8")
    _write_csv(out_dir / "e2-per-slot.csv", e2_slot_rows)
    _write_csv(out_dir / "e2-summary.csv", e2_summary_rows)
    _write_csv(out_dir / "e3-unsegmented-components.csv", e3_comp_rows)
    _write_csv(out_dir / "e3-sampled-points.csv", e3_point_rows)
    _write_csv(out_dir / "e4-per-mask.csv", e4_mask_rows)
    _write_csv(out_dir / "e4-per-hole.csv", e4_hole_rows)
    _write_csv(out_dir / "e4-per-slot-summary.csv", e4_slot_rows)
    _write_csv(out_dir / "e4-focus-10slots.csv", [r for r in e4_slot_rows if r["is_focus_slot"]])
    _write_csv(out_dir / "e5-phrase-inventory.csv", e5_phrase_rows)
    _write_csv(out_dir / "e5-taxonomy-recovery.csv", e5_slot_rows)
    _write_csv(out_dir / "e7-shadow-unseg-attribution.csv", e7_shadow_rows)
    _write_csv(out_dir / "e7-normal-cos-audit.csv", e7_normal_rows)

    wall_s = time.perf_counter() - t_start
    peak_rss_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0) if resource is not None else float("nan")
    repro = {
        "schema_version": 1,
        "experiment_id": r11_1_cfg["experiment_id"],
        "algorithm_version": R11_1_ALGORITHM_VERSION,
        "parent_round11_0_commit": r11_1_cfg["parent_round11_0_commit"],
        "execution_mode": "uit_cpu_only_read_only_cache_audit",
        "gpu_used": False,
        "gpu_hours": 0.0,
        "new_model_inferences": {
            "sd15": 0, "controlnet": 0, "grounding_dino": 0, "sam2": 0,
            "depth_anything_v2": 0, "diffusion_renderer": 0, "solo": 0,
            "dinov3": 0, "streetclip": 0, "new_dense_segmentation": 0,
        },
        "host": platform.node(),
        "software": _software_versions(),
        "extract_wall_seconds": round(wall_s, 3),
        "extract_peak_rss_mb": round(peak_rss_mb, 2),
        "parity_vs_round11_0": parity_checks,
        "n_slots": len(samples),
        "n_e3_sampled_points": len(e3_point_rows),
        "e4_focus_slots": r11_1_cfg["e4_focus_slots"],
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(
        f"[round11.1 extract] DONE 40/40 slots (parity={parity_checks['unseg_exact']}/40 bit-exact) "
        f"in {wall_s:.2f}s | peak RSS={peak_rss_mb:.1f} MB | GPU=0.0000h | points={len(e3_point_rows)}"
    )


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU after 480-point direct visual annotation)
# ---------------------------------------------------------------------------


def run_finalize(args: argparse.Namespace) -> None:
    r11_1_cfg = load_round11_1_config(args.r11_1_config)
    rdir = args.report_dir
    r11_0_dir = args.r11_0_dir

    repro = json.loads((rdir / "reproducibility.json").read_text(encoding="utf-8"))
    e2_rows = _read_csv(rdir / "e2-per-slot.csv")
    pts_sampled = _read_csv(rdir / "e3-sampled-points.csv")
    pts_ann = _read_csv(rdir / "e3-point-annotations.csv")

    assert len(e2_rows) == 40, f"Expected 40 e2 rows, got {len(e2_rows)}"
    assert len(pts_ann) == len(pts_sampled) == 480, (
        f"Expected 480 annotated points matching sampled points, got ann={len(pts_ann)} sampled={len(pts_sampled)}"
    )

    # Merge stratum/weight metadata from locked e3-sampled-points.csv onto verified point annotations
    samp_by_key = {(r["sample_id"], int(r["point_index"])): r for r in pts_sampled}
    merged_anns: list[dict[str, Any]] = []
    for a in pts_ann:
        key = (a["sample_id"], int(a["point_index"]))
        if key not in samp_by_key:
            raise KeyError(f"Annotation key missing in sampled manifest: {key}")
        cat = str(a["category"]).strip()
        if cat not in E3_CATEGORIES:
            raise ValueError(f"Invalid E3 category '{cat}' on {key}")
        s = samp_by_key[key]
        merged_anns.append({
            "sample_id": a["sample_id"],
            "point_index": int(a["point_index"]),
            "stratum": s["stratum"],
            "x": int(s["x"]),
            "y": int(s["y"]),
            "stratum_total_px": int(s["stratum_total_px"]),
            "stratum_n_sampled": int(s["stratum_n_sampled"]),
            "stratum_weight": float(s["stratum_weight"]),
            "point_pixel_weight": float(s["point_pixel_weight"]),
            "category": cat,
            "confidence": str(a.get("confidence", "medium")),
        })

    e2_by_sid = {r["sample_id"]: r for r in e2_rows}
    slot_info = {
        sid: {
            "condition": r["condition"],
            "group": r["group"],
            "non_ui_px": int(r["non_ui_px"]),
            "unseg_px": int(r["unseg_px"]),
        }
        for sid, r in e2_by_sid.items()
    }

    n_boot = int(r11_1_cfg["statistics"]["bootstrap_resamples"])
    b_seed = int(r11_1_cfg["statistics"]["bootstrap_seed"])

    # ---- E3 Horvitz-Thompson Estimation ----
    ht = estimate_e3_horvitz_thompson(
        merged_anns, slot_info, bootstrap_resamples=n_boot, bootstrap_seed=b_seed
    )
    _write_csv(rdir / "e3-per-slot-estimates.csv", ht["per_slot"])
    _write_csv(rdir / "e3-summary-ht.csv", ht["summary"])

    # ---- E6 Zero-Double-Counting Counterfactual Recoverability S0-S5 ----
    e3_by_sid = {r["sample_id"]: r for r in ht["per_slot"]}
    e6 = compute_recoverability_scenarios(
        slot_info, e2_by_sid, e3_by_sid, bootstrap_resamples=n_boot, bootstrap_seed=b_seed
    )
    _write_csv(rdir / "e6-per-slot-recoverability.csv", e6["per_slot"])
    _write_csv(rdir / "e6-summary-recoverability.csv", e6["summary"])

    # ---- E7 Cross-Round Failure Attribution Matrix ----
    e4_by_sid = {r["sample_id"]: r for r in _read_csv(rdir / "e4-per-slot-summary.csv")}
    e7_sh_by_sid = {r["sample_id"]: r for r in _read_csv(rdir / "e7-shadow-unseg-attribution.csv")}
    e7_nc_by_sid = {r["sample_id"]: r for r in _read_csv(rdir / "e7-normal-cos-audit.csv")}
    e6_by_sid = {r["sample_id"]: r for r in e6["per_slot"]}

    def _agg_subset(sids: list[str], round_name: str, failure_mode: str, primary_cause: str, evidence_note: str) -> dict[str, Any]:
        u_vals = [float(e2_by_sid[s]["unseg_frac_non_ui"]) for s in sids]
        h_cnt = sum(int(e4_by_sid[s]["hole_sam2_miss_count"]) for s in sids)
        h_prot = sum(int(e4_by_sid[s]["hole_protected_count"]) for s in sids)
        sh_u = [float(e7_sh_by_sid[s]["shadow_edge_in_unseg_frac"]) for s in sids]
        s5c = [float(e6_by_sid[s]["S5_cons_recov_frac"]) for s in sids]
        return {
            "prior_round": round_name,
            "target_slots": ";".join(sids),
            "n_slots": len(sids),
            "observed_failure_mode": failure_mode,
            "primary_stage1_cause": primary_cause,
            "mean_unseg_frac_non_ui": float(np.mean(u_vals)),
            "sum_sam2_miss_holes": h_cnt,
            "sum_protected_holes": h_prot,
            "mean_shadow_edge_in_unseg_frac": float(np.mean(sh_u)),
            "mean_s5_cons_recov_frac_non_ui": float(np.mean(s5c)),
            "evidence_summary": evidence_note,
        }

    cross_rows = [
        _agg_subset(
            ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10",
             "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10"],
            "Round 6 / 6.1 (Relighting A/C)",
            "Low visual relighting coverage & hard sky-foreground contrast jump on buildings/ground",
            "GroundingDINO miss (unsegmented bg/building/wall/grass) + T1/K_semantic lock",
            "Large foreground surfaces remain unsegmented in K_hard_unsegmented so relighting L/R masks cannot harmonize them.",
        ),
        _agg_subset(
            ["A03", "A04", "C03", "C06"],
            "Round 8 / 8.1 (Overcast/Twilight Sky)",
            "C03/C06 have zero editable sky; A03/A04 have limited foreground sync under heavy clouds",
            "C03: narrow urban sky canyon locked by XAI/occluded by buildings; C06: dense overhanging tree canopy hides sky; A03/A04: rocky/grassy unsegmented terrain",
            "Visually verified: C03 (Lebanon urban street) has minimal narrow sky strip between tall apartments; C06 (Puerto Rico canyon road) is nearly fully roofed by limestone cliff and jungle canopy.",
        ),
        _agg_subset(
            ["B02", "B04", "B06", "B08", "B09", "B10"],
            "Round 9 / 9.1 (Light Rain Wet Road & Polka-dot)",
            "Polka-dot speckles & fragmented wet road reflection",
            "T1 road/lane marking trim + 3px T1 dilation creating scattered protected holes inside road + SAM2 speckles",
            "Road marking detections trimmed to bright paint pixels and dilated by r_geo=3px puncture road R mask with dozens of small protected islands.",
        ),
        _agg_subset(
            ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"],
            "Round 10.0 / 10.1 (SOLO Night Windows & Ambient)",
            "SOLO detected 245 windows but 65.4% pixels fell in K; ambient night L coverage limited",
            "Unsegmented building facades (GroundingDINO only detected 5 buildings across 40 slots!) + T1/K_xai on facades",
            "Building/house/storefront missed by GroundingDINO leaves window-bearing walls inside K_hard_unsegmented.",
        ),
        _agg_subset(
            sorted(e2_by_sid.keys()),
            "Round 11.0 (Soft Keep & Shadow-Edge Audit)",
            "K_xai_candidate only 4.44% non-UI vs 33.84% unsegmented; normal_cos_sim collapsed to ~1.0",
            "Stage 1 unsegmented gap is 7.6x larger than K_xai_candidate; normal_cos_sim bug from unscaled depth_norm gradient",
            f"All 38 finite normal_cos_sim values in R11.0 were >=0.99999988 (median |grad depth_norm|={np.median([float(r['grad_depth_median']) for r in e7_nc_by_sid.values()]):.5f} << 1.0).",
        ),
    ]
    _write_csv(rdir / "e7-cross-round-matrix.csv", cross_rows)

    # Copy R4.2 F JPEGs from Round 11.0 into Round 11.1 viz/{sid}/r42_F.jpg for the 12-view interactive gallery!
    copied_f = 0
    for sid in sorted(e2_by_sid.keys()):
        src_f = r11_0_dir / "viz" / sid / "r42_F.jpg"
        dst_f = rdir / "viz" / sid / "r42_F.jpg"
        if src_f.is_file():
            shutil.copy2(src_f, dst_f)
            copied_f += 1
        else:
            raise FileNotFoundError(f"Missing Round 11.0 r42_F.jpg for {sid}: {src_f}")

    # Stamp finalize metadata into reproducibility.json
    repro["finalize"] = {
        "e3_annotated_points": len(merged_anns),
        "e3_annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth",
        "r42_f_copied_from_round11_0": copied_f,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": b_seed,
    }
    (rdir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # Invoke gallery & 8-figure publisher
    gal_script = Path(__file__).resolve().parent / "refinement_round11_1_gallery.py"
    subprocess.run([sys.executable, str(gal_script), "--report-dir", str(rdir)], check=True)
    print(f"[round11.1 finalize] DONE: 480 E3 points -> E3 HT, E6 S0-S5, E7 matrix, 8 figures, 40 boards & 12-view index.html")


def main() -> None:
    p = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.1 Stage 1 Coverage & Recoverability Audit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="Run UIT CPU read-only Stage 1 cache extraction (0 GPU-hours)")
    pe.add_argument("--config", type=Path, required=True)
    pe.add_argument("--r11-1-config", type=Path, required=True)
    pe.add_argument("--r11-0-config", type=Path, required=True)
    pe.add_argument("--stage0", type=Path, required=True)
    pe.add_argument("--dataset", type=Path, required=True)
    pe.add_argument("--shared-manifest", type=Path, required=True)
    pe.add_argument("--shared-sha256", type=str, required=True)
    pe.add_argument("--model-lock", type=Path, required=True)
    pe.add_argument("--sample", type=Path, required=True)
    pe.add_argument("--r11-0-e1-csv", type=Path, required=True)
    pe.add_argument("--r11-0-e4-surfaces-csv", type=Path, required=True)
    pe.add_argument("--out", type=Path, required=True)

    pf = sub.add_parser("finalize", help="Run local E3 Horvitz-Thompson, E6 S0-S5, E7 matrix & publish figures/gallery")
    pf.add_argument("--r11-1-config", type=Path, required=True)
    pf.add_argument("--report-dir", type=Path, required=True)
    pf.add_argument("--r11-0-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    elif args.cmd == "finalize":
        run_finalize(args)


if __name__ == "__main__":
    main()
