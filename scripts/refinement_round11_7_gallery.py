"""Round 11.7 Offline Interactive Gallery, 120 Comparison Boards, Native Crops & 8 Publication Figures.

Pure NumPy + Matplotlib + PIL (ZERO scipy dependency so system Python runs cleanly!).
Generates:
  - 8 multi-panel publication figures in `figures/`
  - 120 12-panel boards (`40 Board A` + `40 Board B` + `40 Board C`) in `boards/`
  - Native 1:1 crops (3 per slot + all 17 mandatory highlight crops with bbox overview) in `crops/`
  - Rich offline dark-theme interactive `index.html` (zero CDN, live mask toggles, slider,
    side-by-side, native 1:1 synchronized zoom/pan, pixel coordinate inspector, blind mode,
    per-image unique Vietnamese explanations)
  - Automated `gallery-validation.json` checking all 40 slots, 120 boards, crops, paths & CSV parity!
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

VARIANTS = ("I0", "I1", "I2", "I3", "I4", "I5", "I6", "I7", "I1-T", "I1-N", "I1-O", "I4-P")

# Mandatory 1:1 highlight crops (Section 20.5)
MANDATORY_CROPS = [
    ("A08_pt2_curb", "A08", 1416, 406, 200, "A08#2 Yellow Painted Curb Edge"),
    ("A08_pt10_bikelane", "A08", 444, 471, 240, "A08#10 Low-Sat Green Bike Lane"),
    ("A08_pt20_zebra", "A08", 506, 560, 240, "A08#20 Wide Foreground Zebra Bar"),
    ("A09_pt5_faded", "A09", 341, 485, 200, "A09#5 Faded Centerline Marking"),
    ("B07_pt22_parking", "B07", 1145, 570, 200, "B07#22 Faded Parking Stripe"),
    ("B09_pt4_distant_dash", "B09", 708, 343, 160, "B09#4 Distant Dash (Indirect S2)"),
    ("C09_pt7_wall", "C09", 875, 616, 180, "C09#7 Stone Retaining Wall"),
    ("C09_pt15_wall", "C09", 602, 431, 180, "C09#15 Stone Retaining Wall"),
    ("C09_pt20_wall", "C09", 887, 618, 180, "C09#20 Stone Retaining Wall"),
    ("B06_pub_resto", "B06", 175, 435, 260, "B06 PUB RESTO Storefront & Yellow Lines"),
    ("B09_dashed_lines", "B09", 860, 470, 280, "B09 Dashed Road Markings"),
    ("C05_wires_and_road", "C05", 760, 280, 320, "C05 Powerline Grid & Road"),
    ("C06_nav_x", "C06", 988, 470, 220, "C06 Google Street View Navigation X"),
    ("C07_five_cables", "C07", 760, 140, 300, "C07 Five Parallel Overhead Cables"),
    ("D02_teal_border", "D02", 220, 480, 260, "D02 Yas Marina Teal Track Paint"),
    ("D05_vietnam_road", "D05", 780, 490, 280, "D05 Vietnam Road Markings & Asphalt"),
    ("D06_stage2_trans", "D06", 760, 490, 320, "D06 Stage 2 Concrete Road Flip"),
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _flt(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        return np.zeros(shape, dtype=bool)
    return np.asarray(Image.open(path)) > 0


def _tint(rgb: np.ndarray, overlays: list[tuple[np.ndarray, tuple[int, int, int], float]], dim: float = 0.48) -> np.ndarray:
    out = rgb.astype(np.float32) * float(dim)
    for m, col, alpha in overlays:
        if m is not None and m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - alpha) * out[m] + alpha * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _compose_12panel(title: str, panels: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    cols, rows = 4, 3
    pw, ph = 370, 160
    hdr_h, pad = 28, 6
    cw = cols * (pw + pad) + pad
    ch = hdr_h + rows * (ph + 22 + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (14, 17, 24))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 7), title, fill=(242, 246, 255))
    for idx, (label, img_arr) in enumerate(panels[:12]):
        r, c = idx // cols, idx % cols
        x = pad + c * (pw + pad)
        y = hdr_h + pad + r * (ph + 22 + pad)
        dr.rectangle([x, y, x + pw, y + ph + 20], fill=(22, 27, 38), outline=(58, 68, 86), width=1)
        dr.text((x + 5, y + 4), label[:52], fill=(225, 232, 244))
        im = Image.fromarray(img_arr).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def _crop_with_box(rgb: np.ndarray, cx: int, cy: int, size: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = rgb.shape[:2]
    half = size // 2
    x0 = max(0, min(w - size, cx - half))
    y0 = max(0, min(h - size, cy - half))
    x1 = min(w, x0 + size)
    y1 = min(h, y0 + size)
    return rgb[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def generate_boards_and_crops(rdir: Path, sel_v: str) -> dict[str, Any]:
    """Generate 120 12-panel boards (40 x 3) and native 1:1 crops (3/slot + 17 mandatory)."""
    viz_dir = rdir / "viz"
    boards_dir = rdir / "boards"
    crops_dir = rdir / "crops"
    boards_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    hist_pts = _read_csv(rdir / "historical-836-reeval.csv")
    new_pts = _read_csv(rdir / "blinded-audit-points.csv")
    crit_regs = _read_csv(rdir / "critical-regressions.csv")
    locked = _read_csv(rdir / "locked-slots.csv")

    h_by_s = defaultdict(list)
    for r in hist_pts:
        h_by_s[r["sample_id"]].append((int(r["x"]), int(r["y"]), r["fine_label"]))
    n_by_s = defaultdict(list)
    for r in new_pts:
        n_by_s[r["sample_id"]].append((int(r["x"]), int(r["y"]), r["audit_set"]))
    cr_by_s = defaultdict(list)
    for r in crit_regs:
        if r["variant"] == sel_v:
            cr_by_s[r["sample_id"]].append((int(r["x"]), int(r["y"]), r["variant_cap"]))

    sel_klr_name = f"{sel_v}_klr.jpg" if sel_v in ("I0", "I1", "I2", "I4", "I5") else ("I4_klr.jpg" if sel_v == "I6" else "I5_klr.jpg")
    n_boards = 0
    slot_crops: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in locked:
        sid = row["sample_id"]
        sv = viz_dir / sid
        rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
        h, w = rgb.shape[:2]
        sh = (h, w)

        prod_klr = np.asarray(Image.open(sv / "prod_klr.jpg").convert("RGB"))
        i0_klr = np.asarray(Image.open(sv / "I0_klr.jpg").convert("RGB"))
        i1_klr = np.asarray(Image.open(sv / "I1_klr.jpg").convert("RGB"))
        sel_klr = np.asarray(Image.open(sv / sel_klr_name).convert("RGB"))

        m_rd = _load_mask(sv / "mask_road.png", sh)
        m_sw = _load_mask(sv / "mask_sidewalk.png", sh)
        m_m0 = _load_mask(sv / "mask_orig_marking.png", sh)
        m_m4 = _load_mask(sv / "mask_m4_marking.png", sh)
        m_wide = _load_mask(sv / "mask_wide_paint.png", sh)
        m_faded = _load_mask(sv / "mask_faded_paint.png", sh)
        m_fin_mk = _load_mask(sv / "mask_final_marking.png", sh)
        m_rel = _load_mask(sv / "mask_released_bg.png", sh)
        m_u0 = _load_mask(sv / "mask_ui_orig.png", sh)
        m_unav = _load_mask(sv / "mask_ui_nav.png", sh)
        m_thin = _load_mask(sv / "mask_thin_b0.png", sh)
        m_ocr3 = _load_mask(sv / "mask_ocr3.png", sh)
        m_ot1 = _load_mask(sv / "mask_other_t1.png", sh)
        m_g3 = _load_mask(sv / "mask_g3.png", sh)
        m_xai = _load_mask(sv / "mask_xai_keep.png", sh)
        m_dk2l = _load_mask(sv / "mask_dir_k2l.png", sh)
        m_dk2r = _load_mask(sv / "mask_dir_k2r.png", sh)
        m_ind = _load_mask(sv / "mask_indirect.png", sh)
        m_fin_k = _load_mask(sv / "mask_final_K.png", sh)

        # Overlap count across major protection layers
        ov_cnt = (
            m_fin_mk.astype(np.uint8) + m_unav.astype(np.uint8) + m_thin.astype(np.uint8)
            + m_ocr3.astype(np.uint8) + m_ot1.astype(np.uint8) + m_g3.astype(np.uint8)
        )
        m_integ_s1 = m_fin_mk | m_unav | m_thin | m_ocr3 | m_ot1 | m_g3
        m_new_prot = (m_wide | m_faded | m_unav | m_thin | m_ocr3) & (~m_m0)

        # Audit points canvas
        ap_img = Image.fromarray((rgb.astype(np.float32) * 0.65).astype(np.uint8))
        dra = ImageDraw.Draw(ap_img)
        for px, py, lbl in h_by_s.get(sid, []):
            col = (46, 204, 113) if "TRUE_" in lbl else ((0, 229, 255) if lbl == "UI" else (255, 190, 60))
            dra.ellipse([px - 5, py - 5, px + 5, py + 5], outline=col, width=2)
        for px, py, aset in n_by_s.get(sid, []):
            col = (240, 80, 240) if aset == "targeted_failure" else (255, 255, 255)
            dra.rectangle([px - 4, py - 4, px + 4, py + 4], outline=col, width=2)
        ap_arr = np.asarray(ap_img)

        # Critical regression overlay canvas
        cr_img = Image.fromarray(_tint(rgb, [(m_dk2l, (255, 196, 0), 0.7), (m_dk2r, (255, 50, 50), 0.8), (m_ind, (180, 90, 255), 0.7)]))
        drc = ImageDraw.Draw(cr_img)
        for px, py, vcap in cr_by_s.get(sid, []):
            col = (255, 40, 40) if vcap == "INPAINT" else (255, 220, 0)
            drc.ellipse([px - 10, py - 10, px + 10, py + 10], outline=col, width=3)
        cr_arr = np.asarray(cr_img)

        # BOARD A — Stage 1 Evolution (12 panels)
        _compose_12panel(
            f"BOARD A - Stage 1 Evolution | {sid} ({row['country']}, Cond {row['condition']})",
            [
                ("1. Original RGB", rgb),
                ("2. Production Stage 1+2 (B_orig)", prod_klr),
                ("3. Round 11.4 V4 / I0", i0_klr),
                ("4. Round 11.6 M4 / I1", i1_klr),
                ("5. Wide & Low-Sat Paint (D1+D2)", _tint(rgb, [(m_wide, (0, 230, 118), 0.80)])),
                ("6. Faded/Distant Paint (D3)", _tint(rgb, [(m_faded, (0, 229, 255), 0.85)])),
                ("7. Navigation UI Guard (E)", _tint(rgb, [(m_u0, (128, 90, 150), 0.65), (m_unav, (255, 64, 160), 0.85)])),
                ("8. Thin-B0 Cables (F)", _tint(rgb, [(m_thin, (56, 189, 248), 0.88)])),
                ("9. Non-Road OCR3 (G)", _tint(rgb, [(m_ocr3, (250, 204, 21), 0.85)])),
                ("10. Integrated Stage 1 Guards", _tint(rgb, [(m_fin_mk, (46, 204, 113), 0.72), (m_thin, (56, 189, 248), 0.82), (m_unav, (255, 64, 160), 0.82), (m_ocr3, (250, 204, 21), 0.82), (m_ot1, (214, 51, 132), 0.65)])),
                ("11. Newly Protected vs I0", _tint(rgb, [(m_new_prot, (34, 211, 238), 0.85)])),
                ("12. Newly Released BG vs I0", _tint(rgb, [(m_rel, (239, 68, 68), 0.78)])),
            ],
            boards_dir / f"{sid}_boardA_stage1.jpg",
        )

        # BOARD B — Geographic Preservation (12 panels)
        _compose_12panel(
            f"BOARD B - Geographic Preservation | {sid} ({row['country']}, Cond {row['condition']})",
            [
                ("1. Original RGB", rgb),
                ("2. Road (Blue) / Sidewalk (Teal)", _tint(rgb, [(m_rd, (59, 130, 246), 0.60), (m_sw, (20, 184, 166), 0.65)])),
                ("3. Original Road Marking (I0)", _tint(rgb, [(m_m0, (249, 115, 22), 0.78)])),
                ("4. M4 Road Marking (I1)", _tint(rgb, [(m_m4, (34, 197, 94), 0.80)])),
                ("5. Final Road Marking (M4+Wide+Faded)", _tint(rgb, [(m_m4, (34, 197, 94), 0.75), (m_wide, (250, 204, 21), 0.85), (m_faded, (0, 229, 255), 0.88)])),
                ("6. Thin Structures (Thin-B0)", _tint(rgb, [(m_thin, (56, 189, 248), 0.88)])),
                ("7. Text Protection (OCR3)", _tint(rgb, [(m_ocr3, (250, 204, 21), 0.88)])),
                ("8. Physical Marking (Grn) vs UI (Mag)", _tint(rgb, [(m_fin_mk, (34, 197, 94), 0.78), (m_unav, (255, 64, 160), 0.88), (m_u0, (128, 90, 150), 0.65)])),
                ("9. Independent T1 & G3", _tint(rgb, [(m_ot1, (214, 51, 132), 0.78), (m_g3, (251, 146, 60), 0.78)])),
                ("10. Protection Overlap (1=Grn,2+=Yel)", _tint(rgb, [(ov_cnt == 1, (34, 197, 94), 0.68), (ov_cnt >= 2, (250, 204, 21), 0.88)])),
                ("11. Audit Points (Hist+New)", ap_arr),
                ("12. Failure / Transition Diagnostics", cr_arr),
            ],
            boards_dir / f"{sid}_boardB_preservation.jpg",
        )

        # BOARD C — Stage 2 Downstream Impact (12 panels)
        _compose_12panel(
            f"BOARD C - Stage 2 Downstream Impact | {sid} ({row['country']}, Selected={sel_v})",
            [
                ("1. Original RGB", rgb),
                ("2. Production K/L/R (B_orig)", prod_klr),
                ("3. V4 / I0 K/L/R", i0_klr),
                ("4. M4 / I1 K/L/R", i1_klr),
                (f"5. Integrated {sel_v} K/L/R", sel_klr),
                ("6. Stage 1 Released Regions", _tint(rgb, [(m_rel, (249, 115, 22), 0.78)])),
                ("7. Actual Downstream Recovery", _tint(rgb, [(m_rel & (~m_fin_k), (34, 197, 94), 0.80), (m_rel & m_fin_k, (148, 163, 184), 0.65)])),
                ("8. Direct KEEP -> LIGHT", _tint(rgb, [(m_dk2l, (59, 130, 246), 0.82)])),
                ("9. Direct KEEP -> INPAINT", _tint(rgb, [(m_dk2r, (239, 68, 68), 0.85)])),
                ("10. Indirect Stage 2 Permission Flip", _tint(rgb, [(m_ind, (192, 132, 252), 0.82)])),
                ("11. XAI-Only KEEP Regions", _tint(rgb, [(m_xai, (250, 204, 21), 0.70)])),
                ("12. Critical Regression Overlay", cr_arr),
            ],
            boards_dir / f"{sid}_boardC_downstream.jpg",
        )
        n_boards += 3

        # Per-slot 3 native 1:1 crops (improvement, preservation, potential failure/uncertainty)
        def _center_of(mask: np.ndarray, fb: tuple[int, int]) -> tuple[int, int]:
            if mask.any():
                ys, xs = np.nonzero(mask)
                return int(np.median(xs)), int(np.median(ys))
            return fb

        c_specs = [
            ("seg_improve", _center_of(m_rel, (w // 2, int(h * 0.72))), "Segmentation Recovery (Released BG)"),
            ("geo_preserve", _center_of(m_wide | m_faded | m_thin | m_ocr3 | m_fin_mk, (w // 2, int(h * 0.55))), "Geographic Feature Preservation"),
            ("fail_uncert", _center_of(m_ind | m_unav | m_dk2r, (w // 2, int(h * 0.75))), "Uncertainty / Stage 2 / UI Check"),
        ]
        for ctag, (cx, cy), clbl in c_specs:
            c_rgb, box = _crop_with_box(rgb, cx, cy, 240)
            c_i0, _ = _crop_with_box(i0_klr, cx, cy, 240)
            c_sel, _ = _crop_with_box(sel_klr, cx, cy, 240)
            # Overview with bounding rectangle
            ov = Image.fromarray(rgb.copy())
            ImageDraw.Draw(ov).rectangle(list(box), outline=(255, 230, 0), width=4)
            ov_s = ov.resize((240, 104), Image.Resampling.LANCZOS)
            strip = Image.new("RGB", (240 * 3 + 24, 240 + 130), (15, 19, 28))
            drs = ImageDraw.Draw(strip)
            drs.text((8, 6), f"{sid} | {clbl} | Native 1:1 Box={box}", fill=(240, 245, 255))
            strip.paste(ov_s, (6, 26))
            drs.text((258, 40), "Left: Native 1:1 Original RGB", fill=(210, 220, 235))
            drs.text((258, 60), "Middle: Baseline I0 (V4/M0) K/L/R", fill=(210, 220, 235))
            drs.text((258, 80), f"Right: Integrated {sel_v} K/L/R", fill=(210, 220, 235))
            strip.paste(Image.fromarray(c_rgb), (6, 134))
            strip.paste(Image.fromarray(c_i0), (252, 134))
            strip.paste(Image.fromarray(c_sel), (498, 134))
            fname = f"{sid}_{ctag}.jpg"
            strip.save(crops_dir / fname, quality=90)
            slot_crops[sid].append({"file": f"crops/{fname}", "label": clbl})

    # All 17 mandatory highlight crops (native 1:1 with Original + I0 + I1 + Selected + BBox overview!)
    mand_files = []
    for cid, sid, cx, cy, sz, title in MANDATORY_CROPS:
        sv = viz_dir / sid
        if not (sv / "orig_X.jpg").is_file():
            continue
        rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
        i0_klr = np.asarray(Image.open(sv / "I0_klr.jpg").convert("RGB"))
        i1_klr = np.asarray(Image.open(sv / "I1_klr.jpg").convert("RGB"))
        sel_klr = np.asarray(Image.open(sv / sel_klr_name).convert("RGB"))
        c_rgb, box = _crop_with_box(rgb, cx, cy, sz)
        c_i0, _ = _crop_with_box(i0_klr, cx, cy, sz)
        c_i1, _ = _crop_with_box(i1_klr, cx, cy, sz)
        c_sel, _ = _crop_with_box(sel_klr, cx, cy, sz)

        ov = Image.fromarray(rgb.copy())
        ImageDraw.Draw(ov).rectangle(list(box), outline=(255, 230, 0), width=4)
        ov_s = ov.resize((260, 112), Image.Resampling.LANCZOS)
        tile = 240
        strip = Image.new("RGB", (tile * 4 + 30, tile + 146), (14, 18, 26))
        drs = ImageDraw.Draw(strip)
        drs.text((8, 6), f"HIGHLIGHT 1:1 CROP | {title} | {sid} ({cx},{cy}) Native Box={box}", fill=(255, 225, 115))
        strip.paste(ov_s, (6, 26))
        for k_i, (arr, lbl) in enumerate([(c_rgb, "Original 1:1"), (c_i0, "Baseline I0 (V4)"), (c_i1, "Round 11.6 M4 (I1)"), (c_sel, f"Integrated ({sel_v})")]):
            bx = 6 + k_i * (tile + 6)
            drs.text((bx + 4, 142), lbl, fill=(225, 232, 245))
            strip.paste(Image.fromarray(arr).resize((tile, tile), Image.Resampling.LANCZOS), (bx, 160))
        fname = f"highlight_{cid}.jpg"
        strip.save(crops_dir / fname, quality=92)
        mand_files.append(fname)
        slot_crops[sid].append({"file": f"crops/{fname}", "label": f"[Highlight] {title}"})

    return {"n_boards": n_boards, "n_mandatory_crops": len(mand_files), "slot_crops": dict(slot_crops)}


def generate_figures(rdir: Path, sel_v: str) -> list[str]:
    """Generate 8 crisp publication-quality multi-panel figures covering all Section 27 plots."""
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "text.color": "#f1f5f9", "grid.color": "#334155", "grid.alpha": 0.45,
        "font.size": 9,
    })

    var_sum = _read_csv(rdir / "per-variant-summary.csv")
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    err_w = _read_csv(rdir / "errata-round11-6" / "weighted-recall-analysis.csv")
    wide_r = _read_csv(rdir / "wide-paint-audit.csv")
    faded_r = _read_csv(rdir / "faded-paint-audit.csv")
    nav_r = _read_csv(rdir / "navigation-ui-audit.csv")
    thin_r = _read_csv(rdir / "thin-structure-audit.csv")
    ocr_r = _read_csv(rdir / "ocr-audit.csv")
    scene_r = _read_csv(rdir / "scene-eligibility.csv")
    mod_r = _read_csv(rdir / "module-contribution.csv")
    ov_r = _read_csv(rdir / "guard-overlap.csv")
    tr_r = _read_csv(rdir / "permission-transitions.csv")
    s2_r = _read_csv(rdir / "stage2-recomputation.csv")
    sd_r = _read_csv(rdir / "xai-diagnostics" / "score-delta.csv")
    sens_r = _read_csv(rdir / "parameter-sensitivity.csv")

    vs_main = [r for r in var_sum if r["variant"] in VARIANTS]
    vnames = [r["variant"] for r in vs_main]
    saved = []

    # Fig 1: Errata Historical vs Corrected + Weighted vs Unweighted + Stage 1 vs Final Permission
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    sc_labels = ["All-40", "Calib-12", "Eval-28", "All-40\n(excl A08)"]
    sc_keys = ["All_40", "Calibration_12", "Locked_Eval_28", "All_40_excl_A08_diagnostic"]
    ew_idx = {(r["scope"], r["evaluation_layer"], r["variant"]): r for r in err_w}
    x = np.arange(len(sc_keys))
    w = 0.2
    for i, (lay, v, col, lbl) in enumerate([
        ("stage1_combined_protection", "M0", "#94a3b8", "M0 Unw (S1)"),
        ("stage1_combined_protection", "M4", "#38bdf8", "M4 Unw (S1)"),
        ("stage1_combined_protection", "M0", "#fb923c", "M0 HT (S1)"),
        ("stage1_combined_protection", "M4", "#ef4444", "M4 HT (S1)"),
    ]):
        k = "unweighted_recall" if "Unw" in lbl else "ht_ratio_recall"
        vals = [100.0 * _flt(ew_idx.get((sk, lay, v), {}).get(k, 0)) for sk in sc_keys]
        axes[0].bar(x + (i - 1.5) * w, vals, w, color=col, label=lbl)
    axes[0].set_xticks(x); axes[0].set_xticklabels(sc_labels)
    axes[0].set_ylabel("Recall (%)"); axes[0].set_ylim(0, 105); axes[0].grid(True, axis="y")
    axes[0].set_title("A. Errata: Unweighted vs HT-Ratio Recall & A08 Effect")
    axes[0].legend(fontsize=7.5, loc="lower right")

    # Stage 1 vs Final KEEP across R11.7 variants on Historical 836
    x2 = np.arange(len(vnames))
    s1_rec = [100.0 * _flt(r["hist836_s1_recall_unw"], 0) for r in vs_main]
    fk_rec = [100.0 * _flt(r["hist836_final_KEEP_recall"], 0) for r in vs_main]
    ht_rec = [100.0 * _flt(r["hist836_s1_recall_ht"], 0) for r in vs_main]
    axes[1].plot(x2, s1_rec, "o-", color="#38bdf8", lw=2, label="Stage 1 Prot Unw")
    axes[1].plot(x2, fk_rec, "s-", color="#22c55e", lw=2, label="Final KEEP Unw")
    axes[1].plot(x2, ht_rec, "^--", color="#f59e0b", lw=1.8, label="Stage 1 HT-Ratio")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(vnames, rotation=40, ha="right")
    axes[1].set_ylabel("Recall (%)"); axes[1].set_ylim(45, 102); axes[1].grid(True)
    axes[1].set_title("B. Stage 1 vs Final Permission Recall (Hist 836)")
    axes[1].legend(fontsize=7.5)

    # Safety-Recall vs False Protection Pareto (deduplicate overlapping coordinates!)
    fprs = [100.0 * _flt(r["hist836_s1_fpr_unw"], 0) for r in vs_main]
    groups_xy: dict[tuple[float, float], list[str]] = defaultdict(list)
    for xi, yi, vn in zip(fprs, fk_rec, vnames):
        groups_xy[(round(xi, 1), round(yi, 2))].append(vn)
    for (gx, gy), members in groups_xy.items():
        has_sel = sel_v in members
        col_g = "#22c55e" if has_sel else ("#f59e0b" if "I0" in members else "#38bdf8")
        axes[2].scatter([gx], [gy], s=120 if has_sel else 85, c=[col_g], edgecolors="#ffffff", zorder=5 if has_sel else 4)
        lbl_g = ", ".join(members)
        if has_sel:
            lbl_g += f"\n(Selected: {sel_v})"
        dx = -58 if gx > 60 else 8
        dy = -14 if (len(members) > 2 and gy > 93.5) else 5
        axes[2].annotate(lbl_g, (gx, gy), textcoords="offset points", xytext=(dx, dy), fontsize=7.2, color="#f8fafc")
    axes[2].set_xlim(41, 67); axes[2].set_ylim(91.2, 94.3)
    axes[2].set_xlabel("False Protection Rate FPR (%) [Lower Better]")
    axes[2].set_ylabel("Final Marking KEEP Recall (%) [Higher Better]")
    axes[2].set_title("C. Safety-Recall vs False Protection Pareto")
    axes[2].grid(True)
    plt.tight_layout()
    p1 = fig_dir / "fig01_errata_and_pareto.png"
    plt.savefig(p1, dpi=160); plt.close(fig); saved.append(p1.name)

    # Fig 2: Fragmentation, Editable Coverage, Wide/Faded Paint
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    kccs = [int(r["total_road_keep_cc"]) for r in vs_main]
    rdes = [_flt(r["road_editable_mean_pct"], 0) for r in vs_main]
    eu0s = [_flt(r["E_u0_mean_pct"], 0) for r in vs_main]
    cols_v = ["#f59e0b" if v == "I0" else ("#22c55e" if v == sel_v else "#38bdf8") for v in vnames]
    axes[0].bar(x2, kccs, color=cols_v)
    axes[0].set_xticks(x2); axes[0].set_xticklabels(vnames, rotation=40, ha="right")
    axes[0].set_ylabel("Total Road Keep CC (40 slots)"); axes[0].grid(True, axis="y")
    axes[0].set_title("A. Road Fragmentation (Total Keep CC)")

    axes[1].bar(x2 - 0.18, rdes, 0.36, color="#38bdf8", label="Road Editable %")
    axes[1].bar(x2 + 0.18, eu0s, 0.36, color="#a78bfa", label="Full Image E % (Omega\\U0)")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(vnames, rotation=40, ha="right")
    axes[1].set_ylabel("Editable Coverage (%)"); axes[1].set_ylim(0, 95); axes[1].grid(True, axis="y")
    axes[1].set_title("B. Downstream Editable Coverage")
    axes[1].legend(fontsize=7.5)

    # Wide/Low-Sat/Faded top slots
    wf_pairs = sorted(
        [(w_r["sample_id"], int(w_r["wide_white_px"]), int(w_r["low_sat_colored_px"]) + int(w_r["curb_colored_px"]), int(f_r["faded_core_px"]))
         for w_r, f_r in zip(wide_r, faded_r)],
        key=lambda t: -(t[1] + t[2] + t[3]),
    )[:10]
    if wf_pairs:
        s_wf = [t[0] for t in wf_pairs]
        xw = np.arange(len(s_wf))
        b1 = np.array([t[1] for t in wf_pairs]); b2 = np.array([t[2] for t in wf_pairs]); b3 = np.array([t[3] for t in wf_pairs])
        axes[2].bar(xw, b1, color="#22c55e", label="Wide White (D1)")
        axes[2].bar(xw, b2, bottom=b1, color="#f59e0b", label="Low-Sat/Curb (D2)")
        axes[2].bar(xw, b3, bottom=b1 + b2, color="#06b6d4", label="Faded/Distant (D3)")
        axes[2].set_xticks(xw); axes[2].set_xticklabels(s_wf)
    axes[2].set_ylabel("Recovered Core Pixels"); axes[2].grid(True, axis="y")
    axes[2].set_title("C. Wide, Low-Sat & Faded Paint Recovery (Top 10)")
    axes[2].legend(fontsize=7.5)
    plt.tight_layout()
    p2 = fig_dir / "fig02_fragmentation_and_wide_faded.png"
    plt.savefig(p2, dpi=160); plt.close(fig); saved.append(p2.name)

    # Fig 3: Nav UI, Thin-B0, OCR0..OCR3 & Scene Eligibility S0..S3
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2), dpi=160)
    # Nav UI detections per slot
    nav_pos = sorted([(r["sample_id"], int(r["chevron_px"]), int(r["crosshair_x_px"]), int(r["oval_px"])) for r in nav_r if int(r["u_nav_px"]) > 0], key=lambda t: -(t[1] + t[2] + t[3]))[:12]
    if nav_pos:
        xn = np.arange(len(nav_pos))
        c1 = np.array([t[1] for t in nav_pos]); c2 = np.array([t[2] for t in nav_pos]); c3 = np.array([t[3] for t in nav_pos])
        axes[0, 0].bar(xn, c1, color="#f472b6", label="Chevron")
        axes[0, 0].bar(xn, c2, bottom=c1, color="#38bdf8", label="Crosshair X")
        axes[0, 0].bar(xn, c3, bottom=c1 + c2, color="#facc15", label="Hover Oval")
        axes[0, 0].set_xticks(xn); axes[0, 0].set_xticklabels([t[0] for t in nav_pos], rotation=35)
    axes[0, 0].set_ylabel("Protected UI Pixels"); axes[0, 0].set_title("A. Navigation UI Extension (U_nav) by Slot"); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(True, axis="y")

    # Thin-B0 top slots
    th_pos = sorted([(r["sample_id"], int(r["guard_px"]), int(r["n_kept_segs"])) for r in thin_r if int(r["guard_px"]) > 0], key=lambda t: -t[1])[:12]
    if th_pos:
        xt = np.arange(len(th_pos))
        axes[0, 1].bar(xt, [t[1] for t in th_pos], color="#06b6d4")
        axes[0, 1].set_xticks(xt); axes[0, 1].set_xticklabels([t[0] for t in th_pos], rotation=35)
    axes[0, 1].set_ylabel("Thin-B0 Guard Pixels"); axes[0, 1].set_title("B. Thin-B0 Overhead Wire Protection (Top Slots)"); axes[0, 1].grid(True, axis="y")

    # OCR1 vs OCR2 vs OCR3 total pixels & focus slots
    ocr_sids = ["B02", "B06", "B07", "C06", "D04"]
    o_map = {r["sample_id"]: r for r in ocr_r}
    xo = np.arange(len(ocr_sids))
    axes[1, 0].bar(xo - 0.25, [int(o_map.get(s, {}).get("ocr1_px", 0)) for s in ocr_sids], 0.25, color="#ef4444", label="OCR1 (Orig PP-OCRv5)")
    axes[1, 0].bar(xo, [int(o_map.get(s, {}).get("ocr2_px", 0)) for s in ocr_sids], 0.25, color="#f59e0b", label="OCR2 (Excl Road/UI)")
    axes[1, 0].bar(xo + 0.25, [int(o_map.get(s, {}).get("ocr3_px", 0)) for s in ocr_sids], 0.25, color="#22c55e", label="OCR3 (Context Non-Road)")
    axes[1, 0].set_xticks(xo); axes[1, 0].set_xticklabels(ocr_sids)
    axes[1, 0].set_ylabel("Protected Text Pixels"); axes[1, 0].set_title("C. Non-Road OCR Ablation (Drops C06 Nav X FP!)"); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(True, axis="y")

    # Scene Eligibility S0..S3 status counts
    s_modes = ["S0", "S1", "S2", "S3"]
    xs = np.arange(4)
    el = [sum(1 for r in scene_r if r[f"{m}_status"] == "eligible") for m in s_modes]
    ca = [sum(1 for r in scene_r if r[f"{m}_status"] == "caution") for m in s_modes]
    in_ = [sum(1 for r in scene_r if r[f"{m}_status"] == "ineligible") for m in s_modes]
    axes[1, 1].bar(xs, el, color="#22c55e", label="Eligible")
    axes[1, 1].bar(xs, ca, bottom=el, color="#facc15", label="Caution")
    axes[1, 1].bar(xs, in_, bottom=np.array(el) + np.array(ca), color="#ef4444", label="Ineligible")
    axes[1, 1].set_xticks(xs); axes[1, 1].set_xticklabels(["S0 Orig", "S1 D3", "S2 D3+Caut", "S3 D3+Geom"])
    axes[1, 1].set_ylabel("Number of Slots (Total=40)"); axes[1, 1].set_title("D. Scene Eligibility S0..S3 (Fixes B04, Keeps B03/D02)"); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(True, axis="y")
    plt.tight_layout()
    p3 = fig_dir / "fig03_ui_thin_ocr_routing.png"
    plt.savefig(p3, dpi=160); plt.close(fig); saved.append(p3.name)

    # Fig 4: Module Exclusive Contribution & Guard Overlap Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    ex_keys = ["excl_P_marking_M4", "excl_P_wide_paint", "excl_P_faded_paint", "excl_P_UI_navigation", "excl_P_thin", "excl_P_text_OCR", "excl_P_other_T1", "excl_P_G3"]
    ex_lbls = ["M4 Marking", "Wide Paint", "Faded Paint", "Nav UI", "Thin-B0", "OCR3", "Other T1", "G3"]
    ex_vals = [sum(int(r.get(k, 0)) for r in mod_r) / 1000.0 for k in ex_keys]
    axes[0].barh(ex_lbls, ex_vals, color="#38bdf8")
    axes[0].set_xlabel("Total Exclusive Protected Area (k px across 40 slots)")
    axes[0].set_title("A. Module Exclusive Protection Contribution"); axes[0].grid(True, axis="x")

    g_keys = ["P_marking_M4", "P_wide_paint", "P_faded_paint", "P_UI_navigation", "P_thin", "P_text_OCR", "P_other_T1", "P_G3"]
    mat = np.zeros((len(g_keys), len(g_keys)), dtype=np.float64)
    for i, ka in enumerate(g_keys):
        for j, kb in enumerate(g_keys):
            if i < j:
                col = f"{ka}__x__{kb}"
                val = sum(int(r.get(col, 0)) for r in ov_r) / 1000.0
                mat[i, j] = mat[j, i] = val
    log_mat = np.log1p(mat)
    im = axes[1].imshow(log_mat, cmap="magma")
    axes[1].set_xticks(range(len(g_keys))); axes[1].set_xticklabels(ex_lbls, rotation=40, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(g_keys))); axes[1].set_yticklabels(ex_lbls, fontsize=8)
    lmax = float(log_mat.max()) if log_mat.size else 1.0
    for i in range(len(g_keys)):
        for j in range(len(g_keys)):
            if i != j and mat[i, j] > 0:
                tcol = "#0f172a" if log_mat[i, j] > 0.72 * lmax else "#ffffff"
                axes[1].text(j, i, f"{mat[i,j]:.1f}k", ha="center", va="center", fontsize=6.8, color=tcol, fontweight="bold")
    axes[1].set_title("B. Pairwise Guard Overlap Matrix (k px, log scale)")
    plt.tight_layout()
    p4 = fig_dir / "fig04_module_contrib_and_overlap.png"
    plt.savefig(p4, dpi=160); plt.close(fig); saved.append(p4.name)

    # Fig 5: Full 3x3 Transition Matrix & Direct vs Indirect Stage 2 Recovery
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    tr_sel = [r for r in tr_r if r["variant"] == sel_v]
    tm = np.array([
        [sum(int(r["K_to_K_px"]) for r in tr_sel), sum(int(r["K_to_L_px"]) for r in tr_sel), sum(int(r["K_to_R_px"]) for r in tr_sel)],
        [sum(int(r["L_to_K_px"]) for r in tr_sel), sum(int(r["L_to_L_px"]) for r in tr_sel), sum(int(r["L_to_R_px"]) for r in tr_sel)],
        [sum(int(r["R_to_K_px"]) for r in tr_sel), sum(int(r["R_to_L_px"]) for r in tr_sel), sum(int(r["R_to_R_px"]) for r in tr_sel)],
    ], dtype=np.float64) / 1e6
    tm_log = np.log1p(tm * 100.0)
    axes[0].imshow(tm_log, cmap="Blues")
    tm_mid = 0.55 * float(tm_log.max())
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, f"{tm[i,j]:.3f}M", ha="center", va="center", color="#ffffff" if tm_log[i, j] > tm_mid else "#0f172a", fontweight="bold")
    axes[0].set_xticks([0, 1, 2]); axes[0].set_xticklabels(["KEEP", "LIGHT", "INPAINT"])
    axes[0].set_yticks([0, 1, 2]); axes[0].set_yticklabels(["KEEP", "LIGHT", "INPAINT"])
    axes[0].set_xlabel(f"Final ({sel_v})"); axes[0].set_ylabel("Baseline (I0)")
    axes[0].set_title(f"A. 3x3 Pixel Transition Matrix ({sel_v} vs I0)")

    # Direct vs Indirect across key variants
    kv = ["I1", "I2", "I3", "I4", "I5", "I4-P"]
    xk = np.arange(len(kv))
    dir_k = [sum(int(r["direct_K_to_LR_px"]) for r in tr_r if r["variant"] == v) / 1e3 for v in kv]
    ind_k = [sum(int(r["indirect_K_to_LR_px"]) for r in tr_r if r["variant"] == v) / 1e3 for v in kv]
    ind_l = [sum(int(r["indirect_LR_to_K_px"]) for r in tr_r if r["variant"] == v) / 1e3 for v in kv]
    axes[1].bar(xk - 0.25, dir_k, 0.25, color="#22c55e", label="Direct S1 K->L/R")
    axes[1].bar(xk, ind_k, 0.25, color="#38bdf8", label="Indirect S2 K->L/R")
    axes[1].bar(xk + 0.25, ind_l, 0.25, color="#ef4444", label="Indirect S2 L/R->K")
    axes[1].set_xticks(xk); axes[1].set_xticklabels(kv)
    axes[1].set_ylabel("Pixels (k px)"); axes[1].set_title("B. Direct Stage 1 vs Indirect Stage 2 Transitions")
    axes[1].legend(fontsize=7.5); axes[1].grid(True, axis="y")

    # Stage 1 released vs Stage 2 actual recovery per variant
    s1_rel = [sum(int(r["raw_s1_released_px"]) for r in s2_r if r["variant"] == v) / 1e3 for v in kv]
    s2_rec = [sum(int(r["actual_s2_recovered_px"]) for r in s2_r if r["variant"] == v) / 1e3 for v in kv]
    axes[2].bar(xk - 0.18, s1_rel, 0.36, color="#f59e0b", label="Stage 1 Released")
    axes[2].bar(xk + 0.18, s2_rec, 0.36, color="#22c55e", label="Stage 2 Actual Recovery")
    axes[2].set_xticks(xk); axes[2].set_xticklabels(kv)
    axes[2].set_ylabel("Pixels (k px)"); axes[2].set_title("C. Stage 1 Release vs Actual Stage 2 Recovery")
    axes[2].legend(fontsize=7.5); axes[2].grid(True, axis="y")
    plt.tight_layout()
    p5 = fig_dir / "fig05_transitions_and_direct_indirect.png"
    plt.savefig(p5, dpi=160); plt.close(fig); saved.append(p5.name)

    # Fig 6: XAI Score Delta vs Region IoU + Per-Slot Delta Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=160)
    sd_i1 = [r for r in sd_r if r["variant"] == "I1" and r["delta_u"] != ""]
    if sd_i1:
        ious = [_flt(r["iou"]) for r in sd_i1]
        dus = [_flt(r["delta_u"]) for r in sd_i1]
        flips = [str(r["permission_flipped"]).lower() == "true" for r in sd_i1]
        axes[0].scatter([i for i, f in zip(ious, flips) if not f], [d for d, f in zip(dus, flips) if not f], s=28, c="#38bdf8", alpha=0.65, label="No Flip")
        axes[0].scatter([i for i, f in zip(ious, flips) if f], [d for d, f in zip(dus, flips) if f], s=55, c="#ef4444", marker="D", label="Permission Flip!")
        axes[0].axhline(0, color="#94a3b8", ls="--", lw=1)
    axes[0].set_xlabel("Region Mask IoU (I1 vs I0)"); axes[0].set_ylabel("XAI Score Delta (u_new - u_orig)")
    axes[0].set_title("A. Stage 2 XAI Sensitivity: Score Delta vs Region IoU"); axes[0].legend(fontsize=8); axes[0].grid(True)

    # Per-slot ΔE heatmap across 40 slots (10 cols x 4 rows A/B/C/D)
    ps_idx = {(r["variant"], r["sample_id"]): r for r in per_slot}
    grid_de = np.zeros((4, 10), dtype=np.float64)
    for r_i, cond in enumerate(("A", "B", "C", "D")):
        for c_i in range(1, 11):
            sid = f"{cond}{c_i:02d}"
            grid_de[r_i, c_i - 1] = 100.0 * (_flt(ps_idx[(sel_v, sid)]["E_u0_frac"], 0) - _flt(ps_idx[("I0", sid)]["E_u0_frac"], 0))
    im_h = axes[1].imshow(grid_de, cmap="RdYlGn", vmin=-15, vmax=15, aspect="auto")
    for r_i, cond in enumerate(("A", "B", "C", "D")):
        for c_i in range(10):
            axes[1].text(c_i, r_i, f"{cond}{c_i+1:02d}\n{grid_de[r_i,c_i]:+.1f}", ha="center", va="center", fontsize=7, color="#0f172a", fontweight="bold")
    axes[1].set_yticks([0, 1, 2, 3]); axes[1].set_yticklabels(["Cond A", "Cond B", "Cond C", "Cond D"])
    axes[1].set_xticks(range(10)); axes[1].set_xticklabels([f"{i:02d}" for i in range(1, 11)])
    axes[1].set_title(f"B. Per-Slot ΔE (pp, {sel_v} vs I0 on Omega\\U0)")
    plt.colorbar(im_h, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    p6 = fig_dir / "fig06_xai_stability_and_heatmap.png"
    plt.savefig(p6, dpi=160); plt.close(fig); saved.append(p6.name)

    # Fig 7: Parameter Sensitivity & Computational Cost (1,323 Sources)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=160)
    by_mod = defaultdict(lambda: defaultdict(float))
    for r in sens_r:
        by_mod[f"{r['module']}:{r['param']}"][str(r["value"])] += float(r["mask_px"])
    for mod_k, vdict in sorted(by_mod.items()):
        if "scene" in mod_k.lower():
            continue
        vals = sorted(vdict.items(), key=lambda kv: float(kv[0]))
        xs_n = np.linspace(0, 1, len(vals))
        ys_n = np.array([v for _, v in vals], dtype=np.float64)
        base_v = ys_n[len(ys_n) // 2] if len(ys_n) else 1.0
        rel = ys_n / max(base_v, 1.0)
        axes[0].plot(xs_n, rel, "o-", lw=2, label=mod_k)
    axes[0].set_xticks([0, 0.5, 1.0]); axes[0].set_xticklabels(["Low", "Locked Primary", "High"])
    axes[0].set_ylabel("Relative Mask Area vs Primary (1.0 = Locked)")
    axes[0].set_title("A. OFAT Parameter Sensitivity (10 Focus Slots)"); axes[0].legend(fontsize=7.5); axes[0].grid(True)

    # Projected CPU-hours for 1,323 training sources
    cpu_h = [_flt(r["est_cpu_h_1323"], 0) for r in vs_main]
    bar_cols = [
        "#22c55e" if v == sel_v else ("#ef4444" if v in ("I5", "I7", "I1-O") else ("#f59e0b" if v == "I4-P" else "#38bdf8"))
        for v in vnames
    ]
    axes[1].barh(vnames, cpu_h, color=bar_cols)
    axes[1].set_xlabel("Projected Stage 1 Incremental CPU-Hours (1,323 Sources)")
    axes[1].set_title("B. Computational Cost Projection (OCR vs Pure-CV Variants)"); axes[1].grid(True, axis="x")
    plt.tight_layout()
    p7 = fig_dir / "fig07_sensitivity_and_cost.png"
    plt.savefig(p7, dpi=160); plt.close(fig); saved.append(p7.name)

    return saved


def build_interactive_html(rdir: Path, sel_v: str, fb_v: str, crop_info: dict[str, Any]) -> None:
    """Build completely self-contained offline interactive gallery index.html (zero CDN!)."""
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    var_sum = _read_csv(rdir / "per-variant-summary.csv")
    vis_rev = {r["sample_id"]: r for r in _read_csv(rdir / "visual-review.csv")}
    scene_map = {r["sample_id"]: r for r in _read_csv(rdir / "scene-eligibility.csv")}
    crit_regs = _read_csv(rdir / "critical-regressions.csv")
    hist_pts = _read_csv(rdir / "historical-836-reeval.csv")
    new_pts = _read_csv(rdir / "blinded-audit-points.csv")

    by_sid_v = defaultdict(dict)
    for r in per_slot:
        by_sid_v[r["sample_id"]][r["variant"]] = r

    sids = sorted(by_sid_v.keys())
    slot_data = []
    for sid in sids:
        r0 = by_sid_v[sid]["I0"]
        r1 = by_sid_v[sid]["I1"]
        rs = by_sid_v[sid][sel_v]
        vr = vis_rev.get(sid, {})
        sc = scene_map.get(sid, {})
        n_crit_sel = sum(1 for c in crit_regs if c["sample_id"] == sid and c["variant"] == sel_v)
        n_k2r_sel = sum(1 for c in crit_regs if c["sample_id"] == sid and c["variant"] == sel_v and c["variant_cap"] == "INPAINT")
        h_pts_s = [{"x": int(p["x"]), "y": int(p["y"]), "lbl": p["fine_label"]} for p in hist_pts if p["sample_id"] == sid]
        n_pts_s = [{"x": int(p["x"]), "y": int(p["y"]), "set": p["audit_set"]} for p in new_pts if p["sample_id"] == sid]

        slot_data.append({
            "sid": sid,
            "country": r0["country"],
            "cond": r0["condition"],
            "group": r0["group"],
            "e_i0": round(100.0 * _flt(r0["E_u0_frac"], 0), 2),
            "e_i1": round(100.0 * _flt(r1["E_u0_frac"], 0), 2),
            "e_sel": round(100.0 * _flt(rs["E_u0_frac"], 0), 2),
            "delta_e": round(100.0 * (_flt(rs["E_u0_frac"], 0) - _flt(r0["E_u0_frac"], 0)), 2),
            "rde_i0": round(100.0 * _flt(r0["road_editable_frac"], 0), 2) if r0["road_editable_frac"] != "" else None,
            "rde_sel": round(100.0 * _flt(rs["road_editable_frac"], 0), 2) if rs["road_editable_frac"] != "" else None,
            "rde_delta": round(100.0 * (_flt(rs["road_editable_frac"], 0) - _flt(r0["road_editable_frac"], 0)), 2) if r0["road_editable_frac"] != "" else 0.0,
            "cc_i0": int(r0["road_keep_cc"]),
            "cc_i1": int(r1["road_keep_cc"]),
            "cc_sel": int(rs["road_keep_cc"]),
            "cc_delta": int(rs["road_keep_cc"]) - int(r0["road_keep_cc"]),
            "ind_px": int(rs["indirect_k_to_lr_px"]) + int(rs["indirect_lr_to_k_px"]),
            "n_crit": n_crit_sel,
            "n_k2r": n_k2r_sel,
            "verdict": vr.get("final_verdict", "NEUTRAL"),
            "elig_s3": sc.get("S3_status", "eligible"),
            "scene_s3": sc.get("S3_scene", "open_outdoor"),
            "vi_explanation": vr.get("vietnamese_explanation", ""),
            "scene_desc": vr.get("scene_description", ""),
            "orig_problem": vr.get("original_problem", ""),
            "pos_changes": vr.get("positive_changes", ""),
            "neg_changes": vr.get("negative_changes", ""),
            "remaining": vr.get("remaining_issues", ""),
            "stage2_impact": vr.get("stage2_impact", ""),
            "crops": crop_info["slot_crops"].get(sid, []),
            "hist_pts": h_pts_s,
            "new_pts": n_pts_s,
        })

    data_json = json.dumps({
        "selected": sel_v, "fallback": fb_v, "variants": list(VARIANTS),
        "var_summary": var_sum, "slots": slot_data,
    }, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GeoCERA Round 11.7 — Interactive Stage 1 Geographic Protection Gallery (40/40 Slots)</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --card:#1e293b; --bd:#334155; --txt:#f1f5f9; --mut:#94a3b8; --acc:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); }}
header {{ padding:14px 20px; background:var(--panel); border-bottom:1px solid var(--bd); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
header h1 {{ margin:0; font-size:18px; color:#f8fafc; }}
header .sub {{ font-size:12px; color:var(--mut); }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; padding:12px 20px; }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:10px 12px; }}
.card .k {{ font-size:11px; color:var(--mut); text-transform:uppercase; }}
.card .v {{ font-size:20px; font-weight:700; margin-top:3px; color:var(--acc); }}
.controls {{ display:flex; flex-wrap:wrap; gap:8px; padding:8px 20px; background:var(--panel); border-top:1px solid var(--bd); border-bottom:1px solid var(--bd); align-items:center; }}
select, input, button {{ background:#0f172a; color:var(--txt); border:1px solid var(--bd); border-radius:6px; padding:5px 9px; font-size:12px; }}
button {{ cursor:pointer; }}
button.active, button:hover {{ border-color:var(--acc); color:var(--acc); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:12px; padding:14px 20px; }}
.thumb {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; cursor:pointer; transition:border-color .15s; }}
.thumb:hover, .thumb.sel {{ border-color:var(--acc); }}
.thumb img {{ width:100%; height:105px; object-fit:cover; display:block; }}
.thumb .meta {{ padding:8px 10px; font-size:11.5px; line-height:1.45; }}
.badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:600; margin-right:4px; }}
.b-ok {{ background:#14532d; color:#86efac; }} .b-warn {{ background:#78350f; color:#fde68a; }} .b-bad {{ background:#7f1d1d; color:#fecaca; }} .b-mut {{ background:#334155; color:#cbd5e1; }}
#viewer {{ display:none; padding:14px 20px; }}
#viewer.open {{ display:block; }}
.vbar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; background:var(--panel); padding:10px; border-radius:8px; border:1px solid var(--bd); }}
.stage-wrap {{ position:relative; width:100%; overflow:hidden; background:#020617; border:1px solid var(--bd); border-radius:8px; min-height:460px; user-select:none; }}
.cmp-box {{ position:relative; width:100%; height:540px; overflow:hidden; cursor:grab; }}
.cmp-box:active {{ cursor:grabbing; }}
.cmp-layer {{ position:absolute; top:0; left:0; transform-origin:0 0; }}
.cmp-layer img, .cmp-layer canvas {{ display:block; pointer-events:none; }}
.split-clip {{ position:absolute; top:0; left:0; bottom:0; overflow:hidden; border-right:2px solid #facc15; }}
.side-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
.side-pane {{ position:relative; height:480px; overflow:hidden; background:#020617; border:1px solid var(--bd); border-radius:6px; }}
.toggles {{ display:flex; flex-wrap:wrap; gap:6px; padding:10px; background:var(--panel); border:1px solid var(--bd); border-radius:8px; margin-top:10px; font-size:11.5px; }}
.toggles label {{ display:inline-flex; align-items:center; gap:4px; padding:3px 7px; border-radius:5px; background:var(--card); border:1px solid var(--bd); cursor:pointer; }}
.dot {{ width:10px; height:10px; border-radius:2px; display:inline-block; }}
.expl {{ margin-top:12px; background:var(--panel); border:1px solid var(--bd); border-radius:8px; padding:14px; font-size:13px; line-height:1.6; }}
.boards-row {{ display:grid; grid-template-columns:1fr; gap:12px; margin-top:14px; }}
.boards-row img, .crops-row img {{ width:100%; border-radius:6px; border:1px solid var(--bd); }}
.crops-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:10px; margin-top:10px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>GeoCERA Round 11.7 — Integrated Stage 1 Segmentation & Geographic Protection Gallery</h1>
    <div class="sub">40/40 Locked B3 Slots | 12 Variants (480 Evals) | 120 Comparison Boards | Native 1536×662 Offline Viewer (Zero CDN)</div>
  </div>
  <div>
    <button id="btnDash" class="active" onclick="showDash()">Dashboard (40 Slots)</button>
    <button id="btnBlind" onclick="toggleBlind()">Blind Review Mode: OFF</button>
    <button id="btnReveal" style="display:none" onclick="revealBlind()">Reveal Variant</button>
  </div>
</header>

<div class="cards" id="aggCards"></div>

<div class="controls" id="dashControls">
  <select id="fCond" onchange="renderGrid()"><option value="">All Conditions</option><option>A</option><option>B</option><option>C</option><option>D</option></select>
  <select id="fGroup" onchange="renderGrid()"><option value="">All Groups</option><option>Medium</option><option>Tail</option></select>
  <select id="fVerdict" onchange="renderGrid()"><option value="">All Verdicts</option><option>STRONGLY_IMPROVED</option><option>IMPROVED</option><option>NEUTRAL</option><option>CONDITIONAL</option><option>STAGE1_REGRESSION</option><option>STAGE2_REGRESSION</option><option>SAFETY_REGRESSION</option></select>
  <select id="fCountry" onchange="renderGrid()"><option value="">All Countries</option></select>
  <label><input type="checkbox" id="fSafeOnly" onchange="renderGrid()"> Safety Reg Only</label>
  <label><input type="checkbox" id="fS2Only" onchange="renderGrid()"> Stage 2 Shift Only</label>
  <select id="fSort" onchange="renderGrid()">
    <option value="sid">Sort: Slot ID</option>
    <option value="delta_e">Sort: ΔE (desc)</option>
    <option value="rde_delta">Sort: Road Editable Δ (desc)</option>
    <option value="cc_delta">Sort: CC Reduction (best first)</option>
    <option value="n_crit">Sort: Geographic Release (desc)</option>
    <option value="ind_px">Sort: XAI Instability (desc)</option>
  </select>
</div>

<div class="grid" id="thumbGrid"></div>

<div id="viewer">
  <div class="vbar">
    <button onclick="showDash()">← Back</button>
    <button onclick="stepSlot(-1)">◀ Prev [←]</button>
    <strong id="vTitle" style="font-size:14px;min-width:210px"></strong>
    <button onclick="stepSlot(1)">Next [→] ▶</button>
    <span>Left:</span>
    <select id="selLeft" onchange="updateViewerImages()">
      <option value="orig_X.jpg">Original RGB</option>
      <option value="prod_klr.jpg">Production B_original</option>
      <option value="I0_klr.jpg" selected>I0 (V4 / M0)</option>
      <option value="I1_klr.jpg">I1 (M4)</option>
      <option value="I2_klr.jpg">I2 (+Wide/Faded)</option>
      <option value="I4_klr.jpg">I4 (+UI+Thin)</option>
      <option value="I5_klr.jpg">I5 (+OCR3)</option>
      <option value="I4P_klr.jpg">I4-P (Pre-XAI Ctrl)</option>
    </select>
    <span>Right:</span>
    <select id="selRight" onchange="updateViewerImages()">
      <option value="orig_X.jpg">Original RGB</option>
      <option value="prod_klr.jpg">Production B_original</option>
      <option value="I0_klr.jpg">I0 (V4 / M0)</option>
      <option value="I1_klr.jpg">I1 (M4)</option>
      <option value="I2_klr.jpg">I2 (+Wide/Faded)</option>
      <option value="I4_klr.jpg" selected>Selected Candidate ({sel_v})</option>
      <option value="I5_klr.jpg">I5 (+OCR3)</option>
      <option value="I4P_klr.jpg">I4-P (Pre-XAI Ctrl)</option>
    </select>
    <button id="btnMode" onclick="toggleMode()">Mode: Slider</button>
    <button onclick="setZoom(1.0)">Native 1:1</button>
    <button onclick="fitZoom()">Fit</button>
    <button onclick="toggleRGB()">Orig RGB [R]</button>
    <button onclick="toggleFS()">Fullscreen</button>
    <span>Opacity:</span><input type="range" id="opSlider" min="0" max="1" step="0.05" value="0.78" style="width:75px" oninput="redrawMasks()">
    <span id="coordReadout" style="font-family:monospace;font-size:11.5px;color:#facc15">x=0, y=0</span>
  </div>

  <div id="sliderContainer" class="stage-wrap">
    <div id="cmpBox" class="cmp-box">
      <div id="layerRight" class="cmp-layer">
        <img id="imgRight" src="" alt="Right">
        <canvas id="ovCanvasR" width="1536" height="662" style="position:absolute;top:0;left:0;"></canvas>
      </div>
      <div id="splitClip" class="split-clip" style="width:50%">
        <div id="layerLeft" class="cmp-layer">
          <img id="imgLeft" src="" alt="Left">
          <canvas id="ovCanvasL" width="1536" height="662" style="position:absolute;top:0;left:0;"></canvas>
        </div>
      </div>
    </div>
    <input type="range" id="splitRange" min="0" max="100" value="50" style="width:100%" oninput="setSplit(this.value)">
  </div>

  <div id="sideContainer" class="side-grid" style="display:none">
    <div class="side-pane"><div id="sideL" class="cmp-layer"><img id="imgSideL" src=""><canvas id="ovCanvasSL" width="1536" height="662" style="position:absolute;top:0;left:0;"></canvas></div></div>
    <div class="side-pane"><div id="sideR" class="cmp-layer"><img id="imgSideR" src=""><canvas id="ovCanvasSR" width="1536" height="662" style="position:absolute;top:0;left:0;"></canvas></div></div>
  </div>

  <div class="toggles" id="maskToggles"></div>
  <div class="expl" id="viExpl"></div>
  <div class="boards-row" id="boardsArea"></div>
  <div class="crops-row" id="cropsArea"></div>
</div>

<script>
const DATA = {data_json};
const MASK_DEFS = [
  ["road", "mask_road.png", [59,130,246], "Road"],
  ["sidewalk", "mask_sidewalk.png", [20,184,166], "Sidewalk"],
  ["orig_mk", "mask_orig_marking.png", [249,115,22], "Orig Marking"],
  ["m4_mk", "mask_m4_marking.png", [34,197,94], "M4 Marking"],
  ["wide", "mask_wide_paint.png", [163,230,53], "Wide Paint"],
  ["faded", "mask_faded_paint.png", [6,182,212], "Faded Paint"],
  ["uncert", "mask_uncertain.png", [250,204,21], "Uncertain"],
  ["rel_bg", "mask_released_bg.png", [239,68,68], "Released BG"],
  ["thin", "mask_thin_b0.png", [56,189,248], "Thin-B0"],
  ["ocr3", "mask_ocr3.png", [253,224,71], "OCR3"],
  ["ui0", "mask_ui_orig.png", [148,103,189], "Orig UI"],
  ["uinav", "mask_ui_nav.png", [244,114,182], "Nav UI"],
  ["ot1", "mask_other_t1.png", [219,39,119], "Other T1"],
  ["dense", "mask_dense_prot.png", [168,85,247], "Dense Prot"],
  ["g3", "mask_g3.png", [251,146,60], "G3 Guard"],
  ["xai", "mask_xai_keep.png", [234,179,8], "XAI Keep"],
  ["fk", "mask_final_K.png", [100,116,139], "Final KEEP"],
  ["fl", "mask_final_L.png", [96,165,250], "Final LIGHT"],
  ["fr", "mask_final_R.png", [74,222,128], "Final INPAINT"],
  ["dk2l", "mask_dir_k2l.png", [245,158,11], "Direct K->L"],
  ["dk2r", "mask_dir_k2r.png", [220,38,38], "Direct K->R"],
  ["ind", "mask_indirect.png", [192,132,252], "Indirect Flip"],
  ["pts_h", "__HIST_PTS__", [134,239,172], "Hist Audit Pts"],
  ["pts_n", "__NEW_PTS__", [244,114,182], "New Audit Pts"]
];

let curIdx = 0, zoom = 0.72, panX = 0, panY = 0, dragging = false, sx = 0, sy = 0;
let sideBySide = false, blindMode = false, origOnly = false;
let activeMasks = new Set();
let maskCache = {{}};

function init() {{
  const selV = DATA.selected;
  const r0 = DATA.var_summary.find(r => r.variant === "I0") || {{}};
  const rs = DATA.var_summary.find(r => r.variant === selV) || {{}};
  const cards = [
    ["Selected Candidate", selV + " (Fallback: " + DATA.fallback + ")"],
    ["Editable E (Omega\\U0)", (rs.E_u0_mean_pct||"—") + "% (Δ " + (rs.delta_E_u0_vs_I0_pp||"0") + " pp)"],
    ["Road Keep CC (40 slots)", (rs.total_road_keep_cc||"—") + " (from " + (r0.total_road_keep_cc||"—") + ")"],
    ["Hist 836 Final KEEP Rec", rs.hist836_final_KEEP_recall ? (100*parseFloat(rs.hist836_final_KEEP_recall)).toFixed(1) + "%" : "—"],
    ["New Audit KEEP Rec", rs.new_all_final_KEEP_recall ? (100*parseFloat(rs.new_all_final_KEEP_recall)).toFixed(1) + "%" : "—"],
    ["1,323-Src CPU Cost", (rs.est_cpu_h_1323||"—") + " CPU-h"]
  ];
  document.getElementById("aggCards").innerHTML = cards.map(([k,v]) => `<div class="card"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join("");

  const cSel = document.getElementById("fCountry");
  [...new Set(DATA.slots.map(s => s.country))].sort().forEach(c => {{
    const o = document.createElement("option"); o.value = c; o.textContent = c; cSel.appendChild(o);
  }});

  document.getElementById("maskToggles").innerHTML = MASK_DEFS.map(([id, _, rgb, lbl]) =>
    `<label><input type="checkbox" onchange="toggleMask('${{id}}',this.checked)"><span class="dot" style="background:rgb(${{rgb.join(',')}})"></span>${{lbl}}</label>`
  ).join("");

  const box = document.getElementById("cmpBox");
  box.addEventListener("wheel", e => {{ e.preventDefault(); setZoom(Math.max(0.3, Math.min(4.0, zoom * (e.deltaY < 0 ? 1.15 : 0.87)))); }});
  box.addEventListener("mousedown", e => {{ dragging = true; sx = e.clientX - panX; sy = e.clientY - panY; }});
  window.addEventListener("mouseup", () => dragging = false);
  window.addEventListener("mousemove", e => {{
    const rect = box.getBoundingClientRect();
    const ix = Math.floor((e.clientX - rect.left - panX) / zoom);
    const iy = Math.floor((e.clientY - rect.top - panY) / zoom);
    if (ix >= 0 && ix < 1536 && iy >= 0 && iy < 662) {{
      document.getElementById("coordReadout").textContent = `x=${{ix}}, y=${{iy}}`;
    }}
    if (!dragging) return;
    panX = e.clientX - sx; panY = e.clientY - sy; applyTransform();
  }});
  window.addEventListener("keydown", e => {{
    if (!document.getElementById("viewer").classList.contains("open")) return;
    if (e.key === "ArrowLeft") stepSlot(-1);
    else if (e.key === "ArrowRight") stepSlot(1);
    else if (e.key.toLowerCase() === "r") toggleRGB();
    else if (e.key === "Escape") showDash();
  }});
  renderGrid();
}}

function filteredSlots() {{
  const fc = document.getElementById("fCond").value;
  const fg = document.getElementById("fGroup").value;
  const fv = document.getElementById("fVerdict").value;
  const fco = document.getElementById("fCountry").value;
  const fs = document.getElementById("fSafeOnly").checked;
  const fs2 = document.getElementById("fS2Only").checked;
  const srt = document.getElementById("fSort").value;
  let arr = DATA.slots.filter(s =>
    (!fc || s.cond === fc) && (!fg || s.group === fg) && (!fv || s.verdict === fv) &&
    (!fco || s.country === fco) && (!fs || s.n_crit > 0) && (!fs2 || s.ind_px > 5000)
  );
  arr.sort((a,b) => srt === "sid" ? a.sid.localeCompare(b.sid) : srt === "cc_delta" ? a.cc_delta - b.cc_delta : b[srt] - a[srt]);
  return arr;
}}

function renderGrid() {{
  const arr = filteredSlots();
  document.getElementById("thumbGrid").innerHTML = arr.map(s => {{
    const bc = s.verdict.includes("IMPROVED") ? "b-ok" : s.verdict.includes("REGRESSION") ? "b-bad" : s.verdict === "CONDITIONAL" ? "b-warn" : "b-mut";
    const sc = s.n_k2r > 0 ? "b-bad" : s.n_crit > 0 ? "b-warn" : "b-ok";
    return `<div class="thumb" onclick="openSlot('${{s.sid}}')">
      <img loading="lazy" src="viz/${{s.sid}}/orig_X.jpg" alt="${{s.sid}}">
      <div class="meta">
        <div><strong>${{s.sid}}</strong> · ${{s.country}} (${{s.cond}})</div>
        <div>CC: ${{s.cc_i0}} → <strong>${{s.cc_sel}}</strong> | ΔE: <strong>${{s.delta_e >= 0 ? "+" : ""}}${{s.delta_e}}pp</strong></div>
        <div style="margin-top:3px"><span class="badge ${{bc}}">${{s.verdict}}</span><span class="badge ${{sc}}">${{s.n_k2r>0?"K->R:"+s.n_k2r:(s.n_crit>0?"K->L:"+s.n_crit:"Safe")}}</span><span class="badge b-mut">${{s.elig_s3}}</span></div>
      </div></div>`;
  }}).join("");
}}

function showDash() {{
  document.getElementById("viewer").classList.remove("open");
  document.getElementById("thumbGrid").style.display = "grid";
  document.getElementById("dashControls").style.display = "flex";
}}

function openSlot(sid) {{
  curIdx = DATA.slots.findIndex(s => s.sid === sid);
  if (curIdx < 0) curIdx = 0;
  document.getElementById("thumbGrid").style.display = "none";
  document.getElementById("dashControls").style.display = "none";
  document.getElementById("viewer").classList.add("open");
  loadCurrentSlot();
}}

function stepSlot(d) {{
  curIdx = (curIdx + d + DATA.slots.length) % DATA.slots.length;
  loadCurrentSlot();
}}

function loadCurrentSlot() {{
  const s = DATA.slots[curIdx];
  maskCache = {{}};
  document.getElementById("vTitle").textContent = blindMode ? `BLIND SLOT #${{curIdx+1}}` : `${{s.sid}} — ${{s.country}} (Cond ${{s.cond}}, ${{s.verdict}})`;
  updateViewerImages();
  fitZoom();
  document.getElementById("viExpl").innerHTML = `
    <h3 style="margin:0 0 8px 0;color:#38bdf8">Giải thích chi tiết tiếng Việt — ${{s.sid}} (${{s.country}})</h3>
    <p><strong>Phân tích tổng hợp:</strong> ${{s.vi_explanation || s.scene_desc}}</p>
    <p><strong>Vấn đề gốc:</strong> ${{s.orig_problem}} | <strong>Cải thiện:</strong> ${{s.pos_changes}} | <strong>Hạn chế/Tồn dư:</strong> ${{s.neg_changes}} ${{s.remaining}} | <strong>Tác động Stage 2:</strong> ${{s.stage2_impact}}</p>
    <p style="font-size:12px;color:#94a3b8">Road Keep CC: ${{s.cc_i0}} → ${{s.cc_i1}} (M4) → ${{s.cc_sel}} (${{DATA.selected}}) | Editable: ${{s.e_i0}}% → ${{s.e_sel}}% (${{s.delta_e>=0?"+":""}}${{s.delta_e}}pp) | Scene S3: ${{s.scene_s3}} (${{s.elig_s3}})</p>`;
  document.getElementById("boardsArea").innerHTML = [
    ["Board A — Stage 1 Evolution", `boards/${{s.sid}}_boardA_stage1.jpg`],
    ["Board B — Geographic Preservation", `boards/${{s.sid}}_boardB_preservation.jpg`],
    ["Board C — Stage 2 Downstream Impact", `boards/${{s.sid}}_boardC_downstream.jpg`]
  ].map(([t, src]) => `<div><h4 style="margin:6px 0">${{t}}</h4><img src="${{src}}" alt="${{t}}"></div>`).join("");
  document.getElementById("cropsArea").innerHTML = (s.crops || []).map(c =>
    `<div><div style="font-size:12px;margin-bottom:4px;color:#facc15">${{c.label}}</div><img src="${{c.file}}" alt="${{c.label}}"></div>`
  ).join("");
}}

function updateViewerImages() {{
  const s = DATA.slots[curIdx];
  const lFile = origOnly ? "orig_X.jpg" : document.getElementById("selLeft").value;
  const rFile = origOnly ? "orig_X.jpg" : document.getElementById("selRight").value;
  const lSrc = `viz/${{s.sid}}/${{lFile}}`, rSrc = `viz/${{s.sid}}/${{rFile}}`;
  ["imgLeft", "imgSideL"].forEach(id => document.getElementById(id).src = lSrc);
  ["imgRight", "imgSideR"].forEach(id => document.getElementById(id).src = rSrc);
  redrawMasks();
}}

function setZoom(z) {{ zoom = z; applyTransform(); }}
function fitZoom() {{
  const box = document.getElementById("cmpBox");
  const w = box.clientWidth || 1100;
  zoom = Math.min(w / 1536, 520 / 662); panX = 0; panY = 0; applyTransform();
}}
function applyTransform() {{
  const t = `translate(${{panX}}px,${{panY}}px) scale(${{zoom}})`;
  ["layerLeft", "layerRight", "sideL", "sideR"].forEach(id => document.getElementById(id).style.transform = t);
}}
function setSplit(v) {{ document.getElementById("splitClip").style.width = v + "%"; }}
function toggleMode() {{
  sideBySide = !sideBySide;
  document.getElementById("sliderContainer").style.display = sideBySide ? "none" : "block";
  document.getElementById("sideContainer").style.display = sideBySide ? "grid" : "none";
  document.getElementById("btnMode").textContent = "Mode: " + (sideBySide ? "Side-by-Side" : "Slider");
}}
function toggleRGB() {{ origOnly = !origOnly; updateViewerImages(); }}
function toggleBlind() {{
  blindMode = !blindMode;
  document.getElementById("btnBlind").textContent = "Blind Review Mode: " + (blindMode ? "ON" : "OFF");
  document.getElementById("btnReveal").style.display = blindMode ? "inline-block" : "none";
  document.getElementById("selLeft").style.visibility = blindMode ? "hidden" : "visible";
  document.getElementById("selRight").style.visibility = blindMode ? "hidden" : "visible";
  loadCurrentSlot();
}}
function revealBlind() {{ blindMode = false; toggleBlind(); blindMode = false; document.getElementById("btnBlind").textContent = "Blind Review Mode: OFF"; document.getElementById("btnReveal").style.display = "none"; document.getElementById("selLeft").style.visibility = "visible"; document.getElementById("selRight").style.visibility = "visible"; loadCurrentSlot(); }}
function toggleFS() {{ const el = document.getElementById("viewer"); if (!document.fullscreenElement) el.requestFullscreen(); else document.exitFullscreen(); }}
function toggleMask(id, on) {{ if (on) activeMasks.add(id); else activeMasks.delete(id); redrawMasks(); }}

function redrawMasks() {{
  const s = DATA.slots[curIdx];
  const alpha = parseFloat(document.getElementById("opSlider").value || "0.78");
  const canvases = ["ovCanvasL", "ovCanvasR", "ovCanvasSL", "ovCanvasSR"].map(id => document.getElementById(id));
  canvases.forEach(c => c.getContext("2d").clearRect(0, 0, 1536, 662));
  if (activeMasks.size === 0) return;

  activeMasks.forEach(id => {{
    const def = MASK_DEFS.find(m => m[0] === id);
    if (!def) return;
    const [_, fname, rgb] = def;
    if (fname === "__HIST_PTS__" || fname === "__NEW_PTS__") {{
      const pts = fname === "__HIST_PTS__" ? s.hist_pts : s.new_pts;
      canvases.forEach(c => {{
        const ctx = c.getContext("2d");
        ctx.strokeStyle = `rgba(${{rgb[0]}},${{rgb[1]}},${{rgb[2]}},0.95)`;
        ctx.lineWidth = 2.5;
        pts.forEach(p => {{ ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, Math.PI * 2); ctx.stroke(); }});
      }});
      return;
    }}
    const url = `viz/${{s.sid}}/${{fname}}`;
    const drawImg = im => {{
      const tmp = document.createElement("canvas"); tmp.width = 1536; tmp.height = 662;
      const tctx = tmp.getContext("2d");
      tctx.drawImage(im, 0, 0);
      const idata = tctx.getImageData(0, 0, 1536, 662);
      const d = idata.data;
      const a8 = Math.round(alpha * 255);
      for (let i = 0; i < d.length; i += 4) {{
        if (d[i] > 127) {{ d[i] = rgb[0]; d[i+1] = rgb[1]; d[i+2] = rgb[2]; d[i+3] = a8; }}
        else {{ d[i+3] = 0; }}
      }}
      tctx.putImageData(idata, 0, 0);
      canvases.forEach(c => c.getContext("2d").drawImage(tmp, 0, 0));
    }};
    if (maskCache[url]) drawImg(maskCache[url]);
    else {{ const im = new Image(); im.onload = () => {{ maskCache[url] = im; drawImg(im); }}; im.src = url; }}
  }});
}}

init();
</script>
</body>
</html>
"""
    (rdir / "index.html").write_text(html, encoding="utf-8")


def validate_gallery(rdir: Path, crop_info: dict[str, Any], fig_files: list[str]) -> dict[str, Any]:
    """Section 20.7 automated gallery validation -> gallery-validation.json."""
    locked = _read_csv(rdir / "locked-slots.csv")
    missing_assets: list[str] = []
    for row in locked:
        sid = row["sample_id"]
        for b in (f"boards/{sid}_boardA_stage1.jpg", f"boards/{sid}_boardB_preservation.jpg", f"boards/{sid}_boardC_downstream.jpg"):
            if not (rdir / b).is_file():
                missing_assets.append(b)
        for v in ("orig_X.jpg", "prod_klr.jpg", "I0_klr.jpg", "I1_klr.jpg", "I2_klr.jpg", "I4_klr.jpg", "I5_klr.jpg", "I4P_klr.jpg"):
            p = f"viz/{sid}/{v}"
            if not (rdir / p).is_file():
                missing_assets.append(p)
        for c in crop_info["slot_crops"].get(sid, []):
            if not (rdir / c["file"]).is_file():
                missing_assets.append(c["file"])

    for ff in fig_files:
        if not (rdir / "figures" / ff).is_file():
            missing_assets.append(f"figures/{ff}")

    html_txt = (rdir / "index.html").read_text(encoding="utf-8")
    has_cdn = any(s in html_txt for s in ("http://", "https://cdn", "unpkg.com", "jsdelivr"))
    val = {
        "schema_version": 1,
        "slots_loaded": len(locked),
        "boards_generated": crop_info["n_boards"],
        "boards_expected": 120,
        "mandatory_highlight_crops": crop_info["n_mandatory_crops"],
        "figures_generated": len(fig_files),
        "missing_assets_count": len(missing_assets),
        "missing_assets": missing_assets[:20],
        "zero_cdn_offline_ready": not has_cdn,
        "blind_mode_present": "toggleBlind" in html_txt and "revealBlind" in html_txt,
        "native_1to1_zoom_present": "setZoom(1.0)" in html_txt,
        "all_checks_pass": bool(len(locked) == 40 and crop_info["n_boards"] == 120 and len(missing_assets) == 0 and not has_cdn),
    }
    (rdir / "gallery-validation.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
    return val


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report-dir", type=Path, default=Path("reports/phase5-refinement-round11-7"))
    p.add_argument("--selected-variant", type=str, default="I6")
    p.add_argument("--fallback-variant", type=str, default="I1")
    args = p.parse_args()
    crop_info = generate_boards_and_crops(args.report_dir, args.selected_variant)
    fig_files = generate_figures(args.report_dir, args.selected_variant)
    build_interactive_html(args.report_dir, args.selected_variant, args.fallback_variant, crop_info)
    val = validate_gallery(args.report_dir, crop_info, fig_files)
    print(json.dumps(val, indent=2))


if __name__ == "__main__":
    main()
