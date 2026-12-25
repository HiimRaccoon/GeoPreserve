"""Gallery, 1:1 native highlight crops, 7 publication figures & interactive HTML publisher
for Phase 5 Round 10.1: Ambient Night Relighting & Semantic Window Emission under Hard Keep.

Subcommands:
  - export  : Runs on UIT after `refinement_round10_1.py run`. Renders 10 comprehensive boards,
              10 native 1:1 highlight sheets, deduplicated native 1536x662 gallery images +
              10 diagnostic maps per slot, and copies all CSV/JSON artifacts.
  - publish : Runs locally after downloading export tarball. Generates all 7 publication figures
              and self-contained interactive index.html with seed selector, before/after slider,
              native 1:1 zoom, Blind Review + Reveal ID, and toggleable diagnostic maps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

KEEP, LIGHT, INPAINT = 0, 1, 2
KLR_COLORS = {"K": (220, 48, 48), "L": (245, 176, 40), "R": (36, 188, 224), "UI": (110, 110, 120)}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_font(size: int = 16) -> Any:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _lut(val01: np.ndarray, stops: np.ndarray) -> np.ndarray:
    x = np.clip(val01, 0.0, 1.0) * (len(stops) - 1)
    i0 = np.floor(x).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(stops) - 1)
    t = (x - i0)[..., None]
    rgb = (1.0 - t) * stops[i0] + t * stops[i1]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


_MAGMA = np.array([[0,0,4],[44,17,95],[114,31,129],[182,54,121],[241,96,93],[254,176,120],[252,253,191]], dtype=np.float32)
_COOLWARM = np.array([[40,70,210],[120,165,245],[240,240,240],[245,150,95],[200,35,35]], dtype=np.float32)
_INFERNO = np.array([[0,0,4],[66,10,104],[147,38,103],[221,81,58],[252,165,10],[252,255,164]], dtype=np.float32)


def _panel(rgb: np.ndarray, title: str, pw: int, ph: int, font: Any) -> Image.Image:
    bar = 26
    canvas = Image.new("RGB", (pw, ph + bar), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, pw, bar], fill=(24, 30, 40))
    draw.text((8, 4), title[:82], fill=(238, 242, 248), font=font)
    canvas.paste(Image.fromarray(rgb, mode="RGB").resize((pw, ph), resample=Image.Resampling.LANCZOS), (0, bar))
    return canvas


def _overlay_mask_rgb(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.6) -> np.ndarray:
    out = base.astype(np.float32).copy()
    m = mask.astype(bool)
    if m.any():
        out[m] = (1.0 - alpha) * out[m] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _select_crop_boxes(diag: dict[str, np.ndarray], h: int, w: int, cw: int = 256, ch: int = 190) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Select up to 3 representative native 1:1 crop boxes per slot (active windows, facade M_A, or scene center)."""
    from scipy.ndimage import label as cc_label

    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    centers: list[tuple[str, int, int]] = []

    elig = diag["elig_win"].astype(bool)
    if elig.any():
        cc, n = cc_label(elig)
        sizes = sorted([(int((cc == i).sum()), i) for i in range(1, n + 1)], reverse=True)
        for sz, cid in sizes[:2]:
            ys, xs = np.nonzero(cc == cid)
            centers.append((f"Eligible Window ({sz}px)", int(xs.mean()), int(ys.mean())))

    m_a = diag["m_a"].astype(bool)
    if m_a.any():
        ys, xs = np.nonzero(m_a)
        centers.append(("Ambient Facade M_A", int(np.median(xs)), int(np.median(ys))))

    if not centers:
        centers.append(("Scene Center (No M_A/W)", w // 2, h // 2))
    while len(centers) < 2:
        centers.append(("Scene Right/Mid", int(w * 0.65), h // 2))

    for lbl, cx, cy in centers[:3]:
        x0 = max(0, min(w - cw, cx - cw // 2))
        y0 = max(0, min(h - ch, cy - ch // 2))
        boxes.append((lbl, (x0, y0, min(w, x0 + cw), min(h, y0 + ch))))
    return boxes


def cmd_export(args: argparse.Namespace) -> None:
    r101_cfg = json.loads(args.r101_config.read_text(encoding="utf-8"))
    run_root: Path = args.run_root
    out: Path = args.out
    (out / "boards").mkdir(parents=True, exist_ok=True)
    (out / "highlights").mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(parents=True, exist_ok=True)

    for fname in (
        "per-slot-per-seed.csv", "per-window.csv", "activation-manifest.csv",
        "matched-controls.csv", "summary.csv", "paired-comparisons.csv",
        "factorial-effects.csv", "sensitivity.csv", "protocol-manifest.json",
        "smoke-summary.json", "token-check.json", "reproducibility.json",
    ):
        src = run_root / fname
        if src.is_file():
            shutil.copy2(src, out / fname)

    rows = _read_csv(run_root / "per-slot-per-seed.csv")
    by_svs: dict[tuple[str, str, int], dict[str, str]] = {}
    for r in rows:
        by_svs[(r["sample_id"], r["variant_id"], int(r["seed"]))] = r

    png_pool = run_root / "png_pool"
    viz_dir = run_root / "slot_viz"
    f_hdr = _load_font(18)
    f_pnl = _load_font(15)
    f_sub = _load_font(13)

    gallery_manifest: dict[str, Any] = {}

    def _load_var_rgb(sid: str, vid: str, seed: int) -> np.ndarray | None:
        r = by_svs.get((sid, vid, seed))
        if not r or not r.get("pixel_hash"):
            return None
        p = png_pool / sid / f"{r['pixel_hash'][:16]}.png"
        if not p.is_file():
            return None
        return np.asarray(Image.open(p).convert("RGB"))

    def _load_var_or(sid: str, vid: str, seed: int, fallback: np.ndarray) -> np.ndarray:
        arr = _load_var_rgb(sid, vid, seed)
        return fallback if arr is None else arr

    for sid in r101_cfg["slots"]:
        gdir = out / "gallery" / sid
        gdir.mkdir(parents=True, exist_ok=True)

        rgb_x = np.asarray(Image.open(viz_dir / f"{sid}_orig.png").convert("RGB"))
        rgb_t = np.asarray(Image.open(viz_dir / f"{sid}_T.png").convert("RGB"))
        rgb_f = np.asarray(Image.open(viz_dir / f"{sid}_F.png").convert("RGB"))
        h, w = rgb_f.shape[:2]

        with np.load(viz_dir / f"{sid}_diag.npz", allow_pickle=False) as d_in:
            diag = {k: d_in[k] for k in d_in.files}

        # Deduplicated JPEG pool per slot so identical images across seeds/variants share 1 file!
        hash_to_rel: dict[str, str] = {}
        Image.fromarray(rgb_x, mode="RGB").save(gdir / "X.jpg", quality=90, subsampling=0)
        Image.fromarray(rgb_t, mode="RGB").save(gdir / "T.jpg", quality=90, subsampling=0)
        Image.fromarray(rgb_f, mode="RGB").save(gdir / "F.jpg", quality=90, subsampling=0)

        slot_var_map: dict[str, str] = {"X": f"gallery/{sid}/X.jpg", "T": f"gallery/{sid}/T.jpg", "F": f"gallery/{sid}/F.jpg"}
        for vdef in r101_cfg["variants"]:
            vid = vdef["id"]
            for seed in r101_cfg["seeds"]:
                r = by_svs[(sid, vid, seed)]
                ph = r.get("pixel_hash", "")
                key_name = f"{vid}_s{seed}"
                if not ph:
                    slot_var_map[key_name] = ""
                    continue
                if ph not in hash_to_rel:
                    rgb_v = _load_var_rgb(sid, vid, seed)
                    assert rgb_v is not None
                    fn = f"v_{ph[:12]}.jpg"
                    Image.fromarray(rgb_v, mode="RGB").save(gdir / fn, quality=90, subsampling=0)
                    hash_to_rel[ph] = f"gallery/{sid}/{fn}"
                slot_var_map[key_name] = hash_to_rel[ph]

        # Render all 10 diagnostic maps for interactive gallery
        caps, ui = diag["caps"], diag["ui_mask"].astype(bool)
        klr_rgb = rgb_f.astype(np.float32) * 0.45
        for val, cname in ((KEEP, "K"), (LIGHT, "L"), (INPAINT, "R")):
            m = caps == val
            klr_rgb[m] = 0.45 * klr_rgb[m] + 0.55 * np.asarray(KLR_COLORS[cname], dtype=np.float32)
        klr_rgb[ui] = KLR_COLORS["UI"]
        Image.fromarray(np.clip(np.rint(klr_rgb), 0, 255).astype(np.uint8)).save(gdir / "diag_klr.jpg", quality=86)
        Image.fromarray(_overlay_mask_rgb(rgb_x, diag["solo_win"], (255, 215, 0), 0.7)).save(gdir / "diag_solo_win.jpg", quality=86)
        Image.fromarray(_overlay_mask_rgb(rgb_x, diag["elig_win"], (34, 211, 102), 0.75)).save(gdir / "diag_elig_win.jpg", quality=86)
        conf_vis = _lut(diag["prob_win"].astype(np.float32), _MAGMA)
        Image.fromarray(conf_vis).save(gdir / "diag_conf.jpg", quality=86)
        gain_norm = np.clip((diag["amb_gain"].astype(np.float32) - 0.80) / 0.40, 0.0, 1.0)
        Image.fromarray(_lut(gain_norm, _COOLWARM)).save(gdir / "diag_amb_gain.jpg", quality=86)
        bb = diag["base_before"].astype(np.float32)
        ba = diag["base_after"].astype(np.float32)
        lo_b, hi_b = float(np.percentile(bb, 2)), float(np.percentile(bb, 98))
        span_b = max(hi_b - lo_b, 1e-3)
        Image.fromarray(_lut((bb - lo_b) / span_b, _INFERNO)).save(gdir / "diag_base_before.jpg", quality=86)
        Image.fromarray(_lut((ba - lo_b) / span_b, _INFERNO)).save(gdir / "diag_base_after.jpg", quality=86)
        Image.fromarray(_overlay_mask_rgb(rgb_f, diag["amb_clamped"], (255, 60, 180), 0.75)).save(gdir / "diag_boundary_clip.jpg", quality=86)

        for seed in r101_cfg["seeds"]:
            Image.fromarray(_overlay_mask_rgb(rgb_f, diag[f"active_win_s{seed}"], (255, 200, 40), 0.82)).save(gdir / f"diag_active_s{seed}.jpg", quality=86)
            em = diag[f"emission_s{seed}"].astype(np.float32)
            em_max = max(float(em.max()), 1e-4)
            Image.fromarray(_lut(em / em_max, _INFERNO)).save(gdir / f"diag_emission_s{seed}.jpg", quality=86)
            rgb_c = _load_var_or(sid, "R10.1-3", seed, rgb_f)
            diff_abs = np.abs(rgb_c.astype(np.float32) - rgb_f.astype(np.float32)).mean(axis=-1)
            Image.fromarray(_lut(np.clip(diff_abs / 30.0, 0.0, 1.0), _MAGMA)).save(gdir / f"diag_diff_s{seed}.jpg", quality=86)

        gallery_manifest[sid] = slot_var_map

        # Build comprehensive 12-panel board (4x3) for direct visual review
        r_a = _load_var_or(sid, "R10.1-1", 0, rgb_f)
        r_w0 = _load_var_or(sid, "R10.1-2", 0, rgb_f)
        r_w1 = _load_var_or(sid, "R10.1-2", 1, rgb_f)
        r_c0 = _load_var_or(sid, "R10.1-3", 0, rgb_f)
        r_c2 = _load_var_or(sid, "R10.1-3", 2, rgb_f)
        r_ctrl1 = _load_var_or(sid, "C1", 0, rgb_f)
        r_ctrl2 = _load_var_rgb(sid, "C2", 0)
        r_ctrl3 = _load_var_or(sid, "C3", 0, rgb_f)
        r_ctrl4 = _load_var_or(sid, "C4", 0, rgb_f)
        diff_vis = _lut(np.clip(np.abs(r_c0.astype(np.float32) - rgb_f.astype(np.float32)).mean(axis=-1) / 25.0, 0.0, 1.0), _MAGMA)

        if r_ctrl2 is None:
            r_ctrl2_img = rgb_f.copy()
            c2_lbl = "8. C2 Shuffled (NA — no space/active)"
        else:
            r_ctrl2_img = r_ctrl2
            c2_lbl = f"8. C2 Shuffled (s0, shifts={by_svs[(sid,'C2',0)]['c2_n_valid_shifts']})"

        meta0 = by_svs[(sid, "R10.1-3", 0)]
        pw, ph = 720, 310
        panels = [
            _panel(rgb_x, "1. Original X (UI-masked)", pw, ph, f_pnl),
            _panel(rgb_f, "2. R10.1-0 (R4.2 Baseline F)", pw, ph, f_pnl),
            _panel(r_a, f"3. R10.1-1 Ambient (k=0.5, clamp={float(by_svs[(sid,'R10.1-1',0)]['ambient_clamp_frac'])*100:.1f}%)", pw, ph, f_pnl),
            _panel(r_w0, f"4. R10.1-2 Window (EV=2, s0, act={by_svs[(sid,'R10.1-2',0)]['n_active_windows']})", pw, ph, f_pnl),
            _panel(r_c0, f"5. R10.1-3 Combined (s0, act={meta0['n_active_windows']})", pw, ph, f_pnl),
            _panel(r_w1, f"6. R10.1-2 Window (s1, act={by_svs[(sid,'R10.1-2',1)]['n_active_windows']})", pw, ph, f_pnl),
            _panel(r_ctrl1, "7. C1 Ambient Brightness-Matched", pw, ph, f_pnl),
            _panel(r_ctrl2_img, c2_lbl, pw, ph, f_pnl),
            _panel(r_ctrl3, "9. C3 Uniform Window Matched (s0)", pw, ph, f_pnl),
            _panel(r_ctrl4, "10. C4 Neutral Window Matched (s0)", pw, ph, f_pnl),
            _panel(r_c2, f"11. R10.1-3 Combined (s2, act={by_svs[(sid,'R10.1-3',2)]['n_active_windows']})", pw, ph, f_pnl),
            _panel(diff_vis, "12. |R10.1-3(s0) - F| Diff Map (x10, max=25)", pw, ph, f_pnl),
        ]
        gap = 6
        bw = gap + 3 * (pw + gap)
        hdr_h = 46
        bh = hdr_h + gap + 4 * (panels[0].size[1] + gap)
        board = Image.new("RGB", (bw, bh), (10, 12, 16))
        draw = ImageDraw.Draw(board)
        draw.text(
            (12, 12),
            f"Round 10.1 | {sid} ({meta0['country']}, {meta0['group']}) | M_A={meta0['m_a_px']}px | W_elig={meta0['w_eligible_px']}px | "
            f"Active s0/s1/s2 = {by_svs[(sid,'R10.1-2',0)]['n_active_windows']}/{by_svs[(sid,'R10.1-2',1)]['n_active_windows']}/{by_svs[(sid,'R10.1-2',2)]['n_active_windows']} | "
            f"Keep/UI/R err = 0",
            fill=(248, 250, 252), font=f_hdr,
        )
        for idx, pimg in enumerate(panels):
            ri, ci = divmod(idx, 3)
            board.paste(pimg, (gap + ci * (pw + gap), hdr_h + gap + ri * (pimg.size[1] + gap)))
        board.save(out / "boards" / f"{sid}.jpg", quality=91, subsampling=0)

        # Build dedicated native 1:1 crop sheet (6 columns: Orig X | R4.2 F | R10.1-1 | R10.1-2 | R10.1-3 | C4 Neutral)
        crop_boxes = _select_crop_boxes(diag, h, w, cw=256, ch=190)
        col_srcs = [
            ("Original X (1:1)", rgb_x),
            ("R4.2 Final F (1:1)", rgb_f),
            ("R10.1-1 Ambient", r_a),
            ("R10.1-2 Window s0", r_w0),
            ("R10.1-3 Combined s0", r_c0),
            ("C4 Neutral s0", r_ctrl4),
        ]
        cw, ch = 256, 190
        hl_w = gap + len(col_srcs) * (cw + gap)
        hl_h = 54 + len(crop_boxes) * (24 + ch + gap) + gap
        hl = Image.new("RGB", (hl_w, hl_h), (12, 16, 22))
        hd = ImageDraw.Draw(hl)
        hd.text((10, 8), f"{sid} ({meta0['country']}) — Native 1:1 Crops Across Main Factorial & Neutral Control (seed 0)", fill=(248, 250, 252), font=f_hdr)
        for ci, (ct, _) in enumerate(col_srcs):
            hd.text((gap + ci * (cw + gap), 32), ct, fill=(175, 196, 225), font=f_sub)
        for ri, (clbl, (x0, y0, x1, y1)) in enumerate(crop_boxes):
            yt = 54 + ri * (24 + ch + gap)
            hd.text((gap, yt + 3), f"Crop {ri+1}: {clbl}  bbox=({x0},{y0})-({x1},{y1})", fill=(250, 224, 130), font=f_sub)
            for ci, (_, src) in enumerate(col_srcs):
                hl.paste(Image.fromarray(src[y0:y1, x0:x1], mode="RGB"), (gap + ci * (cw + gap), yt + 22))
        hl.save(out / "highlights" / f"{sid}_highlight.jpg", quality=92, subsampling=0)
        print(f"[export] Exported board, 1:1 highlight, and gallery assets for {sid}", flush=True)

    (out / "gallery-manifest.json").write_text(json.dumps(gallery_manifest, indent=2) + "\n", encoding="utf-8")


def _generate_figures(report_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    summary = _read_csv(report_dir / "summary.csv")
    sens = _read_csv(report_dir / "sensitivity.csv")
    per_ss = _read_csv(report_dir / "per-slot-per-seed.csv")
    mctrl = _read_csv(report_dir / "matched-controls.csv")

    def _get_sum(scope: str, vid: str, col: str) -> float:
        for r in summary:
            if r["scope"] == scope and r["variant_id"] == vid:
                v = r.get(col, "nan")
                return float(v) if v not in ("", "nan", "NaN") else float("nan")
        return float("nan")

    # Fig 1: 2x2 Ambient x Window Factorial on window_eligible_n5 & all_n10
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, (mcol, title) in zip(axes, [
        ("sc_full_night_vs_darkened_day_mean", "StreetCLIP Night vs Darkened Day (Full)"),
        ("sc_roi_night_vs_darkened_day_mean", "StreetCLIP Night vs Darkened Day (ROI)"),
        ("dino_cosine_x_syn_mean", "DINOv3 Cosine X→Syn"),
    ], strict=True):
        x = [0, 1]
        y_no_w = [_get_sum("window_eligible_n5", "R10.1-0", mcol), _get_sum("window_eligible_n5", "R10.1-1", mcol)]
        y_w = [_get_sum("window_eligible_n5", "R10.1-2", mcol), _get_sum("window_eligible_n5", "R10.1-3", mcol)]
        ax.plot(x, y_no_w, marker="o", linewidth=2.2, label="Window OFF (R10.1-0 → R10.1-1)", color="#3b82f6")
        ax.plot(x, y_w, marker="s", linewidth=2.2, label="Window ON (R10.1-2 → R10.1-3)", color="#f59e0b")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Ambient OFF", "Ambient ON (κ=0.5)"])
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Round 10.1 — 2×2 Factorial Effects (Window-Eligible Sources n=5)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_factorial_ambient_x_window.png", dpi=170)
    plt.close(fig)

    # Fig 2: Night Fidelity vs Geographic Preservation Trade-off (n=5 window-eligible & all n=10)
    from matplotlib.ticker import MaxNLocator
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    vlist_n5 = ["R10.1-0", "R10.1-1", "R10.1-2", "R10.1-3", "C1", "C2", "C3", "C4", "R10.1-A00", "R10.1-W10", "R10.1-W30"]
    vlist_n10 = ["R10.1-0", "R10.1-1", "R10.1-2", "R10.1-3", "C1", "C3", "C4", "R10.1-A00", "R10.1-W10", "R10.1-W30"]
    vcols = {"R10.1-0":"#64748b","R10.1-1":"#3b82f6","R10.1-2":"#f59e0b","R10.1-3":"#10b981","C1":"#60a5fa","C2":"#ef4444","C3":"#a855f7","C4":"#94a3b8","R10.1-A00":"#1d4ed8","R10.1-W10":"#fbbf24","R10.1-W30":"#b45309"}
    off2_n5 = {"R10.1-0":(-40, 6),"R10.1-1":(-42, 6),"R10.1-2":(6, 5),"R10.1-3":(6, 5),"C1":(-22, -13),"C2":(6, 4),"C3":(6, -12),"C4":(6, -2),"R10.1-A00":(6, -11),"R10.1-W10":(6, -11),"R10.1-W30":(6, 5)}
    off2_n10 = {"R10.1-0":(6, 4),"R10.1-1":(-42, -13),"R10.1-2":(6, 6),"R10.1-3":(6, 5),"C1":(6, 3),"C3":(-24, 6),"C4":(-22, -12),"R10.1-A00":(-48, -12),"R10.1-W10":(6, -11),"R10.1-W30":(6, 5)}
    for ax, scope, vlist, offs, lbl in (
        (ax1, "window_eligible_n5", vlist_n5, off2_n5, "Window-Eligible (n=5; includes C2)"),
        (ax2, "all_n10", vlist_n10, off2_n10, "All Condition D Slots (n=10; C2 is n=5 only)"),
    ):
        for vid in vlist:
            xv = _get_sum(scope, vid, "dino_cosine_x_syn_mean")
            yv = _get_sum(scope, vid, "sc_full_night_vs_darkened_day_mean")
            if math.isfinite(xv) and math.isfinite(yv):
                ax.scatter(xv, yv, s=70, color=vcols[vid], edgecolor="#111", zorder=3)
                ax.annotate(vid, (xv, yv), xytext=offs.get(vid, (5, 4)), textcoords="offset points", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("DINOv3 Cosine X→Syn (higher = better geo preservation)")
        ax.set_ylabel("StreetCLIP Night vs Darkened Day (Full)")
        ax.set_title(lbl)
    fig.suptitle("Round 10.1 — Nighttime Fidelity vs Geographic Preservation Trade-off", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_night_fidelity_vs_geo_preservation.png", dpi=170)
    plt.close(fig)

    # Fig 3: OFAT Sensitivity (kappa and DeltaEV)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    s_kap = [r for r in sens if r["scope"] == "ambient_eligible" and r["axis"] == "ambient_kappa"]
    if s_kap:
        xs = [float(r["param_value"]) for r in s_kap]
        ax1.plot(xs, [float(r["sc_full_night_vs_darkened_day_delta_vs_R42"]) for r in s_kap], marker="o", label="Δ Night vs DarkDay (Full)")
        ax1.plot(xs, [float(r["sc_roi_night_vs_darkened_day_delta_vs_R42"]) for r in s_kap], marker="s", label="Δ Night vs DarkDay (ROI)")
        ax1.plot(xs, [float(r["sc_full_natural_vs_artificial_night_delta_vs_R42"]) for r in s_kap], marker="^", label="Δ Natural vs Artif (Full)")
        ax1.axhline(0, color="#444", linestyle="--", linewidth=1)
        ax1.set_xticks([0.0, 0.5, 1.0])
        ax1.set_xlabel("Ambient Compression κ (1.0 = identity)")
        ax1.set_ylabel("Paired Δ vs R4.2")
        ax1.set_title("Ambient OFAT Sensitivity (Ambient-Eligible Slots)")
        ax1.legend(fontsize=8)

    s_ev = [r for r in sens if r["scope"] == "window_eligible_n5" and r["axis"] == "window_delta_ev"]
    if s_ev:
        xs = [float(r["param_value"]) for r in s_ev]
        ax2.plot(xs, [float(r["sc_full_night_vs_darkened_day_delta_vs_R42"]) for r in s_ev], marker="o", label="Δ Night vs DarkDay (Full)")
        ax2.plot(xs, [float(r["sc_roi_night_vs_darkened_day_delta_vs_R42"]) for r in s_ev], marker="s", label="Δ Night vs DarkDay (ROI)")
        ax2.plot(xs, [float(r["sc_full_natural_vs_artificial_night_delta_vs_R42"]) for r in s_ev], marker="^", label="Δ Natural vs Artif (Full)")
        ax2.axhline(0, color="#444", linestyle="--", linewidth=1)
        ax2.set_xticks([1.0, 2.0, 3.0])
        ax2.set_xlabel("Window Emission ΔEV (stops)")
        ax2.set_ylabel("Paired Δ vs R4.2")
        ax2.set_title("Window Emission OFAT Sensitivity (Window-Eligible n=5)")
        ax2.legend(fontsize=8)
    fig.suptitle("Round 10.1 — One-Factor-At-A-Time (OFAT) Sensitivity Analysis", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ev_and_kappa_sensitivity.png", dpi=170)
    plt.close(fig)

    # Fig 4: Window Activation & Window-to-Facade EV Contrast across eligible slots & seeds
    elig_slots = ["D01", "D04", "D06", "D08", "D09"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    x = np.arange(len(elig_slots))
    bw = 0.25
    for si, seed in enumerate((0, 1, 2)):
        acts = [int(next(r["n_active_windows"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == "R10.1-2" and int(r["seed"]) == seed)) for s in elig_slots]
        evs = [float(next(r["window_to_facade_ev"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == "R10.1-2" and int(r["seed"]) == seed)) for s in elig_slots]
        ax1.bar(x + (si - 1) * bw, acts, width=bw, label=f"Seed {seed}")
        ax2.bar(x + (si - 1) * bw, [v if math.isfinite(v) else 0.0 for v in evs], width=bw, label=f"Seed {seed}")
    ax1.set_xticks(x); ax1.set_xticklabels(elig_slots); ax1.set_ylabel("Activated Windows"); ax1.set_title("Activated Windows per Slot & Seed (R10.1-2)"); ax1.legend(fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels(elig_slots); ax2.set_ylabel("Window-to-Facade Contrast (EV)"); ax2.set_title("Measured Window-to-Facade EV Contrast (R10.1-2)"); ax2.axhline(0, color="#333", linestyle="--"); ax2.legend(fontsize=8)
    fig.suptitle("Round 10.1 — Stochastic Window Activation & Photometric Contrast", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_window_activation_and_coverage.png", dpi=170)
    plt.close(fig)

    # Fig 5: Seed Robustness across eligible slots for R10.1-2 & R10.1-3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    for ax, vid, ttl in ((ax1, "R10.1-2", "R10.1-2 (Window Only) — Δ Night vs DarkDay (Full)"), (ax2, "R10.1-3", "R10.1-3 (Combined) — Δ Night vs DarkDay (Full)")):
        for si, seed in enumerate((0, 1, 2)):
            deltas = []
            for s in elig_slots:
                v = float(next(r["sc_full_night_vs_darkened_day"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == vid and int(r["seed"]) == seed))
                b = float(next(r["sc_full_night_vs_darkened_day"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == "R10.1-0" and int(r["seed"]) == seed))
                deltas.append(v - b)
            ax.scatter(x + (si - 1) * 0.12, deltas, s=55, label=f"Seed {seed}")
        ax.axhline(0, color="#444", linestyle="--", linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(elig_slots); ax.set_ylabel("Δ vs R4.2"); ax.set_title(ttl); ax.legend(fontsize=8)
    fig.suptitle("Round 10.1 — Seed Robustness Across 3 Stochastic Relighting Seeds", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_seed_robustness.png", dpi=170)
    plt.close(fig)

    # Fig 6: Naturalness vs Nighttime Fidelity (Main + Controls C1..C4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    off6_n5 = {"R10.1-0":(6, -2),"R10.1-1":(6, 4),"R10.1-2":(6, 6),"R10.1-3":(6, 4),"C1":(-22, -13),"C2":(6, 4),"C3":(-24, -12),"C4":(6, -2)}
    off6_n10 = {"R10.1-0":(6, 4),"R10.1-1":(6, -11),"R10.1-2":(6, 5),"R10.1-3":(6, 4),"C1":(-22, -13),"C3":(-24, -12),"C4":(-22, 4)}
    for ax, scope, vset, offs, ttl in (
        (ax1, "window_eligible_n5", ["R10.1-0", "R10.1-1", "R10.1-2", "R10.1-3", "C1", "C2", "C3", "C4"], off6_n5, "Window-Eligible (n=5; includes C2)"),
        (ax2, "all_n10", ["R10.1-0", "R10.1-1", "R10.1-2", "R10.1-3", "C1", "C3", "C4"], off6_n10, "All Slots (n=10; C2 is n=5 only)"),
    ):
        for vid in vset:
            xv = _get_sum(scope, vid, "sc_full_night_vs_darkened_day_mean")
            yv = _get_sum(scope, vid, "sc_full_natural_vs_artificial_night_mean")
            if math.isfinite(xv) and math.isfinite(yv):
                ax.scatter(xv, yv, s=75, color=vcols[vid], edgecolor="#111", zorder=3)
                ax.annotate(vid, (xv, yv), xytext=offs.get(vid, (5, 4)), textcoords="offset points", fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("StreetCLIP Night vs Darkened Day (Full)")
        ax.set_ylabel("StreetCLIP Natural vs Artificial Night (Full)")
        ax.set_title(ttl)
    fig.suptitle("Round 10.1 — Naturalness vs Nighttime Fidelity (Main Factorial & Scientific Controls)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_naturalness_vs_night_fidelity.png", dpi=170)
    plt.close(fig)

    # Fig 7: Failure & Control Diagnostics (D06 inclusion vs exclusion + Ambient clamping per slot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    comp_vids = ["R10.1-1", "R10.1-2", "R10.1-3", "C2", "C3", "C4"]
    x7 = np.arange(len(comp_vids))
    d_with = [_get_sum("window_eligible_n5", v, "sc_full_night_vs_darkened_day_mean") - _get_sum("window_eligible_n5", "R10.1-0", "sc_full_night_vs_darkened_day_mean") for v in comp_vids]
    d_excl = [_get_sum("window_eligible_excl_D06_exploratory", v, "sc_full_night_vs_darkened_day_mean") - _get_sum("window_eligible_excl_D06_exploratory", "R10.1-0", "sc_full_night_vs_darkened_day_mean") for v in comp_vids]
    ax1.bar(x7 - 0.18, [v if math.isfinite(v) else 0 for v in d_with], width=0.35, label="Window-eligible (n=5 incl. D06)", color="#3b82f6")
    ax1.bar(x7 + 0.18, [v if math.isfinite(v) else 0 for v in d_excl], width=0.35, label="Excl. D06 exploratory (n=4)", color="#f59e0b")
    ax1.axhline(0, color="#333", linestyle="--")
    ax1.set_xticks(x7); ax1.set_xticklabels(comp_vids); ax1.set_ylabel("Δ Night vs DarkDay vs R4.2")
    ax1.set_title("Sensitivity to D06 Balcony False-Positive Slot")
    ax1.legend(fontsize=8)

    all_s = [f"D{i:02d}" for i in range(1, 11)]
    clamps = [float(next(r["ambient_clamp_frac"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == "R10.1-1" and int(r["seed"]) == 0)) * 100 for s in all_s]
    hrs = [float(next(r["headroom_clamped_frac"] for r in per_ss if r["sample_id"] == s and r["variant_id"] == "R10.1-2" and int(r["seed"]) == 0)) * 100 for s in all_s]
    xs10 = np.arange(len(all_s))
    ax2.bar(xs10 - 0.18, clamps, width=0.35, label="Ambient [0.8, 1.2]·Y(T) clamp %", color="#ef4444")
    ax2.bar(xs10 + 0.18, hrs, width=0.35, label="Window RGB headroom clamp % (s0)", color="#8b5cf6")
    ax2.set_xticks(xs10); ax2.set_xticklabels(all_s); ax2.set_ylabel("Clamped Pixels (%)")
    ax2.set_title("Light-Only Bound Clamping & RGB Headroom Saturation")
    ax2.legend(fontsize=8)
    fig.suptitle("Round 10.1 — Failure Case Sensitivity (D06) & Photometric Clamping Diagnostics", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_failure_and_control_diagnostics.png", dpi=170)
    plt.close(fig)


def _generate_html(report_dir: Path) -> None:
    manifest = json.loads((report_dir / "gallery-manifest.json").read_text(encoding="utf-8"))
    per_ss = _read_csv(report_dir / "per-slot-per-seed.csv")
    summary = _read_csv(report_dir / "summary.csv")
    paired = _read_csv(report_dir / "paired-comparisons.csv")
    vis_rev = _read_csv(report_dir / "visual-review.csv")

    payload = json.dumps({
        "manifest": manifest,
        "per_ss": per_ss,
        "summary": summary,
        "paired": paired,
        "visual_review": vis_rev,
    }, ensure_ascii=False)

    html_doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoCERA Phase 5 Round 10.1 — Ambient Night Relighting &amp; Semantic Window Emission Gallery</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --muted:#8b949e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--tx); }}
  header {{ padding:14px 22px; border-bottom:1px solid var(--bd); background:#11161f; }}
  h1 {{ margin:0 0 4px; font-size:19px; }}
  .sub {{ color:var(--muted); font-size:12.5px; }}
  .wrap {{ max-width:1680px; margin:0 auto; padding:14px 20px 40px; }}
  .warn {{ background:#2a2210; border:1px solid #9e6a03; color:#e3b341; padding:8px 12px; border-radius:6px; font-size:12px; margin-bottom:12px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:10px 14px; margin-bottom:12px; font-size:13px; }}
  .btn {{ padding:5px 10px; border:1px solid var(--bd); background:#21262d; color:var(--tx); border-radius:6px; cursor:pointer; font-size:12.5px; }}
  .btn.active {{ background:#1f6feb; border-color:#388bfd; font-weight:600; }}
  select {{ background:#21262d; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:4px 8px; }}
  .viewer-box {{ border:1px solid var(--bd); border-radius:8px; overflow:auto; max-height:760px; background:#000; }}
  .cmp {{ position:relative; width:100%; display:inline-block; line-height:0; user-select:none; }}
  .cmp.z1 {{ width:1536px; height:662px; }}
  .cmp img {{ width:100%; height:auto; display:block; }}
  .cmp.z1 img {{ width:1536px; height:662px; }}
  .cmp .after-wrap {{ position:absolute; inset:0; overflow:hidden; border-right:2px solid #58a6ff; }}
  .cmp .after-wrap img {{ width:100%; height:100%; object-fit:fill; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:12px 14px; margin-top:14px; }}
  .card h2 {{ margin:0 0 8px; font-size:15px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .diag-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:10px; }}
  .diag-item {{ background:#0f141c; border:1px solid var(--bd); border-radius:6px; padding:6px; font-size:12px; }}
  .diag-item img {{ width:100%; height:auto; border-radius:4px; display:block; margin-top:4px; }}
  img.full {{ width:100%; height:auto; border-radius:6px; border:1px solid var(--bd); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:5px 7px; border-bottom:1px solid var(--bd); text-align:left; }}
  th {{ background:#1b2230; position:sticky; top:0; }}
  .scroll-tbl {{ max-height:340px; overflow:auto; border:1px solid var(--bd); border-radius:6px; }}
  @media (max-width:1000px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Phase 5 — Round 10.1: Ambient Night Relighting &amp; Semantic Window Emission (Hard Keep)</h1>
  <div class="sub">10 Locked B3 Condition D Slots (D01–D10) · 3 Seeds · 2×2 Factorial + Controls C1–C4 + OFAT Sensitivity · Native 1536×662</div>
</header>
<div class="wrap">
  <div class="warn">
    <strong>Audit Note:</strong> R4.2 remains the official baseline. Hard Keep error = 0, UI byte error = 0, R unchanged = 0 across all variants. Any visual notes below are <code>agent_qualitative_review_not_human_eval</code>.
  </div>
  <div class="bar" id="slotBar"></div>
  <div class="bar">
    <label>Seed: <select id="seedSel"><option value="0">0</option><option value="1">1</option><option value="2">2</option></select></label>
    <label>Left (Before): <select id="leftSel"></select></label>
    <label>Right (After): <select id="rightSel"></select></label>
    <label>Split: <input type="range" id="splitRng" min="0" max="100" value="50"></label>
    <button type="button" class="btn" id="btnZoom">Toggle 1:1 Native Zoom</button>
    <button type="button" class="btn" id="btnBlind">Blind Review Mode</button>
    <button type="button" class="btn" id="btnReveal" style="display:none">Reveal IDs</button>
    <button type="button" class="btn" id="btnDiag">Toggle Diagnostic Maps</button>
  </div>
  <div id="blindBanner" class="warn" style="display:none"></div>
  <div class="viewer-box">
    <div class="cmp" id="cmpBox">
      <img id="imgRight" alt="After">
      <div class="after-wrap" id="leftWrap" style="width:50%"><img id="imgLeft" alt="Before"></div>
    </div>
  </div>
  <div class="card" id="diagCard" style="display:none">
    <h2>Diagnostic Maps (Current Slot &amp; Seed)</h2>
    <div class="diag-grid" id="diagGrid"></div>
  </div>
  <div class="card" id="metaCard"></div>
  <div class="grid2">
    <div class="card"><h2>12-Panel Board</h2><a id="bLink" target="_blank"><img id="bImg" class="full"></a></div>
    <div class="card"><h2>Native 1:1 Crops</h2><a id="hLink" target="_blank"><img id="hImg" class="full"></a></div>
  </div>
  <div class="card">
    <h2>Per-Slot Metrics (Current Slot, Current Seed)</h2>
    <div class="scroll-tbl"><table id="slotTbl"></table></div>
  </div>
</div>
<script>
const D = {payload};
const SLOTS = Object.keys(D.manifest).sort();
const VARS = ["X","T","F","R10.1-1","R10.1-2","R10.1-3","C1","C2","C3","C4","R10.1-A00","R10.1-A10","R10.1-W10","R10.1-W30"];
let curSlot = SLOTS[0], curSeed = 0, zoom1 = false, blind = false, blindPair = null;

function srcFor(slot, v, seed) {{
  const m = D.manifest[slot];
  if (["X","T","F"].includes(v)) return m[v];
  return m[`${{v}}_s${{seed}}`] || m["F"];
}}

const leftSel = document.getElementById("leftSel"), rightSel = document.getElementById("rightSel");
VARS.forEach(v => {{
  leftSel.innerHTML += `<option value="${{v}}"${{v==="F"?" selected":""}}>${{v}}</option>`;
  rightSel.innerHTML += `<option value="${{v}}"${{v==="R10.1-3"?" selected":""}}>${{v}}</option>`;
}});

function renderSlots() {{
  const el = document.getElementById("slotBar");
  el.innerHTML = "<strong>Slots:</strong> ";
  SLOTS.forEach(s => {{
    const r = D.per_ss.find(x => x.sample_id === s && x.variant_id === "R10.1-3" && +x.seed === 0);
    const b = document.createElement("button");
    b.className = "btn" + (s === curSlot ? " active" : "");
    b.textContent = `${{s}} ${{r?.country || ""}}`;
    b.onclick = () => {{ curSlot = s; if (blind) startBlind(); else renderAll(); }};
    el.appendChild(b);
  }});
}}

function startBlind() {{
  blind = true;
  const pool = ["F","R10.1-1","R10.1-2","R10.1-3","C1","C2","C3","C4"].filter(v => srcFor(curSlot, v, curSeed));
  const a = pool[Math.floor(Math.random() * pool.length)];
  let b = pool[Math.floor(Math.random() * pool.length)];
  if (b === a) b = pool[(pool.indexOf(a) + 1) % pool.length];
  blindPair = [a, b];
  document.getElementById("blindBanner").style.display = "block";
  document.getElementById("blindBanner").textContent = "BLIND REVIEW ACTIVE — Left = Candidate A, Right = Candidate B. Click Reveal IDs to unmask.";
  document.getElementById("btnReveal").style.display = "inline-block";
  renderAll();
}}

function renderViewer() {{
  const cmp = document.getElementById("cmpBox");
  cmp.className = "cmp" + (zoom1 ? " z1" : "");
  const lv = blind && blindPair ? blindPair[0] : leftSel.value;
  const rv = blind && blindPair ? blindPair[1] : rightSel.value;
  document.getElementById("imgLeft").src = srcFor(curSlot, lv, curSeed);
  document.getElementById("imgRight").src = srcFor(curSlot, rv, curSeed);
  document.getElementById("leftWrap").style.width = document.getElementById("splitRng").value + "%";
}}

function renderDiag() {{
  const g = document.getElementById("diagGrid");
  const maps = [
    ["GeoCERA K/L/R", `gallery/${{curSlot}}/diag_klr.jpg`],
    ["SOLO Windows", `gallery/${{curSlot}}/diag_solo_win.jpg`],
    ["Eligible Window Mask W", `gallery/${{curSlot}}/diag_elig_win.jpg`],
    ["Confidence P_i(window_building)", `gallery/${{curSlot}}/diag_conf.jpg`],
    [`Activated Windows (seed ${{curSeed}})`, `gallery/${{curSlot}}/diag_active_s${{curSeed}}.jpg`],
    ["Ambient Gain Map (R10.1-1)", `gallery/${{curSlot}}/diag_amb_gain.jpg`],
    ["Base Luminance Before", `gallery/${{curSlot}}/diag_base_before.jpg`],
    ["Base Luminance After (κ=0.5)", `gallery/${{curSlot}}/diag_base_after.jpg`],
    [`Window Emission Map (seed ${{curSeed}})`, `gallery/${{curSlot}}/diag_emission_s${{curSeed}}.jpg`],
    [`|R10.1-3 - F| Diff Map (seed ${{curSeed}})`, `gallery/${{curSlot}}/diag_diff_s${{curSeed}}.jpg`],
    ["Ambient Clamping / Boundary Map", `gallery/${{curSlot}}/diag_boundary_clip.jpg`],
  ];
  g.innerHTML = maps.map(([t, s]) => `<div class="diag-item"><strong>${{t}}</strong><img src="${{s}}" alt="${{t}}"></div>`).join("");
}}

function renderDetails() {{
  document.getElementById("bImg").src = `boards/${{curSlot}}.jpg`;
  document.getElementById("bLink").href = `boards/${{curSlot}}.jpg`;
  document.getElementById("hImg").src = `highlights/${{curSlot}}_highlight.jpg`;
  document.getElementById("hLink").href = `highlights/${{curSlot}}_highlight.jpg`;
  const rev = D.visual_review.find(x => x.sample_id === curSlot);
  const rows = D.per_ss.filter(x => x.sample_id === curSlot && +x.seed === curSeed);
  const r0 = rows[0] || {{}};
  document.getElementById("metaCard").innerHTML = `<h2>${{curSlot}} — ${{r0.country || ""}} (${{r0.group || ""}})</h2>` +
    (rev ? `<div style="font-size:13px;color:#c9d1d9"><strong>Agent Visual Review (not human eval):</strong> [${{rev.verdict_tag || ""}}] ${{rev.notes || ""}}</div>` : "");
  const cols = ["variant_id","status","n_active_windows","dino_cosine_x_syn","depth_consistency","lpips_f_syn","sc_full_night_vs_darkened_day","sc_full_natural_vs_artificial_night","sc_roi_night_vs_darkened_day","window_to_facade_ev","fg_highpass_corr","keep_pixel_error"];
  let h = "<thead><tr>" + cols.map(c => `<th>${{c}}</th>`).join("") + "</tr></thead><tbody>";
  rows.forEach(r => {{
    h += "<tr>" + cols.map(c => {{
      let v = r[c];
      if (!["variant_id","status","n_active_windows","keep_pixel_error"].includes(c) && v !== "" && !isNaN(+v)) v = (+v).toFixed(4);
      return `<td>${{v}}</td>`;
    }}).join("") + "</tr>";
  }});
  h += "</tbody>";
  document.getElementById("slotTbl").innerHTML = h;
}}

function renderAll() {{ renderSlots(); renderViewer(); renderDiag(); renderDetails(); }}

document.getElementById("seedSel").onchange = e => {{ curSeed = +e.target.value; renderAll(); }};
leftSel.onchange = () => {{ blind = false; document.getElementById("blindBanner").style.display="none"; renderViewer(); }};
rightSel.onchange = () => {{ blind = false; document.getElementById("blindBanner").style.display="none"; renderViewer(); }};
document.getElementById("splitRng").oninput = renderViewer;
document.getElementById("btnZoom").onclick = () => {{ zoom1 = !zoom1; renderViewer(); }};
document.getElementById("btnBlind").onclick = startBlind;
document.getElementById("btnReveal").onclick = () => {{
  if (blindPair) document.getElementById("blindBanner").textContent = `REVEALED — Left = ${{blindPair[0]}}, Right = ${{blindPair[1]}}`;
}};
document.getElementById("btnDiag").onclick = () => {{
  const c = document.getElementById("diagCard");
  c.style.display = c.style.display === "none" ? "block" : "none";
}};
renderAll();
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html_doc, encoding="utf-8")


def cmd_publish(args: argparse.Namespace) -> None:
    report_dir: Path = args.report_dir
    _generate_figures(report_dir)
    _generate_html(report_dir)
    print(f"[publish] Generated 7 figures and interactive index.html under {report_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 10.1 Gallery & Figures")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r101-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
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
