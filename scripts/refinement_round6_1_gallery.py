"""Export, plotting, CSV aggregation, and interactive gallery builder for Round 6.1.

No scipy dependency so ``publish`` runs natively on both UIT Linux and local Windows.
Always includes Original (X) prominently in boards, 1:1 highlights, and interactive slider!
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from geocera.artifacts import canonical_bytes, digest


def _load_cfg(path: Path) -> tuple[dict[str, Any], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw, digest(canonical_bytes(raw))


def _save_jpeg(im: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    im.convert("RGB").save(tmp, format="JPEG", quality=quality, subsampling=0)
    tmp.replace(path)


def _select_crop_box(F_arr: np.ndarray, alt_arr: np.ndarray, crop_w: int = 380, crop_h: int = 240) -> tuple[int, int, int, int]:
    """Select native 1:1 crop window centered on peak absolute change (zero upscaling)."""
    H, W = F_arr.shape[:2]
    diff = np.abs(alt_arr.astype(np.float32) - F_arr.astype(np.float32)).mean(axis=-1)
    if float(diff.max()) < 0.5:
        cy, cx = H // 2, W // 2
    else:
        # Coarse 16x16 block sum for stable crop center
        bh, bw = 16, 16
        gh, gw = H // bh, W // bw
        blocks = diff[: gh * bh, : gw * bw].reshape(gh, bh, gw, bw).mean(axis=(1, 3))
        by, bx = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
        cy, cx = int((by + 0.5) * bh), int((bx + 0.5) * bw)
    x0 = max(0, min(W - crop_w, cx - crop_w // 2))
    y0 = max(0, min(H - crop_h, cy - crop_h // 2))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _make_board(
    sid: str,
    rec: dict[str, Any],
    nat_dir: Path,
    out_path: Path,
) -> None:
    """Render 3x3 comparison board INCLUDING Original X, T, R6.0, Ablation & Sensitivity."""
    panels = [
        ("X", "Original (X)"),
        ("T", f"Exposure T (g={rec['sample']['gain']})"),
        ("R6.0", "R6.0 (R4.2 baseline)"),
        ("R6.2", "R6.2 (Albedo)"),
        ("R6.2-Free", "R6.2-Free (Luma-only)"),
        ("R6.3", "R6.3 (Sky+Albedo)"),
        ("R6.3-Free", "R6.3-Free (Sky+Luma)"),
        ("grid_albedo_a1.00_b1.00", "Albedo (a=1.0, b=1.0)"),
        ("grid_free_a1.00_b1.00", "Free (a=1.0, b=1.0)"),
    ]
    pw, ph = 512, 221
    hdr, cap = 52, 24
    cols, rows = 3, 3
    canvas = Image.new("RGB", (cols * pw + 16, hdr + rows * (ph + cap) + 12), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    s = rec["sample"]
    cov = rec["coverage"]
    draw.text(
        (12, 8),
        f"{sid} | {s['source_id']} ({s['group']}, cond {s['executed_condition']}) | "
        f"K={cov['K_fraction']*100:.1f}% M={cov['M_fraction']*100:.1f}% P={cov['P_fraction']*100:.1f}% "
        f"S'={cov['S_valid_fraction']*100:.1f}%",
        fill=(235, 242, 255),
    )
    cfgs = rec["configs"]
    draw.text(
        (12, 28),
        f"R6.0 DINO={cfgs['R6.0']['gpu_metrics']['dino_cosine']:.4f} | "
        f"R6.3 DINO={cfgs['R6.3']['gpu_metrics']['dino_cosine']:.4f} | "
        f"R6.3-Free DINO={cfgs['R6.3-Free']['gpu_metrics']['dino_cosine']:.4f} | "
        f"a1b1 Alb={cfgs['grid_albedo_a1.00_b1.00']['gpu_metrics']['dino_cosine']:.4f} "
        f"Free={cfgs['grid_free_a1.00_b1.00']['gpu_metrics']['dino_cosine']:.4f}",
        fill=(155, 190, 230),
    )

    for idx, (key, label) in enumerate(panels):
        r_i, c_i = divmod(idx, cols)
        x = 8 + c_i * pw
        y = hdr + r_i * (ph + cap)
        im = Image.open(nat_dir / f"{key}.jpg").convert("RGB").resize((pw - 4, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + 2, y + cap))
        extra = ""
        if key in cfgs:
            gm = cfgs[key]["gpu_metrics"]
            mae = cfgs[key]["diagnostics"]["M_rgb_mae"]
            m_s = f"MAE={mae:.2f}" if mae is not None else "M=0"
            extra = f" | D={gm['dino_cosine']:.4f} {m_s}"
        draw.text((x + 6, y + 5), f"{label}{extra}", fill=(225, 232, 245))
    _save_jpeg(canvas, out_path, quality=90)


def _make_highlight(
    sid: str,
    rec: dict[str, Any],
    nat_dir: Path,
    out_path: Path,
) -> None:
    """Render high-res highlight sheet WITH Original (X) + 1:1 native crops (zero upscaling)."""
    keys = [
        ("X", "Original (X)"),
        ("R6.0", "R6.0 (R4.2)"),
        ("R6.3", "R6.3 (Albedo 0.25/0.5)"),
        ("R6.3-Free", "R6.3-Free (Luma 0.25/0.5)"),
        ("grid_albedo_a1.00_b1.00", "Albedo (a=1.0, b=1.0)"),
        ("grid_free_a1.00_b1.00", "Free (a=1.0, b=1.0)"),
    ]
    ims = {k: Image.open(nat_dir / f"{k}.jpg").convert("RGB") for k, _ in keys}
    box = _select_crop_box(np.asarray(ims["R6.0"]), np.asarray(ims["grid_free_a1.00_b1.00"]), crop_w=380, crop_h=240)
    x0, y0, x1, y1 = box
    H, W = np.asarray(ims["R6.0"]).shape[:2]

    # Top: 2x3 full frames (520x224 each); Bottom: 1x6 native 1:1 crops (256x240 centered in 380x240 -> exact 260x240)
    fw, fh = 520, 224
    cw, ch = 260, 240
    cx0 = max(0, min(W - cw, (x0 + x1) // 2 - cw // 2))
    cy0 = max(0, min(H - ch, (y0 + y1) // 2 - ch // 2))
    crop_box = (cx0, cy0, cx0 + cw, cy0 + ch)

    total_w = 3 * fw + 24
    hdr = 52
    cap = 22
    top_h = 2 * (fh + cap)
    bot_hdr = 28
    total_h = hdr + top_h + bot_hdr + (ch + cap) + 14

    canvas = Image.new("RGB", (total_w, total_h), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    s = rec["sample"]
    cov = rec["coverage"]
    draw.text(
        (12, 8),
        f"{sid} · {s['source_id']} ({s['group']} | cond {s['executed_condition']} | "
        f"K={cov['K_fraction']*100:.1f}% M={cov['M_fraction']*100:.1f}% P={cov['P_fraction']*100:.1f}%)",
        fill=(240, 245, 255),
    )
    draw.text(
        (12, 28),
        f"Native 1:1 crop box x=[{crop_box[0]}:{crop_box[2]}], y=[{crop_box[1]}:{crop_box[3]}] (zero upscaling) · Includes Original (X)",
        fill=(150, 195, 245),
    )

    cfgs = rec["configs"]
    sx, sy = fw / float(W), fh / float(H)
    for idx, (k, label) in enumerate(keys):
        r_i, c_i = divmod(idx, 3)
        px = 8 + c_i * (fw + 4)
        py = hdr + r_i * (fh + cap)
        thumb = ims[k].resize((fw, fh), Image.Resampling.LANCZOS)
        td = ImageDraw.Draw(thumb)
        td.rectangle([crop_box[0] * sx, crop_box[1] * sy, crop_box[2] * sx, crop_box[3] * sy], outline=(255, 220, 40), width=2)
        canvas.paste(thumb, (px, py + cap))
        extra = ""
        if k in cfgs:
            gm = cfgs[k]["gpu_metrics"]
            mae = cfgs[k]["diagnostics"]["M_rgb_mae"]
            m_s = f"MAE={mae:.2f}" if mae is not None else "M=0"
            extra = f" | DINO={gm['dino_cosine']:.4f} Dep={gm['depth_consistency']:.4f} {m_s}"
        draw.text((px + 4, py + 4), f"{label}{extra}", fill=(230, 238, 250))

    by = hdr + top_h + 6
    draw.text((12, by), "Crop 1:1 native pixel (Original X -> R6.0 -> Albedo vs Free at 0.25/0.5 and 1.0/1.0):", fill=(255, 215, 90))
    for idx, (k, label) in enumerate(keys):
        px = 8 + idx * (cw + 2)
        py = by + bot_hdr
        crop = ims[k].crop(crop_box)
        canvas.paste(crop, (px, py + cap))
        short_lbl = label.split(" (")[0] + (" (1,1)" if "1.0" in label else (" (X)" if k == "X" else ""))
        draw.text((px + 4, py + 4), short_lbl, fill=(220, 232, 248))

    _save_jpeg(canvas, out_path, quality=92)


def cmd_export(args: argparse.Namespace) -> None:
    r6_cfg, _ = _load_cfg(args.r6_config)
    r61_cfg, _ = _load_cfg(args.r61_config)
    run_root = Path(args.run_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    slot_ids = r6_cfg["reference_baseline"]["slots"]
    shutil.copy2(run_root / "protocol-manifest.json", out_dir / "protocol-manifest.json")

    manifest_slots: dict[str, dict[str, str]] = {}
    records: list[dict[str, Any]] = []
    for sid in slot_ids:
        src_json = run_root / "slots" / sid / "slot-result.json"
        rec = json.loads(src_json.read_text(encoding="utf-8"))
        records.append(rec)
        staged_dst = out_dir / "staged" / f"{sid}.json"
        staged_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_json, staged_dst)

        nat_src = run_root / "slots" / sid / "native"
        nat_dst = out_dir / "native" / sid
        nat_dst.mkdir(parents=True, exist_ok=True)
        slot_files: dict[str, str] = {}
        for jp in sorted(nat_src.glob("*.jpg")):
            shutil.copy2(jp, nat_dst / jp.name)
            slot_files[jp.stem] = f"native/{sid}/{jp.name}"
        manifest_slots[sid] = slot_files

        _make_board(sid, rec, nat_dst, out_dir / "boards" / f"{sid}.jpg")

    # Highlights: requested 7 slots + top 3 worst DINO drops at full (1.0, 1.0) Free or Albedo (new failure cases!)
    hl_slots = list(r61_cfg["gallery"]["highlight_slots"])
    drops = []
    for rec in records:
        sid = rec["sample"]["sample_id"]
        if sid in hl_slots:
            continue
        d0 = rec["configs"]["R6.0"]["gpu_metrics"]["dino_cosine"]
        da = rec["configs"]["grid_albedo_a1.00_b1.00"]["gpu_metrics"]["dino_cosine"]
        df = rec["configs"]["grid_free_a1.00_b1.00"]["gpu_metrics"]["dino_cosine"]
        drops.append((min(da - d0, df - d0), sid))
    drops.sort()
    for _, sid in drops[:3]:
        hl_slots.append(sid)

    rec_by_id = {r["sample"]["sample_id"]: r for r in records}
    for sid in hl_slots:
        _make_highlight(sid, rec_by_id[sid], out_dir / "native" / sid, out_dir / "highlights" / f"highlight-{sid}.jpg")

    nat_manifest = {"slots": manifest_slots, "highlight_slots": hl_slots}
    (out_dir / "native-manifest.json").write_text(json.dumps(nat_manifest, indent=2), encoding="utf-8")
    print(f"Exported Round 6.1 bundle -> {out_dir} (highlights={hl_slots})")


def _exact_sign_test_p(diffs: list[float]) -> tuple[int, int, int, float]:
    pos = sum(1 for x in diffs if x > 1e-12)
    neg = sum(1 for x in diffs if x < -1e-12)
    tie = len(diffs) - pos - neg
    nz = pos + neg
    if nz == 0:
        return pos, neg, tie, 1.0
    k = min(pos, neg)
    p = min(1.0, sum(math.comb(nz, i) for i in range(k + 1)) * 2.0 * (0.5 ** nz))
    return pos, neg, tie, p


def _make_plots(report_dir: Path, grid_rows: list[dict[str, Any]], ofat_rows: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    alphas = [0.0, 0.25, 0.5, 1.0]
    betas = [0.0, 0.25, 0.5, 0.75, 1.0]

    # Index grid_rows by (subset, mode, alpha, beta)
    gidx = {(r["subset"], r["mode"], float(r["alpha"]), float(r["beta"])): r for r in grid_rows}

    def _mat(sub: str, mode: str, key: str) -> np.ndarray:
        M = np.full((len(alphas), len(betas)), np.nan, dtype=np.float64)
        for i, a in enumerate(alphas):
            for j, b in enumerate(betas):
                row = gidx.get((sub, mode, a, b))
                if row and row.get(key) not in ("", None):
                    M[i, j] = float(row[key])
        return M

    # 1. Heatmap: LPIPS(F->Syn) & Delta DINOv3 across alpha x beta (A/C x Albedo/Free)
    for fname, metric, title, fmt, cmap in [
        ("heatmap_dino_delta.png", "delta_dino_vs_R60_mean", "Sensitivity α × β: Mean ΔDINOv3 vs R6.0 (R4.2)", "{:+.4f}", "RdYlGn"),
        ("heatmap_lpips_mae.png", "M_rgb_mae_mean", "Sensitivity α × β: Mean M RGB MAE (n=8 A, n=9 C)", "{:.2f}", "YlOrRd"),
        ("heatmap_indep_shadow.png", "delta_indep_shadow_gap_mean", "Sensitivity α × β: Albedo-Independent ΔShadow Gap (lower = softer shadows)", "{:+.3f}", "RdBu_r"),
        ("heatmap_saturation.png", "d_sat_fraction_mean", "Sensitivity α × β: Pre-Clipping Saturation of d (fraction of valid M)", "{:.1%}", "magma_r"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), constrained_layout=True)
        vals_all = []
        mats = {}
        for r_i, sub in enumerate(("A", "C")):
            for c_i, mode in enumerate(("albedo", "free_standalone")):
                m = _mat(sub, mode, metric)
                mats[(r_i, c_i)] = m
                vals_all.extend(m[np.isfinite(m)].tolist())
        vmin = min(vals_all) if vals_all else 0.0
        vmax = max(vals_all) if vals_all else 1.0
        if "delta" in metric or "Rd" in cmap:
            lim = max(abs(vmin), abs(vmax), 1e-5)
            vmin, vmax = (-lim, lim) if "delta" in metric else (vmin, vmax)

        for r_i, sub in enumerate(("A", "C")):
            for c_i, mode in enumerate(("albedo", "free_standalone")):
                ax = axes[r_i, c_i]
                m = mats[(r_i, c_i)]
                im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
                ax.set_xticks(range(len(betas)))
                ax.set_xticklabels([f"{b:.2f}" for b in betas])
                ax.set_yticks(range(len(alphas)))
                ax.set_yticklabels([f"{a:.2f}" for a in alphas])
                ax.set_xlabel("β (shading scale)")
                ax.set_ylabel("α (sky scale)")
                m_lbl = "Albedo (DiffusionRenderer)" if mode == "albedo" else "Free (Luminance-only)"
                c_lbl = "Cond A (Overcast)" if sub == "A" else "Cond C (Twilight)"
                ax.set_title(f"{c_lbl} — {m_lbl}", fontsize=10.5, fontweight="bold")
                for i in range(len(alphas)):
                    for j in range(len(betas)):
                        val = m[i, j]
                        txt = fmt.format(val) if np.isfinite(val) else "NA"
                        norm_v = (val - vmin) / max(1e-9, vmax - vmin) if np.isfinite(val) else 0.5
                        col = "white" if (norm_v < 0.25 or norm_v > 0.78) else "black"
                        ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=col, fontweight="bold")
                # Highlight original R6 (alpha=0.25, beta=0.50) -> (i=1, j=2)
                rect = plt.Rectangle((2 - 0.5, 1 - 0.5), 1, 1, fill=False, edgecolor="cyan", linewidth=2.2)
                ax.add_patch(rect)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82)
        fig.suptitle(f"{title}\n(Cyan box = Round 6 baseline α=0.25, β=0.50)", fontsize=12, fontweight="bold")
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)

    # 2. Pareto Plot: M_rgb_mae vs ΔDINOv3 and ΔDepth (Albedo vs Free, A vs C)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    for r_i, sub in enumerate(("A", "C")):
        c_lbl = "Cond A (Overcast)" if sub == "A" else "Cond C (Twilight)"
        for c_i, (ym, ylabel) in enumerate([
            ("delta_dino_vs_R60_mean", "Mean ΔDINOv3 vs R6.0 (higher = better preserved)"),
            ("delta_depth_vs_R60_mean", "Mean ΔDepth vs R6.0 (higher = better preserved)"),
        ]):
            ax = axes[r_i, c_i]
            for mode, col, mk, lbl in [
                ("albedo", "#1f77b4", "o", "Albedo (α×β grid)"),
                ("free_standalone", "#d62728", "^", "Free Standalone (α×β grid)"),
            ]:
                xs, ys = [], []
                for a in alphas:
                    for b in betas:
                        row = gidx.get((sub, mode, a, b))
                        if row and row["M_rgb_mae_mean"] != "":
                            xs.append(float(row["M_rgb_mae_mean"]))
                            ys.append(float(row[ym]))
                ax.scatter(xs, ys, c=col, marker=mk, s=48, alpha=0.82, label=lbl, edgecolors="white", linewidths=0.5)
                # Highlight R6 baseline (0.25, 0.50) and full (1.0, 1.0)
                for (aa, bb, tag) in [(0.25, 0.50, "0.25/0.5"), (1.0, 1.0, "1/1")]:
                    rr = gidx.get((sub, mode, aa, bb))
                    if rr and rr["M_rgb_mae_mean"] != "":
                        ax.annotate(
                            f"{'A' if mode=='albedo' else 'F'}({tag})",
                            (float(rr["M_rgb_mae_mean"]), float(rr[ym])),
                            textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=col, fontweight="bold",
                        )
            # Overlay OFAT d=1.40 / a=1.40 at full anchor
            for mode, col in [("albedo", "#0d47a1"), ("free_standalone", "#8e0000")]:
                for orow in ofat_rows:
                    if orow["subset"] == sub and orow["mode"] == mode and orow["anchor"] == "full" and (float(orow["d_ratio_bound"]) == 1.4 or float(orow["a_ratio_bound"]) == 1.4):
                        ax.scatter(
                            [float(orow["M_rgb_mae_mean"])], [float(orow[ym])],
                            c=col, marker="s", s=56, alpha=0.9, edgecolors="gold", linewidths=1.0,
                        )
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
            ax.set_xlabel("Mean M RGB MAE (edit strength on M)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{c_lbl}: Edit Magnitude vs Preservation", fontsize=10.5, fontweight="bold")
            ax.grid(True, alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Round 6.1 Pareto Trade-off: Edit Magnitude vs Geographic/Structural Preservation\n(Squares with gold border = OFAT clipping 1.40 at α=1, β=1)", fontsize=12, fontweight="bold")
    fig.savefig(fig_dir / "pareto_tradeoff.png", dpi=150)
    plt.close(fig)

    # 3. Clipping OFAT plot (All subset, orig vs full anchor, Albedo vs Free)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, param, other, title in [
        (axes[0], "d_ratio_bound", "a_ratio_bound", "OFAT d_ratio_bound (a_bound=1.20 fixed)"),
        (axes[1], "a_ratio_bound", "d_ratio_bound", "OFAT a_ratio_bound (d_bound=1.20 fixed)"),
    ]:
        for anchor, ls in [("orig", "--"), ("full", "-")]:
            for mode, col, mk in [("albedo", "#1f77b4", "o"), ("free_standalone", "#d62728", "^")]:
                pts = sorted(
                    [
                        r for r in ofat_rows
                        if r["subset"] == "All" and r["anchor"] == anchor and r["mode"] == mode and abs(float(r[other]) - 1.2) < 1e-6
                    ],
                    key=lambda x: float(x[param]),
                )
                if pts:
                    xs = [float(p[param]) for p in pts]
                    ys = [float(p["M_rgb_mae_mean"]) for p in pts]
                    ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, linewidth=2.0, label=f"{'Albedo' if mode=='albedo' else 'Free'} ({anchor})")
        ax.set_xticks([1.1, 1.2, 1.4])
        ax.set_xlabel(param)
        ax.set_ylabel("Mean M RGB MAE (All, n=17)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("One-Factor-At-A-Time Clipping Bound Sensitivity (Orig 0.25/0.5 vs Full 1.0/1.0)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "clipping_ofat.png", dpi=150)
    plt.close(fig)


def cmd_publish(args: argparse.Namespace) -> None:
    report_dir = Path(args.report_dir)
    r6_cfg, _ = _load_cfg(args.r6_config)
    r61_cfg, _ = _load_cfg(args.r61_config)
    manifest = json.loads((report_dir / "native-manifest.json").read_text(encoding="utf-8"))
    slot_ids = r6_cfg["reference_baseline"]["slots"]
    records = [json.loads((report_dir / "staged" / f"{sid}.json").read_text(encoding="utf-8")) for sid in slot_ids]

    # 1. per-slot.csv (all 20 slots x 58 canonical configs = 1,160 rows)
    ps_rows: list[dict[str, Any]] = []
    for rec in records:
        s = rec["sample"]
        cov = rec["coverage"]
        r60 = rec["configs"]["R6.0"]
        d0 = r60["gpu_metrics"]["dino_cosine"]
        g0 = r60["gpu_metrics"]["depth_consistency"]
        sh0 = r60["diagnostics"]["indep_shadow_gap"]
        lc0 = r60["diagnostics"]["indep_local_luma_contrast"]
        for cid, entry in rec["configs"].items():
            gm = entry["gpu_metrics"]
            dg = entry["diagnostics"]
            sat = entry["saturation"]
            inv = entry["invariants"]
            ps_rows.append({
                "sample_id": s["sample_id"],
                "source_id": s["source_id"],
                "group": s["group"],
                "condition": s["executed_condition"],
                "M_fraction": cov["M_fraction"],
                "P_fraction": cov["P_fraction"],
                "sky_unavailable": cov["sky_unavailable"],
                "config_id": cid,
                "groups": ";".join(entry["groups"]),
                "aliases": ";".join(entry["aliases"]),
                "mode": entry["mode"],
                "alpha": entry["alpha"],
                "beta": entry["beta"],
                "beta_effective": entry["beta_effective"],
                "d_ratio_bound": entry["d_ratio_bound"],
                "a_ratio_bound": entry["a_ratio_bound"],
                "matched_to": entry["matched_to"] or "",
                "anchor": entry["anchor"] or "",
                "metric_source": entry["metric_source"],
                "lpips_original": gm["lpips_original"],
                "lpips_T": gm["lpips_T"],
                "lpips_R42": gm["lpips_R42"],
                "dino_cosine": gm["dino_cosine"],
                "delta_dino_vs_R60": gm["dino_cosine"] - d0,
                "depth_consistency": gm["depth_consistency"],
                "delta_depth_vs_R60": (gm["depth_consistency"] - g0) if (gm["depth_consistency"] is not None and g0 is not None) else "",
                "M_rgb_mae": dg["M_rgb_mae"] if dg["M_rgb_mae"] is not None else "",
                "M_log_y_shift_abs": dg["M_log_y_shift_abs"] if dg["M_log_y_shift_abs"] is not None else "",
                "M_chroma_l2": dg["M_chroma_l2"] if dg["M_chroma_l2"] is not None else "",
                "M_lap_ratio": dg["M_lap_ratio"] if dg["M_lap_ratio"] is not None else "",
                "M_highpass_corr": dg["M_highpass_corr"] if dg["M_highpass_corr"] is not None else "",
                "indep_local_luma_contrast": dg["indep_local_luma_contrast"] if dg["indep_local_luma_contrast"] is not None else "",
                "delta_indep_local_contrast": (dg["indep_local_luma_contrast"] - lc0) if (dg["indep_local_luma_contrast"] is not None and lc0 is not None) else "",
                "indep_shadow_gap": dg["indep_shadow_gap"] if dg["indep_shadow_gap"] is not None else "",
                "delta_indep_shadow_gap": (dg["indep_shadow_gap"] - sh0) if (dg["indep_shadow_gap"] is not None and sh0 is not None) else "",
                "sky_fg_chroma_dist": dg["sky_fg_chroma_dist"] if dg["sky_fg_chroma_dist"] is not None else "",
                "indep_sky_fg_luma_gap": dg["indep_sky_fg_luma_gap"] if dg["indep_sky_fg_luma_gap"] is not None else "",
                "b_saturated": sat["b_saturated"],
                "c_saturated": sat["c_saturated"],
                "d_sat_fraction": sat["d_sat_fraction"],
                "a_sat_fraction": sat["a_sat_fraction"],
                "l_clamp_fraction": sat["l_clamp_fraction"],
                "pre_clip_fraction": sat["pre_clip_fraction"],
                "post_clip_fraction": sat["post_clip_fraction"],
                "changed_fraction": sat["changed_fraction"],
                "M_changed_fraction": sat["M_changed_fraction"],
                "keep_pixel_error": inv["keep_pixel_error"],
                "ui_pixel_error": inv["ui_pixel_error"],
                "outside_M_pixel_error": inv["outside_M_pixel_error"],
                "output_pixel_hash": entry["output_pixel_hash"],
            })

    with (report_dir / "per-slot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ps_rows[0].keys()))
        w.writeheader()
        w.writerows(ps_rows)

    # Helper to aggregate a list of per-slot rows for one config
    def _agg_rows(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
        def _stats(col: str) -> tuple[int, Any, Any, Any, Any, Any]:
            vs = [float(r[col]) for r in rows_sub if r[col] not in ("", None)]
            if not vs:
                return 0, "", "", "", "", ""
            arr = np.asarray(vs, dtype=np.float64)
            return len(vs), float(arr.mean()), float(arr.std()), float(np.median(arr)), float(arr.min()), float(arr.max())

        out: dict[str, Any] = {
            "n_slots": len(rows_sub),
            "slots_changed_hash": sum(1 for r in rows_sub if float(r["changed_fraction"]) > 0),
            "b_sat_slots": sum(1 for r in rows_sub if r["b_saturated"]),
            "c_sat_slots": sum(1 for r in rows_sub if r["c_saturated"]),
            "max_keep_err": max(int(r["keep_pixel_error"]) for r in rows_sub),
            "max_ui_err": max(int(r["ui_pixel_error"]) for r in rows_sub),
            "max_outside_err": max(int(r["outside_M_pixel_error"]) for r in rows_sub),
        }
        for col in (
            "lpips_original", "lpips_T", "lpips_R42", "dino_cosine", "delta_dino_vs_R60",
            "depth_consistency", "delta_depth_vs_R60", "M_rgb_mae", "M_log_y_shift_abs",
            "M_chroma_l2", "M_lap_ratio", "M_highpass_corr",
            "indep_local_luma_contrast", "delta_indep_local_contrast",
            "indep_shadow_gap", "delta_indep_shadow_gap",
            "sky_fg_chroma_dist", "indep_sky_fg_luma_gap",
            "d_sat_fraction", "a_sat_fraction", "l_clamp_fraction", "pre_clip_fraction", "changed_fraction",
        ):
            n, mu, sd, med, mn, mx = _stats(col)
            out[f"{col}_n"] = n
            out[f"{col}_mean"] = mu
            out[f"{col}_std"] = sd
            out[f"{col}_median"] = med
            out[f"{col}_min"] = mn
            out[f"{col}_max"] = mx
        return out

    # Map canonical + aliases per slot for easy lookup
    by_slot_alias: dict[str, dict[str, dict[str, Any]]] = {}
    for row in ps_rows:
        d = by_slot_alias.setdefault(row["sample_id"], {})
        d[row["config_id"]] = row
        for al in row["aliases"].split(";"):
            if al:
                d[al] = row

    subsets = [
        ("All", lambda s: True),
        ("A", lambda s: s.startswith("A")),
        ("C", lambda s: s.startswith("C")),
        ("ActiveM", lambda s: float(by_slot_alias[s]["R6.0"]["M_fraction"]) > 0),
        ("ActiveSkyM", lambda s: float(by_slot_alias[s]["R6.0"]["M_fraction"]) > 0 and not by_slot_alias[s]["R6.0"]["sky_unavailable"]),
    ]

    # 2. ablation-summary.csv
    ab_ids = [
        "R6.0", "R6.1", "R6.2", "R6.2-Free-Shared", "R6.2-Free", "R6.2-Free-Shared-Matched", "R6.2-Free-Matched",
        "R6.3", "R6.3-Free-Shared", "R6.3-Free", "R6.3-Free-Shared-Matched", "R6.3-Free-Matched",
    ]
    ab_rows = []
    for sub_name, pred in subsets:
        sids = [s for s in slot_ids if pred(s)]
        for cid in ab_ids:
            sub_r = [by_slot_alias[s][cid] for s in sids]
            ab_rows.append({"subset": sub_name, "config_id": cid, "mode": sub_r[0]["mode"], **_agg_rows(sub_r)})
    with (report_dir / "ablation-summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)

    # 3. sensitivity-grid.csv (full 4x5 grid expanded for both albedo and free_standalone)
    grid_rows = []
    for sub_name, pred in subsets:
        sids = [s for s in slot_ids if pred(s)]
        for mode in ("albedo", "free_standalone"):
            tag = "albedo" if mode == "albedo" else "free"
            for a in r61_cfg["sensitivity_grid"]["alphas"]:
                for b in r61_cfg["sensitivity_grid"]["betas"]:
                    alias = f"grid_{tag}_a{float(a):.2f}_b{float(b):.2f}"
                    sub_r = [by_slot_alias[s][alias] for s in sids]
                    grid_rows.append({
                        "subset": sub_name, "mode": mode, "alpha": float(a), "beta": float(b),
                        "canonical_id": sub_r[0]["config_id"], **_agg_rows(sub_r),
                    })
    with (report_dir / "sensitivity-grid.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    # 4. clipping-ofat.csv
    ofat_rows = []
    for sub_name, pred in subsets[:3]:  # All, A, C
        sids = [s for s in slot_ids if pred(s)]
        for anch in r61_cfg["clipping_ofat"]["anchors"]:
            aname = anch["name"]
            for mode in r61_cfg["clipping_ofat"]["modes"]:
                tag = "albedo" if mode == "albedo" else "free"
                seen_pair = set()
                for db, abnd in (
                    [(float(x), 1.2) for x in r61_cfg["clipping_ofat"]["d_ratio_bounds"]]
                    + [(1.2, float(x)) for x in r61_cfg["clipping_ofat"]["a_ratio_bounds"]]
                ):
                    if (db, abnd) in seen_pair:
                        continue
                    seen_pair.add((db, abnd))
                    alias = f"clip_{tag}_{aname}_d{db:.2f}_a{abnd:.2f}"
                    sub_r = [by_slot_alias[s][alias] for s in sids]
                    ofat_rows.append({
                        "subset": sub_name, "anchor": aname, "alpha": float(anch["alpha"]), "beta": float(anch["beta"]),
                        "mode": mode, "d_ratio_bound": db, "a_ratio_bound": abnd,
                        "canonical_id": sub_r[0]["config_id"], **_agg_rows(sub_r),
                    })
    with (report_dir / "clipping-ofat.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ofat_rows[0].keys()))
        w.writeheader()
        w.writerows(ofat_rows)

    # 5. paired-comparisons.csv (exact paired differences + exact two-sided sign test)
    pairs = [
        ("R6.2_vs_R6.2-Free-Shared", "R6.2", "R6.2-Free-Shared"),
        ("R6.2_vs_R6.2-Free", "R6.2", "R6.2-Free"),
        ("R6.2_vs_R6.2-Free-Shared-Matched", "R6.2", "R6.2-Free-Shared-Matched"),
        ("R6.2_vs_R6.2-Free-Matched", "R6.2", "R6.2-Free-Matched"),
        ("R6.3_vs_R6.3-Free-Shared", "R6.3", "R6.3-Free-Shared"),
        ("R6.3_vs_R6.3-Free", "R6.3", "R6.3-Free"),
        ("R6.3_vs_R6.3-Free-Shared-Matched", "R6.3", "R6.3-Free-Shared-Matched"),
        ("R6.3_vs_R6.3-Free-Matched", "R6.3", "R6.3-Free-Matched"),
        ("Full_Albedo_vs_Free", "grid_albedo_a1.00_b1.00", "grid_free_a1.00_b1.00"),
        ("Full_Albedo_vs_Orig_R6.3", "grid_albedo_a1.00_b1.00", "R6.3"),
        ("Full_Free_vs_Orig_R6.3-Free", "grid_free_a1.00_b1.00", "R6.3-Free"),
    ]
    pair_rows = []
    for sub_name, pred in subsets[:4]:
        sids = [s for s in slot_ids if pred(s)]
        for pname, ca, cb in pairs:
            for col in ("dino_cosine", "depth_consistency", "lpips_R42", "M_rgb_mae", "M_log_y_shift_abs", "M_highpass_corr", "indep_local_luma_contrast", "indep_shadow_gap"):
                diffs = []
                for s in sids:
                    va, vb = by_slot_alias[s][ca][col], by_slot_alias[s][cb][col]
                    if va not in ("", None) and vb not in ("", None):
                        diffs.append(float(va) - float(vb))
                if not diffs:
                    continue
                arr = np.asarray(diffs, dtype=np.float64)
                pos, neg, tie, pval = _exact_sign_test_p(diffs)
                pair_rows.append({
                    "subset": sub_name, "comparison": pname, "A": ca, "B": cb, "metric": col,
                    "n": len(diffs), "mean_A_minus_B": float(arr.mean()), "std": float(arr.std()),
                    "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max()),
                    "n_pos": pos, "n_neg": neg, "n_tie": tie, "sign_test_p_two_sided": pval,
                })
    with (report_dir / "paired-comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)

    # 6. configuration.csv & reproducibility.csv
    cfg_rows = [
        {"section": "protocol", "key": "protocol_version", "value": r61_cfg["protocol_version"]},
        {"section": "ablation", "key": "baseline_alpha_beta", "value": f"{r61_cfg['ablation']['baseline_alpha']}/{r61_cfg['ablation']['baseline_beta']}"},
        {"section": "sensitivity_grid", "key": "alphas", "value": str(r61_cfg["sensitivity_grid"]["alphas"])},
        {"section": "sensitivity_grid", "key": "betas", "value": str(r61_cfg["sensitivity_grid"]["betas"])},
        {"section": "clipping_ofat", "key": "d_ratio_bounds", "value": str(r61_cfg["clipping_ofat"]["d_ratio_bounds"])},
        {"section": "clipping_ofat", "key": "a_ratio_bounds", "value": str(r61_cfg["clipping_ofat"]["a_ratio_bounds"])},
        {"section": "independent_metrics", "key": "shadow_delta_threshold", "value": r61_cfg["independent_metrics"]["shadow_delta_threshold"]},
        {"section": "gallery", "key": "blind_review_seed", "value": r61_cfg["blind_review_seed"]},
    ]
    with (report_dir / "configuration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "key", "value"])
        w.writeheader()
        w.writerows(cfg_rows)

    rep_rows = []
    for rec in records:
        s = rec["sample"]
        tc = rec["timing_and_cache"]
        rep_rows.append({
            "sample_id": s["sample_id"],
            "source_id": s["source_id"],
            "condition": s["executed_condition"],
            "r42_expected_pixel_hash": rec["r42_expected_pixel_hash"],
            "r60_pixel_hash": rec["configs"]["R6.0"]["output_pixel_hash"],
            "r60_bit_exact": rec["r42_expected_pixel_hash"] == rec["configs"]["R6.0"]["output_pixel_hash"],
            "albedo_pixel_hash": rec["albedo_pixel_hash"],
            "r6_parity_verified": ";".join(rec["r6_parity_verified"]),
            "r6_cache_hits": tc["r6_cache_hits"],
            "r61_hash_dedup_hits": tc["r61_hash_dedup_hits"],
            "new_gpu_evals": tc["new_gpu_evals"],
            "precompute_cpu_s": round(tc["precompute_cpu_seconds"], 3),
            "compositing_cpu_s": round(tc["compositing_cpu_seconds"], 3),
            "diagnostics_cpu_s": round(tc["diagnostics_cpu_seconds"], 3),
            "gpu_eval_s": round(tc["gpu_eval_seconds"], 3),
        })
    with (report_dir / "reproducibility.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)

    # 7. Generate publication figures (heatmaps, Pareto, OFAT clipping)
    _make_plots(report_dir, grid_rows, ofat_rows)

    # 8. Interactive HTML gallery WITH Original (X) prominently in cards + slider + Blind Review
    notes: dict[str, str] = {}
    vr_path = report_dir / "visual-review.csv"
    if vr_path.exists():
        with vr_path.open(newline="", encoding="utf-8") as f:
            notes = {r["sample_id"]: r.get("observation", "") for r in csv.DictReader(f)}

    rng_blind = random.Random(int(r61_cfg["blind_review_seed"]))
    display_order = [
        ("X", "Original (X)"),
        ("T", "Exposure T"),
        ("R6.0", "R6.0 (R4.2)"),
        ("R6.2", "R6.2 (Albedo)"),
        ("R6.2-Free-Shared", "R6.2-Free (Shared)"),
        ("R6.2-Free", "R6.2-Free (Standalone)"),
        ("R6.2-Free-Matched", "R6.2-Free (Matched)"),
        ("R6.3", "R6.3 (Sky+Albedo)"),
        ("R6.3-Free-Shared", "R6.3-Free (Shared)"),
        ("R6.3-Free", "R6.3-Free (Standalone)"),
        ("R6.3-Free-Matched", "R6.3-Free (Matched)"),
        ("grid_albedo_a0.50_b0.50", "Albedo (0.5, 0.5)"),
        ("grid_free_a0.50_b0.50", "Free (0.5, 0.5)"),
        ("grid_albedo_a1.00_b1.00", "Albedo (1.0, 1.0)"),
        ("grid_free_a1.00_b1.00", "Free (1.0, 1.0)"),
        ("clip_albedo_full_d1.40_a1.20", "Albedo (1,1 d=1.4)"),
        ("clip_albedo_full_d1.20_a1.40", "Albedo (1,1 a=1.4)"),
        ("clip_free_full_d1.40_a1.20", "Free (1,1 d=1.4)"),
        ("clip_free_full_d1.20_a1.40", "Free (1,1 a=1.4)"),
    ]
    blind_candidates = ["R6.0", "R6.2", "R6.2-Free", "R6.3", "R6.3-Free", "grid_albedo_a1.00_b1.00", "grid_free_a1.00_b1.00"]

    js_slots: dict[str, Any] = {}
    cards = []
    for rec in records:
        s = rec["sample"]
        sid = s["sample_id"]
        cond = s["executed_condition"]
        files = manifest["slots"][sid]
        cands = [k for k in blind_candidates if k in files]
        shuffled = list(cands)
        rng_blind.shuffle(shuffled)
        blind_map = {f"Option {chr(65 + i)}": k for i, k in enumerate(shuffled)}
        js_slots[sid] = {
            "source_id": s["source_id"], "group": s["group"], "condition": cond,
            "files": files, "blind_order": blind_map,
        }
        tiles = []
        for k, lbl in display_order:
            if k not in files:
                continue
            tiles.append(
                f'<figure class="tile"><a href="{escape(files[k])}" class="open-native" data-slot="{sid}" data-key="{k}">'
                f'<img src="{escape(files[k])}" alt="{sid} {escape(lbl)}" loading="lazy"></a>'
                f'<figcaption>{escape(lbl)}</figcaption></figure>'
            )
        cfgs = rec["configs"]
        cov = rec["coverage"]
        note_html = f'<p class="note"><strong>Agent review:</strong> {escape(notes[sid])}</p>' if notes.get(sid) else ""
        cards.append(
            f'<section class="card" data-cond="{cond}" id="{sid}">'
            f'<div class="card-head"><h2>{sid} · {escape(s["source_id"])}</h2>'
            f'<span class="badge">{cond}</span><span class="badge">{escape(s["group"])}</span>'
            f'<span class="meta">K={cov["K_fraction"]*100:.1f}% · M={cov["M_fraction"]*100:.1f}% · P={cov["P_fraction"]*100:.1f}% · '
            f'R6.0 DINO={cfgs["R6.0"]["gpu_metrics"]["dino_cosine"]:.4f} · '
            f'R6.3={cfgs["R6.3"]["gpu_metrics"]["dino_cosine"]:.4f} vs Free={cfgs["R6.3-Free"]["gpu_metrics"]["dino_cosine"]:.4f} · '
            f'Full(1,1) Alb={cfgs["grid_albedo_a1.00_b1.00"]["gpu_metrics"]["dino_cosine"]:.4f} vs Free={cfgs["grid_free_a1.00_b1.00"]["gpu_metrics"]["dino_cosine"]:.4f}</span>'
            f'<button class="btn open-slider" data-slot="{sid}">Slider (X / R6.0 / Variants)</button>'
            f'<a class="btn" href="boards/{sid}.jpg" target="_blank">3×3 Board</a></div>'
            f'{note_html}<div class="grid">{"".join(tiles)}</div></section>'
        )

    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>GeoCERA Round 6.1 — Albedo Ablation & Sensitivity Gallery (20 B3 A/C Slots)</title>
<style>
body{{margin:0;background:#0e131b;color:#e6eef8;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
header{{position:sticky;top:0;z-index:20;background:#141b26;border-bottom:1px solid #263245;padding:12px 18px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}}
header h1{{font-size:17px;margin:0;margin-right:auto}}
.btn{{background:#223047;color:#e6eef8;border:1px solid #384e70;border-radius:6px;padding:6px 10px;font-size:12px;cursor:pointer;text-decoration:none}}
.btn:hover,.btn.active{{background:#34517d;border-color:#6aa3ff}}
main{{padding:16px;max-width:1700px;margin:auto}}
.banner{{background:#172233;border-left:4px solid #6aa3ff;padding:10px 14px;border-radius:6px;margin-bottom:14px;font-size:13px;line-height:1.5}}
.card{{background:#141b26;border:1px solid #253145;border-radius:10px;padding:12px;margin-bottom:16px}}
.card-head{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}}
.card-head h2{{font-size:15px;margin:0}}
.badge{{background:#24344d;color:#9cc4ff;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:600}}
.meta{{font-size:12px;color:#9eb1cc;margin-right:auto}}
.note{{font-size:12.5px;color:#cfdcf0;background:#101722;padding:7px 10px;border-radius:6px;margin:4px 0 10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:8px}}
.tile{{margin:0;background:#0c1118;border:1px solid #222e42;border-radius:6px;overflow:hidden}}
.tile img{{width:100%;height:auto;display:block}}
.tile figcaption{{font-size:11.5px;padding:4px 7px;color:#b8c9e0;text-align:center}}
#modal{{display:none;position:fixed;inset:0;background:rgba(5,8,13,.93);z-index:100;padding:14px;overflow:auto}}
#modal.open{{display:flex;flex-direction:column;align-items:center}}
.mbar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;width:100%;max-width:1550px}}
.mbar select{{background:#1d2a3d;color:#fff;border:1px solid #41597d;border-radius:5px;padding:5px 8px;font-size:12px}}
.cmp-wrap{{position:relative;max-width:1536px;width:100%;border:1px solid #3c5273;overflow:hidden;user-select:none}}
.cmp-wrap.zoom11{{overflow:auto;max-height:78vh}}
.cmp-wrap img.base{{width:100%;height:auto;display:block}}
.cmp-wrap.zoom11 img.base,.cmp-wrap.zoom11 img.over{{width:1536px;max-width:none;height:662px}}
.cmp-top{{position:absolute;inset:0;overflow:hidden;width:50%;border-right:2px solid #ffd54f}}
.cmp-top img.over{{width:100%;max-width:none;height:auto;display:block}}
.lbl-l,.lbl-r{{position:absolute;top:10px;background:rgba(10,15,24,.82);padding:4px 8px;border-radius:5px;font-size:12px;font-weight:600;pointer-events:none}}
.lbl-l{{left:10px;color:#ffd54f}} .lbl-r{{right:10px;color:#80d8ff}}
input[type=range]{{width:100%;max-width:1536px;margin-top:8px}}
</style>
</head>
<body>
<header>
  <h1>GeoCERA Round 6.1 · Albedo Ablation &amp; Sensitivity (20 B3 A/C Slots · Native 1536×662)</h1>
  <button class="btn active" onclick="filterCond('ALL',this)">All (20)</button>
  <button class="btn" onclick="filterCond('A',this)">Cond A (10)</button>
  <button class="btn" onclick="filterCond('C',this)">Cond C (10)</button>
  <a class="btn" href="README.md">README</a>
</header>
<main>
  <div class="banner">
    <strong>Ghi chú:</strong> Mọi so sánh đều đi kèm ảnh gốc <strong>Original (X)</strong>, <strong>Exposure T</strong> và baseline <strong>R6.0 (R4.2)</strong> ở độ phân giải gốc <code>1536×662</code>.
    Bấm <em>Slider</em> trên bất kỳ slot nào để kéo so sánh trực tiếp, bật <strong>Zoom 1:1 native</strong> hoặc <strong>Blind Review</strong> (seed cố định <code>{r61_cfg['blind_review_seed']}</code> + nút <em>Reveal ID</em>).
    Mọi nhận xét trong gallery là <em>agent qualitative review</em>, không phải human evaluation độc lập.
  </div>
  {"".join(cards)}
</main>
<div id="modal">
  <div class="mbar">
    <strong id="mtitle" style="margin-right:auto"></strong>
    <label>Trái: <select id="selL" onchange="updateSliderImgs()"></select></label>
    <label>Phải: <select id="selR" onchange="updateSliderImgs()"></select></label>
    <button class="btn" id="btnZoom" onclick="toggleZoom()">Zoom 1:1 Native</button>
    <button class="btn" id="btnBlind" onclick="toggleBlind()">Blind Review</button>
    <button class="btn" id="btnReveal" style="display:none" onclick="revealBlind()">Reveal ID</button>
    <button class="btn" onclick="closeModal()">Đóng [Esc]</button>
  </div>
  <div class="cmp-wrap" id="cmpWrap">
    <img class="base" id="imgR" alt="Right">
    <div class="cmp-top" id="cmpTop"><img class="over" id="imgL" alt="Left"></div>
    <span class="lbl-l" id="lblL"></span><span class="lbl-r" id="lblR"></span>
  </div>
  <input id="rng" type="range" min="0" max="100" value="50" oninput="setSplit(this.value)">
</div>
<script>
const SLOTS = {json.dumps(js_slots)};
let curSlot = null, blindMode = false, revealed = false, zoom11 = false;
function filterCond(c, btn){{
  document.querySelectorAll('header .btn').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  document.querySelectorAll('.card').forEach(el=>{{el.style.display=(c==='ALL'||el.dataset.cond===c)?'':'none';}});
}}
function populateSelects(defL, defR){{
  const info = SLOTS[curSlot];
  const selL = document.getElementById('selL'), selR = document.getElementById('selR');
  selL.innerHTML = ''; selR.innerHTML = '';
  const entries = blindMode ? Object.entries(info.blind_order).map(([opt, k])=>[opt, info.files[k], k]) : Object.keys(info.files).map(k=>[k, info.files[k], k]);
  entries.forEach(([label, url, realK])=>{{
    const o1 = new Option(label, label); o1.dataset.url=url; o1.dataset.real=realK;
    const o2 = new Option(label, label); o2.dataset.url=url; o2.dataset.real=realK;
    selL.add(o1); selR.add(o2);
  }});
  selL.value = blindMode ? entries[0][0] : (info.files[defL] ? defL : entries[0][0]);
  selR.value = blindMode ? entries[Math.min(1, entries.length-1)][0] : (info.files[defR] ? defR : entries[Math.min(1, entries.length-1)][0]);
  updateSliderImgs();
}}
function updateSliderImgs(){{
  const selL = document.getElementById('selL'), selR = document.getElementById('selR');
  const oL = selL.selectedOptions[0], oR = selR.selectedOptions[0];
  document.getElementById('imgL').src = oL.dataset.url;
  document.getElementById('imgR').src = oR.dataset.url;
  document.getElementById('lblL').textContent = (blindMode && revealed) ? `${{oL.value}} = ${{oL.dataset.real}}` : oL.value;
  document.getElementById('lblR').textContent = (blindMode && revealed) ? `${{oR.value}} = ${{oR.dataset.real}}` : oR.value;
  syncOverlayWidth();
}}
function syncOverlayWidth(){{
  const base = document.getElementById('imgR'), over = document.getElementById('imgL');
  if(!zoom11 && base.clientWidth) over.style.width = base.clientWidth + 'px';
  else if(zoom11) over.style.width = '1536px';
}}
function setSplit(v){{ document.getElementById('cmpTop').style.width = v + '%'; syncOverlayWidth(); }}
function openSlider(sid, defL='X', defR='R6.3-Free'){{
  curSlot = sid; blindMode = false; revealed = false; zoom11 = false;
  document.getElementById('cmpWrap').classList.remove('zoom11');
  document.getElementById('btnZoom').classList.remove('active');
  document.getElementById('btnBlind').classList.remove('active');
  document.getElementById('btnReveal').style.display = 'none';
  document.getElementById('mtitle').textContent = `${{sid}} · ${{SLOTS[sid].source_id}} (${{SLOTS[sid].condition}} / ${{SLOTS[sid].group}})`;
  populateSelects(defL, defR);
  document.getElementById('modal').classList.add('open');
  document.getElementById('rng').value = 50; setSplit(50);
  setTimeout(syncOverlayWidth, 80);
}}
function toggleZoom(){{
  zoom11 = !zoom11;
  document.getElementById('cmpWrap').classList.toggle('zoom11', zoom11);
  document.getElementById('btnZoom').classList.toggle('active', zoom11);
  syncOverlayWidth();
}}
function toggleBlind(){{
  blindMode = !blindMode; revealed = false;
  document.getElementById('btnBlind').classList.toggle('active', blindMode);
  document.getElementById('btnReveal').style.display = blindMode ? '' : 'none';
  populateSelects('X', 'R6.3-Free');
}}
function revealBlind(){{ revealed = true; updateSliderImgs(); }}
function closeModal(){{ document.getElementById('modal').classList.remove('open'); }}
document.querySelectorAll('.open-slider').forEach(b=>b.addEventListener('click',()=>openSlider(b.dataset.slot)));
document.querySelectorAll('.open-native').forEach(a=>a.addEventListener('click',e=>{{e.preventDefault(); openSlider(a.dataset.slot, 'X', a.dataset.key);}}));
window.addEventListener('resize', syncOverlayWidth);
window.addEventListener('keydown', e=>{{if(e.key==='Escape') closeModal();}});
</script>
</body>
</html>
"""
    (report_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Published Round 6.1 CSVs, figures, and interactive gallery -> {report_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="GeoCERA Round 6.1 Export & Publish")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--r6-config", type=Path, required=True)
    p_exp.add_argument("--r61-config", type=Path, required=True)
    p_exp.add_argument("--run-root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--r6-config", type=Path, required=True)
    p_pub.add_argument("--r61-config", type=Path, required=True)
    p_pub.add_argument("--report-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    else:
        cmd_publish(args)


if __name__ == "__main__":
    main()
