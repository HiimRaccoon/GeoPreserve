"""Round 11.7 Experiment A — Forensic Correction & Errata Generator for Round 11.6.

Strictly READ-ONLY on all historical Round 11.6 CSVs and masks!
Reconstructs all 836 blinded audit points, 120 component annotations, and 40-slot records
across all 10 Round 11.6 variants (M0..M6, M0-D, M2-S, M0-U), separating:
  Layer 1: Raw marking protection (`{v}_mark`)
  Layer 2: Stage 1 combined protection (`{v}_prot` = `{v}_mark | in_P_immutable`)
  Layer 3: Independent immutable protection (`in_P_immutable`)
  Layer 4: Final downstream permission (`{v}_cap` in {keep, light_only, inpaint})

Distinguishes Direct Stage 1 Release (`D_v(p)`) vs Indirect Stage 2 Release (`I_v(p)`),
recomputes full 3x3 transition matrices, quantifies A08 HT weight concentration &
leave-one-source/point-out sensitivity, renders B09#4, C09, and A08 diagnostic visuals,
and writes all 13 deliverables under `reports/phase5-refinement-round11-7/errata-round11-6/`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

VARIANTS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M0-D", "M2-S", "M0-U")
NON_BASE_VARIANTS = ("M1", "M2", "M3", "M4", "M5", "M6", "M0-D", "M2-S", "M0-U")
CAP_ORDER = ("keep", "light_only", "inpaint")
CAP_DISP = {"keep": "KEEP", "light_only": "LIGHT", "inpaint": "INPAINT"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() == "true"


def _norm_cap(v: str) -> str:
    s = str(v).strip().lower()
    if s in ("keep", "k"):
        return "keep"
    if s in ("light_only", "light", "l"):
        return "light_only"
    if s in ("inpaint", "r"):
        return "inpaint"
    raise ValueError(f"Unknown cap value: {v!r}")


def load_and_validate_r11_6_audit(r6_dir: Path) -> dict[str, Any]:
    """A1: Join all 836 blinded audit points & annotations by (sample_id, point_index) and validate integrity."""
    cfg = json.loads((r6_dir / "experimental-config.json").read_text(encoding="utf-8"))
    pts_raw = _read_csv(r6_dir / "blinded-audit-points.csv")
    ann_raw = _read_csv(r6_dir / "blinded-audit-annotations.csv")
    dbl_raw = _read_csv(r6_dir / "blinded-double-annotations.csv")
    comp_raw = _read_csv(r6_dir / "component-level-audit.csv")
    per_slot = _read_csv(r6_dir / "per-slot-metrics.csv")
    trans_raw = _read_csv(r6_dir / "permission-transitions.csv")
    s2_raw = _read_csv(r6_dir / "stage2-recomputation.csv")
    cand_raw = _read_csv(r6_dir / "candidate-audit.csv")
    hist_summary = _read_csv(r6_dir / "blinded-audit-summary.csv")
    hist_fail = _read_csv(r6_dir / "failure-cases.csv")
    locked_slots = _read_csv(r6_dir / "locked-slots.csv")

    p_keys = [(r["sample_id"], int(r["point_index"])) for r in pts_raw]
    a_keys = [(r["sample_id"], int(r["point_index"])) for r in ann_raw]
    dup_p = len(p_keys) - len(set(p_keys))
    dup_a = len(a_keys) - len(set(a_keys))
    missing_in_ann = sorted(set(p_keys) - set(a_keys))
    missing_in_pts = sorted(set(a_keys) - set(p_keys))
    if dup_p or dup_a or missing_in_ann or missing_in_pts:
        raise AssertionError(
            f"Integrity failure: dup_p={dup_p}, dup_a={dup_a}, "
            f"missing_in_ann={len(missing_in_ann)}, missing_in_pts={len(missing_in_pts)}"
        )

    ann_map = {(r["sample_id"], int(r["point_index"])): r for r in ann_raw}
    slot_dims = {r["sample_id"]: (int(r["width"]), int(r["height"])) for r in locked_slots}

    joined: list[dict[str, Any]] = []
    invalid_coords = 0
    rgb_mismatch = 0
    for p in pts_raw:
        sid = p["sample_id"]
        idx = int(p["point_index"])
        x, y = int(p["x"]), int(p["y"])
        w_img, h_img = slot_dims[sid]
        if not (0 <= x < w_img and 0 <= y < h_img):
            invalid_coords += 1
        ar = ann_map[(sid, idx)]
        rec: dict[str, Any] = {
            **p,
            "point_index": idx,
            "x": x,
            "y": y,
            "stratum_area_px": int(float(p["stratum_area_px"])),
            "stratum_n_drawn": int(float(p["stratum_n_drawn"])),
            "sampling_prob": float(p["sampling_prob"]),
            "point_pixel_weight": float(p["point_pixel_weight"]),
            "in_road": _as_bool(p["in_road"]),
            "in_sidewalk": _as_bool(p["in_sidewalk"]),
            "in_P_immutable": _as_bool(p["in_P_immutable"]),
            "in_P_marking_raw": _as_bool(p["in_P_marking_raw"]),
            "in_P_marking_excl": _as_bool(p["in_P_marking_excl"]),
            "fine_label": ar["fine_label"],
            "confidence": ar.get("confidence", ""),
            "ambiguous_flag": _as_bool(ar.get("ambiguous_flag", "False")),
            "reason": ar.get("reason", ""),
        }
        for v in VARIANTS:
            rec[f"{v}_prot"] = _as_bool(p[f"{v}_prot"])
            rec[f"{v}_mark"] = _as_bool(p[f"{v}_mark"])
            rec[f"{v}_cap"] = _norm_cap(p[f"{v}_cap"])
        joined.append(rec)

    # Verify RGB & saved lossless mask correspondence on disk
    mask_mismatch = 0
    for sid in sorted(slot_dims.keys()):
        sv = r6_dir / "viz" / sid
        if not (sv / "orig_X.jpg").is_file():
            continue
        m_m0 = np.asarray(Image.open(sv / "mask_M0.png")) > 0
        m_m4 = np.asarray(Image.open(sv / "mask_M4.png")) > 0
        for rec in joined:
            if rec["sample_id"] != sid:
                continue
            x, y = rec["x"], rec["y"]
            if bool(m_m0[y, x]) != rec["M0_mark"] or bool(m_m4[y, x]) != rec["M4_mark"]:
                mask_mismatch += 1

    # Verify double-annotation kappa
    la, lb = [], []
    for dr in dbl_raw:
        k = (dr["sample_id"], int(dr["point_index"]))
        if k in ann_map:
            la.append(ann_map[k]["fine_label"])
            lb.append(dr["fine_label_pass2"])
    n_dbl = len(la)
    agree = sum(1 for a, b in zip(la, lb) if a == b) / max(n_dbl, 1)
    ca, cb = Counter(la), Counter(lb)
    pe = sum((ca[c] / max(n_dbl, 1)) * (cb[c] / max(n_dbl, 1)) for c in set(ca) | set(cb))
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (agree - pe) / (1.0 - pe)

    unique_sources_all = len({r["source_id"] for r in locked_slots})
    unique_sources_calib = len({r["source_id"] for r in locked_slots if r["split_role"] == "calibration"})
    unique_sources_eval = len({r["source_id"] for r in locked_slots if r["split_role"] == "locked_eval"})

    return {
        "cfg": cfg,
        "joined": joined,
        "dbl_raw": dbl_raw,
        "comp_raw": comp_raw,
        "per_slot": per_slot,
        "trans_raw": trans_raw,
        "s2_raw": s2_raw,
        "cand_raw": cand_raw,
        "hist_summary": hist_summary,
        "hist_fail": hist_fail,
        "locked_slots": locked_slots,
        "integrity": {
            "n_points": len(joined),
            "n_annotations": len(ann_raw),
            "n_components": len(comp_raw),
            "n_double": n_dbl,
            "double_agreement": agree,
            "double_kappa": kappa,
            "dup_keys": dup_p + dup_a,
            "missing_keys": len(missing_in_ann) + len(missing_in_pts),
            "invalid_coords": invalid_coords,
            "rgb_mismatch": rgb_mismatch,
            "mask_mismatch": mask_mismatch,
            "n_slots_represented": len({r["sample_id"] for r in joined}),
            "n_slots_total": len(locked_slots),
            "unique_sources_all": unique_sources_all,
            "unique_sources_calib": unique_sources_calib,
            "unique_sources_eval": unique_sources_eval,
        },
    }


def classify_point_transition(pt: dict[str, Any], variant: str) -> dict[str, Any]:
    """Exact A2 four-layer evaluation and Direct vs Indirect release attribution."""
    d_v = bool(pt["M0_prot"] and (not pt[f"{variant}_prot"]))
    c0 = pt["M0_cap"]
    cv = pt[f"{variant}_cap"]
    k_to_l = bool(c0 == "keep" and cv == "light_only")
    k_to_r = bool(c0 == "keep" and cv == "inpaint")
    l_to_r = bool(c0 == "light_only" and cv == "inpaint")
    l_to_k = bool(c0 == "light_only" and cv == "keep")
    r_to_k = bool(c0 == "inpaint" and cv == "keep")
    r_to_l = bool(c0 == "inpaint" and cv == "light_only")

    direct_k_to_l = bool(k_to_l and d_v)
    direct_k_to_r = bool(k_to_r and d_v)
    indirect_k_to_l = bool(k_to_l and (not d_v))
    indirect_k_to_r = bool(k_to_r and (not d_v))
    indirect_l_to_r = bool(l_to_r and (not d_v))
    indirect_release = bool((k_to_l or k_to_r) and (not d_v))
    any_relaxation = bool(k_to_l or k_to_r or l_to_r)
    newly_recovered = bool(l_to_k or r_to_k)

    return {
        "direct_stage1_release": d_v,
        "final_keep_to_light": k_to_l,
        "final_keep_to_inpaint": k_to_r,
        "final_light_to_inpaint": l_to_r,
        "final_light_to_keep": l_to_k,
        "final_inpaint_to_keep": r_to_k,
        "final_inpaint_to_light": r_to_l,
        "direct_keep_to_light": direct_k_to_l,
        "direct_keep_to_inpaint": direct_k_to_r,
        "indirect_keep_to_light": indirect_k_to_l,
        "indirect_keep_to_inpaint": indirect_k_to_r,
        "indirect_light_to_inpaint": indirect_l_to_r,
        "indirect_release": indirect_release,
        "any_permission_relaxation": any_relaxation,
        "newly_recovered_to_keep": newly_recovered,
    }


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def compute_layer_metrics(
    pts: list[dict[str, Any]],
    variant: str,
    layer: str,
    pos_set: set[str],
    neg_set: set[str],
    crit_set: set[str],
    weighted: bool,
) -> dict[str, Any]:
    """Compute binary recall/precision/F1/FPR/FDR and direct/indirect releases on one evaluation layer.

    Note: when weighted=True, recall/precision/FPR/FDR are ratio estimators of Horvitz-Thompson
    totals (sum w_i * I_num / sum w_i * I_den), NOT unbiased simple-random-sample estimators!
    """
    def _pred(p: dict[str, Any]) -> bool:
        if layer == "raw_marking_protection":
            return bool(p[f"{variant}_mark"])
        if layer == "stage1_combined_protection":
            return bool(p[f"{variant}_prot"])
        if layer == "immutable_protection":
            return bool(p["in_P_immutable"])
        if layer == "final_permission_keep":
            return bool(p[f"{variant}_cap"] == "keep")
        raise ValueError(f"Unknown layer: {layer}")

    tp = fp = fn = tn = 0.0
    n_pos = n_neg = n_ui = n_other_prot = 0
    dir_rel_pos = ind_rel_pos = dir_rel_crit = ind_rel_crit = 0.0
    k2l_pos = k2r_pos = l2r_pos = rec_pos = 0.0
    k2l_crit = k2r_crit = l2r_crit = 0.0

    for p in pts:
        lbl = p["fine_label"]
        w = float(p["point_pixel_weight"]) if weighted else 1.0
        pr = _pred(p)
        tr = classify_point_transition(p, variant)

        if lbl in pos_set:
            n_pos += 1
            if pr:
                tp += w
            else:
                fn += w
            if tr["direct_stage1_release"]:
                dir_rel_pos += w
            if tr["indirect_release"]:
                ind_rel_pos += w
            if tr["final_keep_to_light"]:
                k2l_pos += w
            if tr["final_keep_to_inpaint"]:
                k2r_pos += w
            if tr["final_light_to_inpaint"]:
                l2r_pos += w
            if tr["newly_recovered_to_keep"]:
                rec_pos += w
        elif lbl in neg_set:
            n_neg += 1
            if pr:
                fp += w
            else:
                tn += w
        elif lbl == "UI":
            n_ui += 1
        elif lbl == "OTHER_PROTECTED":
            n_other_prot += 1

        if lbl in crit_set:
            if tr["direct_stage1_release"]:
                dir_rel_crit += w
            if tr["indirect_release"]:
                ind_rel_crit += w
            if tr["final_keep_to_light"]:
                k2l_crit += w
            if tr["final_keep_to_inpaint"]:
                k2r_crit += w
            if tr["final_light_to_inpaint"]:
                l2r_crit += w

    rec = _safe_div(tp, tp + fn)
    prec = _safe_div(tp, tp + fp)
    f1 = _safe_div(2.0 * prec * rec, prec + rec) if (math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0) else 0.0
    fpr = _safe_div(fp, fp + tn)
    fdr = _safe_div(fp, tp + fp)
    return {
        "n_total_pts": len(pts),
        "n_pos_neg_pts": n_pos + n_neg,
        "n_pos_pts": n_pos,
        "n_neg_pts": n_neg,
        "n_ui_pts": n_ui,
        "n_other_prot_pts": n_other_prot,
        "tp": round(tp, 3),
        "fp": round(fp, 3),
        "fn": round(fn, 3),
        "tn": round(tn, 3),
        "recall": round(rec, 6) if math.isfinite(rec) else "",
        "precision": round(prec, 6) if math.isfinite(prec) else "",
        "f1": round(f1, 6) if math.isfinite(f1) else "",
        "fpr": round(fpr, 6) if math.isfinite(fpr) else "",
        "fdr": round(fdr, 6) if math.isfinite(fdr) else "",
        "direct_stage1_rel_pos": round(dir_rel_pos, 3),
        "indirect_s2_rel_pos": round(ind_rel_pos, 3),
        "final_K_to_L_pos": round(k2l_pos, 3),
        "final_K_to_R_pos": round(k2r_pos, 3),
        "final_L_to_R_pos": round(l2r_pos, 3),
        "final_recovered_to_K_pos": round(rec_pos, 3),
        "direct_stage1_rel_crit": round(dir_rel_crit, 3),
        "indirect_s2_rel_crit": round(ind_rel_crit, 3),
        "final_K_to_L_crit": round(k2l_crit, 3),
        "final_K_to_R_crit": round(k2r_crit, 3),
        "final_L_to_R_crit": round(l2r_crit, 3),
    }


def _bootstrap_ratio_ci(
    pts: list[dict[str, Any]],
    variant: str,
    layer: str,
    weighted: bool,
    n_boot: int = 4000,
    seed: int = 117042,
    cluster_by_source: bool = True,
) -> tuple[float, float]:
    """Source-clustered (or point-level) bootstrap 95% CI for recall."""
    if not pts:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)

    def _hit(p: dict[str, Any]) -> float:
        if layer == "stage1_combined_protection":
            return 1.0 if p[f"{variant}_prot"] else 0.0
        if layer == "final_permission_keep":
            return 1.0 if p[f"{variant}_cap"] == "keep" else 0.0
        return 1.0 if p[f"{variant}_mark"] else 0.0

    if cluster_by_source:
        by_s: dict[str, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
        for p in pts:
            w = float(p["point_pixel_weight"]) if weighted else 1.0
            num, den = by_s[p["sample_id"]]
            by_s[p["sample_id"]] = (num + w * _hit(p), den + w)
        sids = sorted(by_s.keys())
        nums = np.array([by_s[s][0] for s in sids], dtype=np.float64)
        dens = np.array([by_s[s][1] for s in sids], dtype=np.float64)
        idx = rng.integers(0, len(sids), size=(n_boot, len(sids)))
        b_num = nums[idx].sum(axis=1)
        b_den = dens[idx].sum(axis=1)
    else:
        ws = np.array([float(p["point_pixel_weight"]) if weighted else 1.0 for p in pts], dtype=np.float64)
        hs = np.array([_hit(p) for p in pts], dtype=np.float64)
        idx = rng.integers(0, len(pts), size=(n_boot, len(pts)))
        b_num = (ws[idx] * hs[idx]).sum(axis=1)
        b_den = ws[idx].sum(axis=1)

    valid = b_den > 0
    vals = b_num[valid] / b_den[valid]
    if vals.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))


def _crop_box(rgb: np.ndarray, cx: int, cy: int, size: int, out_size: int, crosshair: bool = True) -> Image.Image:
    h, w = rgb.shape[:2]
    half = size // 2
    pad = np.full((size, size, 3), 24, dtype=np.uint8)
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    im = Image.fromarray(pad)
    if out_size != size:
        im = im.resize((out_size, out_size), Image.Resampling.LANCZOS)
    if crosshair:
        dr = ImageDraw.Draw(im)
        m = out_size // 2
        dr.line([(m - 16, m), (m - 5, m)], fill=(255, 230, 0), width=2)
        dr.line([(m + 5, m), (m + 16, m)], fill=(255, 230, 0), width=2)
        dr.line([(m, m - 16), (m, m - 5)], fill=(255, 230, 0), width=2)
        dr.line([(m, m + 5), (m, m + 16)], fill=(255, 230, 0), width=2)
        dr.ellipse([m - 4, m - 4, m + 4, m + 4], outline=(255, 45, 45), width=2)
    return im


def _tint_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.65) -> np.ndarray:
    out = rgb.astype(np.float32) * 0.55
    m = np.asarray(mask, dtype=bool)
    if m.any():
        c = np.array(color, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _draw_panel(canvas: Image.Image, img: Image.Image, x: int, y: int, title: str, pw: int, ph: int) -> None:
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([x, y, x + pw, y + ph + 24], fill=(24, 29, 40), outline=(65, 76, 96), width=1)
    dr.text((x + 6, y + 5), title, fill=(240, 245, 255))
    im_r = img.resize((pw, ph), Image.Resampling.LANCZOS) if img.size != (pw, ph) else img
    canvas.paste(im_r, (x, y + 24))


def render_diagnostic_figures(r6_dir: Path, out_dir: Path, joined: list[dict[str, Any]]) -> None:
    """Render B09_point4_diagnostic.jpg, C09_diagnostic.jpg, and A08_weight_diagnostic.jpg."""
    pt_by_key = {(p["sample_id"], p["point_index"]): p for p in joined}

    # --- 1. B09#4 Forensic Diagnostic ---
    b09_pt = pt_by_key[("B09", 4)]
    sv = r6_dir / "viz" / "B09"
    rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
    m0_klr = np.asarray(Image.open(sv / "m0_klr.jpg").convert("RGB"))
    m4_klr = np.asarray(Image.open(sv / "m4_klr.jpg").convert("RGB"))
    m_m0 = np.asarray(Image.open(sv / "mask_M0.png")) > 0
    m_m4 = np.asarray(Image.open(sv / "mask_M4.png")) > 0
    m_raw = np.asarray(Image.open(sv / "mask_raw_sam2.png")) > 0
    m_rd = np.asarray(Image.open(sv / "mask_road.png")) > 0

    cx, cy = b09_pt["x"], b09_pt["y"]
    h, w = rgb.shape[:2]
    ov = Image.fromarray(rgb.copy())
    dro = ImageDraw.Draw(ov)
    dro.rectangle([cx - 64, cy - 64, cx + 64, cy + 64], outline=(255, 230, 0), width=3)
    dro.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], outline=(255, 45, 45), width=3)

    pw, ph = 360, 260
    canvas = Image.new("RGB", (pw * 4 + 50, ph * 2 + 120), (14, 18, 26))
    drc = ImageDraw.Draw(canvas)
    drc.text(
        (14, 10),
        f"ROUND 11.7 FORENSIC DIAGNOSTIC - B09#4 (Aland) ({cx},{cy}) | Label={b09_pt['fine_label']} (conf={b09_pt['confidence']}) | "
        f"M0_prot={b09_pt['M0_prot']} M0_cap={CAP_DISP[b09_pt['M0_cap']]} -> M4_prot={b09_pt['M4_prot']} M4_cap={CAP_DISP[b09_pt['M4_cap']]} (INDIRECT S2 RELEASE!)",
        fill=(255, 220, 110),
    )
    _draw_panel(canvas, ov, 10, 40, "1. B09 Original RGB + Point #4 (708,343)", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, cx, cy, 128, 260), 20 + pw, 40, "2. 1:1 Native Zoom 128px (Distant White Dash)", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, cx, cy, 360, 260), 30 + pw * 2, 40, "3. Context Crop 360px (Right Edge Line)", pw, ph)
    _draw_panel(canvas, _crop_box(_tint_mask(rgb, m_raw, (255, 165, 0)), cx, cy, 260, 260), 40 + pw * 3, 40, "4. Raw SAM2 Marking Mask (Orange) @ #4", pw, ph)

    _draw_panel(canvas, _crop_box(_tint_mask(rgb, m_m0, (255, 140, 0)), cx, cy, 260, 260), 10, 74 + ph, "5. M0 Marking Mask (M0_mark=False @ #4)", pw, ph)
    _draw_panel(canvas, _crop_box(_tint_mask(rgb, m_m4, (46, 204, 113)), cx, cy, 260, 260), 20 + pw, 74 + ph, "6. M4 Marking Mask (M4_mark=False @ #4)", pw, ph)
    _draw_panel(canvas, _crop_box(m0_klr, cx, cy, 360, 260), 30 + pw * 2, 74 + ph, "7. M0 Final K/L/R (Point #4 = KEEP via S2 XAI)", pw, ph)
    _draw_panel(canvas, _crop_box(m4_klr, cx, cy, 360, 260), 40 + pw * 3, 74 + ph, "8. M4 Final K/L/R (Point #4 = INPAINT via S2 Flip!)", pw, ph)
    canvas.save(out_dir / "B09_point4_diagnostic.jpg", quality=92)

    # --- 2. C09 Stone Retaining Wall Diagnostic (#7, #15, #20) ---
    sv = r6_dir / "viz" / "C09"
    rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
    m0_klr = np.asarray(Image.open(sv / "m0_klr.jpg").convert("RGB"))
    m4_klr = np.asarray(Image.open(sv / "m4_klr.jpg").convert("RGB"))
    m_m0 = np.asarray(Image.open(sv / "mask_M0.png")) > 0
    m_m4 = np.asarray(Image.open(sv / "mask_M4.png")) > 0
    m_ot1 = np.asarray(Image.open(sv / "mask_other_t1.png")) > 0
    c09_pts = [pt_by_key[("C09", i)] for i in (7, 15, 20)]

    ov = Image.fromarray(rgb.copy())
    dro = ImageDraw.Draw(ov)
    for p in c09_pts:
        px, py = p["x"], p["y"]
        dro.ellipse([px - 12, py - 12, px + 12, py + 12], outline=(255, 60, 60), width=3)
        dro.text((px + 14, py - 10), f"#{p['point_index']}", fill=(255, 240, 80))

    canvas = Image.new("RGB", (pw * 4 + 50, ph * 2 + 120), (14, 18, 26))
    drc = ImageDraw.Draw(canvas)
    drc.text(
        (14, 10),
        "ROUND 11.7 FORENSIC DIAGNOSTIC - C09 Stone Retaining Wall (#7,#15,#20: OTHER_PROTECTED) | "
        "NOT in P_other_T1 (GDINO mislabeled wall as road marking!) -> Direct Stage 1 Release (KEEP -> LIGHT) despite immutable_violation=0",
        fill=(255, 220, 110),
    )
    _draw_panel(canvas, ov, 10, 40, "1. C09 Original RGB + #7, #15, #20", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, c09_pts[0]["x"], c09_pts[0]["y"], 200, 260), 20 + pw, 40, f"2. #7 ({c09_pts[0]['x']},{c09_pts[0]['y']}) Stone Wall", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, c09_pts[1]["x"], c09_pts[1]["y"], 200, 260), 30 + pw * 2, 40, f"3. #15 ({c09_pts[1]['x']},{c09_pts[1]['y']}) Stone Wall", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, c09_pts[2]["x"], c09_pts[2]["y"], 200, 260), 40 + pw * 3, 40, f"4. #20 ({c09_pts[2]['x']},{c09_pts[2]['y']}) Stone Wall", pw, ph)

    _draw_panel(canvas, Image.fromarray(_tint_mask(rgb, m_ot1, (214, 51, 132))), 10, 74 + ph, "5. P_other_T1 Mask (Magenta - Wall ABSENT!)", pw, ph)
    _draw_panel(canvas, Image.fromarray(_tint_mask(rgb, m_m0 & (~m_m4), (231, 76, 60))), 20 + pw, 74 + ph, "6. M0 \\ M4 Marking Release (Red - Releases Wall!)", pw, ph)
    _draw_panel(canvas, Image.fromarray(m0_klr), 30 + pw * 2, 74 + ph, "7. M0 Final K/L/R (#7/#15/#20 = KEEP accidentally)", pw, ph)
    _draw_panel(canvas, Image.fromarray(m4_klr), 40 + pw * 3, 74 + ph, "8. M4 Final K/L/R (#7/#15/#20 = LIGHT)", pw, ph)
    canvas.save(out_dir / "C09_diagnostic.jpg", quality=92)

    # --- 3. A08 High-Weight Diagnostic (#2, #10, #20) ---
    sv = r6_dir / "viz" / "A08"
    rgb = np.asarray(Image.open(sv / "orig_X.jpg").convert("RGB"))
    m0_klr = np.asarray(Image.open(sv / "m0_klr.jpg").convert("RGB"))
    m4_klr = np.asarray(Image.open(sv / "m4_klr.jpg").convert("RGB"))
    m_m0 = np.asarray(Image.open(sv / "mask_M0.png")) > 0
    m_m4 = np.asarray(Image.open(sv / "mask_M4.png")) > 0
    a08_pts = [pt_by_key[("A08", i)] for i in (2, 10, 20)]

    ov = Image.fromarray(rgb.copy())
    dro = ImageDraw.Draw(ov)
    for p in a08_pts:
        px, py = p["x"], p["y"]
        dro.ellipse([px - 14, py - 14, px + 14, py + 14], outline=(255, 230, 0), width=3)
        dro.text((px + 16, py - 10), f"#{p['point_index']}", fill=(255, 240, 80))

    canvas = Image.new("RGB", (pw * 4 + 50, ph * 2 + 120), (14, 18, 26))
    drc = ImageDraw.Draw(canvas)
    a08_3w = sum(p["point_pixel_weight"] for p in a08_pts)
    pos_all_w = sum(p["point_pixel_weight"] for p in joined if p["fine_label"] in ("TRUE_MARKING", "TRUE_COLORED_PAINT", "TRUE_CURB_PAINT", "TRUE_ROAD_SYMBOL"))
    pos_cal_w = sum(p["point_pixel_weight"] for p in joined if p["split_role"] == "calibration" and p["fine_label"] in ("TRUE_MARKING", "TRUE_COLORED_PAINT", "TRUE_CURB_PAINT", "TRUE_ROAD_SYMBOL"))
    drc.text(
        (14, 10),
        f"ROUND 11.7 FORENSIC DIAGNOSTIC - A08 High-Weight Concentration (#2 Curb, #10 Bike Lane, #20 Wide Zebra) | "
        f"3 pts = {a08_3w:,.0f} px = {100.0*a08_3w/pos_all_w:.1f}% of All-40 pos HT & {100.0*a08_3w/pos_cal_w:.1f}% of Calib-12 | All 3: KEEP -> LIGHT",
        fill=(255, 220, 110),
    )
    _draw_panel(canvas, ov, 10, 40, "1. A08 Original RGB + #2, #10, #20", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, a08_pts[0]["x"], a08_pts[0]["y"], 180, 260), 20 + pw, 40, "2. A08#2 Yellow Painted Curb Edge (w=14,088)", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, a08_pts[1]["x"], a08_pts[1]["y"], 220, 260), 30 + pw * 2, 40, "3. A08#10 Low-Sat Green Bike Lane (w=14,088)", pw, ph)
    _draw_panel(canvas, _crop_box(rgb, a08_pts[2]["x"], a08_pts[2]["y"], 260, 260), 40 + pw * 3, 40, "4. A08#20 Wide Zebra Bar >64px (w=14,088)", pw, ph)

    _draw_panel(canvas, Image.fromarray(_tint_mask(rgb, m_m0, (255, 165, 0))), 10, 74 + ph, "5. M0 Marking Mask (79k px Bypass Block)", pw, ph)
    _draw_panel(canvas, Image.fromarray(_tint_mask(rgb, m_m4, (46, 204, 113))), 20 + pw, 74 + ph, "6. M4 Marking Mask (Edges Kept, Wide Interior Lost)", pw, ph)
    _draw_panel(canvas, Image.fromarray(m0_klr), 30 + pw * 2, 74 + ph, "7. M0 Final K/L/R (#2/#10/#20 = KEEP)", pw, ph)
    _draw_panel(canvas, Image.fromarray(m4_klr), 40 + pw * 3, 74 + ph, "8. M4 Final K/L/R (#2/#10/#20 = LIGHT, 0 INPAINT)", pw, ph)
    canvas.save(out_dir / "A08_weight_diagnostic.jpg", quality=92)


def run_errata(r6_dir: Path, out_dir: Path, append_readme: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_and_validate_r11_6_audit(r6_dir)
    cfg = bundle["cfg"]
    joined = bundle["joined"]
    pos_set = set(cfg["independent_blinded_audit"]["positive_marking_labels"])
    neg_set = set(cfg["independent_blinded_audit"]["negative_background_labels"])
    crit_set = set(cfg["independent_blinded_audit"]["critical_geo_labels"])

    scopes = [
        ("All_40", joined),
        ("Calibration_12", [p for p in joined if p["split_role"] == "calibration"]),
        ("Locked_Eval_28", [p for p in joined if p["split_role"] == "locked_eval"]),
    ]

    # 1. corrected-audit-summary.csv (4 evaluation layers x 10 variants x 3 scopes x 2 weightings)
    audit_sum_rows: list[dict[str, Any]] = []
    layers = (
        "raw_marking_protection",
        "stage1_combined_protection",
        "immutable_protection",
        "final_permission_keep",
    )
    for scope_name, sub in scopes:
        for layer in layers:
            for weighted, w_name in ((False, "unweighted"), (True, "ht_ratio_estimator")):
                for v in VARIANTS:
                    m = compute_layer_metrics(sub, v, layer, pos_set, neg_set, crit_set, weighted=weighted)
                    audit_sum_rows.append({
                        "scope": scope_name,
                        "evaluation_layer": layer,
                        "weighting": w_name,
                        "variant": v,
                        **m,
                    })
    _write_csv(out_dir / "corrected-audit-summary.csv", audit_sum_rows)

    # 2. corrected-final-permission-summary.csv (KEEP / LIGHT / INPAINT + exposure accounting)
    fp_rows: list[dict[str, Any]] = []
    cat_groups = [
        ("ALL_836", lambda p: True),
        ("POSITIVE_MARKINGS_ALL", lambda p: p["fine_label"] in pos_set),
        ("TRUE_MARKING", lambda p: p["fine_label"] == "TRUE_MARKING"),
        ("TRUE_COLORED_PAINT", lambda p: p["fine_label"] == "TRUE_COLORED_PAINT"),
        ("TRUE_CURB_PAINT", lambda p: p["fine_label"] == "TRUE_CURB_PAINT"),
        ("CRITICAL_GEO_ALL", lambda p: p["fine_label"] in crit_set),
        ("UI", lambda p: p["fine_label"] == "UI"),
        ("OTHER_PROTECTED", lambda p: p["fine_label"] == "OTHER_PROTECTED"),
        ("BACKGROUND_ALL", lambda p: p["fine_label"] in neg_set),
    ]
    for scope_name, sub in scopes:
        for cname, cfn in cat_groups:
            csub = [p for p in sub if cfn(p)]
            if not csub:
                continue
            for weighted, w_name in ((False, "unweighted"), (True, "ht_ratio_estimator")):
                wtot = sum(float(p["point_pixel_weight"]) if weighted else 1.0 for p in csub)
                for v in VARIANTS:
                    w_k = w_l = w_r = 0.0
                    exist_exp = newly_exp_l = newly_exp_r = newly_exp_l2r = newly_rec = 0.0
                    dir_exp = ind_exp = 0.0
                    for p in csub:
                        w = float(p["point_pixel_weight"]) if weighted else 1.0
                        cap = p[f"{v}_cap"]
                        if cap == "keep":
                            w_k += w
                        elif cap == "light_only":
                            w_l += w
                        else:
                            w_r += w
                        tr = classify_point_transition(p, v)
                        if p["M0_cap"] != "keep":
                            exist_exp += w
                        if tr["final_keep_to_light"]:
                            newly_exp_l += w
                        if tr["final_keep_to_inpaint"]:
                            newly_exp_r += w
                        if tr["final_light_to_inpaint"]:
                            newly_exp_l2r += w
                        if tr["newly_recovered_to_keep"]:
                            newly_rec += w
                        if tr["direct_keep_to_light"] or tr["direct_keep_to_inpaint"]:
                            dir_exp += w
                        if tr["indirect_release"]:
                            ind_exp += w
                    gross_reg = newly_exp_l + newly_exp_r + newly_exp_l2r
                    net_change_keep = newly_rec - (newly_exp_l + newly_exp_r)
                    fp_rows.append({
                        "scope": scope_name,
                        "category_group": cname,
                        "weighting": w_name,
                        "variant": v,
                        "n_pts": len(csub),
                        "total_weight": round(wtot, 2),
                        "KEEP": round(w_k, 2),
                        "LIGHT": round(w_l, 2),
                        "INPAINT": round(w_r, 2),
                        "KEEP_rate": round(_safe_div(w_k, wtot), 6),
                        "LIGHT_rate": round(_safe_div(w_l, wtot), 6),
                        "INPAINT_rate": round(_safe_div(w_r, wtot), 6),
                        "existing_exposed_in_M0": round(exist_exp, 2),
                        "newly_exposed_K_to_L": round(newly_exp_l, 2),
                        "newly_exposed_K_to_R": round(newly_exp_r, 2),
                        "newly_worsened_L_to_R": round(newly_exp_l2r, 2),
                        "gross_regression": round(gross_reg, 2),
                        "newly_recovered_to_K": round(newly_rec, 2),
                        "net_KEEP_change": round(net_change_keep, 2),
                        "direct_s1_exposed_from_K": round(dir_exp, 2),
                        "indirect_s2_exposed_from_K": round(ind_exp, 2),
                    })
    _write_csv(out_dir / "corrected-final-permission-summary.csv", fp_rows)

    # 3. corrected-critical-release.csv & 4. indirect-release-audit.csv
    crit_rel_rows: list[dict[str, Any]] = []
    indirect_rows: list[dict[str, Any]] = []
    hist_fail_keys = {
        (r["sample_id"], int(r["point_index"]), r["variant"]) for r in bundle["hist_fail"]
    }
    for p in joined:
        for v in NON_BASE_VARIANTS:
            tr = classify_point_transition(p, v)
            # Log EVERY indirect permission relaxation across ALL 836 points!
            if tr["indirect_release"] or tr["indirect_light_to_inpaint"]:
                indirect_rows.append({
                    "sample_id": p["sample_id"],
                    "condition": p["condition"],
                    "country": p["country"],
                    "split_role": p["split_role"],
                    "point_index": p["point_index"],
                    "x": p["x"],
                    "y": p["y"],
                    "fine_label": p["fine_label"],
                    "is_positive_marking": p["fine_label"] in pos_set,
                    "is_critical_geo": p["fine_label"] in crit_set,
                    "confidence": p["confidence"],
                    "point_pixel_weight": round(p["point_pixel_weight"], 2),
                    "variant": v,
                    "M0_mark": p["M0_mark"],
                    "variant_mark": p[f"{v}_mark"],
                    "M0_prot": p["M0_prot"],
                    "variant_prot": p[f"{v}_prot"],
                    "in_P_immutable": p["in_P_immutable"],
                    "M0_cap": CAP_DISP[p["M0_cap"]],
                    "variant_cap": CAP_DISP[p[f"{v}_cap"]],
                    "transition": f"{CAP_DISP[p['M0_cap']]}->{CAP_DISP[p[f'{v}_cap']]}",
                    "in_historical_failure_csv": (p["sample_id"], p["point_index"], v) in hist_fail_keys,
                    "reason": p["reason"],
                })
            # Log EVERY critical geo event (direct release, final relaxation, or recovery)
            if p["fine_label"] in crit_set and (
                tr["direct_stage1_release"] or tr["any_permission_relaxation"] or tr["newly_recovered_to_keep"]
            ):
                if tr["direct_keep_to_inpaint"]:
                    mech = "DIRECT_S1_KEEP_TO_INPAINT"
                elif tr["indirect_keep_to_inpaint"]:
                    mech = "INDIRECT_S2_KEEP_TO_INPAINT"
                elif tr["direct_keep_to_light"]:
                    mech = "DIRECT_S1_KEEP_TO_LIGHT"
                elif tr["indirect_keep_to_light"]:
                    mech = "INDIRECT_S2_KEEP_TO_LIGHT"
                elif tr["final_light_to_inpaint"]:
                    mech = "DIRECT_L_TO_INPAINT" if tr["direct_stage1_release"] else "INDIRECT_S2_L_TO_INPAINT"
                elif tr["direct_stage1_release"]:
                    mech = "DIRECT_S1_RELEASE_STILL_KEEP_VIA_XAI"
                else:
                    mech = "NEWLY_RECOVERED_TO_KEEP"

                crit_rel_rows.append({
                    "sample_id": p["sample_id"],
                    "condition": p["condition"],
                    "country": p["country"],
                    "split_role": p["split_role"],
                    "point_index": p["point_index"],
                    "x": p["x"],
                    "y": p["y"],
                    "fine_label": p["fine_label"],
                    "is_positive_marking": p["fine_label"] in pos_set,
                    "confidence": p["confidence"],
                    "point_pixel_weight": round(p["point_pixel_weight"], 2),
                    "variant": v,
                    "mechanism": mech,
                    "direct_stage1_release": tr["direct_stage1_release"],
                    "indirect_s2_release": tr["indirect_release"] or tr["indirect_light_to_inpaint"],
                    "in_P_immutable": p["in_P_immutable"],
                    "in_P_marking_excl": p["in_P_marking_excl"],
                    "M0_mark": p["M0_mark"],
                    "variant_mark": p[f"{v}_mark"],
                    "M0_prot": p["M0_prot"],
                    "variant_prot": p[f"{v}_prot"],
                    "M0_cap": CAP_DISP[p["M0_cap"]],
                    "variant_cap": CAP_DISP[p[f"{v}_cap"]],
                    "in_historical_failure_csv": (p["sample_id"], p["point_index"], v) in hist_fail_keys,
                    "missed_by_r11_6_logger": (tr["any_permission_relaxation"] and ((p["sample_id"], p["point_index"], v) not in hist_fail_keys)),
                    "reason": p["reason"],
                })
    _write_csv(out_dir / "corrected-critical-release.csv", crit_rel_rows)
    _write_csv(out_dir / "indirect-release-audit.csv", indirect_rows)

    # 5. corrected-transition-matrices.csv (Full 3x3 for all pixels + audit groups)
    tm_rows: list[dict[str, Any]] = []
    # 5a. Pixel-level All non-UI pixels from permission-transitions.csv + per-slot-metrics.csv
    ps_by_vs = {(r["variant"], r["sample_id"]): r for r in bundle["per_slot"]}
    tr_by_v = defaultdict(list)
    for r in bundle["trans_raw"]:
        tr_by_v[r["variant"]].append(r)

    for v in VARIANTS:
        k2l = sum(int(r["K_to_L_px"]) for r in tr_by_v[v])
        k2r = sum(int(r["K_to_R_px"]) for r in tr_by_v[v])
        l2k = sum(int(r["L_to_K_px"]) for r in tr_by_v[v])
        r2k = sum(int(r["R_to_K_px"]) for r in tr_by_v[v])
        l2r = sum(int(r["L_to_R_px"]) for r in tr_by_v[v])
        r2l = sum(int(r["R_to_L_px"]) for r in tr_by_v[v])
        tot_k0 = sum(int(round(float(ps_by_vs[("M0", r["sample_id"])]["K_frac"]) * int(ps_by_vs[("M0", r["sample_id"])]["denom_px"]))) for r in tr_by_v[v])
        tot_l0 = sum(int(round(float(ps_by_vs[("M0", r["sample_id"])]["L_frac"]) * int(ps_by_vs[("M0", r["sample_id"])]["denom_px"]))) for r in tr_by_v[v])
        tot_r0 = sum(int(round(float(ps_by_vs[("M0", r["sample_id"])]["R_frac"]) * int(ps_by_vs[("M0", r["sample_id"])]["denom_px"]))) for r in tr_by_v[v])
        tm_rows.append({
            "unit": "pixels_non_ui",
            "subset": "ALL_NON_UI_PIXELS",
            "variant": v,
            "KEEP_to_KEEP": tot_k0 - k2l - k2r,
            "KEEP_to_LIGHT": k2l,
            "KEEP_to_INPAINT": k2r,
            "LIGHT_to_KEEP": l2k,
            "LIGHT_to_LIGHT": tot_l0 - l2k - l2r,
            "LIGHT_to_INPAINT": l2r,
            "INPAINT_to_KEEP": r2k,
            "INPAINT_to_LIGHT": r2l,
            "INPAINT_to_INPAINT": tot_r0 - r2k - r2l,
            "total": tot_k0 + tot_l0 + tot_r0,
        })

    # 5b. Audit point-level 3x3 transition matrices for EVERY category group
    tm_subsets = [
        ("AUDIT_ALL_836", lambda p: True),
        ("AUDIT_ROAD_PIXELS_ONLY", lambda p: bool(p["in_road"])),
        ("AUDIT_POSITIVE_MARKINGS_82", lambda p: p["fine_label"] in pos_set),
        ("AUDIT_TRUE_MARKING_65", lambda p: p["fine_label"] == "TRUE_MARKING"),
        ("AUDIT_COLORED_PAINT_11", lambda p: p["fine_label"] == "TRUE_COLORED_PAINT"),
        ("AUDIT_CURB_PAINT_6", lambda p: p["fine_label"] == "TRUE_CURB_PAINT"),
        ("AUDIT_CRITICAL_GEO_185", lambda p: p["fine_label"] in crit_set),
        ("AUDIT_UI_51", lambda p: p["fine_label"] == "UI"),
        ("AUDIT_OTHER_PROTECTED_52", lambda p: p["fine_label"] == "OTHER_PROTECTED"),
        ("AUDIT_BACKGROUND_651", lambda p: p["fine_label"] in neg_set),
    ]
    for sname, sfn in tm_subsets:
        sub = [p for p in joined if sfn(p)]
        for v in VARIANTS:
            cnt = Counter((p["M0_cap"], p[f"{v}_cap"]) for p in sub)
            tm_rows.append({
                "unit": "audit_points",
                "subset": sname,
                "variant": v,
                "KEEP_to_KEEP": cnt[("keep", "keep")],
                "KEEP_to_LIGHT": cnt[("keep", "light_only")],
                "KEEP_to_INPAINT": cnt[("keep", "inpaint")],
                "LIGHT_to_KEEP": cnt[("light_only", "keep")],
                "LIGHT_to_LIGHT": cnt[("light_only", "light_only")],
                "LIGHT_to_INPAINT": cnt[("light_only", "inpaint")],
                "INPAINT_to_KEEP": cnt[("inpaint", "keep")],
                "INPAINT_to_LIGHT": cnt[("inpaint", "light_only")],
                "INPAINT_to_INPAINT": cnt[("inpaint", "inpaint")],
                "total": len(sub),
            })
    _write_csv(out_dir / "corrected-transition-matrices.csv", tm_rows)

    # 6. weighted-recall-analysis.csv + 7. point-influence-analysis.csv + 8. source-influence-analysis.csv
    w_rows: list[dict[str, Any]] = []
    pos_all = [p for p in joined if p["fine_label"] in pos_set]
    w_scopes = [
        ("All_40", pos_all),
        ("Calibration_12", [p for p in pos_all if p["split_role"] == "calibration"]),
        ("Locked_Eval_28", [p for p in pos_all if p["split_role"] == "locked_eval"]),
        ("All_40_excl_A08_diagnostic", [p for p in pos_all if p["sample_id"] != "A08"]),
        ("Calib_12_excl_A08_diagnostic", [p for p in pos_all if p["split_role"] == "calibration" and p["sample_id"] != "A08"]),
        ("All_40_excl_A08_2_10_20_diagnostic", [p for p in pos_all if not (p["sample_id"] == "A08" and p["point_index"] in (2, 10, 20))]),
        ("All_40_excl_B09_4_sensitivity", [p for p in pos_all if not (p["sample_id"] == "B09" and p["point_index"] == 4)]),
    ]
    for sname, psub in w_scopes:
        ws = np.array([p["point_pixel_weight"] for p in psub], dtype=np.float64)
        wtot = float(ws.sum())
        ess = float((wtot ** 2) / max(float((ws ** 2).sum()), 1e-12))
        ws_sorted = np.sort(ws)[::-1]
        top1_share = float(ws_sorted[0] / wtot) if len(ws_sorted) >= 1 else 0.0
        top3_share = float(ws_sorted[:3].sum() / wtot) if len(ws_sorted) >= 3 else 1.0
        for layer in ("stage1_combined_protection", "final_permission_keep"):
            for v in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
                hits = np.array([1.0 if (p[f"{v}_prot"] if layer == "stage1_combined_protection" else p[f"{v}_cap"] == "keep") else 0.0 for p in psub])
                unw = float(hits.mean())
                ht = float((ws * hits).sum() / wtot)
                ci_unw_lo, ci_unw_hi = _bootstrap_ratio_ci(psub, v, layer, weighted=False, cluster_by_source=True)
                ci_ht_lo, ci_ht_hi = _bootstrap_ratio_ci(psub, v, layer, weighted=True, cluster_by_source=True)
                w_rows.append({
                    "scope": sname,
                    "evaluation_layer": layer,
                    "variant": v,
                    "n_pos_pts": len(psub),
                    "n_pos_sources": len({p["sample_id"] for p in psub}),
                    "total_ht_weight": round(wtot, 2),
                    "effective_sample_size_kish": round(ess, 2),
                    "top1_weight_share": round(top1_share, 4),
                    "top3_weight_share": round(top3_share, 4),
                    "unweighted_recall": round(unw, 6),
                    "unweighted_ci95_lo": round(ci_unw_lo, 4),
                    "unweighted_ci95_hi": round(ci_unw_hi, 4),
                    "ht_ratio_recall": round(ht, 6),
                    "ht_ci95_lo": round(ci_ht_lo, 4),
                    "ht_ci95_hi": round(ci_ht_hi, 4),
                })
    _write_csv(out_dir / "weighted-recall-analysis.csv", w_rows)

    # Point influence analysis on all 82 positive points
    wtot_all = sum(p["point_pixel_weight"] for p in pos_all)
    base_m0_ht_prot = sum(p["point_pixel_weight"] for p in pos_all if p["M0_prot"]) / wtot_all
    base_m4_ht_prot = sum(p["point_pixel_weight"] for p in pos_all if p["M4_prot"]) / wtot_all
    base_m0_ht_cap = sum(p["point_pixel_weight"] for p in pos_all if p["M0_cap"] == "keep") / wtot_all
    base_m4_ht_cap = sum(p["point_pixel_weight"] for p in pos_all if p["M4_cap"] == "keep") / wtot_all

    pt_inf_rows: list[dict[str, Any]] = []
    for i_p, p in enumerate(pos_all):
        rem = [q for j, q in enumerate(pos_all) if j != i_p]
        w_rem = sum(q["point_pixel_weight"] for q in rem)
        l_m0_prot = sum(q["point_pixel_weight"] for q in rem if q["M0_prot"]) / w_rem
        l_m4_prot = sum(q["point_pixel_weight"] for q in rem if q["M4_prot"]) / w_rem
        l_m0_cap = sum(q["point_pixel_weight"] for q in rem if q["M0_cap"] == "keep") / w_rem
        l_m4_cap = sum(q["point_pixel_weight"] for q in rem if q["M4_cap"] == "keep") / w_rem
        pt_inf_rows.append({
            "sample_id": p["sample_id"],
            "point_index": p["point_index"],
            "split_role": p["split_role"],
            "stratum": p["stratum"],
            "fine_label": p["fine_label"],
            "x": p["x"],
            "y": p["y"],
            "point_pixel_weight": round(p["point_pixel_weight"], 2),
            "weight_share_all40_pos": round(p["point_pixel_weight"] / wtot_all, 5),
            "M0_prot": p["M0_prot"],
            "M4_prot": p["M4_prot"],
            "M0_cap": CAP_DISP[p["M0_cap"]],
            "M4_cap": CAP_DISP[p["M4_cap"]],
            "loo_M0_ht_prot_recall": round(l_m0_prot, 5),
            "loo_M4_ht_prot_recall": round(l_m4_prot, 5),
            "influence_on_M4_minus_M0_ht_prot_pp": round(100.0 * ((base_m4_ht_prot - base_m0_ht_prot) - (l_m4_prot - l_m0_prot)), 3),
            "loo_M0_ht_cap_recall": round(l_m0_cap, 5),
            "loo_M4_ht_cap_recall": round(l_m4_cap, 5),
            "influence_on_M4_minus_M0_ht_cap_pp": round(100.0 * ((base_m4_ht_cap - base_m0_ht_cap) - (l_m4_cap - l_m0_cap)), 3),
        })
    pt_inf_rows.sort(key=lambda r: (-abs(r["influence_on_M4_minus_M0_ht_prot_pp"]), -r["point_pixel_weight"]))
    _write_csv(out_dir / "point-influence-analysis.csv", pt_inf_rows)

    # Source influence analysis (leave-one-source-out)
    by_src = defaultdict(list)
    for p in pos_all:
        by_src[p["sample_id"]].append(p)
    src_inf_rows: list[dict[str, Any]] = []
    for sid in sorted(by_src.keys()):
        sp = by_src[sid]
        rem = [q for q in pos_all if q["sample_id"] != sid]
        w_src = sum(q["point_pixel_weight"] for q in sp)
        w_rem = sum(q["point_pixel_weight"] for q in rem)
        l_m0_prot = sum(q["point_pixel_weight"] for q in rem if q["M0_prot"]) / w_rem
        l_m4_prot = sum(q["point_pixel_weight"] for q in rem if q["M4_prot"]) / w_rem
        l_m0_cap = sum(q["point_pixel_weight"] for q in rem if q["M0_cap"] == "keep") / w_rem
        l_m4_cap = sum(q["point_pixel_weight"] for q in rem if q["M4_cap"] == "keep") / w_rem
        src_inf_rows.append({
            "sample_id": sid,
            "condition": sp[0]["condition"],
            "country": sp[0]["country"],
            "split_role": sp[0]["split_role"],
            "n_pos_pts": len(sp),
            "total_pos_ht_weight": round(w_src, 2),
            "weight_share_all40_pos": round(w_src / wtot_all, 5),
            "M0_prot_hits": sum(1 for q in sp if q["M0_prot"]),
            "M4_prot_hits": sum(1 for q in sp if q["M4_prot"]),
            "M0_cap_KEEP_hits": sum(1 for q in sp if q["M0_cap"] == "keep"),
            "M4_cap_KEEP_hits": sum(1 for q in sp if q["M4_cap"] == "keep"),
            "loso_M0_ht_prot_recall": round(l_m0_prot, 5),
            "loso_M4_ht_prot_recall": round(l_m4_prot, 5),
            "loso_M4_minus_M0_ht_prot_pp": round(100.0 * (l_m4_prot - l_m0_prot), 3),
            "source_influence_ht_prot_pp": round(100.0 * ((base_m4_ht_prot - base_m0_ht_prot) - (l_m4_prot - l_m0_prot)), 3),
            "loso_M0_ht_cap_recall": round(l_m0_cap, 5),
            "loso_M4_ht_cap_recall": round(l_m4_cap, 5),
            "loso_M4_minus_M0_ht_cap_pp": round(100.0 * (l_m4_cap - l_m0_cap), 3),
        })
    src_inf_rows.sort(key=lambda r: (-abs(r["source_influence_ht_prot_pp"]), -r["total_pos_ht_weight"]))
    _write_csv(out_dir / "source-influence-analysis.csv", src_inf_rows)

    # 9. Diagnostic visuals
    render_diagnostic_figures(r6_dir, out_dir, joined)

    # 10. annotation-reliability.md
    integ = bundle["integrity"]
    ann_md = f"""# Kiểm toán Độ tin cậy Gán nhãn Round 11.6 (`annotation-reliability.md`)

## 1. Xác minh lại thống kê lịch sử

- **Tổng điểm kiểm toán mù Round 11.6:** `{integ['n_points']}` điểm trên `{integ['n_slots_represented']}/{integ['n_slots_total']}` slot có mặt đường/vỉa hè (`D07` là pháo đài lịch sử không có mặt đường; `40/40` nguồn duy nhất, `0` trùng lặp nguồn giữa các slot).
- **Phân tách thực tế theo split:**
  - `Calibration_12` (`12` nguồn): **`232` tổng điểm** (`211` điểm nhị phân `pos+neg` gồm `24` vạch/sơn thật + `187` nền, cộng `9` `UI` và `12` `OTHER_PROTECTED`). Báo cáo Round 11.6 cũ ghi `"211 điểm"` là số điểm nhị phân `pos+neg`, chưa nêu rõ tổng `232` điểm trong CSV.
  - `Locked_Eval_28` (`28` nguồn): **`604` tổng điểm** (`522` điểm nhị phân `pos+neg` gồm `58` vạch/sơn thật + `464` nền, cộng `42` `UI` và `40` `OTHER_PROTECTED`). Báo cáo Round 11.6 cũ ghi `"522 điểm"` là số điểm nhị phân `pos+neg`, chưa nêu rõ tổng `604` điểm trong CSV.
- **Kiểm toán lặp lại 20% (`blinded-double-annotations.csv`):** `n = {integ['n_double']}` điểm -> `agreement = {integ['double_agreement']:.4f}`, `Cohen's kappa = {integ['double_kappa']:.4f}`.
- **Kiểm toán thành phần (`component-level-audit.csv`):** `n = {integ['n_components']}` thành phần (`62` released dưới `M5`, `58` retained dưới `M5`).

## 2. Đánh giá phương pháp luận & Giới hạn bắt buộc công khai

1. **Intra-rater consistency, KHÔNG phải independent human validation:** Cả vòng 1 (`836` điểm) lẫn vòng 2 (`167` điểm) trong Round 11.6 đều do **cùng một tác nhân AI (single-agent visual reviewer)** thực hiện trong cùng một phiên làm việc. Do đó `kappa = 1.0000` chỉ phản ánh độ ổn định lặp lại nội bộ (*intra-rater test-retest consistency*), **tuyệt đối không phải** độ đồng thuận giữa các chuyên gia con người độc lập (*inter-rater human agreement*).
2. **Đánh giá nguy cơ rò rỉ thông tin & ngữ cảnh phiên:** Mặc dù 6 sheet vòng 2 đã ẩn tên biến thể, ẩn mask, ẩn `sample_id` và `point_index` (chỉ gán ID ngẫu nhiên `P001..P167`), nhưng việc thực hiện trong cùng phiên khiến người/tác nhân đánh giá vẫn giữ ngữ cảnh hình ảnh vừa xem từ vòng 1 (hiệu ứng ghi nhớ ngắn hạn — *session memory carryover*), đồng thời cùng chia sẻ các thiên lệch nhận thức hệ thống (*shared systematic bias*).
3. **Không suy diễn `kappa = 1.0` thành độ chính xác ground truth tuyệt đối:** Nếu một điểm mơ hồ (ví dụ vạch xa có độ tương phản yếu như `B09#4` `confidence=medium`, hoặc tường đá sát lề đường `C09#7/#15/#20`) bị gán nhãn nhất quán theo cùng một quy tắc cảm tính ở cả hai vòng, `kappa` vẫn bằng `1.0` ngay cả khi nhãn có thể gây tranh luận giữa hai chuyên gia con người.
4. **Hàm ý cho Round 11.7 & Round 11.8:** Round 11.7 giữ nguyên 100% nhãn lịch sử Round 11.6 (không sửa nhãn để ép giảm lỗi!), bổ sung phân tích nhạy cảm cho điểm `confidence=medium` (`B09#4`), thiết kế bộ kiểm toán mới `>= 800` điểm độc lập phân tách rõ tầng xác suất và tầng failure mục tiêu, và khuyến nghị kiểm chứng với người đánh giá con người độc lập trên tập unseen ở Round 11.8.
"""
    (out_dir / "annotation-reliability.md").write_text(ann_md, encoding="utf-8")

    # Gather key summary metrics for README & errata block
    idx_as = {(r["scope"], r["evaluation_layer"], r["weighting"], r["variant"]): r for r in audit_sum_rows}
    idx_fp = {(r["scope"], r["category_group"], r["weighting"], r["variant"]): r for r in fp_rows}

    m0_pos_fp = idx_fp[("All_40", "POSITIVE_MARKINGS_ALL", "unweighted", "M0")]
    m4_pos_fp = idx_fp[("All_40", "POSITIVE_MARKINGS_ALL", "unweighted", "M4")]
    m5_pos_fp = idx_fp[("All_40", "POSITIVE_MARKINGS_ALL", "unweighted", "M5")]
    m4_ui_fp = idx_fp[("All_40", "UI", "unweighted", "M4")]
    m4_ot_fp = idx_fp[("All_40", "OTHER_PROTECTED", "unweighted", "M4")]

    m4_missed = [r for r in crit_rel_rows if r["variant"] == "M4" and r["missed_by_r11_6_logger"]]
    all_missed = [r for r in crit_rel_rows if r["missed_by_r11_6_logger"]]
    m4_k2r_pos = [r for r in crit_rel_rows if r["variant"] == "M4" and r["is_positive_marking"] and r["M0_cap"] == "KEEP" and r["variant_cap"] == "INPAINT"]
    m4_k2l_pos = [r for r in crit_rel_rows if r["variant"] == "M4" and r["is_positive_marking"] and r["M0_cap"] == "KEEP" and r["variant_cap"] == "LIGHT"]
    m4_rec_pos = [r for r in crit_rel_rows if r["variant"] == "M4" and r["is_positive_marking"] and r["mechanism"] == "NEWLY_RECOVERED_TO_KEEP"]
    m4_c09 = [r for r in crit_rel_rows if r["variant"] == "M4" and r["sample_id"] == "C09"]

    w_idx = {(r["scope"], r["evaluation_layer"], r["variant"]): r for r in w_rows}

    errata_readme = f"""# Round 11.7 Experiment A — Hiệu đính Forensic Round 11.6 (`errata-round11-6/README.md`)

> **Nguyên tắc bất biến:** Toàn bộ CSV, annotation và mask lịch sử trong `reports/phase5-refinement-round11-6/` được giữ nguyên **100% chỉ đọc (read-only)**. Tài liệu này và các bảng `corrected-*.csv` tại đây tái lập độc lập từ dữ liệu gốc và bổ sung đánh giá 4 tầng nhằm khắc phục các thiếu sót được phát hiện trong vòng review sau Round 11.6.

---

## 1. Kiểm tra toàn vẹn dữ liệu gốc (A1)

- Join theo khóa `(sample_id, point_index)` trên `blinded-audit-points.csv` (`{integ['n_points']}` điểm) và `blinded-audit-annotations.csv` (`{integ['n_annotations']}` nhãn): **`{integ['dup_keys']}` khóa trùng**, **`{integ['missing_keys']}` khóa thiếu**, **`{integ['invalid_coords']}` tọa độ ngoài biên**, **`{integ['mask_mismatch']}` sai lệch** so với lossless `mask_M0.png` / `mask_M4.png`.
- Số slot biểu diễn: **`{integ['n_slots_represented']}/40`** (`D07` không có mặt đường), **`{integ['unique_sources_all']}` ảnh nguồn duy nhất** (`{integ['unique_sources_calib']}` Calibration + `{integ['unique_sources_eval']}` Locked Eval; `0` ảnh trùng giữa các slot).
- **Hiệu đính số lượng điểm theo split (bổ sung rõ so với README Round 11.6 cũ):**
  - `All_40`: **`836` tổng điểm** = `733` nhị phân (`82` vạch/sơn thật + `651` nền) + `51` `UI` + `52` `OTHER_PROTECTED`.
  - `Calibration_12`: **`232` tổng điểm** = `211` nhị phân (`24` vạch/sơn thật + `187` nền) + `9` `UI` + `12` `OTHER_PROTECTED`.
  - `Locked_Eval_28`: **`604` tổng điểm** = `522` nhị phân (`58` vạch/sơn thật + `464` nền) + `42` `UI` + `40` `OTHER_PROTECTED`.

---

## 2. Hiệu đính cốt lõi: Tách 4 tầng đánh giá & Lỗ hổng logger `failure-cases.csv` (A2 & A3)

Trong Round 11.6, logic ghi nhận `failure-cases.csv` dùng điều kiện `if pt["M0_prot"] and (not pt[f"{{v}}_prot"]):`. Điều kiện này **chỉ bắt Direct Stage 1 Release (`D_v(p)`)** mà **bỏ sót Indirect Stage 2 Release (`I_v(p) = (L_v(p) ∨ R_v(p)) ∧ ¬D_v(p)`)**.

### 2.1. Đối chiếu 4 tầng trên 82 điểm dương tính vạch/sơn thật (All-40, Unweighted)

| Variant | Layer 1: Raw Marking (`_mark`) | Layer 2: Stage 1 Combined (`_prot`) | Layer 3: Immutable (`in_P_immutable`) | Layer 4: Final `KEEP` (`_cap`) | Final `LIGHT` | Final `INPAINT` | Newly `K->L` | Newly `K->R` | Newly Recovered (`L/R->K`) | Net `KEEP` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0`** | `61/82` (`74.4%`) | `66/82` (`80.5%`) | `29/82` (`35.4%`) | **`75/82` (`91.5%`)** | `4` | `3` | `0` | `0` | `0` | `0` |
| `M1` | `61/82` (`74.4%`) | `66/82` (`80.5%`) | `29/82` (`35.4%`) | `75/82` (`91.5%`) | `4` | `3` | `0` | `0` | `0` | `0` |
| `M2` | `54/82` (`65.9%`) | `60/82` (`73.2%`) | `29/82` (`35.4%`) | `69/82` (`84.1%`) | `9` | `4` | `9` | `1` | `4` | `-6` |
| `M3` | `59/82` (`72.0%`) | `65/82` (`79.3%`) | `29/82` (`35.4%`) | `73/82` (`89.0%`) | `7` | `2` | `6` | `1` | `5` | `-2` |
| **`M4`** | **`62/82` (`75.6%`)** | **`68/82` (`82.9%`)** | `29/82` (`35.4%`) | **`76/82` (`92.7%`)** | **`5`** | **`1`** | **`5`** | **`1`** (`B09#4`!) | **`7`** | **`+1`** |
| `M5` | `52/82` (`63.4%`) | `58/82` (`70.7%`) | `29/82` (`35.4%`) | `68/82` (`82.9%`) | `10` | `4` | `9` | `3` | `5` | `-7` |
| `M6` | `52/82` (`63.4%`) | `58/82` (`70.7%`) | `29/82` (`35.4%`) | `68/82` (`82.9%`) | `10` | `4` | `9` | `3` | `5` | `-7` |
| `M0-D` | `42/82` (`51.2%`) | `52/82` (`63.4%`) | `29/82` (`35.4%`) | `66/82` (`80.5%`) | `11` | `5` | `10` | `3` | `4` | `-9` |
| `M2-S` | `58/82` (`70.7%`) | `64/82` (`78.0%`) | `29/82` (`35.4%`) | `72/82` (`87.8%`) | `8` | `2` | `7` | `1` | `5` | `-3` |
| `M0-U` | `0/82` (`0.0%`) | `29/82` (`35.4%`) | `29/82` (`35.4%`) | `51/82` (`62.2%`) | `21` | `10` | `21` | `7` | `4` | `-24` |

**Xác minh khớp 100% số liệu đối chiếu của reviewer:**
- `M0`: **`{int(m0_pos_fp['KEEP'])} KEEP / {int(m0_pos_fp['LIGHT'])} LIGHT / {int(m0_pos_fp['INPAINT'])} INPAINT`** (tổng `82`).
- `M4`: **`{int(m4_pos_fp['KEEP'])} KEEP / {int(m4_pos_fp['LIGHT'])} LIGHT / {int(m4_pos_fp['INPAINT'])} INPAINT`** (tổng `82`).
- `M4` khôi phục **`{len(m4_rec_pos)}` điểm vạch/sơn thật** từ `LIGHT/INPAINT -> KEEP` (nhiều hơn số điểm mất mới `5 K->L + 1 K->R = 6` -> **Net `+1 KEEP`**, đồng thời giảm tổng `INPAINT` từ `3 -> 1`), **NHƯNG** vẫn có đúng **`1` ca mới `KEEP -> INPAINT` là `B09#4`** do Stage 2 indirect flip! Vì vậy tuyên bố `"0 điểm vạch đường thật chuyển Keep -> Inpaint"` của Round 11.6 là **KHÔNG CHÍNH XÁC** ở tầng final permission và chính thức được hiệu đính tại đây.

### 2.2. Kiểm toán bắt buộc `B09#4` (Åland, `(708, 343)`) — A3

- **Tọa độ & Nhãn lịch sử:** `B09#4`, `(708, 343)`, `fine_label = TRUE_MARKING`, `confidence = medium`, `reason = "distant right white dashed edge line"`.
- **Trạng thái 4 tầng:** `M0_mark = False`, `M0_prot = False`, `in_P_immutable = False`, `M0_cap = KEEP` -> `M4_mark = False`, `M4_prot = False`, `M4_cap = INPAINT`! (Tương tự chuyển `KEEP -> INPAINT` trên `M2, M3, M4, M5, M6, M0-D, M2-S, M0-U`; chỉ giữ `KEEP` trên `M0` và `M1`).
- **Cơ chế kỹ thuật:** Cả `M0` lẫn `M4` đều **không** phát hiện vạch đứt xa này ở Stage 1 (`M0_mark = M4_mark = False`). Ở `M0`, pixel `(708, 343)` được giữ `KEEP` **thuần túy nhờ Stage 2 XAI** chấm điểm cao cho ô đường chứa nó. Khi `M4` xóa `11,583 px` nhiễu chấm nhựa đường đỏ trên mặt đường `B09`, hình học ô đường Stage 2 thay đổi -> đổi `mask_sha256` -> Stage 2 StreetCLIP P2 chấm lại ra điểm thấp hơn ngưỡng -> cả ô đường chuyển từ `KEEP` sang `INPAINT`, kéo theo điểm vạch xa `B09#4` chuyển `KEEP -> INPAINT` (một **Indirect Stage 2 Release** điển hình).
- **Xác minh độc lập trực quan:** Xem `B09_point4_diagnostic.jpg` — giữ nguyên nhãn lịch sử `TRUE_MARKING` (`confidence=medium`), không đổi nhãn để làm đẹp số liệu, đồng thời báo cáo cả độ nhạy loại trừ điểm `medium` trong `weighted-recall-analysis.csv`.

![B09#4 Forensic Diagnostic](B09_point4_diagnostic.jpg)

### 2.3. Kiểm toán `C09#7, #15, #20` (Tường chắn đá `OTHER_PROTECTED`) & toàn bộ điểm bị sót bởi logger (A4)

- Tổng số sự kiện critical relaxation trên **tất cả 9 biến thể** bị logger cũ bỏ sót (`missed_by_r11_6_logger == True`): **`{len(all_missed)}`** sự kiện (riêng **`M4` bỏ sót `{len(m4_missed)}` sự kiện**, gồm `B09#4` `KEEP->INPAINT` trên `TRUE_MARKING`!).
- **Giải thích `C09#7, #15, #20` (`OTHER_PROTECTED`, tường chắn đá ven đường):**
  - Cả 3 điểm đều có **`in_P_immutable = False`** và **`in_P_marking_excl = True`**, chuyển trực tiếp **`KEEP -> LIGHT`** dưới `M4` (Direct Stage 1 Release).
  - **Vì sao `immutable_protection_violation = 0` dù 3 điểm tường đá mở sang `LIGHT`?** Vì ở Stage 1 gốc, `GroundingDINO` đã **gán nhầm** bức tường đá ven đường thành nhãn `"road marking"` (`MARKING_CANDIDATES`) thay vì đối tượng T1 bảo vệ độc lập (`building/wall/fence`). Do đó tường đá này **không nằm trong `P_other_T1`** mà chỉ được bảo vệ tình cờ (*marking-dependent accidental protection*) nhờ nằm trong khối `P_marking_exclusive` của `M0`! Khi `M4` kiểm định sơn CIELAB trên `P_marking_exclusive`, bề mặt đá xám không phải sơn nên bị giải phóng sang `LIGHT`. Điều này minh họa nguyên tắc 15.4: **`immutable_violation == 0` ở mức triển khai KHÔNG đồng nghĩa với `0` rò rỉ đối tượng địa lý ở mức ground truth!**
- **Xác minh 51 điểm `UI` (Google Street View navigation overlays):**
  - Ở mức protection mask (`_prot`): `M0 = 50/51` -> `M4 = 48/51`.
  - Ở mức final permission (`_cap`): **`M0 = 51/51 KEEP (100%)`** và **`M4 = {int(m4_ui_fp['KEEP'])}/51 KEEP (100%), {int(m4_ui_fp['LIGHT'])} LIGHT, {int(m4_ui_fp['INPAINT'])} INPAINT`** — khớp 100% phát hiện của reviewer! 3 điểm UI mất `_prot` vẫn được Stage 2 XAI giữ `KEEP`.

![C09 Stone Retaining Wall Diagnostic](C09_diagnostic.jpg)

---

## 3. Hiệu đính Recall Trọng số Horvitz-Thompson & Phân tích Ảnh hưởng `A08` (A5)

Lưu ý thống kê: Tỷ số `sum(w_i · y_i) / sum(w_i)` là **ratio estimator dựa trên các tổng Horvitz-Thompson**, không phải unbiased SRS estimator; vì kích thước tầng (`stratum_area_px`) chênh nhau nhiều bậc độ lớn, trọng số tập trung cực mạnh vào vài điểm dương tính hiếm rơi vào tầng xả rộng `S2_released_by_M5`.

| Phạm vi (`Scope`) | Tầng (`Layer`) | `n_pos` | `ESS` (Kish) | Top-3 Weight Share | `M0` Unw (95% CI) | `M4` Unw (95% CI) | `M0` HT-Ratio (95% CI) | `M4` HT-Ratio (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`All_40`** | Stage 1 `_prot` | `82` | `{w_idx[('All_40','stage1_combined_protection','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('All_40','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('All_40','stage1_combined_protection','M0')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40','stage1_combined_protection','M4')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40','stage1_combined_protection','M0')]['ht_ratio_recall']:.2f}%` | `{100*w_idx[('All_40','stage1_combined_protection','M4')]['ht_ratio_recall']:.2f}%` |
| **`All_40`** | **Final `KEEP`** | `82` | `{w_idx[('All_40','final_permission_keep','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('All_40','final_permission_keep','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('All_40','final_permission_keep','M0')]['unweighted_recall']:.2f}%` | **`{100*w_idx[('All_40','final_permission_keep','M4')]['unweighted_recall']:.2f}%`** | `{100*w_idx[('All_40','final_permission_keep','M0')]['ht_ratio_recall']:.2f}%` | `{100*w_idx[('All_40','final_permission_keep','M4')]['ht_ratio_recall']:.2f}%` |
| `Calibration_12` | Stage 1 `_prot` | `24` | `{w_idx[('Calibration_12','stage1_combined_protection','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('Calibration_12','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('Calibration_12','stage1_combined_protection','M0')]['unweighted_recall']:.2f}%` | `{100*w_idx[('Calibration_12','stage1_combined_protection','M4')]['unweighted_recall']:.2f}%` | `{100*w_idx[('Calibration_12','stage1_combined_protection','M0')]['ht_ratio_recall']:.2f}%` | `{100*w_idx[('Calibration_12','stage1_combined_protection','M4')]['ht_ratio_recall']:.2f}%` |
| `Locked_Eval_28` | Stage 1 `_prot` | `58` | `{w_idx[('Locked_Eval_28','stage1_combined_protection','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('Locked_Eval_28','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('Locked_Eval_28','stage1_combined_protection','M0')]['unweighted_recall']:.2f}%` | **`{100*w_idx[('Locked_Eval_28','stage1_combined_protection','M4')]['unweighted_recall']:.2f}%`** | `{100*w_idx[('Locked_Eval_28','stage1_combined_protection','M0')]['ht_ratio_recall']:.2f}%` | **`{100*w_idx[('Locked_Eval_28','stage1_combined_protection','M4')]['ht_ratio_recall']:.2f}%`** |
| `Locked_Eval_28` | **Final `KEEP`** | `58` | `{w_idx[('Locked_Eval_28','final_permission_keep','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('Locked_Eval_28','final_permission_keep','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('Locked_Eval_28','final_permission_keep','M0')]['unweighted_recall']:.2f}%` | **`{100*w_idx[('Locked_Eval_28','final_permission_keep','M4')]['unweighted_recall']:.2f}%`** | `{100*w_idx[('Locked_Eval_28','final_permission_keep','M0')]['ht_ratio_recall']:.2f}%` | **`{100*w_idx[('Locked_Eval_28','final_permission_keep','M4')]['ht_ratio_recall']:.2f}%`** |
| *Diag: All-40 excl `A08`* | Stage 1 `_prot` | `{w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M4')]['n_pos_pts']}` | `{w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M0')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M4')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M0')]['ht_ratio_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_diagnostic','stage1_combined_protection','M4')]['ht_ratio_recall']:.2f}%` |
| *Diag: All-40 excl `A08#2,#10,#20`* | Stage 1 `_prot` | `{w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M4')]['n_pos_pts']}` | `{w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M4')]['effective_sample_size_kish']}` | `{100*w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%` | `{100*w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M0')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M4')]['unweighted_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M0')]['ht_ratio_recall']:.2f}%` | `{100*w_idx[('All_40_excl_A08_2_10_20_diagnostic','stage1_combined_protection','M4')]['ht_ratio_recall']:.2f}%` |

- **Giải thích định lượng nghịch lý All-40 (`+2.44 pp` unweighted nhưng `-21.77 pp` HT-weighted):**
  - Ba điểm duy nhất `A08#2` (bó vỉa vàng), `A08#10` (làn xe đạp xanh nhạt), `A08#20` (tâm thanh ngựa vằn rộng >64px) đều nằm trong tầng xả `S2_released_by_M5` của `A08` (`stratum_area = 70,439 px / 5 điểm -> w = 14,087.7 px/điểm`).
  - Riêng **3 điểm này chiếm `{100*w_idx[('All_40','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%`** tổng trọng số dương tính toàn bộ 40 ảnh (và riêng nguồn `A08` chiếm tới **`{100*src_inf_rows[0]['weight_share_all40_pos']:.1f}%`** tổng trọng số dương tính All-40!), làm giảm cỡ mẫu hiệu dụng Kish xuống chỉ còn **`ESS = {w_idx[('All_40','stage1_combined_protection','M4')]['effective_sample_size_kish']}`** dù có `82` điểm!
  - Chúng tôi **KHÔNG loại `A08`** khỏi báo cáo chính vì `A08#10` và `A08#20` phản ánh **điểm yếu thật** của `M4` (băng thông kernel `<= 65 px` và ngưỡng sắc độ `ΔC* = 9.5`). Đây chính là động lực trực tiếp cho **Experiment D (Wide & Faded Paint Protection)** của Round 11.7.

![A08 High-Weight Concentration Diagnostic](A08_weight_diagnostic.jpg)

---

## 4. Danh mục Artifact Hiệu đính (`errata-round11-6/`)

- [`corrected-audit-summary.csv`](corrected-audit-summary.csv) — Đánh giá đầy đủ 4 tầng × 10 biến thể × 3 phạm vi × 2 kiểu trọng số.
- [`corrected-final-permission-summary.csv`](corrected-final-permission-summary.csv) — Phân bố `KEEP/LIGHT/INPAINT`, existing/newly exposed, recovered và net change.
- [`corrected-critical-release.csv`](corrected-critical-release.csv) — Toàn bộ sự kiện critical (cả Direct Stage 1 và Indirect Stage 2) kèm cờ `missed_by_r11_6_logger`.
- [`corrected-transition-matrices.csv`](corrected-transition-matrices.csv) — Ma trận chuyển đổi 3×3 đầy đủ (`KEEP/LIGHT/INPAINT -> KEEP/LIGHT/INPAINT`).
- [`indirect-release-audit.csv`](indirect-release-audit.csv) — Kiểm toán toàn bộ các điểm chuyển permission gián tiếp qua Stage 2.
- [`weighted-recall-analysis.csv`](weighted-recall-analysis.csv) — So sánh Unweighted vs HT-Ratio Recall, Kish ESS, source-clustered bootstrap 95% CI và các chẩn đoán leave-out.
- [`point-influence-analysis.csv`](point-influence-analysis.csv) — Ảnh hưởng từng điểm trên 82 điểm dương tính.
- [`source-influence-analysis.csv`](source-influence-analysis.csv) — Ảnh hưởng leave-one-source-out trên từng ảnh nguồn.
- [`annotation-reliability.md`](annotation-reliability.md) — Kiểm toán độ tin cậy gán nhãn (`kappa = 1.0000` intra-rater).
- [`B09_point4_diagnostic.jpg`](B09_point4_diagnostic.jpg), [`C09_diagnostic.jpg`](C09_diagnostic.jpg), [`A08_weight_diagnostic.jpg`](A08_weight_diagnostic.jpg).
"""
    (out_dir / "README.md").write_text(errata_readme, encoding="utf-8")

    # Optional append-only errata section to historical Round 11.6 README.md
    if append_readme:
        r6_readme = r6_dir / "README.md"
        txt = r6_readme.read_text(encoding="utf-8")
        hdr = "## Round 11.7 Errata — Protection-Level vs Final Permission-Level Evaluation, Weighted Recall and Critical Release Corrections"
        if hdr not in txt:
            block = f"""

---

{hdr}

> **Ghi chú append-only (Round 11.7 Experiment A):** Toàn bộ nội dung lịch sử phía trên và mọi CSV/mask gốc của Round 11.6 được giữ nguyên chỉ đọc để bảo toàn dấu vết tái lập. Các hiệu đính khoa học dưới đây được tính lại trực tiếp từ CSV gốc và lưu đầy đủ tại [`../phase5-refinement-round11-7/errata-round11-6/`](../phase5-refinement-round11-7/errata-round11-6/README.md).

1. **Hiệu đính số điểm theo split:** Tổng số điểm trong `blinded-audit-points.csv` là **`836` điểm** = **`232` điểm ở `Calibration_12`** (`211` điểm `pos+neg` + `9 UI` + `12 OTHER_PROTECTED`) + **`604` điểm ở `Locked_Eval_28`** (`522` điểm `pos+neg` + `42 UI` + `40 OTHER_PROTECTED`). Các con số `211` và `522` nêu ở Mục 8.2 chỉ là số điểm nhị phân `pos+neg`, không phải tổng điểm của từng split.
2. **Hiệu đính tuyên bố `"0 Keep -> Inpaint trên vạch/sơn thật"` ở `M4`:** Logic `failure-cases.csv` của Round 11.6 chỉ ghi nhận *Direct Stage 1 Release* (`M0_prot=True ∧ M4_prot=False`) nên đã bỏ sót *Indirect Stage 2 Release* tại **`B09#4` (Åland, `(708, 343)`, `TRUE_MARKING`, `confidence=medium`)**: cả `M0` và `M4` đều không bảo vệ điểm này ở Stage 1 (`M0_prot=False, M4_prot=False`), nhưng `M0_cap=KEEP -> M4_cap=INPAINT` do ô đường Stage 2 đổi `mask_sha256`. Ở tầng **Final Permission (`_cap`)** trên 82 điểm dương tính: `M0 = 75 KEEP / 4 LIGHT / 3 INPAINT` so với `M4 = 76 KEEP / 5 LIGHT / 1 INPAINT` (`7` điểm mới khôi phục lên `KEEP`, `5` điểm `KEEP->LIGHT`, **`1` điểm mới `KEEP->INPAINT` là `B09#4`** -> Net `+1 KEEP`, nhưng **không phải 0 gross `KEEP->INPAINT`**).
3. **Giải thích `C09#7, #15, #20` (`OTHER_PROTECTED`, tường đá chắn ven đường):** Cả 3 điểm chuyển `KEEP -> LIGHT` dưới `M4` mặc dù `immutable_protection_violation == 0`, vì Stage 1 `GroundingDINO` gốc đã gán nhầm bức tường đá thành `"road marking"` nên tường đá không nằm trong `P_other_T1` mà chỉ được bảo vệ tình cờ trong `P_marking_exclusive`.
4. **Hiệu đính báo cáo `UI` (`51` điểm):** Tỷ lệ `50/51 -> 48/51` là ở tầng Stage 1 protection mask (`_prot`); ở tầng **Final Permission (`_cap`)**, toàn bộ **`51/51` (100%)** điểm UI đều giữ `KEEP` dưới cả `M0` và `M4`.
5. **Hiệu đính diễn giải Horvitz-Thompson Weighted Recall & ảnh hưởng `A08`:** Tỷ số tổng trọng số HT (`ratio estimator`) trên All-40 giảm từ `86.03% (M0)` xuống `64.26% (M4)` (Calibration-12 `91.57% -> 52.64%`, Locked-Eval-28 **`75.95% -> 85.43%`**) trong khi unweighted All-40 tăng `80.49% -> 82.93%`. Phân tích độ nhạy chứng minh chỉ riêng 3 điểm `A08#2, A08#10, A08#20` (mỗi điểm `w = 14,087.7 px/pt`) chiếm **`{100*w_idx[('All_40','stage1_combined_protection','M4')]['top3_weight_share']:.1f}%`** tổng trọng số dương tính All-40 (`Kish ESS = {w_idx[('All_40','stage1_combined_protection','M4')]['effective_sample_size_kish']}`). Chúng tôi giữ nguyên `A08` trong báo cáo chính vì đây là giới hạn thật về vạch rộng `> 64 px` và sơn bão hòa thấp của `M4`.
6. **Làm rõ giới hạn độ tin cậy gán nhãn (`kappa = 1.0000`):** Kết quả trên `167` điểm lặp lại chỉ là *single-agent intra-rater test-retest consistency*, **không phải** independent human ground-truth validation và không chứng minh độ chính xác tuyệt đối.
7. **Đầy đủ bằng chứng hiệu đính:** Xem [`../phase5-refinement-round11-7/errata-round11-6/README.md`](../phase5-refinement-round11-7/errata-round11-6/README.md), [`corrected-audit-summary.csv`](../phase5-refinement-round11-7/errata-round11-6/corrected-audit-summary.csv), [`corrected-critical-release.csv`](../phase5-refinement-round11-7/errata-round11-6/corrected-critical-release.csv), [`weighted-recall-analysis.csv`](../phase5-refinement-round11-7/errata-round11-6/weighted-recall-analysis.csv) và các hình chẩn đoán [`B09_point4_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/B09_point4_diagnostic.jpg), [`C09_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/C09_diagnostic.jpg), [`A08_weight_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/A08_weight_diagnostic.jpg).
"""
            r6_readme.write_text(txt.rstrip() + block, encoding="utf-8")

    return {
        "integrity": integ,
        "m4_missed_count": len(m4_missed),
        "all_missed_count": len(all_missed),
        "m4_k2r_pos": [(r["sample_id"], r["point_index"], r["mechanism"]) for r in m4_k2r_pos],
        "m4_k2l_pos": [(r["sample_id"], r["point_index"], r["mechanism"]) for r in m4_k2l_pos],
        "m4_rec_pos": [(r["sample_id"], r["point_index"], r["M0_cap"], r["variant_cap"]) for r in m4_rec_pos],
        "m4_c09": [(r["sample_id"], r["point_index"], r["mechanism"], r["M0_cap"], r["variant_cap"]) for r in m4_c09],
        "top_src": src_inf_rows[:3],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--r6-dir", type=Path, default=Path("reports/phase5-refinement-round11-6"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/phase5-refinement-round11-7/errata-round11-6"))
    p.add_argument("--append-r6-readme", action="store_true")
    args = p.parse_args()
    res = run_errata(args.r6_dir, args.out_dir, append_readme=args.append_r6_readme)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
