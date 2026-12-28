"""Experimental Phase 5 Round 11.3.1 Runner & Finalizer:
Geographic XAI Stability (Exp A: X0-X3 x 5 seeds), Guard Verification (Exp B: G0-G6),
Semantic Conflict Audit (Exp C: SAM4UDASS feasibility), and Independent 320-pt Guard Audit.

Subcommands:
  - run_gpu  : Runs on UIT MIG 18GB (4-slot smoke or full 40 slots) with strict IEEE FP32
               determinism, per-slot resumable cosine cache, exact cross-seed offset deduplication,
               and zero Stage 3 diffusion / zero Phase 6 interference.
  - finalize : Runs on local CPU after strictly blinded 320-pt 1:1 visual annotation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.config import load_config
from geocera.evidence.controls import control_positions, mask_iou, shifted_mask
from geocera.evidence.regions import EDITABLE, SKY, scoring_regions
from geocera.evidence.scoring import blurred_reference, derive_evidence
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.models.preprocess import prepare_image
from geocera.randomness import child_seed
from geocera.shared import blob_for, decode_masks

from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    apply_h1_compound_correction,
    build_ui_guard,
    holm_bonferroni,
    mask_sha256,
    paired_source_comparison,
    source_level_summary,
)
from geocera.experimental.round11_3 import (
    SENSITIVE_AUDIT_CATS,
    apply_conservative_missing_evidence_policy,
    build_road_paint_nav_guard,
    compute_ht_leak_metrics,
    fuse_stage1_with_dense_decoupled,
)
from geocera.experimental.round11_3_1 import (
    R11_3_1_ALGORITHM_VERSION,
    apply_post_xai_guard,
    build_road_sidewalk_union,
    classify_semantic_conflict_point,
    compute_independent_guard_metrics,
    compute_slot_conflict_upper_bound,
    compute_slot_stability_metrics,
    derive_s4_cons_for_prefix,
    load_round11_3_1_config,
    permission_map_sha256,
    sample_independent_guard_audit_points,
    sample_nested_control_offsets,
)
from refinement_round11_2 import (
    BatchedP2StreetCLIP,
    _cap_name,
    _flt,
    _read_csv,
    _save_jpg,
    _write_csv,
)
from refinement_round11_3 import _load_dense_agg, _run_dense_prep_all_slots


# ---------------------------------------------------------------------------
# Fast Pipelined Batched StreetCLIP Scorer (100% Bit-Exact with Core P2)
# ---------------------------------------------------------------------------


def _score_pending_tasks_streamed(
    scorer: BatchedP2StreetCLIP,
    rgb_x: np.ndarray,
    blurred: np.ndarray,
    tasks: list[tuple[Any, np.ndarray, tuple[int, int] | None]],
    *,
    chunk_size: int = 512,
) -> dict[Any, np.ndarray]:
    """Score a large list of `(key, base_mask, offset_or_None)` items in memory-bounded chunks
    with multi-threaded CPU `prepare_image()` (100% bit-exact with core `StreetCLIP`!).
    """
    if not tasks:
        return {}
    out: dict[Any, np.ndarray] = {}
    spec = scorer.spec
    n_workers = min(8, max(2, (os.cpu_count() or 4)))

    def _make_tensor(item: tuple[Any, np.ndarray, tuple[int, int] | None]) -> np.ndarray:
        _, m_base, off = item
        cm = m_base if off is None else shifted_mask(m_base, off)
        im = rgb_x.copy()
        im[cm] = blurred[cm]
        return prepare_image(im, spec)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for s in range(0, len(tasks), chunk_size):
            sub = tasks[s : s + chunk_size]
            tensors = list(ex.map(_make_tensor, sub))
            batch = np.stack(tensors, axis=0)
            outs = []
            with scorer.torch.inference_mode():
                for b0 in range(0, batch.shape[0], scorer.batch_size):
                    chunk = scorer.torch.from_numpy(batch[b0 : b0 + scorer.batch_size]).to(scorer.device, non_blocking=True)
                    feat = scorer.model.get_image_features(pixel_values=chunk).float()
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    outs.append(feat.cpu().numpy())
            img_feats = np.concatenate(outs, axis=0)
            cos_mat = (img_feats @ scorer.text_feats.T).astype(np.float32)
            for (k, _, _), vec in zip(sub, cos_mat, strict=True):
                out[k] = vec
    if scorer.torch.cuda.is_available():
        scorer.torch.cuda.synchronize()
    scorer.seconds += time.perf_counter() - t0
    scorer.forwards += len(tasks)
    return out


# ---------------------------------------------------------------------------
# Visual Overlays & Blinded 2x4 1:1 Contact Sheet Renderer
# ---------------------------------------------------------------------------


def _render_klr_simple(rgb_x: np.ndarray, caps: np.ndarray, u_guard: np.ndarray) -> np.ndarray:
    """Visualize K/L/R permission map over RGB (R=green, L=blue, K=darkened RGB, UI=slate-magenta)."""
    base = (rgb_x.astype(np.float32) * 0.42).astype(np.float32)
    l_m = (caps == CAP_LIGHT) & (~u_guard)
    r_m = (caps == INPAINT) & (~u_guard)
    base[l_m] = 0.45 * rgb_x[l_m].astype(np.float32) + 0.55 * np.array([45, 145, 240], dtype=np.float32)
    base[r_m] = 0.45 * rgb_x[r_m].astype(np.float32) + 0.55 * np.array([40, 210, 110], dtype=np.float32)
    base[u_guard] = 0.30 * rgb_x[u_guard].astype(np.float32) + 0.70 * np.array([140, 60, 120], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _render_instability_map(rgb_x: np.ndarray, caps_by_seed: list[np.ndarray], non_ui: np.ndarray) -> np.ndarray:
    """Render pixel-level instability heatmap across 5 seeds (blue=stable open, dark=stable K,
    yellow=moderate flip, bright magenta/red=high pairwise disagreement across seeds).
    """
    n = len(caps_by_seed)
    h, w = rgb_x.shape[:2]
    dis = np.zeros((h, w), dtype=np.float32)
    n_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            dis += (caps_by_seed[i] != caps_by_seed[j]).astype(np.float32)
            n_pairs += 1
    dis /= float(max(n_pairs, 1))

    base = (rgb_x.astype(np.float32) * 0.45).astype(np.float32)
    any_open = np.zeros((h, w), dtype=bool)
    for c in caps_by_seed:
        any_open |= (c != KEEP)
    stable_open = any_open & (dis == 0.0) & non_ui
    low_flip = (dis > 0.0) & (dis < 0.45) & non_ui
    high_flip = (dis >= 0.45) & non_ui

    base[stable_open] = 0.65 * base[stable_open] + 0.35 * np.array([35, 165, 220], dtype=np.float32)
    base[low_flip] = 0.25 * base[low_flip] + 0.75 * np.array([255, 215, 0], dtype=np.float32)
    base[high_flip] = 0.20 * base[high_flip] + 0.80 * np.array([255, 35, 145], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _render_guard_diff(rgb_x: np.ndarray, g_of: np.ndarray, g_m2f_only: np.ndarray, pre_vs_post_diff: np.ndarray) -> np.ndarray:
    """Visualize OF-only photometric guard (cyan), M2F-only extra guard (yellow), and Pre vs Post XAI diff (magenta)."""
    base = (rgb_x.astype(np.float32) * 0.48).astype(np.float32)
    base[g_of] = 0.20 * base[g_of] + 0.80 * np.array([0, 230, 230], dtype=np.float32)
    base[g_m2f_only] = 0.20 * base[g_m2f_only] + 0.80 * np.array([255, 220, 0], dtype=np.float32)
    base[pre_vs_post_diff] = 0.20 * base[pre_vs_post_diff] + 0.80 * np.array([255, 45, 165], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _render_conflict_map(
    rgb_x: np.ndarray,
    s1_edit: np.ndarray,
    of_agg: dict[str, np.ndarray],
    non_ui: np.ndarray,
) -> np.ndarray:
    """Visualize SAM2 vs OneFormer semantic conflicts:
      - Red   : S1_editable & OF_protected (p >= 0.70, already guarded)
      - Orange: S1_editable & OF_protected (0.50 <= p < 0.70, SAM4UDASS incremental candidate)
      - Yellow: S1_editable & OF_protected (0.30 <= p < 0.50, low-conf)
    """
    prot_idx = GEOCERA_DENSE_BUCKETS.index("protected")
    of_p = of_agg["mapped_pred"] == prot_idx
    conf = of_agg["mapped_p_max"]
    base = (rgb_x.astype(np.float32) * 0.50).astype(np.float32)
    m70 = s1_edit & of_p & (conf >= 0.70) & non_ui
    m50 = s1_edit & of_p & (conf >= 0.50) & (conf < 0.70) & non_ui
    m30 = s1_edit & of_p & (conf >= 0.30) & (conf < 0.50) & non_ui
    base[m30] = 0.30 * base[m30] + 0.70 * np.array([255, 225, 40], dtype=np.float32)
    base[m50] = 0.25 * base[m50] + 0.75 * np.array([255, 130, 0], dtype=np.float32)
    base[m70] = 0.25 * base[m70] + 0.75 * np.array([235, 30, 50], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _render_blinded_8pt_sheet(
    sid: str,
    rgb_x: np.ndarray,
    points: list[dict[str, Any]],
    crop_size: int = 192,
) -> np.ndarray:
    """Clean strictly BLINDED 8-point (2x4) native 1:1 contact sheet.
    ZERO variant names, ZERO stratum names, ZERO detector/guard/mask overlays!
    """
    h, w = rgb_x.shape[:2]
    cols, rows = 4, 2
    cw = crop_size + 14
    ch = crop_size + 24
    sheet_w = cols * cw + 10
    top_w = sheet_w - 10
    top_h = int(round(top_w * float(h) / float(w)))
    sheet_h = 26 + top_h + 10 + rows * ch + 10

    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, sheet_w, 24], fill=(22, 28, 40))
    draw.text((8, 6), f"{sid} - BLINDED Round 11.3.1 Independent Guard & Conflict Audit (8 Native 1:1 Crops)", fill=(235, 242, 255))

    top_im = Image.fromarray(rgb_x, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)
    top_draw = ImageDraw.Draw(top_im)
    sx, sy = top_w / float(w), top_h / float(h)
    for pt in points:
        idx = int(pt["point_index"])
        tx, ty = int(round(pt["x"] * sx)), int(round(pt["y"] * sy))
        r = 6
        top_draw.ellipse([tx - r, ty - r, tx + r, ty + r], outline=(255, 235, 40), width=2)
        top_draw.rectangle([tx + 7, ty - 8, tx + 24, ty + 6], fill=(10, 14, 20))
        top_draw.text((tx + 9, ty - 7), str(idx), fill=(255, 240, 80))
    canvas.paste(top_im, (5, 26))

    half = crop_size // 2
    y_grid0 = 26 + top_h + 8
    for pt in points:
        idx = int(pt["point_index"])
        rr, cc = divmod(idx - 1, cols)
        ox = 5 + cc * cw
        oy = y_grid0 + rr * ch
        px, py = int(pt["x"]), int(pt["y"])
        patch = np.full((crop_size, crop_size, 3), 24, dtype=np.uint8)
        y0, y1 = py - half, py - half + crop_size
        x0, x1 = px - half, px - half + crop_size
        sy0, sy1 = max(0, y0), min(h, y1)
        sx0, sx1 = max(0, x0), min(w, x1)
        patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb_x[sy0:sy1, sx0:sx1]
        pim = Image.fromarray(patch, mode="RGB")
        pd = ImageDraw.Draw(pim)
        cx, cy = half, half
        for d_off, col in [(1, (0, 0, 0)), (0, (255, 235, 40))]:
            pd.line([cx - 18, cy + d_off, cx - 5, cy + d_off], fill=col, width=1)
            pd.line([cx + 5, cy + d_off, cx + 18, cy + d_off], fill=col, width=1)
            pd.line([cx + d_off, cy - 18, cx + d_off, cy - 5], fill=col, width=1)
            pd.line([cx + d_off, cy + 5, cx + d_off, cy + 18], fill=col, width=1)
        pd.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=(255, 235, 40), width=1)
        draw.rectangle([ox, oy, ox + crop_size + 8, oy + 20], fill=(24, 32, 46))
        draw.text((ox + 5, oy + 4), f"Point #{idx} ({px}, {py})", fill=(255, 235, 110))
        canvas.paste(pim, (ox + 4, oy + 21))
    return np.asarray(canvas, dtype=np.uint8)


def _extract_point_conflict_attrs(
    px: int,
    py: int,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    prot_seg: np.ndarray,
    of_agg: dict[str, np.ndarray],
    s4_raw_rows: list[dict[str, Any]],
    s4_cons_rows: list[dict[str, Any]],
    s4_s2_masks: np.ndarray,
    caps_s4_raw: np.ndarray,
    caps_s4_cons: np.ndarray,
    cond: str,
) -> dict[str, Any]:
    """Extract exact Stage 1, OneFormer, and Stage 2 attributes at `(px, py)` for Experiment C."""
    in_prot = bool(prot_seg[py, px])
    s1_lbl = "unsegmented"
    s1_tier = "none"
    # Strictest Stage 1 label covering (px, py)
    for rr, mm in zip(s1_rows, s1_masks, strict=True):
        if rr["tier"] == "scene":
            continue
        if mm[py, px]:
            if rr["tier"] == "T1" or s1_lbl == "unsegmented":
                s1_lbl = str(rr["semantic_label"])
                s1_tier = str(rr["tier"])
                if rr["tier"] == "T1":
                    break

    of_b = GEOCERA_DENSE_BUCKETS[int(of_agg["mapped_pred"][py, px])]
    of_c = float(of_agg["mapped_p_max"][py, px])

    # Find strictest contributing Stage 2 region at (px, py)
    reg_id = ""
    reg_ts = False
    reg_u = None
    reg_dense = False
    for r_raw, r_c, m2 in zip(s4_raw_rows, s4_cons_rows, s4_s2_masks, strict=True):
        if m2[py, px]:
            reg_id = str(r_raw["region_id"])
            reg_ts = bool(r_raw["too_small"])
            reg_u = r_raw["B3"]["u"]
            reg_dense = str(r_raw["parent_region_id"]).startswith("d_")
            if r_c["permissions"][cond]["B3"] == "keep":
                break

    return {
        "s1_label": s1_lbl,
        "s1_tier": s1_tier,
        "in_s1_prot": in_prot,
        "of_bucket": of_b,
        "of_conf": round(of_c, 5),
        "s4_raw_perm": _cap_name(int(caps_s4_raw[py, px])),
        "s4_cons_perm": _cap_name(int(caps_s4_cons[py, px])),
        "s4_region_id": reg_id,
        "s4_is_dense": reg_dense,
        "s4_too_small": reg_ts,
        "s4_u_b3": "" if reg_u is None else f"{float(reg_u):.6f}",
    }


# ---------------------------------------------------------------------------
# Subcommand 1: RUN_GPU (UIT MIG 18GB — Smoke 4 Slots or Full 40 Slots)
# ---------------------------------------------------------------------------


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    # Strict IEEE FP32 determinism matching core LockedModels & Round 11.3
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t_wall0 = time.perf_counter()
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific
    r_cfg = load_round11_3_1_config(args.r11_3_1_config)
    ev_cfg = base_cfg["evidence"]
    root_seed = int(base_cfg["root_seed"])

    ns = SimpleNamespace(
        config=args.config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    labels_sorted = sorted(data.inputs.labels, key=lambda r: int(r["class_id"]))
    country_labels = [str(row["prompt_country"]) for row in labels_sorted]

    samples_all = [json.loads(ln) for ln in args.sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    samples_all.sort(key=lambda r: str(r["sample_id"]))
    if args.smoke:
        smoke_ids = {"A08", "B05", "B07", "D08"}
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.3.1] SMOKE MODE on 4 high-signal slots: {sorted(smoke_ids)}", flush=True)
    elif args.slot_shard:
        sh_i, sh_n = [int(x) for x in str(args.slot_shard).split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
        print(f"[round11.3.1] SHARD {sh_i}/{sh_n} ({len(samples)} slots, cache_only={args.cache_only}): {[s['sample_id'] for s in samples]}", flush=True)
    else:
        samples = samples_all
        print(f"[round11.3.1] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load historical references for parity & cross-audit scoring
    r11_1_pts = _read_csv(args.r11_1_e3_ann_csv)
    r11_1_by_sid = defaultdict(list)
    for row in r11_1_pts: r11_1_by_sid[row["sample_id"]].append(row)

    r11_2_pts = _read_csv(args.r11_2_blind_meta_csv)
    r11_2_by_sid = defaultdict(list)
    for row in r11_2_pts: r11_2_by_sid[row["sample_id"]].append(row)

    r11_3_pts = _read_csv(args.r11_3_blind_meta_csv)
    r11_3_by_sid = defaultdict(list)
    for row in r11_3_pts: r11_3_by_sid[row["sample_id"]].append(row)

    r11_3_reg_s4: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in _read_csv(args.r11_3_per_region_csv):
        if row["variant"] == "S4":
            r11_3_reg_s4[row["sample_id"]][row["region_id"]] = row

    r11_3_abl_a_s4 = {r["sample_id"]: r for r in _read_csv(args.r11_3_abl_a_csv) if r["variant"] == "S4"}
    r11_3_abl_e_s4 = {r["sample_id"]: r for r in _read_csv(args.r11_3_abl_e_csv) if r["variant"] == "S4_Gdiag"}

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    blind_dir = out_dir / "blinded_audit"
    viz_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    exp_a_cache = cache_dir / "exp_a_cosines"
    exp_a_cache.mkdir(parents=True, exist_ok=True)

    # Preload RGB + locked Stage 1-2 sources
    rgb_by_sid: dict[str, np.ndarray] = {}
    src_bundle: dict[str, dict[str, Any]] = {}
    for srow in samples:
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        rgb_x, s2_rows, s2_masks, prot_union, ui_u0 = data.source(src_id)
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])

        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])

        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "srow": srow, "src_id": src_id, "cond": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "class_id": int(score_meta["class_id"]),
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "ui_u0": ui_u0, "prot_union_h0": prot_union, "prot_seg_h0": prot_seg,
            "s1_rows": s1_rows, "s1_masks": s1_masks,
            "s2_rows_h0": s2_rows, "s2_masks_h0": s2_masks,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
        }

    # ------------------------------------------------------------------
    # STAGE 1 — Dense Inference: OF_640ap (primary) + M2F_384sq (G4 parity ONLY)
    # ------------------------------------------------------------------
    compute_log: list[dict[str, Any]] = []
    tmap_ade = r_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r_cfg["dense_fusion"]["eps"])
    prep_specs = [
        {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"},
        {"id": "M2F_384sq", "model": "M2F_ADE_G4_PARITY_ONLY", "preprocess": "official_384sq", "resize_mode": "square_384"},
    ]
    for pcfg in prep_specs:
        mcfg = r_cfg["dense_models"][pcfg["model"]]
        mdir = args.dense_models_dir / str(mcfg["model_key"])
        stat = _run_dense_prep_all_slots(pcfg, mcfg, mdir, tmap_ade, samples, rgb_by_sid, cache_dir, eps)
        compute_log.append(stat)

    # ------------------------------------------------------------------
    # STAGE 2 — StreetCLIP P2 (Exp A: X0-X3 x 5 seeds + Exp B: G0-G6 + Exp C)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_sc0 = time.perf_counter()
    exp_a_cfg = r_cfg["experiment_a_xai_stability"]
    scorer = BatchedP2StreetCLIP(base_cfg, args.model_index, country_labels, batch_size=int(exp_a_cfg["batch_size"]))

    exp_a_slot_rows: list[dict[str, Any]] = []
    exp_a_seed_rows: list[dict[str, Any]] = []
    exp_a_region_rows: list[dict[str, Any]] = []
    exp_a_ctrl_diag_rows: list[dict[str, Any]] = []
    exp_b_slot_rows: list[dict[str, Any]] = []
    exp_b_diag_rows: list[dict[str, Any]] = []
    exp_c_ub_rows: list[dict[str, Any]] = []
    exp_c_pt_attr_rows: list[dict[str, Any]] = []
    repro_rows: list[dict[str, Any]] = []
    indep_meta_rows: list[dict[str, Any]] = []
    r11_1_perm_rows: list[dict[str, Any]] = []
    r11_2_perm_rows: list[dict[str, Any]] = []
    r11_3_perm_rows: list[dict[str, Any]] = []
    slot_meta: dict[str, dict[str, Any]] = {}

    fusion_cfg = r_cfg["dense_fusion"]
    nav_guard_cfg = r_cfg["experiment_b_geographic_guard"]["road_paint_nav_guard"]
    crn_stream_r113 = str(exp_a_cfg["r11_3_crn_stream"])
    stab_stream = str(exp_a_cfg["seed_stream"])
    rep_seeds = [int(x) for x in exp_a_cfg["replicate_seeds"]]
    ctrl_variants = [(str(v["variant"]), int(v["controls_max"])) for v in exp_a_cfg["controls_variants"]]
    diag_focus_slots = set(r_cfg["experiment_b_geographic_guard"]["diagnostic_focus_slots"])

    fresh_cos_max_diff = 0.0
    tot_exp_a_unique_fwds = 0
    tot_exp_a_logical_fwds = 0
    tot_exp_a_cache_hits = 0
    tot_exp_b_new_fwds = 0

    for s_idx, srow in enumerate(samples):
        t_slot0 = time.perf_counter()
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x = b["rgb_x"]
        h, w = rgb_x.shape[:2]
        cond, group, country, src_id = b["cond"], b["group"], b["country"], b["src_id"]
        slot_meta[sid] = {"sample_id": sid, "source_id": src_id, "condition": cond, "group": group, "country": country}

        ui_info = build_ui_guard(b["ui_u0"], r_cfg["e0_ui_guard"])
        u0, u_guard = ui_info["u0"], ui_info["u_guard"]
        non_ui_guard = ~u_guard
        a_guard = float(max(int(non_ui_guard.sum()), 1))

        # 0. Exact Full-Map H0 Parity (np.array_equal + full permission_map_sha256!)
        caps_h0_ref = permissions(b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], "B3", cond)
        s2_h0_r, s2_h0_m = scoring_regions(b["s1_rows"], b["s1_masks"], b["prot_union_h0"], ev_cfg)
        sc_h0_re = derive_evidence(b["cached_cosines_h0"], b["s2_rows_h0"], b["class_id"], b["confuser"], ev_cfg)
        caps_h0_re = permissions(sc_h0_re["regions"], s2_h0_m, b["prot_union_h0"], "B3", cond)
        h0_arr_equal = bool(np.array_equal(caps_h0_ref, caps_h0_re))
        h0_sha_ref = permission_map_sha256(caps_h0_ref)
        h0_sha_re = permission_map_sha256(caps_h0_re)
        assert h0_arr_equal and h0_sha_ref == h0_sha_re, f"H0 full-map array_equal parity failed on {sid}!"

        base_cos = b["cached_cosines_h0"][0]
        if s_idx < 4:
            fresh_c0 = scorer.score_images([rgb_x])[0]
            fresh_cos_max_diff = max(fresh_cos_max_diff, float(np.abs(fresh_c0 - base_cos).max()))

        # Load OneFormer (primary) & M2F (strictly G4 parity)
        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")
        m2f_agg = _load_dense_agg(cache_dir / "M2F_384sq" / f"{sid}.npz")

        # Build H1 base + S4 fusion (tau_add=0.70, tau_guard=0.70, NO H2a/H2b)
        h1_st = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r_cfg["h1_compound_correction"])
        fused_s4 = fuse_stage1_with_dense_decoupled(
            "S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )
        prot_u_s4 = fused_s4["protected_union"]
        s2_r_s4, s2_m_s4 = fused_s4["s2_rows"], fused_s4["s2_masks"]
        blurred_ug = blurred_reference(rgb_x, ev_cfg, u_guard)

        # Build S0 caps (H0_Guard baseline) for K->L / K->R audit reference
        prot_u_s0 = u_guard | b["prot_seg_h0"]
        s2_r_s0, s2_m_s0 = scoring_regions(b["s1_rows"], b["s1_masks"], prot_u_s0, ev_cfg)

        # ------------------------------------------------------------------
        # EXPERIMENT A: Sample 5 independent seeds x 64 nested controls + X0_parity
        # ------------------------------------------------------------------
        offsets_by_seed: dict[int, dict[int, dict[str, Any]]] = {s: {} for s in rep_seeds}
        offsets_x0_par: dict[int, dict[str, Any]] = {}
        mask_by_sha: dict[str, np.ndarray] = {}
        unique_reg_shas: set[str] = set()
        unique_ctrl_keys: set[tuple[str, int, int]] = set()
        logical_ctrl_draws = 0

        for ridx, (r2, m2) in enumerate(zip(s2_r_s4, s2_m_s4, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            mask_by_sha[m_sha] = m2
            unique_reg_shas.add(m_sha)

            # 5 independent replicate seeds (0..4) x max 64 nested controls
            for rseed in rep_seeds:
                oinf = sample_nested_control_offsets(
                    m2, src_id, m_sha, rseed, root_seed, stab_stream, 64, u_guard,
                )
                offsets_by_seed[rseed][ridx] = oinf
                logical_ctrl_draws += len(oinf["offsets"])
                for dx, dy in oinf["offsets"]:
                    unique_ctrl_keys.add((m_sha, int(dx), int(dy)))

            # Separate X0_parity (exact Round 11.3 S4 CRN seed!)
            rid = str(r2["region_id"])
            is_dense = str(r2["parent_region_id"]).startswith("d_")
            p_seed = child_seed(root_seed, crn_stream_r113, [src_id, m_sha]) if is_dense else child_seed(root_seed, "area-control", [src_id, rid])
            p_offs = [(int(o[0]), int(o[1])) for o in control_positions(m2, p_seed, 8, u_guard)]
            p_ious = [float(mask_iou(m2, shifted_mask(m2, o))) for o in p_offs]
            offsets_x0_par[ridx] = {"seed": int(p_seed), "offsets": p_offs, "iou_to_region": p_ious, "n_valid_controls": len(p_offs)}
            for dx, dy in p_offs:
                unique_ctrl_keys.add((m_sha, int(dx), int(dy)))

        # Also add S0 non-too-small regions into same cosine cache so S0 is free/deduped!
        s0_offs_par: dict[int, dict[str, Any]] = {}
        for ridx, (r2, m2) in enumerate(zip(s2_r_s0, s2_m_s0, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            mask_by_sha[m_sha] = m2
            unique_reg_shas.add(m_sha)
            p_seed = child_seed(root_seed, "area-control", [src_id, str(r2["region_id"])])
            p_offs = [(int(o[0]), int(o[1])) for o in control_positions(m2, p_seed, 8, u_guard)]
            p_ious = [float(mask_iou(m2, shifted_mask(m2, o))) for o in p_offs]
            s0_offs_par[ridx] = {"seed": int(p_seed), "offsets": p_offs, "iou_to_region": p_ious}
            for dx, dy in p_offs:
                unique_ctrl_keys.add((m_sha, int(dx), int(dy)))

        # Check resumable per-slot cosine cache on disk!
        manifest_sig = json.dumps({"regs": sorted(unique_reg_shas), "ctrls": sorted(unique_ctrl_keys)}, separators=(",", ":")).encode("utf-8")
        manifest_sha = hashlib.sha256(manifest_sig).hexdigest()
        slot_cache_path = exp_a_cache / f"{sid}.npz"
        region_cos_by_sha: dict[str, np.ndarray] = {}
        ctrl_cos_by_key: dict[tuple[str, int, int], np.ndarray] = {}

        loaded_cache = False
        if slot_cache_path.is_file():
            with np.load(slot_cache_path, allow_pickle=False) as zp:
                if str(zp["manifest_sha"].item()) == manifest_sha:
                    r_keys = json.loads(zp["reg_keys"].tobytes().decode("utf-8"))
                    c_keys = json.loads(zp["ctrl_keys"].tobytes().decode("utf-8"))
                    r_mat = zp["reg_cos"].astype(np.float32)
                    c_mat = zp["ctrl_cos"].astype(np.float32)
                    for k, v in zip(r_keys, r_mat, strict=True):
                        region_cos_by_sha[str(k)] = v
                    for k, v in zip(c_keys, c_mat, strict=True):
                        ctrl_cos_by_key[(str(k[0]), int(k[1]), int(k[2]))] = v
                    loaded_cache = True
                    tot_exp_a_cache_hits += len(r_keys) + len(c_keys)

        if not loaded_cache:
            tasks: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
            for m_sha in sorted(unique_reg_shas):
                tasks.append((("R", m_sha), mask_by_sha[m_sha], None))
            for m_sha, dx, dy in sorted(unique_ctrl_keys):
                tasks.append((("C", m_sha, dx, dy), mask_by_sha[m_sha], (dx, dy)))
            scored = _score_pending_tasks_streamed(scorer, rgb_x, blurred_ug, tasks, chunk_size=512)
            for k, vec in scored.items():
                if k[0] == "R":
                    region_cos_by_sha[k[1]] = vec
                else:
                    ctrl_cos_by_key[(k[1], k[2], k[3])] = vec
            tot_exp_a_unique_fwds += len(tasks)
            # Save per-slot disk cache atomically for 100% resumability & shard safety!
            r_keys = sorted(region_cos_by_sha.keys())
            c_keys = sorted(ctrl_cos_by_key.keys())
            tmp_npz = slot_cache_path.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp_npz,
                manifest_sha=np.array(manifest_sha),
                reg_keys=np.frombuffer(json.dumps(r_keys).encode("utf-8"), dtype=np.uint8),
                ctrl_keys=np.frombuffer(json.dumps(c_keys).encode("utf-8"), dtype=np.uint8),
                reg_cos=np.stack([region_cos_by_sha[k] for k in r_keys], axis=0) if r_keys else np.empty((0, len(country_labels)), dtype=np.float32),
                ctrl_cos=np.stack([ctrl_cos_by_key[k] for k in c_keys], axis=0) if c_keys else np.empty((0, len(country_labels)), dtype=np.float32),
            )
            os.replace(tmp_npz, slot_cache_path)
        tot_exp_a_logical_fwds += logical_ctrl_draws + len(unique_reg_shas)
        if args.cache_only:
            print(
                f"[round11.3.1 cache_only] {s_idx+1}/{len(samples)} ({sid}) cached in {time.perf_counter()-t_slot0:.1f}s | "
                f"loaded_cache={loaded_cache} | total SC fwds={scorer.forwards:,} (sc_s={scorer.seconds:.1f}s)",
                flush=True,
            )
            continue

        # Evaluate S0 baseline (H0_Guard)
        s0_res = derive_s4_cons_for_prefix(
            base_cos, region_cos_by_sha, ctrl_cos_by_key, s0_offs_par,
            s2_r_s0, s2_m_s0, prot_u_s0, cond, b["class_id"], b["confuser"], ev_cfg, 8,
        )
        caps_s0 = permissions(s0_res["scored_rows_raw"], s2_m_s0, prot_u_s0, "B3", cond)

        # Evaluate X0_parity (exact Round 11.3 S4 & S4_cons!)
        x0_par = derive_s4_cons_for_prefix(
            base_cos, region_cos_by_sha, ctrl_cos_by_key, offsets_x0_par,
            s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, 8,
        )
        caps_s4_raw_par = permissions(x0_par["scored_rows_raw"], s2_m_s4, prot_u_s4, "B3", cond)
        caps_s4_cons_par = x0_par["caps_b3_cons"]

        # Verify X0_parity against Round 11.3 S4 & S4_cons!
        ref_r113_regs = r11_3_reg_s4.get(sid, {})
        cur_r_map = {str(r["region_id"]): r for r in x0_par["scored_rows_raw"]}
        x0_id_exact = set(ref_r113_regs.keys()) == set(cur_r_map.keys())
        x0_perm_mism = 0
        x0_max_du = 0.0
        for rid, rr_ref in ref_r113_regs.items():
            rc = cur_r_map.get(rid)
            if rc is None:
                continue
            if str(rr_ref["perm_b3"]) != str(rc["permissions"][cond]["B3"]):
                x0_perm_mism += 1
            if rr_ref["u_b3"] not in ("", "None") and rc["B3"]["u"] is not None:
                x0_max_du = max(x0_max_du, abs(float(rr_ref["u_b3"]) - float(rc["B3"]["u"])))
        ref_s4c_cov = float(r11_3_abl_a_s4[sid]["cons_C_post_B3_frac"])
        cur_s4c_cov = float(((caps_s4_cons_par != KEEP) & non_ui_guard).sum()) / a_guard

        # Evaluate ALL 4 nested control levels (X0=8, X1=16, X2=32, X3=64) across 5 independent seeds!
        exp_a_caps: dict[str, list[np.ndarray]] = {}
        exp_a_rows: dict[str, list[list[dict[str, Any]]]] = {}
        for xk, c_lim in ctrl_variants:
            caps_list = []
            rows_list = []
            for rseed in rep_seeds:
                res = derive_s4_cons_for_prefix(
                    base_cos, region_cos_by_sha, ctrl_cos_by_key, offsets_by_seed[rseed],
                    s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, c_lim,
                )
                c_b3 = res["caps_b3_cons"]
                caps_list.append(c_b3)
                rows_list.append(res["scored_rows_cons"])
                l_m = (c_b3 == CAP_LIGHT) & non_ui_guard
                r_m = (c_b3 == INPAINT) & non_ui_guard
                lr_m = l_m | r_m
                exp_a_seed_rows.append({
                    "sample_id": sid, "condition": cond, "group": group, "country": country,
                    "variant": xk, "controls_max": c_lim, "replicate_seed": rseed,
                    "C_post_B3_frac": float(lr_m.sum()) / a_guard,
                    "L_frac": float(l_m.sum()) / a_guard,
                    "R_frac": float(r_m.sum()) / a_guard,
                    "n_locked_too_small": res["n_locked_too_small"],
                    "n_locked_insuff_controls": res["n_locked_insuff"],
                    "caps_sha256": permission_map_sha256(c_b3),
                })
            exp_a_caps[xk] = caps_list
            exp_a_rows[xk] = rows_list

            stab = compute_slot_stability_metrics(caps_list, rows_list, s2_m_s4, non_ui_guard, cond)
            # Control shortfall & overlap diagnostics for this variant
            n_shortfall = 0
            n_insuff = 0
            ov_list = []
            valid_cnts = []
            for ridx, r2 in enumerate(s2_r_s4):
                if r2["too_small"]:
                    continue
                for rseed in rep_seeds:
                    oi = offsets_by_seed[rseed][ridx]
                    nc = min(c_lim, oi["n_valid_controls"])
                    valid_cnts.append(nc)
                    if nc < c_lim:
                        n_shortfall += 1
                    if nc < int(ev_cfg["controls_min"]):
                        n_insuff += 1
                    ov_list.append(oi["prefix_ctrl_pairwise_iou"][c_lim])
            n_eval_reg_seeds = max(len(valid_cnts), 1)
            exp_a_slot_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "variant": xk, "controls_max": c_lim,
                "C_post_mean": stab["cov_mean"], "C_post_sd": stab["cov_sd"],
                "C_post_min": stab["cov_min"], "C_post_max": stab["cov_max"], "C_post_range": stab["cov_range"],
                "L_mean": stab["l_mean"], "L_sd": stab["l_sd"],
                "R_mean": stab["r_mean"], "R_sd": stab["r_sd"],
                "pixel_disagree_mean": stab["pixel_disagree_mean"],
                "pixel_disagree_max": stab["pixel_disagree_max"],
                "pixel_disagree_kl": stab["pixel_disagree_kl"],
                "pixel_disagree_kr": stab["pixel_disagree_kr"],
                "pixel_disagree_lr": stab["pixel_disagree_lr"],
                "n_non_too_small": stab["n_non_too_small"],
                "n_flipped_regions": stab["n_flipped_regions"],
                "region_any_flip_rate": stab["region_any_flip_rate"],
                "region_pairwise_flip_rate": stab["region_pairwise_flip_rate"],
                "slot_has_any_flip": stab["slot_has_any_flip"],
                "u_sd_median": stab["u_sd_median"], "u_sd_mean": stab["u_sd_mean"],
                "mean_actual_controls": float(np.mean(valid_cnts)) if valid_cnts else 0.0,
                "shortfall_frac": float(n_shortfall) / float(n_eval_reg_seeds),
                "insuff_controls_frac": float(n_insuff) / float(n_eval_reg_seeds),
                "ctrl_pairwise_iou_mean": float(np.mean(ov_list)) if ov_list else 0.0,
            })
            exp_a_ctrl_diag_rows.append({
                "sample_id": sid, "condition": cond, "variant": xk, "controls_max": c_lim,
                "n_non_ts_regions": stab["n_non_too_small"],
                "mean_actual_controls": float(np.mean(valid_cnts)) if valid_cnts else 0.0,
                "min_actual_controls": min(valid_cnts) if valid_cnts else 0,
                "shortfall_region_seeds": n_shortfall,
                "insuff_region_seeds": n_insuff,
                "ctrl_pairwise_iou_mean": float(np.mean(ov_list)) if ov_list else 0.0,
                "ctrl_pairwise_iou_max": float(np.max(ov_list)) if ov_list else 0.0,
            })
            for rs in stab["region_stats"]:
                exp_a_region_rows.append({
                    "sample_id": sid, "condition": cond, "group": group, "variant": xk, "controls_max": c_lim,
                    **rs,
                })

        # ------------------------------------------------------------------
        # EXPERIMENT B: Geographic Protection Guard G0-G6 (Fixed X0_parity CRN!)
        # ------------------------------------------------------------------
        rs_of_only = build_road_sidewalk_union(h1_st["rows"], h1_st["masks"], of_agg, non_ui_guard, m2f_agg=None)
        rs_g4_m2f_of = build_road_sidewalk_union(h1_st["rows"], h1_st["masks"], of_agg, non_ui_guard, m2f_agg=m2f_agg)
        g_of = build_road_paint_nav_guard(rgb_x, rs_of_only, nav_guard_cfg)
        g_m2f_of = build_road_paint_nav_guard(rgb_x, rs_g4_m2f_of, nav_guard_cfg)

        def _eval_pre_xai_variant(vname: str, tau_g: float, extra_g: np.ndarray | None) -> dict[str, Any]:
            nonlocal tot_exp_b_new_fwds
            f = fuse_stage1_with_dense_decoupled(
                "S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, of_agg,
                tau_add=0.70, tau_guard=tau_g, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                extra_guard_mask=extra_g, region_id_prefix="s4",
            )
            p_u = f["protected_union"]
            s2r, s2m = f["s2_rows"], f["s2_masks"]
            offs_map: dict[int, dict[str, Any]] = {}
            new_tasks: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
            for ridx, (r2, m2) in enumerate(zip(s2r, s2m, strict=True)):
                if r2["too_small"]:
                    continue
                m_sha = mask_sha256(m2)
                if m_sha not in region_cos_by_sha:
                    region_cos_by_sha[m_sha] = None  # type: ignore[assignment]
                    new_tasks.append((("R", m_sha), m2, None))
                rid = str(r2["region_id"])
                is_dense = str(r2["parent_region_id"]).startswith("d_")
                p_seed = child_seed(root_seed, crn_stream_r113, [src_id, m_sha]) if is_dense else child_seed(root_seed, "area-control", [src_id, rid])
                p_offs = [(int(o[0]), int(o[1])) for o in control_positions(m2, p_seed, 8, u_guard)]
                p_ious = [float(mask_iou(m2, shifted_mask(m2, o))) for o in p_offs]
                offs_map[ridx] = {"seed": int(p_seed), "offsets": p_offs, "iou_to_region": p_ious}
                for dx, dy in p_offs:
                    ck = (m_sha, int(dx), int(dy))
                    if ck not in ctrl_cos_by_key:
                        ctrl_cos_by_key[ck] = None  # type: ignore[assignment]
                        new_tasks.append((("C", m_sha, int(dx), int(dy)), m2, (int(dx), int(dy))))
            if new_tasks:
                sc_new = _score_pending_tasks_streamed(scorer, rgb_x, blurred_ug, new_tasks, chunk_size=256)
                tot_exp_b_new_fwds += len(new_tasks)
                for k, vec in sc_new.items():
                    if k[0] == "R":
                        region_cos_by_sha[k[1]] = vec
                    else:
                        ctrl_cos_by_key[(k[1], k[2], k[3])] = vec
            res = derive_s4_cons_for_prefix(
                base_cos, region_cos_by_sha, ctrl_cos_by_key, offs_map,
                s2r, s2m, p_u, cond, b["class_id"], b["confuser"], ev_cfg, 8,
            )
            return {
                "variant": vname, "fused": f, "caps": res["caps_b3_cons"],
                "rows_cons": res["scored_rows_cons"], "s2_masks": s2m,
                "n_new_fwds": len(new_tasks), "n_locked_ts": res["n_locked_too_small"],
            }

        g_res: dict[str, dict[str, Any]] = {}
        # G0 = S4_cons (tau_guard=0.70, no guard) — exact X0_parity!
        g_res["G0"] = {
            "variant": "G0", "fused": fused_s4, "caps": caps_s4_cons_par,
            "rows_cons": x0_par["scored_rows_cons"], "s2_masks": s2_m_s4,
            "n_new_fwds": 0, "n_locked_ts": x0_par["n_locked_too_small"],
        }
        # G1 = S4_cons (tau_guard=0.50, no guard)
        g_res["G1"] = _eval_pre_xai_variant("G1", 0.50, None)
        # G2 = S4_cons (tau_guard=0.70) + Pre-XAI Guard (OF-only)
        g_res["G2"] = _eval_pre_xai_variant("G2", 0.70, g_of["combined_guard"])
        # G3 = S4_cons (tau_guard=0.70) + Post-XAI Guard (OF-only, 0 extra forwards!)
        g_res["G3"] = {
            "variant": "G3", "fused": fused_s4, "caps": apply_post_xai_guard(g_res["G0"]["caps"], g_of["combined_guard"]),
            "rows_cons": g_res["G0"]["rows_cons"], "s2_masks": s2_m_s4,
            "n_new_fwds": 0, "n_locked_ts": g_res["G0"]["n_locked_ts"],
        }
        # G4 = Round 11.3 S4_Gdiag parity reference (tau_guard=0.50, Pre-XAI Guard SAM2+M2F+OF!)
        g_res["G4"] = _eval_pre_xai_variant("G4", 0.50, g_m2f_of["combined_guard"])
        # G5 = S4_cons (tau_guard=0.50) + Pre-XAI Guard (OF-only)
        g_res["G5"] = _eval_pre_xai_variant("G5", 0.50, g_of["combined_guard"])
        # G6 = S4_cons (tau_guard=0.50) + Post-XAI Guard (OF-only, 0 extra forwards!)
        g_res["G6"] = {
            "variant": "G6", "fused": g_res["G1"]["fused"], "caps": apply_post_xai_guard(g_res["G1"]["caps"], g_of["combined_guard"]),
            "rows_cons": g_res["G1"]["rows_cons"], "s2_masks": g_res["G1"]["s2_masks"],
            "n_new_fwds": 0, "n_locked_ts": g_res["G1"]["n_locked_ts"],
        }

        # Verify G4 parity against Round 11.3 ablation-e-geographic-guard.csv!
        ref_g4_cov = float(r11_3_abl_e_s4[sid]["gdiag_C_post_B3_frac"])
        cur_g4_cov = float(((g_res["G4"]["caps"] != KEEP) & non_ui_guard).sum()) / a_guard
        ref_g4_gpx = int(r11_3_abl_e_s4[sid]["extra_paint_nav_guard_px"])
        cur_g4_gpx = int(g_res["G4"]["fused"]["extra_guard"].sum())

        repro_rows.append({
            "sample_id": sid, "condition": cond,
            "h0_full_map_array_equal": h0_arr_equal,
            "h0_caps_sha256": h0_sha_re,
            "x0_r11_3_region_ids_exact": x0_id_exact,
            "x0_r11_3_perm_b3_mismatches": x0_perm_mism,
            "x0_r11_3_max_abs_du_b3": x0_max_du,
            "x0_s4cons_abs_delta_C_post": abs(cur_s4c_cov - ref_s4c_cov),
            "g4_r11_3_abs_delta_C_post": abs(cur_g4_cov - ref_g4_cov),
            "g4_r11_3_guard_px_diff": cur_g4_gpx - ref_g4_gpx,
        })

        # Record Exp B per-slot metrics (G0..G6)
        g0_caps = g_res["G0"]["caps"]
        for vspec in r_cfg["experiment_b_geographic_guard"]["variants"]:
            vk = str(vspec["variant"])
            cg = g_res[vk]["caps"]
            fg = g_res[vk]["fused"]
            l_m = (cg == CAP_LIGHT) & non_ui_guard
            r_m = (cg == INPAINT) & non_ui_guard
            lr_m = l_m | r_m
            k_to_lr_vs_g0 = (g0_caps == KEEP) & lr_m
            lr_to_k_vs_g0 = (g0_caps != KEEP) & (cg == KEEP) & non_ui_guard
            # Record guard pixel overlap (informational only; NOT ground truth!)
            exp_b_slot_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "variant": vk, "tau_guard": vspec["tau_guard"], "guard_mode": vspec["guard_mode"],
                "road_source": vspec["road_source"],
                "C_post_B3_frac": float(lr_m.sum()) / a_guard,
                "L_frac": float(l_m.sum()) / a_guard,
                "R_frac": float(r_m.sum()) / a_guard,
                "delta_C_vs_G0_frac": (float(lr_m.sum()) - float(((g0_caps != KEEP) & non_ui_guard).sum())) / a_guard,
                "K_to_LR_vs_G0_frac": float(k_to_lr_vs_g0.sum()) / a_guard,
                "LR_to_K_vs_G0_frac": float(lr_to_k_vs_g0.sum()) / a_guard,
                "M_guard_total_frac": float((fg["m_guard"] & non_ui_guard).sum()) / a_guard,
                "photometric_guard_px": 0 if vspec["guard_mode"] == "none" else (int(g_m2f_of["combined_guard"].sum()) if vk == "G4" else int(g_of["combined_guard"].sum())),
                "ui_error_px": int((u_guard & (cg != KEEP)).sum()),
                "n_s2_regions": len(g_res[vk]["rows_cons"]),
                "n_new_sc_fwds": g_res[vk]["n_new_fwds"],
                "caps_sha256": permission_map_sha256(cg),
            })

        # Deep-dive diagnostics on C10, A08, D01, D04, D08, B05, B07
        if sid in diag_focus_slots:
            for pair_lbl, va, vb in [("G1-G0", "G1", "G0"), ("G2-G0", "G2", "G0"), ("G3-G2", "G3", "G2"), ("G5-G4", "G5", "G4"), ("G6-G5", "G6", "G5")]:
                ca, cb = g_res[va]["caps"], g_res[vb]["caps"]
                ra_map = {str(r["region_id"]): r for r in g_res[va]["rows_cons"]}
                rb_map = {str(r["region_id"]): r for r in g_res[vb]["rows_cons"]}
                n_id_diff = len(set(ra_map) ^ set(rb_map))
                flips = []
                for rid in sorted(set(ra_map) & set(rb_map)):
                    pa, pb = ra_map[rid]["permissions"][cond]["B3"], rb_map[rid]["permissions"][cond]["B3"]
                    if pa != pb:
                        ua, ub = ra_map[rid]["B3"]["u"], rb_map[rid]["B3"]["u"]
                        flips.append(f"{rid}({pb}->{pa},u:{ub}->{ua})")
                exp_b_diag_rows.append({
                    "sample_id": sid, "condition": cond, "comparison": pair_lbl,
                    "delta_C_pp": 100.0 * (float(((ca != KEEP) & non_ui_guard).sum()) - float(((cb != KEEP) & non_ui_guard).sum())) / a_guard,
                    "opened_vs_b_px": int(((cb == KEEP) & (ca != KEEP) & non_ui_guard).sum()),
                    "locked_vs_b_px": int(((cb != KEEP) & (ca == KEEP) & non_ui_guard).sum()),
                    "region_id_symdiff": n_id_diff,
                    "n_shared_region_flips": len(flips),
                    "flipped_regions_detail": "; ".join(flips[:8]),
                })

        # ------------------------------------------------------------------
        # EXPERIMENT C: Pixel-Level Conflict Upper Bound
        # ------------------------------------------------------------------
        ub = compute_slot_conflict_upper_bound(h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, of_agg, caps_s4_cons_par)
        exp_c_ub_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": country, **ub})

        # Build S1_editable mask (for T4 stratum & conflict viz)
        s1_edit_m = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(h1_st["rows"], h1_st["masks"], strict=True):
            if rr["tier"] in {"T2", "T3"} and str(rr["semantic_label"]) in EDITABLE:
                s1_edit_m |= mm
        s1_edit_m &= non_ui_guard & (~b["prot_seg_h0"])

        # ------------------------------------------------------------------
        # INDEPENDENT 320-PT (8/slot) BLINDED GUARD & CONFLICT AUDIT
        # ------------------------------------------------------------------
        indep_pts = sample_independent_guard_audit_points(
            sid, src_id, rgb_x, u_guard,
            g_of["nav_white_mask"], g_of["colored_paint_mask"], rs_of_only,
            s1_edit_m, of_agg, caps_s4_cons_par, r_cfg["independent_blinded_audit"], root_seed=root_seed,
        )
        # Render strictly BLINDED 2x4 1:1 sheet!
        sheet = _render_blinded_8pt_sheet(sid, rgb_x, indep_pts, crop_size=int(r_cfg["independent_blinded_audit"]["crop_size_px"]))
        _save_jpg(blind_dir / f"{sid}_blinded.jpg", sheet, quality=92)

        # Build unified variant caps map for recording permissions on ALL 4 audit point sets
        eval_caps_map: dict[str, np.ndarray] = {"S0": caps_s0}
        for vk in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"):
            eval_caps_map[vk] = g_res[vk]["caps"]
        for xk, _ in ctrl_variants:
            for rseed in rep_seeds:
                eval_caps_map[f"{xk}_s{rseed}"] = exp_a_caps[xk][rseed]

        for pt in indep_pts:
            px, py = int(pt["x"]), int(pt["y"])
            rec = {
                **pt,
                "condition": cond, "group": group, "country": country,
                "in_of_photometric_guard": bool(g_of["combined_guard"][py, px]),
                "in_of_nav_white": bool(g_of["nav_white_mask"][py, px]),
                "in_of_colored_paint": bool(g_of["colored_paint_mask"][py, px]),
                "in_g4_m2f_of_guard": bool(g_m2f_of["combined_guard"][py, px]),
            }
            for vn, cm in eval_caps_map.items():
                rec[f"{vn}_perm"] = _cap_name(int(cm[py, px]))
            indep_meta_rows.append(rec)
            # Also log Experiment C point attributes for independent audit points!
            attrs = _extract_point_conflict_attrs(
                px, py, h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], of_agg,
                x0_par["scored_rows_raw"], x0_par["scored_rows_cons"], s2_m_s4, caps_s4_raw_par, caps_s4_cons_par, cond,
            )
            exp_c_pt_attr_rows.append({"audit_set": "R11_3_1_indep_320pt", "sample_id": sid, "condition": cond, "point_index": pt["point_index"], "x": px, "y": py, "point_pixel_weight": pt["point_pixel_weight"], **attrs})

        # Record permissions & Exp C attributes on R11.1, R11.2, and R11.3 historical audit sets!
        for aset_name, src_pts, dst_list in [
            ("R11_1_480pt", r11_1_by_sid.get(sid, []), r11_1_perm_rows),
            ("R11_2_320pt", r11_2_by_sid.get(sid, []), r11_2_perm_rows),
            ("R11_3_480pt", r11_3_by_sid.get(sid, []), r11_3_perm_rows),
        ]:
            for pt in src_pts:
                px, py = int(pt["x"]), int(pt["y"])
                rec = {
                    "sample_id": sid, "condition": cond, "point_index": pt["point_index"],
                    "x": px, "y": py, "point_pixel_weight": pt["point_pixel_weight"],
                    "in_u_guard": bool(u_guard[py, px]),
                }
                for vn, cm in eval_caps_map.items():
                    rec[f"{vn}_perm"] = _cap_name(int(cm[py, px]))
                dst_list.append(rec)
                if not u_guard[py, px]:
                    attrs = _extract_point_conflict_attrs(
                        px, py, h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], of_agg,
                        x0_par["scored_rows_raw"], x0_par["scored_rows_cons"], s2_m_s4, caps_s4_raw_par, caps_s4_cons_par, cond,
                    )
                    exp_c_pt_attr_rows.append({"audit_set": aset_name, "sample_id": sid, "condition": cond, "point_index": pt["point_index"], "x": px, "y": py, "point_pixel_weight": pt["point_pixel_weight"], **attrs})

        # ------------------------------------------------------------------
        # VISUAL OVERLAYS FOR GALLERY & 40 BOARDS
        # ------------------------------------------------------------------
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=88)
        _save_jpg(sdir / "x0_instability.jpg", _render_instability_map(rgb_x, exp_a_caps["X0"], non_ui_guard), quality=86)
        _save_jpg(sdir / "x3_instability.jpg", _render_instability_map(rgb_x, exp_a_caps["X3"], non_ui_guard), quality=86)
        for vk, fn in [("G0", "g0_klr.jpg"), ("G1", "g1_klr.jpg"), ("G2", "g2_pre_klr.jpg"), ("G3", "g3_post_klr.jpg"), ("G5", "g5_pre_klr.jpg"), ("G6", "g6_post_klr.jpg")]:
            _save_jpg(sdir / fn, _render_klr_simple(rgb_x, g_res[vk]["caps"], u_guard), quality=86)
        g_m2f_only = g_m2f_of["combined_guard"] & (~g_of["combined_guard"])
        pre_vs_post = (g_res["G5"]["caps"] != g_res["G6"]["caps"]) & non_ui_guard
        _save_jpg(sdir / "guard_diff.jpg", _render_guard_diff(rgb_x, g_of["combined_guard"], g_m2f_only, pre_vs_post), quality=86)
        _save_jpg(sdir / "conflict_map.jpg", _render_conflict_map(rgb_x, s1_edit_m, of_agg, non_ui_guard), quality=86)

        # Native 1:1 3-panel highlight crop centered on max-interest point (instability or guard or conflict!)
        interest = (exp_a_caps["X0"][0] != exp_a_caps["X0"][1]) & non_ui_guard
        if not interest.any():
            interest = g_of["combined_guard"] & non_ui_guard
        if not interest.any():
            interest = pre_vs_post
        if interest.any():
            iy, ix = np.nonzero(interest)
            cy, cx = int(np.median(iy)), int(np.median(ix))
        else:
            cy, cx = h // 2, w // 2
        csz = 480
        y0 = max(0, min(h - csz, cy - csz // 2))
        x0 = max(0, min(w - csz, cx - csz // 2))
        c_orig = rgb_x[y0 : y0 + csz, x0 : x0 + csz]
        c_inst = _render_instability_map(rgb_x, exp_a_caps["X0"], non_ui_guard)[y0 : y0 + csz, x0 : x0 + csz]
        c_gdiff = _render_guard_diff(rgb_x, g_of["combined_guard"], g_m2f_only, pre_vs_post)[y0 : y0 + csz, x0 : x0 + csz]
        strip = Image.new("RGB", (csz * 3 + 8, csz + 24), (16, 20, 28))
        sd_dr = ImageDraw.Draw(strip)
        for j, (im_arr, lbl) in enumerate([
            (c_orig, "1:1 Original X"),
            (c_inst, "1:1 X0 (8-ctrl) 5-Seed Instability (Yel/Mag=Flip)"),
            (c_gdiff, "1:1 Guard (Cyn=OF, Yel=M2F-only, Mag=Pre!=Post)"),
        ]):
            ox = j * (csz + 4)
            sd_dr.text((ox + 6, 5), lbl, fill=(235, 242, 255))
            strip.paste(Image.fromarray(im_arr, mode="RGB"), (ox, 24))
        _save_jpg(sdir / "crop_1to1.jpg", np.asarray(strip, dtype=np.uint8), quality=92)

        if (s_idx + 1) % 2 == 0 or (s_idx + 1) == len(samples):
            print(
                f"[round11.3.1] {s_idx+1}/{len(samples)} ({sid}) done in {time.perf_counter()-t_slot0:.1f}s | "
                f"total SC fwds={scorer.forwards:,} (sc_s={scorer.seconds:.1f}s) | "
                f"X0_par_mism={x0_perm_mism} G4_dC={abs(cur_g4_cov-ref_g4_cov):.2e}",
                flush=True,
            )

    sc_wall_s = time.perf_counter() - t_sc0
    sc_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage2_StreetCLIP_P2_ExpA_ExpB",
        "streetclip_total_forwards": scorer.forwards,
        "streetclip_infer_s": round(scorer.seconds, 3),
        "stage_wall_s": round(sc_wall_s, 3),
        "peak_vram_gb": round(sc_peak_gb, 3),
        "exp_a_logical_fwds": tot_exp_a_logical_fwds,
        "exp_a_unique_new_fwds": tot_exp_a_unique_fwds,
        "exp_a_disk_cache_hits": tot_exp_a_cache_hits,
        "exp_b_extra_fwds": tot_exp_b_new_fwds,
    })

    if args.cache_only:
        print(
            f"[round11.3.1 cache_only] SHARD DONE ({len(samples)} slots) in {time.perf_counter()-t_wall0:.1f}s | "
            f"SC_fwds={scorer.forwards:,} (sc_s={scorer.seconds:.1f}s) | cache_hits={tot_exp_a_cache_hits:,}",
            flush=True,
        )
        return

    # Write all CSVs + reproducibility.json
    _write_csv(out_dir / "exp-a-stability-per-slot.csv", exp_a_slot_rows)
    _write_csv(out_dir / "exp-a-per-seed.csv", exp_a_seed_rows)
    _write_csv(out_dir / "exp-a-per-region-stability.csv", exp_a_region_rows)
    _write_csv(out_dir / "exp-a-control-diagnostics.csv", exp_a_ctrl_diag_rows)
    _write_csv(out_dir / "exp-b-guard-per-slot.csv", exp_b_slot_rows)
    _write_csv(out_dir / "exp-b-diagnostic-slots.csv", exp_b_diag_rows)
    _write_csv(out_dir / "exp-c-conflict-upper-bound.csv", exp_c_ub_rows)
    _write_csv(out_dir / "exp-c-point-attributes.csv", exp_c_pt_attr_rows)
    _write_csv(out_dir / "repro-parity-check.csv", repro_rows)
    _write_csv(out_dir / "independent-audit-points-meta.csv", indep_meta_rows)
    _write_csv(out_dir / "r11-1-480pt-perms.csv", r11_1_perm_rows)
    _write_csv(out_dir / "r11-2-320pt-perms.csv", r11_2_perm_rows)
    _write_csv(out_dir / "r11-3-480pt-perms.csv", r11_3_perm_rows)

    repro = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "algorithm_version": R11_3_1_ALGORITHM_VERSION,
        "run_mode": "smoke_4slots" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "host": os.uname().nodename if hasattr(os, "uname") else "windows",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "fresh_p2_cos_max_diff": fresh_cos_max_diff,
        "h0_full_map_exact_count": sum(1 for r in repro_rows if r["h0_full_map_array_equal"]),
        "x0_r11_3_total_perm_mismatches": sum(int(r["x0_r11_3_perm_b3_mismatches"]) for r in repro_rows),
        "x0_r11_3_max_abs_du": max((float(r["x0_r11_3_max_abs_du_b3"]) for r in repro_rows), default=0.0),
        "x0_s4cons_max_dC": max((float(r["x0_s4cons_abs_delta_C_post"]) for r in repro_rows), default=0.0),
        "g4_r11_3_max_dC": max((float(r["g4_r11_3_abs_delta_C_post"]) for r in repro_rows), default=0.0),
        "compute_log": compute_log,
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    print(
        f"[round11.3.1 run_gpu] DONE {len(samples)} slots in {repro['total_wall_seconds']:.2f}s | "
        f"H0_exact={repro['h0_full_map_exact_count']}/{len(samples)} | "
        f"X0_mism={repro['x0_r11_3_total_perm_mismatches']} (max_du={repro['x0_r11_3_max_abs_du']:.2e}) | "
        f"G4_max_dC={repro['g4_r11_3_max_dC']:.2e} | SC_fwds={scorer.forwards:,}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU — Stats, 4 Safety Audits, Exp C Attribution)
# ---------------------------------------------------------------------------


def _source_summary_with_ci(values: list[float], *, n_boot: int = 10000, seed: int = 42) -> dict[str, float]:
    st = source_level_summary(values)
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {**st, "ci95_low": float("nan"), "ci95_high": float("nan")}
    if n == 1:
        v = float(arr[0])
        return {**st, "ci95_low": v, "ci95_high": v}
    rng = np.random.default_rng(int(seed))
    b_idx = rng.integers(0, n, size=(int(n_boot), n))
    b_means = arr[b_idx].mean(axis=1)
    return {
        **st,
        "ci95_low": float(np.quantile(b_means, 0.025)),
        "ci95_high": float(np.quantile(b_means, 0.975)),
    }


def finalize(args: argparse.Namespace) -> None:
    r_cfg = load_round11_3_1_config(args.r11_3_1_config)
    rep_dir = args.report_dir
    n_boot = int(r_cfg["statistics"]["n_bootstrap"])
    n_perm = int(r_cfg["statistics"]["n_permutations"])
    stat_seed = int(r_cfg["statistics"]["seed"])

    exp_a_slots = _read_csv(rep_dir / "exp-a-stability-per-slot.csv")
    exp_b_slots = _read_csv(rep_dir / "exp-b-guard-per-slot.csv")
    indep_meta = _read_csv(rep_dir / "independent-audit-points-meta.csv")
    indep_ann_rows = _read_csv(rep_dir / "independent-audit-annotations.csv")
    r11_1_perms = _read_csv(rep_dir / "r11-1-480pt-perms.csv")
    r11_2_perms = _read_csv(rep_dir / "r11-2-320pt-perms.csv")
    r11_3_perms = _read_csv(rep_dir / "r11-3-480pt-perms.csv")
    r11_1_ann = _read_csv(args.r11_1_ann_csv)
    r11_2_ann = _read_csv(args.r11_2_ann_csv)
    r11_3_ann = _read_csv(args.r11_3_ann_csv)
    exp_c_attrs = _read_csv(rep_dir / "exp-c-point-attributes.csv")

    all_sids = sorted({r["sample_id"] for r in exp_a_slots})
    scopes: dict[str, set[str]] = {"All": set(all_sids)}
    for c in ("A", "B", "C", "D"):
        scopes[c] = {r["sample_id"] for r in exp_a_slots if r["condition"] == c}
    for g in ("Tail", "Medium"):
        scopes[g] = {r["sample_id"] for r in exp_a_slots if r["group"] == g}

    # 1. Summary Metrics for Exp A (X0..X3) and Exp B (G0..G6)
    summary_rows: list[dict[str, Any]] = []
    ea_metrics = [
        "C_post_mean", "C_post_sd", "C_post_range", "L_mean", "R_mean",
        "pixel_disagree_mean", "pixel_disagree_kl", "pixel_disagree_kr", "pixel_disagree_lr",
        "region_any_flip_rate", "region_pairwise_flip_rate", "u_sd_median",
        "mean_actual_controls", "shortfall_frac", "ctrl_pairwise_iou_mean",
    ]
    eb_metrics = [
        "C_post_B3_frac", "L_frac", "R_frac", "delta_C_vs_G0_frac",
        "K_to_LR_vs_G0_frac", "LR_to_K_vs_G0_frac", "M_guard_total_frac", "photometric_guard_px",
    ]
    ea_by_v = defaultdict(list)
    for r in exp_a_slots: ea_by_v[r["variant"]].append(r)
    eb_by_v = defaultdict(list)
    for r in exp_b_slots: eb_by_v[r["variant"]].append(r)

    for sc_name, sid_set in scopes.items():
        for vk in ("X0", "X1", "X2", "X3"):
            sub = [r for r in ea_by_v[vk] if r["sample_id"] in sid_set]
            for m in ea_metrics:
                vals = [_flt(r[m]) for r in sub if math.isfinite(_flt(r[m]))]
                if not vals: continue
                st = _source_summary_with_ci(vals, n_boot=n_boot, seed=stat_seed)
                summary_rows.append({"experiment": "ExpA", "scope": sc_name, "variant": vk, "metric": m, **st})
        for vk in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"):
            sub = [r for r in eb_by_v[vk] if r["sample_id"] in sid_set]
            for m in eb_metrics:
                vals = [_flt(r[m]) for r in sub if math.isfinite(_flt(r[m]))]
                if not vals: continue
                st = _source_summary_with_ci(vals, n_boot=n_boot, seed=stat_seed)
                summary_rows.append({"experiment": "ExpB", "scope": sc_name, "variant": vk, "metric": m, **st})
    _write_csv(rep_dir / "summary-metrics.csv", summary_rows)

    # 2. Paired Comparisons with Holm-Bonferroni per Hypothesis Family (source-level ONLY!)
    ea_idx = {(r["sample_id"], r["variant"]): r for r in exp_a_slots}
    eb_idx = {(r["sample_id"], r["variant"]): r for r in exp_b_slots}
    paired_rows: list[dict[str, Any]] = []
    fams = r_cfg["statistics"]["hypothesis_families"]

    for sc_name in ("All", "A", "B", "C", "D"):
        sid_list = sorted(scopes[sc_name])
        # Exp A family
        for m in ("pixel_disagree_mean", "region_any_flip_rate", "region_pairwise_flip_rate", "C_post_sd", "C_post_range", "u_sd_median", "C_post_mean"):
            fam_recs = []
            for va, vb in fams["exp_a_stability"]:
                xs, ys = [], []
                for sid in sid_list:
                    xa, xb = _flt(ea_idx[(sid, va)][m]), _flt(ea_idx[(sid, vb)][m])
                    if math.isfinite(xa) and math.isfinite(xb):
                        xs.append(xa); ys.append(xb)
                if not xs: continue
                pc = paired_source_comparison(xs, ys, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
                fam_recs.append({"scope": sc_name, "family": "exp_a_stability", "comparison": f"{va} - {vb}", "metric": m, **pc})
            p_adj = holm_bonferroni([r["p_perm"] for r in fam_recs])
            for r, ph in zip(fam_recs, p_adj, strict=True):
                r["p_perm_holm"] = ph
                paired_rows.append(r)

        # Exp B families
        for fam_name in ("exp_b_tau_guard", "exp_b_pre_guard", "exp_b_post_guard", "exp_b_guard_position", "exp_b_m2f_removal"):
            for m in ("C_post_B3_frac", "L_frac", "R_frac", "M_guard_total_frac"):
                fam_recs = []
                for va, vb in fams[fam_name]:
                    xs = [_flt(eb_idx[(sid, va)][m]) for sid in sid_list]
                    ys = [_flt(eb_idx[(sid, vb)][m]) for sid in sid_list]
                    pc = paired_source_comparison(xs, ys, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
                    fam_recs.append({"scope": sc_name, "family": fam_name, "comparison": f"{va} - {vb}", "metric": m, **pc})
                p_adj = holm_bonferroni([r["p_perm"] for r in fam_recs])
                for r, ph in zip(fam_recs, p_adj, strict=True):
                    r["p_perm_holm"] = ph
                    paired_rows.append(r)
    _write_csv(rep_dir / "paired-comparisons.csv", paired_rows)

    # 3. Safety Audits across ALL 4 Audit Sets (strictly separated!)
    fine_to_e3 = r_cfg["independent_blinded_audit"]["fine_to_e3_map"]
    nav_mark_cats = set(r_cfg["independent_blinded_audit"]["nav_marking_paint_categories"])
    indep_ann_map = {(r["sample_id"], int(r["point_index"])): r for r in indep_ann_rows}
    r11_1_map = {(r["sample_id"], int(r["point_index"])): r["category"] for r in r11_1_ann}
    r11_2_map = {(r["sample_id"], int(r["point_index"])): r["category"] for r in r11_2_ann}
    r11_3_map = {(r["sample_id"], int(r["point_index"])): r["category"] for r in r11_3_ann}
    r11_1_ann_dict = {k: {"category": v} for k, v in r11_1_map.items()}
    r11_2_ann_dict = {k: {"category": v} for k, v in r11_2_map.items()}
    r11_3_ann_dict = {k: {"category": v} for k, v in r11_3_map.items()}

    all_vcols = ["S0", "G0", "G1", "G2", "G3", "G4", "G5", "G6"] + [f"{xk}_s{s}" for xk in ("X0", "X1", "X2", "X3") for s in range(5)]

    # 3a. Independent 320-pt Guard & Conflict Audit
    indep_sa_rows = []
    for vn in all_vcols:
        gm = compute_independent_guard_metrics(indep_meta, indep_ann_map, f"{vn}_perm", fine_to_e3, nav_mark_cats)
        indep_sa_rows.append({"benchmark": "R11.3.1_independent_320pt", "scope": "All", "variant": vn, "annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth", **gm})
    _write_csv(rep_dir / "safety-audit-r11-3-1-independent-320pt.csv", indep_sa_rows)

    # 3b. Historical 3 Audit Sets (R11.1 480pt, R11.2 320pt, R11.3 480pt — strictly separate!)
    for bname, p_rows, a_dict, out_fn in [
        ("R11.1_480pt", r11_1_perms, r11_1_ann_dict, "safety-audit-r11-1-480pt.csv"),
        ("R11.2_320pt", r11_2_perms, r11_2_ann_dict, "safety-audit-r11-2-320pt.csv"),
        ("R11.3_480pt", r11_3_perms, r11_3_ann_dict, "safety-audit-r11-3-480pt.csv"),
    ]:
        sa_out = []
        valid_p_rows = [m for m in p_rows if (m["sample_id"], int(m["point_index"])) in a_dict]
        for vn in all_vcols:
            ht = compute_ht_leak_metrics(valid_p_rows, a_dict, f"{vn}_perm", "S0_perm")
            sa_out.append({"benchmark": bname, "scope": "All", "variant": vn, "annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth", **ht})
        _write_csv(rep_dir / out_fn, sa_out)

    # 4. Experiment C — Semantic Conflict Causal Attribution (7 categories + SAM4UDASS upper bound)
    cause_rows: list[dict[str, Any]] = []
    summary_by_set_cause: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(lambda: {"n_pts": 0, "w_px": 0.0, "n_sam_p50": 0, "w_sam_p50": 0.0, "n_sam_p70": 0, "w_sam_p70": 0.0})
    for row in exp_c_attrs:
        aset = row["audit_set"]
        sid = row["sample_id"]
        pidx = int(row["point_index"])
        if aset == "R11_3_1_indep_320pt":
            ann = indep_ann_map.get((sid, pidx))
            if ann is None: continue
            e3_cat = fine_to_e3[ann["fine_category"]]
        elif aset == "R11_3_480pt":
            e3_cat = r11_3_map.get((sid, pidx), "")
        elif aset == "R11_2_320pt":
            e3_cat = r11_2_map.get((sid, pidx), "")
        else:
            e3_cat = r11_1_map.get((sid, pidx), "")
        if not e3_cat:
            continue

        # Only audit sensitive leaks in S4_raw/S4_cons OR direct S1 vs OF conflict points!
        is_sens = e3_cat in SENSITIVE_AUDIT_CATS
        is_leaked_raw = is_sens and row["s4_raw_perm"] in ("light_only", "inpaint")
        is_leaked_cons = is_sens and row["s4_cons_perm"] in ("light_only", "inpaint")
        is_s1_of_conflict = (row["s1_label"] in EDITABLE and row["of_bucket"] == "protected") or (row["in_s1_prot"] == "True" and row["of_bucket"] in EDITABLE)
        if not (is_leaked_raw or is_leaked_cons or is_s1_of_conflict):
            continue

        u_val = None if row["s4_u_b3"] == "" else float(row["s4_u_b3"])
        cl = classify_semantic_conflict_point(
            s1_label=row["s1_label"], s1_tier=row["s1_tier"], in_s1_prot=(row["in_s1_prot"] == "True"),
            of_bucket=row["of_bucket"], of_conf=float(row["of_conf"]),
            s4_raw_perm=row["s4_raw_perm"], s4_cons_perm=row["s4_cons_perm"],
            region_too_small=(row["s4_too_small"] == "True"), u_b3=u_val, true_e3_cat=e3_cat, tau_guard=0.70,
        )
        wt = float(row["point_pixel_weight"])
        cause_rows.append({
            "audit_set": aset, "sample_id": sid, "condition": row["condition"], "point_index": pidx,
            "true_e3_cat": e3_cat, "is_leaked_s4_raw": is_leaked_raw, "is_leaked_s4_cons": is_leaked_cons,
            "is_s1_of_conflict": is_s1_of_conflict, "point_pixel_weight": wt,
            "s1_label": row["s1_label"], "of_bucket": row["of_bucket"], "of_conf": row["of_conf"],
            "s4_raw_perm": row["s4_raw_perm"], "s4_cons_perm": row["s4_cons_perm"],
            **cl,
        })
        if is_leaked_cons:
            key = (aset, cl["cause_category"], cl["observability"])
            acc = summary_by_set_cause[key]
            acc["n_pts"] += 1
            acc["w_px"] += wt
            if cl["sam4udass_fixable_p50"]:
                acc["n_sam_p50"] += 1
                acc["w_sam_p50"] += wt
            if cl["sam4udass_fixable_p70"]:
                acc["n_sam_p70"] += 1
                acc["w_sam_p70"] += wt

    _write_csv(rep_dir / "exp-c-point-causes.csv", cause_rows)
    c_sum_rows = [
        {"audit_set": k[0], "cause_category": k[1], "observability": k[2], **v}
        for k, v in sorted(summary_by_set_cause.items())
    ]
    _write_csv(rep_dir / "exp-c-semantic-conflict-summary.csv", c_sum_rows)
    print(f"[round11.3.1 finalize] Wrote summary-metrics, paired-comparisons, 4 safety-audit CSVs, and Exp C conflict attribution ({len(cause_rows)} conflict/leak rows)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.3.1 Runner & Finalizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("run_gpu")
    p_gpu.add_argument("--config", type=Path, required=True)
    p_gpu.add_argument("--r11-3-1-config", type=Path, required=True)
    p_gpu.add_argument("--stage0", type=Path, required=True)
    p_gpu.add_argument("--dataset", type=Path, required=True)
    p_gpu.add_argument("--shared-manifest", type=Path, required=True)
    p_gpu.add_argument("--shared-sha256", type=str, required=True)
    p_gpu.add_argument("--model-lock", type=Path, required=True)
    p_gpu.add_argument("--model-index", type=Path, required=True)
    p_gpu.add_argument("--dense-models-dir", type=Path, required=True)
    p_gpu.add_argument("--sample", type=Path, required=True)
    p_gpu.add_argument("--r11-1-e3-ann-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-2-blind-meta-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-blind-meta-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-per-region-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-abl-a-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-abl-e-csv", type=Path, required=True)
    p_gpu.add_argument("--cache-dir", type=Path, required=True)
    p_gpu.add_argument("--out", type=Path, required=True)
    p_gpu.add_argument("--smoke", action="store_true")
    p_gpu.add_argument("--slot-shard", type=str, default="")
    p_gpu.add_argument("--cache-only", action="store_true")

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--r11-3-1-config", type=Path, required=True)
    p_fin.add_argument("--report-dir", type=Path, required=True)
    p_fin.add_argument("--r11-1-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-2-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-3-ann-csv", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "run_gpu":
        run_gpu(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
