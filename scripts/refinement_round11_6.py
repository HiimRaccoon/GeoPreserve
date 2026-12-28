"""Experimental Phase 5 Round 11.6 Runner & Finalizer:
Road Marking Refinement & Fragmentation Reduction (M0-M6 + M0-D, M2-S, M0-U).

Features:
  - Exp A: Forensic replay of isolated GroundingDINO+SAM2 marking prompts (cached per slot) +
           exact historical runs/baseline r**** raw masks (prior_segment_sha256 verified) +
           Exp A5 deterministic synthetic controlled test suite.
  - Exp B: Exact baseline M0 == Round 11.5 F0 bit-exact parity (40/40) + independent provenance +
           exact Round 11.5 attribution correction (MARKING_CANDIDATES & circular disk vs diamond).
  - Exp C-H: M1..M6 + M0-D, M2-S, M0-U with authentic downstream Stage 2 recomputation
             (exact mask_sha256 XAI cache invalidation -> fresh StreetCLIP P2 32-ctrl CRN scoring!).
  - Parameter sensitivity (OFAT on 12-source calibration subset).
  - Stratified >=840-pt blinded audit + 20% double-annotation + 120-component audit export & finalize.
  - ZERO SD1.5 / ControlNet diffusion inference; ZERO new model checkpoints!
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from geocera.evidence.regions import ROADS, SKY, scoring_regions
from geocera.evidence.scoring import blurred_reference
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.generation.runner import LockedSources
from geocera.models.segmentation import (
    Detection,
    MARKING_CANDIDATES,
    Segmenter,
    box_mask,
    filter_road_marking,
)
from geocera.models.shared_runtime import LockedModels
from geocera.shared import blob_for, decode_depth, decode_masks, read_blob

from geocera.experimental.round11_0 import holm_bonferroni, source_level_summary
from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    apply_h1_compound_correction,
    build_ui_guard,
    mask_sha256,
    paired_source_comparison,
)
from geocera.experimental.round11_3 import (
    build_road_paint_nav_guard,
    fuse_stage1_with_dense_decoupled,
)
from geocera.experimental.round11_3_1 import (
    apply_post_xai_guard,
    build_road_sidewalk_union,
    derive_s4_cons_for_prefix,
    permission_map_sha256,
    sample_nested_control_offsets,
)
from geocera.experimental.round11_6 import (
    R11_6_ALGORITHM_VERSION,
    R11_6_VARIANTS,
    build_independent_provenance,
    circular_dilate,
    classify_core_overlap_gate,
    compute_cohens_kappa,
    compute_exact_audit_metrics,
    compute_road_fragmentation_metrics,
    compute_source_calib_eval_split,
    core_t1_radius,
    is_marking_candidate_row,
    load_round11_6_config,
    rebuild_stage1_for_variant,
    run_all_marking_variants_on_slot,
    run_synthetic_controlled_suite,
    sample_r11_6_blinded_audit_points,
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
from refinement_round11_3_1 import _render_klr_simple, _score_pending_tasks_streamed


# ---------------------------------------------------------------------------
# Forensic Replay: Raw Pre-Filter SAM2 Marking Masks (runs/baseline + isolated prompts)
# ---------------------------------------------------------------------------


def _load_baseline_manifest_segment_map(shared_root: Path) -> dict[str, dict[str, Any]]:
    mpath = shared_root / "runs" / "baseline" / "shared-manifest.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not mpath.is_file():
        return out
    for line in mpath.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "segment" and "image_id" in row:
            out[str(row["image_id"])] = row
    return out


def _replay_raw_marking_prompts_all(
    samples: list[dict[str, Any]],
    src_bundle: dict[str, dict[str, Any]],
    r42_config: Any,
    model_index: Path,
    model_lock: Path,
    shared_root: Path,
    cache_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Recover authentic raw pre-filter SAM2 masks for EVERY T1 marking candidate across 40 slots.

    - For `r****` candidates: read EXACT raw pre-filter masks directly from `runs/baseline`
      (verified against `seg_meta["prior_segment_sha256"]`!).
    - For `m****` candidates: run ONLY core `Segmenter.detect(rgb, marking_prompts)` + `segment_boxes`
      using locked GroundingDINO + SAM2 (cached per slot to `cache/raw_markings/{sid}.npz`).
    """
    import torch

    raw_dir = cache_dir / "raw_markings"
    raw_dir.mkdir(parents=True, exist_ok=True)
    baseline_seg_map = _load_baseline_manifest_segment_map(shared_root)

    out: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for s in samples:
        sid = str(s["sample_id"])
        p = raw_dir / f"{sid}.npz"
        if p.is_file():
            with np.load(p, allow_pickle=False) as zp:
                meta = json.loads(zp["meta"].tobytes().decode("utf-8"))
                masks = zp["masks"].astype(bool)
            out[sid] = {"meta": meta, "masks": masks}
        else:
            pending.append(sid)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if pending:
        models = LockedModels(r42_config, model_index, model_lock, ("grounding_dino", "sam2"))
        seg_cfg = r42_config.scientific["segmentation"]
        segmenter = Segmenter(models, seg_cfg)
        m_prompts = [("T1", label + ".") for label in seg_cfg["marking_prompts"]]

        for sid in pending:
            b = src_bundle[sid]
            src_id = b["src_id"]
            rgb_x = b["rgb_x"]
            h, w = rgb_x.shape[:2]

            # 1. Exact raw r**** masks from runs/baseline
            prior_sha = str(b["seg_meta"].get("prior_segment_sha256", ""))
            prior_by_rid: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
            prior_verified = False
            if src_id in baseline_seg_map:
                b_sha, b_meta, b_arr = blob_for(shared_root, baseline_seg_map[src_id])
                prior_verified = (b_sha == prior_sha) if prior_sha else True
                b_masks, _ = decode_masks(b_meta, b_arr)
                for rr, mm in zip(b_meta["regions"], b_masks, strict=True):
                    prior_by_rid[str(rr["region_id"])] = (rr, mm)

            # 2. Replay isolated marking_prompts via exact core Segmenter
            with torch.inference_mode():
                dets = segmenter.detect(rgb_x, m_prompts)
                m_masks = segmenter.segment_boxes(rgb_x, dets)

            # Pack all raw candidates (both r**** marking cands from baseline + m**** replayed)
            cands_meta: list[dict[str, Any]] = []
            cands_masks: list[np.ndarray] = []

            for rid, (rr, mm) in sorted(prior_by_rid.items()):
                if is_marking_candidate_row(rr):
                    cands_meta.append({
                        "region_id": rid, "origin": "baseline_prior_exact",
                        "tier": "T1", "semantic_label": str(rr["semantic_label"]),
                        "box_xyxy": list(rr["box_xyxy"]), "detector_score": float(rr["detector_score"]),
                        "raw_empty": bool(not mm.any()), "raw_pixels": int(mm.sum()),
                    })
                    cands_masks.append(mm if mm.any() else box_mask(rr["box_xyxy"], (h, w)))

            for i_m, (det, mm) in enumerate(zip(dets, m_masks, strict=True)):
                rid = f"m{i_m:04d}"
                cands_meta.append({
                    "region_id": rid, "origin": "replayed_marking_prompts",
                    "tier": det.tier, "semantic_label": det.label,
                    "box_xyxy": list(det.box), "detector_score": float(det.score),
                    "raw_empty": bool(not mm.any()), "raw_pixels": int(mm.sum()),
                })
                cands_masks.append(mm if mm.any() else box_mask(det.box, (h, w)))

            meta_rec = {
                "sample_id": sid, "source_id": src_id, "prior_verified": prior_verified,
                "candidates": cands_meta,
            }
            stacked = np.stack(cands_masks, axis=0) if cands_masks else np.empty((0, h, w), dtype=bool)
            p = raw_dir / f"{sid}.npz"
            tmp = p.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp,
                meta=np.frombuffer(json.dumps(meta_rec).encode("utf-8"), dtype=np.uint8),
                masks=stacked.astype(np.uint8),
            )
            os.replace(tmp, p)
            out[sid] = {"meta": meta_rec, "masks": stacked}

        del segmenter, models
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    stat = {
        "stage": "ExpA_RawMarkingReplay_GDINO_SAM2",
        "inferences": len(pending), "cache_hits": len(samples) - len(pending),
        "wall_s": round(wall, 3), "peak_vram_gb": round(vram, 3),
    }
    print(f"[round11.6 Exp A] Raw marking replay: {len(pending)} new, {len(samples)-len(pending)} hits in {wall:.1f}s (VRAM {vram:.2f}GB)", flush=True)
    return out, stat


# ---------------------------------------------------------------------------
# Visualization & Blinded Contact Sheet Helpers
# ---------------------------------------------------------------------------


def _save_mask_png(mask: np.ndarray, path: Path) -> None:
    """Lossless 1-bit/L PNG for exact discrete mask preservation."""
    Image.fromarray((np.asarray(mask, dtype=bool).astype(np.uint8) * 255), mode="L").save(path, optimize=True)


def _save_rgba_overlay(mask: np.ndarray, rgb_color: tuple[int, int, int], alpha: int, path: Path) -> None:
    """Compact lossless RGBA PNG overlay for interactive gallery live toggles."""
    m = np.asarray(mask, dtype=bool)
    rgba = np.zeros((*m.shape, 4), dtype=np.uint8)
    rgba[m, 0] = rgb_color[0]
    rgba[m, 1] = rgb_color[1]
    rgba[m, 2] = rgb_color[2]
    rgba[m, 3] = alpha
    Image.fromarray(rgba, mode="RGBA").save(path, optimize=True)


def _render_blind_audit_sheets(
    sid: str,
    rgb_x: np.ndarray,
    points: list[dict[str, Any]],
    out_dir: Path,
    crop_sz: int = 160,
    ctx_sz: int = 360,
) -> list[str]:
    """Render strictly blinded 1:1 native + wider context sheets (<=12 pts/page, zero predictions shown!)."""
    h, w = rgb_x.shape[:2]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    per_page = 12
    n_pages = max(1, math.ceil(len(points) / per_page))

    for pg in range(n_pages):
        chunk = points[pg * per_page : (pg + 1) * per_page]
        if not chunk:
            continue
        # Top overview (1200 x 518) with yellow numbered rings only
        ov_w = 1200
        ov_h = int(round(h * ov_w / float(w)))
        ov = Image.fromarray(rgb_x).resize((ov_w, ov_h), Image.Resampling.LANCZOS)
        dro = ImageDraw.Draw(ov)
        sx, sy = ov_w / float(w), ov_h / float(h)
        for pt in chunk:
            px, py = int(pt["x"]), int(pt["y"])
            cx, cy = px * sx, py * sy
            dro.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=(255, 230, 0), width=2)
            dro.rectangle([cx + 8, cy - 8, cx + 32, cy + 6], fill=(15, 18, 25))
            dro.text((cx + 10, cy - 7), f"{pt['point_index']}", fill=(255, 240, 120))

        # Grid of crops: 4 cols x 3 rows; each cell shows [1:1 native 150x150 | context 150x150] = 300x170
        cols = 4
        rows = math.ceil(len(chunk) / cols)
        cw, ch = 300, 174
        hdr_h = 26
        canvas = Image.new("RGB", (max(ov_w, cols * cw), hdr_h + ov_h + rows * ch), (18, 22, 30))
        drc = ImageDraw.Draw(canvas)
        drc.text((10, 6), f"BLINDED Round 11.6 Audit | {sid} (Page {pg+1}/{n_pages}) | Left=1:1 Native {crop_sz}px | Right=Context {ctx_sz}px | Variants/Strata HIDDEN", fill=(235, 240, 248))
        canvas.paste(ov, (0, hdr_h))

        def _crop_centered(px_c: int, py_c: int, sz: int, out_sz: int) -> Image.Image:
            half = sz // 2
            pad = np.full((sz, sz, 3), 24, dtype=np.uint8)
            x0, y0 = px_c - half, py_c - half
            x1, y1 = x0 + sz, y0 + sz
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x1), min(h, y1)
            if sx1 > sx0 and sy1 > sy0:
                pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb_x[sy0:sy1, sx0:sx1]
            im_c = Image.fromarray(pad)
            if out_sz != sz:
                im_c = im_c.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im_c)
            mid = out_sz // 2
            dr.line([(mid - 14, mid), (mid - 4, mid)], fill=(255, 230, 0), width=2)
            dr.line([(mid + 4, mid), (mid + 14, mid)], fill=(255, 230, 0), width=2)
            dr.line([(mid, mid - 14), (mid, mid - 4)], fill=(255, 230, 0), width=2)
            dr.line([(mid, mid + 4), (mid, mid + 14)], fill=(255, 230, 0), width=2)
            dr.ellipse([mid - 3, mid - 3, mid + 3, mid + 3], outline=(255, 40, 40), width=1)
            return im_c

        for i_pt, pt in enumerate(chunk):
            r_i, c_i = i_pt // cols, i_pt % cols
            bx, by = c_i * cw, hdr_h + ov_h + r_i * ch
            px, py = int(pt["x"]), int(pt["y"])
            c_nat = _crop_centered(px, py, crop_sz, 148)
            c_ctx = _crop_centered(px, py, ctx_sz, 148)
            drc.rectangle([bx, by, bx + cw - 2, by + ch - 2], outline=(55, 65, 80), width=1)
            drc.text((bx + 4, by + 3), f"#{pt['point_index']} ({px},{py}) RGB={tuple(int(v) for v in rgb_x[py, px])}", fill=(255, 240, 120))
            canvas.paste(c_nat, (bx + 2, by + 22))
            canvas.paste(c_ctx, (bx + 150, by + 22))

        fname = f"{sid}_blind_p{pg+1}.jpg"
        canvas.save(out_dir / fname, quality=90)
        saved.append(fname)
    return saved


def _render_component_audit_sheets(
    comp_items: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    out_dir: Path,
) -> list[str]:
    """Render strictly blinded component-level contact sheets (outline ONLY, zero variant/decision leaks!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    per_page = 16
    n_pages = max(1, math.ceil(len(comp_items) / per_page))
    for pg in range(n_pages):
        chunk = comp_items[pg * per_page : (pg + 1) * per_page]
        if not chunk:
            continue
        cols = 4
        rows = math.ceil(len(chunk) / cols)
        cw, ch = 310, 178
        canvas = Image.new("RGB", (cols * cw, 28 + rows * ch), (18, 22, 30))
        drc = ImageDraw.Draw(canvas)
        drc.text((10, 6), f"BLINDED Component-Level Audit (Page {pg+1}/{n_pages}) | Left=Original RGB | Right=Yellow Contour ONLY (Variant/Label HIDDEN)", fill=(235, 240, 248))
        for i_c, item in enumerate(chunk):
            sid = item["sample_id"]
            rgb = rgb_by_sid[sid]
            rx0, ry0, rx1, ry1 = item["crop_box_xyxy"]
            crop_orig = rgb[ry0:ry1, rx0:rx1].copy()
            crop_ov = crop_orig.copy()
            cm_crop = item["mask_crop"]
            # Contour only so original interior texture stays 100% visible!
            from scipy import ndimage as _ndi
            bnd = _ndi.binary_dilation(cm_crop, iterations=1) & (~cm_crop)
            crop_ov[bnd] = [255, 230, 0]

            im_l = Image.fromarray(crop_orig).resize((150, 150), Image.Resampling.LANCZOS)
            im_r = Image.fromarray(crop_ov).resize((150, 150), Image.Resampling.LANCZOS)
            r_i, c_i = i_c // cols, i_c % cols
            bx, by = c_i * cw, 28 + r_i * ch
            drc.rectangle([bx, by, bx + cw - 2, by + ch - 2], outline=(55, 65, 80), width=1)
            drc.text((bx + 4, by + 3), f"{item['blind_comp_id']} | {sid} | area={item['area_px']}px", fill=(255, 240, 120))
            canvas.paste(im_l, (bx + 3, by + 22))
            canvas.paste(im_r, (bx + 156, by + 22))
        fname = f"comp_blind_p{pg+1:02d}.jpg"
        canvas.save(out_dir / fname, quality=90)
        saved.append(fname)
    return saved


# ---------------------------------------------------------------------------
# Main UIT Execution (`run_gpu`)
# ---------------------------------------------------------------------------


def cmd_run_gpu(args: argparse.Namespace) -> None:
    import torch

    t_wall0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    r42_cfg = load_config(args.r42_config)
    r42_science = r42_cfg.scientific
    r114_cfg = json.loads(args.r11_4_config.read_text(encoding="utf-8"))
    r_cfg = load_round11_6_config(args.r11_6_config)
    ev_cfg = r42_science["evidence"]
    root_seed = int(r42_science["root_seed"])

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    labels_sorted = sorted(data.inputs.labels, key=lambda r: int(r["class_id"]))
    country_labels = [str(row["prompt_country"]) for row in labels_sorted]

    samples_all = [json.loads(ln) for ln in args.sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    samples_all.sort(key=lambda r: str(r["sample_id"]))
    calib_eval_map = compute_source_calib_eval_split(samples_all, r_cfg)

    if args.smoke:
        smoke_ids = set(r_cfg["dataset_scope"]["smoke_slots"])
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.6] SMOKE MODE on {len(samples)} slots: {sorted(smoke_ids)}", flush=True)
    elif args.slot_shard:
        sh_i, sh_n = [int(x) for x in str(args.slot_shard).split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
        print(f"[round11.6] SHARD {sh_i}/{sh_n} ({len(samples)} slots, cache_only={args.cache_only})", flush=True)
    else:
        samples = samples_all
        print(f"[round11.6] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load Round 11.5 F0 caps_sha256 for mandatory 40/40 M0 parity check!
    r115_f0_hash: dict[str, str] = {}
    if args.r11_5_metrics_csv.is_file():
        for r in _read_csv(args.r11_5_metrics_csv):
            if r["variant"] == "F0":
                r115_f0_hash[r["sample_id"]] = str(r["caps_sha256"])

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    audit_dir = out_dir / "audit"
    synth_dir = out_dir / "synthetic"
    for d in (viz_dir, audit_dir, synth_dir):
        d.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    s2_cache = cache_dir / "stage2_cosines_r11_6"
    for d in (cache_dir, s2_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Preload locked Stage 0-2 sources + Depth Anything V2 cache (100% read-only!)
    rgb_by_sid: dict[str, np.ndarray] = {}
    src_bundle: dict[str, dict[str, Any]] = {}
    locked_slot_rows: list[dict[str, Any]] = []
    for srow in samples:
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        rgb_x, s2_rows, s2_masks, prot_union, ui_u0 = data.source(src_id)
        seg_sha, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])
        score_sha, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        depth_sha, depth_meta, depth_arrs = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(depth_arrs)

        src_inv = data.inputs.train[src_id]
        h, w = rgb_x.shape[:2]
        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "srow": srow, "src_id": src_id, "cond": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "class_id": int(score_meta["class_id"]), "split_role": calib_eval_map[sid],
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "ui_u0": ui_u0, "prot_union_h0": prot_union, "prot_seg_h0": prot_seg,
            "s1_rows": s1_rows, "s1_masks": s1_masks, "seg_meta": seg_meta, "seg_sha": seg_sha,
            "score_sha": score_sha, "depth_sha": depth_sha, "depth_raw": depth_raw,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
        }
        locked_slot_rows.append({
            "sample_id": sid, "source_id": src_id, "condition": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "split_role": calib_eval_map[sid], "width": w, "height": h,
            "source_file_sha256": str(src_inv["file_checksum"]),
            "source_pixel_sha256": str(src_inv["pixel_hash"]),
            "stage1_segment_sha256": seg_sha,
            "prior_segment_sha256": str(seg_meta.get("prior_segment_sha256", "")),
            "stage2_score_sha256": score_sha,
            "depth_sha256": depth_sha,
            "n_s1_regions": len(s1_rows),
            "n_marking_review": len(seg_meta.get("marking_review", [])),
        })

    compute_log: list[dict[str, Any]] = []

    # 1. OneFormer Swin-L ADE20K (official 640x1484, cached!)
    tmap_ade = r114_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r114_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r114_cfg["dense_models"]["OF_ADE"]
    of_stat = _run_dense_prep_all_slots(
        of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]),
        tmap_ade, samples, rgb_by_sid, cache_dir, eps,
    )
    compute_log.append(of_stat)

    # 2. Exp A Forensic Raw Marking Replay (runs/baseline + isolated GDINO+SAM2 marking_prompts)
    raw_mark_by_sid, replay_stat = _replay_raw_marking_prompts_all(
        samples, src_bundle, r42_cfg, args.model_index, args.model_lock, data.shared_root, cache_dir,
    )
    compute_log.append(replay_stat)

    # 3+4+5. Streamed Per-Slot Pass (Exp A-H + Authentic Stage 2 XAI + Metrics + Audit + Viz)
    # Streaming one slot at a time keeps peak host RAM < 3 GB across all 40 slots x 10 variants!
    fusion_cfg = r114_cfg["dense_fusion"]
    g3_cfg = r114_cfg["post_xai_guard_g3"]
    s2_cfg = r114_cfg["stage2_xai"]
    crn_stream = str(s2_cfg["crn_seed_stream"])
    rep_seed = int(s2_cfg["replicate_seed"])

    cand_audit_rows: list[dict[str, Any]] = []
    gate_audit_rows: list[dict[str, Any]] = []
    dil_audit_rows: list[dict[str, Any]] = []
    attr_corr_rows: list[dict[str, Any]] = []
    prov_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    per_slot_rows: list[dict[str, Any]] = []
    frag_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []
    imm_rows: list[dict[str, Any]] = []
    s2_recomp_rows: list[dict[str, Any]] = []
    comp_metric_rows: list[dict[str, Any]] = []
    blind_pts_all: list[dict[str, Any]] = []
    comp_audit_pool: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scorer: BatchedP2StreetCLIP | None = None
    tot_s2_new = 0
    tot_s2_hit = 0
    r115_s2_cache = args.r11_5_s2_cache_dir if args.r11_5_s2_cache_dir else (cache_dir / "stage2_cosines")
    m0_parity_exact_cnt = 0
    cpu_wall = 0.0
    s2_wall = 0.0

    for slot_idx, srow in enumerate(samples, start=1):
        t_slot_cpu0 = time.perf_counter()
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x, cond, src_id, group, country = b["rgb_x"], b["cond"], b["src_id"], b["group"], b["country"]
        h, w = rgb_x.shape[:2]
        ui_info = build_ui_guard(b["ui_u0"], r114_cfg["e0_ui_guard"])
        u0, u_guard = ui_info["u0"], ui_info["u_guard"]
        non_ui = ~u_guard
        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")

        # Separate Stage 1 T2 road vs sidewalk (exact core filter_road_marking uses T2 road | sidewalk!)
        road_t2_only = np.zeros((h, w), dtype=bool)
        sw_t2_only = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            if str(rr["tier"]) == "T2" and str(rr["semantic_label"]) == "road":
                road_t2_only |= mm
            elif str(rr["tier"]) == "T2" and str(rr["semantic_label"]) == "sidewalk":
                sw_t2_only |= mm
        road_t2_union = road_t2_only | sw_t2_only

        # Also full road & sidewalk support (Stage 1 + OneFormer) for evaluation & M1-M6 verification!
        rd_idx = GEOCERA_DENSE_BUCKETS.index("road")
        sw_idx = GEOCERA_DENSE_BUCKETS.index("sidewalk")
        h1_st_m0 = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r114_cfg["h1_compound_correction"])
        road_full = (road_t2_only | (of_agg["mapped_pred"] == rd_idx)) & non_ui
        sw_full = (sw_t2_only | (of_agg["mapped_pred"] == sw_idx)) & non_ui
        for rr, mm in zip(h1_st_m0["rows"], h1_st_m0["masks"], strict=True):
            if str(rr["semantic_label"]) == "road":
                road_full |= mm & non_ui
            elif str(rr["semantic_label"]) == "sidewalk":
                sw_full |= mm & non_ui
        rs_of_only = build_road_sidewalk_union(h1_st_m0["rows"], h1_st_m0["masks"], of_agg, non_ui, m2f_agg=None)
        g3_info = build_road_paint_nav_guard(rgb_x, rs_of_only, g3_cfg)
        g3_mask = g3_info["combined_guard"]

        # Dense protected guard from M0 S4_cons
        fused_m0 = fuse_stage1_with_dense_decoupled(
            "S4", h1_st_m0["rows"], h1_st_m0["masks"], b["prot_seg_h0"], u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )
        dense_prot_m0 = fused_m0["m_guard"] & non_ui

        # Match replayed raw marking masks to cached Stage 1 regions (with exact replay parity check!)
        rm_pack = raw_mark_by_sid[sid]
        raw_by_rid: dict[str, np.ndarray] = {}
        raw_meta_by_rid: dict[str, dict[str, Any]] = {}
        for cm, m_arr in zip(rm_pack["meta"]["candidates"], rm_pack["masks"], strict=True):
            raw_by_rid[str(cm["region_id"])] = m_arr
            raw_meta_by_rid[str(cm["region_id"])] = cm

        rev_by_rid = {str(r["region_id"]): r for r in b["seg_meta"].get("marking_review", [])}
        cached_by_rid = {str(r["region_id"]): (r, m) for r, m in zip(b["s1_rows"], b["s1_masks"], strict=True)}
        r_t1 = core_t1_radius((h, w))

        # Exp A1-A4: Candidate-by-candidate forensic audit!
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            if not is_marking_candidate_row(rr):
                continue
            rid = str(rr["region_id"])
            raw_m = raw_by_rid.get(rid, mm)
            og = classify_core_overlap_gate(raw_m, road_t2_union)
            replayed_filt, replayed_act = filter_road_marking(None, raw_m, road_t2_union, rgb_x)
            cached_px = int(mm.sum())
            replayed_after_px = int(replayed_filt.sum())
            rev = rev_by_rid.get(rid)
            rev_before = int(rev["before"]) if rev else int(raw_m.sum())
            rev_after = int(rev["after"]) if rev else cached_px
            replay_iou = float((replayed_filt & mm).sum()) / float(max(int((replayed_filt | mm).sum()), 1))
            dil_m = circular_dilate(mm, r_t1) & non_ui
            cand_audit_rows.append({
                "sample_id": sid, "condition": cond, "group": b["group"], "country": b["country"],
                "region_id": rid, "semantic_label": str(rr["semantic_label"]),
                "matched_by_r115_string": ("marking" in str(rr["semantic_label"]).lower()),
                "origin": raw_meta_by_rid.get(rid, {}).get("origin", "cached_fallback"),
                "detector_score": float(rr["detector_score"]),
                "empty_mask_action": str(rr.get("empty_mask_action", "none")),
                "raw_px": int(raw_m.sum()), "review_before_px": rev_before,
                "cached_after_px": cached_px, "replayed_after_px": replayed_after_px,
                "replay_vs_cached_iou": round(replay_iou, 5),
                "core_action": rev["decision"] if rev else "none",
                "replayed_action": replayed_act,
                "dilated_px": int(dil_m.sum()),
                "dilation_amp_ratio": round(float(dil_m.sum()) / float(max(cached_px, 1)), 3),
                "overlap_road_px": int((raw_m & road_t2_only).sum()),
                "overlap_sidewalk_px": int((raw_m & sw_t2_only).sum()),
            })
            gate_audit_rows.append({
                "sample_id": sid, "condition": cond, "region_id": rid,
                "semantic_label": str(rr["semantic_label"]),
                **og,
                "cached_after_px": cached_px, "dilated_px": int(dil_m.sum()),
            })

        # Exp B: Independent Provenance & R11.5 Attribution Correction
        # Pass H1-corrected rows/masks so P_non_edit_T23 matches S4_cons (H1 never modifies T1 or MARKING_CANDIDATES!)
        prov = build_independent_provenance(
            h1_st_m0["rows"], h1_st_m0["masks"], raw_by_rid, b["prot_seg_h0"],
            u_guard, dense_prot_m0, g3_mask, (h, w),
        )
        # Count road Keep CCs attributed to marking under R11.5 vs corrected core provenance!
        from scipy import ndimage as _ndi
        _, r115_cc_rd = _ndi.label(prov["P_r115_marking_dil"] & road_full, structure=np.ones((3, 3), dtype=int))
        _, corr_cc_rd = _ndi.label(prov["P_marking_dilated"] & road_full, structure=np.ones((3, 3), dtype=int))
        _, diam_cc_rd = _ndi.label(prov["P_mark_diamond_dil"] & road_full, structure=np.ones((3, 3), dtype=int))

        attr_corr_rows.append({
            "sample_id": sid, "condition": cond, "group": b["group"],
            "n_mark_core": prov["n_mark_core"], "n_mark_r115": prov["n_mark_r115"],
            "missed_unknown_road_cands": prov["n_mark_core"] - prov["n_mark_r115"],
            "r115_marking_px": int(prov["P_r115_marking_dil"].sum()),
            "core_disk_marking_px": int(prov["P_marking_dilated"].sum()),
            "core_diamond_marking_px": int(prov["P_mark_diamond_dil"].sum()),
            "r115_missing_total_px": prov["r115_missing_label_px"],
            "kernel_diamond_vs_disk_diff_px": prov["r115_kernel_only_diff_px"],
            "r115_marking_road_px": int((prov["P_r115_marking_dil"] & road_full).sum()),
            "core_disk_marking_road_px": int((prov["P_marking_dilated"] & road_full).sum()),
            "r115_marking_road_cc": int(r115_cc_rd),
            "core_disk_marking_road_cc": int(corr_cc_rd),
            "core_diamond_marking_road_cc": int(diam_cc_rd),
            "overlap_mark_other_t1_px": prov["overlap_mark_other_t1_px"],
            "union_exact_parity": prov["union_exact_parity"],
        })
        prov_rows.append({
            "sample_id": sid, "condition": cond, "group": b["group"], "split_role": b["split_role"],
            "P_marking_raw_px": int(prov["P_marking_raw"].sum()),
            "P_marking_filtered_px": int(prov["P_marking_filtered"].sum()),
            "P_marking_dilated_px": int(prov["P_marking_dilated"].sum()),
            "P_marking_exclusive_px": int(prov["P_marking_exclusive"].sum()),
            "P_other_T1_px": int(prov["P_other_T1"].sum()),
            "P_non_edit_T23_px": int(prov["P_non_edit_T23"].sum()),
            "P_dense_px": int(prov["P_dense"].sum()),
            "P_G3_px": int(prov["P_G3"].sum()),
            "P_UI_px": int(prov["P_UI"].sum()),
            "P_immutable_px": int(prov["P_immutable"].sum()),
            "overlap_mark_other_t1_px": prov["overlap_mark_other_t1_px"],
        })

        # Exp C-H: Run ALL 10 Stage 1 marking refinement variants!
        t_v0 = time.perf_counter()
        v_out = run_all_marking_variants_on_slot(
            rgb_x, b["s1_rows"], b["s1_masks"], raw_by_rid,
            road_full, sw_full, prov, b["depth_raw"], r_cfg,
        )
        v_wall = time.perf_counter() - t_v0
        runtime_rows.append({
            "sample_id": sid, "condition": cond, "split_role": b["split_role"],
            "stage1_variants_cpu_s": round(v_wall, 4),
            "n_m2_components": len(v_out["components"]),
            "n_spatial_edges": v_out["spatial_res"]["n_edges"],
            "n_spatial_rescued": v_out["spatial_res"]["n_rescued"],
            "n_depth_rescued": v_out["depth_res"]["n_depth_rescued"],
            "depth_fallback_to_m5": v_out["depth_res"]["fallback_to_m5"],
        })

        # Exp A4 Dilation Audit across M0, M4 (fixed r=3), M5 (adaptive), M0-D (adaptive only)
        _, raw_iso_cc = _ndi.label(prov["P_marking_filtered"] & non_ui, structure=np.ones((3, 3), dtype=int))
        _, dil_cc_m0 = _ndi.label(prov["P_marking_dilated"] & non_ui, structure=np.ones((3, 3), dtype=int))
        dil_audit_rows.append({
            "sample_id": sid, "condition": cond,
            "r_t1_px": r_t1,
            "m0_raw_px": int(prov["P_marking_raw"].sum()),
            "m0_filt_px": int(prov["P_marking_filtered"].sum()),
            "m0_dil_px": int(prov["P_marking_dilated"].sum()),
            "m0_amp_ratio": round(prov["dilation_amp_ratio"], 3),
            "m0_pre_dil_cc": int(raw_iso_cc), "m0_post_dil_cc": int(dil_cc_m0),
            "m5_core_px": v_out["m5_dilation_info"]["core_px"],
            "m5_dil_px": v_out["m5_dilation_info"]["dilated_px"],
            "m5_amp_ratio": round(v_out["m5_dilation_info"]["amplification_ratio"], 3),
            "m5_mean_radius_px": round(v_out["m5_dilation_info"]["mean_radius_px"], 3),
            "m0d_dil_px": v_out["m0d_dilation_info"]["dilated_px"],
            "m0d_amp_ratio": round(v_out["m0d_dilation_info"]["amplification_ratio"], 3),
        })

        # Section 20: OFAT Parameter Sensitivity ONLY on the 12-source calibration subset!
        if b["split_role"] == "calibration" and not args.cache_only:
            ofat_trials = [
                ("overlap_s_min", val, {"gate": {"road_interior_s_min": val}})
                for val in r_cfg["experiment_c_overlap_gate"]["sensitivity_road_interior_s"]
            ] + [
                ("white_delta_L", val, {"lab": {"white_delta_L_min": val}})
                for val in r_cfg["experiment_d_multiscale_cielab"]["sensitivity_white_delta_L"]
            ] + [
                ("colored_delta_C", val, {"lab": {"colored_delta_C_min": val}})
                for val in r_cfg["experiment_d_multiscale_cielab"]["sensitivity_colored_delta_C"]
            ] + [
                ("min_elongation", val, {"geom": {"confirmed_line_min_elongation": val}})
                for val in r_cfg["experiment_e_cc_geometry"]["sensitivity_min_elongation"]
            ] + [
                ("spatial_edge_w", val, {"spatial": {"min_edge_weight": val}})
                for val in r_cfg["experiment_f_spatial_continuity"]["sensitivity_min_edge_weight"]
            ] + [
                ("dilation_alpha", val, {"dilation": {"alpha_primary": val}})
                for val in r_cfg["experiment_g_adaptive_dilation"]["alpha_sensitivity"]
            ]
            for pname, pval, ov_d in ofat_trials:
                so = run_all_marking_variants_on_slot(
                    rgb_x, b["s1_rows"], b["s1_masks"], raw_by_rid,
                    road_full, sw_full, prov, b["depth_raw"], r_cfg, override_cfg=ov_d,
                )
                m5_s = so["variants_marking_dilated"]["M5"] & road_full
                _, n_sc = _ndi.label(m5_s, structure=np.ones((3, 3), dtype=int))
                sens_rows.append({
                    "sample_id": sid, "condition": cond, "param_name": pname, "param_value": pval,
                    "m5_marking_road_px": int(m5_s.sum()),
                    "m5_marking_road_cc": int(n_sc),
                    "m5_released_excl_px": int((prov["P_marking_exclusive"] & (~so["variants_marking_dilated"]["M5"])).sum()),
                    "m5_amp_ratio": round(so["m5_dilation_info"]["amplification_ratio"], 3),
                })

        # Build authentic Stage 1 + S4_cons Stage 2 regions for EVERY variant (M0 uses exact cached S4_cons!)
        fused_by_v: dict[str, dict[str, Any]] = {"M0": fused_m0}
        for v in R11_6_VARIANTS:
            if v == "M0":
                continue
            vr_rows, vr_masks, vr_prot = rebuild_stage1_for_variant(
                b["s1_rows"], b["s1_masks"],
                v_out["variants_marking_core"][v], v_out["variants_marking_dilated"][v],
                prov, u0,
            )
            h1_v = apply_h1_compound_correction(vr_rows, vr_masks, r114_cfg["h1_compound_correction"])
            fused_by_v[v] = fuse_stage1_with_dense_decoupled(
                "S4", h1_v["rows"], h1_v["masks"], vr_prot, u_guard, of_agg,
                tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
            )

        cpu_wall += time.perf_counter() - t_slot_cpu0

        # Stage 2 XAI Recomputation for this slot (exact mask_sha256 cache invalidation!)
        t_slot_s2 = time.perf_counter()
        offs_by_v: dict[str, dict[int, dict[str, Any]]] = {}
        offs_by_sha: dict[str, dict[str, Any]] = {}
        mask_by_sha: dict[str, np.ndarray] = {}
        uniq_regs: set[str] = set()
        uniq_ctrls: set[tuple[str, int, int]] = set()
        for v in R11_6_VARIANTS:
            f_v = fused_by_v[v]
            offs_v: dict[int, dict[str, Any]] = {}
            for ridx, (r2, m2) in enumerate(zip(f_v["s2_rows"], f_v["s2_masks"], strict=True)):
                if r2["too_small"]:
                    continue
                m_sha = mask_sha256(m2)
                mask_by_sha[m_sha] = m2
                uniq_regs.add(m_sha)
                if m_sha not in offs_by_sha:
                    offs_by_sha[m_sha] = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u_guard)
                oi = offs_by_sha[m_sha]
                offs_v[ridx] = oi
                for dx, dy in oi["offsets"]:
                    uniq_ctrls.add((m_sha, int(dx), int(dy)))
            offs_by_v[v] = offs_v

        reg_cos: dict[str, np.ndarray] = {}
        ctrl_cos: dict[tuple[str, int, int], np.ndarray] = {}
        for cpath in (r115_s2_cache / f"{sid}.npz", s2_cache / f"{sid}.npz"):
            if cpath.is_file():
                with np.load(cpath, allow_pickle=False) as zp:
                    rks = json.loads(zp["rkeys"].tobytes().decode("utf-8"))
                    cks = json.loads(zp["ckeys"].tobytes().decode("utf-8"))
                    for k, vec in zip(rks, zp["rcos"].astype(np.float32), strict=True):
                        if isinstance(k, list):
                            if str(k[0]) == "ug":
                                reg_cos[str(k[1])] = vec
                        else:
                            reg_cos[str(k)] = vec
                    for k, vec in zip(cks, zp["ccos"].astype(np.float32), strict=True):
                        if len(k) == 4:
                            if str(k[0]) == "ug":
                                ctrl_cos[(str(k[1]), int(k[2]), int(k[3]))] = vec
                        else:
                            ctrl_cos[(str(k[0]), int(k[1]), int(k[2]))] = vec

        pend_tasks: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
        for sha in sorted(uniq_regs):
            if sha in reg_cos:
                tot_s2_hit += 1
            else:
                pend_tasks.append((("R", sha), mask_by_sha[sha], None))
        for sha, dx, dy in sorted(uniq_ctrls):
            if (sha, dx, dy) in ctrl_cos:
                tot_s2_hit += 1
            else:
                pend_tasks.append((("C", sha, dx, dy), mask_by_sha[sha], (dx, dy)))

        if pend_tasks:
            if scorer is None:
                scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=int(s2_cfg["batch_size"]))
            blurred_ug = blurred_reference(rgb_x, ev_cfg, u_guard)
            sc_map = _score_pending_tasks_streamed(scorer, rgb_x, blurred_ug, pend_tasks, chunk_size=512)
            del blurred_ug
            tot_s2_new += len(pend_tasks)
            for k, vec in sc_map.items():
                if k[0] == "R":
                    reg_cos[k[1]] = vec
                else:
                    ctrl_cos[(k[1], k[2], k[3])] = vec
            rks_s = sorted(reg_cos.keys())
            cks_s = sorted(ctrl_cos.keys())
            cpath_out = s2_cache / f"{sid}.npz"
            tmp = cpath_out.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp,
                rkeys=np.frombuffer(json.dumps(rks_s).encode("utf-8"), dtype=np.uint8),
                ckeys=np.frombuffer(json.dumps(cks_s).encode("utf-8"), dtype=np.uint8),
                rcos=np.stack([reg_cos[k] for k in rks_s], axis=0) if rks_s else np.empty((0, len(country_labels)), dtype=np.float32),
                ccos=np.stack([ctrl_cos[k] for k in cks_s], axis=0) if cks_s else np.empty((0, len(country_labels)), dtype=np.float32),
            )
            os.replace(tmp, cpath_out)

        base_cos = b["cached_cosines_h0"][0]
        caps_by_v: dict[str, np.ndarray] = {}
        for v in R11_6_VARIANTS:
            f_v = fused_by_v[v]
            res_v = derive_s4_cons_for_prefix(
                base_cos, reg_cos, ctrl_cos, offs_by_v[v],
                f_v["s2_rows"], f_v["s2_masks"], f_v["protected_union"],
                cond, b["class_id"], b["confuser"], ev_cfg, 32,
            )
            caps_by_v[v] = apply_post_xai_guard(res_v["caps_b3_cons"], g3_mask)
        s2_wall += time.perf_counter() - t_slot_s2

        if args.cache_only:
            del of_agg, prov, v_out, fused_by_v, caps_by_v, raw_by_rid, reg_cos, ctrl_cos, mask_by_sha, offs_by_v, offs_by_sha
            b["s1_masks"] = []
            b["depth_raw"] = None
            b["prot_seg_h0"] = None
            raw_mark_by_sid.pop(sid, None)
            continue

        a_nu = float(max(int(non_ui.sum()), 1))
        rs_full = (road_full | sw_full) & non_ui
        caps_m0 = caps_by_v["M0"]
        m0_sha = permission_map_sha256(caps_m0)
        m0_ok = (r115_f0_hash.get(sid) == m0_sha) if sid in r115_f0_hash else True
        if m0_ok:
            m0_parity_exact_cnt += 1
        assert m0_ok, f"M0 != R11.5 F0 caps_sha256 on {sid}: {m0_sha} != {r115_f0_hash.get(sid)}"
        parity_rows.append({
            "sample_id": sid, "condition": cond, "m0_caps_sha256": m0_sha,
            "r11_5_f0_caps_sha256": r115_f0_hash.get(sid, ""),
            "bit_exact_parity": m0_ok, "stage1_union_parity": prov["union_exact_parity"],
        })

        # Per-component metrics table (all M2-M6 components)
        for c in v_out["components"]:
            comp_metric_rows.append({
                "sample_id": sid, "condition": cond, "split_role": b["split_role"],
                "comp_id": c["comp_id"], "area": c["area"], "perimeter": round(c["perimeter"], 2),
                "pca_theta_deg": round(c["pca_theta_deg"], 2),
                "major_axis": round(c["major_axis"], 2), "minor_axis": round(c["minor_axis"], 2),
                "elongation": round(c["elongation"], 3), "solidity": round(c["solidity"], 3),
                "rectangularity": round(c["rectangularity"], 3), "compactness": round(c["compactness"], 3),
                "skeleton_len": round(c["skeleton_len"], 2), "local_width_med": round(c["local_width_med"], 2),
                "width_cv": round(c["width_cv"], 3), "color_std": round(c["color_std"], 2),
                "delta_L_med": round(c["delta_L_med"], 2), "delta_C_med": round(c["delta_C_med"], 2),
                "delta_E_med": round(c["delta_E_med"], 2), "z_L_med": round(c["z_L_med"], 2),
                "boundary_sharpness": round(c["boundary_sharpness"], 2),
                "aspect_ratio": round(c["aspect_ratio"], 3),
                "dist_road_bnd": round(c["dist_road_bnd"], 2), "dist_other_prot": round(c["dist_other_prot"], 2),
                "struct_kind": c["struct_kind"], "state_m3": c["state_m3"],
                "state_m4": c["state_m4"], "state_m6": c["state_m6"],
                "rescued_by_spatial": c["rescued_by_spatial"], "rescued_by_depth": c["rescued_by_depth"],
                "graph_degree": c["graph_degree"], "graph_max_weight": round(c["graph_max_weight"], 3),
            })

        # M0 Stage 2 region mask hashes for exact recomputation tracking
        m0_s2_shas = {mask_sha256(m) for m in fused_by_v["M0"]["s2_masks"]}
        m0_mk_dil = v_out["variants_marking_dilated"]["M0"]

        for v in R11_6_VARIANTS:
            cv = caps_by_v[v]
            vm_dil = v_out["variants_marking_dilated"][v]
            vm_core = v_out["variants_marking_core"][v]
            f_v = fused_by_v[v]

            kp = int(((cv == KEEP) & non_ui).sum())
            lp = int(((cv == CAP_LIGHT) & non_ui).sum())
            rp = int(((cv == INPAINT) & non_ui).sum())
            ep = lp + rp

            # Transitions vs M0 on non_ui
            k0, l0, r0 = (caps_m0 == KEEP) & non_ui, (caps_m0 == CAP_LIGHT) & non_ui, (caps_m0 == INPAINT) & non_ui
            k1, l1, r1 = (cv == KEEP) & non_ui, (cv == CAP_LIGHT) & non_ui, (cv == INPAINT) & non_ui
            k_to_l = int((k0 & l1).sum())
            k_to_r = int((k0 & r1).sum())
            l_to_k = int((l0 & k1).sum())
            r_to_k = int((r0 & k1).sum())
            l_to_r = int((l0 & r1).sum())
            r_to_l = int((r0 & l1).sum())

            # Safety invariants (Section 12 & 15.4)
            ui_ch = int(((caps_m0 != cv) & prov["P_UI"]).sum())
            other_t1_loss = int((prov["P_other_T1"] & (~(cv == KEEP))).sum())
            imm_release = int((prov["P_immutable"] & (cv != KEEP)).sum())
            # Release authorized ONLY inside P_marking_exclusive (or downstream indirect XAI tile shift logged separately!)
            k_to_lr_mask = k0 & (l1 | r1)
            k_to_lr_in_mark_excl = int((k_to_lr_mask & prov["P_marking_exclusive"]).sum())
            k_to_lr_outside_mark = int((k_to_lr_mask & (~prov["P_marking_exclusive"])).sum())
            raw_s1_released = int((prov["P_marking_exclusive"] & (~vm_dil)).sum())
            s1_released_still_k = int((prov["P_marking_exclusive"] & (~vm_dil) & k1).sum())
            s1_released_to_edit = int((prov["P_marking_exclusive"] & (~vm_dil) & (l1 | r1)).sum())
            s1_newly_prot = int((vm_dil & (~m0_mk_dil) & non_ui).sum())

            assert ui_ch == 0, f"UI violated on {sid} {v}: {ui_ch}"
            assert other_t1_loss == 0, f"P_other_T1 violated on {sid} {v}: {other_t1_loss}"
            assert imm_release == 0, f"P_immutable violated on {sid} {v}: {imm_release}"

            # Stage 2 recomputation count
            v_s2_shas = {mask_sha256(m) for m in f_v["s2_masks"]}
            n_changed_s2_regions = len(v_s2_shas - m0_s2_shas)

            frag = compute_road_fragmentation_metrics(road_full, cv, vm_dil, non_ui, (h, w))

            per_slot_rows.append({
                "sample_id": sid, "source_id": b["src_id"], "condition": cond,
                "group": group, "country": country, "split_role": b["split_role"], "variant": v,
                "denom_px": int(non_ui.sum()),
                "K_frac": float(kp) / a_nu, "L_frac": float(lp) / a_nu, "R_frac": float(rp) / a_nu,
                "E_frac": float(ep) / a_nu,
                "marking_core_px": int(vm_core.sum()), "marking_dilated_px": int(vm_dil.sum()),
                "raw_s1_released_px": raw_s1_released,
                "actual_s2_recovered_in_mark_px": s1_released_to_edit,
                "blocked_by_xai_or_guard_px": s1_released_still_k,
                "indirect_k_to_lr_outside_mark_px": k_to_lr_outside_mark,
                "s1_newly_protected_px": s1_newly_prot,
                "road_px": frag["road_px"], "road_editable_frac": frag["road_editable_frac"],
                "road_keep_cc": frag["keep_cc_total"], "marking_cc_in_road": frag["marking_cc_in_road"],
                "cc_density_per_mp_road": frag["cc_density_per_mp_road"],
                "boundary_len_per_1k_editable": frag["boundary_len_per_1k_editable"],
                "largest_editable_cc_frac": frag["largest_editable_cc_frac"],
                "caps_sha256": permission_map_sha256(cv),
            })
            frag_rows.append({"sample_id": sid, "condition": cond, "group": group, "split_role": b["split_role"], "variant": v, **frag})
            trans_rows.append({
                "sample_id": sid, "condition": cond, "variant": v,
                "K_to_L_px": k_to_l, "K_to_R_px": k_to_r, "L_to_K_px": l_to_k,
                "R_to_K_px": r_to_k, "L_to_R_px": l_to_r, "R_to_L_px": r_to_l,
                "K_to_LR_in_mark_excl_px": k_to_lr_in_mark_excl,
                "K_to_LR_outside_mark_px": k_to_lr_outside_mark,
            })
            imm_rows.append({
                "sample_id": sid, "variant": v,
                "ui_changed_px": ui_ch, "other_t1_loss_px": other_t1_loss,
                "immutable_release_px": imm_release,
                "all_immutable_pass": bool(ui_ch == 0 and other_t1_loss == 0 and imm_release == 0),
            })
            s2_recomp_rows.append({
                "sample_id": sid, "condition": cond, "variant": v,
                "n_s2_regions_total": len(f_v["s2_rows"]),
                "n_s2_regions_changed_hash": n_changed_s2_regions,
                "raw_s1_released_px": raw_s1_released,
                "actual_s2_recovered_px": s1_released_to_edit,
                "recovery_conversion_rate": float(s1_released_to_edit) / float(max(raw_s1_released, 1)) if raw_s1_released > 0 else float("nan"),
                "still_blocked_by_xai_px": s1_released_still_k,
                "indirect_k_to_lr_px": k_to_lr_outside_mark,
                "indirect_lr_to_k_px": l_to_k + r_to_k,
            })

        # --- Stratified Blinded Audit Points (target ~840+ total across 40 slots) ---
        pts = sample_r11_6_blinded_audit_points(
            sid, rs_full, prov, caps_by_v, v_out["variants_marking_dilated"],
            v_out["cielab"], root_seed, r_cfg["independent_blinded_audit"]["sampling_seed_stream"],
            quota_total=23,
        )
        _render_blind_audit_sheets(
            sid, rgb_x, pts, audit_dir / "blind_sheets",
            crop_sz=int(r_cfg["independent_blinded_audit"]["crop_size_px"]),
            ctx_sz=int(r_cfg["independent_blinded_audit"]["context_crop_size_px"]),
        )
        for pt in pts:
            px, py = int(pt["x"]), int(pt["y"])
            rec = {
                **pt, "condition": cond, "group": group, "country": country,
                "split_role": b["split_role"],
                "rgb_r": int(rgb_x[py, px, 0]), "rgb_g": int(rgb_x[py, px, 1]), "rgb_b": int(rgb_x[py, px, 2]),
                "in_road": bool(road_full[py, px]), "in_sidewalk": bool(sw_full[py, px]),
                "in_P_immutable": bool(prov["P_immutable"][py, px]),
                "in_P_marking_raw": bool(prov["P_marking_raw"][py, px]),
                "in_P_marking_excl": bool(prov["P_marking_exclusive"][py, px]),
            }
            for v in R11_6_VARIANTS:
                rec[f"{v}_prot"] = bool(v_out["variants_marking_dilated"][v][py, px] or prov["P_immutable"][py, px])
                rec[f"{v}_mark"] = bool(v_out["variants_marking_dilated"][v][py, px])
                rec[f"{v}_cap"] = _cap_name(int(caps_by_v[v][py, px]))
            blind_pts_all.append(rec)

        # Collect diverse components for 120-component blinded audit (store lightweight crop ONLY!)
        if int(road_full.sum()) >= 500:
            from scipy import ndimage as _ndi
            m0_road = prov["P_marking_exclusive"] & road_full
            m5_road = v_out["variants_marking_dilated"]["M5"] & road_full
            rel_road = m0_road & (~m5_road)
            for ckind, cmask, max_k in [("released_M5", rel_road, 2), ("retained_M5", m5_road, 2)]:
                clbl, cn = _ndi.label(cmask, structure=np.ones((3, 3), dtype=int))
                if cn == 0:
                    continue
                csl = _ndi.find_objects(clbl)
                sizes = np.bincount(clbl.ravel())[1:]
                ord_c = sorted(range(1, cn + 1), key=lambda k: (-int(sizes[k - 1]), k))
                picks = [ord_c[0]]
                if len(ord_c) > 2 and max_k >= 2:
                    picks.append(ord_c[len(ord_c) // 2])
                for cid_i in picks[:max_k]:
                    sl = csl[cid_i - 1]
                    if sl is None:
                        continue
                    x0, y0, x1, y1 = int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)
                    pad_m = 36
                    cx0, cy0 = max(0, x0 - pad_m), max(0, y0 - pad_m)
                    cx1, cy1 = min(w, x1 + pad_m), min(h, y1 + pad_m)
                    side = max(cx1 - cx0, cy1 - cy0, 96)
                    mx, my = (cx0 + cx1) // 2, (cy0 + cy1) // 2
                    rx0 = max(0, min(w - side, mx - side // 2))
                    ry0 = max(0, min(h - side, my - side // 2))
                    rx1, ry1 = min(w, rx0 + side), min(h, ry0 + side)
                    comp_audit_pool.append({
                        "sample_id": sid, "condition": cond, "split_role": b["split_role"],
                        "origin_kind": ckind, "area_px": int(sizes[cid_i - 1]),
                        "bbox_xyxy": [x0, y0, x1, y1],
                        "crop_box_xyxy": [rx0, ry0, rx1, ry1],
                        "mask_crop": (clbl[ry0:ry1, rx0:rx1] == cid_i).copy(),
                    })

        # --- Compact Viz Assets for Interactive Gallery (Lossless Discrete Masks + Light Overlays!) ---
        sv = viz_dir / sid
        sv.mkdir(parents=True, exist_ok=True)
        _save_jpg(sv / "orig_X.jpg", rgb_x, quality=88)
        _save_jpg(sv / "m0_klr.jpg", _render_klr_simple(rgb_x, caps_m0, u_guard), quality=84)
        _save_jpg(sv / "m5_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["M5"], u_guard), quality=84)
        _save_jpg(sv / "m4_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["M4"], u_guard), quality=84)
        _save_jpg(sv / "m6_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["M6"], u_guard), quality=84)

        _save_mask_png(road_full, sv / "mask_road.png")
        _save_mask_png(sw_full, sv / "mask_sidewalk.png")
        _save_mask_png(prov["P_marking_raw"], sv / "mask_raw_sam2.png")
        _save_mask_png(prov["P_marking_filtered"], sv / "mask_m0_filt.png")
        _save_mask_png(prov["P_other_T1"], sv / "mask_other_t1.png")
        _save_mask_png(prov["P_UI"], sv / "mask_ui.png")
        _save_mask_png(prov["P_G3"], sv / "mask_g3.png")
        _save_mask_png(v_out["m4_confirmed_mask"], sv / "mask_confirmed.png")
        _save_mask_png(v_out["m4_uncertain_mask"], sv / "mask_uncertain.png")
        for v in R11_6_VARIANTS:
            _save_mask_png(v_out["variants_marking_dilated"][v], sv / f"mask_{v}.png")
        _save_rgba_overlay(v_out["variants_marking_dilated"]["M0"], (255, 165, 0), 150, sv / "ov_orig_marking.png")
        _save_rgba_overlay(v_out["m4_confirmed_mask"], (46, 204, 113), 185, sv / "ov_confirmed.png")
        _save_rgba_overlay(prov["P_marking_exclusive"] & (~v_out["variants_marking_dilated"]["M5"]), (231, 76, 60), 175, sv / "ov_released_m5.png")
        _save_rgba_overlay(v_out["m4_uncertain_mask"], (241, 196, 15), 180, sv / "ov_uncertain.png")
        _save_rgba_overlay(prov["P_other_T1"] | prov["P_G3"], (214, 51, 132), 165, sv / "ov_immutable.png")
        _save_rgba_overlay(road_full | sw_full, (52, 152, 219), 95, sv / "ov_road_support.png")
        sp_m = np.zeros((h, w), dtype=bool)
        for c in v_out["components"]:
            if c["rescued_by_spatial"] or c["rescued_by_depth"]:
                sp_m[c["slice"]] |= c["submask"]
        _save_rgba_overlay(sp_m, (0, 229, 255), 210, sv / "ov_spatial_rescued.png")

        gdino_boxes = [
            {"region_id": str(r["region_id"]), "label": str(r["semantic_label"]), "score": round(float(r["detector_score"]), 3), "box": [round(float(x), 1) for x in r["box_xyxy"]]}
            for r in b["s1_rows"] if is_marking_candidate_row(r)
        ]
        sp_edges = [
            {
                "p0": [round(float(v_out["components"][i]["centroid"][0]), 1), round(float(v_out["components"][i]["centroid"][1]), 1)],
                "p1": [round(float(v_out["components"][j]["centroid"][0]), 1), round(float(v_out["components"][j]["centroid"][1]), 1)],
                "w": round(float(we), 3), "kind": ek,
            }
            for i, j, we, ek in v_out["spatial_res"]["edges"]
        ]
        (sv / "overlay_meta.json").write_text(json.dumps({"gdino_boxes": gdino_boxes, "spatial_edges": sp_edges}), encoding="utf-8")

        # Free all large per-slot arrays immediately to keep peak RAM < 3 GB!
        del of_agg, prov, v_out, fused_by_v, caps_by_v, raw_by_rid, reg_cos, ctrl_cos, mask_by_sha, offs_by_v, offs_by_sha
        b["s1_masks"] = []
        b["depth_raw"] = None
        b["prot_seg_h0"] = None
        raw_mark_by_sid.pop(sid, None)
        if slot_idx % 10 == 0 or slot_idx == len(samples):
            print(f"[round11.6] Streamed {slot_idx}/{len(samples)} slots (cpu={cpu_wall:.1f}s, s2={s2_wall:.1f}s, new_fwds={tot_s2_new:,}, hits={tot_s2_hit:,})", flush=True)

    s2_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "ExpB_to_H_Stage1Variants_CPU",
        "slots": len(samples), "wall_s": round(cpu_wall, 3), "peak_vram_gb": 0.0,
    })
    compute_log.append({
        "stage": "Stage2_StreetCLIP_P2_Recomputation_All10Variants",
        "new_forwards": tot_s2_new, "cache_hits": tot_s2_hit,
        "wall_s": round(s2_wall, 3), "peak_vram_gb": round(s2_vram, 3),
    })
    print(f"[round11.6 Stage 2] Done {len(samples)} slots in {s2_wall:.1f}s | new_fwds={tot_s2_new:,} hits={tot_s2_hit:,} (VRAM {s2_vram:.2f}GB)", flush=True)

    if args.cache_only:
        print(f"[round11.6 cache_only] SHARD DONE ({len(samples)} slots) in {time.perf_counter()-t_wall0:.1f}s", flush=True)
        return

    # Shuffle & export blinded component audit sheets (~120 components!)
    rng_c = np.random.default_rng(42)
    ord_ca = rng_c.permutation(len(comp_audit_pool))
    comp_audit_meta_rows: list[dict[str, Any]] = []
    selected_comp_items: list[dict[str, Any]] = []
    for k_idx, oi in enumerate(ord_ca[: int(r_cfg["independent_blinded_audit"]["component_audit_target_count"])], start=1):
        it = comp_audit_pool[int(oi)]
        it["blind_comp_id"] = f"C{k_idx:03d}"
        selected_comp_items.append(it)
        comp_audit_meta_rows.append({
            "blind_comp_id": it["blind_comp_id"], "sample_id": it["sample_id"],
            "condition": it["condition"], "split_role": it["split_role"],
            "origin_kind": it["origin_kind"], "area_px": it["area_px"],
            "x0": it["bbox_xyxy"][0], "y0": it["bbox_xyxy"][1],
            "x1": it["bbox_xyxy"][2], "y1": it["bbox_xyxy"][3],
        })
    _render_component_audit_sheets(selected_comp_items, rgb_by_sid, audit_dir / "comp_sheets")

    # Generate 20% double-annotation blind subset (deterministic shuffle of blind_pts_all!)
    rng_d = np.random.default_rng(4242)
    n_dbl = int(round(float(r_cfg["independent_blinded_audit"]["double_annotation_fraction"]) * len(blind_pts_all)))
    dbl_idxs = sorted(int(i) for i in rng_d.choice(len(blind_pts_all), size=min(n_dbl, len(blind_pts_all)), replace=False))
    dbl_rows = []
    for d_k, idx_pt in enumerate(dbl_idxs, start=1):
        pt = blind_pts_all[idx_pt]
        dbl_rows.append({
            "double_id": f"D{d_k:03d}", "sample_id": pt["sample_id"],
            "point_index": pt["point_index"], "x": pt["x"], "y": pt["y"],
        })

    # Exp A5: Synthetic Controlled Suite
    synth_rows = run_synthetic_controlled_suite(r_cfg, out_dir=synth_dir)

    # Write ALL CSVs & JSONs
    _write_csv(out_dir / "locked-slots.csv", locked_slot_rows)
    _write_csv(out_dir / "baseline-parity.csv", parity_rows)
    _write_csv(out_dir / "source-provenance.csv", prov_rows)
    _write_csv(out_dir / "candidate-audit.csv", cand_audit_rows)
    _write_csv(out_dir / "overlap-gate-audit.csv", gate_audit_rows)
    _write_csv(out_dir / "dilation-audit.csv", dil_audit_rows)
    _write_csv(out_dir / "attribution-correction.csv", attr_corr_rows)
    _write_csv(out_dir / "synthetic-tests.csv", synth_rows)
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "per-component-metrics.csv", comp_metric_rows)
    _write_csv(out_dir / "road-fragmentation.csv", frag_rows)
    _write_csv(out_dir / "permission-transitions.csv", trans_rows)
    _write_csv(out_dir / "immutable-protection-audit.csv", imm_rows)
    _write_csv(out_dir / "stage2-recomputation.csv", s2_recomp_rows)
    _write_csv(out_dir / "parameter-sensitivity.csv", sens_rows)
    _write_csv(out_dir / "blinded-audit-points.csv", blind_pts_all)
    _write_csv(out_dir / "blinded-double-subset.csv", dbl_rows)
    _write_csv(out_dir / "component-audit-meta.csv", comp_audit_meta_rows)
    _write_csv(out_dir / "runtime-profile.csv", runtime_rows)

    (out_dir / "experimental-config.json").write_text(json.dumps(r_cfg, indent=2), encoding="utf-8")
    repro = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "algorithm_version": R11_6_ALGORITHM_VERSION,
        "run_mode": "smoke" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "m0_parity_exact_count": m0_parity_exact_cnt,
        "n_blinded_points": len(blind_pts_all),
        "n_double_annotation_points": len(dbl_rows),
        "n_component_audit_items": len(comp_audit_meta_rows),
        "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "local"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "compute_log": compute_log,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(f"[round11.6] ALL DONE ({len(samples)} slots, {len(blind_pts_all)} blind pts, {len(comp_audit_meta_rows)} comps, M0 parity {m0_parity_exact_cnt}/{len(samples)}) in {repro['total_wall_seconds']:.1f}s!", flush=True)


# ---------------------------------------------------------------------------
# Local Finalizer (`finalize`) — Scores Blinded Audit + Paired Stats + Summaries
# ---------------------------------------------------------------------------


def cmd_finalize(args: argparse.Namespace) -> None:
    r_cfg = load_round11_6_config(args.r11_6_config)
    rdir = args.report_dir
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    frag_rows = _read_csv(rdir / "road-fragmentation.csv")
    s2_rows = _read_csv(rdir / "stage2-recomputation.csv")
    rt_rows = _read_csv(rdir / "runtime-profile.csv")
    pts_meta = _read_csv(rdir / "blinded-audit-points.csv")
    ann_path = rdir / "blinded-audit-annotations.csv"
    dbl_ann_path = rdir / "blinded-double-annotations.csv"
    comp_meta_path = rdir / "component-audit-meta.csv"
    comp_ann_path = rdir / "component-audit-annotations.csv"

    # 1. Paired Statistical Comparisons (Section 16 — all 12 pairs + Holm-Bonferroni!)
    by_v_sid: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in per_slot:
        by_v_sid[r["variant"]][r["sample_id"]] = r
    sids = sorted(by_v_sid["M0"].keys())

    stat_cfg = r_cfg["statistical_testing"]
    n_boot = int(stat_cfg["bootstrap_resamples"])
    n_perm = int(stat_cfg["permutation_resamples"])
    seed = int(stat_cfg["seed"])

    pair_rows: list[dict[str, Any]] = []
    metrics_to_test = [
        "E_frac", "L_frac", "R_frac", "road_editable_frac",
        "road_keep_cc", "marking_dilated_px", "cc_density_per_mp_road",
        "boundary_len_per_1k_editable",
    ]
    for fam, pairs in stat_cfg["holm_families"].items():
        for mkey in metrics_to_test:
            fam_rows = []
            for p_str in pairs:
                va, vb = [x.strip() for x in p_str.split(" - ")]
                vals_a, vals_b = [], []
                for sid in sids:
                    fa = _flt(by_v_sid[va][sid].get(mkey, "nan"))
                    fb = _flt(by_v_sid[vb][sid].get(mkey, "nan"))
                    if math.isfinite(fa) and math.isfinite(fb):
                        vals_a.append(fa)
                        vals_b.append(fb)
                if len(vals_a) < 5:
                    continue
                res = paired_source_comparison(
                    np.asarray(vals_a, dtype=np.float64),
                    np.asarray(vals_b, dtype=np.float64),
                    bootstrap_resamples=n_boot,
                    permutation_resamples=n_perm,
                    seed=seed,
                )
                rec = {"scope": "All", "family": fam, "comparison": p_str, "metric": mkey, **res}
                fam_rows.append(rec)
            if fam_rows:
                adj = holm_bonferroni([float(r["p_perm"]) for r in fam_rows])
                for r, pa in zip(fam_rows, adj, strict=True):
                    r["p_perm_holm"] = pa
                pair_rows.extend(fam_rows)
    _write_csv(rdir / "paired-comparisons.csv", pair_rows)

    # 2. Blinded Point Audit Scoring (Calibration-12, Locked-Eval-28, All-40; Unweighted & HT-Weighted!)
    audit_sum_rows: list[dict[str, Any]] = []
    per_cat_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    kappa_info: dict[str, Any] = {}

    if ann_path.is_file():
        ann_map = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(ann_path)}
        joined: list[dict[str, Any]] = []
        for pm in pts_meta:
            key = (pm["sample_id"], int(pm["point_index"]))
            if key not in ann_map:
                continue
            ar = ann_map[key]
            rec = dict(pm)
            rec["fine_label"] = ar["fine_label"]
            rec["confidence"] = ar.get("confidence", "high")
            rec["ambiguous_flag"] = ar.get("ambiguous_flag", "False")
            rec["reason"] = ar.get("reason", "")
            for v in R11_6_VARIANTS:
                rec[f"{v}_prot"] = str(pm[f"{v}_prot"]).lower() == "true"
                rec[f"{v}_mark"] = str(pm[f"{v}_mark"]).lower() == "true"
            joined.append(rec)

        for scope_name, sub_pts in [
            ("All_40", joined),
            ("Calibration_12", [p for p in joined if p["split_role"] == "calibration"]),
            ("Locked_Eval_28", [p for p in joined if p["split_role"] == "locked_eval"]),
        ]:
            for w_flag, w_lbl in [(False, "unweighted"), (True, "ht_weighted")]:
                for v in R11_6_VARIANTS:
                    m = compute_exact_audit_metrics(sub_pts, v, r_cfg, weighted=w_flag)
                    audit_sum_rows.append({
                        "scope": scope_name, "weighting": w_lbl, "variant": v,
                        "n_pts": len(sub_pts), "n_ambiguous": m["n_ambiguous"],
                        "tp": round(m["tp"], 2), "fp": round(m["fp"], 2),
                        "fn": round(m["fn"], 2), "tn": round(m["tn"], 2),
                        "marking_recall": m["marking_recall"],
                        "marking_precision": m["marking_precision"],
                        "f1_score": m["f1_score"],
                        "fpr": m["fpr"], "fdr": m["fdr"],
                        "true_marking_release_rate": m["true_marking_release_rate"],
                        "bg_release_precision": m["bg_release_precision"],
                        "bg_recovery_recall": m["bg_recovery_recall"],
                        "n_released_all": round(m["n_released_all"], 2),
                        "n_released_bg": round(m["n_released_bg"], 2),
                        "n_released_pos": round(m["n_released_pos"], 2),
                        "n_released_critical_geo": round(m["n_released_critical_geo"], 2),
                    })
                    if scope_name == "All_40" and not w_flag:
                        for cat, cd in sorted(m["per_category"].items()):
                            per_cat_rows.append({
                                "variant": v, "category": cat,
                                "n_total": int(cd["total"]), "n_protected": int(cd["prot"]),
                                "n_released_vs_M0": int(cd["released"]),
                                "protection_rate": cd["prot"] / max(cd["total"], 1.0),
                            })

        # Log every single verified true-marking / critical-geo release across M1..M6 for failure analysis!
        crit_set = set(r_cfg["independent_blinded_audit"]["critical_geo_labels"])
        for pt in joined:
            if pt["fine_label"] not in crit_set:
                continue
            for v in ("M1", "M2", "M3", "M4", "M5", "M6"):
                if pt["M0_prot"] and (not pt[f"{v}_prot"]):
                    failure_rows.append({
                        "sample_id": pt["sample_id"], "split_role": pt["split_role"],
                        "point_index": pt["point_index"], "x": pt["x"], "y": pt["y"],
                        "fine_label": pt["fine_label"], "variant": v,
                        "M0_cap": pt["M0_cap"], "variant_cap": pt[f"{v}_cap"],
                        "reason": pt["reason"],
                    })

        # Double annotation kappa check (20% subset)
        if dbl_ann_path.is_file():
            dbl_rows = _read_csv(dbl_ann_path)
            la, lb = [], []
            for dr in dbl_rows:
                k = (dr["sample_id"], int(dr["point_index"]))
                if k in ann_map:
                    la.append(ann_map[k]["fine_label"])
                    lb.append(dr["fine_label_pass2"])
            kappa_info = compute_cohens_kappa(la, lb)
            print(f"[round11.6 finalize] Double-annotation kappa (n={kappa_info['n']}): agreement={kappa_info['agreement']:.4f}, kappa={kappa_info['kappa']:.4f}")

    _write_csv(rdir / "blinded-audit-summary.csv", audit_sum_rows)
    _write_csv(rdir / "per-category-metrics.csv", per_cat_rows)
    _write_csv(rdir / "failure-cases.csv", failure_rows)

    # 3. Component-Level Blinded Audit Summary
    comp_audit_rows: list[dict[str, Any]] = []
    if comp_meta_path.is_file() and comp_ann_path.is_file():
        cm_map = {r["blind_comp_id"]: r for r in _read_csv(comp_meta_path)}
        for ca in _read_csv(comp_ann_path):
            cid = ca["blind_comp_id"]
            if cid not in cm_map:
                continue
            comp_audit_rows.append({**cm_map[cid], "comp_label": ca["comp_label"], "comp_note": ca.get("comp_note", "")})
    _write_csv(rdir / "component-level-audit.csv", comp_audit_rows)

    # 4. Per-Variant & Per-Group Summaries
    audit_idx = {(r["scope"], r["weighting"], r["variant"]): r for r in audit_sum_rows}
    var_sum_rows: list[dict[str, Any]] = []
    for v in R11_6_VARIANTS:
        sub = [by_v_sid[v][s] for s in sids]
        e_arr = np.array([100.0 * _flt(r["E_frac"]) for r in sub])
        e0_arr = np.array([100.0 * _flt(by_v_sid["M0"][s]["E_frac"]) for s in sids])
        rd_e = np.array([100.0 * _flt(r["road_editable_frac"]) for r in sub if math.isfinite(_flt(r["road_editable_frac"]))])
        kcc = np.array([int(r["road_keep_cc"]) for r in sub])
        mk_px = np.array([int(r["marking_dilated_px"]) for r in sub])
        s1_rel = np.array([int(r["raw_s1_released_px"]) for r in sub])
        s2_rec = np.array([int(r["actual_s2_recovered_in_mark_px"]) for r in sub])
        bnd = np.array([_flt(r["boundary_len_per_1k_editable"]) for r in sub if _flt(r["road_px"]) > 0])
        au_all = audit_idx.get(("All_40", "unweighted", v), {})
        au_eval = audit_idx.get(("Locked_Eval_28", "unweighted", v), {})
        var_sum_rows.append({
            "variant": v, "role": r_cfg["variant_roles"][v],
            "E_mean_pct": round(float(e_arr.mean()), 4),
            "E_sd_pct": round(float(e_arr.std(ddof=1)), 4),
            "delta_E_pp": round(float((e_arr - e0_arr).mean()), 4),
            "road_editable_mean_pct": round(float(rd_e.mean()), 4) if len(rd_e) else float("nan"),
            "total_road_keep_cc": int(kcc.sum()),
            "mean_road_keep_cc": round(float(kcc.mean()), 2),
            "total_marking_dilated_px": int(mk_px.sum()),
            "total_raw_s1_released_px": int(s1_rel.sum()),
            "total_actual_s2_recovered_px": int(s2_rec.sum()),
            "mean_boundary_per_1k_edit": round(float(bnd.mean()), 2) if len(bnd) else float("nan"),
            "audit_all40_recall": au_all.get("marking_recall", ""),
            "audit_all40_precision": au_all.get("marking_precision", ""),
            "audit_all40_f1": au_all.get("f1_score", ""),
            "audit_all40_fpr": au_all.get("fpr", ""),
            "audit_all40_fdr": au_all.get("fdr", ""),
            "audit_all40_bg_rel_prec": au_all.get("bg_release_precision", ""),
            "audit_all40_crit_released": au_all.get("n_released_critical_geo", ""),
            "audit_eval28_recall": au_eval.get("marking_recall", ""),
            "audit_eval28_precision": au_eval.get("marking_precision", ""),
            "audit_eval28_fpr": au_eval.get("fpr", ""),
            "audit_eval28_fdr": au_eval.get("fdr", ""),
        })
    _write_csv(rdir / "per-variant-summary.csv", var_sum_rows)

    # Per-group summary (Condition A/B/C/D, Group Tail/Medium, High/Low fragmentation)
    m0_med_cc = float(np.median([int(by_v_sid["M0"][s]["road_keep_cc"]) for s in sids]))
    grp_rows: list[dict[str, Any]] = []
    groupings = [
        ("condition", lambda s: by_v_sid["M0"][s]["condition"]),
        ("group", lambda s: by_v_sid["M0"][s]["group"]),
        ("split_role", lambda s: by_v_sid["M0"][s]["split_role"]),
        ("frag_tier", lambda s: "high_frag" if int(by_v_sid["M0"][s]["road_keep_cc"]) > m0_med_cc else "low_frag"),
    ]
    for gname, gfn in groupings:
        buckets: dict[str, list[str]] = defaultdict(list)
        for s in sids:
            buckets[gfn(s)].append(s)
        for bval, bsids in sorted(buckets.items()):
            for v in R11_6_VARIANTS:
                e_b = np.array([100.0 * _flt(by_v_sid[v][s]["E_frac"]) for s in bsids])
                e0_b = np.array([100.0 * _flt(by_v_sid["M0"][s]["E_frac"]) for s in bsids])
                kcc_b = np.array([int(by_v_sid[v][s]["road_keep_cc"]) for s in bsids])
                kcc0_b = np.array([int(by_v_sid["M0"][s]["road_keep_cc"]) for s in bsids])
                grp_rows.append({
                    "grouping": gname, "subgroup": bval, "n_slots": len(bsids), "variant": v,
                    "E_mean_pct": round(float(e_b.mean()), 4),
                    "delta_E_pp": round(float((e_b - e0_b).mean()), 4),
                    "road_keep_cc_total": int(kcc_b.sum()),
                    "road_keep_cc_delta": int(kcc_b.sum() - kcc0_b.sum()),
                })
    _write_csv(rdir / "per-group-metrics.csv", grp_rows)

    # 5. Artifact Manifest with SHA-256 checksums for all top-level files
    manifest = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "double_annotation_kappa": kappa_info,
        "files": {},
    }
    for p in sorted(rdir.iterdir()):
        if p.is_file() and p.name != "artifact-manifest.json":
            manifest["files"][p.name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    (rdir / "artifact-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[round11.6 finalize] Wrote paired stats, summaries, and artifact-manifest.json ({len(manifest['files'])} files)!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("run_gpu")
    g.add_argument("--r42-config", type=Path, required=True)
    g.add_argument("--r11-4-config", type=Path, required=True)
    g.add_argument("--r11-6-config", type=Path, required=True)
    g.add_argument("--stage0", type=Path, required=True)
    g.add_argument("--dataset", type=Path, required=True)
    g.add_argument("--shared-manifest", type=Path, required=True)
    g.add_argument("--shared-sha256", type=str, required=True)
    g.add_argument("--model-lock", type=Path, required=True)
    g.add_argument("--model-index", type=Path, required=True)
    g.add_argument("--dense-models-dir", type=Path, required=True)
    g.add_argument("--sample", type=Path, required=True)
    g.add_argument("--r11-5-metrics-csv", type=Path, required=True)
    g.add_argument("--r11-5-s2-cache-dir", type=Path, default=None)
    g.add_argument("--cache-dir", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--slot-shard", type=str, default=None)
    g.add_argument("--cache-only", action="store_true")

    f = sub.add_parser("finalize")
    f.add_argument("--r11-6-config", type=Path, required=True)
    f.add_argument("--report-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "run_gpu":
        cmd_run_gpu(args)
    else:
        cmd_finalize(args)


if __name__ == "__main__":
    main()
