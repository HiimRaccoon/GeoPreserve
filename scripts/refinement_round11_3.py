"""Experimental Phase 5 Round 11.3 Runner & Finalizer:
Hybrid Segmentation Safety, Component Attribution & Geographic Evidence Validation.

Subcommands:
  - run_gpu  : Runs on UIT MIG 18GB (4-slot smoke or full 40 slots). Computes 2x2 dense caches
               (M2F_384sq, M2F_640ap, OF_384sq, OF_640ap), evaluates S0-S8 (CRN) + parity check
               (H0 core + S0/S1/S2/S5/S6 vs R11.2), runs Ablations A-E with mandatory Stage 2
               StreetCLIP P2 XAI, samples 480 mutually exclusive blinded points (12/slot), and
               renders blinded 3x4 1:1 sheets + S0-S8 gallery overlays.
  - finalize : Runs on local CPU after strictly blinded 480-pt annotation. Computes all source-level
               paired stats (10,000 bootstrap CI, permutation, Holm-Bonferroni, LOSO, exclusions)
               and exact Horvitz-Thompson Leak_precision & Leak_recall across R11.3, R11.2, and R11.1.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import json
import math
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label as nd_label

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
from geocera.models.depth import normalize_depth
from geocera.models.segmentation import box_mask
from geocera.randomness import child_seed
from geocera.shared import blob_for, decode_masks

from geocera.experimental.round11_0 import (
    compute_ccr_and_edge_cues,
    decompose_keep_masks,
    detect_paired_lit_shade_surfaces,
)
from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    aggregate_dense_scores_to_taxonomy,
    apply_h1_compound_correction,
    apply_h2_road_marking_refinement,
    build_ui_guard,
    holm_bonferroni,
    mask_sha256,
    paired_source_comparison,
    source_level_summary,
)
from geocera.experimental.round11_3 import (
    R11_3_ALGORITHM_VERSION,
    apply_conservative_missing_evidence_policy,
    build_road_paint_nav_guard,
    compute_ht_leak_metrics,
    find_attainable_coverage_matched_tau_add,
    fuse_stage1_with_dense_decoupled,
    load_round11_3_config,
    sample_mutually_exclusive_blinded_points,
)
from refinement_round11_2 import (
    BatchedP2StreetCLIP,
    _boundary_length_px,
    _cap_name,
    _flt,
    _read_csv,
    _render_delta_and_xai,
    _render_dense_bucket_map,
    _render_h2_marking_diag,
    _render_klr,
    _save_jpg,
    _write_csv,
)


# ---------------------------------------------------------------------------
# Dense Backbone Inference (2x2 Factorial: {M2F, OF} x {384sq, 640ap})
# ---------------------------------------------------------------------------


def _run_dense_prep_all_slots(
    prep_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    model_dir: Path,
    taxonomy_map: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    cache_dir: Path,
    eps: float,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import (
        CLIPTokenizer,
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
        OneFormerForUniversalSegmentation,
        OneFormerImageProcessor,
        OneFormerProcessor,
    )

    prep_id = str(prep_cfg["id"])
    vcache = cache_dir / prep_id
    vcache.mkdir(parents=True, exist_ok=True)
    missing = [s for s in samples if not (vcache / f"{s['sample_id']}.npz").is_file()]
    if not missing:
        print(f"[{prep_id}] 100% cache hit ({len(samples)}/{len(samples)} slots)", flush=True)
        return {
            "prep_id": prep_id, "model": prep_cfg["model"], "preprocess": prep_cfg["preprocess"],
            "inferences": 0, "cache_hits": len(samples), "wall_s": 0.0, "peak_vram_gb": 0.0,
            "official_argmax_parity": True, "input_shape_sample": "",
        }

    is_oneformer = "OneFormer" in str(model_cfg["architecture"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    img_cfg = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    if is_oneformer:
        img_cfg["repo_path"] = str(model_dir)
        if prep_cfg["preprocess"] == "matched_384sq":
            img_cfg["size"] = {"height": int(prep_cfg["size"][0]), "width": int(prep_cfg["size"][1])}
        img_proc = OneFormerImageProcessor.from_dict(img_cfg)
        tok = CLIPTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        proc = OneFormerProcessor(image_processor=img_proc, tokenizer=tok)
        model = OneFormerForUniversalSegmentation.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    else:
        if prep_cfg["preprocess"] == "matched_640ap":
            img_cfg["size"] = {
                "shortest_edge": int(prep_cfg["short_edge"]),
                "longest_edge": int(prep_cfg["max_edge"]),
            }
        proc = Mask2FormerImageProcessor.from_dict(img_cfg)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    c_num = int(model_cfg["num_labels"])
    b_idx_map = {name: idx for idx, name in enumerate(GEOCERA_DENSE_BUCKETS)}
    b_mat = torch.zeros((len(GEOCERA_DENSE_BUCKETS), c_num), dtype=torch.float32, device=device)
    for cid in range(c_num):
        glbl = str(taxonomy_map[str(cid)]["geocera_label"])
        b_mat[b_idx_map[glbl], cid] = 1.0

    parity_ok = True
    n_inf = 0
    sample_shape_str = ""
    for srow in missing:
        sid = str(srow["sample_id"])
        rgb = rgb_by_sid[sid]
        h, w = rgb.shape[:2]
        pil_im = Image.fromarray(rgb, mode="RGB")

        with torch.inference_mode():
            if is_oneformer:
                inputs = proc(images=pil_im, task_inputs=["semantic"], return_tensors="pt").to(device)
                pv_shape = tuple(int(x) for x in inputs["pixel_values"].shape)
                outputs = model(**inputs)
                cls_probs = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
                msk_probs = outputs.masks_queries_logits.sigmoid()
                seg = torch.einsum("bqc,bqhw->bchw", cls_probs, msk_probs)
                resized = F.interpolate(seg, size=(h, w), mode="bilinear", align_corners=False)[0].float()
                if n_inf == 0:
                    sample_shape_str = "x".join(str(x) for x in pv_shape)
                    off_map = proc.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu().numpy()
                    parity_ok = bool(np.array_equal(resized.argmax(dim=0).cpu().numpy(), off_map))
            else:
                inputs = proc(images=pil_im, return_tensors="pt").to(device)
                pv_shape = tuple(int(x) for x in inputs["pixel_values"].shape)
                outputs = model(**inputs)
                # Match Mask2FormerImageProcessor.post_process_semantic_segmentation for ANY input size!
                # Official Mask2Former interpolates masks_queries_logits to (384, 384) ONLY when size=384x384;
                # in general transformers 4.57 uses (384,384) hardcoded? Let's match pixel_values.shape[-2:] if non-384,
                # and verify exact parity with post_process_semantic_segmentation!
                if prep_cfg["preprocess"] == "official_384sq":
                    up_sz = (384, 384)
                else:
                    up_sz = (pv_shape[-2], pv_shape[-1])
                msk_logits = F.interpolate(outputs.masks_queries_logits, size=up_sz, mode="bilinear", align_corners=False)
                cls_probs = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
                msk_probs = msk_logits.sigmoid()
                seg = torch.einsum("bqc,bqhw->bchw", cls_probs, msk_probs)
                resized = F.interpolate(seg, size=(h, w), mode="bilinear", align_corners=False)[0].float()
                if n_inf == 0:
                    sample_shape_str = "x".join(str(x) for x in pv_shape)
                    off_map = proc.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu().numpy()
                    agree = float(np.mean(resized.argmax(dim=0).cpu().numpy() == off_map))
                    parity_ok = bool(agree == 1.0) if prep_cfg["preprocess"] == "official_384sq" else bool(agree >= 0.995)

            s_pos = resized.clamp_min(0.0)
            p_raw = s_pos / (s_pos.sum(dim=0, keepdim=True) + eps)
            raw_top2_v, raw_top2_i = torch.topk(p_raw, k=2, dim=0)
            raw_pred_t = raw_top2_i[0].to(torch.int16)
            raw_p_max_t = raw_top2_v[0]
            raw_margin_t = raw_top2_v[0] - raw_top2_v[1]
            raw_h_norm_t = (-(p_raw * (p_raw + eps).log()).sum(dim=0) / math.log(c_num)).clamp(0.0, 1.0)

            p_map = torch.einsum("bc,chw->bhw", b_mat, p_raw)
            map_top2_v, map_top2_i = torch.topk(p_map, k=2, dim=0)
            map_pred_t = map_top2_i[0].to(torch.uint8)
            map_p_max_t = map_top2_v[0]
            map_margin_t = map_top2_v[0] - map_top2_v[1]
            map_h_norm_t = (-(p_map * (p_map + eps).log()).sum(dim=0) / math.log(len(GEOCERA_DENSE_BUCKETS))).clamp(0.0, 1.0)

            agg = {
                "raw_pred": raw_pred_t.cpu().numpy(),
                "raw_p_max": raw_p_max_t.cpu().numpy(),
                "raw_margin": raw_margin_t.cpu().numpy(),
                "raw_h_norm": raw_h_norm_t.cpu().numpy(),
                "mapped_pred": map_pred_t.cpu().numpy(),
                "mapped_p_max": map_p_max_t.cpu().numpy(),
                "mapped_margin": map_margin_t.cpu().numpy(),
                "mapped_h_norm": map_h_norm_t.cpu().numpy(),
            }
            if n_inf == 0:
                ref_agg = aggregate_dense_scores_to_taxonomy(resized.cpu().numpy(), taxonomy_map, eps=eps)
                assert np.max(np.abs(agg["mapped_p_max"] - ref_agg["mapped_p_max"])) < 1e-4
                assert np.mean(agg["mapped_pred"] == ref_agg["mapped_pred"]) > 0.99999

        np.savez_compressed(
            vcache / f"{sid}.npz",
            raw_pred=agg["raw_pred"],
            raw_p_max=agg["raw_p_max"].astype(np.float16),
            raw_margin=agg["raw_margin"].astype(np.float16),
            raw_h_norm=agg["raw_h_norm"].astype(np.float16),
            mapped_pred=agg["mapped_pred"],
            mapped_p_max=agg["mapped_p_max"].astype(np.float16),
            mapped_margin=agg["mapped_margin"].astype(np.float16),
            mapped_h_norm=agg["mapped_h_norm"].astype(np.float16),
        )
        n_inf += 1
        del inputs, outputs, resized, s_pos, p_raw, p_map

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    else:
        peak_gb = 0.0
    wall_s = time.perf_counter() - t0
    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[{prep_id}] Ran {n_inf} inferences (pv={sample_shape_str}) in {wall_s:.2f}s "
        f"({wall_s/max(n_inf,1):.2f}s/img) | peak VRAM={peak_gb:.2f} GB | parity={parity_ok}",
        flush=True,
    )
    if not parity_ok and prep_cfg["preprocess"].startswith("official_"):
        raise RuntimeError(f"{prep_id}: official_argmax_parity FAILED!")
    return {
        "prep_id": prep_id, "model": prep_cfg["model"], "preprocess": prep_cfg["preprocess"],
        "inferences": n_inf, "cache_hits": len(samples) - n_inf,
        "wall_s": round(wall_s, 3), "peak_vram_gb": round(peak_gb, 3),
        "official_argmax_parity": parity_ok, "input_shape_sample": sample_shape_str,
    }


def _load_dense_agg(cache_path: Path) -> dict[str, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as zp:
        return {
            "raw_pred": zp["raw_pred"],
            "raw_p_max": zp["raw_p_max"].astype(np.float32),
            "raw_margin": zp["raw_margin"].astype(np.float32),
            "raw_h_norm": zp["raw_h_norm"].astype(np.float32),
            "mapped_pred": zp["mapped_pred"],
            "mapped_p_max": zp["mapped_p_max"].astype(np.float32),
            "mapped_margin": zp["mapped_margin"].astype(np.float32),
            "mapped_h_norm": zp["mapped_h_norm"].astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Stage 2 StreetCLIP P2 Scorer Supporting CRN vs R11.2 Parity Seed Modes
# ---------------------------------------------------------------------------


def _score_stage2_r11_3(
    scorer: BatchedP2StreetCLIP,
    rgb_x: np.ndarray,
    src_id: str,
    class_id: int,
    confuser: dict[str, Any],
    ev_cfg: dict[str, Any],
    root_seed: int,
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    excluded_ui: np.ndarray,
    base_cosine: np.ndarray,
    blur_cache: dict[str, np.ndarray],
    region_cosine_cache: dict[str, tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]],
    telemetry: dict[str, int],
    *,
    seed_mode: str = "crn_mask_identity",
    crn_stream: str = "area-control-crn",
) -> dict[str, Any]:
    """Exact Stage 2 B3+B2 StreetCLIP P2 scoring with zero-approximation deduplication.

    - `seed_mode == "crn_mask_identity"`:
        * Stage 1 original regions keep exact core `child_seed(root_seed, "area-control", [src_id, rid])`.
        * Dense-added regions (`parent_region_id.startswith("d_")`) seed from `(src_id, mask_sha256(m2))`,
          eliminating variant-name seed noise AND maximizing exact cache reuse across S3-S8 & Ablations B-E!
    - `seed_mode == "r11_2_parity"`:
        * Exact Round 11.2 seed `child_seed(root_seed, "area-control", [src_id, rid])` for exact parity check!
    """
    ex_sha = mask_sha256(excluded_ui)
    if ex_sha not in blur_cache:
        blur_cache[ex_sha] = blurred_reference(rgb_x, ev_cfg, excluded_ui)
    blurred = blur_cache[ex_sha]

    pending_imgs: list[np.ndarray] = []
    pending_meta: list[tuple[str, int, list[dict[str, Any]]]] = []
    keys_per_region: list[str] = []

    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        rid = str(r2["region_id"])
        is_dense = str(r2["parent_region_id"]).startswith("d_")
        m_sha = mask_sha256(m2)
        if r2["too_small"]:
            ckey = f"SMALL|{m_sha}|{ex_sha}"
        elif seed_mode == "crn_mask_identity" and is_dense:
            ckey = f"CRN|{m_sha}|{ex_sha}"
        else:
            ckey = f"PAR|{rid}|{m_sha}|{ex_sha}"
        keys_per_region.append(ckey)
        if ckey in region_cosine_cache:
            telemetry["region_cache_hits"] += 1
            continue
        telemetry["region_cache_misses"] += 1
        region_cosine_cache[ckey] = None  # type: ignore[assignment]
        out_r = rgb_x.copy()
        out_r[m2] = blurred[m2]
        pending_imgs.append(out_r)

        ctrl_meta = []
        if not r2["too_small"]:
            if seed_mode == "crn_mask_identity" and is_dense:
                seed = child_seed(root_seed, crn_stream, [src_id, m_sha])
            else:
                seed = child_seed(root_seed, "area-control", [src_id, rid])
            for offset in control_positions(m2, seed, int(ev_cfg["controls_max"]), excluded_ui):
                cm = shifted_mask(m2, offset)
                out_c = rgb_x.copy()
                out_c[cm] = blurred[cm]
                pending_imgs.append(out_c)
                ctrl_meta.append({"offset": list(offset), "iou": float(mask_iou(m2, cm))})
        pending_meta.append((ckey, len(ctrl_meta), ctrl_meta))

    if pending_imgs:
        cos_mat = scorer.score_images(pending_imgs)
        telemetry["streetclip_new_forwards"] += len(pending_imgs)
        pos = 0
        for ckey, n_c, ctrl_meta in pending_meta:
            c_reg = cos_mat[pos]
            c_ctrls = [cos_mat[pos + 1 + j] for j in range(n_c)]
            pos += 1 + n_c
            region_cosine_cache[ckey] = (c_reg, ctrl_meta, c_ctrls)

    cos_rows = [base_cosine]
    descs = []
    next_idx = 1
    for r2, ckey in zip(s2_rows, keys_per_region, strict=True):
        c_reg, ctrl_meta, c_ctrls = region_cosine_cache[ckey]
        r_idx = next_idx
        cos_rows.append(c_reg)
        next_idx += 1
        ctrls_with_idx = []
        for cm, cc in zip(ctrl_meta, c_ctrls, strict=True):
            ctrls_with_idx.append({**cm, "variant_index": next_idx})
            cos_rows.append(cc)
            next_idx += 1
        descs.append({**r2, "variant_index": r_idx, "controls": ctrls_with_idx})

    cos_all = np.stack(cos_rows, axis=0)
    return derive_evidence(cos_all, descs, class_id, confuser, ev_cfg)


# ---------------------------------------------------------------------------
# Blinded 3x4 Native 1:1 Contact Sheet Renderer (12 Points / Slot)
# ---------------------------------------------------------------------------


def _render_blinded_12pt_sheet(
    sid: str,
    rgb_x: np.ndarray,
    points: list[dict[str, Any]],
    crop_size: int = 192,
) -> np.ndarray:
    """Render clean BLINDED 12-point native 1:1 contact sheet:
    Top: full-frame RGB with numbered yellow circles (1..12) ONLY.
    Bottom: 3 rows x 4 columns of native 1:1 crops (192x192) with crosshair ONLY.
    ZERO variant names, ZERO strata names, ZERO masks, ZERO confidence values!
    """
    h, w = rgb_x.shape[:2]
    # Scale top overview cleanly to match 4-column crop width
    cols, rows = 4, 3
    cw = crop_size + 14
    ch = crop_size + 24
    sheet_w = cols * cw + 10
    top_w = sheet_w - 10
    top_h = int(round(top_w * float(h) / float(w)))
    sheet_h = 26 + top_h + 10 + rows * ch + 10

    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, sheet_w, 24], fill=(22, 28, 40))
    draw.text((8, 6), f"{sid} - BLINDED Round 11.3 Visual Audit (12 Native 1:1 Crops; Variants/Strata/Masks Hidden)", fill=(235, 242, 255))

    top_im = Image.fromarray(rgb_x, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)
    top_draw = ImageDraw.Draw(top_im)
    sx, sy = top_w / float(w), top_h / float(h)
    for pt in points:
        idx = int(pt["point_index"])
        tx, ty = int(round(pt["x"] * sx)), int(round(pt["y"] * sy))
        r = 6
        top_draw.ellipse([tx - r, ty - r, tx + r, ty + r], outline=(255, 235, 40), width=2)
        top_draw.rectangle([tx + 7, ty - 8, tx + 25, ty + 6], fill=(10, 14, 20))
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
        # Extract native 1:1 patch with dark padding near image borders
        patch = np.full((crop_size, crop_size, 3), 24, dtype=np.uint8)
        y0, y1 = py - half, py - half + crop_size
        x0, x1 = px - half, px - half + crop_size
        sy0, sy1 = max(0, y0), min(h, y1)
        sx0, sx1 = max(0, x0), min(w, x1)
        patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb_x[sy0:sy1, sx0:sx1]
        pim = Image.fromarray(patch, mode="RGB")
        pd = ImageDraw.Draw(pim)
        cx, cy = half, half
        # Crisp black-outlined yellow crosshair leaving center pixel visible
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


# ---------------------------------------------------------------------------
# Subcommand 1: RUN_GPU (UIT MIG 18GB — Smoke 4 Slots or Full 40 Slots)
# ---------------------------------------------------------------------------


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    # Match core Stage 2 LockedModels FP32 determinism bit-for-bit (disable TF32!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t_wall0 = time.perf_counter()
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific
    r11_3_cfg = load_round11_3_config(args.r11_3_config)
    r11_0_cfg = load_round11_3_config(args.r11_0_config)
    ev_cfg = base_cfg["evidence"]
    seg_cfg = base_cfg["segmentation"]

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
        smoke_ids = {"A08", "B02", "B03", "D01"}
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.3] SMOKE MODE on 4 high-signal slots: {sorted(smoke_ids)}", flush=True)
    else:
        samples = samples_all
        print(f"[round11.3] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load historical references for parity & cross-audit scoring
    r11_0_e1 = {r["sample_id"]: r for r in _read_csv(args.r11_0_e1_csv)}
    r11_1_pts = _read_csv(args.r11_1_e3_ann_csv)
    r11_1_pts_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in r11_1_pts:
        r11_1_pts_by_sid[row["sample_id"]].append(row)

    r11_2_pts = _read_csv(args.r11_2_blind_meta_csv)
    r11_2_pts_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in r11_2_pts:
        r11_2_pts_by_sid[row["sample_id"]].append(row)

    r11_2_reg_by_sv: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in _read_csv(args.r11_2_per_region_csv):
        r11_2_reg_by_sv[(row["sample_id"], row["variant"])][row["region_id"]] = row

    r11_2_slot_by_sv = {(r["sample_id"], r["variant"]): r for r in _read_csv(args.r11_2_per_slot_csv)}

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    blind_dir = out_dir / "blinded_audit"
    viz_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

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
        mrev = list(seg_meta.get("marking_review") or [])
        trimmed_ids = {str(m["region_id"]) for m in mrev if m.get("decision") == "road_surface_trimmed"}

        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        depth_raw = data.depth(src_id)
        depth_norm, _, _ = normalize_depth(depth_raw, base_cfg["metrics"]["depth_percentiles"])

        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "srow": srow, "src_id": src_id, "cond": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "class_id": int(score_meta["class_id"]),
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "ui_u0": ui_u0, "prot_union_h0": prot_union, "prot_seg_h0": prot_seg,
            "s1_rows": s1_rows, "s1_masks": s1_masks, "trimmed_ids": trimmed_ids,
            "s2_rows_h0": s2_rows, "s2_masks_h0": s2_masks, "score_meta_h0": score_meta,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
            "depth_norm": depth_norm,
        }

    # ------------------------------------------------------------------
    # STAGE 1 — Run 2x2 Dense Preprocesses Sequentially (1 model in VRAM!)
    # ------------------------------------------------------------------
    compute_log: list[dict[str, Any]] = []
    tmap_ade = r11_3_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r11_3_cfg["dense_fusion"]["eps"])
    for pcfg in r11_3_cfg["ablations"]["D_preprocessing_sensitivity"]["configs"]:
        mkey = str(pcfg["model"])
        mcfg = r11_3_cfg["dense_models"][mkey]
        mdir = args.dense_models_dir / str(mcfg["model_key"])
        stat = _run_dense_prep_all_slots(pcfg, mcfg, mdir, tmap_ade, samples, rgb_by_sid, cache_dir, eps)
        compute_log.append(stat)

    # ------------------------------------------------------------------
    # STAGE 2 — Mandatory StreetCLIP P2 XAI (S0-S8 CRN + Parity + Ablations A-E)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_sc0 = time.perf_counter()
    scorer = BatchedP2StreetCLIP(base_cfg, args.model_index, country_labels, batch_size=int(r11_3_cfg["stage2_xai"]["batch_size"]))

    per_slot_rows: list[dict[str, Any]] = []
    class_cov_rows: list[dict[str, Any]] = []
    region_xai_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    crn_vs_parity_rows: list[dict[str, Any]] = []
    abl_a_rows: list[dict[str, Any]] = []
    abl_b_rows: list[dict[str, Any]] = []
    abl_c_rows: list[dict[str, Any]] = []
    abl_d_rows: list[dict[str, Any]] = []
    abl_e_rows: list[dict[str, Any]] = []
    nav_ui_rows: list[dict[str, Any]] = []
    r11_3_blind_meta: list[dict[str, Any]] = []
    r11_2_audit_perms: list[dict[str, Any]] = []
    r11_1_audit_perms: list[dict[str, Any]] = []
    slot_meta: dict[str, dict[str, Any]] = {}

    parity_h0 = {"checked": 0, "klr_exact": 0, "u_max_diff": 0.0, "fresh_p2_cos_max_diff": 0.0}
    sc_tel: dict[str, dict[str, int]] = defaultdict(lambda: {"region_cache_hits": 0, "region_cache_misses": 0, "streetclip_new_forwards": 0})
    root_seed = int(base_cfg["root_seed"])
    crn_stream = str(r11_3_cfg["stage2_xai"]["crn_stream"])
    fusion_cfg = r11_3_cfg["dense_fusion"]
    min_cc_px = int(fusion_cfg["min_new_cc_pixels"])
    nav_guard_cfg = r11_3_cfg["ablations"]["E_geographic_protection_guard"]["road_paint_nav_guard"]

    for s_idx, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x = b["rgb_x"]
        h, w = rgb_x.shape[:2]
        cond, group, country, src_id = b["cond"], b["group"], b["country"], b["src_id"]

        ui_info = build_ui_guard(b["ui_u0"], r11_3_cfg["e0_ui_guard"])
        u0, u_extra, u_guard = ui_info["u0"], ui_info["u_extra"], ui_info["u_guard"]
        non_ui_guard = ~u_guard
        a_guard = float(max(int(non_ui_guard.sum()), 1))

        # Shadow proxies on Original X
        cues = compute_ccr_and_edge_cues(rgb_x, b["depth_norm"], b["s1_rows"], b["s1_masks"], u_guard, r11_0_cfg["e3_ccr_edge_audit"])
        sh_edges = cues["shadow_edge_all"] & non_ui_guard
        e1_h0 = decompose_keep_masks(
            permissions(b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], "B3", cond),
            u0, b["prot_seg_h0"], b["s1_rows"], b["s1_masks"], b["s2_rows_h0"], b["s2_masks_h0"], cond, "B3",
        )
        p_surf = detect_paired_lit_shade_surfaces(
            rgb_x, b["depth_norm"], b["s1_rows"], b["s1_masks"], u0, b["prot_seg_h0"],
            cues, e1_h0, r11_0_cfg["e4_physical_relighting"],
        )
        paired_sh_int = p_surf["shadow_interior"] & non_ui_guard

        # Original Stage 1 T1 & PV masks (for strict retention telemetry)
        orig_t1_raw = (b["prot_seg_h0"] & (~u0)) & non_ui_guard
        orig_pv = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            if str(rr["semantic_label"]) in {"car", "bus", "truck", "motorcycle", "pedestrian"}:
                orig_pv |= mm
        orig_pv &= non_ui_guard

        # Seed per-slot cosine cache from H0 Stage 2 cosines
        u0_sha = mask_sha256(u0)
        cached_cos_h0 = b["cached_cosines_h0"]
        base_cos = cached_cos_h0[0]
        if s_idx < 4:
            fresh_c0 = scorer.score_images([rgb_x])[0]
            parity_h0["fresh_p2_cos_max_diff"] = max(parity_h0["fresh_p2_cos_max_diff"], float(np.abs(fresh_c0 - base_cos).max()))

        blur_cache: dict[str, np.ndarray] = {}
        reg_cos_cache: dict[str, tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]] = {}
        for r2, m2 in zip(b["s2_rows_h0"], b["s2_masks_h0"], strict=True):
            rid = str(r2["region_id"])
            m_sha = mask_sha256(m2)
            ckey = f"SMALL|{m_sha}|{u0_sha}" if r2["too_small"] else f"PAR|{rid}|{m_sha}|{u0_sha}"
            v_idx = int(r2["variant_index"])
            c_meta = [] if r2["too_small"] else [{"offset": list(it["offset"]), "iou": float(it["iou"])} for it in r2["controls"]]
            c_vecs = [] if r2["too_small"] else [cached_cos_h0[int(it["variant_index"])] for it in r2["controls"]]
            reg_cos_cache[ckey] = (cached_cos_h0[v_idx], c_meta, c_vecs)

        # Build deterministic Stage 1 bases: H0(S0), H1(S1), H1+H2a(S7/S8 base), H1+H2a+H2b(S2/S5/S6 base)
        h1_st = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r11_3_cfg["h1_compound_correction"])
        h2a_st = apply_h2_road_marking_refinement(
            h1_st["rows"], h1_st["masks"], rgb_x, seg_cfg, r11_3_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=True, enable_h2b=False,
        )
        h2_st = apply_h2_road_marking_refinement(
            h1_st["rows"], h1_st["masks"], rgb_x, seg_cfg, r11_3_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=True, enable_h2b=True,
        )

        # Load all 4 dense caches (M2F_384sq, M2F_640ap, OF_384sq, OF_640ap)
        daggs = {
            pid: _load_dense_agg(cache_dir / pid / f"{sid}.npz")
            for pid in ("M2F_384sq", "M2F_640ap", "OF_384sq", "OF_640ap")
        }

        # General photometric road-paint / nav-chevron diagnostic proxy on lower-half road/sidewalk union
        # (used BOTH for nav-UI leakage telemetry AND Ablation E general guard!)
        rs_proxy_mask = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(h1_st["rows"], h1_st["masks"], strict=True):
            if str(rr["semantic_label"]) in {"road", "sidewalk"}:
                rs_proxy_mask |= mm
        rs_proxy_mask |= (daggs["M2F_384sq"]["mapped_pred"] == GEOCERA_DENSE_BUCKETS.index("road"))
        rs_proxy_mask |= (daggs["OF_640ap"]["mapped_pred"] == GEOCERA_DENSE_BUCKETS.index("road"))
        rs_proxy_mask |= (daggs["M2F_384sq"]["mapped_pred"] == GEOCERA_DENSE_BUCKETS.index("sidewalk"))
        rs_proxy_mask |= (daggs["OF_640ap"]["mapped_pred"] == GEOCERA_DENSE_BUCKETS.index("sidewalk"))
        rs_proxy_mask &= non_ui_guard
        paint_nav = build_road_paint_nav_guard(rgb_x, rs_proxy_mask, nav_guard_cfg)

        # Track caps_b3 for every variant & ablation for unified audit scoring!
        all_caps: dict[str, np.ndarray] = {}
        main_res: dict[str, dict[str, Any]] = {}

        def _eval_config(
            vkey: str,
            s1_r: list[dict[str, Any]],
            s1_m: np.ndarray,
            prot_seg_v: np.ndarray,
            ui_v: np.ndarray,
            *,
            seed_mode: str = "crn_mask_identity",
            m_add_acc: np.ndarray | None = None,
            m_guard_v: np.ndarray | None = None,
            m_guard_s1_edit: np.ndarray | None = None,
            m_add_tiny_drop: int = 0,
            extra_meta: dict[str, Any] | None = None,
            record_main: bool = False,
        ) -> dict[str, Any]:
            m_g = m_guard_v if m_guard_v is not None else np.zeros((h, w), dtype=bool)
            prot_u = ui_v | prot_seg_v | m_g
            s2_r, s2_m = scoring_regions(s1_r, s1_m, prot_u, ev_cfg)
            sc_out = _score_stage2_r11_3(
                scorer, rgb_x, src_id, b["class_id"], b["confuser"], ev_cfg, root_seed,
                s2_r, s2_m, ui_v, base_cos, blur_cache, reg_cos_cache, sc_tel[vkey],
                seed_mode=seed_mode, crn_stream=crn_stream,
            )
            scored_rows = sc_out["regions"]
            caps_b3 = permissions(scored_rows, s2_m, prot_u, "B3", cond)
            caps_b2 = permissions(scored_rows, s2_m, prot_u, "B2", cond)

            sem_edit_pre = np.zeros((h, w), dtype=bool)
            for m2 in s2_m:
                sem_edit_pre |= m2
            sem_edit_pre &= non_ui_guard

            s1_non_scene = np.zeros((h, w), dtype=bool)
            k_sem_m = np.zeros((h, w), dtype=bool)
            for rr, mm in zip(s1_r, s1_m, strict=True):
                if rr["tier"] == "scene":
                    continue
                s1_non_scene |= mm
                if rr["tier"] in {"T2", "T3"} and str(rr["semantic_label"]) in {"mountain", "soil"}:
                    k_sem_m |= mm
            k_sem_m &= non_ui_guard & (~prot_u)
            k_xai_m = sem_edit_pre & (caps_b3 == KEEP)
            unseg_m = non_ui_guard & (~prot_u) & (~s1_non_scene)

            r_sky = np.zeros((h, w), dtype=bool)
            r_road = np.zeros((h, w), dtype=bool)
            r_sidewalk = np.zeros((h, w), dtype=bool)
            cls_post_px: dict[str, int] = defaultdict(int)
            cls_pre_px: dict[str, int] = defaultdict(int)
            for r2, m2 in zip(scored_rows, s2_m, strict=True):
                lbl = str(r2["semantic_label"])
                mn = m2 & non_ui_guard
                cls_pre_px[lbl] += int(mn.sum())
                perm = r2["permissions"][cond]["B3"]
                if perm in {"light_only", "inpaint"}:
                    cls_post_px[lbl] += int(mn.sum())
                    if perm == "inpaint":
                        if lbl in SKY:
                            r_sky |= mn
                        elif lbl == "road":
                            r_road |= mn
                        elif lbl == "sidewalk":
                            r_sidewalk |= mn

            l_m = (caps_b3 == CAP_LIGHT) & non_ui_guard
            r_m = (caps_b3 == INPAINT) & non_ui_guard
            lr_m = l_m | r_m
            lr_b2 = ((caps_b2 == CAP_LIGHT) | (caps_b2 == INPAINT)) & non_ui_guard

            ref_caps = main_res["S0"]["caps_b3"] if "S0" in main_res else caps_b3
            ref_lr_px = float(((ref_caps != KEEP) & non_ui_guard).sum())
            k_to_l = (ref_caps == KEEP) & l_m
            k_to_r = (ref_caps == KEEP) & r_m
            l_to_k = (ref_caps == CAP_LIGHT) & (caps_b3 == KEEP) & non_ui_guard
            r_to_k = (ref_caps == INPAINT) & (caps_b3 == KEEP) & non_ui_guard

            if m_add_acc is not None and (m_add_acc & non_ui_guard).any():
                ma = m_add_acc & non_ui_guard
                xai_ret = float((ma & lr_m).sum()) / float(ma.sum())
                m_add_rej = ma & (~lr_m)
                m_add_px = int(ma.sum())
                m_add_net_px = int((ma & lr_m).sum())
            else:
                xai_ret = float("nan")
                m_add_rej = np.zeros((h, w), dtype=bool)
                m_add_px = 0
                m_add_net_px = 0

            orig_t1_ret = float((orig_t1_raw & (caps_b3 == KEEP)).sum()) / max(float(orig_t1_raw.sum()), 1.0) if orig_t1_raw.any() else 1.0
            orig_pv_ret = float((orig_pv & (caps_b3 == KEEP)).sum()) / max(float(orig_pv.sum()), 1.0) if orig_pv.any() else 1.0
            ui_err_px = int((u_guard & (caps_b3 != KEEP)).sum()) if np.array_equal(ui_v, u_guard) else int((u0 & (caps_b3 != KEEP)).sum())

            # Nav-white & colored-paint proxy exposure inside L & R
            nw = paint_nav["nav_white_mask"]
            cp = paint_nav["colored_paint_mask"]
            nav_open_L = int((nw & l_m).sum())
            nav_open_R = int((nw & r_m).sum())
            col_open_L = int((cp & l_m).sum())
            col_open_R = int((cp & r_m).sum())

            edit_perim = _boundary_length_px(lr_m)
            if lr_m.any():
                ccl, ccn = nd_label(lr_m)
                edit_cc = int(ccn)
                lcr_edit = float(np.bincount(ccl.ravel())[1:].max()) / float(lr_m.sum())
            else:
                edit_cc = 0
                lcr_edit = 0.0

            t1_mark_cc = 0
            for rr, mm in zip(s1_r, s1_m, strict=True):
                if rr["tier"] == "T1" and str(rr["semantic_label"]) in {"road marking", "lane marking", "unknown:road"} and mm.any():
                    _, cn = nd_label(mm, structure=np.ones((3, 3), dtype=np.int8))
                    t1_mark_cc += int(cn)

            n_valid_u = sum(1 for r2 in scored_rows if r2["B3"]["u"] is not None)
            n_ts = sum(1 for r2 in scored_rows if r2["too_small"])
            n_ins = sum(1 for r2 in scored_rows if (not r2["too_small"]) and r2["B3"]["u"] is None)
            n_dense_valid = sum(1 for r2 in scored_rows if str(r2["parent_region_id"]).startswith("d_") and r2["B3"]["u"] is not None)
            n_dense_missing = sum(1 for r2 in scored_rows if str(r2["parent_region_id"]).startswith("d_") and r2["B3"]["u"] is None)

            sh_cov = float((sh_edges & lr_m).sum()) / max(float(sh_edges.sum()), 1.0) if sh_edges.any() else float("nan")
            ps_cov = float((paired_sh_int & lr_m).sum()) / max(float(paired_sh_int.sum()), 1.0) if paired_sh_int.any() else float("nan")

            rec: dict[str, Any] = {
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "variant": vkey, "seed_mode": seed_mode,
                "denom_non_ui_guard_px": int(a_guard),
                "C_pre_frac": float(sem_edit_pre.sum()) / a_guard,
                "C_post_B3_frac": float(lr_m.sum()) / a_guard,
                "C_post_B2_frac": float(lr_b2.sum()) / a_guard,
                "L_frac": float(l_m.sum()) / a_guard,
                "R_frac": float(r_m.sum()) / a_guard,
                "R_sky_frac": float(r_sky.sum()) / a_guard,
                "R_road_frac": float(r_road.sum()) / a_guard,
                "R_sidewalk_frac": float(r_sidewalk.sum()) / a_guard,
                "K_unseg_frac": float(unseg_m.sum()) / a_guard,
                "K_semantic_frac": float(k_sem_m.sum()) / a_guard,
                "K_xai_frac": float(k_xai_m.sum()) / a_guard,
                "K_to_L_frac": float(k_to_l.sum()) / a_guard,
                "K_to_R_frac": float(k_to_r.sum()) / a_guard,
                "L_to_K_frac": float(l_to_k.sum()) / a_guard,
                "R_to_K_frac": float(r_to_k.sum()) / a_guard,
                "net_delta_vs_S0_frac": (float(lr_m.sum()) - ref_lr_px) / a_guard,
                "M_add_gross_frac": float(m_add_px) / a_guard,
                "M_add_net_frac": float(m_add_net_px) / a_guard,
                "M_add_tiny_dropped_px": m_add_tiny_drop,
                "M_guard_total_frac": float((m_g & non_ui_guard).sum()) / a_guard,
                "M_guard_in_s1_edit_frac": float((m_guard_s1_edit & non_ui_guard).sum()) / a_guard if m_guard_s1_edit is not None else 0.0,
                "XAI_retention_M_add": xai_ret,
                "XAI_rejection_M_add_frac": float(m_add_rej.sum()) / a_guard,
                "orig_T1_retained_frac": orig_t1_ret,
                "orig_PV_retained_frac": orig_pv_ret,
                "ui_error_px": ui_err_px,
                "nav_white_open_L_px": nav_open_L,
                "nav_white_open_R_px": nav_open_R,
                "colored_paint_open_L_px": col_open_L,
                "colored_paint_open_R_px": col_open_R,
                "shadow_edge_editable_frac": sh_cov,
                "paired_shade_editable_frac": ps_cov,
                "n_s2_regions": len(scored_rows),
                "n_s2_valid_u": n_valid_u,
                "n_s2_too_small": n_ts,
                "n_s2_insuff_controls": n_ins,
                "n_dense_valid_u": n_dense_valid,
                "n_dense_missing_u": n_dense_missing,
                "edit_cc_count": edit_cc,
                "edit_largest_cc_ratio": lcr_edit,
                "edit_boundary_px": edit_perim,
                "t1_marking_cc_count": t1_mark_cc,
            }
            if extra_meta:
                rec.update(extra_meta)

            if record_main:
                per_slot_rows.append(rec)
                for lbl in sorted(EDITABLE):
                    class_cov_rows.append({
                        "sample_id": sid, "condition": cond, "group": group, "variant": vkey,
                        "semantic_label": lbl,
                        "pre_xai_frac": cls_pre_px[lbl] / a_guard,
                        "post_xai_frac": cls_post_px[lbl] / a_guard,
                    })
                for r2 in scored_rows:
                    region_xai_rows.append({
                        "sample_id": sid, "condition": cond, "variant": vkey,
                        "region_id": r2["region_id"], "parent_region_id": r2["parent_region_id"],
                        "semantic_label": r2["semantic_label"],
                        "is_dense_added": str(r2["parent_region_id"]).startswith("d_"),
                        "area_fraction": r2["area_fraction"], "too_small": r2["too_small"],
                        "u_b3": r2["B3"]["u"], "u_b2": r2["B2"]["u"],
                        "perm_b3": r2["permissions"][cond]["B3"],
                        "perm_b2": r2["permissions"][cond]["B2"],
                    })

            return {
                "rec": rec, "caps_b3": caps_b3, "prot_u": prot_u,
                "k_sem": k_sem_m, "k_xai": k_xai_m, "unseg": unseg_m,
                "k_to_l": k_to_l, "k_to_r": k_to_r, "lr_to_k": l_to_k | r_to_k,
                "m_add_rej": m_add_rej, "m_guard": m_g, "sem_edit_pre": sem_edit_pre,
                "s2_rows": scored_rows, "s2_masks": s2_m,
            }

        # ------------------------------------------------------------------
        # 0. Core H0 (U0) Pixel-Wise Parity Check
        # ------------------------------------------------------------------
        res_h0 = _eval_config("H0_core", b["s1_rows"], b["s1_masks"], b["prot_seg_h0"], u0, seed_mode="r11_2_parity")
        ref11 = r11_0_e1[sid]
        parity_h0["checked"] += 1
        k0, l0, r0 = int((res_h0["caps_b3"] == KEEP).sum()), int((res_h0["caps_b3"] == CAP_LIGHT).sum()), int((res_h0["caps_b3"] == INPAINT).sum())
        if k0 == int(ref11["K_px"]) and l0 == int(ref11["L_px"]) and r0 == int(ref11["R_px"]):
            parity_h0["klr_exact"] += 1
        else:
            raise RuntimeError(f"H0 pixel-wise K/L/R parity failed on {sid}: ({k0},{l0},{r0}) vs ({ref11['K_px']},{ref11['L_px']},{ref11['R_px']})")
        for rn, ro in zip(res_h0["s2_rows"], b["s2_rows_h0"], strict=True):
            if rn["B3"]["u"] is not None and ro["B3"]["u"] is not None:
                parity_h0["u_max_diff"] = max(parity_h0["u_max_diff"], abs(float(rn["B3"]["u"]) - float(ro["B3"]["u"])))

        # ------------------------------------------------------------------
        # 1. Main Matrix S0-S8 (CRN Mode — Clean Common Random Numbers!)
        # ------------------------------------------------------------------
        main_res["S0"] = _eval_config("S0", b["s1_rows"], b["s1_masks"], b["prot_seg_h0"], u_guard, record_main=True)
        main_res["S1"] = _eval_config("S1", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, record_main=True)
        main_res["S2"] = _eval_config("S2", h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], u_guard, record_main=True)

        # S3..S8 dense variants
        dense_specs = [
            ("S3", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], daggs["M2F_384sq"], "s3"),
            ("S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], daggs["OF_640ap"],  "s4"),
            ("S5", h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], daggs["M2F_384sq"], "h5"),
            ("S6", h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], daggs["OF_640ap"],  "h6"),
            ("S7", h2a_st["rows"], h2a_st["masks"], h2a_st["protected_seg"], daggs["M2F_384sq"], "s7"),
            ("S8", h2a_st["rows"], h2a_st["masks"], h2a_st["protected_seg"], daggs["OF_640ap"],  "s8"),
        ]
        fused_main: dict[str, dict[str, Any]] = {}
        for vk, s1r, s1m, pseg, dagg, pfx in dense_specs:
            f = fuse_stage1_with_dense_decoupled(
                vk, s1r, s1m, pseg, u_guard, dagg,
                tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                region_id_prefix=pfx,
            )
            fused_main[vk] = f
            main_res[vk] = _eval_config(
                vk, f["rows"], f["masks"], pseg, u_guard,
                m_add_acc=f["m_add_accepted"], m_guard_v=f["total_guard"],
                m_guard_s1_edit=f["m_guard_in_s1_edit"], m_add_tiny_drop=f["m_add_dropped_tiny_px"],
                record_main=True,
            )

        for vk in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            all_caps[vk] = main_res[vk]["caps_b3"]

        # ------------------------------------------------------------------
        # 2. Exact Round 11.2 Parity Verification (S0/S1/S2/S5/S6 in r11_2_parity mode)
        #    + CRN vs Parity Seed Sensitivity on S5 & S6!
        # ------------------------------------------------------------------
        parity_checks = [
            ("S0", "H0_Guard", main_res["S0"]),
            ("S1", "H1", main_res["S1"]),
            ("S2", "H2", main_res["S2"]),
        ]
        for vk, r11_2_name, pseg in [("S5", "H5", h2_st["protected_seg"]), ("S6", "H6", h2_st["protected_seg"])]:
            f = fused_main[vk]
            p_res = _eval_config(
                f"{vk}_parity", f["rows"], f["masks"], pseg, u_guard,
                seed_mode="r11_2_parity",
                m_add_acc=f["m_add_accepted"], m_guard_v=f["total_guard"],
                m_guard_s1_edit=f["m_guard_in_s1_edit"], m_add_tiny_drop=f["m_add_dropped_tiny_px"],
                record_main=False,
            )
            all_caps[f"{vk}_parity"] = p_res["caps_b3"]
            parity_checks.append((vk, r11_2_name, p_res))

            # Compare CRN vs R11.2 Parity on identical masks!
            crn_r = main_res[vk]
            px_diff = int(((crn_r["caps_b3"] != p_res["caps_b3"]) & non_ui_guard).sum())
            u_diffs = []
            reg_flips = 0
            p_by_id = {r["region_id"]: r for r in p_res["s2_rows"]}
            for rc in crn_r["s2_rows"]:
                rp = p_by_id.get(rc["region_id"])
                if rp is None:
                    continue
                if rc["permissions"][cond]["B3"] != rp["permissions"][cond]["B3"]:
                    reg_flips += 1
                if rc["B3"]["u"] is not None and rp["B3"]["u"] is not None:
                    u_diffs.append(abs(float(rc["B3"]["u"]) - float(rp["B3"]["u"])))
            crn_vs_parity_rows.append({
                "sample_id": sid, "condition": cond, "variant": vk,
                "crn_C_post_B3_frac": crn_r["rec"]["C_post_B3_frac"],
                "parity_C_post_B3_frac": p_res["rec"]["C_post_B3_frac"],
                "delta_C_post_B3_frac": crn_r["rec"]["C_post_B3_frac"] - p_res["rec"]["C_post_B3_frac"],
                "pixel_klr_diff_px": px_diff,
                "pixel_klr_diff_frac": px_diff / a_guard,
                "n_region_perm_flips": reg_flips,
                "max_abs_du_b3": max(u_diffs) if u_diffs else 0.0,
                "mean_abs_du_b3": float(np.mean(u_diffs)) if u_diffs else 0.0,
            })

        for vk, r11_2_v, res_p in parity_checks:
            ref_regs = r11_2_reg_by_sv.get((sid, r11_2_v), {})
            cur_regs = {r["region_id"]: r for r in res_p["s2_rows"]}
            rid_exact = (set(ref_regs.keys()) == set(cur_regs.keys()))
            perm_b3_mism = 0
            perm_b2_mism = 0
            miss_ev_mism = 0
            max_du_b3 = 0.0
            max_du_b2 = 0.0
            for rid, r_ref in ref_regs.items():
                r_cur = cur_regs.get(rid)
                if r_cur is None:
                    continue
                if r_cur["permissions"][cond]["B3"] != r_ref["perm_b3"]:
                    perm_b3_mism += 1
                if r_cur["permissions"][cond]["B2"] != r_ref["perm_b2"]:
                    perm_b2_mism += 1
                ref_u3 = _flt(r_ref["u_b3"])
                cur_u3 = float(r_cur["B3"]["u"]) if r_cur["B3"]["u"] is not None else float("nan")
                if math.isfinite(ref_u3) != math.isfinite(cur_u3):
                    miss_ev_mism += 1
                elif math.isfinite(ref_u3):
                    max_du_b3 = max(max_du_b3, abs(cur_u3 - ref_u3))
                ref_u2 = _flt(r_ref["u_b2"])
                cur_u2 = float(r_cur["B2"]["u"]) if r_cur["B2"]["u"] is not None else float("nan")
                if math.isfinite(ref_u2) and math.isfinite(cur_u2):
                    max_du_b2 = max(max_du_b2, abs(cur_u2 - ref_u2))

            # Point-wise check against R11.2 320-pt meta (8 pts/slot)
            pt_col = "h0_guard_perm" if r11_2_v == "H0_Guard" else f"{r11_2_v}_perm"
            pt_mism = 0
            for pt in r11_2_pts_by_sid.get(sid, []):
                px, py = int(pt["x"]), int(pt["y"])
                if _cap_name(res_p["caps_b3"][py, px]) != pt[pt_col]:
                    pt_mism += 1
            ref_slot = r11_2_slot_by_sv.get((sid, r11_2_v), {})
            dc_b3 = abs(res_p["rec"]["C_post_B3_frac"] - _flt(ref_slot.get("C_post_B3_frac", "nan")))
            parity_rows.append({
                "sample_id": sid, "variant": vk, "r11_2_ref": r11_2_v,
                "region_id_set_exact": rid_exact,
                "n_regions_ref": len(ref_regs), "n_regions_cur": len(cur_regs),
                "perm_b3_mismatches": perm_b3_mism, "perm_b2_mismatches": perm_b2_mism,
                "missing_ev_mismatches": miss_ev_mism,
                "max_abs_du_b3": max_du_b3, "max_abs_du_b2": max_du_b2,
                "r11_2_point_perm_mismatches": pt_mism,
                "abs_delta_C_post_B3": dc_b3,
            })

        # ------------------------------------------------------------------
        # 3. Ablation A — Missing-Evidence Safety (Conservative Dense Keep, 0 GPU!)
        # ------------------------------------------------------------------
        for vk in ("S3", "S4", "S5", "S6", "S7", "S8"):
            vr = main_res[vk]
            cons = apply_conservative_missing_evidence_policy(vr["s2_rows"], vr["s2_masks"], vr["prot_u"], cond)
            c_caps = cons["caps_b3_cons"]
            all_caps[f"{vk}_cons"] = c_caps
            cl_m = (c_caps == CAP_LIGHT) & non_ui_guard
            cr_m = (c_caps == INPAINT) & non_ui_guard
            clr_m = cl_m | cr_m
            abl_a_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "variant": vk,
                "orig_C_post_B3_frac": vr["rec"]["C_post_B3_frac"],
                "cons_C_post_B3_frac": float(clr_m.sum()) / a_guard,
                "delta_C_post_B3_frac": float(clr_m.sum()) / a_guard - vr["rec"]["C_post_B3_frac"],
                "orig_L_frac": vr["rec"]["L_frac"],
                "cons_L_frac": float(cl_m.sum()) / a_guard,
                "orig_R_frac": vr["rec"]["R_frac"],
                "cons_R_frac": float(cr_m.sum()) / a_guard,
                "n_locked_dense_regions": cons["n_locked_regions"],
                "n_locked_too_small": cons["n_locked_too_small"],
                "n_locked_insuff_controls": cons["n_locked_insuff"],
                "locked_px": cons["locked_px"],
                "locked_frac_non_ui": float(cons["locked_px"]) / a_guard,
                "locked_median_area_px": float(np.median(cons["locked_areas"])) if cons["locked_areas"] else 0.0,
                "locked_max_area_px": max(cons["locked_areas"]) if cons["locked_areas"] else 0,
            })

        # ------------------------------------------------------------------
        # 4. Ablation B — Decoupled Confidence Thresholds OFAT on S3 & S4
        # ------------------------------------------------------------------
        for base_v, dagg in [("S3", daggs["M2F_384sq"]), ("S4", daggs["OF_640ap"])]:
            ofat_pts = [
                ("baseline_70_70", 0.70, 0.70),
                ("tau_add_50", 0.50, 0.70),
                ("tau_add_90", 0.90, 0.70),
                ("tau_guard_50", 0.70, 0.50),
                ("tau_guard_90", 0.70, 0.90),
            ]
            for tag, ta, tg in ofat_pts:
                ck = f"{base_v}_{tag}"
                if tag == "baseline_70_70":
                    vr = main_res[base_v]
                    all_caps[ck] = vr["caps_b3"]
                else:
                    f = fuse_stage1_with_dense_decoupled(
                        ck, h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, dagg,
                        tau_add=ta, tau_guard=tg, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                    )
                    vr = _eval_config(
                        ck, f["rows"], f["masks"], b["prot_seg_h0"], u_guard,
                        m_add_acc=f["m_add_accepted"], m_guard_v=f["total_guard"],
                        m_guard_s1_edit=f["m_guard_in_s1_edit"], m_add_tiny_drop=f["m_add_dropped_tiny_px"],
                        extra_meta={"base_variant": base_v, "ofat_tag": tag, "tau_add": ta, "tau_guard": tg},
                    )
                    all_caps[ck] = vr["caps_b3"]
                abl_b_rows.append({
                    **vr["rec"], "base_variant": base_v, "ofat_tag": tag, "tau_add": ta, "tau_guard": tg,
                })

        # ------------------------------------------------------------------
        # 5. Ablation C — True Attainable Post-CC Coverage-Matched (S3/S4 & S5/S6)
        # ------------------------------------------------------------------
        for pair_name, va, vb, s1r, s1m, pseg in [
            ("S3_vs_S4_noH2", "S3", "S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"]),
            ("S5_vs_S6_withH2", "S5", "S6", h2_st["rows"], h2_st["masks"], h2_st["protected_seg"]),
        ]:
            fa, fb = fused_main[va], fused_main[vb]
            acc_a = int((fa["m_add_accepted"] & non_ui_guard).sum())
            acc_b = int((fb["m_add_accepted"] & non_ui_guard).sum())
            target_px = min(acc_a, acc_b)
            u_dom = fa["u_unseg"]
            p_ex = fa["p_existing"]

            for vcur, dagg in [(va, daggs["M2F_384sq"]), (vb, daggs["OF_640ap"])]:
                cm_key = f"CM_{pair_name}_{vcur}"
                if (vcur == va and acc_a == target_px) or (vcur == vb and acc_b == target_px):
                    mtau = 0.70
                    vr = main_res[vcur]
                    realized_px = target_px
                    res_px = 0
                    res_rel = 0.0
                    max_att = target_px
                    all_caps[cm_key] = vr["caps_b3"]
                else:
                    bm = find_attainable_coverage_matched_tau_add(
                        dagg, u_dom, p_ex, target_px, min_cc_px=min_cc_px, tau_guard=0.70, steps=24,
                    )
                    mtau = bm["matched_tau_add"]
                    max_att = bm["max_attainable_px"]
                    f_cm = fuse_stage1_with_dense_decoupled(
                        cm_key, s1r, s1m, pseg, u_guard, dagg,
                        tau_add=mtau, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                    )
                    realized_px = int((f_cm["m_add_accepted"] & non_ui_guard).sum())
                    res_px = realized_px - target_px
                    res_rel = float(res_px) / float(max(target_px, 1))
                    vr = _eval_config(
                        cm_key, f_cm["rows"], f_cm["masks"], pseg, u_guard,
                        m_add_acc=f_cm["m_add_accepted"], m_guard_v=f_cm["total_guard"],
                        m_guard_s1_edit=f_cm["m_guard_in_s1_edit"], m_add_tiny_drop=f_cm["m_add_dropped_tiny_px"],
                    )
                    all_caps[cm_key] = vr["caps_b3"]

                abl_c_rows.append({
                    **vr["rec"],
                    "pair_name": pair_name, "backbone_variant": vcur,
                    "target_accepted_px": target_px,
                    "realized_accepted_px": realized_px,
                    "residual_mismatch_px": res_px,
                    "residual_mismatch_rel": res_rel,
                    "matched_tau_add": mtau,
                    "max_attainable_px": max_att,
                })

        # ------------------------------------------------------------------
        # 6. Ablation D — 2x2 Preprocessing Sensitivity on H1 Base
        # ------------------------------------------------------------------
        prep_res_by_id: dict[str, dict[str, Any]] = {}
        for pcfg in r11_3_cfg["ablations"]["D_preprocessing_sensitivity"]["configs"]:
            pid = str(pcfg["id"])
            dk = f"D_{pid}"
            if pid == "M2F_384sq":
                vr = main_res["S3"]
            elif pid == "OF_640ap":
                vr = main_res["S4"]
            else:
                f_d = fuse_stage1_with_dense_decoupled(
                    dk, h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, daggs[pid],
                    tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                )
                vr = _eval_config(
                    dk, f_d["rows"], f_d["masks"], b["prot_seg_h0"], u_guard,
                    m_add_acc=f_d["m_add_accepted"], m_guard_v=f_d["total_guard"],
                    m_guard_s1_edit=f_d["m_guard_in_s1_edit"], m_add_tiny_drop=f_d["m_add_dropped_tiny_px"],
                )
            all_caps[dk] = vr["caps_b3"]
            prep_res_by_id[pid] = vr
            abl_d_rows.append({
                **vr["rec"], "prep_id": pid, "model": pcfg["model"], "preprocess": pcfg["preprocess"],
            })

        # ------------------------------------------------------------------
        # 7. Ablation E — Diagnostic General-Rule Protection Guard (Separate!)
        # ------------------------------------------------------------------
        for base_v, s1r, s1m, pseg, dagg in [
            ("S3", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], daggs["M2F_384sq"]),
            ("S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], daggs["OF_640ap"]),
            ("S7", h2a_st["rows"], h2a_st["masks"], h2a_st["protected_seg"], daggs["M2F_384sq"]),
            ("S8", h2a_st["rows"], h2a_st["masks"], h2a_st["protected_seg"], daggs["OF_640ap"]),
        ]:
            ek = f"{base_v}_Gdiag"
            f_e = fuse_stage1_with_dense_decoupled(
                ek, s1r, s1m, pseg, u_guard, dagg,
                tau_add=0.70, tau_guard=0.50, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg,
                extra_guard_mask=paint_nav["combined_guard"],
            )
            vr_e = _eval_config(
                ek, f_e["rows"], f_e["masks"], pseg, u_guard,
                m_add_acc=f_e["m_add_accepted"], m_guard_v=f_e["total_guard"],
                m_guard_s1_edit=f_e["m_guard_in_s1_edit"], m_add_tiny_drop=f_e["m_add_dropped_tiny_px"],
            )
            # Apply conservative missing-evidence on top of G_diag!
            cons_e = apply_conservative_missing_evidence_policy(vr_e["s2_rows"], vr_e["s2_masks"], vr_e["prot_u"], cond)
            caps_e = cons_e["caps_b3_cons"]
            all_caps[ek] = caps_e
            el_m = (caps_e == CAP_LIGHT) & non_ui_guard
            er_m = (caps_e == INPAINT) & non_ui_guard
            elr_m = el_m | er_m
            abl_e_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "base_variant": base_v, "variant": ek,
                "base_C_post_B3_frac": main_res[base_v]["rec"]["C_post_B3_frac"],
                "gdiag_C_post_B3_frac": float(elr_m.sum()) / a_guard,
                "delta_C_post_B3_frac": float(elr_m.sum()) / a_guard - main_res[base_v]["rec"]["C_post_B3_frac"],
                "gdiag_L_frac": float(el_m.sum()) / a_guard,
                "gdiag_R_frac": float(er_m.sum()) / a_guard,
                "extra_paint_nav_guard_px": int(f_e["extra_guard"].sum()),
                "dense_m_guard_px": int(f_e["m_guard"].sum()),
                "cons_locked_missing_u_px": cons_e["locked_px"],
                "nav_white_open_L_px": int((paint_nav["nav_white_mask"] & el_m).sum()),
                "nav_white_open_R_px": int((paint_nav["nav_white_mask"] & er_m).sum()),
                "colored_paint_open_L_px": int((paint_nav["colored_paint_mask"] & el_m).sum()),
                "colored_paint_open_R_px": int((paint_nav["colored_paint_mask"] & er_m).sum()),
            })

        # ------------------------------------------------------------------
        # 8. Sample 12 Mutually Exclusive Blinded Points (480 Total) & Record All Audit Perms!
        # ------------------------------------------------------------------
        new_k_to_r = np.zeros((h, w), dtype=bool)
        new_k_to_l = np.zeros((h, w), dtype=bool)
        new_m_guard = np.zeros((h, w), dtype=bool)
        for vk in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            new_k_to_r |= main_res[vk]["k_to_r"]
            new_k_to_l |= main_res[vk]["k_to_l"]
            new_m_guard |= main_res[vk]["m_guard"]
        bb_disagree = (
            (main_res["S3"]["caps_b3"] != main_res["S4"]["caps_b3"])
            | (main_res["S5"]["caps_b3"] != main_res["S6"]["caps_b3"])
            | (main_res["S7"]["caps_b3"] != main_res["S8"]["caps_b3"])
        ) & non_ui_guard
        high_risk_mn = (
            h2_st["h2a_released_mask"] | h2_st["h2b_suppressed_mask"] | h2_st["h2b_candidate_only_mask"]
            | (paint_nav["combined_guard"] & (new_k_to_l | new_k_to_r))
        ) & non_ui_guard

        b_pts = sample_mutually_exclusive_blinded_points(
            sid, src_id, u_guard, high_risk_mn, new_k_to_r, new_m_guard, bb_disagree, new_k_to_l,
            r11_3_cfg["blinded_visual_audit"], root_seed=int(r11_3_cfg["root_seed"]),
        )
        # Render strictly blinded 3x4 1:1 sheet!
        sheet = _render_blinded_12pt_sheet(sid, rgb_x, b_pts, crop_size=int(r11_3_cfg["blinded_visual_audit"]["crop_size"]))
        _save_jpg(blind_dir / f"{sid}_blinded.jpg", sheet, quality=86)

        tracked_keys = sorted(all_caps.keys())
        for pt in b_pts:
            px, py = int(pt["x"]), int(pt["y"])
            row_m: dict[str, Any] = {
                "condition": cond, "group": group, "country": country, **pt,
                "in_u_guard": bool(u_guard[py, px]),
                "m2f_bucket": GEOCERA_DENSE_BUCKETS[int(daggs["M2F_384sq"]["mapped_pred"][py, px])],
                "m2f_conf": round(float(daggs["M2F_384sq"]["mapped_p_max"][py, px]), 4),
                "of_bucket": GEOCERA_DENSE_BUCKETS[int(daggs["OF_640ap"]["mapped_pred"][py, px])],
                "of_conf": round(float(daggs["OF_640ap"]["mapped_p_max"][py, px]), 4),
            }
            for tk in tracked_keys:
                row_m[f"{tk}_perm"] = _cap_name(all_caps[tk][py, px])
            r11_3_blind_meta.append(row_m)

        # Also record exact permissions on historical R11.2 (320 pts) & R11.1 (480 pts) for cross-audit!
        for pt in r11_2_pts_by_sid.get(sid, []):
            px, py = int(pt["x"]), int(pt["y"])
            row2 = {
                "sample_id": sid, "condition": cond, "point_index": int(pt["point_index"]),
                "x": px, "y": py, "point_pixel_weight": float(pt["point_pixel_weight"]),
                "in_u_guard": bool(u_guard[py, px]),
            }
            for tk in tracked_keys:
                row2[f"{tk}_perm"] = _cap_name(all_caps[tk][py, px])
            r11_2_audit_perms.append(row2)

        for pt in r11_1_pts_by_sid.get(sid, []):
            px, py = int(pt["x"]), int(pt["y"])
            row1 = {
                "sample_id": sid, "condition": cond, "point_index": int(pt["point_index"]),
                "x": px, "y": py, "point_pixel_weight": float(pt["point_pixel_weight"]),
                "e3_category": pt["category"],
                "in_u_guard": bool(u_guard[py, px]),
            }
            for tk in tracked_keys:
                row1[f"{tk}_perm"] = _cap_name(all_caps[tk][py, px])
            r11_1_audit_perms.append(row1)

        # ------------------------------------------------------------------
        # 9. Export Per-Slot Visual Overlays for Interactive S0-S8 HTML Gallery
        # ------------------------------------------------------------------
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=80)
        for vk in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            vr = main_res[vk]
            _save_jpg(sdir / f"{vk.lower()}_klr.jpg", _render_klr(rgb_x, vr["caps_b3"], u_guard, vr["prot_u"], vr["k_sem"], vr["k_xai"], vr["unseg"]))
        for vk in ("S3", "S4", "S7", "S8"):
            vr = main_res[vk]
            _save_jpg(sdir / f"{vk.lower()}_delta.jpg", _render_delta_and_xai(rgb_x, vr["k_to_l"], vr["k_to_r"], vr["lr_to_k"], vr["m_add_rej"], vr["m_guard"]))
        _save_jpg(sdir / "h2_marking_diag.jpg", _render_h2_marking_diag(
            rgb_x, h2_st["t1_raw_after"], h2_st["h2a_released_mask"], h2_st["h2b_suppressed_mask"], h2_st["h2b_candidate_only_mask"],
        ))
        # Backbone disagreement (S3 vs S4 and S7 vs S8) + Ablation E G_diag overlay
        dis_im = rgb_x.astype(np.float32) * 0.45
        only_m2f = (main_res["S3"]["caps_b3"] != KEEP) & (main_res["S4"]["caps_b3"] == KEEP) & non_ui_guard
        only_of = (main_res["S4"]["caps_b3"] != KEEP) & (main_res["S3"]["caps_b3"] == KEEP) & non_ui_guard
        both_ed = (main_res["S3"]["caps_b3"] != KEEP) & (main_res["S4"]["caps_b3"] != KEEP) & non_ui_guard
        dis_im[both_ed] = 0.45 * dis_im[both_ed] + 0.55 * np.array([50, 200, 110], dtype=np.float32)
        dis_im[only_m2f] = 0.25 * dis_im[only_m2f] + 0.75 * np.array([255, 145, 30], dtype=np.float32)
        dis_im[only_of] = 0.25 * dis_im[only_of] + 0.75 * np.array([45, 185, 255], dtype=np.float32)
        _save_jpg(sdir / "s3_vs_s4_disagree.jpg", np.clip(np.rint(dis_im), 0, 255).astype(np.uint8))

        _save_jpg(sdir / "s4_gdiag_klr.jpg", _render_klr(
            rgb_x, all_caps["S4_Gdiag"], u_guard, main_res["S4"]["prot_u"] | paint_nav["combined_guard"],
            main_res["S4"]["k_sem"], main_res["S4"]["k_xai"], main_res["S4"]["unseg"],
        ))
        _save_jpg(sdir / "d_m2f_640ap_klr.jpg", _render_klr(
            rgb_x, prep_res_by_id["M2F_640ap"]["caps_b3"], u_guard, prep_res_by_id["M2F_640ap"]["prot_u"],
            prep_res_by_id["M2F_640ap"]["k_sem"], prep_res_by_id["M2F_640ap"]["k_xai"], prep_res_by_id["M2F_640ap"]["unseg"],
        ))
        _save_jpg(sdir / "d_of_384sq_klr.jpg", _render_klr(
            rgb_x, prep_res_by_id["OF_384sq"]["caps_b3"], u_guard, prep_res_by_id["OF_384sq"]["prot_u"],
            prep_res_by_id["OF_384sq"]["k_sem"], prep_res_by_id["OF_384sq"]["k_xai"], prep_res_by_id["OF_384sq"]["unseg"],
        ))

        # Native 1:1 3-panel focus strip (Orig X | S3 M2F-noH2 Delta | S4 OF-noH2 Delta)
        focus_m = only_m2f | only_of | high_risk_mn | main_res["S4"]["k_to_l"] | main_res["S4"]["k_to_r"]
        if focus_m.any():
            ys, xs = np.nonzero(focus_m)
            cy, cx = int(np.median(ys)), int(np.median(xs))
        else:
            cy, cx = h // 2, w // 2
        csz = 384
        y0, x0 = max(0, min(h - csz, cy - csz // 2)), max(0, min(w - csz, cx - csz // 2))
        y1, x1 = y0 + csz, x0 + csz
        s3_d_im = np.asarray(Image.open(sdir / "s3_delta.jpg"))
        s4_d_im = np.asarray(Image.open(sdir / "s4_delta.jpg"))
        strip = Image.new("RGB", (csz * 3 + 12, csz + 26), (16, 20, 28))
        ds = ImageDraw.Draw(strip)
        for pi_idx, (t_str, arr) in enumerate([
            ("1:1 Original X", rgb_x[y0:y1, x0:x1]),
            ("1:1 S3 (H1+M2F) Delta (Cyan/Grn=Open, Org=XAI, Red=Guard)", s3_d_im[y0:y1, x0:x1]),
            ("1:1 S4 (H1+OneF) Delta (Cyan/Grn=Open, Org=XAI, Red=Guard)", s4_d_im[y0:y1, x0:x1]),
        ]):
            px_o = pi_idx * (csz + 6)
            ds.rectangle([px_o, 0, px_o + csz, 24], fill=(24, 30, 44))
            ds.text((px_o + 6, 6), t_str, fill=(235, 240, 250))
            strip.paste(Image.fromarray(arr, mode="RGB"), (px_o, 26))
        _save_jpg(sdir / "crop_1to1.jpg", np.asarray(strip, dtype=np.uint8), quality=84)

        slot_meta[sid] = {
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "u0_px": ui_info["u0_px"], "u_extra_px": ui_info["u_extra_px"], "u_guard_px": ui_info["u_guard_px"],
            "is_diagnostic": sid in set(r11_3_cfg["review_diagnostic_slots"]),
        }
        if (s_idx + 1) % 4 == 0 or (s_idx + 1) == len(samples):
            print(f"[round11.3] Scored {s_idx + 1}/{len(samples)} slots (StreetCLIP forwards={scorer.forwards}, sc_s={scorer.seconds:.1f}s)", flush=True)

    sc_wall_s = time.perf_counter() - t_sc0
    sc_peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "variant": "Stage2_StreetCLIP_P2_CRN_plus_Parity",
        "streetclip_total_forwards": scorer.forwards,
        "streetclip_infer_s": round(scorer.seconds, 3),
        "stage_wall_s": round(sc_wall_s, 3),
        "peak_vram_gb": round(sc_peak_gb, 3),
        "per_variant_telemetry": dict(sc_tel),
    })

    # Write all extracted CSVs & reproducibility.json
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "per-class-coverage.csv", class_cov_rows)
    _write_csv(out_dir / "per-region-xai.csv", region_xai_rows)
    _write_csv(out_dir / "parity-verification.csv", parity_rows)
    _write_csv(out_dir / "crn-vs-parity.csv", crn_vs_parity_rows)
    _write_csv(out_dir / "ablation-a-missing-evidence.csv", abl_a_rows)
    _write_csv(out_dir / "ablation-b-decoupled-tau.csv", abl_b_rows)
    _write_csv(out_dir / "ablation-c-coverage-matched.csv", abl_c_rows)
    _write_csv(out_dir / "ablation-d-preprocessing-2x2.csv", abl_d_rows)
    _write_csv(out_dir / "ablation-e-geographic-guard.csv", abl_e_rows)
    _write_csv(out_dir / "blinded-audit-points-meta.csv", r11_3_blind_meta)
    _write_csv(out_dir / "r11-2-320pt-perms.csv", r11_2_audit_perms)
    _write_csv(out_dir / "r11-1-480pt-perms.csv", r11_1_audit_perms)

    wall_tot = time.perf_counter() - t_wall0
    repro = {
        "schema_version": 1,
        "experiment_id": r11_3_cfg["experiment_id"],
        "algorithm_version": R11_3_ALGORITHM_VERSION,
        "run_mode": "smoke_4slots" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "host": platform.node(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_seconds": round(wall_tot, 3),
        "parity_h0": parity_h0,
        "parity_r11_2_summary": {
            "rows_checked": len(parity_rows),
            "all_region_id_sets_exact": all(bool(r["region_id_set_exact"]) for r in parity_rows),
            "total_perm_b3_mismatches": sum(int(r["perm_b3_mismatches"]) for r in parity_rows),
            "total_perm_b2_mismatches": sum(int(r["perm_b2_mismatches"]) for r in parity_rows),
            "total_missing_ev_mismatches": sum(int(r["missing_ev_mismatches"]) for r in parity_rows),
            "total_point_perm_mismatches": sum(int(r["r11_2_point_perm_mismatches"]) for r in parity_rows),
            "max_abs_du_b3": max((float(r["max_abs_du_b3"]) for r in parity_rows), default=0.0),
            "max_abs_du_b2": max((float(r["max_abs_du_b2"]) for r in parity_rows), default=0.0),
        },
        "compute_log": compute_log,
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(
        f"[round11.3 run_gpu] DONE {len(samples)} slots in {wall_tot:.2f}s | "
        f"H0 parity={parity_h0['klr_exact']}/{parity_h0['checked']} (max_du={parity_h0['u_max_diff']:.2e}) | "
        f"R11.2 parity perm_b3_mism={repro['parity_r11_2_summary']['total_perm_b3_mismatches']} "
        f"pt_mism={repro['parity_r11_2_summary']['total_point_perm_mismatches']} "
        f"max_du={repro['parity_r11_2_summary']['max_abs_du_b3']:.2e} | StreetCLIP forwards={scorer.forwards}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU — Paired Stats & 3-Benchmark Safety Audit)
# ---------------------------------------------------------------------------


def run_finalize(args: argparse.Namespace) -> None:
    r11_3_cfg = load_round11_3_config(args.r11_3_config)
    rdir = args.report_dir
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    blind_meta = _read_csv(rdir / "blinded-audit-points-meta.csv")
    blind_ann = _read_csv(rdir / "blinded-audit-annotations.csv")
    r11_2_perms = _read_csv(rdir / "r11-2-320pt-perms.csv")
    r11_2_ann = _read_csv(args.r11_2_ann_csv)
    r11_1_perms = _read_csv(rdir / "r11-1-480pt-perms.csv")
    r11_1_ann = _read_csv(args.r11_1_ann_csv)

    assert len(blind_ann) == len(blind_meta), f"Blinded annotation count mismatch: {len(blind_ann)} vs {len(blind_meta)}"

    variants = r11_3_cfg["main_variants"]
    metrics_sum = [
        "C_pre_frac", "C_post_B3_frac", "C_post_B2_frac", "L_frac", "R_frac",
        "R_sky_frac", "R_road_frac", "R_sidewalk_frac",
        "K_unseg_frac", "K_semantic_frac", "K_xai_frac",
        "K_to_L_frac", "K_to_R_frac", "L_to_K_frac", "R_to_K_frac",
        "M_add_gross_frac", "M_add_net_frac", "M_guard_total_frac", "M_guard_in_s1_edit_frac",
        "XAI_retention_M_add", "XAI_rejection_M_add_frac",
        "orig_T1_retained_frac", "orig_PV_retained_frac",
        "nav_white_open_L_px", "nav_white_open_R_px", "colored_paint_open_L_px", "colored_paint_open_R_px",
        "shadow_edge_editable_frac", "paired_shade_editable_frac",
        "n_s2_regions", "n_s2_valid_u", "n_s2_too_small", "n_s2_insuff_controls",
        "n_dense_valid_u", "n_dense_missing_u", "edit_cc_count", "edit_boundary_px", "t1_marking_cc_count",
    ]
    n_boot = int(r11_3_cfg["statistics"]["bootstrap_resamples"])
    n_perm = int(r11_3_cfg["statistics"]["permutation_resamples"])
    b_seed = int(r11_3_cfg["statistics"]["bootstrap_seed"])
    rng = np.random.default_rng(b_seed)

    exclusions = r11_3_cfg["statistics"]["sensitivity_exclusions"]
    scopes: list[tuple[str, Any]] = [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("B", lambda r: r["condition"] == "B"),
        ("C", lambda r: r["condition"] == "C"),
        ("D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]
    for ex_name, ex_list in exclusions.items():
        ex_set = set(ex_list)
        scopes.append((ex_name, lambda r, es=ex_set: r["sample_id"] not in es))

    summary_rows: list[dict[str, Any]] = []
    for scope_name, flt in scopes:
        for vn in variants:
            sub = [r for r in per_slot if r["variant"] == vn and flt(r)]
            if not sub:
                continue
            denoms = np.array([float(r["denom_non_ui_guard_px"]) for r in sub], dtype=np.float64)
            for mc in metrics_sum:
                vals = np.array([_flt(r[mc]) for r in sub], dtype=np.float64)
                fin = np.isfinite(vals)
                if not fin.any():
                    continue
                vf = vals[fin]
                st = source_level_summary(vf)
                if mc.endswith("_frac") and fin.all():
                    pooled = float((vals * denoms).sum() / max(denoms.sum(), 1.0))
                else:
                    pooled = float(vf.mean())
                b_m = vf[rng.integers(0, len(vf), size=(n_boot, len(vf)))].mean(axis=1)
                loso = [(float(vf.sum()) - float(vf[k])) / float(len(vf) - 1) for k in range(len(vf))] if len(vf) > 1 else [st["mean"]]
                summary_rows.append({
                    "scope": scope_name, "variant": vn, "n_valid": int(len(vf)), "metric": mc,
                    "pooled": pooled, "macro_mean": st["mean"], "macro_sd": st["sd"],
                    "macro_median": st["median"], "macro_iqr": st["iqr"],
                    "boot_ci95_low": float(np.quantile(b_m, 0.025)),
                    "boot_ci95_high": float(np.quantile(b_m, 0.975)),
                    "loso_min": min(loso), "loso_max": max(loso),
                })
    _write_csv(rdir / "summary-metrics.csv", summary_rows)

    # Paired comparisons per hypothesis family (Holm-Bonferroni)
    by_sv = {(r["sample_id"], r["variant"]): r for r in per_slot}
    all_sids = sorted({r["sample_id"] for r in per_slot})
    pair_metrics = [
        "C_post_B3_frac", "C_pre_frac", "L_frac", "R_frac", "K_unseg_frac",
        "shadow_edge_editable_frac", "M_guard_total_frac", "t1_marking_cc_count",
    ]
    pair_scopes: list[tuple[str, Any]] = [
        ("All", lambda s: True),
        ("A", lambda s: s.startswith("A")),
        ("B", lambda s: s.startswith("B")),
        ("C", lambda s: s.startswith("C")),
        ("D", lambda s: s.startswith("D")),
    ]
    for ex_name, ex_list in exclusions.items():
        ex_set = set(ex_list)
        pair_scopes.append((ex_name, lambda s, es=ex_set: s not in es))

    paired_rows: list[dict[str, Any]] = []
    for scope_name, flt_s in pair_scopes:
        sids_sc = [s for s in all_sids if flt_s(s)]
        for fam_name, pairs in r11_3_cfg["statistics"]["hypothesis_families"].items():
            for mc in pair_metrics:
                fam_res = []
                for va, vb in pairs:
                    va_arr = np.array([_flt(by_sv[(s, va)][mc]) for s in sids_sc], dtype=np.float64)
                    vb_arr = np.array([_flt(by_sv[(s, vb)][mc]) for s in sids_sc], dtype=np.float64)
                    st = paired_source_comparison(
                        va_arr, vb_arr, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=b_seed,
                    )
                    fam_res.append((va, vb, st))
                p_adj = holm_bonferroni([x[2]["p_perm"] for x in fam_res])
                for (va, vb, st), padj in zip(fam_res, p_adj, strict=True):
                    paired_rows.append({
                        "scope": scope_name, "family": fam_name, "comparison": f"{va} - {vb}",
                        "metric": mc, **st, "p_perm_holm": padj,
                    })
    _write_csv(rdir / "paired-comparisons.csv", paired_rows)

    # Score ALL 3 Safety Audit Benchmarks with Exact Leak_precision & Leak_recall (K->L vs K->R)!
    perm_cols = [c[:-5] for c in blind_meta[0].keys() if c.endswith("_perm")]

    ann_r11_3 = {(r["sample_id"], int(r["point_index"])): r for r in blind_ann}
    ann_r11_2 = {(r["sample_id"], int(r["point_index"])): r for r in r11_2_ann}
    ann_r11_1 = {(r["sample_id"], int(r["point_index"])): r for r in r11_1_ann}

    for out_name, meta_ds, ann_ds, bm_tag in [
        ("safety-audit-r11-3-480pt.csv", blind_meta, ann_r11_3, "R11.3_480pt_disjoint_blinded"),
        ("safety-audit-r11-2-320pt.csv", r11_2_perms, ann_r11_2, "R11.2_320pt_historical"),
        ("safety-audit-r11-1-480pt.csv", r11_1_perms, ann_r11_1, "R11.1_480pt_unseg_historical"),
    ]:
        rows_out = []
        for sc_name, ex_s in [("All", set()), ("No_B03", {"B03"}), ("No_B06_B07_B08", {"B06", "B07", "B08"})]:
            for tk in perm_cols:
                met = compute_ht_leak_metrics(meta_ds, ann_ds, f"{tk}_perm", "S0_perm", exclude_sids=ex_s)
                rows_out.append({
                    "benchmark": bm_tag, "scope": sc_name, "variant": tk,
                    "annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth",
                    **met,
                })
        _write_csv(rdir / out_name, rows_out)

    print("[round11.3 finalize] Wrote summary-metrics.csv, paired-comparisons.csv, and all 3 safety-audit CSVs!")


def main() -> None:
    p = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.3 Safety & Component Attribution Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("run_gpu", help="Run S0-S8, parity/CRN, and Ablations A-E on UIT MIG 18GB")
    pg.add_argument("--config", type=Path, required=True)
    pg.add_argument("--r11-3-config", type=Path, required=True)
    pg.add_argument("--r11-0-config", type=Path, required=True)
    pg.add_argument("--stage0", type=Path, required=True)
    pg.add_argument("--dataset", type=Path, required=True)
    pg.add_argument("--shared-manifest", type=Path, required=True)
    pg.add_argument("--shared-sha256", type=str, required=True)
    pg.add_argument("--model-lock", type=Path, required=True)
    pg.add_argument("--model-index", type=Path, required=True)
    pg.add_argument("--dense-models-dir", type=Path, required=True)
    pg.add_argument("--sample", type=Path, required=True)
    pg.add_argument("--r11-0-e1-csv", type=Path, required=True)
    pg.add_argument("--r11-1-e3-ann-csv", type=Path, required=True)
    pg.add_argument("--r11-2-blind-meta-csv", type=Path, required=True)
    pg.add_argument("--r11-2-per-region-csv", type=Path, required=True)
    pg.add_argument("--r11-2-per-slot-csv", type=Path, required=True)
    pg.add_argument("--cache-dir", type=Path, required=True)
    pg.add_argument("--out", type=Path, required=True)
    pg.add_argument("--smoke", action="store_true")

    pf = sub.add_parser("finalize", help="Compute paired statistics and score all 3 safety audit sets")
    pf.add_argument("--r11-3-config", type=Path, required=True)
    pf.add_argument("--report-dir", type=Path, required=True)
    pf.add_argument("--r11-2-ann-csv", type=Path, required=True)
    pf.add_argument("--r11-1-ann-csv", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "run_gpu":
        run_gpu(args)
    elif args.cmd == "finalize":
        run_finalize(args)


if __name__ == "__main__":
    main()
