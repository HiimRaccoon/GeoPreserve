"""UIT MIG 18GB runner & local finalizer for Phase 5 Generation Refinement Round 11.2:
Hybrid Semantic Segmentation & Geographic Evidence Re-evaluation (H0-H6, 40 locked B3 slots).

Strict invariants:
  - Sequential single-backbone GPU stages (GDINO+SAM2 -> H4 -> H5 -> H6 -> StreetCLIP P2)
    keep peak VRAM <= 6 GB (comfortably inside MIG 18GB).
  - ZERO Stage 3 diffusion, ZERO Soft Keep, ZERO modification to core pipeline, configs/base.json,
    configs/r42.json, historical artifacts, or Phase 6 resources.
  - H0 verifies 40/40 bit-exact K/L/R & Stage 2 u_blur parity with locked baseline.
  - Zero-approximation Stage 2 cache deduplication: reuses cached cosines ONLY when
    (region_id, mask_sha256, excluded_ui_sha256) match bit-for-bit; otherwise rescores fresh.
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
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label as nd_label

from geocera.config import load_config
from geocera.evidence.controls import control_positions, mask_iou, shifted_mask
from geocera.evidence.regions import EDITABLE, LIGHT, ROADS, SKY, scoring_regions
from geocera.evidence.scoring import blurred_reference, derive_evidence
from geocera.experimental.round10_2 import preprocess_p2_letterbox
from geocera.experimental.round11_0 import (
    compute_ccr_and_edge_cues,
    decompose_keep_masks,
    detect_paired_lit_shade_surfaces,
    geo_feather_radius,
    holm_bonferroni,
    source_level_summary,
)
from geocera.experimental.round11_1 import E3_CATEGORIES, _boundary_length_px
from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    GEOCERA_EDITABLE_BUCKETS,
    R11_2_ALGORITHM_VERSION,
    aggregate_dense_scores_to_taxonomy,
    apply_h1_compound_correction,
    apply_h2_road_marking_refinement,
    build_ui_guard,
    find_coverage_matched_tau,
    fuse_h2_with_dense_fallback,
    load_round11_2_config,
    mask_sha256,
    paired_source_comparison,
    sample_blinded_audit_points,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.models.depth import normalize_depth
from geocera.models.preprocess import PreprocessSpec, prepare_image
from geocera.models.segmentation import Detection, Segmenter, suppress_boxes
from geocera.models.shared_runtime import LockedModels
from geocera.randomness import child_seed
from geocera.shared import blob_for, decode_masks


# ---------------------------------------------------------------------------
# CSV & Image Utilities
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


def _save_jpg(path: Path, rgb_u8: np.ndarray, quality: int = 76) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(path, format="JPEG", quality=quality, optimize=True)


def _contour(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    return (binary_dilation(m, iterations=1) & (~m)) if m.any() else m


def _colorize_scalar(arr: np.ndarray, vmin: float, vmax: float, mode: str = "viridis") -> np.ndarray:
    x = np.clip((arr.astype(np.float32) - vmin) / max(vmax - vmin, 1e-8), 0.0, 1.0)
    if mode == "inferno":
        r = np.clip(1.8 * x - 0.3 * x * x, 0, 1)
        g = np.clip(1.5 * (x ** 1.6) - 0.1 * x, 0, 1)
        b = np.clip(0.55 * np.sin(np.pi * np.clip(x * 1.15, 0, 1)) + 0.4 * (x ** 3), 0, 1)
    else:
        r = np.clip(0.267 + 0.004 * x + 1.15 * x * x - 0.43 * (x ** 3), 0, 1)
        g = np.clip(0.005 + 1.05 * x - 0.15 * x * x, 0, 1)
        b = np.clip(0.329 + 0.85 * x - 1.05 * x * x, 0, 1)
    return np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Visualization Helpers for 12-Layer Interactive Gallery & Blinded Sheets
# ---------------------------------------------------------------------------

DENSE_BUCKET_COLORS: dict[str, tuple[int, int, int]] = {
    "sky": (70, 165, 255),
    "road": (55, 200, 110),
    "sidewalk": (145, 230, 110),
    "building": (245, 150, 50),
    "house": (235, 110, 40),
    "tree": (40, 165, 70),
    "vegetation": (95, 195, 95),
    "protected": (235, 45, 65),
    "semantic_keep": (155, 85, 220),
    "unknown_keep": (110, 118, 130),
}


def _render_klr(rgb_x: np.ndarray, caps: np.ndarray, u_guard: np.ndarray, prot_union: np.ndarray, k_sem: np.ndarray, k_xai: np.ndarray, unseg: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.46
    for m, col, a in [
        (caps == INPAINT, (46, 204, 113), 0.58),
        (caps == CAP_LIGHT, (52, 152, 219), 0.58),
        (k_xai, (243, 156, 18), 0.68),
        (k_sem, (155, 89, 182), 0.66),
        (unseg, (235, 70, 120), 0.65),
        (prot_union & (~u_guard), (210, 50, 45), 0.74),
        (u_guard, (105, 112, 125), 0.78),
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_dense_bucket_map(rgb_x: np.ndarray, mapped_pred: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.42
    for bidx, bname in enumerate(GEOCERA_DENSE_BUCKETS):
        m = mapped_pred == bidx
        if m.any():
            c = np.array(DENSE_BUCKET_COLORS[bname], dtype=np.float32)
            out[m] = 0.36 * out[m] + 0.64 * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_conf_entropy_split(mapped_p_max: np.ndarray, mapped_h_norm: np.ndarray) -> np.ndarray:
    """Left half: Confidence p_max [0,1] (viridis); Right half: Normalized Entropy [0,1] (inferno)."""
    h, w = mapped_p_max.shape
    c_img = _colorize_scalar(mapped_p_max, 0.0, 1.0, "viridis")
    e_img = _colorize_scalar(mapped_h_norm, 0.0, 1.0, "inferno")
    out = c_img.copy()
    mid = w // 2
    out[:, mid:] = e_img[:, mid:]
    out[:, mid - 1 : mid + 2] = (255, 255, 255)
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 290, 24], fill=(12, 16, 22))
    d.text((10, 8), "LEFT: Mapped Confidence p_max [0, 1]", fill=(160, 240, 190))
    d.rectangle([mid + 6, 4, mid + 310, 24], fill=(12, 16, 22))
    d.text((mid + 12, 8), "RIGHT: Normalized Entropy H_norm [0, 1]", fill=(255, 210, 140))
    return np.asarray(im, dtype=np.uint8)


def _render_delta_and_xai(
    rgb_x: np.ndarray,
    k_to_l: np.ndarray,
    k_to_r: np.ndarray,
    lr_to_k: np.ndarray,
    m_add_xai_rejected: np.ndarray,
    m_guard: np.ndarray,
) -> np.ndarray:
    """Overlay newly opened (K->L cyan, K->R bright green), XAI-rejected M_add (orange), newly protected M_guard (red), L/R->K (magenta)."""
    out = rgb_x.astype(np.float32) * 0.50
    for m, col, a in [
        (k_to_l, (0, 215, 245), 0.72),
        (k_to_r, (40, 235, 115), 0.74),
        (m_add_xai_rejected, (255, 155, 30), 0.78),
        (lr_to_k, (235, 65, 215), 0.76),
        (m_guard, (245, 40, 50), 0.80),
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_h2_marking_diag(
    rgb_x: np.ndarray,
    t1_retained: np.ndarray,
    h2a_released: np.ndarray,
    h2b_suppressed: np.ndarray,
    h2b_cand_only: np.ndarray,
) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.50
    for m, col, a in [
        (h2a_released, (50, 215, 245), 0.65),    # H2a released bulk -> unsegmented
        (h2b_suppressed, (65, 235, 110), 0.82),  # H2b confirmed gravel speckles suppressed
        (h2b_cand_only, (255, 215, 40), 0.84),   # Uncertain medium blobs kept protected (candidate-only)
        (t1_retained, (240, 45, 50), 0.82),      # Retained true T1 markings
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_disagreement(rgb_x: np.ndarray, h4_pred: np.ndarray, h5_pred: np.ndarray, h6_pred: np.ndarray, u_unseg: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.48
    agree_all = (h4_pred == h5_pred) & (h5_pred == h6_pred)
    dis_2 = (~agree_all) & ((h4_pred == h5_pred) | (h4_pred == h6_pred) | (h5_pred == h6_pred))
    dis_3 = (h4_pred != h5_pred) & (h4_pred != h6_pred) & (h5_pred != h6_pred)
    for m, col, a in [
        (agree_all & u_unseg, (55, 195, 115), 0.48),
        (dis_2 & u_unseg, (255, 185, 40), 0.72),
        (dis_3 & u_unseg, (245, 45, 85), 0.82),
    ]:
        if m.any():
            c = np.array(col, dtype=np.float32)
            out[m] = (1.0 - a) * out[m] + a * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_blinded_contact_sheet(sid: str, rgb_x: np.ndarray, points: list[dict[str, Any]], audit_cfg: dict[str, Any]) -> np.ndarray:
    """Strictly BLINDED visual audit sheet: shows ONLY clean Original X and 8 native 1:1 192x192 crops.
    Hides variant names, predicted classes, strata, and confidence scores completely!
    """
    h, w = rgb_x.shape[:2]
    crop_sz = int(audit_cfg["crop_size_px"])  # 192
    r_open = int(audit_cfg["crosshair_open_radius_px"])  # 4
    top_w = 1024
    top_h = int(round(h * (top_w / float(w))))  # 441
    sx, sy = top_w / float(w), top_h / float(h)

    im_top = Image.fromarray(rgb_x, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)
    dt = ImageDraw.Draw(im_top)
    for pt in points:
        px, py = int(round(pt["x"] * sx)), int(round(pt["y"] * sy))
        dt.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(0, 0, 0), width=3)
        dt.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 240, 60), width=2)
        tx, ty = min(top_w - 18, px + 8), max(2, py - 10)
        dt.rectangle([tx - 1, ty - 1, tx + 15, ty + 11], fill=(12, 14, 20))
        dt.text((tx + 1, ty), str(pt["point_index"]), fill=(255, 240, 60))

    tile_w, tile_h = 256, crop_sz + 28
    sheet_w = tile_w * 4  # 1024
    sheet_h = 26 + top_h + 2 * tile_h + 6
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 20, 28))
    ds = ImageDraw.Draw(sheet)
    ds.rectangle([0, 0, sheet_w, 26], fill=(24, 30, 44))
    ds.text((10, 6), f"{sid} — BLINDED Round 11.2 Visual Audit (Variants, Strata & Confidence Hidden) | 8 Native 1:1 Crops", fill=(245, 245, 250))
    sheet.paste(im_top, (0, 26))

    half = crop_sz // 2
    for idx, pt in enumerate(points[:8]):
        ri, ci = idx // 4, idx % 4
        ox, oy = ci * tile_w, 26 + top_h + 4 + ri * tile_h
        x, y = int(pt["x"]), int(pt["y"])
        patch = np.full((crop_sz, crop_sz, 3), 24, dtype=np.uint8)
        sx0, sy0 = x - half, y - half
        dx0, dy0 = max(0, -sx0), max(0, -sy0)
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(w, sx0 + crop_sz), min(h, sy0 + crop_sz)
        patch[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = rgb_x[iy0:iy1, ix0:ix1]

        cim = Image.fromarray(patch, mode="RGB")
        dc = ImageDraw.Draw(cim)
        cx, cy = half, half
        for col, aw in [((0, 0, 0), 3), ((255, 240, 60), 1)]:
            dc.line([(cx - 18, cy), (cx - r_open - 1, cy)], fill=col, width=aw)
            dc.line([(cx + r_open + 1, cy), (cx + 18, cy)], fill=col, width=aw)
            dc.line([(cx, cy - 18), (cx, cy - r_open - 1)], fill=col, width=aw)
            dc.line([(cx, cy + r_open + 1), (cx, cy + 18)], fill=col, width=aw)
        dc.ellipse([cx - r_open, cy - r_open, cx + r_open, cy + r_open], outline=(0, 0, 0), width=2)
        dc.ellipse([cx - r_open, cy - r_open, cx + r_open, cy + r_open], outline=(255, 240, 60), width=1)

        ds.rectangle([ox + 2, oy, ox + tile_w - 2, oy + 24], fill=(26, 32, 46))
        ds.text((ox + 8, oy + 5), f"Point #{pt['point_index']}  ({x}, {y})", fill=(255, 240, 60))
        sheet.paste(cim, (ox + (tile_w - crop_sz) // 2, oy + 26))

    return np.asarray(sheet, dtype=np.uint8)


# ---------------------------------------------------------------------------
# GPU Batched P2 StreetCLIP Evaluator (Bit-Exact with Core Stage 2!)
# ---------------------------------------------------------------------------


class BatchedP2StreetCLIP:
    """Locked geolocal/StreetCLIP FP32 batched evaluator strictly using Stage 2 P2 prepare_image()."""

    def __init__(self, base_cfg: dict[str, Any], model_index_path: Path, country_labels: list[str], batch_size: int = 48):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        index = json.loads(model_index_path.read_text(encoding="utf-8"))
        entry = index["streetclip"]
        local_path = str(entry["path"] if isinstance(entry, dict) else entry)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)

        self.processor = CLIPProcessor.from_pretrained(local_path, local_files_only=True)
        self.model = CLIPModel.from_pretrained(local_path, local_files_only=True).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        mean = tuple(float(x) for x in self.processor.image_processor.image_mean)
        std = tuple(float(x) for x in self.processor.image_processor.image_std)
        size = tuple(int(x) for x in base_cfg["preprocess"]["streetclip"])
        self.spec = PreprocessSpec(size, mean, std)

        # Precompute normalized 124-country text embeddings once
        tmpl = base_cfg["evidence"]["country_prompt"]
        texts = [tmpl.format(country=c) for c in country_labels]
        inp = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            tf = self.model.get_text_features(**inp).float()
            tf = tf / tf.norm(dim=-1, keepdim=True)
        self.text_feats = tf.cpu().numpy().astype(np.float32)  # (124, D)
        self.forwards = 0
        self.seconds = 0.0

    def score_images(self, images: list[np.ndarray]) -> np.ndarray:
        """Return (N, 124) cosine similarity matrix matching core StreetCLIP.__call__() bit-for-bit."""
        if not images:
            return np.empty((0, self.text_feats.shape[0]), dtype=np.float32)
        t0 = time.perf_counter()
        spec = self.spec
        if len(images) >= 8:
            with ThreadPoolExecutor(max_workers=4) as ex:
                tensors = list(ex.map(lambda im: prepare_image(im, spec), images))
        else:
            tensors = [prepare_image(im, spec) for im in images]
        batch = np.stack(tensors, axis=0)
        outs = []
        with self.torch.inference_mode():
            for s in range(0, batch.shape[0], self.batch_size):
                chunk = self.torch.from_numpy(batch[s : s + self.batch_size]).to(self.device, non_blocking=True)
                feat = self.model.get_image_features(pixel_values=chunk).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                outs.append(feat.cpu().numpy())
        img_feats = np.concatenate(outs, axis=0)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        self.seconds += time.perf_counter() - t0
        self.forwards += len(images)
        return (img_feats @ self.text_feats.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Dense Backbone Inference Helpers (Exact Official Query-Based Scoring)
# ---------------------------------------------------------------------------


def _run_dense_model_all_slots(
    variant_name: str,
    model_cfg: dict[str, Any],
    model_dir: Path,
    taxonomy_map: dict[str, dict[str, str]],
    samples: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    cache_dir: Path,
    eps: float,
) -> dict[str, Any]:
    """Run official Mask2Former or OneFormer semantic inference sequentially (resumable cache)."""
    import torch
    import torch.nn.functional as F
    from transformers import (
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
        OneFormerForUniversalSegmentation,
        OneFormerProcessor,
    )

    vcache = cache_dir / variant_name
    vcache.mkdir(parents=True, exist_ok=True)
    arch = str(model_cfg["architecture"])
    is_oneformer = "OneFormer" in arch

    # Check if all slots already cached
    missing = [s for s in samples if not (vcache / f"{s['sample_id']}.npz").is_file()]
    if not missing:
        print(f"[{variant_name}] 100% cache hit ({len(samples)}/{len(samples)} slots)", flush=True)
        return {"variant": variant_name, "inferences": 0, "cache_hits": len(samples), "wall_s": 0.0, "peak_vram_gb": 0.0, "official_argmax_parity": True}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    if is_oneformer:
        from transformers import CLIPTokenizer, OneFormerImageProcessor

        img_cfg = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
        img_cfg["repo_path"] = str(model_dir)
        img_proc = OneFormerImageProcessor.from_dict(img_cfg)
        tok = CLIPTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        proc = OneFormerProcessor(image_processor=img_proc, tokenizer=tok)
        model = OneFormerForUniversalSegmentation.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    else:
        proc = Mask2FormerImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    # Precompute GPU bucket projection matrix B [13, C] matching aggregate_dense_scores_to_taxonomy()
    from geocera.experimental.round11_2 import GEOCERA_DENSE_BUCKETS

    c_num = int(model_cfg["num_labels"])
    b_idx_map = {name: idx for idx, name in enumerate(GEOCERA_DENSE_BUCKETS)}
    b_mat = torch.zeros((len(GEOCERA_DENSE_BUCKETS), c_num), dtype=torch.float32, device=device)
    for cid in range(c_num):
        glbl = str(taxonomy_map[str(cid)]["geocera_label"])
        b_mat[b_idx_map[glbl], cid] = 1.0

    parity_ok = True
    n_inf = 0
    for srow in missing:
        sid = str(srow["sample_id"])
        rgb = rgb_by_sid[sid]
        h, w = rgb.shape[:2]
        pil_im = Image.fromarray(rgb, mode="RGB")

        with torch.inference_mode():
            if is_oneformer:
                inputs = proc(images=pil_im, task_inputs=["semantic"], return_tensors="pt").to(device)
                outputs = model(**inputs)
                cls_probs = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]  # [1, Q, C]
                msk_probs = outputs.masks_queries_logits.sigmoid()                   # [1, Q, h', w']
                seg = torch.einsum("bqc,bqhw->bchw", cls_probs, msk_probs)
                resized = F.interpolate(seg, size=(h, w), mode="bilinear", align_corners=False)[0].float()  # [C, H, W]
                if n_inf == 0:
                    off_map = proc.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu().numpy()
                    parity_ok = bool(np.array_equal(resized.argmax(dim=0).cpu().numpy(), off_map))
            else:
                inputs = proc(images=pil_im, return_tensors="pt").to(device)
                outputs = model(**inputs)
                # Match official Mask2FormerImageProcessor.post_process_semantic_segmentation EXACTLY!
                msk_logits = F.interpolate(outputs.masks_queries_logits, size=(384, 384), mode="bilinear", align_corners=False)
                cls_probs = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]  # [1, Q, C]
                msk_probs = msk_logits.sigmoid()
                seg = torch.einsum("bqc,bqhw->bchw", cls_probs, msk_probs)
                resized = F.interpolate(seg, size=(h, w), mode="bilinear", align_corners=False)[0].float()  # [C, H, W]
                if n_inf == 0:
                    off_map = proc.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu().numpy()
                    parity_ok = bool(np.array_equal(resized.argmax(dim=0).cpu().numpy(), off_map))

            # Exact GPU float32 taxonomy probability aggregation (verified against CPU helper on n_inf==0!)
            s_pos = resized.clamp_min(0.0)
            p_raw = s_pos / (s_pos.sum(dim=0, keepdim=True) + eps)
            raw_top2_v, raw_top2_i = torch.topk(p_raw, k=2, dim=0)
            raw_pred_t = raw_top2_i[0].to(torch.uint16)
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
                assert np.max(np.abs(agg["mapped_p_max"] - ref_agg["mapped_p_max"])) < 1e-4, "GPU vs CPU mapped_p_max drift!"
                assert np.mean(agg["mapped_pred"] == ref_agg["mapped_pred"]) > 0.99999, "GPU vs CPU mapped_pred drift!"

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
        f"[{variant_name}] Ran {n_inf} dense inferences (cache hits={len(samples)-n_inf}) "
        f"in {wall_s:.2f}s ({wall_s/max(n_inf,1):.2f}s/img) | peak VRAM={peak_gb:.2f} GB | official_argmax_parity={parity_ok}",
        flush=True,
    )
    if not parity_ok:
        raise RuntimeError(f"{variant_name}: custom query-score argmax did NOT match official post_process_semantic_segmentation!")
    return {
        "variant": variant_name,
        "inferences": n_inf,
        "cache_hits": len(samples) - n_inf,
        "wall_s": round(wall_s, 3),
        "peak_vram_gb": round(peak_gb, 3),
        "official_argmax_parity": parity_ok,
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
# H3 Split-Prompt GroundingDINO + SAM2 Inference (Cache-Reusing T1/T3/scene!)
# ---------------------------------------------------------------------------


def _run_h3_split_prompts_all_slots(
    config_obj: Any,
    base_cfg: dict[str, Any],
    h3_cfg: dict[str, Any],
    model_index: Path,
    model_lock: Path,
    samples: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    cache_dir: Path,
) -> dict[str, Any]:
    """Run GroundingDINO ONLY on the 5 split T2 prompt groups + SAM2 ONLY on those new boxes."""
    import torch

    vcache = cache_dir / "H3_t2"
    vcache.mkdir(parents=True, exist_ok=True)
    missing = [s for s in samples if not (vcache / f"{s['sample_id']}.npz").is_file()]
    if not missing:
        print(f"[H3] 100% cache hit ({len(samples)}/{len(samples)} slots)", flush=True)
        return {"variant": "H3", "gdino_images": 0, "sam2_boxes": 0, "wall_s": 0.0, "peak_vram_gb": 0.0}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    models = LockedModels(config_obj, model_index, model_lock, ("grounding_dino", "sam2"))
    seg = Segmenter(models, base_cfg["segmentation"])
    prompts = [("T2", str(g["prompt"])) for g in h3_cfg["t2_prompt_groups"]]

    tot_boxes = 0
    for srow in missing:
        sid = str(srow["sample_id"])
        rgb = rgb_by_sid[sid]
        with torch.inference_mode():
            # Run each split group independently then apply identical core suppress_boxes(nms_iou=0.50)
            dets = seg.detect(rgb, prompts=prompts)
            masks = seg.segment_boxes(rgb, dets)
        tot_boxes += len(dets)
        meta_rows = []
        for idx, (det, m) in enumerate(zip(dets, masks, strict=True)):
            meta_rows.append({
                "region_id": f"h3t2_{idx:04d}",
                "tier": det.tier,
                "semantic_label": det.label,
                "box_xyxy": list(det.box),
                "detector_score": float(det.score),
                "empty_mask_action": "keep_empty_box" if not m.any() else "none",
                "mask_pixels": int(m.sum()),
            })
        packed = np.packbits(masks, axis=None) if len(masks) else np.empty((0,), dtype=np.uint8)
        np.savez_compressed(
            vcache / f"{sid}.npz",
            meta_json=np.frombuffer(json.dumps(meta_rows).encode("utf-8"), dtype=np.uint8),
            shape=np.array([len(masks), rgb.shape[0], rgb.shape[1]], dtype=np.int32),
            packed=packed,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    else:
        peak_gb = 0.0
    wall_s = time.perf_counter() - t0
    del seg, models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[H3] Split-prompt GDINO+SAM2 done on {len(missing)} slots ({tot_boxes} T2 boxes) "
        f"in {wall_s:.2f}s | peak VRAM={peak_gb:.2f} GB",
        flush=True,
    )
    return {
        "variant": "H3",
        "gdino_images": len(missing),
        "sam2_boxes": tot_boxes,
        "wall_s": round(wall_s, 3),
        "peak_vram_gb": round(peak_gb, 3),
    }


def _load_h3_t2(cache_path: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as zp:
        rows = json.loads(zp["meta_json"].tobytes().decode("utf-8"))
        n, h, w = [int(x) for x in zp["shape"]]
        if n == 0:
            return rows, np.empty((0, h, w), dtype=bool)
        bits = np.unpackbits(zp["packed"])[: n * h * w]
        return rows, bits.reshape((n, h, w)).astype(bool)


# ---------------------------------------------------------------------------
# Stage 2 XAI Rescoring Helper (Zero-Approximation Deduplicated Cache!)
# ---------------------------------------------------------------------------


def _score_stage2_with_dedup(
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
) -> dict[str, Any]:
    """Run exact core Stage 2 B3+B2 scoring with zero-approximation per-region cache deduplication.

    Cache key = (region_id, mask_sha256, excluded_ui_sha256) so ANY 1-pixel change in region mask
    or excluded UI triggers fresh StreetCLIP P2 scoring of the blurred region + all 4-8 controls!
    """
    ex_sha = mask_sha256(excluded_ui)
    if ex_sha not in blur_cache:
        blur_cache[ex_sha] = blurred_reference(rgb_x, ev_cfg, excluded_ui)
    blurred = blur_cache[ex_sha]

    # Identify uncached regions to score in a single batched StreetCLIP call
    pending_imgs: list[np.ndarray] = []
    pending_meta: list[tuple[str, int, list[dict[str, Any]]]] = []  # (ckey, n_ctrls, ctrl_meta)

    keys_per_region: list[str] = []
    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        rid = str(r2["region_id"])
        if r2["too_small"]:
            ckey = f"SMALL|{mask_sha256(m2)}|{ex_sha}"
        else:
            ckey = f"{rid}|{mask_sha256(m2)}|{ex_sha}"
        keys_per_region.append(ckey)
        if ckey in region_cosine_cache:
            telemetry["region_cache_hits"] += 1
            continue
        telemetry["region_cache_misses"] += 1
        # Mark placeholder immediately so duplicate regions inside same call don't double-score
        region_cosine_cache[ckey] = None  # type: ignore[assignment]
        out_r = rgb_x.copy()
        out_r[m2] = blurred[m2]
        pending_imgs.append(out_r)

        ctrl_meta = []
        if not r2["too_small"]:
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

    # Assemble contiguous cosine matrix [base_cosine, reg0, ctrls0, reg1, ctrls1, ...] for core derive_evidence()!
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
# Subcommand 1: RUN_GPU (UIT MIG 18GB — Smoke or Full 40 Slots)
# ---------------------------------------------------------------------------


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    t_wall0 = time.perf_counter()
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific
    r11_2_cfg = load_round11_2_config(args.r11_2_config)
    r11_0_cfg = load_round11_2_config(args.r11_0_config)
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
        smoke_ids = {"B02", "B06", "D01", "D08"}
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.2] SMOKE MODE on 4 high-signal slots: {sorted(smoke_ids)}", flush=True)
    else:
        samples = samples_all
        print(f"[round11.2] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    r11_0_e1 = {r["sample_id"]: r for r in _read_csv(args.r11_0_e1_csv)}
    r11_1_pts = _read_csv(args.r11_1_e3_ann_csv)
    r11_1_pts_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in r11_1_pts:
        r11_1_pts_by_sid[row["sample_id"]].append(row)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    blind_dir = out_dir / "blinded_audit"
    viz_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Preload RGB & Stage 1-2 cached sources once (only 40 images ~ 120 MB RAM!)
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
    # STAGE A1 — H3 Split-Prompt GDINO + SAM2 (sequentially isolated)
    # ------------------------------------------------------------------
    compute_log: list[dict[str, Any]] = []
    h3_stat = _run_h3_split_prompts_all_slots(
        config_obj, base_cfg, r11_2_cfg["h3_split_prompts"],
        args.model_index, args.model_lock, samples, rgb_by_sid, cache_dir,
    )
    compute_log.append(h3_stat)

    # ------------------------------------------------------------------
    # STAGE A2 — Dense Semantic Models H4, H5, H6 (sequential, 1 model at a time!)
    # ------------------------------------------------------------------
    eps = float(r11_2_cfg["dense_fusion"]["eps"])
    for vname in ("H4", "H5", "H6"):
        mcfg = r11_2_cfg["dense_models"][vname]
        mdir = args.dense_models_dir / str(mcfg["model_key"])
        tmap = r11_2_cfg["taxonomy_mappings"][str(mcfg["taxonomy_name"])]
        d_stat = _run_dense_model_all_slots(vname, mcfg, mdir, tmap, samples, rgb_by_sid, cache_dir, eps)
        compute_log.append(d_stat)

    # ------------------------------------------------------------------
    # STAGE A3 — Mandatory Stage 2 StreetCLIP P2 XAI Rescoring (H0-H6 + tau grid!)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_sc0 = time.perf_counter()
    scorer = BatchedP2StreetCLIP(base_cfg, args.model_index, country_labels, batch_size=int(r11_2_cfg["stage2_xai"]["batch_size"]))

    # Accumulators
    per_slot_rows: list[dict[str, Any]] = []
    tau_sens_rows: list[dict[str, Any]] = []
    class_cov_rows: list[dict[str, Any]] = []
    region_xai_rows: list[dict[str, Any]] = []
    h2_diag_rows: list[dict[str, Any]] = []
    h3_det_rows: list[dict[str, Any]] = []
    cov_matched_rows: list[dict[str, Any]] = []
    r11_1_agree_rows: list[dict[str, Any]] = []
    blinded_meta_rows: list[dict[str, Any]] = []
    slot_meta: dict[str, dict[str, Any]] = {}

    parity_h0 = {"checked": 0, "klr_exact": 0, "u_max_diff": 0.0, "fresh_p2_cos_max_diff": 0.0}
    sc_telemetry_by_var: dict[str, dict[str, int]] = defaultdict(lambda: {"region_cache_hits": 0, "region_cache_misses": 0, "streetclip_new_forwards": 0})
    taus = [float(x) for x in r11_2_cfg["dense_fusion"]["confidence_grid"]]
    tau_primary = float(r11_2_cfg["dense_fusion"]["primary_tau_conf"])
    root_seed = int(base_cfg["root_seed"])

    for s_idx, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x = b["rgb_x"]
        h, w = rgb_x.shape[:2]
        cond = b["cond"]
        group = b["group"]
        country = b["country"]
        src_id = b["src_id"]

        # E0 UI Guard
        ui_info = build_ui_guard(b["ui_u0"], r11_2_cfg["e0_ui_guard"])
        u0 = ui_info["u0"]
        u_extra = ui_info["u_extra"]
        u_guard = ui_info["u_guard"]
        non_ui_guard = ~u_guard
        a_guard = float(max(int(non_ui_guard.sum()), 1))

        # Round 11.0 Shadow-Edge & Paired Lit/Shade Surface proxies on Original X (for Section 11.1 shadow coverage!)
        cues = compute_ccr_and_edge_cues(rgb_x, b["depth_norm"], b["s1_rows"], b["s1_masks"], u_guard, r11_0_cfg["e3_ccr_edge_audit"])
        sh_edges = cues["shadow_edge_all"] & non_ui_guard
        e1_h0_for_sh = decompose_keep_masks(
            permissions(b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], "B3", cond),
            u0, b["prot_seg_h0"], b["s1_rows"], b["s1_masks"], b["s2_rows_h0"], b["s2_masks_h0"], cond, "B3",
        )
        p_surf = detect_paired_lit_shade_surfaces(
            rgb_x, b["depth_norm"], b["s1_rows"], b["s1_masks"], u0, b["prot_seg_h0"],
            cues, e1_h0_for_sh, r11_0_cfg["e4_physical_relighting"],
        )
        paired_sh_int = p_surf["shadow_interior"] & non_ui_guard

        # Seed per-slot Stage 2 region cosine cache from original H0 cache (keyed strictly by mask + U0!)
        u0_sha = mask_sha256(u0)
        cached_cos_h0 = b["cached_cosines_h0"]
        base_cos = cached_cos_h0[0]
        if s_idx < 4:
            # Verify fresh GPU StreetCLIP P2 matches cached base cosine on first 4 slots!
            fresh_c0 = scorer.score_images([rgb_x])[0]
            parity_h0["fresh_p2_cos_max_diff"] = max(parity_h0["fresh_p2_cos_max_diff"], float(np.abs(fresh_c0 - base_cos).max()))

        blur_cache: dict[str, np.ndarray] = {}
        reg_cos_cache: dict[str, tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]] = {}
        for r2, m2 in zip(b["s2_rows_h0"], b["s2_masks_h0"], strict=True):
            rid = str(r2["region_id"])
            m_sha = mask_sha256(m2)
            ckey = f"SMALL|{m_sha}|{u0_sha}" if r2["too_small"] else f"{rid}|{m_sha}|{u0_sha}"
            v_idx = int(r2["variant_index"])
            c_meta = [] if r2["too_small"] else [{"offset": list(it["offset"]), "iou": float(it["iou"])} for it in r2["controls"]]
            c_vecs = [] if r2["too_small"] else [cached_cos_h0[int(it["variant_index"])] for it in r2["controls"]]
            reg_cos_cache[ckey] = (cached_cos_h0[v_idx], c_meta, c_vecs)

        # ---- Build Stage 1 states for H0, H0_Guard, H1, H2, H2a_only, H2b_only, H3 ----
        h1_st = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r11_2_cfg["h1_compound_correction"])
        h2a_st = apply_h2_road_marking_refinement(
            h1_st["rows"], h1_st["masks"], rgb_x, seg_cfg, r11_2_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=True, enable_h2b=False,
        )
        h2b_st = apply_h2_road_marking_refinement(
            h1_st["rows"], h1_st["masks"], rgb_x, seg_cfg, r11_2_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=False, enable_h2b=True,
        )
        h2_st = apply_h2_road_marking_refinement(
            h1_st["rows"], h1_st["masks"], rgb_x, seg_cfg, r11_2_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=True, enable_h2b=True,
        )

        # Log H2a / H2b diagnostics
        h2_diag_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "h2a_n_events": len(h2_st["h2a_events"]),
            "h2a_released_px": int(h2_st["h2a_released_mask"].sum()),
            "h2a_retained_paint_px": int(h2_st["h2a_retained_paint_mask"].sum()),
            "h2b_cc_before": h2_st["h2b_cc_before"],
            "h2b_cc_after": h2_st["h2b_cc_after"],
            "h2b_cc_suppressed": h2_st["h2b_cc_suppressed"],
            "h2b_cc_candidate_only": h2_st["h2b_cc_candidate_only"],
            "h2b_suppressed_px": int(h2_st["h2b_suppressed_mask"].sum()),
            "h2b_candidate_only_px": int(h2_st["h2b_candidate_only_mask"].sum()),
            "t1_raw_before_px": int(h2_st["t1_raw_before"].sum()),
            "t1_raw_after_px": int(h2_st["t1_raw_after"].sum()),
            "t1_dilated_before_px": int((b["prot_seg_h0"] & (~u0)).sum()),
            "t1_dilated_after_px": int(h2_st["protected_seg"].sum()),
            "h2a_only_t1_dil_px": int(h2a_st["protected_seg"].sum()),
            "h2b_only_t1_dil_px": int(h2b_st["protected_seg"].sum()),
        })

        # Build H3: reuse cached T1/T3/scene + newly split T2 detections -> apply H1 + H2!
        h3_t2_rows, h3_t2_masks = _load_h3_t2(cache_dir / "H3_t2" / f"{sid}.npz")
        h3_raw_rows = [dict(r) for r in b["s1_rows"] if r["tier"] != "T2"] + list(h3_t2_rows)
        h3_raw_masks_l = [b["s1_masks"][i] for i, r in enumerate(b["s1_rows"]) if r["tier"] != "T2"] + [h3_t2_masks[i] for i in range(len(h3_t2_rows))]
        h3_raw_masks = np.stack(h3_raw_masks_l, axis=0) if h3_raw_masks_l else np.empty((0, h, w), dtype=bool)
        h3_h1 = apply_h1_compound_correction(h3_raw_rows, h3_raw_masks, r11_2_cfg["h1_compound_correction"])
        h3_st = apply_h2_road_marking_refinement(
            h3_h1["rows"], h3_h1["masks"], rgb_x, seg_cfg, r11_2_cfg["h2_road_marking_refinement"],
            b["trimmed_ids"], enable_h2a=True, enable_h2b=True,
        )

        # Log H3 gained vs lost T2 detections vs H2!
        old_t2_cnt = Counter(str(r["semantic_label"]) for r in h2_st["rows"] if r["tier"] == "T2")
        new_t2_cnt = Counter(str(r["semantic_label"]) for r in h3_st["rows"] if r["tier"] == "T2")
        old_t2_area = defaultdict(int)
        new_t2_area = defaultdict(int)
        for r, m in zip(h2_st["rows"], h2_st["masks"], strict=True):
            if r["tier"] == "T2":
                old_t2_area[str(r["semantic_label"])] += int(m.sum())
        for r, m in zip(h3_st["rows"], h3_st["masks"], strict=True):
            if r["tier"] == "T2":
                new_t2_area[str(r["semantic_label"])] += int(m.sum())
        for lbl in sorted(set(old_t2_cnt.keys()) | set(new_t2_cnt.keys())):
            h3_det_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "semantic_label": lbl,
                "h2_count": old_t2_cnt[lbl], "h3_count": new_t2_cnt[lbl],
                "delta_count": new_t2_cnt[lbl] - old_t2_cnt[lbl],
                "h2_area_px": old_t2_area[lbl], "h3_area_px": new_t2_area[lbl],
                "delta_area_px": new_t2_area[lbl] - old_t2_area[lbl],
            })

        # Load dense caches for H4, H5, H6
        dense_aggs = {vn: _load_dense_agg(cache_dir / vn / f"{sid}.npz") for vn in ("H4", "H5", "H6")}

        # Helper to evaluate any variant end-to-end through Stage 2 XAI and record full metrics!
        variant_results: dict[str, dict[str, Any]] = {}

        def _eval_variant(
            vkey: str,
            s1_r: list[dict[str, Any]],
            s1_m: np.ndarray,
            prot_seg_v: np.ndarray,
            ui_v: np.ndarray,
            *,
            m_add_acc: np.ndarray | None = None,
            m_guard_v: np.ndarray | None = None,
            m_guard_s1_edit: np.ndarray | None = None,
            m_add_tiny_drop: int = 0,
            dense_agg_v: dict[str, np.ndarray] | None = None,
            tau_v: float | None = None,
            record_primary: bool = True,
        ) -> dict[str, Any]:
            m_g = m_guard_v if m_guard_v is not None else np.zeros((h, w), dtype=bool)
            prot_u = ui_v | prot_seg_v | m_g
            s2_r, s2_m = scoring_regions(s1_r, s1_m, prot_u, ev_cfg)
            sc_out = _score_stage2_with_dedup(
                scorer, rgb_x, src_id, b["class_id"], b["confuser"], ev_cfg, root_seed,
                s2_r, s2_m, ui_v, base_cos, blur_cache, reg_cos_cache, sc_telemetry_by_var[vkey],
            )
            scored_rows = sc_out["regions"]
            caps_b3 = permissions(scored_rows, s2_m, prot_u, "B3", cond)
            caps_b2 = permissions(scored_rows, s2_m, prot_u, "B2", cond)

            # Pre-XAI semantic editable union (strictly inside non_ui_guard)
            sem_edit_pre = np.zeros((h, w), dtype=bool)
            for m2 in s2_m:
                sem_edit_pre |= m2
            sem_edit_pre &= non_ui_guard

            # Decompose K/L/R cleanly on non_ui_guard
            # Note: compute exact K_semantic, K_xai, K_hard_unsegmented under this variant's s1 & prot_u!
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

            # Class-specific post-XAI editable masks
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

            # Transitions vs H0_Guard (or H0 if evaluating H0 itself!)
            ref_caps = variant_results["H0_Guard"]["caps_b3"] if "H0_Guard" in variant_results else caps_b3
            k_to_l = (ref_caps == KEEP) & l_m
            k_to_r = (ref_caps == KEEP) & r_m
            l_to_k = (ref_caps == CAP_LIGHT) & (caps_b3 == KEEP) & non_ui_guard
            r_to_k = (ref_caps == INPAINT) & (caps_b3 == KEEP) & non_ui_guard

            # XAI retention of M_add
            if m_add_acc is not None and (m_add_acc & non_ui_guard).any():
                ma = m_add_acc & non_ui_guard
                xai_ret = float((ma & lr_m).sum()) / float(ma.sum())
                m_add_rej = ma & (~lr_m)
                m_add_px = int(ma.sum())
            else:
                xai_ret = float("nan")
                m_add_rej = np.zeros((h, w), dtype=bool)
                m_add_px = 0

            # Geographic safety checks against original H0 absolute protections!
            orig_t1_raw = b["prot_seg_h0"] & non_ui_guard
            orig_t1_retained = float((orig_t1_raw & (caps_b3 == KEEP)).sum()) / max(float(orig_t1_raw.sum()), 1.0) if orig_t1_raw.any() else 1.0
            ui_err_px = int((u_guard & (caps_b3 != KEEP)).sum()) if np.array_equal(ui_v, u_guard) else int((u0 & (caps_b3 != KEEP)).sum())

            orig_pv = np.zeros((h, w), dtype=bool)
            for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
                if str(rr["semantic_label"]) in {"car", "bus", "truck", "motorcycle", "pedestrian"}:
                    orig_pv |= mm
            orig_pv &= non_ui_guard
            orig_pv_retained = float((orig_pv & (caps_b3 == KEEP)).sum()) / max(float(orig_pv.sum()), 1.0) if orig_pv.any() else 1.0

            # Mask quality metrics on post-XAI editable masks
            edit_cc_tot = 0
            edit_perim = _boundary_length_px(lr_m)
            n_too_small = sum(1 for r2 in scored_rows if r2["too_small"])
            n_insuff = sum(1 for r2 in scored_rows if (not r2["too_small"]) and r2["B3"]["u"] is None)
            n_grid_tiles = sum(1 for r2 in scored_rows if r2["tile"] is not None)
            if lr_m.any():
                ccl, ccn = nd_label(lr_m)
                edit_cc_tot = int(ccn)
                lcr_edit = float(np.bincount(ccl.ravel())[1:].max()) / float(lr_m.sum())
            else:
                lcr_edit = 0.0

            # T1 marking fragmentation after this variant
            t1_mark_cc = 0
            for rr, mm in zip(s1_r, s1_m, strict=True):
                if rr["tier"] == "T1" and str(rr["semantic_label"]) in {"road marking", "lane marking", "unknown:road"} and mm.any():
                    _, cn = nd_label(mm, structure=np.ones((3, 3), dtype=np.int8))
                    t1_mark_cc += int(cn)

            # Shadow-edge & paired lit/shade coverage
            sh_cov = float((sh_edges & lr_m).sum()) / max(float(sh_edges.sum()), 1.0) if sh_edges.any() else float("nan")
            ps_cov = float((paired_sh_int & lr_m).sum()) / max(float(paired_sh_int.sum()), 1.0) if paired_sh_int.any() else float("nan")

            # Confidence / entropy stats on M_add if dense
            if dense_agg_v is not None and m_add_px > 0:
                ma = m_add_acc & non_ui_guard
                mean_conf = float(dense_agg_v["mapped_p_max"][ma].mean())
                mean_raw_conf = float(dense_agg_v["raw_p_max"][ma].mean())
                mean_ent = float(dense_agg_v["mapped_h_norm"][ma].mean())
            else:
                mean_conf = mean_raw_conf = mean_ent = float("nan")

            ref_lr_px = float(((ref_caps != KEEP) & non_ui_guard).sum())
            rec = {
                "sample_id": sid, "condition": cond, "group": group, "country": country,
                "variant": vkey, "tau_conf": tau_v if tau_v is not None else "",
                "denom_non_ui_guard_px": int(a_guard),
                "u_extra_px": int(u_extra.sum()),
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
                "net_delta_vs_H0_Guard_frac": (float(lr_m.sum()) - ref_lr_px) / a_guard,
                "M_add_gross_frac": float(m_add_px) / a_guard,
                "M_add_tiny_dropped_px": m_add_tiny_drop,
                "M_guard_total_frac": float((m_g & non_ui_guard).sum()) / a_guard,
                "M_guard_in_s1_edit_frac": float((m_guard_s1_edit & non_ui_guard).sum()) / a_guard if m_guard_s1_edit is not None else 0.0,
                "XAI_retention_M_add": xai_ret,
                "orig_T1_retained_frac": orig_t1_retained,
                "orig_PV_retained_frac": orig_pv_retained,
                "ui_error_px": ui_err_px,
                "shadow_edge_editable_frac": sh_cov,
                "paired_shade_editable_frac": ps_cov,
                "n_s2_regions": len(scored_rows),
                "n_s2_too_small": n_too_small,
                "n_s2_insuff_controls": n_insuff,
                "n_s2_grid_tiles": n_grid_tiles,
                "edit_cc_count": edit_cc_tot,
                "edit_largest_cc_ratio": lcr_edit,
                "edit_boundary_px": edit_perim,
                "t1_marking_cc_count": t1_mark_cc,
                "dense_m_add_mean_mapped_conf": mean_conf,
                "dense_m_add_mean_raw_conf": mean_raw_conf,
                "dense_m_add_mean_entropy": mean_ent,
            }
            if record_primary:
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
                # Evaluate agreement with locked Round 11.1 480 point annotations!
                for pt in r11_1_pts_by_sid.get(sid, []):
                    px, py = int(pt["x"]), int(pt["y"])
                    cap_pt = int(caps_b3[py, px])
                    in_ug = bool(u_guard[py, px])
                    r11_1_agree_rows.append({
                        "sample_id": sid, "condition": cond, "variant": vkey,
                        "point_index": pt["point_index"], "e3_category": pt["category"],
                        "point_pixel_weight": pt["point_pixel_weight"],
                        "in_u_guard": in_ug,
                        "perm_b3": "inpaint" if cap_pt == INPAINT else ("light_only" if cap_pt == CAP_LIGHT else "keep"),
                        "is_opened": (cap_pt != KEEP) and (not in_ug),
                    })
            else:
                tau_sens_rows.append(rec)

            return {
                "rec": rec, "caps_b3": caps_b3, "prot_u": prot_u,
                "k_sem": k_sem_m, "k_xai": k_xai_m, "unseg": unseg_m,
                "k_to_l": k_to_l, "k_to_r": k_to_r, "lr_to_k": l_to_k | r_to_k,
                "m_add_rej": m_add_rej, "m_guard": m_g, "sem_edit_pre": sem_edit_pre,
                "s1_rows": s1_r, "s1_masks": s1_m, "s2_rows": scored_rows, "s2_masks": s2_m,
            }

        # 1. H0 (strictly U0 -> verify 40/40 bit-exact parity with Round 11.0 & Stage 2 original!)
        res_h0 = _eval_variant("H0", b["s1_rows"], b["s1_masks"], b["prot_seg_h0"], u0)
        variant_results["H0"] = res_h0
        ref11 = r11_0_e1[sid]
        parity_h0["checked"] += 1
        k0, l0, r0 = int((res_h0["caps_b3"] == KEEP).sum()), int((res_h0["caps_b3"] == CAP_LIGHT).sum()), int((res_h0["caps_b3"] == INPAINT).sum())
        if k0 == int(ref11["K_px"]) and l0 == int(ref11["L_px"]) and r0 == int(ref11["R_px"]):
            parity_h0["klr_exact"] += 1
        else:
            raise RuntimeError(f"H0 K/L/R parity failed on {sid}: got ({k0},{l0},{r0}) vs ({ref11['K_px']},{ref11['L_px']},{ref11['R_px']})")
        for r_new, r_orig in zip(res_h0["s2_rows"], b["s2_rows_h0"], strict=True):
            u_n, u_o = r_new["B3"]["u"], r_orig["B3"]["u"]
            if u_n is not None and u_o is not None:
                parity_h0["u_max_diff"] = max(parity_h0["u_max_diff"], abs(float(u_n) - float(u_o)))

        # 2. H0_Guard (H0 Stage 1 + U_guard)
        variant_results["H0_Guard"] = _eval_variant("H0_Guard", b["s1_rows"], b["s1_masks"], b["prot_seg_h0"], u_guard)
        # 3. H1 (H0_Guard + compound correction)
        variant_results["H1"] = _eval_variant("H1", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard)
        # 4. H2 (H1 + H2a + H2b) + separate H2a/H2b diagnostic runs!
        variant_results["H2"] = _eval_variant("H2", h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], u_guard)
        _eval_variant("H2a_only", h2a_st["rows"], h2a_st["masks"], h2a_st["protected_seg"], u_guard, record_primary=False)
        _eval_variant("H2b_only", h2b_st["rows"], h2b_st["masks"], h2b_st["protected_seg"], u_guard, record_primary=False)
        # 5. H3 (H2 + split prompts)
        variant_results["H3"] = _eval_variant("H3", h3_st["rows"], h3_st["masks"], h3_st["protected_seg"], u_guard)

        # 6. H4, H5, H6 at primary tau=0.70 + sensitivity grid tau in {0.50, 0.90}!
        for vname in ("H4", "H5", "H6"):
            dagg = dense_aggs[vname]
            for tv in taus:
                fused = fuse_h2_with_dense_fallback(
                    vname, h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], u_guard,
                    dagg, tau_conf=tv, fusion_cfg=r11_2_cfg["dense_fusion"], evidence_cfg=ev_cfg,
                )
                is_prim = abs(tv - tau_primary) < 1e-6
                vres = _eval_variant(
                    vname if is_prim else f"{vname}_tau{int(round(tv*100))}",
                    fused["rows"], fused["masks"], h2_st["protected_seg"], u_guard,
                    m_add_acc=fused["m_add_accepted"], m_guard_v=fused["m_guard"],
                    m_guard_s1_edit=fused["m_guard_in_s1_edit"], m_add_tiny_drop=fused["m_add_dropped_tiny_px"],
                    dense_agg_v=dagg, tau_v=tv, record_primary=is_prim,
                )
                if is_prim:
                    variant_results[vname] = vres
                    variant_results[vname]["fused"] = fused
                    # Also log tau=0.70 into tau_sens_rows so tau-sensitivity CSV has complete {0.50, 0.70, 0.90}
                    tau_sens_rows.append(dict(vres["rec"], variant=f"{vname}_tau70"))

        # Coverage-matched diagnostic: match H5 and H6's M_add pixel budget to H4@0.70!
        h4_target_px = int((variant_results["H4"]["fused"]["m_add_raw"] & non_ui_guard).sum())
        u_unseg_h2 = variant_results["H4"]["fused"]["u_unseg_h2"]
        # Reconstruct exact p_existing for H2
        p_ex = u_guard | h2_st["protected_seg"]
        for rr, mm in zip(h2_st["rows"], h2_st["masks"], strict=True):
            if rr["tier"] != "scene" and (rr["tier"] == "T1" or str(rr["semantic_label"]) not in EDITABLE or not mm.any()):
                p_ex |= mm if mm.any() else box_mask(rr["box_xyxy"], (h, w))
        cm_edit_cats = {"sky_cloud", "road_asphalt", "sidewalk_pavement", "building_house_storefront", "tree_vegetation"}
        cm_sens_cats = {"vehicle_person", "sign_text_marking_geo", "indoor_surface", "other_ambiguous"}
        for vname in ("H4", "H5", "H6"):
            cm = find_coverage_matched_tau(dense_aggs[vname], u_unseg_h2, p_ex, h4_target_px)
            dagg = dense_aggs[vname]
            fused_cm = fuse_h2_with_dense_fallback(
                vname, h2_st["rows"], h2_st["masks"], h2_st["protected_seg"], u_guard,
                dagg, tau_conf=cm["matched_tau"], fusion_cfg=r11_2_cfg["dense_fusion"], evidence_cfg=ev_cfg,
            )
            ma_cm = fused_cm["m_add_accepted"] & non_ui_guard
            mg_cm = fused_cm["m_guard"] & non_ui_guard
            w_ed_m = w_ed_tot_m = w_sn_m = w_sn_tot_m = 0.0
            for pt in r11_1_pts_by_sid.get(sid, []):
                px, py = int(pt["x"]), int(pt["y"])
                if u_guard[py, px]:
                    continue
                wp = float(pt["point_pixel_weight"])
                cat = str(pt["category"])
                if cat in cm_edit_cats:
                    w_ed_tot_m += wp
                    if ma_cm[py, px]:
                        w_ed_m += wp
                elif cat in cm_sens_cats:
                    w_sn_tot_m += wp
                    if ma_cm[py, px]:
                        w_sn_m += wp
            cov_matched_rows.append({
                "sample_id": sid, "condition": cond, "group": group, "variant": vname,
                "target_h4_m_add_px": h4_target_px, "matched_tau": cm["matched_tau"],
                "available_edit_px": cm["available_px"], "realized_m_add_raw_px": cm["realized_px"],
                "realized_m_add_accepted_frac": float(ma_cm.sum()) / a_guard,
                "realized_m_guard_frac": float(mg_cm.sum()) / a_guard,
                "mean_mapped_conf_at_matched": float(dagg["mapped_p_max"][ma_cm].mean()) if ma_cm.any() else float("nan"),
                "mean_entropy_at_matched": float(dagg["mapped_h_norm"][ma_cm].mean()) if ma_cm.any() else float("nan"),
                "r11_1_m_add_edit_weight": w_ed_m, "r11_1_tot_edit_weight": w_ed_tot_m,
                "r11_1_m_add_sens_weight": w_sn_m, "r11_1_tot_sens_weight": w_sn_tot_m,
            })

        # ---- Sample 8 Blinded Audit Points & Render Clean Blinded Sheet ----
        newly_opened_union = (
            variant_results["H1"]["k_to_l"] | variant_results["H1"]["k_to_r"]
            | variant_results["H2"]["k_to_l"] | variant_results["H2"]["k_to_r"]
            | variant_results["H3"]["k_to_l"] | variant_results["H3"]["k_to_r"]
            | variant_results["H4"]["k_to_l"] | variant_results["H4"]["k_to_r"]
            | variant_results["H5"]["k_to_l"] | variant_results["H5"]["k_to_r"]
            | variant_results["H6"]["k_to_l"] | variant_results["H6"]["k_to_r"]
        )
        newly_prot_union = (
            variant_results["H4"]["m_guard"] | variant_results["H5"]["m_guard"] | variant_results["H6"]["m_guard"]
        )
        disagree_h456 = u_unseg_h2 & (
            (dense_aggs["H4"]["mapped_pred"] != dense_aggs["H5"]["mapped_pred"])
            | (dense_aggs["H4"]["mapped_pred"] != dense_aggs["H6"]["mapped_pred"])
            | (dense_aggs["H5"]["mapped_pred"] != dense_aggs["H6"]["mapped_pred"])
        )
        marking_geo_m = (
            h2_st["h2a_released_mask"] | h2_st["h2b_suppressed_mask"] | h2_st["h2b_candidate_only_mask"] | h2_st["t1_raw_after"]
        )
        b_pts = sample_blinded_audit_points(
            sid, src_id, u_guard, newly_opened_union, newly_prot_union, disagree_h456, marking_geo_m,
            r11_2_cfg["blinded_visual_audit"], root_seed=int(r11_2_cfg["root_seed"]),
        )
        for pt in b_pts:
            px, py = int(pt["x"]), int(pt["y"])
            row_m = {
                "condition": cond, "group": group, "country": country, **pt,
                "h0_guard_perm": _cap_name(variant_results["H0_Guard"]["caps_b3"][py, px]),
            }
            for vn in ("H1", "H2", "H3", "H4", "H5", "H6"):
                row_m[f"{vn}_perm"] = _cap_name(variant_results[vn]["caps_b3"][py, px])
            for vn in ("H4", "H5", "H6"):
                row_m[f"{vn}_dense_bucket"] = GEOCERA_DENSE_BUCKETS[int(dense_aggs[vn]["mapped_pred"][py, px])]
                row_m[f"{vn}_conf"] = round(float(dense_aggs[vn]["mapped_p_max"][py, px]), 4)
            blinded_meta_rows.append(row_m)

        sheet = _render_blinded_contact_sheet(sid, rgb_x, b_pts, r11_2_cfg["blinded_visual_audit"])
        _save_jpg(blind_dir / f"{sid}_blinded.jpg", sheet, quality=86)

        # ---- Export Per-Slot Visual Overlays for Interactive H0-H6 HTML Gallery ----
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=82)
        for vn, fn in [("H0", "h0_klr.jpg"), ("H1", "h1_klr.jpg"), ("H2", "h2_klr.jpg"), ("H3", "h3_klr.jpg")]:
            vr = variant_results[vn]
            _save_jpg(sdir / fn, _render_klr(rgb_x, vr["caps_b3"], u0 if vn == "H0" else u_guard, vr["prot_u"], vr["k_sem"], vr["k_xai"], vr["unseg"]))

        _save_jpg(sdir / "h2_marking_diag.jpg", _render_h2_marking_diag(
            rgb_x, h2_st["t1_raw_after"], h2_st["h2a_released_mask"], h2_st["h2b_suppressed_mask"], h2_st["h2b_candidate_only_mask"]
        ))

        for vn in ("H4", "H5", "H6"):
            vr = variant_results[vn]
            dagg = dense_aggs[vn]
            low = vn.lower()
            _save_jpg(sdir / f"{low}_raw_dense.jpg", _render_dense_bucket_map(rgb_x, dagg["mapped_pred"]))
            _save_jpg(sdir / f"{low}_post_xai.jpg", _render_klr(rgb_x, vr["caps_b3"], u_guard, vr["prot_u"], vr["k_sem"], vr["k_xai"], vr["unseg"]))
            _save_jpg(sdir / f"{low}_delta_xai.jpg", _render_delta_and_xai(rgb_x, vr["k_to_l"], vr["k_to_r"], vr["lr_to_k"], vr["m_add_rej"], vr["m_guard"]))
            if vn in ("H4", "H6"):
                _save_jpg(sdir / f"{low}_conf_ent.jpg", _render_conf_entropy_split(dagg["mapped_p_max"], dagg["mapped_h_norm"]))
            if vn == "H4":
                # Pre-XAI semantic editable vs post-XAI overlay
                pre_caps = np.where(vr["sem_edit_pre"], CAP_LIGHT, KEEP).astype(np.uint8)
                _save_jpg(sdir / "h4_pre_xai.jpg", _render_klr(rgb_x, pre_caps, u_guard, vr["prot_u"], vr["k_sem"], np.zeros_like(u_guard), vr["unseg"]))

        _save_jpg(sdir / "h456_disagree.jpg", _render_disagreement(
            rgb_x, dense_aggs["H4"]["mapped_pred"], dense_aggs["H5"]["mapped_pred"], dense_aggs["H6"]["mapped_pred"], u_unseg_h2
        ))
        # Shadow coverage overlay comparing H0 vs H4
        sh_im = rgb_x.astype(np.float32) * 0.55
        h0_lr = (variant_results["H0_Guard"]["caps_b3"] != KEEP) & non_ui_guard
        h4_lr = (variant_results["H4"]["caps_b3"] != KEEP) & non_ui_guard
        sh_im[sh_edges & h0_lr] = (60, 175, 255)
        sh_im[sh_edges & h4_lr & (~h0_lr)] = (40, 245, 115)
        sh_im[sh_edges & (~h4_lr)] = (245, 55, 85)
        _save_jpg(sdir / "shadow_overlay.jpg", np.clip(np.rint(sh_im), 0, 255).astype(np.uint8))

        # Native 1:1 3-panel crop (Orig | H2 K/L/R | H4 Delta+XAI) centered on largest H4 recovery or H2 marking change
        focus_m = variant_results["H4"]["k_to_l"] | variant_results["H4"]["k_to_r"] | variant_results["H4"]["m_guard"]
        if not focus_m.any():
            focus_m = h2_st["h2a_released_mask"] | h2_st["h2b_suppressed_mask"] | variant_results["H2"]["unseg"]
        if focus_m.any():
            ys, xs = np.nonzero(focus_m)
            cy, cx = int(np.median(ys)), int(np.median(xs))
        else:
            cy, cx = h // 2, w // 2
        csz = 384
        y0, x0 = max(0, min(h - csz, cy - csz // 2)), max(0, min(w - csz, cx - csz // 2))
        y1, x1 = y0 + csz, x0 + csz
        h2_klr_im = np.asarray(Image.open(sdir / "h2_klr.jpg"))
        h4_dlt_im = np.asarray(Image.open(sdir / "h4_delta_xai.jpg"))
        strip = Image.new("RGB", (csz * 3 + 12, csz + 26), (16, 20, 28))
        ds = ImageDraw.Draw(strip)
        for pi_idx, (t_str, arr) in enumerate([
            ("1:1 Original X", rgb_x[y0:y1, x0:x1]),
            ("1:1 H2 (Rule+Marking) K/L/R", h2_klr_im[y0:y1, x0:x1]),
            ("1:1 H4 Delta (Cyan/Grn=Open, Org=XAI-Rej, Red=Guard)", h4_dlt_im[y0:y1, x0:x1]),
        ]):
            px_o = pi_idx * (csz + 6)
            ds.rectangle([px_o, 0, px_o + csz, 24], fill=(24, 30, 44))
            ds.text((px_o + 6, 6), t_str, fill=(235, 240, 250))
            strip.paste(Image.fromarray(arr, mode="RGB"), (px_o, 26))
        _save_jpg(sdir / "crop_1to1.jpg", np.asarray(strip, dtype=np.uint8), quality=84)

        slot_meta[sid] = {
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "u0_px": ui_info["u0_px"], "u_extra_px": ui_info["u_extra_px"], "u_guard_px": ui_info["u_guard_px"],
            "is_highlight": sid in set(r11_2_cfg["review_highlight_slots"]),
        }
        if (s_idx + 1) % 4 == 0 or (s_idx + 1) == len(samples):
            print(f"[round11.2] Scored {s_idx + 1}/{len(samples)} slots (StreetCLIP forwards={scorer.forwards}, sc_s={scorer.seconds:.1f}s)", flush=True)

    sc_wall_s = time.perf_counter() - t_sc0
    sc_peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "variant": "Stage2_StreetCLIP_P2",
        "streetclip_total_forwards": scorer.forwards,
        "streetclip_infer_s": round(scorer.seconds, 3),
        "stage_wall_s": round(sc_wall_s, 3),
        "peak_vram_gb": round(sc_peak_gb, 3),
        "per_variant_telemetry": dict(sc_telemetry_by_var),
    })

    # Write all extracted CSVs & JSON
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "tau-sensitivity-metrics.csv", tau_sens_rows)
    _write_csv(out_dir / "per-class-coverage.csv", class_cov_rows)
    _write_csv(out_dir / "per-region-xai.csv", region_xai_rows)
    _write_csv(out_dir / "h2-marking-diagnostics.csv", h2_diag_rows)
    _write_csv(out_dir / "h3-split-detections.csv", h3_det_rows)
    _write_csv(out_dir / "coverage-matched-dense.csv", cov_matched_rows)
    _write_csv(out_dir / "r11-1-480pt-agreement.csv", r11_1_agree_rows)
    _write_csv(out_dir / "blinded-audit-points-meta.csv", blinded_meta_rows)

    wall_tot = time.perf_counter() - t_wall0
    repro = {
        "schema_version": 1,
        "experiment_id": r11_2_cfg["experiment_id"],
        "algorithm_version": R11_2_ALGORITHM_VERSION,
        "run_mode": "smoke_4slots" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "host": platform.node(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_seconds": round(wall_tot, 3),
        "parity_h0": parity_h0,
        "compute_log": compute_log,
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(
        f"[round11.2 run_gpu] DONE {len(samples)} slots in {wall_tot:.2f}s | "
        f"H0 parity={parity_h0['klr_exact']}/{parity_h0['checked']} (max_du={parity_h0['u_max_diff']:.2e}, "
        f"fresh_p2_dcos={parity_h0['fresh_p2_cos_max_diff']:.2e}) | StreetCLIP forwards={scorer.forwards}"
    )


def _cap_name(c: int) -> str:
    return "inpaint" if int(c) == INPAINT else ("light_only" if int(c) == CAP_LIGHT else "keep")


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU — Statistics, Blinded Audit Scoring, Gallery!)
# ---------------------------------------------------------------------------


def run_finalize(args: argparse.Namespace) -> None:
    r11_2_cfg = load_round11_2_config(args.r11_2_config)
    rdir = args.report_dir
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    blind_meta = _read_csv(rdir / "blinded-audit-points-meta.csv")
    blind_ann = _read_csv(rdir / "blinded-audit-annotations.csv")
    r11_1_agr = _read_csv(rdir / "r11-1-480pt-agreement.csv")

    assert len(blind_ann) == len(blind_meta), f"Blinded annotation count mismatch: {len(blind_ann)} vs {len(blind_meta)}"

    # ---- 1. Summary Table Across All / A / B / C / D / Tail / Medium ----
    variants = r11_2_cfg["variants"]
    metrics_sum = [
        "C_pre_frac", "C_post_B3_frac", "C_post_B2_frac", "L_frac", "R_frac",
        "R_sky_frac", "R_road_frac", "R_sidewalk_frac",
        "K_unseg_frac", "K_semantic_frac", "K_xai_frac",
        "K_to_L_frac", "K_to_R_frac", "L_to_K_frac", "R_to_K_frac",
        "M_add_gross_frac", "M_guard_total_frac", "M_guard_in_s1_edit_frac",
        "XAI_retention_M_add", "orig_T1_retained_frac", "orig_PV_retained_frac",
        "shadow_edge_editable_frac", "paired_shade_editable_frac",
        "edit_cc_count", "t1_marking_cc_count", "n_s2_regions",
    ]
    n_boot = int(r11_2_cfg["statistics"]["bootstrap_resamples"])
    b_seed = int(r11_2_cfg["statistics"]["bootstrap_seed"])
    rng = np.random.default_rng(b_seed)

    summary_rows: list[dict[str, Any]] = []
    for scope_name, flt in [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("B", lambda r: r["condition"] == "B"),
        ("C", lambda r: r["condition"] == "C"),
        ("D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
        ("No_B06_B07_B08", lambda r: r["sample_id"] not in {"B06", "B07", "B08"}),
        ("No_B02_C03", lambda r: r["sample_id"] not in {"B02", "C03"}),
    ]:
        for vn in variants:
            sub = [r for r in per_slot if r["variant"] == vn and flt(r)]
            if not sub:
                continue
            n_src = len(sub)
            denoms = np.array([float(r["denom_non_ui_guard_px"]) for r in sub], dtype=np.float64)
            b_idx = rng.integers(0, n_src, size=(n_boot, n_src))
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

    # ---- 2. Paired Comparisons with Holm-Bonferroni per Hypothesis Family ----
    by_sv = {(r["sample_id"], r["variant"]): r for r in per_slot}
    all_sids = sorted({r["sample_id"] for r in per_slot})
    paired_rows: list[dict[str, Any]] = []
    pair_metrics = ["C_post_B3_frac", "C_pre_frac", "L_frac", "R_frac", "K_unseg_frac", "shadow_edge_editable_frac", "t1_marking_cc_count"]

    for scope_name, flt_s in [
        ("All", lambda s: True),
        ("A", lambda s: s.startswith("A")),
        ("B", lambda s: s.startswith("B")),
        ("C", lambda s: s.startswith("C")),
        ("D", lambda s: s.startswith("D")),
        ("No_B06_B07_B08", lambda s: s not in {"B06", "B07", "B08"}),
        ("No_B02_C03", lambda s: s not in {"B02", "C03"}),
    ]:
        sids_sc = [s for s in all_sids if flt_s(s)]
        for fam_name, pairs in r11_2_cfg["statistics"]["hypothesis_families"].items():
            for mc in pair_metrics:
                fam_res = []
                for va, vb in pairs:
                    va_arr = np.array([_flt(by_sv[(s, va)][mc]) for s in sids_sc], dtype=np.float64)
                    vb_arr = np.array([_flt(by_sv[(s, vb)][mc]) for s in sids_sc], dtype=np.float64)
                    st = paired_source_comparison(
                        va_arr, vb_arr,
                        bootstrap_resamples=n_boot,
                        permutation_resamples=int(r11_2_cfg["statistics"]["permutation_resamples"]),
                        seed=b_seed,
                    )
                    fam_res.append((va, vb, st))
                p_adj = holm_bonferroni([x[2]["p_perm"] for x in fam_res])
                for (va, vb, st), padj in zip(fam_res, p_adj, strict=True):
                    paired_rows.append({
                        "scope": scope_name, "family": fam_name, "comparison": f"{va} - {vb}",
                        "metric": mc, **st, "p_perm_holm": padj,
                    })
    _write_csv(rdir / "paired-comparisons.csv", paired_rows)

    # ---- 3. Score Blinded 320-Point Visual Audit + Round 11.1 480-Point Agreement ----
    EDIT_CATS = {"sky_cloud", "road_asphalt", "sidewalk_pavement", "building_house_storefront", "tree_vegetation"}
    OPT_CATS = {"wall_fence", "grass_field"}
    GEO_SENS_CATS = {"vehicle_person", "sign_text_marking_geo", "indoor_surface", "other_ambiguous"}
    SEM_KEEP_CATS = {"mountain_rock_soil", "water"}

    ann_by_key = {(r["sample_id"], int(r["point_index"])): r for r in blind_ann}
    blind_scored_rows: list[dict[str, Any]] = []
    for vn in ("H0_Guard", "H1", "H2", "H3", "H4", "H5", "H6"):
        col_p = "h0_guard_perm" if vn == "H0_Guard" else f"{vn}_perm"
        n_opened = 0; w_opened = 0.0
        n_open_true_edit = 0; w_open_true_edit = 0.0
        n_open_wall_grass = 0; w_open_wall_grass = 0.0
        n_open_sem_keep = 0; w_open_sem_keep = 0.0
        n_open_geo_sens = 0; w_open_geo_sens = 0.0
        n_guard_true_sens = 0; n_guard_tot = 0
        for m in blind_meta:
            a = ann_by_key[(m["sample_id"], int(m["point_index"]))]
            cat = str(a["category"]).strip()
            w_pt = float(m["point_pixel_weight"])
            p_cur = m[col_p]
            p_base = m["h0_guard_perm"]
            if p_base == "keep" and p_cur != "keep":
                n_opened += 1; w_opened += w_pt
                if cat in EDIT_CATS:
                    n_open_true_edit += 1; w_open_true_edit += w_pt
                elif cat in OPT_CATS:
                    n_open_wall_grass += 1; w_open_wall_grass += w_pt
                elif cat in SEM_KEEP_CATS:
                    n_open_sem_keep += 1; w_open_sem_keep += w_pt
                else:
                    n_open_geo_sens += 1; w_open_geo_sens += w_pt
            if p_base != "keep" and p_cur == "keep":
                n_guard_tot += 1
                if cat in GEO_SENS_CATS or cat in SEM_KEEP_CATS:
                    n_guard_true_sens += 1

        blind_scored_rows.append({
            "variant": vn,
            "annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth",
            "n_newly_opened_pts": n_opened,
            "opened_true_editable_pts": n_open_true_edit,
            "opened_wall_grass_pts": n_open_wall_grass,
            "opened_sem_keep_pts": n_open_sem_keep,
            "opened_geo_sensitive_leak_pts": n_open_geo_sens,
            "weighted_true_editable_rate": w_open_true_edit / w_opened if w_opened > 0 else float("nan"),
            "weighted_false_opening_all_non_edit_rate": (w_opened - w_open_true_edit) / w_opened if w_opened > 0 else float("nan"),
            "weighted_geo_sensitive_leak_rate": w_open_geo_sens / w_opened if w_opened > 0 else float("nan"),
            "n_newly_locked_pts": n_guard_tot,
            "newly_locked_true_protected_pts": n_guard_true_sens,
        })
    _write_csv(rdir / "blinded-audit-summary.csv", blind_scored_rows)

    # Also summarize Round 11.1 480-point agreement per variant!
    r11_1_sum_rows: list[dict[str, Any]] = []
    for vn in variants:
        sub = [r for r in r11_1_agr if r["variant"] == vn and r["in_u_guard"] != "True"]
        w_ed_tot = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in EDIT_CATS)
        w_ed_open = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in EDIT_CATS and r["is_opened"] == "True")
        w_sens_tot = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in GEO_SENS_CATS)
        w_sens_open = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in GEO_SENS_CATS and r["is_opened"] == "True")
        w_sem_tot = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in SEM_KEEP_CATS)
        w_sem_open = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in SEM_KEEP_CATS and r["is_opened"] == "True")
        w_opt_tot = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in OPT_CATS)
        w_opt_open = sum(float(r["point_pixel_weight"]) for r in sub if r["e3_category"] in OPT_CATS and r["is_opened"] == "True")
        r11_1_sum_rows.append({
            "variant": vn,
            "annotator_type": "agent_qualitative_visual_annotation_not_human_ground_truth",
            "r11_1_editable_recovered_rate": w_ed_open / max(w_ed_tot, 1.0),
            "r11_1_wall_grass_opened_rate": w_opt_open / max(w_opt_tot, 1.0),
            "r11_1_sem_keep_opened_rate": w_sem_open / max(w_sem_tot, 1.0),
            "r11_1_geo_sensitive_leak_rate": w_sens_open / max(w_sens_tot, 1.0),
            "n_geo_sensitive_leaked_pts": sum(1 for r in sub if r["e3_category"] in GEO_SENS_CATS and r["is_opened"] == "True"),
            "n_sem_keep_opened_pts": sum(1 for r in sub if r["e3_category"] in SEM_KEEP_CATS and r["is_opened"] == "True"),
        })
    _write_csv(rdir / "r11-1-480pt-summary.csv", r11_1_sum_rows)

    print(f"[round11.2 finalize] Wrote summary-metrics.csv, paired-comparisons.csv, blinded-audit-summary.csv, r11-1-480pt-summary.csv")


def main() -> None:
    p = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.2 Hybrid Stage 1 & XAI Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("run_gpu", help="Run H0-H6 Stage 1-2 GPU inference & XAI on UIT MIG 18GB")
    pg.add_argument("--config", type=Path, required=True)
    pg.add_argument("--r11-2-config", type=Path, required=True)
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
    pg.add_argument("--cache-dir", type=Path, required=True)
    pg.add_argument("--out", type=Path, required=True)
    pg.add_argument("--smoke", action="store_true")

    pf = sub.add_parser("finalize", help="Compute local statistics and score blinded visual audit")
    pf.add_argument("--r11-2-config", type=Path, required=True)
    pf.add_argument("--report-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "run_gpu":
        run_gpu(args)
    elif args.cmd == "finalize":
        run_finalize(args)


if __name__ == "__main__":
    main()
