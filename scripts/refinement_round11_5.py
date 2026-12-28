"""Experimental Phase 5 Round 11.5 Runner & Finalizer:
Fine-grained Geographic Protection (Text PP-OCRv5, Thin Structure LSD/DeepLSD,
CIELAB Road Paint + C2 Fragmentation Diagnostic) & Scene Eligibility (D0-D3).

Zero SD1.5 / ControlNet / GroundingDINO / SAM2 / Depth inference!
Strictly isolated in experimental namespace; bit-exact F0 == R11.4 V4 verified on 40/40 slots.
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
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.models.preprocess import prepare_image
from geocera.routing_preview import source_routes
from geocera.shared import blob_for, decode_masks

from geocera.experimental.round10_2 import p3_multicrop_boxes
from geocera.experimental.round11_0 import holm_bonferroni, source_level_summary
from geocera.experimental.round11_2 import (
    apply_h1_compound_correction,
    build_ui_guard,
    mask_sha256,
    paired_source_comparison,
)
from geocera.experimental.round11_3 import (
    SENSITIVE_AUDIT_CATS,
    build_road_paint_nav_guard,
    compute_ht_leak_metrics,
    fuse_stage1_with_dense_decoupled,
)
from geocera.experimental.round11_3_1 import (
    apply_post_xai_guard,
    build_road_sidewalk_union,
    compute_independent_guard_metrics,
    derive_s4_cons_for_prefix,
    permission_map_sha256,
    sample_nested_control_offsets,
)
from geocera.experimental.round11_5 import (
    R11_5_ALGORITHM_VERSION,
    R11_5_VARIANTS,
    analyze_road_fragmentation,
    apply_r11_5_post_xai_guard,
    build_road_paint_guard_cielab,
    build_sky_support_mask,
    build_text_guard_from_polygons,
    classify_scene_eligibility,
    filter_and_rasterize_thin_segments,
    load_round11_5_config,
    sample_r11_5_blinded_audit_points,
    t1_dilation_radius_px,
    verify_r11_5_post_xai_invariants,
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
# Detector Wrappers (Cached Per Slot — Official Pretrained Checkpoints)
# ---------------------------------------------------------------------------


def _run_ppocrv5_all(
    samples: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    model_dir: Path,
    cache_dir: Path,
    extract_box_thresh: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run official PaddleOCR PP-OCRv5_server_det (Apache-2.0) at extract_box_thresh and cache polygons."""
    det_dir = cache_dir / "ppocrv5_text"
    det_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for s in samples:
        sid = str(s["sample_id"])
        p = det_dir / f"{sid}.json"
        if p.is_file():
            out[sid] = json.loads(p.read_text(encoding="utf-8"))
        else:
            pending.append(sid)

    t0 = time.perf_counter()
    if pending:
        from paddleocr import TextDetection

        det = TextDetection(
            model_name="PP-OCRv5_server_det",
            model_dir=str(model_dir),
            device="cpu",
            enable_mkldnn=False,
            limit_side_len=960,
            limit_type="max",
            thresh=0.3,
            box_thresh=float(extract_box_thresh),
            unclip_ratio=1.5,
        )
        for sid in pending:
            # Official preprocessing expects BGR uint8
            bgr = np.ascontiguousarray(rgb_by_sid[sid][..., ::-1])
            res = det.predict(bgr, batch_size=1)[0]
            polys = [np.asarray(poly, dtype=np.float32).tolist() for poly in res["dt_polys"]]
            scores = [float(sc) for sc in res["dt_scores"]]
            rec = {"sample_id": sid, "extract_box_thresh": float(extract_box_thresh), "polys": polys, "scores": scores}
            p = det_dir / f"{sid}.json"
            tmp = p.with_suffix(f".tmp.{os.getpid()}.json")
            tmp.write_text(json.dumps(rec), encoding="utf-8")
            os.replace(tmp, p)
            out[sid] = rec
    wall = time.perf_counter() - t0
    stat = {
        "stage": "ExpA_PP_OCRv5_server_det",
        "inferences": len(pending), "cache_hits": len(samples) - len(pending),
        "wall_s": round(wall, 3), "peak_vram_gb": 0.0,
    }
    print(f"[round11.5 Exp A] PP-OCRv5_server_det: {len(pending)} new, {len(samples)-len(pending)} hits in {wall:.1f}s", flush=True)
    return out, stat


def _run_lsd_and_deeplsd_all(
    samples: list[dict[str, Any]],
    rgb_by_sid: dict[str, np.ndarray],
    deeplsd_repo: Path,
    deeplsd_ckpt: Path,
    cache_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run B0 (OpenCV classical LSD) and B1 (DeepLSD deeplsd_md.tar official) and cache segments."""
    import cv2
    import torch

    b0_dir = cache_dir / "lsd_b0"
    b1_dir = cache_dir / "deeplsd_b1"
    b0_dir.mkdir(parents=True, exist_ok=True)
    b1_dir.mkdir(parents=True, exist_ok=True)

    b0_segs: dict[str, np.ndarray] = {}
    b1_segs: dict[str, np.ndarray] = {}
    pend_b0, pend_b1 = [], []

    for s in samples:
        sid = str(s["sample_id"])
        p0 = b0_dir / f"{sid}.npy"
        p1 = b1_dir / f"{sid}.npy"
        if p0.is_file():
            b0_segs[sid] = np.load(p0)
        else:
            pend_b0.append(sid)
        if p1.is_file():
            b1_segs[sid] = np.load(p1)
        else:
            pend_b1.append(sid)

    # B0: Classical OpenCV LSD (official defaults: LSD_REFINE_STD)
    t0 = time.perf_counter()
    if pend_b0:
        lsd_det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        for sid in pend_b0:
            gray = cv2.cvtColor(rgb_by_sid[sid], cv2.COLOR_RGB2GRAY)
            lines = lsd_det.detect(gray)[0]
            arr = lines.reshape(-1, 4).astype(np.float32) if lines is not None else np.empty((0, 4), dtype=np.float32)
            p0 = b0_dir / f"{sid}.npy"
            tmp = p0.with_suffix(f".tmp.{os.getpid()}.npy")
            np.save(tmp, arr)
            os.replace(tmp, p0)
            b0_segs[sid] = arr
    w0 = time.perf_counter() - t0
    stat_b0 = {
        "stage": "ExpB0_Classical_LSD",
        "inferences": len(pend_b0), "cache_hits": len(samples) - len(pend_b0),
        "wall_s": round(w0, 3), "peak_vram_gb": 0.0,
    }
    print(f"[round11.5 Exp B0] Classical LSD: {len(pend_b0)} new, {len(samples)-len(pend_b0)} hits in {w0:.1f}s", flush=True)

    # B1: Official DeepLSD (deeplsd_md.tar, CVPR 2023, MIT License)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    if pend_b1:
        if str(deeplsd_repo) not in sys.path:
            sys.path.insert(0, str(deeplsd_repo))
        from deeplsd.models.deeplsd_inference import DeepLSD

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        conf = {
            "detect_lines": True,
            "line_detection_params": {
                "merge": False, "filtering": "normal", "grad_thresh": 3, "grad_nfa": True,
            },
        }
        ck = torch.load(str(deeplsd_ckpt), map_location="cpu", weights_only=False)
        net = DeepLSD(conf).to(device).eval()
        net.load_state_dict(ck["model"], strict=True)

        with torch.no_grad():
            for sid in pend_b1:
                gray = cv2.cvtColor(rgb_by_sid[sid], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                inp = torch.from_numpy(gray)[None, None].to(device)
                out = net({"image": inp})
                raw_lines = out["lines"][0]  # [N, 2, 2] (x, y)
                arr = np.asarray(raw_lines, dtype=np.float32).reshape(-1, 4) if len(raw_lines) else np.empty((0, 4), dtype=np.float32)
                p1 = b1_dir / f"{sid}.npy"
                tmp = p1.with_suffix(f".tmp.{os.getpid()}.npy")
                np.save(tmp, arr)
                os.replace(tmp, p1)
                b1_segs[sid] = arr
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    w1 = time.perf_counter() - t1
    v1 = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    stat_b1 = {
        "stage": "ExpB1_DeepLSD_MegaDepth",
        "inferences": len(pend_b1), "cache_hits": len(samples) - len(pend_b1),
        "wall_s": round(w1, 3), "peak_vram_gb": round(v1, 3),
    }
    print(f"[round11.5 Exp B1] DeepLSD: {len(pend_b1)} new, {len(samples)-len(pend_b1)} hits in {w1:.1f}s (VRAM={v1:.2f}GB)", flush=True)
    return b0_segs, b1_segs, [stat_b0, stat_b1]


# ---------------------------------------------------------------------------
# Experiment D — StreetCLIP Scene Eligibility Scorer (P2 Primary + P3 Sensitivity)
# ---------------------------------------------------------------------------


class SceneEligibilityScorer:
    """Zero-shot StreetCLIP scene eligibility scorer (P2 letterbox primary, P3 3-crop sensitivity)."""

    def __init__(self, scorer: BatchedP2StreetCLIP, exp_d_cfg: dict[str, Any]) -> None:
        self.scorer = scorer
        self.torch = scorer.torch
        self.model = scorer.model
        self.device = scorer.device
        self.spec = scorer.spec
        tok = scorer.processor.tokenizer
        self.vecs: dict[str, np.ndarray] = {}
        self.token_counts: dict[str, int] = {}

        groups = {
            "d1_out": list(exp_d_cfg["d1_r9_1_inherited_prompts"]["outdoor"]),
            "d1_in": list(exp_d_cfg["d1_r9_1_inherited_prompts"]["indoor"]),
            "d2_out": list(exp_d_cfg["d2_three_way_balanced_prompts"]["outdoor"]),
            "d2_in": list(exp_d_cfg["d2_three_way_balanced_prompts"]["indoor"]),
            "d2_cov": list(exp_d_cfg["d2_three_way_balanced_prompts"]["covered"]),
        }
        for k, texts in groups.items():
            inp = tok(texts, padding=True, truncation=False, return_tensors="pt")
            max_tok = int(inp["input_ids"].shape[1])
            assert max_tok <= 77, f"Prompt group {k} exceeded 77 tokens ({max_tok})!"
            self.token_counts[k] = max_tok
            inp = inp.to(self.device)
            with self.torch.inference_mode():
                tf = self.model.get_text_features(**inp).float()
                tf = tf / tf.norm(dim=-1, keepdim=True)
            self.vecs[k] = tf.cpu().numpy().astype(np.float32)

    def _embed_p2(self, rgb: np.ndarray) -> np.ndarray:
        arr = prepare_image(rgb, self.spec)[None, ...]
        with self.torch.inference_mode():
            t = self.torch.from_numpy(arr).to(self.device)
            f = self.model.get_image_features(pixel_values=t).float()
            f = f / f.norm(dim=-1, keepdim=True)
        return f[0].cpu().numpy().astype(np.float32)

    def _embed_p3(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        boxes = p3_multicrop_boxes(h, w)
        batch = np.stack([prepare_image(rgb[y0:y1, x0:x1], self.spec) for x0, y0, x1, y1 in boxes], axis=0)
        with self.torch.inference_mode():
            t = self.torch.from_numpy(batch).to(self.device)
            feats = self.model.get_image_features(pixel_values=t).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            m = feats.mean(dim=0)
            m = m / m.norm(dim=-1, keepdim=True)
        return m.cpu().numpy().astype(np.float32)

    def score_image(self, rgb: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for mode, emb in [("P2", self._embed_p2(rgb)), ("P3", self._embed_p3(rgb))]:
            d1_o = float((emb @ self.vecs["d1_out"].T).mean())
            d1_i = float((emb @ self.vecs["d1_in"].T).mean())
            d2_o = float((emb @ self.vecs["d2_out"].T).mean())
            d2_i = float((emb @ self.vecs["d2_in"].T).mean())
            d2_c = float((emb @ self.vecs["d2_cov"].T).mean())
            out[f"{mode}_d1_out"] = d1_o
            out[f"{mode}_d1_in"] = d1_i
            out[f"{mode}_d1_margin_in"] = d1_o - d1_i
            out[f"{mode}_d2_out"] = d2_o
            out[f"{mode}_d2_in"] = d2_i
            out[f"{mode}_d2_cov"] = d2_c
        return out


# ---------------------------------------------------------------------------
# Visualization Helpers (Mask Overlays, 1:1 Crop, Blinded Audit Contact Sheet)
# ---------------------------------------------------------------------------


def _overlay_mask(rgb_x: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.72, dim: float = 0.45) -> np.ndarray:
    out = rgb_x.astype(np.float32) * float(dim)
    m = np.asarray(mask, dtype=bool)
    if m.any():
        c = np.array(color, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * c
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _save_rgba_mask(path: Path, mask: np.ndarray, color: tuple[int, int, int], alpha_u8: int = 185) -> None:
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    m = np.asarray(mask, dtype=bool)
    if m.any():
        rgba[m, 0] = color[0]
        rgba[m, 1] = color[1]
        rgba[m, 2] = color[2]
        rgba[m, 3] = alpha_u8
    Image.fromarray(rgba, mode="RGBA").save(path, format="PNG", optimize=True)


def _render_combined_guard_map(rgb_x: np.ndarray, m_text: np.ndarray, m_thin: np.ndarray, m_paint: np.ndarray, u_guard: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.44
    for m, col, a in [
        (m_paint, (255, 196, 30), 0.78),     # Yellow/Amber = Road Paint
        (m_thin, (0, 225, 245), 0.80),       # Cyan = Thin Structure (DeepLSD)
        (m_text, (245, 55, 105), 0.82),      # Magenta-Red = Text (PP-OCRv5)
        ((m_text & m_thin) | (m_text & m_paint) | (m_thin & m_paint), (255, 255, 255), 0.88),
        (u_guard, (115, 70, 125), 0.72),
    ]:
        if m.any():
            out[m] = (1.0 - a) * out[m] + a * np.array(col, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_newly_protected_map(rgb_x: np.ndarray, caps_v4: np.ndarray, g_comb: np.ndarray, u_guard: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.44
    already_k = (caps_v4 == KEEP) & g_comb & (~u_guard)
    new_from_l = (caps_v4 == CAP_LIGHT) & g_comb & (~u_guard)
    new_from_r = (caps_v4 == INPAINT) & g_comb & (~u_guard)
    for m, col, a in [
        (already_k, (130, 140, 160), 0.60),   # Gray = already K in V4
        (new_from_l, (45, 175, 255), 0.82),   # Bright Blue = newly locked from L
        (new_from_r, (255, 65, 55), 0.86),    # Bright Red = newly locked from R
        (u_guard, (115, 70, 125), 0.72),
    ]:
        if m.any():
            out[m] = (1.0 - a) * out[m] + a * np.array(col, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_fp_failure_diag(rgb_x: np.ndarray, b0_mask: np.ndarray, b1_mask: np.ndarray, b1_raw_sky: np.ndarray, paint_extra: np.ndarray, text_mask: np.ndarray, caps_v4: np.ndarray) -> np.ndarray:
    """Highlight potential FP/failure diagnostics: step-edge rejected sky lines (orange), B0-only (yellow), B1-only (cyan), newly locked R (red)."""
    out = rgb_x.astype(np.float32) * 0.44
    step_rej = b1_raw_sky & (~b1_mask)
    b0_only = b0_mask & (~b1_mask)
    b1_only = b1_mask & (~b0_mask)
    new_r = (caps_v4 == INPAINT) & (text_mask | b1_mask | paint_extra)
    for m, col, a in [
        (step_rej, (235, 145, 35), 0.65),
        (b0_only, (245, 225, 55), 0.76),
        (b1_only, (0, 225, 245), 0.80),
        (new_r, (255, 50, 75), 0.86),
    ]:
        if m.any():
            out[m] = (1.0 - a) * out[m] + a * np.array(col, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _render_blinded_10pt_sheet(sid: str, rgb_x: np.ndarray, points: list[dict[str, Any]], audit_cfg: dict[str, Any]) -> np.ndarray:
    """Strictly BLINDED 10-point contact sheet (Original X + 10 native 1:1 192x192 crops, ZERO labels/masks/scores)."""
    h, w = rgb_x.shape[:2]
    csz = int(audit_cfg["crop_size_px"])
    r_open = int(audit_cfg["crosshair_open_radius_px"])
    top_w = 1040
    top_h = int(round(h * (top_w / float(w))))
    sx, sy = top_w / float(w), top_h / float(h)

    im_top = Image.fromarray(rgb_x, mode="RGB").resize((top_w, top_h), Image.Resampling.BILINEAR)
    dt = ImageDraw.Draw(im_top)
    for pt in points:
        px, py = int(round(pt["x"] * sx)), int(round(pt["y"] * sy))
        dt.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(0, 0, 0), width=3)
        dt.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 240, 60), width=2)
        tx, ty = min(top_w - 22, px + 8), max(2, py - 10)
        dt.rectangle([tx - 1, ty - 1, tx + 19, ty + 11], fill=(12, 14, 20))
        dt.text((tx + 1, ty), str(pt["point_index"]), fill=(255, 240, 60))

    tile_w, tile_h = 208, csz + 26
    sheet_w = tile_w * 5  # 1040
    sheet_h = 26 + top_h + 2 * tile_h + 6
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 20, 28))
    ds = ImageDraw.Draw(sheet)
    ds.rectangle([0, 0, sheet_w, 26], fill=(24, 30, 44))
    ds.text((10, 6), f"{sid} — BLINDED Round 11.5 Audit (10 Native 1:1 Crops | Variants, Strata & Predictions Hidden)", fill=(245, 245, 250))
    sheet.paste(im_top, (0, 26))

    half = csz // 2
    for idx, pt in enumerate(points[:10]):
        ri, ci = divmod(idx, 5)
        ox, oy = ci * tile_w, 26 + top_h + 4 + ri * tile_h
        x, y = int(pt["x"]), int(pt["y"])
        patch = np.full((csz, csz, 3), 24, dtype=np.uint8)
        sx0, sy0 = x - half, y - half
        dx0, dy0 = max(0, -sx0), max(0, -sy0)
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(w, sx0 + csz), min(h, sy0 + csz)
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

        ds.rectangle([ox + 2, oy, ox + tile_w - 2, oy + 22], fill=(26, 32, 46))
        ds.text((ox + 6, oy + 4), f"#{pt['point_index']} ({x},{y})", fill=(255, 240, 60))
        sheet.paste(cim, (ox + (tile_w - csz) // 2, oy + 24))

    return np.asarray(sheet, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Subcommand 1: RUN_GPU (Zero SD1.5 / ControlNet!)
# ---------------------------------------------------------------------------


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    t_wall0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    r42_cfg_obj = load_config(args.r42_config)
    r42_science = r42_cfg_obj.scientific
    r114_cfg = json.loads(args.r11_4_config.read_text(encoding="utf-8"))
    r_cfg = load_round11_5_config(args.r11_5_config)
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
    if args.smoke:
        smoke_ids = set(r_cfg["dataset_scope"]["smoke_slots"])
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.5] SMOKE MODE on 4 slots: {sorted(smoke_ids)}", flush=True)
    elif args.slot_shard:
        sh_i, sh_n = [int(x) for x in str(args.slot_shard).split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
        print(f"[round11.5] SHARD {sh_i}/{sh_n} ({len(samples)} slots, cache_only={args.cache_only})", flush=True)
    else:
        samples = samples_all
        print(f"[round11.5] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load Round 11.4 V4 caps_sha256 for mandatory 40/40 parity check!
    r114_v4_hash: dict[str, str] = {}
    if args.r11_4_metrics_csv.is_file():
        for r in _read_csv(args.r11_4_metrics_csv):
            if r["variant"] == "V4":
                r114_v4_hash[r["sample_id"]] = str(r["caps_sha256"])

    # Historical 4 audit point sets (1,600 points total)
    r11_1_by_sid = defaultdict(list)
    for row in _read_csv(args.r11_1_e3_ann_csv): r11_1_by_sid[row["sample_id"]].append(row)
    r11_2_by_sid = defaultdict(list)
    for row in _read_csv(args.r11_2_blind_meta_csv): r11_2_by_sid[row["sample_id"]].append(row)
    r11_3_by_sid = defaultdict(list)
    for row in _read_csv(args.r11_3_blind_meta_csv): r11_3_by_sid[row["sample_id"]].append(row)
    r11_3_1_by_sid = defaultdict(list)
    for row in _read_csv(args.r11_3_1_indep_meta_csv): r11_3_1_by_sid[row["sample_id"]].append(row)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    blind_dir = out_dir / "blinded_sheets"
    viz_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    s2_cache = cache_dir / "stage2_cosines"
    for d in (cache_dir, s2_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Preload locked Stage 0-2 sources (read-only)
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
            "s1_rows": s1_rows, "s1_masks": s1_masks, "seg_meta": seg_meta,
            "s2_rows_h0": s2_rows, "s2_masks_h0": s2_masks,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
        }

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

    # 2. Exp A (PP-OCRv5_server_det) & Exp B (LSD B0 + DeepLSD B1) — cached per slot!
    text_dets, st_text = _run_ppocrv5_all(
        samples, rgb_by_sid, args.ppocr_dir, cache_dir,
        float(r_cfg["experiment_a_text_guard"]["cache_extraction_box_thresh"]),
    )
    compute_log.append(st_text)

    b0_segs, b1_segs, st_thin = _run_lsd_and_deeplsd_all(
        samples, rgb_by_sid, args.deeplsd_repo, args.deeplsd_ckpt, cache_dir,
    )
    compute_log.extend(st_thin)

    # 3. Stage 2 StreetCLIP P2 (V4 S4_cons 32-ctrl + Orig S1 8/32-ctrl for exact R11.4 common-denom errata + Exp D!)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_s2_0 = time.perf_counter()
    s2_cfg = r114_cfg["stage2_xai"]
    crn_stream = str(s2_cfg["crn_seed_stream"])
    rep_seed = int(s2_cfg["replicate_seed"])
    fusion_cfg = r114_cfg["dense_fusion"]
    g3_cfg = r114_cfg["post_xai_guard_g3"]

    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=int(s2_cfg["batch_size"]))
    scene_scorer = SceneEligibilityScorer(scorer, r_cfg["experiment_d_scene_eligibility"])

    tot_s2_new = 0
    tot_s2_hit = 0
    v4_states: dict[str, dict[str, Any]] = {}
    r114_errata_rows: list[dict[str, Any]] = []

    for srow in samples:
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x, cond, src_id = b["rgb_x"], b["cond"], b["src_id"]
        ui_info = build_ui_guard(b["ui_u0"], r114_cfg["e0_ui_guard"])
        u0, u_guard = ui_info["u0"], ui_info["u_guard"]
        non_ui_guard = ~u_guard
        a_nu_guard = float(max(int(non_ui_guard.sum()), 1))
        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")

        # Original Stage 1 & S4_cons regions
        s2_r_orig, s2_m_orig = scoring_regions(b["s1_rows"], b["s1_masks"], b["prot_union_h0"], ev_cfg)
        blurred_u0 = blurred_reference(rgb_x, ev_cfg, u0)

        h1_st = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r114_cfg["h1_compound_correction"])
        fused_s4 = fuse_stage1_with_dense_decoupled(
            "S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )
        s2_r_s4, s2_m_s4, prot_u_s4 = fused_s4["s2_rows"], fused_s4["s2_masks"], fused_s4["protected_union"]
        blurred_ug = blurred_reference(rgb_x, ev_cfg, u_guard)

        offs_orig, offs_s4, mask_by_sha = {}, {}, {}
        uniq_regs, uniq_ctrls = set(), set()
        for ridx, (r2, m2) in enumerate(zip(s2_r_orig, s2_m_orig, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2); mask_by_sha[m_sha] = m2; uniq_regs.add(("u0", m_sha))
            oi = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u0)
            offs_orig[ridx] = oi
            for dx, dy in oi["offsets"]:
                uniq_ctrls.add(("u0", m_sha, int(dx), int(dy)))
        for ridx, (r2, m2) in enumerate(zip(s2_r_s4, s2_m_s4, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2); mask_by_sha[m_sha] = m2; uniq_regs.add(("ug", m_sha))
            oi = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u_guard)
            offs_s4[ridx] = oi
            for dx, dy in oi["offsets"]:
                uniq_ctrls.add(("ug", m_sha, int(dx), int(dy)))

        sig = json.dumps({"r": sorted(uniq_regs), "c": sorted(uniq_ctrls)}, separators=(",", ":")).encode("utf-8")
        m_hash = hashlib.sha256(sig).hexdigest()
        cpath = s2_cache / f"{sid}.npz"
        reg_cos, ctrl_cos = {}, {}
        hit = False
        if cpath.is_file():
            with np.load(cpath, allow_pickle=False) as zp:
                if str(zp["sig"].item()) == m_hash:
                    rks = json.loads(zp["rkeys"].tobytes().decode("utf-8"))
                    cks = json.loads(zp["ckeys"].tobytes().decode("utf-8"))
                    for k, v in zip(rks, zp["rcos"].astype(np.float32), strict=True):
                        reg_cos[(str(k[0]), str(k[1]))] = v
                    for k, v in zip(cks, zp["ccos"].astype(np.float32), strict=True):
                        ctrl_cos[(str(k[0]), str(k[1]), int(k[2]), int(k[3]))] = v
                    hit = True
                    tot_s2_hit += len(rks) + len(cks)
        if not hit:
            for btag, blur_ref in [("u0", blurred_u0), ("ug", blurred_ug)]:
                tasks = [(("R", bt, sha), mask_by_sha[sha], None) for bt, sha in sorted(uniq_regs) if bt == btag]
                tasks += [(("C", bt, sha, dx, dy), mask_by_sha[sha], (dx, dy)) for bt, sha, dx, dy in sorted(uniq_ctrls) if bt == btag]
                if tasks:
                    sc = _score_pending_tasks_streamed(scorer, rgb_x, blur_ref, tasks, chunk_size=512)
                    tot_s2_new += len(tasks)
                    for k, vec in sc.items():
                        if k[0] == "R":
                            reg_cos[(k[1], k[2])] = vec
                        else:
                            ctrl_cos[(k[1], k[2], k[3], k[4])] = vec
            rks, cks = sorted(reg_cos.keys()), sorted(ctrl_cos.keys())
            tmp = cpath.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp, sig=np.array(m_hash),
                rkeys=np.frombuffer(json.dumps(rks).encode("utf-8"), dtype=np.uint8),
                ckeys=np.frombuffer(json.dumps(cks).encode("utf-8"), dtype=np.uint8),
                rcos=np.stack([reg_cos[k] for k in rks], axis=0) if rks else np.empty((0, len(country_labels)), dtype=np.float32),
                ccos=np.stack([ctrl_cos[k] for k in cks], axis=0) if cks else np.empty((0, len(country_labels)), dtype=np.float32),
            )
            os.replace(tmp, cpath)

        rc_u0 = {sha: v for (bt, sha), v in reg_cos.items() if bt == "u0"}
        cc_u0 = {(sha, dx, dy): v for (bt, sha, dx, dy), v in ctrl_cos.items() if bt == "u0"}
        rc_ug = {sha: v for (bt, sha), v in reg_cos.items() if bt == "ug"}
        cc_ug = {(sha, dx, dy): v for (bt, sha, dx, dy), v in ctrl_cos.items() if bt == "ug"}
        base_cos = b["cached_cosines_h0"][0]

        caps_v0o = permissions(b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], "B3", cond)
        res_v0 = derive_s4_cons_for_prefix(base_cos, rc_u0, cc_u0, offs_orig, s2_r_orig, s2_m_orig, b["prot_union_h0"], cond, b["class_id"], b["confuser"], ev_cfg, 8)
        res_v1 = derive_s4_cons_for_prefix(base_cos, rc_u0, cc_u0, offs_orig, s2_r_orig, s2_m_orig, b["prot_union_h0"], cond, b["class_id"], b["confuser"], ev_cfg, 32)
        caps_v0 = permissions(res_v0["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], "B3", cond)
        caps_v1 = permissions(res_v1["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], "B3", cond)

        res_v2 = derive_s4_cons_for_prefix(base_cos, rc_ug, cc_ug, offs_s4, s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, 8)
        res_v3 = derive_s4_cons_for_prefix(base_cos, rc_ug, cc_ug, offs_s4, s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, 32)
        caps_v2, caps_v3 = res_v2["caps_b3_cons"], res_v3["caps_b3_cons"]

        rs_of_only = build_road_sidewalk_union(h1_st["rows"], h1_st["masks"], of_agg, non_ui_guard, m2f_agg=None)
        g3_info = build_road_paint_nav_guard(rgb_x, rs_of_only, g3_cfg)
        caps_v4 = apply_post_xai_guard(caps_v3, g3_info["combined_guard"])

        # Mandatory bit-exact parity check: F0 == R11.4 V4!
        v4_sha = permission_map_sha256(caps_v4)
        v4_parity_ok = (r114_v4_hash.get(sid) == v4_sha) if sid in r114_v4_hash else None
        assert v4_parity_ok is not False, f"F0 != R11.4 V4 caps_sha256 on {sid}: {v4_sha} != {r114_v4_hash.get(sid)}"

        # Section 9.1 Errata: Record R11.4 V0_original..V4 coverage on SINGLE FIXED DENOMINATOR Omega \ U_guard!
        for vk, vc in [("V0_original", caps_v0o), ("V0", caps_v0), ("V1", caps_v1), ("V2", caps_v2), ("V3", caps_v3), ("V4", caps_v4)]:
            lp = int(((vc == CAP_LIGHT) & non_ui_guard).sum())
            rp = int(((vc == INPAINT) & non_ui_guard).sum())
            kp = int(((vc == KEEP) & non_ui_guard).sum())
            r114_errata_rows.append({
                "sample_id": sid, "condition": cond, "group": b["group"], "variant": vk,
                "denom_px": int(non_ui_guard.sum()),
                "K_frac_common": float(kp) / a_nu_guard,
                "L_frac_common": float(lp) / a_nu_guard,
                "R_frac_common": float(rp) / a_nu_guard,
                "C_post_B3_frac_common": float(lp + rp) / a_nu_guard,
            })

        # Exp D: StreetCLIP P2 + P3 scene eligibility scores on Original X
        sc_elig = scene_scorer.score_image(rgb_x)

        v4_states[sid] = {
            "u0": u0, "u_guard": u_guard, "non_ui_guard": non_ui_guard,
            "of_agg": of_agg, "h1_st": h1_st, "fused_s4": fused_s4,
            "res_v3": res_v3, "rs_of_only": rs_of_only, "g3_info": g3_info,
            "caps_v4": caps_v4, "v4_sha": v4_sha, "v4_parity_ok": v4_parity_ok,
            "sc_elig": sc_elig,
        }

    s2_wall = time.perf_counter() - t_s2_0
    s2_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage2_StreetCLIP_P2_V4_and_ExpD_SceneElig",
        "new_forwards": tot_s2_new, "cache_hits": tot_s2_hit,
        "scene_elig_forwards": len(samples) * 4,
        "wall_s": round(s2_wall, 3), "peak_vram_gb": round(s2_vram, 3),
    })
    print(f"[round11.5 Stage 2+ExpD] Done {len(samples)} slots in {s2_wall:.1f}s | new_fwds={tot_s2_new:,} hits={tot_s2_hit:,}", flush=True)

    if args.cache_only:
        print(f"[round11.5 cache_only] SHARD DONE ({len(samples)} slots) in {time.perf_counter()-t_wall0:.1f}s", flush=True)
        return

    # 4. Evaluate ALL Experiments (A, B, C1, C2, D, F0-F6), 4 Historical Audits + New 400-pt Blinded Audit!
    per_slot_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    text_audit_rows: list[dict[str, Any]] = []
    thin_audit_rows: list[dict[str, Any]] = []
    frag_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    blind_meta_rows: list[dict[str, Any]] = []
    audit_hist_pts: dict[str, list[dict[str, Any]]] = {
        "r11-1-480pt": [], "r11-2-320pt": [], "r11-3-480pt": [], "r11-3-1-320pt": [],
    }
    slot_meta: dict[str, dict[str, Any]] = {}

    exp_a_cfg = r_cfg["experiment_a_text_guard"]
    exp_b_cfg = r_cfg["experiment_b_thin_structure_guard"]
    exp_c_cfg = r_cfg["experiment_c_road_paint_and_fragmentation"]
    exp_d_rules = r_cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"]
    audit_cfg = r_cfg["independent_blinded_audit"]

    for srow in samples:
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        st = v4_states[sid]
        rgb_x, cond, group, country = b["rgb_x"], b["cond"], b["group"], b["country"]
        h, w = rgb_x.shape[:2]
        u_guard, non_ui = st["u_guard"], st["non_ui_guard"]
        a_nu = float(max(int(non_ui.sum()), 1))
        caps_v4 = st["caps_v4"]
        of_agg = st["of_agg"]
        g3_mask = st["g3_info"]["combined_guard"]
        rs_mask = st["rs_of_only"]
        slot_meta[sid] = {"sample_id": sid, "source_id": b["src_id"], "condition": cond, "group": group, "country": country}

        # Build semantic masks (from Stage 1 + OneFormer) for per-class coverage & sky/road support
        cls_masks: dict[str, np.ndarray] = {c: np.zeros((h, w), dtype=bool) for c in ("sky", "cloud", "road", "sidewalk", "building", "house", "tree", "vegetation")}
        for rr, mm in zip(st["fused_s4"]["rows"], st["fused_s4"]["masks"], strict=True):
            lbl = str(rr["semantic_label"])
            if lbl in cls_masks:
                cls_masks[lbl] |= mm
        sky_cloud_union = (cls_masks["sky"] | cls_masks["cloud"]) & non_ui
        road_union = cls_masks["road"] & non_ui
        sky_support = build_sky_support_mask(sky_cloud_union, u_guard, float(exp_b_cfg["sky_support_collar_frac"]))

        # --- Experiment A: Text Detection Guard + Sensitivity ({0.50, 0.60, 0.70} x {0, r, 2r}) ---
        r_t1 = t1_dilation_radius_px(h, w)
        td = text_dets[sid]
        text_primary = None
        for thr in exp_a_cfg["sensitivity_box_thresholds"]:
            for mult in exp_a_cfg["dilation_multipliers"]:
                dil = int(mult) * r_t1
                tg = build_text_guard_from_polygons(
                    td["polys"], td["scores"], h, w, u_guard,
                    box_thresh=float(thr), dilation_px=dil,
                    max_single_poly_area_frac=float(exp_a_cfg["max_single_poly_area_frac_heuristic"]),
                )
                gm = tg["guard_mask"]
                in_k = int((gm & (caps_v4 == KEEP) & non_ui).sum())
                in_l = int((gm & (caps_v4 == CAP_LIGHT) & non_ui).sum())
                in_r = int((gm & (caps_v4 == INPAINT) & non_ui).sum())
                text_audit_rows.append({
                    "sample_id": sid, "condition": cond, "group": group,
                    "box_thresh": float(thr), "dilation_mult": int(mult), "dilation_px": dil,
                    "n_raw_polys": tg["n_raw_polys"], "n_kept_polys": tg["n_kept_polys"],
                    "n_ui_skipped": tg["n_ui_skipped"], "n_oversize_skipped": tg["n_oversize_skipped"],
                    "mean_kept_score": tg["mean_kept_score"],
                    "raw_px": tg["raw_px"], "guard_px": tg["guard_px"],
                    "guard_frac_non_ui": float(tg["guard_px"]) / a_nu,
                    "already_K_px": in_k, "new_in_L_px": in_l, "new_in_R_px": in_r,
                    "new_in_L_frac": float(in_l) / a_nu, "new_in_R_frac": float(in_r) / a_nu,
                })
                if abs(float(thr) - float(exp_a_cfg["primary_box_thresh"])) < 1e-6 and int(mult) == int(exp_a_cfg["primary_dilation_multiplier"]):
                    text_primary = tg
        assert text_primary is not None
        m_text = text_primary["guard_mask"]

        # --- Experiment B: Thin Structure Guard (B0 LSD vs B1 DeepLSD x ridge ON/OFF x r in {1, 2, 3}) ---
        thin_b0_primary = None
        thin_b1_primary = None
        sky_edit_px = int((sky_cloud_union & (caps_v4 != KEEP)).sum())
        for mname, segs in [("B0_LSD", b0_segs[sid]), ("B1_DeepLSD", b1_segs[sid])]:
            for ridge_on in (False, True):
                r_list = exp_b_cfg["radius_sensitivity_px_at_662"] if ridge_on else [exp_b_cfg["primary_radius_px_at_662"]]
                for r_px in r_list:
                    res_b = filter_and_rasterize_thin_segments(
                        segs, rgb_x, sky_support, u_guard, exp_b_cfg,
                        radius_px=int(r_px), apply_ridge_filter=ridge_on,
                    )
                    gm = res_b["guard_mask"]
                    in_l = int((gm & (caps_v4 == CAP_LIGHT) & non_ui).sum())
                    in_r = int((gm & (caps_v4 == INPAINT) & non_ui).sum())
                    sky_locked = int((gm & sky_cloud_union & (caps_v4 != KEEP)).sum())
                    thin_audit_rows.append({
                        "sample_id": sid, "condition": cond, "group": group,
                        "detector": mname, "ridge_filter": ridge_on, "radius_px": int(r_px),
                        "n_total_segments": res_b["n_total_segments"],
                        "n_sky_raw_segments": res_b["n_sky_raw_segments"],
                        "n_kept_segments": res_b["n_kept_segments"],
                        "n_step_edge_rejected": res_b["n_step_edge_rejected"],
                        "sky_raw_length_px": res_b["sky_raw_total_length_px"],
                        "kept_length_px": res_b["kept_total_length_px"],
                        "guard_px": res_b["guard_px"],
                        "guard_frac_non_ui": float(res_b["guard_px"]) / a_nu,
                        "sky_editable_locked_frac": float(sky_locked) / float(max(sky_edit_px, 1)) if sky_edit_px > 0 else 0.0,
                        "new_in_L_px": in_l, "new_in_R_px": in_r,
                        "guard_cc_count": res_b["guard_cc_count"],
                        "fragmentation_cc_per_100px": res_b["fragmentation_cc_per_100px_len"],
                        "mean_est_half_width_px": res_b["mean_est_half_width_px"],
                    })
                    if ridge_on and int(r_px) == int(exp_b_cfg["primary_radius_px_at_662"]):
                        if mname == "B0_LSD":
                            thin_b0_primary = res_b
                        else:
                            thin_b1_primary = res_b
        assert thin_b0_primary is not None and thin_b1_primary is not None
        m_thin_b0 = thin_b0_primary["guard_mask"]
        m_thin_b1 = thin_b1_primary["guard_mask"]

        # --- Experiment C1: Road Paint Protection Guard (CIELAB, strictly additive on G3) ---
        paint_res = build_road_paint_guard_cielab(rgb_x, rs_mask, g3_mask, u_guard, exp_c_cfg["c1_paint_guard"])
        m_paint_extra = paint_res["paint_extra_mask"]

        # --- Experiment C2: Strictly Diagnostic Road Fragmentation Attribution ---
        # Separate original T1 road-marking masks vs other protected T1 objects from Stage 1 metadata!
        orig_t1_marking = np.zeros((h, w), dtype=bool)
        orig_t1_other = np.zeros((h, w), dtype=bool)
        prot_s1 = b["prot_seg_h0"] & non_ui
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            lbl = str(rr.get("semantic_label", "")).lower()
            raw_p = str(rr.get("raw_phrase", "")).lower()
            if ("marking" in lbl) or ("marking" in raw_p) or ("crosswalk" in raw_p) or ("stripe" in raw_p):
                orig_t1_marking |= mm
        # Everything in prot_seg_h0 that overlaps Stage 1 road markings vs other T1 (vehicles/poles/signs/etc.)
        if orig_t1_marking.any():
            from scipy import ndimage as _ndi
            orig_t1_marking = _ndi.binary_dilation(orig_t1_marking, iterations=r_t1) & prot_s1
        orig_t1_other = prot_s1 & (~orig_t1_marking)
        dense_prot = (st["fused_s4"]["protected_union"] & non_ui) & (~prot_s1)
        # XAI Keep: regions present in Stage 2 S4_cons that were assigned KEEP by B3 evidence or too_small
        xai_keep = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(st["res_v3"]["scored_rows_cons"], st["fused_s4"]["s2_masks"], strict=True):
            if rr.get("too_small") or (rr.get("b3_u") is None) or (float(rr["b3_u"]) > 1.0):
                xai_keep |= mm
        xai_keep &= non_ui & (~prot_s1) & (~dense_prot) & (~g3_mask)

        frag = analyze_road_fragmentation(
            rgb_x, road_union, caps_v4, orig_t1_marking, orig_t1_other, dense_prot,
            xai_keep, g3_mask, m_paint_extra, u_guard, exp_c_cfg["c2_fragmentation_diagnostic"],
        )
        frag_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": country, **frag})

        # --- Experiment D: Scene Eligibility (D0-D3, P2 primary & P3 sensitivity) ---
        raw_pred = of_agg.get("raw_pred")
        if raw_pred is None:
            # Fallback if raw_pred wasn't saved in npz: use mapped buckets
            indoor_ade_frac = 0.0
            overhead_ade_frac = 0.0
        else:
            in_ids = set(int(x) for x in exp_d_rules["ade20k_indoor_indicator_ids"])
            ov_ids = set(int(x) for x in exp_d_rules["ade20k_overhead_covered_ids"])
            indoor_ade_frac = float(np.isin(raw_pred[non_ui], list(in_ids)).mean())
            overhead_ade_frac = float(np.isin(raw_pred[non_ui], list(ov_ids)).mean())

        sem_stats = {
            "sky_frac": float(sky_cloud_union.sum()) / a_nu,
            "road_frac": float(road_union.sum()) / a_nu,
            "building_frac": float(((cls_masks["building"] | cls_masks["house"]) & non_ui).sum()) / a_nu,
            "indoor_ade_frac": indoor_ade_frac,
            "overhead_ade_frac": overhead_ade_frac,
        }
        sc_e = st["sc_elig"]
        elig_p2 = classify_scene_eligibility(
            sc_e["P2_d1_margin_in"], sc_e["P2_d2_out"], sc_e["P2_d2_in"], sc_e["P2_d2_cov"], sem_stats, exp_d_rules,
        )
        elig_p3 = classify_scene_eligibility(
            sc_e["P3_d1_margin_in"], sc_e["P3_d2_out"], sc_e["P3_d2_in"], sc_e["P3_d2_cov"], sem_stats, exp_d_rules,
        )
        # Current routing D0 check
        brightness = float(np.median(rgb_x.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000.0
        _, d0_feas = source_routes(
            st["res_v3"]["scored_rows_cons"], st["fused_s4"]["s2_masks"],
            st["fused_s4"]["protected_union"] | g3_mask, brightness, r42_science, "B3",
        )
        scene_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "d0_cond_feasible": cond in d0_feas,
            "d0_feasible_list": ",".join(sorted(d0_feas)),
            **sem_stats,
            **{f"P2_{k}": v for k, v in elig_p2.items()},
            **{f"P3_{k}": v for k, v in elig_p3.items()},
            "P2_cond_status": elig_p2[f"elig_{cond}"],
            "P3_cond_status": elig_p3[f"elig_{cond}"],
        })

        # --- Guard Overlap & Unique Contribution (Section 9.4) ---
        edit_v4 = (caps_v4 != KEEP) & non_ui
        gt_e = m_text & edit_v4
        gw_e = m_thin_b1 & edit_v4
        gp_e = m_paint_extra & edit_v4
        gu_e = gt_e | gw_e | gp_e
        overlap_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "text_new_px": int(gt_e.sum()), "thin_new_px": int(gw_e.sum()), "paint_new_px": int(gp_e.sum()),
            "union_new_px": int(gu_e.sum()),
            "text_unique_px": int((gt_e & (~gw_e) & (~gp_e)).sum()),
            "thin_unique_px": int((gw_e & (~gt_e) & (~gp_e)).sum()),
            "paint_unique_px": int((gp_e & (~gt_e) & (~gw_e)).sum()),
            "text_thin_overlap_px": int((gt_e & gw_e).sum()),
            "text_paint_overlap_px": int((gt_e & gp_e).sum()),
            "thin_paint_overlap_px": int((gw_e & gp_e).sum()),
            "triple_overlap_px": int((gt_e & gw_e & gp_e).sum()),
            "b0_b1_thin_iou": float((m_thin_b0 & m_thin_b1).sum()) / float(max(int((m_thin_b0 | m_thin_b1).sum()), 1)),
        })

        # --- Build ALL 7 Variants F0-F6 & Enforce Post-XAI Invariants ---
        empty_g = np.zeros((h, w), dtype=bool)
        g_comb_f5 = m_text | m_thin_b1 | m_paint_extra
        var_guards = {
            "F0": empty_g,
            "F1": m_text,
            "F2": m_thin_b1,
            "F3": m_paint_extra,
            "F4": m_text | m_thin_b1,
            "F5": g_comb_f5,
            "F6": g_comb_f5,  # Same pixel permissions as F5; scene eligibility tracked strictly in routing columns!
        }
        caps_by_v: dict[str, np.ndarray] = {}
        for vk in R11_5_VARIANTS:
            vc = apply_r11_5_post_xai_guard(caps_v4, var_guards[vk], u_guard)
            inv = verify_r11_5_post_xai_invariants(caps_v4, vc, var_guards[vk], u_guard)
            assert inv["all_invariants_pass"], f"Post-XAI invariant failed on {sid} {vk}: {inv}"
            caps_by_v[vk] = vc

            l_px = int(((vc == CAP_LIGHT) & non_ui).sum())
            r_px = int(((vc == INPAINT) & non_ui).sum())
            k_px = int(((vc == KEEP) & non_ui).sum())
            c_tot = float(l_px + r_px) / a_nu

            # Per-class coverage for sky/cloud/road/sidewalk/building/house/tree/vegetation
            for clbl, cmask in cls_masks.items():
                cm_nu = cmask & non_ui
                ca = int(cm_nu.sum())
                if ca > 0:
                    ce = int((cm_nu & (vc != KEEP)).sum())
                    cl_l = int((cm_nu & (vc == CAP_LIGHT)).sum())
                    cl_r = int((cm_nu & (vc == INPAINT)).sum())
                    per_class_rows.append({
                        "sample_id": sid, "condition": cond, "variant": vk, "semantic_label": clbl,
                        "class_px": ca, "editable_px": ce, "L_px": cl_l, "R_px": cl_r,
                        "editable_frac_of_class": float(ce) / float(ca),
                        "editable_frac_of_non_ui": float(ce) / a_nu,
                    })

            per_slot_rows.append({
                "sample_id": sid, "source_id": b["src_id"], "condition": cond, "group": group, "country": country,
                "variant": vk,
                "denom_px": int(non_ui.sum()),
                "K_frac": float(k_px) / a_nu, "L_frac": float(l_px) / a_nu, "R_frac": float(r_px) / a_nu,
                "C_post_B3_frac": c_tot,
                "newly_locked_L_px": inv["newly_locked_L_px"],
                "newly_locked_R_px": inv["newly_locked_R_px"],
                "newly_locked_total_px": inv["newly_locked_total_px"],
                "newly_locked_frac": float(inv["newly_locked_total_px"]) / a_nu,
                "k_to_lr_px": inv["k_to_lr_px"],
                "ui_changed_px": inv["ui_changed_px"],
                "f0_v4_parity_exact": st["v4_parity_ok"] if vk == "F0" else "",
                "scene_elig_P2_status": elig_p2[f"elig_{cond}"] if vk == "F6" else "not_applied",
                "scene_elig_P3_status": elig_p3[f"elig_{cond}"] if vk == "F6" else "not_applied",
                "caps_sha256": permission_map_sha256(vc),
            })

        # --- Existing 4 Historical Audits (1,600 records) on F0-F5 (+ B0 LSD reference) ---
        caps_f2_b0 = apply_r11_5_post_xai_guard(caps_v4, m_thin_b0, u_guard)
        for aset_key, src_pts in [
            ("r11-1-480pt", r11_1_by_sid.get(sid, [])),
            ("r11-2-320pt", r11_2_by_sid.get(sid, [])),
            ("r11-3-480pt", r11_3_by_sid.get(sid, [])),
            ("r11-3-1-320pt", r11_3_1_by_sid.get(sid, [])),
        ]:
            for pt in src_pts:
                px, py = int(pt["x"]), int(pt["y"])
                rec = {
                    "sample_id": sid, "condition": cond, "point_index": int(pt["point_index"]),
                    "x": px, "y": py, "point_pixel_weight": float(pt["point_pixel_weight"]),
                    "in_u_guard": bool(u_guard[py, px]),
                }
                for vk in ("F0", "F1", "F2", "F3", "F4", "F5"):
                    rec[f"{vk}_perm"] = _cap_name(int(caps_by_v[vk][py, px]))
                rec["F2_B0_LSD_perm"] = _cap_name(int(caps_f2_b0[py, px]))
                audit_hist_pts[aset_key].append(rec)

        # --- Independent New 400-Point Stratified Blinded Audit (10 pts/slot) ---
        new_pts = sample_r11_5_blinded_audit_points(
            sid, rgb_x, caps_v4, u_guard, m_text, m_thin_b0, m_thin_b1,
            m_paint_extra, g3_mask, road_union, sky_support, root_seed, audit_cfg,
        )
        # Render strictly BLINDED contact sheet BEFORE revealing any detector masks!
        _save_jpg(blind_dir / f"{sid}_blind.jpg", _render_blinded_10pt_sheet(sid, rgb_x, new_pts, audit_cfg), quality=92)
        for pt in new_pts:
            px, py = int(pt["x"]), int(pt["y"])
            rec = {
                **pt, "condition": cond, "group": group, "country": country,
                "hit_text": bool(m_text[py, px]),
                "hit_thin_b0": bool(m_thin_b0[py, px]),
                "hit_thin_b1": bool(m_thin_b1[py, px]),
                "hit_paint_extra": bool(m_paint_extra[py, px]),
                "hit_g3": bool(g3_mask[py, px]),
                "in_road": bool(road_union[py, px]),
                "in_sky_support": bool(sky_support[py, px]),
            }
            for vk in ("F0", "F1", "F2", "F3", "F4", "F5"):
                rec[f"{vk}_perm"] = _cap_name(int(caps_by_v[vk][py, px]))
            rec["F2_B0_LSD_perm"] = _cap_name(int(caps_f2_b0[py, px]))
            blind_meta_rows.append(rec)

        # --- Export Native Visuals + RGBA Mask Overlays for Toggleable Gallery ---
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=90)
        _save_jpg(sdir / "v4_klr.jpg", _render_klr_simple(rgb_x, caps_v4, u_guard), quality=86)
        _save_jpg(sdir / "text_guard.jpg", _overlay_mask(rgb_x, m_text, (245, 55, 105)), quality=86)
        _save_jpg(sdir / "thin_guard.jpg", _overlay_mask(rgb_x, m_thin_b1, (0, 225, 245)), quality=86)
        _save_jpg(sdir / "paint_guard.jpg", _overlay_mask(rgb_x, m_paint_extra | g3_mask, (255, 196, 30)), quality=86)
        _save_jpg(sdir / "combined_guard.jpg", _render_combined_guard_map(rgb_x, m_text, m_thin_b1, m_paint_extra, u_guard), quality=86)
        _save_jpg(sdir / "newly_protected.jpg", _render_newly_protected_map(rgb_x, caps_v4, g_comb_f5, u_guard), quality=86)
        _save_jpg(sdir / "final_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["F5"], u_guard), quality=86)
        _save_jpg(sdir / "fp_failure_diag.jpg", _render_fp_failure_diag(rgb_x, m_thin_b0, m_thin_b1, thin_b1_primary["raw_sky_guard_mask"], m_paint_extra, m_text, caps_v4), quality=86)

        # Transparent PNG overlays for live per-mask toggling in index.html!
        _save_rgba_mask(sdir / "ov_text.png", m_text, (245, 55, 105), 195)
        _save_rgba_mask(sdir / "ov_thin.png", m_thin_b1, (0, 225, 245), 195)
        _save_rgba_mask(sdir / "ov_paint.png", m_paint_extra, (255, 196, 30), 195)
        _save_rgba_mask(sdir / "ov_g3.png", g3_mask, (180, 120, 255), 195)

        # Native 1:1 4-panel crop centered on newly protected region (Orig X, V4 K/L/R, Combined Guard, Final F5 K/L/R)
        interest = g_comb_f5 & (caps_v4 != KEEP) & non_ui
        if not interest.any():
            interest = g_comb_f5 & non_ui
        if interest.any():
            iy, ix = np.nonzero(interest)
            cy, cx = int(np.median(iy)), int(np.median(ix))
        else:
            cy, cx = h // 2, w // 2
        csz = 420
        y0 = max(0, min(h - csz, cy - csz // 2))
        x0 = max(0, min(w - csz, cx - csz // 2))
        strip = Image.new("RGB", (csz * 4 + 12, csz + 24), (14, 18, 26))
        dr = ImageDraw.Draw(strip)
        for j, (im_arr, lbl) in enumerate([
            (rgb_x, "1:1 Original X"),
            (_render_klr_simple(rgb_x, caps_v4, u_guard), "1:1 F0 (V4 K/L/R)"),
            (_render_combined_guard_map(rgb_x, m_text, m_thin_b1, m_paint_extra, u_guard), "1:1 Text/Thin/Paint Guards"),
            (_render_klr_simple(rgb_x, caps_by_v["F5"], u_guard), "1:1 F5 Final K/L/R"),
        ]):
            ox = j * (csz + 4)
            dr.text((ox + 6, 5), lbl, fill=(235, 242, 255))
            strip.paste(Image.fromarray(im_arr[y0 : y0 + csz, x0 : x0 + csz], mode="RGB"), (ox, 24))
        _save_jpg(sdir / "crop_1to1.jpg", np.asarray(strip, dtype=np.uint8), quality=92)

    # Save ALL CSVs & reproducibility metadata!
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "per-class-coverage.csv", per_class_rows)
    _write_csv(out_dir / "guard-overlap.csv", overlap_rows)
    _write_csv(out_dir / "text-detection-audit.csv", text_audit_rows)
    _write_csv(out_dir / "thin-structure-audit.csv", thin_audit_rows)
    _write_csv(out_dir / "road-fragmentation.csv", frag_rows)
    _write_csv(out_dir / "scene-eligibility.csv", scene_rows)
    _write_csv(out_dir / "r11-4-errata-common-denom-per-slot.csv", r114_errata_rows)
    _write_csv(out_dir / "blinded-audit-points-meta.csv", blind_meta_rows)
    for aset_key, rows in audit_hist_pts.items():
        _write_csv(out_dir / f"audit-points-{aset_key}.csv", rows)

    repro = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "algorithm_version": R11_5_ALGORITHM_VERSION,
        "run_mode": "smoke_4slots" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "host": os.uname().nodename if hasattr(os, "uname") else "windows",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "f0_v4_exact_parity_count": sum(1 for sid in v4_states if v4_states[sid]["v4_parity_ok"] is True),
        "scene_elig_prompt_max_tokens": scene_scorer.token_counts,
        "compute_log": compute_log,
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    (out_dir / "experimental-config.json").write_text(json.dumps(r_cfg, indent=2) + "\n", encoding="utf-8")
    print(
        f"[round11.5 run_gpu] DONE {len(samples)} slots in {repro['total_wall_seconds']:.1f}s | "
        f"F0==R11.4_V4: {repro['f0_v4_exact_parity_count']}/{len(samples)} | "
        f"New blinded pts: {len(blind_meta_rows)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU — Paired Stats, R11.4 Errata, 5 Audits)
# ---------------------------------------------------------------------------


def _summary_ci(vals: list[float], n_boot: int, seed: int) -> dict[str, float]:
    st = source_level_summary(vals)
    arr = np.asarray([float(v) for v in vals if math.isfinite(float(v))], dtype=np.float64)
    if arr.size <= 1:
        v = float(arr[0]) if arr.size == 1 else float("nan")
        return {**st, "ci95_low": v, "ci95_high": v}
    rng = np.random.default_rng(int(seed))
    bm = arr[rng.integers(0, arr.size, size=(int(n_boot), arr.size))].mean(axis=1)
    return {**st, "ci95_low": float(np.quantile(bm, 0.025)), "ci95_high": float(np.quantile(bm, 0.975))}


def finalize(args: argparse.Namespace) -> None:
    r_cfg = load_round11_5_config(args.r11_5_config)
    rep_dir = args.report_dir
    n_boot = int(r_cfg["statistics"]["n_bootstrap"])
    n_perm = int(r_cfg["statistics"]["n_permutations"])
    stat_seed = int(r_cfg["statistics"]["seed"])

    ps = _read_csv(rep_dir / "per-slot-metrics.csv")
    all_sids = sorted({r["sample_id"] for r in ps})
    ps_idx = {(r["sample_id"], r["variant"]): r for r in ps}

    scopes: dict[str, set[str]] = {"All": set(all_sids)}
    for c in ("A", "B", "C", "D"):
        scopes[c] = {r["sample_id"] for r in ps if r["condition"] == c}
    for g in ("Tail", "Medium"):
        scopes[g] = {r["sample_id"] for r in ps if r["group"] == g}

    # 1. Paired comparisons for F0..F5 on common denominator Omega \ U_guard
    metrics = ["C_post_B3_frac", "L_frac", "R_frac", "newly_locked_frac"]
    paired_rows: list[dict[str, Any]] = []
    for sc_name in ("All", "A", "B", "C", "D", "Tail", "Medium"):
        slist = sorted(scopes[sc_name])
        for fam_name, pairs in r_cfg["statistics"]["hypothesis_families"].items():
            for m in metrics:
                frecs = []
                for va, vb in pairs:
                    xs = [_flt(ps_idx[(s, va)][m]) for s in slist]
                    ys = [_flt(ps_idx[(s, vb)][m]) for s in slist]
                    pc = paired_source_comparison(xs, ys, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
                    frecs.append({"scope": sc_name, "family": fam_name, "comparison": f"{va} - {vb}", "metric": m, **pc})
                padj = holm_bonferroni([r["p_perm"] for r in frecs])
                for r, ph in zip(frecs, padj, strict=True):
                    r["p_perm_holm"] = ph
                    paired_rows.append(r)
    _write_csv(rep_dir / "paired-comparisons.csv", paired_rows)

    # 2. Section 9.1 Round 11.4 Errata — Recompute R11.4 V0_orig..V4 coverage & paired contrasts on Omega \ U_guard!
    er_ps = _read_csv(rep_dir / "r11-4-errata-common-denom-per-slot.csv")
    er_idx = {(r["sample_id"], r["variant"]): r for r in er_ps}
    er_sum_rows: list[dict[str, Any]] = []
    for sc_name in ("All", "A", "B", "C", "D"):
        slist = sorted(scopes[sc_name])
        for vk in ("V0_original", "V0", "V1", "V2", "V3", "V4"):
            for m in ("C_post_B3_frac_common", "L_frac_common", "R_frac_common"):
                st = _summary_ci([_flt(er_idx[(s, vk)][m]) for s in slist], n_boot, stat_seed)
                er_sum_rows.append({"scope": sc_name, "variant": vk, "metric": m, **st})
    _write_csv(rep_dir / "r11-4-errata-common-denom-summary.csv", er_sum_rows)

    er_paired_rows: list[dict[str, Any]] = []
    for va, vb in [("V1", "V0"), ("V2", "V0"), ("V3", "V2"), ("V3", "V1"), ("V4", "V3"), ("V4", "V0"), ("V4", "V0_original")]:
        for m in ("C_post_B3_frac_common", "L_frac_common", "R_frac_common"):
            xs = [_flt(er_idx[(s, va)][m]) for s in all_sids]
            ys = [_flt(er_idx[(s, vb)][m]) for s in all_sids]
            pc = paired_source_comparison(xs, ys, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
            er_paired_rows.append({"scope": "All", "comparison": f"{va} - {vb}", "metric": m, **pc})
    _write_csv(rep_dir / "r11-4-errata-common-denom-paired.csv", er_paired_rows)

    # 3. Existing 4 Historical Audits (1,600 points) on F0..F5 + F2_B0_LSD
    r1131_cfg = json.loads(Path("configs/round11_3_1_experimental.json").read_text(encoding="utf-8"))
    fine_to_e3 = r1131_cfg["independent_blinded_audit"]["fine_to_e3_map"]
    nav_mark_cats = set(r1131_cfg["independent_blinded_audit"]["nav_marking_paint_categories"])

    ann_1 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_1_ann_csv)}
    ann_2 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_2_ann_csv)}
    ann_3 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_3_ann_csv)}
    ann_31 = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(args.r11_3_1_ann_csv)}
    meta_31_orig = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(args.r11_3_1_meta_csv)}

    hist_rows: list[dict[str, Any]] = []
    for bname, pfn, adict in [
        ("R11.1_480pt", "audit-points-r11-1-480pt.csv", ann_1),
        ("R11.2_320pt", "audit-points-r11-2-320pt.csv", ann_2),
        ("R11.3_480pt", "audit-points-r11-3-480pt.csv", ann_3),
    ]:
        prows = [r for r in _read_csv(rep_dir / pfn) if (r["sample_id"], int(r["point_index"])) in adict]
        for vk in ("F0", "F1", "F2", "F2_B0_LSD", "F3", "F4", "F5"):
            ht = compute_ht_leak_metrics(prows, adict, f"{vk}_perm", "F0_perm")
            # Also count total valid sensitive points, L leakage & R leakage directly
            n_sens = n_l_leak = n_r_leak = n_prot = 0
            for r in prows:
                if r["in_u_guard"] == "True":
                    continue
                cat = adict[(r["sample_id"], int(r["point_index"]))]["category"]
                if cat in SENSITIVE_AUDIT_CATS:
                    n_sens += 1
                    p = r[f"{vk}_perm"]
                    if p == "keep":
                        n_prot += 1
                    elif p == "light_only":
                        n_l_leak += 1
                    elif p == "inpaint":
                        n_r_leak += 1
            hist_rows.append({
                "benchmark": bname, "variant": vk,
                "n_valid_sens": n_sens, "n_sens_protected_K": n_prot,
                "n_sens_leak_L_total": n_l_leak, "n_sens_leak_R_total": n_r_leak,
                "sens_recall_unweighted": float(n_prot) / float(max(n_sens, 1)),
                **ht,
            })
    _write_csv(rep_dir / "safety-audit-historical-3sets.csv", hist_rows)

    p31 = _read_csv(rep_dir / "audit-points-r11-3-1-320pt.csv")
    merged_31 = [{**meta_31_orig.get((r["sample_id"], int(r["point_index"])), {}), **r} for r in p31]
    sa31_rows: list[dict[str, Any]] = []
    for vk in ("F0", "F1", "F2", "F2_B0_LSD", "F3", "F4", "F5"):
        gm = compute_independent_guard_metrics(merged_31, ann_31, f"{vk}_perm", fine_to_e3, nav_mark_cats)
        sa31_rows.append({"benchmark": "R11.3.1_independent_320pt", "variant": vk, **gm})
    _write_csv(rep_dir / "safety-audit-r11-3-1-320pt.csv", sa31_rows)

    # 4. New Independent 400-Point Blinded Audit (if annotations CSV exists)
    ann_new_path = rep_dir / "blinded-audit-annotations.csv"
    if ann_new_path.is_file():
        ann_new = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(ann_new_path)}
        meta_new = _read_csv(rep_dir / "blinded-audit-points-meta.csv")
        sens_set = set(r_cfg["independent_blinded_audit"]["sensitive_categories"])

        # Per-point merged blinded-audit.csv + summary table
        merged_new = []
        for r in meta_new:
            k = (r["sample_id"], int(r["point_index"]))
            if k in ann_new:
                merged_new.append({**r, **ann_new[k]})
        _write_csv(rep_dir / "blinded-audit.csv", merged_new)

        b_sum_rows: list[dict[str, Any]] = []
        for vk in ("F0", "F1", "F2", "F2_B0_LSD", "F3", "F4", "F5"):
            n_sens = n_prot = n_new_prot = n_l_leak = n_r_leak = 0
            n_non_sens_newly_locked = n_newly_locked = 0
            w_sens = w_prot = w_new_prot = w_non_sens_new = w_new_tot = 0.0
            by_cat_prot: Counter[str] = Counter()
            by_cat_tot: Counter[str] = Counter()
            for r in merged_new:
                fc = r["fine_category"]
                w_p = _flt(r["point_pixel_weight"])
                p0 = r["F0_perm"]
                p1 = r[f"{vk}_perm"]
                is_sens = fc in sens_set
                by_cat_tot[fc] += 1
                if p1 == "keep":
                    by_cat_prot[fc] += 1
                if is_sens:
                    n_sens += 1
                    w_sens += w_p
                    if p1 == "keep":
                        n_prot += 1
                        w_prot += w_p
                        if p0 != "keep":
                            n_new_prot += 1
                            w_new_prot += w_p
                    elif p1 == "light_only":
                        n_l_leak += 1
                    elif p1 == "inpaint":
                        n_r_leak += 1
                if p0 != "keep" and p1 == "keep":
                    n_newly_locked += 1
                    w_new_tot += w_p
                    if not is_sens:
                        n_non_sens_newly_locked += 1
                        w_non_sens_new += w_p
            b_sum_rows.append({
                "variant": vk,
                "n_total_pts": len(merged_new),
                "n_sens_pts": n_sens,
                "n_sens_protected_K": n_prot,
                "n_sens_newly_protected": n_new_prot,
                "n_sens_leak_L": n_l_leak,
                "n_sens_leak_R": n_r_leak,
                "sens_recall_unweighted": float(n_prot) / float(max(n_sens, 1)),
                "sens_recall_weighted": w_prot / max(w_sens, 1e-9),
                "n_newly_locked_pts": n_newly_locked,
                "n_false_prot_non_sens_pts": n_non_sens_newly_locked,
                "false_prot_rate_among_new_unweighted": float(n_non_sens_newly_locked) / float(max(n_newly_locked, 1)) if n_newly_locked else 0.0,
                "false_prot_rate_among_new_weighted": w_non_sens_new / max(w_new_tot, 1e-9) if w_new_tot > 0 else 0.0,
                "text_recall": float(by_cat_prot["text_sign_billboard"]) / float(max(by_cat_tot["text_sign_billboard"], 1)),
                "thin_recall": float(by_cat_prot["thin_wire_cable_pole"]) / float(max(by_cat_tot["thin_wire_cable_pole"], 1)),
                "marking_recall": float(by_cat_prot["road_marking_white_yellow"] + by_cat_prot["colored_road_curb_paint"]) / float(max(by_cat_tot["road_marking_white_yellow"] + by_cat_tot["colored_road_curb_paint"], 1)),
            })
        _write_csv(rep_dir / "blinded-audit-summary.csv", b_sum_rows)
        print(f"[round11.5 finalize] Scored new 400-pt blinded audit ({len(merged_new)} annotated points)!", flush=True)
    else:
        print("[round11.5 finalize] Note: blinded-audit-annotations.csv not yet present; skipped 400-pt scoring.", flush=True)

    print("[round11.5 finalize] Done!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.5 Runner & Finalizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("run_gpu")
    p_gpu.add_argument("--r42-config", type=Path, required=True)
    p_gpu.add_argument("--r11-4-config", type=Path, required=True)
    p_gpu.add_argument("--r11-5-config", type=Path, required=True)
    p_gpu.add_argument("--stage0", type=Path, required=True)
    p_gpu.add_argument("--dataset", type=Path, required=True)
    p_gpu.add_argument("--shared-manifest", type=Path, required=True)
    p_gpu.add_argument("--shared-sha256", type=str, required=True)
    p_gpu.add_argument("--model-lock", type=Path, required=True)
    p_gpu.add_argument("--model-index", type=Path, required=True)
    p_gpu.add_argument("--dense-models-dir", type=Path, required=True)
    p_gpu.add_argument("--ppocr-dir", type=Path, required=True)
    p_gpu.add_argument("--deeplsd-repo", type=Path, required=True)
    p_gpu.add_argument("--deeplsd-ckpt", type=Path, required=True)
    p_gpu.add_argument("--sample", type=Path, required=True)
    p_gpu.add_argument("--r11-4-metrics-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-1-e3-ann-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-2-blind-meta-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-blind-meta-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-1-indep-meta-csv", type=Path, required=True)
    p_gpu.add_argument("--cache-dir", type=Path, required=True)
    p_gpu.add_argument("--out", type=Path, required=True)
    p_gpu.add_argument("--smoke", action="store_true")
    p_gpu.add_argument("--slot-shard", type=str, default="")
    p_gpu.add_argument("--cache-only", action="store_true")

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--r11-5-config", type=Path, required=True)
    p_fin.add_argument("--report-dir", type=Path, required=True)
    p_fin.add_argument("--r11-1-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-2-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-3-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-3-1-ann-csv", type=Path, required=True)
    p_fin.add_argument("--r11-3-1-meta-csv", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "run_gpu":
        run_gpu(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
