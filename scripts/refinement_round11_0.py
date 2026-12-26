"""UIT GPU runner for Phase 5 Generation Refinement Round 11.0:
Soft Keep Feasibility & Counterfactual Photometric Evidence Audit (40 locked B3 slots).

Strict invariants:
  - ZERO new SD1.5, ControlNet, SAM2, GroundingDINO, DiffusionRenderer, or SOLO inferences.
  - Reuses locked Stage 0, Stage 1-2 shared artifacts, and verified 40/40 R4.2 lossless PNGs + FP32 proposals.
  - StreetCLIP strictly uses P2 (GeoCERA Letterbox via core prepare_image, bit-exact parity verified)
    as primary and P3 (aspect-preserving 3-crop with exact zero-approximation active-crop reuse)
    as sensitivity; P0 center crop is forbidden.
  - All outputs changing K are strictly labeled as diagnostic counterfactual probes (never official pool).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import platform
import shutil
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

from geocera.artifacts import atomic_write
from geocera.config import load_config
from geocera.evidence.controls import control_positions, mask_iou, shifted_mask
from geocera.evidence.scoring import calibrate as core_calibrate
from geocera.experimental.round10_2 import (
    aggregate_multicrop_embeddings,
    kendall_tau_b,
    p3_multicrop_boxes,
    preprocess_p2_letterbox,
    preprocess_p3_multicrop,
    spearman_corr,
)
from geocera.experimental.round11_0 import (
    E1_CAUSE_ORDER,
    R11_0_ALGORITHM_VERSION,
    SKY_CLASSES,
    SOFT_KEEP_CANDIDATE_CLASSES,
    active_p3_crops_for_mask,
    apply_exposure_intervention,
    apply_light_only_on_domain,
    apply_physical_relighting_probe,
    apply_uniform_matched_exposure,
    classify_quadrant,
    compute_ccr_and_edge_cues,
    compute_photometric_evidence,
    compute_structural_photometric_metrics,
    decompose_keep_masks,
    detect_paired_lit_shade_surfaces,
    geo_feather_radius,
    harris_zncc_correspondence,
    holm_bonferroni,
    linear_luminance,
    load_round11_0_config,
    paired_source_inference,
    source_level_summary,
)
from geocera.generation.color import linear, reference
from geocera.generation.composite import feather
from geocera.generation.policy import INPAINT, KEEP, LIGHT, permissions
from geocera.generation.runner import LockedSources, pixel_hash, read_png
from geocera.metrics.image import depth_consistency
from geocera.models.depth import DepthEstimator, normalize_depth
from geocera.models.embedding import DinoEmbedder, unit_vectors
from geocera.models.preprocess import PreprocessSpec, prepare_image
from geocera.models.shared_runtime import LockedModels
from geocera.models.streetclip import StreetCLIP
from geocera.randomness import child_seed
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata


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
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _software_versions() -> dict[str, str]:
    import scipy, transformers
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": str(torch.version.cuda),
    }


def _colorize_scalar_fixed(arr: np.ndarray, vmin: float, vmax: float, cmap: str = "inferno") -> np.ndarray:
    """Deterministic pure-NumPy fixed-scale colormap [vmin, vmax] -> uint8 RGB."""
    x = np.clip((arr.astype(np.float32) - vmin) / max(vmax - vmin, 1e-8), 0.0, 1.0)
    if cmap == "viridis":
        r = np.clip(0.267 + 0.004 * x + 1.15 * (x ** 2) - 0.43 * (x ** 3), 0, 1)
        g = np.clip(0.005 + 1.05 * x - 0.15 * (x ** 2), 0, 1)
        b = np.clip(0.329 + 0.85 * x - 1.05 * (x ** 2), 0, 1)
    elif cmap == "coolhot":
        # 0=blue, 0.5=white, 1=red
        r = np.clip(2.0 * x, 0, 1)
        g = np.clip(1.0 - np.abs(2.0 * x - 1.0), 0, 1)
        b = np.clip(2.0 * (1.0 - x), 0, 1)
    else:
        # inferno-like perceptual gradient: black -> purple -> orange -> yellow
        r = np.clip(1.8 * x - 0.3 * (x ** 2), 0, 1)
        g = np.clip(1.5 * (x ** 1.6) - 0.1 * x, 0, 1)
        b = np.clip(0.55 * np.sin(np.pi * np.clip(x * 1.15, 0, 1)) + 0.4 * (x ** 3), 0, 1)
    return np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _stamp_banner(rgb_u8: np.ndarray, text: str, bg: tuple[int, int, int] = (20, 20, 24)) -> np.ndarray:
    im = Image.fromarray(rgb_u8.copy(), mode="RGB")
    draw = ImageDraw.Draw(im)
    w = im.width
    draw.rectangle([0, 0, w, 26], fill=bg)
    draw.text((8, 6), text, fill=(255, 245, 190))
    return np.asarray(im, dtype=np.uint8)


def _save_jpg(path: Path, rgb_u8: np.ndarray, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8, mode="RGB").save(path, format="JPEG", quality=quality, subsampling=0)


# ---------------------------------------------------------------------------
# Batched P2 / P3 StreetCLIP Evaluator (NO P0 Allowed!)
# ---------------------------------------------------------------------------


class BatchedP2P3StreetCLIP:
    """Locked geolocal/StreetCLIP FP32 batched evaluator strictly supporting P2 (primary) & P3 (sensitivity)."""

    def __init__(self, base_cfg: dict[str, Any], model_index_path: Path, batch_size: int = 64):
        from transformers import CLIPModel, CLIPProcessor

        index = json.loads(model_index_path.read_text(encoding="utf-8"))
        entry = index["streetclip"]
        local_path = str(entry["path"] if isinstance(entry, dict) else entry)
        self.revision = str(entry.get("revision", "unknown") if isinstance(entry, dict) else "unknown")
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

        # Telemetry counters
        self.p2_forwards = 0
        self.p3_crop_forwards = 0
        self.p3_crop_skips = 0
        self.p2_seconds = 0.0
        self.p3_seconds = 0.0

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        tok = self.processor.tokenizer(texts, truncation=False)
        lens = [len(ids) for ids in tok.input_ids]
        if max(lens) > 77:
            raise ValueError(f"StreetCLIP prompt exceeded 77 tokens: max={max(lens)}")
        inp = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            f = self.model.get_text_features(**inp).float()
            f = f / f.norm(dim=-1, keepdim=True)
        return f

    def encode_tensor_batch(self, tensors: np.ndarray) -> np.ndarray:
        """Encode batch of (N, 3, 336, 336) float32 tensors -> (N, D) unit-norm float32 numpy."""
        if tensors.shape[0] == 0:
            return np.empty((0, self.model.config.projection_dim), dtype=np.float32)
        outs = []
        with torch.inference_mode():
            for s in range(0, tensors.shape[0], self.batch_size):
                chunk = torch.from_numpy(tensors[s : s + self.batch_size]).to(self.device, non_blocking=True)
                feat = self.model.get_image_features(pixel_values=chunk).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                outs.append(feat.cpu().numpy())
        return np.concatenate(outs, axis=0)

    def encode_p2_images(
        self,
        images: list[np.ndarray],
        *,
        base_tensor_for_vis: np.ndarray | None = None,
        vis_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, dict[int, int]]:
        """Encode P2 images using 4-thread PIL resize (bit-exact with core prepare_image)."""
        if not images:
            return np.empty((0, self.model.config.projection_dim), dtype=np.float32), {}
        t0 = time.perf_counter()
        spec = self.spec
        if len(images) >= 8:
            with ThreadPoolExecutor(max_workers=4) as ex:
                tensors = list(ex.map(lambda im: preprocess_p2_letterbox(im, spec), images))
        else:
            tensors = [preprocess_p2_letterbox(im, spec) for im in images]
        batch = np.stack(tensors, axis=0)
        vis_map: dict[int, int] = {}
        if base_tensor_for_vis is not None and vis_indices:
            for vi in vis_indices:
                vis_map[vi] = int((np.abs(batch[vi] - base_tensor_for_vis).max(axis=0) > 1e-6).sum())
        emb = self.encode_tensor_batch(batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.p2_seconds += time.perf_counter() - t0
        self.p2_forwards += len(images)
        return emb, vis_map

    def encode_p3_base(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (crop_tensors [N,3,336,336], crop_unit_embeds [N,D], aggregated_unit_embed [D])."""
        t0 = time.perf_counter()
        crops_t, _ = preprocess_p3_multicrop(rgb_u8, self.spec)
        crop_emb = self.encode_tensor_batch(crops_t)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.p3_seconds += time.perf_counter() - t0
        self.p3_crop_forwards += crops_t.shape[0]
        return crops_t, crop_emb, aggregate_multicrop_embeddings(crop_emb)

    def encode_p3_probes_with_exact_skip(
        self,
        base_crop_emb: np.ndarray,
        probes: list[tuple[np.ndarray, np.ndarray]],
        *,
        base_crop_tensors: np.ndarray | None = None,
        vis_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, dict[int, int]]:
        """Bit-exact P3 evaluation reusing untouched crops + 4-thread PIL crop resize."""
        if not probes:
            return np.empty((0, base_crop_emb.shape[1]), dtype=np.float32), {}
        t0 = time.perf_counter()
        h, w = probes[0][0].shape[:2]
        boxes = p3_multicrop_boxes(h, w)
        n_crops = len(boxes)
        mean = np.asarray(self.spec.mean, dtype=np.float32)
        std = np.asarray(self.spec.std, dtype=np.float32)
        size = self.spec.size

        work_items: list[tuple[int, int, np.ndarray]] = []
        for pi, (rgb_p, mask_p) in enumerate(probes):
            act = active_p3_crops_for_mask(mask_p)
            self.p3_crop_skips += (n_crops - len(act))
            for ci in act:
                x0, y0, x1, y1 = boxes[ci]
                work_items.append((pi, ci, rgb_p[y0:y1, x0:x1]))

        def _resize_crop(item: tuple[int, int, np.ndarray]) -> np.ndarray:
            _, _, crop_rgb = item
            im_c = Image.fromarray(crop_rgb, mode="RGB").resize(size, Image.Resampling.BILINEAR)
            arr = np.asarray(im_c, dtype=np.float32) / np.float32(255.0)
            return np.moveaxis((arr - mean) / std, -1, 0).astype(np.float32)

        vis_map: dict[int, int] = defaultdict(int)
        if work_items:
            if len(work_items) >= 8:
                with ThreadPoolExecutor(max_workers=4) as ex:
                    work_tensors = list(ex.map(_resize_crop, work_items))
            else:
                work_tensors = [_resize_crop(it) for it in work_items]
            if base_crop_tensors is not None and vis_indices:
                for (pi, ci, _), tc in zip(work_items, work_tensors, strict=True):
                    if pi in vis_indices:
                        vis_map[pi] += int((np.abs(tc - base_crop_tensors[ci]).max(axis=0) > 1e-6).sum())
            computed = self.encode_tensor_batch(np.stack(work_tensors, axis=0))
            self.p3_crop_forwards += len(work_tensors)
        else:
            computed = np.empty((0, base_crop_emb.shape[1]), dtype=np.float32)

        per_probe = [base_crop_emb.copy() for _ in range(len(probes))]
        for k, (pi, ci, _) in enumerate(work_items):
            per_probe[pi][ci] = computed[k]

        agg = np.stack([aggregate_multicrop_embeddings(c) for c in per_probe], axis=0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.p3_seconds += time.perf_counter() - t0
        return agg, dict(vis_map)


def _score_country_margins(
    img_embeds: np.ndarray,
    country_feats_np: np.ndarray,
    target_cid: int,
    confuser_cid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (target_cos, confuser_cos, margin, target_rank_1based) for batch of embeddings."""
    cos = img_embeds @ country_feats_np.T  # (N, 124)
    t_cos = cos[:, target_cid].astype(np.float64)
    c_cos = cos[:, confuser_cid].astype(np.float64)
    margin = t_cos - c_cos
    # 1-based rank of target among 124 classes (1 = top-1)
    ranks = (cos > t_cos[:, None]).sum(axis=1) + 1
    return t_cos, c_cos, margin, ranks.astype(np.int32)


def _probe_tensor_visible_px(
    rgb_base: np.ndarray,
    rgb_probe: np.ndarray,
    spec: PreprocessSpec,
    preproc: str,
) -> int:
    if preproc == "P2":
        tb = preprocess_p2_letterbox(rgb_base, spec)
        tp = preprocess_p2_letterbox(rgb_probe, spec)
        return int((np.abs(tp - tb).max(axis=0) > 1e-6).sum())
    tb, _ = preprocess_p3_multicrop(rgb_base, spec)
    tp, _ = preprocess_p3_multicrop(rgb_probe, spec)
    return int((np.abs(tp - tb).max(axis=1) > 1e-6).sum())


# ---------------------------------------------------------------------------
# Condition-Specific Independent Weather Prompts (Locked from Rounds 7, 8.1, 9.1, 10.1)
# ---------------------------------------------------------------------------


def _build_weather_prompt_sets(args: argparse.Namespace) -> dict[str, dict[str, list[str]]]:
    r81 = json.loads(args.r81_config.read_text(encoding="utf-8"))
    r91 = json.loads(args.r91_config.read_text(encoding="utf-8"))
    r7 = json.loads(args.r7_config.read_text(encoding="utf-8"))
    r101 = json.loads(args.r101_config.read_text(encoding="utf-8"))
    a_p = r81["overcast_evaluation"]["independent_clip_prompts"]
    b_p = r91["evaluation"]["streetclip_prompts"]
    c_p = r7["twilight_evaluation"]["independent_clip_prompts"]
    d_pairs = r101["evaluation"]["streetclip_prompt_pairs"]["night_vs_darkened_day"]
    return {
        "A": {"pos": list(a_p["overcast_natural"]), "neg": list(a_p["sunny_clear"])},
        "B": {"pos": list(b_p["rainy_weather"]), "neg": list(b_p["clear_dry"])},
        "C": {"pos": list(c_p["twilight_natural"]), "neg": list(c_p["daytime_midday"])},
        "D": {"pos": [p[0] for p in d_pairs], "neg": [p[1] for p in d_pairs]},
    }


# ---------------------------------------------------------------------------
# Main Round 11.0 Runner
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    r11_cfg = load_round11_0_config(args.r11_config)
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific

    ns = SimpleNamespace(
        config=args.config,
        stage0=args.stage0,
        dataset=args.dataset,
        shared_manifest=args.shared_manifest,
        shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    labels_sorted = sorted(data.inputs.labels, key=lambda x: int(x["class_id"]))
    country_labels = [str(row["prompt_country"]) for row in labels_sorted]
    assert len(set(country_labels)) == 124, f"Expected 124 unique prompt_country labels, got {len(set(country_labels))}"

    samples_all = [json.loads(ln) for ln in args.sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.smoke:
        smoke_ids = {"A07", "B08", "C05", "D08"}
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        run_mode = "smoke"
        print(f"[r11.0] SMOKE MODE: running 4 representative slots {sorted(smoke_ids)}", flush=True)
    elif args.shard_total > 1:
        samples = [s for idx, s in enumerate(samples_all) if idx % args.shard_total == args.shard_index]
        run_mode = f"shard_{args.shard_index}_of_{args.shard_total}"
        print(
            f"[r11.0] SHARD {args.shard_index}/{args.shard_total}: running {len(samples)} slots "
            f"{[s['sample_id'] for s in samples]}",
            flush=True,
        )
    else:
        samples = samples_all
        run_mode = "full_40_slots"
        print(f"[r11.0] FULL MODE: running all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load published R4.2 parity hashes
    parity_rows = _read_csv(args.r42_parity_csv)
    r42_hashes = {r["sample_id"]: r["published_pixel_hash"] for r in parity_rows}
    r42_dirs = {
        "A": args.r42_a_dir,
        "B": args.r42_b_dir,
        "C": args.r42_c_dir,
        "D": args.r42_d_dir,
    }

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 0. Initialize StreetCLIP (P2/P3 ONLY), verify Stage 2 P2 parity & P3 skip parity
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    scorer = BatchedP2P3StreetCLIP(base_cfg, args.model_index, batch_size=int(r11_cfg["streetclip"]["batch_size"]))

    country_tmpl = base_cfg["evidence"]["country_prompt"]
    country_feats_t = scorer.encode_texts([country_tmpl.format(country=c) for c in country_labels])
    country_feats_np = country_feats_t.cpu().numpy().astype(np.float32)

    weather_prompt_sets = _build_weather_prompt_sets(args)
    weather_feats_np: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cond, grp in weather_prompt_sets.items():
        pf = scorer.encode_texts(grp["pos"]).cpu().numpy().astype(np.float32)
        nf = scorer.encode_texts(grp["neg"]).cpu().numpy().astype(np.float32)
        weather_feats_np[cond] = (pf, nf)

    # Also instantiate core StreetCLIP spec just to assert bit-exact P2 == Stage 2 prepare_image
    sc_models = LockedModels(config_obj, args.model_index, args.model_lock, ("streetclip",))
    stage2_sc = StreetCLIP(sc_models, base_cfg, labels_sorted)
    assert stage2_sc.spec == scorer.spec, f"Spec mismatch: {stage2_sc.spec} vs {scorer.spec}"
    del stage2_sc, sc_models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    sc_load_s = time.perf_counter() - t_load0

    # ------------------------------------------------------------------
    # 1. Load & verify all slots (R4.2 PNG bit-exact, Stage 2 u_blur parity, E1, E3, E4 prep)
    # ------------------------------------------------------------------
    e1_slot_rows: list[dict[str, Any]] = []
    e1_parent_rows: list[dict[str, Any]] = []
    e1_overlap_rows: list[dict[str, Any]] = []
    e1_class_agg: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    e1_unknown_agg: dict[str, int] = defaultdict(int)
    e1_semantic_agg: dict[str, int] = defaultdict(int)

    e2_region_ev_rows: list[dict[str, Any]] = []
    e2_region_summary_rows: list[dict[str, Any]] = []

    e3_slot_rows: list[dict[str, Any]] = []
    e3_sens_rows: list[dict[str, Any]] = []
    e3_shadow_cov_rows: list[dict[str, Any]] = []

    e4_surface_rows: list[dict[str, Any]] = []
    e4_probe_records: list[dict[str, Any]] = []

    # Queue for batched DINOv3 & Depth Anything V2 evaluation (loaded AFTER StreetCLIP to minimize VRAM!)
    gpu_eval_queue: list[dict[str, Any]] = []  # {"key", "sample_id", "kind", "rgb_x", "rgb_f", "rgb_probe", "depth_x", "meta"}

    stage2_blur_max_diff = 0.0
    p2_stage2_tensor_max_diff = 0.0
    p3_skip_parity_max_diff = 0.0
    p3_skip_checked = False
    r42_verified_count = 0
    r42_prop_verified_count = 0
    ev_levels = [float(x) for x in r11_cfg["e2_photometric_evidence"]["ev_levels"]]
    e2_cfg = r11_cfg["e2_photometric_evidence"]
    e3_cfg = r11_cfg["e3_ccr_edge_audit"]
    e4_cfg = r11_cfg["e4_physical_relighting"]
    ev_base_cfg = base_cfg["evidence"]

    # Cache base info per slot for stats & visual export
    slot_meta: dict[str, dict[str, Any]] = {}

    for s_idx, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        cond = str(srow["executed_condition"])
        group = str(srow["group"])
        gain = float(srow["gain"])
        h_f_expected = r42_hashes[sid]

        rgb_x, s2_rows, s2_masks, prot_union, ui_mask = data.source(src_id)
        h, w = rgb_x.shape[:2]
        f_rad = geo_feather_radius((h, w), base_cfg["segmentation"])

        # Raw Stage 1 masks & protected_seg (without UI)
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])

        # Stage 2 score & raw cosines for blur parity verification
        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, raw_meta, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        cached_cosines = raw_arrs["cosines"]
        target_cid = int(score_meta["class_id"])
        confuser_cid = int(score_meta["confuser_id"])
        target_country = country_labels[target_cid]
        confuser_country = country_labels[confuser_cid]

        # Verify Stage 2 u_blur parity from cached raw cosines
        c_t = cached_cosines[:, target_cid].astype(np.float64)
        c_c = cached_cosines[:, confuser_cid].astype(np.float64)
        c_m = c_t - c_c
        for r2 in s2_rows:
            v_idx = int(r2["variant_index"])
            ctrl_idxs = [int(it["variant_index"]) for it in r2["controls"]]
            cal = core_calibrate(c_m[0] - c_m[v_idx], c_m[0] - c_m[ctrl_idxs], bool(r2["too_small"]), ev_base_cfg)
            u_cached = r2["B3"]["u"]
            if u_cached is not None and cal["u"] is not None:
                stage2_blur_max_diff = max(stage2_blur_max_diff, abs(float(u_cached) - float(cal["u"])))

        # Verify P2 == Stage 2 prepare_image bit-exact on rgb_x
        t_core = prepare_image(rgb_x, scorer.spec)
        t_p2 = preprocess_p2_letterbox(rgb_x, scorer.spec)
        p2_stage2_tensor_max_diff = max(p2_stage2_tensor_max_diff, float(np.abs(t_core - t_p2).max()))

        # Load & verify R4.2 lossless F PNG bit-exact and R4.2 FP32 proposal .npz
        f_png_path = r42_dirs[cond] / sid / "core" / "synthetic.png"
        rgb_f = read_png(f_png_path, (h, w))
        if pixel_hash(rgb_f) != h_f_expected:
            raise RuntimeError(f"R4.2 PNG checksum mismatch on {sid}: {pixel_hash(rgb_f)} != {h_f_expected}")
        r42_verified_count += 1

        prop_files = sorted((r42_dirs[cond] / sid / "new-proposals").glob("*.npz"))
        if not prop_files:
            raise FileNotFoundError(f"Missing R4.2 FP32 proposal .npz for {sid}")
        with np.load(prop_files[0], allow_pickle=False) as zp:
            proposal_fp32 = zp["image"].astype(np.float32)
        r42_prop_verified_count += 1

        rgb_t = reference(rgb_x, gain, ui_mask)
        depth_raw = data.depth(src_id)
        depth_norm, _, _ = normalize_depth(depth_raw, base_cfg["metrics"]["depth_percentiles"])
        caps = permissions(s2_rows, s2_masks, prot_union, "B3", cond)

        # --------------------------------------------------------------
        # EXPERIMENT E1 — Exact Hierarchical K Decomposition
        # --------------------------------------------------------------
        e1 = decompose_keep_masks(caps, ui_mask, prot_seg, s1_rows, s1_masks, s2_rows, s2_masks, cond, "B3")
        assert e1["reconstructs_k_bit_exact"], f"E1 failed bit-exact K reconstruction on {sid}!"

        tot_px = float(e1["total_px"])
        nui_px = float(max(e1["non_ui_px"], 1))
        k_px = float(max(e1["k_px"], 1))

        e1_rec = {
            "sample_id": sid, "slot_id": srow["slot_id"], "source_id": src_id,
            "condition": cond, "group": group, "country": target_country,
            "total_px": e1["total_px"], "non_ui_px": e1["non_ui_px"],
            "K_px": e1["k_px"], "L_px": e1["l_px"], "R_px": e1["r_px"],
            "K_frac_full": e1["k_px"] / tot_px, "K_frac_non_ui": e1["k_px"] / nui_px,
            "L_frac_non_ui": e1["l_px"] / nui_px, "R_frac_non_ui": e1["r_px"] / nui_px,
            "K_hard_px": e1["k_hard_px"], "K_hard_frac_K": e1["k_hard_px"] / k_px, "K_hard_frac_non_ui": e1["k_hard_px"] / nui_px,
            "K_semantic_px": e1["k_semantic_px"], "K_semantic_frac_K": e1["k_semantic_px"] / k_px, "K_semantic_frac_non_ui": e1["k_semantic_px"] / nui_px,
            "K_xai_px": e1["k_xai_px"], "K_xai_frac_K": e1["k_xai_px"] / k_px, "K_xai_frac_non_ui": e1["k_xai_px"] / nui_px,
            "K_candidate_px": e1["k_candidate_px"], "K_candidate_frac_K": e1["k_candidate_px"] / k_px, "K_candidate_frac_non_ui": e1["k_candidate_px"] / nui_px,
            "K_candidate_unambiguous_px": e1["k_candidate_unambiguous_px"],
            "K_candidate_multi_overlap_px": e1["k_candidate_multi_overlap_px"],
            "K_candidate_keep_vs_nonkeep_px": e1["k_candidate_keep_vs_nonkeep_px"],
            "reconstructs_K_bit_exact": e1["reconstructs_k_bit_exact"],
        }
        for cname in E1_CAUSE_ORDER:
            e1_rec[f"{cname}_px"] = e1["cause_pixels"][cname]
            e1_rec[f"{cname}_frac_K"] = e1["cause_pixels"][cname] / k_px
        e1_slot_rows.append(e1_rec)

        for pr in e1["parent_rows"]:
            e1_parent_rows.append({"sample_id": sid, "condition": cond, "group": group, **pr})
        e1_overlap_rows.append({"sample_id": sid, "condition": cond, **e1["raw_overlaps"]})
        for cls_nm, px_cnt in e1["candidate_class_px"].items():
            e1_class_agg[(cond, cls_nm)]["k_candidate_px"] += px_cnt
            e1_class_agg[("All", cls_nm)]["k_candidate_px"] += px_cnt
        for cls_nm, px_cnt in e1["sky_xai_class_px"].items():
            e1_class_agg[(cond, cls_nm)]["k_xai_sky_px"] += px_cnt
            e1_class_agg[("All", cls_nm)]["k_xai_sky_px"] += px_cnt
        for uk, upx in e1["unknown_sublabel_px"].items():
            e1_unknown_agg[uk] += upx
        for sk, spx in e1["semantic_sublabel_px"].items():
            e1_semantic_agg[sk] += spx

        # --------------------------------------------------------------
        # EXPERIMENT E2 — Counterfactual Photometric Evidence (X & F, P2 & P3)
        # --------------------------------------------------------------
        # Precompute deterministic control offsets & reusable inward feather ONCE per region!
        # Shifted control masks have identical shape -> exact same inward feather w_sub shifted by (dx, dy)!
        region_ctrl_offsets: list[list[tuple[int, int]]] = []
        region_ctrl_ui_counts: list[int] = []
        region_bbox_weights: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        for r2, m2 in zip(s2_rows, s2_masks, strict=True):
            c_seed = child_seed(int(r11_cfg["root_seed"]), str(e2_cfg["control_seed_stream"]), [src_id, str(r2["region_id"])])
            offs_prot = control_positions(m2, c_seed, int(e2_cfg["controls_max"]), prot_union)
            offs_ui = control_positions(m2, c_seed, int(e2_cfg["controls_max"]), ui_mask)
            region_ctrl_offsets.append(offs_prot)
            region_ctrl_ui_counts.append(len(offs_ui))
            ys, xs = np.nonzero(m2)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            w_sub = feather(m2[y0:y1, x0:x1], f_rad)[..., 0]
            region_bbox_weights.append(((y0, y1, x0, x1), w_sub))

        # Evaluate both references Z in {X, F}
        ref_imgs = {"X": rgb_x, "F": rgb_f}
        e2_slot_store: dict[tuple[str, str, str, float], dict[str, Any]] = {}  # (rid, ref, preproc, ev) -> record
        cached_f_crops_p3: np.ndarray | None = None

        for ref_name, z_rgb in ref_imgs.items():
            z_lin_full = linear(z_rgb / np.float32(255.0))
            base_t_p2 = preprocess_p2_letterbox(z_rgb, scorer.spec)
            base_emb_p2 = scorer.encode_tensor_batch(base_t_p2[None, ...])[0]
            scorer.p2_forwards += 1
            base_crops_t_p3, base_crops_p3, base_emb_p3 = scorer.encode_p3_base(z_rgb)
            if ref_name == "F":
                cached_f_crops_p3 = base_crops_p3
            b_t2, b_c2, b_m2, b_rk2 = _score_country_margins(base_emb_p2[None, :], country_feats_np, target_cid, confuser_cid)
            b_t3, b_c3, b_m3, b_rk3 = _score_country_margins(base_emb_p3[None, :], country_feats_np, target_cid, confuser_cid)

            base_scores = {
                "P2": (float(b_t2[0]), float(b_c2[0]), float(b_m2[0]), int(b_rk2[0])),
                "P3": (float(b_t3[0]), float(b_c3[0]), float(b_m3[0]), int(b_rk3[0])),
            }

            unique_imgs: list[np.ndarray] = []
            unique_masks: list[np.ndarray] = []
            target_uidx_set: set[int] = set()
            base_ph = pixel_hash(z_rgb)

            probe_jobs: list[dict[str, Any]] = []
            for r_idx, (r2, m2) in enumerate(zip(s2_rows, s2_masks, strict=True)):
                rid = str(r2["region_id"])
                offs = region_ctrl_offsets[r_idx]
                (ry0, ry1, rx0, rx1), w_sub = region_bbox_weights[r_idx]
                ctrl_masks = [shifted_mask(m2, o) for o in offs]
                ctrl_ious = [mask_iou(m2, cm) for cm in ctrl_masks]

                for ev in ev_levels:
                    if abs(ev) == 0.0:
                        p_u8, diag = apply_exposure_intervention(
                            z_rgb, m2, 0.0, f_rad, forbidden_mask=prot_union,
                            rgb_lin_full=z_lin_full, precomputed_bbox_weight=((ry0, ry1, rx0, rx1), w_sub),
                        )
                        assert pixel_hash(p_u8) == base_ph, f"d=0 identity violation on {sid} {rid}!"
                        probe_jobs.append({
                            "r_idx": r_idx, "ev": 0.0, "diag": diag,
                            "target_uidx": -1, "ctrl_uidxs": [], "ctrl_diags": [], "ctrl_ious": ctrl_ious,
                        })
                        continue

                    p_u8, diag = apply_exposure_intervention(
                        z_rgb, m2, ev, f_rad, forbidden_mask=prot_union,
                        rgb_lin_full=z_lin_full, precomputed_bbox_weight=((ry0, ry1, rx0, rx1), w_sub),
                    )
                    assert diag["outside_error"] == 0 and diag["forbidden_error"] == 0
                    if diag["changed_px"] == 0:
                        t_uidx = -1
                    else:
                        t_uidx = len(unique_imgs)
                        unique_imgs.append(p_u8)
                        unique_masks.append(m2)
                        target_uidx_set.add(t_uidx)

                    # One-time live GPU bit-exact parity check for P3 active-crop skip vs full 3-crop
                    if not p3_skip_checked and t_uidx >= 0 and len(active_p3_crops_for_mask(m2)) < 3:
                        _, _, full_agg3 = scorer.encode_p3_base(p_u8)
                        skip_agg3, _ = scorer.encode_p3_probes_with_exact_skip(base_crops_p3, [(p_u8, m2)])
                        p3_skip_parity_max_diff = float(np.abs(full_agg3 - skip_agg3[0]).max())
                        assert p3_skip_parity_max_diff < 1e-6, f"P3 skip parity failed: {p3_skip_parity_max_diff}"
                        p3_skip_checked = True

                    c_uidxs: list[int] = []
                    c_diags: list[dict[str, Any]] = []
                    # Bit-exact skip: compute_photometric_evidence returns NaN without reading control_deltas
                    # whenever too_small is True or n_controls < controls_min.
                    need_ctrls = (not bool(r2["too_small"])) and (len(offs) >= int(e2_cfg["controls_min"]))
                    if need_ctrls:
                        for cm, (dx, dy) in zip(ctrl_masks, offs, strict=True):
                            c_bbox = (ry0 + dy, ry1 + dy, rx0 + dx, rx1 + dx)
                            c_u8, c_diag = apply_exposure_intervention(
                                z_rgb, cm, ev, f_rad, forbidden_mask=prot_union,
                                rgb_lin_full=z_lin_full, precomputed_bbox_weight=(c_bbox, w_sub),
                                skip_invariant_check=True,
                            )
                            if c_diag["changed_px"] == 0:
                                c_uidxs.append(-1)
                            else:
                                c_uidxs.append(len(unique_imgs))
                                unique_imgs.append(c_u8)
                                unique_masks.append(cm)
                            c_diags.append(c_diag)

                    probe_jobs.append({
                        "r_idx": r_idx, "ev": ev, "diag": diag,
                        "target_uidx": t_uidx, "ctrl_uidxs": c_uidxs, "ctrl_diags": c_diags, "ctrl_ious": ctrl_ious,
                    })

            # Run batched P2 and batched P3 (4-thread PIL + exact active-crop skip + zero-overhead vis_px!)
            emb_p2_u, vis_p2_map = scorer.encode_p2_images(
                unique_imgs, base_tensor_for_vis=base_t_p2, vis_indices=target_uidx_set,
            )
            emb_p3_u, vis_p3_map = scorer.encode_p3_probes_with_exact_skip(
                base_crops_p3, list(zip(unique_imgs, unique_masks, strict=True)),
                base_crop_tensors=base_crops_t_p3, vis_indices=target_uidx_set,
            )

            # Score all unique embeddings against 124 countries
            sc_p2 = _score_country_margins(emb_p2_u, country_feats_np, target_cid, confuser_cid) if len(unique_imgs) else None
            sc_p3 = _score_country_margins(emb_p3_u, country_feats_np, target_cid, confuser_cid) if len(unique_imgs) else None
            sc_by_pre = {"P2": sc_p2, "P3": sc_p3}

            # Assemble per-(region, ev, ref, preproc) records
            for job in probe_jobs:
                r_idx = job["r_idx"]
                r2 = s2_rows[r_idx]
                rid = str(r2["region_id"])
                lbl = str(r2["semantic_label"])
                ev = float(job["ev"])
                diag = job["diag"]
                u_blur = r2["B3"]["u"]
                u_blur_f = float(u_blur) if (u_blur is not None and math.isfinite(float(u_blur))) else float("nan")
                too_small = bool(r2["too_small"])
                perm_b3 = r2["permissions"][cond]["B3"]
                is_k_cand_reg = (perm_b3 == "keep") and (lbl in SOFT_KEEP_CANDIDATE_CLASSES)

                ctrl_abs_evs = [cd["realized_abs_ev_mean"] for cd in job["ctrl_diags"]]
                t_abs_ev = diag["realized_abs_ev_mean"]
                ctrl_ev_ratio = (float(np.mean(ctrl_abs_evs)) / max(t_abs_ev, 1e-8)) if (ctrl_abs_evs and t_abs_ev > 1e-8) else float("nan")

                for pid in ("P2", "P3"):
                    bt, bc, bm, brk = base_scores[pid]
                    ti_vis = job["target_uidx"]
                    vis_px = (vis_p2_map.get(ti_vis, 0) if pid == "P2" else vis_p3_map.get(ti_vis, 0)) if ti_vis >= 0 else 0
                    if job["target_uidx"] == -1:
                        pt, pc_, pm, prk = bt, bc, bm, brk
                        ctrl_deltas = []
                    else:
                        arr_t, arr_c, arr_m, arr_rk = sc_by_pre[pid]
                        ti = job["target_uidx"]
                        pt, pc_, pm, prk = float(arr_t[ti]), float(arr_c[ti]), float(arr_m[ti]), int(arr_rk[ti])
                        ctrl_deltas = [bm - (bm if ci == -1 else float(arr_m[ci])) for ci in job["ctrl_uidxs"]]

                    delta_m = bm - pm
                    if abs(ev) == 0.0:
                        pe = {
                            "delta_signed": 0.0, "delta_abs": 0.0, "n_controls": len(region_ctrl_offsets[r_idx]),
                            "q90_abs_control": float("nan"), "tau_photo": float("nan"), "floor_bound": False,
                            "u_photo": 0.0, "u_photo_abs": 0.0, "na_reason": "identity_ev0",
                        }
                    else:
                        pe = compute_photometric_evidence(
                            delta_m, ctrl_deltas, too_small=too_small,
                            controls_min=int(e2_cfg["controls_min"]),
                            quantile=float(e2_cfg["control_quantile"]),
                            floor=float(e2_cfg["threshold_floor"]),
                        )

                    flag_high_clip = diag["pre_clip_frac"] > float(e2_cfg["high_clipping_fraction"])
                    flag_tiny_sig = (abs(ev) > 0.0) and (
                        diag["changed_frac_of_mask"] < float(e2_cfg["tiny_changed_pixel_fraction"])
                        or diag["realized_abs_ev_mean"] < float(e2_cfg["min_realized_ev_ratio"]) * abs(ev)
                    )
                    flag_invis = (abs(ev) > 0.0) and (vis_px == 0)
                    flag_unrel_margin = bm <= 0.0
                    flag_top1_wrong = brk != 1
                    margin_flip = (bm > 0.0) and (pm <= 0.0)
                    n_ctrl_actual = len(region_ctrl_offsets[r_idx])
                    is_clean = (
                        (not too_small)
                        and (n_ctrl_actual >= int(e2_cfg["controls_min"]))
                        and (not flag_invis)
                        and (not flag_unrel_margin)
                    )

                    rec = {
                        "sample_id": sid, "slot_id": srow["slot_id"], "condition": cond, "group": group,
                        "country": target_country, "confuser_country": confuser_country,
                        "region_id": rid, "parent_region_id": str(r2["parent_region_id"]),
                        "semantic_label": lbl, "area_px": int(m2.sum()), "area_fraction": float(r2["area_fraction"]),
                        "b3_permission": perm_b3, "is_k_candidate_region": is_k_cand_reg,
                        "u_blur": u_blur_f, "blur_na_reason": r2["B3"].get("na_reason") or "",
                        "reference": ref_name, "preproc_id": pid, "ev_delta": ev,
                        "target_cos_before": bt, "target_cos_after": pt,
                        "margin_before": bm, "margin_after": pm,
                        "target_rank_before": brk, "target_rank_after": prk, "target_rank_delta": prk - brk,
                        "margin_sign_flip": margin_flip,
                        "delta_photo_signed": pe["delta_signed"], "delta_photo_abs": pe["delta_abs"],
                        "n_controls_prot": n_ctrl_actual, "n_controls_ui_only": region_ctrl_ui_counts[r_idx],
                        "ctrl_mean_iou": float(np.mean(job["ctrl_ious"])) if job["ctrl_ious"] else float("nan"),
                        "ctrl_realized_ev_ratio": ctrl_ev_ratio,
                        "q90_abs_control": pe["q90_abs_control"], "tau_photo": pe["tau_photo"],
                        "u_photo": pe["u_photo"], "u_photo_abs": pe["u_photo_abs"],
                        "photo_na_reason": pe["na_reason"] or "",
                        "quadrant_b05": classify_quadrant(u_blur_f, pe["u_photo"], photo_boundary=0.5) if abs(ev) > 0 else "identity",
                        "quadrant_b10": classify_quadrant(u_blur_f, pe["u_photo"], photo_boundary=1.0) if abs(ev) > 0 else "identity",
                        "quadrant_abs_b05": classify_quadrant(u_blur_f, pe["u_photo_abs"], photo_boundary=0.5) if abs(ev) > 0 else "identity",
                        "quadrant_abs_b10": classify_quadrant(u_blur_f, pe["u_photo_abs"], photo_boundary=1.0) if abs(ev) > 0 else "identity",
                        "pre_clip_frac": diag["pre_clip_frac"], "sat_high_frac": diag["saturation_high_frac"],
                        "sat_low_frac": diag["saturation_low_frac"],
                        "realized_ev_mean": diag["realized_ev_mean"], "realized_abs_ev_mean": diag["realized_abs_ev_mean"],
                        "changed_px": diag["changed_px"], "changed_frac_of_mask": diag["changed_frac_of_mask"],
                        "probe_visible_tensor_px": vis_px,
                        "flag_too_small": too_small,
                        "flag_insufficient_controls": n_ctrl_actual < int(e2_cfg["controls_min"]),
                        "flag_floor_bound": pe["floor_bound"],
                        "flag_high_clipping": flag_high_clip,
                        "flag_tiny_signal": flag_tiny_sig,
                        "flag_invisible_preproc": flag_invis,
                        "flag_unreliable_margin": flag_unrel_margin,
                        "flag_top1_wrong_orig": flag_top1_wrong,
                        "is_clean_reliable": is_clean,
                    }
                    e2_region_ev_rows.append(rec)
                    e2_slot_store[(rid, ref_name, pid, ev)] = rec

        # Build per-region summary across EV levels (worst-case, median, darkening vs brightening, ±0.5 vs ±1.0)
        for r_idx, (r2, m2) in enumerate(zip(s2_rows, s2_masks, strict=True)):
            rid = str(r2["region_id"])
            lbl = str(r2["semantic_label"])
            u_blur = r2["B3"]["u"]
            u_blur_f = float(u_blur) if (u_blur is not None and math.isfinite(float(u_blur))) else float("nan")
            for ref_name in ("X", "F"):
                for pid in ("P2", "P3"):
                    recs_nz = [e2_slot_store[(rid, ref_name, pid, ev)] for ev in (-1.0, -0.5, 0.5, 1.0)]
                    u_all = [r["u_photo"] for r in recs_nz if math.isfinite(r["u_photo"])]
                    ua_all = [r["u_photo_abs"] for r in recs_nz if math.isfinite(r["u_photo_abs"])]
                    u_dark = [r["u_photo"] for r in recs_nz if r["ev_delta"] < 0 and math.isfinite(r["u_photo"])]
                    u_bright = [r["u_photo"] for r in recs_nz if r["ev_delta"] > 0 and math.isfinite(r["u_photo"])]
                    u_05 = [r["u_photo"] for r in recs_nz if abs(r["ev_delta"]) == 0.5 and math.isfinite(r["u_photo"])]
                    u_10 = [r["u_photo"] for r in recs_nz if abs(r["ev_delta"]) == 1.0 and math.isfinite(r["u_photo"])]

                    u_max = max(u_all) if u_all else float("nan")
                    u_med = float(np.median(u_all)) if u_all else float("nan")
                    ua_max = max(ua_all) if ua_all else float("nan")
                    ua_med = float(np.median(ua_all)) if ua_all else float("nan")
                    q_set_b10 = {r["quadrant_b10"] for r in recs_nz if r["quadrant_b10"] != "NA"}
                    q_set_b05 = {r["quadrant_b05"] for r in recs_nz if r["quadrant_b05"] != "NA"}

                    e2_region_summary_rows.append({
                        "sample_id": sid, "condition": cond, "group": group, "country": target_country,
                        "region_id": rid, "parent_region_id": str(r2["parent_region_id"]),
                        "semantic_label": lbl, "area_px": int(m2.sum()), "area_fraction": float(r2["area_fraction"]),
                        "b3_permission": r2["permissions"][cond]["B3"],
                        "is_k_candidate_region": (r2["permissions"][cond]["B3"] == "keep") and (lbl in SOFT_KEEP_CANDIDATE_CLASSES),
                        "u_blur": u_blur_f, "reference": ref_name, "preproc_id": pid,
                        "u_photo_worst": u_max, "u_photo_median": u_med,
                        "u_photo_abs_worst": ua_max, "u_photo_abs_median": ua_med,
                        "u_photo_dark_worst": max(u_dark) if u_dark else float("nan"),
                        "u_photo_bright_worst": max(u_bright) if u_bright else float("nan"),
                        "u_photo_05ev_worst": max(u_05) if u_05 else float("nan"),
                        "u_photo_10ev_worst": max(u_10) if u_10 else float("nan"),
                        "quadrant_worst_b05": classify_quadrant(u_blur_f, u_max, photo_boundary=0.5),
                        "quadrant_worst_b10": classify_quadrant(u_blur_f, u_max, photo_boundary=1.0),
                        "quadrant_median_b05": classify_quadrant(u_blur_f, u_med, photo_boundary=0.5),
                        "quadrant_median_b10": classify_quadrant(u_blur_f, u_med, photo_boundary=1.0),
                        "quadrant_abs_worst_b10": classify_quadrant(u_blur_f, ua_max, photo_boundary=1.0),
                        "stable_quadrant_across_4ev_b10": len(q_set_b10) == 1,
                        "stable_quadrant_across_4ev_b05": len(q_set_b05) == 1,
                        "any_margin_flip": any(r["margin_sign_flip"] for r in recs_nz),
                        "max_rank_degradation": max(r["target_rank_delta"] for r in recs_nz),
                        "any_high_clipping": any(r["flag_high_clipping"] for r in recs_nz),
                        "any_floor_bound": any(r["flag_floor_bound"] for r in recs_nz),
                        "is_clean_reliable": all(r["is_clean_reliable"] for r in recs_nz),
                    })

        # Select 1 representative K_xai_candidate region (largest area, else highest u_blur) for visual probes & GPU metrics
        cand_r_idxs = [i for i, r2 in enumerate(s2_rows) if r2["permissions"][cond]["B3"] == "keep" and r2["semantic_label"] in SOFT_KEEP_CANDIDATE_CLASSES]
        if cand_r_idxs:
            rep_idx = max(cand_r_idxs, key=lambda i: int(s2_masks[i].sum()))
        elif s2_rows:
            rep_idx = max(range(len(s2_rows)), key=lambda i: float(s2_rows[i]["B3"]["u"] or -1.0))
        else:
            rep_idx = -1

        # --------------------------------------------------------------
        # EXPERIMENT E3 — PIE-Net Photometric Invariant Edge Audit
        # --------------------------------------------------------------
        e3 = compute_ccr_and_edge_cues(rgb_x, depth_norm, s1_rows, s1_masks, ui_mask, e3_cfg)
        valid_nui = ~ui_mask
        n_v = float(max(int(valid_nui.sum()), 1))

        # Case 3 audit: T1 (markings/signs/text) vs Case 4: road/sidewalk/facade interior
        t1_interior = e1["disjoint_masks"]["K_hard_t1"] & valid_nui
        bld_road_m = np.zeros((h, w), dtype=bool)
        for i, row in enumerate(s1_rows):
            if row.get("semantic_label") in {"road", "sidewalk", "building", "house", "storefront"}:
                bld_road_m |= np.asarray(s1_masks[i], dtype=bool)
        bld_road_m &= (~prot_union)

        e3_slot_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": target_country,
            "q_luma_primary": e3["thresholds"]["q_luma_primary"],
            "q_ccr_primary": e3["thresholds"]["q_ccr_primary"],
            "q_depth_cont": e3["thresholds"]["q_depth_cont"],
            "flag_dark_frac": float((e3["flag_dark"] & valid_nui).sum()) / n_v,
            "flag_near_clip_frac": float((e3["flag_near_clip"] & valid_nui).sum()) / n_v,
            "flag_achromatic_frac": float((e3["flag_achromatic"] & valid_nui).sum()) / n_v,
            "flag_high_noise_frac": float((e3["flag_high_noise"] & valid_nui).sum()) / n_v,
            "shadow_edge_all_px": int(e3["shadow_edge_all"].sum()),
            "shadow_edge_all_frac": float(e3["shadow_edge_all"].sum()) / n_v,
            "shadow_edge_chromatic_px": int(e3["shadow_edge_chromatic"].sum()),
            "shadow_edge_achromatic_frac": float(e3["shadow_edge_achromatic"].sum()) / max(float(e3["shadow_edge_all"].sum()), 1.0),
            "material_edge_px": int(e3["material_edge"].sum()),
            "material_edge_frac": float(e3["material_edge"].sum()) / n_v,
            "t1_mean_g_luma": float(e3["g_luma"][t1_interior].mean()) if t1_interior.any() else float("nan"),
            "t1_mean_e_ccr": float(e3["e_ccr"][t1_interior].mean()) if t1_interior.any() else float("nan"),
            "t1_achromatic_frac": float((e3["flag_achromatic"] & t1_interior).sum()) / max(float(t1_interior.sum()), 1.0),
            "t1_material_edge_frac_of_strong": float((e3["material_edge"] & t1_interior).sum()) / max(float(((e3["material_edge"] | e3["shadow_edge_all"]) & t1_interior).sum()), 1.0),
            "road_facade_shadow_edge_px": int((e3["shadow_edge_all"] & bld_road_m).sum()),
            "road_facade_material_edge_px": int((e3["material_edge"] & bld_road_m).sum()),
        })
        for sg in e3["sensitivity_grid"]:
            e3_sens_rows.append({"sample_id": sid, "condition": cond, **sg})

        # --------------------------------------------------------------
        # EXPERIMENT E4 — Conservative Paired Lit/Shade Physical Relighting
        # --------------------------------------------------------------
        e4 = detect_paired_lit_shade_surfaces(rgb_x, depth_norm, s1_rows, s1_masks, ui_mask, prot_seg, e3, e1, e4_cfg)
        for sr in e4["surface_records"]:
            e4_surface_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": target_country, **sr})

        # Shadow-edge AND paired-shadow-interior coverage across K_hard / K_semantic / K_candidate / L / R
        se = e3["shadow_edge_all"]
        sh_int = e4["shadow_interior"]
        n_se = max(float(se.sum()), 1.0)
        n_shi = max(float(sh_int.sum()), 1.0)
        e3_shadow_cov_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "proxy_type": "automated_proxy_not_human_annotation",
            "shadow_edge_total_px": int(se.sum()),
            "se_in_K_hard_frac": float((se & e1["k_hard"]).sum()) / n_se,
            "se_in_K_semantic_frac": float((se & e1["k_semantic"]).sum()) / n_se,
            "se_in_K_candidate_frac": float((se & e1["k_candidate"]).sum()) / n_se,
            "se_in_K_xai_sky_frac": float((se & e1["disjoint_masks"]["K_xai_sky"]).sum()) / n_se,
            "se_in_L_frac": float((se & (caps == LIGHT)).sum()) / n_se,
            "se_in_R_frac": float((se & (caps == INPAINT)).sum()) / n_se,
            "paired_shadow_interior_px": int(sh_int.sum()),
            "shi_in_K_hard_frac": float((sh_int & e1["k_hard"]).sum()) / n_shi if sh_int.any() else float("nan"),
            "shi_in_K_semantic_frac": float((sh_int & e1["k_semantic"]).sum()) / n_shi if sh_int.any() else float("nan"),
            "shi_in_K_candidate_frac": float((sh_int & e1["k_candidate"]).sum()) / n_shi if sh_int.any() else float("nan"),
            "shi_in_L_frac": float((sh_int & (caps == LIGHT)).sum()) / n_shi if sh_int.any() else float("nan"),
            "shi_in_R_frac": float((sh_int & (caps == INPAINT)).sum()) / n_shi if sh_int.any() else float("nan"),
        })

        # Generate E4 diagnostic probes when eligible (else record NA + exact identity F)
        e4_viz_imgs: dict[str, np.ndarray] = {}
        if e4["has_eligible"]:
            dom_e4 = e4["m_e4"]
            p_r10, d_r10 = apply_physical_relighting_probe(rgb_f, e4["v_map"], e4["r_map"], dom_e4, 1.0, ui_mask=ui_mask, protected_seg=prot_seg)
            assert pixel_hash(p_r10) == h_f_expected, f"E4 rho=1.0 identity violation on {sid}"
            p_r05, d_r05 = apply_physical_relighting_probe(rgb_f, e4["v_map"], e4["r_map"], dom_e4, 0.5, ui_mask=ui_mask, protected_seg=prot_seg)
            p_r00, d_r00 = apply_physical_relighting_probe(rgb_f, e4["v_map"], e4["r_map"], dom_e4, 0.0, ui_mask=ui_mask, protected_seg=prot_seg)
            p_lo, d_lo = apply_light_only_on_domain(rgb_t, rgb_f, proposal_fp32, dom_e4, base_cfg, ui_mask=ui_mask, protected_seg=prot_seg)
            p_u05, d_u05 = apply_uniform_matched_exposure(rgb_f, dom_e4, d_r05["mean_abs_log2_y"], f_rad, ui_mask=ui_mask, protected_seg=prot_seg, sign=-1.0)
            p_u00, d_u00 = apply_uniform_matched_exposure(rgb_f, dom_e4, d_r00["mean_abs_log2_y"], f_rad, ui_mask=ui_mask, protected_seg=prot_seg, sign=-1.0)

            e4_viz_imgs = {"rho05": p_r05, "rho00": p_r00, "light_only": p_lo, "unif05": p_u05}
            e4_variants = [
                ("R4.2_baseline_rho10", p_r10, d_r10["mean_abs_log2_y"], d_r10["pre_clip_frac"], 0.0),
                ("E4_physical_rho05", p_r05, d_r05["mean_abs_log2_y"], d_r05["pre_clip_frac"], 0.0),
                ("E4_physical_rho00", p_r00, d_r00["mean_abs_log2_y"], d_r00["pre_clip_frac"], 0.0),
                ("E4_light_only_hi", p_lo, d_lo["mean_abs_log2_y"], 0.0, 0.0),
                ("E4_uniform_matched_rho05", p_u05, d_u05["realized_mean_abs_log2_y"], 0.0, d_u05["match_residual"]),
                ("E4_uniform_matched_rho00", p_u00, d_u00["realized_mean_abs_log2_y"], 0.0, d_u00["match_residual"]),
            ]

            # Batch P2 & P3 StreetCLIP on the 6 E4 variants (reuse exact cached F P3 crop embeddings!)
            e4_imgs_list = [v[1] for v in e4_variants]
            e4_emb_p2, _ = scorer.encode_p2_images(e4_imgs_list)
            f_crops_p3 = cached_f_crops_p3 if cached_f_crops_p3 is not None else scorer.encode_p3_base(rgb_f)[1]
            e4_emb_p3, _ = scorer.encode_p3_probes_with_exact_skip(f_crops_p3, [(im, dom_e4) for im in e4_imgs_list])

            t2, c2, m2_sc, rk2 = _score_country_margins(e4_emb_p2, country_feats_np, target_cid, confuser_cid)
            t3, c3, m3_sc, rk3 = _score_country_margins(e4_emb_p3, country_feats_np, target_cid, confuser_cid)
            wf_pos, wf_neg = weather_feats_np[cond]
            w_p2 = (e4_emb_p2 @ wf_pos.T).mean(axis=1) - (e4_emb_p2 @ wf_neg.T).mean(axis=1)
            w_p3 = (e4_emb_p3 @ wf_pos.T).mean(axis=1) - (e4_emb_p3 @ wf_neg.T).mean(axis=1)

            for vi, (vname, vim, abs_ev, pclip, mres) in enumerate(e4_variants):
                sm = compute_structural_photometric_metrics(
                    rgb_f, vim, dom_e4, e3, ui_mask=ui_mask, protected_seg=prot_seg,
                    shadow_interior_mask=e4["shadow_interior"],
                )
                hz = harris_zncc_correspondence(rgb_f, vim, dom_e4, max_kp=int(e4_cfg["harris_max_keypoints"]))
                rec_e4 = {
                    "sample_id": sid, "condition": cond, "group": group, "country": target_country,
                    "status": "eligible", "n_eligible_surfaces": e4["n_eligible_surfaces"],
                    "domain_px": int(dom_e4.sum()),
                    "domain_in_K_candidate_frac": float((dom_e4 & e1["k_candidate"]).sum()) / max(float(dom_e4.sum()), 1.0),
                    "variant": vname, "realized_abs_log2_y": abs_ev, "pre_clip_frac": pclip, "match_residual": mres,
                    "p2_target_cos": float(t2[vi]), "p2_geo_margin": float(m2_sc[vi]), "p2_rank": int(rk2[vi]),
                    "p2_weather_score": float(w_p2[vi]),
                    "p3_target_cos": float(t3[vi]), "p3_geo_margin": float(m3_sc[vi]), "p3_rank": int(rk3[vi]),
                    "p3_weather_score": float(w_p3[vi]),
                    "dino_x_to_probe": float("nan"), "dino_f_to_probe": float("nan"),
                    "depth_x_to_probe": float("nan"), "depth_f_to_probe": float("nan"),
                    **sm, **hz,
                }
                e4_probe_records.append(rec_e4)
                gpu_eval_queue.append({
                    "kind": "e4", "target_rec": rec_e4, "sample_id": sid,
                    "rgb_x": rgb_x, "rgb_f": rgb_f, "rgb_probe": vim, "depth_x": depth_raw,
                    "valid_mask": ~ui_mask,
                })
        else:
            e4_probe_records.append({
                "sample_id": sid, "condition": cond, "group": group, "country": target_country,
                "status": "NA", "n_eligible_surfaces": 0, "domain_px": 0,
                "variant": "NA_identity",
            })

        # --------------------------------------------------------------
        # Export Visual Assets for Gallery + Queue Representative E2 GPU Metrics
        # --------------------------------------------------------------
        sviz = viz_dir / sid
        sviz.mkdir(parents=True, exist_ok=True)
        _save_jpg(sviz / "orig_X.jpg", rgb_x, quality=88)
        _save_jpg(sviz / "exp_T.jpg", rgb_t, quality=88)
        _save_jpg(sviz / "r42_F.jpg", rgb_f, quality=88)

        # E1 K-decomposition overlay
        pal = np.array([
            [50, 175, 95],   # 0: R (Inpaint) - green
            [60, 140, 235],  # 1: L (Light-only) - blue
            [215, 55, 55],   # 2: K_hard - red
            [165, 95, 220],  # 3: K_semantic - purple
            [235, 195, 50],  # 4: K_xai_sky - yellow
            [255, 130, 25],  # 5: K_xai_candidate (Soft Keep candidate) - bright orange!
        ], dtype=np.float32)
        ov_e1 = np.rint(0.48 * rgb_x.astype(np.float32) + 0.52 * pal[e1["code_map"]]).clip(0, 255).astype(np.uint8)
        _save_jpg(sviz / "e1_k_decomp.jpg", ov_e1, quality=88)

        # E2 fixed-scale blur & photometric evidence maps [0.0, 3.0]
        blur_map = np.zeros((h, w), dtype=np.float32)
        photo_map = np.zeros((h, w), dtype=np.float32)
        for r2, m2 in zip(s2_rows, s2_masks, strict=True):
            rid = str(r2["region_id"])
            ub = r2["B3"]["u"]
            if ub is not None and math.isfinite(float(ub)):
                blur_map = np.where(m2, np.maximum(blur_map, float(ub)), blur_map)
            up_vals = [e2_slot_store[(rid, "F", "P2", ev)]["u_photo"] for ev in (-1.0, -0.5, 0.5, 1.0)]
            up_vals = [v for v in up_vals if math.isfinite(v)]
            if up_vals:
                photo_map = np.where(m2, np.maximum(photo_map, max(up_vals)), photo_map)
        _save_jpg(sviz / "e2_blur_map.jpg", _colorize_scalar_fixed(blur_map, 0.0, 3.0, "inferno"), quality=88)
        _save_jpg(sviz / "e2_photo_map.jpg", _colorize_scalar_fixed(photo_map, 0.0, 3.0, "inferno"), quality=88)

        # E2 exposure diagnostic probes on representative region (explicitly stamped!)
        rep_mask = s2_masks[rep_idx] if rep_idx >= 0 else np.zeros((h, w), dtype=bool)
        rep_rid = str(s2_rows[rep_idx]["region_id"]) if rep_idx >= 0 else "none"
        rep_lbl = str(s2_rows[rep_idx]["semantic_label"]) if rep_idx >= 0 else "none"
        for tag, ev_v in (("m10", -1.0), ("m05", -0.5), ("p05", 0.5), ("p10", 1.0)):
            pr_u8, pr_d = apply_exposure_intervention(rgb_f, rep_mask, ev_v, f_rad, forbidden_mask=prot_union)
            _save_jpg(
                sviz / f"e2_probe_{tag}.jpg",
                _stamp_banner(pr_u8, f"DIAGNOSTIC PROBE ONLY (NOT OFFICIAL) | {sid} {rep_rid} ({rep_lbl}) {ev_v:+.1f} EV"),
                quality=88,
            )
            if tag in ("m10", "p10") and rep_idx >= 0:
                sm_e2 = compute_structural_photometric_metrics(rgb_f, pr_u8, rep_mask, e3, ui_mask=ui_mask, protected_seg=prot_seg)
                hz_e2 = harris_zncc_correspondence(rgb_f, pr_u8, rep_mask, max_kp=int(e4_cfg["harris_max_keypoints"]))
                r_p2 = e2_slot_store[(rep_rid, "F", "P2", ev_v)]
                r_p3 = e2_slot_store[(rep_rid, "F", "P3", ev_v)]
                rep_rec = {
                    "sample_id": sid, "condition": cond, "group": group, "region_id": rep_rid,
                    "semantic_label": rep_lbl, "is_k_candidate": bool(r_p2["is_k_candidate_region"]),
                    "ev_delta": ev_v, "u_blur": r_p2["u_blur"],
                    "u_photo_p2": r_p2["u_photo"], "u_photo_p3": r_p3["u_photo"],
                    "pre_clip_frac": pr_d["pre_clip_frac"], "realized_ev_mean": pr_d["realized_ev_mean"],
                    "dino_x_to_probe": float("nan"), "dino_f_to_probe": float("nan"),
                    "depth_x_to_probe": float("nan"), "depth_f_to_probe": float("nan"),
                    **sm_e2, **hz_e2,
                }
                gpu_eval_queue.append({
                    "kind": "e2_rep", "target_rec": rep_rec, "sample_id": sid,
                    "rgb_x": rgb_x, "rgb_f": rgb_f, "rgb_probe": pr_u8, "depth_x": depth_raw,
                    "valid_mask": ~ui_mask,
                })

        # E3 CCR / Luminance / Shadow-Material Edge diagnostic overlay (fixed scale!)
        e3_ov = (0.45 * rgb_x.astype(np.float32)).astype(np.float32)
        e3_ov[e3["material_edge"]] = np.array([255, 70, 70], dtype=np.float32)          # Red = material/structure edge
        e3_ov[e3["shadow_edge_chromatic"]] = np.array([40, 235, 255], dtype=np.float32) # Cyan = chromatic shadow-edge proxy
        e3_ov[e3["shadow_edge_achromatic"]] = np.array([255, 220, 40], dtype=np.float32)# Yellow = achromatic weak-CCR edge (caveat!)
        _save_jpg(sviz / "e3_edges_overlay.jpg", np.rint(e3_ov).clip(0, 255).astype(np.uint8), quality=88)
        _save_jpg(sviz / "e3_ccr_map.jpg", _colorize_scalar_fixed(e3["e_ccr"], 0.0, 0.5, "viridis"), quality=88)
        _save_jpg(sviz / "e3_luma_grad.jpg", _colorize_scalar_fixed(e3["g_luma"], 0.0, 0.5, "inferno"), quality=88)

        # E4 diagnostic probes visuals (stamped!)
        if e4_viz_imgs:
            _save_jpg(sviz / "e4_phys_rho05.jpg", _stamp_banner(e4_viz_imgs["rho05"], f"DIAGNOSTIC PROBE | {sid} E4 Physical rho=0.5"), quality=88)
            _save_jpg(sviz / "e4_phys_rho00.jpg", _stamp_banner(e4_viz_imgs["rho00"], f"DIAGNOSTIC PROBE | {sid} E4 Physical rho=0.0"), quality=88)
            _save_jpg(sviz / "e4_light_only.jpg", _stamp_banner(e4_viz_imgs["light_only"], f"DIAGNOSTIC PROBE | {sid} E4 Light-only h_i"), quality=88)
            _save_jpg(sviz / "e4_unif_matched.jpg", _stamp_banner(e4_viz_imgs["unif05"], f"DIAGNOSTIC PROBE | {sid} E4 Uniform Matched (rho=0.5)"), quality=88)

        # Native 1:1 crop (384x384) centered on E4 shadow boundary if eligible, else representative K_candidate centroid
        focus_mask = (e4["m_e4"] & e3["shadow_edge_all"]) if (e4["has_eligible"] and (e4["m_e4"] & e3["shadow_edge_all"]).any()) else (rep_mask if rep_mask.any() else ~ui_mask)
        fy, fx = np.nonzero(focus_mask)
        cy, cx = int(np.median(fy)), int(np.median(fx))
        cs = 384
        cy0 = max(0, min(h - cs, cy - cs // 2))
        cx0 = max(0, min(w - cs, cx - cs // 2))
        crop_panels = [
            _stamp_banner(rgb_x[cy0:cy0+cs, cx0:cx0+cs], f"{sid} Orig X (1:1)"),
            _stamp_banner(rgb_f[cy0:cy0+cs, cx0:cx0+cs], "R4.2 F (1:1)"),
            _stamp_banner(ov_e1[cy0:cy0+cs, cx0:cx0+cs], "K Decomp (1:1)"),
            _stamp_banner(np.rint(e3_ov).clip(0, 255).astype(np.uint8)[cy0:cy0+cs, cx0:cx0+cs], "E3 CCR/Edge (1:1)"),
        ]
        if e4_viz_imgs:
            crop_panels.append(_stamp_banner(e4_viz_imgs["rho05"][cy0:cy0+cs, cx0:cx0+cs], "E4 Phys rho=0.5"))
            crop_panels.append(_stamp_banner(e4_viz_imgs["rho00"][cy0:cy0+cs, cx0:cx0+cs], "E4 Phys rho=0.0"))
        else:
            p_m10, _ = apply_exposure_intervention(rgb_f, rep_mask, -1.0, f_rad, forbidden_mask=prot_union)
            p_p10, _ = apply_exposure_intervention(rgb_f, rep_mask, +1.0, f_rad, forbidden_mask=prot_union)
            crop_panels.append(_stamp_banner(p_m10[cy0:cy0+cs, cx0:cx0+cs], "E2 -1.0 EV"))
            crop_panels.append(_stamp_banner(p_p10[cy0:cy0+cs, cx0:cx0+cs], "E2 +1.0 EV"))
        _save_jpg(sviz / "crop_1to1.jpg", np.concatenate(crop_panels, axis=1), quality=90)

        slot_meta[sid] = {
            "condition": cond, "group": group, "country": target_country,
            "e4_eligible": e4["has_eligible"], "rep_region": f"{rep_rid} ({rep_lbl})",
            "crop_xywh": [cx0, cy0, cs, cs],
        }
        if (s_idx + 1) % 5 == 0 or (s_idx + 1) == len(samples):
            print(f"[r11.0] Processed {s_idx + 1}/{len(samples)} slots (P2 fwds={scorer.p2_forwards}, P3 crop fwds={scorer.p3_crop_forwards}, P3 skips={scorer.p3_crop_skips})", flush=True)

    # Capture StreetCLIP counters & free VRAM before loading DINOv3 + Depth Anything V2
    sc_p2_fwds = int(scorer.p2_forwards)
    sc_p3_fwds = int(scorer.p3_crop_forwards)
    sc_p3_skips = int(scorer.p3_crop_skips)
    sc_p2_s = float(scorer.p2_seconds)
    sc_p3_s = float(scorer.p3_seconds)
    sc_peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    sc_peak_res = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    del scorer, country_feats_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Run DINOv3 + Depth Anything V2 on E4 + Representative E2 Probes (Hash-Deduplicated!)
    # ------------------------------------------------------------------
    print(f"[r11.0] Running DINOv3 + Depth Anything V2 on {len(gpu_eval_queue)} diagnostic probes...", flush=True)
    t_im0 = time.perf_counter()
    im_locked = LockedModels(config_obj, args.metric_index, args.model_lock, ["dinov3", "depth"])
    dino_emb = DinoEmbedder(im_locked, base_cfg)
    depth_est = DepthEstimator(im_locked, base_cfg)
    dino_cache: dict[str, np.ndarray] = {}
    depth_cache: dict[str, np.ndarray] = {}
    dino_infs = 0
    depth_infs = 0

    def _get_dino(rgb: np.ndarray) -> np.ndarray:
        nonlocal dino_infs
        ph = pixel_hash(rgb)
        if ph not in dino_cache:
            dino_cache[ph] = unit_vectors(dino_emb([rgb]))[0]
            dino_infs += 1
        return dino_cache[ph]

    def _get_depth(rgb: np.ndarray) -> np.ndarray:
        nonlocal depth_infs
        ph = pixel_hash(rgb)
        if ph not in depth_cache:
            raw_d, _ = depth_est(rgb)
            depth_cache[ph] = raw_d
            depth_infs += 1
        return depth_cache[ph]

    depth_pcts = base_cfg["metrics"]["depth_percentiles"]
    e2_rep_rows: list[dict[str, Any]] = []
    for item in gpu_eval_queue:
        rx, rf, rp = item["rgb_x"], item["rgb_f"], item["rgb_probe"]
        vmask = item["valid_mask"]
        # Reuse locked Stage 1 depth for X!
        ph_x = pixel_hash(rx)
        if ph_x not in depth_cache:
            depth_cache[ph_x] = item["depth_x"]
        dx_d = _get_dino(rx)
        df_d = _get_dino(rf)
        dp_d = _get_dino(rp)
        z_x = depth_cache[ph_x]
        z_f = _get_depth(rf)
        z_p = _get_depth(rp)

        dc_x, _ = depth_consistency(z_x, z_p, vmask, depth_pcts)
        dc_f, _ = depth_consistency(z_f, z_p, vmask, depth_pcts)
        rec = item["target_rec"]
        rec["dino_x_to_probe"] = float(np.dot(dx_d, dp_d))
        rec["dino_f_to_probe"] = float(np.dot(df_d, dp_d))
        rec["depth_x_to_probe"] = float(dc_x) if dc_x is not None else float("nan")
        rec["depth_f_to_probe"] = float(dc_f) if dc_f is not None else float("nan")
        if item["kind"] == "e2_rep":
            e2_rep_rows.append(rec)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    im_eval_s = time.perf_counter() - t_im0
    total_peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    total_peak_res = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    print(f"[r11.0] DINOv3/Depth complete in {im_eval_s:.1f}s (unique dino={dino_infs}, depth={depth_infs}, peak={total_peak_alloc/1e9:.2f}GB)", flush=True)

    total_elapsed = time.perf_counter() - t_start
    raw_bundle = {
        "run_mode": run_mode,
        "shard_index": int(args.shard_index),
        "shard_total": int(args.shard_total),
        "sample_ids": [str(s["sample_id"]) for s in samples],
        "slot_meta": slot_meta,
        "e1_slot_rows": e1_slot_rows,
        "e1_parent_rows": e1_parent_rows,
        "e1_overlap_rows": e1_overlap_rows,
        "e1_class_agg": {f"{k[0]}||{k[1]}": dict(v) for k, v in e1_class_agg.items()},
        "e1_unknown_agg": dict(e1_unknown_agg),
        "e1_semantic_agg": dict(e1_semantic_agg),
        "e2_region_ev_rows": e2_region_ev_rows,
        "e2_region_summary_rows": e2_region_summary_rows,
        "e2_rep_rows": e2_rep_rows,
        "e3_slot_rows": e3_slot_rows,
        "e3_sens_rows": e3_sens_rows,
        "e3_shadow_cov_rows": e3_shadow_cov_rows,
        "e4_surface_rows": e4_surface_rows,
        "e4_probe_records": e4_probe_records,
        "telemetry": {
            "worker": worker_metadata(),
            "software_versions": _software_versions(),
            "r42_verified_count": r42_verified_count,
            "r42_prop_verified_count": r42_prop_verified_count,
            "n_slots": len(samples),
            "stage2_blur_max_diff": stage2_blur_max_diff,
            "p2_stage2_tensor_max_diff": p2_stage2_tensor_max_diff,
            "p3_skip_parity_max_diff": p3_skip_parity_max_diff,
            "streetclip_p2_forwards": sc_p2_fwds,
            "streetclip_p3_crop_forwards": sc_p3_fwds,
            "streetclip_p3_exact_crop_skips": sc_p3_skips,
            "dinov3_unique_inferences": dino_infs,
            "depth_unique_inferences": depth_infs,
            "gpu_eval_queue_size": len(gpu_eval_queue),
            "streetclip_load": sc_load_s,
            "streetclip_p2_eval": sc_p2_s,
            "streetclip_p3_eval": sc_p3_s,
            "dinov3_depth_eval": im_eval_s,
            "total_wall_seconds": total_elapsed,
            "streetclip_peak_allocated": int(sc_peak_alloc),
            "streetclip_peak_reserved": int(sc_peak_res),
            "overall_peak_allocated": int(total_peak_alloc),
            "overall_peak_reserved": int(total_peak_res),
        },
    }

    if args.shard_total > 1:
        atomic_write(out_dir / "shard_raw.json", [json.dumps(raw_bundle, allow_nan=True).encode("utf-8")])
        print(f"[r11.0] SHARD {args.shard_index}/{args.shard_total} COMPLETE in {total_elapsed:.1f}s!", flush=True)
        return

    _aggregate_and_write(raw_bundle, r11_cfg, out_dir, mode_label=run_mode, shard_workers=[raw_bundle["telemetry"]["worker"]])


def _aggregate_and_write(
    raw: dict[str, Any],
    r11_cfg: dict[str, Any],
    out_dir: Path,
    *,
    mode_label: str,
    shard_workers: list[dict[str, Any]],
) -> None:
    """Deterministic Stage 3 aggregation from raw per-slot records (single run or merged shards)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_meta = raw["slot_meta"]
    e1_slot_rows = raw["e1_slot_rows"]
    e1_parent_rows = raw["e1_parent_rows"]
    e1_overlap_rows = raw["e1_overlap_rows"]
    e1_class_agg_raw = raw["e1_class_agg"]
    e1_unknown_agg = raw["e1_unknown_agg"]
    e1_semantic_agg = raw["e1_semantic_agg"]
    e2_region_ev_rows = raw["e2_region_ev_rows"]
    e2_region_summary_rows = raw["e2_region_summary_rows"]
    e2_rep_rows = raw["e2_rep_rows"]
    e3_slot_rows = raw["e3_slot_rows"]
    e3_sens_rows = raw["e3_sens_rows"]
    e3_shadow_cov_rows = raw["e3_shadow_cov_rows"]
    e4_surface_rows = raw["e4_surface_rows"]
    e4_probe_records = raw["e4_probe_records"]
    tel = raw["telemetry"]

    # ------------------------------------------------------------------
    # 3. Aggregate Source-Level Statistics (Bootstrap 10,000, Exact Perm, Holm, LOSO)
    # ------------------------------------------------------------------
    boot_n = int(r11_cfg["statistics"]["bootstrap_resamples"])
    boot_seed = int(r11_cfg["statistics"]["bootstrap_seed"])

    # 3a. E1 summaries by Condition & Tail/Medium and by Class
    e1_cond_rows: list[dict[str, Any]] = []
    for scope_name, flt in [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("B", lambda r: r["condition"] == "B"),
        ("C", lambda r: r["condition"] == "C"),
        ("D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]:
        sub = [r for r in e1_slot_rows if flt(r)]
        if not sub:
            continue
        row_out: dict[str, Any] = {"scope": scope_name, "n_sources": len(sub)}
        for col in ("K_frac_non_ui", "L_frac_non_ui", "R_frac_non_ui",
                    "K_hard_frac_K", "K_semantic_frac_K", "K_xai_frac_K", "K_candidate_frac_K",
                    "K_hard_frac_non_ui", "K_semantic_frac_non_ui", "K_xai_frac_non_ui", "K_candidate_frac_non_ui",
                    "K_hard_ui_frac_K", "K_hard_t1_frac_K", "K_hard_person_vehicle_frac_K",
                    "K_hard_unknown_empty_frac_K", "K_hard_unsegmented_frac_K", "K_xai_sky_frac_K"):
            st = source_level_summary([r[col] for r in sub])
            row_out[f"{col}_mean"] = st["mean"]
            row_out[f"{col}_sd"] = st["sd"]
            row_out[f"{col}_median"] = st["median"]
            row_out[f"{col}_iqr"] = st["iqr"]
        e1_cond_rows.append(row_out)

    e1_class_rows: list[dict[str, Any]] = []
    for key_str, d_px in sorted(e1_class_agg_raw.items()):
        scope_c, cls_nm = key_str.split("||", 1)
        e1_class_rows.append({
            "condition": scope_c, "semantic_label": cls_nm,
            "k_candidate_px": d_px.get("k_candidate_px", 0),
            "k_xai_sky_px": d_px.get("k_xai_sky_px", 0),
        })
    for uk, px in sorted(e1_unknown_agg.items()):
        e1_class_rows.append({"condition": "All_unknown_sublabel", "semantic_label": uk, "k_candidate_px": px, "k_xai_sky_px": 0})
    for sk, px in sorted(e1_semantic_agg.items()):
        e1_class_rows.append({"condition": "All_semantic_sublabel", "semantic_label": sk, "k_candidate_px": px, "k_xai_sky_px": 0})

    # 3b. E2 Quadrant Summary Tables (across boundaries 0.5 & 1.0, X/F, P2/P3, clean vs all)
    e2_quad_rows: list[dict[str, Any]] = []
    for ref_name in ("X", "F"):
        for pid in ("P2", "P3"):
            for clean_only in (False, True):
                for agg_mode in ("worst_b05", "worst_b10", "median_b05", "median_b10", "abs_worst_b10"):
                    qcol = f"quadrant_{agg_mode}"
                    sub = [
                        r for r in e2_region_summary_rows
                        if r["reference"] == ref_name and r["preproc_id"] == pid
                        and ((not clean_only) or r["is_clean_reliable"])
                    ]
                    counts = defaultdict(int)
                    for r in sub:
                        counts[r[qcol]] += 1
                    hb_tot = counts["high_blur_high_photo"] + counts["high_blur_low_photo"]
                    e2_quad_rows.append({
                        "reference": ref_name, "preproc_id": pid,
                        "clean_reliable_only": clean_only, "mode": agg_mode,
                        "n_regions": len(sub),
                        "high_blur_high_photo": counts["high_blur_high_photo"],
                        "high_blur_low_photo": counts["high_blur_low_photo"],
                        "low_blur_high_photo": counts["low_blur_high_photo"],
                        "low_blur_low_photo": counts["low_blur_low_photo"],
                        "NA": counts["NA"],
                        "frac_low_photo_given_high_blur": (counts["high_blur_low_photo"] / hb_tot) if hb_tot else float("nan"),
                    })

    # 3c. E2 Source-Level Statistical Inference (Correlations & Paired Comparisons, Holm-corrected)
    e2_stat_rows: list[dict[str, Any]] = []
    f1_rows = []
    for ref_name in ("X", "F"):
        for pid in ("P2", "P3"):
            sub = [r for r in e2_region_summary_rows if r["reference"] == ref_name and r["preproc_id"] == pid
                   and math.isfinite(r["u_blur"]) and math.isfinite(r["u_photo_worst"])]
            per_src_rhos = []
            for sid in sorted(slot_meta):
                sr = [r for r in sub if r["sample_id"] == sid]
                if len(sr) >= 3:
                    rho_s = spearman_corr([r["u_blur"] for r in sr], [r["u_photo_worst"] for r in sr])
                    if math.isfinite(rho_s):
                        per_src_rhos.append(rho_s)
            inf = paired_source_inference(per_src_rhos, bootstrap_resamples=boot_n, seed=boot_seed)
            pooled_rho = spearman_corr([r["u_blur"] for r in sub], [r["u_photo_worst"] for r in sub])
            pooled_tau, _, _ = kendall_tau_b([r["u_blur"] for r in sub], [r["u_photo_worst"] for r in sub])
            f1_rows.append({
                "family": "F1_blur_vs_photo_corr", "comparison": f"u_blur_vs_u_photo_worst_{ref_name}_{pid}",
                "pooled_region_spearman_descriptive": pooled_rho, "pooled_region_kendall_descriptive": pooled_tau,
                **inf,
            })
    f1_holm = holm_bonferroni([r["p_perm"] for r in f1_rows])
    for r, ph in zip(f1_rows, f1_holm, strict=True):
        r["p_holm"] = ph
        e2_stat_rows.append(r)

    def _src_mean_u(ref_n: str, p_id: str, col: str) -> dict[str, float]:
        out = {}
        for sid in sorted(slot_meta):
            vals = [r[col] for r in e2_region_summary_rows
                    if r["sample_id"] == sid and r["reference"] == ref_n and r["preproc_id"] == p_id and math.isfinite(r[col])]
            if vals:
                out[sid] = float(np.mean(vals))
        return out

    f2_specs = [
        ("u_photo_worst_F_minus_X_P2", _src_mean_u("F", "P2", "u_photo_worst"), _src_mean_u("X", "P2", "u_photo_worst")),
        ("u_photo_worst_P3_minus_P2_X", _src_mean_u("X", "P3", "u_photo_worst"), _src_mean_u("X", "P2", "u_photo_worst")),
        ("u_photo_worst_P3_minus_P2_F", _src_mean_u("F", "P3", "u_photo_worst"), _src_mean_u("F", "P2", "u_photo_worst")),
        ("u_photo_dark_minus_bright_F_P2", _src_mean_u("F", "P2", "u_photo_dark_worst"), _src_mean_u("F", "P2", "u_photo_bright_worst")),
        ("u_photo_10ev_minus_05ev_F_P2", _src_mean_u("F", "P2", "u_photo_10ev_worst"), _src_mean_u("F", "P2", "u_photo_05ev_worst")),
    ]
    f2_rows = []
    for cname, ma, mb in f2_specs:
        common = sorted(set(ma) & set(mb))
        deltas = [ma[s] - mb[s] for s in common]
        inf = paired_source_inference(deltas, bootstrap_resamples=boot_n, seed=boot_seed)
        rho_ab = spearman_corr([ma[s] for s in common], [mb[s] for s in common]) if len(common) >= 3 else float("nan")
        f2_rows.append({
            "family": "F2_stability_X_F_P2_P3_EV", "comparison": cname,
            "pooled_region_spearman_descriptive": rho_ab, "pooled_region_kendall_descriptive": float("nan"),
            **inf,
        })
    f2_holm = holm_bonferroni([r["p_perm"] for r in f2_rows])
    for r, ph in zip(f2_rows, f2_holm, strict=True):
        r["p_holm"] = ph
        e2_stat_rows.append(r)

    # 3d. E4 Source-Level Paired Statistics (Physical vs R4.2, Light-only, Uniform Matched)
    e4_elig_sids = sorted({r["sample_id"] for r in e4_probe_records if r["status"] == "eligible"})
    e4_idx = {(r["sample_id"], r["variant"]): r for r in e4_probe_records if r["status"] == "eligible"}
    e4_stat_rows: list[dict[str, Any]] = []
    e4_pairs = [
        ("phys_rho05_vs_R42", "E4_physical_rho05", "R4.2_baseline_rho10"),
        ("phys_rho00_vs_R42", "E4_physical_rho00", "R4.2_baseline_rho10"),
        ("phys_rho05_vs_light_only", "E4_physical_rho05", "E4_light_only_hi"),
        ("phys_rho05_vs_unif_matched", "E4_physical_rho05", "E4_uniform_matched_rho05"),
        ("phys_rho00_vs_unif_matched", "E4_physical_rho00", "E4_uniform_matched_rho00"),
    ]
    e4_metrics = (
        "lit_shade_gap_reduction_ev", "shadow_edge_attenuation", "material_edge_contrast_retention",
        "local_highpass_corr", "gradient_sign_preservation", "normalized_chromaticity_drift",
        "harris_repeatability_2px", "harris_zncc_match_rate",
        "p2_geo_margin", "p3_geo_margin", "p2_weather_score", "p3_weather_score",
        "dino_x_to_probe", "depth_x_to_probe",
    )
    for m_name in e4_metrics:
        fam_rows = []
        for pname, va, vb in e4_pairs:
            deltas = []
            for sid in e4_elig_sids:
                ra = e4_idx.get((sid, va))
                rb = e4_idx.get((sid, vb))
                if ra is not None and rb is not None:
                    a_val, b_val = ra.get(m_name), rb.get(m_name)
                    if a_val is not None and b_val is not None and math.isfinite(float(a_val)) and math.isfinite(float(b_val)):
                        deltas.append(float(a_val) - float(b_val))
            inf = paired_source_inference(deltas, bootstrap_resamples=boot_n, seed=boot_seed)
            fam_rows.append({"family": f"F3_e4_{m_name}", "metric": m_name, "comparison": pname, **inf})
        ph_list = holm_bonferroni([r["p_perm"] for r in fam_rows])
        for r, ph in zip(fam_rows, ph_list, strict=True):
            r["p_holm"] = ph
            e4_stat_rows.append(r)

    # ------------------------------------------------------------------
    # 4. Write All CSVs & Reproducibility JSON
    # ------------------------------------------------------------------
    _write_csv(out_dir / "e1-per-slot.csv", e1_slot_rows)
    _write_csv(out_dir / "e1-by-condition-group.csv", e1_cond_rows)
    _write_csv(out_dir / "e1-by-class.csv", e1_class_rows)
    _write_csv(out_dir / "e1-by-parent.csv", e1_parent_rows)
    _write_csv(out_dir / "e1-cause-overlaps.csv", e1_overlap_rows)

    _write_csv(out_dir / "e2-per-region-ev.csv", e2_region_ev_rows)
    _write_csv(out_dir / "e2-region-summary.csv", e2_region_summary_rows)
    _write_csv(out_dir / "e2-quadrant-summary.csv", e2_quad_rows)
    _write_csv(out_dir / "e2-source-stats.csv", e2_stat_rows)
    _write_csv(out_dir / "e2-representative-gpu-metrics.csv", e2_rep_rows)

    _write_csv(out_dir / "e3-per-slot.csv", e3_slot_rows)
    _write_csv(out_dir / "e3-quantile-sensitivity.csv", e3_sens_rows)
    _write_csv(out_dir / "e3-shadow-coverage.csv", e3_shadow_cov_rows)

    _write_csv(out_dir / "e4-surfaces.csv", e4_surface_rows)
    _write_csv(out_dir / "e4-per-slot-probes.csv", e4_probe_records)
    _write_csv(out_dir / "e4-paired-stats.csv", e4_stat_rows)

    n_slots = int(tel["n_slots"])
    repro = {
        "experiment_id": r11_cfg["experiment_id"],
        "algorithm_version": R11_0_ALGORITHM_VERSION,
        "mode": mode_label,
        "n_slots_processed": n_slots,
        "n_e4_eligible_slots": len(e4_elig_sids),
        "e4_eligible_slots": e4_elig_sids,
        "slot_meta": slot_meta,
        "worker": shard_workers[0] if len(shard_workers) == 1 else shard_workers,
        "software_versions": tel["software_versions"],
        "invariants_verified": {
            "r42_png_bit_exact_count": f"{tel['r42_verified_count']}/{n_slots}",
            "r42_fp32_proposals_verified": f"{tel['r42_prop_verified_count']}/{n_slots}",
            "e1_reconstructs_K_bit_exact_all": all(r["reconstructs_K_bit_exact"] for r in e1_slot_rows),
            "stage2_u_blur_parity_max_abs_diff": tel["stage2_blur_max_diff"],
            "p2_vs_stage2_prepare_image_max_abs_diff": tel["p2_stage2_tensor_max_diff"],
            "p3_active_crop_skip_max_abs_diff": tel["p3_skip_parity_max_diff"],
            "p0_center_crop_used": False,
        },
        "zero_new_heavy_generative_inferences": {
            "sd15_inpainting": 0,
            "controlnet_depth": 0,
            "grounding_dino": 0,
            "sam2": 0,
            "diffusion_renderer": 0,
            "solo": 0,
        },
        "diagnostic_inferences": {
            "streetclip_p2_forwards": tel["streetclip_p2_forwards"],
            "streetclip_p3_crop_forwards": tel["streetclip_p3_crop_forwards"],
            "streetclip_p3_exact_crop_skips": tel["streetclip_p3_exact_crop_skips"],
            "dinov3_unique_inferences": tel["dinov3_unique_inferences"],
            "depth_unique_inferences": tel["depth_unique_inferences"],
            "gpu_eval_queue_size": tel["gpu_eval_queue_size"],
        },
        "timing_seconds": {
            "streetclip_load": round(float(tel["streetclip_load"]), 3),
            "streetclip_p2_eval": round(float(tel["streetclip_p2_eval"]), 3),
            "streetclip_p3_eval": round(float(tel["streetclip_p3_eval"]), 3),
            "dinov3_depth_eval": round(float(tel["dinov3_depth_eval"]), 3),
            "total_wall_seconds": round(float(tel["total_wall_seconds"]), 3),
            "sum_shard_wall_seconds": round(float(tel.get("sum_shard_wall_seconds", tel["total_wall_seconds"])), 3),
        },
        "vram_bytes": {
            "streetclip_peak_allocated": int(tel["streetclip_peak_allocated"]),
            "streetclip_peak_reserved": int(tel["streetclip_peak_reserved"]),
            "overall_peak_allocated": int(tel["overall_peak_allocated"]),
            "overall_peak_reserved": int(tel["overall_peak_reserved"]),
        },
    }
    atomic_write(out_dir / "reproducibility.json", [json.dumps(repro, indent=2).encode("utf-8") + b"\n"])
    print(f"[r11.0] ALL STAGES COMPLETE in {float(tel['total_wall_seconds']):.1f}s! E4 eligible slots: {len(e4_elig_sids)}/{n_slots} ({e4_elig_sids})", flush=True)


def cmd_merge(args: argparse.Namespace) -> None:
    """Bit-exact deterministic merge of sharded UIT runs (CPU-only, 0 GPU-s)."""
    r11_cfg = load_round11_0_config(args.r11_config)
    samples_all = [json.loads(ln) for ln in args.sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    order = {str(s["sample_id"]): idx for idx, s in enumerate(samples_all)}

    bundles = []
    for sd in args.merge_shards:
        raw_path = sd / "shard_raw.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing shard_raw.json in {sd}")
        bundles.append((sd, json.loads(raw_path.read_text(encoding="utf-8"))))

    seen_sids: list[str] = []
    for _, b in bundles:
        seen_sids.extend(b["sample_ids"])
    if len(seen_sids) != len(set(seen_sids)):
        raise ValueError("Duplicate sample_ids detected across shards!")
    if set(seen_sids) != set(order.keys()):
        missing = sorted(set(order.keys()) - set(seen_sids))
        extra = sorted(set(seen_sids) - set(order.keys()))
        raise ValueError(f"Shard coverage mismatch! missing={missing}, extra={extra}")

    def _concat_sorted(key: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for _, b in bundles:
            rows.extend(b[key])
        rows.sort(key=lambda r: order[str(r["sample_id"])])
        return rows

    merged_slot_meta: dict[str, Any] = {}
    merged_class_agg: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    merged_unknown_agg: dict[str, int] = defaultdict(int)
    merged_semantic_agg: dict[str, int] = defaultdict(int)
    shard_workers: list[dict[str, Any]] = []

    for _, b in bundles:
        merged_slot_meta.update(b["slot_meta"])
        for k, v in b["e1_class_agg"].items():
            for ck, cv in v.items():
                merged_class_agg[k][ck] += int(cv)
        for k, v in b["e1_unknown_agg"].items():
            merged_unknown_agg[k] += int(v)
        for k, v in b["e1_semantic_agg"].items():
            merged_semantic_agg[k] += int(v)
        shard_workers.append(b["telemetry"]["worker"])

    merged_slot_meta = {sid: merged_slot_meta[sid] for sid in sorted(merged_slot_meta, key=lambda s: order[s])}
    tels = [b["telemetry"] for _, b in bundles]
    merged_tel = {
        "worker": shard_workers[0],
        "software_versions": tels[0]["software_versions"],
        "r42_verified_count": sum(int(t["r42_verified_count"]) for t in tels),
        "r42_prop_verified_count": sum(int(t["r42_prop_verified_count"]) for t in tels),
        "n_slots": sum(int(t["n_slots"]) for t in tels),
        "stage2_blur_max_diff": max(float(t["stage2_blur_max_diff"]) for t in tels),
        "p2_stage2_tensor_max_diff": max(float(t["p2_stage2_tensor_max_diff"]) for t in tels),
        "p3_skip_parity_max_diff": max(float(t["p3_skip_parity_max_diff"]) for t in tels),
        "streetclip_p2_forwards": sum(int(t["streetclip_p2_forwards"]) for t in tels),
        "streetclip_p3_crop_forwards": sum(int(t["streetclip_p3_crop_forwards"]) for t in tels),
        "streetclip_p3_exact_crop_skips": sum(int(t["streetclip_p3_exact_crop_skips"]) for t in tels),
        "dinov3_unique_inferences": sum(int(t["dinov3_unique_inferences"]) for t in tels),
        "depth_unique_inferences": sum(int(t["depth_unique_inferences"]) for t in tels),
        "gpu_eval_queue_size": sum(int(t["gpu_eval_queue_size"]) for t in tels),
        "streetclip_load": sum(float(t["streetclip_load"]) for t in tels),
        "streetclip_p2_eval": sum(float(t["streetclip_p2_eval"]) for t in tels),
        "streetclip_p3_eval": sum(float(t["streetclip_p3_eval"]) for t in tels),
        "dinov3_depth_eval": sum(float(t["dinov3_depth_eval"]) for t in tels),
        "total_wall_seconds": max(float(t["total_wall_seconds"]) for t in tels),
        "sum_shard_wall_seconds": sum(float(t["total_wall_seconds"]) for t in tels),
        "streetclip_peak_allocated": max(int(t["streetclip_peak_allocated"]) for t in tels),
        "streetclip_peak_reserved": max(int(t["streetclip_peak_reserved"]) for t in tels),
        "overall_peak_allocated": max(int(t["overall_peak_allocated"]) for t in tels),
        "overall_peak_reserved": max(int(t["overall_peak_reserved"]) for t in tels),
    }

    # Copy per-slot viz folders cleanly into out_dir/viz/
    out_viz = args.out / "viz"
    out_viz.mkdir(parents=True, exist_ok=True)
    for sd, b in bundles:
        for sid in b["sample_ids"]:
            src_v = sd / "viz" / sid
            dst_v = out_viz / sid
            if dst_v.exists():
                shutil.rmtree(dst_v)
            shutil.copytree(src_v, dst_v)

    merged_raw = {
        "slot_meta": merged_slot_meta,
        "e1_slot_rows": _concat_sorted("e1_slot_rows"),
        "e1_parent_rows": _concat_sorted("e1_parent_rows"),
        "e1_overlap_rows": _concat_sorted("e1_overlap_rows"),
        "e1_class_agg": {k: dict(v) for k, v in merged_class_agg.items()},
        "e1_unknown_agg": dict(merged_unknown_agg),
        "e1_semantic_agg": dict(merged_semantic_agg),
        "e2_region_ev_rows": _concat_sorted("e2_region_ev_rows"),
        "e2_region_summary_rows": _concat_sorted("e2_region_summary_rows"),
        "e2_rep_rows": _concat_sorted("e2_rep_rows"),
        "e3_slot_rows": _concat_sorted("e3_slot_rows"),
        "e3_sens_rows": _concat_sorted("e3_sens_rows"),
        "e3_shadow_cov_rows": _concat_sorted("e3_shadow_cov_rows"),
        "e4_surface_rows": _concat_sorted("e4_surface_rows"),
        "e4_probe_records": _concat_sorted("e4_probe_records"),
        "telemetry": merged_tel,
    }
    _aggregate_and_write(
        merged_raw, r11_cfg, args.out,
        mode_label=f"full_40_slots_merged_{len(bundles)}_shards",
        shard_workers=shard_workers,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.0 Soft Keep Feasibility Audit")
    p.add_argument("--config", type=Path)
    p.add_argument("--r11-config", type=Path, required=True)
    p.add_argument("--r7-config", type=Path)
    p.add_argument("--r81-config", type=Path)
    p.add_argument("--r91-config", type=Path)
    p.add_argument("--r101-config", type=Path)
    p.add_argument("--stage0", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--shared-manifest", type=Path)
    p.add_argument("--shared-sha256", type=str)
    p.add_argument("--model-lock", type=Path)
    p.add_argument("--model-index", type=Path)
    p.add_argument("--metric-index", type=Path)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--r42-parity-csv", type=Path)
    p.add_argument("--r42-a-dir", type=Path)
    p.add_argument("--r42-b-dir", type=Path)
    p.add_argument("--r42-c-dir", type=Path)
    p.add_argument("--r42-d-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-total", type=int, default=1)
    p.add_argument("--merge-shards", type=Path, nargs="*", default=None)
    args = p.parse_args(argv)
    if args.merge_shards:
        cmd_merge(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
