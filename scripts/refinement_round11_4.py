"""Experimental Phase 5 Round 11.4 Runner & Finalizer:
End-to-End Generation Validation of Hybrid Segmentation (S4_cons),
Geographic XAI Stability (8 vs 32 controls), and Post-XAI Guard (G3)
under frozen Stage 3 R4.2.

Subcommands:
  - run_gpu  : Runs on UIT MIG 18GB (4-slot smoke, 3-way shard cache-only, or full 40 slots).
  - finalize : Local CPU statistical aggregation (paired contrasts, 2x2 factorial interaction,
               eligible subsets, Light-only summary, and 4 separate safety audits).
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

from geocera.artifacts import file_checksum
from geocera.config import load_config, resolved_diffusion
from geocera.evidence.regions import EDITABLE, ROADS, SKY, scoring_regions
from geocera.evidence.scoring import blurred_reference
from geocera.generation.color import linear, reference
from geocera.generation.composite import light_aware_composite
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.generation.strength import strength_maps
from geocera.metrics.image import Models as CoreImageMetricModels, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.diffusion import (
    differential_schedule_steps,
    load_inpainting,
    prepare_differential_inputs,
    propose,
)
from geocera.models.embedding import unit_vectors
from geocera.models.preprocess import prepare_image
from geocera.models.shared_runtime import LockedModels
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
from geocera.experimental.round11_4 import (
    R11_4_ALGORITHM_VERSION,
    R11_4_VARIANTS,
    compute_factorial_interaction,
    compute_light_only_diagnostics,
    compute_permission_transition_zones,
    compute_physical_weather_and_preservation,
    compute_zone_change_stats,
    load_round11_4_config,
    r42_proposal_identity_key,
    verify_output_hard_invariants,
    verify_post_xai_guard_invariants,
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
# Helpers: VAE-only Control, Noise SHA-256, StreetCLIP P2 & P3 Eval, Viz Maps
# ---------------------------------------------------------------------------


def _vae_only_proposal(pipe: Any, base_rgb: np.ndarray, seed: int) -> np.ndarray:
    """Pure VAE encode->decode control using exact core R4.2 padding & noise seed (0 UNet steps)."""
    import torch

    h, w = base_rgb.shape[:2]
    pad = ((0, -h % 8), (0, -w % 8), (0, 0))
    rgb_pad = np.pad(base_rgb, pad, mode="reflect")
    generator = torch.Generator("cuda").manual_seed(int(seed))
    with torch.inference_mode():
        pixels = torch.from_numpy(np.ascontiguousarray(rgb_pad)).to("cuda", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
        lat = pipe.vae.encode(pixels).latent_dist.sample(generator)
        dec = pipe.vae.decode(lat.float(), return_dict=False)[0]
        out = (dec[0].permute(1, 2, 0) / 2.0 + 0.5).clamp(0.0, 1.0).cpu().numpy()
    return out[:h, :w].astype(np.float32)


def _deterministic_noise_sha256(seed: int, h: int, w: int) -> str:
    """Exact SHA-256 of the initial SD1.5 Gaussian noise tensor (matching core propose() shape)."""
    import torch

    ph, pw = h + (-h % 8), w + (-w % 8)
    g = torch.Generator("cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(seed))
    noise = torch.randn((1, 4, ph // 8, pw // 8), device=g.device, dtype=torch.float32, generator=g)
    return hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()


class P2P3StreetCLIPEvaluator:
    """Frozen StreetCLIP evaluator supporting BOTH P2 (prepare_image letterbox, primary)
    and P3 (aspect-preserving multi-crop unit-norm mean, sensitivity) — NEVER P0 center crop!
    """

    def __init__(
        self,
        scorer: BatchedP2StreetCLIP,
        eval_cfg: dict[str, Any],
    ) -> None:
        self.scorer = scorer
        self.torch = scorer.torch
        self.model = scorer.model
        self.device = scorer.device
        self.spec = scorer.spec
        self.country_text = scorer.text_feats  # [C, D], unit-norm
        self.prompt_vecs: dict[str, np.ndarray] = {}
        self._encode_all_weather_prompts(eval_cfg)

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.scorer.processor.tokenizer
        inputs = tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            tf = self.model.get_text_features(**inputs).float()
            tf = tf / tf.norm(dim=-1, keepdim=True)
        return tf.cpu().numpy().astype(np.float32)

    def _encode_all_weather_prompts(self, eval_cfg: dict[str, Any]) -> None:
        pa = eval_cfg["prompts_A"]
        pb = eval_cfg["prompts_B"]
        pc = eval_cfg["prompts_C"]
        pd = eval_cfg["prompts_D"]
        groups: dict[str, list[str]] = {
            "A_overcast": list(pa["overcast_natural"]),
            "A_sunny": list(pa["sunny_clear"]),
            "A_artificial": list(pa["artificial_overcast"]),
            "B_rainy": list(pb["rainy_weather"]),
            "B_clear": list(pb["clear_dry"]),
            "B_wet_road": list(pb["wet_road"]),
            "B_dry_road": list(pb["dry_road"]),
            "B_nat_rain": list(pb["natural_rainy_photo"]),
            "B_art_rain": list(pb["artificial_rainy_photo"]),
            "C_twilight": list(pc["twilight_natural"]),
            "C_day": list(pc["daytime_midday"]),
            "C_art_orange": list(pc["artificial_orange"]),
            "D_night": [p[0] for p in pd["night_vs_day"]],
            "D_day": [p[1] for p in pd["night_vs_day"]],
            "D_night_real": [p[0] for p in pd["night_vs_darkened_day"]],
            "D_dark_day": [p[1] for p in pd["night_vs_darkened_day"]],
            "D_nat_night": [p[0] for p in pd["natural_vs_artificial_night"]],
            "D_art_night": [p[1] for p in pd["natural_vs_artificial_night"]],
        }
        for k, texts in groups.items():
            self.prompt_vecs[k] = self._encode_texts(texts)

    def embed_p2(self, rgb: np.ndarray) -> np.ndarray:
        arr = prepare_image(rgb, self.spec)[None, ...]
        with self.torch.inference_mode():
            t = self.torch.from_numpy(arr).to(self.device)
            feat = self.model.get_image_features(pixel_values=t).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].cpu().numpy().astype(np.float32)

    def embed_p3(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        boxes = p3_multicrop_boxes(h, w)
        tensors = []
        for x0, y0, x1, y1 in boxes:
            crop = rgb[y0:y1, x0:x1]
            tensors.append(prepare_image(crop, self.spec))
        batch = np.stack(tensors, axis=0)
        with self.torch.inference_mode():
            t = self.torch.from_numpy(batch).to(self.device)
            feats = self.model.get_image_features(pixel_values=t).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            e_mean = feats.mean(dim=0)
            e_mean = e_mean / e_mean.norm(dim=-1, keepdim=True)
        return e_mean.cpu().numpy().astype(np.float32)

    def _score_embed(self, emb: np.ndarray, class_id: int, confuser_id: int, cond: str, prefix: str) -> dict[str, float]:
        c_cos = emb @ self.country_text.T
        t_cos = float(c_cos[class_id])
        cf_cos = float(c_cos[confuser_id])
        rank = int(np.count_nonzero(c_cos > t_cos)) + 1
        top1 = int(np.argmax(c_cos)) == class_id

        def _gmean(key: str) -> float:
            return float((emb @ self.prompt_vecs[key].T).mean())

        out: dict[str, float] = {
            f"{prefix}_target_cos": t_cos,
            f"{prefix}_confuser_cos": cf_cos,
            f"{prefix}_margin": t_cos - cf_cos,
            f"{prefix}_target_rank": float(rank),
            f"{prefix}_top1_correct": 1.0 if top1 else 0.0,
            f"{prefix}_A_overcast_vs_sunny": _gmean("A_overcast") - _gmean("A_sunny"),
            f"{prefix}_A_nat_vs_art": _gmean("A_overcast") - _gmean("A_artificial"),
            f"{prefix}_B_rainy_vs_clear": _gmean("B_rainy") - _gmean("B_clear"),
            f"{prefix}_B_nat_vs_art_rain": _gmean("B_nat_rain") - _gmean("B_art_rain"),
            f"{prefix}_C_twilight_vs_day": _gmean("C_twilight") - _gmean("C_day"),
            f"{prefix}_C_nat_vs_art_orange": _gmean("C_twilight") - _gmean("C_art_orange"),
            f"{prefix}_D_night_vs_day": _gmean("D_night") - _gmean("D_day"),
            f"{prefix}_D_night_vs_darkday": _gmean("D_night_real") - _gmean("D_dark_day"),
            f"{prefix}_D_nat_vs_art_night": _gmean("D_nat_night") - _gmean("D_art_night"),
        }
        return out

    def evaluate_image(
        self,
        rgb: np.ndarray,
        class_id: int,
        confuser_id: int,
        cond: str,
        road_bbox: tuple[int, int, int, int] | None = None,
    ) -> dict[str, float]:
        e_p2 = self.embed_p2(rgb)
        e_p3 = self.embed_p3(rgb)
        res = {
            **self._score_embed(e_p2, class_id, confuser_id, cond, "P2"),
            **self._score_embed(e_p3, class_id, confuser_id, cond, "P3"),
        }
        if road_bbox is not None:
            x0, y0, x1, y1 = road_bbox
            roi = rgb[y0:y1, x0:x1]
            e_r2 = self.embed_p2(roi)
            e_r3 = self.embed_p3(roi)
            res["P2_B_wet_vs_dry_road_roi"] = float((e_r2 @ self.prompt_vecs["B_wet_road"].T).mean() - (e_r2 @ self.prompt_vecs["B_dry_road"].T).mean())
            res["P3_B_wet_vs_dry_road_roi"] = float((e_r3 @ self.prompt_vecs["B_wet_road"].T).mean() - (e_r3 @ self.prompt_vecs["B_dry_road"].T).mean())
        else:
            res["P2_B_wet_vs_dry_road_roi"] = float("nan")
            res["P3_B_wet_vs_dry_road_roi"] = float("nan")
        return res


def _render_newly_editable_map(rgb_x: np.ndarray, zones: dict[str, np.ndarray], u_guard: np.ndarray) -> np.ndarray:
    """Color-coded permission transition map: Cyan=M_new_L, BrightGreen=M_new_R, Red=M_removed,
    Orange=L->R, Purple=R->L, DimBlue=M_common, Dark=Keep.
    """
    base = (rgb_x.astype(np.float32) * 0.42).astype(np.float32)
    base[zones["M_common"]] = 0.65 * base[zones["M_common"]] + 0.35 * np.array([50, 95, 165], dtype=np.float32)
    base[zones["M_new_L"]] = 0.25 * base[zones["M_new_L"]] + 0.75 * np.array([0, 225, 245], dtype=np.float32)
    base[zones["M_new_R"]] = 0.20 * base[zones["M_new_R"]] + 0.80 * np.array([40, 245, 95], dtype=np.float32)
    base[zones["M_removed"]] = 0.20 * base[zones["M_removed"]] + 0.80 * np.array([245, 50, 75], dtype=np.float32)
    base[zones["M_L_to_R"]] = 0.25 * base[zones["M_L_to_R"]] + 0.75 * np.array([255, 170, 0], dtype=np.float32)
    base[zones["M_R_to_L"]] = 0.25 * base[zones["M_R_to_L"]] + 0.75 * np.array([195, 80, 255], dtype=np.float32)
    base[u_guard] = 0.30 * rgb_x[u_guard].astype(np.float32) + 0.70 * np.array([130, 55, 115], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _render_scalar_heatmap(val: np.ndarray, vmax: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Uniform inferno-like heatmap on [0, vmax] for strength, |ΔRGB|, and |ΔEV| maps."""
    norm = np.clip(val.astype(np.float32) / max(float(vmax), 1e-6), 0.0, 1.0)
    # Piecewise perceptual ramp: black -> indigo -> magenta-red -> amber -> bright yellow
    r = np.clip(np.interp(norm, [0.0, 0.25, 0.55, 0.85, 1.0], [10, 88, 208, 250, 252]), 0, 255)
    g = np.clip(np.interp(norm, [0.0, 0.25, 0.55, 0.85, 1.0], [12, 24, 62, 168, 250]), 0, 255)
    b = np.clip(np.interp(norm, [0.0, 0.25, 0.55, 0.85, 1.0], [22, 128, 108, 24, 164]), 0, 255)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    if mask is not None:
        img[~mask] = np.array([16, 20, 28], dtype=np.uint8)
    return img


# ---------------------------------------------------------------------------
# Subcommand 1: RUN_GPU (Stage 1 -> Stage 2 -> Stage 3 -> Stage 4)
# ---------------------------------------------------------------------------


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    t_wall0 = time.perf_counter()
    # Strict IEEE FP32 determinism for Stage 1 OneFormer & Stage 2 StreetCLIP (matching Round 11.3.1!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    r42_cfg_obj = load_config(args.r42_config)
    r42_science = r42_cfg_obj.scientific
    r_cfg = load_round11_4_config(args.r11_4_config)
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
        smoke_ids = set(r_cfg["smoke_slots"])
        samples = [s for s in samples_all if s["sample_id"] in smoke_ids]
        print(f"[round11.4] SMOKE MODE on 4 slots (A/B/C/D): {sorted(smoke_ids)}", flush=True)
    elif args.slot_shard:
        sh_i, sh_n = [int(x) for x in str(args.slot_shard).split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
        print(f"[round11.4] SHARD {sh_i}/{sh_n} ({len(samples)} slots, cache_only={args.cache_only}): {[s['sample_id'] for s in samples]}", flush=True)
    else:
        samples = samples_all
        print(f"[round11.4] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load R4.2 published parity hashes & Round 11.3.1 X0/X2 seed 0 permission hashes!
    r42_par_by_sid = {r["sample_id"]: r for r in _read_csv(args.r42_parity_csv)}
    r11_3_1_seed0_hash: dict[tuple[str, str], str] = {}
    if args.r11_3_1_per_seed_csv.is_file():
        for r in _read_csv(args.r11_3_1_per_seed_csv):
            if int(r["replicate_seed"]) == 0:
                r11_3_1_seed0_hash[(r["sample_id"], r["variant"])] = str(r["caps_sha256"])

    # Load historical 4 audit point sets (for Section 7 safety audit on actual generated images!)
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
    viz_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    s2_cache = cache_dir / "stage2_cosines"
    prop_cache = cache_dir / "proposals"
    png_cache = cache_dir / "outputs"
    for d in (cache_dir, s2_cache, prop_cache, png_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Preload RGB + locked Stage 1-2 sources + Depth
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
        _, _, dino_arrs = blob_for(data.shared_root, data.stages["embed-train"][src_id])
        depth_raw = data.depth(src_id)

        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "srow": srow, "src_id": src_id, "cond": str(srow["executed_condition"]),
            "gain": float(srow["gain"]), "noise_seed": int(srow["noise_seed"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "class_id": int(score_meta["class_id"]),
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "ui_u0": ui_u0, "prot_union_h0": prot_union, "prot_seg_h0": prot_seg,
            "s1_rows": s1_rows, "s1_masks": s1_masks,
            "s2_rows_h0": s2_rows, "s2_masks_h0": s2_masks,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
            "dino_src_cls": unit_vectors(dino_arrs["cls"]),
            "depth_raw": depth_raw,
        }

    compute_log: list[dict[str, Any]] = []

    # ======================================================================
    # STAGE 1 — OneFormer Swin-L ADE20K (640x1484 ONLY, NO Mask2Former!)
    # ======================================================================
    tmap_ade = r_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r_cfg["dense_models"]["OF_ADE"]
    of_stat = _run_dense_prep_all_slots(
        of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]),
        tmap_ade, samples, rgb_by_sid, cache_dir, eps,
    )
    compute_log.append(of_stat)

    # ======================================================================
    # STAGE 2 — StreetCLIP P2 (V0/V1 on Orig S1 + V2/V3 on S4_cons, rep=0!)
    # ======================================================================
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_s2_0 = time.perf_counter()
    s2_cfg = r_cfg["stage2_xai"]
    crn_stream = str(s2_cfg["crn_seed_stream"])
    rep_seed = int(s2_cfg["replicate_seed"])
    fusion_cfg = r_cfg["dense_fusion"]
    g3_cfg = r_cfg["post_xai_guard_g3"]

    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=int(s2_cfg["batch_size"]))

    # Per-slot prepared variant states (regions, masks, caps, guard, strength, owners)
    slot_states: dict[str, dict[str, Any]] = {}
    tot_s2_new_fwds = 0
    tot_s2_cache_hits = 0

    for srow in samples:
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x = b["rgb_x"]
        cond, src_id = b["cond"], b["src_id"]
        ui_info = build_ui_guard(b["ui_u0"], r_cfg["e0_ui_guard"])
        u0, u_guard = ui_info["u0"], ui_info["u_guard"]
        non_ui_u0 = ~u0
        non_ui_guard = ~u_guard
        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")

        # Original Stage 1 regions (for V0_original, V0, V1)
        s2_r_orig, s2_m_orig = scoring_regions(b["s1_rows"], b["s1_masks"], b["prot_union_h0"], ev_cfg)
        blurred_u0 = blurred_reference(rgb_x, ev_cfg, u0)

        # S4_cons regions (for V2, V3, V4)
        h1_st = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r_cfg["h1_compound_correction"])
        fused_s4 = fuse_stage1_with_dense_decoupled(
            "S4", h1_st["rows"], h1_st["masks"], b["prot_seg_h0"], u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )
        s2_r_s4, s2_m_s4, prot_u_s4 = fused_s4["s2_rows"], fused_s4["s2_masks"], fused_s4["protected_union"]
        blurred_ug = blurred_reference(rgb_x, ev_cfg, u_guard)

        # Sample nested 32-control offsets for Original S1 (using u0) and S4_cons (using u_guard)
        # Note: blurred_u0 vs blurred_ug differ only if u_extra != empty; key cache by (blur_tag, mask_sha, dx, dy)!
        offs_orig: dict[int, dict[str, Any]] = {}
        offs_s4: dict[int, dict[str, Any]] = {}
        mask_by_sha: dict[str, np.ndarray] = {}
        uniq_regs: set[tuple[str, str]] = set()
        uniq_ctrls: set[tuple[str, str, int, int]] = set()

        for ridx, (r2, m2) in enumerate(zip(s2_r_orig, s2_m_orig, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            mask_by_sha[m_sha] = m2
            uniq_regs.add(("u0", m_sha))
            oi = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u0)
            offs_orig[ridx] = oi
            for dx, dy in oi["offsets"]:
                uniq_ctrls.add(("u0", m_sha, int(dx), int(dy)))

        for ridx, (r2, m2) in enumerate(zip(s2_r_s4, s2_m_s4, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            mask_by_sha[m_sha] = m2
            uniq_regs.add(("ug", m_sha))
            oi = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u_guard)
            offs_s4[ridx] = oi
            for dx, dy in oi["offsets"]:
                uniq_ctrls.add(("ug", m_sha, int(dx), int(dy)))

        # Check resumable atomic Stage 2 cosine cache!
        sig = json.dumps({"r": sorted(uniq_regs), "c": sorted(uniq_ctrls)}, separators=(",", ":")).encode("utf-8")
        m_hash = hashlib.sha256(sig).hexdigest()
        cpath = s2_cache / f"{sid}.npz"
        reg_cos: dict[tuple[str, str], np.ndarray] = {}
        ctrl_cos: dict[tuple[str, str, int, int], np.ndarray] = {}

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
                    tot_s2_cache_hits += len(rks) + len(cks)

        if not hit:
            for btag, blur_ref in [("u0", blurred_u0), ("ug", blurred_ug)]:
                tasks = []
                for bt, sha in sorted(uniq_regs):
                    if bt == btag:
                        tasks.append((("R", bt, sha), mask_by_sha[sha], None))
                for bt, sha, dx, dy in sorted(uniq_ctrls):
                    if bt == btag:
                        tasks.append((("C", bt, sha, dx, dy), mask_by_sha[sha], (dx, dy)))
                if tasks:
                    sc = _score_pending_tasks_streamed(scorer, rgb_x, blur_ref, tasks, chunk_size=512)
                    tot_s2_new_fwds += len(tasks)
                    for k, vec in sc.items():
                        if k[0] == "R":
                            reg_cos[(k[1], k[2])] = vec
                        else:
                            ctrl_cos[(k[1], k[2], k[3], k[4])] = vec
            rks = sorted(reg_cos.keys())
            cks = sorted(ctrl_cos.keys())
            tmp = cpath.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp,
                sig=np.array(m_hash),
                rkeys=np.frombuffer(json.dumps(rks).encode("utf-8"), dtype=np.uint8),
                ckeys=np.frombuffer(json.dumps(cks).encode("utf-8"), dtype=np.uint8),
                rcos=np.stack([reg_cos[k] for k in rks], axis=0) if rks else np.empty((0, len(country_labels)), dtype=np.float32),
                ccos=np.stack([ctrl_cos[k] for k in cks], axis=0) if cks else np.empty((0, len(country_labels)), dtype=np.float32),
            )
            os.replace(tmp, cpath)

        # Unpack per-blur dicts for derive_s4_cons_for_prefix
        rc_u0 = {sha: v for (bt, sha), v in reg_cos.items() if bt == "u0"}
        cc_u0 = {(sha, dx, dy): v for (bt, sha, dx, dy), v in ctrl_cos.items() if bt == "u0"}
        rc_ug = {sha: v for (bt, sha), v in reg_cos.items() if bt == "ug"}
        cc_ug = {(sha, dx, dy): v for (bt, sha, dx, dy), v in ctrl_cos.items() if bt == "ug"}
        base_cos = b["cached_cosines_h0"][0]

        # Build ALL 6 variant permission maps + region rows + masks + G3 guard!
        # V0_original: exact historical core R4.2 cache!
        caps_v0_orig = permissions(b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], "B3", cond)

        # V0 (Orig S1, 8 ctrl CRN rep0) & V1 (Orig S1, 32 ctrl CRN rep0)
        res_v0 = derive_s4_cons_for_prefix(base_cos, rc_u0, cc_u0, offs_orig, s2_r_orig, s2_m_orig, b["prot_union_h0"], cond, b["class_id"], b["confuser"], ev_cfg, 8)
        res_v1 = derive_s4_cons_for_prefix(base_cos, rc_u0, cc_u0, offs_orig, s2_r_orig, s2_m_orig, b["prot_union_h0"], cond, b["class_id"], b["confuser"], ev_cfg, 32)
        caps_v0 = permissions(res_v0["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], "B3", cond)
        caps_v1 = permissions(res_v1["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], "B3", cond)

        # V2 (S4_cons, 8 ctrl CRN rep0) & V3 (S4_cons, 32 ctrl CRN rep0)
        res_v2 = derive_s4_cons_for_prefix(base_cos, rc_ug, cc_ug, offs_s4, s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, 8)
        res_v3 = derive_s4_cons_for_prefix(base_cos, rc_ug, cc_ug, offs_s4, s2_r_s4, s2_m_s4, prot_u_s4, cond, b["class_id"], b["confuser"], ev_cfg, 32)
        caps_v2 = res_v2["caps_b3_cons"]
        caps_v3 = res_v3["caps_b3_cons"]

        # V4 = V3 + Post-XAI Guard G3 (OF-only, 0 extra StreetCLIP forwards, identical evidence to V3!)
        rs_of_only = build_road_sidewalk_union(h1_st["rows"], h1_st["masks"], of_agg, non_ui_guard, m2f_agg=None)
        g3_info = build_road_paint_nav_guard(rgb_x, rs_of_only, g3_cfg)
        caps_v4 = apply_post_xai_guard(caps_v3, g3_info["combined_guard"])
        g3_inv = verify_post_xai_guard_invariants(caps_v3, caps_v4, g3_info["combined_guard"])
        assert g3_inv["exact_post_xai_formula"] and g3_inv["k_superset_holds"], f"V4 Post-XAI invariant failed on {sid}!"

        # Verify V2/V3 permission map SHA parity with Round 11.3.1 Exp A X0_s0 / X2_s0!
        v2_r1131_match = (r11_3_1_seed0_hash.get((sid, "X0")) == permission_map_sha256(caps_v2)) if (sid, "X0") in r11_3_1_seed0_hash else None
        v3_r1131_match = (r11_3_1_seed0_hash.get((sid, "X2")) == permission_map_sha256(caps_v3)) if (sid, "X2") in r11_3_1_seed0_hash else None

        # Check whether core routing feasibility (`source_routes`) would change on each variant!
        brightness = float(np.median(rgb_x.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000.0
        var_specs = {
            "V0_original": (caps_v0_orig, b["s2_rows_h0"], b["s2_masks_h0"], b["prot_union_h0"], None),
            "V0":          (caps_v0,      res_v0["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], offs_orig),
            "V1":          (caps_v1,      res_v1["scored_rows_raw"], s2_m_orig, b["prot_union_h0"], offs_orig),
            "V2":          (caps_v2,      res_v2["scored_rows_cons"], s2_m_s4, prot_u_s4, offs_s4),
            "V3":          (caps_v3,      res_v3["scored_rows_cons"], s2_m_s4, prot_u_s4, offs_s4),
            "V4":          (caps_v4,      res_v3["scored_rows_cons"], s2_m_s4, prot_u_s4 | g3_info["combined_guard"], offs_s4),
        }
        base_t = reference(rgb_x, b["gain"], u0)

        var_prepared: dict[str, dict[str, Any]] = {}
        for vk, (vcaps, vrows, vmasks, vprot, voffs) in var_specs.items():
            # Ensure detector_score present for core light_owners()
            s1_scores = {r["region_id"]: float(r.get("detector_score", 0.5)) for r in (b["s1_rows"] if vk in ("V0_original", "V0", "V1") else fused_s4["rows"])}
            vrows_with_det = [
                {**r, "detector_score": float(r.get("detector_score", s1_scores.get(r["parent_region_id"], 0.5)))}
                for r in vrows
            ]
            v_owners = light_owners(vrows_with_det, vmasks, vcaps, "B3", cond)
            s_raw, s_smooth, s_ceil = strength_maps(vcaps, vrows_with_det, vmasks, "B3", cond, r42_science["generation"])
            pkey, shash, pdeps = r42_proposal_identity_key(
                r42_science, method="B3", condition=cond, gain=b["gain"], noise_seed=b["noise_seed"],
                depth_sha256=str(b["srow"]["depth_sha256"]), base_rgb=base_t,
                smoothed_strength=s_smooth, model_lock_hash=data.model_hash,
            )
            _, feas = source_routes(vrows_with_det, vmasks, vprot, brightness, r42_science, "B3")
            # Control count stats
            if voffs is not None:
                lim = 8 if vk in ("V0", "V2") else 32
                c_cnts = [min(lim, voffs[i]["n_valid_controls"]) for i in voffs]
                mean_ctrl = float(np.mean(c_cnts)) if c_cnts else 0.0
                n_insuff = sum(1 for c in c_cnts if c < int(ev_cfg["controls_min"]))
            else:
                mean_ctrl, n_insuff = 8.0, 0
            var_prepared[vk] = {
                "caps": vcaps, "rows": vrows_with_det, "masks": vmasks, "owners": v_owners,
                "s_raw": s_raw, "s_smooth": s_smooth, "s_ceil": s_ceil,
                "proposal_key": pkey, "strength_hash": shash, "proposal_deps": pdeps,
                "core_feasible": sorted(feas), "core_cond_still_feasible": cond in feas,
                "mean_valid_controls": mean_ctrl, "n_insuff_controls": n_insuff,
            }

        # Source-defined sky & road masks (from locked Stage 1 + OneFormer for stable ROI evaluation)
        sky_s1 = np.zeros(rgb_x.shape[:2], dtype=bool)
        road_s1 = np.zeros(rgb_x.shape[:2], dtype=bool)
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            lbl = str(rr["semantic_label"])
            if lbl in SKY:
                sky_s1 |= mm
            elif lbl in ROADS:
                road_s1 |= mm

        slot_states[sid] = {
            "u0": u0, "u_guard": u_guard, "non_ui_u0": non_ui_u0, "non_ui_guard": non_ui_guard,
            "base_t": base_t, "of_agg": of_agg, "rs_of_only": rs_of_only, "g3_info": g3_info,
            "g3_inv": g3_inv, "v2_r1131_match": v2_r1131_match, "v3_r1131_match": v3_r1131_match,
            "sky_s1": sky_s1, "road_s1": road_s1, "variants": var_prepared,
        }

    s2_wall = time.perf_counter() - t_s2_0
    s2_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage2_StreetCLIP_P2_CRN",
        "new_forwards": tot_s2_new_fwds, "cache_hits": tot_s2_cache_hits,
        "wall_s": round(s2_wall, 3), "peak_vram_gb": round(s2_vram, 3),
    })
    print(f"[round11.4 Stage 2] Done {len(samples)} slots in {s2_wall:.1f}s | new_fwds={tot_s2_new_fwds:,} hits={tot_s2_cache_hits:,}", flush=True)

    # Free StreetCLIP VRAM before loading SD1.5 + ControlNet!
    del scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ======================================================================
    # STAGE 3 — Frozen Core R4.2 Differential Diffusion + Light-aware Composite
    # ======================================================================
    # Match core runner.py exact CUDA flags for 100% bit-exact V0_original parity!
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_s3_0 = time.perf_counter()
    pipe = None
    n_diff_new = 0
    n_diff_hit = 0
    n_vae_new = 0
    t_diff_infer = 0.0
    t_comp_cpu = 0.0

    def _ensure_pipe() -> Any:
        nonlocal pipe
        if pipe is None:
            models = LockedModels(r42_cfg_obj, args.model_index, args.model_lock, ["inpainting", "controlnet"])
            pipe = load_inpainting(models.assets.paths, r42_science["diffusion"]["scheduler"])
        return pipe

    for s_idx, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        st = slot_states[sid]
        cond, rgb_x, base_t, u0 = b["cond"], b["rgb_x"], st["base_t"], st["u0"]
        h, w = rgb_x.shape[:2]
        depth_raw = b["depth_raw"]
        noise_sha = _deterministic_noise_sha256(b["noise_seed"], h, w)
        st["noise_sha256"] = noise_sha

        # 3a. VAE-only diagnostic proposal (1 per slot, cached!)
        vae_path = prop_cache / f"vae_only_{sid}_{b['noise_seed']}.npz"
        if vae_path.is_file():
            with np.load(vae_path, allow_pickle=False) as zp:
                vae_prop = zp["image"].astype(np.float32)
        else:
            p_inst = _ensure_pipe()
            vae_prop = _vae_only_proposal(p_inst, base_t, b["noise_seed"])
            tmp_v = vae_path.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(tmp_v, image=vae_prop)
            os.replace(tmp_v, vae_path)
            n_vae_new += 1
        st["vae_prop"] = vae_prop

        # 3b. Run/Reuse Differential Diffusion proposals + Light-aware Compositing for V0_original, V0..V4!
        diff_cfg = resolved_diffusion(r42_science, cond)
        cond_cfg = diff_cfg["conditions"][cond]
        norm_depth = None

        for vk in R11_4_VARIANTS:
            vp = st["variants"][vk]
            pkey = vp["proposal_key"]
            p_path = prop_cache / f"{pkey}.npz"
            s_smooth = vp["s_smooth"]
            pix_active, _, pix_thresh = differential_schedule_steps(s_smooth, diff_cfg["steps"])
            inpaint_px = int(np.count_nonzero(vp["caps"] == INPAINT))
            mean_steps = (
                sum(int(np.count_nonzero(s_smooth >= th - 1e-6)) for th in pix_thresh) / float(inpaint_px)
                if inpaint_px else 0.0
            )
            vp["pixel_max_active_steps"] = int(pix_active)
            vp["inpaint_mean_steps"] = float(mean_steps)

            if p_path.is_file():
                with np.load(p_path, allow_pickle=False) as zp:
                    proposal = zp["image"].astype(np.float32)
                    obs = json.loads(zp["observed"].tobytes().decode("utf-8"))
                n_diff_hit += 1
                vp["proposal_cache_hit"] = True
            else:
                t_d0 = time.perf_counter()
                if float(s_smooth.max()) <= 1e-5:
                    proposal = (base_t.astype(np.float32) / np.float32(255.0))
                    obs = {"active_steps": 0, "differential": True, "s_top": 0.0}
                else:
                    p_inst = _ensure_pipe()
                    if norm_depth is None:
                        norm_depth, _, _ = normalize_depth(depth_raw, r42_science["metrics"]["depth_percentiles"])
                    inputs, padded_s = prepare_differential_inputs(base_t, s_smooth, np.repeat(norm_depth[..., None], 3, axis=2))
                    raw_p, obs = propose(p_inst, inputs, diff_cfg, cond_cfg, b["noise_seed"], padded_strength=padded_s)
                    proposal = raw_p[:h, :w].astype(np.float32)
                t_diff_infer += time.perf_counter() - t_d0
                tmp_p = p_path.with_suffix(f".tmp.{os.getpid()}.npz")
                np.savez_compressed(
                    tmp_p,
                    image=proposal,
                    observed=np.frombuffer(json.dumps(obs).encode("utf-8"), dtype=np.uint8),
                )
                os.replace(tmp_p, p_path)
                n_diff_new += 1
                vp["proposal_cache_hit"] = False

            vp["observed"] = obs
            vp["latent_active_steps"] = int(obs.get("active_steps", 0))
            vp["proposal_sha256"] = hashlib.sha256(proposal.tobytes()).hexdigest()

            # Core R4.2 Light-aware Compositing + Lossless PNG round-trip + Hard Invariants!
            t_c0 = time.perf_counter()
            if vp["latent_active_steps"] == 0:
                out_rgb = base_t.copy()
                ratios = np.ones((h, w), dtype=np.float32)
                vae_comp = base_t.copy()
                vae_ratios = np.ones((h, w), dtype=np.float32)
            else:
                out_rgb, ratios = light_aware_composite(
                    base_t, proposal, vp["caps"], vp["owners"], r42_science,
                    regions=vp["rows"], masks=vp["masks"],
                    grid_feather_radius=r42_science["generation"]["grid_feather_px"],
                )
                # Also compute VAE-only composite on the exact same mask (for Section 6D Light-only isolation!)
                vae_comp, vae_ratios = light_aware_composite(
                    base_t, vae_prop, vp["caps"], vp["owners"], r42_science,
                    regions=vp["rows"], masks=vp["masks"],
                    grid_feather_radius=r42_science["generation"]["grid_feather_px"],
                )
            t_comp_cpu += time.perf_counter() - t_c0

            # Lossless PNG round-trip verification
            out_png_path = png_cache / f"{sid}_{vk}.png"
            tmp_png = out_png_path.with_suffix(f".tmp.{os.getpid()}.png")
            tmp_png.write_bytes(png_bytes(out_rgb))
            os.replace(tmp_png, out_png_path)
            decoded = read_png(out_png_path, (h, w))
            assert np.array_equal(decoded, out_rgb), f"Lossless PNG round-trip failed on {sid} {vk}!"
            inv = verify_output_hard_invariants(decoded, base_t, rgb_x, vp["caps"], u0)
            assert inv["invariants_pass"], f"Hard invariants failed on {sid} {vk}: {inv}"

            vp["decoded"] = decoded
            vp["output_pixel_hash"] = pixel_hash(decoded)
            vp["ratios"] = ratios
            vp["vae_comp"] = vae_comp
            vp["vae_ratios"] = vae_ratios
            vp["invariants"] = inv

        # Verify V0_original parity against official published core R4.2 parity-per-slot.csv!
        ref_r42 = r42_par_by_sid.get(sid)
        if ref_r42:
            pub_h = str(ref_r42["published_pixel_hash"])
            cur_h = st["variants"]["V0_original"]["output_pixel_hash"]
            st["v0_orig_r42_bit_exact"] = (cur_h == pub_h)
            st["v0_orig_r42_published_hash"] = pub_h
        else:
            st["v0_orig_r42_bit_exact"] = None
            st["v0_orig_r42_published_hash"] = ""

        if (s_idx + 1) % 2 == 0 or (s_idx + 1) == len(samples):
            print(
                f"[round11.4 Stage 3] {s_idx+1}/{len(samples)} ({sid}) | diff_new={n_diff_new} hits={n_diff_hit} | "
                f"V0_orig_R42_exact={st['v0_orig_r42_bit_exact']} | V2_R1131={st['v2_r1131_match']} V3_R1131={st['v3_r1131_match']}",
                flush=True,
            )

    s3_wall = time.perf_counter() - t_s3_0
    s3_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage3_R42_Differential_Diffusion",
        "diff_new_proposals": n_diff_new, "diff_cache_hits": n_diff_hit,
        "vae_only_new": n_vae_new, "diff_infer_s": round(t_diff_infer, 3),
        "cpu_composite_s": round(t_comp_cpu, 3), "wall_s": round(s3_wall, 3),
        "peak_vram_gb": round(s3_vram, 3),
    })

    if args.cache_only:
        print(
            f"[round11.4 cache_only] SHARD DONE ({len(samples)} slots) in {time.perf_counter()-t_wall0:.1f}s | "
            f"S2_fwds={tot_s2_new_fwds:,} | S3_diff_new={n_diff_new} hits={n_diff_hit}",
            flush=True,
        )
        return

    # Free SD1.5 + ControlNet before loading Stage 4 GPU metric models!
    if pipe is not None:
        del pipe
        pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ======================================================================
    # STAGE 4 — Full GPU Metrics (LPIPS, DINOv3, Depth, StreetCLIP P2 & P3)
    #           Deduplicated strictly by output_pixel_hash!
    # ======================================================================
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_s4_0 = time.perf_counter()

    m_args = SimpleNamespace(
        config=args.r42_config, model_lock=args.model_lock,
        model_index=args.model_index, torch_index=args.torch_index,
    )
    img_models = CoreImageMetricModels(m_args)
    sc_eval_base = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=64)
    sc_eval = P2P3StreetCLIPEvaluator(sc_eval_base, r_cfg["evaluation"])

    # Content-hash caches for GPU metrics
    lpips_tensor_cache: dict[str, Any] = {}
    dino_cache: dict[str, float] = {}
    depth_cache: dict[tuple[str, str], float] = {}
    sc_eval_cache: dict[tuple[str, str], dict[str, float]] = {}
    n_gpu_eval_unique = 0
    n_gpu_eval_reused = 0

    def _get_lpips_t(key: str, rgb: np.ndarray) -> Any:
        if key not in lpips_tensor_cache:
            lpips_tensor_cache[key] = img_models.lpips_input(rgb)
        return lpips_tensor_cache[key]

    per_slot_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []
    light_rows: list[dict[str, Any]] = []
    light_class_rows: list[dict[str, Any]] = []
    repro_rows: list[dict[str, Any]] = []
    audit_pt_rows: dict[str, list[dict[str, Any]]] = {
        "r11-1-480pt": [], "r11-2-320pt": [], "r11-3-480pt": [], "r11-3-1-320pt": [],
    }
    slot_meta: dict[str, dict[str, Any]] = {}

    for s_idx, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        st = slot_states[sid]
        cond, group, country, src_id = b["cond"], b["group"], b["country"], b["src_id"]
        rgb_x, base_t, u0, u_guard = b["rgb_x"], st["base_t"], st["u0"], st["u_guard"]
        non_ui_u0, non_ui_guard = st["non_ui_u0"], st["non_ui_guard"]
        h, w = rgb_x.shape[:2]
        slot_meta[sid] = {"sample_id": sid, "source_id": src_id, "condition": cond, "group": group, "country": country}

        # Road ROI bbox (for Condition B Wet vs Dry Road ROI StreetCLIP)
        road_m = st["road_s1"] & non_ui_u0
        road_bbox = None
        if int(road_m.sum()) >= 400:
            rys, rxs = np.nonzero(road_m)
            rx0, rx1 = int(rxs.min()), int(rxs.max()) + 1
            ry0, ry1 = int(rys.min()), int(rys.max()) + 1
            if (rx1 - rx0) >= 32 and (ry1 - ry0) >= 32:
                road_bbox = (rx0, ry0, rx1, ry1)

        # Evaluate Original X & T with StreetCLIP P2/P3 for reference deltas
        x_hash = pixel_hash(rgb_x)
        t_hash = pixel_hash(base_t)
        lp_x = _get_lpips_t(x_hash, rgb_x)
        lp_t = _get_lpips_t(t_hash, base_t)
        v0o_rgb = st["variants"]["V0_original"]["decoded"]
        v0o_hash = st["variants"]["V0_original"]["output_pixel_hash"]
        lp_v0o = _get_lpips_t(v0o_hash, v0o_rgb)
        v0_rgb = st["variants"]["V0"]["decoded"]
        caps_v0 = st["variants"]["V0"]["caps"]
        caps_v0o = st["variants"]["V0_original"]["caps"]

        sc_x = sc_eval.evaluate_image(rgb_x, b["class_id"], b["confuser"]["confuser_id"], cond, road_bbox=road_bbox)

        for vk in R11_4_VARIANTS:
            vp = st["variants"][vk]
            syn = vp["decoded"]
            oh = vp["output_pixel_hash"]
            vcaps = vp["caps"]
            non_ui_v = non_ui_u0 if vk in ("V0_original", "V0", "V1") else non_ui_guard
            a_nu = float(max(int(non_ui_v.sum()), 1))

            # Deduplicated GPU metrics by (sid, output_pixel_hash)
            lp_syn = _get_lpips_t(oh, syn)
            lpips_x = img_models.distance(lp_x, lp_syn)
            lpips_t = img_models.distance(lp_t, lp_syn)
            lpips_v0o = 0.0 if oh == v0o_hash else img_models.distance(lp_v0o, lp_syn)

            if oh in dino_cache:
                dino_cos = dino_cache[oh]
                n_gpu_eval_reused += 1
            else:
                right_cls = unit_vectors(img_models.dino([syn])[0])
                dino_cos = float(np.clip(b["dino_src_cls"] @ right_cls, -1.0, 1.0))
                dino_cache[oh] = dino_cos
                n_gpu_eval_unique += 1

            if (sid, oh) in depth_cache:
                d_cons = depth_cache[(sid, oh)]
            else:
                syn_depth, _ = img_models.depth(syn)
                dc_val, _ = depth_consistency(b["depth_raw"], syn_depth, ~st["sky_s1"], r42_science["metrics"]["depth_percentiles"])
                d_cons = float(dc_val) if dc_val is not None else float("nan")
                depth_cache[(sid, oh)] = d_cons

            if (sid, oh) in sc_eval_cache:
                sc_m = sc_eval_cache[(sid, oh)]
            else:
                sc_m = sc_eval.evaluate_image(syn, b["class_id"], b["confuser"]["confuser_id"], cond, road_bbox=road_bbox)
                sc_eval_cache[(sid, oh)] = sc_m

            # Physical weather & preservation (CPU)
            phys = compute_physical_weather_and_preservation(
                syn, rgb_x, base_t, vcaps, st["sky_s1"], st["road_s1"], non_ui_u0, cond, r_cfg["evaluation"],
            )

            # Light-only & VAE-only diagnostics (Section 6D)
            lo = compute_light_only_diagnostics(
                syn, vp["vae_comp"], base_t, vcaps, vp["ratios"], vp["vae_ratios"],
                vp["rows"], vp["masks"], non_ui_v, caps_ref_v0=caps_v0,
            )
            lo_by_cls = lo.pop("by_class")
            light_rows.append({"sample_id": sid, "condition": cond, "group": group, "variant": vk, **lo})
            for clbl, cstat in lo_by_cls.items():
                light_class_rows.append({"sample_id": sid, "condition": cond, "variant": vk, "semantic_label": clbl, **cstat})

            # Permission transition & newly editable visual change analysis (vs V0 AND vs V0_original!)
            for ref_lbl, ref_caps, ref_rgb in [("vs_V0", caps_v0, v0_rgb), ("vs_V0_original", caps_v0o, v0o_rgb)]:
                if (ref_lbl == "vs_V0" and vk == "V0") or (ref_lbl == "vs_V0_original" and vk == "V0_original"):
                    continue
                tz = compute_permission_transition_zones(ref_caps, vcaps, non_ui_u0)
                for zname in ("M_new_L", "M_new_R", "M_removed", "M_common", "M_L_to_R", "M_R_to_L", "all_L", "all_R"):
                    zst = compute_zone_change_stats(syn, ref_rgb, base_t, rgb_x, tz[zname], non_ui_u0, thresholds=(1, 2, 4, 8))
                    trans_rows.append({
                        "sample_id": sid, "condition": cond, "group": group,
                        "variant": vk, "ref_baseline": ref_lbl, "zone": zname, **zst,
                    })

            # Overall per-slot record
            l_px = int(((vcaps == CAP_LIGHT) & non_ui_v).sum())
            r_px = int(((vcaps == INPAINT) & non_ui_v).sum())
            k_px = int(((vcaps == KEEP) & non_ui_v).sum())
            s_inpaint = vp["s_smooth"][vcaps == INPAINT]
            per_slot_rows.append({
                "sample_id": sid, "source_id": src_id, "condition": cond, "group": group, "country": country,
                "variant": vk,
                "K_frac": float(k_px) / a_nu, "L_frac": float(l_px) / a_nu, "R_frac": float(r_px) / a_nu,
                "C_post_B3_frac": float(l_px + r_px) / a_nu,
                "s_smooth_inpaint_mean": float(s_inpaint.mean()) if s_inpaint.size else 0.0,
                "s_smooth_max": float(vp["s_smooth"].max()),
                "pixel_max_active_steps": vp["pixel_max_active_steps"],
                "latent_active_steps": vp["latent_active_steps"],
                "inpaint_mean_steps": vp["inpaint_mean_steps"],
                "mean_valid_controls": vp["mean_valid_controls"],
                "n_insuff_controls": vp["n_insuff_controls"],
                "core_cond_still_feasible": vp["core_cond_still_feasible"],
                "core_feasible_str": ",".join(vp["core_feasible"]),
                "proposal_cache_hit": vp["proposal_cache_hit"],
                "keep_pixel_error": vp["invariants"]["keep_pixel_error"],
                "ui_byte_error": vp["invariants"]["ui_byte_error"],
                "lpips_X": lpips_x, "lpips_T": lpips_t, "lpips_V0_orig": lpips_v0o,
                "dino_cosine": dino_cos, "depth_consistency": d_cons,
                "P2_margin_delta_vs_X": sc_m["P2_margin"] - sc_x["P2_margin"],
                "P3_margin_delta_vs_X": sc_m["P3_margin"] - sc_x["P3_margin"],
                "P2_rank_delta_vs_X": sc_m["P2_target_rank"] - sc_x["P2_target_rank"],
                "P3_rank_delta_vs_X": sc_m["P3_target_rank"] - sc_x["P3_target_rank"],
                **sc_m, **phys,
                "L_h_mean": lo["h_mean"], "L_abs_h_minus_1": lo["abs_h_minus_1_mean"],
                "L_mae_vs_T": lo["rgb_mae_L_vs_T"], "L_vae_explained": lo["vae_explained_shift_ratio"],
                "caps_sha256": permission_map_sha256(vcaps),
                "strength_hash": vp["strength_hash"],
                "proposal_key": vp["proposal_key"],
                "output_pixel_hash": oh,
            })

        repro_rows.append({
            "sample_id": sid, "condition": cond, "noise_seed": b["noise_seed"], "noise_sha256": st["noise_sha256"],
            "v0_orig_r42_bit_exact": st["v0_orig_r42_bit_exact"],
            "v0_orig_hash": st["variants"]["V0_original"]["output_pixel_hash"],
            "r42_published_hash": st["v0_orig_r42_published_hash"],
            "v2_r1131_x0_s0_exact": st["v2_r1131_match"],
            "v3_r1131_x2_s0_exact": st["v3_r1131_match"],
            "v4_k_superset_holds": st["g3_inv"]["k_superset_holds"],
            "v4_locked_by_guard_px": st["g3_inv"]["total_locked_by_guard_px"],
            "v3_v4_same_proposal": st["variants"]["V3"]["proposal_key"] == st["variants"]["V4"]["proposal_key"],
            "v0_v0orig_same_caps": st["variants"]["V0"]["caps_sha256"] if "caps_sha256" in st["variants"]["V0"] else (permission_map_sha256(caps_v0) == permission_map_sha256(caps_v0o)),
            "all_keep_err_zero": all(st["variants"][v]["invariants"]["keep_pixel_error"] == 0 for v in R11_4_VARIANTS),
            "all_ui_err_zero": all(st["variants"][v]["invariants"]["ui_byte_error"] == 0 for v in R11_4_VARIANTS),
        })

        # Section 7: Record BOTH permission AND actual RGB pixel change at EVERY point of all 4 audit sets!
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
                for vk in R11_4_VARIANTS:
                    vp = st["variants"][vk]
                    rec[f"{vk}_perm"] = _cap_name(int(vp["caps"][py, px]))
                    rec[f"{vk}_maxrgb_vs_T"] = int(np.abs(vp["decoded"][py, px].astype(np.int16) - base_t[py, px].astype(np.int16)).max())
                    rec[f"{vk}_maxrgb_vs_V0o"] = int(np.abs(vp["decoded"][py, px].astype(np.int16) - v0o_rgb[py, px].astype(np.int16)).max())
                audit_pt_rows[aset_key].append(rec)

        # Export native 1536x662 visual images & uniform-scale diagnostic maps
        sdir = viz_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        _save_jpg(sdir / "orig_X.jpg", rgb_x, quality=90)
        _save_jpg(sdir / "base_T.jpg", base_t, quality=90)
        for vk in R11_4_VARIANTS:
            _save_jpg(sdir / f"{vk}.jpg", st["variants"][vk]["decoded"], quality=90)
        _save_jpg(sdir / "v0_klr.jpg", _render_klr_simple(rgb_x, caps_v0, u0), quality=86)
        _save_jpg(sdir / "v4_klr.jpg", _render_klr_simple(rgb_x, st["variants"]["V4"]["caps"], u_guard), quality=86)
        tz_v4_v0 = compute_permission_transition_zones(caps_v0, st["variants"]["V4"]["caps"], non_ui_u0)
        _save_jpg(sdir / "newly_editable.jpg", _render_newly_editable_map(rgb_x, tz_v4_v0, u_guard), quality=86)
        _save_jpg(sdir / "v4_strength.jpg", _render_scalar_heatmap(st["variants"]["V4"]["s_smooth"], 0.80, non_ui_guard), quality=86)

        # Uniform-scale |ΔRGB| (0..40) and |ΔEV| (0..1.0 EV) maps between V4 and V0!
        v4_rgb = st["variants"]["V4"]["decoded"]
        abs_rgb_d = np.abs(v4_rgb.astype(np.float32) - v0_rgb.astype(np.float32)).mean(axis=-1)
        y_v4 = (linear(v4_rgb.astype(np.float32) / 255.0) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
        y_v0 = (linear(v0_rgb.astype(np.float32) / 255.0) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
        abs_ev_d = np.abs(np.log2((y_v4 + 1e-6) / (y_v0 + 1e-6)))
        _save_jpg(sdir / "abs_rgb_diff_v4_v0.jpg", _render_scalar_heatmap(abs_rgb_d, 40.0, non_ui_u0), quality=86)
        _save_jpg(sdir / "abs_ev_diff_v4_v0.jpg", _render_scalar_heatmap(abs_ev_d, 1.0, non_ui_u0), quality=86)

        # Native 1:1 4-panel crop centered on max-change / guard region (Orig, V0_orig, V3, V4)
        diff_v4_v3 = np.abs(v4_rgb.astype(np.int16) - st["variants"]["V3"]["decoded"].astype(np.int16)).max(axis=-1) >= 4
        interest = diff_v4_v3 & non_ui_u0
        if not interest.any():
            interest = (abs_rgb_d >= 8.0) & non_ui_u0
        if not interest.any():
            interest = (tz_v4_v0["M_new_R"] | tz_v4_v0["M_new_L"])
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
            (v0o_rgb, "1:1 V0_orig (R4.2 Core)"),
            (st["variants"]["V3"]["decoded"], "1:1 V3 (S4_cons+32ctrl)"),
            (v4_rgb, "1:1 V4 (S4_cons+32ctrl+G3)"),
        ]):
            ox = j * (csz + 4)
            dr.text((ox + 6, 5), lbl, fill=(235, 242, 255))
            strip.paste(Image.fromarray(im_arr[y0:y0 + csz, x0:x0 + csz], mode="RGB"), (ox, 24))
        _save_jpg(sdir / "crop_1to1.jpg", np.asarray(strip, dtype=np.uint8), quality=92)

        if (s_idx + 1) % 5 == 0 or (s_idx + 1) == len(samples):
            print(f"[round11.4 Stage 4] Evaluated {s_idx+1}/{len(samples)} ({sid}) | unique_gpu_eval={n_gpu_eval_unique} reused={n_gpu_eval_reused}", flush=True)

    s4_wall = time.perf_counter() - t_s4_0
    s4_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage4_GPU_Metrics_LPIPS_DINO_Depth_StreetCLIP_P2P3",
        "unique_output_evals": n_gpu_eval_unique, "reused_output_evals": n_gpu_eval_reused,
        "wall_s": round(s4_wall, 3), "peak_vram_gb": round(s4_vram, 3),
    })

    # Write all CSVs & reproducibility.json
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "permission-transitions.csv", trans_rows)
    _write_csv(out_dir / "light-only-diagnostics.csv", light_rows)
    _write_csv(out_dir / "light-only-by-class.csv", light_class_rows)
    _write_csv(out_dir / "repro-parity-check.csv", repro_rows)
    for aset_key, rows in audit_pt_rows.items():
        _write_csv(out_dir / f"audit-points-{aset_key}.csv", rows)

    repro = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "algorithm_version": R11_4_ALGORITHM_VERSION,
        "run_mode": "smoke_4slots" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "host": os.uname().nodename if hasattr(os, "uname") else "windows",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "v0_orig_r42_exact_count": sum(1 for r in repro_rows if r["v0_orig_r42_bit_exact"] is True),
        "v2_r1131_exact_count": sum(1 for r in repro_rows if r["v2_r1131_x0_s0_exact"] is True),
        "v3_r1131_exact_count": sum(1 for r in repro_rows if r["v3_r1131_x2_s0_exact"] is True),
        "v4_k_superset_count": sum(1 for r in repro_rows if r["v4_k_superset_holds"] is True),
        "all_keep_zero_count": sum(1 for r in repro_rows if r["all_keep_err_zero"] is True),
        "all_ui_zero_count": sum(1 for r in repro_rows if r["all_ui_err_zero"] is True),
        "compute_log": compute_log,
        "slot_meta": slot_meta,
    }
    (out_dir / "reproducibility.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    print(
        f"[round11.4 run_gpu] DONE {len(samples)} slots in {repro['total_wall_seconds']:.1f}s | "
        f"V0_orig==R4.2: {repro['v0_orig_r42_exact_count']}/{len(samples)} | "
        f"V2==X0_s0: {repro['v2_r1131_exact_count']}/{len(samples)} | "
        f"V3==X2_s0: {repro['v3_r1131_exact_count']}/{len(samples)} | "
        f"Keep=0: {repro['all_keep_zero_count']}/{len(samples)} | UI=0: {repro['all_ui_zero_count']}/{len(samples)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: FINALIZE (Local CPU — Stats, Factorial Interaction, 4 Safety Audits)
# ---------------------------------------------------------------------------


def _summary_with_ci(vals: list[float], n_boot: int, seed: int) -> dict[str, float]:
    st = source_level_summary(vals)
    arr = np.asarray([float(v) for v in vals if math.isfinite(float(v))], dtype=np.float64)
    if arr.size <= 1:
        v = float(arr[0]) if arr.size == 1 else float("nan")
        return {**st, "ci95_low": v, "ci95_high": v}
    rng = np.random.default_rng(int(seed))
    b_idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    bm = arr[b_idx].mean(axis=1)
    return {**st, "ci95_low": float(np.quantile(bm, 0.025)), "ci95_high": float(np.quantile(bm, 0.975))}


def finalize(args: argparse.Namespace) -> None:
    r_cfg = load_round11_4_config(args.r11_4_config)
    rep_dir = args.report_dir
    n_boot = int(r_cfg["statistics"]["n_bootstrap"])
    n_perm = int(r_cfg["statistics"]["n_permutations"])
    stat_seed = int(r_cfg["statistics"]["seed"])

    ps = _read_csv(rep_dir / "per-slot-metrics.csv")
    tr = _read_csv(rep_dir / "permission-transitions.csv")
    lo = _read_csv(rep_dir / "light-only-diagnostics.csv")

    all_sids = sorted({r["sample_id"] for r in ps})
    ps_idx = {(r["sample_id"], r["variant"]): r for r in ps}
    tr_idx = {(r["sample_id"], r["variant"], r["ref_baseline"], r["zone"]): r for r in tr}

    scopes: dict[str, set[str]] = {"All": set(all_sids)}
    for c in ("A", "B", "C", "D"):
        scopes[c] = {r["sample_id"] for r in ps if r["condition"] == c}
    for g in ("Tail", "Medium"):
        scopes[g] = {r["sample_id"] for r in ps if r["group"] == g}
    # Eligible subsets defined strictly from source/baseline
    scopes["has_new_L_V4"] = {sid for sid in all_sids if (sid, "V4", "vs_V0", "M_new_L") in tr_idx and int(tr_idx[(sid, "V4", "vs_V0", "M_new_L")]["px"]) >= 500}
    scopes["has_new_R_V4"] = {sid for sid in all_sids if (sid, "V4", "vs_V0", "M_new_R") in tr_idx and int(tr_idx[(sid, "V4", "vs_V0", "M_new_R")]["px"]) >= 500}

    metrics_all = [
        "C_post_B3_frac", "L_frac", "R_frac", "s_smooth_inpaint_mean", "latent_active_steps",
        "lpips_X", "lpips_T", "lpips_V0_orig", "dino_cosine", "depth_consistency",
        "P2_margin", "P3_margin", "P2_target_rank", "P3_target_rank", "P2_top1_correct", "P3_top1_correct",
        "highpass_corr_non_ui_X", "highpass_corr_editable_T", "grid_seam_residual", "boundary_halo_score",
        "fg_shadow_contrast_L", "fg_shadow_contrast_delta_T", "sky_fg_L_gap", "sky_fg_b_gap",
        "L_h_mean", "L_abs_h_minus_1", "L_mae_vs_T", "L_vae_explained",
        "P2_A_overcast_vs_sunny", "P3_A_overcast_vs_sunny", "P2_A_nat_vs_art",
        "A_blue_sky_frac", "A_cloud_coverage_proxy", "A_cloud_structure",
        "P2_B_rainy_vs_clear", "P3_B_rainy_vs_clear", "P2_B_wet_vs_dry_road_roi", "P3_B_wet_vs_dry_road_roi",
        "P2_B_nat_vs_art_rain", "B_road_lap_ratio", "B_road_chroma_drift", "B_road_boundary_jump",
        "P2_C_twilight_vs_day", "P3_C_twilight_vs_day", "P2_C_nat_vs_art_orange",
        "C_sky_b_mean", "C_sky_warm_frac", "C_sky_warm_cool_contrast", "C_sky_oversat_frac", "C_sky_orange_cast_frac",
        "P2_D_night_vs_day", "P3_D_night_vs_day", "P2_D_night_vs_darkday", "P3_D_night_vs_darkday",
        "P2_D_nat_vs_art_night", "D_fg_luma_lin_mean", "D_fg_L_mean", "D_sky_fg_luma_ratio",
    ]

    # 1. Per-condition / per-scope summary CSV
    sum_rows: list[dict[str, Any]] = []
    for sc_name, sid_set in scopes.items():
        for vk in R11_4_VARIANTS:
            sub = [ps_idx[(sid, vk)] for sid in sorted(sid_set) if (sid, vk) in ps_idx]
            for m in metrics_all:
                vals = [_flt(r[m]) for r in sub if math.isfinite(_flt(r[m]))]
                if not vals:
                    continue
                st = _summary_with_ci(vals, n_boot, stat_seed)
                sum_rows.append({"scope": sc_name, "variant": vk, "metric": m, **st})
    _write_csv(rep_dir / "per-condition-summary.csv", sum_rows)

    # 2. Paired Comparisons (all 7 contrasts with Holm-Bonferroni per family)
    paired_rows: list[dict[str, Any]] = []
    fams = r_cfg["statistics"]["hypothesis_families"]
    for sc_name in ("All", "A", "B", "C", "D", "Tail", "Medium"):
        sid_list = sorted(scopes[sc_name])
        for fam_name, pairs in fams.items():
            for m in metrics_all:
                fam_recs = []
                for va, vb in pairs:
                    xs, ys = [], []
                    for sid in sid_list:
                        xa, xb = _flt(ps_idx[(sid, va)][m]), _flt(ps_idx[(sid, vb)][m])
                        if math.isfinite(xa) and math.isfinite(xb):
                            xs.append(xa); ys.append(xb)
                    if not xs:
                        continue
                    pc = paired_source_comparison(xs, ys, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
                    fam_recs.append({"scope": sc_name, "family": fam_name, "comparison": f"{va} - {vb}", "metric": m, **pc})
                if fam_recs:
                    padj = holm_bonferroni([r["p_perm"] for r in fam_recs])
                    for r, ph in zip(fam_recs, padj, strict=True):
                        r["p_perm_holm"] = ph
                        paired_rows.append(r)
    _write_csv(rep_dir / "paired-comparisons.csv", paired_rows)

    # 3. Exact 2x2 Factorial Effects & Interaction = (V3 - V2) - (V1 - V0)
    fact_rows: list[dict[str, Any]] = []
    for sc_name in ("All", "A", "B", "C", "D"):
        sid_list = sorted(scopes[sc_name])
        for m in metrics_all:
            v0s = [_flt(ps_idx[(s, "V0")][m]) for s in sid_list]
            v1s = [_flt(ps_idx[(s, "V1")][m]) for s in sid_list]
            v2s = [_flt(ps_idx[(s, "V2")][m]) for s in sid_list]
            v3s = [_flt(ps_idx[(s, "V3")][m]) for s in sid_list]
            inter = compute_factorial_interaction(v0s, v1s, v2s, v3s, bootstrap_resamples=n_boot, permutation_resamples=n_perm, seed=stat_seed)
            if inter.get("n", 0) > 0:
                fact_rows.append({"scope": sc_name, "effect": "interaction_(V3-V2)-(V1-V0)", "metric": m, **inter})
    _write_csv(rep_dir / "factorial-effects.csv", fact_rows)

    # 4. All 4 Separate Safety Audits (Permission-level + Actual Pixel-Changed >=4 RGB!)
    r1131_cfg = json.loads(Path("configs/round11_3_1_experimental.json").read_text(encoding="utf-8"))
    fine_to_e3 = r1131_cfg["independent_blinded_audit"]["fine_to_e3_map"]
    nav_mark_cats = set(r1131_cfg["independent_blinded_audit"]["nav_marking_paint_categories"])

    ann_1 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_1_ann_csv)}
    ann_2 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_2_ann_csv)}
    ann_3 = {(r["sample_id"], int(r["point_index"])): {"category": r["category"]} for r in _read_csv(args.r11_3_ann_csv)}
    ann_31 = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(args.r11_3_1_ann_csv)}
    meta_31_orig = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(args.r11_3_1_meta_csv)}

    sa_all_rows: list[dict[str, Any]] = []
    for bname, pfn, adict in [
        ("R11.1_480pt", "audit-points-r11-1-480pt.csv", ann_1),
        ("R11.2_320pt", "audit-points-r11-2-320pt.csv", ann_2),
        ("R11.3_480pt", "audit-points-r11-3-480pt.csv", ann_3),
    ]:
        prows = [r for r in _read_csv(rep_dir / pfn) if (r["sample_id"], int(r["point_index"])) in adict]
        for vk in R11_4_VARIANTS:
            ht = compute_ht_leak_metrics(prows, adict, f"{vk}_perm", "V0_original_perm")
            # Also count sensitive points ACTUALLY edited (>=4 RGB levels vs T, and >=4 vs V0_orig!)
            n_sens_edit4_T = 0
            n_sens_edit4_V0o = 0
            n_sens_edit8_T = 0
            for r in prows:
                if r["in_u_guard"] == "True":
                    continue
                cat = adict[(r["sample_id"], int(r["point_index"]))]["category"]
                if cat in SENSITIVE_AUDIT_CATS:
                    if int(r[f"{vk}_maxrgb_vs_T"]) >= 4:
                        n_sens_edit4_T += 1
                    if int(r[f"{vk}_maxrgb_vs_T"]) >= 8:
                        n_sens_edit8_T += 1
                    if int(r[f"{vk}_maxrgb_vs_V0o"]) >= 4:
                        n_sens_edit4_V0o += 1
            sa_all_rows.append({
                "benchmark": bname, "variant": vk,
                "n_sens_actually_changed_ge4_vs_T": n_sens_edit4_T,
                "n_sens_actually_changed_ge8_vs_T": n_sens_edit8_T,
                "n_sens_actually_changed_ge4_vs_V0o": n_sens_edit4_V0o,
                **ht,
            })
    _write_csv(rep_dir / "safety-audit-historical-3sets.csv", sa_all_rows)

    # Independent 320-pt audit (R11.3.1) — permission + actual pixel edit >=4 RGB on nav & markings!
    p31 = _read_csv(rep_dir / "audit-points-r11-3-1-320pt.csv")
    merged_31 = []
    for r in p31:
        orig_m = meta_31_orig.get((r["sample_id"], int(r["point_index"])), {})
        merged_31.append({**orig_m, **r})
    sa_31_rows: list[dict[str, Any]] = []
    for vk in R11_4_VARIANTS:
        gm = compute_independent_guard_metrics(merged_31, ann_31, f"{vk}_perm", fine_to_e3, nav_mark_cats)
        n_nav_edit4 = n_mrk_edit4 = n_sens_edit4 = 0
        for r in merged_31:
            fc = ann_31[(r["sample_id"], int(r["point_index"]))]["fine_category"]
            c4 = int(r[f"{vk}_maxrgb_vs_T"]) >= 4
            if fc == "nav_ui_chevron" and c4:
                n_nav_edit4 += 1
            if fc in ("road_marking_white_yellow", "colored_road_paint") and c4:
                n_mrk_edit4 += 1
            if fine_to_e3[fc] in SENSITIVE_AUDIT_CATS and c4:
                n_sens_edit4 += 1
        sa_31_rows.append({
            "benchmark": "R11.3.1_independent_320pt", "variant": vk,
            "n_nav_actually_changed_ge4_vs_T": n_nav_edit4,
            "n_mark_paint_actually_changed_ge4_vs_T": n_mrk_edit4,
            "n_sens_actually_changed_ge4_vs_T": n_sens_edit4,
            **gm,
        })
    _write_csv(rep_dir / "safety-audit-r11-3-1-320pt.csv", sa_31_rows)
    print(f"[round11.4 finalize] Done! Wrote per-condition-summary, paired-comparisons, factorial-effects, and 4 safety audits.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 11.4 Runner & Finalizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("run_gpu")
    p_gpu.add_argument("--r42-config", type=Path, required=True)
    p_gpu.add_argument("--r11-4-config", type=Path, required=True)
    p_gpu.add_argument("--stage0", type=Path, required=True)
    p_gpu.add_argument("--dataset", type=Path, required=True)
    p_gpu.add_argument("--shared-manifest", type=Path, required=True)
    p_gpu.add_argument("--shared-sha256", type=str, required=True)
    p_gpu.add_argument("--model-lock", type=Path, required=True)
    p_gpu.add_argument("--model-index", type=Path, required=True)
    p_gpu.add_argument("--torch-index", type=Path, required=True)
    p_gpu.add_argument("--dense-models-dir", type=Path, required=True)
    p_gpu.add_argument("--sample", type=Path, required=True)
    p_gpu.add_argument("--r42-parity-csv", type=Path, required=True)
    p_gpu.add_argument("--r11-3-1-per-seed-csv", type=Path, required=True)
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
    p_fin.add_argument("--r11-4-config", type=Path, required=True)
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
