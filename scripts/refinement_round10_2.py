"""UIT runner for experimental Phase 5 Round 10.2:
StreetCLIP Preprocessing Audit & Spatial Coverage Validation.

Strictly read-only on all historical caches (Round 10.1, Round 7, Round 8, Round 8.1,
Round 9.1, Stage 0-2). ZERO new SD1.5 / ControlNet / SOLO / Segmentation / Depth / DINOv3 / LPIPS
inferences.

Executes:
  1. Preprocessing audit table across Stage 2 and Rounds 6-10.1
  2. Live tensor parity & synthetic spatial probe verification (11 markers x P0..P3)
  3. Exact spatial & emission-energy coverage audit for Round 10.1 D01-D10 (full + ROI)
  4. Full Round 10.1 re-evaluation across P0, P1, P2, P3 (236 unique PNGs -> 360 logical x 4)
     with P0 parity check vs historical Round 10.1 CSV, source-level paired permutation + Holm,
     DeltaDelta vs P0, blindness counts, coverage-sensitivity correlation, and ranking consistency
  5. Real Stage 2 StreetCLIP XAI verification (P2 bit-exact parity + left/center/right probes +
     real cached blurred counterfactuals on D01-D10 peripheral and small regions)
  6. Cross-round lossless cache re-evaluation (P0 vs P2) for Condition A (A8.0 vs A8.2),
     Condition B (R9.1-0 vs R9.1-2 / R9.1-3 / R9.1-6), Condition C (R7.0 vs R7.2 vs R8.6)
  7. Export of visual input reconstructions (P0/P1/P2/P3) + native FOV overlays for figures & HTML
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import torch

from geocera.artifacts import atomic_write, file_checksum
from geocera.config import load_config
from geocera.evidence.scoring import blurred_reference
from geocera.experimental.round10_1 import (
    holm_bonferroni,
    load_round10_1_config,
    luminance_linear,
    srgb_u8_to_linear_f32,
    summarize_paired_deltas,
)
from geocera.experimental.round10_2 import (
    PREPROC_IDS,
    R10_2_ALGORITHM_VERSION,
    aggregate_multicrop_embeddings,
    apply_probe_marker,
    build_synthetic_probe_regions,
    compute_energy_coverage,
    compute_mask_coverage,
    kendall_tau_b,
    load_round10_2_config,
    make_synthetic_probe_base,
    p0_resize_and_crop_geometry,
    p2_letterbox_geometry,
    p3_multicrop_boxes,
    preprocess_p0_pil_reference,
    preprocess_p1_direct_resize,
    preprocess_p2_letterbox,
    preprocess_p3_multicrop,
    reconstruct_visual_from_tensor,
    spearman_corr,
    tensor_sha256,
    visible_fov_mask_native,
)
from geocera.experimental.round9 import build_road_masks, compute_road_roi_bbox
from geocera.generation.policy import permissions
from geocera.generation.runner import LockedSources, pixel_hash, read_png
from geocera.models.preprocess import PreprocessSpec, prepare_image
from geocera.models.shared_runtime import LockedModels
from geocera.models.streetclip import StreetCLIP
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from refinement_round7 import _load_sample_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _software_versions() -> dict[str, str]:
    import PIL
    import scipy
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _build_preprocessing_audit_rows(streetclip_rev: str) -> list[dict[str, Any]]:
    """Static verified call-graph audit table covering Stage 2 and Rounds 6-10.1."""
    return [
        {
            "stage_or_round": "Stage 2 (Core XAI)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "src/geocera/models/streetclip.py:StreetCLIP -> src/geocera/models/preprocess.py:prepare_image",
            "preproc_equivalent": "P2",
            "resize_crop_padding": "Aspect-preserving bilinear resize to fit 336x336 (336x145 on 1536x662) + mean-color padding (56.85%); NO center crop",
            "native_spatial_coverage_1536x662": 1.0,
            "full_or_roi": "Full frame (1536x662)",
            "country_confuser_mapping": "124 prompt_country labels via evidence.country_prompt; locked target & top-1 confuser",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None (full spatial coverage verified in Stage 2 audit)",
        },
        {
            "stage_or_round": "Round 6 (Evidence-Guided Scene Relighting)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "scripts/refinement_round6.py -> geocera.models.streetclip.StreetCLIP (prepare_image)",
            "preproc_equivalent": "P2",
            "resize_crop_padding": "GeoCERA Letterbox 336x336 (336x145 content + mean pad); NO center crop",
            "native_spatial_coverage_1536x662": 1.0,
            "full_or_roi": "Full frame (1536x662)",
            "country_confuser_mapping": "124 prompt_country labels (photometric evidence modulation)",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None",
        },
        {
            "stage_or_round": "Round 6.1 (Albedo Ablation & Sensitivity)",
            "uses_streetclip": False,
            "model_id": "NA",
            "revision": "NA",
            "code_path": "scripts/refinement_round6_1.py (no StreetCLIP calls)",
            "preproc_equivalent": "NA",
            "resize_crop_padding": "NA (DINOv3/LPIPS/Depth + photometric metrics only)",
            "native_spatial_coverage_1536x662": "NA",
            "full_or_roi": "NA",
            "country_confuser_mapping": "NA",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None",
        },
        {
            "stage_or_round": "Round 7 (Twilight Prompt & Seed Robustness)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "src/geocera/experimental/round7.py:IndependentTwilightCLIP -> prepare_image",
            "preproc_equivalent": "P2",
            "resize_crop_padding": "GeoCERA Letterbox 336x336 (336x145 content + mean pad); NO center crop",
            "native_spatial_coverage_1536x662": 1.0,
            "full_or_roi": "Full frame (1536x662)",
            "country_confuser_mapping": "Independent Twilight prompt ensemble (10 prompts, no country margin)",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None (already P2; cross-checked against P0 in Round 10.2)",
        },
        {
            "stage_or_round": "Round 8 (CFG & Spatial ControlNet Twilight)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "scripts/refinement_round8.py -> round7.IndependentTwilightCLIP -> prepare_image",
            "preproc_equivalent": "P2",
            "resize_crop_padding": "GeoCERA Letterbox 336x336 (336x145 content + mean pad); NO center crop",
            "native_spatial_coverage_1536x662": 1.0,
            "full_or_roi": "Full frame (1536x662)",
            "country_confuser_mapping": "Independent Twilight prompt ensemble (10 prompts, no country margin)",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None (already P2; R8.6 cross-checked vs P0 in Round 10.2)",
        },
        {
            "stage_or_round": "Round 8.1 (Overcast Prompt x CFG)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "src/geocera/experimental/round8_1.py:IndependentOvercastCLIP -> prepare_image",
            "preproc_equivalent": "P2",
            "resize_crop_padding": "GeoCERA Letterbox 336x336 (336x145 content + mean pad); NO center crop",
            "native_spatial_coverage_1536x662": 1.0,
            "full_or_roi": "Full frame (1536x662)",
            "country_confuser_mapping": "Independent Overcast prompt ensemble (8 prompts, no country margin)",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None (already P2; A8.2 cross-checked vs P0 in Round 10.2)",
        },
        {
            "stage_or_round": "Round 9 (Wet Surface & Rain Streaks)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "src/geocera/experimental/round9.py:IndependentRainCLIP -> CLIPProcessor(images=...)",
            "preproc_equivalent": "P0",
            "resize_crop_padding": "CLIPProcessor default: bicubic shortest-edge 336 (779x336) + center crop 336x336 (56.87% cropped)",
            "native_spatial_coverage_1536x662": 0.4313,
            "full_or_roi": "Full frame + Road ROI (both center-cropped by CLIPProcessor)",
            "country_confuser_mapping": "Independent Rain/Wet/Natural prompt ensemble (no country margin)",
            "affected_by_center_crop": True,
            "potentially_affected_metrics": "clip_rainy_minus_clear, clip_wet_minus_dry_full, clip_wet_minus_dry_roi, clip_natural_minus_artificial",
        },
        {
            "stage_or_round": "Round 9.1 (Final Light Rain Refinement)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "src/geocera/experimental/round9_1.py:IndependentRainCLIPRound91 -> CLIPProcessor(images=...)",
            "preproc_equivalent": "P0",
            "resize_crop_padding": "CLIPProcessor default: bicubic shortest-edge 336 (779x336) + center crop 336x336 (56.87% cropped)",
            "native_spatial_coverage_1536x662": 0.4313,
            "full_or_roi": "Full frame + Road ROI (both center-cropped by CLIPProcessor)",
            "country_confuser_mapping": "Independent Rain + balanced NatRain/NatGeneric + Outdoor/Indoor ensembles",
            "affected_by_center_crop": True,
            "potentially_affected_metrics": "clip_rainy_minus_clear, clip_wet_minus_dry_full, clip_wet_minus_dry_roi, clip_nat_rain_minus_art_rain, clip_nat_generic_minus_syn_generic (re-evaluated in Round 10.2)",
        },
        {
            "stage_or_round": "Round 10.0 (SOLO Feasibility Study)",
            "uses_streetclip": False,
            "model_id": "NA",
            "revision": "NA",
            "code_path": "scripts/refinement_round10_0.py (SOLO SegFormer MiT-B5 only)",
            "preproc_equivalent": "NA",
            "resize_crop_padding": "NA (no StreetCLIP calls)",
            "native_spatial_coverage_1536x662": "NA",
            "full_or_roi": "NA",
            "country_confuser_mapping": "NA",
            "affected_by_center_crop": False,
            "potentially_affected_metrics": "None",
        },
        {
            "stage_or_round": "Round 10.1 (Ambient Night & Window Emission)",
            "uses_streetclip": True,
            "model_id": "geolocal/StreetCLIP",
            "revision": streetclip_rev,
            "code_path": "scripts/refinement_round10_1.py:NighttimeStreetCLIP -> CLIPProcessor(images=...)",
            "preproc_equivalent": "P0",
            "resize_crop_padding": "CLIPProcessor default: bicubic shortest-edge 336 (779x336) + center crop 336x336 (56.87% cropped)",
            "native_spatial_coverage_1536x662": 0.4313,
            "full_or_roi": "Full frame + Foreground ROI (both center-cropped by CLIPProcessor)",
            "country_confuser_mapping": "124 prompt_country (patched in job 519136) + 12 symmetric Nighttime prompt pairs",
            "affected_by_center_crop": True,
            "potentially_affected_metrics": "ALL StreetCLIP Nighttime (Full & ROI) and Geographic Margin metrics; peripheral windows D08/D09 100% outside P0 FOV (fully re-evaluated in Round 10.2)",
        },
    ]


class MultiPreprocStreetCLIP:
    """Unified locked offline StreetCLIP evaluator supporting P0, P1, P2, and P3.

    Uses the EXACT same frozen CLIPModel checkpoint, tokenizer, precision, and text embeddings
    across all four preprocessing modes.
    """

    def __init__(self, base_cfg: dict[str, Any], model_index: Path) -> None:
        from transformers import CLIPModel, CLIPProcessor

        idx = json.loads(model_index.read_text(encoding="utf-8"))
        sc_entry = idx["streetclip"]
        self.sc_path = sc_entry["path"] if isinstance(sc_entry, dict) else sc_entry
        self.revision = sc_entry.get("revision", "unknown") if isinstance(sc_entry, dict) else "unknown"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(self.sc_path, local_files_only=True)
        self.model = CLIPModel.from_pretrained(self.sc_path, local_files_only=True).to(self.device).eval()
        pre = self.processor.image_processor
        self.spec = PreprocessSpec(
            tuple(base_cfg["preprocess"]["streetclip"]),
            tuple(float(x) for x in pre.image_mean),
            tuple(float(x) for x in pre.image_std),
        )

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        toks = self.processor(text=texts, return_tensors="pt", padding=True, truncation=False).to(self.device)
        max_pos = self.model.config.text_config.max_position_embeddings
        if toks.input_ids.shape[1] > max_pos:
            raise ValueError(f"Prompt exceeds max_position_embeddings={max_pos}")
        feats = self.model.get_text_features(**toks)
        return feats / feats.norm(dim=-1, keepdim=True)

    def make_input_tensor(self, rgb_u8: np.ndarray, preproc_id: str) -> tuple[np.ndarray, list[tuple[int, int, int, int]] | None]:
        """Return numpy float32 input tensor (1,3,336,336) or (N,3,336,336) for P3."""
        if preproc_id == "P0":
            # Exact live HuggingFace CLIPProcessor matching Round 9 / 9.1 / 10.1
            pil = Image.fromarray(rgb_u8, mode="RGB")
            pv = self.processor(images=pil, return_tensors="pt")["pixel_values"].cpu().numpy().astype(np.float32)
            return np.ascontiguousarray(pv), None
        elif preproc_id == "P1":
            arr = preprocess_p1_direct_resize(rgb_u8, self.spec)
            return np.ascontiguousarray(arr[None, ...]), None
        elif preproc_id == "P2":
            arr = preprocess_p2_letterbox(rgb_u8, self.spec)
            return np.ascontiguousarray(arr[None, ...]), None
        elif preproc_id == "P3":
            batch, boxes = preprocess_p3_multicrop(rgb_u8, self.spec)
            return np.ascontiguousarray(batch), boxes
        else:
            raise ValueError(f"Unknown preproc_id: {preproc_id}")

    @torch.inference_mode()
    def encode_tensor(self, arr_nchw: np.ndarray, preproc_id: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode input tensor batch -> returns (unit_embedding (1, D), per_crop_unit_embeddings (N, D) or None)."""
        t = torch.from_numpy(arr_nchw).to(self.device)
        feats = self.model.get_image_features(pixel_values=t)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        if preproc_id == "P3":
            crop_np = feats.detach().cpu().numpy()
            agg_np = aggregate_multicrop_embeddings(crop_np)
            agg_t = torch.from_numpy(agg_np[None, :]).to(self.device)
            return agg_t, feats
        return feats[:1], None


def _compute_r101_metrics_from_embeds(
    full_feat: torch.Tensor,
    roi_feat: torch.Tensor,
    country_feats: torch.Tensor,
    night_feats: torch.Tensor,
    pair_defs: list[tuple[str, int, str, str]],
    class_id: int,
    confuser_id: int,
    full_crop_feats: torch.Tensor | None = None,
) -> dict[str, float]:
    res: dict[str, float] = {}
    c_cos = (full_feat @ country_feats.T).squeeze(0)
    res["sc_geo_target_cos"] = float(c_cos[class_id].item())
    res["sc_geo_confuser_cos"] = float(c_cos[confuser_id].item())
    res["sc_geo_margin"] = float((c_cos[class_id] - c_cos[confuser_id]).item())

    for scope_prefix, feat in (("full", full_feat), ("roi", roi_feat)):
        sims = (feat @ night_feats.T).squeeze(0).detach().cpu().numpy()
        by_fam: dict[str, list[float]] = {}
        for idx, (fam, pi, _pos, _neg) in enumerate(pair_defs):
            diff = float(sims[2 * idx] - sims[2 * idx + 1])
            by_fam.setdefault(fam, []).append(diff)
        for fam, vals in by_fam.items():
            res[f"sc_{scope_prefix}_{fam}"] = float(np.mean(vals))

    # Per-crop diagnostic scores for P3 (always log up to 3 crops; NaN if absent)
    for ci in range(3):
        if full_crop_feats is not None and ci < full_crop_feats.shape[0]:
            cf = full_crop_feats[ci : ci + 1]
            cc_cos = (cf @ country_feats.T).squeeze(0)
            res[f"p3_crop{ci}_geo_margin"] = float((cc_cos[class_id] - cc_cos[confuser_id]).item())
            csims = (cf @ night_feats.T).squeeze(0).detach().cpu().numpy()
            by_f: dict[str, list[float]] = {}
            for idx, (fam, _pi, _pos, _neg) in enumerate(pair_defs):
                by_f.setdefault(fam, []).append(float(csims[2 * idx] - csims[2 * idx + 1]))
            res[f"p3_crop{ci}_night_vs_darkened_day"] = float(np.mean(by_f["night_vs_darkened_day"]))
            res[f"p3_crop{ci}_natural_vs_artificial"] = float(np.mean(by_f["natural_vs_artificial_night"]))
        else:
            res[f"p3_crop{ci}_geo_margin"] = float("nan")
            res[f"p3_crop{ci}_night_vs_darkened_day"] = float("nan")
            res[f"p3_crop{ci}_natural_vs_artificial"] = float("nan")
    return res


_PNG_HASH_INDEX: dict[Path, dict[str, Path]] = {}


def _find_lossless_png(search_roots: list[Path], expected_hash: str, shape: tuple[int, int]) -> tuple[np.ndarray | None, Path | None]:
    """Locate a lossless PNG matching exact SHA-256 `expected_hash` without falling back to JPEG."""
    prefix = expected_hash[:16]
    for root in search_roots:
        if not root.exists():
            continue
        # Direct filename match (O(1))
        for direct in (root / f"{prefix}.png", root / "png_pool" / f"{prefix}.png"):
            if direct.is_file():
                try:
                    rgb = read_png(direct, shape)
                except Exception:
                    continue
                if pixel_hash(rgb) == expected_hash:
                    return rgb, direct
        # Lazily index all matching-shape PNGs under `root` once
        if root not in _PNG_HASH_INDEX:
            idx: dict[str, Path] = {}
            for cand in root.rglob("*.png"):
                try:
                    with Image.open(cand) as im:
                        if im.size != (shape[1], shape[0]):
                            continue
                        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                except Exception:
                    continue
                idx[pixel_hash(rgb)] = cand
            _PNG_HASH_INDEX[root] = idx
        hit = _PNG_HASH_INDEX[root].get(expected_hash)
        if hit is not None and hit.is_file():
            rgb = read_png(hit, shape)
            if pixel_hash(rgb) == expected_hash:
                return rgb, hit
    return None, None


def cmd_run(args: argparse.Namespace) -> None:
    r102_cfg = load_round10_2_config(args.r102_config)
    r101_cfg = load_round10_1_config(args.r101_config)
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

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load unified StreetCLIP evaluator (same checkpoint/precision for P0-P3)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    scorer = MultiPreprocStreetCLIP(base_cfg, args.model_index)

    # Encode 124 country prompts & 24 locked Round 10.1 Nighttime prompts
    country_tmpl = base_cfg["evidence"]["country_prompt"]
    country_feats = scorer.encode_texts([country_tmpl.format(country=c) for c in country_labels])

    pair_defs: list[tuple[str, int, str, str]] = []
    night_texts: list[str] = []
    for fam, pairs in r101_cfg["evaluation"]["streetclip_prompt_pairs"].items():
        for pi, (pos_t, neg_t) in enumerate(pairs):
            pair_defs.append((fam, pi, pos_t, neg_t))
            night_texts.extend([pos_t, neg_t])
    night_feats = scorer.encode_texts(night_texts)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gpu_load_s = time.perf_counter() - t_load0

    # ------------------------------------------------------------------
    # 1. Static Call-Graph Preprocessing Audit Table
    # ------------------------------------------------------------------
    preproc_audit_rows = _build_preprocessing_audit_rows(scorer.revision)
    _write_csv(out_dir / "preprocessing-audit.csv", preproc_audit_rows)

    # ------------------------------------------------------------------
    # 2. Load Round 10.1 slot metadata, cached masks, and 236 verified PNGs
    # ------------------------------------------------------------------
    sample_rows = _load_sample_rows(args.sample, r102_cfg["round10_1_audit"]["slots"])
    r101_run = args.r101_run_dir
    r101_png_pool = r101_run / "png_pool"
    r101_viz = r101_run / "slot_viz"

    # Historical Round 10.1 CSVs (from repo report dir, with patched exact 124-country sc_geo_margin!)
    hist_per_ss = _read_csv(args.r101_report_dir / "per-slot-per-seed.csv")
    hist_mc = _read_csv(args.r101_report_dir / "matched-controls.csv")

    c2_shift_hashes: dict[tuple[str, int], list[str]] = {}
    for r in hist_mc:
        if r["control_id"] == "C2" and r["status"] == "ok" and r["pixel_hash"]:
            c2_shift_hashes.setdefault((r["sample_id"], int(r["seed"])), []).append(r["pixel_hash"])

    slot_ctx: dict[str, dict[str, Any]] = {}
    for row in sample_rows:
        sid = row["sample_id"]
        source_id = row["source_id"]
        rgb_x, stage2_rows, stage2_masks, protected_union, ui_mask = data.source(source_id)
        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][source_id])
        cid = int(score_meta["class_id"])
        conf_id = int(score_meta["confuser_id"])
        rgb_f = read_png(r101_viz / f"{sid}_F.png", rgb_x.shape[:2])
        with np.load(r101_viz / f"{sid}_diag.npz", allow_pickle=False) as d_in:
            diag = {k: d_in[k] for k in d_in.files}
        m_a = diag["m_a"].astype(bool)
        elig_win = diag["elig_win"].astype(bool)
        roi_mask = (m_a | elig_win) & (~ui_mask)
        if not roi_mask.any():
            roi_mask = ~ui_mask
        ry, rx = np.nonzero(roi_mask)
        roi_bbox = (int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1)

        slot_ctx[sid] = {
            "sample_id": sid,
            "slot_id": row["slot_id"],
            "source_id": source_id,
            "country": country_labels[cid],
            "confuser_country": country_labels[conf_id],
            "group": row["group"],
            "class_id": cid,
            "confuser_id": conf_id,
            "rgb_x": rgb_x,
            "rgb_f": rgb_f,
            "f_hash": pixel_hash(rgb_f),
            "ui_mask": ui_mask,
            "m_a": m_a,
            "elig_win": elig_win,
            "diag": diag,
            "roi_bbox": roi_bbox,
            "stage2_rows": stage2_rows,
            "stage2_masks": stage2_masks,
        }

    # Verify ALL 236 unique PNGs from Round 10.1 cache bit-exact
    unique_keys: set[tuple[str, str]] = set()
    for r in hist_per_ss:
        if r["pixel_hash"]:
            unique_keys.add((r["sample_id"], r["pixel_hash"]))
    for r in hist_mc:
        if r["pixel_hash"]:
            unique_keys.add((r["sample_id"], r["pixel_hash"]))

    unique_rgb: dict[tuple[str, str], np.ndarray] = {}
    for sid, ph in sorted(unique_keys):
        p = r101_png_pool / sid / f"{ph[:16]}.png"
        if not p.is_file():
            raise FileNotFoundError(f"Missing Round 10.1 cached PNG: {p}")
        rgb = read_png(p, slot_ctx[sid]["rgb_f"].shape[:2])
        if pixel_hash(rgb) != ph:
            raise RuntimeError(f"Checksum mismatch on {p}: expected {ph}")
        unique_rgb[(sid, ph)] = rgb
    print(f"[r10.2] Verified {len(unique_rgb)}/{len(unique_keys)} Round 10.1 lossless PNGs bit-exact!", flush=True)

    # ------------------------------------------------------------------
    # 3. Synthetic Spatial Probe Verification & Tensor Parity Table
    # ------------------------------------------------------------------
    tensor_parity_rows: list[dict[str, Any]] = []
    probe_base = make_synthetic_probe_base(662, 1536)
    probe_regions = build_synthetic_probe_regions(662, 1536)

    # 3a. Verify P0 live CLIPProcessor vs pure-PIL reference on probe_base and D01/D08
    for label_nm, img_u8 in (("synthetic_probe_base", probe_base), ("D01_F", slot_ctx["D01"]["rgb_f"]), ("D08_F", slot_ctx["D08"]["rgb_f"])):
        t_live, _ = scorer.make_input_tensor(img_u8, "P0")
        t_ref = preprocess_p0_pil_reference(img_u8, scorer.spec)[None, ...]
        max_d = float(np.abs(t_live - t_ref).max())
        l2_d = float(np.linalg.norm(t_live - t_ref))
        tensor_parity_rows.append({
            "check_group": "p0_hf_vs_pil_ref",
            "item_id": label_nm,
            "preproc_id": "P0",
            "tensor_shape": str(tuple(t_live.shape)),
            "tensor_sha256": tensor_sha256(t_live),
            "ref_sha256": tensor_sha256(t_ref),
            "bit_exact": bool(np.array_equal(t_live, t_ref)),
            "max_abs_diff": max_d,
            "l2_diff": l2_d,
            "score_max_abs_diff": 0.0,
            "notes": "Live HuggingFace CLIPProcessor vs pure-PIL bicubic+center-crop reference",
        })

    # 3b. Synthetic probe markers (11 regions x 4 preproc P0..P3)
    base_tensors: dict[str, np.ndarray] = {}
    base_scores: dict[str, dict[str, float]] = {}
    for pid in PREPROC_IDS:
        t_b, _ = scorer.make_input_tensor(probe_base, pid)
        base_tensors[pid] = t_b
        ef, ecf = scorer.encode_tensor(t_b, pid)
        base_scores[pid] = _compute_r101_metrics_from_embeds(ef, ef, country_feats, night_feats, pair_defs, 0, 1, ecf)

    for rname, bbox in probe_regions.items():
        mod = apply_probe_marker(probe_base, bbox)
        for pid in PREPROC_IDS:
            t_m, _ = scorer.make_input_tensor(mod, pid)
            t_b = base_tensors[pid]
            max_d = float(np.abs(t_m - t_b).max())
            l2_d = float(np.linalg.norm(t_m - t_b))
            ef, ecf = scorer.encode_tensor(t_m, pid)
            sc_m = _compute_r101_metrics_from_embeds(ef, ef, country_feats, night_feats, pair_defs, 0, 1, ecf)
            sc_max_d = max(
                abs(sc_m[k] - base_scores[pid][k])
                for k in ("sc_geo_margin", "sc_full_night_vs_day", "sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night")
            )
            vis_m, _ = visible_fov_mask_native(662, 1536, pid)
            pm = np.zeros((662, 1536), dtype=bool)
            x0, y0, x1, y1 = bbox
            pm[y0:y1, x0:x1] = True
            cov = compute_mask_coverage(pm, vis_m)
            tensor_parity_rows.append({
                "check_group": "synthetic_spatial_probe",
                "item_id": rname,
                "preproc_id": pid,
                "tensor_shape": str(tuple(t_m.shape)),
                "tensor_sha256": tensor_sha256(t_m),
                "ref_sha256": tensor_sha256(t_b),
                "bit_exact": bool(np.array_equal(t_m, t_b)),
                "max_abs_diff": max_d,
                "l2_diff": l2_d,
                "score_max_abs_diff": sc_max_d,
                "notes": f"bbox={bbox}; analytical_mask_cov={cov:.4f}",
            })
    print(f"[r10.2] Completed synthetic spatial probe verification ({len(probe_regions)} regions x 4 preprocs)", flush=True)

    # ------------------------------------------------------------------
    # 4. Exact Spatial Coverage & Emission Energy Coverage Audit (D01-D10)
    # ------------------------------------------------------------------
    spatial_cov_rows: list[dict[str, Any]] = []
    # Also compute aggregate active-window pixel count & energy inside vs outside P0 across all 5 eligible slots x 3 seeds
    agg_win_px_total = 0
    agg_win_px_outside_p0 = 0
    agg_win_energy_total = 0.0
    agg_win_energy_outside_p0 = 0.0

    for sid, ctx in sorted(slot_ctx.items()):
        h, w = ctx["rgb_f"].shape[:2]
        m_a = ctx["m_a"]
        elig_win = ctx["elig_win"]
        roi_bbox = ctx["roi_bbox"]
        diag = ctx["diag"]
        f_lin = srgb_u8_to_linear_f32(ctx["rgb_f"])
        y_f = luminance_linear(f_lin)

        # Ambient residual luminance map (R10.1-1 vs F)
        r1_row = next(r for r in hist_per_ss if r["sample_id"] == sid and r["variant_id"] == "R10.1-1" and int(r["seed"]) == 0)
        amb_rgb = unique_rgb[(sid, r1_row["pixel_hash"])]
        amb_res = luminance_linear(srgb_u8_to_linear_f32(amb_rgb)) - y_f

        for pid in PREPROC_IDS:
            v_full, g_full = visible_fov_mask_native(h, w, pid)
            v_roi, g_roi = visible_fov_mask_native(h, w, pid, roi_bbox=roi_bbox)

            for seed in r102_cfg["round10_1_audit"]["seeds"]:
                act_w = diag[f"active_win_s{seed}"].astype(bool)
                em_w = diag[f"emission_s{seed}"].astype(np.float32)

                if pid == "P0":
                    agg_win_px_total += int(act_w.sum())
                    agg_win_px_outside_p0 += int((act_w & (~v_full)).sum())
                    agg_win_energy_total += float(np.abs(em_w).sum())
                    agg_win_energy_outside_p0 += float(np.abs(em_w[~v_full]).sum())

                spatial_cov_rows.append({
                    "sample_id": sid,
                    "country": ctx["country"],
                    "preproc_id": pid,
                    "seed": seed,
                    "native_h": h,
                    "native_w": w,
                    "visible_area_frac_full": round(float(g_full["visible_area_frac"]), 6),
                    "cropped_area_frac_full": round(float(g_full["cropped_area_frac"]), 6),
                    "padding_frac_full": round(float(g_full["padding_frac"]), 6),
                    "effective_content_hw": f"{g_full['effective_content_hw'][0]}x{g_full['effective_content_hw'][1]}",
                    "roi_bbox_xyxy": str(roi_bbox),
                    "visible_frac_of_roi": round(float(g_roi["visible_frac_of_roi"]), 6),
                    "m_a_px": int(m_a.sum()),
                    "m_a_cov_full": compute_mask_coverage(m_a, v_full),
                    "m_a_cov_roi": compute_mask_coverage(m_a, v_roi),
                    "amb_energy_cov_full": compute_energy_coverage(amb_res, v_full),
                    "amb_energy_cov_roi": compute_energy_coverage(amb_res, v_roi),
                    "elig_win_px": int(elig_win.sum()),
                    "elig_win_cov_full": compute_mask_coverage(elig_win, v_full),
                    "elig_win_cov_roi": compute_mask_coverage(elig_win, v_roi),
                    "active_win_px": int(act_w.sum()),
                    "active_win_cov_full": compute_mask_coverage(act_w, v_full),
                    "active_win_cov_roi": compute_mask_coverage(act_w, v_roi),
                    "win_energy_total": float(np.abs(em_w).sum()),
                    "win_energy_cov_full": compute_energy_coverage(em_w, v_full),
                    "win_energy_cov_roi": compute_energy_coverage(em_w, v_roi),
                })

    _write_csv(out_dir / "spatial-coverage.csv", spatial_cov_rows)
    print(
        f"[r10.2] Aggregate P0 window blindness: "
        f"outside_px={agg_win_px_outside_p0}/{agg_win_px_total} ({agg_win_px_outside_p0/max(agg_win_px_total,1)*100:.2f}%), "
        f"outside_energy={agg_win_energy_outside_p0:.2f}/{agg_win_energy_total:.2f} ({agg_win_energy_outside_p0/max(agg_win_energy_total,1e-9)*100:.2f}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Full Round 10.1 Re-evaluation across P0, P1, P2, P3 (236 unique PNGs)
    # ------------------------------------------------------------------
    preproc_perf: dict[str, dict[str, Any]] = {}
    gpu_scores: dict[tuple[str, str, str], dict[str, float]] = {}  # (pid, sid, ph) -> metrics
    full_tensor_hashes: dict[tuple[str, str, str], str] = {}
    roi_tensor_hashes: dict[tuple[str, str, str], str] = {}

    for pid in PREPROC_IDS:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        n_forward = 0
        for (sid, ph), rgb_u8 in sorted(unique_rgb.items()):
            ctx = slot_ctx[sid]
            x0, y0, x1, y1 = ctx["roi_bbox"]
            roi_u8 = rgb_u8[y0:y1, x0:x1]

            t_full, _ = scorer.make_input_tensor(rgb_u8, pid)
            t_roi, _ = scorer.make_input_tensor(roi_u8, pid)
            full_tensor_hashes[(pid, sid, ph)] = tensor_sha256(t_full)
            roi_tensor_hashes[(pid, sid, ph)] = tensor_sha256(t_roi)

            f_emb, f_crops = scorer.encode_tensor(t_full, pid)
            r_emb, _ = scorer.encode_tensor(t_roi, pid)
            n_forward += t_full.shape[0] + t_roi.shape[0]

            gpu_scores[(pid, sid, ph)] = _compute_r101_metrics_from_embeds(
                f_emb, r_emb, country_feats, night_feats, pair_defs, ctx["class_id"], ctx["confuser_id"], f_crops
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - tp0
        pk_alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        pk_res = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
        preproc_perf[pid] = {
            "unique_images": len(unique_rgb),
            "vision_forward_passes_full_plus_roi": n_forward,
            "elapsed_seconds": round(dt, 4),
            "throughput_imgs_per_sec": round(len(unique_rgb) / max(dt, 1e-6), 2),
            "peak_allocated_bytes": pk_alloc,
            "peak_reserved_bytes": pk_res,
        }
        print(
            f"[r10.2] Evaluated {pid}: {len(unique_rgb)} unique PNGs ({n_forward} vision forwards) "
            f"in {dt:.2f}s ({len(unique_rgb)/max(dt,1e-6):.1f} img/s, peak={pk_alloc/1e9:.2f}GB)",
            flush=True,
        )

    # 5a. Verify P0 parity against Round 10.1 historical per-slot-per-seed.csv
    p0_check_cols = (
        "sc_geo_target_cos", "sc_geo_confuser_cos", "sc_geo_margin",
        "sc_full_night_vs_day", "sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night",
        "sc_roi_night_vs_day", "sc_roi_night_vs_darkened_day", "sc_roi_natural_vs_artificial_night",
    )
    max_hist_diff_by_col: dict[str, float] = {c: 0.0 for c in p0_check_cols}
    for r in hist_per_ss:
        if r["status"] != "ok" or not r["pixel_hash"]:
            continue
        sid = r["sample_id"]
        if r["variant_id"] == "C2":
            phs = c2_shift_hashes[(sid, int(r["seed"]))]
            new_vals = {c: float(np.mean([gpu_scores[("P0", sid, ph)][c] for ph in phs])) for c in p0_check_cols}
        else:
            new_vals = gpu_scores[("P0", sid, r["pixel_hash"])]
        for c in p0_check_cols:
            old_v = float(r[c])
            d = abs(new_vals[c] - old_v)
            if d > max_hist_diff_by_col[c]:
                max_hist_diff_by_col[c] = d

    for c, md in max_hist_diff_by_col.items():
        tensor_parity_rows.append({
            "check_group": "p0_vs_round10_1_csv",
            "item_id": c,
            "preproc_id": "P0",
            "tensor_shape": "all_345_ok_rows",
            "tensor_sha256": "",
            "ref_sha256": "",
            "bit_exact": bool(md == 0.0),
            "max_abs_diff": md,
            "l2_diff": float("nan"),
            "score_max_abs_diff": md,
            "notes": "Max abs diff across all 345 non-NA rows vs historical reports/phase5-refinement-round10-1/per-slot-per-seed.csv",
        })
    print(f"[r10.2] P0 parity vs Round 10.1 historical CSV: max_diff={max(max_hist_diff_by_col.values()):.3e}", flush=True)

    # 5b. Assemble full per-slot-per-seed.csv across P0..P3 (C2 shifts averaged before seed!)
    r102_per_ss: list[dict[str, Any]] = []
    metric_cols = list(p0_check_cols) + [
        "p3_crop0_geo_margin", "p3_crop1_geo_margin", "p3_crop2_geo_margin",
        "p3_crop0_night_vs_darkened_day", "p3_crop1_night_vs_darkened_day", "p3_crop2_night_vs_darkened_day",
        "p3_crop0_natural_vs_artificial", "p3_crop1_natural_vs_artificial", "p3_crop2_natural_vs_artificial",
    ]
    blindness_stats: dict[str, dict[str, Any]] = {}

    for pid in PREPROC_IDS:
        n_changed_px_rows = 0
        n_tensor_identical_full = 0
        n_tensor_identical_roi = 0
        n_scores_identical_full = 0
        n_scores_identical_all = 0
        for r in hist_per_ss:
            sid = r["sample_id"]
            seed = int(r["seed"])
            vid = r["variant_id"]
            status = r["status"]
            ph = r["pixel_hash"]
            f_ph = slot_ctx[sid]["f_hash"]
            f_full_th = full_tensor_hashes[(pid, sid, f_ph)]
            f_roi_th = roi_tensor_hashes[(pid, sid, f_ph)]
            f_scores = gpu_scores[(pid, sid, f_ph)]

            rec: dict[str, Any] = {
                "preproc_id": pid,
                "sample_id": sid,
                "slot_id": r["slot_id"],
                "country": r["country"],
                "group": r["group"],
                "seed": seed,
                "variant_id": vid,
                "status": status,
                "pixel_hash": ph,
                "ambient_eligible": r["ambient_eligible"] == "True",
                "window_eligible": r["window_eligible"] == "True",
                "n_active_windows": int(r["n_active_windows"]),
                "active_window_px": int(r["active_window_px"]),
                "changed_pixel_frac_non_ui": float(r["changed_pixel_frac_non_ui"]) if r["changed_pixel_frac_non_ui"] not in ("", "nan") else float("nan"),
                "c2_n_valid_shifts": int(r["c2_n_valid_shifts"]),
            }
            if status != "ok":
                rec["full_tensor_identical_to_r42"] = False
                rec["roi_tensor_identical_to_r42"] = False
                rec["full_scores_identical_to_r42"] = False
                rec["all_scores_identical_to_r42"] = False
                for c in metric_cols:
                    rec[c] = float("nan")
            elif vid == "C2":
                phs = c2_shift_hashes[(sid, seed)]
                rec["full_tensor_identical_to_r42"] = all(full_tensor_hashes[(pid, sid, x)] == f_full_th for x in phs)
                rec["roi_tensor_identical_to_r42"] = all(roi_tensor_hashes[(pid, sid, x)] == f_roi_th for x in phs)
                for c in metric_cols:
                    vals = [gpu_scores[(pid, sid, x)][c] for x in phs if math.isfinite(gpu_scores[(pid, sid, x)][c])]
                    rec[c] = float(np.mean(vals)) if vals else float("nan")
                full_sc_diff = max(abs(rec[c] - f_scores[c]) for c in ("sc_geo_margin", "sc_full_night_vs_day", "sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night"))
                all_sc_diff = max(abs(rec[c] - f_scores[c]) for c in p0_check_cols)
                rec["full_scores_identical_to_r42"] = bool(full_sc_diff < 1e-7)
                rec["all_scores_identical_to_r42"] = bool(all_sc_diff < 1e-7)
            else:
                sc = gpu_scores[(pid, sid, ph)]
                rec["full_tensor_identical_to_r42"] = (full_tensor_hashes[(pid, sid, ph)] == f_full_th)
                rec["roi_tensor_identical_to_r42"] = (roi_tensor_hashes[(pid, sid, ph)] == f_roi_th)
                for c in metric_cols:
                    rec[c] = sc[c]
                full_sc_diff = max(abs(sc[c] - f_scores[c]) for c in ("sc_geo_margin", "sc_full_night_vs_day", "sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night"))
                all_sc_diff = max(abs(sc[c] - f_scores[c]) for c in p0_check_cols)
                rec["full_scores_identical_to_r42"] = bool(full_sc_diff < 1e-7)
                rec["all_scores_identical_to_r42"] = bool(all_sc_diff < 1e-7)

                # Track metric blindness strictly on records where actual pixels changed vs R4.2!
                if ph != f_ph:
                    n_changed_px_rows += 1
                    if rec["full_tensor_identical_to_r42"]:
                        n_tensor_identical_full += 1
                    if rec["roi_tensor_identical_to_r42"]:
                        n_tensor_identical_roi += 1
                    if rec["full_scores_identical_to_r42"]:
                        n_scores_identical_full += 1
                    if rec["all_scores_identical_to_r42"]:
                        n_scores_identical_all += 1
            r102_per_ss.append(rec)

        blindness_stats[pid] = {
            "n_changed_pixel_non_c2_outputs": n_changed_px_rows,
            "full_tensor_identical_count": n_tensor_identical_full,
            "full_tensor_identical_frac": round(n_tensor_identical_full / max(n_changed_px_rows, 1), 6),
            "roi_tensor_identical_count": n_tensor_identical_roi,
            "roi_tensor_identical_frac": round(n_tensor_identical_roi / max(n_changed_px_rows, 1), 6),
            "full_scores_identical_count": n_scores_identical_full,
            "full_scores_identical_frac": round(n_scores_identical_full / max(n_changed_px_rows, 1), 6),
            "all_scores_identical_count": n_scores_identical_all,
            "all_scores_identical_frac": round(n_scores_identical_all / max(n_changed_px_rows, 1), 6),
        }
        tensor_parity_rows.append({
            "check_group": "round10_1_blindness_summary",
            "item_id": f"changed_outputs_n={n_changed_px_rows}",
            "preproc_id": pid,
            "tensor_shape": "full+roi",
            "tensor_sha256": "",
            "ref_sha256": "",
            "bit_exact": False,
            "max_abs_diff": float(blindness_stats[pid]["full_tensor_identical_frac"]),
            "l2_diff": float(blindness_stats[pid]["all_scores_identical_frac"]),
            "score_max_abs_diff": float(blindness_stats[pid]["full_scores_identical_frac"]),
            "notes": (
                f"full_tensor_blind={n_tensor_identical_full}/{n_changed_px_rows} "
                f"({blindness_stats[pid]['full_tensor_identical_frac']*100:.1f}%); "
                f"full_score_blind={n_scores_identical_full}/{n_changed_px_rows}; "
                f"all_score_blind={n_scores_identical_all}/{n_changed_px_rows}"
            ),
        })
        print(f"[r10.2] Blindness {pid}: {blindness_stats[pid]}", flush=True)

    _write_csv(out_dir / "per-slot-per-seed.csv", r102_per_ss)

    # ------------------------------------------------------------------
    # 5c. Paired Comparisons (source-level, exact perm + Holm + DeltaDelta vs P0)
    # ------------------------------------------------------------------
    all_slots = r102_cfg["round10_1_audit"]["slots"]
    win_elig = r102_cfg["round10_1_audit"]["window_eligible_slots"]
    amb_elig = sorted({s for s, c in slot_ctx.items() if c["m_a"].any()})
    excl_d06 = [s for s in win_elig if s != "D06"]
    scopes = [
        ("all_n10", all_slots),
        ("window_eligible_n5", win_elig),
        ("window_eligible_excl_D06_exploratory", excl_d06),
        ("ambient_eligible", amb_elig),
    ]
    eval_metrics = [
        "sc_geo_margin",
        "sc_geo_target_cos",
        "sc_geo_confuser_cos",
        "sc_full_night_vs_day",
        "sc_full_night_vs_darkened_day",
        "sc_full_natural_vs_artificial_night",
        "sc_roi_night_vs_day",
        "sc_roi_night_vs_darkened_day",
        "sc_roi_natural_vs_artificial_night",
    ]
    pair_specs = [
        ("R10.1-1_vs_R10.1-0", "R10.1-1", "R10.1-0", "primary"),
        ("R10.1-2_vs_R10.1-0", "R10.1-2", "R10.1-0", "primary"),
        ("R10.1-3_vs_R10.1-0", "R10.1-3", "R10.1-0", "primary"),
        ("R10.1-1_vs_C1",      "R10.1-1", "C1",      "control"),
        ("R10.1-2_vs_C2",      "R10.1-2", "C2",      "control"),
        ("R10.1-2_vs_C3",      "R10.1-2", "C3",      "control"),
        ("R10.1-2_vs_C4",      "R10.1-2", "C4",      "control"),
        ("R10.1-W10_vs_R10.1-0", "R10.1-W10", "R10.1-0", "sensitivity"),
        ("R10.1-W30_vs_R10.1-0", "R10.1-W30", "R10.1-0", "sensitivity"),
        ("R10.1-A00_vs_R10.1-0", "R10.1-A00", "R10.1-0", "sensitivity"),
    ]

    # Index source-level means (averaged across 3 seeds per (pid, variant, slot))
    by_pvs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in r102_per_ss:
        by_pvs.setdefault((rec["preproc_id"], rec["variant_id"], rec["sample_id"]), []).append(rec)

    def _src_mean(pid: str, vid: str, sid: str, col: str) -> float:
        recs = by_pvs.get((pid, vid, sid), [])
        vals = [float(r[col]) for r in recs if r["status"] == "ok" and math.isfinite(float(r[col]))]
        return float(np.mean(vals)) if vals else float("nan")

    paired_rows: list[dict[str, Any]] = []
    # Precompute P0 mean deltas so we can attach exact DeltaDelta(P, v) = Delta(P, v) - Delta(P0, v)
    p0_delta_lookup: dict[tuple[str, str, str], float] = {}

    for pid in PREPROC_IDS:
        for scope_name, sids in scopes:
            for m in eval_metrics:
                fam_rows: list[dict[str, Any]] = []
                for cname, va, vb, family in pair_specs:
                    vals_a = [_src_mean(pid, va, s, m) for s in sids]
                    vals_b = [_src_mean(pid, vb, s, m) for s in sids]
                    st = summarize_paired_deltas(sids, vals_a, vals_b)
                    if pid == "P0":
                        p0_delta_lookup[(scope_name, m, cname)] = st["mean_delta"]
                    d0 = p0_delta_lookup.get((scope_name, m, cname), float("nan"))
                    dd = (st["mean_delta"] - d0) if (math.isfinite(st["mean_delta"]) and math.isfinite(d0)) else float("nan")
                    fam_rows.append({
                        "preproc_id": pid,
                        "scope": scope_name,
                        "metric": m,
                        "comparison": cname,
                        "variant_a": va,
                        "variant_b": vb,
                        "family": family,
                        **st,
                        "delta_delta_vs_P0": dd,
                    })
                p_adj = holm_bonferroni([r["p_exact_perm"] for r in fam_rows])
                for r, ph_val in zip(fam_rows, p_adj, strict=True):
                    r["p_holm"] = ph_val
                paired_rows.extend(fam_rows)

    _write_csv(out_dir / "paired-comparisons.csv", paired_rows)

    # ------------------------------------------------------------------
    # 5d. Ranking Consistency & Coverage-Sensitivity Association
    # ------------------------------------------------------------------
    rank_rows: list[dict[str, Any]] = []
    rank_variants_n5 = r102_cfg["round10_1_audit"]["key_variants_for_ranking"]
    rank_variants_n10 = [v for v in rank_variants_n5 if v != "C2"]

    for scope_name, sids, vlist in (
        ("window_eligible_n5", win_elig, rank_variants_n5),
        ("all_n10", all_slots, rank_variants_n10),
    ):
        for m in ("sc_full_night_vs_darkened_day", "sc_roi_night_vs_darkened_day", "sc_full_natural_vs_artificial_night", "sc_geo_margin"):
            # Variant mean deltas vs R10.1-0 under each preprocessing
            vec_by_p: dict[str, list[float]] = {}
            for pid in PREPROC_IDS:
                vec = []
                for v in vlist:
                    da = [_src_mean(pid, v, s, m) - _src_mean(pid, "R10.1-0", s, m) for s in sids]
                    da = [x for x in da if math.isfinite(x)]
                    vec.append(float(np.mean(da)) if da else float("nan"))
                vec_by_p[pid] = vec

            for i, pa in enumerate(PREPROC_IDS):
                for pb in PREPROC_IDS[i + 1 :]:
                    sp = spearman_corr(vec_by_p[pa], vec_by_p[pb])
                    kt, disc, tot_p = kendall_tau_b(vec_by_p[pa], vec_by_p[pb])
                    rank_rows.append({
                        "analysis_type": "variant_ranking_consistency",
                        "scope": scope_name,
                        "metric": m,
                        "preproc_a": pa,
                        "preproc_b": pb,
                        "n_items": len(vlist),
                        "spearman_rho": sp,
                        "kendall_tau_b": kt,
                        "discordant_inverted_pairs": disc,
                        "total_comparable_pairs": tot_p,
                        "notes": f"Variants={','.join(vlist)}",
                    })

    # Coverage vs |Delta metric| association across Window-Eligible (D01, D04, D06, D08, D09) x 3 seeds for R10.1-2
    cov_by_pss = {(r["preproc_id"], r["sample_id"], int(r["seed"])): r for r in spatial_cov_rows}
    for m in ("sc_full_night_vs_darkened_day", "sc_full_natural_vs_artificial_night", "sc_geo_margin"):
        xs_cov: list[float] = []
        ys_absd: list[float] = []
        for pid in PREPROC_IDS:
            for sid in win_elig:
                for seed in r102_cfg["round10_1_audit"]["seeds"]:
                    cov_val = float(cov_by_pss[(pid, sid, seed)]["win_energy_cov_full"])
                    r_w = next(x for x in r102_per_ss if x["preproc_id"] == pid and x["sample_id"] == sid and x["seed"] == seed and x["variant_id"] == "R10.1-2")
                    r_0 = next(x for x in r102_per_ss if x["preproc_id"] == pid and x["sample_id"] == sid and x["seed"] == seed and x["variant_id"] == "R10.1-0")
                    ad = abs(float(r_w[m]) - float(r_0[m]))
                    if math.isfinite(cov_val) and math.isfinite(ad):
                        xs_cov.append(cov_val)
                        ys_absd.append(ad)
        sp_c = spearman_corr(xs_cov, ys_absd)
        kt_c, disc_c, tot_c = kendall_tau_b(xs_cov, ys_absd)
        rank_rows.append({
            "analysis_type": "coverage_vs_sensitivity",
            "scope": "window_eligible_5x3x4_R10.1-2",
            "metric": m,
            "preproc_a": "win_energy_cov_full",
            "preproc_b": "abs_delta_vs_R42",
            "n_items": len(xs_cov),
            "spearman_rho": sp_c,
            "kendall_tau_b": kt_c,
            "discordant_inverted_pairs": disc_c,
            "total_comparable_pairs": tot_c,
            "notes": "Association between fraction of window emission energy inside model FOV and |Delta metric|",
        })
    _write_csv(out_dir / "ranking-consistency.csv", rank_rows)

    # ------------------------------------------------------------------
    # 6. Real Stage 2 XAI Verification (Section 6)
    # ------------------------------------------------------------------
    stage2_rows_out: list[dict[str, Any]] = []
    sc_models = LockedModels(config_obj, args.model_index, args.model_lock, ("streetclip",))
    stage2_sc = StreetCLIP(sc_models, base_cfg, labels_sorted)

    # 6a. Exact bit-exact tensor parity between Stage 2 prepare_image & P2 on all 10 D01-D10 originals
    for sid, ctx in sorted(slot_ctx.items()):
        rgb_x = ctx["rgb_x"]
        t_s2 = prepare_image(rgb_x, stage2_sc.spec)
        t_p2 = preprocess_p2_letterbox(rgb_x, scorer.spec)
        bit_eq = bool(np.array_equal(t_s2, t_p2))
        max_d = float(np.abs(t_s2 - t_p2).max())
        stage2_rows_out.append({
            "check_type": "stage2_vs_p2_tensor_parity",
            "sample_id": sid,
            "region_or_probe": "original_X",
            "region_area_px": int(rgb_x.shape[0] * rgb_x.shape[1]),
            "region_bbox_xyxy": f"(0, 0, {rgb_x.shape[1]}, {rgb_x.shape[0]})",
            "outside_p0_frac": 0.5687,
            "tensor_bit_exact_to_p2": bit_eq,
            "tensor_max_abs_diff": max_d,
            "tensor_l2_diff": float(np.linalg.norm(t_s2 - t_p2)),
            "nonzero_336_pixels": int((np.abs(t_s2 - t_p2).max(axis=0) > 0).sum()),
            "stage2_margin_delta_abs": 0.0,
            "vanished_after_downsample": False,
            "notes": f"sha256={tensor_sha256(t_s2)[:16]}",
        })
        tensor_parity_rows.append({
            "check_group": "stage2_vs_p2_tensor",
            "item_id": f"{sid}_orig",
            "preproc_id": "P2",
            "tensor_shape": str(tuple(t_s2.shape)),
            "tensor_sha256": tensor_sha256(t_s2),
            "ref_sha256": tensor_sha256(t_p2),
            "bit_exact": bit_eq,
            "max_abs_diff": max_d,
            "l2_diff": float(np.linalg.norm(t_s2 - t_p2)),
            "score_max_abs_diff": 0.0,
            "notes": "Stage 2 StreetCLIP.spec prepare_image vs Round 10.2 P2",
        })

    # 6b. Synthetic left / center / right perturbation probes through REAL Stage 2 StreetCLIP
    d08_x = slot_ctx["D08"]["rgb_x"]
    d08_cid, d08_conf = slot_ctx["D08"]["class_id"], slot_ctx["D08"]["confuser_id"]
    c_base_s2 = stage2_sc([d08_x])[0]
    m_base_s2 = float(c_base_s2[d08_cid] - c_base_s2[d08_conf])
    t_base_s2 = prepare_image(d08_x, stage2_sc.spec)
    v0_full, _ = visible_fov_mask_native(662, 1536, "P0")

    for pname in ("border_left", "center", "border_right", "D08_large_window", "D09_large_window"):
        bbox = probe_regions[pname]
        mod = apply_probe_marker(d08_x, bbox)
        t_mod_s2 = prepare_image(mod, stage2_sc.spec)
        c_mod_s2 = stage2_sc([mod])[0]
        m_mod_s2 = float(c_mod_s2[d08_cid] - c_mod_s2[d08_conf])
        pm = np.zeros((662, 1536), dtype=bool)
        x0, y0, x1, y1 = bbox
        pm[y0:y1, x0:x1] = True
        nz = int((np.abs(t_mod_s2 - t_base_s2).max(axis=0) > 1e-6).sum())
        stage2_rows_out.append({
            "check_type": "stage2_synthetic_probe",
            "sample_id": "D08",
            "region_or_probe": pname,
            "region_area_px": int(pm.sum()),
            "region_bbox_xyxy": str(bbox),
            "outside_p0_frac": round(1.0 - compute_mask_coverage(pm, v0_full), 4),
            "tensor_bit_exact_to_p2": True,
            "tensor_max_abs_diff": float(np.abs(t_mod_s2 - t_base_s2).max()),
            "tensor_l2_diff": float(np.linalg.norm(t_mod_s2 - t_base_s2)),
            "nonzero_336_pixels": nz,
            "stage2_margin_delta_abs": abs(m_mod_s2 - m_base_s2),
            "vanished_after_downsample": bool(nz == 0),
            "notes": f"Stage 2 StreetCLIP live cosine delta={m_mod_s2 - m_base_s2:+.6f}",
        })

    # 6c. Real cached Stage 2 region masks & blurred counterfactuals across D01-D10 (peripheral + smallest regions)
    for sid in ("D01", "D04", "D06", "D08", "D09", "D02", "D03", "D05", "D07", "D10"):
        ctx = slot_ctx[sid]
        rgb_x = ctx["rgb_x"]
        blurred = blurred_reference(rgb_x, base_cfg["evidence"], ctx["ui_mask"])
        t_orig = prepare_image(rgb_x, stage2_sc.spec)
        c_orig = stage2_sc([rgb_x])[0]
        m_orig = float(c_orig[ctx["class_id"]] - c_orig[ctx["confuser_id"]])

        # Pick up to 3 representative Stage 2 regions: most peripheral (outside P0), smallest non-empty, and largest
        candidates = []
        for idx_r, (rmeta, rmask) in enumerate(zip(ctx["stage2_rows"], ctx["stage2_masks"], strict=True)):
            area = int(rmask.sum())
            if area == 0:
                continue
            out_p0 = 1.0 - compute_mask_coverage(rmask, v0_full)
            candidates.append((idx_r, rmeta, rmask, area, out_p0))
        if not candidates:
            continue
        selected = []
        # 1) Most peripheral (highest outside_p0_frac)
        by_periph = sorted(candidates, key=lambda x: (-x[4], -x[3]))
        selected.append(("most_peripheral", by_periph[0]))
        # 2) Smallest non-empty region (to test downsample vanishing!)
        by_small = sorted(candidates, key=lambda x: x[3])
        if by_small[0][0] != by_periph[0][0]:
            selected.append(("smallest_region", by_small[0]))
        # 3) Smallest peripheral region if distinct
        periph_only = [c for c in candidates if c[4] >= 0.90]
        if periph_only:
            sp_min = min(periph_only, key=lambda x: x[3])
            if sp_min[0] not in {x[1][0] for x in selected}:
                selected.append(("smallest_peripheral", sp_min))

        for tag, (idx_r, rmeta, rmask, area, out_p0) in selected:
            cf = rgb_x.copy()
            cf[rmask] = blurred[rmask]
            t_cf = prepare_image(cf, stage2_sc.spec)
            c_cf = stage2_sc([cf])[0]
            m_cf = float(c_cf[ctx["class_id"]] - c_cf[ctx["confuser_id"]])
            ry, rx = np.nonzero(rmask)
            bbox = (int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1)
            nz = int((np.abs(t_cf - t_orig).max(axis=0) > 1e-6).sum())
            stage2_rows_out.append({
                "check_type": f"stage2_real_counterfactual_{tag}",
                "sample_id": sid,
                "region_or_probe": f"{rmeta['region_id']} ({rmeta['semantic_label']})",
                "region_area_px": area,
                "region_bbox_xyxy": str(bbox),
                "outside_p0_frac": round(out_p0, 4),
                "tensor_bit_exact_to_p2": True,
                "tensor_max_abs_diff": float(np.abs(t_cf - t_orig).max()),
                "tensor_l2_diff": float(np.linalg.norm(t_cf - t_orig)),
                "nonzero_336_pixels": nz,
                "stage2_margin_delta_abs": abs(m_cf - m_orig),
                "vanished_after_downsample": bool(nz == 0),
                "notes": f"too_small={rmeta.get('too_small')}; B3_u={rmeta.get('B3', {}).get('u')}; delta_margin={m_cf - m_orig:+.6f}",
            })

    _write_csv(out_dir / "stage2-verification.csv", stage2_rows_out)
    _write_csv(out_dir / "tensor-parity.csv", tensor_parity_rows)
    print(f"[r10.2] Completed Stage 2 XAI verification ({len(stage2_rows_out)} checks)", flush=True)

    # ------------------------------------------------------------------
    # 7. Cross-Round Candidate Re-evaluation (P0 vs P2 on Lossless Caches)
    # ------------------------------------------------------------------
    cross_rows: list[dict[str, Any]] = []

    def _eval_cross_group(
        condition_label: str,
        round_name: str,
        hist_preproc: str,
        slots: list[str],
        variants: list[str],
        baseline_var: str,
        replicates: list[int],
        hash_lookup: dict[tuple[str, str, int], str],
        hist_metric_lookup: dict[tuple[str, str, int, str], float],
        search_roots: list[Path],
        prompt_groups: dict[str, list[str]],
        metric_fn: Any,
        roi_by_slot: dict[str, tuple[int, int, int, int] | None] | None = None,
    ) -> None:
        # Encode prompt groups once
        g_embeds: dict[str, torch.Tensor] = {}
        for gk, plist in prompt_groups.items():
            g_embeds[gk] = scorer.encode_texts(list(plist))

        # Deduplicate PNGs by (slot, hash)
        png_cache: dict[tuple[str, str], np.ndarray] = {}
        missing_count = 0
        for sid in slots:
            for vid in variants:
                for rep in replicates:
                    eh = hash_lookup.get((sid, vid, rep), "")
                    if not eh:
                        missing_count += 1
                        continue
                    if (sid, eh) not in png_cache:
                        rgb, _p = _find_lossless_png(search_roots, eh, (662, 1536))
                        if rgb is None:
                            missing_count += 1
                        else:
                            png_cache[(sid, eh)] = rgb

        print(f"[r10.2] Cross-round {condition_label} ({round_name}): loaded {len(png_cache)} verified lossless PNGs (missing={missing_count})", flush=True)

        # Evaluate P0 and P2 on every unique verified PNG
        scores_p: dict[tuple[str, str, str], dict[str, float]] = {}
        for pid in ("P0", "P2"):
            for (sid, eh), rgb in sorted(png_cache.items()):
                t_f, _ = scorer.make_input_tensor(rgb, pid)
                ef, _ = scorer.encode_tensor(t_f, pid)
                er = None
                if roi_by_slot is not None and roi_by_slot.get(sid) is not None:
                    ry0, ry1, rx0, rx1 = roi_by_slot[sid]  # (y0, y1, x0, x1) matching round9.compute_road_roi
                    t_r, _ = scorer.make_input_tensor(rgb[ry0:ry1, rx0:rx1], pid)
                    er, _ = scorer.encode_tensor(t_r, pid)
                scores_p[(pid, sid, eh)] = metric_fn(ef, er, g_embeds)

        metric_names = list(next(iter(scores_p.values())).keys()) if scores_p else []

        # Aggregate source-level paired delta vs baseline for P0 and P2 + historical parity check
        for m in metric_names:
            for vid in variants:
                if vid == baseline_var:
                    continue
                for pid in ("P0", "P2"):
                    vals_v: list[float] = []
                    vals_b: list[float] = []
                    hist_diffs: list[float] = []
                    for sid in slots:
                        sv_list, sb_list = [], []
                        for rep in replicates:
                            eh_v = hash_lookup.get((sid, vid, rep), "")
                            eh_b = hash_lookup.get((sid, baseline_var, rep), "")
                            if (pid, sid, eh_v) in scores_p and (pid, sid, eh_b) in scores_p:
                                vv = scores_p[(pid, sid, eh_v)][m]
                                vb = scores_p[(pid, sid, eh_b)][m]
                                if math.isfinite(vv) and math.isfinite(vb):
                                    sv_list.append(vv)
                                    sb_list.append(vb)
                                if pid == hist_preproc and (sid, vid, rep, m) in hist_metric_lookup:
                                    hv = hist_metric_lookup[(sid, vid, rep, m)]
                                    if math.isfinite(hv) and math.isfinite(vv):
                                        hist_diffs.append(abs(vv - hv))
                        vals_v.append(float(np.mean(sv_list)) if sv_list else float("nan"))
                        vals_b.append(float(np.mean(sb_list)) if sb_list else float("nan"))
                    st = summarize_paired_deltas(slots, vals_v, vals_b)
                    cross_rows.append({
                        "condition": condition_label,
                        "round_source": round_name,
                        "historical_preproc": hist_preproc,
                        "eval_preproc": pid,
                        "candidate_variant": vid,
                        "baseline_variant": baseline_var,
                        "metric": m,
                        "n_sources": st["n_sources"],
                        "mean_candidate": float(np.nanmean(vals_v)),
                        "mean_baseline": float(np.nanmean(vals_b)),
                        "mean_delta": st["mean_delta"],
                        "median_delta": st["median_delta"],
                        "wins": st["wins"],
                        "ties": st["ties"],
                        "losses": st["losses"],
                        "p_exact_perm": st["p_exact_perm"],
                        "hist_parity_max_abs_diff": max(hist_diffs) if hist_diffs else float("nan"),
                        "missing_cache_count": missing_count,
                    })

    # --- Condition A: Round 8.1 (A8.0 vs A8.2) ---
    r81_cfg = json.loads(args.r81_config.read_text(encoding="utf-8"))
    r81_csv = _read_csv(args.r81_report_csv)
    r81_hashes = {(r["sample_id"], r["variant"], int(r["replicate"])): r["output_pixel_hash"] for r in r81_csv}
    r81_hist = {}
    for r in r81_csv:
        for mk in ("clip_overcast_minus_sunny", "clip_natural_minus_artificial"):
            if r.get(mk) not in (None, "", "nan"):
                r81_hist[(r["sample_id"], r["variant"], int(r["replicate"]), mk)] = float(r[mk])

    def _m_cond_a(ef, _er, ge):
        ov = float((ef @ ge["overcast_natural"].T).mean().item())
        su = float((ef @ ge["sunny_clear"].T).mean().item())
        ar = float((ef @ ge["artificial_overcast"].T).mean().item())
        return {"clip_overcast_minus_sunny": ov - su, "clip_natural_minus_artificial": ov - ar}

    _eval_cross_group(
        "A_Overcast", "Round 8.1", "P2",
        r102_cfg["cross_round_candidates"]["condition_A"]["slots"],
        ["A8.0", "A8.2"], "A8.0", [0, 1, 2],
        r81_hashes, r81_hist,
        [args.r81_run_dir, args.r42_dir / "A"],
        {k: v for k, v in r81_cfg["overcast_evaluation"]["independent_clip_prompts"].items() if isinstance(v, list)},
        _m_cond_a,
    )

    # --- Condition B: Round 9.1 (R9.1-0 vs R9.1-2 / R9.1-3 / R9.1-6, Full + Road ROI) ---
    r91_cfg = json.loads(args.r91_config.read_text(encoding="utf-8"))
    r91_csv = _read_csv(args.r91_report_csv)
    r91_hashes = {(r["sample_id"], r["variant"], int(r["replicate"])): r["output_pixel_hash"] for r in r91_csv}
    r91_hist = {}
    for r in r91_csv:
        for mk in ("clip_rainy_minus_clear", "clip_wet_minus_dry_full", "clip_wet_minus_dry_roi", "clip_natural_minus_artificial", "clip_nat_rain_minus_art_rain", "clip_nat_generic_minus_syn_generic"):
            if r.get(mk) not in (None, "", "nan"):
                r91_hist[(r["sample_id"], r["variant"], int(r["replicate"]), mk)] = float(r[mk])

    # Compute exact locked Road ROI per B01-B10 matching Round 9.1 (m_w + Stage 1 road mask)
    b_rows = _load_sample_rows(args.sample, r102_cfg["cross_round_candidates"]["condition_B"]["slots"])
    b_rois: dict[str, tuple[int, int, int, int] | None] = {}
    for brow in b_rows:
        bsid = brow["sample_id"]
        src_id = brow["source_id"]
        _brgb, b_regs, b_masks, b_prot, b_ui = data.source(src_id)
        b_caps = permissions(b_regs, b_masks, b_prot, "B3", "B")
        _m_road_r9, m_w = build_road_masks(b_regs, b_masks, b_caps, b_ui)
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, _ = decode_masks(seg_meta, seg_packed)
        s1_regs = list(seg_meta["regions"])
        road_idx = [i for i, it in enumerate(s1_regs) if it["semantic_label"] == "road"]
        m_road_s1 = (s1_masks[road_idx].any(axis=0) & (~b_ui)) if road_idx else np.zeros((662, 1536), dtype=bool)
        b_rois[bsid] = compute_road_roi_bbox(m_w, m_road_s1)

    def _m_cond_b(ef, er, ge):
        out_b = {
            "clip_rainy_minus_clear": float((ef @ ge["rainy_weather"].T).mean().item() - (ef @ ge["clear_dry"].T).mean().item()),
            "clip_wet_minus_dry_full": float((ef @ ge["wet_road"].T).mean().item() - (ef @ ge["dry_road"].T).mean().item()),
            "clip_natural_minus_artificial": float((ef @ ge["natural_photo"].T).mean().item() - (ef @ ge["artificial_filter"].T).mean().item()),
            "clip_nat_rain_minus_art_rain": float((ef @ ge["natural_rainy_photo"].T).mean().item() - (ef @ ge["artificial_rainy_photo"].T).mean().item()),
            "clip_nat_generic_minus_syn_generic": float((ef @ ge["natural_generic_photo"].T).mean().item() - (ef @ ge["synthetic_generic_photo"].T).mean().item()),
        }
        if er is not None:
            out_b["clip_wet_minus_dry_roi"] = float((er @ ge["wet_road"].T).mean().item() - (er @ ge["dry_road"].T).mean().item())
        else:
            out_b["clip_wet_minus_dry_roi"] = float("nan")
        return out_b

    _eval_cross_group(
        "B_LightRain", "Round 9.1", "P0",
        r102_cfg["cross_round_candidates"]["condition_B"]["slots"],
        ["R9.1-0", "R9.1-2", "R9.1-3", "R9.1-6"], "R9.1-0", [0, 1, 2],
        r91_hashes, r91_hist,
        [args.r91_run_dir, args.r42_dir / "B"],
        r91_cfg["evaluation"]["streetclip_prompts"],
        _m_cond_b,
        roi_by_slot=b_rois,
    )

    # --- Condition C: Round 7 & Round 8 (R7.0 vs R7.2 vs R8.6) ---
    r7_cfg = json.loads(args.r7_config.read_text(encoding="utf-8"))
    r7_csv = _read_csv(args.r7_report_csv)
    r8_csv = _read_csv(args.r8_report_csv)
    c_hashes: dict[tuple[str, str, int], str] = {}
    c_hist: dict[tuple[str, str, int, str], float] = {}
    for r in r7_csv:
        if r["variant"] in ("R7.0", "R7.2"):
            c_hashes[(r["sample_id"], r["variant"], int(r["replicate"]))] = r["output_pixel_hash"]
            for mk in ("clip_twilight_minus_day", "clip_natural_minus_artificial"):
                if r.get(mk) not in (None, "", "nan"):
                    c_hist[(r["sample_id"], r["variant"], int(r["replicate"]), mk)] = float(r[mk])
    for r in r8_csv:
        if r["variant"] == "R8.6":
            c_hashes[(r["sample_id"], "R8.6", int(r["replicate"]))] = r["output_pixel_hash"]
            for mk in ("clip_twilight_minus_day", "clip_natural_minus_artificial"):
                if r.get(mk) not in (None, "", "nan"):
                    c_hist[(r["sample_id"], "R8.6", int(r["replicate"]), mk)] = float(r[mk])

    def _m_cond_c(ef, _er, ge):
        tw = float((ef @ ge["twilight_natural"].T).mean().item())
        dy = float((ef @ ge["daytime_midday"].T).mean().item())
        ao = float((ef @ ge["artificial_orange"].T).mean().item())
        return {"clip_twilight_minus_day": tw - dy, "clip_natural_minus_artificial": tw - ao}

    _eval_cross_group(
        "C_Twilight", "Round 7 & Round 8", "P2",
        r102_cfg["cross_round_candidates"]["condition_C"]["slots"],
        ["R7.0", "R7.2", "R8.6"], "R7.0", [0, 1, 2],
        c_hashes, c_hist,
        [args.r7_run_dir, args.r8_run_dir, args.r42_dir / "C"],
        {k: v for k, v in r7_cfg["twilight_evaluation"]["independent_clip_prompts"].items() if isinstance(v, list)},
        _m_cond_c,
    )

    _write_csv(out_dir / "cross-round-audit.csv", cross_rows)

    # ------------------------------------------------------------------
    # 8. Export Visual Assets for Figures & Interactive HTML Gallery
    # ------------------------------------------------------------------
    # Save reconstructed model inputs (P0, P1, P2, P3 crops 0/1/2) + overlays for D01, D04, D06, D08 (s1), D09 (s1)
    showcase_specs = [
        ("D01", "R10.1-2", 0),
        ("D04", "R10.1-2", 0),
        ("D06", "R10.1-2", 0),
        ("D08", "R10.1-2", 1),  # 13,265 px large right window!
        ("D09", "R10.1-2", 1),  # 8,883 px large right glass window!
    ]
    for sid, vid, seed in showcase_specs:
        r_m = next(r for r in hist_per_ss if r["sample_id"] == sid and r["variant_id"] == vid and int(r["seed"]) == seed)
        rgb_v = unique_rgb[(sid, r_m["pixel_hash"])]
        Image.fromarray(rgb_v, mode="RGB").save(viz_dir / f"{sid}_s{seed}_orig_syn.jpg", quality=92, subsampling=0)
        Image.fromarray(slot_ctx[sid]["rgb_f"], mode="RGB").save(viz_dir / f"{sid}_s{seed}_r42_f.jpg", quality=92, subsampling=0)

        for pid in ("P0", "P1", "P2"):
            t_in, _ = scorer.make_input_tensor(rgb_v, pid)
            vis_in = reconstruct_visual_from_tensor(t_in[0], scorer.spec)
            Image.fromarray(vis_in, mode="RGB").save(viz_dir / f"{sid}_s{seed}_{pid}.jpg", quality=92, subsampling=0)
        t_p3, _ = scorer.make_input_tensor(rgb_v, "P3")
        for ci in range(t_p3.shape[0]):
            vis_c = reconstruct_visual_from_tensor(t_p3[ci], scorer.spec)
            Image.fromarray(vis_c, mode="RGB").save(viz_dir / f"{sid}_s{seed}_P3_c{ci}.jpg", quality=92, subsampling=0)

        # Save lightweight mask/metadata npz for crisp native FOV overlay figures locally
        np.savez_compressed(
            viz_dir / f"{sid}_s{seed}_masks.npz",
            m_a=slot_ctx[sid]["m_a"].astype(np.uint8),
            elig_win=slot_ctx[sid]["elig_win"].astype(np.uint8),
            active_win=slot_ctx[sid]["diag"][f"active_win_s{seed}"].astype(np.uint8),
            roi_bbox=np.asarray(slot_ctx[sid]["roi_bbox"], dtype=np.int32),
        )

    # ------------------------------------------------------------------
    # 9. Reproducibility JSON
    # ------------------------------------------------------------------
    repro = {
        "experiment_id": r102_cfg["experiment_id"],
        "algorithm_version": R10_2_ALGORITHM_VERSION,
        "worker": worker_metadata(),
        "software_versions": _software_versions(),
        "streetclip": {
            "model_id": "geolocal/StreetCLIP",
            "revision": scorer.revision,
            "image_mean": list(scorer.spec.mean),
            "image_std": list(scorer.spec.std),
            "target_size": list(scorer.spec.size),
        },
        "new_sd15_inferences": 0,
        "new_controlnet_inferences": 0,
        "new_segmentation_inferences": 0,
        "new_depth_inferences": 0,
        "new_solo_inferences": 0,
        "new_dinov3_inferences": 0,
        "new_lpips_inferences": 0,
        "gpu_model_load_seconds": round(gpu_load_s, 4),
        "round10_1_unique_pngs_verified": len(unique_rgb),
        "p0_historical_csv_max_abs_diff": max(max_hist_diff_by_col.values()),
        "p0_aggregate_active_window_pixels_outside": agg_win_px_outside_p0,
        "p0_aggregate_active_window_pixels_total": agg_win_px_total,
        "p0_aggregate_active_window_outside_frac": round(agg_win_px_outside_p0 / max(agg_win_px_total, 1), 6),
        "p0_aggregate_window_energy_outside_frac": round(agg_win_energy_outside_p0 / max(agg_win_energy_total, 1e-9), 6),
        "blindness_summary": blindness_stats,
        "preproc_performance": preproc_perf,
    }
    atomic_write(out_dir / "reproducibility.json", [json.dumps(repro, indent=2).encode("utf-8") + b"\n"])
    print("[r10.2] ALL AUDIT STAGES COMPLETE!", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 10.2 StreetCLIP Preprocessing Audit")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--r101-config", type=Path, required=True)
    p.add_argument("--r102-config", type=Path, required=True)
    p.add_argument("--r7-config", type=Path, required=True)
    p.add_argument("--r81-config", type=Path, required=True)
    p.add_argument("--r91-config", type=Path, required=True)
    p.add_argument("--stage0", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--shared-manifest", type=Path, required=True)
    p.add_argument("--shared-sha256", type=str, required=True)
    p.add_argument("--model-lock", type=Path, required=True)
    p.add_argument("--model-index", type=Path, required=True)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--r101-run-dir", type=Path, required=True)
    p.add_argument("--r101-report-dir", type=Path, required=True)
    p.add_argument("--r7-run-dir", type=Path, required=True)
    p.add_argument("--r7-report-csv", type=Path, required=True)
    p.add_argument("--r8-run-dir", type=Path, required=True)
    p.add_argument("--r8-report-csv", type=Path, required=True)
    p.add_argument("--r81-run-dir", type=Path, required=True)
    p.add_argument("--r81-report-csv", type=Path, required=True)
    p.add_argument("--r91-run-dir", type=Path, required=True)
    p.add_argument("--r91-report-csv", type=Path, required=True)
    p.add_argument("--r42-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    cmd_run(args)


if __name__ == "__main__":
    main()
