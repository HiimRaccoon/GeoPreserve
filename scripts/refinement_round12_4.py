"""Experimental Phase 5 Round 12.4 Runner & Gallery Builder:
Actual Generation Impact Check (`G0`, `G1`, `G2`, `G3`, `G4`) on Locked Dev-40 (40 slots, max 200 evals),
Section 9 Image-Level Metrics, Section 10 Global Illumination (`S_L=0`) Diagnostic ONLY,
and Section 8 Offline 40-Source 3-Board Interactive HTML Gallery.

STRICTLY keeps Stage 3 R4.2 100% LOCKED (prompts, negative prompts, SD1.5+ControlNet Depth checkpoints,
CFG, Depth scale, exposure gain, strength formula, Neumann smoothing, DPM-Solver++ 50 steps,
Light-aware Compositing, S_L=0, native 1536x662, noise seeds).

Subcommands:
  - run_gpu       : Runs on UIT MIG 18GB (supports `--slot-shard i/n` for parallel speed!).
  - build_gallery : Local/CPU builder creating the offline 40-source 3-Board interactive HTML gallery
                    (Board A Permission, Board B Generation, Board C Sky & Road 1:1 Crops + synced
                    before/after slider + quick variant switching + native zoom).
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

from geocera.config import load_config, resolved_diffusion
from geocera.evidence.regions import ROADS, SKY
from geocera.generation.color import reference
from geocera.generation.composite import light_aware_composite
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.generation.strength import strength_maps
from geocera.metrics.image import Models as CoreImageMetricModels, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.models.diffusion import (
    differential_schedule_steps,
    load_inpainting,
    prepare_differential_inputs,
    propose,
)
from geocera.models.shared_runtime import LockedModels
from geocera.routing_preview import source_routes
from geocera.shared import blob_for, decode_depth

from geocera.experimental.round11_3_1 import apply_post_xai_guard, permission_map_sha256
from geocera.experimental.round11_4 import r42_proposal_identity_key, verify_output_hard_invariants
from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, POS_MARKING_LABELS, R11_9_BOOTSTRAPS, R11_9_SEED
from geocera.experimental.round11_11 import compute_klr_domain_metrics, paired_cluster_bootstrap_delta
from geocera.experimental.round12_1 import analyze_grid_and_permission_boundaries, grid_cut_coordinates
from geocera.experimental.round12_2 import apply_s2_regional_sky_aggregation, apply_s3_spatial_sky_consistency
from geocera.experimental.round12_3 import apply_r2_road_evidence_aggregation, apply_r3_spatial_road_consistency
from geocera.experimental.round12_4 import (
    compute_boundary_gradient_step_attribution,
    compute_global_illumination_sl0_diagnostic,
    compute_road_texture_ratio,
)
from refinement_round11_2 import _read_csv, _save_jpg, _write_csv
from refinement_round11_3_1 import _render_klr_simple
from refinement_round12_1 import _base_keys_for_variant, _load_jsonl, _unpack_bool_2d, _unpack_bool_3d, _unpack_json

R12_4_VARIANTS: tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4")


def _apply_selected_sky(
    sky_cand: str,
    scored_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_u: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
) -> dict[str, Any]:
    if sky_cand == "S2":
        return apply_s2_regional_sky_aggregation(scored_raw, s2_masks, prot_u, post_guard, flags, cond, ev_cfg, agg_mode="wmed_guard", tau_strong=1.5)
    if sky_cand == "S2_wmean":
        return apply_s2_regional_sky_aggregation(scored_raw, s2_masks, prot_u, post_guard, flags, cond, ev_cfg, agg_mode="wmean")
    if sky_cand == "S3":
        return apply_s3_spatial_sky_consistency(scored_raw, s2_masks, prot_u, post_guard, flags, cond, ev_cfg)
    if sky_cand == "S0":
        from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
        cons = apply_conservative_missing_evidence_policy(scored_raw, s2_masks, prot_u, cond)
        return {
            "scored_rows_raw": scored_raw,
            "scored_rows_cons": cons["rows_cons"],
            "caps_pre_guard": cons["caps_b3_cons"],
            "caps_final": apply_post_xai_guard(cons["caps_b3_cons"], post_guard),
        }
    raise ValueError(f"Unsupported sky candidate for R12.4: {sky_cand}")


def _apply_selected_road(
    road_cand: str,
    scored_raw: list[dict[str, Any]],
    s2_masks: np.ndarray,
    prot_u: np.ndarray,
    post_guard: np.ndarray,
    flags: dict[str, Any],
    cond: str,
    ev_cfg: dict[str, Any],
) -> dict[str, Any]:
    if road_cand == "R2":
        return apply_r2_road_evidence_aggregation(scored_raw, s2_masks, prot_u, post_guard, flags, cond, ev_cfg)
    if road_cand == "R3":
        return apply_r3_spatial_road_consistency(scored_raw, s2_masks, prot_u, post_guard, flags, cond, ev_cfg)
    if road_cand == "R0":
        from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
        cons = apply_conservative_missing_evidence_policy(scored_raw, s2_masks, prot_u, cond)
        return {
            "scored_rows_raw": scored_raw,
            "scored_rows_cons": cons["rows_cons"],
            "caps_pre_guard": cons["caps_b3_cons"],
            "caps_final": apply_post_xai_guard(cons["caps_b3_cons"], post_guard),
        }
    raise ValueError(f"Unsupported road candidate for R12.4: {road_cand}")


def _render_semantic_seg_overlay(
    rgb_x: np.ndarray,
    sky: np.ndarray,
    road: np.ndarray,
    sw: np.ndarray,
    bld: np.ndarray,
    veg: np.ndarray,
    veh: np.ndarray,
    s1_mark: np.ndarray,
    u_guard: np.ndarray,
) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.45
    palette = [
        (sky, [56, 189, 248]),
        (road, [250, 204, 21]),
        (sw, [251, 146, 60]),
        (bld, [168, 85, 247]),
        (veg, [34, 197, 94]),
        (veh, [239, 68, 68]),
        (s1_mark, [255, 255, 255]),
        (u_guard, [120, 60, 120]),
    ]
    for m, col in palette:
        if m.any():
            out[m] = 0.45 * out[m] + 0.55 * np.array(col, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_grid_overlay(rgb_x: np.ndarray, caps_g1: np.ndarray, caps_g4: np.ndarray, non_u0: np.ndarray) -> np.ndarray:
    out = (rgb_x.astype(np.float32) * 0.60).astype(np.uint8)
    h, w = out.shape[:2]
    yc, xc = grid_cut_coordinates((h, w), 3)
    # Draw subtle cyan dashed reference lines for 3x3 cuts, bright RED where G1 has cut discontinuity, GREEN where G4 differs!
    for y in yc:
        out[max(0, y - 1):min(h, y + 2), :] = np.array([0, 200, 255], dtype=np.uint8)
        d1 = (caps_g1[y - 1, :] != caps_g1[y, :]) & non_u0[y - 1, :] & non_u0[y, :]
        out[max(0, y - 2):min(h, y + 3), d1] = np.array([255, 50, 50], dtype=np.uint8)
    for x in xc:
        out[:, max(0, x - 1):min(w, x + 2)] = np.array([0, 200, 255], dtype=np.uint8)
        d1 = (caps_g1[:, x - 1] != caps_g1[:, x]) & non_u0[:, x - 1] & non_u0[:, x]
        out[d1, max(0, x - 2):min(w, x + 3)] = np.array([255, 50, 50], dtype=np.uint8)
    return out


def _render_perm_diff(rgb_x: np.ndarray, caps_a: np.ndarray, caps_b: np.ndarray, non_u0: np.ndarray) -> np.ndarray:
    out = rgb_x.astype(np.float32) * 0.35
    up_l = (caps_a == KEEP) & (caps_b == CAP_LIGHT) & non_u0
    up_r = (caps_a != INPAINT) & (caps_b == INPAINT) & non_u0
    dn_k = (caps_a != KEEP) & (caps_b == KEEP) & non_u0
    dn_l = (caps_a == INPAINT) & (caps_b == CAP_LIGHT) & non_u0
    out[up_l] = np.array([0, 220, 255], dtype=np.float32)
    out[up_r] = np.array([40, 240, 90], dtype=np.float32)
    out[dn_k] = np.array([245, 55, 75], dtype=np.float32)
    out[dn_l] = np.array([250, 175, 20], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _crop_native(im: np.ndarray, cx: int, cy: int, size: int = 240) -> np.ndarray:
    h, w = im.shape[:2]
    half = size // 2
    x0 = max(0, min(w - size, cx - half))
    y0 = max(0, min(h - size, cy - half))
    return im[y0 : min(h, y0 + size), x0 : min(w, x0 + size)].copy()


def _masked_lpips_on_roi(metric_models: Any, im_a: np.ndarray, im_b: np.ndarray, mask: np.ndarray) -> float | str:
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) < 256:
        return ""
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return ""
    ca = im_a[y0:y1, x0:x1].copy()
    cb = im_b[y0:y1, x0:x1].copy()
    mc = m[y0:y1, x0:x1]
    # Neutralize pixels outside mask identically in both images so LPIPS isolates ONLY the target region!
    ca[~mc] = 128
    cb[~mc] = 128
    return round(float(metric_models.distance(metric_models.lpips_input(ca), metric_models.lpips_input(cb))), 5)


def cmd_run_gpu(args: argparse.Namespace) -> None:
    import torch

    t_wall0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)

    r42_cfg_obj = load_config(args.r42_config)
    r42_science = r42_cfg_obj.scientific
    ev_cfg = r42_science["evidence"]
    cfg_124 = json.loads(args.r12_4_config.read_text(encoding="utf-8"))
    s1_base = str(cfg_124["selected_stage1_baseline"])
    sky_cand = str(cfg_124["selected_sky_candidate"])
    road_cand = str(cfg_124["selected_road_candidate"])

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    samples_all = sorted(_load_jsonl(args.dev_sample), key=lambda r: str(r["sample_id"]))
    if args.slot_shard:
        sh_i, sh_n = [int(x) for x in args.slot_shard.split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
    else:
        samples = samples_all
    print(f"[r12.4 run_gpu] s1={s1_base} sky={sky_cand} road={road_cand} shard={args.slot_shard or 'ALL'} n={len(samples)}", flush=True)

    r42_par_by_sid = {r["sample_id"]: r for r in _read_csv(args.r42_parity_csv)}
    dev_800_pts = _read_csv(args.r11_7_dir / "blinded-audit-points.csv")
    dev_800_ann = {(r["sample_id"], int(r["point_index"])): r["fine_label"] for r in _read_csv(args.r11_7_dir / "blinded-audit-annotations.csv")}
    dev_800_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pt in dev_800_pts:
        dev_800_by_sid[pt["sample_id"]].append({**pt, "eval_label": dev_800_ann[(pt["sample_id"], int(pt["point_index"]))]})

    art_dir = args.cache_dir / "r11_11_artifacts"
    prop_cache = args.cache_dir / "r12_4_proposals"
    out_dir = Path(args.out_dir)
    assets_dir = out_dir / "assets"
    shard_out_dir = args.cache_dir / "r12_4_slot_results"
    for d in (prop_cache, assets_dir, shard_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    ckey, rkey, mkey, sckey, _ = _base_keys_for_variant(s1_base)
    raw_key = "s2_i1_scored_raw" if s1_base != "I6" else "s2_i6_scored_raw"
    flg_key = "s2_i1_flags" if s1_base != "I6" else "s2_i6_flags"
    prot_key = "prot_union_i1" if s1_base != "I6" else "prot_union_i6"

    # Filter out slots whose result JSON AND gallery assets are already cleanly written (>100 bytes)!
    pending_samples = []
    for srow in samples:
        sid = str(srow["sample_id"])
        j_p = shard_out_dir / f"{sid}.json"
        a_p = assets_dir / sid / "final_G4.jpg"
        if j_p.is_file() and j_p.stat().st_size > 100 and a_p.is_file() and a_p.stat().st_size > 1000:
            continue
        pending_samples.append(srow)
    samples = pending_samples
    print(f"[r12.4 run_gpu] pending_slots={len(samples)} ({[s['sample_id'] for s in samples]})", flush=True)
    if not samples:
        return

    # Lazy-load SD1.5 + ControlNet Depth ONLY if a proposal cache miss actually occurs!
    pipe = None

    def _ensure_pipe() -> Any:
        nonlocal pipe
        if pipe is None:
            models_diff = LockedModels(r42_cfg_obj, args.model_index, args.model_lock, ["inpainting", "controlnet"])
            pipe = load_inpainting(models_diff.assets.paths, r42_science["diffusion"]["scheduler"])
        return pipe

    # Phase A: Generate all Diffusion Proposals + Composites for this shard (saving PNGs & proposals!)
    slot_gen_state: dict[str, dict[str, Any]] = {}
    n_diff_new = n_diff_hit = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for s_idx, srow in enumerate(samples, start=1):
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        cond = str(srow["executed_condition"])
        gain = float(srow["gain"])
        noise_seed = int(srow["noise_seed"])
        depth_sha = str(srow["depth_sha256"])

        rgb_x, bo_rows, bo_masks, prot_u_bo, u0 = data.source(src_id)
        _, _, dep_packed = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(dep_packed)
        norm_depth, _, _ = normalize_depth(depth_raw, r42_science["metrics"]["depth_percentiles"])
        base_t = reference(rgb_x, gain, u0)
        h, w = rgb_x.shape[:2]
        brightness = float(np.median(rgb_x.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000.0

        with np.load(art_dir / f"{sid}.npz", allow_pickle=False) as zp:
            meta = _unpack_json(zp["meta"])
            shape = (h, w)
            u_guard = _unpack_bool_2d(zp["u_guard"], shape)
            non_u0 = ~u_guard
            sky_ref = _unpack_bool_2d(zp["sky_full"], shape)
            road_ref = _unpack_bool_2d(zp["road_full"], shape)
            sw_ref = _unpack_bool_2d(zp["sw_full"], shape)
            bld_ref = _unpack_bool_2d(zp["bld_s1"], shape)
            veg_ref = _unpack_bool_2d(zp["veg_s1"], shape)
            veh_ref = _unpack_bool_2d(zp["veh_s1"], shape)
            m4_dil = _unpack_bool_2d(zp["m4_dil"], shape)
            wf_dil = _unpack_bool_2d(zp["wf_new_dil"], shape)
            s1_mark = m4_dil | (wf_dil if s1_base == "I6" else np.zeros(shape, dtype=bool))
            g3 = _unpack_bool_2d(zp["g3_mask"], shape)
            u_nav = _unpack_bool_2d(zp["u_nav"], shape)
            thin_b0 = _unpack_bool_2d(zp["thin_b0"], shape)
            post_guard = g3 | u_nav | thin_b0
            prot_u_s1 = _unpack_bool_2d(zp[prot_key], shape)
            s2_rows_s1 = _unpack_json(zp[rkey])
            s2_masks_s1 = _unpack_bool_3d(zp[mkey], len(s2_rows_s1), shape)
            scored_raw_s1 = _unpack_json(zp[raw_key])
            scored_cons_s1 = _unpack_json(zp[sckey])
            flags_s1 = _unpack_json(zp[flg_key])
            s3_status = str(meta.get("s3_status_cond", "eligible"))

        # Build exact G0..G4 permission states
        # G0: Production R4.2 baseline (exact core Stage 1 + Stage 2 B3)
        caps_g0 = permissions(bo_rows, bo_masks, prot_u_bo, "B3", cond)
        # G1: Selected Stage 1 + current Stage 2 XAI
        caps_g1_pre = permissions(scored_cons_s1, s2_masks_s1, prot_u_s1, "B3", cond)
        caps_g1 = apply_post_xai_guard(caps_g1_pre, post_guard)
        # G2: G1 + selected Sky improvement ONLY
        res_g2 = _apply_selected_sky(sky_cand, scored_raw_s1, s2_masks_s1, prot_u_s1, post_guard, flags_s1, cond, ev_cfg)
        # G3: G1 + selected Road improvement ONLY
        res_g3 = _apply_selected_road(road_cand, scored_raw_s1, s2_masks_s1, prot_u_s1, post_guard, flags_s1, cond, ev_cfg)
        # G4: G1 + BOTH Sky and Road improvements (apply Road on top of Sky's scored_raw -> non-overlapping classes!)
        res_g4 = _apply_selected_road(road_cand, res_g2["scored_rows_raw"], s2_masks_s1, prot_u_s1, post_guard, flags_s1, cond, ev_cfg)

        var_defs = {
            "G0": (caps_g0, caps_g0, bo_rows, bo_masks, prot_u_bo),
            "G1": (caps_g1, caps_g1_pre, scored_cons_s1, s2_masks_s1, prot_u_s1 | post_guard),
            "G2": (res_g2["caps_final"], res_g2["caps_pre_guard"], res_g2["scored_rows_cons"], s2_masks_s1, prot_u_s1 | post_guard),
            "G3": (res_g3["caps_final"], res_g3["caps_pre_guard"], res_g3["scored_rows_cons"], s2_masks_s1, prot_u_s1 | post_guard),
            "G4": (res_g4["caps_final"], res_g4["caps_pre_guard"], res_g4["scored_rows_cons"], s2_masks_s1, prot_u_s1 | post_guard),
        }

        diff_cfg = resolved_diffusion(r42_science, cond)
        cond_cfg = diff_cfg["conditions"][cond]
        slot_v_data: dict[str, dict[str, Any]] = {}

        for vk in R12_4_VARIANTS:
            vcaps, vcaps_pre, vrows, vmasks, vprot = var_defs[vk]
            vrows_det = [{**r, "detector_score": float(r.get("detector_score", 0.5))} for r in vrows]
            v_owners = light_owners(vrows_det, vmasks, vcaps, "B3", cond)
            _, s_smooth, _ = strength_maps(vcaps, vrows_det, vmasks, "B3", cond, r42_science["generation"])
            _, core_feas = source_routes(vrows_det, vmasks, vprot, brightness, r42_science, "B3")
            cond_feasible = (cond in core_feas)
            # Honor S3 routing-only for G1-G4: never force diffusion on Exposure-Only slots!
            route_eligible = cond_feasible if vk == "G0" else (cond_feasible and s3_status != "ineligible")

            pkey, shash, _ = r42_proposal_identity_key(
                r42_science, method="B3", condition=cond, gain=gain, noise_seed=noise_seed,
                depth_sha256=depth_sha, base_rgb=base_t, smoothed_strength=s_smooth, model_lock_hash=data.model_hash,
            )
            p_path = prop_cache / f"{pkey}.npz"
            alt_p_path = Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_4_work/cache/proposals") / f"{pkey}.npz"

            if not route_eligible:
                # Exposure-Only fallback: DO NOT force diffusion!
                proposal = (base_t.astype(np.float32) / 255.0)
                obs = {"active_steps": 0, "route": "exposure_only"}
                out_rgb = base_t.copy()
                prop_cache_hit = True
            else:
                src_p_path = p_path if p_path.is_file() else (alt_p_path if alt_p_path.is_file() else None)
                if src_p_path is not None:
                    with np.load(src_p_path, allow_pickle=False) as zp_p:
                        proposal = zp_p["image"].astype(np.float32)
                        obs = json.loads(zp_p["observed"].tobytes().decode("utf-8"))
                    n_diff_hit += 1
                    prop_cache_hit = True
                else:
                    if float(s_smooth.max()) <= 1e-5:
                        proposal = (base_t.astype(np.float32) / 255.0)
                        obs = {"active_steps": 0, "differential": True, "s_top": 0.0}
                    else:
                        inputs, padded_s = prepare_differential_inputs(base_t, s_smooth, np.repeat(norm_depth[..., None], 3, axis=2))
                        raw_p, obs = propose(_ensure_pipe(), inputs, diff_cfg, cond_cfg, noise_seed, padded_strength=padded_s)
                        proposal = raw_p[:h, :w].astype(np.float32)
                    tmp_p = p_path.with_suffix(f".tmp.{os.getpid()}.npz")
                    np.savez_compressed(tmp_p, image=proposal, observed=np.frombuffer(json.dumps(obs).encode("utf-8"), dtype=np.uint8))
                    os.replace(tmp_p, p_path)
                    n_diff_new += 1
                    prop_cache_hit = False

                if int(obs.get("active_steps", 0)) == 0:
                    out_rgb = base_t.copy()
                else:
                    out_rgb, _ = light_aware_composite(
                        base_t, proposal, vcaps, v_owners, r42_science,
                        regions=vrows_det, masks=vmasks,
                        grid_feather_radius=r42_science["generation"]["grid_feather_px"],
                    )

            # Verify hard Keep & UI invariants!
            inv = verify_output_hard_invariants(out_rgb, base_t, rgb_x, vcaps, u0)
            assert inv["invariants_pass"], f"Hard invariant failed on {sid} {vk}: {inv}"
            prop_u8 = np.clip(np.rint(proposal * 255.0), 0, 255).astype(np.uint8)

            slot_v_data[vk] = {
                "caps": vcaps, "caps_pre": vcaps_pre, "rows": vrows_det, "masks": vmasks,
                "s_smooth": s_smooth, "prop_u8": prop_u8, "final_u8": out_rgb,
                "active_steps": int(obs.get("active_steps", 0)),
                "route_eligible": bool(route_eligible),
                "core_cond_feasible": bool(cond_feasible),
                "prop_cache_hit": bool(prop_cache_hit),
                "pixel_hash": pixel_hash(out_rgb),
                "keep_error": float(inv["keep_pixel_error"]),
                "ui_exact": bool(inv["ui_byte_error"] == 0),
            }

        slot_gen_state[sid] = {
            "srow": srow, "meta": meta, "rgb_x": rgb_x, "base_t": base_t, "depth_raw": depth_raw,
            "u0": u0, "u_guard": u_guard, "non_u0": non_u0,
            "sky_ref": sky_ref, "road_ref": road_ref, "sw_ref": sw_ref,
            "bld_ref": bld_ref, "veg_ref": veg_ref, "veh_ref": veh_ref, "s1_mark": s1_mark,
            "s3_status": s3_status, "v": slot_v_data,
        }
        print(f"[r12.4 gen] {s_idx}/{len(samples)} ({sid}) new={n_diff_new} hits={n_diff_hit} G0_R42_exact={slot_v_data['G0']['pixel_hash']==r42_par_by_sid.get(sid,{}).get('published_pixel_hash','')}", flush=True)

    diff_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    if pipe is not None:
        del pipe
        pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase B: Stage 4 Metrics (LPIPS, DINOv3, Depth Consistency, Sky/Road LPIPS, Section 10 Global Illumination, Gallery Assets!)
    m_args = SimpleNamespace(
        config=args.r42_config, model_lock=args.model_lock,
        model_index=args.model_index, torch_index=args.torch_index,
    )
    metric_models = CoreImageMetricModels(m_args)

    for sid, st in slot_gen_state.items():
        srow = st["srow"]
        cond = str(srow["executed_condition"])
        rgb_x, base_t, depth_raw = st["rgb_x"], st["base_t"], st["depth_raw"]
        non_u0, sky_ref, road_ref = st["non_u0"], st["sky_ref"], st["road_ref"]
        bld_ref, veg_ref = st["bld_ref"], st["veg_ref"]
        h, w = rgb_x.shape[:2]

        dino_orig = unit_vectors(metric_models.dino([rgb_x])[0])
        lp_x_t = metric_models.lpips_input(rgb_x)
        lp_t_t = metric_models.lpips_input(base_t)
        g0_fin = st["v"]["G0"]["final_u8"]
        lp_g0_t = metric_models.lpips_input(g0_fin)

        # Locate exact horizontal/vertical artificial grid boundary pixels of G1 for paired 5-way attribution!
        yc, xc = grid_cut_coordinates((h, w), 3)
        c1 = st["v"]["G1"]["caps"]
        edges_h = [(y, (c1[y - 1, :] != c1[y, :]) & non_u0[y - 1, :] & non_u0[y, :] & (sky_ref[y - 1, :] | road_ref[y - 1, :])) for y in yc]
        edges_v = [(x, (c1[:, x - 1] != c1[:, x]) & non_u0[:, x - 1] & non_u0[:, x] & (sky_ref[:, x - 1] | road_ref[:, x - 1])) for x in xc]

        # Pick deterministic 1:1 crop centers for Board C (Sky @ strongest grid cut; Road @ marking/road centroid!)
        sky_cx, sky_cy = w // 2, yc[0]
        best_run = 0
        for y in yc:
            m1 = (c1[y - 1, :] != c1[y, :]) & sky_ref[y - 1, :] & sky_ref[y, :] & non_u0[y - 1, :] & non_u0[y, :]
            if int(m1.sum()) > best_run:
                best_run = int(m1.sum())
                xs = np.flatnonzero(m1)
                sky_cx, sky_cy = int(np.median(xs)), y
        for x in xc:
            m1 = (c1[:, x - 1] != c1[:, x]) & sky_ref[:, x - 1] & sky_ref[:, x] & non_u0[:, x - 1] & non_u0[:, x]
            if int(m1.sum()) > best_run:
                best_run = int(m1.sum())
                ys = np.flatnonzero(m1)
                sky_cx, sky_cy = x, int(np.median(ys))
        if best_run == 0 and sky_ref.any():
            ys, xs = np.nonzero(sky_ref & non_u0)
            sky_cx, sky_cy = int(np.median(xs)), int(np.median(ys))

        mk_in_rd = st["s1_mark"] & road_ref & non_u0
        if mk_in_rd.any():
            ys, xs = np.nonzero(mk_in_rd)
            rd_cx, rd_cy = int(np.median(xs)), int(np.median(ys))
        elif (road_ref & non_u0).any():
            ys, xs = np.nonzero(road_ref & non_u0)
            rd_cx, rd_cy = int(np.median(xs)), int(np.median(ys))
        else:
            rd_cx, rd_cy = w // 2, int(h * 0.78)

        # Save gallery images for this slot!
        sd_a = assets_dir / sid
        sd_a.mkdir(parents=True, exist_ok=True)
        _save_jpg(sd_a / "orig.jpg", rgb_x, quality=92)
        _save_jpg(sd_a / "T.jpg", base_t, quality=92)
        _save_jpg(sd_a / "sem_seg.jpg", _render_semantic_seg_overlay(rgb_x, sky_ref, road_ref, st["sw_ref"], bld_ref, veg_ref, st["veh_ref"], st["s1_mark"], st["u_guard"]), quality=88)
        _save_jpg(sd_a / "grid_overlay.jpg", _render_grid_overlay(rgb_x, st["v"]["G1"]["caps"], st["v"]["G4"]["caps"], non_u0), quality=88)
        _save_jpg(sd_a / "perm_diff_G1_to_G4.jpg", _render_perm_diff(rgb_x, st["v"]["G1"]["caps"], st["v"]["G4"]["caps"], non_u0), quality=88)
        _save_jpg(sd_a / "perm_diff_G0_to_G4.jpg", _render_perm_diff(rgb_x, st["v"]["G0"]["caps"], st["v"]["G4"]["caps"], non_u0), quality=88)
        Image.fromarray(_crop_native(rgb_x, sky_cx, sky_cy, 240)).save(sd_a / "crop_sky_orig.png")
        Image.fromarray(_crop_native(base_t, sky_cx, sky_cy, 240)).save(sd_a / "crop_sky_T.png")
        Image.fromarray(_crop_native(rgb_x, rd_cx, rd_cy, 240)).save(sd_a / "crop_road_orig.png")
        Image.fromarray(_crop_native(base_t, rd_cx, rd_cy, 240)).save(sd_a / "crop_road_T.png")

        slot_metrics_list: list[dict[str, Any]] = []
        slot_illum_list: list[dict[str, Any]] = []

        for vk in R12_4_VARIANTS:
            vd = st["v"][vk]
            fin = vd["final_u8"]
            prop = vd["prop_u8"]
            vcaps = vd["caps"]

            _save_jpg(sd_a / f"perm_{vk}.jpg", _render_klr_simple(rgb_x, vcaps, st["u_guard"]), quality=88)
            _save_jpg(sd_a / f"prop_{vk}.jpg", prop, quality=92)
            _save_jpg(sd_a / f"final_{vk}.jpg", fin, quality=92)
            Image.fromarray(_crop_native(fin, sky_cx, sky_cy, 240)).save(sd_a / f"crop_sky_final_{vk}.png")
            Image.fromarray(_crop_native(prop, sky_cx, sky_cy, 240)).save(sd_a / f"crop_sky_prop_{vk}.png")
            Image.fromarray(_crop_native(fin, rd_cx, rd_cy, 240)).save(sd_a / f"crop_road_final_{vk}.png")
            Image.fromarray(_crop_native(prop, rd_cx, rd_cy, 240)).save(sd_a / f"crop_road_prop_{vk}.png")

            lp_fin_t = metric_models.lpips_input(fin)
            lp_prop_t = metric_models.lpips_input(prop)
            lp_os = float(metric_models.distance(lp_x_t, lp_fin_t))
            lp_ts = float(metric_models.distance(lp_t_t, lp_fin_t))
            lp_ps = float(metric_models.distance(lp_prop_t, lp_fin_t))
            lp_g0 = 0.0 if vk == "G0" else float(metric_models.distance(lp_g0_t, lp_fin_t))
            dino_syn = unit_vectors(metric_models.dino([fin])[0])
            dino_cos = float(np.clip(np.dot(dino_orig, dino_syn), -1.0, 1.0))
            dep_syn, _ = metric_models.depth(fin)
            dc_val, _ = depth_consistency(depth_raw, dep_syn, ~st["u0"], r42_science["metrics"]["depth_percentiles"])
            dep_cons = float(dc_val) if dc_val is not None else float("nan")

            sky_lp = _masked_lpips_on_roi(metric_models, base_t, fin, sky_ref & non_u0)
            rd_lp = _masked_lpips_on_roi(metric_models, base_t, fin, road_ref & non_u0)
            sky_l1 = round(float(np.abs(fin.astype(np.float32) - base_t.astype(np.float32))[sky_ref & non_u0].mean()), 3) if (sky_ref & non_u0).any() else ""
            rd_l1 = round(float(np.abs(fin.astype(np.float32) - base_t.astype(np.float32))[road_ref & non_u0].mean()), 3) if (road_ref & non_u0).any() else ""

            gl = compute_klr_domain_metrics(vcaps, non_u0)
            sk_m = compute_klr_domain_metrics(vcaps, sky_ref & non_u0)
            rd_m = compute_klr_domain_metrics(vcaps, road_ref & non_u0)
            gd = analyze_grid_and_permission_boundaries(
                vcaps, vd["caps_pre"], non_u0, sky_ref, road_ref, vd["rows"], vd["masks"], vd["rows"], cond, grid=3
            )
            bnd_att = compute_boundary_gradient_step_attribution(rgb_x, base_t, prop, fin, edges_h, edges_v)
            rd_tex = compute_road_texture_ratio(rgb_x, fin, road_ref & non_u0)

            # Geographic protection regression on Dev-40 800 R11.7 points
            n_crit_k = n_crit_tot = n_crit_r = 0
            for pt in dev_800_by_sid[sid]:
                if pt["eval_label"] in CRITICAL_GEO_LABELS:
                    n_crit_tot += 1
                    c_pt = int(vcaps[int(pt["y"]), int(pt["x"])])
                    if c_pt == KEEP:
                        n_crit_k += 1
                    elif c_pt == INPAINT:
                        n_crit_r += 1

            slot_metrics_list.append({
                "sample_id": sid,
                "source_id": str(srow["source_id"]),
                "country": st["meta"]["country"],
                "group": st["meta"]["group"],
                "condition": cond,
                "variant": vk,
                "route_eligible": vd["route_eligible"],
                "core_cond_feasible": vd["core_cond_feasible"],
                "s3_status": st["s3_status"],
                "active_steps": vd["active_steps"],
                "prop_cache_hit": vd["prop_cache_hit"],
                "pixel_hash": vd["pixel_hash"],
                "g0_r42_bit_exact": (vd["pixel_hash"] == r42_par_by_sid.get(sid, {}).get("published_pixel_hash", "")) if vk == "G0" else "",
                "lpips_orig_syn": round(lp_os, 5),
                "lpips_T_syn": round(lp_ts, 5),
                "lpips_prop_syn": round(lp_ps, 5),
                "lpips_G0_var": round(lp_g0, 5),
                "dinov3_cos": round(dino_cos, 5),
                "depth_consistency": round(dep_cons, 5),
                "keep_pixel_error": round(vd["keep_error"], 6),
                "ui_exact": vd["ui_exact"],
                "global_K_pct": gl["keep_pct"],
                "global_L_pct": gl["light_pct"],
                "global_R_pct": gl["inpaint_pct"],
                "global_E_pct": gl["editable_pct"],
                "sky_R_pct": sk_m["inpaint_pct"],
                "road_E_pct": rd_m["editable_pct"],
                "road_R_pct": rd_m["inpaint_pct"],
                "sky_lpips_vs_T": sky_lp,
                "road_lpips_vs_T": rd_lp,
                "sky_l1_vs_T_u8": sky_l1,
                "road_l1_vs_T_u8": rd_l1,
                "artificial_grid_px": gd["artificial_grid_boundary_length_px"],
                "artificial_grid_sky_px": gd["artificial_grid_sky_px"],
                "artificial_grid_road_px": gd["artificial_grid_road_px"],
                "bnd_jump_orig": bnd_att["jump_orig"],
                "bnd_jump_T": bnd_att["jump_T"],
                "bnd_jump_prop": bnd_att["jump_prop"],
                "bnd_jump_final": bnd_att["jump_final"],
                "bnd_excess_final_over_T": bnd_att["excess_final_over_T"],
                "bnd_compositing_delta": bnd_att["compositing_jump_delta"],
                "road_texture_ratio": rd_tex,
                "dev800_crit_pts": n_crit_tot,
                "dev800_crit_keep": n_crit_k,
                "dev800_crit_inpaint": n_crit_r,
                "sky_crop_center": f"({sky_cx},{sky_cy})",
                "road_crop_center": f"({rd_cx},{rd_cy})",
            })

            # Section 10 — Global Illumination (`S_L=0`) Diagnostic ONLY!
            illum = compute_global_illumination_sl0_diagnostic(
                rgb_x, base_t, fin, vcaps, sky_ref, road_ref, bld_ref, veg_ref, non_u0
            )
            slot_illum_list.append({
                "sample_id": sid, "country": st["meta"]["country"], "condition": cond,
                "variant": vk, "route_eligible": vd["route_eligible"], **illum,
            })

        # Persist per-slot result JSON for clean multi-shard merge!
        (shard_out_dir / f"{sid}.json").write_text(
            json.dumps({"metrics": slot_metrics_list, "illum": slot_illum_list}, indent=2),
            encoding="utf-8",
        )

    print(f"[r12.4 run_gpu] FINISHED shard {args.slot_shard or 'ALL'} in {time.perf_counter()-t_wall0:.1f}s | diff_vram={diff_vram_gb:.2f}GB | new={n_diff_new} hits={n_diff_hit}", flush=True)


def cmd_merge_and_gallery(args: argparse.Namespace) -> None:
    """Merge all 40 Dev-40 slot JSONs, compute full + common-eligible tables & build 40-source 3-board HTML gallery."""
    shard_out_dir = args.cache_dir / "r12_4_slot_results"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_all = sorted(_load_jsonl(args.dev_sample), key=lambda r: str(r["sample_id"]))

    all_metrics: list[dict[str, Any]] = []
    all_illum: list[dict[str, Any]] = []
    for srow in samples_all:
        sid = str(srow["sample_id"])
        p_j = shard_out_dir / f"{sid}.json"
        assert p_j.is_file(), f"Missing R12.4 slot result: {p_j}"
        d = json.loads(p_j.read_text(encoding="utf-8"))
        all_metrics.extend(d["metrics"])
        all_illum.extend(d["illum"])

    _write_csv(out_dir / "per-slot-generation-metrics.csv", all_metrics)
    _write_csv(out_dir / "global-illumination-sl0-diagnostic.csv", all_illum)

    # Identify paired common-eligible subset (slots where ALL 5 variants G0..G4 were diffusion-eligible!)
    by_sv = {(r["sample_id"], r["variant"]): r for r in all_metrics}
    all_sids = [str(s["sample_id"]) for s in samples_all]
    common_elig_sids = [
        sid for sid in all_sids
        if all(bool(by_sv[(sid, v)]["route_eligible"]) for v in R12_4_VARIANTS)
    ]

    # Per-condition + overall summaries for BOTH Full Locked 40 AND Paired Common-Eligible subset!
    cond_rows: list[dict[str, Any]] = []
    metric_cols = (
        "lpips_orig_syn", "lpips_T_syn", "lpips_prop_syn", "lpips_G0_var",
        "dinov3_cos", "depth_consistency", "keep_pixel_error",
        "global_K_pct", "global_L_pct", "global_R_pct", "global_E_pct",
        "sky_R_pct", "road_E_pct", "road_R_pct",
        "sky_lpips_vs_T", "road_lpips_vs_T", "artificial_grid_px",
        "bnd_excess_final_over_T", "road_texture_ratio",
    )
    for cohort_lbl, s_list in (("Full_Locked_40", all_sids), ("Paired_Common_Eligible", common_elig_sids)):
        for cond_lbl in ("ALL", "A", "B", "C", "D"):
            for vk in R12_4_VARIANTS:
                sub = [
                    by_sv[(sid, vk)] for sid in s_list
                    if cond_lbl == "ALL" or by_sv[(sid, vk)]["condition"] == cond_lbl
                ]
                rec: dict[str, Any] = {"cohort": cohort_lbl, "condition": cond_lbl, "variant": vk, "n": len(sub)}
                for col in metric_cols:
                    vals = [float(r[col]) for r in sub if r[col] != "" and r[col] is not None and math.isfinite(float(r[col]))]
                    rec[f"{col}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
                    rec[f"{col}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else ""
                cond_rows.append(rec)
    _write_csv(out_dir / "per-condition-summary.csv", cond_rows)

    # Paired bootstrap deltas (G1-G0, G2-G1, G3-G1, G4-G1, G4-G0)
    paired_rows: list[dict[str, Any]] = []
    for cohort_lbl, s_list in (("Full_Locked_40", all_sids), ("Paired_Common_Eligible", common_elig_sids)):
        for va, vb in (("G1", "G0"), ("G2", "G1"), ("G3", "G1"), ("G4", "G1"), ("G4", "G0")):
            for col in ("lpips_orig_syn", "lpips_T_syn", "dinov3_cos", "depth_consistency", "sky_lpips_vs_T", "road_lpips_vs_T", "artificial_grid_px", "bnd_excess_final_over_T", "road_texture_ratio"):
                xs_a, xs_b, cl = [], [], []
                for sid in s_list:
                    ra, rb = by_sv[(sid, va)], by_sv[(sid, vb)]
                    if ra[col] != "" and rb[col] != "":
                        xs_a.append(float(ra[col])); xs_b.append(float(rb[col])); cl.append(sid)
                if not xs_a:
                    continue
                d = np.asarray(xs_a) - np.asarray(xs_b)
                bt = paired_cluster_bootstrap_delta(d, cl, n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED)
                paired_rows.append({
                    "cohort": cohort_lbl, "comparison": f"{va} - {vb}", "metric": col, "n": len(d),
                    "mean_a": round(float(np.mean(xs_a)), 4), "mean_b": round(float(np.mean(xs_b)), 4),
                    "delta_mean": round(float(np.mean(d)), 4),
                    "ci95_lo": round(float(bt["ci95_lo"]), 4), "ci95_hi": round(float(bt["ci95_hi"]), 4),
                })
    _write_csv(out_dir / "paired-generation-deltas.csv", paired_rows)

    # Build offline interactive 3-Board HTML Gallery (with optional visual-review.csv joined if present!)
    build_offline_gallery_html(out_dir, all_sids, by_sv, all_illum)

    summary = {
        "n_slots_total": len(all_sids),
        "n_paired_common_eligible": len(common_elig_sids),
        "ineligible_slots_by_variant": {
            v: [sid for sid in all_sids if not bool(by_sv[(sid, v)]["route_eligible"])]
            for v in R12_4_VARIANTS
        },
        "g0_r42_parity_matches": sum(1 for sid in all_sids if by_sv[(sid, "G0")]["g0_r42_bit_exact"] is True),
        "max_keep_pixel_error": max(float(r["keep_pixel_error"]) for r in all_metrics),
        "all_ui_exact": all(bool(r["ui_exact"]) for r in all_metrics),
    }
    (out_dir / "round12-4-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r12.4 merge] DONE", json.dumps(summary, indent=2), flush=True)


def build_offline_gallery_html(
    out_dir: Path,
    all_sids: list[str],
    by_sv: dict[tuple[str, str], dict[str, Any]],
    all_illum: list[dict[str, Any]],
    visual_reviews: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Build 100% offline, zero-CDN 40-source 3-Board Interactive HTML Gallery (Board A, B, C + synced slider!)."""
    illum_by_sv = {(r["sample_id"], r["variant"]): r for r in all_illum}
    rev_map = visual_reviews or {}
    if not rev_map and (out_dir / "visual-review-40.csv").is_file():
        for r in _read_csv(out_dir / "visual-review-40.csv"):
            rev_map[r["sample_id"]] = r

    slot_records = []
    for sid in all_sids:
        r0 = by_sv[(sid, "G0")]
        v_metrics = {v: by_sv[(sid, v)] for v in R12_4_VARIANTS}
        v_illum = {v: illum_by_sv.get((sid, v), {}) for v in R12_4_VARIANTS}
        rv = rev_map.get(sid, {})
        slot_records.append({
            "sample_id": sid,
            "country": r0["country"],
            "group": r0["group"],
            "condition": r0["condition"],
            "s3_status": r0["s3_status"],
            "rating": rv.get("rating", "PENDING_REVIEW"),
            "review_vi": rv.get("review_vi", ""),
            "artifact_source": rv.get("artifact_attribution", ""),
            "metrics": {
                v: {
                    "elig": bool(v_metrics[v]["route_eligible"]),
                    "lpips_os": v_metrics[v]["lpips_orig_syn"],
                    "lpips_ts": v_metrics[v]["lpips_T_syn"],
                    "dino": v_metrics[v]["dinov3_cos"],
                    "depth": v_metrics[v]["depth_consistency"],
                    "keep_err": v_metrics[v]["keep_pixel_error"],
                    "art_grid": v_metrics[v]["artificial_grid_px"],
                    "rd_tex": v_metrics[v]["road_texture_ratio"],
                    "E_pct": v_metrics[v]["global_E_pct"],
                    "R_pct": v_metrics[v]["global_R_pct"],
                    "l_mae_T": v_illum[v].get("light_mae_vs_T_u8", ""),
                    "sky_l_drift": v_illum[v].get("luma_drift_sky_vs_light", ""),
                }
                for v in R12_4_VARIANTS
            },
        })

    data_json = json.dumps(slot_records, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>GeoCERA Round 12.4 — Interactive 40-Source 3-Board Generation Gallery (G0–G4)</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:16px 22px}}
h1,h2,h3{{color:#f8fafc;margin:0 0 8px}} a{{color:#38bdf8}}
.bar{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#1e293b;padding:10px 14px;border-radius:10px;position:sticky;top:0;z-index:20;border:1px solid #334155;margin-bottom:14px}}
select,button,input[type=range]{{background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:6px 10px;font-size:13px}}
button{{cursor:pointer;background:#2563eb;border-color:#3b82f6;font-weight:600}}
button.active{{background:#16a34a;border-color:#4ade80}} button.sec{{background:#334155;border-color:#475569}}
.card{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:14px;margin-bottom:16px}}
.grid-a{{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:10px}}
.grid-c{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}}
.panel{{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:8px}}
.panel h4{{margin:0 0 5px;font-size:12px;color:#94a3b8}}
.panel img{{width:100%;height:auto;border-radius:4px;cursor:zoom-in;display:block}}
.slider-wrap{{position:relative;width:100%;max-width:1100px;aspect-ratio:1536/662;overflow:hidden;border:1px solid #475569;border-radius:8px;background:#000;margin:10px 0}}
.slider-wrap img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;user-select:none}}
.slider-top{{clip-path:inset(0 50% 0 0)}}
.slider-line{{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#ffeb00;pointer-events:none;box-shadow:0 0 6px #000}}
.badge{{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:700;margin-right:4px}}
.b-ok{{background:#14532d;color:#bbf7d0}} .b-neu{{background:#334155;color:#e2e8f0}} .b-reg{{background:#7f1d1d;color:#fecaca}} .b-str{{background:#1d4ed8;color:#dbeafe}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:8px}} th,td{{border:1px solid #334155;padding:5px 7px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{background:#1e293b}}
.modal{{display:none;position:fixed;inset:0;background:rgba(0,0,0,.94);z-index:99;justify-content:center;align-items:center;overflow:auto;padding:16px}}
.modal img{{max-width:none;cursor:zoom-out}}
.revbox{{background:#1e293b;border-left:4px solid #38bdf8;padding:10px 12px;border-radius:6px;margin:10px 0;font-size:13px;line-height:1.55}}
</style></head><body>
<h1>GeoCERA Round 12.4 — 40-Source 3-Board Generation Comparison Gallery (G0–G4, Native 1536×662)</h1>
<div class="bar">
  <label>Condition: <select id="fCond"><option value="ALL">All (40)</option><option value="A">A — Overcast (10)</option><option value="B">B — Light Rain (10)</option><option value="C">C — Twilight (10)</option><option value="D">D — Night (10)</option></select></label>
  <label>Slot: <select id="fSlot"></select></label>
  <button id="btnPrev" class="sec">← Trước</button>
  <button id="btnNext" class="sec">Sau →</button>
  <span style="margin-left:8px"><b>So sánh đồng tọa độ (Slider):</b></span>
  <label>Trái: <select id="fLeft"><option value="orig">Original X</option><option value="T">Exposure T</option><option value="final_G0" selected>Final G0 (R4.2)</option><option value="final_G1">Final G1 (Stage1)</option><option value="final_G2">Final G2 (+Sky)</option><option value="final_G3">Final G3 (+Road)</option><option value="final_G4">Final G4 (+Sky+Road)</option><option value="prop_G4">Proposal G4</option></select></label>
  <label>Phải: <select id="fRight"><option value="orig">Original X</option><option value="T">Exposure T</option><option value="final_G0">Final G0 (R4.2)</option><option value="final_G1">Final G1 (Stage1)</option><option value="final_G2">Final G2 (+Sky)</option><option value="final_G3">Final G3 (+Road)</option><option value="final_G4" selected>Final G4 (+Sky+Road)</option><option value="prop_G4">Proposal G4</option></select></label>
  <input id="rngSlide" type="range" min="0" max="100" value="50" style="width:140px">
</div>
<div id="app"></div>
<div id="modal" class="modal" onclick="this.style.display='none'"><img id="mimg" src=""></div>
<script>
const SLOTS = {data_json};
let filtered = SLOTS.slice();
let curIdx = 0;

function zoomImg(src) {{
  document.getElementById('mimg').src = src;
  document.getElementById('modal').style.display = 'flex';
}}
function updateSlider() {{
  const pct = document.getElementById('rngSlide').value;
  const top = document.getElementById('slTop');
  const ln = document.getElementById('slLine');
  if (top) top.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
  if (ln) ln.style.left = pct + '%';
}}
function setQuickRight(val) {{
  document.getElementById('fRight').value = val;
  renderSlot();
}}
function populateSlots() {{
  const fc = document.getElementById('fCond').value;
  filtered = SLOTS.filter(s => fc === 'ALL' || s.condition === fc);
  const sel = document.getElementById('fSlot');
  sel.innerHTML = filtered.map((s, i) => `<option value="${{i}}">${{s.sample_id}} (${{s.country}}, ${{s.condition}}) — ${{s.rating}}</option>`).join('');
  curIdx = 0;
  renderSlot();
}}
function renderSlot() {{
  if (!filtered.length) return;
  const s = filtered[curIdx];
  document.getElementById('fSlot').value = String(curIdx);
  const base = 'assets/' + s.sample_id + '/';
  const L = document.getElementById('fLeft').value;
  const R = document.getElementById('fRight').value;
  const bCls = s.rating.includes('STRONGLY') ? 'b-str' : (s.rating === 'IMPROVED' ? 'b-ok' : (s.rating.includes('REGRESSION') ? 'b-reg' : 'b-neu'));

  const mRows = ['G0','G1','G2','G3','G4'].map(v => {{
    const m = s.metrics[v];
    return `<tr><td><b>${{v}}</b> ${{m.elig ? '' : '(ExpOnly)'}}</td><td>${{m.E_pct}}%</td><td>${{m.R_pct}}%</td><td>${{m.art_grid}} px</td><td>${{m.lpips_os}}</td><td>${{m.lpips_ts}}</td><td>${{m.dino}}</td><td>${{m.depth}}</td><td>${{m.keep_err}}</td><td>${{m.rd_tex}}</td><td>${{m.l_mae_T}}</td></tr>`;
  }}).join('');

  document.getElementById('app').innerHTML = `
  <div class="card">
    <h2>${{s.sample_id}} — ${{s.country}} (${{s.group}}, Condition ${{s.condition}}, S3=${{s.s3_status}}) <span class="badge ${{bCls}}">${{s.rating}}</span></h2>
    <div class="revbox"><b>Đánh giá trực quan (11 tiêu chí):</b> ${{s.review_vi || 'Chưa nạp review.'}} ${{s.artifact_source ? '<br><b>Quy nhân artifact (A–E):</b> ' + s.artifact_source : ''}}</div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">
      <span>Chuyển nhanh Phải:</span>
      ${{['final_G0','final_G1','final_G2','final_G3','final_G4','prop_G4','T','orig'].map(k => `<button class="${{R===k?'active':'sec'}}" onclick="setQuickRight('${{k}}')">${{k}}</button>`).join('')}}
    </div>
    <div class="slider-wrap">
      <img src="${{base + R}}.jpg" onclick="zoomImg(this.src)">
      <img id="slTop" class="slider-top" src="${{base + L}}.jpg" onclick="zoomImg(this.src)">
      <div id="slLine" class="slider-line"></div>
    </div>
    <table><tr><th>Variant</th><th>Editable</th><th>Inpaint</th><th>Art. Grid</th><th>LPIPS O-S</th><th>LPIPS T-S</th><th>DINOv3</th><th>Depth</th><th>Keep Err</th><th>Road Tex</th><th>Light MAE vs T</th></tr>${{mRows}}</table>
  </div>

  <div class="card">
    <h3>Board A — Permission Comparison (Original, Semantic Seg, G0–G4 Permissions, Grid Overlay & Diff)</h3>
    <div class="grid-a">
      <div class="panel"><h4>Original X (click để xem native 1536×662)</h4><img src="${{base}}orig.jpg" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Semantic Segmentation (Sky/Road/Bld/Veg/Mark/UI)</h4><img src="${{base}}sem_seg.jpg" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>3×3 Grid Boundary Overlay (Đỏ = cắt quyền G1)</h4><img src="${{base}}grid_overlay.jpg" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Permission Diff: G1 → G4 (Xanh lá=tăng R, Đỏ=giảm K)</h4><img src="${{base}}perm_diff_G1_to_G4.jpg" onclick="zoomImg(this.src)"></div>
      ${{['G0','G1','G2','G3','G4'].map(v => `<div class="panel"><h4>Permission ${{v}} (Đen=K, Lục lam=L, Vàng=R)</h4><img src="${{base}}perm_${{v}}.jpg" onclick="zoomImg(this.src)"></div>`).join('')}}
    </div>
  </div>

  <div class="card">
    <h3>Board B — Generation Comparison (Original, Exposure T, Proposals & Final Synthetics G0–G4)</h3>
    <div class="grid-a">
      <div class="panel"><h4>Original X</h4><img src="${{base}}orig.jpg" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Exposure Only T</h4><img src="${{base}}T.jpg" onclick="zoomImg(this.src)"></div>
      ${{['G0','G1','G2','G3','G4'].map(v => `<div class="panel"><h4>Final Synthetic ${{v}}</h4><img src="${{base}}final_${{v}}.jpg" onclick="zoomImg(this.src)"></div>`).join('')}}
      ${{['G0','G1','G2','G3','G4'].map(v => `<div class="panel"><h4>Diffusion Proposal ${{v}}</h4><img src="${{base}}prop_${{v}}.jpg" onclick="zoomImg(this.src)"></div>`).join('')}}
    </div>
  </div>

  <div class="card">
    <h3>Board C — Sky & Road Native 1:1 Detail Crops (240×240 Lossless PNG, Artificial Boundary + Marking + Proposal vs Final)</h3>
    <div class="grid-c">
      <div class="panel"><h4>Sky 1:1 — Original X</h4><img src="${{base}}crop_sky_orig.png" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Sky 1:1 — Exposure T</h4><img src="${{base}}crop_sky_T.png" onclick="zoomImg(this.src)"></div>
      ${{['G0','G1','G2','G3','G4'].map(v => `<div class="panel"><h4>Sky 1:1 Final — ${{v}}</h4><img src="${{base}}crop_sky_final_${{v}}.png" onclick="zoomImg(this.src)"></div>`).join('')}}
      <div class="panel"><h4>Sky 1:1 Proposal — G4</h4><img src="${{base}}crop_sky_prop_G4.png" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Road/Marking 1:1 — Original X</h4><img src="${{base}}crop_road_orig.png" onclick="zoomImg(this.src)"></div>
      <div class="panel"><h4>Road/Marking 1:1 — Exposure T</h4><img src="${{base}}crop_road_T.png" onclick="zoomImg(this.src)"></div>
      ${{['G0','G1','G2','G3','G4'].map(v => `<div class="panel"><h4>Road/Marking 1:1 Final — ${{v}}</h4><img src="${{base}}crop_road_final_${{v}}.png" onclick="zoomImg(this.src)"></div>`).join('')}}
      <div class="panel"><h4>Road/Marking 1:1 Proposal — G4</h4><img src="${{base}}crop_road_prop_G4.png" onclick="zoomImg(this.src)"></div>
    </div>
  </div>`;
  updateSlider();
}}
document.getElementById('fCond').onchange = populateSlots;
document.getElementById('fSlot').onchange = (e) => {{ curIdx = parseInt(e.target.value, 10); renderSlot(); }};
document.getElementById('fLeft').onchange = renderSlot;
document.getElementById('fRight').onchange = renderSlot;
document.getElementById('rngSlide').oninput = updateSlider;
document.getElementById('btnPrev').onclick = () => {{ curIdx = (curIdx - 1 + filtered.length) % filtered.length; renderSlot(); }};
document.getElementById('btnNext').onclick = () => {{ curIdx = (curIdx + 1) % filtered.length; renderSlot(); }};
populateSlots();
</script></body></html>"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--r42-config", type=Path, default=REPO_ROOT / "configs" / "r42.json")
        sp.add_argument("--r12-4-config", type=Path, default=REPO_ROOT / "configs" / "round12_4_experimental.json")
        sp.add_argument("--stage0", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/stage0-ui-masked"))
        sp.add_argument("--dataset", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/data/Geo"))
        sp.add_argument("--shared-manifest", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"))
        sp.add_argument("--shared-sha256", type=str, default="6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233")
        sp.add_argument("--model-lock", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/model-weights.lock.json"))
        sp.add_argument("--model-index", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/node-model-index.json"))
        sp.add_argument("--torch-index", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/models/shared-torch-index.json"))
        sp.add_argument("--dev-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
        sp.add_argument("--r42-parity-csv", type=Path, default=REPO_ROOT / "reports" / "phase5-r42-integration" / "parity-per-slot.csv")
        sp.add_argument("--r11-7-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-7")
        sp.add_argument("--cache-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/cache"))
        sp.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round12-4")

    p_gpu = sub.add_parser("run_gpu")
    _add_common(p_gpu)
    p_gpu.add_argument("--slot-shard", type=str, default="")

    _add_common(sub.add_parser("merge_gallery"))

    args = p.parse_args()
    if args.cmd == "run_gpu":
        cmd_run_gpu(args)
    elif args.cmd == "merge_gallery":
        cmd_merge_and_gallery(args)


if __name__ == "__main__":
    main()
