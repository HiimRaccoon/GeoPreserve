"""Experimental Phase 5 Round 11.8 Runner:
Independent Generalization Validation of Frozen I6 on 160 Unseen Training Sources.

Subcommands:
  - prep_lsd  : CPU-only OpenCV LSD (Thin-B0) on 160 unseen + 40 historical dev sources (OCR OFF!).
  - parity_40 : Verifies bit-exact reproduction of frozen I0, I1, I6 on all 40 Round 11.7 dev slots.
  - run_gpu   : Streamed (<5 GB RAM, FP32 deterministic) UIT MIG 18GB execution on 160 unseen sources:
                * 4 mandatory pipelines: B_original, I0, I1, I6 (640 mandatory evaluations)
                * Controlled diagnostic: B_original_32 (160 evaluations separating Stage 1 vs 32-ctrl!)
                * 160 x 4 = 640 Scene Eligibility S3 routing decisions
                * Full Experiment J XAI diagnostics (I0<->I1, I1<->I6, I0<->I6) + >=10 controlled
                  frozen-control replays on top impact cases
                * 3,200 unique blinded audit points (2,400 Set A + 800 Set B) + 640 shuffled Pass-2
                  double-annotation points + 480 component-level audit cases + compact viz masks!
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
import random
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.config import load_config
from geocera.evidence.scoring import blurred_reference, derive_evidence
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.routing_preview import source_routes
from geocera.shared import blob_for, decode_depth, decode_masks

from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    apply_h1_compound_correction,
    build_ui_guard,
    mask_sha256,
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
from geocera.experimental.round11_5 import load_round11_5_config
from geocera.experimental.round11_6 import (
    build_independent_provenance,
    circular_dilate,
    core_t1_radius,
    evaluate_revised_overlap_gate,
    is_marking_candidate_row,
    load_round11_6_config,
    rebuild_stage1_for_variant,
    run_all_marking_variants_on_slot,
)
from geocera.experimental.round11_7 import (
    compose_integrated_provenance,
    detect_navigation_ui_overlays,
    detect_wide_and_faded_paint,
    evaluate_scene_eligibility_variants,
    load_round11_7_config,
    run_thin_b0_guard,
    verify_r11_7_safety_invariants,
)
from geocera.experimental.round11_8 import (
    R11_8_ALL_VARIANTS,
    R11_8_MANDATORY_VARIANTS,
    analyze_r11_8_xai_pair,
    compute_r11_8_denominators,
    compute_r11_8_fragmentation,
    compute_semantic_coverage_row,
    load_round11_8_config,
    sample_r11_8_blinded_audit_points,
    select_r11_8_components,
    verify_frozen_checksums,
)
from geocera.experimental.round11_9 import extract_original_text_t1_mask
from refinement_round11_2 import (
    BatchedP2StreetCLIP,
    _read_csv,
    _save_jpg,
    _write_csv,
)
from refinement_round11_3 import _load_dense_agg, _run_dense_prep_all_slots
from refinement_round11_3_1 import _render_klr_simple, _score_pending_tasks_streamed
from refinement_round11_5 import SceneEligibilityScorer
from refinement_round11_6 import (
    _render_component_audit_sheets,
    _replay_raw_marking_prompts_all,
    _save_mask_png,
)
from refinement_round11_7 import _render_r11_7_blind_sheets, _run_controlled_frozen_ctrl_replay

try:
    from geocera.evidence.regions import scoring_regions
except ImportError:
    from geocera.evidence.scoring import scoring_regions


def _cap_disp(v: int) -> str:
    return "KEEP" if int(v) == KEEP else ("LIGHT" if int(v) == CAP_LIGHT else "INPAINT")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Subcommand 1: CPU-only OpenCV LSD prep (160 unseen + 40 dev, ZERO OCR!)
# ---------------------------------------------------------------------------


def cmd_prep_lsd(args: argparse.Namespace) -> None:
    import cv2

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    samples = _load_jsonl(args.sample) + _load_jsonl(args.dev_sample)
    b0_dir = args.cache_dir / "lsd_b0"
    b0_dir.mkdir(parents=True, exist_ok=True)

    lsd_det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    val_times: dict[str, float] = {}
    t_all0 = time.perf_counter()

    for s in samples:
        sid = str(s["sample_id"])
        p0 = b0_dir / f"{sid}.npy"
        t0 = time.perf_counter()
        if not p0.is_file():
            rgb_x, _, _, _, _ = data.source(str(s["source_id"]))
            gray = cv2.cvtColor(rgb_x, cv2.COLOR_RGB2GRAY)
            lines = lsd_det.detect(gray)[0]
            arr = lines.reshape(-1, 4).astype(np.float32) if lines is not None else np.empty((0, 4), dtype=np.float32)
            tmp = p0.with_suffix(f".tmp.{os.getpid()}.npy")
            np.save(tmp, arr)
            os.replace(tmp, p0)
        dt = time.perf_counter() - t0
        if sid.startswith("V-"):
            val_times[sid] = round(dt, 4)

    wall = time.perf_counter() - t_all0
    meta = {
        "n_val_slots": len(val_times),
        "n_total_prepped": len(samples),
        "lsd_total_s": round(sum(val_times.values()), 4),
        "lsd_mean_s_per_slot": round(float(np.mean(list(val_times.values()))), 4) if val_times else 0.0,
        "lsd_median_s_per_slot": round(float(np.median(list(val_times.values()))), 4) if val_times else 0.0,
        "lsd_p95_s_per_slot": round(float(np.percentile(list(val_times.values()), 95)), 4) if val_times else 0.0,
        "wall_s": round(wall, 3),
        "ocr_enabled": False,
        "lsd_per_slot_s": val_times,
    }
    (args.cache_dir / "lsd_prep_timing.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[r11.8 prep_lsd] DONE {len(samples)} slots (160 val + 40 dev) in {wall:.2f}s | mean={meta['lsd_mean_s_per_slot']:.4f}s/img", flush=True)


# ---------------------------------------------------------------------------
# Shared Per-Slot Frozen I0 / I1 / I6 (+ B_original / B_original_32) Engine
# ---------------------------------------------------------------------------


def _evaluate_slot_stage1_and_stage2(
    sid: str,
    src_id: str,
    cond: str,
    class_id: int,
    confuser: dict[str, Any],
    rgb_x: np.ndarray,
    depth_raw: np.ndarray,
    ui_u0: np.ndarray,
    prot_union_h0: np.ndarray,
    prot_seg_h0: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: list[np.ndarray],
    raw_mark: dict[str, Any],
    of_agg: dict[str, Any],
    lsd_segs: np.ndarray,
    base_cos: np.ndarray,
    scene_scores: dict[str, float],
    r42_science: dict[str, Any],
    r114_cfg: dict[str, Any],
    r115_cfg: dict[str, Any],
    r116_cfg: dict[str, Any],
    r117_cfg: dict[str, Any],
    scorer: BatchedP2StreetCLIP,
    s2_cache_dir: Path,
    include_b_orig_32: bool = True,
) -> dict[str, Any]:
    """Run exact frozen Round 11.7 Stage 1 + Stage 2 logic for one source (ZERO parameter change!)."""
    ev_cfg = r42_science["evidence"]
    root_seed = int(r42_science["root_seed"])
    fusion_cfg = r114_cfg["dense_fusion"]
    g3_cfg = r114_cfg["post_xai_guard_g3"]
    s2_cfg = r117_cfg["stage2_frozen_xai"]
    crn_stream = str(s2_cfg["crn_seed_stream"])
    rep_seed = int(s2_cfg["replicate_seed"])
    exp_d_rules = r115_cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"]
    in_ade_ids = set(int(x) for x in exp_d_rules["ade20k_indoor_indicator_ids"])
    oh_ade_ids = set(int(x) for x in exp_d_rules["ade20k_overhead_covered_ids"])
    rd_idx = GEOCERA_DENSE_BUCKETS.index("road")
    sw_idx = GEOCERA_DENSE_BUCKETS.index("sidewalk")
    sky_idx = GEOCERA_DENSE_BUCKETS.index("sky")

    h, w = rgb_x.shape[:2]
    ui_info = build_ui_guard(ui_u0, r114_cfg["e0_ui_guard"])
    u0, u_guard = ui_info["u0"], ui_info["u_guard"]
    non_u0 = ~u_guard
    r_t1 = core_t1_radius((h, w))

    # Exact semantic unions matching Round 11.7 lines 655-678!
    road_t2 = np.zeros((h, w), dtype=bool)
    sw_t2 = np.zeros((h, w), dtype=bool)
    sky_s1 = np.zeros((h, w), dtype=bool)
    bld_s1 = np.zeros((h, w), dtype=bool)
    veg_s1 = np.zeros((h, w), dtype=bool)
    veh_s1 = np.zeros((h, w), dtype=bool)
    p_text_orig = np.zeros((h, w), dtype=bool)
    for r0, m0 in zip(s1_rows, s1_masks, strict=True):
        lbl = str(r0["semantic_label"]).lower()
        if lbl == "road":
            road_t2 |= m0
        elif lbl == "sidewalk":
            sw_t2 |= m0
        elif lbl in ("sky", "cloud"):
            sky_s1 |= m0
        elif lbl in ("building", "house", "storefront"):
            bld_s1 |= m0
        elif lbl in ("tree", "vegetation", "grass"):
            veg_s1 |= m0
        elif lbl in ("vehicle", "car", "motorcycle", "person", "pedestrian", "bicycle", "bus", "truck"):
            veh_s1 |= m0
    # Fixed R11.9 diagnostic extraction: match space-separated GroundingDINO T1 text/sign labels
    p_text_orig = extract_original_text_t1_mask(s1_rows, s1_masks, u_guard)["mask_selected"]

    h1_m0 = apply_h1_compound_correction(s1_rows, s1_masks, r114_cfg["h1_compound_correction"])
    road_full = (road_t2 | (of_agg["mapped_pred"] == rd_idx)) & non_u0
    sw_full = (sw_t2 | (of_agg["mapped_pred"] == sw_idx)) & non_u0
    sky_full = (sky_s1 | (of_agg["mapped_pred"] == sky_idx)) & non_u0
    for rr, mm in zip(h1_m0["rows"], h1_m0["masks"], strict=True):
        rlbl = str(rr["semantic_label"]).lower()
        if rlbl == "road":
            road_full |= mm & non_u0
        elif rlbl == "sidewalk":
            sw_full |= mm & non_u0
        elif rlbl in ("building", "house", "storefront"):
            bld_s1 |= mm & non_u0
        elif rlbl in ("tree", "vegetation", "grass"):
            veg_s1 |= mm & non_u0
    rs_of_only = build_road_sidewalk_union(h1_m0["rows"], h1_m0["masks"], of_agg, non_u0, m2f_agg=None)
    g3_mask = build_road_paint_nav_guard(rgb_x, rs_of_only, g3_cfg)["combined_guard"]

    # I0 (V4/M0) dense fusion & independent provenance
    fused_i0 = fuse_stage1_with_dense_decoupled(
        "S4", h1_m0["rows"], h1_m0["masks"], prot_seg_h0, u_guard, of_agg,
        tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
    )
    dense_prot_i0 = fused_i0["m_guard"] & non_u0
    raw_by_rid = {str(cm["region_id"]): m_arr for cm, m_arr in zip(raw_mark["meta"]["candidates"], raw_mark["masks"], strict=True)}
    prov_base = build_independent_provenance(
        h1_m0["rows"], h1_m0["masks"], raw_by_rid, prot_seg_h0,
        u_guard, dense_prot_i0, g3_mask, (h, w),
    )

    # --- Exp C: M4 Road Marking (frozen Round 11.6) ---
    t0 = time.perf_counter()
    v116 = run_all_marking_variants_on_slot(
        rgb_x, s1_rows, s1_masks, raw_by_rid,
        road_full, sw_full, prov_base, depth_raw, r116_cfg,
    )
    t_m4 = time.perf_counter() - t0
    m4_core = v116["variants_marking_core"]["M4"]
    m4_dil = v116["variants_marking_dilated"]["M4"]
    verify_union = np.zeros((h, w), dtype=bool)
    for rr, mm in zip(s1_rows, s1_masks, strict=True):
        if is_marking_candidate_row(rr):
            rm = raw_by_rid.get(str(rr["region_id"]), mm)
            g_res_ov = evaluate_revised_overlap_gate(rm, road_full, sw_full, r116_cfg["experiment_c_overlap_gate"])
            verify_union |= g_res_ov["verify_mask"]

    # --- Exp D: Wide, Low-Sat & Faded Paint (frozen Round 11.7) ---
    t0 = time.perf_counter()
    d_res = detect_wide_and_faded_paint(
        rgb_x, verify_union, road_full, sw_full, m4_core, v116["components"],
        v116["cielab"], prov_base["P_immutable"], u_guard, r117_cfg["experiment_d_wide_and_faded_paint"],
    )
    t_wf = time.perf_counter() - t0

    # --- Exp E: Navigation UI Extension (frozen Round 11.7) ---
    t0 = time.perf_counter()
    e_res = detect_navigation_ui_overlays(
        rgb_x, u_guard, r117_cfg["experiment_e_navigation_ui"], cielab=v116["cielab"],
    )
    t_ui = time.perf_counter() - t0
    u_nav = e_res["u_nav"]
    u1 = e_res["u1"]

    # --- Exp F: Thin-B0 Overhead Wire Guard (frozen Round 11.7) ---
    t0 = time.perf_counter()
    f_res = run_thin_b0_guard(
        lsd_segs, rgb_x, sky_full, u_guard, r115_cfg["experiment_b_thin_structure_guard"], radius_px=2,
    )
    t_thin = time.perf_counter() - t0
    thin_b0 = f_res["guard_mask"]

    # --- Stage 2 Region Construction for I0, I1, I6_base (=I2), and optionally B_original_32 ---
    vr1_rows, vr1_masks, vr1_prot = rebuild_stage1_for_variant(s1_rows, s1_masks, m4_core, m4_dil, prov_base, u0)
    h1_i1 = apply_h1_compound_correction(vr1_rows, vr1_masks, r114_cfg["h1_compound_correction"])
    fused_i1 = fuse_stage1_with_dense_decoupled(
        "S4", h1_i1["rows"], h1_i1["masks"], vr1_prot, u_guard, of_agg,
        tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
    )

    vr6_rows, vr6_masks, vr6_prot = rebuild_stage1_for_variant(
        s1_rows, s1_masks, d_res["combined_core_mask"], d_res["combined_dilated_mask"], prov_base, u0,
    )
    h1_i6 = apply_h1_compound_correction(vr6_rows, vr6_masks, r114_cfg["h1_compound_correction"])
    fused_i6 = fuse_stage1_with_dense_decoupled(
        "S4", h1_i6["rows"], h1_i6["masks"], vr6_prot, u_guard, of_agg,
        tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
    )

    fused_bases: dict[str, dict[str, Any]] = {"I0": fused_i0, "I1": fused_i1, "I6_base": fused_i6}
    if include_b_orig_32:
        s2_r_bo, s2_m_bo = scoring_regions(s1_rows, s1_masks, prot_union_h0, ev_cfg)
        fused_bases["B_orig_32"] = {
            "s2_rows": s2_r_bo,
            "s2_masks": s2_m_bo,
            "protected_union": prot_union_h0,
        }

    # --- Deduplicated Stage 2 StreetCLIP P2 scoring (with strong content-addressed cache key!) ---
    offs_by_base: dict[str, dict[int, dict[str, Any]]] = {}
    offs_by_sha: dict[str, dict[str, Any]] = {}
    mask_by_sha: dict[str, np.ndarray] = {}
    uniq_regs: set[tuple[str, str]] = set()
    uniq_ctrls: set[tuple[str, str, int, int]] = set()

    for bk, fb in fused_bases.items():
        excl_tag = "u0" if bk == "B_orig_32" else "ug"
        excl_mask = u0 if bk == "B_orig_32" else u_guard
        ob: dict[int, dict[str, Any]] = {}
        for ridx, (r2, m2) in enumerate(zip(fb["s2_rows"], fb["s2_masks"], strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            mask_by_sha[m_sha] = m2
            uniq_regs.add((excl_tag, m_sha))
            ckey = f"{excl_tag}:{m_sha}"
            if ckey not in offs_by_sha:
                offs_by_sha[ckey] = sample_nested_control_offsets(
                    m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, excl_mask
                )
            oi = offs_by_sha[ckey]
            ob[ridx] = oi
            for dx, dy in oi["offsets"]:
                uniq_ctrls.add((excl_tag, m_sha, int(dx), int(dy)))
        offs_by_base[bk] = ob

    rgb_sha_short = hashlib.sha256(rgb_x.tobytes()).hexdigest()[:16]
    sig_payload = json.dumps({
        "rgb": rgb_sha_short, "crn": crn_stream, "rep": rep_seed,
        "r": sorted(uniq_regs), "c": sorted(uniq_ctrls),
    }, separators=(",", ":")).encode("utf-8")
    m_hash = hashlib.sha256(sig_payload).hexdigest()
    cpath = s2_cache_dir / f"{sid}.npz"

    reg_cos: dict[tuple[str, str], np.ndarray] = {}
    ctrl_cos: dict[tuple[str, str, int, int], np.ndarray] = {}
    s2_new_fwd = 0
    s2_cache_hit = 0
    cache_ok = False

    if cpath.is_file():
        try:
            with np.load(cpath, allow_pickle=False) as zp:
                if str(zp["sig"].item()) == m_hash:
                    rks = json.loads(zp["rkeys"].tobytes().decode("utf-8"))
                    cks = json.loads(zp["ckeys"].tobytes().decode("utf-8"))
                    for k, v in zip(rks, zp["rcos"].astype(np.float32), strict=True):
                        reg_cos[(str(k[0]), str(k[1]))] = v
                    for k, v in zip(cks, zp["ccos"].astype(np.float32), strict=True):
                        ctrl_cos[(str(k[0]), str(k[1]), int(k[2]), int(k[3]))] = v
                    s2_cache_hit = len(rks) + len(cks)
                    cache_ok = True
        except Exception:
            cache_ok = False

    if not cache_ok:
        for excl_tag, excl_mask in (("u0", u0), ("ug", u_guard)):
            r_sub = sorted(k for k in uniq_regs if k[0] == excl_tag)
            c_sub = sorted(k for k in uniq_ctrls if k[0] == excl_tag)
            if not r_sub and not c_sub:
                continue
            blur_ref = blurred_reference(rgb_x, ev_cfg, excl_mask)
            pend: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
            for et, sha in r_sub:
                pend.append((("R", et, sha), mask_by_sha[sha], None))
            for et, sha, dx, dy in c_sub:
                pend.append((("C", et, sha, dx, dy), mask_by_sha[sha], (dx, dy)))
            s2_new_fwd += len(pend)
            sc_map = _score_pending_tasks_streamed(scorer, rgb_x, blur_ref, pend, chunk_size=512)
            del blur_ref
            for k, v in sc_map.items():
                if k[0] == "R":
                    reg_cos[(k[1], k[2])] = v
                else:
                    ctrl_cos[(k[1], k[2], k[3], k[4])] = v

        rks = sorted(reg_cos.keys())
        cks = sorted(ctrl_cos.keys())
        # Store FP32 for bit-exact reproduction vs Round 11.7!
        r_arr = np.stack([reg_cos[k] for k in rks], axis=0).astype(np.float32) if rks else np.empty((0, len(base_cos)), dtype=np.float32)
        c_arr = np.stack([ctrl_cos[k] for k in cks], axis=0).astype(np.float32) if cks else np.empty((0, len(base_cos)), dtype=np.float32)
        tmp = cpath.with_suffix(f".tmp.{os.getpid()}.npz")
        np.savez_compressed(
            tmp,
            sig=np.array(m_hash),
            rkeys=np.frombuffer(json.dumps(rks).encode("utf-8"), dtype=np.uint8),
            rcos=r_arr,
            ckeys=np.frombuffer(json.dumps(cks).encode("utf-8"), dtype=np.uint8),
            ccos=c_arr,
        )
        os.replace(tmp, cpath)

    # Derive Stage 2 evidence + Post-XAI G3 for each base (EXACT Round 11.7 signature!)
    res_by_base: dict[str, dict[str, Any]] = {}
    caps_by_base: dict[str, np.ndarray] = {}

    for bk, fb in fused_bases.items():
        excl_tag = "u0" if bk == "B_orig_32" else "ug"
        rc_single = {sha: vec for (et, sha), vec in reg_cos.items() if et == excl_tag}
        cc_single = {(sha, dx, dy): vec for (et, sha, dx, dy), vec in ctrl_cos.items() if et == excl_tag}
        rv = derive_s4_cons_for_prefix(
            base_cos, rc_single, cc_single, offs_by_base[bk],
            fb["s2_rows"], fb["s2_masks"], fb["protected_union"],
            cond, class_id, confuser, ev_cfg, 32,
        )
        res_by_base[bk] = rv
        if bk == "B_orig_32":
            caps_by_base[bk] = permissions(rv["scored_rows_raw"], fb["s2_masks"], fb["protected_union"], "B3", cond)
        else:
            caps_by_base[bk] = apply_post_xai_guard(rv["caps_b3_cons"], g3_mask)

    # Compose exact frozen I0, I1, I6 (+ B_original_32)
    caps_i0 = caps_by_base["I0"]
    caps_i1 = caps_by_base["I1"]
    caps_i6_base = caps_by_base["I6_base"]
    caps_i6 = apply_post_xai_guard(caps_i6_base, u_nav | thin_b0)

    # --- Exp H: Scene Eligibility S3 across ALL 4 conditions A/B/C/D! ---
    a_nu0 = float(max(int(non_u0.sum()), 1))
    raw_ade = of_agg.get("raw_pred")
    if raw_ade is not None:
        indoor_ade_frac = float(np.isin(raw_ade[non_u0], list(in_ade_ids)).mean())
        overhead_ade_frac = float(np.isin(raw_ade[non_u0], list(oh_ade_ids)).mean())
        top_h = max(1, int(round(float(r117_cfg["experiment_h_scene_eligibility"]["s3_top_band_frac"]) * h)))
        ov_mask = np.isin(raw_ade, list(oh_ade_ids)) & non_u0
        top_dom = non_u0[:top_h, :]
        top_overhead_frac = float(ov_mask[:top_h, :].sum()) / float(max(int(top_dom.sum()), 1))
    else:
        indoor_ade_frac = 0.0
        overhead_ade_frac = 0.0
        top_overhead_frac = 0.0

    sem_stats = {
        "sky_frac": float(sky_full.sum()) / a_nu0,
        "road_frac": float(road_full.sum()) / a_nu0,
        "indoor_ade_frac": indoor_ade_frac,
        "overhead_ade_frac": overhead_ade_frac,
        "top_overhead_frac": top_overhead_frac,
    }
    brightness = float(np.median(rgb_x.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000.0
    _, d0_feas_set = source_routes(
        res_by_base["I0"]["scored_rows_cons"], fused_i0["s2_masks"],
        fused_i0["protected_union"] | g3_mask, brightness, r42_science, "B3",
    )
    routing_4cond: dict[str, dict[str, Any]] = {}
    for c_eval in ("A", "B", "C", "D"):
        routing_4cond[c_eval] = evaluate_scene_eligibility_variants(
            d0_feasible=(c_eval in d0_feas_set),
            cond=c_eval,
            d1_margin_in=float(scene_scores["P2_d1_margin_in"]),
            s_out=float(scene_scores["P2_d2_out"]),
            s_in=float(scene_scores["P2_d2_in"]),
            s_cov=float(scene_scores["P2_d2_cov"]),
            sem_stats=sem_stats,
            r11_5_rules=exp_d_rules,
            h_cfg=r117_cfg["experiment_h_scene_eligibility"],
        )

    return {
        "u0": u0, "u_guard": u_guard, "u_nav": u_nav, "u1": u1,
        "road_full": road_full, "sw_full": sw_full, "sky_full": sky_full,
        "bld_s1": bld_s1, "veg_s1": veg_s1, "veh_s1": veh_s1,
        "prov_base": prov_base, "p_text_orig": p_text_orig,
        "m4_core": m4_core, "m4_dil": m4_dil, "d_res": d_res,
        "e_res": e_res, "f_res": f_res, "thin_b0": thin_b0, "g3_mask": g3_mask,
        "routing_4cond": routing_4cond,
        "fused_bases": fused_bases, "res_by_base": res_by_base, "offs_by_base": offs_by_base,
        "reg_cos_ug": {sha: vec for (et, sha), vec in reg_cos.items() if et == "ug"},
        "caps_i0": caps_i0, "caps_i1": caps_i1, "caps_i6_base": caps_i6_base, "caps_i6": caps_i6,
        "caps_b_orig_32": caps_by_base.get("B_orig_32"),
        "s2_new_fwd": s2_new_fwd, "s2_cache_hit": s2_cache_hit,
        "timings": {"m4_s": t_m4, "wf_s": t_wf, "ui_s": t_ui, "thin_s": t_thin},
    }


# ---------------------------------------------------------------------------
# Subcommand 2: Pre-Flight Historical 40-Slot Parity Check (`parity_40`)
# ---------------------------------------------------------------------------


def cmd_parity_40(args: argparse.Namespace) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    r42_cfg = load_config(args.r42_config)
    r42_science = r42_cfg.scientific
    r114_cfg = json.loads(args.r11_4_config.read_text(encoding="utf-8"))
    r115_cfg = load_round11_5_config(args.r11_5_config)
    r116_cfg = load_round11_6_config(args.r11_6_config)
    r117_cfg = load_round11_7_config(args.r11_7_config)

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    country_labels = [str(r["prompt_country"]) for r in data.inputs.labels]
    samples = sorted(_load_jsonl(args.dev_sample), key=lambda r: str(r["sample_id"]))

    # Load Round 11.7 reference caps_sha256 for I0, I1, I6
    r117_ref: dict[tuple[str, str], str] = {}
    for r in _read_csv(args.r11_7_ref_csv):
        if r["variant"] in ("I0", "I1", "I6"):
            r117_ref[(r["sample_id"], r["variant"])] = r["caps_sha256"]

    r115_sc = {r["sample_id"]: r for r in _read_csv(args.r11_5_scene_csv)}

    # Prep OF_ADE & Raw Marking Replay on 40 dev slots
    rgb_by_sid: dict[str, np.ndarray] = {}
    src_bundle: dict[str, dict[str, Any]] = {}
    for srow in samples:
        sid, src_id = str(srow["sample_id"]), str(srow["source_id"])
        rgb_x, _, _, prot_u, ui_u0 = data.source(src_id)
        seg_sha, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        _, _, dep_packed = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(dep_packed)
        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "src_id": src_id, "cond": str(srow["executed_condition"]),
            "class_id": int(score_meta["class_id"]),
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "depth_raw": depth_raw, "ui_u0": ui_u0, "prot_union_h0": prot_u, "prot_seg_h0": prot_seg,
            "s1_rows": list(seg_meta["regions"]), "s1_masks": s1_masks, "seg_meta": seg_meta,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
        }

    tmap_ade = r114_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r114_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r114_cfg["dense_models"]["OF_ADE"]
    _run_dense_prep_all_slots(of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]), tmap_ade, samples, rgb_by_sid, args.cache_dir, eps)
    raw_mark_by_sid, _ = _replay_raw_marking_prompts_all(samples, src_bundle, r42_cfg, args.model_index, args.model_lock, data.shared_root, args.cache_dir)

    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=128)
    scene_scorer = SceneEligibilityScorer(scorer, r115_cfg["experiment_d_scene_eligibility"])
    s2_cache_dir = args.cache_dir / "stage2_cosines_r11_8_dev"
    s2_cache_dir.mkdir(parents=True, exist_ok=True)
    b0_dir = args.cache_dir / "lsd_b0"

    parity_rows = []
    ok_i0 = ok_i1 = ok_i6 = ok_sc = 0
    for srow in samples:
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        of_agg = _load_dense_agg(args.cache_dir / "OF_640ap" / f"{sid}.npz")
        lsd_segs = np.load(b0_dir / f"{sid}.npy") if (b0_dir / f"{sid}.npy").is_file() else np.empty((0, 4), dtype=np.float32)
        sc_live = scene_scorer.score_image(b["rgb_x"])

        res = _evaluate_slot_stage1_and_stage2(
            sid, b["src_id"], b["cond"], b["class_id"], b["confuser"], b["rgb_x"], b["depth_raw"], b["ui_u0"],
            b["prot_union_h0"], b["prot_seg_h0"], b["s1_rows"], b["s1_masks"], raw_mark_by_sid[sid],
            of_agg, lsd_segs, b["cached_cosines_h0"][0], sc_live,
            r42_science, r114_cfg, r115_cfg, r116_cfg, r117_cfg, scorer, s2_cache_dir, include_b_orig_32=False,
        )
        h0 = permission_map_sha256(res["caps_i0"])
        h1 = permission_map_sha256(res["caps_i1"])
        h6 = permission_map_sha256(res["caps_i6"])
        m0 = h0 == r117_ref[(sid, "I0")]
        m1 = h1 == r117_ref[(sid, "I1")]
        m6 = h6 == r117_ref[(sid, "I6")]
        sc_live_s3 = res["routing_4cond"][b["cond"]]["S3_status"]
        # Compare live S3 status vs R11.7 reference
        sc_ref_status = "ineligible" if sid == "B03" else ("caution" if sid == "B04" else "eligible")
        msc = sc_live_s3 == sc_ref_status
        ok_i0 += int(m0); ok_i1 += int(m1); ok_i6 += int(m6); ok_sc += int(msc)
        parity_rows.append({
            "sample_id": sid, "condition": b["cond"],
            "I0_sha256": h0, "R11_7_I0_sha256": r117_ref[(sid, "I0")], "I0_bit_exact": m0,
            "I1_sha256": h1, "R11_7_I1_sha256": r117_ref[(sid, "I1")], "I1_bit_exact": m1,
            "I6_sha256": h6, "R11_7_I6_sha256": r117_ref[(sid, "I6")], "I6_bit_exact": m6,
            "S3_live_status": sc_live_s3, "S3_ref_status": sc_ref_status, "S3_match": msc,
        })

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "historical-parity.csv", parity_rows)
    print(f"[r11.8 parity_40] I0={ok_i0}/40 | I1={ok_i1}/40 | I6={ok_i6}/40 | S3={ok_sc}/40", flush=True)
    assert ok_i0 == 40 and ok_i1 == 40 and ok_i6 == 40 and ok_sc == 40, "Historical 40-slot parity FAILED!"


# ---------------------------------------------------------------------------
# Subcommand 3: Main 160-Unseen-Source Validation Runner (`run_gpu`)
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
    r115_cfg = load_round11_5_config(args.r11_5_config)
    r116_cfg = load_round11_6_config(args.r11_6_config)
    r117_cfg = load_round11_7_config(args.r11_7_config)
    r118_cfg = load_round11_8_config(args.r11_8_config)
    ev_cfg = r42_science["evidence"]

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    country_labels = [str(r["prompt_country"]) for r in data.inputs.labels]

    all_samples = sorted(_load_jsonl(args.sample), key=lambda r: str(r["sample_id"]))
    if args.smoke:
        # 8 representative unseen images (2 per condition A/B/C/D)
        smoke_ids = {"V-A01", "V-A02", "V-B01", "V-B02", "V-C01", "V-C02", "V-D01", "V-D02"}
        samples = [s for s in all_samples if str(s["sample_id"]) in smoke_ids]
        run_mode = "smoke_8slots"
    elif args.slot_shard:
        s_idx, s_tot = [int(x) for x in args.slot_shard.split("/")]
        samples = [s for i, s in enumerate(all_samples) if (i % s_tot) == s_idx]
        run_mode = f"shard_{s_idx}of{s_tot}"
    else:
        samples = all_samples
        run_mode = "full_160slots"

    print(f"[r11.8 run_gpu] Mode={run_mode}, n_slots={len(samples)}, cache_only={args.cache_only}", flush=True)

    cache_dir = args.cache_dir
    s2_cache_dir = cache_dir / "stage2_cosines_r11_8"
    sc_cache_dir = cache_dir / "scene_scores_r11_8"
    b0_dir = cache_dir / "lsd_b0"
    s2_cache_dir.mkdir(parents=True, exist_ok=True)
    sc_cache_dir.mkdir(parents=True, exist_ok=True)

    # Phase A: Prep OF_ADE & Raw Marking Replay for active samples (streamed!)
    rgb_by_sid: dict[str, np.ndarray] = {}
    mini_bundle: dict[str, dict[str, Any]] = {}
    for srow in samples:
        sid, src_id = str(srow["sample_id"]), str(srow["source_id"])
        rgb_x, _, _, _, _ = data.source(src_id)
        _, seg_meta, _ = blob_for(data.shared_root, data.stages["segment"][src_id])
        rgb_by_sid[sid] = rgb_x
        mini_bundle[sid] = {"src_id": src_id, "rgb_x": rgb_x, "seg_meta": seg_meta}

    compute_log: list[dict[str, Any]] = []
    if (cache_dir / "lsd_prep_timing.json").is_file():
        compute_log.append({"stage": "CPU_OpenCV_LSD", **json.loads((cache_dir / "lsd_prep_timing.json").read_text(encoding="utf-8"))})

    tmap_ade = r114_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r114_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r114_cfg["dense_models"]["OF_ADE"]
    of_stat = _run_dense_prep_all_slots(
        of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]),
        tmap_ade, samples, rgb_by_sid, cache_dir, eps,
    )
    compute_log.append(of_stat)

    raw_mark_by_sid, replay_stat = _replay_raw_marking_prompts_all(
        samples, mini_bundle, r42_cfg, args.model_index, args.model_lock, data.shared_root, cache_dir,
    )
    compute_log.append(replay_stat)
    del mini_bundle, rgb_by_sid
    gc.collect()

    # Phase B: Load StreetCLIP P2 once & stream-process every slot!
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_s2_0 = time.perf_counter()
    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=128)
    scene_scorer = SceneEligibilityScorer(scorer, r115_cfg["experiment_d_scene_eligibility"])

    # Output table accumulators (only populated when not --cache-only)
    per_slot_rows: list[dict[str, Any]] = []
    sem_cov_rows: list[dict[str, Any]] = []
    frag_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []
    imm_rows: list[dict[str, Any]] = []
    s2_recomp_rows: list[dict[str, Any]] = []
    prov_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    mod_contrib_rows: list[dict[str, Any]] = []
    road_mark_rows: list[dict[str, Any]] = []
    nav_ui_rows: list[dict[str, Any]] = []
    thin_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    blind_pts_all: list[dict[str, Any]] = []
    comp_pool_all: list[dict[str, Any]] = []

    xai_corr_all: list[dict[str, Any]] = []
    xai_delta_all: list[dict[str, Any]] = []
    xai_cross_all: list[dict[str, Any]] = []
    xai_hs_all: list[dict[str, Any]] = []
    xai_tiny_all: list[dict[str, Any]] = []
    xai_lowtau_all: list[dict[str, Any]] = []
    xai_negimp_all: list[dict[str, Any]] = []
    xai_confuser_all: list[dict[str, Any]] = []
    xai_ind_trans_all: list[dict[str, Any]] = []

    replay_candidates: list[tuple[float, str]] = []
    tot_s2_new = tot_s2_hit = 0

    viz_root = args.out / "viz"
    blind_dir = args.out / "audit" / "blind_sheets"
    if not args.cache_only:
        viz_root.mkdir(parents=True, exist_ok=True)
        blind_dir.mkdir(parents=True, exist_ok=True)

    for idx_s, srow in enumerate(samples):
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        cond = str(srow["condition"])
        group = str(srow["group"])
        country = str(srow["country"])

        rgb_x, s2_rows_prod, s2_masks_prod, prot_union_prod, ui_u0 = data.source(src_id)
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])
        _, _, dep_packed = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(dep_packed)
        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        class_id = int(score_meta["class_id"])
        confuser = {
            "confuser_id": int(score_meta["confuser_id"]),
            "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"],
        }
        caps_b_orig = permissions(s2_rows_prod, s2_masks_prod, prot_union_prod, "B3", cond)

        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")
        lsd_segs = np.load(b0_dir / f"{sid}.npy") if (b0_dir / f"{sid}.npy").is_file() else np.empty((0, 4), dtype=np.float32)

        # Cached SceneEligibilityScorer
        sc_p = sc_cache_dir / f"{sid}.json"
        if sc_p.is_file():
            sc_scores = json.loads(sc_p.read_text(encoding="utf-8"))
        else:
            sc_scores = scene_scorer.score_image(rgb_x)
            tmp = sc_p.with_suffix(f".tmp.{os.getpid()}.json")
            tmp.write_text(json.dumps(sc_scores), encoding="utf-8")
            os.replace(tmp, sc_p)

        res = _evaluate_slot_stage1_and_stage2(
            sid, src_id, cond, class_id, confuser, rgb_x, depth_raw, ui_u0, prot_union_prod, prot_seg,
            s1_rows, s1_masks, raw_mark_by_sid[sid], of_agg, lsd_segs,
            raw_arrs["cosines"].astype(np.float32)[0], sc_scores,
            r42_science, r114_cfg, r115_cfg, r116_cfg, r117_cfg, scorer, s2_cache_dir,
            include_b_orig_32=True,
        )
        tot_s2_new += res["s2_new_fwd"]
        tot_s2_hit += res["s2_cache_hit"]

        if args.cache_only:
            raw_mark_by_sid.pop(sid, None)
            del rgb_x, s2_masks_prod, s1_masks, of_agg, res
            if (idx_s + 1) % 5 == 0:
                print(f"  [{run_mode}] cached {idx_s + 1}/{len(samples)} | new_fwd={tot_s2_new}, hits={tot_s2_hit}", flush=True)
            continue

        h, w = rgb_x.shape[:2]
        u_guard = res["u_guard"]
        u_nav = res["u_nav"]
        u1 = res["u1"]
        non_u0 = ~u_guard
        road_ref = res["road_full"]
        sw_ref = res["sw_full"]
        sky_ref = res["sky_full"]
        prov_base = res["prov_base"]
        m4_dil = res["m4_dil"]
        d_res = res["d_res"]
        thin_b0 = res["thin_b0"]

        caps_map = {
            "B_original": caps_b_orig,
            "B_original_32": res["caps_b_orig_32"],
            "I0": res["caps_i0"],
            "I1": res["caps_i1"],
            "I6": res["caps_i6"],
        }
        mark_map = {
            "B_original": prov_base["P_marking_dilated"],
            "B_original_32": prov_base["P_marking_dilated"],
            "I0": prov_base["P_marking_dilated"],
            "I1": m4_dil,
            "I6": d_res["combined_dilated_mask"],
        }

        # Provenance & overlap on I6 (OCR = empty)
        zero_m = np.zeros((h, w), dtype=bool)
        prov_i6 = compose_integrated_provenance(
            prov_base,
            p_marking_m4=m4_dil,
            p_wide_paint=d_res["wide_paint_dilated"],
            p_faded_paint=d_res["faded_paint_dilated"],
            p_ui_nav=u_nav,
            p_thin=thin_b0,
            p_text_orig=res["p_text_orig"],
            p_text_ocr=zero_m,
            caps_final=caps_map["I6"],
        )
        prov_rows.append({"sample_id": sid, "condition": cond, **prov_i6["raw_px"], **prov_i6["multiway_overlap"]})
        overlap_rows.append({"sample_id": sid, "condition": cond, **prov_i6["pairwise_overlap_px"]})
        mod_contrib_rows.append({
            "sample_id": sid, "condition": cond,
            **{f"excl_{k}": v for k, v in prov_i6["exclusive_px"].items()},
            "I1_vs_I0_s1_released_px": int((prov_base["P_marking_exclusive"] & (~m4_dil)).sum()),
            "I6_vs_I1_wide_new_px": int((d_res["wide_paint_dilated"] & (~m4_dil)).sum()),
            "I6_vs_I1_faded_new_px": int((d_res["faded_paint_dilated"] & (~m4_dil)).sum()),
            "I6_nav_ui_new_K_px": int((u_nav & (res["caps_i6_base"] != KEEP)).sum()),
            "I6_thin_new_K_px": int((thin_b0 & (apply_post_xai_guard(res["caps_i6_base"], u_nav) != KEEP)).sum()),
        })

        # Module audits
        road_mark_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "M0_dil_px": int(prov_base["P_marking_dilated"].sum()),
            "M4_core_px": int(res["m4_core"].sum()), "M4_dil_px": int(m4_dil.sum()),
            "I6_core_px": int(d_res["combined_core_mask"].sum()),
            "I6_dil_px": int(d_res["combined_dilated_mask"].sum()),
            "wide_white_px": d_res["stats"]["wide_white_px"],
            "low_sat_colored_px": d_res["stats"]["low_sat_colored_px"],
            "faded_px": d_res["stats"]["faded_px"],
            "released_M4_excl_px": int((prov_base["P_marking_exclusive"] & (~m4_dil)).sum()),
            "released_I6_excl_px": int((prov_base["P_marking_exclusive"] & (~d_res["combined_dilated_mask"])).sum()),
        })
        nav_ui_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "u0_px": int(u_guard.sum()), "u_nav_px": res["e_res"]["u_nav_px"], "u1_px": int(u1.sum()),
            "chevron_px": int(res["e_res"]["chevron_mask"].sum()),
            "crosshair_x_px": int(res["e_res"]["x_mask"].sum()),
            "oval_px": int(res["e_res"]["oval_mask"].sum()),
            "n_confirmed_ui": res["e_res"]["n_confirmed_ui"],
            "u_nav_already_K_in_I1_px": int((u_nav & (caps_map["I1"] == KEEP)).sum()),
            "u_nav_newly_K_from_L_px": int((u_nav & (caps_map["I1"] == CAP_LIGHT)).sum()),
            "u_nav_newly_K_from_R_px": int((u_nav & (caps_map["I1"] == INPAINT)).sum()),
        })
        thin_rows.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "n_total_segs": res["f_res"]["n_total_segments"],
            "n_sky_raw_segs": res["f_res"]["n_sky_raw_segments"],
            "n_kept_segs": res["f_res"]["n_kept_segments"],
            "n_step_edge_rejected": res["f_res"]["n_step_edge_rejected"],
            "guard_px": res["f_res"]["guard_px"],
            "new_K_from_L_px": int((thin_b0 & (caps_map["I1"] == CAP_LIGHT)).sum()),
            "new_K_from_R_px": int((thin_b0 & (caps_map["I1"] == INPAINT)).sum()),
            "overlap_road_marking_px": int((thin_b0 & d_res["combined_dilated_mask"]).sum()),
        })

        # 4-condition Scene Eligibility S3 table (160 x 4 = 640 routing decisions!)
        for c_eval in ("A", "B", "C", "D"):
            r4 = res["routing_4cond"][c_eval]
            scene_rows.append({
                "sample_id": sid, "country": country, "group": group,
                "requested_condition": cond, "eval_condition": c_eval,
                "is_requested_cond": c_eval == cond,
                "P2_d1_margin_in": round(float(sc_scores["P2_d1_margin_in"]), 5),
                "P2_d2_out": round(float(sc_scores["P2_d2_out"]), 5),
                "P2_d2_in": round(float(sc_scores["P2_d2_in"]), 5),
                "P2_d2_cov": round(float(sc_scores["P2_d2_cov"]), 5),
                **r4,
            })

        tm = res["timings"]
        runtime_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "m4_cpu_s": round(tm["m4_s"], 4), "wide_faded_cpu_s": round(tm["wf_s"], 4),
            "nav_ui_cpu_s": round(tm["ui_s"], 4), "thin_filter_cpu_s": round(tm["thin_s"], 4),
            "total_stage1_new_cpu_s": round(tm["m4_s"] + tm["wf_s"] + tm["ui_s"] + tm["thin_s"], 4),
            "s2_new_fwd": res["s2_new_fwd"], "s2_cache_hit": res["s2_cache_hit"],
        })

        # Confuser quality log
        sc_flags = score_meta["flags"]
        xai_confuser_all.append({
            "sample_id": sid, "condition": cond, "group": group, "country": country,
            "class_id": class_id, "confuser_id": confuser["confuser_id"],
            "weak_confuser": confuser["weak_flag"],
            "caution": bool(sc_flags.get("caution", False)),
            "margin": round(float(sc_flags.get("margin", 0.0)), 6),
            "nonpositive_margin": float(sc_flags.get("margin", 0.0)) <= 0.0,
            "caution_reasons": ",".join(sc_flags.get("caution_reasons", [])),
        })

        # Full 3-pair XAI Stability Diagnostics (I0<->I1, I1<->I6, I0<->I6)
        fb = res["fused_bases"]
        rb = res["res_by_base"]
        ob = res["offs_by_base"]
        for pname, ka, kb in (("I0_to_I1", "I0", "I1"), ("I1_to_I6", "I1", "I6_base"), ("I0_to_I6", "I0", "I6_base")):
            jdiag = analyze_r11_8_xai_pair(sid, pname, cond, fb[ka], rb[ka], ob[ka], fb[kb], rb[kb], ob[kb])
            xai_corr_all.extend(jdiag["correspondence"])
            xai_delta_all.extend(jdiag["score_deltas"])
            xai_cross_all.extend(jdiag["threshold_crossings"])
            xai_hs_all.extend(jdiag["high_sensitivity"])
            xai_tiny_all.extend(jdiag["tiny_merges"])
            xai_lowtau_all.extend(jdiag["low_tau"])
            xai_negimp_all.extend(jdiag["neg_imp"])
            if pname == "I0_to_I6":
                flip_px = sum(int(r["pixels_affected"]) for r in jdiag["threshold_crossings"])
                max_hs = max([abs(float(r["delta_u"])) for r in jdiag["high_sensitivity"] if r["delta_u"] != ""], default=0.0)
                if flip_px > 0 or max_hs >= 0.30:
                    replay_candidates.append((float(flip_px) + 50000.0 * max_hs, sid))

        # Per-variant metrics for ALL 5 variants (4 mandatory + B_original_32)
        caps_i0 = caps_map["I0"]
        m0_shas = {mask_sha256(m) for m in fb["I0"]["s2_masks"]}

        for v in R11_8_ALL_VARIANTS:
            cv = caps_map[v]
            vm = mark_map[v]
            den = compute_r11_8_denominators(cv, u_guard, u1, road_ref, sw_ref, sky_ref)
            fr = compute_r11_8_fragmentation(road_ref, cv, vm, u_guard)

            # Semantic coverage row
            if v == "B_original":
                sem_cov_rows.append(compute_semantic_coverage_row(sid, v, s2_rows_prod, s2_masks_prod, prot_union_prod, u_guard, cv))
            else:
                bk_cov = "B_orig_32" if v == "B_original_32" else ("I6_base" if v == "I6" else v)
                sem_cov_rows.append(compute_semantic_coverage_row(sid, v, fb[bk_cov]["s2_rows"], fb[bk_cov]["s2_masks"], fb[bk_cov]["protected_union"], u_guard, cv))

            # Full 9-cell transitions vs I0
            k0, l0, r0 = (caps_i0 == KEEP) & non_u0, (caps_i0 == CAP_LIGHT) & non_u0, (caps_i0 == INPAINT) & non_u0
            k1, l1, r1 = (cv == KEEP) & non_u0, (cv == CAP_LIGHT) & non_u0, (cv == INPAINT) & non_u0
            raw_s1_rel = int((prov_base["P_marking_exclusive"] & (~vm)).sum())
            s2_rec = int((prov_base["P_marking_exclusive"] & (~vm) & (l1 | r1)).sum())
            s2_blk = int((prov_base["P_marking_exclusive"] & (~vm) & k1).sum())
            ind_k2lr = int(((k0 & (l1 | r1)) & (~prov_base["P_marking_exclusive"])).sum())
            ind_lr2k = int(((l0 | r0) & k1 & (~(u_nav | thin_b0 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum())

            if v in ("I0", "I1", "I6"):
                inv = verify_r11_7_safety_invariants(caps_i0, cv, prov_base, u_guard, u1)
                assert inv["all_immutable_pass"], f"Safety invariant FAILED on {sid} {v}: {inv}"
                imm_rows.append({"sample_id": sid, "variant": v, **inv})

            bk_s2 = "B_orig_32" if v in ("B_original", "B_original_32") else ("I6_base" if v == "I6" else v)
            n_ch_s2 = len({mask_sha256(m) for m in fb[bk_s2]["s2_masks"]} - m0_shas)
            rt_m = "S3" if v == "I6" else "S0"
            elig_r = res["routing_4cond"][cond]

            per_slot_rows.append({
                "sample_id": sid, "source_id": src_id, "condition": cond, "group": group, "country": country,
                "scene_bucket": str(srow.get("scene_bucket", "")),
                "variant": v,
                "is_mandatory": v in R11_8_MANDATORY_VARIANTS,
                **den,
                "road_keep_cc": fr["road_keep_cc"],
                "marking_cc_in_road": fr["marking_cc_in_road"],
                "cc_per_mp_road": fr["cc_per_mp_road"],
                "cc_per_mp_image": fr["cc_per_mp_image"],
                "boundary_len_per_1k_editable": fr["boundary_len_per_1k_editable"],
                "largest_editable_cc_frac": fr["largest_editable_cc_frac"],
                "marking_dilated_px": int(vm.sum()),
                "raw_s1_released_px": raw_s1_rel,
                "actual_s2_recovered_px": s2_rec,
                "blocked_by_xai_px": s2_blk,
                "indirect_k_to_lr_px": ind_k2lr,
                "indirect_lr_to_k_px": ind_lr2k,
                "routing_mode": rt_m,
                "scene_type": elig_r[f"{rt_m}_scene"],
                "eligibility_status": elig_r[f"{rt_m}_status"],
                "caps_sha256": permission_map_sha256(cv),
            })
            frag_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": country, "variant": v, **fr})
            trans_rows.append({
                "sample_id": sid, "condition": cond, "variant": v,
                "K_to_K_px": int((k0 & k1).sum()), "K_to_L_px": int((k0 & l1).sum()), "K_to_R_px": int((k0 & r1).sum()),
                "L_to_K_px": int((l0 & k1).sum()), "L_to_L_px": int((l0 & l1).sum()), "L_to_R_px": int((l0 & r1).sum()),
                "R_to_K_px": int((r0 & k1).sum()), "R_to_L_px": int((r0 & l1).sum()), "R_to_R_px": int((r0 & r1).sum()),
                "direct_K_to_LR_px": int(((k0 & (l1 | r1)) & prov_base["P_marking_exclusive"]).sum()),
                "indirect_K_to_LR_px": ind_k2lr, "indirect_LR_to_K_px": ind_lr2k,
            })
            s2_recomp_rows.append({
                "sample_id": sid, "condition": cond, "variant": v,
                "n_s2_regions_total": len(fb[bk_s2]["s2_rows"]),
                "n_s2_regions_changed_hash": n_ch_s2,
                "raw_s1_released_px": raw_s1_rel, "actual_s2_recovered_px": s2_rec,
                "recovery_conversion_rate": round(float(s2_rec) / float(max(raw_s1_rel, 1)), 5) if raw_s1_rel > 0 else "",
                "still_blocked_by_xai_px": s2_blk,
                "indirect_k_to_lr_px": ind_k2lr, "indirect_lr_to_k_px": ind_lr2k,
            })
            if v in ("I1", "I6") and (ind_k2lr > 0 or ind_lr2k > 0):
                xai_ind_trans_all.append({
                    "sample_id": sid, "condition": cond, "variant": v,
                    "indirect_K_to_L_px": int(((k0 & l1) & (~prov_base["P_marking_exclusive"])).sum()),
                    "indirect_K_to_R_px": int(((k0 & r1) & (~prov_base["P_marking_exclusive"])).sum()),
                    "indirect_L_to_K_px": int((l0 & k1 & (~(u_nav | thin_b0 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum()),
                    "indirect_R_to_K_px": int((r0 & k1 & (~(u_nav | thin_b0 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum()),
                    "indirect_L_to_R_px": int((l0 & r1).sum()),
                    "indirect_R_to_L_px": int((r0 & l1).sum()),
                })

        # Blinded Audit Sampling (20 unique points/source -> 3,200 across 160 sources!)
        wf_new = (d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]) & (~m4_dil)
        rel_bg = prov_base["P_marking_exclusive"] & (~d_res["combined_dilated_mask"])
        pts_s = sample_r11_8_blinded_audit_points(
            sid, rgb_x, u_guard, u_nav, prov_base["P_immutable"],
            road_ref, sw_ref, sky_ref, res["bld_s1"], res["veg_s1"], res["veh_s1"],
            prov_base["P_marking_dilated"], m4_dil, d_res["combined_dilated_mask"], wf_new, thin_b0,
            caps_map["B_original"], caps_map["I0"], caps_map["I1"], caps_map["I6"],
            seed_stream=str(r118_cfg["independent_blinded_audit"]["seed_stream"]),
        )
        blind_pts_all.extend(pts_s)
        _render_r11_7_blind_sheets(sid, rgb_x, pts_s, blind_dir, crop_sz=160, ctx_sz=360)

        # Component-level audit selection (3 per image -> ~480 components!)
        comp_pool_all.extend(select_r11_8_components(sid, cond, m4_dil, wf_new, thin_b0, u_nav, rel_bg, target_per_slot=3))

        # Save lightweight gallery viz assets (1 lossless RGB + 4 KLR JPGs + compact 1-bit PNG masks!)
        sv = viz_root / sid
        sv.mkdir(parents=True, exist_ok=True)
        _save_jpg(sv / "orig_X.jpg", rgb_x, quality=88)
        _save_jpg(sv / "B_original_klr.jpg", _render_klr_simple(rgb_x, caps_map["B_original"], u_guard), quality=84)
        _save_jpg(sv / "I0_klr.jpg", _render_klr_simple(rgb_x, caps_map["I0"], u_guard), quality=84)
        _save_jpg(sv / "I1_klr.jpg", _render_klr_simple(rgb_x, caps_map["I1"], u_guard), quality=84)
        _save_jpg(sv / "I6_klr.jpg", _render_klr_simple(rgb_x, caps_map["I6"], u_guard), quality=84)
        # Compact 1-bit PNG masks for dynamic gallery & 480 boards!
        c0_k, c6_l, c6_r, c6_k = (caps_i0 == KEEP) & non_u0, (caps_map["I6"] == CAP_LIGHT) & non_u0, (caps_map["I6"] == INPAINT) & non_u0, (caps_map["I6"] == KEEP) & non_u0
        for mname, marr in [
            ("mask_road", road_ref), ("mask_sidewalk", sw_ref), ("mask_sky", sky_ref),
            ("mask_bld", res["bld_s1"]), ("mask_veg", res["veg_s1"]), ("mask_veh", res["veh_s1"]),
            ("mask_orig_mark", prov_base["P_marking_dilated"]), ("mask_m4_mark", m4_dil),
            ("mask_wide_faded", wf_new), ("mask_final_mark", d_res["combined_dilated_mask"]),
            ("mask_thin_b0", thin_b0), ("mask_ui_orig", u_guard), ("mask_ui_nav", u_nav),
            ("mask_other_t1", prov_base["P_other_T1"]), ("mask_text_orig", res["p_text_orig"]),
            ("mask_g3", res["g3_mask"]), ("mask_rel_bg", rel_bg),
            ("mask_xai_keep", c6_k & (~(d_res["combined_dilated_mask"] | prov_base["P_immutable"] | thin_b0 | u_nav | res["g3_mask"]))),
            ("mask_dir_k2l", c0_k & c6_l & prov_base["P_marking_exclusive"]),
            ("mask_dir_k2r", c0_k & c6_r & prov_base["P_marking_exclusive"]),
            ("mask_ind_flip", (caps_i0 != caps_map["I6"]) & non_u0 & (~prov_base["P_marking_exclusive"]) & (~(u_nav | thin_b0 | wf_new))),
            ("mask_final_K", c6_k), ("mask_final_L", c6_l), ("mask_final_R", c6_r),
        ]:
            _save_mask_png(marr, sv / f"{mname}.png")

        raw_mark_by_sid.pop(sid, None)
        del rgb_x, s2_masks_prod, s1_masks, of_agg, res
        if (idx_s + 1) % 10 == 0:
            gc.collect()
            print(f"  [{run_mode}] processed {idx_s + 1}/{len(samples)} | S2 new={tot_s2_new}, hits={tot_s2_hit}", flush=True)

    if args.cache_only:
        print(f"[r11.8 {run_mode}] CACHE-ONLY DONE! S2 new={tot_s2_new}, hits={tot_s2_hit}", flush=True)
        return

    # Phase C: Controlled Frozen-Control Diagnostic Replay on top >=10 highest-impact unseen cases!
    replay_candidates.sort(key=lambda t: -t[0])
    n_rep_max = int(r118_cfg["xai_controlled_replay"]["max_cases"])
    top_replay_sids = [sid for _, sid in replay_candidates[: min(n_rep_max, len(replay_candidates))]]
    srow_by_sid = {str(s["sample_id"]): s for s in samples}
    xai_replay_all: list[dict[str, Any]] = []

    if top_replay_sids:
        print(f"[r11.8 replay] Running controlled frozen-control replay on {len(top_replay_sids)} top cases: {top_replay_sids}", flush=True)
        for rsid in top_replay_sids:
            srow = srow_by_sid[rsid]
            src_id, cond = str(srow["source_id"]), str(srow["condition"])
            rgb_x, _, _, prot_u, ui_u0 = data.source(src_id)
            _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
            s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
            _, _, dep_packed = blob_for(data.shared_root, data.stages["depth"][src_id])
            depth_raw_r = decode_depth(dep_packed)
            _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
            _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
            of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{rsid}.npz")
            lsd_segs = np.load(b0_dir / f"{rsid}.npy") if (b0_dir / f"{rsid}.npy").is_file() else np.empty((0, 4), dtype=np.float32)
            sc_scores = json.loads((sc_cache_dir / f"{rsid}.json").read_text(encoding="utf-8"))
            # Reload raw mark from cache
            rm_map, _ = _replay_raw_marking_prompts_all(
                [srow], {rsid: {"src_id": src_id, "rgb_x": rgb_x, "seg_meta": seg_meta}},
                r42_cfg, args.model_index, args.model_lock, data.shared_root, cache_dir,
            )
            res_r = _evaluate_slot_stage1_and_stage2(
                rsid, src_id, cond, int(score_meta["class_id"]),
                {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
                rgb_x, depth_raw_r, ui_u0, prot_u, prot_seg, list(seg_meta["regions"]), s1_masks, rm_map[rsid],
                of_agg, lsd_segs, raw_arrs["cosines"].astype(np.float32)[0], sc_scores,
                r42_science, r114_cfg, r115_cfg, r116_cfg, r117_cfg, scorer, s2_cache_dir, include_b_orig_32=False,
            )
            rep_rows = _run_controlled_frozen_ctrl_replay(
                rsid, cond, rgb_x, res_r["u_guard"], raw_arrs["cosines"].astype(np.float32)[0],
                int(score_meta["class_id"]),
                {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
                ev_cfg,
                res_r["fused_bases"]["I0"], res_r["res_by_base"]["I0"], res_r["offs_by_base"]["I0"],
                res_r["fused_bases"]["I6_base"], res_r["res_by_base"]["I6_base"], res_r["offs_by_base"]["I6_base"],
                res_r["reg_cos_ug"], scorer,
                variant_b_label="I6_base",
            )
            xai_replay_all.extend(rep_rows)
            del rgb_x, s1_masks, of_agg, res_r
            gc.collect()

    # Phase D: Build 640-point Shuffled Pass-2 Double-Annotation Sheets + 480 Component Audit Sheets!
    rng_dbl = random.Random(1182026)
    dbl_idx = list(range(len(blind_pts_all)))
    rng_dbl.shuffle(dbl_idx)
    n_dbl = max(int(math.ceil(0.20 * len(blind_pts_all))), min(640, len(blind_pts_all)))
    dbl_sel = [blind_pts_all[i] for i in dbl_idx[:n_dbl]]
    dbl_meta_rows = []
    dbl_dir = args.out / "audit" / "double_sheets"
    dbl_dir.mkdir(parents=True, exist_ok=True)
    # Render 20 shuffled points per contact sheet (32 sheets for 640 points!)
    per_dsheet = 20
    rgb_cache_small: dict[str, np.ndarray] = {}
    for pg in range(math.ceil(len(dbl_sel) / per_dsheet)):
        chunk = dbl_sel[pg * per_dsheet : (pg + 1) * per_dsheet]
        cols, rows_n = 5, math.ceil(len(chunk) / 5)
        cw, ch = 260, 152
        canvas = Image.new("RGB", (cols * cw, 26 + rows_n * ch), (16, 20, 28))
        dr = ImageDraw.Draw(canvas)
        dr.text((10, 6), f"INDEPENDENT PASS-2 BLIND AUDIT | Sheet {pg+1} | Shuffled Cross-Source Crops (Zero Memory Carryover)", fill=(240, 244, 250))
        for k_i, pt in enumerate(chunk):
            pid = f"P{pg * per_dsheet + k_i + 1:03d}"
            sid_p = str(pt["sample_id"])
            dbl_meta_rows.append({"pass2_id": pid, "sample_id": sid_p, "point_index": pt["point_index"], "blind_point_id": pt["blind_point_id"], "x": pt["x"], "y": pt["y"]})
            if sid_p not in rgb_cache_small:
                if len(rgb_cache_small) > 25:
                    rgb_cache_small.clear()
                rgb_cache_small[sid_p] = np.asarray(Image.open(viz_root / sid_p / "orig_X.jpg").convert("RGB"))
            im_src = rgb_cache_small[sid_p]
            ih, iw = im_src.shape[:2]
            px, py = int(pt["x"]), int(pt["y"])
            ri, ci = divmod(k_i, cols)
            bx, by = ci * cw, 26 + ri * ch
            dr.rectangle([bx, by, bx + cw - 2, by + ch - 2], outline=(55, 65, 80), width=1)
            dr.text((bx + 4, by + 3), f"{pid} ({px},{py})", fill=(255, 240, 120))
            for ox_off, sz in ((2, 160), (130, 360)):
                half = sz // 2
                pad = np.full((sz, sz, 3), 24, dtype=np.uint8)
                x0, y0 = px - half, py - half
                sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(iw, x0 + sz), min(ih, y0 + sz)
                if sx1 > sx0 and sy1 > sy0:
                    pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = im_src[sy0:sy1, sx0:sx1]
                cim = Image.fromarray(pad).resize((124, 124), Image.Resampling.LANCZOS)
                dc = ImageDraw.Draw(cim)
                m = 62
                dc.line([(m - 12, m), (m - 4, m)], fill=(255, 230, 0), width=2)
                dc.line([(m + 4, m), (m + 12, m)], fill=(255, 230, 0), width=2)
                dc.line([(m, m - 12), (m, m - 4)], fill=(255, 230, 0), width=2)
                dc.line([(m, m + 4), (m, m + 12)], fill=(255, 230, 0), width=2)
                canvas.paste(cim, (bx + ox_off, by + 22))
        canvas.save(dbl_dir / f"double_p{pg+1:02d}.jpg", quality=88)
    rgb_cache_small.clear()

    # Component audit sheets (480 components!)
    comp_dir = args.out / "audit" / "comp_sheets"
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_meta_rows = []
    for ci_idx, comp in enumerate(comp_pool_all, start=1):
        comp["blind_comp_id"] = f"C{ci_idx:03d}"
        comp_meta_rows.append(comp)
    # Render 20 components per sheet (24 sheets for 480 components)
    for pg in range(math.ceil(len(comp_meta_rows) / 20)):
        chunk = comp_meta_rows[pg * 20 : (pg + 1) * 20]
        cols, rows_n = 5, math.ceil(len(chunk) / 5)
        cw, ch = 260, 152
        canvas = Image.new("RGB", (cols * cw, 26 + rows_n * ch), (16, 20, 28))
        dr = ImageDraw.Draw(canvas)
        dr.text((10, 6), f"BLIND COMPONENT AUDIT | Sheet {pg+1} | Yellow Box = Component BBox (Origin & Variant HIDDEN)", fill=(240, 244, 250))
        for k_i, cp in enumerate(chunk):
            sid_c = str(cp["sample_id"])
            if sid_c not in rgb_cache_small:
                if len(rgb_cache_small) > 25:
                    rgb_cache_small.clear()
                rgb_cache_small[sid_c] = np.asarray(Image.open(viz_root / sid_c / "orig_X.jpg").convert("RGB"))
            im_src = rgb_cache_small[sid_c]
            ih, iw = im_src.shape[:2]
            cx = (int(cp["x0"]) + int(cp["x1"])) // 2
            cy = (int(cp["y0"]) + int(cp["y1"])) // 2
            ri, ci = divmod(k_i, cols)
            bx, by = ci * cw, 26 + ri * ch
            dr.rectangle([bx, by, bx + cw - 2, by + ch - 2], outline=(55, 65, 80), width=1)
            dr.text((bx + 4, by + 3), f"{cp['blind_comp_id']} area={cp['area_px']}px", fill=(255, 240, 120))
            for ox_off, sz in ((2, max(160, max(int(cp["x1"]) - int(cp["x0"]), int(cp["y1"]) - int(cp["y0"])) + 40)), (130, 420)):
                half = sz // 2
                pad = np.full((sz, sz, 3), 24, dtype=np.uint8)
                x0, y0 = cx - half, cy - half
                sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(iw, x0 + sz), min(ih, y0 + sz)
                if sx1 > sx0 and sy1 > sy0:
                    pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = im_src[sy0:sy1, sx0:sx1]
                cim = Image.fromarray(pad)
                dc = ImageDraw.Draw(cim)
                dc.rectangle([int(cp["x0"]) - x0, int(cp["y0"]) - y0, int(cp["x1"]) - x0, int(cp["y1"]) - y0], outline=(255, 230, 0), width=max(2, sz // 120))
                cim = cim.resize((124, 124), Image.Resampling.LANCZOS)
                canvas.paste(cim, (bx + ox_off, by + 22))
        canvas.save(comp_dir / f"comp_p{pg+1:02d}.jpg", quality=86)
    rgb_cache_small.clear()

    # Phase E: Write all primary raw output tables
    v_s2 = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({
        "stage": "Stage2_Frozen_StreetCLIP_P2_160Sources_And_Replay",
        "new_forwards": tot_s2_new, "cache_hits": tot_s2_hit,
        "wall_s": round(time.perf_counter() - t_s2_0, 3), "peak_vram_gb": round(v_s2, 3),
        "n_controlled_replay_sources": len(top_replay_sids),
    })

    out = args.out
    xdir = out / "xai-diagnostics"
    xdir.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out / "semantic-coverage.csv", sem_cov_rows)
    _write_csv(out / "road-fragmentation.csv", frag_rows)
    _write_csv(out / "permission-transitions.csv", trans_rows)
    _write_csv(out / "immutable-protection-audit.csv", imm_rows)
    _write_csv(out / "stage2-recomputation.csv", s2_recomp_rows)
    _write_csv(out / "independent-provenance.csv", prov_rows)
    _write_csv(out / "guard-overlap.csv", overlap_rows)
    _write_csv(out / "module-contribution.csv", mod_contrib_rows)
    _write_csv(out / "road-marking-audit.csv", road_mark_rows)
    _write_csv(out / "navigation-ui-audit.csv", nav_ui_rows)
    _write_csv(out / "thin-structure-audit.csv", thin_rows)
    _write_csv(out / "scene-eligibility.csv", scene_rows)
    _write_csv(out / "runtime-profile.csv", runtime_rows)
    _write_csv(out / "blinded-audit-points.csv", blind_pts_all)
    _write_csv(out / "blinded-double-meta.csv", dbl_meta_rows)
    _write_csv(out / "component-audit-meta.csv", comp_meta_rows)

    _write_csv(xdir / "region-correspondence.csv", xai_corr_all)
    _write_csv(xdir / "score-deltas.csv", xai_delta_all)
    _write_csv(xdir / "threshold-crossings.csv", xai_cross_all)
    _write_csv(xdir / "high-sensitivity-regions.csv", xai_hs_all)
    _write_csv(xdir / "tiny-region-merges.csv", xai_tiny_all)
    _write_csv(xdir / "low-control-quantile.csv", xai_lowtau_all)
    _write_csv(xdir / "negative-importance.csv", xai_negimp_all)
    _write_csv(xdir / "confuser-quality.csv", xai_confuser_all)
    _write_csv(xdir / "indirect-releases.csv", xai_ind_trans_all)
    _write_csv(xdir / "controlled-replay.csv", xai_replay_all)

    repro = {
        "schema_version": 1,
        "experiment_id": r118_cfg["experiment_id"],
        "algorithm_version": r118_cfg["algorithm_version"],
        "run_mode": run_mode,
        "n_slots": len(samples),
        "n_mandatory_evals": len(samples) * 4,
        "n_total_evals_incl_b32": len(samples) * 5,
        "n_routing_decisions": len(scene_rows),
        "n_blind_points": len(blind_pts_all),
        "n_blind_setA": sum(1 for p in blind_pts_all if p["audit_set"] == "probability_stratified"),
        "n_blind_setB": sum(1 for p in blind_pts_all if p["audit_set"] == "targeted_failure"),
        "n_double_annotation_points": len(dbl_meta_rows),
        "n_components": len(comp_meta_rows),
        "n_controlled_replay_sources": len(top_replay_sids),
        "controlled_replay_sources": top_replay_sids,
        "host": os.uname().nodename if hasattr(os, "uname") else "windows",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "compute_log": compute_log,
    }
    (out / "reproducibility-manifest.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(f"[r11.8 run_gpu] DONE {run_mode}! slots={len(samples)}, pts={len(blind_pts_all)}, dbl={len(dbl_meta_rows)}, comps={len(comp_meta_rows)}, replay={len(top_replay_sids)}, wall={repro['total_wall_seconds']}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prep_lsd")
    a.add_argument("--r42-config", type=Path, required=True)
    a.add_argument("--stage0", type=Path, required=True)
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--shared-manifest", type=Path, required=True)
    a.add_argument("--shared-sha256", type=str, required=True)
    a.add_argument("--model-lock", type=Path, required=True)
    a.add_argument("--sample", type=Path, required=True)
    a.add_argument("--dev-sample", type=Path, required=True)
    a.add_argument("--cache-dir", type=Path, required=True)

    for cmd_name in ("parity_40", "run_gpu"):
        g = sub.add_parser(cmd_name)
        g.add_argument("--r42-config", type=Path, required=True)
        g.add_argument("--r11-4-config", type=Path, required=True)
        g.add_argument("--r11-5-config", type=Path, required=True)
        g.add_argument("--r11-6-config", type=Path, required=True)
        g.add_argument("--r11-7-config", type=Path, required=True)
        g.add_argument("--r11-8-config", type=Path, required=True)
        g.add_argument("--stage0", type=Path, required=True)
        g.add_argument("--dataset", type=Path, required=True)
        g.add_argument("--shared-manifest", type=Path, required=True)
        g.add_argument("--shared-sha256", type=str, required=True)
        g.add_argument("--model-lock", type=Path, required=True)
        g.add_argument("--model-index", type=Path, required=True)
        g.add_argument("--dense-models-dir", type=Path, required=True)
        g.add_argument("--sample", type=Path, required=True)
        g.add_argument("--dev-sample", type=Path, required=True)
        g.add_argument("--r11-7-ref-csv", type=Path, required=True)
        g.add_argument("--r11-5-scene-csv", type=Path, required=True)
        g.add_argument("--cache-dir", type=Path, required=True)
        g.add_argument("--out", type=Path, required=True)
        if cmd_name == "run_gpu":
            g.add_argument("--smoke", action="store_true")
            g.add_argument("--slot-shard", type=str, default=None)
            g.add_argument("--cache-only", action="store_true")

    args = p.parse_args()
    if args.cmd == "prep_lsd":
        cmd_prep_lsd(args)
    elif args.cmd == "parity_40":
        cmd_parity_40(args)
    else:
        cmd_run_gpu(args)


if __name__ == "__main__":
    main()
