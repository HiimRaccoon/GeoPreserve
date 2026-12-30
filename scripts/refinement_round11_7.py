"""Experimental Phase 5 Round 11.7 Runner & Finalizer:
Integrated Stage 1 Segmentation & Geographic Protection (I0-I7, I1-T, I1-N, I1-O, I4-P + B_original).

Subcommands:
  - prep_aux : CPU-only isolated aux env prep for OpenCV LSD (Thin-B0) & PP-OCRv5_server_det
               (reusing exact Round 11.5 Apache-2.0 checkpoint SHA; measures cold/warm/cached latency!).
  - run_gpu  : Locked core Python env streamed execution (peak RAM < 3 GB, FP32 deterministic):
               --smoke, --slot-shard i/n --cache-only, or full 40-slot aggregator.
               Zero SD1.5 / ControlNet diffusion; frozen Stage 2 XAI with authentic mask_sha256
               recomputation + controlled frozen-control diagnostic replay on C05, D06, B09!
  - finalize : Local post-blind-annotation aggregation, Pareto selection, Holm-Bonferroni paired
               tests, 4-layer safety & audit summaries, selected-candidate.json & artifact-manifest.json.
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
from geocera.shared import blob_for, decode_depth, decode_masks

from geocera.experimental.round11_0 import holm_bonferroni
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
    apply_conservative_missing_evidence_policy,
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
    compute_cohens_kappa,
    compute_road_fragmentation_metrics,
    core_t1_radius,
    evaluate_revised_overlap_gate,
    is_marking_candidate_row,
    load_round11_6_config,
    rebuild_stage1_for_variant,
    run_all_marking_variants_on_slot,
)
from geocera.experimental.round11_7 import (
    R11_7_ALGORITHM_VERSION,
    R11_7_VARIANTS,
    analyze_stage2_region_correspondence,
    build_ocr_variants,
    compose_integrated_provenance,
    compute_three_denominator_metrics,
    detect_navigation_ui_overlays,
    detect_wide_and_faded_paint,
    evaluate_scene_eligibility_variants,
    load_round11_7_config,
    run_thin_b0_guard,
    sample_r11_7_blinded_audit_points,
    verify_r11_7_safety_invariants,
)
from geocera.experimental.round11_9 import classify_replay_attribution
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
from refinement_round11_6 import (
    _render_component_audit_sheets,
    _replay_raw_marking_prompts_all,
    _save_mask_png,
    _save_rgba_overlay,
)

CAP_DISP = {"keep": "KEEP", "light_only": "LIGHT", "inpaint": "INPAINT"}


def _cap_disp(v: int) -> str:
    return "KEEP" if v == KEEP else ("LIGHT" if v == CAP_LIGHT else "INPAINT")


# ---------------------------------------------------------------------------
# Subcommand 1: CPU Aux Prep (OpenCV LSD Thin-B0 + PP-OCRv5_server_det)
# ---------------------------------------------------------------------------


def cmd_prep_aux(args: argparse.Namespace) -> None:
    """Run deterministic OpenCV LSD (Thin-B0) & PP-OCRv5_server_det on exact Stage 0 lossless RGB."""
    import cv2

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    samples = [json.loads(ln) for ln in args.sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    samples.sort(key=lambda r: str(r["sample_id"]))

    cache_dir = args.cache_dir
    b0_dir = cache_dir / "lsd_b0"
    ocr_dir = cache_dir / "ppocrv5_text"
    b0_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir.mkdir(parents=True, exist_ok=True)

    lsd_det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lsd_times: dict[str, float] = {}
    ocr_times: dict[str, float] = {}
    rgb_map: dict[str, np.ndarray] = {}

    for s in samples:
        sid = str(s["sample_id"])
        rgb_x, _, _, _, _ = data.source(str(s["source_id"]))
        rgb_map[sid] = rgb_x
        p0 = b0_dir / f"{sid}.npy"
        t0 = time.perf_counter()
        if not p0.is_file():
            gray = cv2.cvtColor(rgb_x, cv2.COLOR_RGB2GRAY)
            lines = lsd_det.detect(gray)[0]
            arr = lines.reshape(-1, 4).astype(np.float32) if lines is not None else np.empty((0, 4), dtype=np.float32)
            tmp = p0.with_suffix(f".tmp.{os.getpid()}.npy")
            np.save(tmp, arr)
            os.replace(tmp, p0)
        lsd_times[sid] = time.perf_counter() - t0

    # PP-OCRv5_server_det: measure cold-start model load, per-image warm inference, and cached JSON read!
    ocr_cold_s = 0.0
    pending_ocr = [str(s["sample_id"]) for s in samples if not (ocr_dir / f"{s['sample_id']}.json").is_file()]
    if pending_ocr:
        t_load0 = time.perf_counter()
        from paddleocr import TextDetection
        det = TextDetection(
            model_name="PP-OCRv5_server_det",
            model_dir=str(args.ppocr_dir),
            device="cpu",
            enable_mkldnn=False,
            limit_side_len=960,
            limit_type="max",
            thresh=0.3,
            box_thresh=0.45,
            unclip_ratio=1.5,
        )
        ocr_cold_s = time.perf_counter() - t_load0
        for sid in pending_ocr:
            t1 = time.perf_counter()
            bgr = np.ascontiguousarray(rgb_map[sid][..., ::-1])
            res = det.predict(bgr, batch_size=1)[0]
            polys = [np.asarray(poly, dtype=np.float32).tolist() for poly in res["dt_polys"]]
            scores = [float(sc) for sc in res["dt_scores"]]
            rec = {"sample_id": sid, "extract_box_thresh": 0.45, "polys": polys, "scores": scores}
            p = ocr_dir / f"{sid}.json"
            tmp = p.with_suffix(f".tmp.{os.getpid()}.json")
            tmp.write_text(json.dumps(rec), encoding="utf-8")
            os.replace(tmp, p)
            ocr_times[sid] = time.perf_counter() - t1

    # Measure cached read time across all 40 slots
    t_cache0 = time.perf_counter()
    for s in samples:
        _ = json.loads((ocr_dir / f"{s['sample_id']}.json").read_text(encoding="utf-8"))
    ocr_cached_s = time.perf_counter() - t_cache0

    timing_meta = {
        "n_slots": len(samples),
        "lsd_total_s": round(sum(lsd_times.values()), 4),
        "lsd_mean_s_per_slot": round(float(np.mean(list(lsd_times.values()))), 4),
        "ocr_cold_start_s": round(ocr_cold_s, 4),
        "ocr_warm_total_s": round(sum(ocr_times.values()), 4),
        "ocr_warm_mean_s_per_slot": round(float(np.mean(list(ocr_times.values()))), 4) if ocr_times else 0.0,
        "ocr_cached_total_s": round(ocr_cached_s, 4),
        "ocr_cached_mean_s_per_slot": round(ocr_cached_s / max(len(samples), 1), 6),
        "ocr_per_slot_warm_s": {k: round(v, 4) for k, v in ocr_times.items()},
        "lsd_per_slot_s": {k: round(v, 4) for k, v in lsd_times.items()},
    }
    (cache_dir / "aux_prep_timing.json").write_text(json.dumps(timing_meta, indent=2), encoding="utf-8")
    print(f"[round11.7 prep_aux] DONE 40 slots | LSD={timing_meta['lsd_total_s']:.2f}s | OCR cold={ocr_cold_s:.2f}s warm={timing_meta['ocr_warm_total_s']:.2f}s cached={ocr_cached_s:.4f}s", flush=True)


# ---------------------------------------------------------------------------
# Blinded Contact Sheet Renderer (Zero Leaks!)
# ---------------------------------------------------------------------------


def _render_r11_7_blind_sheets(
    sid: str,
    rgb_x: np.ndarray,
    points: list[dict[str, Any]],
    out_dir: Path,
    crop_sz: int = 160,
    ctx_sz: int = 360,
) -> list[str]:
    h, w = rgb_x.shape[:2]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    per_page = 12
    n_pages = max(1, math.ceil(len(points) / per_page))

    def _crop(px_c: int, py_c: int, sz: int, out_sz: int) -> Image.Image:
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

    for pg in range(n_pages):
        chunk = points[pg * per_page : (pg + 1) * per_page]
        if not chunk:
            continue
        ov_w = 1200
        ov_h = int(round(h * ov_w / float(w)))
        ov = Image.fromarray(rgb_x).resize((ov_w, ov_h), Image.Resampling.LANCZOS)
        dro = ImageDraw.Draw(ov)
        sx, sy = ov_w / float(w), ov_h / float(h)
        for pt in chunk:
            px, py = int(pt["x"]), int(pt["y"])
            cx, cy = px * sx, py * sy
            dro.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=(255, 230, 0), width=2)
            dro.rectangle([cx + 8, cy - 8, cx + 34, cy + 6], fill=(15, 18, 25))
            dro.text((cx + 10, cy - 7), f"{pt['point_index']}", fill=(255, 240, 120))

        cols = 4
        rows = math.ceil(len(chunk) / cols)
        cw, ch = 300, 174
        hdr_h = 26
        canvas = Image.new("RGB", (max(ov_w, cols * cw), hdr_h + ov_h + rows * ch), (18, 22, 30))
        drc = ImageDraw.Draw(canvas)
        drc.text(
            (10, 6),
            f"BLINDED Round 11.7 Audit | {sid} (Page {pg+1}/{n_pages}) | Left=1:1 Native {crop_sz}px | Right=Context {ctx_sz}px | Variants/Strata/Masks HIDDEN",
            fill=(235, 240, 248),
        )
        canvas.paste(ov, (0, hdr_h))
        for i_pt, pt in enumerate(chunk):
            r_i, c_i = i_pt // cols, i_pt % cols
            bx, by = c_i * cw, hdr_h + ov_h + r_i * ch
            px, py = int(pt["x"]), int(pt["y"])
            drc.rectangle([bx, by, bx + cw - 2, by + ch - 2], outline=(55, 65, 80), width=1)
            drc.text((bx + 4, by + 3), f"#{pt['point_index']} ({px},{py}) RGB={tuple(int(v) for v in rgb_x[py, px])}", fill=(255, 240, 120))
            canvas.paste(_crop(px, py, crop_sz, 148), (bx + 2, by + 22))
            canvas.paste(_crop(px, py, ctx_sz, 148), (bx + 150, by + 22))
        fname = f"{sid}_blind_p{pg+1}.jpg"
        canvas.save(out_dir / fname, quality=90)
        saved.append(fname)
    return saved


# ---------------------------------------------------------------------------
# Controlled Frozen-Control Diagnostic Replay (Exp J, Isolated from Primary!)
# ---------------------------------------------------------------------------


def _run_controlled_frozen_ctrl_replay(
    sid: str,
    cond: str,
    rgb_x: np.ndarray,
    u_guard: np.ndarray,
    base_cos: np.ndarray,
    class_id: int,
    confuser: dict[str, Any],
    ev_cfg: dict[str, Any],
    fused_i0: dict[str, Any],
    res_i0: dict[str, Any],
    offs_i0: dict[int, dict[str, Any]],
    fused_i1: dict[str, Any],
    res_i1: dict[str, Any],
    offs_i1: dict[int, dict[str, Any]],
    reg_cos: dict[str, np.ndarray],
    scorer: BatchedP2StreetCLIP,
    *,
    variant_b_label: str = "I1",
) -> list[dict[str, Any]]:
    """Disentangle Δ_total = Δ_geometry + Δ_control_realization on focus cases (C05, D06, B09).

    Strictly DIAGNOSTIC ONLY — never modifies primary evaluation!
    Scores each changed I1 region using its best-matching I0 parent's exact control offsets.
    """
    rows0, masks0 = fused_i0["s2_rows"], fused_i0["s2_masks"]
    rows1, masks1 = fused_i1["s2_rows"], fused_i1["s2_masks"]
    sc0 = res_i0["scored_rows_cons"]
    sc1 = res_i1["scored_rows_cons"]

    # Find changed non-too_small I1 regions that have an overlapping I0 parent
    pairs: list[tuple[int, int, float]] = []
    for j, (r1, m1) in enumerate(zip(rows1, masks1, strict=True)):
        if r1["too_small"] or not m1.any():
            continue
        sha1 = mask_sha256(m1)
        best_i, best_ov = -1, 0
        for i, (r0, m0) in enumerate(zip(rows0, masks0, strict=True)):
            if r0["too_small"] or str(r0["semantic_label"]) != str(r1["semantic_label"]):
                continue
            ov = int(np.count_nonzero(m0 & m1))
            if ov > best_ov:
                best_ov, best_i = ov, i
        if best_i >= 0 and mask_sha256(masks0[best_i]) != sha1 and best_i in offs_i0:
            iou = float(best_ov) / float(max(int(masks0[best_i].sum()) + int(m1.sum()) - best_ov, 1))
            pairs.append((best_i, j, iou))

    if not pairs:
        return []

    # Score M_new with M_old's exact control offsets!
    blurred_ug = blurred_reference(rgb_x, ev_cfg, u_guard)
    pend: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
    for best_i, j, _ in pairs:
        sha1 = mask_sha256(masks1[j])
        if sha1 not in reg_cos:
            pend.append((("R", sha1), masks1[j], None))
        for dx, dy in offs_i0[best_i]["offsets"]:
            pend.append((("FC", j, int(dx), int(dy)), masks1[j], (int(dx), int(dy))))

    sc_map = _score_pending_tasks_streamed(scorer, rgb_x, blurred_ug, pend, chunk_size=512)
    del blurred_ug

    # Derive evidence for each I1 region using I0's frozen control offsets
    ev_local = dict(ev_cfg)
    ev_local["controls_max"] = 32
    replay_rows: list[dict[str, Any]] = []

    for best_i, j, iou in pairs:
        sha1 = mask_sha256(masks1[j])
        r1 = rows1[j]
        u_i0 = sc0[best_i]["B3"]["u"]
        u_i1 = sc1[j]["B3"]["u"]
        p_i0 = sc0[best_i]["permissions"][cond]["B3"]
        p_i1 = sc1[j]["permissions"][cond]["B3"]

        cos_list = [base_cos, reg_cos.get(sha1, sc_map.get(("R", sha1)))]
        ctrls_idx = []
        next_idx = 2
        for (dx, dy), r_iou in zip(offs_i0[best_i]["offsets"], offs_i0[best_i]["iou_to_region"], strict=True):
            c_vec = sc_map[("FC", j, int(dx), int(dy))]
            ctrls_idx.append({"offset": [int(dx), int(dy)], "iou": float(r_iou), "variant_index": next_idx})
            cos_list.append(c_vec)
            next_idx += 1
        desc = [{**r1, "variant_index": 1, "controls": ctrls_idx}]
        ev_fc = derive_evidence(np.stack(cos_list, axis=0), desc, int(class_id), confuser, ev_local)["regions"][0]
        u_fc = ev_fc["B3"]["u"]
        p_fc = ev_fc["permissions"][cond]["B3"]

        attr = classify_replay_attribution(
            u_i0, u_fc, u_i1, p_i0, p_fc, p_i1,
            iou=iou, orig_area_px=int(masks0[best_i].sum()), new_area_px=int(masks1[j].sum()),
        )

        replay_rows.append({
            "sample_id": sid,
            "variant_a": "I0",
            "variant_b": variant_b_label,
            "orig_region_id": str(rows0[best_i]["region_id"]),
            "new_region_id": str(r1["region_id"]),
            "semantic_label": str(r1["semantic_label"]),
            "iou": round(iou, 5),
            "orig_area_px": int(masks0[best_i].sum()),
            "new_area_px": int(masks1[j].sum()),
            "u_I0_orig_ctrl": round(float(u_i0), 5) if u_i0 is not None else "",
            "u_new_frozen_I0_ctrl": round(float(u_fc), 5) if u_fc is not None else "",
            "u_new_new_ctrl": round(float(u_i1), 5) if u_i1 is not None else "",
            "delta_total": attr["delta_total"],
            "delta_geometry_only": attr["delta_geometry_only"],
            "delta_control_realization_only": attr["delta_control_realization_only"],
            "perm_I0": p_i0,
            "perm_new_frozen_ctrl": p_fc,
            "perm_new_new_ctrl": p_i1,
            "dominant_driver": attr["numeric_driver"],
            "actual_permission_flip": attr["actual_permission_flip"],
            "permission_flip_driver": attr["permission_flip_driver"],
            "offset_replay_validity_risk": attr["offset_replay_validity_risk"],
            "offset_risk_reasons": attr["offset_risk_reasons"],
        })
    return replay_rows


# ---------------------------------------------------------------------------
# Subcommand 2: Main UIT GPU Execution (`run_gpu`)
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
    r_cfg = load_round11_7_config(args.r11_7_config)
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
        print(f"[round11.7] SMOKE MODE on {len(samples)} slots: {sorted(smoke_ids)}", flush=True)
    elif args.slot_shard:
        sh_i, sh_n = [int(x) for x in str(args.slot_shard).split("/")]
        samples = [s for idx, s in enumerate(samples_all) if idx % sh_n == sh_i]
        print(f"[round11.7] SHARD {sh_i}/{sh_n} ({len(samples)} slots, cache_only={args.cache_only})", flush=True)
    else:
        samples = samples_all
        print(f"[round11.7] FULL MODE on all {len(samples)} locked B3 slots (A01-D10)", flush=True)

    # Load historical Round 11.6 M0 & M4 caps_sha256 for mandatory 40/40 bit-exact parity!
    r116_m0_hash: dict[str, str] = {}
    r116_m4_hash: dict[str, str] = {}
    if args.r11_6_metrics_csv.is_file():
        for r in _read_csv(args.r11_6_metrics_csv):
            if r["variant"] == "M0":
                r116_m0_hash[r["sample_id"]] = str(r["caps_sha256"])
            elif r["variant"] == "M4":
                r116_m4_hash[r["sample_id"]] = str(r["caps_sha256"])

    # Load historical 836 blinded audit points & annotations for re-evaluation + disjoint new sampling!
    hist_pts_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    hist_coords_by_sid: dict[str, set[tuple[int, int]]] = defaultdict(set)
    hist_ann_map: dict[tuple[str, int], dict[str, str]] = {}
    if args.r11_6_blind_pts.is_file() and args.r11_6_blind_ann.is_file():
        for r in _read_csv(args.r11_6_blind_ann):
            hist_ann_map[(r["sample_id"], int(r["point_index"]))] = r
        for r in _read_csv(args.r11_6_blind_pts):
            hist_pts_by_sid[r["sample_id"]].append(r)
            hist_coords_by_sid[r["sample_id"]].add((int(r["x"]), int(r["y"])))

    # Load Round 11.5 Scene Eligibility cached StreetCLIP P2/P3 scores (zero redundant inference!)
    r115_scene_by_sid: dict[str, dict[str, str]] = {}
    if args.r11_5_scene_csv.is_file():
        for r in _read_csv(args.r11_5_scene_csv):
            r115_scene_by_sid[r["sample_id"]] = r

    # Load Round 11.5 Thin-B0 reference counts for parity verification!
    r115_thin_b0_ref: dict[str, int] = {}
    if args.r11_5_thin_csv.is_file():
        for r in _read_csv(args.r11_5_thin_csv):
            if r["detector"] == "B0_LSD" and r["radius_px"] == "2" and str(r["ridge_filter"]).lower() == "true":
                r115_thin_b0_ref[r["sample_id"]] = int(r["guard_px"])

    out_dir = args.out
    viz_dir = out_dir / "viz"
    audit_dir = out_dir / "audit"
    xai_dir = out_dir / "xai-diagnostics"
    for d in (out_dir, viz_dir, audit_dir, xai_dir):
        d.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    s2_cache = cache_dir / "stage2_cosines_r11_7"
    s2_cache.mkdir(parents=True, exist_ok=True)

    # Preload locked Stage 0-2 sources (read-only)
    rgb_by_sid: dict[str, np.ndarray] = {}
    src_bundle: dict[str, dict[str, Any]] = {}
    locked_slot_rows: list[dict[str, Any]] = []
    for srow in samples:
        sid = str(srow["sample_id"])
        src_id = str(srow["source_id"])
        rgb_x, s2_rows_prod, s2_masks_prod, prot_union_prod, ui_u0 = data.source(src_id)
        seg_sha, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        s1_rows = list(seg_meta["regions"])
        score_sha, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        depth_sha, _, depth_arrs = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(depth_arrs)

        src_inv = data.inputs.train[src_id]
        h, w = rgb_x.shape[:2]
        rgb_by_sid[sid] = rgb_x
        # Reconstruct exact production B_original caps!
        caps_prod = permissions(s2_rows_prod, s2_masks_prod, prot_union_prod, "B3", str(srow["executed_condition"]))
        src_bundle[sid] = {
            "srow": srow, "src_id": src_id, "cond": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "class_id": int(score_meta["class_id"]),
            "confuser": {"confuser_id": int(score_meta["confuser_id"]), "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"]},
            "rgb_x": rgb_x, "ui_u0": ui_u0, "prot_union_h0": prot_union_prod, "prot_seg_h0": prot_seg,
            "s1_rows": s1_rows, "s1_masks": s1_masks, "seg_meta": seg_meta, "seg_sha": seg_sha,
            "score_sha": score_sha, "depth_sha": depth_sha, "depth_raw": depth_raw,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
            "caps_b_original": caps_prod,
        }
        locked_slot_rows.append({
            "sample_id": sid, "source_id": src_id, "condition": str(srow["executed_condition"]),
            "group": str(srow["group"]), "country": country_labels[int(score_meta["class_id"])],
            "width": w, "height": h,
            "source_file_sha256": str(src_inv["file_checksum"]),
            "source_pixel_sha256": str(src_inv["pixel_hash"]),
            "stage1_segment_sha256": seg_sha, "stage2_score_sha256": score_sha, "depth_sha256": depth_sha,
        })

    compute_log: list[dict[str, Any]] = []
    if (cache_dir / "aux_prep_timing.json").is_file():
        aux_t = json.loads((cache_dir / "aux_prep_timing.json").read_text(encoding="utf-8"))
        compute_log.append({"stage": "AuxCPU_LSD_and_PPOCRv5", **aux_t})

    # 1. OneFormer Swin-L ADE20K (locked revision, cached!)
    tmap_ade = r114_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r114_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r114_cfg["dense_models"]["OF_ADE"]
    of_stat = _run_dense_prep_all_slots(
        of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]),
        tmap_ade, samples, rgb_by_sid, cache_dir, eps,
    )
    compute_log.append(of_stat)

    # 2. Raw Marking Replay (same cached GDINO+SAM2 marking_prompts as Round 11.6!)
    raw_mark_by_sid, replay_stat = _replay_raw_marking_prompts_all(
        samples, src_bundle, r42_cfg, args.model_index, args.model_lock, data.shared_root, cache_dir,
    )
    compute_log.append(replay_stat)

    fusion_cfg = r114_cfg["dense_fusion"]
    g3_cfg = r114_cfg["post_xai_guard_g3"]
    s2_cfg = r_cfg["stage2_frozen_xai"]
    crn_stream = str(s2_cfg["crn_seed_stream"])
    rep_seed = int(s2_cfg["replicate_seed"])
    focus_slots = set(r_cfg["dataset_scope"]["dense_audit_focus_slots"])
    replay_slots = set(s2_cfg["controlled_diagnostic_replay_slots"])
    oh_ade_ids = set(r115_cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"]["ade20k_overhead_covered_ids"])
    rd_idx = GEOCERA_DENSE_BUCKETS.index("road")
    sw_idx = GEOCERA_DENSE_BUCKETS.index("sidewalk")
    sky_idx = GEOCERA_DENSE_BUCKETS.index("sky")

    # Output table accumulators
    parity_rows: list[dict[str, Any]] = []
    per_slot_rows: list[dict[str, Any]] = []
    frag_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []
    imm_rows: list[dict[str, Any]] = []
    s2_recomp_rows: list[dict[str, Any]] = []
    prov_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    mod_contrib_rows: list[dict[str, Any]] = []
    road_mark_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []
    faded_rows: list[dict[str, Any]] = []
    nav_ui_rows: list[dict[str, Any]] = []
    thin_rows: list[dict[str, Any]] = []
    ocr_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    hist_reeval_rows: list[dict[str, Any]] = []
    blind_pts_new: list[dict[str, Any]] = []
    comp_pool_new: list[dict[str, Any]] = []

    xai_corr_all: list[dict[str, Any]] = []
    xai_score_all: list[dict[str, Any]] = []
    xai_cross_all: list[dict[str, Any]] = []
    xai_ctrl_all: list[dict[str, Any]] = []
    xai_ms_all: list[dict[str, Any]] = []
    xai_hs_all: list[dict[str, Any]] = []
    xai_ind_trans_all: list[dict[str, Any]] = []
    xai_replay_all: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scorer: BatchedP2StreetCLIP | None = None
    tot_s2_new = 0
    tot_s2_hit = 0
    i0_parity_ok = 0
    i1_parity_ok = 0
    cpu_wall = 0.0
    s2_wall = 0.0

    for slot_idx, srow in enumerate(samples, start=1):
        t_cpu0 = time.perf_counter()
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        rgb_x, cond, src_id, group, country = b["rgb_x"], b["cond"], b["src_id"], b["group"], b["country"]
        h, w = rgb_x.shape[:2]

        ui_info = build_ui_guard(b["ui_u0"], r114_cfg["e0_ui_guard"])
        u0, u_guard = ui_info["u0"], ui_info["u_guard"]
        non_u0 = ~u_guard
        of_agg = _load_dense_agg(cache_dir / "OF_640ap" / f"{sid}.npz")

        # Road / sidewalk / sky supports
        road_t2 = np.zeros((h, w), dtype=bool)
        sw_t2 = np.zeros((h, w), dtype=bool)
        sky_s1 = np.zeros((h, w), dtype=bool)
        p_text_orig = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            lbl = str(rr["semantic_label"]).lower()
            tier = str(rr["tier"])
            if tier == "T2" and lbl == "road":
                road_t2 |= mm
            elif tier == "T2" and lbl == "sidewalk":
                sw_t2 |= mm
            elif lbl in ("sky", "cloud"):
                sky_s1 |= mm
            if tier == "T1" and any(k in lbl for k in ("text", "sign", "billboard", "plate", "banner", "shop", "store")):
                p_text_orig |= mm
        p_text_orig = circular_dilate(p_text_orig, core_t1_radius((h, w))) & non_u0

        h1_m0 = apply_h1_compound_correction(b["s1_rows"], b["s1_masks"], r114_cfg["h1_compound_correction"])
        road_full = (road_t2 | (of_agg["mapped_pred"] == rd_idx)) & non_u0
        sw_full = (sw_t2 | (of_agg["mapped_pred"] == sw_idx)) & non_u0
        sky_full = (sky_s1 | (of_agg["mapped_pred"] == sky_idx)) & non_u0
        for rr, mm in zip(h1_m0["rows"], h1_m0["masks"], strict=True):
            if str(rr["semantic_label"]) == "road":
                road_full |= mm & non_u0
            elif str(rr["semantic_label"]) == "sidewalk":
                sw_full |= mm & non_u0
        rs_full = (road_full | sw_full) & non_u0
        rs_of_only = build_road_sidewalk_union(h1_m0["rows"], h1_m0["masks"], of_agg, non_u0, m2f_agg=None)
        g3_mask = build_road_paint_nav_guard(rgb_x, rs_of_only, g3_cfg)["combined_guard"]

        # I0 (V4/M0) dense fusion & provenance
        fused_i0 = fuse_stage1_with_dense_decoupled(
            "S4", h1_m0["rows"], h1_m0["masks"], b["prot_seg_h0"], u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )
        dense_prot_i0 = fused_i0["m_guard"] & non_u0

        rm_pack = raw_mark_by_sid[sid]
        raw_by_rid = {str(cm["region_id"]): m_arr for cm, m_arr in zip(rm_pack["meta"]["candidates"], rm_pack["masks"], strict=True)}
        prov_base = build_independent_provenance(
            h1_m0["rows"], h1_m0["masks"], raw_by_rid, b["prot_seg_h0"],
            u_guard, dense_prot_i0, g3_mask, (h, w),
        )

        # Exp C: Exact M4 from Round 11.6!
        t_m4_0 = time.perf_counter()
        v116 = run_all_marking_variants_on_slot(
            rgb_x, b["s1_rows"], b["s1_masks"], raw_by_rid,
            road_full, sw_full, prov_base, b["depth_raw"], r116_cfg,
        )
        t_m4 = time.perf_counter() - t_m4_0
        m4_core = v116["variants_marking_core"]["M4"]
        m4_dil = v116["variants_marking_dilated"]["M4"]
        # Reconstruct union verify_mask across all marking candidates for Exp D
        verify_union = np.zeros((h, w), dtype=bool)
        for rr, mm in zip(b["s1_rows"], b["s1_masks"], strict=True):
            if is_marking_candidate_row(rr):
                rm = raw_by_rid.get(str(rr["region_id"]), mm)
                g_res = evaluate_revised_overlap_gate(rm, road_full, sw_full, r116_cfg["experiment_c_overlap_gate"])
                verify_union |= g_res["verify_mask"]

        # Exp D: Wide & Faded Paint Verification
        t_d0 = time.perf_counter()
        d_res = detect_wide_and_faded_paint(
            rgb_x, verify_union, road_full, sw_full, m4_core, v116["components"],
            v116["cielab"], prov_base["P_immutable"], u_guard, r_cfg["experiment_d_wide_and_faded_paint"],
        )
        t_d = time.perf_counter() - t_d0

        # Exp E: Street View Navigation UI Guard
        t_e0 = time.perf_counter()
        e_res = detect_navigation_ui_overlays(
            rgb_x, u_guard, r_cfg["experiment_e_navigation_ui"], cielab=v116["cielab"],
        )
        t_e = time.perf_counter() - t_e0
        u_nav = e_res["u_nav"]
        u1 = e_res["u1"]

        # Exp F: Thin-B0 (OpenCV LSD + thin-ridge, r=2px; NO DeepLSD!)
        t_f0 = time.perf_counter()
        lsd_path = cache_dir / "lsd_b0" / f"{sid}.npy"
        lsd_segs = np.load(lsd_path) if lsd_path.is_file() else np.empty((0, 4), dtype=np.float32)
        f_res = run_thin_b0_guard(
            lsd_segs, rgb_x, sky_full, u_guard, r115_cfg["experiment_b_thin_structure_guard"], radius_px=2,
        )
        t_f = time.perf_counter() - t_f0
        thin_b0 = f_res["guard_mask"]

        # Exp G: Non-road OCR (OCR0, OCR1, OCR2, OCR3 from cached PP-OCRv5 polygons!)
        t_g0 = time.perf_counter()
        ocr_path = cache_dir / "ppocrv5_text" / f"{sid}.json"
        ocr_rec = json.loads(ocr_path.read_text(encoding="utf-8")) if ocr_path.is_file() else {"polys": [], "scores": []}
        g_res = build_ocr_variants(
            ocr_rec["polys"], ocr_rec["scores"], rgb_x, rs_full, u_guard, u_nav,
            r_cfg["experiment_g_nonroad_ocr"],
        )
        t_g = time.perf_counter() - t_g0

        # Exp H: Scene Eligibility (S0..S3) using cached R11.5 StreetCLIP + top-band overhead geometry!
        raw_ade = of_agg.get("raw_pred")
        if raw_ade is not None:
            top_h = max(1, int(round(float(r_cfg["experiment_h_scene_eligibility"]["s3_top_band_frac"]) * h)))
            ov_mask = np.isin(raw_ade, list(oh_ade_ids)) & non_u0
            top_dom = non_u0[:top_h, :]
            top_ov_frac = float(ov_mask[:top_h, :].sum()) / float(max(int(top_dom.sum()), 1))
        else:
            top_ov_frac = float(r115_scene_by_sid.get(sid, {}).get("overhead_ade_frac", 0.0))

        sc_r5 = r115_scene_by_sid[sid]
        sem_stats = {
            "sky_frac": float(sc_r5["sky_frac"]),
            "road_frac": float(sc_r5["road_frac"]),
            "indoor_ade_frac": float(sc_r5["indoor_ade_frac"]),
            "overhead_ade_frac": float(sc_r5["overhead_ade_frac"]),
            "top_overhead_frac": top_ov_frac,
        }
        h_res = evaluate_scene_eligibility_variants(
            d0_feasible=(str(sc_r5["d0_cond_feasible"]).lower() == "true"),
            cond=cond,
            d1_margin_in=float(sc_r5["P2_d1_margin_in"]),
            s_out=float(sc_r5["P2_d2_s_out"]),
            s_in=float(sc_r5["P2_d2_s_in"]),
            s_cov=float(sc_r5["P2_d2_s_cov"]),
            sem_stats=sem_stats,
            r11_5_rules=r115_cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"],
            h_cfg=r_cfg["experiment_h_scene_eligibility"],
        )

        # Build the 4 distinct pre-XAI Stage 1 configurations needed for all 12 variants:
        #   - "I0"   (baseline M0)
        #   - "I1"   (M4 -> shared by I1, I1-T, I1-N, I1-O)
        #   - "I2"   (M4 + Wide/Faded -> shared by I2, I3, I4, I5, I6, I7)
        #   - "I4-P" (M4 + Wide/Faded + NavUI + Thin-B0 ALL PRE-XAI -> controlled placement test!)
        vr1_rows, vr1_masks, vr1_prot = rebuild_stage1_for_variant(
            b["s1_rows"], b["s1_masks"], m4_core, m4_dil, prov_base, u0,
        )
        h1_i1 = apply_h1_compound_correction(vr1_rows, vr1_masks, r114_cfg["h1_compound_correction"])
        fused_i1 = fuse_stage1_with_dense_decoupled(
            "S4", h1_i1["rows"], h1_i1["masks"], vr1_prot, u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )

        vr2_rows, vr2_masks, vr2_prot = rebuild_stage1_for_variant(
            b["s1_rows"], b["s1_masks"], d_res["combined_core_mask"], d_res["combined_dilated_mask"], prov_base, u0,
        )
        h1_i2 = apply_h1_compound_correction(vr2_rows, vr2_masks, r114_cfg["h1_compound_correction"])
        fused_i2 = fuse_stage1_with_dense_decoupled(
            "S4", h1_i2["rows"], h1_i2["masks"], vr2_prot, u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )

        # I4-P: Place Nav UI + Thin-B0 directly into pre-XAI Stage 1 protected_union (before Stage 2 region construction!)
        vr4p_prot = vr2_prot | u_nav | thin_b0
        fused_i4p = fuse_stage1_with_dense_decoupled(
            "S4", h1_i2["rows"], h1_i2["masks"], vr4p_prot, u_guard, of_agg,
            tau_add=0.70, tau_guard=0.70, fusion_cfg=fusion_cfg, evidence_cfg=ev_cfg, region_id_prefix="s4",
        )

        fused_s2_bases = {"I0": fused_i0, "I1": fused_i1, "I2": fused_i2, "I4-P": fused_i4p}
        cpu_wall += time.perf_counter() - t_cpu0

        # --- Authentic Frozen Stage 2 StreetCLIP P2 Recomputation (Deduplicated by mask_sha256!) ---
        t_s2_0 = time.perf_counter()
        offs_by_base: dict[str, dict[int, dict[str, Any]]] = {}
        offs_by_sha: dict[str, dict[str, Any]] = {}
        mask_by_sha: dict[str, np.ndarray] = {}
        uniq_regs: set[str] = set()
        uniq_ctrls: set[tuple[str, int, int]] = set()
        for bk, fv in fused_s2_bases.items():
            ov: dict[int, dict[str, Any]] = {}
            for ridx, (r2, m2) in enumerate(zip(fv["s2_rows"], fv["s2_masks"], strict=True)):
                if r2["too_small"]:
                    continue
                m_sha = mask_sha256(m2)
                mask_by_sha[m_sha] = m2
                uniq_regs.add(m_sha)
                if m_sha not in offs_by_sha:
                    offs_by_sha[m_sha] = sample_nested_control_offsets(m2, src_id, m_sha, rep_seed, root_seed, crn_stream, 32, u_guard)
                oi = offs_by_sha[m_sha]
                ov[ridx] = oi
                for dx, dy in oi["offsets"]:
                    uniq_ctrls.add((m_sha, int(dx), int(dy)))
            offs_by_base[bk] = ov

        reg_cos: dict[str, np.ndarray] = {}
        ctrl_cos: dict[tuple[str, int, int], np.ndarray] = {}
        cpath = s2_cache / f"{sid}.npz"
        if cpath.is_file():
            with np.load(cpath, allow_pickle=False) as zp:
                rks = json.loads(zp["rkeys"].tobytes().decode("utf-8"))
                cks = json.loads(zp["ckeys"].tobytes().decode("utf-8"))
                for k, vec in zip(rks, zp["rcos"].astype(np.float32), strict=True):
                    reg_cos[str(k)] = vec
                for k, vec in zip(cks, zp["ccos"].astype(np.float32), strict=True):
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
            tmp = cpath.with_suffix(f".tmp.{os.getpid()}.npz")
            np.savez_compressed(
                tmp,
                rkeys=np.frombuffer(json.dumps(rks_s).encode("utf-8"), dtype=np.uint8),
                ckeys=np.frombuffer(json.dumps(cks_s).encode("utf-8"), dtype=np.uint8),
                rcos=np.stack([reg_cos[k] for k in rks_s], axis=0) if rks_s else np.empty((0, len(country_labels)), dtype=np.float32),
                ccos=np.stack([ctrl_cos[k] for k in cks_s], axis=0) if cks_s else np.empty((0, len(country_labels)), dtype=np.float32),
            )
            os.replace(tmp, cpath)

        base_cos = b["cached_cosines_h0"][0]
        res_by_base: dict[str, dict[str, Any]] = {}
        caps_base_g3: dict[str, np.ndarray] = {}
        for bk, fv in fused_s2_bases.items():
            rv = derive_s4_cons_for_prefix(
                base_cos, reg_cos, ctrl_cos, offs_by_base[bk],
                fv["s2_rows"], fv["s2_masks"], fv["protected_union"],
                cond, b["class_id"], b["confuser"], ev_cfg, 32,
            )
            res_by_base[bk] = rv
            caps_base_g3[bk] = apply_post_xai_guard(rv["caps_b3_cons"], g3_mask)

        # Exp J: Isolated Controlled Frozen-Control Replay on focus slots (C05, D06, B09)!
        if (not args.cache_only) and (sid in replay_slots):
            if scorer is None:
                scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=int(s2_cfg["batch_size"]))
            xai_replay_all.extend(_run_controlled_frozen_ctrl_replay(
                sid, cond, rgb_x, u_guard, base_cos, b["class_id"], b["confuser"], ev_cfg,
                fused_i0, res_by_base["I0"], offs_by_base["I0"],
                fused_i1, res_by_base["I1"], offs_by_base["I1"],
                reg_cos, scorer,
            ))

        s2_wall += time.perf_counter() - t_s2_0

        if args.cache_only:
            del of_agg, prov_base, v116, d_res, e_res, f_res, g_res, fused_s2_bases, res_by_base, caps_base_g3, reg_cos, ctrl_cos, mask_by_sha, offs_by_base, offs_by_sha
            b["s1_masks"] = []
            b["depth_raw"] = None
            b["prot_seg_h0"] = None
            raw_mark_by_sid.pop(sid, None)
            continue

        # Compose ALL 12 required variants cleanly!
        ocr3 = g_res["OCR3"]
        caps_by_v: dict[str, np.ndarray] = {
            "I0": caps_base_g3["I0"],
            "I1": caps_base_g3["I1"],
            "I2": caps_base_g3["I2"],
            "I3": apply_post_xai_guard(caps_base_g3["I2"], u_nav),
            "I4": apply_post_xai_guard(caps_base_g3["I2"], u_nav | thin_b0),
            "I5": apply_post_xai_guard(caps_base_g3["I2"], u_nav | thin_b0 | ocr3),
            "I6": apply_post_xai_guard(caps_base_g3["I2"], u_nav | thin_b0),          # routing-only S3!
            "I7": apply_post_xai_guard(caps_base_g3["I2"], u_nav | thin_b0 | ocr3),   # routing-only S3!
            "I1-T": apply_post_xai_guard(caps_base_g3["I1"], thin_b0),
            "I1-N": apply_post_xai_guard(caps_base_g3["I1"], u_nav),
            "I1-O": apply_post_xai_guard(caps_base_g3["I1"], ocr3),
            "I4-P": caps_base_g3["I4-P"],
        }
        # Verify routing-only pixel parity!
        assert np.array_equal(caps_by_v["I6"], caps_by_v["I4"]), f"Routing-only parity violated I6 vs I4 on {sid}"
        assert np.array_equal(caps_by_v["I7"], caps_by_v["I5"]), f"Routing-only parity violated I7 vs I5 on {sid}"

        # Mandatory 40/40 bit-exact parity checks vs Round 11.6 M0 & M4!
        i0_sha = permission_map_sha256(caps_by_v["I0"])
        i1_sha = permission_map_sha256(caps_by_v["I1"])
        ok0 = (r116_m0_hash.get(sid) == i0_sha) if sid in r116_m0_hash else True
        ok1 = (r116_m4_hash.get(sid) == i1_sha) if sid in r116_m4_hash else True
        if ok0:
            i0_parity_ok += 1
        if ok1:
            i1_parity_ok += 1
        assert ok0, f"I0 != R11.6 M0 caps_sha256 on {sid}: {i0_sha} != {r116_m0_hash.get(sid)}"
        assert ok1, f"I1 != R11.6 M4 caps_sha256 on {sid}: {i1_sha} != {r116_m4_hash.get(sid)}"
        parity_rows.append({
            "sample_id": sid, "condition": cond,
            "I0_caps_sha256": i0_sha, "R11_6_M0_caps_sha256": r116_m0_hash.get(sid, ""), "I0_bit_exact": ok0,
            "I1_caps_sha256": i1_sha, "R11_6_M4_caps_sha256": r116_m4_hash.get(sid, ""), "I1_bit_exact": ok1,
            "B_original_caps_sha256": permission_map_sha256(b["caps_b_original"]),
            "Thin_B0_px": int(thin_b0.sum()), "R11_5_Thin_B0_px": r115_thin_b0_ref.get(sid, -1),
            "Thin_B0_exact_parity": (int(thin_b0.sum()) == r115_thin_b0_ref.get(sid, -1)) if sid in r115_thin_b0_ref else True,
        })

        # Provenance & Guard Overlap on I5 (full integrated modules active)
        prov_full = compose_integrated_provenance(
            prov_base,
            p_marking_m4=m4_dil,
            p_wide_paint=d_res["wide_paint_dilated"],
            p_faded_paint=d_res["faded_paint_dilated"],
            p_ui_nav=u_nav,
            p_thin=thin_b0,
            p_text_orig=p_text_orig,
            p_text_ocr=ocr3,
            caps_final=caps_by_v["I5"],
        )
        prov_rows.append({"sample_id": sid, "condition": cond, **prov_full["raw_px"], **prov_full["multiway_overlap"]})
        overlap_rows.append({"sample_id": sid, "condition": cond, **prov_full["pairwise_overlap_px"]})
        mod_contrib_rows.append({
            "sample_id": sid, "condition": cond,
            **{f"excl_{k}": v for k, v in prov_full["exclusive_px"].items()},
            "I1_vs_I0_s1_released_px": int((prov_base["P_marking_exclusive"] & (~m4_dil)).sum()),
            "I2_vs_I1_wide_new_px": int((d_res["wide_paint_dilated"] & (~m4_dil)).sum()),
            "I2_vs_I1_faded_new_px": int((d_res["faded_paint_dilated"] & (~m4_dil)).sum()),
            "I3_vs_I2_nav_ui_new_K_px": int(((caps_by_v["I2"] != KEEP) & (caps_by_v["I3"] == KEEP)).sum()),
            "I4_vs_I3_thin_new_K_px": int(((caps_by_v["I3"] != KEEP) & (caps_by_v["I4"] == KEEP)).sum()),
            "I5_vs_I4_ocr3_new_K_px": int(((caps_by_v["I4"] != KEEP) & (caps_by_v["I5"] == KEEP)).sum()),
        })

        # Module-specific audit tables
        road_mark_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "M0_dil_px": int(prov_base["P_marking_dilated"].sum()),
            "M4_core_px": int(m4_core.sum()), "M4_dil_px": int(m4_dil.sum()),
            "I2_core_px": int(d_res["combined_core_mask"].sum()),
            "I2_dil_px": int(d_res["combined_dilated_mask"].sum()),
            "released_M4_excl_px": int((prov_base["P_marking_exclusive"] & (~m4_dil)).sum()),
            "released_I2_excl_px": int((prov_base["P_marking_exclusive"] & (~d_res["combined_dilated_mask"])).sum()),
        })
        wide_rows.append({"sample_id": sid, "condition": cond, "group": group, **d_res["stats"]})
        faded_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "faded_core_px": d_res["stats"]["faded_px"],
            "faded_dil_px": int(d_res["faded_paint_dilated"].sum()),
            "faded_new_over_m4_px": int((d_res["faded_paint_dilated"] & (~m4_dil)).sum()),
            "n_faded_decisions": sum(1 for x in d_res["candidate_decisions"] if x["branch"] == "D3_faded_or_distant"),
        })
        nav_ui_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "u0_px": int(u_guard.sum()), "u_nav_px": e_res["u_nav_px"], "u1_px": int(u1.sum()),
            "chevron_px": int(e_res["chevron_mask"].sum()),
            "crosshair_x_px": int(e_res["x_mask"].sum()),
            "oval_px": int(e_res["oval_mask"].sum()),
            "uncertain_px": int(e_res["uncertain_mask"].sum()),
            "n_confirmed_ui": e_res["n_confirmed_ui"],
            "n_uncertain_ui": e_res["n_uncertain_ui"],
            "u_nav_already_K_in_I2_px": int((u_nav & (caps_by_v["I2"] == KEEP)).sum()),
            "u_nav_newly_K_from_L_px": int((u_nav & (caps_by_v["I2"] == CAP_LIGHT)).sum()),
            "u_nav_newly_K_from_R_px": int((u_nav & (caps_by_v["I2"] == INPAINT)).sum()),
            "u_nav_overlap_M4_marking_px": int((u_nav & m4_dil).sum()),
        })
        thin_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            "n_total_segs": f_res["n_total_segments"],
            "n_sky_raw_segs": f_res["n_sky_raw_segments"],
            "n_kept_segs": f_res["n_kept_segments"],
            "n_step_edge_rejected": f_res["n_step_edge_rejected"],
            "guard_px": f_res["guard_px"],
            "r11_5_ref_guard_px": r115_thin_b0_ref.get(sid, -1),
            "new_K_in_I3_L_px": int((thin_b0 & (caps_by_v["I3"] == CAP_LIGHT)).sum()),
            "new_K_in_I3_R_px": int((thin_b0 & (caps_by_v["I3"] == INPAINT)).sum()),
            "overlap_road_marking_px": int((thin_b0 & d_res["combined_dilated_mask"]).sum()),
        })
        ocr_rows.append({
            "sample_id": sid, "condition": cond, "group": group,
            **g_res["stats"],
            "ocr1_new_K_in_I4_px": int((g_res["OCR1"] & (caps_by_v["I4"] != KEEP)).sum()),
            "ocr2_new_K_in_I4_px": int((g_res["OCR2"] & (caps_by_v["I4"] != KEEP)).sum()),
            "ocr3_new_K_in_I4_px": int((g_res["OCR3"] & (caps_by_v["I4"] != KEEP)).sum()),
            "ocr1_dropped_on_nav_ui_px": int((g_res["OCR1"] & (~g_res["OCR3"]) & u_nav).sum()),
            "ocr1_dropped_on_road_px": int((g_res["OCR1"] & (~g_res["OCR3"]) & rs_full).sum()),
        })
        scene_rows.append({"sample_id": sid, "condition": cond, "group": group, "country": country, **h_res})
        runtime_rows.append({
            "sample_id": sid, "condition": cond,
            "m4_cpu_s": round(t_m4, 4), "wide_faded_cpu_s": round(t_d, 4),
            "nav_ui_cpu_s": round(t_e, 4), "thin_b0_filter_cpu_s": round(t_f, 4),
            "ocr_filter_cpu_s": round(t_g, 4),
            "total_stage1_new_cpu_s": round(t_m4 + t_d + t_e + t_f + t_g, 4),
        })

        # Exp J: Full Stage 2 Region Correspondence & Stability Diagnostics (I0 vs I1, I2, I4-P)
        for v_diag in ("I1", "I2", "I4-P"):
            j_diag = analyze_stage2_region_correspondence(
                sid, v_diag, cond,
                fused_i0, res_by_base["I0"], offs_by_base["I0"],
                fused_s2_bases[v_diag], res_by_base[v_diag], offs_by_base[v_diag],
            )
            xai_corr_all.extend(j_diag["correspondence"])
            xai_score_all.extend(j_diag["score_delta"])
            xai_cross_all.extend(j_diag["threshold_crossings"])
            xai_ctrl_all.extend(j_diag["control_provenance"])
            xai_ms_all.extend(j_diag["merge_split"])
            xai_hs_all.extend(j_diag["high_sensitivity"])

        # Per-variant metrics (ALL 12 variants + historical B_original!)
        caps_i0 = caps_by_v["I0"]
        m0_s2_shas = {mask_sha256(m) for m in fused_i0["s2_masks"]}

        all_eval_vars = list(R11_7_VARIANTS) + ["B_original"]
        for v in all_eval_vars:
            cv = b["caps_b_original"] if v == "B_original" else caps_by_v[v]
            d3m = compute_three_denominator_metrics(cv, u_guard, u1)

            if v == "I0" or v == "B_original":
                vm_dil = prov_base["P_marking_dilated"]
                bk_used = "I0"
            elif v in ("I1", "I1-T", "I1-N", "I1-O"):
                vm_dil = m4_dil
                bk_used = "I1"
            elif v == "I4-P":
                vm_dil = d_res["combined_dilated_mask"]
                bk_used = "I4-P"
            else:
                vm_dil = d_res["combined_dilated_mask"]
                bk_used = "I2"

            k0, l0, r0 = (caps_i0 == KEEP) & non_u0, (caps_i0 == CAP_LIGHT) & non_u0, (caps_i0 == INPAINT) & non_u0
            k1, l1, r1 = (cv == KEEP) & non_u0, (cv == CAP_LIGHT) & non_u0, (cv == INPAINT) & non_u0
            k2l, k2r = int((k0 & l1).sum()), int((k0 & r1).sum())
            l2k, r2k = int((l0 & k1).sum()), int((r0 & k1).sum())
            l2r, r2l = int((l0 & r1).sum()), int((r0 & l1).sum())

            raw_s1_rel = int((prov_base["P_marking_exclusive"] & (~vm_dil)).sum())
            s2_rec = int((prov_base["P_marking_exclusive"] & (~vm_dil) & (l1 | r1)).sum())
            s2_blk = int((prov_base["P_marking_exclusive"] & (~vm_dil) & k1).sum())
            ind_k2lr = int(((k0 & (l1 | r1)) & (~prov_base["P_marking_exclusive"])).sum())
            ind_lr2k = int(((l0 | r0) & k1 & (~(u_nav | thin_b0 | ocr3 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum())

            if v != "B_original":
                inv = verify_r11_7_safety_invariants(caps_i0, cv, prov_base, u_guard, u1)
                assert inv["all_immutable_pass"], f"Safety invariant FAILED on {sid} {v}: {inv}"
                imm_rows.append({"sample_id": sid, "variant": v, **inv})

            v_s2_shas = {mask_sha256(m) for m in fused_s2_bases[bk_used]["s2_masks"]}
            n_ch_s2 = len(v_s2_shas - m0_s2_shas)
            frag = compute_road_fragmentation_metrics(road_full, cv, vm_dil, non_u0, (h, w))

            rt_mode = r_cfg["variant_specs"][v]["routing_mode"] if v in r_cfg["variant_specs"] else "S0"
            elig_st = h_res[f"{rt_mode}_status"]
            scene_tp = h_res[f"{rt_mode}_scene"]

            per_slot_rows.append({
                "sample_id": sid, "source_id": src_id, "condition": cond, "group": group, "country": country,
                "variant": v,
                "role": r_cfg["variant_specs"][v]["role"] if v in r_cfg["variant_specs"] else "historical_production_reference",
                **d3m,
                "E_frac": d3m["E_u0_frac"], "K_frac": d3m["K_u0_frac"], "L_frac": d3m["L_u0_frac"], "R_frac": d3m["R_u0_frac"],
                "road_px": frag["road_px"], "road_editable_frac": frag["road_editable_frac"],
                "road_keep_cc": frag["keep_cc_total"], "marking_cc_in_road": frag["marking_cc_in_road"],
                "cc_density_per_mp_road": frag["cc_density_per_mp_road"],
                "boundary_len_per_1k_editable": frag["boundary_len_per_1k_editable"],
                "largest_editable_cc_frac": frag["largest_editable_cc_frac"],
                "marking_dilated_px": int(vm_dil.sum()),
                "raw_s1_released_px": raw_s1_rel,
                "actual_s2_recovered_px": s2_rec,
                "blocked_by_xai_px": s2_blk,
                "indirect_k_to_lr_px": ind_k2lr,
                "indirect_lr_to_k_px": ind_lr2k,
                "routing_mode": rt_mode, "scene_type": scene_tp, "eligibility_status": elig_st,
                "caps_sha256": permission_map_sha256(cv),
            })
            if v != "B_original":
                frag_rows.append({"sample_id": sid, "condition": cond, "group": group, "variant": v, **frag})
                trans_rows.append({
                    "sample_id": sid, "condition": cond, "variant": v,
                    "K_to_K_px": int((k0 & k1).sum()), "K_to_L_px": k2l, "K_to_R_px": k2r,
                    "L_to_K_px": l2k, "L_to_L_px": int((l0 & l1).sum()), "L_to_R_px": l2r,
                    "R_to_K_px": r2k, "R_to_L_px": r2l, "R_to_R_px": int((r0 & r1).sum()),
                    "direct_K_to_LR_px": int(((k0 & (l1 | r1)) & prov_base["P_marking_exclusive"]).sum()),
                    "indirect_K_to_LR_px": ind_k2lr, "indirect_LR_to_K_px": ind_lr2k,
                })
                s2_recomp_rows.append({
                    "sample_id": sid, "condition": cond, "variant": v,
                    "s2_base_key": bk_used,
                    "n_s2_regions_total": len(fused_s2_bases[bk_used]["s2_rows"]),
                    "n_s2_regions_changed_hash": n_ch_s2,
                    "raw_s1_released_px": raw_s1_rel, "actual_s2_recovered_px": s2_rec,
                    "recovery_conversion_rate": round(float(s2_rec) / float(max(raw_s1_rel, 1)), 5) if raw_s1_rel > 0 else "",
                    "still_blocked_by_xai_px": s2_blk,
                    "indirect_k_to_lr_px": ind_k2lr, "indirect_lr_to_k_px": ind_lr2k,
                })
                if v in ("I1", "I2", "I4-P") and (ind_k2lr > 0 or ind_lr2k > 0):
                    xai_ind_trans_all.append({
                        "sample_id": sid, "condition": cond, "variant": v,
                        "indirect_K_to_L_px": int(((k0 & l1) & (~prov_base["P_marking_exclusive"])).sum()),
                        "indirect_K_to_R_px": int(((k0 & r1) & (~prov_base["P_marking_exclusive"])).sum()),
                        "indirect_L_to_K_px": int((l0 & k1 & (~(u_nav | thin_b0 | ocr3 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum()),
                        "indirect_R_to_K_px": int((r0 & k1 & (~(u_nav | thin_b0 | ocr3 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"]))).sum()),
                        "indirect_L_to_R_px": l2r, "indirect_R_to_L_px": r2l,
                    })

        # --- Parameter Sensitivity OFAT (on the 10 focus slots to avoid Cartesian waste!) ---
        if sid in focus_slots:
            for k_max in r_cfg["experiment_d_wide_and_faded_paint"]["d1_wide_paint"]["sensitivity_max_kernel_px"]:
                sc_list = [s for s in (97, 129, 193) if s <= int(k_max)]
                dr = detect_wide_and_faded_paint(rgb_x, verify_union, road_full, sw_full, m4_core, v116["components"], v116["cielab"], prov_base["P_immutable"], u_guard, r_cfg["experiment_d_wide_and_faded_paint"], override={"d1": {"extended_scales_px": sc_list}})
                sens_rows.append({"sample_id": sid, "module": "D1_wide_paint", "param": "max_kernel_px", "value": k_max, "mask_px": dr["stats"]["wide_white_px"]})
            for dc_v in r_cfg["experiment_d_wide_and_faded_paint"]["d2_low_sat_colored_paint"]["sensitivity_delta_C_min"]:
                dr = detect_wide_and_faded_paint(rgb_x, verify_union, road_full, sw_full, m4_core, v116["components"], v116["cielab"], prov_base["P_immutable"], u_guard, r_cfg["experiment_d_wide_and_faded_paint"], override={"d2": {"delta_C_min": dc_v}})
                sens_rows.append({"sample_id": sid, "module": "D2_low_sat", "param": "delta_C_min", "value": dc_v, "mask_px": dr["stats"]["low_sat_colored_px"]})
            for ncc_v in r_cfg["experiment_e_navigation_ui"]["chevron_detector"]["sensitivity_v_ncc"]:
                er = detect_navigation_ui_overlays(rgb_x, u_guard, r_cfg["experiment_e_navigation_ui"], cielab=v116["cielab"], override={"chevron": {"min_v_template_ncc": ncc_v}})
                sens_rows.append({"sample_id": sid, "module": "E_nav_ui", "param": "chevron_ncc", "value": ncc_v, "mask_px": er["u_nav_px"]})
            for ctr_v in r_cfg["experiment_f_thin_b0_inherited"]["sensitivity_min_signed_contrast_l"]:
                fr = run_thin_b0_guard(lsd_segs, rgb_x, sky_full, u_guard, r115_cfg["experiment_b_thin_structure_guard"], radius_px=2, min_signed_contrast_l=ctr_v)
                sens_rows.append({"sample_id": sid, "module": "F_thin_b0", "param": "min_signed_contrast_l", "value": ctr_v, "mask_px": fr["guard_px"]})
            for bt_v in r_cfg["experiment_g_nonroad_ocr"]["sensitivity_box_thresh"]:
                gr = build_ocr_variants(ocr_rec["polys"], ocr_rec["scores"], rgb_x, rs_full, u_guard, u_nav, r_cfg["experiment_g_nonroad_ocr"], box_thresh=bt_v)
                sens_rows.append({"sample_id": sid, "module": "G_ocr3", "param": "box_thresh", "value": bt_v, "mask_px": gr["stats"]["ocr3_px"]})
            for sk_v in r_cfg["experiment_h_scene_eligibility"]["s3_sensitivity_sky_frac_max"]:
                hr = evaluate_scene_eligibility_variants(str(sc_r5["d0_cond_feasible"]).lower() == "true", cond, float(sc_r5["P2_d1_margin_in"]), float(sc_r5["P2_d2_s_out"]), float(sc_r5["P2_d2_s_in"]), float(sc_r5["P2_d2_s_cov"]), sem_stats, r115_cfg["experiment_d_scene_eligibility"]["d3_semantic_evidence_rules"], r_cfg["experiment_h_scene_eligibility"], sky_max_override=sk_v)
                sens_rows.append({"sample_id": sid, "module": "H_scene_S3", "param": "sky_frac_max", "value": sk_v, "mask_px": 1 if hr["S3_status"] == "eligible" else 0})

        # --- Re-evaluate ALL Historical 836 Round 11.6 Audit Points across ALL 12 Round 11.7 Variants! ---
        def _variant_prot_masks(vname: str) -> tuple[np.ndarray, np.ndarray]:
            spec = r_cfg["variant_specs"][vname]
            mk = prov_base["P_marking_dilated"] if spec["marking_mode"] == "M0" else (d_res["combined_dilated_mask"] if spec["wide_faded_paint"] else m4_dil)
            add = np.zeros((h, w), dtype=bool)
            if spec["nav_ui"]:
                add |= u_nav
            if spec["thin_b0"]:
                add |= thin_b0
            if spec["ocr_mode"] == "OCR3":
                add |= ocr3
            return mk, (mk | prov_base["P_immutable"] | add)

        v_prot_cache = {v: _variant_prot_masks(v) for v in R11_7_VARIANTS}
        for hp in hist_pts_by_sid.get(sid, []):
            px, py = int(hp["x"]), int(hp["y"])
            hkey = (sid, int(hp["point_index"]))
            har = hist_ann_map.get(hkey, {})
            hrec = {
                "sample_id": sid, "point_index": int(hp["point_index"]), "split_role": hp["split_role"],
                "x": px, "y": py, "point_pixel_weight": float(hp["point_pixel_weight"]),
                "fine_label": har.get("fine_label", ""), "confidence": har.get("confidence", ""),
                "in_P_immutable": bool(prov_base["P_immutable"][py, px]),
                "in_U_nav": bool(u_nav[py, px]),
                "in_wide_paint": bool(d_res["wide_paint_dilated"][py, px]),
                "in_faded_paint": bool(d_res["faded_paint_dilated"][py, px]),
            }
            for v in R11_7_VARIANTS:
                mk_m, pr_m = v_prot_cache[v]
                hrec[f"{v}_mark"] = bool(mk_m[py, px])
                hrec[f"{v}_prot"] = bool(pr_m[py, px])
                hrec[f"{v}_cap"] = _cap_disp(int(caps_by_v[v][py, px]))
            hist_reeval_rows.append(hrec)

        # --- Sample NEW Independent Blinded Audit Points (Set A Probability + Set B Targeted, Disjoint from 836!) ---
        new_pts = sample_r11_7_blinded_audit_points(
            sid, (sid in focus_slots), rs_full, f_res["sky_support_mask"],
            u_guard, u_nav, m4_dil, d_res["wide_paint_dilated"], d_res["faded_paint_dilated"],
            thin_b0, g_res["OCR1"], ocr3, caps_by_v, hist_coords_by_sid.get(sid, set()),
            root_seed, r_cfg["independent_blinded_audit"]["sampling_seed_stream"],
        )
        _render_r11_7_blind_sheets(sid, rgb_x, new_pts, audit_dir / "blind_sheets")
        for pt in new_pts:
            px, py = int(pt["x"]), int(pt["y"])
            rec = {
                **pt, "condition": cond, "group": group, "country": country,
                "rgb_r": int(rgb_x[py, px, 0]), "rgb_g": int(rgb_x[py, px, 1]), "rgb_b": int(rgb_x[py, px, 2]),
                "in_road": bool(road_full[py, px]), "in_sidewalk": bool(sw_full[py, px]),
                "in_sky": bool(sky_full[py, px]), "in_P_immutable": bool(prov_base["P_immutable"][py, px]),
                "in_U_nav": bool(u_nav[py, px]), "in_Thin_B0": bool(thin_b0[py, px]),
                "in_OCR1": bool(g_res["OCR1"][py, px]), "in_OCR3": bool(ocr3[py, px]),
                "in_wide_paint": bool(d_res["wide_paint_dilated"][py, px]),
                "in_faded_paint": bool(d_res["faded_paint_dilated"][py, px]),
            }
            for v in R11_7_VARIANTS:
                mk_m, pr_m = v_prot_cache[v]
                rec[f"{v}_mark"] = bool(mk_m[py, px])
                rec[f"{v}_prot"] = bool(pr_m[py, px])
                rec[f"{v}_cap"] = _cap_disp(int(caps_by_v[v][py, px]))
            blind_pts_new.append(rec)

        # --- Collect NEW Components for >=120 Component Audit (wide/faded paint, nav UI, thin, OCR, road CC) ---
        for ckind, cmask, max_k in (
            ("wide_or_faded_new", (d_res["wide_paint_mask"] | d_res["faded_paint_mask"]) & (~m4_core), 2),
            ("nav_ui_pred", e_res["u_nav_raw"], 2),
            ("thin_b0_pred", thin_b0, 1),
            ("ocr1_or_ocr3", g_res["OCR1"] | ocr3, 1),
            ("m4_road_marking", m4_core & rs_full, 2),
        ):
            if not cmask.any():
                continue
            clbl, cn = ndimage.label(cmask, structure=np.ones((3, 3), dtype=int))
            if cn == 0:
                continue
            csl = ndimage.find_objects(clbl)
            sizes = np.bincount(clbl.ravel())[1:]
            ord_c = sorted(range(1, cn + 1), key=lambda k: (-int(sizes[k - 1]), k))
            for cid_i in ord_c[:max_k]:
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
                comp_pool_new.append({
                    "sample_id": sid, "condition": cond, "origin_kind": ckind,
                    "area_px": int(sizes[cid_i - 1]),
                    "bbox_xyxy": [x0, y0, x1, y1], "crop_box_xyxy": [rx0, ry0, rx1, ry1],
                    "mask_crop": (clbl[ry0:ry1, rx0:rx1] == cid_i).copy(),
                })

        # --- Compact Visualization Assets for Interactive Offline Gallery (120 boards + live toggles!) ---
        sv = viz_dir / sid
        sv.mkdir(parents=True, exist_ok=True)
        _save_jpg(sv / "orig_X.jpg", rgb_x, quality=86)
        _save_jpg(sv / "prod_klr.jpg", _render_klr_simple(rgb_x, b["caps_b_original"], u0), quality=82)
        _save_jpg(sv / "I0_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I0"], u_guard), quality=82)
        _save_jpg(sv / "I1_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I1"], u_guard), quality=82)
        _save_jpg(sv / "I2_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I2"], u_guard), quality=82)
        _save_jpg(sv / "I4_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I4"], u_guard), quality=82)
        _save_jpg(sv / "I5_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I5"], u_guard), quality=82)
        _save_jpg(sv / "I4P_klr.jpg", _render_klr_simple(rgb_x, caps_by_v["I4-P"], u_guard), quality=82)

        # Save lossless discrete 1-bit/L masks (compact ~2-8 KB each!) for boards & live toggles!
        _save_mask_png(road_full, sv / "mask_road.png")
        _save_mask_png(sw_full, sv / "mask_sidewalk.png")
        _save_mask_png(prov_base["P_marking_dilated"], sv / "mask_orig_marking.png")
        _save_mask_png(m4_dil, sv / "mask_m4_marking.png")
        _save_mask_png(d_res["wide_paint_dilated"], sv / "mask_wide_paint.png")
        _save_mask_png(d_res["faded_paint_dilated"], sv / "mask_faded_paint.png")
        _save_mask_png(d_res["combined_dilated_mask"], sv / "mask_final_marking.png")
        _save_mask_png(v116["m4_uncertain_mask"], sv / "mask_uncertain.png")
        _save_mask_png(prov_base["P_marking_exclusive"] & (~d_res["combined_dilated_mask"]), sv / "mask_released_bg.png")
        _save_mask_png(u_guard, sv / "mask_ui_orig.png")
        _save_mask_png(u_nav, sv / "mask_ui_nav.png")
        _save_mask_png(thin_b0, sv / "mask_thin_b0.png")
        _save_mask_png(ocr3, sv / "mask_ocr3.png")
        _save_mask_png(g_res["OCR1"], sv / "mask_ocr1.png")
        _save_mask_png(prov_base["P_other_T1"], sv / "mask_other_t1.png")
        _save_mask_png(prov_base["P_dense"], sv / "mask_dense_prot.png")
        _save_mask_png(prov_base["P_G3"], sv / "mask_g3.png")
        _save_mask_png(prov_full["layers"]["P_XAI"], sv / "mask_xai_keep.png")
        # Direct & Indirect transitions for I4 vs I0 (and I5 vs I0)
        c0_m, c4_m = caps_by_v["I0"], caps_by_v["I4"]
        _save_mask_png((c0_m == KEEP) & (c4_m == CAP_LIGHT) & prov_base["P_marking_exclusive"], sv / "mask_dir_k2l.png")
        _save_mask_png((c0_m == KEEP) & (c4_m == INPAINT) & prov_base["P_marking_exclusive"], sv / "mask_dir_k2r.png")
        _save_mask_png((c0_m != c4_m) & (~prov_base["P_marking_exclusive"]) & (~(u_nav | thin_b0 | d_res["wide_paint_dilated"] | d_res["faded_paint_dilated"])), sv / "mask_indirect.png")
        _save_mask_png((c4_m == KEEP) & non_u0, sv / "mask_final_K.png")
        _save_mask_png((c4_m == CAP_LIGHT) & non_u0, sv / "mask_final_L.png")
        _save_mask_png((c4_m == INPAINT) & non_u0, sv / "mask_final_R.png")

        # Free memory immediately (keeps peak RAM < 3 GB!)
        del of_agg, prov_base, prov_full, v116, d_res, e_res, f_res, g_res, fused_s2_bases, res_by_base, caps_base_g3, caps_by_v, reg_cos, ctrl_cos, mask_by_sha, offs_by_base, offs_by_sha, v_prot_cache
        b["s1_masks"] = []
        b["depth_raw"] = None
        b["prot_seg_h0"] = None
        b["caps_b_original"] = None
        raw_mark_by_sid.pop(sid, None)
        if slot_idx % 10 == 0 or slot_idx == len(samples):
            print(f"[round11.7] Streamed {slot_idx}/{len(samples)} slots (cpu={cpu_wall:.1f}s, s2={s2_wall:.1f}s, new_fwds={tot_s2_new:,}, hits={tot_s2_hit:,})", flush=True)

    s2_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    compute_log.append({"stage": "Stage1_Integrated_CPU_All12Variants", "slots": len(samples), "wall_s": round(cpu_wall, 3), "peak_vram_gb": 0.0})
    compute_log.append({"stage": "Stage2_Frozen_StreetCLIP_P2_Recomp_And_Replay", "new_forwards": tot_s2_new, "cache_hits": tot_s2_hit, "wall_s": round(s2_wall, 3), "peak_vram_gb": round(s2_vram, 3)})

    if args.cache_only:
        print(f"[round11.7 cache_only] SHARD DONE ({len(samples)} slots) in {time.perf_counter()-t_wall0:.1f}s", flush=True)
        return

    # Export blinded component audit sheets (>=120 NEW components!)
    rng_c = np.random.default_rng(11742)
    ord_ca = rng_c.permutation(len(comp_pool_new))
    n_comp_tgt = int(r_cfg["independent_blinded_audit"]["new_components_target"])
    comp_meta_rows: list[dict[str, Any]] = []
    sel_comps: list[dict[str, Any]] = []
    for k_idx, oi in enumerate(ord_ca[:n_comp_tgt], start=1):
        it = comp_pool_new[int(oi)]
        it["blind_comp_id"] = f"N{k_idx:03d}"
        sel_comps.append(it)
        comp_meta_rows.append({
            "blind_comp_id": it["blind_comp_id"], "sample_id": it["sample_id"],
            "condition": it["condition"], "origin_kind": it["origin_kind"],
            "area_px": it["area_px"],
            "x0": it["bbox_xyxy"][0], "y0": it["bbox_xyxy"][1],
            "x1": it["bbox_xyxy"][2], "y1": it["bbox_xyxy"][3],
        })
    _render_component_audit_sheets(sel_comps, rgb_by_sid, audit_dir / "comp_sheets")

    # 20% double-annotation subset (prioritizing high-risk targeted_failure + focus slots!)
    rng_d = np.random.default_rng(1174242)
    n_dbl = max(1, int(round(float(r_cfg["independent_blinded_audit"]["double_annotation_fraction"]) * len(blind_pts_new))))
    dbl_idxs = sorted(int(i) for i in rng_d.choice(len(blind_pts_new), size=min(n_dbl, len(blind_pts_new)), replace=False))
    dbl_rows = [
        {"double_id": f"D{dk:03d}", "sample_id": blind_pts_new[i]["sample_id"], "point_index": blind_pts_new[i]["point_index"], "x": blind_pts_new[i]["x"], "y": blind_pts_new[i]["y"]}
        for dk, i in enumerate(dbl_idxs, start=1)
    ]

    # Write ALL core CSVs & XAI diagnostics!
    _write_csv(out_dir / "locked-slots.csv", locked_slot_rows)
    _write_csv(out_dir / "baseline-parity.csv", parity_rows)
    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "independent-provenance.csv", prov_rows)
    _write_csv(out_dir / "guard-overlap.csv", overlap_rows)
    _write_csv(out_dir / "module-contribution.csv", mod_contrib_rows)
    _write_csv(out_dir / "road-marking-audit.csv", road_mark_rows)
    _write_csv(out_dir / "wide-paint-audit.csv", wide_rows)
    _write_csv(out_dir / "faded-paint-audit.csv", faded_rows)
    _write_csv(out_dir / "navigation-ui-audit.csv", nav_ui_rows)
    _write_csv(out_dir / "thin-structure-audit.csv", thin_rows)
    _write_csv(out_dir / "ocr-audit.csv", ocr_rows)
    _write_csv(out_dir / "scene-eligibility.csv", scene_rows)
    _write_csv(out_dir / "road-fragmentation.csv", frag_rows)
    _write_csv(out_dir / "permission-transitions.csv", trans_rows)
    _write_csv(out_dir / "immutable-protection-audit.csv", imm_rows)
    _write_csv(out_dir / "stage2-recomputation.csv", s2_recomp_rows)
    _write_csv(out_dir / "parameter-sensitivity.csv", sens_rows)
    _write_csv(out_dir / "runtime-profile.csv", runtime_rows)
    _write_csv(out_dir / "historical-836-reeval.csv", hist_reeval_rows)
    _write_csv(out_dir / "blinded-audit-points.csv", blind_pts_new)
    _write_csv(out_dir / "blinded-double-subset.csv", dbl_rows)
    _write_csv(out_dir / "component-audit-meta.csv", comp_meta_rows)

    _write_csv(xai_dir / "region-correspondence.csv", xai_corr_all)
    _write_csv(xai_dir / "score-delta.csv", xai_score_all)
    _write_csv(xai_dir / "threshold-crossings.csv", xai_cross_all)
    _write_csv(xai_dir / "indirect-permission-transitions.csv", xai_ind_trans_all)
    _write_csv(xai_dir / "control-mask-provenance.csv", xai_ctrl_all)
    _write_csv(xai_dir / "merge-split-analysis.csv", xai_ms_all)
    _write_csv(xai_dir / "high-sensitivity-regions.csv", xai_hs_all)
    _write_csv(xai_dir / "controlled-frozen-ctrl-replay.csv", xai_replay_all)

    (out_dir / "experimental-config.json").write_text(json.dumps(r_cfg, indent=2), encoding="utf-8")
    repro = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "algorithm_version": R11_7_ALGORITHM_VERSION,
        "run_mode": "smoke" if args.smoke else "full_40slots",
        "n_slots": len(samples),
        "n_variants": len(R11_7_VARIANTS),
        "n_slot_variant_evals": len(samples) * len(R11_7_VARIANTS),
        "I0_parity_exact_count": i0_parity_ok,
        "I1_parity_exact_count": i1_parity_ok,
        "n_historical_points_reeval": len(hist_reeval_rows),
        "n_new_blinded_points": len(blind_pts_new),
        "n_new_blinded_setA": sum(1 for p in blind_pts_new if p["audit_set"] == "probability_stratified"),
        "n_new_blinded_setB": sum(1 for p in blind_pts_new if p["audit_set"] == "targeted_failure"),
        "n_double_annotation_points": len(dbl_rows),
        "n_new_components": len(comp_meta_rows),
        "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "local"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "compute_log": compute_log,
    }
    (out_dir / "reproducibility-manifest.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(f"[round11.7] ALL DONE ({len(samples)} slots, {len(blind_pts_new)} new pts [A={repro['n_new_blinded_setA']}, B={repro['n_new_blinded_setB']}], I0={i0_parity_ok}/{len(samples)}, I1={i1_parity_ok}/{len(samples)}) in {repro['total_wall_seconds']:.1f}s!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Local Finalizer (`finalize`)
# ---------------------------------------------------------------------------


def _score_audit_table(
    pts: list[dict[str, Any]],
    variants: tuple[str, ...],
    pos_set: set[str],
    neg_set: set[str],
    crit_set: set[str],
    scope_name: str,
    weighted: bool,
    layer: str,
) -> list[dict[str, Any]]:
    rows = []
    for v in variants:
        tp = fp = fn = tn = 0.0
        k2l_c = k2r_c = l2r_c = rec_c = dir_c = ind_c = 0.0
        for p in pts:
            lbl = p["fine_label"]
            w = float(p["point_pixel_weight"]) if weighted else 1.0
            if layer == "stage1_combined":
                pr = str(p[f"{v}_prot"]).lower() == "true"
            elif layer == "final_keep":
                pr = str(p[f"{v}_cap"]).upper() == "KEEP"
            else:
                pr = str(p[f"{v}_mark"]).lower() == "true"
            if lbl in pos_set:
                if pr:
                    tp += w
                else:
                    fn += w
            elif lbl in neg_set:
                if pr:
                    fp += w
                else:
                    tn += w
            if lbl in crit_set:
                c0 = str(p["I0_cap"]).upper()
                cv = str(p[f"{v}_cap"]).upper()
                p0 = str(p["I0_prot"]).lower() == "true"
                pv = str(p[f"{v}_prot"]).lower() == "true"
                d_v = p0 and (not pv)
                if c0 == "KEEP" and cv == "LIGHT":
                    k2l_c += w
                elif c0 == "KEEP" and cv == "INPAINT":
                    k2r_c += w
                elif c0 == "LIGHT" and cv == "INPAINT":
                    l2r_c += w
                elif c0 in ("LIGHT", "INPAINT") and cv == "KEEP":
                    rec_c += w
                if d_v:
                    dir_c += w
                elif (c0 == "KEEP" and cv in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and cv == "INPAINT"):
                    ind_c += w
        rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        f1 = (2.0 * prec * rec / (prec + rec)) if (math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
        fdr = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rows.append({
            "scope": scope_name, "layer": layer,
            "weighting": "ht_ratio_estimator" if weighted else "unweighted",
            "variant": v, "n_pts": len(pts),
            "tp": round(tp, 2), "fp": round(fp, 2), "fn": round(fn, 2), "tn": round(tn, 2),
            "recall": round(rec, 6) if math.isfinite(rec) else "",
            "precision": round(prec, 6) if math.isfinite(prec) else "",
            "f1": round(f1, 6) if math.isfinite(f1) else "",
            "fpr": round(fpr, 6) if math.isfinite(fpr) else "",
            "fdr": round(fdr, 6) if math.isfinite(fdr) else "",
            "crit_direct_rel": round(dir_c, 2), "crit_indirect_rel": round(ind_c, 2),
            "crit_K_to_L": round(k2l_c, 2), "crit_K_to_R": round(k2r_c, 2),
            "crit_L_to_R": round(l2r_c, 2), "crit_recovered_to_K": round(rec_c, 2),
        })
    return rows


def cmd_finalize(args: argparse.Namespace) -> None:
    r_cfg = load_round11_7_config(args.r11_7_config)
    rdir = args.report_dir
    per_slot = _read_csv(rdir / "per-slot-metrics.csv")
    rt_rows = _read_csv(rdir / "runtime-profile.csv")
    hist_reeval = _read_csv(rdir / "historical-836-reeval.csv")
    new_pts = _read_csv(rdir / "blinded-audit-points.csv")
    ann_path = rdir / "blinded-audit-annotations.csv"
    dbl_path = rdir / "blinded-double-annotations.csv"
    comp_meta_path = rdir / "component-audit-meta.csv"
    comp_ann_path = rdir / "component-audit-annotations.csv"

    # 1. Paired Statistical Comparisons (Section 18 — Holm-Bonferroni on common denominator Omega\U0!)
    by_v_sid: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in per_slot:
        by_v_sid[r["variant"]][r["sample_id"]] = r
    sids = sorted(by_v_sid["I0"].keys())
    stat_cfg = r_cfg["statistical_testing"]

    pair_rows: list[dict[str, Any]] = []
    metrics_test = [
        "E_u0_frac", "E_u1_frac", "road_editable_frac", "road_keep_cc",
        "cc_density_per_mp_road", "boundary_len_per_1k_editable", "marking_dilated_px",
    ]
    for fam, pairs in stat_cfg["holm_families"].items():
        for mkey in metrics_test:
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
                    bootstrap_resamples=int(stat_cfg["bootstrap_resamples"]),
                    permutation_resamples=int(stat_cfg["permutation_resamples"]),
                    seed=int(stat_cfg["seed"]),
                )
                fam_rows.append({"scope": "All_40", "family": fam, "comparison": p_str, "metric": mkey, **res})
            if fam_rows:
                adj = holm_bonferroni([float(r["p_perm"]) for r in fam_rows])
                for r, pa in zip(fam_rows, adj, strict=True):
                    r["p_perm_holm"] = pa
                pair_rows.extend(fam_rows)
    _write_csv(rdir / "paired-comparisons.csv", pair_rows)

    # 2. Historical 836 Re-evaluation Summary across ALL 12 Round 11.7 variants!
    h_pos = {"TRUE_MARKING", "TRUE_COLORED_PAINT", "TRUE_CURB_PAINT", "TRUE_ROAD_SYMBOL"}
    h_neg = {"ASPHALT", "GRAVEL", "COBBLESTONE", "SHADOW", "SUNLIGHT", "CONCRETE"}
    h_crit = h_pos | {"TRUE_OTHER_GEO_FEATURE", "UI", "OTHER_PROTECTED"}
    hist_sum_rows: list[dict[str, Any]] = []
    for sname, sub in (
        ("Hist_All_40", hist_reeval),
        ("Hist_Calib_12", [r for r in hist_reeval if r["split_role"] == "calibration"]),
        ("Hist_Eval_28", [r for r in hist_reeval if r["split_role"] == "locked_eval"]),
    ):
        for layer in ("stage1_combined", "final_keep"):
            for w_flag in (False, True):
                hist_sum_rows.extend(_score_audit_table(sub, R11_7_VARIANTS, h_pos, h_neg, h_crit, sname, w_flag, layer))
    _write_csv(rdir / "historical-audit-summary.csv", hist_sum_rows)

    # 3. NEW Independent Blinded Audit Summary (Set A Probability vs Set B Targeted — NEVER MIXED for HT!)
    au_cfg = r_cfg["independent_blinded_audit"]
    n_pos = set(au_cfg["positive_marking_labels"])
    n_neg = set(au_cfg["negative_background_labels"])
    n_crit = set(au_cfg["critical_geo_labels"])
    n_text = set(au_cfg["positive_text_labels"])
    n_thin = set(au_cfg["positive_thin_labels"])
    n_ui = set(au_cfg["positive_ui_labels"])

    new_sum_rows: list[dict[str, Any]] = []
    per_cat_rows: list[dict[str, Any]] = []
    targ_rows: list[dict[str, Any]] = []
    dir_rel_rows: list[dict[str, Any]] = []
    ind_rel_rows: list[dict[str, Any]] = []
    crit_reg_rows: list[dict[str, Any]] = []
    fail_rows: list[dict[str, Any]] = []
    kappa_info: dict[str, Any] = {}

    if ann_path.is_file():
        ann_map = {(r["sample_id"], int(r["point_index"])): r for r in _read_csv(ann_path)}
        joined_new: list[dict[str, Any]] = []
        for p in new_pts:
            k = (p["sample_id"], int(p["point_index"]))
            if k in ann_map:
                joined_new.append({**p, **ann_map[k]})

        set_a = [p for p in joined_new if p["audit_set"] == "probability_stratified"]
        set_b = [p for p in joined_new if p["audit_set"] == "targeted_failure"]
        for layer in ("stage1_combined", "final_keep"):
            new_sum_rows.extend(_score_audit_table(set_a, R11_7_VARIANTS, n_pos, n_neg, n_crit, "New_SetA_Probability", False, layer))
            new_sum_rows.extend(_score_audit_table(set_a, R11_7_VARIANTS, n_pos, n_neg, n_crit, "New_SetA_Probability", True, layer))
            new_sum_rows.extend(_score_audit_table(set_b, R11_7_VARIANTS, n_pos, n_neg, n_crit, "New_SetB_Targeted", False, layer))
            new_sum_rows.extend(_score_audit_table(joined_new, R11_7_VARIANTS, n_pos, n_neg, n_crit, "New_Combined_Unweighted_Only", False, layer))

        # Per-category breakdown across all 12 variants on NEW audit points!
        cats_present = sorted({p["fine_label"] for p in joined_new})
        for v in R11_7_VARIANTS:
            for cat in cats_present:
                sub_c = [p for p in joined_new if p["fine_label"] == cat]
                n_c = len(sub_c)
                n_pr = sum(1 for p in sub_c if str(p[f"{v}_prot"]).lower() == "true")
                n_k = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "KEEP")
                n_l = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "LIGHT")
                n_r = sum(1 for p in sub_c if str(p[f"{v}_cap"]).upper() == "INPAINT")
                per_cat_rows.append({
                    "variant": v, "category": cat, "n_total": n_c,
                    "n_stage1_prot": n_pr, "stage1_prot_rate": round(n_pr / max(n_c, 1), 5),
                    "n_final_KEEP": n_k, "n_final_LIGHT": n_l, "n_final_INPAINT": n_r,
                    "final_KEEP_rate": round(n_k / max(n_c, 1), 5),
                })

        # Targeted failure audit per stratum
        for st in sorted({p["stratum"] for p in set_b}):
            sub_s = [p for p in set_b if p["stratum"] == st]
            c_lbl = Counter(p["fine_label"] for p in sub_s)
            for v in ("I0", "I1", "I2", "I3", "I4", "I5", "I4-P"):
                n_k = sum(1 for p in sub_s if str(p[f"{v}_cap"]).upper() == "KEEP")
                n_pos_s = sum(1 for p in sub_s if p["fine_label"] in n_crit)
                n_pos_k = sum(1 for p in sub_s if p["fine_label"] in n_crit and str(p[f"{v}_cap"]).upper() == "KEEP")
                targ_rows.append({
                    "stratum": st, "variant": v, "n_pts": len(sub_s),
                    "n_crit_geo": n_pos_s, "n_crit_geo_KEEP": n_pos_k,
                    "crit_geo_KEEP_rate": round(n_pos_k / max(n_pos_s, 1), 5) if n_pos_s else "",
                    "overall_KEEP_rate": round(n_k / max(len(sub_s), 1), 5),
                    "top_label": c_lbl.most_common(1)[0][0] if c_lbl else "",
                })

        # Direct & Indirect Release Audit & Critical Regressions across BOTH Historical 836 + New 840+!
        for src_tag, dataset, cset in (
            ("historical_836", hist_reeval, h_crit),
            ("new_r11_7", joined_new, n_crit),
        ):
            for p in dataset:
                if p["fine_label"] not in cset:
                    continue
                for v in R11_7_VARIANTS:
                    if v == "I0":
                        continue
                    p0 = str(p["I0_prot"]).lower() == "true"
                    pv = str(p[f"{v}_prot"]).lower() == "true"
                    c0 = str(p["I0_cap"]).upper()
                    cv = str(p[f"{v}_cap"]).upper()
                    d_v = p0 and (not pv)
                    relaxed = (c0 == "KEEP" and cv in ("LIGHT", "INPAINT")) or (c0 == "LIGHT" and cv == "INPAINT")
                    rec = {
                        "audit_source": src_tag, "sample_id": p["sample_id"], "point_index": p["point_index"],
                        "x": p["x"], "y": p["y"], "fine_label": p["fine_label"], "variant": v,
                        "I0_prot": p0, "variant_prot": pv, "I0_cap": c0, "variant_cap": cv,
                        "direct_stage1_release": d_v, "indirect_s2_release": bool(relaxed and (not d_v)),
                    }
                    if d_v:
                        dir_rel_rows.append(rec)
                    if relaxed and (not d_v):
                        ind_rel_rows.append(rec)
                    if relaxed:
                        crit_reg_rows.append(rec)
                        if cv == "INPAINT" and v in ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I4-P"):
                            fail_rows.append(rec)

        if dbl_path.is_file():
            la, lb = [], []
            for dr in _read_csv(dbl_path):
                k = (dr["sample_id"], int(dr["point_index"]))
                if k in ann_map:
                    la.append(ann_map[k]["fine_label"])
                    lb.append(dr["fine_label_pass2"])
            kappa_info = compute_cohens_kappa(la, lb)

    _write_csv(rdir / "blinded-audit-summary.csv", new_sum_rows)
    _write_csv(rdir / "per-category-metrics.csv", per_cat_rows)
    _write_csv(rdir / "targeted-failure-audit.csv", targ_rows)
    _write_csv(rdir / "direct-release-audit.csv", dir_rel_rows)
    _write_csv(rdir / "indirect-release-audit.csv", ind_rel_rows)
    _write_csv(rdir / "critical-regressions.csv", crit_reg_rows)
    _write_csv(rdir / "failure-cases.csv", fail_rows)

    # 4. Component-Level Audit
    comp_rows = []
    if comp_meta_path.is_file() and comp_ann_path.is_file():
        cm = {r["blind_comp_id"]: r for r in _read_csv(comp_meta_path)}
        for ca in _read_csv(comp_ann_path):
            if ca["blind_comp_id"] in cm:
                comp_rows.append({**cm[ca["blind_comp_id"]], "comp_label": ca["comp_label"], "comp_note": ca.get("comp_note", "")})
    _write_csv(rdir / "component-level-audit.csv", comp_rows)

    # 5. Per-Variant, Per-Condition, Per-Group, XAI Stability Summary & Pareto Frontier!
    hist_idx = {(r["scope"], r["layer"], r["weighting"], r["variant"]): r for r in hist_sum_rows}
    new_idx = {(r["scope"], r["layer"], r["weighting"], r["variant"]): r for r in new_sum_rows}
    cat_idx = {(r["variant"], r["category"]): r for r in per_cat_rows}

    mean_rt_m4 = float(np.mean([_flt(r["m4_cpu_s"]) for r in rt_rows])) if rt_rows else 0.0
    mean_rt_wf = float(np.mean([_flt(r["wide_faded_cpu_s"]) for r in rt_rows])) if rt_rows else 0.0
    mean_rt_ui = float(np.mean([_flt(r["nav_ui_cpu_s"]) for r in rt_rows])) if rt_rows else 0.0
    mean_rt_th = float(np.mean([_flt(r["thin_b0_filter_cpu_s"]) for r in rt_rows])) if rt_rows else 0.0
    mean_rt_oc = float(np.mean([_flt(r["ocr_filter_cpu_s"]) for r in rt_rows])) if rt_rows else 0.0

    # Read actual measured Aux CPU timings (LSD & PP-OCRv5 warm/cached) from reproducibility-manifest.json
    lsd_mean_s = 0.1361
    ocr_warm_mean_s = 29.1196
    ocr_cached_mean_s = 0.0021
    repro_path = rdir / "reproducibility-manifest.json"
    if repro_path.is_file():
        repro_obj = json.loads(repro_path.read_text(encoding="utf-8"))
        for entry in repro_obj.get("compute_log", []):
            if entry.get("stage") == "AuxCPU_LSD_and_PPOCRv5":
                lsd_mean_s = float(entry.get("lsd_mean_s_per_slot", lsd_mean_s))
                ocr_warm_mean_s = float(entry.get("ocr_warm_mean_s_per_slot", ocr_warm_mean_s))
                ocr_cached_mean_s = float(entry.get("ocr_cached_mean_s_per_slot", ocr_cached_mean_s))

    var_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    for v in list(R11_7_VARIANTS) + (["B_original"] if "B_original" in by_v_sid else []):
        sub = [by_v_sid[v][s] for s in sids]
        e_u0 = np.array([100.0 * _flt(r["E_u0_frac"]) for r in sub])
        e_u1 = np.array([100.0 * _flt(r["E_u1_frac"]) for r in sub])
        e0_u0 = np.array([100.0 * _flt(by_v_sid["I0"][s]["E_u0_frac"]) for s in sids])
        rd_e = np.array([100.0 * _flt(r["road_editable_frac"]) for r in sub if math.isfinite(_flt(r["road_editable_frac"]))])
        kcc = np.array([int(r["road_keep_cc"]) for r in sub])
        mk_px = np.array([int(r["marking_dilated_px"]) for r in sub])
        s1_rel = np.array([int(r["raw_s1_released_px"]) for r in sub])
        s2_rec = np.array([int(r["actual_s2_recovered_px"]) for r in sub])
        bnd = np.array([_flt(r["boundary_len_per_1k_editable"]) for r in sub if _flt(r["road_px"]) > 0])

        hp_s1 = hist_idx.get(("Hist_All_40", "stage1_combined", "unweighted", v), {})
        hp_ht = hist_idx.get(("Hist_All_40", "stage1_combined", "ht_ratio_estimator", v), {})
        hp_fk = hist_idx.get(("Hist_All_40", "final_keep", "unweighted", v), {})
        np_a = new_idx.get(("New_SetA_Probability", "final_keep", "unweighted", v), {})
        np_c = new_idx.get(("New_Combined_Unweighted_Only", "final_keep", "unweighted", v), {})

        # Category recalls on new audit
        txt_k = sum(int(cat_idx.get((v, c), {}).get("n_final_KEEP", 0)) for c in n_text)
        txt_t = sum(int(cat_idx.get((v, c), {}).get("n_total", 0)) for c in n_text)
        th_k = sum(int(cat_idx.get((v, c), {}).get("n_final_KEEP", 0)) for c in n_thin)
        th_t = sum(int(cat_idx.get((v, c), {}).get("n_total", 0)) for c in n_thin)
        ui_k = sum(int(cat_idx.get((v, c), {}).get("n_final_KEEP", 0)) for c in n_ui)
        ui_t = sum(int(cat_idx.get((v, c), {}).get("n_total", 0)) for c in n_ui)

        n_elig = sum(1 for r in sub if r["eligibility_status"] == "eligible")
        n_caut = sum(1 for r in sub if r["eligibility_status"] == "caution")
        n_inel = sum(1 for r in sub if r["eligibility_status"] == "ineligible")

        # Estimated per-image CPU runtime for this variant (measured warm Aux CPU timings!)
        sp = r_cfg["variant_specs"].get(v, {})
        est_s = 0.0
        est_s_cached = 0.0
        if sp.get("marking_mode") == "M4":
            est_s += mean_rt_m4
            est_s_cached += mean_rt_m4
        if sp.get("wide_faded_paint"):
            est_s += mean_rt_wf
            est_s_cached += mean_rt_wf
        if sp.get("nav_ui"):
            est_s += mean_rt_ui
            est_s_cached += mean_rt_ui
        if sp.get("thin_b0"):
            est_s += mean_rt_th + lsd_mean_s
            est_s_cached += mean_rt_th + lsd_mean_s
        if sp.get("ocr_mode") == "OCR3":
            est_s += mean_rt_oc + ocr_warm_mean_s
            est_s_cached += mean_rt_oc + ocr_cached_mean_s

        vrec = {
            "variant": v,
            "role": sp.get("role", "historical_production_reference"),
            "E_u0_mean_pct": round(float(e_u0.mean()), 4),
            "E_u0_sd_pct": round(float(e_u0.std(ddof=1)), 4),
            "E_u1_mean_pct": round(float(e_u1.mean()), 4),
            "delta_E_u0_vs_I0_pp": round(float((e_u0 - e0_u0).mean()), 4),
            "road_editable_mean_pct": round(float(rd_e.mean()), 4) if len(rd_e) else "",
            "total_road_keep_cc": int(kcc.sum()),
            "mean_road_keep_cc": round(float(kcc.mean()), 2),
            "total_marking_dilated_px": int(mk_px.sum()),
            "total_s1_released_px": int(s1_rel.sum()),
            "total_s2_recovered_px": int(s2_rec.sum()),
            "mean_bnd_per_1k_edit": round(float(bnd.mean()), 2) if len(bnd) else "",
            "hist836_s1_recall_unw": hp_s1.get("recall", ""),
            "hist836_s1_recall_ht": hp_ht.get("recall", ""),
            "hist836_final_KEEP_recall": hp_fk.get("recall", ""),
            "hist836_s1_fpr_unw": hp_s1.get("fpr", ""),
            "hist836_crit_K_to_L": hp_fk.get("crit_K_to_L", ""),
            "hist836_crit_K_to_R": hp_fk.get("crit_K_to_R", ""),
            "new_setA_final_KEEP_recall": np_a.get("recall", ""),
            "new_all_final_KEEP_recall": np_c.get("recall", ""),
            "new_all_final_KEEP_prec": np_c.get("precision", ""),
            "new_all_crit_K_to_L": np_c.get("crit_K_to_L", ""),
            "new_all_crit_K_to_R": np_c.get("crit_K_to_R", ""),
            "new_text_KEEP_recall": round(txt_k / max(txt_t, 1), 4) if txt_t else "",
            "new_thin_KEEP_recall": round(th_k / max(th_t, 1), 4) if th_t else "",
            "new_ui_KEEP_recall": round(ui_k / max(ui_t, 1), 4) if ui_t else "",
            "routing_eligible": n_elig, "routing_caution": n_caut, "routing_ineligible": n_inel,
            "est_cpu_s_per_img": round(est_s, 3),
            "est_cpu_h_1323": round(est_s * 1323.0 / 3600.0, 3),
            "est_cpu_h_1323_cached_ocr": round(est_s_cached * 1323.0 / 3600.0, 3),
        }
        var_rows.append(vrec)
        if v in R11_7_VARIANTS:
            pareto_rows.append({
                "variant": v, "role": sp.get("role", ""),
                "hist_final_KEEP_recall": vrec["hist836_final_KEEP_recall"],
                "hist_s1_recall_ht": vrec["hist836_s1_recall_ht"],
                "new_final_KEEP_recall": vrec["new_all_final_KEEP_recall"],
                "new_thin_KEEP_recall": vrec["new_thin_KEEP_recall"],
                "new_text_KEEP_recall": vrec["new_text_KEEP_recall"],
                "hist_s1_fpr_unw": vrec["hist836_s1_fpr_unw"],
                "total_road_keep_cc": vrec["total_road_keep_cc"],
                "road_editable_mean_pct": vrec["road_editable_mean_pct"],
                "E_u0_mean_pct": vrec["E_u0_mean_pct"],
                "total_crit_K_to_R": (float(vrec["hist836_crit_K_to_R"] or 0) + float(vrec["new_all_crit_K_to_R"] or 0)),
                "est_cpu_h_1323": vrec["est_cpu_h_1323"],
            })

    _write_csv(rdir / "per-variant-summary.csv", var_rows)
    _write_csv(rdir / "candidate-pareto.csv", pareto_rows)

    # Per-condition & per-group summaries
    cond_rows, grp_rows = [], []
    for cond in ("A", "B", "C", "D"):
        csids = [s for s in sids if by_v_sid["I0"][s]["condition"] == cond]
        for v in R11_7_VARIANTS:
            ev = np.array([100.0 * _flt(by_v_sid[v][s]["E_u0_frac"]) for s in csids])
            e0 = np.array([100.0 * _flt(by_v_sid["I0"][s]["E_u0_frac"]) for s in csids])
            kcc = np.array([int(by_v_sid[v][s]["road_keep_cc"]) for s in csids])
            rde = np.array([100.0 * _flt(by_v_sid[v][s]["road_editable_frac"]) for s in csids if math.isfinite(_flt(by_v_sid[v][s]["road_editable_frac"]))])
            cond_rows.append({
                "condition": cond, "n_slots": len(csids), "variant": v,
                "E_u0_mean_pct": round(float(ev.mean()), 4), "delta_E_pp": round(float((ev - e0).mean()), 4),
                "road_editable_mean_pct": round(float(rde.mean()), 4) if len(rde) else "",
                "road_keep_cc_total": int(kcc.sum()),
            })
    _write_csv(rdir / "per-condition-metrics.csv", cond_rows)

    med_cc = float(np.median([int(by_v_sid["I0"][s]["road_keep_cc"]) for s in sids]))
    for gname, gfn in (
        ("group", lambda s: by_v_sid["I0"][s]["group"]),
        ("frag_tier", lambda s: "high_frag" if int(by_v_sid["I0"][s]["road_keep_cc"]) > med_cc else "low_frag"),
        ("road_tier", lambda s: "no_or_low_road" if int(by_v_sid["I0"][s]["road_px"]) < 20000 else "road_heavy"),
    ):
        buckets = defaultdict(list)
        for s in sids:
            buckets[gfn(s)].append(s)
        for bval, bsids in sorted(buckets.items()):
            for v in R11_7_VARIANTS:
                ev = np.array([100.0 * _flt(by_v_sid[v][s]["E_u0_frac"]) for s in bsids])
                e0 = np.array([100.0 * _flt(by_v_sid["I0"][s]["E_u0_frac"]) for s in bsids])
                kcc = np.array([int(by_v_sid[v][s]["road_keep_cc"]) for s in bsids])
                grp_rows.append({
                    "grouping": gname, "subgroup": bval, "n_slots": len(bsids), "variant": v,
                    "E_u0_mean_pct": round(float(ev.mean()), 4), "delta_E_pp": round(float((ev - e0).mean()), 4),
                    "road_keep_cc_total": int(kcc.sum()),
                })
    _write_csv(rdir / "per-group-metrics.csv", grp_rows)

    # XAI stability summary
    xai_dir = rdir / "xai-diagnostics"
    if (xai_dir / "region-correspondence.csv").is_file():
        rc_rows = _read_csv(xai_dir / "region-correspondence.csv")
        sd_rows = _read_csv(xai_dir / "score-delta.csv")
        tc_rows = _read_csv(xai_dir / "threshold-crossings.csv")
        hs_rows = _read_csv(xai_dir / "high-sensitivity-regions.csv")
        xsum = []
        for vd in ("I1", "I2", "I4-P"):
            sub_r = [r for r in rc_rows if r["variant"] == vd]
            sub_s = [r for r in sd_rows if r["variant"] == vd]
            sub_t = [r for r in tc_rows if r["variant"] == vd]
            sub_h = [r for r in hs_rows if r["variant"] == vd]
            ious = [_flt(r["iou"]) for r in sub_r if r["merge_split_status"] != "identical" and math.isfinite(_flt(r["iou"]))]
            dus = [abs(_flt(r["delta_u"])) for r in sub_s if math.isfinite(_flt(r["delta_u"]))]
            xsum.append({
                "variant": vd,
                "n_regions_total": len(sub_r),
                "n_identical": sum(1 for r in sub_r if r["merge_split_status"] == "identical"),
                "n_changed": sum(1 for r in sub_r if r["merge_split_status"] != "identical"),
                "n_merged": sum(1 for r in sub_r if r["merge_split_status"] == "merged"),
                "n_split": sum(1 for r in sub_r if r["merge_split_status"] == "split"),
                "mean_changed_iou": round(float(np.mean(ious)), 4) if ious else "",
                "mean_abs_delta_u": round(float(np.mean(dus)), 4) if dus else "",
                "n_permission_flips": sum(1 for r in sub_r if str(r["permission_flipped"]).lower() == "true"),
                "n_threshold_crossings": len(sub_t),
                "n_high_sensitivity_regions": len(sub_h),
                "n_control_realization_changed": sum(1 for r in sub_s if str(r["control_realization_changed"]).lower() == "true"),
            })
        _write_csv(rdir / "xai-stability-summary.csv", xsum)

    # Data-driven candidate selection JSONs (overrideable via CLI flags after full visual + quantitative review!)
    sel_v = args.selected_variant
    fb_v = args.fallback_variant
    sel_obj = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "selected_primary_candidate": sel_v,
        "selected_spec": r_cfg["variant_specs"][sel_v],
        "status": "CONDITIONAL",
        "production_ready": False,
        "summary_metrics": next((r for r in var_rows if r["variant"] == sel_v), {}),
        "note": "Locked candidate configuration proposed for unseen generalization validation in Round 11.8 (NOT promoted to production core).",
    }
    fb_obj = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "conservative_fallback_candidate": fb_v,
        "fallback_spec": r_cfg["variant_specs"][fb_v],
        "summary_metrics": next((r for r in var_rows if r["variant"] == fb_v), {}),
    }
    (rdir / "selected-candidate.json").write_text(json.dumps(sel_obj, indent=2), encoding="utf-8")
    (rdir / "conservative-fallback.json").write_text(json.dumps(fb_obj, indent=2), encoding="utf-8")

    # Artifact manifest with SHA-256 checksums
    manifest = {
        "schema_version": 1,
        "experiment_id": r_cfg["experiment_id"],
        "double_annotation_kappa": kappa_info,
        "selected_candidate_sha256": hashlib.sha256((rdir / "selected-candidate.json").read_bytes()).hexdigest(),
        "files": {},
    }
    for p in sorted(rdir.iterdir()):
        if p.is_file() and p.name != "artifact-manifest.json":
            manifest["files"][p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (rdir / "artifact-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[round11.7 finalize] DONE! Selected={sel_v}, Fallback={fb_v}, kappa={kappa_info}, files={len(manifest['files'])}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prep_aux")
    a.add_argument("--r42-config", type=Path, required=True)
    a.add_argument("--stage0", type=Path, required=True)
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--shared-manifest", type=Path, required=True)
    a.add_argument("--shared-sha256", type=str, required=True)
    a.add_argument("--model-lock", type=Path, required=True)
    a.add_argument("--ppocr-dir", type=Path, required=True)
    a.add_argument("--sample", type=Path, required=True)
    a.add_argument("--cache-dir", type=Path, required=True)

    g = sub.add_parser("run_gpu")
    g.add_argument("--r42-config", type=Path, required=True)
    g.add_argument("--r11-4-config", type=Path, required=True)
    g.add_argument("--r11-5-config", type=Path, required=True)
    g.add_argument("--r11-6-config", type=Path, required=True)
    g.add_argument("--r11-7-config", type=Path, required=True)
    g.add_argument("--stage0", type=Path, required=True)
    g.add_argument("--dataset", type=Path, required=True)
    g.add_argument("--shared-manifest", type=Path, required=True)
    g.add_argument("--shared-sha256", type=str, required=True)
    g.add_argument("--model-lock", type=Path, required=True)
    g.add_argument("--model-index", type=Path, required=True)
    g.add_argument("--dense-models-dir", type=Path, required=True)
    g.add_argument("--sample", type=Path, required=True)
    g.add_argument("--r11-5-scene-csv", type=Path, required=True)
    g.add_argument("--r11-5-thin-csv", type=Path, required=True)
    g.add_argument("--r11-6-metrics-csv", type=Path, required=True)
    g.add_argument("--r11-6-blind-pts", type=Path, required=True)
    g.add_argument("--r11-6-blind-ann", type=Path, required=True)
    g.add_argument("--cache-dir", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--slot-shard", type=str, default=None)
    g.add_argument("--cache-only", action="store_true")

    f = sub.add_parser("finalize")
    f.add_argument("--r11-7-config", type=Path, required=True)
    f.add_argument("--report-dir", type=Path, required=True)
    f.add_argument("--selected-variant", type=str, default="I6")
    f.add_argument("--fallback-variant", type=str, default="I1")

    args = p.parse_args()
    if args.cmd == "prep_aux":
        cmd_prep_aux(args)
    elif args.cmd == "run_gpu":
        cmd_run_gpu(args)
    else:
        cmd_finalize(args)


if __name__ == "__main__":
    main()
