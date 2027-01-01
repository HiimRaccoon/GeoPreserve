"""Experimental Phase 5 Round 11.11 Runner:
Final Stage 1 Ablation (`I6` vs `I6_noWF`) on Dev-40 & Val-160 + Unified Persistent Cache Builder
for Round 12.1–12.4.

Subcommands:
  - prep_lsd   : CPU-only OpenCV LSD (`Thin-B0`) for Dev-40 (40) + Val-160 (160).
  - run_shard  : GPU shard runner computing & caching `OF_640ap`, `raw_mark_replay`,
                 `stage2_cosines_unified`, `scene_scores_unified`, and `r11_11_artifacts/{sid}.npz`.
  - export_all : Reads completed `r11_11_artifacts` for all 200 slots (Dev-40 + Val-160),
                 verifies bit-exact parity against R11.7 & R11.8, evaluates all 6 variants
                 (`B_original`, `B_original_32`, `I0`, `I1`, `I6_noWF`, `I6`) including
                 point-level marking recall/leakage, critical regressions, Wide/Faded component
                 precision/FP, and Exp D direct vs indirect Stage 2 impact.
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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.config import load_config
from geocera.evidence.scoring import blurred_reference
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from geocera.shared import blob_for, decode_depth, decode_masks

from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_3_1 import permission_map_sha256
from geocera.experimental.round11_5 import load_round11_5_config
from geocera.experimental.round11_6 import load_round11_6_config
from geocera.experimental.round11_7 import load_round11_7_config
from geocera.experimental.round11_9 import (
    CRITICAL_GEO_LABELS,
    POS_MARKING_LABELS,
    POS_NAV_UI_LABELS,
    POS_OTHER_PROTECTED_LABELS,
    POS_OTHER_UI_LABELS,
    POS_TEXT_LABELS,
    POS_THIN_LABELS,
    POS_VEHICLE_PERSON_LABELS,
    R11_9_BOOTSTRAPS,
    R11_9_SEED,
    SEMANTIC_AUDIT_GROUPS,
    compute_group_recall_and_uncertainty,
)
from geocera.experimental.round11_11 import (
    R11_11_VARIANTS,
    analyze_exp_d_direct_and_indirect_impact,
    compose_i6_nowf_caps,
    compute_marking_protection_and_leakage,
    compute_slot_r11_11_metrics,
    compute_transition_matrix_for_group,
    paired_cluster_bootstrap_delta,
)
from refinement_round11_2 import BatchedP2StreetCLIP, _read_csv, _write_csv
from refinement_round11_3 import _load_dense_agg, _run_dense_prep_all_slots
from refinement_round11_5 import SceneEligibilityScorer
from refinement_round11_6 import _replay_raw_marking_prompts_all
from refinement_round11_8 import _evaluate_slot_stage1_and_stage2, _load_jsonl, cmd_prep_lsd


def _cap_name(v: int) -> str:
    return "KEEP" if int(v) == KEEP else ("LIGHT" if int(v) == CAP_LIGHT else "INPAINT")


def _pack_bool_2d(m: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(m, dtype=bool).ravel())


def _unpack_bool_2d(p: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.unpackbits(p)[: h * w].reshape(h, w).astype(bool)


def _pack_bool_3d(m: np.ndarray) -> np.ndarray:
    arr = np.asarray(m, dtype=bool)
    if arr.size == 0:
        return np.empty((0,), dtype=np.uint8)
    return np.packbits(arr.ravel())


def _unpack_bool_3d(p: np.ndarray, n: int, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if n == 0:
        return np.empty((0, h, w), dtype=bool)
    return np.unpackbits(p)[: n * h * w].reshape(n, h, w).astype(bool)


def _pack_json(obj: Any) -> np.ndarray:
    return np.frombuffer(json.dumps(obj, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)


def _unpack_json(arr: np.ndarray) -> Any:
    return json.loads(arr.tobytes().decode("utf-8"))


def _cond_of(srow: dict[str, Any]) -> str:
    return str(srow.get("executed_condition") or srow.get("condition"))


def _load_cohort_samples(args: argparse.Namespace) -> list[tuple[str, dict[str, Any]]]:
    dev = [("Dev-40", r) for r in sorted(_load_jsonl(args.dev_sample), key=lambda x: str(x["sample_id"]))]
    val = [("Val-160", r) for r in sorted(_load_jsonl(args.val_sample), key=lambda x: str(x["sample_id"]))]
    if args.cohort == "dev40":
        return dev
    if args.cohort == "val160":
        return val
    return dev + val


def _slice_shard(items: list[Any], shard_spec: str) -> list[Any]:
    if not shard_spec:
        return items
    if ":" in shard_spec:
        lo_s, hi_s = shard_spec.split(":", 1)
        lo = int(lo_s) if lo_s else 0
        hi = int(hi_s) if hi_s else len(items)
        return items[lo:hi]
    idx_s, tot_s = shard_spec.split("/")
    idx, tot = int(idx_s), int(tot_s)
    assert 0 <= idx < tot
    return [x for i, x in enumerate(items) if i % tot == idx]


# ---------------------------------------------------------------------------
# Subcommand: run_shard (GPU — builds persistent unified cache for R11.11 & R12)
# ---------------------------------------------------------------------------


def cmd_run_shard(args: argparse.Namespace) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t_job0 = time.perf_counter()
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

    cohort_items = _slice_shard(_load_cohort_samples(args), args.slot_shard)
    samples = [s for _, s in cohort_items]
    split_by_sid = {str(s["sample_id"]): sp for sp, s in cohort_items}
    print(f"[r11.11 run_shard] cohort={args.cohort} shard={args.slot_shard or 'ALL'} n_slots={len(samples)}", flush=True)

    # Load locked Stage 0 + Stage 1 + Depth + Score metadata for this shard
    rgb_by_sid: dict[str, np.ndarray] = {}
    src_bundle: dict[str, dict[str, Any]] = {}
    for srow in samples:
        sid, src_id = str(srow["sample_id"]), str(srow["source_id"])
        rgb_x, bo_rows, bo_masks, prot_u, ui_u0 = data.source(src_id)
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
        s1_masks, prot_seg = decode_masks(seg_meta, seg_packed)
        _, _, dep_packed = blob_for(data.shared_root, data.stages["depth"][src_id])
        depth_raw = decode_depth(dep_packed)
        _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][src_id])
        _, _, raw_arrs = blob_for(data.shared_root, score_meta["raw_artifact"])
        caps_b_orig = permissions(bo_rows, bo_masks, prot_u, "B3", _cond_of(srow))

        rgb_by_sid[sid] = rgb_x
        src_bundle[sid] = {
            "split": split_by_sid[sid],
            "src_id": src_id,
            "cond": _cond_of(srow),
            "country": str(srow.get("country", "")),
            "group": str(srow.get("group", "")),
            "class_id": int(score_meta["class_id"]),
            "confuser": {
                "confuser_id": int(score_meta["confuser_id"]),
                "weak_flag": "weak_confuser" in score_meta["flags"]["caution_reasons"],
            },
            "rgb_x": rgb_x,
            "depth_raw": depth_raw,
            "ui_u0": ui_u0,
            "prot_union_h0": prot_u,
            "prot_seg_h0": prot_seg,
            "s1_rows": list(seg_meta["regions"]),
            "s1_masks": s1_masks,
            "seg_meta": seg_meta,
            "bo_rows": bo_rows,
            "bo_masks": bo_masks,
            "caps_b_orig": caps_b_orig,
            "cached_cosines_h0": raw_arrs["cosines"].astype(np.float32),
        }

    # Step 1: OneFormer Swin-L ADE20K (official 640ap) -> cached in {cache_dir}/OF_640ap/{sid}.npz
    tmap_ade = r114_cfg["taxonomy_mappings"]["ade20k_150"]
    eps = float(r114_cfg["dense_fusion"]["eps"])
    of_pcfg = {"id": "OF_640ap", "model": "OF_ADE", "preprocess": "official_640ap", "resize_mode": "shortest_edge_640"}
    of_mcfg = r114_cfg["dense_models"]["OF_ADE"]
    _run_dense_prep_all_slots(
        of_pcfg, of_mcfg, args.dense_models_dir / str(of_mcfg["model_key"]),
        tmap_ade, samples, rgb_by_sid, args.cache_dir, eps,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Raw GroundingDINO marking replay -> cached in {cache_dir}/raw_mark_replay/{sid}.npz
    raw_mark_by_sid, _ = _replay_raw_marking_prompts_all(
        samples, src_bundle, r42_cfg, args.model_index, args.model_lock, data.shared_root, args.cache_dir,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 3: StreetCLIP P2 Stage 2 + Scene Eligibility + Unified Artifact Saving
    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=128)
    scene_scorer = SceneEligibilityScorer(scorer, r115_cfg["experiment_d_scene_eligibility"])
    s2_cache_dir = args.cache_dir / "stage2_cosines_unified"
    sc_cache_dir = args.cache_dir / "scene_scores_unified"
    art_dir = args.cache_dir / "r11_11_artifacts"
    b0_dir = args.cache_dir / "lsd_b0"
    for d in (s2_cache_dir, sc_cache_dir, art_dir):
        d.mkdir(parents=True, exist_ok=True)

    done = 0
    for srow in samples:
        sid = str(srow["sample_id"])
        b = src_bundle[sid]
        art_path = art_dir / f"{sid}.npz"
        if art_path.is_file() and not args.force_recompute:
            done += 1
            continue

        of_agg = _load_dense_agg(args.cache_dir / "OF_640ap" / f"{sid}.npz")
        lsd_segs = np.load(b0_dir / f"{sid}.npy") if (b0_dir / f"{sid}.npy").is_file() else np.empty((0, 4), dtype=np.float32)

        sc_path = sc_cache_dir / f"{sid}.json"
        if sc_path.is_file():
            sc_live = json.loads(sc_path.read_text(encoding="utf-8"))
        else:
            sc_live = scene_scorer.score_image(b["rgb_x"])
            tmp_sc = sc_path.with_suffix(f".tmp.{os.getpid()}.json")
            tmp_sc.write_text(json.dumps(sc_live, indent=2), encoding="utf-8")
            os.replace(tmp_sc, sc_path)

        res = _evaluate_slot_stage1_and_stage2(
            sid, b["src_id"], b["cond"], b["class_id"], b["confuser"], b["rgb_x"], b["depth_raw"], b["ui_u0"],
            b["prot_union_h0"], b["prot_seg_h0"], b["s1_rows"], b["s1_masks"], raw_mark_by_sid[sid],
            of_agg, lsd_segs, b["cached_cosines_h0"][0], sc_live,
            r42_science, r114_cfg, r115_cfg, r116_cfg, r117_cfg, scorer, s2_cache_dir, include_b_orig_32=True,
        )

        caps_i6_nowf = compose_i6_nowf_caps(res["caps_i1"], res["u_nav"], res["thin_b0"])

        # Count exact EXTRA StreetCLIP forwards required solely by Exp D (I6_base vs I1!)
        i1_shas: set[str] = set()
        i1_ctrl_shas: set[tuple[str, int, int]] = set()
        for ridx, (r2, m2) in enumerate(zip(res["fused_bases"]["I1"]["s2_rows"], res["fused_bases"]["I1"]["s2_masks"], strict=True)):
            if r2["too_small"]:
                continue
            ms = mask_sha256(m2)
            i1_shas.add(ms)
            for dx, dy in res["offs_by_base"]["I1"][ridx]["offsets"]:
                i1_ctrl_shas.add((ms, int(dx), int(dy)))

        i6_extra_reg = 0
        i6_extra_ctrl = 0
        for ridx, (r2, m2) in enumerate(zip(res["fused_bases"]["I6_base"]["s2_rows"], res["fused_bases"]["I6_base"]["s2_masks"], strict=True)):
            if r2["too_small"]:
                continue
            ms = mask_sha256(m2)
            if ms not in i1_shas:
                i6_extra_reg += 1
            for dx, dy in res["offs_by_base"]["I6_base"][ridx]["offsets"]:
                if (ms, int(dx), int(dy)) not in i1_ctrl_shas:
                    i6_extra_ctrl += 1

        # Save comprehensive reusable artifact for R11.11 AND R12.1–R12.4!
        h, w = b["rgb_x"].shape[:2]
        wf_new_core = res["d_res"]["combined_core_mask"] & (~res["m4_core"])
        wf_new_dil = res["d_res"]["combined_dilated_mask"] & (~res["m4_dil"])
        fb_i1 = res["fused_bases"]["I1"]
        fb_i6 = res["fused_bases"]["I6_base"]
        fb_i0 = res["fused_bases"]["I0"]
        rv_i1 = res["res_by_base"]["I1"]
        rv_i6 = res["res_by_base"]["I6_base"]

        def _compute_s2_flags(scored_rows_raw: list[dict[str, Any]]) -> dict[str, Any]:
            ev_cfg = r42_science["evidence"]
            base_cos = b["cached_cosines_h0"][0]
            cid = int(b["class_id"])
            other = int(b["confuser"]["confuser_id"])
            top1 = int(np.argmax(base_cos))
            margin = float(float(base_cos[cid]) - float(base_cos[other]))
            caution_reasons = [
                name
                for cond_flag, name in (
                    (top1 != cid, "top1_mismatch"),
                    (margin <= 0.0, "nonpositive_margin"),
                    (bool(b["confuser"].get("weak_flag", False)), "weak_confuser"),
                )
                if cond_flag
            ]
            caution_active = (margin <= 0.0) if ev_cfg.get("caution_policy") == "hierarchical" else bool(caution_reasons)
            floor = float(ev_cfg["threshold_floor"])
            uninformative = all(abs(float(r["B3"]["I"])) < floor for r in scored_rows_raw)
            return {
                "top1": top1,
                "margin": margin,
                "caution_reasons": caution_reasons,
                "caution": bool(caution_active),
                "all_scores_uninformative": bool(uninformative),
                "uninformative_reason": ("no_candidate_regions" if not scored_rows_raw else "all_below_floor") if uninformative else None,
            }

        s2_i1_flags = _compute_s2_flags(rv_i1["scored_rows_raw"])
        s2_i6_flags = _compute_s2_flags(rv_i6["scored_rows_raw"])

        meta = {
            "split": b["split"],
            "sample_id": sid,
            "source_id": b["src_id"],
            "condition": b["cond"],
            "country": b["country"],
            "group": b["group"],
            "class_id": b["class_id"],
            "confuser": b["confuser"],
            "shape": [h, w],
            "timings": res["timings"],
            "s2_new_fwd": int(res["s2_new_fwd"]),
            "s2_cache_hit": int(res["s2_cache_hit"]),
            "exp_d_extra_s2_reg_fwd": int(i6_extra_reg),
            "exp_d_extra_s2_ctrl_fwd": int(i6_extra_ctrl),
            "exp_d_extra_s2_total_fwd": int(i6_extra_reg + i6_extra_ctrl),
            "s3_status_cond": res["routing_4cond"][b["cond"]]["S3_status"],
            "routing_4cond": res["routing_4cond"],
            "base_margin": float(b["cached_cosines_h0"][0, b["class_id"]] - b["cached_cosines_h0"][0, b["confuser"]["confuser_id"]]),
            "n_s2_i1": len(fb_i1["s2_rows"]),
            "n_s2_i6": len(fb_i6["s2_rows"]),
            "n_s2_bo": len(b["bo_rows"]),
        }

        def _strip_controls(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            # Keep every field including controls I_b3, offsets, B2, B3, permissions!
            return rows

        # Serialize offsets dicts with str keys
        offs_i1_ser = {str(k): {"offsets": [[int(dx), int(dy)] for dx, dy in v["offsets"]], "failed": int(v.get("failed", 0))} for k, v in res["offs_by_base"]["I1"].items()}
        offs_i6_ser = {str(k): {"offsets": [[int(dx), int(dy)] for dx, dy in v["offsets"]], "failed": int(v.get("failed", 0))} for k, v in res["offs_by_base"]["I6_base"].items()}

        tmp_art = art_path.with_suffix(f".tmp.{os.getpid()}.npz")
        np.savez_compressed(
            tmp_art,
            meta=_pack_json(meta),
            base_cos=b["cached_cosines_h0"][0].astype(np.float32),
            caps_B_original=b["caps_b_orig"].astype(np.uint8),
            caps_B_original_32=res["caps_b_orig_32"].astype(np.uint8),
            caps_I0=res["caps_i0"].astype(np.uint8),
            caps_I1=res["caps_i1"].astype(np.uint8),
            caps_I6_noWF=caps_i6_nowf.astype(np.uint8),
            caps_I6=res["caps_i6"].astype(np.uint8),
            u0=_pack_bool_2d(res["u0"]),
            u_guard=_pack_bool_2d(res["u_guard"]),
            u_nav=_pack_bool_2d(res["u_nav"]),
            thin_b0=_pack_bool_2d(res["thin_b0"]),
            g3_mask=_pack_bool_2d(res["g3_mask"]),
            road_full=_pack_bool_2d(res["road_full"]),
            sw_full=_pack_bool_2d(res["sw_full"]),
            sky_full=_pack_bool_2d(res["sky_full"]),
            bld_s1=_pack_bool_2d(res["bld_s1"]),
            veg_s1=_pack_bool_2d(res["veg_s1"]),
            veh_s1=_pack_bool_2d(res["veh_s1"]),
            m4_core=_pack_bool_2d(res["m4_core"]),
            m4_dil=_pack_bool_2d(res["m4_dil"]),
            wf_new_core=_pack_bool_2d(wf_new_core),
            wf_new_dil=_pack_bool_2d(wf_new_dil),
            other_t1=_pack_bool_2d(res["prov_base"]["P_other_T1"]),
            p_immutable=_pack_bool_2d(res["prov_base"]["P_immutable"]),
            prot_union_i1=_pack_bool_2d(fb_i1["protected_union"]),
            prot_union_i6=_pack_bool_2d(fb_i6["protected_union"]),
            prot_union_i0=_pack_bool_2d(fb_i0["protected_union"]),
            s2_i1_rows=_pack_json(fb_i1["s2_rows"]),
            s2_i1_masks=_pack_bool_3d(fb_i1["s2_masks"]),
            s2_i1_scored_cons=_pack_json(_strip_controls(rv_i1["scored_rows_cons"])),
            s2_i1_scored_raw=_pack_json(_strip_controls(rv_i1["scored_rows_raw"])),
            s2_i1_flags=_pack_json(s2_i1_flags),
            s2_i1_offs=_pack_json(offs_i1_ser),
            s2_i6_rows=_pack_json(fb_i6["s2_rows"]),
            s2_i6_masks=_pack_bool_3d(fb_i6["s2_masks"]),
            s2_i6_scored_cons=_pack_json(_strip_controls(rv_i6["scored_rows_cons"])),
            s2_i6_scored_raw=_pack_json(_strip_controls(rv_i6["scored_rows_raw"])),
            s2_i6_flags=_pack_json(s2_i6_flags),
            s2_i6_offs=_pack_json(offs_i6_ser),
            s2_bo_rows=_pack_json(b["bo_rows"]),
            s2_bo_masks=_pack_bool_3d(b["bo_masks"]),
        )
        os.replace(tmp_art, art_path)
        done += 1
        if done % 10 == 0 or done == len(samples):
            print(f"[r11.11 run_shard] {done}/{len(samples)} ({sid}) elapsed={time.perf_counter()-t_job0:.1f}s", flush=True)

    print(f"[r11.11 run_shard] FINISHED {done} slots in {time.perf_counter()-t_job0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Subcommand: export_all (CPU-only — reads all 200 cached artifacts, emits full R11.11 tables)
# ---------------------------------------------------------------------------


def cmd_export_all(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    art_dir = args.cache_dir / "r11_11_artifacts"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_samples = sorted(_load_jsonl(args.dev_sample), key=lambda x: str(x["sample_id"]))
    val_samples = sorted(_load_jsonl(args.val_sample), key=lambda x: str(x["sample_id"]))
    all_items = [("Dev-40", r) for r in dev_samples] + [("Val-160", r) for r in val_samples]

    # Reference parity hashes from R11.7 (Dev-40) and R11.8 (Val-160)
    r117_ref = {(r["sample_id"], r["variant"]): r["caps_sha256"] for r in _read_csv(args.r11_7_ref_csv)}
    r118_ref = {(r["sample_id"], r["variant"]): r["caps_sha256"] for r in _read_csv(args.r11_8_ref_csv)}

    # Load retrospective Val-160 (3,200 points + R11.9 adjudicated labels) & Dev-40 (800 R11.7 + 836 R11.6)
    val_pts = _read_csv(args.r11_8_dir / "blinded-audit-points.csv")
    val_ann1 = {(r["sample_id"], int(r["point_index"])): r["fine_label"] for r in _read_csv(args.r11_8_dir / "blinded-audit-annotations.csv")}
    val_adj = {(r["sample_id"], int(r["point_index"])): r["adjudicated_label"] for r in _read_csv(args.r11_9_dir / "adjudication-annotations.csv")}
    val_pts_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in val_pts:
        k = (p["sample_id"], int(p["point_index"]))
        val_pts_by_sid[p["sample_id"]].append({**p, "eval_label": val_adj.get(k, val_ann1[k])})

    dev_800_pts = _read_csv(args.r11_7_dir / "blinded-audit-points.csv")
    dev_800_ann = {(r["sample_id"], int(r["point_index"])): r["fine_label"] for r in _read_csv(args.r11_7_dir / "blinded-audit-annotations.csv")}
    dev_800_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in dev_800_pts:
        k = (p["sample_id"], int(p["point_index"]))
        dev_800_by_sid[p["sample_id"]].append({**p, "eval_label": dev_800_ann[k]})

    dev_836_pts = _read_csv(args.r11_7_dir / "historical-836-reeval.csv")
    dev_836_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in dev_836_pts:
        dev_836_by_sid[p["sample_id"]].append(p)

    per_slot_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    exp_d_rows: list[dict[str, Any]] = []
    val_pts_scored: list[dict[str, Any]] = []
    dev_800_scored: list[dict[str, Any]] = []
    dev_836_scored: list[dict[str, Any]] = []

    for split_name, srow in all_items:
        sid = str(srow["sample_id"])
        p_art = art_dir / f"{sid}.npz"
        assert p_art.is_file(), f"Missing cached artifact for {sid}: {p_art}"
        with np.load(p_art, allow_pickle=False) as zp:
            meta = _unpack_json(zp["meta"])
            h, w = int(meta["shape"][0]), int(meta["shape"][1])
            shape = (h, w)
            u0 = _unpack_bool_2d(zp["u0"], shape)
            u_guard = _unpack_bool_2d(zp["u_guard"], shape)
            non_u0 = ~u_guard
            road_ref = _unpack_bool_2d(zp["road_full"], shape)
            sw_ref = _unpack_bool_2d(zp["sw_full"], shape)
            sky_ref = _unpack_bool_2d(zp["sky_full"], shape)
            other_t1 = _unpack_bool_2d(zp["other_t1"], shape)
            p_imm = _unpack_bool_2d(zp["p_immutable"], shape)
            wf_new_dil = _unpack_bool_2d(zp["wf_new_dil"], shape)
            s2_i1_rows = _unpack_json(zp["s2_i1_rows"])
            s2_i1_masks = _unpack_bool_3d(zp["s2_i1_masks"], len(s2_i1_rows), shape)
            s2_i6_rows = _unpack_json(zp["s2_i6_rows"])
            s2_i6_masks = _unpack_bool_3d(zp["s2_i6_masks"], len(s2_i6_rows), shape)
            caps_map = {v: zp[f"caps_{v}"].astype(np.uint8) for v in R11_11_VARIANTS}

        # Parity check vs R11.7 (Dev-40) and R11.8 (Val-160)
        ref_tbl = r117_ref if split_name == "Dev-40" else r118_ref
        for v in R11_11_VARIANTS:
            h_sha = permission_map_sha256(caps_map[v])
            if (sid, v) in ref_tbl:
                parity_rows.append({
                    "split": split_name,
                    "sample_id": sid,
                    "variant": v,
                    "observed_sha256": h_sha,
                    "reference_sha256": ref_tbl[(sid, v)],
                    "bit_exact": (h_sha == ref_tbl[(sid, v)]),
                })
            m = compute_slot_r11_11_metrics(
                caps_map[v], non_u0, sky_ref, road_ref, sw_ref, u0, other_t1, p_imm,
            )
            per_slot_rows.append({
                "split": split_name,
                "sample_id": sid,
                "source_id": meta["source_id"],
                "country": meta["country"],
                "group": meta["group"],
                "condition": meta["condition"],
                "variant": v,
                "caps_sha256": h_sha,
                **m,
            })

        # Direct vs Indirect Exp D impact (`I6_noWF` -> `I6`)
        imp = analyze_exp_d_direct_and_indirect_impact(
            caps_map["I6_noWF"], caps_map["I6"], wf_new_dil, non_u0,
            s2_i1_rows, s2_i1_masks, s2_i6_rows, s2_i6_masks,
        )
        exp_d_rows.append({
            "split": split_name,
            "sample_id": sid,
            "country": meta["country"],
            "group": meta["group"],
            "condition": meta["condition"],
            **imp,
            "wf_cpu_s": round(float(meta["timings"].get("wf_s", 0.0)), 4),
            "m4_cpu_s": round(float(meta["timings"].get("m4_s", 0.0)), 4),
            "ui_cpu_s": round(float(meta["timings"].get("ui_s", 0.0)), 4),
            "thin_cpu_s": round(float(meta["timings"].get("thin_s", 0.0)), 4),
            "exp_d_extra_s2_reg_fwd": int(meta["exp_d_extra_s2_reg_fwd"]),
            "exp_d_extra_s2_ctrl_fwd": int(meta["exp_d_extra_s2_ctrl_fwd"]),
            "exp_d_extra_s2_total_fwd": int(meta["exp_d_extra_s2_total_fwd"]),
        })

        # Evaluate exact pixel permissions at all audit point coordinates!
        if split_name == "Val-160":
            for p in val_pts_by_sid[sid]:
                px, py = int(p["x"]), int(p["y"])
                rec = {**p}
                for v in R11_11_VARIANTS:
                    rec[f"{v}_cap"] = _cap_name(int(caps_map[v][py, px]))
                val_pts_scored.append(rec)
        else:
            for p in dev_800_by_sid[sid]:
                px, py = int(p["x"]), int(p["y"])
                rec = {**p}
                for v in R11_11_VARIANTS:
                    rec[f"{v}_cap"] = _cap_name(int(caps_map[v][py, px]))
                dev_800_scored.append(rec)
            for p in dev_836_by_sid[sid]:
                px, py = int(p["x"]), int(p["y"])
                rec = {**p}
                for v in R11_11_VARIANTS:
                    rec[f"{v}_cap"] = _cap_name(int(caps_map[v][py, px]))
                dev_836_scored.append(rec)

    _write_csv(out_dir / "per-slot-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "baseline-parity.csv", parity_rows)
    _write_csv(out_dir / "exp-d-direct-indirect-impact.csv", exp_d_rows)
    _write_csv(out_dir / "val160-3200-points-6variants.csv", val_pts_scored)
    _write_csv(out_dir / "dev40-800-points-6variants.csv", dev_800_scored)
    _write_csv(out_dir / "dev40-836-points-6variants.csv", dev_836_scored)

    # Aggregate variant summaries per split
    def _mean_std(vals: list[float]) -> tuple[float | str, float | str]:
        clean = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
        if not clean:
            return "", ""
        a = np.asarray(clean, dtype=np.float64)
        return round(float(a.mean()), 3), round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 3)

    summary_rows: list[dict[str, Any]] = []
    for sp in ("Dev-40", "Val-160"):
        for v in R11_11_VARIANTS:
            sub = [r for r in per_slot_rows if r["split"] == sp and r["variant"] == v]
            row_out: dict[str, Any] = {"split": sp, "variant": v, "n_slots": len(sub)}
            for col in (
                "global_K_pct", "global_L_pct", "global_R_pct", "global_E_pct",
                "sky_K_pct", "sky_L_pct", "sky_R_pct", "sky_E_pct",
                "road_K_pct", "road_L_pct", "road_R_pct", "road_E_pct",
                "road_keep_cc", "road_keep_cc_per_mp", "road_boundary_px", "road_boundary_per_1k_edit",
                "road_largest_edit_cc_frac",
            ):
                m, sd = _mean_std([float(r[col]) for r in sub if r[col] != ""])
                row_out[f"{col}_mean"] = m
                row_out[f"{col}_std"] = sd
            row_out["invariants_pass_count"] = sum(1 for r in sub if r["all_invariants_pass"])
            summary_rows.append(row_out)
    _write_csv(out_dir / "per-variant-summary.csv", summary_rows)

    # Paired bootstrap deltas (I6 - I6_noWF, I6_noWF - B_original, I6_noWF - I1, I6 - B_original)
    paired_rows: list[dict[str, Any]] = []
    by_sp_v = {(r["split"], r["variant"], r["sample_id"]): r for r in per_slot_rows}
    for sp in ("Dev-40", "Val-160"):
        sids_sp = sorted({r["sample_id"] for r in per_slot_rows if r["split"] == sp})
        for va, vb in (("I6", "I6_noWF"), ("I6_noWF", "I1"), ("I6_noWF", "I0"), ("I6_noWF", "B_original"), ("I6_noWF", "B_original_32"), ("I6", "B_original")):
            for col in ("global_E_pct", "global_R_pct", "sky_E_pct", "sky_R_pct", "road_E_pct", "road_R_pct", "road_keep_cc_per_mp", "road_boundary_per_1k_edit"):
                vals_a, vals_b, clusters = [], [], []
                for sid in sids_sp:
                    ra, rb = by_sp_v[(sp, va, sid)], by_sp_v[(sp, vb, sid)]
                    if ra[col] != "" and rb[col] != "":
                        vals_a.append(float(ra[col]))
                        vals_b.append(float(rb[col]))
                        clusters.append(sid)
                d = np.asarray(vals_a) - np.asarray(vals_b)
                bt = paired_cluster_bootstrap_delta(d, clusters, n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED)
                paired_rows.append({
                    "split": sp,
                    "comparison": f"{va} - {vb}",
                    "metric": col,
                    "n_valid": len(d),
                    "mean_a": round(float(np.mean(vals_a)), 3),
                    "mean_b": round(float(np.mean(vals_b)), 3),
                    "delta_mean": round(float(np.mean(d)), 4),
                    "delta_std": round(float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, 4),
                    "ci95_lo": round(float(bt["ci95_lo"]), 4),
                    "ci95_hi": round(float(bt["ci95_hi"]), 4),
                    "n_pos": int(np.sum(d > 1e-9)),
                    "n_neg": int(np.sum(d < -1e-9)),
                    "n_tie": int(np.sum(np.abs(d) <= 1e-9)),
                })
    _write_csv(out_dir / "paired-deltas.csv", paired_rows)

    # Point-level Marking Recall, Inpaint Leakage, and Critical Regressions on Val-160 (3,200) + Dev-40 (800 & 836)
    val_set_a = [p for p in val_pts_scored if p["audit_set"] == "probability_stratified"]
    val_country = {r["sample_id"]: r["country"] for r in per_slot_rows if r["split"] == "Val-160" and r["variant"] == "I6"}
    val_sids = sorted(val_country.keys())

    mk_eval_rows: list[dict[str, Any]] = []
    for scope_name, pts_sub, w_flag in (
        ("Val160_SetA_HT_Weighted", val_set_a, True),
        ("Val160_SetA_Unweighted", val_set_a, False),
        ("Val160_Combined3200_Unweighted", val_pts_scored, False),
        ("Dev40_R117_800_Unweighted", dev_800_scored, False),
    ):
        for gname in ("marking", "thin", "navigation_ui", "vehicle_person", "physical_text", "all_critical"):
            gset = SEMANTIC_AUDIT_GROUPS[gname]
            for v in R11_11_VARIANTS:
                lk = compute_marking_protection_and_leakage(pts_sub, v, gset, label_key="eval_label", weighted=w_flag)
                mk_eval_rows.append({"scope": scope_name, "semantic_group": gname, "variant": v, **lk})
    # Also Dev-40 historical 836 marking points (`TRUE_MARKING` in label column)
    dev_836_mk = [p for p in dev_836_scored if str(p.get("fine_label", p.get("label", ""))).upper().startswith("TRUE_")]
    if dev_836_mk:
        lkey_836 = "fine_label" if "fine_label" in dev_836_mk[0] else "label"
        pos_836 = {str(p[lkey_836]) for p in dev_836_mk}
        for v in R11_11_VARIANTS:
            lk = compute_marking_protection_and_leakage(dev_836_scored, v, pos_836, label_key=lkey_836, weighted=False)
            mk_eval_rows.append({"scope": "Dev40_Hist836_Unweighted", "semantic_group": "marking", "variant": v, **lk})
    _write_csv(out_dir / "marking-and-safety-recall.csv", mk_eval_rows)

    # Critical Regression Transition Matrices (Val-160 3,200 adjudicated points + Dev-40 800 points)
    trans_rows: list[dict[str, Any]] = []
    for scope_name, pts_sub in (("Val160_3200_Adjudicated", val_pts_scored), ("Dev40_800_R117", dev_800_scored)):
        for va, vb in (("B_original", "I6_noWF"), ("B_original", "I6"), ("I1", "I6_noWF"), ("I6_noWF", "I6"), ("I0", "I6_noWF"), ("I0", "I6")):
            for gname in ("marking", "thin", "navigation_ui", "vehicle_person", "physical_text", "other_ui", "other_protected", "all_critical"):
                tm = compute_transition_matrix_for_group(pts_sub, va, vb, SEMANTIC_AUDIT_GROUPS[gname], label_key="eval_label")
                trans_rows.append({"scope": scope_name, "from_variant": va, "to_variant": vb, "semantic_group": gname, **tm})
    _write_csv(out_dir / "critical-regression-transitions.csv", trans_rows)

    # Paired bootstrap recall deltas on Val-160 Set A HT for I6 vs I6_noWF, I6_noWF vs B_original, I6_noWF vs I1
    recall_delta_rows: list[dict[str, Any]] = []
    for gname in ("marking", "thin", "navigation_ui", "vehicle_person", "all_critical"):
        gset = SEMANTIC_AUDIT_GROUPS[gname]
        for va, vb in (("I6", "I6_noWF"), ("I6_noWF", "I1"), ("I6_noWF", "I0"), ("I6_noWF", "B_original"), ("I6", "B_original")):
            for w_flag, sc_lbl in ((True, "SetA_HT"), (False, "SetA_Unw")):
                st = compute_group_recall_and_uncertainty(
                    val_set_a, va, vb, gset, label_key="eval_label", weighted=w_flag,
                    n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED,
                    country_by_sid=val_country, all_source_ids=val_sids,
                )
                recall_delta_rows.append({
                    "semantic_group": gname,
                    "scope": sc_lbl,
                    "comparison": f"{va} - {vb}",
                    "n_pos_pts": st["n_pos_pts"],
                    "recall_a_pct": round(st["recall_a"] * 100.0, 2) if math.isfinite(st["recall_a"]) else "",
                    "recall_b_pct": round(st["recall_b"] * 100.0, 2) if math.isfinite(st["recall_b"]) else "",
                    "delta_pp": round(st["delta_a_minus_b"] * 100.0, 2) if math.isfinite(st["delta_a_minus_b"]) else "",
                    "src_ci95_lo_pp": round(st["src_boot_ci95_lo"] * 100.0, 2) if math.isfinite(st["src_boot_ci95_lo"]) else "",
                    "src_ci95_hi_pp": round(st["src_boot_ci95_hi"] * 100.0, 2) if math.isfinite(st["src_boot_ci95_hi"]) else "",
                })
    _write_csv(out_dir / "val160-paired-recall-deltas.csv", recall_delta_rows)

    # Wide/Faded component precision & area-weighted FP from R11.8 + R11.7 component audit annotations!
    wf_comp_summary: dict[str, Any] = {}
    for lbl, rdir in (("Val-160_R11.8", args.r11_8_dir), ("Dev-40_R11.7", args.r11_7_dir)):
        c_meta = _read_csv(rdir / "component-audit-meta.csv")
        c_ann = _read_csv(rdir / "component-audit-annotations.csv")
        if not c_meta or not c_ann:
            continue
        id_col = "blind_comp_id" if "blind_comp_id" in c_meta[0] else list(c_meta[0].keys())[0]
        lbl_col = "component_label" if "component_label" in c_ann[0] else ("comp_label" if "comp_label" in c_ann[0] else list(c_ann[0].keys())[1])
        ann_map = {r[id_col]: str(r.get(lbl_col, "")).upper() for r in c_ann if id_col in r}
        wf_c = [m for m in c_meta if "wide" in str(m.get("origin_kind", "")).lower() or "faded" in str(m.get("origin_kind", "")).lower()]
        n_tp_strict = n_tp_broad = n_fp = n_amb = 0
        area_tp_strict = area_tp_broad = area_fp = area_amb = 0.0
        for m in wf_c:
            ver = ann_map.get(m[id_col], "")
            area = float(m.get("area_px", 0) or 0)
            if "AMB" in ver or "MIXED" in ver:
                n_amb += 1; area_amb += area
            elif "FALSE" in ver:
                n_fp += 1; area_fp += area
            elif any(tok in ver for tok in ("MARKING", "WIDE", "FADED", "PAINT")):
                n_tp_strict += 1; area_tp_strict += area
                n_tp_broad += 1; area_tp_broad += area
            elif "TRUE" in ver:
                n_tp_broad += 1; area_tp_broad += area
            else:
                n_fp += 1; area_fp += area
        tot_n = max(n_tp_broad + n_fp, 1)
        tot_a = max(area_tp_broad + area_fp, 1.0)
        wf_comp_summary[lbl] = {
            "n_wf_components_audited": len(wf_c),
            "n_tp_marking_strict": n_tp_strict,
            "n_tp_any_geo_broad": n_tp_broad,
            "n_fp": n_fp,
            "n_amb": n_amb,
            "strict_marking_precision_pct": round(100.0 * n_tp_strict / tot_n, 2),
            "broad_geo_precision_pct": round(100.0 * n_tp_broad / tot_n, 2),
            "component_fp_rate_pct": round(100.0 * n_fp / tot_n, 2),
            "area_tp_strict_px": int(area_tp_strict),
            "area_tp_broad_px": int(area_tp_broad),
            "area_fp_px": int(area_fp),
            "area_weighted_fp_pct": round(100.0 * area_fp / tot_a, 2),
            "area_weighted_non_marking_pct": round(100.0 * (tot_a - area_tp_strict) / tot_a, 2),
        }

    # Global Exp D aggregate summary
    exp_d_agg: dict[str, Any] = {}
    for sp in ("Dev-40", "Val-160"):
        sub = [r for r in exp_d_rows if r["split"] == sp]
        exp_d_agg[sp] = {
            "n_slots": len(sub),
            "n_slots_with_exp_d_mask": sum(1 for r in sub if r["slot_has_any_exp_d_mask"]),
            "n_slots_with_indirect_perm_change": sum(1 for r in sub if r["slot_has_indirect_perm_change"]),
            "total_wf_new_dilated_px": sum(int(r["wf_new_dilated_px"]) for r in sub),
            "total_direct_changed_px": sum(int(r["direct_changed_px"]) for r in sub),
            "total_indirect_changed_px": sum(int(r["indirect_changed_px"]) for r in sub),
            "total_indirect_K_to_L_px": sum(int(r["indirect_K_to_L_px"]) for r in sub),
            "total_indirect_K_to_R_px": sum(int(r["indirect_K_to_R_px"]) for r in sub),
            "total_indirect_L_to_R_px": sum(int(r["indirect_L_to_R_px"]) for r in sub),
            "total_indirect_L_to_K_px": sum(int(r["indirect_L_to_K_px"]) for r in sub),
            "total_indirect_R_to_K_px": sum(int(r["indirect_R_to_K_px"]) for r in sub),
            "total_s2_regions_changed_union": sum(int(r["n_s2_regions_changed_union"]) for r in sub),
            "total_extra_s2_streetclip_fwd": sum(int(r["exp_d_extra_s2_total_fwd"]) for r in sub),
            "mean_wf_cpu_s": round(float(np.mean([float(r["wf_cpu_s"]) for r in sub])), 4),
            "total_wf_cpu_s": round(float(np.sum([float(r["wf_cpu_s"]) for r in sub])), 2),
        }

    parity_ok = sum(1 for r in parity_rows if r["bit_exact"])
    export_summary = {
        "parity_checked": len(parity_rows),
        "parity_bit_exact": parity_ok,
        "parity_100pct": (parity_ok == len(parity_rows) and len(parity_rows) > 0),
        "exp_d_impact_summary": exp_d_agg,
        "wf_component_audit_summary": wf_comp_summary,
        "export_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "round11-11-export-summary.json").write_text(json.dumps(export_summary, indent=2), encoding="utf-8")
    print("[r11.11 export_all] DONE", json.dumps(export_summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--r42-config", type=Path, default=REPO_ROOT / "configs" / "r42.json")
        sp.add_argument("--r11-4-config", type=Path, default=REPO_ROOT / "configs" / "round11_4_experimental.json")
        sp.add_argument("--r11-5-config", type=Path, default=REPO_ROOT / "configs" / "round11_5_experimental.json")
        sp.add_argument("--r11-6-config", type=Path, default=REPO_ROOT / "configs" / "round11_6_experimental.json")
        sp.add_argument("--r11-7-config", type=Path, default=REPO_ROOT / "configs" / "round11_7_experimental.json")
        sp.add_argument("--stage0", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/stage0-ui-masked"))
        sp.add_argument("--dataset", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/data/Geo"))
        sp.add_argument("--shared-manifest", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"))
        sp.add_argument("--shared-sha256", type=str, default="6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233")
        sp.add_argument("--model-lock", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/model-weights.lock.json"))
        sp.add_argument("--model-index", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/node-model-index.json"))
        sp.add_argument("--dense-models-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/models"))
        sp.add_argument("--dev-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
        sp.add_argument("--val-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "locked-160-sources.jsonl")
        sp.add_argument("--cache-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/cache"))

    p_lsd = sub.add_parser("prep_lsd")
    _add_common(p_lsd)
    p_lsd.add_argument("--sample", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "locked-160-sources.jsonl")

    p_sh = sub.add_parser("run_shard")
    _add_common(p_sh)
    p_sh.add_argument("--cohort", choices=("dev40", "val160", "all"), default="all")
    p_sh.add_argument("--slot-shard", type=str, default="")
    p_sh.add_argument("--force-recompute", action="store_true")

    p_ex = sub.add_parser("export_all")
    _add_common(p_ex)
    p_ex.add_argument("--r11-7-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-7")
    p_ex.add_argument("--r11-8-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p_ex.add_argument("--r11-9-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-9")
    p_ex.add_argument("--r11-7-ref-csv", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-7" / "per-slot-metrics.csv")
    p_ex.add_argument("--r11-8-ref-csv", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "per-slot-metrics.csv")
    p_ex.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-11")

    args = p.parse_args()
    if args.cmd == "prep_lsd":
        cmd_prep_lsd(args)
    elif args.cmd == "run_shard":
        cmd_run_shard(args)
    elif args.cmd == "export_all":
        cmd_export_all(args)


if __name__ == "__main__":
    main()
