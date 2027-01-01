"""Experimental Phase 5 Round 12.1 Runner:
Stage 2 XAI Forensics, 7-Way Grid Boundary Artifact Audit (Dev-40 + Val-160),
Exact Verification of 10 Codex Grid Cases, and Controlled Multi-Seed XAI Stability Replay.

Subcommands:
  - audit_cpu   : Reads locked Stage 1 baseline artifacts from persistent UIT cache (`r11_11_artifacts/{sid}.npz`)
                  for ALL 200 sources (`Dev-40` + `Val-160`), computes exact 7-way boundary decomposition,
                  verifies all 10 Codex cases, separates true artificial 3x3 grid cuts from coincidental
                  real semantic/object boundaries, and exports full tables.
  - replay_gpu  : Runs controlled 5-seed (`0..4`) XAI stability replay on the top-16 highest grid-artifact
                  sources (8 Dev-40 + 8 Val-160) using StreetCLIP P2, verifying 100% legal control offsets
                  (zero wrap-around, zero UI overlap) and fixed R12.1 attribution (`classify_xai_replay_attribution_v2`).
  - figures     : Local matplotlib figure generator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_3_1 import (
    apply_post_xai_guard,
    compute_slot_stability_metrics,
    derive_s4_cons_for_prefix,
    sample_nested_control_offsets,
)
from geocera.experimental.round12_1 import (
    analyze_grid_and_permission_boundaries,
    classify_xai_replay_attribution_v2,
    verify_control_offset_validity,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT

CODEX_10_CASES: dict[str, tuple[str, int]] = {
    "V-D03": ("H", 998),
    "V-D19": ("H", 908),
    "V-B22": ("H", 512),
    "V-D25": ("H", 512),
    "V-C10": ("H", 441),
    "V-A07": ("H", 391),
    "V-C04": ("H", 367),
    "V-D11": ("H", 334),
    "V-A38": ("V", 301),
    "V-D21": ("V", 292),
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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
        w.writerows(rows)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _unpack_bool_2d(p: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.unpackbits(p)[: h * w].reshape(h, w).astype(bool)


def _unpack_bool_3d(p: np.ndarray, n: int, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if n == 0:
        return np.empty((0, h, w), dtype=bool)
    return np.unpackbits(p)[: n * h * w].reshape(n, h, w).astype(bool)


def _unpack_json(arr: np.ndarray) -> Any:
    return json.loads(arr.tobytes().decode("utf-8"))


def _base_keys_for_variant(variant: str) -> tuple[str, str, str, str, str]:
    """Return npz keys (caps_final_key, s2_rows_key, s2_masks_key, scored_cons_key, offs_key)."""
    if variant == "I6_noWF":
        return ("caps_I6_noWF", "s2_i1_rows", "s2_i1_masks", "s2_i1_scored_cons", "s2_i1_offs")
    if variant == "I6":
        return ("caps_I6", "s2_i6_rows", "s2_i6_masks", "s2_i6_scored_cons", "s2_i6_offs")
    if variant == "I1":
        return ("caps_I1", "s2_i1_rows", "s2_i1_masks", "s2_i1_scored_cons", "s2_i1_offs")
    raise ValueError(f"Unsupported Stage 1 baseline variant: {variant}")


def cmd_audit_cpu(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    art_dir = args.cache_dir / "r11_11_artifacts"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_samples = sorted(_load_jsonl(args.dev_sample), key=lambda x: str(x["sample_id"]))
    val_samples = sorted(_load_jsonl(args.val_sample), key=lambda x: str(x["sample_id"]))
    all_items = [("Dev-40", r) for r in dev_samples] + [("Val-160", r) for r in val_samples]

    # Audit BOTH the locked Stage 1 baseline AND I6 (so Codex's 10 Val-160 I6 cases are verified bit-exact!)
    audit_variants = [args.stage1_baseline]
    if "I6" not in audit_variants:
        audit_variants.append("I6")

    per_slot_rows: list[dict[str, Any]] = []
    codex_rows: list[dict[str, Any]] = []
    grid_parent_rows: list[dict[str, Any]] = []
    offset_audit_stats = {"total_offsets_checked": 0, "valid_offsets": 0, "invalid_offsets": 0}

    for split_name, srow in all_items:
        sid = str(srow["sample_id"])
        p_art = art_dir / f"{sid}.npz"
        with np.load(p_art, allow_pickle=False) as zp:
            meta = _unpack_json(zp["meta"])
            h, w = int(meta["shape"][0]), int(meta["shape"][1])
            shape = (h, w)
            cond = str(meta["condition"])
            u_guard = _unpack_bool_2d(zp["u_guard"], shape)
            non_u0 = ~u_guard
            sky_ref = _unpack_bool_2d(zp["sky_full"], shape)
            road_ref = _unpack_bool_2d(zp["road_full"], shape)
            g3 = _unpack_bool_2d(zp["g3_mask"], shape)
            u_nav = _unpack_bool_2d(zp["u_nav"], shape)
            thin_b0 = _unpack_bool_2d(zp["thin_b0"], shape)
            post_guard = g3 | u_nav | thin_b0

            for vname in audit_variants:
                ckey, rkey, mkey, sckey, okey = _base_keys_for_variant(vname)
                caps_fin = zp[ckey].astype(np.uint8)
                s2_rows = _unpack_json(zp[rkey])
                s2_masks = _unpack_bool_3d(zp[mkey], len(s2_rows), shape)
                scored_cons = _unpack_json(zp[sckey])
                offs_map = _unpack_json(zp[okey])
                prot_u = _unpack_bool_2d(zp["prot_union_i1" if vname != "I6" else "prot_union_i6"], shape)

                # Reconstruct pre-guard caps cleanly from scored_cons
                from geocera.generation.policy import permissions
                caps_pre = permissions(scored_cons, s2_masks, prot_u, "B3", cond)

                # Verify 100% control offset legality for the selected baseline
                if vname == args.stage1_baseline:
                    for ridx_s, oi in offs_map.items():
                        ri = int(ridx_s)
                        for dx, dy in oi["offsets"]:
                            chk = verify_control_offset_validity(s2_masks[ri], (dx, dy), u_guard)
                            offset_audit_stats["total_offsets_checked"] += 1
                            if chk["valid"]:
                                offset_audit_stats["valid_offsets"] += 1
                            else:
                                offset_audit_stats["invalid_offsets"] += 1

                diag = analyze_grid_and_permission_boundaries(
                    caps_fin, caps_pre, non_u0, sky_ref, road_ref, s2_rows, s2_masks, scored_cons, cond, grid=3
                )
                row_rec = {
                    "split": split_name,
                    "sample_id": sid,
                    "country": meta["country"],
                    "group": meta["group"],
                    "condition": cond,
                    "variant": vname,
                    "base_margin": round(float(meta["base_margin"]), 5),
                    "n_s2_regions": len(s2_rows),
                    "n_tiled_regions": sum(1 for r in s2_rows if r.get("tile") is not None),
                    "n_too_small_regions": sum(1 for r in s2_rows if r.get("too_small")),
                    "n_too_small_tiled": sum(1 for r in s2_rows if r.get("too_small") and r.get("tile") is not None),
                    **{k: v for k, v in diag.items() if k != "cut_details"},
                }
                per_slot_rows.append(row_rec)

                # Track every parent object that got 3x3-split and had K/L/R disagreement across its tiles!
                if vname == args.stage1_baseline:
                    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
                    for sc in scored_cons:
                        if sc.get("tile") is not None:
                            by_parent[str(sc["parent_region_id"])].append(sc)
                    for pid, tiles in by_parent.items():
                        perms = [str(t["permissions"][cond]["B3"]) for t in tiles]
                        if len(set(perms)) > 1:
                            us = [t["B3"]["u"] for t in tiles]
                            grid_parent_rows.append({
                                "split": split_name,
                                "sample_id": sid,
                                "condition": cond,
                                "parent_region_id": pid,
                                "semantic_label": str(tiles[0]["semantic_label"]),
                                "n_tiles": len(tiles),
                                "n_tiles_too_small": sum(1 for t in tiles if t.get("too_small")),
                                "n_tiles_missing_u": sum(1 for u in us if u is None),
                                "perm_set": "|".join(sorted(set(perms))),
                                "u_min": round(min(float(u) for u in us if u is not None), 4) if any(u is not None for u in us) else "",
                                "u_max": round(max(float(u) for u in us if u is not None), 4) if any(u is not None for u in us) else "",
                            })

                # Record Codex 10 cases verification
                if sid in CODEX_10_CASES:
                    exp_orient, exp_px = CODEX_10_CASES[sid]
                    obs_raw = diag["raw_longest_grid_H_px"] if exp_orient == "H" else diag["raw_longest_grid_V_px"]
                    obs_art = diag["longest_artificial_H_px"] if exp_orient == "H" else diag["longest_artificial_V_px"]
                    codex_rows.append({
                        "sample_id": sid,
                        "variant": vname,
                        "condition": cond,
                        "codex_orient": exp_orient,
                        "codex_reported_px": exp_px,
                        "observed_raw_longest_px": obs_raw,
                        "matches_codex_exact": (obs_raw == exp_px),
                        "true_artificial_longest_px": obs_art,
                        "artificial_grid_total_px": diag["artificial_grid_boundary_length_px"],
                        "artificial_grid_sky_px": diag["artificial_grid_sky_px"],
                        "artificial_grid_road_px": diag["artificial_grid_road_px"],
                        "artificial_grid_other_px": diag["artificial_grid_other_px"],
                        "artificial_KL_px": diag["artificial_grid_KL_px"],
                        "artificial_LR_px": diag["artificial_grid_LR_px"],
                        "artificial_KR_px": diag["artificial_grid_KR_px"],
                        "cause_xai_thresh_px": diag["artificial_cause_xai_threshold_px"],
                        "cause_fallback_px": diag["artificial_cause_fallback_px"],
                        "coincidental_real_obj_px": diag["coincidental_real_object_on_grid_px"],
                        "coincidental_seg_frag_px": diag["coincidental_seg_frag_on_grid_px"],
                    })

    _write_csv(out_dir / "grid-forensics-per-slot.csv", per_slot_rows)
    _write_csv(out_dir / "codex-10-cases-verification.csv", codex_rows)
    _write_csv(out_dir / "tiled-parent-disagreements.csv", grid_parent_rows)

    # Summary aggregation by split & variant
    agg: dict[str, Any] = {}
    for vname in audit_variants:
        for sp in ("Dev-40", "Val-160"):
            sub = [r for r in per_slot_rows if r["split"] == sp and r["variant"] == vname]
            agg[f"{sp}:{vname}"] = {
                "n_slots": len(sub),
                "n_slots_with_any_artificial_grid": sum(1 for r in sub if int(r["artificial_grid_boundary_length_px"]) > 0),
                "n_slots_with_sky_artificial_grid": sum(1 for r in sub if int(r["artificial_grid_sky_px"]) > 0),
                "n_slots_with_road_artificial_grid": sum(1 for r in sub if int(r["artificial_grid_road_px"]) > 0),
                "n_slots_with_other_artificial_grid": sum(1 for r in sub if int(r["artificial_grid_other_px"]) > 0),
                "mean_artificial_grid_px": round(float(np.mean([r["artificial_grid_boundary_length_px"] for r in sub])), 2),
                "total_artificial_grid_px": int(sum(r["artificial_grid_boundary_length_px"] for r in sub)),
                "total_artificial_sky_px": int(sum(r["artificial_grid_sky_px"] for r in sub)),
                "total_artificial_road_px": int(sum(r["artificial_grid_road_px"] for r in sub)),
                "total_artificial_other_px": int(sum(r["artificial_grid_other_px"] for r in sub)),
                "total_artificial_KL_px": int(sum(r["artificial_grid_KL_px"] for r in sub)),
                "total_artificial_LR_px": int(sum(r["artificial_grid_LR_px"] for r in sub)),
                "total_artificial_KR_px": int(sum(r["artificial_grid_KR_px"] for r in sub)),
                "total_cause_xai_thresh_px": int(sum(r["artificial_cause_xai_threshold_px"] for r in sub)),
                "total_cause_fallback_px": int(sum(r["artificial_cause_fallback_px"] for r in sub)),
                "total_coincidental_real_obj_px": int(sum(r["coincidental_real_object_on_grid_px"] for r in sub)),
                "total_coincidental_seg_frag_px": int(sum(r["coincidental_seg_frag_on_grid_px"] for r in sub)),
                "total_coincidental_guard_px": int(sum(r["coincidental_post_guard_on_grid_px"] for r in sub)),
                "mean_sky_disagreement_pct": round(float(np.mean([float(r["sky_disagreement_pct"]) for r in sub if r["sky_disagreement_pct"] != ""])), 3),
                "mean_road_disagreement_pct": round(float(np.mean([float(r["road_disagreement_pct"]) for r in sub if r["road_disagreement_pct"] != ""])), 3),
            }

    # Select top-16 highest artificial-grid slots (8 Dev-40 + 8 Val-160) for GPU controlled stability replay!
    base_dev = sorted([r for r in per_slot_rows if r["split"] == "Dev-40" and r["variant"] == args.stage1_baseline], key=lambda r: -int(r["artificial_grid_boundary_length_px"]))
    base_val = sorted([r for r in per_slot_rows if r["split"] == "Val-160" and r["variant"] == args.stage1_baseline], key=lambda r: -int(r["artificial_grid_boundary_length_px"]))
    replay_subset = [r["sample_id"] for r in base_dev[:8]] + [r["sample_id"] for r in base_val[:8]]

    summary = {
        "stage1_baseline": args.stage1_baseline,
        "offset_audit_stats": offset_audit_stats,
        "codex_10_i6_exact_matches": sum(1 for r in codex_rows if r["variant"] == "I6" and r["matches_codex_exact"]),
        "replay_subset_16": replay_subset,
        "aggregates": agg,
        "wall_s_cpu": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "round12-1-audit-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r12.1 audit_cpu] DONE", json.dumps(summary, indent=2), flush=True)


def cmd_replay_gpu(args: argparse.Namespace) -> None:
    """Controlled 5-seed (`0..4`) XAI stability replay on the 16 highest grid-artifact sources."""
    import torch
    from geocera.config import load_config
    from geocera.evidence.scoring import blurred_reference
    from geocera.generation.runner import LockedSources
    from refinement_round11_2 import BatchedP2StreetCLIP
    from refinement_round11_3_1 import _score_pending_tasks_streamed

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    aud_sum = json.loads((out_dir / "round12-1-audit-summary.json").read_text(encoding="utf-8"))
    target_sids: list[str] = list(aud_sum["replay_subset_16"])
    vname = str(aud_sum["stage1_baseline"])
    _, rkey, mkey, _, _ = _base_keys_for_variant(vname)
    prot_key = "prot_union_i1" if vname != "I6" else "prot_union_i6"

    r42_cfg = load_config(args.r42_config)
    r42_science = r42_cfg.scientific
    ev_cfg = r42_science["evidence"]
    root_seed = int(r42_science["root_seed"])
    crn_stream = "area-control-r11-3-1-stability"

    ns = SimpleNamespace(
        config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
        shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)
    country_labels = [str(r["prompt_country"]) for r in data.inputs.labels]
    scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=128)

    art_dir = args.cache_dir / "r11_11_artifacts"
    rep_cache_dir = args.cache_dir / "r12_1_replay_slots"
    rep_cache_dir.mkdir(parents=True, exist_ok=True)
    slot_stab_rows: list[dict[str, Any]] = []
    region_stab_rows: list[dict[str, Any]] = []
    total_fwd = 0

    for s_idx, sid in enumerate(target_sids, start=1):
        rc_path = rep_cache_dir / f"{sid}.json"
        if rc_path.is_file():
            cached = json.loads(rc_path.read_text(encoding="utf-8"))
            slot_stab_rows.append(cached["slot_row"])
            region_stab_rows.extend(cached["region_rows"])
            total_fwd += int(cached.get("n_fwd", 0))
            print(f"[r12.1 replay_gpu] {s_idx}/{len(target_sids)} ({sid}) CACHE HIT", flush=True)
            continue
        with np.load(art_dir / f"{sid}.npz", allow_pickle=False) as zp:
            meta = _unpack_json(zp["meta"])
            h, w = int(meta["shape"][0]), int(meta["shape"][1])
            shape = (h, w)
            src_id = str(meta["source_id"])
            cond = str(meta["condition"])
            class_id = int(meta["class_id"])
            confuser = meta["confuser"]
            base_cos = zp["base_cos"].astype(np.float32)
            u_guard = _unpack_bool_2d(zp["u_guard"], shape)
            non_u0 = ~u_guard
            g3 = _unpack_bool_2d(zp["g3_mask"], shape)
            u_nav = _unpack_bool_2d(zp["u_nav"], shape)
            thin_b0 = _unpack_bool_2d(zp["thin_b0"], shape)
            post_guard = g3 | u_nav | thin_b0
            prot_u = _unpack_bool_2d(zp[prot_key], shape)
            s2_rows = _unpack_json(zp[rkey])
            s2_masks = _unpack_bool_3d(zp[mkey], len(s2_rows), shape)

        rgb_x, _, _, _, _ = data.source(src_id)
        blur_ref = blurred_reference(rgb_x, ev_cfg, u_guard)

        # Sample 5 independent control seeds (0..4) for every non-too_small region
        offs_by_seed: dict[int, dict[int, dict[str, Any]]] = {s: {} for s in range(5)}
        pend: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
        seen_r: set[str] = set()
        seen_c: set[tuple[str, int, int]] = set()
        invalid_off_cnt = 0

        for ridx, (r2, m2) in enumerate(zip(s2_rows, s2_masks, strict=True)):
            if r2["too_small"]:
                continue
            m_sha = mask_sha256(m2)
            if m_sha not in seen_r:
                seen_r.add(m_sha)
                pend.append((("R", m_sha), m2, None))
            for s in range(5):
                oi = sample_nested_control_offsets(m2, src_id, m_sha, s, root_seed, crn_stream, 32, u_guard)
                offs_by_seed[s][ridx] = oi
                for dx, dy in oi["offsets"]:
                    if not verify_control_offset_validity(m2, (dx, dy), u_guard)["valid"]:
                        invalid_off_cnt += 1
                    ck = (m_sha, int(dx), int(dy))
                    if ck not in seen_c:
                        seen_c.add(ck)
                        pend.append((("C", m_sha, int(dx), int(dy)), m2, (int(dx), int(dy))))

        total_fwd += len(pend)
        sc_map = _score_pending_tasks_streamed(scorer, rgb_x, blur_ref, pend, chunk_size=512)
        reg_cos = {k[1]: v for k, v in sc_map.items() if k[0] == "R"}
        ctrl_cos = {(k[1], k[2], k[3]): v for k, v in sc_map.items() if k[0] == "C"}

        caps_seeds: list[np.ndarray] = []
        rows_seeds: list[list[dict[str, Any]]] = []
        for s in range(5):
            rv = derive_s4_cons_for_prefix(
                base_cos, reg_cos, ctrl_cos, offs_by_seed[s],
                s2_rows, s2_masks, prot_u, cond, class_id, confuser, ev_cfg, 32,
            )
            caps_seeds.append(apply_post_xai_guard(rv["caps_b3_cons"], post_guard))
            rows_seeds.append(rv["scored_rows_cons"])

        stab = compute_slot_stability_metrics(caps_seeds, rows_seeds, s2_masks, non_u0, cond)
        slot_row = {
            "split": meta["split"],
            "sample_id": sid,
            "condition": cond,
            "invalid_control_offsets": invalid_off_cnt,
            "n_non_ts_regions": stab["n_non_too_small"],
            "n_flipped_regions_any_seed": stab["n_flipped_regions"],
            "pairwise_pixel_disagree_pct": round(float(stab["pixel_disagree_mean"]) * 100.0, 3),
            "pairwise_KL_pct": round(float(stab["pixel_disagree_kl"]) * 100.0, 3),
            "pairwise_LR_pct": round(float(stab["pixel_disagree_lr"]) * 100.0, 3),
            "pairwise_KR_pct": round(float(stab["pixel_disagree_kr"]) * 100.0, 3),
            "editable_cov_range_pp": round(float(stab["cov_range"]) * 100.0, 3),
        }
        cur_reg_rows: list[dict[str, Any]] = []
        for ridx, rinfo in enumerate(stab["region_stats"]):
            if rinfo["any_perm_flip"]:
                r0 = s2_rows[ridx]
                cur_reg_rows.append({
                    "sample_id": sid,
                    "region_id": r0["region_id"],
                    "semantic_label": r0["semantic_label"],
                    "is_tiled": r0.get("tile") is not None,
                    "area_px": rinfo["area_px"],
                    "u_mean": round(float(rinfo["u_mean"]), 4) if math.isfinite(float(rinfo["u_mean"])) else "",
                    "u_sd": round(float(rinfo["u_sd"]), 4) if math.isfinite(float(rinfo["u_sd"])) else "",
                    "pair_flip_rate": round(float(rinfo["pairwise_perm_disagree"]), 3),
                    "perms_5seeds": rinfo["perms_str"],
                })
        slot_stab_rows.append(slot_row)
        region_stab_rows.extend(cur_reg_rows)
        tmp_rc = rc_path.with_suffix(f".tmp.{os.getpid()}.json")
        tmp_rc.write_text(json.dumps({"slot_row": slot_row, "region_rows": cur_reg_rows, "n_fwd": len(pend)}, indent=2), encoding="utf-8")
        os.replace(tmp_rc, rc_path)
        print(f"[r12.1 replay_gpu] {s_idx}/{len(target_sids)} ({sid}) fwd={len(pend)} flipped={slot_row['n_flipped_regions_any_seed']} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    _write_csv(out_dir / "stability-replay-16slots.csv", slot_stab_rows)
    _write_csv(out_dir / "stability-replay-flipped-regions.csv", region_stab_rows)
    rep_sum = {
        "n_slots_replayed": len(slot_stab_rows),
        "n_seeds": 5,
        "total_streetclip_forwards": total_fwd,
        "total_invalid_offsets": sum(r["invalid_control_offsets"] for r in slot_stab_rows),
        "mean_pairwise_pixel_disagree_pct": round(float(np.mean([r["pairwise_pixel_disagree_pct"] for r in slot_stab_rows])), 3),
        "n_flipped_regions_total": len(region_stab_rows),
        "n_flipped_tiled_regions": sum(1 for r in region_stab_rows if r["is_tiled"]),
        "n_flipped_sky_regions": sum(1 for r in region_stab_rows if r["semantic_label"] in ("sky", "cloud")),
        "n_flipped_road_regions": sum(1 for r in region_stab_rows if r["semantic_label"] in ("road", "sidewalk")),
        "wall_s_gpu": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "stability-replay-summary.json").write_text(json.dumps(rep_sum, indent=2), encoding="utf-8")
    print("[r12.1 replay_gpu] DONE", json.dumps(rep_sum, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--r42-config", type=Path, default=REPO_ROOT / "configs" / "r42.json")
        sp.add_argument("--stage0", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/stage0-ui-masked"))
        sp.add_argument("--dataset", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/data/Geo"))
        sp.add_argument("--shared-manifest", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"))
        sp.add_argument("--shared-sha256", type=str, default="6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233")
        sp.add_argument("--model-lock", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/model-weights.lock.json"))
        sp.add_argument("--model-index", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/node-model-index.json"))
        sp.add_argument("--dev-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
        sp.add_argument("--val-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "locked-160-sources.jsonl")
        sp.add_argument("--cache-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/cache"))
        sp.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round12-1")
        sp.add_argument("--stage1-baseline", type=str, default="I6_noWF")

    _add_common(sub.add_parser("audit_cpu"))
    _add_common(sub.add_parser("replay_gpu"))

    args = p.parse_args()
    if args.cmd == "audit_cpu":
        cmd_audit_cpu(args)
    elif args.cmd == "replay_gpu":
        cmd_replay_gpu(args)


if __name__ == "__main__":
    main()
