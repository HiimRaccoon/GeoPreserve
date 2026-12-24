"""UIT runner for experimental Phase 5 Round 6.1 (Albedo Ablation & Sensitivity).

Subcommands:
  - protocol: write immutable protocol-manifest.json before execution
  - run: execute all 58 deduplicated ablation/sensitivity/OFAT configs on the 20
         locked B3 A/C slots, reusing cached X/T/F/albedo/R6 GPU metrics and
         deduplicating outputs by pixel hash before GPU evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from geocera.artifacts import atomic_write, canonical_bytes, file_checksum
from geocera.evidence.regions import SKY
from geocera.experimental.round6 import build_domains, load_round6_config, luminance
from geocera.experimental.round6_1 import (
    apply_combiner_r61,
    build_independent_shadow_masks,
    compute_round6_1_diagnostics,
    enumerate_round6_1_specs,
    evaluate_d_map,
    evaluate_sky_shift,
    load_round6_1_config,
    precompute_shading_field,
    precompute_sky_stats,
    prepare_diagnostics_context,
    solve_matched_beta,
)
from geocera.experimental.round6_albedo import decode_albedo_linear
from geocera.generation.color import linear, reference
from geocera.generation.policy import KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.embedding import unit_vectors
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata


def _load_sample_rows(sample_path: Path, allowed_ids: list[str]) -> list[dict[str, Any]]:
    wanted = set(allowed_ids)
    by_id: dict[str, dict[str, Any]] = {}
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["sample_id"] in wanted:
            by_id[rec["sample_id"]] = rec
    missing = [sid for sid in allowed_ids if sid not in by_id]
    if missing:
        raise ValueError(f"Missing slots in sample manifest: {missing}")
    return [by_id[sid] for sid in allowed_ids]


def _load_r42_reference_hashes(parity_csv: Path) -> dict[str, str]:
    with parity_csv.open(newline="", encoding="utf-8") as f:
        return {row["sample_id"]: row["published_pixel_hash"] for row in csv.DictReader(f)}


def _find_r42_lossless_png(
    sample_id: str,
    condition: str,
    search_roots: list[Path],
    shape: tuple[int, int],
    expected_hash: str,
) -> tuple[np.ndarray, Path]:
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        candidates.extend([
            root / "slots" / sample_id / "R6.0.png",
            root / condition / sample_id / "core" / "synthetic.png",
            root / "R4.2" / "run" / "B3" / sample_id / "synthetic.png",
            root / "B3" / sample_id / "synthetic.png",
            root / sample_id / "synthetic.png",
        ])
    for cand in candidates:
        if cand.exists():
            img = read_png(cand, shape)
            if pixel_hash(img) == expected_hash:
                return img, cand
    raise FileNotFoundError(
        f"Verified lossless R4.2 PNG not found for {sample_id} (expected={expected_hash})"
    )


def _save_jpeg(arr: np.ndarray, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    Image.fromarray(arr).save(tmp, format="JPEG", quality=quality, subsampling=0)
    tmp.replace(path)


def _load_r6_metric_cache(r6_run_root: Path | None, sample_id: str) -> dict[str, dict[str, Any]]:
    """Load verified GPU metrics from Round 6 slot-result.json keyed by output_pixel_hash."""
    if r6_run_root is None:
        return {}
    p = r6_run_root / "slots" / sample_id / "slot-result.json"
    if not p.exists():
        return {}
    rec = json.loads(p.read_text(encoding="utf-8"))
    cache: dict[str, dict[str, Any]] = {}
    for vname, vm in rec.get("variants", {}).items():
        h = vm.get("output_pixel_hash")
        if not h:
            continue
        cache[h] = {
            "lpips_original": float(vm["lpips_original"]),
            "lpips_T": float(vm["lpips_T"]),
            "lpips_R42": float(vm["lpips_R42"]),
            "dino_cosine": float(vm["dino_cosine"]),
            "depth_consistency": float(vm["depth_consistency"]) if vm.get("depth_consistency") is not None else None,
            "depth_na_reason": vm.get("depth_na_reason"),
            "source_variant": f"R6:{vname}",
        }
    return cache


def cmd_protocol(args: argparse.Namespace) -> None:
    r6_cfg, r6_sha = load_round6_config(args.r6_config)
    r61_cfg, r61_sha = load_round6_1_config(args.r61_config)
    rows = _load_sample_rows(Path(args.sample), r6_cfg["reference_baseline"]["slots"])
    ref_hashes = _load_r42_reference_hashes(Path(args.parity_csv))
    specs = enumerate_round6_1_specs(r61_cfg)

    code_hashes = {}
    for rel in (
        "configs/round6_experimental.json",
        "configs/round6_1_experimental.json",
        "src/geocera/experimental/round6.py",
        "src/geocera/experimental/round6_1.py",
        "scripts/refinement_round6_1.py",
        "scripts/refinement_round6_1_gallery.py",
        "tests/unit/test_round6_1_experimental.py",
    ):
        p = Path(args.repo_root) / rel
        if p.exists():
            code_hashes[rel] = file_checksum(p)

    manifest = {
        "protocol_version": r61_cfg["protocol_version"],
        "r61_config_sha256": r61_sha,
        "r61_config": r61_cfg,
        "r6_config_sha256": r6_sha,
        "base_config_sha256": file_checksum(Path(args.config)),
        "r42_config_sha256": file_checksum(Path(args.r42_config)),
        "sample_manifest_sha256": file_checksum(Path(args.sample)),
        "parity_csv_sha256": file_checksum(Path(args.parity_csv)),
        "model_lock_sha256": file_checksum(Path(args.model_lock)),
        "shared_manifest_sha256": args.shared_sha256,
        "code_snapshot_hashes": code_hashes,
        "canonical_spec_count": len(specs),
        "specs": specs,
        "slots": [
            {
                "sample_id": r["sample_id"],
                "slot_id": r["slot_id"],
                "source_id": r["source_id"],
                "class_id": r["class_id"],
                "group": r["group"],
                "executed_condition": r["executed_condition"],
                "gain": r["gain"],
                "noise_seed": r["noise_seed"],
                "r42_published_pixel_hash": ref_hashes[r["sample_id"]],
            }
            for r in rows
        ],
    }
    out = Path(args.out) / "protocol-manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, [canonical_bytes(manifest) + b"\n"])
    print(json.dumps({
        "protocol_manifest": str(out),
        "sha256": file_checksum(out),
        "r61_config_sha256": r61_sha,
        "slot_count": len(rows),
        "canonical_spec_count": len(specs),
    }))


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    r6_cfg, r6_sha = load_round6_config(args.r6_config)
    r61_cfg, r61_sha = load_round6_1_config(args.r61_config)
    specs = enumerate_round6_1_specs(r61_cfg)
    export_set = set(r61_cfg["gallery"]["export_configs"])

    sample_rows = _load_sample_rows(Path(args.sample), r6_cfg["reference_baseline"]["slots"])
    if args.slots:
        wanted = set(args.slots.split(","))
        sample_rows = [r for r in sample_rows if r["sample_id"] in wanted]

    ref_hashes = _load_r42_reference_hashes(Path(args.parity_csv))
    r6_run_root = Path(args.r6_run_root)
    r42_roots = [r6_run_root] + [Path(p) for p in args.r42_roots.split(":") if p]
    out_root = Path(args.out)
    albedo_dir = r6_run_root / "albedo"
    worker = worker_metadata()

    data = LockedSources(args)
    base_cfg = data.config.scientific
    metric_models = Models(SimpleNamespace(
        config=Path(args.config),
        model_lock=Path(args.model_lock),
        model_index=Path(args.metric_model_index),
        torch_index=Path(args.torch_index),
    ))

    # Index verified cached diffuse_albedo PNGs (strictly read-only reuse!)
    albedo_by_source: dict[str, tuple[Path, dict[str, Any]]] = {}
    for mp in sorted(albedo_dir.glob("albedo-*.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        pp = mp.with_suffix(".png")
        if pp.exists() and file_checksum(pp) == m.get("png_sha256"):
            albedo_by_source[m["source_id"]] = (pp, m)

    total_configs = 0
    total_r6_hits = 0
    total_r61_dedup_hits = 0
    total_gpu_evals = 0

    for row in sample_rows:
        t_slot0 = perf_counter()
        sid = row["sample_id"]
        src_id = row["source_id"]
        cond = row["executed_condition"]
        gain = float(row["gain"])

        slot_dir = out_root / "slots" / sid
        res_path = slot_dir / "slot-result.json"
        if res_path.exists() and not args.force:
            existing = json.loads(res_path.read_text(encoding="utf-8"))
            if existing.get("r61_config_sha256") == r61_sha and existing.get("r42_verified"):
                print(f"[RESUME] {sid} already verified, skipping")
                continue

        slot_dir.mkdir(parents=True, exist_ok=True)
        X_bytes, regions, masks, protected, ui_locked = data.source(src_id)
        H, W = X_bytes.shape[:2]
        T_bytes = reference(X_bytes, gain, ui_locked)
        caps = permissions(regions, masks, protected, "B3", cond)
        owners_L = light_owners(regions, masks, caps, "B3", cond)

        expected_r42 = ref_hashes[sid]
        F_bytes, f_src_path = _find_r42_lossless_png(sid, cond, r42_roots, (H, W), expected_r42)
        if pixel_hash(F_bytes) != expected_r42:
            raise ValueError(f"R6.0 parity mismatch for {sid}")

        if src_id not in albedo_by_source:
            raise FileNotFoundError(f"Missing cached diffuse_albedo for {sid} ({src_id}) in {albedo_dir}")
        alb_path, alb_meta = albedo_by_source[src_id]
        A_bytes = read_png(alb_path, (H, W))
        if pixel_hash(A_bytes) != alb_meta["albedo_native_pixel_hash"]:
            raise ValueError(f"Cached albedo pixel hash mismatch for {sid}")

        # Precompute shared CPU fields ONCE per slot
        t_pre0 = perf_counter()
        X_lin = linear(X_bytes / np.float32(255.0))
        T_lin = linear(T_bytes / np.float32(255.0))
        F_lin = linear(F_bytes / np.float32(255.0))
        A_lin = decode_albedo_linear(A_bytes)
        Y_F = luminance(F_lin)
        Y_T = luminance(T_lin)

        dom = build_domains(regions, masks, caps, owners_L, ui_locked, cond, r6_cfg, method="B3")
        sky_cache = precompute_sky_stats(F_lin, T_lin, dom.S, r6_cfg)
        alb_cache = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="albedo")
        free_shared_cache = precompute_shading_field(X_lin, A_lin, dom.M, dom.parent_id_map, r6_cfg, mode="free_shared")
        free_stand_cache = precompute_shading_field(X_lin, None, dom.M, dom.parent_id_map, r6_cfg, mode="free_standalone")
        dark_mask, lit_mask = build_independent_shadow_masks(free_stand_cache, r61_cfg)
        diag_ctx = prepare_diagnostics_context(F_lin, Y_F, dom, free_stand_cache, r6_cfg)

        # Solve deterministic matched-budget betas for Free-Shared and Free-Standalone vs Albedo
        ab_cfg = r61_cfg["ablation"]
        d_alb_base, _ = evaluate_d_map(alb_cache, float(ab_cfg["baseline_beta"]), float(ab_cfg["baseline_d_ratio_bound"]))
        mb_shared = solve_matched_beta(
            d_alb_base, free_shared_cache, dom.w_M, dom.M, float(ab_cfg["baseline_d_ratio_bound"]),
            beta_max=float(ab_cfg["matched_budget_beta_max"]), iters=int(ab_cfg["matched_budget_bisect_iters"]),
        )
        mb_stand = solve_matched_beta(
            d_alb_base, free_stand_cache, dom.w_M, dom.M, float(ab_cfg["baseline_d_ratio_bound"]),
            beta_max=float(ab_cfg["matched_budget_beta_max"]), iters=int(ab_cfg["matched_budget_bisect_iters"]),
        )
        t_precompute = perf_counter() - t_pre0

        # Save Original X and Exposure T native JPEGs for gallery
        nat_dir = slot_dir / "native"
        _save_jpeg(X_bytes, nat_dir / "X.jpg")
        _save_jpeg(T_bytes, nat_dir / "T.jpg")

        # Load Round 6 GPU metric cache by pixel_hash
        r6_cache = _load_r6_metric_cache(r6_run_root, sid)
        local_metric_cache: dict[str, dict[str, Any]] = dict(r6_cache)
        local_diag_cache: dict[str, dict[str, Any]] = {}
        unique_imgs_for_gpu: dict[str, np.ndarray] = {}

        caches_by_mode = {
            "albedo": alb_cache,
            "free_shared": free_shared_cache,
            "free_standalone": free_stand_cache,
        }

        t_inf_cpu = 0.0
        t_diag_cpu = 0.0
        r6_hits_slot = 0
        dedup_hits_slot = 0
        gpu_new_slot = 0
        configs_out: dict[str, Any] = {}

        # Verify R6.0/R6.1/R6.2/R6.3 parity against Round 6 published pixel hashes
        r6_slot_json = r6_run_root / "slots" / sid / "slot-result.json"
        r6_ref_hashes: dict[str, str] = {}
        if r6_slot_json.exists():
            r6_rec = json.loads(r6_slot_json.read_text(encoding="utf-8"))
            for vn in ("R6.0", "R6.1", "R6.2", "R6.3"):
                if vn in r6_rec.get("variants", {}):
                    r6_ref_hashes[vn] = r6_rec["variants"][vn]["output_pixel_hash"]

        for sp in specs:
            cid = sp["config_id"]
            mode = sp["mode"]
            alpha = float(sp["alpha"])
            beta = float(sp["beta"])
            d_bound = float(sp["d_ratio_bound"])
            a_bound = float(sp["a_ratio_bound"])
            matched_to = sp.get("matched_to")

            t0 = perf_counter()
            if cid == "R6.0":
                out_bytes = F_bytes.copy()
                sk = evaluate_sky_shift(sky_cache, 0.0, r6_cfg)
                d_sat_frac = 0.0
                beta_eff = 0.0
                cstats = {
                    "empty_M": not dom.M.any(),
                    "a_sat_fraction_of_M": 0.0,
                    "pre_clip_fraction": 0.0,
                    "post_clip_fraction": 0.0,
                    "l_clamp_fraction": 0.0,
                    "changed_pixels": 0,
                    "changed_fraction": 0.0,
                    "M_changed_fraction": 0.0,
                    "keep_max_error": 0,
                    "ui_max_error": 0,
                    "outside_M_max_error": 0,
                }
            else:
                sk = evaluate_sky_shift(sky_cache, alpha, r6_cfg)
                if mode == "shared":
                    d_map = np.float32(0.0)
                    d_sat_frac = 0.0
                    beta_eff = 0.0
                else:
                    if matched_to is not None:
                        beta_eff = mb_shared["beta_matched"] if mode == "free_shared" else mb_stand["beta_matched"]
                    else:
                        beta_eff = beta
                    d_map, d_sat_frac = evaluate_d_map(caches_by_mode[mode], beta_eff, d_bound)
                l_field = (sk["b"] + d_map) if isinstance(d_map, np.ndarray) else sk["b"]
                out_bytes, cstats = apply_combiner_r61(
                    F_bytes, T_bytes, X_bytes, F_lin, T_lin, Y_F, Y_T,
                    l_field, sk["c"], dom, r6_cfg, a_ratio_bound=a_bound,
                )
            t_inf_cpu += perf_counter() - t0

            ph = pixel_hash(out_bytes)
            if cid in r6_ref_hashes and ph != r6_ref_hashes[cid]:
                raise ValueError(f"Parity mismatch for {sid}/{cid}: got {ph}, expected R6 {r6_ref_hashes[cid]}")

            # Export native JPEG for curated visual gallery configs (including aliases!)
            names_for_export = {cid} | set(sp.get("aliases", []))
            for exp_name in names_for_export & export_set:
                _save_jpeg(out_bytes, nat_dir / f"{exp_name}.jpg")

            # Deduplicate CPU diagnostics by pixel_hash
            if ph not in local_diag_cache:
                td0 = perf_counter()
                local_diag_cache[ph] = compute_round6_1_diagnostics(
                    F_bytes, F_lin, Y_F, out_bytes, dom, sky_cache, free_stand_cache,
                    dark_mask, lit_mask, r6_cfg, r61_cfg, ctx=diag_ctx,
                )
                t_diag_cpu += perf_counter() - td0

            # Deduplicate GPU metrics by pixel_hash
            if ph in r6_cache:
                r6_hits_slot += 1
                metric_src = "r6_cache"
            elif ph in unique_imgs_for_gpu:
                dedup_hits_slot += 1
                metric_src = "r61_hash_dedup"
            else:
                unique_imgs_for_gpu[ph] = out_bytes
                gpu_new_slot += 1
                metric_src = "gpu_new"

            configs_out[cid] = {
                "config_id": cid,
                "groups": sp["groups"],
                "aliases": sp["aliases"],
                "mode": mode,
                "alpha": alpha,
                "beta": beta,
                "beta_effective": float(beta_eff),
                "d_ratio_bound": d_bound,
                "a_ratio_bound": a_bound,
                "matched_to": matched_to,
                "anchor": sp.get("anchor"),
                "output_pixel_hash": ph,
                "metric_source": metric_src,
                "sky": {
                    "b": float(sk["b"]),
                    "b_raw": float(sk["b_raw"]),
                    "b_saturated": bool(sk["b_saturated"]),
                    "c_norm": float(np.linalg.norm(sk["c"])),
                    "c_raw_norm": float(np.linalg.norm(sk["c_raw"])),
                    "c_saturated": bool(sk["c_saturated"]),
                    "c_saturated_channels": int(sk["c_saturated_channels"]),
                },
                "saturation": {
                    "b_saturated": bool(sk["b_saturated"]),
                    "c_saturated": bool(sk["c_saturated"]),
                    "d_sat_fraction": float(d_sat_frac),
                    "a_sat_fraction": float(cstats["a_sat_fraction_of_M"]),
                    "l_clamp_fraction": float(cstats["l_clamp_fraction"]),
                    "pre_clip_fraction": float(cstats["pre_clip_fraction"]),
                    "post_clip_fraction": float(cstats["post_clip_fraction"]),
                    "changed_fraction": float(cstats["changed_fraction"]),
                    "M_changed_fraction": float(cstats["M_changed_fraction"]),
                },
                "invariants": {
                    "keep_pixel_error": int(cstats["keep_max_error"]),
                    "ui_pixel_error": int(cstats["ui_max_error"]),
                    "outside_M_pixel_error": int(cstats["outside_M_max_error"]),
                },
                "diagnostics": local_diag_cache[ph],
            }

        # Run batched GPU metrics ONLY on unique uncached pixel hashes
        t_gpu0 = perf_counter()
        peak_vram_gpu = 0
        if unique_imgs_for_gpu:
            lp_X = metric_models.lpips_input(X_bytes)
            lp_T = metric_models.lpips_input(T_bytes)
            lp_F = metric_models.lpips_input(F_bytes)
            _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][src_id])
            orig_dino = unit_vectors(emb_arrays["cls"])
            orig_depth = data.depth(src_id)
            _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][src_id])
            seg_objects, _ = decode_masks(seg_meta, seg_packed)
            seg_labels = [item["semantic_label"] for item in seg_meta["regions"]]
            sky_depth_mask = seg_objects[[i for i, lbl in enumerate(seg_labels) if lbl in SKY]].any(axis=0)

            torch.cuda.reset_peak_memory_stats()
            hashes_list = list(unique_imgs_for_gpu.keys())
            imgs_list = [unique_imgs_for_gpu[h] for h in hashes_list]

            # Batch DINOv3 (batch 8)
            dino_vecs = []
            for i in range(0, len(imgs_list), 8):
                dino_vecs.append(metric_models.dino(imgs_list[i : i + 8]))
            dino_all = np.concatenate(dino_vecs, axis=0)

            for idx_u, h in enumerate(hashes_list):
                img = imgs_list[idx_u]
                lp_O = metric_models.lpips_input(img)
                lpips_orig = float(metric_models.distance(lp_X, lp_O))
                lpips_t = float(metric_models.distance(lp_T, lp_O))
                lpips_f = float(metric_models.distance(lp_F, lp_O))
                dino_cos = float(np.clip(orig_dino @ unit_vectors(dino_all[idx_u]), -1.0, 1.0))
                v_depth, _ = metric_models.depth(img)
                d_val, d_na = depth_consistency(
                    orig_depth, v_depth, ~sky_depth_mask, base_cfg["metrics"]["depth_percentiles"]
                )
                local_metric_cache[h] = {
                    "lpips_original": lpips_orig,
                    "lpips_T": lpips_t,
                    "lpips_R42": lpips_f,
                    "dino_cosine": dino_cos,
                    "depth_consistency": float(d_val) if d_val is not None else None,
                    "depth_na_reason": d_na,
                    "source_variant": "R6.1:gpu_new",
                }
            torch.cuda.synchronize()
            peak_vram_gpu = int(torch.cuda.max_memory_allocated())
        t_gpu_eval = perf_counter() - t_gpu0

        # Attach GPU metrics to all 58 configs
        for cid, entry in configs_out.items():
            gm = local_metric_cache[entry["output_pixel_hash"]]
            entry["gpu_metrics"] = {
                "lpips_original": gm["lpips_original"],
                "lpips_T": gm["lpips_T"],
                "lpips_R42": gm["lpips_R42"],
                "dino_cosine": gm["dino_cosine"],
                "depth_consistency": gm["depth_consistency"],
                "depth_na_reason": gm["depth_na_reason"],
            }

        total_configs += len(specs)
        total_r6_hits += r6_hits_slot
        total_r61_dedup_hits += dedup_hits_slot
        total_gpu_evals += gpu_new_slot

        slot_payload = {
            "r61_config_sha256": r61_sha,
            "r6_config_sha256": r6_sha,
            "r42_verified": True,
            "r42_expected_pixel_hash": expected_r42,
            "r42_source_png": str(f_src_path),
            "albedo_pixel_hash": alb_meta["albedo_native_pixel_hash"],
            "r6_parity_verified": sorted(r6_ref_hashes.keys()),
            "worker": worker,
            "sample": row,
            "dimensions": [H, W],
            "coverage": {
                "K_fraction": float(dom.K.mean()),
                "L_fraction": float(dom.L.mean()),
                "R_fraction": float(dom.R.mean()),
                "UI_fraction": float(dom.UI.mean()),
                "S_fraction": float(dom.S.mean()),
                "S_valid_fraction": float(sky_cache.sky_valid_fraction),
                "sky_unavailable": bool(sky_cache.sky_unavailable),
                "M_fraction": float(dom.M.mean()),
                "P_fraction": float(dom.P.mean()),
                "albedo_valid_fraction_of_M": float(alb_cache.valid_fraction_of_M),
                "free_shared_valid_fraction_of_M": float(free_shared_cache.valid_fraction_of_M),
                "free_standalone_valid_fraction_of_M": float(free_stand_cache.valid_fraction_of_M),
                "dark_shadow_pixels": int(np.count_nonzero(dark_mask)),
                "lit_shadow_pixels": int(np.count_nonzero(lit_mask)),
            },
            "sky_raw": {
                "sky_unavailable": bool(sky_cache.sky_unavailable),
                "raw_delta_log_y_median": float(sky_cache.raw_delta_log_y_median),
                "raw_v_centered": [float(x) for x in sky_cache.raw_v_centered],
            },
            "matched_budget": {
                "free_shared": mb_shared,
                "free_standalone": mb_stand,
            },
            "timing_and_cache": {
                "precompute_cpu_seconds": float(t_precompute),
                "compositing_cpu_seconds": float(t_inf_cpu),
                "diagnostics_cpu_seconds": float(t_diag_cpu),
                "gpu_eval_seconds": float(t_gpu_eval),
                "slot_total_seconds": float(perf_counter() - t_slot0),
                "gpu_eval_peak_vram_bytes": peak_vram_gpu,
                "total_configs": len(specs),
                "r6_cache_hits": r6_hits_slot,
                "r61_hash_dedup_hits": dedup_hits_slot,
                "new_gpu_evals": gpu_new_slot,
            },
            "configs": configs_out,
        }
        atomic_write(res_path, [canonical_bytes(slot_payload) + b"\n"])
        print(
            f"[R6.1] {sid} ({cond}) M={dom.M.mean()*100:.1f}% "
            f"r6_hits={r6_hits_slot} dedup={dedup_hits_slot} gpu_new={gpu_new_slot}/{len(specs)} "
            f"cpu_pre={t_precompute:.1f}s cpu_comp={t_inf_cpu:.1f}s gpu_eval={t_gpu_eval:.1f}s "
            f"vram={peak_vram_gpu/(1024**3):.2f}GiB"
        )

    print(
        f"[R6.1 DONE] total_configs={total_configs} r6_hits={total_r6_hits} "
        f"dedup_hits={total_r61_dedup_hits} new_gpu_evals={total_gpu_evals}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="GeoCERA Round 6.1 UIT Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prot = sub.add_parser("protocol")
    p_prot.add_argument("--repo-root", type=Path, required=True)
    p_prot.add_argument("--r6-config", type=Path, required=True)
    p_prot.add_argument("--r61-config", type=Path, required=True)
    p_prot.add_argument("--config", type=Path, required=True)
    p_prot.add_argument("--r42-config", type=Path, required=True)
    p_prot.add_argument("--sample", type=Path, required=True)
    p_prot.add_argument("--parity-csv", type=Path, required=True)
    p_prot.add_argument("--model-lock", type=Path, required=True)
    p_prot.add_argument("--shared-sha256", required=True)
    p_prot.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--r6-config", type=Path, required=True)
    p_run.add_argument("--r61-config", type=Path, required=True)
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--stage0", type=Path, required=True)
    p_run.add_argument("--dataset", type=Path, required=True)
    p_run.add_argument("--shared-manifest", type=Path, required=True)
    p_run.add_argument("--shared-sha256", required=True)
    p_run.add_argument("--model-lock", type=Path, required=True)
    p_run.add_argument("--sample", type=Path, required=True)
    p_run.add_argument("--parity-csv", type=Path, required=True)
    p_run.add_argument("--r6-run-root", type=Path, required=True)
    p_run.add_argument("--r42-roots", required=True)
    p_run.add_argument("--metric-model-index", type=Path, required=True)
    p_run.add_argument("--torch-index", type=Path, required=True)
    p_run.add_argument("--slots", default="")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "protocol":
        cmd_protocol(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
