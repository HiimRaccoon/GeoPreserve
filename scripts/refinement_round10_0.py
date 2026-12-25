"""UIT runner for experimental Phase 5 Round 10.0:
SOLO Light Source Detection & Geographic Permission Feasibility Study (D01-D10).

Subcommands:
  - protocol : Lock immutable protocol-manifest.json (SOLO checkpoint SHA-256,
               class mapping, semantic compatibility policy, diagnostic thresholds,
               Condition D gain=0.18 Light-only physics, input checksums).
  - smoke    : Verify SOLO checkpoint SHA-256 + strict key loading (0 missing/unexpected),
               verify 10/10 cached R4.2 D01-D10 lossless PNGs bit-exact against
               parity-per-slot.csv, and run live GPU SOLO inference smoke on D01.
  - run      : Run deterministic SOLO inference on Original X (before gain=0.18) for all
               10 locked Condition D slots (D01-D10), save isolated SOLO cache blobs,
               run complete permission/feasibility analysis (Levels A-E), and write
               CSVs + visualization bundles. ZERO new SD1.5 / ControlNet / SAM2 /
               GroundingDINO / Depth / DINOv3 / StreetCLIP inferences.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.config import load_config
from geocera.experimental.round10_0 import (
    R10_0_ALGORITHM_VERSION,
    SOLO_CLASSES,
    aggregate_feasibility_tables,
    analyze_slot_light_feasibility,
    condition_d_light_only_physics,
    extract_solo_instances,
    load_round10_0_config,
    load_solo_cache,
    load_solo_model,
    run_solo_inference,
    save_solo_cache,
    solo_cache_key,
)
from geocera.generation.color import reference
from geocera.generation.policy import permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.models.depth import normalize_depth
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from refinement_round7 import _load_r42_reference_hashes, _load_sample_rows


def _software_versions() -> dict[str, str]:
    import PIL
    import scipy

    vers = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        vers["cuda_device"] = torch.cuda.get_device_name(0)
    return vers


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    atomic_write(path, [buf.getvalue().encode("utf-8")])


def _find_r42_d_png(r42_d_dir: Path, sample_id: str, expected_hash: str, shape: tuple[int, int]) -> tuple[np.ndarray, Path]:
    candidates = [
        r42_d_dir / sample_id / "cpu-composite.png",
        r42_d_dir / f"{sample_id}.png",
        r42_d_dir / sample_id / f"{sample_id}.png",
    ]
    for path in candidates:
        if path.exists():
            arr = read_png(path, shape)
            got = pixel_hash(arr)
            if got != expected_hash:
                raise RuntimeError(
                    f"Cached R4.2 PNG hash mismatch for {sample_id} at {path}: got {got} != expected {expected_hash}"
                )
            return arr, path
    raise FileNotFoundError(
        f"Missing cached lossless R4.2 PNG for {sample_id} under {r42_d_dir}. "
        f"Refusing to fall back to JPEG or re-run diffusion."
    )


def _load_slot_full_context(
    data: LockedSources,
    base_cfg: dict[str, Any],
    row: dict[str, Any],
    r42_d_dir: Path,
    expected_r42_hash: str,
) -> dict[str, Any]:
    """Load verified cached Stage 0-2, depth, K/L/R, T, and R4.2 Final for one Condition D slot."""
    sid = row["sample_id"]
    source_id = row["source_id"]
    rgb_x, stage2_rows, stage2_masks, protected_union, ui_mask = data.source(source_id)
    h, w = rgb_x.shape[:2]

    # Load full Stage 1 segmentation (T1, T2, T3, scene) and raw dilated T1 mask
    seg_ref = data.stages["segment"][source_id]
    _, seg_meta, seg_packed = blob_for(data.shared_root, seg_ref)
    stage1_masks, protected_t1_dilated = decode_masks(seg_meta, seg_packed)
    stage1_regions = list(seg_meta["regions"])

    # Exact GeoCERA Condition D B3 permissions (identical to R4.2 core)
    caps = permissions(stage2_rows, stage2_masks, protected_union, "B3", "D")

    # Exposure-only reference T (gain = 0.18, keeping UI byte-exact)
    gain_d = float(base_cfg["diffusion"]["conditions"]["D"]["gain"])
    rgb_t = reference(rgb_x, gain_d, ui_mask)

    # Cached Depth Anything V2 normalized depth
    raw_depth = data.depth(source_id)
    depth_norm, _, _ = normalize_depth(raw_depth, base_cfg["metrics"]["depth_percentiles"])

    # Cached lossless R4.2 Final PNG verified bit-exact against parity-per-slot.csv
    rgb_r42, r42_path = _find_r42_d_png(r42_d_dir, sid, expected_r42_hash, (h, w))

    # Label/country lookup
    class_id = int(row["class_id"])
    country = str(row.get("country") or "")
    if not country:
        for lbl in data.inputs.labels:
            if int(lbl["class_id"]) == class_id:
                country = str(lbl.get("country") or lbl.get("class_name") or lbl.get("label") or lbl.get("name") or "")
                break
    if not country:
        country = str(source_id).split("/", 1)[0]

    return {
        "sample_id": sid,
        "slot_id": row["slot_id"],
        "source_id": source_id,
        "class_id": class_id,
        "country": country,
        "group": row["group"],
        "source_pixel_hash": pixel_hash(rgb_x),
        "r42_pixel_hash": expected_r42_hash,
        "r42_path": str(r42_path),
        "rgb_x": rgb_x,
        "rgb_t": rgb_t,
        "rgb_r42": rgb_r42,
        "caps": caps,
        "ui_mask": ui_mask,
        "protected_t1_dilated": protected_t1_dilated,
        "stage1_regions": stage1_regions,
        "stage1_masks": stage1_masks,
        "stage2_rows": stage2_rows,
        "stage2_masks": stage2_masks,
        "depth_norm": depth_norm.astype(np.float32),
    }


def cmd_protocol(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    sample_rows = _load_sample_rows(args.sample, r10_cfg["slots"])
    r42_hashes_all = _load_r42_reference_hashes(args.parity_csv)
    r42_hashes = {sid: r42_hashes_all[sid] for sid in r10_cfg["slots"]}

    r42_d = r10_cfg["analysis"]["r42_condition_d"]
    physics = condition_d_light_only_physics(
        exposure_gain=float(r42_d["exposure_gain"]),
        light_ratio_bounds=tuple(r42_d["light_ratio_bounds"]),
        glow_target_linear_y=float(r42_d["glow_target_linear_y_diagnostic"]),
    )

    protocol = {
        "experiment_id": r10_cfg["experiment_id"],
        "algorithm_version": R10_0_ALGORITHM_VERSION,
        "locked_before_inference": True,
        "condition": r10_cfg["condition"],
        "method": r10_cfg["method"],
        "slots": r10_cfg["slots"],
        "n_slots": len(r10_cfg["slots"]),
        "solo_reference": r10_cfg["solo_reference"],
        "analysis": r10_cfg["analysis"],
        "condition_d_light_only_physics": physics,
        "slot_manifest": [
            {
                "sample_id": r["sample_id"],
                "slot_id": r["slot_id"],
                "source_id": r["source_id"],
                "class_id": r["class_id"],
                "group": r["group"],
                "r42_pixel_hash": r42_hashes[r["sample_id"]],
            }
            for r in sample_rows
        ],
        "software_versions": _software_versions(),
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round10_0_experimental.json": file_checksum(args.r10_config),
            "sample.jsonl": file_checksum(args.sample),
            "parity_per_slot_csv": file_checksum(args.parity_csv),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(f"[protocol] Locked Round 10.0 protocol for {len(sample_rows)} Condition D slots.", flush=True)


def cmd_smoke(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    base_cfg = load_config(args.config).scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, r10_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    model, ckpt_info = load_solo_model(
        args.solo_checkpoint,
        device=device,
        expected_sha256=r10_cfg["solo_reference"]["checkpoint_sha256"],
    )
    if device == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t_load0

    expected_classes = [c["name"] for c in SOLO_CLASSES]
    if ckpt_info["dataset_classes"] != expected_classes:
        raise RuntimeError(
            f"SOLO checkpoint dataset classes mismatch: got {ckpt_info['dataset_classes']} != {expected_classes}"
        )

    # Verify all 10 cached R4.2 D01-D10 PNGs bit-exact
    r42_parity = []
    contexts = {}
    for row in rows:
        sid = row["sample_id"]
        ctx = _load_slot_full_context(data, base_cfg, row, args.r42_d_dir, r42_hashes[sid])
        contexts[sid] = ctx
        r42_parity.append({
            "sample_id": sid,
            "slot_id": ctx["slot_id"],
            "source_pixel_hash": ctx["source_pixel_hash"],
            "r42_pixel_hash": ctx["r42_pixel_hash"],
            "r42_path": ctx["r42_path"],
            "parity_ok": True,
        })

    # Live GPU SOLO smoke on D01 Original X
    d01 = contexts["D01"]
    t_inf0 = time.perf_counter()
    res = run_solo_inference(model, d01["rgb_x"], device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    inf_seconds = time.perf_counter() - t_inf0
    peak_alloc = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved()) if device == "cuda" else 0

    audit = analyze_slot_light_feasibility(
        sample_id="D01",
        slot_id=d01["slot_id"],
        source_id=d01["source_id"],
        country=d01["country"],
        group=d01["group"],
        rgb_x=d01["rgb_x"],
        rgb_t=d01["rgb_t"],
        rgb_r42=d01["rgb_r42"],
        pred_id=res["pred_id"],
        pred_conf=res["pred_conf"],
        caps=d01["caps"],
        ui_mask=d01["ui_mask"],
        protected_t1_dilated=d01["protected_t1_dilated"],
        stage1_regions=d01["stage1_regions"],
        stage1_masks=d01["stage1_masks"],
        stage2_rows=d01["stage2_rows"],
        stage2_masks=d01["stage2_masks"],
        depth_norm=d01["depth_norm"],
        cfg=r10_cfg,
    )

    smoke_summary = {
        "experiment_id": r10_cfg["experiment_id"],
        "algorithm_version": R10_0_ALGORITHM_VERSION,
        "worker": worker_metadata(),
        "device": device,
        "checkpoint_verification": ckpt_info,
        "model_load_seconds": round(load_seconds, 4),
        "d01_inference_seconds": round(inf_seconds, 4),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "d01_preprocess": res["preprocess"],
        "d01_unused_channel_pixels": res["unused_channel_pixels"],
        "d01_max_unused_channel_prob": res["max_unused_channel_prob"],
        "d01_slot_summary": audit["slot_summary"],
        "r42_d_parity_all_10_ok": all(x["parity_ok"] for x in r42_parity),
        "r42_d_parity": r42_parity,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "smoke-summary.json", [json.dumps(smoke_summary, indent=2).encode("utf-8") + b"\n"])
    s = audit["slot_summary"]
    print(
        f"[smoke] PASS! ckpt strict=True (0 missing/unexpected), 10/10 R4.2 D parity OK, "
        f"D01 SOLO inf={inf_seconds:.2f}s peak_alloc={peak_alloc/1e9:.2f}GB "
        f"insts A={s['n_instances_A_detected']} B={s['n_instances_B_spatially_editable']} "
        f"C={s['n_instances_C_semantically_compatible']} D={s['n_instances_D_r42_compatible']} "
        f"unused_ch_px={res['unused_channel_pixels']}",
        flush=True,
    )


def cmd_run(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    base_cfg = load_config(args.config).scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, r10_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = args.out / "slot_viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ckpt_sha = r10_cfg["solo_reference"]["checkpoint_sha256"]
    model = None
    ckpt_info = None
    load_seconds = 0.0
    total_compute_seconds = 0.0
    cache_hits = 0
    cache_misses = 0

    slot_summaries: list[dict[str, Any]] = []
    all_instances: list[dict[str, Any]] = []
    per_slot_runtime: list[dict[str, Any]] = []

    for row in rows:
        sid = row["sample_id"]
        ctx = _load_slot_full_context(data, base_cfg, row, args.r42_d_dir, r42_hashes[sid])
        ckey = solo_cache_key(ctx["source_pixel_hash"], ckpt_sha, r10_cfg)
        cpath = cache_dir / f"{sid}.bin"
        loaded = load_solo_cache(cpath, ckey)

        if loaded is not None:
            cmeta, carrs, csha = loaded
            pred_id = carrs["pred_id"]
            pred_conf = carrs["pred_conf"]
            fg_prob = carrs["fg_prob"]
            unused_px = int(cmeta["unused_channel_pixels"])
            max_unused_prob = float(cmeta["max_unused_channel_prob"])
            prep_meta = cmeta["preprocess"]
            inf_s = 0.0
            from_cache = True
            cache_hits += 1
        else:
            if model is None:
                t_l0 = time.perf_counter()
                model, ckpt_info = load_solo_model(args.solo_checkpoint, device=device, expected_sha256=ckpt_sha)
                if device == "cuda":
                    torch.cuda.synchronize()
                load_seconds = time.perf_counter() - t_l0

            t0 = time.perf_counter()
            res = run_solo_inference(model, ctx["rgb_x"], device=device)
            if device == "cuda":
                torch.cuda.synchronize()
            inf_s = time.perf_counter() - t0
            total_compute_seconds += inf_s

            _, inst_map_tmp, inst_audit_tmp = extract_solo_instances(res["pred_id"])
            csha = save_solo_cache(
                cpath,
                ckey,
                res,
                inst_map_tmp,
                inst_audit_tmp,
                extra_meta={
                    "sample_id": sid,
                    "slot_id": ctx["slot_id"],
                    "source_id": ctx["source_id"],
                    "source_pixel_hash": ctx["source_pixel_hash"],
                    "checkpoint_sha256": ckpt_sha,
                },
            )
            pred_id = res["pred_id"]
            pred_conf = res["pred_conf"]
            fg_prob = res["fg_prob"]
            unused_px = int(res["unused_channel_pixels"])
            max_unused_prob = float(res["max_unused_channel_prob"])
            prep_meta = res["preprocess"]
            from_cache = False
            cache_misses += 1

        audit = analyze_slot_light_feasibility(
            sample_id=sid,
            slot_id=ctx["slot_id"],
            source_id=ctx["source_id"],
            country=ctx["country"],
            group=ctx["group"],
            rgb_x=ctx["rgb_x"],
            rgb_t=ctx["rgb_t"],
            rgb_r42=ctx["rgb_r42"],
            pred_id=pred_id,
            pred_conf=pred_conf,
            caps=ctx["caps"],
            ui_mask=ctx["ui_mask"],
            protected_t1_dilated=ctx["protected_t1_dilated"],
            stage1_regions=ctx["stage1_regions"],
            stage1_masks=ctx["stage1_masks"],
            stage2_rows=ctx["stage2_rows"],
            stage2_masks=ctx["stage2_masks"],
            depth_norm=ctx["depth_norm"],
            cfg=r10_cfg,
        )

        srow = dict(audit["slot_summary"])
        srow["unused_channel_pixels"] = unused_px
        srow["max_unused_channel_prob"] = max_unused_prob
        srow["solo_cache_sha256"] = csha
        srow["solo_from_cache"] = from_cache
        srow["solo_infer_seconds"] = round(inf_s, 4)
        slot_summaries.append(srow)
        all_instances.extend(audit["instances"])

        # Save visualization bundle for gallery exporter (never committed raw to git)
        atomic_write(viz_dir / f"{sid}_orig.png", [png_bytes(ctx["rgb_x"])])
        atomic_write(viz_dir / f"{sid}_T.png", [png_bytes(ctx["rgb_t"])])
        atomic_write(viz_dir / f"{sid}_r42.png", [png_bytes(ctx["rgb_r42"])])
        np.savez_compressed(
            viz_dir / f"{sid}_masks.npz",
            pred_id=pred_id.astype(np.uint8),
            pred_conf=pred_conf.astype(np.float16),
            fg_prob=fg_prob.astype(np.float16),
            instance_map=audit["instance_map"].astype(np.int32),
            caps=ctx["caps"].astype(np.uint8),
            ui_mask=ctx["ui_mask"].astype(np.uint8),
            protected_union=audit["protected_union"].astype(np.uint8),
            editable_union=audit["editable_union"].astype(np.uint8),
            compatible_union=audit["compatible_union"].astype(np.uint8),
            depth_norm=ctx["depth_norm"].astype(np.float16),
        )

        per_slot_runtime.append({
            "sample_id": sid,
            "country": ctx["country"],
            "from_cache": from_cache,
            "infer_seconds": round(inf_s, 4),
            "cache_sha256": csha,
            "preprocess": prep_meta,
            "n_A": srow["n_instances_A_detected"],
            "n_B": srow["n_instances_B_spatially_editable"],
            "n_C": srow["n_instances_C_semantically_compatible"],
            "n_D": srow["n_instances_D_r42_compatible"],
            "unused_px": unused_px,
        })
        print(
            f"[run] {sid} ({ctx['country']}): A={srow['n_instances_A_detected']} "
            f"B={srow['n_instances_B_spatially_editable']} C={srow['n_instances_C_semantically_compatible']} "
            f"D={srow['n_instances_D_r42_compatible']} light_px={srow['light_total_px']} "
            f"f_K={srow['light_f_K']:.3f} f_L={srow['light_f_L']:.3f} f_R={srow['light_f_R']:.3f} "
            f"t={inf_s:.2f}s cache={from_cache}",
            flush=True,
        )

    tables = aggregate_feasibility_tables(slot_summaries, all_instances, r10_cfg)
    peak_alloc = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved()) if device == "cuda" else 0

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "per-slot.csv", slot_summaries)
    _write_csv(args.out / "per-instance.csv", all_instances)
    _write_csv(args.out / "per-class.csv", tables["per_class"])
    _write_csv(args.out / "permission-summary.csv", tables["permission_summary"])
    _write_csv(args.out / "coverage-sensitivity.csv", tables["coverage_sensitivity"])

    r42_d = r10_cfg["analysis"]["r42_condition_d"]
    physics = condition_d_light_only_physics(
        exposure_gain=float(r42_d["exposure_gain"]),
        light_ratio_bounds=tuple(r42_d["light_ratio_bounds"]),
        glow_target_linear_y=float(r42_d["glow_target_linear_y_diagnostic"]),
    )

    repro = {
        "experiment_id": r10_cfg["experiment_id"],
        "algorithm_version": R10_0_ALGORITHM_VERSION,
        "worker": worker_metadata(),
        "software_versions": _software_versions(),
        "solo_checkpoint": ckpt_info or {"checkpoint_sha256": ckpt_sha, "note": "all 10 slots loaded from verified cache"},
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "new_sd15_inferences": 0,
        "new_controlnet_inferences": 0,
        "new_segmentation_inferences": 0,
        "new_depth_inferences": 0,
        "new_solo_inferences": cache_misses,
        "model_load_seconds": round(load_seconds, 4),
        "total_solo_compute_seconds": round(total_compute_seconds, 4),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "condition_d_light_only_physics": physics,
        "per_slot_runtime": per_slot_runtime,
    }
    atomic_write(args.out / "reproducibility.json", [json.dumps(repro, indent=2).encode("utf-8") + b"\n"])
    atomic_write(
        args.out / "run-summary.json",
        [json.dumps({
            "permission_summary": tables["permission_summary"],
            "per_class": tables["per_class"],
            "condition_d_light_only_physics": physics,
        }, indent=2).encode("utf-8") + b"\n"],
    )
    print(
        f"[run] DONE! 10/10 D slots audited: total instances A={len(all_instances)}, "
        f"new_solo={cache_misses}, cache_hits={cache_hits}, compute={total_compute_seconds:.2f}s, "
        f"peak_alloc={peak_alloc/1e9:.2f}GB",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 10.0 SOLO Feasibility Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--r10-config", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--r42-config", type=Path, required=True)
        p.add_argument("--sample", type=Path, required=True)
        p.add_argument("--parity-csv", type=Path, required=True)
        p.add_argument("--model-lock", type=Path, required=True)
        p.add_argument("--shared-sha256", type=str, required=True)
        p.add_argument("--out", type=Path, required=True)

    p_proto = sub.add_parser("protocol")
    _add_common(p_proto)

    for name in ("smoke", "run"):
        p_exec = sub.add_parser(name)
        _add_common(p_exec)
        p_exec.add_argument("--stage0", type=Path, required=True)
        p_exec.add_argument("--dataset", type=Path, required=True)
        p_exec.add_argument("--shared-manifest", type=Path, required=True)
        p_exec.add_argument("--r42-d-dir", type=Path, required=True)
        p_exec.add_argument("--solo-checkpoint", type=Path, required=True)
        if name == "run":
            p_exec.add_argument("--cache-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "protocol":
        cmd_protocol(args)
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
