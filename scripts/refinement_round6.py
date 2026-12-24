"""UIT execution runner for experimental Phase 5 Round 6 (A01-A10, C01-C10).

Subcommands:
  - protocol: lock immutable protocol manifest before generating any output
  - preflight: verify DiffusionRenderer encoding/alignment on synthetic fixture + 2 slots (A01, C01)
  - albedo: run/cache DiffusionRenderer diffuse_albedo for all 20 A/C sources
  - run: execute R6.0-R6.4, R6.4-Uniform, R6.3-Lstar, StreetCLIP scoring, and GPU metrics (LPIPS/DINOv3/Depth)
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

from geocera.artifacts import (
    atomic_write,
    canonical_bytes,
    digest,
    file_checksum,
    open_artifact,
    read_records,
)
from geocera.evidence.regions import SKY
from geocera.experimental.round6 import (
    ALL_VARIANTS,
    apply_combiner,
    build_domains,
    compute_albedo_shadow_attenuation,
    compute_round6_diagnostics,
    compute_sky_harmonization,
    compute_uniform_gates,
    load_round6_config,
    luminance,
    score_r64_photometric_evidence,
)
from geocera.experimental.round6_albedo import (
    DiffusionRendererAlbedoEstimator,
    decode_albedo_linear,
    pad_to_square,
    unpad_and_resample,
)
from geocera.generation.color import linear, reference, rgb_bytes
from geocera.generation.policy import KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.embedding import unit_vectors
from geocera.models.shared_runtime import LockedModels
from geocera.models.streetclip import StreetCLIP
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata


def _load_sample_rows(sample_path: Path, allowed_ids: list[str]) -> list[dict[str, Any]]:
    wanted = set(allowed_ids)
    rows = []
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["sample_id"] in wanted:
            rows.append(rec)
    by_id = {r["sample_id"]: r for r in rows}
    missing = [sid for sid in allowed_ids if sid not in by_id]
    if missing:
        raise ValueError(f"Missing slots in sample manifest: {missing}")
    return [by_id[sid] for sid in allowed_ids]


def _load_r42_reference_hashes(parity_csv: Path) -> dict[str, str]:
    hashes = {}
    with parity_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hashes[row["sample_id"]] = row["published_pixel_hash"]
    return hashes


def _find_r42_lossless_png(sample_id: str, condition: str, search_roots: list[Path], shape: tuple[int, int], expected_hash: str) -> tuple[np.ndarray, Path]:
    """Locate verified lossless R4.2 final PNG matching expected_hash byte-for-byte."""
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        candidates.extend([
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
        f"Verified lossless R4.2 PNG not found for {sample_id} (expected pixel_hash={expected_hash}) "
        f"across {[str(r) for r in search_roots]}"
    )


def _load_confuser_id(data: LockedSources, source_id: str) -> int:
    _, score, _ = blob_for(data.shared_root, data.stages["score"][source_id])
    return int(score["confuser_id"])


def _load_labels(stage0: Path) -> list[dict[str, Any]]:
    return list(read_records(open_artifact(stage0 / "labels.jsonl", "labels")))


def cmd_protocol(args: argparse.Namespace) -> None:
    cfg, cfg_sha = load_round6_config(args.r6_config)
    sample_path = Path(args.sample)
    parity_path = Path(args.parity_csv)
    rows = _load_sample_rows(sample_path, cfg["reference_baseline"]["slots"])
    ref_hashes = _load_r42_reference_hashes(parity_path)

    code_hashes = {}
    for rel in (
        "configs/round6_experimental.json",
        "src/geocera/experimental/round6.py",
        "src/geocera/experimental/round6_albedo.py",
        "scripts/refinement_round6.py",
        "scripts/refinement_round6_gallery.py",
        "tests/unit/test_round6_experimental.py",
    ):
        p = Path(args.repo_root) / rel
        if p.exists():
            code_hashes[rel] = file_checksum(p)

    manifest = {
        "protocol_version": cfg["protocol_version"],
        "r6_config_sha256": cfg_sha,
        "r6_config": cfg,
        "base_config_sha256": file_checksum(Path(args.config)),
        "r42_config_sha256": file_checksum(Path(args.r42_config)),
        "sample_manifest_sha256": file_checksum(sample_path),
        "parity_csv_sha256": file_checksum(parity_path),
        "model_lock_sha256": file_checksum(Path(args.model_lock)),
        "shared_manifest_sha256": args.shared_sha256,
        "code_snapshot_hashes": code_hashes,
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
                "source_hash": r["source_hash"],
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
        "r6_config_sha256": cfg_sha,
        "slot_count": len(rows),
    }))


def cmd_albedo(args: argparse.Namespace) -> None:
    cfg, cfg_sha = load_round6_config(args.r6_config)
    sample_rows = _load_sample_rows(Path(args.sample), cfg["reference_baseline"]["slots"])
    if args.slots:
        wanted = set(args.slots.split(","))
        sample_rows = [r for r in sample_rows if r["sample_id"] in wanted]

    data = LockedSources(args)
    out_root = Path(args.out)
    albedo_dir = out_root / "albedo"
    albedo_dir.mkdir(parents=True, exist_ok=True)
    worker = worker_metadata()

    est = DiffusionRendererAlbedoEstimator(
        dr_repo_dir=args.dr_repo,
        checkpoint_dir=args.dr_checkpoint,
        svd_aux_dir=args.svd_aux,
        cfg=cfg,
        extra_pythonpath=args.extra_pythonpath,
    )

    records = []
    if args.verify_fixture:
        # Synthetic encoding & alignment verification on a 662x1536 multi-patch Macbeth-like fixture
        H, W = 662, 1536
        fix = np.full((H, W, 3), 128, dtype=np.uint8)
        fix[100:300, 100:500] = [200, 200, 200]  # bright gray
        fix[100:300, 550:950] = [80, 80, 80]     # dark gray
        fix[350:550, 100:500] = [180, 70, 60]    # muted red
        fix[350:550, 550:950] = [60, 140, 80]    # muted green
        fix[350:550, 1000:1400] = [60, 90, 180]  # muted blue
        albedo_fix, fix_meta = est.infer_single(fix)
        albedo_lin = decode_albedo_linear(albedo_fix)
        fix_report = {
            **fix_meta,
            "worker": worker,
            "patch_means_uint8": {
                "bright_gray": [float(x) for x in albedo_fix[130:270, 130:470].mean(axis=(0, 1))],
                "dark_gray": [float(x) for x in albedo_fix[130:270, 580:920].mean(axis=(0, 1))],
                "red": [float(x) for x in albedo_fix[380:520, 130:470].mean(axis=(0, 1))],
                "green": [float(x) for x in albedo_fix[380:520, 580:920].mean(axis=(0, 1))],
                "blue": [float(x) for x in albedo_fix[380:520, 1030:1370].mean(axis=(0, 1))],
            },
            "patch_means_linear": {
                "bright_gray": float(luminance(albedo_lin)[130:270, 130:470].mean()),
                "dark_gray": float(luminance(albedo_lin)[130:270, 580:920].mean()),
            },
            "finite": bool(np.isfinite(albedo_lin).all()),
            "shape_exact": list(albedo_fix.shape) == [H, W, 3],
        }
        # Verify alignment & non-inverted color order
        assert fix_report["shape_exact"] and fix_report["finite"]
        assert fix_report["patch_means_uint8"]["bright_gray"][0] > fix_report["patch_means_uint8"]["dark_gray"][0]
        assert fix_report["patch_means_uint8"]["red"][0] > fix_report["patch_means_uint8"]["red"][2]
        assert fix_report["patch_means_uint8"]["blue"][2] > fix_report["patch_means_uint8"]["blue"][0]
        atomic_write(out_root / "albedo-fixture-verify.json", [canonical_bytes(fix_report) + b"\n"])
        print("FIXTURE_VERIFY_OK", json.dumps({
            "runtime_s": round(fix_meta["runtime_seconds"], 2),
            "peak_vram_gib": round(fix_meta["peak_allocated_bytes"] / (1024**3), 2),
            "patches": fix_report["patch_means_uint8"],
        }))

    for row in sample_rows:
        sid = row["sample_id"]
        src_id = row["source_id"]
        rgb, _, _, _, _ = data.source(src_id)
        albedo, meta, reused = est.get_or_compute(src_id, rgb, albedo_dir)
        albedo_lin = decode_albedo_linear(albedo)
        rec = {
            "sample_id": sid,
            "source_id": src_id,
            "reused_cache": reused,
            "albedo_mean_y_lin": float(luminance(albedo_lin).mean()),
            "albedo_min_y_lin": float(luminance(albedo_lin).min()),
            "albedo_max_y_lin": float(luminance(albedo_lin).max()),
            "finite": bool(np.isfinite(albedo_lin).all()),
            **meta,
        }
        if not rec["finite"]:
            raise ValueError(f"Non-finite albedo for {sid}")
        records.append(rec)
        print(f"[ALBEDO] {sid} ({src_id}) reused={reused} t={meta['runtime_seconds']:.2f}s vram={meta['peak_allocated_bytes']/(1024**3):.2f}GiB meanY={rec['albedo_mean_y_lin']:.3f}")

    summary = {
        "r6_config_sha256": cfg_sha,
        "worker": worker,
        "count": len(records),
        "new_runs": sum(1 for r in records if not r["reused_cache"]),
        "reused_runs": sum(1 for r in records if r["reused_cache"]),
        "records": records,
    }
    atomic_write(out_root / f"albedo-log-{worker.get('job_id') or 'local'}.json", [canonical_bytes(summary) + b"\n"])


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    cfg, cfg_sha = load_round6_config(args.r6_config)
    sample_rows = _load_sample_rows(Path(args.sample), cfg["reference_baseline"]["slots"])
    if args.slots:
        wanted = set(args.slots.split(","))
        sample_rows = [r for r in sample_rows if r["sample_id"] in wanted]

    ref_hashes = _load_r42_reference_hashes(Path(args.parity_csv))
    r42_roots = [Path(p) for p in args.r42_roots.split(":") if p]
    out_root = Path(args.out)
    albedo_dir = out_root / "albedo"
    worker = worker_metadata()

    data = LockedSources(args)
    base_cfg = data.config.scientific
    labels = data.inputs.labels

    # Load StreetCLIP and Stage 4 metric models (LPIPS, DINOv3, Depth)
    sc_models = LockedModels(data.config, Path(args.model_index), Path(args.model_lock), ["streetclip"])
    streetclip = StreetCLIP(sc_models, base_cfg, labels)
    metric_models = Models(SimpleNamespace(
        config=Path(args.config),
        model_lock=Path(args.model_lock),
        model_index=Path(args.metric_model_index),
        torch_index=Path(args.torch_index),
    ))

    # Load albedo cache index
    albedo_by_source: dict[str, tuple[Path, dict[str, Any]]] = {}
    for mp in sorted(albedo_dir.glob("albedo-*.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        pp = mp.with_suffix(".png")
        if pp.exists() and file_checksum(pp) == m.get("png_sha256"):
            albedo_by_source[m["source_id"]] = (pp, m)

    slot_results = []
    for row in sample_rows:
        t_slot0 = perf_counter()
        sid = row["sample_id"]
        src_id = row["source_id"]
        cond = row["executed_condition"]
        gain = float(row["gain"])
        class_id = int(row["class_id"])

        slot_dir = out_root / "slots" / sid
        summary_path = slot_dir / "slot-result.json"
        if summary_path.exists() and not args.force:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("r6_config_sha256") == cfg_sha and existing.get("r42_verified"):
                print(f"[RESUME] {sid} already verified, skipping")
                slot_results.append(existing)
                continue

        slot_dir.mkdir(parents=True, exist_ok=True)
        X_bytes, regions, masks, protected, ui_locked = data.source(src_id)
        H, W = X_bytes.shape[:2]
        T_bytes = reference(X_bytes, gain, ui_locked)
        caps = permissions(regions, masks, protected, "B3", cond)
        owners_L = light_owners(regions, masks, caps, "B3", cond)

        # Verify lossless R4.2 final PNG bit-exact against published parity hash
        expected_r42 = ref_hashes[sid]
        F_bytes, f_src_path = _find_r42_lossless_png(sid, cond, r42_roots, (H, W), expected_r42)
        if pixel_hash(F_bytes) != expected_r42:
            raise ValueError(f"R6.0 parity mismatch for {sid}")

        # Verify K == T and UI == X on reference F itself
        if int(np.abs(F_bytes[caps == KEEP].astype(np.int16) - T_bytes[caps == KEEP].astype(np.int16)).max(initial=0)) != 0:
            raise ValueError(f"Reference F violates Keep==T on {sid}")
        if not np.array_equal(F_bytes[ui_locked], X_bytes[ui_locked]):
            raise ValueError(f"Reference F violates UI==X on {sid}")

        # Load verified cached diffuse_albedo for source_id
        if src_id not in albedo_by_source:
            raise FileNotFoundError(f"Missing cached diffuse_albedo for {sid} ({src_id}); run `albedo` first")
        alb_path, alb_meta = albedo_by_source[src_id]
        A_bytes = read_png(alb_path, (H, W))
        if pixel_hash(A_bytes) != alb_meta["albedo_native_pixel_hash"]:
            raise ValueError(f"Albedo pixel hash mismatch for {sid}")

        X_lin = linear(X_bytes / np.float32(255.0))
        T_lin = linear(T_bytes / np.float32(255.0))
        F_lin = linear(F_bytes / np.float32(255.0))
        A_lin = decode_albedo_linear(A_bytes)

        # Build exact Round 6 domains
        dom = build_domains(regions, masks, caps, owners_L, ui_locked, cond, cfg, method="B3")

        # R6.1 Sky harmonization
        sky_info = compute_sky_harmonization(F_lin, T_lin, dom.S, cfg)
        b_sky = sky_info["b"]
        c_sky = sky_info["c"]

        # R6.2 Albedo shadow attenuation
        r62_info = compute_albedo_shadow_attenuation(X_lin, A_lin, dom.M, dom.parent_id_map, cfg)
        d_map = r62_info["d_map"]
        l_comb = (b_sky + d_map).astype(np.float32)

        # R6.4 StreetCLIP photometric evidence scoring
        confuser_id = _load_confuser_id(data, src_id)
        torch.cuda.reset_peak_memory_stats()
        t_sc0 = perf_counter()
        r64_info = score_r64_photometric_evidence(
            F_bytes, T_bytes, X_bytes, l_comb, c_sky, dom, regions, masks,
            class_id=class_id, confuser_id=confuser_id, source_id=src_id,
            streetclip_fn=streetclip, cfg=cfg, batch_size=8,
        )
        torch.cuda.synchronize()
        sc_time = perf_counter() - t_sc0
        sc_vram = int(torch.cuda.max_memory_allocated())

        # R6.4-Uniform budget-matched constant gates
        uni_info = compute_uniform_gates(
            r64_info["g_light_smooth"], r64_info["g_color_smooth"],
            dom, l_comb, c_sky, r64_info["na_light"], r64_info["na_color"],
        )

        # Synthesize all variants through the unified combiner
        variant_specs: list[tuple[str, dict[str, Any]]] = [
            ("R6.0", {"noop": True}),
            ("R6.1", {"l": b_sky, "c": c_sky, "gl": 1.0, "gc": 1.0, "lstar": False}),
            ("R6.2", {"l": d_map, "c": np.zeros(3, dtype=np.float32), "gl": 1.0, "gc": 1.0, "lstar": False}),
            ("R6.3", {"l": l_comb, "c": c_sky, "gl": 1.0, "gc": 1.0, "lstar": False}),
            ("R6.4", {"l": l_comb, "c": c_sky, "gl": r64_info["g_light_smooth"], "gc": r64_info["g_color_smooth"], "lstar": False}),
            ("R6.4-Uniform", {"l": l_comb, "c": c_sky, "gl": uni_info["g_light_map"], "gc": uni_info["g_color_map"], "lstar": False}),
        ]
        if cond in cfg["variants"]["lstar_conditions"]:
            variant_specs.append(("R6.3-Lstar", {"l": l_comb, "c": c_sky, "gl": 1.0, "gc": 1.0, "lstar": True}))

        # Shared reference features for Stage 4 GPU metrics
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

        # Save base references X, T, Albedo in slot_dir for clean self-contained export
        for name, arr in (("X.png", X_bytes), ("T.png", T_bytes)):
            atomic_write(slot_dir / name, [png_bytes(arr)])

        variants_out: dict[str, Any] = {}
        r63_a_map = None
        r64_a_map = None
        uni_a_map = None

        for vname, vspec in variant_specs:
            if vspec.get("noop"):
                out_bytes = F_bytes.copy()
                cstats = {
                    "empty_M": not dom.M.any(),
                    "pre_clip_fraction": 0.0,
                    "post_clip_fraction": 0.0,
                    "l_clamp_fraction": 0.0,
                    "changed_pixels": 0,
                    "changed_fraction": 0.0,
                    "keep_max_error": 0,
                    "ui_max_error": 0,
                    "outside_M_max_error": 0,
                }
            else:
                out_bytes, cstats = apply_combiner(
                    F_bytes, T_bytes, X_bytes, vspec["l"], vspec["c"], dom, cfg,
                    g_light=vspec["gl"], g_color=vspec["gc"], allow_color_on_M=vspec["lstar"],
                )
                if vname == "R6.3":
                    r63_a_map = cstats.pop("a_map", None)
                    cstats.pop("k_map", None)
                elif vname == "R6.4":
                    r64_a_map = cstats.pop("a_map", None)
                    cstats.pop("k_map", None)
                elif vname == "R6.4-Uniform":
                    uni_a_map = cstats.pop("a_map", None)
                    cstats.pop("k_map", None)
                else:
                    cstats.pop("a_map", None)
                    cstats.pop("k_map", None)

            # Save lossless PNG & reload to verify PNG roundtrip invariants
            v_png = slot_dir / f"{vname}.png"
            atomic_write(v_png, [png_bytes(out_bytes)])
            reloaded = read_png(v_png, (H, W))
            if not np.array_equal(reloaded, out_bytes):
                raise ValueError(f"PNG roundtrip mismatch on {sid} {vname}")
            out_pix_hash = pixel_hash(reloaded)
            if vname == "R6.0" and out_pix_hash != expected_r42:
                raise ValueError(f"R6.0 reloaded PNG hash mismatch on {sid}")

            # Verify Keep == T, UI == X, outside M == F after PNG decode
            keep_err = int(np.abs(reloaded[dom.K].astype(np.int16) - T_bytes[dom.K].astype(np.int16)).max(initial=0))
            ui_err = int(np.abs(reloaded[dom.UI].astype(np.int16) - X_bytes[dom.UI].astype(np.int16)).max(initial=0))
            out_m_err = int(np.abs(reloaded[~dom.M].astype(np.int16) - F_bytes[~dom.M].astype(np.int16)).max(initial=0))
            if keep_err or ui_err or out_m_err:
                raise ValueError(f"Post-decode invariant failed on {sid} {vname}: {keep_err}/{ui_err}/{out_m_err}")

            # Stage 4 GPU metrics
            lp_O = metric_models.lpips_input(reloaded)
            lpips_X = float(metric_models.distance(lp_X, lp_O))
            lpips_T = float(metric_models.distance(lp_T, lp_O))
            lpips_F = float(metric_models.distance(lp_F, lp_O))
            dino_cos = float(np.clip(orig_dino @ unit_vectors(metric_models.dino([reloaded])[0]), -1.0, 1.0))
            v_depth, _ = metric_models.depth(reloaded)
            depth_val, depth_na = depth_consistency(
                orig_depth, v_depth, ~sky_depth_mask, base_cfg["metrics"]["depth_percentiles"]
            )

            # Non-GPU photometric, shading, color, texture & semantic class diagnostics
            diag = compute_round6_diagnostics(
                X_bytes, T_bytes, F_bytes, reloaded, A_lin, dom, r62_info["valid_d_mask"], sky_info, cfg
            )

            variants_out[vname] = {
                "output_pixel_hash": out_pix_hash,
                "output_sha256": file_checksum(v_png),
                "lpips_original": lpips_X,
                "lpips_T": lpips_T,
                "lpips_R42": lpips_F,
                "dino_cosine": dino_cos,
                "depth_consistency": depth_val,
                "depth_na_reason": depth_na,
                "keep_pixel_error": keep_err,
                "ui_pixel_error": ui_err,
                "outside_M_pixel_error": out_m_err,
                "combiner": cstats,
                "diagnostics": diag,
            }

        # Budget deviation between R6.4 and R6.4-Uniform after clipping & uint8 quantization
        r64_mae = variants_out["R6.4"]["diagnostics"]["M"]["rgb_mae"] or 0.0
        uni_mae = variants_out["R6.4-Uniform"]["diagnostics"]["M"]["rgb_mae"] or 0.0
        r64_logy = variants_out["R6.4"]["diagnostics"]["M"]["log_y_shift_abs_mean"] or 0.0
        uni_logy = variants_out["R6.4-Uniform"]["diagnostics"]["M"]["log_y_shift_abs_mean"] or 0.0

        # Save visualization maps compactly in slot_dir/maps.npz
        np.savez_compressed(
            slot_dir / "maps.npz",
            caps=caps,
            M=dom.M,
            P=dom.P,
            S=dom.S,
            UI=dom.UI,
            albedo_u8=A_bytes,
            s_fine=r62_info["s_fine_map"].astype(np.float16),
            s_local=r62_info["s_local_map"].astype(np.float16),
            d_map=d_map.astype(np.float16),
            a_r63=(r63_a_map if r63_a_map is not None else np.zeros((H, W), dtype=np.float32)).astype(np.float16),
            a_r64=(r64_a_map if r64_a_map is not None else np.zeros((H, W), dtype=np.float32)).astype(np.float16),
            g_light_raw=r64_info["g_light_raw"].astype(np.float16),
            g_light_smooth=r64_info["g_light_smooth"].astype(np.float16),
            g_color_smooth=r64_info["g_color_smooth"].astype(np.float16),
            na_light=r64_info["na_light"],
            na_color=r64_info["na_color"],
            valid_d=r62_info["valid_d_mask"],
        )

        slot_time = perf_counter() - t_slot0
        slot_record = {
            "r6_config_sha256": cfg_sha,
            "r42_verified": True,
            "r42_source_png": str(f_src_path),
            "r42_expected_pixel_hash": expected_r42,
            "worker": worker,
            "sample": {k: row[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group",
                                           "executed_condition", "gain", "noise_seed", "source_hash")},
            "confuser_id": confuser_id,
            "dimensions": [H, W],
            "coverage": {
                "K_fraction": float(dom.K.mean()),
                "L_fraction": float(dom.L.mean()),
                "R_fraction": float(dom.R.mean()),
                "UI_fraction": float(dom.UI.mean()),
                "S_fraction": float(dom.S.mean()),
                "M_fraction": float(dom.M.mean()),
                "M_L_fraction": float((dom.M & dom.L).mean()),
                "P_fraction": float(dom.P.mean()),
                "r_overlap_pixels": dom.r_overlap_pixels,
                "class_fractions_of_img": {
                    lbl: float((dom.M & (dom.label_map == lidx)).mean())
                    for lidx, lbl in enumerate(dom.semantic_labels)
                },
            },
            "sky": {
                k: (float(v) if isinstance(v, np.floating) else v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in sky_info.items()
            },
            "albedo": {
                "cache_key": alb_meta["cache_key"],
                "albedo_native_pixel_hash": alb_meta["albedo_native_pixel_hash"],
                "runtime_seconds": alb_meta["runtime_seconds"],
                "peak_allocated_bytes": alb_meta["peak_allocated_bytes"],
                "component_count": r62_info["component_count"],
                "valid_fraction_of_M": r62_info["valid_fraction_of_M"],
                "d_abs_mean_on_M": float(np.abs(d_map[dom.M]).mean()) if dom.M.any() else 0.0,
                "d_max_abs": float(np.abs(d_map).max()),
            },
            "r64_evidence": {
                "D_F": r64_info["D_F"],
                "streetclip_eval_count": r64_info["streetclip_eval_count"],
                "streetclip_runtime_seconds": sc_time,
                "streetclip_peak_allocated_bytes": sc_vram,
                "branch_summary": r64_info["branch_summary"],
                "records": r64_info["records"],
            },
            "uniform_counterfactual": {
                "g_uniform_light": uni_info["g_uniform_light"],
                "g_uniform_color": uni_info["g_uniform_color"],
                "light_noop": uni_info["light_noop"],
                "color_noop": uni_info["color_noop"],
                "realized_rgb_mae_r64": r64_mae,
                "realized_rgb_mae_uniform": uni_mae,
                "realized_rgb_mae_diff": float(uni_mae - r64_mae),
                "realized_logy_abs_r64": r64_logy,
                "realized_logy_abs_uniform": uni_logy,
                "realized_logy_abs_diff": float(uni_logy - r64_logy),
            },
            "variants": variants_out,
            "slot_runtime_seconds": slot_time,
        }
        atomic_write(summary_path, [canonical_bytes(slot_record) + b"\n"])
        slot_results.append(slot_record)
        v0 = variants_out["R6.0"]
        v3 = variants_out["R6.3"]
        v4 = variants_out["R6.4"]
        print(
            f"[RUN] {sid} ({cond}) M={dom.M.mean()*100:.1f}% P={dom.P.mean()*100:.1f}% "
            f"b={float(b_sky):+.3f} |c|={float(np.linalg.norm(c_sky)):.3f} "
            f"DINO: R6.0={v0['dino_cosine']:.4f} R6.3={v3['dino_cosine']:.4f} R6.4={v4['dino_cosine']:.4f} "
            f"SC_evals={r64_info['streetclip_eval_count']} ({slot_time:.1f}s)"
        )

    print(f"DONE {len(slot_results)} slots")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GeoCERA Round 6 (A/C) runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_proto = sub.add_parser("protocol")
    p_proto.add_argument("--repo-root", required=True)
    p_proto.add_argument("--r6-config", required=True)
    p_proto.add_argument("--config", required=True)
    p_proto.add_argument("--r42-config", required=True)
    p_proto.add_argument("--sample", required=True)
    p_proto.add_argument("--parity-csv", required=True)
    p_proto.add_argument("--model-lock", required=True)
    p_proto.add_argument("--shared-sha256", required=True)
    p_proto.add_argument("--out", required=True)
    p_proto.set_defaults(func=cmd_protocol)

    for name in ("albedo", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--r6-config", type=Path, required=True)
        sp.add_argument("--config", type=Path, required=True)
        sp.add_argument("--stage0", type=Path, required=True)
        sp.add_argument("--dataset", type=Path, required=True)
        sp.add_argument("--shared-manifest", type=Path, required=True)
        sp.add_argument("--shared-sha256", required=True)
        sp.add_argument("--model-lock", type=Path, required=True)
        sp.add_argument("--sample", type=Path, required=True)
        sp.add_argument("--out", type=Path, required=True)
        sp.add_argument("--slots", default="")
        if name == "albedo":
            sp.add_argument("--dr-repo", type=Path, required=True)
            sp.add_argument("--dr-checkpoint", type=Path, required=True)
            sp.add_argument("--svd-aux", type=Path, required=True)
            sp.add_argument("--extra-pythonpath", default=None)
            sp.add_argument("--verify-fixture", action="store_true")
            sp.set_defaults(func=cmd_albedo)
        else:
            sp.add_argument("--parity-csv", type=Path, required=True)
            sp.add_argument("--r42-roots", required=True)
            sp.add_argument("--model-index", type=Path, required=True)
            sp.add_argument("--metric-model-index", type=Path, required=True)
            sp.add_argument("--torch-index", type=Path, required=True)
            sp.add_argument("--force", action="store_true")
            sp.set_defaults(func=cmd_run)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
