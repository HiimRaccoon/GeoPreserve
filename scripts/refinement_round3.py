"""Run experimental Phase 5 Round 3 cumulative ablations (R3.0, R3.1, R3.2, R3.3) on the 40 locked B3 slots."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import json
import time

import numpy as np

from geocera.artifacts import (
    atomic_write, canonical_bytes, commit_artifact, digest, file_checksum, marker_path, open_artifact, read_records,
)
from geocera.evidence.regions import SKY
from geocera.experimental.round3 import (
    S_MAX_BY_LABEL, build_strength_map, light_aware_composite, prepare_differential_inputs,
    propose_differential, smooth_strength_map,
)
from geocera.generation.color import reference
from geocera.generation.composite import composite
from geocera.generation.policy import INPAINT, KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.records import ArtifactMeta
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata

from qualitative_b3 import grid_energy, road_stats
from refinement_b3 import CODES, SHA, _load_saved_proposal, load_g0, variant_config

R3_VARIANTS = ("R3.0", "R3.1", "R3.2", "R3.3")


def r3_diffusion_config(scientific, condition):
    """R3.0/R3.1/R3.2/R3.3 base diffusion config: A uses G6 (G1 prompt + 0.80), B/C/D use G1 (G1 prompt)."""
    base_name = "G6" if condition == "A" else "G1"
    return variant_config(scientific, base_name, condition), base_name


def _score_and_write(root, variant, row, key, rgb, reference_rgb, proposal_rgb, decoded, caps, owners,
                     regions, masks, ui, data, g0_dir, g0_metrics, models, cfg, hashes, worker,
                     runtime_s, peak_bytes, observed, extra_fields):
    shape = rgb.shape[:2]
    photos = {
        "original": rgb,
        "T": reference_rgb,
        "proposal": proposal_rgb,
        "B3": decoded,
        "G0": read_png(g0_dir / "synthetic.png", shape),
    }
    features = {name: models.lpips_input(image) for name, image in photos.items()}
    scores = {
        label: models.distance(features[left], features["B3"])
        for label, left in (
            ("lpips_original_B3", "original"),
            ("lpips_T_B3", "T"),
            ("lpips_proposal_B3", "proposal"),
            ("lpips_G0_B3", "G0"),
        )
    }
    source_id = row["source_id"]
    _, _, arrays = blob_for(data.shared_root, data.stages["embed-train"][source_id])
    cosine = float(np.clip(unit_vectors(arrays["cls"])
                           @ unit_vectors(models.dino([photos["B3"]])[0]), -1, 1))
    _, meta, packed = blob_for(data.shared_root, data.stages["segment"][source_id])
    objects, _ = decode_masks(meta, packed)
    labels = [item["semantic_label"] for item in meta["regions"]]
    sky = objects[[i for i, label in enumerate(labels) if label in SKY]].any(axis=0)
    road = objects[[i for i, label in enumerate(labels) if label == "road"]].any(axis=0) & ~ui
    variant_depth, _ = models.depth(photos["B3"])
    depth_value, na = depth_consistency(data.depth(source_id), variant_depth, ~sky,
                                        cfg["metrics"]["depth_percentiles"])
    error = int(np.abs(decoded[caps == KEEP].astype(np.int16)
                       - reference_rgb[caps == KEEP]).max(initial=0))
    if error:
        raise ValueError(f"Keep bytes changed on {variant} {key}: {error}")

    out_path = root / "run" / "B3" / key / "synthetic.png"
    out_sha = file_checksum(out_path)
    out_pix = pixel_hash(decoded)
    caps_sha = file_checksum(root / "run" / "B3" / key / "permissions.png")

    record = {
        **{k: row[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group", "gain",
                               "executed_condition", "noise_seed", "depth_sha256", "source_hash")},
        "width": shape[1], "height": shape[0],
        "mask_sha256": caps_sha, "output_sha256": out_sha, "output_pixel_hash": out_pix,
        "observed": observed, "runtime_seconds": runtime_s, "peak_allocated_bytes": peak_bytes,
        **scores, "variant": variant, "dino_cosine": cosine, "depth_consistency": depth_value,
        "depth_na_reason": na, "keep_pixel_error": error, **hashes,
        "job_id": worker["job_id"], "T_pixel_hash": pixel_hash(reference_rgb),
        "G0_pixel_hash": g0_metrics["output_pixel_hash"],
        "grid": grid_energy(photos, caps, owners, regions, masks, cfg["evidence"]["grid"]),
        "road": road_stats({k: v for k, v in photos.items() if k != "G0"}, caps, road),
        **extra_fields,
    }
    atomic_write(root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
    return record


def _save_run_outputs(target, output, proposal_f32, caps, reference_rgb, rgb, ui, strength_map=None):
    shape = rgb.shape[:2]
    out_sha = atomic_write(target / "synthetic.png", [png_bytes(output)])
    decoded = read_png(target / "synthetic.png", shape)
    error = int(np.abs(decoded[caps == KEEP].astype(np.int16)
                       - reference_rgb[caps == KEEP]).max(initial=0))
    if error or not np.array_equal(decoded[ui], rgb[ui]):
        raise ValueError(f"Keep or UI bytes changed: error={error}")
    prop_u8 = np.rint(np.clip(proposal_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    atomic_write(target / "proposal.png", [png_bytes(prop_u8)])
    caps_sha = atomic_write(target / "permissions.png", [png_bytes(np.repeat(caps[..., None], 3, axis=2))])
    if strength_map is not None:
        buf = BytesIO()
        np.save(buf, strength_map.astype(np.float32))
        atomic_write(target / "strength.npy", [buf.getvalue()])
    return decoded, prop_u8, out_sha, caps_sha


def _summarize_strength(strength_map, caps, regions, masks, condition):
    repaint = caps == INPAINT
    by_label = {}
    for label in ("sky", "cloud", "road", "sidewalk"):
        lmask = np.zeros(caps.shape, dtype=bool)
        for row, mask in zip(regions, masks, strict=True):
            if row["permissions"][condition]["B3"] == "inpaint" and row["semantic_label"] == label:
                lmask |= repaint & mask
        if lmask.any():
            vals = strength_map[lmask]
            by_label[label] = {
                "pixels": int(lmask.sum()),
                "mean": float(vals.mean()),
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    r_vals = strength_map[repaint]
    return {
        "inpaint_pixels": int(repaint.sum()),
        "inpaint_mean": float(r_vals.mean()) if r_vals.size else 0.0,
        "inpaint_max": float(r_vals.max()) if r_vals.size else 0.0,
        "non_inpaint_max": float(strength_map[~repaint].max()) if (~repaint).any() else 0.0,
        "by_label": by_label,
    }


def run_r30(args):
    """R3.0 Baseline: A uses saved G6 proposals, B/C/D use saved G1 proposals, all with G7 feather 24px."""
    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    roots = {"G0": args.baseline, "G1": args.round1 / "G1", "G6": args.round2 / "G6"}
    out_root = args.out / "R3.0"
    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": "R3.0", "base_variant": base_name, "diffusion": cfg["diffusion"], "grid_feather_radius": 24,
        })),
    }
    args.model_index = args.metric_index
    models = Models(args)

    for row in rows:
        key = row["sample_id"]
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        base_metrics = json.loads((roots[base_name] / "metrics" / f"{key}.json").read_text())
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        caps = permissions(regions, masks, protected, "B3", args.condition)
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        reference_rgb = reference(rgb, row["gain"], ui)

        proposal, observed, p_key, p_sha = _load_saved_proposal(
            base_name, cfg, data, row, reference_rgb, caps != KEEP, roots)
        repro = composite(reference_rgb, proposal, caps, owners, cfg)
        if pixel_hash(repro) != base_metrics["output_pixel_hash"]:
            raise ValueError(f"Saved {base_name} proposal does not reproduce baseline for {key}")

        t0 = time.perf_counter()
        output = composite(reference_rgb, proposal, caps, owners, cfg,
                           regions=regions, masks=masks, grid_feather_radius=24)
        runtime_s = time.perf_counter() - t0

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(target, output, proposal, caps, reference_rgb, rgb, ui)
        _score_and_write(
            out_root, "R3.0", row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, models, cfg, hashes, worker,
            runtime_s, 0, observed,
            {"base_variant": base_name, "proposal_key": p_key, "proposal_sha256": p_sha,
             "grid_feather_radius": 24, "reused_proposal": True},
        )
        print(f"R3.0 {key} (reused {base_name} + G7-24px) done", flush=True)


def run_r31_or_r32(args, variant):
    """Run R3.1 (Adaptive Strength + Differential Diffusion) or R3.2 (+ Spatial Smoothing)."""
    import torch
    from geocera.models.diffusion import load_inpainting
    from geocera.models.shared_runtime import LockedModels

    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    out_root = args.out / variant
    proposals_dir = args.out / "diff_proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": variant, "base_variant": base_name, "diffusion": cfg["diffusion"],
            "s_max": S_MAX_BY_LABEL, "gamma": 1.0, "light_boundary": cfg["evidence"]["light_boundary"],
            "spatial_smoothing": variant == "R3.2", "grid_feather_radius": 24,
        })),
    }

    assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = None
    generated = []

    for row in rows:
        key = row["sample_id"]
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        raw_depth = data.depth(row["source_id"])
        caps = permissions(regions, masks, protected, "B3", args.condition)
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        reference_rgb = reference(rgb, row["gain"], ui)

        s_raw, reg_stats = build_strength_map(
            caps, regions, masks, args.condition,
            light_boundary=cfg["evidence"]["light_boundary"], gamma=1.0)
        if variant == "R3.2":
            s_map = smooth_strength_map(s_raw, caps, regions, masks, args.condition)
            smoothed_changed = not np.array_equal(s_map, s_raw)
        else:
            s_map = s_raw
            smoothed_changed = False

        s_hash = digest(s_map.astype(np.float32).tobytes())
        p_key = digest(canonical_bytes([
            "round3-diff-v1", cfg["diffusion"], data.model_hash, row["depth_sha256"],
            row["noise_seed"], args.condition, row["gain"], pixel_hash(reference_rgb), s_hash,
        ]))
        p_file = proposals_dir / f"{p_key}.npz"
        p_marker = p_file.with_suffix(".jsonl")

        peak_bytes = 0
        t0 = time.perf_counter()
        if marker_path(p_marker).exists():
            item, = read_records(open_artifact(p_marker, "proposal"))
            if item["key"] != p_key or item["sha256"] != file_checksum(p_file):
                raise ValueError(f"Round-3 proposal cache mismatch: {variant} {key}")
            with np.load(p_file, allow_pickle=False) as cached:
                proposal = cached["image"].copy()
            observed = item["observed"]
            p_sha = item["sha256"]
            reused_proposal = True
        else:
            if pipe is None:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                pipe = load_inpainting(assets.assets.paths, cfg["diffusion"]["scheduler"])
            torch.cuda.reset_peak_memory_stats()
            normalized, _, _ = normalize_depth(raw_depth, cfg["metrics"]["depth_percentiles"])
            inputs, padded_s = prepare_differential_inputs(
                reference_rgb, s_map, np.repeat(normalized[..., None], 3, axis=2))
            proposal, observed = propose_differential(
                pipe, inputs, padded_s, cfg["diffusion"], cfg["diffusion"]["conditions"][args.condition],
                row["noise_seed"])
            torch.cuda.synchronize()
            peak_bytes = int(torch.cuda.max_memory_allocated())
            proposal = proposal[:rgb.shape[0], :rgb.shape[1]].astype(np.float32)
            buf = BytesIO()
            np.savez_compressed(buf, image=proposal)
            p_sha = atomic_write(p_file, [buf.getvalue()])
            commit_artifact(p_marker, [{"key": p_key, "sha256": p_sha, "observed": observed}],
                            ArtifactMeta("proposal", p_key, p_key, {}))
            reused_proposal = False

        output = composite(reference_rgb, proposal, caps, owners, cfg,
                           regions=regions, masks=masks, grid_feather_radius=24)
        runtime_s = time.perf_counter() - t0

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(
            target, output, proposal, caps, reference_rgb, rgb, ui, strength_map=s_map)
        s_summary = _summarize_strength(s_map, caps, regions, masks, args.condition)
        generated.append((row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
                          regions, masks, ui, runtime_s, peak_bytes, observed,
                          {"base_variant": base_name, "proposal_key": p_key, "proposal_sha256": p_sha,
                           "strength_hash": s_hash, "strength_summary": s_summary,
                           "region_strengths": reg_stats, "smoothed_changed": smoothed_changed,
                           "grid_feather_radius": 24, "reused_proposal": reused_proposal}))
        print(f"{variant} {key} generated (reused={reused_proposal}, steps={observed.get('active_steps')}, "
              f"s_max={s_summary['inpaint_max']:.3f}, smoothed={smoothed_changed})", flush=True)

    if pipe is not None:
        del pipe
        torch.cuda.empty_cache()

    args.model_index = args.metric_index
    models = Models(args)
    for (row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
         regions, masks, ui, runtime_s, peak_bytes, observed, extra) in generated:
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        _score_and_write(
            out_root, variant, row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, models, cfg, hashes, worker,
            runtime_s, peak_bytes, observed, extra,
        )
        print(f"{variant} {key} scored", flush=True)


def run_r33(args):
    """R3.3 Light-aware Compositing: inherits R3.2 proposals, applies 24px R-K (to T) and R-L (to ratio_L * T)."""
    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    r32_root = args.out / "R3.2"
    proposals_dir = args.out / "diff_proposals"
    out_root = args.out / "R3.3"
    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": "R3.3", "inherits": "R3.2", "light_aware_compositing": True, "grid_feather_radius": 24,
        })),
    }
    args.model_index = args.metric_index
    models = Models(args)

    for row in rows:
        key = row["sample_id"]
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        r32_metrics = json.loads((r32_root / "metrics" / f"{key}.json").read_text())
        p_key = r32_metrics["proposal_key"]
        p_file = proposals_dir / f"{p_key}.npz"
        p_marker = p_file.with_suffix(".jsonl")
        item, = read_records(open_artifact(p_marker, "proposal"))
        if item["key"] != p_key or item["sha256"] != file_checksum(p_file):
            raise ValueError(f"R3.2 proposal checksum mismatch for R3.3 {key}")
        with np.load(p_file, allow_pickle=False) as cached:
            proposal = cached["image"].copy()

        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        caps = permissions(regions, masks, protected, "B3", args.condition)
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        reference_rgb = reference(rgb, row["gain"], ui)

        # Verify loaded R3.2 proposal reproduces R3.2 exact output
        repro = composite(reference_rgb, proposal, caps, owners, cfg,
                          regions=regions, masks=masks, grid_feather_radius=24)
        if pixel_hash(repro) != r32_metrics["output_pixel_hash"]:
            raise ValueError(f"Loaded proposal does not reproduce R3.2 for {key}")

        t0 = time.perf_counter()
        output = light_aware_composite(reference_rgb, proposal, caps, owners, cfg,
                                       regions=regions, masks=masks, grid_feather_radius=24)
        runtime_s = time.perf_counter() - t0

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(target, output, proposal, caps, reference_rgb, rgb, ui)
        changed_vs_r32 = pixel_hash(decoded) != r32_metrics["output_pixel_hash"]
        _score_and_write(
            out_root, "R3.3", row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, models, cfg, hashes, worker,
            runtime_s, 0, item["observed"],
            {"base_variant": base_name, "inherits": "R3.2", "proposal_key": p_key,
             "proposal_sha256": item["sha256"], "grid_feather_radius": 24,
             "changed_vs_r32": changed_vs_r32, "reused_proposal": True},
        )
        print(f"R3.3 {key} light-aware recomposited+scored (changed_vs_r32={changed_vs_r32})", flush=True)


def run_r33_on_r30(args):
    """Auxiliary zero-diffusion check: R3.3 light-aware compositing applied to R3.0 proposals (non-unit L ratios)."""
    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    roots = {"G0": args.baseline, "G1": args.round1 / "G1", "G6": args.round2 / "G6"}
    out_root = args.out / "R3.3_R30"
    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": "R3.3_R30", "inherits": "R3.0", "light_aware_compositing": True, "grid_feather_radius": 24,
        })),
    }
    args.model_index = args.metric_index
    models = Models(args)

    for row in rows:
        key = row["sample_id"]
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        caps = permissions(regions, masks, protected, "B3", args.condition)
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        reference_rgb = reference(rgb, row["gain"], ui)

        proposal, observed, p_key, p_sha = _load_saved_proposal(
            base_name, cfg, data, row, reference_rgb, caps != KEEP, roots)
        t0 = time.perf_counter()
        output = light_aware_composite(reference_rgb, proposal, caps, owners, cfg,
                                       regions=regions, masks=masks, grid_feather_radius=24)
        runtime_s = time.perf_counter() - t0
        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(target, output, proposal, caps, reference_rgb, rgb, ui)
        _score_and_write(
            out_root, "R3.3_R30", row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, models, cfg, hashes, worker,
            runtime_s, 0, observed,
            {"base_variant": base_name, "inherits": "R3.0", "proposal_key": p_key,
             "proposal_sha256": p_sha, "grid_feather_radius": 24, "reused_proposal": True},
        )
        print(f"R3.3_R30 {key} done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*R3_VARIANTS, "R3.3_R30"))
    for name in ("config", "model-lock", "out", "stage0", "dataset", "shared-manifest",
                 "sample", "baseline", "round1", "round2", "metric-index", "torch-index"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--model-index", type=Path)
    parser.add_argument("--shared-sha256")
    parser.add_argument("--condition", choices=list(CODES), required=True)
    args = parser.parse_args()
    if args.variant == "R3.0":
        run_r30(args)
    elif args.variant in {"R3.1", "R3.2"}:
        run_r31_or_r32(args, args.variant)
    elif args.variant == "R3.3":
        run_r33(args)
    else:
        run_r33_on_r30(args)


if __name__ == "__main__":
    main()
