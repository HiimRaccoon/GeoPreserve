"""Run experimental Phase 5 Round 4 ablations (R4.0, R4.1, R4.2, R4.3) on the 40 locked B3 slots."""

import argparse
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
    light_aware_composite, prepare_differential_inputs, propose_differential,
)
from geocera.experimental.round4 import (
    R4_SPECS, R4_VARIANTS, active_steps_summary, build_smoothed_strength_map_r4,
)
from geocera.generation.color import reference
from geocera.generation.policy import KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.records import ArtifactMeta
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata

from qualitative_b3 import grid_energy, road_stats
from refinement_b3 import CODES, load_g0
from refinement_round3 import _save_run_outputs, _summarize_strength, r3_diffusion_config


def _find_cached_proposal(p_key, search_dirs):
    """Look up a verified float32 differential proposal (.npz) across read-only Round 3 & Round 4 caches."""
    for pdir in search_dirs:
        p_file = pdir / f"{p_key}.npz"
        p_marker = p_file.with_suffix(".jsonl")
        if marker_path(p_marker).exists():
            item, = read_records(open_artifact(p_marker, "proposal"))
            if item["key"] != p_key or item["sha256"] != file_checksum(p_file):
                raise ValueError(f"Proposal cache checksum mismatch for {p_key} in {pdir}")
            with np.load(p_file, allow_pickle=False) as cached:
                proposal = cached["image"].copy()
            return proposal, item["observed"], item["sha256"], str(pdir)
    return None


def _score_and_write_r4(root, variant, row, key, rgb, reference_rgb, proposal_rgb, decoded, caps, owners,
                        regions, masks, ui, data, g0_dir, g0_metrics, r33_dir, r33_metrics, models, cfg,
                        hashes, worker, runtime_s, peak_bytes, observed, extra_fields):
    shape = rgb.shape[:2]
    photos = {
        "original": rgb,
        "T": reference_rgb,
        "proposal": proposal_rgb,
        "B3": decoded,
        "G0": read_png(g0_dir / "synthetic.png", shape),
        "R40": read_png(r33_dir / "synthetic.png", shape),
    }
    features = {name: models.lpips_input(image) for name, image in photos.items()}
    scores = {
        label: models.distance(features[left], features["B3"])
        for label, left in (
            ("lpips_original_B3", "original"),
            ("lpips_T_B3", "T"),
            ("lpips_proposal_B3", "proposal"),
            ("lpips_G0_B3", "G0"),
            ("lpips_R40_B3", "R40"),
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
        "R40_pixel_hash": r33_metrics["output_pixel_hash"],
        "grid": grid_energy({k: v for k, v in photos.items() if k not in {"G0", "R40"}},
                            caps, owners, regions, masks, cfg["evidence"]["grid"]),
        "road": road_stats({k: v for k, v in photos.items() if k not in {"G0", "R40"}}, caps, road),
        **extra_fields,
    }
    atomic_write(root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
    return record


def run_r40(args):
    """R4.0 Baseline: strictly verify and reuse R3.3 outputs, strength maps, and metrics (0 GPU diffusion)."""
    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    out_root = args.out / "R4.0"
    r33_root = args.round3 / "R3.3"
    r32_root = args.round3 / "R3.2"
    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": "R4.0", "reuses": "R3.3", "spec": R4_SPECS["R4.0"],
            "diffusion": cfg["diffusion"], "grid_feather_radius": 24, "light_aware_compositing": True,
        })),
    }

    for row in rows:
        key = row["sample_id"]
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        shape = rgb.shape[:2]
        caps = permissions(regions, masks, protected, "B3", args.condition)
        reference_rgb = reference(rgb, row["gain"], ui)

        r33_m = json.loads((r33_root / "metrics" / f"{key}.json").read_text())
        r32_s = np.load(r32_root / "run" / "B3" / key / "strength.npy")
        _, s_map, reg_stats = build_smoothed_strength_map_r4(
            "R4.0", caps, regions, masks, args.condition,
            light_boundary=cfg["evidence"]["light_boundary"])
        if not np.array_equal(s_map, r32_s):
            raise ValueError(f"R4.0 strength map does not match locked R3.2/R3.3 for {key}")

        r33_dir = r33_root / "run" / "B3" / key
        syn_rgb = read_png(r33_dir / "synthetic.png", shape)
        if pixel_hash(syn_rgb) != r33_m["output_pixel_hash"]:
            raise ValueError(f"R3.3 synthetic pixel hash mismatch for {key}")
        prop_rgb = read_png(r33_dir / "proposal.png", shape)

        target = out_root / "run" / "B3" / key
        _save_run_outputs(target, syn_rgb, prop_rgb.astype(np.float32) / 255.0,
                          caps, reference_rgb, rgb, ui, strength_map=s_map)
        s_summary = _summarize_strength(s_map, caps, regions, masks, args.condition)
        steps_info = active_steps_summary(
            s_map, caps, regions, masks, args.condition, total_steps=cfg["diffusion"]["steps"])

        record = {
            **r33_m,
            "variant": "R4.0",
            "lpips_R40_B3": 0.0,
            "R40_pixel_hash": r33_m["output_pixel_hash"],
            "reused_from": "R3.3",
            "reused_proposal": True,
            "reused_full_output": True,
            "runtime_seconds": 0.0,
            "peak_allocated_bytes": 0,
            "strength_hash": digest(s_map.astype(np.float32).tobytes()),
            "strength_summary": s_summary,
            "active_steps_summary": steps_info,
            "region_strengths": reg_stats,
            "job_id": worker["job_id"],
            **hashes,
        }
        atomic_write(out_root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
        print(f"R4.0 {key} verified & reused from R3.3 (steps={steps_info['latent_active_steps']}, "
              f"mean_s={s_summary['inpaint_mean']:.3f})", flush=True)


def run_r4_variant(args, variant):
    """Run R4.1 (Semantic-only), R4.2 (Bounded Adaptive), or R4.3 (Nonlinear Adaptive)."""
    import torch
    from geocera.models.diffusion import load_inpainting
    from geocera.models.shared_runtime import LockedModels

    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cfg, base_name = r3_diffusion_config(data.config.scientific, args.condition)
    out_root = args.out / variant
    r3_proposals_dir = args.round3 / "diff_proposals"
    r4_proposals_dir = args.out / "diff_proposals"
    r4_proposals_dir.mkdir(parents=True, exist_ok=True)
    r33_root = args.round3 / "R3.3"

    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "base_variant": base_name,
        "variant_config": digest(canonical_bytes({
            "variant": variant, "spec": R4_SPECS[variant], "diffusion": cfg["diffusion"],
            "light_boundary": cfg["evidence"]["light_boundary"],
            "spatial_smoothing": True, "grid_feather_radius": 24, "light_aware_compositing": True,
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

        s_raw, s_map, reg_stats = build_smoothed_strength_map_r4(
            variant, caps, regions, masks, args.condition,
            light_boundary=cfg["evidence"]["light_boundary"])
        r32_s = np.load(args.round3 / "R3.2" / "run" / "B3" / key / "strength.npy")
        same_s_as_r40 = bool(np.array_equal(s_map, r32_s))

        s_hash = digest(s_map.astype(np.float32).tobytes())
        p_key = digest(canonical_bytes([
            "round3-diff-v1", cfg["diffusion"], data.model_hash, row["depth_sha256"],
            row["noise_seed"], args.condition, row["gain"], pixel_hash(reference_rgb), s_hash,
        ]))

        peak_bytes = 0
        t0 = time.perf_counter()
        cached = _find_cached_proposal(p_key, (r3_proposals_dir, r4_proposals_dir))
        if cached is not None:
            proposal, observed, p_sha, cache_src = cached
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
            p_file = r4_proposals_dir / f"{p_key}.npz"
            p_marker = p_file.with_suffix(".jsonl")
            buf = BytesIO()
            np.savez_compressed(buf, image=proposal)
            p_sha = atomic_write(p_file, [buf.getvalue()])
            commit_artifact(p_marker, [{"key": p_key, "sha256": p_sha, "observed": observed}],
                            ArtifactMeta("proposal", p_key, p_key, {}))
            reused_proposal = False
            cache_src = "new"

        output = light_aware_composite(
            reference_rgb, proposal, caps, owners, cfg,
            regions=regions, masks=masks, grid_feather_radius=24)
        runtime_s = time.perf_counter() - t0

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(
            target, output, proposal, caps, reference_rgb, rgb, ui, strength_map=s_map)
        s_summary = _summarize_strength(s_map, caps, regions, masks, args.condition)
        steps_info = active_steps_summary(
            s_map, caps, regions, masks, args.condition, total_steps=cfg["diffusion"]["steps"])

        r33_m = json.loads((r33_root / "metrics" / f"{key}.json").read_text())
        if same_s_as_r40 and pixel_hash(decoded) != r33_m["output_pixel_hash"]:
            raise ValueError(f"{variant} {key} has identical S to R4.0 but output pixel hash differs!")

        generated.append((
            row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, runtime_s, peak_bytes, observed,
            {
                "base_variant": base_name,
                "proposal_key": p_key,
                "proposal_sha256": p_sha,
                "strength_hash": s_hash,
                "strength_summary": s_summary,
                "active_steps_summary": steps_info,
                "region_strengths": reg_stats,
                "same_s_as_r40": same_s_as_r40,
                "reused_proposal": reused_proposal,
                "cache_source": cache_src,
                "grid_feather_radius": 24,
                "light_aware_compositing": True,
            },
        ))
        print(f"{variant} {key} done (reused={reused_proposal}, same_S_R40={same_s_as_r40}, "
              f"lat_steps={steps_info['latent_active_steps']}, mean_steps={steps_info['inpaint_mean_steps']:.1f}, "
              f"mean_s={s_summary['inpaint_mean']:.3f})", flush=True)

    if pipe is not None:
        del pipe
        torch.cuda.empty_cache()

    args.model_index = args.metric_index
    models = Models(args)
    for (row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
         regions, masks, ui, runtime_s, peak_bytes, observed, extra) in generated:
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        r33_dir = r33_root / "run" / "B3" / key
        r33_metrics = json.loads((r33_root / "metrics" / f"{key}.json").read_text())
        _score_and_write_r4(
            out_root, variant, row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, r33_dir, r33_metrics, models, cfg,
            hashes, worker, runtime_s, peak_bytes, observed, extra,
        )
        print(f"{variant} {key} scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=R4_VARIANTS)
    for name in ("config", "model-lock", "out", "stage0", "dataset", "shared-manifest",
                 "sample", "baseline", "round3", "metric-index", "torch-index"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--model-index", type=Path)
    parser.add_argument("--shared-sha256")
    parser.add_argument("--condition", choices=list(CODES), required=True)
    args = parser.parse_args()
    if args.variant == "R4.0":
        run_r40(args)
    else:
        run_r4_variant(args, args.variant)


if __name__ == "__main__":
    main()
