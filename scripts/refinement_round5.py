"""Run experimental Phase 5 Round 5 (R5.0-R5.4 + optional R5.5) and Light-only Diagnostics on the 20 locked B/D slots."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np

from geocera.artifacts import (
    atomic_write,
    canonical_bytes,
    commit_artifact,
    digest,
    file_checksum,
    marker_path,
    open_artifact,
    read_records,
)
from geocera.evidence.regions import SKY
from geocera.experimental.round3 import (
    light_aware_composite,
    prepare_differential_inputs,
    propose_differential,
)
from geocera.experimental.round4 import active_steps_summary
from geocera.experimental.round5 import (
    R5_ALL_VARIANTS,
    R5_CONDITIONS,
    build_smoothed_strength_map_r5,
    counterfactual_composite_h1,
    diagnose_light_only,
    make_r5_spec,
    r5_diffusion_config,
    r5_proposal_key,
    road_strength_diagnostics,
)
from geocera.generation.color import linear, reference, rgb_bytes
from geocera.generation.composite import feather
from geocera.generation.policy import INPAINT, KEEP, LIGHT, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.records import ArtifactMeta
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata

from qualitative_b3 import grid_energy, road_stats
from refinement_b3 import load_g0
from refinement_round3 import _save_run_outputs, _summarize_strength
from refinement_round4 import _find_cached_proposal


def _g0_counterfactual_h1(base, proposal, caps, config):
    """Counterfactual G0 composite (standard 3px feather, no 24px bridge) with h_i = 1.0 across all L."""
    original = linear(base / np.float32(255))
    proposed = linear(proposal)
    result = original.copy()
    seg = config["segmentation"]
    radius = max(seg["t1_radius_min"], round(seg["t1_radius_factor"] * min(caps.shape)))
    repaint = caps == INPAINT
    keep = caps == KEEP
    result[repaint] = original[repaint] + feather(repaint, radius)[repaint] * (proposed[repaint] - original[repaint])
    output = rgb_bytes(result)
    output[keep] = base[keep]
    return output


def _vae_reconstruct_only(pipe, base_rgb, seed):
    """Encode & decode reference_rgb through FP32 SD1.5 VAE with 0 denoising steps (isolates VAE drift)."""
    import torch

    h, w = base_rgb.shape[:2]
    pad = ((0, -h % 8), (0, -w % 8), (0, 0))
    padded = np.pad(base_rgb, pad, mode="reflect")
    gen = torch.Generator("cuda").manual_seed(seed)
    with torch.inference_mode():
        pixels = torch.from_numpy(np.ascontiguousarray(padded)).to("cuda", dtype=torch.float32)
        pixels = pixels.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
        z0 = pipe.vae.encode(pixels).latent_dist.sample(gen)
        decoded = pipe.vae.decode(z0.float(), return_dict=False)[0]
        out = (decoded[0].permute(1, 2, 0) / 2.0 + 0.5).clamp(0, 1).cpu().numpy()
    return out[:h, :w].astype(np.float32)


def _load_road_union_mask(data, source_id, ui):
    _, meta, packed = blob_for(data.shared_root, data.stages["segment"][source_id])
    objects, _ = decode_masks(meta, packed)
    labels = [item["semantic_label"] for item in meta["regions"]]
    road_indices = [i for i, label in enumerate(labels) if label == "road"]
    if not road_indices:
        return np.zeros(ui.shape, dtype=bool)
    return objects[road_indices].any(axis=0) & ~ui


def _save_r5_extras(target_dir, cf_rgb, h_raw, h_clip):
    atomic_write(target_dir / "counterfactual_h1.png", [png_bytes(cf_rgb)])
    for name, arr in (("h_raw.npy", h_raw), ("h_clip.npy", h_clip)):
        buf = BytesIO()
        np.save(buf, arr.astype(np.float32))
        atomic_write(target_dir / name, [buf.getvalue()])


def _score_and_write_r5(out_root, variant, spec, row, key, rgb, reference_rgb, proposal_u8, decoded,
                        caps, owners, regions, masks, ui, data, g0_dir, g0_metrics, r42_dir, r42_metrics,
                        models, cfg, hashes, worker, runtime_s, peak_bytes, observed, extra_fields):
    shape = rgb.shape[:2]
    photos = {
        "original": rgb,
        "T": reference_rgb,
        "proposal": proposal_u8,
        "B3": decoded,
        "G0": read_png(g0_dir / "synthetic.png", shape),
        "R50": read_png(r42_dir / "synthetic.png", shape),
    }
    features = {name: models.lpips_input(image) for name, image in photos.items()}
    scores = {
        label: models.distance(features[left], features["B3"])
        for label, left in (
            ("lpips_original_B3", "original"),
            ("lpips_T_B3", "T"),
            ("lpips_proposal_B3", "proposal"),
            ("lpips_G0_B3", "G0"),
            ("lpips_R50_B3", "R50"),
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
    road = _load_road_union_mask(data, source_id, ui)
    variant_depth, _ = models.depth(photos["B3"])
    depth_value, na = depth_consistency(data.depth(source_id), variant_depth, ~sky,
                                        cfg["metrics"]["depth_percentiles"])
    error = int(np.abs(decoded[caps == KEEP].astype(np.int16)
                       - reference_rgb[caps == KEEP]).max(initial=0))
    if error:
        raise ValueError(f"Keep bytes changed on {variant} {key}: {error}")
    if not np.array_equal(decoded[ui], rgb[ui]):
        raise ValueError(f"UI bytes changed on {variant} {key}")

    out_path = out_root / "run" / "B3" / key / "synthetic.png"
    out_sha = file_checksum(out_path)
    out_pix = pixel_hash(decoded)
    caps_sha = file_checksum(out_root / "run" / "B3" / key / "permissions.png")
    cond = row["executed_condition"]

    record = {
        **{k: row[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group", "gain",
                               "executed_condition", "noise_seed", "depth_sha256", "source_hash")},
        "width": shape[1], "height": shape[0],
        "mask_sha256": caps_sha, "output_sha256": out_sha, "output_pixel_hash": out_pix,
        "observed": observed, "runtime_seconds": runtime_s, "peak_allocated_bytes": peak_bytes,
        **scores, "variant": variant,
        "road_max": float(spec["road_max"][cond]),
        "cfg": float(spec["cfg"][cond]),
        "depth_scale": float(cfg["diffusion"]["conditions"][cond]["depth_scale"]),
        "dino_cosine": cosine, "depth_consistency": depth_value,
        "depth_na_reason": na, "keep_pixel_error": error, **hashes,
        "job_id": worker["job_id"], "T_pixel_hash": pixel_hash(reference_rgb),
        "G0_pixel_hash": g0_metrics["output_pixel_hash"],
        "R50_pixel_hash": r42_metrics["output_pixel_hash"],
        "grid": grid_energy({k: v for k, v in photos.items() if k not in {"G0", "R50"}},
                            caps, owners, regions, masks, cfg["evidence"]["grid"]),
        "road": road_stats({k: v for k, v in photos.items() if k not in {"G0", "R50"}}, caps, road),
        **extra_fields,
    }
    atomic_write(out_root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
    return record


def run_r50_and_baseline_diagnostics(args):
    """R5.0 (verified R4.2 reuse, 0 diffusion) + G0 Light-only diagnostics + optional VAE-only reference."""
    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cond = args.condition
    spec = make_r5_spec("R5.0")
    cfg = r5_diffusion_config(data.config.scientific, cond, cfg_value=spec["cfg"][cond])

    out_root = args.out / "R5.0"
    g0_diag_root = args.out / "G0_light_only"
    vae_diag_root = args.out / "VAE_only"
    r42_root = args.round4 / "R4.2"
    r3_proposals = args.round3 / "diff_proposals"
    r4_proposals = args.round4 / "diff_proposals"

    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "variant_config": digest(canonical_bytes({
            "variant": "R5.0", "reuses": "R4.2", "spec": spec, "diffusion": cfg["diffusion"],
            "grid_feather_radius": 24, "light_aware_compositing": True,
        })),
    }

    pipe = None
    if args.vae_ref:
        import torch
        from geocera.models.diffusion import load_inpainting
        from geocera.models.shared_runtime import LockedModels

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
        pipe = load_inpainting(assets.assets.paths, cfg["diffusion"]["scheduler"])

    for row in rows:
        key = row["sample_id"]
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        shape = rgb.shape[:2]
        caps = permissions(regions, masks, protected, "B3", cond)
        owners = light_owners(regions, masks, caps, "B3", cond)
        reference_rgb = reference(rgb, row["gain"], ui)
        road_union = _load_road_union_mask(data, row["source_id"], ui)

        # 1. Verify bit-exact parity of R5.0 strength map & proposal cache against locked R4.2
        r42_m = json.loads((r42_root / "metrics" / f"{key}.json").read_text())
        r42_s = np.load(r42_root / "run" / "B3" / key / "strength.npy")
        s_raw, s_map, reg_stats = build_smoothed_strength_map_r5(
            caps, regions, masks, cond, road_max=spec["road_max"][cond],
            light_boundary=cfg["evidence"]["light_boundary"])
        if not np.array_equal(s_map, r42_s):
            raise ValueError(f"R5.0 strength map does not match locked R4.2 for {key}")

        s_hash = digest(s_map.astype(np.float32).tobytes())
        p_key = r5_proposal_key(
            cfg["diffusion"], data.model_hash, row["depth_sha256"],
            row["noise_seed"], cond, row["gain"], pixel_hash(reference_rgb), s_hash,
        )
        if p_key != r42_m["proposal_key"]:
            raise ValueError(f"R5.0 proposal_key mismatch vs R4.2 on {key}: {p_key} != {r42_m['proposal_key']}")

        cached = _find_cached_proposal(p_key, (r4_proposals, r3_proposals))
        if cached is None:
            raise FileNotFoundError(f"Missing cached R4.2 proposal {p_key} for {key}")
        proposal, observed, p_sha, cache_src = cached

        # Re-composite from cached float32 proposal and verify bit-exact match with R4.2 synthetic.png
        recomp = light_aware_composite(
            reference_rgb, proposal, caps, owners, cfg,
            regions=regions, masks=masks, grid_feather_radius=24)
        r42_syn = read_png(r42_root / "run" / "B3" / key / "synthetic.png", shape)
        if not np.array_equal(recomp, r42_syn) or pixel_hash(recomp) != r42_m["output_pixel_hash"]:
            raise ValueError(f"R5.0 bit-exact composite parity mismatch vs R4.2 on {key}")

        # Counterfactual h_i = 1.0 (0 diffusion!)
        cf_r50 = counterfactual_composite_h1(
            reference_rgb, proposal, caps, owners, cfg,
            regions=regions, masks=masks, grid_feather_radius=24)

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(
            target, recomp, proposal, caps, reference_rgb, rgb, ui, strength_map=s_map)
        lo_r50, lo_r50_regs, h_raw_r50, h_clip_r50, _ = diagnose_light_only(
            rgb, reference_rgb, proposal, decoded, caps, owners, regions, masks, ui, cfg,
            counterfactual_rgb=cf_r50, use_rl_bridge=True)
        _save_r5_extras(target, cf_r50, h_raw_r50, h_clip_r50)

        s_summary = _summarize_strength(s_map, caps, regions, masks, cond)
        steps_info = active_steps_summary(s_map, caps, regions, masks, cond, total_steps=cfg["diffusion"]["steps"])
        road_diag = road_strength_diagnostics(
            s_raw, s_map, s_map, caps, regions, masks, cond, road_union, total_steps=cfg["diffusion"]["steps"])

        record = {
            **r42_m,
            "variant": "R5.0",
            "road_max": float(spec["road_max"][cond]),
            "cfg": float(spec["cfg"][cond]),
            "depth_scale": float(cfg["diffusion"]["conditions"][cond]["depth_scale"]),
            "lpips_R50_B3": 0.0,
            "R50_pixel_hash": r42_m["output_pixel_hash"],
            "reused_from": "R4.2",
            "reused_proposal": True,
            "reused_full_output": True,
            "cache_source": cache_src,
            "runtime_seconds": 0.0,
            "peak_allocated_bytes": 0,
            "strength_hash": s_hash,
            "strength_summary": s_summary,
            "active_steps_summary": steps_info,
            "road_strength_diagnostics": road_diag,
            "region_strengths": reg_stats,
            "job_id": worker["job_id"],
            **hashes,
        }
        atomic_write(out_root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
        atomic_write(out_root / "light_only" / f"{key}.json", [canonical_bytes({
            "sample_id": key, "condition": cond, "variant": "R5.0",
            "summary": lo_r50, "regions": lo_r50_regs,
        }) + b"\n"])

        # 2. G0 Light-only diagnostics (from locked G0 proposal.png & synthetic.png, standard 3px compositing)
        g0_dir = args.baseline / "run" / "B3" / key
        g0_syn = read_png(g0_dir / "synthetic.png", shape)
        g0_prop_f32 = read_png(g0_dir / "proposal.png", shape).astype(np.float32) / 255.0
        cf_g0 = _g0_counterfactual_h1(reference_rgb, g0_prop_f32, caps, cfg)
        lo_g0, lo_g0_regs, h_raw_g0, h_clip_g0, _ = diagnose_light_only(
            rgb, reference_rgb, g0_prop_f32, g0_syn, caps, owners, regions, masks, ui, cfg,
            counterfactual_rgb=cf_g0, use_rl_bridge=False)
        g0_target = g0_diag_root / "run" / "B3" / key
        _save_r5_extras(g0_target, cf_g0, h_raw_g0, h_clip_g0)
        atomic_write(g0_diag_root / "light_only" / f"{key}.json", [canonical_bytes({
            "sample_id": key, "condition": cond, "variant": "G0",
            "summary": lo_g0, "regions": lo_g0_regs,
        }) + b"\n"])

        # 3. Optional VAE-only reconstruction reference (0 U-Net steps, separates VAE drift from diffusion)
        vae_msg = ""
        if pipe is not None:
            vae_prop = _vae_reconstruct_only(pipe, reference_rgb, row["noise_seed"])
            vae_comp = light_aware_composite(
                reference_rgb, vae_prop, caps, owners, cfg,
                regions=regions, masks=masks, grid_feather_radius=24)
            vae_cf = counterfactual_composite_h1(
                reference_rgb, vae_prop, caps, owners, cfg,
                regions=regions, masks=masks, grid_feather_radius=24)
            lo_vae, lo_vae_regs, h_raw_vae, h_clip_vae, _ = diagnose_light_only(
                rgb, reference_rgb, vae_prop, vae_comp, caps, owners, regions, masks, ui, cfg,
                counterfactual_rgb=vae_cf, use_rl_bridge=True)
            vae_target = vae_diag_root / "run" / "B3" / key
            _save_r5_extras(vae_target, vae_cf, h_raw_vae, h_clip_vae)
            atomic_write(vae_diag_root / "light_only" / f"{key}.json", [canonical_bytes({
                "sample_id": key, "condition": cond, "variant": "VAE_only",
                "summary": lo_vae, "regions": lo_vae_regs,
            }) + b"\n"])
            vae_mad = (lo_vae["pixel_weighted"]["ratio_stats"]["clipped"]["mad_from_1"]
                       if lo_vae["pixel_weighted"] else 0.0)
            vae_msg = f", vae_mad={vae_mad:.5f}"

        r50_mad = (lo_r50["pixel_weighted"]["ratio_stats"]["clipped"]["mad_from_1"]
                   if lo_r50["pixel_weighted"] else 0.0)
        g0_mad = (lo_g0["pixel_weighted"]["ratio_stats"]["clipped"]["mad_from_1"]
                  if lo_g0["pixel_weighted"] else 0.0)
        print(f"R5.0 {key} verified bit-exact vs R4.2 (road_R={road_diag['has_road_inpaint']}, "
              f"h_mad R5.0={r50_mad:.5f} vs G0={g0_mad:.5f}{vae_msg})", flush=True)


def run_r5_variant(args, variant):
    """Run R5.1, R5.2, R5.3, R5.4, or conditional R5.5 on condition B or D."""
    import torch
    from geocera.models.diffusion import load_inpainting
    from geocera.models.shared_runtime import LockedModels

    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    worker = worker_metadata()
    cond = args.condition
    spec = make_r5_spec(
        variant,
        road_max_b=args.road_max_b, road_max_d=args.road_max_d,
        cfg_b=args.cfg_b, cfg_d=args.cfg_d,
    )
    cfg = r5_diffusion_config(data.config.scientific, cond, cfg_value=spec["cfg"][cond])
    out_root = args.out / variant
    r3_proposals = args.round3 / "diff_proposals"
    r4_proposals = args.round4 / "diff_proposals"
    r5_proposals = args.out / "diff_proposals"
    r5_proposals.mkdir(parents=True, exist_ok=True)
    r42_root = args.round4 / "R4.2"

    hashes = {
        **sample.metadata.input_hashes,
        "qualitative_sample": sample.sha256,
        "variant_config": digest(canonical_bytes({
            "variant": variant, "spec": spec, "diffusion": cfg["diffusion"],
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
        caps = permissions(regions, masks, protected, "B3", cond)
        owners = light_owners(regions, masks, caps, "B3", cond)
        reference_rgb = reference(rgb, row["gain"], ui)
        road_union = _load_road_union_mask(data, row["source_id"], ui)

        r42_s = np.load(r42_root / "run" / "B3" / key / "strength.npy")
        s_raw, s_map, reg_stats = build_smoothed_strength_map_r5(
            caps, regions, masks, cond, road_max=spec["road_max"][cond],
            light_boundary=cfg["evidence"]["light_boundary"])
        same_s_as_r50 = bool(np.array_equal(s_map, r42_s))
        s_hash = digest(s_map.astype(np.float32).tobytes())

        p_key = r5_proposal_key(
            cfg["diffusion"], data.model_hash, row["depth_sha256"],
            row["noise_seed"], cond, row["gain"], pixel_hash(reference_rgb), s_hash,
        )

        # Safety invariant: CFG-only variants MUST NEVER share a proposal key with R4.2/R5.0
        r42_m = json.loads((r42_root / "metrics" / f"{key}.json").read_text())
        if abs(spec["cfg"][cond] - make_r5_spec("R5.0")["cfg"][cond]) > 1e-6:
            if p_key == r42_m["proposal_key"]:
                raise RuntimeError(f"CFG change failed to invalidate proposal_key on {variant} {key}")

        peak_bytes = 0
        t0 = time.perf_counter()
        cached = _find_cached_proposal(p_key, (r5_proposals, r4_proposals, r3_proposals))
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
                pipe, inputs, padded_s, cfg["diffusion"], cfg["diffusion"]["conditions"][cond],
                row["noise_seed"])
            torch.cuda.synchronize()
            peak_bytes = int(torch.cuda.max_memory_allocated())
            proposal = proposal[:rgb.shape[0], :rgb.shape[1]].astype(np.float32)
            p_file = r5_proposals / f"{p_key}.npz"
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

        cf_rgb = counterfactual_composite_h1(
            reference_rgb, proposal, caps, owners, cfg,
            regions=regions, masks=masks, grid_feather_radius=24)

        target = out_root / "run" / "B3" / key
        decoded, prop_u8, _, _ = _save_run_outputs(
            target, output, proposal, caps, reference_rgb, rgb, ui, strength_map=s_map)
        lo_sum, lo_regs, h_raw, h_clip, _ = diagnose_light_only(
            rgb, reference_rgb, proposal, decoded, caps, owners, regions, masks, ui, cfg,
            counterfactual_rgb=cf_rgb, use_rl_bridge=True)
        _save_r5_extras(target, cf_rgb, h_raw, h_clip)
        atomic_write(out_root / "light_only" / f"{key}.json", [canonical_bytes({
            "sample_id": key, "condition": cond, "variant": variant,
            "summary": lo_sum, "regions": lo_regs,
        }) + b"\n"])

        s_summary = _summarize_strength(s_map, caps, regions, masks, cond)
        steps_info = active_steps_summary(s_map, caps, regions, masks, cond, total_steps=cfg["diffusion"]["steps"])
        road_diag = road_strength_diagnostics(
            s_raw, s_map, r42_s, caps, regions, masks, cond, road_union, total_steps=cfg["diffusion"]["steps"])

        # Bit-exact check when both S and CFG match R4.2
        if same_s_as_r50 and abs(spec["cfg"][cond] - make_r5_spec("R5.0")["cfg"][cond]) < 1e-6:
            if pixel_hash(decoded) != r42_m["output_pixel_hash"]:
                raise ValueError(f"{variant} {key} matches R4.2 inputs but output pixel hash differs!")

        generated.append((
            row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, runtime_s, peak_bytes, observed,
            {
                "proposal_key": p_key,
                "proposal_sha256": p_sha,
                "strength_hash": s_hash,
                "strength_summary": s_summary,
                "active_steps_summary": steps_info,
                "road_strength_diagnostics": road_diag,
                "region_strengths": reg_stats,
                "same_s_as_r50": same_s_as_r50,
                "reused_proposal": reused_proposal,
                "cache_source": cache_src,
                "grid_feather_radius": 24,
                "light_aware_compositing": True,
            },
        ))
        print(f"{variant} {key} done (reused={reused_proposal}, road_R={road_diag['has_road_inpaint']}, "
              f"cfg={spec['cfg'][cond]:.1f}, road_max={spec['road_max'][cond]:.2f}, "
              f"lat_steps={steps_info['latent_active_steps']}, mean_steps={steps_info['inpaint_mean_steps']:.1f})",
              flush=True)

    if pipe is not None:
        del pipe
        torch.cuda.empty_cache()

    args.model_index = args.metric_index
    models = Models(args)
    for (row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
         regions, masks, ui, runtime_s, peak_bytes, observed, extra) in generated:
        g0_dir = args.baseline / "run" / "B3" / key
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        r42_dir = r42_root / "run" / "B3" / key
        r42_metrics = json.loads((r42_root / "metrics" / f"{key}.json").read_text())
        _score_and_write_r5(
            out_root, variant, spec, row, key, rgb, reference_rgb, prop_u8, decoded, caps, owners,
            regions, masks, ui, data, g0_dir, g0_metrics, r42_dir, r42_metrics, models, cfg,
            hashes, worker, runtime_s, peak_bytes, observed, extra,
        )
        print(f"{variant} {key} scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=R5_ALL_VARIANTS)
    for name in ("config", "model-lock", "out", "stage0", "dataset", "shared-manifest",
                 "sample", "baseline", "round3", "round4", "metric-index", "torch-index"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--model-index", type=Path)
    parser.add_argument("--shared-sha256")
    parser.add_argument("--condition", choices=list(R5_CONDITIONS), required=True)
    parser.add_argument("--vae-ref", action="store_true", help="Also run 0-step VAE reconstruction reference on R5.0")
    parser.add_argument("--road-max-b", type=float)
    parser.add_argument("--road-max-d", type=float)
    parser.add_argument("--cfg-b", type=float)
    parser.add_argument("--cfg-d", type=float)
    args = parser.parse_args()
    if args.variant == "R5.0":
        run_r50_and_baseline_diagnostics(args)
    else:
        run_r5_variant(args, args.variant)


if __name__ == "__main__":
    main()
