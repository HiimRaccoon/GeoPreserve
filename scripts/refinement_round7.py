"""UIT runner for experimental Phase 5 Round 7: Twilight Prompt Conditioning & Seed Robustness.

Subcommands:
  - tokens   : Verify exact SD1.5 CLIPTokenizer token counts (<=77, no truncation) for R7.0-R7.3
  - protocol : Write immutable protocol-manifest.json and seed-manifest.json before generation
  - run      : Execute 10 slots (C01-C10) x 4 variants (R7.0-R7.3) x 3 seeds = 120 combinations
               using core R4.2 Differential Diffusion + Light-aware Compositing, with shared
               (image_latent, noise, masked_latent) per (slot, seed), strict R7.0 seed-0 bit-exact
               parity check against R4.2, content-addressed proposal cache, and pixel-hash
               deduplication before GPU metrics (LPIPS, DINOv3, Depth, StreetCLIP).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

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
from geocera.config import load_config
from geocera.evidence.regions import SKY
from geocera.experimental.round7 import (
    IndependentTwilightCLIP,
    R7_ALGORITHM_VERSION,
    R7_VARIANTS,
    compute_original_cloud_structure,
    compute_twilight_lab_metrics,
    derive_round7_seeds,
    load_round7_config,
    resolve_variant_diffusion,
    round7_proposal_key,
)
from geocera.generation.color import reference
from geocera.generation.composite import light_aware_composite
from geocera.generation.policy import INPAINT, KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png, store_arrays
from geocera.generation.strength import strength_maps
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.diffusion import (
    clamp_differential,
    differential_schedule_steps,
    latent_strength_map,
    load_inpainting,
    on_gpu,
    prepare_differential_inputs,
    scheduler_metadata,
)
from geocera.models.embedding import unit_vectors
from geocera.models.shared_runtime import LockedModels
from geocera.records import ArtifactMeta
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from qualitative_b3 import grid_energy, road_stats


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


def _find_cached_proposal(p_key: str, search_dirs: list[Path]) -> tuple[np.ndarray, dict[str, Any], str, str] | None:
    for pdir in search_dirs:
        if not pdir.exists():
            continue
        p_file = pdir / f"{p_key}.npz"
        p_marker = p_file.with_suffix(".jsonl")
        if marker_path(p_marker).exists() and p_file.exists():
            item, = read_records(open_artifact(p_marker, "proposal"))
            if item["key"] != p_key or item["sha256"] != file_checksum(p_file):
                raise ValueError(f"Proposal cache checksum mismatch for {p_key} in {pdir}")
            with np.load(p_file, allow_pickle=False) as cached:
                proposal = cached["image"].copy()
            return proposal, item["observed"], item["sha256"], str(pdir)
    return None


def _save_cached_proposal(
    cache_dir: Path,
    p_key: str,
    proposal: np.ndarray,
    observed: dict[str, Any],
    deps: dict[str, Any],
) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_file = cache_dir / f"{p_key}.npz"
    p_marker = p_file.with_suffix(".jsonl")
    sha = store_arrays(p_file, image=proposal.astype(np.float32))
    commit_artifact(
        p_marker,
        [{**deps, "key": p_key, "sha256": sha, "observed": observed}],
        ArtifactMeta("proposal", p_key, p_key, {}),
    )
    return sha


def _extract_grid_road_scalars(grid_obj: dict[str, Any], road_obj: dict[str, Any]) -> dict[str, float | None]:
    near_vals = []
    on_vals = []
    weights = []
    for details in grid_obj.values():
        edges = details.get("edges", 0)
        if edges > 0 and details.get("B3_near") is not None and details.get("B3_on") is not None:
            near_vals.append(float(details["B3_near"]))
            on_vals.append(float(details["B3_on"]))
            weights.append(int(edges))
    if weights:
        w = np.asarray(weights, dtype=np.float64)
        grid_near = float(np.average(near_vals, weights=w))
        grid_on = float(np.average(on_vals, weights=w))
    else:
        grid_near = None
        grid_on = None
    road_r = road_obj.get("R", {})
    t_lap = road_r.get("T")
    b3_lap = road_r.get("B3")
    if t_lap is not None and b3_lap is not None and float(t_lap) > 1e-8:
        road_lap_ratio = float(b3_lap) / float(t_lap)
    else:
        road_lap_ratio = None
    return {
        "grid_residual_on": grid_on,
        "grid_residual_near": grid_near,
        "grid_edge_count": int(sum(weights)),
        "road_R_interior_pixels": int(road_r.get("interior_pixels", 0)),
        "road_R_lap_T": float(t_lap) if t_lap is not None else None,
        "road_R_lap_syn": float(b3_lap) if b3_lap is not None else None,
        "road_R_lap_ratio": road_lap_ratio,
    }


def _prepare_shared_seed_state(pipe: Any, inputs: Any, padded_strength: np.ndarray, total_steps: int, seed: int):
    """Prepare shared VAE latents, initial Gaussian noise, and schedule for a (slot, seed).

    Matches `src/geocera/models/diffusion.py::propose` call-for-call and dtype-for-dtype
    so that running any variant from this state is bit-exact with core `propose(...)`.
    """
    import torch

    height, width = inputs.edit.shape
    strength_lat = latent_strength_map(on_gpu(torch, padded_strength)[None, None])
    active, start, thresholds = differential_schedule_steps(strength_lat, total_steps)
    s_top = float(strength_lat.max())
    mask_any = (strength_lat > 0).to(dtype=torch.float32)

    generator = torch.Generator("cuda").manual_seed(int(seed))
    with torch.inference_mode():
        pixels = on_gpu(torch, inputs.rgb).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
        depth = on_gpu(torch, inputs.depth).permute(2, 0, 1).unsqueeze(0)
        if inputs.depth.dtype == np.uint8:
            depth = depth / 255
        edit = on_gpu(torch, inputs.edit)[None, None]
        image_latent = pipe.vae.encode(pixels).latent_dist.sample(generator)
        noise = torch.randn(image_latent.shape, device="cuda", dtype=torch.float32, generator=generator)
        masked_latent = pipe.vae.encode(pixels * (1 - edit)).latent_dist.sample(generator)
        scale = pipe.vae.config.scaling_factor
        original = image_latent * scale
        inpaint_conditions = torch.cat((mask_any, masked_latent * scale), dim=1).repeat(2, 1, 1, 1)
        control_image = depth.repeat(2, 1, 1, 1).half()

    noise_hash = digest(noise.detach().cpu().numpy().astype(np.float32).tobytes())
    image_latent_hash = digest(image_latent.detach().cpu().numpy().astype(np.float32).tobytes())
    masked_latent_hash = digest(masked_latent.detach().cpu().numpy().astype(np.float32).tobytes())
    return {
        "height": height,
        "width": width,
        "strength_lat": strength_lat,
        "active": active,
        "start": start,
        "thresholds": thresholds,
        "s_top": s_top,
        "mask_any": mask_any,
        "original": original,
        "noise": noise,
        "scale": scale,
        "inpaint_conditions": inpaint_conditions,
        "control_image": control_image,
        "noise_sha256": noise_hash,
        "image_latent_sha256": image_latent_hash,
        "masked_latent_sha256": masked_latent_hash,
    }


def _denoise_from_shared_state(
    pipe: Any,
    shared: dict[str, Any],
    inputs: Any,
    settings: dict[str, Any],
    condition: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run Differential Diffusion denoising from a precomputed shared (slot, seed) state."""
    import torch

    height, width = shared["height"], shared["width"]
    active = shared["active"]
    observations: dict[str, Any] = {"differential": True, "s_top": shared["s_top"]}
    if not active:
        return inputs.rgb.astype(np.float32) / 255, {
            **observations,
            "active_steps": 0,
            "padded_size": [width, height],
        }

    prompt = " ".join([settings["prefix"], condition["prompt"], settings["suffix"]])
    texts = [settings["negative"], prompt]
    lengths = [len(ids) for ids in pipe.tokenizer(texts, truncation=False).input_ids]
    if max(lengths) > settings["token_limit"]:
        raise ValueError(f"Prompt exceeds configured token limit: {lengths}")
    input_ids = pipe.tokenizer(
        texts, padding="max_length", max_length=settings["token_limit"], return_tensors="pt"
    ).input_ids.to("cuda")

    calls = Counter()

    def observe(name: str, channels: int):
        def check(_module, args):
            tensor = args[0]
            calls[name] += 1
            if tensor.shape[1] != channels or tensor.dtype != torch.float16:
                raise RuntimeError(f"Unexpected {name} input: {tensor.shape}, {tensor.dtype}")
            observations[name + "_input"] = list(tensor.shape)
        return check

    unet_hook = pipe.unet.register_forward_pre_hook(observe("unet", 9))
    control_hook = pipe.controlnet.register_forward_pre_hook(observe("controlnet", 4))
    try:
        with torch.inference_mode():
            text = pipe.text_encoder(input_ids)[0]
            pipe.scheduler.set_timesteps(settings["steps"], device="cuda")
            start_index = shared["start"] * pipe.scheduler.order
            timesteps = pipe.scheduler.timesteps[start_index:]
            pipe.scheduler.set_begin_index(start_index)
            if len(timesteps) != active:
                raise RuntimeError(f"Unexpected active schedule length: {len(timesteps)}")
            latent = pipe.scheduler.add_noise(shared["original"], shared["noise"], timesteps[:1])
            for k, t in enumerate(timesteps):
                sample = pipe.scheduler.scale_model_input(latent.repeat(2, 1, 1, 1), t)
                sample = sample.half()
                residuals, middle = pipe.controlnet(
                    sample, t, encoder_hidden_states=text, controlnet_cond=shared["control_image"],
                    conditioning_scale=condition["depth_scale"], guess_mode=False, return_dict=False,
                )
                net_input = torch.cat((sample, shared["inpaint_conditions"].half()), dim=1)
                estimate = pipe.unet(
                    net_input, t, encoder_hidden_states=text, down_block_additional_residuals=residuals,
                    mid_block_additional_residual=middle, return_dict=False,
                )[0]
                uncond, cond = estimate.float().chunk(2)
                guided = uncond + condition["cfg"] * (cond - uncond)
                latent = pipe.scheduler.step(guided, t, latent, return_dict=False)[0]
                active_k = (shared["strength_lat"] >= shared["thresholds"][k] - 1e-6).to(dtype=torch.float32)
                next_t = timesteps[k + 1:k + 2] if k + 1 < len(timesteps) else None
                latent = clamp_differential(
                    pipe.scheduler, latent, shared["original"], shared["noise"],
                    active_k, shared["mask_any"], next_t,
                )
            decoded = pipe.vae.decode(latent.float() / shared["scale"], return_dict=False)[0]
            if not torch.isfinite(decoded).all().item():
                raise RuntimeError("Nonfinite diffusion image")
            output = (decoded[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1).cpu().numpy()
    finally:
        unet_hook.remove()
        control_hook.remove()

    if calls["unet"] != calls["controlnet"] or calls["unet"] != active:
        raise RuntimeError(f"Unexpected forward counts: {calls}")
    return output, {
        **observations,
        "active_steps": calls["unet"],
        "token_lengths": lengths,
        "dtypes": {
            name: str(next(getattr(pipe, name).parameters()).dtype)
            for name in ("unet", "controlnet", "text_encoder", "vae")
        },
        "scheduler": scheduler_metadata(dict(pipe.scheduler.config)),
        "tf32": torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        "padded_size": [width, height],
    }


def cmd_tokens(args: argparse.Namespace) -> None:
    from transformers import CLIPTokenizer

    r7_cfg = load_round7_config(args.r7_config)
    r42 = load_config(args.r42_config).scientific
    idx = json.loads(args.model_index.read_text(encoding="utf-8"))
    entry = idx["inpainting"]
    inp_path = entry if isinstance(entry, str) else entry["path"]
    tok = CLIPTokenizer.from_pretrained(inp_path, subfolder="tokenizer", local_files_only=True)
    limit = int(r42["diffusion"]["token_limit"])

    results = {}
    all_ok = True
    for v in R7_VARIANTS:
        _, _, pos, neg = resolve_variant_diffusion(r42, r7_cfg, v)
        p_ids = tok(pos, truncation=False).input_ids
        n_ids = tok(neg, truncation=False).input_ids
        ok = len(p_ids) <= limit and len(n_ids) <= limit
        all_ok = all_ok and ok
        results[v] = {
            "positive_tokens": len(p_ids),
            "negative_tokens": len(n_ids),
            "token_limit": limit,
            "within_limit": ok,
            "resolved_positive": pos,
            "resolved_negative": neg,
        }
        print(f"[tokens] {v}: pos={len(p_ids)}/{limit}, neg={len(n_ids)}/{limit}, ok={ok}", flush=True)

    # Also verify independent StreetCLIP evaluation prompts
    sc_entry = idx["streetclip"]
    sc_path = sc_entry if isinstance(sc_entry, str) else sc_entry["path"]
    sc_tok = CLIPTokenizer.from_pretrained(sc_path, local_files_only=True)
    eval_tok = {}
    for gname in ("twilight_natural", "daytime_midday", "artificial_orange", "blue_hour_cool"):
        plist = r7_cfg["twilight_evaluation"]["independent_clip_prompts"][gname]
        lens = [len(sc_tok(p, truncation=False).input_ids) for p in plist]
        eval_tok[gname] = {"lengths": lens, "max": max(lens), "within_77": max(lens) <= 77}
        all_ok = all_ok and (max(lens) <= 77)
        print(f"[eval-tokens] {gname}: lengths={lens}", flush=True)

    payload = {
        "all_within_limit": all_ok,
        "sd15_variants": results,
        "streetclip_eval_prompts": eval_tok,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "token-check.json", [json.dumps(payload, indent=2).encode("utf-8") + b"\n"])
    if not all_ok:
        raise SystemExit("One or more prompts exceed 77 tokens! Shorten minimally before locking.")


def cmd_protocol(args: argparse.Namespace) -> None:
    r7_cfg = load_round7_config(args.r7_config)
    r42_loaded = load_config(args.r42_config)
    r42 = r42_loaded.scientific
    rows = _load_sample_rows(args.sample, r7_cfg["slots"])
    seed_manifest = derive_round7_seeds(rows, r7_cfg)
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    resolved_variants = {}
    for v in R7_VARIANTS:
        diff, cond, pos, neg = resolve_variant_diffusion(r42, r7_cfg, v)
        resolved_variants[v] = {
            "label": r7_cfg["variants"][v]["label"],
            "description": r7_cfg["variants"][v]["description"],
            "condition_positive": cond["prompt"],
            "condition_negative": r7_cfg["variants"][v]["negative"],
            "resolved_positive": pos,
            "resolved_negative": neg,
            "cfg": cond["cfg"],
            "depth_scale": cond["depth_scale"],
            "steps": diff["steps"],
        }

    protocol = {
        "experiment_id": r7_cfg["experiment_id"],
        "algorithm_version": R7_ALGORITHM_VERSION,
        "locked_before_generation": True,
        "slots": r7_cfg["slots"],
        "n_slots": len(rows),
        "n_variants": len(R7_VARIANTS),
        "n_replicates": len(r7_cfg["seeds"]["replicates"]),
        "total_combinations": len(rows) * len(R7_VARIANTS) * len(r7_cfg["seeds"]["replicates"]),
        "fixed_r42_condition_c": r7_cfg["fixed_r42_condition_c"],
        "variants": resolved_variants,
        "twilight_evaluation": r7_cfg["twilight_evaluation"],
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round7_experimental.json": file_checksum(args.r7_config),
            "sample.jsonl": file_checksum(args.sample),
            "parity-per-slot.csv": file_checksum(args.parity_csv),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
        },
        "r42_expected_pixel_hashes": {sid: r42_hashes[sid] for sid in r7_cfg["slots"]},
        "seed_manifest_sha256": digest(canonical_bytes(seed_manifest)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "seed-manifest.json", [json.dumps(seed_manifest, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[protocol] Wrote protocol-manifest.json and seed-manifest.json "
        f"({protocol['total_combinations']} combinations, seed_sha={protocol['seed_manifest_sha256'][:12]})",
        flush=True,
    )


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    r7_cfg = load_round7_config(args.r7_config)
    r42_loaded = load_config(args.r42_config)
    r42 = r42_loaded.scientific
    worker = worker_metadata()

    data = LockedSources(args)
    all_rows = _load_sample_rows(args.sample, r7_cfg["slots"])
    seed_manifest = derive_round7_seeds(all_rows, r7_cfg)
    seeds_by_slot: dict[str, list[dict[str, Any]]] = {}
    for entry in seed_manifest:
        seeds_by_slot.setdefault(entry["sample_id"], []).append(entry)

    selected_ids = (
        [s.strip() for s in args.slots.split(",") if s.strip()]
        if args.slots else list(r7_cfg["slots"])
    )
    rows = [r for r in all_rows if r["sample_id"] in set(selected_ids)]
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    r7_prop_dir = args.out / "proposals"
    r7_prop_dir.mkdir(parents=True, exist_ok=True)
    readonly_prop_dirs = [Path(p) for p in args.r42_proposal_dirs.split(":") if p.strip()]
    search_prop_dirs = [r7_prop_dir, *readonly_prop_dirs]

    # Resolve all 4 variant configs up front
    resolved_variants: dict[str, tuple[dict[str, Any], dict[str, Any], str, str]] = {
        v: resolve_variant_diffusion(r42, r7_cfg, v) for v in R7_VARIANTS
    }

    # Phase A: Diffusion generation on all selected slots
    print(f"[run] Starting Phase A (Diffusion) for slots={selected_ids} on job={worker['job_id']}", flush=True)
    diff_assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = load_inpainting(diff_assets.assets.paths, r42["diffusion"]["scheduler"])

    # Verify token lengths before running any slot
    for v in R7_VARIANTS:
        diff_cfg, cond_cfg, pos, neg = resolved_variants[v]
        lens = [len(ids) for ids in pipe.tokenizer([neg, pos], truncation=False).input_ids]
        if max(lens) > diff_cfg["token_limit"]:
            raise ValueError(f"Variant {v} exceeds token limit {diff_cfg['token_limit']}: {lens}")

    slot_gen_meta: dict[str, dict[str, Any]] = {}
    total_new_diff = 0
    total_reused_prop = 0
    total_diff_seconds = 0.0
    max_diff_peak_vram = 0

    for row in rows:
        sid = row["sample_id"]
        slot_dir = args.out / "slots" / sid
        slot_dir.mkdir(parents=True, exist_ok=True)
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        raw_depth = data.depth(row["source_id"])
        shape = rgb.shape[:2]
        if shape != (662, 1536):
            raise ValueError(f"Expected native resolution 1536x662, got {shape[1]}x{shape[0]} on {sid}")

        code = row["executed_condition"]
        if code != "C":
            raise ValueError(f"Round 7 only supports condition C, got {code} on {sid}")

        caps = permissions(regions, masks, protected, "B3", code)
        owners = light_owners(regions, masks, caps, "B3", code)
        ref_t = reference(rgb, row["gain"], ui)
        raw_s, smoothed_s, ceiling_s = strength_maps(caps, regions, masks, "B3", code, r42["generation"])
        s_hash = digest(smoothed_s.tobytes())
        base_hash = pixel_hash(ref_t)

        # Save immutable slot references once
        atomic_write(slot_dir / "original.png", [png_bytes(rgb)])
        atomic_write(slot_dir / "T.png", [png_bytes(ref_t)])
        atomic_write(slot_dir / "permissions.png", [png_bytes(np.repeat(caps[..., None], 3, axis=2))])
        np.save(slot_dir / "strength.npy", smoothed_s.astype(np.float32))

        normalized_d, _, _ = normalize_depth(raw_depth, r42["metrics"]["depth_percentiles"])
        inputs, padded_s = prepare_differential_inputs(
            ref_t, smoothed_s, np.repeat(normalized_d[..., None], 3, axis=2)
        )

        # Segment sky/cloud/road masks
        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_idx = [i for i, lbl in enumerate(labels) if lbl in SKY]
        cloud_idx = [i for i, lbl in enumerate(labels) if lbl == "cloud"]
        road_idx = [i for i, lbl in enumerate(labels) if lbl == "road"]
        sky_mask = objects[sky_idx].any(axis=0) if sky_idx else np.zeros(shape, dtype=bool)
        cloud_mask = objects[cloud_idx].any(axis=0) if cloud_idx else np.zeros(shape, dtype=bool)
        road_mask = (objects[road_idx].any(axis=0) if road_idx else np.zeros(shape, dtype=bool)) & ~ui
        sky_edit_mask = sky_mask & (caps == INPAINT) & ~ui

        pix_active, _, pix_thresholds = differential_schedule_steps(smoothed_s, r42["diffusion"]["steps"])
        inpaint_px = int(np.count_nonzero(caps == INPAINT))
        inpaint_mean_steps = (
            sum(int(np.count_nonzero(smoothed_s >= thr - 1e-6)) for thr in pix_thresholds) / inpaint_px
            if inpaint_px else 0.0
        )
        sky_strength_mean = float(smoothed_s[sky_edit_mask].mean()) if sky_edit_mask.any() else None
        sky_strength_max = float(smoothed_s[sky_edit_mask].max()) if sky_edit_mask.any() else None

        runs_for_slot: list[dict[str, Any]] = []
        for s_entry in seeds_by_slot[sid]:
            rep = int(s_entry["replicate"])
            seed_val = int(s_entry["noise_seed"])
            # Compute shared (image_latent, noise, masked_latent) ONCE for this (slot, seed)
            shared = _prepare_shared_seed_state(pipe, inputs, padded_s, r42["diffusion"]["steps"], seed_val)

            for variant in R7_VARIANTS:
                diff_cfg, cond_cfg, full_pos, full_neg = resolved_variants[variant]
                p_key, p_deps = round7_proposal_key(
                    r42_science=r42,
                    diffusion=diff_cfg,
                    condition_cfg=cond_cfg,
                    full_positive=full_pos,
                    full_negative=full_neg,
                    strength_map_hash=s_hash,
                    executed_condition=code,
                    gain=float(row["gain"]),
                    noise_seed=seed_val,
                    depth_sha256=row["depth_sha256"],
                    base_pixel_hash=base_hash,
                    model_lock_hash=data.model_hash,
                )

                cached = _find_cached_proposal(p_key, search_prop_dirs)
                t0 = time.perf_counter()
                peak_bytes = 0
                if cached is not None:
                    proposal, observed, p_sha, cache_src = cached
                    reused_prop = True
                    total_reused_prop += 1
                    runtime_s = time.perf_counter() - t0
                else:
                    torch.cuda.reset_peak_memory_stats()
                    raw_prop, observed = _denoise_from_shared_state(pipe, shared, inputs, diff_cfg, cond_cfg)
                    torch.cuda.synchronize()
                    peak_bytes = int(torch.cuda.max_memory_allocated())
                    max_diff_peak_vram = max(max_diff_peak_vram, peak_bytes)
                    proposal = raw_prop[:shape[0], :shape[1]].astype(np.float32)
                    p_sha = _save_cached_proposal(r7_prop_dir, p_key, proposal, observed, p_deps)
                    cache_src = "computed_new"
                    reused_prop = False
                    total_new_diff += 1
                    runtime_s = time.perf_counter() - t0
                    total_diff_seconds += runtime_s

                if observed["active_steps"] == 0:
                    syn_rgb = ref_t.copy()
                else:
                    syn_rgb, _ = light_aware_composite(
                        ref_t, proposal, caps, owners, r42,
                        regions=regions, masks=masks,
                        grid_feather_radius=r42["generation"]["grid_feather_px"],
                    )

                out_dir = slot_dir / f"{variant}_s{rep}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "synthetic.png"
                prop_path = out_dir / "proposal.png"
                out_sha = atomic_write(out_path, [png_bytes(syn_rgb)])
                prop_u8 = np.clip(np.round(proposal * 255.0), 0, 255).astype(np.uint8)
                atomic_write(prop_path, [png_bytes(prop_u8)])
                decoded = read_png(out_path, shape)

                keep_err = int(np.abs(decoded[caps == KEEP].astype(np.int16) - ref_t[caps == KEEP]).max(initial=0))
                ui_err = int(np.abs(decoded[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                if keep_err != 0 or ui_err != 0:
                    raise ValueError(f"Hard invariant violated on {sid} {variant} s{rep}: keep={keep_err}, ui={ui_err}")

                out_pix = pixel_hash(decoded)
                parity_bit_exact: bool | None = None
                if variant == "R7.0" and rep == 0:
                    expected_r42 = r42_hashes[sid]
                    parity_bit_exact = (out_pix == expected_r42)
                    if not parity_bit_exact:
                        raise RuntimeError(
                            f"R7.0 seed-0 parity MISMATCH on {sid}: got {out_pix}, expected R4.2 {expected_r42}"
                        )

                # R4.2 grid & road diagnostics + CIELAB twilight metrics (CPU)
                photos_diag = {"original": rgb, "T": ref_t, "proposal": prop_u8, "B3": decoded}
                g_obj = grid_energy(photos_diag, caps, owners, regions, masks, r42["evidence"]["grid"])
                r_obj = road_stats(photos_diag, caps, road_mask)
                diag_scalars = _extract_grid_road_scalars(g_obj, r_obj)
                lab_m = compute_twilight_lab_metrics(
                    decoded, ref_t, sky_mask, sky_edit_mask, ui,
                    r7_cfg["twilight_evaluation"]["cielab_thresholds"],
                )

                runs_for_slot.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "class_id": int(row["class_id"]),
                    "group": row["group"],
                    "executed_condition": code,
                    "gain": float(row["gain"]),
                    "variant": variant,
                    "replicate": rep,
                    "noise_seed": seed_val,
                    "seed_origin": s_entry["seed_origin"],
                    "noise_sha256": shared["noise_sha256"],
                    "image_latent_sha256": shared["image_latent_sha256"],
                    "masked_latent_sha256": shared["masked_latent_sha256"],
                    "proposal_key": p_key,
                    "proposal_sha256": p_sha,
                    "reused_proposal": reused_prop,
                    "cache_source": cache_src,
                    "output_sha256": out_sha,
                    "output_pixel_hash": out_pix,
                    "r42_parity_bit_exact": parity_bit_exact,
                    "keep_pixel_error": keep_err,
                    "ui_pixel_error": ui_err,
                    "latent_active_steps": int(observed["active_steps"]),
                    "pixel_max_active_steps": int(pix_active),
                    "inpaint_mean_steps": float(inpaint_mean_steps),
                    "token_lengths": observed.get("token_lengths"),
                    "diffusion_runtime_seconds": float(runtime_s),
                    "diffusion_peak_vram_bytes": int(peak_bytes),
                    "strength_map_hash": s_hash,
                    "resolved_prompt": full_pos,
                    "resolved_negative": full_neg,
                    **diag_scalars,
                    **lab_m,
                })
                print(
                    f"[diff] {sid} {variant} s{rep}: steps={observed['active_steps']} "
                    f"reused={reused_prop} parity={parity_bit_exact} "
                    f"sky_b={lab_m['sky_b_mean'] if lab_m['sky_b_mean'] is not None else 'NA'} "
                    f"t={runtime_s:.1f}s",
                    flush=True,
                )

        # Reference CIELAB & original cloud structure for slot
        lab_orig = compute_twilight_lab_metrics(
            rgb, ref_t, sky_mask, sky_edit_mask, ui, r7_cfg["twilight_evaluation"]["cielab_thresholds"]
        )
        lab_t = compute_twilight_lab_metrics(
            ref_t, ref_t, sky_mask, sky_edit_mask, ui, r7_cfg["twilight_evaluation"]["cielab_thresholds"]
        )
        orig_cloud = compute_original_cloud_structure(rgb, sky_mask, cloud_mask, ui)

        slot_gen_meta[sid] = {
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "class_id": int(row["class_id"]),
            "group": row["group"],
            "context_proxy": row.get("context_proxy"),
            "gain": float(row["gain"]),
            "width": shape[1],
            "height": shape[0],
            "has_editable_sky": bool(sky_edit_mask.any()),
            "sky_strength_mean": sky_strength_mean,
            "sky_strength_max": sky_strength_max,
            "inpaint_fraction": float(inpaint_px / max(1, int((~ui).sum()))),
            "strength_map_hash": s_hash,
            "r42_expected_pixel_hash": r42_hashes[sid],
            "orig_pixel_hash": pixel_hash(rgb),
            "T_pixel_hash": base_hash,
            "orig_cloud_structure": orig_cloud,
            "orig_lab": lab_orig,
            "T_lab": lab_t,
            "runs": runs_for_slot,
            "job_id": worker["job_id"],
        }

    # Free diffusion pipeline VRAM before loading metric models + StreetCLIP
    del pipe
    torch.cuda.empty_cache()

    # Phase B: Deduplicated GPU Metrics (LPIPS, DINOv3, Depth Anything V2, Independent StreetCLIP)
    print(f"[run] Starting Phase B (GPU Metrics + StreetCLIP) for slots={selected_ids}", flush=True)
    t_met0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    metric_models = Models(SimpleNamespace(
        config=args.config,
        model_index=args.metric_model_index,
        model_lock=args.model_lock,
        torch_index=args.torch_index,
    ))
    sc_assets = LockedModels(data.config, args.model_index, args.model_lock, ["streetclip"])
    clip_eval = IndependentTwilightCLIP(
        sc_assets, data.config.scientific, r7_cfg["twilight_evaluation"]["independent_clip_prompts"]
    )

    unique_images_scored = 0
    dedup_cache_hits = 0

    for row in rows:
        sid = row["sample_id"]
        slot_dir = args.out / "slots" / sid
        meta = slot_gen_meta[sid]
        shape = (meta["height"], meta["width"])
        rgb = read_png(slot_dir / "original.png", shape)
        ref_t = read_png(slot_dir / "T.png", shape)
        orig_depth = data.depth(row["source_id"])

        _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][row["source_id"]])
        orig_dino_vec = unit_vectors(emb_arrays["cls"])

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_idx = [i for i, lbl in enumerate(labels) if lbl in SKY]
        sky_depth_mask = objects[sky_idx].any(axis=0) if sky_idx else np.zeros(shape, dtype=bool)

        lp_orig = metric_models.lpips_input(rgb)
        lp_t = metric_models.lpips_input(ref_t)

        # Score Original X and Exposure T with independent CLIP
        meta["orig_clip"] = clip_eval.score_image(rgb)
        meta["T_clip"] = clip_eval.score_image(ref_t)

        # Precompute LPIPS inputs for R7.0 per replicate (for LPIPS variant vs R7.0 same seed)
        lp_r70_by_rep: dict[int, Any] = {}
        for rep in (0, 1, 2):
            img0 = read_png(slot_dir / f"R7.0_s{rep}" / "synthetic.png", shape)
            lp_r70_by_rep[rep] = metric_models.lpips_input(img0)

        # Deduplicate per-image GPU metrics by output_pixel_hash
        per_hash_cache: dict[str, dict[str, Any]] = {}
        for run_rec in meta["runs"]:
            h = run_rec["output_pixel_hash"]
            rep = int(run_rec["replicate"])
            img = read_png(slot_dir / f"{run_rec['variant']}_s{rep}" / "synthetic.png", shape)
            lp_img = metric_models.lpips_input(img)
            if h in per_hash_cache:
                cached_m = per_hash_cache[h]
                dedup_cache_hits += 1
            else:
                lp_x = float(metric_models.distance(lp_orig, lp_img))
                lp_tr = float(metric_models.distance(lp_t, lp_img))
                dino_cos = float(np.clip(orig_dino_vec @ unit_vectors(metric_models.dino([img])[0]), -1.0, 1.0))
                v_depth, _ = metric_models.depth(img)
                d_val, d_na = depth_consistency(
                    orig_depth, v_depth, ~sky_depth_mask, r42["metrics"]["depth_percentiles"]
                )
                clip_scores = clip_eval.score_image(img)
                cached_m = {
                    "lpips_original": lp_x,
                    "lpips_T": lp_tr,
                    "dino_cosine": dino_cos,
                    "depth_consistency": float(d_val) if d_val is not None else None,
                    "depth_na_reason": d_na,
                    **clip_scores,
                }
                per_hash_cache[h] = cached_m
                unique_images_scored += 1

            lp_vs_r70 = (
                0.0 if run_rec["variant"] == "R7.0"
                else float(metric_models.distance(lp_r70_by_rep[rep], lp_img))
            )
            run_rec.update(cached_m)
            run_rec["lpips_vs_r70_same_seed"] = lp_vs_r70

        atomic_write(slot_dir / "slot-result.json", [json.dumps(meta, indent=2).encode("utf-8") + b"\n"])
        print(f"[metrics] {sid} done (unique_scored_so_far={unique_images_scored}, dedup_hits={dedup_cache_hits})", flush=True)

    metrics_seconds = time.perf_counter() - t_met0
    metrics_peak_vram = int(torch.cuda.max_memory_allocated())
    shard_tag = "_".join(selected_ids)
    summary_stats = {
        "job_id": worker["job_id"],
        "slots": selected_ids,
        "new_diffusion_runs": total_new_diff,
        "reused_proposals": total_reused_prop,
        "diffusion_compute_seconds": total_diff_seconds,
        "diffusion_peak_vram_bytes": max_diff_peak_vram,
        "metrics_compute_seconds": metrics_seconds,
        "metrics_peak_vram_bytes": metrics_peak_vram,
        "unique_images_scored": unique_images_scored,
        "metric_dedup_hits": dedup_cache_hits,
    }
    atomic_write(
        args.out / f"shard-stats-{shard_tag}.json",
        [json.dumps(summary_stats, indent=2).encode("utf-8") + b"\n"],
    )
    print(f"[run] Shard complete: {json.dumps(summary_stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 7 Twilight Prompt Conditioning & Seed Robustness runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("tokens")
    p_tok.add_argument("--r7-config", type=Path, required=True)
    p_tok.add_argument("--r42-config", type=Path, required=True)
    p_tok.add_argument("--model-index", type=Path, required=True)
    p_tok.add_argument("--out", type=Path, required=True)

    p_pro = sub.add_parser("protocol")
    p_pro.add_argument("--r7-config", type=Path, required=True)
    p_pro.add_argument("--config", type=Path, required=True)
    p_pro.add_argument("--r42-config", type=Path, required=True)
    p_pro.add_argument("--sample", type=Path, required=True)
    p_pro.add_argument("--parity-csv", type=Path, required=True)
    p_pro.add_argument("--model-lock", type=Path, required=True)
    p_pro.add_argument("--shared-sha256", type=str, required=True)
    p_pro.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--r7-config", type=Path, required=True)
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--r42-config", type=Path, required=True)
    p_run.add_argument("--stage0", type=Path, required=True)
    p_run.add_argument("--dataset", type=Path, required=True)
    p_run.add_argument("--shared-manifest", type=Path, required=True)
    p_run.add_argument("--shared-sha256", type=str, required=True)
    p_run.add_argument("--model-lock", type=Path, required=True)
    p_run.add_argument("--model-index", type=Path, required=True)
    p_run.add_argument("--metric-model-index", type=Path, required=True)
    p_run.add_argument("--torch-index", type=Path, required=True)
    p_run.add_argument("--sample", type=Path, required=True)
    p_run.add_argument("--parity-csv", type=Path, required=True)
    p_run.add_argument("--r42-proposal-dirs", type=str, default="")
    p_run.add_argument("--slots", type=str, default="")
    p_run.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "tokens":
        cmd_tokens(args)
    elif args.cmd == "protocol":
        cmd_protocol(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
