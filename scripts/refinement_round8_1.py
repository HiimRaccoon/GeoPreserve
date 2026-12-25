"""UIT runner for experimental Phase 5 Round 8.1: Overcast Prompt x CFG Sensitivity & Seed Robustness.

Subcommands:
  - tokens   : Verify exact SD1.5 CLIPTokenizer token counts (truncation=False, <=77) for P0/P1/P2 + NEG
               and StreetCLIP evaluation prompts BEFORE generation.
  - protocol : Write immutable seed-manifest.json and protocol-manifest.json before generation.
  - smoke    : Live GPU smoke verification BEFORE full matrix:
                 1) Fresh live A8.0 (P0, CFG=6.5) bit-exact parity with R4.2 on A01, A03, A04, A05 (seed 0)
                 2) Live P1 (A8.4) and P2 (A8.7) prompt divergence + Keep=0/UI=0 on A03 s0
                 3) Live CFG=4.0 (A8.1) and CFG=9.0 (A8.2) divergence + Keep=0/UI=0 on A03 s0
  - run      : Execute 10 locked slots (A01-A10) x 9 variants (A8.0-A8.8) x 3 seeds = 270 logical outputs.
               Reuses verified R4.2 proposals for A8.0 s0 when available, enforces 10/10 bit-exact parity
               with published R4.2 hashes, uses NO heavy ControlNet RMS hook, shares initial noise tensor
               per (slot, seed), deduplicates GPU metrics by pixel hash, and logs per-zone K/L/R metrics.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.config import load_config
from geocera.experimental.round7 import compute_original_cloud_structure
from geocera.experimental.round8 import build_sky_inpaint_mask, compute_nonsky_and_boundary_metrics
from geocera.experimental.round8_1 import (
    IndependentOvercastCLIP,
    R81_ALGORITHM_VERSION,
    R81_PROMPTS,
    R81_VARIANTS,
    compute_overcast_and_zone_metrics,
    derive_round8_1_seeds,
    load_round8_1_config,
    resolve_r81_variant_diffusion,
    round8_1_proposal_key,
)
from geocera.generation.color import reference
from geocera.generation.composite import light_aware_composite
from geocera.generation.policy import INPAINT, KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.generation.strength import strength_maps
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.diffusion import (
    clamp_differential,
    differential_schedule_steps,
    load_inpainting,
    prepare_differential_inputs,
    scheduler_metadata,
)
from geocera.models.embedding import unit_vectors
from geocera.models.shared_runtime import LockedModels
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from qualitative_b3 import grid_energy, road_stats
from refinement_round7 import (
    _extract_grid_road_scalars,
    _find_cached_proposal,
    _load_r42_reference_hashes,
    _load_sample_rows,
    _prepare_shared_seed_state,
    _save_cached_proposal,
)


def _encode_prompt_once(pipe: Any, diffusion: dict[str, Any], condition: dict[str, Any]):
    import torch

    prompt = " ".join([diffusion["prefix"], condition["prompt"], diffusion["suffix"]])
    texts = [diffusion["negative"], prompt]
    lengths = [len(ids) for ids in pipe.tokenizer(texts, truncation=False).input_ids]
    if max(lengths) > diffusion["token_limit"]:
        raise ValueError(f"Prompt exceeds configured token limit {diffusion['token_limit']}: {lengths}")
    input_ids = pipe.tokenizer(
        texts, padding="max_length", max_length=diffusion["token_limit"], return_tensors="pt"
    ).input_ids.to("cuda")
    with torch.inference_mode():
        text_embeds = pipe.text_encoder(input_ids)[0]
    return text_embeds, lengths


def _denoise_fast_from_shared_state(
    pipe: Any,
    shared: dict[str, Any],
    inputs: Any,
    settings: dict[str, Any],
    condition: dict[str, Any],
    text_embeds: Any,
    token_lengths: list[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run core R4.2 Differential Diffusion from precomputed shared (slot, seed) state
    and pre-encoded text embeddings (NO heavy ControlNet RMS diagnostic hook)."""
    import torch

    height, width = shared["height"], shared["width"]
    active = shared["active"]
    observations: dict[str, Any] = {
        "differential": True,
        "s_top": shared["s_top"],
        "cfg": float(condition["cfg"]),
        "depth_scale": float(condition["depth_scale"]),
    }
    if not active:
        return inputs.rgb.astype(np.float32) / 255, {
            **observations,
            "active_steps": 0,
            "token_lengths": token_lengths,
            "padded_size": [width, height],
        }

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
                    sample, t, encoder_hidden_states=text_embeds, controlnet_cond=shared["control_image"],
                    conditioning_scale=condition["depth_scale"], guess_mode=False, return_dict=False,
                )
                net_input = torch.cat((sample, shared["inpaint_conditions"].half()), dim=1)
                estimate = pipe.unet(
                    net_input, t, encoder_hidden_states=text_embeds, down_block_additional_residuals=residuals,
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
        "token_lengths": token_lengths,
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

    r81_cfg = load_round8_1_config(args.r81_config)
    r42 = load_config(args.r42_config).scientific
    idx = json.loads(args.model_index.read_text(encoding="utf-8"))
    entry = idx["inpainting"]
    inp_path = entry if isinstance(entry, str) else entry["path"]
    tok = CLIPTokenizer.from_pretrained(inp_path, subfolder="tokenizer", local_files_only=True)
    limit = int(r42["diffusion"]["token_limit"])

    rep_variant_for_prompt = {"P0": "A8.0", "P1": "A8.4", "P2": "A8.7"}
    results = {}
    all_ok = True
    for pid in R81_PROMPTS:
        v = rep_variant_for_prompt[pid]
        _, _, pos, neg, _ = resolve_r81_variant_diffusion(r42, r81_cfg, v)
        p_ids = tok(pos, truncation=False).input_ids
        n_ids = tok(neg, truncation=False).input_ids
        ok = len(p_ids) <= limit and len(n_ids) <= limit
        all_ok = all_ok and ok
        results[pid] = {
            "prompt_name": r81_cfg["prompts"][pid]["name"],
            "positive_tokens": len(p_ids),
            "negative_tokens": len(n_ids),
            "token_limit": limit,
            "within_limit": ok,
            "resolved_positive": pos,
            "resolved_negative": neg,
        }
        print(f"[tokens] {pid} ({v}): pos={len(p_ids)}/{limit}, neg={len(n_ids)}/{limit}, ok={ok}", flush=True)

    sc_entry = idx["streetclip"]
    sc_path = sc_entry if isinstance(sc_entry, str) else sc_entry["path"]
    sc_tok = CLIPTokenizer.from_pretrained(sc_path, local_files_only=True)
    eval_tok = {}
    for gname in ("overcast_natural", "sunny_clear", "artificial_overcast"):
        plist = r81_cfg["overcast_evaluation"]["independent_clip_prompts"][gname]
        lens = [len(sc_tok(p, truncation=False).input_ids) for p in plist]
        eval_tok[gname] = {"lengths": lens, "max": max(lens), "within_77": max(lens) <= 77}
        all_ok = all_ok and (max(lens) <= 77)
        print(f"[eval-tokens] {gname}: lengths={lens}", flush=True)

    payload = {
        "all_within_limit": all_ok,
        "sd15_prompts": results,
        "streetclip_eval_prompts": eval_tok,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "token-check.json", [json.dumps(payload, indent=2).encode("utf-8") + b"\n"])
    if not all_ok:
        raise RuntimeError("One or more Round 8.1 prompts exceeded SD1.5/CLIP 77-token limit!")
    print("[tokens] ALL PROMPTS WITHIN 77-TOKEN LIMIT (truncation=False)!", flush=True)


def cmd_protocol(args: argparse.Namespace) -> None:
    r81_cfg = load_round8_1_config(args.r81_config)
    r42 = load_config(args.r42_config).scientific
    sample_rows = _load_sample_rows(args.sample, r81_cfg["slots"])
    seed_manifest = derive_round8_1_seeds(sample_rows, r81_cfg)
    r42_hashes_all = _load_r42_reference_hashes(args.parity_csv)
    r42_hashes = {sid: r42_hashes_all[sid] for sid in r81_cfg["slots"]}

    token_check_path = args.out / "token-check.json"
    token_check = json.loads(token_check_path.read_text(encoding="utf-8")) if token_check_path.exists() else None

    resolved_variants = {}
    for v in R81_VARIANTS:
        diff, cond, pos, neg, vspec = resolve_r81_variant_diffusion(r42, r81_cfg, v)
        resolved_variants[v] = {
            **vspec,
            "depth_scale": float(cond["depth_scale"]),
            "gain": float(cond["gain"]),
            "resolved_positive": pos,
            "resolved_negative": neg,
            "steps": diff["steps"],
        }

    protocol = {
        "experiment_id": r81_cfg["experiment_id"],
        "algorithm_version": R81_ALGORITHM_VERSION,
        "locked_before_generation": True,
        "slots": r81_cfg["slots"],
        "n_slots": len(r81_cfg["slots"]),
        "n_variants": len(R81_VARIANTS),
        "n_replicates": len(r81_cfg["seeds"]["replicates"]),
        "total_logical_outputs": len(r81_cfg["slots"]) * len(R81_VARIANTS) * len(r81_cfg["seeds"]["replicates"]),
        "fixed_r42_condition_a": r81_cfg["fixed_r42_condition_a"],
        "prompts": r81_cfg["prompts"],
        "variants": resolved_variants,
        "overcast_evaluation": r81_cfg["overcast_evaluation"],
        "token_check": token_check,
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round8_1_experimental.json": file_checksum(args.r81_config),
            "sample.jsonl": file_checksum(args.sample),
            "parity_per_slot_csv": file_checksum(args.parity_csv),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
        },
        "r42_reference_pixel_hashes": r42_hashes,
        "seed_manifest_sha256": digest(canonical_bytes(seed_manifest)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "seed-manifest.json", [json.dumps(seed_manifest, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[protocol] Locked Round 8.1 protocol ({protocol['total_logical_outputs']} logical outputs, "
        f"seed_sha={protocol['seed_manifest_sha256'][:12]})",
        flush=True,
    )


def cmd_smoke(args: argparse.Namespace) -> None:
    """Fresh live GPU smoke checks BEFORE full matrix execution."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    r81_cfg = load_round8_1_config(args.r81_config)
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()
    data = LockedSources(args)
    rows = {r["sample_id"]: r for r in _load_sample_rows(args.sample, r81_cfg["slots"])}
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    diff_assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = load_inpainting(diff_assets.assets.paths, r42["diffusion"]["scheduler"])

    prompt_embeds: dict[str, tuple[Any, list[int]]] = {}
    for pid, rep_v in (("P0", "A8.0"), ("P1", "A8.4"), ("P2", "A8.7")):
        diff_p, cond_p, _, _, _ = resolve_r81_variant_diffusion(r42, r81_cfg, rep_v)
        prompt_embeds[pid] = _encode_prompt_once(pipe, diff_p, cond_p)

    smoke_cases = [
        ("A01", "A8.0", True,  "Fresh live A8.0 (P0, CFG=6.5) bit-exact parity with R4.2 on A01 s0"),
        ("A03", "A8.0", True,  "Fresh live A8.0 (P0, CFG=6.5) bit-exact parity with R4.2 on A03 s0 (harsh shadows)"),
        ("A04", "A8.0", True,  "Fresh live A8.0 (P0, CFG=6.5) bit-exact parity with R4.2 on A04 s0 (24 active steps)"),
        ("A05", "A8.0", True,  "Fresh live A8.0 (P0, CFG=6.5) bit-exact parity with R4.2 on A05 s0"),
        ("A03", "A8.1", False, "Fresh live CFG=4.0 (P0) divergence & Keep/UI check on A03 s0"),
        ("A03", "A8.2", False, "Fresh live CFG=9.0 (P0) divergence & Keep/UI check on A03 s0"),
        ("A03", "A8.4", False, "Fresh live P1 Cloud Coverage (CFG=6.5) divergence & Keep/UI check on A03 s0"),
        ("A03", "A8.7", False, "Fresh live P2 Diffuse Illumination (CFG=6.5) divergence & Keep/UI check on A03 s0"),
    ]

    results = []
    slot_cache: dict[str, dict[str, Any]] = {}
    for sid, variant, expect_r42, desc in smoke_cases:
        if sid not in slot_cache:
            row = rows[sid]
            rgb, regions, masks, protected, ui = data.source(row["source_id"])
            raw_depth = data.depth(row["source_id"])
            caps = permissions(regions, masks, protected, "B3", "A")
            owners = light_owners(regions, masks, caps, "B3", "A")
            ref_t = reference(rgb, row["gain"], ui)
            _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "A", r42["generation"])
            norm_d, _, _ = normalize_depth(raw_depth, r42["metrics"]["depth_percentiles"])
            inputs, padded_s = prepare_differential_inputs(ref_t, smoothed_s, np.repeat(norm_d[..., None], 3, axis=2))
            shared = _prepare_shared_seed_state(pipe, inputs, padded_s, r42["diffusion"]["steps"], int(row["noise_seed"]))
            slot_cache[sid] = {
                "rgb": rgb, "ref_t": ref_t, "caps": caps, "owners": owners,
                "regions": regions, "masks": masks, "ui": ui,
                "inputs": inputs, "shared": shared,
            }

        sc = slot_cache[sid]
        diff_cfg, cond_cfg, _, _, vspec = resolve_r81_variant_diffusion(r42, r81_cfg, variant)
        text_embeds, tok_lens = prompt_embeds[vspec["prompt_id"]]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        raw_prop, obs = _denoise_fast_from_shared_state(
            pipe, sc["shared"], sc["inputs"], diff_cfg, cond_cfg, text_embeds, tok_lens,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_vram = int(torch.cuda.max_memory_allocated())
        proposal = raw_prop[:sc["rgb"].shape[0], :sc["rgb"].shape[1]].astype(np.float32)
        syn, _ = light_aware_composite(
            sc["ref_t"], proposal, sc["caps"], sc["owners"], r42,
            regions=sc["regions"], masks=sc["masks"],
            grid_feather_radius=r42["generation"]["grid_feather_px"],
        )
        keep_err = int(np.abs(syn[sc["caps"] == KEEP].astype(np.int16) - sc["ref_t"][sc["caps"] == KEEP]).max(initial=0))
        ui_err = int(np.abs(syn[sc["ui"]].astype(np.int16) - sc["rgb"][sc["ui"]]).max(initial=0))
        out_pix = pixel_hash(syn)
        r42_pix = r42_hashes[sid]
        bit_exact = (out_pix == r42_pix)

        if keep_err != 0 or ui_err != 0:
            raise RuntimeError(f"Smoke invariant failed on {sid} {variant}: keep={keep_err}, ui={ui_err}")
        if expect_r42 and not bit_exact:
            raise RuntimeError(f"Smoke bit-exact parity FAILED on {sid} {variant}: {out_pix} != {r42_pix}")
        if (not expect_r42) and bit_exact:
            raise RuntimeError(f"Smoke variant {variant} had ZERO effect on {sid}!")

        results.append({
            "sample_id": sid, "variant": variant, "prompt_id": vspec["prompt_id"], "cfg": float(vspec["cfg"]),
            "description": desc, "expect_r42_parity": expect_r42, "bit_exact_with_r42": bit_exact,
            "output_pixel_hash": out_pix, "r42_pixel_hash": r42_pix,
            "keep_error": keep_err, "ui_error": ui_err,
            "active_steps": int(obs["active_steps"]), "token_lengths": obs["token_lengths"],
            "runtime_seconds": dt, "peak_vram_bytes": peak_vram,
        })
        print(
            f"[smoke] {sid} {variant} ({vspec['prompt_id']}, CFG={vspec['cfg']}): "
            f"parity={bit_exact} (expect={expect_r42}) keep={keep_err} ui={ui_err} t={dt:.2f}s",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(
        args.out / "smoke-verification.json",
        [json.dumps({"job_id": worker["job_id"], "all_passed": True, "cases": results}, indent=2).encode("utf-8") + b"\n"],
    )
    print(f"[smoke] ALL {len(results)} GPU SMOKE VERIFICATIONS PASSED!", flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    r81_cfg = load_round8_1_config(args.r81_config)
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()

    data = LockedSources(args)
    all_rows = _load_sample_rows(args.sample, r81_cfg["slots"])
    seed_manifest_path = args.out / "seed-manifest.json"
    if seed_manifest_path.exists():
        seed_manifest = json.loads(seed_manifest_path.read_text(encoding="utf-8"))
    else:
        seed_manifest = derive_round8_1_seeds(all_rows, r81_cfg)
    seeds_by_slot: dict[str, list[dict[str, Any]]] = {}
    for entry in seed_manifest:
        seeds_by_slot.setdefault(entry["sample_id"], []).append(entry)

    selected_ids = (
        [s.strip() for s in args.slots.split(",") if s.strip()]
        if args.slots else list(r81_cfg["slots"])
    )
    rows = [r for r in all_rows if r["sample_id"] in set(selected_ids)]
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    r81_prop_dir = args.out / "proposals"
    r81_prop_dir.mkdir(parents=True, exist_ok=True)
    readonly_prop_dirs = [Path(p) for p in args.r42_proposal_dirs.split(":") if p.strip()]
    search_prop_dirs = [r81_prop_dir, *readonly_prop_dirs]

    resolved_variants = {v: resolve_r81_variant_diffusion(r42, r81_cfg, v) for v in R81_VARIANTS}

    # Phase A: Diffusion Generation (NO ControlNet RMS diagnostic hook)
    print(f"[run] Starting Phase A (Diffusion) for slots={selected_ids} on job={worker['job_id']}", flush=True)
    diff_assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = load_inpainting(diff_assets.assets.paths, r42["diffusion"]["scheduler"])

    prompt_embeds: dict[str, tuple[Any, list[int]]] = {}
    for pid, rep_v in (("P0", "A8.0"), ("P1", "A8.4"), ("P2", "A8.7")):
        diff_p, cond_p, _, _, _ = resolved_variants[rep_v]
        prompt_embeds[pid] = _encode_prompt_once(pipe, diff_p, cond_p)

    thresholds = r81_cfg["overcast_evaluation"]["cielab_thresholds"]
    slot_meta_map: dict[str, dict[str, Any]] = {}
    total_new_diff = 0
    total_reused_r42 = 0
    total_reused_r81 = 0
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
            raise ValueError(f"Expected 1536x662, got {shape[1]}x{shape[0]} on {sid}")

        caps = permissions(regions, masks, protected, "B3", "A")
        owners = light_owners(regions, masks, caps, "B3", "A")
        ref_t = reference(rgb, row["gain"], ui)
        _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "A", r42["generation"])
        s_hash = digest(smoothed_s.tobytes())
        base_hash = pixel_hash(ref_t)

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_all, m_sky = build_sky_inpaint_mask(objects, labels, caps, ui)
        cloud_idx = [i for i, lbl in enumerate(labels) if lbl == "cloud"]
        road_idx = [i for i, lbl in enumerate(labels) if lbl == "road"]
        cloud_mask = objects[cloud_idx].any(axis=0) if cloud_idx else np.zeros(shape, dtype=bool)
        road_mask = (objects[road_idx].any(axis=0) if road_idx else np.zeros(shape, dtype=bool)) & ~ui

        atomic_write(slot_dir / "original.png", [png_bytes(rgb)])
        atomic_write(slot_dir / "T.png", [png_bytes(ref_t)])
        atomic_write(slot_dir / "permissions.png", [png_bytes(np.repeat(caps[..., None], 3, axis=2))])
        np.save(slot_dir / "strength.npy", smoothed_s.astype(np.float32))
        np.save(slot_dir / "m_sky.npy", m_sky.astype(np.uint8))

        norm_d, _, _ = normalize_depth(raw_depth, r42["metrics"]["depth_percentiles"])
        inputs, padded_s = prepare_differential_inputs(ref_t, smoothed_s, np.repeat(norm_d[..., None], 3, axis=2))

        _, _, pix_thresholds = differential_schedule_steps(smoothed_s, r42["diffusion"]["steps"])
        inpaint_px = int(np.count_nonzero(caps == INPAINT))
        inpaint_mean_steps = (
            sum(int(np.count_nonzero(smoothed_s >= thr - 1e-6)) for thr in pix_thresholds) / inpaint_px
            if inpaint_px else 0.0
        )
        sky_strength_mean = float(smoothed_s[m_sky].mean()) if m_sky.any() else None

        # Reference Original X and Exposure T overcast/zone stats
        orig_overcast = compute_overcast_and_zone_metrics(rgb, ref_t, sky_all, m_sky, caps, ui, thresholds)
        ref_t_overcast = compute_overcast_and_zone_metrics(ref_t, ref_t, sky_all, m_sky, caps, ui, thresholds)

        runs_for_slot: list[dict[str, Any]] = []
        for s_entry in sorted(seeds_by_slot[sid], key=lambda x: int(x["replicate"])):
            rep = int(s_entry["replicate"])
            seed = int(s_entry["noise_seed"])
            shared = _prepare_shared_seed_state(pipe, inputs, padded_s, r42["diffusion"]["steps"], seed)
            noise_sha = shared["noise_sha256"]

            for variant in R81_VARIANTS:
                diff_cfg, cond_cfg, full_pos, full_neg, vspec = resolved_variants[variant]
                text_embeds, tok_lens = prompt_embeds[vspec["prompt_id"]]
                p_key, deps, is_r42_equiv = round8_1_proposal_key(
                    r42_science=r42,
                    diffusion=diff_cfg,
                    condition_cfg=cond_cfg,
                    full_positive=full_pos,
                    full_negative=full_neg,
                    strength_map_hash=s_hash,
                    executed_condition="A",
                    gain=float(row["gain"]),
                    noise_seed=seed,
                    depth_sha256=row["depth_sha256"],
                    base_pixel_hash=base_hash,
                    model_lock_hash=data.model_hash,
                )

                cached = _find_cached_proposal(p_key, search_prop_dirs)
                if cached is not None:
                    proposal, obs, prop_sha, hit_dir = cached
                    if str(r81_prop_dir) == hit_dir:
                        cache_kind = "reused_r81"
                        total_reused_r81 += 1
                    else:
                        cache_kind = "reused_r42"
                        total_reused_r42 += 1
                    dt = 0.0
                    peak_vram = 0
                else:
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    raw_prop, obs = _denoise_fast_from_shared_state(
                        pipe, shared, inputs, diff_cfg, cond_cfg, text_embeds, tok_lens,
                    )
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    peak_vram = int(torch.cuda.max_memory_allocated())
                    proposal = raw_prop[:shape[0], :shape[1]].astype(np.float32)
                    prop_sha = _save_cached_proposal(r81_prop_dir, p_key, proposal, obs, deps)
                    cache_kind = "new_diffusion"
                    total_new_diff += 1
                    total_diff_seconds += dt
                    max_diff_peak_vram = max(max_diff_peak_vram, peak_vram)

                syn, _ = light_aware_composite(
                    ref_t, proposal, caps, owners, r42,
                    regions=regions, masks=masks,
                    grid_feather_radius=r42["generation"]["grid_feather_px"],
                )
                keep_err = int(np.abs(syn[caps == KEEP].astype(np.int16) - ref_t[caps == KEEP]).max(initial=0))
                ui_err = int(np.abs(syn[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                if keep_err != 0 or ui_err != 0:
                    raise RuntimeError(f"Hard invariant violated on {sid} {variant} s{rep}: keep={keep_err} ui={ui_err}")

                out_pix = pixel_hash(syn)
                out_png_path = slot_dir / f"{variant}_s{rep}.png"
                atomic_write(out_png_path, [png_bytes(syn)])

                r42_parity = (out_pix == r42_hashes[sid]) if (variant == "A8.0" and rep == 0) else None
                if variant == "A8.0" and rep == 0 and not r42_parity:
                    raise RuntimeError(
                        f"A8.0 s0 bit-exact parity FAILED on {sid}: got {out_pix}, expected {r42_hashes[sid]}"
                    )

                ov_m = compute_overcast_and_zone_metrics(syn, ref_t, sky_all, m_sky, caps, ui, thresholds)
                ns_m = compute_nonsky_and_boundary_metrics(syn, ref_t, sky_all, ui, band_px=6)
                prop_u8 = np.clip(np.round(proposal * 255.0), 0, 255).astype(np.uint8)
                photos_diag = {"original": rgb, "T": ref_t, "proposal": prop_u8, "B3": syn}
                g_raw = grid_energy(photos_diag, caps, owners, regions, masks, r42["evidence"]["grid"])
                r_raw = road_stats(photos_diag, caps, road_mask)
                gr_m = _extract_grid_road_scalars(g_raw, r_raw)

                runs_for_slot.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "group": row["group"],
                    "variant": variant,
                    "prompt_id": vspec["prompt_id"],
                    "cfg": float(vspec["cfg"]),
                    "depth_scale": float(cond_cfg["depth_scale"]),
                    "replicate": rep,
                    "noise_seed": seed,
                    "noise_sha256": noise_sha,
                    "proposal_key": p_key,
                    "proposal_sha256": prop_sha,
                    "cache_kind": cache_kind,
                    "is_r42_equiv_key": is_r42_equiv,
                    "r42_s0_parity_bit_exact": r42_parity,
                    "output_pixel_hash": out_pix,
                    "output_png": str(out_png_path),
                    "keep_pixel_error": keep_err,
                    "ui_pixel_error": ui_err,
                    "latent_active_steps": int(obs.get("active_steps", shared["active"])),
                    "token_lengths": obs.get("token_lengths", tok_lens),
                    "diffusion_runtime_seconds": float(dt),
                    "diffusion_peak_vram_bytes": int(peak_vram),
                    **ov_m,
                    **ns_m,
                    **gr_m,
                })

            print(
                f"[diff] {sid} s{rep} complete (9 variants, noise={noise_sha[:10]}, "
                f"new={total_new_diff}, r42_reuse={total_reused_r42}, r81_reuse={total_reused_r81})",
                flush=True,
            )

        orig_cloud = compute_original_cloud_structure(rgb, sky_all, cloud_mask, ui)
        slot_meta_map[sid] = {
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "group": row["group"],
            "gain": float(row["gain"]),
            "has_editable_sky": bool(m_sky.any()),
            "m_sky_fraction": float(m_sky.sum() / max(1, int((~ui).sum()))),
            "sky_strength_mean": sky_strength_mean,
            "inpaint_mean_steps": float(inpaint_mean_steps),
            "r42_expected_pixel_hash": r42_hashes[sid],
            "orig_cloud": orig_cloud,
            "orig_overcast": orig_overcast,
            "ref_t_overcast": ref_t_overcast,
            "runs": runs_for_slot,
        }

    del pipe
    torch.cuda.empty_cache()

    # Phase B: GPU Metrics (LPIPS, DINOv3, Depth Consistency, Independent StreetCLIP) with pixel-hash dedup
    print(f"[run] Starting Phase B (GPU Metrics) for slots={selected_ids}", flush=True)
    metric_models = Models(SimpleNamespace(
        config=args.config,
        model_index=args.metric_model_index,
        model_lock=args.model_lock,
        torch_index=args.torch_index,
    ))
    sc_assets = LockedModels(data.config, args.model_index, args.model_lock, ["streetclip"])
    clip_scorer = IndependentOvercastCLIP(
        sc_assets, data.config.scientific, r81_cfg["overcast_evaluation"]["independent_clip_prompts"],
    )

    torch.cuda.reset_peak_memory_stats()
    t_m0 = time.perf_counter()
    unique_gpu_scored = 0
    dedup_hits = 0

    for row in rows:
        sid = row["sample_id"]
        meta = slot_meta_map[sid]
        slot_dir = args.out / "slots" / sid
        shape = (662, 1536)
        rgb = read_png(slot_dir / "original.png", shape)
        ref_t = read_png(slot_dir / "T.png", shape)
        raw_depth = data.depth(row["source_id"])

        _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][row["source_id"]])
        orig_dino = unit_vectors(emb_arrays["cls"])

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_all_no_ui, _ = build_sky_inpaint_mask(objects, labels, np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=bool))

        # Score Original X and Exposure T with StreetCLIP as reference anchors
        meta["orig_clip"] = clip_scorer.score_image(rgb)
        meta["ref_t_clip"] = clip_scorer.score_image(ref_t)

        lp_orig = metric_models.lpips_input(rgb)
        lp_t = metric_models.lpips_input(ref_t)

        # Deduplicate unique output images within this slot by pixel hash
        unique_by_hash: dict[str, dict[str, Any]] = {}
        img_by_hash: dict[str, np.ndarray] = {}
        lp_by_hash: dict[str, Any] = {}
        for r in meta["runs"]:
            h = r["output_pixel_hash"]
            if h not in img_by_hash:
                img_by_hash[h] = read_png(Path(r["output_png"]), shape)
                lp_by_hash[h] = metric_models.lpips_input(img_by_hash[h])

        for r in meta["runs"]:
            h = r["output_pixel_hash"]
            if h in unique_by_hash:
                dedup_hits += 1
                m_res = unique_by_hash[h]
            else:
                syn = img_by_hash[h]
                lp_syn = lp_by_hash[h]
                dino_cos = float(np.clip(orig_dino @ unit_vectors(metric_models.dino([syn])[0]), -1.0, 1.0))
                lp_x = float(metric_models.distance(lp_orig, lp_syn))
                lp_tr = float(metric_models.distance(lp_t, lp_syn))
                v_depth, _ = metric_models.depth(syn)
                d_val, d_reason = depth_consistency(
                    raw_depth, v_depth, ~sky_all_no_ui, r42["metrics"]["depth_percentiles"]
                )
                clip_res = clip_scorer.score_image(syn)
                m_res = {
                    "lpips_original": lp_x,
                    "lpips_T": lp_tr,
                    "dino_cosine": dino_cos,
                    "depth_consistency": float(d_val) if d_val is not None else None,
                    "depth_na_reason": d_reason,
                    **clip_res,
                }
                unique_by_hash[h] = m_res
                unique_gpu_scored += 1
            r.update(m_res)

        # Paired LPIPS vs A8.0 same seed
        a80_by_rep = {r["replicate"]: r for r in meta["runs"] if r["variant"] == "A8.0"}
        lpips_pair_cache: dict[tuple[str, str], float] = {}
        for r in meta["runs"]:
            base_r = a80_by_rep[r["replicate"]]
            h_var = r["output_pixel_hash"]
            h_base = base_r["output_pixel_hash"]
            if h_var == h_base:
                r["lpips_vs_a80_same_seed"] = 0.0
            else:
                pk = (min(h_var, h_base), max(h_var, h_base))
                if pk not in lpips_pair_cache:
                    lpips_pair_cache[pk] = float(metric_models.distance(lp_by_hash[h_base], lp_by_hash[h_var]))
                r["lpips_vs_a80_same_seed"] = lpips_pair_cache[pk]

        atomic_write(slot_dir / "slot-results.json", [json.dumps(meta, indent=2).encode("utf-8") + b"\n"])
        print(f"[metrics] {sid} complete ({len(unique_by_hash)} unique hashes / {len(meta['runs'])} runs)", flush=True)

    torch.cuda.synchronize()
    metrics_seconds = time.perf_counter() - t_m0
    metrics_peak_vram = int(torch.cuda.max_memory_allocated())

    shard_tag = "_".join(selected_ids)
    shard_stats = {
        "job_id": worker["job_id"],
        "slots": selected_ids,
        "new_diffusion_runs": total_new_diff,
        "reused_r42_proposals": total_reused_r42,
        "reused_r81_proposals": total_reused_r81,
        "diffusion_compute_seconds": total_diff_seconds,
        "diffusion_peak_vram_bytes": max_diff_peak_vram,
        "metrics_compute_seconds": metrics_seconds,
        "metrics_peak_vram_bytes": metrics_peak_vram,
        "unique_gpu_images_scored": unique_gpu_scored,
        "metric_dedup_hits": dedup_hits,
    }
    atomic_write(args.out / f"shard-stats-{shard_tag}.json", [json.dumps(shard_stats, indent=2).encode("utf-8") + b"\n"])
    print(f"[run] Shard {shard_tag} DONE: {json.dumps(shard_stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 8.1 Overcast Prompt x CFG Sensitivity & Seed Robustness runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("tokens")
    p_tok.add_argument("--r81-config", type=Path, required=True)
    p_tok.add_argument("--r42-config", type=Path, required=True)
    p_tok.add_argument("--model-index", type=Path, required=True)
    p_tok.add_argument("--out", type=Path, required=True)

    p_prot = sub.add_parser("protocol")
    p_prot.add_argument("--r81-config", type=Path, required=True)
    p_prot.add_argument("--config", type=Path, required=True)
    p_prot.add_argument("--r42-config", type=Path, required=True)
    p_prot.add_argument("--sample", type=Path, required=True)
    p_prot.add_argument("--parity-csv", type=Path, required=True)
    p_prot.add_argument("--model-lock", type=Path, required=True)
    p_prot.add_argument("--shared-sha256", type=str, required=True)
    p_prot.add_argument("--out", type=Path, required=True)

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--r81-config", type=Path, required=True)
    p_smoke.add_argument("--config", type=Path, required=True)
    p_smoke.add_argument("--r42-config", type=Path, required=True)
    p_smoke.add_argument("--stage0", type=Path, required=True)
    p_smoke.add_argument("--dataset", type=Path, required=True)
    p_smoke.add_argument("--shared-manifest", type=Path, required=True)
    p_smoke.add_argument("--shared-sha256", type=str, required=True)
    p_smoke.add_argument("--model-lock", type=Path, required=True)
    p_smoke.add_argument("--model-index", type=Path, required=True)
    p_smoke.add_argument("--sample", type=Path, required=True)
    p_smoke.add_argument("--parity-csv", type=Path, required=True)
    p_smoke.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--r81-config", type=Path, required=True)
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
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
