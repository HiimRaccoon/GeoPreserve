"""UIT runner for experimental Phase 5 Round 8: CFG Sensitivity & Spatial ControlNet Conditioning.

Subcommands:
  - protocol : Write immutable protocol-manifest.json and verify locked Round 7 seed-manifest.json
  - smoke    : Live GPU verification BEFORE full matrix:
                 1) Live R8.0 vs R7.2 bit-exact parity on C01, C04, C05, C03 (seed 0)
                 2) Live empty-sky-mask exact identity on C03 s0 (R8.4 & R8.5 vs R8.0, dedup OFF)
                 3) Live spatial modulation ratio check on C01 s0 (R8.4 rho=0.5, R8.5 rho=0.0)
                 4) Diagnostics overhead measurement
  - run      : Execute all 10 variants x 3 seeds on selected slots, reusing verified R7.2 proposals
               for R8.0, deduplicating empty-sky-mask configs on C03/C06 (after smoke verification),
               logging ControlNet residual RMS & (cond-uncond) noise RMS diagnostics, and
               deduplicating GPU metrics by pixel hash + reusing verified Round 7 metrics.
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
from geocera.experimental.round7 import (
    IndependentTwilightCLIP,
    compute_original_cloud_structure,
    compute_twilight_lab_metrics,
    load_round7_config,
)
from geocera.experimental.round8 import (
    R8_ALGORITHM_VERSION,
    R8_VARIANTS,
    build_sky_inpaint_mask,
    compute_cfg_noise_diagnostics,
    compute_nonsky_and_boundary_metrics,
    load_round8_config,
    modulate_controlnet_residuals,
    pad_mask_to_8,
    resolve_r8_variant_diffusion,
    round8_proposal_key,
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
from refinement_round7 import (
    _extract_grid_road_scalars,
    _find_cached_proposal,
    _load_sample_rows,
    _prepare_shared_seed_state,
    _save_cached_proposal,
)


def _load_r7_reference(r7_results_json: Path) -> tuple[dict[tuple[str, int], str], dict[str, dict[str, Any]], dict[str, str]]:
    """Return:
      - r72_hashes[(sample_id, replicate)] -> R7.2 output_pixel_hash
      - metric_cache[output_pixel_hash]    -> verified GPU metric dict from Round 7
      - r42_hashes[sample_id]              -> R4.2 published output_pixel_hash
    """
    slots = json.loads(r7_results_json.read_text(encoding="utf-8"))
    r72_hashes: dict[tuple[str, int], str] = {}
    metric_cache: dict[str, dict[str, Any]] = {}
    r42_hashes: dict[str, str] = {}
    for s in slots:
        sid = s["sample_id"]
        r42_hashes[sid] = s["r42_expected_pixel_hash"]
        for r in s["runs"]:
            h = r["output_pixel_hash"]
            if r["variant"] == "R7.2":
                r72_hashes[(sid, int(r["replicate"]))] = h
            if h not in metric_cache:
                metric_cache[h] = {
                    "lpips_original": float(r["lpips_original"]),
                    "lpips_T": float(r["lpips_T"]),
                    "dino_cosine": float(r["dino_cosine"]),
                    "depth_consistency": float(r["depth_consistency"]) if r["depth_consistency"] is not None else None,
                    "depth_na_reason": r.get("depth_na_reason"),
                    "clip_twilight_natural_mean": float(r["clip_twilight_natural_mean"]),
                    "clip_daytime_midday_mean": float(r["clip_daytime_midday_mean"]),
                    "clip_artificial_orange_mean": float(r["clip_artificial_orange_mean"]),
                    "clip_blue_hour_cool_mean": float(r["clip_blue_hour_cool_mean"]),
                    "clip_twilight_minus_day": float(r["clip_twilight_minus_day"]),
                    "clip_natural_minus_artificial": float(r["clip_natural_minus_artificial"]),
                }
    return r72_hashes, metric_cache, r42_hashes


def _summarize_controlnet_diagnostics(
    step_block_diags: list[list[dict[str, Any]]],
    step_cfg_diags: list[dict[str, Any]],
    diag_overhead_seconds: float,
) -> dict[str, Any]:
    """Aggregate per-step x per-block ControlNet & CFG diagnostics into compact summary stats."""
    if not step_block_diags:
        return {"n_steps": 0, "diag_overhead_seconds": float(diag_overhead_seconds)}

    def _mean_nonnull(vals: list[float | None]) -> float | None:
        v = [float(x) for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    n_steps = len(step_block_diags)
    n_blocks = len(step_block_diags[0])
    fields = (
        "pre_sky_uncond", "pre_sky_cond", "post_sky_uncond", "post_sky_cond",
        "pre_nonsky_uncond", "pre_nonsky_cond", "post_nonsky_uncond", "post_nonsky_cond",
    )

    by_block = []
    for b in range(n_blocks):
        bmeta = step_block_diags[0][b]
        rec = {
            "block": bmeta["block"],
            "H": bmeta["H"], "W": bmeta["W"], "C": bmeta["C"],
            "sky_mass": bmeta["sky_mass"], "nonsky_mass": bmeta["nonsky_mass"],
        }
        for fk in fields:
            rec[fk] = _mean_nonnull([step_block_diags[t][b][fk] for t in range(n_steps)])
        by_block.append(rec)

    by_step = []
    for t in range(n_steps):
        rec = {"step_index": t, **step_cfg_diags[t]}
        for fk in fields:
            rec[fk] = _mean_nonnull([step_block_diags[t][b][fk] for b in range(n_blocks)])
        by_step.append(rec)

    overall = {fk: _mean_nonnull([b[fk] for b in by_block]) for fk in fields}
    for ck in ("rms_eps_delta_all", "rms_eps_delta_sky", "rms_eps_delta_nonsky", "rms_eps_uncond", "rms_eps_cond"):
        overall[ck] = _mean_nonnull([s[ck] for s in step_cfg_diags])

    return {
        "n_steps": n_steps,
        "n_blocks": n_blocks,
        "diag_overhead_seconds": float(diag_overhead_seconds),
        "overall": overall,
        "by_block": by_block,
        "by_step": by_step,
    }


def _denoise_spatial_from_shared_state(
    pipe: Any,
    shared: dict[str, Any],
    inputs: Any,
    settings: dict[str, Any],
    condition: dict[str, Any],
    padded_sky_mask_4d: Any,
    mask_has_any: bool,
    rho: float,
    text_embeds: Any,
    token_lengths: list[int],
    record_diagnostics: bool = True,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Run Differential Diffusion with Spatial ControlNet residual modulation & diagnostics."""
    import torch
    import torch.nn.functional as F

    height, width = shared["height"], shared["width"]
    active = shared["active"]
    observations: dict[str, Any] = {
        "differential": True,
        "s_top": shared["s_top"],
        "cfg": float(condition["cfg"]),
        "non_sky_depth_scale": float(condition["depth_scale"]),
        "rho": float(rho),
    }
    if not active:
        return (
            inputs.rgb.astype(np.float32) / 255,
            {**observations, "active_steps": 0, "padded_size": [width, height]},
            {"n_steps": 0, "diag_overhead_seconds": 0.0},
        )

    lat_sky = F.interpolate(padded_sky_mask_4d, size=(height // 8, width // 8), mode="area").clamp(0.0, 1.0)
    lat_sky_sum = float(lat_sky.sum().item())
    lat_nonsky_sum = float((1.0 - lat_sky).sum().item())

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
    step_block_diags: list[list[dict[str, Any]]] = []
    step_cfg_diags: list[dict[str, Any]] = []
    diag_overhead = 0.0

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
                t_d0 = time.perf_counter()
                residuals, middle, blk_diag = modulate_controlnet_residuals(
                    residuals, middle, padded_sky_mask_4d, rho,
                    mask_has_any=mask_has_any, record_diagnostics=record_diagnostics,
                )
                if record_diagnostics and blk_diag is not None:
                    step_block_diags.append(blk_diag)
                    diag_overhead += time.perf_counter() - t_d0

                net_input = torch.cat((sample, shared["inpaint_conditions"].half()), dim=1)
                estimate = pipe.unet(
                    net_input, t, encoder_hidden_states=text_embeds, down_block_additional_residuals=residuals,
                    mid_block_additional_residual=middle, return_dict=False,
                )[0]
                uncond, cond = estimate.float().chunk(2)
                if record_diagnostics:
                    t_d1 = time.perf_counter()
                    step_cfg_diags.append(compute_cfg_noise_diagnostics(uncond, cond, lat_sky, lat_sky_sum, lat_nonsky_sum))
                    diag_overhead += time.perf_counter() - t_d1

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
    diag_summary = _summarize_controlnet_diagnostics(step_block_diags, step_cfg_diags, diag_overhead)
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
    }, diag_summary


def _encode_r72_prompt(pipe: Any, diffusion: dict[str, Any], condition: dict[str, Any]):
    import torch

    prompt = " ".join([diffusion["prefix"], condition["prompt"], diffusion["suffix"]])
    texts = [diffusion["negative"], prompt]
    lengths = [len(ids) for ids in pipe.tokenizer(texts, truncation=False).input_ids]
    if max(lengths) > diffusion["token_limit"]:
        raise ValueError(f"Prompt exceeds configured token limit: {lengths}")
    input_ids = pipe.tokenizer(
        texts, padding="max_length", max_length=diffusion["token_limit"], return_tensors="pt"
    ).input_ids.to("cuda")
    with torch.inference_mode():
        text_embeds = pipe.text_encoder(input_ids)[0]
    return text_embeds, lengths


def cmd_protocol(args: argparse.Namespace) -> None:
    r8_cfg = load_round8_config(args.r8_config)
    r7_cfg = load_round7_config(args.r7_config)
    r42 = load_config(args.r42_config).scientific
    seed_manifest = json.loads(args.r7_seed_manifest.read_text(encoding="utf-8"))
    r72_hashes, _, r42_hashes = _load_r7_reference(args.r7_results_json)

    resolved_variants = {}
    for v in R8_VARIANTS:
        diff, cond, pos, neg, vspec = resolve_r8_variant_diffusion(r42, r8_cfg, v)
        resolved_variants[v] = {
            **vspec,
            "resolved_positive": pos,
            "resolved_negative": neg,
            "steps": diff["steps"],
        }

    protocol = {
        "experiment_id": r8_cfg["experiment_id"],
        "algorithm_version": R8_ALGORITHM_VERSION,
        "locked_before_generation": True,
        "slots": r8_cfg["slots"],
        "n_slots": len(r8_cfg["slots"]),
        "n_variants": len(R8_VARIANTS),
        "n_replicates": len(r8_cfg["replicates"]),
        "total_logical_outputs": len(r8_cfg["slots"]) * len(R8_VARIANTS) * len(r8_cfg["replicates"]),
        "fixed_condition_c": r8_cfg["fixed_condition_c"],
        "variants": resolved_variants,
        "twilight_evaluation_inherited_from_r7": r7_cfg["twilight_evaluation"],
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round7_experimental.json": file_checksum(args.r7_config),
            "configs/round8_experimental.json": file_checksum(args.r8_config),
            "sample.jsonl": file_checksum(args.sample),
            "r7_seed_manifest": file_checksum(args.r7_seed_manifest),
            "r7_results_json": file_checksum(args.r7_results_json),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
        },
        "r72_reference_pixel_hashes": {f"{sid}_s{rep}": h for (sid, rep), h in sorted(r72_hashes.items())},
        "r42_reference_pixel_hashes": r42_hashes,
        "seed_manifest_sha256": digest(canonical_bytes(seed_manifest)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "seed-manifest.json", [json.dumps(seed_manifest, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[protocol] Locked Round 8 protocol ({protocol['total_logical_outputs']} logical outputs, "
        f"seed_sha={protocol['seed_manifest_sha256'][:12]})",
        flush=True,
    )


def cmd_smoke(args: argparse.Namespace) -> None:
    """Live GPU smoke checks BEFORE full matrix execution."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    r8_cfg = load_round8_config(args.r8_config)
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()
    data = LockedSources(args)
    rows = {r["sample_id"]: r for r in _load_sample_rows(args.sample, r8_cfg["slots"])}
    r72_hashes, _, _ = _load_r7_reference(args.r7_results_json)

    diff_assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = load_inpainting(diff_assets.assets.paths, r42["diffusion"]["scheduler"])

    diff0, cond0, _, _, _ = resolve_r8_variant_diffusion(r42, r8_cfg, "R8.0")
    text_embeds, tok_lens = _encode_r72_prompt(pipe, diff0, cond0)

    smoke_cases = [
        # (sample_id, variant, expected_exact_r72_parity, description)
        ("C01", "R8.0", True, "Fresh live R8.0 (rho=1) bit-exact parity with R7.2 on sky-rich slot C01 s0"),
        ("C04", "R8.0", True, "Fresh live R8.0 (rho=1) bit-exact parity with R7.2 on mountain slot C04 s0"),
        ("C05", "R8.0", True, "Fresh live R8.0 (rho=1) bit-exact parity with R7.2 on low-strength sky slot C05 s0"),
        ("C03", "R8.0", True, "Fresh live R8.0 (rho=1) bit-exact parity with R7.2 on no-sky control C03 s0"),
        ("C03", "R8.4", True, "Live empty-sky-mask identity (rho=0.5, dedup OFF) == R7.2 on C03 s0"),
        ("C03", "R8.5", True, "Live empty-sky-mask identity (rho=0.0, dedup OFF) == R7.2 on C03 s0"),
        ("C01", "R8.4", False, "Live spatial modulation (rho=0.5) ratio & Keep/UI check on C01 s0"),
        ("C01", "R8.5", False, "Live spatial modulation (rho=0.0) ratio & Keep/UI check on C01 s0"),
    ]

    results = []
    # Cache per-slot shared state for s0
    slot_cache: dict[str, dict[str, Any]] = {}
    for sid, variant, expect_r72, desc in smoke_cases:
        if sid not in slot_cache:
            row = rows[sid]
            rgb, regions, masks, protected, ui = data.source(row["source_id"])
            raw_depth = data.depth(row["source_id"])
            caps = permissions(regions, masks, protected, "B3", "C")
            owners = light_owners(regions, masks, caps, "B3", "C")
            ref_t = reference(rgb, row["gain"], ui)
            _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "C", r42["generation"])
            norm_d, _, _ = normalize_depth(raw_depth, r42["metrics"]["depth_percentiles"])
            inputs, padded_s = prepare_differential_inputs(ref_t, smoothed_s, np.repeat(norm_d[..., None], 3, axis=2))
            shared = _prepare_shared_seed_state(pipe, inputs, padded_s, r42["diffusion"]["steps"], int(row["noise_seed"]))

            _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
            objects, _ = decode_masks(seg_meta, seg_packed)
            labels = [item["semantic_label"] for item in seg_meta["regions"]]
            _, m_sky = build_sky_inpaint_mask(objects, labels, caps, ui)
            padded_m = pad_mask_to_8(m_sky)
            m_tensor = on_gpu(torch, padded_m)[None, None]
            slot_cache[sid] = {
                "rgb": rgb, "ref_t": ref_t, "caps": caps, "owners": owners,
                "regions": regions, "masks": masks, "ui": ui,
                "inputs": inputs, "shared": shared,
                "m_tensor": m_tensor, "mask_has_any": bool(m_sky.any()),
            }

        sc = slot_cache[sid]
        diff_cfg, cond_cfg, _, _, vspec = resolve_r8_variant_diffusion(r42, r8_cfg, variant)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        raw_prop, obs, diag = _denoise_spatial_from_shared_state(
            pipe, sc["shared"], sc["inputs"], diff_cfg, cond_cfg,
            sc["m_tensor"], sc["mask_has_any"], float(vspec["rho"]),
            text_embeds, tok_lens, record_diagnostics=True,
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
        r72_pix = r72_hashes[(sid, 0)]
        bit_exact = (out_pix == r72_pix)

        if keep_err != 0 or ui_err != 0:
            raise RuntimeError(f"Smoke invariant failed on {sid} {variant}: keep={keep_err}, ui={ui_err}")
        if expect_r72 and not bit_exact:
            raise RuntimeError(f"Smoke bit-exact parity FAILED on {sid} {variant}: {out_pix} != {r72_pix}")
        if (not expect_r72) and bit_exact:
            raise RuntimeError(f"Smoke spatial modulation had ZERO effect on sky-rich {sid} {variant}!")

        ov = diag["overall"]
        sky_ratio = (
            ov["post_sky_cond"] / ov["pre_sky_cond"]
            if ov.get("pre_sky_cond") and ov.get("post_sky_cond") is not None else None
        )
        non_ratio = (
            ov["post_nonsky_cond"] / ov["pre_nonsky_cond"]
            if ov.get("pre_nonsky_cond") and ov.get("post_nonsky_cond") is not None else None
        )
        results.append({
            "sample_id": sid, "variant": variant, "description": desc,
            "expect_r72_parity": expect_r72, "bit_exact_with_r72": bit_exact,
            "output_pixel_hash": out_pix, "r72_pixel_hash": r72_pix,
            "keep_error": keep_err, "ui_error": ui_err,
            "runtime_seconds": dt, "diag_overhead_seconds": diag["diag_overhead_seconds"],
            "peak_vram_bytes": peak_vram,
            "sky_post_over_pre_cond": sky_ratio, "nonsky_post_over_pre_cond": non_ratio,
            "diag_summary": diag,
        })
        print(
            f"[smoke] {sid} {variant}: parity={bit_exact} (expect={expect_r72}) "
            f"sky_ratio={f'{sky_ratio:.4f}' if sky_ratio is not None else 'NA'} "
            f"non_ratio={f'{non_ratio:.4f}' if non_ratio is not None else 'NA'} "
            f"t={dt:.2f}s (diag_ovh={diag['diag_overhead_seconds']:.3f}s)",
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

    r8_cfg = load_round8_config(args.r8_config)
    r7_cfg = load_round7_config(args.r7_config)
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()

    data = LockedSources(args)
    all_rows = _load_sample_rows(args.sample, r8_cfg["slots"])
    seed_manifest = json.loads(args.r7_seed_manifest.read_text(encoding="utf-8"))
    seeds_by_slot: dict[str, list[dict[str, Any]]] = {}
    for entry in seed_manifest:
        seeds_by_slot.setdefault(entry["sample_id"], []).append(entry)

    selected_ids = (
        [s.strip() for s in args.slots.split(",") if s.strip()]
        if args.slots else list(r8_cfg["slots"])
    )
    rows = [r for r in all_rows if r["sample_id"] in set(selected_ids)]
    r72_hashes, r7_metric_cache, r42_hashes = _load_r7_reference(args.r7_results_json)

    # Load smoke diagnostics for R8.0 s0 if available (C01, C04, C05, C03)
    smoke_diag_map: dict[tuple[str, str], dict[str, Any]] = {}
    smoke_path = args.out / "smoke-verification.json"
    if smoke_path.exists():
        for c in json.loads(smoke_path.read_text(encoding="utf-8")).get("cases", []):
            smoke_diag_map[(c["sample_id"], c["variant"])] = c["diag_summary"]

    r8_prop_dir = args.out / "proposals"
    r8_prop_dir.mkdir(parents=True, exist_ok=True)
    r8_diag_cache_dir = args.out / "proposal_diags"
    r8_diag_cache_dir.mkdir(parents=True, exist_ok=True)
    readonly_prop_dirs = [Path(p) for p in args.r7_proposal_dirs.split(":") if p.strip()]
    search_prop_dirs = [r8_prop_dir, *readonly_prop_dirs]

    resolved_variants = {v: resolve_r8_variant_diffusion(r42, r8_cfg, v) for v in R8_VARIANTS}

    # Phase A: Diffusion Generation
    print(f"[run] Starting Phase A (Diffusion) for slots={selected_ids} on job={worker['job_id']}", flush=True)
    diff_assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = load_inpainting(diff_assets.assets.paths, r42["diffusion"]["scheduler"])
    diff0, cond0, _, _, _ = resolved_variants["R8.0"]
    text_embeds, tok_lens = _encode_r72_prompt(pipe, diff0, cond0)

    slot_meta_map: dict[str, dict[str, Any]] = {}
    total_new_diff = 0
    total_reused_r7 = 0
    total_reused_r8_dedup = 0
    total_diff_seconds = 0.0
    total_diag_overhead = 0.0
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

        caps = permissions(regions, masks, protected, "B3", "C")
        owners = light_owners(regions, masks, caps, "B3", "C")
        ref_t = reference(rgb, row["gain"], ui)
        _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "C", r42["generation"])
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

        sky_mask_empty = not bool(m_sky.any())
        sky_mask_hash = digest(np.packbits(m_sky).tobytes())
        padded_m_sky = pad_mask_to_8(m_sky)
        m_sky_4d = on_gpu(torch, padded_m_sky)[None, None]

        # Save immutable slot references
        atomic_write(slot_dir / "original.png", [png_bytes(rgb)])
        atomic_write(slot_dir / "T.png", [png_bytes(ref_t)])
        atomic_write(slot_dir / "permissions.png", [png_bytes(np.repeat(caps[..., None], 3, axis=2))])
        np.save(slot_dir / "strength.npy", smoothed_s.astype(np.float32))
        np.save(slot_dir / "m_sky.npy", m_sky.astype(np.uint8))

        norm_d, _, _ = normalize_depth(raw_depth, r42["metrics"]["depth_percentiles"])
        inputs, padded_s = prepare_differential_inputs(ref_t, smoothed_s, np.repeat(norm_d[..., None], 3, axis=2))

        pix_active, _, pix_thresholds = differential_schedule_steps(smoothed_s, r42["diffusion"]["steps"])
        inpaint_px = int(np.count_nonzero(caps == INPAINT))
        inpaint_mean_steps = (
            sum(int(np.count_nonzero(smoothed_s >= thr - 1e-6)) for thr in pix_thresholds) / inpaint_px
            if inpaint_px else 0.0
        )
        sky_strength_mean = float(smoothed_s[m_sky].mean()) if m_sky.any() else None

        runs_for_slot: list[dict[str, Any]] = []
        diag_records_for_slot: dict[str, Any] = {}

        for s_entry in seeds_by_slot[sid]:
            rep = int(s_entry["replicate"])
            seed_val = int(s_entry["noise_seed"])
            shared = _prepare_shared_seed_state(pipe, inputs, padded_s, r42["diffusion"]["steps"], seed_val)

            for variant in R8_VARIANTS:
                diff_cfg, cond_cfg, full_pos, full_neg, vspec = resolved_variants[variant]
                p_key, p_deps, is_r72_compat = round8_proposal_key(
                    r42_science=r42, diffusion=diff_cfg, condition_cfg=cond_cfg,
                    full_positive=full_pos, full_negative=full_neg,
                    strength_map_hash=s_hash, executed_condition="C",
                    gain=float(row["gain"]), noise_seed=seed_val,
                    depth_sha256=row["depth_sha256"], base_pixel_hash=base_hash,
                    model_lock_hash=data.model_hash, vspec=vspec,
                    sky_mask_hash=sky_mask_hash, sky_mask_empty=sky_mask_empty,
                    allow_empty_mask_dedup=True,
                )

                cached = _find_cached_proposal(p_key, search_prop_dirs)
                t0 = time.perf_counter()
                peak_bytes = 0
                diag_file = r8_diag_cache_dir / f"{p_key}.json"
                if cached is not None:
                    proposal, observed, p_sha, cache_src = cached
                    runtime_s = time.perf_counter() - t0
                    if str(r8_prop_dir) in cache_src:
                        cache_kind = "r8_dedup_cache"
                        total_reused_r8_dedup += 1
                    else:
                        cache_kind = "r7_proposal_cache"
                        total_reused_r7 += 1
                    reused_prop = True
                    if diag_file.exists():
                        cn_diag = json.loads(diag_file.read_text(encoding="utf-8"))
                    elif rep == 0 and (sid, variant) in smoke_diag_map:
                        cn_diag = smoke_diag_map[(sid, variant)]
                    else:
                        cn_diag = None
                else:
                    torch.cuda.reset_peak_memory_stats()
                    raw_prop, observed, cn_diag = _denoise_spatial_from_shared_state(
                        pipe, shared, inputs, diff_cfg, cond_cfg,
                        m_sky_4d, not sky_mask_empty, float(vspec["rho"]),
                        text_embeds, tok_lens, record_diagnostics=True,
                    )
                    torch.cuda.synchronize()
                    peak_bytes = int(torch.cuda.max_memory_allocated())
                    max_diff_peak_vram = max(max_diff_peak_vram, peak_bytes)
                    proposal = raw_prop[:shape[0], :shape[1]].astype(np.float32)
                    p_sha = _save_cached_proposal(r8_prop_dir, p_key, proposal, observed, p_deps)
                    atomic_write(diag_file, [json.dumps(cn_diag).encode("utf-8")])
                    cache_src = "computed_new"
                    cache_kind = "computed_new"
                    reused_prop = False
                    total_new_diff += 1
                    runtime_s = time.perf_counter() - t0
                    total_diff_seconds += runtime_s
                    total_diag_overhead += float(cn_diag.get("diag_overhead_seconds", 0.0))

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
                out_sha = atomic_write(out_path, [png_bytes(syn_rgb)])
                prop_u8 = np.clip(np.round(proposal * 255.0), 0, 255).astype(np.uint8)
                decoded = read_png(out_path, shape)

                keep_err = int(np.abs(decoded[caps == KEEP].astype(np.int16) - ref_t[caps == KEEP]).max(initial=0))
                ui_err = int(np.abs(decoded[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                if keep_err != 0 or ui_err != 0:
                    raise ValueError(f"Hard invariant violated on {sid} {variant} s{rep}: keep={keep_err}, ui={ui_err}")

                out_pix = pixel_hash(decoded)
                r72_parity: bool | None = None
                if variant == "R8.0":
                    expected_r72 = r72_hashes[(sid, rep)]
                    r72_parity = (out_pix == expected_r72)
                    if not r72_parity:
                        raise RuntimeError(
                            f"R8.0 parity MISMATCH with R7.2 on {sid} s{rep}: got {out_pix}, expected {expected_r72}"
                        )

                # R4.2 grid/road diagnostics + Round 7 CIELAB + Round 8 non-sky/boundary metrics
                photos_diag = {"original": rgb, "T": ref_t, "proposal": prop_u8, "B3": decoded}
                g_obj = grid_energy(photos_diag, caps, owners, regions, masks, r42["evidence"]["grid"])
                r_obj = road_stats(photos_diag, caps, road_mask)
                diag_scalars = _extract_grid_road_scalars(g_obj, r_obj)
                lab_m = compute_twilight_lab_metrics(
                    decoded, ref_t, sky_all, m_sky, ui,
                    r7_cfg["twilight_evaluation"]["cielab_thresholds"],
                )
                ns_m = compute_nonsky_and_boundary_metrics(decoded, ref_t, sky_all, ui, band_px=6)

                cn_ov = cn_diag["overall"] if (cn_diag and "overall" in cn_diag) else {}
                if cn_diag is not None:
                    diag_records_for_slot[f"{variant}_s{rep}"] = cn_diag

                runs_for_slot.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "class_id": int(row["class_id"]),
                    "group": row["group"],
                    "executed_condition": "C",
                    "gain": float(row["gain"]),
                    "variant": variant,
                    "cfg": float(vspec["cfg"]),
                    "sky_depth_scale": float(vspec["sky_depth_scale"]),
                    "non_sky_depth_scale": float(vspec["non_sky_depth_scale"]),
                    "rho": float(vspec["rho"]),
                    "spatial_policy": str(vspec["spatial_policy"]),
                    "replicate": rep,
                    "noise_seed": seed_val,
                    "noise_sha256": shared["noise_sha256"],
                    "proposal_key": p_key,
                    "proposal_sha256": p_sha,
                    "reused_proposal": reused_prop,
                    "cache_kind": cache_kind,
                    "output_sha256": out_sha,
                    "output_pixel_hash": out_pix,
                    "r72_parity_bit_exact": r72_parity,
                    "keep_pixel_error": keep_err,
                    "ui_pixel_error": ui_err,
                    "latent_active_steps": int(observed["active_steps"]),
                    "pixel_max_active_steps": int(pix_active),
                    "inpaint_mean_steps": float(inpaint_mean_steps),
                    "diffusion_runtime_seconds": float(runtime_s),
                    "diag_overhead_seconds": float(cn_diag.get("diag_overhead_seconds", 0.0)) if cn_diag else 0.0,
                    "diffusion_peak_vram_bytes": int(peak_bytes),
                    "strength_map_hash": s_hash,
                    "sky_mask_hash": sky_mask_hash,
                    "cn_pre_sky_cond": cn_ov.get("pre_sky_cond"),
                    "cn_post_sky_cond": cn_ov.get("post_sky_cond"),
                    "cn_pre_nonsky_cond": cn_ov.get("pre_nonsky_cond"),
                    "cn_post_nonsky_cond": cn_ov.get("post_nonsky_cond"),
                    "cn_rms_eps_delta_all": cn_ov.get("rms_eps_delta_all"),
                    "cn_rms_eps_delta_sky": cn_ov.get("rms_eps_delta_sky"),
                    "cn_rms_eps_delta_nonsky": cn_ov.get("rms_eps_delta_nonsky"),
                    **diag_scalars,
                    **lab_m,
                    **ns_m,
                })
                b_str = f"{lab_m['sky_b_mean']:+.2f}" if lab_m["sky_b_mean"] is not None else "NA"
                print(
                    f"[r8] {sid} {variant} s{rep}: {cache_kind} parity={r72_parity} "
                    f"sky_b={b_str} t={runtime_s:.1f}s",
                    flush=True,
                )

        orig_cloud = compute_original_cloud_structure(rgb, sky_all, cloud_mask, ui)
        atomic_write(
            slot_dir / "controlnet-diag.json",
            [json.dumps(diag_records_for_slot).encode("utf-8")],
        )
        slot_meta_map[sid] = {
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "class_id": int(row["class_id"]),
            "group": row["group"],
            "gain": float(row["gain"]),
            "width": shape[1],
            "height": shape[0],
            "has_editable_sky": not sky_mask_empty,
            "m_sky_pixels": int(m_sky.sum()),
            "m_sky_fraction": float(m_sky.sum() / max(1, int((~ui).sum()))),
            "sky_strength_mean": sky_strength_mean,
            "strength_map_hash": s_hash,
            "sky_mask_hash": sky_mask_hash,
            "r42_expected_pixel_hash": r42_hashes[sid],
            "orig_cloud_structure": orig_cloud,
            "runs": runs_for_slot,
            "job_id": worker["job_id"],
        }

    del pipe
    torch.cuda.empty_cache()

    # Phase B: Deduplicated GPU Metrics (reusing Round 7 verified metrics + pixel-hash dedup)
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

    unique_gpu_scored = 0
    r7_metric_hits = 0
    r8_dedup_hits = 0

    for row in rows:
        sid = row["sample_id"]
        slot_dir = args.out / "slots" / sid
        meta = slot_meta_map[sid]
        shape = (meta["height"], meta["width"])
        rgb = read_png(slot_dir / "original.png", shape)
        ref_t = read_png(slot_dir / "T.png", shape)
        orig_depth = data.depth(row["source_id"])

        _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][row["source_id"]])
        orig_dino_vec = unit_vectors(emb_arrays["cls"])

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_all, _ = build_sky_inpaint_mask(objects, labels, np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=bool))

        lp_orig = metric_models.lpips_input(rgb)
        lp_t = metric_models.lpips_input(ref_t)
        lp_r80_by_rep: dict[int, Any] = {}
        r80_hash_by_rep: dict[int, str] = {}
        for rep in (0, 1, 2):
            im0 = read_png(slot_dir / f"R8.0_s{rep}" / "synthetic.png", shape)
            lp_r80_by_rep[rep] = metric_models.lpips_input(im0)
            r80_hash_by_rep[rep] = pixel_hash(im0)

        local_cache: dict[str, dict[str, Any]] = {}
        lp_vs_r80_cache: dict[tuple[str, int], float] = {}

        for run_rec in meta["runs"]:
            h = run_rec["output_pixel_hash"]
            rep = int(run_rec["replicate"])
            if h in local_cache:
                cached_m = local_cache[h]
                r8_dedup_hits += 1
            elif h in r7_metric_cache:
                cached_m = r7_metric_cache[h]
                local_cache[h] = cached_m
                r7_metric_hits += 1
            else:
                img = read_png(slot_dir / f"{run_rec['variant']}_s{rep}" / "synthetic.png", shape)
                lp_img = metric_models.lpips_input(img)
                lp_x = float(metric_models.distance(lp_orig, lp_img))
                lp_tr = float(metric_models.distance(lp_t, lp_img))
                dino_cos = float(np.clip(orig_dino_vec @ unit_vectors(metric_models.dino([img])[0]), -1.0, 1.0))
                v_depth, _ = metric_models.depth(img)
                d_val, d_na = depth_consistency(
                    orig_depth, v_depth, ~sky_all, r42["metrics"]["depth_percentiles"]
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
                local_cache[h] = cached_m
                unique_gpu_scored += 1

            # LPIPS vs R8.0 same seed (0 if pixel hash matches R8.0 s{rep}!)
            if h == r80_hash_by_rep[rep]:
                lp_vs_r80 = 0.0
            elif (h, rep) in lp_vs_r80_cache:
                lp_vs_r80 = lp_vs_r80_cache[(h, rep)]
            else:
                img = read_png(slot_dir / f"{run_rec['variant']}_s{rep}" / "synthetic.png", shape)
                lp_vs_r80 = float(metric_models.distance(lp_r80_by_rep[rep], metric_models.lpips_input(img)))
                lp_vs_r80_cache[(h, rep)] = lp_vs_r80

            run_rec.update(cached_m)
            run_rec["lpips_vs_r80_same_seed"] = lp_vs_r80

        atomic_write(slot_dir / "slot-result.json", [json.dumps(meta, indent=2).encode("utf-8") + b"\n"])
        print(
            f"[metrics] {sid} done (gpu_scored={unique_gpu_scored}, r7_hits={r7_metric_hits}, r8_dedup={r8_dedup_hits})",
            flush=True,
        )

    metrics_seconds = time.perf_counter() - t_met0
    metrics_peak_vram = int(torch.cuda.max_memory_allocated())
    shard_tag = "_".join(selected_ids)
    stats = {
        "job_id": worker["job_id"],
        "slots": selected_ids,
        "new_diffusion_runs": total_new_diff,
        "reused_r7_proposals": total_reused_r7,
        "reused_r8_dedup_proposals": total_reused_r8_dedup,
        "diffusion_compute_seconds": total_diff_seconds,
        "diag_overhead_seconds": total_diag_overhead,
        "diffusion_peak_vram_bytes": max_diff_peak_vram,
        "metrics_compute_seconds": metrics_seconds,
        "metrics_peak_vram_bytes": metrics_peak_vram,
        "unique_gpu_images_scored": unique_gpu_scored,
        "r7_metric_cache_hits": r7_metric_hits,
        "r8_metric_dedup_hits": r8_dedup_hits,
    }
    atomic_write(args.out / f"shard-stats-{shard_tag}.json", [json.dumps(stats, indent=2).encode("utf-8") + b"\n"])
    print(f"[run] Shard complete: {json.dumps(stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 8 CFG Sensitivity & Spatial ControlNet runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pro = sub.add_parser("protocol")
    p_pro.add_argument("--r8-config", type=Path, required=True)
    p_pro.add_argument("--r7-config", type=Path, required=True)
    p_pro.add_argument("--config", type=Path, required=True)
    p_pro.add_argument("--r42-config", type=Path, required=True)
    p_pro.add_argument("--sample", type=Path, required=True)
    p_pro.add_argument("--r7-seed-manifest", type=Path, required=True)
    p_pro.add_argument("--r7-results-json", type=Path, required=True)
    p_pro.add_argument("--model-lock", type=Path, required=True)
    p_pro.add_argument("--shared-sha256", type=str, required=True)
    p_pro.add_argument("--out", type=Path, required=True)

    for name in ("smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--r8-config", type=Path, required=True)
        p.add_argument("--r7-config", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--r42-config", type=Path, required=True)
        p.add_argument("--stage0", type=Path, required=True)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--shared-manifest", type=Path, required=True)
        p.add_argument("--shared-sha256", type=str, required=True)
        p.add_argument("--model-lock", type=Path, required=True)
        p.add_argument("--model-index", type=Path, required=True)
        p.add_argument("--sample", type=Path, required=True)
        p.add_argument("--r7-seed-manifest", type=Path, required=True)
        p.add_argument("--r7-results-json", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "run":
            p.add_argument("--metric-model-index", type=Path, required=True)
            p.add_argument("--torch-index", type=Path, required=True)
            p.add_argument("--r7-proposal-dirs", type=str, default="")
            p.add_argument("--slots", type=str, default="")

    args = parser.parse_args()
    if args.cmd == "protocol":
        cmd_protocol(args)
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
