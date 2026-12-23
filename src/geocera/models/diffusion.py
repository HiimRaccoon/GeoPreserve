"""SD1.5 inpainting initialization and P06 real-GPU feasibility checks."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite, isnan
import os
from pathlib import Path

import numpy as np
from PIL import Image

from geocera.artifacts import atomic_write, canonical_bytes
from geocera.config import load_config
from geocera.records import RunContext
from geocera.telemetry import cuda_probe, measure_stage
from geocera.uit.worker import worker_metadata
from .registry import load_models


@dataclass(frozen=True)
class PaddedInputs:
    rgb: np.ndarray
    edit: np.ndarray
    keep: np.ndarray
    depth: np.ndarray


def scheduler_metadata(resolved: dict) -> dict:
    """Encode non-finite library defaults without changing runtime settings."""
    config = dict(resolved)
    tagged = {}
    for key, value in resolved.items():
        if isinstance(value, float) and not isfinite(value):
            config[key] = None
            tagged[key] = "NaN" if isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return {"config": config, "nonfinite": tagged}


def prepare_inputs(rgb: np.ndarray, edit: np.ndarray, depth: np.ndarray) -> PaddedInputs:
    height, width = rgb.shape[:2]
    if (rgb.shape != (height, width, 3) or depth.shape != rgb.shape or edit.shape != (height, width)
            or rgb.dtype != np.uint8 or edit.dtype != np.bool_ or not edit.any() or edit.all()
            or not np.isfinite(depth).all()
            or (depth.dtype != np.uint8 and (depth.min() < 0 or depth.max() > 1))):
        raise ValueError("Expected aligned RGB/depth and a nontrivial binary edit mask")
    return _pad_inputs(rgb, edit, depth)


def _pad_inputs(rgb, edit, depth):
    height, width = edit.shape
    pad = ((0, -height % 8), (0, -width % 8))
    rgb_pad = (*pad, (0, 0))
    return PaddedInputs(np.pad(rgb, rgb_pad, mode="reflect"), np.pad(edit, pad),
                        np.pad(~edit, pad, constant_values=True), np.pad(depth, rgb_pad, mode="reflect"))


def prepare_differential_inputs(rgb, strength, depth):
    height, width = strength.shape
    if (rgb.shape != (height, width, 3) or depth.shape != rgb.shape or rgb.dtype != np.uint8
            or strength.dtype != np.float32 or not np.isfinite(strength).all()
            or strength.min() < 0 or strength.max() > 1 or not np.isfinite(depth).all()):
        raise ValueError("Invalid differential diffusion inputs")
    return (_pad_inputs(rgb, strength > 0, depth),
            np.pad(strength, ((0, -height % 8), (0, -width % 8))))


def differential_schedule_steps(strength, total_steps):
    maximum = float(strength.max())
    active = max(1, int(total_steps * maximum)) if maximum > 0 else 0
    return active, total_steps - active, [(active - k) / total_steps for k in range(active)]


def latent_strength_map(strength_tensor):
    import torch
    from torch.nn.functional import interpolate

    height, width = strength_tensor.shape[-2:]
    latent = interpolate(strength_tensor, size=(height // 8, width // 8), mode="area")
    return torch.where(latent > 1e-5, latent, torch.zeros_like(latent))


def clamp_differential(scheduler, updated, original, noise, active, mask_any, next_timestep):
    if next_timestep is None:
        return mask_any * updated + (1.0 - mask_any) * original
    noised = scheduler.add_noise(original, noise, next_timestep)
    return active * updated + (1.0 - active) * noised


prepare_smoke_inputs = prepare_inputs


def load_inpainting(paths, scheduler_config):
    import torch
    from diffusers import (
        AutoencoderKL, ControlNetModel, DPMSolverMultistepScheduler,
        StableDiffusionControlNetInpaintPipeline,
    )

    controlnet = ControlNetModel.from_pretrained(paths["controlnet"], torch_dtype=torch.float16,
                                                local_files_only=True)
    vae = AutoencoderKL.from_pretrained(paths["inpainting"], subfolder="vae", torch_dtype=torch.float32,
                                        local_files_only=True)
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        paths["inpainting"], controlnet=controlnet, vae=vae, local_files_only=True,
        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, **scheduler_config)
    for model in (pipe.unet, pipe.controlnet, pipe.text_encoder, pipe.vae):
        model.eval().requires_grad_(False)
    return pipe


def on_gpu(torch, array: np.ndarray):
    return torch.from_numpy(np.ascontiguousarray(array)).to("cuda", dtype=torch.float32)


def propose(pipe, inputs: PaddedInputs, settings: dict, condition: dict, seed: int, *, padded_strength=None):
    import torch
    import torch.nn.functional as functional

    height, width = inputs.edit.shape
    observations = {}
    calls = Counter()
    differential = padded_strength is not None
    if differential:
        strength_lat = latent_strength_map(on_gpu(torch, padded_strength)[None, None])
        active, start, thresholds = differential_schedule_steps(strength_lat, settings["steps"])
        observations = {"differential": True, "s_top": float(strength_lat.max())}
        if not active:
            return inputs.rgb.astype(np.float32) / 255, {
                **observations, "active_steps": 0, "padded_size": [width, height],
            }
        mask_any = (strength_lat > 0).to(dtype=torch.float32)
    else:
        active = condition["active_steps"]
        # Keep the historical schedule and validation for G0.
        start = settings["steps"] - int(settings["steps"] * condition["strength"])

    def observe(name, channels):
        def check(module, args):
            tensor = args[0]
            calls[name] += 1
            if tensor.shape[1] != channels or tensor.dtype != torch.float16:
                raise RuntimeError(f"Unexpected {name} input: {tensor.shape}, {tensor.dtype}")
            observations[name + "_input"] = list(tensor.shape)
        return check

    prompt = " ".join([settings["prefix"], condition["prompt"], settings["suffix"]])
    texts = [settings["negative"], prompt]
    lengths = [len(ids) for ids in pipe.tokenizer(texts, truncation=False).input_ids]
    if max(lengths) > settings["token_limit"]:
        raise ValueError(f"Prompt exceeds configured token limit: {lengths}")
    input_ids = pipe.tokenizer(texts, padding="max_length", max_length=settings["token_limit"],
                               return_tensors="pt").input_ids.to("cuda")
    generator = torch.Generator("cuda").manual_seed(seed)
    unet_hook = pipe.unet.register_forward_pre_hook(observe("unet", 9))
    control_hook = pipe.controlnet.register_forward_pre_hook(observe("controlnet", 4))
    try:
        with torch.inference_mode():
            text = pipe.text_encoder(input_ids)[0]
            pixels = on_gpu(torch, inputs.rgb).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
            depth = on_gpu(torch, inputs.depth).permute(2, 0, 1).unsqueeze(0)
            if inputs.depth.dtype == np.uint8:
                depth = depth / 255
            edit = on_gpu(torch, inputs.edit)[None, None]
            image_latent = pipe.vae.encode(pixels).latent_dist.sample(generator)
            noise = torch.randn(image_latent.shape, device="cuda", dtype=torch.float32, generator=generator)
            masked_latent = pipe.vae.encode(pixels * (1 - edit)).latent_dist.sample(generator)
            scale = pipe.vae.config.scaling_factor
            pipe.scheduler.set_timesteps(settings["steps"], device="cuda")
            start_index = start * pipe.scheduler.order
            timesteps = pipe.scheduler.timesteps[start_index:]
            pipe.scheduler.set_begin_index(start_index)
            if len(timesteps) != active:
                raise RuntimeError(f"Unexpected active schedule length: {len(timesteps)}")
            original = image_latent * scale
            latent = pipe.scheduler.add_noise(original, noise, timesteps[:1])
            mask = mask_any if differential else functional.interpolate(edit, size=(height // 8, width // 8))
            inpaint_conditions = torch.cat((mask, masked_latent * scale), dim=1).repeat(2, 1, 1, 1)
            control_image = depth.repeat(2, 1, 1, 1).half()
            for k, t in enumerate(timesteps):
                sample = pipe.scheduler.scale_model_input(latent.repeat(2, 1, 1, 1), t)
                sample = sample.half()
                residuals, middle = pipe.controlnet(
                    sample, t, encoder_hidden_states=text, controlnet_cond=control_image,
                    conditioning_scale=condition["depth_scale"], guess_mode=False, return_dict=False,
                )
                net_input = torch.cat((sample, inpaint_conditions.half()), dim=1)
                estimate = pipe.unet(
                    net_input, t, encoder_hidden_states=text, down_block_additional_residuals=residuals,
                    mid_block_additional_residual=middle, return_dict=False,
                )[0]
                uncond, cond = estimate.float().chunk(2)
                guided = uncond + condition["cfg"] * (cond - uncond)
                latent = pipe.scheduler.step(guided, t, latent, return_dict=False)[0]
                if differential:
                    active_k = (strength_lat >= thresholds[k] - 1e-6).to(dtype=torch.float32)
                    next_t = timesteps[k + 1:k + 2] if k + 1 < len(timesteps) else None
                    latent = clamp_differential(pipe.scheduler, latent, original, noise, active_k, mask_any, next_t)
            decoded = pipe.vae.decode(latent.float() / scale, return_dict=False)[0]
            if not torch.isfinite(decoded).all().item():
                raise RuntimeError("Nonfinite diffusion image")
            output = (decoded[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1).cpu().numpy()
    finally:
        unet_hook.remove()
        control_hook.remove()
    if calls["unet"] != calls["controlnet"] or calls["unet"] != active:
        raise RuntimeError(f"Unexpected forward counts: {calls}")
    return output, {
        **observations, "active_steps": calls["unet"], "token_lengths": lengths,
        "dtypes": {name: str(next(getattr(pipe, name).parameters()).dtype)
                   for name in ("unet", "controlnet", "text_encoder", "vae")},
        "scheduler": scheduler_metadata(dict(pipe.scheduler.config)),
        "tf32": torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        "padded_size": [width, height],
    }


propose_fixture = propose


def run_smoke(out: Path, config_path: Path, width: int, height: int) -> dict:
    import torch

    worker = worker_metadata()
    if not worker["job_id"] or not torch.cuda.is_available():
        raise RuntimeError("A Slurm CUDA worker is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_config(config_path)
    registry = load_models(config, ["inpainting", "controlnet"], Path(os.environ["GEOCERA_MODEL_INDEX"]))
    probe = cuda_probe(torch, worker["mig_profile"])
    tag = f"{width}x{height}"
    context = RunContext(f"diffusion-{tag}", "smoke", out / "cost", attempt=worker["attempt"],
                         job_id=worker["job_id"], config_hash=config.fingerprint,
                         input_hashes=registry.revisions)
    settings = config.scientific["diffusion"]
    with measure_stage(context, "diffusion-load", probe) as cost:
        with cost.segment("model_load"):
            pipe = load_inpainting(registry.paths, settings["scheduler"])
            torch.cuda.synchronize()
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :].repeat(height, axis=0)
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None].repeat(width, axis=1)
    rgb = np.stack((x, y, (x // 2 + y // 2)), axis=-1)
    depth = np.repeat(y[:, :, None], 3, axis=2)
    edit = np.zeros((height, width), dtype=bool)
    edit[height // 4:3 * height // 4, width // 4:3 * width // 4] = True
    inputs = prepare_smoke_inputs(rgb, edit, depth)
    results = {}
    for code, settings_for_code in settings["conditions"].items():
        with measure_stage(context, f"diffusion-{code}", probe) as cost:
            with cost.segment("compute"):
                proposal, observed = propose_fixture(pipe, inputs, settings, settings_for_code, seed=42)
            with cost.segment("io"):
                target = out / f"diffusion-{tag}-{code}.png"
                Image.fromarray(np.rint(proposal[:height, :width] * 255).astype(np.uint8)).save(target)
                with Image.open(target) as png:
                    png.load()
                    assert png.size == (width, height)
            cost.add_counts(generated=1)
        results[code] = {
            **worker, **observed, "output_size": [width, height], "revisions": registry.revisions,
            "dtypes": {name: str(next(getattr(pipe, name).parameters()).dtype)
                       for name in ("unet", "controlnet", "text_encoder", "vae")},
            "tf32": torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            "scheduler": scheduler_metadata(dict(pipe.scheduler.config)), "gpu": probe.name,
            "runtime_seconds": cost.event.compute_seconds,
            "peak_allocated_bytes": cost.event.peak_allocated_bytes,
            "peak_reserved_bytes": cost.event.peak_reserved_bytes,
        }
        atomic_write(out / f"diffusion-{tag}.json", [canonical_bytes(results) + b"\n"])
    return results
