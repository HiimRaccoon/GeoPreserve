"""DiffusionRenderer inverse diffuse_albedo adapter for Round 6.

Strictly experimental. Preserves aspect ratio via symmetric reflection padding
into 512x512, invokes the official ``RGBXVideoDiffusionPipeline`` with 20 steps
and 24 static-padded frames (taking the first valid frame), crops padding, and
resamples back to native resolution (e.g. 1536x662).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.generation.color import linear
from geocera.generation.runner import pixel_hash, png_bytes, read_png

_RESAMPLE_MAP = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def pad_to_square(
    rgb: np.ndarray,
    target_size: int = 512,
    pad_mode: str = "reflect",
    resample: str = "bicubic",
) -> tuple[np.ndarray, dict[str, int | str]]:
    """Resize preserving aspect ratio so long edge == target_size, then symmetrically pad."""
    H, W = rgb.shape[:2]
    scale = float(target_size) / float(max(H, W))
    new_w = max(1, int(round(W * scale)))
    new_h = max(1, int(round(H * scale)))
    if new_w > target_size:
        new_w = target_size
    if new_h > target_size:
        new_h = target_size

    filt = _RESAMPLE_MAP[resample]
    resized = np.asarray(Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), resample=filt))

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_mode == "reflect":
        padded = np.pad(
            resized,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="reflect",
        )
    elif pad_mode == "edge":
        padded = np.pad(
            resized,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="edge",
        )
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    meta: dict[str, int | str] = {
        "orig_height": H,
        "orig_width": W,
        "target_size": target_size,
        "resized_height": new_h,
        "resized_width": new_w,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "pad_mode": pad_mode,
        "resample": resample,
    }
    return padded.astype(np.uint8), meta


def unpad_and_resample(
    square_rgb: np.ndarray,
    meta: dict[str, int | str],
    resample: str | None = None,
) -> np.ndarray:
    """Remove symmetric padding and resample back to native (orig_height, orig_width)."""
    t = int(meta["target_size"])
    if square_rgb.shape[:2] != (t, t):
        raise ValueError(f"Expected ({t}, {t}) square output, got {square_rgb.shape[:2]}")
    y0 = int(meta["pad_top"])
    y1 = y0 + int(meta["resized_height"])
    x0 = int(meta["pad_left"])
    x1 = x0 + int(meta["resized_width"])
    cropped = square_rgb[y0:y1, x0:x1]
    filt = _RESAMPLE_MAP[resample or str(meta["resample"])]
    native = Image.fromarray(cropped, mode="RGB").resize(
        (int(meta["orig_width"]), int(meta["orig_height"])),
        resample=filt,
    )
    return np.asarray(native, dtype=np.uint8)


def decode_albedo_linear(albedo_uint8: np.ndarray) -> np.ndarray:
    """Convert DiffusionRenderer sRGB uint8 diffuse_albedo PNG to linear reflectance [0,1]."""
    if albedo_uint8.dtype != np.uint8 or albedo_uint8.ndim != 3 or albedo_uint8.shape[2] != 3:
        raise ValueError(f"Unexpected albedo array shape/dtype: {albedo_uint8.shape} {albedo_uint8.dtype}")
    return linear(albedo_uint8 / np.float32(255.0))


class DiffusionRendererAlbedoEstimator:
    """Wrapper around NVIDIA DiffusionRenderer official RGBXVideoDiffusionPipeline."""

    def __init__(
        self,
        dr_repo_dir: str | Path,
        checkpoint_dir: str | Path,
        svd_aux_dir: str | Path,
        cfg: dict[str, Any],
        extra_pythonpath: str | Path | None = None,
    ) -> None:
        self.dr_repo_dir = Path(dr_repo_dir).resolve()
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.svd_aux_dir = Path(svd_aux_dir).resolve()
        self.r62 = cfg["r62_albedo"]
        self.pass_name = str(self.r62["pass_name"])
        if self.pass_name != "diffuse_albedo":
            raise ValueError(f"Round 6 strictly requires diffuse_albedo pass, got {self.pass_name}")

        if extra_pythonpath is not None:
            ep = str(Path(extra_pythonpath).resolve())
            if ep not in sys.path:
                sys.path.insert(0, ep)
        repo_s = str(self.dr_repo_dir)
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)

        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        try:
            import diffusers.models.controlnet  # noqa: F401
        except ModuleNotFoundError:
            import diffusers.models.controlnets.controlnet as _cn_compat
            sys.modules.setdefault("diffusers.models.controlnet", _cn_compat)
        from src.pipelines.pipeline_rgbx import RGBXVideoDiffusionPipeline

        self.torch = torch
        dtype = torch.float16 if self.r62["weight_dtype"] == "fp16" else torch.float32
        self.dtype = dtype

        missing_kwargs: dict[str, Any] = {
            "cond_mode": str(self.r62["cond_mode"]),
            "use_deterministic_mode": False,
        }
        existing = {p.name for p in self.checkpoint_dir.iterdir()}
        if "image_encoder" not in existing:
            missing_kwargs["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
                str(self.svd_aux_dir),
                subfolder="image_encoder",
                local_files_only=True,
            )
        if "feature_extractor" not in existing:
            missing_kwargs["feature_extractor"] = CLIPImageProcessor.from_pretrained(
                str(self.svd_aux_dir),
                subfolder="feature_extractor",
                local_files_only=True,
            )

        self.pipeline = RGBXVideoDiffusionPipeline.from_pretrained(
            str(self.checkpoint_dir),
            local_files_only=True,
            **missing_kwargs,
        )
        self.pipeline = self.pipeline.to(dtype)
        # Official diffusers memory savers (mathematically identical, fits 18GB MIG cleanly):
        if hasattr(self.pipeline.vae, "enable_slicing"):
            self.pipeline.vae.enable_slicing()
        self.pipeline.enable_model_cpu_offload()
        self.pipeline.set_progress_bar_config(disable=True)

        # Verify checkpoint file checksums
        self.checkpoint_files = {}
        for rel in ("model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                    "vae/config.json", "vae/diffusion_pytorch_model.safetensors"):
            p = self.checkpoint_dir / rel
            if p.exists():
                self.checkpoint_files[rel] = file_checksum(p)

    def infer_single(self, rgb_uint8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Run official 24-frame 20-step diffuse_albedo inference and return native uint8 + meta."""
        torch = self.torch
        res = int(self.r62["inference_res"][0])
        n_frames = int(self.r62["num_frames"])
        n_steps = int(self.r62["denoising_steps"])
        seed = int(self.r62["seed"])
        decode_chunk = int(self.r62["decode_chunk_size"])

        padded_512, pad_meta = pad_to_square(
            rgb_uint8,
            target_size=res,
            pad_mode=str(self.r62["pad_mode"]),
            resample=str(self.r62["resample_filter"]),
        )
        # Official DiffusionRenderer mechanism (inference_svd_rgbx.py):
        # repeat static padded frame to inference_n_frames (24) in BFHWC [0, 1] FP32
        input_images = np.stack([padded_512] * n_frames, axis=0)[None, ...].astype(np.float32) / 255.0
        cond_images = {"rgb": input_images, "input_context": self.pass_name}
        cond_labels = {"rgb": "vae"}

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = perf_counter()

        generator = torch.Generator(device="cuda").manual_seed(seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
            out_frames = self.pipeline(
                cond_images,
                cond_labels,
                height=res,
                width=res,
                num_frames=n_frames,
                num_inference_steps=n_steps,
                min_guidance_scale=float(self.r62["min_guidance_scale"]),
                max_guidance_scale=float(self.r62["max_guidance_scale"]),
                fps=7,
                motion_bucket_id=127,
                noise_aug_strength=0,
                generator=generator,
                decode_chunk_size=decode_chunk,
            ).frames[0]

        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_resv = int(torch.cuda.max_memory_reserved())

        if not out_frames:
            raise RuntimeError("DiffusionRenderer returned empty frame list")
        first_512 = np.asarray(out_frames[0].convert("RGB"), dtype=np.uint8)
        native_albedo = unpad_and_resample(first_512, pad_meta)

        meta = {
            "checkpoint_id": self.r62["checkpoint_id"],
            "checkpoint_revision": self.r62["checkpoint_revision"],
            "checkpoint_license": self.r62["checkpoint_license"],
            "pass_name": self.pass_name,
            "num_frames": n_frames,
            "denoising_steps": n_steps,
            "seed": seed,
            "weight_dtype": self.r62["weight_dtype"],
            "albedo_encoding": self.r62["albedo_encoding"],
            "pad_meta": pad_meta,
            "input_pixel_hash": pixel_hash(rgb_uint8),
            "albedo_512_pixel_hash": pixel_hash(first_512),
            "albedo_native_pixel_hash": pixel_hash(native_albedo),
            "runtime_seconds": float(elapsed),
            "peak_allocated_bytes": peak_alloc,
            "peak_reserved_bytes": peak_resv,
            "checkpoint_files": self.checkpoint_files,
        }
        return native_albedo, meta

    def get_or_compute(
        self,
        source_id: str,
        rgb_uint8: np.ndarray,
        cache_dir: str | Path,
    ) -> tuple[np.ndarray, dict[str, Any], bool]:
        """Load verified cached diffuse_albedo for source_id, or run inference and save."""
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        key = digest(canonical_bytes({
            "source_id": source_id,
            "input_pixel_hash": pixel_hash(rgb_uint8),
            "checkpoint_id": self.r62["checkpoint_id"],
            "checkpoint_revision": self.r62["checkpoint_revision"],
            "pass_name": self.pass_name,
            "denoising_steps": int(self.r62["denoising_steps"]),
            "num_frames": int(self.r62["num_frames"]),
            "inference_res": list(self.r62["inference_res"]),
            "pad_mode": self.r62["pad_mode"],
            "resample_filter": self.r62["resample_filter"],
            "seed": int(self.r62["seed"]),
            "weight_dtype": self.r62["weight_dtype"],
        }))[:24]
        png_path = cdir / f"albedo-{key}.png"
        meta_path = cdir / f"albedo-{key}.json"
        if png_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if file_checksum(png_path) == meta.get("png_sha256"):
                albedo = read_png(png_path, rgb_uint8.shape[:2])
                if pixel_hash(albedo) == meta.get("albedo_native_pixel_hash"):
                    return albedo, meta, True

        albedo, meta = self.infer_single(rgb_uint8)
        raw_png = png_bytes(albedo)
        atomic_write(png_path, [raw_png])
        meta["png_sha256"] = file_checksum(png_path)
        meta["source_id"] = source_id
        meta["cache_key"] = key
        atomic_write(meta_path, [canonical_bytes(meta) + b"\n"])
        return albedo, meta, False
