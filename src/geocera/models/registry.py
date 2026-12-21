"""Revision-pinned local model assets and worker validation."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from collections.abc import Sequence

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.config import Config, load_config
from geocera.telemetry import cuda_probe, measure_stage
from geocera.records import RunContext
from geocera.uit.worker import worker_metadata


def model_cache_key(repo_id: str, revision: str, preprocessing: dict) -> str:
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected an immutable Hugging Face commit SHA")
    return digest(canonical_bytes([repo_id, revision, preprocessing]))


@dataclass(frozen=True)
class ModelRegistry:
    paths: dict[str, Path]
    revisions: dict[str, str]


def load_models(config: Config, names: Sequence[str], cache_index: Path) -> ModelRegistry:
    index = json.loads(cache_index.read_bytes())
    paths, revisions = {}, {}
    for name in names:
        row = index.get(name, {})
        if row.get("model_id") != config.scientific["models"][name] or row.get("status") != "ready":
            raise ValueError(f"Model cache is not ready: {name}")
        model_cache_key(row["model_id"], row["revision"], {})
        path = Path(row["path"])
        if not path.is_dir() or not row.get("files"):
            raise ValueError(f"Missing model snapshot: {name}")
        if any(not (path / filename).is_file() or file_checksum(path / filename) != checksum
               for filename, checksum in row["files"].items()):
            raise ValueError(f"Model cache checksum mismatch: {name}")
        paths[name] = path
        revisions[name] = row["revision"]
    return ModelRegistry(paths, revisions)


def snapshot_files(info, name: str) -> list[str]:
    files = {item.rfilename for item in info.siblings}
    metadata = {f for f in files if f.endswith((".json", "merges.txt", "vocab.txt", ".model"))
                and not f.startswith("safety_checker/")}
    weight_files = {f for f in files if f.endswith((".safetensors", ".bin"))
                    and not any(part in f for part in (".fp16.", ".non_ema.", "safety_checker/"))
                    and Path(f).name.startswith(("model", "pytorch_model", "diffusion_pytorch_model"))}
    safe_dirs = {Path(f).parent for f in weight_files if f.endswith(".safetensors")}
    selected = sorted(metadata | {
        f for f in weight_files if f.endswith(".safetensors") or Path(f).parent not in safe_dirs
    })
    if not weight_files:
        raise ValueError(f"No supported model weights in snapshot for {name}")
    return selected


def register_local_snapshot(config: Config, name: str, snapshot: Path, index_path: Path) -> dict:
    model_id = config.scientific["models"][name]
    expected_cache_dir = "models--" + model_id.replace("/", "--")
    if snapshot.parent.name != "snapshots" or snapshot.parent.parent.name != expected_cache_dir:
        raise ValueError(f"Snapshot directory does not identify the configured repository: {model_id}")
    revision = snapshot.name
    model_cache_key(model_id, revision, {})
    files = ("config.json", "preprocessor_config.json", "model.safetensors")
    for filename in files:
        if not (snapshot / filename).is_file() or (snapshot / filename).stat().st_size == 0:
            raise ValueError(f"Missing snapshot file: {filename}")
    if name == "dinov3":
        architecture = json.loads((snapshot / "config.json").read_bytes())
        if (architecture.get("model_type"), architecture.get("hidden_size"),
                architecture.get("patch_size")) != ("dinov3_vit", 768, 16):
            raise ValueError("Snapshot config does not describe the configured DINOv3 ViT-B/16")
    row = {"status": "ready", "model_id": model_id, "revision": revision, "path": str(snapshot.absolute()),
           "files": {filename: file_checksum(snapshot / filename) for filename in files},
           "source": "existing_local_snapshot"}
    existing = json.loads(index_path.read_bytes()) if index_path.is_file() else {}
    existing[name] = row
    atomic_write(index_path, [canonical_bytes(existing) + b"\n"])
    return row


def warm_cache(config: Config, cache_index: Path, names: Sequence[str]) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    index = json.loads(cache_index.read_bytes()) if cache_index.exists() else {}
    for name in names:
        model_id = config.scientific["models"][name]
        stored = index.get(name, {})
        try:
            if stored.get("status") == "ready":
                load_models(config, [name], cache_index)
                continue
            info = api.model_info(model_id, revision=stored.get("revision"), token=None)
            revision = info.sha
            model_cache_key(model_id, revision, {})
            files = snapshot_files(info, name)
            # Read a gated file early, before attempting all of its weights.
            if info.gated:
                from huggingface_hub import hf_hub_download
                hf_hub_download(model_id, "config.json", revision=revision)
            path = Path(snapshot_download(model_id, revision=revision, allow_patterns=files))
            index[name] = {"status": "ready", "model_id": model_id, "revision": revision,
                           "path": str(path), "files": {f: file_checksum(path / f) for f in files}}
        except Exception as exc:
            response = getattr(exc, "response", None)
            index[name] = {"status": "blocked", "model_id": model_id,
                           "error_type": type(exc).__name__, "http_status": getattr(response, "status_code", None)}
        atomic_write(cache_index, [canonical_bytes(index) + b"\n"])
    return index


def capture_environment() -> dict:
    import importlib.metadata
    import torch

    return {
        **worker_metadata(),
        "packages": dict(sorted((d.metadata["Name"], d.version)
                                for d in importlib.metadata.distributions() if d.metadata.get("Name"))),
        "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def verify_torch_asset(row: dict) -> str:
    path = Path(row["path"])
    checksum = row["sha256"]
    if not path.is_file() or file_checksum(path) != checksum:
        raise ValueError(f"Missing cached weights or checksum mismatch: {path.name}")
    return checksum


def warm_torch_cache(output: Path) -> dict:
    import importlib.resources
    from urllib.parse import urlsplit
    import torch
    from torchvision.models import AlexNet_Weights, EfficientNet_B0_Weights

    result = {}
    for name, weights in (
        ("classifier", EfficientNet_B0_Weights.IMAGENET1K_V1),
        ("lpips_backbone", AlexNet_Weights.IMAGENET1K_V1),
    ):
        filename = Path(urlsplit(weights.url).path).name
        prefix = filename.removesuffix(".pth").rsplit("-", 1)[1]
        path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=prefix, progress=False)
        checksum = file_checksum(path)
        if not checksum.startswith(prefix):
            raise ValueError(f"Wrong torchvision weight digest: {filename}")
        result[name] = {"url": weights.url, "path": str(path), "sha256": checksum}
    calibration = importlib.resources.files("lpips").joinpath("weights/v0.1/alex.pth")
    with importlib.resources.as_file(calibration) as path:
        result["lpips_calibration"] = {"path": str(path), "sha256": file_checksum(path)}
    atomic_write(output, [canonical_bytes(result) + b"\n"])
    return {name: row["sha256"] for name, row in result.items()}


def collect_model_smoke(name: str, out: Path, config_path: Path) -> dict:
    import os
    import torch
    import transformers
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    worker = worker_metadata()
    if not worker["job_id"] or not torch.cuda.is_available():
        raise RuntimeError("A Slurm CUDA worker is required")
    config = load_config(config_path)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    context = RunContext(f"model-load-{name}", "smoke", out / "cost",
                         attempt=worker["attempt"], job_id=worker["job_id"], config_hash=config.fingerprint)
    with measure_stage(context, "model-load", cuda_probe(torch, worker["mig_profile"])) as cost:
        with cost.segment("model_load"):
            if name == "classifier":
                weights = EfficientNet_B0_Weights.IMAGENET1K_V1
                torch_assets = json.loads(Path(os.environ["GEOCERA_TORCH_INDEX"]).read_bytes())
                revision = verify_torch_asset(torch_assets["classifier"])
                model = efficientnet_b0(weights=weights)
            elif name == "lpips":
                import lpips
                torch_assets = json.loads(Path(os.environ["GEOCERA_TORCH_INDEX"]).read_bytes())
                revision = {key: verify_torch_asset(torch_assets[key])
                            for key in ("lpips_backbone", "lpips_calibration")}
                model = lpips.LPIPS(net="alex")
            else:
                registry = load_models(config, [name], Path(os.environ["GEOCERA_MODEL_INDEX"]))
                adapters = {
                    "grounding_dino": transformers.AutoModelForZeroShotObjectDetection,
                    "sam2": transformers.Sam2Model,
                    "dinov3": transformers.AutoModel,
                    "streetclip": transformers.CLIPModel,
                    "depth": transformers.AutoModelForDepthEstimation,
                }
                model = adapters[name].from_pretrained(registry.paths[name], local_files_only=True)
                revision = registry.revisions[name]
            model = model.eval().requires_grad_(False).to(device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
        parameters = tuple(model.parameters())
        report = {**worker, "model": name, "revision": revision, "parameters": sum(p.numel() for p in parameters),
                  "device": parameters[0].device.type, "dtype": str(parameters[0].dtype),
                  "frozen": not model.training and all(not p.requires_grad for p in parameters)}
        if name == "dinov3":
            import numpy as np
            from .preprocess import PreprocessSpec, prepare_image

            transformers.AutoImageProcessor.from_pretrained(registry.paths[name], local_files_only=True)
            spec = config.scientific["preprocess"]
            preprocess = PreprocessSpec(tuple(spec["dinov3"]), tuple(spec["imagenet_mean"]),
                                       tuple(spec["imagenet_std"]))
            x = np.arange(503, dtype=np.uint16)[None, :].repeat(239, axis=0)
            y = np.arange(239, dtype=np.uint16)[:, None].repeat(503, axis=1)
            rgb = np.stack((x % 256, y, (x + y) % 256), axis=-1).astype(np.uint8)
            tensor = torch.from_numpy(prepare_image(rgb, preprocess))[None].to("cuda")
            with cost.segment("compute"), torch.inference_mode():
                cls = model(pixel_values=tensor).last_hidden_state[:, 0]
                norm = float(torch.linalg.vector_norm(cls).item())
                finite = bool(torch.isfinite(cls).all().item())
            if tuple(cls.shape) != (1, 768) or not finite or norm <= 0:
                raise RuntimeError("Unexpected DINOv3 CLS vector")
            report["inference"] = {"input_shape": list(tensor.shape), "cls_shape": list(cls.shape),
                                   "cls_norm": norm, "cls_finite": finite}
    atomic_write(out / f"model-{name}.json", [canonical_bytes(report) + b"\n"])
    return report
