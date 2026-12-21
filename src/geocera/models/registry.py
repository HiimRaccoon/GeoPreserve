"""Revision-pinned local model assets and worker validation."""

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
from collections.abc import Sequence
from tempfile import NamedTemporaryFile

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum, writer_lock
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


def read_index(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a model index object: {path}")
    return data


def cache_index_data(path: Path, has_lock: bool) -> dict:
    try:
        return read_index(path)
    except FileNotFoundError:
        return {}
    except ValueError:
        if not has_lock:
            raise
        return {}


def pinned_model(config: Config, name: str, row: dict) -> dict:
    if not isinstance(row, dict) or row.get("model_id") != config.scientific["models"][name]:
        raise ValueError(f"Model lock entry is missing or for another repository: {name}")
    revision = row.get("revision")
    if not isinstance(revision, str):
        raise ValueError(f"Model lock is missing a revision: {name}")
    model_cache_key(row["model_id"], revision, {})
    files = row.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Model lock is missing file checksums: {name}")
    for filename, checksum in files.items():
        relative = PurePosixPath(filename)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in filename or ":" in filename
                or not relative.parts or filename != relative.as_posix()
                or not isinstance(checksum, str) or not re.fullmatch("[a-f0-9]{64}", checksum)):
            raise ValueError(f"Invalid file entry in model lock: {name}")
    return {"model_id": row["model_id"], "revision": revision, "files": files}


def snapshot_mismatches(path: Path, identity: dict) -> list[str]:
    failed = []
    for filename, checksum in identity["files"].items():
        if not (path / filename).is_file() or file_checksum(path / filename) != checksum:
            failed.append(filename)
    return failed


def verify_snapshot(path: Path, identity: dict) -> None:
    if failed := snapshot_mismatches(path, identity):
        raise ValueError(f"Model cache checksum mismatch: {identity['model_id']}/{failed[0]}")


def ready_path(config: Config, name: str, row: dict, identity: dict) -> Path:
    if (not isinstance(row, dict) or row.get("status") != "ready"
            or not isinstance(row.get("path"), str) or pinned_model(config, name, row) != identity):
        raise ValueError(f"Cache index does not match the pinned model: {name}")
    path = Path(row["path"])
    verify_snapshot(path, identity)
    return path


def load_models(config: Config, names: Sequence[str], cache_index: Path, *,
                model_lock: Path | None = None) -> ModelRegistry:
    index = read_index(cache_index)
    pins = read_index(model_lock) if model_lock is not None else index
    paths, revisions = {}, {}
    for name in names:
        identity = pinned_model(config, name, pins.get(name))
        paths[name] = ready_path(config, name, index.get(name, {}), identity)
        revisions[name] = identity["revision"]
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


def register_local_snapshot(config: Config, name: str, snapshot: Path, index_path: Path, *,
                            model_lock: Path | None = None) -> dict:
    if model_lock is not None and model_lock.resolve() == index_path.resolve():
        raise ValueError("The model lock and cache index must be separate files")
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
    with writer_lock(index_path):
        existing = cache_index_data(index_path, model_lock is not None)
        pins = read_index(model_lock) if model_lock is not None else existing
        if model_lock is not None or name in pins:
            pin = pinned_model(config, name, pins.get(name))
            if pin["revision"] != revision:
                raise ValueError(f"Local snapshot differs from the locked revision: {name}")
            verify_snapshot(snapshot, pin)
        else:
            pin = {"model_id": model_id, "revision": revision,
                   "files": {filename: file_checksum(snapshot / filename) for filename in files}}
        row = {**pin, "status": "ready", "path": str(snapshot.absolute()),
               "source": "existing_local_snapshot"}
        existing[name] = row
        atomic_write(index_path, [canonical_bytes(existing) + b"\n"])
    return row


def recover_snapshot(identity: dict) -> Path:
    from huggingface_hub import snapshot_download

    options = {"revision": identity["revision"], "allow_patterns": sorted(identity["files"])}
    model_id = identity["model_id"]
    try:
        path = Path(snapshot_download(model_id, **options, local_files_only=True))
    except (OSError, ValueError):
        # A cold cache can fetch the locked revision without replacing other blobs.
        path = Path(snapshot_download(model_id, **options))
    if failed := snapshot_mismatches(path, identity):
        path = Path(snapshot_download(model_id, revision=identity["revision"],
                                      allow_patterns=sorted(failed), force_download=True))
        verify_snapshot(path, identity)
    return path


def bootstrap_snapshot(config: Config, name: str) -> tuple[dict, Path]:
    from huggingface_hub import HfApi, snapshot_download

    model_id = config.scientific["models"][name]
    info = HfApi().model_info(model_id)
    revision = info.sha
    model_cache_key(model_id, revision, {})
    files = snapshot_files(info, name)
    path = Path(snapshot_download(repo_id=model_id, revision=revision, allow_patterns=files))
    identity = {"model_id": model_id, "revision": revision,
                "files": {f: file_checksum(path / f) for f in files}}
    return identity, path


def warm_cache(config: Config, cache_index: Path, names: Sequence[str], *,
               model_lock: Path | None = None, bootstrap: bool = False) -> dict:
    if model_lock is None and not bootstrap:
        raise ValueError("Recovery requires a model lock; use explicit bootstrap only for initial setup")
    if model_lock is not None and model_lock.resolve() == cache_index.resolve():
        raise ValueError("The model lock and cache index must be separate files")
    pinned = read_index(model_lock) if model_lock is not None else {}
    identities = {name: pinned_model(config, name, pinned.get(name)) for name in names} if model_lock else {}
    with writer_lock(cache_index):
        index = cache_index_data(cache_index, model_lock is not None)
        if bootstrap:
            if model_lock is not None or any(name in index for name in names):
                raise ValueError("Bootstrap cannot replace an existing model identity")
        for name in names:
            identity = identities.get(name, {"model_id": config.scientific["models"][name]})
            try:
                if bootstrap:
                    identity, path = bootstrap_snapshot(config, name)
                else:
                    try:
                        path = ready_path(config, name, index.get(name, {}), identity)
                    except (KeyError, OSError, ValueError):
                        path = recover_snapshot(identity)
                index[name] = {**identity, "status": "ready", "path": str(path.absolute())}
            except Exception as exc:
                response = getattr(exc, "response", None)
                index[name] = {**identity, "status": "blocked", "error_type": type(exc).__name__,
                               "http_status": getattr(response, "status_code", None)}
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


def warm_torch_cache(output: Path, *, model_lock: Path | None = None, bootstrap: bool = False) -> dict:
    import importlib.resources
    from urllib.parse import urlsplit
    import torch
    from torchvision.models import AlexNet_Weights, EfficientNet_B0_Weights

    if model_lock is not None and (bootstrap or model_lock.resolve() == output.resolve()):
        raise ValueError("The torch model lock must be separate from the cache index and bootstrap")
    if model_lock is None and (not bootstrap or output.exists()):
        raise ValueError("Torch cache recovery requires a model lock")
    pins = read_index(model_lock).get("torchvision") if model_lock is not None else {}
    if model_lock is not None and (
        not isinstance(pins, dict) or any(
            not isinstance(pins.get(name), str) or not re.fullmatch("[a-f0-9]{64}", pins[name])
            for name in ("classifier", "lpips_backbone", "lpips_calibration")
        )
    ):
        raise ValueError("Missing full torchvision checksums in the model lock")
    result = {}
    for name, weights in (
        ("classifier", EfficientNet_B0_Weights.IMAGENET1K_V1),
        ("lpips_backbone", AlexNet_Weights.IMAGENET1K_V1),
    ):
        filename = Path(urlsplit(weights.url).path).name
        prefix = filename.removesuffix(".pth").rsplit("-", 1)[1]
        expected = pins.get(name, prefix)
        if not expected.startswith(prefix):
            raise ValueError(f"Locked digest does not match torchvision weights: {filename}")
        path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with writer_lock(path):
            checksum = file_checksum(path) if path.is_file() else ""
            if not checksum.startswith(expected):
                with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
                    candidate = Path(temporary.name)
                try:
                    torch.hub.download_url_to_file(weights.url, str(candidate), hash_prefix=expected, progress=False)
                    checksum = file_checksum(candidate)
                    if not checksum.startswith(expected):
                        raise ValueError(f"Wrong torchvision weight digest: {filename}")
                    candidate.replace(path)
                finally:
                    candidate.unlink(missing_ok=True)
        result[name] = {"url": weights.url, "path": str(path), "sha256": checksum}
    calibration = importlib.resources.files("lpips").joinpath("weights/v0.1/alex.pth")
    with importlib.resources.as_file(calibration) as path:
        checksum = file_checksum(path)
        if model_lock is not None and checksum != pins["lpips_calibration"]:
            raise ValueError("LPIPS calibration digest differs from the model lock")
        result["lpips_calibration"] = {"path": str(path), "sha256": checksum}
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
