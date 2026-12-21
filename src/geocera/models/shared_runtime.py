"""Locked, offline model loading for Stage 1–2 workers."""

from importlib.metadata import version
import os
from pathlib import Path

from geocera.models.registry import load_models, read_index


class LockedModels:
    def __init__(self, config, index: Path, lock: Path, names):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Stage 1–2 inference requires CUDA")
        self.assets = load_models(config, names, index, model_lock=lock)
        self.signatures = {name: read_index(lock)[name] for name in names}
        self.signatures["runtime"] = {
            name: version(name) for name in ("torch", "transformers", "numpy", "scipy", "Pillow")
        }
        self.signatures["runtime"]["gpu"] = torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        self.torch = torch

    def frozen(self, name, cls):
        return cls.from_pretrained(self.assets.paths[name], local_files_only=True).to(
            device="cuda", dtype=self.torch.float32
        ).eval().requires_grad_(False)

    def processor(self, name, cls):
        return cls.from_pretrained(self.assets.paths[name], local_files_only=True)
