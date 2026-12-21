"""Image geometry and normalization independent of inference backends."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreprocessSpec:
    size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def prepare_image(rgb: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Expected nonempty uint8 RGB")
    width, height = spec.size
    if min(width, height, *spec.std) <= 0:
        raise ValueError("Invalid preprocessing size or standard deviation")
    src_height, src_width = rgb.shape[:2]
    scale = min(width / src_width, height / src_height)
    fit_width = max(1, round(src_width * scale))
    fit_height = max(1, round(src_height * scale))
    x, y = (width - fit_width) // 2, (height - fit_height) // 2
    mean = np.asarray(spec.mean, dtype=np.float32)
    std = np.asarray(spec.std, dtype=np.float32)
    resized = Image.fromarray(rgb).resize((fit_width, fit_height), Image.Resampling.BILINEAR)
    canvas = np.broadcast_to(mean, (height, width, 3)).copy()
    canvas[y:y + fit_height, x:x + fit_width] = np.asarray(resized, dtype=np.float32) / 255.0
    return np.ascontiguousarray(((canvas - mean) / std).transpose(2, 0, 1))
