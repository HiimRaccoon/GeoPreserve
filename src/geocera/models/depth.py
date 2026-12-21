"""Depth Anything V2 Base preprocessing and native-resolution depth."""

import numpy as np
from PIL import Image


def depth_size(width, height, short_edge, multiple):
    scale = short_edge / min(width, height)
    return tuple(max(multiple, round(value * scale / multiple) * multiple) for value in (width, height))


def normalize_depth(raw, percentiles):
    if not np.isfinite(raw).all():
        raise ValueError("Depth contains nonfinite pixels")
    low, high = np.percentile(raw, percentiles, method="linear").tolist()
    if high <= low:
        return np.zeros_like(raw), low, high
    return np.clip((raw - low) / (high - low), 0, 1), low, high


class DepthEstimator:
    def __init__(self, models, scientific):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = models.torch
        self.processor = models.processor("depth", AutoImageProcessor)
        self.model = models.frozen("depth", AutoModelForDepthEstimation)
        self.preprocess = scientific["preprocess"]
        self.percentiles = scientific["metrics"]["depth_percentiles"]

    def __call__(self, rgb):
        height, width = rgb.shape[:2]
        size = depth_size(width, height, self.preprocess["depth_short_edge"], self.preprocess["depth_multiple"])
        image = Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC)
        with self.torch.inference_mode():
            inputs = self.processor(images=image, do_resize=False, return_tensors="pt").to("cuda")
            outputs = self.model(**inputs)
            result, = self.processor.post_process_depth_estimation(outputs, target_sizes=[(height, width)])
        raw = result["predicted_depth"].cpu().numpy().astype(np.float32, copy=False)
        _, low, high = normalize_depth(raw, self.percentiles)
        return raw, {"native_size": [width, height], "input_size": list(size),
                     "p_low": low, "p_high": high, "degenerate": high <= low}
