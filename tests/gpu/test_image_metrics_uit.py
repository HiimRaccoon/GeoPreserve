"""Smoke LPIPS, DINOv3 and native depth on a Phase 5 output on UIT."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geocera.artifacts import open_artifact, read_records
from geocera.generation.runner import read_png
from geocera.metrics.image import Models, depth_consistency


@pytest.mark.gpu
def test_phase5_metric_models():
    options = os.environ.get("GEOCERA_PHASE5_METRICS")
    if not options:
        pytest.skip("Set GEOCERA_PHASE5_METRICS to the locked UIT model and smoke paths")
    args = SimpleNamespace(**{key: Path(value) for key, value in json.loads(Path(options).read_text()).items()})
    models = Models(args)
    rows = read_records(open_artifact(args.smoke / "generated-0-of-1.jsonl", "generated"))
    path = args.smoke / rows[0]["result_path"]
    result, = read_records(open_artifact(path, "generation"))
    size = result["height"], result["width"]
    rgb = read_png(path.parent / "source.png", size)
    synthetic = read_png(path.parent / "synthetic.png", size)
    left, right = (models.lpips_input(image) for image in (rgb, synthetic))
    assert tuple(left.shape) == (1, 3, 384, 768)
    assert abs(models.distance(left, left)) < 1e-7
    assert models.distance(left, right) > 0
    assert models.dino([rgb, synthetic]).shape == (2, 768)
    raw, _ = models.depth(rgb)
    generated, _ = models.depth(synthetic)
    value, reason = depth_consistency(raw, generated, np.ones(size, bool), [2, 98])
    assert raw.shape == generated.shape == size
    assert reason is None and 0 <= value <= 1
