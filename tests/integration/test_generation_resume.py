from pathlib import Path

import numpy as np
import pytest

from geocera.config import load_config
from geocera.generation import runner
from geocera.records import RunContext
from geocera.telemetry import DeviceProbe


def test_retry_after_png_and_skip_completed_exposure_slot(tmp_path, monkeypatch):
    config = load_config(Path("configs/base.json")).scientific
    rgb = np.full((12, 14, 3), 128, dtype=np.uint8)
    protect = np.zeros(rgb.shape[:2], dtype=bool)
    source = rgb, [], [], protect, protect
    route = {"route": "exposure_only", "method": "T", "gain": .55, "noise_seed": 42}
    path = tmp_path / "run" / "T" / "1-0" / "result.jsonl"
    ctx = RunContext("run", "main", tmp_path / "cost")
    publish = runner.commit_artifact

    def fail(*_):
        raise RuntimeError("interrupted before marker")

    def generate():
        return runner.generate_slot(path, "test", [], route, config, source, None, fail,
                                    ctx, DeviceProbe("cpu"), False)

    monkeypatch.setattr(runner, "commit_artifact", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate()
    assert (path.parent / "synthetic.png").is_file()
    assert not path.exists()
    monkeypatch.setattr(runner, "commit_artifact", publish)
    result = generate()
    assert result["attempt"] == 2 and result["noise_seed"] == 42
    assert generate() == result
    with pytest.raises(ValueError, match="identity"):
        runner.verified_result(path, "stale")


def test_recomposition_reuses_the_same_proposal_across_output_runs(tmp_path):
    config = load_config(Path("configs/base.json")).scientific
    rgb = np.full((25, 31, 3), 96, dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[3:-3, 4:-4] = True
    ui = np.zeros_like(mask)
    ui[:, -1] = True
    row = {"region_id": "sky", "detector_score": 1, "permissions": {"A": {"B3": "inpaint"}}}
    source = rgb, [row], [mask], ui, ui
    depth = np.indices(mask.shape)[0].astype(np.float32)
    route = {"route": "diffusion", "method": "B3", "gain": .8, "noise_seed": 91,
             "executed_condition": "A", "slot_id": "1:0", "source_id": "source"}
    seeds = []

    def propose(inputs, settings, condition, seed):
        seeds.append(seed)
        return np.ones(inputs.rgb.shape, dtype=np.float32), {"active_steps": 30}

    for run in ("first", "second"):
        result = runner.generate_slot(tmp_path / run / "B3" / "1-0" / "result.jsonl",
                                      run, ["same proposal model"], route, config, source, depth,
                                      propose, RunContext(run, "verification", tmp_path / "cost"),
                                      DeviceProbe("cpu"), True)
        assert result["keep_pixel_error"] == 0
        assert (tmp_path / run / "B3" / "1-0" / "review.png").is_file()
    assert seeds == [91]
