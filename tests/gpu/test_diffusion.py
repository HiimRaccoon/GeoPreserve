"""Validate the artifacts of the eight native Phase 5 CUDA smoke routes."""

import os
from pathlib import Path

import pytest

from geocera.artifacts import open_artifact, read_records
from geocera.generation.runner import verified_result


@pytest.mark.gpu
def test_phase5_generation_smoke():
    root_setting = os.environ.get("GEOCERA_PHASE5_SMOKE")
    if not root_setting:
        pytest.skip("Set GEOCERA_PHASE5_SMOKE to the completed UIT smoke run")
    root = Path(root_setting)
    ref = open_artifact(root / "generated-0-of-1.jsonl", "generated")
    rows = read_records(ref)
    sizes = {(1536, 662): (83, 192), (1030, 703): (88, 129)}
    steps = dict(zip("ABCD", (30, 32, 35, 40), strict=True))
    observed = set()
    for row in rows:
        path = root / row["result_path"]
        result = verified_result(path, row["output_id"])
        size = result["width"], result["height"]
        code = result["executed_condition"]
        metadata = result["observed"]
        observed.add((*size, code))
        assert result["phase"] == "smoke"
        assert result["keep_pixel_error"] == 0
        assert metadata["unet_input"] == [2, 9, *sizes[size]]
        assert metadata["controlnet_input"] == [2, 4, *sizes[size]]
        assert metadata["active_steps"] == steps[code]
        assert max(metadata["token_lengths"]) <= 77
        assert (path.parent / "review.png").is_file()
    assert len(rows) == 8
    assert observed == {(*size, code) for size in sizes for code in steps}
    assert any(verified_result(root / row["result_path"], row["output_id"])["peak_allocated_bytes"] > 0
               for row in rows)
