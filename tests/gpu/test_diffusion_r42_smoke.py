import os
from pathlib import Path

import pytest

from geocera.artifacts import open_artifact, read_records
from geocera.config import ADAPTIVE_GENERATION
from geocera.generation.runner import verified_result


@pytest.mark.gpu
def test_r42_generation_smoke():
    setting = os.environ.get("GEOCERA_R42_SMOKE")
    if not setting:
        pytest.skip("Set GEOCERA_R42_SMOKE to the UIT generation directory")
    root = Path(setting)
    rows = read_records(open_artifact(root / "generated-0-of-1.jsonl", "generated"))
    sizes = {(1536, 662): (83, 192), (1030, 703): (88, 129)}
    inference, exposure, t = set(), set(), set()
    for row in rows:
        result = verified_result(root / row["result_path"], row["output_id"])
        size = (result["width"], result["height"])
        assert result["generation_mode"] == ADAPTIVE_GENERATION
        assert result["keep_pixel_error"] == 0
        if result["route"] == "exposure_only":
            (t if result["method"] == "T" else exposure).add(size)
            assert result["proposal_key"] is None and result["effective_active_steps"] == 0
            continue
        observed = result["observed"]
        assert result["method"] != "T"
        if result["zero_effective_support"]:
            assert result["effective_active_steps"] == 0
            continue
        inference.add((result["method"], result["executed_condition"], size))
        assert observed["unet_input"] == [2, 9, *sizes[size]]
        assert observed["controlnet_input"] == [2, 4, *sizes[size]]
        assert observed["active_steps"] == result["latent_active_steps"] > 0
        assert not observed["tf32"] and max(observed["token_lengths"]) <= 77
        assert observed["dtypes"] == {"unet": "torch.float16", "controlnet": "torch.float16",
                                      "text_encoder": "torch.float16", "vae": "torch.float32"}
        assert result["peak_allocated_bytes"] > 0 and result["runtime_seconds"] > 0
    assert {size for _, _, size in inference} == set(sizes)
    assert {code for _, code, _ in inference} == set("ABCD")
    assert {method for method, _, _ in inference} == {"B1", "B2", "B3"}
    assert exposure == t == set(sizes)
