import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("width,height", [(1536, 662), (1030, 703)])
def test_diffusion_real_uit_both_resolutions(width, height):
    from geocera.models.diffusion import run_smoke
    directory = os.environ.get("GEOCERA_MODEL_SMOKE")
    if directory is None:
        pytest.skip("Requires a UIT allocation and warmed cache")
    result = run_smoke(Path(directory), Path("configs/base.json"), width, height)
    assert {key: item["active_steps"] for key, item in result.items()} == {
        "A": 30, "B": 32, "C": 35, "D": 40,
    }
    for row in result.values():
        assert row["unet_input"][1] == 9 and row["controlnet_input"][1] == 4
        assert row["output_size"] == [width, height]
        assert row["tf32"] is False
        assert row["dtypes"] == {"unet": "torch.float16", "controlnet": "torch.float16",
                                 "text_encoder": "torch.float16", "vae": "torch.float32"}
