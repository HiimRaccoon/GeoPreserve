import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("name", ["grounding_dino", "sam2", "dinov3", "streetclip",
                                  "depth", "classifier", "lpips"])
def test_configured_checkpoint_loads_on_uit(name):
    from geocera.models.registry import collect_model_smoke
    directory = os.environ.get("GEOCERA_MODEL_SMOKE")
    if directory is None:
        pytest.skip("Requires a UIT allocation and warmed cache")
    result = collect_model_smoke(name, Path(directory), Path("configs/base.json"))
    assert result["parameters"] > 0
    assert result["device"] == "cuda"
    assert result["dtype"] == "torch.float32"
    assert result["frozen"]
    if name == "dinov3":
        assert result["inference"]["input_shape"] == [1, 3, 288, 672]
        assert result["inference"]["cls_shape"] == [1, 768]
        assert result["inference"]["cls_finite"]
        assert result["inference"]["cls_norm"] > 0
