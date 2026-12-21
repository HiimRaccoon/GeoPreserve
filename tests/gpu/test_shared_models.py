import os
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("size", [(1536, 662), (1030, 703)])
def test_P07_models_on_uit(size):
    if "GEOCERA_SHARED_SMOKE" not in os.environ:
        pytest.skip("Requires a Slurm GPU worker with a verified model lock")
    from geocera.shared import smoke
    result = smoke("p07", size, Path(os.environ["GEOCERA_SHARED_SMOKE"]))
    assert result["depth_shape"] == list(reversed(size))
    assert result["embedding_shape"] == [768]
    assert result["masks_shape"][-2:] == list(reversed(size))
