import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("size", [(1536, 662), (1030, 703)])
def test_P08_evidence_on_uit(size):
    if "GEOCERA_SHARED_SMOKE" not in os.environ:
        pytest.skip("Requires a Slurm GPU worker with a verified model lock")
    from geocera.shared import smoke
    result = smoke("p08", size, Path(os.environ["GEOCERA_SHARED_SMOKE"]))
    assert result["classes"] == 124
    assert result["controls"] == 8
    assert result["regional_rows"] == 1
