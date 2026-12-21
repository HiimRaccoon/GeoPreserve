import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("size", [(1536, 662), (1030, 703)])
def test_P08_evidence_on_uit(size):
    if "GEOCERA_SHARED_SMOKE" not in os.environ:
        pytest.skip("Requires a Slurm GPU worker with a verified model lock")
    from geocera.artifacts import open_artifact, read_records
    from geocera.data.ui_mask import Layout, ui_pixels
    from geocera.evidence.controls import shifted_mask
    from geocera.shared import smoke

    result = smoke("p08", size, Path(os.environ["GEOCERA_SHARED_SMOKE"]))
    assert result["classes"] == 124
    assert result["controls"] == 8
    assert result["regional_rows"] == 1
    layout_ref = open_artifact(Path(os.environ["GEOCERA_SHARED_UI_LAYOUT"]), "ui_layout")
    assert result["ui_layout_sha256"] == layout_ref.sha256
    width, height = size
    record, = read_records(layout_ref)
    locked = ui_pixels(Layout.from_record(record), width, height).locked
    mask = np.zeros((height, width), dtype=bool)
    mask[20:80, 40:200] = True
    region, = result["score"]["regions"]
    assert not any(np.any(shifted_mask(mask, control["offset"]) & locked) for control in region["controls"])
