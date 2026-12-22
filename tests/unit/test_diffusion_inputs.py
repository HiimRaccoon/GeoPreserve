import numpy as np
import pytest

from geocera.models.diffusion import prepare_inputs


@pytest.mark.parametrize("height,width,padded", [(662, 1536, (664, 1536)), (703, 1030, (704, 1032))])
def test_pad_only_right_bottom(height, width, padded):
    src = np.zeros((height, width, 3), dtype=np.uint8)
    src[-2] = 23
    edit = np.zeros((height, width), dtype=bool)
    edit[8:-8, 8:-8] = True
    inputs = prepare_inputs(src, edit, src.astype(np.float32) / 255)
    assert inputs.rgb.shape[:2] == padded
    assert np.array_equal(inputs.rgb[:height, :width], src)
    assert np.array_equal(inputs.rgb[height, :width], src[-2])
    assert not inputs.edit[height:].any() and not inputs.edit[:, width:].any()
    assert inputs.keep[height:].all() and inputs.keep[:, width:].all()
