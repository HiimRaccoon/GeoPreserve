import numpy as np
import pytest

from geocera.models.diffusion import clamp_differential, differential_schedule_steps, prepare_differential_inputs


@pytest.mark.parametrize("shape,padded_shape", [((662, 1536), (664, 1536)), ((703, 1030), (704, 1032))])
def test_differential_pad_keeps_native_geometry(shape, padded_shape):
    rgb = np.full((*shape, 3), 128, dtype=np.uint8)
    strength = np.zeros(shape, dtype=np.float32)
    strength[-1, -1] = .45
    inputs, padded = prepare_differential_inputs(rgb, strength, rgb)
    assert inputs.rgb.shape == (*padded_shape, 3)
    assert inputs.depth.shape == inputs.rgb.shape
    assert inputs.edit.sum() == 1 and inputs.edit[-1, -1] == (shape == padded_shape)
    assert np.array_equal(padded[:shape[0], :shape[1]], strength)
    assert np.count_nonzero(padded) == 1
    assert np.array_equal(~inputs.edit, inputs.keep)


def test_schedule_and_last_step_keep_positive_subthreshold_cells():
    strength = np.array([0, .01, .02, .45], np.float32)
    assert differential_schedule_steps(np.zeros(2), 50) == (0, 50, [])
    assert differential_schedule_steps(np.array([.46], np.float32), 50)[0] == 23
    active_steps, start, thresholds = differential_schedule_steps(strength, 50)
    assert (active_steps, start, thresholds[0], thresholds[-1]) == (22, 28, .44, .02)
    active = (strength >= thresholds[-1] - 1e-6).astype(np.float32)
    mask_any = (strength > 0).astype(np.float32)
    original = np.array([1, 2, 3, 4], np.float32)
    noise = np.array([10, 20, 30, 40], np.float32)
    updated = original * 2

    class Scheduler:
        def add_noise(self, value, sample, timestep):
            assert value is original and sample is noise
            return value + sample * timestep

    previous = clamp_differential(Scheduler(), updated, original, noise, active, mask_any, 3)
    final = clamp_differential(Scheduler(), updated, original, noise, active, mask_any, None)
    assert previous.tolist() == [31, 62, 6, 8]
    assert final.tolist() == [1, 4, 6, 8]
