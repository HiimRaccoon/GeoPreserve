import numpy as np
import pytest

from geocera.data.ui_mask import Layout, apply_ui, exclude_ui, restore_ui, ui_pixels
from geocera.evidence.controls import control_positions, shifted_mask


def layout():
    return Layout(
        {"8x12": {"shapes": [
            {"name":"compass","kind":"disk","x":2,"y":3,"radius":1.2},
            {"name":"zoom","kind":"capsule","x":2,"y":8,"end_y":10,"radius":1.2}
        ], "existing_right": [[6, 1, 8, 4]]}},
        (128, 128, 128),
    )


def test_only_left_controls_change_and_source_is_not_modified():
    source = np.full((12,8,3), 27, np.uint8)
    source[1:4, 6:8] = (126,127,128)
    old = source.copy()
    ui = ui_pixels(layout(), 8, 12)
    masked = apply_ui(source, ui, layout().color)
    assert np.array_equal(source, old)
    assert masked.shape == source.shape
    assert np.all(masked[ui.fill] == 128)
    assert np.array_equal(masked[~ui.fill], source[~ui.fill])
    assert ui.fill[2,1] and not ui.fill[5,1]
    assert ui.locked[2,6] and not ui.fill[2,6]
    with pytest.raises(ValueError, match="layout"):
        ui_pixels(layout(), 7, 12)


def test_diffusion_masks_and_output_preserve_the_full_ui():
    ui = ui_pixels(layout(), 8, 12)
    keep = np.zeros((12,8), bool)
    light = np.ones((12,8), bool)
    repaint = np.zeros((12,8), bool)
    k, l, r = exclude_ui(keep, light, repaint, ui.locked)
    assert np.array_equal(k, ui.locked)
    assert not l[ui.locked].any() and not r.any()
    source = apply_ui(np.full((12,8,3), 53, np.uint8), ui, layout().color)
    generated = restore_ui(np.zeros_like(source), source, ui.locked)
    assert np.array_equal(generated[ui.locked], source[ui.locked])
    assert not generated[~ui.locked].any()


def test_area_controls_are_uniform_over_positions_that_exclude_ui():
    region = np.zeros((3, 4), bool)
    region[1, 1:3] = True
    ui = np.zeros_like(region)
    ui[0, 1] = True
    ui[2, 3] = True
    available = control_positions(region, 42, 99, ui)
    assert set(available) == {(-1,0),(1,0),(1,-1),(-1,1),(0,1)}
    assert all(not (shifted_mask(region, shift) & ui).any() for shift in available)
    with pytest.raises(ValueError, match="overlaps"):
        control_positions(ui, 42, 8, ui)
