from pathlib import Path

import numpy as np
import pytest

from geocera.config import ADAPTIVE_GENERATION, LEGACY_GENERATION, generation_mode, load_config, resolved_diffusion
from geocera.generation.policy import INPAINT, permissions
from geocera.generation.strength import region_strength, strength_maps
from geocera.shared import MODEL_NAMES, stage_identity


def test_r42_resolves_locked_parameters_without_changing_shared_identity():
    legacy = load_config(Path("configs/base.json")).scientific
    science = load_config(Path("configs/r42.json")).scientific
    assert generation_mode(legacy) == LEGACY_GENERATION
    assert generation_mode(science) == ADAPTIVE_GENERATION
    assert resolved_diffusion(legacy, "A") == legacy["diffusion"]
    assert {k: v for k, v in science.items() if k != "generation"} == legacy
    for stage in ("segment", "score", "depth", "embed-train"):
        signatures = {name: "pinned" for name in MODEL_NAMES[stage]}
        assert stage_identity(stage, science, signatures) == stage_identity(stage, legacy, signatures)
    for code, values in zip("ABCD", ((6.5, .85, .80), (7, .90, .68), (7, .90, .42), (7.5, 1, .18)), strict=True):
        settings = resolved_diffusion(science, code)
        assert settings["steps"] == 50
        assert settings["negative"].startswith(legacy["diffusion"]["negative"] + ", ")
        condition = settings["conditions"][code]
        assert (condition["cfg"], condition["depth_scale"], condition["gain"]) == values
        assert condition["prompt"] != legacy["diffusion"]["conditions"][code]["prompt"]


@pytest.fixture
def settings():
    return load_config(Path("configs/r42.json")).scientific["generation"]


def test_strength_uses_only_own_evidence_and_hand_calculated_bounds(settings):
    region = {"region_id": "x", "semantic_label": "sky", "B2": {"u": .25}, "B3": {"u": .5}}
    assert region_strength("B1", region, settings) == np.float32(.8)
    assert region_strength("B1", {"semantic_label": "sky"}, settings) == np.float32(.8)
    assert region_strength("B2", {**region, "B3": {"u": "invalid"}}, settings) == np.float32(.625)
    assert region_strength("B3", {**region, "B2": {"u": "invalid"}}, settings) == np.float32(.45)
    region["semantic_label"] = "road"
    assert region_strength("B2", region, settings) == np.float32(.175)
    assert region_strength("B3", region, settings) == 0
    region["semantic_label"] = "sidewalk"
    assert region_strength("B2", region, settings) == np.float32(.15)


@pytest.mark.parametrize("value,reason", [(None, None), (None, "unknown"), (np.nan, "too_small"),
                                          (np.inf, None)])
def test_invalid_evidence_fails_on_inpaint(settings, value, reason):
    row = {"region_id": "x", "semantic_label": "sky", "B3": {"u": value, "na_reason": reason}}
    with pytest.raises(ValueError, match="Invalid B3 evidence"):
        region_strength("B3", row, settings)
    row["B3"] = {"u": None, "na_reason": "insufficient_controls"}
    assert region_strength("B3", row, settings) == 0


def test_smoothing_uses_each_methods_permissions_and_preserves_connected_mass(settings):
    width = 20
    left, middle, right = (np.broadcast_to(mask, (9, width)) for mask in
                           (np.arange(width) < 6, (np.arange(width) >= 6) & (np.arange(width) < 13),
                            np.arange(width) >= 13))
    regions = [{"region_id": name, "parent_region_id": "sky", "semantic_label": label,
                "permissions": {"A": caps}, "B2": {"u": .5}, "B3": {"u": value}}
               for name, label, caps, value in [
                   ("left", "sky", {"B1": "inpaint", "B2": "light_only", "B3": "inpaint"}, 0),
                   ("middle", "cloud", {"B1": "inpaint", "B2": "inpaint", "B3": "inpaint"}, .5),
                   ("right", "sky", {"B1": "inpaint", "B2": "inpaint", "B3": "keep"}, 0),
               ]]
    protected = np.zeros_like(left)
    protected[:, 9] = True
    for method in ("B1", "B2", "B3"):
        caps = permissions(regions, (left, middle, right), protected, method, "A")
        raw, smooth, _ = strength_maps(caps, regions, (left, middle, right), method, "A", settings)
        assert np.all(smooth[caps != INPAINT] == 0)
        assert smooth[:, :9].sum() == pytest.approx(raw[:, :9].sum(), abs=3e-4)
        assert smooth[:, 10:].sum() == pytest.approx(raw[:, 10:].sum(), abs=3e-4)
        if method == "B3":
            assert smooth[3, 5] < raw[3, 5] and smooth[3, 6] > raw[3, 6]
        else:
            assert np.array_equal(raw, smooth)
