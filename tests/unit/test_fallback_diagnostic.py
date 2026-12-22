import numpy as np

from scripts.diagnose_fallback import (
    active_conditions, c2_caps, causes_at_five_percent, condition_profile, semantic_geometry,
)
from scripts.diagnose_caution import INPAINT, KEEP, LIGHT


CFG = {"min_edit_fraction": .05, "min_inpaint_fraction": .05, "covered_fraction": .5, "night_median": .25}


def test_threshold_sweep_preserves_edit_gate_and_can_recover_small_typed_mask():
    permissions = np.zeros((20, 20), np.uint8)
    permissions[:2] = LIGHT
    permissions[0, :8] = INPAINT
    sky = permissions == INPAINT
    road = np.zeros_like(sky)
    profile = condition_profile(permissions, permissions, sky, road, .25, .1, 8)
    assert active_conditions(profile, CFG, .05) == set()
    assert active_conditions(profile, CFG, .02) == {"A", "C"}
    assert active_conditions(profile, CFG, .01) == {"A", "C"}
    just_inpaint = np.where(sky, INPAINT, KEEP)
    profile = condition_profile(just_inpaint, just_inpaint, sky, road, .7, .1, 8)
    assert active_conditions(profile, CFG, .01) == set()
    assert active_conditions(profile, CFG, .01, {"min_edit"}) == {"A", "C", "D"}


def test_area_relaxation_never_accepts_without_typed_inpaint():
    edit = np.full((16, 16), LIGHT, np.uint8)
    sky = np.ones(edit.shape, bool)
    profile = condition_profile(edit, edit, sky, ~sky, .9, 0, 8)
    assert active_conditions(profile, CFG, .05, {"min_inpaint"}) == set()


def test_permission_relaxations_hold_other_caps_fixed():
    region = {"semantic_label": "road", "B2": {"cap": "keep"}}
    flags = {"margin": -.1, "all_scores_uninformative": True}
    assert c2_caps([region], flags, "B2", "B", {"caution"}) == (KEEP,)
    assert c2_caps([region], flags, "B2", "B", {"xai"}) == (LIGHT,)
    assert c2_caps([region], flags, "B2", "B", {"xai", "caution"}) == (LIGHT,)
    assert c2_caps([region], flags, "B2", "B", {"xai", "caution", "uninformative"}) == (INPAINT,)
    assert c2_caps([region], flags, "B1", "A", {"caution", "uninformative"}) == (LIGHT,)


def test_geometry_bound_keeps_t1_and_ui_and_existing_pixel_rights():
    protected = np.array([[True, False, False, False]])
    raw_sky = np.array([[True, True, False, False]])
    raw_road = np.array([[False, False, True, True]])
    road = np.array([[False, False, True, False]])
    sky = np.zeros_like(road)
    base = np.array([[KEEP, LIGHT, KEEP, LIGHT]])
    a, b, new_sky, new_road = semantic_geometry(base, base, sky, road, raw_sky, raw_road, protected,
                                                 {"margin": 0, "all_scores_uninformative": False})
    assert a.tolist() == b.tolist() == [[KEEP, INPAINT, KEEP, LIGHT]]
    assert new_sky.tolist() == [[False, True, False, False]]
    assert new_road.tolist() == [[False, False, True, True]]


def test_primary_reason_separates_joint_and_multiple_independent_rescues():
    assert causes_at_five_percent(False, True, True, True, {"xai"}, True, False) == "xai"
    assert causes_at_five_percent(False, True, True, True, {"xai", "min_inpaint"}, True, False) == "multiple_single"
    assert causes_at_five_percent(False, True, True, True, set(), True, False) == "joint_only"
    assert causes_at_five_percent(True, False, False, False, set(), False, False) == "covered"
    assert causes_at_five_percent(False, False, False, False, set(), False, False) == "no_detection"
