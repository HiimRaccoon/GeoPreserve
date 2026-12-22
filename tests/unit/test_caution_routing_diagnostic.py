import numpy as np
import pytest

from scripts.diagnose_caution import (
    EXPOSURE, KEEP, LIGHT, INPAINT, feasible_conditions, permission_map, region_permission, select_route,
)


def road_region(u=.25, controls=4, too_small=False, b3_cap="semantic"):
    return {
        "semantic_label": "road", "too_small": too_small, "controls": [{}] * controls,
        "B2": {"u": u, "cap": "semantic"},
        "B3": {"u": 1.2 if b3_cap == "keep" else u, "cap": b3_cap},
        "permissions": {code: {"B1": "light_only", "B2": "light_only",
                               "B3": "keep" if b3_cap == "keep" else "light_only"} for code in "ABCD"},
    }


@pytest.mark.parametrize(("policy", "method", "code", "margin", "u", "controls", "tiny", "blank", "expected"), [
    ("C0", "B2", "B", .1, .25, 4, False, False, LIGHT),
    ("C1", "B2", "B", -.1, .25, 4, False, False, INPAINT),
    ("C1", "B3", "D", .1, .25, 4, False, False, INPAINT),
    ("C1", "B2", "A", .1, .25, 4, False, False, LIGHT),
    ("C1", "B1", "C", .1, .25, 4, False, False, LIGHT),
    ("C1", "B2", "C", .1, .250001, 4, False, False, LIGHT),
    ("C1", "B2", "D", .1, .25, 3, False, False, LIGHT),
    ("C1", "B2", "B", .1, .25, 4, True, False, LIGHT),
    ("C2", "B1", "B", .1, .46, 4, False, False, INPAINT),
    ("C2", "B2", "B", .1, .46, 4, False, False, INPAINT),
    ("C2", "B2", "B", 0, .25, 4, False, False, LIGHT),
    ("C2", "B1", "B", .1, .25, 4, False, True, LIGHT),
    ("C1", "B3", "B", .1, .25, 8, False, True, LIGHT),
])
def test_caution_changes_only_its_road_cap(policy, method, code, margin, u, controls, tiny, blank, expected):
    flags = {"caution_reasons": ["top1_mismatch", "weak_confuser"] if margin > 0 else ["nonpositive_margin"],
             "margin": margin, "all_scores_uninformative": blank}
    assert region_permission(policy, method, code, road_region(u, controls, tiny), flags, 4) == expected


def test_hierarchical_keeps_evidence_and_nonroad_permissions():
    flags = {"caution_reasons": ["weak_confuser"], "margin": .1, "all_scores_uninformative": False}
    assert region_permission("C2", "B3", "B", road_region(b3_cap="keep"), flags, 4) == KEEP
    region = {**road_region(), "semantic_label": "tree"}
    assert region_permission("C2", "B2", "B", region, flags, 4) == LIGHT


def test_permission_map_reserves_unknown_and_protected_pixels_and_takes_minimum():
    protected = np.array([[False, False, True, False, False]])
    masks = np.array([[[True, True, True, False, False]], [[False, True, False, True, False]]])
    assert permission_map((INPAINT, LIGHT), masks, protected).tolist() == [[INPAINT, LIGHT, KEEP, LIGHT, KEEP]]


def test_feasibility_uses_latent_edit_scene_brightness_and_required_inpaint_type():
    cfg = {"min_edit_fraction": .05, "min_inpaint_fraction": .05, "covered_fraction": .5, "night_median": .25}
    mask = np.zeros((16, 16), np.uint8)
    mask[1:9, 1:9] = INPAINT
    road = mask == INPAINT
    sky = np.zeros_like(road)
    assert feasible_conditions(mask, mask, sky, road, .25, .49, cfg, 8) == {"B", "C"}
    assert feasible_conditions(mask, mask, sky, road, .25001, .49, cfg, 8) == {"B", "C", "D"}
    assert feasible_conditions(mask, mask, sky, road, .5, .5, cfg, 8) == set()
    assert feasible_conditions(mask, mask, road, sky, .5, 0, cfg, 8) == {"A", "C", "D"}
    unsampled = np.zeros_like(mask)
    unsampled[1:8, 1:8] = INPAINT
    assert feasible_conditions(unsampled, unsampled, sky, unsampled > 0, .5, 0, cfg, 8) == set()


def test_route_honors_feasible_request_then_prefers_unused_successor():
    order = ["B", "D", "A", "C"]
    assert select_route("D", order, {"B", "C", "D"}, {"D"}) == "D"
    assert select_route("D", order, {"B", "C"}, set()) == "C"
    assert select_route("D", order, {"B", "C"}, {"C"}) == "B"
    assert select_route("D", order, {"B", "C"}, {"B", "C"}) == "C"
    assert select_route("D", order, set(), set()) == EXPOSURE
