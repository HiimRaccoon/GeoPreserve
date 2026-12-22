import numpy as np

from geocera.models.segmentation import Detection, filter_road_marking
from geocera.evidence.runner import merge_cosines, reuse_cosines
from geocera.evidence.scoring import derive_evidence
from geocera.routing_preview import feasible_routes


def test_broad_road_mask_keeps_paint_and_leaves_asphalt_available():
    road = np.zeros((48, 96), bool)
    road[12:, 4:92] = True
    rgb = np.full((48, 96, 3), 110, np.uint8)
    rgb[18:44, 45:48] = 225
    mark = Detection("T1", "unknown:road", (4, 12, 92, 48), .55)
    result, action = filter_road_marking(mark, road, road, rgb)
    assert action == "road_surface_trimmed"
    assert result[30, 46] and not result[30, 55]
    assert np.count_nonzero(result) < road.sum() / 3


def test_unknown_distant_from_road_and_narrow_marking_are_kept():
    road = np.zeros((40, 60), bool)
    road[20:] = True
    rgb = np.full((40, 60, 3), 90, np.uint8)
    mask = np.zeros_like(road)
    mask[6:12, 8:11] = True
    unknown = Detection("T1", "unknown:road", (8, 6, 11, 12), .6)
    retained, action = filter_road_marking(unknown, mask, road, rgb)
    assert np.array_equal(retained, mask) and action == "none"
    thin = road.copy()
    thin[:, 3:] = False
    marking = Detection("T1", "lane marking", (0, 20, 3, 40), .8)
    retained, _ = filter_road_marking(marking, thin, road, rgb)
    assert np.array_equal(retained, thin)


def test_c2_does_not_restrict_positive_margin_for_top1_or_weak_confuser():
    cfg = {"caution_policy": "hierarchical", "threshold_floor": .0001, "controls_min": 4,
           "control_quantile": .9, "keep_boundary": 1., "light_boundary": .5}
    desc = [{"region_id": "r", "semantic_label": "road", "too_small": False, "variant_index": 1,
             "controls": [{"variant_index": j} for j in range(2, 6)]}]
    cosines = np.array([[.8, .4, .9], [.801, .405, .9], *([[.8, .4, .9]] * 4)])
    out = derive_evidence(cosines, desc, 0, {"confuser_id": 1, "weak_flag": True}, cfg)
    assert out["flags"]["caution_reasons"] == ["top1_mismatch", "weak_confuser"]
    assert not out["flags"]["caution"]
    assert out["regions"][0]["permissions"]["B"]["B1"] == "inpaint"


def test_official_preview_ignores_scene_and_enforces_typed_five_percent():
    caps = np.zeros((20, 20), np.uint8)
    caps[:2] = 2
    road = caps == 2
    sky = np.zeros_like(road)
    routing = {"min_edit_fraction": .05, "min_inpaint_fraction": .05, "night_median": .25}
    assert feasible_routes(caps, caps, sky, road, .25, routing, 8) == {"B", "C"}


def test_raw_variant_reuse_rejects_changed_mask_and_preserves_control_indices():
    old_rows = [
        {"region_id": "r0", "variant_index": 1, "control_seed": 7,
         "controls": [{"variant_index": 2, "offset": [3, 0]}]},
        {"region_id": "r1", "variant_index": 3, "control_seed": 8, "controls": []},
    ]
    old = {"masks": np.array([[10], [20]], dtype=np.uint8),
           "cosines": np.array([[.1], [.2], [.3], [.4]])}
    geometry = [{"region_id": "r1"}, {"region_id": "r0"}]
    selected = reuse_cosines(geometry, np.array([[21], [10]], dtype=np.uint8), {"regions": old_rows}, old)
    assert set(selected) == {1}
    fresh = [{"variant_index": 1, "control_seed": 8, "controls": []}]
    cosines, rows = merge_cosines(geometry, selected, fresh, np.array([[.9], [.5]]), old["cosines"][0])
    assert cosines.ravel().tolist() == [.1, .5, .2, .3]
    assert rows[0]["region_id"] == "r1" and rows[0]["variant_index"] == 1
    assert rows[1]["controls"] == [{"variant_index": 3, "offset": [3, 0]}]
