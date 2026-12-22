from pathlib import Path

import numpy as np

from geocera.config import load_config
from geocera.generation.policy import light_owners, permissions
from geocera.generation.routing import plan_source, select_route
from geocera.routing_preview import feasible_routes

CONFIG = load_config(Path("configs/base.json")).scientific


def test_permissions_choose_minimum_and_light_uses_score_then_id():
    masks = np.array([[[1, 1, 0, 0]], [[1, 1, 1, 0]], [[0, 1, 1, 1]]], dtype=bool)
    rows = [{"detector_score": score, "region_id": region,
             "permissions": {"A": {"B3": permission}}}
            for score, region, permission in [(1, "a", "light_only"), (3, "b", "inpaint"),
                                               (2, "c", "light_only")]]
    policy = permissions(rows, masks, np.array([[False, False, False, True]]), "B3", "A")
    assert policy.tolist() == [[1, 1, 1, 0]]
    assert light_owners(rows, masks, policy, "B3", "A").tolist() == [[0, 2, 2, -1]]
    rows[2]["detector_score"] = 1
    assert light_owners(rows, masks, policy, "B3", "A").tolist() == [[0, 0, 2, -1]]


def test_routing_thresholds_are_inclusive_except_night_median_and_need_latent_pixel():
    sky = np.zeros((20, 20), dtype=bool)
    sky[:4, :5] = True
    roads = np.zeros_like(sky)
    caps = sky.astype(np.uint8) * 2
    settings = CONFIG["routing"]
    assert feasible_routes(caps, caps, sky, roads, .25, settings, 8) == {"A", "C"}
    assert feasible_routes(caps, caps, sky, roads, .25001, settings, 8) == {"A", "C", "D"}
    shifted = np.roll(caps, 1, axis=0)
    assert feasible_routes(shifted, shifted, shifted > 0, roads, .3, settings, 8) == set()
    assert select_route("C", ["A", "D", "C", "B"], {"A", "B"}, {"B"}) == "A"


def test_exposure_gains_are_a_source_permutation_and_t_follows_b3():
    slots = [{"slot_id": f"4:{index}", "class_id": 4, "slot_index": index, "source_id": "x",
              "requested_condition": code, "condition_order": list("ABCD")}
             for index, code in enumerate("ABCD")]
    rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    protected = np.zeros((16, 16), dtype=bool)
    routes = plan_source(slots, [], np.empty((0, 16, 16), bool), protected, rgb, CONFIG)
    gains = []
    for row in slots:
        b3, t = (routes[m, row["slot_id"]] for m in ("B3", "T"))
        assert b3["gain"] == t["gain"]
        assert t["route"] == b3["route"] == "exposure_only"
        gains.append(b3["gain"])
    assert sorted(gains) == CONFIG["routing"]["fallback_gains"]
