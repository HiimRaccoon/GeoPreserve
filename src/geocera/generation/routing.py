"""Select execution routes before any image is generated."""

import random

import numpy as np

from geocera.randomness import child_seed
from geocera.routing_preview import source_routes

EXPOSURE = "Exposure Only"
METHODS = ("B1", "B2", "B3")


def select_route(requested, order, feasible, used):
    if requested in feasible:
        return requested
    start = order.index(requested) + 1
    candidates = [code for code in order[start:] + order[:start] if code in feasible]
    return next((code for code in candidates if code not in used),
                candidates[0] if candidates else EXPOSURE)


def plan_source(slots, rows, masks, protected, rgb, config):
    brightness = float(np.median(rgb.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000
    result = {}
    for method in METHODS:
        _, feasible = source_routes(rows, masks, protected, brightness, config, method)
        used = set()
        gains = list(config["routing"]["fallback_gains"])
        first = slots[0]
        rng = random.Random(child_seed(config["root_seed"], "exposure-gain",
                                       [first["class_id"], first["source_id"]]))
        remaining = []
        for slot in sorted(slots, key=lambda row: row["slot_index"]):
            requested = slot["requested_condition"]
            executed = select_route(requested, slot["condition_order"], feasible, used)
            used.add(executed)
            if executed == EXPOSURE:
                if not remaining:
                    remaining = gains.copy()
                    rng.shuffle(remaining)
                gain = remaining.pop(0)
            else:
                gain = config["diffusion"]["conditions"][executed]["gain"]
            result[method, slot["slot_id"]] = {
                **slot, "method": method, "requested_condition": requested,
                "executed_condition": None if executed == EXPOSURE else executed,
                "route": "exposure_only" if executed == EXPOSURE else "diffusion",
                "gain": gain, "feasible": sorted(feasible),
            }
    for slot in slots:
        b3 = result["B3", slot["slot_id"]]
        result["T", slot["slot_id"]] = {
            **b3, "method": "T", "route": "exposure_only", "executed_condition": None,
            "b3_executed_condition": b3["executed_condition"],
        }
    return result
