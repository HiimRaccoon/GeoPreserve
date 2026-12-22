"""CPU feasibility only, for inspecting route inputs before image generation."""

import numpy as np

from geocera.evidence.regions import ROADS, SKY
from geocera.evidence.scoring import ORDER


def permissions(rows, masks, protected, method, condition):
    unset = ORDER["semantic"]
    result = np.full(protected.shape, unset, dtype=np.uint8)
    for row, mask in zip(rows, masks, strict=True):
        np.minimum(result, ORDER[row["permissions"][condition][method]], out=result, where=mask)
    result[(result == unset) | protected] = ORDER["keep"]
    return result


def feasible_routes(overcast, other, sky, road, brightness, settings, stride):
    def valid_edit(caps):
        edit = caps != ORDER["keep"]
        return (settings["min_edit_fraction"] <= edit.mean() < 1
                and edit[::stride, ::stride].any())

    allowed = set()
    threshold = settings["min_inpaint_fraction"]
    if valid_edit(overcast) and ((overcast == ORDER["inpaint"]) & sky).mean() >= threshold:
        allowed.add("A")
    if valid_edit(other):
        repaint = other == ORDER["inpaint"]
        if (repaint & road).mean() >= threshold:
            allowed.add("B")
        if (repaint & (sky | road)).mean() >= threshold:
            allowed.add("C")
            if brightness > settings["night_median"]:
                allowed.add("D")
    return allowed


def source_routes(rows, masks, protected, brightness, config, method):
    sky = masks[[i for i, row in enumerate(rows) if row["semantic_label"] in SKY]].any(axis=0)
    road = masks[[i for i, row in enumerate(rows) if row["semantic_label"] in ROADS]].any(axis=0)
    maps = [permissions(rows, masks, protected, method, code) for code in "AB"]
    return maps, feasible_routes(*maps, sky, road, brightness, config["routing"], config["diffusion"]["pad_multiple"])
