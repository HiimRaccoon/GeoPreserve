"""Native-coordinate scoring regions and the fixed semantic prior."""

import numpy as np

from geocera.models.segmentation import box_mask

LIGHT = {"building", "house", "storefront", "tree", "vegetation"}
ROADS = {"road", "sidewalk"}
SKY = {"sky", "cloud"}
EDITABLE = LIGHT | ROADS | SKY
# Across conditions, a road can be Light only while sky remains Inpaint.
PRIOR_ORDER = {**dict.fromkeys(LIGHT, 1), **dict.fromkeys(ROADS, 2), **dict.fromkeys(SKY, 3)}


def permission_ceiling(label, condition):
    if label in LIGHT or (label in ROADS and condition == "A"):
        return "light_only"
    if label in ROADS or label in SKY:
        return "inpaint"
    return "keep"


def scoring_regions(records, masks, protected, evidence):
    blocked = protected.copy()
    for record, mask in zip(records, masks, strict=True):
        if record["tier"] == "scene":
            continue
        if record["tier"] == "T1" or record["semantic_label"] not in EDITABLE or not mask.any():
            blocked |= mask if mask.any() else box_mask(record["box_xyxy"], mask.shape)
    shape = blocked.shape
    grid = evidence["grid"]
    lower = {rank: np.zeros(shape, dtype=bool) for rank in (1, 2, 3)}
    for record, mask in zip(records, masks, strict=True):
        priority = PRIOR_ORDER.get(record["semantic_label"])
        if priority and record["tier"] in {"T2", "T3"}:
            for rank in range(priority + 1, 4):
                lower[rank] |= mask
    result, effective = [], []
    for record, mask in zip(records, masks, strict=True):
        label = record["semantic_label"]
        if record["tier"] not in {"T2", "T3"} or label not in EDITABLE:
            continue
        trimmed = mask & ~blocked & ~lower[PRIOR_ORDER[label]]
        if not trimmed.any():
            continue
        parts = [(None, trimmed)]
        if trimmed.mean() > evidence["large_fraction"]:
            parts = []
            for row in range(grid):
                for column in range(grid):
                    y = slice(row * shape[0] // grid, (row + 1) * shape[0] // grid)
                    x = slice(column * shape[1] // grid, (column + 1) * shape[1] // grid)
                    if trimmed[y, x].any():
                        tile = np.zeros(shape, dtype=bool)
                        tile[y, x] = trimmed[y, x]
                        parts.append(([row, column], tile))
        for tile, region in parts:
            region_id = record["region_id"]
            if tile is not None:
                region_id += f":{tile[0]}:{tile[1]}"
            fraction = float(region.mean())
            result.append({"region_id": region_id, "parent_region_id": record["region_id"],
                           "semantic_label": label, "tile": tile, "area_fraction": fraction,
                           "too_small": fraction < evidence["tiny_fraction"]})
            effective.append(region)
    return result, np.stack(effective) if effective else np.empty((0, *shape), dtype=bool)
