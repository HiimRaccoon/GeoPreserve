"""Native-resolution permissions and deterministic Light-only ownership."""

import numpy as np

from geocera.evidence.scoring import ORDER

KEEP, LIGHT, INPAINT = (ORDER[key] for key in ("keep", "light_only", "inpaint"))


def permissions(rows, masks, protected, method, condition):
    unset = ORDER["semantic"]
    result = np.full(protected.shape, unset, dtype=np.uint8)
    for row, mask in zip(rows, masks, strict=True):
        np.minimum(result, ORDER[row["permissions"][condition][method]], out=result, where=mask)
    result[(result == unset) | protected] = KEEP
    return result


def light_owners(rows, masks, caps, method, condition):
    owners = np.full(caps.shape, -1, dtype=np.int32)
    ordered = sorted(range(len(rows)),
                     key=lambda index: (-rows[index]["detector_score"], rows[index]["region_id"]))
    light = caps == LIGHT
    for index in ordered:
        if rows[index]["permissions"][condition][method] == "light_only":
            owners[light & (owners == -1) & masks[index]] = index
    if np.any(light & (owners == -1)):
        raise ValueError("Light-only pixel without a contributing region")
    return owners
