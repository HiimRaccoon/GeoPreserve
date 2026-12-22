"""Apply the proposed image with native Keep, Light-only and Inpaint masks."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .color import linear, rgb_bytes
from .policy import INPAINT, KEEP


def feather(mask, radius):
    padded = np.pad(mask, 1)
    distance = distance_transform_edt(padded)[1:-1, 1:-1]
    return np.clip((distance - 1) / radius, 0, 1).astype(np.float32)[..., None]


def _geodesic_distance_in_mask(active, seeds, max_steps):
    """Exact 8-connected geodesic distance inside `active` up to `max_steps + 1`."""
    height, width = active.shape
    dist = np.full((height, width), np.inf, dtype=np.float32)
    dist[seeds & active] = 1.0
    if not np.isfinite(dist).any():
        return dist
    diag = np.float32(np.sqrt(2.0))
    for _ in range(max_steps):
        prev = dist
        padded = np.pad(dist, 1, constant_values=np.inf)
        cand = np.minimum.reduce([
            dist,
            padded[:-2, 1:-1] + 1.0,
            padded[2:, 1:-1] + 1.0,
            padded[1:-1, :-2] + 1.0,
            padded[1:-1, 2:] + 1.0,
            padded[:-2, :-2] + diag,
            padded[:-2, 2:] + diag,
            padded[2:, :-2] + diag,
            padded[2:, 2:] + diag,
        ])
        dist = np.where(active, cand, np.inf)
        if np.array_equal(dist, prev):
            break
    return dist


def grid_inpaint_feather(caps, regions, masks, grid, radius):
    """Feather inward into INPAINT strictly from artificial 3x3 XAI grid boundaries.

    Seeds are placed only along grid cuts (`k * length // grid`) between adjacent tiles
    sharing the same `parent_region_id` where one side is INPAINT and the other is KEEP
    or LIGHT. Distance propagates geodesically strictly inside `INPAINT & parent_mask`,
    preventing any feathering into Keep/Light or across geographic object boundaries.
    """
    height, width = caps.shape
    repaint = caps == INPAINT
    blend = np.ones((height, width), dtype=np.float32)
    if radius <= 0 or not repaint.any():
        return blend[..., None]
    by_parent = {}
    for row, mask in zip(regions, masks, strict=True):
        if row.get("tile") is not None:
            pid = row["parent_region_id"]
            if pid not in by_parent:
                by_parent[pid] = mask.copy()
            else:
                by_parent[pid] |= mask
    if not by_parent:
        return blend[..., None]
    steps = int(np.ceil(radius)) + 1
    for parent_mask in by_parent.values():
        active = repaint & parent_mask
        other = (~repaint) & parent_mask
        if not active.any() or not other.any():
            continue
        seeds = np.zeros((height, width), dtype=bool)
        for number in range(1, grid):
            y_cut = number * height // grid
            if 0 < y_cut < height:
                seeds[y_cut - 1, :] |= active[y_cut - 1, :] & other[y_cut, :]
                seeds[y_cut, :] |= active[y_cut, :] & other[y_cut - 1, :]
            x_cut = number * width // grid
            if 0 < x_cut < width:
                seeds[:, x_cut - 1] |= active[:, x_cut - 1] & other[:, x_cut]
                seeds[:, x_cut] |= active[:, x_cut] & other[:, x_cut - 1]
        if not seeds.any():
            continue
        dist = _geodesic_distance_in_mask(active, seeds, steps)
        parent_blend = np.clip((dist - 1.0) / float(radius), 0.0, 1.0).astype(np.float32)
        blend = np.minimum(blend, parent_blend)
    return blend[..., None]


def composite(base, proposal, caps, owners, config, *, regions=None, masks=None, grid_feather_radius=None):
    if (base.shape != proposal.shape or caps.shape != base.shape[:2]
            or owners.shape != caps.shape or not np.isfinite(proposal).all()):
        raise ValueError("Invalid native compositing inputs")
    original = linear(base / np.float32(255))
    proposed = linear(proposal)
    result = original.copy()
    seg, evidence, settings = (config[key] for key in ("segmentation", "evidence", "composition"))
    radius = max(seg["t1_radius_min"], round(seg["t1_radius_factor"] * min(caps.shape)))
    sigma = max(evidence["blur_min"], evidence["blur_factor"] * min(caps.shape))
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    original_y, proposed_y = original @ weights, proposed @ weights
    for owner in np.unique(owners[owners >= 0]):
        mask = owners == owner
        normalization = gaussian_filter(mask.astype(np.float32), sigma) + settings["blur_epsilon"]
        old = gaussian_filter(original_y * mask, sigma) / normalization
        new = gaussian_filter(proposed_y * mask, sigma) / normalization
        offset = settings["ratio_offset"]
        ratio = np.clip((new + offset) / (old + offset), *settings["light_ratio"])
        blend = feather(mask, radius)[mask]
        result[mask] = original[mask] + blend * (
            np.clip(ratio[mask, None] * original[mask], 0, 1) - original[mask])
    repaint = caps == INPAINT
    blend_map = feather(repaint, radius)
    if grid_feather_radius is not None:
        if regions is None or masks is None:
            raise ValueError("regions and masks are required when grid_feather_radius is set")
        grid_blend = grid_inpaint_feather(caps, regions, masks, evidence["grid"], grid_feather_radius)
        blend_map = np.minimum(blend_map, grid_blend)
    blend = blend_map[repaint]
    result[repaint] = original[repaint] + blend * (proposed[repaint] - original[repaint])
    output = rgb_bytes(result)
    output[caps == KEEP] = base[caps == KEEP]
    return output
