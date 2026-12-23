"""Apply the proposed image with native Keep, Light-only and Inpaint masks."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .color import linear, rgb_bytes
from .policy import INPAINT, KEEP, LIGHT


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


def _geodesic_with_values(active, seeds, seed_values, max_steps):
    """8-connected geodesic distance inside `active` propagating nearest-seed scalar values."""
    height, width = active.shape
    dist = np.full((height, width), np.inf, dtype=np.float32)
    vals = np.ones((height, width), dtype=np.float32)
    init = seeds & active
    if not init.any():
        return dist, vals
    dist[init] = 1.0
    vals[init] = seed_values[init]
    diag = np.float32(np.sqrt(2.0))
    offsets = [
        (-1, 0, np.float32(1.0)), (1, 0, np.float32(1.0)),
        (0, -1, np.float32(1.0)), (0, 1, np.float32(1.0)),
        (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
    ]
    for _ in range(max_steps):
        prev_dist = dist.copy()
        p_dist = np.pad(dist, 1, constant_values=np.inf)
        p_vals = np.pad(vals, 1, constant_values=1.0)
        for dy, dx, cost in offsets:
            y0, y1 = 1 + dy, 1 + dy + height
            x0, x1 = 1 + dx, 1 + dx + width
            cand = p_dist[y0:y1, x0:x1] + cost
            better = active & (cand < dist)
            if better.any():
                dist = np.where(better, cand, dist)
                vals = np.where(better, p_vals[y0:y1, x0:x1], vals)
        if np.array_equal(dist, prev_dist):
            break
    return dist, vals


def light_aware_composite(base, proposal, caps, owners, config, *,
                          regions, masks, grid_feather_radius):
    """Light-aware compositing and the per-pixel illumination ratios on L.

    - R–K artificial 3x3 XAI boundaries: feather 24px inward into R toward raw T (`original`).
    - R–L artificial 3x3 XAI boundaries (same `parent_region_id`): feather 24px inward into R
      toward the illumination-ratio-adjusted reference `clip(ratio_L * T, 0, 1)` of the neighboring
      L region, without dipping either side back to raw T along the R–L cut.
    - Geographic object boundaries and Keep borders retain standard 3px feathering toward T.
    """
    if (base.shape != proposal.shape or caps.shape != base.shape[:2]
            or owners.shape != caps.shape or not np.isfinite(proposal).all()):
        raise ValueError("Invalid native compositing inputs")
    height, width = caps.shape
    original = linear(base / np.float32(255))
    proposed = linear(proposal)
    result = original.copy()
    seg, evidence, settings = (config[key] for key in ("segmentation", "evidence", "composition"))
    radius = max(seg["t1_radius_min"], round(seg["t1_radius_factor"] * min(caps.shape)))
    sigma = max(evidence["blur_min"], evidence["blur_factor"] * min(caps.shape))
    grid = evidence["grid"]
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    original_y, proposed_y = original @ weights, proposed @ weights

    # Group tiled masks by parent_region_id
    by_parent = {}
    for row, mask in zip(regions, masks, strict=True):
        if row.get("tile") is not None:
            pid = row["parent_region_id"]
            by_parent[pid] = mask.copy() if pid not in by_parent else (by_parent[pid] | mask)

    repaint = caps == INPAINT
    light = caps == LIGHT
    keep = caps == KEEP

    # Step 1: Compute Light-only illumination ratios for every L owner
    ratio_map = np.ones((height, width), dtype=np.float32)
    # Identify L pixels belonging to a tiled parent that also has R pixels (so L won't dip to T at R-L cuts)
    rl_bridge = np.zeros((height, width), dtype=bool)
    for parent_mask in by_parent.values():
        if (repaint & parent_mask).any() and (light & parent_mask).any():
            rl_bridge |= (repaint | light) & parent_mask

    for owner in np.unique(owners[owners >= 0]):
        mask = owners == owner
        normalization = gaussian_filter(mask.astype(np.float32), sigma) + settings["blur_epsilon"]
        old = gaussian_filter(original_y * mask, sigma) / normalization
        new = gaussian_filter(proposed_y * mask, sigma) / normalization
        offset = settings["ratio_offset"]
        ratio = np.clip((new + offset) / (old + offset), *settings["light_ratio"]).astype(np.float32)
        ratio_map[mask] = ratio[mask]
        # Feather L over 3px from Keep/geographic boundaries, but do NOT dip back to T along same-parent R-L cuts
        l_interior = mask | (repaint & rl_bridge)
        blend_l = feather(l_interior, radius)[mask]
        result[mask] = original[mask] + blend_l * (
            np.clip(ratio[mask, None] * original[mask], 0, 1) - original[mask])

    # Step 2: Separate R-K and R-L artificial 3x3 XAI grid cuts inside each tiled parent
    blend_rk = np.ones((height, width), dtype=np.float32)
    blend_rl = np.ones((height, width), dtype=np.float32)
    rl_ratio_prop = np.ones((height, width), dtype=np.float32)
    best_rl_dist = np.full((height, width), np.inf, dtype=np.float32)

    steps = int(np.ceil(grid_feather_radius)) + 1
    for parent_mask in by_parent.values():
        active = repaint & parent_mask
        if not active.any():
            continue
        p_keep = keep & parent_mask
        p_light = light & parent_mask

        seeds_k = np.zeros((height, width), dtype=bool)
        seeds_l = np.zeros((height, width), dtype=bool)
        seed_l_vals = np.ones((height, width), dtype=np.float32)

        for number in range(1, grid):
            y_cut = number * height // grid
            if 0 < y_cut < height:
                # Top is R, bottom is K/L
                seeds_k[y_cut - 1, :] |= active[y_cut - 1, :] & p_keep[y_cut, :]
                m_top_l = active[y_cut - 1, :] & p_light[y_cut, :]
                seeds_l[y_cut - 1, :] |= m_top_l
                seed_l_vals[y_cut - 1, :] = np.where(m_top_l, ratio_map[y_cut, :], seed_l_vals[y_cut - 1, :])
                # Bottom is R, top is K/L
                seeds_k[y_cut, :] |= active[y_cut, :] & p_keep[y_cut - 1, :]
                m_bot_l = active[y_cut, :] & p_light[y_cut - 1, :]
                seeds_l[y_cut, :] |= m_bot_l
                seed_l_vals[y_cut, :] = np.where(m_bot_l, ratio_map[y_cut - 1, :], seed_l_vals[y_cut, :])

            x_cut = number * width // grid
            if 0 < x_cut < width:
                # Left is R, right is K/L
                seeds_k[:, x_cut - 1] |= active[:, x_cut - 1] & p_keep[:, x_cut]
                m_lt_l = active[:, x_cut - 1] & p_light[:, x_cut]
                seeds_l[:, x_cut - 1] |= m_lt_l
                seed_l_vals[:, x_cut - 1] = np.where(m_lt_l, ratio_map[:, x_cut], seed_l_vals[:, x_cut - 1])
                # Right is R, left is K/L
                seeds_k[:, x_cut] |= active[:, x_cut] & p_keep[:, x_cut - 1]
                m_rt_l = active[:, x_cut] & p_light[:, x_cut - 1]
                seeds_l[:, x_cut] |= m_rt_l
                seed_l_vals[:, x_cut] = np.where(m_rt_l, ratio_map[:, x_cut - 1], seed_l_vals[:, x_cut])

        if seeds_k.any():
            d_k, _ = _geodesic_with_values(active, seeds_k, np.ones((height, width), dtype=np.float32), steps)
            b_k = np.clip((d_k - 1.0) / float(grid_feather_radius), 0.0, 1.0).astype(np.float32)
            blend_rk = np.minimum(blend_rk, b_k)

        if seeds_l.any():
            d_l, v_l = _geodesic_with_values(active, seeds_l, seed_l_vals, steps)
            b_l = np.clip((d_l - 1.0) / float(grid_feather_radius), 0.0, 1.0).astype(np.float32)
            closer = d_l < best_rl_dist
            best_rl_dist = np.where(closer, d_l, best_rl_dist)
            rl_ratio_prop = np.where(closer, v_l, rl_ratio_prop)
            blend_rl = np.minimum(blend_rl, b_l)

    # Step 3: Geographic / Keep 3px feather for R (excluding same-parent R-L cuts so R-L feathers cleanly to ref_RL)
    r_geo_interior = repaint | (light & rl_bridge)
    blend_geo = feather(r_geo_interior, radius)[..., 0]
    blend_to_t = np.minimum(blend_geo, blend_rk)
    blend_total = np.minimum(blend_to_t, blend_rl)

    # Combine reference targets smoothly: R-K / geo -> T (`original`), R-L -> `clip(rl_ratio_prop * original, 0, 1)`
    w_t = 1.0 - blend_to_t
    w_l = 1.0 - blend_rl
    w_sum = w_t + w_l
    ref_l = np.clip(rl_ratio_prop[..., None] * original, 0.0, 1.0)
    alpha_l = np.where(w_sum > 1e-6, w_l / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)[..., None]
    ref_combined = original * (1.0 - alpha_l) + ref_l * alpha_l

    blend_r = blend_total[repaint, None]
    result[repaint] = ref_combined[repaint] + blend_r * (proposed[repaint] - ref_combined[repaint])

    output = rgb_bytes(result)
    output[keep] = base[keep]
    return output, ratio_map
