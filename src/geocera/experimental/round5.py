"""Experimental Phase 5 Round 5: Weather Intensity Calibration (Road Strength & CFG) and Light-only Diagnostics.

Strictly isolated in the experimental namespace. Does not modify Architecture, Specs, Plan, Tasks,
configs/base.json, core generation modules, or Round 1-4 code and artifacts.
"""

from copy import deepcopy
from math import isfinite

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from geocera.artifacts import canonical_bytes, digest
from geocera.evidence.regions import SKY
from geocera.experimental.round3 import (
    _geodesic_with_values,
    differential_schedule_steps,
    normalize_xai_u,
    smooth_strength_map,
)
from geocera.experimental.round4 import active_steps_summary
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.composite import feather
from geocera.generation.policy import INPAINT, KEEP, LIGHT

R5_CONDITIONS = ("B", "D")
R5_BASE_VARIANTS = ("R5.0", "R5.1", "R5.2", "R5.3", "R5.4")
R5_ALL_VARIANTS = ("R5.0", "R5.1", "R5.2", "R5.3", "R5.4", "R5.5")

# Verified R4.2 baseline per-condition parameters from configs/base.json (NOT flat 7.5/0.90)
R5_BASELINE_BY_COND = {
    "B": {"cfg": 7.0, "depth_scale": 0.90, "gain": 0.68},
    "D": {"cfg": 7.5, "depth_scale": 1.00, "gain": 0.18},
}

R5_SPECS = {
    "R5.0": {
        "name": "Baseline (R4.2)",
        "road_max": {"B": 0.35, "D": 0.35},
        "cfg": {"B": 7.0, "D": 7.5},
    },
    "R5.1": {
        "name": "Road max 0.45",
        "road_max": {"B": 0.45, "D": 0.45},
        "cfg": {"B": 7.0, "D": 7.5},
    },
    "R5.2": {
        "name": "Road max 0.55",
        "road_max": {"B": 0.55, "D": 0.55},
        "cfg": {"B": 7.0, "D": 7.5},
    },
    "R5.3": {
        "name": "CFG +1.0 (B=8.0, D=8.5)",
        "road_max": {"B": 0.35, "D": 0.35},
        "cfg": {"B": 8.0, "D": 8.5},
    },
    "R5.4": {
        "name": "CFG +2.0 (B=9.0, D=9.5)",
        "road_max": {"B": 0.35, "D": 0.35},
        "cfg": {"B": 9.0, "D": 9.5},
    },
}

R5_FIXED_BOUNDS = {
    "sky": (0.45, 0.80),
    "cloud": (0.45, 0.80),
    "sidewalk": (0.00, 0.30),
}

# G1 condition-specific positive and negative prompts (copied verbatim from scripts/refinement_b3.py for isolation)
G1_PROMPTS = {
    "B": (
        "Active light rainfall, visible fine rain streaks, naturally wet road surface, "
        "subtle water reflections, dark rain clouds, diffuse daylight, realistic moisture "
        "while preserving the original road material."
    ),
    "D": (
        "Realistic nighttime photograph, deep dark blue sky, low ambient illumination, "
        "subtle illumination from existing light sources, natural nighttime contrast, "
        "visible silhouettes and realistic shadow detail."
    ),
}
G1_NEGATIVES = {
    "B": "sunny weather, dry pavement, harsh sunlight, new lane markings, painted lines, artificial speckles",
    "D": "daylight, sunlight, daytime shadows, new streetlights, new buildings, new lane markings, glowing road patterns",
}


def make_r5_spec(variant, *, road_max_b=None, road_max_d=None, cfg_b=None, cfg_d=None):
    """Return resolved variant spec for R5.0-R5.4 or a custom R5.5 combination."""
    if variant in R5_SPECS:
        return deepcopy(R5_SPECS[variant])
    if variant == "R5.5":
        if any(x is None for x in (road_max_b, road_max_d, cfg_b, cfg_d)):
            raise ValueError("R5.5 requires explicit road_max_b, road_max_d, cfg_b, and cfg_d")
        return {
            "name": f"Combined (B: r={road_max_b:.2f}, cfg={cfg_b:.1f}; D: r={road_max_d:.2f}, cfg={cfg_d:.1f})",
            "road_max": {"B": float(road_max_b), "D": float(road_max_d)},
            "cfg": {"B": float(cfg_b), "D": float(cfg_d)},
        }
    raise ValueError(f"Unknown Round-5 variant: {variant}")


def r5_diffusion_config(scientific, condition, *, cfg_value):
    """Build exact resolved Round-5 diffusion config matching R4.2 (G1 prompt, per-cond depth/gain) with explicit CFG."""
    if condition not in R5_CONDITIONS:
        raise ValueError(f"Round 5 only covers conditions B and D, got: {condition}")
    cfg = deepcopy(scientific)
    base_cond = cfg["diffusion"]["conditions"][condition]
    expected = R5_BASELINE_BY_COND[condition]
    if (abs(float(base_cond["depth_scale"]) - expected["depth_scale"]) > 1e-6
            or abs(float(base_cond["gain"]) - expected["gain"]) > 1e-6):
        raise ValueError(
            f"Unexpected base.json parameters for {condition}: {base_cond} vs expected {expected}"
        )
    cfg["diffusion"]["conditions"][condition]["prompt"] = G1_PROMPTS[condition]
    cfg["diffusion"]["negative"] = f"{cfg['diffusion']['negative']}, {G1_NEGATIVES[condition]}"
    cfg_num = float(cfg_value)
    if isinstance(base_cond["cfg"], int) and cfg_num.is_integer():
        cfg_num = int(cfg_num)
    cfg["diffusion"]["conditions"][condition]["cfg"] = cfg_num
    return cfg


def region_strength_r5(label, u_raw, *, road_max=0.35, light_boundary=0.5):
    """Compute (u_norm, strength) for one INPAINT region under R4.2 bounded adaptive formula with tunable road_max."""
    if u_raw is None or not isfinite(float(u_raw)):
        return 1.0, 0.0
    u_norm = normalize_xai_u(u_raw, light_boundary=light_boundary)
    if label == "road":
        s_min, s_max = 0.0, float(road_max)
    elif label in R5_FIXED_BOUNDS:
        s_min, s_max = R5_FIXED_BOUNDS[label]
    else:
        return u_norm, 0.0
    if s_max <= 0.0:
        return u_norm, 0.0
    s_val = s_min + (s_max - s_min) * (1.0 - u_norm)
    return u_norm, float(np.float32(np.clip(s_val, 0.0, s_max)))


def build_strength_map_r5(caps, regions, masks, condition, *, road_max=0.35, light_boundary=0.5):
    """Build pixel-level raw Strength Map S in [0, 1] strictly on INPAINT pixels for Round 5."""
    height, width = caps.shape
    repaint = caps == INPAINT
    strength = np.full((height, width), np.inf, dtype=np.float32)
    region_records = []

    for row, mask in zip(regions, masks, strict=True):
        if row["permissions"][condition]["B3"] != "inpaint":
            continue
        active = repaint & mask
        if not active.any():
            continue
        label = row["semantic_label"]
        u_raw = row.get("B3", {}).get("u")
        u_norm, s_val = region_strength_r5(label, u_raw, road_max=road_max, light_boundary=light_boundary)
        np.minimum(strength, np.float32(s_val), out=strength, where=active)
        if label == "road":
            s_min, s_max = 0.0, float(road_max)
        elif label in R5_FIXED_BOUNDS:
            s_min, s_max = R5_FIXED_BOUNDS[label]
        else:
            s_min, s_max = 0.0, 0.0
        region_records.append({
            "region_id": row["region_id"],
            "parent_region_id": row["parent_region_id"],
            "semantic_label": label,
            "tile": row.get("tile"),
            "pixels": int(active.sum()),
            "u_raw": None if u_raw is None else float(u_raw),
            "u_norm": float(u_norm),
            "s_min": float(s_min),
            "s_max": float(s_max),
            "gamma": 1.0,
            "strength": float(s_val),
        })

    strength = np.where(np.isfinite(strength) & repaint, strength, np.float32(0.0)).astype(np.float32)
    return strength, region_records


def build_smoothed_strength_map_r5(caps, regions, masks, condition, *,
                                   road_max=0.35, light_boundary=0.5,
                                   sky_steps=600, road_steps=160, alpha=0.24):
    """Build raw and Neumann-smoothed Strength Maps matching R4.2 smoothing (600/160, alpha=0.24)."""
    s_raw, reg_records = build_strength_map_r5(
        caps, regions, masks, condition, road_max=road_max, light_boundary=light_boundary)
    s_smooth = smooth_strength_map(
        s_raw, caps, regions, masks, condition,
        sky_steps=sky_steps, road_steps=road_steps, alpha=alpha)
    return s_raw, s_smooth, reg_records


def r5_proposal_key(diffusion_cfg, model_hash, depth_sha256, noise_seed, condition,
                    gain, base_pixel_hash, s_hash):
    """Content-addressed proposal key compatible with Round 3 & Round 4 .npz caches (includes CFG and S hash)."""
    return digest(canonical_bytes([
        "round3-diff-v1", diffusion_cfg, model_hash, depth_sha256,
        noise_seed, condition, gain, base_pixel_hash, s_hash,
    ]))


def latent_strength_grid(strength_map):
    """Exact 8x8 area-averaged latent strength grid matching propose_differential."""
    h, w = strength_map.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    padded = np.pad(strength_map, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    lh, lw = padded.shape[0] // 8, padded.shape[1] // 8
    s_lat = padded.reshape(lh, 8, lw, 8).mean(axis=(1, 3)).astype(np.float32)
    return np.where(s_lat > 1e-5, s_lat, np.float32(0.0)).astype(np.float32)


def road_strength_diagnostics(s_raw, s_smooth, s_baseline, caps, regions, masks, condition,
                              road_union_mask, *, total_steps=50):
    """Detailed Road Strength calibration diagnostics on raw, smoothed, latent, and XAI-binned levels."""
    repaint = caps == INPAINT
    road_inpaint = np.zeros(caps.shape, dtype=bool)
    for row, mask in zip(regions, masks, strict=True):
        if row["permissions"][condition]["B3"] == "inpaint" and row["semantic_label"] == "road":
            road_inpaint |= repaint & mask

    total_px = int(caps.size)
    road_total_px = int(road_union_mask.sum())
    road_r_px = int(road_inpaint.sum())

    # Active steps map at pixel resolution
    _, _, thresholds = differential_schedule_steps(s_smooth, total_steps=total_steps)
    step_map = np.zeros(s_smooth.shape, dtype=np.int32)
    for tau in thresholds:
        step_map += (s_smooth >= tau - 1e-6).astype(np.int32)

    # Latent activation comparison vs baseline R5.0
    lat_cur = latent_strength_grid(s_smooth)
    lat_base = latent_strength_grid(s_baseline)
    lat_changed_cells = int(np.count_nonzero(np.abs(lat_cur - lat_base) > 1e-6))
    lat_cur_steps, _, lat_cur_th = differential_schedule_steps(lat_cur, total_steps=total_steps)
    lat_base_steps, _, lat_base_th = differential_schedule_steps(lat_base, total_steps=total_steps)
    lat_step_cur = np.zeros(lat_cur.shape, dtype=np.int32)
    for tau in lat_cur_th:
        lat_step_cur += (lat_cur >= tau - 1e-6).astype(np.int32)
    lat_step_base = np.zeros(lat_base.shape, dtype=np.int32)
    for tau in lat_base_th:
        lat_step_base += (lat_base >= tau - 1e-6).astype(np.int32)
    lat_step_changed_cells = int(np.count_nonzero(lat_step_cur != lat_step_base))

    def _arr_stats(arr):
        if arr.size == 0:
            return None
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
        }

    # XAI level bins for road INPAINT regions
    xai_bins = {
        "u_eq_0": {"pixels": 0, "raw_sum": 0.0, "smooth_sum": 0.0, "steps_sum": 0.0},
        "u_0_to_015": {"pixels": 0, "raw_sum": 0.0, "smooth_sum": 0.0, "steps_sum": 0.0},
        "u_015_to_035": {"pixels": 0, "raw_sum": 0.0, "smooth_sum": 0.0, "steps_sum": 0.0},
        "u_035_to_050": {"pixels": 0, "raw_sum": 0.0, "smooth_sum": 0.0, "steps_sum": 0.0},
    }
    for row, mask in zip(regions, masks, strict=True):
        if row["permissions"][condition]["B3"] != "inpaint" or row["semantic_label"] != "road":
            continue
        active = repaint & mask
        if not active.any():
            continue
        u = float(row.get("B3", {}).get("u") or 0.0)
        bkey = ("u_eq_0" if u <= 1e-9 else
                "u_0_to_015" if u <= 0.15 else
                "u_015_to_035" if u <= 0.35 else "u_035_to_050")
        px = int(active.sum())
        xai_bins[bkey]["pixels"] += px
        xai_bins[bkey]["raw_sum"] += float(s_raw[active].sum())
        xai_bins[bkey]["smooth_sum"] += float(s_smooth[active].sum())
        xai_bins[bkey]["steps_sum"] += float(step_map[active].sum())

    xai_bin_summary = {
        k: ({
            "pixels": v["pixels"],
            "raw_mean": v["raw_sum"] / v["pixels"],
            "smooth_mean": v["smooth_sum"] / v["pixels"],
            "mean_steps": v["steps_sum"] / v["pixels"],
        } if v["pixels"] > 0 else None)
        for k, v in xai_bins.items()
    }

    affected_px = int(np.count_nonzero(road_inpaint & (s_smooth > 0.0)))
    changed_vs_base_px = int(np.count_nonzero(road_inpaint & (np.abs(s_smooth - s_baseline) > 1e-6)))
    any_s_changed = bool(not np.array_equal(s_smooth, s_baseline))

    return {
        "has_road_inpaint": bool(road_r_px > 0),
        "strength_changed_vs_r50": any_s_changed,
        "road_total_pixels": road_total_px,
        "road_inpaint_pixels": road_r_px,
        "road_inpaint_image_fraction": float(road_r_px / total_px),
        "road_inpaint_of_road_fraction": float(road_r_px / road_total_px) if road_total_px > 0 else None,
        "road_positive_strength_pixels": affected_px,
        "road_positive_of_inpaint_fraction": float(affected_px / road_r_px) if road_r_px > 0 else None,
        "road_changed_vs_r50_pixels": changed_vs_base_px,
        "road_changed_vs_r50_fraction": float(changed_vs_base_px / road_r_px) if road_r_px > 0 else None,
        "raw": _arr_stats(s_raw[road_inpaint]) if road_r_px > 0 else None,
        "smooth": _arr_stats(s_smooth[road_inpaint]) if road_r_px > 0 else None,
        "active_steps": _arr_stats(step_map[road_inpaint].astype(np.float32)) if road_r_px > 0 else None,
        "latent_active_steps": int(lat_cur_steps),
        "latent_active_steps_delta": int(lat_cur_steps - lat_base_steps),
        "latent_strength_changed_cells": lat_changed_cells,
        "latent_step_changed_cells": lat_step_changed_cells,
        "by_xai_bin": xai_bin_summary,
    }


def counterfactual_composite_h1(base, proposal, caps, owners, config, *,
                                regions, masks, grid_feather_radius=24):
    """Counterfactual light-aware composite with h_i forced to 1.0 across all L (0 diffusion)."""
    if (base.shape != proposal.shape or caps.shape != base.shape[:2]
            or owners.shape != caps.shape or not np.isfinite(proposal).all()):
        raise ValueError("Invalid native compositing inputs")
    height, width = caps.shape
    original = linear(base / np.float32(255))
    proposed = linear(proposal)
    result = original.copy()
    seg, evidence = config["segmentation"], config["evidence"]
    radius = max(seg["t1_radius_min"], round(seg["t1_radius_factor"] * min(caps.shape)))
    grid = evidence["grid"]

    by_parent = {}
    for row, mask in zip(regions, masks, strict=True):
        if row.get("tile") is not None:
            pid = row["parent_region_id"]
            by_parent[pid] = mask.copy() if pid not in by_parent else (by_parent[pid] | mask)

    repaint = caps == INPAINT
    light = caps == LIGHT
    keep = caps == KEEP

    # With h_i = 1.0 everywhere on L, result[L] == original[L] and ref_l == original.
    # Preserve exact R-K and R-L feather geometry so only the h_i = 1 counterfactual changes!
    rl_bridge = np.zeros((height, width), dtype=bool)
    for parent_mask in by_parent.values():
        if (repaint & parent_mask).any() and (light & parent_mask).any():
            rl_bridge |= (repaint | light) & parent_mask

    blend_rk = np.ones((height, width), dtype=np.float32)
    blend_rl = np.ones((height, width), dtype=np.float32)
    steps = int(np.ceil(grid_feather_radius)) + 1
    ones = np.ones((height, width), dtype=np.float32)

    for parent_mask in by_parent.values():
        active = repaint & parent_mask
        if not active.any():
            continue
        p_keep = keep & parent_mask
        p_light = light & parent_mask
        seeds_k = np.zeros((height, width), dtype=bool)
        seeds_l = np.zeros((height, width), dtype=bool)
        for number in range(1, grid):
            y_cut = number * height // grid
            if 0 < y_cut < height:
                seeds_k[y_cut - 1, :] |= active[y_cut - 1, :] & p_keep[y_cut, :]
                seeds_l[y_cut - 1, :] |= active[y_cut - 1, :] & p_light[y_cut, :]
                seeds_k[y_cut, :] |= active[y_cut, :] & p_keep[y_cut - 1, :]
                seeds_l[y_cut, :] |= active[y_cut, :] & p_light[y_cut - 1, :]
            x_cut = number * width // grid
            if 0 < x_cut < width:
                seeds_k[:, x_cut - 1] |= active[:, x_cut - 1] & p_keep[:, x_cut]
                seeds_l[:, x_cut - 1] |= active[:, x_cut - 1] & p_light[:, x_cut]
                seeds_k[:, x_cut] |= active[:, x_cut] & p_keep[:, x_cut - 1]
                seeds_l[:, x_cut] |= active[:, x_cut] & p_light[:, x_cut - 1]
        if seeds_k.any():
            d_k, _ = _geodesic_with_values(active, seeds_k, ones, steps)
            blend_rk = np.minimum(blend_rk, np.clip((d_k - 1.0) / float(grid_feather_radius), 0.0, 1.0))
        if seeds_l.any():
            d_l, _ = _geodesic_with_values(active, seeds_l, ones, steps)
            blend_rl = np.minimum(blend_rl, np.clip((d_l - 1.0) / float(grid_feather_radius), 0.0, 1.0))

    r_geo_interior = repaint | (light & rl_bridge)
    blend_geo = feather(r_geo_interior, radius)[..., 0]
    blend_total = np.minimum(np.minimum(blend_geo, blend_rk), blend_rl)
    blend_r = blend_total[repaint, None]
    # Because ref_l = clip(1.0 * original, 0, 1) = original, ref_combined == original
    result[repaint] = original[repaint] + blend_r * (proposed[repaint] - original[repaint])

    output = rgb_bytes(result)
    output[keep] = base[keep]
    return output


def _ratio_distribution_stats(h_raw_vals, h_clip_vals, low, high):
    """Compute complete Section 5.1 distribution stats for both pre-clip and post-clip ratios."""
    if h_raw_vals.size == 0:
        return None
    abs_raw = np.abs(h_raw_vals - 1.0)
    abs_clip = np.abs(h_clip_vals - 1.0)
    return {
        "count": int(h_raw_vals.size),
        "raw": {
            "mean": float(h_raw_vals.mean()),
            "std": float(h_raw_vals.std()),
            "median": float(np.median(h_raw_vals)),
            "min": float(h_raw_vals.min()),
            "max": float(h_raw_vals.max()),
            "p5": float(np.percentile(h_raw_vals, 5)),
            "p25": float(np.percentile(h_raw_vals, 25)),
            "p75": float(np.percentile(h_raw_vals, 75)),
            "p95": float(np.percentile(h_raw_vals, 95)),
            "mad_from_1": float(abs_raw.mean()),
            "frac_lt_001": float((abs_raw < 0.01).mean()),
            "frac_lt_002": float((abs_raw < 0.02).mean()),
            "frac_lt_005": float((abs_raw < 0.05).mean()),
            "frac_hit_low": float((h_raw_vals <= low + 1e-6).mean()),
            "frac_hit_high": float((h_raw_vals >= high - 1e-6).mean()),
            "frac_clipped": float(((h_raw_vals <= low + 1e-6) | (h_raw_vals >= high - 1e-6)).mean()),
        },
        "clipped": {
            "mean": float(h_clip_vals.mean()),
            "std": float(h_clip_vals.std()),
            "median": float(np.median(h_clip_vals)),
            "min": float(h_clip_vals.min()),
            "max": float(h_clip_vals.max()),
            "p5": float(np.percentile(h_clip_vals, 5)),
            "p25": float(np.percentile(h_clip_vals, 25)),
            "p75": float(np.percentile(h_clip_vals, 75)),
            "p95": float(np.percentile(h_clip_vals, 95)),
            "mad_from_1": float(abs_clip.mean()),
            "frac_lt_001": float((abs_clip < 0.01).mean()),
            "frac_lt_002": float((abs_clip < 0.02).mean()),
            "frac_lt_005": float((abs_clip < 0.05).mean()),
            "frac_hit_low": float((h_clip_vals <= low + 1e-6).mean()),
            "frac_hit_high": float((h_clip_vals >= high - 1e-6).mean()),
            "frac_clipped": float(((h_clip_vals <= low + 1e-6) | (h_clip_vals >= high - 1e-6)).mean()),
        },
    }


def diagnose_light_only(original_rgb, base_rgb, proposal_float, final_rgb, caps, owners,
                        regions, masks, ui_mask, config, *,
                        counterfactual_rgb=None, use_rl_bridge=True):
    """Comprehensive Section 5 Light-only diagnostics using exact compositing ownership & ratio formula.

    Returns (summary_dict, region_rows, h_raw_map, h_clip_map, pre_feather_rgb).
    """
    height, width = caps.shape
    seg, evidence, settings = (config[key] for key in ("segmentation", "evidence", "composition"))
    radius = max(seg["t1_radius_min"], round(seg["t1_radius_factor"] * min(caps.shape)))
    sigma = max(evidence["blur_min"], evidence["blur_factor"] * min(caps.shape))
    low_clip, high_clip = settings["light_ratio"]
    offset = settings["ratio_offset"]
    eps = settings["blur_epsilon"]
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    orig_lin = linear(original_rgb / np.float32(255))
    base_lin = linear(base_rgb / np.float32(255))
    prop_lin = linear(proposal_float)
    final_lin = linear(final_rgb / np.float32(255))

    orig_y = orig_lin @ weights
    base_y = base_lin @ weights
    prop_y = prop_lin @ weights
    final_y = final_lin @ weights

    repaint = caps == INPAINT
    light = (caps == LIGHT) & ~ui_mask
    keep = caps == KEEP

    # Exact R-L bridge definition from light_aware_composite (for pre-feather vs post-feather comparison)
    rl_bridge = np.zeros((height, width), dtype=bool)
    if use_rl_bridge:
        by_parent = {}
        for row, mask in zip(regions, masks, strict=True):
            if row.get("tile") is not None:
                pid = row["parent_region_id"]
                by_parent[pid] = mask.copy() if pid not in by_parent else (by_parent[pid] | mask)
        for parent_mask in by_parent.values():
            if (repaint & parent_mask).any() and ((caps == LIGHT) & parent_mask).any():
                rl_bridge |= (repaint | (caps == LIGHT)) & parent_mask

    h_raw_map = np.ones((height, width), dtype=np.float32)
    h_clip_map = np.ones((height, width), dtype=np.float32)
    pre_feather_lin = base_lin.copy()
    post_feather_lin = base_lin.copy()

    # Distance from INPAINT (R) to separate near-R boundary vs deep interior of L
    dist_to_r = distance_transform_edt(~repaint).astype(np.float32) if repaint.any() else np.full(
        (height, width), np.inf, dtype=np.float32)
    near_r_8 = light & (dist_to_r <= 8.0)
    near_r_16 = light & (dist_to_r <= 16.0)
    interior_gt_16 = light & (dist_to_r > 16.0)

    proposal_u8 = rgb_bytes(prop_lin)
    region_rows = []
    label_masks = {}

    for owner in np.unique(owners[owners >= 0]):
        owner_i = int(owner)
        mask = (owners == owner_i) & ~ui_mask
        if not mask.any():
            continue
        owner_full = owners == owner_i
        norm = gaussian_filter(owner_full.astype(np.float32), sigma) + eps
        old = gaussian_filter(base_y * owner_full, sigma) / norm
        new = gaussian_filter(prop_y * owner_full, sigma) / norm
        raw_ratio = ((new + offset) / (old + offset)).astype(np.float32)
        clip_ratio = np.clip(raw_ratio, low_clip, high_clip).astype(np.float32)

        h_raw_map[mask] = raw_ratio[mask]
        h_clip_map[mask] = clip_ratio[mask]

        pre_target = np.clip(clip_ratio[mask, None] * base_lin[mask], 0.0, 1.0)
        pre_feather_lin[mask] = pre_target

        l_interior = (owner_full | (repaint & rl_bridge)) if use_rl_bridge else owner_full
        blend_l = feather(l_interior, radius)[mask]
        post_feather_lin[mask] = base_lin[mask] + blend_l * (pre_target - base_lin[mask])

        row = regions[owner_i]
        lbl = row["semantic_label"]
        label_masks[lbl] = mask.copy() if lbl not in label_masks else (label_masks[lbl] | mask)

        hr = raw_ratio[mask]
        hc = clip_ratio[mask]
        pre_u8_m = rgb_bytes(pre_target)
        fin_u8_m = final_rgb[mask]
        base_u8_m = base_rgb[mask]
        prop_u8_m = proposal_u8[mask]
        pre_y_m = pre_target @ weights

        region_rows.append({
            "owner_index": owner_i,
            "region_id": row["region_id"],
            "parent_region_id": row["parent_region_id"],
            "semantic_label": lbl,
            "tile": row.get("tile"),
            "pixels": int(mask.sum()),
            "image_fraction": float(mask.sum() / caps.size),
            "frac_near_r_8px": float((mask & near_r_8).sum() / mask.sum()),
            "frac_near_r_16px": float((mask & near_r_16).sum() / mask.sum()),
            "h_raw_mean": float(hr.mean()),
            "h_raw_std": float(hr.std()),
            "h_raw_median": float(np.median(hr)),
            "h_raw_min": float(hr.min()),
            "h_raw_max": float(hr.max()),
            "h_clip_mean": float(hc.mean()),
            "h_clip_std": float(hc.std()),
            "h_clip_median": float(np.median(hc)),
            "h_clip_min": float(hc.min()),
            "h_clip_max": float(hc.max()),
            "mad_from_1_raw": float(np.abs(hr - 1.0).mean()),
            "mad_from_1_clip": float(np.abs(hc - 1.0).mean()),
            "frac_lt_001": float((np.abs(hc - 1.0) < 0.01).mean()),
            "frac_lt_002": float((np.abs(hc - 1.0) < 0.02).mean()),
            "frac_lt_005": float((np.abs(hc - 1.0) < 0.05).mean()),
            "frac_clipped": float(((hr <= low_clip + 1e-6) | (hr >= high_clip - 1e-6)).mean()),
            "rgb_diff_final_vs_T": float(np.abs(fin_u8_m.astype(np.float32) - base_u8_m.astype(np.float32)).mean()),
            "rgb_diff_prefeather_vs_T": float(np.abs(pre_u8_m.astype(np.float32) - base_u8_m.astype(np.float32)).mean()),
            "rgb_diff_proposal_vs_T": float(np.abs(prop_u8_m.astype(np.float32) - base_u8_m.astype(np.float32)).mean()),
            "lum_diff_final_vs_T": float(np.abs(final_y[mask] - base_y[mask]).mean()),
            "lum_diff_prefeather_vs_T": float(np.abs(pre_y_m - base_y[mask]).mean()),
            "lum_diff_proposal_vs_T": float(np.abs(prop_y[mask] - base_y[mask]).mean()),
            "frac_changed_final_vs_T": float(np.any(fin_u8_m != base_u8_m, axis=-1).mean()),
            "frac_changed_prefeather_vs_T": float(np.any(pre_u8_m != base_u8_m, axis=-1).mean()),
        })

    pre_feather_rgb = rgb_bytes(pre_feather_lin)
    pre_y = pre_feather_lin @ weights

    def _zone_contribution(zmask):
        if not zmask.any():
            return None
        f_u8 = final_rgb[zmask].astype(np.float32)
        b_u8 = base_rgb[zmask].astype(np.float32)
        p_u8 = proposal_u8[zmask].astype(np.float32)
        o_u8 = original_rgb[zmask].astype(np.float32)
        pf_u8 = pre_feather_rgb[zmask].astype(np.float32)
        return {
            "pixels": int(zmask.sum()),
            "ratio_stats": _ratio_distribution_stats(h_raw_map[zmask], h_clip_map[zmask], low_clip, high_clip),
            "rgb_diff_final_vs_T": float(np.abs(f_u8 - b_u8).mean()),
            "rgb_diff_prefeather_vs_T": float(np.abs(pf_u8 - b_u8).mean()),
            "rgb_diff_proposal_vs_T": float(np.abs(p_u8 - b_u8).mean()),
            "rgb_diff_final_vs_orig": float(np.abs(f_u8 - o_u8).mean()),
            "rgb_diff_T_vs_orig": float(np.abs(b_u8 - o_u8).mean()),
            "lum_diff_final_vs_T": float(np.abs(final_y[zmask] - base_y[zmask]).mean()),
            "lum_diff_prefeather_vs_T": float(np.abs(pre_y[zmask] - base_y[zmask]).mean()),
            "lum_diff_proposal_vs_T": float(np.abs(prop_y[zmask] - base_y[zmask]).mean()),
            "lum_diff_final_vs_orig": float(np.abs(final_y[zmask] - orig_y[zmask]).mean()),
            "frac_changed_final_vs_T": float(np.any(final_rgb[zmask] != base_rgb[zmask], axis=-1).mean()),
            "frac_changed_prefeather_vs_T": float(np.any(pre_feather_rgb[zmask] != base_rgb[zmask], axis=-1).mean()),
            "max_abs_rgb_final_vs_T": int(np.abs(final_rgb[zmask].astype(np.int16) - base_rgb[zmask].astype(np.int16)).max()),
        }

    # Region-level unweighted aggregation of h_raw_mean / h_clip_mean
    reg_level = None
    if region_rows:
        reg_hr = np.array([r["h_raw_mean"] for r in region_rows], dtype=np.float32)
        reg_hc = np.array([r["h_clip_mean"] for r in region_rows], dtype=np.float32)
        reg_level = _ratio_distribution_stats(reg_hr, reg_hc, low_clip, high_clip)

    by_label = {lbl: _zone_contribution(m) for lbl, m in sorted(label_masks.items())}

    # Counterfactual comparison (actual final vs counterfactual h_i = 1)
    cf_stats = None
    if counterfactual_rgb is not None:
        cf_lin = linear(counterfactual_rgb / np.float32(255))
        cf_y = cf_lin @ weights

        def _cf_zone(zmask):
            if not zmask.any():
                return None
            diff = np.abs(final_rgb[zmask].astype(np.float32) - counterfactual_rgb[zmask].astype(np.float32))
            return {
                "pixels": int(zmask.sum()),
                "mean_abs_rgb_diff": float(diff.mean()),
                "max_abs_rgb_diff": int(diff.max()),
                "mean_abs_lum_diff": float(np.abs(final_y[zmask] - cf_y[zmask]).mean()),
                "frac_pixels_changed": float(np.any(final_rgb[zmask] != counterfactual_rgb[zmask], axis=-1).mean()),
            }

        cf_stats = {
            "L_all": _cf_zone(light),
            "L_near_r_16px": _cf_zone(near_r_16),
            "L_interior_gt_16px": _cf_zone(interior_gt_16),
            "R_spillover": _cf_zone(repaint & ~ui_mask),
            "K_max_diff": int(np.abs(final_rgb[keep].astype(np.int16) - counterfactual_rgb[keep].astype(np.int16)).max(initial=0)),
            "UI_max_diff": int(np.abs(final_rgb[ui_mask].astype(np.int16) - counterfactual_rgb[ui_mask].astype(np.int16)).max(initial=0)),
        }

    summary = {
        "light_pixels": int(light.sum()),
        "light_image_fraction": float(light.sum() / caps.size),
        "region_count": len(region_rows),
        "pixel_weighted": _zone_contribution(light),
        "region_level": reg_level,
        "zones": {
            "near_r_8px": _zone_contribution(near_r_8),
            "near_r_16px": _zone_contribution(near_r_16),
            "interior_gt_16px": _zone_contribution(interior_gt_16),
        },
        "by_label": by_label,
        "counterfactual_h1": cf_stats,
    }
    return summary, region_rows, h_raw_map, h_clip_map, pre_feather_rgb
