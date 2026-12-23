"""Experimental Phase 5 Round 4 ablations: Strength Calibration & XAI Strength Modulation Ablation.

Strictly isolated from the locked benchmark pipeline (configs/base.json and core diffusion/composite paths
remain unmodified). Reuses Round-3 Neumann smoothing, Differential Diffusion, and Light-aware compositing.
"""

from math import isfinite

import numpy as np

from geocera.evidence.regions import SKY
from geocera.experimental.round3 import (
    S_MAX_BY_LABEL,
    differential_schedule_steps,
    normalize_xai_u,
    smooth_strength_map,
)
from geocera.generation.policy import INPAINT

R4_VARIANTS = ("R4.0", "R4.1", "R4.2", "R4.3")

R4_SPECS = {
    "R4.0": {
        "name": "Baseline (R3.3)",
        "mode": "adaptive",
        "s_min": {"sky": 0.00, "cloud": 0.00, "road": 0.00, "sidewalk": 0.00},
        "s_max": dict(S_MAX_BY_LABEL),
        "gamma": {"sky": 1.0, "cloud": 1.0, "road": 1.0, "sidewalk": 1.0},
    },
    "R4.1": {
        "name": "Semantic-only Strength",
        "mode": "semantic_only",
        "s_min": dict(S_MAX_BY_LABEL),
        "s_max": dict(S_MAX_BY_LABEL),
        "gamma": {"sky": 0.0, "cloud": 0.0, "road": 0.0, "sidewalk": 0.0},
    },
    "R4.2": {
        "name": "Bounded Adaptive Strength",
        "mode": "bounded_adaptive",
        "s_min": {"sky": 0.45, "cloud": 0.45, "road": 0.00, "sidewalk": 0.00},
        "s_max": dict(S_MAX_BY_LABEL),
        "gamma": {"sky": 1.0, "cloud": 1.0, "road": 1.0, "sidewalk": 1.0},
    },
    "R4.3": {
        "name": "Nonlinear Adaptive Strength",
        "mode": "nonlinear_adaptive",
        "s_min": {"sky": 0.00, "cloud": 0.00, "road": 0.00, "sidewalk": 0.00},
        "s_max": dict(S_MAX_BY_LABEL),
        "gamma": {"sky": 0.5, "cloud": 0.5, "road": 1.0, "sidewalk": 1.0},
    },
}


def region_strength_r4(variant, label, u_raw, light_boundary=0.5):
    """Compute (u_norm, strength) for one INPAINT region under Round-4 calibration spec.

    Invariants across ALL variants:
      - u_norm = clip(u / light_boundary, 0, 1) with light_boundary = 0.5.
      - Missing (`None`) or non-finite `u_raw` falls back conservatively to u_norm = 1.0, strength = 0.0.
      - Unlisted semantic labels receive strength = 0.0.
    """
    if variant not in R4_SPECS:
        raise ValueError(f"Unknown Round-4 variant: {variant}")
    spec = R4_SPECS[variant]
    if u_raw is None or not isfinite(float(u_raw)):
        return 1.0, 0.0
    u_norm = normalize_xai_u(u_raw, light_boundary=light_boundary)
    s_max = float(spec["s_max"].get(label, 0.0))
    if s_max <= 0.0:
        return u_norm, 0.0
    if spec["mode"] == "semantic_only":
        return u_norm, float(np.float32(s_max))
    s_min = float(spec["s_min"].get(label, 0.0))
    gamma = float(spec["gamma"].get(label, 1.0))
    s_val = s_min + (s_max - s_min) * ((1.0 - u_norm) ** gamma)
    return u_norm, float(np.float32(np.clip(s_val, 0.0, s_max)))


def build_strength_map_r4(variant, caps, regions, masks, condition, light_boundary=0.5):
    """Build pixel-level raw Strength Map S in [0, 1] strictly on INPAINT pixels for Round 4."""
    if variant not in R4_SPECS:
        raise ValueError(f"Unknown Round-4 variant: {variant}")
    spec = R4_SPECS[variant]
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
        u_norm, s_val = region_strength_r4(variant, label, u_raw, light_boundary=light_boundary)
        np.minimum(strength, np.float32(s_val), out=strength, where=active)
        region_records.append({
            "region_id": row["region_id"],
            "parent_region_id": row["parent_region_id"],
            "semantic_label": label,
            "tile": row.get("tile"),
            "pixels": int(active.sum()),
            "u_raw": None if u_raw is None else float(u_raw),
            "u_norm": float(u_norm),
            "s_min": float(spec["s_min"].get(label, 0.0)),
            "s_max": float(spec["s_max"].get(label, 0.0)),
            "gamma": float(spec["gamma"].get(label, 1.0)),
            "strength": float(s_val),
        })

    strength = np.where(np.isfinite(strength) & repaint, strength, np.float32(0.0)).astype(np.float32)
    return strength, region_records


def build_smoothed_strength_map_r4(variant, caps, regions, masks, condition,
                                   light_boundary=0.5, sky_steps=600, road_steps=160, alpha=0.24):
    """Build Round-4 Strength Map followed by exact Round-3 Neumann zero-flux spatial smoothing."""
    s_raw, reg_records = build_strength_map_r4(
        variant, caps, regions, masks, condition, light_boundary=light_boundary)
    s_smooth = smooth_strength_map(
        s_raw, caps, regions, masks, condition,
        sky_steps=sky_steps, road_steps=road_steps, alpha=alpha)
    return s_raw, s_smooth, reg_records


def active_steps_summary(strength_map, caps, regions, masks, condition, total_steps=50):
    """Compute exact per-pixel differential denoising active step counts (overall and by semantic label)."""
    repaint = caps == INPAINT
    # Exact pixel-level step counts under differential_schedule_steps thresholding
    active_total, _, thresholds = differential_schedule_steps(strength_map, total_steps=total_steps)
    step_map = np.zeros(strength_map.shape, dtype=np.int32)
    for tau in thresholds:
        step_map += (strength_map >= tau - 1e-6).astype(np.int32)
    # Also compute exact latent-grid (stride 8 padded) active_total matching propose_differential
    h, w = strength_map.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    padded = np.pad(strength_map, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    lh, lw = padded.shape[0] // 8, padded.shape[1] // 8
    s_lat = padded.reshape(lh, 8, lw, 8).mean(axis=(1, 3)).astype(np.float32)
    lat_active_total, _, _ = differential_schedule_steps(s_lat, total_steps=total_steps)

    by_label = {}
    for label in ("sky", "cloud", "road", "sidewalk"):
        lmask = np.zeros(caps.shape, dtype=bool)
        for row, mask in zip(regions, masks, strict=True):
            if row["permissions"][condition]["B3"] == "inpaint" and row["semantic_label"] == label:
                lmask |= repaint & mask
        if lmask.any():
            vals = step_map[lmask]
            by_label[label] = {
                "pixels": int(lmask.sum()),
                "mean_steps": float(vals.mean()),
                "min_steps": int(vals.min()),
                "max_steps": int(vals.max()),
            }
    r_vals = step_map[repaint]
    return {
        "total_steps": int(total_steps),
        "pixel_max_active_steps": int(active_total),
        "latent_active_steps": int(lat_active_total),
        "inpaint_mean_steps": float(r_vals.mean()) if r_vals.size else 0.0,
        "non_inpaint_max_steps": int(step_map[~repaint].max()) if (~repaint).any() else 0,
        "by_label": by_label,
    }
