"""Method-aware bounded strength and Neumann smoothing on native pixels."""

from math import isfinite

import numpy as np

from geocera.evidence.regions import ROADS, SKY

from .policy import INPAINT


def region_strength(method, row, settings):
    label = row["semantic_label"]
    lower, upper = settings["bounds"].get(label, (0.0, 0.0))
    if method == "B1":
        return np.float32(upper)

    evidence = row.get(method, {})
    value = evidence.get("u")
    if value is None and evidence.get("na_reason") in {"too_small", "insufficient_controls"}:
        return np.float32(0)
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Invalid {method} evidence on Inpaint region {row['region_id']}")
    normalized = min(1.0, max(0.0, value / settings["tau_light"]))
    strength = lower + (upper - lower) * ((1.0 - normalized) ** settings["gamma"])
    return np.float32(np.clip(strength, 0.0, upper))


def strength_maps(caps, regions, masks, method, condition, settings):
    """Return raw, smoothed, and semantic ceiling maps using the method's own permissions."""
    if method not in ("B1", "B2", "B3"):
        raise ValueError(f"Invalid adaptive method {method}")
    repaint = caps == INPAINT
    raw = np.full(caps.shape, np.inf, dtype=np.float32)
    ceiling = np.full_like(raw, np.inf)
    sky = np.zeros(caps.shape, dtype=bool)
    ground = {}

    for row, mask in zip(regions, masks, strict=True):
        if row["permissions"][condition][method] != "inpaint":
            continue
        active = repaint & mask
        if not active.any():
            continue
        label = row["semantic_label"]
        upper = settings["bounds"].get(label, (0.0, 0.0))[1]
        np.minimum(raw, region_strength(method, row, settings), out=raw, where=active)
        np.minimum(ceiling, np.float32(upper), out=ceiling, where=active)
        if label in SKY:
            sky |= active
        elif label in ROADS:
            parent = label, row["parent_region_id"]
            ground[parent] = ground[parent] | active if parent in ground else active

    raw = np.where(np.isfinite(raw) & repaint, raw, np.float32(0))
    ceiling = np.where(np.isfinite(ceiling) & repaint, ceiling, np.float32(0))
    smoothing = settings["smoothing"]
    smoothed = neumann_smooth(raw, sky, smoothing["sky_steps"], smoothing["alpha"])
    for domain in ground.values():
        smoothed = neumann_smooth(smoothed, domain & ~sky, smoothing["road_steps"], smoothing["alpha"])
    return raw, smoothed, ceiling


def neumann_smooth(field, mask, steps, alpha=0.24):
    """Zero-flux (Neumann) 5-point heat diffusion strictly inside binary `mask`.

    Guarantees:
      - Zero flux across any pixel boundary of `mask` (cannot cross even a 1px obstacle).
      - Strict min/max preservation (never exceeds local s_max or drops below min).
      - Exact identity if `field[mask]` is already uniform.
    """
    if steps <= 0 or not mask.any():
        return field
    vals = field[mask]
    if float(vals.max() - vals.min()) <= 1e-6:
        return field

    # Crop to active bounding box for speed while keeping 1px false border
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_m = np.pad(mask[y0:y1, x0:x1], 1, constant_values=False)
    sub_f = np.pad(field[y0:y1, x0:x1].astype(np.float32), 1, constant_values=0.0)

    # Precompute neighbor masks (strictly inside sub_m -> zero flux across boundary!)
    core = sub_m[1:-1, 1:-1]
    n_up = core & sub_m[:-2, 1:-1]
    n_dn = core & sub_m[2:, 1:-1]
    n_lt = core & sub_m[1:-1, :-2]
    n_rt = core & sub_m[1:-1, 2:]
    deg = (n_up.astype(np.float32) + n_dn.astype(np.float32)
           + n_lt.astype(np.float32) + n_rt.astype(np.float32))
    alpha_f = np.float32(alpha)

    cur = sub_f.copy()
    for _ in range(int(steps)):
        c = cur[1:-1, 1:-1]
        lap = (
            np.where(n_up, cur[:-2, 1:-1], 0.0)
            + np.where(n_dn, cur[2:, 1:-1], 0.0)
            + np.where(n_lt, cur[1:-1, :-2], 0.0)
            + np.where(n_rt, cur[1:-1, 2:], 0.0)
            - deg * c
        )
        cur[1:-1, 1:-1] = np.where(core, c + alpha_f * lap, 0.0)

    out = field.copy()
    out[y0:y1, x0:x1] = np.where(mask[y0:y1, x0:x1], cur[1:-1, 1:-1], out[y0:y1, x0:x1])
    return out
