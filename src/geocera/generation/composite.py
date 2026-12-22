"""Apply the proposed image with native Keep, Light-only and Inpaint masks."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .color import linear, rgb_bytes
from .policy import INPAINT, KEEP


def feather(mask, radius):
    padded = np.pad(mask, 1)
    distance = distance_transform_edt(padded)[1:-1, 1:-1]
    return np.clip((distance - 1) / radius, 0, 1).astype(np.float32)[..., None]


def composite(base, proposal, caps, owners, config):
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
    blend = feather(repaint, radius)[repaint]
    result[repaint] = original[repaint] + blend * (proposed[repaint] - original[repaint])
    output = rgb_bytes(result)
    output[caps == KEEP] = base[caps == KEEP]
    return output
