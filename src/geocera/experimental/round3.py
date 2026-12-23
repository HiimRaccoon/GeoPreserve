"""Experimental Phase 5 Round 3 ablations: Adaptive Differential Diffusion, Spatial Smoothing, Light-aware Compositing.

Strictly isolated from the locked benchmark pipeline (configs/base.json and core diffusion/composite paths
remain unmodified).
"""

from collections import Counter
from math import isfinite

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from geocera.evidence.regions import SKY
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.composite import feather, grid_inpaint_feather
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from geocera.models.diffusion import PaddedInputs, on_gpu, scheduler_metadata

S_MAX_BY_LABEL = {
    "sky": 0.80,
    "cloud": 0.80,
    "road": 0.35,
    "sidewalk": 0.30,
}


def normalize_xai_u(u, light_boundary=0.5):
    """Normalize B3 XAI score `u` into [0, 1] using the locked Stage-2 `light_boundary` (0.5).

    In Stage 2 (`calibrate`), every region eligible for `inpaint` has `u is not None` and
    `0 <= u <= light_boundary`. Dividing by `light_boundary` maps:
      - u = 0.0 -> 0.0 (zero geographic evidence -> full semantic s_max)
      - u -> 0.5 -> 1.0 (at the Inpaint/Light-only evidence boundary -> strength smoothly -> 0.0)
    Missing (`None`) or non-finite scores fall back conservatively to 1.0 (strength = 0.0).
    """
    if u is None or not isfinite(float(u)):
        return 1.0
    if light_boundary <= 0:
        raise ValueError("light_boundary must be positive")
    return float(np.clip(float(u) / float(light_boundary), 0.0, 1.0))


def build_strength_map(caps, regions, masks, condition, light_boundary=0.5, gamma=1.0,
                       s_max_by_label=None):
    """Build pixel-level adaptive strength map S in [0, 1] strictly on INPAINT pixels.

    - Keep and Light-only pixels are strictly 0.0 (never edited by diffusion).
    - For each INPAINT region r: s_r = s_max(label_r) * (1 - normalized_u_r) ** gamma.
    - Where multiple INPAINT regions overlap, takes the conservative minimum strength.
    """
    s_table = S_MAX_BY_LABEL if s_max_by_label is None else s_max_by_label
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
        s_max = float(s_table.get(label, 0.0))
        u_raw = row.get("B3", {}).get("u")
        u_norm = normalize_xai_u(u_raw, light_boundary=light_boundary)
        s_val = np.float32(s_max * ((1.0 - u_norm) ** float(gamma)))
        np.minimum(strength, s_val, out=strength, where=active)
        region_records.append({
            "region_id": row["region_id"],
            "parent_region_id": row["parent_region_id"],
            "semantic_label": label,
            "tile": row.get("tile"),
            "pixels": int(active.sum()),
            "u_raw": None if u_raw is None else float(u_raw),
            "u_norm": u_norm,
            "s_max": s_max,
            "strength": float(s_val),
        })

    # Uncovered or non-INPAINT pixels strictly 0.0
    strength = np.where(np.isfinite(strength) & repaint, strength, np.float32(0.0)).astype(np.float32)
    return strength, region_records


def _neumann_heat_smooth(field, mask, steps, alpha=0.24):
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


def smooth_strength_map(strength_map, caps, regions, masks, condition,
                        sky_steps=600, road_steps=160, alpha=0.24):
    """R3.2 spatial smoothing of Strength Map across 3x3 XAI tiles of the same semantic object.

    - Sky/Cloud continuity: smooths inside `INPAINT & union(sky, cloud)` using Neumann zero-flux
      heat diffusion (`sky_steps=600` -> effective sigma ~ 17.0 px, ~34px smooth transition).
    - Road/Sidewalk continuity: smooths independently inside each `parent_region_id` mask
      (`road_steps=160` -> effective sigma ~ 8.8 px).
    - Strictly zero leakage across semantic objects, T1, Keep, or Light-only.
    """
    repaint = caps == INPAINT
    height, width = caps.shape
    sky_mask = np.zeros((height, width), dtype=bool)
    non_sky_parents = {}

    for row, mask in zip(regions, masks, strict=True):
        if row["permissions"][condition]["B3"] != "inpaint":
            continue
        active = repaint & mask
        if not active.any():
            continue
        label = row["semantic_label"]
        if label in SKY:
            sky_mask |= active
        else:
            pid = (label, row["parent_region_id"])
            if pid not in non_sky_parents:
                non_sky_parents[pid] = active.copy()
            else:
                non_sky_parents[pid] |= active

    out = strength_map.astype(np.float32).copy()
    if sky_mask.any():
        out = _neumann_heat_smooth(out, sky_mask, steps=sky_steps, alpha=alpha)
    for pmask in non_sky_parents.values():
        out = _neumann_heat_smooth(out, pmask, steps=road_steps, alpha=alpha)
    # Enforce hard invariant: Keep / Light-only strictly 0.0
    out[~repaint] = 0.0
    return out


def differential_schedule_steps(strength_lat, total_steps=50):
    """Compute per-step threshold schedule for Differential Diffusion (Algorithm 1, arXiv:2306.00950).

    Returns (active_total, start_index, thresholds) where:
      - s_top = max(strength_lat)
      - active_total = int(total_steps * s_top) (at least 1 when s_top > 0, 0 when s_top <= 0)
      - At active step k (0 <= k < active_total), remaining fraction is tau_k = (active_total - k) / total_steps.
      - Pixel p is active at step k iff strength_lat[p] >= tau_k - 1e-6.
      - Thus: S=0.80 -> 40 steps, S=0.35 -> 17 steps, S=0.30 -> 15 steps, S=0.00 -> 0 steps.
    """
    s_top = float(np.max(strength_lat)) if strength_lat.size else 0.0
    if s_top <= 0.0:
        return 0, total_steps, []
    active_total = max(1, int(total_steps * s_top))
    start_index = total_steps - active_total
    thresholds = [(active_total - k) / float(total_steps) for k in range(active_total)]
    return active_total, start_index, thresholds


def prepare_differential_inputs(rgb, strength_map, depth):
    """Pad RGB, depth, binary inpaint edit mask (S > 0), and strength map to multiples of 8."""
    height, width = rgb.shape[:2]
    if (rgb.shape != (height, width, 3) or depth.shape != rgb.shape
            or strength_map.shape != (height, width)
            or rgb.dtype != np.uint8 or not np.isfinite(depth).all()
            or not np.isfinite(strength_map).all()
            or strength_map.min() < 0 or strength_map.max() > 1):
        raise ValueError("Invalid differential diffusion inputs")
    edit = strength_map > 0
    pad = ((0, -height % 8), (0, -width % 8))
    rgb_pad = (*pad, (0, 0))
    padded_inputs = PaddedInputs(
        np.pad(rgb, rgb_pad, mode="reflect"),
        np.pad(edit, pad, constant_values=False),
        np.pad(~edit, pad, constant_values=True),
        np.pad(depth, rgb_pad, mode="reflect"),
    )
    padded_strength = np.pad(strength_map.astype(np.float32), pad, constant_values=0.0)
    return padded_inputs, padded_strength


def propose_differential(pipe, inputs: PaddedInputs, padded_strength: np.ndarray,
                         settings: dict, condition: dict, seed: int):
    """True Differential Diffusion denoising loop for SD1.5 Inpainting + ControlNet Depth + DPM-Solver++.

    Compatibility contract:
      - Channel 5 (inpaint mask) = (S_lat > 0), channels 6-9 = VAE(pixels * (1 - (S > 0))).
        Keep and Light-only pixels (S == 0) remain 100% unmasked in conditioning AND clamped to z_orig_t / z_0
        at every step (0 denoising steps).
      - Inpaint pixels enter denoising at their exact local threshold tau_k = (active_total - k) / steps,
        starting from exact forward-noised z_orig_{t_k} with the shared deterministic noise tensor.
    """
    import torch
    import torch.nn.functional as functional

    height, width = inputs.edit.shape
    if not inputs.edit.any() or float(padded_strength.max()) <= 0.0:
        return (inputs.rgb.astype(np.float32) / 255.0), {
            "active_steps": 0, "differential": True, "s_top": 0.0, "padded_size": [width, height],
        }

    observations = {}
    calls = Counter()

    def observe(name, channels):
        def check(module, args):
            tensor = args[0]
            calls[name] += 1
            if tensor.shape[1] != channels or tensor.dtype != torch.float16:
                raise RuntimeError(f"Unexpected {name} input: {tensor.shape}, {tensor.dtype}")
            observations[name + "_input"] = list(tensor.shape)
        return check

    prompt = " ".join([settings["prefix"], condition["prompt"], settings["suffix"]])
    texts = [settings["negative"], prompt]
    lengths = [len(ids) for ids in pipe.tokenizer(texts, truncation=False).input_ids]
    if max(lengths) > settings["token_limit"]:
        raise ValueError(f"Prompt exceeds configured token limit: {lengths}")
    input_ids = pipe.tokenizer(texts, padding="max_length", max_length=settings["token_limit"],
                               return_tensors="pt").input_ids.to("cuda")
    generator = torch.Generator("cuda").manual_seed(seed)
    unet_hook = pipe.unet.register_forward_pre_hook(observe("unet", 9))
    control_hook = pipe.controlnet.register_forward_pre_hook(observe("controlnet", 4))
    try:
        with torch.inference_mode():
            text = pipe.text_encoder(input_ids)[0]
            pixels = on_gpu(torch, inputs.rgb).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
            depth = on_gpu(torch, inputs.depth).permute(2, 0, 1).unsqueeze(0)
            if inputs.depth.dtype == np.uint8:
                depth = depth / 255
            edit = on_gpu(torch, inputs.edit)[None, None]
            strength_t = on_gpu(torch, padded_strength)[None, None]
            strength_lat = functional.interpolate(strength_t, size=(height // 8, width // 8), mode="area")
            # Zero out any numerical dust below 1e-5 so pure Keep/Light latent blocks stay strictly 0
            strength_lat = torch.where(strength_lat > 1e-5, strength_lat, torch.zeros_like(strength_lat))
            mask_any = (strength_lat > 0).to(dtype=torch.float32)

            s_top = float(strength_lat.max().item())
            active_total, start, thresholds = differential_schedule_steps(
                strength_lat.cpu().numpy(), total_steps=settings["steps"])
            if active_total == 0:
                return (inputs.rgb.astype(np.float32) / 255.0), {
                    "active_steps": 0, "differential": True, "s_top": 0.0, "padded_size": [width, height],
                }

            image_latent = pipe.vae.encode(pixels).latent_dist.sample(generator)
            noise = torch.randn(image_latent.shape, device="cuda", dtype=torch.float32, generator=generator)
            masked_latent = pipe.vae.encode(pixels * (1 - edit)).latent_dist.sample(generator)
            scale = pipe.vae.config.scaling_factor
            z0 = image_latent * scale

            pipe.scheduler.set_timesteps(settings["steps"], device="cuda")
            start_idx = start * pipe.scheduler.order
            timesteps = pipe.scheduler.timesteps[start_idx:]
            pipe.scheduler.set_begin_index(start_idx)
            if len(timesteps) != active_total:
                raise RuntimeError(f"Unexpected differential active schedule length: {len(timesteps)} vs {active_total}")

            latent = pipe.scheduler.add_noise(z0, noise, timesteps[:1])
            inpaint_conditions = torch.cat((mask_any, masked_latent * scale), dim=1).repeat(2, 1, 1, 1)
            control_image = depth.repeat(2, 1, 1, 1).half()

            for k, t in enumerate(timesteps):
                sample = pipe.scheduler.scale_model_input(latent.repeat(2, 1, 1, 1), t).half()
                residuals, middle = pipe.controlnet(
                    sample, t, encoder_hidden_states=text, controlnet_cond=control_image,
                    conditioning_scale=condition["depth_scale"], guess_mode=False, return_dict=False,
                )
                net_input = torch.cat((sample, inpaint_conditions.half()), dim=1)
                estimate = pipe.unet(
                    net_input, t, encoder_hidden_states=text, down_block_additional_residuals=residuals,
                    mid_block_additional_residual=middle, return_dict=False,
                )[0]
                uncond, cond = estimate.float().chunk(2)
                guided = uncond + condition["cfg"] * (cond - uncond)
                latent = pipe.scheduler.step(guided, t, latent, return_dict=False)[0]

                # Differential Diffusion latent clamping: pixels with S < tau_k stay at exact noised z_orig!
                tau_k = thresholds[k]
                active_k = (strength_lat >= tau_k - 1e-6).to(dtype=torch.float32)
                if k + 1 < len(timesteps):
                    z_orig_next = pipe.scheduler.add_noise(z0, noise, timesteps[k + 1 : k + 2])
                    latent = active_k * latent + (1.0 - active_k) * z_orig_next
                else:
                    latent = mask_any * latent + (1.0 - mask_any) * z0

            decoded = pipe.vae.decode(latent.float() / scale, return_dict=False)[0]
            if not torch.isfinite(decoded).all().item():
                raise RuntimeError("Nonfinite differential diffusion image")
            output = (decoded[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1).cpu().numpy()
    finally:
        unet_hook.remove()
        control_hook.remove()
    if calls["unet"] != calls["controlnet"] or calls["unet"] != active_total:
        raise RuntimeError(f"Unexpected forward counts: {calls}")
    return output, {
        **observations,
        "differential": True,
        "s_top": s_top,
        "active_steps": calls["unet"],
        "token_lengths": lengths,
        "dtypes": {name: str(next(getattr(pipe, name).parameters()).dtype)
                   for name in ("unet", "controlnet", "text_encoder", "vae")},
        "scheduler": scheduler_metadata(dict(pipe.scheduler.config)),
        "tf32": torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        "padded_size": [width, height],
    }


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
                          regions, masks, grid_feather_radius=24):
    """R3.3 Light-aware compositing (feather 24px, Keep pixel error == 0).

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
    return output
