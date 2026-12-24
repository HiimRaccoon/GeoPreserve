"""Experimental Phase 5 Round 6: Evidence-Guided Scene Relighting (A/C).

Strictly isolated inside ``src/geocera/experimental/``. Does not modify core
generation, routing, Stage 0-2 artifacts, or Phase 6 training.

Implements the locked GeoCERA Round 6 protocol:
  - R6.0: R4.2 baseline (byte-exact F)
  - R6.1: Sky-guided harmonization (log-luminance b on M, chromaticity c on P)
  - R6.2: Albedo-guided local shading contrast attenuation (d on M per parent CC)
  - R6.3: R6.1 + R6.2 (l = b + d on M, c on P)
  - R6.4: R6.3 + StreetCLIP photometric sensitivity gating (g_light, g_color)
  - R6.4-Uniform: diagnostic constant-gate counterfactual matching weighted budget
  - R6.3-Lstar: diagnostic C01-C10 exception allowing chromaticity c on M (incl. L)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
)

from geocera.artifacts import canonical_bytes, digest
from geocera.evidence.controls import control_positions, shifted_mask
from geocera.evidence.regions import LIGHT as REPO_LIGHT_LABELS, ROADS as REPO_ROAD_LABELS, SKY as REPO_SKY_LABELS
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.composite import _geodesic_with_values
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from geocera.randomness import child_seed

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
FOREGROUND_LABELS = frozenset(REPO_LIGHT_LABELS | REPO_ROAD_LABELS)
SKY_LABELS = frozenset(REPO_SKY_LABELS)
MAIN_VARIANTS = ("R6.0", "R6.1", "R6.2", "R6.3", "R6.4")
ALL_VARIANTS = ("R6.0", "R6.1", "R6.2", "R6.3", "R6.4", "R6.4-Uniform", "R6.3-Lstar")


def load_round6_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load immutable Round 6 experimental configuration and return (cfg, sha256)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported Round 6 config schema_version")
    cfg_sha = digest(canonical_bytes(raw))
    return raw, cfg_sha


def luminance(rgb_lin: np.ndarray) -> np.ndarray:
    """Linear RGB luminance Y = 0.2126 R + 0.7152 G + 0.0722 B (FP32)."""
    return (
        rgb_lin[..., 0] * LUMA_WEIGHTS[0]
        + rgb_lin[..., 1] * LUMA_WEIGHTS[1]
        + rgb_lin[..., 2] * LUMA_WEIGHTS[2]
    ).astype(np.float32)


def _disk_structure(radius: int) -> np.ndarray:
    r = int(radius)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (yy * yy + xx * xx) <= (r * r)


def edge_weight(mask: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Compute w = clip(d / radius, 0, 1) where d is pixel distance to ~mask.

    Uses exact Euclidean distance to outside-of-mask pixels inside the image so
    true image frame borders (e.g. bottom of road) do not create false dark rims.
    Returns 0 outside ``mask`` and 1 everywhere inside if ``mask`` is all-True.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros(m.shape, dtype=np.float32)
    if radius <= 0:
        return m.astype(np.float32)
    if m.all():
        return np.ones(m.shape, dtype=np.float32)
    dist = distance_transform_edt(m).astype(np.float32)
    return np.where(m, np.clip(dist / np.float32(radius), 0.0, 1.0), 0.0).astype(np.float32)


@dataclass
class Round6Domains:
    """Exact native-resolution masks and region ownership for Round 6."""

    K: np.ndarray
    L: np.ndarray
    R: np.ndarray
    UI: np.ndarray
    S: np.ndarray
    M: np.ndarray
    P: np.ndarray
    w_M: np.ndarray
    w_P: np.ndarray
    owners_L: np.ndarray
    parent_ids: list[str]
    parent_id_map: np.ndarray  # int32 index into parent_ids on M, -1 outside M
    semantic_labels: list[str]
    label_map: np.ndarray  # int32 index into semantic_labels on M, -1 outside M
    r_overlap_pixels: int
    region_light_masks: dict[int, np.ndarray]  # row_idx -> active mask in M
    region_color_masks: dict[int, np.ndarray]  # row_idx -> active mask in P


def build_domains(
    rows: list[dict[str, Any]],
    masks: np.ndarray,
    caps: np.ndarray,
    owners_L: np.ndarray,
    ui_locked: np.ndarray,
    condition: str,
    cfg: dict[str, Any],
    method: str = "B3",
) -> Round6Domains:
    """Construct S, M, P, edge weights, parent partition, and per-region masks.

    Rules (Section 2 of Round 6 protocol):
      - S = R & (sky | cloud)
      - M = (L | R) & foreground_labels, excluding K, UI, S, blocked/unlisted.
      - L uses exact R4.2 light_owners partition.
      - Overlapping R pixels take the conservative intersection: if any active R
        region covering pixel p is in SKY or outside foreground_labels, p is
        excluded from M. Each pixel in M belongs to one deterministic parent
        owner (by (-detector_score, region_id)) for R6.2 connected components.
      - P = M & R.
    """
    H, W = caps.shape
    dom_cfg = cfg["domains"]
    fg_labels = frozenset(dom_cfg["foreground_labels"])
    sky_labels = frozenset(dom_cfg["sky_labels"])
    feather_r = float(dom_cfg["edge_feather_radius_px"])

    K = (caps == KEEP)
    L = (caps == LIGHT)
    R = (caps == INPAINT)
    UI = np.asarray(ui_locked, dtype=bool)

    # Active inpaint regions for S and R-foreground intersection
    sky_union = np.zeros((H, W), dtype=bool)
    r_disallowed = np.zeros((H, W), dtype=bool)
    r_fg_any = np.zeros((H, W), dtype=bool)
    r_fg_count = np.zeros((H, W), dtype=np.int32)
    r_primary_owner = np.full((H, W), -1, dtype=np.int32)

    ordered = sorted(
        range(len(rows)),
        key=lambda idx: (-float(rows[idx].get("detector_score", 0.0)), rows[idx]["region_id"]),
    )

    for idx in ordered:
        row = rows[idx]
        if row["permissions"][condition][method] != "inpaint":
            continue
        rm = R & masks[idx]
        if not rm.any():
            continue
        lbl = row["semantic_label"]
        if lbl in sky_labels:
            sky_union |= rm
            r_disallowed |= rm
        elif lbl in fg_labels:
            r_fg_any |= rm
            r_fg_count[rm] += 1
            assign = rm & (r_primary_owner == -1)
            r_primary_owner[assign] = idx
        else:
            r_disallowed |= rm

    S = R & sky_union & (~UI) & (~K)
    M_R = R & r_fg_any & (~r_disallowed) & (~S) & (~K) & (~UI)

    # L domain: strictly via R4.2 light_owners
    M_L = np.zeros((H, W), dtype=bool)
    for owner_idx in np.unique(owners_L[owners_L >= 0]):
        oi = int(owner_idx)
        if rows[oi]["semantic_label"] in fg_labels:
            M_L |= (owners_L == oi)
    M_L &= L & (~K) & (~UI) & (~S)

    M = M_L | M_R
    P = M_R.copy()

    # Deterministic parent_id_map & label_map strictly on M
    parent_ids: list[str] = []
    parent_to_idx: dict[str, int] = {}
    semantic_labels: list[str] = []
    label_to_idx: dict[str, int] = {}
    parent_id_map = np.full((H, W), -1, dtype=np.int32)
    label_map = np.full((H, W), -1, dtype=np.int32)

    def _get_parent_idx(pid: str) -> int:
        if pid not in parent_to_idx:
            parent_to_idx[pid] = len(parent_ids)
            parent_ids.append(pid)
        return parent_to_idx[pid]

    def _get_label_idx(lbl: str) -> int:
        if lbl not in label_to_idx:
            label_to_idx[lbl] = len(semantic_labels)
            semantic_labels.append(lbl)
        return label_to_idx[lbl]

    # Assign L pixels
    for owner_idx in np.unique(owners_L[M_L]):
        oi = int(owner_idx)
        sel = M_L & (owners_L == oi)
        row = rows[oi]
        parent_id_map[sel] = _get_parent_idx(row["parent_region_id"])
        label_map[sel] = _get_label_idx(row["semantic_label"])

    # Assign P (M_R) pixels
    for owner_idx in np.unique(r_primary_owner[M_R]):
        oi = int(owner_idx)
        sel = M_R & (r_primary_owner == oi)
        row = rows[oi]
        parent_id_map[sel] = _get_parent_idx(row["parent_region_id"])
        label_map[sel] = _get_label_idx(row["semantic_label"])

    # Per-region active masks for R6.4 scoring (L via R4.2 owner, R via active inpaint mask & P)
    region_light_masks: dict[int, np.ndarray] = {}
    region_color_masks: dict[int, np.ndarray] = {}
    for idx, row in enumerate(rows):
        if row["semantic_label"] not in fg_labels:
            continue
        perm = row["permissions"][condition][method]
        if perm == "light_only":
            ml = M_L & (owners_L == idx)
            if ml.any():
                region_light_masks[idx] = ml
        elif perm == "inpaint":
            # An inpaint region can contribute to P, and if another overlapping region
            # lowered cap to L it is already owned on L by its L owner.
            mp = P & masks[idx]
            if mp.any():
                region_light_masks[idx] = mp
                region_color_masks[idx] = mp

    w_M = edge_weight(M, feather_r)
    w_P = edge_weight(P, feather_r)

    return Round6Domains(
        K=K,
        L=L,
        R=R,
        UI=UI,
        S=S,
        M=M,
        P=P,
        w_M=w_M,
        w_P=w_P,
        owners_L=owners_L,
        parent_ids=parent_ids,
        parent_id_map=parent_id_map,
        semantic_labels=semantic_labels,
        label_map=label_map,
        r_overlap_pixels=int(np.count_nonzero(M_R & (r_fg_count > 1))),
        region_light_masks=region_light_masks,
        region_color_masks=region_color_masks,
    )


def compute_sky_harmonization(
    F_lin: np.ndarray,
    T_lin: np.ndarray,
    S: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """R6.1: Estimate log-luminance shift b and log-chromaticity vector c from sky S'."""
    r61 = cfg["r61_sky"]
    eps = np.float32(cfg["color_math"]["eps"])
    H, W = S.shape
    total_px = H * W

    struct = _disk_structure(int(r61["erosion_radius_px"]))
    eroded = binary_erosion(
        np.asarray(S, dtype=bool),
        structure=struct,
        border_value=int(r61.get("erosion_border_value", 0)),
    )

    Y_F = luminance(F_lin)
    Y_T = luminance(T_lin)
    min_lum = float(r61["min_luminance"])
    max_ch = float(r61["max_channel"])

    valid = (
        eroded
        & (np.minimum(Y_F, Y_T) >= min_lum)
        & (F_lin.max(axis=-1) < max_ch)
        & (T_lin.max(axis=-1) < max_ch)
    )
    valid_px = int(np.count_nonzero(valid))
    valid_frac = valid_px / float(total_px)

    if valid_frac < float(r61["min_valid_sky_fraction"]):
        return {
            "b": np.float32(0.0),
            "c": np.zeros(3, dtype=np.float32),
            "sky_unavailable": True,
            "sky_raw_fraction": float(np.count_nonzero(S) / total_px),
            "sky_eroded_fraction": float(np.count_nonzero(eroded) / total_px),
            "sky_valid_fraction": float(valid_frac),
            "sky_valid_pixels": valid_px,
            "raw_delta_log_y_median": 0.0,
            "raw_v": [0.0, 0.0, 0.0],
        }

    scale = float(r61["strength_scale"])
    b_bound = math.log(float(r61["b_ratio_bound"]))
    c_bound = math.log(float(r61["c_ratio_bound"]))

    log_yf = np.log(Y_F[valid] + eps)
    log_yt = np.log(Y_T[valid] + eps)
    med_dlogy = float(np.median(log_yf - log_yt))
    b = float(np.clip(scale * med_dlogy, -b_bound, b_bound))

    v = np.zeros(3, dtype=np.float64)
    for j in range(3):
        qf = np.log(F_lin[valid, j] + eps) - log_yf
        qt = np.log(T_lin[valid, j] + eps) - log_yt
        v[j] = float(np.median(qf - qt))
    v_centered = v - float(np.mean(v))
    c = np.clip(scale * v_centered, -c_bound, c_bound).astype(np.float32)

    return {
        "b": np.float32(b),
        "c": c,
        "sky_unavailable": False,
        "sky_raw_fraction": float(np.count_nonzero(S) / total_px),
        "sky_eroded_fraction": float(np.count_nonzero(eroded) / total_px),
        "sky_valid_fraction": float(valid_frac),
        "sky_valid_pixels": valid_px,
        "raw_delta_log_y_median": med_dlogy,
        "raw_v": [float(x) for x in v],
    }


def compute_albedo_shadow_attenuation(
    X_lin: np.ndarray,
    A_lin: np.ndarray,
    M: np.ndarray,
    parent_id_map: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """R6.2: Connected-component local shading contrast attenuation using diffuse albedo."""
    r62 = cfg["r62_albedo"]
    eps = np.float32(cfg["color_math"]["eps"])
    H, W = M.shape

    Y_X = luminance(X_lin)
    Y_A = luminance(A_lin)
    if not np.isfinite(Y_A).all() or not np.isfinite(Y_X).all():
        raise ValueError("Non-finite luminance encountered in R6.2 shadow attenuation")

    s_raw = (np.log(Y_X + eps) - np.log(Y_A + eps)).astype(np.float32)
    valid_global = (
        M
        & (Y_X >= float(r62["min_luminance"]))
        & (Y_A >= float(r62["min_luminance"]))
        & (X_lin.max(axis=-1) < float(r62["max_channel"]))
    )

    sigma_fine = float(r62["sigma_fine_px"])
    sigma_local = float(r62["sigma_local_factor"]) * float(min(H, W))
    min_mass = float(r62["min_gaussian_mass"])
    scale = float(r62["attenuation_scale"])
    d_bound = math.log(float(r62["d_ratio_bound"]))

    d_map = np.zeros((H, W), dtype=np.float32)
    s_fine_map = np.zeros((H, W), dtype=np.float32)
    s_local_map = np.zeros((H, W), dtype=np.float32)
    valid_d_mask = np.zeros((H, W), dtype=bool)

    struct8 = np.ones((3, 3), dtype=np.int32)
    pad_margin = int(math.ceil(4.0 * sigma_local)) + 2
    cc_count = 0

    for pidx in np.unique(parent_id_map[M]):
        pi = int(pidx)
        if pi < 0:
            continue
        p_mask = M & (parent_id_map == pi)
        labeled, n_cc = cc_label(p_mask, structure=struct8)
        for cid in range(1, n_cc + 1):
            cc_count += 1
            cc_mask = labeled == cid
            m_cc = cc_mask & valid_global
            if not m_cc.any():
                continue

            ys, xs = np.nonzero(m_cc)
            y0 = max(0, int(ys.min()) - pad_margin)
            y1 = min(H, int(ys.max()) + 1 + pad_margin)
            x0 = max(0, int(xs.min()) - pad_margin)
            x1 = min(W, int(xs.max()) + 1 + pad_margin)

            sub_m = m_cc[y0:y1, x0:x1]
            sub_mf = sub_m.astype(np.float32)
            sub_s = s_raw[y0:y1, x0:x1]

            w_fine = gaussian_filter(sub_mf, sigma=sigma_fine, mode="constant", cval=0.0).astype(np.float32)
            num_fine = gaussian_filter(sub_mf * sub_s, sigma=sigma_fine, mode="constant", cval=0.0).astype(np.float32)
            s_fine = num_fine / (w_fine + np.float32(1e-6))

            w_local = gaussian_filter(sub_mf, sigma=sigma_local, mode="constant", cval=0.0).astype(np.float32)
            num_local = gaussian_filter(sub_mf * s_fine, sigma=sigma_local, mode="constant", cval=0.0).astype(np.float32)
            s_local = num_local / (w_local + np.float32(1e-6))

            ok = sub_m & (w_fine >= min_mass) & (w_local >= min_mass)
            if not ok.any():
                continue

            sub_d = np.clip(
                np.float32(scale) * (s_local - s_fine),
                np.float32(-d_bound),
                np.float32(d_bound),
            ).astype(np.float32)

            d_map[y0:y1, x0:x1] = np.where(ok, sub_d, d_map[y0:y1, x0:x1])
            s_fine_map[y0:y1, x0:x1] = np.where(ok, s_fine, s_fine_map[y0:y1, x0:x1])
            s_local_map[y0:y1, x0:x1] = np.where(ok, s_local, s_local_map[y0:y1, x0:x1])
            valid_d_mask[y0:y1, x0:x1] |= ok

    return {
        "d_map": d_map,
        "s_raw": s_raw,
        "s_fine_map": s_fine_map,
        "s_local_map": s_local_map,
        "valid_d_mask": valid_d_mask,
        "sigma_fine": sigma_fine,
        "sigma_local": sigma_local,
        "component_count": cc_count,
        "valid_fraction_of_M": float(
            np.count_nonzero(valid_d_mask) / max(1, int(np.count_nonzero(M)))
        ),
    }


def smooth_xai_gates(
    raw_gate: np.ndarray,
    domain: np.ndarray,
    rows: list[dict[str, Any]],
    masks: np.ndarray,
    parent_id_map: np.ndarray,
    label_map: np.ndarray,
    parent_ids: list[str],
    locked_na_mask: np.ndarray,
    grid: int = 3,
    radius: float = 24.0,
) -> np.ndarray:
    """Smooth XAI gate field across 3x3 tile cuts in a 24px geodesic band.

    Properties:
      - Strictly inside each (parent_region_id, semantic_label) subset of ``domain``.
      - Never leaks across K, UI, other labels, other parents, or into ``locked_na_mask``.
      - Exact identity on constant fields (``raw_gate`` constant on active domain).
      - C0 continuous across inter-tile grid cuts (active-active meets at midpoint;
        active-NA feathers smoothly to 0 inside active side while NA stays 0).
    """
    H, W = domain.shape
    out = np.where(domain & (~locked_na_mask), raw_gate, np.float32(0.0)).astype(np.float32)
    if radius <= 0 or not (domain & (~locked_na_mask)).any():
        return out

    # Identify tiled parent_region_ids
    tiled_parents = {
        row["parent_region_id"] for row in rows if row.get("tile") is not None
    }
    if not tiled_parents:
        return out

    steps = int(math.ceil(radius)) + 1
    parent_name_to_idx = {name: i for i, name in enumerate(parent_ids)}

    for pid in sorted(tiled_parents):
        pidx = parent_name_to_idx.get(pid)
        if pidx is None:
            continue
        p_dom = domain & (parent_id_map == pidx)
        if not p_dom.any():
            continue
        for lidx in np.unique(label_map[p_dom]):
            li = int(lidx)
            if li < 0:
                continue
            sub_dom = p_dom & (label_map == li)
            active_dom = sub_dom & (~locked_na_mask)
            if not active_dom.any():
                continue
            # Fast constant check across entire sub_dom (including NA status)
            vals_sub = out[sub_dom]
            if float(vals_sub.max() - vals_sub.min()) <= 1e-7 and not (sub_dom & locked_na_mask).any():
                continue

            cur = out.copy()
            # Two separable passes: X-cuts then Y-cuts -> exact C0 at 4-tile corners
            for axis in ("x", "y"):
                cuts = [
                    k * (W if axis == "x" else H) // grid
                    for k in range(1, grid)
                ]
                cuts = [c for c in cuts if 0 < c < (W if axis == "x" else H)]
                if not cuts:
                    continue

                # Partition active_dom into strips along this axis so propagation
                # stays strictly on each side of the cut
                bounds = [0] + cuts + [W if axis == "x" else H]
                next_cur = cur.copy()

                for s_idx in range(len(bounds) - 1):
                    b0, b1 = bounds[s_idx], bounds[s_idx + 1]
                    strip = np.zeros((H, W), dtype=bool)
                    if axis == "x":
                        strip[:, b0:b1] = active_dom[:, b0:b1]
                    else:
                        strip[b0:b1, :] = active_dom[b0:b1, :]
                    if not strip.any():
                        continue

                    seeds_act = np.zeros((H, W), dtype=bool)
                    seed_act_vals = np.zeros((H, W), dtype=np.float32)
                    seeds_na = np.zeros((H, W), dtype=bool)

                    # Left / top cut at b0
                    if b0 > 0:
                        if axis == "x":
                            m_both = strip[:, b0] & sub_dom[:, b0 - 1]
                            m_na = m_both & locked_na_mask[:, b0 - 1]
                            m_ac = m_both & (~locked_na_mask[:, b0 - 1])
                            seeds_na[:, b0] |= m_na
                            seeds_act[:, b0] |= m_ac
                            seed_act_vals[:, b0] = np.where(m_ac, cur[:, b0 - 1], seed_act_vals[:, b0])
                        else:
                            m_both = strip[b0, :] & sub_dom[b0 - 1, :]
                            m_na = m_both & locked_na_mask[b0 - 1, :]
                            m_ac = m_both & (~locked_na_mask[b0 - 1, :])
                            seeds_na[b0, :] |= m_na
                            seeds_act[b0, :] |= m_ac
                            seed_act_vals[b0, :] = np.where(m_ac, cur[b0 - 1, :], seed_act_vals[b0, :])

                    # Right / bottom cut at b1
                    limit = W if axis == "x" else H
                    if b1 < limit:
                        if axis == "x":
                            m_both = strip[:, b1 - 1] & sub_dom[:, b1]
                            m_na = m_both & locked_na_mask[:, b1]
                            m_ac = m_both & (~locked_na_mask[:, b1])
                            seeds_na[:, b1 - 1] |= m_na
                            seeds_act[:, b1 - 1] |= m_ac
                            seed_act_vals[:, b1 - 1] = np.where(m_ac, cur[:, b1], seed_act_vals[:, b1 - 1])
                        else:
                            m_both = strip[b1 - 1, :] & sub_dom[b1, :]
                            m_na = m_both & locked_na_mask[b1, :]
                            m_ac = m_both & (~locked_na_mask[b1, :])
                            seeds_na[b1 - 1, :] |= m_na
                            seeds_act[b1 - 1, :] |= m_ac
                            seed_act_vals[b1 - 1, :] = np.where(m_ac, cur[b1, :], seed_act_vals[b1 - 1, :])

                    updated = cur[strip].copy()
                    if seeds_act.any():
                        d_a, v_a = _geodesic_with_values(strip, seeds_act, seed_act_vals, steps)
                        alpha_a = (
                            np.float32(0.5)
                            * np.clip(1.0 - (d_a - 1.0) / np.float32(radius), 0.0, 1.0)
                        ).astype(np.float32)
                        alpha_a = np.where(np.isfinite(d_a), alpha_a, np.float32(0.0))
                        blended = (1.0 - alpha_a[strip]) * updated + alpha_a[strip] * v_a[strip]
                        updated = blended.astype(np.float32)

                    if seeds_na.any():
                        d_n, _ = _geodesic_with_values(
                            strip, seeds_na, np.zeros((H, W), dtype=np.float32), steps
                        )
                        keep_w = np.clip((d_n - 1.0) / np.float32(radius), 0.0, 1.0).astype(np.float32)
                        keep_w = np.where(np.isfinite(d_n), keep_w, np.float32(1.0))
                        updated = (updated * keep_w[strip]).astype(np.float32)

                    next_cur[strip] = updated
                cur = next_cur
            out[active_dom] = cur[active_dom]

    out[~domain | locked_na_mask] = np.float32(0.0)
    return out


def apply_combiner(
    F_bytes: np.ndarray,
    T_bytes: np.ndarray,
    X_bytes: np.ndarray,
    l_field: np.ndarray | float,
    c_vec: np.ndarray,
    domains: Round6Domains,
    cfg: dict[str, Any],
    *,
    g_light: np.ndarray | float = 1.0,
    g_color: np.ndarray | float = 1.0,
    allow_color_on_M: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the unified Round 6 combiner (Section 5) with strict invariants.

    Returns ``(output_uint8, stats_dict)``.
    """
    H, W = F_bytes.shape[:2]
    if not domains.M.any():
        return F_bytes.copy(), {
            "empty_M": True,
            "pre_clip_fraction": 0.0,
            "post_clip_fraction": 0.0,
            "l_clamp_fraction": 0.0,
            "changed_pixels": 0,
            "changed_fraction": 0.0,
            "keep_max_error": 0,
            "ui_max_error": 0,
            "outside_M_max_error": 0,
        }

    F_lin = linear(F_bytes / np.float32(255.0))
    T_lin = linear(T_bytes / np.float32(255.0))
    Y_F = luminance(F_lin)
    Y_T = luminance(T_lin)

    a_bound = np.float32(math.log(float(cfg["combiner"]["a_ratio_bound"])))
    y_eps = np.float32(cfg["color_math"]["y_min_eps"])
    l_lo_mul, l_hi_mul = [np.float32(x) for x in cfg["combiner"]["l_luminance_bounds"]]

    l_arr = np.broadcast_to(np.asarray(l_field, dtype=np.float32), (H, W))
    gl_arr = np.broadcast_to(np.asarray(g_light, dtype=np.float32), (H, W))
    gc_arr = np.broadcast_to(np.asarray(g_color, dtype=np.float32), (H, W))
    c_arr = np.asarray(c_vec, dtype=np.float32).reshape(3)

    a = np.clip(domains.w_M * gl_arr * l_arr, -a_bound, a_bound).astype(np.float32)
    a = np.where(domains.M, a, np.float32(0.0))

    w_col = domains.w_M if allow_color_on_M else domains.w_P
    col_dom = domains.M if allow_color_on_M else domains.P
    k_scalar = np.where(col_dom, w_col * gc_arr, np.float32(0.0)).astype(np.float32)
    k = k_scalar[..., None] * c_arr[None, None, :]

    no_color = np.all(k == 0.0, axis=-1)
    if no_color.all():
        U = F_lin
    else:
        V = F_lin * np.exp(k)
        Y_V = luminance(V)
        valid_v = (~no_color) & (Y_V > y_eps)
        scale_v = np.where(valid_v, Y_F / np.maximum(Y_V, y_eps), np.float32(1.0))
        U = np.where(valid_v[..., None], V * scale_v[..., None], F_lin)

    raw_out = U * np.exp(a)[..., None]

    M_count = max(1, int(np.count_nonzero(domains.M)))
    pre_clip = domains.M & (np.any((raw_out < 0.0) | (raw_out > 1.0), axis=-1))
    out_lin = np.clip(raw_out, 0.0, 1.0).astype(np.float32)

    # Luminance bound on L: [min(0.80 Y(T), Y(F)), max(1.20 Y(T), Y(F))]
    M_L = domains.M & domains.L
    l_clamped = np.zeros((H, W), dtype=bool)
    post_clip = np.zeros((H, W), dtype=bool)
    if M_L.any():
        y_out = luminance(out_lin)
        y_lo = np.minimum(l_lo_mul * Y_T, Y_F)
        y_hi = np.maximum(l_hi_mul * Y_T, Y_F)
        need_clamp = M_L & (y_out > y_eps) & ((y_out < y_lo - 1e-7) | (y_out > y_hi + 1e-7))
        l_clamped = need_clamp
        if need_clamp.any():
            y_target = np.clip(y_out, y_lo, y_hi)
            s_achrom = np.where(need_clamp, y_target / np.maximum(y_out, y_eps), np.float32(1.0))
            scaled = out_lin * s_achrom[..., None]
            post_clip = need_clamp & np.any((scaled < 0.0) | (scaled > 1.0), axis=-1)
            out_lin = np.where(need_clamp[..., None], np.clip(scaled, 0.0, 1.0), out_lin)

    out_bytes = rgb_bytes(out_lin)

    # Strict byte locks for unchanged pixels, outside M, K, and UI
    no_change = (~domains.M) | ((a == 0.0) & no_color)
    out_bytes[no_change] = F_bytes[no_change]
    out_bytes[domains.K] = T_bytes[domains.K]
    out_bytes[domains.UI] = X_bytes[domains.UI]

    keep_err = int(np.max(np.abs(out_bytes[domains.K].astype(np.int16) - T_bytes[domains.K].astype(np.int16)))) if domains.K.any() else 0
    ui_err = int(np.max(np.abs(out_bytes[domains.UI].astype(np.int16) - X_bytes[domains.UI].astype(np.int16)))) if domains.UI.any() else 0
    out_m = ~domains.M
    outside_err = int(np.max(np.abs(out_bytes[out_m].astype(np.int16) - F_bytes[out_m].astype(np.int16)))) if out_m.any() else 0
    if keep_err != 0 or ui_err != 0 or outside_err != 0:
        raise ValueError(
            f"Combiner invariant violated: keep={keep_err}, ui={ui_err}, outside_M={outside_err}"
        )

    changed_px = int(np.count_nonzero(np.any(out_bytes != F_bytes, axis=-1)))
    L_count = max(1, int(np.count_nonzero(M_L)))
    return out_bytes, {
        "empty_M": False,
        "pre_clip_fraction": float(np.count_nonzero(pre_clip) / M_count),
        "post_clip_fraction": float(np.count_nonzero(post_clip) / L_count) if M_L.any() else 0.0,
        "l_clamp_fraction": float(np.count_nonzero(l_clamped) / L_count) if M_L.any() else 0.0,
        "changed_pixels": changed_px,
        "changed_fraction": float(changed_px / (H * W)),
        "keep_max_error": keep_err,
        "ui_max_error": ui_err,
        "outside_M_max_error": outside_err,
        "a_map": a,
        "k_map": k,
    }


def apply_log_field_on_F(
    F_lin: np.ndarray,
    F_bytes: np.ndarray,
    a_field: np.ndarray | None,
    k_field: np.ndarray | None,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Apply a shifted log-space field directly on F for in-memory StreetCLIP controls.

    Never shifts RGB content; shifts only the log-luminance ``a_field`` or
    log-chromaticity ``k_field`` and preserves luminance on the color branch.
    """
    y_eps = np.float32(cfg["color_math"]["y_min_eps"])
    Y_F = luminance(F_lin)
    if k_field is not None:
        active = np.any(k_field != 0.0, axis=-1)
        if not active.any():
            return F_bytes.copy()
        out_lin = F_lin.copy()
        V = F_lin[active] * np.exp(k_field[active])
        Y_V = V[:, 0] * LUMA_WEIGHTS[0] + V[:, 1] * LUMA_WEIGHTS[1] + V[:, 2] * LUMA_WEIGHTS[2]
        ok = Y_V > y_eps
        U = F_lin[active].copy()
        U[ok] = V[ok] * (Y_F[active][ok, None] / Y_V[ok, None])
        out_lin[active] = np.clip(U, 0.0, 1.0)
        out_bytes = rgb_bytes(out_lin)
        out_bytes[~active] = F_bytes[~active]
        return out_bytes

    if a_field is not None:
        active = a_field != 0.0
        if not active.any():
            return F_bytes.copy()
        out_lin = F_lin.copy()
        out_lin[active] = np.clip(F_lin[active] * np.exp(a_field[active, None]), 0.0, 1.0)
        out_bytes = rgb_bytes(out_lin)
        out_bytes[~active] = F_bytes[~active]
        return out_bytes

    return F_bytes.copy()


def _valid_stage2_offsets(
    mask: np.ndarray,
    stage2_controls: list[dict[str, Any]],
    ui_locked: np.ndarray,
    limit: int,
) -> list[tuple[int, int]]:
    """Reuse Stage 2 offsets that remain strictly in-bounds and disjoint from UI."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return []
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    valid: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for item in stage2_controls:
        off = item.get("offset")
        if not off or len(off) != 2:
            continue
        dx, dy = int(off[0]), int(off[1])
        if (dx == 0 and dy == 0) or (dx, dy) in seen:
            continue
        if x0 + dx < 0 or x1 + dx >= W or y0 + dy < 0 or y1 + dy >= H:
            continue
        sm = shifted_mask(mask, (dx, dy))
        if np.any(sm & ui_locked):
            continue
        valid.append((dx, dy))
        seen.add((dx, dy))
        if len(valid) >= limit:
            break
    return valid


def resolve_branch_controls(
    mask: np.ndarray,
    row: dict[str, Any],
    source_id: str,
    ui_locked: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[list[tuple[int, int]], str, int | None]:
    """Resolve up to 8 valid control offsets (reusing Stage 2 when valid)."""
    r64 = cfg["r64_photometric_evidence"]
    c_max = int(r64["controls_max"])
    c_min = int(r64["controls_min"])

    reused = _valid_stage2_offsets(mask, row.get("controls", []), ui_locked, c_max)
    if len(reused) >= c_min:
        return reused, "reused_stage2", row.get("control_seed")

    seed = child_seed(
        int(r64["root_seed"]),
        str(r64["control_seed_namespace"]),
        [source_id, row["region_id"]],
    )
    generated = control_positions(mask, seed, limit=c_max, excluded=ui_locked)
    return [(int(dx), int(dy)) for dx, dy in generated], "generated_r6", seed


def score_r64_photometric_evidence(
    F_bytes: np.ndarray,
    T_bytes: np.ndarray,
    X_bytes: np.ndarray,
    l_field: np.ndarray,
    c_vec: np.ndarray,
    domains: Round6Domains,
    rows: list[dict[str, Any]],
    masks: np.ndarray,
    class_id: int,
    confuser_id: int,
    source_id: str,
    streetclip_fn: Callable[[list[np.ndarray]], np.ndarray],
    cfg: dict[str, Any],
    batch_size: int = 8,
) -> dict[str, Any]:
    """R6.4: Score per-region light & color perturbations using contrastive StreetCLIP.

    Returns raw/smoothed gate maps, locked NA masks, per-region records, and
    detailed branch coverage counts.
    """
    H, W = F_bytes.shape[:2]
    r64 = cfg["r64_photometric_evidence"]
    min_frac = float(r64["min_region_fraction"])
    c_min = int(r64["controls_min"])
    q_val = float(r64["control_quantile"])
    tau_floor = float(r64["threshold_floor"])
    a_bound = np.float32(math.log(float(cfg["combiner"]["a_ratio_bound"])))

    F_lin = linear(F_bytes / np.float32(255.0))
    a_full = np.where(domains.M, np.clip(domains.w_M * l_field, -a_bound, a_bound), np.float32(0.0)).astype(np.float32)
    k_full = np.where(domains.P[..., None], domains.w_P[..., None] * c_vec[None, None, :], np.float32(0.0)).astype(np.float32)

    # Batch queue for StreetCLIP inference (always index 0 = F)
    queue: list[np.ndarray] = [F_bytes]
    score_chunks: list[np.ndarray] = []
    next_idx = 1

    def enqueue(img_bytes: np.ndarray) -> int:
        nonlocal next_idx
        idx = next_idx
        next_idx += 1
        queue.append(img_bytes)
        if len(queue) >= batch_size:
            cos = np.asarray(streetclip_fn(queue), dtype=np.float64)
            if not np.isfinite(cos).all():
                raise ValueError("StreetCLIP returned non-finite cosines in R6.4")
            score_chunks.append(cos)
            queue.clear()
        return idx

    branch_records: list[dict[str, Any]] = []
    # Cache offsets per region so light and color share the exact same offsets when valid
    offsets_cache: dict[tuple[int, bytes], tuple[list[tuple[int, int]], str, int | None]] = {}

    for branch, mask_dict in (("light", domains.region_light_masks), ("color", domains.region_color_masks)):
        for row_idx in sorted(mask_dict):
            row = rows[row_idx]
            rmask = mask_dict[row_idx]
            area_frac = float(rmask.mean())

            rec: dict[str, Any] = {
                "row_idx": row_idx,
                "region_id": row["region_id"],
                "parent_region_id": row["parent_region_id"],
                "semantic_label": row["semantic_label"],
                "branch": branch,
                "area_fraction": area_frac,
                "status": None,
                "na_reason": None,
                "g": None,
                "I": None,
                "tau": None,
                "u": None,
                "control_source": None,
                "control_seed": None,
                "offsets": [],
                "offsets_sha256": None,
                "variant_idx": None,
                "control_idxs": [],
            }

            if area_frac < min_frac:
                rec["status"] = "na_locked"
                rec["na_reason"] = "too_small"
                rec["g"] = 0.0
                branch_records.append(rec)
                continue

            # Build region-only perturbation using the EXACT unified combiner (gate=1)
            reg_gate = rmask.astype(np.float32)
            if branch == "light":
                pert_bytes, _ = apply_combiner(
                    F_bytes, T_bytes, X_bytes, l_field, np.zeros(3, dtype=np.float32),
                    domains, cfg, g_light=reg_gate, g_color=0.0,
                )
            else:
                pert_bytes, _ = apply_combiner(
                    F_bytes, T_bytes, X_bytes, 0.0, c_vec,
                    domains, cfg, g_light=0.0, g_color=reg_gate,
                )

            if np.array_equal(pert_bytes, F_bytes):
                rec["status"] = "inactive_noop"
                rec["g"] = 1.0
                branch_records.append(rec)
                continue

            # Resolve controls (share exact offsets between light & color when mask matches)
            mask_sig = digest(rmask.tobytes()).encode("ascii")
            cache_key = (row_idx, mask_sig)
            if cache_key not in offsets_cache:
                offsets_cache[cache_key] = resolve_branch_controls(
                    rmask, row, source_id, domains.UI, cfg
                )
            offsets, ctrl_src, ctrl_seed = offsets_cache[cache_key]
            rec["control_source"] = ctrl_src
            rec["control_seed"] = ctrl_seed
            rec["offsets"] = [list(o) for o in offsets]
            rec["offsets_sha256"] = digest(canonical_bytes(rec["offsets"]))

            if len(offsets) < c_min:
                rec["status"] = "na_locked"
                rec["na_reason"] = "insufficient_controls"
                rec["g"] = 0.0
                branch_records.append(rec)
                continue

            rec["status"] = "active"
            rec["variant_idx"] = enqueue(pert_bytes)

            # Enqueue shifted log-field controls (in-memory only!)
            ctrl_idxs: list[int] = []
            if branch == "light":
                a_reg = np.where(rmask, a_full, np.float32(0.0))
                for dx, dy in offsets:
                    a_sh = np.roll(a_reg, (dy, dx), axis=(0, 1))
                    ctrl_img = apply_log_field_on_F(F_lin, F_bytes, a_sh, None, cfg)
                    ctrl_idxs.append(enqueue(ctrl_img))
            else:
                k_reg = np.where(rmask[..., None], k_full, np.float32(0.0))
                for dx, dy in offsets:
                    k_sh = np.roll(k_reg, (dy, dx), axis=(0, 1))
                    ctrl_img = apply_log_field_on_F(F_lin, F_bytes, None, k_sh, cfg)
                    ctrl_idxs.append(enqueue(ctrl_img))
            rec["control_idxs"] = ctrl_idxs
            branch_records.append(rec)

    if queue:
        cos = np.asarray(streetclip_fn(queue), dtype=np.float64)
        if not np.isfinite(cos).all():
            raise ValueError("StreetCLIP returned non-finite cosines in R6.4")
        score_chunks.append(cos)
        queue.clear()

    cosines = np.concatenate(score_chunks, axis=0)
    D = cosines[:, class_id] - cosines[:, confuser_id]
    if not np.isfinite(D).all():
        raise ValueError("Non-finite contrastive score D(V) in R6.4")
    D_F = float(D[0])

    for rec in branch_records:
        if rec["status"] != "active":
            continue
        I_val = float(D_F - D[rec["variant_idx"]])
        I_ctrls = [float(D_F - D[ci]) for ci in rec["control_idxs"]]
        tau = max(tau_floor, float(np.quantile(I_ctrls, q_val, method="linear")))
        u = max(0.0, I_val) / tau
        g = 1.0 / (1.0 + u)
        if not all(math.isfinite(x) for x in (I_val, tau, u, g)):
            raise ValueError(f"Non-finite R6.4 gate values for {rec['region_id']} ({rec['branch']})")
        rec["I"] = I_val
        rec["I_controls"] = I_ctrls
        rec["tau"] = tau
        rec["u"] = u
        rec["g"] = g

    # Build raw gate maps & locked NA masks (conservative min across overlapping R regions)
    g_light_raw = np.full((H, W), np.inf, dtype=np.float32)
    g_color_raw = np.full((H, W), np.inf, dtype=np.float32)
    na_light = np.zeros((H, W), dtype=bool)
    na_color = np.zeros((H, W), dtype=bool)

    for rec in branch_records:
        row_idx = rec["row_idx"]
        g_val = np.float32(rec["g"])
        if rec["branch"] == "light":
            rm = domains.region_light_masks[row_idx]
            np.minimum(g_light_raw, g_val, out=g_light_raw, where=rm)
            if rec["status"] == "na_locked":
                na_light |= rm
        else:
            rm = domains.region_color_masks[row_idx]
            np.minimum(g_color_raw, g_val, out=g_color_raw, where=rm)
            if rec["status"] == "na_locked":
                na_color |= rm

    g_light_raw = np.where(domains.M & np.isfinite(g_light_raw) & (~na_light), g_light_raw, np.float32(0.0))
    g_color_raw = np.where(domains.P & np.isfinite(g_color_raw) & (~na_color), g_color_raw, np.float32(0.0))

    grid = int(cfg["domains"]["grid"])
    geo_r = float(cfg["domains"]["xai_tile_geodesic_radius_px"])
    g_light_smooth = smooth_xai_gates(
        g_light_raw, domains.M, rows, masks,
        domains.parent_id_map, domains.label_map, domains.parent_ids,
        na_light, grid=grid, radius=geo_r,
    )
    g_color_smooth = smooth_xai_gates(
        g_color_raw, domains.P, rows, masks,
        domains.parent_id_map, domains.label_map, domains.parent_ids,
        na_color, grid=grid, radius=geo_r,
    )

    # Clean serializable records (drop temporary indices)
    clean_records = [
        {k: v for k, v in rec.items() if k not in ("variant_idx", "control_idxs")}
        for rec in branch_records
    ]

    summary = {}
    for br in ("light", "color"):
        sub = [r for r in clean_records if r["branch"] == br]
        active = [r for r in sub if r["status"] == "active"]
        reduced = [r for r in active if r["g"] < 1.0 - 1e-9]
        summary[br] = {
            "total": len(sub),
            "active": len(active),
            "inactive_noop": sum(1 for r in sub if r["status"] == "inactive_noop"),
            "na_locked": sum(1 for r in sub if r["status"] == "na_locked"),
            "na_too_small": sum(1 for r in sub if r["na_reason"] == "too_small"),
            "na_insufficient_controls": sum(1 for r in sub if r["na_reason"] == "insufficient_controls"),
            "evidence_reduced": len(reduced),
            "mean_active_g": float(np.mean([r["g"] for r in active])) if active else None,
        }

    return {
        "D_F": D_F,
        "streetclip_eval_count": int(cosines.shape[0]),
        "g_light_raw": g_light_raw,
        "g_light_smooth": g_light_smooth,
        "g_color_raw": g_color_raw,
        "g_color_smooth": g_color_smooth,
        "na_light": na_light,
        "na_color": na_color,
        "records": clean_records,
        "branch_summary": summary,
    }


def compute_uniform_gates(
    g_light_final: np.ndarray,
    g_color_final: np.ndarray,
    domains: Round6Domains,
    l_field: np.ndarray,
    c_vec: np.ndarray,
    na_light: np.ndarray,
    na_color: np.ndarray,
) -> dict[str, Any]:
    """Section 7: Compute budget-matched constant scalar gates for R6.4-Uniform."""
    M_elig = domains.M & (~na_light)
    P_elig = domains.P & (~na_color)

    w_l = np.where(M_elig, np.abs(domains.w_M * l_field), np.float32(0.0)).astype(np.float64)
    denom_l = float(w_l.sum())
    if denom_l <= 1e-12:
        g_uni_l = 0.0
        g_uni_l_map = np.zeros_like(g_light_final)
        light_noop = True
    else:
        g_uni_l = float((w_l * g_light_final.astype(np.float64)).sum() / denom_l)
        g_uni_l_map = np.where(M_elig, np.float32(g_uni_l), np.float32(0.0)).astype(np.float32)
        light_noop = False

    c_norm = float(np.linalg.norm(np.asarray(c_vec, dtype=np.float64)))
    w_c = np.where(P_elig, domains.w_P * c_norm, np.float32(0.0)).astype(np.float64)
    denom_c = float(w_c.sum())
    if denom_c <= 1e-12:
        g_uni_c = 0.0
        g_uni_c_map = np.zeros_like(g_color_final)
        color_noop = True
    else:
        g_uni_c = float((w_c * g_color_final.astype(np.float64)).sum() / denom_c)
        g_uni_c_map = np.where(P_elig, np.float32(g_uni_c), np.float32(0.0)).astype(np.float32)
        color_noop = False

    return {
        "g_uniform_light": g_uni_l,
        "g_uniform_color": g_uni_c,
        "g_light_map": g_uni_l_map,
        "g_color_map": g_uni_c_map,
        "light_noop": light_noop,
        "color_noop": color_noop,
        "light_weight_sum": denom_l,
        "color_weight_sum": denom_c,
    }


def _laplacian_energy(gray: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.count_nonzero(mask)) < 16:
        return None
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    lap = (
        p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        - np.float32(4.0) * p[1:-1, 1:-1]
    )
    return float(np.mean(np.abs(lap[mask])))


def _highpass_corr(a_gray: np.ndarray, b_gray: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.count_nonzero(mask)) < 32:
        return None
    hp_a = a_gray.astype(np.float32) - gaussian_filter(a_gray.astype(np.float32), sigma=3.0)
    hp_b = b_gray.astype(np.float32) - gaussian_filter(b_gray.astype(np.float32), sigma=3.0)
    va = hp_a[mask]
    vb = hp_b[mask]
    sa = float(va.std())
    sb = float(vb.std())
    if sa < 1e-7 or sb < 1e-7:
        return None
    return float(np.corrcoef(va, vb)[0, 1])


def compute_round6_diagnostics(
    X_bytes: np.ndarray,
    T_bytes: np.ndarray,
    F_bytes: np.ndarray,
    out_bytes: np.ndarray,
    A_lin: np.ndarray | None,
    domains: Round6Domains,
    valid_d_mask: np.ndarray | None,
    sky_info: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute non-GPU photometric, shading, color, texture, and class diagnostics."""
    eps = np.float32(cfg["color_math"]["eps"])
    F_lin = linear(F_bytes / np.float32(255.0))
    O_lin = linear(out_bytes / np.float32(255.0))
    Y_F = luminance(F_lin)
    Y_O = luminance(O_lin)

    M = domains.M
    M_L = M & domains.L
    P = domains.P

    def _region_stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.count_nonzero(mask))
        if n == 0:
            return {"pixels": 0, "rgb_mae": None, "log_y_shift_mean": None, "log_y_shift_abs_mean": None,
                    "chroma_shift_l2_mean": None, "lap_ratio": None, "highpass_corr": None}
        diff_rgb = np.abs(out_bytes[mask].astype(np.float32) - F_bytes[mask].astype(np.float32))
        dlogy = np.log(Y_O[mask] + eps) - np.log(Y_F[mask] + eps)
        qf = np.log(F_lin[mask] + eps) - np.log(Y_F[mask] + eps)[..., None]
        qo = np.log(O_lin[mask] + eps) - np.log(Y_O[mask] + eps)[..., None]
        chroma_l2 = np.linalg.norm(qo - qf, axis=-1)
        lap_f = _laplacian_energy(Y_F, mask)
        lap_o = _laplacian_energy(Y_O, mask)
        lap_ratio = (lap_o / lap_f) if (lap_f is not None and lap_f > 1e-8 and lap_o is not None) else None
        hp_corr = _highpass_corr(Y_F, Y_O, mask)
        return {
            "pixels": n,
            "rgb_mae": float(diff_rgb.mean()),
            "log_y_shift_mean": float(dlogy.mean()),
            "log_y_shift_abs_mean": float(np.abs(dlogy).mean()),
            "chroma_shift_l2_mean": float(chroma_l2.mean()),
            "lap_ratio": lap_ratio,
            "highpass_corr": hp_corr,
        }

    # Sky-foreground chromaticity consistency (distance between median q(M) and median q(S'))
    sky_fg_chroma_dist = None
    sky_fg_chroma_dist_F = None
    if not sky_info["sky_unavailable"] and M.any():
        struct = _disk_structure(int(cfg["r61_sky"]["erosion_radius_px"]))
        s_valid = binary_erosion(domains.S, structure=struct, border_value=int(cfg["r61_sky"].get("erosion_border_value", 0)))
        s_valid &= (Y_O >= 0.02) & (O_lin.max(axis=-1) < 0.99)
        if s_valid.any():
            q_sky = np.median(np.log(O_lin[s_valid] + eps) - np.log(Y_O[s_valid] + eps)[..., None], axis=0)
            q_fg_o = np.median(np.log(O_lin[M] + eps) - np.log(Y_O[M] + eps)[..., None], axis=0)
            q_fg_f = np.median(np.log(F_lin[M] + eps) - np.log(Y_F[M] + eps)[..., None], axis=0)
            sky_fg_chroma_dist = float(np.linalg.norm(q_fg_o - q_sky))
            sky_fg_chroma_dist_F = float(np.linalg.norm(q_fg_f - q_sky))

    # Internal albedo-derived shading contrast diagnostic (explicitly internal!)
    shading_diag: dict[str, Any] = {
        "internal_albedo_shading_std_F": None,
        "internal_albedo_shading_std_out": None,
        "internal_albedo_shading_iqr_F": None,
        "internal_albedo_shading_iqr_out": None,
        "internal_albedo_local_contrast_F": None,
        "internal_albedo_local_contrast_out": None,
    }
    if A_lin is not None and valid_d_mask is not None and int(np.count_nonzero(valid_d_mask)) >= 32:
        Y_A = luminance(A_lin)
        s_F = np.log(Y_F + eps) - np.log(Y_A + eps)
        s_O = np.log(Y_O + eps) - np.log(Y_A + eps)
        sf_vals = s_F[valid_d_mask]
        so_vals = s_O[valid_d_mask]
        shading_diag["internal_albedo_shading_std_F"] = float(sf_vals.std())
        shading_diag["internal_albedo_shading_std_out"] = float(so_vals.std())
        shading_diag["internal_albedo_shading_iqr_F"] = float(np.quantile(sf_vals, 0.75) - np.quantile(sf_vals, 0.25))
        shading_diag["internal_albedo_shading_iqr_out"] = float(np.quantile(so_vals, 0.75) - np.quantile(so_vals, 0.25))
        # High-vs-local contrast (same scale as R6.2)
        sigma_local = float(cfg["r62_albedo"]["sigma_local_factor"]) * float(min(M.shape))
        mf = valid_d_mask.astype(np.float32)
        wl = gaussian_filter(mf, sigma=sigma_local, mode="constant", cval=0.0) + np.float32(1e-6)
        sf_loc = gaussian_filter(mf * s_F, sigma=sigma_local, mode="constant", cval=0.0) / wl
        so_loc = gaussian_filter(mf * s_O, sigma=sigma_local, mode="constant", cval=0.0) / wl
        shading_diag["internal_albedo_local_contrast_F"] = float(np.mean(np.abs((s_F - sf_loc)[valid_d_mask])))
        shading_diag["internal_albedo_local_contrast_out"] = float(np.mean(np.abs((s_O - so_loc)[valid_d_mask])))

    by_class = {}
    for lidx, lbl in enumerate(domains.semantic_labels):
        cm = M & (domains.label_map == lidx)
        by_class[lbl] = _region_stats(cm)

    return {
        "M": _region_stats(M),
        "L": _region_stats(M_L),
        "P": _region_stats(P),
        "sky_fg_chroma_dist_F": sky_fg_chroma_dist_F,
        "sky_fg_chroma_dist_out": sky_fg_chroma_dist,
        "shading": shading_diag,
        "by_class": by_class,
    }
