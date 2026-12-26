"""Experimental Phase 5 Round 11.0 — Soft Keep Feasibility & Counterfactual Photometric Evidence Audit.

Strictly isolated experimental module (ZERO modifications to core pipeline, R4.2 baseline,
Hard Keep permissions, or official synthetic pools). Uses pure NumPy / SciPy / PIL only.

Implements:
  - Experiment E1: Exact hierarchical decomposition of K (K_hard, K_semantic, K_xai, K_candidate)
    plus raw cause pairwise overlap matrix and multi-region ambiguity audit.
  - Experiment E2: Linear-RGB exposure counterfactuals (d in {-1.0, -0.5, 0.0, +0.5, +1.0} EV),
    shifted-control calibration (tau_photo, u_photo, u_photo_abs), reliability flags,
    4-quadrant sensitivity classification, and bit-exact P3 active-crop mask helper.
  - Experiment E3: PIE-Net Cross Color Ratios (CCR) in log linear-RGB, companion cues
    (log-luminance gradient, Depth Anything V2 gradient, semantic boundaries, high-frequency texture),
    reliability flags (dark, near-clip, achromatic, high-noise), and pre-declared quantile sensitivity.
  - Experiment E4: Conservative paired lit/shade physical relighting diagnostic
    (X = A * [E_amb + V * E_sun], rho in {1.0, 0.5, 0.0}), exact R4.2 Light-only comparison on the
    same diagnostic domain, uniform matched-budget control, structural/photometric metrics,
    and StreetCLIP-independent Harris + ZNCC local feature correspondence.
  - Source-level statistical inference: 10,000-resample fixed-seed bootstrap CIs, exact sign-flip
    permutation tests, Holm-Bonferroni correction, and leave-one-source-out sensitivity.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label, maximum_filter, sobel, uniform_filter

from geocera.evidence.regions import EDITABLE
from geocera.experimental.round10_2 import (
    kendall_tau_b,
    p3_multicrop_boxes,
    spearman_corr,
)
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.composite import feather
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from geocera.models.segmentation import box_mask

R11_0_ALGORITHM_VERSION = "round11-0-v1"
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

K_SEMANTIC_LABELS = frozenset({"mountain", "soil"})
PERSON_VEHICLE_LABELS = frozenset({"pedestrian", "car", "bus", "truck", "motorcycle"})
SOFT_KEEP_CANDIDATE_CLASSES = frozenset({
    "building", "house", "storefront",
    "road", "sidewalk", "tree", "vegetation",
})
SKY_CLASSES = frozenset({"sky", "cloud"})

E1_CAUSE_ORDER = (
    "K_hard_ui",
    "K_hard_t1",
    "K_hard_person_vehicle",
    "K_hard_unknown_empty",
    "K_hard_missing_evidence",
    "K_semantic",
    "K_xai_candidate",
    "K_xai_sky",
    "K_hard_unsegmented",
)


def load_round11_0_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def linear_luminance(rgb_lin: np.ndarray) -> np.ndarray:
    return (
        rgb_lin[..., 0] * LUMA_WEIGHTS[0]
        + rgb_lin[..., 1] * LUMA_WEIGHTS[1]
        + rgb_lin[..., 2] * LUMA_WEIGHTS[2]
    ).astype(np.float32)


def geo_feather_radius(shape: tuple[int, int], seg_cfg: dict[str, Any] | None = None) -> int:
    if seg_cfg is not None:
        return max(int(seg_cfg["t1_radius_min"]), round(float(seg_cfg["t1_radius_factor"]) * min(shape)))
    return max(2, round(0.004 * min(shape)))


# ---------------------------------------------------------------------------
# Experiment E1 — Exact Hierarchical Geographic Permission Audit
# ---------------------------------------------------------------------------


def decompose_keep_masks(
    caps: np.ndarray,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    condition: str,
    method: str = "B3",
) -> dict[str, Any]:
    """Decompose K = (caps == KEEP) into disjoint hierarchical causes reconstructing K bit-exact.

    Also computes raw (pre-priority) cause masks, pairwise cause overlaps, multi-region Stage 2
    ownership ambiguity inside K_xai_candidate, and per-class / per-parent breakdowns.
    """
    h, w = caps.shape
    k_mask = (caps == KEEP)
    l_mask = (caps == LIGHT)
    r_mask = (caps == INPAINT)
    ui = np.asarray(ui_mask, dtype=bool)
    prot_seg = np.asarray(protected_seg, dtype=bool)

    # 1. Build independent raw cause masks from Stage 1 + UI + Stage 2
    c_ui = ui.copy()
    c_t1 = prot_seg.copy()
    c_person_vehicle = np.zeros((h, w), dtype=bool)
    c_unknown_empty = np.zeros((h, w), dtype=bool)
    c_semantic = np.zeros((h, w), dtype=bool)
    c_s1_editable_raw = np.zeros((h, w), dtype=bool)

    unknown_sublabel_masks: dict[str, np.ndarray] = {}
    semantic_sublabel_masks: dict[str, np.ndarray] = {}

    for i, row in enumerate(s1_rows):
        tier = row.get("tier", "")
        if tier == "scene":
            continue
        label_name = str(row.get("semantic_label", ""))
        m = np.asarray(s1_masks[i], dtype=bool)
        eff = m if m.any() else box_mask(row["box_xyxy"], (h, w))

        if tier == "T1":
            c_t1 |= eff
        elif label_name in PERSON_VEHICLE_LABELS:
            c_person_vehicle |= eff
        elif label_name in K_SEMANTIC_LABELS:
            c_semantic |= eff
            if label_name not in semantic_sublabel_masks:
                semantic_sublabel_masks[label_name] = np.zeros((h, w), dtype=bool)
            semantic_sublabel_masks[label_name] |= eff
        elif label_name in EDITABLE:
            if not m.any():
                # Matches scoring_regions(): non-T1 empty mask falls back to box_mask in blocked
                c_unknown_empty |= eff
                key = f"empty_box:{label_name}"
                unknown_sublabel_masks.setdefault(key, np.zeros((h, w), dtype=bool))
                unknown_sublabel_masks[key] |= eff
            else:
                c_s1_editable_raw |= m
        else:
            # unknown:* or any label outside EDITABLE/semantic/person_vehicle
            c_unknown_empty |= eff
            unknown_sublabel_masks.setdefault(label_name, np.zeros((h, w), dtype=bool))
            unknown_sublabel_masks[label_name] |= eff

    # Stage 2 XAI Keep causes
    c_xai_missing = np.zeros((h, w), dtype=bool)
    c_xai_candidate = np.zeros((h, w), dtype=bool)
    c_xai_sky = np.zeros((h, w), dtype=bool)
    s2_keep_count = np.zeros((h, w), dtype=np.int32)
    s2_nonkeep_count = np.zeros((h, w), dtype=np.int32)
    s2_total_count = np.zeros((h, w), dtype=np.int32)

    s2_candidate_by_class: dict[str, np.ndarray] = {c: np.zeros((h, w), dtype=bool) for c in sorted(SOFT_KEEP_CANDIDATE_CLASSES)}
    s2_sky_by_class: dict[str, np.ndarray] = {c: np.zeros((h, w), dtype=bool) for c in sorted(SKY_CLASSES)}
    s2_all_by_class: dict[str, np.ndarray] = {}

    for i, row in enumerate(s2_rows):
        m = np.asarray(s2_masks[i], dtype=bool)
        if not m.any():
            continue
        label_name = str(row["semantic_label"])
        perm = row["permissions"][condition][method]
        s2_total_count += m.astype(np.int32)
        s2_all_by_class.setdefault(label_name, np.zeros((h, w), dtype=bool))
        s2_all_by_class[label_name] |= m

        if perm == "keep":
            s2_keep_count += m.astype(np.int32)
            ev = row.get(method, {})
            u_val = ev.get("u")
            is_valid_u = (isinstance(u_val, (int, float)) and math.isfinite(float(u_val)))
            if not is_valid_u:
                c_xai_missing |= m
            elif label_name in SOFT_KEEP_CANDIDATE_CLASSES:
                c_xai_candidate |= m
                s2_candidate_by_class[label_name] |= m
            elif label_name in SKY_CLASSES:
                c_xai_sky |= m
                s2_sky_by_class[label_name] |= m
            else:
                c_xai_missing |= m
        else:
            s2_nonkeep_count += m.astype(np.int32)

    # 2. Strictest-first disjoint decomposition of K
    disjoint: dict[str, np.ndarray] = {}
    assigned = np.zeros((h, w), dtype=bool)
    raw_by_cause = {
        "K_hard_ui": c_ui,
        "K_hard_t1": c_t1,
        "K_hard_person_vehicle": c_person_vehicle,
        "K_hard_unknown_empty": c_unknown_empty,
        "K_hard_missing_evidence": c_xai_missing,
        "K_semantic": c_semantic,
        "K_xai_candidate": c_xai_candidate,
        "K_xai_sky": c_xai_sky,
    }
    for cname in E1_CAUSE_ORDER[:-1]:
        part = k_mask & (~assigned) & raw_by_cause[cname]
        disjoint[cname] = part
        assigned |= part
    disjoint["K_hard_unsegmented"] = k_mask & (~assigned)
    assigned |= disjoint["K_hard_unsegmented"]

    # Exact partition verification
    k_hard = (
        disjoint["K_hard_ui"]
        | disjoint["K_hard_t1"]
        | disjoint["K_hard_person_vehicle"]
        | disjoint["K_hard_unknown_empty"]
        | disjoint["K_hard_missing_evidence"]
        | disjoint["K_hard_unsegmented"]
    )
    k_semantic = disjoint["K_semantic"]
    k_xai = disjoint["K_xai_candidate"] | disjoint["K_xai_sky"]
    k_candidate = disjoint["K_xai_candidate"]

    reconstructed = k_hard | k_semantic | k_xai
    reconstructs_exact = bool(np.array_equal(reconstructed, k_mask))
    sum_disjoint = sum(int(disjoint[c].sum()) for c in E1_CAUSE_ORDER)
    pairwise_zero = (sum_disjoint == int(k_mask.sum())) and reconstructs_exact

    # Multi-region overlap ambiguity inside K_xai_candidate
    k_cand_multi_overlap = k_candidate & (s2_total_count > 1)
    k_cand_keep_vs_nonkeep_overlap = k_candidate & (s2_nonkeep_count > 0)
    k_cand_unambiguous = k_candidate & (~k_cand_multi_overlap)

    # Pairwise raw cause overlaps (within K)
    raw_overlap_keys = [
        ("c_ui", c_ui),
        ("c_t1", c_t1),
        ("c_person_vehicle", c_person_vehicle),
        ("c_unknown_empty", c_unknown_empty),
        ("c_semantic", c_semantic),
        ("c_s1_editable_raw", c_s1_editable_raw),
        ("c_xai_candidate", c_xai_candidate),
        ("c_xai_sky", c_xai_sky),
    ]
    raw_overlaps: dict[str, int] = {}
    for idx_a in range(len(raw_overlap_keys)):
        na, ma = raw_overlap_keys[idx_a]
        for idx_b in range(idx_a + 1, len(raw_overlap_keys)):
            nb, mb = raw_overlap_keys[idx_b]
            raw_overlaps[f"{na}__AND__{nb}"] = int(np.count_nonzero(ma & mb))

    # Sublabel breakdowns (disjoint inside K_hard_unknown_empty and K_semantic)
    unknown_sublabel_px = {
        k: int(np.count_nonzero(disjoint["K_hard_unknown_empty"] & m))
        for k, m in sorted(unknown_sublabel_masks.items())
    }
    semantic_sublabel_px = {
        k: int(np.count_nonzero(disjoint["K_semantic"] & m))
        for k, m in sorted(semantic_sublabel_masks.items())
    }
    candidate_class_px = {
        c: int(np.count_nonzero(k_candidate & m))
        for c, m in sorted(s2_candidate_by_class.items())
    }
    sky_xai_class_px = {
        c: int(np.count_nonzero(disjoint["K_xai_sky"] & m))
        for c, m in sorted(s2_sky_by_class.items())
    }

    # Per-parent region summary for all Stage 2 parent regions
    parent_groups: dict[str, list[int]] = {}
    for i, row in enumerate(s2_rows):
        parent_groups.setdefault(str(row["parent_region_id"]), []).append(i)
    parent_rows: list[dict[str, Any]] = []
    for pid, idxs in sorted(parent_groups.items()):
        p_label = str(s2_rows[idxs[0]]["semantic_label"])
        p_union = np.zeros((h, w), dtype=bool)
        p_keep_u = np.zeros((h, w), dtype=bool)
        p_light_u = np.zeros((h, w), dtype=bool)
        p_inpaint_u = np.zeros((h, w), dtype=bool)
        u_vals = []
        for idx in idxs:
            m = np.asarray(s2_masks[idx], dtype=bool)
            p_union |= m
            perm = s2_rows[idx]["permissions"][condition][method]
            if perm == "keep":
                p_keep_u |= m
            elif perm == "light_only":
                p_light_u |= m
            elif perm == "inpaint":
                p_inpaint_u |= m
            uv = s2_rows[idx].get(method, {}).get("u")
            if uv is not None and math.isfinite(float(uv)):
                u_vals.append(float(uv))
        parent_rows.append({
            "parent_region_id": pid,
            "semantic_label": p_label,
            "n_tiles": len(idxs),
            "union_px": int(p_union.sum()),
            "k_xai_px": int(np.count_nonzero(p_union & k_xai)),
            "k_candidate_px": int(np.count_nonzero(p_union & k_candidate)),
            "k_candidate_unambiguous_px": int(np.count_nonzero(p_union & k_cand_unambiguous)),
            "light_px": int(np.count_nonzero(p_union & l_mask)),
            "inpaint_px": int(np.count_nonzero(p_union & r_mask)),
            "max_u_blur": max(u_vals) if u_vals else float("nan"),
            "min_u_blur": min(u_vals) if u_vals else float("nan"),
        })

    # Compact category code map for visualization (0=R, 1=L, 2=K_hard, 3=K_semantic, 4=K_xai_sky, 5=K_xai_candidate)
    code_map = np.zeros((h, w), dtype=np.uint8)
    code_map[l_mask] = 1
    code_map[k_hard] = 2
    code_map[k_semantic] = 3
    code_map[disjoint["K_xai_sky"]] = 4
    code_map[k_candidate] = 5

    total_px = h * w
    non_ui_px = int(np.count_nonzero(~ui))
    k_px = int(k_mask.sum())
    l_px = int(l_mask.sum())
    r_px = int(r_mask.sum())

    return {
        "total_px": total_px,
        "non_ui_px": non_ui_px,
        "k_px": k_px,
        "l_px": l_px,
        "r_px": r_px,
        "disjoint_masks": disjoint,
        "k_hard": k_hard,
        "k_semantic": k_semantic,
        "k_xai": k_xai,
        "k_candidate": k_candidate,
        "k_candidate_unambiguous": k_cand_unambiguous,
        "k_candidate_multi_overlap": k_cand_multi_overlap,
        "k_candidate_keep_vs_nonkeep_overlap": k_cand_keep_vs_nonkeep_overlap,
        "code_map": code_map,
        "reconstructs_k_bit_exact": pairwise_zero,
        "cause_pixels": {c: int(disjoint[c].sum()) for c in E1_CAUSE_ORDER},
        "k_hard_px": int(k_hard.sum()),
        "k_semantic_px": int(k_semantic.sum()),
        "k_xai_px": int(k_xai.sum()),
        "k_candidate_px": int(k_candidate.sum()),
        "k_candidate_unambiguous_px": int(k_cand_unambiguous.sum()),
        "k_candidate_multi_overlap_px": int(k_cand_multi_overlap.sum()),
        "k_candidate_keep_vs_nonkeep_px": int(k_cand_keep_vs_nonkeep_overlap.sum()),
        "raw_overlaps": raw_overlaps,
        "unknown_sublabel_px": unknown_sublabel_px,
        "semantic_sublabel_px": semantic_sublabel_px,
        "candidate_class_px": candidate_class_px,
        "sky_xai_class_px": sky_xai_class_px,
        "parent_rows": parent_rows,
    }


# ---------------------------------------------------------------------------
# Experiment E2 — Counterfactual Photometric Exposure Intervention & Scoring
# ---------------------------------------------------------------------------


def apply_exposure_intervention(
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    ev_delta: float,
    feather_radius: int,
    *,
    forbidden_mask: np.ndarray | None = None,
    eps: float = 1e-6,
    rgb_lin_full: np.ndarray | None = None,
    precomputed_bbox_weight: tuple[tuple[int, int, int, int], np.ndarray] | None = None,
    skip_invariant_check: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply linear-RGB exposure intervention X_photo = X * 2^(d * f_mask) strictly inside `mask`.

    Guarantees:
      - d == 0.0 -> bit-exact identity copy of `rgb_u8`.
      - Strictly 0 pixel error outside `mask` and on `forbidden_mask` (UI / T1).
      - Inward geographic feathering strictly inside `mask` (never bleeds outward).
    """
    m = np.asarray(mask, dtype=bool)
    if forbidden_mask is not None and not skip_invariant_check:
        forb = np.asarray(forbidden_mask, dtype=bool)
        if np.any(m & forb):
            raise ValueError("Exposure intervention mask overlaps forbidden UI/T1 pixels")
    else:
        forb = None if skip_invariant_check else np.zeros(m.shape, dtype=bool)

    if precomputed_bbox_weight is not None:
        (y0, y1, x0, x1), w_sub = precomputed_bbox_weight
        m_sub = m[y0:y1, x0:x1]
        n_mask = int(m_sub.sum())
    else:
        n_mask = int(m.sum())

    if n_mask == 0 or abs(float(ev_delta)) == 0.0:
        out = rgb_u8.copy()
        return out, {
            "mask_px": n_mask,
            "ev_target": float(ev_delta),
            "gain_target": float(2.0 ** float(ev_delta)),
            "pre_clip_frac": 0.0,
            "saturation_high_frac": 0.0,
            "saturation_low_frac": 0.0,
            "realized_ev_mean": 0.0,
            "realized_abs_ev_mean": 0.0,
            "changed_px": 0,
            "changed_frac_of_mask": 0.0,
            "outside_error": 0,
            "forbidden_error": 0,
        }

    if precomputed_bbox_weight is None:
        ys, xs = np.nonzero(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        m_sub = m[y0:y1, x0:x1]
        if feather_radius > 0:
            w_sub = feather(m_sub, feather_radius)[..., 0]
        else:
            w_sub = m_sub.astype(np.float32)

    src_sub = rgb_u8[y0:y1, x0:x1]
    lin_sub = rgb_lin_full[y0:y1, x0:x1] if rgb_lin_full is not None else linear(src_sub / np.float32(255.0))
    gain_sub = np.power(np.float32(2.0), np.float32(ev_delta) * w_sub, dtype=np.float32)
    scaled = lin_sub * gain_sub[..., None]

    pre_clip = (scaled.max(axis=-1) > 1.0) & m_sub
    out_sub = rgb_bytes(scaled)
    out_sub = np.where(m_sub[..., None], out_sub, src_sub)

    out = rgb_u8.copy()
    out[y0:y1, x0:x1] = out_sub

    # Diagnostics strictly over m_sub
    lin_after = linear(out_sub / np.float32(255.0))
    y_before = linear_luminance(lin_sub)[m_sub]
    y_after = linear_luminance(lin_after)[m_sub]
    ev_px = np.log2((y_after + eps) / (y_before + eps))

    sat_high = (out_sub.max(axis=-1) == 255) & m_sub
    sat_low = (out_sub.max(axis=-1) == 0) & m_sub
    changed = np.any(out_sub != src_sub, axis=-1) & m_sub

    if skip_invariant_check:
        outside_err = 0
        forb_err = 0
    else:
        outside_err = int(np.abs(out[~m].astype(np.int16) - rgb_u8[~m]).max(initial=0))
        forb_err = int(np.abs(out[forb].astype(np.int16) - rgb_u8[forb]).max(initial=0)) if (forb is not None and forb.any()) else 0

    return out, {
        "mask_px": n_mask,
        "ev_target": float(ev_delta),
        "gain_target": float(2.0 ** float(ev_delta)),
        "pre_clip_frac": float(pre_clip.sum()) / float(n_mask),
        "saturation_high_frac": float(sat_high.sum()) / float(n_mask),
        "saturation_low_frac": float(sat_low.sum()) / float(n_mask),
        "realized_ev_mean": float(ev_px.mean()),
        "realized_abs_ev_mean": float(np.abs(ev_px).mean()),
        "changed_px": int(changed.sum()),
        "changed_frac_of_mask": float(changed.sum()) / float(n_mask),
        "outside_error": outside_err,
        "forbidden_error": forb_err,
    }


def compute_photometric_evidence(
    delta_target: float,
    control_deltas: list[float] | np.ndarray,
    *,
    too_small: bool,
    controls_min: int = 4,
    quantile: float = 0.90,
    floor: float = 1e-4,
) -> dict[str, Any]:
    """Compute Stage-2-compatible photometric evidence u_photo and two-sided u_photo_abs."""
    ctrls = np.asarray(control_deltas, dtype=np.float64)
    n_ctrl = int(ctrls.size)
    na_reason = None
    if too_small:
        na_reason = "too_small"
    elif n_ctrl < controls_min:
        na_reason = "insufficient_controls"

    if na_reason is not None:
        return {
            "delta_signed": float(delta_target),
            "delta_abs": abs(float(delta_target)),
            "n_controls": n_ctrl,
            "q90_abs_control": float("nan"),
            "tau_photo": float("nan"),
            "floor_bound": False,
            "u_photo": float("nan"),
            "u_photo_abs": float("nan"),
            "na_reason": na_reason,
        }

    q90_abs = float(np.quantile(np.abs(ctrls), quantile, method="linear"))
    tau = max(float(floor), q90_abs)
    floor_bound = bool(q90_abs < float(floor))
    u_pos = max(0.0, float(delta_target)) / tau
    u_abs = abs(float(delta_target)) / tau
    return {
        "delta_signed": float(delta_target),
        "delta_abs": abs(float(delta_target)),
        "n_controls": n_ctrl,
        "q90_abs_control": q90_abs,
        "tau_photo": tau,
        "floor_bound": floor_bound,
        "u_photo": u_pos,
        "u_photo_abs": u_abs,
        "na_reason": None,
    }


def classify_quadrant(
    u_blur: float | None,
    u_photo: float | None,
    *,
    blur_boundary: float = 1.0,
    photo_boundary: float = 1.0,
) -> str:
    if (
        u_blur is None
        or u_photo is None
        or not math.isfinite(float(u_blur))
        or not math.isfinite(float(u_photo))
    ):
        return "NA"
    hb = float(u_blur) > float(blur_boundary)
    hp = float(u_photo) > float(photo_boundary)
    if hb and hp:
        return "high_blur_high_photo"
    if hb and not hp:
        return "high_blur_low_photo"
    if not hb and hp:
        return "low_blur_high_photo"
    return "low_blur_low_photo"


def active_p3_crops_for_mask(mask: np.ndarray) -> list[int]:
    """Return exact indices of P3 aspect-preserving square crops intersecting `mask`.

    Crops not intersecting `mask` are bit-exact identical to the base image, allowing
    exact zero-approximation reuse of base crop embeddings.
    """
    h, w = mask.shape
    boxes = p3_multicrop_boxes(h, w)
    active: list[int] = []
    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        if mask[y0:y1, x0:x1].any():
            active.append(idx)
    return active


# ---------------------------------------------------------------------------
# Experiment E3 — PIE-Net Photometric Invariant Edge (CCR) & Companion Cues
# ---------------------------------------------------------------------------


def _finite_diff_2d(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward finite differences matching neighbor pairs (p, p_right) and (p, p_down)."""
    dx = np.zeros_like(field, dtype=np.float32)
    dy = np.zeros_like(field, dtype=np.float32)
    dx[:, :-1] = field[:, 1:] - field[:, :-1]
    dy[:-1, :] = field[1:, :] - field[:-1, :]
    return dx, dy


def compute_ccr_edge_map(rgb_lin: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """PIE-Net (Das et al., CVPR 2022) Cross Color Ratios in log-domain linear RGB.

    For horizontal & vertical neighbor pairs (p, q):
      D_RG = log(R_p + eps) - log(G_p + eps) - log(R_q + eps) + log(G_q + eps)
    Combined via exact 2D gradient norm so a 1-axis step equals sqrt(D_RG^2 + D_RB^2 + D_GB^2).
    """
    r = np.log(np.maximum(rgb_lin[..., 0], 0.0) + np.float32(eps)).astype(np.float32)
    g = np.log(np.maximum(rgb_lin[..., 1], 0.0) + np.float32(eps)).astype(np.float32)
    b = np.log(np.maximum(rgb_lin[..., 2], 0.0) + np.float32(eps)).astype(np.float32)

    rg = r - g
    rb = r - b
    gb = g - b

    drg_x, drg_y = _finite_diff_2d(rg)
    drb_x, drb_y = _finite_diff_2d(rb)
    dgb_x, dgb_y = _finite_diff_2d(gb)

    sq = (
        drg_x * drg_x + drg_y * drg_y
        + drb_x * drb_x + drb_y * drb_y
        + dgb_x * dgb_x + dgb_y * dgb_y
    )
    return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)


def compute_semantic_boundary_mask(
    shape: tuple[int, int],
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    dilate_px: int = 2,
) -> np.ndarray:
    """Binary mask marking pixels adjacent to any Stage 1 semantic/instance object boundary."""
    h, w = shape
    b_mask = np.zeros((h, w), dtype=bool)
    for i, row in enumerate(s1_rows):
        if row.get("tier") == "scene":
            continue
        m = np.asarray(s1_masks[i], dtype=bool)
        if not m.any():
            continue
        edge = np.zeros((h, w), dtype=bool)
        edge[:, :-1] |= (m[:, :-1] != m[:, 1:])
        edge[:, 1:] |= (m[:, :-1] != m[:, 1:])
        edge[:-1, :] |= (m[:-1, :] != m[1:, :])
        edge[1:, :] |= (m[:-1, :] != m[1:, :])
        b_mask |= edge
    if dilate_px > 0 and b_mask.any():
        y, x = np.ogrid[-dilate_px:dilate_px + 1, -dilate_px:dilate_px + 1]
        b_mask = binary_dilation(b_mask, structure=(x * x + y * y <= dilate_px * dilate_px))
    return b_mask


def compute_ccr_and_edge_cues(
    rgb_u8: np.ndarray,
    depth_norm: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    ui_mask: np.ndarray,
    e3_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute E3 PIE-Net CCR, log-luminance gradient, depth gradient, semantic boundary,
    local high-frequency texture, caveat flags, and quantile-sensitivity edge proxies.
    """
    eps = float(e3_cfg["eps"])
    rgb_lin = linear(rgb_u8 / np.float32(255.0))
    y_lin = linear_luminance(rgb_lin)
    log_y = np.log(np.maximum(y_lin, 0.0) + np.float32(eps)).astype(np.float32)

    e_ccr = compute_ccr_edge_map(rgb_lin, eps=eps)
    dl_x, dl_y = _finite_diff_2d(log_y)
    g_luma = np.sqrt(dl_x * dl_x + dl_y * dl_y).astype(np.float32)

    dd_x, dd_y = _finite_diff_2d(depth_norm.astype(np.float32))
    g_depth = np.sqrt(dd_x * dd_x + dd_y * dd_y).astype(np.float32)

    b_sem = compute_semantic_boundary_mask(rgb_u8.shape[:2], s1_rows, s1_masks, int(e3_cfg["sem_boundary_dilate_px"]))

    # Local high-frequency texture energy: local std of high-pass log luminance
    hp = log_y - gaussian_filter(log_y, sigma=float(e3_cfg["hf_sigma"]), mode="reflect")
    win = int(e3_cfg["hf_window"])
    mean_hp = uniform_filter(hp, size=win, mode="reflect")
    mean_hp2 = uniform_filter(hp * hp, size=win, mode="reflect")
    t_hf = np.sqrt(np.maximum(mean_hp2 - mean_hp * mean_hp, 0.0)).astype(np.float32)

    # Caveat flags
    ui = np.asarray(ui_mask, dtype=bool)
    valid = ~ui
    rgb_max = rgb_lin.max(axis=-1)
    rgb_min = rgb_lin.min(axis=-1)
    sat = (rgb_max - rgb_min) / (rgb_max + np.float32(eps))

    flag_dark = y_lin < float(e3_cfg["dark_y_threshold"])
    flag_near_clip = rgb_max > float(e3_cfg["near_clip_rgb_threshold"])
    flag_achromatic = sat < float(e3_cfg["achromatic_sat_threshold"])
    q_noise = float(np.quantile(t_hf[valid], float(e3_cfg["high_noise_quantile"])))
    flag_high_noise = t_hf > q_noise

    # Pre-declared quantile sensitivity thresholds on valid non-UI pixels
    valid_clean = valid & (~flag_dark) & (~flag_near_clip)
    ref_pool = valid_clean if valid_clean.any() else valid

    q_depth_val = float(np.quantile(g_depth[valid], float(e3_cfg["depth_cont_quantile"])))
    depth_cont = g_depth <= q_depth_val

    q_luma_map = {q: float(np.quantile(g_luma[ref_pool], q)) for q in e3_cfg["luma_quantiles"]}
    q_ccr_map = {q: float(np.quantile(e_ccr[ref_pool], q)) for q in e3_cfg["ccr_quantiles"]}

    p_ql = float(e3_cfg["primary_luma_quantile"])
    p_qc = float(e3_cfg["primary_ccr_quantile"])
    strong_luma = g_luma >= q_luma_map[p_ql]
    weak_ccr = e_ccr <= q_ccr_map[p_qc]

    # Case 1 (shadow-edge proxy): strong luminance edge + weak CCR + continuous depth + same semantic
    shadow_edge_all = strong_luma & weak_ccr & depth_cont & (~b_sem) & valid_clean
    shadow_edge_chromatic = shadow_edge_all & (~flag_achromatic)
    shadow_edge_achromatic = shadow_edge_all & flag_achromatic

    # Case 2 (material/structure edge proxy): strong luminance edge + (strong CCR OR depth edge OR semantic boundary)
    material_edge = strong_luma & ((~weak_ccr) | (~depth_cont) | b_sem) & valid

    # Sensitivity grid across (q_luma, q_ccr)
    sens_grid: list[dict[str, Any]] = []
    n_valid = max(int(valid.sum()), 1)
    for ql in e3_cfg["luma_quantiles"]:
        sl = g_luma >= q_luma_map[ql]
        for qc in e3_cfg["ccr_quantiles"]:
            wc = e_ccr <= q_ccr_map[qc]
            se = sl & wc & depth_cont & (~b_sem) & valid_clean
            se_chr = se & (~flag_achromatic)
            me = sl & ((~wc) | (~depth_cont) | b_sem) & valid
            sens_grid.append({
                "q_luma": float(ql),
                "q_ccr": float(qc),
                "shadow_edge_px": int(se.sum()),
                "shadow_edge_frac": float(se.sum()) / float(n_valid),
                "shadow_edge_chromatic_px": int(se_chr.sum()),
                "shadow_edge_achromatic_frac": float((se & flag_achromatic).sum()) / max(float(se.sum()), 1.0),
                "material_edge_px": int(me.sum()),
                "material_edge_frac": float(me.sum()) / float(n_valid),
            })

    return {
        "rgb_lin": rgb_lin,
        "y_lin": y_lin,
        "log_y": log_y,
        "e_ccr": e_ccr,
        "g_luma": g_luma,
        "g_depth": g_depth,
        "b_sem": b_sem,
        "t_hf": t_hf,
        "flag_dark": flag_dark,
        "flag_near_clip": flag_near_clip,
        "flag_achromatic": flag_achromatic,
        "flag_high_noise": flag_high_noise,
        "shadow_edge_all": shadow_edge_all,
        "shadow_edge_chromatic": shadow_edge_chromatic,
        "shadow_edge_achromatic": shadow_edge_achromatic,
        "material_edge": material_edge,
        "thresholds": {
            "q_luma_primary": q_luma_map[p_ql],
            "q_ccr_primary": q_ccr_map[p_qc],
            "q_depth_cont": q_depth_val,
            "q_high_noise": q_noise,
        },
        "sensitivity_grid": sens_grid,
    }


# ---------------------------------------------------------------------------
# Experiment E4 — Conservative Paired Lit/Shade Physical Relighting Feasibility
# ---------------------------------------------------------------------------


def _otsu_threshold_1d(vals: np.ndarray, n_bins: int = 128) -> float:
    """Exact 1D Otsu threshold maximizing between-class variance."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2 or float(v.max() - v.min()) <= 1e-8:
        return float(np.median(v)) if v.size else 0.0
    hist, edges = np.histogram(v, bins=n_bins)
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    best = int(np.argmax(var_between))
    return float(edges[best + 1])


def detect_paired_lit_shade_surfaces(
    rgb_x: np.ndarray,
    depth_norm: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    e3_cues: dict[str, Any],
    e1_decomp: dict[str, Any],
    e4_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Identify paired lit/shade surfaces satisfying strict physical same-material & geometry criteria.

    Model: X(p) = A(p) * [E_amb(p) + V(p) * E_sun(p)], r = max(0, median(Y_lit)/median(Y_shade) - 1).
    Never treats all dark pixels as shadows; surfaces failing any check receive status='NA'.
    """
    h, w = rgb_x.shape[:2]
    eps = float(e4_cfg["eps"])
    eligible_classes = set(e4_cfg["eligible_classes"])
    hard_block = (
        np.asarray(ui_mask, dtype=bool)
        | np.asarray(protected_seg, dtype=bool)
        | e1_decomp["disjoint_masks"]["K_hard_person_vehicle"]
        | e1_decomp["disjoint_masks"]["K_hard_unknown_empty"]
    )

    rgb_lin = e3_cues["rgb_lin"]
    y_lin = e3_cues["y_lin"]
    t_hf = e3_cues["t_hf"]
    shadow_edges = e3_cues["shadow_edge_all"]
    flag_dark = e3_cues["flag_dark"]
    flag_near_clip = e3_cues["flag_near_clip"]

    # Normalized chromaticity c = RGB / (R+G+B+eps)
    rgb_sum = rgb_lin.sum(axis=-1, keepdims=True) + np.float32(eps)
    chroma = rgb_lin / rgb_sum

    # Surface normal proxy from depth gradient: n ~ (-dz/dx, -dz/dy, 1) normalized
    dz_x = sobel(depth_norm.astype(np.float32), axis=1, mode="nearest") / 8.0
    dz_y = sobel(depth_norm.astype(np.float32), axis=0, mode="nearest") / 8.0
    n_vec = np.stack([-dz_x, -dz_y, np.ones_like(dz_x)], axis=-1)
    n_vec /= np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1e-6)

    log2_y = np.log2(np.maximum(y_lin, 0.0) + np.float32(eps)).astype(np.float32)

    m_e4_total = np.zeros((h, w), dtype=bool)
    shadow_interior_total = np.zeros((h, w), dtype=bool)
    v_map = np.zeros((h, w), dtype=np.float32)
    r_map = np.zeros((h, w), dtype=np.float32)
    surface_records: list[dict[str, Any]] = []

    # Process eligible Stage 1 parent instances deterministically by highest detector score
    cand_indices = [
        i for i, row in enumerate(s1_rows)
        if row.get("tier") in {"T2", "T3"} and row.get("semantic_label") in eligible_classes
    ]
    cand_indices.sort(key=lambda idx: (-float(s1_rows[idx].get("detector_score", 0.0)), str(s1_rows[idx]["region_id"])))

    claimed = np.zeros((h, w), dtype=bool)
    for idx in cand_indices:
        row = s1_rows[idx]
        rid = str(row["region_id"])
        lbl = str(row["semantic_label"])
        raw_m = np.asarray(s1_masks[idx], dtype=bool)
        dom = raw_m & (~hard_block) & (~claimed)
        area = int(dom.sum())
        if area < 2 * int(e4_cfg["min_side_area_px"]):
            surface_records.append({
                "parent_region_id": rid, "semantic_label": lbl, "domain_px": area,
                "status": "NA", "na_reason": "domain_too_small",
                "shadow_edge_px": int((dom & shadow_edges).sum()),
                "lit_px": 0, "shade_px": 0, "r_est": float("nan"),
                "chroma_diff": float("nan"), "tex_ratio": float("nan"),
                "boundary_depth_diff": float("nan"), "normal_cos_sim": float("nan"),
            })
            continue

        se_in = dom & shadow_edges
        se_px = int(se_in.sum())
        if se_px < int(e4_cfg["min_shadow_edge_px"]):
            surface_records.append({
                "parent_region_id": rid, "semantic_label": lbl, "domain_px": area,
                "status": "NA", "na_reason": "insufficient_shadow_edges",
                "shadow_edge_px": se_px,
                "lit_px": 0, "shade_px": 0, "r_est": float("nan"),
                "chroma_diff": float("nan"), "tex_ratio": float("nan"),
                "boundary_depth_diff": float("nan"), "normal_cos_sim": float("nan"),
            })
            continue

        # Normalized Gaussian low-frequency log2 luminance strictly inside `dom`
        sigma = float(e4_cfg["base_log_sigma"])
        w_dom = dom.astype(np.float32)
        den = gaussian_filter(w_dom, sigma=sigma, mode="constant") + 1e-6
        base_log2 = gaussian_filter(log2_y * w_dom, sigma=sigma, mode="constant") / den

        # Anchor Otsu split on clean non-clipped/non-black pixels inside `dom`
        clean_dom = dom & (~flag_dark) & (~flag_near_clip)
        if int(clean_dom.sum()) < 2 * int(e4_cfg["min_side_area_px"]):
            clean_dom = dom
        thresh = _otsu_threshold_1d(base_log2[clean_dom])

        lit_m = dom & (base_log2 >= thresh)
        shade_m = dom & (base_log2 < thresh)
        lit_px, shade_px = int(lit_m.sum()), int(shade_m.sum())

        if lit_px < int(e4_cfg["min_side_area_px"]) or shade_px < int(e4_cfg["min_side_area_px"]):
            surface_records.append({
                "parent_region_id": rid, "semantic_label": lbl, "domain_px": area,
                "status": "NA", "na_reason": "insufficient_lit_or_shade_area",
                "shadow_edge_px": se_px, "lit_px": lit_px, "shade_px": shade_px,
                "r_est": float("nan"), "chroma_diff": float("nan"), "tex_ratio": float("nan"),
                "boundary_depth_diff": float("nan"), "normal_cos_sim": float("nan"),
            })
            continue

        # Check B: illumination ratio r
        y_lit_med = float(np.median(y_lin[lit_m]))
        y_shade_med = float(np.median(y_lin[shade_m]))
        ratio_ls = y_lit_med / max(y_shade_med, eps)
        r_est = max(0.0, ratio_ls - 1.0)

        # Check C: same material chromaticity
        c_lit = np.median(chroma[lit_m], axis=0)
        c_shade = np.median(chroma[shade_m], axis=0)
        chroma_diff = float(np.linalg.norm(c_lit - c_shade))

        # Check D: texture similarity
        tex_lit = float(np.median(t_hf[lit_m]))
        tex_shade = float(np.median(t_hf[shade_m]))
        tex_ratio = (tex_lit + eps) / (tex_shade + eps)

        # Check E: geometry / surface normal consistency across the lit-shade transition band
        band = binary_dilation(lit_m, iterations=6) & binary_dilation(shade_m, iterations=6) & dom
        lit_near = lit_m & band
        shade_near = shade_m & band
        if int(lit_near.sum()) < 20 or int(shade_near.sum()) < 20:
            lit_near, shade_near = lit_m, shade_m
        depth_diff = abs(float(np.median(depth_norm[lit_near])) - float(np.median(depth_norm[shade_near])))
        n_lit = np.median(n_vec[lit_near], axis=0)
        n_shade = np.median(n_vec[shade_near], axis=0)
        n_lit /= max(float(np.linalg.norm(n_lit)), 1e-6)
        n_shade /= max(float(np.linalg.norm(n_shade)), 1e-6)
        normal_cos = float(np.dot(n_lit, n_shade))

        # Evaluate all 5 physical checks
        fail_reasons: list[str] = []
        if ratio_ls < float(e4_cfg["min_lit_shade_ratio"]) or ratio_ls > float(e4_cfg["max_lit_shade_ratio"]):
            fail_reasons.append("ratio_out_of_bounds")
        if chroma_diff > float(e4_cfg["max_chroma_diff"]):
            fail_reasons.append("material_chroma_mismatch")
        lo_t, hi_t = e4_cfg["texture_ratio_bounds"]
        if tex_ratio < float(lo_t) or tex_ratio > float(hi_t):
            fail_reasons.append("texture_mismatch")
        if depth_diff > float(e4_cfg["max_boundary_depth_diff"]):
            fail_reasons.append("depth_discontinuity")
        if normal_cos < float(e4_cfg["min_normal_cos_sim"]):
            fail_reasons.append("surface_orientation_mismatch")

        if fail_reasons:
            surface_records.append({
                "parent_region_id": rid, "semantic_label": lbl, "domain_px": area,
                "status": "NA", "na_reason": ";".join(fail_reasons),
                "shadow_edge_px": se_px, "lit_px": lit_px, "shade_px": shade_px,
                "r_est": r_est, "chroma_diff": chroma_diff, "tex_ratio": tex_ratio,
                "boundary_depth_diff": depth_diff, "normal_cos_sim": normal_cos,
            })
            continue

        # Verified paired lit/shade surface! Build edge-hugging smooth visibility V(p) in [0, 1]
        # Use tighter sigma=3.0 for sharp penumbra localization; feather inward ONLY from internal
        # object/K boundaries (not image frame edges) to prevent bright perimeter halos.
        den_v = gaussian_filter(w_dom, sigma=3.0, mode="constant") + 1e-6
        vis_log2 = gaussian_filter(log2_y * w_dom, sigma=3.0, mode="constant") / den_v
        scale = float(e4_cfg["vis_sigmoid_scale"])
        z = np.clip((vis_log2 - np.float32(thresh)) / np.float32(scale), -12.0, 12.0)
        vis_raw = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        rad_in = geo_feather_radius((h, w))
        if (~dom).any():
            d_int = distance_transform_edt(dom).astype(np.float32)
            f_in = np.clip((d_int - 1.0) / float(rad_in), 0.0, 1.0)
        else:
            f_in = np.ones((h, w), dtype=np.float32)
        vis = np.where(dom, vis_raw * f_in, np.float32(0.0))

        m_e4_total |= dom
        shadow_interior_total |= shade_m
        v_map = np.where(dom, vis, v_map)
        r_map = np.where(dom, np.float32(r_est), r_map)
        claimed |= dom

        surface_records.append({
            "parent_region_id": rid, "semantic_label": lbl, "domain_px": area,
            "status": "eligible", "na_reason": "",
            "shadow_edge_px": se_px, "lit_px": lit_px, "shade_px": shade_px,
            "r_est": r_est, "chroma_diff": chroma_diff, "tex_ratio": tex_ratio,
            "boundary_depth_diff": depth_diff, "normal_cos_sim": normal_cos,
            "k_hard_px": int((dom & e1_decomp["k_hard"]).sum()),
            "k_semantic_px": int((dom & e1_decomp["k_semantic"]).sum()),
            "k_candidate_px": int((dom & e1_decomp["k_candidate"]).sum()),
            "shade_in_k_candidate_px": int((shade_m & e1_decomp["k_candidate"]).sum()),
            "shade_in_l_px": int((shade_m & (e1_decomp["code_map"] == 1)).sum()),
            "shade_in_r_px": int((shade_m & (e1_decomp["code_map"] == 0)).sum()),
        })

    n_elig = sum(1 for r in surface_records if r["status"] == "eligible")
    return {
        "n_eligible_surfaces": n_elig,
        "has_eligible": n_elig > 0,
        "m_e4": m_e4_total,
        "shadow_interior": shadow_interior_total,
        "v_map": v_map,
        "r_map": r_map,
        "surface_records": surface_records,
    }


def apply_physical_relighting_probe(
    rgb_f: np.ndarray,
    v_map: np.ndarray,
    r_map: np.ndarray,
    m_e4: np.ndarray,
    rho: float,
    *,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply F_probe(p) = F(p) * 2^(v_rho(p)), v_rho = log2[(1 + rho*V*r)/(1 + V*r)]."""
    dom = np.asarray(m_e4, dtype=bool)
    forb = np.asarray(ui_mask, dtype=bool) | np.asarray(protected_seg, dtype=bool)
    if np.any(dom & forb):
        raise ValueError("E4 physical relighting domain overlaps UI or T1 protected pixels")

    if not dom.any() or abs(float(rho) - 1.0) <= 1e-12:
        out = rgb_f.copy()
        return out, {
            "rho": float(rho),
            "domain_px": int(dom.sum()),
            "mean_abs_log2_y": 0.0,
            "mean_signed_log2_y": 0.0,
            "pre_clip_frac": 0.0,
            "changed_px": 0,
            "outside_error": 0,
            "hard_ui_t1_error": 0,
        }

    f_lin = linear(rgb_f / np.float32(255.0))
    vr = v_map * r_map
    gain = np.where(dom, (1.0 + np.float32(rho) * vr) / np.maximum(1.0 + vr, np.float32(eps)), np.float32(1.0))
    scaled = f_lin * gain[..., None]
    pre_clip = (scaled.max(axis=-1) > 1.0) & dom
    out = rgb_bytes(scaled)
    out = np.where(dom[..., None], out, rgb_f)

    after_lin = linear(out / np.float32(255.0))
    yb = linear_luminance(f_lin)[dom]
    ya = linear_luminance(after_lin)[dom]
    dlog2 = np.log2((ya + eps) / (yb + eps))

    return out, {
        "rho": float(rho),
        "domain_px": int(dom.sum()),
        "mean_abs_log2_y": float(np.abs(dlog2).mean()),
        "mean_signed_log2_y": float(dlog2.mean()),
        "pre_clip_frac": float(pre_clip.sum()) / float(dom.sum()),
        "changed_px": int(np.any(out != rgb_f, axis=-1).sum()),
        "outside_error": int(np.abs(out[~dom].astype(np.int16) - rgb_f[~dom]).max(initial=0)),
        "hard_ui_t1_error": int(np.abs(out[forb].astype(np.int16) - rgb_f[forb]).max(initial=0)) if forb.any() else 0,
    }


def apply_light_only_on_domain(
    rgb_t: np.ndarray,
    rgb_f: np.ndarray,
    proposal_fp32: np.ndarray,
    m_e4: np.ndarray,
    base_cfg: dict[str, Any],
    *,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply exact R4.2 Light-only illumination ratio h_i on the E4 diagnostic domain M_E4."""
    dom = np.asarray(m_e4, dtype=bool)
    forb = np.asarray(ui_mask, dtype=bool) | np.asarray(protected_seg, dtype=bool)
    if not dom.any():
        return rgb_f.copy(), {
            "domain_px": 0, "h_mean": 1.0, "h_median": 1.0, "h_min": 1.0, "h_max": 1.0,
            "mean_abs_log2_y": 0.0, "changed_px": 0, "outside_error": 0, "hard_ui_t1_error": 0,
        }

    t_lin = linear(rgb_t / np.float32(255.0))
    f_lin = linear(rgb_f / np.float32(255.0))
    p_lin = linear(proposal_fp32)
    t_y = linear_luminance(t_lin)
    p_y = linear_luminance(p_lin)

    ev_cfg = base_cfg["evidence"]
    comp_cfg = base_cfg["composition"]
    sigma = max(float(ev_cfg["blur_min"]), float(ev_cfg["blur_factor"]) * min(dom.shape))
    norm = gaussian_filter(dom.astype(np.float32), sigma) + float(comp_cfg["blur_epsilon"])
    old = gaussian_filter(t_y * dom, sigma) / norm
    new = gaussian_filter(p_y * dom, sigma) / norm
    off = float(comp_cfg["ratio_offset"])
    lo, hi = comp_cfg["light_ratio"]
    ratio = np.clip((new + off) / (old + off), float(lo), float(hi)).astype(np.float32)

    radius = geo_feather_radius(dom.shape, base_cfg["segmentation"])
    blend = feather(dom, radius)[..., 0]
    target_lin = np.clip(ratio[..., None] * t_lin, 0.0, 1.0)
    blended = f_lin + blend[..., None] * (target_lin - f_lin)
    out = rgb_bytes(blended)
    out = np.where(dom[..., None], out, rgb_f)

    after_lin = linear(out / np.float32(255.0))
    dlog2 = np.log2((linear_luminance(after_lin)[dom] + eps) / (linear_luminance(f_lin)[dom] + eps))
    r_dom = ratio[dom]
    return out, {
        "domain_px": int(dom.sum()),
        "h_mean": float(r_dom.mean()),
        "h_median": float(np.median(r_dom)),
        "h_min": float(r_dom.min()),
        "h_max": float(r_dom.max()),
        "mean_abs_log2_y": float(np.abs(dlog2).mean()),
        "changed_px": int(np.any(out != rgb_f, axis=-1).sum()),
        "outside_error": int(np.abs(out[~dom].astype(np.int16) - rgb_f[~dom]).max(initial=0)),
        "hard_ui_t1_error": int(np.abs(out[forb].astype(np.int16) - rgb_f[forb]).max(initial=0)) if forb.any() else 0,
    }


def apply_uniform_matched_exposure(
    rgb_f: np.ndarray,
    m_e4: np.ndarray,
    target_mean_abs_log2_y: float,
    feather_radius: int,
    *,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    sign: float = -1.0,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Uniform scalar exposure on M_E4 matched by mean absolute log2-luminance change."""
    dom = np.asarray(m_e4, dtype=bool)
    forb = np.asarray(ui_mask, dtype=bool) | np.asarray(protected_seg, dtype=bool)
    if not dom.any() or target_mean_abs_log2_y <= 1e-8:
        return rgb_f.copy(), {
            "ev_matched": 0.0, "target_mean_abs_log2_y": float(target_mean_abs_log2_y),
            "realized_mean_abs_log2_y": 0.0, "match_residual": float(target_mean_abs_log2_y),
            "outside_error": 0, "hard_ui_t1_error": 0,
        }

    f_lin_dom = linear(rgb_f[dom] / np.float32(255.0))
    y_ref = linear_luminance(f_lin_dom)
    w_in_dom = (feather(dom, feather_radius)[..., 0] if feather_radius > 0 else dom.astype(np.float32))[dom]

    def eval_ev_1d(mag: float) -> tuple[float, np.ndarray]:
        d_ev = float(sign) * float(mag)
        g = np.power(np.float32(2.0), np.float32(d_ev) * w_in_dom, dtype=np.float32)
        u8_dom = rgb_bytes(f_lin_dom * g[:, None])
        y_a = linear_luminance(linear(u8_dom / np.float32(255.0)))
        val = float(np.abs(np.log2((y_a + eps) / (y_ref + eps))).mean())
        return val, u8_dom

    lo, hi = 0.0, 4.0
    best_mag, best_val, best_u8_dom = 0.0, 0.0, rgb_f[dom].copy()
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        val, u8_mid = eval_ev_1d(mid)
        if abs(val - target_mean_abs_log2_y) < abs(best_val - target_mean_abs_log2_y):
            best_mag, best_val, best_u8_dom = mid, val, u8_mid
        if val < target_mean_abs_log2_y:
            lo = mid
        else:
            hi = mid

    best_out = rgb_f.copy()
    best_out[dom] = best_u8_dom

    return best_out, {
        "ev_matched": float(sign) * float(best_mag),
        "target_mean_abs_log2_y": float(target_mean_abs_log2_y),
        "realized_mean_abs_log2_y": float(best_val),
        "match_residual": abs(float(best_val) - float(target_mean_abs_log2_y)),
        "outside_error": int(np.abs(best_out[~dom].astype(np.int16) - rgb_f[~dom]).max(initial=0)),
        "hard_ui_t1_error": int(np.abs(best_out[forb].astype(np.int16) - rgb_f[forb]).max(initial=0)) if forb.any() else 0,
    }


# ---------------------------------------------------------------------------
# Independent Structural, Photometric & Local-Feature Correspondence Metrics
# ---------------------------------------------------------------------------


def compute_structural_photometric_metrics(
    rgb_ref: np.ndarray,
    rgb_probe: np.ndarray,
    domain_mask: np.ndarray,
    e3_cues: dict[str, Any],
    *,
    ui_mask: np.ndarray,
    protected_seg: np.ndarray,
    shadow_interior_mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute structural, edge, chromaticity, and invariant-check metrics strictly on `domain_mask`."""
    dom = np.asarray(domain_mask, dtype=bool)
    forb = np.asarray(ui_mask, dtype=bool) | np.asarray(protected_seg, dtype=bool)
    out_err = int(np.abs(rgb_probe[~dom].astype(np.int16) - rgb_ref[~dom]).max(initial=0)) if (~dom).any() else 0
    forb_err = int(np.abs(rgb_probe[forb].astype(np.int16) - rgb_ref[forb]).max(initial=0)) if forb.any() else 0

    if not dom.any():
        return {
            "local_highpass_corr": 1.0,
            "interior_texture_highpass_corr": 1.0,
            "ccr_drift": 0.0,
            "material_edge_contrast_retention": float("nan"),
            "shadow_edge_attenuation": float("nan"),
            "lit_shade_gap_before_ev": float("nan"),
            "lit_shade_gap_after_ev": float("nan"),
            "lit_shade_gap_reduction_ev": float("nan"),
            "gradient_sign_preservation": 1.0,
            "normalized_chromaticity_drift": 0.0,
            "outside_domain_error": float(out_err),
            "hard_ui_t1_error": float(forb_err),
        }

    ref_lin = linear(rgb_ref / np.float32(255.0))
    prb_lin = linear(rgb_probe / np.float32(255.0))
    y_ref = linear_luminance(ref_lin)
    y_prb = linear_luminance(prb_lin)
    log_ref = np.log(np.maximum(y_ref, 0.0) + np.float32(eps)).astype(np.float32)
    log_prb = np.log(np.maximum(y_prb, 0.0) + np.float32(eps)).astype(np.float32)

    # 1. Local highpass correlation inside domain (full domain + excluding 4px shadow-edge band)
    hp_ref_map = log_ref - gaussian_filter(log_ref, sigma=2.0, mode="reflect")
    hp_prb_map = log_prb - gaussian_filter(log_prb, sigma=2.0, mode="reflect")
    hp_ref = hp_ref_map[dom]
    hp_prb = hp_prb_map[dom]
    sr, sp = float(hp_ref.std()), float(hp_prb.std())
    hp_corr = float(np.corrcoef(hp_ref, hp_prb)[0, 1]) if (sr > 1e-8 and sp > 1e-8) else 1.0

    sh_band = binary_dilation(e3_cues["shadow_edge_all"], iterations=4)
    dom_int = dom & (~sh_band)
    if dom_int.any():
        hri, hpi = hp_ref_map[dom_int], hp_prb_map[dom_int]
        sri, spi = float(hri.std()), float(hpi.std())
        hp_corr_int = float(np.corrcoef(hri, hpi)[0, 1]) if (sri > 1e-8 and spi > 1e-8) else 1.0
    else:
        hp_corr_int = hp_corr

    # 2. CCR drift (NOTE: near-zero algebraically on scalar exposure before clipping — NOT independent proof!)
    ccr_ref = compute_ccr_edge_map(ref_lin, eps=eps)
    ccr_prb = compute_ccr_edge_map(prb_lin, eps=eps)
    ccr_drift = float(np.abs(ccr_prb[dom] - ccr_ref[dom]).mean())

    # 3. Gradient magnitudes & sign preservation
    rx, ry = _finite_diff_2d(log_ref)
    px, py = _finite_diff_2d(log_prb)
    g_ref = np.sqrt(rx * rx + ry * ry)
    g_prb = np.sqrt(px * px + py * py)

    # Active interior gradients (ignore exact flat 0 pairs)
    act_x = dom & (np.abs(rx) > 1e-4)
    act_y = dom & (np.abs(ry) > 1e-4)
    sign_matches = 0
    sign_total = int(act_x.sum()) + int(act_y.sum())
    if act_x.any():
        sign_matches += int(np.count_nonzero(np.sign(rx[act_x]) == np.sign(px[act_x])))
    if act_y.any():
        sign_matches += int(np.count_nonzero(np.sign(ry[act_y]) == np.sign(py[act_y])))
    grad_sign_pres = float(sign_matches) / float(sign_total) if sign_total > 0 else 1.0

    # 4. Material-edge contrast retention & Shadow-edge attenuation
    mat_m = dom & e3_cues["material_edge"]
    shd_m = dom & e3_cues["shadow_edge_all"]
    mat_ret = float(g_prb[mat_m].mean() / max(float(g_ref[mat_m].mean()), 1e-8)) if mat_m.any() else float("nan")
    shd_att = float(1.0 - g_prb[shd_m].mean() / max(float(g_ref[shd_m].mean()), 1e-8)) if shd_m.any() else float("nan")

    # 5. Lit-vs-shade median log2 gap reduction (when shadow interior is provided)
    gap_b = gap_a = gap_red = float("nan")
    if shadow_interior_mask is not None:
        sh_in = dom & np.asarray(shadow_interior_mask, dtype=bool)
        lt_in = dom & (~sh_in)
        if sh_in.any() and lt_in.any():
            gap_b = float(np.median(np.log2(y_ref[lt_in] + eps)) - np.median(np.log2(y_ref[sh_in] + eps)))
            gap_a = float(np.median(np.log2(y_prb[lt_in] + eps)) - np.median(np.log2(y_prb[sh_in] + eps)))
            gap_red = gap_b - gap_a

    # 6. Normalized chromaticity drift
    c_ref = ref_lin / (ref_lin.sum(axis=-1, keepdims=True) + np.float32(eps))
    c_prb = prb_lin / (prb_lin.sum(axis=-1, keepdims=True) + np.float32(eps))
    chroma_drift = float(np.linalg.norm(c_prb[dom] - c_ref[dom], axis=-1).mean())

    return {
        "local_highpass_corr": hp_corr,
        "interior_texture_highpass_corr": hp_corr_int,
        "ccr_drift": ccr_drift,
        "material_edge_contrast_retention": mat_ret,
        "shadow_edge_attenuation": shd_att,
        "lit_shade_gap_before_ev": gap_b,
        "lit_shade_gap_after_ev": gap_a,
        "lit_shade_gap_reduction_ev": gap_red,
        "gradient_sign_preservation": grad_sign_pres,
        "normalized_chromaticity_drift": chroma_drift,
        "outside_domain_error": float(out_err),
        "hard_ui_t1_error": float(forb_err),
    }


def _detect_harris_keypoints(gray: np.ndarray, mask: np.ndarray, max_kp: int = 250, patch_r: int = 5) -> np.ndarray:
    """Pure NumPy/SciPy Harris corner detector inside `mask` with 7x7 NMS."""
    h, w = gray.shape
    ix = sobel(gray, axis=1, mode="nearest")
    iy = sobel(gray, axis=0, mode="nearest")
    ixx = gaussian_filter(ix * ix, sigma=1.5, mode="nearest")
    iyy = gaussian_filter(iy * iy, sigma=1.5, mode="nearest")
    ixy = gaussian_filter(ix * iy, sigma=1.5, mode="nearest")
    det = ixx * iyy - ixy * ixy
    tr = ixx + iyy
    resp = det - 0.04 * tr * tr

    valid = np.asarray(mask, dtype=bool).copy()
    valid[:patch_r + 1, :] = False
    valid[h - patch_r - 1:, :] = False
    valid[:, :patch_r + 1] = False
    valid[:, w - patch_r - 1:] = False
    if not valid.any():
        return np.empty((0, 2), dtype=np.int32)

    local_max = (resp == maximum_filter(resp, size=7)) & (resp > 0.0) & valid
    ys, xs = np.nonzero(local_max)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    scores = resp[ys, xs]
    order = np.argsort(-scores)[:max_kp]
    return np.stack([ys[order], xs[order]], axis=-1).astype(np.int32)


def _extract_zncc_patches(gray: np.ndarray, kps: np.ndarray, patch_r: int = 5) -> np.ndarray:
    if kps.shape[0] == 0:
        return np.empty((0, (2 * patch_r + 1) ** 2), dtype=np.float32)
    patches = []
    for y, x in kps:
        p = gray[y - patch_r : y + patch_r + 1, x - patch_r : x + patch_r + 1].reshape(-1).astype(np.float32)
        p = p - p.mean()
        nrm = float(np.linalg.norm(p))
        patches.append(p / nrm if nrm > 1e-6 else np.zeros_like(p))
    return np.stack(patches, axis=0)


def harris_zncc_correspondence(
    rgb_ref: np.ndarray,
    rgb_probe: np.ndarray,
    domain_mask: np.ndarray,
    *,
    max_kp: int = 250,
    patch_r: int = 5,
    spatial_tol_px: float = 2.0,
) -> dict[str, float]:
    """StreetCLIP- and DINOv3-independent local feature correspondence (log-luminance Harris + ZNCC).

    Operates on Weber-Fechner log-luminance log(Y + 1e-3) so multiplicative exposure shifts
    do not artificially skew corner ranking toward brighter regions, while blur/warp/texture
    degradation directly drops repeatability and ZNCC match rate.
    """
    dom = np.asarray(domain_mask, dtype=bool)
    g_ref = np.log(linear_luminance(linear(rgb_ref / np.float32(255.0))) + np.float32(1e-3)).astype(np.float32)
    g_prb = np.log(linear_luminance(linear(rgb_probe / np.float32(255.0))) + np.float32(1e-3)).astype(np.float32)

    kp_r = _detect_harris_keypoints(g_ref, dom, max_kp=max_kp, patch_r=patch_r)
    kp_p = _detect_harris_keypoints(g_prb, dom, max_kp=max_kp, patch_r=patch_r)
    nr, np_ = int(kp_r.shape[0]), int(kp_p.shape[0])
    if nr == 0 or np_ == 0:
        return {
            "harris_kp_ref": float(nr),
            "harris_kp_probe": float(np_),
            "harris_repeatability_2px": float("nan"),
            "harris_zncc_match_rate": float("nan"),
            "harris_mean_matched_zncc": float("nan"),
        }

    # Spatial repeatability within `spatial_tol_px`
    dy = kp_r[:, None, 0].astype(np.float32) - kp_p[None, :, 0].astype(np.float32)
    dx = kp_r[:, None, 1].astype(np.float32) - kp_p[None, :, 1].astype(np.float32)
    dist = np.sqrt(dx * dx + dy * dy)
    rep_count = int(np.count_nonzero(dist.min(axis=1) <= spatial_tol_px))
    repeatability = float(rep_count) / float(nr)

    # Descriptor ZNCC mutual nearest-neighbor + geometric consistency (<= 2px)
    dr = _extract_zncc_patches(g_ref, kp_r, patch_r=patch_r)
    dp = _extract_zncc_patches(g_prb, kp_p, patch_r=patch_r)
    sim = dr @ dp.T  # [-1, 1]
    best_p_for_r = np.argmax(sim, axis=1)
    best_r_for_p = np.argmax(sim, axis=0)

    matched_sims: list[float] = []
    for ir in range(nr):
        ip = int(best_p_for_r[ir])
        if int(best_r_for_p[ip]) == ir and float(dist[ir, ip]) <= spatial_tol_px and float(sim[ir, ip]) >= 0.80:
            matched_sims.append(float(sim[ir, ip]))

    return {
        "harris_kp_ref": float(nr),
        "harris_kp_probe": float(np_),
        "harris_repeatability_2px": repeatability,
        "harris_zncc_match_rate": float(len(matched_sims)) / float(nr),
        "harris_mean_matched_zncc": float(np.mean(matched_sims)) if matched_sims else float("nan"),
    }


# ---------------------------------------------------------------------------
# Source-Level Statistical Protocol (Bootstrap 10,000, Exact Permutation, Holm, LOSO)
# ---------------------------------------------------------------------------


def source_level_summary(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {k: float("nan") for k in ("n", "mean", "sd", "median", "iqr", "min", "max")}
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "n": float(n),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def paired_source_inference(
    deltas: list[float] | np.ndarray,
    *,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
    max_exact_n: int = 14,
    mc_perm_draws: int = 20000,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Paired inference strictly at source level (never inflating n with regions/EVs/controls)."""
    arr = np.asarray([float(d) for d in deltas if d is not None and math.isfinite(float(d))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n_sources": 0.0, "mean": float("nan"), "sd": float("nan"),
            "median": float("nan"), "iqr": float("nan"), "cohens_dz": float("nan"),
            "ci95_boot_low": float("nan"), "ci95_boot_high": float("nan"),
            "wins": 0.0, "ties": 0.0, "losses": 0.0,
            "p_perm": float("nan"), "perm_exact": 0.0,
            "loso_min": float("nan"), "loso_max": float("nan"),
        }

    mean_d = float(arr.mean())
    sd_d = float(arr.std(ddof=1)) if n > 1 else 0.0
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    dz = (mean_d / sd_d) if sd_d > 1e-12 else (0.0 if abs(mean_d) <= 1e-12 else math.copysign(float("inf"), mean_d))
    wins = int(np.sum(arr > tol))
    losses = int(np.sum(arr < -tol))
    ties = int(n - wins - losses)

    # Fixed-seed source bootstrap (10,000 resamples)
    rng = np.random.default_rng(int(seed))
    idx_b = rng.integers(0, n, size=(int(bootstrap_resamples), n))
    boot_means = arr[idx_b].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Two-sided paired sign-flip permutation test
    nz = arr[np.abs(arr) > tol]
    m_nz = int(nz.size)
    if m_nz == 0:
        p_perm, is_exact = 1.0, 1.0
    elif m_nz <= int(max_exact_n):
        obs = abs(float(nz.sum()))
        exceed = 0
        total = 1 << m_nz
        for signs in itertools.product((-1.0, 1.0), repeat=m_nz):
            if abs(float(np.dot(signs, nz))) >= obs - 1e-15:
                exceed += 1
        p_perm, is_exact = float(exceed) / float(total), 1.0
    else:
        obs = abs(float(nz.sum()))
        signs = rng.choice(np.array([-1.0, 1.0]), size=(int(mc_perm_draws), m_nz))
        sums = np.abs(signs @ nz)
        p_perm = float(np.count_nonzero(sums >= obs - 1e-15) + 1) / float(int(mc_perm_draws) + 1)
        is_exact = 0.0

    # Leave-one-source-out sensitivity
    if n > 1:
        total_sum = float(arr.sum())
        loso = [(total_sum - float(arr[i])) / float(n - 1) for i in range(n)]
        loso_min, loso_max = float(min(loso)), float(max(loso))
    else:
        loso_min, loso_max = mean_d, mean_d

    return {
        "n_sources": float(n),
        "mean": mean_d,
        "sd": sd_d,
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "cohens_dz": float(dz),
        "ci95_boot_low": float(ci_lo),
        "ci95_boot_high": float(ci_hi),
        "wins": float(wins),
        "ties": float(ties),
        "losses": float(losses),
        "p_perm": float(p_perm),
        "perm_exact": float(is_exact),
        "loso_min": loso_min,
        "loso_max": loso_max,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    out = [float("nan")] * m
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    k = len(valid)
    if k == 0:
        return out
    valid.sort(key=lambda kv: kv[1])
    running = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, max(running, p * float(k - rank)))
        running = adj
        out[idx] = adj
    return out


__all__ = [
    "E1_CAUSE_ORDER",
    "K_SEMANTIC_LABELS",
    "LUMA_WEIGHTS",
    "PERSON_VEHICLE_LABELS",
    "R11_0_ALGORITHM_VERSION",
    "SKY_CLASSES",
    "SOFT_KEEP_CANDIDATE_CLASSES",
    "active_p3_crops_for_mask",
    "apply_exposure_intervention",
    "apply_light_only_on_domain",
    "apply_physical_relighting_probe",
    "apply_uniform_matched_exposure",
    "classify_quadrant",
    "compute_ccr_and_edge_cues",
    "compute_ccr_edge_map",
    "compute_photometric_evidence",
    "compute_structural_photometric_metrics",
    "decompose_keep_masks",
    "detect_paired_lit_shade_surfaces",
    "geo_feather_radius",
    "harris_zncc_correspondence",
    "holm_bonferroni",
    "kendall_tau_b",
    "linear_luminance",
    "load_round11_0_config",
    "paired_source_inference",
    "source_level_summary",
    "spearman_corr",
]
