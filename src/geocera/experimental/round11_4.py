"""Experimental Phase 5 Round 11.4: End-to-End Generation Validation of
Hybrid Segmentation (S4_cons), Geographic XAI Stability (8 vs 32 controls),
and Post-XAI Geographic Guard (G3) under frozen Stage 3 R4.2.

Strictly isolated experimental namespace. NEVER modifies core pipeline,
configs/base.json, configs/r42.json, historical Round 1-11.3.1 artifacts,
or Phase 6 files/jobs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, laplace

from geocera.artifacts import canonical_bytes, digest
from geocera.config import ADAPTIVE_GENERATION, resolved_diffusion
from geocera.evidence.regions import SKY
from geocera.experimental.round7 import rgb_to_lab
from geocera.experimental.round11_2 import paired_source_comparison
from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.generation.color import linear
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from geocera.generation.runner import pixel_hash

R11_4_ALGORITHM_VERSION = "round11.4-e2e-generation-validation-v1"
R11_4_VARIANTS = ("V0_original", "V0", "V1", "V2", "V3", "V4")
LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def load_round11_4_config(path: Path | str) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    vlist = tuple(str(v["variant"]) for v in cfg["variants"])
    if vlist != R11_4_VARIANTS:
        raise ValueError(f"Expected variants {R11_4_VARIANTS}, got {vlist}")
    return cfg


def r42_proposal_identity_key(
    r42_science: dict[str, Any],
    *,
    method: str,
    condition: str,
    gain: float,
    noise_seed: int,
    depth_sha256: str,
    base_rgb: np.ndarray,
    smoothed_strength: np.ndarray,
    model_lock_hash: str,
) -> tuple[str, str, dict[str, Any]]:
    """Exact content-addressed proposal key matching core `geocera.generation.runner.adaptive_proposal()`."""
    settings = r42_science["generation"]
    strength_hash = digest(np.ascontiguousarray(smoothed_strength, dtype=np.float32).tobytes())
    diffusion = resolved_diffusion(r42_science, condition)
    cond_cfg = diffusion["conditions"][condition]
    deps = {
        "algorithm_version": "r4.2-v1",
        "generation_mode": ADAPTIVE_GENERATION,
        "method": method,
        "strength_map_hash": strength_hash,
        "strength_policy": {k: settings[k] for k in ("bounds", "gamma", "tau_light")},
        "smoothing_config": settings["smoothing"],
        "total_steps": diffusion["steps"],
        "scheduler_config": diffusion["scheduler"],
        "token_limit": diffusion["token_limit"],
        "resolved_prompt": " ".join((diffusion["prefix"], cond_cfg["prompt"], diffusion["suffix"])),
        "resolved_negative": diffusion["negative"],
        "cfg": cond_cfg["cfg"],
        "depth_scale": cond_cfg["depth_scale"],
        "executed_condition": condition,
        "gain": gain,
        "noise_seed": noise_seed,
        "depth_sha256": depth_sha256,
        "depth_percentiles": r42_science["metrics"]["depth_percentiles"],
        "base_pixel_hash": pixel_hash(base_rgb),
        "model_lock_hash": model_lock_hash,
    }
    return digest(canonical_bytes(deps)), strength_hash, deps


def verify_post_xai_guard_invariants(
    caps_v3: np.ndarray,
    caps_v4: np.ndarray,
    guard_mask: np.ndarray,
) -> dict[str, Any]:
    """Verify V4 = Post-XAI Guard(V3) strictly satisfies monotonic K superset invariants."""
    expected = apply_post_xai_guard(caps_v3, guard_mask)
    exact_formula = bool(np.array_equal(caps_v4, expected))
    k3, l3, r3 = (caps_v3 == KEEP), (caps_v3 == LIGHT), (caps_v3 == INPAINT)
    k4, l4, r4 = (caps_v4 == KEEP), (caps_v4 == LIGHT), (caps_v4 == INPAINT)
    k_opened_px = int((k3 & (~k4)).sum())
    l_added_px = int((l4 & (~l3)).sum())
    r_added_px = int((r4 & (~r3)).sum())
    l_locked_px = int((l3 & k4).sum())
    r_locked_px = int((r3 & k4).sum())
    return {
        "exact_post_xai_formula": exact_formula,
        "k_superset_holds": (k_opened_px == 0) and (l_added_px == 0) and (r_added_px == 0),
        "k_opened_px": k_opened_px,
        "l_locked_by_guard_px": l_locked_px,
        "r_locked_by_guard_px": r_locked_px,
        "total_locked_by_guard_px": l_locked_px + r_locked_px,
    }


def verify_output_hard_invariants(
    decoded_rgb: np.ndarray,
    base_t_rgb: np.ndarray,
    orig_x_rgb: np.ndarray,
    caps: np.ndarray,
    ui_u0: np.ndarray,
) -> dict[str, Any]:
    """Verify core R4.2 Keep pixel error == 0 (vs base T), UI byte error == 0 (vs X),
    finite values, uint8 dtype, and exact native shape.
    """
    keep = caps == KEEP
    keep_err = int(np.abs(decoded_rgb[keep].astype(np.int16) - base_t_rgb[keep].astype(np.int16)).max(initial=0))
    ui_err = int(np.abs(decoded_rgb[ui_u0].astype(np.int16) - orig_x_rgb[ui_u0].astype(np.int16)).max(initial=0))
    return {
        "shape_exact": bool(decoded_rgb.shape == orig_x_rgb.shape and decoded_rgb.dtype == np.uint8),
        "keep_pixel_error": keep_err,
        "ui_byte_error": ui_err,
        "all_finite": bool(np.isfinite(decoded_rgb).all()),
        "invariants_pass": bool(
            decoded_rgb.shape == orig_x_rgb.shape
            and decoded_rgb.dtype == np.uint8
            and keep_err == 0
            and ui_err == 0
        ),
    }


# ---------------------------------------------------------------------------
# Section 6C: Permission Transitions & Newly Editable Visual Edit Analysis
# ---------------------------------------------------------------------------


def _linear_luma(rgb_u8: np.ndarray) -> np.ndarray:
    lin = linear(np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0))
    return (lin @ LUMA_W).astype(np.float32)


def _highpass_corr(rgb_a: np.ndarray, rgb_b: np.ndarray, mask: np.ndarray, sigma: float = 2.0) -> float:
    """Pearson correlation of high-frequency luminance residuals inside `mask`."""
    n = int(mask.sum())
    if n < 16:
        return float("nan")
    ya = _linear_luma(rgb_a)
    yb = _linear_luma(rgb_b)
    ha = (ya - gaussian_filter(ya, sigma))[mask].astype(np.float64)
    hb = (yb - gaussian_filter(yb, sigma))[mask].astype(np.float64)
    ha -= ha.mean()
    hb -= hb.mean()
    den = math.sqrt(float(np.dot(ha, ha) * np.dot(hb, hb)))
    if den <= 1e-12:
        return 1.0 if float(np.abs(ha - hb).max()) <= 1e-7 else float("nan")
    return float(np.clip(np.dot(ha, hb) / den, -1.0, 1.0))


def _zone_boundary_jump(rgb_syn: np.ndarray, rgb_ref: np.ndarray, zone_mask: np.ndarray, non_ui: np.ndarray) -> float:
    """Mean boundary gradient jump (|grad Syn| - |grad Ref|) along 2px border of `zone_mask`."""
    if not zone_mask.any():
        return float("nan")
    ring = (binary_dilation(zone_mask, iterations=2) & (~binary_erosion(zone_mask, iterations=2))) & non_ui
    if not ring.any():
        return float("nan")
    ys = _linear_luma(rgb_syn)
    yr = _linear_luma(rgb_ref)
    gs = np.hypot(np.gradient(ys, axis=0), np.gradient(ys, axis=1))
    gr = np.hypot(np.gradient(yr, axis=0), np.gradient(yr, axis=1))
    return float(np.abs(gs[ring] - gr[ring]).mean())


def _shadow_contrast_p90_p10(lab_L: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 16:
        return float("nan")
    vals = lab_L[mask]
    p10, p90 = np.percentile(vals, [10.0, 90.0])
    return float(p90 - p10)


def compute_zone_change_stats(
    syn_cur: np.ndarray,
    syn_ref: np.ndarray,
    base_t: np.ndarray,
    orig_x: np.ndarray,
    zone_mask: np.ndarray,
    non_ui: np.ndarray,
    thresholds: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Measure exact RGB MAE, EV shift, PNG-rounded changed fractions at 1/2/4/8 levels,
    highpass correlation, shadow contrast delta, and boundary consistency on `zone_mask`.
    """
    m = np.asarray(zone_mask, dtype=bool) & np.asarray(non_ui, dtype=bool)
    n_px = int(m.sum())
    a_non_ui = float(max(int(non_ui.sum()), 1))
    if n_px == 0:
        out: dict[str, Any] = {
            "px": 0,
            "frac_non_ui": 0.0,
            "rgb_mae_vs_ref": float("nan"),
            "rgb_mae_vs_T": float("nan"),
            "abs_ev_vs_ref_mean": float("nan"),
            "abs_ev_vs_ref_p95": float("nan"),
            "abs_ev_vs_T_mean": float("nan"),
            "abs_ev_vs_T_p95": float("nan"),
            "signed_ev_vs_T_mean": float("nan"),
            "highpass_corr_vs_T": float("nan"),
            "highpass_corr_vs_X": float("nan"),
            "shadow_contrast_delta_vs_T": float("nan"),
            "boundary_jump_vs_T": float("nan"),
        }
        for t in thresholds:
            out[f"changed_ge{t}_vs_ref_frac"] = float("nan")
            out[f"changed_ge{t}_vs_T_frac"] = float("nan")
        return out

    diff_ref = np.abs(syn_cur[m].astype(np.int16) - syn_ref[m].astype(np.int16))
    diff_t = np.abs(syn_cur[m].astype(np.int16) - base_t[m].astype(np.int16))
    max_c_ref = diff_ref.max(axis=1)
    max_c_t = diff_t.max(axis=1)

    y_cur = _linear_luma(syn_cur)[m]
    y_ref = _linear_luma(syn_ref)[m]
    y_t = _linear_luma(base_t)[m]
    ev_ref = np.abs(np.log2((y_cur + 1e-6) / (y_ref + 1e-6)))
    ev_t_signed = np.log2((y_cur + 1e-6) / (y_t + 1e-6))
    ev_t_abs = np.abs(ev_t_signed)

    lab_cur_L = rgb_to_lab(syn_cur)[..., 0]
    lab_t_L = rgb_to_lab(base_t)[..., 0]
    sc_cur = _shadow_contrast_p90_p10(lab_cur_L, m)
    sc_t = _shadow_contrast_p90_p10(lab_t_L, m)

    out = {
        "px": n_px,
        "frac_non_ui": float(n_px) / a_non_ui,
        "rgb_mae_vs_ref": float(diff_ref.mean()),
        "rgb_mae_vs_T": float(diff_t.mean()),
        "abs_ev_vs_ref_mean": float(ev_ref.mean()),
        "abs_ev_vs_ref_p95": float(np.percentile(ev_ref, 95.0)),
        "abs_ev_vs_T_mean": float(ev_t_abs.mean()),
        "abs_ev_vs_T_p95": float(np.percentile(ev_t_abs, 95.0)),
        "signed_ev_vs_T_mean": float(ev_t_signed.mean()),
        "highpass_corr_vs_T": _highpass_corr(syn_cur, base_t, m),
        "highpass_corr_vs_X": _highpass_corr(syn_cur, orig_x, m),
        "shadow_contrast_delta_vs_T": (sc_cur - sc_t) if (math.isfinite(sc_cur) and math.isfinite(sc_t)) else float("nan"),
        "boundary_jump_vs_T": _zone_boundary_jump(syn_cur, base_t, m, non_ui),
    }
    for t in thresholds:
        out[f"changed_ge{t}_vs_ref_frac"] = float(np.count_nonzero(max_c_ref >= t)) / float(n_px)
        out[f"changed_ge{t}_vs_T_frac"] = float(np.count_nonzero(max_c_t >= t)) / float(n_px)
    return out


def compute_permission_transition_zones(
    caps_ref: np.ndarray,
    caps_cur: np.ndarray,
    non_ui: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build exact transition masks from Section 6C."""
    nu = np.asarray(non_ui, dtype=bool)
    k0, l0, r0 = (caps_ref == KEEP), (caps_ref == LIGHT), (caps_ref == INPAINT)
    k1, l1, r1 = (caps_cur == KEEP), (caps_cur == LIGHT), (caps_cur == INPAINT)
    return {
        "M_new_L": k0 & l1 & nu,
        "M_new_R": k0 & r1 & nu,
        "M_removed": (l0 | r0) & k1 & nu,
        "M_common": (l0 | r0) & (l1 | r1) & nu,
        "M_L_to_R": l0 & r1 & nu,
        "M_R_to_L": r0 & l1 & nu,
        "all_L": l1 & nu,
        "all_R": r1 & nu,
    }


# ---------------------------------------------------------------------------
# Section 6D: Light-only Diagnostics & VAE-Only Isolation
# ---------------------------------------------------------------------------


def compute_light_only_diagnostics(
    syn_cur: np.ndarray,
    vae_only_comp: np.ndarray,
    base_t: np.ndarray,
    caps_cur: np.ndarray,
    ratios_cur: np.ndarray,
    ratios_vae: np.ndarray,
    regions: list[dict[str, Any]],
    masks: np.ndarray,
    non_ui: np.ndarray,
    caps_ref_v0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Comprehensive Light-only effectiveness audit separating VAE reconstruction from diffusion modulation."""
    l_cur = (caps_cur == LIGHT) & non_ui
    n_l = int(l_cur.sum())
    a_nu = float(max(int(non_ui.sum()), 1))

    if n_l == 0:
        return {
            "L_px": 0, "L_frac": 0.0,
            "h_mean": float("nan"), "h_std": float("nan"),
            "h_p05": float("nan"), "h_p50": float("nan"), "h_p95": float("nan"),
            "abs_h_minus_1_mean": float("nan"),
            "vae_h_mean": float("nan"), "vae_abs_h_minus_1_mean": float("nan"),
            "h_diff_vs_vae_mean": float("nan"),
            "h_corr_with_vae": float("nan"),
            "rgb_mae_L_vs_T": float("nan"),
            "rgb_mae_vae_L_vs_T": float("nan"),
            "rgb_mae_L_vs_vae": float("nan"),
            "vae_explained_shift_ratio": float("nan"),
            "L_changed_ge1_frac": float("nan"),
            "L_changed_ge4_frac": float("nan"),
            "L_changed_ge8_frac": float("nan"),
            "new_L_px": 0, "new_L_h_mean": float("nan"), "new_L_mae_vs_T": float("nan"),
            "by_class": {},
        }

    h_c = ratios_cur[l_cur].astype(np.float64)
    h_v = ratios_vae[l_cur].astype(np.float64)
    p05, p50, p95 = np.percentile(h_c, [5.0, 50.0, 95.0])

    # Correlation between (h_cur - 1) and (h_vae - 1)
    dc = h_c - h_c.mean()
    dv = h_v - h_v.mean()
    den = math.sqrt(float(np.dot(dc, dc) * np.dot(dv, dv)))
    h_corr = float(np.clip(np.dot(dc, dv) / den, -1.0, 1.0)) if den > 1e-12 else float("nan")

    diff_t = np.abs(syn_cur[l_cur].astype(np.int16) - base_t[l_cur].astype(np.int16))
    diff_vae_t = np.abs(vae_only_comp[l_cur].astype(np.int16) - base_t[l_cur].astype(np.int16))
    diff_cur_vae = np.abs(syn_cur[l_cur].astype(np.int16) - vae_only_comp[l_cur].astype(np.int16))
    max_c_t = diff_t.max(axis=1)

    mae_t = float(diff_t.mean())
    mae_vt = float(diff_vae_t.mean())
    mae_cv = float(diff_cur_vae.mean())
    vae_expl = float(1.0 - mae_cv / max(mae_t, 1e-6))

    # New L (K_V0 -> L_cur)
    if caps_ref_v0 is not None:
        new_l = (caps_ref_v0 == KEEP) & l_cur
        new_l_px = int(new_l.sum())
        new_l_h = float(ratios_cur[new_l].mean()) if new_l_px else float("nan")
        new_l_mae = float(np.abs(syn_cur[new_l].astype(np.int16) - base_t[new_l].astype(np.int16)).mean()) if new_l_px else float("nan")
    else:
        new_l_px, new_l_h, new_l_mae = 0, float("nan"), float("nan")

    # Breakdown by semantic class inside L_cur
    class_masks: dict[str, np.ndarray] = {}
    for rr, mm in zip(regions, masks, strict=True):
        lbl = str(rr["semantic_label"])
        m_hit = l_cur & mm
        if m_hit.any():
            class_masks[lbl] = m_hit if lbl not in class_masks else (class_masks[lbl] | m_hit)
    by_class: dict[str, dict[str, Any]] = {}
    for lbl, cm in sorted(class_masks.items()):
        cpx = int(cm.sum())
        cd = np.abs(syn_cur[cm].astype(np.int16) - base_t[cm].astype(np.int16))
        by_class[lbl] = {
            "px": cpx,
            "h_mean": float(ratios_cur[cm].mean()),
            "abs_h_minus_1": float(np.abs(ratios_cur[cm] - 1.0).mean()),
            "mae_vs_T": float(cd.mean()),
            "changed_ge4_frac": float(np.count_nonzero(cd.max(axis=1) >= 4)) / float(cpx),
        }

    return {
        "L_px": n_l,
        "L_frac": float(n_l) / a_nu,
        "h_mean": float(h_c.mean()),
        "h_std": float(h_c.std()),
        "h_p05": float(p05),
        "h_p50": float(p50),
        "h_p95": float(p95),
        "abs_h_minus_1_mean": float(np.abs(h_c - 1.0).mean()),
        "vae_h_mean": float(h_v.mean()),
        "vae_abs_h_minus_1_mean": float(np.abs(h_v - 1.0).mean()),
        "h_diff_vs_vae_mean": float(np.abs(h_c - h_v).mean()),
        "h_corr_with_vae": h_corr,
        "rgb_mae_L_vs_T": mae_t,
        "rgb_mae_vae_L_vs_T": mae_vt,
        "rgb_mae_L_vs_vae": mae_cv,
        "vae_explained_shift_ratio": vae_expl,
        "L_changed_ge1_frac": float(np.count_nonzero(max_c_t >= 1)) / float(n_l),
        "L_changed_ge4_frac": float(np.count_nonzero(max_c_t >= 4)) / float(n_l),
        "L_changed_ge8_frac": float(np.count_nonzero(max_c_t >= 8)) / float(n_l),
        "new_L_px": new_l_px,
        "new_L_h_mean": new_l_h,
        "new_L_mae_vs_T": new_l_mae,
        "by_class": by_class,
    }


# ---------------------------------------------------------------------------
# Section 6A/6B: Physical Weather Fidelity, Preservation & Artifact Metrics
# ---------------------------------------------------------------------------


def _grid_seam_residual(syn_rgb: np.ndarray, base_t_rgb: np.ndarray, caps: np.ndarray, grid: int = 3) -> float:
    """Mean gradient discontinuity along 3x3 XAI grid lines touching Inpaint (`R`)."""
    h, w = caps.shape
    repaint = caps == INPAINT
    ys = _linear_luma(syn_rgb)
    yt = _linear_luma(base_t_rgb)
    diffs: list[np.ndarray] = []
    for k in range(1, grid):
        yc = k * h // grid
        if 0 < yc < h:
            active = repaint[yc - 1, :] | repaint[yc, :]
            if active.any():
                ds = np.abs(ys[yc, active] - ys[yc - 1, active])
                dt = np.abs(yt[yc, active] - yt[yc - 1, active])
                diffs.append(np.abs(ds - dt))
        xc = k * w // grid
        if 0 < xc < w:
            active = repaint[:, xc - 1] | repaint[:, xc]
            if active.any():
                ds = np.abs(ys[active, xc] - ys[active, xc - 1])
                dt = np.abs(yt[active, xc] - yt[active, xc - 1])
                diffs.append(np.abs(ds - dt))
    if not diffs:
        return float("nan")
    return float(np.concatenate(diffs).mean())


def compute_physical_weather_and_preservation(
    syn_rgb: np.ndarray,
    orig_x_rgb: np.ndarray,
    base_t_rgb: np.ndarray,
    caps: np.ndarray,
    sky_mask: np.ndarray,
    road_mask: np.ndarray,
    non_ui: np.ndarray,
    condition: str,
    eval_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute condition-specific physical weather fidelity metrics (A/B/C/D)
    plus shared preservation/artifact diagnostics (all strictly deterministic CPU).
    """
    nu = np.asarray(non_ui, dtype=bool)
    sky_m = np.asarray(sky_mask, dtype=bool) & nu
    fg_m = (~sky_m) & nu
    road_m = np.asarray(road_mask, dtype=bool) & nu
    edit_m = (caps != KEEP) & nu

    lab_syn = rgb_to_lab(syn_rgb)
    lab_t = rgb_to_lab(base_t_rgb)
    L_s, a_s, b_s = lab_syn[..., 0], lab_syn[..., 1], lab_syn[..., 2]
    L_t, a_t, b_t = lab_t[..., 0], lab_t[..., 1], lab_t[..., 2]
    C_s = np.hypot(a_s, b_s)

    out: dict[str, Any] = {
        "highpass_corr_non_ui_X": _highpass_corr(syn_rgb, orig_x_rgb, nu),
        "highpass_corr_editable_T": _highpass_corr(syn_rgb, base_t_rgb, edit_m),
        "grid_seam_residual": _grid_seam_residual(syn_rgb, base_t_rgb, caps, grid=3),
        "boundary_halo_score": _zone_boundary_jump(syn_rgb, base_t_rgb, edit_m, nu),
        "fg_shadow_contrast_L": _shadow_contrast_p90_p10(L_s, fg_m),
        "fg_shadow_contrast_delta_T": _shadow_contrast_p90_p10(L_s, fg_m) - _shadow_contrast_p90_p10(L_t, fg_m),
        "sky_fg_L_gap": float(abs(float(L_s[sky_m].mean()) - float(L_s[fg_m].mean()))) if (sky_m.any() and fg_m.any()) else float("nan"),
        "sky_fg_b_gap": float(abs(float(b_s[sky_m].mean()) - float(b_s[fg_m].mean()))) if (sky_m.any() and fg_m.any()) else float("nan"),
    }

    # Condition A — Overcast metrics (locked Round 8.1 definitions)
    oc = eval_cfg["overcast_cielab"]
    if sky_m.any():
        out["A_blue_sky_frac"] = float(((b_s[sky_m] <= float(oc["blue_sky_b_max"])) & (C_s[sky_m] >= float(oc["blue_sky_chroma_min"]))).mean())
        out["A_cloud_coverage_proxy"] = float(((C_s[sky_m] <= float(oc["cloud_chroma_max"])) & (b_s[sky_m] >= float(oc["cloud_b_min"]))).mean())
        gx, gy = np.gradient(L_s)
        out["A_cloud_structure"] = float(np.hypot(gx, gy)[sky_m].mean())
    else:
        out["A_blue_sky_frac"] = out["A_cloud_coverage_proxy"] = out["A_cloud_structure"] = float("nan")

    # Condition B — Light Rain road texture, chroma drift & boundary metrics (locked Round 9.1 definitions)
    if road_m.any():
        ys = _linear_luma(syn_rgb)
        yt = _linear_luma(base_t_rgb)
        lap_s = float(np.abs(laplace(ys))[road_m].mean())
        lap_t = float(np.abs(laplace(yt))[road_m].mean())
        out["B_road_lap_ratio"] = lap_s / max(lap_t, 1e-6)
        out["B_road_chroma_drift"] = float(np.hypot(a_s[road_m] - a_t[road_m], b_s[road_m] - b_t[road_m]).mean())
        out["B_road_boundary_jump"] = _zone_boundary_jump(syn_rgb, base_t_rgb, road_m, nu)
        out["B_road_luma_ratio"] = float((ys[road_m].mean() + 1e-6) / (yt[road_m].mean() + 1e-6))
    else:
        out["B_road_lap_ratio"] = out["B_road_chroma_drift"] = out["B_road_boundary_jump"] = out["B_road_luma_ratio"] = float("nan")

    # Condition C — Twilight CIELAB metrics (locked Round 7 definitions)
    tc = eval_cfg["twilight_cielab"]
    if sky_m.any():
        out["C_sky_b_mean"] = float(b_s[sky_m].mean())
        warm = (b_s[sky_m] >= float(tc["warm_b_min"])) & (L_s[sky_m] >= float(tc["warm_L_min"]))
        cool = b_s[sky_m] <= float(tc["cool_b_max"])
        out["C_sky_warm_frac"] = float(warm.mean())
        out["C_sky_warm_cool_contrast"] = float(np.percentile(b_s[sky_m], 90.0) - np.percentile(b_s[sky_m], 10.0))
        out["C_sky_oversat_frac"] = float((C_s[sky_m] >= float(tc["oversat_chroma_min"])).mean())
        out["C_sky_orange_cast_frac"] = float(((a_s[sky_m] >= float(tc["orange_cast_a_min"])) & (b_s[sky_m] >= float(tc["orange_cast_b_min"]))).mean())
    else:
        out["C_sky_b_mean"] = out["C_sky_warm_frac"] = out["C_sky_warm_cool_contrast"] = float("nan")
        out["C_sky_oversat_frac"] = out["C_sky_orange_cast_frac"] = float("nan")

    # Condition D — Night foreground luminance, contrast & shadow consistency
    y_syn = _linear_luma(syn_rgb)
    out["D_fg_luma_lin_mean"] = float(y_syn[fg_m].mean()) if fg_m.any() else float("nan")
    out["D_fg_L_mean"] = float(L_s[fg_m].mean()) if fg_m.any() else float("nan")
    out["D_dark_clip_frac"] = float((syn_rgb[fg_m].max(axis=1) <= 2).mean()) if fg_m.any() else float("nan")
    out["D_sky_fg_luma_ratio"] = float((y_syn[sky_m].mean() + 1e-6) / (y_syn[fg_m].mean() + 1e-6)) if (sky_m.any() and fg_m.any()) else float("nan")

    return out


# ---------------------------------------------------------------------------
# Section 8: Factorial 2x2 Interaction = (V3 - V2) - (V1 - V0)
# ---------------------------------------------------------------------------


def compute_factorial_interaction(
    v0_vals: list[float] | np.ndarray,
    v1_vals: list[float] | np.ndarray,
    v2_vals: list[float] | np.ndarray,
    v3_vals: list[float] | np.ndarray,
    *,
    bootstrap_resamples: int = 10000,
    permutation_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact source-level 2x2 factorial interaction `(V3 - V2) - (V1 - V0)`
    using paired bootstrap CI and sign-flip permutation test against 0.
    """
    a0 = np.asarray(v0_vals, dtype=np.float64)
    a1 = np.asarray(v1_vals, dtype=np.float64)
    a2 = np.asarray(v2_vals, dtype=np.float64)
    a3 = np.asarray(v3_vals, dtype=np.float64)
    valid = np.isfinite(a0) & np.isfinite(a1) & np.isfinite(a2) & np.isfinite(a3)
    if not valid.any():
        return {"n": 0, "delta_mean": float("nan"), "p_perm": float("nan")}
    d_hybrid = a3[valid] - a2[valid]
    d_orig = a1[valid] - a0[valid]
    return paired_source_comparison(
        d_hybrid,
        d_orig,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        seed=seed,
    )
