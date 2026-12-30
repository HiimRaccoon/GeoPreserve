"""Experimental Phase 5 Round 11.9 — Independent Evidence Audit & Acceptance Reassessment Library.

Read-only scientific audit utilities for Round 11.8 artifacts:
- Production vs candidate critical-group safety transition matrices & failure attribution.
- Exact source-clustered and country-clustered bootstrap CIs (seed=118042, B=10,000)
  for HT-ratio and unweighted recall, point & source ESS, Top-1/Top-5 weight share, LOSO.
- Blind dual-adjudicator reconciliation & Pass-1 / Pass-2 / Adjudicated / Ambiguous bounds.
- Original text T1 mask extraction fix & vacuous-empty-mask invariant detector.
- Corrected 5-way XAI controlled-replay attribution (separating numeric delta vs actual
  permission flip and flagging invalid control-offset geometry reuse).
- Strict pre-registered acceptance matrix re-evaluation (9 hard gates + 6 research targets).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

import numpy as np
from scipy import ndimage, stats

from geocera.experimental.round11_6 import circular_dilate, core_t1_radius

R11_9_SEED = 118042
R11_9_BOOTSTRAPS = 10_000

# Exact semantic groups matching configs/round11_8_validation.json
POS_MARKING_LABELS = frozenset({
    "TRUE_WHITE_MARKING",
    "TRUE_YELLOW_MARKING",
    "TRUE_WIDE_PAINT",
    "TRUE_LOW_SAT_COLORED_PAINT",
    "TRUE_FADED_MARKING",
    "TRUE_CURB_PAINT",
    "TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL",
})
POS_THIN_LABELS = frozenset({"TRUE_OVERHEAD_CABLE_OR_THIN"})
POS_TEXT_LABELS = frozenset({"TRUE_PHYSICAL_TEXT"})
POS_VEHICLE_PERSON_LABELS = frozenset({"TRUE_VEHICLE_OR_PERSON"})
POS_NAV_UI_LABELS = frozenset({"NAV_UI_ARROW_OR_CHEVRON", "NAV_UI_CROSSHAIR_X_OR_OVAL"})
POS_OTHER_UI_LABELS = frozenset({"OTHER_UI"})
POS_OTHER_PROTECTED_LABELS = frozenset({"OTHER_PROTECTED"})
NEG_BACKGROUND_LABELS = frozenset({
    "ASPHALT",
    "CONCRETE_OR_CURB",
    "GRAVEL",
    "COBBLESTONE",
    "SUNLIGHT",
    "TREE_SHADOW",
    "SKY_OR_CLOUD",
    "BUILDING_EDGE_OR_WALL",
    "VEGETATION_OR_TERRAIN",
    "INDOOR_OR_COVERED_SURFACE",
})

CRITICAL_GEO_LABELS = (
    POS_MARKING_LABELS
    | POS_THIN_LABELS
    | POS_TEXT_LABELS
    | POS_VEHICLE_PERSON_LABELS
    | POS_NAV_UI_LABELS
    | POS_OTHER_UI_LABELS
    | POS_OTHER_PROTECTED_LABELS
)

SEMANTIC_AUDIT_GROUPS: dict[str, frozenset[str]] = {
    "marking": POS_MARKING_LABELS,
    "vehicle_person": POS_VEHICLE_PERSON_LABELS,
    "thin": POS_THIN_LABELS,
    "physical_text": POS_TEXT_LABELS,
    "navigation_ui": POS_NAV_UI_LABELS,
    "other_ui": POS_OTHER_UI_LABELS,
    "other_protected": POS_OTHER_PROTECTED_LABELS,
    "all_ui": POS_NAV_UI_LABELS | POS_OTHER_UI_LABELS,
    "all_critical": CRITICAL_GEO_LABELS,
}

# GroundingDINO T1 prompt tokens from configs/base.json:64:
# "traffic sign. street sign. bollard. utility pole. license plate. traffic light. written text. shop sign."
T1_TEXT_AND_SIGN_TOKENS = ("written text", "shop sign", "street sign", "traffic sign", "billboard", "text", "sign", "banner", "plate")
T1_WRITTEN_TEXT_ONLY_TOKENS = ("written text", "text")


def semantic_group_of_label(label: str) -> str:
    """Map a fine_label into its canonical semantic group."""
    lbl = str(label).strip()
    if lbl in POS_MARKING_LABELS:
        return "marking"
    if lbl in POS_VEHICLE_PERSON_LABELS:
        return "vehicle_person"
    if lbl in POS_THIN_LABELS:
        return "thin"
    if lbl in POS_TEXT_LABELS:
        return "physical_text"
    if lbl in POS_NAV_UI_LABELS:
        return "navigation_ui"
    if lbl in POS_OTHER_UI_LABELS:
        return "other_ui"
    if lbl in POS_OTHER_PROTECTED_LABELS:
        return "other_protected"
    if lbl in NEG_BACKGROUND_LABELS:
        return "background"
    return "ambiguous"


# ---------------------------------------------------------------------------
# 1. Fixed Original Text T1 Diagnostic Extraction & Vacuous-Mask Guard
# ---------------------------------------------------------------------------


def extract_original_text_t1_mask(
    s1_rows: list[dict[str, Any]],
    s1_masks: list[np.ndarray] | np.ndarray,
    u_guard: np.ndarray,
    *,
    include_signs_and_plates: bool = True,
) -> dict[str, Any]:
    """Correctly extract original Stage 1 T1 text/sign protection mask from GroundingDINO rows.

    Fixes the Round 11.8 measurement bug (`scripts/refinement_round11_8.py:259`), which checked
    `lbl in {"text", "sign", "street_sign", "traffic_sign", "billboard"}` with underscores and
    therefore matched ZERO detections against space-separated GroundingDINO T1 labels
    (`"written text"`, `"shop sign"`, `"street sign"`, `"traffic sign"`, `"license plate"`).
    """
    u = np.asarray(u_guard, dtype=bool)
    h, w = u.shape[:2]
    non_u = ~u
    r_t1 = core_t1_radius((h, w))

    raw_written_text = np.zeros((h, w), dtype=bool)
    raw_text_and_signs = np.zeros((h, w), dtype=bool)
    matched_labels: Counter[str] = Counter()

    for row, mask in zip(s1_rows, s1_masks, strict=True):
        tier = str(row.get("tier", ""))
        if tier != "T1":
            continue
        lbl = str(row.get("semantic_label", "")).strip().lower()
        # Normalize underscores/hyphens to spaces for robust matching across schemas
        lbl_norm = lbl.replace("_", " ").replace("-", " ")
        m = np.asarray(mask, dtype=bool)
        if any(tok in lbl_norm for tok in T1_WRITTEN_TEXT_ONLY_TOKENS):
            raw_written_text |= m
            matched_labels[f"written_text:{lbl}"] += 1
        if any(tok in lbl_norm for tok in T1_TEXT_AND_SIGN_TOKENS):
            raw_text_and_signs |= m
            matched_labels[f"text_or_sign:{lbl}"] += 1

    dil_written = circular_dilate(raw_written_text, r_t1) & non_u if raw_written_text.any() else np.zeros((h, w), dtype=bool)
    dil_all = circular_dilate(raw_text_and_signs, r_t1) & non_u if raw_text_and_signs.any() else np.zeros((h, w), dtype=bool)
    selected = dil_all if include_signs_and_plates else dil_written

    return {
        "mask_selected": selected,
        "mask_text_and_signs": dil_all,
        "mask_written_text_only": dil_written,
        "selected_px": int(selected.sum()),
        "text_and_signs_px": int(dil_all.sum()),
        "written_text_only_px": int(dil_written.sum()),
        "matched_labels": dict(sorted(matched_labels.items())),
        "r_t1": r_t1,
    }


def evaluate_text_invariant_non_vacuous(
    mask_text_orig: np.ndarray,
    caps_final: np.ndarray,
    u_guard: np.ndarray,
    *,
    keep_value: int = 0,
) -> dict[str, Any]:
    """Audit text-mask preservation while NEVER treating zero-loss on an empty mask as proven PASS."""
    mt = np.asarray(mask_text_orig, dtype=bool) & (~np.asarray(u_guard, dtype=bool))
    n_px = int(mt.sum())
    if n_px == 0:
        return {
            "mask_px": 0,
            "loss_px": 0,
            "status": "VACUOUS_EMPTY_MASK",
            "valid_evidence": False,
        }
    loss = int((mt & (np.asarray(caps_final) != keep_value)).sum())
    return {
        "mask_px": n_px,
        "loss_px": loss,
        "status": "PASS_NON_VACUOUS" if loss == 0 else "FAIL_PROTECTION_LOSS",
        "valid_evidence": True,
    }


# ---------------------------------------------------------------------------
# 2. Corrected 5-Way XAI Controlled Replay Attribution
# ---------------------------------------------------------------------------


def classify_replay_attribution(
    u_orig: float | None,
    u_frozen: float | None,
    u_new: float | None,
    perm_orig: str,
    perm_frozen: str,
    perm_new: str,
    *,
    iou: float | None = None,
    orig_area_px: int | None = None,
    new_area_px: int | None = None,
    tie_rel_tol: float = 0.05,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Corrected 5-way attribution for controlled frozen-control XAI replay.

    Fixes Round 11.7/11.8 bug where `abs(d_geom) >= abs(d_ctrl)` misclassified
    zero-effect rows (`d_geom == 0, d_ctrl == 0`) as `geometry` and conflated
    numeric score shifts with actual permission flips.
    """
    valid_u = (
        u_orig is not None
        and u_frozen is not None
        and u_new is not None
        and math.isfinite(float(u_orig))
        and math.isfinite(float(u_frozen))
        and math.isfinite(float(u_new))
    )
    if not valid_u:
        d_tot = d_geom = d_ctrl = float("nan")
        numeric_driver = "missing_invalid_u"
    else:
        u0, ufc, u1 = float(u_orig), float(u_frozen), float(u_new)
        d_tot = u1 - u0
        d_geom = ufc - u0
        d_ctrl = u1 - ufc
        ag, ac = abs(d_geom), abs(d_ctrl)
        mx = max(ag, ac)
        if mx <= eps:
            numeric_driver = "no_effect"
        elif abs(ag - ac) <= tie_rel_tol * mx:
            numeric_driver = "mixed_tie"
        elif ag > ac:
            numeric_driver = "geometry_dominant"
        else:
            numeric_driver = "control_dominant"

    p0 = str(perm_orig).strip().lower()
    pfc = str(perm_frozen).strip().lower()
    p1 = str(perm_new).strip().lower()
    actual_flip = p0 != p1
    if not valid_u:
        perm_driver = "flip_under_missing_u" if actual_flip else "no_perm_flip_missing_u"
    elif not actual_flip:
        perm_driver = "no_perm_flip" if p0 == pfc else "transient_flip_cancelled"
    else:
        if p0 != pfc and pfc == p1:
            perm_driver = "flip_by_geometry_only"
        elif p0 == pfc and pfc != p1:
            perm_driver = "flip_by_control_only"
        elif p0 != pfc and pfc != p1:
            perm_driver = "flip_both_stages"
        else:
            perm_driver = "flip_other"

    # Flag control-offset validity risk when replaying I0 offsets onto strongly reshaped M_new
    area_ratio = float("nan")
    if orig_area_px and new_area_px and orig_area_px > 0 and new_area_px > 0:
        area_ratio = float(new_area_px) / float(orig_area_px)
    offset_validity_risk = False
    risk_reasons: list[str] = []
    if iou is not None and math.isfinite(float(iou)) and float(iou) < 0.50:
        offset_validity_risk = True
        risk_reasons.append(f"low_mask_iou={float(iou):.3f}")
    if math.isfinite(area_ratio) and (area_ratio > 2.0 or area_ratio < 0.5):
        offset_validity_risk = True
        risk_reasons.append(f"area_ratio={area_ratio:.2f}x")
    if valid_u and abs(d_geom) > 5.0 and abs(d_ctrl) > 5.0 and (d_geom * d_ctrl < 0):
        offset_validity_risk = True
        risk_reasons.append("large_opposite_sign_cancellation")

    return {
        "delta_total": round(d_tot, 5) if math.isfinite(d_tot) else "",
        "delta_geometry_only": round(d_geom, 5) if math.isfinite(d_geom) else "",
        "delta_control_realization_only": round(d_ctrl, 5) if math.isfinite(d_ctrl) else "",
        "numeric_driver": numeric_driver,
        "actual_permission_flip": actual_flip,
        "permission_flip_driver": perm_driver,
        "area_ratio_new_over_orig": round(area_ratio, 4) if math.isfinite(area_ratio) else "",
        "offset_replay_validity_risk": offset_validity_risk,
        "offset_risk_reasons": ";".join(risk_reasons),
    }


# ---------------------------------------------------------------------------
# 3. Statistical Uncertainty: Source- & Country-Clustered Bootstrap, ESS, LOSO
# ---------------------------------------------------------------------------


def clopper_pearson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson confidence interval for k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def clopper_pearson_upper_95(k: int, n: int) -> float:
    """Exact one-sided 95% upper confidence bound for k/n."""
    if n <= 0 or k >= n:
        return 1.0
    return float(stats.beta.ppf(0.95, k + 1, n - k))


def _ratio_from_source_arrays(tp_arr: np.ndarray, den_arr: np.ndarray) -> float:
    d = float(den_arr.sum())
    return float(tp_arr.sum()) / d if d > 0 else float("nan")


def compute_group_recall_and_uncertainty(
    points: list[dict[str, Any]],
    variant_a: str,
    variant_b: str,
    pos_labels: set[str] | frozenset[str],
    *,
    label_key: str = "fine_label",
    weighted: bool = True,
    n_boot: int = R11_9_BOOTSTRAPS,
    seed: int = R11_9_SEED,
    country_by_sid: dict[str, str] | None = None,
    all_source_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact HT-ratio or unweighted recall, paired delta, point/source ESS,
    Top-1/Top-5 source weight shares, LOSO bounds, and paired source-clustered &
    country-clustered bootstrap 95% CIs (seed=118042, B=10,000).

    When `all_source_ids` is provided (e.g. all 160 validation sources), cluster resampling
    draws across ALL 160 independent sampled sources (including sources with 0 positive
    points in this group), which is the exact Horvitz-Thompson ratio-estimator cluster
    bootstrap variance under source-level sampling!
    """
    key_a = f"{variant_a}_cap"
    key_b = f"{variant_b}_cap"

    pt_weights: list[float] = []
    tp_a_by_src: dict[str, float] = defaultdict(float)
    tp_b_by_src: dict[str, float] = defaultdict(float)
    den_by_src: dict[str, float] = defaultdict(float)
    cnt_by_src: Counter[str] = Counter()

    for p in points:
        lbl = str(p.get(label_key, "")).strip()
        if lbl not in pos_labels:
            continue
        sid = str(p["sample_id"])
        w_str = str(p.get("point_pixel_weight", "")).strip()
        w = float(w_str) if (weighted and w_str != "") else 1.0
        pt_weights.append(w)
        den_by_src[sid] += w
        cnt_by_src[sid] += 1
        if str(p.get(key_a, "")).strip().upper() == "KEEP":
            tp_a_by_src[sid] += w
        if str(p.get(key_b, "")).strip().upper() == "KEEP":
            tp_b_by_src[sid] += w

    pos_sids = sorted(den_by_src.keys())
    n_pos_pts = len(pt_weights)
    n_pos_srcs = len(pos_sids)

    if n_pos_pts == 0:
        return {
            "n_pos_pts": 0, "n_pos_sources": 0,
            "recall_a": "", "recall_b": "", "delta_a_minus_b": "",
            "point_ess": 0.0, "source_ess": 0.0,
            "top1_source": "", "top1_weight_share": "", "top5_weight_share": "",
            "src_boot_ci95_lo": "", "src_boot_ci95_hi": "",
            "src_boot_rec_a_ci95_lo": "", "src_boot_rec_a_ci95_hi": "",
            "country_boot_ci95_lo": "", "country_boot_ci95_hi": "",
            "loso_delta_min": "", "loso_delta_max": "",
            "loso_rec_a_min": "", "loso_rec_a_max": "",
            "boot_valid_draws": 0,
        }

    w_pt_arr = np.asarray(pt_weights, dtype=np.float64)
    pt_ess = float((w_pt_arr.sum() ** 2) / max(float((w_pt_arr ** 2).sum()), 1e-12))

    src_w_sorted = sorted(den_by_src.items(), key=lambda kv: -kv[1])
    src_w_arr = np.asarray([w for _, w in src_w_sorted], dtype=np.float64)
    tot_w = float(src_w_arr.sum())
    src_ess = float((tot_w ** 2) / max(float((src_w_arr ** 2).sum()), 1e-12))
    top1_src, top1_w = src_w_sorted[0]
    top1_share = top1_w / max(tot_w, 1e-12)
    top5_share = float(sum(w for _, w in src_w_sorted[:5])) / max(tot_w, 1e-12)

    tot_tp_a = float(sum(tp_a_by_src.values()))
    tot_tp_b = float(sum(tp_b_by_src.values()))
    rec_a = tot_tp_a / tot_w
    rec_b = tot_tp_b / tot_w
    delta = rec_a - rec_b

    # Leave-one-source-out (LOSO)
    loso_ra: list[float] = []
    loso_d: list[float] = []
    for drop_s in pos_sids:
        rem_d = tot_w - den_by_src[drop_s]
        if rem_d > 0:
            ra_d = (tot_tp_a - tp_a_by_src[drop_s]) / rem_d
            rb_d = (tot_tp_b - tp_b_by_src[drop_s]) / rem_d
            loso_ra.append(ra_d)
            loso_d.append(ra_d - rb_d)

    # Paired source-clustered bootstrap (resampling across full cluster frame when supplied!)
    frame_sids = sorted(all_source_ids) if all_source_ids else pos_sids
    n_fr = len(frame_sids)
    a_vec = np.asarray([tp_a_by_src.get(s, 0.0) for s in frame_sids], dtype=np.float64)
    b_vec = np.asarray([tp_b_by_src.get(s, 0.0) for s in frame_sids], dtype=np.float64)
    d_vec = np.asarray([den_by_src.get(s, 0.0) for s in frame_sids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fr, size=(n_boot, n_fr))
    boot_den = d_vec[idx].sum(axis=1)
    valid_m = boot_den > 0
    boot_ra = a_vec[idx][valid_m].sum(axis=1) / boot_den[valid_m]
    boot_rb = b_vec[idx][valid_m].sum(axis=1) / boot_den[valid_m]
    boot_delta = boot_ra - boot_rb

    if boot_delta.size >= 10:
        d_lo, d_hi = np.percentile(boot_delta, [2.5, 97.5])
        ra_lo, ra_hi = np.percentile(boot_ra, [2.5, 97.5])
    else:
        d_lo = d_hi = ra_lo = ra_hi = float("nan")

    # Country-clustered bootstrap sensitivity
    c_lo = c_hi = float("nan")
    if country_by_sid:
        c_tp_a: dict[str, float] = defaultdict(float)
        c_tp_b: dict[str, float] = defaultdict(float)
        c_den: dict[str, float] = defaultdict(float)
        all_c = sorted({country_by_sid[s] for s in frame_sids if s in country_by_sid})
        for s in frame_sids:
            c = country_by_sid.get(s)
            if c is None:
                continue
            c_tp_a[c] += tp_a_by_src.get(s, 0.0)
            c_tp_b[c] += tp_b_by_src.get(s, 0.0)
            c_den[c] += den_by_src.get(s, 0.0)
        if len(all_c) >= 2:
            ca_v = np.asarray([c_tp_a[c] for c in all_c], dtype=np.float64)
            cb_v = np.asarray([c_tp_b[c] for c in all_c], dtype=np.float64)
            cd_v = np.asarray([c_den[c] for c in all_c], dtype=np.float64)
            rng_c = np.random.default_rng(seed)
            cidx = rng_c.integers(0, len(all_c), size=(n_boot, len(all_c)))
            cden = cd_v[cidx].sum(axis=1)
            cvm = cden > 0
            if int(cvm.sum()) >= 10:
                cdel = (ca_v[cidx][cvm].sum(axis=1) - cb_v[cidx][cvm].sum(axis=1)) / cden[cvm]
                c_lo, c_hi = np.percentile(cdel, [2.5, 97.5])

    def _r(v: float) -> float | str:
        return round(float(v), 6) if math.isfinite(float(v)) else ""

    return {
        "n_pos_pts": n_pos_pts,
        "n_pos_sources": n_pos_srcs,
        "recall_a": _r(rec_a),
        "recall_b": _r(rec_b),
        "delta_a_minus_b": _r(delta),
        "point_ess": round(pt_ess, 2),
        "source_ess": round(src_ess, 2),
        "top1_source": top1_src,
        "top1_weight_share": _r(top1_share),
        "top5_weight_share": _r(top5_share),
        "src_boot_ci95_lo": _r(d_lo),
        "src_boot_ci95_hi": _r(d_hi),
        "src_boot_rec_a_ci95_lo": _r(ra_lo),
        "src_boot_rec_a_ci95_hi": _r(ra_hi),
        "country_boot_ci95_lo": _r(c_lo),
        "country_boot_ci95_hi": _r(c_hi),
        "loso_delta_min": _r(min(loso_d)) if loso_d else "",
        "loso_delta_max": _r(max(loso_d)) if loso_d else "",
        "loso_rec_a_min": _r(min(loso_ra)) if loso_ra else "",
        "loso_rec_a_max": _r(max(loso_ra)) if loso_ra else "",
        "boot_valid_draws": int(valid_m.sum()),
    }


# ---------------------------------------------------------------------------
# 4. Transition Matrices & Blind Dual-Adjudicator Reconciliation
# ---------------------------------------------------------------------------


def compute_transition_matrix(
    points: list[dict[str, Any]],
    base_variant: str,
    target_variant: str,
    pos_labels: set[str] | frozenset[str],
    *,
    label_key: str = "fine_label",
    weighted: bool = False,
) -> dict[str, Any]:
    """Full 3x3 permission transition matrix (KEEP/LIGHT/INPAINT) + regression/recovery source counts."""
    kb = f"{base_variant}_cap"
    kt = f"{target_variant}_cap"
    caps = ("KEEP", "LIGHT", "INPAINT")
    mat: dict[tuple[str, str], float] = {(a, b): 0.0 for a in caps for b in caps}
    srcs_by_trans: dict[tuple[str, str], set[str]] = defaultdict(set)
    n_pts = 0
    for p in points:
        if str(p.get(label_key, "")).strip() not in pos_labels:
            continue
        n_pts += 1
        ca = str(p[kb]).strip().upper()
        cb = str(p[kt]).strip().upper()
        w_str = str(p.get("point_pixel_weight", "")).strip()
        w = float(w_str) if (weighted and w_str != "") else 1.0
        mat[(ca, cb)] += w
        srcs_by_trans[(ca, cb)].add(str(p["sample_id"]))

    reg_srcs = srcs_by_trans[("KEEP", "LIGHT")] | srcs_by_trans[("KEEP", "INPAINT")] | srcs_by_trans[("LIGHT", "INPAINT")]
    inp_reg_srcs = srcs_by_trans[("KEEP", "INPAINT")] | srcs_by_trans[("LIGHT", "INPAINT")]
    rec_srcs = srcs_by_trans[("LIGHT", "KEEP")] | srcs_by_trans[("INPAINT", "KEEP")]

    out: dict[str, Any] = {
        "n_pts": n_pts,
        "K_to_K": round(mat[("KEEP", "KEEP")], 2),
        "K_to_L": round(mat[("KEEP", "LIGHT")], 2),
        "K_to_R": round(mat[("KEEP", "INPAINT")], 2),
        "L_to_K": round(mat[("LIGHT", "KEEP")], 2),
        "L_to_L": round(mat[("LIGHT", "LIGHT")], 2),
        "L_to_R": round(mat[("LIGHT", "INPAINT")], 2),
        "R_to_K": round(mat[("INPAINT", "KEEP")], 2),
        "R_to_L": round(mat[("INPAINT", "LIGHT")], 2),
        "R_to_R": round(mat[("INPAINT", "INPAINT")], 2),
        "n_reg_total": round(mat[("KEEP", "LIGHT")] + mat[("KEEP", "INPAINT")] + mat[("LIGHT", "INPAINT")], 2),
        "n_reg_sources": len(reg_srcs),
        "n_k2l_sources": len(srcs_by_trans[("KEEP", "LIGHT")]),
        "n_k2r_sources": len(srcs_by_trans[("KEEP", "INPAINT")]),
        "n_inpaint_reg_sources": len(inp_reg_srcs),
        "n_rec_to_K": round(mat[("LIGHT", "KEEP")] + mat[("INPAINT", "KEEP")], 2),
        "n_rec_sources": len(rec_srcs),
    }
    return out


def reconcile_dual_adjudication(
    alpha_label: str,
    alpha_conf: str,
    beta_label: str,
    beta_conf: str,
) -> dict[str, Any]:
    """Strictly conservative reconciliation between two independent blind adjudicators.

    Never forces certainty: any group disagreement, LOW confidence, or AMBIGUOUS vote
    routes the point to `AMBIGUOUS_FOR_HUMAN_REVIEW`.
    """
    al = str(alpha_label).strip()
    bl = str(beta_label).strip()
    ac = str(alpha_conf).strip().upper()
    bc = str(beta_conf).strip().upper()
    ag = semantic_group_of_label(al)
    bg = semantic_group_of_label(bl)

    if al == "AMBIGUOUS" or bl == "AMBIGUOUS" or ac == "LOW" or bc == "LOW":
        return {
            "adjudicated_label": "AMBIGUOUS",
            "adjudicated_group": "ambiguous",
            "adjudication_status": "AMBIGUOUS_FOR_HUMAN_REVIEW",
            "needs_human_review": True,
            "reason": "explicit_ambiguous_or_low_confidence",
        }
    if al == bl:
        return {
            "adjudicated_label": al,
            "adjudicated_group": ag,
            "adjudication_status": "CONFIRMED_EXACT",
            "needs_human_review": False,
            "reason": "dual_exact_agreement",
        }
    if ag == bg and ag != "ambiguous":
        # Same semantic group (e.g., both marking subtypes or both background subtypes)
        chosen = al if (ac == "HIGH" and bc != "HIGH") else (bl if (bc == "HIGH" and ac != "HIGH") else al)
        return {
            "adjudicated_label": chosen,
            "adjudicated_group": ag,
            "adjudication_status": "CONFIRMED_GROUP",
            "needs_human_review": False,
            "reason": f"dual_group_agreement:{ag}",
        }
    return {
        "adjudicated_label": "AMBIGUOUS",
        "adjudicated_group": "ambiguous",
        "adjudication_status": "AMBIGUOUS_FOR_HUMAN_REVIEW",
        "needs_human_review": True,
        "reason": f"dual_group_disagreement:{ag}_vs_{bg}",
    }
