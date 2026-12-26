"""Unit tests for Phase 5 Round 11.0 (Soft Keep Feasibility & Counterfactual Photometric Audit)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from geocera.experimental.round10_2 import (
    STREETCLIP_DEFAULT_MEAN,
    STREETCLIP_DEFAULT_STD,
    aggregate_multicrop_embeddings,
    preprocess_p3_multicrop,
)
from geocera.experimental.round11_0 import (
    E1_CAUSE_ORDER,
    active_p3_crops_for_mask,
    apply_exposure_intervention,
    apply_light_only_on_domain,
    apply_physical_relighting_probe,
    apply_uniform_matched_exposure,
    classify_quadrant,
    compute_ccr_and_edge_cues,
    compute_ccr_edge_map,
    compute_photometric_evidence,
    compute_structural_photometric_metrics,
    decompose_keep_masks,
    detect_paired_lit_shade_surfaces,
    harris_zncc_correspondence,
    holm_bonferroni,
    load_round11_0_config,
    paired_source_inference,
)
from geocera.generation.color import linear, rgb_bytes
from geocera.generation.policy import INPAINT, KEEP, LIGHT, permissions
from geocera.models.preprocess import PreprocessSpec


def _cfg() -> dict:
    return load_round11_0_config(Path("configs/round11_0_experimental.json"))


def test_e1_exact_disjoint_keep_decomposition_and_unknown_taxonomy():
    h, w = 40, 60
    ui = np.zeros((h, w), dtype=bool)
    ui[0:5, 0:5] = True

    prot_seg = np.zeros((h, w), dtype=bool)
    prot_seg[0:8, 2:10] = True  # overlaps UI!

    # Stage 1 raw masks
    m_car = np.zeros((h, w), dtype=bool); m_car[6:14, 6:18] = True  # overlaps T1!
    m_unk = np.zeros((h, w), dtype=bool); m_unk[12:20, 4:14] = True  # unknown:building house
    m_mtn = np.zeros((h, w), dtype=bool); m_mtn[10:22, 16:30] = True  # mountain -> K_semantic
    m_bld = np.zeros((h, w), dtype=bool); m_bld[22:36, 4:24] = True
    m_sky = np.zeros((h, w), dtype=bool); m_sky[0:10, 35:58] = True
    m_rd = np.zeros((h, w), dtype=bool); m_rd[26:38, 20:50] = True  # overlaps m_bld at [26:36, 20:24]

    s1_rows = [
        {"region_id": "r0", "tier": "T1", "semantic_label": "street sign", "box_xyxy": [2, 0, 10, 8], "detector_score": 0.9},
        {"region_id": "r1", "tier": "T2", "semantic_label": "car", "box_xyxy": [6, 6, 18, 14], "detector_score": 0.85},
        {"region_id": "r2", "tier": "T2", "semantic_label": "unknown:building house", "box_xyxy": [4, 12, 14, 20], "detector_score": 0.8},
        {"region_id": "r3", "tier": "T2", "semantic_label": "mountain", "box_xyxy": [16, 10, 30, 22], "detector_score": 0.75},
        {"region_id": "r4", "tier": "T2", "semantic_label": "building", "box_xyxy": [4, 22, 24, 36], "detector_score": 0.7},
        {"region_id": "r5", "tier": "T3", "semantic_label": "sky", "box_xyxy": [35, 0, 58, 10], "detector_score": 0.9},
        {"region_id": "r6", "tier": "T2", "semantic_label": "road", "box_xyxy": [20, 26, 50, 38], "detector_score": 0.8},
    ]
    s1_masks = np.stack([prot_seg, m_car, m_unk, m_mtn, m_bld, m_sky, m_rd])

    # Stage 2 trimmed masks (non-blocked)
    blocked = ui | prot_seg | m_car | m_unk | m_mtn
    s2_m_bld = m_bld & (~blocked)
    s2_m_sky = m_sky & (~blocked)
    s2_m_rd = m_rd & (~blocked)
    s2_rows = [
        {
            "region_id": "r4", "parent_region_id": "r4", "semantic_label": "building", "detector_score": 0.7,
            "B3": {"u": 1.8, "na_reason": None},
            "permissions": {"D": {"B3": "keep"}},
        },
        {
            "region_id": "r5", "parent_region_id": "r5", "semantic_label": "sky", "detector_score": 0.9,
            "B3": {"u": 1.4, "na_reason": None},
            "permissions": {"D": {"B3": "keep"}},
        },
        {
            "region_id": "r6", "parent_region_id": "r6", "semantic_label": "road", "detector_score": 0.8,
            "B3": {"u": 0.2, "na_reason": None},
            "permissions": {"D": {"B3": "inpaint"}},
        },
    ]
    s2_masks = np.stack([s2_m_bld, s2_m_sky, s2_m_rd])
    caps = permissions(s2_rows, s2_masks, ui | prot_seg, "B3", "D")

    res = decompose_keep_masks(caps, ui, prot_seg, s1_rows, s1_masks, s2_rows, s2_masks, "D", "B3")
    assert res["reconstructs_k_bit_exact"] is True
    assert sum(res["cause_pixels"][c] for c in E1_CAUSE_ORDER) == res["k_px"]
    # UI wins over T1 on overlap
    assert res["cause_pixels"]["K_hard_ui"] == int(ui.sum())
    assert res["raw_overlaps"]["c_ui__AND__c_t1"] > 0
    # unknown:building house tracked separately in K_hard_unknown_empty
    assert res["unknown_sublabel_px"]["unknown:building house"] > 0
    # mountain tracked in K_semantic
    assert res["semantic_sublabel_px"]["mountain"] > 0
    # building keep is in K_xai_candidate; sky keep is in K_xai_sky (NOT candidate!)
    assert res["candidate_class_px"]["building"] == res["k_candidate_px"]
    assert res["sky_xai_class_px"]["sky"] == res["cause_pixels"]["K_xai_sky"]
    # Multi-region overlap (building keep overlapping road inpaint) flagged cleanly!
    assert res["k_candidate_keep_vs_nonkeep_px"] > 0
    assert res["k_candidate_unambiguous_px"] + res["k_candidate_multi_overlap_px"] == res["k_candidate_px"]


def test_e2_exposure_intervention_invariants_and_evidence():
    rng = np.random.default_rng(7)
    rgb = rng.integers(40, 200, size=(60, 80, 3), dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=bool)
    mask[15:45, 20:60] = True
    forb = np.zeros((60, 80), dtype=bool)
    forb[0:10, 0:10] = True

    # d = 0.0 -> bit-exact identity
    p0, d0 = apply_exposure_intervention(rgb, mask, 0.0, 3, forbidden_mask=forb)
    assert np.array_equal(p0, rgb)
    assert d0["changed_px"] == 0 and d0["outside_error"] == 0 and d0["forbidden_error"] == 0

    # d = -1.0 EV -> ~0.5x linear luminance in interior, 0 error outside & on forbidden
    pm, dm = apply_exposure_intervention(rgb, mask, -1.0, 3, forbidden_mask=forb)
    assert dm["outside_error"] == 0 and dm["forbidden_error"] == 0
    assert np.array_equal(pm[~mask], rgb[~mask])
    assert -1.05 < dm["realized_ev_mean"] < -0.70  # slightly attenuated at 3px inward feather
    assert dm["pre_clip_frac"] == 0.0

    # d = +1.0 EV on bright pixels triggers pre-clip detection
    bright = np.full((60, 80, 3), 230, dtype=np.uint8)
    pb, db = apply_exposure_intervention(bright, mask, +1.0, 3, forbidden_mask=forb)
    assert db["pre_clip_frac"] > 0.50
    assert db["outside_error"] == 0

    # Forbidden overlap raises ValueError
    with pytest.raises(ValueError):
        apply_exposure_intervention(rgb, mask | forb, -0.5, 3, forbidden_mask=forb)

    # Photometric evidence calibration & floor bound & quadrants
    ev_ok = compute_photometric_evidence(0.0020, [-0.001, 0.0005, -0.0008, 0.0010], too_small=False)
    assert ev_ok["na_reason"] is None and not ev_ok["floor_bound"]
    assert ev_ok["u_photo"] == pytest.approx(0.0020 / ev_ok["tau_photo"])
    assert ev_ok["u_photo_abs"] == pytest.approx(ev_ok["u_photo"])

    ev_neg = compute_photometric_evidence(-0.0030, [0.00001, -0.00002, 0.00003, 0.00001], too_small=False)
    assert ev_neg["floor_bound"] is True and ev_neg["tau_photo"] == pytest.approx(1e-4)
    assert ev_neg["u_photo"] == 0.0 and ev_neg["u_photo_abs"] == pytest.approx(30.0)

    ev_insuff = compute_photometric_evidence(0.01, [0.001, 0.002], too_small=False)
    assert ev_insuff["na_reason"] == "insufficient_controls"

    assert classify_quadrant(1.5, 0.3, photo_boundary=0.5) == "high_blur_low_photo"
    assert classify_quadrant(1.5, 0.8, photo_boundary=0.5) == "high_blur_high_photo"
    assert classify_quadrant(0.4, 1.2, photo_boundary=1.0) == "low_blur_high_photo"
    assert classify_quadrant(0.4, 0.2, photo_boundary=1.0) == "low_blur_low_photo"
    assert classify_quadrant(None, 0.2) == "NA"


def test_p3_active_crop_skip_is_bit_exact():
    rng = np.random.default_rng(123)
    base = rng.integers(30, 220, size=(662, 1536, 3), dtype=np.uint8)
    mask = np.zeros((662, 1536), dtype=bool)
    mask[100:250, 1200:1450] = True  # strictly inside right crop (crop 2: x=874..1536)
    probe, _ = apply_exposure_intervention(base, mask, -1.0, 3)

    active = active_p3_crops_for_mask(mask)
    assert active == [2]

    spec = PreprocessSpec((336, 336), STREETCLIP_DEFAULT_MEAN, STREETCLIP_DEFAULT_STD)
    t_base, _ = preprocess_p3_multicrop(base, spec)
    t_probe, _ = preprocess_p3_multicrop(probe, spec)
    # Inactive crops 0 and 1 MUST be bit-exact identical
    assert np.array_equal(t_base[0], t_probe[0])
    assert np.array_equal(t_base[1], t_probe[1])
    assert not np.array_equal(t_base[2], t_probe[2])

    # Simulated deterministic linear encoder -> exact equality between full & active-crop reuse
    proj = rng.standard_normal((3 * 336 * 336, 16)).astype(np.float32) * 1e-4
    e_base = np.stack([t_base[ci].reshape(-1) @ proj for ci in range(3)], axis=0)
    e_full = aggregate_multicrop_embeddings(np.stack([t_probe[ci].reshape(-1) @ proj for ci in range(3)], axis=0))
    e_reuse_crops = e_base.copy()
    for ci in active:
        e_reuse_crops[ci] = t_probe[ci].reshape(-1) @ proj
    e_reuse = aggregate_multicrop_embeddings(e_reuse_crops)
    assert np.array_equal(e_full, e_reuse)


def test_e3_ccr_invariance_on_scalar_shadow_vs_material_and_achromatic_caveat():
    h, w = 64, 96
    # 1) Pure colored surface with scalar 0.4x shadow on right half -> G_luma > 0, E_CCR == 0!
    lin_shadow = np.zeros((h, w, 3), dtype=np.float32)
    lin_shadow[:, :48] = [0.60, 0.30, 0.20]
    lin_shadow[:, 48:] = [0.24, 0.12, 0.08]  # exact 0.4x scalar shadow
    ccr_sh = compute_ccr_edge_map(lin_shadow, eps=1e-6)
    assert float(ccr_sh[:, 47].max()) < 1e-4  # invariant to scalar illumination!

    # 2) Colored material edge (red brick vs green foliage at similar luminance) -> E_CCR >> 0!
    lin_mat = np.zeros((h, w, 3), dtype=np.float32)
    lin_mat[:, :48] = [0.60, 0.25, 0.15]
    lin_mat[:, 48:] = [0.20, 0.45, 0.20]
    ccr_mat = compute_ccr_edge_map(lin_mat, eps=1e-6)
    assert float(ccr_mat[:, 47].mean()) > 1.0

    # 3) Achromatic white paint on dark gray road -> weak CCR MUST be flagged achromatic!
    lin_ach = np.zeros((h, w, 3), dtype=np.float32)
    lin_ach[:, :48] = [0.15, 0.15, 0.15]
    lin_ach[:, 48:] = [0.75, 0.75, 0.75]
    u8_ach = rgb_bytes(lin_ach)
    depth = np.linspace(0.2, 0.8, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    s1_rows = [{"region_id": "r0", "tier": "T2", "semantic_label": "road", "box_xyxy": [0, 0, w, h], "detector_score": 0.9}]
    s1_masks = np.ones((1, h, w), dtype=bool)
    cues = compute_ccr_and_edge_cues(u8_ach, depth, s1_rows, s1_masks, np.zeros((h, w), dtype=bool), _cfg()["e3_ccr_edge_audit"])
    assert cues["flag_achromatic"][:, 47].all()
    assert int(cues["shadow_edge_chromatic"].sum()) == 0


def test_e4_physical_relighting_uniform_match_and_harris_zncc():
    rng = np.random.default_rng(99)
    h, w = 120, 180
    # Textured non-periodic asphalt road with genuine sunlit left half (2.5x) and shaded right half (1.0x)
    from scipy.ndimage import gaussian_filter as _gf
    raw_tex = _gf(rng.standard_normal((h, w)).astype(np.float32), sigma=1.6)
    tex = 1.0 + 0.25 * (raw_tex / max(float(raw_tex.std()), 1e-6)).clip(-2.0, 2.0) * 0.45
    base_albedo = np.stack([0.22 * tex, 0.20 * tex, 0.18 * tex], axis=-1).astype(np.float32)
    illum = np.where(np.arange(w)[None, :] < 90, 2.5, 1.0).astype(np.float32)
    rgb_x = rgb_bytes(np.clip(base_albedo * illum[..., None], 0.0, 1.0))
    depth = np.linspace(0.9, 0.3, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    ui = np.zeros((h, w), dtype=bool)
    prot = np.zeros((h, w), dtype=bool)
    prot[0:10, 0:10] = True
    s1_rows = [{"region_id": "r0", "tier": "T2", "semantic_label": "road", "box_xyxy": [0, 0, w, h], "detector_score": 0.95}]
    s1_masks = np.ones((1, h, w), dtype=bool)

    cfg = _cfg()
    e3 = compute_ccr_and_edge_cues(rgb_x, depth, s1_rows, s1_masks, ui, cfg["e3_ccr_edge_audit"])
    # Dummy E1 decomposition with road in K_xai_candidate
    caps = np.full((h, w), KEEP, dtype=np.uint8)
    s2_rows = [{"region_id": "r0", "parent_region_id": "r0", "semantic_label": "road", "detector_score": 0.95,
                "B3": {"u": 1.6, "na_reason": None}, "permissions": {"A": {"B3": "keep"}}}]
    s2_masks = np.stack([(~prot)])
    e1 = decompose_keep_masks(caps, ui, prot, s1_rows, s1_masks, s2_rows, s2_masks, "A", "B3")

    e4 = detect_paired_lit_shade_surfaces(rgb_x, depth, s1_rows, s1_masks, ui, prot, e3, e1, cfg["e4_physical_relighting"])
    assert e4["has_eligible"] is True
    rec = e4["surface_records"][0]
    assert rec["status"] == "eligible"
    assert 1.2 < rec["r_est"] < 1.8  # true r = 1.5!

    # rho = 1.0 -> bit-exact identity
    p1, d1 = apply_physical_relighting_probe(rgb_x, e4["v_map"], e4["r_map"], e4["m_e4"], 1.0, ui_mask=ui, protected_seg=prot)
    assert np.array_equal(p1, rgb_x) and d1["changed_px"] == 0

    # rho = 0.0 -> strong shadow gap reduction & zero clipping / zero UI+T1 error
    p0, d0 = apply_physical_relighting_probe(rgb_x, e4["v_map"], e4["r_map"], e4["m_e4"], 0.0, ui_mask=ui, protected_seg=prot)
    assert d0["pre_clip_frac"] == 0.0 and d0["hard_ui_t1_error"] == 0 and d0["outside_error"] == 0
    m0 = compute_structural_photometric_metrics(
        rgb_x, p0, e4["m_e4"], e3, ui_mask=ui, protected_seg=prot, shadow_interior_mask=e4["shadow_interior"]
    )
    assert m0["lit_shade_gap_reduction_ev"] > 0.8
    assert m0["interior_texture_highpass_corr"] > 0.95

    # Uniform matched exposure control matches mean_abs_log2_y tightly
    pu, du = apply_uniform_matched_exposure(rgb_x, e4["m_e4"], d0["mean_abs_log2_y"], 3, ui_mask=ui, protected_seg=prot)
    assert du["match_residual"] < 1e-3 and du["hard_ui_t1_error"] == 0

    # Light-only on same domain respects [0.80, 1.20] and zero forbidden error
    base_cfg = {"evidence": {"blur_min": 3, "blur_factor": 0.02}, "segmentation": {"t1_radius_min": 2, "t1_radius_factor": 0.004},
                "composition": {"light_ratio": [0.8, 1.2], "ratio_offset": 0.01, "blur_epsilon": 1e-6}}
    pl, dl = apply_light_only_on_domain(rgb_x, rgb_x, rgb_x.astype(np.float32) / 255.0, e4["m_e4"], base_cfg, ui_mask=ui, protected_seg=prot)
    assert 0.80 <= dl["h_min"] <= dl["h_max"] <= 1.20 and dl["hard_ui_t1_error"] == 0

    # Independent Harris + ZNCC correspondence preserves features under scalar relighting
    hz = harris_zncc_correspondence(rgb_x, p0, e4["m_e4"])
    assert hz["harris_kp_ref"] > 10 and hz["harris_repeatability_2px"] > 0.70 and hz["harris_zncc_match_rate"] > 0.65


def test_source_level_statistics_bootstrap_permutation_and_holm():
    deltas = [0.05, 0.04, 0.06, 0.03, 0.07, 0.02, 0.05, 0.04, 0.06, 0.05]
    s1 = paired_source_inference(deltas, bootstrap_resamples=10000, seed=42)
    s2 = paired_source_inference(deltas, bootstrap_resamples=10000, seed=42)
    assert s1 == s2  # deterministic!
    assert s1["perm_exact"] == 1.0
    assert s1["p_perm"] == pytest.approx(2.0 / 1024.0)
    assert s1["ci95_boot_low"] > 0.0
    assert s1["wins"] == 10.0 and s1["losses"] == 0.0

    adj = holm_bonferroni([0.002, 0.03, 0.20, 0.01])
    assert adj[0] == pytest.approx(0.008)
    assert adj[3] == pytest.approx(0.030)
    assert adj[1] == pytest.approx(0.060)
    assert adj[2] == pytest.approx(0.200)
