"""Unit tests for experimental Phase 5 Round 11.2 Hybrid Stage 1 & XAI re-evaluation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from geocera.experimental.round11_2 import (
    GEOCERA_DENSE_BUCKETS,
    aggregate_dense_scores_to_taxonomy,
    apply_h1_compound_correction,
    apply_h2_road_marking_refinement,
    build_ui_guard,
    find_coverage_matched_tau,
    fuse_h2_with_dense_fallback,
    load_round11_2_config,
    paired_source_comparison,
    sample_blinded_audit_points,
)


def _cfg():
    return load_round11_2_config(Path("configs/round11_2_experimental.json"))


def test_e0_ui_guard_geometry_and_non_empty_extra():
    cfg = _cfg()
    u0 = np.zeros((662, 1536), dtype=bool)
    u0[448:603, 1257:1505] = True
    res = build_ui_guard(u0, cfg["e0_ui_guard"])
    assert res["u_extra_px"] > 9000
    assert res["u_guard_px"] == res["u0_px"] + res["u_extra_px"]
    # GUESS button center (1380, 630) and copyright bar (1450, 655) must be inside U_extra
    assert res["u_extra"][630, 1380]
    assert res["u_extra"][655, 1450]
    # Road center (768, 500) must NOT be in U_extra
    assert not res["u_extra"][500, 768]


def test_h1_compound_correction_safety_and_provenance():
    cfg = _cfg()
    m1 = np.zeros((40, 40), dtype=bool); m1[0:10, 0:10] = True
    m2 = np.zeros((40, 40), dtype=bool); m2[10:20, 10:20] = True
    m3 = np.zeros((40, 40), dtype=bool); m3[20:30, 20:30] = True
    rows = [
        {"region_id": "r0", "tier": "T2", "semantic_label": "unknown:building house", "box_xyxy": [0, 0, 10, 10], "detector_score": 0.5, "empty_mask_action": "none", "mask_pixels": 100},
        {"region_id": "r1", "tier": "T1", "semantic_label": "unknown:road", "box_xyxy": [10, 10, 20, 20], "detector_score": 0.5, "empty_mask_action": "none", "mask_pixels": 100},
        {"region_id": "r2", "tier": "T2", "semantic_label": "unknown:car building", "box_xyxy": [20, 20, 30, 30], "detector_score": 0.5, "empty_mask_action": "none", "mask_pixels": 100},
    ]
    out = apply_h1_compound_correction(rows, np.stack([m1, m2, m3]), cfg["h1_compound_correction"])
    assert out["n_remapped"] == 1
    assert out["rows"][0]["semantic_label"] == "building"
    assert out["rows"][0]["original_semantic_label"] == "unknown:building house"
    # T1 unknown:road and conflicting car+building MUST NOT be promoted
    assert out["rows"][1]["semantic_label"] == "unknown:road"
    assert out["rows"][2]["semantic_label"] == "unknown:car building"


def test_h2a_bulk_separation_and_h2b_polka_dot_vs_real_stripe():
    cfg = _cfg()
    h, w = 200, 300
    # Dark neutral asphalt road background (RGB ~ 75)
    rgb = np.full((h, w, 3), 75, dtype=np.uint8)
    # Paint a real white elongated lane stripe (5x40 = 200 px, high contrast +150!)
    rgb[140:145, 50:90] = 225
    # Paint a tiny isolated faint gravel speckle far away (2x2 = 4 px, mild contrast +22)
    rgb[180:182, 240:242] = 97
    # Paint a medium uncertain blob (6x6 = 36 px, 9*r^2 in (4*r^2, 16*r^2), contrast +24) -> must stay protected!
    rgb[110:116, 220:226] = 99

    # Untrimmed T1 unknown:road covering large lower road polygon (>3% frame, y>=0.55)
    m_bulk = np.zeros((h, w), dtype=bool)
    m_bulk[120:195, 20:280] = True  # 75*260 = 19,500 px (32.5% of 60,000 px)

    # Trimmed road marking mask containing real stripe + faint speckle + uncertain medium blob
    m_trim = np.zeros((h, w), dtype=bool)
    m_trim[140:145, 50:90] = True
    m_trim[180:182, 240:242] = True
    m_trim[110:116, 220:226] = True

    rows = [
        {"region_id": "m0", "tier": "T1", "semantic_label": "unknown:road", "box_xyxy": [20, 120, 280, 195], "detector_score": 0.4, "empty_mask_action": "none", "mask_pixels": int(m_bulk.sum())},
        {"region_id": "m1", "tier": "T1", "semantic_label": "road marking", "box_xyxy": [40, 100, 260, 190], "detector_score": 0.6, "empty_mask_action": "none", "mask_pixels": int(m_trim.sum())},
    ]
    out = apply_h2_road_marking_refinement(
        rows, np.stack([m_bulk, m_trim]), rgb,
        {"t1_radius_factor": 0.004, "t1_radius_min": 2},
        cfg["h2_road_marking_refinement"],
        trimmed_region_ids={"m1"},
    )
    # H2a released asphalt bulk to unsegmented (NOT promoted to editable T2:road!), while keeping real stripe!
    assert out["h2a_released_mask"].sum() > 15000
    assert not any(r["tier"] == "T2" for r in out["rows"])
    assert out["t1_raw_after"][142, 70]  # real stripe strictly kept in T1!
    # H2b suppressed the tiny isolated low-contrast gravel speckle!
    assert out["h2b_suppressed_mask"][180, 240]
    assert not out["t1_raw_after"][180, 240]
    # Uncertain medium blob stayed protected in T1 AND recorded in candidate_only_mask!
    assert out["t1_raw_after"][114, 224]
    assert out["h2b_candidate_only_mask"][114, 224]


def test_dense_denominator_retains_unknown_and_strictest_wins_fusion():
    cfg = _cfg()
    h, w = 40, 60
    # Test Mapillary 65-class aggregation: put 0.60 mass on class 6 (Wall -> unknown_keep) and 0.40 on class 17 (Building)
    raw_scores = np.zeros((65, h, w), dtype=np.float32)
    raw_scores[6, :, :30] = 0.60   # Wall (unknown_keep)
    raw_scores[17, :, :30] = 0.40  # Building (editable) -> MUST NOT get false confidence 1.0!
    raw_scores[17, :, 30:45] = 0.85  # High-conf Building in unsegmented
    raw_scores[19, :, 45:60] = 0.90  # High-conf Person (protected -> M_guard!)

    agg = aggregate_dense_scores_to_taxonomy(raw_scores, cfg["taxonomy_mappings"]["mapillary_vistas_65"])
    # On left half, unknown_keep wins and building probability is 0.40 (NOT inflated to 1.0!)
    assert agg["mapped_pred"][10, 10] == GEOCERA_DENSE_BUCKETS.index("unknown_keep")
    assert abs(float(agg["mapped_p_max"][10, 10]) - 0.60) < 1e-4

    # Existing Stage 1 has an editable road covering x=45..60 (where dense found a missed Person!)
    m_road = np.zeros((h, w), dtype=bool)
    m_road[:, 45:60] = True
    h2_rows = [{"region_id": "r0", "tier": "T2", "semantic_label": "road", "box_xyxy": [45, 0, 60, 40], "detector_score": 0.7, "empty_mask_action": "none", "mask_pixels": int(m_road.sum())}]
    u_guard = np.zeros((h, w), dtype=bool)
    h2_prot = np.zeros((h, w), dtype=bool)

    fused = fuse_h2_with_dense_fallback(
        "H4", h2_rows, np.stack([m_road]), h2_prot, u_guard, agg,
        tau_conf=0.70, fusion_cfg=cfg["dense_fusion"],
        evidence_cfg={"grid": 3, "large_fraction": 0.25, "tiny_fraction": 0.0025},
    )
    # High-conf Building (x=30..45, 40x15=600 px) added via M_add; Wall (x=0..30) NOT added!
    assert int(fused["m_add_accepted"].sum()) == 600
    assert not np.any(fused["m_add_accepted"][:, :30])
    # Missed Person (x=45..60) locked via M_guard (strictest-wins!) even inside Stage 1 road!
    assert int(fused["m_guard_in_s1_edit"].sum()) == 600
    assert np.all(fused["protected_union"][:, 45:60])

    # Coverage-matched tau check
    cm = find_coverage_matched_tau(agg, fused["u_unseg_h2"], np.zeros((h, w), dtype=bool), target_add_px=300)
    assert cm["realized_px"] >= 300


def test_paired_statistics_and_blinded_audit_sampling():
    rng = np.random.default_rng(7)
    b = rng.uniform(0.3, 0.5, size=10)
    a = b + 0.15
    st = paired_source_comparison(a, b, bootstrap_resamples=500, permutation_resamples=500, seed=42)
    assert st["wins"] == 10 and st["losses"] == 0
    assert abs(st["delta_mean"] - 0.15) < 1e-6
    assert st["p_perm"] < 0.005  # exact 2/1024 = 0.00195

    u_g = np.zeros((50, 50), dtype=bool)
    m1 = np.zeros((50, 50), dtype=bool); m1[0:20, 0:20] = True
    m2 = np.zeros((50, 50), dtype=bool); m2[20:40, 0:20] = True
    m3 = np.zeros((50, 50), dtype=bool); m3[0:20, 20:40] = True
    m4 = np.zeros((50, 50), dtype=bool); m4[20:40, 20:40] = True
    pts = sample_blinded_audit_points("A01", "src", u_g, m1, m2, m3, m4, _cfg()["blinded_visual_audit"], root_seed=42)
    assert len(pts) == 8
    assert len({p["audit_stratum"] for p in pts}) == 4
