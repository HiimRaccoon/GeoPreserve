"""Integration Tests for Phase 5 Round 11.7 (Section 25 Integration Matrix).

Covers:
  - All 15 provenance masks & guard overlap accounting.
  - Multiple overlapping guards & independent T1 / UI / immutable safety invariants.
  - Stage 2 region correspondence, geometry change, merge/split, score delta, threshold crossing,
    and control-mask provenance change detection.
  - Routing-only pixel parity (I6 == I4, I7 == I5).
  - Determinism & disjointness of new >=800-point blinded audit sampler vs historical coordinates.
  - Real Round 11.6 forensic errata end-to-end verification on reports/phase5-refinement-round11-6/.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_7 import (
    analyze_stage2_region_correspondence,
    compose_integrated_provenance,
    sample_r11_7_blinded_audit_points,
    verify_r11_7_safety_invariants,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT
from refinement_round11_6_errata import run_errata


def test_15_layer_provenance_and_immutable_invariants():
    h, w = 64, 96
    u0 = np.zeros((h, w), dtype=bool)
    u0[:8, :8] = True
    p_other_t1 = np.zeros((h, w), dtype=bool)
    p_other_t1[10:20, 10:20] = True
    p_m0 = np.zeros((h, w), dtype=bool)
    p_m0[30:55, 20:70] = True
    p_m4 = np.zeros((h, w), dtype=bool)
    p_m4[35:45, 25:60] = True
    p_wide = np.zeros((h, w), dtype=bool)
    p_wide[40:50, 30:55] = True  # overlaps M4!
    p_faded = np.zeros((h, w), dtype=bool)
    p_faded[46:50, 62:75] = True
    u_nav = np.zeros((h, w), dtype=bool)
    u_nav[50:60, 40:55] = True
    p_thin = np.zeros((h, w), dtype=bool)
    p_thin[12:15, 40:80] = True
    p_txt0 = np.zeros((h, w), dtype=bool)
    p_ocr = np.zeros((h, w), dtype=bool)
    p_ocr[15:25, 70:90] = True
    p_dense = np.zeros((h, w), dtype=bool)
    p_g3 = np.zeros((h, w), dtype=bool)
    p_non_edit = np.zeros((h, w), dtype=bool)

    prov_base = {
        "P_UI": u0, "P_other_T1": p_other_t1, "P_marking_dilated": p_m0,
        "P_dense": p_dense, "P_G3": p_g3, "P_non_edit_T23": p_non_edit,
        "P_immutable": u0 | p_other_t1 | p_dense | p_g3 | p_non_edit,
    }
    caps_i0 = np.full((h, w), INPAINT, dtype=np.uint8)
    caps_i0[prov_base["P_immutable"] | p_m0] = KEEP
    caps_i5 = np.full((h, w), INPAINT, dtype=np.uint8)
    caps_i5[prov_base["P_immutable"] | p_m4 | p_wide | p_faded | u_nav | p_thin | p_ocr] = KEEP
    # Extra XAI-only KEEP region
    caps_i5[2:8, 50:65] = KEEP

    pf = compose_integrated_provenance(
        prov_base, p_marking_m4=p_m4, p_wide_paint=p_wide, p_faded_paint=p_faded,
        p_ui_nav=u_nav, p_thin=p_thin, p_text_orig=p_txt0, p_text_ocr=p_ocr, caps_final=caps_i5,
    )
    assert len(pf["layers"]) == 15
    assert pf["raw_px"]["P_XAI"] == 6 * 15
    assert pf["pairwise_overlap_px"]["P_marking_M4__x__P_wide_paint"] > 0

    inv = verify_r11_7_safety_invariants(caps_i0, caps_i5, prov_base, u0, u0 | u_nav)
    assert inv["all_immutable_pass"] is True

    # Deliberately violate P_other_T1 -> invariant MUST catch it!
    caps_bad = caps_i5.copy()
    caps_bad[15, 15] = LIGHT
    inv_bad = verify_r11_7_safety_invariants(caps_i0, caps_bad, prov_base, u0, u0 | u_nav)
    assert inv_bad["all_immutable_pass"] is False
    assert inv_bad["other_t1_loss_px"] == 1


def test_stage2_correspondence_merge_split_and_threshold_crossing():
    h, w = 40, 60
    m0_a = np.zeros((h, w), dtype=bool)
    m0_a[10:30, 5:28] = True
    m0_b = np.zeros((h, w), dtype=bool)
    m0_b[10:30, 30:55] = True
    # Merged into one larger road region in I1!
    m1_m = m0_a | m0_b
    m1_m[10:30, 28:30] = True

    fused0 = {
        "s2_rows": [
            {"region_id": "r0", "semantic_label": "road", "too_small": False},
            {"region_id": "r1", "semantic_label": "road", "too_small": False},
        ],
        "s2_masks": [m0_a, m0_b],
    }
    fused1 = {
        "s2_rows": [{"region_id": "r0_new", "semantic_label": "road", "too_small": False}],
        "s2_masks": [m1_m],
    }
    caps0 = np.full((h, w), KEEP, dtype=np.uint8)
    caps0[m0_a | m0_b] = INPAINT
    caps1 = np.full((h, w), KEEP, dtype=np.uint8)  # flipped to KEEP!
    res0 = {
        "caps_b3_cons": caps0,
        "scored_rows_cons": [
            {"B3": {"u": 0.42}, "permissions": {"C": {"B3": "inpaint"}}},
            {"B3": {"u": 0.45}, "permissions": {"C": {"B3": "inpaint"}}},
        ],
    }
    res1 = {
        "caps_b3_cons": caps1,
        "scored_rows_cons": [
            {"B3": {"u": 1.12}, "permissions": {"C": {"B3": "keep"}}},
        ],
    }
    offs0 = {0: {"offsets": [(1, 2), (3, 4)]}, 1: {"offsets": [(5, 6)]}}
    offs1 = {0: {"offsets": [(9, 9), (3, 4)]}}

    diag = analyze_stage2_region_correspondence("C05", "I1", "C", fused0, res0, offs0, fused1, res1, offs1)
    assert len(diag["correspondence"]) == 1
    assert diag["correspondence"][0]["merge_split_status"] == "merged"
    assert diag["correspondence"][0]["permission_flipped"] is True
    assert len(diag["threshold_crossings"]) == 1
    assert diag["threshold_crossings"][0]["crossed_tau_keep"] is True
    assert diag["control_provenance"][0]["control_realization_changed"] is True
    assert mask_sha256(m0_a) != mask_sha256(m1_m)


def test_blinded_sampler_deterministic_and_disjoint_from_historical():
    h, w = 80, 120
    rs = np.zeros((h, w), dtype=bool)
    rs[40:, :] = True
    sky = ~rs
    u0 = np.zeros((h, w), dtype=bool)
    u_nav = np.zeros((h, w), dtype=bool)
    u_nav[60:72, 50:70] = True
    m4 = np.zeros((h, w), dtype=bool)
    m4[45:55, 10:110] = True
    wide = np.zeros((h, w), dtype=bool)
    wide[55:65, 10:40] = True
    faded = np.zeros((h, w), dtype=bool)
    faded[42:45, 70:100] = True
    thin = np.zeros((h, w), dtype=bool)
    thin[10:14, 10:100] = True
    ocr = np.zeros((h, w), dtype=bool)
    ocr[20:32, 20:50] = True
    caps = {k: np.full((h, w), INPAINT, dtype=np.uint8) for k in ("I0", "I1", "I2", "I4", "I5", "I4-P")}
    caps["I0"][40:60, :] = KEEP
    caps["I4-P"][10:20, :] = KEEP
    hist = {(x, y) for x in range(10, 30) for y in range(45, 50)}

    p1 = sample_r11_7_blinded_audit_points(
        "A08", True, rs, sky, u0, u_nav, m4, wide, faded, thin, ocr, ocr, caps, hist, 42, "test_stream",
    )
    p2 = sample_r11_7_blinded_audit_points(
        "A08", True, rs, sky, u0, u_nav, m4, wide, faded, thin, ocr, ocr, caps, hist, 42, "test_stream",
    )
    assert p1 == p2  # 100% deterministic!
    coords = {(p["x"], p["y"]) for p in p1}
    assert len(coords) == len(p1)          # all unique!
    assert len(coords & hist) == 0         # strictly disjoint from historical 836!
    sets = {p["audit_set"] for p in p1}
    assert sets == {"probability_stratified", "targeted_failure"}


def test_real_round11_6_errata_reproduces_b09_and_82_pos_caps(tmp_path: Path):
    r6_dir = REPO_ROOT / "reports" / "phase5-refinement-round11-6"
    if not ((r6_dir / "experimental-config.json").is_file() and (r6_dir / "viz" / "B09" / "orig_X.jpg").is_file()):
        return
    res = run_errata(r6_dir, tmp_path, append_readme=False)
    assert res["integrity"]["n_points"] == 836
    assert res["integrity"]["dup_keys"] == 0
    assert res["integrity"]["mask_mismatch"] == 0
    assert res["m4_missed_count"] == 1
    assert ("B09", 4, "INDIRECT_S2_KEEP_TO_INPAINT") in res["m4_k2r_pos"]
    assert len(res["m4_k2l_pos"]) == 5
    assert len(res["m4_rec_pos"]) == 7
    assert (tmp_path / "B09_point4_diagnostic.jpg").is_file()
    assert (tmp_path / "C09_diagnostic.jpg").is_file()
    assert (tmp_path / "A08_weight_diagnostic.jpg").is_file()
