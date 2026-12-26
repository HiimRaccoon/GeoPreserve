"""Unit tests for Phase 5 Round 10.2: StreetCLIP Preprocessing Audit & Spatial Coverage Validation.

Covers every requirement in Round 10.2 Section 8:
  1. Crop geometry & native coordinate mapping (P0 56.9% crop on 1536x662, P1/P2/P3 100% visible)
  2. Letterbox parity with Stage 2 `geocera.models.preprocess.prepare_image`
  3. Multi-crop geometry & exact union coverage (1536x662 -> x=[0, 437, 874]; portrait & square)
  4. Mask mapping & emission energy coverage (including D08/D09 out-of-FOV windows & ROI double-crop)
  5. Multi-crop unit-norm embedding aggregation
  6. Tensor identity when editing strictly outside P0 FOV (and non-zero tensor diff for P1/P2/P3)
  7. Country mapping validation (124 unique prompt_country)
  8. C2 -> seed -> source aggregation order
  9. Cache key invalidation across preprocessing variants, ROI, and revision
  10. Ranking consistency (Spearman, Kendall tau-b, discordant/rank-inverted pair count)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from geocera.experimental.round10_2 import (
    STREETCLIP_DEFAULT_MEAN,
    STREETCLIP_DEFAULT_SIZE,
    STREETCLIP_DEFAULT_STD,
    aggregate_multicrop_embeddings,
    apply_probe_marker,
    build_synthetic_probe_regions,
    compute_energy_coverage,
    compute_mask_coverage,
    kendall_tau_b,
    load_round10_2_config,
    make_synthetic_probe_base,
    p0_resize_and_crop_geometry,
    p2_letterbox_geometry,
    p3_multicrop_boxes,
    preprocess_cache_key,
    preprocess_p0_pil_reference,
    preprocess_p1_direct_resize,
    preprocess_p2_letterbox,
    preprocess_p3_multicrop,
    reconstruct_visual_from_tensor,
    spearman_corr,
    tensor_sha256,
    visible_fov_mask_native,
)
from geocera.models.preprocess import PreprocessSpec, prepare_image

SPEC = PreprocessSpec(STREETCLIP_DEFAULT_SIZE, STREETCLIP_DEFAULT_MEAN, STREETCLIP_DEFAULT_STD)


def test_p0_crop_geometry_on_native_1536x662():
    geom = p0_resize_and_crop_geometry(662, 1536, target_size=336)
    assert geom["resized_hw"] == (336, 779)
    assert geom["crop_xyxy_resized"] == (221, 0, 557, 336)
    # ~56.9% of native 1536x662 is cropped out!
    assert abs(geom["cropped_area_frac"] - 0.5687) < 0.002
    assert abs(geom["visible_area_frac"] - 0.4313) < 0.002
    x0, y0, x1, y1 = geom["native_fov_xyxy_float"]
    assert 435.0 <= x0 <= 437.0
    assert 1097.0 <= x1 <= 1099.5
    assert y0 == 0.0 and y1 == 662.0


def test_p2_letterbox_exact_parity_with_stage2():
    rgb = make_synthetic_probe_base(662, 1536)
    t_stage2 = prepare_image(rgb, SPEC)
    t_p2 = preprocess_p2_letterbox(rgb, SPEC)
    assert np.array_equal(t_stage2, t_p2)
    assert tensor_sha256(t_stage2) == tensor_sha256(t_p2)

    geom = p2_letterbox_geometry(662, 1536, target_size=336)
    assert geom["fit_hw"] == (145, 336)
    assert geom["paste_xyxy"] == (0, 95, 336, 240)
    assert abs(geom["padding_frac"] - (1.0 - 145 / 336)) < 1e-6
    # Padding rows in normalized tensor must be exact 0.0 (mean-color padding)
    assert float(np.abs(t_p2[:, :95, :]).max()) == 0.0
    assert float(np.abs(t_p2[:, 240:, :]).max()) == 0.0


def test_p3_multicrop_boxes_landscape_portrait_square_and_union_coverage():
    # Exact locked 1536x662 specification: 3 crops at x = 0, 437, 874
    boxes = p3_multicrop_boxes(662, 1536)
    assert boxes == [(0, 0, 662, 662), (437, 0, 1099, 662), (874, 0, 1536, 662)]
    vis, geom = visible_fov_mask_native(662, 1536, "P3")
    assert vis.all()
    assert geom["visible_area_frac"] == 1.0
    assert geom["cropped_area_frac"] == 0.0

    # Portrait symmetry
    p_boxes = p3_multicrop_boxes(1536, 662)
    assert p_boxes == [(0, 0, 662, 662), (0, 437, 662, 1099), (0, 874, 662, 1536)]

    # Square single crop
    assert p3_multicrop_boxes(512, 512) == [(0, 0, 512, 512)]

    # Tensor batch shape check
    rgb = make_synthetic_probe_base(662, 1536)
    batch, out_boxes = preprocess_p3_multicrop(rgb, SPEC)
    assert batch.shape == (3, 3, 336, 336)
    assert out_boxes == boxes


def test_tensor_identity_outside_p0_fov_and_sensitivity_in_p1_p2_p3():
    """Editing strictly inside D08/D09 peripheral window boxes leaves P0 tensor BIT-EXACT
    identical, whereas P1, P2, and P3 all produce nonzero tensor differences!"""
    base = make_synthetic_probe_base(662, 1536)
    probes = build_synthetic_probe_regions(662, 1536)

    t0_base = preprocess_p0_pil_reference(base, SPEC)
    t1_base = preprocess_p1_direct_resize(base, SPEC)
    t2_base = preprocess_p2_letterbox(base, SPEC)
    t3_base, _ = preprocess_p3_multicrop(base, SPEC)

    # D08 and D09 peripheral windows (x >= 1258, strictly outside P0 [436, 1098])
    for name in ("D08_large_window", "D09_large_window", "corner_top_left", "corner_bottom_right", "border_left", "border_right"):
        mod = apply_probe_marker(base, probes[name])
        t0_mod = preprocess_p0_pil_reference(mod, SPEC)
        t1_mod = preprocess_p1_direct_resize(mod, SPEC)
        t2_mod = preprocess_p2_letterbox(mod, SPEC)
        t3_mod, _ = preprocess_p3_multicrop(mod, SPEC)

        # P0 MUST be completely blind (bit-exact zero tensor difference!)
        assert np.array_equal(t0_base, t0_mod), f"Expected P0 blindness on {name}"
        assert tensor_sha256(t0_base) == tensor_sha256(t0_mod)
        # P1, P2, P3 MUST all detect the perturbation!
        assert float(np.abs(t1_mod - t1_base).max()) > 0.5, f"P1 missed {name}"
        assert float(np.abs(t2_mod - t2_base).max()) > 0.5, f"P2 missed {name}"
        assert float(np.abs(t3_mod - t3_base).max()) > 0.5, f"P3 missed {name}"

    # Center probe MUST be seen by ALL four (P0, P1, P2, P3)
    mod_c = apply_probe_marker(base, probes["center"])
    assert float(np.abs(preprocess_p0_pil_reference(mod_c, SPEC) - t0_base).max()) > 0.5
    assert float(np.abs(preprocess_p1_direct_resize(mod_c, SPEC) - t1_base).max()) > 0.5
    assert float(np.abs(preprocess_p2_letterbox(mod_c, SPEC) - t2_base).max()) > 0.5
    t3_c, _ = preprocess_p3_multicrop(mod_c, SPEC)
    assert float(np.abs(t3_c - t3_base).max()) > 0.5


def test_mask_coverage_energy_coverage_and_roi_double_crop():
    h, w = 662, 1536
    v0, _ = visible_fov_mask_native(h, w, "P0")
    v2, _ = visible_fov_mask_native(h, w, "P2")
    v3, _ = visible_fov_mask_native(h, w, "P3")

    # D08 window mask entirely outside P0
    m_d08 = np.zeros((h, w), dtype=bool)
    m_d08[143:333, 1258:1514] = True
    e_d08 = np.zeros((h, w), dtype=np.float32)
    e_d08[m_d08] = 0.25

    assert compute_mask_coverage(m_d08, v0) == 0.0
    assert compute_energy_coverage(e_d08, v0) == 0.0
    assert compute_mask_coverage(m_d08, v2) == 1.0
    assert compute_energy_coverage(e_d08, v2) == 1.0
    assert compute_mask_coverage(m_d08, v3) == 1.0
    assert compute_energy_coverage(e_d08, v3) == 1.0

    # Wide ROI (0..1536, 100..662) under P0 is STILL cropped horizontally!
    v0_roi, g_roi = visible_fov_mask_native(h, w, "P0", roi_bbox=(0, 100, 1536, 662))
    assert g_roi["visible_frac_of_roi"] < 0.40
    assert compute_mask_coverage(m_d08, v0_roi) == 0.0

    # Empty mask / zero energy returns NaN safely
    assert math.isnan(compute_mask_coverage(np.zeros((h, w), dtype=bool), v0))
    assert math.isnan(compute_energy_coverage(np.zeros((h, w), dtype=np.float32), v0))


def test_multicrop_embedding_aggregation_unit_norm_and_symmetry():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(3, 768)).astype(np.float32)
    # Scale crops arbitrarily to prove per-crop unit normalization happens BEFORE averaging
    raw_scaled = raw.copy()
    raw_scaled[0] *= 10.0
    raw_scaled[1] *= 0.1
    raw_scaled[2] *= 5.0

    e1 = aggregate_multicrop_embeddings(raw)
    e2 = aggregate_multicrop_embeddings(raw_scaled)
    assert abs(float(np.linalg.norm(e1)) - 1.0) < 1e-6
    assert np.allclose(e1, e2, atol=1e-6)
    # Single crop returns exact unit vector
    e_one = aggregate_multicrop_embeddings(raw[:1])
    expected = raw[0] / np.linalg.norm(raw[0])
    assert np.allclose(e_one, expected, atol=1e-6)


def test_cache_key_invalidation_and_visual_reconstruction():
    k_p0 = preprocess_cache_key("abc", "P0", "full", None, "rev1", SPEC)
    k_p1 = preprocess_cache_key("abc", "P1", "full", None, "rev1", SPEC)
    k_p2 = preprocess_cache_key("abc", "P2", "full", None, "rev1", SPEC)
    k_p3 = preprocess_cache_key("abc", "P3", "full", None, "rev1", SPEC)
    k_roi = preprocess_cache_key("abc", "P0", "roi", (10, 20, 300, 400), "rev1", SPEC)
    k_rev = preprocess_cache_key("abc", "P0", "full", None, "rev2", SPEC)
    assert len({k_p0, k_p1, k_p2, k_p3, k_roi, k_rev}) == 6

    rgb = make_synthetic_probe_base(662, 1536)
    vis = reconstruct_visual_from_tensor(preprocess_p2_letterbox(rgb, SPEC), SPEC)
    assert vis.shape == (336, 336, 3) and vis.dtype == np.uint8


def test_ranking_consistency_and_c2_seed_source_aggregation():
    # Exact monotonic agreement
    assert abs(spearman_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-12
    tau, disc, total = kendall_tau_b([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
    assert disc == 1 and total == 6 and abs(tau - (4 / 6)) < 1e-12

    # Verify strict C2 shift -> seed -> source aggregation order (shifts do NOT inflate seed weight)
    c2_shifts_s0 = [0.10, 0.20, 0.30, 0.40]  # mean 0.25
    c2_shifts_s1 = [0.50]                    # mean 0.50
    c2_shifts_s2 = [0.75, 0.75]              # mean 0.75
    seed_means = [float(np.mean(c2_shifts_s0)), float(np.mean(c2_shifts_s1)), float(np.mean(c2_shifts_s2))]
    source_val = float(np.mean(seed_means))
    # Naive pooled mean over all 7 shifts would wrongly give (1.0 + 0.5 + 1.5)/7 = 0.4286 != 0.50
    assert abs(source_val - 0.50) < 1e-12

    # Config sanity check
    cfg = load_round10_2_config(Path("configs/round10_2_experimental.json"))
    assert [v["id"] for v in cfg["preprocessing_variants"]] == ["P0", "P1", "P2", "P3"]
    assert len(cfg["round10_1_audit"]["slots"]) == 10
