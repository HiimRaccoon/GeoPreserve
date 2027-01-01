"""Unit tests for Round 12.4 Generation Metrics & Global Illumination (`S_L=0`) Diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from geocera.experimental.round12_4 import (
    compute_boundary_gradient_step_attribution,
    compute_global_illumination_sl0_diagnostic,
    compute_road_texture_ratio,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT


def test_global_illumination_sl0_diagnostic_detects_dark_sky_bright_building_and_zero_light_diversity() -> None:
    h, w = 40, 40
    non_u0 = np.ones((h, w), dtype=bool)
    sky = np.zeros((h, w), dtype=bool); sky[0:20, :] = True
    bld = np.zeros((h, w), dtype=bool); bld[20:30, :] = True
    veg = np.zeros((h, w), dtype=bool); veg[30:35, :] = True
    road = np.zeros((h, w), dtype=bool); road[35:40, :] = True

    caps = np.full((h, w), KEEP, dtype=np.uint8)
    caps[sky | road] = INPAINT
    caps[bld | veg] = CAP_LIGHT

    # Original and T are uniform grey (120, 120, 120)
    orig = np.full((h, w, 3), 180, dtype=np.uint8)
    im_t = np.full((h, w, 3), 120, dtype=np.uint8)
    # Final F: Sky darkened to deep blue night (20, 25, 60), while Building/Light stays identical to T (120, 120, 120)!
    im_f = im_t.copy()
    im_f[sky] = np.array([20, 25, 60], dtype=np.uint8)

    d = compute_global_illumination_sl0_diagnostic(orig, im_t, im_f, caps, sky, road, bld, veg, non_u0)
    assert d["luma_drift_sky_vs_bld"] < -0.10  # Sky darkened much more than building!
    assert d["colortemp_drift_sky_vs_light"] < -0.20  # Sky turned cool blue while Light stayed neutral!
    assert d["light_mae_vs_T_u8"] == pytest.approx(0.0, abs=1e-6)
    assert d["light_pct_diff_ge3_u8"] == pytest.approx(0.0, abs=1e-6)


def test_boundary_step_attribution_and_road_texture_ratio() -> None:
    h, w = 20, 20
    im_o = np.full((h, w, 3), 100, dtype=np.uint8)
    im_t = np.full((h, w, 3), 100, dtype=np.uint8)
    im_p = np.full((h, w, 3), 100, dtype=np.uint8)
    im_f = im_p.copy()
    # Introduce a seam ONLY in Final F (compositing step) across y=10!
    im_f[0:10, :] = 180
    mask_1d = np.ones(w, dtype=bool)
    att = compute_boundary_gradient_step_attribution(im_o, im_t, im_p, im_f, [(10, mask_1d)], [])
    assert att["jump_orig"] == 0.0 and att["jump_prop"] == 0.0
    assert att["compositing_jump_delta"] > 0.3

    road = np.ones((h, w), dtype=bool)
    rng = np.random.default_rng(0)
    noisy_o = rng.integers(90, 110, size=(h, w, 3), dtype=np.uint8)
    noisy_f = rng.integers(60, 140, size=(h, w, 3), dtype=np.uint8)
    assert compute_road_texture_ratio(noisy_o, noisy_f, road) > 2.0
