"""Experimental Phase 5 Round 9: Geographic Evidence-Guided Wet Surface & Rain Streak Rendering.

Strictly isolated inside ``src/geocera/experimental/``. Does not modify core
R4.2 generation, configs/base.json, configs/r42.json, Stage 0-2 artifacts,
candidates A8.2/R8.6, or Phase 6 training.

CascadeRS Attribution & License Notice:
  Selected procedural wet-reflection and depth-aware rain-streak mechanics
  (horizon strip mirroring, 10-layer streak length/transparency parameterization,
  and pre-/post-blur depth masking schedule) are adapted from CascadeRS
  (CascadeRainSynthesis, commit 7c480e11f93fc008dc824ed272cddec8522bb135,
  https://github.com/nis-research/CascadeRainSynthesis), licensed under the
  MIT License — Copyright (c) 2026 Nicola Strisciuglio's team @UTwente.

  GeoCERA Round 9 adaptations are clearly separated from the CascadeRS original
  control (R9-C1):
    - Pure NumPy/PIL deterministic implementation (no cv2/scipy runtime dependency
      so Windows local tests and UIT Linux workers execute bit-identically).
    - Linear RGB EOTF/OETF via ``geocera.generation.color.{linear, rgb_bytes}``.
    - Geographic evidence modulation q_W = clip(S / 0.35, 0, 1) strictly on
      M_W = M_road & M_R & ~UI with R4.2 inward feather f_W.
    - Normalized convolution with validity mask excluding UI & invalid mirror coords
      and resolution-scaled spatial kernels min(W/2048, H/1024).
    - Texture-preserving luminance base/detail modulation F_W = F * B_W / B_F
      (without CascadeRS brightness gate clip(5Y-1)).
    - Exposure-inspired linear RGB rain compositing strictly inside M_S = M_R & ~UI
      with R4.2 inward feather f_R and exact restoration of R4.2 pixels outside.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from geocera.artifacts import canonical_bytes, digest
from geocera.generation.color import linear, rgb_bytes
from geocera.randomness import child_seed

# Matches geocera.evidence.scoring.ORDER / geocera.generation.policy (kept scipy-free)
KEEP = 0
LIGHT = 1
INPAINT = 2

R9_ALGORITHM_VERSION = "r9-evidence-wet-rain-v1"
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
BT601_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)

R9_MAIN_VARIANTS = ("R9.0", "R9.1", "R9.2", "R9.3")
R9_CONTROL_VARIANTS = ("R9-C1", "R9-C2", "R9-C3", "R9-C4", "R9-C5", "R9-C6")
R9_SENSITIVITY_VARIANTS = (
    "R9-W25", "R9-W75",
    "R9-S25-10", "R9-S25-20", "R9-S25-30",
    "R9-S50-10", "R9-S50-30",
    "R9-S75-10", "R9-S75-20", "R9-S75-30",
)
R9_ALL_VARIANTS = R9_MAIN_VARIANTS + R9_CONTROL_VARIANTS + R9_SENSITIVITY_VARIANTS
R9_SENSITIVITY_GRID = {
    (0.25, 10): "R9-S25-10",
    (0.25, 20): "R9-S25-20",
    (0.25, 30): "R9-S25-30",
    (0.50, 10): "R9-S50-10",
    (0.50, 20): "R9.3",
    (0.50, 30): "R9-S50-30",
    (0.75, 10): "R9-S75-10",
    (0.75, 20): "R9-S75-20",
    (0.75, 30): "R9-S75-30",
}


def load_round9_config(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported Round 9 config schema_version")
    return raw


# ---------------------------------------------------------------------------
# Pure-NumPy image processing primitives (deterministic across Windows & UIT)
# ---------------------------------------------------------------------------


def _edt_1d_parabola(f: np.ndarray) -> np.ndarray:
    """Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
    vectorized along axis 0 of a 2D array ``f`` of shape (N, M)."""
    n, m = f.shape
    v = np.zeros((n, m), dtype=np.int32)
    z = np.empty((n + 1, m), dtype=np.float64)
    z[0, :] = -np.inf
    z[1, :] = np.inf
    k = np.zeros(m, dtype=np.int32)
    cols = np.arange(m, dtype=np.int32)

    with np.errstate(invalid="ignore", divide="ignore"):
        for q in range(1, n):
            fq = f[q, :]
            q2 = float(q * q)
            while True:
                vk = v[k, cols]
                fvk = f[vk, cols]
                denom = 2.0 * (q - vk)
                s = np.where(
                    np.isfinite(fq),
                    np.where(np.isfinite(fvk), ((fq + q2) - (fvk + vk.astype(np.float64) ** 2)) / denom, -np.inf),
                    np.inf,
                )
                pop = s <= z[k, cols]
                if not np.any(pop):
                    break
                dec = pop & (k > 0)
                if not np.any(dec):
                    replace = pop & (k == 0) & np.isfinite(fq) & (~np.isfinite(fvk))
                    if np.any(replace):
                        v[0, replace] = q
                    break
                k = np.where(dec, k - 1, k)
            finite_q = np.isfinite(fq)
            if np.any(finite_q):
                vk = v[k, cols]
                fvk = f[vk, cols]
                denom = np.maximum(2.0 * (q - vk), 1.0)
                s = np.where(
                    np.isfinite(fvk),
                    ((fq + q2) - (fvk + vk.astype(np.float64) ** 2)) / denom,
                    -np.inf,
                )
                overwrite = finite_q & (~np.isfinite(fvk)) & (k == 0)
                push = finite_q & (~overwrite)
                v[0, overwrite] = q
                z[0, overwrite] = -np.inf
                z[1, overwrite] = np.inf
                k = np.where(push, k + 1, k)
                v[k, cols] = np.where(push, q, v[k, cols])
                z[k, cols] = np.where(push, s, z[k, cols])
                z[k + 1, cols] = np.where(push, np.inf, z[k + 1, cols])

    out = np.empty((n, m), dtype=np.float64)
    kk = np.zeros(m, dtype=np.int32)
    for q in range(n):
        while True:
            adv = z[kk + 1, cols] < q
            if not np.any(adv):
                break
            kk = np.where(adv, kk + 1, kk)
        vk = v[kk, cols]
        dq = q - vk
        out[q, :] = dq.astype(np.float64) ** 2 + f[vk, cols]
    return out


def exact_distance_transform_edt(mask: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean distance to nearest False pixel inside ``mask`` (no frame padding)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros(m.shape, dtype=np.float32)
    if m.all():
        return np.full(m.shape, np.inf, dtype=np.float32)
    big = np.float64(m.shape[0] ** 2 + m.shape[1] ** 2 + 1)
    f = np.where(m, np.inf, 0.0)
    d1 = _edt_1d_parabola(f)
    d2 = _edt_1d_parabola(d1.T).T
    return np.sqrt(np.minimum(d2, big)).astype(np.float32)


def _opencv_gaussian_sigma(ksize: int, sigma: float) -> float:
    """Exact OpenCV cv2.getGaussianKernel sigma convention when sigma <= 0."""
    if sigma > 0:
        return float(sigma)
    return 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8


def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    k = int(ksize)
    if k <= 1:
        return np.array([1.0], dtype=np.float32)
    if k % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be odd, got {k}")
    s = _opencv_gaussian_sigma(k, sigma)
    half = k // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / s) ** 2)
    g /= g.sum()
    return g.astype(np.float32)


def _convolve1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int, border: str = "reflect") -> np.ndarray:
    """Exact 1D separable convolution along axis 0 or 1 for 2D or 3D FP32 arrays."""
    k = len(kernel)
    if k <= 1:
        return arr.astype(np.float32, copy=True)
    pad = k // 2
    a = np.asarray(arr, dtype=np.float32)
    if axis == 0:
        pad_width = ((pad, pad), (0, 0)) if a.ndim == 2 else ((pad, pad), (0, 0), (0, 0))
    elif axis == 1:
        pad_width = ((0, 0), (pad, pad)) if a.ndim == 2 else ((0, 0), (pad, pad), (0, 0))
    else:
        raise ValueError(f"Unsupported axis {axis}")

    if border == "zero":
        padded = np.pad(a, pad_width, mode="constant", constant_values=0.0)
    elif border == "reflect":
        # OpenCV BORDER_REFLECT_101 == numpy mode='reflect' when pad < dim
        dim = a.shape[axis]
        if pad < dim:
            padded = np.pad(a, pad_width, mode="reflect")
        else:
            padded = np.pad(a, pad_width, mode="edge")
    else:
        raise ValueError(f"Unknown border mode: {border}")

    n = a.shape[axis]
    # Use FFT when kernel is large (e.g. k=201), direct sum when small (k<=35)
    if k > 41:
        padded_len = padded.shape[axis]
        fft_len = 1 << (padded_len + k - 1).bit_length()
        kf = np.fft.rfft(kernel[::-1].astype(np.float64), n=fft_len)
        af = np.fft.rfft(padded.astype(np.float64), n=fft_len, axis=axis)
        shape = [1] * a.ndim
        shape[axis] = kf.shape[0]
        conv = np.fft.irfft(af * kf.reshape(shape), n=fft_len, axis=axis)
        start = k - 1
        if axis == 0:
            return conv[start : start + n].astype(np.float32)
        return conv[:, start : start + n].astype(np.float32)

    out = np.zeros_like(a, dtype=np.float32)
    # Symmetrical kernel -> kernel[i] corresponds to shift i
    for i in range(k):
        w = kernel[i]
        if axis == 0:
            out += w * padded[i : i + n]
        else:
            out += w * padded[:, i : i + n]
    return out


def gaussian_blur_2d(arr: np.ndarray, ksize: int, sigma: float, border: str = "reflect") -> np.ndarray:
    """Separable 2D Gaussian blur matching OpenCV cv2.GaussianBlur(arr, (ksize, ksize), sigma)."""
    if ksize <= 1:
        return np.asarray(arr, dtype=np.float32).copy()
    k1d = gaussian_kernel_1d(ksize, sigma)
    tmp = _convolve1d_axis(arr, k1d, axis=0, border=border)
    return _convolve1d_axis(tmp, k1d, axis=1, border=border)


def vertical_box_blur(arr: np.ndarray, ksize: int, border: str = "zero") -> np.ndarray:
    """Exact O(H*W) vertical box blur (1D motion blur along Y) with anchor ksize // 2."""
    k = max(1, int(ksize))
    a = np.asarray(arr, dtype=np.float32)
    if k <= 1:
        return a.copy()
    top = k // 2
    bottom = k - 1 - top
    pad_width = ((top, bottom), (0, 0)) if a.ndim == 2 else ((top, bottom), (0, 0), (0, 0))
    if border == "zero":
        padded = np.pad(a, pad_width, mode="constant", constant_values=0.0)
    elif border == "reflect":
        padded = np.pad(a, pad_width, mode="reflect" if max(top, bottom) < a.shape[0] else "edge")
    else:
        raise ValueError(f"Unknown border mode: {border}")
    cs = np.zeros((padded.shape[0] + 1,) + padded.shape[1:], dtype=np.float64)
    np.cumsum(padded.astype(np.float64), axis=0, out=cs[1:])
    h = a.shape[0]
    return ((cs[k : k + h] - cs[:h]) / float(k)).astype(np.float32)


def horizontal_dilate(mask_f: np.ndarray, thickness: int) -> np.ndarray:
    """Exact 1D horizontal dilation matching cv2.dilate(img, np.ones((1, thickness))) anchor=thickness//2."""
    t = int(thickness)
    a = np.asarray(mask_f, dtype=np.float32)
    if t <= 1:
        return a.copy()
    left = t // 2
    right = t - 1 - left
    padded = np.pad(a, ((0, 0), (left, right)), mode="constant", constant_values=0.0)
    w = a.shape[1]
    out = padded[:, :w].copy()
    for shift in range(1, t):
        np.maximum(out, padded[:, shift : shift + w], out=out)
    return out


def rotated_line_kernel(size: int, theta_deg: float) -> np.ndarray:
    """Exact horizontal line kernel rotated around (size // 2, size // 2) matching
    CascadeRS rain_streaks.py (cv2.line + cv2.getRotationMatrix2D + cv2.warpAffine bilinear)."""
    s = max(1, int(size))
    if s == 1:
        return np.array([[1.0]], dtype=np.float32)
    base = np.zeros((s, s), dtype=np.float32)
    cy = s // 2
    base[cy, :] = 1.0
    cx = float(s // 2)
    cyf = float(s // 2)

    # OpenCV getRotationMatrix2D((cx, cy), angle, 1):
    # Forward: x' = cos*dx + sin*dy + cx, y' = -sin*dx + cos*dy + cy
    # Inverse warpAffine sampling source (xs, ys) for destination (xd, yd):
    # xs = cos*(xd - cx) - sin*(yd - cy) + cx
    # ys = sin*(xd - cx) + cos*(yd - cy) + cy
    rad = math.radians(float(theta_deg))
    c = math.cos(rad)
    sn = math.sin(rad)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
    dx = xx - cx
    dy = yy - cyf
    xs = c * dx - sn * dy + cx
    ys = sn * dx + c * dy + cyf

    # Bilinear interpolation with constant 0 border
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    wx = xs - x0
    wy = ys - y0

    out = np.zeros((s, s), dtype=np.float64)
    for oy, wy_c in ((0, 1.0 - wy), (1, wy)):
        yi = y0 + oy
        vy = (yi >= 0) & (yi < s)
        for ox, wx_c in ((0, 1.0 - wx), (1, wx)):
            xi = x0 + ox
            valid = vy & (xi >= 0) & (xi < s)
            if np.any(valid):
                out[valid] += (wx_c[valid] * wy_c[valid]) * base[yi[valid], xi[valid]]

    total = float(out.sum())
    if total <= 1e-12:
        out[cy, s // 2] = 1.0
        total = 1.0
    return (out / total).astype(np.float32)


def convolve2d_fft(img: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Exact 2D correlation/filtering matching cv2.filter2D(img, -1, kernel) with anchor (k//2, k//2)."""
    a = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    if kh == 1 and kw == 1:
        return (a * k[0, 0]).astype(np.float32)
    h, w = a.shape
    ay, ax = kh // 2, kw // 2
    pad_top, pad_bot = ay, kh - 1 - ay
    pad_left, pad_right = ax, kw - 1 - ax

    if border == "zero":
        padded = np.pad(a, ((pad_top, pad_bot), (pad_left, pad_right)), mode="constant", constant_values=0.0)
    else:
        mode_h = "reflect" if max(pad_top, pad_bot) < h else "edge"
        mode_w = "reflect" if max(pad_left, pad_right) < w else "edge"
        padded = np.pad(a, ((pad_top, pad_bot), (0, 0)), mode=mode_h)
        padded = np.pad(padded, ((0, 0), (pad_left, pad_right)), mode=mode_w)

    ph, pw = padded.shape
    fh = 1 << (ph + kh - 1).bit_length()
    fw = 1 << (pw + kw - 1).bit_length()
    # filter2D computes correlation -> flip kernel for convolution
    k_flip = k[::-1, ::-1]
    conv = np.fft.irfft2(
        np.fft.rfft2(padded, s=(fh, fw)) * np.fft.rfft2(k_flip, s=(fh, fw)),
        s=(fh, fw),
    )
    sy, sx = kh - 1, kw - 1
    return conv[sy : sy + h, sx : sx + w].astype(np.float32)


def linear_luminance(rgb_lin: np.ndarray) -> np.ndarray:
    return (
        rgb_lin[..., 0] * LUMA_WEIGHTS[0]
        + rgb_lin[..., 1] * LUMA_WEIGHTS[1]
        + rgb_lin[..., 2] * LUMA_WEIGHTS[2]
    ).astype(np.float32)


def get_image_brightness_cascaders(srgb_float01: np.ndarray) -> float:
    """Exact CascadeRS util.py:get_image_brightness on sRGB [0, 1] image."""
    img = np.asarray(srgb_float01, dtype=np.float32)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    ratio = float(np.sum(lum > 0.7)) / float(lum.size)
    return float(min(ratio, 0.5))


# ---------------------------------------------------------------------------
# Inward R4.2-compatible feathering (strictly inside target mask)
# ---------------------------------------------------------------------------


def _geodesic_distance_in_mask(active: np.ndarray, seeds: np.ndarray, max_steps: int) -> np.ndarray:
    """8-connected geodesic distance inside ``active`` matching geocera.generation.composite."""
    height, width = active.shape
    dist = np.full((height, width), np.inf, dtype=np.float32)
    dist[seeds & active] = 1.0
    if not np.isfinite(dist).any():
        return dist
    diag = np.float32(math.sqrt(2.0))
    for _ in range(int(max_steps)):
        prev = dist
        padded = np.pad(dist, 1, constant_values=np.inf)
        cand = np.minimum.reduce([
            dist,
            padded[:-2, 1:-1] + 1.0,
            padded[2:, 1:-1] + 1.0,
            padded[1:-1, :-2] + 1.0,
            padded[1:-1, 2:] + 1.0,
            padded[:-2, :-2] + diag,
            padded[:-2, 2:] + diag,
            padded[2:, :-2] + diag,
            padded[2:, 2:] + diag,
        ])
        dist = np.where(active, cand, np.inf)
        if np.array_equal(dist, prev):
            break
    return dist


def compute_inward_feather(
    target_mask: np.ndarray,
    caps: np.ndarray,
    regions: list[dict[str, Any]],
    masks: np.ndarray,
    *,
    grid: int = 3,
    geo_radius: int | None = None,
    grid_radius: int = 24,
) -> np.ndarray:
    """Compute strictly inward feather in [0, 1] inside ``target_mask`` (0 outside).

    Inherits R4.2's geographic + artificial 3x3 XAI boundary feather policy:
      - 3px inward Euclidean feather from every internal boundary of ``target_mask``
        (does NOT add fake frame-edge dry rims at image borders).
      - 24px geodesic inward feather strictly inside ``target_mask & parent_mask``
        from artificial 3x3 XAI cuts between INPAINT and KEEP/LIGHT tiles of the
        same ``parent_region_id``.
    """
    m = np.asarray(target_mask, dtype=bool)
    h, w = m.shape
    if not m.any():
        return np.zeros((h, w), dtype=np.float32)

    if geo_radius is None:
        geo_radius = max(3, round(0.005 * min(h, w)))

    if m.all() or geo_radius <= 0:
        geo_blend = np.ones((h, w), dtype=np.float32)
    else:
        dist = exact_distance_transform_edt(m)
        geo_blend = np.clip((dist - 1.0) / float(geo_radius), 0.0, 1.0).astype(np.float32)

    grid_blend = np.ones((h, w), dtype=np.float32)
    if grid_radius > 0 and len(regions) > 0:
        by_parent: dict[str, np.ndarray] = {}
        for row, rmask in zip(regions, masks, strict=True):
            if row.get("tile") is not None:
                pid = row["parent_region_id"]
                by_parent[pid] = rmask.copy() if pid not in by_parent else (by_parent[pid] | rmask)

        repaint = caps == INPAINT
        steps = int(math.ceil(grid_radius)) + 1
        for parent_mask in by_parent.values():
            active = m & parent_mask
            other = (~repaint) & parent_mask
            if not active.any() or not other.any():
                continue
            seeds = np.zeros((h, w), dtype=bool)
            for number in range(1, grid):
                y_cut = number * h // grid
                if 0 < y_cut < h:
                    seeds[y_cut - 1, :] |= active[y_cut - 1, :] & other[y_cut, :]
                    seeds[y_cut, :] |= active[y_cut, :] & other[y_cut - 1, :]
                x_cut = number * w // grid
                if 0 < x_cut < w:
                    seeds[:, x_cut - 1] |= active[:, x_cut - 1] & other[:, x_cut]
                    seeds[:, x_cut] |= active[:, x_cut] & other[:, x_cut - 1]
            if not seeds.any():
                continue
            gdist = _geodesic_distance_in_mask(active, seeds, steps)
            pblend = np.clip((gdist - 1.0) / float(grid_radius), 0.0, 1.0).astype(np.float32)
            grid_blend = np.minimum(grid_blend, pblend)

    return np.where(m, np.minimum(geo_blend, grid_blend), 0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Wet Surface Reflection (GeoCERA adaptation + R9-C1/C2/C3 controls)
# ---------------------------------------------------------------------------


def scaled_reflection_kernels(height: int, width: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Scale CascadeRS Cityscapes (2048x1024) reflection kernels by min(W/2048, H/1024)."""
    wcfg = cfg["wet_surface"]
    scale = min(float(width) / float(wcfg["reference_width"]), float(height) / float(wcfg["reference_height"]))
    v_ksize = max(1, int(round(float(wcfg["vertical_blur_ref_px"]) * scale)))
    g_raw = max(1, int(round(float(wcfg["gaussian_ksize_ref_px"]) * scale)))
    g_ksize = g_raw if (g_raw % 2 == 1) else (g_raw + 1)
    g_sigma = max(0.1, float(wcfg["gaussian_sigma_ref"]) * scale)
    return {
        "scale": scale,
        "vertical_blur_ksize": v_ksize,
        "gaussian_ksize": g_ksize,
        "gaussian_sigma": g_sigma,
    }


@dataclass
class WetPrecomputed:
    """Cached per-slot wet-surface reflection & base/detail decomposition."""

    m_road_full: np.ndarray
    m_w: np.ndarray
    f_w: np.ndarray
    q_w: np.ndarray
    horizon_ys: list[int]
    kernel_info: dict[str, Any]
    r_mirror: np.ndarray
    v_mirror: np.ndarray
    r_b: np.ndarray
    v_b: np.ndarray
    y_f: np.ndarray
    y_r: np.ndarray
    b_f: np.ndarray
    d_f: np.ndarray


def build_road_masks(
    regions: list[dict[str, Any]],
    masks: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build full semantic road mask (excluding UI) and M_W = M_road & M_R & ~UI."""
    h, w = caps.shape
    ui = np.asarray(ui_mask, dtype=bool)
    m_road = np.zeros((h, w), dtype=bool)
    for row, rmask in zip(regions, masks, strict=True):
        if row["semantic_label"] == "road":
            m_road |= np.asarray(rmask, dtype=bool)
    m_road_full = m_road & (~ui)
    m_w = m_road_full & (caps == INPAINT)
    return m_road_full, m_w


def precompute_wet_surface(
    f_linear: np.ndarray,
    m_road_full: np.ndarray,
    m_w: np.ndarray,
    f_w: np.ndarray,
    strength_smooth: np.ndarray,
    ui_mask: np.ndarray,
    cfg: dict[str, Any],
) -> WetPrecomputed:
    """Precompute strip-mirrored scene reflection R_b and luminance base/detail B_F, D_F."""
    h, w = f_linear.shape[:2]
    ui = np.asarray(ui_mask, dtype=bool)
    wcfg = cfg["wet_surface"]
    eps = float(wcfg["eps"])
    num_strips = int(wcfg["num_strips"])
    kinfo = scaled_reflection_kernels(h, w, cfg)

    q_w = np.where(m_w, np.clip(strength_smooth.astype(np.float32) / float(wcfg["road_s_max"]), 0.0, 1.0), 0.0).astype(np.float32)

    r_mirror = np.zeros((h, w, 3), dtype=np.float32)
    v_mirror = np.zeros((h, w), dtype=np.float32)
    horizon_ys: list[int] = []

    for j in range(num_strips):
        x0 = (j * w) // num_strips
        x1 = ((j + 1) * w) // num_strips
        if x1 <= x0:
            horizon_ys.append(h // 2)
            continue
        strip_road = m_road_full[:, x0:x1]
        ys_hit = np.flatnonzero(np.any(strip_road, axis=1))
        h_j = max(h // 2, int(ys_hit[0])) if ys_hit.size > 0 else (h // 2)
        horizon_ys.append(h_j)
        if h_j >= h:
            continue
        # Mirror index y' = 2*h_j - 1 - y for y in [h_j, h)
        y_dst = np.arange(h_j, h, dtype=np.int32)
        y_src = 2 * h_j - 1 - y_dst
        in_bounds = (y_src >= 0) & (y_src < h_j)
        if not np.any(in_bounds):
            continue
        yd_ok = y_dst[in_bounds]
        ys_ok = y_src[in_bounds]
        valid_strip = (~ui[ys_ok, x0:x1]).astype(np.float32)
        r_mirror[yd_ok, x0:x1] = f_linear[ys_ok, x0:x1] * valid_strip[..., None]
        v_mirror[yd_ok, x0:x1] = valid_strip

    # Normalized vertical motion blur (zero border -> no zero-padding bleed)
    kv = int(kinfo["vertical_blur_ksize"])
    num_v = vertical_box_blur(r_mirror, kv, border="zero")
    den_v = vertical_box_blur(v_mirror, kv, border="zero")
    valid_v = den_v > eps
    r_v = np.where(valid_v[..., None], num_v / np.where(valid_v, den_v, 1.0)[..., None], 0.0).astype(np.float32)
    v_v = valid_v.astype(np.float32)

    # Normalized Gaussian blur with scaled (k_g, k_g), sigma_g
    kg = int(kinfo["gaussian_ksize"])
    sg = float(kinfo["gaussian_sigma"])
    num_g = gaussian_blur_2d(r_v * v_v[..., None], kg, sg, border="zero")
    den_g = gaussian_blur_2d(v_v, kg, sg, border="zero")
    v_b = den_g > eps
    r_b = np.where(v_b[..., None], num_g / np.where(v_b, den_g, 1.0)[..., None], 0.0).astype(np.float32)

    y_f = linear_luminance(f_linear)
    y_r = linear_luminance(r_b)

    road_f = m_road_full.astype(np.float32)
    num_bf = gaussian_blur_2d(road_f * y_f, kg, sg, border="zero")
    den_bf = gaussian_blur_2d(road_f, kg, sg, border="zero")
    b_f = (num_bf / (den_bf + eps)).astype(np.float32)
    d_f = (y_f / (b_f + eps)).astype(np.float32)

    return WetPrecomputed(
        m_road_full=m_road_full,
        m_w=m_w,
        f_w=f_w.astype(np.float32),
        q_w=q_w,
        horizon_ys=horizon_ys,
        kernel_info=kinfo,
        r_mirror=r_mirror,
        v_mirror=v_mirror,
        r_b=r_b,
        v_b=v_b,
        y_f=y_f,
        y_r=y_r,
        b_f=b_f,
        d_f=d_f,
    )


def _wet_diagnostics_from_arrays(
    f_linear: np.ndarray,
    f_w_preclip: np.ndarray,
    gain: np.ndarray,
    alpha_w: np.ndarray,
    m_w: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    if not m_w.any():
        return {
            "wet_active_pixels": 0,
            "alpha_mean": 0.0,
            "alpha_std": 0.0,
            "alpha_max": 0.0,
            "alpha_sum": 0.0,
            "pre_clip_frac": 0.0,
            "sat_high_frac": 0.0,
            "sat_low_frac": 0.0,
            "gain_p05": None,
            "gain_p25": None,
            "gain_p50": None,
            "gain_p75": None,
            "gain_p95": None,
            "gain_p99": None,
            "gain_max": None,
            "gain_gt2_frac": 0.0,
            "gain_gt5_frac": 0.0,
            "valid_frac_of_mw": 0.0,
        }
    a_vals = alpha_w[m_w]
    g_vals = gain[valid] if valid.any() else np.array([], dtype=np.float32)
    pre_mw = f_w_preclip[m_w]
    over = np.any(pre_mw > 1.0, axis=-1)
    under = np.any(pre_mw < 0.0, axis=-1)
    q = np.percentile(g_vals, [5, 25, 50, 75, 95, 99]).tolist() if g_vals.size > 0 else [None] * 6
    return {
        "wet_active_pixels": int(m_w.sum()),
        "alpha_mean": float(a_vals.mean()),
        "alpha_std": float(a_vals.std()),
        "alpha_max": float(a_vals.max()),
        "alpha_sum": float(a_vals.sum()),
        "pre_clip_frac": float(np.mean(over | under)),
        "sat_high_frac": float(np.mean(over)),
        "sat_low_frac": float(np.mean(under)),
        "gain_p05": q[0],
        "gain_p25": q[1],
        "gain_p50": q[2],
        "gain_p75": q[3],
        "gain_p95": q[4],
        "gain_p99": q[5],
        "gain_max": float(g_vals.max()) if g_vals.size > 0 else None,
        "gain_gt2_frac": float(np.mean(g_vals > 2.0)) if g_vals.size > 0 else 0.0,
        "gain_gt5_frac": float(np.mean(g_vals > 5.0)) if g_vals.size > 0 else 0.0,
        "valid_frac_of_mw": float(valid.sum()) / float(m_w.sum()),
    }


def apply_geocera_wet(
    f_linear: np.ndarray,
    wet_pre: WetPrecomputed,
    lambda_w: float,
    *,
    use_xai_q: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply GeoCERA texture-preserving wet reflection F_W = F * B_W / B_F in linear RGB."""
    m_w = wet_pre.m_w
    if not m_w.any() or lambda_w <= 0.0:
        zeros = np.zeros(m_w.shape, dtype=np.float32)
        return f_linear.copy(), zeros, _wet_diagnostics_from_arrays(f_linear, f_linear, np.ones_like(zeros), zeros, m_w, np.zeros_like(m_w))

    q_factor = wet_pre.q_w if use_xai_q else np.ones_like(wet_pre.q_w)
    alpha_w = np.where(m_w, float(lambda_w) * wet_pre.f_w * q_factor, 0.0).astype(np.float32)

    valid = m_w & wet_pre.v_b & (wet_pre.b_f > eps)
    b_w = (1.0 - alpha_w) * wet_pre.b_f + alpha_w * wet_pre.y_r
    safe_bf = np.where(valid, wet_pre.b_f, 1.0)
    gain = np.where(valid, b_w / safe_bf, 1.0).astype(np.float32)

    f_w_preclip = np.where(valid[..., None], f_linear * gain[..., None], f_linear).astype(np.float32)
    diag = _wet_diagnostics_from_arrays(f_linear, f_w_preclip, gain, alpha_w, m_w, valid)
    f_w_clipped = np.where(m_w[..., None], np.clip(f_w_preclip, 0.0, 1.0), f_linear).astype(np.float32)
    return f_w_clipped, alpha_w, diag


def apply_cascaders_original_wet(
    f_srgb_u8: np.ndarray,
    m_road_full: np.ndarray,
    m_w: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """R9-C1: Faithful reproduction of CascadeRS puddles.py:create_glittering_reflection(),
    restricted to M_W to preserve GeoCERA geographic invariants.

    MIT Attribution: Adapted from CascadeRS puddles.py (commit 7c480e11).
    """
    h, w = f_srgb_u8.shape[:2]
    if not m_w.any():
        zeros = np.zeros((h, w), dtype=np.float32)
        return f_srgb_u8.copy(), zeros, {"cascaders_alpha_mean_mw": 0.0, "cascaders_gate_mean_mw": 0.0, "cascaders_gate_zero_frac_mw": 0.0}

    wcfg = cfg["wet_surface"]
    num_strips = int(wcfg["num_strips"])
    strip_width = max(1, w // num_strips)
    img_f = f_srgb_u8.astype(np.float32)
    glitter = np.zeros_like(img_f, dtype=np.float32)

    for i in range(num_strips):
        x0 = i * strip_width
        x1 = min((i + 1) * strip_width, w)
        if x1 <= x0:
            continue
        ys_hit = np.flatnonzero(np.any(m_road_full[:, x0:x1], axis=1))
        h_j = max(h // 2, int(ys_hit[0])) if ys_hit.size > 0 else (h // 2)
        if h_j <= 0 or h_j >= h:
            continue
        flipped = img_f[:h_j, x0:x1][::-1, :, :]
        r_h = min(flipped.shape[0], h - h_j)
        glitter[h_j : h_j + r_h, x0:x1] = flipped[:r_h]

    # Exact CascadeRS reference kernels: vertical box 200, Gaussian (25,25) sigma=33, mask blur (201,201) sigma=0
    glitter = vertical_box_blur(glitter, int(wcfg["vertical_blur_ref_px"]), border="reflect")
    glitter = gaussian_blur_2d(glitter, int(wcfg["gaussian_ksize_ref_px"]), float(wcfg["gaussian_sigma_ref"]), border="reflect")

    ground_u8 = (m_road_full.astype(np.float32) * 255.0)
    mask_blurred = gaussian_blur_2d(ground_u8, int(wcfg["cascaders_mask_blur_ksize"]), 0.0, border="reflect") / 255.0
    mask_blurred = np.clip(mask_blurred, 0.0, 1.0)

    # OpenCV BGR2GRAY on RGB image == 0.299*R + 0.587*G + 0.114*B
    gray = (
        img_f[..., 0] * BT601_GRAY_WEIGHTS[0]
        + img_f[..., 1] * BT601_GRAY_WEIGHTS[1]
        + img_f[..., 2] * BT601_GRAY_WEIGHTS[2]
    ) / 255.0
    refl_gate = np.clip(gray * 5.0 - 1.0, 0.0, 1.0).astype(np.float32)
    glitter_gated = glitter * refl_gate[..., None]

    alpha_glitter = (mask_blurred * float(wcfg["cascaders_original_alpha"])).astype(np.float32)
    blended = np.clip(img_f * (1.0 - alpha_glitter[..., None]) + glitter_gated * alpha_glitter[..., None], 0.0, 255.0)
    blended_u8 = blended.astype(np.uint8)

    out_u8 = f_srgb_u8.copy()
    out_u8[m_w] = blended_u8[m_w]
    alpha_mw = np.where(m_w, alpha_glitter, 0.0).astype(np.float32)
    diag = {
        "cascaders_alpha_mean_mw": float(alpha_glitter[m_w].mean()),
        "cascaders_alpha_sum_mw": float(alpha_glitter[m_w].sum()),
        "cascaders_gate_mean_mw": float(refl_gate[m_w].mean()),
        "cascaders_gate_zero_frac_mw": float(np.mean(refl_gate[m_w] <= 1e-6)),
    }
    return out_u8, alpha_mw, diag


def apply_uniform_wet_matched(
    f_linear: np.ndarray,
    wet_pre: WetPrecomputed,
    r91_alpha_w: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """R9-C2: Uniform Wet Matched-Budget (no q_W), matching sum(alpha) on M_W to R9.1."""
    m_w = wet_pre.m_w
    denom = float(wet_pre.f_w[m_w].sum()) if m_w.any() else 0.0
    if not m_w.any() or denom <= 1e-12:
        zeros = np.zeros(m_w.shape, dtype=np.float32)
        return f_linear.copy(), zeros, {"matched_lambda_u": 0.0, "alpha_sum_residual": 0.0}

    target_sum = float(r91_alpha_w[m_w].sum())
    lambda_u = float(np.clip(target_sum / denom, 0.0, 1.0))
    f_c2, alpha_c2, diag = apply_geocera_wet(f_linear, wet_pre, lambda_u, use_xai_q=False, eps=eps)
    diag["matched_lambda_u"] = lambda_u
    diag["alpha_sum_target"] = target_sum
    diag["alpha_sum_residual"] = float(alpha_c2[m_w].sum() - target_sum)
    return f_c2, alpha_c2, diag


def apply_brightness_only_control(
    f_linear: np.ndarray,
    wet_pre: WetPrecomputed,
    r91_f_linear: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """R9-C3: Brightness-only Control (no reflection map).

    Applies scalar linear luminance gain ``g`` with the same feather ``f_W`` on ``M_W``:
      F_C3 = clip(F * (1 + f_W * (g - 1)), 0, 1)
    and solves ``g`` deterministically via bisection to match R9.1's mean linear
    luminance change on ``M_W``.
    """
    m_w = wet_pre.m_w
    if not m_w.any():
        return f_linear.copy(), {"matched_scalar_gain": 1.0, "target_luma_delta": 0.0, "realized_luma_delta": 0.0, "luma_delta_residual": 0.0}

    y_f = wet_pre.y_f[m_w]
    y_r91 = linear_luminance(r91_f_linear)[m_w]
    target_mean = float(y_r91.mean())
    target_delta = float((y_r91 - y_f).mean())
    fw_mw = wet_pre.f_w[m_w]
    f_mw = f_linear[m_w]

    def _eval_mean_y(g_val: float) -> float:
        mult = (1.0 + fw_mw * (g_val - 1.0))[..., None]
        cand = np.clip(f_mw * mult, 0.0, 1.0)
        y_c = cand[..., 0] * LUMA_WEIGHTS[0] + cand[..., 1] * LUMA_WEIGHTS[1] + cand[..., 2] * LUMA_WEIGHTS[2]
        return float(y_c.mean())

    lo, hi = 0.05, 4.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _eval_mean_y(mid) < target_mean:
            lo = mid
        else:
            hi = mid
    g_star = 0.5 * (lo + hi)
    mult_full = np.where(m_w, 1.0 + wet_pre.f_w * (g_star - 1.0), 1.0).astype(np.float32)
    f_pre = np.where(m_w[..., None], f_linear * mult_full[..., None], f_linear).astype(np.float32)
    f_c3 = np.where(m_w[..., None], np.clip(f_pre, 0.0, 1.0), f_linear).astype(np.float32)
    realized_delta = float((linear_luminance(f_c3)[m_w] - y_f).mean())
    diag = {
        "matched_scalar_gain": float(g_star),
        "target_luma_delta": target_delta,
        "realized_luma_delta": realized_delta,
        "luma_delta_residual": float(realized_delta - target_delta),
        "pre_clip_frac": float(np.mean(np.any((f_pre[m_w] > 1.0) | (f_pre[m_w] < 0.0), axis=-1))),
    }
    return f_c3, diag


# ---------------------------------------------------------------------------
# Depth-aware Rain Streak Rendering (CascadeRS 10-layer + Common Random Numbers)
# ---------------------------------------------------------------------------


def derive_round9_seeds(sample_id: str, slot_id: str, cfg: dict[str, Any]) -> list[int]:
    scfg = cfg["seed_derivation"]
    root = int(scfg["root_seed"])
    stream = str(scfg["stream"])
    return [
        int(child_seed(root, stream, [sample_id, slot_id, int(rep)]))
        for rep in cfg["replicates"]
    ]


def normalize_depth_r9(raw_depth: np.ndarray, percentiles: tuple[float, float] = (2.0, 98.0)) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.asarray(raw_depth, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Raw depth contains non-finite values")
    p_low, p_high = np.percentile(raw, list(percentiles), method="linear").tolist()
    degenerate = bool(p_high <= p_low)
    if degenerate:
        norm = np.zeros_like(raw, dtype=np.float32)
    else:
        norm = np.clip((raw - p_low) / (p_high - p_low), 0.0, 1.0).astype(np.float32)
    return norm, {
        "p_low": float(p_low),
        "p_high": float(p_high),
        "degenerate": degenerate,
        "min": float(norm.min()),
        "max": float(norm.max()),
        "mean": float(norm.mean()),
    }


def verify_depth_near_far_direction(depth_norm: np.ndarray, m_road_full: np.ndarray, m_sky: np.ndarray) -> dict[str, Any]:
    """Verify convention D=1 near camera (road/bottom), D=0 far (sky/top)."""
    h = depth_norm.shape[0]
    top_mean = float(depth_norm[: h // 3].mean())
    bot_mean = float(depth_norm[2 * h // 3 :].mean())
    road_mean = float(depth_norm[m_road_full].mean()) if m_road_full.any() else None
    sky_mean = float(depth_norm[m_sky].mean()) if m_sky.any() else None
    if road_mean is not None and sky_mean is not None:
        near_is_high = bool(road_mean > sky_mean)
    else:
        near_is_high = bool(bot_mean > top_mean)
    return {
        "near_is_high_verified": near_is_high,
        "road_depth_mean": road_mean,
        "sky_depth_mean": sky_mean,
        "bottom_third_mean": bot_mean,
        "top_third_mean": top_mean,
    }


@dataclass
class RainRandomState:
    """Common random numbers shared across all intensities & controls per (slot, seed)."""

    seed: int
    theta_base: float
    theta_layers: list[float]
    z_shared: float
    u_fields: list[np.ndarray]
    state_sha256: str


def sample_rain_random_state(height: int, width: int, seed: int, cfg: dict[str, Any]) -> RainRandomState:
    """Sample deterministic shared random fields for all 10 layers."""
    rcfg = cfg["rain_streaks"]
    n_layers = len(rcfg["layers"])
    rng = np.random.default_rng(int(seed))
    a_lo, a_hi = rcfg["angle_range_deg"]
    j_lo, j_hi = rcfg["angle_jitter_deg"]
    theta_base = float(rng.uniform(a_lo, a_hi))
    theta_layers = [float(theta_base + rng.uniform(j_lo, j_hi)) for _ in range(n_layers)]
    z_shared = float(rng.uniform(0.0, 1.0))
    u_fields = [rng.random((height, width), dtype=np.float32) for _ in range(n_layers)]

    # Deterministic fingerprint of the shared random state
    summary_payload = {
        "seed": int(seed),
        "shape": [height, width],
        "theta_base": round(theta_base, 8),
        "theta_layers": [round(t, 8) for t in theta_layers],
        "z_shared": round(z_shared, 8),
        "u0_sample": u_fields[0][:4, :4].round(6).tolist(),
        "u9_sample": u_fields[-1][:4, :4].round(6).tolist(),
    }
    sha = digest(canonical_bytes(summary_payload))
    return RainRandomState(
        seed=int(seed),
        theta_base=theta_base,
        theta_layers=theta_layers,
        z_shared=z_shared,
        u_fields=u_fields,
        state_sha256=sha,
    )


def compute_layer_schedule(intensity: float, brightness_r42: float, z_shared: float, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Exact CascadeRS 10-layer density, streak length, and transparency schedule."""
    rcfg = cfg["rain_streaks"]
    r_clamped = max(10.0, min(100.0, float(intensity)))
    b_max = float(rcfg["transparency_brightness_max"])
    b_clamped = max(0.0, min(b_max, float(brightness_r42)))
    mid_scale = float(rcfg["mid_trans_scale"])
    denom = float(rcfg["default_intensity_denom"])

    out = []
    for layer in rcfg["layers"]:
        rho = float(layer["density"]) * (float(intensity) / denom)
        prob = 0.1 * float(np.clip(rho / 100.0, 0.0, 1.0))
        l_min, l_max = float(layer["l_min"]), float(layer["l_max"])
        length = l_min + (l_max - l_min) * ((r_clamped - 10.0) / 90.0) + float(z_shared) * (l_max - l_min) / 5.0
        g_min, g_max = float(layer["gamma_min"]), float(layer["gamma_max"])
        trans = g_min + (g_max - g_min) * ((b_max - b_clamped) / b_max)
        if trans < 50.0:
            t_factor = mid_scale + (50.0 - trans) * ((10.0 - mid_scale) / 50.0)
        else:
            t_factor = ((100.0 - trans) / 50.0) * mid_scale
        out.append({
            **layer,
            "rho": rho,
            "prob": prob,
            "streak_length": length,
            "kernel_size": max(1, int(length)),
            "transparency": trans,
            "transparency_factor": t_factor,
        })
    return out


def render_rain_mask(
    depth_norm: np.ndarray | None,
    rand_state: RainRandomState,
    intensity: float,
    brightness_r42: float,
    cfg: dict[str, Any],
    *,
    use_depth: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render 10-layer CascadeRS rain streak opacity field A in [0, 1].

    MIT Attribution: Adapted from CascadeRS rain_streaks.py (commit 7c480e11).
    Preserves exact pre-blur (`D > threshold_j`) and post-blur (`D > threshold_{j-1}`)
    overlapping depth-visibility schedule when ``use_depth=True``.
    """
    rcfg = cfg["rain_streaks"]
    schedule = compute_layer_schedule(intensity, brightness_r42, rand_state.z_shared, cfg)
    h, w = rand_state.u_fields[0].shape
    g_ksize = int(rcfg["gaussian_ksize"])

    dep_masks: list[np.ndarray | None] = []
    if use_depth and depth_norm is not None:
        for item in schedule:
            dep_masks.append(depth_norm > float(item["depth_threshold"]))
    else:
        dep_masks = [None] * len(schedule)

    accum = np.zeros((h, w), dtype=np.float32)
    layer_stats: list[dict[str, Any]] = []

    for j, item in enumerate(schedule):
        noise = (rand_state.u_fields[j] < float(item["prob"])).astype(np.float32)
        if int(item["thickness"]) > 1:
            noise = horizontal_dilate(noise, int(item["thickness"]))
        if dep_masks[j] is not None:
            noise = np.where(dep_masks[j], 0.0, noise).astype(np.float32)

        mk = rotated_line_kernel(int(item["kernel_size"]), rand_state.theta_layers[j])
        layer_mask = convolve2d_fft(noise, mk, border="reflect")
        if float(item["blur_sigma"]) > 0:
            layer_mask = gaussian_blur_2d(layer_mask, g_ksize, float(item["blur_sigma"]), border="reflect")
        layer_mask = np.maximum(layer_mask, 0.0) * float(item["transparency_factor"])

        if j > 0 and dep_masks[j - 1] is not None:
            layer_mask = np.where(dep_masks[j - 1], 0.0, layer_mask).astype(np.float32)

        accum += layer_mask
        layer_stats.append({
            "layer": int(item["layer"]),
            "prob": float(item["prob"]),
            "kernel_size": int(item["kernel_size"]),
            "theta_deg": float(rand_state.theta_layers[j]),
            "transparency_factor": float(item["transparency_factor"]),
            "mean_opacity": float(layer_mask.mean()),
            "max_opacity": float(layer_mask.max()),
        })

    a_clipped = np.clip(accum, 0.0, 1.0).astype(np.float32)
    return a_clipped, {
        "intensity": float(intensity),
        "brightness_r42": float(brightness_r42),
        "use_depth": bool(use_depth),
        "pre_clip_frac": float(np.mean(accum > 1.0)),
        "mean_opacity_raw": float(a_clipped.mean()),
        "p95_opacity_raw": float(np.percentile(a_clipped, 95)),
        "max_opacity_raw": float(a_clipped.max()),
        "layers": layer_stats,
    }


def composite_rain_streaks(
    f_base_linear: np.ndarray,
    a_raw: np.ndarray,
    m_s: np.ndarray,
    f_r: np.ndarray,
    *,
    mode: str = "exposure",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Composite rain streaks inside M_S in linear RGB.

    Modes:
      - ``exposure``: F_final = (1 - A_safe) * F_base + A_safe * 1.0
      - ``additive``: F_final = clip(F_base + A_safe, 0, 1)  (R9-C5 control)
      - ``full_frame``: exposure blending with A_safe = A * (~UI) (caller passes m_s=~UI, f_r=1)
    """
    a_safe = np.where(m_s, a_raw * f_r, 0.0).astype(np.float32)
    a3 = a_safe[..., None]

    if mode in ("exposure", "full_frame", "depth_free"):
        f_pre = (1.0 - a3) * f_base_linear + a3
    elif mode == "additive":
        f_pre = f_base_linear + a3
    else:
        raise ValueError(f"Unknown rain compositing mode: {mode}")

    pre_clip_frac = float(np.mean(np.any(f_pre[m_s] > 1.0, axis=-1))) if m_s.any() else 0.0
    f_out = np.where(m_s[..., None], np.clip(f_pre, 0.0, 1.0), f_base_linear).astype(np.float32)
    return f_out, a_safe, {
        "mode": mode,
        "pre_clip_frac": pre_clip_frac,
        "a_safe_mean_ms": float(a_safe[m_s].mean()) if m_s.any() else 0.0,
        "a_safe_sum": float(a_safe.sum()),
        "a_safe_p95_ms": float(np.percentile(a_safe[m_s], 95)) if m_s.any() else 0.0,
        "a_safe_max_ms": float(a_safe[m_s].max()) if m_s.any() else 0.0,
        "streak_coverage_ms": float(np.mean(a_safe[m_s] > 0.01)) if m_s.any() else 0.0,
    }


def match_depth_free_rain_opacity(
    a_df_raw: np.ndarray,
    target_a_safe_sum: float,
    m_s: np.ndarray,
    f_r: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """R9-C4: Match total opacity sum(clip(c * A_df, 0, 1) * M_S * f_R) to R9.2's sum(A_safe)."""
    if not m_s.any() or target_a_safe_sum <= 1e-12 or float((a_df_raw * m_s * f_r).sum()) <= 1e-12:
        zeros = np.zeros_like(a_df_raw, dtype=np.float32)
        return zeros, {"matched_scale_c": 0.0, "target_sum": float(target_a_safe_sum), "realized_sum": 0.0, "opacity_sum_residual": -float(target_a_safe_sum)}

    w_ms = f_r[m_s]
    a_ms = a_df_raw[m_s]
    lo, hi = 0.0, 4.0
    while float((np.clip(hi * a_ms, 0.0, 1.0) * w_ms).sum()) < target_a_safe_sum and hi < 64.0:
        hi *= 2.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if float((np.clip(mid * a_ms, 0.0, 1.0) * w_ms).sum()) < target_a_safe_sum:
            lo = mid
        else:
            hi = mid
    c_star = 0.5 * (lo + hi)
    a_scaled = np.clip(c_star * a_df_raw, 0.0, 1.0).astype(np.float32)
    realized = float((a_scaled[m_s] * w_ms).sum())
    return a_scaled, {
        "matched_scale_c": float(c_star),
        "target_sum": float(target_a_safe_sum),
        "realized_sum": realized,
        "opacity_sum_residual": float(realized - target_a_safe_sum),
    }


def finalize_uint8_output(
    f_linear_out: np.ndarray,
    r42_srgb_u8: np.ndarray,
    allowed_edit_mask: np.ndarray,
) -> np.ndarray:
    """Encode linear RGB to uint8 sRGB and restore exact R4.2 bytes outside ``allowed_edit_mask``."""
    encoded = rgb_bytes(f_linear_out)
    out = r42_srgb_u8.copy()
    m = np.asarray(allowed_edit_mask, dtype=bool)
    out[m] = encoded[m]
    return out


# ---------------------------------------------------------------------------
# Color space, road/material preservation, and boundary diagnostics
# ---------------------------------------------------------------------------


def srgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (H, W, 3) to CIE L*a*b* (D65) in FP32."""
    lin = linear(rgb_u8.astype(np.float32) / np.float32(255.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0722000 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    delta = 6.0 / 29.0
    d3 = delta ** 3
    k = 1.0 / (3.0 * delta * delta)
    c = 4.0 / 29.0
    fx = np.where(x > d3, np.cbrt(np.maximum(x, 0.0)), k * x + c)
    fy = np.where(y > d3, np.cbrt(np.maximum(y, 0.0)), k * y + c)
    fz = np.where(z > d3, np.cbrt(np.maximum(z, 0.0)), k * z + c)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _laplacian_abs(y: np.ndarray) -> np.ndarray:
    p = np.pad(y.astype(np.float32), 1, mode="edge")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * y
    return np.abs(lap).astype(np.float32)


def _grad_mag(y: np.ndarray) -> np.ndarray:
    p = np.pad(y.astype(np.float32), 1, mode="edge")
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return np.hypot(gx, gy).astype(np.float32)


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not m.any() or radius <= 0:
        return m.copy()
    dist = exact_distance_transform_edt(~m)
    return (m | (dist <= float(radius)))


def compute_round9_pixel_metrics(
    syn_u8: np.ndarray,
    r42_u8: np.ndarray,
    ref_t_u8: np.ndarray,
    orig_u8: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    allowed_edit_mask: np.ndarray,
    m_w: np.ndarray,
    m_s: np.ndarray,
    depth_norm: np.ndarray,
    a_safe: np.ndarray | None,
) -> dict[str, Any]:
    """Compute hard invariants, road/material preservation, boundary, and rain diagnostics."""
    keep = caps == KEEP
    light = caps == LIGHT
    repaint = caps == INPAINT
    ui = np.asarray(ui_mask, dtype=bool)
    allowed = np.asarray(allowed_edit_mask, dtype=bool)

    diff_r42 = np.abs(syn_u8.astype(np.int16) - r42_u8.astype(np.int16))
    diff_orig = np.abs(syn_u8.astype(np.int16) - orig_u8.astype(np.int16))

    keep_err = int(diff_r42[keep].max()) if keep.any() else 0
    keep_changed_frac = float(np.mean(np.any(diff_r42[keep] > 0, axis=-1))) if keep.any() else 0.0
    keep_rgb_mae = float(diff_r42[keep].mean()) if keep.any() else 0.0
    ui_err = int(diff_orig[ui].max()) if ui.any() else 0
    outside = ~allowed
    outside_err = int(diff_r42[outside].max()) if outside.any() else 0

    y_syn = linear_luminance(linear(syn_u8.astype(np.float32) / 255.0))
    y_r42 = linear_luminance(linear(r42_u8.astype(np.float32) / 255.0))
    y_t = linear_luminance(linear(ref_t_u8.astype(np.float32) / 255.0))

    # Road / material preservation metrics on M_W
    road_metrics: dict[str, Any] = {
        "road_rgb_mae_vs_r42": None,
        "road_highpass_corr": None,
        "road_lap_ratio_vs_r42": None,
        "road_lap_ratio_vs_T": None,
        "road_chroma_drift": None,
        "road_luma_mean": None,
        "road_luma_std": None,
        "road_luma_delta_vs_r42": None,
        "road_texture_retention": None,
        "reflection_leakage_mae": 0.0,
        "reflection_leakage_max": 0,
        "mw_boundary_discontinuity": None,
    }
    if m_w.any():
        road_metrics["road_rgb_mae_vs_r42"] = float(diff_r42[m_w].mean())
        hp_syn = (y_syn - gaussian_blur_2d(y_syn, 7, 1.5, border="reflect"))[m_w]
        hp_r42 = (y_r42 - gaussian_blur_2d(y_r42, 7, 1.5, border="reflect"))[m_w]
        s_syn = float(hp_syn.std())
        s_r42 = float(hp_r42.std())
        if s_syn > 1e-8 and s_r42 > 1e-8:
            road_metrics["road_highpass_corr"] = float(np.corrcoef(hp_syn, hp_r42)[0, 1])
            road_metrics["road_texture_retention"] = float(s_syn / s_r42)
        else:
            road_metrics["road_highpass_corr"] = 1.0 if np.allclose(hp_syn, hp_r42) else 0.0
            road_metrics["road_texture_retention"] = 1.0 if s_r42 <= 1e-8 else 0.0

        lap_syn = float(_laplacian_abs(y_syn)[m_w].mean())
        lap_r42 = float(_laplacian_abs(y_r42)[m_w].mean())
        lap_t = float(_laplacian_abs(y_t)[m_w].mean())
        road_metrics["road_lap_ratio_vs_r42"] = float(lap_syn / lap_r42) if lap_r42 > 1e-8 else 1.0
        road_metrics["road_lap_ratio_vs_T"] = float(lap_syn / lap_t) if lap_t > 1e-8 else 1.0

        lab_syn = srgb_u8_to_lab(syn_u8)
        lab_r42 = srgb_u8_to_lab(r42_u8)
        da = lab_syn[m_w, 1] - lab_r42[m_w, 1]
        db = lab_syn[m_w, 2] - lab_r42[m_w, 2]
        road_metrics["road_chroma_drift"] = float(np.hypot(da, db).mean())
        road_metrics["road_luma_mean"] = float(y_syn[m_w].mean())
        road_metrics["road_luma_std"] = float(y_syn[m_w].std())
        road_metrics["road_luma_delta_vs_r42"] = float((y_syn[m_w] - y_r42[m_w]).mean())

        ext_ring = _dilate_binary(m_w, 4) & (~m_w) & (~ui)
        if ext_ring.any():
            road_metrics["reflection_leakage_mae"] = float(diff_r42[ext_ring].mean())
            road_metrics["reflection_leakage_max"] = int(diff_r42[ext_ring].max())

        bnd_ring = (_dilate_binary(m_w, 2) & (~m_w)) | (m_w & _dilate_binary(~m_w, 2))
        bnd_ring &= ~ui
        if bnd_ring.any():
            gs = float(_grad_mag(y_syn)[bnd_ring].mean())
            gr = float(_grad_mag(y_r42)[bnd_ring].mean())
            road_metrics["mw_boundary_discontinuity"] = float(gs / gr) if gr > 1e-8 else 1.0

    # Streak truncation diagnostic along K/R and L/R boundaries
    kr_bnd = ((_dilate_binary(repaint, 2) & keep) | (repaint & _dilate_binary(keep, 2))) & (~ui)
    lr_bnd = ((_dilate_binary(repaint, 2) & light) | (repaint & _dilate_binary(light, 2))) & (~ui)
    g_syn_map = _grad_mag(y_syn)
    g_r42_map = _grad_mag(y_r42)
    kr_grad_ratio = (
        float(g_syn_map[kr_bnd].mean() / g_r42_map[kr_bnd].mean())
        if (kr_bnd.any() and float(g_r42_map[kr_bnd].mean()) > 1e-8)
        else None
    )
    lr_grad_ratio = (
        float(g_syn_map[lr_bnd].mean() / g_r42_map[lr_bnd].mean())
        if (lr_bnd.any() and float(g_r42_map[lr_bnd].mean()) > 1e-8)
        else None
    )

    # Rain opacity & depth-bin diagnostics (strictly separated from perceptual metrics)
    if a_safe is not None:
        active_region = m_s & (~ui)
        near_m = active_region & (depth_norm > (2.0 / 3.0))
        mid_m = active_region & (depth_norm > (1.0 / 3.0)) & (depth_norm <= (2.0 / 3.0))
        far_m = active_region & (depth_norm <= (1.0 / 3.0))
        rain_diag = {
            "rain_opacity_mean": float(a_safe[active_region].mean()) if active_region.any() else 0.0,
            "rain_opacity_p95": float(np.percentile(a_safe[active_region], 95)) if active_region.any() else 0.0,
            "rain_opacity_max": float(a_safe[active_region].max()) if active_region.any() else 0.0,
            "rain_streak_coverage": float(np.mean(a_safe[active_region] > 0.01)) if active_region.any() else 0.0,
            "rain_depth_near_mean": float(a_safe[near_m].mean()) if near_m.any() else None,
            "rain_depth_mid_mean": float(a_safe[mid_m].mean()) if mid_m.any() else None,
            "rain_depth_far_mean": float(a_safe[far_m].mean()) if far_m.any() else None,
        }
    else:
        rain_diag = {
            "rain_opacity_mean": 0.0,
            "rain_opacity_p95": 0.0,
            "rain_opacity_max": 0.0,
            "rain_streak_coverage": 0.0,
            "rain_depth_near_mean": 0.0,
            "rain_depth_mid_mean": 0.0,
            "rain_depth_far_mean": 0.0,
        }

    return {
        "keep_pixel_error": keep_err,
        "keep_changed_frac": keep_changed_frac,
        "keep_rgb_mae": keep_rgb_mae,
        "ui_pixel_error": ui_err,
        "outside_allowed_error": outside_err,
        "kr_boundary_grad_ratio": kr_grad_ratio,
        "lr_boundary_grad_ratio": lr_grad_ratio,
        **road_metrics,
        **rain_diag,
    }


def compute_road_roi_bbox(m_w: np.ndarray, m_road_full: np.ndarray, min_size: int = 64) -> tuple[int, int, int, int] | None:
    """Deterministic road ROI bounding box (y0, y1, x0, x1) for StreetCLIP Wet−Dry Road scoring."""
    mask = m_w if m_w.any() else m_road_full
    if not mask.any():
        return None
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (y1 - y0) < min_size:
        pad = (min_size - (y1 - y0) + 1) // 2
        y0 = max(0, y0 - pad)
        y1 = min(h, y0 + min_size)
        y0 = max(0, y1 - min_size)
    if (x1 - x0) < min_size:
        pad = (min_size - (x1 - x0) + 1) // 2
        x0 = max(0, x0 - pad)
        x1 = min(w, x0 + min_size)
        x0 = max(0, x1 - min_size)
    return (y0, y1, x0, x1)


class IndependentRainCLIP:
    """Locked fixed English StreetCLIP scorer for Round 9 (full image + road ROI)."""

    def __init__(self, models: Any, cfg: dict[str, Any]):
        from transformers import CLIPModel, CLIPProcessor

        self.torch = models.torch
        self.processor = models.processor("streetclip", CLIPProcessor)
        self.model = models.frozen("streetclip", CLIPModel)
        self.prompt_groups = cfg["evaluation"]["streetclip_prompts"]
        self.group_keys = ("rainy_weather", "clear_dry", "wet_road", "dry_road", "natural_photo", "artificial_filter")
        self._text_embeds: dict[str, Any] = {}
        self.token_lengths: dict[str, Any] = {}

        for key in self.group_keys:
            prompts = list(self.prompt_groups[key])
            tok = self.processor.tokenizer(prompts, truncation=False)
            lens = [len(ids) for ids in tok.input_ids]
            self.token_lengths[key] = {"lengths": lens, "max": max(lens), "within_77": max(lens) <= 77}
            if max(lens) > 77:
                raise ValueError(f"StreetCLIP eval prompt group '{key}' exceeds 77 tokens: {lens}")
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.inference_mode():
                feats = self.model.get_text_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                self._text_embeds[key] = feats

    def _encode_image(self, rgb_u8: np.ndarray):
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(rgb_u8), return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            feats = self.model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def score_image(self, rgb_u8: np.ndarray, road_roi: tuple[int, int, int, int] | None) -> dict[str, float | None]:
        feats = self._encode_image(rgb_u8)
        scores: dict[str, float | None] = {}
        for key in self.group_keys:
            sim = (feats @ self._text_embeds[key].T).squeeze(0)
            scores[f"clip_{key}_mean"] = float(sim.mean().item())
        scores["clip_rainy_minus_clear"] = float(scores["clip_rainy_weather_mean"] - scores["clip_clear_dry_mean"])
        scores["clip_wet_minus_dry_full"] = float(scores["clip_wet_road_mean"] - scores["clip_dry_road_mean"])
        scores["clip_natural_minus_artificial"] = float(scores["clip_natural_photo_mean"] - scores["clip_artificial_filter_mean"])

        if road_roi is not None:
            y0, y1, x0, x1 = road_roi
            crop = rgb_u8[y0:y1, x0:x1]
            c_feats = self._encode_image(crop)
            wet_r = float((c_feats @ self._text_embeds["wet_road"].T).mean().item())
            dry_r = float((c_feats @ self._text_embeds["dry_road"].T).mean().item())
            scores["clip_wet_road_roi_mean"] = wet_r
            scores["clip_dry_road_roi_mean"] = dry_r
            scores["clip_wet_minus_dry_roi"] = float(wet_r - dry_r)
        else:
            scores["clip_wet_road_roi_mean"] = None
            scores["clip_dry_road_roi_mean"] = None
            scores["clip_wet_minus_dry_roi"] = None
        return scores


# ---------------------------------------------------------------------------
# Statistical protocol: per-source aggregation, exact sign test, Holm-Bonferroni,
# 95% t-CI, 2x2 Wet x Streaks factorial, 3x3 lambda x intensity factorial, LOO
# ---------------------------------------------------------------------------


def exact_sign_test_p(wins: int, losses: int) -> float | None:
    n = int(wins) + int(losses)
    if n <= 0:
        return None
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(p_values: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjustment within a pre-specified comparison family."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(running_max, p * float(m - rank)))
        running_max = adj
        out[orig_idx] = float(adj)
    return out


# Critical t_{0.975, df} table for exact two-sided 95% Student-t CI (no scipy needed)
_T_CRIT_95 = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 15: 2.1314, 20: 2.0860, 30: 2.0423,
}


def paired_source_summary(deltas: list[float], tol: float = 1e-12) -> dict[str, Any]:
    """Summarize paired per-source deltas (mean, std, median, dz, 95% t-CI, W/T/L, sign p)."""
    n = len(deltas)
    if n == 0:
        return {
            "n_sources": 0, "mean": None, "std": None, "median": None,
            "min": None, "max": None, "cohens_dz": None,
            "ci95_low": None, "ci95_high": None,
            "wins": 0, "ties": 0, "losses": 0, "sign_p": None,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    mean = float(arr.mean())
    std_pop = float(arr.std(ddof=0))
    std_samp = float(arr.std(ddof=1)) if n > 1 else 0.0
    dz = float(mean / std_samp) if (n > 1 and std_samp > 1e-12) else None
    t_crit = _T_CRIT_95.get(n - 1, 1.96) if n > 1 else None
    half_ci = (t_crit * std_samp / math.sqrt(n)) if (t_crit is not None) else None
    wins = int(np.sum(arr > tol))
    losses = int(np.sum(arr < -tol))
    ties = int(n - wins - losses)
    return {
        "n_sources": n,
        "mean": mean,
        "std": std_pop,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "cohens_dz": dz,
        "ci95_low": float(mean - half_ci) if half_ci is not None else None,
        "ci95_high": float(mean + half_ci) if half_ci is not None else None,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "sign_p": exact_sign_test_p(wins, losses),
    }


def aggregate_per_source_paired(
    rows: list[dict[str, Any]],
    var_a: str,
    var_b: str,
    metric: str,
    *,
    subset_ids: list[str] | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Average 3 seeds per source FIRST, then compute paired source-level statistics."""
    by_key: dict[tuple[str, int, str], float] = {}
    slots_seen: list[str] = []
    for r in rows:
        sid = r["sample_id"]
        if subset_ids is not None and sid not in subset_ids:
            continue
        if sid not in slots_seen:
            slots_seen.append(sid)
        val = r.get(metric)
        if val is not None and math.isfinite(float(val)):
            by_key[(sid, int(r["replicate"]), r["variant"])] = float(val)

    per_source: dict[str, float] = {}
    seed_wins = seed_ties = seed_losses = 0
    for sid in slots_seen:
        seed_deltas = []
        for rep in (0, 1, 2):
            va = by_key.get((sid, rep, var_a))
            vb = by_key.get((sid, rep, var_b))
            if va is not None and vb is not None:
                d = va - vb
                seed_deltas.append(d)
                if d > tol:
                    seed_wins += 1
                elif d < -tol:
                    seed_losses += 1
                else:
                    seed_ties += 1
        if seed_deltas:
            per_source[sid] = float(np.mean(seed_deltas))

    stat = paired_source_summary(list(per_source.values()), tol=tol)
    stat["per_source"] = per_source
    stat["n_seed_pairs_descriptive"] = seed_wins + seed_ties + seed_losses
    stat["seed_wins_descriptive"] = seed_wins
    stat["seed_ties_descriptive"] = seed_ties
    stat["seed_losses_descriptive"] = seed_losses
    return stat


def compute_leave_one_source_out(per_source_deltas: dict[str, float]) -> list[dict[str, Any]]:
    keys = sorted(per_source_deltas.keys())
    if len(keys) < 2:
        return []
    full_vals = np.array([per_source_deltas[k] for k in keys], dtype=np.float64)
    full_mean = float(full_vals.mean())
    total_sum = float(full_vals.sum())
    out = []
    for k in keys:
        rem = np.array([per_source_deltas[o] for o in keys if o != k], dtype=np.float64)
        loo_mean = float(rem.mean())
        out.append({
            "omitted_sample_id": k,
            "source_delta": float(per_source_deltas[k]),
            "share_of_total_delta": float(per_source_deltas[k] / total_sum) if abs(total_sum) > 1e-12 else 0.0,
            "full_mean": full_mean,
            "loo_mean": loo_mean,
            "loo_median": float(np.median(rem)),
            "mean_shift_when_omitted": float(loo_mean - full_mean),
        })
    return out


def compute_factorial_wet_x_streaks(
    rows: list[dict[str, Any]],
    metric: str,
    subset_ids: list[str],
) -> dict[str, Any]:
    """Repeated-measures 2x2 factorial (Wet in {0, 1} x Streaks in {0, 1}) on R9.0..R9.3."""
    mat = []
    for sid in subset_ids:
        vals = []
        ok = True
        for v in R9_MAIN_VARIANTS:
            vs = [float(r[metric]) for r in rows if r["sample_id"] == sid and r["variant"] == v and r.get(metric) is not None]
            if not vs:
                ok = False
                break
            vals.append(float(np.mean(vs)))
        if ok:
            mat.append(vals)
    if not mat:
        return {"n_sources": 0}
    # Columns: [R9.0 (W0,S0), R9.1 (W1,S0), R9.2 (W0,S1), R9.3 (W1,S1)]
    Y = np.asarray(mat, dtype=np.float64)
    n = Y.shape[0]
    src_mean = Y.mean(axis=1, keepdims=True)
    ss_within = float(np.sum((Y - src_mean) ** 2))

    # Contrasts per source
    wet_eff = 0.5 * ((Y[:, 1] - Y[:, 0]) + (Y[:, 3] - Y[:, 2]))
    str_eff = 0.5 * ((Y[:, 2] - Y[:, 0]) + (Y[:, 3] - Y[:, 1]))
    int_eff = (Y[:, 3] - Y[:, 2]) - (Y[:, 1] - Y[:, 0])  # Super-additivity / sub-additivity

    ss_wet = float(n * (wet_eff.mean() ** 2))
    ss_str = float(n * (str_eff.mean() ** 2))
    ss_int = float(0.25 * n * (int_eff.mean() ** 2))

    return {
        "n_sources": n,
        "mean_R9_0": float(Y[:, 0].mean()),
        "mean_R9_1": float(Y[:, 1].mean()),
        "mean_R9_2": float(Y[:, 2].mean()),
        "mean_R9_3": float(Y[:, 3].mean()),
        "eta2_within_wet": float(ss_wet / ss_within) if ss_within > 1e-18 else 0.0,
        "eta2_within_streaks": float(ss_str / ss_within) if ss_within > 1e-18 else 0.0,
        "eta2_within_interaction": float(ss_int / ss_within) if ss_within > 1e-18 else 0.0,
        "main_wet": paired_source_summary(wet_eff.tolist()),
        "main_streaks": paired_source_summary(str_eff.tolist()),
        "interaction": paired_source_summary(int_eff.tolist()),
    }


def compute_factorial_lambda_x_intensity(
    rows: list[dict[str, Any]],
    metric: str,
    subset_ids: list[str],
) -> dict[str, Any]:
    """Repeated-measures 3x3 factorial (lambda_W in {0.25,0.50,0.75} x r in {10,20,30})."""
    lams = (0.25, 0.50, 0.75)
    ints = (10, 20, 30)
    cubes = []
    for sid in subset_ids:
        grid = np.zeros((3, 3), dtype=np.float64)
        ok = True
        for li, lw in enumerate(lams):
            for ii, rint in enumerate(ints):
                v = R9_SENSITIVITY_GRID[(lw, rint)]
                vs = [float(r[metric]) for r in rows if r["sample_id"] == sid and r["variant"] == v and r.get(metric) is not None]
                if not vs:
                    ok = False
                    break
                grid[li, ii] = float(np.mean(vs))
            if not ok:
                break
        if ok:
            cubes.append(grid)
    if not cubes:
        return {"n_sources": 0}
    Y = np.asarray(cubes, dtype=np.float64)  # (N, 3, 3)
    n = Y.shape[0]
    src_mean = Y.mean(axis=(1, 2), keepdims=True)
    ss_within = float(np.sum((Y - src_mean) ** 2))
    grand = float(Y.mean())
    lam_means = Y.mean(axis=(0, 2))
    int_means = Y.mean(axis=(0, 1))
    cell_means = Y.mean(axis=0)

    ss_lam = float(n * 3 * np.sum((lam_means - grand) ** 2))
    ss_int = float(n * 3 * np.sum((int_means - grand) ** 2))
    inter_mat = cell_means - lam_means[:, None] - int_means[None, :] + grand
    ss_inter = float(n * np.sum(inter_mat ** 2))

    # Per-source marginal contrasts
    lam_75_25 = (Y[:, 2, :].mean(axis=1) - Y[:, 0, :].mean(axis=1)).tolist()
    int_30_10 = (Y[:, :, 2].mean(axis=1) - Y[:, :, 0].mean(axis=1)).tolist()
    inter_corner = ((Y[:, 2, 2] - Y[:, 2, 0]) - (Y[:, 0, 2] - Y[:, 0, 0])).tolist()

    return {
        "n_sources": n,
        "marginal_lam25": float(lam_means[0]),
        "marginal_lam50": float(lam_means[1]),
        "marginal_lam75": float(lam_means[2]),
        "marginal_r10": float(int_means[0]),
        "marginal_r20": float(int_means[1]),
        "marginal_r30": float(int_means[2]),
        "eta2_within_lambda": float(ss_lam / ss_within) if ss_within > 1e-18 else 0.0,
        "eta2_within_intensity": float(ss_int / ss_within) if ss_within > 1e-18 else 0.0,
        "eta2_within_interaction": float(ss_inter / ss_within) if ss_within > 1e-18 else 0.0,
        "lam75_minus_lam25": paired_source_summary(lam_75_25),
        "r30_minus_r10": paired_source_summary(int_30_10),
        "inter_corner": paired_source_summary(inter_corner),
    }


def round9_output_cache_key(
    *,
    sample_id: str,
    r42_pixel_hash: str,
    depth_sha256: str,
    variant: str,
    variant_spec: dict[str, Any],
    seed_sha256: str,
    config_sha256: str,
) -> str:
    payload = {
        "algorithm_version": R9_ALGORITHM_VERSION,
        "sample_id": sample_id,
        "r42_pixel_hash": r42_pixel_hash,
        "depth_sha256": depth_sha256,
        "variant": variant,
        "variant_spec": variant_spec,
        "seed_sha256": seed_sha256,
        "config_sha256": config_sha256,
    }
    return digest(canonical_bytes(payload))
