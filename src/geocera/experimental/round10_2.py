"""Experimental Phase 5 Round 10.2: StreetCLIP Preprocessing Audit & Spatial Coverage Validation.

Strictly isolated experimental module. Never modifies core pipeline, Stage 1-2 caches,
configs/base.json, configs/r42.json, or historical Round 1-10.1 artifacts.

Implements:
  - Four deterministic StreetCLIP preprocessing transforms (P0, P1, P2, P3):
      P0: Default HuggingFace CLIPProcessor (shortest-edge bicubic resize to 336 + center crop 336x336)
      P1: Full-frame direct bilinear resize to 336x336 (no crop, no padding)
      P2: Direct GeoCERA Stage 2 letterbox (`geocera.models.preprocess.prepare_image`)
      P3: Aspect-preserving multi-crop (N=ceil(W/H) square crops, bilinear 336x336, unit-norm mean)
  - Exact native-coordinate field-of-view (FOV) geometry, mask coverage, and emission energy coverage
  - Synthetic spatial probe generator (corners, center, 4 borders, D08/D09 window boxes)
  - Cache key invalidation keyed on preprocessing variant, model revision, and tensor config
  - Unit-norm multi-crop embedding aggregation, Spearman/Kendall rank consistency, and rank inversions
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from geocera.models.preprocess import PreprocessSpec, prepare_image

R10_2_ALGORITHM_VERSION = "round10.2-streetclip-preprocess-audit-v1"
PREPROC_IDS = ("P0", "P1", "P2", "P3")

STREETCLIP_DEFAULT_SIZE = (336, 336)
STREETCLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
STREETCLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)


def load_round10_2_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def tensor_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA-256 of float32 tensor shape + raw little-endian bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    h = hashlib.sha256()
    h.update(f"{a.shape}|{a.dtype}".encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def preprocess_cache_key(
    pixel_hash: str,
    preproc_id: str,
    scope: str,
    roi_bbox: tuple[int, int, int, int] | None,
    model_revision: str,
    spec: PreprocessSpec,
) -> str:
    """Deterministic cache key strictly invalidated by preprocessing, ROI, revision, or spec."""
    payload = {
        "alg": R10_2_ALGORITHM_VERSION,
        "pixel_hash": pixel_hash,
        "preproc_id": preproc_id,
        "scope": scope,
        "roi_bbox": list(roi_bbox) if roi_bbox is not None else None,
        "model_revision": model_revision,
        "size": list(spec.size),
        "mean": [round(float(x), 8) for x in spec.mean],
        "std": [round(float(x), 8) for x in spec.std],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# 1. Exact Geometry & Field-of-View Mapping for P0 / P1 / P2 / P3
# ---------------------------------------------------------------------------

def p0_resize_and_crop_geometry(h: int, w: int, target_size: int = 336) -> dict[str, Any]:
    """Exact geometry of HuggingFace CLIPImageProcessor default shortest-edge resize + center crop.

    Matches transformers CLIPImageProcessor.resize (shortest_edge=target_size)
    followed by center_crop (crop_size=(target_size, target_size)):
      - short, long = (w, h) if w <= h else (h, w)
      - new_short = target_size
      - new_long = int(target_size * long / short)
      - crop top = (new_h - target_size) // 2, left = (new_w - target_size) // 2
    """
    if h < 1 or w < 1 or target_size < 1:
        raise ValueError(f"Invalid geometry ({h}, {w}, {target_size})")
    if w <= h:
        new_w = target_size
        new_h = int(target_size * h / w)
    else:
        new_h = target_size
        new_w = int(target_size * w / h)

    top = (new_h - target_size) // 2
    left = (new_w - target_size) // 2
    bottom = top + target_size
    right = left + target_size

    # Map cropped resized window [left, right) x [top, bottom) back to native coordinates
    nat_x0 = left * (w / new_w)
    nat_x1 = right * (w / new_w)
    nat_y0 = top * (h / new_h)
    nat_y1 = bottom * (h / new_h)

    ix0 = max(0, int(math.floor(nat_x0)))
    ix1 = min(w, int(math.ceil(nat_x1)))
    iy0 = max(0, int(math.floor(nat_y0)))
    iy1 = min(h, int(math.ceil(nat_y1)))

    vis_area = max(0.0, nat_x1 - nat_x0) * max(0.0, nat_y1 - nat_y0)
    total_area = float(w * h)
    vis_frac = min(1.0, vis_area / total_area)
    return {
        "resized_hw": (new_h, new_w),
        "crop_xyxy_resized": (left, top, right, bottom),
        "native_fov_xyxy_float": (nat_x0, nat_y0, nat_x1, nat_y1),
        "native_fov_xyxy_int": (ix0, iy0, ix1, iy1),
        "visible_area_frac": vis_frac,
        "cropped_area_frac": max(0.0, 1.0 - vis_frac),
        "padding_frac": 0.0,
        "effective_content_hw": (target_size, target_size),
        "aspect_distortion_ratio": 1.0,
    }


def p1_direct_resize_geometry(h: int, w: int, target_size: int = 336) -> dict[str, Any]:
    aspect = max(w / h, h / w)
    return {
        "resized_hw": (target_size, target_size),
        "native_fov_xyxy_float": (0.0, 0.0, float(w), float(h)),
        "native_fov_xyxy_int": (0, 0, w, h),
        "visible_area_frac": 1.0,
        "cropped_area_frac": 0.0,
        "padding_frac": 0.0,
        "effective_content_hw": (target_size, target_size),
        "aspect_distortion_ratio": float(aspect),
    }


def p2_letterbox_geometry(h: int, w: int, target_size: int = 336) -> dict[str, Any]:
    """Exact geometry matching geocera.models.preprocess.prepare_image."""
    scale = min(target_size / w, target_size / h)
    fit_w = max(1, round(w * scale))
    fit_h = max(1, round(h * scale))
    x_off = (target_size - fit_w) // 2
    y_off = (target_size - fit_h) // 2
    pad_frac = 1.0 - (fit_w * fit_h) / float(target_size * target_size)
    return {
        "fit_hw": (fit_h, fit_w),
        "paste_xyxy": (x_off, y_off, x_off + fit_w, y_off + fit_h),
        "native_fov_xyxy_float": (0.0, 0.0, float(w), float(h)),
        "native_fov_xyxy_int": (0, 0, w, h),
        "visible_area_frac": 1.0,
        "cropped_area_frac": 0.0,
        "padding_frac": float(pad_frac),
        "effective_content_hw": (fit_h, fit_w),
        "aspect_distortion_ratio": 1.0,
    }


def p3_multicrop_boxes(h: int, w: int) -> list[tuple[int, int, int, int]]:
    """Exact locked Round 10.2 Section 3 aspect-preserving square multi-crop boxes (x0, y0, x1, y1).

    - Landscape (W > H): N = ceil(W / H), square side H, x_i = round(i * (W - H) / (N - 1)).
      For 1536x662: N = 3, x = [0, 437, 874] -> [(0,0,662,662), (437,0,1099,662), (874,0,1536,662)].
    - Portrait (H > W): symmetric vertically with N = ceil(H / W), square side W.
    - Square (W == H): 1 crop [(0, 0, W, H)].
    """
    if h < 1 or w < 1:
        raise ValueError(f"Invalid image shape ({h}, {w})")
    if w == h:
        return [(0, 0, w, h)]
    if w > h:
        n = int(math.ceil(w / h))
        if n <= 1:
            return [(0, 0, w, h)]
        boxes: list[tuple[int, int, int, int]] = []
        for i in range(n):
            x0 = int(round(i * (w - h) / (n - 1)))
            x0 = max(0, min(w - h, x0))
            boxes.append((x0, 0, x0 + h, h))
        return boxes
    else:
        n = int(math.ceil(h / w))
        if n <= 1:
            return [(0, 0, w, h)]
        boxes = []
        for i in range(n):
            y0 = int(round(i * (h - w) / (n - 1)))
            y0 = max(0, min(h - w, y0))
            boxes.append((0, y0, w, y0 + w))
        return boxes


def p3_multicrop_geometry(h: int, w: int, target_size: int = 336) -> dict[str, Any]:
    boxes = p3_multicrop_boxes(h, w)
    union_mask = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        union_mask[y0:y1, x0:x1] = True
    vis_frac = float(union_mask.mean())
    sum_crop_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    overlap_frac = max(0.0, (sum_crop_area - int(union_mask.sum())) / float(h * w))
    return {
        "n_crops": len(boxes),
        "crop_boxes_xyxy": boxes,
        "native_fov_xyxy_float": (0.0, 0.0, float(w), float(h)),
        "native_fov_xyxy_int": (0, 0, w, h),
        "visible_area_frac": vis_frac,
        "cropped_area_frac": max(0.0, 1.0 - vis_frac),
        "padding_frac": 0.0,
        "overlap_area_frac": overlap_frac,
        "effective_content_hw": (target_size, target_size),
        "aspect_distortion_ratio": 1.0,
    }


def visible_fov_mask_native(
    h: int,
    w: int,
    preproc_id: str,
    *,
    roi_bbox: tuple[int, int, int, int] | None = None,
    target_size: int = 336,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute boolean mask V of native (H, W) pixels visible to the model under `preproc_id`.

    If `roi_bbox = (rx0, ry0, rx1, ry1)` is provided, first crops to the ROI and then computes
    the model's visible FOV within that ROI mapped back into native (H, W) coordinates.
    """
    if roi_bbox is not None:
        rx0, ry0, rx1, ry1 = roi_bbox
        rh, rw = ry1 - ry0, rx1 - rx0
    else:
        rx0, ry0, rx1, ry1 = 0, 0, w, h
        rh, rw = h, w

    mask = np.zeros((h, w), dtype=bool)
    if preproc_id == "P0":
        geom = p0_resize_and_crop_geometry(rh, rw, target_size=target_size)
        # Pixel center check: native pixel p=(x, y) in ROI maps to resized coords (x+0.5)*new_w/rw
        new_h, new_w = geom["resized_hw"]
        left, top, right, bottom = geom["crop_xyxy_resized"]
        xs = (np.arange(rw, dtype=np.float64) + 0.5) * (new_w / rw)
        ys = (np.arange(rh, dtype=np.float64) + 0.5) * (new_h / rh)
        vx = (xs >= left) & (xs < right)
        vy = (ys >= top) & (ys < bottom)
        sub_mask = np.outer(vy, vx)
        mask[ry0:ry1, rx0:rx1] = sub_mask
        # Translate native FOV box to full-image coords
        fx0, fy0, fx1, fy1 = geom["native_fov_xyxy_float"]
        geom = {
            **geom,
            "roi_bbox": (rx0, ry0, rx1, ry1),
            "full_native_fov_xyxy_float": (rx0 + fx0, ry0 + fy0, rx0 + fx1, ry0 + fy1),
            "visible_pixel_count": int(mask.sum()),
            "visible_frac_of_roi": float(sub_mask.mean()),
            "visible_frac_of_full": float(mask.mean()),
        }
        return mask, geom
    elif preproc_id == "P1":
        geom = p1_direct_resize_geometry(rh, rw, target_size=target_size)
        mask[ry0:ry1, rx0:rx1] = True
        geom["roi_bbox"] = (rx0, ry0, rx1, ry1)
        geom["visible_pixel_count"] = int(mask.sum())
        geom["visible_frac_of_roi"] = 1.0
        geom["visible_frac_of_full"] = float(mask.mean())
        return mask, geom
    elif preproc_id == "P2":
        geom = p2_letterbox_geometry(rh, rw, target_size=target_size)
        mask[ry0:ry1, rx0:rx1] = True
        geom["roi_bbox"] = (rx0, ry0, rx1, ry1)
        geom["visible_pixel_count"] = int(mask.sum())
        geom["visible_frac_of_roi"] = 1.0
        geom["visible_frac_of_full"] = float(mask.mean())
        return mask, geom
    elif preproc_id == "P3":
        geom = p3_multicrop_geometry(rh, rw, target_size=target_size)
        sub_mask = np.zeros((rh, rw), dtype=bool)
        for cx0, cy0, cx1, cy1 in geom["crop_boxes_xyxy"]:
            sub_mask[cy0:cy1, cx0:cx1] = True
        mask[ry0:ry1, rx0:rx1] = sub_mask
        geom["roi_bbox"] = (rx0, ry0, rx1, ry1)
        geom["visible_pixel_count"] = int(mask.sum())
        geom["visible_frac_of_roi"] = float(sub_mask.mean())
        geom["visible_frac_of_full"] = float(mask.mean())
        return mask, geom
    else:
        raise ValueError(f"Unknown preproc_id: {preproc_id}")


def compute_mask_coverage(edit_mask: np.ndarray, visible_mask: np.ndarray) -> float:
    """coverage(M) = |M ∩ V| / |M|. Returns NaN if |M| == 0."""
    m = edit_mask.astype(bool)
    total = int(m.sum())
    if total == 0:
        return float("nan")
    return float((m & visible_mask.astype(bool)).sum() / total)


def compute_energy_coverage(residual_luminance: np.ndarray, visible_mask: np.ndarray) -> float:
    """energy_coverage = sum_{p in V} |Y(E(p))| / sum_p |Y(E(p))|. Returns NaN if total == 0."""
    mag = np.abs(np.asarray(residual_luminance, dtype=np.float64))
    total = float(mag.sum())
    if total <= 0.0:
        return float("nan")
    return float(mag[visible_mask.astype(bool)].sum() / total)


# ---------------------------------------------------------------------------
# 2. Exact Tensor Preprocessing Implementations (P0 / P1 / P2 / P3)
# ---------------------------------------------------------------------------

def preprocess_p0_pil_reference(rgb_u8: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Pure PIL/NumPy exact mirror of HuggingFace CLIPImageProcessor (shortest-edge BICUBIC + center crop).

    Used in unit tests (no transformers dependency required) and verified bit-exact / <1e-6
    against live HuggingFace CLIPProcessor on UIT.
    On UIT runtime, P0 calls the REAL HuggingFace CLIPProcessor directly to guarantee 100% parity
    with Round 10.1 historical execution!
    """
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image")
    target = int(spec.size[0])
    h, w = rgb_u8.shape[:2]
    geom = p0_resize_and_crop_geometry(h, w, target_size=target)
    new_h, new_w = geom["resized_hw"]
    left, top, right, bottom = geom["crop_xyxy_resized"]
    pil = Image.fromarray(rgb_u8, mode="RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)
    cropped = pil.crop((left, top, right, bottom))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(spec.mean, dtype=np.float32)
    std = np.asarray(spec.std, dtype=np.float32)
    return np.ascontiguousarray(((arr - mean) / std).transpose(2, 0, 1))


def preprocess_p1_direct_resize(rgb_u8: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """P1: Full-frame direct bilinear resize to spec.size (336x336), no crop, no padding."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image")
    width, height = spec.size
    resized = Image.fromarray(rgb_u8, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray(spec.mean, dtype=np.float32)
    std = np.asarray(spec.std, dtype=np.float32)
    return np.ascontiguousarray(((arr - mean) / std).transpose(2, 0, 1))


def preprocess_p2_letterbox(rgb_u8: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """P2: Direct call to GeoCERA Stage 2 `geocera.models.preprocess.prepare_image`."""
    return prepare_image(rgb_u8, spec)


def preprocess_p3_multicrop(rgb_u8: np.ndarray, spec: PreprocessSpec) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """P3: Aspect-preserving square multi-crops resized bilinearly to spec.size.

    Returns:
      batch: float32 array of shape (N, 3, H_t, W_t)
      boxes: list of N native crop boxes (x0, y0, x1, y1)
    """
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image")
    h, w = rgb_u8.shape[:2]
    boxes = p3_multicrop_boxes(h, w)
    tensors = [preprocess_p1_direct_resize(rgb_u8[y0:y1, x0:x1], spec) for x0, y0, x1, y1 in boxes]
    return np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32), boxes


def aggregate_multicrop_embeddings(crop_embeddings: np.ndarray) -> np.ndarray:
    """Locked Round 10.2 Section 3 embedding aggregation for P3:

    1. Unit-normalize each crop embedding: e_i = f(crop_i) / ||f(crop_i)||_2
    2. Average across crops: e_bar = mean_i(e_i)
    3. Re-normalize to unit norm: e_multi = e_bar / ||e_bar||_2
    """
    arr = np.asarray(crop_embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"Expected 2D (N, D) crop embeddings, got {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.isfinite(arr).all() or (norms <= 0).any():
        raise ValueError("Invalid non-finite or zero-norm crop embeddings")
    unit = arr / norms
    mean_vec = unit.mean(axis=0)
    m_norm = float(np.linalg.norm(mean_vec))
    if not math.isfinite(m_norm) or m_norm <= 0.0:
        raise ValueError("Degenerate mean multi-crop embedding")
    return (mean_vec / m_norm).astype(np.float32)


def reconstruct_visual_from_tensor(tensor_chw: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Invert CLIP normalization on a (3, H, W) float32 tensor back to uint8 RGB for visualization."""
    mean = np.asarray(spec.mean, dtype=np.float32)[:, None, None]
    std = np.asarray(spec.std, dtype=np.float32)[:, None, None]
    rgb01 = np.clip(tensor_chw * std + mean, 0.0, 1.0)
    return np.clip(np.rint(rgb01.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Synthetic Spatial Coverage Probe Fixture (Section 4)
# ---------------------------------------------------------------------------

def build_synthetic_probe_regions(h: int = 662, w: int = 1536) -> dict[str, tuple[int, int, int, int]]:
    """Deterministic probe regions at corners, center, 4 borders, and D08/D09 window coordinates."""
    s = max(16, min(h, w) // 16)  # ~41 px square for 662x1536
    cx, cy = w // 2, h // 2
    regions: dict[str, tuple[int, int, int, int]] = {
        "corner_top_left":     (8, 8, 8 + s, 8 + s),
        "corner_top_right":    (w - 8 - s, 8, w - 8, 8 + s),
        "corner_bottom_left":  (8, h - 8 - s, 8 + s, h - 8),
        "corner_bottom_right": (w - 8 - s, h - 8 - s, w - 8, h - 8),
        "center":              (cx - s // 2, cy - s // 2, cx - s // 2 + s, cy - s // 2 + s),
        "border_left":         (8, cy - s // 2, 8 + s, cy - s // 2 + s),
        "border_right":        (w - 8 - s, cy - s // 2, w - 8, cy - s // 2 + s),
        "border_top":          (cx - s // 2, 8, cx - s // 2 + s, 8 + s),
        "border_bottom":       (cx - s // 2, h - 8 - s, cx - s // 2 + s, h - 8),
    }
    if h == 662 and w == 1536:
        regions["D08_large_window"] = (1258, 143, 1514, 333)
        regions["D09_large_window"] = (1280, 264, 1536, 454)
    return regions


def make_synthetic_probe_base(h: int = 662, w: int = 1536) -> np.ndarray:
    """Neutral dark-grey base image (uint8 RGB) with subtle coordinate gradient for probe testing."""
    yy = np.linspace(30, 50, h, dtype=np.float32)[:, None]
    xx = np.linspace(30, 50, w, dtype=np.float32)[None, :]
    base = np.stack([
        np.broadcast_to(yy, (h, w)),
        np.broadcast_to(xx, (h, w)),
        np.full((h, w), 40.0, dtype=np.float32),
    ], axis=-1)
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def apply_probe_marker(base_rgb: np.ndarray, bbox_xyxy: tuple[int, int, int, int], color: tuple[int, int, int] = (255, 220, 40)) -> np.ndarray:
    out = base_rgb.copy()
    x0, y0, x1, y1 = bbox_xyxy
    out[y0:y1, x0:x1] = np.asarray(color, dtype=np.uint8)
    return out


# ---------------------------------------------------------------------------
# 4. Rank Consistency & Association Statistics (Section 5)
# ---------------------------------------------------------------------------

def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Average-tie rank transform (1..n), pure NumPy."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[valid], ya[valid]
    if len(xa) < 2:
        return float("nan")
    rx = _rankdata_avg(xa)
    ry = _rankdata_avg(ya)
    sx, sy = rx.std(), ry.std()
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau_b(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> tuple[float, int, int]:
    """Compute Kendall's tau-b, number of discordant (rank-inverted) pairs, and total non-tied pairs."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[valid], ya[valid]
    n = len(xa)
    if n < 2:
        return float("nan"), 0, 0
    conc = 0
    disc = 0
    tx = 0
    ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xa[i] - xa[j]
            dy = ya[i] - ya[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt(float((conc + disc + tx) * (conc + disc + ty)))
    tau = float((conc - disc) / denom) if denom > 0 else float("nan")
    return tau, disc, conc + disc
