"""Native-coordinate UI masks shared by dataset preparation and inference."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np

from geocera.artifacts import canonical_bytes


@dataclass(frozen=True)
class Layout:
    layouts: dict
    color: tuple[int, int, int]

    def record(self):
        return {"schema_version": 1, "color": list(self.color), "layouts": self.layouts}

    @classmethod
    def from_record(cls, row):
        if row.get("schema_version") != 1 or row.get("color") != [128,128,128]:
            raise ValueError("UI layout must use schema 1 and RGB(128,128,128)")
        layouts = row.get("layouts")
        if not isinstance(layouts, dict) or not layouts:
            raise ValueError("UI layout has no supported image sizes")
        return cls(layouts, (128,128,128))

    @classmethod
    def read(cls, path: Path):
        return cls.from_record(json.loads(path.read_bytes()))


@dataclass(frozen=True)
class UiPixels:
    fill: np.ndarray
    locked: np.ndarray


def masked_relative_path(image_id):
    path = PurePosixPath(image_id)
    if path.is_absolute() or ".." in path.parts or str(path) != image_id or "\\" in image_id or ":" in image_id:
        raise ValueError("Invalid image ID for UI masking")
    return path.with_suffix(".png").as_posix()


def ui_pixels(layout, width, height):
    profile = layout.layouts.get(f"{width}x{height}")
    if profile is None:
        raise ValueError(f"No UI layout for {width}x{height}")
    return _rasterize(width, height, canonical_bytes(profile))


@lru_cache(maxsize=8)
def _rasterize(width, height, profile_bytes):
    profile = json.loads(profile_bytes)
    filled = np.zeros((height, width), dtype=bool)
    for shape in profile["shapes"]:
        kind = shape["kind"]
        if kind not in {"disk", "capsule"}:
            raise ValueError("Unknown UI mask shape")
        x, y, radius = shape["x"], shape["y"], shape["radius"]
        end_y = shape["end_y"] if kind == "capsule" else y
        if (not all(math.isfinite(v) for v in (x,y,radius,end_y)) or not radius > 0
                or not 0 <= x-radius < x+radius <= width or not 0 <= y-radius <= end_y-radius
                or end_y+radius > height):
            raise ValueError("UI shape exceeds its native image")
        x0,x1 = math.floor(x-radius),math.ceil(x+radius)
        y0,y1 = math.floor(y-radius),math.ceil(end_y+radius)
        ys,xs = np.ogrid[y0:y1,x0:x1]
        centers = ys + .5
        vertical = centers - np.clip(centers, y, end_y)
        filled[y0:y1,x0:x1] |= (xs+.5-x)**2 + vertical**2 <= radius**2
    protected = filled.copy()
    for x0,y0,x1,y1 in profile["existing_right"]:
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Existing UI mask exceeds its native image")
        protected[y0:y1,x0:x1] = True
    if not filled.any():
        raise ValueError("UI layout did not cover any left control pixels")
    filled.setflags(write=False)
    protected.setflags(write=False)
    return UiPixels(filled, protected)


def apply_ui(rgb, ui, color):
    if rgb.shape != (*ui.fill.shape,3) or rgb.dtype != np.uint8:
        raise ValueError("UI masking expects native-size uint8 RGB")
    masked = rgb.copy()
    masked[ui.fill] = color
    return masked


def exclude_ui(keep, light, repaint, locked):
    """Reserve UI pixels in K before constructing the diffusion edit mask."""
    if not (keep.shape == light.shape == repaint.shape == locked.shape):
        raise ValueError("UI and diffusion masks must share the native shape")
    return keep | locked, light & ~locked, repaint & ~locked


def restore_ui(output, source, locked):
    """Copy exact source UI bytes after gain or compositing and before PNG."""
    if output.shape != source.shape or source.shape != (*locked.shape,3):
        raise ValueError("UI and source/output pixels must share the native shape")
    restored = output.copy()
    restored[locked] = source[locked]
    return restored
