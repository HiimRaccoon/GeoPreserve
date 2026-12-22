"""sRGB transfer functions for the generation pipeline."""

import numpy as np

from geocera.data.ui_mask import restore_ui


def linear(rgb):
    x = np.asarray(rgb, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def rgb_bytes(values):
    x = np.clip(values, 0, 1)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)


def reference(source, gain, ui):
    return restore_ui(rgb_bytes(linear(source / np.float32(255)) * gain), source, ui)
