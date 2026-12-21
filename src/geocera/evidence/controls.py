"""Uniform translation samples for native-coordinate area controls."""

import random
import numpy as np


def control_positions(mask, seed, limit=8):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return []
    left, up = int(xs.min()), int(ys.min())
    right = mask.shape[1] - 1 - int(xs.max())
    down = mask.shape[0] - 1 - int(ys.max())
    columns, rows = left + right + 1, up + down + 1
    origin = up * columns + left
    population = columns * rows - 1
    offsets = []
    for index in random.Random(seed).sample(range(population), min(limit, population)):
        position = index + (index >= origin)
        y, x = divmod(position, columns)
        offsets.append((x - left, y - up))
    return offsets


def shifted_mask(mask, offset):
    dx, dy = offset
    return np.roll(mask, (dy, dx), axis=(0, 1))


def mask_iou(first, second):
    intersection = np.count_nonzero(first & second)
    total = np.count_nonzero(first) + np.count_nonzero(second) - intersection
    if not total:
        raise ValueError("IoU is undefined for two empty masks")
    return intersection / total
