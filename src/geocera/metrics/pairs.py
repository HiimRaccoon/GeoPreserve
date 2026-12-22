"""Deterministic, unordered image pairs on locked augmentation slots."""

from collections import defaultdict
from itertools import combinations


def pairs(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    for group in sorted(groups):
        yield from combinations(sorted(groups[group], key=lambda row: (row["class_id"], row["slot_index"])), 2)
