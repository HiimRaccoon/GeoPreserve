"""Read-only RQ2 permission and route comparisons."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from geocera.artifacts import canonical_bytes, digest, file_checksum
from geocera.config import ADAPTIVE_GENERATION
from geocera.evidence.regions import ROADS, SKY
from geocera.experiments.matching import slot_key
from geocera.generation.policy import INPAINT
from geocera.generation.runner import read_png, read_strength
from geocera.shared import blob_for


def read_permissions(row):
    path = Path(row["result_path"]).parent / "permissions.png"
    if file_checksum(path) != row["mask_sha256"]:
        raise ValueError("Permission mask checksum differs")
    caps = read_png(path, (row["height"], row["width"]))[..., 0]
    if np.any(caps > 2):
        raise ValueError("Invalid permission value")
    return caps


STRENGTH_BINS = np.linspace(0, 1, 11)


def distribution(values):
    return {"pixels": int(values.size), "sum": float(values.sum(dtype=np.float64)),
            "histogram": np.histogram(values, bins=STRENGTH_BINS)[0].tolist()}


def compare_strength(rows, caps, source):
    _, regions, masks, _, _ = source
    fields, summaries = [], []
    for row, permission in zip(rows, caps, strict=True):
        if row.get("strength_map_hash"):
            _, strength, ceiling = read_strength(Path(row["result_path"]).parent, row)
        else:
            strength = ceiling = np.zeros(permission.shape, np.float32)
        fields.append(strength)
        repaint = permission == INPAINT
        semantic = {name: np.zeros(permission.shape, dtype=bool) for name in sorted(ROADS | SKY)}
        code = row["executed_condition"]
        if code is not None:
            for region, mask in zip(regions, masks, strict=True):
                label = region["semantic_label"]
                if label in semantic and region["permissions"][code][row["method"]] == "inpaint":
                    semantic[label] |= repaint & mask
        summaries.append({"inpaint_pixels": int(repaint.sum()),
                          "modulated_pixels": int(np.count_nonzero(repaint & (strength < ceiling))),
                          "latent_active_steps": row["latent_active_steps"],
                          "inpaint_mean_steps": row["inpaint_mean_steps"],
                          "semantic": {name: distribution(strength[mask]) for name, mask in semantic.items()}})
    deltas = []
    for field, permission in zip(fields[1:], caps[1:], strict=True):
        repaint = (caps[0] == INPAINT) | (permission == INPAINT)
        deltas.append(distribution(np.abs(field - fields[0])[repaint]))
    return summaries, deltas


def summarize_strength(items, methods):
    def combine(distributions):
        pixels = sum(row["pixels"] for row in distributions)
        histogram = np.sum([row["histogram"] for row in distributions], axis=0).tolist() if pixels else [0] * 10
        return {"pixels": pixels, "mean": sum(row["sum"] for row in distributions) / pixels if pixels else None,
                "histogram": histogram}

    by_method = {}
    for index, method in enumerate(methods):
        values = [row["strength"][index] for row in items]
        repaint = sum(row["inpaint_pixels"] for row in values)
        by_method[method] = {
            "modulated_fraction": sum(row["modulated_pixels"] for row in values) / repaint if repaint else None,
            "inpaint_pixels": repaint,
            "latent_active_steps": [row["latent_active_steps"] for row in values],
            "inpaint_mean_steps": [row["inpaint_mean_steps"] for row in values],
            "semantic": {name: combine([row["semantic"][name] for row in values]) for name in sorted(ROADS | SKY)},
        }
    return {"strength_bin_edges": STRENGTH_BINS.tolist(), "strength_by_method": by_method,
            "absolute_strength_deltas": {method: combine([row["strength_delta"][index] for row in items])
                                         for index, method in enumerate(methods[1:])}}


def diagnostics(data, pools):
    methods = ("B1", "B2", "B3")
    maps = {method: {slot_key(row): row for row in pools[method]} for method in methods}
    flags = {}
    summaries = []
    adaptive = any(row.get("generation_mode") == ADAPTIVE_GENERATION for method in methods for row in pools[method])
    scopes = ["all", "streetclip_wrong", "condition_gain_matched"]
    if adaptive:
        scopes.extend(("streetclip_correct", "positive_margin", "nonpositive_margin"))
    source_pixels = lru_cache(maxsize=1)(data.source) if adaptive else None
    for subset in [*combinations(methods, 2), methods]:
        matched = set.intersection(*(set(maps[method]) for method in subset))
        scoped = defaultdict(list, {
            (group, scope): [] for group in ("All", "Tail", "Medium")
            for scope in scopes
        })
        for key in sorted(matched):
            rows = [maps[method][key] for method in subset]
            conditions = {(row.get("executed_condition"), row.get("gain")) for row in rows}
            if any(row.get("gain") is None for row in rows):
                same_gain = False
            else:
                same_gain = len(conditions) == 1
            source = key[1]
            if source not in flags:
                _, score, _ = blob_for(data.shared_root, data.stages["score"][source])
                flags[source] = score["flags"]
            caps = [read_permissions(row) for row in rows]
            changed = int(np.logical_or.reduce([caps[0] != mask for mask in caps[1:]]).sum())
            item = {"class_id": key[0], "source_id": source, "slot_index": key[2],
                    "changed_pixels": changed, "pixels": caps[0].size,
                    "executed_condition": [row["executed_condition"] for row in rows],
                    "gain": [row["gain"] for row in rows], "route": [row["route"] for row in rows]}
            if adaptive:
                if any(row.get("generation_mode") != ADAPTIVE_GENERATION for row in rows):
                    raise ValueError("RQ2 diagnostics require the same generation mode across methods")
                item["strength"], item["strength_delta"] = compare_strength(rows, caps, source_pixels(source))
            item["match_exclusion"] = (
                "missing_gain" if any(row.get("gain") is None for row in rows)
                else "different_executed_condition_or_gain" if not same_gain else None
            )
            for scope in (rows[0]["group"], "All"):
                scoped[scope, "all"].append(item)
                if flags[source]["top1"] != key[0]:
                    scoped[scope, "streetclip_wrong"].append(item)
                elif adaptive:
                    scoped[scope, "streetclip_correct"].append(item)
                if adaptive:
                    margin = "positive_margin" if flags[source]["margin"] > 0 else "nonpositive_margin"
                    scoped[scope, margin].append(item)
                if same_gain:
                    scoped[scope, "condition_gain_matched"].append(item)
        for (group, scope), items in sorted(scoped.items()):
            pixels = sum(row["pixels"] for row in items)
            summaries.append({"methods": list(subset), "scope": scope, "group": group,
                              "slots": len(items), "total_slots": len(scoped[group, "all"]),
                              "slot_hash": digest(canonical_bytes([
                                  [r["class_id"], r["source_id"], r["slot_index"]] for r in items])),
                              "changed_pixel_fraction": (sum(row["changed_pixels"] for row in items) / pixels
                                                         if pixels else None),
                              "changed_condition_slots": sum(len(set(row["executed_condition"])) > 1
                                                             for row in items),
                              "to_exposure_slots": sum(row["route"][0] == "diffusion"
                                                       and "exposure_only" in row["route"][1:] for row in items),
                              "rows": items})
            if adaptive:
                summaries[-1].update(summarize_strength(items, subset),
                                     changed_gain_slots=sum(len(set(row["gain"])) > 1 for row in items),
                                     changed_route_slots=sum(len(set(row["route"])) > 1 for row in items))
    return summaries
