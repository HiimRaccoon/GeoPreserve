"""Read-only RQ2 permission and route comparisons."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from geocera.artifacts import canonical_bytes, digest, file_checksum
from geocera.experiments.matching import slot_key
from geocera.generation.runner import read_png
from geocera.shared import blob_for


def read_permissions(row):
    path = Path(row["result_path"]).parent / "permissions.png"
    if file_checksum(path) != row["mask_sha256"]:
        raise ValueError("Permission mask checksum differs")
    caps = read_png(path, (row["height"], row["width"]))[..., 0]
    if np.any(caps > 2):
        raise ValueError("Invalid permission value")
    return caps


def diagnostics(data, pools):
    methods = ("B1", "B2", "B3")
    maps = {method: {slot_key(row): row for row in pools[method]} for method in methods}
    flags = {}
    summaries = []
    for subset in [*combinations(methods, 2), methods]:
        matched = set.intersection(*(set(maps[method]) for method in subset))
        scoped = defaultdict(list, {
            (group, scope): [] for group in ("All", "Tail", "Medium")
            for scope in ("all", "streetclip_wrong", "condition_gain_matched")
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
                flags[source] = score["flags"]["top1"] != key[0]
            caps = [read_permissions(row) for row in rows]
            changed = int(np.logical_or.reduce([caps[0] != mask for mask in caps[1:]]).sum())
            item = {"class_id": key[0], "source_id": source, "slot_index": key[2],
                    "changed_pixels": changed, "pixels": caps[0].size,
                    "executed_condition": [row["executed_condition"] for row in rows],
                    "gain": [row["gain"] for row in rows], "route": [row["route"] for row in rows]}
            item["match_exclusion"] = (
                "missing_gain" if any(row.get("gain") is None for row in rows)
                else "different_executed_condition_or_gain" if not same_gain else None
            )
            for scope in (rows[0]["group"], "All"):
                scoped[scope, "all"].append(item)
                if flags[source]:
                    scoped[scope, "streetclip_wrong"].append(item)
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
    return summaries
