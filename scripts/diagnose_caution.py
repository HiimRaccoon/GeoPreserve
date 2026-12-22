"""Read-only CPU routing diagnostic for the three GeoCERA caution policies."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from geocera.artifacts import canonical_bytes, digest, file_checksum, open_artifact, read_records
from geocera.config import load_config
from geocera.data.slots import CONDITIONS
from geocera.evidence.regions import ROADS, SKY
from geocera.evidence.scoring import ORDER
from geocera.shared import blob_for, decode_masks, load_rgb, locked_inputs


POLICIES = ("C0", "C1", "C2")
METHODS = ("B1", "B2", "B3")
GROUPS = ("All", "Tail", "Medium")
EXPOSURE = "Exposure Only"
OUTCOMES = (*CONDITIONS, EXPOSURE)
KEEP, LIGHT, INPAINT = (ORDER[code] for code in ("keep", "light_only", "inpaint"))


def region_permission(policy, method, condition, region, flags, controls_min):
    original = ORDER[region["permissions"][condition][method]]
    if (policy == "C0" or region["semantic_label"] not in ROADS or condition == "A"
            or not flags["caution_reasons"] or flags["all_scores_uninformative"]):
        return original
    if policy == "C1":
        if method == "B1" or region["too_small"] or len(region["controls"]) < controls_min:
            return original
        u = region[method]["u"]
        remove_caution_cap = u is not None and u <= .25
    else:
        remove_caution_cap = flags["margin"] > 0
    if remove_caution_cap and (method == "B1" or region[method]["cap"] == "semantic"):
        return INPAINT
    return original


def permission_map(caps, masks, protected):
    unset = ORDER["semantic"]
    result = np.full(protected.shape, unset, dtype=np.uint8)
    for cap, mask in zip(caps, masks, strict=True):
        np.minimum(result, cap, out=result, where=mask)
    result[protected | (result == unset)] = KEEP
    return result


def feasible_conditions(overcast, other, sky, road, brightness, covered, cfg, stride):
    if covered >= cfg["covered_fraction"]:
        return set()

    def edit_ok(permissions):
        edit = permissions != KEEP
        return (cfg["min_edit_fraction"] <= edit.mean() < 1
                and edit[::stride, ::stride].any())

    feasible = set()
    minimum = cfg["min_inpaint_fraction"]
    if edit_ok(overcast) and ((overcast == INPAINT) & sky).mean() >= minimum:
        feasible.add("A")
    if edit_ok(other):
        repaint = other == INPAINT
        if (repaint & road).mean() >= minimum:
            feasible.add("B")
        if (repaint & (sky | road)).mean() >= minimum:
            feasible.add("C")
            if brightness > cfg["night_median"]:
                feasible.add("D")
    return feasible


def select_route(requested, order, feasible, used):
    if requested in feasible:
        return requested
    start = order.index(requested) + 1
    candidates = [code for code in order[start:] + order[:start] if code in feasible]
    return next((code for code in candidates if code not in used),
                candidates[0] if candidates else EXPOSURE)


def source_masks(args, image_id, source, segment_row, score_row, *, segmentation=None):
    if segmentation is None:
        segmentation = blob_for(args.shared, segment_row)
    _, scene_data, packed = segmentation
    objects, protected = decode_masks(scene_data, packed)
    _, score, _ = blob_for(args.shared, score_row)
    _, raw, arrays = blob_for(args.shared, score["raw_artifact"])
    shape = (source["height"], source["width"])
    cached_ids = [row["region_id"] for row in raw["regions"]]
    if (raw["segmentation_sha256"] != segment_row["sha256"]
            or raw["source"] != image_id or score["source_id"] != image_id
            or score["class_id"] != source["class_id"] or tuple(raw["shape"]) != shape
            or protected.shape != shape or scene_data["ui_layout_hash"] != source["ui_layout_hash"]
            or [row["region_id"] for row in score["regions"]] != cached_ids):
        raise ValueError(f"Inconsistent locked source or mask lineage for {image_id}")
    masks = np.unpackbits(arrays["masks"], axis=1, count=protected.size).reshape(len(cached_ids), *shape)
    masks = masks.view(bool)
    if np.any(masks & protected):
        raise ValueError(f"Scoring masks intersect protected pixels for {image_id}")
    scene = [index for index, row in enumerate(scene_data["regions"]) if row["tier"] == "scene"]
    covered = objects[scene].any(axis=0).mean()
    return score, masks, protected, covered


def source_routes(score, masks, protected, covered, brightness, cfg):
    regions = score["regions"]
    sky = masks[[idx for idx, row in enumerate(regions) if row["semantic_label"] in SKY]].any(axis=0)
    road = masks[[idx for idx, row in enumerate(regions) if row["semantic_label"] in ROADS]].any(axis=0)
    maps = {None: np.zeros(protected.shape, dtype=np.uint8)}
    layouts, feasible = {}, {}
    for policy, method in product(POLICIES, METHODS):
        keys = {}
        for code in "AB":
            caps = tuple(region_permission(policy, method, code, row, score["flags"],
                                           cfg["evidence"]["controls_min"]) for row in regions)
            if caps not in maps:
                maps[caps] = permission_map(caps, masks, protected)
            keys[code] = caps
        layouts[policy, method] = {"A": keys["A"], **dict.fromkeys("BCD", keys["B"]), EXPOSURE: None}
        feasible[policy, method] = feasible_conditions(
            maps[keys["A"]], maps[keys["B"]], sky, road, brightness, covered,
            cfg["routing"], cfg["diffusion"]["pad_multiple"],
        )
    return maps, layouts, feasible


def mean_area(total, slots):
    return total / slots if slots else None


def simulate(args, inputs, slots, groups, segment_rows, score_rows, cfg):
    source_slots = defaultdict(list)
    for row in slots:
        source_slots[row["source_id"]].append(row)
    route_counts, denominators, rain = Counter(), Counter(), Counter()
    area = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    diffusion_area = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    pixel_pairs = Counter()
    pairs = (*combinations(METHODS, 2), METHODS)
    for index, (image_id, planned) in enumerate(sorted(source_slots.items()), 1):
        source = inputs.train[image_id]
        group = groups[source["class_id"]]
        rgb = load_rgb(args.dataset, source)
        brightness = float(np.median(rgb.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000
        score, masks, protected, covered = source_masks(
            args, image_id, source, segment_rows[image_id], score_rows[image_id])
        maps, layouts, feasible = source_routes(score, masks, protected, covered, brightness, cfg)
        areas = {key: np.bincount(mask.ravel(), minlength=3) / mask.size for key, mask in maps.items()}
        diffs = {}
        used = defaultdict(set)
        for scope in ("All", group):
            denominators[scope, "sources"] += 1
            denominators[scope, "pixels"] += protected.size * len(planned)
            denominators[scope, "slots"] += len(planned)
            for (policy, method), allowed in feasible.items():
                if "B" in allowed:
                    rain[scope, policy, method, "feasible"] += 1
                    rain[scope, policy, method, "feasible_nonpositive_margin"] += score["flags"]["margin"] <= 0
        for slot in sorted(planned, key=lambda row: row["slot_index"]):
            requested = slot["requested_condition"]
            executed = {}
            for (policy, method), allowed in feasible.items():
                route = select_route(requested, slot["condition_order"], allowed, used[policy, method])
                executed[policy, method] = route
                used[policy, method].add(route)
                for scope in ("All", group):
                    key = (scope, policy, method)
                    route_counts[*key, requested, route] += 1
                    area[key] += areas[layouts[policy, method][route]]
                    if route != EXPOSURE:
                        diffusion_area[key] += areas[layouts[policy, method][route]]
                    if route == "B" and score["flags"]["margin"] <= 0:
                        rain[*key, "executed_slots_nonpositive_margin"] += 1
            for policy, compare in product(POLICIES, ("executed", "requested")):
                selected = {method: layouts[policy, method][
                    executed[policy, method] if compare == "executed" else requested] for method in METHODS}
                for pair in pairs:
                    keys = tuple(selected[method] for method in pair)
                    if keys not in diffs:
                        first = maps[keys[0]]
                        changed = first != maps[keys[1]]
                        if len(keys) == 3:
                            changed |= first != maps[keys[2]]
                        diffs[keys] = int(np.count_nonzero(changed))
                    for scope in ("All", group):
                        pixel_pairs[scope, policy, compare, pair] += diffs[keys]
        if index % 100 == 0:
            print(f"{index}/{len(source_slots)} sources", flush=True)

    summary, transitions, differences = [], [], []
    names = ("keep", "light", "inpaint")
    for scope, policy, method in product(GROUPS, POLICIES, METHODS):
        key = (scope, policy, method)
        total = denominators[scope, "slots"]
        counts = [sum(route_counts[*key, requested, executed] for requested in CONDITIONS)
                  for executed in OUTCOMES]
        if sum(counts) != total:
            raise ValueError(f"Route totals differ from locked slots: {key}")
        active = total - counts[-1]
        entry = {"group": scope, "policy": policy, "method": method,
                 "slots": total, "sources": denominators[scope, "sources"]}
        for outcome, count in zip((*CONDITIONS, "exposure"), counts, strict=True):
            entry[f"{outcome}_count"] = count
            entry[f"{outcome}_rate"] = count / total
        for name, overall, diffusion in zip(names, area[key], diffusion_area[key], strict=True):
            entry[f"mean_{name}"] = overall / total
            entry[f"mean_{name}_diffusion_only"] = mean_area(diffusion, active)
        entry.update({field: rain[*key, metric] for field, metric in (
            ("rain_feasible_sources", "feasible"),
            ("rain_feasible_sources_nonpositive_margin", "feasible_nonpositive_margin"),
            ("rain_executed_slots_nonpositive_margin", "executed_slots_nonpositive_margin"),
        )})
        summary.append(entry)
        for req in CONDITIONS:
            requested_count = sum(route_counts[*key, req, out] for out in OUTCOMES)
            for out in OUTCOMES:
                count = route_counts[*key, req, out]
                transitions.append({"group": scope, "policy": policy, "method": method, "requested": req,
                                    "executed": out, "count": count, "requested_count": requested_count,
                                    "rate_within_requested": mean_area(count, requested_count)})
    for scope, policy, compare, pair in product(GROUPS, POLICIES, ("executed", "requested"), pairs):
        changed = pixel_pairs[scope, policy, compare, pair]
        total = denominators[scope, "pixels"]
        differences.append({"group": scope, "policy": policy, "basis": compare,
                            "comparison": "/".join(pair), "different_pixels": changed, "pixels": total,
                            "rate": changed / total})
    return summary, transitions, differences


def locked_run(args):
    cfg = load_config(args.config).scientific
    inputs = locked_inputs(args.stage0, require_ui=True)
    manifest = open_artifact(args.shared / "runs" / "baseline" / "shared-manifest.jsonl", "shared_manifest")
    if (manifest.sha256 != args.shared_sha256 or manifest.metadata.config_hash != digest(canonical_bytes(cfg))
            or manifest.metadata.input_hashes != {**inputs.hashes, "model_lock": file_checksum(args.model_lock)}):
        raise ValueError("Locked shared manifest does not match the split, config and pinned model lock")
    records = read_records(manifest)
    stages = {}
    for stage in ("segment", "score"):
        rows = [row for row in records if row["stage"] == stage]
        stages[stage] = {row["image_id"]: row for row in rows}
        if len(stages[stage]) != len(rows) or stages[stage].keys() != set(inputs.sources):
            raise ValueError(f"Invalid locked {stage} source coverage")
    slots_ref = open_artifact(args.stage0 / "slots.jsonl", "slots")
    class_ref = open_artifact(args.stage0 / "class-summary.jsonl", "class_summary")
    if slots_ref.sha256 != inputs.hashes["slots"] or class_ref.sha256 != inputs.hashes["class-summary"]:
        raise ValueError("Slot plan or class summary differs from the shared manifest")
    slots = read_records(slots_ref)
    groups = {row["class_id"]: row["group"] for row in read_records(class_ref)}
    if (len({row["slot_id"] for row in slots}) != len(slots)
            or {row["source_id"] for row in slots} != set(inputs.sources)
            or any(groups[row["class_id"]] not in GROUPS[1:] for row in slots)):
        raise ValueError("Invalid slots or locked class groups")
    provenance = {"slots": len(slots), "sources": len(inputs.sources), "shared": manifest.sha256,
                  "split": inputs.hashes["split-lock"], "slot_plan": slots_ref.sha256}
    return inputs, slots, groups, stages, cfg, provenance


def write_results(args, outputs, provenance):
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        with (args.out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({**provenance, "csv": {name: file_checksum(args.out / name) for name in outputs}},
                     sort_keys=True))


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    for path in ("config", "stage0", "shared", "model-lock", "dataset", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--shared-sha256", required=True)
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.stage0, args.shared, args.dataset)):
        parser.error("Output directory must be separate from the locked input directories")
    return args


def run(args):
    inputs, slots, groups, stages, cfg, provenance = locked_run(args)
    data = simulate(args, inputs, slots, groups, stages["segment"], stages["score"], cfg)
    names = ("routing-summary.csv", "requested-to-executed.csv", "pixel-disagreement.csv")
    write_results(args, dict(zip(names, data, strict=True)), provenance)


def main():
    run(parse_args(__doc__))


if __name__ == "__main__":
    main()
