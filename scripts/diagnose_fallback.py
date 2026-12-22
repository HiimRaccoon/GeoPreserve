"""C2 CPU-only fallback attribution and inpaint-threshold sensitivity."""

from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np

from geocera.evidence.regions import ROADS, SKY, permission_ceiling
from geocera.evidence.scoring import ORDER
from geocera.shared import blob_for, decode_masks, load_rgb
from scripts.diagnose_caution import (
    CONDITIONS, EXPOSURE, GROUPS, INPAINT, KEEP, LIGHT, METHODS, OUTCOMES,
    feasible_conditions, locked_run, parse_args, permission_map, region_permission,
    select_route, source_masks, write_results,
)


THRESHOLDS = (.01, .02, .03, .04, .05)
GATES = ("min_inpaint", "min_edit", "latent", "night_brightness", "covered")
CAPS = ("semantic_ceiling", "xai", "caution", "uninformative")
OBSERVED = ("no_detection", "no_target_mask", "no_unprotected_target", "inpaint_below_5pct",
            "zero_typed_inpaint", "semantic_prior", "semantic_geometry", *CAPS, "covered",
            "edit_below_min_all", "latent_empty_all", "night_brightness", "other")
PRIMARY = ("covered", "no_detection", "no_target_mask", *GATES[:4], *CAPS, "multiple_single",
           "joint_only", "semantic_geometry_bound", "no_unprotected_target", "unresolved")


def condition_profile(overcast, other, sky, road, brightness, covered, stride):
    edit_a, edit_other = overcast != KEEP, other != KEEP
    area_a, area_other = edit_a.mean(), edit_other.mean()
    latent_a, latent_other = edit_a[::stride, ::stride].any(), edit_other[::stride, ::stride].any()
    inpaint_a, inpaint_other = overcast == INPAINT, other == INPAINT
    twilight = ((inpaint_other & (sky | road)).mean(), area_other, latent_other, brightness, covered)
    return {
        "A": ((inpaint_a & sky).mean(), area_a, latent_a, brightness, covered),
        "B": ((inpaint_other & road).mean(), area_other, latent_other, brightness, covered),
        "C": twilight,
        "D": twilight,
    }


def active_conditions(profile, cfg, threshold, omit=frozenset()):
    active = set()
    for code, (inpaint, edit, latent, brightness, covered) in profile.items():
        if ((inpaint > 0 if "min_inpaint" in omit else inpaint >= threshold)
                and edit < 1 and ("min_edit" in omit or edit >= cfg["min_edit_fraction"])
                and ("latent" in omit or latent)
                and (code != "D" or "night_brightness" in omit or brightness > cfg["night_median"])
                and ("covered" in omit or covered < cfg["covered_fraction"])):
            active.add(code)
    return active


def c2_caps(regions, flags, method, code, omit=frozenset()):
    caps = []
    for region in regions:
        label = region["semantic_label"]
        ceiling = INPAINT if "semantic_ceiling" in omit else ORDER[permission_ceiling(label, code)]
        evidence = INPAINT if method == "B1" or "xai" in omit else ORDER[region[method]["cap"]]
        caution = label in ROADS and flags["margin"] <= 0 and "caution" not in omit
        uninformative = flags["all_scores_uninformative"] and "uninformative" not in omit
        caps.append(min(ceiling, evidence, LIGHT if caution or uninformative else INPAINT))
    return tuple(caps)


def semantic_geometry(overcast, other, sky, road, raw_sky, raw_road, protected, flags):
    """Optimistic recovery of unscored target pixels, still respecting the image flags."""
    missing = ~(sky | road | protected)
    add_sky, add_road = raw_sky & missing, raw_road & missing
    a, b = overcast.copy(), other.copy()
    a[add_road] = LIGHT
    b[add_road] = LIGHT
    if not flags["all_scores_uninformative"]:
        if flags["margin"] > 0:
            b[add_road] = INPAINT
        else:
            add_road &= ~add_sky
        a[add_sky] = INPAINT
        b[add_sky] = INPAINT
    return a, b, sky | add_sky, road | add_road


def causes_at_five_percent(covered, detected, target_mask, unprotected, single, joint, geometry):
    if covered:
        return "covered"
    if not detected:
        return "no_detection"
    if not target_mask:
        return "no_target_mask"
    if len(single) == 1:
        return next(iter(single))
    if single:
        return "multiple_single"
    if joint:
        return "joint_only"
    if geometry:
        return "semantic_geometry_bound"
    return "unresolved" if unprotected else "no_unprotected_target"


def counters_for_source(args, inputs, stages, source_id, cfg, fallback_causes):
    source = inputs.train[source_id]
    segmentation = blob_for(args.shared, stages["segment"][source_id])
    score, masks, protected, covered = source_masks(
        args, source_id, source, stages["segment"][source_id], stages["score"][source_id],
        segmentation=segmentation,
    )
    _, scene_data, packed = segmentation
    objects, _ = decode_masks(scene_data, packed)
    regions, flags = score["regions"], score["flags"]
    sky = masks[[idx for idx, row in enumerate(regions) if row["semantic_label"] in SKY]].any(axis=0)
    road = masks[[idx for idx, row in enumerate(regions) if row["semantic_label"] in ROADS]].any(axis=0)
    sky_ids = [i for i, r in enumerate(scene_data["regions"]) if r["semantic_label"] in SKY]
    road_ids = [i for i, r in enumerate(scene_data["regions"]) if r["semantic_label"] in ROADS]
    raw_sky, raw_road = objects[sky_ids].any(axis=0), objects[road_ids].any(axis=0)
    rgb = load_rgb(args.dataset, source)
    brightness = float(np.median(rgb.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000
    routing, stride = cfg["routing"], cfg["diffusion"]["pad_multiple"]
    maps = {None: np.zeros(protected.shape, dtype=np.uint8)}

    def caps_and_profile(method, omit=frozenset()):
        keys = [c2_caps(regions, flags, method, code, omit) for code in "AB"]
        for key in keys:
            if key not in maps:
                maps[key] = permission_map(key, masks, protected)
        a, b = (maps[key] for key in keys)
        return keys, condition_profile(a, b, sky, road, brightness, covered, stride)

    keys, all_routes = {}, {}
    for method in METHODS:
        keys[method], profile = caps_and_profile(method)
        for code, cached in zip("AB", keys[method], strict=True):
            expected = tuple(region_permission("C2", method, code, region, flags, cfg["evidence"]["controls_min"])
                             for region in regions)
            if cached != expected:
                raise ValueError(f"C2 factors disagree with cached permissions for {source_id} {method} {code}")
        a, b = (maps[key] for key in keys[method])
        allowed = {t: active_conditions(profile, routing, t) for t in THRESHOLDS}
        if allowed[.05] != feasible_conditions(a, b, sky, road, brightness, covered, routing, stride):
            raise ValueError(f"5% feasibility differs from the original C2 diagnostic for {source_id}")
        all_routes[method] = allowed
        if not allowed[.05]:
            fallback_causes[method] = explain_fallback(
                method, profile, regions, flags, sky, road, raw_sky, raw_road, protected,
                bool(sky_ids or road_ids), a, b, caps_and_profile, routing, stride,
            )
    return maps, keys, all_routes


def explain_fallback(method, profile, regions, flags, sky, road, raw_sky, raw_road, protected,
                     detected, a, b, caps_and_profile, routing, stride):
    maximum = max(row[0] for row in profile.values())
    brightness, covered = profile["D"][3:]
    raw_targets = raw_sky | raw_road
    geometry = np.any(raw_targets & ~(sky | road | protected))
    scene_blocked = covered >= routing["covered_fraction"]
    target_mask = raw_targets.any()
    unprotected = (raw_targets & ~protected).any()
    semantic = any(permission_ceiling(r["semantic_label"], "A") == "light_only" for r in regions)
    flags_by_reason = {
        "no_detection": not detected,
        "no_target_mask": detected and not target_mask,
        "no_unprotected_target": target_mask and not unprotected,
        "inpaint_below_5pct": maximum < .05,
        "zero_typed_inpaint": maximum == 0,
        "semantic_prior": semantic or geometry,
        "semantic_geometry": geometry,
        "semantic_ceiling": semantic,
        "xai": method != "B1" and any(r[method]["cap"] != "semantic" for r in regions),
        "caution": flags["margin"] <= 0 and road.any(),
        "uninformative": flags["all_scores_uninformative"] and bool(regions),
        "covered": scene_blocked,
        "edit_below_min_all": max(row[1] for row in profile.values()) < routing["min_edit_fraction"],
        "latent_empty_all": not any(row[2] for row in profile.values()),
        "night_brightness": brightness <= routing["night_median"],
    }
    flags_by_reason["other"] = any(flags_by_reason[k] for k in (
        "no_target_mask", "no_unprotected_target", "edit_below_min_all", "latent_empty_all", "night_brightness"))
    single = {gate for gate in GATES if active_conditions(profile, routing, .05, {gate})}
    for cap in CAPS:
        _, alternate = caps_and_profile(method, {cap})
        if active_conditions(alternate, routing, .05):
            single.add(cap)
    joint = False
    if not single:
        _, alternate = caps_and_profile(method, set(CAPS))
        joint = bool(active_conditions(alternate, routing, .05, set(GATES)))
    bound = False
    if geometry:
        aa, bb, new_sky, new_road = semantic_geometry(a, b, sky, road, raw_sky, raw_road, protected, flags)
        upper = condition_profile(aa, bb, new_sky, new_road, brightness, covered, stride)
        bound = bool(active_conditions(upper, routing, .05))
    primary = causes_at_five_percent(scene_blocked, detected, target_mask, unprotected, single, joint, bound)
    return {name for name, present in flags_by_reason.items() if present}, single, joint, bound, primary


def simulate(args, inputs, slots, groups, stages, cfg):
    by_source = defaultdict(list)
    for slot in slots:
        by_source[slot["source_id"]].append(slot)
    totals, route_counts, different, causes = Counter(), Counter(), Counter(), Counter()
    repaint_area = defaultdict(float)
    pairs = (*combinations(METHODS, 2), METHODS)
    for index, (source_id, planned) in enumerate(sorted(by_source.items()), 1):
        scope_pair = ("All", groups[inputs.train[source_id]["class_id"]])
        reasons = {}
        maps, keys, allowed = counters_for_source(args, inputs, stages, source_id, cfg, reasons)
        areas = {key: (maps[key] == INPAINT).mean() for key in {None, *(k for pair in keys.values() for k in pair)}}
        diffs = {}
        used = defaultdict(set)
        for scope in scope_pair:
            totals[scope, "slots"] += len(planned)
            totals[scope, "pixels"] += maps[None].size * len(planned)
            for method, (observed, single, joint, bound, primary) in reasons.items():
                n = len(planned)
                causes[scope, method, "primary", primary] += n
                causes[scope, method, "joint", "only_joint_relaxation"] += n * joint
                causes[scope, method, "upper_bound", "semantic_geometry_alone"] += n * bound
                for reason in observed:
                    causes[scope, method, "observed", reason] += n
                for reason in single:
                    causes[scope, method, "single_relaxation", reason] += n
                signature = "+".join(sorted(single))
                if signature:
                    causes[scope, method, "rescue_combination", signature] += n
        for slot in sorted(planned, key=lambda row: row["slot_index"]):
            for threshold in THRESHOLDS:
                actual_maps = {}
                for method in METHODS:
                    requested = slot["requested_condition"]
                    states = used[threshold, method]
                    executed = select_route(requested, slot["condition_order"], allowed[method][threshold], states)
                    states.add(executed)
                    key = None if executed == EXPOSURE else keys[method][executed != "A"]
                    actual_maps[method] = key
                    for scope in scope_pair:
                        route_counts[scope, threshold, method, executed] += 1
                        repaint_area[scope, threshold, method] += areas[key]
                for pair in pairs:
                    signature = tuple(actual_maps[m] for m in pair)
                    if signature not in diffs:
                        first = maps[signature[0]]
                        changed = first != maps[signature[1]]
                        if len(signature) == 3:
                            changed |= first != maps[signature[2]]
                        diffs[signature] = np.count_nonzero(changed)
                    for scope in scope_pair:
                        different[scope, threshold, pair] += diffs[signature]
        if index % 100 == 0:
            print(f"{index}/{len(by_source)} sources", flush=True)

    sweep, pixels, attribution = [], [], []
    for scope, threshold, method in product(GROUPS, THRESHOLDS, METHODS):
        key = scope, threshold, method
        n = totals[scope, "slots"]
        fallback = route_counts[*key, EXPOSURE]
        row = {"group": scope, "min_inpaint_fraction": threshold, "method": method, "slots": n,
               "diffusion_count": n - fallback, "diffusion_rate": (n - fallback) / n,
               "fallback_count": fallback, "fallback_rate": fallback / n}
        for condition in CONDITIONS:
            count = route_counts[*key, condition]
            row.update({f"{condition}_count": count, f"{condition}_rate": count / n})
        if sum(route_counts[*key, code] for code in OUTCOMES) != n:
            raise ValueError(f"Sensitivity routing totals differ from locked slots: {key}")
        row["mean_inpaint_all"] = repaint_area[key] / n
        row["mean_inpaint_diffusion"] = repaint_area[key] / (n - fallback) if n > fallback else None
        sweep.append(row)
    for scope, threshold, pair in product(GROUPS, THRESHOLDS, pairs):
        changed, total = int(different[scope, threshold, pair]), totals[scope, "pixels"]
        pixels.append({"group": scope, "min_inpaint_fraction": threshold, "comparison": "/".join(pair),
                       "different_pixels": changed, "pixels": total, "rate": changed / total})
    for scope, method in product(GROUPS, METHODS):
        n, fallback = totals[scope, "slots"], route_counts[scope, .05, method, EXPOSURE]
        if sum(causes[scope, method, "primary", key] for key in set(PRIMARY)) != fallback:
            raise ValueError(f"Fallback primary counts do not reconcile: {scope} {method}")
        signatures = sorted(r for g, m, kind, r in causes
                            if (g, m, kind) == (scope, method, "rescue_combination"))
        for kind, names in (("observed", OBSERVED), ("primary", dict.fromkeys(PRIMARY)),
                            ("single_relaxation", (*GATES, *CAPS)), ("rescue_combination", signatures),
                            ("joint", ("only_joint_relaxation",)), ("upper_bound", ("semantic_geometry_alone",))):
            for reason in names:
                count = causes[scope, method, kind, reason]
                attribution.append({"group": scope, "method": method, "kind": kind, "reason": reason,
                                    "count": count, "fallback_slots": fallback, "slots": n,
                                    "rate_of_fallback": count / fallback if fallback else None, "rate_of_slots": count / n})
    return attribution, sweep, pixels


def main():
    args = parse_args(__doc__)
    inputs, slots, groups, stages, cfg, provenance = locked_run(args)
    if cfg["routing"]["min_inpaint_fraction"] != .05:
        raise ValueError("This diagnostic requires the official 5% threshold as its baseline")
    rows = simulate(args, inputs, slots, groups, stages, cfg)
    names = ("fallback-attribution.csv", "threshold-sensitivity.csv", "pixel-disagreement.csv")
    write_results(args, dict(zip(names, rows, strict=True)), provenance)


if __name__ == "__main__":
    main()
