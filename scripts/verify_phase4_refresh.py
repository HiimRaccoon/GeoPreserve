"""Compare audited Phase 4 runs on the same slots and export inspectable panels."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geocera.artifacts import canonical_bytes, digest, open_artifact, read_records
from geocera.config import load_config
from geocera.evidence.regions import ROADS
from geocera.models.segmentation import MARKING_CANDIDATES
from geocera.routing_preview import source_routes
from geocera.shared import blob_for, decode_masks, load_rgb, locked_inputs, reuse_rows
from scripts.diagnose_caution import CONDITIONS, EXPOSURE, GROUPS, METHODS, OUTCOMES, select_route, write_results
from scripts.diagnose_fallback import c2_caps


EXAMPLES = {"Bhutan/canvas_1630001705.jpg": "S14", "Faroe Islands/canvas_1629783036.jpg": "S24"}


def data_for(args, run, image_id, segments, scores, legacy, cfg):
    _, meta, arrays = blob_for(args.out, segments[run][image_id])
    objects, protected = decode_masks(meta, arrays)
    _, score, _ = blob_for(args.out, scores[run][image_id])
    _, raw, features = blob_for(args.out, score["raw_artifact"])
    rows = score["regions"]
    if raw["segmentation_sha256"] != segments[run][image_id]["sha256"]:
        raise ValueError(f"Segmentation lineage differs for {image_id}")
    masks = np.unpackbits(features["masks"], axis=1, count=protected.size).reshape(
        len(rows), *protected.shape).view(bool)
    if legacy:
        from geocera.evidence.scoring import ORDER
        names = {v: k for k, v in ORDER.items()}
        rights = {code: {method: c2_caps(rows, score["flags"], method, code) for method in METHODS}
                  for code in CONDITIONS}
        rows = [{**row, "permissions": {code: {m: names[rights[code][m][i]] for m in METHODS}
                                        for code in CONDITIONS}} for i, row in enumerate(rows)]
    elif score["flags"]["caution"] != (score["flags"]["margin"] <= 0):
        raise ValueError("Expected production C2 caution")
    road = masks[[i for i, row in enumerate(rows) if row["semantic_label"] in ROADS]].any(axis=0)
    marking_candidates = objects[[i for i, row in enumerate(meta["regions"])
                                  if row["tier"] == "T1" and row["semantic_label"] in MARKING_CANDIDATES]].any(axis=0)
    return rows, masks, protected, road, marking_candidates, meta


def panel(image, mask, color):
    result = image.copy()
    plane = Image.fromarray(np.where(mask, 122, 0).astype(np.uint8))
    result.paste(color, mask=plane.resize(result.size, Image.Resampling.NEAREST))
    return result


def visualization(path, image_id, rgb, views, rows):
    image = Image.fromarray(rgb)
    image.thumbnail((780, 410), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (2400, 1000), "#101b2b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", size=25)
    small = ImageFont.truetype("DejaVuSans.ttf", size=19)
    draw.text((20, 12), f"{EXAMPLES[image_id]} · {image_id} · locked Train PNG", font=font, fill="white")
    for index, (entry, view) in enumerate(zip(rows, views, strict=True)):
        label = entry["version"]
        road, marking, permissions, rule = view
        outlines = panel(image, marking, (245, 78, 92))
        geometry = panel(image, road, (33, 200, 239))
        composed = image
        for key, color in ((0, (242, 70, 80)), (1, (251, 220, 65)), (2, (30, 209, 115))):
            composed = panel(composed, permissions == key, color)
        y = 68 + 455 * index
        headings = (
            f"{label}: T1 marking candidates {marking.mean():.2%}",
            f"{label}: road/sidewalk into XAI {road.mean():.2%}",
            f"{label}: B3 {rule} | R {(permissions == 2).mean():.2%}",
        )
        for col, (heading, item) in enumerate(zip(headings, (outlines, geometry, composed), strict=True)):
            x = 800 * col + 10
            draw.text((x, y), heading, font=small, fill="white")
            canvas.paste(item, (x + (780-item.width)//2, y + 30 + (410-item.height)//2))
    canvas.save(path, compress_level=4)


def run(args):
    cfg = load_config(args.config).scientific
    inputs = locked_inputs(args.stage0, require_ui=True)
    slots = read_records(open_artifact(args.stage0/"slots.jsonl", "slots"))
    groups = {row["class_id"]:row["group"] for row in
              read_records(open_artifact(args.stage0/"class-summary.jsonl", "class_summary"))}
    before, after = "baseline", args.run
    new = open_artifact(args.out/"runs"/after/"shared-manifest.jsonl", "shared_manifest")
    if new.metadata.config_hash != digest(canonical_bytes(cfg)):
        raise ValueError("New shared manifest does not match the approved configuration")
    args.run = "__preview__"
    segments = {run: reuse_rows(args, inputs, "segment", run) for run in (before, after)}
    scores = {run: reuse_rows(args, inputs, "score", run) for run in (before, after)}
    planned = defaultdict(list)
    for slot in slots:
        planned[slot["source_id"]].append(slot)
    totals, routes = Counter(), Counter()
    source_rows, example_rows = [], []
    args.results.mkdir(parents=True, exist_ok=True)
    for i, (key, source_slots) in enumerate(sorted(planned.items()), 1):
        record = inputs.train[key]
        group = groups[record["class_id"]]
        rgb = load_rgb(args.dataset, record)
        brightness = float(np.median(rgb.astype(np.int32) @ [2126, 7152, 722])) / 2_550_000
        for scope in ("All", group):
            totals[scope] += len(source_slots)
        views, examples = [], []
        for version, job in (("before", before), ("after", after)):
            rows, masks, protected, road, marking, meta = data_for(
                args, job, key, segments, scores, job == before, cfg)
            source_rows.append({"version": version, "source_id": key, "group": group,
                                "slots": len(source_slots), "road_xai_pixels": int(road.sum()),
                                "marking_pixels": int(marking.sum()), "pixels": road.size,
                                "trimmed_candidates": len(meta.get("marking_review", []))})
            for method in METHODS:
                maps, allowed = source_routes(rows, masks, protected, brightness, cfg, method)
                used = set()
                for slot in sorted(source_slots, key=lambda row: row["slot_index"]):
                    requested = slot["requested_condition"]
                    executed = select_route(requested, slot["condition_order"], allowed, used)
                    used.add(executed)
                    for scope in ("All", group):
                        routes[version, scope, method, executed] += 1
                    if key in EXAMPLES and method == "B3" and slot["slot_id"] in {"13:34", "33:8"}:
                        actual = np.zeros_like(maps[0]) if executed == EXPOSURE else maps[executed != "A"]
                        views.append((road, marking, actual, f"{requested} → {executed}"))
                        examples.append({"sample": EXAMPLES[key], "version": version,
                                         "requested": requested, "executed": executed, "slot_id": slot["slot_id"],
                                         "road_xai_fraction": road.mean(), "marking_candidate_fraction": marking.mean(),
                                         "keep": (actual == 0).mean(), "light": (actual == 1).mean(),
                                         "inpaint": (actual == 2).mean(), "eligible": "".join(sorted(allowed))})
        if key in EXAMPLES:
            if len(examples) != 2:
                raise ValueError(f"Missing before/after gallery slot for {key}")
            visualization(args.results/f"{EXAMPLES[key]}-before-after.png", key, rgb, views, examples)
            example_rows.extend(examples)
        if i % 100 == 0:
            print(f"{i}/{len(planned)}", flush=True)
    result = []
    for version, group, method in product(("before", "after"), GROUPS, METHODS):
        total = totals[group]
        entry = {"version": version, "group": group, "method": method, "slots": total}
        n = 0
        for code in OUTCOMES:
            count = routes[version, group, method, code]
            label = "fallback" if code == EXPOSURE else code
            entry[f"{label}_count"] = count
            entry[f"{label}_rate"] = count/total
            n += count
        if n != total:
            raise ValueError("Routes do not cover the locked slot plan")
        result.append(entry)
    args.out = args.results
    write_results(args, {"routing.csv": result, "sources.csv": source_rows, "examples.csv": example_rows},
                  {"slots": len(slots), "shared_manifest": new.sha256})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "stage0", "out", "dataset", "model-lock", "results"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--run", required=True)
    run(parser.parse_args())
