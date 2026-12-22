"""Compare fresh segmentation, baseline replay, and the audited Phase 4 masks."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from geocera.artifacts import atomic_write, canonical_bytes, digest, open_artifact, read_records
from geocera.data.ui_mask import ui_pixels
from geocera.generation.runner import LockedSources
from geocera.models.segmentation import Segmenter
from geocera.models.shared_runtime import LockedModels
from geocera.shared import blob_for, decode_masks, load_rgb


def signature(rows, masks, include_id):
    return Counter(digest(canonical_bytes([
        {k: v for k, v in row.items() if include_id or k != "region_id"},
        digest(np.packbits(mask).tobytes()),
    ])) for row, mask in zip(rows, masks, strict=True))


def compare(first, second, ui):
    old_rows, old_masks, old_protected = first
    new_rows, new_masks, new_protected = second
    before = signature(old_rows, old_masks, False)
    after = signature(new_rows, new_masks, False)
    return {
        "rows_match": signature(old_rows, old_masks, True) == signature(new_rows, new_masks, True),
        "geometry_match": before == after,
        "original_only_regions": sum((before - after).values()),
        "new_only_regions": sum((after - before).values()),
        "changed_protected_pixels": int(np.count_nonzero((old_protected ^ new_protected) & ~ui)),
    }


def run(args):
    data = LockedSources(args)
    baseline = open_artifact(data.shared_root / "runs" / "baseline" / "shared-manifest.jsonl",
                             "shared_manifest")
    if baseline.metadata.input_hashes != data.manifest.metadata.input_hashes:
        raise ValueError("Baseline and refresh inputs differ")
    old_rows = {r["image_id"]: r for r in read_records(baseline) if r["stage"] == "segment"}
    models = LockedModels(data.config, args.model_index, args.model_lock, ["grounding_dino", "sam2"])
    model = Segmenter(models, data.config.scientific["segmentation"])
    samples = set(args.source)
    if args.all:
        samples.update(data.inputs.sources)
    elif not samples:
        samples.update(["Bhutan/canvas_1630001705.jpg", "Faroe Islands/canvas_1629783036.jpg"])
        small = [key for key in data.inputs.sources if data.inputs.train[key]["width"] == 1030]
        samples.update(small[:2])
    results = []
    for image_id in sorted(samples):
        item = data.inputs.train[image_id]
        rgb = load_rgb(args.dataset, item)
        ui = ui_pixels(data.inputs.ui_layout, item["width"], item["height"]).locked
        _, old, packed = blob_for(data.shared_root, old_rows[image_id])
        masks, _ = decode_masks(old, packed)
        _, locked, packed = blob_for(data.shared_root, data.stages["segment"][image_id])
        native, protected = decode_masks(locked, packed)
        audited = locked["regions"], native, protected
        replay = model.refresh_markings(rgb, old["regions"], masks)[:3]
        fresh = model(rgb)
        results.append({"source_id": image_id, "size": [item["width"], item["height"]],
                        "refresh_vs_locked": compare(audited, replay, ui),
                        "fresh_vs_locked": compare(audited, fresh, ui)})
    atomic_write(args.out, [canonical_bytes({"shared_sha256": data.manifest.sha256,
                                            "samples": results}) + b"\n"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "stage0", "dataset", "shared-manifest", "model-lock", "model-index", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--shared-sha256", required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args())
