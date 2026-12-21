"""Preview UI masking and rebind Stage 0 without resplitting or rebuilding slots."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import struct
import sys

from PIL import Image

from geocera.artifacts import (
    atomic_write, canonical_bytes, commit_artifact, digest, file_checksum, read_records, writer_lock,
)
from geocera.records import ArtifactMeta
from geocera.shared import load_rgb, stage0_refs
from .ui_mask import Layout, apply_ui, masked_relative_path, ui_pixels


def ensure_disjoint(*roots):
    resolved = [path.resolve() for path in roots]
    for i, path in enumerate(resolved):
        for other in resolved[i+1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise ValueError("Source, destination and artifact directories must be separate")


def png_bytes(rgb):
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return output.getvalue()


def preview_dataset(raw, stage0, output, layout, image_ids):
    ensure_disjoint(raw, stage0, output)
    refs, _ = stage0_refs(stage0)
    inventory = {row["image_id"]: row for row in read_records(refs["inventory"])}
    splits = {row["image_id"]: row["split"] for row in read_records(refs["split"])}
    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("Preview requires distinct, explicit image IDs")
    records = []
    for number, image_id in enumerate(image_ids, 1):
        if image_id not in inventory:
            raise ValueError(f"Preview ID is missing from the locked inventory: {image_id}")
        row = inventory[image_id]
        rgb = load_rgb(raw, row)
        width, height = row["width"], row["height"]
        ui = ui_pixels(layout, width, height)
        masked = apply_ui(rgb, ui, layout.color)
        tag = f"{width}x{height}-{number:02}"
        before, after = f"{tag}-before.png", f"{tag}-after.png"
        before_hash = atomic_write(output / before, [png_bytes(rgb)])
        after_hash = atomic_write(output / after, [png_bytes(masked)])
        records.append({"image_id": image_id, "split": splits[image_id], "width": width, "height": height,
                        "before": before, "after": after, "left_mask_pixels": int(ui.fill.sum()),
                        "before_sha256": before_hash, "after_sha256": after_hash})
    atomic_write(output / "preview.json", [canonical_bytes({"layout": layout.record(), "samples": records}) + b"\n"])
    return {"images": len(records), "preview": "preview.json"}


def prepare_dataset(raw, stage0, destination, output, layout, *, workers=1, progress=None):
    ensure_disjoint(raw, stage0, destination, output)
    if workers < 1:
        raise ValueError("UI masking worker count must be positive")
    refs, original_lock = stage0_refs(stage0)
    if "ui-layout" in refs:
        raise ValueError("UI masking requires the original Stage 0 lock")
    source_rows = read_records(refs["inventory"])
    assignments = {row["image_id"]: row["class_id"] for row in read_records(refs["split"])}
    if len(assignments) != len(source_rows) or assignments != {r["image_id"]:r["class_id"] for r in source_rows}:
        raise ValueError("Original inventory and split coverage differ")
    paths = [masked_relative_path(row["image_id"]) for row in source_rows]
    if len(paths) != len(set(paths)):
        raise ValueError("Two original image IDs map to the same PNG")
    for width,height in {(row["width"],row["height"]) for row in source_rows}:
        ui_pixels(layout, width, height)

    layout_record = layout.record()
    config_hash = digest(canonical_bytes(layout_record))
    origin = refs["split-lock"].sha256
    run_id = digest(canonical_bytes([origin, config_hash]))

    with writer_lock(destination.with_name(f".{destination.name}-ui-preparation")):
        layout_ref = commit_artifact(output / "ui-layout.jsonl", [layout_record],
                                     ArtifactMeta("ui_layout", run_id, config_hash, {"source_split_lock": origin}))
        destination.mkdir(parents=True, exist_ok=True)
        destination_root = destination.resolve(strict=True)
        for parent in sorted({(destination_root / relative).parent for relative in paths}):
            if not parent.resolve().is_relative_to(destination_root):
                raise ValueError("PNG destination escapes the masked dataset root")
            parent.mkdir(parents=True, exist_ok=True)

        def mask_file(original, relative):
            rgb = load_rgb(raw, original)
            width, height = original["width"], original["height"]
            ui = ui_pixels(layout, width, height)
            masked = apply_ui(rgb, ui, layout.color)
            png = png_bytes(masked)
            checksum = digest(png)
            target = destination_root / relative
            if not target.resolve().is_relative_to(destination_root):
                raise ValueError("PNG destination escapes the masked dataset root")
            if target.exists():
                if not target.is_file() or file_checksum(target) != checksum:
                    raise ValueError(f"Existing PNG differs from the approved UI layout: {relative}")
            else:
                atomic_write(target, [png])
            pixel_hash = digest(struct.pack(">QQ", width, height) + masked.tobytes())
            return {**original, "relative_path": relative, "file_checksum": checksum,
                    "pixel_hash": pixel_hash, "source_file_checksum": original["file_checksum"],
                    "source_pixel_hash": original["pixel_hash"], "ui_layout_hash": layout_ref.sha256}

        mapped = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, item in enumerate(pool.map(mask_file, source_rows, paths), start=1):
                mapped.append(item)
                if progress is not None and (count % 1000 == 0 or count == len(source_rows)):
                    progress(count, len(source_rows))

        labels = commit_artifact(output / "labels.jsonl", read_records(refs["labels"]), refs["labels"].metadata)
        inventory = commit_artifact(output / "inventory.jsonl", mapped,
                                    ArtifactMeta("inventory", run_id, config_hash,
                                                 {"label_map": labels.sha256, "ui_layout": layout_ref.sha256,
                                                  "source_inventory": refs["inventory"].sha256}))
        old_info, = read_records(refs["inventory-info"])
        info = commit_artifact(output / "inventory-info.jsonl", [{**old_info, "source_split_lock": origin,
                               "ui_layout_hash": layout_ref.sha256, "storage_format": "PNG"}],
                               ArtifactMeta("inventory_info", run_id, config_hash, {"inventory": inventory.sha256}))
        hashes = {"inventory": inventory.sha256, "labels": labels.sha256, "inventory_info": info.sha256,
                  "ui_layout": layout_ref.sha256}
        split = commit_artifact(output / "split.jsonl", read_records(refs["split"]),
                                ArtifactMeta("split", run_id, refs["split"].metadata.config_hash, hashes))
        summary = commit_artifact(output / "class-summary.jsonl", read_records(refs["class-summary"]),
                                  ArtifactMeta("class_summary", run_id, refs["class-summary"].metadata.config_hash,
                                               {"split": split.sha256}))
        hashes.update(split=split.sha256, class_summary=summary.sha256)
        slots = commit_artifact(output / "slots.jsonl", read_records(refs["slots"]),
                                ArtifactMeta("slots", run_id, refs["slots"].metadata.config_hash, hashes))
        hashes["slots"] = slots.sha256
        for key, name in (("labels","labels"),("split","split"),("class_summary","class-summary"),("slots","slots")):
            if hashes[key] != refs[name].sha256:
                raise ValueError(f"UI masking must preserve the locked {name} bytes")
        lock = commit_artifact(output / "split-lock.jsonl", [{**original_lock, "hashes": hashes,
                                                             "source_split_lock": origin}],
                               ArtifactMeta("split_lock", run_id, config_hash, hashes))
    return {"images": len(mapped), "split_sha256": split.sha256, "slots_sha256": slots.sha256,
            "inventory_sha256": inventory.sha256, "masked_split_lock_sha256": lock.sha256}


def command(args):
    layout = Layout.read(args.layout)
    if args.command == "ui-preview":
        return preview_dataset(args.source, args.stage0, args.out, layout, args.image_id)
    if not args.apply:
        raise ValueError("Full UI masking requires explicit --apply after preview approval")
    def print_progress(count, total):
        print(f"UI masking: {count}/{total} PNGs written or verified", file=sys.stderr, flush=True)
    return prepare_dataset(args.source, args.stage0, args.destination, args.out, layout,
                           workers=args.workers, progress=print_progress)
