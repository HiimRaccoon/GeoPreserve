"""Select and render a fixed B3 qualitative sample from verified Phase 5 routes."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, laplace

from geocera.artifacts import (atomic_write, canonical_bytes, commit_artifact, digest, file_checksum,
                               open_artifact, read_records)
from geocera.evidence.regions import ROADS, SKY
from geocera.generation.color import reference
from geocera.generation.policy import KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, generate_slot, pixel_hash, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.records import ArtifactMeta, RunContext
from geocera.shared import blob_for, decode_masks
from geocera.telemetry import cuda_probe
from geocera.uit.worker import worker_metadata

CODES = "ABCD"
GROUPS = ("Tail", "Medium")


def scene_descriptor(regions, size):
    families = {
        "sky": {"sky", "cloud"}, "vegetation": {"tree", "vegetation"},
        "built": {"building", "house", "storefront"}, "road": ROADS,
        "terrain": {"mountain", "soil"},
    }
    mass = Counter()
    for region in regions:
        if region["tier"] == "scene":
            continue
        for family, labels in families.items():
            if region["semantic_label"] in labels:
                mass[family] += region["mask_pixels"]
    ordered = sorted(families, key=lambda label: (-mass[label], label))
    return "+".join(label for label in ordered[:2] if mass[label] >= .05 * size) or "other"


def choose(routes, context_by_source, seed=42):
    """Select without replacement, emphasizing balance, country and context coverage."""
    rng = random.Random(seed)
    buckets = defaultdict(dict)
    for route in sorted(routes, key=lambda row: (row["class_id"], row["slot_index"])):
        if route["method"] == "B3" and route["route"] == "diffusion":
            key = route["executed_condition"], route["group"]
            buckets[key].setdefault(route["source_id"], []).append(route)
    candidates = {}
    for key in sorted(buckets):
        ids = sorted(buckets[key])
        rng.shuffle(ids)
        candidates[key] = [(rng.choice(buckets[key][source]), rank) for rank, source in enumerate(ids)]
    selected, seen = [], set()
    by_class, by_code_class, by_context, by_code_context = Counter(), Counter(), Counter(), Counter()
    for _ in range(5):
        for code in CODES:
            for group in GROUPS:
                options = candidates[code, group]
                route, _ = min(((row, rank) for row, rank in options if row["source_id"] not in seen),
                               key=lambda item: (
                                   by_class[item[0]["class_id"]],
                                   by_code_class[code, item[0]["class_id"]],
                                   by_code_context[code, context_by_source[item[0]["source_id"]]],
                                   by_context[context_by_source[item[0]["source_id"]]], item[1],
                               ))
                source, country = route["source_id"], route["class_id"]
                context = context_by_source[source]
                selected.append({**route, "context_proxy": context,
                                 "sample_id": f"{code}{sum(r['executed_condition'] == code for r in selected) + 1:02}"})
                seen.add(source)
                by_class[country] += 1
                by_code_class[code, country] += 1
                by_context[context] += 1
                by_code_context[code, context] += 1
    return sorted(selected, key=lambda row: row["sample_id"])


def lock_sample(args, data):
    ref = open_artifact(args.routes, "routes")
    expected = {**data.inputs.hashes, "shared_manifest": data.manifest.sha256, "model_lock": data.model_hash}
    if ref.sha256 != args.route_sha256 or ref.metadata.input_hashes != expected:
        raise ValueError("Routing checksum or lineage mismatch")
    rows = read_records(ref)
    b3 = [r for r in rows if r["method"] == "B3"]
    if (len(b3) != 2377 or Counter(r["executed_condition"] for r in b3)
            != Counter({"A": 548, "B": 249, "C": 580, "D": 580, None: 420})):
        raise ValueError("Expected verified C2 routing counts")
    contexts = {}
    for source in sorted({r["source_id"] for r in b3 if r["route"] == "diffusion"}):
        _, meta, _ = blob_for(data.shared_root, data.stages["segment"][source])
        contexts[source] = scene_descriptor(meta["regions"], int(np.prod(meta["shape"])))
    sample = choose(b3, contexts)
    sample_id = digest(canonical_bytes(sample))
    commit_artifact(args.sample, sample,
                    ArtifactMeta("qualitative_sample", sample_id, sample_id, {**expected, "routes": ref.sha256}))
    print(f"Locked {len(sample)} distinct sources; SHA-256 {file_checksum(args.sample)}", flush=True)


def luminance(image):
    return image.astype(np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)


def subset_mean(array, mask):
    return float(array[mask].mean()) if mask.any() else None


def grid_energy(photos, caps, owners, regions, masks, grid):
    """Measure jumps in B3–T residual on exact tile cuts and nearby parallel cuts."""
    height, width = caps.shape
    tiled = np.zeros(caps.shape, dtype=bool)
    for row, mask in zip(regions, masks, strict=True):
        if row["tile"] is not None:
            tiled |= mask
    residuals = {name: luminance(image) - luminance(photos["T"])
                 for name, image in photos.items() if name in {"proposal", "B3"}}
    output = {}
    for axis, length in enumerate((height, width)):
        changed = (np.diff(caps, axis=axis) != 0) | (
            (np.diff(owners, axis=axis) != 0) & np.take(caps == 1, range(length - 1), axis=axis)
            & np.take(caps == 1, range(1, length), axis=axis))
        tile = np.take(tiled, range(length - 1), axis=axis) & np.take(tiled, range(1, length), axis=axis)
        for number in range(1, grid):
            cut = number * length // grid - 1
            line = np.take(changed & tile, cut, axis=axis)
            details = {"edges": int(line.sum()), "coordinate": cut + 1}
            for name, residual in residuals.items():
                jumps = np.abs(np.diff(residual, axis=axis))
                details[f"{name}_on"] = subset_mean(np.take(jumps, cut, axis=axis), line)
                details[f"{name}_near"] = (
                    (subset_mean(np.take(jumps, cut - 8, axis=axis), line)
                     + subset_mean(np.take(jumps, cut + 8, axis=axis), line)) / 2 if line.any() else None)
            output[f'{"yx"[axis]}{number}'] = details
    return output


def road_stats(photos, caps, road):
    """Record localized texture energy for semantic road, by compositing permission."""
    output = {}
    for code, label in enumerate("KLR"):
        selected = road & (caps == code)
        interior = binary_erosion(selected)
        output[label] = {"pixels": int(selected.sum()), "interior_pixels": int(interior.sum()), **{
            name: subset_mean(np.abs(laplace(luminance(image))), interior)
            for name, image in photos.items()
        }}
    return output


def inspect_smoke(args, data):
    """Localize the previously observed smoke seam using existing PNGs."""
    manifest = open_artifact(args.smoke_root / "generated-0-of-1.jsonl", "generated")
    rows = []
    for index in read_records(manifest):
        path = args.smoke_root / index["result_path"]
        result, = read_records(open_artifact(path, "generation"))
        condition = result["executed_condition"]
        if condition not in {"A", "B"}:
            continue
        original, regions, masks, protected, ui = data.source(result["source_id"])
        shape = original.shape[:2]
        caps = read_png(path.parent / "permissions.png", shape)[..., 0]
        if not np.array_equal(caps, permissions(regions, masks, protected, "B3", condition)):
            raise ValueError("Original smoke permission map differs")
        photos = {
            "original": original, "T": reference(original, result["gain"], ui),
            "proposal": read_png(path.parent / "proposal.png", shape),
            "B3": read_png(path.parent / "synthetic.png", shape),
        }
        if pixel_hash(photos["B3"]) != result["output_pixel_hash"]:
            raise ValueError("Original smoke synthetic checksum differs")
        _, meta, packed = blob_for(data.shared_root, data.stages["segment"][result["source_id"]])
        native, _ = decode_masks(meta, packed)
        road = native[[i for i, row in enumerate(meta["regions"]) if row["semantic_label"] == "road"]]
        owners = light_owners(regions, masks, caps, "B3", condition)
        rows.append({"source_id": result["source_id"], "slot_id": result["slot_id"],
                     "executed_condition": condition, "size": [result["width"], result["height"]],
                     "grid": grid_energy(photos, caps, owners, regions, masks, data.config.scientific["evidence"]["grid"]),
                     "road": road_stats(photos, caps, road.any(axis=0) & ~ui)})
    atomic_write(args.out, [canonical_bytes(row) + b"\n" for row in rows])


def board(path, photos, caps, depth, row):
    palette = np.array([[235, 72, 83], [250, 212, 61], [34, 206, 124]], dtype=np.uint8)
    overlay = np.rint(photos["original"] * .55 + palette[caps] * .45).astype(np.uint8)
    depth_rgb = np.repeat(np.rint(depth[..., None] * 255).astype(np.uint8), 3, axis=2)
    sheet = Image.new("RGB", (1440, 784), "#142235")
    draw = ImageDraw.Draw(sheet)
    draw.text((18, 14), f'{row["sample_id"]} | {row["source_id"]} | {row["group"]} | '
              f'slot {row["slot_id"]} | gain {row["gain"]:.2f}', fill="white")
    panels = [
        ("1  Original", photos["original"]), ("2  Permissions: red K / yellow L / green R", overlay),
        ("3  ControlNet depth", depth_rgb), ("4  Exposure Only / T", photos["T"]),
        ("5  Diffusion proposal", photos["proposal"]), ("6  Final synthetic / B3", photos["B3"]),
    ]
    for index, (label, array) in enumerate(panels):
        x, y = (index % 3) * 480, 36 + (index // 3) * 368
        draw.text((x + 12, y), label, fill="white")
        picture = Image.fromarray(array)
        picture.thumbnail((456, 335), Image.Resampling.LANCZOS)
        sheet.paste(picture, (x + (480 - picture.width) // 2, y + 23))
    with BytesIO() as buffer:
        sheet.save(buffer, format="JPEG", optimize=True, quality=88, subsampling=0)
        atomic_write(path, [buffer.getvalue()])


def generate(args, data):
    import torch
    from geocera.models.diffusion import load_inpainting, propose
    from geocera.models.shared_runtime import LockedModels

    sample = open_artifact(args.sample, "qualitative_sample")
    rows = read_records(sample)
    expected = {**data.inputs.hashes, "shared_manifest": data.manifest.sha256, "model_lock": data.model_hash}
    if (len({row["source_id"] for row in rows}) != 40
            or Counter((row["executed_condition"], row["group"]) for row in rows)
            != Counter({(code, group): 5 for code in CODES for group in GROUPS})
            or any(row["method"] != "B3" or row["route"] != "diffusion" for row in rows)
            or any(sample.metadata.input_hashes.get(key) != value for key, value in expected.items())):
        raise ValueError("Invalid locked qualitative sample")
    selected = [row for row in rows if row["executed_condition"] == args.condition]
    cfg = data.config.scientific
    worker = worker_metadata()
    root = args.out / "run"
    assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    pipe = None
    generated = []
    for row in selected:
        path = root / "B3" / row["sample_id"] / "result.jsonl"
        identity = digest(canonical_bytes([sample.sha256, row]))
        source = data.source(row["source_id"])
        raw_depth = data.depth(row["source_id"])
        proposal_identity = [1, cfg["diffusion"], data.model_hash, row["depth_sha256"]]

        def make_proposal(inputs, diffusion, condition, seed):
            nonlocal pipe
            if pipe is None:
                pipe = load_inpainting(assets.assets.paths, diffusion["scheduler"])
            return propose(pipe, inputs, diffusion, condition, seed)

        result = generate_slot(path, identity, proposal_identity, row, cfg, source, raw_depth,
                               make_proposal, RunContext(identity, "verification", args.out / "cost",
                                                        job_id=worker["job_id"],
                                                        input_hashes=sample.metadata.input_hashes),
                               cuda_probe(torch, worker["mig_profile"]), gallery=True)
        generated.append(result)
        print(f'{row["sample_id"]} generated; slot {row["slot_id"]}', flush=True)
    del pipe
    torch.cuda.empty_cache()
    args.model_index = args.metric_index
    models = Models(args)
    for row in generated:
        source = row["source_id"]
        folder = root / "B3" / row["sample_id"]
        original, regions, masks, protected, ui = data.source(source)
        shape = original.shape[:2]
        caps = read_png(folder / "permissions.png", shape)[..., 0]
        if not np.array_equal(caps, permissions(regions, masks, protected, "B3", args.condition)):
            raise ValueError("Saved permission mask mismatch")
        photos = {"original": original, "T": reference(original, row["gain"], ui),
                  "proposal": read_png(folder / "proposal.png", shape),
                  "B3": read_png(folder / "synthetic.png", shape)}
        keep_error = int(np.abs(photos["B3"][caps == KEEP].astype(np.int16)
                                - photos["T"][caps == KEEP]).max(initial=0))
        if keep_error or pixel_hash(photos["B3"]) != row["output_pixel_hash"]:
            raise ValueError("Keep bytes or synthetic hash differ")
        features = {name: models.lpips_input(image) for name, image in photos.items()}
        distances = {
            f"lpips_{left}_{right}": models.distance(features[left], features[right])
            for left, right in (("original", "T"), ("original", "B3"), ("T", "B3"), ("proposal", "B3"))
        }
        _, _, arrays = blob_for(data.shared_root, data.stages["embed-train"][source])
        cosine = float(np.clip(unit_vectors(arrays["cls"]) @ unit_vectors(models.dino([photos["B3"]])[0]), -1, 1))
        _, meta, arrays = blob_for(data.shared_root, data.stages["segment"][source])
        objects, _ = decode_masks(meta, arrays)
        labels = [item["semantic_label"] for item in meta["regions"]]
        sky = objects[[index for index, label in enumerate(labels) if label in SKY]].any(axis=0)
        road = objects[[index for index, label in enumerate(labels) if label == "road"]].any(axis=0) & ~ui
        raw_depth = data.depth(source)
        final_depth, _ = models.depth(photos["B3"])
        percentiles = cfg["metrics"]["depth_percentiles"]
        consistency, na_reason = depth_consistency(raw_depth, final_depth, ~sky, percentiles)
        normalized, _, _ = normalize_depth(raw_depth, percentiles)
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        record = {
            **{key: row[key] for key in ("sample_id", "slot_id", "source_id", "class_id", "group", "gain",
                                        "requested_condition", "executed_condition", "noise_seed", "context_proxy",
                                        "width", "height", "source_hash", "output_pixel_hash", "output_sha256")},
            **distances, "dino_cosine": cosine, "depth_consistency": consistency,
            "depth_na_reason": na_reason, "keep_pixel_error": keep_error, "T_pixel_hash": pixel_hash(photos["T"]),
            "sample_sha256": sample.sha256, "job_id": worker["job_id"],
            "K": float((caps == 0).mean()), "L": float((caps == 1).mean()), "R": float((caps == 2).mean()),
            "grid": grid_energy(photos, caps, owners, regions, masks, cfg["evidence"]["grid"]),
            "road": road_stats(photos, caps, road),
        }
        folder = args.out / "gallery"
        board(folder / f'{row["sample_id"]}.jpg', photos, caps, normalized, row)
        atomic_write(folder / f'{row["sample_id"]}.json', [canonical_bytes(record) + b"\n"])
        print(f'{row["sample_id"]} reviewed by metrics', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "generate", "inspect-smoke"))
    for name in ("config", "stage0", "dataset", "shared-manifest", "model-lock", "sample",
                 "routes", "out", "model-index", "metric-index", "torch-index", "smoke-root"):
        parser.add_argument("--" + name, type=Path,
                            required=name in {"config", "stage0", "dataset", "shared-manifest", "model-lock"})
    parser.add_argument("--shared-sha256", required=True)
    parser.add_argument("--route-sha256")
    parser.add_argument("--condition", choices=list(CODES))
    args = parser.parse_args()
    options = {
        "select": ("sample", "routes", "route_sha256"),
        "generate": ("sample", "out", "condition", "model_index", "metric_index", "torch_index"),
        "inspect-smoke": ("out", "smoke_root"),
    }
    missing = ["--" + name.replace("_", "-") for name in options[args.action] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.action} requires {', '.join(missing)}")
    data = LockedSources(args)
    if args.action == "select":
        lock_sample(args, data)
    elif args.action == "inspect-smoke":
        inspect_smoke(args, data)
    else:
        generate(args, data)


if __name__ == "__main__":
    main()
