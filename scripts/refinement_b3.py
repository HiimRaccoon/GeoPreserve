"""Controlled Phase 5 diagnostic variants on the immutable forty-slot B3 sample."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from geocera.artifacts import (
    atomic_write, canonical_bytes, digest, file_checksum, open_artifact, read_records,
)
from geocera.config import load_config
from geocera.evidence.regions import SKY
from geocera.generation.color import reference
from geocera.generation.policy import KEEP, light_owners, permissions
from geocera.generation.runner import LockedSources, generate_slot, pixel_hash, read_png, verified_result
from geocera.metrics.image import Models, depth_consistency
from geocera.models.embedding import unit_vectors
from geocera.records import RunContext
from geocera.shared import blob_for, decode_masks
from geocera.telemetry import cuda_probe
from geocera.uit.worker import worker_metadata

from qualitative_b3 import grid_energy, road_stats

VARIANTS = ("G1", "G2", "G4")
CODES = "ABCD"
SHA = "ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a"
POSITIVE = {
    "A": "Dense overcast sky completely covered by layered grey clouds, soft diffuse daylight, "
         "muted natural colors, soft shadows, atmospheric depth, realistic cloud texture.",
    "B": "Active light rainfall, visible fine rain streaks, naturally wet road surface, subtle water reflections, "
         "dark rain clouds, diffuse daylight, realistic moisture while preserving the original road material.",
    "C": "Atmospheric blue hour immediately after sunset, deep blue and violet sky, subtle warm horizon glow, "
         "soft fading ambient light, realistic evening shadows, natural twilight color temperature.",
    "D": "Realistic nighttime photograph, deep dark blue sky, low ambient illumination, subtle illumination "
         "from existing light sources, natural nighttime contrast, visible silhouettes and realistic shadow detail.",
}
NEGATIVE = {
    "A": "blue sky, direct sunlight, bright sunshine, hard shadows",
    "B": "sunny weather, dry pavement, harsh sunlight, new lane markings, painted lines, artificial speckles",
    "C": "midday sunlight, bright daytime, harsh shadows, oversaturated sunset, new road markings",
    "D": "daylight, sunlight, daytime shadows, new streetlights, new buildings, new lane markings, glowing road patterns",
}


def variant_config(config, variant, code):
    base = config["diffusion"]
    conditions = {key: value.copy() for key, value in base["conditions"].items()}
    settings = {**base, "conditions": conditions}
    condition = conditions[code]
    if variant == "G1":
        settings["negative"] = f'{base["negative"]}, {NEGATIVE[code]}'
        condition["prompt"] = POSITIVE[code]
    elif variant == "G2":
        condition["strength"] = dict(zip(CODES, (.80, .78, .82, .86), strict=True))[code]
        condition["active_steps"] = int(base["steps"] * condition["strength"])
    elif variant == "G4":
        condition["depth_scale"] = dict(zip(CODES, (.65, .80, .70, .80), strict=True))[code]
    else:
        raise ValueError(f"Unknown diagnostic variant {variant}")
    return {**config, "diffusion": settings}


def token_records(scientific, tokenizer):
    rows = []
    for code in CODES:
        settings = variant_config(scientific, "G1", code)["diffusion"]
        texts = (" ".join((settings["prefix"], settings["conditions"][code]["prompt"], settings["suffix"])),
                 settings["negative"])
        positive, negative = [len(values) for values in tokenizer(
            list(texts), truncation=False, verbose=False).input_ids]
        rows.append({"condition": code, "positive_tokens": positive, "negative_tokens": negative,
                     "limit": settings["token_limit"], "positive": texts[0], "negative": texts[1],
                     "valid": max(positive, negative) <= settings["token_limit"]})
    return rows


def check_tokens(args):
    from transformers import CLIPTokenizer
    from geocera.models.registry import load_models

    config = load_config(args.config)
    assets = load_models(config, ["inpainting"], args.model_index, model_lock=args.model_lock)
    tokenizer = CLIPTokenizer.from_pretrained(assets.paths["inpainting"] / "tokenizer", local_files_only=True)
    rows = token_records(config.scientific, tokenizer)
    atomic_write(args.out / "G1-token-check.jsonl", [canonical_bytes(r) + b"\n" for r in rows])
    for row in rows:
        print(row["condition"], row["positive_tokens"], row["negative_tokens"], row["valid"], flush=True)
    if not all(row["valid"] for row in rows):
        raise ValueError("At least one G1 prompt exceeds the SD1.5 token limit")


def load_g0(args, data):
    sample = open_artifact(args.baseline / "sample.jsonl", "qualitative_sample")
    if sample.sha256 != SHA or file_checksum(args.sample) != SHA:
        raise ValueError("Expected the original forty-slot qualitative sample")
    rows = read_records(sample)
    expected = Counter((code, group) for code in CODES for group in ("Tail", "Medium") for _ in range(5))
    if (len({row["source_id"] for row in rows}) != 40
            or Counter((r["executed_condition"], r["group"]) for r in rows) != expected
            or sample.metadata.input_hashes["shared_manifest"] != data.manifest.sha256
            or sample.metadata.input_hashes["model_lock"] != data.model_hash):
        raise ValueError("Baseline sample lineage differs")
    return sample, [row for row in rows if row["executed_condition"] == args.condition]


def generate(args):
    import torch
    from geocera.models.diffusion import load_inpainting, propose
    from geocera.models.shared_runtime import LockedModels

    data = LockedSources(args)
    sample, rows = load_g0(args, data)
    cfg = variant_config(data.config.scientific, args.variant, args.condition)
    worker = worker_metadata()
    root = args.out / args.variant
    hashes = {**sample.metadata.input_hashes, "qualitative_sample": sample.sha256,
              "variant_config": digest(canonical_bytes(cfg["diffusion"]))}
    pipe = None
    assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
    probe = cuda_probe(torch, worker["mig_profile"])
    generated = []
    for row in rows:
        key = row["sample_id"]
        base_dir = args.baseline / "run" / "B3" / key
        base_path = base_dir / "result.jsonl"
        baseline = verified_result(base_path, digest(canonical_bytes([sample.sha256, row])))
        if any(baseline[k] != v for k, v in row.items()):
            raise ValueError(f"Baseline generation differs from the locked sample: {key}")
        source = data.source(row["source_id"])
        raw = data.depth(row["source_id"])
        caps = permissions(*source[1:4], "B3", args.condition)
        baseline_caps = read_png(base_dir / "permissions.png", caps.shape)[..., 0]
        if not np.array_equal(caps, baseline_caps) or pixel_hash(source[0]) != row["source_hash"]:
            raise ValueError(f"Source or permission differs from G0: {key}")
        path = root / "run" / "B3" / key / "result.jsonl"
        identity = digest(canonical_bytes([hashes, args.variant, row]))
        proposal_identity = [1, args.variant, cfg["diffusion"], data.model_hash, row["depth_sha256"]]

        def inference(inputs, settings, condition, seed):
            nonlocal pipe
            if pipe is None:
                pipe = load_inpainting(assets.assets.paths, settings["scheduler"])
            return propose(pipe, inputs, settings, condition, seed)

        record = generate_slot(path, identity, proposal_identity, row, cfg, source, raw, inference,
                               RunContext(identity, "verification", root / "cost", job_id=worker["job_id"],
                                          input_hashes=hashes), probe, gallery=True)
        if record["mask_sha256"] != baseline["mask_sha256"] or record["keep_pixel_error"] != 0:
            raise ValueError(f"Permission checksum or Keep error differs: {key}")
        generated.append((record, baseline))
        print(f"{args.variant} {key} generated", flush=True)
    del pipe
    torch.cuda.empty_cache()
    args.model_index = args.metric_index
    models = Models(args)
    for row, baseline in generated:
        key = row["sample_id"]
        target = root / "run" / "B3" / key
        base_dir = args.baseline / "run" / "B3" / key
        source = row["source_id"]
        rgb, regions, masks, protected, ui = data.source(source)
        shape = rgb.shape[:2]
        caps = read_png(target / "permissions.png", shape)[..., 0]
        reference_rgb = reference(rgb, row["gain"], ui)
        g0_metrics = json.loads((args.baseline / "gallery" / f"{key}.json").read_text())
        if (pixel_hash(reference_rgb) != g0_metrics["T_pixel_hash"]
                or g0_metrics["output_pixel_hash"] != baseline["output_pixel_hash"]):
            raise ValueError(f"Baseline metric or exposure reference differs: {key}")
        photos = {"original": rgb, "T": reference_rgb,
                  "proposal": read_png(target / "proposal.png", shape),
                  "B3": read_png(target / "synthetic.png", shape),
                  "G0": read_png(base_dir / "synthetic.png", shape)}
        features = {name: models.lpips_input(image) for name, image in photos.items()}
        scores = {label: models.distance(features[left], features["B3"]) for label, left in
                  (("lpips_original_B3", "original"), ("lpips_T_B3", "T"),
                   ("lpips_proposal_B3", "proposal"), ("lpips_G0_B3", "G0"))}
        _, _, arrays = blob_for(data.shared_root, data.stages["embed-train"][source])
        cosine = float(np.clip(unit_vectors(arrays["cls"])
                               @ unit_vectors(models.dino([photos["B3"]])[0]), -1, 1))
        _, meta, packed = blob_for(data.shared_root, data.stages["segment"][source])
        objects, _ = decode_masks(meta, packed)
        labels = [item["semantic_label"] for item in meta["regions"]]
        sky = objects[[i for i, label in enumerate(labels) if label in SKY]].any(axis=0)
        road = objects[[i for i, label in enumerate(labels) if label == "road"]].any(axis=0) & ~ui
        variant_depth, _ = models.depth(photos["B3"])
        depth_value, na = depth_consistency(data.depth(source), variant_depth, ~sky,
                                            cfg["metrics"]["depth_percentiles"])
        error = int(np.abs(photos["B3"][caps == KEEP].astype(np.int16)
                           - reference_rgb[caps == KEEP]).max(initial=0))
        if error:
            raise ValueError(f"Keep bytes changed: {key}")
        owners = light_owners(regions, masks, caps, "B3", args.condition)
        record = {
            **{k: row[k] for k in ("sample_id", "source_id", "slot_id", "class_id", "group", "gain",
                                    "executed_condition", "noise_seed", "width", "height", "mask_sha256",
                                    "source_hash", "depth_sha256", "output_pixel_hash", "output_sha256",
                                    "observed", "runtime_seconds", "peak_allocated_bytes")},
            **scores, "variant": args.variant, "dino_cosine": cosine, "depth_consistency": depth_value,
            "depth_na_reason": na, "keep_pixel_error": error, **hashes,
            "job_id": worker["job_id"], "T_pixel_hash": pixel_hash(reference_rgb),
            "G0_pixel_hash": baseline["output_pixel_hash"],
            "grid": grid_energy(photos, caps, owners, regions, masks, cfg["evidence"]["grid"]),
            "road": road_stats({k: v for k, v in photos.items() if k != "G0"}, caps, road),
        }
        atomic_write(root / "metrics" / f"{key}.json", [canonical_bytes(record) + b"\n"])
        print(f"{args.variant} {key} scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tokens", "generate"))
    for name in ("config", "model-lock", "model-index", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage0", "dataset", "shared-manifest", "sample", "baseline", "metric-index", "torch-index"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shared-sha256")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--condition", choices=list(CODES))
    args = parser.parse_args()
    if args.action == "tokens":
        check_tokens(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
