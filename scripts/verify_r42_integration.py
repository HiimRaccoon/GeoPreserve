"""Verify locked routing and R4.2 parity. Historical reference artifacts are read-only."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from geocera.artifacts import atomic_write, canonical_bytes, file_checksum, open_artifact, read_records
from geocera.config import ADAPTIVE_GENERATION, generation_mode
from geocera.generation.color import reference
from geocera.generation.composite import light_aware_composite
from geocera.generation.policy import KEEP, LIGHT, light_owners, permissions
from geocera.generation.runner import LockedSources, generate_slot, pixel_hash, png_bytes, read_png
from geocera.generation.strength import strength_maps
from geocera.models.diffusion import differential_schedule_steps, latent_strength_map, prepare_differential_inputs
from geocera.records import RunContext
from geocera.telemetry import cuda_probe
from geocera.uit.worker import worker_metadata


SAMPLE_SHA = "ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a"
ROUTES_SHA = "e2ef31d74f75661238a074f289f92faac66cab3e4b0471cf3b71b502896ce4cb"


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_json(path, value):
    atomic_write(path, [canonical_bytes(value) + b"\n"])


def routing(args):
    ref = open_artifact(args.routes, "routes")
    rows = read_records(ref)
    expected = {"B1": [615, 331, 642, 608, 181], "B2": [533, 261, 586, 576, 421],
                "B3": [548, 249, 580, 580, 420]}
    methods = Counter(row["method"] for row in rows)
    if methods != dict.fromkeys(("T", "B1", "B2", "B3"), 2377):
        raise ValueError(f"Unexpected route coverage: {methods}")
    counts = Counter((row["method"], row["executed_condition"]) for row in rows)
    actual = {method: [counts[method, code] for code in (*"ABCD", None)] for method in expected}
    if expected != actual or ref.sha256 != ROUTES_SHA:
        raise ValueError(f"Locked route or slot mismatch: {actual}, {ref.sha256}")
    by_key = {(row["method"], row["slot_id"]): row for row in rows}
    for row in rows:
        if row["method"] == "T":
            b3 = by_key["B3", row["slot_id"]]
            if (row["route"] != "exposure_only" or row["gain"] != b3["gain"]
                    or row["b3_executed_condition"] != b3["executed_condition"]):
                raise ValueError("T and B3 slot lineage differs")
    write_json(args.out / "routing.json", {"rows": len(rows), "sha256": ref.sha256,
                                            "counts": actual, "t_matches_b3": True})


def load_reference(args, route):
    item = route["sample_id"]
    path = args.round4 / "R4.2" / "run" / "B3" / item
    meta = json.loads((args.round4 / "R4.2" / "metrics" / f"{item}.json").read_bytes())
    key = meta["proposal_key"]
    for root in (args.round4, args.round3):
        proposal = root / "diff_proposals" / f"{key}.npz"
        if proposal.is_file():
            record, = read_records(open_artifact(proposal.with_suffix(".jsonl"), "proposal"))
            if record["key"] == key and file_checksum(proposal) == record["sha256"] == meta["proposal_sha256"]:
                with np.load(proposal, allow_pickle=False) as cache:
                    return cache["image"], record["observed"], path, meta
            raise ValueError(f"Corrupt R4.2 reference proposal {item}")
    raise FileNotFoundError(f"Missing verified R4.2 proposal for {item}")


def differences(left, right):
    delta = np.abs(left.astype(np.float64) - right)
    return {"equal": np.array_equal(left, right), "changed": int(np.count_nonzero(delta)),
            "max_absolute": float(delta.max(initial=0)), "mean_absolute": float(delta.mean())}


def cpu_parity(source, proposal, path, historical, route, config):
    import torch
    from torch.nn.functional import interpolate
    from geocera.experimental.round3 import (
        differential_schedule_steps as reference_schedule, light_aware_composite as reference_composite,
        prepare_differential_inputs as reference_inputs,
    )
    from geocera.experimental.round4 import build_smoothed_strength_map_r4
    from geocera.experimental.round5 import diagnose_light_only

    rgb, regions, masks, protected, ui = source
    code = route["executed_condition"]
    caps = permissions(regions, masks, protected, "B3", code)
    owners = light_owners(regions, masks, caps, "B3", code)
    old_caps = read_png(path / "permissions.png", caps.shape)[..., 0]
    old_owners = light_owners(regions, masks, old_caps, "B3", code)
    base = reference(rgb, route["gain"], ui)
    raw, smooth, _ = strength_maps(caps, regions, masks, "B3", code, config["generation"])
    old_raw, old_smooth, _ = build_smoothed_strength_map_r4("R4.2", old_caps, regions, masks, code)
    stored = np.load(path / "strength.npy", allow_pickle=False)
    _, padded = prepare_differential_inputs(base, smooth, rgb)
    _, old_pad = reference_inputs(base, old_smooth, rgb)
    strength_lat = latent_strength_map(torch.from_numpy(padded)[None, None]).numpy()
    old_lat = interpolate(torch.from_numpy(old_pad)[None, None], scale_factor=1 / 8, mode="area")
    old_lat = torch.where(old_lat > 1e-5, old_lat, torch.zeros_like(old_lat)).numpy()
    schedule = differential_schedule_steps(strength_lat, 50)
    old_schedule = reference_schedule(old_lat, 50)
    kwargs = {"regions": regions, "masks": masks, "grid_feather_radius": config["generation"]["grid_feather_px"]}
    output, ratio = light_aware_composite(base, proposal, caps, owners, config, **kwargs)
    old_output = reference_composite(base, proposal, old_caps, old_owners, config, **kwargs)
    old_png = read_png(path / "synthetic.png", caps.shape)
    light_report, _, _, old_ratio, _ = diagnose_light_only(
        rgb, base, proposal, old_output, old_caps, old_owners, regions, masks, ui, config)
    checks = {
        "permissions": differences(caps, old_caps), "owners": differences(owners, old_owners),
        "raw_strength": differences(raw, old_raw), "smoothed_strength": differences(smooth, old_smooth),
        "stored_strength": differences(smooth, stored), "latent_strength": differences(strength_lat, old_lat),
        "composite": differences(output, old_output), "illumination_ratio": differences(ratio[caps == LIGHT], old_ratio[caps == LIGHT])
        if (caps == LIGHT).any() else {"equal": True},
    }
    return {"checks": checks, "schedule_equal": schedule == old_schedule,
            "latent_active_steps": schedule[0], "light_ratio": light_report["pixel_weighted"],
            "old_pixel_hash": historical["output_pixel_hash"], "new_pixel_hash": pixel_hash(output),
            "reference_png_matches": pixel_hash(old_png) == historical["output_pixel_hash"],
            "keep_equal": np.array_equal(output[caps == KEEP], base[caps == KEEP]),
            "ui_equal": np.array_equal(output[ui], rgb[ui])}, output


def native_comparison(path, source, output, historical):
    # Preserve native panels and their original pixel edges.
    with_reference = np.concatenate((source, historical, output), axis=0)
    atomic_write(path, [png_bytes(with_reference)])


def metric_delta(args, core, old, source):
    from geocera.metrics.image import Models, depth_consistency
    from geocera.models.embedding import unit_vectors

    models = Models(SimpleNamespace(config=args.config, model_lock=args.model_lock,
                                    model_index=args.metric_index, torch_index=args.torch_index))
    vectors = unit_vectors(models.dino([source, old, core]))
    depths = [models.depth(image)[0] for image in (source, old, core)]
    valid = np.ones(source.shape[:2], bool)
    first = models.lpips_input(source)
    inputs = [models.lpips_input(image) for image in (old, core)]
    return {"reference_core_lpips": models.distance(*inputs),
            "source_lpips_delta": models.distance(first, inputs[1]) - models.distance(first, inputs[0]),
            "dino_cosine_delta": float(vectors[0] @ vectors[2] - vectors[0] @ vectors[1]),
            "depth_consistency": [depth_consistency(depths[0], value, valid, [2, 98])[0] for value in depths[1:]]}


def parity(args):
    import torch
    from geocera.models.diffusion import load_inpainting, propose
    from geocera.models.shared_runtime import LockedModels

    data = LockedSources(args)
    config = data.config.scientific
    if generation_mode(config) != ADAPTIVE_GENERATION or file_checksum(args.sample) != SAMPLE_SHA:
        raise ValueError("Expected locked R4.2 mode and forty-slot sample")
    sample = jsonl(args.sample)
    if len(sample) != 40 or Counter(row["executed_condition"] for row in sample) != dict.fromkeys("ABCD", 10):
        raise ValueError("Unexpected sample coverage")
    historical = {row["sample"]["sample_id"]: row["variants"]["R4.2"] for row in jsonl(args.published)}
    worker = worker_metadata()
    context = RunContext(f"r42-parity-{args.condition}", "verification", args.out / "cost", job_id=worker["job_id"])
    pipe = None
    if args.inference and (not worker["job_id"] or not torch.cuda.is_available()):
        raise RuntimeError("GPU parity requires a Slurm CUDA worker")
    probe = cuda_probe(torch, worker["mig_profile"]) if args.inference else None
    calls = 0

    def infer(inputs, settings, condition, seed, **options):
        nonlocal pipe, calls
        if pipe is None:
            assets = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
            pipe = load_inpainting(assets.assets.paths, settings["scheduler"])
        calls += 1
        return propose(pipe, inputs, settings, condition, seed, **options)

    rows = []
    for route in (row for row in sample if row["executed_condition"] == args.condition):
        key = route["sample_id"]
        source = data.source(route["source_id"])
        proposal, reference_observed, path, _ = load_reference(args, route)
        cpu, output = cpu_parity(source, proposal, path, historical[key], route, config)
        target = args.out / args.condition / key
        decoded_path = target / "cpu-composite.png"
        atomic_write(decoded_path, [png_bytes(output)])
        decoded = read_png(decoded_path, output.shape[:2])
        cpu["decoded_png_equal"] = np.array_equal(decoded, read_png(path / "synthetic.png", output.shape[:2]))
        cpu["pass"] = (all(check["equal"] for check in cpu["checks"].values())
                       and cpu["new_pixel_hash"] == cpu["old_pixel_hash"] and all(
                           cpu[name] for name in ("schedule_equal", "reference_png_matches", "decoded_png_equal",
                                                  "keep_equal", "ui_equal")))
        row = {"sample_id": key, "slot_id": route["slot_id"], "condition": args.condition,
               "job_id": worker["job_id"], "cpu": cpu}
        write_json(target / "parity.json", row)
        if args.inference and cpu["pass"]:
            run = target / "core"
            result_path = run / "result.jsonl"
            previous = calls
            result = generate_slot(result_path, f"{context.job_id}/{key}", [1, None, data.model_hash],
                                   route, config, source, data.depth(route["source_id"]), infer, context,
                                   probe, False, proposal_cache=target / "new-proposals")
            if calls != previous + 1:
                raise RuntimeError(f"GPU parity did not perform fresh core inference: {key}")
            with np.load(target / "new-proposals" / f'{result["proposal_key"]}.npz') as cache:
                tensor = differences(cache["image"], proposal)
            gpu_png = read_png(run / "synthetic.png", output.shape[:2])
            pixels = differences(gpu_png, decoded)
            gpu = {"proposal": tensor, "pixels": pixels, "pixel_hash": result["output_pixel_hash"],
                   "reference_pixel_hash": historical[key]["output_pixel_hash"], "observed": result["observed"],
                   "reference_observed": reference_observed, "keep_pixel_error": result["keep_pixel_error"],
                   "runtime_seconds": result["runtime_seconds"], "peak_vram_bytes": result["peak_allocated_bytes"],
                   "pass": tensor["equal"] and pixels["equal"] and result["keep_pixel_error"] == 0}
            if not pixels["equal"]:
                del pipe
                pipe = None
                torch.cuda.empty_cache()
                gpu["metric_delta"] = metric_delta(args, gpu_png, decoded, source[0])
            if key in {"A03", "B08", "C05", "D02"}:
                native_comparison(args.out / "comparisons" / f"{key}.png", source[0], gpu_png, decoded)
            row["gpu"] = gpu
            write_json(target / "parity.json", row)
        rows.append(row)
        print(key, "CPU", cpu["pass"], "GPU", row.get("gpu", {}).get("pass"), flush=True)
    write_json(args.out / f"{args.condition}.json", rows)
    return all(row["cpu"]["pass"] and (not args.inference or row.get("gpu", {}).get("pass")) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    route_parser = commands.add_parser("routing")
    for name in ("out", "routes"):
        route_parser.add_argument(f"--{name}", type=Path, required=True)
    parity_parser = commands.add_parser("parity")
    for name in ("out", "config", "stage0", "dataset", "shared-manifest", "model-lock", "sample",
                 "round3", "round4", "published"):
        parity_parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-index", "metric-index", "torch-index"):
        parity_parser.add_argument(f"--{name}", type=Path)
    parity_parser.add_argument("--shared-sha256", required=True)
    parity_parser.add_argument("--condition", choices="ABCD", required=True)
    parity_parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    if args.action == "routing":
        routing(args)
    else:
        return 0 if parity(args) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
