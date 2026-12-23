"""Run locked slots, publish verified PNGs, and resume by content identity."""

from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from geocera.artifacts import (atomic_write, canonical_bytes, commit_artifact, digest, file_checksum,
                               marker_path, open_artifact, read_records, writer_lock)
from geocera.config import ADAPTIVE_GENERATION, generation_mode, load_config, resolved_diffusion
from geocera.data.ui_mask import ui_pixels
from geocera.models.depth import normalize_depth
from geocera.records import ArtifactMeta, RunContext
from geocera.shared import blob_for, decode_depth, decode_masks, load_rgb, locked_inputs
from geocera.telemetry import DeviceProbe, cuda_probe, measure_stage
from geocera.uit.worker import worker_metadata

from .color import reference
from .composite import composite, light_aware_composite
from .policy import INPAINT, KEEP, LIGHT, light_owners, permissions
from .routing import METHODS, plan_source
from .strength import strength_maps


def pixel_hash(rgb):
    height, width = rgb.shape[:2]
    return digest(struct.pack(">QQ", width, height) + rgb.tobytes())


def png_bytes(rgb):
    with BytesIO() as buffer:
        Image.fromarray(rgb).save(buffer, format="PNG")
        return buffer.getvalue()


def read_png(path, shape):
    with Image.open(path) as png:
        if png.format != "PNG" or png.mode != "RGB" or png.size != (shape[1], shape[0]):
            raise ValueError(f"Unexpected PNG format, channels or size: {path}")
        return np.asarray(png).copy()


class LockedSources:
    def __init__(self, args):
        self.args = args
        self.config = load_config(args.config)
        self.inputs = locked_inputs(args.stage0, require_ui=True)
        self.model_hash = file_checksum(args.model_lock)
        self.manifest = open_artifact(args.shared_manifest, "shared_manifest")
        if (self.manifest.sha256 != args.shared_sha256 or
                self.manifest.metadata.input_hashes != {**self.inputs.hashes, "model_lock": self.model_hash}):
            raise ValueError("Shared manifest checksum or lineage differs")
        self.shared_root = args.shared_manifest.parents[2]
        self.stages = defaultdict(dict)
        for row in read_records(self.manifest):
            stage = row["stage"]
            if stage in {"segment", "depth", "score", "embed-train"}:
                key = row["image_id"]
                if key in self.stages[stage]:
                    raise ValueError(f"Duplicate shared source: {stage} {key}")
                self.stages[stage][key] = row
        for stage in ("segment", "depth", "score"):
            if set(self.stages[stage]) != set(self.inputs.sources):
                raise ValueError(f"Shared source coverage mismatch: {stage}")
        self.slots = defaultdict(list)
        slot_ids = set()
        for slot in read_records(open_artifact(args.stage0 / "slots.jsonl", "slots")):
            if slot["slot_id"] in slot_ids or slot["slot_id"] != f'{slot["class_id"]}:{slot["slot_index"]}':
                raise ValueError("Invalid slot identity")
            slot_ids.add(slot["slot_id"])
            self.slots[slot["source_id"]].append(slot)
        self.groups = {row["class_id"]: row["group"] for row in
                       read_records(open_artifact(args.stage0 / "class-summary.jsonl", "class_summary"))}

    def source(self, source_id):
        entry = self.inputs.train[source_id]
        rgb = load_rgb(self.args.dataset, entry)
        segment = self.stages["segment"][source_id]
        _, meta, packed = blob_for(self.shared_root, segment)
        _, protected = decode_masks(meta, packed)
        _, score, _ = blob_for(self.shared_root, self.stages["score"][source_id])
        _, raw, arrays = blob_for(self.shared_root, score["raw_artifact"])
        detector_scores = {row["region_id"]: row["detector_score"] for row in meta["regions"]}
        rows = [{**row, "detector_score": detector_scores[row["parent_region_id"]]}
                for row in score["regions"]]
        flags = score["flags"]
        if (raw["segmentation_sha256"] != segment["sha256"]
                or [r["region_id"] for r in raw["regions"]] != [r["region_id"] for r in rows]
                or score["source_id"] != source_id or flags["caution"] != (flags["margin"] <= 0)):
            raise ValueError(f"Invalid C2 scoring lineage: {source_id}")
        masks = np.unpackbits(arrays["masks"], axis=1, count=protected.size).reshape(
            len(rows), *protected.shape).view(bool)
        ui = ui_pixels(self.inputs.ui_layout, entry["width"], entry["height"])
        if np.any(rgb[ui.fill] != 128):
            raise ValueError("Unexpected source UI bytes")
        return rgb, rows, masks, protected | ui.locked, ui.locked

    def depth(self, source_id):
        _, _, arrays = blob_for(self.shared_root, self.stages["depth"][source_id])
        return decode_depth(arrays)


def verify_routing(path, counts, groups):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["version"] == "after"]
    expected = {(r["group"], r["method"], key): int(r[f"{key}_count"])
                for r in rows for key in ("A", "B", "C", "D", "fallback")}
    keys = {(group, method, route) for group in {"All", *groups} for method in METHODS
            for route in ("A", "B", "C", "D", "fallback")}
    if set(expected) != keys:
        raise ValueError("Phase 4 routing reference has missing rows")
    differences = {"/".join(key): [expected[key], counts[key]]
                   for key in sorted(keys) if expected[key] != counts[key]}
    if differences:
        raise ValueError(f"Phase 4 routing discrepancy (expected, observed): {differences}")


def run_root(args, run_id):
    return args.out / run_id


def record_path(root, method, route, smoke=False):
    slot = f'{route["class_id"]}-{route["slot_index"]}'
    if smoke:
        slot = f'{slot}-{route["executed_condition"]}'
    return root / method / slot / "result.jsonl"


def verified_result(path, identity, shape=None):
    ref = open_artifact(path, "generation")
    result, = read_records(ref)
    if ref.metadata.config_hash != identity or result["output_id"] != identity:
        raise ValueError("Generation identity mismatch")
    out = path.parent / "synthetic.png"
    if file_checksum(out) != result["output_sha256"]:
        raise ValueError("Generation PNG checksum differs")
    image = read_png(out, shape or (result["height"], result["width"]))
    if pixel_hash(image) != result["output_pixel_hash"]:
        raise ValueError("Generation pixel checksum differs")
    if file_checksum(path.parent / "permissions.png") != result["mask_sha256"]:
        raise ValueError("Generation permissions checksum differs")
    if result.get("strength_map_hash"):
        _, smoothed, _ = read_strength(path.parent, result)
        if digest(smoothed.tobytes()) != result["strength_map_hash"]:
            raise ValueError("Generation Strength Map checksum differs")
    return result


def read_strength(directory, result):
    path = directory / "strength.npz"
    if file_checksum(path) != result["strength_sha256"]:
        raise ValueError("Invalid Strength Map payload")
    with np.load(path, allow_pickle=False) as maps:
        return maps["raw"], maps["smoothed"], maps["ceiling"]


def store_arrays(path, **arrays):
    with BytesIO() as buffer:
        np.savez_compressed(buffer, **arrays)
        return atomic_write(path, [buffer.getvalue()])


def cached_proposal(path, key, produce, metadata=None):
    with writer_lock(path):
        marker = path.with_suffix(".jsonl")
        if marker_path(marker).exists():
            ref = open_artifact(marker, "proposal")
            item, = read_records(ref)
            if (item["key"] != key or ref.metadata.config_hash != key
                    or item["sha256"] != file_checksum(path)):
                raise ValueError("Proposal cache mismatch")
            with np.load(path, allow_pickle=False) as cached:
                return cached["image"], item["observed"], item["sha256"]
        proposal, observed = produce()
        checksum = store_arrays(path, image=proposal)
        commit_artifact(marker, [{**(metadata or {}), "key": key, "sha256": checksum, "observed": observed}],
                        ArtifactMeta("proposal", key, key, {}))
        return proposal, observed, checksum


def adaptive_proposal(directory, cache, science, route, base, caps, regions, masks, depth,
                      make_proposal, model_lock_hash):
    from geocera.models.diffusion import differential_schedule_steps, prepare_differential_inputs

    settings = science["generation"]
    method, code = route["method"], route["executed_condition"]
    raw, smoothed, ceiling = strength_maps(caps, regions, masks, method, code, settings)
    strength_hash = digest(smoothed.tobytes())
    diffusion = resolved_diffusion(science, code)
    condition = diffusion["conditions"][code]
    proposal_dependencies = {
        "algorithm_version": "r4.2-v1", "generation_mode": ADAPTIVE_GENERATION, "method": method,
        "strength_map_hash": strength_hash, "strength_policy": {k: settings[k] for k in ("bounds", "gamma", "tau_light")},
        "smoothing_config": settings["smoothing"], "total_steps": diffusion["steps"],
        "scheduler_config": diffusion["scheduler"], "token_limit": diffusion["token_limit"],
        "resolved_prompt": " ".join((diffusion["prefix"], condition["prompt"], diffusion["suffix"])),
        "resolved_negative": diffusion["negative"], "cfg": condition["cfg"], "depth_scale": condition["depth_scale"],
        "executed_condition": code, "gain": route["gain"], "noise_seed": route["noise_seed"],
        "depth_sha256": route["depth_sha256"], "depth_percentiles": science["metrics"]["depth_percentiles"],
        "base_pixel_hash": pixel_hash(base), "model_lock_hash": model_lock_hash,
    }
    key = digest(canonical_bytes(proposal_dependencies))
    def propose_once():
        if smoothed.max() <= 1e-5:
            return base.astype(np.float32) / 255, {"active_steps": 0, "differential": True, "s_top": 0.0}
        normalized, _, _ = normalize_depth(depth, science["metrics"]["depth_percentiles"])
        inputs, padded = prepare_differential_inputs(base, smoothed, np.repeat(normalized[..., None], 3, axis=2))
        proposal, observed = make_proposal(inputs, diffusion, condition, route["noise_seed"], padded_strength=padded)
        return proposal[:base.shape[0], :base.shape[1]], observed

    proposal, observed, proposal_sha = cached_proposal(cache / f"{key}.npz", key, propose_once,
                                                       proposal_dependencies)
    active, _, thresholds = differential_schedule_steps(smoothed, diffusion["steps"])
    pixels = int(np.count_nonzero(caps == INPAINT))
    mean_steps = sum(np.count_nonzero(smoothed >= threshold - 1e-6) for threshold in thresholds) / pixels if pixels else None
    metadata = {
        "proposal_key": key, "proposal_sha256": proposal_sha, "strength_map_hash": strength_hash,
        "strength_sha256": store_arrays(directory / "strength.npz", raw=raw, smoothed=smoothed, ceiling=ceiling),
        "pixel_max_active_steps": active, "inpaint_mean_steps": mean_steps,
        "latent_active_steps": observed["active_steps"], "effective_active_steps": observed["active_steps"],
        "zero_effective_support": observed["active_steps"] == 0,
        "resolved_prompt": proposal_dependencies["resolved_prompt"],
        "resolved_negative": proposal_dependencies["resolved_negative"],
    }
    return proposal, observed, diffusion, metadata


def generate_slot(path, identity, proposal_identity, route, science, source, depth,
                  make_proposal, context, probe, gallery, *, proposal_cache=None):
    rgb, regions, masks, protected, ui = source
    directory = path.parent
    with writer_lock(directory / "slot"):
        if marker_path(path).exists():
            result = verified_result(path, identity, rgb.shape[:2])
            return result
        attempt_file = directory / "attempt.txt"
        attempt = int(attempt_file.read_text()) + 1 if attempt_file.exists() else 1
        atomic_write(attempt_file, [str(attempt).encode()])
        context = RunContext(identity, context.phase, context.output_root, attempt=attempt,
                             job_id=context.job_id, method=route["method"],
                             config_hash=identity, input_hashes=context.input_hashes)
        base = reference(rgb, route["gain"], ui)
        caps = np.zeros(rgb.shape[:2], dtype=np.uint8)
        proposal = None
        adaptive = generation_mode(science) == ADAPTIVE_GENERATION
        adaptive_metadata = {
            "algorithm_version": "r4.2-v1", "generation_mode": ADAPTIVE_GENERATION,
            "compositing_version": "light-aware-v1", "proposal_key": None, "proposal_sha256": None,
            "strength_map_hash": None, "pixel_max_active_steps": 0, "latent_active_steps": 0,
            "effective_active_steps": 0, "inpaint_mean_steps": None, "zero_effective_support": False,
        } if adaptive else {}
        with measure_stage(context, route["route"], probe) as cost:
            with cost.segment("compute"):
                observed = {}
                config = science["diffusion"]
                if route["route"] == "diffusion":
                    from geocera.models.diffusion import prepare_inputs

                    condition = route["executed_condition"]
                    caps = permissions(regions, masks, protected, route["method"], condition)
                    owners = light_owners(regions, masks, caps, route["method"], condition)
                    if adaptive:
                        proposal, observed, config, metadata = adaptive_proposal(
                            directory, proposal_cache, science, route, base, caps, regions, masks, depth,
                            make_proposal, proposal_identity[2])
                        adaptive_metadata.update(metadata)
                        if metadata["zero_effective_support"]:
                            output = base
                        else:
                            output, ratios = light_aware_composite(
                                base, proposal, caps, owners, science, regions=regions, masks=masks,
                                grid_feather_radius=science["generation"]["grid_feather_px"])
                            light = ratios[caps == LIGHT]
                            adaptive_metadata["light_ratio"] = ({
                                "pixels": int(light.size), "mean": float(light.mean(dtype=np.float64)),
                                "std": float(light.std(dtype=np.float64)),
                                "percentiles": np.percentile(light, [5, 25, 50, 75, 95]).tolist(),
                            } if light.size else None)
                    else:
                        edit = caps != KEEP
                        proposal_key = digest(canonical_bytes([
                            proposal_identity, route["noise_seed"], condition, route["gain"], pixel_hash(base),
                            digest(np.packbits(edit).tobytes()),
                        ]))
                        proposal_file = directory.parents[2] / "proposals" / f"{proposal_key}.npz"

                        def produce():
                            normalized, _, _ = normalize_depth(depth, science["metrics"]["depth_percentiles"])
                            inputs = prepare_inputs(base, edit, np.repeat(normalized[..., None], 3, axis=2))
                            image, details = make_proposal(inputs, config, config["conditions"][condition],
                                                           route["noise_seed"])
                            return image[:rgb.shape[0], :rgb.shape[1]], details

                        proposal, observed, _ = cached_proposal(proposal_file, proposal_key, produce)
                        output = composite(base, proposal, caps, owners, science)
                else:
                    output = base
            with cost.segment("io"):
                target = directory / "synthetic.png"
                output_sha = atomic_write(target, [png_bytes(output)])
                decoded = read_png(target, rgb.shape[:2])
                error = int(np.abs(decoded[caps == KEEP].astype(np.int16)
                                   - base[caps == KEEP]).max(initial=0))
                if error or not np.array_equal(decoded[ui], rgb[ui]):
                    raise ValueError("Keep or UI bytes changed")
                caps_path = directory / "permissions.png"
                caps_sha = atomic_write(caps_path, [png_bytes(np.repeat(caps[..., None], 3, axis=2))])
                if gallery:
                    from .review import write_review
                    write_review(directory, rgb, caps, proposal, decoded, route)
            cost.add_counts(generated=1)
        result = {
            **route, **adaptive_metadata, "output_id": identity, "phase": context.phase, "source_hash": pixel_hash(rgb),
            "output_sha256": output_sha, "output_pixel_hash": pixel_hash(decoded),
            "output_path": "synthetic.png", "mask_path": "permissions.png", "mask_sha256": caps_sha,
            "width": rgb.shape[1], "height": rgb.shape[0], "status": "technical_valid",
            "attempt": attempt, "keep_pixel_error": error if adaptive or proposal is not None else None,
            "areas": {name: int(np.count_nonzero(caps == code))
                      for code, name in enumerate(("keep", "light", "inpaint"))},
            "resolved_config": config if proposal is not None else None,
            "observed": observed, "runtime_seconds": cost.event.compute_seconds,
            "peak_allocated_bytes": cost.event.peak_allocated_bytes,
            "peak_reserved_bytes": cost.event.peak_reserved_bytes,
        }
        commit_artifact(path, [result], ArtifactMeta("generation", identity, identity, context.input_hashes))
        return result


def run(args):
    data = LockedSources(args)
    cfg = data.config.scientific
    adaptive = generation_mode(cfg) == ADAPTIVE_GENERATION
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise ValueError("Invalid generation shard")
    if (args.verify_routing or args.smoke) and args.shards != 1:
        raise ValueError("Routing verification and smoke require all sources in one shard")
    if args.smoke and args.execute:
        raise ValueError("Choose smoke or explicit generation")
    sources = sorted(data.slots)[args.shard_index::args.shards]
    settings = {k: cfg[k] for k in ("root_seed", "evidence", "routing", "diffusion", "composition",
                                     "segmentation", "metrics")}
    if adaptive:
        settings.update(generation=cfg["generation"], algorithm_version="r4.2-v1",
                        compositing_version="light-aware-v1")
    hashes = {**data.inputs.hashes, "shared_manifest": data.manifest.sha256, "model_lock": data.model_hash}
    mode = "smoke" if args.smoke else args.phase
    run_id = digest(canonical_bytes([1 if args.smoke else 2, mode, settings, hashes]))
    root = run_root(args, run_id)
    worker = worker_metadata()
    context = RunContext(run_id, mode, root / "cost", job_id=worker["job_id"], input_hashes=hashes)
    counts, planned, selection, feasible_selection = Counter(), [], {}, {}
    exposure_selection = {}
    for source_id in sources:
        source = data.source(source_id)
        routes = plan_source(data.slots[source_id], *source[1:4], source[0], cfg)
        entry = data.inputs.train[source_id]
        for (method, _), route in routes.items():
            group = data.groups[route["class_id"]]
            route["group"] = group
            route["depth_sha256"] = data.stages["depth"][source_id]["sha256"]
            route["source_hash"] = entry["pixel_hash"]
            planned.append(route)
            if method != "T":
                code = route["executed_condition"] or "fallback"
                counts["All", method, code] += 1
                counts[group, method, code] += 1
            if args.smoke and method in METHODS:
                size = entry["width"], entry["height"]
                if route["route"] == "diffusion":
                    key = (*size, route["executed_condition"], method) if adaptive else (*size, route["executed_condition"])
                    if key not in selection or method > selection[key]["method"]:
                        selection[key] = route
                elif adaptive:
                    exposure_selection.setdefault((*size, method), route)
                for code in route["feasible"]:
                    key = (*size, code, method) if adaptive else (*size, code)
                    if key not in feasible_selection or method > feasible_selection[key]["method"]:
                        feasible_selection[key] = {
                            **route, "executed_condition": code, "route": "diffusion",
                            "gain": cfg["diffusion"]["conditions"][code]["gain"], "smoke_override": True,
                        }
    if args.verify_routing:
        verify_routing(args.verify_routing, counts, set(data.groups.values()) - {"Head"})
    planned.sort(key=lambda row: (row["class_id"], row["slot_index"], row["method"]))
    if args.smoke:
        sizes = [(1536, 662), (1030, 703)]
        required = {(*size, code) for size in sizes for code in "ABCD"}
        if adaptive:
            required = {(*key, method) for key in required for method in METHODS}
        selection = {**feasible_selection, **selection}
        if set(selection) != required:
            raise ValueError(f"Missing smoke routes: {sorted(required - selection.keys())}")
        if adaptive:
            t_by_slot = {row["slot_id"]: row for row in planned if row["method"] == "T"}
            for size in sizes:
                fallback = sorted(key for key in exposure_selection if key[:2] == size)
                if not fallback:
                    raise ValueError(f"Missing Exposure Only smoke route: {size}")
                route = exposure_selection[fallback[0]]
                selection[(*size, "exposure", route["method"])] = route
                selection[(*size, "exposure", "T")] = t_by_slot[route["slot_id"]]
        planned = [selection[key] for key in sorted(selection)]
    route_ref = commit_artifact(root / f"routes-{args.shard_index}-of-{args.shards}.jsonl", planned,
                               ArtifactMeta("routes", run_id, run_id, hashes))
    summary = {"run": run_id, "routes": len(planned), "route_manifest": str(route_ref.path),
               "routing_verified": bool(args.verify_routing)}
    if not (args.execute or args.smoke):
        return summary
    pipe, probe = None, DeviceProbe("cpu")

    def make_proposal(inputs, diffusion, condition, seed, **options):
        nonlocal pipe, probe
        if pipe is None:
            from geocera.models.diffusion import load_inpainting
            assets = load_models()
            pipe = load_inpainting(assets.paths, diffusion["scheduler"])
        from geocera.models.diffusion import propose
        return propose(pipe, inputs, diffusion, condition, seed, **options)

    def load_models():
        from geocera.models.shared_runtime import LockedModels
        models = LockedModels(data.config, args.model_index, args.model_lock, ["inpainting", "controlnet"])
        return models.assets

    if any(route["route"] == "diffusion" for route in planned):
        if args.model_index is None:
            raise ValueError("Diffusion requires --model-index")
        import torch
        probe = cuda_probe(torch, worker["mig_profile"])
    results = []
    active_source = None
    source, depth = None, None
    for route in sorted(planned, key=lambda row: (row["source_id"], row["method"], row["slot_index"])):
        method = route["method"]
        identity = digest(canonical_bytes([run_id, route]))
        if route["source_id"] != active_source:
            active_source = route["source_id"]
            source, depth = data.source(active_source), None
        is_diffusion = route["route"] == "diffusion"
        if is_diffusion and depth is None:
            depth = data.depth(active_source)
        proposal_identity = [1, cfg["diffusion"], data.model_hash, route["depth_sha256"]]
        path = record_path(root, method, route, args.smoke)
        result = generate_slot(path, identity, proposal_identity, route, cfg, source, depth,
                               make_proposal, context, probe if is_diffusion else DeviceProbe("cpu"),
                               args.smoke or args.gallery, proposal_cache=args.out / "r42-proposals")
        results.append({"method": method, "slot_id": route["slot_id"], "output_id": identity,
                        "result_path": path.relative_to(root).as_posix(),
                        "output_sha256": result["output_sha256"]})
    generated = commit_artifact(root / f"generated-{args.shard_index}-of-{args.shards}.jsonl",
                                sorted(results, key=lambda row: (row["method"], row["slot_id"])),
                                ArtifactMeta("generated", run_id, run_id,
                                             {**hashes, "routes": route_ref.sha256}))
    return {**summary, "generated": len(results), "generation_manifest": str(generated.path)}
