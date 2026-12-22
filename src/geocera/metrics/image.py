"""Stage 4 image metrics on immutable RQ pools."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from geocera.artifacts import canonical_bytes, commit_artifact, digest, file_checksum, open_artifact, read_records
from geocera.config import load_config
from geocera.experiments.matching import intersect_slots, slot_key
from geocera.generation.runner import LockedSources, read_png, verified_result
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.records import ArtifactMeta
from geocera.shared import blob_for, decode_masks, load_rgb

from .aggregate import aggregate
from .diagnostics import diagnostics, read_permissions
from .pairs import pairs

METRICS = ("source_lpips", "intra_class_lpips", "intra_source_lpips", "dino_cosine",
           "depth_consistency", "keep_pixel_error")


def depth_consistency(source, synthetic, valid, percentiles):
    if not valid.any():
        return None, "empty_valid_depth"
    first, low1, high1 = normalize_depth(source[valid], percentiles)
    second, low2, high2 = normalize_depth(synthetic[valid], percentiles)
    if high1 <= low1 or high2 <= low2:
        return None, "degenerate_depth"
    return float(1 - abs(first - second).mean()), None


class Models:
    def __init__(self, args):
        from geocera.models.depth import DepthEstimator
        from geocera.models.embedding import DinoEmbedder
        from geocera.models.registry import read_index
        from geocera.models.shared_runtime import LockedModels
        import lpips

        if args.model_index is None or args.torch_index is None:
            raise ValueError("Image metrics require --model-index and --torch-index")
        config = load_config(args.config)
        models = LockedModels(config, args.model_index, args.model_lock, ["dinov3", "depth"])
        self.torch = models.torch
        pins, index = read_index(args.model_lock)["torchvision"], read_index(args.torch_index)
        for name in ("lpips_backbone", "lpips_calibration"):
            if (index[name]["sha256"] != pins[name] or file_checksum(Path(index[name]["path"])) != pins[name]):
                raise ValueError(f"Locked LPIPS weights differ: {name}")
        self.lpips = lpips.LPIPS(net="alex", model_path=index["lpips_calibration"]["path"],
                                 pnet_rand=True).eval().requires_grad_(False)
        weights = self.torch.load(index["lpips_backbone"]["path"], map_location="cpu", weights_only=True)
        net = self.lpips.net
        layers = dict(net.named_modules())
        state = {layer + "." + key.rsplit(".", 1)[1]: weights["features." + key]
                 for layer, module in layers.items() if isinstance(module, self.torch.nn.Conv2d)
                 for key in (layer.rsplit(".", 1)[1] + ".weight", layer.rsplit(".", 1)[1] + ".bias")}
        net.load_state_dict(state, strict=True)
        self.lpips.to("cuda")
        self.dino = DinoEmbedder(models, config.scientific)
        self.depth = DepthEstimator(models, config.scientific)
        self.lpips_size = config.scientific["preprocess"]["lpips"]

    def lpips_input(self, rgb):
        torch = self.torch
        width, height = self.lpips_size
        h, w = rgb.shape[:2]
        scale = min(width / w, height / h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (width - new_w) // 2, (height - new_h) // 2
        source = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 255
        fit = torch.nn.functional.interpolate(source, (new_h, new_w), mode="bilinear",
                                               align_corners=False, antialias=True)
        result = torch.zeros((1, 3, height, width), dtype=torch.float32)
        result[:, :, y:y + new_h, x:x + new_w] = (2 * fit - 1)
        return result

    def distance(self, first, second):
        with self.torch.inference_mode():
            value = float(self.lpips(first.to("cuda"), second.to("cuda")).item())
        if not np.isfinite(value):
            raise ValueError("Nonfinite LPIPS output")
        return value


def scopes(pools, rq):
    for method, rows in pools.items():
        yield "all", method, rows
        yield "diffusion", method, [row for row in rows if row["route"] == "diffusion"]
    if rq == "RQ2":
        for first, second in combinations(("B1", "B2", "B3"), 2):
            subset = {method: {slot_key(row): row for row in pools[method] if row["route"] == "diffusion"}
                      for method in (first, second)}
            keys = sorted(intersect_slots(subset))
            for method, values in subset.items():
                yield f"diffusion:{first}/{second}", method, [values[key] for key in keys]


def observations(scoped):
    for scope, method, rows in scoped:
        for row in rows:
            for metric in ("source_lpips", "dino_cosine", "depth_consistency", "keep_pixel_error"):
                yield scope, method, metric, row, None
        for metric, unit in (("intra_class_lpips", "class_id"), ("intra_source_lpips", "source_id")):
            for first, second in pairs(rows, unit):
                yield scope, method, metric, first, second


def evaluate(data, args, scoped, existing):
    models = None
    rows_by_id = {r["output_id"]: r for _, _, rows in scoped for r in rows}

    @lru_cache(maxsize=32)
    def synthetic(output_id):
        row = rows_by_id[output_id]
        verified_result(Path(row["result_path"]), output_id)
        return read_png(Path(row["output_path"]), (row["height"], row["width"]))

    @lru_cache(maxsize=16)
    def source(source_id):
        return load_rgb(args.dataset, data.inputs.train[source_id])

    @lru_cache(maxsize=64)
    def lpips_input(kind, key):
        return models.lpips_input(source(key) if kind == "source" else synthetic(key))

    for scope, method, metric, row, other in observations(scoped):
        source_id, output_id = row["source_id"], row["output_id"]
        other_id = other["output_id"] if other else None
        key = digest(canonical_bytes([scope, method, metric, output_id, other_id]))
        if int(key[:16], 16) % args.shards != args.shard_index:
            continue
        previous = existing(key)
        if previous is not None:
            yield previous
            continue
        reason = None
        keep_fraction = None
        image = synthetic(output_id)
        if metric == "keep_pixel_error":
            value = row["keep_pixel_error"]
            if value is None:
                reason = "exposure_only"
            elif value != 0:
                raise ValueError("Recorded Keep error is nonzero")
            else:
                from geocera.data.ui_mask import ui_pixels
                from geocera.generation.color import reference
                ui = ui_pixels(data.inputs.ui_layout, row["width"], row["height"]).locked
                base = reference(source(source_id), row["gain"], ui)
                keep = read_permissions(row) == 0
                if keep.any():
                    value = int(np.max(abs(image[keep].astype(np.int16) - base[keep])))
                    keep_fraction = float(keep.mean())
                else:
                    value, reason = None, "empty_keep"
        else:
            if models is None:
                models = Models(args)
            if metric == "source_lpips":
                value = models.distance(lpips_input("source", source_id), lpips_input("synthetic", output_id))
            elif other_id is not None:
                value = models.distance(lpips_input("synthetic", output_id), lpips_input("synthetic", other_id))
            elif metric == "dino_cosine":
                _, _, arrays = blob_for(data.shared_root, data.stages["embed-train"][source_id])
                left = unit_vectors(arrays["cls"])
                right = unit_vectors(models.dino([image])[0])
                value = float(np.clip(left @ right, -1, 1))
            else:
                _, meta, arrays = blob_for(data.shared_root, data.stages["segment"][source_id])
                objects, protected = decode_masks(meta, arrays)
                sky = objects[[i for i, item in enumerate(meta["regions"])
                               if item["semantic_label"] in {"sky", "cloud"}]].any(axis=0)
                raw, _ = models.depth(image)
                value, reason = depth_consistency(data.depth(source_id), raw, ~sky,
                                                  data.config.scientific["metrics"]["depth_percentiles"])
        yield {"key": key, "scope": scope, "method": method, "metric": metric, "group": row["group"],
               "class_id": row["class_id"], "source_id": source_id if other is None or
               other["source_id"] == source_id else None, "output_id": output_id, "pair_id": other_id,
               "route": row["route"], "value": value, "na_reason": reason,
               "keep_fraction": keep_fraction}


def run(args):
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise ValueError("Invalid metric shard")
    data = LockedSources(args)
    methods = ("B3",) if args.rq == "RQ1" else ("T", "B1", "B2", "B3")
    scope = "technical" if args.command == "diagnostics" else args.rq
    refs = {m: open_artifact(args.pool_dir / scope / m / "pool.jsonl", "eligible_augmentation")
            for m in methods}
    for ref in refs.values():
        if (ref.metadata.input_hashes.get("shared_manifest") != data.manifest.sha256
                or ref.metadata.input_hashes.get("split-lock") != data.inputs.hashes["split-lock"]
                or ref.metadata.input_hashes.get("model_lock") != data.model_hash):
            raise ValueError("Metric pool lineage differs")
    pools = {m: read_records(ref) for m, ref in refs.items()}
    if scope == "RQ2" and any(set(map(slot_key, rows)) != intersect_slots(
            {m: set(map(slot_key, p)) for m, p in pools.items()}) for rows in pools.values()):
        raise ValueError("RQ2 pool slots are not aligned")
    hashes = {m: ref.sha256 for m, ref in refs.items()}
    identity = digest(canonical_bytes([1, args.rq, hashes, data.model_hash,
                                        data.config.scientific["metrics"],
                                        data.config.scientific["preprocess"]]))
    output = args.out / identity
    if args.command == "diagnostics":
        if args.rq != "RQ2":
            raise ValueError("Diagnostics require a locked RQ2 pool")
        rows = diagnostics(data, pools)
        ref = commit_artifact(output / "diagnostics.jsonl", rows,
                              ArtifactMeta("diagnostics", identity, identity, hashes))
        return {"sha256": ref.sha256, "comparisons": len(rows)}
    scoped = list(scopes(pools, args.rq))
    metadata = ArtifactMeta("image_metrics", identity, identity, hashes)
    if not args.aggregate:
        def existing(key):
            path = output / "records" / key[:2] / f"{key}.jsonl"
            if not path.with_name(path.name + ".complete.json").exists():
                return None
            ref = open_artifact(path, "image_metrics")
            record, = read_records(ref)
            if ref.metadata != metadata or record["key"] != key:
                raise ValueError("Metric observation lineage differs")
            return record

        finished = []
        for row in evaluate(data, args, scoped, existing):
            key = row["key"]
            commit_artifact(output / "records" / key[:2] / f"{key}.jsonl", [row], metadata)
            finished.append(row)
        ref = commit_artifact(output / f"shard-{args.shard_index}-of-{args.shards}.jsonl", finished, metadata)
        return {"sha256": ref.sha256, "observations": len(finished)}
    rows = []
    for index in range(args.shards):
        ref = open_artifact(output / f"shard-{index}-of-{args.shards}.jsonl", "image_metrics")
        if ref.metadata != metadata:
            raise ValueError("Metric shard lineage differs")
        rows.extend(read_records(ref))
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image metric observations")
    coverage = {}
    for scope, method, selected in scoped:
        for group in ("Tail", "Medium"):
            group_rows = [row for row in selected if row["group"] == group]
            fallback = sum(row["route"] == "exposure_only" for row in group_rows)
            coverage[scope, method, group] = {"slots": len(group_rows), "fallback_slots": fallback,
                                               "fallback_rate": fallback / len(group_rows) if group_rows else None}
    report = aggregate(rows, coverage)
    present = {(r["scope"], r["method"], r["group"], r["metric"]) for r in report}
    for (scope, method, group), counts in sorted(coverage.items()):
        for metric in METRICS:
            if (scope, method, group, metric) not in present:
                report.append({"scope": scope, "method": method, "group": group, "metric": metric,
                               "value": None, "na_reason": "no_valid_observations", **counts,
                               "valid_classes": 0, "valid_observations": 0, "valid_sources": 0})
    ref = commit_artifact(output / "summary.jsonl", report,
                          ArtifactMeta("image_metric_summary", identity, identity, hashes))
    return {"sha256": ref.sha256, "rows": len(report)}
