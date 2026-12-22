"""Validate and summarize the complete T076 shared artifact set."""

from collections import Counter
import json
import math
import re
import subprocess

import numpy as np

from .artifacts import atomic_write, canonical_bytes, commit_artifact, digest, open_artifact, read_records
from .config import load_config
from .data.ui_mask import ui_pixels
from .evidence.controls import shifted_mask
from .models.registry import read_index
from .records import ArtifactMeta
from .shared import (
    MODEL_NAMES, blob_for, cost_path, decode_depth, decode_masks, load_prototypes,
    locked_inputs, read_stage, stage_identity,
)


def distribution(values):
    if not values:
        return {"count": 0, "quantiles": None}
    quantiles = np.quantile(values, (0, .25, .5, .75, .9, 1), method="linear")
    return {"count": len(values), "quantiles": dict(zip(("min","q25","median","q75","q90","max"),
                                                       quantiles.tolist(), strict=True))}


def validate_raw_regions(meta, values, shape, expected_configs, classes):
    if meta["config_hash"] not in expected_configs:
        raise ValueError("Raw StreetCLIP configuration differs from worker provenance")
    size = math.prod(shape)
    regions = meta["regions"]
    masks = values["masks"]
    if (tuple(meta["shape"]) != shape or masks.dtype != np.uint8
            or masks.shape != (len(regions), (size + 7) // 8)):
        raise ValueError("Raw evidence mask dimensions differ from source")
    areas = np.unpackbits(masks, axis=1, count=size).sum(axis=1) / size
    if not np.array_equal(areas, np.asarray([row["area_fraction"] for row in regions], dtype=float)):
        raise ValueError("Raw evidence mask area differs from its region record")
    indices = [row["variant_index"] for row in regions]
    indices.extend(control["variant_index"] for row in regions for control in row["controls"])
    cosine = values["cosines"]
    if (cosine.shape != (len(indices) + 1, classes) or not np.isfinite(cosine).all()
            or sorted(indices) != list(range(1, len(indices) + 1))):
        raise ValueError("Raw cosine rows do not match the regional and area control variants")


def summarize_cost(events, job_ids, accounting):
    stages = {}
    for stage in sorted({event["stage"] for event in events}):
        attempts = [event for event in events if event["stage"] == stage]
        counts = Counter()
        for event in attempts:
            counts.update(event["counts"])
        row = {"attempts": len(attempts), "counts": dict(counts)}
        for key in ("wall_seconds", "compute_seconds", "model_load_seconds", "io_seconds"):
            values = [event[key] for event in attempts if event.get(key) is not None]
            row["measured_" + key] = sum(values) if values else None
            row[key + "_observations"] = len(values)
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            values = [event[key] for event in attempts if event.get(key) is not None]
            row[key] = max(values, default=None)
        stages[stage] = row
    allocations = {}
    profile_totals = Counter()
    for line in accounting.splitlines():
        job_id, elapsed, tres, state = line.rstrip("|").split("|")
        if job_id not in job_ids or job_id in allocations or not elapsed.isdigit() or not tres:
            continue
        seconds = int(elapsed)
        gres = dict(value.split("=", 1) for value in tres.split(",") if "=" in value)
        device_count = int(gres.get("gres/gpu", "0"))
        typed = {resource.removeprefix("gres/gpu:"): int(amount) for resource, amount in gres.items()
                 if resource.startswith("gres/gpu:")}
        if not device_count:
            device_count = sum(typed.values())
        for profile, count in typed.items():
            profile_totals[profile] += seconds * count
        if device_count > sum(typed.values()):
            profile_totals["unspecified"] += seconds * (device_count - sum(typed.values()))
        allocations[job_id] = {"state": state, "elapsed_seconds": seconds, "device_count": device_count}
    gpu_seconds = sum(profile_totals.values())
    return {"stages": stages, "allocations": allocations, "allocated_device_seconds": gpu_seconds,
            "allocated_device_hours": gpu_seconds / 3600, "by_profile_device_seconds": dict(profile_totals),
            "unavailable_allocations": sorted(job_ids - allocations.keys())}


def _model_provenance(args, stage, fingerprint, scientific, locked_models, dependencies):
    root = args.out / "runs" / args.run / "provenance" / stage
    files = sorted(root.glob("*.json"))
    verified = {}
    for path in files:
        row = json.loads(path.read_bytes())
        if row["fingerprint"] != fingerprint:
            continue
        for name in MODEL_NAMES[stage]:
            if row["models"][name] != locked_models[name]:
                raise ValueError(f"Model lineage differs from model lock: {name}")
        expected = stage_identity(stage, scientific, row["models"])
        if stage == "score":
            expected = digest(canonical_bytes([expected, *dependencies]))
        if expected != fingerprint:
            raise ValueError(f"Scientific configuration differs from stage fingerprint: {stage}")
        name = re.match(r"\d{4}-of-\d{4}", path.name)
        if name is None:
            raise ValueError("Invalid stage provenance name")
        manifest = args.out / "runs" / args.run / "manifests" / stage / (name[0] + ".jsonl")
        if open_artifact(manifest, stage).sha256 != row["manifest_sha256"]:
            raise ValueError("Worker provenance does not match stage manifest checksum")
        job = row["worker"]["job_id"]
        if args.require_slurm and not job:
            raise ValueError("Real shared artifacts require Slurm job provenance")
        verified[name[0]] = {"job_id": job, "manifest_sha256": row["manifest_sha256"]}
        if stage == "score":
            verified[name[0]]["raw_config"] = stage_identity("raw-score", scientific, row["models"])
    if set(verified) != {p.stem for p in (args.out/"runs"/args.run/"manifests"/stage).glob("*.jsonl")}:
        raise ValueError(f"Missing provenance for {stage}")
    return verified


def summarize_permission_disagreements(regions):
    """Compare effective B2 and B3 permissions across the four requested conditions."""
    region_counts, any_different = Counter(), Counter()
    totals, differences = Counter(), Counter()
    labels = set()
    for group, label, permissions in regions:
        labels.add(label)
        region_counts[group] += 1
        changed = False
        for condition in "ABCD":
            methods = permissions[condition]
            different = methods["B2"] != methods["B3"]
            key = (group, condition, label)
            totals[key] += 1
            differences[key] += different
            changed |= different
        any_different[group] += changed

    def rate(different, total):
        return {"different": different, "regions": total, "rate": different / total if total else None}

    by_group = {}
    for group in ("Tail", "Medium"):
        by_condition = {}
        for condition in "ABCD":
            by_label = {
                label: rate(differences[group, condition, label], totals[group, condition, label])
                for label in sorted(labels)
            }
            by_condition[condition] = {
                "total": rate(sum(row["different"] for row in by_label.values()), region_counts[group]),
                "by_label": by_label,
            }
        by_group[group] = {
            "any_condition": rate(any_different[group], region_counts[group]),
            "by_condition": by_condition,
        }
    return {"overall": rate(sum(any_different.values()), sum(region_counts.values())), "by_group": by_group}


def audit_shared(args):
    inputs = locked_inputs(args.stage0, require_ui=args.require_slurm)
    summary = open_artifact(args.stage0 / "class-summary.jsonl", "class_summary")
    if summary.sha256 != inputs.hashes["class-summary"]:
        raise ValueError("Permission diagnostics require the locked pre-augmentation class groups")
    groups = {row["class_id"]: row["group"] for row in read_records(summary)}
    cfg = load_config(args.config).scientific
    lock = read_index(args.model_lock)
    wanted = {"segment": inputs.sources, "depth": inputs.sources, "embed-train": inputs.train,
              "score": inputs.sources}
    proto, table, data = load_prototypes(args.out, args.run, inputs, cfg["evidence"])
    manifests, stage_jobs = {}, {}
    fingerprints = {}
    for stage, expected in wanted.items():
        rows, fingerprint = read_stage(args.out, stage, inputs, expected, args.run)
        fingerprints[stage] = fingerprint
        deps = [proto.sha256, fingerprints["segment"]] if stage == "score" else []
        stage_jobs[stage] = _model_provenance(args, stage, fingerprint, cfg, lock, deps)
        manifests[stage] = rows
    if (data["prototypes"].shape != (len(inputs.labels), 768)
            or not np.allclose(np.linalg.norm(data["prototypes"], axis=1), 1, atol=1e-7)):
        raise ValueError("Invalid prototype matrix")
    if table["embedding_manifest"] != digest(canonical_bytes(
            [row for _, row in sorted(manifests["embed-train"].items())])):
        raise ValueError("Prototype table does not correspond to the DINOv3 manifest")

    masks_by_tier = Counter()
    flags = Counter()
    caps = Counter()
    effective = Counter()
    permissions = []
    severity = {method: {"I": [], "u": []} for method in ("B2","B3")}
    variants = 0
    raw_configs = {row["raw_config"] for row in stage_jobs["score"].values()}
    for image_id, row in manifests["embed-train"].items():
        _, _, arrays = blob_for(args.out, row)
        vec = arrays["cls"]
        if vec.shape != (768,) or not np.isfinite(vec).all() or np.linalg.norm(vec) <= 0:
            raise ValueError(f"Invalid DINOv3 embedding: {image_id}")
    for image_id in inputs.sources:
        source = inputs.train[image_id]
        shape = (source["height"], source["width"])
        _, segmentation, packed = blob_for(args.out, manifests["segment"][image_id])
        masks, protected = decode_masks(segmentation, packed)
        if masks.shape[1:] != shape or protected.shape != shape:
            raise ValueError("Wrong segmentation dimensions")
        masks_by_tier.update(region["tier"] for region in segmentation["regions"])
        _, _, arrays = blob_for(args.out, manifests["depth"][image_id])
        depth = decode_depth(arrays)
        if depth.shape != shape or not np.isfinite(depth).all():
            raise ValueError("Invalid native depth")
        _, score, _ = blob_for(args.out, manifests["score"][image_id])
        _, raw, values = blob_for(args.out, score["raw_artifact"])
        cosine = values["cosines"]
        validate_raw_regions(raw, values, shape, raw_configs, len(inputs.labels))
        if inputs.ui_layout is not None:
            ui = ui_pixels(inputs.ui_layout, source["width"], source["height"])
            if segmentation.get("ui_layout_hash") != source["ui_layout_hash"] or not protected[ui.locked].all():
                raise ValueError("Published segmentation does not protect the masked UI")
            effective_masks = np.unpackbits(values["masks"], axis=1, count=math.prod(shape))
            for region, mask in zip(raw["regions"], effective_masks, strict=True):
                mask = mask.reshape(shape).astype(bool)
                if np.any(mask & ui.locked) or any(np.any(shifted_mask(mask, item["offset"]) & ui.locked)
                                                   for item in region["controls"]):
                    raise ValueError("Published XAI region or area control overlaps masked UI")
        if (raw["segmentation_sha256"] != manifests["segment"][image_id]["sha256"]
                or score["source_id"] != image_id or raw["source"] != image_id
                or score["class_id"] != source["class_id"]
                or score["confuser_id"] != table["rows"][source["class_id"]]["confuser_id"]):
            raise ValueError("Invalid raw or derived StreetCLIP lineage")
        variants += len(cosine)
        for name in score["flags"]["caution_reasons"]:
            flags[name] += 1
        flags["any_caution"] += score["flags"].get("caution", bool(score["flags"]["caution_reasons"]))
        flags["all_scores_uninformative"] += score["flags"]["all_scores_uninformative"]
        for region in score["regions"]:
            label = region["semantic_label"]
            effective[label] += 1
            permissions.append((groups[source["class_id"]], label, region["permissions"]))
            for method in ("B2","B3"):
                severity[method]["I"].append(region[method]["I"])
                if region[method]["u"] is not None:
                    severity[method]["u"].append(region[method]["u"])
                caps[f"{method}:{region[method]['cap']}"] += 1
                caps[f"{method}:reduces_B1"] += any(
                    condition[method] != condition["B1"] for condition in region["permissions"].values()
                )
    region_total = sum(effective.values())
    source_total = len(inputs.sources)
    counts = {"train": len(inputs.train), "sources": source_total, "masks_by_tier": dict(masks_by_tier),
              "effective_regions": region_total, "effective_by_label": dict(effective),
              "variants": variants, "caution": dict(flags), "caps": dict(caps),
              "caution_rates": {key: flags[key] / source_total if source_total else None for key in
                                ("any_caution", "all_scores_uninformative", "top1_mismatch",
                                 "nonpositive_margin", "weak_confuser")},
              "regional_restriction_rates": {method: caps[f"{method}:reduces_B1"] / region_total
                                             if region_total else None for method in ("B2", "B3")},
              "permission_disagreement_b2_b3": summarize_permission_disagreements(permissions),
              "score_distribution": {method: {key: distribution(value) for key, value in series.items()}
                                     for method, series in severity.items()},
              "confusers": table["rows"], "weak_confusers": sum(row["weak_flag"] for row in table["rows"]),
              "confuser_gap_distribution": distribution([row["gap"] for row in table["rows"]]),
              "stage_jobs": stage_jobs}
    output = args.out / "runs" / args.run
    events = [json.loads(path.read_bytes()) for path in sorted(cost_path(args.out, args.run).glob("*.json"))]
    chosen_jobs = {row["job_id"] for stages in stage_jobs.values() for row in stages.values() if row["job_id"]}
    job_ids = chosen_jobs | {event["job_id"] for event in events if event["job_id"]}
    accounting = ""
    if job_ids:
        accounting = subprocess.run(["sacct", "-nXP", "-j", ",".join(sorted(job_ids)),
                                     "-o", "JobIDRaw,ElapsedRaw,AllocTRES,State"],
                                    check=True, capture_output=True, text=True, timeout=30).stdout
    counts["cost"] = summarize_cost(events, job_ids, accounting)
    if args.require_slurm and any(counts["cost"]["allocations"].get(job, {}).get("state") != "COMPLETED"
                                  for job in chosen_jobs):
        raise ValueError("Cannot publish shared manifest before all worker allocations complete")
    payload = canonical_bytes(counts) + b"\n"
    report_hash = digest(payload)
    report_path = output / "reports" / f"{report_hash}.json"
    atomic_write(report_path, [payload])
    artifact_rows = [{"stage": stage, **row} for stage, rows in sorted(manifests.items())
                     for _, row in sorted(rows.items())]
    artifact_rows.extend([{"stage": "prototypes", **read_records(proto)[0]},
                          {"stage": "report", "path": report_path.relative_to(args.out).as_posix(),
                           "sha256": report_hash}])
    ref = commit_artifact(output / "shared-manifest.jsonl", artifact_rows,
                          ArtifactMeta("shared_manifest", report_hash, digest(canonical_bytes(cfg)),
                                       {**inputs.hashes, "model_lock": digest(args.model_lock.read_bytes())}))
    return {"train": counts["train"], "sources": counts["sources"], "manifest_sha256": ref.sha256,
            "statistics_sha256": report_hash}
