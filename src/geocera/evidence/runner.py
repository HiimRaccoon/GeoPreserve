"""Stage 2 worker, separating raw similarity cache from calibrated decisions."""

from geocera.artifacts import canonical_bytes, digest
from geocera.config import load_config
from geocera.data.ui_mask import ui_pixels
from geocera.models.shared_runtime import LockedModels
from geocera.models.streetclip import StreetCLIP
from geocera.records import RunContext
from geocera.shared import (
    blob_for, cache_location, cache_record, cost_path, decode_masks, load_prototypes, load_rgb, locked_inputs,
    publish_shard, read_blob, read_stage, reuse_rows, shard_ids, stage_identity, write_blob,
)
from geocera.telemetry import cuda_probe, measure_stage
from geocera.uit.worker import worker_metadata
from .regions import scoring_regions
from .scoring import collect_cosines, derive_evidence

import numpy as np


def reuse_cosines(descriptors, packed, old_meta, old_arrays):
    """Match region masks, then reindex the cached variants in the new order."""
    old = {row["region_id"]: (row, mask)
           for row, mask in zip(old_meta["regions"], old_arrays["masks"], strict=True)}
    matched = {}
    for i, (row, mask) in enumerate(zip(descriptors, packed, strict=True)):
        previous = old.get(row["region_id"])
        if previous is not None and np.array_equal(mask, previous[1]):
            matched[i] = (previous[0], old_arrays["cosines"])
    return matched


def merge_cosines(descriptors, matched, new_descriptors, new_scores, original):
    fresh = iter(new_descriptors)
    values = [original]
    records = []
    for i, region in enumerate(descriptors):
        row, scores = matched[i] if i in matched else (next(fresh), new_scores)
        variant = len(values)
        values.append(scores[row["variant_index"]])
        controls = []
        for control in row["controls"]:
            controls.append({**control, "variant_index": len(values)})
            values.append(scores[control["variant_index"]])
        records.append({**region, "variant_index": variant, "control_seed": row["control_seed"], "controls": controls})
    return np.stack(values), records


def run_score(args):
    config = load_config(args.config)
    scientific = config.scientific
    evidence = scientific["evidence"]
    inputs = locked_inputs(args.stage0, require_ui=True)
    segment_rows, segment_fingerprint = read_stage(args.out, "segment", inputs, inputs.sources, args.run)
    proto, table, _ = load_prototypes(args.out, args.run, inputs, evidence)
    confusers = {row["class_id"]: row for row in table["rows"]}
    if set(confusers) != set(range(len(inputs.labels))):
        raise ValueError("Prototype coverage differs from Stage 0 labels")
    models = LockedModels(config, args.model_index, args.model_lock, ("streetclip",))
    raw_config = stage_identity("raw-score", scientific, models.signatures)
    score_config = stage_identity("score", scientific, models.signatures)
    fingerprint = digest(canonical_bytes([score_config, proto.sha256, segment_fingerprint]))
    ids = shard_ids(inputs.sources, args.shard_index, args.shards)
    shard = f"{args.shard_index:04}-of-{args.shards:04}"
    worker = worker_metadata()
    context = RunContext(f"score-{shard}", "shared", cost_path(args.out, args.run), attempt=worker["attempt"],
                         shard=shard, job_id=worker["job_id"], config_hash=fingerprint,
                         input_hashes={**inputs.hashes, "prototypes": proto.sha256})
    model = None
    reuse = getattr(args, "reuse_from", None)
    old_rows = reuse_rows(args, inputs, "score", reuse) if reuse else {}
    rows = []
    with measure_stage(context, "score", cuda_probe(models.torch, worker["mig_profile"])) as cost:
        for image_id in ids:
            source = inputs.train[image_id]
            label = source["class_id"]
            segment_row = segment_rows[image_id]
            raw_path = cache_location(args.out, "raw-score", raw_config, source["pixel_hash"],
                                      [image_id, segment_row["sha256"], inputs.hashes["labels"]])
            try:
                raw_sha, raw_meta, raw = read_blob(raw_path)
            except (OSError, ValueError):
                with cost.segment("io"):
                    _, segmentation, masks = blob_for(args.out, segment_row)
                    regions, protected = decode_masks(segmentation, masks)
                    ui = ui_pixels(inputs.ui_layout, source["width"], source["height"])
                    if segmentation.get("ui_layout_hash") != source["ui_layout_hash"] or not protected[ui.locked].all():
                        raise ValueError("Segmentation does not reserve the locked UI pixels")
                with cost.segment("compute"):
                    descriptors, effective = scoring_regions(segmentation["regions"], regions, protected, evidence)
                    packed = np.packbits(effective.reshape(len(effective), protected.size), axis=1)
                matched, original = {}, None
                if old_rows:
                    with cost.segment("io"):
                        _, old_score, _ = blob_for(args.out, old_rows[image_id])
                        _, old_meta, old_arrays = blob_for(args.out, old_score["raw_artifact"])
                    if (old_meta["config_hash"] == raw_config and old_meta["source"] == image_id
                            and old_meta["shape"] == list(protected.shape)):
                        matched = reuse_cosines(descriptors, packed, old_meta, old_arrays)
                        original = old_arrays["cosines"][0]
                pending = [i for i in range(len(descriptors)) if i not in matched]
                if pending or original is None:
                    if model is None:
                        with cost.segment("model_load"):
                            model = StreetCLIP(models, scientific, inputs.labels)
                            models.torch.cuda.synchronize()
                    with cost.segment("io"):
                        rgb = load_rgb(args.dataset, source)
                    with cost.segment("compute"):
                        new_scores, new_descriptors = collect_cosines(
                            model, rgb, [descriptors[i] for i in pending], effective[pending], image_id,
                            scientific["root_seed"], evidence, args.batch_size, ui.locked)
                    original = new_scores[0] if original is None else original
                    cost.add_counts(inferred_sources=1, inferred_variants=len(new_scores))
                else:
                    new_scores, new_descriptors = None, []
                cosines, descriptors = merge_cosines(descriptors, matched, new_descriptors, new_scores, original)
                raw_meta = {"regions": descriptors, "shape": list(protected.shape), "source": image_id,
                            "segmentation_sha256": segment_row["sha256"], "config_hash": raw_config}
                raw = {"cosines": cosines, "masks": packed}
                cost.add_counts(reused_regions=len(matched), scored_regions=len(pending))
                with cost.segment("io"):
                    raw_sha = write_blob(raw_path, raw_meta, **raw)
                cost.add_counts(computed=1, variants=len(cosines))
            else:
                cost.add_counts(raw_cache_hits=1)
            score_path = cache_location(args.out, "score", score_config, source["pixel_hash"],
                                        [raw_sha, label, confusers[label], proto.sha256])
            try:
                score_sha, _, _ = read_blob(score_path)
            except (OSError, ValueError):
                score = derive_evidence(raw["cosines"], raw_meta["regions"], label, confusers[label], evidence)
                score["source_id"] = image_id
                score["raw_artifact"] = cache_record(raw_path, args.out, image_id, raw_sha)
                with cost.segment("io"):
                    score_sha = write_blob(score_path, score)
            else:
                cost.add_counts(calibration_cache_hits=1)
            rows.append(cache_record(score_path, args.out, image_id, score_sha))
    return {"images": len(rows), "shard": shard, "manifest": publish_shard(
        args.out, "score", fingerprint, inputs, rows, models.signatures, shard, args.run)}
