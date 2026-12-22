"""Train-only shared artifact commands for Stage 1–2."""

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import struct

import numpy as np
from PIL import Image, ImageOps

from .artifacts import atomic_write, canonical_bytes, commit_artifact, digest, open_artifact, read_records
from .config import load_config
from .data.ui_mask import Layout, masked_relative_path, ui_pixels
from .models.embedding import rank_prototypes
from .records import ArtifactMeta, RunContext
from .telemetry import DeviceProbe, cuda_probe, measure_stage
from .uit.worker import worker_metadata

MODEL_NAMES = {"segment": ("grounding_dino", "sam2"), "depth": ("depth",),
               "embed-train": ("dinov3",), "score": ("streetclip",)}
CACHE_SCHEMA = {"segment": 3, "depth": 1, "embed-train": 1, "score": 2, "raw-score": 2}


@dataclass(frozen=True)
class Inputs:
    train: dict
    sources: list
    labels: list
    hashes: dict
    ui_layout: Layout | None = None


def select_ids(split, slots):
    labels = {}
    seen = set()
    for row in split:
        image_id = row["image_id"]
        if image_id in seen:
            raise ValueError("Duplicate image ID in split")
        seen.add(image_id)
        if row["split"] == "train":
            labels[image_id] = row["class_id"]
    sources = set()
    for row in slots:
        source = row["source_id"]
        if source not in labels or labels[source] != row["class_id"]:
            raise ValueError("Slot source must belong to Train and match its locked label")
        sources.add(source)
    return sorted(labels), sorted(sources)


def stage0_refs(stage0):
    types = {"inventory": "inventory", "labels": "label_map", "split": "split", "slots": "slots",
             "class-summary": "class_summary", "inventory-info": "inventory_info", "split-lock": "split_lock"}
    refs = {name: open_artifact(stage0 / f"{name}.jsonl", kind) for name, kind in types.items()}
    lock, = read_records(refs["split-lock"])
    if "ui_layout" in lock["hashes"]:
        refs["ui-layout"] = open_artifact(stage0 / "ui-layout.jsonl", "ui_layout")
    for name, ref in refs.items():
        if name != "split-lock" and lock["hashes"].get(name.replace("-", "_")) != ref.sha256:
            raise ValueError(f"Stage 0 lock checksum mismatch: {name}")
    return refs, lock


def locked_inputs(stage0, require_ui=False):
    refs, _ = stage0_refs(stage0)
    ui_ref = refs.get("ui-layout")
    if require_ui and ui_ref is None:
        raise ValueError("Phase 4 requires a completed UI-masked dataset lock")
    layout = None
    if ui_ref is not None:
        ui_record, = read_records(ui_ref)
        layout = Layout.from_record(ui_record)
    split, slots = read_records(refs["split"]), read_records(refs["slots"])
    train_ids, sources = select_ids(split, slots)
    allowed = set(train_ids)
    inventory = read_records(refs["inventory"])
    if layout is not None:
        split_ids = {r["image_id"] for r in split}
        if len(inventory) != len(split) or {r["image_id"] for r in inventory} != split_ids:
            raise ValueError("UI-masked inventory must cover every locked split")
        for row in inventory:
            if (row.get("ui_layout_hash") != ui_ref.sha256
                    or row["relative_path"] != masked_relative_path(row["image_id"])):
                raise ValueError("Masked inventory row does not match the locked layout or image ID")
    records = {r["image_id"]: r for r in inventory if r["image_id"] in allowed}
    if set(records) != allowed:
        raise ValueError("Train inventory coverage mismatch")
    for row in split:
        if row["image_id"] in allowed and records[row["image_id"]]["class_id"] != row["class_id"]:
            raise ValueError("Train class labels differ from inventory")
    labels = read_records(refs["labels"])
    hashes = {name: ref.sha256 for name, ref in refs.items()}
    return Inputs(records, sources, labels, hashes, layout)


def stage_identity(stage, config, signatures):
    prep = config["preprocess"]
    if stage == "segment":
        science = config["segmentation"]
    elif stage == "depth":
        science = {"preprocess": {key: prep[key] for key in ("depth_short_edge", "depth_multiple")},
                   "percentiles": config["metrics"]["depth_percentiles"]}
    elif stage == "embed-train":
        science = {key: prep[key] for key in ("dinov3", "imagenet_mean", "imagenet_std")}
    else:
        science = {"preprocess": prep["streetclip"], "evidence": config["evidence"],
                   "root_seed": config["root_seed"]}
        if stage == "raw-score":
            excluded = {"confuser_top", "weak_confuser_gap", "threshold_floor", "light_boundary",
                        "keep_boundary", "control_quantile", "controls_min", "caution_policy"}
            science["evidence"] = {k: v for k, v in science["evidence"].items() if k not in excluded}
    models = {name: signatures[name] for name in MODEL_NAMES["score" if stage == "raw-score" else stage]}
    return digest(canonical_bytes([CACHE_SCHEMA[stage], stage, models, signatures.get("runtime"), science]))


def load_rgb(root, row):
    relative = PurePosixPath(row["relative_path"])
    expected = masked_relative_path(row["image_id"]) if row.get("ui_layout_hash") else row["image_id"]
    if relative.is_absolute() or ".." in relative.parts or str(relative) != expected:
        raise ValueError("Unsafe source image path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Source image escapes dataset")
    data = path.read_bytes()
    if digest(data) != row["file_checksum"]:
        raise ValueError(f"Changed source file: {row['image_id']}")
    with Image.open(BytesIO(data)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    pixels = struct.pack(">QQ", rgb.shape[1], rgb.shape[0]) + rgb.tobytes()
    if digest(pixels) != row["pixel_hash"] or (rgb.shape[1],rgb.shape[0]) != (row["width"],row["height"]):
        raise ValueError(f"Changed source pixels: {row['image_id']}")
    return rgb


def cache_location(output, stage, fingerprint, pixel_hash, dependencies=None):
    item = digest(canonical_bytes([fingerprint, pixel_hash, dependencies]))
    return output / "cache" / stage / item[:2] / (item + ".bin")


def read_blob(path, want=None):
    data = path.read_bytes()
    expected, _, body = data.partition(b"\n")
    checksum = digest(body)
    if checksum.encode("ascii") != expected or (want is not None and checksum != want):
        raise ValueError(f"Invalid shared cache checksum: {path}")
    with np.load(BytesIO(body), allow_pickle=False) as bundle:
        metadata = json.loads(bundle["metadata"].tobytes())
        arrays = {key: bundle[key] for key in bundle.files if key != "metadata"}
    return checksum, metadata, arrays


def write_blob(path, metadata, **arrays):
    output = BytesIO()
    np.savez_compressed(output, metadata=np.frombuffer(canonical_bytes(metadata), dtype=np.uint8), **arrays)
    content = output.getvalue()
    checksum = digest(content)
    atomic_write(path, [checksum.encode("ascii") + b"\n", content])
    return checksum


def cache_record(path, output, image_id, checksum):
    return {"image_id": image_id, "path": path.relative_to(output).as_posix(), "sha256": checksum}


def shard_ids(ids, index, count):
    if count < 1 or not 0 <= index < count:
        raise ValueError("Invalid shard index/count")
    return ids[index::count]


def _cache_probe(path):
    try:
        checksum, _, _ = read_blob(path)
        return checksum
    except (OSError, ValueError):
        return None


def manifest_path(output, stage, shard, run="baseline"):
    return output / "runs" / run / "manifests" / stage / f"{shard}.jsonl"


def cost_path(output, run):
    return output / "runs" / run / "cost"


def publish_shard(output, stage, fingerprint, inputs, records, signatures, shard, run="baseline"):
    run_id = digest(canonical_bytes([inputs.hashes, fingerprint, shard]))
    ref = commit_artifact(manifest_path(output, stage, shard, run), records,
                          ArtifactMeta(stage, run_id, fingerprint, inputs.hashes))
    context = {"stage": stage, "fingerprint": fingerprint, "models": signatures,
               "manifest_sha256": ref.sha256, "worker": worker_metadata()}
    # One lineage record per completed execution, even when reusing a manifest.
    worker = worker_metadata()
    context["worker"].pop("executable")
    atomic_write(output / "runs" / run / "provenance" / stage / f"{shard}-{worker['job_id'] or 'local'}.json",
                 [canonical_bytes(context) + b"\n"])
    return ref.sha256


def run_p07(args):
    stage = args.command
    config = load_config(args.config)
    inputs = locked_inputs(args.stage0, require_ui=True)
    ids = shard_ids(sorted(inputs.train) if stage == "embed-train" else inputs.sources,
                    args.shard_index, args.shards)
    from .models.shared_runtime import LockedModels
    models = LockedModels(config, args.model_index, args.model_lock, MODEL_NAMES[stage])
    scientific = config.scientific
    reuse = getattr(args, "reuse_from", None)
    prior = reuse_rows(args, inputs, "segment", reuse) if reuse else {}
    fingerprint = stage_identity(stage, scientific, models.signatures)
    shard = f"{args.shard_index:04}-of-{args.shards:04}"
    worker = worker_metadata()
    ctx = RunContext(f"{stage}-{shard}", "shared", cost_path(args.out, args.run), attempt=worker["attempt"],
                     shard=shard, job_id=worker["job_id"], config_hash=fingerprint, input_hashes=inputs.hashes)
    rows = {}
    with measure_stage(ctx, stage, cuda_probe(models.torch, worker["mig_profile"])) as cost:
        pending = {}
        for image_id in ids:
            source = inputs.train[image_id]
            region_policy = source["ui_layout_hash"] if stage == "segment" else None
            if prior:
                region_policy = [region_policy, prior[image_id]["sha256"]]
            path = cache_location(args.out, stage, fingerprint, source["pixel_hash"], region_policy)
            checksum = _cache_probe(path)
            if checksum is None:
                pending[image_id] = path
            else:
                rows[image_id] = cache_record(path, args.out, image_id, checksum)
                cost.add_counts(cache_hits=1)
        if pending:
            with cost.segment("model_load"):
                if stage == "segment":
                    from .models.segmentation import Segmenter
                    model = Segmenter(models, scientific["segmentation"])
                elif stage == "depth":
                    from .models.depth import DepthEstimator
                    model = DepthEstimator(models, scientific)
                else:
                    from .models.embedding import DinoEmbedder
                    model = DinoEmbedder(models, scientific)
                models.torch.cuda.synchronize()
            size = args.batch_size if stage == "embed-train" else 1
            keys = list(pending)
            for offset in range(0, len(keys), size):
                batch_ids = keys[offset:offset + size]
                with cost.segment("io"):
                    images = [load_rgb(args.dataset, inputs.train[i]) for i in batch_ids]
                with cost.segment("compute"):
                        if prior:
                            _, metadata, arrays = blob_for(args.out, prior[batch_ids[0]])
                            masks, _ = decode_masks(metadata, arrays)
                            regions, masks, protected, review = model.refresh_markings(
                                images[0], metadata["regions"], masks)
                            outputs = [(regions, masks, protected)]
                        else:
                            review = []
                            outputs = model(images) if stage == "embed-train" else [model(images[0])]
                with cost.segment("io"):
                    for image_id, output in zip(batch_ids, outputs, strict=True):
                        path = pending[image_id]
                        if stage == "embed-train":
                            sha = write_blob(path, {}, cls=output)
                        elif stage == "segment":
                            regions, masks, protected = output
                            source = inputs.train[image_id]
                            ui = ui_pixels(inputs.ui_layout, source["width"], source["height"])
                            protected |= ui.locked
                            meta = {"regions": regions, "shape": list(protected.shape),
                                    "ui_layout_hash": source["ui_layout_hash"]}
                            if prior:
                                meta.update(marking_review=review, prior_segment_sha256=prior[image_id]["sha256"])
                                cost.add_counts(marking_only_sources=1, trimmed_masks=len(review))
                            sha = write_blob(path, meta,
                                             masks=np.packbits(masks.reshape(len(masks), protected.size), axis=1),
                                             protected=np.packbits(protected))
                        else:
                            raw, metadata = output
                            # Reversible horizontal XOR preserves all native float32 values.
                            bits = raw.view(np.uint32)
                            encoded = bits.copy()
                            encoded[:, 1:] ^= bits[:, :-1]
                            sha = write_blob(path, metadata, raw_xor=encoded)
                        rows[image_id] = cache_record(path, args.out, image_id, sha)
                        cost.add_counts(computed=1)
    return {"images": len(rows), "stage": stage, "shard": shard, "manifest": publish_shard(
        args.out, stage, fingerprint, inputs, [rows[i] for i in sorted(rows)], models.signatures, shard, args.run)}


def reuse_rows(args, inputs, stage, run):
    if run == args.run:
        raise ValueError("Cache source and destination must be different runs")
    manifest = open_artifact(args.out / "runs" / run / "shared-manifest.jsonl", "shared_manifest")
    if manifest.metadata.input_hashes != {**inputs.hashes, "model_lock": digest(args.model_lock.read_bytes())}:
        raise ValueError("Invalid locked inputs for cache reuse")
    rows, _ = read_stage(args.out, stage, inputs, inputs.sources, run)
    recorded = [row for row in read_records(manifest) if row["stage"] == stage]
    if len(recorded) != len(rows) or any(
        {k: v for k, v in row.items() if k != "stage"} != rows.get(row["image_id"]) for row in recorded
    ):
        raise ValueError(f"Cache reuse {stage} does not match audited manifest")
    return rows


def read_stage(output, stage, inputs, expected, run="baseline"):
    records = {}
    config_hashes = set()
    for path in sorted(manifest_path(output, stage, "*", run).parent.glob("*.jsonl")):
        ref = open_artifact(path, stage)
        if ref.metadata.input_hashes != inputs.hashes:
            raise ValueError(f"Stale Stage 0 lineage: {stage}")
        config_hashes.add(ref.metadata.config_hash)
        for row in read_records(ref):
            if row["image_id"] in records:
                raise ValueError(f"Repeated stage row: {row['image_id']}")
            records[row["image_id"]] = row
    if set(records) != set(expected) or len(config_hashes) != 1:
        raise ValueError(f"Missing coverage or inconsistent configuration: {stage}")
    return records, config_hashes.pop()


def blob_for(output, row):
    path = (output / row["path"]).resolve()
    if not path.is_relative_to(output.resolve()):
        raise ValueError("Shared artifact path escapes output root")
    return read_blob(path, row["sha256"])


def decode_masks(meta, arrays):
    shape = tuple(meta["shape"])
    size = int(np.prod(shape))
    masks = np.unpackbits(arrays["masks"], axis=1, count=size).reshape(len(meta["regions"]), *shape)
    protected = np.unpackbits(arrays["protected"], count=size).reshape(shape)
    return masks.astype(bool), protected.astype(bool)


def decode_depth(arrays):
    return np.bitwise_xor.accumulate(arrays["raw_xor"], axis=1).view(np.float32)


def prototype_identity(inputs, rows, embedding_config, evidence):
    manifest_hash = digest(canonical_bytes([row for _, row in sorted(rows.items())]))
    identity = digest(canonical_bytes([inputs.hashes, embedding_config, manifest_hash,
                                       evidence["confuser_top"], evidence["weak_confuser_gap"]]))
    return identity, manifest_hash


def load_prototypes(output, run, inputs, evidence):
    ref = open_artifact(output / "runs" / run / "prototypes.jsonl", "prototypes")
    if ref.metadata.input_hashes != inputs.hashes:
        raise ValueError("Prototype lineage differs from locked Stage 0 inputs")
    rows, embedding_config = read_stage(output, "embed-train", inputs, inputs.train, run)
    identity, manifest_hash = prototype_identity(inputs, rows, embedding_config, evidence)
    if ref.metadata.config_hash != identity:
        raise ValueError("Prototype fingerprint differs from locked embeddings or confuser configuration")
    _, table, arrays = blob_for(output, read_records(ref)[0])
    if (table["embedding_manifest"] != manifest_hash or table["embedding_config"] != embedding_config
            or table["stage0"] != inputs.hashes):
        raise ValueError("Prototype payload lineage differs from embedding manifest")
    return ref, table, arrays


def run_prototypes(args):
    config = load_config(args.config)
    inputs = locked_inputs(args.stage0, require_ui=getattr(args, "command", None) == "prototypes")
    rows, embedding_config = read_stage(args.out, "embed-train", inputs, inputs.train, args.run)
    vectors = defaultdict(list)
    evidence = config.scientific["evidence"]
    identity, provenance = prototype_identity(inputs, rows, embedding_config, evidence)
    path = args.out / "prototypes" / f"{identity}.bin"
    ctx = RunContext("prototypes", "shared", cost_path(args.out, args.run), job_id=worker_metadata()["job_id"],
                     config_hash=identity, input_hashes=inputs.hashes)
    with measure_stage(ctx, "prototypes", DeviceProbe("cpu")) as cost:
        for image_id, row in sorted(rows.items()):
            _, _, data = blob_for(args.out, row)
            vec = data["cls"]
            if vec.shape != (768,):
                raise ValueError("DINOv3 CLS matrix has an unexpected dimension")
            vectors[inputs.train[image_id]["class_id"]].append(vec)
        matrix, records = rank_prototypes(vectors, evidence["confuser_top"], evidence["weak_confuser_gap"])
        sha = write_blob(path, {"rows": records, "embedding_config": embedding_config,
                                "embedding_manifest": provenance, "stage0": inputs.hashes}, prototypes=matrix)
        cost.add_counts(images=len(rows), classes=len(records))
    ref = commit_artifact(args.out / "runs" / args.run / "prototypes.jsonl", [{"path": path.relative_to(args.out).as_posix(),
                            "sha256": sha}], ArtifactMeta("prototypes", identity, identity, inputs.hashes))
    return {"images": len(rows), "classes": len(records), "manifest": ref.sha256}


def smoke(package, size, output):
    from .models.shared_runtime import LockedModels

    config = load_config(Path("configs/base.json"))
    cfg = config.scientific
    index = Path(os.environ["GEOCERA_SHARED_INDEX"])
    lock = Path(os.environ["GEOCERA_SHARED_LOCK"])
    width, height = size
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    rgb = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    fixture = os.environ.get(f"GEOCERA_SHARED_FIXTURE_{width}")
    if fixture:
        with Image.open(fixture) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        assert rgb.shape == (height, width, 3)
    worker = worker_metadata()
    if not worker["job_id"]:
        raise RuntimeError("GPU smoke requires Slurm")
    names = ("grounding_dino", "sam2", "depth", "dinov3") if package == "p07" else ("streetclip",)
    models = LockedModels(config, index, lock, names)
    ctx = RunContext(f"{package}-{width}", "smoke", output / "cost", job_id=worker["job_id"])
    with measure_stage(ctx, package, cuda_probe(models.torch, worker["mig_profile"])) as cost:
        if package == "p07":
            from .models.segmentation import Segmenter
            from .models.depth import DepthEstimator, normalize_depth
            from .models.embedding import DinoEmbedder
            segmenter = Segmenter(models, cfg["segmentation"])
            depth = DepthEstimator(models, cfg)
            embedder = DinoEmbedder(models, cfg)
            with cost.segment("compute"):
                regions, masks, protected = segmenter(rgb)
                if not regions:
                    raise RuntimeError("GPU fixture produced no boxes; SAM forward was not exercised")
                raw, info = depth(rgb)
                norm, _, _ = normalize_depth(raw, cfg["metrics"]["depth_percentiles"])
                cls, = embedder([rgb])
            result = {"depth_shape": list(raw.shape), "embedding_shape": list(cls.shape),
                      "masks_shape": list(masks.shape), "protected_pixels": int(protected.sum()),
                      "regions": len(regions), "depth": info,
                      "normalized_range": [float(norm.min()), float(norm.max())]}
        else:
            from .evidence.scoring import smoke_scoring
            with cost.segment("compute"):
                result = smoke_scoring(models, cfg, rgb)
    result.update({"revisions": models.assets.revisions, "job_id": worker["job_id"],
                   "compute_seconds": cost.event.compute_seconds,
                   "peak_reserved_bytes": cost.event.peak_reserved_bytes,
                   "peak_allocated_bytes": cost.event.peak_allocated_bytes})
    atomic_write(output / f"{package}-{width}x{height}.json", [canonical_bytes(result) + b"\n"])
    return result
