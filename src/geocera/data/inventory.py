"""Inventory of independently labeled source images."""

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
import warnings

from PIL import Image, ImageOps, __version__ as pillow_version

from geocera.artifacts import (
    canonical_bytes, commit_artifact, digest, marker_path, open_artifact, read_records, writer_lock,
)
from geocera.records import ArtifactMeta, Record, RunContext
from geocera.telemetry import DeviceProbe, measure_stage

INDEPENDENT_DATASET = {"confirmed": True, "confirmed_on": "2026-12-21"}
PIXEL_HASH_ENCODING = "sha256: width,height uint64 big-endian + EXIF-normalized RGB uint8 row-major"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class LabelSource:
    rows: Sequence[Record]
    assignments: Sequence[tuple[str, str]] | None = None


@dataclass(frozen=True)
class Inventory:
    rows: list[Record]
    labels: list[Record]
    errors: list[Record]
    cache_hits: int = 0


def normalize_labels(rows: Sequence[Record], expected: int | None = None) -> list[Record]:
    if not rows or (expected is not None and len(rows) != expected):
        raise ValueError(f"Unexpected label count: {len(rows)} (expected {expected})")
    labels = ("source_label", "display_name", "prompt_country")
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip() for key in labels):
            raise ValueError("Label map requires source_label, display_name and prompt_country")
    if len({row["source_label"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source label")
    explicit = ["class_id" in row for row in rows]
    if any(explicit):
        if not all(explicit) or any(type(row["class_id"]) is not int for row in rows):
            raise ValueError("Label IDs must be integers for all labels")
        ordered = sorted(rows, key=lambda row: row["class_id"])
        if [row["class_id"] for row in ordered] != list(range(len(rows))):
            raise ValueError("Label IDs must be consecutive from zero")
    else:
        ordered = sorted(rows, key=lambda row: row["source_label"].encode("utf-8"))
    return [{"class_id": index, **{key: row[key] for key in labels}} for index, row in enumerate(ordered)]


def _validate_path(root: Path, relative: str) -> Path:
    posix = PurePosixPath(relative)
    if (posix.is_absolute() or ".." in posix.parts or str(posix) != relative
            or "\\" in relative or ":" in relative):
        raise ValueError("invalid_relative_path")
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink() or current.is_junction():
            raise ValueError("symlink_or_junction")
    if not current.is_file():
        raise ValueError("missing_or_nonregular_file")
    return current


def _class_directory_files(root: Path):
    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, subdirs, filenames in root.walk(follow_symlinks=False, on_error=raise_walk_error):
        # Python's walk reports a directory symlink as a file. Junctions also
        # need pruning on Windows before walking descendants.
        for subdir in subdirs[:]:
            path = directory / subdir
            if path.is_junction():
                subdirs.remove(subdir)
                yield path.relative_to(root).as_posix(), None
        for name in filenames:
            path = directory / name
            if path.suffix.lower() in IMAGE_SUFFIXES or path.is_symlink():
                relative = path.relative_to(root)
                yield relative.as_posix(), relative.parts[0] if len(relative.parts) > 1 else None


def scan_inventory(root: Path, labels: LabelSource, cached: Sequence[Record] = ()) -> Inventory:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Dataset root must be a directory")
    label_map = normalize_labels(labels.rows)
    ids = {row["source_label"]: row["class_id"] for row in label_map}
    assignments = labels.assignments if labels.assignments is not None else _class_directory_files(root)
    cached_rows = {row["image_id"]: row for row in cached if row.get("decode_status") == "ok"}
    seen = set()
    rows, errors = [], []
    hits = 0
    for relative, name in sorted(assignments, key=lambda item: item[0]):
        record = {"image_id": relative, "relative_path": relative, "class_id": ids.get(name)}
        try:
            if relative in seen:
                raise ValueError("duplicate_image_id")
            seen.add(relative)
            path = _validate_path(root, relative)
            if name not in ids:
                raise ValueError("unknown_label")
            # Decode exactly the bytes that are covered by the file checksum.
            from io import BytesIO
            raw = path.read_bytes()
            checksum = digest(raw)
            prior = cached_rows.get(relative)
            if prior and prior["file_checksum"] == checksum:
                width, height, pixel_hash = (prior[key] for key in ("width", "height", "pixel_hash"))
                hits += 1
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(raw)) as image:
                        rgb = ImageOps.exif_transpose(image).convert("RGB")
                        width, height = rgb.size
                        hasher = hashlib.sha256(struct.pack(">QQ", width, height))
                        hasher.update(rgb.tobytes())
                        pixel_hash = hasher.hexdigest()
            rows.append({**record, "width": width, "height": height, "pixel_hash": pixel_hash,
                         "file_checksum": checksum, "decode_status": "ok"})
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            errors.append({**record, "decode_status": "error", "reason": reason})
    return Inventory(rows, label_map, errors, hits)


def inventory_config_hash() -> str:
    return digest(canonical_bytes([PIXEL_HASH_ENCODING, pillow_version]))


def run_inventory(root: Path, sources: LabelSource, output: Path, class_count: int,
                  cache: Path | None = None, job_id: str | None = None, attempt: int = 1) -> dict:
    label_map = normalize_labels(sources.rows, class_count)
    config_hash = inventory_config_hash()
    reused = []
    if cache is not None:
        ref = open_artifact(cache, "inventory")
        if ref.metadata.config_hash == config_hash:
            reused = read_records(ref)
    context = RunContext("inventory", "stage0", output / "cost", job_id=job_id,
                         attempt=attempt, config_hash=config_hash)
    with measure_stage(context, "inventory", DeviceProbe("cpu")) as cost:
        report = scan_inventory(root, LabelSource(label_map, sources.assignments), reused)
        cost.add_counts(images=len(report.rows), errors=len(report.errors), cached=report.cache_hits)
        if not report.errors and {r["class_id"] for r in report.rows} != set(range(class_count)):
            raise ValueError("At least one label has no valid source images")
        run_id = digest(canonical_bytes([label_map, report.rows, report.errors]))
        label_path = output / "labels.jsonl"
        label_hash = digest(b"".join(canonical_bytes(row) + b"\n" for row in label_map))
        if marker_path(label_path).exists():
            label_ref = open_artifact(label_path, "label_map")
            if label_ref.sha256 != label_hash or label_ref.metadata.config_hash != "label-map-v1":
                raise ValueError(f"Artifact fingerprint mismatch: {label_path}")
        else:
            label_ref = commit_artifact(label_path, label_map,
                                        ArtifactMeta("label_map", label_hash, "label-map-v1", {}))
        meta = ArtifactMeta("inventory", run_id, config_hash, {"label_map": label_ref.sha256})
        if report.errors:
            path = output / "inventory-errors.jsonl"
            error_meta = ArtifactMeta("inventory_errors", run_id, config_hash, meta.input_hashes)
            with writer_lock(output / "inventory-diagnostics"):
                if marker_path(path).exists() and open_artifact(path, "inventory_errors").metadata != error_meta:
                    path = output / "inventory-errors" / f"{run_id}.jsonl"
                commit_artifact(path, report.errors, error_meta)
            raise ValueError(f"{len(report.errors)} inventory errors in {path}")
        inventory_ref = commit_artifact(output / "inventory.jsonl", report.rows, meta)
        commit_artifact(output / "inventory-info.jsonl", [{
            "dataset_independence": INDEPENDENT_DATASET, "pixel_hash_encoding": PIXEL_HASH_ENCODING,
            "pillow": pillow_version,
        }], ArtifactMeta("inventory_info", run_id, config_hash, {"inventory": inventory_ref.sha256}))
    return {"images": len(report.rows), "classes": len(label_map), "inventory_hash": inventory_ref.sha256,
            "label_map_hash": label_ref.sha256, "cache_hits": report.cache_hits}


def command(args):
    from geocera.config import load_config
    from geocera.uit.worker import worker_metadata
    raw = json.loads(args.labels.read_bytes())
    assignments = None
    if isinstance(raw, dict):
        assignments = [(row["relative_path"], row["source_label"]) for row in raw["assignments"]]
        raw = raw["labels"]
    worker = worker_metadata()
    return run_inventory(args.root, LabelSource(raw, assignments), args.out,
                         load_config(args.config).stage0.class_count, args.cache,
                         worker["job_id"], worker["attempt"])
