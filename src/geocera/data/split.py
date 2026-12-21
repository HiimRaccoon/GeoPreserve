"""CPython 3.12 stratified split of individual image IDs."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import sys

from geocera.artifacts import canonical_bytes, commit_artifact, digest, open_artifact, read_records
from geocera.config import STAGE0_RULES, Stage0Rules, load_config
from geocera.records import ArtifactMeta, Record, RunContext
from geocera.telemetry import DeviceProbe, measure_stage
from geocera.uit.worker import worker_metadata
from .inventory import INDEPENDENT_DATASET, Inventory, normalize_labels

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitBundle:
    rows: list[Record]
    summary: list[Record]


def split_counts(total: int) -> tuple[int, int, int]:
    if total <= 0:
        raise ValueError("Every class must have at least one inventoried image")
    if total <= 2:
        return 1, 0, total - 1
    holdout = max(1, (total + 5) // 10)
    return total - 2 * holdout, holdout, holdout


def class_summary(class_id: int, counts: tuple[int, int, int], rules: Stage0Rules = STAGE0_RULES) -> Record:
    train, validation, test = counts
    total = sum(counts)
    group = "Head" if train >= rules.head_min else "Medium" if train >= rules.medium_min else "Tail"
    if total == 1:
        budget, reason = 0, "original_singleton"
    elif group == "Head":
        budget, reason = 0, "head"
    elif group == "Medium":
        budget, reason = rules.head_min - train, "medium_to_100"
    else:
        budget, reason = rules.tail_slots_per_source * train, "eligible_tail"
    return {"class_id": class_id, "N_c": total, "n_train": train, "n_val": validation, "n_test": test,
            "group": group, "eligible": budget > 0, "budget": budget, "eligibility_reason": reason}


def make_split(inventory: Inventory, rules: Stage0Rules = STAGE0_RULES) -> SplitBundle:
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Split requires CPython 3.12")
    if inventory.errors:
        raise ValueError("Cannot split inventory with errors")
    classes = {row["class_id"] for row in inventory.labels}
    if classes != set(range(len(inventory.labels))) or not classes:
        raise ValueError("Invalid class IDs")
    groups = defaultdict(list)
    seen = set()
    for row in inventory.rows:
        identifier, class_id = row["image_id"], row["class_id"]
        if (not isinstance(identifier, str) or not identifier or identifier in seen
                or type(class_id) is not int or class_id not in classes or row["decode_status"] != "ok"):
            raise ValueError(f"Invalid or duplicated inventory image ID: {identifier!r}")
        seen.add(identifier)
        groups[class_id].append(identifier)
    rng = random.Random(rules.seed)
    rows, summaries = [], []
    for class_id in sorted(classes):
        ids = sorted(groups[class_id])
        counts = split_counts(len(ids))
        rng.shuffle(ids)
        start = 0
        for split_name, length in zip(SPLITS, counts, strict=True):
            rows.extend({"image_id": image_id, "class_id": class_id, "split": split_name}
                        for image_id in ids[start:start + length])
            start += length
        summaries.append(class_summary(class_id, counts, rules))
    return SplitBundle(sorted(rows, key=lambda row: row["image_id"]), summaries)


def validate_split(bundle: SplitBundle, rules: Stage0Rules = STAGE0_RULES) -> None:
    counts = defaultdict(lambda: [0, 0, 0])
    seen = set()
    for row in bundle.rows:
        image_id, split_name, class_id = row["image_id"], row["split"], row["class_id"]
        if image_id in seen or split_name not in SPLITS or type(class_id) is not int:
            raise ValueError(f"Invalid or duplicated split image ID: {image_id!r}")
        seen.add(image_id)
        counts[class_id][SPLITS.index(split_name)] += 1
    if not counts or sorted(counts) != list(range(len(counts))):
        raise ValueError("Split class IDs are not complete")
    expected = [class_summary(class_id, tuple(count), rules) for class_id, count in sorted(counts.items())]
    if (expected != bundle.summary
            or any(tuple(count) != split_counts(sum(count)) for count in counts.values())):
        raise ValueError("Split counts do not match the locked class summary or allocation rule")


def run_split(inventory_dir: Path, output: Path, rules: Stage0Rules = STAGE0_RULES) -> dict:
    label_ref = open_artifact(inventory_dir / "labels.jsonl", "label_map")
    inventory_ref = open_artifact(inventory_dir / "inventory.jsonl", "inventory")
    info = open_artifact(inventory_dir / "inventory-info.jsonl", "inventory_info")
    if (inventory_ref.metadata.input_hashes.get("label_map") != label_ref.sha256
            or info.metadata.input_hashes.get("inventory") != inventory_ref.sha256
            or read_records(info)[0]["dataset_independence"] != INDEPENDENT_DATASET):
        raise ValueError("Inventory lineage mismatch")
    hashes = {"inventory": inventory_ref.sha256, "labels": label_ref.sha256,
              "inventory_info": info.sha256}
    split_config = {"seed": rules.seed, "rng": "CPython 3.12 random.Random", "split_rule": "independent-v1"}
    config_hash = digest(canonical_bytes(split_config))
    run_id = digest(canonical_bytes([hashes, config_hash]))
    worker = worker_metadata()
    context = RunContext(run_id, "stage0", output / "cost", job_id=worker["job_id"], attempt=worker["attempt"],
                         config_hash=config_hash, input_hashes=hashes)
    with measure_stage(context, "split", DeviceProbe("cpu")) as cost:
        labels = normalize_labels(read_records(label_ref), rules.class_count)
        bundle = make_split(Inventory(read_records(inventory_ref), labels, []), rules)
        validate_split(bundle, rules)
        split = commit_artifact(output / "split.jsonl", bundle.rows,
                                ArtifactMeta("split", run_id, config_hash, hashes))
        summary = commit_artifact(output / "class-summary.jsonl", bundle.summary,
                                  ArtifactMeta("class_summary", run_id, config_hash, {"split": split.sha256}))
        cost.add_counts(images=len(bundle.rows), classes=len(bundle.summary))
    return {"split_hash": split.sha256, "class_summary_hash": summary.sha256,
            "totals": {name: sum(row[field] for row in bundle.summary) for name, field in
                       zip(SPLITS, ("n_train", "n_val", "n_test"), strict=True)}}


def command(args):
    return run_split(args.inventory_dir, args.out, load_config(args.config).stage0)
