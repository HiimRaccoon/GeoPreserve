"""Route requests and shared source/noise identities for augmentation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

from geocera.artifacts import canonical_bytes, commit_artifact, digest, open_artifact, read_records
from geocera.config import Config, load_config
from geocera.randomness import child_seed
from geocera.records import ArtifactMeta, Record, RunContext
from geocera.telemetry import DeviceProbe, measure_stage
from geocera.uit.worker import worker_metadata
from .inventory import INDEPENDENT_DATASET
from .split import SplitBundle, validate_split

CONDITIONS = "ABCD"
SOURCE_STREAM = "slot-source"
CONDITION_STREAM = "slot-condition"
NOISE_STREAM = "slot-noise"


@dataclass(frozen=True)
class SlotPlan:
    rows: list[Record]


def build_slots(split: SplitBundle, config: Config) -> SlotPlan:
    rules = config.stage0
    validate_split(split, rules)
    root = rules.root_seed
    sources = defaultdict(list)
    for row in split.rows:
        if row["split"] == "train":
            sources[row["class_id"]].append(row["image_id"])
    rows = []
    for item in split.summary:
        class_id, budget = item["class_id"], item["budget"]
        if budget == 0:
            continue
        ids = sorted(sources[class_id])
        full_cycles, remainder = divmod(budget, len(ids))
        condition_counts = Counter()
        permutations = {image: random.Random(child_seed(root, CONDITION_STREAM, [class_id, image]))
                        for image in ids}
        remaining = {}
        orders = {}
        for cycle in range(full_cycles + bool(remainder)):
            order = ids.copy()
            random.Random(child_seed(root, SOURCE_STREAM, [class_id, cycle])).shuffle(order)
            if cycle == full_cycles:
                order = order[:remainder]
            for index, source_id in enumerate(order, start=cycle * len(ids)):
                if not remaining.get(source_id):
                    shuffled = list(CONDITIONS)
                    permutations[source_id].shuffle(shuffled)
                    orders[source_id] = shuffled
                    remaining[source_id] = shuffled.copy()
                code = min(remaining[source_id], key=condition_counts.__getitem__)
                remaining[source_id].remove(code)
                condition_counts[code] += 1
                rows.append({"class_id": class_id, "slot_index": index, "slot_id": f"{class_id}:{index}",
                             "source_id": source_id, "source_cycle": cycle, "requested_condition": code,
                             "condition_order": orders[source_id],
                             "noise_seed": child_seed(root, NOISE_STREAM, [class_id, index])})
    return SlotPlan(rows)


def lock_split(split_dir: Path, output: Path, config: Config) -> dict:
    split = open_artifact(split_dir / "split.jsonl", "split")
    summary = open_artifact(split_dir / "class-summary.jsonl", "class_summary")
    if summary.metadata.input_hashes.get("split") != split.sha256:
        raise ValueError("Class summary was calculated for a different split")
    bundle = SplitBundle(read_records(split), read_records(summary))
    rules = config.stage0
    if len(bundle.summary) != rules.class_count:
        raise ValueError("Wrong number of classes in split")
    inputs = {**split.metadata.input_hashes, "split": split.sha256, "class_summary": summary.sha256}
    scientific = {"root_seed": rules.root_seed, "conditions": list(CONDITIONS),
                  "streams": [SOURCE_STREAM, CONDITION_STREAM, NOISE_STREAM]}
    config_hash = digest(canonical_bytes(scientific))
    run_id = digest(canonical_bytes([inputs, config_hash]))
    worker = worker_metadata()
    context = RunContext(run_id, "stage0", output / "cost", job_id=worker["job_id"], attempt=worker["attempt"],
                         config_hash=config_hash, input_hashes=inputs)
    with measure_stage(context, "slots", DeviceProbe("cpu")) as cost:
        plan = build_slots(bundle, config)
        slots = commit_artifact(output / "slots.jsonl", plan.rows,
                                ArtifactMeta("slots", run_id, config_hash, inputs))
        lock = commit_artifact(output / "split-lock.jsonl", [{
            "dataset_independence": INDEPENDENT_DATASET,
            "hashes": {**inputs, "slots": slots.sha256},
            "split_config_hash": split.metadata.config_hash,
            "split_rng": {"seed": rules.seed, "implementation": "CPython 3.12 random.Random"},
            "slot_config": scientific,
        }], ArtifactMeta("split_lock", run_id, config_hash, {**inputs, "slots": slots.sha256}))
        cost.add_counts(slots=len(plan.rows))
    return {"slots": len(plan.rows), "eligible_classes": sum(row["eligible"] for row in bundle.summary),
            "slot_hash": slots.sha256, "split_lock_hash": lock.sha256}


def command(args):
    return lock_split(args.split_dir, args.out, load_config(args.config))
