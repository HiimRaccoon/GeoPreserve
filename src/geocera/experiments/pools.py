"""Resolve technical validity and lock the RQ1 and RQ2 augmentation manifests."""

from collections import Counter
import json
from pathlib import Path

from geocera.artifacts import canonical_bytes, commit_artifact, digest, open_artifact, read_records
from geocera.generation.runner import record_path, verified_result
from geocera.records import ArtifactMeta
from geocera.shared import locked_inputs

from .matching import intersect_slots, slot_key

METHODS = ("T", "B1", "B2", "B3")


def unique_outputs(outputs, real_hashes):
    accepted, rejected = {}, {}
    seen = dict(real_hashes)
    for row in sorted(outputs, key=lambda value: (value["class_id"], value["slot_index"])):
        key = slot_key(row)
        pixels = row["output_pixel_hash"]
        if key in accepted or key in rejected:
            raise ValueError("Repeated generation slot")
        if pixels in seen:
            rejected[key] = seen[pixels]
        else:
            accepted[key] = row
            seen[pixels] = row["slot_id"]
    return accepted, rejected


def run(args):
    inputs = locked_inputs(args.stage0, require_ui=True)
    slots = read_records(open_artifact(args.stage0 / "slots.jsonl", "slots"))
    expected = {slot_key(row): row for row in slots}
    scans = sorted(args.generation.glob("routes-*.jsonl"))
    if not scans:
        raise ValueError("Generation route manifests are missing")
    plans = {method: {} for method in METHODS}
    generation_inputs = None
    for path in scans:
        ref = open_artifact(path, "routes")
        if args.generation.name != ref.metadata.run_id:
            raise ValueError("Generation directory and route lineage differ")
        if generation_inputs is None:
            generation_inputs = ref.metadata.input_hashes
        if (generation_inputs != ref.metadata.input_hashes
                or any(generation_inputs.get(key) != sha for key, sha in inputs.hashes.items())):
            raise ValueError("Generation routes use inconsistent locked inputs")
        for row in read_records(ref):
            method, key = row["method"], slot_key(row)
            if (method not in plans or key not in expected or key in plans[method]
                    or any(row.get(k) != v for k, v in expected[key].items())
                    or row["source_hash"] != inputs.train[row["source_id"]]["pixel_hash"]):
                raise ValueError("Unexpected or repeated route slot")
            plans[method][key] = row
    if any(set(plan) != set(expected) for plan in plans.values()):
        raise ValueError("RQ locks require complete route coverage for T and B1–B3")
    for key, b3 in plans["B3"].items():
        t = plans["T"][key]
        if (t["route"] != "exposure_only" or t["gain"] != b3["gain"]
                or t["executed_condition"] is not None
                or t["b3_executed_condition"] != b3["executed_condition"]):
            raise ValueError("T does not match the executed B3 gain")
    real_hashes = {row["pixel_hash"]: f'real:{row["image_id"]}' for row in inputs.train.values()}
    pools, failures = {}, {}
    counts = Counter()
    for method, plan in plans.items():
        parsed = []
        for key, route in plan.items():
            class_id = route["class_id"]
            counts[method, class_id, "requested"] += 1
            result_path = record_path(args.generation, method, route)
            try:
                identity = digest(canonical_bytes([args.generation.name, route]))
                source = inputs.train[route["source_id"]]
                shape = source["height"], source["width"]
                row = verified_result(result_path, identity, shape)
                if (row["phase"] != "main" or row["status"] != "technical_valid"
                        or (row["height"], row["width"]) != shape
                        or any(row.get(k) != v for k, v in route.items())):
                    raise ValueError("Output is not a valid main-generation row")
                parsed.append({**row, "result_path": str(result_path.resolve()),
                               "output_path": str((result_path.parent / "synthetic.png").resolve())})
                counts[method, class_id, "technical_valid"] += 1
            except (OSError, ValueError, KeyError) as exc:
                failures[method, key] = "missing_completion" if not result_path.exists() else str(exc)
                counts[method, class_id, "failed"] += 1
        pools[method], repeats = unique_outputs(parsed, real_hashes)
        for key, duplicate in repeats.items():
            failures[method, key] = f"duplicate:{duplicate}"
            counts[method, key[0], "duplicate"] += 1
        for key, row in pools[method].items():
            counts[method, key[0], "unique"] += 1
            counts[method, key[0], "fallback"] += row["route"] == "exposure_only"
    matched = intersect_slots(pools)
    budget = []
    class_groups = {r["class_id"]: r["group"] for r in read_records(
        open_artifact(args.stage0 / "class-summary.jsonl", "class_summary"))}
    for method in METHODS:
        for class_id, group in sorted(class_groups.items()):
            totals = {key: counts[method, class_id, key] for key in
                      ("requested", "technical_valid", "unique", "failed", "duplicate", "fallback")}
            requested = totals["requested"]
            budget.append({"method": method, "class_id": class_id, "group": group, **totals,
                           "unfilled": requested - totals["unique"],
                           "completion_rate": totals["unique"] / requested if requested else None,
                           "fallback_rate": totals["fallback"] / totals["unique"] if totals["unique"] else None})
    lost = [{"method": method, "class_id": key[0], "source_id": key[1], "slot_index": key[2],
             "reason": reason} for (method, key), reason in sorted(failures.items())]
    group_budget = []
    for method in METHODS:
        for group in ("All", "Tail", "Medium"):
            rows = [row for row in budget if row["method"] == method
                    and (group == "All" or row["group"] == group)]
            totals = {key: sum(row[key] for row in rows) for key in
                      ("requested", "technical_valid", "unique", "failed", "duplicate", "fallback", "unfilled")}
            requested, unique = totals["requested"], totals["unique"]
            group_budget.append({"method": method, "group": group, **totals,
                                 "completion_rate": unique / requested if requested else None,
                                 "fallback_rate": totals["fallback"] / unique if unique else None})
    report = {"budget": budget, "group_budget": group_budget, "missing": lost,
              "full_budget": not lost, "rq2_slots": len(matched),
              "rq2_lost_slots": len(expected) - len(matched),
              "rq2_lost_classes": sorted({key[0] for key in expected} - {key[0] for key in matched})}
    report_id = digest(canonical_bytes(report))
    ref = commit_artifact(args.out / "audit" / f"{report_id}.jsonl", [report],
                          ArtifactMeta("pool_audit", report_id, report_id, generation_inputs))
    summary = {"full_budget": not lost, "rq2_slots": len(matched), "audit_sha256": ref.sha256}
    if args.audit_only:
        return summary
    if not matched or not pools["B3"]:
        raise ValueError(f"RQ intersection or B3 pool empty; audit {ref.sha256}")
    if lost:
        decision = json.loads(args.budget_decision.read_bytes()) if args.budget_decision else {}
        if (decision.get("audit_sha256") != ref.sha256 or decision.get("accept_shortfall") is not True
                or not decision.get("approved_by")):
            raise ValueError(f"Shortfall requires an approved budget decision for audit {ref.sha256}")
        generation_inputs = {**generation_inputs, "budget_decision": digest(canonical_bytes(decision))}
    lineage = {**generation_inputs, "audit": ref.sha256}
    for method, accepted in pools.items():
        commit_artifact(args.out / "technical" / method / "pool.jsonl",
                        sorted(accepted.values(), key=lambda row: (row["class_id"], row["slot_index"])),
                        ArtifactMeta("eligible_augmentation", report_id, report_id, lineage))
    for rq, methods in (("RQ1", ("Real Only", "B3")), ("RQ2", METHODS)):
        chosen = {method: [pools[method][key] for key in sorted(
            pools[method] if rq == "RQ1" else matched, key=lambda value: (value[0], value[2]))]
                  for method in methods if method != "Real Only"}
        real_rows = [{"sample_id": row["image_id"], "sample_type": "real", "class_id": row["class_id"],
                      "path": row["relative_path"], "pixel_hash": row["pixel_hash"]}
                     for row in sorted(inputs.train.values(), key=lambda row: row["image_id"])]
        for method in methods:
            rows = chosen.get(method, [])
            pool_path = args.out / rq / method / "pool.jsonl"
            pool = commit_artifact(pool_path, rows, ArtifactMeta("eligible_augmentation", report_id,
                                                               report_id, lineage))
            synthetic = [{"sample_id": f'augmentation:{r["slot_id"]}', "sample_type": "augmentation",
                          "class_id": r["class_id"], "path": r["output_path"], "source_id": r["source_id"],
                          "slot_id": r["slot_id"], "pixel_hash": r["output_pixel_hash"]} for r in rows]
            commit_artifact(pool_path.with_name("train.jsonl"), [*real_rows, *synthetic],
                            ArtifactMeta("training_manifest", report_id, report_id,
                                         {**lineage, "pool": pool.sha256}))
    return summary
