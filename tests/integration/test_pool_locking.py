from types import SimpleNamespace

import pytest

from geocera.artifacts import commit_artifact, open_artifact, read_records
from geocera.experiments import pools
from geocera.records import ArtifactMeta


def test_pool_locks_use_rq2_intersection_and_rq1_entire_b3(tmp_path, monkeypatch):
    stage0, generation, out = [tmp_path / name for name in ("stage0", "run", "out")]
    slots = [{"slot_id": f"1:{i}", "slot_index": i, "source_id": f"s{i}", "class_id": 1}
             for i in range(2)]
    train = {row["source_id"]: {"image_id": row["source_id"], "pixel_hash": str(i), "class_id": 1,
                               "relative_path": f"s{i}.png", "width": 8, "height": 8}
             for i, row in enumerate(slots)}
    args = SimpleNamespace(stage0=stage0, generation=generation, out=out, audit_only=False, budget_decision=None)
    hashes = {"split-lock": "split"}
    monkeypatch.setattr(pools, "locked_inputs", lambda *a, **kw: SimpleNamespace(train=train, hashes=hashes))
    commit_artifact(stage0 / "slots.jsonl", slots, ArtifactMeta("slots", "x", "x", {}))
    commit_artifact(stage0 / "class-summary.jsonl", [{"class_id": 1, "group": "Tail"}],
                    ArtifactMeta("class_summary", "x", "x", {}))
    routes = [{**slot, "method": method, "gain": .8, "route": "exposure_only" if method == "T" else "diffusion",
               "executed_condition": None if method == "T" else "A",
               "b3_executed_condition": "A", "source_hash": train[slot["source_id"]]["pixel_hash"]}
              for method in pools.METHODS for slot in slots]
    commit_artifact(generation / "routes-0-of-1.jsonl", routes, ArtifactMeta("routes", "run", "x", hashes))
    by_path = {pools.record_path(generation, route["method"], route): route for route in routes}

    def verify(path, identity, shape):
        route = by_path[path]
        if route["method"] == "B1" and route["slot_index"] == 1:
            raise ValueError("fixture failure")
        return {**route, "output_pixel_hash": identity, "phase": "main", "status": "technical_valid",
                "width": shape[1], "height": shape[0]}

    monkeypatch.setattr(pools, "verified_result", verify)
    with pytest.raises(ValueError, match="approved budget decision"):
        pools.run(args)
    args.audit_only = True
    audit = pools.run(args)
    assert audit["rq2_slots"] == 1 and not audit["full_budget"]
    args.audit_only = False
    args.budget_decision = tmp_path / "decision.json"
    args.budget_decision.write_text(
        f'{{"audit_sha256":"{audit["audit_sha256"]}","accept_shortfall":true,"approved_by":"fixture"}}')
    assert pools.run(args) == audit
    for rq, expected in [("RQ1", 2), ("RQ2", 1)]:
        ref = open_artifact(out / rq / "B3" / "pool.jsonl", "eligible_augmentation")
        assert len(read_records(ref)) == expected
        train_ref = open_artifact(out / rq / "B3" / "train.jsonl", "training_manifest")
        assert len(read_records(train_ref)) == 2 + expected
