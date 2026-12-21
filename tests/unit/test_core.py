import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from geocera.artifacts import canonical_bytes, commit_artifact, verify_artifact
from geocera.config import load_config
from geocera.randomness import child_seed
from geocera.records import ArtifactMeta


def test_canonical_utf8_rejects_nonfinite():
    assert canonical_bytes({"z": 1, "a": "Việt"}) == b'{"a":"Vi\xe1\xbb\x87t","z":1}'
    with pytest.raises(ValueError):
        canonical_bytes({"x": float("nan")})


def test_seed_from_independent_sha256_vector():
    digest = hashlib.sha256('[42,"slot-noise",7,2]'.encode()).digest()
    assert child_seed(42, "slot-noise", [7, 2]) == int.from_bytes(digest[:8], "big") % 2**63


def test_artifact_checks_payload_marker_and_metadata(tmp_path):
    path = tmp_path / "records.jsonl"
    meta = ArtifactMeta("fixture", "run", "config", {"source": "digest"})
    path.write_bytes(b"leftover")
    provisional = replace(commit_artifact(tmp_path / "other.jsonl", [], meta), path=path)
    with pytest.raises(ValueError):
        verify_artifact(provisional)
    rows = [{"id": 0, "name": "Việt"}, {"id": 1, "name": "Peru"}]
    ref = commit_artifact(path, rows, meta)
    assert path.read_bytes() == b'{"id":0,"name":"Vi\xe1\xbb\x87t"}\n{"id":1,"name":"Peru"}\n'
    verify_artifact(ref)
    with pytest.raises(ValueError):
        commit_artifact(path, [], meta)
    with pytest.raises(ValueError):
        verify_artifact(replace(ref, metadata=replace(meta, schema_version=2)))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify_artifact(ref)


def test_science_fingerprint_ignores_deployment(tmp_path):
    config = load_config(Path("configs/base.json"))
    first = tmp_path / "first.json"
    first.write_bytes(canonical_bytes({"schema_version": 1, "scientific": config.scientific,
                                      "deployment": {"log_dir": "elsewhere"}}))
    assert load_config(first).fingerprint == config.fingerprint
    first.write_text('{"schema_version":2,"scientific":{}}')
    with pytest.raises(ValueError):
        load_config(first)


@pytest.mark.parametrize(("group", "key", "value"), [
    (None, "root_seed", 43), (None, "class_count", 123),
    ("split", "seed", 43), ("split", "head_min", 99),
    ("split", "medium_min", 21), ("split", "tail_slots_per_source", 3),
    ("split", "seed", 42.0), ("split", "medium_target", 101),
])
def test_stage0_config_rejects_changes_to_locked_rules(tmp_path, group, key, value):
    import json
    config = json.loads(Path("configs/base.json").read_bytes())
    section = config["scientific"]
    if group:
        section = section[group]
    section[key] = value
    path = tmp_path / "config.json"
    path.write_bytes(canonical_bytes(config))
    with pytest.raises(ValueError, match=key):
        load_config(path)
