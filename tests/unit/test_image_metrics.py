from types import SimpleNamespace

import numpy as np

from geocera.artifacts import commit_artifact, file_checksum
from geocera.records import ArtifactMeta

from geocera.metrics.aggregate import aggregate
from geocera.metrics.image import depth_consistency
from geocera.metrics.pairs import pairs


def test_unordered_pairs_and_intra_source_mean():
    rows = [{"class_id": 1, "source_id": "s", "slot_index": i} for i in range(3)]
    assert [(a["slot_index"], b["slot_index"]) for a, b in pairs(rows[::-1], "source_id")] == [
        (0, 1), (0, 2), (1, 2)]
    samples = [{"scope": "all", "method": "B3", "group": "Tail", "metric": "intra_source_lpips",
                "class_id": 1, "source_id": source, "value": value}
               for source, value in [("s1", 0), ("s1", 0), ("s2", 1), ("s3", None)]]
    result, = aggregate(samples, {})
    assert result["value"] == .5 and result["valid_sources"] == 2


def test_depth_reports_na_and_scale_invariance():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    valid = np.ones(a.shape, dtype=bool)
    assert depth_consistency(a, a * 2, valid, [2, 98]) == (1.0, None)
    assert depth_consistency(a, a * 0, valid, [2, 98]) == (None, "degenerate_depth")
    assert depth_consistency(a, a, ~valid, [2, 98]) == (None, "empty_valid_depth")


def test_empty_metric_shard_and_aggregation_leave_pool_bytes_intact(tmp_path, monkeypatch):
    from geocera.metrics import image

    kwargs = {"shared_manifest": "shared", "split-lock": "split", "model_lock": "model"}
    data = SimpleNamespace(manifest=SimpleNamespace(sha256="shared"), model_hash="model",
                           inputs=SimpleNamespace(hashes={"split-lock": "split"}),
                           config=SimpleNamespace(scientific={"metrics": {}, "preprocess": {}}))
    monkeypatch.setattr(image, "LockedSources", lambda args: data)
    pool_dir = tmp_path / "pools"
    pool = pool_dir / "RQ1" / "B3" / "pool.jsonl"
    commit_artifact(pool, [], ArtifactMeta("eligible_augmentation", "fixture", "fixture", kwargs))
    checksums = {path: file_checksum(path) for path in pool.parent.glob("*") if path.is_file()}
    args = SimpleNamespace(pool_dir=pool_dir, rq="RQ1", command="image-metrics", shards=1,
                           shard_index=0, aggregate=False, out=tmp_path / "metrics")
    assert image.run(args)["observations"] == 0
    args.aggregate = True
    assert image.run(args)["rows"] == 24
    assert {path: file_checksum(path) for path in checksums} == checksums
