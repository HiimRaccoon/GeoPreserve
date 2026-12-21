import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from geocera.config import load_config
from geocera.models.registry import load_models, warm_cache, warm_torch_cache

REVISION = "a" * 40
MODEL = "IDEA-Research/grounding-dino-base"
NAME = "grounding_dino"
GOOD = b"locked payload"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    lock = tmp_path / "models.lock.json"
    row = {"model_id": MODEL, "revision": REVISION,
           "files": {"model.safetensors": hashlib.sha256(GOOD).hexdigest()}}
    lock.write_text(json.dumps({NAME: row}))
    snapshot = tmp_path / "new-worker-snapshot"
    snapshot.mkdir()
    calls = []

    def download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if not (snapshot / "model.safetensors").exists():
            raise OSError("cache miss")
        return snapshot

    def reject_latest():
        pytest.fail("Recovery must use the model lock without resolving the latest revision")

    hub = SimpleNamespace(snapshot_download=download, HfApi=reject_latest)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return load_config(Path("configs/base.json")), lock, snapshot, calls, hub


@pytest.mark.parametrize("stale_index", [False, True, "invalid JSON"])
def test_recovers_against_immutable_revision_and_checksum(tmp_path, setup, stale_index):
    config, lock, snapshot, calls, hub = setup
    index = tmp_path / "cache-index.json"
    if stale_index == "invalid JSON":
        index.write_text("{")
    elif stale_index:
        index.write_text(json.dumps({NAME: {"status": "ready", "model_id": MODEL, "revision": "b"*40,
                                            "path": str(tmp_path / "missing"), "files": {"junk": "wrong"}}}))
    weights = snapshot / "model.safetensors"
    weights.write_bytes(b"corrupt")

    def download(*args, **kwargs):
        path = original(*args, **kwargs)
        if kwargs.get("force_download"):
            weights.write_bytes(GOOD)
        return path
    original = hub.snapshot_download
    hub.snapshot_download = download
    prior_lock = lock.read_bytes()
    report = warm_cache(config, index, [NAME], model_lock=lock)
    assert report[NAME]["status"] == "ready"
    assert load_models(config, [NAME], index, model_lock=lock).revisions[NAME] == REVISION
    assert len(calls) == 2
    assert all(repo == MODEL and options["revision"] == REVISION for repo, options in calls)
    assert calls[-1][1]["allow_patterns"] == ["model.safetensors"]
    assert lock.read_bytes() == prior_lock


def test_rejects_wrong_bytes_after_recovery_and_preserves_pin(tmp_path, setup):
    config, lock, snapshot, calls, _ = setup
    (snapshot / "model.safetensors").write_bytes(b"wrong")
    index = tmp_path / "cache-index.json"
    for _ in range(2):
        report = warm_cache(config, index, [NAME], model_lock=lock)
        assert report[NAME]["status"] == "blocked"
        assert report[NAME]["revision"] == REVISION
        assert report[NAME]["files"] == json.loads(lock.read_text())[NAME]["files"]
    assert all(options["revision"] == REVISION for _, options in calls)


def test_missing_index_and_lock_requires_explicit_bootstrap(tmp_path, setup):
    config, _, _, calls, _ = setup
    with pytest.raises(ValueError, match="lock"):
        warm_cache(config, tmp_path / "new.json", [NAME])
    assert calls == []


def test_repair_fetches_only_the_files_that_failed_verification(tmp_path, setup):
    config, lock, snapshot, calls, hub = setup
    row = json.loads(lock.read_text())[NAME]
    row["files"]["config.json"] = row["files"]["model.safetensors"]
    lock.write_text(json.dumps({NAME: row}))
    (snapshot / "model.safetensors").write_bytes(GOOD)
    (snapshot / "config.json").write_bytes(b"corrupt")
    original = hub.snapshot_download

    def download(*args, **kwargs):
        path = original(*args, **kwargs)
        if kwargs.get("force_download"):
            (snapshot / "config.json").write_bytes(GOOD)
        return path

    hub.snapshot_download = download
    index = tmp_path / "index.json"
    assert warm_cache(config, index, [NAME], model_lock=lock)[NAME]["status"] == "ready"
    assert calls[-1][1]["allow_patterns"] == ["config.json"]


def test_load_checks_authoritative_lock_even_if_the_index_hashes_match(tmp_path, setup):
    config, lock, snapshot, _, _ = setup
    (snapshot / "model.safetensors").write_bytes(b"substitute")
    index = tmp_path / "index.json"
    row = json.loads(lock.read_text())[NAME]
    row["files"]["model.safetensors"] = hashlib.sha256(b"substitute").hexdigest()
    index.write_text(json.dumps({NAME: {**row, "status": "ready", "path": str(snapshot)}}))
    with pytest.raises(ValueError, match="pinned model"):
        load_models(config, [NAME], index, model_lock=lock)


def test_torch_recovery_requires_the_full_locked_digest(tmp_path, monkeypatch):
    import importlib.resources

    checksum = hashlib.sha256(GOOD).hexdigest()
    torch_home = tmp_path / "torch"
    directory = torch_home / "checkpoints"
    directory.mkdir(parents=True)
    weights = directory / f"b0-{checksum[:8]}.pth"
    weights.write_bytes(b"corrupt")
    backup = directory / f"alex-{checksum[:8]}.pth"
    backup.write_bytes(GOOD)
    calibration = tmp_path / "weights/v0.1/alex.pth"
    calibration.parent.mkdir(parents=True)
    calibration.write_bytes(GOOD)
    monkeypatch.setattr(importlib.resources, "files", lambda name: tmp_path)
    lock = tmp_path / "model.lock.json"
    lock.write_text(json.dumps({"torchvision": dict.fromkeys(
        ("classifier", "lpips_backbone", "lpips_calibration"), checksum
    )}))
    index = tmp_path / "torch-index.json"
    data = b"wrong response"

    def download(url, path, **kwargs):
        Path(path).write_bytes(data)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        hub=SimpleNamespace(get_dir=lambda: str(torch_home), download_url_to_file=download)))
    monkeypatch.setitem(sys.modules, "torchvision.models", SimpleNamespace(
        EfficientNet_B0_Weights=SimpleNamespace(IMAGENET1K_V1=SimpleNamespace(url=f"https://weights/{weights.name}")),
        AlexNet_Weights=SimpleNamespace(IMAGENET1K_V1=SimpleNamespace(url=f"https://weights/{backup.name}")),
    ))
    with pytest.raises(ValueError, match="digest"):
        warm_torch_cache(index, model_lock=lock)
    assert weights.read_bytes() == b"corrupt"
    assert not index.exists()
    data = GOOD
    assert warm_torch_cache(index, model_lock=lock)["classifier"] == checksum
    assert weights.read_bytes() == GOOD
