import json
import os
import subprocess
import sys

from PIL import Image


def fixture(root, labels, count=124):
    rows = []
    for i in range(count):
        name = f"Country {i:03}"
        rows.append(dict(source_label=name, display_name=name, prompt_country=name))
        path = root / name / "photo.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (i, 60, 70)).save(path)
    labels.write_text(json.dumps(rows))
    return rows


def test_P03_inventory_cli_valid_and_invalid(tmp_path):
    root, labels = tmp_path / "dataset", tmp_path / "labels.json"
    fixture(root, labels)
    out = tmp_path / "out"
    command = [sys.executable, "-m", "geocera.cli", "inventory", "--config", "configs/base.json",
               "--root", str(root), "--labels", str(labels), "--out", str(out)]
    success = subprocess.run(command, capture_output=True,
                             env={**os.environ, "GEOCERA_ATTEMPT": "2"})
    assert success.returncode == 0, success.stderr
    assert json.loads(success.stdout)["images"] == 124
    assert (out / "inventory.jsonl.complete.json").is_file()
    event = json.loads(next((out / "cost").glob("*.json")).read_text())
    assert event["attempt"] == 2
    (root / "Country 000" / "broken.jpg").write_bytes(b"broken")
    broken = out.with_name("broken")
    failed = subprocess.run([*command[:-1], str(broken)], capture_output=True)
    assert failed.returncode != 0
    assert not (broken / "inventory.jsonl.complete.json").exists()
    assert "Country 000/broken.jpg" in (broken / "inventory-errors.jsonl").read_text()


def test_P03_recovers_failed_inventory_with_legacy_label_marker(tmp_path):
    from geocera.artifacts import commit_artifact
    from geocera.data.inventory import normalize_labels
    from geocera.records import ArtifactMeta

    root, labels, out = tmp_path / "source", tmp_path / "labels.json", tmp_path / "output"
    rows = fixture(root, labels)
    label_path = out / "labels.jsonl"
    commit_artifact(label_path, normalize_labels(rows), ArtifactMeta("label_map", "prior-failed-run", "label-map-v1", {}))
    marker = out / "labels.jsonl.complete.json"
    completed_labels = marker.read_bytes()
    first = root / "Country 000/photo.jpg"
    second = root / "Country 001/photo.jpg"
    originals = first.read_bytes(), second.read_bytes()
    first.write_bytes(b"bad")
    second.write_bytes(b"bad")
    command = [sys.executable, "-m", "geocera.cli", "inventory", "--config", "configs/base.json",
               "--root", str(root), "--labels", str(labels), "--out", str(out)]
    assert subprocess.run(command, capture_output=True).returncode == 1
    failed_report = out / "inventory-errors.jsonl"
    assert failed_report.is_file()
    errors = failed_report.read_bytes()
    first.write_bytes(originals[0])
    retry = subprocess.run(command, capture_output=True)
    assert retry.returncode == 1 and b"1 inventory errors" in retry.stderr
    assert failed_report.read_bytes() == errors
    second.write_bytes(originals[1])
    success = subprocess.run(command, capture_output=True)
    assert success.returncode == 0, success.stderr
    inventory_marker = out / "inventory.jsonl.complete.json"
    original = inventory_marker.read_bytes()
    assert marker.read_bytes() == completed_labels
    first.write_bytes(originals[1])
    assert subprocess.run(command, capture_output=True).returncode == 1
    assert inventory_marker.read_bytes() == original
