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
