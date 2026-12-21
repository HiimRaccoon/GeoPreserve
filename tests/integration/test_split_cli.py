import json
from pathlib import Path
import subprocess
import sys

from test_inventory_cli import fixture


def command(*args):
    return subprocess.run([sys.executable, "-m", "geocera.cli", *map(str, args)],
                          text=True, encoding="utf-8", capture_output=True)


def test_P04_split_slots_cli_lock_and_reject_tampered_artifact(tmp_path):
    root, labels, out = tmp_path / "data", tmp_path / "labels.json", tmp_path / "output"
    fixture(root, labels)
    common = ["--config", "configs/base.json"]
    result = command("inventory", *common, "--root", root, "--labels", labels, "--out", out)
    assert result.returncode == 0, result.stderr
    result = command("split", *common, "--inventory-dir", out, "--out", out)
    assert result.returncode == 0, result.stderr
    result = command("slots", *common, "--split-dir", out, "--out", out)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["slots"] == 0
    assert (out / "split-lock.jsonl.complete.json").is_file()
    (out / "split.jsonl").write_text("{}\n")
    result = command("slots", *common, "--split-dir", out, "--out", out)
    assert result.returncode != 0
