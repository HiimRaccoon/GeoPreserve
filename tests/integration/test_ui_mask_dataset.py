import json
from pathlib import Path

from PIL import Image
import pytest

from geocera.artifacts import open_artifact, read_records
from geocera.config import load_config
from geocera.data.inventory import LabelSource, run_inventory
from geocera.data.mask_dataset import prepare_dataset, preview_dataset
from geocera.data.split import run_split
from geocera.data.slots import lock_split
from geocera.data.ui_mask import Layout
from geocera.shared import load_rgb, locked_inputs

from test_inventory_cli import fixture


def test_preview_is_separate_and_rebind_preserves_split_and_slots(tmp_path):
    raw, labels_file, stage0 = (tmp_path / name for name in ("raw","labels.json","stage0"))
    labels = fixture(raw, labels_file)
    second = raw / "Country 000" / "second.jpg"
    Image.new("RGB", (8,8), (5,15,25)).save(second)
    config = load_config(Path("configs/base.json"))
    run_inventory(raw, LabelSource(labels), stage0, 124)
    run_split(stage0, stage0, config.stage0)
    lock_split(stage0, stage0, config)
    layout = Layout({"8x8":{"shapes":[{"name":"compass","kind":"disk","x":2,"y":5,"radius":1.5}],
                            "existing_right":[[6,0,8,2]]}}, (128,128,128))
    preview = tmp_path / "preview"
    dest = tmp_path / "Geo"
    output = tmp_path / "masked-stage0"
    stats = preview_dataset(raw, stage0, preview, layout, ["Country 000/photo.jpg"])
    assert stats["images"] == 1
    assert len(list(preview.glob("*.png"))) == 2
    assert not dest.exists()
    processed = []
    prepared = prepare_dataset(raw, stage0, dest, output, layout, workers=2,
                               progress=lambda completed,total: processed.append((completed,total)))
    assert prepared["images"] == 125
    assert processed[-1] == (125,125)
    for file in ("labels.jsonl", "split.jsonl", "class-summary.jsonl", "slots.jsonl"):
        assert (output/file).read_bytes() == (stage0/file).read_bytes()
    assert (output/"split-lock.jsonl").read_bytes() != (stage0/"split-lock.jsonl").read_bytes()
    inputs = locked_inputs(output, require_ui=True)
    row = next(iter(inputs.train.values()))
    assert row["relative_path"].endswith(".png") and row["image_id"].endswith(".jpg")
    assert load_rgb(dest, row).shape == (8, 8, 3)
    old = {item["image_id"]:item for item in read_records(open_artifact(stage0/"inventory.jsonl"))}
    assert row["pixel_hash"] != old[row["image_id"]]["pixel_hash"]
    partitions = read_records(open_artifact(output/"split.jsonl"))
    assert {r["split"] for r in partitions} == {"train","test"}
    assert {r["image_id"] for r in read_records(open_artifact(output/"inventory.jsonl"))} == set(old)
    assert prepare_dataset(raw, stage0, dest, output, layout) == prepared
    with pytest.raises(ValueError, match="separate"):
        prepare_dataset(raw, stage0, raw / "masked", output, layout)
