from importlib import import_module
import csv
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from geocera.config import load_config


def test_diagnostic_variants_change_only_the_requested_condition_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = import_module("refinement_b3")
    original = load_config(Path("configs/base.json")).scientific
    for code, steps, depth in zip("ABCD", (40, 39, 41, 43), (.65, .80, .70, .80), strict=True):
        for variant, changes in {
            "G1": {"prompt"}, "G2": {"strength", "active_steps"}, "G4": {"depth_scale"},
        }.items():
            modified = module.variant_config(original, variant, code)
            assert {k for k in original if original[k] != modified[k]} == {"diffusion"}
            old, new = original["diffusion"], modified["diffusion"]
            assert {k for k in old if old[k] != new[k]} == (
                {"conditions", "negative"} if variant == "G1" else {"conditions"}
            )
            for key in "ABCD":
                before, after = old["conditions"][key], new["conditions"][key]
                assert {k for k in before if before[k] != after[k]} == (changes if key == code else set())
            if variant == "G1":
                assert new["negative"] == f'{old["negative"]}, {module.NEGATIVE[code]}'
                assert new["conditions"][code]["prompt"] == module.POSITIVE[code]
            if variant == "G2":
                assert new["conditions"][code]["active_steps"] == steps
            if variant == "G4":
                assert new["conditions"][code]["depth_scale"] == depth


def test_undefined_boundary_and_road_diagnostics_are_not_counted_as_zero(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = import_module("refinement_gallery")
    assert module.grid_average({"x1": {"edges": 0, "B3_near": None}}, "B3_near") is None
    assert module.grid_average({
        "x1": {"edges": 100, "B3_near": 1.0},
        "y1": {"edges": 300, "B3_near": 3.0},
    }, "B3_near") == 2.5
    assert module.stats([1.0, None, 3.0]) == {"n": 2, "mean": 2.0, "std": 2 ** .5}


def test_export_reports_paired_deltas_and_keeps_unmeasurable_road_slots(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = import_module("refinement_gallery")
    staged = tmp_path / "staged"
    staged.mkdir()
    buffer = BytesIO()
    Image.new("RGB", (2560, 562)).save(buffer, format="JPEG")
    sample = []
    for code in "ABCD":
        for index in range(10):
            name = f"{code}{index + 1:02}"
            row = {"sample_id": name, "slot_id": name, "source_id": f"{name}.png",
                   "group": "Tail" if index < 5 else "Medium", "executed_condition": code}
            sample.append(row)
            observations = {}
            for candidate in ("G0", "G1", "G2", "G4"):
                observations[candidate] = {
                    **{metric: 0.25 for metric in module.MEASURES[:7]},
                    "lpips_original_B3": 0.125 if candidate == "G0" else 0.250,
                    "keep_pixel_error": 0, "grid": {},
                    "road": {"R": {"B3": None, "T": None}},
                }
            (staged / f"{name}.json").write_text(json.dumps({"sample": row, "variants": observations}))
            (staged / f"{name}.jpg").write_bytes(buffer.getvalue())
    output = tmp_path / "report"
    module.publish(staged, output, sample)
    with (output / "summary.csv").open() as stream:
        rows = {(r["condition"], r["variant"], r["metric"]): r for r in csv.DictReader(stream)}
    overall = rows["All", "G2", "lpips_original_B3"]
    assert (overall["n"], overall["paired_mean"], overall["paired_std"]) == ("40", "0.125", "0.0")
    road = rows["B", "G1", "road_R_lap"]
    assert (road["n"], road["paired_n"], road["paired_mean"]) == ("0", "0", "")
