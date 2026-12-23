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
    for code, steps, depth, cfg_val in zip("ABCD", (40, 39, 41, 43), (.65, .80, .70, .80), (8.0, 8.5, 8.0, 8.5), strict=True):
        for variant, changes in {
            "G1": {"prompt"},
            "G2": {"strength", "active_steps"},
            "G3": {"cfg"},
            "G4": {"depth_scale"},
            "G6": {"prompt", "strength", "active_steps"},
        }.items():
            modified = module.variant_config(original, variant, code)
            assert {k for k in original if original[k] != modified[k]} == {"diffusion"}
            old, new = original["diffusion"], modified["diffusion"]
            assert {k for k in old if old[k] != new[k]} == (
                {"conditions", "negative"} if variant in {"G1", "G6"} else {"conditions"}
            )
            for key in "ABCD":
                before, after = old["conditions"][key], new["conditions"][key]
                assert {k for k in before if before[k] != after[k]} == (changes if key == code else set())
            if variant in {"G1", "G6"}:
                assert new["negative"] == f'{old["negative"]}, {module.NEGATIVE[code]}'
                assert new["conditions"][code]["prompt"] == module.POSITIVE[code]
            if variant in {"G2", "G6"}:
                assert new["conditions"][code]["active_steps"] == steps
            if variant == "G3":
                assert new["conditions"][code]["cfg"] == cfg_val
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


def test_round2_publish_aggregates_all_twelve_variants_and_g7_subset(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = import_module("refinement_round2_gallery")
    staged = tmp_path / "staged"
    staged.mkdir()
    board_buf, seam_buf = BytesIO(), BytesIO()
    Image.new("RGB", (2048, 1080)).save(board_buf, format="JPEG")
    Image.new("RGB", (2000, 846)).save(seam_buf, format="JPEG")
    sample = []
    for code in "ABCD":
        for index in range(10):
            name = f"{code}{index + 1:02}"
            has_grid = (code == "A" and index == 0)
            row = {"sample_id": name, "slot_id": name, "source_id": f"{name}.png",
                   "group": "Tail" if index < 5 else "Medium", "executed_condition": code}
            sample.append(row)
            variants = {}
            for candidate in module.ALL_VARIANTS:
                variants[candidate] = {
                    **{metric: 0.25 for metric in module.MEASURES[:7]},
                    "lpips_original_B3": 0.10 if candidate == "G0" else 0.20,
                    "keep_pixel_error": 0,
                    "grid": {"x1": {"edges": 100, "B3_near": 0.2 if "24" in candidate else 0.4,
                                    "proposal_near": 1.0}} if has_grid else {},
                    "road": {"R": {"B3": None, "T": None}},
                }
            payload = {"sample": {**row, "r_grid_edges": 100 if has_grid else 0, "has_seam_board": has_grid},
                       "variants": variants}
            (staged / f"{name}.json").write_text(json.dumps(payload))
            (staged / f"{name}.jpg").write_bytes(board_buf.getvalue())
            if has_grid:
                (staged / f"seam-{name}.jpg").write_bytes(seam_buf.getvalue())
    output = tmp_path / "report"
    module.publish(staged, output, sample)
    with (output / "per-slot.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 480
    with (output / "g7-grid-subset.csv").open() as stream:
        g7_rows = {(r["variant"], r["metric"]): r for r in csv.DictReader(stream)}
    assert g7_rows["G0", "grid_residual_near"]["mean"] == "0.4"
    assert g7_rows["G7_G0_24", "grid_residual_near"]["mean"] == "0.2"


def test_native_gallery_build_html_rejects_non_native_images(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = import_module("export_round2_native_gallery")
    (tmp_path / "native" / "A01").mkdir(parents=True)
    bad = tmp_path / "native" / "A01" / "Original.jpg"
    Image.new("RGB", (492, 222)).save(bad, format="JPEG")
    manifest = {
        "native_size": [1536, 662], "missing": [], "highlights": {},
        "slots": {"A01": {v: {"path": "native/A01/Original.jpg", "width": 492, "height": 222, "dedup_of": None}
                          for v in module.ALL_GALLERY_VARIANTS}},
    }
    (tmp_path / "native-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "observations.jsonl").write_text("", encoding="utf-8")
    try:
        module.build_html(tmp_path)
    except ValueError as exc:
        assert "Non-native image" in str(exc)
    else:
        raise AssertionError("Expected build_html to reject non-native image size")
