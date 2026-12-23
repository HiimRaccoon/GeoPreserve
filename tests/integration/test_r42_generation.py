from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geocera.config import load_config
from geocera.generation import runner
from geocera.generation.color import reference
from geocera.generation.composite import light_aware_composite
from geocera.metrics import diagnostics as rq2
from geocera.records import RunContext
from geocera.telemetry import DeviceProbe


@pytest.fixture
def prepared():
    science = load_config(Path("configs/r42.json")).scientific
    rgb = np.full((24, 36, 3), 128, dtype=np.uint8)
    sky = np.zeros(rgb.shape[:2], dtype=bool)
    sky[1:-1, :12] = True
    light = np.roll(sky, 12, axis=1)
    ui = np.zeros_like(sky)
    ui[:, 0] = True
    permissions = {"B1": "inpaint", "B2": "inpaint", "B3": "inpaint"}
    regions = [
        {"region_id": "sky:0", "parent_region_id": "sky", "tile": [0, 0], "semantic_label": "sky",
         "detector_score": 1, "permissions": {"A": permissions}, "B2": {"u": .25}, "B3": {"u": .5}},
        {"region_id": "sky:1", "parent_region_id": "sky", "tile": [0, 1], "semantic_label": "sky",
         "detector_score": 1, "permissions": {"A": dict.fromkeys(permissions, "light_only")}},
    ]
    source = rgb, regions, [sky, light], ui, ui
    depth = np.indices(sky.shape)[0].astype(np.float32)
    route = {"route": "diffusion", "method": "B3", "gain": .8, "noise_seed": 91, "depth_sha256": "pinned-depth",
             "executed_condition": "A", "slot_id": "1:0", "source_id": "source", "group": "Tail",
             "class_id": 1, "slot_index": 0}
    return science, source, depth, route


def test_r42_reuses_proposal_after_interruption_and_compositing_change(tmp_path, monkeypatch, prepared):
    science, source, depth, route = prepared
    calls = []

    def propose(inputs, settings, condition, seed, *, padded_strength):
        calls.append(seed)
        assert inputs.rgb.shape[:2] == padded_strength.shape
        assert settings["steps"] == 50 and condition["cfg"] == 6.5
        return np.full(inputs.rgb.shape, .8, np.float32), {"active_steps": 22}

    def generate(run, config, slot=route):
        path = tmp_path / run / slot["method"] / "1-0" / "result.jsonl"
        result = runner.generate_slot(path, run, [1, None, "pinned-models"], slot, config, source, depth,
                                      propose, RunContext(run, "verification", tmp_path / "cost"),
                                      DeviceProbe("cpu"), False, proposal_cache=tmp_path / "r42-proposals")
        return path, result

    publish = runner.commit_artifact

    def fail(path, rows, metadata):
        if metadata.artifact_type == "generation":
            raise RuntimeError("interrupted")
        return publish(path, rows, metadata)

    monkeypatch.setattr(runner, "commit_artifact", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate("first", science)
    monkeypatch.setattr(runner, "commit_artifact", publish)
    path, first = generate("first", science)
    assert first["attempt"] == 2
    assert generate("first", science)[1] == first
    different_feather = {**science, "generation": {**science["generation"], "grid_feather_px": 12}}
    _, second = generate("second", different_feather)
    assert first["proposal_key"] == second["proposal_key"] and calls == [91]
    assert first["output_pixel_hash"] != second["output_pixel_hash"]
    assert first["keep_pixel_error"] == second["keep_pixel_error"] == 0
    assert first["latent_active_steps"] == 22 and first["light_ratio"]["mean"] == pytest.approx(1.2)
    assert np.array_equal(runner.read_png(path.parent / "synthetic.png", source[3].shape)[source[4]], source[0][source[4]])
    _, changed = generate("seed", science, {**route, "noise_seed": 92})
    assert changed["proposal_key"] != first["proposal_key"] and calls == [91, 92]
    exposure = {**route, "method": "T", "route": "exposure_only", "executed_condition": None}
    _, t = generate("exposure", science, exposure)
    assert t["proposal_key"] is None and calls == [91, 92]
    assert t["output_pixel_hash"] == runner.pixel_hash(reference(source[0], route["gain"], source[4]))


def test_zero_support_stays_diffusion_route_and_returns_t(tmp_path, prepared):
    science, source, depth, route = prepared
    source[1][0]["semantic_label"] = "road"
    target = tmp_path / "run" / "B3" / "1-0" / "result.jsonl"

    def unexpected(*args, **kwargs):
        pytest.fail("The zero-support route must skip inference")

    result = runner.generate_slot(target, "zero", [1, None, "model"], route, science, source, depth,
                                  unexpected, RunContext("zero", "verification", tmp_path / "cost"),
                                  DeviceProbe("cpu"), False, proposal_cache=tmp_path / "proposals")
    assert result["route"] == "diffusion" and result["zero_effective_support"]
    assert result["effective_active_steps"] == 0
    assert result["output_pixel_hash"] == runner.pixel_hash(reference(source[0], route["gain"], source[4]))


def test_light_aware_feather_matches_reference_and_preserves_keep(prepared):
    from geocera.experimental.round3 import light_aware_composite as reference_composite
    from geocera.generation.policy import light_owners, permissions

    science, (rgb, regions, masks, protected, ui), _, route = prepared
    caps = permissions(regions, masks, protected, "B3", "A")
    owners = light_owners(regions, masks, caps, "B3", "A")
    base = reference(rgb, route["gain"], ui)
    proposal = np.full(rgb.shape, .22, np.float32)
    kwargs = {"regions": regions, "masks": masks, "grid_feather_radius": 24}
    result, ratio = light_aware_composite(base, proposal, caps, owners, science, **kwargs)
    assert np.array_equal(result, reference_composite(base, proposal, caps, owners, science, **kwargs))
    assert np.array_equal(result[caps == 0], base[caps == 0])
    assert np.all(ratio[caps == 1] == np.float32(.8))
    assert np.array_equal(result[12, 11], result[12, 12])  # Light-aware R–L bridge


def test_r42_diagnostics_aggregate_method_strength_and_matched_scopes(tmp_path, monkeypatch, prepared):
    science, source, depth, route = prepared
    fake_proposal = lambda inputs, *args, **kwargs: (np.full(inputs.rgb.shape, .44, np.float32), {"active_steps": 30})
    pools = {}
    for method in ("B1", "B2", "B3"):
        target = tmp_path / "run" / method / "1-0" / "result.jsonl"
        result = runner.generate_slot(target, method, [1, None, "model"], {**route, "method": method}, science,
                                      source, depth, fake_proposal, RunContext(method, "verification", tmp_path / "cost"),
                                      DeviceProbe("cpu"), False, proposal_cache=tmp_path / "cache")
        pools[method] = [{**result, "result_path": str(target)}]
    monkeypatch.setattr(rq2, "blob_for", lambda *args: (None, {"flags": {"top1": 1, "margin": .1}}, None))
    data = SimpleNamespace(shared_root=None, stages={"score": {"source": {}}}, source=lambda _: source)
    result = next(row for row in rq2.diagnostics(data, pools)
                  if row["scope"] == "streetclip_correct" and row["group"] == "Tail" and row["methods"] == ["B1", "B2"])
    assert result["changed_pixel_fraction"] == 0
    assert result["strength_by_method"]["B1"]["modulated_fraction"] == 0
    assert result["strength_by_method"]["B2"]["modulated_fraction"] == 1
    assert result["absolute_strength_deltas"]["B2"]["mean"] == pytest.approx(.175)
