from pathlib import Path
import hashlib

import numpy as np
import pytest

from geocera.config import load_config
from geocera.models.preprocess import PreprocessSpec, prepare_image
from geocera.models.registry import load_models, model_cache_key, register_local_snapshot, verify_torch_asset
from geocera.artifacts import canonical_bytes
from geocera.models.diffusion import prepare_smoke_inputs, scheduler_metadata


def test_letterbox_preserves_geometry_and_normalized_fill():
    rgb = np.full((2, 4, 3), 255, np.uint8)
    spec = PreprocessSpec((8, 8), (0.5,) * 3, (0.25,) * 3)
    tensor = prepare_image(rgb, spec)
    assert tensor.shape == (3, 8, 8)
    assert tensor.dtype == np.float32
    assert np.all(tensor[:, :2] == 0)
    assert np.all(tensor[:, 2:6] == 2)
    assert np.all(tensor[:, 6:] == 0)


def test_cache_identity_changes_only_for_local_revision_or_preprocess():
    first = model_cache_key("x/y", "a" * 40, {"size": 336})
    assert first != model_cache_key("x/y", "b" * 40, {"size": 336})
    assert first != model_cache_key("x/y", "a" * 40, {"size": 224})
    with pytest.raises(ValueError):
        model_cache_key("x/y", "main", {})


def test_torch_worker_checks_pinned_cache_before_loading(tmp_path):
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"fixture")
    checksum = hashlib.sha256(b"fixture").hexdigest()
    assert verify_torch_asset({"path": str(weights), "sha256": checksum}) == checksum
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        verify_torch_asset({"path": str(weights), "sha256": checksum})


def test_local_hf_snapshot_must_match_model_and_have_processor(tmp_path):
    config = load_config(Path("configs/base.json"))
    snapshot = tmp_path / "models--facebook--dinov3-vitb16-pretrain-lvd1689m" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        '{"model_type":"dinov3_vit","hidden_size":768,"patch_size":16}'
    )
    (snapshot / "model.safetensors").write_bytes(b"fixture")
    index = tmp_path / "index.json"
    with pytest.raises(ValueError, match="preprocessor_config"):
        register_local_snapshot(config, "dinov3", snapshot, index)
    (snapshot / "preprocessor_config.json").write_text("{}")
    register_local_snapshot(config, "dinov3", snapshot, index)
    registry = load_models(config, ["dinov3"], index)
    assert registry.paths["dinov3"] == snapshot
    assert registry.revisions["dinov3"] == "a" * 40
    with pytest.raises(ValueError, match="repository"):
        register_local_snapshot(config, "streetclip", snapshot, index)


def test_smoke_inputs_keep_native_geometry_pad_only():
    rgb = np.arange(13 * 10 * 3, dtype=np.uint8).reshape(13, 10, 3)
    edit = np.ones((13, 10), bool)
    edit[:2] = False
    padded = prepare_smoke_inputs(rgb, edit, rgb)
    assert padded.rgb.shape == (16, 16, 3)
    assert np.array_equal(padded.rgb[:13, :10], rgb)
    assert np.array_equal(padded.rgb[13, :10], rgb[11])
    assert np.all(padded.keep[13:]) and np.all(padded.keep[:, 10:])
    assert not np.any(padded.edit[13:]) and not np.any(padded.edit[:, 10:])


def test_scheduler_metadata_preserves_infinite_default_without_nonfinite_json():
    resolved = {"lambda_min_clipped": float("-inf"), "solver_order": 2}
    observed = scheduler_metadata(resolved)
    assert canonical_bytes(observed) == (
        b'{"config":{"lambda_min_clipped":null,"solver_order":2},'
        b'"nonfinite":{"lambda_min_clipped":"-Infinity"}}'
    )
    assert resolved["lambda_min_clipped"] == float("-inf")
