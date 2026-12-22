import json
from pathlib import Path
import random

import numpy as np
import pytest

from geocera.config import load_config
from geocera.artifacts import commit_artifact
from geocera.data.ui_mask import Layout, ui_pixels
from geocera.evidence.controls import control_positions, shifted_mask, mask_iou
from geocera.evidence.regions import scoring_regions, permission_ceiling
from geocera.evidence.scoring import calibrate, derive_evidence, blurred_reference, smoke_scoring
from geocera.models import streetclip
from geocera.records import ArtifactMeta
from geocera.shared import stage_identity

CFG = load_config(Path("configs/base.json")).scientific["evidence"]


def test_all_legal_controls_are_sampled_once_and_origin_is_omitted():
    mask = np.zeros((3, 4), bool)
    mask[0:2, 0:3] = True
    controls = control_positions(mask, 11)
    assert set(controls) == {(1, 0), (0, 1), (1, 1)}
    assert mask_iou(mask, shifted_mask(mask, (1, 0))) == pytest.approx(.5)
    assert control_positions(np.ones((3, 4), bool), 11) == []
    assert controls == control_positions(mask, 11)


def test_gaussian_variant_uses_rgb_source_and_masks_only_selected_pixels():
    rgb = np.zeros((12, 12, 3), np.uint8)
    rgb[6, 6] = [255, 250, 240]
    blur = blurred_reference(rgb, CFG)
    assert 0 < int(blur[6, 6, 0]) < 255
    assert rgb[6, 6, 0] == 255


@pytest.mark.parametrize(("width", "height", "first_legal_offset"),
                         [(1536, 662, [83, 553]), (1030, 703, [478, 411])])
def test_smoke_samples_from_ui_excluded_control_population(
        width, height, first_legal_offset, tmp_path, monkeypatch):
    layout = Layout.read(Path("configs/ui-masking.json"))
    layout_path = tmp_path / "ui-layout.jsonl"
    commit_artifact(layout_path, [layout.record()], ArtifactMeta("ui_layout", "test", "test", {}))
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps([{"class_id": i, "prompt_name": str(i)} for i in range(124)]))
    monkeypatch.setenv("GEOCERA_SHARED_LABELS", str(labels_path))
    monkeypatch.setenv("GEOCERA_SHARED_UI_LAYOUT", str(layout_path))
    rgb = np.broadcast_to(np.arange(width, dtype=np.uint8)[None, :, None], (height, width, 3)).copy()
    locked = ui_pixels(layout, width, height).locked
    rgb[locked] = 128
    seen = []

    class FixedCosines:
        def __init__(self, models, cfg, labels):
            self.classes = len(labels)

        def __call__(self, images):
            seen.extend(image[locked].copy() for image in images)
            return np.zeros((len(images), self.classes), dtype=np.float32)

    monkeypatch.setattr(streetclip, "StreetCLIP", FixedCosines)
    cfg = load_config(Path("configs/base.json")).scientific
    result = smoke_scoring(None, cfg, rgb)
    region, = result["score"]["regions"]
    controls = [control["offset"] for control in region["controls"]]
    assert len(controls) == 8
    mask = np.zeros((height, width), dtype=bool)
    mask[20:80, 40:200] = True
    assert not any(np.any(shifted_mask(mask, offset) & locked) for offset in controls)
    # A deterministic sample from the full frame can miss UI by chance at 1536×662.
    assert controls[0] == first_legal_offset
    assert len(seen) == 10
    assert all(np.array_equal(pixels, rgb[locked]) for pixels in seen)


def test_region_grid_subtracts_protection_and_lower_semantic_overlap():
    shape = (12, 12)
    masks = np.zeros((3, *shape), bool)
    masks[0, :9, :] = True
    masks[1, 2:5, :] = True
    masks[2, 6:7, :] = True
    protected = np.zeros(shape, bool)
    protected[:1, :] = True
    records = [{"region_id": str(i), "tier": "T2" if i else "T3", "semantic_label": label,
                "empty_mask_action":"none", "box_xyxy":[0,0,12,12]}
               for i, label in enumerate(["sky","building","person"])]
    regions, effective = scoring_regions(records, masks, protected, CFG)
    assert len([r for r in regions if r["semantic_label"] == "sky"]) > 1
    assert not effective[:, :1].any() and not effective[:, 6:7].any()
    sky = effective[[r["semantic_label"] == "sky" for r in regions]]
    assert not sky[:, 2:5].any()
    assert permission_ceiling("road", "A") == "light_only"
    assert permission_ceiling("road", "B") == "inpaint"


@pytest.mark.parametrize(("difference","permission"), [(.005,"semantic"),(.01,"light_only"),(.011,"keep")])
def test_score_boundaries_and_linear_control_quantile(difference, permission):
    result = calibrate(difference, [0, .01, .01, .01], False, CFG)
    assert result["tau"] == .01
    assert result["cap"] == permission
    assert calibrate(.032, [.001,.002,.003,.013], False, CFG)["tau"] == pytest.approx(.010)
    assert calibrate(.01, [.001,.002,.003], False, CFG)["u"] is None


def test_distinguishes_B1_region_caps_and_common_caution():
    descriptor=[{"region_id":"0", "semantic_label":"road", "too_small":True,
                 "variant_index":1,"controls":[]}]
    rows = np.array([[.300,.250,.10],[.280,.262,.10]])
    record = derive_evidence(rows, descriptor, 0, {"confuser_id":1, "weak_flag":False}, CFG)
    region, = record["regions"]
    assert region["B3"]["I"] == pytest.approx(.032)
    assert region["B2"]["I"] == pytest.approx(.020)
    assert region["permissions"]["B"]["B1"] == "inpaint"
    assert region["permissions"]["B"]["B2"] == "light_only"
    wrong = derive_evidence(rows, descriptor, 0, {"confuser_id":1, "weak_flag":True}, CFG)
    assert wrong["regions"][0]["permissions"]["B"]["B1"] == "inpaint"
    assert wrong["flags"]["caution_reasons"] == ["weak_confuser"]
    assert not wrong["flags"]["caution"]
    blank = derive_evidence(np.repeat(rows[:1],2,axis=0), descriptor, 0,
                            {"confuser_id":1, "weak_flag":False}, CFG)
    assert blank["flags"]["all_scores_uninformative"]
    assert blank["regions"][0]["permissions"]["B"]["B1"] == "light_only"
    rows[0,0] = np.nan
    with pytest.raises(ValueError):
        derive_evidence(rows, descriptor, 0, {"confuser_id":1, "weak_flag":False}, CFG)


def test_calibration_edits_reuse_raw_streetclip_records_but_region_edits_do_not():
    from copy import deepcopy

    original = load_config(Path("configs/base.json")).scientific
    altered = deepcopy(original)
    altered["evidence"]["keep_boundary"] = 1.1
    signature = {"streetclip": {"revision": "frozen", "files": {"model": "digest"}}}
    raw = stage_identity("raw-score", original, signature)
    assert stage_identity("raw-score", altered, signature) == raw
    assert stage_identity("score", altered, signature) != stage_identity("score", original, signature)
    altered["evidence"]["controls_max"] = 7
    assert stage_identity("raw-score", altered, signature) != raw
