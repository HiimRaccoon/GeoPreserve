from pathlib import Path
import numpy as np
import pytest

from geocera.config import load_config
from geocera.models.segmentation import Detection, resize_size, suppress_boxes, semantic_masks, validate_detector_output
from geocera.models.embedding import rank_prototypes
from geocera.models.depth import normalize_depth, depth_size
from geocera.shared import select_ids, stage_identity

CONFIG = load_config(Path("configs/base.json")).scientific


def test_the_two_model_input_cohorts_are_distinct():
    split = [{"image_id": f"m{i}", "class_id": 1, "split": "train"} for i in range(90)]
    split += [{"image_id": "head", "class_id": 0, "split": "train"},
              {"image_id": "v", "class_id": 1, "split": "validation"},
              {"image_id": "t", "class_id": 1, "split": "test"}]
    slots = [{"source_id": f"m{i}", "class_id": 1} for i in range(10)] * 4
    train, sources = select_ids(split, slots)
    assert len(train) == 91
    assert sources == sorted(f"m{i}" for i in range(10))
    with pytest.raises(ValueError):
        select_ids(split, [{"source_id": "v", "class_id": 1}])


def test_resize_detector_and_nms_in_source_coordinates():
    assert resize_size(1536, 662, 800, 1333) == (1333, 575)
    assert resize_size(1030, 703, 800, 1333) == (1172, 800)
    best = Detection("T1", "written text", (1., 1., 8., 8.), .9)
    overlap = Detection("T1", "written text", (1., 1., 7., 7.), .8)
    other = Detection("T1", "shop sign", (1., 1., 7., 7.), .7)
    assert suppress_boxes([overlap, other, best], .5) == [best, other]
    d = CONFIG["segmentation"]
    assert CONFIG["models"]["grounding_dino"] == "IDEA-Research/grounding-dino-base"
    assert (d["box_threshold"], d["text_threshold"], d["nms_iou"]) == (.35, .25, .5)


def test_detector_padding_can_contain_negative_infinity_but_active_logits_cannot():
    logits = np.array([[2.0, -1.0, -np.inf, -np.inf]])
    boxes = np.array([[0.5, 0.5, 0.1, 0.1]])
    validate_detector_output(logits, boxes, np.array([True, True, False]))
    logits[0, 1] = -np.inf
    with pytest.raises(ValueError):
        validate_detector_output(logits, boxes, np.array([True, True, False]))


def test_empty_t1_uses_box_and_dilates_while_empty_t2_stays_empty():
    t1 = Detection("T1", "traffic sign", (3.1, 3.1, 5., 5.), .9)
    t2 = Detection("T2", "tree", (3., 3., 5., 5.), .8)
    rows, masks, protected = semantic_masks([t1, t2], np.zeros((2, 10, 10), bool), CONFIG["segmentation"])
    assert rows[0]["empty_mask_action"] == "use_box"
    assert rows[1]["empty_mask_action"] == "keep_empty_box"
    assert masks[0].sum() == 4 and not masks[1].any()
    assert protected[1, 3] and not protected[1, 1]
    assert protected[4, 6]


def test_prototype_normalizes_before_averaging_and_breaks_ties_by_id():
    vectors = {0: [np.array([9, 0]), np.array([0, 2])], 1: [np.array([1, 1])],
               2: [np.array([1, 1]), np.array([7, 7])], 3: [np.array([-1, -1])]}
    proto, rows = rank_prototypes(vectors, 5, .01)
    np.testing.assert_allclose(proto[0], [2**-.5, 2**-.5])
    assert [item["class_id"] for item in rows[0]["top"]] == [1, 2, 3]
    assert rows[0]["confuser_id"] == 1 and rows[0]["weak_flag"]
    with pytest.raises(ValueError):
        rank_prototypes({0:[np.array([np.nan, 0])]}, 5, .01)


def test_depth_uses_nearest_multiple_and_clips_percentiles():
    assert depth_size(1030, 703, 518, 14) == (756, 518)
    raw = np.arange(100, dtype=np.float32).reshape(10, 10)
    normalized, low, high = normalize_depth(raw, (2, 98))
    assert low == pytest.approx(1.98) and high == pytest.approx(97.02)
    assert normalized.shape == raw.shape
    assert normalized.min() == 0 and normalized.max() == 1
    with pytest.raises(ValueError):
        normalize_depth(np.array([[float("nan")]]), (2,98))


def test_stage_cache_only_depends_on_its_inputs():
    from copy import deepcopy
    changed = deepcopy(CONFIG)
    changed["segmentation"]["box_threshold"] = .4
    for stage in ("segment", "depth", "embed-train"):
        before = stage_identity(stage, CONFIG, {"grounding_dino": "base", "sam2": "sam", "depth": "depth", "dinov3": "dino"})
        after = stage_identity(stage, changed, {"grounding_dino": "base", "sam2": "sam", "depth": "depth", "dinov3": "dino"})
        assert (before != after) == (stage == "segment")
