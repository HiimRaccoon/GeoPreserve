"""GroundingDINO Base and SAM 2.1, retaining native image coordinates."""

from dataclasses import dataclass
import math
import re

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter


MARKINGS = {"road marking", "lane marking"}
MARKING_CANDIDATES = MARKINGS | {"unknown:road", "unknown:lane"}


@dataclass(frozen=True)
class Detection:
    tier: str
    label: str
    box: tuple[float, float, float, float]
    score: float


def resize_size(width, height, short_edge, long_edge_max):
    factor = min(short_edge / min(width, height), long_edge_max / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def validate_detector_output(logits, boxes, active_tokens):
    active = np.zeros(logits.shape[-1], dtype=bool)
    active[:len(active_tokens)] = active_tokens
    if (not np.isfinite(logits[..., active]).all() or not np.isfinite(boxes).all()
            or np.isnan(logits).any() or np.isposinf(logits).any()):
        raise ValueError("GroundingDINO produced nonfinite active predictions")


def _iou(box, other):
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = other
    intersection = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return intersection / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - intersection)


def suppress_boxes(detections, threshold):
    kept = []
    for item in sorted(detections, key=lambda d: (-d.score, d.tier, d.label, d.box)):
        if not any(previous.label == item.label and _iou(previous.box, item.box) > threshold
                   for previous in kept):
            kept.append(item)
    return kept


def box_mask(box, shape):
    x0, y0, x1, y1 = box
    result = np.zeros(shape, dtype=bool)
    result[max(0, math.floor(y0)):min(shape[0], math.ceil(y1)),
           max(0, math.floor(x0)):min(shape[1], math.ceil(x1))] = True
    return result


def semantic_masks(detections, masks, settings):
    masks = masks.copy()
    shape = masks.shape[1:]
    protected = np.zeros(shape, dtype=bool)
    records = []
    for i, (detection, mask) in enumerate(zip(detections, masks, strict=True)):
        action = "none"
        if not mask.any():
            if detection.tier == "T1":
                masks[i] = box_mask(detection.box, shape)
                action = "use_box"
            else:
                action = "keep_empty_box"
        if detection.tier == "T1":
            protected |= masks[i]
        records.append({"region_id": f"r{i:04}", "tier": detection.tier,
                        "semantic_label": detection.label, "box_xyxy": list(detection.box),
                        "detector_score": detection.score, "empty_mask_action": action,
                        "mask_pixels": int(masks[i].sum())})
    if protected.any():
        r = max(settings["t1_radius_min"], round(settings["t1_radius_factor"] * min(shape)))
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        protected = binary_dilation(protected, structure=x*x + y*y <= r*r)
    return records, masks, protected


def filter_road_marking(detection, mask, road, rgb):
    """Restrict a road-like T1 candidate to local paint cues on the overlapping road."""
    overlap = np.count_nonzero(mask & road)
    if (not overlap or 2 * overlap < mask.sum() or 2 * overlap < road.sum()):
        return mask, "none"
    # Use the same native image, without borrowing mask pixels outside the candidate.
    y, x = np.nonzero(mask & road)
    ry, rx = slice(max(0, y.min()-8), y.max()+9), slice(max(0, x.min()-8), x.max()+9)
    patch = rgb[ry, rx].astype(np.int16)
    red, green, blue = np.moveaxis(patch, -1, 0)
    bright = (red + 2 * green + blue) // 4
    background = maximum_filter(minimum_filter(bright, size=9), size=9)
    white = (patch.min(axis=2) >= 115) & (patch.max(axis=2) - patch.min(axis=2) <= 60)
    yellow = (red >= 115) & (green >= 90) & (green - blue >= 18)
    paint = (bright - background >= 18) & (white | yellow)
    trimmed = mask & ~road
    trimmed[ry, rx] |= mask[ry, rx] & road[ry, rx] & paint
    return trimmed, "road_surface_trimmed"


def protect_scene(detections, masks, rgb, settings, ids=None):
    road = np.zeros(rgb.shape[:2], bool)
    for detection, mask in zip(detections, masks, strict=True):
        if detection.tier == "T2" and detection.label in {"road", "sidewalk"}:
            road |= mask
    keep, kept_masks, kept_ids, review = [], [], [], []
    ids = ids if ids is not None else [f"r{i:04}" for i in range(len(detections))]
    for detection, mask, region_id in zip(detections, masks, ids, strict=True):
        if detection.tier == "T1" and detection.label in MARKING_CANDIDATES:
            candidate = mask if mask.any() else box_mask(detection.box, mask.shape)
            filtered, action = filter_road_marking(detection, candidate, road, rgb)
            if action != "none":
                review.append({"region_id": region_id, "label": detection.label, "decision": action,
                               "confidence": detection.score, "before": int(candidate.sum()),
                               "after": int(filtered.sum())})
                if not filtered.any():
                    continue
                mask = filtered
        keep.append(detection)
        kept_masks.append(mask)
        kept_ids.append(region_id)
    stacked = np.stack(kept_masks) if kept_masks else np.empty((0, *road.shape), dtype=bool)
    rows, masks, protected = semantic_masks(keep, stacked, settings)
    for row, region_id in zip(rows, kept_ids, strict=True):
        row["region_id"] = region_id
    return rows, masks, protected, review


class Segmenter:
    def __init__(self, models, settings):
        from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor, Sam2Model, Sam2Processor

        self.torch = models.torch
        self.dino = models.frozen("grounding_dino", GroundingDinoForObjectDetection)
        self.dino_processor = models.processor("grounding_dino", GroundingDinoProcessor)
        self.sam = models.frozen("sam2", Sam2Model)
        self.sam_processor = models.processor("sam2", Sam2Processor)
        self.settings = settings

    def detect(self, rgb, prompts=None):
        height, width = rgb.shape[:2]
        size = resize_size(width, height, self.settings["short_edge"], self.settings["long_edge_max"])
        image = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
        detections = []
        if prompts is None:
            prompts = list(self.settings["prompts"].items())
            if isolated := self.settings.get("marking_prompts"):
                prompts.extend(("T1", prompt + ".") for prompt in isolated)
        for tier, prompt in prompts:
            terms = {part.strip() for part in prompt.split(".") if part.strip()}
            inputs = self.dino_processor(images=image, text=prompt, do_resize=False, return_tensors="pt").to("cuda")
            outputs = self.dino(**inputs)
            validate_detector_output(outputs.logits[0].cpu().numpy(), outputs.pred_boxes[0].cpu().numpy(),
                                     inputs.attention_mask[0].cpu().numpy().astype(bool))
            prediction, = self.dino_processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.settings["box_threshold"],
                text_threshold=self.settings["text_threshold"], target_sizes=[(height, width)],
            )
            for box, score, text in zip(prediction["boxes"].tolist(), prediction["scores"].tolist(),
                                        prediction["text_labels"], strict=True):
                x0, y0, x1, y1 = np.clip(box, 0, [width, height, width, height]).tolist()
                if x1 <= x0 or y1 <= y0:
                    continue
                label = re.sub(r"\s+", " ", text.strip().casefold())
                label = label if label in terms else f"unknown:{label}"
                detections.append(Detection(tier, label, (x0, y0, x1, y1), score))
        return suppress_boxes(detections, self.settings["nms_iou"])

    def segment_boxes(self, rgb, detections):
        if not detections:
            return np.empty((0, *rgb.shape[:2]), dtype=bool)
        inputs = self.sam_processor(images=Image.fromarray(rgb),
                                    input_boxes=[[list(item.box) for item in detections]],
                                    return_tensors="pt").to("cuda")
        output = self.sam(**inputs, multimask_output=False)
        if not self.torch.isfinite(output.pred_masks).all():
            raise ValueError("SAM produced nonfinite logits")
        native, = self.sam_processor.post_process_masks(
            output.pred_masks.cpu(), inputs.original_sizes.cpu(), binarize=False,
            max_hole_area=0, max_sprinkle_area=0,
        )
        return native[:, 0].numpy() > 0

    def __call__(self, rgb):
        with self.torch.inference_mode():
            detections = self.detect(rgb)
            masks = self.segment_boxes(rgb, detections)
        if self.settings.get("marking_prompts"):
            return protect_scene(detections, masks, rgb, self.settings)[:3]
        return semantic_masks(detections, masks, self.settings)

    def refresh_markings(self, rgb, old, masks):
        """Reuse native masks and add fresh detections from the isolated prompts."""
        retained, retained_masks, ids = [], [], []
        for row, mask in zip(old, masks, strict=True):
            retained.append(Detection(row["tier"], row["semantic_label"], tuple(row["box_xyxy"]),
                                      row["detector_score"]))
            retained_masks.append(mask)
            ids.append(row["region_id"])
        with self.torch.inference_mode():
            detections = self.detect(rgb, [("T1", label + ".") for label in self.settings["marking_prompts"]])
            masks = self.segment_boxes(rgb, detections)
        ids.extend(f"m{i:04}" for i in range(len(detections)))
        return protect_scene([*retained, *detections], [*retained_masks, *masks], rgb, self.settings, ids)
