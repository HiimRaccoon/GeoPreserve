"""Common flags and independent B2/B3 calibration of cached cosines."""

import numpy as np
from scipy.ndimage import gaussian_filter

from geocera.randomness import child_seed
from .controls import control_positions, mask_iou, shifted_mask
from .regions import ROADS, permission_ceiling

ORDER = {"keep": 0, "light_only": 1, "inpaint": 2, "semantic": 3}


def blurred_reference(rgb, cfg, excluded=None):
    sigma = max(cfg["blur_min"], cfg["blur_factor"] * min(rgb.shape[:2]))
    values = rgb.astype(np.float32)
    if excluded is not None:
        valid = (~excluded).astype(np.float32)
        values *= valid[:,:,None]
    blurred = gaussian_filter(values, sigma=sigma, axes=(0, 1), mode="reflect")
    if excluded is not None:
        weight = gaussian_filter(valid, sigma=sigma, mode="reflect")
        blurred = np.divide(blurred, weight[:,:,None], out=rgb.astype(np.float32),
                            where=weight[:,:,None] > 0)
    return np.rint(blurred).clip(0, 255).astype(np.uint8)


def collect_cosines(model, rgb, descriptors, masks, image_id, root_seed, cfg, batch_size, excluded=None):
    blurred = blurred_reference(rgb, cfg, excluded) if len(masks) else None
    records = []
    padded = [rgb]
    vectors = []
    next_index = 1

    def add_variant(mask):
        nonlocal next_index
        out = rgb.copy()
        out[mask] = blurred[mask]
        index = next_index
        next_index += 1
        padded.append(out)
        if len(padded) >= batch_size:
            vectors.append(model(padded))
            padded.clear()
        return index

    for descriptor, mask in zip(descriptors, masks, strict=True):
        index = add_variant(mask)
        seed = child_seed(root_seed, "area-control", [image_id, descriptor["region_id"]])
        controls = []
        for offset in control_positions(mask, seed, cfg["controls_max"], excluded):
            control = shifted_mask(mask, offset)
            controls.append({"offset": list(offset), "iou": mask_iou(mask, control),
                             "variant_index": add_variant(control)})
        records.append({**descriptor, "variant_index": index, "control_seed": seed, "controls": controls})
    if padded:
        vectors.append(model(padded))
    return np.concatenate(vectors), records


def calibrate(difference, controls, too_small, cfg):
    reason = "too_small" if too_small else "insufficient_controls" if len(controls) < cfg["controls_min"] else None
    if reason is not None:
        return {"I": float(difference), "tau": None, "u": None, "cap": "light_only", "na_reason": reason}
    tau = max(cfg["threshold_floor"], float(np.quantile(controls, cfg["control_quantile"], method="linear")))
    u = max(0., float(difference)) / tau
    cap = "keep" if u > cfg["keep_boundary"] else "light_only" if u > cfg["light_boundary"] else "semantic"
    return {"I": float(difference), "tau": tau, "u": u, "cap": cap, "na_reason": None}


def derive_evidence(cosines, descriptors, label, confuser, cfg):
    if cosines.ndim != 2 or not len(cosines) or not np.isfinite(cosines).all():
        raise ValueError("Invalid cached StreetCLIP scores")
    other = confuser["confuser_id"]
    target = cosines[:, label].astype(np.float64)
    contrast = target - cosines[:, other].astype(np.float64)
    top1 = int(np.argmax(cosines[0]))
    caution = [name for condition, name in [(top1 != label, "top1_mismatch"),
               (contrast[0] <= 0, "nonpositive_margin"), (confuser["weak_flag"], "weak_confuser")]
               if condition]
    caution_active = contrast[0] <= 0 if cfg.get("caution_policy") == "hierarchical" else bool(caution)
    uninformative = all(abs(contrast[0] - contrast[r["variant_index"]]) < cfg["threshold_floor"]
                        for r in descriptors)
    result = []
    for record in descriptors:
        variant = record["variant_index"]
        controls = [item["variant_index"] for item in record["controls"]]
        b2 = calibrate(target[0] - target[variant], target[0] - target[controls], record["too_small"], cfg)
        b3 = calibrate(contrast[0] - contrast[variant], contrast[0] - contrast[controls], record["too_small"], cfg)
        permissions = {}
        for condition in "ABCD":
            common = permission_ceiling(record["semantic_label"], condition)
            if uninformative or (caution_active and record["semantic_label"] in ROADS):
                common = min(common, "light_only", key=ORDER.__getitem__)
            permissions[condition] = {"B1": common, "B2": min(common, b2["cap"], key=ORDER.__getitem__),
                                      "B3": min(common, b3["cap"], key=ORDER.__getitem__)}
        controls_scored = [{**item, "I_b2": float(target[0] - target[index]),
                            "I_b3": float(contrast[0] - contrast[index])}
                           for item, index in zip(record["controls"], controls, strict=True)]
        result.append({**record, "controls": controls_scored, "B2": b2, "B3": b3,
                       "target_after": float(target[variant]),
                       "confuser_after": float(cosines[variant, other]), "permissions": permissions})
    return {"class_id": label, "confuser_id": other,
            "flags": {"top1": top1, "margin": float(contrast[0]), "caution_reasons": caution,
                      "caution": bool(caution_active),
                      "all_scores_uninformative": uninformative,
                      "uninformative_reason": ("no_candidate_regions" if not descriptors else "all_below_floor")
                                              if uninformative else None},
            "target_before": float(target[0]), "confuser_before": float(cosines[0, other]), "regions": result}


def smoke_scoring(models, cfg, rgb):
    import json
    import os
    from pathlib import Path
    from geocera.artifacts import open_artifact, read_records
    from geocera.data.ui_mask import Layout, ui_pixels
    from geocera.models.streetclip import StreetCLIP

    labels = json.loads(Path(os.environ["GEOCERA_SHARED_LABELS"]).read_text())
    layout_ref = open_artifact(Path(os.environ["GEOCERA_SHARED_UI_LAYOUT"]), "ui_layout")
    layout_record, = read_records(layout_ref)
    height, width = rgb.shape[:2]
    excluded = ui_pixels(Layout.from_record(layout_record), width, height).locked
    model = StreetCLIP(models, cfg, labels)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[20:80, 40:200] = True
    mask &= ~excluded
    desc = [{"region_id": "fixture", "semantic_label": "road", "too_small": False}]
    cosine, records = collect_cosines(model, rgb, desc, [mask], "fixture", cfg["root_seed"], cfg["evidence"],
                                      4, excluded)
    score = derive_evidence(cosine, records, 0, {"confuser_id": 1, "weak_flag": False}, cfg["evidence"])
    return {"classes": cosine.shape[1], "controls": len(records[0]["controls"]),
            "regional_rows": len(score["regions"]), "ui_layout_sha256": layout_ref.sha256, "score": score}
