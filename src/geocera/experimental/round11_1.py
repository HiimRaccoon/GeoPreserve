"""Experimental Phase 5 Round 11.1 — Stage 1 Segmentation Coverage,
Failure Attribution & Counterfactual Recoverability Audit.

Strictly read-only on Stage 0, Stage 1-2 shared caches, and Round 11.0 artifacts.
ZERO new generative, embedding, or segmentation model inferences.
Does NOT modify core pipeline, configs/base.json, configs/r42.json, or Hard Keep.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    label as nd_label,
    sobel,
)

from geocera.evidence.regions import EDITABLE, LIGHT, PRIOR_ORDER, ROADS, SKY, permission_ceiling
from geocera.experimental.round11_0 import (
    decompose_keep_masks,
    geo_feather_radius,
    source_level_summary,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.models.segmentation import box_mask
from geocera.randomness import child_seed

R11_1_ALGORITHM_VERSION = "round11-1-v1"

E2_UNSEG_CAUSE_ORDER = (
    "unseg_internal_hole_editable",
    "unseg_inside_editable_box_outside_mask",
    "unseg_inside_noneditable_box_outside_mask",
    "unseg_scene_box_only",
    "unseg_outside_all_boxes",
)

E3_CATEGORIES = (
    "sky_cloud",
    "road_asphalt",
    "sidewalk_pavement",
    "building_house_storefront",
    "wall_fence",
    "tree_vegetation",
    "mountain_rock_soil",
    "grass_field",
    "water",
    "vehicle_person",
    "sign_text_marking_geo",
    "indoor_surface",
    "other_ambiguous",
)

# Exact semantic ceiling groups used in E6
E3_CONSERVATIVE_TO_LABEL = {
    "sky_cloud": "sky",
    "road_asphalt": "road",
    "sidewalk_pavement": "sidewalk",
    "building_house_storefront": "building",
    "tree_vegetation": "tree",
}
E3_OPTIMISTIC_EXTRA_LIGHT = frozenset({"wall_fence", "grass_field"})
E3_SEMANTIC_KEEP = frozenset({"mountain_rock_soil", "water"})
E3_ABSOLUTE_KEEP = frozenset({"vehicle_person", "sign_text_marking_geo", "indoor_surface", "other_ambiguous"})


def load_round11_1_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _disk_struct(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= (r * r)


def _boundary_length_px(mask: np.ndarray) -> int:
    """Count exact 4-connected perimeter edge transitions (exact pixel-grid boundary length)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    horiz = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    vert = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    return int(horiz + vert)


# ---------------------------------------------------------------------------
# E5 — Deterministic Taxonomy & Compound-Label Remapping (No Slot Hardcoding)
# ---------------------------------------------------------------------------


def classify_stage1_phrase(tier: str, label: str, tax_cfg: dict[str, Any]) -> dict[str, Any]:
    """Deterministic taxonomy analysis & counterfactual policy check for a Stage 1 label.

    Rules:
      - Never uses slot_id, country, or manual per-image overrides.
      - Known exact labels retain their exact core GeoCERA policy.
      - Unknown labels (`unknown:<phrase>`) are parsed into known vocabulary terms:
        * S1 (synonym normalization): exact deterministic synonym map (e.g. `text -> written text`).
        * S2 (compound resolution): only merges when >=2 known terms match AND all matched terms
          share a compatible editable policy group (e.g. all in LIGHT -> LIGHT). If any component
          is T1 / person_vehicle / semantic_keep or tiers conflict, strictest policy (KEEP) wins!
    """
    raw_lbl = str(label)
    t = str(tier)
    light_set = set(tax_cfg["known_editable_light"])
    road_set = set(tax_cfg["known_editable_road"])
    sky_set = set(tax_cfg["known_editable_sky"])
    sem_keep_set = set(tax_cfg["known_semantic_keep"])
    pv_set = set(tax_cfg["known_person_vehicle"])
    t1_set = set(tax_cfg["known_t1"])
    syn_map = dict(tax_cfg.get("synonym_map_deterministic", {}))

    if t == "scene":
        return {
            "tier": t,
            "raw_label": raw_lbl,
            "is_unknown": raw_lbl.startswith("unknown:"),
            "phrase_kind": "scene_diagnostic",
            "matched_terms": [],
            "s1_remapped_label": raw_lbl,
            "s1_recovers_editable": False,
            "s2_remapped_label": raw_lbl,
            "s2_policy_group": "scene_ignored",
            "s2_recovers_editable": False,
            "conflict_reason": "scene_tier_diagnostic_only",
        }

    if not raw_lbl.startswith("unknown:"):
        if t == "T1" or raw_lbl in t1_set:
            grp = "T1_keep"
        elif raw_lbl in pv_set:
            grp = "person_vehicle_keep"
        elif raw_lbl in sem_keep_set:
            grp = "semantic_keep"
        elif raw_lbl in light_set:
            grp = "editable_light"
        elif raw_lbl in road_set:
            grp = "editable_road"
        elif raw_lbl in sky_set:
            grp = "editable_sky"
        else:
            grp = "other_keep"
        return {
            "tier": t,
            "raw_label": raw_lbl,
            "is_unknown": False,
            "phrase_kind": "exact_prompt_match",
            "matched_terms": [raw_lbl],
            "s1_remapped_label": raw_lbl,
            "s1_recovers_editable": False,
            "s2_remapped_label": raw_lbl,
            "s2_policy_group": grp,
            "s2_recovers_editable": False,
            "conflict_reason": "none",
        }

    # Unknown label (`unknown:<phrase>`)
    body = raw_lbl[len("unknown:") :].strip()

    # S1: deterministic synonym normalization
    s1_label = syn_map.get(body, raw_lbl)
    s1_recovers = False
    if s1_label != raw_lbl and t in {"T2", "T3"} and s1_label in EDITABLE:
        s1_recovers = True

    # S2: scan known vocabulary terms in longest-first order without overlapping spans
    all_vocab = sorted(light_set | road_set | sky_set | sem_keep_set | pv_set | t1_set, key=len, reverse=True)
    matched: list[str] = []
    remaining = body
    for term in all_vocab:
        pat = r"\b" + re.escape(term) + r"\b"
        if re.search(pat, remaining):
            matched.append(term)
            remaining = re.sub(pat, " ", remaining)
    leftover = remaining.strip()

    # Safety-first policy resolution
    if t == "T1":
        # Any T1 unknown (e.g. `unknown:road` from road/lane marking prompt, `unknown:text`, `unknown:traffic sign street sign`)
        # MUST remain T1 KEEP under strictest-policy-wins!
        return {
            "tier": t,
            "raw_label": raw_lbl,
            "is_unknown": True,
            "phrase_kind": "t1_unknown_ambiguous" if body in road_set else "t1_unknown_synonym_or_compound",
            "matched_terms": sorted(matched),
            "s1_remapped_label": s1_label,
            "s1_recovers_editable": False,
            "s2_remapped_label": s1_label if s1_label != raw_lbl else raw_lbl,
            "s2_policy_group": "T1_keep",
            "s2_recovers_editable": False,
            "conflict_reason": "t1_tier_strictest_keep_wins",
        }

    # T2/T3 unknown compound check: require exact decomposition (no unexplained leftover words)
    # and all matched terms strictly inside the same editable safety group
    if matched and not leftover:
        mset = set(matched)
        if mset <= light_set:
            return {
                "tier": t,
                "raw_label": raw_lbl,
                "is_unknown": True,
                "phrase_kind": "t2_compound_compatible_light",
                "matched_terms": sorted(matched),
                "s1_remapped_label": s1_label,
                "s1_recovers_editable": s1_recovers,
                "s2_remapped_label": sorted(matched)[0],  # canonical LIGHT label (same policy across A/B/C/D)
                "s2_policy_group": "editable_light",
                "s2_recovers_editable": True,
                "conflict_reason": "compatible_same_light_policy",
            }
        if mset <= road_set:
            return {
                "tier": t,
                "raw_label": raw_lbl,
                "is_unknown": True,
                "phrase_kind": "t2_compound_compatible_road",
                "matched_terms": sorted(matched),
                "s1_remapped_label": s1_label,
                "s1_recovers_editable": s1_recovers,
                "s2_remapped_label": sorted(matched)[0],
                "s2_policy_group": "editable_road",
                "s2_recovers_editable": True,
                "conflict_reason": "compatible_same_road_policy",
            }
        if mset <= sky_set:
            return {
                "tier": t,
                "raw_label": raw_lbl,
                "is_unknown": True,
                "phrase_kind": "t3_compound_compatible_sky",
                "matched_terms": sorted(matched),
                "s1_remapped_label": s1_label,
                "s1_recovers_editable": s1_recovers,
                "s2_remapped_label": sorted(matched)[0],
                "s2_policy_group": "editable_sky",
                "s2_recovers_editable": True,
                "conflict_reason": "compatible_same_sky_policy",
            }
        # Conflicting groups (e.g. car + building or road + soil) -> strictest wins (KEEP)
        return {
            "tier": t,
            "raw_label": raw_lbl,
            "is_unknown": True,
            "phrase_kind": "t23_compound_policy_conflict",
            "matched_terms": sorted(matched),
            "s1_remapped_label": s1_label,
            "s1_recovers_editable": False,
            "s2_remapped_label": raw_lbl,
            "s2_policy_group": "conflict_keep",
            "s2_recovers_editable": False,
            "conflict_reason": "mixed_policy_strictest_keep_wins",
        }

    return {
        "tier": t,
        "raw_label": raw_lbl,
        "is_unknown": True,
        "phrase_kind": "unmapped_unknown",
        "matched_terms": sorted(matched),
        "s1_remapped_label": s1_label,
        "s1_recovers_editable": False,
        "s2_remapped_label": raw_lbl,
        "s2_policy_group": "unmapped_keep",
        "s2_recovers_editable": False,
        "conflict_reason": "unrecognized_tokens_keep",
    }


# ---------------------------------------------------------------------------
# E2 — Exact Pixel-Level Coverage & Unsegmented Failure Attribution
# ---------------------------------------------------------------------------


def analyze_slot_coverage_and_failures(
    caps: np.ndarray,
    ui_mask: np.ndarray,
    prot_seg: np.ndarray,
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    condition: str,
    tax_cfg: dict[str, Any],
    *,
    method: str = "B3",
) -> dict[str, Any]:
    """Bit-exact K/L/R + Stage 1 failure attribution over Non-UI and K_hard_unsegmented.

    Separates:
      1. Exact E1 decomposition (re-verified bit-exact against Round 11.0).
      2. Exact 5-way disjoint decomposition of K_hard_unsegmented + raw overlapping causes.
      3. T1 raw vs T1 dilation-only attribution, Stage 2 too_small attribution, and
         S1/S2 taxonomy-recoverable masks (excluding K_absolute).
    """
    h, w = caps.shape
    ui = np.asarray(ui_mask, dtype=bool)
    non_ui = ~ui
    p_seg = np.asarray(prot_seg, dtype=bool)

    e1 = decompose_keep_masks(caps, ui, p_seg, s1_rows, s1_masks, s2_rows, s2_masks, condition, method)
    assert e1["reconstructs_k_bit_exact"], "Bit-exact K reconstruction failed!"

    unseg = e1["disjoint_masks"]["K_hard_unsegmented"]

    # Build raw Stage 1 masks & boxes by category (excluding tier=='scene' for T1/T2/T3)
    t1_raw_union = np.zeros((h, w), dtype=bool)
    t1_unknown_road_raw = np.zeros((h, w), dtype=bool)
    editable_mask_union = np.zeros((h, w), dtype=bool)
    editable_box_union = np.zeros((h, w), dtype=bool)
    editable_hole_union = np.zeros((h, w), dtype=bool)
    noneditable_t123_box_union = np.zeros((h, w), dtype=bool)
    scene_box_union = np.zeros((h, w), dtype=bool)

    s1_recov_mask = np.zeros((h, w), dtype=bool)
    s2_recov_light_mask = np.zeros((h, w), dtype=bool)
    s2_recov_road_mask = np.zeros((h, w), dtype=bool)
    s2_recov_sky_mask = np.zeros((h, w), dtype=bool)

    for i, row in enumerate(s1_rows):
        tier = str(row["tier"])
        lbl = str(row["semantic_label"])
        m = np.asarray(s1_masks[i], dtype=bool)
        b = box_mask(row["box_xyxy"], (h, w))

        if tier == "scene":
            scene_box_union |= b
            continue

        if tier == "T1":
            t1_raw_union |= m
            if lbl == "unknown:road":
                t1_unknown_road_raw |= m
            noneditable_t123_box_union |= b
        elif lbl in EDITABLE:
            editable_mask_union |= m
            editable_box_union |= b
            if m.any():
                filled = binary_fill_holes(m)
                editable_hole_union |= (filled & (~m))
        else:
            noneditable_t123_box_union |= b
            pinfo = classify_stage1_phrase(tier, lbl, tax_cfg)
            if pinfo["s1_recovers_editable"]:
                s1_recov_mask |= m
            if pinfo["s2_recovers_editable"]:
                if pinfo["s2_policy_group"] == "editable_light":
                    s2_recov_light_mask |= m
                elif pinfo["s2_policy_group"] == "editable_road":
                    s2_recov_road_mask |= m
                elif pinfo["s2_policy_group"] == "editable_sky":
                    s2_recov_sky_mask |= m

    # T1 raw vs T1 dilation-only inside K_hard_t1
    k_t1 = e1["disjoint_masks"]["K_hard_t1"]
    k_t1_raw = k_t1 & t1_raw_union
    k_t1_dilation_only = k_t1 & (~t1_raw_union)

    # Stage 2 too_small regions (note: in B3, too_small gets capped at light_only or keep depending on semantic/caution)
    s2_too_small_union = np.zeros((h, w), dtype=bool)
    s2_too_small_in_k = np.zeros((h, w), dtype=bool)
    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        if bool(r2.get("too_small")):
            mb = np.asarray(m2, dtype=bool)
            s2_too_small_union |= mb
            if r2["permissions"][condition][method] == "keep":
                s2_too_small_in_k |= mb

    # Raw overlapping causes inside K_hard_unsegmented
    raw_unseg = {
        "raw_unseg_in_editable_hole": unseg & editable_hole_union,
        "raw_unseg_in_editable_box": unseg & editable_box_union,
        "raw_unseg_in_noneditable_t123_box": unseg & noneditable_t123_box_union,
        "raw_unseg_in_scene_box": unseg & scene_box_union,
        "raw_unseg_outside_t123_boxes": unseg & (~editable_box_union) & (~noneditable_t123_box_union),
        "raw_unseg_outside_all_boxes": unseg & (~editable_box_union) & (~noneditable_t123_box_union) & (~scene_box_union),
    }

    # Exact 5-way disjoint decomposition of K_hard_unsegmented
    unseg_disjoint: dict[str, np.ndarray] = {}
    assigned = np.zeros((h, w), dtype=bool)
    ordered_raw = [
        ("unseg_internal_hole_editable", raw_unseg["raw_unseg_in_editable_hole"]),
        ("unseg_inside_editable_box_outside_mask", raw_unseg["raw_unseg_in_editable_box"]),
        ("unseg_inside_noneditable_box_outside_mask", raw_unseg["raw_unseg_in_noneditable_t123_box"]),
        ("unseg_scene_box_only", raw_unseg["raw_unseg_in_scene_box"]),
    ]
    for cname, cmask in ordered_raw:
        part = unseg & (~assigned) & cmask
        unseg_disjoint[cname] = part
        assigned |= part
    unseg_disjoint["unseg_outside_all_boxes"] = unseg & (~assigned)
    assigned |= unseg_disjoint["unseg_outside_all_boxes"]

    reconstructs_unseg = bool(np.array_equal(assigned, unseg)) and (
        sum(int(unseg_disjoint[c].sum()) for c in E2_UNSEG_CAUSE_ORDER) == int(unseg.sum())
    )

    # K_absolute base (known protected/hard pixels that MUST NEVER be recovered)
    k_absolute_known = (
        ui
        | p_seg
        | e1["disjoint_masks"]["K_hard_t1"]
        | e1["disjoint_masks"]["K_hard_person_vehicle"]
    )

    # S1/S2 counterfactual recoverable masks (strictly inside K \ K_absolute and not already L/R!)
    currently_editable = (caps == CAP_LIGHT) | (caps == INPAINT)
    s1_recov_clean = s1_recov_mask & (~k_absolute_known) & (~currently_editable)
    s2_recov_light_clean = s2_recov_light_mask & (~k_absolute_known) & (~currently_editable) & (~e1["k_semantic"])
    s2_recov_road_clean = s2_recov_road_mask & (~k_absolute_known) & (~currently_editable) & (~e1["k_semantic"]) & (~s2_recov_light_clean)
    s2_recov_sky_clean = s2_recov_sky_mask & (~k_absolute_known) & (~currently_editable) & (~e1["k_semantic"]) & (~s2_recov_light_clean) & (~s2_recov_road_clean)
    s2_recov_total = s2_recov_light_clean | s2_recov_road_clean | s2_recov_sky_clean

    # Compact failure-attribution code map for visualization (0=R, 1=L, 2=K_safety[UI/T1/Veh/Sem/XAI],
    # 3=K_taxonomy[unknown], 4=Unseg_hole, 5=Unseg_in_edit_box, 6=Unseg_in_other_box, 7=Unseg_no_box)
    attr_map = np.zeros((h, w), dtype=np.uint8)
    attr_map[caps == CAP_LIGHT] = 1
    attr_map[
        e1["disjoint_masks"]["K_hard_ui"]
        | e1["disjoint_masks"]["K_hard_t1"]
        | e1["disjoint_masks"]["K_hard_person_vehicle"]
        | e1["disjoint_masks"]["K_hard_missing_evidence"]
        | e1["k_semantic"]
        | e1["k_xai"]
    ] = 2
    attr_map[e1["disjoint_masks"]["K_hard_unknown_empty"]] = 3
    attr_map[unseg_disjoint["unseg_internal_hole_editable"]] = 4
    attr_map[unseg_disjoint["unseg_inside_editable_box_outside_mask"]] = 5
    attr_map[unseg_disjoint["unseg_inside_noneditable_box_outside_mask"]] = 6
    attr_map[unseg_disjoint["unseg_scene_box_only"] | unseg_disjoint["unseg_outside_all_boxes"]] = 7

    return {
        "e1": e1,
        "non_ui_px": int(non_ui.sum()),
        "unseg_mask": unseg,
        "unseg_px": int(unseg.sum()),
        "unseg_disjoint": unseg_disjoint,
        "unseg_disjoint_px": {c: int(unseg_disjoint[c].sum()) for c in E2_UNSEG_CAUSE_ORDER},
        "raw_unseg_px": {k: int(v.sum()) for k, v in raw_unseg.items()},
        "reconstructs_unseg_bit_exact": reconstructs_unseg,
        "t1_raw_px": int(k_t1_raw.sum()),
        "t1_dilation_only_px": int(k_t1_dilation_only.sum()),
        "t1_unknown_road_raw_px": int((k_t1 & t1_unknown_road_raw).sum()),
        "s2_too_small_px": int(s2_too_small_union.sum()),
        "s2_too_small_in_k_px": int(s2_too_small_in_k.sum()),
        "k_absolute_known": k_absolute_known,
        "s1_recov_mask": s1_recov_clean,
        "s2_recov_mask": s2_recov_total,
        "s2_recov_light_mask": s2_recov_light_clean,
        "s2_recov_road_mask": s2_recov_road_clean,
        "s2_recov_sky_mask": s2_recov_sky_clean,
        "attr_map": attr_map,
    }


# ---------------------------------------------------------------------------
# E4 — Mask Quality, Fragmentation, Hole Classification & Morphology Audit
# ---------------------------------------------------------------------------


def audit_mask_quality_and_holes(
    s1_rows: list[dict[str, Any]],
    s1_masks: np.ndarray,
    s2_rows: list[dict[str, Any]],
    s2_masks: np.ndarray,
    ui_mask: np.ndarray,
    prot_seg: np.ndarray,
    caps: np.ndarray,
    condition: str,
    base_seg_cfg: dict[str, Any],
    e4_cfg: dict[str, Any],
    *,
    method: str = "B3",
) -> dict[str, Any]:
    """Audit every non-scene Stage 1 mask for fragmentation, holes, area losses, and morphology sensitivity.

    Does NOT alter official masks. Morphology closing is strictly diagnostic and NEVER crosses
    T1, UI, or person/vehicle masks.
    """
    h, w = ui_mask.shape
    ui = np.asarray(ui_mask, dtype=bool)
    p_seg = np.asarray(prot_seg, dtype=bool)
    non_ui_px = max(int(np.count_nonzero(~ui)), 1)
    r_geo = geo_feather_radius((h, w), base_seg_cfg)
    mults = [int(x) for x in e4_cfg["morphology_multipliers"]]
    hole_small_max = int(e4_cfg["hole_small_max_px"])
    maj_thr = float(e4_cfg["hole_overlap_majority_threshold"])

    # Precompute reference unions for hole classification & overlap checks
    t1_raw = np.zeros((h, w), dtype=bool)
    pv_union = np.zeros((h, w), dtype=bool)
    all_non_scene_union = np.zeros((h, w), dtype=bool)
    non_scene_count = np.zeros((h, w), dtype=np.int16)

    # Also build Stage 1 blocked & lower-priority masks matching core scoring_regions()
    blocked_non_t1 = ui.copy()
    lower = {rank: np.zeros((h, w), dtype=bool) for rank in (1, 2, 3)}
    for i, row in enumerate(s1_rows):
        if row["tier"] == "scene":
            continue
        m = np.asarray(s1_masks[i], dtype=bool)
        all_non_scene_union |= m
        non_scene_count += m.astype(np.int16)
        lbl = str(row["semantic_label"])
        if row["tier"] == "T1":
            t1_raw |= m
        elif lbl in {"car", "bus", "truck", "motorcycle", "pedestrian"}:
            pv_union |= m
            blocked_non_t1 |= m
        elif lbl not in EDITABLE or not m.any():
            blocked_non_t1 |= m if m.any() else box_mask(row["box_xyxy"], (h, w))
        else:
            pr = PRIOR_ORDER.get(lbl)
            if pr:
                for rk in range(pr + 1, 4):
                    lower[rk] |= m

    hard_protect_for_holes = ui | p_seg | t1_raw | pv_union

    # Map parent_region_id -> Stage 2 masks & permissions
    s2_by_parent: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for r2, m2 in zip(s2_rows, s2_masks, strict=True):
        s2_by_parent.setdefault(str(r2["parent_region_id"]), []).append((r2, np.asarray(m2, dtype=bool)))

    mask_records: list[dict[str, Any]] = []
    hole_records: list[dict[str, Any]] = []
    hole_overlay_map = np.zeros((h, w), dtype=np.uint8)
    # 1=protected_object, 2=other_semantic_occluder, 3=suspected_sam2_miss, 4=uncertain
    verified_miss_holes_light = np.zeros((h, w), dtype=bool)
    verified_miss_holes_road = np.zeros((h, w), dtype=bool)
    verified_miss_holes_sky = np.zeros((h, w), dtype=bool)
    morph_gain_by_mult = {m_k: 0 for m_k in mults}

    for i, row in enumerate(s1_rows):
        if row["tier"] == "scene":
            continue
        rid = str(row["region_id"])
        tier = str(row["tier"])
        lbl = str(row["semantic_label"])
        m = np.asarray(s1_masks[i], dtype=bool)
        area = int(m.sum())
        bx = box_mask(row["box_xyxy"], (h, w))
        bx_area = max(int(bx.sum()), 1)

        if area == 0:
            cc_cnt, largest_ratio, perim, compact = 0, 0.0, 0, 0.0
            hole_cnt, hole_tot_px, hole_med, hole_max = 0, 0, 0.0, 0
        else:
            cc_lbl, cc_cnt = nd_label(m)
            cc_sizes = np.bincount(cc_lbl.ravel())[1:]
            largest_ratio = float(cc_sizes.max()) / float(area) if cc_sizes.size else 0.0
            perim = _boundary_length_px(m)
            compact = float(4.0 * math.pi * area) / float(max(perim * perim, 1))

            filled = binary_fill_holes(m)
            holes_m = filled & (~m)
            if holes_m.any():
                h_lbl, hole_cnt = nd_label(holes_m)
                h_sizes = np.bincount(h_lbl.ravel())[1:]
                hole_tot_px = int(h_sizes.sum())
                hole_med = float(np.median(h_sizes))
                hole_max = int(h_sizes.max())

                # Detailed hole taxonomy on EDITABLE T2/T3 masks!
                if tier in {"T2", "T3"} and lbl in EDITABLE:
                    other_sem = (non_scene_count > 0) & (~hard_protect_for_holes) & (~m)
                    # Vectorized per-hole overlap counts using bincount (fast!)
                    h_flat = h_lbl.ravel()
                    prot_cnt = np.bincount(h_flat, weights=hard_protect_for_holes.ravel().astype(np.int32), minlength=hole_cnt + 1)
                    osem_cnt = np.bincount(h_flat, weights=other_sem.ravel().astype(np.int32), minlength=hole_cnt + 1)

                    for hj in range(1, hole_cnt + 1):
                        ha = int(h_sizes[hj - 1])
                        pf = float(prot_cnt[hj]) / float(ha)
                        of = float(osem_cnt[hj]) / float(ha)
                        if pf >= maj_thr:
                            h_cat = "hole_protected_object"
                            h_code = 1
                        elif of >= maj_thr:
                            h_cat = "hole_other_semantic_occluder"
                            h_code = 2
                        elif pf == 0.0 and of < maj_thr and ha <= hole_small_max:
                            h_cat = "hole_suspected_sam2_miss"
                            h_code = 3
                        else:
                            h_cat = "hole_uncertain"
                            h_code = 4

                        hole_records.append({
                            "parent_region_id": rid,
                            "semantic_label": lbl,
                            "hole_index": hj,
                            "hole_px": ha,
                            "protected_overlap_frac": pf,
                            "other_semantic_overlap_frac": of,
                            "hole_category": h_cat,
                        })
                        if h_code in (1, 2, 3, 4):
                            hm_j = (h_lbl == hj)
                            hole_overlay_map = np.where(hm_j, np.maximum(hole_overlay_map, h_code), hole_overlay_map)
                            if h_cat == "hole_suspected_sam2_miss":
                                clean_h = hm_j & (~hard_protect_for_holes) & (caps == KEEP)
                                if lbl in LIGHT:
                                    verified_miss_holes_light |= clean_h
                                elif lbl in ROADS:
                                    verified_miss_holes_road |= clean_h
                                elif lbl in SKY:
                                    verified_miss_holes_sky |= clean_h
            else:
                hole_cnt, hole_tot_px, hole_med, hole_max = 0, 0, 0.0, 0

        # Overlaps & pipeline area losses
        ov_t1_raw = int(np.count_nonzero(m & t1_raw))
        ov_t1_dil = int(np.count_nonzero(m & p_seg))
        ov_ui = int(np.count_nonzero(m & ui))
        ov_other = int(np.count_nonzero(m & (non_scene_count > 1)))

        loss_prot_dil = int(np.count_nonzero(m & (p_seg & (~t1_raw) & (~ui)))) if tier != "T1" else 0
        if tier in {"T2", "T3"} and lbl in EDITABLE:
            pr = PRIOR_ORDER[lbl]
            loss_conflict = int(np.count_nonzero(m & (~(p_seg | blocked_non_t1)) & lower[pr]))
            s2_list = s2_by_parent.get(rid, [])
            s2_keep_px = 0
            s2_small_px = 0
            for r2, m2 in s2_list:
                if bool(r2.get("too_small")):
                    s2_small_px += int(m2.sum())
                if r2["permissions"][condition][method] == "keep":
                    s2_keep_px += int(m2.sum())
        else:
            loss_conflict = 0
            s2_keep_px = 0
            s2_small_px = 0

        # Diagnostic morphology closing sensitivity on editable masks (NEVER crossing hard_protect_for_holes!)
        morph_added: dict[str, int] = {}
        if tier in {"T2", "T3"} and lbl in EDITABLE and area > 0:
            ys, xs = np.nonzero(m)
            pad = max(mults) * r_geo + 2
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
            m_sub = m[y0:y1, x0:x1]
            forb_sub = hard_protect_for_holes[y0:y1, x0:x1]
            for mult in mults:
                rad = mult * r_geo
                closed = binary_closing(m_sub, structure=_disk_struct(rad))
                added = int(np.count_nonzero(closed & (~m_sub) & (~forb_sub)))
                morph_added[f"morph_close_r{mult}x_added_px"] = added
                morph_gain_by_mult[mult] += added
        else:
            for mult in mults:
                morph_added[f"morph_close_r{mult}x_added_px"] = 0

        is_abn_frag = (cc_cnt >= int(e4_cfg["abnormal_cc_count_threshold"])) or (
            area > 0 and largest_ratio < float(e4_cfg["abnormal_largest_cc_ratio_threshold"])
        )

        mask_records.append({
            "region_id": rid,
            "tier": tier,
            "semantic_label": lbl,
            "detector_score": float(row["detector_score"]),
            "empty_mask_action": str(row["empty_mask_action"]),
            "area_px": area,
            "area_frac_non_ui": float(area) / float(non_ui_px),
            "cc_count": int(cc_cnt),
            "largest_cc_ratio": largest_ratio,
            "is_abnormal_fragmentation": is_abn_frag,
            "hole_count": int(hole_cnt),
            "total_hole_px": int(hole_tot_px),
            "hole_size_median": hole_med,
            "hole_size_max": int(hole_max),
            "boundary_length_px": int(perim),
            "compactness": compact,
            "bbox_occupancy": float(area) / float(bx_area),
            "overlap_t1_raw_px": ov_t1_raw,
            "overlap_t1_dilated_px": ov_t1_dil,
            "overlap_ui_px": ov_ui,
            "overlap_other_sem_px": ov_other,
            "loss_protected_dilation_px": loss_prot_dil,
            "loss_conflict_priority_px": loss_conflict,
            "loss_s2_too_small_px": s2_small_px,
            "loss_s2_xai_keep_px": s2_keep_px,
            **morph_added,
        })

    # Make verified_miss_holes disjoint across LIGHT -> ROAD -> SKY
    vmh_light = verified_miss_holes_light
    vmh_road = verified_miss_holes_road & (~vmh_light)
    vmh_sky = verified_miss_holes_sky & (~vmh_light) & (~vmh_road)
    vmh_total = vmh_light | vmh_road | vmh_sky

    return {
        "r_geo_px": int(r_geo),
        "mask_records": mask_records,
        "hole_records": hole_records,
        "hole_overlay_map": hole_overlay_map,
        "verified_miss_holes_mask": vmh_total,
        "verified_miss_holes_light_mask": vmh_light,
        "verified_miss_holes_road_mask": vmh_road,
        "verified_miss_holes_sky_mask": vmh_sky,
        "morph_gain_by_mult": morph_gain_by_mult,
    }


# ---------------------------------------------------------------------------
# E3 — Stratified Spatial Point Sampling & Horvitz-Thompson Estimation
# ---------------------------------------------------------------------------


def sample_unsegmented_stratified_points(
    unseg_mask: np.ndarray,
    sample_id: str,
    source_id: str,
    e3_cfg: dict[str, Any],
    *,
    root_seed: int = 42,
) -> dict[str, Any]:
    """Deterministically sample N stratified points from `K_hard_unsegmented` (large vs small CCs).

    Guarantees exact Horvitz-Thompson inclusion weights w_h = |U_h| / |U| and full reproducibility.
    """
    u = np.asarray(unseg_mask, dtype=bool)
    u_px = int(u.sum())
    n_total = int(e3_cfg["points_per_slot"])
    large_min = int(e3_cfg["large_stratum_min_px"])
    n_large_target = int(e3_cfg["large_stratum_points"])
    n_small_target = int(e3_cfg["small_stratum_points"])

    if u_px == 0:
        return {
            "unseg_px": 0,
            "large_px": 0,
            "small_px": 0,
            "n_large_cc": 0,
            "n_small_cc": 0,
            "n_sampled_large": 0,
            "n_sampled_small": 0,
            "components": [],
            "points": [],
        }

    cc_lbl, cc_cnt = nd_label(u)
    cc_sizes = np.bincount(cc_lbl.ravel())[1:]
    large_ids = [idx + 1 for idx, sz in enumerate(cc_sizes) if int(sz) >= large_min]
    small_ids = [idx + 1 for idx, sz in enumerate(cc_sizes) if int(sz) < large_min]

    # Build top connected component catalog (for E3 linked component audit)
    comp_rows: list[dict[str, Any]] = []
    # Fast bbox extraction for largest components (up to top 25 by area)
    order_cc = np.argsort(-cc_sizes)
    for rank_i, c0 in enumerate(order_cc[:25]):
        cid = int(c0) + 1
        sz = int(cc_sizes[c0])
        ys, xs = np.nonzero(cc_lbl == cid)
        comp_rows.append({
            "sample_id": sample_id,
            "component_id": cid,
            "rank_by_area": rank_i + 1,
            "stratum": "large" if sz >= large_min else "small",
            "area_px": sz,
            "frac_of_unseg": float(sz) / float(u_px),
            "bbox_x0": int(xs.min()),
            "bbox_y0": int(ys.min()),
            "bbox_x1": int(xs.max()) + 1,
            "bbox_y1": int(ys.max()) + 1,
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
        })

    large_mask = np.isin(cc_lbl, large_ids) if large_ids else np.zeros_like(u)
    small_mask = u & (~large_mask)
    large_px = int(large_mask.sum())
    small_px = int(small_mask.sum())

    if large_px > 0 and small_px > 0:
        n_l = min(n_large_target, large_px)
        n_s = min(n_small_target, small_px)
        # Reallocate shortfall if one stratum has very few pixels
        rem = n_total - (n_l + n_s)
        if rem > 0 and large_px > n_l:
            add = min(rem, large_px - n_l)
            n_l += add
            rem -= add
        if rem > 0 and small_px > n_s:
            n_s += min(rem, small_px - n_s)
    elif large_px > 0:
        n_l = min(n_total, large_px)
        n_s = 0
    else:
        n_l = 0
        n_s = min(n_total, small_px)

    seed = child_seed(int(root_seed), str(e3_cfg["seed_stream"]), [sample_id, source_id])
    rng = np.random.default_rng(seed)

    points: list[dict[str, Any]] = []
    pt_idx = 1
    for stratum_name, smask, n_draw, s_px in [
        ("large", large_mask, n_l, large_px),
        ("small", small_mask, n_s, small_px),
    ]:
        if n_draw <= 0 or s_px <= 0:
            continue
        ys, xs = np.nonzero(smask)
        chosen = np.sort(rng.choice(s_px, size=n_draw, replace=False))
        w_stratum = float(s_px) / float(u_px)
        px_weight = float(s_px) / float(n_draw)
        for ci in chosen:
            y, x = int(ys[ci]), int(xs[ci])
            cid = int(cc_lbl[y, x])
            points.append({
                "sample_id": sample_id,
                "point_index": pt_idx,
                "stratum": stratum_name,
                "x": x,
                "y": y,
                "component_id": cid,
                "component_area_px": int(cc_sizes[cid - 1]),
                "stratum_total_px": s_px,
                "stratum_n_sampled": int(n_draw),
                "stratum_weight": w_stratum,
                "point_pixel_weight": px_weight,
            })
            pt_idx += 1

    return {
        "unseg_px": u_px,
        "large_px": large_px,
        "small_px": small_px,
        "n_large_cc": len(large_ids),
        "n_small_cc": len(small_ids),
        "n_sampled_large": n_l,
        "n_sampled_small": n_s,
        "components": comp_rows,
        "points": points,
    }


def estimate_e3_horvitz_thompson(
    point_annotations: list[dict[str, Any]],
    slot_info: dict[str, dict[str, Any]],
    *,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Exact Horvitz-Thompson stratified estimation per slot + source-cluster bootstrap CI & LOSO.

    Also computes within-slot finite-population stratified sampling SE (variance propagation)
    and never treats individual points as independent samples across slots.
    """
    by_sid: dict[str, list[dict[str, Any]]] = {}
    for row in point_annotations:
        cat = str(row["category"])
        if cat not in E3_CATEGORIES:
            raise ValueError(f"Unknown E3 category: {cat}")
        by_sid.setdefault(str(row["sample_id"]), []).append(row)

    sids = sorted(slot_info.keys())
    per_slot_est: list[dict[str, Any]] = []
    # Matrix [n_slots, n_cats] of estimated pixels & within-slot variances
    est_px_mat = np.zeros((len(sids), len(E3_CATEGORIES)), dtype=np.float64)
    var_px_mat = np.zeros((len(sids), len(E3_CATEGORIES)), dtype=np.float64)
    non_ui_vec = np.zeros(len(sids), dtype=np.float64)
    unseg_vec = np.zeros(len(sids), dtype=np.float64)

    for si, sid in enumerate(sids):
        info = slot_info[sid]
        nui_px = float(info["non_ui_px"])
        u_px = float(info["unseg_px"])
        non_ui_vec[si] = nui_px
        unseg_vec[si] = u_px
        pts = by_sid.get(sid, [])

        # Group by stratum
        by_st: dict[str, list[dict[str, Any]]] = {}
        for p in pts:
            by_st.setdefault(str(p["stratum"]), []).append(p)

        slot_rec: dict[str, Any] = {
            "sample_id": sid,
            "condition": info["condition"],
            "group": info["group"],
            "non_ui_px": int(nui_px),
            "unseg_px": int(u_px),
            "n_points_reviewed": len(pts),
        }
        for ci, cat in enumerate(E3_CATEGORIES):
            est_px = 0.0
            var_px = 0.0
            for st_name, st_pts in by_st.items():
                n_h = len(st_pts)
                N_h = float(st_pts[0]["stratum_total_px"])
                if n_h == 0 or N_h <= 0:
                    continue
                k_h = sum(1 for p in st_pts if p["category"] == cat)
                p_h = float(k_h) / float(n_h)
                est_px += N_h * p_h
                if n_h > 1:
                    fpc = max(0.0, 1.0 - n_h / N_h)
                    var_px += (N_h * N_h) * fpc * (p_h * (1.0 - p_h)) / float(n_h - 1)
            est_px_mat[si, ci] = est_px
            var_px_mat[si, ci] = var_px
            slot_rec[f"{cat}_est_px"] = est_px
            slot_rec[f"{cat}_est_non_ui_frac"] = est_px / max(nui_px, 1.0)
            slot_rec[f"{cat}_est_unseg_frac"] = est_px / max(u_px, 1.0) if u_px > 0 else 0.0
            slot_rec[f"{cat}_within_se_px"] = math.sqrt(var_px)
        per_slot_est.append(slot_rec)

    # Aggregate across All, A/B/C/D, Tail/Medium using source-cluster bootstrap (10,000 resamples)
    rng = np.random.default_rng(int(bootstrap_seed))
    summary_rows: list[dict[str, Any]] = []
    scopes = [
        ("All", [i for i in range(len(sids))]),
        ("A", [i for i, s in enumerate(sids) if slot_info[s]["condition"] == "A"]),
        ("B", [i for i, s in enumerate(sids) if slot_info[s]["condition"] == "B"]),
        ("C", [i for i, s in enumerate(sids) if slot_info[s]["condition"] == "C"]),
        ("D", [i for i, s in enumerate(sids) if slot_info[s]["condition"] == "D"]),
        ("Tail", [i for i, s in enumerate(sids) if slot_info[s]["group"] == "Tail"]),
        ("Medium", [i for i, s in enumerate(sids) if slot_info[s]["group"] == "Medium"]),
    ]

    for scope_name, idxs in scopes:
        if not idxs:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        n_src = len(idxs)
        sub_est = est_px_mat[idx_arr]        # (n_src, C)
        sub_var = var_px_mat[idx_arr]        # (n_src, C)
        sub_nui = non_ui_vec[idx_arr]        # (n_src,)
        sub_unseg = unseg_vec[idx_arr]       # (n_src,)
        tot_nui = float(sub_nui.sum())
        tot_unseg = float(sub_unseg.sum())

        # Draw cluster bootstrap indices ONCE per scope for paired consistency across categories
        boot_idx = rng.integers(0, n_src, size=(int(bootstrap_resamples), n_src))

        for ci, cat in enumerate(E3_CATEGORIES):
            px_s = sub_est[:, ci]
            nui_f = px_s / np.maximum(sub_nui, 1.0)
            st = source_level_summary(nui_f)

            pooled_px = float(px_s.sum())
            pooled_nui_frac = pooled_px / max(tot_nui, 1.0)
            pooled_unseg_frac = pooled_px / max(tot_unseg, 1.0) if tot_unseg > 0 else 0.0
            within_se_nui = math.sqrt(float(sub_var[:, ci].sum())) / max(tot_nui, 1.0)

            # Cluster bootstrap over sources for macro mean & pooled ratio
            b_macro = nui_f[boot_idx].mean(axis=1)
            b_pool_num = px_s[boot_idx].sum(axis=1)
            b_pool_den = sub_nui[boot_idx].sum(axis=1)
            b_pool = b_pool_num / np.maximum(b_pool_den, 1.0)

            # LOSO sensitivity for macro mean
            if n_src > 1:
                loso_vals = [(float(nui_f.sum()) - float(nui_f[k])) / float(n_src - 1) for k in range(n_src)]
                loso_min, loso_max = min(loso_vals), max(loso_vals)
            else:
                loso_min = loso_max = float(st["mean"])

            # Count exact annotated points in scope
            pts_in_scope = [p for si in idxs for p in by_sid.get(sids[si], [])]
            n_pts_cat = sum(1 for p in pts_in_scope if p["category"] == cat)
            n_pts_tot = len(pts_in_scope)

            summary_rows.append({
                "scope": scope_name,
                "n_sources": n_src,
                "category": cat,
                "n_points_cat": n_pts_cat,
                "n_points_total": n_pts_tot,
                "pooled_est_px": pooled_px,
                "pooled_non_ui_frac": pooled_nui_frac,
                "pooled_unseg_frac": pooled_unseg_frac,
                "pooled_boot_ci95_low": float(np.quantile(b_pool, 0.025)),
                "pooled_boot_ci95_high": float(np.quantile(b_pool, 0.975)),
                "pooled_within_slot_se_non_ui": within_se_nui,
                "macro_non_ui_mean": st["mean"],
                "macro_non_ui_sd": st["sd"],
                "macro_non_ui_median": st["median"],
                "macro_non_ui_iqr": st["iqr"],
                "macro_boot_ci95_low": float(np.quantile(b_macro, 0.025)),
                "macro_boot_ci95_high": float(np.quantile(b_macro, 0.975)),
                "loso_macro_min": loso_min,
                "loso_macro_max": loso_max,
            })

    return {
        "per_slot": per_slot_est,
        "summary": summary_rows,
        "est_px_mat": est_px_mat,
        "var_px_mat": var_px_mat,
    }


# ---------------------------------------------------------------------------
# E6 — Counterfactual Recoverability Scenarios S0-S5 (Zero Double-Counting)
# ---------------------------------------------------------------------------


def compute_recoverability_scenarios(
    slot_meta: dict[str, dict[str, Any]],
    e2_records_by_sid: dict[str, dict[str, Any]],
    e3_per_slot_by_sid: dict[str, dict[str, Any]],
    *,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute exact non-overlapping counterfactual recoverability S0-S5 per slot & aggregated.

    Strict invariants:
      - Never double-counts overlaps between S1, S2, S3, and S4.
      - Strictly excludes K_absolute (UI, T1, person/vehicle, E3 absolute-keep classes).
      - Applies exact condition-specific semantic ceilings (A: road/sidewalk -> Light-only;
        B/C/D: road/sidewalk -> Inpaint; sky/cloud -> Inpaint; building/house/tree -> Light-only).
      - Explicitly distinguishes VERIFIED (S1, S2, S3) vs ESTIMATED (S4 conservative) vs
        OPTIMISTIC UPPER BOUND (S4 + wall/fence/grass) vs UNRECOVERABLE.
      - All recovered pixels are strictly tagged as `potentially_editable_pending_stage2_xai`
        (NEVER assuming u = 0!).
    """
    sids = sorted(slot_meta.keys())
    per_slot_rows: list[dict[str, Any]] = []

    for sid in sids:
        cond = str(slot_meta[sid]["condition"])
        grp = str(slot_meta[sid]["group"])
        r2 = e2_records_by_sid[sid]
        r3 = e3_per_slot_by_sid[sid]
        nui = float(r2["non_ui_px"])
        unseg_px = float(r2["unseg_px"])

        # S0: Current Stage 1 (already editable L and R)
        s0_l = float(r2["L_px"])
        s0_r = float(r2["R_px"])
        s0_tot = s0_l + s0_r

        # S1: Non-compound synonym normalization (verified exact)
        s1_px = float(r2["s1_recov_px"])

        # S2: Compound-label resolution (verified exact, disjoint from S0/S1/K_absolute)
        s2_l_px = float(r2["s2_recov_light_px"])
        s2_road_px = float(r2["s2_recov_road_px"])
        s2_sky_px = float(r2["s2_recov_sky_px"])
        if cond == "A":
            s2_ceil_l = s2_l_px + s2_road_px
            s2_ceil_r = s2_sky_px
        else:
            s2_ceil_l = s2_l_px
            s2_ceil_r = s2_road_px + s2_sky_px
        s2_tot = s2_ceil_l + s2_ceil_r

        # S3: Verified internal SAM2 holes strictly disjoint from S0, S1, S2, K_absolute
        s3_l_px = float(r2["s3_hole_light_px"])
        s3_road_px = float(r2["s3_hole_road_px"])
        s3_sky_px = float(r2["s3_hole_sky_px"])
        if cond == "A":
            s3_ceil_l = s3_l_px + s3_road_px
            s3_ceil_r = s3_sky_px
        else:
            s3_ceil_l = s3_l_px
            s3_ceil_r = s3_road_px + s3_sky_px
        s3_tot = s3_ceil_l + s3_ceil_r

        # S4: Unsegmented editable surfaces estimated from E3 Horvitz-Thompson.
        # CRITICAL: S3 verified holes inside `unseg` are already part of `K_hard_unsegmented`!
        # To guarantee ZERO double-counting in S5 = S1 U S2 U S3 U S4, compute the exact
        # fraction of `unseg` that is NOT in S3 (`non_s3_unseg_ratio = max(0, unseg - s3_in_unseg) / unseg`).
        s3_in_unseg = float(r2["s3_hole_in_unseg_px"])
        non_s3_scale = max(0.0, (unseg_px - s3_in_unseg) / max(unseg_px, 1.0)) if unseg_px > 0 else 0.0

        # Raw E3 estimates (full S4 standalone on unseg)
        e3_sky = float(r3["sky_cloud_est_px"])
        e3_road = float(r3["road_asphalt_est_px"])
        e3_sidewalk = float(r3["sidewalk_pavement_est_px"])
        e3_bldg = float(r3["building_house_storefront_est_px"])
        e3_tree = float(r3["tree_vegetation_est_px"])
        e3_wall = float(r3["wall_fence_est_px"])
        e3_grass = float(r3["grass_field_est_px"])
        e3_sem_keep = float(r3["mountain_rock_soil_est_px"]) + float(r3["water_est_px"])
        e3_abs_keep = (
            float(r3["vehicle_person_est_px"])
            + float(r3["sign_text_marking_geo_est_px"])
            + float(r3["indoor_surface_est_px"])
            + float(r3["other_ambiguous_est_px"])
        )

        # S4 Conservative (strictly GeoCERA existing editable taxonomy!)
        if cond == "A":
            s4_cons_l = e3_bldg + e3_tree + e3_road + e3_sidewalk
            s4_cons_r = e3_sky
        else:
            s4_cons_l = e3_bldg + e3_tree
            s4_cons_r = e3_sky + e3_road + e3_sidewalk
        s4_cons_tot = s4_cons_l + s4_cons_r

        # S4 Optimistic Upper Bound (adds wall_fence & grass_field as Light-only)
        s4_opt_l = s4_cons_l + e3_wall + e3_grass
        s4_opt_r = s4_cons_r
        s4_opt_tot = s4_opt_l + s4_opt_r

        # S5 Combined (S1 + S2 + S3 + non-overlapping S4, ZERO double counting!)
        s5_cons_l = s2_ceil_l + s3_ceil_l + non_s3_scale * s4_cons_l
        s5_cons_r = s2_ceil_r + s3_ceil_r + non_s3_scale * s4_cons_r
        s5_cons_tot = s1_px + s5_cons_l + s5_cons_r

        s5_opt_l = s2_ceil_l + s3_ceil_l + non_s3_scale * s4_opt_l
        s5_opt_r = s2_ceil_r + s3_ceil_r + non_s3_scale * s4_opt_r
        s5_opt_tot = s1_px + s5_opt_l + s5_opt_r

        # Verified-only recovery (S1 + S2 + S3, zero visual-sampling uncertainty!)
        s_verified_tot = s1_px + s2_tot + s3_tot
        s_verified_l = s2_ceil_l + s3_ceil_l
        s_verified_r = s2_ceil_r + s3_ceil_r

        per_slot_rows.append({
            "sample_id": sid,
            "condition": cond,
            "group": grp,
            "non_ui_px": int(nui),
            "S0_current_L_frac": s0_l / nui,
            "S0_current_R_frac": s0_r / nui,
            "S0_current_total_frac": s0_tot / nui,
            "S1_synonym_recov_frac": s1_px / nui,
            "S2_compound_recov_frac": s2_tot / nui,
            "S2_compound_L_frac": s2_ceil_l / nui,
            "S2_compound_R_frac": s2_ceil_r / nui,
            "S3_holes_recov_frac": s3_tot / nui,
            "S3_holes_L_frac": s3_ceil_l / nui,
            "S3_holes_R_frac": s3_ceil_r / nui,
            "Verified_S123_recov_frac": s_verified_tot / nui,
            "Verified_S123_L_frac": s_verified_l / nui,
            "Verified_S123_R_frac": s_verified_r / nui,
            "S4_cons_recov_frac": s4_cons_tot / nui,
            "S4_cons_L_frac": s4_cons_l / nui,
            "S4_cons_R_frac": s4_cons_r / nui,
            "S4_opt_recov_frac": s4_opt_tot / nui,
            "S4_opt_L_frac": s4_opt_l / nui,
            "S4_opt_R_frac": s4_opt_r / nui,
            "S5_cons_recov_frac": s5_cons_tot / nui,
            "S5_cons_L_frac": s5_cons_l / nui,
            "S5_cons_R_frac": s5_cons_r / nui,
            "S5_opt_recov_frac": s5_opt_tot / nui,
            "S5_opt_L_frac": s5_opt_l / nui,
            "S5_opt_R_frac": s5_opt_r / nui,
            "S5_cons_total_potential_edit_frac": (s0_tot + s5_cons_tot) / nui,
            "S5_opt_total_potential_edit_frac": (s0_tot + s5_opt_tot) / nui,
            "Unseg_semantic_keep_est_frac": e3_sem_keep / nui,
            "Unseg_absolute_keep_est_frac": e3_abs_keep / nui,
        })

    # Aggregate across All, A/B/C/D, Tail/Medium with 10,000 source-cluster bootstrap CI & LOSO
    rng = np.random.default_rng(int(bootstrap_seed))
    metric_cols = [
        "S0_current_L_frac", "S0_current_R_frac", "S0_current_total_frac",
        "S1_synonym_recov_frac",
        "S2_compound_recov_frac", "S2_compound_L_frac", "S2_compound_R_frac",
        "S3_holes_recov_frac", "S3_holes_L_frac", "S3_holes_R_frac",
        "Verified_S123_recov_frac",
        "S4_cons_recov_frac", "S4_cons_L_frac", "S4_cons_R_frac",
        "S4_opt_recov_frac", "S4_opt_L_frac", "S4_opt_R_frac",
        "S5_cons_recov_frac", "S5_cons_L_frac", "S5_cons_R_frac",
        "S5_opt_recov_frac", "S5_opt_L_frac", "S5_opt_R_frac",
        "S5_cons_total_potential_edit_frac", "S5_opt_total_potential_edit_frac",
        "Unseg_semantic_keep_est_frac", "Unseg_absolute_keep_est_frac",
    ]
    summary_rows: list[dict[str, Any]] = []
    for scope_name, flt in [
        ("All", lambda r: True),
        ("A", lambda r: r["condition"] == "A"),
        ("B", lambda r: r["condition"] == "B"),
        ("C", lambda r: r["condition"] == "C"),
        ("D", lambda r: r["condition"] == "D"),
        ("Tail", lambda r: r["group"] == "Tail"),
        ("Medium", lambda r: r["group"] == "Medium"),
    ]:
        sub = [r for r in per_slot_rows if flt(r)]
        if not sub:
            continue
        n_src = len(sub)
        nui_arr = np.array([float(r["non_ui_px"]) for r in sub], dtype=np.float64)
        b_idx = rng.integers(0, n_src, size=(int(bootstrap_resamples), n_src))
        for col in metric_cols:
            vals = np.array([float(r[col]) for r in sub], dtype=np.float64)
            px_vals = vals * nui_arr
            pooled = float(px_vals.sum() / max(nui_arr.sum(), 1.0))
            st = source_level_summary(vals)
            b_macro = vals[b_idx].mean(axis=1)
            b_pool = px_vals[b_idx].sum(axis=1) / np.maximum(nui_arr[b_idx].sum(axis=1), 1.0)
            if n_src > 1:
                loso = [(float(vals.sum()) - float(vals[k])) / float(n_src - 1) for k in range(n_src)]
                l_min, l_max = min(loso), max(loso)
            else:
                l_min = l_max = float(st["mean"])
            summary_rows.append({
                "scope": scope_name,
                "n_sources": n_src,
                "scenario_metric": col,
                "pooled_frac": pooled,
                "pooled_boot_ci95_low": float(np.quantile(b_pool, 0.025)),
                "pooled_boot_ci95_high": float(np.quantile(b_pool, 0.975)),
                "macro_mean": st["mean"],
                "macro_sd": st["sd"],
                "macro_median": st["median"],
                "macro_iqr": st["iqr"],
                "macro_boot_ci95_low": float(np.quantile(b_macro, 0.025)),
                "macro_boot_ci95_high": float(np.quantile(b_macro, 0.975)),
                "loso_min": l_min,
                "loso_max": l_max,
            })

    return {"per_slot": per_slot_rows, "summary": summary_rows}


# ---------------------------------------------------------------------------
# E7 — Round 11.0 normal_cos_sim Degeneracy Audit
# ---------------------------------------------------------------------------


def audit_depth_normal_scale_degeneracy(
    depth_norm: np.ndarray,
    ui_mask: np.ndarray,
    *,
    lit_mask: np.ndarray | None = None,
    shade_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantitatively audit why Round 11.0's `normal_cos_sim` collapsed to ~1.0.

    In Round 11.0, `depth_norm` is in [0, 1] while pixel coordinates step by 1 px, so
    |grad(depth_norm)| ~ 1e-3 << 1.0 (the hardcoded z=1 normal component), collapsing
    all surface normals to (0, 0, 1) regardless of actual 3D geometry. Comparing with
    resolution-scaled gradients `k = min(H, W)` demonstrates the scale collapse directly.
    """
    h, w = depth_norm.shape
    valid = ~np.asarray(ui_mask, dtype=bool)
    dz_x = sobel(depth_norm.astype(np.float32), axis=1, mode="nearest") / 8.0
    dz_y = sobel(depth_norm.astype(np.float32), axis=0, mode="nearest") / 8.0
    g_mag = np.sqrt(dz_x * dz_x + dz_y * dz_y)

    # Unscaled Round 11.0 normal vector (-dz_x, -dz_y, 1)
    n_unscaled = np.stack([-dz_x, -dz_y, np.ones_like(dz_x)], axis=-1)
    n_unscaled /= np.maximum(np.linalg.norm(n_unscaled, axis=-1, keepdims=True), 1e-8)

    # Resolution-scaled normal vector (-k*dz_x, -k*dz_y, 1) with k = min(H, W)
    k = float(min(h, w))
    n_scaled = np.stack([-k * dz_x, -k * dz_y, np.ones_like(dz_x)], axis=-1)
    n_scaled /= np.maximum(np.linalg.norm(n_scaled, axis=-1, keepdims=True), 1e-8)

    out: dict[str, Any] = {
        "grad_depth_median": float(np.median(g_mag[valid])),
        "grad_depth_p95": float(np.quantile(g_mag[valid], 0.95)),
        "grad_depth_max": float(g_mag[valid].max()),
        "unscaled_nz_min": float(n_unscaled[..., 2][valid].min()),
        "unscaled_nz_p05": float(np.quantile(n_unscaled[..., 2][valid], 0.05)),
        "unscaled_nz_median": float(np.median(n_unscaled[..., 2][valid])),
        "scaled_nz_p05": float(np.quantile(n_scaled[..., 2][valid], 0.05)),
        "scaled_nz_median": float(np.median(n_scaled[..., 2][valid])),
        "scaled_k": k,
    }
    if lit_mask is not None and shade_mask is not None and lit_mask.any() and shade_mask.any():
        nl_u = np.median(n_unscaled[lit_mask], axis=0)
        ns_u = np.median(n_unscaled[shade_mask], axis=0)
        nl_u /= max(float(np.linalg.norm(nl_u)), 1e-8)
        ns_u /= max(float(np.linalg.norm(ns_u)), 1e-8)
        out["pair_cos_unscaled"] = float(np.dot(nl_u, ns_u))

        nl_s = np.median(n_scaled[lit_mask], axis=0)
        ns_s = np.median(n_scaled[shade_mask], axis=0)
        nl_s /= max(float(np.linalg.norm(nl_s)), 1e-8)
        ns_s /= max(float(np.linalg.norm(ns_s)), 1e-8)
        out["pair_cos_res_scaled"] = float(np.dot(nl_s, ns_s))
    return out
