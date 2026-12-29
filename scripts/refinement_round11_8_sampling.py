"""Round 11.8 Deterministic Independent Source Audit & 160-Source Stratified Sampler.

Runs strictly on CPU using existing frozen Stage 0 / Stage 1 production / DINOv3 train caches.
ZERO I6 predictions are computed or consulted during sampling!
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geocera.artifacts import open_artifact, read_records
from geocera.generation.runner import LockedSources
from geocera.shared import blob_for, decode_masks, load_rgb


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def compute_dhash64(rgb: np.ndarray) -> int:
    """64-bit difference perceptual hash (9x8 grayscale resize, bilinear)."""
    im = Image.fromarray(rgb, mode="RGB").convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def rgb_pixel_sha256(rgb: np.ndarray) -> str:
    h, w = rgb.shape[:2]
    return hashlib.sha256(struct.pack(">QQ", w, h) + rgb.tobytes()).hexdigest()


def classify_independent_scene_bucket(desc: dict[str, Any]) -> str:
    """Assign an independent scene descriptor bucket strictly from Stage 0 RGB + Production Stage 1."""
    if desc["road_px"] == 0:
        return "no_road"
    if desc["sky_frac"] < 0.08:
        return "low_sky_or_covered"
    if desc["mean_luma"] < 88.0:
        return "low_light_dark"
    if desc["orig_marking_cc"] >= 60:
        return "high_fragmentation_road"
    if desc["luma_p95_p05"] >= 185.0:
        return "high_contrast_sun_shadow"
    if desc["building_frac"] >= 0.18:
        return "urban_building"
    if desc["veg_frac"] >= 0.25:
        return "rural_vegetation"
    return "general_open_road"


def _load_dino_embedding(shared_root: Path, rec: dict[str, Any]) -> np.ndarray | None:
    try:
        _, _, arrays = blob_for(shared_root, rec)
        for k in ("embedding", "vec", "features", "dino"):
            if k in arrays:
                v = np.asarray(arrays[k], dtype=np.float32).reshape(-1)
                n = float(np.linalg.norm(v))
                return v / max(n, 1e-8)
        if arrays:
            first_k = next(iter(arrays.keys()))
            v = np.asarray(arrays[first_k], dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            return v / max(n, 1e-8)
    except Exception:
        return None
    return None


def run_sampling(args: argparse.Namespace) -> dict[str, Any]:
    val_cfg = json.loads(args.val_config.read_text(encoding="utf-8"))
    sp_cfg = val_cfg["sampling_protocol"]
    dup_cfg = sp_cfg["duplicate_policy"]
    seed = int(sp_cfg["seed"])
    n_target = int(sp_cfg["n_validation_sources"])
    n_reserve = int(sp_cfg["n_reserve_sources"])
    max_per_country = int(sp_cfg["max_per_country"])

    ns = SimpleNamespace(
        config=args.r42_config,
        stage0=args.stage0,
        dataset=args.dataset,
        shared_manifest=args.shared_manifest,
        shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)

    # Load official labels, splits, and class summaries (LockedSources already verified stage0 lineage!)
    lbl_rows = [json.loads(ln) for ln in (args.stage0 / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    country_by_cid = {int(r["class_id"]): str(r["display_name"]) for r in lbl_rows}
    cs_rows = [json.loads(ln) for ln in (args.stage0 / "class-summary.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    group_by_cid = {int(r["class_id"]): str(r["group"]) for r in cs_rows}
    nc_by_cid = {int(r["class_id"]): int(r["N_c"]) for r in cs_rows}

    split_rows = [json.loads(ln) for ln in (args.stage0 / "split.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    split_by_id = {str(r["image_id"]): str(r["split"]) for r in split_rows}

    # Load 40 development sources to strictly exclude
    dev_rows = [json.loads(ln) for ln in args.dev_sample.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_by_src = {str(r["source_id"]): r for r in dev_rows}
    assert len(dev_by_src) == 40, f"Expected 40 dev sources, got {len(dev_by_src)}"

    # Audit ALL 1,323 frozen augmentation training sources
    all_src_ids = sorted(data.inputs.sources)
    print(f"[r11.8 sampling] Auditing {len(all_src_ids)} frozen training sources...", flush=True)

    meta_by_src: dict[str, dict[str, Any]] = {}
    dino_by_src: dict[str, np.ndarray | None] = {}
    file_hash_groups: dict[str, list[str]] = defaultdict(list)
    rgb_hash_groups: dict[str, list[str]] = defaultdict(list)

    for idx, src_id in enumerate(all_src_ids):
        assert split_by_id.get(src_id) == "train", f"Split leakage detected: {src_id} in {split_by_id.get(src_id)}"
        entry = data.inputs.train[src_id]
        cid = int(entry["class_id"])
        img_path = args.dataset / str(entry["relative_path"])
        f_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

        rgb = load_rgb(args.dataset, entry)
        p_sha = rgb_pixel_sha256(rgb)
        dh = compute_dhash64(rgb)

        # Independent production Stage 1 descriptors (NO I6!)
        seg_rec = data.stages["segment"][src_id]
        _, s1_meta, s1_packed = blob_for(data.shared_root, seg_rec)
        s1_masks, prot_seg = decode_masks(s1_meta, s1_packed)
        h, w = rgb.shape[:2]
        tot_px = float(h * w)

        road_m = np.zeros((h, w), dtype=bool)
        sw_m = np.zeros((h, w), dtype=bool)
        sky_m = np.zeros((h, w), dtype=bool)
        bld_m = np.zeros((h, w), dtype=bool)
        veg_m = np.zeros((h, w), dtype=bool)
        veh_m = np.zeros((h, w), dtype=bool)
        mark_m = np.zeros((h, w), dtype=bool)

        for rinfo, rmask in zip(s1_meta["regions"], s1_masks, strict=True):
            lbl = str(rinfo.get("semantic_label", "")).lower()
            raw_p = str(rinfo.get("raw_label", rinfo.get("phrase", ""))).lower()
            if lbl == "road":
                road_m |= rmask
            elif lbl == "sidewalk":
                sw_m |= rmask
            elif lbl in ("sky", "cloud"):
                sky_m |= rmask
            elif lbl in ("building", "house", "storefront"):
                bld_m |= rmask
            elif lbl in ("tree", "vegetation", "grass"):
                veg_m |= rmask
            elif lbl in ("vehicle", "car", "motorcycle", "person", "pedestrian", "bicycle", "bus", "truck"):
                veh_m |= rmask
            if "marking" in lbl or "marking" in raw_p or "crosswalk" in raw_p:
                mark_m |= rmask

        # Fragmentation proxy on original road using prot_seg
        road_prot_cc = 0
        if road_m.any():
            _, road_prot_cc = ndimage.label(road_m & prot_seg)

        # Brightness / contrast descriptors
        luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        p05, p95 = np.percentile(luma, [5, 95])

        # Slot requested conditions from frozen slots.jsonl
        slot_conds = sorted({str(sl["requested_condition"]) for sl in data.slots.get(src_id, [])})

        emb = None
        if src_id in data.stages["embed-train"]:
            emb = _load_dino_embedding(data.shared_root, data.stages["embed-train"][src_id])
        dino_by_src[src_id] = emb

        desc = {
            "source_id": src_id,
            "class_id": cid,
            "country": country_by_cid[cid],
            "group": group_by_cid[cid],
            "class_N_c": nc_by_cid[cid],
            "split": "train",
            "relpath": str(entry["relative_path"]),
            "width": w,
            "height": h,
            "file_sha256": f_sha,
            "decoded_rgb_sha256": p_sha,
            "dhash_64": f"{dh:016x}",
            "dhash_int": dh,
            "sky_frac": round(float(sky_m.sum()) / tot_px, 5),
            "road_px": int(road_m.sum()),
            "road_frac": round(float(road_m.sum()) / tot_px, 5),
            "sidewalk_frac": round(float(sw_m.sum()) / tot_px, 5),
            "building_frac": round(float(bld_m.sum()) / tot_px, 5),
            "veg_frac": round(float(veg_m.sum()) / tot_px, 5),
            "veh_person_frac": round(float(veh_m.sum()) / tot_px, 5),
            "orig_prot_frac": round(float(prot_seg.sum()) / tot_px, 5),
            "orig_marking_px": int(mark_m.sum()),
            "orig_marking_cc": int(road_prot_cc),
            "mean_luma": round(float(luma.mean()), 2),
            "luma_p95_p05": round(float(p95 - p05), 2),
            "slot_conditions": ",".join(slot_conds),
            "in_dev_40": src_id in dev_by_src,
            "dev_sample_id": str(dev_by_src[src_id]["sample_id"]) if src_id in dev_by_src else "",
        }
        desc["scene_bucket"] = classify_independent_scene_bucket(desc)
        meta_by_src[src_id] = desc
        file_hash_groups[f_sha].append(src_id)
        rgb_hash_groups[p_sha].append(src_id)

        if (idx + 1) % 250 == 0:
            print(f"  audited {idx + 1}/{len(all_src_ids)} sources...", flush=True)

    # 1. Exact duplicate audit
    exact_dup_rows: list[dict[str, Any]] = []
    exact_dup_exclude: set[str] = set()
    for kind, grp_map in (("file_sha256", file_hash_groups), ("decoded_rgb_sha256", rgb_hash_groups)):
        for hval, members in sorted(grp_map.items()):
            if len(members) > 1:
                has_dev = any(m in dev_by_src for m in members)
                kept_rep = members[0] if not has_dev else ""
                for m in members:
                    if m in dev_by_src:
                        action = "already_excluded_dev40"
                    elif has_dev or m != kept_rep:
                        action = "exclude_exact_duplicate"
                        exact_dup_exclude.add(m)
                    else:
                        action = "keep_primary_representative"
                    exact_dup_rows.append({
                        "duplicate_type": kind,
                        "hash_value": hval,
                        "source_id": m,
                        "country": meta_by_src[m]["country"],
                        "in_dev_40": m in dev_by_src,
                        "group_size": len(members),
                        "adjudication": action,
                    })

    # 2. Near-duplicate audit: (a) vs all 40 dev images; (b) pairwise within same country
    dh_max = int(dup_cfg["near_duplicate_dhash_hamming_max"])
    cos_cand = float(dup_cfg["near_duplicate_dino_cos_min_same_class"])
    cos_excl = float(dup_cfg["near_duplicate_dino_cos_exclude_threshold"])

    dev_list = sorted(dev_by_src.keys())
    near_cand_rows: list[dict[str, Any]] = []
    adjud_rows: list[dict[str, Any]] = []
    near_dup_vs_dev_exclude: set[str] = set()
    intra_pool_conflict_pairs: list[tuple[str, str]] = []

    # (a) Non-dev vs dev-40
    for s in all_src_ids:
        if s in dev_by_src:
            continue
        ms = meta_by_src[s]
        es = dino_by_src[s]
        for d in dev_list:
            md = meta_by_src[d]
            ed = dino_by_src[d]
            hd = hamming64(ms["dhash_int"], md["dhash_int"])
            cos = float(np.dot(es, ed)) if (es is not None and ed is not None) else float("nan")
            same_cls = ms["class_id"] == md["class_id"]
            if hd <= dh_max or (same_cls and math.isfinite(cos) and cos >= cos_cand):
                is_excl = (hd <= dh_max) or (same_cls and math.isfinite(cos) and cos >= cos_excl)
                reason = (
                    "dhash_near_duplicate_vs_dev" if hd <= dh_max
                    else ("dino_very_high_same_class_vs_dev" if is_excl else "same_country_similar_scene_retained")
                )
                near_cand_rows.append({
                    "pair_scope": "vs_dev40",
                    "source_a": s,
                    "source_b": d,
                    "country_a": ms["country"],
                    "country_b": md["country"],
                    "same_class": same_cls,
                    "dhash_hamming": hd,
                    "dino_cosine": round(cos, 5) if math.isfinite(cos) else "",
                })
                adjud_rows.append({
                    "pair_scope": "vs_dev40",
                    "source_a": s,
                    "source_b": d,
                    "dhash_hamming": hd,
                    "dino_cosine": round(cos, 5) if math.isfinite(cos) else "",
                    "decision": "EXCLUDE_SOURCE_A" if is_excl else "RETAIN_VALID_DISTINCT",
                    "reason": reason,
                })
                if is_excl:
                    near_dup_vs_dev_exclude.add(s)

    # (b) Pairwise within same country among non-dev sources
    by_cid_nondev: dict[int, list[str]] = defaultdict(list)
    for s in all_src_ids:
        if s not in dev_by_src and s not in exact_dup_exclude and s not in near_dup_vs_dev_exclude:
            by_cid_nondev[meta_by_src[s]["class_id"]].append(s)

    for cid, s_list in sorted(by_cid_nondev.items()):
        n_c = len(s_list)
        if n_c < 2:
            continue
        for i in range(n_c):
            sa = s_list[i]
            ma, ea = meta_by_src[sa], dino_by_src[sa]
            for j in range(i + 1, n_c):
                sb = s_list[j]
                mb, eb = meta_by_src[sb], dino_by_src[sb]
                hd = hamming64(ma["dhash_int"], mb["dhash_int"])
                cos = float(np.dot(ea, eb)) if (ea is not None and eb is not None) else float("nan")
                if hd <= dh_max or (math.isfinite(cos) and cos >= cos_excl):
                    near_cand_rows.append({
                        "pair_scope": "intra_pool_same_class",
                        "source_a": sa,
                        "source_b": sb,
                        "country_a": ma["country"],
                        "country_b": mb["country"],
                        "same_class": True,
                        "dhash_hamming": hd,
                        "dino_cosine": round(cos, 5) if math.isfinite(cos) else "",
                    })
                    is_conflict = (hd <= dh_max) or (math.isfinite(cos) and cos >= cos_excl)
                    adjud_rows.append({
                        "pair_scope": "intra_pool_same_class",
                        "source_a": sa,
                        "source_b": sb,
                        "dhash_hamming": hd,
                        "dino_cosine": round(cos, 5) if math.isfinite(cos) else "",
                        "decision": "MUTUAL_EXCLUSION_IN_SAMPLE" if is_conflict else "RETAIN_BOTH",
                        "reason": "intra_pool_near_duplicate_pair" if is_conflict else "distinct_same_country",
                    })
                    if is_conflict:
                        intra_pool_conflict_pairs.append((sa, sb))

    conflict_adj: dict[str, set[str]] = defaultdict(set)
    for sa, sb in intra_pool_conflict_pairs:
        conflict_adj[sa].add(sb)
        conflict_adj[sb].add(sa)

    # 3. Build eligible unseen source pool
    dev_excl_rows = []
    for d in dev_list:
        m = meta_by_src[d]
        dev_excl_rows.append({
            "source_id": d,
            "dev_sample_id": m["dev_sample_id"],
            "country": m["country"],
            "group": m["group"],
            "exclusion_reason": "development_set_A01_D10",
            "file_sha256": m["file_sha256"],
            "decoded_rgb_sha256": m["decoded_rgb_sha256"],
        })
    for s in sorted(exact_dup_exclude):
        m = meta_by_src[s]
        dev_excl_rows.append({
            "source_id": s,
            "dev_sample_id": "",
            "country": m["country"],
            "group": m["group"],
            "exclusion_reason": "exact_duplicate",
            "file_sha256": m["file_sha256"],
            "decoded_rgb_sha256": m["decoded_rgb_sha256"],
        })
    for s in sorted(near_dup_vs_dev_exclude):
        m = meta_by_src[s]
        dev_excl_rows.append({
            "source_id": s,
            "dev_sample_id": "",
            "country": m["country"],
            "group": m["group"],
            "exclusion_reason": "near_duplicate_vs_dev40",
            "file_sha256": m["file_sha256"],
            "decoded_rgb_sha256": m["decoded_rgb_sha256"],
        })

    excluded_all = set(dev_by_src.keys()) | exact_dup_exclude | near_dup_vs_dev_exclude
    eligible_ids = [s for s in all_src_ids if s not in excluded_all]
    print(f"[r11.8 sampling] Eligible unseen pool: {len(eligible_ids)} (excluded: dev={len(dev_by_src)}, exact_dup={len(exact_dup_exclude)}, near_dup_vs_dev={len(near_dup_vs_dev_exclude)})", flush=True)

    # 4. Deterministic Stratified Sampling of 160 Unique Sources + 24 Reserve Sources
    rng = random.Random(seed)
    elig_by_cid: dict[int, list[str]] = defaultdict(list)
    for s in eligible_ids:
        elig_by_cid[meta_by_src[s]["class_id"]].append(s)

    # Sort each country's pool deterministically, prioritizing diverse scene buckets when picking multiple
    for cid in elig_by_cid:
        elig_by_cid[cid].sort()
        rng.shuffle(elig_by_cid[cid])

    selected: list[str] = []
    selected_set: set[str] = set()
    country_counts: Counter[int] = Counter()
    group_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()

    def _can_pick(s: str) -> bool:
        if s in selected_set:
            return False
        if any(nb in selected_set for nb in conflict_adj.get(s, ())):
            return False
        cid = meta_by_src[s]["class_id"]
        if country_counts[cid] >= max_per_country:
            return False
        return True

    def _pick(s: str) -> None:
        selected.append(s)
        selected_set.add(s)
        m = meta_by_src[s]
        country_counts[m["class_id"]] += 1
        group_counts[m["group"]] += 1
        scene_counts[m["scene_bucket"]] += 1

    # Step 4a: Cover ALL eligible countries (1 source per country, including all singletons!)
    all_cids = sorted(elig_by_cid.keys())
    rng.shuffle(all_cids)
    # Sort Tail countries first so singletons/rare Tail classes are guaranteed
    all_cids.sort(key=lambda c: (0 if group_by_cid[c] == "Tail" else 1, len(elig_by_cid[c]), c))
    for cid in all_cids:
        cands = [s for s in elig_by_cid[cid] if _can_pick(s)]
        if not cands:
            continue
        # Prefer under-represented scene bucket within country
        cands.sort(key=lambda s: (scene_counts[meta_by_src[s]["scene_bucket"]], s))
        _pick(cands[0])

    # Step 4b: Fill Tail quota up to target (64 Tail)
    target_tail = int(sp_cfg["group_target_quotas"]["Tail"])
    tail_cids = [c for c in sorted(elig_by_cid.keys()) if group_by_cid[c] == "Tail"]
    while group_counts["Tail"] < target_tail:
        progressed = False
        # Pick from Tail countries with lowest current count first
        tail_cids_ord = sorted(tail_cids, key=lambda c: (country_counts[c], -len(elig_by_cid[c]), c))
        for cid in tail_cids_ord:
            if group_counts["Tail"] >= target_tail:
                break
            cands = [s for s in elig_by_cid[cid] if _can_pick(s)]
            if not cands:
                continue
            # Prefer rare scene buckets (no_road, low_sky_or_covered, low_light_dark, high_frag)
            cands.sort(key=lambda s: (scene_counts[meta_by_src[s]["scene_bucket"]], s))
            _pick(cands[0])
            progressed = True
        if not progressed:
            break

    # Step 4c: Fill remaining slots up to 160 from Medium (with balanced country counts <= max_per_country & scene diversity)
    med_cids = [c for c in sorted(elig_by_cid.keys()) if group_by_cid[c] == "Medium"]
    while len(selected) < n_target:
        progressed = False
        med_cids_ord = sorted(med_cids, key=lambda c: (country_counts[c], rng.random()))
        for cid in med_cids_ord:
            if len(selected) >= n_target:
                break
            cands = [s for s in elig_by_cid[cid] if _can_pick(s)]
            if not cands:
                continue
            cands.sort(key=lambda s: (scene_counts[meta_by_src[s]["scene_bucket"]], s))
            _pick(cands[0])
            progressed = True
        if not progressed:
            # Fallback if max_per_country exhausted
            rem = [s for s in eligible_ids if s not in selected_set and not any(nb in selected_set for nb in conflict_adj.get(s, ()))]
            if not rem:
                break
            _pick(rem[0])

    assert len(selected) == n_target, f"Failed to select {n_target} sources, got {len(selected)}"
    assert len(set(selected)) == n_target

    # Step 4d: Deterministic balanced condition assignment (40 A, 40 B, 40 C, 40 D)
    # Sort selected by (group, scene_bucket, country, source_id) and deal snake-wise across A/B/C/D so EVERY condition gets identical group & scene balance!
    selected_sorted = sorted(selected, key=lambda s: (meta_by_src[s]["group"], meta_by_src[s]["scene_bucket"], meta_by_src[s]["country"], s))
    cond_buckets: dict[str, list[str]] = {"A": [], "B": [], "C": [], "D": []}
    order_fwd = ["A", "B", "C", "D"]
    order_rev = ["D", "C", "B", "A"]
    for i, s in enumerate(selected_sorted):
        cyc = order_fwd if ((i // 4) % 2 == 0) else order_rev
        c = cyc[i % 4]
        cond_buckets[c].append(s)

    locked_records: list[dict[str, Any]] = []
    # Compute exact group & country inclusion probability (sampling weight reference)
    elig_group_cnt = Counter(meta_by_src[s]["group"] for s in eligible_ids)
    sel_group_cnt = Counter(meta_by_src[s]["group"] for s in selected)
    elig_country_cnt = Counter(meta_by_src[s]["class_id"] for s in eligible_ids)

    for cond in ("A", "B", "C", "D"):
        c_list = sorted(cond_buckets[cond], key=lambda s: (meta_by_src[s]["country"], s))
        assert len(c_list) == 40
        for idx_c, s in enumerate(c_list, start=1):
            m = meta_by_src[s]
            sid = f"V-{cond}{idx_c:02d}"
            cid = m["class_id"]
            # Source sampling probability within country stratum
            p_src_country = float(country_counts[cid]) / float(max(elig_country_cnt[cid], 1))
            p_src_group = float(sel_group_cnt[m["group"]]) / float(max(elig_group_cnt[m["group"]], 1))
            # Find matching slot noise_seed if condition exists in slots.jsonl else deterministic fallback
            sl_match = [sl for sl in data.slots.get(s, []) if str(sl["requested_condition"]) == cond]
            noise_seed = int(sl_match[0]["noise_seed"]) if sl_match else int(hashlib.sha256(f"r11.8:{sid}:{s}".encode()).hexdigest()[:15], 16)
            locked_records.append({
                "sample_id": sid,
                "source_id": s,
                "condition": cond,
                "class_id": cid,
                "country": m["country"],
                "group": m["group"],
                "class_N_c": m["class_N_c"],
                "split": "train",
                "relpath": m["relpath"],
                "width": m["width"],
                "height": m["height"],
                "noise_seed": noise_seed,
                "scene_bucket": m["scene_bucket"],
                "sky_frac": m["sky_frac"],
                "road_px": m["road_px"],
                "road_frac": m["road_frac"],
                "building_frac": m["building_frac"],
                "veg_frac": m["veg_frac"],
                "orig_marking_cc": m["orig_marking_cc"],
                "mean_luma": m["mean_luma"],
                "luma_p95_p05": m["luma_p95_p05"],
                "slot_conditions_orig": m["slot_conditions"],
                "source_inclusion_prob_country": round(p_src_country, 6),
                "source_inclusion_prob_group": round(p_src_group, 6),
                "file_sha256": m["file_sha256"],
                "decoded_rgb_sha256": m["decoded_rgb_sha256"],
                "dhash_64": m["dhash_64"],
            })

    # Step 4e: Deterministic 24-source reserve list (6 per condition, strictly disjoint)
    reserve_pool = [s for s in eligible_ids if s not in selected_set and not any(nb in selected_set for nb in conflict_adj.get(s, ()))]
    rng.shuffle(reserve_pool)
    reserve_records: list[dict[str, Any]] = []
    for i, s in enumerate(reserve_pool[:n_reserve]):
        cond = ("A", "B", "C", "D")[i % 4]
        m = meta_by_src[s]
        reserve_records.append({
            "reserve_id": f"R-{cond}{(i // 4) + 1:02d}",
            "source_id": s,
            "condition": cond,
            "class_id": m["class_id"],
            "country": m["country"],
            "group": m["group"],
            "scene_bucket": m["scene_bucket"],
            "file_sha256": m["file_sha256"],
            "decoded_rgb_sha256": m["decoded_rgb_sha256"],
        })

    # 5. Write ALL required sampling & independence audit outputs
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(out_dir / "development-exclusion.csv", dev_excl_rows, [
        "source_id", "dev_sample_id", "country", "group", "exclusion_reason", "file_sha256", "decoded_rgb_sha256"
    ])
    _write_csv(out_dir / "exact-duplicates.csv", exact_dup_rows, [
        "duplicate_type", "hash_value", "source_id", "country", "in_dev_40", "group_size", "adjudication"
    ])
    _write_csv(out_dir / "near-duplicate-candidates.csv", near_cand_rows, [
        "pair_scope", "source_a", "source_b", "country_a", "country_b", "same_class", "dhash_hamming", "dino_cosine"
    ])
    _write_csv(out_dir / "duplicate-adjudication.csv", adjud_rows, [
        "pair_scope", "source_a", "source_b", "dhash_hamming", "dino_cosine", "decision", "reason"
    ])

    elig_rows_out = [{k: v for k, v in meta_by_src[s].items() if k != "dhash_int"} for s in eligible_ids]
    _write_csv(out_dir / "eligible-source-pool.csv", elig_rows_out)

    _write_csv(out_dir / "locked-160-sources.csv", locked_records)
    (out_dir / "locked-160-sources.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in locked_records) + "\n", encoding="utf-8"
    )
    (out_dir / "reserve-24-sources.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reserve_records) + "\n", encoding="utf-8"
    )
    _write_csv(out_dir / "source-checksums.csv", [
        {
            "sample_id": r["sample_id"], "source_id": r["source_id"], "country": r["country"],
            "file_sha256": r["file_sha256"], "decoded_rgb_sha256": r["decoded_rgb_sha256"], "dhash_64": r["dhash_64"],
        }
        for r in locked_records
    ])

    # Independence audit table (160/160 checks)
    dev_file_shas = {meta_by_src[d]["file_sha256"] for d in dev_list}
    dev_rgb_shas = {meta_by_src[d]["decoded_rgb_sha256"] for d in dev_list}
    indep_rows = []
    for r in locked_records:
        s = r["source_id"]
        ms = meta_by_src[s]
        es = dino_by_src[s]
        min_hd = min(hamming64(ms["dhash_int"], meta_by_src[d]["dhash_int"]) for d in dev_list)
        max_cos_same = max(
            [float(np.dot(es, dino_by_src[d])) for d in dev_list if meta_by_src[d]["class_id"] == ms["class_id"] and es is not None and dino_by_src[d] is not None],
            default=float("nan"),
        )
        indep_rows.append({
            "sample_id": r["sample_id"],
            "source_id": s,
            "split": r["split"],
            "not_in_dev40": s not in dev_by_src,
            "not_exact_file_dup_dev40": r["file_sha256"] not in dev_file_shas,
            "not_exact_rgb_dup_dev40": r["decoded_rgb_sha256"] not in dev_rgb_shas,
            "min_dhash_hamming_vs_dev40": min_hd,
            "max_dino_cos_same_class_vs_dev40": round(max_cos_same, 5) if math.isfinite(max_cos_same) else "",
            "independence_pass": (s not in dev_by_src) and (r["file_sha256"] not in dev_file_shas) and (r["decoded_rgb_sha256"] not in dev_rgb_shas) and (min_hd > dh_max),
        })
    assert all(r["independence_pass"] for r in indep_rows), "Independence audit failed!"
    _write_csv(out_dir / "source-independence-audit.csv", indep_rows)

    # Distributions
    dist_rows = []
    for cond in ("A", "B", "C", "D"):
        sub = [r for r in locked_records if r["condition"] == cond]
        for g in ("Head", "Medium", "Tail"):
            dist_rows.append({"dimension": "condition_x_group", "key": f"{cond}_{g}", "count": sum(1 for r in sub if r["group"] == g)})
    for g in ("Head", "Medium", "Tail"):
        dist_rows.append({"dimension": "group_total", "key": g, "count": sum(1 for r in locked_records if r["group"] == g)})
    _write_csv(out_dir / "sampling-distribution.csv", dist_rows)

    ctry_rows = []
    for cid in sorted(country_counts.keys(), key=lambda c: (-country_counts[c], country_by_cid[c])):
        sub = [r for r in locked_records if r["class_id"] == cid]
        ctry_rows.append({
            "class_id": cid,
            "country": country_by_cid[cid],
            "group": group_by_cid[cid],
            "pool_total_sources": sum(1 for s in all_src_ids if meta_by_src[s]["class_id"] == cid),
            "eligible_unseen_sources": elig_country_cnt[cid],
            "selected_160_count": len(sub),
            "cond_A": sum(1 for r in sub if r["condition"] == "A"),
            "cond_B": sum(1 for r in sub if r["condition"] == "B"),
            "cond_C": sum(1 for r in sub if r["condition"] == "C"),
            "cond_D": sum(1 for r in sub if r["condition"] == "D"),
        })
    _write_csv(out_dir / "country-distribution.csv", ctry_rows)

    sc_rows = []
    for sb, cnt in sorted(scene_counts.items(), key=lambda kv: -kv[1]):
        sub = [r for r in locked_records if r["scene_bucket"] == sb]
        sc_rows.append({
            "scene_bucket": sb,
            "eligible_pool_count": sum(1 for s in eligible_ids if meta_by_src[s]["scene_bucket"] == sb),
            "selected_160_count": cnt,
            "cond_A": sum(1 for r in sub if r["condition"] == "A"),
            "cond_B": sum(1 for r in sub if r["condition"] == "B"),
            "cond_C": sum(1 for r in sub if r["condition"] == "C"),
            "cond_D": sum(1 for r in sub if r["condition"] == "D"),
        })
    _write_csv(out_dir / "scene-distribution.csv", sc_rows)

    seed_obj = {
        "schema_version": 1,
        "seed": seed,
        "source_pool_total": len(all_src_ids),
        "dev40_excluded": len(dev_by_src),
        "exact_duplicates_excluded": len(exact_dup_exclude),
        "near_duplicates_vs_dev_excluded": len(near_dup_vs_dev_exclude),
        "intra_pool_conflict_pairs": len(intra_pool_conflict_pairs),
        "eligible_pool_size": len(eligible_ids),
        "selected_count": len(locked_records),
        "reserve_count": len(reserve_records),
        "unique_countries_selected": len(country_counts),
        "group_counts_selected": dict(group_counts),
        "scene_counts_selected": dict(scene_counts),
        "max_sources_single_country": max(country_counts.values()),
    }
    (out_dir / "sampling-seed.json").write_text(json.dumps(seed_obj, indent=2), encoding="utf-8")

    # Manifest SHA-256
    manifest_sha = hashlib.sha256((out_dir / "locked-160-sources.jsonl").read_bytes()).hexdigest()
    (out_dir / "source-manifest.sha256").write_text(f"{manifest_sha}  locked-160-sources.jsonl\n", encoding="utf-8")

    print(f"[r11.8 sampling] DONE! Selected={len(locked_records)} across {len(country_counts)} countries | groups={dict(group_counts)} | scenes={dict(scene_counts)} | sha256={manifest_sha[:16]}...", flush=True)
    return seed_obj


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-config", type=Path, required=True)
    p.add_argument("--r42-config", type=Path, required=True)
    p.add_argument("--stage0", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--shared-manifest", type=Path, required=True)
    p.add_argument("--shared-sha256", type=str, required=True)
    p.add_argument("--model-lock", type=Path, required=True)
    p.add_argument("--dev-sample", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    run_sampling(args)


if __name__ == "__main__":
    main()
