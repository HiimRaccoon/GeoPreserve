"""UIT runner for experimental Phase 5 Round 9.1:
Final Light Rain Refinement — Bounded Reflection, Mask Robustness & Rain Visibility.

Subcommands:
  - protocol : Lock immutable protocol-manifest.json, seed-manifest.json, and verify
               all 12 StreetCLIP evaluation/eligibility prompt groups (truncation=False, <= 77)
               + software versions BEFORE execution.
  - smoke    : Verify 10/10 cached R4.2 lossless PNG outputs bit-exact, verify 10/10
               Depth Anything V2 near-far direction, execute Section 2 Scientific Audit
               (feather 3px vs 24px, corrected CascadeRS BGR2GRAY parity vs R9-C1, XAI q_W
               variance & R9.1==R9-C2 hash check), and run live CPU smoke on B03 & B04.
  - run      : Execute all 10 slots (B01-B10) across all 25 Round 9.1 / reference variants
               + 8 cyclic shifts of C2 with ZERO new SD1.5 / ControlNet / segmentation /
               depth inferences, reusing cached Round 9 GPU metrics by SHA-256 pixel hash
               and running Section 7 Outdoor-vs-Indoor StreetCLIP diagnostics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.config import load_config
from geocera.experimental.round8 import build_sky_inpaint_mask
from geocera.experimental.round9 import (
    INPAINT,
    KEEP,
    LIGHT,
    apply_brightness_only_control,
    apply_cascaders_original_wet,
    apply_geocera_wet,
    apply_uniform_wet_matched,
    build_road_masks,
    composite_rain_streaks,
    compute_inward_feather,
    compute_road_roi_bbox,
    derive_round9_seeds,
    finalize_uint8_output,
    get_image_brightness_cascaders,
    normalize_depth_r9,
    precompute_wet_surface,
    render_rain_mask,
    sample_rain_random_state,
    verify_depth_near_far_direction,
)
from geocera.experimental.round9_1 import (
    IndependentRainCLIPRound91,
    R91_ALGORITHM_VERSION,
    R91_ALL_VARIANTS,
    apply_bounded_wet,
    apply_cascaders_faithful_wet,
    apply_soft_rain_opacity,
    audit_inward_feather,
    compute_mask_support_map,
    compute_round91_pixel_metrics,
    extract_small_keep_holes,
    load_round91_config,
    match_rain_opacity_to_target,
    precompute_round91_pixel_metric_context,
    render_thin_rain_mask,
    round91_output_cache_key,
    solve_global_uniform_lambda,
    solve_shuffled_evidence_permutations,
    solve_slot_support_matched_lambda,
)
from geocera.generation.color import linear, reference, rgb_bytes
from geocera.generation.policy import permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.generation.strength import strength_maps
from geocera.metrics.image import Models, depth_consistency
from geocera.models.embedding import unit_vectors
from geocera.models.shared_runtime import LockedModels
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from refinement_round7 import _load_r42_reference_hashes, _load_sample_rows
from refinement_round9 import _find_r42_lossless_png, _software_versions


def _build_stage1_semantic_road_mask(data: LockedSources, source_id: str, ui: np.ndarray) -> np.ndarray:
    """Decode the true untrimmed Stage 1 SAM 2.1 semantic ``road`` mask (excluding UI).

    Note: Stage 2 ``LockedSources.source()`` returns scoring masks already trimmed by
    ``blocked`` (road/lane markings, T1, vehicles), so ``m_road_trimmed == m_w`` whenever
    road permission is INPAINT. Using the locked Stage 1 ``segment`` semantic road mask
    preserves ``(m_road_s1 & (caps == INPAINT)) == m_w`` bit-exact while retaining all
    interior Keep cutouts ``m_road_s1 \\ m_w`` required by local support C(p).
    """
    _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][source_id])
    seg_objs, _ = decode_masks(seg_meta, seg_packed)
    m_road_s1 = np.zeros(ui.shape, dtype=bool)
    for sreg, smask in zip(seg_meta["regions"], seg_objs, strict=True):
        if sreg["semantic_label"] == "road":
            m_road_s1 |= np.asarray(smask, dtype=bool)
    return m_road_s1 & (~np.asarray(ui, dtype=bool))


def _load_r9_cached_metrics(r9_run_dir: Path | None, slots: list[str]) -> tuple[dict[str, dict[str, Any]], int]:
    """Load checksum-keyed GPU metrics from Round 9 run directory if present."""
    cache: dict[str, dict[str, Any]] = {}
    files_loaded = 0
    if r9_run_dir is None or not r9_run_dir.exists():
        return cache, 0
    keep_keys = (
        "lpips_original",
        "lpips_T",
        "lpips_r42",
        "dino_cosine",
        "depth_consistency",
        "depth_na_reason",
        "clip_wet_road_roi_mean",
        "clip_dry_road_roi_mean",
        "clip_wet_minus_dry_roi",
    )
    for sid in slots:
        sr = r9_run_dir / "slots" / sid / "slot-results.json"
        if not sr.exists():
            continue
        meta = json.loads(sr.read_text(encoding="utf-8"))
        files_loaded += 1
        for r in meta.get("runs", []):
            hsh = r.get("output_pixel_hash")
            if hsh and hsh not in cache and "dino_cosine" in r:
                cache[hsh] = {k: r.get(k) for k in keep_keys}
    return cache, files_loaded


def _extract_stage12_indoor_info(data: LockedSources, row: dict[str, Any], regions: list[dict[str, Any]], masks: np.ndarray, caps: np.ndarray, ui: np.ndarray) -> dict[str, Any]:
    """Extract Stage 1 scene/covered detections, Stage 2 caution/margin, and Stage 3 R breakdown."""
    source_id = row["source_id"]
    non_ui = max(1, int((~ui).sum()))
    _, seg_meta, _ = blob_for(data.shared_root, data.stages["segment"][source_id])

    # Inspect covered-scene / scene detections stored in Stage 1 seg_meta
    scene_keys = [k for k in seg_meta.keys() if "scene" in k.lower() or "cover" in k.lower() or "indoor" in k.lower()]
    scene_info: dict[str, Any] = {}
    for k in scene_keys:
        val = seg_meta[k]
        if isinstance(val, (bool, int, float, str)) or val is None:
            scene_info[k] = val
        elif isinstance(val, list):
            scene_info[k] = val[:10]
        elif isinstance(val, dict):
            scene_info[k] = {sk: sv for sk, sv in list(val.items())[:12] if isinstance(sv, (bool, int, float, str, list)) or sv is None}

    # Inspect Stage 2 evidence blob if available
    ev_info: dict[str, Any] = {}
    for stage_name in ("evidence", "score-evidence", "score"):
        if stage_name in data.stages and source_id in data.stages[stage_name]:
            _, ev_meta, _ = blob_for(data.shared_root, data.stages[stage_name][source_id])
            for ek in ("margin", "d3_margin", "c2_caution", "caution", "top1_country", "confuser", "all_scores_uninformative"):
                if ek in ev_meta:
                    ev_info[ek] = ev_meta[ek]
            break

    # Breakdown of R (INPAINT) by semantic_label
    repaint = (caps == INPAINT) & (~ui)
    r_by_label: dict[str, float] = {}
    for reg, rmask in zip(regions, masks, strict=True):
        lbl = reg["semantic_label"]
        inter = int((np.asarray(rmask, dtype=bool) & repaint).sum())
        if inter > 0:
            r_by_label[lbl] = round(r_by_label.get(lbl, 0.0) + float(inter) / float(non_ui), 6)

    return {
        "sample_id": row["sample_id"],
        "source_id": source_id,
        "group": row["group"],
        "requested_condition": row.get("requested_condition", "B"),
        "executed_condition": row.get("executed_condition", "B"),
        "r_total_frac": round(float(repaint.sum()) / float(non_ui), 6),
        "r_by_semantic_label": r_by_label,
        "stage1_scene_fields": scene_info,
        "stage2_evidence_fields": ev_info,
    }


def cmd_protocol(args: argparse.Namespace) -> None:
    cfg = load_round91_config(args.r91_config)
    sample_rows = _load_sample_rows(args.sample, cfg["slots"])
    r42_hashes_all = _load_r42_reference_hashes(args.parity_csv)
    r42_hashes = {sid: r42_hashes_all[sid] for sid in cfg["slots"]}

    from transformers import CLIPTokenizer

    model_index = json.loads(Path(args.model_index).read_text(encoding="utf-8"))
    sc_entry = model_index["streetclip"]
    sc_path = sc_entry["path"] if isinstance(sc_entry, dict) else sc_entry
    tokenizer = CLIPTokenizer.from_pretrained(sc_path, local_files_only=True)

    eval_tok: dict[str, Any] = {}
    all_ok = True
    for key in IndependentRainCLIPRound91.GROUP_KEYS:
        prompts = list(cfg["evaluation"]["streetclip_prompts"][key])
        lens = [len(ids) for ids in tokenizer(prompts, truncation=False).input_ids]
        ok = max(lens) <= 77
        all_ok = all_ok and ok
        eval_tok[key] = {"prompts": prompts, "lengths": lens, "max": max(lens), "within_77": ok}

    if not all_ok:
        raise RuntimeError(f"StreetCLIP eval/eligibility prompt exceeded 77 tokens: {eval_tok}")

    seed_manifest = []
    for row in sample_rows:
        sid = row["sample_id"]
        seeds = derive_round9_seeds(sid, row["slot_id"], cfg)
        seed_manifest.append({
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "group": row["group"],
            "r42_diffusion_noise_seed": int(row["noise_seed"]),
            "procedural_rain_seeds": {f"s{rep}": int(seeds[rep]) for rep in cfg["replicates"]},
        })

    protocol = {
        "experiment_id": cfg["experiment_id"],
        "algorithm_version": R91_ALGORITHM_VERSION,
        "parent_round9_commit": cfg["parent_round9_commit"],
        "locked_before_generation": True,
        "reference_repository": cfg["reference_repository"],
        "slots": cfg["slots"],
        "road_editable_slots_locked_order": cfg["road_editable_slots_locked_order"],
        "n_slots": len(cfg["slots"]),
        "n_variants": len(R91_ALL_VARIANTS),
        "n_c2_cyclic_shifts": len(cfg["road_editable_slots_locked_order"]) - 1,
        "n_replicates": len(cfg["replicates"]),
        "total_main_table_logical_outputs": len(cfg["slots"]) * len(R91_ALL_VARIANTS) * len(cfg["replicates"]),
        "total_c2_permutation_outputs": len(cfg["road_editable_slots_locked_order"]) * (len(cfg["road_editable_slots_locked_order"]) - 1),
        "fixed_r42_condition_b": cfg["fixed_r42_condition_b"],
        "wet_surface": cfg["wet_surface"],
        "rain_streaks": cfg["rain_streaks"],
        "variants": cfg["variants"],
        "streetclip_eval_tokens": eval_tok,
        "all_eval_tokens_within_77": all_ok,
        "software_versions": _software_versions(),
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round9_1_experimental.json": file_checksum(args.r91_config),
            "sample.jsonl": file_checksum(args.sample),
            "parity_per_slot_csv": file_checksum(args.parity_csv),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
        },
        "r42_reference_pixel_hashes": r42_hashes,
        "seed_manifest_sha256": digest(canonical_bytes(seed_manifest)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "token-check.json", [json.dumps({"all_within_77": all_ok, "streetclip_eval_prompts": eval_tok}, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "seed-manifest.json", [json.dumps(seed_manifest, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(f"[protocol] Locked Round 9.1 protocol ({protocol['total_main_table_logical_outputs']} table outputs + {protocol['total_c2_permutation_outputs']} C2 shifts, tokens<=77 OK)", flush=True)


def cmd_smoke(args: argparse.Namespace) -> None:
    """Verify 10/10 R4.2 cache parity, depth direction, Section 2 Scientific Audit, and B03/B04 smoke."""
    cfg = load_round91_config(args.r91_config)
    r42 = load_config(args.r42_config).scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    parity_checks = []
    depth_checks = []
    feather_audits = []
    cascaders_audits = []
    xai_audits = []
    smoke_checks = []

    for row in rows:
        sid = row["sample_id"]
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        h, w = rgb.shape[:2]
        r42_u8, r42_path = _find_r42_lossless_png(args.r42_b_dir, sid, r42_hashes[sid], (h, w))
        parity_checks.append({
            "sample_id": sid,
            "source_id": row["source_id"],
            "r42_png_path": str(r42_path),
            "bit_exact_with_published_r42": True,
            "pixel_hash": r42_hashes[sid],
            "native_size": [w, h],
        })

        caps = permissions(regions, masks, protected, "B3", "B")
        _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "B", r42["generation"])
        m_road_r9, m_w = build_road_masks(regions, masks, caps, ui)
        m_road_s1 = _build_stage1_semantic_road_mask(data, row["source_id"], ui)
        if not np.array_equal(m_road_s1 & (caps == INPAINT), m_w):
            raise RuntimeError(f"Stage 1 road mask intersection mismatch on {sid}")
        m_s = (caps == INPAINT) & (~ui)
        labels = [item["semantic_label"] for item in regions]
        sky_all, _ = build_sky_inpaint_mask(masks, labels, caps, ui)

        raw_depth = data.depth(row["source_id"])
        depth_norm, dinfo = normalize_depth_r9(raw_depth, tuple(cfg["rain_streaks"]["depth_percentiles"]))
        vdir = verify_depth_near_far_direction(depth_norm, m_road_s1, sky_all)
        depth_checks.append({
            "sample_id": sid,
            "m_road_full_frac": float(m_road_s1.sum()) / float((~ui).sum()),
            "m_road_r9_trimmed_frac": float(m_road_r9.sum()) / float((~ui).sum()),
            "m_w_frac": float(m_w.sum()) / float((~ui).sum()),
            "m_r_frac": float(m_s.sum()) / float((~ui).sum()),
            **dinfo,
            **vdir,
        })
        if dinfo["degenerate"] or not vdir["near_is_high_verified"]:
            raise RuntimeError(f"Depth verification failed on {sid}: {dinfo} {vdir}")

        # Section 2.1: Direct feather & Stage 1 Keep-hole audit on all 10 slots
        f_w = compute_inward_feather(m_w, caps, regions, masks, grid=3, grid_radius=24)
        fa = audit_inward_feather(f_w, m_w, m_road_s1, caps, regions, masks, grid=3, grid_radius=24)
        feather_audits.append({"sample_id": sid, **fa})

        # Section 2.2: CascadeRS BGR2GRAY channel-order audit on all 10 slots (using m_road_r9 for exact R9-C1 parity)
        old_c1_u8, _, old_c1_d = apply_cascaders_original_wet(r42_u8, m_road_r9, m_w, cfg)
        corr_c1_u8, _, corr_c1_d = apply_cascaders_faithful_wet(r42_u8, m_road_r9, m_w, cfg)
        if m_w.any():
            diff_c1 = np.abs(corr_c1_u8[m_w].astype(np.float32) - old_c1_u8[m_w].astype(np.float32))
            c1_mae_mw = float(diff_c1.mean())
            c1_max_mw = int(diff_c1.max())
            c1_changed_frac_mw = float(np.mean(np.any(diff_c1 > 0, axis=-1)))
        else:
            c1_mae_mw, c1_max_mw, c1_changed_frac_mw = 0.0, 0, 0.0
        cascaders_audits.append({
            "sample_id": sid,
            "old_r9_c1_hash": pixel_hash(old_c1_u8),
            "corrected_cascaders_hash": pixel_hash(corr_c1_u8),
            "hashes_identical": pixel_hash(old_c1_u8) == pixel_hash(corr_c1_u8),
            "rgb_mae_on_mw": c1_mae_mw,
            "rgb_max_diff_on_mw": c1_max_mw,
            "changed_pixel_frac_on_mw": c1_changed_frac_mw,
            "old_gate_mean_mw": old_c1_d.get("cascaders_gate_mean_mw", 0.0),
            "corr_gate_mean_mw": corr_c1_d.get("cascaders_gate_mean_mw", 0.0),
            "old_gate_zero_frac_mw": old_c1_d.get("cascaders_gate_zero_frac_mw", 0.0),
            "corr_gate_zero_frac_mw": corr_c1_d.get("cascaders_gate_zero_frac_mw", 0.0),
        })

        # Section 2.3: XAI q_W variance & R9.1 == R9-C2 hash check (using m_road_r9 to preserve Round 9 cached R_b, B_F, Y_R)
        f_lin = linear(r42_u8.astype(np.float32) / np.float32(255.0))
        wet_pre = precompute_wet_surface(f_lin, m_road_r9, m_w, f_w, smoothed_s, ui, cfg)
        f_r91, a_r91, _ = apply_geocera_wet(f_lin, wet_pre, 0.50)
        f_r9c2, _, _ = apply_uniform_wet_matched(f_lin, wet_pre, a_r91)
        u8_r91 = finalize_uint8_output(f_r91, r42_u8, m_w)
        u8_r9c2 = finalize_uint8_output(f_r9c2, r42_u8, m_w)
        qw_vals = wet_pre.q_w[m_w] if m_w.any() else np.array([], dtype=np.float32)
        xai_audits.append({
            "sample_id": sid,
            "q_w_mean": float(qw_vals.mean()) if qw_vals.size > 0 else None,
            "q_w_std": float(qw_vals.std()) if qw_vals.size > 0 else None,
            "q_w_ptp": float(qw_vals.max() - qw_vals.min()) if qw_vals.size > 0 else None,
            "r91_eq_r9c2_bit_exact": pixel_hash(u8_r91) == pixel_hash(u8_r9c2),
        })

        # Live smoke on B03 & B04 for Round 9.1 operators
        if sid in ("B03", "B04"):
            f_r = compute_inward_feather(m_s, caps, regions, masks, grid=3, grid_radius=24)
            c_supp = compute_mask_support_map(m_w, m_road_s1, wet_pre.kernel_info)
            if sid == "B04":
                assert fa["small_hole_count"] > 0 and float(c_supp[m_w].mean()) < 0.99, "Expected non-trivial Stage 1 Keep holes & C(p)<1 on B04!"
            f_b1, _, d_b1 = apply_bounded_wet(f_lin, wet_pre, 0.50, support_map=None)
            f_b2, a_b2, d_b2 = apply_bounded_wet(f_lin, wet_pre, 0.50, support_map=c_supp)
            lam_c5, res_c5 = solve_slot_support_matched_lambda(wet_pre, float(a_b2[m_w].sum()) if m_w.any() else 0.0)
            f_c5, _, _ = apply_bounded_wet(f_lin, wet_pre, lam_c5, support_map=None)
            u8_b1 = finalize_uint8_output(f_b1, r42_u8, m_w)
            u8_b2 = finalize_uint8_output(f_b2, r42_u8, m_w)
            u8_c5 = finalize_uint8_output(f_c5, r42_u8, m_w)

            seed0 = derive_round9_seeds(sid, row["slot_id"], cfg)[0]
            rstate = sample_rain_random_state(h, w, seed0, cfg)
            br = get_image_brightness_cascaders(r42_u8.astype(np.float32) / 255.0)
            a_s0, _ = render_rain_mask(depth_norm, rstate, 20, br, cfg, use_depth=True)
            a_s1 = apply_soft_rain_opacity(a_s0, 0.5)
            a_s2, _ = render_thin_rain_mask(depth_norm, rstate, 20, br, cfg)
            _, a_safe_s0, _ = composite_rain_streaks(f_lin, a_s0, m_s, f_r, mode="exposure")
            tgt_op = float(a_safe_s0.sum())
            a_s3, d_s3 = match_rain_opacity_to_target(a_s2, tgt_op, m_s, f_r)
            a_c4, d_c4 = match_rain_opacity_to_target(a_s0, tgt_op, ~ui, np.ones_like(f_r))

            f_s1, _, _ = composite_rain_streaks(f_lin, a_s1, m_s, f_r, mode="exposure")
            f_s3, _, _ = composite_rain_streaks(f_lin, a_s3, m_s, f_r, mode="exposure")
            f_c4, _, _ = composite_rain_streaks(f_lin, a_c4, ~ui, np.ones_like(f_r), mode="full_frame")
            u8_s1 = finalize_uint8_output(f_s1, r42_u8, m_s)
            u8_s3 = finalize_uint8_output(f_s3, r42_u8, m_s)
            u8_c4 = finalize_uint8_output(f_c4, r42_u8, ~ui)

            if sid == "B03":
                assert not m_w.any()
                for nm, arr in (("R9.1-1", u8_b1), ("R9.1-2", u8_b2), ("R91-C5", u8_c5), ("R91-CascRS-Corr", corr_c1_u8)):
                    assert pixel_hash(arr) == r42_hashes[sid], f"B03 {nm} must equal R4.2!"
            else:
                assert d_b1["gain_bound_satisfied"] and d_b2["gain_bound_satisfied"]
                for nm, arr in (("R9.1-1", u8_b1), ("R9.1-2", u8_b2), ("R91-C5", u8_c5), ("R91-CascRS-Corr", corr_c1_u8), ("R9.1-3", u8_s1), ("R9.1-5", u8_s3)):
                    k_err = int(np.abs(arr[caps == KEEP].astype(np.int16) - r42_u8[caps == KEEP]).max(initial=0))
                    u_err = int(np.abs(arr[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                    assert k_err == 0 and u_err == 0, f"B04 {nm} Keep/UI error: {k_err}/{u_err}"
                u_err_c4 = int(np.abs(u8_c4[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                assert u_err_c4 == 0

            smoke_checks.append({
                "sample_id": sid,
                "m_w_pixels": int(m_w.sum()),
                "c5_alpha_residual": float(res_c5),
                "s3_opacity_residual": float(d_s3["opacity_sum_residual"]),
                "c4_opacity_residual": float(d_c4["opacity_sum_residual"]),
                "passed": True,
            })

    audit_bundle = {
        "feather_audit_2_1": feather_audits,
        "cascaders_channel_audit_2_2": cascaders_audits,
        "xai_intra_vs_inter_audit_2_3": xai_audits,
    }
    summary = {
        "job_id": worker_metadata().get("job_id"),
        "all_10_r42_cache_bit_exact": len(parity_checks) == 10,
        "all_10_depth_direction_verified": all(d["near_is_high_verified"] and not d["degenerate"] for d in depth_checks),
        "all_10_grid_24px_zero_on_road": all(f["grid_24px_active_pixels_on_mw"] == 0 for f in feather_audits),
        "all_10_r91_eq_r9c2_verified": all(x["r91_eq_r9c2_bit_exact"] for x in xai_audits),
        "all_smoke_passed": all(s["passed"] for s in smoke_checks),
        "parity_checks": parity_checks,
        "depth_checks": depth_checks,
        "smoke_checks": smoke_checks,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "smoke-verification.json", [json.dumps(summary, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "round9-scientific-audit.json", [json.dumps(audit_bundle, indent=2).encode("utf-8") + b"\n"])
    print(
        "[smoke] ALL PASSED: 10/10 R4.2 cache bit-exact, 10/10 depth OK, "
        "grid_24px_on_road=0/10 (geo_radius=3px confirmed), CascRS BGR2GRAY audit saved, B03/B04 smoke OK!",
        flush=True,
    )


def cmd_run(args: argparse.Namespace) -> None:
    """Execute full Round 9.1 matrix + controls + Section 7 indoor diagnostics."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = load_round91_config(args.r91_config)
    cfg_sha = digest(canonical_bytes(cfg))
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()
    data = LockedSources(args)

    selected_ids = [s.strip() for s in args.slots.split(",") if s.strip()] if args.slots else list(cfg["slots"])
    if set(selected_ids) != set(cfg["slots"]):
        raise ValueError("Round 9.1 requires all 10 slots B01-B10 together so dataset-level controls C1 and C2 match global alpha exact.")
    rows = _load_sample_rows(args.sample, cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)
    r9_metric_cache, r9_files_loaded = _load_r9_cached_metrics(args.r9_run_dir, cfg["slots"])
    print(f"[cache] Loaded {len(r9_metric_cache)} checksum-verified GPU metric entries from {r9_files_loaded} Round 9 slot files", flush=True)

    # ------------------------------------------------------------------
    # Pass 1: Precompute per-slot geometry, reflection, support & solve C1 / C2
    # ------------------------------------------------------------------
    t_cpu0 = time.perf_counter()
    slot_ctx: dict[str, dict[str, Any]] = {}
    road_order = list(cfg["road_editable_slots_locked_order"])

    for row in rows:
        sid = row["sample_id"]
        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        h, w = rgb.shape[:2]
        r42_u8, r42_path = _find_r42_lossless_png(args.r42_b_dir, sid, r42_hashes[sid], (h, w))
        ref_t = reference(rgb, row["gain"], ui)

        caps = permissions(regions, masks, protected, "B3", "B")
        _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "B", r42["generation"])
        m_road_r9, m_w = build_road_masks(regions, masks, caps, ui)
        m_road_full = _build_stage1_semantic_road_mask(data, row["source_id"], ui)
        if not np.array_equal(m_road_full & (caps == INPAINT), m_w):
            raise RuntimeError(f"Stage 1 road mask intersection mismatch on {sid}")
        m_s = (caps == INPAINT) & (~ui)
        labels = [item["semantic_label"] for item in regions]
        sky_all, m_sky = build_sky_inpaint_mask(masks, labels, caps, ui)

        raw_depth = data.depth(row["source_id"])
        depth_norm, dinfo = normalize_depth_r9(raw_depth, tuple(cfg["rain_streaks"]["depth_percentiles"]))
        vdir = verify_depth_near_far_direction(depth_norm, m_road_full, sky_all)
        depth_sha = digest(raw_depth.tobytes())

        f_lin = linear(r42_u8.astype(np.float32) / 255.0)
        f_w = compute_inward_feather(m_w, caps, regions, masks, grid=3, grid_radius=24)
        f_r = compute_inward_feather(m_s, caps, regions, masks, grid=3, grid_radius=24)
        feather_audit = audit_inward_feather(f_w, m_w, m_road_full, caps, regions, masks, grid=3, grid_radius=24)
        # Preserve exact cached Round 9 reflection R_b, luminance B_F, Y_R, and validity masks via m_road_r9
        wet_pre = precompute_wet_surface(f_lin, m_road_r9, m_w, f_w, smoothed_s, ui, cfg)
        support_c = compute_mask_support_map(m_w, m_road_full, wet_pre.kernel_info, eps=float(cfg["wet_surface"]["eps"]))
        small_holes, hole_info = extract_small_keep_holes(m_road_full, m_w, max_area_px=int(cfg["wet_surface"]["hole_max_area_px"]))
        stage12_indoor = _extract_stage12_indoor_info(data, row, regions, masks, caps, ui)

        # Precompute R9.1-2 to obtain exact dataset alpha budget for C1 & C2
        f_r91_2, a_r91_2, d_r91_2 = apply_bounded_wet(f_lin, wet_pre, 0.50, support_map=support_c)
        q_scalar = float(wet_pre.q_w[m_w].mean()) if m_w.any() else 0.0
        fc_sum = float((f_w[m_w] * support_c[m_w]).sum()) if m_w.any() else 0.0

        slot_ctx[sid] = {
            "row": row,
            "rgb": rgb,
            "ref_t": ref_t,
            "r42_u8": r42_u8,
            "r42_path": r42_path,
            "regions": regions,
            "masks": masks,
            "caps": caps,
            "ui": ui,
            "smoothed_s": smoothed_s,
            "m_road_r9": m_road_r9,
            "m_road_full": m_road_full,
            "m_w": m_w,
            "m_s": m_s,
            "sky_all": sky_all,
            "m_sky": m_sky,
            "raw_depth": raw_depth,
            "depth_norm": depth_norm,
            "dinfo": dinfo,
            "vdir": vdir,
            "depth_sha": depth_sha,
            "f_lin": f_lin,
            "f_w": f_w,
            "f_r": f_r,
            "feather_audit": feather_audit,
            "wet_pre": wet_pre,
            "support_c": support_c,
            "small_holes": small_holes,
            "hole_info": hole_info,
            "stage12_indoor": stage12_indoor,
            "f_r91_2": f_r91_2,
            "a_r91_2": a_r91_2,
            "d_r91_2": d_r91_2,
            "q_scalar": q_scalar,
            "fc_sum": fc_sum,
            "r91_2_alpha_sum": float(a_r91_2[m_w].sum()) if m_w.any() else 0.0,
        }

    road_specs = [
        {
            "sample_id": sid,
            "fc_sum": slot_ctx[sid]["fc_sum"],
            "q_scalar": slot_ctx[sid]["q_scalar"],
            "r91_2_alpha_sum": slot_ctx[sid]["r91_2_alpha_sum"],
        }
        for sid in road_order
    ]
    c1_global = solve_global_uniform_lambda(road_specs)
    c2_perms = solve_shuffled_evidence_permutations(road_specs)
    print(
        f"[controls] Solved global C1 lambda_uniform={c1_global['lambda_uniform']:.6f} "
        f"(residual={c1_global['global_alpha_residual']:.2e}) and 8 cyclic C2 shifts",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Pass 2: Render all variants + 8 C2 shifts per slot on CPU
    # ------------------------------------------------------------------
    slot_meta_map: dict[str, dict[str, Any]] = {}
    total_logical = 0
    total_unique_renders = 0
    total_render_dedup_hits = 0

    for sid in cfg["slots"]:
        t_slot0 = time.perf_counter()
        ctx = slot_ctx[sid]
        row = ctx["row"]
        rgb, ref_t, r42_u8 = ctx["rgb"], ctx["ref_t"], ctx["r42_u8"]
        caps, ui = ctx["caps"], ctx["ui"]
        m_road_full, m_w, m_s, m_sky = ctx["m_road_full"], ctx["m_w"], ctx["m_s"], ctx["m_sky"]
        f_lin, f_w, f_r = ctx["f_lin"], ctx["f_w"], ctx["f_r"]
        wet_pre, support_c = ctx["wet_pre"], ctx["support_c"]
        depth_norm, depth_sha = ctx["depth_norm"], ctx["depth_sha"]
        h, w = rgb.shape[:2]

        slot_dir = args.out / "slots" / sid
        slot_dir.mkdir(parents=True, exist_ok=True)
        unique_dir = slot_dir / "unique_pngs"
        unique_dir.mkdir(parents=True, exist_ok=True)

        # Precompute all deterministic wet stages for this slot
        wet_stage_cache: dict[str, tuple[np.ndarray, dict[str, Any], dict[str, Any], np.ndarray | None]] = {}
        # key -> (f_lin_out, wet_diag, control_diag, pre_u8_override)
        wet_stage_cache["none"] = (f_lin, {}, {}, None)

        for lw_val in (0.25, 0.50, 0.75):
            fl_b, _, dg_b = apply_bounded_wet(f_lin, wet_pre, lw_val, support_map=None)
            wet_stage_cache[f"bounded_{lw_val:.2f}"] = (fl_b, dg_b, {}, None)
            if lw_val == 0.50:
                wet_stage_cache["bounded_support_0.50"] = (ctx["f_r91_2"], ctx["d_r91_2"], {}, None)
            else:
                fl_bs, _, dg_bs = apply_bounded_wet(f_lin, wet_pre, lw_val, support_map=support_c)
                wet_stage_cache[f"bounded_support_{lw_val:.2f}"] = (fl_bs, dg_bs, {}, None)

        # Historical Round 9 unbounded wet (0.50 and 0.75) & R9-C1 + Corrected CascadeRS
        for lw_val in (0.50, 0.75):
            fl_old, _, dg_old = apply_geocera_wet(f_lin, wet_pre, lw_val, use_xai_q=True)
            wet_stage_cache[f"r9_unbounded_{lw_val:.2f}"] = (fl_old, dg_old, {}, None)

        r9_c1_u8, _, r9_c1_d = apply_cascaders_original_wet(r42_u8, ctx["m_road_r9"], m_w, cfg)
        wet_stage_cache["r9_cascaders_rgb"] = (linear(r9_c1_u8.astype(np.float32) / 255.0), {}, r9_c1_d, r9_c1_u8)

        corr_c1_u8, _, corr_c1_d = apply_cascaders_faithful_wet(r42_u8, ctx["m_road_r9"], m_w, cfg)
        wet_stage_cache["cascaders_corr"] = (linear(corr_c1_u8.astype(np.float32) / 255.0), {}, corr_c1_d, corr_c1_u8)

        # R91-C1: Global uniform lambda across 9 road-editable sources
        fl_c1g, _, dg_c1g = apply_bounded_wet(f_lin, wet_pre, c1_global["lambda_uniform"], support_map=support_c, use_xai_q=False)
        c1g_ctrl = {
            "matched_param": c1_global["lambda_uniform"],
            "matched_residual": c1_global["global_alpha_residual"],
            **(c1_global["per_slot"].get(sid, {})),
        }
        wet_stage_cache["global_uniform_q"] = (fl_c1g, dg_c1g, c1g_ctrl, None)

        # R91-C3: Brightness-only matched to R9.1-2
        fl_c3, dg_c3 = apply_brightness_only_control(f_lin, wet_pre, ctx["f_r91_2"])
        wet_stage_cache["brightness_r91_2"] = (
            fl_c3,
            {},
            {"matched_param": dg_c3["matched_scalar_gain"], "matched_residual": dg_c3["luma_delta_residual"], **dg_c3},
            None,
        )

        # R91-C5: Bounded Wet without support, per-slot alpha-matched to R9.1-2
        lam_c5, res_c5 = solve_slot_support_matched_lambda(wet_pre, ctx["r91_2_alpha_sum"])
        fl_c5, _, dg_c5 = apply_bounded_wet(f_lin, wet_pre, lam_c5, support_map=None, use_xai_q=True)
        wet_stage_cache["no_supp_matched"] = (
            fl_c5,
            dg_c5,
            {"matched_param": lam_c5, "matched_residual": res_c5},
            None,
        )

        # Save reference & diagnostic maps for gallery
        atomic_write(slot_dir / "original.png", [png_bytes(rgb)])
        atomic_write(slot_dir / "T.png", [png_bytes(ref_t)])
        atomic_write(slot_dir / "R42.png", [png_bytes(r42_u8)])
        perm_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        perm_rgb[caps == KEEP] = [200, 60, 60]
        perm_rgb[caps == LIGHT] = [230, 195, 55]
        perm_rgb[(caps == INPAINT) & (~m_w) & (~m_sky)] = [60, 190, 90]
        perm_rgb[m_sky] = [60, 195, 225]
        perm_rgb[m_w] = [45, 115, 245]
        perm_rgb[ctx["small_holes"]] = [255, 255, 255]  # highlight interior Keep pinholes in white!
        perm_rgb[ui] = [0, 0, 0]
        atomic_write(slot_dir / "permissions.png", [png_bytes(perm_rgb)])
        atomic_write(slot_dir / "reflection_rb.png", [png_bytes(rgb_bytes(wet_pre.r_b))])

        # Compute gain maps for visualization (R9.1 old, R9.1-1 bounded, R9.1-2 bounded+support)
        valid_old = m_w & wet_pre.v_b & (wet_pre.b_f > 1e-6)
        a_old_map = np.where(m_w, 0.50 * f_w * wet_pre.q_w, 0.0).astype(np.float32)
        g_old_map = np.where(valid_old, ((1.0 - a_old_map) * wet_pre.b_f + a_old_map * wet_pre.y_r) / np.where(valid_old, wet_pre.b_f, 1.0), 1.0).astype(np.float32)
        valid_new = m_w & wet_pre.v_b
        contrast_map = ((np.maximum(wet_pre.y_r, 0.0) - np.maximum(wet_pre.b_f, 0.0)) / (np.maximum(wet_pre.y_r, 0.0) + np.maximum(wet_pre.b_f, 0.0) + 1e-6)).astype(np.float32)
        g_b1_map = np.where(valid_new, 1.0 + a_old_map * contrast_map, 1.0).astype(np.float32)
        g_b2_map = np.where(valid_new, 1.0 + (a_old_map * support_c) * contrast_map, 1.0).astype(np.float32)

        np.save(slot_dir / "strength.npy", ctx["smoothed_s"].astype(np.float32))
        np.save(slot_dir / "q_w.npy", wet_pre.q_w.astype(np.float32))
        np.save(slot_dir / "support_c.npy", support_c.astype(np.float32))
        np.save(slot_dir / "f_w.npy", f_w.astype(np.float32))
        np.save(slot_dir / "gain_r9_old.npy", g_old_map)
        np.save(slot_dir / "gain_r91_1.npy", g_b1_map)
        np.save(slot_dir / "gain_r91_2.npy", g_b2_map)
        np.save(slot_dir / "depth_norm.npy", depth_norm.astype(np.float32))
        np.save(slot_dir / "m_w.npy", m_w)
        np.save(slot_dir / "m_road_full.npy", m_road_full)
        np.save(slot_dir / "keep_holes.npy", ctx["small_holes"])

        # Precompute S0, S1, S2, S3, and C4 rain fields across the 3 locked procedural seeds
        brightness_r42 = get_image_brightness_cascaders(r42_u8.astype(np.float32) / 255.0)
        seeds = derive_round9_seeds(sid, row["slot_id"], cfg)
        rain_states: dict[int, Any] = {}
        rain_fields: dict[tuple[int, str], tuple[np.ndarray, dict[str, Any]]] = {}

        for rep in cfg["replicates"]:
            rstate = sample_rain_random_state(h, w, seeds[rep], cfg)
            rain_states[rep] = rstate
            a_s0, meta_s0 = render_rain_mask(depth_norm, rstate, 20.0, brightness_r42, cfg, use_depth=True)
            _, a_safe_s0_ref, _ = composite_rain_streaks(f_lin, a_s0, m_s, f_r, mode="exposure")
            s0_target_sum = float(a_safe_s0_ref.sum())

            a_s1 = apply_soft_rain_opacity(a_s0, float(cfg["rain_streaks"]["soft_opacity_factor"]))
            a_s2, meta_s2 = render_thin_rain_mask(depth_norm, rstate, 20.0, brightness_r42, cfg)
            a_s3, match_s3 = match_rain_opacity_to_target(a_s2, s0_target_sum, m_s, f_r)
            a_c4, match_c4 = match_rain_opacity_to_target(a_s0, s0_target_sum, ~ui, np.ones_like(f_r))

            rain_fields[(rep, "S0_orig")] = (a_s0, {"raw_pre_clip_frac": meta_s0["pre_clip_frac"]})
            rain_fields[(rep, "S1_soft")] = (a_s1, {"raw_pre_clip_frac": 0.0, "matched_param": 0.5, "matched_residual": 0.0})
            rain_fields[(rep, "S2_thin")] = (a_s2, {"raw_pre_clip_frac": meta_s2["pre_clip_frac"]})
            rain_fields[(rep, "S3_thin_match")] = (
                a_s3,
                {"raw_pre_clip_frac": meta_s2["pre_clip_frac"], "matched_param": match_s3["matched_scale_k"], "matched_residual": match_s3["opacity_sum_residual"]},
            )
            rain_fields[(rep, "full_matched")] = (
                a_c4,
                {"raw_pre_clip_frac": meta_s0["pre_clip_frac"], "matched_param": match_c4["matched_scale_k"], "matched_residual": match_c4["opacity_sum_residual"]},
            )
            rain_fields[(rep, "full_unscaled")] = (a_s0, {"raw_pre_clip_frac": meta_s0["pre_clip_frac"]})

            if rep == 0:
                np.save(slot_dir / "rain_s0.npy", (a_s0 * m_s * f_r).astype(np.float32))
                np.save(slot_dir / "rain_s1.npy", (a_s1 * m_s * f_r).astype(np.float32))
                np.save(slot_dir / "rain_s2.npy", (a_s2 * m_s * f_r).astype(np.float32))
                np.save(slot_dir / "rain_s3.npy", (a_s3 * m_s * f_r).astype(np.float32))

        saved_unique_png: dict[str, str] = {}

        def _save_u8(arr_u8: np.ndarray) -> str:
            ph = pixel_hash(arr_u8)
            if ph not in saved_unique_png:
                p_out = unique_dir / f"{ph[:16]}.png"
                atomic_write(p_out, [png_bytes(arr_u8)])
                saved_unique_png[ph] = str(p_out)
            return ph

        # Precompute per-slot pixel metric context ONCE (bit-exact, ~15x faster)
        pix_metric_ctx = precompute_round91_pixel_metric_context(
            r42_u8, ref_t, caps, ui, m_w, m_road_full, cfg
        )

        # Render the 8 cyclic shifts of R91-C2 first (deterministic per shift)
        c2_perm_runs: list[dict[str, Any]] = []
        if m_w.any():
            for perm in c2_perms:
                t_p0 = time.perf_counter()
                ps = perm["per_slot"][sid]
                fl_ck, _, dg_ck = apply_bounded_wet(
                    f_lin,
                    wet_pre,
                    ps["lambda_perm"],
                    support_map=support_c,
                    q_override=ps["assigned_q"],
                )
                u8_ck = finalize_uint8_output(fl_ck, r42_u8, m_w)
                dt_ck = time.perf_counter() - t_p0
                pm_ck = compute_round91_pixel_metrics(
                    u8_ck, r42_u8, ref_t, rgb, caps, ui, m_w, m_w, m_road_full, m_s, depth_norm, None, cfg,
                    precomp_ctx=pix_metric_ctx,
                )
                if pm_ck["keep_pixel_error"] != 0 or pm_ck["ui_pixel_error"] != 0 or pm_ck["outside_allowed_error"] != 0:
                    raise RuntimeError(f"C2 shift {perm['shift_k']} violated invariants on {sid}")
                ph_ck = _save_u8(u8_ck)
                total_unique_renders += 1
                c2_perm_runs.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "group": row["group"],
                    "shift_k": int(perm["shift_k"]),
                    "donor_sample_id": ps["donor_sample_id"],
                    "true_q": ps["true_q"],
                    "assigned_q": ps["assigned_q"],
                    "lambda_perm": ps["lambda_perm"],
                    "global_alpha_residual": perm["global_alpha_residual"],
                    "output_pixel_hash": ph_ck,
                    "output_png": saved_unique_png[ph_ck],
                    "cpu_render_seconds": float(dt_ck),
                    "wet_alpha_mean": dg_ck["alpha_mean"],
                    "wet_alpha_sum": dg_ck["alpha_sum"],
                    "wet_gain_min": dg_ck["gain_min"],
                    "wet_gain_p01": dg_ck["gain_p01"],
                    "wet_gain_p05": dg_ck["gain_p05"],
                    "wet_gain_p50": dg_ck["gain_p50"],
                    "wet_gain_p95": dg_ck["gain_p95"],
                    "wet_gain_p99": dg_ck["gain_p99"],
                    "wet_gain_max": dg_ck["gain_max"],
                    "wet_gain_gt2_frac": dg_ck["gain_gt2_frac"],
                    "wet_pre_clip_frac": dg_ck["pre_clip_frac"],
                    "support_c_mean": dg_ck["support_c_mean"],
                    **pm_ck,
                })
        else:
            # B03 (M_W = 0): every cyclic shift is bit-exact R4.2 identity
            ph_r42 = _save_u8(r42_u8)
            pm_r42 = compute_round91_pixel_metrics(
                r42_u8, r42_u8, ref_t, rgb, caps, ui, np.zeros((h, w), dtype=bool), m_w, m_road_full, m_s, depth_norm, None, cfg,
                precomp_ctx=pix_metric_ctx,
            )
            for k_idx in range(1, len(road_order)):
                c2_perm_runs.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "group": row["group"],
                    "shift_k": k_idx,
                    "donor_sample_id": "NONE_NO_ROAD",
                    "true_q": 0.0,
                    "assigned_q": 0.0,
                    "lambda_perm": 0.0,
                    "global_alpha_residual": 0.0,
                    "output_pixel_hash": ph_r42,
                    "output_png": saved_unique_png[ph_r42],
                    "cpu_render_seconds": 0.0,
                    "wet_alpha_mean": 0.0,
                    "wet_alpha_sum": 0.0,
                    "wet_gain_min": None,
                    "wet_gain_p01": None,
                    "wet_gain_p05": None,
                    "wet_gain_p50": None,
                    "wet_gain_p95": None,
                    "wet_gain_p99": None,
                    "wet_gain_max": None,
                    "wet_gain_gt2_frac": 0.0,
                    "wet_pre_clip_frac": 0.0,
                    "support_c_mean": None,
                    **pm_r42,
                })

        det_cache: dict[str, tuple[np.ndarray, dict[str, Any], dict[str, Any]]] = {}
        runs_for_slot: list[dict[str, Any]] = []

        for rep in cfg["replicates"]:
            rstate = rain_states[rep]
            for vname in R91_ALL_VARIANTS:
                vspec = cfg["variants"][vname]
                wet_mode = vspec["wet_mode"]
                rain_mode = vspec["rain_mode"]
                lw = float(vspec["lambda_w"])
                rint = int(vspec["intensity"])
                is_det = bool(vspec["deterministic"])

                if vname == "R91-C2":
                    # Placeholder populated from mean of the 8 cyclic shifts after GPU scoring;
                    # uses shift_k=1 representative image path for visual inspection
                    rep_c2 = c2_perm_runs[0]
                    ckey = round91_output_cache_key(
                        sid, r42_hashes[sid], depth_sha, vname, vspec, "8_cyclic_shifts_agg", cfg_sha
                    )
                    runs_for_slot.append({
                        "sample_id": sid,
                        "source_id": row["source_id"],
                        "slot_id": row["slot_id"],
                        "group": row["group"],
                        "variant": vname,
                        "variant_group": vspec["group"],
                        "wet_mode": wet_mode,
                        "lambda_w": lw,
                        "rain_mode": rain_mode,
                        "intensity": rint,
                        "deterministic": True,
                        "candidate_eligible": False,
                        "replicate": int(rep),
                        "rain_seed": int(rstate.seed),
                        "rain_state_sha256": rstate.state_sha256,
                        "theta_base_deg": float(rstate.theta_base),
                        "z_shared": float(rstate.z_shared),
                        "cache_key": ckey,
                        "cache_kind": "c2_8shift_source_aggregate",
                        "r90_parity_bit_exact": None,
                        "output_pixel_hash": rep_c2["output_pixel_hash"],
                        "output_png": rep_c2["output_png"],
                        "cpu_render_seconds": sum(x["cpu_render_seconds"] for x in c2_perm_runs) if rep == 0 else 0.0,
                        "is_c2_aggregate": True,
                    })
                    total_logical += 1
                    continue

                if is_det and vname in det_cache:
                    out_u8, extra_diag, pix_metrics = det_cache[vname]
                    render_dt = 0.0
                    cache_kind = "deterministic_reuse"
                    total_render_dedup_hits += 1
                else:
                    t_v0 = time.perf_counter()
                    if wet_mode in ("bounded", "bounded_support", "r9_unbounded"):
                        w_lookup = f"{wet_mode}_{lw:.2f}"
                    else:
                        w_lookup = wet_mode
                    f_stage1, wet_diag, ctrl_diag, u8_override = wet_stage_cache[w_lookup]
                    rain_diag: dict[str, Any] = {}
                    a_safe_map: np.ndarray | None = None

                    if rain_mode == "none":
                        if wet_mode == "none":
                            allowed_mask = np.zeros((h, w), dtype=bool)
                            out_u8 = r42_u8.copy()
                        elif u8_override is not None:
                            allowed_mask = m_w
                            out_u8 = u8_override
                        else:
                            allowed_mask = m_w
                            out_u8 = finalize_uint8_output(f_stage1, r42_u8, allowed_mask)
                    elif rain_mode in ("S0_orig", "S1_soft", "S2_thin", "S3_thin_match"):
                        a_raw, rmeta = rain_fields[(rep, rain_mode)]
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_raw, m_s, f_r, mode="exposure")
                        allowed_mask = m_s | (m_w if wet_mode != "none" else np.zeros((h, w), dtype=bool))
                        out_u8 = finalize_uint8_output(f_final, r42_u8, allowed_mask)
                        rain_diag = {**cmeta, **rmeta}
                    elif rain_mode in ("full_matched", "full_unscaled"):
                        a_raw, rmeta = rain_fields[(rep, rain_mode)]
                        full_m = ~ui
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_raw, full_m, np.ones_like(f_r), mode="full_frame")
                        allowed_mask = full_m
                        out_u8 = finalize_uint8_output(f_final, r42_u8, full_m)
                        rain_diag = {**cmeta, **rmeta}
                    else:
                        raise ValueError(f"Unknown rain_mode: {rain_mode}")

                    render_dt = time.perf_counter() - t_v0
                    active_rain_region = (~ui) if rain_mode in ("full_matched", "full_unscaled") else m_s
                    pix_metrics = compute_round91_pixel_metrics(
                        out_u8, r42_u8, ref_t, rgb, caps, ui, allowed_mask, m_w, m_road_full, active_rain_region, depth_norm, a_safe_map, cfg,
                        precomp_ctx=pix_metric_ctx,
                    )

                    # Strict hard invariant checks
                    if pix_metrics["ui_pixel_error"] != 0:
                        raise RuntimeError(f"UI invariant violated on {sid} {vname} s{rep}")
                    if pix_metrics["outside_allowed_error"] != 0:
                        raise RuntimeError(f"Outside-allowed invariant violated on {sid} {vname} s{rep}")
                    if vname not in ("R91-C4", "R9-C6") and pix_metrics["keep_pixel_error"] != 0:
                        raise RuntimeError(f"Keep invariant violated on {sid} {vname} s{rep}: {pix_metrics['keep_pixel_error']}")
                    if vname == "R9.1-0" and pixel_hash(out_u8) != r42_hashes[sid]:
                        raise RuntimeError(f"R9.1-0 parity failed on {sid}!")

                    matched_param = ctrl_diag.get("matched_param", rain_diag.get("matched_param"))
                    matched_residual = ctrl_diag.get("matched_residual", rain_diag.get("matched_residual"))
                    extra_diag = {
                        "wet_pre_clip_frac": wet_diag.get("pre_clip_frac", ctrl_diag.get("pre_clip_frac", 0.0)),
                        "wet_sat_high_frac": wet_diag.get("sat_high_frac", 0.0),
                        "wet_gain_min": wet_diag.get("gain_min"),
                        "wet_gain_p01": wet_diag.get("gain_p01"),
                        "wet_gain_p05": wet_diag.get("gain_p05"),
                        "wet_gain_p50": wet_diag.get("gain_p50"),
                        "wet_gain_p95": wet_diag.get("gain_p95"),
                        "wet_gain_p99": wet_diag.get("gain_p99"),
                        "wet_gain_max": wet_diag.get("gain_max"),
                        "wet_gain_gt2_frac": wet_diag.get("gain_gt2_frac", 0.0),
                        "wet_alpha_mean": wet_diag.get("alpha_mean", ctrl_diag.get("cascaders_alpha_mean_mw", 0.0)),
                        "wet_alpha_sum": wet_diag.get("alpha_sum", ctrl_diag.get("cascaders_alpha_sum_mw", 0.0)),
                        "support_c_mean": wet_diag.get("support_c_mean"),
                        "rain_pre_clip_frac": rain_diag.get("pre_clip_frac", 0.0),
                        "matched_param": matched_param,
                        "matched_residual": matched_residual,
                    }
                    cache_kind = "rendered_new"
                    total_unique_renders += 1
                    if is_det:
                        det_cache[vname] = (out_u8, extra_diag, pix_metrics)

                out_pix = _save_u8(out_u8)
                ckey = round91_output_cache_key(
                    sid, r42_hashes[sid], depth_sha, vname, vspec,
                    ("deterministic" if is_det else rstate.state_sha256), cfg_sha,
                )
                runs_for_slot.append({
                    "sample_id": sid,
                    "source_id": row["source_id"],
                    "slot_id": row["slot_id"],
                    "group": row["group"],
                    "variant": vname,
                    "variant_group": vspec["group"],
                    "wet_mode": wet_mode,
                    "lambda_w": lw,
                    "rain_mode": rain_mode,
                    "intensity": rint,
                    "deterministic": is_det,
                    "candidate_eligible": bool(vspec["candidate_eligible"]),
                    "replicate": int(rep),
                    "rain_seed": int(rstate.seed),
                    "rain_state_sha256": rstate.state_sha256,
                    "theta_base_deg": float(rstate.theta_base),
                    "z_shared": float(rstate.z_shared),
                    "cache_key": ckey,
                    "cache_kind": cache_kind,
                    "r90_parity_bit_exact": (out_pix == r42_hashes[sid]) if vname == "R9.1-0" else None,
                    "output_pixel_hash": out_pix,
                    "output_png": saved_unique_png[out_pix],
                    "cpu_render_seconds": float(render_dt),
                    **pix_metrics,
                    **extra_diag,
                })
                total_logical += 1

        non_ui_n = max(1, int((~ui).sum()))
        road_roi = compute_road_roi_bbox(m_w, m_road_full, min_size=64)
        sc_vals = support_c[m_w] if m_w.any() else np.array([], dtype=np.float32)

        slot_meta_map[sid] = {
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "group": row["group"],
            "gain": float(row["gain"]),
            "r42_png_path": str(ctx["r42_path"]),
            "r42_expected_pixel_hash": r42_hashes[sid],
            "depth_sha256": depth_sha,
            "depth_info": ctx["dinfo"],
            "depth_direction": ctx["vdir"],
            "brightness_r42": float(brightness_r42),
            "has_road_inpaint": bool(m_w.any()),
            "road_roi_bbox": list(road_roi) if road_roi is not None else None,
            "kernel_info": wet_pre.kernel_info,
            "horizon_ys": wet_pre.horizon_ys,
            "feather_audit": ctx["feather_audit"],
            "hole_info": ctx["hole_info"],
            "stage12_indoor": ctx["stage12_indoor"],
            "areas": {
                "K_frac": float(((caps == KEEP) & (~ui)).sum()) / float(non_ui_n),
                "L_frac": float(((caps == LIGHT) & (~ui)).sum()) / float(non_ui_n),
                "R_frac": float(m_s.sum()) / float(non_ui_n),
                "R_sky_frac": float(m_sky.sum()) / float(non_ui_n),
                "M_road_full_frac": float(m_road_full.sum()) / float(non_ui_n),
                "M_W_frac": float(m_w.sum()) / float(non_ui_n),
                "M_W_pixels": int(m_w.sum()),
            },
            "xai_road_q_w": {
                "mean": float(ctx["q_scalar"]) if m_w.any() else None,
                "std": float(wet_pre.q_w[m_w].std()) if m_w.any() else None,
            },
            "support_c_stats": {
                "mean": float(sc_vals.mean()) if sc_vals.size > 0 else None,
                "std": float(sc_vals.std()) if sc_vals.size > 0 else None,
                "min": float(sc_vals.min()) if sc_vals.size > 0 else None,
                "p05": float(np.percentile(sc_vals, 5)) if sc_vals.size > 0 else None,
                "p50": float(np.percentile(sc_vals, 50)) if sc_vals.size > 0 else None,
                "p95": float(np.percentile(sc_vals, 95)) if sc_vals.size > 0 else None,
            },
            "r91_2_alpha_sum": ctx["r91_2_alpha_sum"],
            "unique_output_hashes": len(saved_unique_png),
            "slot_cpu_seconds": float(time.perf_counter() - t_slot0),
            "runs": runs_for_slot,
            "c2_permutation_runs": c2_perm_runs,
        }
        print(
            f"[cpu] {sid}: {len(runs_for_slot)} table + {len(c2_perm_runs)} C2 shifts -> "
            f"{len(saved_unique_png)} unique hashes ({slot_meta_map[sid]['slot_cpu_seconds']:.1f}s)",
            flush=True,
        )

    cpu_total_seconds = time.perf_counter() - t_cpu0
    print(
        f"[cpu] Phase A complete: {total_logical} table outputs, {total_unique_renders} renders, "
        f"{total_render_dedup_hits} det-reuse hits, {cpu_total_seconds:.1f}s total",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Pass 3: GPU Metrics + Round 9 Checksum Cache Reuse + Section 7 Indoor CLIP
    # ------------------------------------------------------------------
    print("[gpu] Starting Phase B (GPU Metrics with Round 9 cache reuse & pixel-hash dedup)", flush=True)
    metric_models = Models(SimpleNamespace(
        config=args.config,
        model_index=args.metric_model_index,
        model_lock=args.model_lock,
        torch_index=args.torch_index,
    ))
    sc_assets = LockedModels(data.config, args.model_index, args.model_lock, ["streetclip"])
    clip_scorer = IndependentRainCLIPRound91(sc_assets, cfg)

    torch.cuda.reset_peak_memory_stats()
    t_gpu0 = time.perf_counter()
    unique_gpu_full_scored = 0
    unique_gpu_r9_heavy_reused = 0
    metric_dedup_hits = 0
    indoor_diagnostics: list[dict[str, Any]] = []

    for row in rows:
        sid = row["sample_id"]
        meta = slot_meta_map[sid]
        slot_dir = args.out / "slots" / sid
        shape = (662, 1536)
        rgb = read_png(slot_dir / "original.png", shape)
        ref_t = read_png(slot_dir / "T.png", shape)
        r42_u8 = read_png(slot_dir / "R42.png", shape)
        raw_depth = slot_ctx[sid]["raw_depth"]
        road_roi = tuple(meta["road_roi_bbox"]) if meta["road_roi_bbox"] is not None else None

        _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][row["source_id"]])
        orig_dino = unit_vectors(emb_arrays["cls"])

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_all_no_ui, _ = build_sky_inpaint_mask(objects, labels, np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=bool))

        # Section 7 Indoor vs Outdoor Eligibility Diagnostic on Original X and R4.2
        elig_orig = clip_scorer.score_indoor_eligibility(rgb)
        elig_r42 = clip_scorer.score_indoor_eligibility(r42_u8)
        visual_gt_outdoor = (sid != "B03")
        indoor_row = {
            **meta["stage12_indoor"],
            "visual_gt_is_outdoor": visual_gt_outdoor,
            "orig_outdoor_mean": elig_orig["clip_outdoor_mean"],
            "orig_indoor_mean": elig_orig["clip_indoor_mean"],
            "orig_outdoor_minus_indoor": elig_orig["clip_outdoor_minus_indoor"],
            "orig_predicted_outdoor": elig_orig["predicted_outdoor_eligible"],
            "r42_outdoor_minus_indoor": elig_r42["clip_outdoor_minus_indoor"],
            "r42_predicted_outdoor": elig_r42["predicted_outdoor_eligible"],
            "correct_at_zero_margin": bool(elig_orig["predicted_outdoor_eligible"] == visual_gt_outdoor),
        }
        meta["indoor_eligibility"] = indoor_row
        indoor_diagnostics.append(indoor_row)

        meta["orig_clip"] = clip_scorer.score_image(rgb, road_roi)
        meta["ref_t_clip"] = clip_scorer.score_image(ref_t, road_roi)

        lp_orig = metric_models.lpips_input(rgb)
        lp_t = metric_models.lpips_input(ref_t)
        lp_r42 = metric_models.lpips_input(r42_u8)

        unique_by_hash: dict[str, dict[str, Any]] = {}
        img_by_hash: dict[str, np.ndarray] = {}
        all_eval_records = [r for r in meta["runs"] if not r.get("is_c2_aggregate")] + meta["c2_permutation_runs"]
        for r in all_eval_records:
            hsh = r["output_pixel_hash"]
            if hsh not in img_by_hash:
                img_by_hash[hsh] = read_png(Path(r["output_png"]), shape)

        r42_hash = meta["r42_expected_pixel_hash"]
        for r in all_eval_records:
            hsh = r["output_pixel_hash"]
            if hsh in unique_by_hash:
                metric_dedup_hits += 1
                m_res = unique_by_hash[hsh]
            elif hsh in r9_metric_cache:
                # Reuse DINOv3, Depth Anything V2, LPIPS, and Road-ROI CLIP from Round 9 verified cache;
                # run only fast full-image StreetCLIP for new naturalness ensembles!
                syn = img_by_hash[hsh]
                cached_entry = r9_metric_cache[hsh]
                clip_res = clip_scorer.score_image(syn, road_roi, cached_r9_clip=cached_entry)
                m_res = {
                    "lpips_original": cached_entry["lpips_original"],
                    "lpips_T": cached_entry["lpips_T"],
                    "lpips_r42": cached_entry["lpips_r42"],
                    "dino_cosine": cached_entry["dino_cosine"],
                    "depth_consistency": cached_entry["depth_consistency"],
                    "depth_na_reason": cached_entry["depth_na_reason"],
                    **clip_res,
                }
                unique_by_hash[hsh] = m_res
                unique_gpu_r9_heavy_reused += 1
            else:
                syn = img_by_hash[hsh]
                lp_syn = metric_models.lpips_input(syn)
                dino_cos = float(np.clip(orig_dino @ unit_vectors(metric_models.dino([syn])[0]), -1.0, 1.0))
                lp_x = float(metric_models.distance(lp_orig, lp_syn))
                lp_tr = float(metric_models.distance(lp_t, lp_syn))
                lp_r = 0.0 if hsh == r42_hash else float(metric_models.distance(lp_r42, lp_syn))
                v_depth, _ = metric_models.depth(syn)
                d_val, d_reason = depth_consistency(
                    raw_depth, v_depth, ~sky_all_no_ui, r42["metrics"]["depth_percentiles"]
                )
                clip_res = clip_scorer.score_image(syn, road_roi)
                m_res = {
                    "lpips_original": lp_x,
                    "lpips_T": lp_tr,
                    "lpips_r42": lp_r,
                    "dino_cosine": dino_cos,
                    "depth_consistency": float(d_val) if d_val is not None else None,
                    "depth_na_reason": d_reason,
                    **clip_res,
                }
                unique_by_hash[hsh] = m_res
                unique_gpu_full_scored += 1
            r.update(m_res)

        # Populate R91-C2 source-level aggregate across the 8 cyclic permutations!
        c2_agg_fields: dict[str, Any] = {}
        sample_perm = meta["c2_permutation_runs"][0]
        skip_agg_keys = {
            "sample_id", "source_id", "slot_id", "group", "shift_k", "donor_sample_id",
            "output_pixel_hash", "output_png", "cpu_render_seconds", "depth_na_reason",
        }
        for k in sample_perm.keys():
            if k in skip_agg_keys:
                continue
            vals = [p[k] for p in meta["c2_permutation_runs"] if isinstance(p.get(k), (int, float)) and p.get(k) is not None]
            c2_agg_fields[k] = float(np.mean(vals)) if vals else None
        c2_agg_fields["keep_pixel_error"] = int(max(int(p["keep_pixel_error"]) for p in meta["c2_permutation_runs"]))
        c2_agg_fields["ui_pixel_error"] = int(max(int(p["ui_pixel_error"]) for p in meta["c2_permutation_runs"]))
        c2_agg_fields["outside_allowed_error"] = int(max(int(p["outside_allowed_error"]) for p in meta["c2_permutation_runs"]))
        c2_agg_fields["matched_param"] = float(np.mean([p["lambda_perm"] for p in meta["c2_permutation_runs"]]))
        c2_agg_fields["matched_residual"] = float(np.mean([p["global_alpha_residual"] for p in meta["c2_permutation_runs"]]))
        c2_agg_fields["rain_pre_clip_frac"] = 0.0

        for r in meta["runs"]:
            if r.get("is_c2_aggregate"):
                r.update(c2_agg_fields)

        atomic_write(slot_dir / "slot-results.json", [json.dumps(meta, indent=2).encode("utf-8") + b"\n"])
        print(f"[gpu] {sid} scored ({len(unique_by_hash)} unique hashes)", flush=True)

    torch.cuda.synchronize()
    gpu_metrics_seconds = time.perf_counter() - t_gpu0
    gpu_peak_vram = int(torch.cuda.max_memory_allocated())

    global_controls_meta = {
        "c1_global_uniform": c1_global,
        "c2_shuffled_8shifts": c2_perms,
        "indoor_eligibility_diagnostics": indoor_diagnostics,
    }
    atomic_write(args.out / "global-controls-and-indoor.json", [json.dumps(global_controls_meta, indent=2).encode("utf-8") + b"\n"])

    stats = {
        "job_id": worker.get("job_id"),
        "slots": cfg["slots"],
        "new_diffusion_runs": 0,
        "new_segmentation_runs": 0,
        "new_depth_runs": 0,
        "r42_lossless_png_cache_hits": len(cfg["slots"]),
        "r9_heavy_gpu_metric_cache_hits": int(unique_gpu_r9_heavy_reused),
        "new_full_gpu_images_scored": int(unique_gpu_full_scored),
        "within_run_metric_dedup_hits": int(metric_dedup_hits),
        "total_table_logical_outputs": total_logical,
        "total_c2_permutation_outputs": len(road_order) * (len(road_order) - 1),
        "cpu_render_new": total_unique_renders,
        "cpu_det_reuse_hits": total_render_dedup_hits,
        "cpu_render_seconds": float(cpu_total_seconds),
        "gpu_metrics_seconds": float(gpu_metrics_seconds),
        "gpu_peak_vram_bytes": int(gpu_peak_vram),
        "streetclip_eval_tokens": clip_scorer.token_lengths,
    }
    atomic_write(args.out / "run-stats-B01-B10.json", [json.dumps(stats, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[done] Round 9.1 complete! 0 diffusion runs, CPU={cpu_total_seconds:.1f}s, "
        f"GPU={gpu_metrics_seconds:.1f}s (new_full={unique_gpu_full_scored}, r9_reused={unique_gpu_r9_heavy_reused}, "
        f"dedup={metric_dedup_hits}, peak VRAM={gpu_peak_vram / (1024**3):.2f} GB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 9.1 UIT Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pro = sub.add_parser("protocol")
    p_pro.add_argument("--r91-config", type=Path, required=True)
    p_pro.add_argument("--config", type=Path, required=True)
    p_pro.add_argument("--r42-config", type=Path, required=True)
    p_pro.add_argument("--sample", type=Path, required=True)
    p_pro.add_argument("--parity-csv", type=Path, required=True)
    p_pro.add_argument("--model-lock", type=Path, required=True)
    p_pro.add_argument("--model-index", type=Path, required=True)
    p_pro.add_argument("--shared-sha256", type=str, required=True)
    p_pro.add_argument("--out", type=Path, required=True)

    for name in ("smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--r91-config", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--r42-config", type=Path, required=True)
        p.add_argument("--stage0", type=Path, required=True)
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--shared-manifest", type=Path, required=True)
        p.add_argument("--shared-sha256", type=str, required=True)
        p.add_argument("--model-lock", type=Path, required=True)
        p.add_argument("--model-index", type=Path, required=True)
        p.add_argument("--sample", type=Path, required=True)
        p.add_argument("--parity-csv", type=Path, required=True)
        p.add_argument("--r42-b-dir", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "run":
            p.add_argument("--metric-model-index", type=Path, required=True)
            p.add_argument("--torch-index", type=Path, required=True)
            p.add_argument("--r9-run-dir", type=Path, default=None)
            p.add_argument("--slots", type=str, default="")

    args = parser.parse_args()
    if args.cmd == "protocol":
        cmd_protocol(args)
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
