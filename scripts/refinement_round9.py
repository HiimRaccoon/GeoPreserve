"""UIT runner for experimental Phase 5 Round 9:
Geographic Evidence-Guided Wet Surface & Rain Streak Rendering.

Subcommands:
  - protocol : Lock immutable protocol-manifest.json, seed-manifest.json, and verify
               StreetCLIP evaluation prompt tokenization (truncation=False, <= 77)
               + software versions BEFORE execution.
  - smoke    : Verify 10/10 cached R4.2 B01-B10 lossless PNG outputs match published
               R4.2 pixel hashes bit-exact, verify Depth Anything V2 near-far direction
               (D=1 near, D=0 far) on all 10 slots, and run live CPU rendering smoke on
               B03 (empty M_W control) and B04 (all main variants + controls C1..C6).
  - run      : Execute all 10 slots (B01-B10) x 20 variants x 3 procedural rain seeds
               = 600 logical outputs using ZERO new SD1.5 / ControlNet / segmentation /
               depth inferences. Computes GPU metrics (DINOv3, Depth, LPIPS, StreetCLIP
               full + road ROI) with pixel-hash deduplication.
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
    IndependentRainCLIP,
    R9_ALGORITHM_VERSION,
    R9_ALL_VARIANTS,
    apply_brightness_only_control,
    apply_cascaders_original_wet,
    apply_geocera_wet,
    apply_uniform_wet_matched,
    build_road_masks,
    composite_rain_streaks,
    compute_inward_feather,
    compute_road_roi_bbox,
    compute_round9_pixel_metrics,
    derive_round9_seeds,
    finalize_uint8_output,
    get_image_brightness_cascaders,
    load_round9_config,
    match_depth_free_rain_opacity,
    normalize_depth_r9,
    precompute_wet_surface,
    render_rain_mask,
    round9_output_cache_key,
    sample_rain_random_state,
    verify_depth_near_far_direction,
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


def _find_r42_lossless_png(r42_b_dir: Path, sample_id: str, expected_hash: str, shape: tuple[int, int]) -> tuple[np.ndarray, Path]:
    """Locate and verify cached R4.2 lossless PNG (never JPEG) against published SHA-256."""
    candidates = [
        r42_b_dir / sample_id / "cpu-composite.png",
        r42_b_dir / f"{sample_id}.png",
        r42_b_dir / sample_id / f"{sample_id}.png",
    ]
    for path in candidates:
        if path.exists():
            arr = read_png(path, shape)
            got = pixel_hash(arr)
            if got != expected_hash:
                raise RuntimeError(
                    f"Cached R4.2 PNG hash mismatch for {sample_id} at {path}: got {got} != expected {expected_hash}"
                )
            return arr, path
    raise FileNotFoundError(
        f"Missing cached lossless R4.2 PNG for {sample_id} under {r42_b_dir}. "
        f"Refusing to fall back to JPEG or silently re-run diffusion!"
    )


def _software_versions() -> dict[str, str]:
    import PIL
    vers = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
    }
    for mod in ("scipy", "torch", "transformers", "diffusers", "lpips"):
        try:
            m = __import__(mod)
            vers[mod] = str(getattr(m, "__version__", "installed"))
        except Exception:
            vers[mod] = "not_installed"
    return vers


def cmd_protocol(args: argparse.Namespace) -> None:
    r9_cfg = load_round9_config(args.r9_config)
    sample_rows = _load_sample_rows(args.sample, r9_cfg["slots"])
    r42_hashes_all = _load_r42_reference_hashes(args.parity_csv)
    r42_hashes = {sid: r42_hashes_all[sid] for sid in r9_cfg["slots"]}

    # Verify StreetCLIP evaluation prompt tokenization (offline, CPU only)
    from transformers import CLIPTokenizer

    model_index = json.loads(Path(args.model_index).read_text(encoding="utf-8"))
    sc_entry = model_index["streetclip"]
    sc_path = sc_entry["path"] if isinstance(sc_entry, dict) else sc_entry
    tokenizer = CLIPTokenizer.from_pretrained(sc_path, local_files_only=True)
    eval_tok: dict[str, Any] = {}
    all_ok = True
    for key in ("rainy_weather", "clear_dry", "wet_road", "dry_road", "natural_photo", "artificial_filter"):
        prompts = list(r9_cfg["evaluation"]["streetclip_prompts"][key])
        lens = [len(ids) for ids in tokenizer(prompts, truncation=False).input_ids]
        ok = max(lens) <= 77
        all_ok = all_ok and ok
        eval_tok[key] = {"prompts": prompts, "lengths": lens, "max": max(lens), "within_77": ok}

    if not all_ok:
        raise RuntimeError(f"StreetCLIP eval prompt exceeded 77 tokens: {eval_tok}")

    seed_manifest = []
    for row in sample_rows:
        sid = row["sample_id"]
        seeds = derive_round9_seeds(sid, row["slot_id"], r9_cfg)
        seed_manifest.append({
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "group": row["group"],
            "r42_diffusion_noise_seed": int(row["noise_seed"]),
            "procedural_rain_seeds": {f"s{rep}": int(seeds[rep]) for rep in r9_cfg["replicates"]},
        })

    protocol = {
        "experiment_id": r9_cfg["experiment_id"],
        "algorithm_version": R9_ALGORITHM_VERSION,
        "locked_before_generation": True,
        "reference_repository": r9_cfg["reference_repository"],
        "slots": r9_cfg["slots"],
        "n_slots": len(r9_cfg["slots"]),
        "n_variants": len(R9_ALL_VARIANTS),
        "n_replicates": len(r9_cfg["replicates"]),
        "total_logical_outputs": len(r9_cfg["slots"]) * len(R9_ALL_VARIANTS) * len(r9_cfg["replicates"]),
        "fixed_r42_condition_b": r9_cfg["fixed_r42_condition_b"],
        "wet_surface": r9_cfg["wet_surface"],
        "rain_streaks": r9_cfg["rain_streaks"],
        "variants": r9_cfg["variants"],
        "streetclip_eval_tokens": eval_tok,
        "all_eval_tokens_within_77": all_ok,
        "software_versions": _software_versions(),
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round9_experimental.json": file_checksum(args.r9_config),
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
    print(f"[protocol] Locked Round 9 protocol ({protocol['total_logical_outputs']} logical outputs, tokens<=77 OK)", flush=True)


def cmd_smoke(args: argparse.Namespace) -> None:
    """Verify 10/10 R4.2 lossless PNG cache parity, depth direction, and live CPU smoke on B03 & B04."""
    r9_cfg = load_round9_config(args.r9_config)
    r42 = load_config(args.r42_config).scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, r9_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    parity_checks = []
    depth_checks = []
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
        m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
        labels = [item["semantic_label"] for item in regions]
        sky_all, _ = build_sky_inpaint_mask(masks, labels, caps, ui)
        raw_depth = data.depth(row["source_id"])
        depth_norm, dinfo = normalize_depth_r9(raw_depth, tuple(r9_cfg["rain_streaks"]["depth_percentiles"]))
        vdir = verify_depth_near_far_direction(depth_norm, m_road_full, sky_all)
        depth_checks.append({
            "sample_id": sid,
            "m_road_full_frac": float(m_road_full.sum()) / float((~ui).sum()),
            "m_w_frac": float(m_w.sum()) / float((~ui).sum()),
            "m_r_frac": float(((caps == INPAINT) & (~ui)).sum()) / float((~ui).sum()),
            **dinfo,
            **vdir,
        })
        if dinfo["degenerate"] or not vdir["near_is_high_verified"]:
            raise RuntimeError(f"Depth verification failed on {sid}: {dinfo} {vdir}")

        if sid in ("B03", "B04"):
            _, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "B", r42["generation"])
            f_lin = linear(r42_u8.astype(np.float32) / np.float32(255.0))
            m_s = (caps == INPAINT) & (~ui)
            f_w = compute_inward_feather(m_w, caps, regions, masks, grid=3, grid_radius=24)
            f_r = compute_inward_feather(m_s, caps, regions, masks, grid=3, grid_radius=24)
            wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, smoothed_s, ui, r9_cfg)
            f_r91, a_r91, _ = apply_geocera_wet(f_lin, wet_pre, 0.50)
            u8_r91 = finalize_uint8_output(f_r91, r42_u8, m_w)
            u8_c1, _, _ = apply_cascaders_original_wet(r42_u8, m_road_full, m_w, r9_cfg)
            f_c2, _, d_c2 = apply_uniform_wet_matched(f_lin, wet_pre, a_r91)
            u8_c2 = finalize_uint8_output(f_c2, r42_u8, m_w)
            f_c3, d_c3 = apply_brightness_only_control(f_lin, wet_pre, f_r91)
            u8_c3 = finalize_uint8_output(f_c3, r42_u8, m_w)

            seed0 = derive_round9_seeds(sid, row["slot_id"], r9_cfg)[0]
            rstate = sample_rain_random_state(h, w, seed0, r9_cfg)
            br = get_image_brightness_cascaders(r42_u8.astype(np.float32) / 255.0)
            a_da, _ = render_rain_mask(depth_norm, rstate, 20, br, r9_cfg, use_depth=True)
            a_df, _ = render_rain_mask(depth_norm, rstate, 20, br, r9_cfg, use_depth=False)
            f_r92, a_safe_r92, _ = composite_rain_streaks(f_lin, a_da, m_s, f_r, mode="exposure")
            u8_r92 = finalize_uint8_output(f_r92, r42_u8, m_s)
            f_r93, _, _ = composite_rain_streaks(f_r91, a_da, m_s, f_r, mode="exposure")
            u8_r93 = finalize_uint8_output(f_r93, r42_u8, m_s)
            a_df_m, d_c4 = match_depth_free_rain_opacity(a_df, float(a_safe_r92.sum()), m_s, f_r)
            f_c4, _, _ = composite_rain_streaks(f_lin, a_df_m, m_s, f_r, mode="depth_free")
            u8_c4 = finalize_uint8_output(f_c4, r42_u8, m_s)
            f_c5, _, _ = composite_rain_streaks(f_lin, a_da, m_s, f_r, mode="additive")
            u8_c5 = finalize_uint8_output(f_c5, r42_u8, m_s)
            f_c6, _, _ = composite_rain_streaks(f_r91, a_da, ~ui, np.ones_like(f_r), mode="full_frame")
            u8_c6 = finalize_uint8_output(f_c6, r42_u8, ~ui)

            if sid == "B03":
                assert not m_w.any(), "Expected B03 to have empty M_W!"
                for name, arr in (("R9.1", u8_r91), ("R9-C1", u8_c1), ("R9-C2", u8_c2), ("R9-C3", u8_c3)):
                    assert pixel_hash(arr) == r42_hashes[sid], f"B03 {name} must be bit-exact with R9.0!"
                assert pixel_hash(u8_r93) == pixel_hash(u8_r92), "B03 R9.3 must equal R9.2!"
            else:
                assert m_w.any(), "Expected B04 to have non-empty M_W!"
                for name, arr in (("R9.1", u8_r91), ("R9-C1", u8_c1), ("R9-C2", u8_c2), ("R9-C3", u8_c3), ("R9.2", u8_r92), ("R9.3", u8_r93), ("R9-C4", u8_c4), ("R9-C5", u8_c5)):
                    assert pixel_hash(arr) != r42_hashes[sid], f"B04 {name} should modify allowed pixels!"
                    k_err = int(np.abs(arr[caps == KEEP].astype(np.int16) - r42_u8[caps == KEEP]).max(initial=0))
                    u_err = int(np.abs(arr[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                    assert k_err == 0 and u_err == 0, f"B04 {name} violated Keep/UI: {k_err}/{u_err}"
                c6_k = int(np.abs(u8_c6[caps == KEEP].astype(np.int16) - r42_u8[caps == KEEP]).max(initial=0))
                c6_u = int(np.abs(u8_c6[ui].astype(np.int16) - rgb[ui]).max(initial=0))
                assert c6_u == 0 and c6_k > 0, f"B04 R9-C6 check failed: keep={c6_k}, ui={c6_u}"

            smoke_checks.append({
                "sample_id": sid,
                "m_w_pixels": int(m_w.sum()),
                "c2_alpha_residual": float(d_c2.get("alpha_sum_residual", 0.0)),
                "c3_luma_residual": float(d_c3.get("luma_delta_residual", 0.0)),
                "c4_opacity_residual": float(d_c4.get("opacity_sum_residual", 0.0)),
                "passed": True,
            })

    summary = {
        "job_id": worker_metadata().get("job_id"),
        "all_10_r42_cache_bit_exact": len(parity_checks) == 10,
        "all_10_depth_direction_verified": all(d["near_is_high_verified"] and not d["degenerate"] for d in depth_checks),
        "all_smoke_passed": all(s["passed"] for s in smoke_checks),
        "parity_checks": parity_checks,
        "depth_checks": depth_checks,
        "smoke_checks": smoke_checks,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "smoke-verification.json", [json.dumps(summary, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[smoke] ALL PASSED: 10/10 R4.2 lossless PNG cache bit-exact, "
        f"10/10 depth near=1/far=0 verified, B03 & B04 live smoke OK!",
        flush=True,
    )


def cmd_run(args: argparse.Namespace) -> None:
    """Execute full Round 9 matrix: Phase A (CPU procedural rendering) + Phase B (GPU metrics)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    r9_cfg = load_round9_config(args.r9_config)
    cfg_sha = digest(canonical_bytes(r9_cfg))
    r42 = load_config(args.r42_config).scientific
    worker = worker_metadata()
    data = LockedSources(args)

    selected_ids = [s.strip() for s in args.slots.split(",") if s.strip()] if args.slots else list(r9_cfg["slots"])
    rows = _load_sample_rows(args.sample, selected_ids)
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    # ------------------------------------------------------------------
    # Phase A: CPU procedural rendering (0 SD1.5 / ControlNet inferences!)
    # ------------------------------------------------------------------
    t_cpu0 = time.perf_counter()
    slot_meta_map: dict[str, dict[str, Any]] = {}
    total_logical = 0
    total_unique_renders = 0
    total_render_dedup_hits = 0

    for row in rows:
        t_slot0 = time.perf_counter()
        sid = row["sample_id"]
        slot_dir = args.out / "slots" / sid
        slot_dir.mkdir(parents=True, exist_ok=True)
        unique_dir = slot_dir / "unique_pngs"
        unique_dir.mkdir(parents=True, exist_ok=True)

        rgb, regions, masks, protected, ui = data.source(row["source_id"])
        h, w = rgb.shape[:2]
        r42_u8, r42_path = _find_r42_lossless_png(args.r42_b_dir, sid, r42_hashes[sid], (h, w))
        ref_t = reference(rgb, row["gain"], ui)

        caps = permissions(regions, masks, protected, "B3", "B")
        raw_s, smoothed_s, _ = strength_maps(caps, regions, masks, "B3", "B", r42["generation"])
        m_road_full, m_w = build_road_masks(regions, masks, caps, ui)
        m_s = (caps == INPAINT) & (~ui)
        labels = [item["semantic_label"] for item in regions]
        sky_all, m_sky = build_sky_inpaint_mask(masks, labels, caps, ui)

        raw_depth = data.depth(row["source_id"])
        depth_norm, dinfo = normalize_depth_r9(raw_depth, tuple(r9_cfg["rain_streaks"]["depth_percentiles"]))
        vdir = verify_depth_near_far_direction(depth_norm, m_road_full, sky_all)
        depth_sha = digest(raw_depth.tobytes())

        f_lin = linear(r42_u8.astype(np.float32) / np.float32(255.0))
        f_w = compute_inward_feather(m_w, caps, regions, masks, grid=3, grid_radius=24)
        f_r = compute_inward_feather(m_s, caps, regions, masks, grid=3, grid_radius=24)
        wet_pre = precompute_wet_surface(f_lin, m_road_full, m_w, f_w, smoothed_s, ui, r9_cfg)
        brightness_r42 = get_image_brightness_cascaders(r42_u8.astype(np.float32) / np.float32(255.0))

        # Precompute deterministic wet surfaces ONCE per slot
        wet_lin_by_key: dict[str, np.ndarray] = {"none": f_lin}
        wet_diag_by_key: dict[str, dict[str, Any]] = {"none": {}}
        alpha_w_r91 = np.zeros((h, w), dtype=np.float32)
        for lw_key, lw_val in (("0.25", 0.25), ("0.50", 0.50), ("0.75", 0.75)):
            fw_l, aw_l, dw_l = apply_geocera_wet(f_lin, wet_pre, lw_val, use_xai_q=True)
            wet_lin_by_key[f"geocera_{lw_key}"] = fw_l
            wet_diag_by_key[f"geocera_{lw_key}"] = dw_l
            if lw_key == "0.50":
                alpha_w_r91 = aw_l

        c1_u8, c1_alpha, c1_diag = apply_cascaders_original_wet(r42_u8, m_road_full, m_w, r9_cfg)
        c2_lin, c2_alpha, c2_diag = apply_uniform_wet_matched(f_lin, wet_pre, alpha_w_r91)
        c3_lin, c3_diag = apply_brightness_only_control(f_lin, wet_pre, wet_lin_by_key["geocera_0.50"])

        # Save lossless reference & diagnostic artifacts for gallery export
        atomic_write(slot_dir / "original.png", [png_bytes(rgb)])
        atomic_write(slot_dir / "T.png", [png_bytes(ref_t)])
        atomic_write(slot_dir / "R42.png", [png_bytes(r42_u8)])
        # Permissions RGB: K=red, L=yellow, R_sky=cyan, R_road=blue, R_other=green, UI=black
        perm_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        perm_rgb[caps == KEEP] = [200, 60, 60]
        perm_rgb[caps == LIGHT] = [230, 195, 55]
        perm_rgb[(caps == INPAINT) & (~m_w) & (~m_sky)] = [60, 190, 90]
        perm_rgb[m_sky] = [60, 195, 225]
        perm_rgb[m_w] = [45, 115, 245]
        perm_rgb[ui] = [0, 0, 0]
        atomic_write(slot_dir / "permissions.png", [png_bytes(perm_rgb)])
        atomic_write(slot_dir / "reflection_rb.png", [png_bytes(rgb_bytes(wet_pre.r_b))])
        np.save(slot_dir / "strength.npy", smoothed_s.astype(np.float32))
        np.save(slot_dir / "q_w.npy", wet_pre.q_w.astype(np.float32))
        np.save(slot_dir / "alpha_w_r91.npy", alpha_w_r91.astype(np.float32))
        np.save(slot_dir / "base_bf.npy", wet_pre.b_f.astype(np.float32))
        np.save(slot_dir / "detail_df.npy", wet_pre.d_f.astype(np.float32))
        np.save(slot_dir / "depth_norm.npy", depth_norm.astype(np.float32))
        np.save(slot_dir / "m_w.npy", m_w)
        np.save(slot_dir / "m_road_full.npy", m_road_full)

        # Deterministic seeds & shared random fields per replicate
        seeds = derive_round9_seeds(sid, row["slot_id"], r9_cfg)
        rain_states: dict[int, Any] = {}
        rain_masks_da: dict[tuple[int, int], tuple[np.ndarray, dict[str, Any]]] = {}
        rain_masks_df: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}

        for rep in r9_cfg["replicates"]:
            rstate = sample_rain_random_state(h, w, seeds[rep], r9_cfg)
            rain_states[rep] = rstate
            for rint in r9_cfg["rain_streaks"]["intensity_levels"]:
                rain_masks_da[(rep, int(rint))] = render_rain_mask(depth_norm, rstate, float(rint), brightness_r42, r9_cfg, use_depth=True)
            # Depth-free rain mask at main intensity 20
            rain_masks_df[rep] = render_rain_mask(None, rstate, float(r9_cfg["rain_streaks"]["main_intensity"]), brightness_r42, r9_cfg, use_depth=False)
            if rep == 0:
                a_r20_s0 = rain_masks_da[(0, 20)][0]
                np.save(slot_dir / "rain_mask_r20_s0.npy", (a_r20_s0 * m_s * f_r).astype(np.float32))

        saved_unique_png: dict[str, str] = {}
        det_cache: dict[str, tuple[np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        runs_for_slot: list[dict[str, Any]] = []

        for rep in r9_cfg["replicates"]:
            rstate = rain_states[rep]
            # Precompute R9.2 A_safe sum for R9-C4 opacity matching
            a_da_20 = rain_masks_da[(rep, 20)][0]
            _, a_safe_r92_ref, _ = composite_rain_streaks(f_lin, a_da_20, m_s, f_r, mode="exposure")
            r92_target_opacity_sum = float(a_safe_r92_ref.sum())

            for vname in R9_ALL_VARIANTS:
                vspec = r9_cfg["variants"][vname]
                t_v0 = time.perf_counter()
                wet_mode = vspec["wet_mode"]
                rain_mode = vspec["rain_mode"]
                lw = float(vspec["lambda_w"])
                rint = int(vspec["intensity"])
                is_det = bool(vspec["deterministic"])

                if is_det and vname in det_cache:
                    out_u8, extra_diag, pix_metrics, comp_meta = det_cache[vname]
                    render_dt = 0.0
                    cache_kind = "deterministic_reuse"
                    total_render_dedup_hits += 1
                else:
                    # 1) Wet stage
                    wet_diag: dict[str, Any] = {}
                    rain_diag: dict[str, Any] = {}
                    control_diag: dict[str, Any] = {}
                    a_safe_map: np.ndarray | None = None

                    if wet_mode == "none":
                        f_stage1 = f_lin
                        allowed_mask = m_s if rain_mode != "none" else np.zeros((h, w), dtype=bool)
                    elif wet_mode == "geocera":
                        k_w = f"geocera_{lw:.2f}"
                        f_stage1 = wet_lin_by_key[k_w]
                        wet_diag = dict(wet_diag_by_key[k_w])
                        allowed_mask = m_w if rain_mode == "none" else (m_s if rain_mode != "full_frame" else (~ui))
                    elif wet_mode == "cascaders_orig":
                        out_u8 = c1_u8
                        f_stage1 = linear(c1_u8.astype(np.float32) / 255.0)
                        control_diag = dict(c1_diag)
                        allowed_mask = m_w
                    elif wet_mode == "uniform_matched":
                        f_stage1 = c2_lin
                        wet_diag = dict(c2_diag)
                        control_diag = {
                            "matched_lambda_u": c2_diag.get("matched_lambda_u"),
                            "alpha_sum_residual": c2_diag.get("alpha_sum_residual"),
                        }
                        allowed_mask = m_w
                    elif wet_mode == "brightness_matched":
                        f_stage1 = c3_lin
                        control_diag = dict(c3_diag)
                        allowed_mask = m_w
                    else:
                        raise ValueError(f"Unknown wet_mode: {wet_mode}")

                    # 2) Rain streaks stage
                    if rain_mode == "none":
                        if wet_mode != "cascaders_orig":
                            out_u8 = finalize_uint8_output(f_stage1, r42_u8, allowed_mask)
                    elif rain_mode == "exposure":
                        a_raw, rmeta = rain_masks_da[(rep, rint)]
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_raw, m_s, f_r, mode="exposure")
                        out_u8 = finalize_uint8_output(f_final, r42_u8, m_s)
                        rain_diag = {**cmeta, "raw_pre_clip_frac": rmeta["pre_clip_frac"]}
                        allowed_mask = m_s
                    elif rain_mode == "additive":
                        a_raw, rmeta = rain_masks_da[(rep, rint)]
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_raw, m_s, f_r, mode="additive")
                        out_u8 = finalize_uint8_output(f_final, r42_u8, m_s)
                        rain_diag = {**cmeta, "raw_pre_clip_frac": rmeta["pre_clip_frac"]}
                        allowed_mask = m_s
                    elif rain_mode == "depth_free":
                        a_df_raw, rmeta = rain_masks_df[rep]
                        a_df_matched, df_match_diag = match_depth_free_rain_opacity(a_df_raw, r92_target_opacity_sum, m_s, f_r)
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_df_matched, m_s, f_r, mode="depth_free")
                        out_u8 = finalize_uint8_output(f_final, r42_u8, m_s)
                        rain_diag = {**cmeta, "raw_pre_clip_frac": rmeta["pre_clip_frac"]}
                        control_diag = dict(df_match_diag)
                        allowed_mask = m_s
                    elif rain_mode == "full_frame":
                        a_raw, rmeta = rain_masks_da[(rep, rint)]
                        full_m = ~ui
                        f_final, a_safe_map, cmeta = composite_rain_streaks(f_stage1, a_raw, full_m, np.ones_like(f_r), mode="full_frame")
                        out_u8 = finalize_uint8_output(f_final, r42_u8, full_m)
                        rain_diag = {**cmeta, "raw_pre_clip_frac": rmeta["pre_clip_frac"]}
                        allowed_mask = full_m
                    else:
                        raise ValueError(f"Unknown rain_mode: {rain_mode}")

                    render_dt = time.perf_counter() - t_v0
                    pix_metrics = compute_round9_pixel_metrics(
                        out_u8, r42_u8, ref_t, rgb, caps, ui, allowed_mask, m_w,
                        (~ui if rain_mode == "full_frame" else m_s), depth_norm, a_safe_map,
                    )

                    # Hard invariant assertions
                    if pix_metrics["ui_pixel_error"] != 0:
                        raise RuntimeError(f"UI invariant violated on {sid} {vname} s{rep}: {pix_metrics['ui_pixel_error']}")
                    if pix_metrics["outside_allowed_error"] != 0:
                        raise RuntimeError(f"Outside-allowed invariant violated on {sid} {vname} s{rep}")
                    if vname != "R9-C6" and pix_metrics["keep_pixel_error"] != 0:
                        raise RuntimeError(f"Keep invariant violated on {sid} {vname} s{rep}: {pix_metrics['keep_pixel_error']}")
                    if vname == "R9.0" and pixel_hash(out_u8) != r42_hashes[sid]:
                        raise RuntimeError(f"R9.0 parity failed on {sid}!")

                    extra_diag = {
                        "wet_pre_clip_frac": wet_diag.get("pre_clip_frac", control_diag.get("pre_clip_frac", 0.0)),
                        "wet_sat_high_frac": wet_diag.get("sat_high_frac", 0.0),
                        "wet_gain_p05": wet_diag.get("gain_p05"),
                        "wet_gain_p50": wet_diag.get("gain_p50"),
                        "wet_gain_p95": wet_diag.get("gain_p95"),
                        "wet_gain_p99": wet_diag.get("gain_p99"),
                        "wet_gain_max": wet_diag.get("gain_max"),
                        "wet_gain_gt2_frac": wet_diag.get("gain_gt2_frac", 0.0),
                        "wet_alpha_mean": wet_diag.get("alpha_mean", control_diag.get("cascaders_alpha_mean_mw", 0.0)),
                        "wet_alpha_sum": wet_diag.get("alpha_sum", control_diag.get("cascaders_alpha_sum_mw", 0.0)),
                        "rain_pre_clip_frac": rain_diag.get("pre_clip_frac", 0.0),
                        "matched_param": (
                            control_diag.get("matched_lambda_u")
                            if "matched_lambda_u" in control_diag
                            else (
                                control_diag.get("matched_scalar_gain")
                                if "matched_scalar_gain" in control_diag
                                else control_diag.get("matched_scale_c")
                            )
                        ),
                        "matched_residual": (
                            control_diag.get("alpha_sum_residual")
                            if "alpha_sum_residual" in control_diag
                            else (
                                control_diag.get("luma_delta_residual")
                                if "luma_delta_residual" in control_diag
                                else control_diag.get("opacity_sum_residual")
                            )
                        ),
                    }
                    comp_meta = {"wet_diag": wet_diag, "rain_diag": rain_diag, "control_diag": control_diag}
                    cache_kind = "rendered_new"
                    total_unique_renders += 1
                    if is_det:
                        det_cache[vname] = (out_u8, extra_diag, pix_metrics, comp_meta)

                out_pix = pixel_hash(out_u8)
                if out_pix not in saved_unique_png:
                    png_path = unique_dir / f"{out_pix[:16]}.png"
                    atomic_write(png_path, [png_bytes(out_u8)])
                    saved_unique_png[out_pix] = str(png_path)

                ckey = round9_output_cache_key(
                    sample_id=sid,
                    r42_pixel_hash=r42_hashes[sid],
                    depth_sha256=depth_sha,
                    variant=vname,
                    variant_spec=vspec,
                    seed_sha256=("deterministic" if is_det else rstate.state_sha256),
                    config_sha256=cfg_sha,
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
                    "r90_parity_bit_exact": (out_pix == r42_hashes[sid]) if vname == "R9.0" else None,
                    "output_pixel_hash": out_pix,
                    "output_png": saved_unique_png[out_pix],
                    "cpu_render_seconds": float(render_dt),
                    **pix_metrics,
                    **extra_diag,
                })
                total_logical += 1

        non_ui_n = max(1, int((~ui).sum()))
        qw_vals = wet_pre.q_w[m_w] if m_w.any() else np.array([], dtype=np.float32)
        aw_vals = alpha_w_r91[m_w] if m_w.any() else np.array([], dtype=np.float32)
        road_roi = compute_road_roi_bbox(m_w, m_road_full, min_size=64)

        slot_meta_map[sid] = {
            "sample_id": sid,
            "source_id": row["source_id"],
            "slot_id": row["slot_id"],
            "group": row["group"],
            "gain": float(row["gain"]),
            "r42_png_path": str(r42_path),
            "r42_expected_pixel_hash": r42_hashes[sid],
            "depth_sha256": depth_sha,
            "depth_info": dinfo,
            "depth_direction": vdir,
            "brightness_r42": float(brightness_r42),
            "has_road_inpaint": bool(m_w.any()),
            "road_roi_bbox": list(road_roi) if road_roi is not None else None,
            "kernel_info": wet_pre.kernel_info,
            "horizon_ys": wet_pre.horizon_ys,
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
                "mean": float(qw_vals.mean()) if qw_vals.size > 0 else None,
                "std": float(qw_vals.std()) if qw_vals.size > 0 else None,
                "median": float(np.median(qw_vals)) if qw_vals.size > 0 else None,
                "min": float(qw_vals.min()) if qw_vals.size > 0 else None,
                "max": float(qw_vals.max()) if qw_vals.size > 0 else None,
            },
            "r91_alpha_w": {
                "mean": float(aw_vals.mean()) if aw_vals.size > 0 else None,
                "std": float(aw_vals.std()) if aw_vals.size > 0 else None,
                "max": float(aw_vals.max()) if aw_vals.size > 0 else None,
                "sum": float(aw_vals.sum()) if aw_vals.size > 0 else 0.0,
            },
            "c1_diag": c1_diag,
            "c2_diag": c2_diag,
            "c3_diag": c3_diag,
            "unique_output_hashes": len(saved_unique_png),
            "slot_cpu_seconds": float(time.perf_counter() - t_slot0),
            "runs": runs_for_slot,
        }
        print(
            f"[cpu] {sid}: {len(runs_for_slot)} logical -> {len(saved_unique_png)} unique hashes "
            f"(M_W={slot_meta_map[sid]['areas']['M_W_frac']*100:.1f}%, {slot_meta_map[sid]['slot_cpu_seconds']:.1f}s)",
            flush=True,
        )

    cpu_total_seconds = time.perf_counter() - t_cpu0
    print(
        f"[cpu] Phase A complete: {total_logical} logical outputs, {total_unique_renders} renders, "
        f"{total_render_dedup_hits} det-reuse hits, {cpu_total_seconds:.1f}s total",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase B: GPU Metrics (DINOv3, Depth, LPIPS, StreetCLIP full + road ROI)
    # ------------------------------------------------------------------
    print(f"[gpu] Starting Phase B (GPU Metrics with pixel-hash dedup) for {len(rows)} slots", flush=True)
    metric_models = Models(SimpleNamespace(
        config=args.config,
        model_index=args.metric_model_index,
        model_lock=args.model_lock,
        torch_index=args.torch_index,
    ))
    sc_assets = LockedModels(data.config, args.model_index, args.model_lock, ["streetclip"])
    clip_scorer = IndependentRainCLIP(sc_assets, r9_cfg)

    torch.cuda.reset_peak_memory_stats()
    t_gpu0 = time.perf_counter()
    unique_gpu_scored = 0
    metric_dedup_hits = 0

    for row in rows:
        sid = row["sample_id"]
        meta = slot_meta_map[sid]
        slot_dir = args.out / "slots" / sid
        shape = (662, 1536)
        rgb = read_png(slot_dir / "original.png", shape)
        ref_t = read_png(slot_dir / "T.png", shape)
        r42_u8 = read_png(slot_dir / "R42.png", shape)
        raw_depth = data.depth(row["source_id"])
        road_roi = tuple(meta["road_roi_bbox"]) if meta["road_roi_bbox"] is not None else None

        _, _, emb_arrays = blob_for(data.shared_root, data.stages["embed-train"][row["source_id"]])
        orig_dino = unit_vectors(emb_arrays["cls"])

        _, seg_meta, seg_packed = blob_for(data.shared_root, data.stages["segment"][row["source_id"]])
        objects, _ = decode_masks(seg_meta, seg_packed)
        labels = [item["semantic_label"] for item in seg_meta["regions"]]
        sky_all_no_ui, _ = build_sky_inpaint_mask(objects, labels, np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=bool))

        meta["orig_clip"] = clip_scorer.score_image(rgb, road_roi)
        meta["ref_t_clip"] = clip_scorer.score_image(ref_t, road_roi)

        lp_orig = metric_models.lpips_input(rgb)
        lp_t = metric_models.lpips_input(ref_t)
        lp_r42 = metric_models.lpips_input(r42_u8)

        unique_by_hash: dict[str, dict[str, Any]] = {}
        img_by_hash: dict[str, np.ndarray] = {}
        for r in meta["runs"]:
            hsh = r["output_pixel_hash"]
            if hsh not in img_by_hash:
                img_by_hash[hsh] = read_png(Path(r["output_png"]), shape)

        r42_hash = meta["r42_expected_pixel_hash"]
        for r in meta["runs"]:
            hsh = r["output_pixel_hash"]
            if hsh in unique_by_hash:
                metric_dedup_hits += 1
                m_res = unique_by_hash[hsh]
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
                unique_gpu_scored += 1
            r.update(m_res)

        atomic_write(slot_dir / "slot-results.json", [json.dumps(meta, indent=2).encode("utf-8") + b"\n"])
        print(f"[gpu] {sid} scored ({len(unique_by_hash)} unique hashes / {len(meta['runs'])} runs)", flush=True)

    torch.cuda.synchronize()
    gpu_metrics_seconds = time.perf_counter() - t_gpu0
    gpu_peak_vram = int(torch.cuda.max_memory_allocated())

    stats = {
        "job_id": worker.get("job_id"),
        "slots": selected_ids,
        "new_diffusion_runs": 0,
        "new_segmentation_runs": 0,
        "new_depth_runs": 0,
        "r42_lossless_png_cache_hits": len(selected_ids),
        "total_logical_outputs": total_logical,
        "cpu_render_new": total_unique_renders,
        "cpu_det_reuse_hits": total_render_dedup_hits,
        "cpu_render_seconds": float(cpu_total_seconds),
        "unique_gpu_images_scored": int(unique_gpu_scored),
        "metric_dedup_hits": int(metric_dedup_hits),
        "gpu_metrics_seconds": float(gpu_metrics_seconds),
        "gpu_peak_vram_bytes": int(gpu_peak_vram),
        "streetclip_eval_tokens": clip_scorer.token_lengths,
    }
    tag = selected_ids[0] if len(selected_ids) == 1 else f"{selected_ids[0]}-{selected_ids[-1]}"
    atomic_write(args.out / f"run-stats-{tag}.json", [json.dumps(stats, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[done] Round 9 complete! 0 diffusion runs, CPU={cpu_total_seconds:.1f}s, "
        f"GPU metrics={gpu_metrics_seconds:.1f}s ({unique_gpu_scored} unique / {metric_dedup_hits} dedup hits, "
        f"peak VRAM={gpu_peak_vram / (1024**3):.2f} GB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 9 UIT Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pro = sub.add_parser("protocol")
    p_pro.add_argument("--r9-config", type=Path, required=True)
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
        p.add_argument("--r9-config", type=Path, required=True)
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
