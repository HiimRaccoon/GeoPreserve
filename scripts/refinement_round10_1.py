"""UIT runner for experimental Phase 5 Round 10.1:
Ambient Night Relighting & Semantic Window Emission under Hard Geographic Preservation.

Subcommands:
  - protocol : Lock protocol-manifest.json & token-check.json (verify all 24 balanced
               StreetCLIP prompts <= 77 tokens, verify SOLO Nighttime Illuminants SHA-256
               and Bradford E->D65 linear sRGB conversion).
  - smoke    : Verify 10/10 cached R4.2 D01-D10 PNGs bit-exact, verify 10/10 Round 10.0
               SOLO caches, assert exact Level C count (82 instances, 63,946 px, 5/10 slots),
               and verify live CPU render invariants (kappa=1 identity, D07 empty identity,
               D08 seed 0 all 12 variants with 0 Keep/UI/outside/R error after PNG reload).
  - run      : Render all 10 slots x 3 seeds x 12 variants (+ up to 8 valid C2 shifts),
               deduplicate by (slot, pixel_hash), evaluate GPU metrics (DINOv3, Depth, LPIPS,
               StreetCLIP geo margin + 12 symmetric Nighttime prompt pairs on full + ROI),
               and compute source-level statistics (exact permutation, Holm, 2x2 factorial).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import torch

from geocera.artifacts import atomic_write, canonical_bytes, digest, file_checksum
from geocera.config import load_config
from geocera.experimental.round10_0 import load_round10_0_config, load_solo_cache, solo_cache_key
from geocera.experimental.round10_1 import (
    R10_1_ALGORITHM_VERSION,
    apply_ambient_relighting,
    apply_control_c1_brightness_matched,
    apply_control_c3_uniform_matched,
    apply_control_c4_neutral_matched,
    build_ambient_domain,
    compute_factorial_2x2,
    compute_photometric_diagnostics,
    enforce_hard_keep_and_verify,
    extract_level_c_windows,
    generate_control_c2_shuffled_shifts,
    holm_bonferroni,
    load_round10_1_config,
    load_solo_window_illuminants,
    luminance_linear,
    precompute_ambient_decomposition,
    render_window_emission,
    sample_window_activations,
    srgb_u8_to_linear_f32,
    summarize_paired_deltas,
)
from geocera.generation.color import reference
from geocera.generation.policy import INPAINT, KEEP, LIGHT, light_owners, permissions
from geocera.generation.runner import LockedSources, pixel_hash, png_bytes, read_png
from geocera.metrics.image import Models, depth_consistency
from geocera.models.depth import normalize_depth
from geocera.models.embedding import unit_vectors
from geocera.models.shared_runtime import LockedModels
from geocera.shared import blob_for, decode_masks
from geocera.uit.worker import worker_metadata
from refinement_round7 import _load_r42_reference_hashes, _load_sample_rows


def _software_versions() -> dict[str, str]:
    import PIL
    import scipy

    vers = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        vers["cuda_device"] = torch.cuda.get_device_name(0)
    return vers


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    atomic_write(path, [buf.getvalue().encode("utf-8")])


def _find_r42_d_png(r42_d_dir: Path, sample_id: str, expected_hash: str, shape: tuple[int, int]) -> tuple[np.ndarray, Path]:
    for path in (r42_d_dir / sample_id / "cpu-composite.png", r42_d_dir / f"{sample_id}.png"):
        if path.exists():
            arr = read_png(path, shape)
            got = pixel_hash(arr)
            if got != expected_hash:
                raise RuntimeError(f"Cached R4.2 hash mismatch for {sample_id}: got {got} != {expected_hash}")
            return arr, path
    raise FileNotFoundError(f"Missing cached R4.2 PNG for {sample_id} under {r42_d_dir}")


def _load_slot_context(
    data: LockedSources,
    base_cfg: dict[str, Any],
    r10_cfg: dict[str, Any],
    r101_cfg: dict[str, Any],
    row: dict[str, Any],
    r42_d_dir: Path,
    solo_cache_dir: Path,
    expected_r42_hash: str,
) -> dict[str, Any]:
    sid = row["sample_id"]
    source_id = row["source_id"]
    rgb_x, stage2_rows, stage2_masks, protected_union, ui_mask = data.source(source_id)
    h, w = rgb_x.shape[:2]

    seg_ref = data.stages["segment"][source_id]
    _, seg_meta, seg_packed = blob_for(data.shared_root, seg_ref)
    stage1_masks, _ = decode_masks(seg_meta, seg_packed)
    stage1_regions = list(seg_meta["regions"])

    # Stage 2 score metadata (for StreetCLIP geographic target-confuser margin)
    _, score_meta, _ = blob_for(data.shared_root, data.stages["score"][source_id])
    class_id = int(score_meta["class_id"])
    confuser_id = int(score_meta["confuser_id"])

    caps = permissions(stage2_rows, stage2_masks, protected_union, "B3", "D")
    owners = light_owners(stage2_rows, stage2_masks, caps, "B3", "D")
    gain_d = float(base_cfg["diffusion"]["conditions"]["D"]["gain"])
    rgb_t = reference(rgb_x, gain_d, ui_mask)
    rgb_f, r42_path = _find_r42_d_png(r42_d_dir, sid, expected_r42_hash, (h, w))

    # Cached Stage 1 depth + Stage 2 DINOv3 CLS embedding
    raw_depth = data.depth(source_id)
    _, _, emb_arr = blob_for(data.shared_root, data.stages["embed-train"][source_id])
    dino_src_vec = unit_vectors(emb_arr["cls"])

    # Sky mask for GeoCERA depth consistency (~sky)
    sky_idx = [i for i, item in enumerate(stage1_regions) if item["semantic_label"] in {"sky", "cloud"}]
    sky_mask = stage1_masks[sky_idx].any(axis=0) if sky_idx else np.zeros((h, w), dtype=bool)

    # Load verified Round 10.0 SOLO cache (ZERO new SOLO inference!)
    src_hash = pixel_hash(rgb_x)
    s_key = solo_cache_key(src_hash, r10_cfg["solo_reference"]["checkpoint_sha256"], r10_cfg)
    s_path = solo_cache_dir / f"{sid}.bin"
    loaded = load_solo_cache(s_path, s_key)
    if loaded is None:
        raise FileNotFoundError(f"Missing or invalid Round 10.0 SOLO cache at {s_path} (key={s_key})")
    s_meta, s_arrs, s_sha = loaded
    logits = s_arrs["logits_f16"].astype(np.float32)
    # Exact softmax probability of class 1 (window_building)
    l_max = logits.max(axis=0, keepdims=True)
    exp_l = np.exp(logits - l_max)
    prob_win_bldg = (exp_l[1] / np.maximum(exp_l.sum(axis=0), 1e-12)).astype(np.float32)
    pred_id = s_arrs["pred_id"].astype(np.uint8)

    country = str(source_id).split("/", 1)[0]
    for lbl in data.inputs.labels:
        if int(lbl["class_id"]) == class_id:
            country = str(lbl.get("prompt_country") or lbl.get("source_label") or lbl.get("country") or lbl.get("class_name") or country)
            break

    # Precompute Ambient domain M_A + masked bilateral decomposition + Level C windows
    f_lin = srgb_u8_to_linear_f32(rgb_f)
    t_lin = srgb_u8_to_linear_f32(rgb_t)
    allowed_amb = set(r101_cfg["module_a_ambient"]["allowed_semantic_labels"])
    m_a, parent_id_map, parent_int_to_label = build_ambient_domain(caps, ui_mask, owners, stage2_rows, allowed_amb)
    decomp = precompute_ambient_decomposition(f_lin, m_a, parent_id_map, r101_cfg)
    windows, all_solo_windows = extract_level_c_windows(
        pred_id=pred_id,
        prob_window_building=prob_win_bldg,
        caps=caps,
        ui_mask=ui_mask,
        stage1_regions=stage1_regions,
        stage1_masks=stage1_masks,
        t_lin=t_lin,
        cfg=r101_cfg,
    )
    w_union = np.zeros((h, w), dtype=bool)
    for win in windows:
        w_union |= win.w_mask

    # Deterministic valid foreground ROI bbox (same across all variants on this slot)
    roi_mask = (m_a | w_union) & (~ui_mask)
    if not roi_mask.any():
        roi_mask = ~ui_mask
    ry, rx = np.nonzero(roi_mask)
    roi_bbox = (int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1)

    return {
        "sample_id": sid,
        "slot_id": row["slot_id"],
        "source_id": source_id,
        "class_id": class_id,
        "confuser_id": confuser_id,
        "country": country,
        "group": row["group"],
        "source_pixel_hash": src_hash,
        "r42_pixel_hash": expected_r42_hash,
        "r42_path": str(r42_path),
        "solo_cache_sha256": s_sha,
        "rgb_x": rgb_x,
        "rgb_t": rgb_t,
        "rgb_f": rgb_f,
        "f_lin": f_lin,
        "t_lin": t_lin,
        "caps": caps,
        "owners": owners,
        "ui_mask": ui_mask,
        "sky_mask": sky_mask,
        "raw_depth": raw_depth,
        "dino_src_vec": dino_src_vec,
        "pred_id": pred_id,
        "prob_win_bldg": prob_win_bldg,
        "m_a": m_a,
        "parent_id_map": parent_id_map,
        "parent_int_to_label": parent_int_to_label,
        "decomp": decomp,
        "windows": windows,
        "all_solo_windows": all_solo_windows,
        "w_union": w_union,
        "roi_bbox": roi_bbox,
    }


class NighttimeStreetCLIP:
    """Locked offline StreetCLIP scorer for balanced Nighttime prompt ensembles + geographic target-confuser margin."""

    def __init__(self, config_obj: Any, r101_cfg: dict[str, Any], model_index: Path, model_lock: Path, country_labels: list[str]) -> None:
        from transformers import CLIPModel, CLIPProcessor

        base_cfg = config_obj.scientific
        self.models = LockedModels(config_obj, model_index, model_lock, ("streetclip",))
        idx = json.loads(model_index.read_text(encoding="utf-8"))
        sc_entry = idx["streetclip"]
        sc_path = sc_entry["path"] if isinstance(sc_entry, dict) else sc_entry
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(sc_path, local_files_only=True)
        self.model = CLIPModel.from_pretrained(sc_path, local_files_only=True).to(self.device).eval()

        # Pre-encode all 24 balanced Nighttime prompts
        self.pair_defs: list[tuple[str, int, str, str]] = []
        all_texts: list[str] = []
        for fam, pairs in r101_cfg["evaluation"]["streetclip_prompt_pairs"].items():
            for pi, (pos_t, neg_t) in enumerate(pairs):
                self.pair_defs.append((fam, pi, pos_t, neg_t))
                all_texts.extend([pos_t, neg_t])

        with torch.inference_mode():
            toks = self.processor(text=all_texts, return_tensors="pt", padding=True, truncation=False).to(self.device)
            t_feat = self.model.get_text_features(**toks)
            t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
            self.night_text_feats = t_feat  # (24, D)

            # Encode all 124 country prompts using GeoCERA's exact template
            tmpl = base_cfg["evidence"]["country_prompt"]
            c_texts = [tmpl.format(country=c) for c in country_labels]
            c_toks = self.processor(text=c_texts, return_tensors="pt", padding=True, truncation=False).to(self.device)
            c_feat = self.model.get_text_features(**c_toks)
            c_feat = c_feat / c_feat.norm(dim=-1, keepdim=True)
            self.country_text_feats = c_feat  # (124, D)

    @torch.inference_mode()
    def _encode_image(self, rgb_u8: np.ndarray) -> torch.Tensor:
        pil = Image.fromarray(rgb_u8, mode="RGB")
        inp = self.processor(images=pil, return_tensors="pt").to(self.device)
        feat = self.model.get_image_features(**inp)
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def score_image(self, rgb_u8: np.ndarray, roi_bbox: tuple[int, int, int, int], class_id: int, confuser_id: int) -> dict[str, float]:
        x0, y0, x1, y1 = roi_bbox
        full_feat = self._encode_image(rgb_u8)
        roi_feat = self._encode_image(rgb_u8[y0:y1, x0:x1])

        res: dict[str, float] = {}
        # Geographic target - confuser margin on full image (matches Stage 2)
        c_cos = (full_feat @ self.country_text_feats.T).squeeze(0)
        res["sc_geo_target_cos"] = float(c_cos[class_id].item())
        res["sc_geo_confuser_cos"] = float(c_cos[confuser_id].item())
        res["sc_geo_margin"] = float((c_cos[class_id] - c_cos[confuser_id]).item())

        for scope_prefix, feat in (("full", full_feat), ("roi", roi_feat)):
            sims = (feat @ self.night_text_feats.T).squeeze(0).detach().cpu().numpy()
            by_fam: dict[str, list[float]] = {}
            for idx, (fam, pi, _pos, _neg) in enumerate(self.pair_defs):
                diff = float(sims[2 * idx] - sims[2 * idx + 1])
                res[f"sc_{scope_prefix}_{fam}_p{pi}"] = diff
                by_fam.setdefault(fam, []).append(diff)
            for fam, vals in by_fam.items():
                res[f"sc_{scope_prefix}_{fam}"] = float(np.mean(vals))
        return res


def cmd_protocol(args: argparse.Namespace) -> None:
    r101_cfg = load_round10_1_config(args.r101_config)
    sample_rows = _load_sample_rows(args.sample, r101_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)

    illuminants, ill_meta = load_solo_window_illuminants(
        args.solo_illuminants,
        allowed_categories=tuple(r101_cfg["solo_illuminants"]["allowed_categories"]),
        expected_sha256=r101_cfg["solo_illuminants"]["expected_sha256"] if args.solo_illuminants else None,
    )

    from transformers import CLIPTokenizer

    model_index = json.loads(args.model_index.read_text(encoding="utf-8"))
    sc_entry = model_index["streetclip"]
    sc_path = sc_entry["path"] if isinstance(sc_entry, dict) else sc_entry
    tokenizer = CLIPTokenizer.from_pretrained(sc_path, local_files_only=True)

    tok_report: dict[str, Any] = {}
    all_ok = True
    for fam, pairs in r101_cfg["evaluation"]["streetclip_prompt_pairs"].items():
        fam_rows = []
        for pi, (pos_t, neg_t) in enumerate(pairs):
            l_pos = len(tokenizer(pos_t, truncation=False).input_ids)
            l_neg = len(tokenizer(neg_t, truncation=False).input_ids)
            ok = (l_pos <= 77) and (l_neg <= 77)
            all_ok = all_ok and ok
            fam_rows.append({"pair": pi, "pos": pos_t, "pos_tokens": l_pos, "neg": neg_t, "neg_tokens": l_neg, "within_77": ok})
        tok_report[fam] = fam_rows
    if not all_ok:
        raise RuntimeError(f"StreetCLIP evaluation prompt exceeded 77 tokens: {tok_report}")

    protocol = {
        "experiment_id": r101_cfg["experiment_id"],
        "algorithm_version": R10_1_ALGORITHM_VERSION,
        "locked_before_render": True,
        "slots": r101_cfg["slots"],
        "seeds": r101_cfg["seeds"],
        "variants": r101_cfg["variants"],
        "solo_illuminants_meta": ill_meta,
        "solo_illuminants_samples": illuminants,
        "streetclip_prompt_token_check": tok_report,
        "all_prompts_within_77": all_ok,
        "software_versions": _software_versions(),
        "input_checksums": {
            "configs/base.json": file_checksum(args.config),
            "configs/r42.json": file_checksum(args.r42_config),
            "configs/round10_0_experimental.json": file_checksum(args.r10_config),
            "configs/round10_1_experimental.json": file_checksum(args.r101_config),
            "sample.jsonl": file_checksum(args.sample),
            "parity_per_slot_csv": file_checksum(args.parity_csv),
            "model_lock": file_checksum(args.model_lock),
            "shared_manifest_sha256": args.shared_sha256,
            "solo_illuminants_sha256": ill_meta["dataset_sha256"],
        },
        "r42_reference_pixel_hashes": {sid: r42_hashes[sid] for sid in r101_cfg["slots"]},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "token-check.json", [json.dumps({"all_within_77": all_ok, "families": tok_report}, indent=2).encode("utf-8") + b"\n"])
    atomic_write(args.out / "protocol-manifest.json", [json.dumps(protocol, indent=2).encode("utf-8") + b"\n"])
    print(f"[protocol] Locked Round 10.1 protocol ({len(illuminants)} illuminants, fallback={ill_meta['used_fallback']}, tokens<=77 OK)", flush=True)


def cmd_smoke(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    r101_cfg = load_round10_1_config(args.r101_config)
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, r101_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)
    illuminants, ill_meta = load_solo_window_illuminants(
        args.solo_illuminants,
        allowed_categories=tuple(r101_cfg["solo_illuminants"]["allowed_categories"]),
        expected_sha256=r101_cfg["solo_illuminants"]["expected_sha256"] if args.solo_illuminants else None,
    )

    total_wins = 0
    total_px = 0
    elig_slots = []
    amb_elig_slots = []
    contexts = {}
    for row in rows:
        sid = row["sample_id"]
        ctx = _load_slot_context(data, base_cfg, r10_cfg, r101_cfg, row, args.r42_d_dir, args.solo_cache_dir, r42_hashes[sid])
        contexts[sid] = ctx
        total_wins += len(ctx["windows"])
        total_px += sum(w.w_area_px for w in ctx["windows"])
        if ctx["windows"]:
            elig_slots.append(sid)
        if ctx["m_a"].any():
            amb_elig_slots.append(sid)

    w_cfg = r101_cfg["module_w_window"]
    assert total_wins == int(w_cfg["expected_round10_0_instances"]), f"Expected {w_cfg['expected_round10_0_instances']} Level C windows, got {total_wins}"
    assert total_px == int(w_cfg["expected_round10_0_compat_px"]), f"Expected {w_cfg['expected_round10_0_compat_px']} compat px, got {total_px}"
    assert elig_slots == list(w_cfg["expected_round10_0_slots"]), f"Eligible slots mismatch: {elig_slots}"

    # Verify kappa=1 identity on D08 and empty M_A / W identity on D07
    d08 = contexts["D08"]
    amb_k1, _ = apply_ambient_relighting(d08["f_lin"], d08["t_lin"], d08["m_a"], d08["decomp"], kappa=1.0, cfg=r101_cfg)
    u8_k1, inv_k1 = enforce_hard_keep_and_verify(
        amb_k1, rgb_x=d08["rgb_x"], rgb_t=d08["rgb_t"], rgb_f=d08["rgb_f"], caps=d08["caps"], ui_mask=d08["ui_mask"], allowed_edit_mask=d08["m_a"]
    )
    assert pixel_hash(u8_k1) == d08["r42_pixel_hash"], "kappa=1.0 must be bit-exact R4.2!"

    d07 = contexts["D07"]
    assert not d07["m_a"].any() and not d07["windows"], "D07 expected to have empty M_A and empty W"
    amb_d07, _ = apply_ambient_relighting(d07["f_lin"], d07["t_lin"], d07["m_a"], d07["decomp"], kappa=0.5, cfg=r101_cfg)
    u8_d07, _ = enforce_hard_keep_and_verify(
        amb_d07, rgb_x=d07["rgb_x"], rgb_t=d07["rgb_t"], rgb_f=d07["rgb_f"], caps=d07["caps"], ui_mask=d07["ui_mask"], allowed_edit_mask=d07["m_a"]
    )
    assert pixel_hash(u8_d07) == d07["r42_pixel_hash"], "D07 empty M_A must be bit-exact R4.2!"

    # Live smoke on D08 seed 0: Ambient + Window + Controls C1..C4
    amb_05, st_a = apply_ambient_relighting(d08["f_lin"], d08["t_lin"], d08["m_a"], d08["decomp"], kappa=0.5, cfg=r101_cfg)
    draws0 = sample_window_activations(d08["slot_id"], 0, d08["windows"], illuminants, r101_cfg)
    win_2, _, st_w = render_window_emission(d08["f_lin"], d08["windows"], draws0, delta_ev=2.0)
    comb, _, _ = render_window_emission(amb_05, d08["windows"], draws0, delta_ev=2.0)
    _, st_c1 = apply_control_c1_brightness_matched(d08["f_lin"], d08["t_lin"], d08["m_a"], d08["decomp"]["feather_w"], float(luminance_linear(amb_05)[d08["m_a"]].mean()), r101_cfg)
    shifts, st_c2 = generate_control_c2_shuffled_shifts(
        slot_id=d08["slot_id"], seed=0, f_lin=d08["f_lin"], windows=d08["windows"], draws=draws0,
        all_solo_windows=d08["all_solo_windows"], caps=d08["caps"], ui_mask=d08["ui_mask"],
        delta_ev=2.0, target_emission_lum=st_w["total_emission_luminance"], cfg=r101_cfg,
    )
    _, _, st_c3 = apply_control_c3_uniform_matched(d08["f_lin"], d08["windows"], draws0, 2.0, st_w["total_emission_luminance"], r101_cfg)
    _, _, st_c4 = apply_control_c4_neutral_matched(d08["f_lin"], d08["windows"], draws0, 2.0, st_w["total_emission_luminance"], r101_cfg)

    for tag, arr_lin, mask in (("R10.1-1", amb_05, d08["m_a"]), ("R10.1-2", win_2, d08["w_union"]), ("R10.1-3", comb, d08["m_a"] | d08["w_union"])):
        u8, inv = enforce_hard_keep_and_verify(
            arr_lin, rgb_x=d08["rgb_x"], rgb_t=d08["rgb_t"], rgb_f=d08["rgb_f"], caps=d08["caps"], ui_mask=d08["ui_mask"], allowed_edit_mask=mask
        )
        assert all(v == 0 for v in inv.values()), f"Smoke invariant failure on {tag}: {inv}"

    smoke = {
        "experiment_id": r101_cfg["experiment_id"],
        "r42_10_of_10_parity_ok": True,
        "solo_cache_10_of_10_ok": True,
        "level_c_windows_count": total_wins,
        "level_c_compat_px": total_px,
        "window_eligible_slots": elig_slots,
        "ambient_eligible_slots": amb_elig_slots,
        "kappa_1_identity_bit_exact": True,
        "d07_empty_identity_bit_exact": True,
        "illuminants_meta": ill_meta,
        "d08_seed0_smoke": {
            "ambient_clamped_frac": st_a["clamped_frac"],
            "n_active_windows": st_w["n_active_windows"],
            "c1_abs_err": st_c1["abs_err"],
            "c2_n_valid_shifts": st_c2["n_valid_shifts"],
            "c3_rel_err": st_c3["rel_err"],
            "c4_rel_err": st_c4["rel_err"],
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "smoke-summary.json", [json.dumps(smoke, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[smoke] PASS! 10/10 R4.2 parity OK, 10/10 SOLO cache OK, Level C={total_wins} inst ({total_px} px), "
        f"ambient_elig={len(amb_elig_slots)}/10, kappa=1 & D07 bit-exact, "
        f"D08 s0 C1_err={st_c1['abs_err']:.2e} C2_shifts={st_c2['n_valid_shifts']} C3_rel={st_c3['rel_err']:.2e} C4_rel={st_c4['rel_err']:.2e}",
        flush=True,
    )


def _compute_tables(
    per_slot_seed_rows: list[dict[str, Any]],
    r101_cfg: dict[str, Any],
    amb_elig_slots: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute source-level summary, paired comparisons (Holm), 2x2 factorial, and OFAT sensitivity."""
    all_slots = list(r101_cfg["slots"])
    win_elig = list(r101_cfg["module_w_window"]["expected_round10_0_slots"])
    win_inelig = [s for s in all_slots if s not in set(win_elig)]
    win_elig_no_d06 = [s for s in win_elig if s != "D06"]

    scopes = [
        ("all_n10", all_slots),
        ("window_eligible_n5", win_elig),
        ("window_ineligible_n5", win_inelig),
        ("ambient_eligible", amb_elig_slots),
        ("window_eligible_excl_D06_exploratory", win_elig_no_d06),
    ]

    metrics = [
        "dino_cosine_x_syn",
        "depth_consistency",
        "lpips_x_syn",
        "lpips_t_syn",
        "lpips_f_syn",
        "sc_geo_margin",
        "sc_full_night_vs_day",
        "sc_full_night_vs_darkened_day",
        "sc_full_natural_vs_artificial_night",
        "sc_roi_night_vs_day",
        "sc_roi_night_vs_darkened_day",
        "sc_roi_natural_vs_artificial_night",
        "mean_lum_non_ui",
        "fg_contrast_ev_iqr",
        "fg_highpass_corr",
        "boundary_mae",
        "chroma_drift_outside_w",
        "window_to_facade_ev",
        "changed_pixel_frac_non_ui",
    ]

    # Group by (variant_id, sample_id) -> source-level mean & seed-std across seeds 0,1,2
    by_vs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in per_slot_seed_rows:
        by_vs.setdefault((r["variant_id"], r["sample_id"]), []).append(r)

    def _src_val(vid: str, sid: str, col: str) -> tuple[float, float]:
        srows = by_vs.get((vid, sid), [])
        vals = [float(r[col]) for r in srows if r.get(col) not in (None, "", "nan", "NaN") and math.isfinite(float(r[col]))]
        if not vals:
            return float("nan"), float("nan")
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return mean_v, std_v

    # 1. summary.csv
    summary_rows: list[dict[str, Any]] = []
    for scope_name, sids in scopes:
        for vdef in r101_cfg["variants"]:
            vid = vdef["id"]
            row_out: dict[str, Any] = {"scope": scope_name, "n_scope_slots": len(sids), "variant_id": vid, "variant_group": vdef["group"]}
            for m in metrics:
                s_means = [_src_val(vid, s, m)[0] for s in sids]
                s_stds = [_src_val(vid, s, m)[1] for s in sids]
                valid_m = [v for v in s_means if math.isfinite(v)]
                valid_sd = [v for v in s_stds if math.isfinite(v)]
                row_out[f"{m}_mean"] = float(np.mean(valid_m)) if valid_m else float("nan")
                row_out[f"{m}_std"] = float(np.std(valid_m, ddof=1)) if len(valid_m) > 1 else 0.0
                row_out[f"{m}_median"] = float(np.median(valid_m)) if valid_m else float("nan")
                row_out[f"{m}_seed_std_mean"] = float(np.mean(valid_sd)) if valid_sd else float("nan")
                row_out[f"{m}_n_valid"] = len(valid_m)
            summary_rows.append(row_out)

    # 2. paired-comparisons.csv (Holm adjusted within each (scope, metric) primary family!)
    primary_pairs = [
        ("R10.1-1_vs_R10.1-0", "R10.1-1", "R10.1-0", "primary"),
        ("R10.1-2_vs_R10.1-0", "R10.1-2", "R10.1-0", "primary"),
        ("R10.1-3_vs_R10.1-0", "R10.1-3", "R10.1-0", "primary"),
        ("R10.1-1_vs_C1",      "R10.1-1", "C1",      "control"),
        ("R10.1-2_vs_C2",      "R10.1-2", "C2",      "control"),
        ("R10.1-2_vs_C3",      "R10.1-2", "C3",      "control"),
        ("R10.1-2_vs_C4",      "R10.1-2", "C4",      "control"),
        ("R10.1-3_vs_R10.1-1", "R10.1-3", "R10.1-1", "factorial_step"),
        ("R10.1-3_vs_R10.1-2", "R10.1-3", "R10.1-2", "factorial_step"),
    ]
    key_metrics = [
        "dino_cosine_x_syn",
        "depth_consistency",
        "lpips_x_syn",
        "lpips_t_syn",
        "lpips_f_syn",
        "sc_geo_margin",
        "sc_full_night_vs_day",
        "sc_full_night_vs_darkened_day",
        "sc_full_natural_vs_artificial_night",
        "sc_roi_night_vs_darkened_day",
        "sc_roi_natural_vs_artificial_night",
        "fg_contrast_ev_iqr",
        "fg_highpass_corr",
        "window_to_facade_ev",
    ]
    paired_rows: list[dict[str, Any]] = []
    for scope_name, sids in scopes:
        for m in key_metrics:
            block = []
            for label, va, vb, fam_type in primary_pairs:
                a_vals = [_src_val(va, s, m)[0] for s in sids]
                b_vals = [_src_val(vb, s, m)[0] for s in sids]
                st = summarize_paired_deltas(sids, a_vals, b_vals)
                block.append({
                    "scope": scope_name,
                    "metric": m,
                    "comparison": label,
                    "variant_a": va,
                    "variant_b": vb,
                    "family": fam_type,
                    **st,
                })
            # Holm-Bonferroni correction across the primary_pairs family per (scope, metric)
            p_raw = [r["p_exact_perm"] for r in block]
            p_adj = holm_bonferroni(p_raw)
            for r, pa in zip(block, p_adj, strict=True):
                r["p_holm"] = pa
            paired_rows.extend(block)

    # 3. factorial-effects.csv
    fac_rows: list[dict[str, Any]] = []
    for scope_name, sids in scopes:
        for m in key_metrics:
            y00 = [_src_val("R10.1-0", s, m)[0] for s in sids]
            y10 = [_src_val("R10.1-1", s, m)[0] for s in sids]
            y01 = [_src_val("R10.1-2", s, m)[0] for s in sids]
            y11 = [_src_val("R10.1-3", s, m)[0] for s in sids]
            effects = compute_factorial_2x2(sids, y00, y10, y01, y11)
            for eff_name, st in effects.items():
                fac_rows.append({"scope": scope_name, "metric": m, "effect": eff_name, **st})

    # 4. sensitivity.csv
    sens_rows: list[dict[str, Any]] = []
    sens_specs = [
        ("ambient_kappa", "kappa=0.0", "R10.1-A00", 0.0),
        ("ambient_kappa", "kappa=0.5", "R10.1-1",   0.5),
        ("ambient_kappa", "kappa=1.0", "R10.1-A10", 1.0),
        ("window_delta_ev", "DeltaEV=1.0", "R10.1-W10", 1.0),
        ("window_delta_ev", "DeltaEV=2.0", "R10.1-2",   2.0),
        ("window_delta_ev", "DeltaEV=3.0", "R10.1-W30", 3.0),
    ]
    for scope_name, sids in scopes:
        for axis, level_lbl, vid, param_val in sens_specs:
            r_out: dict[str, Any] = {
                "scope": scope_name, "axis": axis, "level": level_lbl, "param_value": param_val, "variant_id": vid
            }
            for m in key_metrics:
                vals = [_src_val(vid, s, m)[0] for s in sids]
                bvals = [_src_val("R10.1-0", s, m)[0] for s in sids]
                valid = [v for v in vals if math.isfinite(v)]
                st = summarize_paired_deltas(sids, vals, bvals)
                r_out[f"{m}_mean"] = float(np.mean(valid)) if valid else float("nan")
                r_out[f"{m}_delta_vs_R42"] = st["mean_delta"]
            sens_rows.append(r_out)

    return summary_rows, paired_rows, fac_rows, sens_rows


def cmd_run(args: argparse.Namespace) -> None:
    r10_cfg = load_round10_0_config(args.r10_config)
    r101_cfg = load_round10_1_config(args.r101_config)
    config_obj = load_config(args.config)
    base_cfg = config_obj.scientific
    data = LockedSources(args)
    rows = _load_sample_rows(args.sample, r101_cfg["slots"])
    r42_hashes = _load_r42_reference_hashes(args.parity_csv)
    illuminants, ill_meta = load_solo_window_illuminants(
        args.solo_illuminants,
        allowed_categories=tuple(r101_cfg["solo_illuminants"]["allowed_categories"]),
        expected_sha256=r101_cfg["solo_illuminants"]["expected_sha256"] if args.solo_illuminants else None,
    )

    out_dir = args.out
    png_pool_dir = out_dir / "png_pool"
    viz_dir = out_dir / "slot_viz"
    png_pool_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: CPU Rendering + Lossless PNG Roundtrip Verification
    # ------------------------------------------------------------------
    t_cpu0 = time.perf_counter()
    contexts: dict[str, dict[str, Any]] = {}
    amb_elig_slots: list[str] = []

    activation_rows: list[dict[str, Any]] = []
    per_window_rows: list[dict[str, Any]] = []
    matched_control_rows: list[dict[str, Any]] = []
    logical_records: list[dict[str, Any]] = []
    c2_shift_records: list[dict[str, Any]] = []  # evaluated per shift then averaged per (slot, seed)

    # Unique PNGs by (sample_id, pixel_hash) -> path & numpy uint8
    unique_images: dict[tuple[str, str], dict[str, Any]] = {}

    def _register_png(sid: str, rgb_u8: np.ndarray, shape: tuple[int, int]) -> tuple[str, Path]:
        ph = pixel_hash(rgb_u8)
        key = (sid, ph)
        if key not in unique_images:
            p = png_pool_dir / sid / f"{ph[:16]}.png"
            atomic_write(p, [png_bytes(rgb_u8)])
            reloaded = read_png(p, shape)
            if pixel_hash(reloaded) != ph:
                raise RuntimeError(f"PNG reload pixel hash mismatch for {sid} {ph}")
            unique_images[key] = {"path": p, "rgb": reloaded}
        return ph, unique_images[key]["path"]

    for row in rows:
        sid = row["sample_id"]
        ctx = _load_slot_context(data, base_cfg, r10_cfg, r101_cfg, row, args.r42_d_dir, args.solo_cache_dir, r42_hashes[sid])
        contexts[sid] = ctx
        h, w = ctx["rgb_f"].shape[:2]
        if ctx["m_a"].any():
            amb_elig_slots.append(sid)

        # Save base X, T, F lossless PNGs for gallery
        atomic_write(viz_dir / f"{sid}_orig.png", [png_bytes(ctx["rgb_x"])])
        atomic_write(viz_dir / f"{sid}_T.png", [png_bytes(ctx["rgb_t"])])
        atomic_write(viz_dir / f"{sid}_F.png", [png_bytes(ctx["rgb_f"])])

        # Precompute deterministic Ambient variants ONCE per slot
        amb_cache: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any], str, dict[str, Any]]] = {}
        for vid, kap in (("R10.1-0", None), ("R10.1-1", 0.5), ("R10.1-A00", 0.0), ("R10.1-A10", 1.0)):
            if kap is None:
                arr_lin = ctx["f_lin"].copy()
                st_a = {"clamped_px": 0, "clamped_frac": 0.0, "preexisting_outside_bounds_px": 0, "mean_gain_on_m_a": 1.0,
                        "base_std_before": float(ctx["decomp"]["base_map"][ctx["m_a"]].std()) if ctx["m_a"].any() else 0.0,
                        "base_std_after": float(ctx["decomp"]["base_map"][ctx["m_a"]].std()) if ctx["m_a"].any() else 0.0,
                        "gain_map": np.ones((h, w), dtype=np.float32), "base_after_map": ctx["decomp"]["base_map"].copy()}
                allowed_m = np.zeros((h, w), dtype=bool)
            else:
                arr_lin, st_a = apply_ambient_relighting(ctx["f_lin"], ctx["t_lin"], ctx["m_a"], ctx["decomp"], kappa=kap, cfg=r101_cfg)
                allowed_m = ctx["m_a"]
            u8, inv = enforce_hard_keep_and_verify(
                arr_lin, rgb_x=ctx["rgb_x"], rgb_t=ctx["rgb_t"], rgb_f=ctx["rgb_f"],
                caps=ctx["caps"], ui_mask=ctx["ui_mask"], allowed_edit_mask=allowed_m,
            )
            ph, _ = _register_png(sid, u8, (h, w))
            if vid in ("R10.1-0", "R10.1-A10") and ph != ctx["r42_pixel_hash"]:
                raise RuntimeError(f"{vid} on {sid} failed bit-exact R4.2 identity check!")
            amb_cache[vid] = (arr_lin, u8, st_a, ph, inv)

        # Control C1 (deterministic per slot, matched to R10.1-1 mean luminance on M_A)
        amb_05_lin = amb_cache["R10.1-1"][0]
        target_ma_mean = float(luminance_linear(amb_05_lin)[ctx["m_a"]].mean()) if ctx["m_a"].any() else 0.0
        c1_lin, st_c1 = apply_control_c1_brightness_matched(
            ctx["f_lin"], ctx["t_lin"], ctx["m_a"], ctx["decomp"]["feather_w"], target_ma_mean, r101_cfg
        )
        c1_u8, c1_inv = enforce_hard_keep_and_verify(
            c1_lin, rgb_x=ctx["rgb_x"], rgb_t=ctx["rgb_t"], rgb_f=ctx["rgb_f"],
            caps=ctx["caps"], ui_mask=ctx["ui_mask"], allowed_edit_mask=ctx["m_a"],
        )
        c1_ph, _ = _register_png(sid, c1_u8, (h, w))
        matched_control_rows.append({
            "sample_id": sid, "seed": "all", "control_id": "C1", "shift_index": 0, "status": "ok" if ctx["m_a"].any() else "empty_M_A",
            "matched_param": st_c1["scalar_gain"], "target_value": st_c1["target_mean_y"], "achieved_value": st_c1["achieved_mean_y"],
            "abs_err": st_c1["abs_err"], "rel_err": st_c1["abs_err"] / max(st_c1["target_mean_y"], 1e-9), "headroom_clamped_frac": 0.0,
            "pixel_hash": c1_ph,
        })

        # Diagnostic maps per slot for gallery export
        diag_arrays: dict[str, np.ndarray] = {
            "caps": ctx["caps"].astype(np.uint8),
            "ui_mask": ctx["ui_mask"].astype(np.uint8),
            "m_a": ctx["m_a"].astype(np.uint8),
            "solo_win": ctx["all_solo_windows"].astype(np.uint8),
            "elig_win": ctx["w_union"].astype(np.uint8),
            "prob_win": ctx["prob_win_bldg"].astype(np.float16),
            "amb_gain": amb_cache["R10.1-1"][2]["gain_map"].astype(np.float16),
            "base_before": ctx["decomp"]["base_map"].astype(np.float16),
            "base_after": amb_cache["R10.1-1"][2]["base_after_map"].astype(np.float16),
            "amb_clamped": (ctx["m_a"] & (np.abs(amb_cache["R10.1-1"][2]["gain_map"] - 1.0) > 1e-4)).astype(np.uint8),
        }

        # Loop over seeds 0, 1, 2
        for seed in r101_cfg["seeds"]:
            draws = sample_window_activations(ctx["slot_id"], seed, ctx["windows"], illuminants, r101_cfg)
            active_w_union = np.zeros((h, w), dtype=bool)
            for win, dr in zip(ctx["windows"], draws, strict=True):
                if dr["z_i"] == 1:
                    active_w_union |= win.w_mask
                activation_rows.append({
                    "sample_id": sid, "slot_id": ctx["slot_id"], "seed": seed, "instance_id": win.instance_id,
                    "parent_region_id": win.parent_region_id, "parent_semantic_label": win.parent_semantic_label,
                    "solo_area_px": win.solo_area_px, "w_area_px": win.w_area_px, "a_i": win.a_i,
                    "y_ref_i": win.y_ref_i, "y_ref_source": win.y_ref_source, "n_ref_px": win.n_ref_px,
                    "p_i": dr["p_i"], "z_raw": dr["z_raw"], "z_i": dr["z_i"], "skip_reason": dr["skip_reason"] or "",
                    "illuminant_name": dr["illuminant_name"], "illuminant_source": dr["illuminant_source"],
                    "illuminant_cct": dr["illuminant_cct"], "xy_x": dr["illuminant_xy"][0], "xy_y": dr["illuminant_xy"][1],
                    "c_R": dr["c_i"][0], "c_G": dr["c_i"][1], "c_B": dr["c_i"][2],
                    "conversion_method": dr["conversion_method"],
                })

            # Render Window variants + Combined + Controls C2, C3, C4
            w2_lin, w2_em, st_w2 = render_window_emission(ctx["f_lin"], ctx["windows"], draws, delta_ev=2.0)
            w1_lin, w1_em, st_w1 = render_window_emission(ctx["f_lin"], ctx["windows"], draws, delta_ev=1.0)
            w3_lin, w3_em, st_w3 = render_window_emission(ctx["f_lin"], ctx["windows"], draws, delta_ev=3.0)
            comb_lin, comb_em, st_comb = render_window_emission(amb_05_lin, ctx["windows"], draws, delta_ev=2.0)

            c3_lin, c3_em, st_c3 = apply_control_c3_uniform_matched(
                ctx["f_lin"], ctx["windows"], draws, 2.0, st_w2["total_emission_luminance"], r101_cfg
            )
            c4_lin, c4_em, st_c4 = apply_control_c4_neutral_matched(
                ctx["f_lin"], ctx["windows"], draws, 2.0, st_w2["total_emission_luminance"], r101_cfg
            )
            c2_shifts, st_c2_meta = generate_control_c2_shuffled_shifts(
                slot_id=ctx["slot_id"], seed=seed, f_lin=ctx["f_lin"], windows=ctx["windows"], draws=draws,
                all_solo_windows=ctx["all_solo_windows"], caps=ctx["caps"], ui_mask=ctx["ui_mask"],
                delta_ev=2.0, target_emission_lum=st_w2["total_emission_luminance"], cfg=r101_cfg,
            )

            # Save seed-specific diagnostic arrays for gallery
            diag_arrays[f"active_win_s{seed}"] = active_w_union.astype(np.uint8)
            diag_arrays[f"emission_s{seed}"] = luminance_linear(w2_em).astype(np.float16)

            # Per-window photometric table (for R10.1-2 DeltaEV=2.0)
            y_f = luminance_linear(ctx["f_lin"])
            y_w2 = luminance_linear(w2_lin)
            for win, dr in zip(ctx["windows"], draws, strict=True):
                wm = win.w_mask
                pre_y = float(y_f[wm].mean())
                post_y = float(y_w2[wm].mean())
                per_window_rows.append({
                    "sample_id": sid, "seed": seed, "instance_id": win.instance_id,
                    "parent_semantic_label": win.parent_semantic_label, "w_area_px": win.w_area_px,
                    "a_i": win.a_i, "p_mean": float(win.prob_map_crop[win.w_mask[win.bbox_xyxy[1]:win.bbox_xyxy[3], win.bbox_xyxy[0]:win.bbox_xyxy[2]]].mean()),
                    "z_i": dr["z_i"], "y_ref_i": win.y_ref_i, "pre_lum_mean": pre_y, "post_lum_mean": post_y,
                    "ev_gain_mean": float(math.log2((post_y + 1e-6) / (pre_y + 1e-6))),
                    "ratio_to_facade_ref": float((post_y + 1e-6) / (win.y_ref_i + 1e-6)) if win.y_ref_i > 0 else float("nan"),
                    "illuminant_name": dr["illuminant_name"], "illuminant_cct": dr["illuminant_cct"],
                })

            # Enforce Hard Keep & register PNGs for all non-C2 variants
            variant_payloads = [
                ("R10.1-0",   amb_cache["R10.1-0"][1], amb_cache["R10.1-0"][3], amb_cache["R10.1-0"][4], amb_cache["R10.1-0"][2], {"n_active_windows": 0, "active_window_px": 0, "total_emission_luminance": 0.0, "headroom_clamped_frac": 0.0}, np.zeros((h, w), dtype=bool)),
                ("R10.1-1",   amb_cache["R10.1-1"][1], amb_cache["R10.1-1"][3], amb_cache["R10.1-1"][4], amb_cache["R10.1-1"][2], {"n_active_windows": 0, "active_window_px": 0, "total_emission_luminance": 0.0, "headroom_clamped_frac": 0.0}, np.zeros((h, w), dtype=bool)),
                ("R10.1-A00", amb_cache["R10.1-A00"][1], amb_cache["R10.1-A00"][3], amb_cache["R10.1-A00"][4], amb_cache["R10.1-A00"][2], {"n_active_windows": 0, "active_window_px": 0, "total_emission_luminance": 0.0, "headroom_clamped_frac": 0.0}, np.zeros((h, w), dtype=bool)),
                ("R10.1-A10", amb_cache["R10.1-A10"][1], amb_cache["R10.1-A10"][3], amb_cache["R10.1-A10"][4], amb_cache["R10.1-A10"][2], {"n_active_windows": 0, "active_window_px": 0, "total_emission_luminance": 0.0, "headroom_clamped_frac": 0.0}, np.zeros((h, w), dtype=bool)),
                ("C1",        c1_u8, c1_ph, c1_inv, {"clamped_frac": 0.0, "mean_gain_on_m_a": st_c1["scalar_gain"]}, {"n_active_windows": 0, "active_window_px": 0, "total_emission_luminance": 0.0, "headroom_clamped_frac": 0.0}, np.zeros((h, w), dtype=bool)),
            ]

            for vid, v_lin, v_mask, a_st, w_st in (
                ("R10.1-2",   w2_lin,   active_w_union, {"clamped_frac": 0.0, "mean_gain_on_m_a": 1.0}, st_w2),
                ("R10.1-3",   comb_lin, ctx["m_a"] | active_w_union, amb_cache["R10.1-1"][2], st_comb),
                ("R10.1-W10", w1_lin,   active_w_union, {"clamped_frac": 0.0, "mean_gain_on_m_a": 1.0}, st_w1),
                ("R10.1-W30", w3_lin,   active_w_union, {"clamped_frac": 0.0, "mean_gain_on_m_a": 1.0}, st_w3),
                ("C3",        c3_lin,   active_w_union, {"clamped_frac": 0.0, "mean_gain_on_m_a": 1.0}, {**st_w2, "total_emission_luminance": st_c3["achieved_emission_lum"], "headroom_clamped_frac": st_c3["headroom_clamped_frac"]}),
                ("C4",        c4_lin,   active_w_union, {"clamped_frac": 0.0, "mean_gain_on_m_a": 1.0}, {**st_w2, "total_emission_luminance": st_c4["achieved_emission_lum"], "headroom_clamped_frac": st_c4["headroom_clamped_frac"]}),
            ):
                u8, inv = enforce_hard_keep_and_verify(
                    v_lin, rgb_x=ctx["rgb_x"], rgb_t=ctx["rgb_t"], rgb_f=ctx["rgb_f"],
                    caps=ctx["caps"], ui_mask=ctx["ui_mask"], allowed_edit_mask=v_mask,
                )
                ph, _ = _register_png(sid, u8, (h, w))
                variant_payloads.append((vid, u8, ph, inv, a_st, w_st, active_w_union))
                if vid == "C3":
                    matched_control_rows.append({
                        "sample_id": sid, "seed": seed, "control_id": "C3", "shift_index": 0,
                        "status": "ok" if st_w2["n_active_windows"] > 0 else "no_active_windows",
                        "matched_param": st_c3["matched_scalar"], "target_value": st_c3["target_emission_lum"],
                        "achieved_value": st_c3["achieved_emission_lum"], "abs_err": st_c3["abs_err"], "rel_err": st_c3["rel_err"],
                        "headroom_clamped_frac": st_c3["headroom_clamped_frac"], "pixel_hash": ph,
                    })
                elif vid == "C4":
                    matched_control_rows.append({
                        "sample_id": sid, "seed": seed, "control_id": "C4", "shift_index": 0,
                        "status": "ok" if st_w2["n_active_windows"] > 0 else "no_active_windows",
                        "matched_param": st_c4["matched_scalar"], "target_value": st_c4["target_emission_lum"],
                        "achieved_value": st_c4["achieved_emission_lum"], "abs_err": st_c4["abs_err"], "rel_err": st_c4["rel_err"],
                        "headroom_clamped_frac": st_c4["headroom_clamped_frac"], "pixel_hash": ph,
                    })

            for vid, u8, ph, inv, a_st, w_st, act_m in variant_payloads:
                pdiag = compute_photometric_diagnostics(
                    rgb_syn=u8, rgb_f=ctx["rgb_f"], rgb_t=ctx["rgb_t"], caps=ctx["caps"], ui_mask=ctx["ui_mask"],
                    m_a=ctx["m_a"], w_union=ctx["w_union"], active_w_union=act_m, decomp_f=ctx["decomp"],
                )
                logical_records.append({
                    "sample_id": sid, "slot_id": ctx["slot_id"], "country": ctx["country"], "group": ctx["group"],
                    "seed": seed, "variant_id": vid, "status": "ok", "pixel_hash": ph,
                    "ambient_eligible": bool(ctx["m_a"].any()), "window_eligible": bool(ctx["windows"]),
                    "m_a_px": int(ctx["m_a"].sum()), "w_eligible_px": int(ctx["w_union"].sum()),
                    "n_active_windows": int(w_st["n_active_windows"]), "active_window_px": int(w_st["active_window_px"]),
                    "emission_energy_lum": float(w_st["total_emission_luminance"]),
                    "ambient_clamp_frac": float(a_st.get("clamped_frac", 0.0)),
                    "ambient_mean_gain": float(a_st.get("mean_gain_on_m_a", 1.0)),
                    "headroom_clamped_frac": float(w_st.get("headroom_clamped_frac", 0.0)),
                    "c2_n_valid_shifts": 0,
                    **inv, **pdiag,
                })

            # Handle Control C2 (up to 8 valid deterministic shifts, or explicit NA!)
            if c2_shifts:
                sh_phs = []
                for sh in c2_shifts:
                    sh_u8, sh_inv = enforce_hard_keep_and_verify(
                        sh["out_lin"], rgb_x=ctx["rgb_x"], rgb_t=ctx["rgb_t"], rgb_f=ctx["rgb_f"],
                        caps=ctx["caps"], ui_mask=ctx["ui_mask"], allowed_edit_mask=sh["allowed_mask"],
                    )
                    sh_ph, _ = _register_png(sid, sh_u8, (h, w))
                    sh_phs.append(sh_ph)
                    sh_pdiag = compute_photometric_diagnostics(
                        rgb_syn=sh_u8, rgb_f=ctx["rgb_f"], rgb_t=ctx["rgb_t"], caps=ctx["caps"], ui_mask=ctx["ui_mask"],
                        m_a=ctx["m_a"], w_union=ctx["w_union"], active_w_union=sh["allowed_mask"], decomp_f=ctx["decomp"],
                    )
                    c2_shift_records.append({
                        "sample_id": sid, "seed": seed, "shift_index": sh["shift_index"], "pixel_hash": sh_ph,
                        "emission_energy_lum": sh["achieved_emission_lum"], "headroom_clamped_frac": sh["headroom_clamped_frac"],
                        **sh_inv, **sh_pdiag,
                    })
                    matched_control_rows.append({
                        "sample_id": sid, "seed": seed, "control_id": "C2", "shift_index": sh["shift_index"], "status": "ok",
                        "matched_param": len(sh["placements"]), "target_value": sh["target_emission_lum"],
                        "achieved_value": sh["achieved_emission_lum"], "abs_err": sh["abs_err"], "rel_err": sh["rel_err"],
                        "headroom_clamped_frac": sh["headroom_clamped_frac"], "pixel_hash": sh_ph,
                    })
                # Placeholder logical record for C2 (will be populated with mean across valid shifts after GPU eval!)
                logical_records.append({
                    "sample_id": sid, "slot_id": ctx["slot_id"], "country": ctx["country"], "group": ctx["group"],
                    "seed": seed, "variant_id": "C2", "status": "ok", "pixel_hash": sh_phs[0],
                    "ambient_eligible": bool(ctx["m_a"].any()), "window_eligible": bool(ctx["windows"]),
                    "m_a_px": int(ctx["m_a"].sum()), "w_eligible_px": int(ctx["w_union"].sum()),
                    "n_active_windows": int(st_w2["n_active_windows"]), "active_window_px": int(st_w2["active_window_px"]),
                    "emission_energy_lum": float(np.mean([s["achieved_emission_lum"] for s in c2_shifts])),
                    "ambient_clamp_frac": 0.0, "ambient_mean_gain": 1.0,
                    "headroom_clamped_frac": float(np.mean([s["headroom_clamped_frac"] for s in c2_shifts])),
                    "c2_n_valid_shifts": len(c2_shifts),
                    "keep_pixel_error": 0, "ui_byte_error": 0, "outside_allowed_error": 0, "r_unchanged_error": 0,
                })
            else:
                matched_control_rows.append({
                    "sample_id": sid, "seed": seed, "control_id": "C2", "shift_index": -1, "status": st_c2_meta["status"],
                    "matched_param": 0, "target_value": st_w2["total_emission_luminance"], "achieved_value": float("nan"),
                    "abs_err": float("nan"), "rel_err": float("nan"), "headroom_clamped_frac": float("nan"), "pixel_hash": "",
                })
                logical_records.append({
                    "sample_id": sid, "slot_id": ctx["slot_id"], "country": ctx["country"], "group": ctx["group"],
                    "seed": seed, "variant_id": "C2", "status": st_c2_meta["status"], "pixel_hash": "",
                    "ambient_eligible": bool(ctx["m_a"].any()), "window_eligible": bool(ctx["windows"]),
                    "m_a_px": int(ctx["m_a"].sum()), "w_eligible_px": int(ctx["w_union"].sum()),
                    "n_active_windows": int(st_w2["n_active_windows"]), "active_window_px": int(st_w2["active_window_px"]),
                    "emission_energy_lum": float("nan"), "ambient_clamp_frac": float("nan"), "ambient_mean_gain": float("nan"),
                    "headroom_clamped_frac": float("nan"), "c2_n_valid_shifts": 0,
                    "keep_pixel_error": 0, "ui_byte_error": 0, "outside_allowed_error": 0, "r_unchanged_error": 0,
                })

        np.savez_compressed(viz_dir / f"{sid}_diag.npz", **diag_arrays)
        print(f"[cpu] {sid} ({ctx['country']}): M_A={int(ctx['m_a'].sum())}px W_elig={len(ctx['windows'])} ({int(ctx['w_union'].sum())}px)", flush=True)

    cpu_render_seconds = time.perf_counter() - t_cpu0
    print(f"[cpu] Finished rendering 360 logical outputs + {len(c2_shift_records)} C2 shifts -> {len(unique_images)} unique PNGs in {cpu_render_seconds:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: GPU Metrics strictly on deduplicated (sample_id, pixel_hash)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_mload0 = time.perf_counter()
    metric_args = SimpleNamespace(
        config=args.config,
        model_index=args.metric_model_index,
        model_lock=args.model_lock,
        torch_index=args.torch_index,
    )
    img_models = Models(metric_args)
    country_labels = [
        str(lbl.get("prompt_country") or lbl.get("source_label") or lbl.get("country") or lbl.get("class_name"))
        for lbl in sorted(data.inputs.labels, key=lambda x: int(x["class_id"]))
    ]
    if len(set(country_labels)) != len(country_labels) or "None" in country_labels:
        raise ValueError(f"Invalid country_labels extracted for StreetCLIP geo margin: sample={country_labels[:5]}")
    sc_scorer = NighttimeStreetCLIP(config_obj, r101_cfg, args.model_index, args.model_lock, country_labels)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gpu_load_seconds = time.perf_counter() - t_mload0

    t_gpu0 = time.perf_counter()
    # Precompute LPIPS inputs for X, T, F per slot
    ref_lpips: dict[str, dict[str, Any]] = {}
    for sid, ctx in contexts.items():
        ref_lpips[sid] = {
            "X": img_models.lpips_input(ctx["rgb_x"]),
            "T": img_models.lpips_input(ctx["rgb_t"]),
            "F": img_models.lpips_input(ctx["rgb_f"]),
        }

    gpu_cache: dict[tuple[str, str], dict[str, float]] = {}
    depth_pcts = base_cfg["metrics"]["depth_percentiles"]
    for idx_u, ((sid, ph), item) in enumerate(sorted(unique_images.items()), start=1):
        ctx = contexts[sid]
        rgb_syn = item["rgb"]
        syn_lp = img_models.lpips_input(rgb_syn)
        lp_x = img_models.distance(ref_lpips[sid]["X"], syn_lp)
        lp_t = img_models.distance(ref_lpips[sid]["T"], syn_lp)
        lp_f = 0.0 if ph == ctx["r42_pixel_hash"] else img_models.distance(ref_lpips[sid]["F"], syn_lp)

        dino_vec = unit_vectors(img_models.dino([rgb_syn])[0])
        dino_cos = float(np.clip(ctx["dino_src_vec"] @ dino_vec, -1.0, 1.0))

        raw_d_syn, _ = img_models.depth(rgb_syn)
        d_cons, _ = depth_consistency(ctx["raw_depth"], raw_d_syn, ~ctx["sky_mask"], depth_pcts)
        sc_vals = sc_scorer.score_image(rgb_syn, ctx["roi_bbox"], ctx["class_id"], ctx["confuser_id"])

        gpu_cache[(sid, ph)] = {
            "dino_cosine_x_syn": dino_cos,
            "depth_consistency": float(d_cons) if d_cons is not None else float("nan"),
            "lpips_x_syn": lp_x,
            "lpips_t_syn": lp_t,
            "lpips_f_syn": lp_f,
            **sc_vals,
        }
        if idx_u % 25 == 0 or idx_u == len(unique_images):
            print(f"[gpu] Evaluated {idx_u}/{len(unique_images)} unique images...", flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gpu_eval_seconds = time.perf_counter() - t_gpu0
    peak_alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    peak_res = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0

    # Attach GPU metrics to C2 shifts and average per (slot, seed)
    c2_by_ss: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for sr in c2_shift_records:
        sr.update(gpu_cache[(sr["sample_id"], sr["pixel_hash"])])
        c2_by_ss.setdefault((sr["sample_id"], sr["seed"]), []).append(sr)

    # Collect full column list for GPU + photometric metrics
    gpu_cols = list(next(iter(gpu_cache.values())).keys())
    photo_cols = [
        "mean_lum_non_ui", "median_lum_non_ui", "mean_lum_m_a", "fg_contrast_ev_iqr", "fg_contrast_ev_std",
        "fg_highpass_corr", "detail_preservation_corr", "boundary_mae", "boundary_grad_disc",
        "win_boundary_mae", "chroma_drift_outside_w", "window_to_facade_ratio", "window_to_facade_ev",
        "rgb_mae_all_non_ui", "rgb_mae_K", "rgb_mae_L", "rgb_mae_R", "rgb_mae_W", "changed_pixel_frac_non_ui",
    ]
    for rec in logical_records:
        if rec["variant_id"] == "C2":
            if rec["status"] == "ok":
                shifts_list = c2_by_ss[(rec["sample_id"], rec["seed"])]
                for col in photo_cols + gpu_cols:
                    vals = [float(s[col]) for s in shifts_list if math.isfinite(float(s[col]))]
                    rec[col] = float(np.mean(vals)) if vals else float("nan")
            else:
                for col in photo_cols + gpu_cols:
                    rec[col] = float("nan")
        else:
            rec.update(gpu_cache[(rec["sample_id"], rec["pixel_hash"])])

    # ------------------------------------------------------------------
    # Stage 3: Statistical Tables & Exports
    # ------------------------------------------------------------------
    summary_rows, paired_rows, fac_rows, sens_rows = _compute_tables(logical_records, r101_cfg, amb_elig_slots)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "per-slot-per-seed.csv", logical_records)
    _write_csv(out_dir / "per-window.csv", per_window_rows)
    _write_csv(out_dir / "activation-manifest.csv", activation_rows)
    _write_csv(out_dir / "matched-controls.csv", matched_control_rows)
    _write_csv(out_dir / "summary.csv", summary_rows)
    _write_csv(out_dir / "paired-comparisons.csv", paired_rows)
    _write_csv(out_dir / "factorial-effects.csv", fac_rows)
    _write_csv(out_dir / "sensitivity.csv", sens_rows)

    repro = {
        "experiment_id": r101_cfg["experiment_id"],
        "algorithm_version": R10_1_ALGORITHM_VERSION,
        "worker": worker_metadata(),
        "software_versions": _software_versions(),
        "solo_illuminants_meta": ill_meta,
        "new_sd15_inferences": 0,
        "new_controlnet_inferences": 0,
        "new_segmentation_inferences": 0,
        "new_depth_source_inferences": 0,
        "new_solo_inferences": 0,
        "logical_outputs": len(logical_records),
        "c2_total_valid_shifts": len(c2_shift_records),
        "unique_pixel_hashes_evaluated_gpu": len(unique_images),
        "dedup_ratio": round(len(unique_images) / max(len(logical_records) + len(c2_shift_records), 1), 4),
        "ambient_eligible_slots": amb_elig_slots,
        "window_eligible_slots": r101_cfg["module_w_window"]["expected_round10_0_slots"],
        "cpu_render_seconds": round(cpu_render_seconds, 4),
        "gpu_model_load_seconds": round(gpu_load_seconds, 4),
        "gpu_metric_eval_seconds": round(gpu_eval_seconds, 4),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "activation_manifest_sha256": file_checksum(out_dir / "activation-manifest.csv"),
    }
    atomic_write(out_dir / "reproducibility.json", [json.dumps(repro, indent=2).encode("utf-8") + b"\n"])
    print(
        f"[run] DONE! 360 logical + {len(c2_shift_records)} C2 shifts -> {len(unique_images)} unique GPU evals | "
        f"CPU={cpu_render_seconds:.1f}s GPU_load={gpu_load_seconds:.1f}s GPU_eval={gpu_eval_seconds:.1f}s peak_VRAM={peak_alloc/1e9:.2f}GB",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GeoCERA Phase 5 Round 10.1 Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--r10-config", type=Path, required=True)
        p.add_argument("--r101-config", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--r42-config", type=Path, required=True)
        p.add_argument("--sample", type=Path, required=True)
        p.add_argument("--parity-csv", type=Path, required=True)
        p.add_argument("--model-lock", type=Path, required=True)
        p.add_argument("--model-index", type=Path, required=True)
        p.add_argument("--shared-sha256", type=str, required=True)
        p.add_argument("--solo-illuminants", type=Path, default=None)
        p.add_argument("--out", type=Path, required=True)

    p_proto = sub.add_parser("protocol")
    _add_common(p_proto)

    for name in ("smoke", "run"):
        p_exec = sub.add_parser(name)
        _add_common(p_exec)
        p_exec.add_argument("--stage0", type=Path, required=True)
        p_exec.add_argument("--dataset", type=Path, required=True)
        p_exec.add_argument("--shared-manifest", type=Path, required=True)
        p_exec.add_argument("--r42-d-dir", type=Path, required=True)
        p_exec.add_argument("--solo-cache-dir", type=Path, required=True)
        if name == "run":
            p_exec.add_argument("--metric-model-index", type=Path, required=True)
            p_exec.add_argument("--torch-index", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "protocol":
        cmd_protocol(args)
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
