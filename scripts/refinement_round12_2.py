"""Experimental Phase 5 Round 12.2 Runner:
Sky Permission Consistency Controlled Ablation (`S0`, `S1_whole`, `S1_cc`, `S2`, `S2_wmean`, `S3`).

Reuses 100% of persistent `r11_11_artifacts` Stage 1 masks & baseline Stage 2 XAI (`0` re-segmentation!).
- `S0`, `S2`, `S2_wmean`, `S3` require ZERO new StreetCLIP forwards!
- `S1_whole` and `S1_cc` run StreetCLIP P2 strictly on unified sky masks + legal controls (NEVER forcing
  invalid controls!), caching results into `{cache_dir}/r12_2_sky_cosines/` and auditing control
  starvation, failed placement, overlap, fallback, and blur area bias!
- Evaluates paired deltas + source-clustered bootstrap 95% CIs + Tail/Medium & A/B/C/D splits +
  localized sky evidence preservation + safety invariants (wires, buildings, UI, road untouched!).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from geocera.config import load_config
from geocera.evidence.regions import SKY
from geocera.evidence.scoring import blurred_reference, derive_evidence
from geocera.experimental.round11_2 import mask_sha256
from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
from geocera.experimental.round11_3_1 import apply_post_xai_guard, permission_map_sha256
from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, R11_9_BOOTSTRAPS, R11_9_SEED, SEMANTIC_AUDIT_GROUPS
from geocera.experimental.round11_11 import compute_klr_domain_metrics, paired_cluster_bootstrap_delta
from geocera.experimental.round12_1 import analyze_grid_and_permission_boundaries
from geocera.experimental.round12_2 import (
    R12_2_VARIANTS,
    apply_s2_regional_sky_aggregation,
    apply_s3_spatial_sky_consistency,
    audit_control_placement_validity,
    build_unified_sky_regions,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from refinement_round11_2 import BatchedP2StreetCLIP, _read_csv, _write_csv
from refinement_round11_3_1 import _score_pending_tasks_streamed
from refinement_round12_1 import _base_keys_for_variant, _load_jsonl, _unpack_bool_2d, _unpack_bool_3d, _unpack_json


def _score_unified_sky_variant(
    mode: str,
    sid: str,
    src_id: str,
    cond: str,
    class_id: int,
    confuser: dict[str, Any],
    rgb_x: np.ndarray,
    base_cos: np.ndarray,
    s2_rows_base: list[dict[str, Any]],
    s2_masks_base: np.ndarray,
    scored_raw_base: list[dict[str, Any]],
    prot_u: np.ndarray,
    post_guard: np.ndarray,
    u_guard: np.ndarray,
    ev_cfg: dict[str, Any],
    root_seed: int,
    scorer: BatchedP2StreetCLIP,
    sky_cache_dir: Path,
) -> dict[str, Any]:
    """Score `S1_whole` or `S1_cc` strictly with legal area-matched controls (NEVER forcing invalid controls!)."""
    u_rows, u_masks = build_unified_sky_regions(s2_rows_base, s2_masks_base, mode=mode, tiny_fraction=float(ev_cfg["tiny_fraction"]))
    sky_ridxs = [i for i, r in enumerate(u_rows) if str(r["semantic_label"]).lower() in SKY]
    non_sky_by_id = {str(r["region_id"]): r for r in scored_raw_base if str(r["semantic_label"]).lower() not in SKY}

    ctrl_audits: list[dict[str, Any]] = []
    pend: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
    audit_by_ridx: dict[int, dict[str, Any]] = {}

    for ri in sky_ridxs:
        r = u_rows[ri]
        m = u_masks[ri]
        aud = audit_control_placement_validity(
            m, src_id, 0, root_seed, f"area-control-r12-2-sky-{mode}", 32, u_guard
        )
        audit_by_ridx[ri] = aud
        ctrl_audits.append({"sample_id": sid, "mode": mode, "region_id": r["region_id"], **{k: v for k, v in aud.items() if k not in ("offsets", "iou_to_region")}})
        if not r["too_small"]:
            m_sha = aud["mask_sha"]
            pend.append((("R", m_sha), m, None))
            for dx, dy in aud["offsets"]:
                pend.append((("C", m_sha, dx, dy), m, (dx, dy)))

    # Content-addressed cache for sky cosines
    cpath = sky_cache_dir / f"{sid}_{mode}.npz"
    sig = json.dumps([[str(k) for k, _, _ in pend]]).encode("utf-8")
    sig_h = __import__("hashlib").sha256(sig).hexdigest()
    sc_map: dict[Any, np.ndarray] = {}
    new_fwd = 0
    if cpath.is_file():
        with np.load(cpath, allow_pickle=False) as zp:
            if str(zp["sig"].item()) == sig_h:
                ks = json.loads(zp["keys"].tobytes().decode("utf-8"))
                for k, v in zip(ks, zp["vals"].astype(np.float32), strict=True):
                    sc_map[tuple(k)] = v
    if len(sc_map) != len(pend) and pend:
        blur_ref = blurred_reference(rgb_x, ev_cfg, u_guard)
        # Deduplicate pend keys
        uniq_pend = []
        seen_k = set()
        for item in pend:
            if item[0] not in seen_k:
                seen_k.add(item[0])
                uniq_pend.append(item)
        new_fwd = len(uniq_pend)
        sc_map = _score_pending_tasks_streamed(scorer, rgb_x, blur_ref, uniq_pend, chunk_size=256)
        ks_ser = [list(k) for k in sorted(sc_map.keys())]
        vs_arr = np.stack([sc_map[tuple(k)] for k in ks_ser], axis=0).astype(np.float32) if ks_ser else np.empty((0, len(base_cos)), dtype=np.float32)
        tmp = cpath.with_suffix(f".tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp, sig=np.array(sig_h), keys=np.frombuffer(json.dumps(ks_ser).encode("utf-8"), dtype=np.uint8), vals=vs_arr)
        os.replace(tmp, cpath)

    # Derive evidence for unified sky regions using EXACT core `derive_evidence` (and splice unchanged non-sky rows!)
    # Important: preserve global uninformative flag from baseline so non-sky is 100% invariant!
    cos_rows = [base_cos]
    sky_descs = []
    nxt = 1
    for ri in sky_ridxs:
        r = u_rows[ri]
        aud = audit_by_ridx[ri]
        m_sha = aud["mask_sha"]
        if r["too_small"]:
            cos_rows.append(base_cos)
            sky_descs.append({**r, "variant_index": nxt, "controls": []})
            nxt += 1
        else:
            cos_rows.append(sc_map[("R", m_sha)])
            r_vidx = nxt
            nxt += 1
            ctrls = []
            for (dx, dy), r_iou in zip(aud["offsets"], aud["iou_to_region"], strict=True):
                cos_rows.append(sc_map[("C", m_sha, dx, dy)])
                ctrls.append({"offset": [dx, dy], "iou": float(r_iou), "variant_index": nxt})
                nxt += 1
            sky_descs.append({**r, "variant_index": r_vidx, "controls": ctrls})

    sky_ev_cfg = {**ev_cfg, "controls_max": 32}
    sky_sc_out = derive_evidence(np.stack(cos_rows, axis=0), sky_descs, class_id, confuser, sky_ev_cfg) if sky_descs else {"regions": []}
    sky_scored_by_id = {str(r["region_id"]): r for r in sky_sc_out["regions"]}

    # Recompute exact full-image uninformative flag across BOTH unified sky + unchanged non-sky rows
    # (prevents spurious uninformative=True when only sky has small |I| while buildings/roads have strong |I|!).
    from geocera.evidence.regions import permission_ceiling
    from geocera.generation.policy import ORDER
    floor = float(ev_cfg["threshold_floor"])
    all_I = [abs(float(r["B3"]["I"])) for r in sky_sc_out["regions"]] + [abs(float(r["B3"]["I"])) for r in non_sky_by_id.values()]
    full_uninf = all(v < floor for v in all_I)
    other_id = int(confuser["confuser_id"])
    margin0 = float(float(base_cos[int(class_id)]) - float(base_cos[other_id]))
    caution_active = (margin0 <= 0.0) if ev_cfg.get("caution_policy") == "hierarchical" else (
        (int(np.argmax(base_cos)) != int(class_id)) or (margin0 <= 0.0) or bool(confuser.get("weak_flag", False))
    )
    for rid_k, sr in list(sky_scored_by_id.items()):
        perms = {}
        for c_code in "ABCD":
            common = permission_ceiling(sr["semantic_label"], c_code)
            if full_uninf:
                common = min(common, "light_only", key=ORDER.__getitem__)
            perms[c_code] = {
                "B1": common,
                "B2": min(common, sr["B2"]["cap"], key=ORDER.__getitem__),
                "B3": min(common, sr["B3"]["cap"], key=ORDER.__getitem__),
            }
        sky_scored_by_id[rid_k] = {**sr, "permissions": perms}

    # Assemble full scored_rows aligned with u_rows / u_masks
    full_scored_raw: list[dict[str, Any]] = []
    for r in u_rows:
        rid = str(r["region_id"])
        if rid in sky_scored_by_id:
            full_scored_raw.append(sky_scored_by_id[rid])
        else:
            full_scored_raw.append(non_sky_by_id[rid])

    cons = apply_conservative_missing_evidence_policy(full_scored_raw, u_masks, prot_u, cond)
    caps_fin = apply_post_xai_guard(cons["caps_b3_cons"], post_guard)

    # Enrich control audits with actual raw I, tau, u, cap!
    for ca in ctrl_audits:
        sr = sky_scored_by_id.get(ca["region_id"], {})
        b3 = sr.get("B3", {})
        ca["raw_I_b3"] = round(float(b3["I"]), 6) if b3.get("I") is not None else ""
        ca["tau_b3"] = round(float(b3["tau"]), 6) if b3.get("tau") is not None else ""
        ca["u_b3"] = round(float(b3["u"]), 4) if b3.get("u") is not None else ""
        ca["b3_cap"] = str(b3.get("cap", ""))
        ca["na_reason"] = str(b3.get("na_reason") or "")

    return {
        "s2_rows": u_rows,
        "s2_masks": u_masks,
        "scored_rows_raw": full_scored_raw,
        "scored_rows_cons": cons["rows_cons"],
        "caps_pre_guard": cons["caps_b3_cons"],
        "caps_final": caps_fin,
        "ctrl_audits": ctrl_audits,
        "new_fwd": new_fwd,
    }


def main() -> None:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--r42-config", type=Path, default=REPO_ROOT / "configs" / "r42.json")
    p.add_argument("--stage0", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/stage0-ui-masked"))
    p.add_argument("--dataset", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/data/Geo"))
    p.add_argument("--shared-manifest", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"))
    p.add_argument("--shared-sha256", type=str, default="6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233")
    p.add_argument("--model-lock", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/model-weights.lock.json"))
    p.add_argument("--model-index", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/node-model-index.json"))
    p.add_argument("--dev-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
    p.add_argument("--val-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "locked-160-sources.jsonl")
    p.add_argument("--cache-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/cache"))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round12-2")
    p.add_argument("--stage1-baseline", type=str, default="I6_noWF")
    p.add_argument("--cohort", choices=("dev40", "val160", "all"), default="all")
    p.add_argument("--variants", type=str, default="S0,S1_whole,S1_cc,S2,S2_wmean,S3")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t0 = time.perf_counter()
    active_variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    need_gpu = any(v in ("S1_whole", "S1_cc") for v in active_variants)

    r42_cfg = load_config(args.r42_config)
    r42_science = r42_cfg.scientific
    ev_cfg = r42_science["evidence"]
    root_seed = int(r42_science["root_seed"])

    data = None
    scorer = None
    if need_gpu:
        ns = SimpleNamespace(
            config=args.r42_config, stage0=args.stage0, dataset=args.dataset,
            shared_manifest=args.shared_manifest, shared_sha256=args.shared_sha256,
            model_lock=args.model_lock,
        )
        data = LockedSources(ns)
        country_labels = [str(r["prompt_country"]) for r in data.inputs.labels]
        scorer = BatchedP2StreetCLIP(r42_science, args.model_index, country_labels, batch_size=128)

    dev_samples = sorted(_load_jsonl(args.dev_sample), key=lambda x: str(x["sample_id"]))
    val_samples = sorted(_load_jsonl(args.val_sample), key=lambda x: str(x["sample_id"]))
    items = [("Dev-40", r) for r in dev_samples] if args.cohort == "dev40" else (
        [("Val-160", r) for r in val_samples] if args.cohort == "val160"
        else [("Dev-40", r) for r in dev_samples] + [("Val-160", r) for r in val_samples]
    )

    ckey, rkey, mkey, sckey, _ = _base_keys_for_variant(args.stage1_baseline)
    raw_key = "s2_i1_scored_raw" if args.stage1_baseline != "I6" else "s2_i6_scored_raw"
    flg_key = "s2_i1_flags" if args.stage1_baseline != "I6" else "s2_i6_flags"
    prot_key = "prot_union_i1" if args.stage1_baseline != "I6" else "prot_union_i6"

    art_dir = args.cache_dir / "r11_11_artifacts"
    sky_cache_dir = args.cache_dir / "r12_2_sky_cosines"
    sky_cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_slot_rows: list[dict[str, Any]] = []
    ctrl_audit_rows: list[dict[str, Any]] = []
    fwd_by_variant: Counter[str] = Counter()
    wall_by_variant: defaultdict[str, float] = defaultdict(float)

    for idx_i, (sp, srow) in enumerate(items, start=1):
        sid = str(srow["sample_id"])
        with np.load(art_dir / f"{sid}.npz", allow_pickle=False) as zp:
            meta = _unpack_json(zp["meta"])
            h, w = int(meta["shape"][0]), int(meta["shape"][1])
            shape = (h, w)
            src_id = str(meta["source_id"])
            cond = str(meta["condition"])
            class_id = int(meta["class_id"])
            confuser = meta["confuser"]
            base_cos = zp["base_cos"].astype(np.float32)
            u0 = _unpack_bool_2d(zp["u0"], shape)
            u_guard = _unpack_bool_2d(zp["u_guard"], shape)
            non_u0 = ~u_guard
            sky_ref = _unpack_bool_2d(zp["sky_full"], shape)
            road_ref = _unpack_bool_2d(zp["road_full"], shape)
            g3 = _unpack_bool_2d(zp["g3_mask"], shape)
            u_nav = _unpack_bool_2d(zp["u_nav"], shape)
            thin_b0 = _unpack_bool_2d(zp["thin_b0"], shape)
            other_t1 = _unpack_bool_2d(zp["other_t1"], shape)
            p_imm = _unpack_bool_2d(zp["p_immutable"], shape)
            post_guard = g3 | u_nav | thin_b0
            prot_u = _unpack_bool_2d(zp[prot_key], shape)
            caps_s0 = zp[ckey].astype(np.uint8)
            s2_rows_base = _unpack_json(zp[rkey])
            s2_masks_base = _unpack_bool_3d(zp[mkey], len(s2_rows_base), shape)
            scored_cons_base = _unpack_json(zp[sckey])
            scored_raw_base = _unpack_json(zp[raw_key])
            flags_base = _unpack_json(zp[flg_key])

        rgb_x = data.source(src_id)[0] if need_gpu else None
        caps_pre_s0 = permissions(scored_cons_base, s2_masks_base, prot_u, "B3", cond)

        # Track baseline strong sky KEEP pixels (`u > 1.0` in S0 sky tiles) to measure localized-evidence preservation!
        s0_sky_keep_mask = np.zeros(shape, dtype=bool)
        s0_sky_strong_keep_mask = np.zeros(shape, dtype=bool)
        for r_sc, m2 in zip(scored_cons_base, s2_masks_base, strict=True):
            if str(r_sc["semantic_label"]).lower() in SKY and r_sc["B3"]["u"] is not None:
                uv = float(r_sc["B3"]["u"])
                if uv > 1.0:
                    s0_sky_keep_mask |= m2
                if uv > 1.5:
                    s0_sky_strong_keep_mask |= m2
        s0_sky_keep_mask &= non_u0 & (~post_guard)
        s0_sky_strong_keep_mask &= non_u0 & (~post_guard)

        v_outputs: dict[str, dict[str, Any]] = {}
        for vname in active_variants:
            tv0 = time.perf_counter()
            if vname == "S0":
                out_v = {"s2_rows": s2_rows_base, "s2_masks": s2_masks_base, "scored_rows_cons": scored_cons_base, "caps_pre_guard": caps_pre_s0, "caps_final": caps_s0}
            elif vname == "S1_whole":
                out_v = _score_unified_sky_variant("whole", sid, src_id, cond, class_id, confuser, rgb_x, base_cos, s2_rows_base, s2_masks_base, scored_raw_base, prot_u, post_guard, u_guard, ev_cfg, root_seed, scorer, sky_cache_dir)
                ctrl_audit_rows.extend(out_v["ctrl_audits"])
                fwd_by_variant[vname] += int(out_v["new_fwd"])
            elif vname == "S1_cc":
                out_v = _score_unified_sky_variant("cc", sid, src_id, cond, class_id, confuser, rgb_x, base_cos, s2_rows_base, s2_masks_base, scored_raw_base, prot_u, post_guard, u_guard, ev_cfg, root_seed, scorer, sky_cache_dir)
                ctrl_audit_rows.extend(out_v["ctrl_audits"])
                fwd_by_variant[vname] += int(out_v["new_fwd"])
            elif vname == "S2":
                out_v = apply_s2_regional_sky_aggregation(scored_raw_base, s2_masks_base, prot_u, post_guard, flags_base, cond, ev_cfg, agg_mode="wmed_guard", tau_strong=1.5)
                out_v["s2_rows"] = s2_rows_base; out_v["s2_masks"] = s2_masks_base
            elif vname == "S2_wmean":
                out_v = apply_s2_regional_sky_aggregation(scored_raw_base, s2_masks_base, prot_u, post_guard, flags_base, cond, ev_cfg, agg_mode="wmean")
                out_v["s2_rows"] = s2_rows_base; out_v["s2_masks"] = s2_masks_base
            elif vname == "S3":
                out_v = apply_s3_spatial_sky_consistency(scored_raw_base, s2_masks_base, prot_u, post_guard, flags_base, cond, ev_cfg)
                out_v["s2_rows"] = s2_rows_base; out_v["s2_masks"] = s2_masks_base
            else:
                raise ValueError(f"Unknown sky variant: {vname}")
            wall_by_variant[vname] += time.perf_counter() - tv0
            v_outputs[vname] = out_v

            cf = out_v["caps_final"]
            # Hard invariant checks: non-sky pixels (road, buildings, veg, wires, UI, T1, immutable) MUST be 100% invariant!
            non_sky_changed_px = int(((cf != caps_s0) & (~sky_ref) & non_u0).sum())
            wire_loss_px = int((thin_b0 & (cf != KEEP)).sum())
            imm_loss_px = int(((u0 | other_t1 | p_imm | post_guard) & (cf != KEEP)).sum())

            sk = compute_klr_domain_metrics(cf, sky_ref & non_u0)
            gl = compute_klr_domain_metrics(cf, non_u0)
            gd = analyze_grid_and_permission_boundaries(
                cf, out_v["caps_pre_guard"], non_u0, sky_ref, road_ref,
                out_v["s2_rows"], out_v["s2_masks"], out_v["scored_rows_cons"], cond, grid=3
            )

            # Localized high-evidence sky preservation
            n_sk_k = int(s0_sky_keep_mask.sum())
            n_sk_sk = int(s0_sky_strong_keep_mask.sum())
            keep_ret = round(100.0 * float((s0_sky_keep_mask & (cf == KEEP)).sum()) / n_sk_k, 2) if n_sk_k > 0 else ""
            keep_to_inpaint_px = int((s0_sky_keep_mask & (cf == INPAINT)).sum())
            strong_keep_ret = round(100.0 * float((s0_sky_strong_keep_mask & (cf == KEEP)).sum()) / n_sk_sk, 2) if n_sk_sk > 0 else ""
            strong_k_to_r_px = int((s0_sky_strong_keep_mask & (cf == INPAINT)).sum())

            per_slot_rows.append({
                "split": sp,
                "sample_id": sid,
                "country": meta["country"],
                "group": meta["group"],
                "condition": cond,
                "variant": vname,
                "caps_sha256": permission_map_sha256(cf),
                "global_E_pct": gl["editable_pct"],
                "global_R_pct": gl["inpaint_pct"],
                "sky_support_px": sk["support_px"],
                "sky_K_pct": sk["keep_pct"],
                "sky_L_pct": sk["light_pct"],
                "sky_R_pct": sk["inpaint_pct"],
                "sky_E_pct": sk["editable_pct"],
                "artificial_grid_sky_px": gd["artificial_grid_sky_px"],
                "artificial_grid_total_px": gd["artificial_grid_boundary_length_px"],
                "longest_artificial_boundary_px": gd["longest_artificial_boundary_px"],
                "sky_disagreement_pct": gd["sky_disagreement_pct"],
                "sky_entropy_bits": gd["sky_entropy_bits"],
                "sky_perm_cc_total": gd["sky_perm_cc_total"],
                "sky_internal_bnd_px": gd["sky_internal_bnd_px"],
                "sky_internal_bnd_KL_px": gd["sky_internal_bnd_KL_px"],
                "sky_internal_bnd_LR_px": gd["sky_internal_bnd_LR_px"],
                "sky_internal_bnd_KR_px": gd["sky_internal_bnd_KR_px"],
                "s0_sky_keep_px": n_sk_k,
                "s0_sky_keep_retained_pct": keep_ret,
                "s0_sky_keep_to_R_px": keep_to_inpaint_px,
                "s0_sky_strong_keep_px": n_sk_sk,
                "s0_sky_strong_keep_retained_pct": strong_keep_ret,
                "s0_sky_strong_keep_to_R_px": strong_k_to_r_px,
                "non_sky_changed_px": non_sky_changed_px,
                "wire_loss_px": wire_loss_px,
                "immutable_loss_px": imm_loss_px,
                "invariants_pass": (non_sky_changed_px == 0 and wire_loss_px == 0 and imm_loss_px == 0),
            })

        if idx_i % 20 == 0 or idx_i == len(items):
            print(f"[r12.2] {idx_i}/{len(items)} ({sid}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    _write_csv(out_dir / "per-slot-sky-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "s1-control-placement-audit.csv", ctrl_audit_rows)

    # Compute paired deltas & bootstrap 95% CIs vs S0 (overall, Tail/Medium, A/B/C/D)
    by_key = {(r["split"], r["variant"], r["sample_id"]): r for r in per_slot_rows}
    paired_rows: list[dict[str, Any]] = []
    for sp in sorted({r["split"] for r in per_slot_rows}):
        sids_all = sorted({r["sample_id"] for r in per_slot_rows if r["split"] == sp})
        strata_subs: list[tuple[str, list[str]]] = [("ALL", sids_all)]
        for grp in ("Medium", "Tail"):
            sub_g = [s for s in sids_all if by_key[(sp, "S0", s)]["group"] == grp]
            if sub_g:
                strata_subs.append((f"Group:{grp}", sub_g))
        for c_code in ("A", "B", "C", "D"):
            sub_c = [s for s in sids_all if by_key[(sp, "S0", s)]["condition"] == c_code]
            if sub_c:
                strata_subs.append((f"Cond:{c_code}", sub_c))

        for vname in active_variants:
            if vname == "S0":
                continue
            for st_lbl, s_list in strata_subs:
                for col in ("sky_R_pct", "sky_E_pct", "sky_disagreement_pct", "artificial_grid_sky_px", "sky_internal_bnd_px", "sky_perm_cc_total"):
                    va, vb, cl = [], [], []
                    for sid in s_list:
                        ra, rb = by_key[(sp, vname, sid)], by_key[(sp, "S0", sid)]
                        if ra[col] != "" and rb[col] != "":
                            va.append(float(ra[col])); vb.append(float(rb[col])); cl.append(sid)
                    if not va:
                        continue
                    d = np.asarray(va) - np.asarray(vb)
                    bt = paired_cluster_bootstrap_delta(d, cl, n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED)
                    paired_rows.append({
                        "split": sp, "stratum": st_lbl, "comparison": f"{vname} - S0", "metric": col,
                        "n_valid": len(d),
                        "mean_a": round(float(np.mean(va)), 3), "mean_b": round(float(np.mean(vb)), 3),
                        "delta_mean": round(float(np.mean(d)), 3),
                        "delta_std": round(float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, 3),
                        "ci95_lo": round(float(bt["ci95_lo"]), 3), "ci95_hi": round(float(bt["ci95_hi"]), 3),
                    })
    _write_csv(out_dir / "paired-sky-deltas.csv", paired_rows)

    summary = {
        "stage1_baseline": args.stage1_baseline,
        "cohort": args.cohort,
        "variants": active_variants,
        "streetclip_forwards_by_variant": dict(fwd_by_variant),
        "wall_s_by_variant": {k: round(v, 2) for k, v in wall_by_variant.items()},
        "invariants_all_pass": all(r["invariants_pass"] for r in per_slot_rows),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "round12-2-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r12.2] DONE", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
