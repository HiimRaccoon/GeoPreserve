"""Experimental Phase 5 Round 12.3 Runner:
Road Permission Consistency Controlled Ablation (`R0`, `R1`, `R2`, `R3`).

Reuses 100% of persistent `r11_11_artifacts` Stage 1 masks & baseline Stage 2 XAI (`0` re-segmentation!).
- `R0`, `R2`, `R3` require ZERO new StreetCLIP forwards!
- `R1` (Connected Road Region XAI) runs StreetCLIP P2 strictly on 8-connected road/sidewalk components
  with legal controls, auditing control starvation, overlap, fallback, and Gaussian blur area bias!
- Strictly preserves T1, UI, immutable protections, Stage 1 road markings, C2 policy (`margin <= 0` -> road
  capped at LIGHT), Uninformative Flag, and Sky/Building/Vegetation = 100% baseline!
- Evaluates marking continuity & Inpaint leakage + critical `K->R` exposure on Val-160 (3,200 adjudicated
  points) & Dev-40 (800/836 points), PLUS road surface-type breakdown (ASPHALT, GRAVEL, COBBLESTONE,
  CONCRETE_OR_CURB)!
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
from geocera.evidence.regions import ROADS
from geocera.evidence.scoring import blurred_reference, derive_evidence
from geocera.experimental.round11_3 import apply_conservative_missing_evidence_policy
from geocera.experimental.round11_3_1 import apply_post_xai_guard, permission_map_sha256
from geocera.experimental.round11_8 import compute_r11_8_fragmentation
from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, POS_MARKING_LABELS, R11_9_BOOTSTRAPS, R11_9_SEED
from geocera.experimental.round11_11 import (
    compute_klr_domain_metrics,
    compute_marking_protection_and_leakage,
    compute_transition_matrix_for_group,
    paired_cluster_bootstrap_delta,
)
from geocera.experimental.round12_1 import analyze_grid_and_permission_boundaries
from geocera.experimental.round12_2 import audit_control_placement_validity
from geocera.experimental.round12_3 import (
    R12_3_VARIANTS,
    apply_r2_road_evidence_aggregation,
    apply_r3_spatial_road_consistency,
    build_connected_road_regions,
)
from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT, permissions
from geocera.generation.runner import LockedSources
from refinement_round11_2 import BatchedP2StreetCLIP, _read_csv, _write_csv
from refinement_round11_3_1 import _score_pending_tasks_streamed
from refinement_round12_1 import _base_keys_for_variant, _load_jsonl, _unpack_bool_2d, _unpack_bool_3d, _unpack_json


def _cap_name(v: int) -> str:
    return "KEEP" if int(v) == KEEP else ("LIGHT" if int(v) == CAP_LIGHT else "INPAINT")


def _score_r1_connected_road(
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
    road_cache_dir: Path,
) -> dict[str, Any]:
    u_rows, u_masks = build_connected_road_regions(s2_rows_base, s2_masks_base, tiny_fraction=float(ev_cfg["tiny_fraction"]))
    road_ridxs = [i for i, r in enumerate(u_rows) if str(r["semantic_label"]).lower() in ROADS]
    non_road_by_id = {str(r["region_id"]): r for r in scored_raw_base if str(r["semantic_label"]).lower() not in ROADS}

    ctrl_audits: list[dict[str, Any]] = []
    pend: list[tuple[Any, np.ndarray, tuple[int, int] | None]] = []
    audit_by_ridx: dict[int, dict[str, Any]] = {}

    for ri in road_ridxs:
        r = u_rows[ri]
        m = u_masks[ri]
        aud = audit_control_placement_validity(m, src_id, 0, root_seed, "area-control-r12-3-road-conn", 32, u_guard)
        audit_by_ridx[ri] = aud
        ctrl_audits.append({"sample_id": sid, "region_id": r["region_id"], "semantic_label": r["semantic_label"], **{k: v for k, v in aud.items() if k not in ("offsets", "iou_to_region")}})
        if not r["too_small"]:
            m_sha = aud["mask_sha"]
            pend.append((("R", m_sha), m, None))
            for dx, dy in aud["offsets"]:
                pend.append((("C", m_sha, dx, dy), m, (dx, dy)))

    cpath = road_cache_dir / f"{sid}_R1.npz"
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
        uniq_pend, seen_k = [], set()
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

    cos_rows = [base_cos]
    rd_descs = []
    nxt = 1
    for ri in road_ridxs:
        r = u_rows[ri]
        aud = audit_by_ridx[ri]
        m_sha = aud["mask_sha"]
        if r["too_small"]:
            cos_rows.append(base_cos)
            rd_descs.append({**r, "variant_index": nxt, "controls": []})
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
            rd_descs.append({**r, "variant_index": r_vidx, "controls": ctrls})

    rd_ev_cfg = {**ev_cfg, "controls_max": 32}
    rd_sc_out = derive_evidence(np.stack(cos_rows, axis=0), rd_descs, class_id, confuser, rd_ev_cfg) if rd_descs else {"regions": []}
    rd_scored_by_id = {str(r["region_id"]): r for r in rd_sc_out["regions"]}

    # Recompute exact full-image uninformative + C2 caution across BOTH unified road + unchanged non-road rows!
    from geocera.evidence.regions import permission_ceiling
    from geocera.generation.policy import ORDER
    floor = float(ev_cfg["threshold_floor"])
    all_I = [abs(float(r["B3"]["I"])) for r in rd_sc_out["regions"]] + [abs(float(r["B3"]["I"])) for r in non_road_by_id.values()]
    full_uninf = all(v < floor for v in all_I)
    other_id = int(confuser["confuser_id"])
    margin0 = float(float(base_cos[int(class_id)]) - float(base_cos[other_id]))
    caution_active = (margin0 <= 0.0) if ev_cfg.get("caution_policy") == "hierarchical" else (
        (int(np.argmax(base_cos)) != int(class_id)) or (margin0 <= 0.0) or bool(confuser.get("weak_flag", False))
    )
    for rid_k, sr in list(rd_scored_by_id.items()):
        perms = {}
        for c_code in "ABCD":
            common = permission_ceiling(sr["semantic_label"], c_code)
            if full_uninf or (caution_active and str(sr["semantic_label"]).lower() in ROADS):
                common = min(common, "light_only", key=ORDER.__getitem__)
            perms[c_code] = {
                "B1": common,
                "B2": min(common, sr["B2"]["cap"], key=ORDER.__getitem__),
                "B3": min(common, sr["B3"]["cap"], key=ORDER.__getitem__),
            }
        rd_scored_by_id[rid_k] = {**sr, "permissions": perms}

    full_scored_raw = [rd_scored_by_id[str(r["region_id"])] if str(r["region_id"]) in rd_scored_by_id else non_road_by_id[str(r["region_id"])] for r in u_rows]
    cons = apply_conservative_missing_evidence_policy(full_scored_raw, u_masks, prot_u, cond)
    caps_fin = apply_post_xai_guard(cons["caps_b3_cons"], post_guard)

    for ca in ctrl_audits:
        sr = rd_scored_by_id.get(ca["region_id"], {})
        b3 = sr.get("B3", {})
        ca["raw_I_b3"] = round(float(b3["I"]), 6) if b3.get("I") is not None else ""
        ca["tau_b3"] = round(float(b3["tau"]), 6) if b3.get("tau") is not None else ""
        ca["u_b3"] = round(float(b3["u"]), 4) if b3.get("u") is not None else ""
        ca["b3_cap"] = str(b3.get("cap", ""))
        ca["na_reason"] = str(b3.get("na_reason") or "")

    return {
        "s2_rows": u_rows, "s2_masks": u_masks,
        "scored_rows_raw": full_scored_raw, "scored_rows_cons": cons["rows_cons"],
        "caps_pre_guard": cons["caps_b3_cons"], "caps_final": caps_fin,
        "ctrl_audits": ctrl_audits, "new_fwd": new_fwd,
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
    p.add_argument("--r11-8-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--r11-9-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-9")
    p.add_argument("--cache-dir", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_11_r12_work/cache"))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round12-3")
    p.add_argument("--stage1-baseline", type=str, default="I6_noWF")
    p.add_argument("--cohort", choices=("dev40", "val160", "all"), default="all")
    p.add_argument("--variants", type=str, default="R0,R1,R2,R3")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    t0 = time.perf_counter()
    active_variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    need_gpu = "R1" in active_variants

    r42_cfg = load_config(args.r42_config)
    r42_science = r42_cfg.scientific
    ev_cfg = r42_science["evidence"]
    root_seed = int(r42_science["root_seed"])

    data, scorer = None, None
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

    # Load Val-160 3,200 adjudicated points for marking leakage, critical K->R, & surface-type preservation!
    val_pts = _read_csv(args.r11_8_dir / "blinded-audit-points.csv")
    val_ann1 = {(r["sample_id"], int(r["point_index"])): r["fine_label"] for r in _read_csv(args.r11_8_dir / "blinded-audit-annotations.csv")}
    val_adj = {(r["sample_id"], int(r["point_index"])): r["adjudicated_label"] for r in _read_csv(args.r11_9_dir / "adjudication-annotations.csv")}
    val_pts_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pt in val_pts:
        k = (pt["sample_id"], int(pt["point_index"]))
        val_pts_by_sid[pt["sample_id"]].append({**pt, "eval_label": val_adj.get(k, val_ann1[k])})

    ckey, rkey, mkey, sckey, _ = _base_keys_for_variant(args.stage1_baseline)
    raw_key = "s2_i1_scored_raw" if args.stage1_baseline != "I6" else "s2_i6_scored_raw"
    flg_key = "s2_i1_flags" if args.stage1_baseline != "I6" else "s2_i6_flags"
    prot_key = "prot_union_i1" if args.stage1_baseline != "I6" else "prot_union_i6"
    mk_key = "m4_dil" if args.stage1_baseline != "I6" else "m4_dil"

    art_dir = args.cache_dir / "r11_11_artifacts"
    road_cache_dir = args.cache_dir / "r12_3_road_cosines"
    road_cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_slot_rows: list[dict[str, Any]] = []
    ctrl_audit_rows: list[dict[str, Any]] = []
    val_pts_scored: list[dict[str, Any]] = []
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
            sw_ref = _unpack_bool_2d(zp["sw_full"], shape)
            rs_ref = (road_ref | sw_ref) & non_u0
            g3 = _unpack_bool_2d(zp["g3_mask"], shape)
            u_nav = _unpack_bool_2d(zp["u_nav"], shape)
            thin_b0 = _unpack_bool_2d(zp["thin_b0"], shape)
            other_t1 = _unpack_bool_2d(zp["other_t1"], shape)
            p_imm = _unpack_bool_2d(zp["p_immutable"], shape)
            m4_dil = _unpack_bool_2d(zp[mk_key], shape)
            wf_dil = _unpack_bool_2d(zp["wf_new_dil"], shape)
            s1_mark = m4_dil | (wf_dil if args.stage1_baseline == "I6" else np.zeros(shape, dtype=bool))
            post_guard = g3 | u_nav | thin_b0
            prot_u = _unpack_bool_2d(zp[prot_key], shape)
            caps_r0 = zp[ckey].astype(np.uint8)
            s2_rows_base = _unpack_json(zp[rkey])
            s2_masks_base = _unpack_bool_3d(zp[mkey], len(s2_rows_base), shape)
            scored_cons_base = _unpack_json(zp[sckey])
            scored_raw_base = _unpack_json(zp[raw_key])
            flags_base = _unpack_json(zp[flg_key])

        rgb_x = data.source(src_id)[0] if need_gpu else None
        caps_pre_r0 = permissions(scored_cons_base, s2_masks_base, prot_u, "B3", cond)

        # Track baseline road KEEP pixels from XAI (`u > 1.0`) to check localized Keep retention!
        r0_road_keep_mask = np.zeros(shape, dtype=bool)
        for r_sc, m2 in zip(scored_cons_base, s2_masks_base, strict=True):
            if str(r_sc["semantic_label"]).lower() in ROADS and r_sc["B3"]["u"] is not None and float(r_sc["B3"]["u"]) > 1.0:
                r0_road_keep_mask |= m2
        r0_road_keep_mask &= non_u0 & (~post_guard)

        caps_by_v: dict[str, np.ndarray] = {}
        for vname in active_variants:
            tv0 = time.perf_counter()
            if vname == "R0":
                out_v = {"s2_rows": s2_rows_base, "s2_masks": s2_masks_base, "scored_rows_cons": scored_cons_base, "caps_pre_guard": caps_pre_r0, "caps_final": caps_r0}
            elif vname == "R1":
                out_v = _score_r1_connected_road(sid, src_id, cond, class_id, confuser, rgb_x, base_cos, s2_rows_base, s2_masks_base, scored_raw_base, prot_u, post_guard, u_guard, ev_cfg, root_seed, scorer, road_cache_dir)
                ctrl_audit_rows.extend(out_v["ctrl_audits"])
                fwd_by_variant[vname] += int(out_v["new_fwd"])
            elif vname == "R2":
                out_v = apply_r2_road_evidence_aggregation(scored_raw_base, s2_masks_base, prot_u, post_guard, flags_base, cond, ev_cfg)
                out_v["s2_rows"] = s2_rows_base; out_v["s2_masks"] = s2_masks_base
            elif vname == "R3":
                out_v = apply_r3_spatial_road_consistency(scored_raw_base, s2_masks_base, prot_u, post_guard, flags_base, cond, ev_cfg)
                out_v["s2_rows"] = s2_rows_base; out_v["s2_masks"] = s2_masks_base
            else:
                raise ValueError(f"Unknown road variant: {vname}")
            wall_by_variant[vname] += time.perf_counter() - tv0
            cf = out_v["caps_final"]
            caps_by_v[vname] = cf

            # Hard invariant checks
            non_road_changed_px = int(((cf != caps_r0) & (~rs_ref) & non_u0).sum())
            mark_loss_px = int((s1_mark & non_u0 & (cf != KEEP)).sum())
            imm_loss_px = int(((u0 | other_t1 | p_imm | post_guard) & (cf != KEEP)).sum())
            c2_violation_px = int((rs_ref & (cf == INPAINT)).sum()) if bool(flags_base.get("caution", False)) else 0

            rd = compute_klr_domain_metrics(cf, road_ref & non_u0)
            gl = compute_klr_domain_metrics(cf, non_u0)
            frag = compute_r11_8_fragmentation(road_ref & non_u0, cf, s1_mark, u_guard)
            gd = analyze_grid_and_permission_boundaries(
                cf, out_v["caps_pre_guard"], non_u0, sky_ref, road_ref,
                out_v["s2_rows"], out_v["s2_masks"], out_v["scored_rows_cons"], cond, grid=3
            )

            n_rk = int(r0_road_keep_mask.sum())
            rk_ret = round(100.0 * float((r0_road_keep_mask & (cf == KEEP)).sum()) / n_rk, 2) if n_rk > 0 else ""
            rk_to_r_px = int((r0_road_keep_mask & (cf == INPAINT)).sum())

            per_slot_rows.append({
                "split": sp,
                "sample_id": sid,
                "country": meta["country"],
                "group": meta["group"],
                "condition": cond,
                "c2_caution": bool(flags_base.get("caution", False)),
                "variant": vname,
                "caps_sha256": permission_map_sha256(cf),
                "global_E_pct": gl["editable_pct"],
                "global_R_pct": gl["inpaint_pct"],
                "road_support_px": rd["support_px"],
                "road_K_pct": rd["keep_pct"],
                "road_L_pct": rd["light_pct"],
                "road_R_pct": rd["inpaint_pct"],
                "road_E_pct": rd["editable_pct"],
                "road_keep_cc": int(frag["road_keep_cc"]),
                "road_keep_cc_per_mp": frag["cc_per_mp_road"],
                "road_boundary_per_1k_edit": frag["boundary_len_per_1k_editable"],
                "artificial_grid_road_px": gd["artificial_grid_road_px"],
                "road_disagreement_pct": gd["road_disagreement_pct"],
                "road_entropy_bits": gd["road_entropy_bits"],
                "road_perm_cc_total": gd["road_perm_cc_total"],
                "road_internal_bnd_px": gd["road_internal_bnd_px"],
                "road_internal_bnd_KL_px": gd["road_internal_bnd_KL_px"],
                "road_internal_bnd_LR_px": gd["road_internal_bnd_LR_px"],
                "road_internal_bnd_KR_px": gd["road_internal_bnd_KR_px"],
                "r0_road_keep_px": n_rk,
                "r0_road_keep_retained_pct": rk_ret,
                "r0_road_keep_to_R_px": rk_to_r_px,
                "non_road_changed_px": non_road_changed_px,
                "s1_mark_loss_px": mark_loss_px,
                "immutable_loss_px": imm_loss_px,
                "c2_violation_px": c2_violation_px,
                "invariants_pass": (non_road_changed_px == 0 and mark_loss_px == 0 and imm_loss_px == 0 and c2_violation_px == 0),
            })

        if sp == "Val-160":
            for pt in val_pts_by_sid[sid]:
                px, py = int(pt["x"]), int(pt["y"])
                rec = {**pt}
                for vname in active_variants:
                    rec[f"{vname}_cap"] = _cap_name(int(caps_by_v[vname][py, px]))
                val_pts_scored.append(rec)

        if idx_i % 20 == 0 or idx_i == len(items):
            print(f"[r12.3] {idx_i}/{len(items)} ({sid}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    _write_csv(out_dir / "per-slot-road-metrics.csv", per_slot_rows)
    _write_csv(out_dir / "r1-control-placement-audit.csv", ctrl_audit_rows)

    # Surface-type & marking safety evaluation on Val-160 points (if Val-160 included!)
    if val_pts_scored:
        val_set_a = [pt for pt in val_pts_scored if pt["audit_set"] == "probability_stratified"]
        surf_rows: list[dict[str, Any]] = []
        for s_lbl, lset in (
            ("marking_all", POS_MARKING_LABELS),
            ("all_critical", CRITICAL_GEO_LABELS),
            ("surface_ASPHALT", {"ASPHALT"}),
            ("surface_CONCRETE_OR_CURB", {"CONCRETE_OR_CURB"}),
            ("surface_GRAVEL", {"GRAVEL"}),
            ("surface_COBBLESTONE", {"COBBLESTONE"}),
        ):
            for vname in active_variants:
                lk_u = compute_marking_protection_and_leakage(val_pts_scored, vname, lset, label_key="eval_label", weighted=False)
                lk_ht = compute_marking_protection_and_leakage(val_set_a, vname, lset, label_key="eval_label", weighted=True)
                surf_rows.append({"category": s_lbl, "variant": vname, "scope": "Combined3200_Unw", **lk_u})
                surf_rows.append({"category": s_lbl, "variant": vname, "scope": "SetA_HT", **lk_ht})
        _write_csv(out_dir / "road-surface-and-marking-safety.csv", surf_rows)

        trans_rows: list[dict[str, Any]] = []
        for vname in active_variants:
            if vname == "R0":
                continue
            for gname, gset in (("marking", POS_MARKING_LABELS), ("all_critical", CRITICAL_GEO_LABELS)):
                tm = compute_transition_matrix_for_group(val_pts_scored, "R0", vname, gset, label_key="eval_label")
                trans_rows.append({"from_variant": "R0", "to_variant": vname, "group": gname, **tm})
        _write_csv(out_dir / "road-critical-transitions.csv", trans_rows)

    # Paired deltas & bootstrap CIs vs R0
    by_key = {(r["split"], r["variant"], r["sample_id"]): r for r in per_slot_rows}
    paired_rows: list[dict[str, Any]] = []
    for sp in sorted({r["split"] for r in per_slot_rows}):
        sids_all = sorted({r["sample_id"] for r in per_slot_rows if r["split"] == sp})
        strata_subs: list[tuple[str, list[str]]] = [("ALL", sids_all)]
        for grp in ("Medium", "Tail"):
            sub_g = [s for s in sids_all if by_key[(sp, "R0", s)]["group"] == grp]
            if sub_g:
                strata_subs.append((f"Group:{grp}", sub_g))
        for c_code in ("A", "B", "C", "D"):
            sub_c = [s for s in sids_all if by_key[(sp, "R0", s)]["condition"] == c_code]
            if sub_c:
                strata_subs.append((f"Cond:{c_code}", sub_c))

        for vname in active_variants:
            if vname == "R0":
                continue
            for st_lbl, s_list in strata_subs:
                for col in ("road_E_pct", "road_R_pct", "road_disagreement_pct", "artificial_grid_road_px", "road_internal_bnd_px", "road_keep_cc_per_mp"):
                    va, vb, cl = [], [], []
                    for sid in s_list:
                        ra, rb = by_key[(sp, vname, sid)], by_key[(sp, "R0", sid)]
                        if ra[col] != "" and rb[col] != "":
                            va.append(float(ra[col])); vb.append(float(rb[col])); cl.append(sid)
                    if not va:
                        continue
                    d = np.asarray(va) - np.asarray(vb)
                    bt = paired_cluster_bootstrap_delta(d, cl, n_boot=R11_9_BOOTSTRAPS, seed=R11_9_SEED)
                    paired_rows.append({
                        "split": sp, "stratum": st_lbl, "comparison": f"{vname} - R0", "metric": col,
                        "n_valid": len(d),
                        "mean_a": round(float(np.mean(va)), 3), "mean_b": round(float(np.mean(vb)), 3),
                        "delta_mean": round(float(np.mean(d)), 3),
                        "delta_std": round(float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, 3),
                        "ci95_lo": round(float(bt["ci95_lo"]), 3), "ci95_hi": round(float(bt["ci95_hi"]), 3),
                    })
    _write_csv(out_dir / "paired-road-deltas.csv", paired_rows)

    summary = {
        "stage1_baseline": args.stage1_baseline,
        "cohort": args.cohort,
        "variants": active_variants,
        "streetclip_forwards_by_variant": dict(fwd_by_variant),
        "wall_s_by_variant": {k: round(v, 2) for k, v in wall_by_variant.items()},
        "invariants_all_pass": all(r["invariants_pass"] for r in per_slot_rows),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "round12-3-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r12.3] DONE", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
