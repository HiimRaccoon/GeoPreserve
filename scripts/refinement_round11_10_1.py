"""Phase 5 Generation Refinement Round 11.10.1 — Methodology Errata & UIT HG7 Verification.

Strictly read-only on historical Round 11.8, Round 11.9, and Round 11.10 reports.
Outputs ALL corrected tables, errata analyses, UIT HG7 verification, and figures exclusively
into `reports/phase5-refinement-round11-10-1/`.
Does NOT lock N=96 or approve any new validation protocol.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _flt(v: Any, default: float = float("nan")) -> float:
    try:
        s = str(v).strip()
        if s == "" or s.lower() == "nan":
            return default
        return float(s)
    except Exception:
        return default


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Mode 1: UIT CPU-Only HG7 Verification on Existing Stage 1 Metadata
# ---------------------------------------------------------------------------


def run_hg7_uit(args: argparse.Namespace) -> None:
    """CPU-only verification of HG7 using existing UIT Stage 1 GroundingDINO+SAM2 cache
    and the fixed `extract_original_text_t1_mask()` from `round11_9.py`.

    ZERO re-segmentation! ZERO GPU! Reads locked `shared-manifest.jsonl` + `segment` + `stage0-ui-masked`.
    """
    from geocera.experimental.round11_2 import build_ui_guard
    from geocera.experimental.round11_6 import circular_dilate, core_t1_radius, is_marking_candidate_row
    from geocera.experimental.round11_9 import extract_original_text_t1_mask
    from geocera.generation.runner import LockedSources
    from geocera.shared import blob_for, decode_masks

    t0 = time.perf_counter()
    r114_cfg = json.loads(Path(args.r11_4_config).read_text(encoding="utf-8"))
    ns = SimpleNamespace(
        config=args.r42_config,
        stage0=args.stage0,
        dataset=args.dataset,
        shared_manifest=args.shared_manifest,
        shared_sha256=args.shared_sha256,
        model_lock=args.model_lock,
    )
    data = LockedSources(ns)

    dev_samples = _load_jsonl(Path(args.dev_sample))
    val_samples = _load_jsonl(Path(args.val_sample))
    all_items: list[tuple[str, dict[str, Any]]] = [("Dev-40", s) for s in dev_samples] + [("Val-160", s) for s in val_samples]

    rows: list[dict[str, Any]] = []
    label_counter_all: Counter[str] = Counter()
    for split_name, s in all_items:
        sid = str(s["sample_id"])
        src_id = str(s["source_id"])
        _, _, _, _, ui_u0 = data.source(src_id)
        segment = data.stages["segment"][src_id]
        _, seg_meta, packed = blob_for(data.shared_root, segment)
        s1_masks_arr, _ = decode_masks(seg_meta, packed)
        s1_rows = list(seg_meta["regions"])
        s1_masks = [s1_masks_arr[i] for i in range(len(s1_rows))]
        ui_info = build_ui_guard(ui_u0, r114_cfg["e0_ui_guard"])
        u_guard = ui_info["u_guard"]
        non_u0 = ~u_guard
        h, w = u_guard.shape[:2]
        r_t1 = core_t1_radius((h, w))

        # Fixed extraction (R11.9)
        ext = extract_original_text_t1_mask(s1_rows, s1_masks, u_guard, include_signs_and_plates=True)
        m_text_signs = ext["mask_text_and_signs"]
        m_written_only = ext["mask_written_text_only"]
        for k, v in ext["matched_labels"].items():
            label_counter_all[f"{split_name}:{k}"] += int(v)

        # Compute P_other_T1 (exact I6 immutable non-marking T1 protection, which is invariant across I0/I1/I6_noWF/I6)
        raw_other_t1 = np.zeros((h, w), dtype=bool)
        n_t1_total = 0
        n_t1_marking_cand = 0
        t1_labels_present: Counter[str] = Counter()
        for r0, m0 in zip(s1_rows, s1_masks, strict=True):
            if str(r0.get("tier", "")) != "T1":
                continue
            n_t1_total += 1
            lbl = str(r0.get("semantic_label", "")).strip().lower()
            t1_labels_present[lbl] += 1
            if is_marking_candidate_row(r0):
                n_t1_marking_cand += 1
            else:
                raw_other_t1 |= np.asarray(m0, dtype=bool)
        p_other_t1 = circular_dilate(raw_other_t1, r_t1) & non_u0 if raw_other_t1.any() else np.zeros((h, w), dtype=bool)

        loss_text_signs_vs_pother = int((m_text_signs & (~p_other_t1)).sum())
        loss_written_vs_pother = int((m_written_only & (~p_other_t1)).sum())

        # Optional direct cross-check against saved Val-160 mask_final_K.png when available
        fk_loss_text_signs: int | str = ""
        fk_loss_written: int | str = ""
        if args.val_viz_dir:
            fk_path = Path(args.val_viz_dir) / sid / "mask_final_K.png"
            if fk_path.is_file():
                from PIL import Image
                m_fk = np.asarray(Image.open(fk_path)) > 0
                fk_loss_text_signs = int((m_text_signs & (~m_fk)).sum())
                fk_loss_written = int((m_written_only & (~m_fk)).sum())

        rows.append({
            "split": split_name,
            "sample_id": sid,
            "source_id": src_id,
            "country": str(s.get("country", "")),
            "condition": str(s.get("condition", "")),
            "n_t1_detections": n_t1_total,
            "n_t1_marking_cand": n_t1_marking_cand,
            "p_other_t1_px": int(p_other_t1.sum()),
            "text_and_signs_px": int(ext["text_and_signs_px"]),
            "written_text_only_px": int(ext["written_text_only_px"]),
            "loss_text_signs_vs_p_other_t1_px": loss_text_signs_vs_pother,
            "loss_written_only_vs_p_other_t1_px": loss_written_vs_pother,
            "loss_text_signs_vs_i6_final_K_px": fk_loss_text_signs,
            "loss_written_only_vs_i6_final_K_px": fk_loss_written,
            "hg7_status_text_signs": (
                "PASS_NON_VACUOUS" if (ext["text_and_signs_px"] > 0 and loss_text_signs_vs_pother == 0)
                else ("NO_GDINO_TEXT_SIGN_DETECTION" if ext["text_and_signs_px"] == 0 else "FAIL_LEAK")
            ),
            "hg7_status_written_only": (
                "PASS_NON_VACUOUS" if (ext["written_text_only_px"] > 0 and loss_written_vs_pother == 0)
                else ("NO_GDINO_WRITTEN_TEXT_DETECTION" if ext["written_text_only_px"] == 0 else "FAIL_LEAK")
            ),
            "matched_t1_labels": ";".join(f"{k}:{v}" for k, v in sorted(ext["matched_labels"].items())),
            "all_t1_labels": ";".join(f"{k}:{v}" for k, v in sorted(t1_labels_present.items())),
        })

    wall_s = time.perf_counter() - t0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "hg7-uit-verification.csv", rows)

    summary_by_split: dict[str, Any] = {}
    for sp in ("Dev-40", "Val-160"):
        sub = [r for r in rows if r["split"] == sp]
        summary_by_split[sp] = {
            "n_sources": len(sub),
            "n_with_text_and_signs": sum(1 for r in sub if int(r["text_and_signs_px"]) > 0),
            "total_text_and_signs_px": sum(int(r["text_and_signs_px"]) for r in sub),
            "total_loss_text_signs_vs_p_other_t1_px": sum(int(r["loss_text_signs_vs_p_other_t1_px"]) for r in sub),
            "n_with_written_text_only": sum(1 for r in sub if int(r["written_text_only_px"]) > 0),
            "total_written_text_only_px": sum(int(r["written_text_only_px"]) for r in sub),
            "total_loss_written_only_vs_p_other_t1_px": sum(int(r["loss_written_only_vs_p_other_t1_px"]) for r in sub),
            "n_with_i6_final_K_checked": sum(1 for r in sub if r["loss_text_signs_vs_i6_final_K_px"] != ""),
            "total_loss_text_signs_vs_i6_final_K_px": sum(
                int(r["loss_text_signs_vs_i6_final_K_px"]) for r in sub if r["loss_text_signs_vs_i6_final_K_px"] != ""
            ),
            "total_loss_written_only_vs_i6_final_K_px": sum(
                int(r["loss_written_only_vs_i6_final_K_px"]) for r in sub if r["loss_written_only_vs_i6_final_K_px"] != ""
            ),
            "hg7_verdict": (
                "PASS_NON_VACUOUS"
                if (
                    sum(int(r["text_and_signs_px"]) for r in sub) > 0
                    and sum(int(r["written_text_only_px"]) for r in sub) > 0
                    and sum(int(r["loss_text_signs_vs_p_other_t1_px"]) for r in sub) == 0
                    and sum(int(r["loss_written_only_vs_p_other_t1_px"]) for r in sub) == 0
                )
                else "CHECK_NEEDED"
            ),
        }

    summary = {
        "shared_manifest": str(args.shared_manifest),
        "shared_sha256": str(args.shared_sha256),
        "wall_seconds_cpu": round(wall_s, 3),
        "gpu_hours": 0.0,
        "re_segmentation_runs": 0,
        "splits": summary_by_split,
        "matched_label_counts": dict(sorted(label_counter_all.items())),
    }
    (out_dir / "hg7-uit-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r11.10.1 hg7-uit] DONE", json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Local Methodology Corrections, Simulations, Figures & Reconciliation
# ---------------------------------------------------------------------------


def run_local(args: argparse.Namespace) -> dict[str, Any]:
    from geocera.experimental.round11_9 import CRITICAL_GEO_LABELS, POS_MARKING_LABELS, POS_THIN_LABELS
    from geocera.experimental.round11_10 import (
        R11_10_SEED,
        check_stratified_allocation_feasibility,
        compute_imperfect_detection_upper_bound,
        reallocate_r118_image_quotas,
        simulate_allocation_ess_comparison,
        simulate_power_and_sample_size,
        validate_human_annotation_export,
    )

    r118_dir = Path(args.r11_8_dir)
    r119_dir = Path(args.r11_9_dir)
    r1110_dir = Path(args.r11_10_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # Load read-only R11.8 / R11.9 / R11.10 data
    pts_raw = _read_csv(r118_dir / "blinded-audit-points.csv")
    ann1_raw = _read_csv(r118_dir / "blinded-audit-annotations.csv")
    adj_119 = _read_csv(r119_dir / "adjudication-annotations.csv")
    per_slot = _read_csv(r118_dir / "per-slot-metrics.csv")
    human_q = _read_csv(r1110_dir / "human-review-queue.csv")
    pool_json = json.loads((r1110_dir / "pool-availability-summary.json").read_text(encoding="utf-8"))

    a1_map = {(r["sample_id"], int(r["point_index"])): r for r in ann1_raw}
    adj_map = {(r["sample_id"], int(r["point_index"])): r for r in adj_119}
    all_sids = sorted({r["sample_id"] for r in per_slot if r["variant"] == "I6"})
    set_a = [p for p in pts_raw if p["audit_set"] == "probability_stratified"]

    # 1. Exact R11.8 Stratum Areas & Positive Rates from REAL Val-160 Set A
    strata_by_src_map: dict[str, dict[str, float]] = defaultdict(dict)
    actual_counts_by_stratum: Counter[str] = Counter()
    st_pos_mk: dict[str, list[int]] = defaultdict(list)
    st_pos_thin: dict[str, list[int]] = defaultdict(list)
    st_pos_crit: dict[str, list[int]] = defaultdict(list)

    for p in set_a:
        st = p["stratum"]
        k = (p["sample_id"], int(p["point_index"]))
        lbl = adj_map[k]["adjudicated_label"] if k in adj_map else a1_map[k]["fine_label"]
        strata_by_src_map[p["sample_id"]][st] = _flt(p["stratum_area_px"], 0.0)
        actual_counts_by_stratum[st] += 1
        st_pos_mk[st].append(1 if lbl in POS_MARKING_LABELS else 0)
        st_pos_thin[st].append(1 if lbl in POS_THIN_LABELS else 0)
        st_pos_crit[st].append(1 if lbl in CRITICAL_GEO_LABELS else 0)

    strata = sorted(st_pos_crit.keys())
    mk_rates = {s: float(np.mean(st_pos_mk[s])) for s in strata}
    thin_rates = {s: float(np.mean(st_pos_thin[s])) for s in strata}
    crit_rates = {s: float(np.mean(st_pos_crit[s])) for s in strata}
    strata_list = [strata_by_src_map[s] for s in all_sids]

    # Verify exact stratum-by-stratum parity of reallocate_r118_image_quotas vs REAL blinded-audit-points.csv!
    sim_counts_by_stratum: Counter[str] = Counter()
    for r in strata_list:
        q = reallocate_r118_image_quotas(r)
        for s, v in q.items():
            sim_counts_by_stratum[s] += int(v)
    stratum_parity_rows = [
        {
            "stratum": s,
            "real_r118_setA_pts": int(actual_counts_by_stratum[s]),
            "sim_with_redistribution_pts": int(sim_counts_by_stratum[s]),
            "diff_exact_vs_real": int(sim_counts_by_stratum[s] - actual_counts_by_stratum[s]),
            "total_area_px": int(sum(d.get(s, 0.0) for d in strata_list)),
        }
        for s in strata
    ]
    _write_csv(out_dir / "r118-redistribution-parity.csv", stratum_parity_rows)

    # 2. Corrected Allocation Comparison (2,400 exact vs buggy legacy ~2,006)
    alloc_rows: list[dict[str, Any]] = []
    for target_lbl, rate_map in (("marking", mk_rates), ("thin", thin_rates), ("all_critical", crit_rates)):
        sim = simulate_allocation_ess_comparison(strata_list, rate_map, total_points_budget=2400)
        for dk in ("r11_8_legacy_no_redistribution", "r11_8_fixed_per_image", "pooled_pps", "pooled_neyman"):
            alloc_rows.append({
                "target_group": target_lbl,
                "allocation_design": dk,
                "nominal_budget_pts": 2400,
                "actual_simulated_pts": sim[dk]["total_allocated_pts"],
                "expected_pos_pts": sim[dk]["expected_pos_pts"],
                "expected_ess": sim[dk]["expected_ess"],
                "w_max_over_min_pos_strata": sim[dk]["w_max_over_min"],
                "w_max_over_min_all_strata": sim[dk].get("w_max_over_min_all_strata", sim[dk]["w_max_over_min"]),
            })
    _write_csv(out_dir / "corrected-allocation-comparison.csv", alloc_rows)

    # 3. Mathematical Feasibility Audit of Proposed Protocol Constraints
    total_areas_7 = {s: float(sum(d.get(s, 0.0) for d in strata_list)) for s in strata}
    # Also test a collapsed 5-stratum alternative (merging ultra-tiny A1+A2+A3 -> A_rare_protect)
    total_areas_5 = {
        "S1_rare_protect_A1_A2_A3": total_areas_7["A1_nav_ui_union"] + total_areas_7["A2_thin_union"] + total_areas_7["A3_road_marking_union"],
        "S2_road_released_A4": total_areas_7["A4_road_released_union"],
        "S3_road_unprot_A5": total_areas_7["A5_unprotected_road"],
        "S4_vehicle_imm_A6": total_areas_7["A6_vehicle_person_imm"],
        "S5_nonroad_bg_A7": total_areas_7["A7_nonroad_sky_bld_veg_bg"],
    }
    crit_rates_5 = {
        "S1_rare_protect_A1_A2_A3": float(np.mean(st_pos_crit["A1_nav_ui_union"] + st_pos_crit["A2_thin_union"] + st_pos_crit["A3_road_marking_union"])),
        "S2_road_released_A4": crit_rates["A4_road_released_union"],
        "S3_road_unprot_A5": crit_rates["A5_unprotected_road"],
        "S4_vehicle_imm_A6": crit_rates["A6_vehicle_person_imm"],
        "S5_nonroad_bg_A7": crit_rates["A7_nonroad_sky_bld_veg_bg"],
    }

    feas_scenarios = [
        ("R11.10_Protocol_7strata_B1920_q40_R15", total_areas_7, crit_rates, 1920, 40, 15.0, 30.0),
        ("R11.10_README_7strata_B1920_q40_R12", total_areas_7, crit_rates, 1920, 40, 12.0, 65.0),
        ("R11.10_ExecSum_7strata_B1800_q40_R12", total_areas_7, crit_rates, 1800, 40, 12.0, 65.0),
        ("Relax_MinQuota_7strata_B1920_q20_R15", total_areas_7, crit_rates, 1920, 20, 15.0, 30.0),
        ("Relax_MinQuota_7strata_B1920_q15_R15", total_areas_7, crit_rates, 1920, 15, 15.0, 30.0),
        ("Collapsed_5strata_B1920_q40_R15", total_areas_5, crit_rates_5, 1920, 40, 15.0, 30.0),
        ("Collapsed_5strata_B1920_q40_R12", total_areas_5, crit_rates_5, 1920, 40, 12.0, 65.0),
    ]
    feas_rows: list[dict[str, Any]] = []
    for name, a_map, r_map, bud, mq, wr, ess_t in feas_scenarios:
        res = check_stratified_allocation_feasibility(
            a_map, r_map, total_points_budget=bud, min_quota=mq, max_weight_ratio=wr, min_expected_ess=ess_t
        )
        feas_rows.append({
            "scenario": name,
            "n_strata": res["n_strata"],
            "area_ratio_max_over_min": res["area_ratio_max_over_min"],
            "budget_pts": res["total_points_budget"],
            "min_quota": res["min_quota"],
            "target_max_w_ratio": res["target_max_weight_ratio"],
            "target_min_ess": res["target_min_ess"],
            "min_achievable_w_ratio": res["min_achievable_weight_ratio_continuous"],
            "feasible_any_allocation": res["feasible_any_allocation"],
            "min_budget_for_target_ratio": res["min_budget_required_for_target_ratio"],
            "neyman_w_ratio_all_strata": res["neyman_weight_ratio_all_strata"],
            "neyman_expected_ess": res["neyman_expected_ess"],
            "feasible_neyman_all_constraints": res["feasible_neyman_all_constraints"],
        })
    _write_csv(out_dir / "allocation-feasibility-audit.csv", feas_rows)

    # 4. Provenance-Separated Power Simulation + Sensitivity Sweep for Hypothetical Dense GT
    # Explicit tagging: empirical_val160 vs mixed_empirical_assumed vs assumed_hypothetical!
    power_specs = [
        {
            "name": "Marking_NI(-3pp)_R11.8_FixedQuota",
            "parameter_provenance": "empirical_val160",
            "sd_source": "empirical_val160_src_sd",
            "deff_source": "empirical_val160_kish_deff",
            "prevalence_source": "empirical_val160_pos_src_rate",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 22.0, "design_effect": 4.00, "prevalence": 0.21, "mode": "non_inferiority",
        },
        {
            "name": "Marking_NI(-3pp)_Pooled_PPS_Points",
            "parameter_provenance": "mixed_empirical_assumed",
            "sd_source": "assumed_reduced_from_val160",
            "deff_source": "simulated_val160_pps",
            "prevalence_source": "assumed_higher_hit_rate",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 14.0, "design_effect": 1.30, "prevalence": 0.35, "mode": "non_inferiority",
        },
        {
            "name": "Marking_NI(-3pp)_Dense_Hypothetical_Optimistic(SD=6.0,prev=0.75)",
            "parameter_provenance": "assumed_hypothetical",
            "sd_source": "assumed_hypothetical_no_dense_gt",
            "deff_source": "theoretical_full_image_1.0",
            "prevalence_source": "assumed_hypothetical_no_dense_gt",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 6.0, "design_effect": 1.00, "prevalence": 0.75, "mode": "non_inferiority",
        },
        {
            "name": "Marking_NI(-3pp)_Dense_R11.10_Baseline(SD=8.5,prev=0.75)",
            "parameter_provenance": "assumed_hypothetical",
            "sd_source": "assumed_hypothetical_no_dense_gt",
            "deff_source": "theoretical_full_image_1.0",
            "prevalence_source": "assumed_hypothetical_no_dense_gt",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 8.5, "design_effect": 1.00, "prevalence": 0.75, "mode": "non_inferiority",
        },
        {
            "name": "Marking_NI(-3pp)_Dense_Hypothetical_Conservative(SD=11.0,prev=0.65)",
            "parameter_provenance": "assumed_hypothetical",
            "sd_source": "assumed_hypothetical_no_dense_gt",
            "deff_source": "theoretical_full_image_1.0",
            "prevalence_source": "assumed_hypothetical_no_dense_gt",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 11.0, "design_effect": 1.00, "prevalence": 0.65, "mode": "non_inferiority",
        },
        {
            "name": "Marking_NI(-3pp)_Dense_Hypothetical_HighVar(SD=14.0,prev=0.55)",
            "parameter_provenance": "assumed_hypothetical",
            "sd_source": "assumed_hypothetical_no_dense_gt",
            "deff_source": "theoretical_full_image_1.0",
            "prevalence_source": "assumed_hypothetical_no_dense_gt",
            "true_delta_pp": 0.0, "threshold_pp": -3.0,
            "per_source_sd_pp": 14.0, "design_effect": 1.00, "prevalence": 0.55, "mode": "non_inferiority",
        },
        {
            "name": "AllCritical_NI(-2.0pp)_R11.8_Fixed",
            "parameter_provenance": "empirical_val160",
            "sd_source": "empirical_val160_src_sd",
            "deff_source": "empirical_val160_kish_deff",
            "prevalence_source": "empirical_val160_pos_src_rate",
            "true_delta_pp": 0.0, "threshold_pp": -2.0,
            "per_source_sd_pp": 12.0, "design_effect": 3.20, "prevalence": 0.85, "mode": "non_inferiority",
        },
        {
            "name": "AllCritical_NI(-2.5pp_Protocol)_Pooled_Neyman",
            "parameter_provenance": "mixed_empirical_assumed",
            "sd_source": "assumed_reduced_from_val160",
            "deff_source": "simulated_val160_neyman",
            "prevalence_source": "empirical_val160_pos_src_rate",
            "true_delta_pp": 0.0, "threshold_pp": -2.5,
            "per_source_sd_pp": 7.5, "design_effect": 1.25, "prevalence": 0.85, "mode": "non_inferiority",
        },
    ]
    power_rows = simulate_power_and_sample_size(
        [24, 48, 64, 96, 120, 160],
        design_specs=power_specs,
        n_mc=4000,
        seed=R11_10_SEED,
    )
    _write_csv(out_dir / "power-simulation-provenance-tagged.csv", power_rows)

    # 5. Source-Level Detection vs True Failure Rate under Pixel Sampling
    det_rows = compute_imperfect_detection_upper_bound(
        n_sources=96,
        k_detected=0,
        failure_area_fractions=[0.002, 0.005, 0.01, 0.02, 0.05, 0.10],
        samples_per_source=[15, 20, 40, None],
    )
    _write_csv(out_dir / "imperfect-detection-failure-bounds.csv", det_rows)

    # 6. Validate R11.10 Human Review Queue Export Behavior (regression check against Codex bugs!)
    expected_keys = {(r["sample_id"], int(r["point_index"])) for r in human_q}
    expected_rids = {r["human_review_id"] for r in human_q}
    # Simulate what old R11.10 gallery exported (blank rows marked HUMAN_GROUND_TRUTH + CSV "false")
    old_buggy_export = [
        {
            "human_review_id": r["human_review_id"],
            "sample_id": r["sample_id"],
            "point_index": r["point_index"],
            "human_label": "",
            "human_uncertain": "false",
            "annotation_provenance": "HUMAN_GROUND_TRUTH",
        }
        for r in human_q
    ]
    fixed_export = [
        {
            "human_review_id": r["human_review_id"],
            "sample_id": r["sample_id"],
            "point_index": r["point_index"],
            "human_label": "",
            "human_uncertain": "false",
            "annotation_provenance": "PENDING_HUMAN_GROUND_TRUTH",
        }
        for r in human_q
    ]
    valid_labels = set(CRITICAL_GEO_LABELS) | {
        "ASPHALT", "CONCRETE_OR_CURB", "GRAVEL", "COBBLESTONE", "SUNLIGHT", "TREE_SHADOW",
        "SKY_OR_CLOUD", "BUILDING_EDGE_OR_WALL", "VEGETATION_OR_TERRAIN",
        "INDOOR_OR_COVERED_SURFACE", "AMBIGUOUS",
    }
    old_check = validate_human_annotation_export(old_buggy_export, valid_labels, expected_keys=expected_keys, expected_review_ids=expected_rids)
    fixed_check = validate_human_annotation_export(fixed_export, valid_labels, expected_keys=expected_keys, expected_review_ids=expected_rids)

    # 7. Cross-Document Inconsistency Audit Table (R11.10 historical files left UNMODIFIED!)
    discrepancies = [
        {
            "id": "ERR-01",
            "category": "Code Bug (Validator)",
            "r11_10_location": "src/geocera/experimental/round11_10.py:456",
            "r11_10_issue": "bool('false') returned True when reading CSV string 'false' for human_uncertain.",
            "r11_10_1_resolution": "Replaced with parse_strict_bool(); regression tested on JSON bools & CSV strings.",
        },
        {
            "id": "ERR-02",
            "category": "Code Bug (Gallery Export)",
            "r11_10_location": "scripts/refinement_round11_10.py:1059 & R11.10 gallery HTML",
            "r11_10_issue": "buildExportRows() stamped annotation_provenance='HUMAN_GROUND_TRUTH' even on blank unlabeled rows.",
            "r11_10_1_resolution": "Fixed buildExportRows() to emit 'PENDING_HUMAN_GROUND_TRUTH' when human_label==''; validator now rejects unlabeled HUMAN_GROUND_TRUTH rows.",
        },
        {
            "id": "ERR-03",
            "category": "Code Bug (Validator Completeness)",
            "r11_10_location": "src/geocera/experimental/round11_10.py:447",
            "r11_10_issue": "validate_human_annotation_export() did not check key/ID uniqueness or completeness against queue.",
            "r11_10_1_resolution": "Added duplicate (sample_id, point_index) & human_review_id detection plus expected_keys/expected_review_ids completeness checks.",
        },
        {
            "id": "ERR-04",
            "category": "Simulation Bug (Budget Mismatch)",
            "r11_10_location": "src/geocera/experimental/round11_10.py:312-370",
            "r11_10_issue": "simulate_allocation_ess_comparison() omitted R11.8's empty-stratum quota redistribution, simulating only ~2,006 points instead of 2,400.",
            "r11_10_1_resolution": "Implemented reallocate_r118_image_quotas() matching round11_8.py:524-549 bit-exact (2,400/2,400 pts, 0 diff across all 7 strata vs blinded-audit-points.csv).",
        },
        {
            "id": "ERR-05",
            "category": "Methodology (Empirical vs Assumed)",
            "r11_10_location": "sample-size-power-analysis.md & power-sample-size-simulation.csv",
            "r11_10_issue": "Dense_Mask power (84.7% at N=96) used assumed hypothetical SD=8.5, prev=0.75 without distinguishing from Val-160 empirical params.",
            "r11_10_1_resolution": "Added explicit parameter_provenance column and sensitivity sweep (SD=6..14 pp, prev=0.55..0.75); N=96 power ranges from 33.7% to 98.4% depending on unmeasured dense variance.",
        },
        {
            "id": "ERR-06",
            "category": "Mathematical Infeasibility",
            "r11_10_location": "proposed-validation-protocol.md:41-42 & README.md:74",
            "r11_10_issue": "Simultaneously required 7 strata, budget=1,920, min_quota>=40, max(w)/min(w)<=15x (or <=12x in README) — mathematically impossible since A7/A2=938.8x forces min ratio >= 22.35x!",
            "r11_10_1_resolution": "Added exact water-filling feasibility solver check_stratified_allocation_feasibility(); requires either >=2,732 pts, lower min_quota (<=20), or collapsing rare strata into 5 strata.",
        },
        {
            "id": "ERR-07",
            "category": "Statistical Interpretation",
            "r11_10_location": "proposed-validation-protocol.md:59 & sample-size-power-analysis.md:35",
            "r11_10_issue": "Treated 0/96 detected K->R points (CP95 upper=3.07%) as bounding true source failure rate without accounting for imperfect per-image pixel detection sensitivity p_det < 1.",
            "r11_10_1_resolution": "Added compute_imperfect_detection_upper_bound(): at m=20 pts/image and f=1% failure area, p_det=18.21%, so 0/96 only bounds true failure rate <= 16.86% (vs 3.07% under full-image inspection).",
        },
        {
            "id": "ERR-08",
            "category": "Cross-Document Inconsistency (N_dense)",
            "r11_10_location": "pool-availability-summary.json (48) vs README (48-64) vs protocol (64/96) vs exec-summary (48-96)",
            "r11_10_issue": "Four R11.10 files cited conflicting dense subpanel sizes while quoting 84.7% power (which assumed N_dense=96).",
            "r11_10_1_resolution": "Documented discrepancy explicitly; per confirmed Section 0 direction, N=96 and dense annotation are DEFERRED and NOT locked.",
        },
        {
            "id": "ERR-09",
            "category": "Cross-Document Inconsistency (Budget / Weight / ESS / Margin)",
            "r11_10_location": "protocol (1,920 pts, <=15x, ESS>=30, NI=-2.5pp) vs README/exec-summary (~1,800-1,920 pts, <=12x, ESS>=65) vs power CSV (NI=-2.0pp)",
            "r11_10_issue": "Four numerical targets drifted across R11.10 markdown and CSV artifacts.",
            "r11_10_1_resolution": "Reconciled in standalone errata-reconciliation.md without altering immutable R11.10 files; no new protocol is locked in R11.10.1.",
        },
    ]
    _write_csv(out_dir / "errata-discrepancy-table.csv", discrepancies)

    if not args.skip_figures:
        _make_figures(out_dir / "figures", alloc_rows, feas_rows, power_rows, det_rows)

    summary = {
        "r11_10_historical_files_modified": 0,
        "new_protocol_locked": False,
        "r118_redistribution_total_pts_exact": int(sum(sim_counts_by_stratum.values())),
        "r118_real_setA_total_pts": int(sum(actual_counts_by_stratum.values())),
        "r118_redistribution_max_abs_stratum_diff": max(abs(r["diff_exact_vs_real"]) for r in stratum_parity_rows),
        "r118_legacy_no_redistribution_pts": next(r["actual_simulated_pts"] for r in alloc_rows if r["target_group"] == "all_critical" and r["allocation_design"] == "r11_8_legacy_no_redistribution"),
        "validator_rejects_old_buggy_export": not old_check["valid"],
        "validator_old_error_count": len(old_check["errors"]),
        "validator_accepts_fixed_export": fixed_check["valid"],
        "validator_fixed_n_uncertain_on_csv_false": fixed_check["n_uncertain"],
        "protocol_7strata_B1920_q40_R15_feasible": next(r["feasible_any_allocation"] for r in feas_rows if r["scenario"] == "R11.10_Protocol_7strata_B1920_q40_R15"),
        "protocol_7strata_B1920_q40_min_achievable_ratio": next(r["min_achievable_w_ratio"] for r in feas_rows if r["scenario"] == "R11.10_Protocol_7strata_B1920_q40_R15"),
        "pool_untouched_total": pool_json["remaining_untouched_total_incl_reserve"],
    }
    (out_dir / "round11-10-1-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[r11.10.1 local] DONE", json.dumps(summary, indent=2), flush=True)
    return summary


def _make_figures(
    fig_dir: Path,
    alloc_rows: list[dict[str, Any]],
    feas_rows: list[dict[str, Any]],
    power_rows: list[dict[str, Any]],
    det_rows: list[dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Corrected R11.8 Allocation (2,400 exact vs legacy 2,006) & Feasibility Ratio Gap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))
    tgrps = ["marking", "thin", "all_critical"]
    designs = [
        ("r11_8_legacy_no_redistribution", "R11.10 Buggy (~2,006 pts)", "#94a3b8"),
        ("r11_8_fixed_per_image", "R11.8 Exact (2,400 pts)", "#ef4444"),
        ("pooled_pps", "Pooled PPS (2,400 pts)", "#2563eb"),
        ("pooled_neyman", "Pooled Neyman (2,400 pts)", "#10b981"),
    ]
    x = np.arange(len(tgrps))
    w = 0.20
    for idx_d, (dk, lbl, col) in enumerate(designs):
        vals = [float(next(r for r in alloc_rows if r["target_group"] == g and r["allocation_design"] == dk)["expected_ess"]) for g in tgrps]
        ax1.bar(x + (idx_d - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
        for i, v in enumerate(vals):
            ax1.text(i + (idx_d - 1.5) * w, v + 2.5, f"{v:.1f}", ha="center", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Marking", "Thin", "All Critical"])
    ax1.set_ylabel("Expected Effective Sample Size (ESS)")
    ax1.set_title("Exact 2,400-Point Quota Redistribution vs Legacy Bug", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8)

    sc_lbls = [
        "7-str B=1920\nq≥40 (Prot.)",
        "7-str B=1920\nq≥20",
        "7-str B=1920\nq≥15",
        "5-str B=1920\nq≥40",
    ]
    sc_keys = [
        "R11.10_Protocol_7strata_B1920_q40_R15",
        "Relax_MinQuota_7strata_B1920_q20_R15",
        "Relax_MinQuota_7strata_B1920_q15_R15",
        "Collapsed_5strata_B1920_q40_R15",
    ]
    min_r = [float(next(r for r in feas_rows if r["scenario"] == k)["min_achievable_w_ratio"]) for k in sc_keys]
    ney_r = [float(next(r for r in feas_rows if r["scenario"] == k)["neyman_w_ratio_all_strata"]) for k in sc_keys]
    x2 = np.arange(len(sc_lbls))
    ax2.bar(x2 - 0.18, min_r, width=0.34, color="#2563eb", label="Math. Lower Bound min(max w / min w)")
    ax2.bar(x2 + 0.18, ney_r, width=0.34, color="#f59e0b", label="Neyman All-Strata Weight Ratio")
    ax2.axhline(15.0, color="#dc2626", ls="--", lw=1.4, label="Protocol Cap (15×)")
    ax2.axhline(12.0, color="#7f1d1d", ls=":", lw=1.3, label="README Cap (12×)")
    for i, (v1, v2) in enumerate(zip(min_r, ney_r)):
        ax2.text(i - 0.18, v1 + 0.8, f"{v1:.1f}×", ha="center", fontsize=7.6)
        ax2.text(i + 0.18, v2 + 0.8, f"{v2:.1f}×", ha="center", fontsize=7.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sc_lbls, fontsize=8.2)
    ax2.set_ylabel("max(w) / min(w) Across All Strata")
    ax2.set_title("Feasibility Audit: Why 7-Strata q≥40 Violates ≤15× Cap", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6)
    fig.suptitle("Round 11.10.1 Errata — Exact Redistribution Parity & Allocation Feasibility Audit", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_errata_allocation_and_feasibility.png", dpi=160)
    plt.close(fig)

    # Fig 2: Hypothetical Dense Power Sensitivity vs Imperfect Pixel-Sampling Failure Bound
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    ns = sorted({int(r["n_sources"]) for r in power_rows})
    p_curves = [
        ("Marking_NI(-3pp)_Dense_Hypothetical_Optimistic(SD=6.0,prev=0.75)", "Assumed Dense (SD=6.0, prev=0.75)", "#10b981", "-"),
        ("Marking_NI(-3pp)_Dense_R11.10_Baseline(SD=8.5,prev=0.75)", "Assumed Dense R11.10 (SD=8.5, prev=0.75)", "#2563eb", "-"),
        ("Marking_NI(-3pp)_Dense_Hypothetical_Conservative(SD=11.0,prev=0.65)", "Assumed Dense (SD=11.0, prev=0.65)", "#f59e0b", "--"),
        ("Marking_NI(-3pp)_Dense_Hypothetical_HighVar(SD=14.0,prev=0.55)", "Assumed Dense (SD=14.0, prev=0.55)", "#dc2626", "--"),
        ("Marking_NI(-3pp)_R11.8_FixedQuota", "Empirical Val-160 R11.8 Fixed", "#475569", ":"),
    ]
    for ck, lbl, col, ls in p_curves:
        sub = {int(r["n_sources"]): float(r["power_ci95_pass"]) * 100.0 for r in power_rows if r["endpoint_design"] == ck}
        ax1.plot(ns, [sub[n] for n in ns], marker="o", lw=2.0, color=col, ls=ls, label=lbl)
    ax1.axhline(80.0, color="#0f172a", ls=":", lw=1.1)
    ax1.axvline(96, color="#64748b", ls=":", lw=1.1)
    ax1.set_xlabel("Sample Size N (Sources)")
    ax1.set_ylabel("Simulated Power (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Sensitivity of ASSUMED Dense-GT Power (NOT Empirical!)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.3)

    fracs = sorted({float(r["failure_area_fraction_pct"]) for r in det_rows})
    for mode, lbl, col, ls in (
        ("point_sample_m=15", "Point Audit (m=15 pts/img)", "#dc2626", "-"),
        ("point_sample_m=20", "Point Audit (m=20 pts/img)", "#f59e0b", "-"),
        ("point_sample_m=40", "Point Audit (m=40 pts/img)", "#2563eb", "--"),
        ("dense_full_image", "Full-Image Inspection (p_det=1.0)", "#10b981", ":"),
    ):
        ys = [float(next(r for r in det_rows if r["audit_mode"] == mode and float(r["failure_area_fraction_pct"]) == f)["implied_true_rate_upper_pct"]) for f in fracs]
        ax2.plot(fracs, ys, marker="s", lw=2.0, color=col, ls=ls, label=lbl)
    ax2.set_xscale("log")
    ax2.set_xlabel("Failure Area Fraction Within Audited Domain (%, log scale)")
    ax2.set_ylabel("Implied 95% Upper Bound on True Failure Rate (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("0/96 Detected Failures: Point Sampling vs Full-Image Bound", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6)
    fig.suptitle("Round 11.10.1 Errata — Provenance-Tagged Power Sensitivity & Imperfect-Detection Bounds", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_errata_power_and_detection_bounds.png", dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("local", "figures-only", "hg7-uit"), default="local")
    p.add_argument("--r11-8-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8")
    p.add_argument("--r11-9-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-9")
    p.add_argument("--r11-10-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-10")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-10-1")
    p.add_argument("--skip-figures", action="store_true")
    # UIT HG7 args
    p.add_argument("--r42-config", type=Path, default=REPO_ROOT / "configs" / "r42.json")
    p.add_argument("--r11-4-config", type=Path, default=REPO_ROOT / "configs" / "round11_4_experimental.json")
    p.add_argument("--stage0", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/stage0-ui-masked"))
    p.add_argument("--dataset", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/data/Geo"))
    p.add_argument("--shared-manifest", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"))
    p.add_argument("--shared-sha256", type=str, default="6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233")
    p.add_argument("--model-lock", type=Path, default=Path("/datastore/binhvp/BuiTrongTan/GeoCERA/locks/model-weights.lock.json"))
    p.add_argument("--dev-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
    p.add_argument("--val-sample", type=Path, default=REPO_ROOT / "reports" / "phase5-refinement-round11-8" / "locked-160-sources.jsonl")
    p.add_argument("--val-viz-dir", type=Path, default=None)
    args = p.parse_args()

    if args.mode == "hg7-uit":
        run_hg7_uit(args)
    elif args.mode == "figures-only":
        _make_figures(
            args.out_dir / "figures",
            _read_csv(args.out_dir / "corrected-allocation-comparison.csv"),
            _read_csv(args.out_dir / "allocation-feasibility-audit.csv"),
            _read_csv(args.out_dir / "power-simulation-provenance-tagged.csv"),
            _read_csv(args.out_dir / "imperfect-detection-failure-bounds.csv"),
        )
        print("[r11.10.1] Figures generated successfully!", flush=True)
    else:
        run_local(args)


if __name__ == "__main__":
    main()
