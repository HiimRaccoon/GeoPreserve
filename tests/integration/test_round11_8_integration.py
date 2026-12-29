"""Integration tests for Round 11.8 locked 160-source manifest, independence, and frozen invariants."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from geocera.generation.policy import INPAINT, KEEP, LIGHT as CAP_LIGHT
from geocera.experimental.round11_3_1 import apply_post_xai_guard
from geocera.experimental.round11_7 import verify_r11_7_safety_invariants
from geocera.experimental.round11_8 import load_round11_8_config, verify_frozen_checksums

REPO_ROOT = Path(__file__).resolve().parents[2]
R11_8_DIR = REPO_ROOT / "reports" / "phase5-refinement-round11-8"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_locked_160_manifest_independence_and_stratification() -> None:
    dev40 = _load_jsonl(REPO_ROOT / "reports" / "phase5-qualitative-b3" / "sample.jsonl")
    val160 = _load_jsonl(R11_8_DIR / "locked-160-sources.jsonl")
    res24 = _load_jsonl(R11_8_DIR / "reserve-24-sources.jsonl")

    dev_ids = {str(r["source_id"]) for r in dev40}
    val_ids = {str(r["source_id"]) for r in val160}
    res_ids = {str(r["source_id"]) for r in res24}

    assert len(val160) == 160
    assert len(val_ids) == 160  # all unique
    assert len(res24) == 24
    assert len(res_ids) == 24

    # ZERO overlap across dev-40, val-160, and reserve-24!
    assert len(val_ids & dev_ids) == 0
    assert len(res_ids & dev_ids) == 0
    assert len(val_ids & res_ids) == 0

    # 100% strictly train split, zero val/test leakage!
    assert all(r["split"] == "train" for r in val160)
    assert all(r["file_sha256"] and r["decoded_rgb_sha256"] for r in res24)

    # Exact condition quotas 40/40/40/40
    cond_cnt = Counter(r["condition"] for r in val160)
    assert cond_cnt == {"A": 40, "B": 40, "C": 40, "D": 40}

    # Exact country coverage & cap <= 3/country (<= 1.875%)
    c_cnt = Counter(r["country"] for r in val160)
    assert len(c_cnt) == 63
    assert max(c_cnt.values()) <= 3

    # Exact duplicate & near-duplicate independence audit (160/160 PASS!)
    with (R11_8_DIR / "source-independence-audit.csv").open("r", encoding="utf-8", newline="") as f:
        ind_rows = list(csv.DictReader(f))
    assert len(ind_rows) == 160
    assert all(r["split"] == "train" for r in ind_rows)
    assert all(r["not_in_dev40"] == "True" for r in ind_rows)
    assert all(r["not_exact_file_dup_dev40"] == "True" for r in ind_rows)
    assert all(r["not_exact_rgb_dup_dev40"] == "True" for r in ind_rows)
    assert all(r["independence_pass"] == "True" for r in ind_rows)
    # Zero intra-val160 duplicate hashes!
    assert len({r["file_sha256"] for r in val160}) == 160
    assert len({r["decoded_rgb_sha256"] for r in val160}) == 160


def test_preregistration_artifacts_present_and_unmodified() -> None:
    pre = R11_8_DIR / "preregistration"
    required = [
        "protocol.md", "hypotheses.json", "frozen-config.json", "frozen-config-checksums.json",
        "sampling-plan.json", "evaluation-plan.json", "statistical-analysis-plan.json",
        "acceptance-criteria.json", "exclusion-policy.json",
    ]
    for fn in required:
        assert (pre / fn).is_file(), f"Missing pre-registration artifact: {fn}"

    chk = verify_frozen_checksums(pre / "frozen-config-checksums.json", REPO_ROOT)
    assert chk["all_verified"]


def test_post_xai_guard_and_safety_invariants_end_to_end() -> None:
    h, w = 32, 48
    u0 = np.zeros((h, w), dtype=bool); u0[:4, :] = True
    u_nav = np.zeros((h, w), dtype=bool); u_nav[20:24, 20:24] = True
    thin = np.zeros((h, w), dtype=bool); thin[6:8, 10:35] = True
    p_other = np.zeros((h, w), dtype=bool); p_other[10:15, 5:10] = True
    prov = {"P_other_T1": p_other, "P_immutable": p_other | u0}

    caps_i0 = np.full((h, w), CAP_LIGHT, dtype=np.uint8)
    caps_i0[u0 | p_other] = KEEP
    caps_i6_base = caps_i0.copy()
    caps_i6 = apply_post_xai_guard(caps_i6_base, u_nav | thin)

    inv = verify_r11_7_safety_invariants(caps_i0, caps_i6, prov, u0, u0 | u_nav)
    assert inv["all_immutable_pass"]
    assert inv["u0_loss_px"] == 0
    assert inv["other_t1_loss_px"] == 0
    assert inv["immutable_release_px"] == 0
    # Monotonic locking: post-XAI guard never unlocks a KEEP pixel!
    assert int(((caps_i6_base == KEEP) & (caps_i6 != KEEP)).sum()) == 0
