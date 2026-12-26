#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 10.2:
# StreetCLIP Preprocessing Audit & Spatial Coverage Validation.
# Strictly isolated in /tmp/geocera-r10-2-659443856; read-only on all historical caches.
# ZERO new SD1.5 / ControlNet / SOLO / Segmentation / Depth / DINOv3 / LPIPS inferences.

STAGE=${1:?Specify test|run|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
BASE=/tmp/geocera-r10-2-659443856
CODE="$BASE/code"
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"

R101_RUN=/tmp/geocera-r10-1-659443856/run
R7_RUN=/tmp/geocera-r7-659443856/run
R8_RUN=/tmp/geocera-r8-659443856/run
R81_RUN=/tmp/geocera-r8-1-659443856/run
R91_RUN=/tmp/geocera-r91-659443856/run
R42_DIR=/tmp/geocera-r42-484475-zdiYAi

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$CODE"

run_test() {
  "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round10_2_experimental.py tests/unit tests/integration
}

run_audit() {
  rm -rf "$OUT"
  mkdir -p "$OUT"
  "$PY" scripts/refinement_round10_2.py \
    --config configs/base.json \
    --r101-config configs/round10_1_experimental.json \
    --r102-config configs/round10_2_experimental.json \
    --r7-config configs/round7_experimental.json \
    --r81-config configs/round8_1_experimental.json \
    --r91-config configs/round9_1_experimental.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --r101-run-dir "$R101_RUN" \
    --r101-report-dir reports/phase5-refinement-round10-1 \
    --r7-run-dir "$R7_RUN" \
    --r7-report-csv reports/phase5-refinement-round7/per-slot-per-seed.csv \
    --r8-run-dir "$R8_RUN" \
    --r8-report-csv reports/phase5-refinement-round8/per-slot-per-seed.csv \
    --r81-run-dir "$R81_RUN" \
    --r81-report-csv reports/phase5-refinement-round8-1/per-slot-per-seed.csv \
    --r91-run-dir "$R91_RUN" \
    --r91-report-csv reports/phase5-refinement-round9-1/per-slot-per-seed.csv \
    --r42-dir "$R42_DIR" \
    --out "$OUT"

  tar -czf "$BASE/r10_2_export.tar.gz" -C "$OUT" .
  sha256sum "$BASE/r10_2_export.tar.gz"
  ls -lh "$BASE/r10_2_export.tar.gz"
}

case "$STAGE" in
  test) run_test ;;
  run) run_audit ;;
  all)
    run_test
    run_audit
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
