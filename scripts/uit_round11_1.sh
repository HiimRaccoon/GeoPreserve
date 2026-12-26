#!/usr/bin/env bash
set -euo pipefail

# CPU-only UIT entrypoint for experimental Phase 5 Round 11.1:
# Stage 1 Segmentation Coverage, Failure Attribution & Recoverability Audit.
# Strictly read-only on /datastore caches; 0.0000 GPU-hours; never touches Phase 6.

STAGE=${1:?Specify test|extract|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
BASE=${R11_1_BASE:-"/tmp/geocera-r11-1-audit"}
CODE=${R11_1_CODE_DIR:-"$BASE/code"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"

run_test() {
  "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_1_experimental.py tests/unit tests/integration
}

run_extract() {
  rm -rf "$OUT"
  mkdir -p "$OUT"
  "$PY" scripts/refinement_round11_1.py extract \
    --config configs/base.json \
    --r11-1-config configs/round11_1_experimental.json \
    --r11-0-config configs/round11_0_experimental.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --r11-0-e1-csv reports/phase5-refinement-round11-0/e1-per-slot.csv \
    --r11-0-e4-surfaces-csv reports/phase5-refinement-round11-0/e4-surfaces.csv \
    --out "$OUT"
  tar -czf "$BASE/r11_1_export.tar.gz" -C "$OUT" .
  sha256sum "$BASE/r11_1_export.tar.gz"
  ls -lh "$BASE/r11_1_export.tar.gz"
}

case "$STAGE" in
  test) run_test ;;
  extract) run_extract ;;
  all)
    run_test
    run_extract
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
