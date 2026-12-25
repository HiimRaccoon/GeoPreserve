#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 9.1:
# Final Light Rain Refinement — Bounded Reflection, Mask Robustness & Rain Visibility
# (B01-B10 x 25 variants x 3 seeds = 750 table outputs + 72 cyclic C2 shifts).
# Strictly isolated in /tmp/geocera-r91-659443856; reads cached R4.2 lossless PNGs and
# cached Round 9 GPU metrics read-only; uses 0 bytes on /home and /datastore.
# ZERO new SD1.5 / ControlNet / segmentation / depth inferences.

STAGE=${1:?Specify test|protocol|smoke|run|export}
SLOTS=${2:-}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
CODE=/tmp/geocera-r91-659443856/code
OUT=/tmp/geocera-r91-659443856/run
EXP_OUT=/tmp/geocera-r91-659443856/export

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"
TORCH_INDEX="$PROJECT/locks/node-torch-index.json"
R42_B_DIR="/tmp/geocera-r42-484608-fcQVwB/B"
R9_RUN_DIR="/tmp/geocera-r9-659443856/run"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"
case "$STAGE" in
  test)
    "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round9_1_experimental.py tests/unit/test_round9_experimental.py tests/unit/test_round8_1_experimental.py
    "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/integration
    ;;
  protocol)
    "$PY" scripts/refinement_round9_1.py protocol \
      --r91-config configs/round9_1_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --shared-sha256 "$SHARED_SHA" \
      --out "$OUT"
    ;;
  smoke)
    "$PY" scripts/refinement_round9_1.py smoke \
      --r91-config configs/round9_1_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --r42-b-dir "$R42_B_DIR" \
      --out "$OUT"
    ;;
  run)
    "$PY" scripts/refinement_round9_1.py run \
      --r91-config configs/round9_1_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --metric-model-index "$METRIC_INDEX" \
      --torch-index "$TORCH_INDEX" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --r42-b-dir "$R42_B_DIR" \
      --r9-run-dir "$R9_RUN_DIR" \
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  export)
    "$PY" scripts/refinement_round9_1_gallery.py export \
      --r91-config configs/round9_1_experimental.json \
      --run-root "$OUT" \
      --out "$EXP_OUT"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
