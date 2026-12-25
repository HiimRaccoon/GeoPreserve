#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 9:
# Geographic Evidence-Guided Wet Surface & Rain Streak Rendering (B01-B10 x 20 variants x 3 seeds = 600 logical outputs).
# Strictly isolated in /tmp/geocera-r9-659443856; reads cached R4.2 lossless PNGs read-only; uses 0 bytes on /datastore.
# ZERO new SD1.5 / ControlNet / segmentation / depth inferences. Never modifies core, Phase 6, or historical artifacts.

STAGE=${1:?Specify test|protocol|smoke|run|export}
SLOTS=${2:-}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
CODE=/tmp/geocera-r9-659443856/code
OUT=/tmp/geocera-r9-659443856/run
EXP_OUT=/tmp/geocera-r9-659443856/export

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"
TORCH_INDEX="$PROJECT/locks/node-torch-index.json"
R42_B_DIR="/tmp/geocera-r42-484608-fcQVwB/B"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"
case "$STAGE" in
  test)
    "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round9_experimental.py tests/unit/test_round8_1_experimental.py
    "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/integration
    ;;
  protocol)
    "$PY" scripts/refinement_round9.py protocol \
      --r9-config configs/round9_experimental.json \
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
    "$PY" scripts/refinement_round9.py smoke \
      --r9-config configs/round9_experimental.json \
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
    "$PY" scripts/refinement_round9.py run \
      --r9-config configs/round9_experimental.json \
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
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  export)
    "$PY" scripts/refinement_round9_gallery.py export \
      --r9-config configs/round9_experimental.json \
      --run-root "$OUT" \
      --out "$EXP_OUT"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
