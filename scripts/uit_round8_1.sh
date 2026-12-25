#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 8.1:
# Overcast Prompt x CFG Sensitivity & Seed Robustness (10 locked B3 A01-A10 slots x 9 variants x 3 seeds = 270 outputs).
# Strictly isolated in /tmp/geocera-r8-1-659443856; reads R4.2 cache read-only; uses 0 bytes on /datastore.
# Never modifies core, Phase 6, or historical Round 1-8 artifacts.

STAGE=${1:?Specify test|tokens|protocol|smoke|run|export}
SLOTS=${2:-}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
CODE=/tmp/geocera-r8-1-659443856/code
OUT=/tmp/geocera-r8-1-659443856/run
EXP_OUT=/tmp/geocera-r8-1-659443856/export

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"
TORCH_INDEX="$PROJECT/locks/node-torch-index.json"
R42_PROP_DIRS="/tmp/geocera-r42-484464-38g4Pw/r42-proposals:/tmp/geocera-r42-484607-yz6DSM/proposals:/tmp/geocera-b3-refine-r4-659443856/diff_proposals"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"
case "$STAGE" in
  test)
    "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round8_1_experimental.py tests/unit/test_round8_experimental.py tests/unit/test_round7_experimental.py
    "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/integration
    ;;
  tokens)
    "$PY" scripts/refinement_round8_1.py tokens \
      --r81-config configs/round8_1_experimental.json \
      --r42-config configs/r42.json \
      --model-index "$MODEL_INDEX" \
      --out "$OUT"
    ;;
  protocol)
    "$PY" scripts/refinement_round8_1.py protocol \
      --r81-config configs/round8_1_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --model-lock "$MODEL_LOCK" \
      --shared-sha256 "$SHARED_SHA" \
      --out "$OUT"
    ;;
  smoke)
    "$PY" scripts/refinement_round8_1.py smoke \
      --r81-config configs/round8_1_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --out "$OUT"
    ;;
  run)
    "$PY" scripts/refinement_round8_1.py run \
      --r81-config configs/round8_1_experimental.json \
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
      --r42-proposal-dirs "$R42_PROP_DIRS" \
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  export)
    "$PY" scripts/refinement_round8_1_gallery.py export \
      --r81-config configs/round8_1_experimental.json \
      --run-root "$OUT" \
      --out "$EXP_OUT"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
