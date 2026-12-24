#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 8:
# CFG Sensitivity & Spatial ControlNet Conditioning (10 locked B3 C01-C10 slots x 10 variants x 3 seeds = 300 outputs).
# Strictly isolated in /tmp/geocera-r8-659443856; reads Round 7 cache read-only; uses 0 bytes on /datastore.
# Never modifies core, Phase 6, or historical Round 1-7 artifacts.

STAGE=${1:?Specify test|protocol|smoke|run|export}
SLOTS=${2:-}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
CODE=/tmp/geocera-r8-659443856/code
OUT=/tmp/geocera-r8-659443856/run
EXP_OUT=/tmp/geocera-r8-659443856/export

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"
TORCH_INDEX="$PROJECT/locks/node-torch-index.json"
R7_PROP_DIRS="/tmp/geocera-r7-659443856/run/proposals"
R7_SLOTS_ROOT="/tmp/geocera-r7-659443856/run/slots"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"
case "$STAGE" in
  test)
    "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round8_experimental.py tests/unit/test_round7_experimental.py
    "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/integration
    ;;
  protocol)
    "$PY" scripts/refinement_round8.py protocol \
      --r8-config configs/round8_experimental.json \
      --r7-config configs/round7_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --r7-seed-manifest reports/phase5-refinement-round7/seed-manifest.json \
      --r7-results-json reports/phase5-refinement-round7/all-slot-results.json \
      --model-lock "$MODEL_LOCK" \
      --shared-sha256 "$SHARED_SHA" \
      --out "$OUT"
    ;;
  smoke)
    "$PY" scripts/refinement_round8.py smoke \
      --r8-config configs/round8_experimental.json \
      --r7-config configs/round7_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --r7-seed-manifest reports/phase5-refinement-round7/seed-manifest.json \
      --r7-results-json reports/phase5-refinement-round7/all-slot-results.json \
      --out "$OUT"
    ;;
  run)
    "$PY" scripts/refinement_round8.py run \
      --r8-config configs/round8_experimental.json \
      --r7-config configs/round7_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --model-index "$MODEL_INDEX" \
      --metric-model-index "$METRIC_INDEX" \
      --torch-index "$TORCH_INDEX" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --r7-seed-manifest reports/phase5-refinement-round7/seed-manifest.json \
      --r7-results-json reports/phase5-refinement-round7/all-slot-results.json \
      --r7-proposal-dirs "$R7_PROP_DIRS" \
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  export)
    "$PY" scripts/refinement_round8_gallery.py export \
      --r8-config configs/round8_experimental.json \
      --run-root "$OUT" \
      --r7-slots-root "$R7_SLOTS_ROOT" \
      --out "$EXP_OUT"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
