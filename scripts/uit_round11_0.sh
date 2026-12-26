#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 11.0:
# Soft Keep Feasibility & Counterfactual Photometric Evidence Audit.
# Strictly isolated in /tmp/geocera-r11-0-659443856; read-only on all historical caches.
# ZERO new SD1.5 / ControlNet / SAM2 / GroundingDINO / DiffusionRenderer / SOLO inferences.

STAGE=${1:?Specify test|smoke|run|shard|merge|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
BASE=/tmp/geocera-r11-0-659443856
CODE=${R11_CODE_DIR:-"$BASE/code"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"

R42_A=/tmp/geocera-r42-484607-yz6DSM/A
R42_B=/tmp/geocera-r42-484608-fcQVwB/B
R42_C=/tmp/geocera-r42-484665-uaPwfG/C
R42_D=/tmp/geocera-r42-484475-zdiYAi/D

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$CODE"

run_test() {
  "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_0_experimental.py tests/unit tests/integration
}

run_audit() {
  local target_out=$1
  shift
  rm -rf "$target_out"
  mkdir -p "$target_out"
  "$PY" scripts/refinement_round11_0.py \
    --config configs/base.json \
    --r11-config configs/round11_0_experimental.json \
    --r7-config configs/round7_experimental.json \
    --r81-config configs/round8_1_experimental.json \
    --r91-config configs/round9_1_experimental.json \
    --r101-config configs/round10_1_experimental.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" --metric-index "$METRIC_INDEX" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --r42-parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
    --r42-a-dir "$R42_A" --r42-b-dir "$R42_B" --r42-c-dir "$R42_C" --r42-d-dir "$R42_D" \
    --out "$target_out" "$@"
}

pack_export() {
  tar -czf "$BASE/r11_0_export.tar.gz" -C "$OUT" .
  sha256sum "$BASE/r11_0_export.tar.gz"
  ls -lh "$BASE/r11_0_export.tar.gz"
}

case "$STAGE" in
  test) run_test ;;
  smoke)
    run_audit "$OUT" --smoke
    pack_export
    ;;
  run)
    run_audit "$OUT"
    pack_export
    ;;
  shard)
    SHARD_IDX=${2:?Specify shard index (0-based)}
    SHARD_TOT=${3:?Specify total shards}
    run_audit "$BASE/shards/shard_${SHARD_IDX}" --shard-index "$SHARD_IDX" --shard-total "$SHARD_TOT"
    ;;
  merge)
    SHARD_TOT=${2:?Specify total shards}
    SHARD_DIRS=()
    for ((i = 0; i < SHARD_TOT; i++)); do
      SHARD_DIRS+=("$BASE/shards/shard_${i}")
    done
    rm -rf "$OUT"
    mkdir -p "$OUT"
    "$PY" scripts/refinement_round11_0.py \
      --r11-config configs/round11_0_experimental.json \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --out "$OUT" \
      --merge-shards "${SHARD_DIRS[@]}"
    pack_export
    ;;
  all)
    run_test
    run_audit "$OUT"
    pack_export
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
