#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 10.0:
# SOLO Light Source Detection & Geographic Permission Feasibility Study (D01-D10).
# Strictly isolated in /tmp/geocera-r10-659443856; reads cached Stage 0-2, depth,
# and verified R4.2 D01-D10 lossless PNGs read-only; uses 0 bytes on /home and /datastore.
# ZERO new SD1.5 / ControlNet / segmentation / depth / DINOv3 / StreetCLIP inferences.

STAGE=${1:?Specify test|protocol|smoke|run|export|gpu|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
BASE=/tmp/geocera-r10-659443856
CODE="$BASE/code"
OUT="$BASE/run"
CACHE="$BASE/cache"
EXP_OUT="$BASE/export"
CKPT="$BASE/checkpoints/segformer_mit-b5_8xb1-160k_light-1024x1024-iter_128000.pth"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
R42_D_DIR="/tmp/geocera-r42-484475-zdiYAi/D"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"

run_test() {
  "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round10_0_experimental.py
  "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/integration
}

run_protocol() {
  "$PY" scripts/refinement_round10_0.py protocol \
    --r10-config configs/round10_0_experimental.json \
    --config configs/base.json \
    --r42-config configs/r42.json \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
    --model-lock "$MODEL_LOCK" \
    --shared-sha256 "$SHARED_SHA" \
    --out "$OUT"
}

run_smoke() {
  "$PY" scripts/refinement_round10_0.py smoke \
    --r10-config configs/round10_0_experimental.json \
    --config configs/base.json \
    --r42-config configs/r42.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
    --r42-d-dir "$R42_D_DIR" \
    --solo-checkpoint "$CKPT" \
    --out "$OUT"
}

run_full() {
  "$PY" scripts/refinement_round10_0.py run \
    --r10-config configs/round10_0_experimental.json \
    --config configs/base.json \
    --r42-config configs/r42.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
    --r42-d-dir "$R42_D_DIR" \
    --solo-checkpoint "$CKPT" \
    --cache-dir "$CACHE" \
    --out "$OUT"
}

run_export() {
  "$PY" scripts/refinement_round10_0_gallery.py export \
    --r10-config configs/round10_0_experimental.json \
    --run-root "$OUT" \
    --out "$EXP_OUT"
  tar -czf "$BASE/r10_0_export.tar.gz" -C "$EXP_OUT" .
  sha256sum "$BASE/r10_0_export.tar.gz"
  ls -lh "$BASE/r10_0_export.tar.gz"
}

case "$STAGE" in
  test) run_test ;;
  protocol) run_protocol ;;
  smoke) run_smoke ;;
  run) run_full ;;
  export) run_export ;;
  gpu)
    run_protocol
    run_smoke
    run_full
    run_export
    ;;
  all)
    run_test
    run_protocol
    run_smoke
    run_full
    run_export
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
