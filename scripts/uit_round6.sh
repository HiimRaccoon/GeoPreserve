#!/usr/bin/env bash
set -euo pipefail

# Clean UIT Slurm entrypoint for experimental Phase 5 Round 6 (A/C).
# Strictly isolated in /tmp/geocera-r6-659443856; never writes into core/Phase 6/historical dirs.

STAGE=${1:?Specify protocol|preflight|albedo|run|export}
SLOTS=${2:-}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
CODE=/tmp/geocera-r6-659443856/code
OUT=/tmp/geocera-r6-659443856/run
EXP_OUT=/tmp/geocera-r6-659443856/export
DR_REPO=/tmp/geocera-r6-659443856/diffusion-renderer
DR_CKPT=/tmp/geocera-r6-659443856/hf-cache/diffusion_renderer-inverse-svd
SVD_AUX=/tmp/geocera-r6-659443856/hf-cache/svd-img2vid-aux
PYDEPS=/tmp/geocera-r6-659443856/pydeps

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"
METRIC_INDEX="$PROJECT/phase4/locks/masked-model-index.json"
TORCH_INDEX="$PROJECT/locks/node-torch-index.json"
R42_ROOTS="/tmp/geocera-r42-484607-yz6DSM:/tmp/geocera-r42-484665-uaPwfG:/tmp/geocera-b3-refine-r4-659443856"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"
case "$STAGE" in
  protocol)
    "$PY" scripts/refinement_round6.py protocol \
      --repo-root "$CODE" \
      --r6-config configs/round6_experimental.json \
      --config configs/base.json \
      --r42-config configs/r42.json \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --model-lock "$MODEL_LOCK" \
      --shared-sha256 "$SHARED_SHA" \
      --out "$OUT"
    ;;
  preflight)
    PYTHONPATH="$PYDEPS:$PYTHONPATH" "$PY" scripts/refinement_round6.py albedo \
      --r6-config configs/round6_experimental.json \
      --config configs/base.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --dr-repo "$DR_REPO" --dr-checkpoint "$DR_CKPT" --svd-aux "$SVD_AUX" \
      --extra-pythonpath "$PYDEPS" \
      --verify-fixture --slots "${SLOTS:-A01,C01}" \
      --out "$OUT"
    ;;
  albedo)
    PYTHONPATH="$PYDEPS:$PYTHONPATH" "$PY" scripts/refinement_round6.py albedo \
      --r6-config configs/round6_experimental.json \
      --config configs/base.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --dr-repo "$DR_REPO" --dr-checkpoint "$DR_CKPT" --svd-aux "$SVD_AUX" \
      --extra-pythonpath "$PYDEPS" \
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  run)
    "$PY" scripts/refinement_round6.py run \
      --r6-config configs/round6_experimental.json \
      --config configs/base.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --parity-csv reports/phase5-r42-integration/parity-per-slot.csv \
      --r42-roots "$R42_ROOTS" \
      --model-index "$MODEL_INDEX" \
      --metric-model-index "$METRIC_INDEX" \
      --torch-index "$TORCH_INDEX" \
      --slots "$SLOTS" \
      --out "$OUT"
    ;;
  export)
    "$PY" scripts/refinement_round6_gallery.py export \
      --r6-config configs/round6_experimental.json \
      --run-root "$OUT" \
      --out "$EXP_OUT"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
