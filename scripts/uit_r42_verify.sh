#!/usr/bin/env bash
set -euo pipefail

cd "${GEOCERA_UIT_PROJECT:?Set the UIT project root}"
snapshot=${GEOCERA_R42_SNAPSHOT:?Set the verified snapshot directory}
report=${GEOCERA_R42_EVIDENCE:?Set the dedicated evidence directory}
python="$PWD/env/bin/python"
export PYTHONPATH="$snapshot/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
work=$(mktemp -d "/tmp/geocera-r42-${SLURM_JOB_ID:-manual}-XXXXXX")
mkdir -p "$report"
printf 'Scratch %s\n' "$work"

common=(--config "$snapshot/configs/r42.json" --stage0 artifacts/stage0-ui-masked
        --dataset "${GEOCERA_UIT_DATASET:?Set the locked UI-masked dataset root}"
        --shared-manifest artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl
        --shared-sha256 6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
        --model-lock locks/model-weights.lock.json)
verify="$snapshot/scripts/verify_r42_integration.py"

case "${1:?Use routing, smoke or parity}" in
  routing)
    cd "$snapshot"
    proj=$GEOCERA_UIT_PROJECT
    "$python" -m pytest -q -p no:cacheprovider tests/unit tests/integration | tee "$report/cpu-tests.log"
    cd "$proj"
    "$python" -m geocera.cli generate "${common[@]}" --out "$work" \
      --verify-routing "$snapshot/reports/phase4-c2-refresh/routing.csv" | tee "$report/routing.log"
    routes=$(find "$work" -name routes-0-of-1.jsonl -type f)
    "$python" "$verify" routing --routes "$routes" --out "$report"
    ;;
  smoke)
    index=$("$python" phase5-handoff/check_index.py)
    "$python" -m geocera.cli generate "${common[@]}" --out "$work" --smoke --model-index "$index" \
      | tee "$report/smoke.log"
    manifest=$(find "$work" -name generated-0-of-1.jsonl -type f)
    export GEOCERA_R42_SMOKE
    GEOCERA_R42_SMOKE=$(dirname "$manifest")
    "$python" -m pytest -q -p no:cacheprovider "$snapshot/tests/gpu/test_diffusion_r42_smoke.py"
    "$python" - "$report/smoke.jsonl" <<'PY'
import os
from pathlib import Path
import sys

from geocera.artifacts import atomic_write, canonical_bytes, open_artifact, read_records

root = Path(os.environ["GEOCERA_R42_SMOKE"])
rows = read_records(open_artifact(root / "generated-0-of-1.jsonl", "generated"))
keys = ("method", "slot_id", "requested_condition", "executed_condition", "route", "gain", "width", "height",
        "observed", "keep_pixel_error", "runtime_seconds", "peak_allocated_bytes", "zero_effective_support",
        "smoke_override", "light_ratio", "b3_executed_condition")
records = []
for row in rows:
    result, = read_records(open_artifact(root / row["result_path"], "generation"))
    records.append({**{key: result.get(key) for key in keys}, "job_id": os.environ["SLURM_JOB_ID"]})
atomic_write(Path(sys.argv[1]), (canonical_bytes(row) + b"\n" for row in records))
PY
    ;;
  parity)
    codes=ABCD
    index=${SLURM_ARRAY_TASK_ID:?Use a four-task Slurm array for parity}
    code=${codes:index:1}
    model_index=$("$python" phase5-handoff/check_index.py)
    status=0
    "$python" "$verify" parity "${common[@]}" --out "$work" --condition "$code" --inference \
      --sample "$snapshot/reports/phase5-qualitative-b3/sample.jsonl" \
      --published "$snapshot/reports/phase5-refinement-round4/observations.jsonl" \
      --round3 "${GEOCERA_R42_ROUND3:-/tmp/geocera-b3-refine-r3-${UID}}" \
      --round4 "${GEOCERA_R42_ROUND4:-/tmp/geocera-b3-refine-r4-${UID}}" \
      --model-index "$model_index" --metric-index phase4/locks/masked-model-index.json \
      --torch-index locks/node-torch-index.json || status=$?
    if [[ -f "$work/$code.json" ]]; then
      cp "$work/$code.json" "$report/"
    fi
    if [[ -d "$work/comparisons" ]]; then
      mkdir -p "$report/comparisons"
      "$python" - "$work/comparisons" "$report/comparisons" <<'PY'
from pathlib import Path
import sys

from PIL import Image

source, output = map(Path, sys.argv[1:])
for path in source.glob("*.png"):
    with Image.open(path) as image:
        image.save(output / f"{path.stem}.jpg", quality=95, subsampling=0)
PY
    fi
    exit "$status"
    ;;
  *) printf 'Unknown verification task %s\n' "$1" >&2; exit 2 ;;
esac
