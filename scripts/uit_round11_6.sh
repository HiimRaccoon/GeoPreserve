#!/usr/bin/env bash
set -euo pipefail

# Clean UIT MIG 18GB entrypoint for experimental Phase 5 Round 11.6:
# Road Marking Refinement & Fragmentation Reduction (M0-M6 + M0-D, M2-S, M0-U).
# ZERO SD1.5 / ControlNet diffusion inference! ZERO new pretrained model checkpoints!
# Runs strictly on locked GeoCERA core env (/datastore/binhvp/BuiTrongTan/GeoCERA/env) — zero new pip installs!

STAGE=${1:?Specify test|prep_models|shard|smoke|run|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
CORE_PY="$PROJECT/env/bin/python"
BASE=${R11_6_BASE:-"/tmp/geocera-r11-6-eval"}
CODE=${R11_6_CODE_DIR:-"$BASE/code"}
CACHE=${R11_6_CACHE_DIR:-"$BASE/cache"}
MODELS=${R11_6_MODELS_DIR:-"/tmp/geocera-r11-6-models"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HOME="/tmp/geocera-r11-6-home"
export HF_HOME="/tmp/geocera-r11-6-hf"
export HF_HUB_CACHE="/tmp/geocera-r11-6-hf/hub"
export HF_XET_CACHE="/tmp/geocera-r11-6-hf/xet"
export XDG_CACHE_HOME="/tmp/geocera-r11-6-home/.cache"
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME"
cd "$CODE"

run_test() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_6_experimental.py tests/integration/test_round11_6_integration.py tests/unit tests/integration
}

prep_models() {
  mkdir -p "$MODELS" "$HF_HOME"
  # Verify/Download existing locked OneFormer Swin-L ADE20K (same revision & SHA-256 as R11.2-11.5; ZERO new checkpoints!)
  "$CORE_PY" - "$MODELS" <<'PY'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

models_dir = Path(sys.argv[1])
cfg = json.loads(Path("configs/round11_4_experimental.json").read_text(encoding="utf-8"))
mc = cfg["dense_models"]["OF_ADE"]
dst = models_dir / mc["model_key"]
wdict = mc["weights"]
pref = "model.safetensors" if "model.safetensors" in wdict else next(iter(wdict.keys()))
wpath = dst / pref
exp_sha = wdict[pref]["sha256"]
if not (wpath.is_file() and (dst / "ade20k_panoptic.json").is_file() and hashlib.sha256(wpath.read_bytes()).hexdigest() == exp_sha):
    print(f"[prep_models] Downloading OF_ADE -> {dst}", flush=True)
    snapshot_download(repo_id=mc["repo_id"], revision=mc["revision"], local_dir=str(dst), allow_patterns=["*.json", "*.txt", pref])
    hf_hub_download(repo_id="shi-labs/oneformer_demo", filename="ade20k_panoptic.json", repo_type="dataset", local_dir=str(dst))
h = hashlib.sha256(wpath.read_bytes()).hexdigest()
assert h == exp_sha, f"OF_ADE SHA mismatch: {h} != {exp_sha}"
print(f"[prep_models] OF_ADE VERIFIED SHA-256={h[:16]}... (ZERO new model checkpoints)", flush=True)
PY
}

_common_gpu_args() {
  echo \
    --r42-config configs/r42.json \
    --r11-4-config configs/round11_4_experimental.json \
    --r11-6-config configs/round11_6_experimental.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" \
    --dense-models-dir "$MODELS" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --r11-5-metrics-csv reports/phase5-refinement-round11-5/per-slot-metrics.csv \
    --cache-dir "$CACHE" \
    --out "$OUT"
}

run_gpu() {
  local extra_flag="${1:-}"
  rm -rf "$OUT"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_6.py run_gpu $(_common_gpu_args) $extra_flag

  local tar_name="r11_6_export.tar.gz"
  if [[ "$extra_flag" == "--smoke" ]]; then
    tar_name="r11_6_smoke_export.tar.gz"
  fi
  tar -czf "$BASE/$tar_name" -C "$OUT" .
  sha256sum "$BASE/$tar_name"
  ls -lh "$BASE/$tar_name"
}

run_shard_cache() {
  local shard_spec="${1:?Specify shard i/n}"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_6.py run_gpu $(_common_gpu_args) --slot-shard "$shard_spec" --cache-only
}

case "$STAGE" in
  test) run_test ;;
  prep_models) prep_models ;;
  shard) run_shard_cache "${2:?Specify shard i/n}" ;;
  smoke) run_gpu "--smoke" ;;
  run) run_gpu "" ;;
  all) run_test; prep_models; run_gpu "" ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
