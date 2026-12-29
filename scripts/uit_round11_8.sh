#!/usr/bin/env bash
set -euo pipefail

# Clean UIT MIG 18GB entrypoint for experimental Phase 5 Round 11.8:
# Independent Generalization Validation of Frozen I6 on 160 Unseen Training Sources.
# ZERO SD1.5 / ControlNet diffusion! ZERO OCR inference (OCR OFF in I6)! ZERO new checkpoints!
# OpenCV LSD (Thin-B0) runs CPU-only via isolated /tmp/geocera-r11-8-aux-env;
# ALL GPU & Stage 2 XAI work runs strictly on locked core env (/datastore/binhvp/BuiTrongTan/GeoCERA/env)!

STAGE=${1:?Specify test|prep_models|prep_lsd|parity|shard|smoke|run}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
CORE_PY="$PROJECT/env/bin/python"
AUX_PY=${R11_8_AUX_PY:-"/tmp/geocera-r11-8-aux-env/bin/python"}
BASE=${R11_8_BASE:-"/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_8_stage"}
CODE=${R11_8_CODE_DIR:-"$BASE/code"}
CACHE=${R11_8_CACHE_DIR:-"$BASE/cache"}
MODELS=${R11_8_MODELS_DIR:-"/tmp/geocera-r11-8-models"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HOME="/tmp/geocera-r11-8-home"
export HF_HOME="/tmp/geocera-r11-8-hf"
export HF_HUB_CACHE="/tmp/geocera-r11-8-hf/hub"
export HF_XET_CACHE="/tmp/geocera-r11-8-hf/xet"
export XDG_CACHE_HOME="/tmp/geocera-r11-8-home/.cache"
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$CACHE"
cd "$CODE"

run_test() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_8_experimental.py tests/integration/test_round11_8_integration.py tests/unit tests/integration
}

prep_models() {
  mkdir -p "$MODELS" "$HF_HOME"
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
print(f"[prep_models] OF_ADE VERIFIED SHA-256={h[:16]}... (ZERO new checkpoints, OCR OFF)", flush=True)
PY
}

prep_lsd() {
  mkdir -p "$CACHE"
  if [[ ! -x "$AUX_PY" ]]; then
    echo "[prep_lsd] Building minimal OpenCV LSD venv at /tmp/geocera-r11-8-aux-env (core env UNTOUCHED)..."
    "$CORE_PY" -m venv --system-site-packages /tmp/geocera-r11-8-aux-env
    "$AUX_PY" -m pip install -q --no-cache-dir opencv-python-headless
  fi
  "$AUX_PY" scripts/refinement_round11_8.py prep_lsd \
    --r42-config configs/r42.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" \
    --sample reports/phase5-refinement-round11-8/locked-160-sources.jsonl \
    --dev-sample reports/phase5-qualitative-b3/sample.jsonl \
    --cache-dir "$CACHE"
}

_common_gpu_args() {
  echo \
    --r42-config configs/r42.json \
    --r11-4-config configs/round11_4_experimental.json \
    --r11-5-config configs/round11_5_experimental.json \
    --r11-6-config configs/round11_6_experimental.json \
    --r11-7-config configs/round11_7_experimental.json \
    --r11-8-config configs/round11_8_validation.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" \
    --dense-models-dir "$MODELS" \
    --sample reports/phase5-refinement-round11-8/locked-160-sources.jsonl \
    --dev-sample reports/phase5-qualitative-b3/sample.jsonl \
    --r11-7-ref-csv reports/phase5-refinement-round11-7/per-slot-metrics.csv \
    --r11-5-scene-csv reports/phase5-refinement-round11-5/scene-eligibility.csv \
    --cache-dir "$CACHE" \
    --out "$OUT"
}

run_parity() {
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_8.py parity_40 $(_common_gpu_args)
}

run_shard_cache() {
  local shard_spec="${1:?Specify shard i/n}"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_8.py run_gpu $(_common_gpu_args) --slot-shard "$shard_spec" --cache-only
}

run_gpu() {
  local extra_flag="${1:-}"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_8.py run_gpu $(_common_gpu_args) $extra_flag

  local tar_name="r11_8_export.tar.gz"
  if [[ "$extra_flag" == "--smoke" ]]; then
    tar_name="r11_8_smoke_export.tar.gz"
  fi
  tar -czf "$BASE/$tar_name" -C "$OUT" .
  sha256sum "$BASE/$tar_name"
  ls -lh "$BASE/$tar_name"
}

case "$STAGE" in
  test) run_test ;;
  prep_models) prep_models ;;
  prep_lsd) prep_lsd ;;
  parity) run_parity ;;
  shard) run_shard_cache "${2:?Specify shard i/n}" ;;
  smoke) run_gpu "--smoke" ;;
  run) run_gpu "" ;;
  all) run_parity && run_gpu "--smoke" && run_gpu "" ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
