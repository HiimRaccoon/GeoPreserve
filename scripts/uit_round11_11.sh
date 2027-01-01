#!/usr/bin/env bash
set -euo pipefail

# UIT MIG 18GB entrypoint for Phase 5 Round 11.11 (Final Stage 1 Ablation: I6 vs I6_noWF)
# and Unified Persistent Cache Builder for Round 12.1-12.4.
# ZERO new checkpoints! OCR OFF! ZERO Phase 6 impact!

STAGE=${1:?Specify prep_models|prep_lsd|shard|export}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
CORE_PY="$PROJECT/env/bin/python"
BASE=${R11_11_BASE:-"$PROJECT/diagnostics/r11_11_r12_work"}
CODE="$BASE/code"
CACHE="$BASE/cache"
MODELS="$BASE/models"
AUX_PY="$BASE/aux-env/bin/python"
OUT="$BASE/r11_11_export"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HOME="/tmp/geocera-r11-11-home"
export HF_HOME="/tmp/geocera-r11-11-hf"
export HF_HUB_CACHE="/tmp/geocera-r11-11-hf/hub"
export HF_XET_CACHE="/tmp/geocera-r11-11-hf/xet"
export XDG_CACHE_HOME="/tmp/geocera-r11-11-home/.cache"
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$CACHE" "$MODELS" "$OUT"
cd "$CODE"

prep_models() {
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
print(f"[prep_models] OF_ADE VERIFIED SHA-256={h[:16]}...", flush=True)
PY
}

prep_lsd() {
  if [[ ! -x "$AUX_PY" ]]; then
    echo "[prep_lsd] Creating isolated CPU OpenCV venv at $BASE/aux-env ..."
    "$CORE_PY" -m venv --system-site-packages "$BASE/aux-env"
    "$AUX_PY" -m pip install -q --no-cache-dir opencv-python-headless
  fi
  "$AUX_PY" scripts/refinement_round11_11.py prep_lsd \
    --cache-dir "$CACHE" \
    --sample reports/phase5-refinement-round11-8/locked-160-sources.jsonl \
    --dev-sample reports/phase5-qualitative-b3/sample.jsonl
}

run_shard() {
  local cohort="${1:?Specify dev40|val160|all}"
  local shard_spec="${2:-}"
  local midx="${R11_11_MODEL_INDEX:-$MODELS/shared-model-index.json}"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" scripts/refinement_round11_11.py run_shard \
      --cohort "$cohort" \
      --slot-shard "$shard_spec" \
      --model-index "$midx" \
      --dense-models-dir "$MODELS" \
      --cache-dir "$CACHE"
}

run_export() {
  "$CORE_PY" scripts/refinement_round11_11.py export_all \
    --cache-dir "$CACHE" \
    --out-dir "$OUT"
  tar -czf "$BASE/r11_11_export.tar.gz" -C "$OUT" .
  sha256sum "$BASE/r11_11_export.tar.gz"
  ls -lh "$BASE/r11_11_export.tar.gz"
}

case "$STAGE" in
  prep_models) prep_models ;;
  prep_lsd) prep_lsd ;;
  shard) run_shard "${2:?cohort}" "${3:-}" ;;
  export) run_export ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
