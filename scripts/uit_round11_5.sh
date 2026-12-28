#!/usr/bin/env bash
set -euo pipefail

# Clean UIT MIG 18GB entrypoint for experimental Phase 5 Round 11.5:
# Fine-grained Geographic Protection (Text PP-OCRv5, Thin LSD/DeepLSD, CIELAB Road Paint + C2 Frag)
# & Scene Eligibility (D0-D3). ZERO SD1.5 / ControlNet diffusion inference!
# Uses isolated experimental venv (/tmp/geocera-r11-5-det-env) for cv2/paddleocr/pytlsd
# while keeping core /datastore/binhvp/BuiTrongTan/GeoCERA/env 100% untouched!

STAGE=${1:?Specify test|prep_models|shard|smoke|run|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
CORE_PY="$PROJECT/env/bin/python"
DET_PY=${R11_5_DET_PY:-"/tmp/geocera-r11-5-det-env/bin/python"}
BASE=${R11_5_BASE:-"/tmp/geocera-r11-5-eval"}
CODE=${R11_5_CODE_DIR:-"$BASE/code"}
CACHE=${R11_5_CACHE_DIR:-"$BASE/cache"}
MODELS=${R11_5_MODELS_DIR:-"/tmp/geocera-r11-5-models"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HOME="/tmp/geocera-r11-5-home"
export HF_HOME="/tmp/geocera-r11-5-hf"
export HF_HUB_CACHE="/tmp/geocera-r11-5-hf/hub"
export HF_XET_CACHE="/tmp/geocera-r11-5-hf/xet"
export XDG_CACHE_HOME="/tmp/geocera-r11-5-home/.cache"
export PADDLEX_HOME="/tmp/geocera-r11-5-home/.paddlex"
export PADDLE_PDX_CACHE_HOME="/tmp/geocera-r11-5-home/.paddlex"
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$HOME" "$XDG_CACHE_HOME" "$PADDLEX_HOME" "$HF_HOME"
cd "$CODE"

run_test() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$CORE_PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_5_experimental.py tests/unit tests/integration
}

prep_models() {
  mkdir -p "$MODELS" "$HF_HOME"
  # 1. Verify/Download OF_ADE (reused from Round 11.4 config)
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

  # 2. Verify/Download PP-OCRv5_server_det (Apache-2.0)
  local pp_tar="$MODELS/PP-OCRv5_server_det_infer.tar"
  local pp_dir="$MODELS/PP-OCRv5_server_det"
  local pp_sha="22a33e0ba6a21425ea4192da03bf4395c9a0c67902bd924b7328fc859073045d"
  if [[ ! -f "$pp_tar" ]]; then
    curl -sL "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_server_det_infer.tar" -o "$pp_tar"
  fi
  echo "$pp_sha  $pp_tar" | sha256sum -c -
  if [[ ! -f "$pp_dir/inference.pdiparams" ]]; then
    mkdir -p "$pp_dir"
    tar -xf "$pp_tar" -C "$pp_dir" --strip-components=1
  fi

  # 3. Verify/Download DeepLSD deeplsd_md.tar (MIT) & pinned repo commit
  local dlsd_tar="$MODELS/deeplsd_md.tar"
  local dlsd_repo="$MODELS/DeepLSD_repo"
  local dlsd_sha="56e9bae263977caa289ae49802987a67d4f00f376ae7e542176c8ae0a6cc2083"
  if [[ ! -f "$dlsd_tar" ]]; then
    curl -sL "https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_md.tar" -o "$dlsd_tar"
  fi
  echo "$dlsd_sha  $dlsd_tar" | sha256sum -c -
  if [[ ! -d "$dlsd_repo/deeplsd" ]]; then
    git clone --depth 1 https://github.com/cvg/DeepLSD.git "$dlsd_repo"
  fi
  echo "[prep_models] ALL MODELS VERIFIED (OF_ADE + PP-OCRv5_server_det + DeepLSD deeplsd_md.tar)"
}

_common_gpu_args() {
  echo \
    --r42-config configs/r42.json \
    --r11-4-config configs/round11_4_experimental.json \
    --r11-5-config configs/round11_5_experimental.json \
    --stage0 "$STAGE0" --dataset "$DATASET" \
    --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
    --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" \
    --dense-models-dir "$MODELS" \
    --ppocr-dir "$MODELS/PP-OCRv5_server_det" \
    --deeplsd-repo "$MODELS/DeepLSD_repo" \
    --deeplsd-ckpt "$MODELS/deeplsd_md.tar" \
    --sample reports/phase5-qualitative-b3/sample.jsonl \
    --r11-4-metrics-csv reports/phase5-refinement-round11-4/per-slot-metrics.csv \
    --r11-1-e3-ann-csv reports/phase5-refinement-round11-1/e3-point-annotations.csv \
    --r11-2-blind-meta-csv reports/phase5-refinement-round11-2/blinded-audit-points-meta.csv \
    --r11-3-blind-meta-csv reports/phase5-refinement-round11-3/blinded-audit-points-meta.csv \
    --r11-3-1-indep-meta-csv reports/phase5-refinement-round11-3-1/independent-audit-points-meta.csv \
    --cache-dir "$CACHE" \
    --out "$OUT"
}

run_gpu() {
  local extra_flag="${1:-}"
  rm -rf "$OUT"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$DET_PY" scripts/refinement_round11_5.py run_gpu $(_common_gpu_args) $extra_flag

  local tar_name="r11_5_export.tar.gz"
  if [[ "$extra_flag" == "--smoke" ]]; then
    tar_name="r11_5_smoke_export.tar.gz"
  fi
  tar -czf "$BASE/$tar_name" -C "$OUT" .
  sha256sum "$BASE/$tar_name"
  ls -lh "$BASE/$tar_name"
}

run_shard_cache() {
  local shard_spec="${1:?Specify shard i/n}"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$DET_PY" scripts/refinement_round11_5.py run_gpu $(_common_gpu_args) --slot-shard "$shard_spec" --cache-only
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
