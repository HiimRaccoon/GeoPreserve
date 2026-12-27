#!/usr/bin/env bash
set -euo pipefail

# Clean UIT MIG 18GB entrypoint for experimental Phase 5 Round 11.3:
# Hybrid Segmentation Safety, Component Attribution & Geographic Evidence Validation (S0-S8 + Ablations A-E).
# Strictly isolated in /tmp/geocera-r11-3-audit; read-only on all historical caches;
# NEVER touches /home quota, /datastore quota, Phase 6 jobs/files, or Stage 3 diffusion.

STAGE=${1:?Specify test|prep_models|smoke|run|all}

PROJECT=/datastore/binhvp/BuiTrongTan/GeoCERA
PY="$PROJECT/env/bin/python"
BASE=${R11_3_BASE:-"/tmp/geocera-r11-3-audit"}
CODE=${R11_3_CODE_DIR:-"$BASE/code"}
CACHE=${R11_3_CACHE_DIR:-"$BASE/cache"}
MODELS=${R11_3_MODELS_DIR:-"/tmp/geocera-r11-3-models"}
OUT="$BASE/export"

STAGE0="$PROJECT/artifacts/stage0-ui-masked"
DATASET=/datastore/binhvp/BuiTrongTan/data/Geo
SHARED_MANIFEST="$PROJECT/artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl"
SHARED_SHA=6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233
MODEL_LOCK="$PROJECT/locks/model-weights.lock.json"
MODEL_INDEX="$PROJECT/locks/node-model-index.json"

export PYTHONPATH="$CODE/src:$CODE/scripts"
export HF_HOME="/tmp/geocera-r11-3-hf"
export HF_HUB_CACHE="/tmp/geocera-r11-3-hf/hub"
export HF_XET_CACHE="/tmp/geocera-r11-3-hf/xet"
export XDG_CACHE_HOME="/tmp/geocera-r11-3-hf/xdg"
export HF_HUB_DISABLE_XET=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$CODE"

run_test() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY" -m pytest -q -p no:cacheprovider tests/unit/test_round11_3_experimental.py tests/unit tests/integration
}

prep_models() {
  mkdir -p "$MODELS" "$HF_HOME"
  "$PY" - "$MODELS" <<'PY'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

models_dir = Path(sys.argv[1])
cfg = json.loads(Path("configs/round11_3_experimental.json").read_text(encoding="utf-8"))
for mk in ("M2F_ADE", "OF_ADE"):
    mc = cfg["dense_models"][mk]
    dst = models_dir / mc["model_key"]
    wdict = mc["weights"]
    pref = "model.safetensors" if "model.safetensors" in wdict else next(iter(wdict.keys()))
    wpath = dst / pref
    exp_sha = wdict[pref]["sha256"]
    if wpath.is_file():
        h = hashlib.sha256(wpath.read_bytes()).hexdigest()
        if h == exp_sha and (mk != "OF_ADE" or (dst / "ade20k_panoptic.json").is_file()):
            print(f"[prep_models] {mk} cached & SHA-256 verified at {dst} ({pref})", flush=True)
            continue
    print(f"[prep_models] Downloading {mk}: {mc['repo_id']}@{mc['revision'][:12]} -> {dst}", flush=True)
    snapshot_download(
        repo_id=mc["repo_id"],
        revision=mc["revision"],
        local_dir=str(dst),
        allow_patterns=["*.json", "*.txt", pref],
    )
    if mk == "OF_ADE":
        hf_hub_download(
            repo_id="shi-labs/oneformer_demo",
            filename="ade20k_panoptic.json",
            repo_type="dataset",
            local_dir=str(dst),
        )
    h = hashlib.sha256(wpath.read_bytes()).hexdigest()
    assert h == exp_sha, f"SHA mismatch for {mk}: {h} != {exp_sha}"
    print(f"[prep_models] {mk} VERIFIED SHA-256={h[:16]}...", flush=True)
PY
}

run_gpu() {
  local extra_flag="${1:-}"
  rm -rf "$OUT"
  mkdir -p "$OUT" "$CACHE"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY" scripts/refinement_round11_3.py run_gpu \
      --config configs/base.json \
      --r11-3-config configs/round11_3_experimental.json \
      --r11-0-config configs/round11_0_experimental.json \
      --stage0 "$STAGE0" --dataset "$DATASET" \
      --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA" \
      --model-lock "$MODEL_LOCK" --model-index "$MODEL_INDEX" \
      --dense-models-dir "$MODELS" \
      --sample reports/phase5-qualitative-b3/sample.jsonl \
      --r11-0-e1-csv reports/phase5-refinement-round11-0/e1-per-slot.csv \
      --r11-1-e3-ann-csv reports/phase5-refinement-round11-1/e3-point-annotations.csv \
      --r11-2-blind-meta-csv reports/phase5-refinement-round11-2/blinded-audit-points-meta.csv \
      --r11-2-per-region-csv reports/phase5-refinement-round11-2/per-region-xai.csv \
      --r11-2-per-slot-csv reports/phase5-refinement-round11-2/per-slot-metrics.csv \
      --cache-dir "$CACHE" \
      --out "$OUT" \
      $extra_flag

  local tar_name="r11_3_export.tar.gz"
  if [[ "$extra_flag" == "--smoke" ]]; then
    tar_name="r11_3_smoke_export.tar.gz"
  fi
  tar -czf "$BASE/$tar_name" -C "$OUT" .
  sha256sum "$BASE/$tar_name"
  ls -lh "$BASE/$tar_name"
}

case "$STAGE" in
  test) run_test ;;
  prep_models) prep_models ;;
  smoke)
    prep_models
    run_gpu "--smoke"
    ;;
  run)
    prep_models
    run_gpu ""
    ;;
  all)
    run_test
    prep_models
    run_gpu ""
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
