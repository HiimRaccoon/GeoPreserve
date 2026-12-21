#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    echo 'Usage: uit_preflight.sh DATASET PROJECT CONDA_EXE' >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}" python3 -m geocera.cli preflight \
    --dataset "$1" --project "$2" --conda "$3"
