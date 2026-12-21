#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    echo 'Usage: uit_setup.sh CONDA_EXE PROJECT SOURCE_REPO' >&2
    exit 2
fi
conda=$1
project=$2
repo=$3
env_dir="$project/env"
mkdir -p "$project/logs" "$project/locks" "$project/cache/huggingface" "$project/cache/torch"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$conda" create --yes --prefix "$env_dir" python=3.12 pip
fi
python="$env_dir/bin/python"
"$python" -c 'import sys; assert sys.version_info[:2] == (3,12)'
"$python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
"$python" -m pip install --no-cache-dir -e "$repo[data,dev,gpu]"
"$python" -m pip check
"$python" -m pip freeze --exclude-editable > "$project/locks/environment-observed.txt"
"$conda" list --prefix "$env_dir" --explicit > "$project/locks/conda-observed.txt"
