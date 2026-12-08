#!/usr/bin/env bash
# Based on the DAFormer test script by ETH Zurich and Lukas Hoyer (Apache-2.0).
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: bash test.sh RUN_DIR [tools.test options]" >&2
    exit 2
fi
run_dir=$(cd "$1" && pwd)
shift
cd "$(dirname "$0")"
shopt -s nullglob
configs=()
for candidate in "$run_dir"/*.py; do
    [[ ${candidate##*/} == source_* ]] || configs+=("$candidate")
done
if [[ ${#configs[@]} -ne 1 ]]; then
    echo "Expected one effective config in $run_dir. Use tools/test.py to specify the config." >&2
    exit 2
fi
checkpoint="$run_dir/latest.pth"
if [[ ! -f "$checkpoint" ]]; then
    echo "Missing $checkpoint. Use tools/test.py to select a checkpoint." >&2
    exit 2
fi
python -m tools.test "${configs[0]}" "$checkpoint" --eval mIoU "$@"
