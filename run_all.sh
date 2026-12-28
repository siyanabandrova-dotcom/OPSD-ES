#!/usr/bin/env bash
# Single-node A100 40 GB profile. See experiments/README.md for requirements.
set -euo pipefail
cd "$(dirname "$0")"
python_bin=python
if [[ -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
fi
root="${RUN_ROOT:-$PWD/runs/a100-40gb-standard}"
stage=all
dry=()
if [[ $# -gt 0 && $1 != --dry-run ]]; then
    stage=$1
    shift
fi
if [[ $# -gt 0 && $1 == --dry-run ]]; then
    dry=(--dry-run)
    shift
fi
if [[ $# -ne 0 || ! $stage =~ ^(probe|main|gradient|clipping|ablations|all)$ ]]; then
    echo "Usage: bash run_all.sh [probe|main|gradient|clipping|ablations|all] [--dry-run]" >&2
    exit 2
fi

# Keep the original per-model prompt and generation microbatches.
settings=(--gpus 8 --eval-gpus 2 --eval-workers "${EVAL_WORKERS:-4}"
          --wave-members 8 --teacher-microbatch 1 --per-device-batch 1)
echo "Stage $stage. No automatic billing cap. Use a provider spending limit."
if [[ $stage == probe || $stage == main || $stage == all ]]; then
    echo "Checking 4B EggRoll and clipped OPSD-ES on eight GPUs, one update each."
    "$python_bin" experiments/run_suite.py --stage main --sizes 4b --seeds 42 \
        --phase train --steps 1 --skip-save --run-root "$root/probe" \
        "${settings[@]}" "${dry[@]}"
    if [[ $stage == probe ]]; then
        exit 0
    fi
fi

"$python_bin" experiments/run_suite.py --stage "$stage" --run-root "$root" \
    "${settings[@]}" "${dry[@]}"
if [[ $stage == main ]]; then
    echo "Stopping after Table 1. Check remaining funds before running bash run_all.sh ablations."
elif [[ $stage == gradient ]]; then
    echo "Stopping after Table 2. Run bash run_all.sh clipping for Table 3."
elif [[ ${#dry[@]} -eq 0 ]]; then
    "$python_bin" experiments/report.py "$root" > "$root/summary.md.tmp"
    mv "$root/summary.md.tmp" "$root/summary.md"
    "$python_bin" experiments/report.py "$root" --best > "$root/summary-best.md.tmp"
    mv "$root/summary-best.md.tmp" "$root/summary-best.md"
fi
