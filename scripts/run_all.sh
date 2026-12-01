#!/usr/bin/env bash
# Reproduce every result in Section V: reference returns, all 120 runs, then the analysis.
# Usage (from the project root):  bash scripts/run_all.sh [PARALLEL_JOBS]
set -euo pipefail
JOBS=${1:-2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
[ -f logs/ref.pkl ] || python3 run.py REF 0                       # random-policy and oracle reference returns
# run every job in scripts/jobs.txt that does not have a log yet (safe to re-run after an interruption)
while read -r m s; do [ -f "logs/${m}_${s}.pkl" ] || echo "$m $s"; done < "$ROOT/scripts/jobs.txt" \
  | xargs -P "$JOBS" -L 1 sh -c 'python3 run.py "$0" "$1" >> logs/progress.txt 2>&1'
python3 analyze.py                                                 # tables (results.json) and Figures 6-13
mkdir -p "$ROOT/results" && cp results.json fig_*.png "$ROOT/results/"
echo "Done. Results and figures are in $ROOT/results"
