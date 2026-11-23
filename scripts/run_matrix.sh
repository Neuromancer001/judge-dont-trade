#!/usr/bin/env bash
# Run a grid of (agent x seed) on one window/model in parallel; one log per run.
#   bash scripts/run_matrix.sh orig deepseek-chat "l1_single l2_react l3_multi l4_ours"   (single seed by default)
set -uo pipefail
cd "$(dirname "$0")/.."
WINDOW=${1:-orig}; MODEL=${2:-deepseek-chat}; AGENTS=${3:-"l1_single l2_react l3_multi l4_ours"}; SEEDS=${4:-"0"}
EXTRA_ARGS=${5:-"{}"}; TAG=${6:-""}
mkdir -p "runs/$WINDOW/_logs"
for a in $AGENTS; do
  for s in $SEEDS; do
    log="runs/$WINDOW/_logs/${a}__${MODEL}__s${s}${TAG:+__$TAG}.log"
    .venv/bin/python -m sbplus.run --window "$WINDOW" --agent "$a" --model "$MODEL" --seed "$s" \
      --agent-args "$EXTRA_ARGS" ${TAG:+--tag "$TAG"} > "$log" 2>&1 &
  done
done
wait
grep -h "^== " runs/$WINDOW/_logs/*.log | sort
grep -l "Traceback" runs/$WINDOW/_logs/*.log && echo "SOME RUNS FAILED" || echo "all runs finished"
