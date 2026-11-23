#!/usr/bin/env bash
# Second model family (default qwen3.5-flash): key configurations on both windows.
cd "$(dirname "$0")/.."
MODEL=${1:-qwen3.5-flash}
FUND='{"score_norm":"rank","gate":false,"memory":false,"info":"fund"}'
ALL='{"score_norm":"rank","gate":false,"memory":false,"info":"all"}'
for W in orig fresh; do
  mkdir -p runs/$W/_logs
  R=".venv/bin/python -m sbplus.run --window $W --model $MODEL"
  $R --agent l4_ours --tag info_fund --agent-args "$FUND" > runs/$W/_logs/m2_${MODEL}_fund.log 2>&1 &
  $R --agent l4_ours --tag info_all  --agent-args "$ALL"  > runs/$W/_logs/m2_${MODEL}_all.log 2>&1 &
  $R --agent l1_single                                     > runs/$W/_logs/m2_${MODEL}_l1.log 2>&1 &
  $R --agent l3_multi                                      > runs/$W/_logs/m2_${MODEL}_l3.log 2>&1 &
done
wait
grep -h "^== " runs/*/_logs/m2_${MODEL}_*.log
grep -l "Traceback" runs/*/_logs/m2_${MODEL}_*.log && echo "SOME RUNS FAILED" || echo "all finished"
