#!/usr/bin/env bash
# New model families (OpenRouter): the four Table-1 configurations on both windows.
#   bash scripts/run_new_models.sh                              # gpt-4.1-mini gemini-2.5-flash
#   MODELS="gemini-2.5-flash" bash scripts/run_new_models.sh          # a subset
# Same agent args as scripts/run_model2.sh. One log per run in runs/<window>/_logs/new_<model>_<cfg>.log.
#
# - Runs whose folder already has metrics.json are skipped.
# - A failed run is retried (up to TRIES times); finished LLM calls replay from runs/llm_cache/, so a retry
#   only pays for the calls that had not completed.
# - PYTHONUTF8=1: on Windows with a Chinese locale Python otherwise writes the cache in GBK and crashes on
#   characters such as '\xf6' or '™' (UnicodeEncodeError). Results are unaffected; only file encoding.
# - Models listed in LOW_CONCURRENCY run their 8 jobs 2 at a time with fewer L3 prefetch threads, to stay
#   under a provider's rate limit (empty by default).
#   --prefetch-workers only changes speed: L3 prompts are identical to the sequential version.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
MODELS=${MODELS:-"gpt-4.1-mini gemini-2.5-flash"}
LOW_CONCURRENCY=${LOW_CONCURRENCY:-""}
TRIES=${TRIES:-5}
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python   # Linux/macOS vs Windows venv layout
FUND='{"score_norm":"rank","gate":false,"memory":false,"info":"fund"}'
ALL='{"score_norm":"rank","gate":false,"memory":false,"info":"all"}'

# run_one <model> <window> <cfg-name> <run-dir-name> <args...>
run_one() {
  local model=$1 w=$2 cfg=$3 dir=$4; shift 4
  local log=runs/$w/_logs/new_${model}_${cfg}.log
  if [ -f "runs/$w/$dir/metrics.json" ]; then echo "skip (done): $w/$dir"; return 0; fi
  for t in $(seq 1 "$TRIES"); do
    "$PY" -m sbplus.run --window "$w" --model "$model" "$@" > "$log" 2>&1
    if [ -f "runs/$w/$dir/metrics.json" ] && ! grep -q Traceback "$log"; then return 0; fi
    echo "$(date '+%F %T') retry $t/$TRIES: $w/$dir ($(grep -m1 -oE '[A-Za-z]+Error[^\n]{0,80}' "$log"))"
    sleep $((60 * t))
  done
  return 1
}

run_model() {
  local model=$1 par=8 pre=6
  case " $LOW_CONCURRENCY " in *" $model "*) par=2; pre=2 ;; esac
  for w in orig fresh; do
    mkdir -p runs/$w/_logs
    for job in fund all l1 l3; do
      while [ "$(jobs -rp | wc -l)" -ge "$par" ]; do wait -n; done
      case $job in
        fund) run_one "$model" $w fund "l4_ours__${model}__s0__info_fund" --agent l4_ours --tag info_fund --agent-args "$FUND" & ;;
        all)  run_one "$model" $w all  "l4_ours__${model}__s0__info_all"  --agent l4_ours --tag info_all  --agent-args "$ALL" & ;;
        l1)   run_one "$model" $w l1   "l1_single__${model}__s0"           --agent l1_single & ;;
        l3)   run_one "$model" $w l3   "l3_multi__${model}__s0"            --agent l3_multi --prefetch-workers $pre & ;;
      esac
    done
  done
  wait
}

for m in $MODELS; do run_model "$m" & done
wait
grep -h "^== " runs/*/_logs/new_*.log | sort
grep -l "Traceback" runs/*/_logs/new_*.log && echo "SOME RUNS FAILED" || echo "all finished"
