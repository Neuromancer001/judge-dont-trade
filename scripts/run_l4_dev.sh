#!/usr/bin/env bash
# L4 development experiments on the orig (dev) window. Logs in runs/orig/_logs.
cd "$(dirname "$0")/.."
run(){ .venv/bin/python -m sbplus.run --window orig --agent l4_ours --model deepseek-chat --seed 0 --tag "$1" --agent-args "$2" > "runs/orig/_logs/l4_$1.log" 2>&1; }
run info_all   '{"score_norm":"rank","gate":false,"memory":false,"info":"all"}' &
run info_price '{"score_norm":"rank","gate":false,"memory":false,"info":"price"}' &
run info_news  '{"score_norm":"rank","gate":false,"memory":false,"info":"news"}' &
run info_fund  '{"score_norm":"rank","gate":false,"memory":false,"info":"fund"}' &
run v2a_rank   '{"score_norm":"rank"}' &
run v2b_rank_mn '{"score_norm":"rank","neutralize":true}' &
wait
grep -h "^== " runs/orig/_logs/l4_*.log
