#!/usr/bin/env bash
# Held-out evaluation: every framework once on the fresh window (2026-07-01 .. 2026-10-30).
cd "$(dirname "$0")/.."
mkdir -p runs/fresh/_logs
P=".venv/bin/python -m sbplus.run --window fresh"
for f in value multi; do $P --agent b0_factor_tilt --tag $f --agent-args "{\"factors\": \"$f\"}" > runs/fresh/_logs/factor_$f.log 2>&1; done
M="$P --model deepseek-chat"
$M --agent l1_single     > runs/fresh/_logs/l1.log 2>&1 &
$M --agent l2_react      > runs/fresh/_logs/l2.log 2>&1 &
$M --agent l3_multi      > runs/fresh/_logs/l3.log 2>&1 &
$M --agent l4_ours       > runs/fresh/_logs/l4.log 2>&1 &
$M --agent l4_ours --tag info_fund --agent-args '{"score_norm":"rank","gate":false,"memory":false,"info":"fund"}' > runs/fresh/_logs/l4_fund.log 2>&1 &
$M --agent l5_strategist > runs/fresh/_logs/l5.log 2>&1 &
$M --agent l5_strategist --tag stateless --agent-args '{"show_history": false}' > runs/fresh/_logs/l5_stateless.log 2>&1 &
$M --agent l6_ensemble   > runs/fresh/_logs/l6.log 2>&1 &
$M --agent l6_ensemble --tag equal --agent-args '{"coord": "equal"}' > runs/fresh/_logs/l6_equal.log 2>&1 &
wait
grep -h "^== " runs/fresh/_logs/*.log
