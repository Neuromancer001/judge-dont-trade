#!/usr/bin/env bash
# L5 / L6 architecture runs (main + ablations) on the orig (dev) window.
cd "$(dirname "$0")/.."
mkdir -p runs/orig/_logs
R=".venv/bin/python -m sbplus.run --window orig --model deepseek-chat"
$R --agent l5_strategist                                              > runs/orig/_logs/l5_main.log 2>&1 &
$R --agent l5_strategist --tag no_evidence --agent-args '{"evidence": false}'      > runs/orig/_logs/l5_no_evidence.log 2>&1 &
$R --agent l5_strategist --tag fixed_expo  --agent-args '{"allow_exposure": false}' > runs/orig/_logs/l5_fixed_expo.log 2>&1 &
$R --agent l6_ensemble                                                > runs/orig/_logs/l6_main.log 2>&1 &
$R --agent l6_ensemble --tag equal --agent-args '{"coord": "equal"}'  > runs/orig/_logs/l6_equal.log 2>&1 &
wait
grep -h "^== " runs/orig/_logs/l5_*.log runs/orig/_logs/l6_*.log
