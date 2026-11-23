#!/usr/bin/env bash
# L7 quant team: main + ablations on orig (dev) and main + no-reviewer on fresh (held-out).
cd "$(dirname "$0")/.."
mkdir -p runs/orig/_logs runs/fresh/_logs
R=".venv/bin/python -m sbplus.run --model deepseek-chat --agent l7_quant_team"
$R --window orig                                                     > runs/orig/_logs/l7_main.log 2>&1 &
$R --window orig --tag no_reviewer --agent-args '{"reviewer": false}' > runs/orig/_logs/l7_no_reviewer.log 2>&1 &
$R --window orig --tag no_evolve   --agent-args '{"evolve": false}'   > runs/orig/_logs/l7_no_evolve.log 2>&1 &
$R --window fresh                                                    > runs/fresh/_logs/l7_main.log 2>&1 &
$R --window fresh --tag no_reviewer --agent-args '{"reviewer": false}' > runs/fresh/_logs/l7_no_reviewer.log 2>&1 &
wait
grep -h "^== " runs/orig/_logs/l7_*.log runs/fresh/_logs/l7_*.log
