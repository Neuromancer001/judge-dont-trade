# CMU 11-768 Final Project — Agent Frameworks for Stock Trading (StockBench+)

Does the **agent framework** (single call → ReAct → multi-agent → ours) matter when the LLM is held fixed?
Evaluated on **StockBench+**, our point-in-time, cost-aware, statistically careful extension of
[StockBench](https://github.com/ChenYXxxx/stockbench).

- Research plan: [PLAN.md](PLAN.md)
- Benchmark spec and changes vs. StockBench: [BENCHMARK.md](BENCHMARK.md)
- Setup log and upstream reproduction notes: [SETUP_NOTES.md](SETUP_NOTES.md)

## Setup (once per machine)

```bash
git clone --recurse-submodules <this repo>
cd <repo>
uv venv .venv --python 3.11
VIRTUAL_ENV=.venv uv pip install -r requirements.lock
cp .env.example .env            # then fill in your own keys
.venv/bin/python -m pytest -q tests
```

The data snapshots in `data/snapshots/{orig,fresh}` are committed, so experiments run offline.
Rebuild them only if you change the data pipeline (`python -m sbplus.build --window <w>`).

## Running

```bash
.venv/bin/python -m sbplus.run --window orig --agent b0_ew_bh
.venv/bin/python -m sbplus.run --window orig --agent l1_single --model deepseek-chat --seed 0
.venv/bin/python -m sbplus.report --window orig
```

| Window | Dates | Trading days | Purpose |
|---|---|---|---|
| `orig` | 2025-03-03 → 2025-06-30 | 83 | Same period as StockBench (comparability) |
| `fresh` | 2026-07-01 → 2026-10-30 | 86 | After model release; contamination check |

| Profile | Served model (2026-11) | Role |
|---|---|---|
| `deepseek-chat` | deepseek-flash (V4-Flash), non-thinking | Model 1, full sweep |
| `deepseek-v4-pro` | deepseek-v4-pro, thinking | Model 2, confirmation |
| `deepseek-reasoner` | deepseek-flash, thinking | Optional ablation |

## Layout

```
sbplus/            our harness: data.py, env.py (PITView), metrics.py, llm.py, run.py, report.py
sbplus/agents/     b0 baselines, l1_single (add l2_react, l3_multi, l4_ours here)
configs/           benchmark.yaml (universe, windows, costs, model profiles)
data/snapshots/    frozen point-in-time data per window (committed)
runs/<window>/     one folder per run: nav/trades/decisions parquet, metrics.json, llm_calls.jsonl
stockbench/        upstream StockBench (git submodule, unmodified)
tests/             leakage and accounting tests
```

## Collaboration

- Work on a branch per feature (`l2-react`, `l3-multi`, …) and open a PR into `main`.
- Never commit `.env`. LLM responses are cached under `runs/llm_cache/` (git-ignored). Share the folder
  out of band if your teammate needs to replay your runs for free.
- Run `pytest` before pushing.
