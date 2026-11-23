"""Run one agent on one window.

    python -m sbplus.run --window orig --agent b0_ew_bh
    python -m sbplus.run --window orig --agent l1_single --model deepseek-chat --seed 0 [--max-days 10]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import load_config
from .agents import LLM_AGENTS, REGISTRY
from .env import MarketEnv, Snapshot
from .llm import LLM
from .metrics import all_metrics


def run(cfg: dict, window: str, agent_name: str, model: str | None, seed: int, max_days: int | None = None,
        tag: str = "", temperature: float = 0.0, agent_args: dict | None = None,
        prefetch_workers: int = 6) -> Path:
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / window)
    days = snap.days[:max_days] if max_days else snap.days
    ex = cfg["execution"]
    llm = None
    if agent_name in LLM_AGENTS:
        if not model:
            raise SystemExit("--model is required for LLM agents")
        llm = LLM(cfg["llm_profiles"][model], cfg["paths"]["llm_cache"], sample_id=seed, temperature=temperature)
    agent = REGISTRY[agent_name](snap.universe, seed=seed, llm=llm, max_weight=ex["max_weight"], cost_bps=ex["cost_bps"],
                                     **(agent_args or {}))
    env = MarketEnv(snap, cfg)

    run_id = f"{agent_name}__{model or 'none'}__s{seed}" + (f"__{tag}" if tag else "") + (f"__d{max_days}" if max_days else "")
    out = Path(cfg["paths"]["runs"]) / window / run_id
    out.mkdir(parents=True, exist_ok=True)
    meta_log = open(out / "agent_meta.jsonl", "w")
    t0 = time.time()
    views = {d: snap.view(d, cfg["observation"]) for d in days}  # one PIT view per day (also audits prefetch)
    if hasattr(agent, "prefetch"):
        tp = time.time()
        agent.prefetch([views[d] for d in days], workers=prefetch_workers)
        print(f"[{run_id}] prefetched market stage for {len(days)} days in {time.time() - tp:.0f}s", flush=True)
    for i, day in enumerate(days):
        view = views[day]
        prev = snap.days[snap.days.index(day) - 1] if snap.days.index(day) > 0 else None
        px = snap.tr_close.loc[prev] if prev else snap.tr_open.loc[day]
        nav = env.net.value(px)
        pf = {"nav": nav, "cash_weight": env.net.cash / nav, "weights": env.weights(env.net, px),
              "ret_since_start": nav / ex["initial_cash"] - 1}
        dec = agent.act(view, pf) or {}
        env.step(day, dec)
        meta_log.write(json.dumps({"date": day, "max_data_ts": view.max_ts_seen, **(dec.get("meta") or {})},
                                  ensure_ascii=False, default=str) + "\n")
        r = env.nav_rows[-1]
        if llm or i % 20 == 0 or i == len(days) - 1:
            u = llm.usage if llm else {}
            print(f"[{run_id}] {day} nav={r['nav']:,.0f} turnover={r['turnover']:.3f}"
                  + (f" calls={u['calls']} tok_in={u['prompt_tokens']:,} tok_out={u['completion_tokens']:,}" if llm else ""),
                  flush=True)
    meta_log.close()

    res = env.results()
    for k, df in res.items():
        df.to_parquet(out / f"{k}.parquet", index=False)
    m = all_metrics(res, snap, cfg)
    m["run"] = {"window": window, "agent": agent_name, "model": model, "seed": seed, "temperature": temperature,
                "agent_args": agent_args or {}, "tag": tag,
                "days": len(days), "wall_s": round(time.time() - t0, 1),
                "parse_failures": getattr(agent, "failures", 0)}
    if llm:
        m["usage"] = {**llm.usage, "usd": llm.cost_usd(), "usd_billed": llm.cost_usd(billed=True)}
        with open(out / "llm_calls.jsonl", "w") as f:
            for row in llm.log:
                f.write(json.dumps(row) + "\n")
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    n = m["net"]
    print(f"== {run_id}: cum={n['cum_return']:+.2%} excess_vs_EW={n['excess_cum_vs_ew_bh']:+.2%} "
          f"sharpe={n['sharpe']:.2f} maxDD={n['max_drawdown']:.2%} turnover={m['trading']['avg_daily_turnover']:.3f} "
          f"IC={m['decision'].get('ic_mean', float('nan')):.3f}  -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--agent", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. an ablation name")
    ap.add_argument("--agent-args", default="{}", help='JSON kwargs for the agent, e.g. \'{"gate": false}\'')
    ap.add_argument("--config", default=None)
    ap.add_argument("--prefetch-workers", type=int, default=6, help="parallel days for agents with a market stage (L3)")
    a = ap.parse_args()
    run(load_config(a.config), a.window, a.agent, a.model, a.seed, a.max_days, a.tag, a.temperature,
        json.loads(a.agent_args), a.prefetch_workers)


if __name__ == "__main__":
    main()
