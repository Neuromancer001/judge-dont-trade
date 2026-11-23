"""Re-score finished runs by replaying their recorded trades through the CURRENT environment
(no LLM calls). Use after an environment fix, or for cost sensitivity:

    python -m sbplus.rescore runs/orig/*            # rewrite nav.parquet + metrics.json in place
    python -m sbplus.rescore runs/orig/* --cost-bps 0 5 20 --no-write   # print sensitivity only
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from . import load_config
from .env import MarketEnv, Snapshot
from .metrics import all_metrics


def replay(run_dir: Path, cfg: dict, snap: Snapshot) -> dict:
    trades = pd.read_parquet(run_dir / "trades.parquet")
    nav_old = pd.read_parquet(run_dir / "nav.parquet")
    dec = pd.read_parquet(run_dir / "decisions.parquet")
    by_day = {d: dict(zip(g.symbol, g.to_w)) for d, g in trades.groupby("date")} if len(trades) else {}
    env = MarketEnv(snap, cfg)
    for d in nav_old["date"]:
        env.step(d, {"weights": by_day.get(d, {})})
    res = env.results()
    res["decisions"] = dec            # keep the agent's original actions/signals
    res["trades"] = trades
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cost-bps", type=float, nargs="*", default=None)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    base = load_config()
    snaps = {}
    rows = []
    for rd in map(Path, a.runs):
        if not (rd / "metrics.json").exists():
            continue
        m_old = json.loads((rd / "metrics.json").read_text())
        w = m_old["run"]["window"]
        snaps.setdefault(w, Snapshot(Path(base["paths"]["snapshots"]) / w))
        for bps in (a.cost_bps or [base["execution"]["cost_bps"]]):
            cfg = copy.deepcopy(base)
            cfg["execution"]["cost_bps"] = bps
            res = replay(rd, cfg, snaps[w])
            m = all_metrics(res, snaps[w], cfg)
            rows.append({"run": rd.name, "cost_bps": bps, "cum": m["net"]["cum_return"],
                         "excess": m["net"]["excess_cum_vs_ew_bh"], "sharpe": m["net"]["sharpe"],
                         "old_cum": m_old["net"]["cum_return"]})
            if not a.no_write and a.cost_bps is None:
                res["nav"].to_parquet(rd / "nav.parquet", index=False)
                for k in ("run", "usage"):
                    if k in m_old:
                        m[k] = m_old[k]
                m["run"]["rescored"] = True
                (rd / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
