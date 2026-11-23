"""Aggregate all runs of a window into one table (mean ± std over seeds) with bootstrap tests.

    python -m sbplus.report --window orig
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from . import load_config
from .env import Snapshot
from .metrics import daily_returns, ew_buy_and_hold, paired_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(cfg["paths"]["runs"]) / a.window
    rows, rets = [], {}
    for mf in sorted(root.glob("*/metrics.json")):
        m = json.loads(mf.read_text())
        r = m["run"]
        if re.search(r"__d\d+$", mf.parent.name):  # skip truncated pilot runs
            continue
        u = m.get("usage", {})
        name = r["agent"] + (f"[{r['tag']}]" if r.get("tag") else "")
        rows.append({"agent": name, "model": r["model"] or "-", "seed": r["seed"],
                     "cum_ret": m["net"]["cum_return"], "excess_vs_ew": m["net"]["excess_cum_vs_ew_bh"],
                     "sharpe": m["net"]["sharpe"], "sortino": m["net"]["sortino"], "max_dd": m["net"]["max_drawdown"],
                     "gross_cum_ret": m["gross"]["cum_return"], "turnover": m["trading"]["avg_daily_turnover"],
                     "ic1": m["decision"].get("ic1_mean", m["decision"].get("ic_mean")),
                     "ic1_mn": m["decision"].get("icmn1_mean"), "ic5": m["decision"].get("ic5_mean"),
                     "ic5_mn": m["decision"].get("icmn5_mean"), "hit_xs": m["decision"].get("hit_rate_xs"),
                     "p_vs_ew": (m.get("vs_ew_bh_test") or {}).get("p_two_sided"),
                     "tokens_M": (u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)) / 1e6,
                     "usd": u.get("usd")})
        nav = pd.read_parquet(mf.parent / "nav.parquet")
        rets[(name, r["model"] or "-", r["seed"])] = daily_returns(nav, cfg["execution"]["initial_cash"])
    if not rows:
        raise SystemExit(f"no full runs under {root}")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n# Per run\n", df.round(4).to_string(index=False))
    agg = df.groupby(["agent", "model"]).agg(
        n_seeds=("seed", "count"),
        **{f"{c}_mean": (c, "mean") for c in ["cum_ret", "excess_vs_ew", "sharpe", "max_dd", "turnover", "ic1", "ic1_mn", "ic5", "ic5_mn", "tokens_M"]},
        **{f"{c}_std": (c, "std") for c in ["cum_ret", "sharpe"]}).reset_index()
    print("\n# Mean over seeds\n", agg.round(4).to_string(index=False))

    # pooled-over-seeds daily returns vs EW buy-and-hold
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / a.window)
    tests = []
    for (ag, mo), g in df.groupby(["agent", "model"]):
        rs = [rets[(ag, mo, s)] for s in g["seed"]]
        avg = sum(rs) / len(rs)
        b = ew_buy_and_hold(snap, [d for d in snap.days][: len(avg)], cfg["execution"]["cost_bps"])
        b.index = avg.index
        t = paired_test(avg, b)
        tests.append({"agent": ag, "model": mo, **t})
    print("\n# Seed-averaged daily returns vs EW buy-and-hold (stationary bootstrap)\n",
          pd.DataFrame(tests).round(4).to_string(index=False))
    out = root / "_summary"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "per_run.csv", index=False)
    agg.to_csv(out / "by_agent.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "tests_vs_ew.csv", index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
