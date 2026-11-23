"""Offline market-neutral long-short evaluation of saved agent signals (no LLM calls).

On every k-th decision day d (at the open), weights are set from the agent's signal of that morning:
  rank  : w_i proportional to the centred cross-sectional rank, scaled to 100% long / 100% short
  top5  : +20% in each of the 5 highest-ranked stocks, -20% in each of the 5 lowest
Held until the next rebalance (daily open->open total returns, weights reset daily to target = a
constant-mix approximation). Costs: `cost_bps` per side on traded notional at each rebalance, plus a
borrow fee on the short book (`borrow_bps` per year).

    python -m analysis.longshort [--k 5] [--cost-bps 10] [--borrow-bps 50]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sbplus import load_config
from sbplus.env import Snapshot
from sbplus.metrics import stationary_bootstrap

RUNS = {
    "random (seed 0)": "b0_random__none__s0",
    "momentum 20d": "b0_momentum__none__s0",
    "factor value": "b0_factor_tilt__none__s0__value",
    "factor multi": "b0_factor_tilt__none__s0__multi",
    "L1 single-call": "l1_single__deepseek-chat__s0",
    "L2 ReAct": "l2_react__deepseek-chat__s0",
    "L3 multi-agent": "l3_multi__deepseek-chat__s0",
    "L4 analyst+rules": "l4_ours__deepseek-chat__s0",
    "LLM fundamentals-only": "l4_ours__deepseek-chat__s0__info_fund",
    "L5 strategist": "l5_strategist__deepseek-chat__s0",
    "L6 track-record": "l6_ensemble__deepseek-chat__s0",
    "L6 equal": "l6_ensemble__deepseek-chat__s0__equal",
    "L7 quant team": "l7_quant_team__deepseek-chat__s0",
}


def target_weights(sig: pd.Series, scheme: str) -> pd.Series:
    s = sig.dropna()
    if s.nunique() < 3:
        return pd.Series(dtype=float)
    if scheme == "rank":
        r = s.rank() - s.rank().mean()
        return r / r.abs().sum() * 2.0          # 100% long + 100% short
    order = s.sort_values()
    w = pd.Series(0.0, index=s.index)
    w[order.index[-5:]] = 0.2
    w[order.index[:5]] = -0.2
    return w


def backtest(dec: pd.DataFrame, snap: Snapshot, k: int, scheme: str, cost_bps: float, borrow_bps: float) -> pd.Series:
    o = snap.tr_open[snap.universe]
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    days = [d for d in snap.days if pos[d] + 1 < len(dates)]
    sig = {d: g.set_index("symbol")["signal"].astype(float) for d, g in dec.groupby("date")}
    w = pd.Series(0.0, index=snap.universe)
    rets = {}
    for j, d in enumerate(days):
        cost = 0.0
        if j % k == 0 and d in sig:
            new = target_weights(sig[d], scheme).reindex(snap.universe).fillna(0.0)
            if new.abs().sum() > 0:
                cost = (new - w).abs().sum() * cost_bps / 1e4
                w = new
        i = pos[d]
        r = o.iloc[i + 1] / o.iloc[i] - 1
        short = -w[w < 0].sum()
        rets[d] = float((w * r).sum()) - cost - short * borrow_bps / 1e4 / 252
    return pd.Series(rets)


def stats(r: pd.Series) -> dict:
    sd = r.std(ddof=1)
    bs = stationary_bootstrap(r.values, n_boot=3000, mean_block=5)
    return {"cum": float((1 + r).prod() - 1), "ann_ret": float(r.mean() * 252), "ann_vol": float(sd * np.sqrt(252)),
            "sharpe": float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "t": float(r.mean() / (sd / np.sqrt(len(r)))) if sd > 0 else np.nan,
            "p_boot": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), "days": int(len(r))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--scheme", default="rank", choices=["rank", "top5"])
    ap.add_argument("--cost-bps", type=float, default=10)
    ap.add_argument("--borrow-bps", type=float, default=50)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    rows, series = [], {}
    for w in ("orig", "fresh"):
        snap = Snapshot(Path(cfg["paths"]["snapshots"]) / w)
        for name, run in RUNS.items():
            p = Path(cfg["paths"]["runs"]) / w / run / "decisions.parquet"
            if not p.exists():
                continue
            r = backtest(pd.read_parquet(p), snap, a.k, a.scheme, a.cost_bps, a.borrow_bps)
            series[(name, w)] = r
            rows.append({"name": name, "window": w, **stats(r)})
    for name in RUNS:
        parts = [series[(name, w)] for w in ("orig", "fresh") if (name, w) in series]
        if len(parts) == 2:
            rows.append({"name": name, "window": "pooled", **stats(pd.concat(parts))})
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["runs"]) / f"longshort_{a.scheme}_k{a.k}_c{int(a.cost_bps)}.csv"
    df.to_csv(out, index=False)
    if not a.quiet:
        pd.set_option("display.width", 220)
        piv = df.pivot(index="name", columns="window", values=["cum", "sharpe", "t"]).reindex(list(RUNS))
        print(f"Long-short ({a.scheme}, rebalance every {a.k}d, cost {a.cost_bps}bps/side, borrow {a.borrow_bps}bps/yr)")
        print(piv.round(3).to_string())
        pooled = df[df.window == "pooled"].set_index("name").reindex(list(RUNS))
        print("\npooled: ann_ret / sharpe / t / bootstrap p")
        print(pooled[["ann_ret", "sharpe", "t", "p_boot", "days"]].round(3).to_string())
        print(f"-> {out}")


if __name__ == "__main__":
    main()
