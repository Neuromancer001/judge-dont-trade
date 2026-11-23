"""Where does a run's excess return vs equal-weight buy-and-hold come from?

    python -m analysis.attribution runs/orig/l1_single__deepseek-chat__s0

Replays the recorded trades (no LLM calls) to recover daily holdings, then splits the
daily excess return into:
  timing    : (equity exposure - 1) * EW return            -> cost/benefit of holding cash
  selection : sum_i w_i * (r_i - EW return)                -> picking/weighting stocks
  cost      : transaction costs
and reports behavioural statistics of the agent's decisions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sbplus import load_config
from sbplus.env import MarketEnv, Snapshot


def replay(run_dir: Path, cfg: dict, snap: Snapshot):
    nav = pd.read_parquet(run_dir / "nav.parquet")
    trades = pd.read_parquet(run_dir / "trades.parquet")
    by_day = {d: dict(zip(g.symbol, g.to_w)) for d, g in trades.groupby("date")} if len(trades) else {}
    env = MarketEnv(snap, cfg)
    rows = []
    for d in nav["date"]:
        # weights held over the day = after trading at the open, valued at the open
        env.step(d, {"weights": by_day.get(d, {})})
        po = snap.tr_open.loc[d]
        v = env.net.value(po)
        rows.append({"date": d, **{s: q * po[s] / v for s, q in env.net.shares.items()}})
    w = pd.DataFrame(rows).set_index("date").fillna(0.0)
    replay_nav = pd.DataFrame(env.nav_rows)["nav"].values
    assert np.allclose(replay_nav, nav["nav"].values, rtol=1e-6), "replay mismatch"
    return w.reindex(columns=snap.universe, fill_value=0.0), nav


def attribution(run_dir: Path, cfg: dict, snap: Snapshot) -> dict:
    w, nav = replay(run_dir, cfg, snap)
    days = list(w.index)
    # per-stock return on the day, from the open (when weights are set) to the close
    r = (snap.tr_close.loc[days, snap.universe] / snap.tr_open.loc[days, snap.universe] - 1)
    # day-1 EW return is open->close too; afterwards close->close; use same open->close basis for the decomposition
    ew = r.mean(axis=1)
    expo = w.sum(axis=1)
    timing = (expo - 1) * ew
    selection = (w * r.sub(ew, axis=0)).sum(axis=1)
    cost = nav.set_index("date")["cost"] / nav.set_index("date")["nav"].shift(1).fillna(cfg["execution"]["initial_cash"])
    # overnight gap (close t-1 -> open t) on held positions, also split into timing/selection
    prev_close = snap.tr_close.shift(1).loc[days, snap.universe]
    g = snap.tr_open.loc[days, snap.universe] / prev_close - 1
    w_prev = w.shift(1).fillna(0.0)  # positions held overnight = yesterday's holdings
    ew_g = g.mean(axis=1)
    timing += (w_prev.sum(axis=1) - 1) * ew_g * (np.arange(len(days)) > 0)
    selection += (w_prev * g.sub(ew_g, axis=0)).sum(axis=1)
    return {"weights": w, "timing": timing, "selection": selection, "cost": cost, "exposure": expo}


def behaviour(run_dir: Path, snap: Snapshot, cfg: dict, w: pd.DataFrame) -> dict:
    dec = pd.read_parquet(run_dir / "decisions.parquet")
    trades = pd.read_parquet(run_dir / "trades.parquet")
    # features the agent saw (from the same point-in-time view)
    feats = []
    for d in dec["date"].unique():
        v = snap.view(d, cfg["observation"])
        for s in snap.universe:
            f = v.price_features(s)
            feats.append({"date": d, "symbol": s, "ret_1d": f["ret_1d"], "ret_5d": f["ret_5d"], "ret_20d": f["ret_20d"],
                          "n_news": len(v.news(s))})
    df = dec.merge(pd.DataFrame(feats), on=["date", "symbol"])
    df["signal"] = df["signal"].astype(float)
    out = {}
    for k in ["ret_1d", "ret_5d", "ret_20d"]:
        ics = [spearmanr(g["signal"], g[k]).statistic for _, g in df.groupby("date") if g["signal"].nunique() > 1]
        out[f"corr_signal_vs_past_{k}"] = float(np.nanmean(ics))
    # round trips: bought then sold (weight decreased) within 5 trading days
    idx = {d: i for i, d in enumerate(snap.days)}
    flips = 0
    buys = trades[trades.to_w > trades.from_w]
    sells = trades[trades.to_w < trades.from_w]
    for b in buys.itertuples():
        later = sells[(sells.symbol == b.symbol) & sells.date.map(idx).between(idx[b.date] + 1, idx[b.date] + 5)]
        flips += int(len(later) > 0)
    out["buys"] = int(len(buys))
    out["sells"] = int(len(sells))
    out["buy_then_sell_within_5d_frac"] = float(flips / max(len(buys), 1))
    out["action_mix"] = dec["action"].value_counts(normalize=True).round(3).to_dict()
    out["avg_n_positions"] = float((w > 0.005).sum(axis=1).mean())
    out["avg_max_weight"] = float(w.max(axis=1).mean())
    out["avg_exposure"] = float(w.sum(axis=1).mean())
    return out


def main():
    run_dir = Path(sys.argv[1])
    cfg = load_config()
    window = json.loads((run_dir / "metrics.json").read_text())["run"]["window"]
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / window)
    a = attribution(run_dir, cfg, snap)
    tot = {k: float(a[k].sum()) for k in ["timing", "selection", "cost"]}
    m = json.loads((run_dir / "metrics.json").read_text())
    print(f"## {run_dir.name}")
    print(f"excess vs EW-B&H (cum): {m['net']['excess_cum_vs_ew_bh']:+.2%}")
    print("additive decomposition (sum of daily contributions):")
    for k, v in tot.items():
        print(f"  {k:<10} {(-v if k == 'cost' else v):+.2%}")
    print(f"  {'total':<10} {tot['timing'] + tot['selection'] - tot['cost']:+.2%}")
    # by month, to see whether it was concentrated in the April crash/rebound
    mon = pd.DataFrame({k: a[k] for k in ["timing", "selection"]})
    mon["exposure"] = a["exposure"]
    mon.index = pd.to_datetime(mon.index)
    print("\nby month:\n", mon.resample("ME").agg({"timing": "sum", "selection": "sum", "exposure": "mean"}).round(4).to_string())
    print("\nbehaviour:")
    for k, v in behaviour(run_dir, snap, cfg, a["weights"]).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
