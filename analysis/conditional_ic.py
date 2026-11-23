"""When (if ever) does an agent's signal carry information? Pooled rank correlation between the
signal and the 5-day forward return in excess of the universe average, within event subsets:

  earnings : the stock filed a 10-Q/10-K within the last 5 calendar days (post-earnings window)
  newsy    : the stock had >= 4 news items in the lookback window (vs. <= 1 -> quiet)
  volatile : the equal-weight universe moved > 1.5% (abs) on the previous day
  all      : everything

CIs from a day-block bootstrap. Usage:
    python -m analysis.conditional_ic runs/orig/<run> [more runs...] [--h 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sbplus import load_config
from sbplus.env import Snapshot


def panel(run_dir: Path, snap: Snapshot, cfg: dict, h: int) -> pd.DataFrame:
    dec = pd.read_parquet(run_dir / "decisions.parquet").dropna(subset=["signal"])
    o, c = snap.tr_open, snap.tr_close
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    ew_prev = (c / c.shift(1) - 1)[snap.universe].mean(axis=1)
    rows = []
    for d, g in dec.groupby("date"):
        i = pos[d]
        if i + h >= len(dates):
            continue
        fwd = o.iloc[i + h][snap.universe] / o.iloc[i][snap.universe] - 1
        fwd_x = fwd - fwd.mean()
        v = snap.view(d, cfg["observation"])
        for r in g.itertuples():
            f = v.fundamentals(r.symbol)
            dsf = f.get("days_since_filing")
            rows.append({"date": d, "symbol": r.symbol, "signal": float(r.signal), "fwd_x": float(fwd_x[r.symbol]),
                         "earnings": dsf is not None and dsf <= 5,
                         "n_news": len(v.news(r.symbol, top_k=50)),
                         "mkt_prev_abs": abs(float(ew_prev.iloc[i - 1])) if i > 0 else 0.0})
    return pd.DataFrame(rows)


def boot_corr(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float, int]:
    if len(df) < 20 or df["signal"].nunique() < 3:
        return np.nan, np.nan, np.nan, len(df)
    rho = spearmanr(df["signal"], df["fwd_x"]).statistic
    rng = np.random.default_rng(seed)
    days = df["date"].unique()
    groups = {d: g for d, g in df.groupby("date")}
    bs = []
    for _ in range(n_boot):
        samp = pd.concat([groups[d] for d in rng.choice(days, len(days))])
        if samp["signal"].nunique() > 2:
            bs.append(spearmanr(samp["signal"], samp["fwd_x"]).statistic)
    return float(rho), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--h", type=int, default=5)
    a = ap.parse_args()
    cfg = load_config()
    snaps = {}
    out = []
    for rd in map(Path, a.runs):
        if not (rd / "metrics.json").exists():
            continue
        w = json.loads((rd / "metrics.json").read_text())["run"]["window"]
        snaps.setdefault(w, Snapshot(Path(cfg["paths"]["snapshots"]) / w))
        p = panel(rd, snaps[w], cfg, a.h)
        subsets = {"all": p, "earnings(<=5d)": p[p.earnings], "no_earnings": p[~p.earnings],
                   "newsy(>=4)": p[p.n_news >= 4], "quiet(<=1)": p[p.n_news <= 1],
                   "volatile_mkt": p[p.mkt_prev_abs > 0.015], "calm_mkt": p[p.mkt_prev_abs <= 0.015]}
        for k, sub in subsets.items():
            rho, lo, hi, n = boot_corr(sub)
            out.append({"run": rd.name, "subset": k, "n": n, "rho": rho, "ci_lo": lo, "ci_hi": hi,
                        "sig": "*" if (lo > 0 or hi < 0) else ""})
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(f"Pooled Spearman(signal, {a.h}d forward return in excess of universe mean), day-block bootstrap 95% CI")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
