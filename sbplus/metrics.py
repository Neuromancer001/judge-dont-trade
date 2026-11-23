"""Portfolio, decision-level and statistical metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ANN = 252


def daily_returns(nav: pd.DataFrame, initial: float, col: str = "nav") -> pd.Series:
    v = nav.set_index("date")[col]
    return pd.concat([pd.Series([initial], index=["_start"]), v]).pct_change().iloc[1:]


def ew_buy_and_hold(snap, days: list[str], cost_bps: float = 0.0) -> pd.Series:
    """Equal weight in every universe stock at the open of day 1, never rebalanced (total return)."""
    o = snap.tr_open.loc[days[0], snap.universe]
    c = snap.tr_close.loc[days, snap.universe]
    nav = (c / o).mean(axis=1) * (1 - cost_bps / 1e4)
    return pd.concat([pd.Series([1.0], index=["_start"]), nav]).pct_change().iloc[1:]


def max_drawdown(r: pd.Series) -> float:
    w = (1 + r).cumprod()
    return float((w / w.cummax() - 1).min())


def portfolio_metrics(r: pd.Series, bench: pd.Series | None = None) -> dict:
    sd = r.std(ddof=1)
    down = r[r < 0]
    dd = np.sqrt((down ** 2).sum() / len(r)) if len(r) else np.nan
    out = {
        "cum_return": float((1 + r).prod() - 1),
        "ann_vol": float(sd * np.sqrt(ANN)),
        "sharpe": float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan,
        "sortino": float(r.mean() / dd * np.sqrt(ANN)) if dd > 0 else np.nan,
        "max_drawdown": max_drawdown(r),
    }
    if bench is not None:
        d = (r - bench.reindex(r.index)).dropna()
        out["excess_cum_vs_ew_bh"] = float((1 + r).prod() - (1 + bench.reindex(r.index)).prod())
        te = d.std(ddof=1)
        out["info_ratio"] = float(d.mean() / te * np.sqrt(ANN)) if te > 0 else np.nan
    return out


def stationary_bootstrap(x: np.ndarray, n_boot: int = 5000, mean_block: int = 5, seed: int = 0) -> np.ndarray:
    """Politis-Romano stationary bootstrap of the mean (handles autocorrelation)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    p = 1.0 / mean_block
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        jumps = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % n
        means[b] = x[idx].mean()
    return means


def paired_test(r_a: pd.Series, r_b: pd.Series, **kw) -> dict:
    """Is mean daily return of A different from B? Bootstrap CI on the annualised difference."""
    d = (r_a - r_b.reindex(r_a.index)).dropna().values
    bs = stationary_bootstrap(d, **kw)
    return {
        "mean_daily_diff_bps": float(d.mean() * 1e4),
        "ann_diff": float(d.mean() * ANN),
        "ci95_ann_diff": [float(np.percentile(bs, 2.5) * ANN), float(np.percentile(bs, 97.5) * ANN)],
        "p_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
    }


def decision_metrics(decisions: pd.DataFrame, snap) -> dict:
    """Signal quality: does the per-(symbol, day) signal predict the open(t)->open(t+1) return?"""
    if decisions.empty or decisions["signal"].isna().all():
        return {}
    o = snap.tr_open
    dates = list(o.index)
    nxt = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}
    df = decisions.dropna(subset=["signal"]).copy()
    df["signal"] = df["signal"].astype(float)
    df["fwd"] = [o.at[nxt[d], s] / o.at[d, s] - 1 if d in nxt else np.nan for d, s in zip(df.date, df.symbol)]
    df = df.dropna(subset=["fwd"])
    df["fwd_xs"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")  # cross-sectional (market-neutral)
    ics = []
    for _, g in df.groupby("date"):
        if g["signal"].nunique() > 1 and len(g) >= 5:
            ics.append(spearmanr(g["signal"], g["fwd"]).statistic)
    ics = np.array([x for x in ics if np.isfinite(x)])
    nz = df[df["signal"] != 0]
    out = {
        "n_signals": int(len(df)),
        "ic_mean": float(ics.mean()) if len(ics) else np.nan,
        "ic_tstat": float(ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))) if len(ics) > 2 else np.nan,
        "ic_days": int(len(ics)),
        "hit_rate_xs": float((np.sign(nz["signal"]) == np.sign(nz["fwd_xs"])).mean()) if len(nz) else np.nan,
    }
    out.update(ic_panel(decisions, snap))
    return out


def _tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def ic_panel(decisions: pd.DataFrame, snap, horizons=(1, 5)) -> dict:
    """Daily cross-sectional Spearman IC for several horizons, raw and momentum-neutral.

    target(h): open(t) -> open(t+h) return.  Momentum-neutral IC: the signal's ranks are first
    regressed on the ranks of the past 1-day and 5-day returns (known before t); the residual's IC
    measures information beyond recent price moves."""
    o, c = snap.tr_open, snap.tr_close
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    df = decisions.dropna(subset=["signal"])
    res = {f"{k}{h}": [] for h in horizons for k in ("ic", "icmn")}
    for d, g in df.groupby("date"):
        i = pos[d]
        s = g.set_index("symbol")["signal"].astype(float)
        if s.nunique() < 3 or len(s) < 10 or i < 6:
            continue
        u = s.index
        r1 = (c.iloc[i - 1][u] / c.iloc[i - 2][u] - 1).rank()
        r5 = (c.iloc[i - 1][u] / c.iloc[i - 6][u] - 1).rank()
        X = np.column_stack([np.ones(len(u)), r1.values, r5.values])
        y = s.rank().values
        resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        for h in horizons:
            if i + h >= len(dates):
                continue
            fwd = o.iloc[i + h][u] / o.iloc[i][u] - 1
            res[f"ic{h}"].append(spearmanr(s.values, fwd.values).statistic)
            res[f"icmn{h}"].append(spearmanr(resid, fwd.values).statistic if np.std(resid) > 1e-9 else np.nan)
    out = {}
    for k, v in res.items():
        v = np.array(v, dtype=float)
        # overlapping h-day targets are autocorrelated: use effective sample size n/h for the t-stat
        h = int(k.lstrip("icmn"))
        v = v[np.isfinite(v)]
        out[f"{k}_mean"] = float(v.mean()) if len(v) else np.nan
        out[f"{k}_t"] = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v) / h))) if len(v) > 2 * h else np.nan
    return out


def trading_metrics(nav: pd.DataFrame, trades: pd.DataFrame, initial: float) -> dict:
    return {
        "avg_daily_turnover": float(nav["turnover"].mean()),
        "total_cost_usd": float(nav["cost"].sum()),
        "cost_drag": float((nav["nav_gross"].iloc[-1] - nav["nav"].iloc[-1]) / initial),
        "n_trades": int(len(trades)),
        "pct_days_traded": float(trades["date"].nunique() / len(nav)) if len(trades) else 0.0,
        "avg_cash_weight": float((nav["cash"] / nav["nav"]).mean()),
    }


def all_metrics(res: dict, snap, cfg: dict) -> dict:
    init = cfg["execution"]["initial_cash"]
    nav = res["nav"]
    r = daily_returns(nav, init, "nav")
    rg = daily_returns(nav, init, "nav_gross")
    bench = ew_buy_and_hold(snap, list(nav["date"]), cfg["execution"]["cost_bps"])
    bench.index = r.index
    m = {"net": portfolio_metrics(r, bench), "gross": portfolio_metrics(rg),
         "trading": trading_metrics(nav, res["trades"], init),
         "decision": decision_metrics(res["decisions"], snap),
         "vs_ew_bh_test": paired_test(r, bench) if len(r) > 10 else None,
         "n_days": int(len(r))}
    return m
