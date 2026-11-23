"""Point-in-time cross-sectional features and walk-forward evaluation helpers (used by L5/L6).

All functions take a PITView, so everything they see is dated before that view's decision day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATURE_DOCS = {
    "mom_1d": "previous day's return (short-term momentum; negative weight = 1-day reversal)",
    "mom_5d": "5-day return",
    "mom_20d": "20-day (1-month) return",
    "mom_60d": "60-day (3-month) return",
    "low_vol": "minus 20-day realised volatility (higher = calmer stock)",
    "near_high": "distance from 20-day high (0 = at the high, negative = below)",
    "volume_surge": "yesterday's volume / 20-day average volume",
    "earnings_yield": "TTM EPS / price (value; works for negative earnings)",
    "rev_growth": "TTM revenue growth year over year",
    "margin": "TTM net margin (quality / profitability)",
    "div_yield": "TTM dividend yield",
    "size": "log market cap (larger = bigger company)",
    "post_filing": "1 if a 10-Q/10-K was filed in the last 5 days (post-earnings window), else 0",
    "news_count": "number of news items in the last 3 days (attention)",
}
FEATURES = list(FEATURE_DOCS)


def raw_features(view, universe: list[str]) -> pd.DataFrame:
    rows = {}
    for s in universe:
        p = view.price_features(s)
        f = view.fundamentals(s)
        eps, px = f.get("eps_ttm"), p.get("last_close")
        mc = f.get("market_cap_busd")
        dsf = f.get("days_since_filing")
        rows[s] = {
            "mom_1d": p.get("ret_1d"), "mom_5d": p.get("ret_5d"), "mom_20d": p.get("ret_20d"),
            "mom_60d": p.get("ret_60d"),
            "low_vol": -p["vol_20d_ann"] if p.get("vol_20d_ann") is not None else None,
            "near_high": p.get("dist_from_20d_high"), "volume_surge": p.get("volume_vs_20d_avg"),
            "earnings_yield": eps / px if eps is not None and px else None,
            "rev_growth": f.get("revenue_yoy"), "margin": f.get("net_margin"),
            "div_yield": f.get("dividend_yield"),
            "size": float(np.log(mc)) if mc else None,
            "post_filing": float(dsf is not None and dsf <= 5),
            "news_count": float(len(view.news(s, top_k=100))),
        }
    return pd.DataFrame(rows).T.astype(float)


def rank_norm(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Cross-sectional rank -> [-1, 1]; missing -> 0 (neutral)."""
    r = df.rank()
    n = df.notna().sum()
    z = (r - (n + 1) / 2) / ((n - 1) / 2).clip(lower=1)
    return z.fillna(0.0)


class FeatureCache:
    """Memoises rank-normalised features per decision date (dates are always before 'today')."""

    def __init__(self, universe):
        self.universe = universe
        self.cache: dict[str, pd.DataFrame] = {}

    def get(self, view) -> pd.DataFrame:
        if view.asof not in self.cache:
            self.cache[view.asof] = rank_norm(raw_features(view, self.universe))
        return self.cache[view.asof]


def forward_returns(view, universe: list[str], dates: list[str], h: int) -> dict[str, pd.Series]:
    """open(d) -> open(d+h) returns for past dates d whose exit day is still before today.
    Uses only prices visible in `view` (all < view.asof)."""
    opens = pd.DataFrame({s: view.price_history(s, n=400).set_index("date")["open"] for s in universe})
    cal = list(opens.index)
    pos = {d: i for i, d in enumerate(cal)}
    out = {}
    for d in dates:
        i = pos.get(d)
        if i is None or i + h >= len(cal):
            continue
        out[d] = opens.iloc[i + h] / opens.iloc[i] - 1
    return out


def daily_ic(scores: pd.Series, fwd: pd.Series) -> float:
    m = scores.notna() & fwd.notna()
    if m.sum() < 8 or scores[m].nunique() < 3:
        return np.nan
    return float(spearmanr(scores[m], fwd[m]).statistic)


def ic_summary(ics: list[float], h: int = 1) -> dict:
    """Mean daily IC and t-stat; overlapping h-day targets -> effective sample size n/h."""
    v = np.array([x for x in ics if np.isfinite(x)])
    if len(v) < max(3, 2 * h):
        return {"ic": None, "t": None, "n": int(len(v))}
    t = v.mean() / (v.std(ddof=1) / np.sqrt(len(v) / h))
    return {"ic": round(float(v.mean()), 3), "t": round(float(t), 2), "n": int(len(v))}
