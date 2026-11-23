"""Daily trading environment with leak-proof point-in-time data access.

Timeline for decision day t:
    observe  : data with timestamp < t (prices through close of t-1, news published before t,
               filings filed before t)
    execute  : at the OPEN of t, cost_bps per side on traded notional
    mark     : NAV at the CLOSE of t
Accounting uses total-return adjusted prices (dividends reinvested); agents see raw prices.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class PITView:
    """Point-in-time view of the snapshot as of the morning of `asof` (exclusive)."""

    def __init__(self, snap: "Snapshot", asof: str, obs_cfg: dict):
        self.s, self.asof, self.cfg = snap, asof, obs_cfg
        self.max_ts_seen = ""  # audit: latest timestamp returned to the agent

    def history_view(self, past: str) -> "PITView":
        """View as of an EARLIER decision day (for walk-forward research inside the agent).
        Everything it returns is also before `past`, hence before today."""
        assert past < self.asof, f"history_view({past}) must be before {self.asof}"
        return PITView(self.s, past, self.cfg)

    def past_trading_days(self, n: int) -> list[str]:
        """The last n trading days strictly before today (from the price calendar)."""
        cal = self.s.calendar
        i = cal.index(self.asof) if self.asof in cal else len([d for d in cal if d < self.asof])
        return cal[max(0, i - n): i]

    def _audit(self, ts: str):
        assert ts < self.asof, f"LEAK: returned data at {ts} for decision day {self.asof}"
        self.max_ts_seen = max(self.max_ts_seen, ts)

    def price_history(self, symbol: str, n: int | None = None) -> pd.DataFrame:
        n = n or self.cfg["price_history_days"]
        df = self.s.prices_by_sym[symbol]
        df = df[df["date"] < self.asof].tail(n)
        if len(df):
            self._audit(df["date"].iloc[-1])
        return df[["date", "open", "high", "low", "close", "adj_close", "volume"]].reset_index(drop=True)

    def price_features(self, symbol: str) -> dict:
        df = self.s.prices_by_sym[symbol]
        df = df[df["date"] < self.asof].tail(61)
        self._audit(df["date"].iloc[-1])
        tr = df["adj_close"].values
        c = df["close"].values

        def ret(k):
            return round(float(tr[-1] / tr[-1 - k] - 1), 4) if len(tr) > k else None

        dr = np.diff(np.log(tr[-21:]))
        return {
            "last_close": round(float(c[-1]), 2),
            "ret_1d": ret(1), "ret_5d": ret(5), "ret_20d": ret(20), "ret_60d": ret(60),
            "vol_20d_ann": round(float(dr.std(ddof=1) * np.sqrt(252)), 4),
            "dist_from_20d_high": round(float(c[-1] / c[-20:].max() - 1), 4),
            "volume_vs_20d_avg": round(float(df["volume"].iloc[-1] / df["volume"].tail(20).mean()), 2),
            "closes_7d": [round(float(x), 2) for x in c[-7:]],
        }

    def fundamentals(self, symbol: str) -> dict:
        row = self.s.fund_idx.get((self.asof, symbol))
        if row is None:
            return {}
        if row.get("last_filing_date"):
            self._audit(row["last_filing_date"])
        return {k: v for k, v in row.items() if k not in ("date", "symbol")}

    def news(self, symbol: str, lookback_days: int | None = None, top_k: int | None = None) -> list[dict]:
        lb = lookback_days or self.cfg["news_lookback_days"]
        k = top_k or self.cfg["news_top_k"]
        df = self.s.news_by_sym.get(symbol)
        if df is None or not len(df):
            return []
        lo = str((pd.Timestamp(self.asof) - pd.Timedelta(days=lb)).date())
        df = df[(df["pub_date"] >= lo) & (df["pub_date"] < self.asof)].tail(k)
        if len(df):
            self._audit(df["pub_date"].iloc[-1])
        return [{"published_utc": r.published_utc, "title": r.title,
                 "summary": (r.description or "")[:300], "source": r.source}
                for r in df.itertuples()][::-1]


class Snapshot:
    def __init__(self, snap_dir: str | Path):
        d = Path(snap_dir)
        self.manifest = json.loads((d / "manifest.json").read_text())
        self.days: list[str] = self.manifest["trading_days"]
        self.universe: list[str] = self.manifest["universe"]
        p = pd.read_parquet(d / "prices.parquet").sort_values(["symbol", "date"])
        self.calendar: list[str] = sorted(p["date"].unique())
        self.prices = p
        self.prices_by_sym = {s: g.reset_index(drop=True) for s, g in p.groupby("symbol")}
        self.open = p.pivot(index="date", columns="symbol", values="open")
        self.close = p.pivot(index="date", columns="symbol", values="close")
        adj = p.pivot(index="date", columns="symbol", values="adj_factor")
        self.tr_open, self.tr_close = self.open * adj, self.close * adj
        f = pd.read_parquet(d / "fundamentals.parquet")
        f = f.astype(object).where(f.notna(), None)
        self.fund_idx = {(r["date"], r["symbol"]): r for r in f.to_dict("records")}
        self.news_by_sym = {}
        if (d / "news.parquet").exists():
            n = pd.read_parquet(d / "news.parquet")
            if len(n):
                n["pub_date"] = n["published_utc"].str[:10]
                n = n.sort_values("published_utc")
                self.news_by_sym = {s: g.reset_index(drop=True) for s, g in n.groupby("symbol")}

    def view(self, asof: str, obs_cfg: dict) -> PITView:
        return PITView(self, asof, obs_cfg)


@dataclass
class Book:
    cash: float
    shares: dict = field(default_factory=dict)

    def value(self, px: pd.Series) -> float:
        return self.cash + sum(q * px[s] for s, q in self.shares.items())

    def rebalance(self, targets: dict, px: pd.Series, cost_bps: float) -> tuple[float, float]:
        """targets: symbol -> target weight (only symbols to change). Returns (notional, cost).

        Weights refer to the portfolio value AFTER paying this trade's costs, so a fully invested
        target never needs borrowing (solved by fixed-point iteration; converges in ~3 steps)."""
        v = self.value(px)
        c = cost_bps / 1e4
        v_post = v
        for _ in range(4):
            notional = sum(abs(w * v_post / px[s] - self.shares.get(s, 0.0)) * px[s] for s, w in targets.items())
            v_post = v - notional * c
        dq = {s: w * v_post / px[s] - self.shares.get(s, 0.0) for s, w in targets.items()}
        # no borrowing: if buys + costs exceed available cash, scale the buys down proportionally
        flow = sum(q * px[s] for s, q in dq.items())
        cash_after = self.cash - flow - c * sum(abs(q) * px[s] for s, q in dq.items())
        if cash_after < 0:
            buys = sum(q * px[s] for s, q in dq.items() if q > 0)
            if buys > 0:
                scale = max(0.0, (buys + cash_after / (1 + c)) / buys)
                dq = {s: (q * scale if q > 0 else q) for s, q in dq.items()}
        notional = sum(abs(q) * px[s] for s, q in dq.items())
        for s, q in dq.items():
            self.cash -= q * px[s]
            self.shares[s] = self.shares.get(s, 0.0) + q
        cost = notional * c
        self.cash -= cost
        return notional, cost


class MarketEnv:
    def __init__(self, snap: Snapshot, cfg: dict):
        self.s, self.cfg = snap, cfg
        ex = cfg["execution"]
        self.cost_bps, self.max_w = ex["cost_bps"], ex["max_weight"]
        self.net = Book(ex["initial_cash"])
        self.gross = Book(ex["initial_cash"])  # identical trades, zero cost
        self.nav_rows, self.trade_rows, self.decision_rows = [], [], []

    def weights(self, book: Book, px: pd.Series) -> dict:
        v = book.value(px)
        return {s: q * px[s] / v for s, q in book.shares.items() if abs(q) > 1e-12}

    def sanitize(self, raw: dict, cur: dict) -> dict:
        """Clip to [0, max_w]; drop no-op changes; if total > 1, scale the new targets down."""
        tg = {}
        for s, w in (raw or {}).items():
            if s not in self.s.universe or w is None:
                continue
            try:
                w = float(w)
            except (TypeError, ValueError):
                continue
            tg[s] = min(max(w, 0.0), self.max_w)
        final = {**cur, **tg}
        tot = sum(final.values())
        if tot > 1.0:
            fixed = sum(v for s, v in final.items() if s not in tg)
            room = max(1.0 - fixed, 0.0)
            scale = room / max(sum(tg.values()), 1e-12)
            tg = {s: w * scale for s, w in tg.items()}
        return {s: w for s, w in tg.items() if abs(w - cur.get(s, 0.0)) > 1e-4}

    def step(self, day: str, decision: dict):
        po, pc = self.s.tr_open.loc[day], self.s.tr_close.loc[day]
        cur = self.weights(self.net, po)
        tg = self.sanitize(decision.get("weights", {}), cur)
        notional, cost = self.net.rebalance(tg, po, self.cost_bps)
        self.gross.rebalance(tg, po, 0.0)
        nav_net, nav_gross = self.net.value(pc), self.gross.value(pc)
        self.nav_rows.append({"date": day, "nav": nav_net, "nav_gross": nav_gross,
                              "cash": self.net.cash, "turnover": notional / max(self.net.value(po) + cost, 1e-9),
                              "cost": cost})
        for s, w in tg.items():
            self.trade_rows.append({"date": day, "symbol": s, "from_w": cur.get(s, 0.0),
                                    "to_w": w, "price_open": float(self.s.open.at[day, s])})
        sig = decision.get("signals", {}) or {}
        for s in self.s.universe:
            self.decision_rows.append({"date": day, "symbol": s,
                                       "action": (decision.get("actions") or {}).get(s, "HOLD"),
                                       "target_w": tg.get(s), "signal": sig.get(s)})

    def results(self) -> dict[str, pd.DataFrame]:
        return {"nav": pd.DataFrame(self.nav_rows), "trades": pd.DataFrame(self.trade_rows),
                "decisions": pd.DataFrame(self.decision_rows)}
