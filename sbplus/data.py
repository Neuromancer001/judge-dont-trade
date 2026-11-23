"""Point-in-time data sources and frozen snapshot builder.

Every field the agent sees on decision day t must be knowable before the open of t:
  * prices      : OHLCV up to close of t-1 (Yahoo; split-adjusted raw prices are shown,
                  total-return adjusted prices are used only for accounting)
  * fundamentals: SEC EDGAR XBRL facts with filing date < t (TTM computed from quarters)
  * dividends   : ex-dividend dates < t
  * news        : published (UTC date) < t
"""
from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

SEC_HEADERS = {"User-Agent": "StockBenchPlus academic-research contact@example.org"}
SEC_TICKER_MAP = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenuesNetOfInterestExpense",
    "SalesRevenueNet",
]


# --------------------------------------------------------------------------- prices
def fetch_prices(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(symbols, start=start, end=end, auto_adjust=False, progress=False,
                      group_by="ticker", threads=True)
    rows = []
    for s in symbols:
        df = raw[s].dropna(how="all").copy()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        df["symbol"] = s
        df.index.name = "date"
        rows.append(df.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    # total-return adjustment factor (dividends); applied to open as well for accounting
    out["adj_factor"] = out["adj_close"] / out["close"]
    return out[["date", "symbol", "open", "high", "low", "close", "adj_close", "adj_factor", "volume"]]


def fetch_dividends(symbols: list[str]) -> pd.DataFrame:
    import yfinance as yf

    rows = []
    for s in symbols:
        d = yf.Ticker(s).dividends
        for ts, amt in d.items():
            rows.append({"symbol": s, "ex_date": pd.Timestamp(ts).strftime("%Y-%m-%d"), "amount": float(amt)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- SEC fundamentals
def _sec_get(client: httpx.Client, url: str) -> dict:
    for attempt in range(4):
        r = client.get(url, headers=SEC_HEADERS, timeout=60)
        if r.status_code == 200:
            time.sleep(0.15)  # stay well below SEC's 10 req/s limit
            return r.json()
        time.sleep(1.5 * (attempt + 1))
    r.raise_for_status()
    return {}


def fetch_sec_facts(symbols: list[str], cache_dir: Path) -> dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    with httpx.Client() as client:
        tick = None
        for s in symbols:
            fp = cache_dir / f"{s}.json"
            if fp.exists():
                out[s] = json.loads(fp.read_text())
                continue
            if tick is None:
                tick = {v["ticker"]: v["cik_str"] for v in _sec_get(client, SEC_TICKER_MAP).values()}
            facts = _sec_get(client, SEC_FACTS.format(cik=int(tick[s])))
            fp.write_text(json.dumps(facts))
            out[s] = facts
    return out


def _entries(facts: dict, tags: list[str], unit: str, taxonomy: str = "us-gaap") -> list[dict]:
    """Union of duration facts across tags; earlier tags win for the same period.
    For each (start, end) keep the EARLIEST filing: the value first known to the market."""
    seen: dict[tuple, dict] = {}
    for tag in tags:
        units = facts.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {})
        for e in units.get(unit, []):
            key = (e.get("start"), e["end"])
            prev = seen.get(key)
            if prev is None or (prev["_tag"] == tag and e["filed"] < prev["filed"]):
                seen[key] = {**e, "_tag": tag}
    return list(seen.values())


def _quarters(entries: list[dict]) -> pd.DataFrame:
    """3-month values; Q4 derived as FY - (Q1+Q2+Q3), visible from the 10-K filing date."""
    def dur(e):
        return (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days

    q = [e for e in entries if e.get("start") and 80 <= dur(e) <= 100]
    fy = [e for e in entries if e.get("start") and 350 <= dur(e) <= 380]
    rows = [{"start": e["start"], "end": e["end"], "val": e["val"], "filed": e["filed"]} for e in q]
    # Always derive Q4 from the 10-K: some filers only report a standalone Q4 value much later
    # (e.g. as a comparative in the next year's filing); earliest-filed wins below.
    for f in fy:
        inside = [e for e in q if e["start"] >= str((pd.Timestamp(f["start"]) - timedelta(days=7)).date())
                  and e["end"] < f["end"]]
        if len(inside) == 3:
            rows.append({"start": max(e["end"] for e in inside), "end": f["end"],
                         "val": f["val"] - sum(e["val"] for e in inside), "filed": f["filed"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["end", "filed"]).drop_duplicates("end", keep="first").reset_index(drop=True)


def _ttm(q: pd.DataFrame, asof: str, offset: int = 0) -> tuple[float | None, str | None]:
    """Trailing-4-quarter sum using only quarters filed before `asof`.
    offset=4 gives the TTM one year earlier (for YoY growth)."""
    if q.empty:
        return None, None
    known = q[q["filed"] < asof].sort_values("end")
    if len(known) < 4 + offset:
        return None, None
    last4 = known.iloc[len(known) - 4 - offset: len(known) - offset]
    span = (pd.Timestamp(last4["end"].iloc[-1]) - pd.Timestamp(last4["start"].iloc[0])).days
    if not 330 <= span <= 400:
        return None, None
    return float(last4["val"].sum()), str(known["filed"].max())


def fundamentals_asof(facts: dict, divs: pd.DataFrame, close_prev: float, asof: str) -> dict:
    eps_q = _quarters(_entries(facts, ["EarningsPerShareDiluted", "EarningsPerShareBasic"], "USD/shares"))
    rev_q = _quarters(_entries(facts, REVENUE_TAGS, "USD"))
    ni_q = _quarters(_entries(facts, ["NetIncomeLoss"], "USD"))

    eps, last_filed = _ttm(eps_q, asof)
    rev, _ = _ttm(rev_q, asof)
    rev_prev, _ = _ttm(rev_q, asof, offset=4)
    ni, _ = _ttm(ni_q, asof)

    shares = None
    sh = facts.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
    stale = str((pd.Timestamp(asof) - timedelta(days=400)).date())
    sh = [e for e in sh if e["filed"] < asof and e["end"] >= stale]  # multi-class filers stop reporting this
    if sh:
        shares = float(max(sh, key=lambda e: (e["filed"], e["end"]))["val"])

    eps_source = "reported_diluted"
    if eps is None and ni is not None and shares:
        # e.g. Visa reports EPS only per share class (dimensional facts) -> approximate
        eps, eps_source = ni / shares, "net_income/shares_outstanding"
        last_filed = last_filed or _ttm(ni_q, asof)[1]
    elif eps is None:
        eps_source = None

    lo = str((pd.Timestamp(asof) - timedelta(days=365)).date())
    d = divs[(divs["ex_date"] < asof) & (divs["ex_date"] >= lo)] if len(divs) else divs
    div_ttm = float(d["amount"].sum()) if len(d) else 0.0

    def r(x, n=4):
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(x, n)

    return {
        "eps_ttm": r(eps),
        "eps_source": eps_source,
        "pe_ttm": r(close_prev / eps, 2) if eps and eps > 0 else None,
        "revenue_ttm_busd": r(rev / 1e9, 2) if rev else None,
        "revenue_yoy": r(rev / rev_prev - 1) if rev and rev_prev else None,
        "net_margin": r(ni / rev) if ni is not None and rev else None,
        "market_cap_busd": r(shares * close_prev / 1e9, 1) if shares else None,
        "dividend_yield": r(div_ttm / close_prev) if close_prev else None,
        "last_filing_date": last_filed,
        "days_since_filing": (pd.Timestamp(asof) - pd.Timestamp(last_filed)).days if last_filed else None,
    }


# --------------------------------------------------------------------------- news
def load_upstream_news(news_dir: Path, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    rows = []
    for s in symbols:
        for fp in sorted((news_dir / s).glob("*.json")):
            d = fp.stem[:10]
            if not (start <= d <= end):
                continue
            for it in json.loads(fp.read_text()).get("items", []):
                rows.append({"symbol": s, "published_utc": it["published_utc"], "title": it.get("title", ""),
                             "description": it.get("description", ""), "source": it.get("source", "")})
    return pd.DataFrame(rows)


def fetch_finnhub_news(symbols: list[str], start: str, end: str, api_key: str, cache_dir: Path) -> pd.DataFrame:
    """Finnhub /company-news, fetched in 7-day chunks (the endpoint truncates long ranges)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with httpx.Client(base_url="https://finnhub.io/api/v1", timeout=30) as client:
        for s in symbols:
            d0 = pd.Timestamp(start)
            while d0 <= pd.Timestamp(end):
                d1 = min(d0 + timedelta(days=6), pd.Timestamp(end))
                fp = cache_dir / f"{s}_{d0.date()}_{d1.date()}.json"
                if fp.exists():
                    items = json.loads(fp.read_text())
                else:
                    for attempt in range(6):
                        try:
                            r = client.get("/company-news", params={"symbol": s, "from": str(d0.date()),
                                                                    "to": str(d1.date()), "token": api_key})
                        except httpx.TransportError:  # dropped connections happen on the free tier
                            time.sleep(5 * (attempt + 1))
                            continue
                        if r.status_code in (429, 500, 502, 503, 504):
                            time.sleep(10 * (attempt + 1))
                            continue
                        r.raise_for_status()
                        break
                    else:
                        raise RuntimeError(f"Finnhub failed repeatedly for {s} {d0.date()}..{d1.date()}")
                    items = r.json()
                    fp.write_text(json.dumps(items))
                    time.sleep(1.1)  # free tier: 60 calls/min
                for it in items:
                    ts = datetime.fromtimestamp(it["datetime"], tz=timezone.utc)
                    rows.append({"symbol": s, "published_utc": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "title": it.get("headline", ""), "description": it.get("summary", ""),
                                 "source": it.get("source", "")})
                d0 = d1 + timedelta(days=1)
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["symbol", "published_utc", "title"]) if len(df) else df


# --------------------------------------------------------------------------- snapshot builder
def build_snapshot(cfg: dict, window: str, skip_news: bool = False) -> Path:
    w = cfg["windows"][window]
    syms = cfg["universe"]
    out = Path(cfg["paths"]["snapshots"]) / window
    raw = Path(cfg["paths"]["snapshots"]) / "_raw"
    out.mkdir(parents=True, exist_ok=True)

    # prices: 1y warmup (TTM dividends, long features) + 10 days after end (next-open for last decision)
    p_start = str((pd.Timestamp(w["start"]) - timedelta(days=400)).date())
    p_end = str((pd.Timestamp(w["end"]) + timedelta(days=12)).date())
    prices = fetch_prices(syms + [cfg["benchmark_etf"]], p_start, p_end)
    prices.to_parquet(out / "prices.parquet", index=False)

    cal = sorted(prices.loc[prices["symbol"] == cfg["benchmark_etf"], "date"].unique())
    days = [d for d in cal if w["start"] <= d <= w["end"]]
    missing = {s: int(len(days) - prices[(prices.symbol == s) & prices.date.isin(days)].shape[0]) for s in syms}

    # fundamentals, precomputed per decision day
    facts = fetch_sec_facts(syms, raw / "sec")
    divs = fetch_dividends(syms)
    divs.to_parquet(out / "dividends.parquet", index=False)
    close = prices.pivot(index="date", columns="symbol", values="close")
    frows = []
    for d in days:
        prev = close.index[close.index < d][-1]
        for s in syms:
            frows.append({"date": d, "symbol": s,
                          **fundamentals_asof(facts[s], divs[divs.symbol == s], float(close.at[prev, s]), d)})
    fund = pd.DataFrame(frows)
    fund.to_parquet(out / "fundamentals.parquet", index=False)

    # news
    news_rows = 0
    lb = cfg["observation"]["news_lookback_days"]
    n_start = str((pd.Timestamp(w["start"]) - timedelta(days=lb + 1)).date())
    if not skip_news:
        if w["news_source"] == "upstream_cache":
            news = load_upstream_news(Path(cfg["paths"]["upstream_news"]), syms, n_start, w["end"])
        else:
            key = os.environ.get("FINNHUB_API_KEY")
            if not key:
                raise SystemExit("FINNHUB_API_KEY not set: needed for news in window '%s' (or pass --skip-news)" % window)
            news = fetch_finnhub_news(syms, n_start, w["end"], key, raw / "finnhub")
        news.to_parquet(out / "news.parquet", index=False)
        news_rows = len(news)

    manifest = {
        "window": window, **w, "n_trading_days": len(days), "trading_days": days,
        "universe": syms, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {"prices": "Yahoo Finance (yfinance)", "fundamentals": "SEC EDGAR XBRL companyfacts",
                    "dividends": "Yahoo Finance", "news": None if skip_news else w["news_source"]},
        "coverage": {
            "missing_price_days": missing,
            "fundamentals_null_rate": {c: round(float(fund[c].isna().mean()), 3)
                                       for c in fund.columns if c not in ("date", "symbol")},
            "news_items": news_rows,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def add_fundamentals_warmup(cfg: dict, window: str, n_days: int = 80) -> int:
    """Append point-in-time fundamentals for the `n_days` trading days BEFORE the window start, using
    the cached SEC facts and the snapshot's own prices/dividends (no re-download, decision-day rows
    are untouched). Needed by agents that study feature performance on past data (walk-forward)."""
    out = Path(cfg["paths"]["snapshots"]) / window
    raw = Path(cfg["paths"]["snapshots"]) / "_raw"
    syms = cfg["universe"]
    w = cfg["windows"][window]
    prices = pd.read_parquet(out / "prices.parquet")
    divs = pd.read_parquet(out / "dividends.parquet")
    fund = pd.read_parquet(out / "fundamentals.parquet")
    cal = sorted(prices.loc[prices["symbol"] == cfg["benchmark_etf"], "date"].unique())
    pre = [d for d in cal if d < w["start"]][-n_days:]
    pre = [d for d in pre if d not in set(fund["date"])]
    facts = fetch_sec_facts(syms, raw / "sec")  # cached
    close = prices.pivot(index="date", columns="symbol", values="close")
    rows = []
    for d in pre:
        prev = close.index[close.index < d][-1]
        for s in syms:
            rows.append({"date": d, "symbol": s,
                         **fundamentals_asof(facts[s], divs[divs.symbol == s], float(close.at[prev, s]), d)})
    if rows:
        fund = pd.concat([pd.DataFrame(rows), fund], ignore_index=True).sort_values(["date", "symbol"])
        fund.to_parquet(out / "fundamentals.parquet", index=False)
        m = json.loads((out / "manifest.json").read_text())
        m["fundamentals_warmup_days"] = len(pre) + m.get("fundamentals_warmup_days", 0)
        (out / "manifest.json").write_text(json.dumps(m, indent=1))
    return len(pre)
