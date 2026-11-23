"""Environment / data audit for a window. Prints PASS/WARN/FAIL lines.

    python -m analysis.audit --window orig [--runs runs/orig]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sbplus import load_config
from sbplus.env import Book, Snapshot

UPSTREAM_PARQUET = "stockbench/storage/parquet"


def line(status, name, detail=""):
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    return status


def audit_data(snap: Snapshot, cfg: dict, window: str) -> list[str]:
    out = []
    p = snap.prices
    days = snap.days
    # 1. prices: completeness, positivity, OHLC consistency
    sub = p[p.date.isin(days)]
    bad = sub[(sub[["open", "high", "low", "close"]] <= 0).any(axis=1) | (sub.high < sub[["open", "close"]].max(axis=1) - 1e-6)
              | (sub.low > sub[["open", "close"]].min(axis=1) + 1e-6)]
    out.append(line("PASS" if bad.empty else "FAIL", "OHLC sanity (positive, low<=open/close<=high)", f"{len(bad)} bad rows"))
    # 2. unadjusted split detection: |close/prev_close - 1| > 30%
    c = snap.close[snap.universe]
    jumps = (c / c.shift(1) - 1).abs()
    big = jumps[jumps > 0.30].stack()
    out.append(line("PASS" if big.empty else "WARN", "no >30% close-to-close jumps (unadjusted splits)",
                    ", ".join(f"{d} {s} {v:.0%}" for (d, s), v in big.items()) or "none"))
    # 3. dividends: adj_factor changes only around ex-dates
    divs = pd.read_parquet(Path(cfg["paths"]["snapshots"]) / window / "dividends.parquet")
    af = p.pivot(index="date", columns="symbol", values="adj_factor")[snap.universe]
    chg = (af / af.shift(1) - 1).abs()
    flagged = chg[chg > 1e-4].stack()
    unexplained = []
    for (d, s), v in flagged.items():
        ex = divs[(divs.symbol == s)]["ex_date"].tolist()
        if not any(abs((pd.Timestamp(d) - pd.Timestamp(e)).days) <= 3 for e in ex):
            unexplained.append(f"{d} {s}")
    out.append(line("PASS" if not unexplained else "WARN", "adj_factor changes coincide with dividend ex-dates",
                    f"{len(flagged)} changes, unexplained: {unexplained[:5]}"))
    n_div = divs[(divs.ex_date >= days[0]) & (divs.ex_date <= days[-1])]
    out.append(line("INFO", "dividend ex-dates inside window", str(len(n_div))))
    # 4. cross-source check against upstream Polygon parquet (orig window only)
    up = Path(UPSTREAM_PARQUET)
    if up.exists() and days[0] < "2025-08-01":
        diffs, missing_days = [], set()
        for s in snap.universe:
            files = sorted(glob.glob(str(up / s / "day" / "*.parquet")))
            if not files:
                continue
            u = pd.concat([pd.read_parquet(f) for f in files])
            u["date"] = u["date"].astype(str).str[:10]
            u = u.drop_duplicates("date").set_index("date")
            u = u[(u.index >= days[0]) & (u.index <= days[-1])]
            ours = c[s].loc[days]
            common = u.index.intersection(ours.index)
            missing_days |= set(ours.index) - set(u.index)
            diffs.append(float((u.loc[common, "close"] / ours.loc[common] - 1).abs().max()))
        mx = max(diffs) if diffs else np.nan
        out.append(line("PASS" if mx < 0.01 else "WARN", "close prices match Polygon (upstream StockBench) within 1%",
                        f"max rel diff {mx:.4%}"))
        out.append(line("INFO", "trading days in our calendar but not in upstream data", ", ".join(sorted(missing_days)) or "none"))
    # 5. calendar: every decision day's observation ends exactly at the previous trading day
    cal = sorted(p.loc[p.symbol == cfg["benchmark_etf"], "date"])
    wrong = []
    for d in days:
        prev = cal[cal.index(d) - 1]
        v = snap.view(d, cfg["observation"])
        for s in snap.universe:
            last = v.price_history(s, n=1)["date"].iloc[-1]
            if last != prev:
                wrong.append(f"{d} {s} last={last}")
    out.append(line("PASS" if not wrong else "FAIL", "observation ends at previous trading day for every (day, symbol)",
                    f"{len(wrong)} mismatches {wrong[:3]}"))
    # 6. news strictly before decision day, fundamentals filed before decision day
    viol = 0
    for d in days:
        v = snap.view(d, cfg["observation"])
        for s in snap.universe:
            viol += sum(n["published_utc"][:10] >= d for n in v.news(s, lookback_days=7, top_k=50))
            f = v.fundamentals(s)
            viol += int(bool(f.get("last_filing_date")) and f["last_filing_date"] >= d)
    out.append(line("PASS" if viol == 0 else "FAIL", "no news/filings dated on or after decision day", f"{viol} violations"))
    return out


def audit_runs(snap: Snapshot, cfg: dict, run_glob: str) -> list[str]:
    out = []
    for rd in sorted(glob.glob(run_glob)):
        rd = Path(rd)
        if not (rd / "metrics.json").exists():
            continue
        nav = pd.read_parquet(rd / "nav.parquet")
        trades = pd.read_parquet(rd / "trades.parquet")
        probs = []
        # replay and check that executed weights at the open equal the requested (sanitized) targets
        book = Book(cfg["execution"]["initial_cash"])
        by_day = {d: g for d, g in trades.groupby("date")} if len(trades) else {}
        max_expo, min_cash = 0.0, 1e18
        for d in nav["date"]:
            po = snap.tr_open.loc[d]
            if d in by_day:
                g = by_day[d]
                book.rebalance(dict(zip(g.symbol, g.to_w)), po, cfg["execution"]["cost_bps"])
                v = book.value(po)
                for s, w in zip(g.symbol, g.to_w):
                    got = book.shares.get(s, 0) * po[s] / v
                    if abs(got - w) > 2e-3:
                        probs.append(f"{d} {s} target {w:.4f} got {got:.4f}")
                # trade price recorded = raw open of that day
                if not np.allclose(g.price_open.values, snap.open.loc[d, g.symbol].values):
                    probs.append(f"{d} recorded open price mismatch")
            v = book.value(po)
            max_expo = max(max_expo, sum(q * po[s] for s, q in book.shares.items()) / v)
            min_cash = min(min_cash, book.cash / v)
        ok_nav = np.allclose(nav["nav"].iloc[-1], book.value(snap.tr_close.loc[nav["date"].iloc[-1]]), rtol=1e-6)
        status = "PASS" if (not probs and ok_nav and max_expo <= 1.0 + 0.01) else "FAIL"
        out.append(line(status, f"run {rd.name}",
                        f"replay={'ok' if ok_nav else 'MISMATCH'} max_exposure={max_expo:.3f} min_cash={min_cash:+.4f} "
                        f"trades={len(trades)} issues={probs[:2]}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--runs", default=None, help="glob of run dirs, default runs/<window>/*")
    a = ap.parse_args()
    cfg = load_config()
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / a.window)
    print(f"# Audit: window {a.window} ({snap.days[0]} → {snap.days[-1]}, {len(snap.days)} days)\n## Data")
    r1 = audit_data(snap, cfg, a.window)
    print("## Runs")
    r2 = audit_runs(snap, cfg, a.runs or str(Path(cfg["paths"]["runs"]) / a.window / "*"))
    n_fail = sum(x == "FAIL" for x in r1 + r2)
    print(f"\n{n_fail} FAIL, {sum(x == 'WARN' for x in r1 + r2)} WARN")


if __name__ == "__main__":
    main()
