"""Sanity tests for StockBench+: no look-ahead, correct accounting.  Run: .venv/bin/python -m pytest -q tests"""
from pathlib import Path

import numpy as np
import pytest

from sbplus import load_config
from sbplus.agents.baselines import EqualWeightBH
from sbplus.env import MarketEnv, Snapshot
from sbplus.metrics import daily_returns, ew_buy_and_hold

CFG = load_config()
SNAP_DIR = Path(CFG["paths"]["snapshots"]) / "orig"
pytestmark = pytest.mark.skipif(not (SNAP_DIR / "manifest.json").exists(), reason="build the orig snapshot first")


@pytest.fixture(scope="module")
def snap():
    return Snapshot(SNAP_DIR)


def test_no_lookahead_any_accessor(snap):
    for day in snap.days[::7]:
        v = snap.view(day, CFG["observation"])
        for s in snap.universe:
            v.price_features(s), v.price_history(s), v.fundamentals(s), v.news(s, lookback_days=30, top_k=100)
        assert v.max_ts_seen < day


def test_fundamentals_only_from_past_filings(snap):
    for (d, s), row in snap.fund_idx.items():
        if row.get("last_filing_date"):
            assert row["last_filing_date"] < d


def test_ew_bh_matches_analytic(snap):
    cfg = {**CFG, "execution": {**CFG["execution"], "cost_bps": 0.0}}
    env, ag = MarketEnv(snap, cfg), EqualWeightBH(snap.universe)
    for d in snap.days:
        env.step(d, ag.act(None, {}))
    r = daily_returns(env.results()["nav"], cfg["execution"]["initial_cash"])
    b = ew_buy_and_hold(snap, snap.days, 0.0)
    assert np.allclose(r.values, b.values, atol=1e-10)


def test_costs_are_charged(snap):
    env = MarketEnv(snap, CFG)
    env.step(snap.days[0], {"weights": {"AAPL": 0.2}})
    row = env.nav_rows[0]
    assert row["cost"] == pytest.approx(0.2 * CFG["execution"]["initial_cash"] * CFG["execution"]["cost_bps"] / 1e4, rel=1e-3)
    assert row["nav"] < row["nav_gross"]


def test_weight_caps(snap):
    env = MarketEnv(snap, CFG)
    tg = env.sanitize({s: 0.9 for s in snap.universe}, {})
    assert max(tg.values()) <= CFG["execution"]["max_weight"] + 1e-12
    assert sum(tg.values()) <= 1.0 + 1e-9


def test_no_leverage_when_fully_invested(snap):
    env = MarketEnv(snap, CFG)
    for d in snap.days[:3]:
        env.step(d, {"weights": {s: 1 / len(snap.universe) for s in snap.universe}})
        assert env.net.cash >= -1e-6 * env.net.value(snap.tr_open.loc[d])
