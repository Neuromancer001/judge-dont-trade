"""L5 (ours): LLM-as-Strategist.

The LLM never trades directly. Every `review_every` trading days it acts as a quantitative strategist:
it reads walk-forward evidence (how each point-in-time feature and its own current strategy predicted
5-day relative returns on PAST data only), its strategy history, and the market context, then writes an
explicit, executable strategy: feature weights, tilt strength and equity exposure. A deterministic
executor applies the strategy every day (score -> rank -> tilt around equal weight).

This moves the LLM from "daily judgement under noise" (L1-L4) to "research and rule design", where
its priors (value, momentum, reversal, quality) and its ability to reason over evidence can help,
and where every decision is inspectable.

Ablations (--agent-args): {"evidence": false} (no backtest stats: priors only),
{"show_history": false} (stateless review: no anchoring on its previous strategies),
{"review_every": 1000} (write once, never revise), {"allow_exposure": false} (exposure fixed at 0.95).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..features import FEATURE_DOCS, FEATURES, FeatureCache, daily_ic, forward_returns, ic_summary
from ..llm import parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, tilt_portfolio

ROLE = """## Your role
You are the quantitative strategist of a long-only fund holding these 20 large-cap US stocks. You do not pick \
trades day by day. Instead, you write the fund's STRATEGY for the next {k} trading days; a program executes it \
every morning:
  1. each feature is ranked across the 20 stocks and mapped to [-1, 1];
  2. score = sum over features of (your weight x feature rank), then re-ranked to [-1, 1];
  3. target weight = base x (1 + tilt x score), base = exposure / 20, capped at {maxw} per stock;
  4. positions are traded only if they move by more than 1 percentage point; each trade costs {cost} bps.
The fund is judged on return relative to holding all 20 stocks in equal weight.

Use the evidence below (computed only from data before today), your knowledge of how such factors behave, \
and the current market context. Prefer robust, simple strategies: noisy evidence from a few weeks can mislead, \
and changing the strategy too often costs money. Weights of 0 switch a feature off.

## Output
ONE JSON object:
{{"rationale": "<= 4 sentences: what the evidence says and why you chose this>",
  "feature_weights": {{"<feature>": -1.0..1.0, ...}},
  "tilt": 0.0..1.5,
  "exposure": {exp_range},
  "expectation": "<one sentence: what you expect this strategy to do next week>"}}"""


class StrategistAgent(Agent):
    name = "l5_strategist"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, horizon=5, review_every=5,
                 lookback=60, evidence=True, allow_exposure=True, band=0.01, show_history=True, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.h, self.k, self.lookback = int(horizon), int(review_every), int(lookback)
        self.evidence, self.allow_exposure, self.band = bool(evidence), bool(allow_exposure), float(band)
        self.show_history = bool(show_history)  # False = stateless review (no anchoring on past strategies)
        self.fc = FeatureCache(universe)
        self.strategy = {"feature_weights": {}, "tilt": 0.0, "exposure": 0.95, "rationale": "(initial: equal weight)"}
        self.history: list[dict] = []   # past strategies with dates
        self.live: list[dict] = []      # {date, score(Series)} actually used, for live evaluation
        self.t = 0
        self.failures = 0

    # ------------------------------------------------------------------ evidence (past data only)
    def _strategy_scores(self, F: pd.DataFrame, weights: dict) -> pd.Series:
        w = pd.Series({f: float(weights.get(f, 0.0)) for f in FEATURES})
        if (w.abs() < 1e-9).all():
            return pd.Series(0.0, index=F.index)
        raw = F[FEATURES].mul(w, axis=1).sum(axis=1)
        if raw.nunique() < 2:
            return pd.Series(0.0, index=F.index)
        r = raw.rank()
        return (r - r.mean()) / ((len(r) - 1) / 2)

    def _evidence(self, view) -> str:
        past = view.past_trading_days(self.lookback + self.h)
        fwd = forward_returns(view, self.universe, past, self.h)
        dates = sorted(fwd)
        per_f = {f: [] for f in FEATURES}
        cur = []
        for d in dates:
            F = self.fc.get(view.history_view(d))
            fx = fwd[d] - fwd[d].mean()
            for f in FEATURES:
                per_f[f].append(daily_ic(F[f], fx))
            cur.append(daily_ic(self._strategy_scores(F, self.strategy["feature_weights"]), fx))
        recent = dates[-20:]
        rows = []
        for f in FEATURES:
            a = ic_summary(per_f[f], self.h)
            b = ic_summary(per_f[f][-len(recent):], self.h)
            rows.append(f"| {f} | {a['ic']} | {a['t']} | {b['ic']} | {FEATURE_DOCS[f]} |")
        cs = ic_summary(cur, self.h)
        # live track record of the strategies actually used (scored once outcomes are known)
        live_ics = [daily_ic(x["score"], fwd[x["date"]] - fwd[x["date"]].mean()) for x in self.live if x["date"] in fwd]
        ls = ic_summary(live_ics, self.h)
        mkt = pd.Series({d: float(fwd[d].mean()) for d in dates})
        return (f"### Evidence: rank IC of each feature vs the next-{self.h}-day return relative to the 20-stock average\n"
                f"(computed over the last {len(dates)} trading days whose outcome is known; IC 0.05 is economically "
                f"meaningful, |t| < 2 is weak evidence)\n\n"
                f"| feature | IC ({len(dates)}d) | t | IC (last {len(recent)}d) | definition |\n|---|---|---|---|---|\n"
                + "\n".join(rows) +
                f"\n\nYour CURRENT strategy evaluated on the same past days: IC {cs['ic']} (t {cs['t']}).\n"
                f"Live track record of your strategies so far (outcomes known): IC {ls['ic']} (t {ls['t']}, n {ls['n']}).\n"
                f"Average 5-day market (equal-weight) return over these days: {mkt.mean():+.2%}; "
                f"latest known 5-day market return: {mkt.iloc[-1]:+.2%}.")

    def _context(self, view) -> str:
        pf = {s: view.price_features(s) for s in self.universe}
        r1 = np.mean([p["ret_1d"] for p in pf.values()])
        r5 = np.mean([p["ret_5d"] for p in pf.values()])
        r20 = np.mean([p["ret_20d"] for p in pf.values()])
        vol = np.mean([p["vol_20d_ann"] for p in pf.values()])
        return (f"### Market context (equal-weight universe, as of the previous close)\n"
                f"1-day {r1:+.2%}, 5-day {r5:+.2%}, 20-day {r20:+.2%}, average 20-day annualised vol {vol:.1%}.")

    def _review(self, view):
        d = view.asof
        hist = "\n".join(f"- {h['date']}: weights {json.dumps({k: v for k, v in h['feature_weights'].items() if abs(v) > 0})}, "
                         f"tilt {h['tilt']}, exposure {h['exposure']}. Rationale: {h['rationale']}"
                         for h in self.history[-3:]) or "(none: this is the first strategy)"
        if not self.show_history:
            hist = "(not shown: design the strategy from the evidence alone)"
        ev = self._evidence(view) if self.evidence else (
            "### Evidence\n(not provided in this configuration: rely on your knowledge)\n\nFeatures:\n"
            + "\n".join(f"- {f}: {FEATURE_DOCS[f]}" for f in FEATURES))
        exp_range = "0.5..1.0" if self.allow_exposure else "0.95 (fixed)"
        user = (f"# Strategy review on {d}\n\n{self._context(view)}\n\n{ev}\n\n### Your previous strategies\n{hist}\n\n---\n"
                + ROLE.format(k=self.k, maxw=self.max_w, cost=self.cost, exp_range=exp_range))
        out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                            role="strategist", meta={"date": d})
        obj = parse_json(out["content"])
        fw = obj.get("feature_weights") or {}
        if not isinstance(fw, dict) or not fw:
            self.failures += 1
            return
        clean = {}
        for f, v in fw.items():
            if f in FEATURES:
                try:
                    clean[f] = float(np.clip(float(v), -1, 1))
                except (TypeError, ValueError):
                    pass
        try:
            tilt = float(np.clip(float(obj.get("tilt", 1.0)), 0, 1.5))
        except (TypeError, ValueError):
            tilt = 1.0
        try:
            expo = float(np.clip(float(obj.get("exposure", 0.95)), 0.5, 1.0)) if self.allow_exposure else 0.95
        except (TypeError, ValueError):
            expo = 0.95
        self.strategy = {"feature_weights": clean, "tilt": tilt, "exposure": expo,
                         "rationale": str(obj.get("rationale", ""))[:600],
                         "expectation": str(obj.get("expectation", ""))[:300]}
        self.history.append({"date": d, **self.strategy})

    # ------------------------------------------------------------------ daily execution
    def act(self, view, portfolio):
        reviewed = False
        if self.t % self.k == 0:
            self._review(view)
            reviewed = True
        self.t += 1
        F = self.fc.get(view)
        score = self._strategy_scores(F, self.strategy["feature_weights"])
        self.live.append({"date": view.asof, "score": score})
        st = self.strategy
        trade, actions = tilt_portfolio(score.to_dict(), self.universe, portfolio["weights"], st["exposure"],
                                        st["tilt"], self.max_w, self.band)
        return {"weights": trade, "actions": actions, "signals": score.to_dict(),
                "meta": {"reviewed": reviewed, "strategy": st if reviewed else None,
                         "active_features": {k: v for k, v in st["feature_weights"].items() if abs(v) > 0},
                         "tilt": st["tilt"], "exposure": st["exposure"]}}
