"""L7 (ours): a self-evolving LLM quant research team.

Roles
  Researcher (LLM)   proposes new factor hypotheses and writes them as formulas in a safe DSL, conditioned on
                     the current factor library, what was rejected and why, and the market context.
  Backtester (code)  evaluates each formula on PAST data only, split in time: train (older) / validation
                     (most recent `valid_days` with known outcomes). Daily rank IC vs 5-day relative return.
  Reviewer (rules)   AlphaAgent-style regularisation: accept only if the hypothesis's stated direction is
                     supported in the (long) training period (t >= 1) AND has not reversed in the recent validation
                     period (t >= 0: with 20 stocks x 60 days a significance bar there is unattainable), the factor
                     is not redundant with the library (|corr| < max_corr) and not too complex.
  PM (code)          combines active factors weighted by validation t-stat; shared tilt-around-equal-weight sizing.
  Evolution          every `review_every` days: re-validate the library on the newest data, retire factors whose
                     direction no longer holds (alpha decay), ask the researcher for new ones.

Everything the team sees is dated before the decision day (point-in-time panels).
Ablations (--agent-args): {"reviewer": false} (accept anything that parses: no overfitting guard),
{"evolve": false} (mine once on day 1, never revise).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..factor_dsl import FIELDS, OPS_DOC, FormulaError, build_panels, complexity, evaluate, forward_rel_returns, ic_series
from ..llm import parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, tilt_portfolio

ROLE = """## Your role
You are the lead researcher of a quantitative equity team. The team trades these 20 large-cap US stocks \
long-only, tilting around equal weight; it profits only from ranking stocks correctly on their return over \
the next {h} trading days RELATIVE to the 20-stock average. Propose {k} NEW factor hypotheses that are \
economically motivated and DIFFERENT from the current library. Write each as a formula.

Formula language. Fields (each is a date x stock table; row r uses only information available at the close of r):
{fields}
Operators: {ops}
Examples: rank(eps / close);  -rank(pct_change(close, 5));  rank(margin) - rank(ts_std(ret, 60))

Our reviewer accepts a factor only if its stated direction holds on BOTH an older training period and a recent \
validation period, it is not highly correlated with existing factors, and it is not overly complex. \
Prefer simple, robust ideas over curve fitting.

## Output
ONE JSON object:
{{"proposals": [{{"name": "<short_snake_case>", "hypothesis": "<one sentence: why it should predict relative returns>",
   "formula": "<formula>", "expected_sign": 1 or -1}}]}}
expected_sign = +1 if higher factor values should OUTPERFORM, -1 if they should UNDERPERFORM."""


class QuantTeamAgent(Agent):
    name = "l7_quant_team"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, horizon=5, review_every=5,
                 n_propose=4, valid_days=60, min_t_train=1.0, min_t_valid=0.0, max_corr=0.7, max_complexity=25,
                 max_library=8, exposure=0.95, tilt=1.0, band=0.01, reviewer=True, evolve=True, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.h, self.k, self.n_prop, self.valid_days = int(horizon), int(review_every), int(n_propose), int(valid_days)
        self.min_t_train, self.min_t_valid, self.max_corr = float(min_t_train), float(min_t_valid), float(max_corr)
        self.max_cx, self.max_lib = int(max_complexity), int(max_library)
        self.exposure, self.tilt, self.band = float(exposure), float(tilt), float(band)
        self.use_reviewer, self.evolve = bool(reviewer), bool(evolve)
        self.library: list[dict] = []      # active factors
        self.journal: list[dict] = []      # every proposal with verdict (memory for the researcher)
        self.fund_cache: dict = {}
        self.t = 0
        self.failures = 0

    # ------------------------------------------------------------------ backtesting (past only)
    def _tstat(self, s: pd.Series) -> float:
        s = s.dropna()
        if len(s) < 3 * self.h:
            return float("nan")
        return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s) / self.h)))

    def _split(self, P) -> tuple[list, list, pd.DataFrame]:
        fwd = forward_rel_returns(P, self.h)
        known = [r for r in fwd.index if fwd.loc[r].notna().sum() >= 8]
        valid = known[-self.valid_days:]
        train = known[:-self.valid_days]
        return train, valid, fwd

    def _evaluate(self, formula: str, P, train, valid, fwd) -> dict:
        F = evaluate(formula, P)
        tr, va = ic_series(F, fwd, train), ic_series(F, fwd, valid)
        return {"F": F, "ic_train": float(tr.mean()) if len(tr) else float("nan"), "t_train": self._tstat(tr),
                "ic_valid": float(va.mean()) if len(va) else float("nan"), "t_valid": self._tstat(va),
                "complexity": complexity(formula)}

    def _corr_with_library(self, F: pd.DataFrame, rows) -> float:
        best = 0.0
        for f in self.library:
            c = []
            for r in rows[-40:]:
                a, b = F.loc[r], f["F"].loc[r]
                m = a.notna() & b.notna()
                if m.sum() >= 8:
                    c.append(a[m].rank().corr(b[m].rank()))
            if c:
                best = max(best, abs(float(np.nanmean(c))))
        return best

    # ------------------------------------------------------------------ research loop
    def _revalidate(self, P, train, valid, fwd):
        """Retire factors whose stated direction no longer holds on the newest validation data (decay)."""
        keep = []
        for f in self.library:
            ev = self._evaluate(f["formula"], P, train, valid, fwd)
            f.update({k: ev[k] for k in ("ic_valid", "t_valid")}, F=ev["F"])
            if f["sign"] * ev["t_valid"] < 0:   # direction reversed in the most recent period
                self.journal.append({"date": self._today, "name": f["name"], "formula": f["formula"],
                                     "verdict": f"RETIRED (decayed: validation t {ev['t_valid']:+.2f})"})
            else:
                keep.append(f)
        self.library = keep

    def _propose(self, view):
        lib = "\n".join(f"- {f['name']}: {f['formula']} (sign {f['sign']:+d}; train IC {f['ic_train']:+.3f}, "
                        f"recent IC {f['ic_valid']:+.3f}, t {f['t_valid']:+.2f}) — {f['hypothesis']}"
                        for f in self.library) or "(empty)"
        jr = "\n".join(f"- {j['date']} {j['name']}: {j['formula']} -> {j['verdict']}" for j in self.journal[-12:]) or "(none)"
        pf = {s: view.price_features(s) for s in self.universe}
        ctx = (f"Equal-weight universe: 5-day {np.mean([p['ret_5d'] for p in pf.values()]):+.2%}, "
               f"20-day {np.mean([p['ret_20d'] for p in pf.values()]):+.2%}, "
               f"avg 20-day vol {np.mean([p['vol_20d_ann'] for p in pf.values()]):.1%}.")
        user = (f"# Research meeting on {view.asof}\n\n## Market context (as of the previous close)\n{ctx}\n\n"
                f"## Current factor library (active)\n{lib}\n\n## Recent research journal (latest last)\n{jr}\n\n---\n"
                + ROLE.format(h=self.h, k=self.n_prop, fields="\n".join(f"  {k}: {v}" for k, v in FIELDS.items()),
                              ops=OPS_DOC))
        out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                            role="researcher", meta={"date": view.asof})
        props = parse_json(out["content"]).get("proposals") or []
        if not props:
            self.failures += 1
        return props[: self.n_prop]

    def _review(self, props, P, train, valid, fwd):
        for p in props:
            name = str(p.get("name", "factor"))[:40]
            formula = str(p.get("formula", "")).strip()
            try:
                sign = 1 if int(p.get("expected_sign", 1)) >= 0 else -1
            except (TypeError, ValueError):
                sign = 1
            rec = {"date": self._today, "name": name, "formula": formula}
            try:
                ev = self._evaluate(formula, P, train, valid, fwd)
            except (FormulaError, ValueError, TypeError, KeyError) as e:
                self.journal.append({**rec, "verdict": f"REJECTED (invalid formula: {str(e)[:80]})"})
                continue
            st, sv = sign * ev["t_train"], sign * ev["t_valid"]
            corr = self._corr_with_library(ev["F"], valid)
            stats = (f"train IC {ev['ic_train']:+.3f} (t {ev['t_train']:+.2f}), valid IC {ev['ic_valid']:+.3f} "
                     f"(t {ev['t_valid']:+.2f}), corr {corr:.2f}, complexity {ev['complexity']}")
            reasons = []
            if self.use_reviewer:
                if not np.isfinite(st) or st < self.min_t_train:
                    reasons.append("direction not supported in training period")
                if not np.isfinite(sv) or sv < self.min_t_valid:
                    reasons.append("direction not supported in validation period")
                if corr > self.max_corr:
                    reasons.append("redundant with existing factor")
                if ev["complexity"] > self.max_cx:
                    reasons.append("too complex")
            if reasons:
                self.journal.append({**rec, "verdict": f"REJECTED ({'; '.join(reasons)}) — {stats}"})
                continue
            self.library.append({"name": name, "formula": formula, "sign": sign, "hypothesis": str(p.get("hypothesis", ""))[:200],
                                 "ic_train": ev["ic_train"], "t_train": ev["t_train"], "ic_valid": ev["ic_valid"],
                                 "t_valid": ev["t_valid"], "added": self._today, "F": ev["F"]})
            self.journal.append({**rec, "verdict": f"ACCEPTED — {stats}"})
        # keep the strongest factors by recent (validation) evidence
        self.library.sort(key=lambda f: -(f["sign"] * (f["t_valid"] if np.isfinite(f["t_valid"]) else -9)))
        for f in self.library[self.max_lib:]:
            self.journal.append({"date": self._today, "name": f["name"], "formula": f["formula"], "verdict": "DROPPED (library full)"})
        self.library = self.library[: self.max_lib]

    # ------------------------------------------------------------------ daily
    def act(self, view, portfolio):
        self._today = view.asof
        P = build_panels(view, self.universe, self.fund_cache)
        reviewed = False
        if self.t == 0 or (self.evolve and self.t % self.k == 0):
            train, valid, fwd = self._split(P)
            if self.library:
                self._revalidate(P, train, valid, fwd)
            self._review(self._propose(view), P, train, valid, fwd)
            reviewed = True
        self.t += 1

        last = P["close"].index[-1]  # yesterday's row: everything known before today's open
        score = pd.Series(0.0, index=self.universe)
        wsum = 0.0
        for f in self.library:
            F = evaluate(f["formula"], P)  # recompute on today's panels (new row appended)
            x = F.loc[last].reindex(self.universe)
            if x.notna().sum() < 8:
                continue
            r = x.rank(pct=True) - 0.5
            w = max(float(f["sign"] * f["t_valid"]), 0.0) if np.isfinite(f["t_valid"]) else 0.0
            score = score.add(f["sign"] * w * r.fillna(0.0), fill_value=0.0)
            wsum += w
        if wsum > 0 and score.nunique() > 1:
            rk = score.rank()
            score = (rk - rk.mean()) / ((len(rk) - 1) / 2)
            strength = 1.0
        else:
            score, strength = score * 0.0, 0.0
        trade, actions = tilt_portfolio(score.to_dict(), self.universe, portfolio["weights"], self.exposure,
                                        self.tilt * strength, self.max_w, self.band)
        meta = {"reviewed": reviewed, "library": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items() if k != "F"}
                                                  for f in self.library]}
        if reviewed:
            meta["journal"] = [j for j in self.journal if j["date"] == view.asof]
        return {"weights": trade, "actions": actions, "signals": score.to_dict(), "meta": meta}
