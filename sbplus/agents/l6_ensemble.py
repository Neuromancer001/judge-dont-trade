"""L6 (ours): specialists coordinated by track record instead of debate.

Three LLM specialists each see ONE information source (fundamentals / news / price) and independently
estimate, for every stock, P(outperform the equal-weight universe over the next H days). There is no
discussion between them. A deterministic coordinator weights each specialist by its own realised,
out-of-sample rank IC (predictions whose H-day outcome is known before today), shrunk toward zero:

    w_k = max(0, (sum of past daily ICs_k) / (n_k + n0))         (last `window` matured days)
    score = rank( sum_k w_k * rank(specialist_k) )
    strength g = clip(max_k w_k / ic_full, 0, 1)   -> tilt around equal weight (shared sizing rules)

Contrast with L3 (coordination by argument): here coordination is by evidence. If no specialist has
shown skill, the fund simply holds equal weight.

Ablation: {"coord": "equal"} gives every specialist weight 1/3 and full strength (no track record).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import daily_ic, forward_returns
from ..llm import json_items, parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, market_prefix, tilt_portfolio

SPECIALISTS = {"fund": ("fund",), "news": ("news",), "price": ("price",)}

ROLE = """## Your role
You are the {name} specialist. Use ONLY the {name} information above. For each stock estimate the probability \
that it OUTPERFORMS the equal-weighted average of these 20 stocks over the next {h} trading days. Be calibrated: \
these are efficiently priced large caps, so stay near 0.5 unless the evidence is specific.

## Output
ONE JSON object: {{"analysis": [{{"symbol": "AAPL", "p_outperform": 0.0-1.0, "confidence": 0.0-1.0}}]}} \
covering every symbol."""


class TrackRecordEnsemble(Agent):
    name = "l6_ensemble"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, horizon=5, exposure=0.95,
                 tilt=1.0, band=0.01, coord="track", window=30, prior_n=10, ic_full=0.05, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.h, self.exposure, self.tilt, self.band = int(horizon), float(exposure), float(tilt), float(band)
        self.coord, self.window, self.n0, self.ic_full = coord, int(window), int(prior_n), float(ic_full)
        self.preds = {k: {} for k in SPECIALISTS}   # specialist -> date -> Series of scores
        self.failures = 0

    def _ask(self, view, k: str) -> pd.Series:
        fields = SPECIALISTS[k]
        names = {"fund": "fundamentals", "news": "news", "price": "price-action"}
        user = f"{market_prefix(view, self.universe, fields=fields)}\n{ROLE.format(name=names[k], h=self.h)}"
        out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                            role=f"spec_{k}", meta={"date": view.asof})
        sc = {}
        for a in json_items(parse_json(out["content"]), "analysis"):
            s = str(a.get("symbol", "")).upper()
            if s not in self.universe:
                continue
            try:
                p = float(np.clip(float(a.get("p_outperform", 0.5)), 0, 1))
                c = float(np.clip(float(a.get("confidence", 0.5)), 0, 1))
            except (TypeError, ValueError):
                continue
            sc[s] = (2 * p - 1) * c
        if len(sc) < len(self.universe) // 2:
            self.failures += 1
        return pd.Series(sc, dtype=float).reindex(self.universe)

    def _weights(self, view) -> tuple[dict, dict]:
        if self.coord == "equal":
            return {k: 1.0 / len(SPECIALISTS) for k in SPECIALISTS}, {}
        dates = sorted(set().union(*[set(v) for v in self.preds.values()]))
        fwd = forward_returns(view, self.universe, dates, self.h)
        w, info = {}, {}
        for k, by_date in self.preds.items():
            ics = [daily_ic(by_date[d], fwd[d] - fwd[d].mean()) for d in sorted(by_date) if d in fwd]
            ics = [x for x in ics if np.isfinite(x)][-self.window:]
            w[k] = max(0.0, sum(ics) / (len(ics) + self.n0))
            info[k] = {"n": len(ics), "mean_ic": round(float(np.mean(ics)), 3) if ics else None}
        return w, info

    def act(self, view, portfolio):
        d = view.asof
        today = {k: self._ask(view, k) for k in SPECIALISTS}
        for k, s in today.items():
            self.preds[k][d] = s
        w, info = self._weights(view)
        ranks = {k: (s.rank() - s.rank().mean()) / max((s.notna().sum() - 1) / 2, 1) for k, s in today.items()}
        tot = sum(w.values())
        if tot <= 0:
            combo, g = pd.Series(0.0, index=self.universe), 0.0
        else:
            combo = sum(w[k] * ranks[k].fillna(0.0) for k in SPECIALISTS) / tot
            r = combo.rank()
            combo = (r - r.mean()) / ((len(r) - 1) / 2) if combo.nunique() > 1 else combo * 0
            g = 1.0 if self.coord == "equal" else float(np.clip(max(w.values()) / self.ic_full, 0, 1))
        trade, actions = tilt_portfolio(combo.to_dict(), self.universe, portfolio["weights"], self.exposure,
                                        self.tilt * g, self.max_w, self.band)
        return {"weights": trade, "actions": actions, "signals": combo.to_dict(),
                "meta": {"spec_weights": {k: round(v, 4) for k, v in w.items()}, "strength": round(g, 3),
                         "track": info,
                         "spec_scores": {k: {s: (None if pd.isna(x) else round(float(x), 3)) for s, x in v.items()}
                                         for k, v in today.items()}}}
