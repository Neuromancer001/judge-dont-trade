"""L4-E (ours, v3): event-driven "triage -> focus -> rule-based sizing".

Motivation (dev-window analysis):
  * frameworks that score all 20 stocks every day spend most tokens where there is no information;
    their signal is ~0 after removing short-term momentum;
  * the L1 signal was only predictive for stocks inside a post-earnings window (rho ~0.3), and was
    negative on days after large market moves.

Design (per day):
  1. Triage   : rule (10-Q/10-K filed within `earn_days`) + one cheap LLM call over HEADLINES ONLY that
                flags stocks with material, stock-specific new information.
  2. Focus    : one LLM call that sees full data (price, fundamentals, more/longer news) ONLY for the flagged
                stocks and estimates P(outperform the equal-weight universe over the next H days), and whether
                the news is already priced in.
  3. Sizing   : equal weight at `exposure`; flagged stocks get a tilt w = base * (1 + tilt * s), held for H
                trading days then removed; no new tilts the day after a large market move (`freeze_vol`);
                no-trade band.
Ablations (--agent-args): {"llm_triage": false} (rule-only events), {"rule_triage": false} (LLM-only),
{"freeze_vol": null}, {"tilt": 0} (= equal weight with the same machinery).
"""
from __future__ import annotations

import json

import numpy as np

from ..llm import json_items, parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, render_symbol

TRIAGE_ROLE = """## Your role
You are a news triage analyst. From the HEADLINES above, flag the stocks that have MATERIAL, STOCK-SPECIFIC \
new information published in the last few days: earnings results, guidance changes, M&A, major contracts or \
product events, regulatory/legal decisions, management changes, large analyst rating moves. Ignore generic market \
commentary, fund holdings reports, listicles, and news that only mentions the stock in passing.

## Output
ONE JSON object: {"flagged": [{"symbol": "AAPL", "event": "<short type>", "why": "<one short sentence>"}]}
Return an empty list if nothing is material."""

FOCUS_ROLE = """## Your role
You are an equity analyst. The stocks above have fresh, potentially material news. For EACH of them, estimate \
the probability that it OUTPERFORMS the equal-weighted average of the 20-stock universe over the next {h} trading \
days. Consider whether the news is genuinely new and whether the price reaction so far (last 1-5 days) has already \
priced it in. Use probabilities near 0.5 when the effect is unclear.

## Output
ONE JSON object: {{"analysis": [{{"symbol": "AAPL", "p_outperform": 0.0-1.0, "confidence": 0.0-1.0, \
"priced_in": "fully|partly|not", "evidence": "<one short sentence>"}}]}}"""


class EventDrivenAgent(Agent):
    name = "l4_event"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, horizon=5, exposure=0.95,
                 tilt=1.0, band=0.005, earn_days=5, rule_triage=True, llm_triage=True, freeze_vol=0.015,
                 focus_news_k=10, max_focus=8, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.h, self.exposure, self.tilt, self.band = int(horizon), float(exposure), float(tilt), float(band)
        self.earn_days, self.rule_triage, self.llm_triage = int(earn_days), bool(rule_triage), bool(llm_triage)
        self.freeze_vol = freeze_vol
        self.focus_k, self.max_focus = int(focus_news_k), int(max_focus)
        self.active: dict[str, dict] = {}  # symbol -> {"s": score, "left": days remaining, "since": date}
        self.failures = 0

    def _market_move(self, view) -> float:
        r = [view.price_features(s)["ret_1d"] for s in self.universe]
        return float(np.mean([x for x in r if x is not None]))

    def act(self, view, portfolio):
        d = view.asof
        # age existing tilts
        for s in list(self.active):
            self.active[s]["left"] -= 1
            if self.active[s]["left"] <= 0:
                del self.active[s]

        mkt = self._market_move(view)
        frozen = self.freeze_vol is not None and abs(mkt) > float(self.freeze_vol)

        # 1) triage
        flagged: dict[str, str] = {}
        if self.rule_triage:
            for s in self.universe:
                dsf = view.fundamentals(s).get("days_since_filing")
                if dsf is not None and dsf <= self.earn_days:
                    flagged[s] = "periodic filing (earnings window)"
        triage_n = 0
        if self.llm_triage and not frozen:
            heads = []
            for s in self.universe:
                items = view.news(s)
                heads.append(f"### {s}\n" + ("\n".join(f"- [{n['published_utc'][:10]}] {n['title']}" for n in items)
                                            or "- (no news)"))
            user = f"# Trading day {d}\n## Headlines (published before today)\n\n" + "\n".join(heads) + f"\n\n---\n{TRIAGE_ROLE}"
            out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                                role="triage", meta={"date": d})
            for f in json_items(parse_json(out["content"]), "flagged"):
                s = str(f.get("symbol", "")).upper()
                if s in self.universe:
                    flagged.setdefault(s, f"{f.get('event', '')}: {f.get('why', '')}")
            triage_n = len(flagged)
        # do not re-analyse stocks that already carry an active tilt from a recent event
        focus = [s for s in self.universe if s in flagged and s not in self.active][: self.max_focus]

        # 2) focus
        new_scores, evidence = {}, {}
        if focus and not frozen:
            blocks = "\n\n".join(f"{render_symbol(view, s, news_k=self.focus_k)}\ntriage note: {flagged[s]}" for s in focus)
            user = (f"# Trading day {d}\n## Stocks with fresh news (data as of the previous close)\n\n{blocks}\n\n---\n"
                    f"{FOCUS_ROLE.format(h=self.h)}")
            out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                                role="focus", meta={"date": d, "n_focus": len(focus)})
            obj = parse_json(out["content"])
            if not obj.get("analysis"):
                self.failures += 1
            for a in json_items(obj, "analysis"):
                s = str(a.get("symbol", "")).upper()
                if s not in focus:
                    continue
                try:
                    p = float(np.clip(float(a.get("p_outperform", 0.5)), 0, 1))
                    c = float(np.clip(float(a.get("confidence", 0.5)), 0, 1))
                except (TypeError, ValueError):
                    continue
                # map to [-1, 1]: a 0.65 call with full confidence -> +0.6
                sc = float(np.clip((2 * p - 1) * 2 * c, -1, 1))
                new_scores[s] = sc
                evidence[s] = f"{a.get('priced_in', '')} | {str(a.get('evidence', ''))[:150]}"
                self.active[s] = {"s": sc, "left": self.h, "since": d}

        # 3) sizing
        base = self.exposure / len(self.universe)
        tgt = {s: max(0.0, base * (1 + self.tilt * self.active.get(s, {}).get("s", 0.0))) for s in self.universe}
        for _ in range(5):
            tot = sum(tgt.values())
            tgt = {s: min(w * self.exposure / tot, self.max_w) for s, w in tgt.items()} if tot > 0 else tgt
        cur = portfolio["weights"]
        first_day = not cur
        trade = {s: w for s, w in tgt.items() if first_day or abs(w - cur.get(s, 0.0)) > self.band}
        actions = {s: ("BUY" if w > cur.get(s, 0.0) else "SELL") if s in trade else "HOLD" for s, w in tgt.items()}
        signals = {s: self.active.get(s, {}).get("s", 0.0) for s in self.universe}
        return {"weights": trade, "actions": actions, "signals": signals,
                "meta": {"market_move": round(mkt, 4), "frozen": frozen, "flagged": flagged, "n_flagged": triage_n,
                         "focus": focus, "new_scores": new_scores, "evidence": evidence,
                         "active": {s: round(v["s"], 3) for s, v in self.active.items()}}}
