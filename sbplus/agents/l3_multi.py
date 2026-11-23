"""L3: role-based multi-agent pipeline in the style of TradingAgents (Xiao et al., 2024), re-implemented
inside our harness so it sees exactly the same data as every other framework.

Per day (7 LLM calls; analysts are batched over the whole universe to keep cost comparable):
  1. Fundamentals analyst   -> per-symbol view from fundamentals only
  2. News analyst           -> per-symbol view from news only
  3. Technical analyst      -> per-symbol view from price features only
  4. Bull researcher        -> strongest long case from the three reports
  5. Bear researcher        -> strongest risks / sell case, rebutting the bull
  6. Portfolio manager      -> decisions JSON (same schema as L1)
  7. Risk manager           -> approves or edits the PM's decisions (same schema)
"""
from __future__ import annotations

import json

from ..llm import parse_json
from .baselines import Agent
from .common import render_portfolio, schema, to_decision

ANALYST_SCHEMA = """Return ONE JSON object: {"reports": [{"symbol": "AAPL", "stance": "bullish|neutral|bearish", \
"score": -1.0..1.0, "key_points": "<= 2 short sentences"}]} covering every symbol."""

ROLES = {
    "fundamentals": "You are a fundamentals analyst. Judge each stock ONLY from valuation and financial data "
                    "(P/E, EPS, revenue growth, margins, dividend yield, recency of filings).",
    "news": "You are a news and sentiment analyst. Judge each stock ONLY from its recent news: identify "
            "material events, their likely direction and whether the market has probably already priced them in.",
    "technical": "You are a technical analyst. Judge each stock ONLY from price action: returns over several "
                 "horizons, volatility, distance from recent highs, volume.",
}


class MultiAgent(Agent):
    name = "l3_multi"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, history_days=3, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost, self.hist_n = llm, max_weight, cost_bps, history_days
        self.history: list[str] = []
        self.failures = 0

    def _call(self, role: str, system: str, user: str, day: str) -> str:
        out = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                            role=role, meta={"date": day})
        return out["content"]

    def _inputs(self, view) -> dict[str, str]:
        fk = ["pe_ttm", "eps_ttm", "revenue_yoy", "net_margin", "market_cap_busd", "dividend_yield", "days_since_filing"]
        fund = {s: {k: view.fundamentals(s).get(k) for k in fk} for s in self.universe}
        tech = {s: view.price_features(s) for s in self.universe}
        news = {}
        for s in self.universe:
            items = view.news(s)
            news[s] = [f"[{n['published_utc'][:10]}] {n['title']}" + (f" — {n['summary'][:160]}" if n["summary"] else "")
                       for n in items] or ["(no news)"]
        return {"fundamentals": json.dumps(fund), "technical": json.dumps(tech),
                "news": "\n".join(f"### {s}\n" + "\n".join(f"- {x}" for x in v) for s, v in news.items())}

    def act(self, view, portfolio):
        d = view.asof
        data = self._inputs(view)
        reports = {}
        for role, desc in ROLES.items():
            txt = self._call(f"analyst_{role}", desc + " You only know information dated before today.",
                             f"Date: {d}. Data as of yesterday's close:\n\n{data[role]}\n\n{ANALYST_SCHEMA}", d)
            reports[role] = parse_json(txt).get("reports", [])
        rep_txt = json.dumps(reports, ensure_ascii=False)

        bull = self._call("bull", "You are the bull researcher on an investment committee. Using the analyst reports, "
                                  "make the strongest evidence-based case for the best long opportunities today. Be concise "
                                  "(<= 250 words), cite symbols and evidence.",
                          f"Date: {d}.\nAnalyst reports:\n{rep_txt}", d)
        bear = self._call("bear", "You are the bear researcher on an investment committee. Using the analyst reports, "
                                  "rebut the bull case and identify the biggest risks and positions to cut. Be concise "
                                  "(<= 250 words), cite symbols and evidence.",
                          f"Date: {d}.\nAnalyst reports:\n{rep_txt}\n\nBull case:\n{bull}", d)

        hist = "\n".join(self.history[-self.hist_n:]) or "(none yet)"
        pm_user = (f"Today is {d} (decide before the open).\n\n{render_portfolio(portfolio)}\n\nYour recent decisions:\n{hist}\n\n"
                   f"Analyst reports:\n{rep_txt}\n\nBull researcher:\n{bull}\n\nBear researcher:\n{bear}\n\n"
                   f"{schema(self.max_w, self.cost)}")
        pm_sys = ("You are the portfolio manager of a long-only fund trading 20 large-cap US stocks once per day. "
                  "Weigh the analyst reports and the bull/bear debate and decide today's trades to maximise "
                  "risk-adjusted return over the whole evaluation period.")
        pm_txt = self._call("pm", pm_sys, pm_user, d)
        pm = parse_json(pm_txt)
        if len(pm.get("decisions", []) or []) < len(self.universe) // 2:
            pm = parse_json(self._call("pm_retry", pm_sys, pm_user + "\n\nReturn ONLY the JSON object.", d))

        risk_txt = self._call(
            "risk", "You are the risk manager. Review the portfolio manager's proposed decisions for excessive "
                    "concentration, turnover, or risk given current conditions. Return the FINAL decisions in the same "
                    "JSON schema, changing only what you must (copy unchanged decisions as-is).",
            f"Date: {d}.\n{render_portfolio(portfolio)}\n\nProposed decisions:\n{json.dumps(pm, ensure_ascii=False)}\n\n"
            f"{schema(self.max_w, self.cost)}", d)
        final = parse_json(risk_txt)
        if len(final.get("decisions", []) or []) < len(self.universe) // 2:
            final = pm  # risk manager output unusable -> fall back to PM
            self.failures += int(len(pm.get("decisions", []) or []) < len(self.universe) // 2)

        dec = to_decision(final, self.universe)
        pm_dec = to_decision(pm, self.universe)
        dec["meta"]["risk_changed"] = sorted(s for s in self.universe
                                             if (pm_dec["actions"].get(s), pm_dec["weights"].get(s))
                                             != (dec["actions"].get(s), dec["weights"].get(s)))
        dec["meta"]["analyst_scores"] = {r: {x.get("symbol"): x.get("score") for x in v} for r, v in reports.items()}
        trades = {s: a for s, a in dec.get("actions", {}).items() if a != "HOLD"}
        self.history.append(f"{d}: " + (", ".join(f"{a} {s}->{dec['weights'].get(s)}" for s, a in trades.items())
                                        or "no trades"))
        return dec
