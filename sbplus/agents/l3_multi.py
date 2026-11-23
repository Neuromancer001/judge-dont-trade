"""L3: role-based multi-agent pipeline in the style of TradingAgents (Xiao et al., 2024), re-implemented
inside our harness so it sees exactly the same data as every other framework.

Per day (7 LLM calls; analysts are batched over the whole universe to keep cost comparable):
  1-3. Fundamentals / News / Technical analysts: each sees ONLY its data type, writes per-symbol reports
  4.   Bull researcher   : strongest long case from the reports
  5.   Bear researcher   : rebuts the bull, strongest risks / cuts
  6.   Portfolio manager : decisions JSON (same schema as L1)
  7.   Risk manager      : returns only the decisions it changes (empty list = approve)

Prompt layout is prefix-cache friendly: the committee calls (4-7) share the prefix
[shared system][reports][bull][bear]... and only append their role at the end.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from ..llm import json_items, parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, render_portfolio, schema, to_decision

ANALYST_SCHEMA = """score = relative view over the next 5 trading days vs the equal-weighted average of the 20 stocks \
(+1 strongly outperform, -1 strongly underperform). Return ONE JSON object: {"reports": [{"symbol": "AAPL", "stance": "bullish|neutral|bearish", \
"score": -1.0..1.0, "key_points": "<= 2 short sentences"}]} covering every symbol."""

ANALYST_ROLES = {
    "fundamentals": "You are a fundamentals analyst. Judge each stock ONLY from valuation and financial data "
                    "(P/E, EPS, revenue growth, margins, dividend yield, recency of filings).",
    "news": "You are a news and sentiment analyst. Judge each stock ONLY from its recent news: identify "
            "material events, their likely direction and whether the market has probably already priced them in.",
    "technical": "You are a technical analyst. Judge each stock ONLY from price action: returns over several "
                 "horizons, volatility, distance from recent highs, volume.",
}

BULL = ("You are the bull researcher on the investment committee. Using the analyst reports, make the strongest "
        "evidence-based case for the best long opportunities today. Be concise (<= 250 words), cite symbols and evidence.")
BEAR = ("You are the bear researcher on the investment committee. Rebut the bull case and identify the biggest risks "
        "and positions to cut. Be concise (<= 250 words), cite symbols and evidence.")
PM = ("You are the portfolio manager. Weigh the analyst reports and the bull/bear debate and decide today's trades "
      "to maximise risk-adjusted return over the whole evaluation period.")
RISK = ("You are the risk manager. Review the portfolio manager's proposed decisions for excessive concentration, "
        "turnover or risk given current conditions. Change only what you must.")
RISK_SCHEMA = """Respond with ONE JSON object and nothing else:
{"assessment": "<1-2 sentences>", "changes": [{"symbol": "AAPL", "action": "BUY|SELL|HOLD", "target_weight": 0.0-MAXW, \
"score": -1.0..1.0, "reason": "<short>"}]}
score = relative 5-trading-day view vs the equal-weighted average of the 20 stocks (-1..1).
List ONLY the symbols whose decision you change; an empty list approves the proposal as is."""


class MultiAgent(Agent):
    name = "l3_multi"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, history_days=3, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost, self.hist_n = llm, max_weight, cost_bps, history_days
        self.history: list[str] = []
        self.failures = 0
        self._pre: dict[str, tuple] = {}  # date -> (reports, ctx) from prefetch

    def _call(self, role: str, user: str, day: str) -> str:
        out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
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

    # ------------------------------------------------------------------ market stage (no portfolio input)
    def _market_stage(self, view) -> tuple[dict, str]:
        """Analysts (in parallel) -> bull -> bear. Depends only on the day's market data, so it can be
        computed for many days concurrently (see prefetch). Prompts are identical to the sequential version."""
        d = view.asof
        data = self._inputs(view)

        def analyst(role: str):
            desc = ANALYST_ROLES[role]
            txt = self._call(f"analyst_{role}",
                             f"# Trading day {d}\n## {role.title()} data (as of the previous close)\n\n{data[role]}\n\n---\n"
                             f"## Your role\n{desc}\n\n## Output\n{ANALYST_SCHEMA}", d)
            return role, json_items(parse_json(txt), "reports")

        with ThreadPoolExecutor(max_workers=len(ANALYST_ROLES)) as ex:
            done = dict(ex.map(analyst, list(ANALYST_ROLES)))
        reports = {role: done[role] for role in ANALYST_ROLES}  # fixed order -> identical prompt text

        ctx = f"# Trading day {d}\n## Analyst reports\n{json.dumps(reports, ensure_ascii=False)}\n\n"
        bull = self._call("bull", f"{ctx}---\n## Your role\n{BULL}", d)
        ctx += f"## Bull researcher\n{bull}\n\n"
        bear = self._call("bear", f"{ctx}---\n## Your role\n{BEAR}", d)
        ctx += f"## Bear researcher\n{bear}\n\n"
        return reports, ctx

    def prefetch(self, views: list, workers: int = 6) -> None:
        """Run the market stage for all days concurrently before the sequential portfolio stage."""
        def one(v):
            return v.asof, self._market_stage(v)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for d, res in ex.map(one, views):
                self._pre[d] = res

    # ------------------------------------------------------------------ portfolio stage (sequential)
    def act(self, view, portfolio):
        d = view.asof
        reports, ctx = self._pre.pop(d) if d in self._pre else self._market_stage(view)

        hist = "\n".join(self.history[-self.hist_n:]) or "(none yet)"
        pf_block = f"## Your portfolio\n{render_portfolio(portfolio)}\n\nRecent decisions:\n{hist}\n\n"
        pm_user = f"{ctx}---\n## Your role\n{PM}\n\n{pf_block}## Output\n{schema(self.max_w, self.cost)}"
        pm_txt = self._call("pm", pm_user, d)
        pm = parse_json(pm_txt)
        pm = pm if isinstance(pm, dict) else {"decisions": pm if isinstance(pm, list) else []}
        if len(json_items(pm, "decisions")) < len(self.universe) // 2:
            pm = parse_json(self._call("pm_retry", pm_user + "\n\nReturn ONLY the JSON object.", d))
            pm = pm if isinstance(pm, dict) else {"decisions": pm if isinstance(pm, list) else []}
            self.failures += int(len(json_items(pm, "decisions")) < len(self.universe) // 2)

        risk_user = (f"{ctx}## Portfolio manager's proposal\n{json.dumps(pm, ensure_ascii=False)}\n\n---\n"
                     f"## Your role\n{RISK}\n\n{pf_block}## Output\n{RISK_SCHEMA.replace('MAXW', str(self.max_w))}")
        risk = parse_json(self._call("risk", risk_user, d))
        risk = risk if isinstance(risk, dict) else {"changes": risk if isinstance(risk, list) else []}
        changes = {str(c.get("symbol", "")).upper(): c for c in json_items(risk, "changes")}
        final_list = [changes.pop(str(x.get("symbol", "")).upper(), x) for x in json_items(pm, "decisions")]
        final_list += list(changes.values())  # symbols the PM omitted
        final = {"market_view": pm.get("market_view", ""), "decisions": final_list}

        dec = to_decision(final, self.universe)
        dec["meta"]["risk_changed"] = sorted(str(c.get("symbol", "")).upper() for c in json_items(risk, "changes"))
        dec["meta"]["risk_assessment"] = risk.get("assessment", "")
        dec["meta"]["analyst_scores"] = {r: {x.get("symbol"): x.get("score") for x in v} for r, v in reports.items()}
        trades = {s: a for s, a in dec.get("actions", {}).items() if a != "HOLD"}
        self.history.append(f"{d}: " + (", ".join(f"{a} {s}->{dec['weights'].get(s)}" for s, a in trades.items())
                                        or "no trades"))
        return dec
