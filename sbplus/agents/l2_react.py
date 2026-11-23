"""L2: ReAct-style tool-using agent.

Starts from the portfolio plus a one-line price summary per stock and must call tools to see
details, news and fundamentals, then calls `submit_decisions`. Same information is reachable as
in L1 (through the same point-in-time view); the difference is that the agent chooses what to read.
"""
from __future__ import annotations

import json

from ..llm import parse_json
from .baselines import Agent
from .common import SHARED_SYSTEM, render_portfolio, to_decision

ROLE = """## Your role
You are the portfolio manager. Your goal is to maximise risk-adjusted return over the whole evaluation period.
Work in a loop: think briefly, call tools to gather the information you need, then call \
submit_decisions exactly once. You have at most {max_steps} tool-calling turns; be selective. \
Each trade costs {cost} bps of traded value. Long-only, per-stock weight in [0, {maxw}], total <= 1."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_price_details",
        "description": "Price features for symbols: last close, 1/5/20/60-day returns, 20d volatility, "
                       "distance from 20d high, volume vs 20d average, last 7 closes.",
        "parameters": {"type": "object", "properties": {
            "symbols": {"type": "array", "items": {"type": "string"}}}, "required": ["symbols"]}}},
    {"type": "function", "function": {
        "name": "get_fundamentals",
        "description": "Point-in-time fundamentals: TTM EPS, P/E, revenue YoY, net margin, market cap, "
                       "dividend yield, days since last filing.",
        "parameters": {"type": "object", "properties": {
            "symbols": {"type": "array", "items": {"type": "string"}}}, "required": ["symbols"]}}},
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Recent news headlines and summaries for one symbol (published before today).",
        "parameters": {"type": "object", "properties": {
            "symbol": {"type": "string"},
            "lookback_days": {"type": "integer", "description": "1-7, default 3"},
            "top_k": {"type": "integer", "description": "1-10, default 5"}}, "required": ["symbol"]}}},
    {"type": "function", "function": {
        "name": "submit_decisions",
        "description": "Submit today's final decisions (call exactly once, at the end). Include every symbol.",
        "parameters": {"type": "object", "properties": {
            "market_view": {"type": "string"},
            "decisions": {"type": "array", "items": {"type": "object", "properties": {
                "symbol": {"type": "string"},
                "action": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
                "target_weight": {"type": "number", "description": "fraction of portfolio after trading; ignored for HOLD"},
                "score": {"type": "number", "description": "relative view over the next 5 trading days vs the equal-weighted average of the 20 stocks: +1 strongly outperform, -1 strongly underperform"},
                "reason": {"type": "string"}},
                "required": ["symbol", "action", "score"]}}},
            "required": ["decisions"]}}},
]


class ReActAgent(Agent):
    name = "l2_react"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, max_steps=8, history_days=3, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost, self.max_steps = llm, max_weight, cost_bps, int(max_steps)
        self.hist_n = history_days
        self.history: list[str] = []
        self.failures = 0
        self.tool_counts: dict[str, int] = {}

    def _tool(self, view, name: str, args: dict) -> str:
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
        syms = [s.upper() for s in args.get("symbols", []) if s.upper() in self.universe]
        if name == "get_price_details":
            return json.dumps({s: view.price_features(s) for s in syms})
        if name == "get_fundamentals":
            keys = ["pe_ttm", "eps_ttm", "revenue_yoy", "net_margin", "market_cap_busd", "dividend_yield", "days_since_filing"]
            return json.dumps({s: {k: view.fundamentals(s).get(k) for k in keys} for s in syms})
        if name == "get_news":
            s = str(args.get("symbol", "")).upper()
            if s not in self.universe:
                return json.dumps({"error": f"unknown symbol {s}"})
            lb = max(1, min(int(args.get("lookback_days", 3) or 3), 7))
            k = max(1, min(int(args.get("top_k", 5) or 5), 10))
            return json.dumps(view.news(s, lookback_days=lb, top_k=k), ensure_ascii=False)
        return json.dumps({"error": f"unknown tool {name}"})

    def act(self, view, portfolio):
        overview = "\n".join(
            f"{s}: close {f['last_close']}, 1d {f['ret_1d']:+.2%}, 5d {f['ret_5d']:+.2%}"
            for s in self.universe for f in [view.price_features(s)])
        hist = "\n".join(self.history[-self.hist_n:]) or "(none yet)"
        msgs = [
            {"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": f"# Trading day {view.asof}\n## Overview (as of the previous close)\n{overview}\n\n---\n"
                                        f"{ROLE.format(max_steps=self.max_steps, cost=self.cost, maxw=self.max_w)}\n\n"
                                        f"## Your portfolio\n{render_portfolio(portfolio)}\n\nYour recent decisions:\n{hist}\n\n"
                                        "Gather what you need with the tools, then call submit_decisions."},
        ]
        final, steps = None, 0
        for steps in range(1, self.max_steps + 1):
            out = self.llm.chat(msgs, role="react_step", tools=TOOLS, meta={"date": view.asof, "step": steps})
            calls = out.get("tool_calls") or []
            am = {"role": "assistant", "content": out.get("content") or ""}
            if out.get("reasoning"):
                am["reasoning_content"] = out["reasoning"]
            if calls:
                am["tool_calls"] = [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
            msgs.append(am)
            if not calls:
                # model answered in text; accept it if it is a decision JSON
                obj = parse_json(out.get("content") or "")
                if obj.get("decisions"):
                    final = obj
                    break
                msgs.append({"role": "user", "content": "Please call submit_decisions now."})
                continue
            for c in calls:
                try:
                    args = json.loads(c["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = parse_json(c["arguments"] or "")
                if c["name"] == "submit_decisions":
                    final = args
                    result = json.dumps({"status": "received"})
                else:
                    result = self._tool(view, c["name"], args)
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            if final is not None:
                break
        if final is None:  # step budget exhausted: force a JSON answer without tools
            msgs.append({"role": "user", "content": "Step budget exhausted. Reply now with ONLY a JSON object "
                                                    '{"market_view": ..., "decisions": [{"symbol","action","target_weight","score","reason"}]}.'})
            out = self.llm.chat(msgs, role="react_force_final", meta={"date": view.asof})
            final = parse_json(out.get("content") or "")
            self.failures += int(not final.get("decisions"))
        dec = to_decision(final or {}, self.universe)
        dec["meta"]["steps"] = steps
        dec["meta"]["tool_counts_cum"] = dict(self.tool_counts)
        trades = {s: a for s, a in dec.get("actions", {}).items() if a != "HOLD"}
        self.history.append(f"{view.asof}: " + (", ".join(f"{a} {s}->{dec['weights'].get(s)}" for s, a in trades.items())
                                                 or "no trades"))
        return dec
