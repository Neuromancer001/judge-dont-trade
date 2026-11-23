"""L1: one LLM call per day that sees everything and outputs all decisions (no tools, no roles)."""
from __future__ import annotations

from ..llm import parse_json
from .baselines import Agent
from .common import render_market, render_portfolio, schema, to_decision

SYSTEM = """You are a portfolio manager trading a fixed universe of 20 large-cap US stocks, long-only, \
once per day before the market opens. Your goal is to maximise risk-adjusted return over the whole \
evaluation period. You only know information dated before today."""


class SingleCallAgent(Agent):
    name = "l1_single"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, history_days=3, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.hist_n = history_days
        self.history: list[str] = []
        self.failures = 0

    def act(self, view, portfolio):
        hist = "\n".join(self.history[-self.hist_n:]) or "(none yet)"
        user = (f"Today is {view.asof} (decide before the open).\n\n{render_portfolio(portfolio)}\n\n"
                f"Your recent decisions:\n{hist}\n\n## Market data (as of yesterday's close)\n\n"
                f"{render_market(view, self.universe)}\n\n{schema(self.max_w, self.cost)}")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        dec = {}
        for attempt in range(2):
            out = self.llm.chat(msgs, role="decision", meta={"date": view.asof, "attempt": attempt})
            dec = to_decision(parse_json(out["content"]), self.universe)
            if dec["meta"]["parsed_n"] >= len(self.universe) // 2:
                break
            msgs = msgs + [{"role": "assistant", "content": out["content"]},
                           {"role": "user", "content": "Your answer was not valid JSON following the schema. "
                                                       "Return only the JSON object."}]
        else:
            self.failures += 1
        trades = {s: a for s, a in dec.get("actions", {}).items() if a != "HOLD"}
        self.history.append(f"{view.asof}: " + (", ".join(f"{a} {s}->{dec['weights'].get(s)}" for s, a in trades.items())
                                                 or "no trades"))
        return dec
