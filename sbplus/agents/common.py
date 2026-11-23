"""Shared observation rendering and decision parsing so every LLM framework sees identical inputs."""
from __future__ import annotations

import json

ACTION_SCHEMA = """Respond with ONE JSON object and nothing else:
{
  "market_view": "<1-3 sentences>",
  "decisions": [
    {"symbol": "AAPL", "action": "BUY|SELL|HOLD", "target_weight": 0.0-MAXW,
     "score": -1.0..1.0, "reason": "<one short sentence>"}
  ]
}
Rules:
- Include every symbol exactly once.
- target_weight is the desired fraction of total portfolio value after trading (long-only, 0 = no position).
- HOLD means keep the current position unchanged (target_weight is then ignored).
- The sum of all target weights must be <= 1.0; the remainder stays in cash.
- score is your view of the stock's RELATIVE performance over the NEXT 5 TRADING DAYS versus the equal-weighted average of the 20 stocks: +1 = will strongly outperform, -1 = will strongly underperform, 0 = in line. It is a ranking view, independent of whether the overall market goes up or down.
- Every trade costs COSTBPS bps of traded value."""


# ---------------------------------------------------------------- prompt layout for prefix caching
# Providers such as DeepSeek cache identical prompt PREFIXES. Every framework/role therefore uses the
# same system prompt and starts the user message with the same day-level market block; anything
# framework-, role- or portfolio-specific comes AFTER it. Same day => byte-identical prefix across
# seeds, frameworks and roles => cache hits.
SHARED_SYSTEM = (
    "You are an AI agent taking part in a daily stock-trading evaluation. Universe: 20 large-cap US stocks, "
    "long-only. Decisions are made each trading day before the market opens. You only know information "
    "dated before today; do not assume knowledge of later events. Your role and the required output format "
    "are given at the end of the user message."
)


def market_prefix(view, universe: list[str], **kw) -> str:  # kw: fields, labels, fkeys
    """Day-level block shared by all frameworks (depends only on the date)."""
    return (f"# Trading day {view.asof}\n## Market data (as of the previous close)\n\n"
            f"{render_market(view, universe, **kw)}\n\n---\n")


def render_portfolio(pf: dict) -> str:
    pos = {s: round(w, 4) for s, w in sorted(pf["weights"].items(), key=lambda x: -x[1]) if w > 1e-4}
    return (f"Portfolio value: ${pf['nav']:,.0f} | cash weight: {pf['cash_weight']:.3f} | "
            f"return since start: {pf['ret_since_start']:+.2%}\nCurrent weights: {json.dumps(pos)}")


INFO_SETS = {
    "all": ("price", "fund", "news"),
    "price": ("price",),
    "fund": ("fund",),
    "news": ("news",),
    "news+fund": ("fund", "news"),
}


FUND_KEYS = ["pe_ttm", "eps_ttm", "revenue_yoy", "net_margin", "market_cap_busd", "dividend_yield", "days_since_filing"]
# ratios only: no absolute size (market cap, revenue, EPS level) that would identify the company
FUND_KEYS_ANON = ["pe_ttm", "revenue_yoy", "net_margin", "dividend_yield", "days_since_filing"]


def render_symbol(view, s: str, news_k: int | None = None, with_news: bool = True,
                  fields: tuple = ("price", "fund", "news"), label: str | None = None,
                  fkeys: list[str] | None = None) -> str:
    lines = [f"### {label or s}"]
    if "price" in fields:
        lines.append(f"price: {json.dumps(view.price_features(s))}")
    if "fund" in fields:
        f = view.fundamentals(s)
        fkeys = fkeys or FUND_KEYS
        lines.append(f"fundamentals: {json.dumps({k: f.get(k) for k in fkeys if f.get(k) is not None})}")
    if with_news and "news" in fields:
        news = view.news(s, top_k=news_k)
        if news:
            lines.append("news:")
            lines += [f"- [{n['published_utc'][:10]}] {n['title']}" + (f" — {n['summary'][:160]}" if n["summary"] else "")
                      for n in news]
        else:
            lines.append("news: (none)")
    return "\n".join(lines)


def render_market(view, universe: list[str], labels: dict | None = None, **kw) -> str:
    order = sorted(universe, key=lambda s: labels[s]) if labels else universe
    return "\n\n".join(render_symbol(view, s, label=(labels or {}).get(s), **kw) for s in order)


def schema(max_w: float, cost_bps: float) -> str:
    return ACTION_SCHEMA.replace("MAXW", str(max_w)).replace("COSTBPS", str(cost_bps))


def to_decision(obj: dict, universe: list[str]) -> dict:
    w, a, sig, why = {}, {}, {}, {}
    if isinstance(obj, list):  # some replies give the decision list directly
        obj = {"decisions": obj}
    if not isinstance(obj, dict):
        obj = {}
    for d in obj.get("decisions", []) or []:
        if not isinstance(d, dict):
            continue
        s = str(d.get("symbol", "")).upper()
        if s not in universe:
            continue
        act = str(d.get("action", "HOLD")).upper()
        a[s] = act if act in ("BUY", "SELL", "HOLD") else "HOLD"
        try:
            sig[s] = max(-1.0, min(1.0, float(d.get("score", 0) or 0)))
        except (TypeError, ValueError):
            sig[s] = 0.0
        if a[s] != "HOLD" and d.get("target_weight") is not None:
            w[s] = d["target_weight"]
        why[s] = d.get("reason", "")
    return {"weights": w, "actions": a, "signals": sig,
            "meta": {"market_view": obj.get("market_view", ""), "reasons": why, "parsed_n": len(a)}}


def tilt_portfolio(scores: dict, universe: list[str], cur: dict, exposure: float = 0.95, tilt: float = 1.0,
                   max_w: float = 0.2, band: float = 0.01) -> tuple[dict, dict]:
    """Shared rule-based sizing: equal weight at `exposure`, tilted by scores in [-1, 1]:
    w_i = base * (1 + tilt * s_i), clipped at 0 and max_w, renormalised; trade only if |change| > band."""
    base = exposure / len(universe)
    tgt = {s: max(0.0, base * (1 + tilt * float(scores.get(s, 0.0)))) for s in universe}
    for _ in range(5):
        tot = sum(tgt.values())
        tgt = {s: min(w * exposure / tot, max_w) for s, w in tgt.items()} if tot > 0 else tgt
    first = not cur
    trade = {s: w for s, w in tgt.items() if first or abs(w - cur.get(s, 0.0)) > band}
    actions = {s: ("BUY" if w > cur.get(s, 0.0) else "SELL") if s in trade else "HOLD" for s, w in tgt.items()}
    return trade, actions
