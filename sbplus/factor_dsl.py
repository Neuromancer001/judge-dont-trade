"""A small, safe formula language for cross-sectional factors (used by the L7 quant team).

Formulas are parsed with `ast` and evaluated by walking a WHITELIST of node types; no Python code is
ever executed. Every field is a (date x symbol) panel built from a point-in-time view, so a factor row
for date r only uses information available at the close of r (fundamentals: filed before r).

Example: rank(eps / close) - rank(ts_std(ret, 20))
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

FIELDS = {
    "open": "daily open price", "high": "daily high", "low": "daily low", "close": "daily close",
    "volume": "daily share volume", "ret": "daily total return (dividends included)",
    "dollar_volume": "close * volume",
    "eps": "TTM diluted EPS", "pe": "TTM P/E (missing when EPS <= 0)", "rev_growth": "TTM revenue growth YoY",
    "margin": "TTM net margin", "div_yield": "TTM dividend yield", "mcap": "market cap ($bn)",
    "days_since_filing": "days since the last 10-Q/10-K",
}

MAX_WINDOW = 120


def _ts(fn):
    def wrap(x, n):
        n = int(n)
        if not 1 <= n <= MAX_WINDOW:
            raise ValueError(f"window {n} out of range 1..{MAX_WINDOW}")
        return fn(x, n)
    return wrap


OPS = {
    # cross-sectional (per date, across the 20 stocks)
    "rank": (1, lambda x: x.rank(axis=1, pct=True) - 0.5),
    "zscore": (1, lambda x: x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan), axis=0)),
    "demean": (1, lambda x: x.sub(x.mean(axis=1), axis=0)),
    # time-series (per stock, trailing window; uses only rows <= current row)
    "ts_mean": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).mean())),
    "ts_std": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).std())),
    "ts_sum": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).sum())),
    "ts_max": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).max())),
    "ts_min": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).min())),
    "ts_rank": (2, _ts(lambda x, n: x.rolling(n, min_periods=max(2, n // 2)).rank(pct=True) - 0.5)),
    "delay": (2, _ts(lambda x, n: x.shift(n))),
    "delta": (2, _ts(lambda x, n: x - x.shift(n))),
    "pct_change": (2, _ts(lambda x, n: x / x.shift(n) - 1)),
    # element-wise
    "abs": (1, lambda x: x.abs()),
    "log": (1, lambda x: np.log(x.where(x > 0))),
    "sign": (1, lambda x: np.sign(x)),
    "max": (2, lambda a, b: np.maximum(a, b)),
    "min": (2, lambda a, b: np.minimum(a, b)),
}

OPS_DOC = ("rank(x), zscore(x), demean(x)  [cross-sectional]; ts_mean(x,n), ts_std(x,n), ts_sum(x,n), ts_max(x,n), "
           "ts_min(x,n), ts_rank(x,n), delay(x,n), delta(x,n), pct_change(x,n)  [trailing n days, n <= 120]; "
           "abs, log, sign, max(a,b), min(a,b); + - * / and numeric constants")


class FormulaError(ValueError):
    pass


def complexity(formula: str) -> int:
    return sum(1 for _ in ast.walk(ast.parse(formula, mode="eval")))


def evaluate(formula: str, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if len(formula) > 300:
        raise FormulaError("formula too long")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"syntax error: {e.msg}")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in panels:
                raise FormulaError(f"unknown field '{node.id}'")
            return panels[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(b, pd.DataFrame):
                b = b.where(b.abs() > 1e-12)
            elif abs(b) < 1e-12:
                raise FormulaError("division by zero constant")
            return a / b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name not in OPS:
                raise FormulaError(f"unknown function '{name}'")
            arity, fn = OPS[name]
            if len(node.args) != arity:
                raise FormulaError(f"{name} takes {arity} argument(s)")
            args = [ev(a) for a in node.args]
            if arity == 2 and name not in ("max", "min"):
                if not isinstance(args[1], float):
                    raise FormulaError(f"{name}: window must be a number")
                if not isinstance(args[0], pd.DataFrame):
                    raise FormulaError(f"{name}: first argument must be a field expression")
            return fn(*args)
        raise FormulaError(f"construct not allowed: {type(node).__name__}")

    out = ev(tree)
    if not isinstance(out, pd.DataFrame):
        raise FormulaError("formula must depend on at least one field")
    return out.replace([np.inf, -np.inf], np.nan)


def build_panels(view, universe: list[str], fund_cache: dict | None = None, n: int = 400) -> dict[str, pd.DataFrame]:
    """(date x symbol) panels from a point-in-time view: rows are trading days strictly before view.asof."""
    hist = {s: view.price_history(s, n=n).set_index("date") for s in universe}
    get = lambda col: pd.DataFrame({s: h[col] for s, h in hist.items()})
    p = {c: get(c) for c in ("open", "high", "low", "close", "volume")}
    adj = get("adj_close")
    p["ret"] = adj / adj.shift(1) - 1
    p["dollar_volume"] = p["close"] * p["volume"]
    p["_adj_close"] = adj  # used for forward returns, not exposed to formulas
    dates = list(p["close"].index)
    fund_cache = {} if fund_cache is None else fund_cache
    keys = {"eps": "eps_ttm", "pe": "pe_ttm", "rev_growth": "revenue_yoy", "margin": "net_margin",
            "div_yield": "dividend_yield", "mcap": "market_cap_busd", "days_since_filing": "days_since_filing"}
    rows = {}
    for d in dates:
        if d not in fund_cache:
            hv = view.history_view(d)
            fund_cache[d] = {s: hv.fundamentals(s) for s in universe}
        rows[d] = fund_cache[d]
    for k, src in keys.items():
        p[k] = pd.DataFrame({s: [ (rows[d][s] or {}).get(src) for d in dates] for s in universe}, index=dates).astype(float)
    return p


def forward_rel_returns(panels: dict, h: int) -> pd.DataFrame:
    """close(r) -> close(r+h) total return minus the cross-sectional mean; NaN where r+h is not yet known."""
    adj = panels["_adj_close"]
    fwd = adj.shift(-h) / adj - 1
    return fwd.sub(fwd.mean(axis=1), axis=0)


def ic_series(F: pd.DataFrame, fwd: pd.DataFrame, rows: list) -> pd.Series:
    from scipy.stats import spearmanr
    out = {}
    for r in rows:
        f, y = F.loc[r], fwd.loc[r]
        m = f.notna() & y.notna()
        if m.sum() >= 8 and f[m].nunique() >= 3:
            out[r] = spearmanr(f[m], y[m]).statistic
    return pd.Series(out, dtype=float)
