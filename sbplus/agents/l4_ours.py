"""L4 (ours): "LLM judges, rules size".

Motivation (from the L1 attribution on the orig window): most of the LLM's underperformance came
from behaviour, not missing knowledge: de-risking after a drawdown and missing the rebound
(market timing), chasing 1-5 day moves, and churning (42% of buys reversed within 5 days).

Design:
  1. Calibrated analyst (1 LLM call/day): for every stock, P(outperform the equal-weight universe over
     the next H=5 trading days) and a confidence. No orders, no position sizes.
  2. Deterministic PM:
       - fixed exposure (default 95%): the LLM cannot time the market
       - score s = (2p-1) * confidence, smoothed with an EMA across days
       - tilt around equal weight: w_i = base * (1 + tilt * g * S_i), clipped and renormalised
       - skill gate g in [0,1]: shrinks the tilt toward equal weight unless the analyst's matured
         predictions (outcomes fully observed before today) show positive rank IC
       - no-trade band: only trade a stock if |target - current| > band
  3. Reflection memory (every 5 days): the LLM reviews its matured predictions vs. realised relative
     returns and writes <= 5 lessons that are fed back to the analyst.

Every component can be switched off for ablations via --agent-args, e.g.
  '{"gate": false}'  '{"ema": false}'  '{"band": 0}'  '{"memory": false}'  '{"tilt": 0}' (= EW + band)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..llm import json_items, parse_json
from .baselines import Agent
from .common import FUND_KEYS_ANON, INFO_SETS, SHARED_SYSTEM, market_prefix, render_symbol
from .l4_event import FOCUS_ROLE

ANALYST_ROLE = """## Your role
You are an equity analyst. You do NOT place trades. For each stock estimate the probability that it OUTPERFORMS the equal-weighted average of these 20 stocks \
over the next {h} trading days. Be calibrated: these are efficiently priced large caps, so most \
probabilities should be close to 0.5; move away from 0.5 only when the evidence is specific and not yet \
priced in. Yesterday's price move alone is weak evidence."""

ANALYST_SCHEMA = """Respond with ONE JSON object and nothing else:
{"analysis": [{"symbol": "AAPL", "p_outperform": 0.0-1.0, "confidence": 0.0-1.0, "evidence": "<one short sentence>"}]}
Include every symbol exactly once."""

REFLECT_SYS = """You review your own past stock predictions against what actually happened, to improve \
future predictions. Write at most 5 short, general, actionable lessons (patterns in your errors, which \
kinds of evidence were or were not informative). Do not state facts about future prices."""


class CalibratedPMAgent(Agent):
    name = "l4_ours"

    def __init__(self, universe, seed=0, llm=None, max_weight=0.2, cost_bps=10, horizon=5, exposure=0.95,
                 tilt=1.0, ema=True, ema_alpha=0.4, gate=True, gate_prior_ic=0.03, gate_prior_n=10, gate_full_ic=0.05,
                 band=0.01, memory=True, reflect_every=5, info="all", score_norm="raw", neutralize=False, anonymize=False, fund_keys="full", refresh="daily", refresh_max=5,
                 overlay=False, overlay_days=5, overlay_w=0.5, **kw):
        super().__init__(universe, seed)
        self.llm, self.max_w, self.cost = llm, max_weight, cost_bps
        self.h, self.exposure, self.tilt = int(horizon), float(exposure), float(tilt)
        self.use_ema, self.alpha = bool(ema), float(ema_alpha)
        self.use_gate, self.ic0, self.n0, self.ic_full = bool(gate), gate_prior_ic, gate_prior_n, gate_full_ic
        self.band = float(band)
        self.use_memory, self.reflect_every = bool(memory), int(reflect_every)
        self.fields = INFO_SETS[info]
        self.score_norm, self.neutralize = score_norm, bool(neutralize)
        # anonymize: tickers -> stable random codes, ratios-only fundamentals (memorisation control)
        self.anon = bool(anonymize)
        if self.anon:
            perm = np.random.default_rng(1000 + seed).permutation(len(universe))
            self.alias = {s: f"S{perm[i] + 1:02d}" for i, s in enumerate(universe)}
            self.unalias = {v: k for k, v in self.alias.items()}
            if "news" in self.fields:
                raise ValueError("anonymize is only meaningful without news (headlines name the company)")
            self.use_memory = False  # reflection prompts would reveal tickers
        self.fkeys = FUND_KEYS_ANON if (self.anon or fund_keys == "ratios") else None
        self.refresh, self.refresh_max = refresh, int(refresh_max)
        self._last_raw, self._last_filings, self._since_refresh, self.n_refresh = None, None, 0, 0
        self.overlay, self.overlay_days, self.overlay_w = bool(overlay), int(overlay_days), float(overlay_w)
        self._ov, self._ov_done = {}, set()
        self.S = {s: 0.0 for s in universe}
        self.preds: list[dict] = []  # {date, symbol, score, p, evidence}
        self.days_seen: list[str] = []
        self.lessons = ""
        self.failures = 0

    # ---------------------------------------------------------------- skill tracking (past data only)
    def _matured(self, view) -> pd.DataFrame:
        """Predictions whose H-day outcome is fully observed before today (close-to-close, demeaned)."""
        if not self.preds:
            return pd.DataFrame()
        closes = pd.DataFrame({s: view.price_history(s, n=60).set_index("date")["close"] for s in self.universe})
        dates = list(closes.index)
        rows = []
        for p in self.preds:
            d = p["date"]
            if d not in self.days_seen:
                continue
            i0 = self.days_seen.index(d)
            # entry ~ close before d (we trade at d's open), exit = close of d + H - 1, which must be < today
            prev_day = [x for x in dates if x < d]
            exit_idx = [x for x in dates if x >= d]
            if not prev_day or len(exit_idx) < self.h:
                continue
            e0, e1 = prev_day[-1], exit_idx[self.h - 1]
            rows.append({**p, "ret": closes.at[e1, p["symbol"]] / closes.at[e0, p["symbol"]] - 1, "i0": i0})
        df = pd.DataFrame(rows)
        if len(df):
            df["rel"] = df["ret"] - df.groupby("date")["ret"].transform("mean")
        return df

    def _gate(self, mat: pd.DataFrame) -> tuple[float, float, int]:
        if not self.use_gate:
            return 1.0, float("nan"), 0
        ics = []
        if len(mat):
            for _, g in mat.groupby("date"):
                if g["score"].nunique() > 1:
                    ics.append(spearmanr(g["score"], g["rel"]).statistic)
        ics = [x for x in ics[-20:] if np.isfinite(x)]
        n = len(ics)
        ic = (sum(ics) + self.n0 * self.ic0) / (n + self.n0)
        return float(np.clip(ic / self.ic_full, 0.0, 1.0)), float(np.mean(ics)) if n else float("nan"), n

    def _reflect(self, view, mat: pd.DataFrame):
        recent = mat[mat["date"].isin(sorted(mat["date"].unique())[-10:])].copy()
        if recent.empty:
            return
        recent["error"] = recent["score"] * np.sign(recent["rel"])
        worst = recent.nsmallest(12, "error")
        best = recent.nlargest(6, "error")
        fmt = lambda df: "\n".join(f"- {r.date} {r.symbol}: predicted p={r.p:.2f} ({r.evidence}) -> realised "
                                   f"{r.rel:+.2%} vs universe over {self.h}d" for r in df.itertuples())
        user = (f"Today is {view.asof}. Previous lessons:\n{self.lessons or '(none)'}\n\n"
                f"Your worst recent calls:\n{fmt(worst)}\n\nYour best recent calls:\n{fmt(best)}\n\n"
                'Return ONE JSON object: {"lessons": ["...", "..."]}')
        out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM},
                             {"role": "user", "content": user + "\n\n## Your role\n" + REFLECT_SYS}],
                            role="reflect", meta={"date": view.asof})
        ls = parse_json(out["content"]).get("lessons") or []
        if ls:
            self.lessons = "\n".join(f"- {str(x)[:300]}" for x in ls[:5])

    # ---------------------------------------------------------------- score transforms
    def _transform(self, view, raw: dict) -> dict:
        """raw LLM scores -> tilt scores in [-1, 1].
        neutralize: remove the part of the cross-section explained by past 1d/5d returns.
        rank: map cross-sectional ranks to [-1, 1] (independent of the LLM's self-reported scale)."""
        syms = [s for s in self.universe if s in raw]
        if len(syms) < 5:
            return {}
        x = pd.Series({s: raw[s] for s in syms})
        if self.neutralize:
            pf = {s: view.price_features(s) for s in syms}
            r1 = pd.Series({s: pf[s]["ret_1d"] for s in syms}).rank()
            r5 = pd.Series({s: pf[s]["ret_5d"] for s in syms}).rank()
            X = np.column_stack([np.ones(len(syms)), r1.values, r5.values])
            y = x.rank().values
            x = pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], index=syms)
        if self.score_norm == "rank" or self.neutralize:
            if x.nunique() < 2:
                return {s: 0.0 for s in syms}
            rk = x.rank()
            x = (rk - rk.mean()) / ((len(rk) - 1) / 2)
        return x.clip(-1, 1).to_dict()

    # ---------------------------------------------------------------- scoring (LLM analyst)
    def _score(self, view, d) -> dict:
        lessons = f"\n\nLessons from reviewing your past predictions:\n{self.lessons}" if (self.use_memory and self.lessons) else ""
        user = (f"{market_prefix(view, self.universe, fields=self.fields, labels=self.alias if self.anon else None, fkeys=self.fkeys)}\n{ANALYST_ROLE.format(h=self.h)}{lessons}\n\n"
                f"## Output\n{ANALYST_SCHEMA}")
        if self.anon:
            user = user.replace('"symbol": "AAPL"', '"symbol": "S01"')
        msgs = [{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}]
        obj = {}
        for attempt in range(2):
            out = self.llm.chat(msgs, role="analyst", meta={"date": d, "attempt": attempt})
            obj = parse_json(out["content"])
            if len(json_items(obj, "analysis")) >= len(self.universe) // 2:
                break
            msgs = msgs + [{"role": "assistant", "content": out["content"]},
                           {"role": "user", "content": "Return only the JSON object following the schema."}]
        else:
            self.failures += 1

        raw = {}
        for a in json_items(obj, "analysis"):
            s = str(a.get("symbol", "")).upper()
            if self.anon:
                s = self.unalias.get(s, "")
            if s not in self.universe:
                continue
            try:
                p = float(np.clip(float(a.get("p_outperform", 0.5)), 0, 1))
                c = float(np.clip(float(a.get("confidence", 0.5)), 0, 1))
            except (TypeError, ValueError):
                p, c = 0.5, 0.0
            raw[s] = (2 * p - 1) * c
            self.preds.append({"date": d, "symbol": s, "score": raw[s], "p": p, "evidence": str(a.get("evidence", ""))[:150]})
        return raw

    def _get_scores(self, view, d) -> dict:
        """refresh='daily': call the analyst every day. refresh='on_filing': only when some stock has a
        new filing since the last call, or every `refresh_max` days (the fundamentals-only view is
        nearly static, so re-asking daily mostly re-buys the same answer)."""
        if self.refresh == "daily" or self._last_raw is None:
            new = True
        else:
            filings = {s: view.fundamentals(s).get("last_filing_date") for s in self.universe}
            new = filings != self._last_filings or self._since_refresh >= self.refresh_max
        if new:
            self._last_raw = self._score(view, d)
            self._last_filings = {s: view.fundamentals(s).get("last_filing_date") for s in self.universe}
            self._since_refresh = 0
            self.n_refresh += 1
        self._since_refresh += 1
        return dict(self._last_raw)

    # ---------------------------------------------------------------- earnings-window overlay
    def _apply_overlay(self, view, d, z: dict) -> dict:
        """For stocks inside a post-filing window, one focused LLM call reads the full news and adds a
        bounded adjustment that is held for `horizon` days (only once per filing)."""
        for s in list(self._ov):
            self._ov[s]["left"] -= 1
            if self._ov[s]["left"] <= 0:
                del self._ov[s]
        cand = []
        for s in self.universe:
            f = view.fundamentals(s)
            key = (s, f.get("last_filing_date"))
            if f.get("days_since_filing") is not None and f["days_since_filing"] <= self.overlay_days and key not in self._ov_done:
                cand.append(s)
                self._ov_done.add(key)
        if cand:
            blocks = "\n\n".join(render_symbol(view, s, news_k=10) for s in cand)
            user = (f"# Trading day {d}\n## Stocks that just reported (data as of the previous close)\n\n{blocks}\n\n---\n"
                    f"{FOCUS_ROLE.format(h=self.h)}")
            out = self.llm.chat([{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}],
                                role="overlay", meta={"date": d, "n": len(cand)})
            for a in json_items(parse_json(out["content"]), "analysis"):
                s = str(a.get("symbol", "")).upper()
                if s not in cand:
                    continue
                try:
                    p = float(np.clip(float(a.get("p_outperform", 0.5)), 0, 1))
                    c = float(np.clip(float(a.get("confidence", 0.5)), 0, 1))
                except (TypeError, ValueError):
                    continue
                self._ov[s] = {"a": float(np.clip((2 * p - 1) * 2 * c, -1, 1)), "left": self.h}
        return {s: float(np.clip(z.get(s, 0.0) + self.overlay_w * self._ov.get(s, {}).get("a", 0.0), -1, 1))
                for s in self.universe}

    # ---------------------------------------------------------------- main
    def act(self, view, portfolio):
        d = view.asof
        mat = self._matured(view)
        if self.use_memory and len(self.days_seen) and len(self.days_seen) % self.reflect_every == 0 and len(mat):
            self._reflect(view, mat)
        g, ic_obs, n_ic = self._gate(mat)

        raw = self._get_scores(view, d)
        self.days_seen.append(d)

        z = self._transform(view, raw)
        if self.overlay:
            z = self._apply_overlay(view, d, z)
        for s in self.universe:
            x = z.get(s, 0.0)
            self.S[s] = self.alpha * x + (1 - self.alpha) * self.S[s] if self.use_ema else x

        base = self.exposure / len(self.universe)
        tgt = {s: max(0.0, base * (1 + self.tilt * g * self.S[s])) for s in self.universe}
        for _ in range(5):  # clip to cap, renormalise to exposure
            tot = sum(tgt.values())
            tgt = {s: min(w * self.exposure / tot, self.max_w) for s, w in tgt.items()} if tot > 0 else tgt
        cur = portfolio["weights"]
        first_day = not cur
        trade = {s: w for s, w in tgt.items() if first_day or abs(w - cur.get(s, 0.0)) > self.band}
        actions = {s: ("BUY" if w > cur.get(s, 0.0) else "SELL") if s in trade else "HOLD" for s, w in tgt.items()}
        return {"weights": trade, "actions": actions, "signals": raw,
                "meta": {"gate": round(g, 3), "observed_ic": ic_obs, "n_ic_days": n_ic,
                         "lessons": self.lessons, "n_trades": len(trade), "n_refresh": self.n_refresh,
                         "overlay": {k: round(v["a"], 3) for k, v in self._ov.items()},
                         "evidence": {p["symbol"]: p["evidence"] for p in self.preds if p["date"] == d}}}


class FactorTiltAgent(CalibratedPMAgent):
    """Non-LLM control for L4: identical sizing rules (rank-normalised tilt around equal weight, EMA,
    no-trade band, fixed exposure), but scores come from simple point-in-time fundamental factors.
    factors: 'value' (-P/E) or 'multi' (equal-rank blend of revenue growth, net margin, -P/E)."""
    name = "b0_factor_tilt"

    def __init__(self, universe, seed=0, factors="value", **kw):
        kw = {**kw, "llm": None, "gate": False, "memory": False, "score_norm": "rank"}
        super().__init__(universe, seed, **kw)
        self.factors = factors

    def _score(self, view, d) -> dict:
        f = {s: view.fundamentals(s) for s in self.universe}

        def rank(key, sign=1.0):
            vals = {s: f[s].get(key) for s in self.universe if f[s].get(key) is not None}
            r = pd.Series(vals).mul(sign).rank()
            return ((r - r.mean()) / max((len(r) - 1) / 2, 1)).to_dict()

        if self.factors == "value":
            # negative earnings -> no P/E -> treated as most expensive
            sc = rank("pe_ttm", -1.0)
            return {s: sc.get(s, -1.0) for s in self.universe}
        parts = [rank("revenue_yoy"), rank("net_margin"), rank("pe_ttm", -1.0)]
        return {s: float(np.mean([p.get(s, -1.0 if i == 2 else 0.0) for i, p in enumerate(parts)])) for s in self.universe}
