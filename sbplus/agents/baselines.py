"""B0: non-LLM reference strategies."""
from __future__ import annotations

import numpy as np


class Agent:
    name = "base"

    def __init__(self, universe: list[str], seed: int = 0, **kw):
        self.universe = universe
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.t = 0

    def act(self, view, portfolio: dict) -> dict:
        raise NotImplementedError


class CashAgent(Agent):
    name = "b0_cash"

    def act(self, view, portfolio):
        return {}


class EqualWeightBH(Agent):
    """Buy 1/N of everything on day 1, then hold. The bar StockBench says most LLMs fail to beat."""
    name = "b0_ew_bh"

    def act(self, view, portfolio):
        self.t += 1
        if self.t > 1:
            return {}
        w = 1.0 / len(self.universe)
        return {"weights": {s: w for s in self.universe}, "actions": {s: "BUY" for s in self.universe}}


class MomentumAgent(Agent):
    """Every 5 trading days: equal-weight the top-5 stocks by 20-day return."""
    name = "b0_momentum"

    def __init__(self, universe, seed=0, top_k=5, every=5, **kw):
        super().__init__(universe, seed)
        self.k, self.every = top_k, every

    def act(self, view, portfolio):
        feats = {s: view.price_features(s)["ret_20d"] for s in self.universe}
        ranked = sorted(feats, key=lambda s: feats[s], reverse=True)
        n = len(ranked)
        signals = {s: 1 - 2 * i / (n - 1) for i, s in enumerate(ranked)}
        self.t += 1
        if (self.t - 1) % self.every:
            return {"signals": signals}
        top = set(ranked[: self.k])
        w = {s: (1.0 / self.k if s in top else 0.0) for s in self.universe}
        return {"weights": w, "signals": signals,
                "actions": {s: "BUY" if s in top else "SELL" for s in self.universe}}


class RandomAgent(Agent):
    """Noise reference: each day each stock moves to a random weight with prob 0.15."""
    name = "b0_random"

    def act(self, view, portfolio):
        w, a, sig = {}, {}, {}
        for s in self.universe:
            sig[s] = float(self.rng.uniform(-1, 1))
            if self.rng.random() < 0.15:
                w[s] = float(self.rng.uniform(0, 0.10))
                a[s] = "BUY" if w[s] > portfolio["weights"].get(s, 0) else "SELL"
        return {"weights": w, "actions": a, "signals": sig}
