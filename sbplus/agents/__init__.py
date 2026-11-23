"""Agent registry. Every agent implements `act(view, portfolio) -> decision`.

decision = {
  "weights": {symbol: target_weight},   # only symbols to change; omitted = keep position
  "actions": {symbol: "BUY"|"SELL"|"HOLD"},
  "signals": {symbol: float in [-1, 1]}, # directional view, used for IC / hit-rate metrics
  "meta":    {...}                       # anything worth logging
}
"""
from .baselines import CashAgent, EqualWeightBH, MomentumAgent, RandomAgent
from .l1_single import SingleCallAgent

REGISTRY = {
    "b0_cash": CashAgent,
    "b0_ew_bh": EqualWeightBH,
    "b0_momentum": MomentumAgent,
    "b0_random": RandomAgent,
    "l1_single": SingleCallAgent,
}

LLM_AGENTS = {"l1_single"}
