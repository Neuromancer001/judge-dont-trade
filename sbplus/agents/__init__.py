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
from .l2_react import ReActAgent
from .l3_multi import MultiAgent
from .l4_ours import CalibratedPMAgent, FactorTiltAgent
from .l4_event import EventDrivenAgent

REGISTRY = {
    "b0_cash": CashAgent,
    "b0_ew_bh": EqualWeightBH,
    "b0_momentum": MomentumAgent,
    "b0_random": RandomAgent,
    "b0_factor_tilt": FactorTiltAgent,
    "l1_single": SingleCallAgent,
    "l2_react": ReActAgent,
    "l3_multi": MultiAgent,
    "l4_ours": CalibratedPMAgent,
    "l4_event": EventDrivenAgent,
}

LLM_AGENTS = {"l1_single", "l2_react", "l3_multi", "l4_ours", "l4_event"}
