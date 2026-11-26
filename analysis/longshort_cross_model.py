"""Long-short robustness across models: the seven rebalancing/cost settings of the report (analysis/longshort.py),
applied to the four Table-1 configurations of each model in the report (no LLM calls).

Same backtest and statistics as analysis/longshort.py; windows pooled.  Output: runs/longshort_cross_model.csv

    python -m analysis.longshort_cross_model
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.longshort import backtest, stats
from sbplus import load_config
from sbplus.env import Snapshot

MODELS = ["deepseek-chat", "qwen3.5-flash", "gpt-4.1-mini", "gemini-2.5-flash"]
CONFIGS = {
    "L1 single-call trader": "l1_single__{m}__s0",
    "L3 multi-agent trader": "l3_multi__{m}__s0",
    "Judge, all information": "l4_ours__{m}__s0__info_all",
    "Judge, fundamentals only": "l4_ours__{m}__s0__info_fund",
}
FACTOR = ("Factor blend (no LLM)", "b0_factor_tilt__none__s0__multi")
# (scheme, rebalance every k days, cost bps per side) -- the seven settings of the report
SETTINGS = [("rank", 1, 10), ("rank", 5, 10), ("rank", 10, 10), ("rank", 20, 10),
            ("rank", 5, 0), ("rank", 5, 25), ("top5", 5, 10)]
BORROW = 50


def main():
    cfg = load_config()
    runs = Path(cfg["paths"]["runs"])
    snaps = {w: Snapshot(Path(cfg["paths"]["snapshots"]) / w) for w in ("orig", "fresh")}
    dec = {}
    for w in snaps:
        jobs = [(m, c, t.format(m=m)) for m in MODELS for c, t in CONFIGS.items()] + [("-", *FACTOR)]
        for m, c, run in jobs:
            p = runs / w / run / "decisions.parquet"
            dec[(m, c, w)] = pd.read_parquet(p)
    rows = []
    for scheme, k, cost in SETTINGS:
        for m, c in sorted({(m, c) for m, c, _ in dec}, key=str):
            r = pd.concat([backtest(dec[(m, c, w)], snaps[w], k, scheme, cost, BORROW) for w in snaps])
            rows.append({"setting": f"{scheme} k={k} c={cost}", "model": m, "config": c, **stats(r)})
    df = pd.DataFrame(rows)
    df.to_csv(runs / "longshort_cross_model.csv", index=False)
    pd.set_option("display.width", 220)
    order = [f"{s} k={k} c={c}" for s, k, c in SETTINGS]
    for what in ("sharpe", "p_boot"):
        piv = df.pivot_table(index=["model", "config"], columns="setting", values=what)[order]
        print(f"\n== pooled long-short {what} ==")
        print(piv.round(3).to_string())
    fund = df[df.config == "Judge, fundamentals only"]
    best = df[df.model != "-"].loc[df[df.model != "-"].groupby(["setting", "model"]).sharpe.idxmax()]
    print("\n== best config per model x setting ==")
    print(best.pivot(index="model", columns="setting", values="config")[order].to_string())
    print("\nfundamentals-only judge ranked first among the model's 4 configs in",
          (best.config == "Judge, fundamentals only").groupby(best.model).sum().to_dict(), "of 7 settings")
    print("fundamentals-only judge p<0.05 in", (fund.p_boot < 0.05).groupby(fund.model).sum().to_dict(), "of 7 settings")


if __name__ == "__main__":
    main()
