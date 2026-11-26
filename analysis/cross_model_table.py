"""Table-1-style summary for every model family (no LLM calls).

For each model in MODELS and each of the four Table-1 configurations:
  excess vs EW (orig / fresh)       from metrics.json
  pooled IC20 (t)                   daily rank IC vs 20-day relative return, both windows pooled,
                                    t on n/h effective days (same formula as analysis/ic_curves.curve)
  long-short Sharpe, k=20 (p)       analysis/longshort.backtest (rank scheme, 10 bps, 50 bps/yr borrow),
                                    windows pooled, phase starting on day 1, stationary-bootstrap p
  turnover (fresh), tokens/run      from metrics.json

    python -m analysis.cross_model_table            # writes runs/cross_model_table.csv

Validation: for deepseek-chat and qwen3.5-flash this reproduces the course report exactly (IC20 and
long-short Sharpe/p, report/tables/cross_model.tex). The COLING draft's long-short numbers come from a newer
version (holdings drift between rebalances, results over all rebalance phases) that is not in this repo,
so only IC20 is directly comparable with the draft.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
H, K = 20, 20


def daily_ics(dec: pd.DataFrame, snap: Snapshot, h: int) -> list[float]:
    o = snap.tr_open
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    out = []
    for d, g in dec.dropna(subset=["signal"]).groupby("date"):
        i = pos[d]
        if i + h >= len(dates):
            continue
        s = g.set_index("symbol")["signal"].astype(float)
        if s.nunique() < 3:
            continue
        f = o.iloc[i + h][s.index] / o.iloc[i][s.index] - 1
        v = spearmanr(s, f - f.mean()).statistic
        if np.isfinite(v):
            out.append(float(v))
    return out


def main() -> None:
    cfg = load_config()
    runs = Path(cfg["paths"]["runs"])
    snaps = {w: Snapshot(Path(cfg["paths"]["snapshots"]) / w) for w in ("orig", "fresh")}
    rows = []
    for m in MODELS:
        for label, pat in CONFIGS.items():
            run = pat.format(m=m)
            row = {"model": m, "config": label}
            ics, ok = [], True
            for w, snap in snaps.items():
                d = runs / w / run
                if not (d / "metrics.json").exists():
                    ok = False
                    continue
                met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                row[f"excess_{w}"] = met["net"]["excess_cum_vs_ew_bh"]
                if w == "fresh":
                    row["turnover_fresh"] = met["trading"]["avg_daily_turnover"]
                u = met.get("usage") or met.get("llm_usage") or {}
                row[f"tokens_M_{w}"] = (u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)) / 1e6
                dec = pd.read_parquet(d / "decisions.parquet")
                ics += daily_ics(dec, snap, H)
            if not ok:
                rows.append(row)
                continue
            v = np.array(ics)
            row["ic20_pooled"] = float(v.mean())
            row["ic20_t"] = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v) / H)))
            parts = [backtest(pd.read_parquet(runs / w / run / "decisions.parquet"), snap, K, "rank", 10, 50)
                     for w, snap in snaps.items()]
            s = stats(pd.concat(parts))
            row["ls_sharpe"], row["ls_p"] = s["sharpe"], s["p_boot"]
            rows.append(row)
    df = pd.DataFrame(rows)
    out = runs / "cross_model_table.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    show = df.copy()
    for c in ("excess_orig", "excess_fresh"):
        show[c] = (show[c] * 100).round(1)
    print(show.round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
