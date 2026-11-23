"""Figures for poster/report from all full runs of a window.

    python -m analysis.plots --window orig
Outputs to runs/<window>/_summary/: nav_curves.png, cost_vs_excess.png, pairwise_vs_l1.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sbplus import load_config
from sbplus.env import Snapshot
from sbplus.metrics import daily_returns, ew_buy_and_hold, paired_test

ORDER = ["b0_ew_bh", "b0_momentum", "b0_random", "l1_single", "l2_react", "l3_multi", "l4_ours"]
LABEL = {"b0_ew_bh": "EW buy&hold", "b0_momentum": "Momentum", "b0_random": "Random", "l1_single": "L1 single-call",
         "l2_react": "L2 ReAct", "l3_multi": "L3 multi-agent", "l4_ours": "L4 ours"}


def load_runs(root: Path, init: float):
    runs = {}
    for mf in sorted(root.glob("*/metrics.json")):
        if re.search(r"__d\d+$", mf.parent.name):
            continue
        m = json.loads(mf.read_text())
        r = m["run"]
        key = (r["agent"] + (f"[{r['tag']}]" if r.get("tag") else ""), r["model"] or "-")
        nav = pd.read_parquet(mf.parent / "nav.parquet")
        runs.setdefault(key, []).append({"seed": r["seed"], "ret": daily_returns(nav, init), "m": m})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    a = ap.parse_args()
    cfg = load_config()
    init = cfg["execution"]["initial_cash"]
    root = Path(cfg["paths"]["runs"]) / a.window
    out = root / "_summary"
    out.mkdir(exist_ok=True)
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / a.window)
    runs = load_runs(root, init)
    keys = sorted([k for k in runs if k[1] in ("-", a.model) and k[0] != "b0_cash"],
                  key=lambda k: (ORDER.index(k[0].split("[")[0]) if k[0].split("[")[0] in ORDER else 99, k[0]))

    # 1) seed-averaged NAV curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for k in keys:
        rs = pd.concat([x["ret"] for x in runs[k]], axis=1)
        nav = (1 + rs).cumprod()
        idx = pd.to_datetime(nav.index)
        lab = LABEL.get(k[0], k[0]) + (f" (n={rs.shape[1]})" if rs.shape[1] > 1 else "")
        line, = ax.plot(idx, nav.mean(axis=1), label=lab, lw=2.2 if k[0].startswith("l4") else 1.4)
        if rs.shape[1] > 1:
            ax.fill_between(idx, nav.min(axis=1), nav.max(axis=1), color=line.get_color(), alpha=0.12)
    ax.axhline(1, color="grey", lw=0.6)
    ax.set_title(f"StockBench+ [{a.window}] {a.model}: NAV (seed mean, band = min..max)")
    ax.set_ylabel("NAV (start = 1)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "nav_curves.png", dpi=200)

    # 2) cost (tokens) vs excess return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k in keys:
        if not k[0].startswith("l"):
            continue
        ex = [x["m"]["net"]["excess_cum_vs_ew_bh"] for x in runs[k]]
        tok = [(x["m"]["usage"]["prompt_tokens"] + x["m"]["usage"]["completion_tokens"]) / 1e6 for x in runs[k]]
        ax.scatter(tok, ex, alpha=0.4)
        ax.errorbar(sum(tok) / len(tok), sum(ex) / len(ex), fmt="o", ms=8, label=LABEL.get(k[0], k[0]))
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("tokens per run (M)")
    ax.set_ylabel("excess return vs EW buy&hold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cost_vs_excess.png", dpi=200)

    # 3) pairwise tests of seed-averaged daily returns vs L1 and vs EW
    def avg(k):
        return pd.concat([x["ret"] for x in runs[k]], axis=1).mean(axis=1)
    l1 = ("l1_single", a.model)
    b = ew_buy_and_hold(snap, snap.days, cfg["execution"]["cost_bps"])
    rows = []
    for k in keys:
        r = avg(k)
        bb = b.copy()
        bb.index = r.index
        row = {"agent": k[0], "n_seeds": len(runs[k]), **{f"vsEW_{kk}": v for kk, v in paired_test(r, bb).items()}}
        if l1 in runs and k != l1:
            row.update({f"vsL1_{kk}": v for kk, v in paired_test(r, avg(l1)).items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pairwise.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=[c for c in df.columns if "ci95" in c]).round(4).to_string(index=False))
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
