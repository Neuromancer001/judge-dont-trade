"""Signal decay curves: rank IC of each run's saved signals vs the h-day forward return relative to the
universe mean, for h in {1, 5, 10, 20}. No LLM calls.

    python -m analysis.ic_curves --window orig [--runs glob]
Writes runs/<window>/_summary/ic_curves.csv and ic_curves.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sbplus import load_config
from sbplus.env import Snapshot

H = (1, 5, 10, 20)


def curve(dec: pd.DataFrame, snap: Snapshot) -> dict:
    o = snap.tr_open
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    out = {}
    for h in H:
        ics = []
        for d, g in dec.dropna(subset=["signal"]).groupby("date"):
            i = pos[d]
            if i + h >= len(dates):
                continue
            s = g.set_index("symbol")["signal"].astype(float)
            if s.nunique() < 3:
                continue
            f = o.iloc[i + h][s.index] / o.iloc[i][s.index] - 1
            ics.append(spearmanr(s, f - f.mean()).statistic)
        v = np.array([x for x in ics if np.isfinite(x)])
        if len(v) > 2 * h:
            se = v.std(ddof=1) / np.sqrt(len(v) / h)
            out[h] = (float(v.mean()), float(se))
    return out


def label(name: str) -> str:
    name = name.replace("__deepseek-chat__s0", "").replace("__none__s0", "")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--runs", default=None)
    a = ap.parse_args()
    cfg = load_config()
    snap = Snapshot(Path(cfg["paths"]["snapshots"]) / a.window)
    root = Path(cfg["paths"]["runs"]) / a.window
    rows = []
    for rd in sorted(glob.glob(a.runs or str(root / "*"))):
        rd = Path(rd)
        if re.search(r"__d\d+$", rd.name) or not (rd / "decisions.parquet").exists() or "cachetest" in rd.name:
            continue
        dec = pd.read_parquet(rd / "decisions.parquet")
        if dec["signal"].isna().all():
            continue
        c = curve(dec, snap)
        for h, (m, se) in c.items():
            rows.append({"run": label(rd.name), "h": h, "ic": m, "se": se})
    df = pd.DataFrame(rows)
    out = root / "_summary"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "ic_curves.csv", index=False)
    wide = df.pivot(index="run", columns="h", values="ic")
    se = df.pivot(index="run", columns="h", values="se")
    show = wide.round(3).astype(str) + " ±" + (1.96 * se).round(2).astype(str)
    pd.set_option("display.width", 220)
    print(f"IC vs h-day relative forward return ({a.window}); ± = 95% half-width (effective n = days/h)")
    print(show.to_string())
    fig, ax = plt.subplots(figsize=(8, 5))
    main_runs = [r for r in wide.index if "__" not in r or r.startswith("b0_factor")]
    for r in main_runs:
        ax.plot(list(wide.columns), wide.loc[r].values, marker="o", label=r)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("horizon h (trading days)")
    ax.set_ylabel("mean daily rank IC")
    ax.set_title(f"Signal decay curves [{a.window}]")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "ic_curves.png", dpi=200)
    print(f"-> {out / 'ic_curves.png'}")


if __name__ == "__main__":
    main()
