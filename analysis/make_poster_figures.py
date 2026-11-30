"""Poster versions of the v2 figures: same data and computations, larger text, re-laid out for A0.

The report figures (make_figures_v2) are sized for a two-column paper; placed at a fixed width on the poster,
their smallest text ends up at 11-15 pt.  These variants keep every number identical (they call the same
helpers) but use larger fonts and shorter labels so the smallest text is about 16-20 pt on the A0 layout.
Output: report/figures/poster/*.pdf|png.  The report figures are untouched.

    python -m analysis.make_poster_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from analysis.make_figures_v2 import (ART, DS, FIG, GRID, INK, INK2, JUDGE_LS, MODEL, MODELS4, QW, GP, GE, ROLE,
                                      SHORT, cum_excess, daily_ics, metrics, pooled_ic, tint)

OUT = FIG / "poster"
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


# ---------------------------------------------------------------- 1. design space
def fig_design_space():
    fig, ax = plt.subplots(figsize=(7.0, 3.45))
    ax.set_xlim(0, 3.75)
    ax.set_ylim(-0.12, 3.68)
    ax.axis("off")
    cols = [("Trader", "LLM sets\nthe trades", "icon_trader.png", "trader"),
            ("Analyst", "LLM scores;\nrules trade", "icon_analyst.png", "judge"),
            ("Researcher", "LLM writes\nthe rules", "icon_researcher.png", "research")]
    for j, (t, sub, icon, role) in enumerate(cols):
        x = 1.25 + j * 0.95
        if (ART / icon).exists():
            img = plt.imread(ART / icon)[..., :3]
            alpha = (img.min(axis=2) < 0.95).astype(float)[..., None]
            ax.add_artist(AnnotationBbox(OffsetImage(np.concatenate([img, alpha], axis=2), zoom=0.06), (x, 3.36), frameon=False))
        ax.text(x, 2.86, t, ha="center", va="center", fontsize=12, weight="bold", color=ROLE[role])
        ax.text(x, 2.55, sub, ha="center", va="center", fontsize=9, color=INK2, linespacing=1.1)
    for i, t in enumerate(["Single\nagent", "Debate /\nreview", "Evidence-\nweighted"]):
        ax.text(0.74, 1.93 - i * 0.72, t, ha="right", va="center", fontsize=10, weight="bold", color=INK, linespacing=1.1)
    cells = {(0, 0): ("L1 single-call\nL2 ReAct (+tools)", "trader", False),
             (1, 0): ("L3 TradingAgents:\nanalysts → debate\n→ PM → risk", "trader", False),
             (0, 1): ("L4 analyst + rules\n★ L4-F:\nfundamentals only", "judge", True),
             (2, 1): ("L6 specialists\nweighted by\nrealised IC", "judge", False),
             (0, 2): ("L5 strategist\n(weekly\nstrategy)", "research", False),
             (1, 2): ("L7 quant team:\npropose → test\n→ review → evolve", "research", False)}
    for (r, c), (t, role, star) in cells.items():
        x, y = 0.80 + c * 0.97, 1.64 - r * 0.72
        ax.add_patch(FancyBboxPatch((x, y), 0.93, 0.62, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    fc=tint(ROLE[role]), ec=ROLE[role], lw=2.4 if star else 0.9))
        ax.text(x + 0.465, y + 0.31, t, ha="center", va="center", fontsize=8.8, color=INK, linespacing=1.12,
                weight="bold" if star else "normal")
    ax.text(3.71, 0.12, "★ robust out of sample (4 models × 2 windows)", ha="right", va="top", fontsize=8.8, color=INK2)
    save(fig, "design_space")


# ---------------------------------------------------------------- 2. StockBench+ pipeline + timeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.set_xlim(-0.08, 10.08)
    ax.set_ylim(0, 3.75)
    ax.axis("off")
    boxes = [("Frozen PIT\nsnapshot", "prices\nfilings by\nfiling date\nnews < t", "#8a8984"),
             ("PIT view", "every\ntimestamp\n< decision\nday t", "#8a8984"),
             ("Agent\nL1–L7", "same data,\nprompts,\nmodel; only\narchitecture", "#2a78d6"),
             ("Executor", "trade at\nopen of t\n10 bps/side\n≤ 20%/stock", "#8a8984"),
             ("Evaluation", "excess vs EW\nIC, 1–20 d\nmomentum-\nneutral IC\nlong–short", "#1baf7a")]
    xs = [0.0, 2.03, 4.06, 6.09, 8.12]
    for (t, s, col), x in zip(boxes, xs):
        ax.add_patch(FancyBboxPatch((x, 1.45), 1.86, 2.25, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=tint(col, 0.12), ec=col, lw=1.3))
        ax.text(x + 0.93, 3.33, t, ha="center", va="center", fontsize=9.5, weight="bold", color=INK, linespacing=1.05)
        ax.text(x + 0.93, 2.97, s, ha="center", va="top", fontsize=8.2, color=INK2, linespacing=1.12)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + 1.88, 2.55), (x + 2.03, 2.55), arrowstyle="-|>", mutation_scale=11, color=INK2))
    y = 0.72
    ax.plot([0.2, 9.8], [y, y], color=INK2, lw=1)
    spans = [(0.3, 3.7, "dev 2025-03..06\n(tariff crash)", "#8a8984"),
             (6.2, 9.7, "held-out 2026-07..10\n(after all models' release)", "#2a78d6")]
    for a, b, t, col in spans:
        ax.add_patch(FancyBboxPatch((a, y - 0.12), b - a, 0.24, boxstyle="round,pad=0,rounding_size=0.1", fc=col, ec="none", alpha=0.85))
        ax.text((a + b) / 2, y - 0.25, t, ha="center", va="top", fontsize=8.5, color=INK, linespacing=1.1)
    ax.annotate("iterate designs", (2.0, y + 0.15), xytext=(2.0, y + 0.42), ha="center", fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    ax.text(4.95, y + 0.1, "freeze all\nconfigurations", ha="center", va="bottom", fontsize=8.5, color=INK, weight="bold")
    ax.plot([4.95, 4.95], [y - 0.2, y + 0.08], color=INK, lw=1.5)
    ax.annotate("run once", (7.95, y + 0.15), xytext=(7.95, y + 0.42), ha="center", fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    save(fig, "pipeline")


# ---------------------------------------------------------------- 3. leak: AAPL P/E static snapshot vs point-in-time
def fig_leak():
    up = Path("stockbench/storage/cache/stock_indicators")
    if not up.exists():
        up = Path("..") / up  # some checkouts keep the original StockBench cache one level up
    rows = [(f.stem.split("_")[1], json.loads(f.read_text()).get("pe_ratio")) for f in sorted(up.glob("AAPL_2025-*.json"))
            if "2025-03-03" <= f.stem.split("_")[1] <= "2025-06-30"]
    sb = pd.Series(dict(rows)).sort_index()
    fund = pd.read_parquet(Path("data/snapshots/orig/fundamentals.parquet"))
    pit = fund[(fund.symbol == "AAPL") & (fund.date >= "2025-03-03") & (fund.date <= "2025-06-30")].set_index("date")["pe_ttm"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(pd.to_datetime(pit.index), pit.values, color=ROLE["judge"], lw=2)
    ax.plot(pd.to_datetime(sb.index), sb.values, color=ROLE["trader"], lw=2.2, ls="--")
    ax.text(pd.Timestamp("2025-03-06"), sb.iloc[0] + 0.6, "StockBench: one snapshot", color=ROLE["trader"], fontsize=9,
            va="bottom", weight="bold")
    ax.text(pd.Timestamp("2025-06-29"), pit.iloc[-1] - 0.9, "StockBench+:\nfiled before t", color=ROLE["judge"], fontsize=9,
            ha="right", va="top", weight="bold", linespacing=1.05)
    ax.axvline(pd.Timestamp("2025-05-02"), color=INK2, lw=0.9, ls=":")
    ax.text(pd.Timestamp("2025-05-04"), 37.2, "10-Q filed\nMay 2", fontsize=8.5, color=INK2, va="top", linespacing=1.05)
    ax.set_ylabel("AAPL P/E (TTM)")
    ax.set_ylim(top=sb.max() + 2.2)
    months(ax)
    save(fig, "leak_pe")


# ---------------------------------------------------------------- 4. cumulative excess curves
def fig_cum_excess():
    series = [(f"L4-F · {ml}", "l4_ours__{m}__s0__info_fund", m, ROLE["judge"], JUDGE_LS[m]) for m, ml in MODELS4]
    series += [("L1 · DeepSeek", "l1_single__{m}__s0", DS, ROLE["trader"], "-"),
               ("L3 · DeepSeek", "l3_multi__{m}__s0", DS, ROLE["trader"], ":"),
               ("L7 · DeepSeek", "l7_quant_team__{m}__s0", DS, ROLE["research"], "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    for ax, w, title in zip(axes, ("orig", "fresh"), ("dev window (2025)", "held-out window (2026)")):
        for lab, tpl, m, col, ls in series:
            s = cum_excess(w, tpl, m)
            if s is not None:
                ax.plot(s.index, s.values, linestyle=ls, color=col, lw=1.9, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, color=INK)
        months(ax)
        if w == "orig":
            ax.axvspan(pd.Timestamp("2025-04-02"), pd.Timestamp("2025-04-09"), color=GRID, alpha=0.8, lw=0)
            ax.text(pd.Timestamp("2025-04-06"), -3.75, "tariff shock", fontsize=8.5, ha="center", color=INK2)
    axes[0].set_ylabel("cum. excess vs EW (pp)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), handlelength=2.2, columnspacing=1.2)
    save(fig, "cum_excess")


# ---------------------------------------------------------------- 5. behaviour (model is the identity)
def fig_behaviour():
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    pts = [("L1", "l1_single__{m}__s0", "o"), ("L3", "l3_multi__{m}__s0", "s"), ("L4-F", "l4_ours__{m}__s0__info_fund", "^")]
    off = {("L1", DS): (10, 3), ("L1", QW): (-8, -15), ("L3", DS): (7, -3), ("L3", QW): (-34, 8),
           ("L1", GP): (7, -1), ("L3", GP): (-8, 8), ("L1", GE): (8, -6), ("L3", GE): (7, -5)}
    for m, mlab in MODELS4:
        for lab, tpl, mk in pts:
            xs, ys = [], []
            for w in ("orig", "fresh"):
                mm = metrics(w, tpl, m)
                if mm:
                    xs.append(mm["trading"]["avg_daily_turnover"])
                    ys.append(mm["trading"]["avg_cash_weight"] * 100)
            ax.plot(xs, ys, color=MODEL[m], lw=0.9, alpha=0.6)
            ax.scatter(xs, ys, marker=mk, color=MODEL[m], s=46, edgecolor="white", linewidth=1, zorder=3)
            if lab == "L4-F":
                if m == QW:
                    ax.annotate("L4-F, all four models\n(rules execute)", (xs[-1], ys[-1]), fontsize=8.2, xytext=(0.19, 16.5),
                                textcoords="data", color=INK, weight="bold",
                                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
                continue
            ax.annotate(f"{lab} · {SHORT[m]}", (xs[-1], ys[-1]), fontsize=8.2, xytext=off[(lab, m)],
                        textcoords="offset points", color=INK)
    ax.set_xlabel("average daily turnover")
    ax.set_ylabel("average cash (%)")
    ax.set_ylim(-1, 56)
    # point labels carry the model names (DS / Qwen / GPT / Gem.); the key explains shapes only
    ax.text(0.98, 0.74, "● L1   ■ L3   ▲ L4-F\n2 points = 2 windows", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, color=INK2, linespacing=1.3)
    save(fig, "behaviour")


# ---------------------------------------------------------------- 6. information ablation
def fig_info_ablation():
    rows = []
    for m, mlab in MODELS4:
        for w in ("orig", "fresh"):
            for t, tl in (("info_fund", "fundamentals only"), ("info_all", "+ prices & news")):
                mm = metrics(w, "l4_ours__{m}__s0__" + t, m)
                if mm:
                    rows.append({"model": SHORT[m], "w": w, "info": tl, "excess": mm["net"]["excess_cum_vs_ew_bh"] * 100,
                                 "turn": mm["trading"]["avg_daily_turnover"],
                                 "ic20": daily_ics(w, "l4_ours__{m}__s0__" + t, 20, m).mean()})
    df = pd.DataFrame(rows)
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    for ax, col, lab in zip(axes, ("excess", "ic20", "turn"), ("excess vs EW (%)", "20-day rank IC", "daily turnover")):
        for i, mdl in enumerate(models):
            for j, w in enumerate(("orig", "fresh")):
                for k, (tl, c) in enumerate((("fundamentals only", ROLE["judge"]), ("+ prices & news", ROLE["trader"]))):
                    v = df[(df.model == mdl) & (df.w == w) & (df["info"] == tl)][col].mean()
                    x = i * 2.4 + j * 0.95 + k * 0.42
                    ax.bar(x, v, 0.42, color=tint(c, 0.5) if w == "orig" else c, edgecolor="white", linewidth=0.6)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks([i * 2.4 + 0.66 for i in range(len(models))])
        ax.set_xticklabels(models)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(lab)
    fig.legend(handles=[Patch(fc=ROLE["judge"], label="fundamentals only"), Patch(fc=ROLE["trader"], label="+ prices & news"),
                        Patch(fc=tint(INK2, 0.5), label="light = dev, dark = held-out")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, "info_ablation")


# ---------------------------------------------------------------- 7. cost vs skill
def fig_cost_skill():
    pts = [("L1", "l1_single__{m}__s0", "trader"), ("L2", "l2_react__{m}__s0", "trader"), ("L3", "l3_multi__{m}__s0", "trader"),
           ("L4", "l4_ours__{m}__s0", "judge"), ("L4-F", "l4_ours__{m}__s0__info_fund", "judge"),
           ("L6", "l6_ensemble__{m}__s0", "judge"), ("L5", "l5_strategist__{m}__s0", "research"),
           ("L7", "l7_quant_team__{m}__s0", "research")]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for lab, tpl, role in pts:
        mm = metrics("fresh", tpl)
        if not mm:
            continue
        tok = (mm["usage"]["prompt_tokens"] + mm["usage"]["completion_tokens"]) / 1e6
        ic, t = pooled_ic(tpl, 20)
        ax.scatter(tok, ic, s=50 + 900 * mm["trading"]["avg_daily_turnover"], color=ROLE[role], alpha=0.85,
                   edgecolor="white", linewidth=1.2, zorder=3)
        o = {"L2": (-22, 8), "L3": (6, 7), "L4-F": (9, -4), "L1": (-6, -17), "L5": (9, -2), "L6": (11, -2)}.get(lab, (8, 2))
        ax.annotate(lab, (tok, ic), fontsize=9, xytext=o, textcoords="offset points", color=INK, weight="bold")
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("tokens per run (millions, log)")
    ax.set_ylabel("pooled 20-day rank IC")
    ax.set_ylim(-0.03, 0.2)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=7, color=ROLE[r], label=l)
                       for r, l in (("trader", "trader"), ("judge", "analyst"), ("research", "researcher"))],
              loc="lower left", bbox_to_anchor=(0.2, 0.1), fontsize=8.2, handletextpad=0.1, labelspacing=0.3,
              title="bubble = turnover",
              title_fontsize=7.8)
    save(fig, "cost_skill")


# extra font multiplier for figures whose poster column has spare room (applied to every text size in the figure)
EXTRA = {"fig_leak": 1.1, "fig_info_ablation": 1.18, "fig_cost_skill": 1.15}


def main():
    from matplotlib.font_manager import FontProperties
    orig = FontProperties.set_size
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_design_space, fig_pipeline, fig_leak, fig_cum_excess, fig_behaviour, fig_info_ablation, fig_cost_skill):
        k = EXTRA.get(f.__name__, 1.0)

        def scaled(self, size, _k=k):
            orig(self, size)
            self._size *= _k
        FontProperties.set_size = scaled
        try:
            f()
        finally:
            FontProperties.set_size = orig
        print("ok", f.__name__, k)


if __name__ == "__main__":
    main()
