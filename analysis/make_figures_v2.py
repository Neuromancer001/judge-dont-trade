"""Polished figures for report & poster (v2): one consistent palette, role-coloured, direct labels.

Colour semantics (validated with the dataviz palette checker; low-contrast hues always carry direct labels):
  LLM role:  trader  #eb6834 (orange) | analyst #2a78d6 (blue) | researcher #1baf7a (aqua) | baseline #8a8984 (gray)
  Model:     DeepSeek #6250d6 (violet) | Qwen #eda100 (yellow) | GPT-4.1-mini #c2407e (magenta) | Gemini #159a9c (teal)
             [only where the model is the identity]
Illustrations in figures/art/ were generated with Codex image generation.

    python -m analysis.make_figures_v2
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analysis.make_figures import (DS, QW, FRAMEWORKS, RUNS_DIR, SNAP, FIG, TAB, daily_ics, metrics, pooled_ic,
                                   run_dir, table_cross_model, table_main)
from sbplus.metrics import daily_returns, ew_buy_and_hold

ROLE = {"trader": "#eb6834", "judge": "#2a78d6", "research": "#1baf7a", "base": "#8a8984"}
GP, GE = "gpt-4.1-mini", "gemini-2.5-flash"
MODELS4 = [(DS, "DeepSeek"), (QW, "Qwen"), (GP, "GPT-4.1-mini"), (GE, "Gemini")]
SHORT = {DS: "DS", QW: "Qwen", GP: "GPT", GE: "Gem."}
MODEL = {DS: "#6250d6", QW: "#eda100", GP: "#c2407e", GE: "#159a9c"}
JUDGE_LS = {DS: "-", QW: "--", GP: "-.", GE: (0, (1, 1.2))}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ART = FIG / "art"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 150, "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def tint(hex_, a=0.16):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(1 - a * (1 - c / 255) for c in (r, g, b))


# ---------------------------------------------------------------- 1. design space with role icons
def fig_design_space():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.set_xlim(0, 3.75)
    ax.set_ylim(0, 3.55)
    ax.axis("off")
    ax.grid(False)
    cols = [("Trader", "LLM sets the trades", "icon_trader.png", "trader"),
            ("Analyst", "LLM scores; rules trade", "icon_analyst.png", "judge"),
            ("Researcher", "LLM writes the rules", "icon_researcher.png", "research")]
    for j, (t, sub, icon, role) in enumerate(cols):
        x = 1.25 + j * 0.95
        if (ART / icon).exists():
            img = plt.imread(ART / icon)[..., :3]
            alpha = (img.min(axis=2) < 0.95).astype(float)[..., None]  # drop the off-white backdrop
            img = np.concatenate([img, alpha], axis=2)
            ax.add_artist(AnnotationBbox(OffsetImage(img, zoom=0.075), (x, 3.12), frameon=False))
        ax.text(x, 2.62, t, ha="center", va="center", fontsize=9.5, weight="bold", color=ROLE[role])
        ax.text(x, 2.45, sub, ha="center", va="center", fontsize=7, color=INK2)
    rows = ["Single agent", "Debate / review", "Evidence-\nweighted"]
    for i, t in enumerate(rows):
        ax.text(0.7, 1.95 - i * 0.72, t, ha="right", va="center", fontsize=8, weight="bold", color=INK)
    cells = {(0, 0): ("L1 single-call\nL2 ReAct (+tools)", "trader", False),
             (1, 0): ("L3 TradingAgents-style\nanalysts → debate\n→ PM → risk", "trader", False),
             (0, 1): ("L4 analyst + rules\n★ L4-F:\nfundamentals only", "judge", True),
             (2, 1): ("L6 specialists weighted\nby realised IC", "judge", False),
             (0, 2): ("L5 strategist\n(weekly strategy)", "research", False),
             (1, 2): ("L7 quant team\npropose → backtest\n→ review → evolve", "research", False)}
    for (r, c), (t, role, star) in cells.items():
        x, y = 0.83 + c * 0.95, 1.68 - r * 0.72
        ax.add_patch(FancyBboxPatch((x - 0.02, y), 0.9, 0.56, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    fc=tint(ROLE[role]), ec=ROLE[role], lw=2.2 if star else 0.8))
        ax.text(x + 0.43, y + 0.28, t, ha="center", va="center", fontsize=6.6, color=INK,
                weight="bold" if star else "normal")
    ax.text(3.72, 0.02, "★ robust out of sample (4 models × 2 windows)", ha="right", va="bottom", fontsize=6.5, color=INK2)
    save(fig, "design_space")


# ---------------------------------------------------------------- 2. StockBench+ pipeline + timeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.grid(False)
    boxes = [("Frozen PIT\nsnapshot", "prices\nSEC filings by\nfiling date\nnews before t", "#8a8984"),
             ("PIT view", "every timestamp\n< decision day t\nasserted, logged,\nunit-tested", "#8a8984"),
             ("Agent L1–L7", "same data,\nprompts, model;\nonly the\narchitecture varies", "#2a78d6"),
             ("Executor", "trade at open of t\n10 bps per side\nno leverage\n≤ 20% per stock", "#8a8984"),
             ("Evaluation", "excess vs EW\nIC at 1/5/10/20 d\nmomentum-neutral IC\nlong–short, bootstrap", "#1baf7a")]
    xs = [0.05, 2.05, 4.05, 6.05, 8.05]
    for (t, s, col), x in zip(boxes, xs):
        ax.add_patch(FancyBboxPatch((x, 1.65), 1.8, 1.75, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=tint(col, 0.12), ec=col, lw=1.2))
        ax.text(x + 0.9, 3.08, t, ha="center", va="center", fontsize=7.8, weight="bold", color=INK)
        ax.text(x + 0.9, 2.2, s, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.25)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + 1.85, 2.5), (x + 2.0, 2.5), arrowstyle="-|>", mutation_scale=10, color=INK2))
    # timeline
    y = 0.75
    ax.plot([0.3, 9.7], [y, y], color=INK2, lw=1)
    spans = [(0.4, 3.6, "dev window 2025-03..06\n(StockBench period; tariff crash)", "#8a8984"),
             (6.2, 9.6, "held-out window 2026-07..10\n(after all models' release)", "#2a78d6")]
    for a, b, t, col in spans:
        ax.add_patch(FancyBboxPatch((a, y - 0.13), b - a, 0.26, boxstyle="round,pad=0,rounding_size=0.1", fc=col, ec="none", alpha=0.85))
        ax.text((a + b) / 2, y - 0.3, t, ha="center", va="top", fontsize=6.5, color=INK)
    ax.annotate("iterate designs", (2.0, y + 0.18), xytext=(2.0, y + 0.55), ha="center", fontsize=6.5, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    ax.text(4.9, y + 0.1, "freeze all\nconfigurations", ha="center", va="bottom", fontsize=6.5, color=INK, weight="bold")
    ax.plot([4.9, 4.9], [y - 0.2, y + 0.08], color=INK, lw=1.5)
    ax.annotate("run once", (7.9, y + 0.18), xytext=(7.9, y + 0.55), ha="center", fontsize=6.5, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    save(fig, "pipeline")


# ---------------------------------------------------------------- 3. leak: AAPL P/E static snapshot vs point-in-time
def fig_leak():
    up = Path("stockbench/storage/cache/stock_indicators")
    rows = []
    for f in sorted(up.glob("AAPL_2025-*.json")):
        d = f.stem.split("_")[1]
        if "2025-03-03" <= d <= "2025-06-30":
            rows.append((d, json.loads(f.read_text()).get("pe_ratio")))
    sb = pd.Series(dict(rows)).sort_index()
    fund = pd.read_parquet(Path("data/snapshots/orig/fundamentals.parquet"))
    pit = fund[(fund.symbol == "AAPL") & (fund.date >= "2025-03-03") & (fund.date <= "2025-06-30")].set_index("date")["pe_ttm"]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.plot(pd.to_datetime(pit.index), pit.values, color=ROLE["judge"], lw=2)
    ax.plot(pd.to_datetime(sb.index), sb.values, color=ROLE["trader"], lw=2, ls="--")
    ax.text(pd.Timestamp("2025-06-20"), pit.iloc[-1] - 1.2, "StockBench+\n(filed before t)", color=INK, fontsize=6.5, ha="right", va="top")
    ax.text(pd.Timestamp("2025-03-05"), sb.iloc[0] + 0.8, "StockBench cache (one snapshot)", color=INK, fontsize=6.5, va="bottom")
    ax.axvline(pd.Timestamp("2025-05-02"), color=INK2, lw=0.8, ls=":")
    ax.text(pd.Timestamp("2025-05-03"), ax.get_ylim()[0] + 0.5, "10-Q filed\n2025-05-02", fontsize=6, color=INK2)
    ax.set_ylabel("AAPL P/E (TTM)")
    ax.tick_params(axis="x", labelsize=6.5)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "leak_pe")


# ---------------------------------------------------------------- 4. excess by framework (role colours)
def fig_excess():
    labs, dev, test, cols = [], [], [], []
    for lab, tpl, fam in FRAMEWORKS:
        a, b = metrics("orig", tpl), metrics("fresh", tpl)
        if a and b:
            labs.append(lab)
            dev.append(a["net"]["excess_cum_vs_ew_bh"] * 100)
            test.append(b["net"]["excess_cum_vs_ew_bh"] * 100)
            cols.append(ROLE["base" if fam == "base" else fam])
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    x = np.arange(len(labs))
    ax.bar(x - 0.21, dev, 0.38, color=[tint(c, 0.45) for c in cols], edgecolor="white", linewidth=1)
    ax.bar(x + 0.21, test, 0.38, color=cols, edgecolor="white", linewidth=1)
    for xi, v in zip(x, test):
        ax.text(xi + 0.21, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("excess vs equal weight (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=tint(ROLE["judge"], 0.45), label="dev window (light)"), Patch(fc=ROLE["judge"], label="held-out window (solid; labelled)"),
                       Patch(fc=ROLE["trader"], label="LLM = trader"), Patch(fc=ROLE["judge"], label="LLM = analyst"),
                       Patch(fc=ROLE["research"], label="LLM = researcher"), Patch(fc=ROLE["base"], label="no LLM")],
              fontsize=6.3, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "excess_by_framework")


# ---------------------------------------------------------------- 5. cumulative excess curves
def cum_excess(w, tpl, m):
    p = run_dir(w, tpl, m) / "nav.parquet"
    if not p.exists():
        return None
    nav = pd.read_parquet(p)
    r = daily_returns(nav, 1e5)
    b = ew_buy_and_hold(SNAP[w], list(nav["date"]), 10)
    b.index = r.index
    return pd.Series(((1 + r).cumprod() - (1 + b).cumprod()).values * 100, index=pd.to_datetime(nav["date"]))


def fig_cum_excess():
    series = [(f"L4-F fundamentals ({ml})", "l4_ours__{m}__s0__info_fund", m, ROLE["judge"], JUDGE_LS[m]) for m, ml in MODELS4]
    series += [("L1 single-call (DeepSeek)", "l1_single__{m}__s0", DS, ROLE["trader"], "-"),
               ("L3 multi-agent (DeepSeek)", "l3_multi__{m}__s0", DS, ROLE["trader"], ":"),
               ("L7 quant team (DeepSeek)", "l7_quant_team__{m}__s0", DS, ROLE["research"], "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, w, title in zip(axes, ("orig", "fresh"), ("dev window (2025)", "held-out window (2026)")):
        for lab, tpl, m, col, ls in series:
            s = cum_excess(w, tpl, m)
            if s is None:
                continue
            ax.plot(s.index, s.values, linestyle=ls, color=col, lw=1.8, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        if w == "orig":
            ax.axvspan(pd.Timestamp("2025-04-02"), pd.Timestamp("2025-04-09"), color=GRID, alpha=0.8, lw=0)
            ax.text(pd.Timestamp("2025-04-06"), -3.7, "tariff shock", fontsize=6, ha="center", color=INK2)
    axes[0].set_ylabel("cumulative excess vs EW (pp)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.3, bbox_to_anchor=(0.5, -0.17))
    save(fig, "cum_excess")


# ---------------------------------------------------------------- 6. behaviour (model is the identity)
def fig_behaviour():
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    pts = [("L1", "l1_single__{m}__s0", "o"), ("L3", "l3_multi__{m}__s0", "s"), ("L4-F", "l4_ours__{m}__s0__info_fund", "^")]
    for m, mlab in MODELS4:
        for lab, tpl, mk in pts:
            xs, ys = [], []
            for w in ("orig", "fresh"):
                mm = metrics(w, tpl, m)
                if mm:
                    xs.append(mm["trading"]["avg_daily_turnover"])
                    ys.append(mm["trading"]["avg_cash_weight"] * 100)
            ax.plot(xs, ys, color=MODEL[m], lw=0.8, alpha=0.6)
            ax.scatter(xs, ys, marker=mk, color=MODEL[m], s=40, edgecolor="white", linewidth=1, zorder=3)
            if lab == "L4-F":
                if m == QW:
                    ax.annotate("L4-F · all four models\n(rules execute)", (xs[-1], ys[-1]), fontsize=6, xytext=(14, 30),
                                textcoords="offset points", color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
                continue
            off = {("L1", DS): (9, 1), ("L1", QW): (-4, -14), ("L3", DS): (6, 0), ("L3", QW): (-30, 8),
                   ("L1", GP): (6, -2), ("L3", GP): (6, 2), ("L1", GE): (12, -6), ("L3", GE): (6, -3)}[(lab, m)]
            ax.annotate(f"{lab} · {SHORT[m]}", (xs[-1], ys[-1]), fontsize=6, xytext=off, textcoords="offset points", color=INK)
    ax.set_xlabel("average daily turnover")
    ax.set_ylabel("average cash (%)")
    ax.set_ylim(-1, 56)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MODEL[m], label=ml) for m, ml in MODELS4],
              loc="center right", bbox_to_anchor=(1.0, 0.52), fontsize=6, handletextpad=0.2, borderaxespad=0.2)
    ax.text(0.98, 0.97, "● L1   ■ L3   ▲ L4-F\n(two points = two windows)", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
    save(fig, "behaviour")


# ---------------------------------------------------------------- 7. IC decay
def fig_ic_decay():
    H = [1, 5, 10, 20]
    series = [(f"L4-F ({ml})", "l4_ours__{m}__s0__info_fund", m, ROLE["judge"], JUDGE_LS[m]) for m, ml in MODELS4]
    series += [("Factor, no LLM", "b0_factor_tilt__none__s0__multi", DS, ROLE["base"], "-"),
               ("L1 single-call (DeepSeek)", "l1_single__{m}__s0", DS, ROLE["trader"], "-"),
               ("L3 multi-agent (DeepSeek)", "l3_multi__{m}__s0", DS, ROLE["trader"], ":")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, w, title in zip(axes, ("orig", "fresh"), ("dev window", "held-out window")):
        for lab, tpl, m, col, ls in series:
            ys = [daily_ics(w, tpl, h, m).mean() for h in H]
            ax.plot(H, ys, linestyle=ls, marker="o", ms=4, color=col, label=lab, markeredgecolor="white")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(H)
        ax.set_xlim(0, 21.5)
        ax.set_xlabel("horizon h (trading days)")
    axes[0].set_ylabel("mean cross-sectional rank IC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.3, bbox_to_anchor=(0.5, -0.26))
    save(fig, "ic_decay")


# ---------------------------------------------------------------- 8. information ablation
def fig_info_ablation():
    rows = []
    for m, mlab in MODELS4:
        for w, wl in (("orig", "dev"), ("fresh", "held-out")):
            for t, tl in (("info_fund", "fundamentals only"), ("info_all", "+ prices & news")):
                mm = metrics(w, "l4_ours__{m}__s0__" + t, m)
                if mm:
                    rows.append({"group": f"{SHORT[m]}\n{'test' if wl == 'held-out' else wl}", "info": tl, "excess": mm["net"]["excess_cum_vs_ew_bh"] * 100,
                                 "turn": mm["trading"]["avg_daily_turnover"],
                                 "ic20": daily_ics(w, "l4_ours__{m}__s0__" + t, 20, m).mean()})
    df = pd.DataFrame(rows)
    groups = list(dict.fromkeys(df.group))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, col, lab in zip(axes, ("excess", "ic20", "turn"), ("excess vs EW (%)", "20-day rank IC", "daily turnover")):
        x = np.arange(len(groups))
        for k, (tl, c) in enumerate((("fundamentals only", ROLE["judge"]), ("+ prices & news", ROLE["trader"]))):
            v = [df[(df.group == g) & (df["info"] == tl)][col].mean() for g in groups]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=tl, edgecolor="white", linewidth=1)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([g.split(chr(10))[1] for g in groups], fontsize=5.6)
        for i in range(0, len(groups), 2):  # model name centred under its dev/test pair
            ax.text(i + 0.5, -0.17, groups[i].split(chr(10))[0], transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=6.3, color=INK)
        ax.set_title(lab, fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "info_ablation")


# ---------------------------------------------------------------- 9. cost vs skill
def fig_cost_skill():
    pts = [("L1", "l1_single__{m}__s0", "trader"), ("L2", "l2_react__{m}__s0", "trader"), ("L3", "l3_multi__{m}__s0", "trader"),
           ("L4", "l4_ours__{m}__s0", "judge"), ("L4-F", "l4_ours__{m}__s0__info_fund", "judge"),
           ("L6", "l6_ensemble__{m}__s0", "judge"), ("L5", "l5_strategist__{m}__s0", "research"),
           ("L7", "l7_quant_team__{m}__s0", "research")]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for lab, tpl, role in pts:
        mm = metrics("fresh", tpl)
        if not mm:
            continue
        tok = (mm["usage"]["prompt_tokens"] + mm["usage"]["completion_tokens"]) / 1e6
        ic, t = pooled_ic(tpl, 20)
        ax.scatter(tok, ic, s=40 + 900 * mm["trading"]["avg_daily_turnover"], color=ROLE[role], alpha=0.85,
                   edgecolor="white", linewidth=1.2, zorder=3)
        off = {"L2": (-16, 6), "L3": (7, -4), "L4-F": (8, -3), "L1": (8, -2)}.get(lab, (7, 2))
        ax.annotate(lab, (tok, ic), fontsize=6.5, xytext=off, textcoords="offset points", color=INK)
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("tokens per 86-day run (millions, log)")
    ax.set_ylabel("pooled 20-day rank IC")
    ax.text(0.02, 0.80, "bubble area ∝ daily turnover\norange = trader\nblue = analyst\naqua = researcher",
            transform=ax.transAxes, fontsize=5.8, va="top", ha="left", color=INK2)
    save(fig, "cost_skill")


# ---------------------------------------------------------------- 10. long-short heatmap (diverging, gray midpoint)
def fig_longshort():
    settings = [("rank_k1_c10", "1d"), ("rank_k5_c0", "5d, 0bp"), ("rank_k5_c10", "5d"), ("rank_k5_c25", "5d, 25bp"),
                ("top5_k5_c10", "top/bot 5"), ("rank_k10_c10", "10d"), ("rank_k20_c10", "20d")]
    names = ["LLM fundamentals-only", "factor multi", "factor value", "L6 track-record", "L7 quant team",
             "L4 analyst+rules", "L2 ReAct", "L5 strategist", "L1 single-call", "L3 multi-agent", "random (seed 0)"]
    M = np.full((len(names), len(settings)), np.nan)
    for j, (tag, _) in enumerate(settings):
        p = RUNS_DIR / f"longshort_{tag}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d = d[d.window == "pooled"].set_index("name")
            for i, n in enumerate(names):
                if n in d.index:
                    M[i, j] = d.at[n, "sharpe"]
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.grid(False)
    im = ax.imshow(M, cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    for i in range(len(names)):
        for j in range(len(settings)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(M[i, j]) > 2 else INK)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([s[1] for s in settings], rotation=35, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("pooled long–short Sharpe", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "longshort_heatmap")


# ---------------------------------------------------------------- 11. L7 research journal
def fig_l7_journal():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    cols = {"ACCEPTED": ROLE["research"], "REJECTED": "#cfceca", "RETIRED": ROLE["trader"]}
    for ax, w, title in zip(axes, ("orig", "fresh"), ("dev window", "held-out window")):
        p = RUNS_DIR / w / "l7_quant_team__deepseek-chat__s0" / "agent_meta.jsonl"
        recs = []
        for line in open(p):
            m = json.loads(line)
            if m.get("reviewed"):
                c = {k: 0 for k in cols}
                for j in m.get("journal", []):
                    v = j["verdict"].split(" ")[0]
                    if v in c:
                        c[v] += 1
                recs.append((m["date"], c, len(m.get("library", []))))
        x = np.arange(len(recs))
        bottom = np.zeros(len(recs))
        for k, col in cols.items():
            v = np.array([r[1][k] for r in recs])
            ax.bar(x, v, 0.7, bottom=bottom, color=col, edgecolor="white", linewidth=1, label=k.lower())
            bottom += v
        ax.plot(x, [r[2] for r in recs], color=INK, lw=1.2, marker="o", ms=3, label="library size")
        ax.set_xticks(x[::3])
        ax.set_xticklabels([r[0][5:] for r in recs][::3], fontsize=6)
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("factors per weekly review")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.3, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "l7_journal")


def main():
    for f in (fig_design_space, fig_pipeline, fig_leak, fig_excess, fig_cum_excess, fig_behaviour, fig_ic_decay,
              fig_info_ablation, fig_cost_skill, fig_longshort, fig_l7_journal, table_main, table_cross_model):
        f()
        print("done:", f.__name__)


if __name__ == "__main__":
    main()
