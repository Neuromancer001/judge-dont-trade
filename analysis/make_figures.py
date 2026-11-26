"""Final figures and LaTeX tables for the report and poster (no LLM calls).

    python -m analysis.make_figures        -> report/figures/*.pdf|png, report/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sbplus import load_config
from sbplus.env import Snapshot
from analysis.longshort import backtest, stats

CFG = load_config()
RUNS_DIR = Path(CFG["paths"]["runs"])
OUT = Path(__file__).resolve().parent.parent / "report"
FIG, TAB = OUT / "figures", OUT / "tables"
SNAP = {w: Snapshot(Path(CFG["paths"]["snapshots"]) / w) for w in ("orig", "fresh")}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})
C = {"ds": "#2b6cb0", "qw": "#dd6b20", "base": "#718096", "good": "#2f855a", "bad": "#c53030"}

DS = "deepseek-chat"
QW = "qwen3.5-flash"
FRAMEWORKS = [  # (label, run template, family)
    ("EW buy&hold", "b0_ew_bh__none__s0", "base"),
    ("Factor (multi)", "b0_factor_tilt__none__s0__multi", "base"),
    ("L1 single-call", "l1_single__{m}__s0", "trader"),
    ("L2 ReAct", "l2_react__{m}__s0", "trader"),
    ("L3 multi-agent", "l3_multi__{m}__s0", "trader"),
    ("L4 analyst+rules", "l4_ours__{m}__s0", "judge"),
    ("L4-F fund.-only", "l4_ours__{m}__s0__info_fund", "judge"),
    ("L5 strategist", "l5_strategist__{m}__s0", "research"),
    ("L6 track-record", "l6_ensemble__{m}__s0", "judge"),
    ("L7 quant team", "l7_quant_team__{m}__s0", "research"),
]


def run_dir(w, tpl, m=DS):
    return RUNS_DIR / w / tpl.format(m=m)


def metrics(w, tpl, m=DS):
    p = run_dir(w, tpl, m) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def daily_ics(w, tpl, h, m=DS):
    p = run_dir(w, tpl, m) / "decisions.parquet"
    if not p.exists():
        return np.array([])
    s = SNAP[w]
    o = s.tr_open
    dates = list(o.index)
    pos = {d: i for i, d in enumerate(dates)}
    v = []
    for d, g in pd.read_parquet(p).dropna(subset=["signal"]).groupby("date"):
        i = pos[d]
        if i + h >= len(dates):
            continue
        x = g.set_index("symbol")["signal"].astype(float)
        if x.nunique() < 3:
            continue
        f = o.iloc[i + h][x.index] / o.iloc[i][x.index] - 1
        v.append(spearmanr(x, f - f.mean()).statistic)
    return np.array([a for a in v if np.isfinite(a)])


def pooled_ic(tpl, h, m=DS):
    v = np.concatenate([daily_ics(w, tpl, h, m) for w in ("orig", "fresh")])
    if len(v) < 3 * h:
        return np.nan, np.nan
    se = v.std(ddof=1) / np.sqrt(len(v) / h)
    return float(v.mean()), float(v.mean() / se)


# ---------------------------------------------------------------- Fig 1: design space
def fig_design_space():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.set_xlim(0, 3.6)
    ax.set_ylim(0, 3)
    ax.axis("off")
    cols = ["Trader\n(LLM sets trades)", "Analyst\n(LLM scores;\nrules trade)", "Strategist /\nResearcher\n(LLM writes rules)"]
    rows = ["Single agent", "Debate / review", "Evidence-weighted"]
    for j, t in enumerate(cols):
        ax.text(1.0 + j, 2.98, t, ha="center", va="top", fontsize=7.5, weight="bold")
    for i, t in enumerate(rows):
        ax.text(0.45, 2.0 - i * 0.75, t, ha="right", va="center", fontsize=8, weight="bold")
    cells = {(0, 0): ("L1 single-call\nL2 ReAct (+tools)", "bad"), (1, 0): ("L3 TradingAgents-style\nanalysts→debate→PM→risk", "bad"),
             (0, 1): ("L4 analyst+rules\nL4-F fundamentals-only", "good"), (2, 1): ("L6 specialists weighted\nby realised IC", "base"),
             (0, 2): ("L5 strategist\n(weekly strategy)", "base"), (1, 2): ("L7 quant team\npropose→backtest→review", "base")}
    for (r, c), (t, k) in cells.items():
        x, y = 0.55 + c, 1.68 - r * 0.75
        ax.add_patch(plt.Rectangle((x, y), 0.9, 0.62, fc=C[k], alpha=0.15, ec=C[k]))
        ax.text(x + 0.45, y + 0.31, t, ha="center", va="center", fontsize=7)
    fig.savefig(FIG / "design_space.pdf")
    fig.savefig(FIG / "design_space.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2: excess return by framework, both windows
def fig_excess():
    rows = []
    for lab, tpl, fam in FRAMEWORKS:
        for w in ("orig", "fresh"):
            m = metrics(w, tpl)
            if m:
                rows.append({"label": lab, "window": w, "excess": m["net"]["excess_cum_vs_ew_bh"] * 100})
    df = pd.DataFrame(rows).pivot(index="label", columns="window", values="excess").reindex([f[0] for f in FRAMEWORKS])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["orig"], 0.4, label="dev window (2025-03..06)", color="#a0aec0")
    ax.bar(x + 0.2, df["fresh"], 0.4, label="held-out window (2026-07..10)", color=C["ds"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("excess vs equal-weight (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "excess_by_framework.pdf")
    fig.savefig(FIG / "excess_by_framework.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3: IC decay curves
def fig_ic_decay():
    H = [1, 5, 10, 20]
    series = [("L4-F fund.-only (DeepSeek)", "l4_ours__{m}__s0__info_fund", DS, C["ds"], "-"),
              ("L4-F fund.-only (Qwen)", "l4_ours__{m}__s0__info_fund", QW, C["qw"], "-"),
              ("Factor (multi), no LLM", "b0_factor_tilt__none__s0__multi", DS, C["base"], "--"),
              ("L1 single-call", "l1_single__{m}__s0", DS, C["bad"], ":"),
              ("L3 multi-agent", "l3_multi__{m}__s0", DS, "#805ad5", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, w, title in zip(axes, ("orig", "fresh"), ("dev window", "held-out window")):
        for lab, tpl, m, col, ls in series:
            ys = [daily_ics(w, tpl, h, m).mean() for h in H]
            ax.plot(H, ys, ls, marker="o", ms=3, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(H)
        ax.set_xlabel("horizon h (trading days)")
    axes[0].set_ylabel("mean cross-sectional rank IC")
    axes[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.savefig(FIG / "ic_decay.pdf")
    fig.savefig(FIG / "ic_decay.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4: information ablation
def fig_info_ablation():
    rows = []
    for m, mlab in ((DS, "DeepSeek"), (QW, "Qwen")):
        for w, wl in (("orig", "dev"), ("fresh", "test")):
            for t, tl in (("info_fund", "fundamentals only"), ("info_all", "+ prices & news")):
                mm = metrics(w, "l4_ours__{m}__s0__" + t, m)
                if mm:
                    rows.append({"group": f"{mlab}\n{wl}".replace("DeepSeek", "DS"), "info": tl, "excess": mm["net"]["excess_cum_vs_ew_bh"] * 100,
                                 "turn": mm["trading"]["avg_daily_turnover"],
                                 "ic20": daily_ics(w, "l4_ours__{m}__s0__" + t, 20, m).mean()})
    df = pd.DataFrame(rows)
    groups = list(dict.fromkeys(df.group))
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.2))
    for ax, col, lab in zip(axes, ("excess", "ic20", "turn"), ("excess vs EW (%)", "20-day IC", "daily turnover")):
        x = np.arange(len(groups))
        for k, (tl, c) in enumerate((("fundamentals only", C["good"]), ("+ prices & news", C["bad"]))):
            v = [df[(df.group == g) & (df["info"] == tl)][col].mean() for g in groups]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=tl)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=6.5)
        ax.set_title(lab, fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(FIG / "info_ablation.pdf")
    fig.savefig(FIG / "info_ablation.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5: behaviour (turnover vs cash), both models
def fig_behaviour():
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    pts = [("L1", "l1_single__{m}__s0", "o"), ("L3", "l3_multi__{m}__s0", "s"), ("L4-F", "l4_ours__{m}__s0__info_fund", "^")]
    for m, col in ((DS, C["ds"]), (QW, C["qw"])):
        for lab, tpl, mk in pts:
            for w in ("orig", "fresh"):
                mm = metrics(w, tpl, m)
                if mm:
                    ax.scatter(mm["trading"]["avg_daily_turnover"], mm["trading"]["avg_cash_weight"] * 100, marker=mk,
                               color=col, s=28, alpha=0.85)
            mm = metrics("fresh", tpl, m)
            if mm:
                ax.annotate(lab, (mm["trading"]["avg_daily_turnover"], mm["trading"]["avg_cash_weight"] * 100),
                            fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.scatter([], [], color=C["ds"], label="DeepSeek V4-Flash")
    ax.scatter([], [], color=C["qw"], label="Qwen3.5-Flash")
    ax.set_xlabel("avg daily turnover")
    ax.set_ylabel("avg cash (%)")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(FIG / "behaviour.pdf")
    fig.savefig(FIG / "behaviour.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 6: long-short sensitivity heatmap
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
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    im = ax.imshow(M, cmap="RdBu", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([s[1] for s in settings], rotation=35, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6.5)
    for i in range(len(names)):
        for j in range(len(settings)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("pooled long-short Sharpe", fontsize=7)
    fig.savefig(FIG / "longshort_heatmap.pdf")
    fig.savefig(FIG / "longshort_heatmap.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- Tables
def table_main():
    lines = [r"\begin{tabular}{l rr rr r r r}", r"\toprule",
             r" & \multicolumn{2}{c}{Excess vs EW (\%)} & \multicolumn{2}{c}{IC$_5$} & & & \\",
             r"Framework & dev & held-out & dev & held-out & Turnover & Cash (\%) & Tok.(M) \\", r"\midrule"]
    for lab, tpl, fam in FRAMEWORKS:
        a, b = metrics("orig", tpl), metrics("fresh", tpl)
        if not (a and b):
            continue
        i1, i2 = daily_ics("orig", tpl, 5), daily_ics("fresh", tpl, 5)
        f = lambda x: "--" if len(x) == 0 else f"{x.mean():+.3f}"
        tok = (b.get("usage", {}).get("prompt_tokens", 0) + b.get("usage", {}).get("completion_tokens", 0)) / 1e6
        lines.append(f"{lab.replace('&', chr(92) + '&')} & {a['net']['excess_cum_vs_ew_bh']*100:+.1f} & {b['net']['excess_cum_vs_ew_bh']*100:+.1f} & "
                     f"{f(i1)} & {f(i2)} & {b['trading']['avg_daily_turnover']:.3f} & {b['trading']['avg_cash_weight']*100:.0f} & "
                     f"{tok:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "main_results.tex").write_text("\n".join(lines))


def table_cross_model():
    lines = [r"\begin{tabular}{ll rr rr r}", r"\toprule",
             r"Model & Config & Exc.\ dev & Exc.\ held-out & IC$_{20}$ pooled ($t$) & L/S Sharpe 20d ($p$) & Turnover \\", r"\midrule"]
    models = ((DS, "DeepSeek V4-Flash"), (QW, "Qwen3.5-Flash"), ("gpt-4.1-mini", "GPT-4.1-mini"),
              ("gemini-2.5-flash", "Gemini 2.5 Flash"))
    for m, ml in models:
        for lab, tpl in (("L4-F fundamentals-only", "l4_ours__{m}__s0__info_fund"), ("L4 + prices \\& news", "l4_ours__{m}__s0__info_all"),
                         ("L1 single-call", "l1_single__{m}__s0"), ("L3 multi-agent", "l3_multi__{m}__s0")):
            a, b = metrics("orig", tpl, m), metrics("fresh", tpl, m)
            if not (a and b):
                continue
            ic, t = pooled_ic(tpl, 20, m)
            parts = [backtest(pd.read_parquet(run_dir(w, tpl, m) / "decisions.parquet"), SNAP[w], 20, "rank", 10, 50)
                     for w in ("orig", "fresh")]
            st = stats(pd.concat(parts))
            lines.append(f"{ml if lab.startswith('L4-F') else ''} & {lab} & {a['net']['excess_cum_vs_ew_bh']*100:+.1f} & {b['net']['excess_cum_vs_ew_bh']*100:+.1f} & "
                         f"{ic:+.3f} ({t:.2f}) & {st['sharpe']:.2f} ({st['p_boot']:.3f}) & {b['trading']['avg_daily_turnover']:.3f} \\\\")
        lines.append(r"\midrule" if m != models[-1][0] else "")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "cross_model.tex").write_text("\n".join(x for x in lines if x != ""))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    for f in (fig_design_space, fig_excess, fig_ic_decay, fig_info_ablation, fig_behaviour, fig_longshort,
              table_main, table_cross_model):
        f()
        print("done:", f.__name__)


if __name__ == "__main__":
    main()
