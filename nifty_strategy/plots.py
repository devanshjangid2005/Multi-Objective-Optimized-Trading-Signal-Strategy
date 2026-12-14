"""Charts for the README and the notebook (matplotlib, static PNG).

Colours are the first slots of a colour-blind-checked categorical palette,
always in the same order (four at most, and the fourth only for lines);
text stays in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK_2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def _style(ax) -> None:
    ax.grid(True, axis="y", color=GRID, lw=1, ls="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelcolor=INK_2)


def _plt():
    import matplotlib

    if matplotlib.get_backend().lower() not in ("module://matplotlib_inline.backend_inline",):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    return plt


def equity_chart(series: dict[str, pd.Series], title: str, subtitle: str,
                 path: Path | None = None):
    """Growth of 1 rupee (log scale) and drawdown for up to four daily return
    series, given in a fixed order: {name: returns}."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [2.3, 1]})
    fig.patch.set_facecolor("white")
    for (name, r), color in zip(series.items(), SLOTS, strict=False):
        equity = (1 + r).cumprod()
        top.plot(equity.index, equity.to_numpy(), color=color, lw=2, solid_joinstyle="round",
                 label=f"{name}: {equity.iloc[-1]:.2f}x")
        path_ = np.concatenate([[1.0], equity.to_numpy()])
        dd = (path_ / np.maximum.accumulate(path_) - 1)[1:]
        bottom.plot(equity.index, dd * 100, color=color, lw=2, solid_joinstyle="round")

    top.set_yscale("log")
    top.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    top.yaxis.set_minor_formatter(NullFormatter())
    top.axhline(1, color=AXIS, lw=1)
    bottom.axhline(0, color=AXIS, lw=1)
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    for ax, label in ((top, "Growth of 1 rupee (log scale)"), (bottom, "Drawdown")):
        _style(ax)
        ax.set_ylabel(label, color=INK_2)
    legend = top.legend(loc="upper left", frameon=False, fontsize=9.5)
    for text in legend.get_texts():
        text.set_color(INK)

    fig.suptitle(title, x=0.06, y=0.975, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.06, 0.925, subtitle, color=INK_2, fontsize=9.5, ha="left")
    fig.tight_layout(rect=(0.03, 0, 0.97, 0.915))
    if path is not None:
        fig.savefig(path, dpi=150, facecolor="white")
    return fig


def pareto_chart(tuning: dict, default_score: dict | None = None, path: Path | None = None,
                 min_exposure: float = 0.0):
    """Every NSGA-II candidate on validation: CAGR after costs against worst
    drawdown, with the Pareto front and the chosen candidate highlighted.
    ``min_exposure`` is the floor the choice used (see tuning.calmar_choice)."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.patch.set_facecolor("white")
    allc = pd.DataFrame(tuning["all_candidates"])
    front = pd.DataFrame(tuning["pareto_front"]).sort_values("max_drawdown")
    chosen = tuning["chosen"]

    ax.axhline(0, color=AXIS, lw=1)
    ax.scatter(allc["max_drawdown"] * 100, allc["cagr"] * 100, s=34, color=MUTED,
               edgecolors="white", linewidths=1, label=f"All candidates scored ({len(allc)})", zorder=2)
    ax.plot(front["max_drawdown"] * 100, front["cagr"] * 100, color=SLOTS[0], lw=2, zorder=3)
    ax.scatter(front["max_drawdown"] * 100, front["cagr"] * 100, s=46, color=SLOTS[0],
               edgecolors="white", linewidths=1.5, label=f"Pareto front ({len(front)})", zorder=4)
    if default_score is not None:
        ax.scatter([default_score["max_drawdown"] * 100], [default_score["cagr"] * 100], s=80,
                   marker="s", color=SLOTS[2], edgecolors="white", linewidths=1.5,
                   label="Default XGBoost settings", zorder=5)
    ax.scatter([chosen["max_drawdown"] * 100], [chosen["cagr"] * 100], s=150, marker="D",
               color=SLOTS[1], edgecolors="white", linewidths=2, zorder=6,
               label="Chosen: best CAGR / drawdown"
                     + (f" among those {min_exposure:.0%}+ invested" if min_exposure else ""))
    ax.annotate(f"CAGR {chosen['cagr'] * 100:.1f}%, drawdown {chosen['max_drawdown'] * 100:.1f}%",
                (chosen["max_drawdown"] * 100, chosen["cagr"] * 100), xytext=(-14, 42),
                textcoords="offset points", ha="right", va="bottom", color=INK, fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.9},
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1, "shrinkB": 7}, zorder=7)

    _style(ax)
    ax.grid(True, axis="x", color=GRID, lw=1, ls="-")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Worst drawdown on validation (closer to 0 is better)", color=INK_2)
    ax.set_ylabel("Return per year after costs (CAGR)", color=INK_2)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK)
    v = tuning["validation_windows"]
    fig.suptitle("NSGA-II search on the validation period only", x=0.06, ha="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.text(0.06, 0.9, f"{tuning['evaluations']} XGBoost settings, each scored by a walk-forward "
             f"backtest with costs, {v[0][:7]} to {pd.Timestamp(v[-1]) + pd.DateOffset(months=3, days=-1):%Y-%m}",
             color=INK_2, fontsize=9.5, ha="left")
    fig.tight_layout(rect=(0.03, 0, 0.97, 0.89))
    if path is not None:
        fig.savefig(path, dpi=150, facecolor="white")
    return fig


def luck_chart(tests: list[dict], title: str, path: Path | None = None):
    """Histogram of the random strategies' growth of 1 rupee, one panel per
    luck test, with the strategy's own result marked."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, len(tests), figsize=(10, 4.6), squeeze=False)
    fig.patch.set_facecolor("white")
    names = {"common": "One random switch for all stocks",
             "independent": "A random switch per stock"}
    for ax, test in zip(axes[0], tests, strict=True):
        finals = np.asarray(test["random_final_multiples"])
        counts, _, _ = ax.hist(finals, bins=40, color=MUTED, edgecolor="white", linewidth=0.8,
                               label=f"{test['draws']:,} random strategies")
        ax.axvline(test["strategy_final_multiple"], color=SLOTS[1], lw=2.5,
                   label=f"Strategy: {test['strategy_final_multiple']:.2f}x")
        ax.set_ylim(0, counts.max() * 1.35)  # room for the notes above the bars
        ax.set_title(names.get(test["variant"], test["variant"]), color=INK, fontsize=10.5,
                     loc="left")
        ax.text(0.02, 0.97, f"The strategy beats {test['percentile']:.0f}% of them",
                transform=ax.transAxes, va="top", color=INK, fontsize=9.5, zorder=5,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
        _style(ax)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
        ax.set_xlabel("Growth of 1 rupee after costs", color=INK_2)
        legend = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), frameon=False,
                           fontsize=8.5)
        for text in legend.get_texts():
            text.set_color(INK)
    axes[0][0].set_ylabel("Number of random strategies", color=INK_2)
    first = tests[0]
    fig.suptitle(title, x=0.06, y=0.975, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.06, 0.905, f"Same days, stocks, costs, time invested ({first['exposure']:.0%}) and "
             f"switching rate as the strategy; only the timing is random. "
             f"{first['first_day'][:7]} to {first['last_day'][:7]}.",
             color=INK_2, fontsize=9.5, ha="left")
    fig.tight_layout(rect=(0.03, 0, 0.97, 0.9))
    if path is not None:
        fig.savefig(path, dpi=150, facecolor="white")
    return fig
