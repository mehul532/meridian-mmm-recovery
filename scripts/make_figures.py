"""Draw the README figures from the CSVs written by run_study.py.

    python scripts/make_figures.py --reports reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = [
    "OLS, national",
    "OLS, geo + week effects",
    "Meridian, national",
    "Meridian, geo, weekly effects",
    "Meridian, geo, 14 knots",
    "Meridian, geo, 14 knots + search lift test",
]
MERIDIAN_BLUE = "#257de0"
OLS_ORANGE = "#f47230"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SEED_DOT = "#191919"
DPI = 200
BAR_HEIGHT = 0.35
CHANNEL_LABELS = {"tv": "TV", "search": "Search", "social": "Social", "display": "Display"}


def _color(method: str) -> str:
    return MERIDIAN_BLUE if method.startswith("Meridian") else OLS_ORANGE


def _style(ax: plt.Axes) -> None:
    ax.grid(axis="x", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)


def _reference_line(ax: plt.Axes, x: float, label: str) -> None:
    ax.axvline(x, color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(label, xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(3, 2),
                textcoords="offset points", color=TEXT_SECONDARY, fontsize=8, va="bottom")


def _legend(fig: plt.Figure) -> None:
    handles = [
        plt.Line2D([], [], color=MERIDIAN_BLUE, marker="o", linewidth=2, label="Meridian"),
        plt.Line2D([], [], color=OLS_ORANGE, marker="o", linewidth=2, label="OLS baseline"),
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2, fontsize=9,
               labelcolor=TEXT)


def roi_recovery(scored: pd.DataFrame, seed: int, out: Path) -> None:
    """One forest plot per channel: each method's ROI and 90% interval vs the truth."""
    data = scored[scored["seed"] == seed]
    channels = list(dict.fromkeys(data["channel"]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    rows = list(range(len(METHODS)))[::-1]
    for ax, channel in zip(axes.flat, channels):
        part = data[data["channel"] == channel].set_index("method")
        for row, method in zip(rows, METHODS):
            est = part.loc[method]
            ax.plot([est["roi_lo"], est["roi_hi"]], [row, row], color=_color(method),
                    linewidth=2, solid_capstyle="round", zorder=2)
            ax.scatter(est["roi_mean"], row, s=64, color=_color(method),
                       edgecolors="white", linewidths=2, zorder=3)
        true_roi = part["true_roi"].iloc[0]
        _reference_line(ax, true_roi, f"true ROI {true_roi:g}")
        ax.set_title(CHANNEL_LABELS.get(channel, channel), loc="left", color=TEXT,
                     fontsize=11, pad=14)
        ax.set_yticks(rows, METHODS, color=TEXT, fontsize=9)
        ax.set_xlim(left=min(0, data["roi_lo"].min()))
        _style(ax)
    fig.suptitle(f"Estimated vs. true channel ROI, simulated dataset {seed}",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.text(0.01, 0.01, "ROI = revenue per $1 of spend. Dot: estimate (posterior mean for "
             "Meridian). Line: 90% interval. Dashed: true ROI.",
             color=TEXT_SECONDARY, fontsize=8)
    _legend(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def _bars_with_seeds(ax: plt.Axes, per_seed: pd.DataFrame, value: str, scale: float) -> None:
    rows = list(range(len(METHODS)))[::-1]
    for row, method in zip(rows, METHODS):
        values = per_seed.loc[per_seed["method"] == method, value] * scale
        ax.barh(row, values.mean(), height=BAR_HEIGHT, color=_color(method), zorder=2)
        ax.scatter(values, [row] * len(values), s=14, color=SEED_DOT, zorder=3)
    ax.set_yticks(rows, METHODS, color=TEXT, fontsize=9)
    _style(ax)


def summary_metrics(scored: pd.DataFrame, out: Path) -> None:
    """Average ROI error and interval coverage per method, with one dot per dataset."""
    per_seed = scored.groupby(["method", "seed"]).agg(
        mape=("abs_pct_error", "mean"),
        coverage=("covered", lambda s: s.astype("Float64").mean()),
    ).reset_index()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    _bars_with_seeds(left, per_seed, "mape", 100)
    left.set_title("Mean absolute ROI error (%)", loc="left", color=TEXT, fontsize=11, pad=14)
    _bars_with_seeds(right, per_seed, "coverage", 100)
    right.set_xlim(0, 100)
    _reference_line(right, 90, "nominal 90%")
    right.set_title("True ROI inside the 90% interval (%)", loc="left", color=TEXT,
                    fontsize=11, pad=14)
    fig.text(0.01, 0.01, "Bars: average over simulated datasets. Dots: one dataset each.",
             color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def budget_lift(plans: pd.DataFrame, out: Path) -> None:
    """Share of the achievable revenue lift each method's budget plan delivers."""
    model_plans = plans[plans["method"].isin(METHODS)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _bars_with_seeds(ax, model_plans, "lift_share", 100)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    _reference_line(ax, 100, "true optimum")
    fig.suptitle("Extra revenue from each method's budget plan, as % of the best possible plan",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.text(0.01, 0.01, "Fixed total budget; each channel may move ±30%. Lift judged with the "
             "true response curves. Bars: average over datasets. Dots: one dataset each.",
             color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=0, help="dataset for the ROI figure")
    args = parser.parse_args()

    figures = args.reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    scored = pd.read_csv(args.reports / "roi_estimates.csv")
    scored["covered"] = scored["covered"].astype("boolean")
    plans = pd.read_csv(args.reports / "plans.csv")

    roi_recovery(scored, args.seed, figures / "roi_recovery.png")
    summary_metrics(scored, figures / "summary_metrics.png")
    budget_lift(plans, figures / "budget_lift.png")


if __name__ == "__main__":
    main()
