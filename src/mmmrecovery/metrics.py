"""Score ROI estimates against the simulator's ground truth."""

from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr


def score(truth: pd.DataFrame, estimates: pd.DataFrame) -> pd.DataFrame:
    """Join estimates to the true ROI and add error and interval coverage.

    ``estimates`` needs ``channel``, ``roi_mean``, ``roi_lo`` and ``roi_hi``.
    Coverage is missing when a method gives no interval.
    """
    true = truth[["channel", "roi"]].rename(columns={"roi": "true_roi"})
    out = estimates.merge(true, on="channel", how="left", validate="many_to_one")
    if out["true_roi"].isna().any():
        raise ValueError("estimates contain channels missing from the truth table")
    out["error"] = out["roi_mean"] - out["true_roi"]
    out["abs_pct_error"] = out["error"].abs() / out["true_roi"]
    has_interval = out["roi_lo"].notna() & out["roi_hi"].notna()
    inside = (out["roi_lo"] <= out["true_roi"]) & (out["true_roi"] <= out["roi_hi"])
    out["covered"] = inside.where(has_interval).astype("boolean")
    return out


def _per_run(group: pd.DataFrame) -> pd.Series:
    """Metrics for one method on one simulated dataset."""
    best_true = group.loc[group["true_roi"].idxmax(), "channel"]
    best_est = group.loc[group["roi_mean"].idxmax(), "channel"]
    rank_corr = spearmanr(group["roi_mean"], group["true_roi"]).statistic
    return pd.Series({
        "mape": group["abs_pct_error"].mean(),
        "coverage": group["covered"].astype("Float64").mean(),
        "rank_corr": rank_corr,
        "best_channel_found": float(best_true == best_est),
    })


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Average the per-dataset metrics for each method.

    Coverage is the share of channel ROIs whose interval contains the truth;
    ``best_channel_found`` is the share of datasets where the method's top
    channel is the true top channel.
    """
    keys = ["method", "seed"] if "seed" in scored.columns else ["method"]
    runs = scored.groupby(keys).apply(_per_run, include_groups=False).reset_index()
    columns = ["mape", "coverage", "rank_corr", "best_channel_found"]
    return runs.groupby("method")[columns].mean().reset_index()
