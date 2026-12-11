"""Regression baselines that read ROI straight off a linear spend coefficient.

These are the "simple model" benchmarks a mix model has to beat. They regress
revenue on same-week spend, so they ignore carryover and diminishing returns;
a spend coefficient is then incremental revenue per dollar, i.e. an ROI.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

CONFIDENCE_LEVEL = 0.90
HAC_MAX_LAGS = 4


def _roi_frame(result, channels: list[str], columns: list[str]) -> pd.DataFrame:
    """Spend coefficients and their intervals as an ROI table."""
    conf = result.conf_int(alpha=1.0 - CONFIDENCE_LEVEL)
    return pd.DataFrame({
        "channel": channels,
        "roi_mean": [result.params[c] for c in columns],
        "roi_lo": [conf.loc[c, 0] for c in columns],
        "roi_hi": [conf.loc[c, 1] for c in columns],
    })


def ols_roi_geo(data: pd.DataFrame, channels: list[str], controls: list[str]) -> pd.DataFrame:
    """Per-capita revenue on per-capita spend with geo and week fixed effects.

    Standard errors are clustered by geo.
    """
    per_capita = data["population"].to_numpy()
    spend_cols = [f"{c}_spend" for c in channels]
    X = data[spend_cols].div(per_capita, axis=0)
    X = pd.concat([
        X,
        data[controls],
        pd.get_dummies(data["geo"], prefix="geo", drop_first=True, dtype=float),
        pd.get_dummies(data["time"], prefix="week", drop_first=True, dtype=float),
    ], axis=1)
    X = sm.add_constant(X)
    y = data["revenue"].to_numpy() / per_capita
    groups = pd.factorize(data["geo"])[0]
    result = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return _roi_frame(result, channels, spend_cols)


def ols_roi_national(data: pd.DataFrame, channels: list[str], controls: list[str]) -> pd.DataFrame:
    """National revenue on spend plus controls, with Newey-West standard errors."""
    spend_cols = [f"{c}_spend" for c in channels]
    X = sm.add_constant(data[spend_cols + controls].astype(float))
    y = data["revenue"].to_numpy(dtype=float)
    result = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAX_LAGS})
    return _roi_frame(result, channels, spend_cols)


def tag(estimates: pd.DataFrame, method: str, seed: int) -> pd.DataFrame:
    """Label an ROI table with the method and the simulation seed."""
    return estimates.assign(method=method, seed=seed)[
        ["method", "seed", "channel", "roi_mean", "roi_lo", "roi_hi"]
    ]
