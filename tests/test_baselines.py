"""Tests for the regression baselines."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from mmmrecovery.baselines import ols_roi_geo, ols_roi_national

CHANNELS = ["tv", "search"]
TRUE_COEF = {"tv": 0.8, "search": 2.4}


def _linear_panel(noise_sd: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """A panel where per-capita revenue is exactly linear in per-capita spend."""
    rng = np.random.default_rng(seed)
    geos, weeks = 6, 40
    population = rng.uniform(1e5, 1e6, size=geos)
    rows = []
    for g in range(geos):
        geo_level = rng.normal(10, 1)
        for t in range(weeks):
            spend_pc = {c: rng.uniform(0.1, 0.5) for c in CHANNELS}
            price = rng.standard_normal()
            week_effect = 0.5 * np.sin(t / 5)
            revenue_pc = (geo_level + week_effect - 0.6 * price
                          + sum(TRUE_COEF[c] * spend_pc[c] for c in CHANNELS)
                          + rng.normal(0, noise_sd))
            rows.append({
                "geo": f"g{g}", "time": f"2024-{t:03d}", "population": population[g],
                "revenue": revenue_pc * population[g], "price_index": price,
                **{f"{c}_spend": spend_pc[c] * population[g] for c in CHANNELS},
            })
    return pd.DataFrame(rows)


def test_geo_ols_recovers_linear_spend_coefficients_exactly():
    data = _linear_panel()

    est = ols_roi_geo(data, CHANNELS, controls=["price_index"]).set_index("channel")

    for channel, coef in TRUE_COEF.items():
        assert est.loc[channel, "roi_mean"] == pytest.approx(coef, abs=1e-8)


def test_geo_ols_interval_contains_the_estimate_and_widens_with_noise():
    quiet = ols_roi_geo(_linear_panel(noise_sd=0.05), CHANNELS, ["price_index"])
    noisy = ols_roi_geo(_linear_panel(noise_sd=0.5), CHANNELS, ["price_index"])

    assert (quiet["roi_lo"] <= quiet["roi_mean"]).all()
    assert (quiet["roi_mean"] <= quiet["roi_hi"]).all()
    quiet_width = (quiet["roi_hi"] - quiet["roi_lo"]).mean()
    noisy_width = (noisy["roi_hi"] - noisy["roi_lo"]).mean()
    assert noisy_width > quiet_width


def test_geo_ols_reports_90_percent_intervals_clustered_by_geo():
    data = _linear_panel(noise_sd=0.5)

    est = ols_roi_geo(data, CHANNELS, ["price_index"]).set_index("channel")

    per_capita = data.assign(revenue=data["revenue"] / data["population"],
                             **{c: data[f"{c}_spend"] / data["population"] for c in CHANNELS})
    fit = smf.ols("revenue ~ tv + search + price_index + C(geo) + C(time)", per_capita).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(data["geo"])[0]})
    for channel in CHANNELS:
        half_width = est.loc[channel, "roi_hi"] - est.loc[channel, "roi_mean"]
        assert half_width == pytest.approx(1.6449 * fit.bse[channel], rel=1e-3)


def test_national_ols_recovers_linear_spend_coefficients_exactly():
    rng = np.random.default_rng(1)
    weeks = 80
    t = np.arange(weeks)
    national = pd.DataFrame({
        "geo": "national",
        "time": [f"w{i:03d}" for i in t],
        "tv_spend": rng.uniform(1e5, 5e5, weeks),
        "search_spend": rng.uniform(1e5, 5e5, weeks),
        "price_index": rng.standard_normal(weeks),
        "season_sin": np.sin(2 * np.pi * t / 52),
        "season_cos": np.cos(4 * np.pi * t / 52),
        "trend": t / 52,
    })
    national["revenue"] = (5e6 + 2e5 * national["season_sin"] + 1e5 * national["trend"]
                           - 3e4 * national["price_index"]
                           + 0.8 * national["tv_spend"] + 2.4 * national["search_spend"])

    controls = ["price_index", "season_sin", "season_cos", "trend"]
    est = ols_roi_national(national, CHANNELS, controls).set_index("channel")

    for channel, coef in TRUE_COEF.items():
        assert est.loc[channel, "roi_mean"] == pytest.approx(coef, rel=1e-8)
