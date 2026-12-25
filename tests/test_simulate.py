"""Tests for the ground-truth marketing-mix simulator."""

import numpy as np
import pandas as pd
import pytest

from mmmrecovery.simulate import (
    Channel,
    SimConfig,
    _flighting,
    aggregate_to_national,
    geometric_adstock,
    hill,
    simulate,
)

SMALL = SimConfig(n_geos=4, n_weeks=30)


def test_adstock_spreads_an_impulse_with_normalized_geometric_weights():
    impulse = np.zeros((1, 6))
    impulse[0, 0] = 1.0

    out = geometric_adstock(impulse, alpha=0.5, max_lag=2)

    weights = np.array([1.0, 0.5, 0.25]) / 1.75
    np.testing.assert_allclose(out[0, :3], weights)
    np.testing.assert_allclose(out[0, 3:], 0.0)


def test_adstock_with_zero_decay_returns_the_input():
    x = np.arange(12, dtype=float).reshape(2, 6)

    np.testing.assert_allclose(geometric_adstock(x, alpha=0.0, max_lag=8), x)


def test_adstock_window_is_capped_by_series_length():
    # Like Meridian, the window is min(max_lag + 1, n_times): a 3-week series
    # with max_lag 8 normalizes over 3 weights, not 9.
    impulse = np.array([[1.0, 0.0, 0.0]])

    out = geometric_adstock(impulse, alpha=0.5, max_lag=8)

    np.testing.assert_allclose(out[0], np.array([1.0, 0.5, 0.25]) / 1.75)


def test_hill_is_half_saturated_at_ec_and_bounded():
    x = np.array([0.0, 0.5, 1.5, 3.0, 100.0])

    y = hill(x, ec=1.5, slope=2.0)

    assert y[2] == pytest.approx(0.5)
    assert y[0] == 0.0
    assert np.all(np.diff(y) > 0)
    assert np.all(y < 1.0)


def test_channel_contributions_hit_the_target_roi_exactly():
    sim = simulate(SMALL, seed=1)

    for row in sim.truth.itertuples():
        assert row.contribution / row.spend == pytest.approx(row.roi, rel=1e-12)


def test_revenue_decomposes_into_its_components():
    sim = simulate(SMALL, seed=2)

    rebuilt = sim.components.sum(axis=1)

    np.testing.assert_allclose(rebuilt.to_numpy(), sim.data["revenue"].to_numpy())


def test_media_component_totals_match_truth_contributions():
    sim = simulate(SMALL, seed=3)

    for row in sim.truth.itertuples():
        total = sim.components[f"media_{row.channel}"].sum()
        assert total == pytest.approx(row.contribution, rel=1e-12)


def test_same_seed_reproduces_and_new_seed_changes_the_data():
    a = simulate(SMALL, seed=7).data
    b = simulate(SMALL, seed=7).data
    c = simulate(SMALL, seed=8).data

    pd.testing.assert_frame_equal(a, b)
    assert not a["revenue"].equals(c["revenue"])


def test_data_has_one_row_per_geo_week_and_expected_columns():
    sim = simulate(SMALL, seed=4)
    names = [ch.name for ch in SMALL.channels]

    assert len(sim.data) == SMALL.n_geos * SMALL.n_weeks
    expected = {"geo", "time", "population", "revenue", "price_index"}
    expected |= {f"{n}_impressions" for n in names} | {f"{n}_spend" for n in names}
    assert expected <= set(sim.data.columns)
    assert (sim.data[[f"{n}_spend" for n in names]] >= 0).all().all()
    assert (sim.data["revenue"] > 0).all()


def test_dark_weeks_produce_zero_media_for_that_channel():
    config = SimConfig(
        n_geos=3,
        n_weeks=40,
        channels=(
            Channel("tv", roi=1.0, alpha=0.5, ec=1.0, slope=1.0,
                    cost_per_unit=0.02, units_per_capita=10.0, off_week_share=0.5),
            Channel("search", roi=2.0, alpha=0.1, ec=1.0, slope=1.0,
                    cost_per_unit=0.5, units_per_capita=0.5),
        ),
    )

    data = simulate(config, seed=5).data
    weekly_tv = data.groupby("time")["tv_impressions"].sum()

    assert (weekly_tv == 0).sum() == 20
    assert (data["search_impressions"] > 0).all()


def test_invalid_channel_settings_are_rejected():
    with pytest.raises(ValueError, match="alpha"):
        Channel("bad", roi=1.0, alpha=1.0, ec=1.0, slope=1.0,
                cost_per_unit=0.1, units_per_capita=1.0)
    with pytest.raises(ValueError, match="roi"):
        Channel("bad", roi=-0.5, alpha=0.2, ec=1.0, slope=1.0,
                cost_per_unit=0.1, units_per_capita=1.0)


def test_national_aggregation_preserves_totals_and_adds_time_controls():
    sim = simulate(SMALL, seed=6)

    national = aggregate_to_national(sim.data)

    assert len(national) == SMALL.n_weeks
    assert national["geo"].nunique() == 1
    assert national["revenue"].sum() == pytest.approx(sim.data["revenue"].sum())
    assert national["tv_spend"].sum() == pytest.approx(sim.data["tv_spend"].sum())
    assert national["population"].iloc[0] == pytest.approx(
        sim.data.groupby("geo")["population"].first().sum()
    )
    assert {"season_sin1", "season_cos1", "season_sin2", "season_cos2", "trend"} <= set(
        national.columns
    )


def test_two_channels_flighting_correlates_at_the_square_of_the_shared_correlation():
    channels = tuple(
        Channel(name, roi=1.0, alpha=0.1, ec=1.0, slope=1.0, cost_per_unit=0.1, units_per_capita=1.0)
        for name in ("a", "b")
    )
    config = SimConfig(n_weeks=100_000, channels=channels, media_correlation=0.6)

    flights = np.log(_flighting(np.random.default_rng(0), config))

    assert np.corrcoef(flights)[0, 1] == pytest.approx(0.36, abs=0.02)
