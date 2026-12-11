"""Tests for evaluating budget plans against the true response curves."""

import numpy as np
import pytest

from mmmrecovery.planning import (
    channel_revenue,
    linear_plan,
    marginal_roi,
    plan_lift,
    true_optimal_plan,
)
from mmmrecovery.simulate import SimConfig, simulate

SIM = simulate(SimConfig(n_geos=5, n_weeks=40), seed=11)
N_CHANNELS = len(SIM.config.channels)
BOUNDS = (0.7, 1.3)


def test_current_plan_reproduces_the_true_contributions():
    revenue = channel_revenue(SIM, np.ones(N_CHANNELS))

    np.testing.assert_allclose(revenue, SIM.truth["contribution"].to_numpy(), rtol=1e-12)


def test_more_spend_adds_revenue_with_diminishing_returns():
    base = channel_revenue(SIM, np.ones(N_CHANNELS))
    doubled = channel_revenue(SIM, np.full(N_CHANNELS, 2.0))

    assert np.all(doubled > base)
    assert np.all(doubled < 2 * base)


def test_true_optimal_plan_keeps_the_budget_and_bounds_and_beats_current():
    spend = SIM.truth["spend"].to_numpy()

    multipliers = true_optimal_plan(SIM, BOUNDS)

    assert multipliers @ spend == pytest.approx(spend.sum(), rel=1e-6)
    assert np.all(multipliers >= BOUNDS[0] - 1e-9)
    assert np.all(multipliers <= BOUNDS[1] + 1e-9)
    assert plan_lift(SIM, multipliers) > 0


def test_linear_plan_moves_budget_from_lowest_to_highest_roi():
    spend = np.array([100.0, 100.0, 100.0])
    roi = np.array([0.5, 3.0, 1.0])

    multipliers = linear_plan(roi, spend, BOUNDS)

    np.testing.assert_allclose(multipliers, [0.7, 1.3, 1.0], atol=1e-9)
    assert multipliers @ spend == pytest.approx(spend.sum())


def test_plan_lift_is_zero_for_the_current_plan():
    assert plan_lift(SIM, np.ones(N_CHANNELS)) == pytest.approx(0.0, abs=1e-6)


def test_marginal_roi_is_below_average_roi_where_the_curve_is_concave():
    truth = SIM.truth.set_index("channel")
    marginal = dict(zip(truth.index, marginal_roi(SIM)))

    # Slope-1 Hill curves are concave from zero spend, so the next dollar earns less.
    for channel in SIM.config.channels:
        if channel.slope == 1.0:
            assert 0.0 < marginal[channel.name] < truth.loc[channel.name, "roi"]


def test_marginal_roi_predicts_the_revenue_from_a_small_extra_spend():
    spend = SIM.truth["spend"].to_numpy()
    step = 0.001
    multipliers = np.ones(N_CHANNELS)
    multipliers[0] += step

    gain = channel_revenue(SIM, multipliers)[0] - channel_revenue(SIM, np.ones(N_CHANNELS))[0]

    assert gain == pytest.approx(marginal_roi(SIM)[0] * step * spend[0], rel=0.01)
