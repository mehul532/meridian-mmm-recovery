"""Tests for the study runner's refit rule, with the Meridian fit stubbed out."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mmmrecovery.planning import plan_lift
from mmmrecovery.simulate import SimConfig, simulate

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_study.py"


@pytest.fixture(scope="module")
def run_study():
    spec = importlib.util.spec_from_file_location("run_study", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_fitter(rhats, seeds_used):
    """A stand-in for fit_meridian that returns fits with the given R-hats in turn."""

    def fit(*args, seed, **kwargs):
        seeds_used.append(seed)
        rhat = rhats[len(seeds_used) - 1]
        return SimpleNamespace(max_rhat=rhat, roi_rhat=rhat, worst_param="roi_m",
                               max_divergent_share=0.0, seconds=1.0)

    return fit


def test_refits_with_a_new_seed_until_every_rhat_is_below_the_limit(run_study, monkeypatch):
    seeds_used = []
    monkeypatch.setattr(run_study, "fit_meridian", stub_fitter([6.7, 1.02], seeds_used))

    fit, attempts = run_study.fit_until_converged(None, [], [], None, 3, None, None)

    assert fit.max_rhat == 1.02
    assert [a["max_rhat"] for a in attempts] == [6.7, 1.02]
    assert seeds_used == [3, 3 + run_study.SAMPLER_SEED_STEP]


def test_keeps_the_lowest_rhat_attempt_when_none_converges(run_study, monkeypatch):
    rhats = [2.0, 1.5] + [1.8] * (run_study.MAX_ATTEMPTS - 2)
    seeds_used = []
    monkeypatch.setattr(run_study, "fit_meridian", stub_fitter(rhats, seeds_used))

    fit, attempts = run_study.fit_until_converged(None, [], [], None, 0, None, None)

    assert fit.max_rhat == 1.5
    assert len(attempts) == run_study.MAX_ATTEMPTS


def test_plan_row_scores_a_plan_against_the_best_lift(run_study):
    sim = simulate(SimConfig(n_geos=3, n_weeks=20), seed=0)
    multipliers = np.array([1.1, 1.0, 1.0, 0.9])
    lift = plan_lift(sim, multipliers)

    row = run_study.plan_row(sim, "m", 0, multipliers, best_lift=4 * lift)

    assert row["lift_share"] == pytest.approx(0.25)
    assert (row["mult_tv"], row["mult_display"]) == (1.1, 0.9)


def test_lift_test_replaces_the_prior_of_search_only(run_study):
    sim = simulate(SimConfig(n_geos=3, n_weeks=20), seed=0)

    (locs, scales), estimate = run_study.lift_test_prior(sim, seed=0)

    assert locs == [0.2, pytest.approx(np.log(estimate)), 0.2, 0.2]
    assert scales == [0.9, 0.15, 0.9, 0.9]
