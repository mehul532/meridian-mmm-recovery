"""Tests for the Meridian adapter.

The ROI summary is tested without Meridian. The end-to-end fit is marked slow
and runs only when the ``meridian`` extra is installed: ``pytest -m slow``.
"""

import numpy as np
import pytest

from mmmrecovery.fit_meridian import SamplerSettings, fit_meridian, summarize_roi
from mmmrecovery.simulate import SimConfig, simulate


def test_summarize_roi_pools_chains_and_reports_central_interval():
    rng = np.random.default_rng(0)
    draws = rng.normal(loc=[1.0, 3.0], scale=0.1, size=(4, 2_500, 2))

    summary = summarize_roi(draws, ["a", "b"]).set_index("channel")

    assert summary.loc["a", "roi_mean"] == pytest.approx(1.0, abs=0.01)
    assert summary.loc["b", "roi_median"] == pytest.approx(3.0, abs=0.01)
    # A 90% central interval of N(mu, 0.1) is mu +/- 0.1645.
    assert summary.loc["b", "roi_lo"] == pytest.approx(3.0 - 0.1645, abs=0.01)
    assert summary.loc["b", "roi_hi"] == pytest.approx(3.0 + 0.1645, abs=0.01)


def test_sampler_settings_need_two_chains_for_rhat():
    with pytest.raises(ValueError, match="2 chains"):
        SamplerSettings(n_chains=1)


@pytest.mark.slow
def test_meridian_fit_returns_one_roi_row_per_channel():
    pytest.importorskip("meridian")
    sim = simulate(SimConfig(n_geos=3, n_weeks=30), seed=0)
    channels = list(sim.truth["channel"])

    fit = fit_meridian(sim.data, channels, ["price_index"],
                       SamplerSettings(n_chains=2, n_adapt=20, n_burnin=20, n_keep=20),
                       seed=0, knots=4)

    assert list(fit.roi["channel"]) == channels
    assert (fit.roi["roi_lo"] <= fit.roi["roi_mean"]).all()
    assert (fit.roi["roi_mean"] <= fit.roi["roi_hi"]).all()
    # A 20-draw smoke test need not converge; it only has to report its diagnostics.
    assert not np.isnan(fit.max_rhat)
    assert fit.worst_param
    assert 0.0 <= fit.max_divergent_share <= 1.0
