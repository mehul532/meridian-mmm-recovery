"""Tests for the recovery metrics."""

import numpy as np
import pandas as pd
import pytest

from mmmrecovery.metrics import score, summarize

TRUTH = pd.DataFrame({"channel": ["a", "b", "c"], "roi": [1.0, 2.0, 4.0]})


def _estimates(method: str, seed: int, means, los, his) -> pd.DataFrame:
    return pd.DataFrame({
        "method": method, "seed": seed, "channel": ["a", "b", "c"],
        "roi_mean": means, "roi_lo": los, "roi_hi": his,
    })


def test_score_adds_error_and_coverage_per_channel():
    est = _estimates("m", 0, [1.5, 2.0, 3.0], [1.2, 1.0, 2.5], [1.8, 3.0, 3.5])

    scored = score(TRUTH, est).set_index("channel")

    assert scored.loc["a", "abs_pct_error"] == pytest.approx(0.5)
    assert scored.loc["b", "abs_pct_error"] == pytest.approx(0.0)
    assert scored.loc["c", "abs_pct_error"] == pytest.approx(0.25)
    assert list(scored["covered"]) == [False, True, False]


def test_score_leaves_coverage_missing_when_there_is_no_interval():
    est = _estimates("m", 0, [1.0, 2.0, 4.0], [np.nan] * 3, [np.nan] * 3)

    assert score(TRUTH, est)["covered"].isna().all()


def test_summarize_reports_mape_coverage_and_ranking_per_method():
    good = _estimates("good", 0, [1.1, 2.2, 3.6], [0.9, 1.8, 3.0], [1.3, 2.6, 4.2])
    bad = _estimates("bad", 0, [3.0, 2.0, 1.0], [2.5, 1.5, 0.5], [3.5, 2.5, 1.5])

    summary = summarize(score(TRUTH, pd.concat([good, bad]))).set_index("method")

    assert summary.loc["good", "mape"] == pytest.approx((0.1 + 0.1 + 0.1) / 3)
    assert summary.loc["good", "coverage"] == pytest.approx(1.0)
    assert summary.loc["good", "rank_corr"] == pytest.approx(1.0)
    assert summary.loc["good", "best_channel_found"] == pytest.approx(1.0)
    assert summary.loc["bad", "rank_corr"] == pytest.approx(-1.0)
    assert summary.loc["bad", "best_channel_found"] == pytest.approx(0.0)
