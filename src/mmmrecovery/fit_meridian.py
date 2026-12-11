"""Fit Google Meridian to a simulated panel and summarize channel ROIs.

Meridian is imported inside the functions so that the simulator, baselines and
metrics work (and are tested) without the heavy ``meridian`` extra installed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

CONFIDENCE_LEVEL = 0.90


@dataclass(frozen=True)
class SamplerSettings:
    """NUTS settings passed to ``Meridian.sample_posterior``."""

    n_chains: int = 4
    n_adapt: int = 500
    n_burnin: int = 500
    n_keep: int = 500

    def __post_init__(self):
        if self.n_chains < 2:
            raise ValueError("R-hat compares chains, so at least 2 chains are needed")


@dataclass(frozen=True)
class MeridianFit:
    """ROI summary, sampler diagnostics and the fitted model."""

    roi: pd.DataFrame  # channel, roi_mean, roi_median, roi_lo, roi_hi
    max_rhat: float  # worst R-hat over every model parameter
    roi_rhat: float  # worst R-hat over the channel ROIs
    worst_param: str  # the parameter with the worst R-hat
    max_divergent_share: float  # largest share of divergent transitions in any one chain
    seconds: float
    model: object  # meridian.model.model.Meridian


def build_meridian(data: pd.DataFrame, channels: list[str], controls: list[str],
                   max_lag: int = 8, knots: int | None = None,
                   roi_prior: tuple[list[float], list[float]] | None = None):
    """Load a geo (or national) panel into an unfitted Meridian model.

    ``roi_prior`` optionally gives per-channel LogNormal ``(locs, scales)`` for
    ROI, e.g. to calibrate one channel with a lift test; ``None`` keeps
    Meridian's default ROI prior.
    """
    from meridian import backend, constants
    from meridian.data import load
    from meridian.model import model, prior_distribution, spec

    coord = load.CoordToColumns(
        time="time", geo="geo", kpi="revenue", population="population",
        controls=controls,
        media=[f"{c}_impressions" for c in channels],
        media_spend=[f"{c}_spend" for c in channels],
    )
    loader = load.DataFrameDataLoader(
        df=data, coord_to_columns=coord, kpi_type="revenue",
        media_to_channel={f"{c}_impressions": c for c in channels},
        media_spend_to_channel={f"{c}_spend": c for c in channels},
    )
    spec_args = {"max_lag": max_lag, "knots": knots}
    if roi_prior is not None:
        locs, scales = (np.asarray(v, dtype=np.float64) for v in roi_prior)
        roi_m = backend.tfd.LogNormal(locs, scales, name=constants.ROI_M)
        spec_args["prior"] = prior_distribution.PriorDistribution(roi_m=roi_m)
    return model.Meridian(input_data=loader.load(), model_spec=spec.ModelSpec(**spec_args))


def summarize_roi(roi_draws: np.ndarray, channels: list[str],
                  confidence: float = CONFIDENCE_LEVEL) -> pd.DataFrame:
    """Posterior mean, median and central interval of ROI draws.

    ``roi_draws`` has shape ``(n_chains, n_draws, n_channels)``.
    """
    draws = np.asarray(roi_draws).reshape(-1, len(channels))
    tail = (1.0 - confidence) / 2.0
    return pd.DataFrame({
        "channel": channels,
        "roi_mean": draws.mean(axis=0),
        "roi_median": np.median(draws, axis=0),
        "roi_lo": np.quantile(draws, tail, axis=0),
        "roi_hi": np.quantile(draws, 1.0 - tail, axis=0),
    })


def fit_meridian(data: pd.DataFrame, channels: list[str], controls: list[str],
                 sampler: SamplerSettings = SamplerSettings(), seed: int = 0,
                 max_lag: int = 8, knots: int | None = None,
                 roi_prior: tuple[list[float], list[float]] | None = None) -> MeridianFit:
    """Sample Meridian's posterior and return ROI summaries and max R-hat."""
    from meridian.analysis import analyzer

    mmm = build_meridian(data, channels, controls, max_lag=max_lag, knots=knots,
                         roi_prior=roi_prior)
    start = time.perf_counter()
    mmm.sample_posterior(
        n_chains=sampler.n_chains, n_adapt=sampler.n_adapt,
        n_burnin=sampler.n_burnin, n_keep=sampler.n_keep, seed=seed,
    )
    seconds = time.perf_counter() - start

    analysis = analyzer.Analyzer(mmm)
    roi = summarize_roi(np.asarray(analysis.roi()), channels)
    rhat = analysis.get_rhat()
    worst = {name: float(np.nanmax(np.asarray(v))) for name, v in rhat.items()
             if np.isfinite(np.asarray(v, dtype=float)).any()}
    worst_param = max(worst, key=worst.get)
    diverging = np.asarray(mmm.inference_data.sample_stats["diverging"], dtype=float)
    max_divergent_share = float(diverging.reshape(diverging.shape[0], -1).mean(axis=1).max())
    return MeridianFit(roi=roi, max_rhat=worst[worst_param],
                       roi_rhat=float(np.nanmax(np.asarray(rhat["roi_m"]))),
                       worst_param=worst_param, max_divergent_share=max_divergent_share,
                       seconds=seconds, model=mmm)
