"""Simulate weekly geo-level marketing data with known channel ROIs.

The data follow Meridian's model family, so a correct model can in principle
recover the truth:

* media is scaled by geo population and by the channel's median non-zero
  per-capita value, as Meridian's ``MediaTransformer`` does;
* geometric adstock uses weights ``alpha**l`` normalized over a window of
  ``min(max_lag + 1, n_weeks)`` weeks with zero-padded history;
* a Hill curve follows the adstock;
* per-capita revenue is additive in a geo level, a common weekly effect, a
  price control, the media effects and Gaussian noise.

Each channel's coefficient is solved so that its total incremental revenue
divided by its total spend equals the channel's ``roi`` exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 52.0
POPULATION_MEDIAN = 400_000
POPULATION_LOG_SD = 0.6
GEO_LEVEL_LOG_SD = 0.15
GEO_MEDIA_LOG_SD = 0.35
GEO_WEEK_MEDIA_LOG_SD = 0.15
FLIGHT_LOG_SD = 0.5
FLIGHT_AR = 0.6


@dataclass(frozen=True)
class Channel:
    """A paid media channel and its true response parameters."""

    name: str
    roi: float  # true incremental revenue per $1 of spend over the sample
    alpha: float  # geometric adstock decay, in [0, 1)
    ec: float  # Hill half-saturation point on Meridian's scaled-media axis
    slope: float  # Hill slope
    cost_per_unit: float  # dollars per media unit (spend = units * cost)
    units_per_capita: float  # average weekly media units per person
    off_week_share: float = 0.0  # share of weeks the channel is dark

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"{self.name}: alpha must be in [0, 1), got {self.alpha}")
        if self.roi <= 0:
            raise ValueError(f"{self.name}: roi must be positive, got {self.roi}")
        if min(self.ec, self.slope, self.cost_per_unit, self.units_per_capita) <= 0:
            raise ValueError(f"{self.name}: ec, slope, cost and units must be positive")
        if not 0.0 <= self.off_week_share < 1.0:
            raise ValueError(f"{self.name}: off_week_share must be in [0, 1)")


DEFAULT_CHANNELS = (
    Channel("tv", roi=0.9, alpha=0.7, ec=1.2, slope=2.0, cost_per_unit=0.02,
            units_per_capita=15.0, off_week_share=0.25),
    Channel("search", roi=2.5, alpha=0.1, ec=0.8, slope=1.0, cost_per_unit=0.50,
            units_per_capita=0.6),
    Channel("social", roi=1.4, alpha=0.4, ec=1.0, slope=1.5, cost_per_unit=0.01,
            units_per_capita=30.0),
    Channel("display", roi=0.5, alpha=0.3, ec=1.0, slope=1.0, cost_per_unit=0.005,
            units_per_capita=40.0, off_week_share=0.15),
)


@dataclass(frozen=True)
class SimConfig:
    """Size of the panel and the non-media parts of the revenue equation."""

    n_geos: int = 20
    n_weeks: int = 104
    channels: tuple[Channel, ...] = DEFAULT_CHANNELS
    max_lag: int = 8
    baseline_per_capita: float = 12.0  # weekly revenue per person without media
    seasonality_amplitude: float = 0.08  # share of baseline
    trend_per_year: float = 0.03  # share of baseline
    price_effect: float = -0.6  # $ per person per one-sd price move
    noise_share: float = 0.03  # noise sd as a share of baseline per person
    media_correlation: float = 0.6  # of each channel with shared flighting; two channels: 0.36
    start_date: str = "2024-01-01"


@dataclass(frozen=True)
class Simulation:
    """Simulated data plus everything needed to score a model against it."""

    data: pd.DataFrame  # one row per geo-week: what a modeler would see
    truth: pd.DataFrame  # one row per channel: true ROI, spend, contribution
    components: pd.DataFrame  # revenue split into its parts, aligned with data
    config: SimConfig = field(repr=False)
    seed: int = 0


def geometric_adstock(x: np.ndarray, alpha: float, max_lag: int) -> np.ndarray:
    """Normalized geometric adstock along the last axis, as Meridian computes it."""
    n_times = x.shape[-1]
    window = min(max_lag + 1, n_times)
    weights = alpha ** np.arange(window)
    weights = weights / weights.sum()
    out = np.zeros_like(x, dtype=float)
    for lag, weight in enumerate(weights):
        out[..., lag:] += weight * x[..., : n_times - lag]
    return out


def hill(x: np.ndarray, ec: float, slope: float) -> np.ndarray:
    """Hill saturation curve: 0 at 0, one half at ``ec``, approaching 1."""
    powered = np.power(x, slope)
    return powered / (powered + ec**slope)


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    """Unit-variance AR(1) series."""
    shocks = rng.standard_normal(n)
    series = np.empty(n)
    series[0] = shocks[0]
    for t in range(1, n):
        series[t] = phi * series[t - 1] + np.sqrt(1 - phi**2) * shocks[t]
    return series


def _flighting(rng: np.random.Generator, config: SimConfig) -> np.ndarray:
    """Weekly national flighting multipliers, shape (n_channels, n_weeks)."""
    n_weeks, rho = config.n_weeks, config.media_correlation
    shared = _ar1(rng, n_weeks, FLIGHT_AR)
    flights = []
    for channel in config.channels:
        own = _ar1(rng, n_weeks, FLIGHT_AR)
        latent = rho * shared + np.sqrt(1 - rho**2) * own
        flight = np.exp(FLIGHT_LOG_SD * latent)
        n_dark = int(round(channel.off_week_share * n_weeks))
        if n_dark:
            flight[rng.choice(n_weeks, size=n_dark, replace=False)] = 0.0
        flights.append(flight / flight[flight > 0].mean())
    return np.array(flights)


def _media_units(rng: np.random.Generator, config: SimConfig,
                 population: np.ndarray) -> np.ndarray:
    """Media units, shape (n_channels, n_geos, n_weeks)."""
    flights = _flighting(rng, config)
    shape = (config.n_geos, config.n_weeks)
    units = []
    for channel, flight in zip(config.channels, flights):
        geo_mult = np.exp(rng.normal(0.0, GEO_MEDIA_LOG_SD, size=(config.n_geos, 1)))
        noise = np.exp(rng.normal(0.0, GEO_WEEK_MEDIA_LOG_SD, size=shape))
        units.append(population[:, None] * channel.units_per_capita * flight * geo_mult * noise)
    return np.array(units)


def _scaled_media(units: np.ndarray, population: np.ndarray) -> np.ndarray:
    """Divide by population and by each channel's median non-zero per-capita value."""
    per_capita = units / population[None, :, None]
    medians = np.array([np.median(p[p > 0]) for p in per_capita])
    return per_capita / medians[:, None, None]


def _baseline_per_capita(rng: np.random.Generator, config: SimConfig) -> np.ndarray:
    """Geo level plus a common weekly effect, shape (n_geos, n_weeks)."""
    t = np.arange(config.n_weeks)
    phase = 2 * np.pi * t / WEEKS_PER_YEAR
    seasonal = config.seasonality_amplitude * (np.sin(phase) + 0.5 * np.cos(2 * phase))
    trend = config.trend_per_year * t / WEEKS_PER_YEAR
    base = config.baseline_per_capita
    geo_level = base * np.exp(rng.normal(0.0, GEO_LEVEL_LOG_SD, size=(config.n_geos, 1)))
    return geo_level + base * (seasonal + trend)[None, :]


def _long(values: np.ndarray) -> np.ndarray:
    """Flatten (n_geos, n_weeks) in geo-major order to match the data rows."""
    return values.reshape(-1)


def simulate(config: SimConfig = SimConfig(), seed: int = 0) -> Simulation:
    """Draw one simulated panel whose channel ROIs equal ``channel.roi``."""
    rng = np.random.default_rng(seed)
    shape = (config.n_geos, config.n_weeks)
    population = np.round(
        POPULATION_MEDIAN * np.exp(rng.normal(0.0, POPULATION_LOG_SD, size=config.n_geos))
    )

    units = _media_units(rng, config, population)
    spend = units * np.array([c.cost_per_unit for c in config.channels])[:, None, None]
    scaled = _scaled_media(units, population)

    components: dict[str, np.ndarray] = {}
    truth_rows = []
    for i, channel in enumerate(config.channels):
        response = hill(geometric_adstock(scaled[i], channel.alpha, config.max_lag),
                        channel.ec, channel.slope)
        weighted = population[:, None] * response
        beta = channel.roi * spend[i].sum() / weighted.sum()
        components[f"media_{channel.name}"] = _long(beta * weighted)
        truth_rows.append({
            "channel": channel.name, "roi": channel.roi, "spend": spend[i].sum(),
            "contribution": (beta * weighted).sum(), "beta_per_capita": beta,
            "alpha": channel.alpha, "ec": channel.ec, "slope": channel.slope,
        })

    price = rng.standard_normal(shape)
    noise = rng.normal(0.0, config.noise_share * config.baseline_per_capita, size=shape)
    pop_grid = population[:, None] * np.ones(shape)
    components = {
        "baseline": _long(pop_grid * _baseline_per_capita(rng, config)),
        "price": _long(pop_grid * config.price_effect * price),
        **components,
        "noise": _long(pop_grid * noise),
    }
    components_df = pd.DataFrame(components)

    weeks = pd.date_range(config.start_date, periods=config.n_weeks, freq="W-MON")
    data = pd.DataFrame({
        "geo": np.repeat([f"geo_{g:02d}" for g in range(config.n_geos)], config.n_weeks),
        "time": np.tile(weeks.strftime("%Y-%m-%d"), config.n_geos),
        "population": _long(pop_grid),
        "revenue": components_df.sum(axis=1).to_numpy(),
        "price_index": _long(price),
    })
    for i, channel in enumerate(config.channels):
        data[f"{channel.name}_impressions"] = _long(units[i])
        data[f"{channel.name}_spend"] = _long(spend[i])

    truth = pd.DataFrame(truth_rows)
    truth["contribution_share"] = truth["contribution"] / truth["contribution"].sum()
    return Simulation(data=data, truth=truth, components=components_df,
                      config=config, seed=seed)


def aggregate_to_national(data: pd.DataFrame) -> pd.DataFrame:
    """Sum a geo panel to one national series and add seasonality and trend controls.

    A national Meridian model has a single time knot by default, so seasonality
    and trend must enter as controls. The controls are the generic set an
    analyst would use (two yearly Fourier harmonics and a linear trend), not the
    simulator's exact seasonal shape.
    """
    sums = [c for c in data.columns if c.endswith(("_impressions", "_spend"))]
    sums += ["revenue", "population"]
    grouped = data.groupby("time", sort=True)
    national = grouped[sums].sum()
    weighted_price = (data["price_index"] * data["population"]).groupby(data["time"]).sum()
    national["price_index"] = weighted_price / national["population"]
    national = national.reset_index()

    t = np.arange(len(national))
    phase = 2 * np.pi * t / WEEKS_PER_YEAR
    for harmonic in (1, 2):
        national[f"season_sin{harmonic}"] = np.sin(harmonic * phase)
        national[f"season_cos{harmonic}"] = np.cos(harmonic * phase)
    national["trend"] = t / WEEKS_PER_YEAR
    national.insert(0, "geo", "national")
    return national
