"""Judge budget plans by the revenue they would earn under the true response.

A plan is a vector of spend multipliers, one per channel, applied to every
geo-week of that channel's historical media (the same way Meridian's budget
optimizer scales historical spend). Because the simulator knows each channel's
true adstock, Hill curve and coefficient, any plan's true incremental revenue
can be computed exactly.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog, minimize

from mmmrecovery.simulate import Simulation, geometric_adstock, hill


def _scaled_media(sim: Simulation) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the simulator's scaled media, shape (n_channels, n_geos, n_weeks)."""
    cfg = sim.config
    shape = (cfg.n_geos, cfg.n_weeks)
    population = sim.data["population"].to_numpy().reshape(shape)[:, 0]
    scaled = []
    for channel in cfg.channels:
        per_capita = sim.data[f"{channel.name}_impressions"].to_numpy().reshape(shape)
        per_capita = per_capita / population[:, None]
        scaled.append(per_capita / np.median(per_capita[per_capita > 0]))
    return np.array(scaled), population


def channel_revenue(sim: Simulation, multipliers: np.ndarray) -> np.ndarray:
    """True incremental revenue of each channel when its media is scaled."""
    scaled, population = _scaled_media(sim)
    revenue = []
    for i, channel in enumerate(sim.config.channels):
        response = hill(
            geometric_adstock(multipliers[i] * scaled[i], channel.alpha, sim.config.max_lag),
            channel.ec, channel.slope,
        )
        beta = sim.truth.loc[i, "beta_per_capita"]
        revenue.append(beta * (population[:, None] * response).sum())
    return np.array(revenue)


def marginal_roi(sim: Simulation, step: float = 0.01) -> np.ndarray:
    """True revenue from the next dollar of each channel at its historical spend.

    A central difference of each channel's true revenue for a small proportional
    change in its spend. Unlike average ROI, this is what a budget move earns.
    """
    spend = sim.truth["spend"].to_numpy()
    n = len(spend)
    out = np.empty(n)
    for i in range(n):
        up, down = np.ones(n), np.ones(n)
        up[i] += step
        down[i] -= step
        gain = channel_revenue(sim, up)[i] - channel_revenue(sim, down)[i]
        out[i] = gain / (2 * step * spend[i])
    return out


def plan_lift(sim: Simulation, multipliers: np.ndarray) -> float:
    """Extra true revenue from a plan compared with the historical allocation."""
    ones = np.ones(len(sim.config.channels))
    return float(channel_revenue(sim, multipliers).sum() - channel_revenue(sim, ones).sum())


def true_optimal_plan(sim: Simulation, bounds: tuple[float, float]) -> np.ndarray:
    """Best fixed-budget plan under the true response, within multiplier bounds."""
    spend = sim.truth["spend"].to_numpy()
    scale = channel_revenue(sim, np.ones(len(spend))).sum()
    result = minimize(
        lambda k: -channel_revenue(sim, k).sum() / scale,
        x0=np.ones(len(spend)),
        bounds=[bounds] * len(spend),
        constraints=[{"type": "eq", "fun": lambda k: (k @ spend - spend.sum()) / spend.sum()}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"true optimum did not converge: {result.message}")
    return result.x


def linear_plan(roi: np.ndarray, spend: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Fixed-budget plan for a model that believes returns are linear in spend.

    Such a model moves money to its highest-ROI channels until the bounds bind.
    """
    result = linprog(
        c=-(roi * spend),
        A_eq=spend[None, :],
        b_eq=[spend.sum()],
        bounds=[bounds] * len(spend),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"linear plan failed: {result.message}")
    return result.x
