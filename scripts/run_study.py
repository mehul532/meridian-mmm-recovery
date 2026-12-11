"""Run the ROI-recovery study.

For each seed: simulate a geo panel with known ROIs, fit two OLS baselines and
three Meridian specifications, score their ROI estimates against the truth,
and judge each method's budget plan by the revenue it would truly earn.
Results are rewritten after every seed, so a partial run still leaves usable
files in the output folder.

    python scripts/run_study.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mmmrecovery.baselines import ols_roi_geo, ols_roi_national, tag
from mmmrecovery.fit_meridian import SamplerSettings, fit_meridian
from mmmrecovery.metrics import score, summarize
from mmmrecovery.planning import linear_plan, plan_lift, true_optimal_plan
from mmmrecovery.simulate import SimConfig, aggregate_to_national, simulate

NATIONAL_CONTROLS = ["price_index", "season_sin1", "season_cos1", "season_sin2",
                     "season_cos2", "trend"]
GEO_CONTROLS = ["price_index"]
SPEND_CHANGE_LIMIT = 0.3  # Meridian's default: each channel may move +/-30%
BOUNDS = (1.0 - SPEND_CHANGE_LIMIT, 1.0 + SPEND_CHANGE_LIMIT)
GEO_KNOTS = 14  # about one time knot every 8 weeks over two years
TRUE_OPTIMUM = "True optimum"
DEFAULT_ROI_PRIOR = (0.2, 0.9)  # Meridian's default LogNormal(0.2, 0.9) on ROI
LIFT_TEST_CHANNEL = "search"
LIFT_TEST_LOG_SE = 0.15  # a geo experiment that pins ROI down to about +/-15%
LIFT_TEST_SEED_OFFSET = 10_000


def meridian_plan(fit) -> np.ndarray:
    """Spend multipliers from Meridian's fixed-budget optimizer."""
    from meridian.analysis import optimizer

    result = optimizer.BudgetOptimizer(fit.model).optimize(
        fixed_budget=True,
        spend_constraint_lower=SPEND_CHANGE_LIMIT,
        spend_constraint_upper=SPEND_CHANGE_LIMIT,
    )
    ratio = result.optimized_data.spend / result.nonoptimized_data.spend
    return ratio.to_numpy()


def lift_test_prior(sim, seed: int) -> tuple[tuple[list[float], list[float]], float]:
    """Simulate a lift test on one channel and turn it into Meridian ROI priors.

    The test reads the channel's true ROI with lognormal error; every other
    channel keeps Meridian's default prior.
    """
    rng = np.random.default_rng(LIFT_TEST_SEED_OFFSET + seed)
    true_roi = sim.truth.set_index("channel").loc[LIFT_TEST_CHANNEL, "roi"]
    estimate = float(true_roi * np.exp(rng.normal(0.0, LIFT_TEST_LOG_SE)))
    channels = list(sim.truth["channel"])
    locs = [np.log(estimate) if c == LIFT_TEST_CHANNEL else DEFAULT_ROI_PRIOR[0] for c in channels]
    scales = [LIFT_TEST_LOG_SE if c == LIFT_TEST_CHANNEL else DEFAULT_ROI_PRIOR[1]
              for c in channels]
    return (locs, scales), estimate


def plan_row(sim, method: str, seed: int, multipliers: np.ndarray, best_lift: float) -> dict:
    lift = plan_lift(sim, multipliers)
    row = {"method": method, "seed": seed, "lift": lift, "lift_share": lift / best_lift}
    for channel, k in zip(sim.truth["channel"], multipliers):
        row[f"mult_{channel}"] = k
    return row


def run_seed(seed: int, sampler: SamplerSettings) -> tuple[list, list, list, pd.DataFrame]:
    """All methods on one simulated dataset: estimates, fit diagnostics, plans, truth."""
    sim = simulate(SimConfig(), seed=seed)
    channels = list(sim.truth["channel"])
    national = aggregate_to_national(sim.data)
    spend = sim.truth["spend"].to_numpy()
    best = true_optimal_plan(sim, BOUNDS)
    best_lift = plan_lift(sim, best)

    estimates, fits = [], []
    plans = [plan_row(sim, TRUE_OPTIMUM, seed, best, best_lift)]

    baselines = [
        ("OLS, national", ols_roi_national(national, channels, NATIONAL_CONTROLS)),
        ("OLS, geo + week effects", ols_roi_geo(sim.data, channels, GEO_CONTROLS)),
    ]
    for method, est in baselines:
        estimates.append(tag(est, method, seed))
        plan = linear_plan(est["roi_mean"].to_numpy(), spend, BOUNDS)
        plans.append(plan_row(sim, method, seed, plan, best_lift))

    lift_prior, lift_estimate = lift_test_prior(sim, seed)
    specs = [
        ("Meridian, national", national, NATIONAL_CONTROLS, None, None),
        ("Meridian, geo, weekly effects", sim.data, GEO_CONTROLS, None, None),
        (f"Meridian, geo, {GEO_KNOTS} knots", sim.data, GEO_CONTROLS, GEO_KNOTS, None),
        ("Meridian, geo, weekly + search lift test", sim.data, GEO_CONTROLS, None, lift_prior),
    ]
    for method, data, controls, knots, roi_prior in specs:
        print(f"  seed {seed}: fitting {method}", flush=True)
        fit = fit_meridian(data, channels, controls, sampler, seed=seed, knots=knots,
                           roi_prior=roi_prior)
        estimates.append(tag(fit.roi, method, seed))
        fits.append({"method": method, "seed": seed, "seconds": fit.seconds,
                     "max_rhat": fit.max_rhat, "roi_rhat": fit.roi_rhat,
                     "lift_test_estimate": lift_estimate if roi_prior else np.nan})
        plans.append(plan_row(sim, method, seed, meridian_plan(fit), best_lift))
        print(f"  seed {seed}: {method} took {fit.seconds:.0f}s, max R-hat {fit.max_rhat:.3f}, "
              f"ROI R-hat {fit.roi_rhat:.3f}", flush=True)

    truth = sim.truth.assign(seed=seed)
    return estimates, fits, plans, truth


def versions() -> dict:
    names = ["numpy", "pandas", "scipy", "statsmodels", "google-meridian", "tensorflow", "jax"]
    found = {}
    for name in names:
        try:
            found[name] = md.version(name)
        except md.PackageNotFoundError:
            found[name] = None
    return {"python": platform.python_version(), **found}


def write_outputs(out: Path, estimates, fits, plans, truths, info: dict) -> None:
    truth = pd.concat(truths, ignore_index=True)
    est = pd.concat(estimates, ignore_index=True)
    scored = pd.concat(
        [score(truth[truth.seed == s], est[est.seed == s]) for s in sorted(est.seed.unique())],
        ignore_index=True,
    )
    plans_df = pd.DataFrame(plans)
    summary = summarize(scored).merge(
        plans_df.groupby("method")["lift_share"].mean().rename("budget_lift_share").reset_index(),
        on="method", how="left",
    )
    fits_df = pd.DataFrame(fits)
    if not fits_df.empty:
        diag = fits_df.groupby("method").agg(max_rhat=("max_rhat", "max"),
                                             max_roi_rhat=("roi_rhat", "max"),
                                             mean_seconds=("seconds", "mean")).reset_index()
        summary = summary.merge(diag, on="method", how="left")

    scored.to_csv(out / "roi_estimates.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    plans_df.to_csv(out / "plans.csv", index=False)
    fits_df.to_csv(out / "fits.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--adapt", type=int, default=2000)  # Meridian's own examples use 2000
    parser.add_argument("--burnin", type=int, default=500)
    parser.add_argument("--keep", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    args.out.mkdir(parents=True, exist_ok=True)
    sampler = SamplerSettings(args.chains, args.adapt, args.burnin, args.keep)
    info = {"versions": versions(), "sampler": vars(sampler), "seeds_done": [],
            "spend_change_limit": SPEND_CHANGE_LIMIT, "geo_knots": GEO_KNOTS,
            "sim_config": {"n_geos": SimConfig().n_geos, "n_weeks": SimConfig().n_weeks,
                           "noise_share": SimConfig().noise_share}}

    estimates, fits, plans, truths = [], [], [], []
    start = time.perf_counter()
    for seed in args.seeds:
        print(f"seed {seed}", flush=True)
        e, f, p, t = run_seed(seed, sampler)
        estimates += e
        fits += f
        plans += p
        truths.append(t)
        info["seeds_done"].append(seed)
        info["minutes"] = round((time.perf_counter() - start) / 60, 1)
        write_outputs(args.out, estimates, fits, plans, truths, info)
        print(f"seed {seed} done after {info['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
