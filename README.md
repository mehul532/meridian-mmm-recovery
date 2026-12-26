# Does a Bayesian marketing mix model recover the truth?

A ground-truth test of [Google Meridian](https://github.com/google/meridian) against regression baselines, on simulated marketing data where every channel's true ROI is known.

[![tests](https://github.com/mehul532/meridian-mmm-recovery/actions/workflows/tests.yml/badge.svg)](https://github.com/mehul532/meridian-mmm-recovery/actions/workflows/tests.yml)

Marketing mix models (MMMs) estimate how much revenue each advertising channel drives. With real data the true answer is never observed, so a model can look precise and still be wrong. This project simulates two years of weekly sales for 20 regions, with known channel ROIs, carryover and saturation. It fits four Meridian specifications and two OLS baselines, then checks each one against the truth: how close its ROI estimates are, whether its 90% intervals contain the true ROI, and how much revenue its budget plan would actually earn.

## Results

Three simulated datasets with four channels each. ROI is revenue per dollar of spend.

| Method | Mean absolute ROI error | True ROI inside the 90% interval | Channel ranking (Spearman) | Budget plan, % of best possible lift | Worst R-hat |
| --- | ---: | ---: | ---: | ---: | ---: |
| OLS, national | 65% | 0 of 12 | 0.93 | 53% | n/a |
| OLS, geo + week effects | 79% | 0 of 12 | 0.33 | 49% | n/a |
| Meridian, national | 38% | 9 of 12 | 0.87 | 87% | 1.01 |
| Meridian, geo, weekly effects | 35% | 10 of 12 | 0.93 | 68% | 1.203* |
| Meridian, geo, 14 knots | 64% | 7 of 12 | 0.93 | 68% | 1.05 |
| Meridian, geo, 14 knots + search lift test | 63% | 7 of 12 | 0.93 | 68% | 1.07 |

\* On dataset 1 the weekly-effects model never passed Meridian's convergence check (every R-hat below 1.2) in four attempts; its best attempt, at 1.203, is included in the averages.

What the study shows:

- **Ignoring carryover and saturation is costly.** Both OLS baselines read ROI off a same-week linear spend coefficient. On average their estimates came out at 13% to 39% of each channel's true ROI, and none of their 24 intervals contained the truth.
- **Two of the four Meridian models get much closer, and Meridian leans high.** The national and weekly-effects models were off by 38% and 35% on average; the two 14-knot models (64% and 63%) were no closer than national OLS (65%). Meridian's intervals contained the true ROI 33 times out of 48 (69%, against a nominal 90%); 10 of the 15 misses came from the 14-knot models, and three datasets cannot tell the other two (19 of 24) from 90%. 39 of the 48 estimates were above the truth. Shrinkage toward Meridian's default ROI prior, whose mean is about 1.8, explains only part of that: TV, Social and Display, whose true ROIs are below 1.8, were overstated in 92% to 100% of fits, and Search (2.5) in 42%, but 9 of the TV and Social estimates lie above the prior's mean.
- **Budget moves depend on the next dollar, not the average one.** TV returns 0.90 per dollar on average but 1.00 to 1.07 on the next dollar, because its S-shaped response starts slowly, which holds the average down; at current spend the curve is already flattening. Search returns 2.50 on average but only 1.02 to 1.07 on the next dollar, because its curve flattens from the first dollar and already delivers about 55% of its maximum effect. So the best plan adds TV spend in all three datasets, while national OLS, which ranks channels by its (too low) linear ROIs, cut TV by the full 30% every time.
- **Getting average ROI right is not enough.** Meridian fixes the Hill slope at 1 by default, which makes every response curve concave, so the model's next-dollar return is always below its average return. On dataset 1 the 14-knot model put TV's ROI at 0.94, close to the true 0.90, yet cut TV by 30%, moved the money into Social, whose ROI it overstated, and earned 46% of the achievable gain. National Meridian overstated TV's ROI at 2.07, added TV spend and earned 97%. Across the three datasets, national Meridian's plans earned 87% of the achievable gain (75% to 97%), against 68% for the geo models and about half for OLS.
- **Specification matters as much as the method.** Meridian's default geo setup, a separate effect for every week, had the lowest ROI error (35%), but its 104 weekly effects mixed slowly, and on dataset 1 it never passed the convergence check. Its average is lowest only because of that dataset (13%): on the two where it converged it was off by 46%, against 36% for national Meridian. A smoother 14-knot baseline passed on every dataset (one fit needed a rerun for a stuck chain) but overstated Display's ROI by 2.2 times on average and Social's by 1.5 times.
- **A lift test calibrates one channel, not the model.** Giving the 14-knot model a simulated Search experiment narrowed Search's 90% interval by a third on average but moved no other channel's estimate by more than 0.04. Its plans earned 68% of the achievable gain either way, because the errors that mattered were in the other channels.

![Estimated and true ROI for each channel and method on dataset 0](reports/figures/roi_recovery.png)

![Mean absolute ROI error and interval coverage by method](reports/figures/summary_metrics.png)

![Revenue from each method's budget plan as a share of the best possible plan](reports/figures/budget_lift.png)

## How the simulation works

`src/mmmrecovery/simulate.py` draws two years of weekly data (104 weeks) for 20 regions ("geos") whose populations follow a lognormal distribution around 400,000 people.

| Channel | True ROI | Adstock decay | Hill half-saturation | Hill slope | Dark weeks |
| --- | ---: | ---: | ---: | ---: | ---: |
| TV | 0.9 | 0.7 | 1.2 | 2.0 | 25% |
| Search | 2.5 | 0.1 | 0.8 | 1.0 | 0% |
| Social | 1.4 | 0.4 | 1.0 | 1.5 | 0% |
| Display | 0.5 | 0.3 | 1.0 | 1.0 | 15% |

- **Media.** Weekly impressions follow a national flighting pattern in which each channel has correlation 0.6 with a shared series, and so about 0.36 with another channel, times a fixed multiplier for each geo and channel, times week-to-week noise for each geo. Spend is impressions times a fixed cost per impression.
- **Response.** Media goes through the same transformation Meridian assumes: it is scaled by population and by the channel's median, carried over with geometric adstock (weights normalized over 9 weeks), then saturated with a Hill curve.
- **Revenue.** Revenue per person = a geo level + a common weekly effect (seasonality and trend) + a price effect + the four media effects + noise (3% of baseline revenue per geo-week). Media drives about 11% of revenue, and spend is about 8% of revenue.
- **Known truth.** Each channel's coefficient is solved so that its incremental revenue divided by its spend equals the target ROI exactly; the tests check this to a relative tolerance of 10⁻¹².

The simulator uses Meridian's own model form, with one deliberate exception: Meridian fixes the Hill slope at 1 by default, while TV and Social have S-shaped curves (slopes 2.0 and 1.5). So the default model is misspecified for those two channels, as it would be for real curves that don't match its default. Otherwise this is a favorable setting for Meridian. What gets tested is whether the data identify the effects, how much the priors pull, and how specification choices change the answer.

## Methods compared

| Method | What it is |
| --- | --- |
| OLS, national | National revenue on same-week spend plus price, two yearly Fourier harmonics and a trend; Newey-West standard errors |
| OLS, geo + week effects | Revenue per person on spend per person with geo and week fixed effects; standard errors clustered by geo |
| Meridian, national | Meridian on the national totals, with the same seasonality and trend controls (one time knot, Meridian's national default) |
| Meridian, geo, weekly effects | Meridian on the geo panel with its own time effect for every week (Meridian's default for geo data) |
| Meridian, geo, 14 knots | Meridian on the geo panel with time effects as a piecewise-linear curve with 14 knots, about one every 8 weeks |
| Meridian, geo, 14 knots + search lift test | The 14-knot model, but Search's ROI prior comes from a simulated lift test that reads the true ROI with about 15% error |

Every Meridian fit uses Meridian's default priors (ROI ~ LogNormal(0.2, 0.9), with median 1.22 and mean about 1.83), except Search's prior in the lift-test model, and samples with NUTS: 4 chains, 500 adaptation steps, 500 burn-in steps and 500 kept draws per chain. A fit is accepted once every parameter's R-hat is below 1.2, the threshold Meridian's own convergence check uses; otherwise it is rerun with a new sampler seed, up to four attempts (see [Convergence notes](#convergence-notes)). `reports/attempts.csv` lists every attempt's R-hat, worst parameter and divergence rate; a fit that never converges keeps its lowest-R-hat attempt and is flagged. The OLS baselines read ROI straight off a linear spend coefficient, so they ignore carryover and diminishing returns.

**Budget plans.** Each method recommends how to split the same total budget, with every channel kept within ±30% of its historical spend (Meridian's default limits). Meridian's plans come from its `BudgetOptimizer`. The OLS plans move money to the channels with the highest estimated ROI, because a linear model sees no diminishing returns. Every plan is then judged by the extra revenue it would truly earn under the simulator's real response curves, as a share of what the best possible plan would earn.

## Convergence notes

Meridian samples its posterior with NUTS, and two problems showed up in pilot runs before the final settings were fixed:

- **Stuck chains.** Now and then one of the four chains lands in a region where most of its steps diverge, and it stays there while the other three agree. On the national model (seed 0, 2,000 adaptation steps) this pushed R-hat to 6.69. On the weekly-effects geo model, one chain had 87% divergent transitions and R-hat reached 8.39; that chain put Search's ROI at 4.4, against 1.3 to 1.4 in the other three. A new sampler seed fixes this, which is why failed fits are rerun. Longer adaptation (2,000 steps, as in Meridian's examples) did not prevent it and took more than twice as long per geo fit as 500 steps.
- **Lift test with weekly effects.** With the lift-test prior on Search, the weekly-effects model's 104 weekly baseline effects mixed slowly: R-hat was 1.52 and 1.53 on two sampler seeds, with only 1% to 2% divergent transitions, so no chain was stuck. Rerunning does not cure slow mixing, so the lift test is applied to the 14-knot model instead.

In the final run, the 12 Meridian fits took 17 attempts (`reports/attempts.csv`). One rerun fixed a stuck chain: the 14-knot model on dataset 1 reached R-hat 2.32 with 54% of one chain's transitions divergent, then 1.01 with a new seed. The other five failed attempts all belonged to the weekly-effects model, whose weekly effects mixed slowly (R-hat 1.20 to 1.41, with at most 1.6% of transitions divergent). It passed on dataset 2 at the second attempt and never passed on dataset 1, where its best attempt reached 1.203. Longer chains might fix that; they were not tried.

## Limitations

- **A friendly test for Meridian.** The data come from Meridian's own model form (geometric adstock and Hill saturation); only the S-shaped TV and Social curves break its defaults. Real data break many more assumptions.
- **No confounding.** Spend here does not respond to demand. In real data, budgets follow seasonality and sales, which biases every method; the OLS errors here come only from ignoring carryover and saturation.
- **Three datasets.** Differences smaller than the spread between datasets (the dots in the figures) should not be over-read. National Meridian's lead on budget plans, for instance, holds in two of the three datasets.
- **An idealized lift test.** The simulated experiment is unbiased, accurate to about 15%, and measures exactly the ROI the model estimates. Real experiments are noisier and measure a different period and audience.
- **Credible intervals are not confidence intervals.** Bayesian 90% intervals are not built to contain the truth 90% of the time, least of all when the model is misspecified. Still, a 69% hit rate says they are too narrow for this data.
- **One market setup:** 20 regions, 104 weeks, four channels and noise at 3% of revenue. The 14-knot spacing was chosen knowing the true baseline is smooth.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,meridian]"
pytest                                       # fast suite, no Meridian needed
pytest -m slow                               # adds an end-to-end Meridian fit
python scripts/run_study.py --seeds 0 1 2    # about an hour on a 2-core CPU
python scripts/true_marginal_roi.py
python scripts/make_figures.py
```

## Project layout

```
src/mmmrecovery/
  simulate.py       ground-truth panel simulator and national aggregation
  baselines.py      OLS baselines (national with Newey-West, geo with clustered errors)
  fit_meridian.py   Meridian adapter: load data, sample, summarize ROI and R-hat
  planning.py       true revenue of any budget plan, true optimum, linear-model plan
  metrics.py        ROI error, interval coverage, ranking and best-channel checks
scripts/
  run_study.py      simulate, fit, score and plan for each seed; writes reports/
  true_marginal_roi.py  true average and next-dollar ROI of each channel
  make_figures.py
reports/            estimates, plans, fit diagnostics, every sampler attempt, run settings and versions, figures
tests/              pytest suite (simulator, baselines, metrics, planning, adapter, study runner)
```
