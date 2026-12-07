# budget-optimizer

Fit a response curve for each ad channel from weekly spend and outcome data, then recommend how to split a fixed weekly budget. The tool also reports how much to trust the recommendation.

The point of the repo is the checking. `scripts/validate.py` reruns simulated worlds where the true curves are known and prints how close the recommendation gets, including the cases where the data cannot answer the question.

Everything here runs on synthetic data. No ad account is contacted and no client data is used.

## What it does

| Command | What it does |
| --- | --- |
| `budget-optimizer simulate` | Writes weekly spend and outcome for three channels with known curves, plus trend, a yearly pattern and noise |
| `budget-optimizer fit` | Fits one curve per channel and prints warnings when the data cannot separate them |
| `budget-optimizer allocate` | Recommends a split of a weekly budget with optional per-channel minimums and maximums, and a range for the gain |

The same functions are available as a library: `simulate_weeks`, `fit_curves`, `bootstrap_fits`, `recommend_split`, `LiftTest`, `from_geo_lift`, `lift_conflicts`.

## Install

```bash
pip install -e .
```

Python 3.11 or newer. Runtime dependencies are numpy, scipy and pandas.

## Example

Three years of simulated weekly data, a budget of 330 per week and video capped at 120:

```text
$ budget-optimizer simulate --out weeks.csv --truth-out truth.json --weeks 156 --seed 7
$ budget-optimizer allocate --csv weeks.csv --budget 330 --max video=120
current (mean mix scaled to the budget)
  search: 96.9 per week
  social: 79.5 per week
  video: 153.6 per week

recommended
  search: 137.2 per week
  social: 72.8 per week
  video: 120.0 per week

predicted gain: 10.7 per week (5th to 95th percentile -2.3 to 44.9)
warning: the curve for video hit a parameter bound; treat it with caution
```

Because the data is simulated, the true gain of that split can be computed from `truth.json`: 22.1 per week. The best split under the same limits would have gained 33.3. The range was wide and the warning was right to be there.

Input is a CSV with a `week` column (ignored), an `outcome` column and one `spend_<channel>` column per channel, with at least 52 weeks.

## Using a geo experiment

A geo test measures the effect of a spend change directly, which pins down one part of one curve. Results from [incrementality-lab](https://github.com/calebjunwoo/incrementality-lab) can go in as extra evidence:

```text
$ incrementality analyze --csv p.csv --treated r00,r01,r02 --start 2026-05-01 --json
{ "lift": 0.085, "ci_low": 0.0517, "ci_high": 0.1183, ... }
```

Write the test down with the spend change and the weekly outcome it applies to (`lift_tests.json`):

```json
[{"channel": "search", "spend_before": 60, "spend_after": 120,
  "lift": 0.085, "ci_low": 0.0517, "ci_high": 0.1183, "baseline_outcome": 1200}]
```

```text
$ budget-optimizer allocate --csv weeks.csv --budget 330 --max video=120 --lift-tests lift_tests.json
...
predicted gain: 11.0 per week (5th to 95th percentile 1.3 to 39.2)
```

In this example the numbers were chosen so the simulated geo test and the simulated weekly data describe the same world. With real data, `baseline_outcome` has to be worked out for the tested regions in the same units as the CSV, and that is a judgment the tool cannot make for you.

The test becomes one extra weighted equation in the fit. The tool also compares each test with a fit made without it and warns when they disagree by more than 3 standard errors.

## How it works

1. **Model.** Weekly outcome is a baseline (intercept, linear trend, yearly sine and cosine) plus one term per channel. Each channel's spend first carries over into later weeks, `a_t = x_t + decay * a_(t-1)`, then saturates, `weight * a / (a + half_sat)`. Weights are kept nonnegative.
2. **Fit.** Decay and half-saturation are searched with several starting points. For each candidate the weights and baseline come from a bounded linear solve.
3. **Ranges.** The residuals are resampled in 8-week blocks, added to the fitted values, and the model is refit 30 times starting from the original answer. The ranges are percentiles over those refits.
4. **Allocation.** The split that maximizes the fitted outcome under the budget and limits, using SLSQP on the concave curves. The gain is the fitted outcome of the recommended split minus the current mix scaled to the same budget.
5. **Warnings.** Spend that barely varies (coefficient of variation under 0.15), two channels that move together (correlation over 0.85), a curve that hits a parameter bound, and a lift test that disagrees with the data.

## How it was checked

`python scripts/validate.py --runs 40 --seed 1` ran 40 simulated worlds per row, each with 156 weeks and 3 channels. Each run recommends a split of the mean total weekly spend and scores it against the true curves. This is the script's output, unedited:

| scenario | median error of the marginal return at mean spend | share of achievable gain captured (median) | true gain inside the 90% range | runs with a warning |
|---|---|---|---|---|
| standard | 20.7% | 35% | 82% | 70% |
| true curve shape 1.6 (model assumes 1) | 13.8% | 86% | 80% | 50% |
| spend correlation 0.95 | 38.6% | -81% | 90% | 100% |
| almost constant spend | 62.5% | -372% | 95% | 100% |
| standard, correct lift tests | 10.1% | 82% | 68% | 80% |
| standard, one lift test twice too large | 30.4% | -252% | 57% | 100% |

What the table says:

- With three years of weekly data and no experiments, the marginal return of a channel is off by about a fifth in the median case, and the recommendation captures about a third of the gain that was available. The median run gets part of the way there; the table does not say how often a single run goes the wrong way except where the share is negative.
- When spend moves together or barely moves, the recommendation can be worse than leaving the budget alone (negative shares). Every one of those runs carried a warning. The warnings are the useful output in those cases, not the split.
- Correct lift tests help a lot: the error halves and the captured share rises to 82%.
- A wrong lift test pulls the fit toward it and the recommendation gets worse. The tool warned in every run, but only because it compared the test with the data; nobody should skip that warning.
- The 90% range held the true gain in 57% to 95% of runs, so it is not calibrated. It is too narrow after lift tests, because the resampling does not include the tests' own measurement error.
- 70% of standard runs carry a warning, mostly a curve touching a parameter bound. That is a real sign of a weakly determined curve, and it also means the warning alone does not separate good fits from bad ones.

## What this does not show

- It is simulated data only. Real accounts have promotions, price changes, missing weeks and spend that follows demand, none of which the simulator contains.
- The fitted curve has a fixed shape, a saturating curve with Hill exponent 1. The "shape 1.6" row shows one kind of mismatch, not all of them.
- Per-channel levels are not recoverable from this kind of data. Each channel's total contribution is mixed up with the baseline, and only the slope around the usual spend is learned. Individual curves can be far off even when the marginal returns are usable, and the recommended split should be read as a direction.
- Spend that never moved cannot tell you what happens if it does. Nothing here extrapolates safely far from the historical range.
- The share of achievable gain depends on the simulated channel settings and how much room there was to improve. It is not a promise about real budgets.

## Layout

```text
src/budget_optimizer/   simulate, model, uncertainty, allocate, calibrate, cli
scripts/validate.py     the check quoted above
tests/                  pytest suite
docs/superpowers/       design doc and plan this was built from
```
