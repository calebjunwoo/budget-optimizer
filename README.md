# budget-optimizer

Fit a response curve for each ad channel from weekly spend and outcome data, then recommend how to split a fixed weekly budget. The tool also reports how much to trust the recommendation.

The point of the repo is the checking. `scripts/validate.py` reruns simulated worlds where the true curves are known and prints how close the recommendation gets, including the cases where the data cannot answer the question.

Everything here runs on synthetic data. No ad account is contacted and no client data is used.

The gain ranges are experimental. They can cover the truth less often than their
90% label, especially when a lift test is wrong; the validation table includes that case.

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
  search: 155.1 per week
  social: 73.6 per week
  video: 101.4 per week

predicted gain: 12.1 per week (5th to 95th percentile -15.0 to 79.7)
```

Because the data is simulated, the true gain of that split can be computed from `truth.json`: 26.5 per week. The best split under the same limits would have gained 33.3. The range is wide and says the gain could be negative. That is the honest answer from three years of weekly data.

Input is a CSV with an `outcome` column and one `spend_<channel>` column per channel,
with at least 52 weeks. When `week` is present, dates are sorted and must be unique,
consecutive seven-day intervals. Without it, rows are treated as consecutive weeks in
their supplied order. Spend and outcome must be finite numbers; spend cannot be negative.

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
predicted gain: 13.2 per week (5th to 95th percentile -8.7 to 50.8)
```

The true gain of the calibrated split is 28.0 per week. The range narrows but stays wide.

In this example the numbers were chosen so the simulated geo test and the simulated weekly data describe the same world. With real data, `baseline_outcome` has to be worked out for the tested regions in the same units as the CSV, and that is a judgment the tool cannot make for you.

The test becomes one extra weighted equation in the fit. The tool also compares each test with a fit made without it and warns when they disagree by more than 2.5 standard errors.

For a complete `incrementality analyze --json` result, preserve the `alpha` and `df`
metadata rather than treating its t interval as a 95% normal interval. Save the JSON
as `geo-result.json`, then build the input without rounding the bounds:

```python
import json
from pathlib import Path

test = {
    "channel": "search", "spend_before": 60, "spend_after": 120,
    "baseline_outcome": 1200,
    "geo_result": json.loads(Path("geo-result.json").read_text()),
}
Path("lift_tests.json").write_text(json.dumps([test]))
```

The spend change and weekly baseline still have to describe the same experiment and
units as the weekly data. The metadata fixes the interval conversion; it does not
fix any calibration error in the source geo analysis. Flat inputs without `df`
retain the normal approximation for compatibility.

## How it works

1. **Model.** Weekly outcome is a baseline (intercept, linear trend, yearly sine and cosine) plus one term per channel. Each channel's spend first carries over into later weeks, `a_t = x_t + decay * a_(t-1)`, then saturates, `weight * a / (a + half_sat)`. Weights are kept nonnegative.
2. **Fit.** Decay and half-saturation are searched with several starting points. For each candidate the weights and baseline come from a bounded linear solve. A second pass adds a weak prior: half-saturation near typical spend (log scale, sd 1 in units of mean spend) and carry-over near 0.3 (sd 0.25), scaled by the noise the first pass found. Without it, a channel's weight and half-saturation trade off almost freely and the fit often runs to a bound.
3. **Ranges.** The residuals are scaled by 1.5, resampled in 8-week blocks, added to the fitted values, and the model is refit 30 times from the original answer. Lift test results are redrawn within their standard errors on each refit. The ranges are percentiles over those refits. The 1.5 is there because refitting a model to its own fitted values understates the uncertainty.
4. **Allocation.** The split that maximizes the fitted outcome averaged over those refits, under the budget and limits, using SLSQP on the concave curves. There is no penalty for moving away from the current mix. The gain is the outcome of the recommended split minus the current mix scaled to the same budget.
5. **Warnings.** Spend that barely varies (coefficient of variation under 0.15), two channels that move together (correlation over 0.85), a curve that hits a parameter bound, and a lift test that disagrees with the data.

## How it was checked

`python scripts/validate.py --runs 40 --seed 1` ran 40 simulated worlds per row, each with 156 weeks and 3 channels. Each run recommends a split of the mean total weekly spend and scores it against the true curves. This is the script's output, unedited:

| scenario | median error of the marginal return at mean spend | share of achievable gain captured (median) | true gain inside the 90% range | runs with a warning |
|---|---|---|---|---|
| standard | 15.9% | 87% | 85% | 0% |
| true curve shape 1.6 (model assumes 1) | 11.4% | 91% | 80% | 0% |
| spend correlation 0.95 | 44.3% | 19% | 88% | 100% |
| almost constant spend | 65.9% | 17% | 95% | 100% |
| half-saturation 4x typical spend (prior is off) | 19.1% | 87% | 100% | 0% |
| standard, correct lift tests | 8.8% | 92% | 82% | 2% |
| standard, one lift test twice too large | 33.2% | 26% | 10% | 92% |

What the table says:

- With three years of weekly data and no experiments, the marginal return of a channel is off by about a sixth in the median case, and the recommendation captures about 87% of the gain that was available. Single runs vary a lot, which is why the range is printed.
- When spend moves together or barely moves, the marginal returns are off by 44% to 66% and the recommendation captures under a fifth of the available gain. Every one of those runs carried a warning. In those cases the warning matters more than the split.
- Correct lift tests lower the error from 16% to 9% and raise the captured share to 92%.
- A wrong lift test pulls the fit toward it. The tool flagged 92% of those runs and 2% of the runs with correct tests, but the recommendation in the wrong-test runs is poor and its range misses the true gain almost every time. A flagged test should be checked before it is used.
- Coverage varies by scenario. Some rows fall below the 90% label, and the wrong-test
  row misses it badly. The 1.5 factor was set on other simulated worlds than the ones
  in this table, but still on the same simulator. These checks do not establish
  calibrated ranges for real accounts.
- Standard runs carry no warning, so the absence of a warning means the data looked identifiable. It does not mean the answer is right.

## What this does not show

- It is simulated data only. Real accounts have promotions, price changes, missing weeks and spend that follows demand, none of which the simulator contains.
- The prior centres half-saturation on typical spend. The simulator's channels sit near that, and the "4x typical spend" row shows the model still does fine when they do not, but a real channel far from typical spend can be pulled toward it. The ranges and the 1.5 factor were also tuned on this simulator.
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
