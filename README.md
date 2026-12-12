# budget-optimizer

Fit a response curve for each ad channel from weekly spend and outcome data, then recommend how to split a fixed weekly budget. The tool also reports how much to trust the recommendation.

The point of the repo is the checking. `scripts/validate.py` reruns simulated worlds where the true curves are known and prints how close the recommendation gets, including the cases where the data cannot answer the question. Everything here runs on synthetic data. No ad account is contacted and no client data is used.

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
$ budget-optimizer allocate --data weekly.csv --budget 330 --max video=120 --current search=120,social=120,video=90
warning: search: the data cannot separate this channel from the others (effect standard error 0.21); its curve is weak
recommended split (budget 330):
  search    121.02   (90% range 115.9 to 125.9)
  social    88.98   (90% range 86.7 to 90.6)
  video    120.00   (90% range 119.3 to 120.0)
expected outcome 1005.6 per week, vs 992.8 at the current split
predicted gain: +12.8 per week (90% range +4.7 to +31.1)
```

The true optimum for this simulated world is 122 / 88 / 120 with a true gain of 11.4 per week, so the recommendation and the gain are close here.

The warning is part of the point. In this dataset, search spend barely moved on its own, so the data cannot say what search does. Rather than hide that behind a precise-looking curve, the tool keeps the channel near its current spend and says why. What would fix it is a test that moves search spend on its own; `incrementality-lab` designs and reads those.

## Design choices

The response curve is a Hill curve (the saturation shape used in media-mix models): outcome rises with spend, then flattens. The fit is a penalised regression that takes all channels together, along with a trend and a yearly pattern. The penalty keeps every curve close to a shared one, so a channel the data says little about is pulled toward the others instead of going to an extreme.

The recommended split is the one that maximises the fitted outcome subject to the budget and any per-channel minimums and maximums. The ranges come from a block bootstrap over time, refitting on each resample.

## Verification

`scripts/validate.py` runs the whole pipeline on simulated worlds where the true curves are known, and repeats each case. The cases vary how much the history can tell the tool: spend that moves a lot against spend that barely moves, with and without a geo lift test anchoring one channel, and with a lift test that is wrong.

| Case | Spend history | Lift test | Mean true gain | Share of optimum | Gain range covers truth | Mean range width |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| spend moves a lot | wide | none | +4.1/wk | 0.94 | 0.80 | 38.3/wk |
| spend barely moves | narrow | none | +2.3/wk | 0.53 | 0.85 | 46.8/wk |
| spend barely moves, correct lift test | narrow | correct | +4.3/wk | 0.98 | 0.50 | 17.3/wk |
| spend barely moves, wrong lift test | narrow | wrong | -8.0/wk | 0.00 | 0.05 | 15.2/wk |

The default is 20 repeats per case, so treat the decimals as rough; the last column is the average width of the 90% gain range. Reading the table:

- When spend moves a lot, the recommendation captures 94% of the best possible gain, and the gain range covers the true gain in 80% of the repeats, against a 90% label.
- When spend barely moves, the tool plays safe and moves little: it captures 53% of the optimum, the range is wide, and it covers the truth 85% of the time. The data does not support more.
- A correct lift test is what unlocks the rest: 98% of the optimum, with a narrower range.

```bash
python scripts/validate.py --reps 20
```

`tests/` covers the simulator, the fit, the allocation, the bootstrap and the CLI. The CI workflow runs them on Python 3.11, 3.12 and 3.13.

## Scope

The gain ranges are experimental: they can cover the truth less often than their 90% label, especially when a lift test is wrong, and a wrong lift test makes the recommendation confidently wrong (mean true gain -8.0/wk in the table above) — the tool can warn when a lift test disagrees with the weekly data, but it cannot tell which one is wrong. Simulated spend moves on its own schedule with no outside shocks, so real data where spend follows demand would need care. Input is a weekly CSV; there is no connection to an ad platform.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m pytest
```

## Layout

- `src/budget_optimizer/` — simulator, curve fitting, allocation, bootstrap, CLI
- `scripts/validate.py` — the validation table above
- `tests/` — test suite

## Licence

MIT.
