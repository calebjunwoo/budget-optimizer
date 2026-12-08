import numpy as np
import pytest

from budget_optimizer.model import fit_curves
from budget_optimizer.simulate import simulate_weeks
from budget_optimizer.uncertainty import bootstrap_fits, marginal_return_range


def _true_marginal(truth, name, spend):
    h = 1e-3
    return (truth.steady(name, spend + h) - truth.steady(name, spend - h)) / (2 * h)


def test_bootstrap_returns_requested_count():
    data, _ = simulate_weeks(n_weeks=104, seed=21)
    fit = fit_curves(data)
    fits = bootstrap_fits(fit, n_boot=6, seed=1)
    assert len(fits) == 6
    assert all(set(f.curves) == set(fit.curves) for f in fits)


def test_bootstrap_is_deterministic():
    data, _ = simulate_weeks(n_weeks=104, seed=22)
    fit = fit_curves(data)
    a = bootstrap_fits(fit, n_boot=4, seed=3)
    b = bootstrap_fits(fit, n_boot=4, seed=3)
    assert [f.curves["search"].weight for f in a] == [f.curves["search"].weight for f in b]


def test_range_contains_truth_for_most_channels_on_fixed_seed():
    data, truth = simulate_weeks(n_weeks=156, spend_corr=0.1, seed=23)
    fit = fit_curves(data)
    fits = bootstrap_fits(fit, n_boot=25, seed=1)
    inside = 0
    for name, ch in truth.channels.items():
        lo, hi = marginal_return_range(fits, name, ch.mean_spend, level=0.9)
        inside += lo <= _true_marginal(truth, name, ch.mean_spend) <= hi
    assert inside >= 2


def _mean_relative_width(corr: float, seed: int) -> float:
    data, truth = simulate_weeks(n_weeks=156, spend_corr=corr, seed=seed)
    fits = bootstrap_fits(fit_curves(data), n_boot=20, seed=2)
    widths = []
    for name, ch in truth.channels.items():
        lo, hi = marginal_return_range(fits, name, ch.mean_spend)
        widths.append((hi - lo) / max((hi + lo) / 2, 1e-9))
    return float(np.mean(widths))


def test_ranges_wider_when_spend_correlated():
    wide = np.mean([_mean_relative_width(0.95, s) for s in (31, 32)])
    narrow = np.mean([_mean_relative_width(0.1, s) for s in (31, 32)])
    assert wide > narrow


def test_range_orders_low_below_high():
    data, _truth = simulate_weeks(n_weeks=104, seed=24)
    fits = bootstrap_fits(fit_curves(data), n_boot=8, seed=1)
    lo, hi = marginal_return_range(fits, "search", 100.0)
    assert lo <= hi
    with pytest.raises(ValueError, match="no fits"):
        marginal_return_range([], "search", 100.0)


def test_inflate_widens_ranges():
    data, _ = simulate_weeks(n_weeks=104, seed=25)
    fit = fit_curves(data)
    narrow = bootstrap_fits(fit, n_boot=10, seed=1, inflate=1.0)
    wide = bootstrap_fits(fit, n_boot=10, seed=1, inflate=2.5)
    n_lo, n_hi = marginal_return_range(narrow, "search", 100.0)
    w_lo, w_hi = marginal_return_range(wide, "search", 100.0)
    assert (w_hi - w_lo) > (n_hi - n_lo)


def test_lift_test_noise_enters_the_bootstrap():
    from budget_optimizer.calibrate import LiftTest

    data, truth = simulate_weeks(n_weeks=104, seed=26)
    ch = truth.channels["search"]
    gain = truth.steady("search", 1.5 * ch.mean_spend) - truth.steady("search", 0.5 * ch.mean_spend)
    test = LiftTest("search", 0.5 * ch.mean_spend, 1.5 * ch.mean_spend, gain, 0.5 * gain)
    fit = fit_curves(data, lift_tests=[test])
    fits = bootstrap_fits(fit, n_boot=10, seed=1, inflate=0.0)
    weights = {round(f.curves["search"].weight, 3) for f in fits}
    assert len(weights) > 1
