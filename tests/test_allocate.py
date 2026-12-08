from dataclasses import replace

import pytest

from budget_optimizer.allocate import recommend_split
from budget_optimizer.model import Curve, fit_curves
from budget_optimizer.simulate import simulate_weeks
from budget_optimizer.uncertainty import bootstrap_fits


@pytest.fixture(scope="module")
def fitted():
    data, _ = simulate_weeks(n_weeks=104, seed=41)
    fit = fit_curves(data)
    return fit, bootstrap_fits(fit, n_boot=8, seed=1)


def _with_curves(fit, curves):
    return replace(fit, curves=curves)


def test_split_sums_to_budget_and_respects_limits(fitted):
    fit, fits = fitted
    rec = recommend_split(
        fit, fits, 300.0, minimums={"search": 50.0}, maximums={"video": 60.0}
    )
    assert sum(rec.split.values()) == pytest.approx(300.0, rel=1e-6)
    assert rec.split["search"] >= 50.0 - 1e-6
    assert rec.split["video"] <= 60.0 + 1e-6
    assert sum(rec.current.values()) == pytest.approx(300.0, rel=1e-6)


def test_symmetric_channels_split_equally(fitted):
    fit, _ = fitted
    same = {n: Curve(n, 500.0, 100.0, 0.3) for n in fit.curves}
    rec = recommend_split(_with_curves(fit, same), [_with_curves(fit, same)], 300.0)
    values = list(rec.split.values())
    assert max(values) - min(values) < 1.0


def test_interior_optimum_equalizes_marginal_returns(fitted):
    fit, _ = fitted
    rec = recommend_split(fit, [fit], 300.0)
    marginals = []
    for n, c in fit.curves.items():
        h = 1e-3
        marginals.append(
            (c.steady_response(rec.split[n] + h) - c.steady_response(rec.split[n] - h)) / (2 * h)
        )
    assert max(marginals) / min(marginals) < 1.02


def test_more_budget_never_lowers_predicted_outcome(fitted):
    fit, fits = fitted
    totals = []
    for b in (150.0, 300.0, 450.0):
        rec = recommend_split(fit, fits, b)
        totals.append(sum(fit.curves[n].steady_response(x) for n, x in rec.split.items()))
    assert totals[0] <= totals[1] <= totals[2]


def test_infeasible_limits_raise(fitted):
    fit, fits = fitted
    with pytest.raises(ValueError, match="infeasible"):
        recommend_split(fit, fits, 100.0, minimums={"search": 80.0, "social": 80.0})
    with pytest.raises(ValueError, match="infeasible"):
        recommend_split(fit, fits, 500.0, maximums={"search": 10.0, "social": 10.0, "video": 10.0})


def test_gain_range_orders_and_current_is_not_beaten_by_worse_split(fitted):
    fit, fits = fitted
    rec = recommend_split(fit, fits, 300.0)
    assert rec.gain_low <= rec.gain_high
    assert rec.gain >= -1e-6


def test_unknown_channel_in_limits_raises(fitted):
    fit, fits = fitted
    with pytest.raises(ValueError, match="unknown channel"):
        recommend_split(fit, fits, 300.0, maximums={"tv": 50.0})


def test_split_averages_over_disagreeing_fits(fitted):
    fit, _ = fitted
    names = list(fit.curves)
    a = {n: Curve(n, 500.0 if n == names[0] else 100.0, 100.0, 0.3) for n in names}
    b = {n: Curve(n, 500.0 if n == names[1] else 100.0, 100.0, 0.3) for n in names}
    fa, fb = _with_curves(fit, a), _with_curves(fit, b)
    only_a = recommend_split(fa, [fa], 300.0).split
    both = recommend_split(fa, [fa, fb], 300.0).split
    assert both[names[0]] < only_a[names[0]]
    assert both[names[1]] > only_a[names[1]]
