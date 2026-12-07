import numpy as np
import pytest

from budget_optimizer.calibrate import LiftTest, from_geo_lift, lift_conflicts
from budget_optimizer.model import fit_curves
from budget_optimizer.simulate import simulate_weeks
from budget_optimizer.uncertainty import bootstrap_fits


def _true_test(truth, channel, se_share=0.1, scale=1.0):
    ch = truth.channels[channel]
    before, after = 0.5 * ch.mean_spend, 1.5 * ch.mean_spend
    gain = truth.steady(channel, after) - truth.steady(channel, before)
    return LiftTest(channel, before, after, scale * gain, se_share * gain)


def test_from_geo_lift_converts_units():
    t = from_geo_lift("search", 50.0, 150.0, lift=0.04, ci_low=0.02, ci_high=0.06,
                      baseline_outcome=1000.0)
    assert t.incremental_outcome == pytest.approx(40.0)
    assert t.se == pytest.approx(0.02 / 1.96 * 1000.0)
    assert (t.channel, t.spend_before, t.spend_after) == ("search", 50.0, 150.0)


def test_calibration_moves_fit_toward_test():
    plain_err, cal_err = [], []
    for seed in (51, 52, 53):
        data, truth = simulate_weeks(n_weeks=104, spend_corr=0.95, seed=seed)
        test = _true_test(truth, "search")
        true_w = truth.channels["search"].weight
        plain = fit_curves(data)
        cal = fit_curves(data, lift_tests=[test])
        plain_err.append(abs(plain.curves["search"].weight - true_w) / true_w)
        cal_err.append(abs(cal.curves["search"].weight - true_w) / true_w)
        assert cal.lift_tests == (test,)
    assert np.mean(cal_err) < np.mean(plain_err)


def test_wrong_test_triggers_conflict_warning():
    data, truth = simulate_weeks(n_weeks=156, spend_corr=0.1, seed=54)
    fit = fit_curves(data)
    fits = bootstrap_fits(fit, n_boot=15, seed=1)
    assert lift_conflicts(fit, fits, [_true_test(truth, "search")]) == []
    warnings = lift_conflicts(fit, fits, [_true_test(truth, "search", scale=2.0)])
    assert len(warnings) == 1 and "search" in warnings[0]


def test_unknown_channel_raises():
    data, _ = simulate_weeks(n_weeks=104, seed=55)
    bad = LiftTest("tv", 10.0, 20.0, 5.0, 1.0)
    with pytest.raises(ValueError, match="unknown channel"):
        fit_curves(data, lift_tests=[bad])
    with pytest.raises(ValueError, match="se must be positive"):
        fit_curves(data, lift_tests=[LiftTest("search", 10.0, 20.0, 5.0, 0.0)])
