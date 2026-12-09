from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from budget_optimizer.allocate import recommend_split
from budget_optimizer.calibrate import LiftTest, from_geo_lift, lift_conflicts
from budget_optimizer.cli import _read_tests, main
from budget_optimizer.model import Curve, Fit, check_data
from budget_optimizer.simulate import simulate_weeks
from budget_optimizer.uncertainty import bootstrap_fits, marginal_return_range


@pytest.fixture
def simple_fit():
    data = pd.DataFrame({"spend_a": [100.0] * 52, "spend_b": [100.0] * 52,
                         "outcome": [100.0] * 52})
    return Fit(
        {"a": Curve("a", 0.0, 100.0, 0.3), "b": Curve("b", 1000.0, 100.0, 0.3)},
        1.0, [], data, np.array([0.3, 0.3, 1.0, 1.0]), {"a": 100.0, "b": 100.0},
        np.zeros(4), np.full(52, 100.0),
    )


@pytest.mark.parametrize("budget", [np.nan, np.inf, -np.inf])
def test_nonfinite_budget_is_rejected(simple_fit, budget):
    with pytest.raises(ValueError, match="budget"):
        recommend_split(simple_fit, [], budget)


@pytest.mark.parametrize("value", [-100.0, np.nan, np.inf])
@pytest.mark.parametrize("which", ["minimums", "maximums"])
def test_invalid_channel_limits_are_rejected(simple_fit, value, which):
    with pytest.raises(ValueError, match="limit"):
        recommend_split(simple_fit, [], 100.0, **{which: {"a": value}})


def test_bootstrap_channel_mismatch_is_rejected(simple_fit):
    other = replace(simple_fit, curves={"a": simple_fit.curves["a"]})
    with pytest.raises(ValueError, match="channel"):
        recommend_split(simple_fit, [other], 100.0)


@pytest.mark.parametrize("column", ["outcome", "spend_search"])
@pytest.mark.parametrize("value", [np.inf, -np.inf, "not a number"])
def test_nonfinite_or_nonnumeric_data_is_rejected(column, value):
    data, _ = simulate_weeks(n_weeks=52)
    data[column] = data[column].astype(object)
    data.loc[0, column] = value
    with pytest.raises(ValueError, match="numeric|finite"):
        check_data(data)


def test_week_dates_restore_chronological_order():
    data, _ = simulate_weeks(n_weeks=52)
    _, clean = check_data(data.iloc[::-1])
    pd.testing.assert_frame_equal(clean, data)


@pytest.mark.parametrize("kind", ["duplicate", "gap", "invalid", "missing"])
def test_invalid_week_dates_are_rejected(kind):
    data, _ = simulate_weeks(n_weeks=53)
    if kind == "duplicate":
        data.loc[1, "week"] = data.loc[0, "week"]
    elif kind == "gap":
        data = data.drop(index=1)
    else:
        data.loc[0, "week"] = "bad date" if kind == "invalid" else None
    with pytest.raises(ValueError, match="week"):
        check_data(data)


@pytest.mark.parametrize("field,value", [
    ("se", 0.0), ("se", -1.0), ("se", np.nan), ("se", np.inf),
    ("spend_before", -1.0), ("spend_after", np.nan),
    ("incremental_outcome", np.inf), ("channel", ""),
])
def test_invalid_lift_test_is_rejected(field, value):
    values = {"channel": "a", "spend_before": 0.0, "spend_after": 1.0,
                  "incremental_outcome": 1.0, "se": 0.5}
    values[field] = value
    with pytest.raises(ValueError, match=field):
        LiftTest(**values)


def test_geo_interval_conversion_respects_confidence_and_t_degrees_of_freedom():
    test = from_geo_lift("a", 0.0, 1.0, 0.1, -0.2137069, 0.4137069, 100.0,
                         alpha=0.1, df=6)
    # t(6)'s 95th percentile is 1.943180; half-width .3137069 gives SE 16.14398.
    assert test.se == pytest.approx(16.14398, rel=1e-5)


@pytest.mark.parametrize("args", [
    {"ci_low": 0.2, "ci_high": 0.1}, {"baseline_outcome": -100.0},
    {"alpha": 0.0}, {"df": 0.0}, {"lift": np.nan},
])
def test_invalid_geo_interval_is_rejected(args):
    values = {"channel": "a", "spend_before": 0.0, "spend_after": 1.0, "lift": 0.1,
                  "ci_low": 0.0, "ci_high": 0.2, "baseline_outcome": 100.0}
    values.update(args)
    with pytest.raises(ValueError):
        from_geo_lift(**values)


@pytest.mark.parametrize("kwargs", [
    {"n_boot": 0}, {"n_boot": -1}, {"block": 0}, {"block": -1},
    {"inflate": -1.0}, {"inflate": np.nan},
])
def test_invalid_bootstrap_settings_are_rejected(simple_fit, kwargs):
    with pytest.raises(ValueError):
        bootstrap_fits(simple_fit, **kwargs)


@pytest.mark.parametrize("level", [0.0, 1.0, np.nan])
def test_invalid_range_level_is_rejected(simple_fit, level):
    with pytest.raises(ValueError, match="level"):
        marginal_return_range([simple_fit], "a", 100.0, level=level)


def test_calibrated_fit_cannot_validate_its_own_lift_test(simple_fit):
    test = LiftTest("a", 0.0, 1.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="uncalibrated|without"):
        lift_conflicts(replace(simple_fit, lift_tests=(test,)), [], [test])


@pytest.mark.parametrize("n_boot", [0, 1])
def test_cli_rejects_insufficient_bootstraps_before_loading_data(capsys, n_boot):
    assert main(["allocate", "--csv", "does-not-exist.csv", "--budget", "100",
                 "--n-boot", str(n_boot)]) == 2
    assert "n-boot" in capsys.readouterr().err


def test_nested_geo_result_uses_exported_interval_metadata(tmp_path):
    import json

    path = tmp_path / "tests.json"
    path.write_text(json.dumps([{
        "channel": "a", "spend_before": 0, "spend_after": 1,
        "baseline_outcome": 100,
        "geo_result": {"lift": 0.1, "ci_low": -0.2137069, "ci_high": 0.4137069,
                       "alpha": 0.1, "df": 6, "weights": {"r01": 1.0}, "p_value": 0.4},
    }]))
    assert _read_tests(str(path))[0].se == pytest.approx(16.14398, rel=1e-5)


def test_asymmetric_geo_interval_is_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        from_geo_lift("a", 0.0, 1.0, 0.1, 0.0, 0.3, 100.0)


def test_geo_interval_accepts_independently_rounded_four_decimal_values():
    test = from_geo_lift("a", 0.0, 1.0, 0.1003, -0.2135, 0.4140, 100.0)
    assert test.incremental_outcome == pytest.approx(10.03)
    assert test.se == pytest.approx((0.4140 + 0.2135) / 2 / 1.96 * 100.0)
