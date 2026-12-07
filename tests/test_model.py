import numpy as np
import pandas as pd
import pytest

from budget_optimizer.model import Curve, check_data, fit_curves, identifiability
from budget_optimizer.simulate import simulate_weeks


@pytest.fixture(scope="module")
def clean():
    return simulate_weeks(n_weeks=156, noise_sd=5.0, seed=11)


def test_check_data_errors(clean):
    data, _ = clean
    with pytest.raises(ValueError, match="52"):
        check_data(data.head(30))
    zero = data.copy()
    zero["spend_video"] = 0.0
    with pytest.raises(ValueError, match="video"):
        check_data(zero)
    nan = data.copy()
    nan.loc[3, "spend_search"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        check_data(nan)
    neg = data.copy()
    neg.loc[3, "spend_social"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        check_data(neg)
    with pytest.raises(ValueError, match="outcome"):
        check_data(data.drop(columns="outcome"))


def test_check_data_returns_channels(clean):
    data, _ = clean
    channels, frame = check_data(data)
    assert channels == ["search", "social", "video"]
    assert len(frame) == len(data)


def test_identifiability_flags_corr_and_low_cv():
    corr, _ = simulate_weeks(n_weeks=156, spend_corr=0.97, seed=2)
    assert any("correlated" in w for w in identifiability(corr))
    flat, _ = simulate_weeks(n_weeks=156, spend_cv=0.03, seed=2)
    assert any("varies" in w for w in identifiability(flat))
    healthy, _ = simulate_weeks(n_weeks=156, spend_corr=0.1, seed=2)
    assert identifiability(healthy) == []


def test_curve_response_increasing():
    c = Curve("x", weight=100.0, half_sat=50.0, decay=0.3)
    values = [c.steady_response(s) for s in (0, 10, 50, 200)]
    assert values[0] == 0.0
    assert (np.diff(values) > 0).all()


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_fit_recovers_curves_on_clean_data(seed):
    data, truth = simulate_weeks(n_weeks=156, noise_sd=5.0, seed=seed)
    fit = fit_curves(data)
    total_est = total_real = 0.0
    for name, true in truth.channels.items():
        est = fit.curves[name].steady_response(true.mean_spend)
        real = truth.steady(name, true.mean_spend)
        assert est == pytest.approx(real, rel=0.30), name
        total_est += est
        total_real += real
    assert total_est == pytest.approx(total_real, rel=0.15)
    assert fit.sigma < 8.0


def test_fit_warns_when_spend_correlated():
    data, _ = simulate_weeks(n_weeks=156, spend_corr=0.97, seed=5)
    fit = fit_curves(data)
    assert any("correlated" in w for w in fit.warnings)


def test_fit_accepts_frame_without_extra_columns(clean):
    data, _ = clean
    fit = fit_curves(pd.concat([data, pd.Series(1, index=data.index, name="note")], axis=1))
    assert set(fit.curves) == {"search", "social", "video"}
