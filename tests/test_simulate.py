import numpy as np
import pytest

from budget_optimizer.simulate import ChannelTruth, simulate_weeks


def test_columns_and_length():
    df, truth = simulate_weeks(n_weeks=80, seed=1)
    assert len(df) == 80
    assert list(df.columns) == ["week", "spend_search", "spend_social", "spend_video", "outcome"]
    assert set(truth.channels) == {"search", "social", "video"}


def test_deterministic_for_seed():
    a, _ = simulate_weeks(n_weeks=60, seed=3)
    b, _ = simulate_weeks(n_weeks=60, seed=3)
    assert a.equals(b)


def test_spend_positive_and_cv_close():
    df, _ = simulate_weeks(n_weeks=400, spend_cv=0.35, seed=2)
    for col in ["spend_search", "spend_social", "spend_video"]:
        assert (df[col] > 0).all()
        cv = df[col].std() / df[col].mean()
        assert cv == pytest.approx(0.35, abs=0.1)


def _mean_corr(df):
    c = df[["spend_search", "spend_social", "spend_video"]].corr().to_numpy()
    return c[np.triu_indices(3, 1)].mean()


def test_spend_corr_controls_correlation():
    high, _ = simulate_weeks(n_weeks=400, spend_corr=0.9, seed=4)
    low, _ = simulate_weeks(n_weeks=400, spend_corr=0.0, seed=4)
    assert _mean_corr(high) > 0.7
    assert _mean_corr(low) < 0.3


def test_truth_response_increasing_and_concave():
    _, truth = simulate_weeks(n_weeks=60, seed=5)
    for name in truth.channels:
        grid = [truth.response({n: (x if n == name else 0.0) for n in truth.channels})
                for x in (10.0, 50.0, 100.0, 200.0, 400.0)]
        assert (np.diff(grid) > 0).all()
        steps = np.diff(grid) / np.diff([10.0, 50.0, 100.0, 200.0, 400.0])
        assert (np.diff(steps) < 0).all()


def test_best_split_sums_to_budget_and_beats_equal_split():
    _, truth = simulate_weeks(n_weeks=60, seed=6)
    budget = 300.0
    best = truth.best_split(budget)
    assert sum(best.values()) == pytest.approx(budget)
    equal = {n: budget / 3 for n in truth.channels}
    assert truth.response(best) > truth.response(equal)


@pytest.mark.parametrize("options", [
    {"n_weeks": 0}, {"n_weeks": -1}, {"n_weeks": 52.5}, {"n_weeks": True},
    {"spend_corr": -0.1}, {"spend_corr": 1.2}, {"spend_corr": np.nan},
    {"spend_cv": -0.1}, {"spend_cv": np.inf},
    {"noise_sd": -1.0}, {"noise_sd": np.nan},
    {"channels": {}},
])
def test_invalid_simulator_settings_raise_before_generating_data(options):
    with pytest.raises(ValueError):
        simulate_weeks(**options)


@pytest.mark.parametrize("field,value", [
    ("weight", -1.0), ("weight", np.inf),
    ("half_sat", 0.0), ("half_sat", np.nan),
    ("decay", -0.1), ("decay", 1.0),
    ("shape", 0.0), ("shape", np.inf),
    ("mean_spend", 0.0), ("mean_spend", -1.0),
])
def test_invalid_ground_truth_curves_are_rejected(field, value):
    values = {"weight": 600.0, "half_sat": 100.0, "decay": 0.3}
    values[field] = value
    with pytest.raises(ValueError, match=field):
        ChannelTruth(**values)


def test_simulator_accepts_zero_variation_and_noise_boundaries():
    data, _ = simulate_weeks(n_weeks=2, spend_corr=1.0, spend_cv=0.0, noise_sd=0.0)
    assert np.isfinite(data.drop(columns="week").to_numpy()).all()
    assert data["spend_search"].tolist() == [100.0, 100.0]
