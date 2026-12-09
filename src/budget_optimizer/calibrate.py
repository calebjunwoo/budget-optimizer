"""Use geo experiment results to pin down a channel's curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .model import Fit

CONFLICT_Z = 2.5


@dataclass(frozen=True)
class LiftTest:
    """Weekly spend moved from ``spend_before`` to ``spend_after`` and the outcome moved by
    ``incremental_outcome`` per week, give or take ``se``."""

    channel: str
    spend_before: float
    spend_after: float
    incremental_outcome: float
    se: float

    def __post_init__(self):
        if not isinstance(self.channel, str) or not self.channel.strip():
            raise ValueError("lift test channel must be a nonempty string")
        for name in ("spend_before", "spend_after", "incremental_outcome", "se"):
            value = getattr(self, name)
            try:
                valid = np.isfinite(value)
            except TypeError:
                valid = False
            if not valid:
                raise ValueError(f"lift test {name} must be finite")
            if name.startswith("spend_") and value < 0:
                raise ValueError(f"lift test {name} must be nonnegative")
        if self.se <= 0:
            raise ValueError("lift test se must be positive")


def from_geo_lift(
    channel: str,
    spend_before: float,
    spend_after: float,
    lift: float,
    ci_low: float,
    ci_high: float,
    baseline_outcome: float,
    *,
    alpha: float = 0.05,
    df: float | None = None,
) -> LiftTest:
    """Turn a symmetric relative-lift interval into outcome units.

    Supply the original confidence level and t degrees of freedom when available.
    Without metadata the legacy 95% normal approximation is retained.
    """
    values = [lift, ci_low, ci_high, baseline_outcome, alpha]
    try:
        finite = np.isfinite(values).all()
    except TypeError:
        finite = False
    if not finite:
        raise ValueError("geo lift values must be finite numbers")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if baseline_outcome <= 0:
        raise ValueError("baseline_outcome must be positive")
    if not ci_low < ci_high or not ci_low <= lift <= ci_high:
        raise ValueError("geo interval must have ordered bounds containing lift")
    # Independent rounding of the estimate and bounds to four decimal places can
    # shift the apparent midpoint slightly. Larger asymmetry cannot be inverted
    # into one normal/t standard error from width alone.
    if not np.isclose((ci_low + ci_high) / 2.0, lift, rtol=1e-5, atol=5e-5):
        raise ValueError("geo interval must be symmetric around lift")
    if df is not None:
        if not np.isfinite(df) or df <= 0:
            raise ValueError("df must be positive and finite")
        critical = stats.t.ppf(1.0 - alpha / 2.0, df)
    else:
        critical = 1.96 if alpha == 0.05 else stats.norm.ppf(1.0 - alpha / 2.0)
    return LiftTest(
        channel,
        spend_before,
        spend_after,
        lift * baseline_outcome,
        (ci_high - ci_low) / 2 / critical * baseline_outcome,
    )


def _predicted_gain(fit: Fit, test: LiftTest) -> float:
    curve = fit.curves[test.channel]
    return curve.steady_response(test.spend_after) - curve.steady_response(test.spend_before)


def lift_conflicts(fit: Fit, fits: list[Fit], tests: list[LiftTest]) -> list[str]:
    """Warn about each test the model's own curve disagrees with by more than 2.5 standard errors.

    Pass a fit made without the tests: a fit forced through a test cannot disagree with it.
    """
    if fit.lift_tests or any(f.lift_tests for f in fits):
        raise ValueError("lift_conflicts needs uncalibrated fits made without lift tests")
    if any(set(f.channels) != set(fit.channels) for f in fits):
        raise ValueError("bootstrap fits must have the same channels")
    warnings = []
    for t in tests:
        if t.channel not in fit.curves:
            raise ValueError(f"unknown channel {t.channel!r}")
        spread = float(np.std([_predicted_gain(f, t) for f in fits])) if fits else 0.0
        z = abs(t.incremental_outcome - _predicted_gain(fit, t)) / np.hypot(t.se, spread)
        if z > CONFLICT_Z:
            warnings.append(
                f"the lift test on {t.channel} disagrees with the weekly data "
                f"(gap of {z:.1f} standard errors); check the test or the model before using it"
            )
    return warnings
