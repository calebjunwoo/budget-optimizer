"""Use geo experiment results to pin down a channel's curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


def from_geo_lift(
    channel: str,
    spend_before: float,
    spend_after: float,
    lift: float,
    ci_low: float,
    ci_high: float,
    baseline_outcome: float,
) -> LiftTest:
    """Turn a relative lift and its 95% interval into outcome units."""
    return LiftTest(
        channel,
        spend_before,
        spend_after,
        lift * baseline_outcome,
        (ci_high - ci_low) / 2 / 1.96 * baseline_outcome,
    )


def _predicted_gain(fit: Fit, test: LiftTest) -> float:
    curve = fit.curves[test.channel]
    return curve.steady_response(test.spend_after) - curve.steady_response(test.spend_before)


def lift_conflicts(fit: Fit, fits: list[Fit], tests: list[LiftTest]) -> list[str]:
    """Warn about each test the model's own curve disagrees with by more than 2.5 standard errors.

    Pass a fit made without the tests: a fit forced through a test cannot disagree with it.
    """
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
