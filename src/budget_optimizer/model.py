"""Response curves fit by variable projection.

Each channel has two nonlinear parameters (carry-over decay and half-saturation, in units
of the channel's mean spend). Given those, the channel weights and the baseline are linear
and are solved exactly, so the outer search only moves ``2 * channels`` numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import lfilter

MIN_WEEKS = 52
DECAY_MAX = 0.9
K_MIN, K_MAX = 0.05, 20.0
LOW_CV = 0.15
HIGH_CORR = 0.85
N_BASELINE = 4
PRIOR_K_SD = 1.0  # log half-saturation, in units of mean spend, centred on 1
PRIOR_DECAY = (0.3, 0.25)  # mean and sd of the weekly carry-over


@dataclass(frozen=True)
class Curve:
    name: str
    weight: float
    half_sat: float
    decay: float

    def steady_response(self, spend: float) -> float:
        """Weekly outcome from holding ``spend`` constant every week."""
        a = max(spend, 0.0) / (1.0 - self.decay)
        return float(self.weight * a / (a + self.half_sat))


@dataclass(frozen=True)
class Fit:
    curves: dict[str, Curve]
    sigma: float
    warnings: list[str]
    data: pd.DataFrame
    theta: np.ndarray
    scales: dict[str, float]
    baseline_coef: np.ndarray
    fitted: np.ndarray
    lift_tests: tuple = field(default_factory=tuple)

    @property
    def channels(self) -> list[str]:
        return list(self.curves)


def check_data(data: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Validate a weekly frame and return ``(channel names, cleaned frame)``."""
    if "outcome" not in data.columns:
        raise ValueError("data needs an 'outcome' column")
    channels = [c[len("spend_"):] for c in data.columns if c.startswith("spend_")]
    if not channels:
        raise ValueError("data needs at least one 'spend_<channel>' column")
    cols = ["outcome"] + [f"spend_{c}" for c in channels]
    frame = data.copy().reset_index(drop=True)
    if len(frame) < MIN_WEEKS:
        raise ValueError(f"need at least {MIN_WEEKS} weeks of data, got {len(frame)}")
    if frame[cols].isna().any().any():
        raise ValueError("data has NaN values in spend or outcome")
    try:
        numeric = frame[cols].apply(pd.to_numeric, errors="raise")
        finite = np.isfinite(numeric.to_numpy(dtype=float)).all()
    except (TypeError, ValueError):
        raise ValueError("spend and outcome must be numeric and finite") from None
    if not finite:
        raise ValueError("spend and outcome must be numeric and finite")
    frame[cols] = numeric
    if "week" in frame:
        try:
            weeks = pd.to_datetime(frame["week"], errors="raise", format="mixed")
        except (TypeError, ValueError):
            raise ValueError("week must contain valid weekly dates") from None
        if weeks.isna().any() or weeks.duplicated().any():
            raise ValueError("week must have unique, nonmissing dates")
        order = weeks.sort_values().index
        ordered = weeks.loc[order]
        if not (ordered.diff().iloc[1:] == pd.Timedelta(days=7)).all():
            raise ValueError("week dates must be consecutive at 7-day intervals")
        frame = frame.loc[order].reset_index(drop=True)
    for c in channels:
        col = frame[f"spend_{c}"]
        if (col < 0).any():
            raise ValueError(f"channel {c} has negative spend")
        if col.sum() <= 0:
            raise ValueError(f"channel {c} has zero spend in every week")
    return channels, frame


def identifiability(data: pd.DataFrame) -> list[str]:
    """Plain-language warnings about data that cannot separate the channels."""
    channels, frame = check_data(data)
    warnings = []
    for c in channels:
        col = frame[f"spend_{c}"]
        cv = col.std() / col.mean()
        if cv < LOW_CV:
            warnings.append(
                f"spend on {c} barely varies (CV {cv:.2f}), so its curve is weakly identified"
            )
    if len(channels) > 1:
        corr = frame[[f"spend_{c}" for c in channels]].corr().abs()
        for i, a in enumerate(channels):
            for b in channels[i + 1:]:
                if corr.loc[f"spend_{a}", f"spend_{b}"] > HIGH_CORR:
                    warnings.append(
                        f"spend on {a} and {b} is highly correlated "
                        f"({corr.loc[f'spend_{a}', f'spend_{b}']:.2f}), so their effects "
                        "cannot be told apart"
                    )
    return warnings


def _columns(xs: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    c = xs.shape[1]
    decays, ks = theta[:c], theta[c:]
    t = np.arange(n)
    cols = [np.ones(n), t / n, np.sin(2 * np.pi * t / 52.0), np.cos(2 * np.pi * t / 52.0)]
    for i in range(c):
        a = lfilter([1.0], [1.0, -decays[i]], xs[:, i])
        cols.append(a / (a + ks[i]))
    return np.column_stack(cols)


def _lift_rows(theta: np.ndarray, c: int, rows) -> tuple[np.ndarray, np.ndarray]:
    """Extra least-squares rows from lift tests: ``w * weight * (h(after) - h(before)) = w * gain``.

    Each row is ``(channel index, spend before, spend after, gain, w)`` with spend in the
    scaled units the model works in.
    """
    mat = np.zeros((len(rows), N_BASELINE + c))
    target = np.zeros(len(rows))
    for r, (i, before, after, gain, w) in enumerate(rows):
        decay, k = theta[i], theta[c + i]
        a0, a1 = before / (1 - decay), after / (1 - decay)
        mat[r, N_BASELINE + i] = w * (a1 / (a1 + k) - a0 / (a0 + k))
        target[r] = w * gain
    return mat, target


def _solve(x: np.ndarray, y: np.ndarray, c: int, theta=None, rows=()) -> np.ndarray:
    if len(rows):
        mat, target = _lift_rows(theta, c, rows)
        x, y = np.vstack([x, mat]), np.concatenate([y, target])
    lo = np.concatenate([np.full(N_BASELINE, -np.inf), np.zeros(c)])
    return lsq_linear(x, y, bounds=(lo, np.full(len(lo), np.inf)), method="bvls").x


def _optimize(xs, y, starts, rows=(), sigma=None):
    n, c = xs.shape
    lo = np.concatenate([np.zeros(c), np.full(c, K_MIN)])
    hi = np.concatenate([np.full(c, DECAY_MAX), np.full(c, K_MAX)])

    def resid(theta):
        x = _columns(xs, theta, n)
        coef = _solve(x, y, c, theta, rows)
        out = y - x @ coef
        if len(rows):
            mat, target = _lift_rows(theta, c, rows)
            out = np.concatenate([out, target - mat @ coef])
        if sigma:
            pen = np.concatenate([
                (theta[:c] - PRIOR_DECAY[0]) / PRIOR_DECAY[1], np.log(theta[c:]) / PRIOR_K_SD
            ])
            out = np.concatenate([out, sigma * pen])
        return out

    best = None
    for start in starts:
        res = least_squares(resid, np.clip(start, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                            x_scale="jac", xtol=1e-9, ftol=1e-9)
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def _build_fit(channels, frame, xs, scales, y, theta, extra_warnings, rows=(), tests=()) -> Fit:
    n, c = xs.shape
    x = _columns(xs, theta, n)
    coef = _solve(x, y, c, theta, rows)
    fitted = x @ coef
    dof = max(n - (N_BASELINE + 3 * c), 1)
    sigma = float(np.sqrt(np.sum((y - fitted) ** 2) / dof))
    curves, warnings = {}, list(extra_warnings)
    for i, name in enumerate(channels):
        decay, k = float(theta[i]), float(theta[c + i])
        curves[name] = Curve(name, float(coef[N_BASELINE + i]), k * scales[name], decay)
        if decay > DECAY_MAX - 0.02 or k > K_MAX - 0.5 or k < K_MIN * 1.2:
            warnings.append(f"the curve for {name} hit a parameter bound; treat it with caution")
    return Fit(
        curves, sigma, warnings, frame, theta, scales, coef[:N_BASELINE], fitted, tuple(tests)
    )


def _test_rows(channels, scales, sigma, tests):
    rows = []
    for t in tests:
        if t.channel not in channels:
            raise ValueError(f"unknown channel {t.channel!r}")
        if not t.se > 0:
            raise ValueError("lift test se must be positive")
        i = channels.index(t.channel)
        rows.append((i, t.spend_before / scales[t.channel], t.spend_after / scales[t.channel],
                     t.incremental_outcome, sigma / t.se))
    return rows


def fit_curves(data: pd.DataFrame, n_starts: int = 4, seed: int = 0, lift_tests=None) -> Fit:
    """Fit one saturating, carry-over curve per channel plus a baseline.

    ``lift_tests`` (see ``calibrate.LiftTest``) add one weighted equation each, weighted by
    the weekly data's residual standard deviation over the test's standard error.
    """
    channels, frame = check_data(data)
    scales = {c: float(frame[f"spend_{c}"].mean()) for c in channels}
    xs = np.column_stack([frame[f"spend_{c}"].to_numpy() / scales[c] for c in channels])
    y = frame["outcome"].to_numpy(dtype=float)
    c = len(channels)

    rng = np.random.default_rng(seed)
    starts = [np.concatenate([np.full(c, 0.3), np.ones(c)])]
    for _ in range(max(n_starts - 1, 0)):
        starts.append(np.concatenate([rng.uniform(0.05, 0.7, c), np.exp(rng.uniform(-1.5, 1.5, c))]))
    theta = _optimize(xs, y, starts)
    first = _build_fit(channels, frame, xs, scales, y, theta, [])
    # Second pass with a weak prior, scaled by the noise the first pass found. Without it the
    # weight and half-saturation of a channel trade off almost freely and often run to a bound.
    theta = _optimize(xs, y, [theta, *starts], sigma=first.sigma)
    fit = _build_fit(channels, frame, xs, scales, y, theta, identifiability(frame))
    if not lift_tests:
        return fit
    rows = _test_rows(channels, scales, fit.sigma, lift_tests)
    theta = _optimize(xs, y, [theta, *starts], rows, sigma=fit.sigma)
    return _build_fit(channels, frame, xs, scales, y, theta, fit.warnings, rows, lift_tests)


def refit_outcome(fit: Fit, outcome: np.ndarray) -> Fit:
    """Refit to a new outcome series on the same spend, starting from ``fit``'s parameters."""
    channels = fit.channels
    frame = fit.data.copy()
    frame["outcome"] = outcome
    xs = np.column_stack([frame[f"spend_{c}"].to_numpy() / fit.scales[c] for c in channels])
    y = np.asarray(outcome, dtype=float)
    rows = _test_rows(channels, fit.scales, fit.sigma, fit.lift_tests)
    theta = _optimize(xs, y, [fit.theta], rows, sigma=fit.sigma)
    return replace(
        _build_fit(channels, frame, xs, fit.scales, y, theta, [], rows, fit.lift_tests),
        warnings=list(fit.warnings),
    )
