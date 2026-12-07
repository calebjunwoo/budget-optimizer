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
    frame = data.reset_index(drop=True)
    if len(frame) < MIN_WEEKS:
        raise ValueError(f"need at least {MIN_WEEKS} weeks of data, got {len(frame)}")
    if frame[cols].isna().any().any():
        raise ValueError("data has NaN values in spend or outcome")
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


def _solve(x: np.ndarray, y: np.ndarray, c: int) -> np.ndarray:
    lo = np.concatenate([np.full(N_BASELINE, -np.inf), np.zeros(c)])
    return lsq_linear(x, y, bounds=(lo, np.full(len(lo), np.inf)), method="bvls").x


def _optimize(xs, y, starts):
    n, c = xs.shape
    lo = np.concatenate([np.zeros(c), np.full(c, K_MIN)])
    hi = np.concatenate([np.full(c, DECAY_MAX), np.full(c, K_MAX)])

    def resid(theta):
        x = _columns(xs, theta, n)
        return y - x @ _solve(x, y, c)

    best = None
    for start in starts:
        res = least_squares(resid, np.clip(start, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                            x_scale="jac", xtol=1e-9, ftol=1e-9)
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def _build_fit(channels, frame, xs, scales, y, theta, extra_warnings) -> Fit:
    n, c = xs.shape
    x = _columns(xs, theta, n)
    coef = _solve(x, y, c)
    fitted = x @ coef
    dof = max(n - (N_BASELINE + 3 * c), 1)
    sigma = float(np.sqrt(np.sum((y - fitted) ** 2) / dof))
    curves, warnings = {}, list(extra_warnings)
    for i, name in enumerate(channels):
        decay, k = float(theta[i]), float(theta[c + i])
        curves[name] = Curve(name, float(coef[N_BASELINE + i]), k * scales[name], decay)
        if decay > DECAY_MAX - 0.02 or k > K_MAX - 0.5 or k < K_MIN * 1.2:
            warnings.append(f"the curve for {name} hit a parameter bound; treat it with caution")
    return Fit(curves, sigma, warnings, frame, theta, scales, coef[:N_BASELINE], fitted)


def fit_curves(data: pd.DataFrame, n_starts: int = 4, seed: int = 0) -> Fit:
    """Fit one saturating, carry-over curve per channel plus a baseline."""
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
    return _build_fit(channels, frame, xs, scales, y, theta, identifiability(frame))


def refit_outcome(fit: Fit, outcome: np.ndarray) -> Fit:
    """Refit to a new outcome series on the same spend, starting from ``fit``'s parameters."""
    channels = fit.channels
    frame = fit.data.copy()
    frame["outcome"] = outcome
    xs = np.column_stack([frame[f"spend_{c}"].to_numpy() / fit.scales[c] for c in channels])
    theta = _optimize(xs, np.asarray(outcome, dtype=float), [fit.theta])
    return replace(
        _build_fit(channels, frame, xs, fit.scales, np.asarray(outcome, dtype=float), theta, []),
        warnings=list(fit.warnings),
    )
