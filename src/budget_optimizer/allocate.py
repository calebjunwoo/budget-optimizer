"""Recommend a budget split from fitted curves, with a range on the gain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .model import Fit


@dataclass(frozen=True)
class Recommendation:
    split: dict[str, float]
    current: dict[str, float]
    gain: float
    gain_low: float
    gain_high: float
    warnings: list[str]


def _total(fit: Fit, split: dict[str, float]) -> float:
    return sum(fit.curves[n].steady_response(x) for n, x in split.items())


def recommend_split(
    fit: Fit,
    fits: list[Fit],
    budget: float,
    minimums: dict[str, float] | None = None,
    maximums: dict[str, float] | None = None,
) -> Recommendation:
    """Best weekly split of ``budget``, judged on average over the bootstrap ``fits``.

    Averaging over the refits keeps the recommendation from leaning hard on one channel just
    because the point fit happens to like it; where the refits disagree, the split stays
    closer to the current mix. With ``fits`` empty the point fit alone is used.

    ``current`` is each channel's mean weekly spend scaled to ``budget``. The gain is the
    predicted weekly outcome of ``split`` minus that of ``current``; its range is the 5th
    to 95th percentile of the same difference over the bootstrap ``fits``.
    """
    names = fit.channels
    for limit in (minimums or {}, maximums or {}):
        for n in limit:
            if n not in names:
                raise ValueError(f"unknown channel {n!r} in minimums or maximums")
    lo = np.array([(minimums or {}).get(n, 0.0) for n in names], dtype=float)
    hi = np.array([(maximums or {}).get(n, budget) for n in names], dtype=float)
    if budget <= 0 or lo.sum() > budget + 1e-9 or hi.sum() < budget - 1e-9 or (lo > hi).any():
        raise ValueError("infeasible limits: minimums, maximums and budget cannot all hold")

    pool = fits or [fit]
    x0 = np.clip(np.full(len(names), budget / len(names)), lo, hi)
    x0 = x0 + (budget - x0.sum()) * (hi - x0) / max((hi - x0).sum(), 1e-12) if x0.sum() < budget else x0
    res = minimize(
        lambda x: -np.mean([_total(f, dict(zip(names, x, strict=True))) for f in pool]),
        x0,
        method="SLSQP",
        bounds=list(zip(lo, hi, strict=True)),
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    split = dict(zip(names, np.clip(res.x, lo, hi).tolist(), strict=True))

    means = np.array([fit.data[f"spend_{n}"].mean() for n in names])
    current = dict(zip(names, (means / means.sum() * budget).tolist(), strict=True))

    gain = _total(fit, split) - _total(fit, current)
    diffs = [_total(f, split) - _total(f, current) for f in fits] or [gain]
    gain_low, gain_high = np.quantile(diffs, [0.05, 0.95])

    warnings = list(fit.warnings)
    if not res.success:
        warnings.append(f"optimizer did not fully converge: {res.message}")
    return Recommendation(
        split=split,
        current=current,
        gain=float(gain),
        gain_low=float(gain_low),
        gain_high=float(gain_high),
        warnings=warnings,
    )
