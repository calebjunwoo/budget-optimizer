"""Bootstrap ranges for fitted curves."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import Fit, refit_outcome

# Refitting a model to its own fitted values understates parameter uncertainty. Residuals are
# scaled by this factor; it was set from range coverage on simulated worlds (seeds not used by
# scripts/validate.py).
INFLATE = 1.5


def bootstrap_fits(
    fit: Fit, n_boot: int = 30, block: int = 8, seed: int = 0, inflate: float = INFLATE
) -> list[Fit]:
    """Refit to the fitted values plus resampled blocks of residuals.

    The spend history stays as it was. Resampling residuals in blocks keeps the week to
    week correlation the noise may have, and each refit starts from the original answer.
    """
    for name, value in (("n_boot", n_boot), ("block", block)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(inflate) or inflate < 0:
        raise ValueError("inflate must be finite and nonnegative")
    y = fit.data["outcome"].to_numpy(dtype=float)
    resid = (y - fit.fitted) * inflate
    n = len(y)
    block = min(block, n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    fits = []
    for _ in range(n_boot):
        base = fit
        if fit.lift_tests:
            noisy = tuple(
                replace(t, incremental_outcome=t.incremental_outcome + rng.normal(0.0, t.se))
                for t in fit.lift_tests
            )
            base = replace(fit, lift_tests=noisy)
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        noise = np.concatenate([resid[s:s + block] for s in starts])[:n]
        fits.append(refit_outcome(base, fit.fitted + noise))
    return fits


def marginal_return_range(
    fits: list[Fit], channel: str, spend: float, level: float = 0.9
) -> tuple[float, float]:
    """Range of extra weekly outcome per extra unit of weekly spend at ``spend``."""
    if not fits:
        raise ValueError("no fits given")
    if not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if not np.isfinite(spend) or spend < 0:
        raise ValueError("spend must be finite and nonnegative")
    if any(channel not in f.curves for f in fits):
        raise ValueError(f"unknown channel {channel!r}")
    values = []
    for f in fits:
        c = f.curves[channel]
        a = max(spend, 0.0) / (1.0 - c.decay)
        values.append(c.weight * c.half_sat / (a + c.half_sat) ** 2 / (1.0 - c.decay))
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [tail, 1.0 - tail])
    return float(lo), float(hi)
