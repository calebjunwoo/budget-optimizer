"""Weekly marketing data from a world whose response curves are known."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class ChannelTruth:
    weight: float
    half_sat: float
    decay: float
    shape: float = 1.0
    mean_spend: float = 100.0

    def __post_init__(self):
        for name in ("weight", "half_sat", "decay", "shape", "mean_spend"):
            value = getattr(self, name)
            try:
                finite = np.isfinite(value)
            except TypeError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must be finite")
            if name == "decay":
                if not 0 <= value < 1:
                    raise ValueError("decay must be at least 0 and less than 1")
            elif name == "weight":
                if value < 0:
                    raise ValueError("weight must be nonnegative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")


def default_channels() -> dict[str, ChannelTruth]:
    return {
        "search": ChannelTruth(weight=600.0, half_sat=120.0, decay=0.2, mean_spend=100.0),
        "social": ChannelTruth(weight=450.0, half_sat=80.0, decay=0.4, mean_spend=80.0),
        "video": ChannelTruth(weight=350.0, half_sat=200.0, decay=0.6, mean_spend=150.0),
    }


def hill(a: np.ndarray | float, half_sat: float, shape: float) -> np.ndarray | float:
    a = np.maximum(a, 0.0)
    return a**shape / (a**shape + half_sat**shape)


@dataclass(frozen=True)
class Truth:
    channels: dict[str, ChannelTruth]

    def steady(self, name: str, spend: float) -> float:
        """Weekly response of one channel held at ``spend`` every week."""
        c = self.channels[name]
        return float(c.weight * hill(spend / (1.0 - c.decay), c.half_sat, c.shape))

    def response(self, split: dict[str, float]) -> float:
        return float(sum(self.steady(n, split.get(n, 0.0)) for n in self.channels))

    def best_split(
        self,
        budget: float,
        minimums: dict[str, float] | None = None,
        maximums: dict[str, float] | None = None,
    ) -> dict[str, float]:
        names = list(self.channels)
        lo = [(minimums or {}).get(n, 0.0) for n in names]
        hi = [(maximums or {}).get(n, budget) for n in names]
        x0 = np.clip(np.full(len(names), budget / len(names)), lo, hi)
        res = minimize(
            lambda x: -self.response(dict(zip(names, x, strict=True))),
            x0,
            method="SLSQP",
            bounds=list(zip(lo, hi, strict=True)),
            constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        return dict(zip(names, res.x.tolist(), strict=True))


def simulate_weeks(
    n_weeks: int = 156,
    channels: dict[str, ChannelTruth] | None = None,
    spend_corr: float = 0.2,
    spend_cv: float = 0.35,
    noise_sd: float = 40.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, Truth]:
    """Return ``(data, truth)``. ``data`` has ``week``, ``spend_<name>`` and ``outcome``."""
    if not isinstance(n_weeks, (int, np.integer)) or isinstance(n_weeks, bool) or n_weeks < 1:
        raise ValueError("n_weeks must be a positive integer")
    for name, value in (("spend_corr", spend_corr), ("spend_cv", spend_cv),
                        ("noise_sd", noise_sd)):
        try:
            finite = np.isfinite(value)
        except TypeError:
            finite = False
        if not finite or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if spend_corr > 1:
        raise ValueError("spend_corr must be between 0 and 1")
    channels = default_channels() if channels is None else channels
    if not channels:
        raise ValueError("channels must contain at least one response curve")
    if not all(isinstance(n, str) and n.strip() and isinstance(c, ChannelTruth)
               for n, c in channels.items()):
        raise ValueError("channels must map nonempty names to ChannelTruth curves")
    rng = np.random.default_rng(seed)
    names = list(channels)
    sigma = np.sqrt(np.log(1.0 + spend_cv**2))

    common = rng.normal(size=n_weeks)
    own = rng.normal(size=(n_weeks, len(names)))
    z = np.sqrt(spend_corr) * common[:, None] + np.sqrt(1.0 - spend_corr) * own
    spend = np.column_stack(
        [channels[n].mean_spend * np.exp(sigma * z[:, i] - 0.5 * sigma**2)
         for i, n in enumerate(names)]
    )

    t = np.arange(n_weeks)
    baseline = 1000.0 + 0.5 * t + 80.0 * np.sin(2 * np.pi * t / 52.0) + 60.0 * np.cos(
        2 * np.pi * t / 52.0
    )
    media = np.zeros(n_weeks)
    for i, n in enumerate(names):
        c = channels[n]
        adstock = np.zeros(n_weeks)
        carry = 0.0
        for w in range(n_weeks):
            carry = spend[w, i] + c.decay * carry
            adstock[w] = carry
        media += c.weight * hill(adstock, c.half_sat, c.shape)

    outcome = baseline + media + rng.normal(0.0, noise_sd, n_weeks)
    data = pd.DataFrame({"week": pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")
                         .strftime("%Y-%m-%d")})
    for i, n in enumerate(names):
        data[f"spend_{n}"] = spend[:, i]
    data["outcome"] = outcome
    return data, Truth(channels)
