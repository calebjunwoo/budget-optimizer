#!/usr/bin/env python3
"""Rerun simulated worlds with known curves and report how well the recommendation does.

Each scenario simulates ``--runs`` worlds, fits the model, recommends a split of the mean
total weekly budget and scores it against the true curves. Simulated data only.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import numpy as np

from budget_optimizer.allocate import recommend_split
from budget_optimizer.calibrate import LiftTest, lift_conflicts
from budget_optimizer.model import fit_curves
from budget_optimizer.simulate import default_channels, simulate_weeks
from budget_optimizer.uncertainty import bootstrap_fits

SCENARIOS = [
    "standard",
    "true curve shape 1.6 (model assumes 1)",
    "spend correlation 0.95",
    "almost constant spend",
    "half-saturation 4x typical spend (prior is off)",
    "standard, correct lift tests",
    "standard, one lift test twice too large",
]


def _world(scenario: str, seed: int):
    kwargs = {"n_weeks": 156, "seed": seed}
    if scenario.startswith("true curve shape"):
        kwargs["channels"] = {n: replace(c, shape=1.6) for n, c in default_channels().items()}
    elif scenario == "spend correlation 0.95":
        kwargs["spend_corr"] = 0.95
    elif scenario.startswith("half-saturation 4x"):
        kwargs["channels"] = {
            n: replace(c, half_sat=4.0 * c.mean_spend) for n, c in default_channels().items()
        }
    elif scenario == "almost constant spend":
        kwargs["spend_cv"] = 0.05
    return simulate_weeks(**kwargs)


def _lift_tests(truth, scenario: str, rng) -> list[LiftTest]:
    if "lift test" not in scenario:
        return []
    tests = []
    for name, ch in truth.channels.items():
        before, after = 0.5 * ch.mean_spend, 1.5 * ch.mean_spend
        gain = truth.steady(name, after) - truth.steady(name, before)
        se = 0.15 * gain
        measured = gain + rng.normal(0.0, se)
        if "twice too large" in scenario and name == "search":
            measured = 2.0 * gain + rng.normal(0.0, se)
        tests.append(LiftTest(name, before, after, measured, se))
        if "twice too large" in scenario:
            break
    return tests


def run_scenario(scenario: str, runs: int, seed: int, n_boot: int) -> dict[str, float]:
    param_err, captured, covered, warned = [], [], [], []
    for i in range(runs):
        run_seed = seed * 1000 + i
        rng = np.random.default_rng(run_seed)
        data, truth = _world(scenario, run_seed)
        tests = _lift_tests(truth, scenario, rng)
        plain = fit_curves(data)
        flags = []
        if tests:
            flags += lift_conflicts(plain, bootstrap_fits(plain, n_boot=n_boot, seed=run_seed), tests)
            fit = fit_curves(data, lift_tests=tests)
        else:
            fit = plain
        fits = bootstrap_fits(fit, n_boot=n_boot, seed=run_seed)
        names = list(truth.channels)
        means = {n: float(data[f"spend_{n}"].mean()) for n in names}
        budget = sum(means.values())
        rec = recommend_split(fit, fits, budget)

        errs = []
        for n in names:
            h = 0.01 * means[n]
            fitted = (fit.curves[n].steady_response(means[n] + h)
                      - fit.curves[n].steady_response(means[n] - h)) / (2 * h)
            actual = (truth.steady(n, means[n] + h) - truth.steady(n, means[n] - h)) / (2 * h)
            errs.append(abs(fitted - actual) / actual)
        param_err.append(float(np.mean(errs)))
        base = truth.response(rec.current)
        achievable = truth.response(truth.best_split(budget)) - base
        true_gain = truth.response(rec.split) - base
        captured.append(true_gain / achievable if achievable > 1e-9 else float("nan"))
        covered.append(rec.gain_low <= true_gain <= rec.gain_high)
        warned.append(bool(rec.warnings or flags))
    return {
        "param_err": float(np.median(param_err)),
        "captured": float(np.nanmedian(captured)),
        "covered": float(np.mean(covered)),
        "warned": float(np.mean(warned)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-boot", type=int, default=20)
    p.add_argument("--only", help="run only scenarios whose name contains this text")
    args = p.parse_args(argv)
    if args.runs < 1:
        p.error("--runs must be at least 1")
    if args.n_boot < 1:
        p.error("--n-boot must be at least 1")
    scenarios = [s for s in SCENARIOS if args.only is None or args.only in s]
    if not scenarios:
        p.error("--only did not match any scenario")
    print(f"{args.runs} simulated worlds per scenario, seed {args.seed}\n")
    print("| scenario | median error of the marginal return at mean spend | share of achievable gain "
          "captured (median) | true gain inside the 90% range | runs with a warning |")
    print("|---|---|---|---|---|")
    for scenario in scenarios:
        r = run_scenario(scenario, args.runs, args.seed, args.n_boot)
        print(f"| {scenario} | {r['param_err']:.1%} | {r['captured']:.0%} | "
              f"{r['covered']:.0%} | {r['warned']:.0%} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
