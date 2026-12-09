"""Command line interface: simulate, fit, allocate."""

from __future__ import annotations

import argparse
import json
import math
import sys

import pandas as pd

from .allocate import recommend_split
from .calibrate import LiftTest, from_geo_lift, lift_conflicts
from .model import fit_curves
from .simulate import simulate_weeks
from .uncertainty import bootstrap_fits


def _pairs(items: list[str] | None, flag: str) -> dict[str, float]:
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise ValueError(f"{flag} needs channel=value, got {item!r}")
        try:
            out[name] = float(value)
        except ValueError:
            raise ValueError(f"{flag} value for {name} is not a number: {value!r}") from None
    return out


def _read_tests(path: str) -> list[LiftTest]:
    with open(path) as fh:
        raw = json.load(fh)
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError("lift tests must be a JSON array of objects")
    tests = []
    for item in raw:
        if "geo_result" in item:
            values = dict(item)
            result = values.pop("geo_result")
            if not isinstance(result, dict):
                raise ValueError("geo_result must be an analysis result object")
            for name in ("lift", "ci_low", "ci_high"):
                if name not in result:
                    raise ValueError(f"geo_result needs {name}")
            for name in ("lift", "ci_low", "ci_high", "alpha", "df"):
                if name in result:
                    if name in values:
                        raise ValueError(f"{name} must be supplied only inside geo_result")
                    values[name] = result[name]
            tests.append(from_geo_lift(**values))
            continue
        if "incremental_outcome" in item:
            tests.append(LiftTest(**item))
        else:
            tests.append(from_geo_lift(**item))
    return tests


def _cmd_simulate(args) -> None:
    data, truth = simulate_weeks(n_weeks=args.weeks, spend_corr=args.spend_corr, seed=args.seed)
    data.to_csv(args.out, index=False)
    print(f"wrote {len(data)} simulated weeks to {args.out} (simulated data, not real accounts)")
    if args.truth_out:
        info = {"channels": {n: vars(c) for n, c in truth.channels.items()}}
        with open(args.truth_out, "w") as fh:
            json.dump(info, fh, indent=2)
        print(f"wrote the true curves to {args.truth_out}")


def _cmd_fit(args) -> None:
    fit = fit_curves(pd.read_csv(args.csv))
    print(f"weeks: {len(fit.data)}   residual sd: {fit.sigma:.1f}")
    for name, c in fit.curves.items():
        print(f"{name}: weight {c.weight:.0f}, half-saturation {c.half_sat:.0f} per week, "
              f"carry-over {c.decay:.2f}")
    for w in fit.warnings:
        print(f"warning: {w}")


def _cmd_allocate(args) -> None:
    if args.n_boot < 2:
        raise ValueError("--n-boot must be at least 2 to report a gain range")
    if not math.isfinite(args.budget) or args.budget <= 0:
        raise ValueError("budget must be positive and finite")
    data = pd.read_csv(args.csv)
    tests = _read_tests(args.lift_tests) if args.lift_tests else []
    plain = fit_curves(data)
    warnings = []
    if tests:
        warnings += lift_conflicts(plain, bootstrap_fits(plain, n_boot=args.n_boot), tests)
        fit = fit_curves(data, lift_tests=tests)
    else:
        fit = plain
    fits = bootstrap_fits(fit, n_boot=args.n_boot)
    rec = recommend_split(fit, fits, args.budget, _pairs(args.min, "--min"),
                          _pairs(args.max, "--max"))
    print("current (mean mix scaled to the budget)")
    for n, v in rec.current.items():
        print(f"  {n}: {v:.1f} per week")
    print()
    print("recommended")
    for n, v in rec.split.items():
        print(f"  {n}: {v:.1f} per week")
    print()
    print(f"predicted gain: {rec.gain:.1f} per week "
          f"(5th to 95th percentile {rec.gain_low:.1f} to {rec.gain_high:.1f})")
    for w in dict.fromkeys(rec.warnings + warnings):
        print(f"warning: {w}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="budget-optimizer")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="write simulated weekly data with known curves")
    s.add_argument("--out", required=True)
    s.add_argument("--truth-out")
    s.add_argument("--weeks", type=int, default=156)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--spend-corr", type=float, default=0.2)
    f = sub.add_parser("fit", help="fit response curves to weekly data")
    f.add_argument("--csv", required=True)
    a = sub.add_parser("allocate", help="recommend a weekly budget split")
    a.add_argument("--csv", required=True)
    a.add_argument("--budget", type=float, required=True)
    a.add_argument("--min", action="append", metavar="CHANNEL=VALUE")
    a.add_argument("--max", action="append", metavar="CHANNEL=VALUE")
    a.add_argument("--lift-tests", metavar="FILE.json")
    a.add_argument("--n-boot", type=int, default=30)
    args = p.parse_args(argv)
    try:
        {"simulate": _cmd_simulate, "fit": _cmd_fit, "allocate": _cmd_allocate}[args.cmd](args)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        message = " ".join(str(exc).split()) or exc.__class__.__name__
        print(f"error: {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
