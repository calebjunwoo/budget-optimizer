# Changelog

## Unreleased

- Reject nonfinite budgets, negative limits, infeasible solver results and invalid
  simulation, bootstrap or lift-test settings.
- Sort dated weekly data and reject duplicate dates or missing weeks.
- Preserve confidence level and t degrees of freedom when importing a nested
  `geo_result`; reject asymmetric intervals and calibrated-model conflict checks.
- Require at least two bootstrap refits in the allocation CLI and reject empty
  validation runs. Scan complete Git history in CI with a pinned gitleaks binary.

## 0.1.0 (2026-12-08)

- Weekly simulator with known saturating, carry-over response curves.
- Curve fitting with identifiability warnings.
- Block bootstrap ranges and a budget split recommendation with a gain range.
- Calibration from geo experiment results, with a conflict warning.
- Command line interface and `scripts/validate.py`.
