# Changelog

## 0.2.0 (2026-11-28)

### Added
- Test suite on synthetic data: night assignment, labels, masking, vehicle split, input
  validation, the predict CLI, and leakage checks that every feature is known by 18:00.
- GitHub Actions CI running ruff and pytest.
- `evplug.analysis`: calibration (expected calibration error under 1 point), per-segment
  accuracy, and a fleet-level nightly forecast (WAPE 22.7%).
- `evplug.temporal`: train on 2019–2022, test on 2023 with unseen vehicles (ROC-AUC 0.958).
- `evplug.predict` CLI and `examples/vehicle_days.csv`.
- Input validation for the raw EV WATTS files.
- `docs/features.md` and `docs/methodology.md`; Makefile; `pyproject.toml`; MIT license.

### Changed
- Code moved into the installable `evplug` package; settings centralized in `config.py`.
- Training gained command-line options, including a `--fast` smoke mode.
- Results are unchanged: the panel and split were verified identical after refactoring.

## 0.1.0 (2026-11-28)

- First release: vehicle-day panel from EV WATTS, habit rule, logistic regression, random
  forest, XGBoost and GRU models, vehicle-level bootstrap CIs, SHAP explanations.
