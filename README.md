# Will this EV plug in tonight?

[![tests](https://github.com/lithikajmalothu-16/ev-plugin-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/lithikajmalothu-16/ev-plugin-predictor/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Predicting overnight EV plug-in behavior from real-world telematics, comparing interpretable
models with a deep sequence model on the U.S. DOE **EV WATTS** public dataset.

**The question:** at 6 pm on a given day, will this vehicle plug in between 6 pm and 6 am?
Managed-charging programs need this forecast to know how much flexible load they will have
overnight. Every input is something an operator would actually know by 6 pm, and tests
enforce that.

**Contents:** [Results](#results) · [Is it trustworthy?](#is-it-trustworthy) ·
[What drives it](#what-drives-the-prediction) · [Data](#data) · [Method](#method) ·
[Quickstart](#quickstart) · [Project layout](#project-layout) · [Limitations](#limitations)

## Results

Scores on **100 vehicles never seen in training**:

| Model | PR-AUC | ROC-AUC | F1 | Accuracy | ROC-AUC personal | ROC-AUC fleet |
|---|---|---|---|---|---|---|
| Habit rule (28-day rate) | 0.599 | 0.922 | 0.612 | 0.903 | 0.843 | 0.933 |
| Logistic regression | 0.675 | 0.932 | 0.663 | 0.926 | 0.853 | 0.943 |
| Random forest | 0.754 | 0.952 | 0.695 | 0.930 | 0.869 | 0.962 |
| XGBoost | 0.760 | 0.953 | 0.705 | 0.937 | 0.872 | 0.964 |
| GRU (28-day sequence) | 0.761 | 0.952 | 0.707 | 0.937 | 0.871 | 0.963 |
| **XGBoost + GRU blend** | **0.768** | 0.954 | 0.709 | 0.937 | 0.875 | 0.965 |

Only 10.7% of vehicle-nights end in a plug-in, so PR-AUC is the headline metric: a model
guessing at random scores about 0.11. Decision thresholds were tuned on separate
validation vehicles.

- **Context beats habit.** A rule that only uses each vehicle's 28-night plug-in rate reaches
  PR-AUC 0.599. Adding the day's driving, battery level and timing lifts XGBoost to
  0.760.
- **Non-linear models clearly beat logistic regression** (PR-AUC 0.675 vs
  0.760; difference 95% CI [-0.112, -0.057]).
- **The GRU matches XGBoost but does not beat it** (0.761 vs 0.760;
  difference 95% CI [-0.006, +0.009]: no clear difference). It learns from raw
  daily sequences what XGBoost needs hand-built habit features for.
- **Blending the two is best** (PR-AUC 0.768; gain over XGBoost [+0.005, +0.014]:
  better). The two models make partly different errors.

Confidence intervals come from 500 bootstrap resamples of test **vehicles** (not rows), so they
reflect how results would vary across a different set of cars.

![Model comparison](figures/model_comparison.png)

## Is it trustworthy?

**Calibrated.** When the models say 30%, about 30% of those cars plug in. Expected calibration
error is under one percentage point (XGBoost 0.5, GRU 0.4, XGBoost + GRU 0.6 points).

![Calibration](figures/calibration.png)

**Useful at fleet level.** Adding up the probabilities across the ~49 held-out cars
observed on a typical night predicts how many will plug in. Mean absolute error is
1.16 cars on an average of 5.1 (WAPE 22.7%),
with almost no bias (-0.15 cars per night) over 941 nights.

![Fleet forecast](figures/fleet_forecast.png)

**Holds up a year later.** XGBoost trained only on 2019–2022 and tested on 2023 nights from unseen
vehicles keeps ROC-AUC 0.958 (vs 0.948 in-period) and stays
calibrated: mean prediction 0.090 vs actual rate 0.090.
PR-AUC dips from 0.769 to 0.741, mostly because 2023's plug-in rate
is lower.

**Where it struggles.** Results for the blended model, by segment:

| Segment | Group | Test vehicles | Plug-in rate | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Ownership | Fleet | 82 | 9.7% | 0.799 | 0.965 |
| Ownership | Personal | 18 | 14.3% | 0.628 | 0.875 |
| Powertrain | BEV | 72 | 12.4% | 0.790 | 0.957 |
| Powertrain | PHEV | 28 | 3.6% | 0.436 | 0.901 |
| Vehicle type | Bus | 8 | 53.4% | 0.862 | 0.862 |
| Vehicle type | MPV / SUV | 19 | 10.6% | 0.687 | 0.945 |
| Vehicle type | Passenger car | 73 | 6.5% | 0.697 | 0.946 |
| Day | Weekday | 100 | 11.3% | 0.777 | 0.955 |
| Day | Weekend | 99 | 8.2% | 0.738 | 0.952 |

Plug-in hybrids rarely plug in at night, which makes them the hardest case. Personal cars
plug in more often than fleet vehicles but on a less regular schedule, so they are harder to predict.

## What drives the prediction

SHAP values for XGBoost: the strongest drivers are plug-in rate, last 28 nights; km driven today (before 6pm); plug-in rate, last 7 nights; hours since last trip ended.

- A strong recent plug-in habit and a long driving day push the prediction up.
- A fuller battery and a longer gap since the last trip ended push it down. Cars that parked
  hours ago without plugging in usually stay unplugged.

![SHAP summary](figures/shap_summary.png)

The GRU agrees: shuffling its record of past plug-in nights costs the most accuracy.

![GRU importance](figures/gru_importance.png)

![Plug-in rate by day](figures/plugin_by_dow.png)

## Data

[EV WATTS public database](https://livewire.energy.gov/ds/evwatts/evwatts.public) (DOE Livewire),
2019–2023: vehicle trips and vehicle charging sessions. The data is free with a Livewire account
and is not included in this repo.

- 340,387 vehicle-nights from 662 vehicles (fleet and personal; BEV and PHEV)
- Split **by vehicle**: 240,382 train / 51,931 validation / 48,074 test rows

## Method

1. **Panel** (`evplug.build_panel`): one row per vehicle per day.
   - The label is any charging session starting 18:00–06:00.
   - Features use only trips that had *ended* by 18:00, plus history from earlier days.
     Every feature is defined in [docs/features.md](docs/features.md).
2. **Leakage guards.** Three leaks were found and fixed while building this; each now has a test.
   See [docs/methodology.md](docs/methodology.md).
3. **Models** (`evplug.train`):
   - Habit rule, logistic regression, random forest, XGBoost (early stopping on validation).
   - A 2-layer GRU over each vehicle's last 28 days, joined with same-day and vehicle features.
4. **Explanation** (`evplug.explain`): SHAP for XGBoost; permutation importance for the GRU.
5. **Analysis** (`evplug.analysis`, `evplug.temporal`): calibration, segments, fleet totals, time split.

## Quickstart

```bash
pip install -r requirements-dev.txt
pytest                                   # runs on synthetic data, no download needed

./run.sh /path/to/evwatts.public         # full pipeline, ~15 min on a laptop CPU
# or: make all RAW=/path/to/evwatts.public
```

Score new vehicle-days with the trained model:

```bash
PYTHONPATH=src python -m evplug.predict outputs/xgb.json examples/vehicle_days.csv
```

## Project layout

```
src/evplug/
  config.py        cutoff hour, quality flags, feature lists
  validate.py      checks the raw EV WATTS files
  build_panel.py   raw CSVs -> one row per vehicle-day
  models.py        vehicle-level split, GRU definition
  train.py         all models, bootstrap CIs, GRU attribution
  explain.py       SHAP and result figures
  analysis.py      calibration, segments, fleet-level forecast
  temporal.py      train-earlier / test-later check
  predict.py       score new vehicle-days
  make_readme.py   writes this README from outputs/
tests/             leakage, labels, split, validation, predict
docs/              feature reference and methodology
outputs/           metrics and result tables (large files are git-ignored)
```

## Limitations

- The public data has no managed-charging enrollment flag, so this predicts plug-in behavior.
  It does not measure the effect of managed-charging programs. With enrollment data, the same
  pipeline could compare participants with non-participants.
- Locations are anonymized, so the model cannot tell home charging from charging elsewhere.
- The data is mostly fleet vehicles (86% of vehicle-nights).
- About 11% of sessions have a date but no time; those nights are excluded.

## Author

Lithika Jadav Malothu — [GitHub](https://github.com/lithikajmalothu-16)
