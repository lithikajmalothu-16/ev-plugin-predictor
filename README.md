# Will this EV plug in tonight?

Predicting overnight EV plug-in behavior from real-world telematics, comparing interpretable
models with a deep sequence model on the U.S. DOE **EV WATTS** public dataset.

**The question:** at 6 pm on a given day, will this vehicle plug in between 6 pm and 6 am?
Managed-charging programs need this forecast to know how much flexible load they will have
overnight. Every input is something an operator would actually know by 6 pm.

## Results (100 vehicles never seen in training)

| Model | PR-AUC | ROC-AUC | F1 | Accuracy | AUC (personal) | AUC (fleet) |
|---|---|---|---|---|---|---|
| Habit rule (28-day rate) | 0.599 | 0.922 | 0.612 | 0.903 | 0.843 | 0.933 |
| Logistic regression | 0.675 | 0.932 | 0.663 | 0.926 | 0.853 | 0.943 |
| Random forest | 0.754 | 0.952 | 0.695 | 0.930 | 0.869 | 0.962 |
| XGBoost | 0.760 | 0.953 | 0.705 | 0.937 | 0.872 | 0.964 |
| GRU (28-day sequence) | 0.761 | 0.952 | 0.707 | 0.937 | 0.871 | 0.963 |
| XGBoost + GRU blend | 0.768 | 0.954 | 0.709 | 0.937 | 0.875 | 0.965 |

Base rate: 10.7% of vehicle-nights end in a plug-in, so PR-AUC (where a no-skill model
scores about 0.11) is the headline metric. Decision thresholds were tuned on separate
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
- **Personal vehicles are harder to predict than fleet vehicles** (XGBoost ROC-AUC
  0.872 vs 0.964). Personal vehicles plug in on 15.3% of nights,
  fleet vehicles on 9.9%.

Confidence intervals come from 500 bootstrap resamples of test **vehicles** (not rows), so they
reflect how results would vary across a different set of cars.

![Model comparison](figures/model_comparison.png)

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
2019–2023: vehicle trips and vehicle charging sessions.

- 340,387 vehicle-nights from 662 vehicles (fleet and personal; BEV and PHEV)
- Split **by vehicle**: 240,382 train / 51,931 validation / 48,074 test rows

## Method

1. **Panel** (`src/evplug/build_panel.py`): one row per vehicle per day.
   - The label is any charging session starting 18:00–06:00.
   - Features use only trips that had *ended* by 18:00, plus history from earlier days: past
     plug-in rate, km driven, kWh charged, last known battery %, days since last charge.
2. **Leakage guards:**
   - Days are kept based on driving activity within ±2 days, never on whether the car plugged in.
   - Nights touched by sessions with no recorded time are dropped.
   - Duplicate sessions and sessions under 2.5 minutes are removed (EV WATTS flags 16 and 64).
3. **Models** (`src/evplug/train.py`):
   - Habit rule, logistic regression, random forest, XGBoost (early stopping on validation).
   - A 2-layer GRU over each vehicle's last 28 days, joined with same-day and vehicle features.
4. **Explanation** (`src/evplug/explain.py`): SHAP for XGBoost; permutation importance for the GRU.

## Limitations

- The public data has no managed-charging enrollment flag, so this predicts plug-in behavior.
  It does not measure the effect of managed charging programs. With enrollment data, the same
  pipeline could compare participants with non-participants.
- Locations are anonymized, so the model cannot tell home charging from charging elsewhere.
- The data is mostly fleet vehicles (86% of vehicle-nights).
- About 11% of sessions have a date but no time; those nights are excluded.

## Reproduce

```bash
pip install -r requirements.txt
./run.sh /path/to/evwatts.public     # folder with the downloaded EV WATTS CSVs
```

Runs on a laptop CPU in about 15 minutes. No cloud or GPU needed.
