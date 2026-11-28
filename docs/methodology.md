# Methodology and design decisions

## Why predict at 18:00?

Managed-charging programs decide in the evening how much flexible load they can shift
overnight. Predicting at 18:00 for the 18:00–06:00 window matches that decision point,
and fixes a hard line for what the model may know.

## Preventing leakage

Each of these was a real issue found while building the panel, and each has a test in
`tests/test_leakage.py`.

1. **Trips that end after 18:00.** The first version counted any trip that *started* before
   18:00. A trip from 17:40 to 18:40 then leaked post-cutoff information (13% of rows had a
   negative "hours since last trip"). Now only trips that have *ended* by 18:00 count.
   Fixing this lowered PR-AUC by about 0.03 across all models.
2. **Selecting rows on the label.** An early filter kept days where the vehicle "drove or
   charged". That kept idle nights only when the car plugged in, inflating accuracy. Rows are
   now kept when the logger recorded driving within ±2 days, which never looks at the label.
3. **Tonight's own session.** The "last known battery %" feature uses only sessions that
   started before 18:00, so tonight's session cannot feed its own prediction.
4. **History features** are all shifted by one day before rolling windows are applied.

## Data cleaning

- Sessions flagged as duplicates (flag 16) or shorter than 2.5 minutes (flag 64) are dropped.
- About 11% of sessions have a date but no time. The night before and the night of each such
  session are removed, since it is unknowable whether it was a night plug-in.
- Flag 512 (trip overlaps a session) affects ~50% of sessions, almost entirely from timestamps
  rounded to 10 minutes; those sessions are kept.
- A vehicle's calendar runs from its first to last charging session; days need 14 prior
  calendar days of history to be modeled.

## Evaluation

- **Split by vehicle** (70% train / 15% validation / 15% test), so test cars are never seen in
  training. Thresholds and early stopping use validation vehicles only.
- **PR-AUC is the headline metric** because only ~11% of nights end in a plug-in; ROC-AUC looks
  flattering on imbalanced data.
- **Confidence intervals** resample test *vehicles* (500 times), not rows, because nights from
  the same car are correlated.
- **Time split** (`evplug.temporal`): train on 2019–2022, test on 2023 nights from unseen
  vehicles.
- **Calibration and fleet totals** (`evplug.analysis`): operators sum probabilities into an
  expected number of plug-ins, so the probabilities themselves have to be right, not just the
  ranking.

## Models

| Model | Why it's here |
|---|---|
| Habit rule | Floor: "tonight looks like the last 28 nights" |
| Logistic regression | Interpretable baseline; close to the logit models INL uses in its published work |
| Random forest, XGBoost | Strong tabular baselines with hand-built history features |
| GRU | Tests whether a sequence model can learn habits from raw daily history instead |
| XGBoost + GRU blend | Average of the two; checks whether they make different errors |

## Known limitations

- No managed-charging enrollment flag in the public data, so participant vs non-participant
  effects can't be measured here.
- Locations are anonymized, so home and away charging can't be separated.
- 86% of vehicle-nights are fleet vehicles, and personal vehicles are harder to predict.
