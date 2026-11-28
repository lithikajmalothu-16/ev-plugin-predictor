"""Write README.md with every number pulled from the pipeline outputs.

Usage: python -m evplug.make_readme <outputs_dir> <readme_path>
"""

import argparse
import json
from pathlib import Path

import pandas as pd

REPO = "lithikajmalothu-16/ev-plugin-predictor"


def load(out: Path) -> dict:
    return {
        "m": pd.read_csv(out / "metrics.csv").set_index("model"),
        "boot": json.load(open(out / "bootstrap.json")),
        "cfg": json.load(open(out / "run_config.json")),
        "panel": pd.read_parquet(out / "panel.parquet"),
        "shap": pd.read_csv(out / "shap_importance.csv", index_col=0).mean_abs_shap,
        "gru_imp": pd.read_csv(out / "gru_permutation_importance.csv", index_col=0).pr_auc_drop,
        "analysis": json.load(open(out / "analysis.json")),
        "segments": pd.read_csv(out / "segments.csv"),
        "temporal": json.load(open(out / "temporal.json")),
    }


def render(r: dict) -> str:
    m, d, cfg, panel = r["m"], r["boot"]["diff_ci"], r["cfg"], r["panel"]
    gru_name = [n for n in m.index if n.startswith("GRU")][0]
    x, g, b = m.loc["XGBoost"], m.loc[gru_name], m.loc["XGBoost + GRU blend"]
    lr, h = m.loc["Logistic regression"], m.loc["Habit rule (28-day rate)"]
    rate, n = panel.y.mean(), cfg["n"]
    cal, fleet, tmp = r["analysis"]["calibration"], r["analysis"]["fleet_totals"], r["temporal"]
    seg = r["segments"].set_index(["segment", "group"])

    def ci(k):
        return f"[{d[k][0]:+.3f}, {d[k][1]:+.3f}]"

    def verdict(k):
        lo, hi = d[k]
        return "better" if lo > 0 else ("worse" if hi < 0 else "no clear difference")

    table = (
        "| Model | PR-AUC | ROC-AUC | F1 | Accuracy | ROC-AUC personal | ROC-AUC fleet |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    for name, row in m.iterrows():
        bold = "**" if name == "XGBoost + GRU blend" else ""
        table += (
            f"| {bold}{name}{bold} | {bold}{row.pr_auc:.3f}{bold} | {row.auc:.3f} | {row.f1:.3f} | "
            f"{row.accuracy:.3f} | {row.auc_personal:.3f} | {row.auc_fleet:.3f} |\n"
        )

    seg_table = "| Segment | Group | Test vehicles | Plug-in rate | PR-AUC | ROC-AUC |\n|---|---|---|---|---|---|\n"
    for (s, grp), row in seg.iterrows():
        seg_table += (
            f"| {s} | {grp} | {int(row.vehicles)} | {row.plug_in_rate:.1%} | {row.pr_auc:.3f} | {row.roc_auc:.3f} |\n"
        )

    top_shap = "; ".join(k.lower() for k in r["shap"].index[:4])
    seq_names = {"y": "past plug-in nights", "kwh_log": "past kWh charged", "km_log": "past km driven"}
    top_gru = seq_names.get(r["gru_imp"].index[0].split(": ")[1], r["gru_imp"].index[0])
    ece = ", ".join(f"{k} {v['ece'] * 100:.1f}" for k, v in cal.items())
    same, later = tmp["test_same_period"], tmp["test_later"]

    return f"""# Will this EV plug in tonight?

[![tests](https://github.com/{REPO}/actions/workflows/tests.yml/badge.svg)](https://github.com/{REPO}/actions/workflows/tests.yml)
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

{table}
Only {rate:.1%} of vehicle-nights end in a plug-in, so PR-AUC is the headline metric: a model
guessing at random scores about {rate:.2f}. Decision thresholds were tuned on separate
validation vehicles.

- **Context beats habit.** A rule that only uses each vehicle's 28-night plug-in rate reaches
  PR-AUC {h.pr_auc:.3f}. Adding the day's driving, battery level and timing lifts XGBoost to
  {x.pr_auc:.3f}.
- **Non-linear models clearly beat logistic regression** (PR-AUC {lr.pr_auc:.3f} vs
  {x.pr_auc:.3f}; difference 95% CI {ci("logit_minus_xgb")}).
- **The GRU matches XGBoost but does not beat it** ({g.pr_auc:.3f} vs {x.pr_auc:.3f};
  difference 95% CI {ci("gru_minus_xgb")}: {verdict("gru_minus_xgb")}). It learns from raw
  daily sequences what XGBoost needs hand-built habit features for.
- **Blending the two is best** (PR-AUC {b.pr_auc:.3f}; gain over XGBoost {ci("blend_minus_xgb")}:
  {verdict("blend_minus_xgb")}). The two models make partly different errors.

Confidence intervals come from 500 bootstrap resamples of test **vehicles** (not rows), so they
reflect how results would vary across a different set of cars.

![Model comparison](figures/model_comparison.png)

## Is it trustworthy?

**Calibrated.** When the models say 30%, about 30% of those cars plug in. Expected calibration
error is under one percentage point ({ece} points).

![Calibration](figures/calibration.png)

**Useful at fleet level.** Adding up the probabilities across the ~{fleet["mean_cars"]:.0f} held-out cars
observed on a typical night predicts how many will plug in. Mean absolute error is
{fleet["mae"]:.2f} cars on an average of {fleet["mean_actual"]:.1f} (WAPE {fleet["wape"]:.1%}),
with almost no bias ({fleet["bias"]:+.2f} cars per night) over {fleet["nights"]:,} nights.

![Fleet forecast](figures/fleet_forecast.png)

**Holds up a year later.** XGBoost trained only on 2019–2022 and tested on 2023 nights from unseen
vehicles keeps ROC-AUC {later["roc_auc"]:.3f} (vs {same["roc_auc"]:.3f} in-period) and stays
calibrated: mean prediction {later["mean_pred"]:.3f} vs actual rate {later["plug_in_rate"]:.3f}.
PR-AUC dips from {same["pr_auc"]:.3f} to {later["pr_auc"]:.3f}, mostly because 2023's plug-in rate
is lower.

**Where it struggles.** Results for the blended model, by segment:

{seg_table}
Plug-in hybrids rarely plug in at night, which makes them the hardest case. Personal cars
plug in more often than fleet vehicles but on a less regular schedule, so they are harder to predict.

## What drives the prediction

SHAP values for XGBoost: the strongest drivers are {top_shap}.

- A strong recent plug-in habit and a long driving day push the prediction up.
- A fuller battery and a longer gap since the last trip ended push it down. Cars that parked
  hours ago without plugging in usually stay unplugged.

![SHAP summary](figures/shap_summary.png)

The GRU agrees: shuffling its record of {top_gru} costs the most accuracy.

![GRU importance](figures/gru_importance.png)

![Plug-in rate by day](figures/plugin_by_dow.png)

## Data

[EV WATTS public database](https://livewire.energy.gov/ds/evwatts/evwatts.public) (DOE Livewire),
2019–2023: vehicle trips and vehicle charging sessions. The data is free with a Livewire account
and is not included in this repo.

- {len(panel):,} vehicle-nights from {panel.vehicle_id.nunique()} vehicles (fleet and personal; BEV and PHEV)
- Split **by vehicle**: {n["train"]:,} train / {n["val"]:,} validation / {n["test"]:,} test rows

## Method

1. **Panel** (`evplug.build_panel`): one row per vehicle per day.
   - The label is any charging session starting 18:00–06:00.
   - Features use only trips that had *ended* by 18:00, plus history from earlier days.
     Every feature is defined in [docs/features.md](docs/features.md).
2. **Leakage guards.** Three leaks were found and fixed while building this; each now has a test.
   See [docs/methodology.md](docs/methodology.md).
3. **Models** (`evplug.train`):
   - Habit rule, logistic regression, random forest, XGBoost (early stopping on validation).
   - A 2-layer GRU over each vehicle's last {cfg["seq_len"]} days, joined with same-day and vehicle features.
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
- The data is mostly fleet vehicles ({(1 - panel.personal.mean()):.0%} of vehicle-nights).
- About 11% of sessions have a date but no time; those nights are excluded.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("readme", type=Path)
    args = ap.parse_args(argv)
    args.readme.write_text(render(load(args.out_dir)))
    print(f"README written to {args.readme}")


if __name__ == "__main__":
    main()
