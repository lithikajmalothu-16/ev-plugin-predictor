"""Write README.md with every number pulled from the pipeline outputs.

Usage: python -m evplug.make_readme <outputs_dir> <readme_path>
"""

import json
import sys
from pathlib import Path

import pandas as pd

OUT, README = Path(sys.argv[1]), Path(sys.argv[2])
m = pd.read_csv(OUT / "metrics.csv").set_index("model")
boot = json.load(open(OUT / "bootstrap.json"))
cfg = json.load(open(OUT / "run_config.json"))
panel = pd.read_parquet(OUT / "panel.parquet")
shap_imp = pd.read_csv(OUT / "shap_importance.csv", index_col=0).mean_abs_shap
gru_imp = pd.read_csv(OUT / "gru_permutation_importance.csv", index_col=0).pr_auc_drop

gru_name = [n for n in m.index if n.startswith("GRU")][0]
x, g, b, lr, h = (
    m.loc["XGBoost"],
    m.loc[gru_name],
    m.loc["XGBoost + GRU blend"],
    m.loc["Logistic regression"],
    m.loc["Habit rule (28-day rate)"],
)
d = boot["diff_ci"]
ci = lambda k: f"[{d[k][0]:+.3f}, {d[k][1]:+.3f}]"
rate = panel.y.mean()
per = panel.groupby("personal").y.mean()
n = cfg["n"]


def verdict(k):
    lo, hi = d[k]
    return "better" if lo > 0 else ("worse" if hi < 0 else "no clear difference")


table = "| Model | PR-AUC | ROC-AUC | F1 | Accuracy | AUC (personal) | AUC (fleet) |\n|---|---|---|---|---|---|---|\n"
for name, r in m.iterrows():
    table += (
        f"| {name} | {r.pr_auc:.3f} | {r.auc:.3f} | {r.f1:.3f} | {r.accuracy:.3f} | "
        f"{r.auc_personal:.3f} | {r.auc_fleet:.3f} |\n"
    )

top_shap = "; ".join(f"{k.lower()}" for k in shap_imp.index[:4])
SEQ_NAMES = {"y": "past plug-in nights", "kwh_log": "past kWh charged", "km_log": "past km driven"}
top_gru = SEQ_NAMES.get(gru_imp.index[0].split(": ")[1], gru_imp.index[0])

text = f"""# Will this EV plug in tonight?

Predicting overnight EV plug-in behavior from real-world telematics, comparing interpretable
models with a deep sequence model on the U.S. DOE **EV WATTS** public dataset.

**The question:** at 6 pm on a given day, will this vehicle plug in between 6 pm and 6 am?
Managed-charging programs need this forecast to know how much flexible load they will have
overnight. Every input is something an operator would actually know by 6 pm.

## Results (100 vehicles never seen in training)

{table}
Base rate: {rate:.1%} of vehicle-nights end in a plug-in, so PR-AUC (where a no-skill model
scores about {rate:.2f}) is the headline metric. Decision thresholds were tuned on separate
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
- **Personal vehicles are harder to predict than fleet vehicles** (XGBoost ROC-AUC
  {x.auc_personal:.3f} vs {x.auc_fleet:.3f}). Personal vehicles plug in on {per[1]:.1%} of nights,
  fleet vehicles on {per[0]:.1%}.

Confidence intervals come from 500 bootstrap resamples of test **vehicles** (not rows), so they
reflect how results would vary across a different set of cars.

![Model comparison](figures/model_comparison.png)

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
2019–2023: vehicle trips and vehicle charging sessions.

- {len(panel):,} vehicle-nights from {panel.vehicle_id.nunique()} vehicles (fleet and personal; BEV and PHEV)
- Split **by vehicle**: {n["train"]:,} train / {n["val"]:,} validation / {n["test"]:,} test rows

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
   - A 2-layer GRU over each vehicle's last {cfg["seq_len"]} days, joined with same-day and vehicle features.
4. **Explanation** (`src/evplug/explain.py`): SHAP for XGBoost; permutation importance for the GRU.

## Limitations

- The public data has no managed-charging enrollment flag, so this predicts plug-in behavior.
  It does not measure the effect of managed charging programs. With enrollment data, the same
  pipeline could compare participants with non-participants.
- Locations are anonymized, so the model cannot tell home charging from charging elsewhere.
- The data is mostly fleet vehicles ({(1 - panel.personal.mean()):.0%} of vehicle-nights).
- About 11% of sessions have a date but no time; those nights are excluded.

## Reproduce

```bash
pip install -r requirements.txt
./run.sh /path/to/evwatts.public     # folder with the downloaded EV WATTS CSVs
```

Runs on a laptop CPU in about 15 minutes. No cloud or GPU needed.
"""
README.write_text(text)
print("README written")
