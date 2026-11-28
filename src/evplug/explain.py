"""SHAP explanations for XGBoost plus summary figures.

Usage: python -m evplug.explain <outputs_dir> <figures_dir>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import precision_recall_curve

from evplug.config import DAYS_SINCE_CHARGE_CLIP, KM_CLIP

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(OUT / "run_config.json"))
FEATS = cfg["features"]

panel = pd.read_parquet(OUT / "panel.parquet").merge(pd.read_parquet(OUT / "split.parquet"), on=["vehicle_id", "date"])
panel["km_today"] = panel.km_today.clip(upper=KM_CLIP)
panel["days_since_charge"] = panel.days_since_charge.clip(upper=DAYS_SINCE_CHARGE_CLIP)
test = panel[panel.split == "test"]

LABELS = {
    "night_rate_28": "Plug-in rate, last 28 nights",
    "night_rate_7": "Plug-in rate, last 7 nights",
    "y_prev": "Plugged in last night",
    "days_since_charge": "Days since last charge",
    "last_soc": "Last known battery %",
    "km_today": "km driven today (before 6pm)",
    "hours_since_last_trip": "Hours since last trip ended",
    "last_trip_end_hour": "Hour last trip ended",
    "day_sessions": "Daytime charging sessions today",
    "day_kwh": "Daytime kWh charged today",
    "trips_today": "Trips today",
    "drove_today": "Drove today",
    "km_7": "km driven, last 7 days",
    "kwh_7": "kWh charged, last 7 days",
    "active_7": "Days driven, last 7",
    "temp_today": "Temperature today (°C)",
    "dow": "Day of week",
    "weekend": "Weekend",
    "month": "Month",
    "rural": "Rural location",
    "bev": "Battery EV (vs plug-in hybrid)",
    "personal": "Personal (vs fleet)",
    "vtype": "Vehicle type",
}

# ---- SHAP on XGBoost ---------------------------------------------------------
model = xgb.XGBClassifier()
model.load_model(OUT / "xgb.json")
sample = test.sample(5000, random_state=7)
Xs = sample[FEATS].astype(float)
sv = shap.TreeExplainer(model).shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
imp.rename(index=LABELS).to_csv(OUT / "shap_importance.csv", header=["mean_abs_shap"])

plt.figure()
shap.summary_plot(sv, Xs.rename(columns=LABELS), max_display=12, show=False, plot_size=(8, 5.5))
plt.title("What drives the XGBoost plug-in prediction (SHAP, 5,000 test vehicle-nights)", fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "shap_summary.png", dpi=160)
plt.close()

# ---- model comparison + PR curves -------------------------------------------
m = pd.read_csv(OUT / "metrics.csv")
ci = json.load(open(OUT / "bootstrap.json"))["pr_auc_ci"]
key = {
    "Habit rule (28-day rate)": "habit",
    "Logistic regression": "logit",
    "Random forest": "rf",
    "XGBoost": "xgb",
    "XGBoost + GRU blend": "blend",
}
m["key"] = [key.get(n, "gru") for n in m.model]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
lo = [m.pr_auc[i] - ci[k][0] for i, k in enumerate(m.key)]
hi = [ci[k][1] - m.pr_auc[i] for i, k in enumerate(m.key)]
ax[0].barh(m.model, m.pr_auc, xerr=[lo, hi], color=["#9aa5b1"] * 4 + ["#2f6fdb", "#1b9e77"][: len(m) - 4], capsize=3)
ax[0].set_xlabel("PR-AUC on 100 held-out vehicles (95% CI)")
ax[0].set_xlim(0.4, 0.9)
ax[0].invert_yaxis()
for i, v in enumerate(m.pr_auc):
    ax[0].text(v + 0.005, i - 0.25, f"{v:.3f}", fontsize=8)
tp = pd.read_parquet(OUT / "test_predictions.parquet")
for k, lab in [
    ("habit", "Habit rule"),
    ("logit", "Logistic regression"),
    ("xgb", "XGBoost"),
    ("gru", "GRU"),
    ("blend", "XGBoost + GRU"),
]:
    pr, rc, _ = precision_recall_curve(tp.y, tp[f"p_{k}"])
    ax[1].plot(rc, pr, label=lab, lw=1.4)
ax[1].axhline(tp.y.mean(), ls=":", c="grey", lw=1)
ax[1].text(0.02, tp.y.mean() + 0.01, "base rate", fontsize=8, color="grey")
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].legend(fontsize=8)
ax[1].set_title("Precision-recall, test vehicles", fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "model_comparison.png", dpi=160)
plt.close()

# ---- plug-in behavior by hour and ownership (descriptive) -------------------
cal = pd.read_parquet(OUT / "calendar.parquet")
fig, ax = plt.subplots(figsize=(6, 3.6))
g = panel.groupby(["personal", "dow"]).y.mean().unstack(0)
g.columns = ["Fleet", "Personal"]
g.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
g.plot(ax=ax, marker="o")
ax.set_ylabel("Share of nights with a plug-in")
ax.set_title("Overnight plug-in rate by day of week", fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "plugin_by_dow.png", dpi=160)
plt.close()

gi = pd.read_csv(OUT / "gru_permutation_importance.csv", index_col=0).head(10)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(gi.index, gi.pr_auc_drop, color="#1b9e77")
ax.invert_yaxis()
ax.set_xlabel("Drop in PR-AUC when shuffled")
ax.set_title("GRU: which inputs matter (permutation test)", fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "gru_importance.png", dpi=160)
plt.close()
print(imp.rename(index=LABELS).round(4).head(12).to_string())
