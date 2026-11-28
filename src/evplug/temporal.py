"""Robustness check: train on earlier years, test on a later year AND unseen vehicles.

The main results hold out vehicles but mix years. Here XGBoost is trained only on
nights before CUTOFF_DATE from training vehicles, and scored on nights from
CUTOFF_DATE onward from test vehicles, so it has seen neither the cars nor the period.

Usage: python -m evplug.temporal <outputs_dir> [--cutoff 2023-01-01]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from evplug.config import DAYS_SINCE_CHARGE_CLIP, FEATURES, KM_CLIP, SEED


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--cutoff", default="2023-01-01")
    args = ap.parse_args(argv)

    panel = pd.read_parquet(args.out_dir / "panel.parquet").merge(
        pd.read_parquet(args.out_dir / "split.parquet"), on=["vehicle_id", "date"]
    )
    panel["km_today"] = panel.km_today.clip(upper=KM_CLIP)
    panel["days_since_charge"] = panel.days_since_charge.clip(upper=DAYS_SINCE_CHARGE_CLIP)
    before = panel.date < args.cutoff

    sets = {
        "train": panel[(panel.split == "train") & before],
        "val": panel[(panel.split == "val") & before],
        "test_later": panel[(panel.split == "test") & ~before],
        "test_same_period": panel[(panel.split == "test") & before],
    }
    model = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric="aucpr",
        early_stopping_rounds=100,
        n_jobs=2,
        random_state=SEED,
    )
    model.fit(
        sets["train"][FEATURES].astype(float),
        sets["train"].y,
        eval_set=[(sets["val"][FEATURES].astype(float), sets["val"].y)],
        verbose=False,
    )

    result = {"cutoff": args.cutoff}
    for name in ["test_same_period", "test_later"]:
        d = sets[name]
        p = model.predict_proba(d[FEATURES].astype(float))[:, 1]
        result[name] = {
            "vehicle_nights": len(d),
            "vehicles": int(d.vehicle_id.nunique()),
            "plug_in_rate": float(d.y.mean()),
            "pr_auc": float(average_precision_score(d.y, p)),
            "roc_auc": float(roc_auc_score(d.y, p)),
            "mean_pred": float(np.mean(p)),
        }
    result["train_vehicle_nights"] = len(sets["train"])
    json.dump(result, open(args.out_dir / "temporal.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
