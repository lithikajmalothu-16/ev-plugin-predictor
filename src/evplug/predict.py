"""Score vehicle-days with the trained XGBoost model.

Input: a CSV with one row per vehicle-day and the feature columns listed in
evplug.config.FEATURES (missing values are fine; XGBoost handles them).
Output: the same rows plus p_plug_in, the probability of plugging in between
18:00 tonight and 06:00 tomorrow, and the expected number of plug-ins.

Usage: python -m evplug.predict outputs/xgb.json examples/vehicle_days.csv [-o scored.csv]
"""

import argparse
from pathlib import Path

import pandas as pd
import xgboost as xgb

from evplug.config import DAYS_SINCE_CHARGE_CLIP, FEATURES, KM_CLIP


def load_model(path: Path) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing feature columns: {missing}")
    X = df[FEATURES].astype(float).copy()
    X["km_today"] = X.km_today.clip(upper=KM_CLIP)
    X["days_since_charge"] = X.days_since_charge.clip(upper=DAYS_SINCE_CHARGE_CLIP)
    return X


def score(model: xgb.XGBClassifier, df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict_proba(prepare(df))[:, 1], index=df.index, name="p_plug_in")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path, help="trained model, e.g. outputs/xgb.json")
    ap.add_argument("input_csv", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="write scored rows here (default: print)")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.input_csv)
    df["p_plug_in"] = score(load_model(args.model), df).round(4)
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"scored {len(df)} rows -> {args.output}")
    else:
        print(df.to_string(index=False))
    print(f"expected plug-ins tonight: {df.p_plug_in.sum():.1f} of {len(df)} vehicles")


if __name__ == "__main__":
    main()
