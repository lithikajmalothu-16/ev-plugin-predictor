import pandas as pd
import pytest
import xgboost as xgb

from evplug.build_panel import build
from evplug.config import FEATURES
from evplug.predict import load_model, score


def test_predict_roundtrip(tables, tmp_path):
    panel, _ = build(*tables, verbose=False)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=2)
    model.fit(panel[FEATURES].astype(float), panel.y)
    path = tmp_path / "m.json"
    model.save_model(path)

    p = score(load_model(path), panel)
    assert p.between(0, 1).all()
    # the nightly plugger should score above the daytime-only fleet vehicle
    assert p[panel.vehicle_id == 1].mean() > p[panel.vehicle_id == 2].mean()


def test_predict_rejects_missing_columns(tables, tmp_path):
    panel, _ = build(*tables, verbose=False)
    model = xgb.XGBClassifier(n_estimators=5).fit(panel[FEATURES].astype(float), panel.y)
    model.save_model(tmp_path / "m.json")
    with pytest.raises(ValueError, match="last_soc"):
        score(load_model(tmp_path / "m.json"), pd.DataFrame(panel.drop(columns=["last_soc"])))


def test_example_file_has_all_features():
    ex = pd.read_csv("examples/vehicle_days.csv")
    assert set(FEATURES) <= set(ex.columns)
