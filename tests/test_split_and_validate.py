import numpy as np
import pandas as pd
import pytest
import torch

from evplug.models import PlugGRU, split_by_vehicle
from evplug.validate import SchemaError, validate_inputs


def test_split_has_no_vehicle_overlap():
    rng = np.random.default_rng(0)
    vehicles = rng.integers(0, 200, size=5_000)
    split = split_by_vehicle(vehicles)
    sets = {k: set(vehicles[split == k]) for k in ["train", "val", "test"]}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert set(split) == {"train", "val", "test"}


def test_split_is_reproducible():
    v = np.repeat(np.arange(50), 10)
    assert (split_by_vehicle(v) == split_by_vehicle(v)).all()


def test_gru_output_shape():
    model = PlugGRU(f_seq=8, f_head=5)
    out = model(torch.zeros(4, 28, 8), torch.zeros(4, 5))
    assert out.shape == (4,)


def test_validate_accepts_fixture(tables):
    validate_inputs(*tables)


def test_validate_reports_missing_columns(tables):
    veh, ses, trp = tables
    with pytest.raises(SchemaError, match="soc_stop"):
        validate_inputs(veh, ses.drop(columns=["soc_stop"]), trp)


def test_validate_rejects_negative_km(tables):
    veh, ses, trp = tables
    trp = trp.copy()
    trp.loc[0, "km"] = -5
    with pytest.raises(SchemaError, match="negative"):
        validate_inputs(veh, ses, trp)


def test_validate_rejects_empty(tables):
    veh, ses, trp = tables
    with pytest.raises(SchemaError, match="empty"):
        validate_inputs(veh, ses.iloc[0:0], trp)
