"""The model must only see what an operator would know at 18:00 on day d."""

import pandas as pd

from evplug.build_panel import build
from evplug.config import FEATURES

DAY = "2022-03-25"


def _row(panel, vid=1, day=DAY):
    return panel[(panel.vehicle_id == vid) & (panel.date == day)].iloc[0]


def test_trip_ending_after_cutoff_is_ignored(tables):
    veh, ses, trp = tables
    late = trp.iloc[[0]].copy()
    late["id"] = 99_999
    late["start_datetime"] = f"{DAY} 17:40:00"  # starts before 18:00...
    late["stop_datetime"] = f"{DAY} 18:40:00"  # ...but ends after
    late["km"] = 500.0
    base, _ = build(veh, ses, trp, verbose=False)
    with_late, _ = build(veh, ses, pd.concat([trp, late]), verbose=False)
    a, b = _row(base), _row(with_late)
    assert a.km_today == b.km_today
    assert a.last_trip_end_hour == b.last_trip_end_hour
    assert b.hours_since_last_trip >= 0


def test_features_unchanged_by_future_events(tables):
    """Changing anything after 18:00 on day d must leave day d's features identical."""
    veh, ses, trp = tables
    cutoff = pd.Timestamp(f"{DAY} 18:00")
    ses2, trp2 = ses.copy(), trp.copy()
    after_s = pd.to_datetime(ses2.start_datetime) >= cutoff
    after_t = pd.to_datetime(trp2.start_datetime) >= cutoff
    ses2.loc[after_s, "energy_kwh"] *= 7
    ses2.loc[after_s, "soc_stop"] = 5.0
    trp2.loc[after_t, "km"] *= 9
    a = _row(build(veh, ses, trp, verbose=False)[0])
    b = _row(build(veh, ses2, trp2, verbose=False)[0])
    for f in FEATURES:
        assert pd.isna(a[f]) and pd.isna(b[f]) or a[f] == b[f], f"{f} changed: {a[f]} -> {b[f]}"


def test_tonights_session_does_not_feed_last_soc(tables):
    veh, ses, trp = tables
    # tonight's 20:00 session ends at 90%; make it 11% and check day d's feature is untouched
    ses2 = ses.copy()
    tonight = (ses2.vehicle_id == 1) & (ses2.start_datetime == f"{DAY} 20:00:00")
    assert tonight.sum() == 1
    ses2.loc[tonight, "soc_stop"] = 11.0
    assert (
        _row(build(veh, ses2, trp, verbose=False)[0]).last_soc == _row(build(veh, ses, trp, verbose=False)[0]).last_soc
    )


def test_observation_filter_ignores_the_label(tables):
    """Removing all night sessions must not change which days are in the panel."""
    veh, ses, trp = tables
    no_nights = ses[pd.to_datetime(ses.start_datetime).dt.hour.between(6, 17)]
    keep_vehicle_1 = ses[ses.vehicle_id == 1].iloc[[0, -1]]  # keep the calendar span
    a, _ = build(veh, ses, trp, verbose=False)
    b, _ = build(veh, pd.concat([no_nights, keep_vehicle_1]), trp, verbose=False)
    days_a = set(a[a.vehicle_id == 1].date)
    days_b = set(b[b.vehicle_id == 1].date)
    assert days_a == days_b
