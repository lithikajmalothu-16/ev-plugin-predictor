import pandas as pd

from evplug.build_panel import assign_night, build
from evplug.config import MIN_HISTORY_DAYS


def test_assign_night_boundaries():
    t = pd.Series(
        pd.to_datetime(
            [
                "2022-03-05 18:00",  # start of night 03-05
                "2022-03-05 23:59",
                "2022-03-06 05:59",  # still night 03-05
                "2022-03-06 06:00",  # daytime -> no night
                "2022-03-06 17:59",  # daytime -> no night
            ]
        )
    )
    out = assign_night(t)
    assert list(out[:3]) == [pd.Timestamp("2022-03-05")] * 3
    assert out[3:].isna().all()


def test_labels_match_known_behavior(tables):
    panel, _ = build(*tables, verbose=False)
    by_vehicle = panel.groupby("vehicle_id").y.mean()
    assert by_vehicle[1] == 1.0  # plugs in every night
    assert by_vehicle[2] == 0.0  # only charges at noon


def test_daytime_charging_is_a_feature_not_a_label(tables):
    panel, _ = build(*tables, verbose=False)
    v2 = panel[panel.vehicle_id == 2]
    assert (v2.day_sessions == 1).all()
    assert (v2.y == 0).all()


def test_panel_requires_history(tables):
    panel, cal = build(*tables, verbose=False)
    first_day = pd.to_datetime(cal.groupby("vehicle_id").date.min())
    for vid, d in first_day.items():
        earliest = pd.to_datetime(panel[panel.vehicle_id == vid].date).min()
        assert (earliest - d).days >= MIN_HISTORY_DAYS


def test_date_only_sessions_mask_their_nights(tables):
    veh, ses, trp = tables
    extra = ses.iloc[[0]].copy()
    extra["id"] = 10_000
    extra["start_datetime"] = "2022-03-30"  # date with no time
    panel, _ = build(veh, pd.concat([ses, extra]), trp, verbose=False)
    v1_dates = set(panel[panel.vehicle_id == 1].date)
    assert "2022-03-30" not in v1_dates and "2022-03-29" not in v1_dates


def test_flagged_duplicates_are_dropped(tables):
    veh, ses, trp = tables
    dup = ses[ses.vehicle_id == 2].iloc[[20]].copy()
    dup["start_datetime"] = str(pd.Timestamp(dup.start_datetime.iloc[0]) + pd.Timedelta(hours=9))  # 21:00
    dup["flag_id"] = 16
    panel, _ = build(veh, pd.concat([ses, dup]), trp, verbose=False)
    assert panel[panel.vehicle_id == 2].y.sum() == 0
