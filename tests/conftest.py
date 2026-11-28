"""Small synthetic EV WATTS-shaped tables with known behavior, so tests run without the real data."""

import numpy as np
import pandas as pd
import pytest

N_DAYS = 45
START = pd.Timestamp("2022-03-01")


def make_tables(n_days: int = N_DAYS):
    """Two vehicles:
    - 1 (personal BEV): drives 08:00-08:30 and 17:00-17:30 daily, plugs in at 20:00 every night.
    - 2 (fleet PHEV):  drives 09:00-10:00 daily, charges only at 12:00 (daytime), never at night.
    """
    veh = pd.DataFrame(
        {
            "id": [1, 2],
            "vehicle_type": ["PASSENGER CAR", "MULTIPURPOSE PASSENGER VEHICLE (MPV)"],
            "electrification_level": ["BEV (Battery Electric Vehicle)", "PHEV (Plug-in Hybrid Electric Vehicle)"],
            "ownership": ["Personal", "Fleet"],
            "state": ["Colorado", "Texas"],
        }
    )
    trips, sessions = [], []
    tid = sid = 1
    for d in range(n_days):
        day = START + pd.Timedelta(days=d)
        for vid, legs in [(1, [(8, 0, 8, 30, 12.0), (17, 0, 17, 30, 15.0)]), (2, [(9, 0, 10, 0, 40.0)])]:
            for h0, m0, h1, m1, km in legs:
                trips.append(
                    {
                        "id": tid,
                        "vehicle_id": vid,
                        "km": km,
                        "start_datetime": str(day + pd.Timedelta(hours=h0, minutes=m0)),
                        "stop_datetime": str(day + pd.Timedelta(hours=h1, minutes=m1)),
                        "duration_hours": 0.5,
                        "start_celsius": 15.0,
                        "stop_celsius": 15.0,
                        "start_rucc_id": 1.0,
                        "stop_rucc_id": 1.0,
                        "flag_id": 0.0,
                    }
                )
                tid += 1
        sessions.append(
            {
                "id": sid,
                "vehicle_id": 1,
                "start_datetime": str(day + pd.Timedelta(hours=20)),
                "stop_datetime": "",
                "duration": 3.0,
                "energy_kwh": 10.0,
                "soc_start": 60.0,
                "soc_stop": 90.0,
                "rucc_id": 1.0,
                "flag_id": 0,
            }
        )
        sid += 1
        sessions.append(
            {
                "id": sid,
                "vehicle_id": 2,
                "start_datetime": str(day + pd.Timedelta(hours=12)),
                "stop_datetime": "",
                "duration": 2.0,
                "energy_kwh": 8.0,
                "soc_start": np.nan,
                "soc_stop": np.nan,
                "rucc_id": 1.0,
                "flag_id": 0,
            }
        )
        sid += 1
    return veh, pd.DataFrame(sessions), pd.DataFrame(trips)


@pytest.fixture
def tables():
    veh, ses, trp = make_tables()
    return veh.rename(columns={"id": "vehicle_id"}), ses, trp
