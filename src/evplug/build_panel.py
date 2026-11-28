"""Build a vehicle-day panel from the EV WATTS public data.

Question: at 18:00 on day d, will this vehicle plug in between 18:00 and 06:00
the next morning ("tonight")? Every feature uses only information available by
18:00 on day d, so the model could run in a real managed-charging program.

Usage: python -m evplug.build_panel <raw_dir> <out_dir>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evplug.config import (
    CUTOFF_H,
    DROP_SESSION_FLAGS,
    DROP_TRIP_FLAGS,
    MIN_HISTORY_DAYS,
    OBSERVED_WINDOW_DAYS,
    WINDOW_END_H,
)
from evplug.validate import validate_inputs

RAW_FILES = {
    "vehicles": "evwatts.public.vehicles.csv",
    "sessions": "evwatts.public.vehiclesessions.csv",
    "trips": "evwatts.public.vehicletrips.csv",
}


def load_raw(raw_dir: Path):
    """Read the three EV WATTS tables used by this project."""
    veh = pd.read_csv(raw_dir / RAW_FILES["vehicles"]).rename(columns={"id": "vehicle_id"})
    ses = pd.read_csv(raw_dir / RAW_FILES["sessions"])
    trp = pd.read_csv(raw_dir / RAW_FILES["trips"])
    return veh, ses, trp


def assign_night(start: pd.Series) -> pd.Series:
    """Map a session start time to the night it belongs to.

    18:00 on day d through 05:59 on day d+1 is night d. Daytime starts
    (06:00-17:59) belong to no night and return NaT.
    """
    hour = start.dt.hour
    day = start.dt.normalize()
    night = np.where(hour >= CUTOFF_H, day, np.where(hour < WINDOW_END_H, day - pd.Timedelta(days=1), pd.NaT))
    return pd.to_datetime(night)


def clean_sessions(ses: pd.DataFrame, verbose: bool = True):
    """Drop flagged sessions; split off sessions that have a date but no time."""
    ses = ses.copy()
    ses["flag_id"] = ses["flag_id"].fillna(0).astype(int)
    n0 = len(ses)
    ses = ses[(ses.flag_id & DROP_SESSION_FLAGS) == 0].copy()
    has_time = ses.start_datetime.astype(str).str.len() > 10
    date_only = ses[~has_time].copy()  # timing unknown -> those nights get masked
    ses = ses[has_time].copy()
    ses["start"] = pd.to_datetime(ses.start_datetime)
    if verbose:
        print(f"sessions: {n0} raw, {len(ses)} timed+clean, {len(date_only)} date-only")
    return ses, date_only


def clean_trips(trp: pd.DataFrame, vehicles) -> pd.DataFrame:
    trp = trp.copy()
    trp["flag_id"] = trp["flag_id"].fillna(0).astype(int)
    trp = trp[(trp.flag_id & DROP_TRIP_FLAGS) == 0].copy()
    trp["start"] = pd.to_datetime(trp.start_datetime, format="mixed")
    trp["stop"] = pd.to_datetime(trp.stop_datetime, format="mixed")
    return trp[trp.vehicle_id.isin(vehicles)]


def build(veh: pd.DataFrame, ses: pd.DataFrame, trp: pd.DataFrame, verbose: bool = True):
    """Return (panel, calendar).

    panel: modeling rows (observed, unambiguous, with enough history).
    calendar: every vehicle-day in each vehicle's span, used for GRU sequences.
    """
    ses, date_only = clean_sessions(ses, verbose)
    trp = clean_trips(trp, ses.vehicle_id.unique())

    # ---- calendar per vehicle: span of its charging records -----------------
    span = ses.groupby("vehicle_id").start.agg(["min", "max"])
    cal = pd.concat(
        [
            pd.DataFrame({"vehicle_id": v, "date": pd.date_range(r["min"].normalize(), r["max"].normalize(), freq="D")})
            for v, r in span.iterrows()
        ],
        ignore_index=True,
    )

    ses["night_date"] = assign_night(ses.start)
    ses["date"] = ses.start.dt.normalize()
    ses["is_day"] = ses.start.dt.hour.between(WINDOW_END_H, CUTOFF_H - 1)

    night = (
        ses.dropna(subset=["night_date"])
        .groupby(["vehicle_id", "night_date"])
        .size()
        .rename("n_night")
        .reset_index()
        .rename(columns={"night_date": "date"})
    )
    # daytime (06:00-18:00) charging on day d: known at 18:00
    day_s = (
        ses[ses.is_day]
        .groupby(["vehicle_id", "date"])
        .agg(day_sessions=("id", "size"), day_kwh=("energy_kwh", "sum"))
        .reset_index()
    )
    # all-session daily energy (for history features)
    all_s = ses.groupby(["vehicle_id", "date"]).agg(kwh_all=("energy_kwh", "sum")).reset_index()
    # battery % at the end of each session, for the "last known SOC" feature
    soc = ses.dropna(subset=["soc_stop"])[["vehicle_id", "start", "soc_stop"]].sort_values("start")

    # ---- trips: only those that had ENDED by 18:00 are known at prediction time
    trp["date"] = trp.start.dt.normalize()
    pre = trp[(trp.stop <= trp.date + pd.Timedelta(hours=CUTOFF_H)) & (trp.stop >= trp.start)]
    day_t = (
        pre.groupby(["vehicle_id", "date"])
        .agg(
            km_today=("km", "sum"),
            trips_today=("id", "size"),
            last_trip_end=("stop", "max"),
            temp_today=("start_celsius", "mean"),
            rucc_last=("stop_rucc_id", "last"),
        )
        .reset_index()
    )
    full_t = trp.groupby(["vehicle_id", "date"]).agg(km_full=("km", "sum")).reset_index()

    df = (
        cal.merge(night, on=["vehicle_id", "date"], how="left")
        .merge(day_s, on=["vehicle_id", "date"], how="left")
        .merge(all_s, on=["vehicle_id", "date"], how="left")
        .merge(day_t, on=["vehicle_id", "date"], how="left")
        .merge(full_t, on=["vehicle_id", "date"], how="left")
    )
    for c in ["n_night", "day_sessions", "day_kwh", "kwh_all", "km_today", "trips_today", "km_full"]:
        df[c] = df[c].fillna(0)
    df["y"] = (df.n_night > 0).astype(int)

    # mask nights touched by a date-only session (we can't tell if it was night or day)
    d_only = pd.to_datetime(date_only.start_datetime)
    mask = set(zip(date_only.vehicle_id, d_only, strict=True)) | set(
        zip(date_only.vehicle_id, d_only - pd.Timedelta(days=1), strict=True)
    )
    df["ambiguous"] = [(v, d) in mask for v, d in zip(df.vehicle_id, df.date, strict=True)]

    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)
    g = df.groupby("vehicle_id")

    # ---- causal history features (shifted so they only use days < d) ------
    def roll(col, w, fn="sum"):
        return g[col].transform(lambda x: getattr(x.shift(1).rolling(w, min_periods=1), fn)())

    df["y_prev"] = g.y.shift(1)  # plugged in last night
    df["night_rate_28"] = roll("y", 28, "mean")  # habit strength
    df["night_rate_7"] = roll("y", 7, "mean")
    df["km_7"] = roll("km_full", 7)
    df["kwh_7"] = roll("kwh_all", 7)
    df["active_7"] = g.km_full.transform(lambda x: (x.shift(1) > 0).rolling(7, min_periods=1).sum())
    any_charge = (df.kwh_all > 0) | (df.day_sessions > 0) | (df.y > 0)
    last_charge = df.date.where(any_charge.groupby(df.vehicle_id).shift(1, fill_value=False))
    df["days_since_charge"] = (df.date - last_charge.groupby(df.vehicle_id).ffill()).dt.days
    df.loc[g.cumcount() == 0, "days_since_charge"] = np.nan
    has_history = g.cumcount() >= MIN_HISTORY_DAYS

    # last SOC known before 18:00 on day d
    cut = df[["vehicle_id", "date"]].copy()
    cut["t"] = cut.date + pd.Timedelta(hours=CUTOFF_H)
    m = pd.merge_asof(
        cut.sort_values("t"), soc.rename(columns={"start": "t"}), on="t", by="vehicle_id", direction="backward"
    )
    df = df.merge(
        m[["vehicle_id", "date", "soc_stop"]].rename(columns={"soc_stop": "last_soc"}),
        on=["vehicle_id", "date"],
        how="left",
    )

    df["hours_since_last_trip"] = (df.date + pd.Timedelta(hours=CUTOFF_H) - df.last_trip_end).dt.total_seconds() / 3600
    df["last_trip_end_hour"] = df.last_trip_end.dt.hour + df.last_trip_end.dt.minute / 60
    df["dow"] = df.date.dt.dayofweek
    df["weekend"] = (df.dow >= 5).astype(int)
    df["month"] = df.date.dt.month
    df["drove_today"] = (df.trips_today > 0).astype(int)

    df = df.merge(veh, on="vehicle_id", how="left")
    df["bev"] = df.electrification_level.str.startswith("BEV").astype(int)
    df["personal"] = (df.ownership == "Personal").astype(int)
    df["vtype"] = df.vehicle_type.map({"PASSENGER CAR": 0, "MULTIPURPOSE PASSENGER VEHICLE (MPV)": 1, "BUS": 2})
    df["rural"] = (df.rucc_last.fillna(1) > 3).astype(int)  # RUCC 1-3 metro, 4-9 non-metro

    # ---- observation filter --------------------------------------------------
    # A day counts if the logger recorded driving within +/-2 days. This uses
    # trips only, so it never depends on whether the car plugged in that night
    # (selecting on the label would leak it into the data).
    drove = (df.km_full > 0).astype(int)
    df["observed"] = (
        drove.groupby(df.vehicle_id).transform(
            lambda x: x.rolling(OBSERVED_WINDOW_DAYS, center=True, min_periods=1).max()
        )
        > 0
    )
    df["has_history"] = has_history.values

    keep = df.observed & ~df.ambiguous & df.has_history
    panel = df[keep].drop(columns=["last_trip_end"]).copy()
    panel["date"] = panel.date.dt.strftime("%Y-%m-%d")
    full = df.drop(columns=["last_trip_end"]).copy()
    full["date"] = full.date.dt.strftime("%Y-%m-%d")
    return panel, full


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw_dir", type=Path, help="folder with the evwatts.public.*.csv files")
    ap.add_argument("out_dir", type=Path, help="where panel.parquet and calendar.parquet are written")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    veh, ses, trp = load_raw(args.raw_dir)
    validate_inputs(veh, ses, trp)
    panel, full = build(veh, ses, trp)
    panel.to_parquet(args.out_dir / "panel.parquet", index=False)
    full.to_parquet(args.out_dir / "calendar.parquet", index=False)
    print(f"panel rows: {len(panel)}  vehicles: {panel.vehicle_id.nunique()}  plug-in rate: {panel.y.mean():.3f}")
    print(panel.groupby("personal").y.agg(["mean", "size"]))


if __name__ == "__main__":
    main()
