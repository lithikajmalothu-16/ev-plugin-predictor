"""Fail fast, with a readable message, if the EV WATTS files don't look as expected."""

import pandas as pd

REQUIRED = {
    "vehicles": ["vehicle_id", "vehicle_type", "electrification_level", "ownership"],
    "sessions": ["id", "vehicle_id", "start_datetime", "energy_kwh", "soc_stop", "flag_id"],
    "trips": ["id", "vehicle_id", "km", "start_datetime", "stop_datetime", "start_celsius", "stop_rucc_id", "flag_id"],
}


class SchemaError(ValueError):
    pass


def validate_inputs(veh: pd.DataFrame, ses: pd.DataFrame, trp: pd.DataFrame) -> None:
    """Check required columns, non-empty tables and basic value sanity."""
    for name, df in {"vehicles": veh, "sessions": ses, "trips": trp}.items():
        missing = [c for c in REQUIRED[name] if c not in df.columns]
        if missing:
            raise SchemaError(
                f"{name} table is missing columns {missing}. "
                f"Is this the EV WATTS public download? Found: {list(df.columns)}"
            )
        if df.empty:
            raise SchemaError(f"{name} table is empty")

    if (trp.km.dropna() < 0).any():
        raise SchemaError("trips table has negative distances")
    if (ses.energy_kwh.dropna() < 0).any():
        raise SchemaError("sessions table has negative energy")
    unknown = set(ses.vehicle_id) - set(veh.vehicle_id)
    if len(unknown) > 0.05 * ses.vehicle_id.nunique():
        raise SchemaError(f"{len(unknown)} vehicles in sessions are not in the vehicles table")
