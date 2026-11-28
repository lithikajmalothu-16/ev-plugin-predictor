# Feature reference

Every row is one vehicle on one day *d*. The model predicts at **18:00 on day d**
whether the vehicle starts a charging session between **18:00 on day d and 06:00 on day d+1**.

## Label

| Column | Meaning |
|---|---|
| `y` | 1 if any cleaned charging session starts 18:00 (day d) to 05:59 (day d+1), else 0 |

## Same-day features (known by 18:00)

| Feature | Meaning | Notes |
|---|---|---|
| `km_today` | km driven on trips that **ended** by 18:00 | Clipped at 800 km |
| `trips_today` | number of those trips | |
| `drove_today` | 1 if any such trip | |
| `hours_since_last_trip` | 18:00 minus the end time of the last such trip | Missing if no trips |
| `last_trip_end_hour` | clock hour the last trip ended (e.g. 17.5 = 17:30) | |
| `temp_today` | mean ambient °C at trip starts | Missing on about half of vehicle-days (no sensor, or no trips before 18:00) |
| `day_sessions` | charging sessions started 06:00–17:59 today | Daytime charging is a feature, never the label |
| `day_kwh` | kWh from those sessions | |
| `last_soc` | battery % at the end of the most recent session before 18:00 | SOC is reported for about half of sessions; missing on ~9% of vehicle-days |
| `rural` | 1 if the last trip ended in a non-metro county (RUCC 4–9) | |
| `dow`, `weekend`, `month` | calendar | |

## History features (days before d only)

| Feature | Meaning |
|---|---|
| `y_prev` | plugged in last night |
| `night_rate_7`, `night_rate_28` | share of the last 7 / 28 nights with a plug-in |
| `km_7`, `kwh_7` | km driven and kWh charged over the last 7 days |
| `active_7` | days with any driving in the last 7 |
| `days_since_charge` | days since the last charging session of any kind (clipped at 60) |

## Vehicle features

| Feature | Meaning |
|---|---|
| `bev` | 1 = battery EV, 0 = plug-in hybrid |
| `personal` | 1 = personally owned, 0 = fleet |
| `vtype` | 0 passenger car, 1 MPV/SUV, 2 bus |

## GRU sequence inputs (one vector per past day, last 28 days)

`y` (night plug-in), `day_chg` (any daytime session), `kwh_log`, `km_log`, `trips_log`
(log1p of daily totals), `observed` (logger saw driving within ±2 days), and `dow_sin` /
`dow_cos` (day of week as a circle). Days before a vehicle's first record are zero-padded.

## Source columns used from EV WATTS

- **vehicles**: `id`, `vehicle_type`, `electrification_level`, `ownership`
- **vehiclesessions**: `vehicle_id`, `start_datetime`, `energy_kwh`, `soc_stop`, `flag_id`
- **vehicletrips**: `vehicle_id`, `km`, `start_datetime`, `stop_datetime`, `start_celsius`, `stop_rucc_id`, `flag_id`
