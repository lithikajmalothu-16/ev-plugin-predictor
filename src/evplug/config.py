"""Shared settings for every pipeline step, kept in one place."""

# ---- prediction window --------------------------------------------------------
CUTOFF_H = 18       # prediction is made at 18:00 on day d
WINDOW_END_H = 6    # "tonight" runs until 06:00 on day d+1

# ---- EV WATTS quality flags (bit values from the data dictionary) -----------
FLAG_DUPLICATE = 16
FLAG_SHORT_SESSION = 64          # session shorter than 2.5 minutes
DROP_SESSION_FLAGS = FLAG_DUPLICATE | FLAG_SHORT_SESSION
DROP_TRIP_FLAGS = FLAG_DUPLICATE

# ---- panel construction ------------------------------------------------------
MIN_HISTORY_DAYS = 14            # a vehicle-day needs this many prior calendar days
OBSERVED_WINDOW_DAYS = 5         # logger counts as "on" if it saw driving within +/-2 days
KM_CLIP = 800                    # cap implausible daily distances
DAYS_SINCE_CHARGE_CLIP = 60

# ---- modeling ----------------------------------------------------------------
SEED = 7
TEST_SIZE = 0.30                 # share of vehicles held out (split again into val/test)
SEQ_LEN = 28                     # days of history the GRU reads

TODAY = ["km_today", "trips_today", "drove_today", "hours_since_last_trip", "last_trip_end_hour",
         "temp_today", "day_sessions", "day_kwh", "last_soc", "rural", "dow", "weekend", "month"]
HISTORY = ["y_prev", "night_rate_7", "night_rate_28", "km_7", "kwh_7", "active_7", "days_since_charge"]
STATIC = ["bev", "personal", "vtype"]
FEATURES = TODAY + HISTORY + STATIC
SEQ_FEATURES = ["y", "day_chg", "kwh_log", "km_log", "trips_log", "observed", "dow_sin", "dow_cos"]
