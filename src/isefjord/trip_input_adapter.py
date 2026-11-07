"""
Adapter: output of preprocess_fangstjournalen()  ->  input of build_trip_table().

Usage:
    from isefjord.preprocess_fangstjournalen import preprocess_fangstjournalen
    from isefjord.trip_input_adapter import to_trip_table_input

    df, info = preprocess_fangstjournalen("isefjord_10_years.xlsx")
    trips = to_trip_table_input(df)
    table = build_trip_table(trips, cells)

In build_trip_table, change REQUIRED to:
    REQUIRED = ["start_utc", "duration_h", "lat", "lon", "n_seatrout"]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Same parser the cleanup script used, so times are interpreted identically.
from isefjord.preprocess_fangstjournalen import _to_datetime

LOCAL_TZ = "Europe/Copenhagen"

# Every time column the cleanup script may still contain -> its new (UTC) name.
# start_time / end_time are kept by default; the other two are in DROP_COLUMNS but are
# converted automatically if you ever stop dropping them.
TIME_COLUMNS = {
    "start_time": "start_utc",
    "end_time": "end_utc",
    "capture_time": "capture_utc",
    "reported_time": "reported_utc",
}

# Columns build_trip_table needs, placed first in the output.
LEADING_COLUMNS = ["start_utc", "duration_h", "lat", "lon", "n_seatrout"]


def _local_to_utc(s: pd.Series, tz: str = LOCAL_TZ) -> pd.Series:
    """
    Naive local (Danish) timestamps -> tz-aware UTC.
    DST edge cases: a time that does not exist (spring forward) is shifted forward by 1 h;
    a time that occurs twice (autumn fall-back) is treated as summer time (the first occurrence).
    """
    local = _to_datetime(s)
    return (
        local.dt.tz_localize(
            tz,
            ambiguous=np.ones(len(local), dtype=bool),   # True = summer time (DST)
            nonexistent="shift_forward",
        )
        .dt.tz_convert("UTC")
    )


def to_trip_table_input(
    df: pd.DataFrame,
    tz: str = LOCAL_TZ,
    drop_invalid_duration: bool = False,
) -> pd.DataFrame:
    """
    Convert the cleaned DataFrame (short column names, i.e. rename_columns=True) into the
    format expected by build_trip_table():

        start_time  -> start_utc      (tz-aware UTC; naive input is assumed to be `tz` local time)
        end_time    -> end_utc        (same conversion; also capture_time / reported_time if present)
        duration_h  =  end_utc - start_utc in hours
                       - if start or end is missing: fishing_hours instead (if available and > 0)
                       - if end is not after start: NaN (fishing_hours is NOT used here)
        n_caught    -> n_seatrout     (NaN -> 0, int)

    trip_date is a calendar date, not a moment in time, so it is left untouched.
    All other columns (incl. fishing_hours and the flag_* columns) are kept as they are.

    drop_invalid_duration : True -> also drop rows where duration_h is NaN (start/end missing,
                            or end not after start). Default False: they are kept with NaN
                            duration (and therefore NaN cpue) and only counted in the printout.
    """
    needed = ["start_time", "end_time", "lat", "lon", "n_caught"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns in the cleaned table: {missing}. "
            "This function expects the short names (preprocess_fangstjournalen(..., rename_columns=True))."
        )

    out = df.copy()

    # ---- all kept time columns: local -> UTC ----------------------------------------------
    for old, new in TIME_COLUMNS.items():
        if old in out.columns:
            out[new] = _local_to_utc(out[old], tz)
            out = out.drop(columns=old)

    # ---- duration from end - start (computed on UTC, so correct across DST changes) -----
    hours = (out["end_utc"] - out["start_utc"]).dt.total_seconds() / 3600
    no_times = out["start_utc"].isna() | out["end_utc"].isna()
    n_nonpositive = int((hours <= 0).sum())
    out["duration_h"] = hours.where(hours > 0)     # NaN stays NaN, <= 0 becomes NaN

    # start or end missing -> fall back on the reported fishing_hours (if available and > 0)
    n_fallback = 0
    if "fishing_hours" in out.columns:
        fh = pd.to_numeric(out["fishing_hours"], errors="coerce")
        use_fh = no_times & fh.gt(0)
        out.loc[use_fh, "duration_h"] = fh[use_fh]
        n_fallback = int(use_fh.sum())
    n_missing = int(out["duration_h"].isna().sum()) - n_nonpositive

    # ---- number of sea trout --------------------------------------------------------------
    out["n_seatrout"] = pd.to_numeric(out["n_caught"], errors="coerce").fillna(0).astype(int)
    out = out.drop(columns="n_caught")

    # ---- optional: drop trips without a usable duration -----------------------------------
    n_before = len(out)
    if drop_invalid_duration:
        out = out[out["duration_h"].notna()]

    # ---- diagnostics ----------------------------------------------------------------------
    print(f"Adapter: {n_before} rows in, {len(out)} rows out")
    print(f"  duration_h taken from fishing_hours (start/end missing): {n_fallback}")
    print(f"  duration_h still NaN (start/end missing and no fishing_hours): {n_missing}")
    print(f"  duration_h set to NaN (end not after start): {n_nonpositive}")
    if not drop_invalid_duration and (n_missing or n_nonpositive):
        print("  -> these rows are kept with NaN duration_h / cpue "
              "(use drop_invalid_duration=True to remove them)")

    key = [c for c in ("trip_date", "start_utc", "end_utc") if c in out.columns]
    shared = out.duplicated(key, keep=False) & out["start_utc"].notna()
    if shared.any():
        print(f"  WARNING: {int(shared.sum())} rows share date/start/end with another row. "
              "The cleanup output looks like one row per CATCH, but build_trip_table expects "
              "one row per TRIP - these would be counted as separate trips.")

    # ---- column order: required columns first ---------------------------------------------
    rest = [c for c in out.columns if c not in LEADING_COLUMNS]
    return out[LEADING_COLUMNS + rest].reset_index(drop=True)