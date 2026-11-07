"""
Trip table for the models, built from Yoshua's cleanup:

    raw Excel -> preprocess_fangstjournalen()  (cleaning, one row per CATCH)
              -> to_trip_table_input()         (UTC times, duration_h, n_seatrout)
              -> load_clean_trips()            (this file: one row per TRIP + model filters)

Yoshua's two files are used as they are; everything model-specific happens here.

What load_clean_trips() adds on top:
1. Catch rows -> trips: rows are grouped by trip_id, n_seatrout is summed.
   Times / duration / date are identical within a trip; for coordinates the
   first row is used (a few trips have catches with different coordinates).
   flag_* columns: a trip is flagged if any of its rows is flagged.
2. Unknown start/end time (e.g. FiDK app trips, only "hours of fishing" given):
   the trip is placed in the fishing-day window DAY_WINDOW (06-20 local time)
   on its trip date, like the old load_trips.py did. duration_h (the offset)
   stays the reported fishing hours. flag_time_unknown marks these trips.
3. Removed: duration outside MIN_HOURS-MAX_HOURS (breaks the catch-per-hour
   offset), or missing duration / coordinates / time.
   Optional: drop_flagged (any flag_* of Yoshua's checks), drop_time_unknown.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from isefjord.preprocess_fangstjournalen import preprocess_fangstjournalen
from isefjord.trip_input_adapter import to_trip_table_input

TZ = "Europe/Copenhagen"
DAY_WINDOW = (6, 20)      # local hours used when the start/end time is unknown
MIN_HOURS, MAX_HOURS = 0.25, 10.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_XLSX = PROJECT_ROOT / "data/processed/fangstjournalen_cleaned.xlsx"


def catch_rows_to_trips(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per CATCH (adapter output) -> one row per TRIP."""
    flags = [c for c in rows.columns if c.startswith("flag_") and c != "flag_reasons"]
    first = ["start_utc", "end_utc", "duration_h", "lat", "lon", "trip_date"]
    trips = rows.groupby("trip_id", sort=False).agg(
        **{c: (c, "first") for c in first},
        n_seatrout=("n_seatrout", "sum"),
        n_rows=("n_seatrout", "size"),
        n_coords=("lat", "nunique"),
        **{c: (c, "any") for c in flags},
    ).reset_index()
    print(f"Trips: {len(rows)} catch rows -> {len(trips)} trips "
          f"({int((trips['n_rows'] > 1).sum())} with several catch rows, "
          f"{int((trips['n_coords'] > 1).sum())} of them with differing coordinates -> first row used)")
    return trips.drop(columns="n_coords")


def _fill_unknown_times(trips: pd.DataFrame) -> pd.DataFrame:
    """Unknown start or end -> DAY_WINDOW on the trip date (local time -> UTC)."""
    unknown = trips["start_utc"].isna() | trips["end_utc"].isna()
    day = pd.to_datetime(trips["trip_date"]).dt.normalize()
    if day.dt.tz is not None:
        day = day.dt.tz_localize(None)

    def to_utc(hour):
        return (day + pd.Timedelta(hours=hour)).dt.tz_localize(
            TZ, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")

    trips.loc[unknown, "start_utc"] = to_utc(DAY_WINDOW[0])[unknown]
    trips.loc[unknown, "end_utc"] = to_utc(DAY_WINDOW[1])[unknown]
    trips["flag_time_unknown"] = unknown
    return trips


def load_clean_trips(xlsx, drop_flagged: bool = False, drop_time_unknown: bool = False,
                     cleaned_xlsx=CLEANED_XLSX) -> pd.DataFrame:
    """Raw Fangstjournalen Excel -> one row per trip, ready for build_trip_table().
    Yoshua's cleaned Excel (sheets Cleaned/Flagged/Removed/...) is written to `cleaned_xlsx`."""
    Path(cleaned_xlsx).parent.mkdir(parents=True, exist_ok=True)
    df, _ = preprocess_fangstjournalen(xlsx, output_path=cleaned_xlsx)
    trips = _fill_unknown_times(catch_rows_to_trips(to_trip_table_input(df)))

    bad_duration = ~trips["duration_h"].between(MIN_HOURS, MAX_HOURS)
    missing = trips[["start_utc", "duration_h", "lat", "lon"]].isna().any(axis=1)
    ok = ~bad_duration & ~missing
    if drop_flagged:
        ok &= ~trips["flag_any"]
    if drop_time_unknown:
        ok &= ~trips["flag_time_unknown"]
    out = trips[ok].reset_index(drop=True)

    print(f"Trips: {len(trips)} -> {int(bad_duration.sum())} removed (duration outside "
          f"{MIN_HOURS}-{MAX_HOURS} h), {int((missing & ~bad_duration).sum())} removed (missing values)"
          + (", flagged trips removed" if drop_flagged else "")
          + (", unknown-time trips removed" if drop_time_unknown else "")
          + f" -> {len(out)} kept")
    print(f"Trips: {int(out['flag_time_unknown'].sum())} kept trips with unknown time "
          f"(placed {DAY_WINDOW[0]}-{DAY_WINDOW[1]} h local), "
          f"{int(out['flag_any'].sum())} with at least one flag, "
          f"{int(out['n_seatrout'].sum())} sea trout, "
          f"{(out['n_seatrout'] > 0).mean():.0%} of trips with >= 1 sea trout")
    return out
