"""
Output columns (the "contract" features.py expects):
    trip_id, start_utc, end_utc, duration_h, lat, lon, n_seatrout,
    + flagged / flag_* columns (True = suspicious, Table 1 "flagged")

Cleanup:
    - only using trips with seatrout caught
    - duplicate trips removed
    - 0.25 - 10 hrs duration
    - rods, late reports and zero catch flagged
    - trips without coordinates got them from location ID
    - only "isefjord" as location removed
"""
import numpy as np
import pandas as pd

TZ = "Europe/Copenhagen"

# Code name -> start of the header in the Excel file (headers are long, so
# columns are matched by their beginning).
COLS = {
    "user_id": "User ID",
    "trip_id": "Trip ID",
    "location_id": "Location-ID",
    "date": "Trip date",
    "zero_catch": "Zero catch trip",
    "start": "Starting time for trip",
    "hours": "Hours of fishing",
    "end": "End time for trip",
    "rods": "Number of rods",
    "target": "Target species for trip",
    "lat": "Latitude",
    "lon": "Longitude",
    "report": "Time when trip was reported",
    "species": "Species caught",
    "n_caught": "Number caught",
}
SEA_TROUT = "havørred"
DAY_WINDOW = (6, 20)        # local hours used when the start time is unknown
MAX_LOCATION_SPREAD = 0.01  # deg (~1 km): Location-ID precise enough to impute coords


def _rename(raw: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for name, prefix in COLS.items():
        hits = [c for c in raw.columns if str(c).strip() == prefix] or \
               [c for c in raw.columns if str(c).startswith(prefix)]
        if not hits:
            raise KeyError(f"No column starting with '{prefix}' in the Excel file")
        mapping[hits[0]] = name
    return raw.rename(columns=mapping)[list(COLS)]


def _to_hours(x) -> float:
    """Clock time 02:30 / '02:30' / 2.5 -> 2.5 hours."""
    if pd.isna(x):
        return np.nan
    if hasattr(x, "hour"):
        return x.hour + x.minute / 60 + x.second / 3600
    if isinstance(x, (int, float)):
        return float(x)
    td = pd.to_timedelta(str(x).strip() if str(x).count(":") == 2 else str(x).strip() + ":00",
                         errors="coerce")
    return td.total_seconds() / 3600 if pd.notna(td) else np.nan


def _local_to_utc(t: pd.Series) -> pd.Series:
    t = pd.to_datetime(t, errors="coerce")
    if t.dt.tz is None:  # Fangstjournalen times are Danish local time
        t = t.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward")
    return t.dt.tz_convert("UTC")


def _impute_coordinates(trips: pd.DataFrame) -> pd.DataFrame:
    known = trips.dropna(subset=["lat", "lon"])
    loc = known.groupby("location_id").agg(
        lat_med=("lat", "median"), lon_med=("lon", "median"),
        lat_sd=("lat", "std"), lon_sd=("lon", "std"))
    precise = loc[(loc["lat_sd"] < MAX_LOCATION_SPREAD) & (loc["lon_sd"] < MAX_LOCATION_SPREAD)]
    miss = trips["lat"].isna() | trips["lon"].isna()
    fill = trips.loc[miss, "location_id"].map(precise["lat_med"]).notna()
    idx = fill[fill].index
    trips.loc[idx, "lat"] = trips.loc[idx, "location_id"].map(precise["lat_med"])
    trips.loc[idx, "lon"] = trips.loc[idx, "location_id"].map(precise["lon_med"])
    trips["flag_coords_imputed"] = trips.index.isin(idx)
    print(f"Loader: {miss.sum()} trips without coordinates, {len(idx)} filled from "
          f"their Location-ID, {miss.sum() - len(idx)} dropped (location too vague)")
    return trips


def load_trips(xlsx, drop_flagged: bool = False,
               drop_time_unknown: bool = False) -> pd.DataFrame:
    full = pd.read_excel(xlsx)
    raw = _rename(full)
    n_rows = len(raw)
    # rows identical in ALL 38 columns (incl. length, photo link): possible
    # double sync, but could also be two equal fish -> kept, trip flagged
    raw["dup_row"] = full.duplicated(keep=False).to_numpy()

    # Sea trout per catch row (rows are catch entries, so they are summed).
    # No raw.drop_duplicates(): two identical rows can be two fish of 40 cm.
    is_st = raw["species"].astype("string").str.lower().str.strip().eq(SEA_TROUT).fillna(False)
    raw["n_st_row"] = np.where(is_st, raw["n_caught"].fillna(1), 0)

    first = {c: (c, "first") for c in
             ["user_id", "location_id", "date", "zero_catch", "start", "hours",
              "end", "rods", "target", "lat", "lon", "report"]}
    trips = raw.groupby("trip_id").agg(
        **first, n_seatrout=("n_st_row", "sum"), dup_row=("dup_row", "any")
    ).reset_index()
    n_all = len(trips)

    # Target species: sea trout among the targets ("Havørred, Hornfisk" counts)
    trips = trips[trips["target"].astype("string").str.lower()
                  .str.contains(SEA_TROUT, na=False)].copy()
    n_target = len(trips)

    # Duplicate trip entries: same user, same date, same start (or both
    # unknown), same hours and same place
    key = ["user_id", "date", "start", "hours", "lat", "lon"]
    trips = trips.drop_duplicates(subset=key, keep="first")
    n_dup = n_target - len(trips)

    trips = _impute_coordinates(trips)

    # Times. Unknown start (FiDK app) -> fishing-day window on the trip date.
    trips["duration_h"] = trips["hours"].map(_to_hours)
    trips["flag_time_unknown"] = trips["start"].isna() | trips["end"].isna()
    day = pd.to_datetime(trips["date"]).dt.normalize()
    start_local = trips["start"].where(~trips["flag_time_unknown"],
                                       day + pd.Timedelta(hours=DAY_WINDOW[0]))
    end_local = trips["end"].where(~trips["flag_time_unknown"],
                                   day + pd.Timedelta(hours=DAY_WINDOW[1]))
    trips["start_utc"] = _local_to_utc(start_local)
    trips["end_utc"] = _local_to_utc(end_local)
    span_h = (trips["end_utc"] - trips["start_utc"]).dt.total_seconds() / 3600
    trips["n_seatrout"] = trips["n_seatrout"].astype(int)

    # Hard errors -> removed
    ok = (trips["end_utc"] > trips["start_utc"]) \
        & trips[["lat", "lon", "duration_h", "start_utc"]].notna().all(axis=1)

    # Table 1 checks
    trips["flag_duration"] = ~trips["duration_h"].between(0.25, 10)
    trips["flag_duration_vs_span"] = (~trips["flag_time_unknown"]) & (trips["duration_h"] > span_h + 0.25)
    trips["flag_rods"] = pd.to_numeric(trips["rods"], errors="coerce") > 3
    real_end = _local_to_utc(trips["end"].fillna(day + pd.Timedelta(hours=23, minutes=59)))
    trips["flag_report_late"] = (_local_to_utc(trips["report"]) - real_end) > pd.Timedelta(days=1)
    said_zero = trips["zero_catch"].astype("string").str.strip().str.lower().eq("x").fillna(False)
    trips["flag_zero_mismatch"] = said_zero & (trips["n_seatrout"] > 0)
    trips["flag_dup_rows"] = trips["dup_row"]
    # time_unknown and coords_imputed are documented, but are not "suspicious"
    suspicious = ["flag_duration_vs_span", "flag_rods", "flag_report_late",
                  "flag_zero_mismatch", "flag_dup_rows"]
    trips["flagged"] = trips[suspicious].any(axis=1)

    # Durations outside 0.25-10 h break the catch-per-hour offset -> removed
    ok &= ~trips["flag_duration"]
    if drop_flagged:
        ok &= ~trips["flagged"]
    if drop_time_unknown:
        ok &= ~trips["flag_time_unknown"]

    out = trips[ok]
    flags = [c for c in trips.columns if c.startswith("flag_")]
    print(f"Loader: {n_rows} rows -> {n_all} trips -> {n_target} targeting sea trout "
          f"-> {n_dup} duplicates removed -> {len(out)} kept")
    print("Loader flags among kept trips: "
          + ", ".join(f"{f[5:]}={int(out[f].sum())}" for f in flags))
    print(f"Loader: {int(out['n_seatrout'].sum())} sea trout, "
          f"{(out['n_seatrout'] > 0).mean():.0%} of trips with >= 1 sea trout")
    keep = ["trip_id", "start_utc", "end_utc", "duration_h", "lat", "lon",
            "n_seatrout", "flagged"] + flags
    return out[keep].reset_index(drop=True)