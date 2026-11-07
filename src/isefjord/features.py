"""
Merge everything into ONE row per fishing trip (spatial-only version):

    trip info (catch, duration, date, zone)
  + zone covariates (vegetation, substrate)

Expected input (= output of load_trips.py / Yoshua's cleanup), one row per trip:
    trip_id, start_utc, duration_h (float, hours), lat, lon,
    n_seatrout (int, 0 for blank trips)
"""
import pandas as pd

from isefjord.cell import Cell
from isefjord.zones import assign_trips_to_zones
from isefjord.zone_covariates import zone_covariate_table

TZ = "Europe/Copenhagen"
REQUIRED = ["start_utc", "duration_h", "lat", "lon", "n_seatrout"]


def build_trip_table(trips: pd.DataFrame, cells: list[Cell]) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in trips.columns]
    if missing:
        raise KeyError(f"Cleaned trip table is missing columns: {missing}")

    df = assign_trips_to_zones(trips, cells, lat_col="lat", lon_col="lon")
    df = df.merge(zone_covariate_table(cells), on="zone", how="left")

    # date only used to keep trips of the same day together in the 70/30 split
    df["date"] = df["start_utc"].dt.tz_convert(TZ).dt.date
    df["caught"] = (df["n_seatrout"] > 0).astype(int)
    df["cpue"] = df["n_seatrout"] / df["duration_h"]  # catch per hour

    n0 = len(df)
    df = df.dropna(subset=["veg_total_pct", "sub_hard_pct"])
    print(f"Trip table: {len(df)} trips ({n0 - len(df)} dropped for missing zone data), "
          f"{df['caught'].mean():.0%} with >= 1 sea trout")
    return df.reset_index(drop=True)