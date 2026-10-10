"""
Fetch DMI hourly weather data near Isefjord, once, for the full ~10-year
span, then locally select out the ~2000 specific timestamps/windows needed.

Fetching the whole range once (rather than once per window) is far more
efficient at this scale, and using climateData's hourly aggregates instead
of metObs's raw 10-min readings cuts the volume ~6x on top of that.

No API key needed: as of 2025-12-02, DMI's Open Data API (opendataapi.dmi.dk)
no longer requires registration or an API key.

Docs: https://opendatadocs.dmi.govcloud.dk/
"""

import time
from pathlib import Path
from datetime import datetime, timezone
from math import radians, sin, cos, sqrt, atan2

import requests
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]

# climateData gives quality-checked, pre-aggregated values (hour/day/month/
# year resolution) instead of raw 10-min metObs readings - a much smaller,
# faster pull when you only need hourly granularity.
BASE_URL = "https://opendataapi.dmi.dk/v2/climateData/collections"

# Roughly the center of Isefjord
ISEFJORD_LAT = 55.71
ISEFJORD_LON = 11.72


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlmb = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(p1) * cos(p2) * sin(dlmb / 2) ** 2
    return 2 * r * atan2(sqrt(a), sqrt(1 - a))


def find_closest_station(lat=ISEFJORD_LAT, lon=ISEFJORD_LON, bbox_deg=0.6):
    """Find the climateData station closest to the given point, searching a
    bbox around it (in degrees lat/lon) to keep the result set small.
    Note: climateData's station list can differ slightly from metObs's -
    not every raw-observation station has hourly aggregates computed."""
    bbox = (
        f"{lon - bbox_deg},{lat - bbox_deg},"
        f"{lon + bbox_deg},{lat + bbox_deg}"
    )
    resp = requests.get(
        f"{BASE_URL}/station/items",
        params={"bbox": bbox, "status": "Active", "limit": 300},
        timeout=30,
    )
    resp.raise_for_status()
    features = resp.json()["features"]

    if not features:
        raise RuntimeError("No stations found in bbox; widen bbox_deg.")

    best = None
    best_dist = float("inf")
    for f in features:
        s_lon, s_lat = f["geometry"]["coordinates"]
        d = haversine_km(lat, lon, s_lat, s_lon)
        if d < best_dist:
            best_dist = d
            best = f

    props = best["properties"]
    print(f"Closest station: {props.get('name')} "
          f"(id={props['stationId']}, {best_dist:.1f} km away)")
    return props["stationId"]


def fetch_full_history(station_id, parameter_id, start, end,
                        time_resolution="hour", page_size=10000,
                        max_retries=5):
    """Fetch ALL hourly-aggregated values for one station/parameter across
    the whole [start, end) range, paging through with offset until
    exhausted.

    At hourly resolution, 10 years is ~87.6k rows per parameter - a fraction
    of the 10-min metObs volume, so this typically finishes in well under a
    minute per parameter.
    """
    # Both start/end must be timezone-aware; format explicitly as
    # ...Z/...Z rather than start.isoformat(), which already appends
    # "+00:00" for aware datetimes and would double up with a literal "Z".
    dt_range = (
        f"{start.strftime('%Y-%m-%dT%H:%M:%S')}Z/"
        f"{end.strftime('%Y-%m-%dT%H:%M:%S')}Z"
    )
    all_features = []
    offset = 0

    while True:
        for attempt in range(max_retries):
            resp = requests.get(
                f"{BASE_URL}/stationValue/items",
                params={
                    "stationId": station_id,
                    "parameterId": parameter_id,
                    "timeResolution": time_resolution,
                    "datetime": dt_range,
                    "limit": page_size,
                    "offset": offset,
                    # NOTE: no "sortorder" here - it's only valid on metObs's
                    # "observation" collection, not on climateData's
                    # "stationValue" collection, and sending it causes a
                    # 400 error. We sort locally with pandas afterward instead.
                },
                timeout=60,
            )
            if resp.status_code == 429:  # rate limited - back off and retry
                wait = 2 ** attempt
                print(f"Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError(f"Failed after {max_retries} retries at offset {offset}")

        features = resp.json()["features"]
        all_features.extend(features)
        print(f"  {parameter_id}: fetched {len(all_features)} rows so far "
              f"(offset={offset})", end="\r")

        if len(features) < page_size:
            break
        offset += page_size
        time.sleep(0.05)  # be polite / respect fair-use rate limits

    print()
    rows = [
        {
            # "from" is the start of the hourly bucket - use it as the
            # timestamp to filter/select windows against.
            "observed": f["properties"]["from"],
            "stationId": f["properties"]["stationId"],
            "parameterId": f["properties"]["parameterId"],
            "value": f["properties"]["value"],
        }
        for f in all_features
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["observed"] = pd.to_datetime(df["observed"])
    return df


def fetch_all_parameters(station_id, parameter_ids, start, end, cache_dir="."):
    """Fetch full history for each parameter, caching each to a parquet file
    so re-runs (e.g. after a crash, or to add a parameter) don't re-download
    everything."""
    import os
    frames = []
    for param in parameter_ids:
        cache_path = os.path.join(cache_dir, f"{PROJECT_ROOT}/data/raw/weather/dmi_{station_id}_{param}.parquet")
        if os.path.exists(cache_path):
            print(f"Loading cached {param} from {cache_path}")
            df = pd.read_parquet(cache_path)
        else:
            print(f"Fetching {param} from DMI ({start.date()} to {end.date()})...")
            df = fetch_full_history(station_id, param, start, end)
            df.to_parquet(cache_path, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["parameterId", "observed"]
    ).reset_index(drop=True)


def select_windows(full_df, windows):
    """Given the full long-format history and a list of (start, end)
    datetimes, return only the rows falling inside any of those windows.
    Also tags each row with which window index it belongs to, in case
    windows overlap or you need to group results afterward."""
    full_df = full_df.sort_values("observed")
    mask = pd.Series(False, index=full_df.index)
    window_id = pd.Series(-1, index=full_df.index)

    for i, (start, end) in enumerate(windows):
        in_window = (full_df["observed"] >= start) & (full_df["observed"] < end)
        mask |= in_window
        window_id[in_window] = i

    result = full_df.loc[mask].copy()
    result["window_id"] = window_id.loc[mask]
    return result.sort_values(["window_id", "parameterId", "observed"]).reset_index(drop=True)