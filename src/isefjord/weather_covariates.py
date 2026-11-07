"""
Weather covariates per fishing trip, from the cached DMI hourly data.

The same weather is used for all of Isefjord (one station: Holbæk, 06156).
For every trip, the hourly values that overlap the trip are averaged:

    hours used = every DMI hour bucket [t, t+1h) that overlaps
                 [start_utc, end_utc)   (start_utc + duration_h if there is no end_utc)

For trips with unknown time (clean_trips.py: flag_time_unknown) start/end is
the 06-20 fishing-day window, so the weather is averaged over that day.

Output columns (added to the trip table):
    temp_mean        mean air temperature during the trip (deg C)
    wind_speed_mean  mean wind speed during the trip (m/s)
    wind_ns          wind direction, north-south part: +1 = wind FROM north, -1 = from south
    wind_ew          wind direction, east-west part:   +1 = wind FROM east,  -1 = from west
    n_weather_hours  number of hourly values that were averaged
    wind_from_n_ms,  trip mean of the wind VECTOR (speed-weighted, m/s), used by
    wind_from_e_ms   coast.py for the onshore/offshore component

Season model (scripts/quick_weather_season.py) adds, via add_season():
    season_sin1, season_cos1,  day of year as a smooth yearly cycle: sin/cos of 2*pi*doy/365.25
    season_sin2, season_cos2   (one peak per year) and of 2x that (a second peak). Two harmonics
                               are needed because sea trout fishing peaks twice (spring + autumn).
    temp_anom               temp_mean minus the NORMAL temperature for that time of year
                            (+ = warmer than usual). The normal is a 2-harmonic fit to all
                            10 years of hourly DMI data. Using the anomaly instead of the
                            raw temperature avoids temperature just repeating the season.

Wind direction is circular (359 deg is next to 1 deg), so it cannot go into
the regression as a plain number. It is split into cos/sin parts and
averaged as unit vectors (circular mean).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEATHER_DIR = PROJECT_ROOT / "data/raw/weather"
STATION_ID = "06156"  # Holbæk, closest climateData station to Isefjord

PARAMETERS = {  # DMI parameterId -> our column name
    "mean_temp": "temp",
    "mean_wind_speed": "wind_speed",
    "mean_wind_dir": "wind_dir",
}
WEATHER = ["temp_mean", "wind_speed_mean", "wind_ns", "wind_ew"]
SEASON = ["season_sin1", "season_cos1", "season_sin2", "season_cos2"]
WEATHER_SEASON = SEASON + ["temp_anom", "wind_speed_mean", "onshore_ms"]
TZ = "Europe/Copenhagen"


def load_hourly_weather(station_id: str = STATION_ID,
                        weather_dir: Path = WEATHER_DIR) -> pd.DataFrame:
    """Read the cached DMI parquet files (written by fetch_isefjord_weather.py)
    into ONE wide table: index = hour start (UTC), columns temp/wind_speed/wind_dir.
    Run scripts/prepare_data.py first if the files do not exist yet."""
    frames = []
    for param, name in PARAMETERS.items():
        path = Path(weather_dir) / f"dmi_{station_id}_{param}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run scripts/prepare_data.py first")
        d = pd.read_parquet(path, columns=["observed", "value"])
        d["observed"] = pd.to_datetime(d["observed"], utc=True)
        frames.append(d.drop_duplicates("observed").set_index("observed")["value"].rename(name))
    wx = pd.concat(frames, axis=1).sort_index()
    rad = np.deg2rad(wx["wind_dir"])
    wx["wind_from_n_ms"] = wx["wind_speed"] * np.cos(rad)  # wind vector, 0 when calm
    wx["wind_from_e_ms"] = wx["wind_speed"] * np.sin(rad)
    calm = wx["wind_speed"] == 0  # DMI reports direction 0 deg for calm hours: no direction
    wx["wind_ns"] = np.cos(rad).where(~calm, 0.0)  # meteorological convention: direction the wind comes FROM
    wx["wind_ew"] = np.sin(rad).where(~calm, 0.0)
    return wx


def trip_weather(trips: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """Average the hourly weather over each trip's duration.
    Returns one row per trip (same index as `trips`) with the WEATHER columns."""
    start = pd.to_datetime(trips["start_utc"], utc=True)
    end = start + pd.to_timedelta(trips["duration_h"], unit="h")
    if "end_utc" in trips:
        end = pd.to_datetime(trips["end_utc"], utc=True).fillna(end)
    hours = wx.index.values
    first = np.searchsorted(hours, start.dt.floor("h").values, side="left")
    last = np.searchsorted(hours, end.values, side="left")  # hour buckets starting before trip end

    cols = ["temp", "wind_speed", "wind_ns", "wind_ew", "wind_from_n_ms", "wind_from_e_ms"]
    vals = wx[cols].to_numpy()
    out = np.full((len(trips), len(cols)), np.nan)
    n = np.zeros(len(trips), dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN hours -> NaN, dropped later
        for i, (a, b) in enumerate(zip(first, last)):
            if b > a:
                out[i] = np.nanmean(vals[a:b], axis=0)
                n[i] = b - a

    res = pd.DataFrame(out, columns=["temp_mean", "wind_speed_mean", "wind_ns", "wind_ew",
                                     "wind_from_n_ms", "wind_from_e_ms"], index=trips.index)
    # circular mean: average the unit vectors, then rescale back to unit length
    length = np.hypot(res["wind_ns"], res["wind_ew"])
    # (a trip with only calm hours keeps 0/0 = no direction)
    res[["wind_ns", "wind_ew"]] = res[["wind_ns", "wind_ew"]].div(length.where(length > 0, 1.0), axis=0)
    res["n_weather_hours"] = n
    return res


def add_weather(df: pd.DataFrame, wx: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add the WEATHER columns to the trip table and drop trips without weather data."""
    wx = load_hourly_weather() if wx is None else wx
    df = pd.concat([df, trip_weather(df, wx)], axis=1)
    n0 = len(df)
    df = df.dropna(subset=WEATHER)
    print(f"Weather: {len(df)} trips with weather data ({n0 - len(df)} dropped, "
          f"median {df['n_weather_hours'].median():.0f} h averaged per trip)")
    return df.reset_index(drop=True)


def _year_fraction(t: pd.Series) -> np.ndarray:
    """Local time -> position in the year, 0..1 (fractional day of year / 365.25)."""
    local = pd.to_datetime(t, utc=True).dt.tz_convert(TZ)
    doy = local.dt.dayofyear - 1 + local.dt.hour / 24 + local.dt.minute / 1440
    return (doy / 365.25).to_numpy(dtype=float)


def _harmonics(f: np.ndarray, k: int = 2) -> np.ndarray:
    cols = [np.ones_like(f)]
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * f), np.cos(2 * np.pi * i * f)]
    return np.column_stack(cols)


def temp_normal(wx: pd.DataFrame):
    """Fit the normal temperature for each time of year (2 yearly harmonics,
    least squares on all hourly values). Returns a function: times -> normal temp."""
    ok = wx["temp"].notna()
    X = _harmonics(_year_fraction(wx.index[ok].to_series()))
    beta, *_ = np.linalg.lstsq(X, wx.loc[ok, "temp"].to_numpy(), rcond=None)
    return lambda times: _harmonics(_year_fraction(times)) @ beta


def add_season(df: pd.DataFrame, wx: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add the SEASON columns (from the trip's local start time) and temp_anom.
    Call after add_weather()."""
    wx = load_hourly_weather() if wx is None else wx
    df = df.copy()
    f = _year_fraction(df["start_utc"])
    for k in (1, 2):
        df[f"season_sin{k}"] = np.sin(2 * np.pi * k * f)
        df[f"season_cos{k}"] = np.cos(2 * np.pi * k * f)
    start = pd.to_datetime(df["start_utc"], utc=True)
    end = pd.to_datetime(df["end_utc"], utc=True) if "end_utc" in df else \
        start + pd.to_timedelta(df["duration_h"], unit="h")
    mid = start + (end - start) / 2
    df["temp_anom"] = df["temp_mean"] - temp_normal(wx)(mid)
    return df
