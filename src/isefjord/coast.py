"""
Coast orientation at each trip location -> onshore / offshore wind.

Seaward direction of a trip:
    take all fjord water within RADIUS_M of the trip point and compute the
    centre (centroid) of that water. The compass bearing from the trip point
    to that centre is the direction in which the water lies = "seaward".
    A shore angler on a west-facing beach gets ~270 deg, on an east-facing ~90 deg.

    If the water centre is (almost) at the point itself (MIN_OFFSET_M), the
    point lies in open water with water all around it: no coast direction,
    seaward_deg = NaN (onshore wind is set to 0 for these trips).

Onshore wind (m/s), per hour, then averaged over the trip:
    onshore = wind_speed * cos(wind_from_dir - seaward_deg)
    +  = wind blowing FROM the water ONTO the shore where the angler stands
    -  = offshore wind (from land out over the water)
    0  = wind along the shore, or calm
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd

from isefjord.split_equal_area import PROJECTED_CRS

RADIUS_M = 2000.0
MIN_OFFSET_M = 100.0


def _water(boundary_path) -> "shapely.Geometry":
    g = gpd.read_file(boundary_path).to_crs(PROJECTED_CRS)
    return g.union_all() if hasattr(g, "union_all") else g.unary_union


def seaward_bearing(lat: pd.Series, lon: pd.Series, boundary_path,
                    radius_m: float = RADIUS_M, min_offset_m: float = MIN_OFFSET_M) -> pd.Series:
    """Compass bearing (deg, 0 = north, 90 = east) from each point towards the water."""
    water = _water(boundary_path)
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326",
                        index=lat.index).to_crs(PROJECTED_CRS)
    cache: dict[tuple, float] = {}
    out = []
    for p in pts:
        key = (round(p.x), round(p.y))  # many trips share a location
        if key not in cache:
            local = water.intersection(p.buffer(radius_m))
            if local.is_empty:
                cache[key] = np.nan
            else:
                c = local.centroid
                dx, dy = c.x - p.x, c.y - p.y
                cache[key] = (np.degrees(np.arctan2(dx, dy)) % 360
                              if np.hypot(dx, dy) >= min_offset_m else np.nan)
        out.append(cache[key])
    return pd.Series(out, index=lat.index, name="seaward_deg")


def add_onshore_wind(df: pd.DataFrame, boundary_path) -> pd.DataFrame:
    """Add seaward_deg and onshore_ms. Needs wind_from_n_ms / wind_from_e_ms
    (trip means of the wind vector, from weather_covariates.add_weather)."""
    df = df.copy()
    df["seaward_deg"] = seaward_bearing(df["lat"], df["lon"], boundary_path)
    s = np.deg2rad(df["seaward_deg"])
    onshore = np.cos(s) * df["wind_from_n_ms"] + np.sin(s) * df["wind_from_e_ms"]
    df["flag_open_water"] = df["seaward_deg"].isna()
    df["onshore_ms"] = onshore.fillna(0.0)
    print(f"Coast: seaward direction found for {int((~df['flag_open_water']).sum())} trips, "
          f"{int(df['flag_open_water'].sum())} in open water (onshore wind set to 0)")
    return df
