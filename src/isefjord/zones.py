"""
Assign Fangstjournalen trips to one of the 6 Isefjord zones (Cells).

Shore anglers' GPS points often lie a few metres on land, i.e. just outside
the water polygon, so each trip is matched to the NEAREST zone, but only if
it lies within `max_dist_m` of it. Points further away are dropped.
"""
import geopandas as gpd
import pandas as pd

from isefjord.cell import Cell
from isefjord.split_equal_area import PROJECTED_CRS


def assign_trips_to_zones(
    trips: pd.DataFrame,
    cells: list[Cell],
    lat_col: str = "lat",
    lon_col: str = "lon",
    max_dist_m: float = 1000.0,
    src_crs: str = "EPSG:4326",
) -> pd.DataFrame:
    """Return `trips` with two new columns: 'zone' (cell id) and
    'dist_to_zone_m' (0 if the point lies inside a zone)."""
    pts = gpd.GeoDataFrame(
        trips.copy(),
        geometry=gpd.points_from_xy(trips[lon_col], trips[lat_col]),
        crs=src_crs,
    ).to_crs(PROJECTED_CRS)
    zones = gpd.GeoDataFrame(
        {"zone": [c.id for c in cells]},
        geometry=[c.geometry for c in cells],
        crs=src_crs,
    ).to_crs(PROJECTED_CRS)

    joined = gpd.sjoin_nearest(pts, zones, how="left",
                               max_distance=max_dist_m, distance_col="dist_to_zone_m")
    joined = joined[~joined.index.duplicated(keep="first")]  # equidistant ties

    n_out = int(joined["zone"].isna().sum())
    print(f"Zones: {len(joined) - n_out} trips assigned, "
          f"{n_out} dropped (> {max_dist_m:.0f} m from Isefjord)")
    joined = joined.dropna(subset=["zone"])
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))