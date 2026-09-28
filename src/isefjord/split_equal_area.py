"""
Split a (multi)polygon into equal-area pieces using straight constant-longitude
or constant-latitude cuts, via binary search.

Workflow used here for the Isefjord:
  1. Split the whole fjord into a western and an eastern half of equal area,
     using one constant-longitude cut (as before).
  2. Split each half independently into 3 equal-area pieces (south to north),
     using constant-latitude cuts. The two halves get their own, independently
     found, latitude cuts.
"""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import split as shapely_split

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]

# UTM zone 32N (EPSG:25832) is a good metric CRS for Denmark; fine for
# area comparisons over a small area like a fjord.
PROJECTED_CRS = "EPSG:25832"


# --------------------------------------------------------------------------
# Core geometry helpers
# --------------------------------------------------------------------------

def _area_m2(geom, src_crs, projected_crs=PROJECTED_CRS):
    """Area of a geometry (given in src_crs) measured in a projected CRS."""
    if geom is None or geom.is_empty:
        return 0.0
    return gpd.GeoSeries([geom], crs=src_crs).to_crs(projected_crs).area.iloc[0]


def _split_at_value(geom, value, axis):
    """
    Split `geom` (in EPSG:4326) with a straight cut at constant longitude
    (axis='lon') or constant latitude (axis='lat').

    Returns (low_part, high_part):
      - axis='lon': (west_part, east_part)
      - axis='lat': (south_part, north_part)
    """
    minx, miny, maxx, maxy = geom.bounds
    if axis == "lon":
        pad = max(maxy - miny, 1.0)
        cutline = LineString([(value, miny - pad), (value, maxy + pad)])
        coord_of = lambda p: p.centroid.x
    elif axis == "lat":
        pad = max(maxx - minx, 1.0)
        cutline = LineString([(minx - pad, value), (maxx + pad, value)])
        coord_of = lambda p: p.centroid.y
    else:
        raise ValueError("axis must be 'lon' or 'lat'")

    pieces = shapely_split(geom, cutline)
    low_parts, high_parts = [], []
    for piece in pieces.geoms:
        if piece.is_empty:
            continue
        (low_parts if coord_of(piece) < value else high_parts).append(piece)

    def to_geom(parts):
        if not parts:
            return Polygon()
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)

    return to_geom(low_parts), to_geom(high_parts)


def _find_equal_area_cut(
    geom, axis, src_crs="EPSG:4326", projected_crs=PROJECTED_CRS,
    target_fraction=0.5, rel_tol=1e-4, max_iter=60,
):
    """
    Binary-search the cut value (longitude or latitude) at which splitting
    `geom` puts `target_fraction` of its area in the "low" part (west, or
    south). Returns (cut_value, low_geom, high_geom).
    """
    minx, miny, maxx, maxy = geom.bounds
    lo, hi = (minx, maxx) if axis == "lon" else (miny, maxy)

    total_area = _area_m2(geom, src_crs, projected_crs)
    target = total_area * target_fraction
    tol = max(total_area * rel_tol, 1e-6)

    mid = (lo + hi) / 2.0
    low_geom, high_geom = _split_at_value(geom, mid, axis)
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        low_geom, high_geom = _split_at_value(geom, mid, axis)
        low_area = _area_m2(low_geom, src_crs, projected_crs)

        if abs(low_area - target) < tol:
            break
        if low_area < target:
            lo = mid
        else:
            hi = mid

    return mid, low_geom, high_geom


def find_equal_area_pieces(
    geom, n, axis, src_crs="EPSG:4326", projected_crs=PROJECTED_CRS,
    rel_tol=1e-5, max_iter=60,
):
    """
    Split `geom` into `n` equal-area pieces using sequential cuts along
    `axis` ('lon': west->east, 'lat': south->north).

    Returns (pieces, cut_values):
      - pieces: list of n geometries, ordered low-to-high along axis
      - cut_values: list of n-1 cut coordinates, in the same order
    """
    pieces = []
    cut_values = []
    remaining = geom
    remaining_n = n

    while remaining_n > 1:
        cut, low_geom, remaining = _find_equal_area_cut(
            remaining, axis, src_crs, projected_crs,
            target_fraction=1.0 / remaining_n,
            rel_tol=rel_tol, max_iter=max_iter,
        )
        pieces.append(low_geom)
        cut_values.append(cut)
        remaining_n -= 1

    pieces.append(remaining)
    return pieces, cut_values


def _report(label, geom, src_crs):
    area_km2 = _area_m2(geom, src_crs) / 1e6
    print(f"  {label}: {area_km2:.3f} km2")


# --------------------------------------------------------------------------
# Full Isefjord pipeline
# --------------------------------------------------------------------------

def split_isefjord(
    input_path=f"{PROJECT_ROOT}/data/raw/zones/isefjord_boundary.geojson",
    out_dir=f"{PROJECT_ROOT}/data/processed",
    src_crs="EPSG:4326",
    projected_crs=PROJECTED_CRS,
):
    gdf = gpd.read_file(input_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(src_crs)
    elif gdf.crs.to_string() != src_crs:
        gdf = gdf.to_crs(src_crs)

    geom = gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: west/east split by longitude
    lon_cut, west_geom, east_geom = _find_equal_area_cut(geom, axis="lon", src_crs=src_crs)
    print(f"Longitude cut: {lon_cut:.6f}")
    _report("west", west_geom, src_crs)
    _report("east", east_geom, src_crs)

    results = {}
    for half_name, half_geom in [("west", west_geom), ("east", east_geom)]:
        pieces, lat_cuts = find_equal_area_pieces(half_geom, 3, axis="lat", src_crs=src_crs)
        print(f"\n{half_name} half latitude cuts: {[round(c, 6) for c in lat_cuts]}")
        for i, piece in enumerate(pieces, start=1):
            _report(f"{half_name}_{i} (south->north)", piece, src_crs)
            gpd.GeoDataFrame(
                {"half": [half_name], "piece": [i]}, geometry=[piece], crs=src_crs
            ).to_file(out_dir / f"isefjord_{half_name}_{i}.geojson")
            results[f"{half_name}_{i}"] = piece

    return results