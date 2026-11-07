"""
Cell dataclass: bundles a piece's geometry with an ID and various spatial data.
"""

from dataclasses import dataclass, field
from typing import Optional

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from isefjord.split_equal_area import _area_m2, PROJECTED_CRS
from isefjord.substrate import SubstrateComposition


@dataclass
class Cell:
    id: str
    geometry: BaseGeometry
    area_m2: float

    sand_veg_coverage: Optional[float] = None
    sparse_veg_coverage: Optional[float] = None
    dense_veg_coverage: Optional[float] = None
    seabed_substrate: Optional[SubstrateComposition] = None


def make_cells(
    geoms_by_id: dict[str, BaseGeometry],
    src_crs: str = "EPSG:4326",
    projected_crs: str = PROJECTED_CRS,
) -> list[Cell]:
    """Build a Cell for each (id -> geometry) pair, computing area in m2."""
    return [
        Cell(id=cell_id, geometry=geom, area_m2=_area_m2(geom, src_crs, projected_crs))
        for cell_id, geom in geoms_by_id.items()
    ]