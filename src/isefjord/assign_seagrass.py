"""
Assign sparse/dense vegetation coverage to each Cell from a categorical
SATLAS-style raster, where pixel values are class codes:

    -32768  No Data          (not analyzed - e.g. water too deep to classify)
         1  Sand             (analyzed, no vegetation)
         2  Sparse Vegetation
         3  Dense Vegetation
         4  Unclassified     (analyzed, but no confident class assigned)

Coverage is expressed as a percentage of the *classified* area within each
cell, not the cell's total area. "Classified" means any pixel that is
Sand + Sparse + Dense - this avoids biasing
cells that happen to contain more unclassified/unanalyzed deep water, where vegetation
may still be present but simply wasn't surveyed.
This may be changed to include all *analyzed* data instead.
"""

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask

from isefjord.cell import Cell

# Default SATLAS class codes.
NODATA_VALUE = -32768
SAND_VALUE = 1
SPARSE_VEG_VALUE = 2
DENSE_VEG_VALUE = 3
UNCLASSIFIED_VALUE = 4


def seagrass_from_categorical_raster(
    cells: list[Cell],
    raster_path: str,
    sand_value: int = SAND_VALUE,
    sparse_value: int = SPARSE_VEG_VALUE,
    dense_value: int = DENSE_VEG_VALUE,
    nodata_value: int = NODATA_VALUE,
    band: int = 1,
    src_crs: str = "EPSG:4326",
) -> None:
    """
    For each cell, compute the percentage of the *classified* area (all
    non-nodata pixels) that falls in the sparse-vegetation and
    dense-vegetation and sand classes.
    """
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs.to_string()
        raster_nodata = src.nodata  # the raster's own declared nodata, if any

        cells_gdf = gpd.GeoDataFrame(
            {"id": [c.id for c in cells]}, geometry=[c.geometry for c in cells], crs=src_crs
        )
        if raster_crs != src_crs:
            cells_gdf = cells_gdf.to_crs(raster_crs)

        by_id = {c.id: c for c in cells}
        for _, row in cells_gdf.iterrows():
            cell = by_id[row["id"]]
            try:
                out_image, _ = rio_mask(src, [row.geometry], crop=True, filled=True,
                                         nodata=nodata_value)
            except ValueError:
                # geometry doesn't overlap the raster at all
                cell.sand_veg_coverage = None
                cell.sparse_veg_coverage = None
                cell.dense_veg_coverage = None
                continue

            data = out_image[band - 1]

            sand_count = np.count_nonzero(data == sand_value)
            sparse_count = np.count_nonzero(data == sparse_value)
            dense_count = np.count_nonzero(data == dense_value)
            classified_count = sand_count + sparse_count + dense_count

            if classified_count == 0:
                cell.sand_veg_coverage = None
                cell.sparse_veg_coverage = None
                cell.dense_veg_coverage = None
                continue

            cell.sand_veg_coverage = 100.0 * sand_count / classified_count
            cell.sparse_veg_coverage = 100.0 * sparse_count / classified_count
            cell.dense_veg_coverage = 100.0 * dense_count / classified_count