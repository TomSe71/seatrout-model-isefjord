"""
Visualize a list of Cells on a map using geopandas' built-in matplotlib plotting.
Each cell is colored distinctly and labeled with its id.

Optionally overlay a set of lat/lon points (e.g. survey points) loaded from an
Excel file, to eyeball their spatial distribution against the cells.

Optionally overlay a mini pie chart per cell showing its seabed substrate
composition (requires cell.seabed_substrate to be populated).
"""

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from isefjord.cell import Cell
from isefjord.substrate import SubstrateType


# Fixed, consistent color per substrate type so pies are comparable across cells.
_SUBSTRATE_COLORS = {
    SubstrateType.MUD: "#6b4c3a",
    SubstrateType.SAND: "#e8d59e",
    SubstrateType.MUDDY_SAND: "#c2a878",
    SubstrateType.MIXED_SEDIMENT: "#9fb8ad",
    SubstrateType.COARSE_SEDIMENT: "#8c8c8c",
    SubstrateType.ROCK: "#4a4a4a",
}


def load_points(
    xlsx_path,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    sheet_name=0,
    src_crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Read an Excel file with lat/lon columns into a GeoDataFrame of points."""
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=src_crs,
    )


def _plot_substrate_pie(ax, x: float, y: float, composition, size_in: float = 0.45):
    """Draw one small pie chart for a substrate composition at data coords (x, y)."""
    types = list(composition.fractions.keys())
    sizes = [composition.fractions[t] for t in types]
    colors = [_SUBSTRATE_COLORS.get(t, "#cccccc") for t in types]

    ax_pie = inset_axes(
        ax,
        width=size_in,
        height=size_in,
        loc="center",
        bbox_to_anchor=(x, y),
        bbox_transform=ax.transData,
        borderpad=0,
    )
    ax_pie.pie(sizes, colors=colors, wedgeprops={"edgecolor": "white", "linewidth": 0.3})
    ax_pie.set_aspect("equal")
    ax_pie.axis("off")


def _add_substrate_legend(ax):
    """Add a small legend mapping substrate types to colors."""
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=color,
               markersize=8, label=stype.value)
        for stype, color in _SUBSTRATE_COLORS.items()
    ]
    ax.legend(
        handles=handles,
        title="Substrate",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=7,
        title_fontsize=8,
        frameon=True,
    )


def plot_cells(
    cells: list[Cell],
    points: gpd.GeoDataFrame | None = None,
    show_substrate: bool = False,
    pie_size_in: float = 0.45,
    src_crs: str = "EPSG:4326",
    ax=None,
    save_path=None,
):
    """
    Plot cells, optionally overlaid with a GeoDataFrame of points and/or
    per-cell substrate pie charts.

    If `points` is None, this behaves like the old plot_cells (cells only).
    If `points` is given, it behaves like the old plot_cells_with_points.
    If `show_substrate` is True, a mini pie chart is drawn at the centroid of
    every cell whose `seabed_substrate` field is populated.
    """
    gdf = gpd.GeoDataFrame(
        {"id": [c.id for c in cells]},
        geometry=[c.geometry for c in cells],
        crs=src_crs,
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    gdf.plot(column="id", categorical=True, legend=True, edgecolor="black",
              linewidth=0.8, alpha=0.7, ax=ax, cmap="tab10")

    for _, row in gdf.iterrows():
        c = row.geometry.centroid
        # Nudge the label above the centroid so it doesn't collide with a pie.
        label_y = c.y + (0.03 if show_substrate else 0)
        ax.annotate(row["id"], (c.x, label_y), ha="center", fontsize=8)

    if points is not None:
        points.plot(ax=ax, color="black", markersize=6, alpha=0.6, zorder=5)

    if show_substrate:
        any_substrate = False
        for cell in cells:
            if cell.seabed_substrate is not None:
                any_substrate = True
                centroid = cell.geometry.centroid
                _plot_substrate_pie(ax, centroid.x, centroid.y, cell.seabed_substrate,
                                     size_in=pie_size_in)
        if any_substrate:
            _add_substrate_legend(ax)

    if points is not None and show_substrate:
        ax.set_title(f"Isefjord cells + {len(points)} points + substrate")
    elif points is not None:
        ax.set_title(f"Isefjord cells + {len(points)} points")
    elif show_substrate:
        ax.set_title("Isefjord cells + substrate")
    else:
        ax.set_title("Isefjord cells")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return ax