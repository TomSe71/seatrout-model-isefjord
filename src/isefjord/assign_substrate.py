"""
Assign a SubstrateComposition to each Cell, from:
      a substrate polygon layer (e.g. EMODnet/GEUS classified substrate
      areas) - each cell's composition is the area-weighted mix of whatever
      substrate polygons overlap it
"""

import geopandas as gpd

import re

from isefjord.cell import Cell
from isefjord.split_equal_area import PROJECTED_CRS
from isefjord.substrate import SubstrateComposition, SubstrateType

# Exact (case-insensitive) match against the canonical enum labels.
_LABEL_TO_TYPE = {t.value.strip().lower(): t for t in SubstrateType}

# Fallback keyword rules for label variants EMODnet actually uses (e.g.
# "3. Coarse-grained sediment", "Sandy Mud"). Order matters: more specific
# multi-word keywords must come before the generic "mud"/"sand" ones, since
# those are substrings of "muddy sand" / "sandy mud".
_KEYWORD_RULES: list[tuple[str, SubstrateType]] = [
    ("mixed", SubstrateType.MIXED_SEDIMENT),
    ("coarse", SubstrateType.COARSE_SEDIMENT),
    ("rock", SubstrateType.ROCK),
    ("boulder", SubstrateType.ROCK),
    ("till", SubstrateType.ROCK),
    ("bedrock", SubstrateType.ROCK),
    ("muddy sand", SubstrateType.MUDDY_SAND),
    ("sandy mud", SubstrateType.MUDDY_SAND),
    ("mud", SubstrateType.MUD),
    ("sand", SubstrateType.SAND),
]


def substrate_label_to_type(label: str) -> SubstrateType | None:
    """Map a raw substrate label from source data to a SubstrateType, or
    None if it doesn't match any known category. Strips leading numeric
    prefixes (e.g. "3. Coarse-grained sediment") and falls back to keyword
    matching for label wording that doesn't exactly match the enum."""
    cleaned = re.sub(r"^\s*\d+\.\s*", "", str(label)).strip().lower()

    if cleaned in _LABEL_TO_TYPE:
        return _LABEL_TO_TYPE[cleaned]

    for keyword, substrate_type in _KEYWORD_RULES:
        if keyword in cleaned:
            return substrate_type

    return None


def substrate_from_polygons(
    cells: list[Cell],
    substrate_gdf: gpd.GeoDataFrame,
    substrate_col: str,
    src_crs: str = "EPSG:4326",
    projected_crs: str = PROJECTED_CRS,
) -> None:
    """
    For each cell, overlay it with `substrate_gdf` and compute the
    area-weighted percentage of each substrate type. Mutates cell.seabed_substrate
    in place. `substrate_col` must hold values matching SubstrateType.value
    (e.g. "sand", "mud", ...).
    """
    substrate_gdf = substrate_gdf.to_crs(src_crs)

    for cell in cells:
        cell_gdf = gpd.GeoDataFrame(geometry=[cell.geometry], crs=src_crs)
        overlap = gpd.overlay(cell_gdf, substrate_gdf, how="intersection")

        if overlap.empty:
            cell.seabed_substrate = None
            continue

        overlap_proj = overlap.to_crs(projected_crs)
        overlap["area_m2"] = overlap_proj.geometry.area
        by_type = overlap.groupby(substrate_col)["area_m2"].sum()
        total = by_type.sum()

        fractions = {}
        for type_str, area in by_type.items():
            substrate_type = substrate_label_to_type(type_str)
            if substrate_type is None:
                continue  # skip substrate labels we don't have an enum for
            fractions[substrate_type] = 100.0 * area / total

        # Renormalize in case some types were skipped above.
        renorm_total = sum(fractions.values())
        if renorm_total > 0:
            fractions = {t: 100.0 * f / renorm_total for t, f in fractions.items()}
            cell.seabed_substrate = SubstrateComposition(fractions)
        else:
            cell.seabed_substrate = None


def substrate_from_polygons_layered(
    cells: list[Cell],
    layers: list[tuple[gpd.GeoDataFrame, str]],
    src_crs: str = "EPSG:4326",
    projected_crs: str = PROJECTED_CRS,
) -> None:
    """
    Like substrate_from_polygons, but takes multiple (gdf, substrate_col)
    layers ordered from most to least preferred (e.g. finest resolution
    first). For each cell, uses the first layer in the list that actually
    overlaps it, and only falls back to a coarser layer if the preferred
    one has no data there. Mutates cell.seabed_substrate in place.
    """
    remaining = list(cells)

    for gdf, substrate_col in layers:
        if not remaining:
            break
        substrate_from_polygons(remaining, gdf, substrate_col, src_crs, projected_crs)
        still_missing = [c for c in remaining if c.seabed_substrate is None]
        assigned = [c for c in remaining if c.seabed_substrate is not None]
        if assigned:
            print(f"  Assigned from this layer: {[c.id for c in assigned]}")
        remaining = still_missing

    if remaining:
        print(f"  Still unassigned after all layers: {[c.id for c in remaining]}")