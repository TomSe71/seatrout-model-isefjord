"""
Turn the populated Cells (vegetation + substrate) into one row per zone.

With only 6 zones there are at most 5 degrees of freedom for spatial effects,
and the percentages are compositional (they sum to 100), so the regression
should only use a FEW composite spatial variables (see SPATIAL in regression.py).
"""
import numpy as np
import pandas as pd

from isefjord.cell import Cell
from isefjord.substrate import SubstrateType


def zone_covariate_table(cells: list[Cell]) -> pd.DataFrame:
    rows = []
    for c in cells:
        row = {
            "zone": c.id,
            "veg_sand_pct": c.sand_veg_coverage,
            "veg_sparse_pct": c.sparse_veg_coverage,
            "veg_dense_pct": c.dense_veg_coverage,
        }
        for t in SubstrateType:
            row[f"sub_{t.name.lower()}_pct"] = (
                c.seabed_substrate.fractions.get(t, 0.0) if c.seabed_substrate else np.nan
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    # Composite variables used in the model
    df["veg_total_pct"] = df["veg_sparse_pct"] + df["veg_dense_pct"]
    df["sub_hard_pct"] = df[["sub_mixed_sediment_pct",
                             "sub_coarse_sediment_pct",
                             "sub_rock_pct"]].sum(axis=1)
    return df