"""
SubstrateComposition: represents the seabed substrate makeup of a cell as
percentages across a fixed set of substrate types (e.g. 60% sand, 30% mud,
10% gravel).
"""

import math
from dataclasses import dataclass
from enum import Enum


class SubstrateType(Enum):
    """
    EMODnet Geology's Folk-classification substrate categories. Values are
    the canonical display labels; matching against raw data is done
    case-insensitively (see substrate_label_to_type in assign_substrate.py),
    so exact capitalization in the source shapefile doesn't matter.
    """
    MUD = "Mud"
    SAND = "Sand"
    MUDDY_SAND = "Muddy Sand"
    MIXED_SEDIMENT = "Mixed sediment"
    COARSE_SEDIMENT = "Coarse sediment"
    ROCK = "Rock and boulders"


@dataclass
class SubstrateComposition:
    fractions: dict[SubstrateType, float]  # percentages, should sum to ~100

    def __post_init__(self):
        total = sum(self.fractions.values())
        if not math.isclose(total, 100.0, abs_tol=0.5):
            raise ValueError(f"Substrate percentages must sum to 100, got {total}")

    @property
    def dominant(self) -> SubstrateType:
        return max(self.fractions, key=self.fractions.get)

    def __str__(self) -> str:
        parts = ", ".join(f"{t.value}: {p:.0f}%" for t, p in self.fractions.items())
        return f"SubstrateComposition({parts})"