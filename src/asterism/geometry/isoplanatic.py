"""Isoplanatic patch tiling.

The skull phase screen varies spatially so a single global correction cannot
succeed (spec 2.4). Patch count defaults to 100 for the temporal window (C.2,
"the measured limiter in transcranial matrix imaging") and ~4,775 for a
600 cm**2 helmet (D.5). Each patch has its own operator support and its own
ARFI pilot budget; per-patch residue accounting lives in calibration/residual.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities


@dataclass(frozen=True)
class PatchTiling:
    centres: Quantity     # (P, 3) [length]
    size: Quantity        # patch edge length [length]
    n_patches: int


@quantities(roi_extent="[length]")
def tile(roi_extent: Quantity, n_patches: int) -> PatchTiling:
    """Tile a lateral ROI into ``n_patches`` equal patches."""
    raise NotBuiltYet("geometry.isoplanatic.tile", step=1)


@quantities(position="[length]")
def patch_index(position: Quantity, tiling: PatchTiling) -> int:
    raise NotBuiltYet("geometry.isoplanatic.patch_index", step=1)


def operator_support(tiling: PatchTiling, patch: int, aperture) -> np.ndarray:
    """Boolean (M,) mask of elements whose operator is solved on ``patch``."""
    raise NotBuiltYet("geometry.isoplanatic.operator_support", step=1)
