"""Isoplanatic patch tiling.

The skull phase screen varies spatially so a single global correction cannot
succeed (spec 2.4). Patch count defaults to 100 for the temporal window (C.2,
"the measured limiter in transcranial matrix imaging") and ~4,775 for a
600 cm**2 helmet (D.5). Each patch has its own operator support and its own
ARFI pilot budget; per-patch residue accounting lives in calibration/residual.

The default is one screen over the whole scene. A screen that jumps at patch
boundaries makes K(x) discontinuous and breaks the 1-D profile likelihood, so a
spatially varying screen is a smooth field (``skull.spatial_modes`` > 0,
forward.skull.GainField; the pilot solver's per-patch gains are joined by cubic
interpolation, calibration.solve.solve_operator), and this module's
``patch_index`` is the lookup between a position and its patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..units import Q_, Quantity, quantities


@dataclass(frozen=True)
class PatchTiling:
    centres: Quantity     # (P, 3) [length]; lateral tiling, y = z = 0
    size: Quantity        # patch edge length [length]
    n_patches: int

    @property
    def x_min(self) -> Quantity:
        return (self.centres[0, 0] - self.size / 2).to("um")


@quantities(roi_extent="[length]")
def tile(roi_extent: Quantity, n_patches: int) -> PatchTiling:
    """Tile a lateral ROI into ``n_patches`` equal patches.

    ``roi_extent`` is either a (2,) [x0, x1] or a scalar total width centred on 0.
    """
    if n_patches < 1:
        raise ValueError("n_patches must be >= 1")
    ext = np.atleast_1d(np.asarray(roi_extent.to("um").magnitude, dtype=float))
    if ext.size == 1:
        x0, x1 = -ext[0] / 2, ext[0] / 2
    elif ext.size == 2:
        x0, x1 = float(np.min(ext)), float(np.max(ext))
    else:
        raise ValueError("roi_extent must be scalar or (2,)")
    size = (x1 - x0) / n_patches
    centres = np.zeros((n_patches, 3))
    centres[:, 0] = x0 + (np.arange(n_patches) + 0.5) * size
    return PatchTiling(centres=Q_(centres, "um"), size=Q_(size, "um"), n_patches=n_patches)


@quantities(position="[length]")
def patch_index(position: Quantity, tiling: PatchTiling) -> np.ndarray:
    """Patch containing each lateral position, clipped to the tiling. Scalar in, scalar out."""
    x = np.asarray(position.to("um").magnitude, dtype=float)
    lateral = x[..., 0] if x.ndim >= 1 and x.shape[-1] == 3 else x
    idx = np.floor((lateral - tiling.x_min.magnitude) / tiling.size.to("um").magnitude)
    idx = np.clip(idx, 0, tiling.n_patches - 1).astype(int)
    return int(idx) if idx.ndim == 0 else idx


def operator_support(tiling: PatchTiling, patch: int, aperture) -> np.ndarray:
    """Boolean (M,) mask of elements whose gains are solved on ``patch``.

    In the 1-D harness every element sees every patch; what differs per patch is
    the screen, not the support. This is the honest answer, not a placeholder.
    """
    if not 0 <= patch < tiling.n_patches:
        raise IndexError(f"patch {patch} outside 0..{tiling.n_patches - 1}")
    return np.ones(aperture.n_elements, dtype=bool)
