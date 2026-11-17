"""NA <-> aperture <-> focal depth, non-paraxial.

NA is the sine of the half-angle the aperture subtends at the focus, not
D / 2z. At NA 0.30 and 40 mm the two differ by 24 mm vs 25.2 mm (the appendix
table says 25 mm, so it is using the non-paraxial form); at NA 0.85 the
difference is between an aperture that exists and one that does not.

:func:`w_paraxial` is retained as a cross-check only (spec 2.2). Reporting
must use the measured ``w_2way`` from :mod:`asterism.forward.psf`: at NA 0.85
the formula gives 231 um where the non-paraxial two-way response measures
437 um on the helmet line (E1). Every config records the discrepancy.
"""

from __future__ import annotations

import numpy as np

from ..constants import C_TISSUE, PARAXIAL_FWHM_FACTOR
from ..units import Quantity, quantities


@quantities(f="[frequency]", c="[length]/[time]")
def wavelength(f: Quantity, c: Quantity = C_TISSUE) -> Quantity:
    return (c / f).to("um")


@quantities(aperture="[length]", focal_depth="[length]")
def na_from_aperture(aperture: Quantity, focal_depth: Quantity) -> float:
    """sin(atan(D / 2z)) -- exact, not D / 2z."""
    half = (aperture / (2 * focal_depth)).to("dimensionless").magnitude
    return float(np.sin(np.arctan(half)))


@quantities(focal_depth="[length]")
def aperture_from_na(na: float, focal_depth: Quantity) -> Quantity:
    if not 0.0 < na < 1.0:
        raise ValueError(f"NA must be in (0, 1); got {na}")
    return (2 * focal_depth * np.tan(np.arcsin(na))).to("mm")


@quantities(lam="[length]")
def w_paraxial(lam: Quantity, na: float) -> Quantity:
    """CROSS-CHECK ONLY. 0.51 lam / (2 NA). Never feeds a reported number."""
    return (PARAXIAL_FWHM_FACTOR * lam / (2 * na)).to("um")


@quantities(lam="[length]")
def k_max(lam: Quantity, na: float) -> Quantity:
    """Transfer support 2 NA / lam, in cycles per mm (E.3: |q| <= 2k always)."""
    return (2 * na / lam).to("cycle_per_mm")
