"""Band-limited physiological clutter, k <= k_c = 0.18 cycles/mm.

MUST be a smooth field band-limited to k_c, not broadband speckle (spec 2.4).
The nulling argument (D.1: 0.03 dB null cost) is a statement about the ratio
of clutter modes to signal modes. Generating clutter as random scatterers
gives it full spectral support and makes nulling impossible -- a modelling
error that looks like a physics result. Invariant 7: power above k_c is
below -40 dB.

Non-stationarity (amendment from the design discussion): physiological
clutter is pulsatile, respiratory and vasomotor, drifting on 0.1-10 s scales
while the integration is 600 s. A drifting low-dimensional subspace has a
larger effective dimension than a static one, and null cost scales with that
dimension. ``coherence_time=None`` reproduces the spec (stationary); a finite
value enables the drift model so that null cost can be swept against it.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities


@quantities(grid="[length]", k_c="1/[length]", amplitude="[length]", coherence_time="[time]")
def sample_field(
    grid: Quantity,
    k_c: Quantity,
    amplitude: Quantity,
    rng: np.random.Generator,
    *,
    n_blocks: int = 1,
    coherence_time: Quantity | None = None,
    block_duration: Quantity | None = None,
) -> Quantity:
    """(n_blocks, N) displacement field with spectral support |k| <= k_c."""
    raise NotBuiltYet("forward.clutter.sample_field", step=2)


@quantities(grid="[length]", k_c="1/[length]")
def above_band_power_db(field: np.ndarray, grid: Quantity, k_c: Quantity) -> float:
    """Power above k_c relative to total, in dB (10*log10: a power fraction). Invariant 7."""
    raise NotBuiltYet("forward.clutter.above_band_power_db", step=2)


@quantities(k="1/[length]", area="[length]**2")
def mode_count(k: Quantity, area: Quantity) -> float:
    """D.1: N = A pi k**2 -- modes of a field band-limited to k over area A."""
    return float((area * np.pi * k**2).to("dimensionless").magnitude)
