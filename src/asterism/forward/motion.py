"""Intra-acquisition drift and non-rigid deformation.

Drift is E.8 floor 2, claimed irrelevant to p=1 primitives; the module exists
so that claim is checked rather than assumed. Non-rigid deformation at
0.7-7 um is E.8 floor 3 -- "the floor after ARFI" -- and is the same size as
the helmet discovery floors in D.2 (4-6 um). The helmet cannot buy anything
below this floor; the harness should show that, not hide it.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities


@quantities(rate="[length]/[time]", block_duration="[time]")
def drift(rate: Quantity, block_duration: Quantity, n_blocks: int) -> Quantity:
    """(n_blocks,) rigid lateral offset per block."""
    raise NotBuiltYet("forward.motion.drift", step=2)


@quantities(grid="[length]", amplitude="[length]", correlation_length="[length]")
def nonrigid(
    grid: Quantity,
    amplitude: Quantity,
    correlation_length: Quantity,
    rng: np.random.Generator,
    n_blocks: int = 1,
) -> Quantity:
    """(n_blocks, N) smooth displacement field with rms ``amplitude``."""
    raise NotBuiltYet("forward.motion.nonrigid", step=2)
