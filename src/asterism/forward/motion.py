"""Intra-acquisition drift and non-rigid deformation.

Drift is E.8 floor 2, claimed irrelevant to p=1 primitives; the module exists
so that claim is checked rather than assumed. Non-rigid deformation at
0.7-7 um is E.8 floor 3 -- "the floor after ARFI" -- and is the same size as
the helmet discovery floors in D.2 (4-6 um). The helmet cannot buy anything
below this floor; the harness should show that, not hide it.

Both enter the aggregate-SNR forward model as a BLOCK-AVERAGED primitive:
Y = mean_b K(theta shifted by d_b) over ``motion.n_samples`` Monte-Carlo
blocks (32, not 30,000) -- :func:`averaged_K`. A zero-mean displacement
broadens the effective primitive without moving its centroid, which is the
p=1 immunity the appendix asserts and E7 measures.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..units import Q_, Quantity, quantities
from .clutter import sample_field
from .primitives import Boundary, Primitive


@quantities(rate="[length]/[time]", block_duration="[time]")
def drift(rate: Quantity, block_duration: Quantity, n_blocks: int) -> Quantity:
    """(n_blocks,) rigid lateral offset per block: rate * block * b."""
    step = (rate * block_duration).to("um").magnitude
    return Q_(step * np.arange(n_blocks, dtype=float), "um")


@quantities(grid="[length]", amplitude="[length]", correlation_length="[length]")
def nonrigid(
    grid: Quantity,
    amplitude: Quantity,
    correlation_length: Quantity,
    rng: np.random.Generator,
    n_blocks: int = 1,
) -> Quantity:
    """(n_blocks, N) smooth displacement field with rms ``amplitude``, band-limited
    to 1 / correlation_length, independent per block (same generator as the clutter)."""
    k_cut = (1.0 / correlation_length).to("1/um")
    blocks = [sample_field(grid, k_cut, amplitude, rng).magnitude[0] for _ in range(n_blocks)]
    return Q_(np.stack(blocks, axis=0), amplitude.units)


def shifted(theta: Primitive, offset_um: float) -> Primitive:
    """The same primitive displaced laterally by ``offset_um``."""
    if isinstance(theta, Boundary):
        return dataclasses.replace(theta, x0=theta.x0 + Q_(offset_um, "um"))
    return dataclasses.replace(theta, x=theta.x + Q_(offset_um, "um"))


def averaged_K(operator, theta: Primitive, offsets_um) -> np.ndarray:
    """mean_b K(theta shifted by offsets_um[b]) -- the block-averaged model."""
    offsets = np.atleast_1d(np.asarray(offsets_um, dtype=float))
    acc = None
    for d in offsets:
        K = operator.K(shifted(theta, float(d)))
        acc = K if acc is None else acc + K
    return acc / offsets.size
