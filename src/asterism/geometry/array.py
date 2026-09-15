"""Aperture layouts.

Positions are always (M, 3) quantities even though the first form of the
harness is lateral-1D (spec 9): elements sit on the x axis at z = 0 and look
toward +z. Keeping three coordinates means the steering code needs no special
case when the 2D-lateral milestone arrives.

The sidelobe floor of a 128-element random sparse aperture lands near -12 dB
beyond 3w, and spec 5 argues that number governs peel depth more tightly than
SNR does -- so :func:`random_sparse` takes an explicit rng and the layout seed
is part of every config hash.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet
from ..units import Q_, Quantity, quantities


@dataclass(frozen=True)
class Aperture:
    positions: Quantity      # (M, 3), [length]
    normals: np.ndarray      # (M, 3), unit vectors, dimensionless
    kind: str

    def __post_init__(self):
        p = self.positions
        if not isinstance(p, Quantity) or not p.check("[length]"):
            raise TypeError("Aperture.positions must be a [length] Quantity of shape (M, 3)")
        if p.magnitude.ndim != 2 or p.magnitude.shape[1] != 3:
            raise ValueError(f"positions must be (M, 3); got {p.magnitude.shape}")
        if self.normals.shape != p.magnitude.shape:
            raise ValueError("normals must match positions in shape")

    @property
    def n_elements(self) -> int:
        return int(self.positions.magnitude.shape[0])

    @property
    def extent(self) -> Quantity:
        x = self.positions[:, 0]
        return (x.max() - x.min()).to("mm")


def _planar(x_um: np.ndarray, kind: str) -> Aperture:
    m = x_um.shape[0]
    pos = np.zeros((m, 3))
    pos[:, 0] = x_um
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (m, 1))
    return Aperture(positions=Q_(pos, "um"), normals=normals, kind=kind)


@quantities(pitch="[length]", extent="[length]")
def filled(pitch: Quantity, extent: Quantity) -> Aperture:
    """Regular line array of pitch ``pitch`` spanning ``extent``, centred on 0."""
    n = int(np.floor((extent / pitch).to("dimensionless").magnitude)) + 1
    x = (np.arange(n) - (n - 1) / 2) * pitch.to("um").magnitude
    return _planar(x, "filled")


@quantities(extent="[length]")
def random_sparse(n_elements: int, extent: Quantity, rng: np.random.Generator) -> Aperture:
    """``n_elements`` positions drawn uniformly over ``extent``, centred on 0, sorted."""
    half = extent.to("um").magnitude / 2
    x = np.sort(rng.uniform(-half, half, size=n_elements))
    return _planar(x, "random_sparse")


@quantities(extent="[length]")
def optimised_sparse(
    n_elements: int, extent: Quantity, rng: np.random.Generator, *, sidelobe_target_db: float
) -> Aperture:
    """Sparse layout optimised for sidelobe floor beyond 3w (spec 2.2)."""
    raise NotBuiltYet("geometry.array.optimised_sparse", step=1)


@quantities(radius="[length]")
def helmet_shell(n_elements: int, radius: Quantity, rng: np.random.Generator) -> Aperture:
    """~16,384 elements on a ~600 cm**2 shell with inward normals (D.1)."""
    raise NotBuiltYet("geometry.array.helmet_shell", step=1)
