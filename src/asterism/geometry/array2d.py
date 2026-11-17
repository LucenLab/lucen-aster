"""Aperture layouts in the z = 0 plane, for the two-lateral-dimension harness.

The 1-D layouts of :mod:`asterism.geometry.array` put every element on the x axis. Here the
elements fill an area, and which area matters: the appendix counts signal modes as
N = A pi k_max**2 (D.1), which is the two-way transfer support of a CIRCULAR aperture, the
disc |k| <= 2 NA / lam. A square aperture of the same width has the square support
|k_x|, |k_y| <= k_max, 27 % more modes and a different share of them below k_c. The disc is
therefore the default (``array.shape: disc``) and the square is kept as an arm.

NA is the sine of the half-angle at the focus, as in :mod:`asterism.geometry.na`: the disc
diameter (and the square side) is ``aperture_from_na(na, focal_depth)``.

Positions are NOT sorted (there is no order in a plane); the draw order is radius then
azimuth for the disc, x then y for the square, so a seed reproduces a layout bitwise.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, quantities
from .array import Aperture


def _planar_xy(xy_um: np.ndarray, kind: str) -> Aperture:
    m = xy_um.shape[0]
    pos = np.zeros((m, 3))
    pos[:, :2] = xy_um
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (m, 1))
    return Aperture(positions=Q_(pos, "um"), normals=normals, kind=kind)


@quantities(diameter="[length]")
def random_sparse_disc(n_elements: int, diameter: Quantity, rng: np.random.Generator) -> Aperture:
    """``n_elements`` positions uniform over a disc of ``diameter`` centred on the axis."""
    radius = diameter.to("um").magnitude / 2
    r = radius * np.sqrt(rng.uniform(0.0, 1.0, size=n_elements))
    phi = rng.uniform(0.0, 2 * np.pi, size=n_elements)
    return _planar_xy(np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1), "random_sparse_disc")


@quantities(side="[length]")
def random_sparse_square(n_elements: int, side: Quantity, rng: np.random.Generator) -> Aperture:
    """``n_elements`` positions uniform over a square of ``side`` centred on the axis."""
    half = side.to("um").magnitude / 2
    x = rng.uniform(-half, half, size=n_elements)
    y = rng.uniform(-half, half, size=n_elements)
    return _planar_xy(np.stack([x, y], axis=1), "random_sparse_square")
