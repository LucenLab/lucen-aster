"""Band-limited displacement fields at scatterer positions.

``forward.clutter`` draws a field on the operator's grid. Scatterers sit anywhere, so the field
is evaluated from its mode coefficients, which is exact; interpolating the node values is not.
"""

from __future__ import annotations

import numpy as np

from asterism.forward.clutter import band_modes
from asterism.units import Q_, Quantity


def modes_at(x_um, grid_um: np.ndarray, k_c: Quantity) -> np.ndarray:
    """(2J+1, S) the k <= k_c modes of ``forward.clutter.band_modes`` for the grid ``grid_um``
    (1, cos, sin of the periodic length N dx), evaluated at arbitrary positions ``x_um``."""
    g = np.asarray(grid_um, dtype=float)
    n_modes = band_modes(Q_(g, "um"), k_c).shape[0]
    x = np.atleast_1d(np.asarray(x_um, dtype=float))
    length = g.size * (g[1] - g[0])
    rows = [np.ones_like(x)]
    for j in range(1, (n_modes - 1) // 2 + 1):
        arg = 2 * np.pi * j * (x - g[0]) / length
        rows.append(np.cos(arg))
        rows.append(np.sin(arg))
    return np.stack(rows, axis=0)


def field_at(x_um, grid_um: np.ndarray, field: np.ndarray, k_c: Quantity) -> np.ndarray:
    """A band-limited field given on the operator grid, evaluated at arbitrary positions.

    ``forward.clutter.sample_field`` returns node values of sum_n c_n mode_n(x). The modes are
    orthogonal on the periodic grid, so the coefficients follow exactly and the same modes are
    evaluated at ``x_um``: no interpolation error (a linear interpolation would put 4e-4 of the
    field outside the band)."""
    g = np.asarray(grid_um, dtype=float)
    f = np.asarray(field, dtype=float)
    modes = band_modes(Q_(g, "um"), k_c)
    coef = (modes @ f) / np.sum(modes**2, axis=1)
    if not np.allclose(coef @ modes, f, rtol=0, atol=1e-9 * max(float(np.max(np.abs(f))), 1e-300)):
        raise ValueError("field_at: the field is not in the span of the k <= k_c modes of its grid")
    return coef @ modes_at(x_um, g, k_c)
