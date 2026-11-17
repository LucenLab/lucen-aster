"""The clutter null on a patch: the 2-D clutter basis, through the 1-D ``Whitener``.

Nothing about the projector depends on the number of lateral dimensions: a ``Whitener`` is an
orthonormal basis of (M*Q)-vectors and one projection applied to data and model alike. So
this module only builds the basis -- the responses of the 2-D band modes
(forward/clutter2d.band_modes) through the operator's own quadrature, the same path the
clutter data takes, so the null is exact -- and hands it to
:func:`asterism.estimator.whiten.from_clutter_basis`. ``extend_with_leak`` and
``extend_with_directions`` apply to the result unchanged.

``null_cost_db`` on the whitener is the appendix's FORMULA with the grid's clutter count and
the continuum signal count: -10 log10(1 - Nc / (A pi k_max**2)) on a patch (D.1), the 1-D
count 2 k L on a one-row grid. The measured loss of a point source is a different number and
is what experiment E14 reports (experiments/null_cost2d.py).
"""

from __future__ import annotations

import numpy as np

from ..forward.clutter import mode_count, mode_count_1d
from ..forward.clutter2d import band_modes
from ..units import Q_, Quantity
from .whiten import Whitener, from_clutter_basis


def _check_grid(operator, grid: Quantity) -> None:
    g = np.asarray(grid.to("um").magnitude, dtype=float)
    if g.shape != operator.grid.shape or not np.allclose(g, operator.grid, rtol=0, atol=1e-6):
        raise ValueError("grid must be the operator's quadrature grid, (N, 2) row-major")


def clutter_basis(grid: Quantity, k_c: Quantity, operator) -> np.ndarray:
    """(M*Q, n_modes) vectorised responses of the |k| <= k_c modes of the operator's grid.
    ``grid`` must be the operator's own (N, 2) grid (asserted): a field synthesised on any
    other grid is not in this span."""
    _check_grid(operator, grid)
    modes = band_modes(Q_(operator.grid_x, "um"), Q_(operator.grid_y, "um"), k_c)
    return np.stack([operator.response(m).reshape(-1) for m in modes], axis=1)


def signal_mode_count(operator, k_max: Quantity) -> float:
    """The appendix's continuum signal count for the operator's grid: A pi k_max**2 on a
    patch, 2 k_max L on a row."""
    n_y, n_x = operator.grid_shape
    if n_x > 1 and n_y > 1:
        return mode_count(k_max, Q_(n_x * operator.dx * n_y * operator.dx, "um**2"))
    return mode_count_1d(k_max, Q_(operator.n_nodes * operator.dx, "um"))


def build_whitener(operator, k_c: Quantity, k_max: Quantity) -> Whitener:
    """Whitener for ``operator`` nulling |k| <= k_c on its grid."""
    basis = clutter_basis(Q_(operator.grid, "um"), k_c, operator)
    return from_clutter_basis(basis, operator.shape, n_signal_modes=signal_mode_count(operator, k_max))
