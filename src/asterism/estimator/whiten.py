"""Clutter-subspace nulling: ONE projector, applied to data and model alike.

Projection consistency (spec 4.2, invariant 3): if the clutter subspace is
nulled out of the data, the model matrix that gets subtracted must be nulled
identically. Subtracting an un-nulled model leaves ~8% of each source's
amplitude behind; at 66 dB that residue sits 164x above the noise floor and
masquerades as a discovery limit.

The :class:`Whitener` is the mechanism, not a convention: ``apply`` and
``apply_model`` share the projector by construction, and nothing else in the
estimator may build one. Null cost follows D.1 mode counting -- a POWER
fraction, hence 10*log10 here (0.238 dB for a 20x20 mm patch, 0.029 dB for
a 40 cm**2 helmet ROI).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet


@dataclass(frozen=True)
class Whitener:
    basis: np.ndarray            # (N, Nc) orthonormal columns spanning clutter, N = M*Q
    shape: tuple                 # (M, Q) of the matrices it acts on
    null_cost_db: float

    @property
    def n_clutter_modes(self) -> int:
        return int(self.basis.shape[1])

    def _project(self, A: np.ndarray) -> np.ndarray:
        v = A.reshape(-1)
        v = v - self.basis @ (self.basis.conj().T @ v)
        return v.reshape(self.shape)

    def apply(self, Y: np.ndarray) -> np.ndarray:
        """Pi_perp Y -- data."""
        return self._project(Y)

    def apply_model(self, K: np.ndarray) -> np.ndarray:
        """Pi_perp K -- model, same projector, by construction."""
        return self._project(K)


def null_cost_db(n_clutter: float, n_signal: float) -> float:
    """-10*log10(1 - Nc/Ns): fraction of the signal subspace spent on nulling (D.1)."""
    if n_clutter >= n_signal:
        return float("inf")
    return float(-10.0 * np.log10(1.0 - n_clutter / n_signal))


def from_clutter_basis(basis: np.ndarray, shape: tuple, n_signal_modes: int) -> Whitener:
    """Orthonormalise a (possibly non-orthogonal) clutter basis and wrap it."""
    q, _ = np.linalg.qr(np.asarray(basis, dtype=complex))
    return Whitener(basis=q, shape=tuple(shape), null_cost_db=null_cost_db(q.shape[1], n_signal_modes))


def clutter_basis(grid, k_c, operator) -> np.ndarray:
    """Vectorised model responses to the k <= k_c field modes: the subspace to null."""
    raise NotBuiltYet("estimator.whiten.clutter_basis", step=2)
