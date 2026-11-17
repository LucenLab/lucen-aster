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
from functools import cached_property

import numpy as np

from .. import NotBuiltYet


@dataclass(frozen=True)
class Whitener:
    basis: np.ndarray            # (N, Nc) orthonormal columns spanning clutter, N = M*Q
    shape: tuple                 # (M, Q) of the matrices it acts on
    null_cost_db: float
    n_signal_modes: float = 0.0  # 1-D mode count used for the null-cost formula
    n_base_modes: int = -1       # clutter modes before any extension (-1: unextended)

    @property
    def n_clutter_modes(self) -> int:
        return int(self.basis.shape[1])

    @cached_property
    def _basis_conj(self) -> np.ndarray:
        # conj() of a 16384 x 529 basis is a 138 MB copy; taken once, not per projection
        # (it was 35 % of a peel). Same layout as the per-call copy: results are bitwise equal.
        return self.basis.conj()

    @property
    def basis_H(self) -> np.ndarray:
        """B^H as a view of the cached conjugate: use this, never ``basis.conj().T``."""
        return self._basis_conj.T

    def _project(self, A: np.ndarray) -> np.ndarray:
        v = A.reshape(-1)
        v = v - self.basis @ (self.basis_H @ v)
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


RANK_TOL = 1e-10


def orthonormal_span(cols: np.ndarray) -> np.ndarray:
    """Orthonormal basis of span(cols) by SVD with rank truncation.

    QR is NOT safe here: a rank-deficient input (the leak directions below are
    dependent on the clutter span) would hand back arbitrary completion
    directions and null random parts of the signal.
    """
    u, s, _ = np.linalg.svd(np.asarray(cols, dtype=complex), full_matrices=False)
    keep = s > RANK_TOL * s[0] if s.size else np.zeros(0, dtype=bool)
    return u[:, keep]


def from_clutter_basis(basis: np.ndarray, shape: tuple, n_signal_modes: float) -> Whitener:
    """Orthonormalise a (possibly non-orthogonal, possibly rank-deficient) clutter basis."""
    q = orthonormal_span(basis)
    return Whitener(basis=q, shape=tuple(shape), null_cost_db=null_cost_db(q.shape[1], n_signal_modes),
                    n_signal_modes=float(n_signal_modes), n_base_modes=int(q.shape[1]))


def gain_directions(K: np.ndarray) -> np.ndarray:
    """(M*Q, M+Q) columns: row i of K in its own row (e_i e_i^T K) and column j of K in
    its own column (K e_j e_j^T). They span the first-order effect of ANY per-element gain
    error on K: diag(e) K + K diag(e') = sum_i e_i (e_i e_i^T K) + sum_j e'_j (K e_j e_j^T).
    """
    M, Q = K.shape
    cols = np.zeros((M * Q, M + Q), dtype=complex)
    for i in range(M):
        cols[i * Q:(i + 1) * Q, i] = K[i, :]
    for j in range(Q):
        cols[j::Q, M + j] = K[:, j]
    return cols


def _orthonormal_increment(B: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the part of span(cols) outside span(B): project the new columns
    off B (twice, for exact re-orthogonalisation), then a rank-revealing pivoted QR keeps
    the independent directions (a full SVD of [B, cols] costs 10-40 s at N = 16384; a Gram
    eigenproblem is not numerically safe when the singular values span many orders)."""
    from scipy.linalg import qr

    C = np.asarray(cols, dtype=complex)
    BH = B.conj().T
    C = C - B @ (BH @ C)
    C = C - B @ (BH @ C)
    if C.shape[1] == 0:
        return np.zeros((B.shape[0], 0), dtype=complex)
    Q, R, _ = qr(C, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    if d.size == 0 or d[0] == 0:
        return np.zeros((B.shape[0], 0), dtype=complex)
    r = int(np.sum(d > RANK_TOL * d[0]))
    U = Q[:, :r]
    U = U - B @ (BH @ U)                               # restore orthogonality to B after truncation
    U /= np.linalg.norm(U, axis=0)[None, :]
    return U


def extend_with_directions(W: Whitener, cols: np.ndarray) -> Whitener:
    """A whitener whose null also contains span(cols). The base mode count is kept."""
    U = _orthonormal_increment(W.basis, cols)
    basis = np.concatenate([W.basis, U], axis=1)
    return Whitener(basis=basis, shape=W.shape, null_cost_db=null_cost_db(basis.shape[1], W.n_signal_modes),
                    n_signal_modes=W.n_signal_modes,
                    n_base_modes=W.n_base_modes if W.n_base_modes >= 0 else W.n_clutter_modes)


def extend_with_leak(W: Whitener, Y: np.ndarray, iterations: int = 1) -> Whitener:
    """Null the leak of the clutter through a mis-calibrated screen, order by order.

    Y_c_hat = B (B^H Y) is the data's own clutter estimate. With the estimator's gains
    off by (1 + eps e), the clutter that survives its null is
    -eps Pi_perp [diag(e) Y_c + Y_c diag(e')] + O(eps^2), which lies in
    span(gain_directions(Y_c_hat)) for ANY e, e' -- no eps, no pilots. A second
    iteration (Y_c_hat re-estimated with the extended basis) removes the O(eps^2)
    term; a third buys nothing and starts to cost signal. Measured on a 72 dB source
    at eps = 1.9e-3: leak 65 -> 9 -> -9 dB (noise-only map peak 7 dB), signal cost
    0.14 / 0.25 dB; at eps = 1e-2: 79 -> 37 -> 20 dB.
    """
    for _ in range(int(iterations)):
        v = np.asarray(Y).reshape(-1)
        Yc = (W.basis @ (W.basis_H @ v)).reshape(W.shape)
        W = extend_with_directions(W, gain_directions(Yc))
    return W


def clutter_basis(grid, k_c, operator, period_factor: float = 1.0) -> np.ndarray:
    """(M*Q, 2J+1) vectorised responses of the k <= k_c modes through the operator's
    quadrature -- the same path the clutter data takes, so the null is exact.
    ``grid`` must be the operator's own grid (asserted): a field synthesised on
    any other grid is not in this span. ``period_factor`` > 1 takes the modes of a domain
    that many ROI lengths long (forward.clutter.band_modes): about that many times more
    columns, for clutter that is not periodic over the ROI.
    """
    from ..forward.clutter import band_modes

    g = np.asarray(grid.to("um").magnitude, dtype=float).reshape(-1)
    if g.shape != operator.grid.shape or not np.allclose(g, operator.grid, rtol=0, atol=1e-6):
        raise ValueError("clutter_basis: grid must be the operator's quadrature grid")
    modes = band_modes(grid, k_c, period_factor)
    return np.stack([operator.response(m).reshape(-1) for m in modes], axis=1)


def build_whitener(operator, k_c, k_max, period_factor: float = 1.0) -> Whitener:
    """Whitener for ``operator`` nulling k <= k_c; null cost from the 1-D mode counts
    2 k_c L / 2 k_max L (the formula; the measured per-primitive loss is larger)."""
    from ..forward.clutter import mode_count_1d
    from ..units import Q_

    grid = Q_(operator.grid, "um")
    length = Q_(operator.n_nodes * operator.dx, "um")
    basis = clutter_basis(grid, k_c, operator, period_factor)
    return from_clutter_basis(basis, operator.shape, n_signal_modes=mode_count_1d(k_max, length))
