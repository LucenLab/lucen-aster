"""A clutter null learned from the recording, inside the range the templates live in.

The modelled null (whiten.build_whitener) is the span of band-limited fields through the
operator. In tissue the clutter is a smooth displacement of scatterers, and the product of a
random reflectivity with a smooth field is not band-limited in the matrix: that null removes
about 1 dB of it (E12). For a fixed set of scatterers the clutter still fills only as many
directions as it has modes, and stimulus-off blocks show them. This module finds them.

Two steps.

``signal_range``
    An orthonormal basis Q of the span of every template the estimator can form: the point
    responses at the focal depth +- h for every node, which holds the point template E(x) and
    the displacement kernel dE/dz(x) at every position, and so every displaced patch. It is a
    small space (about 2 K L directions for an aperture of band limit K over a field L; 89 at
    the patch point, against 16,384 entries). Everything outside it is invisible to every
    template, so nothing is learned there: a null learned in the full space spends its
    directions on noise (a probe at 32 elements and 210 blocks: -0.4 dB of the clutter removed
    in the full space, -9.3 dB inside the range).

``learn_null``
    The blocks, projected on Q, have a covariance whose large eigenvalues are the clutter. The
    noise level is the median eigenvalue; a direction is kept when its eigenvalue stands above
    the largest a pure-noise covariance of that size would show, margin * sigma^2 *
    (1 + sqrt(d / N))^2 (the Marchenko-Pastur edge). The kept directions are the null.

What it leaves is set by the noise, not by the clutter. A direction of clutter size a is
estimated to sigma / (a sqrt(N)) per orthogonal dimension, so the clutter that comes through,
seen by any one template, is r / N of the noise power for r learned directions and N blocks,
whatever a is (tests/test_learn.py). Ten blocks per direction put it 10 dB under the noise.

What it must not see. A direction is learned as soon as its variance over the blocks stands
above sigma^2 sqrt(d / N). A response that varies from block to block is such a direction, and
a null learned on stimulus-on blocks removes the signal. Learn on stimulus-off blocks, well
after the response has decayed; spontaneous activity of that size is nulled all the same.
"""

from __future__ import annotations

import numpy as np

from .whiten import Whitener, null_cost_db

RANGE_TOL = 1e-6           # singular values below this share of the largest are not in the range
SKETCH = 320               # columns of the randomised range finder: well above any range met so far
POWER_ITERATIONS = 2
MARGIN = 1.1               # on the Marchenko-Pastur edge: how far above pure noise a direction must stand
SEED = 20261117            # the sketch is random; its seed is fixed so that Q is a function of the operator


def _families(operator) -> list:
    """[(A_tx, A_rx, weight_sum, weight_diff)]: rank-1 column families a_j b_j^T and the two
    combinations of them that are wanted. An operator with a displacement kernel (``plus`` /
    ``minus`` point operators at z +- h) gives the half sum, which is the point response to
    O(h^2), and the scaled difference, which is the kernel; a point operator gives itself."""
    if hasattr(operator, "plus") and hasattr(operator, "minus"):
        hi, lo = operator.plus, operator.minus
        two_kh = 2.0 * hi.k * float(operator.h.to("um").magnitude)      # the kernel's size relative to E, per step
        return [(hi.A_tx, hi.A_rx, 0.5, 0.5 / two_kh), (lo.A_tx, lo.A_rx, 0.5, -0.5 / two_kh)]
    return [(operator.A_tx, operator.A_rx, 1.0, None)]


class _Columns:
    """The matrix whose columns are the wanted templates, applied without being formed."""

    def __init__(self, operator):
        self.fams = _families(operator)
        self.shape = (self.fams[0][0].shape[0], self.fams[0][1].shape[0])
        self.n = self.fams[0][0].shape[1]
        self.blocks = 1 if self.fams[0][3] is None else 2
        self.n_cols = self.blocks * self.n

    def dot(self, omega: np.ndarray) -> np.ndarray:
        """(MQ, k) = M @ omega for omega (n_cols, k)."""
        out = np.zeros((self.shape[0] * self.shape[1], omega.shape[1]), dtype=complex)
        for A, B, ws, wd in self.fams:
            w = ws * omega[:self.n] if wd is None else ws * omega[:self.n] + wd * omega[self.n:]
            for c in range(omega.shape[1]):
                out[:, c] += ((A * w[None, :, c]) @ B.T).reshape(-1)
        return out

    def hdot(self, v: np.ndarray) -> np.ndarray:
        """(n_cols, k) = M^H @ v for v (MQ, k)."""
        out = np.zeros((self.n_cols, v.shape[1]), dtype=complex)
        for A, B, ws, wd in self.fams:
            V = v.T.reshape(v.shape[1], *self.shape)
            e = np.einsum("mj,kmq,qj->jk", A.conj(), V, B.conj(), optimize=True)
            out[:self.n] += ws * e
            if wd is not None:
                out[self.n:] += wd * e
        return out


def signal_range(operator, tol: float = RANGE_TOL) -> np.ndarray:
    """(MQ, d) orthonormal basis of the span of the operator's templates over its grid.

    A randomised range finder with a fixed seed (the matrix has 2 N columns of 16,384 entries
    and a range of about a hundred; it is never formed). ``tol`` cuts the singular values."""
    cols = _Columns(operator)
    k = min(SKETCH, cols.n_cols, cols.shape[0] * cols.shape[1])
    rng = np.random.default_rng(SEED)
    omega = (rng.normal(size=(cols.n_cols, k)) + 1j * rng.normal(size=(cols.n_cols, k))) / np.sqrt(2.0)
    Q0, _ = np.linalg.qr(cols.dot(omega))
    for _ in range(POWER_ITERATIONS):
        Z, _ = np.linalg.qr(cols.hdot(Q0))
        Q0, _ = np.linalg.qr(cols.dot(Z))
    U, s, _ = np.linalg.svd(cols.hdot(Q0).conj().T, full_matrices=False)       # Q0^H M
    keep = s > float(tol) * s[0]
    if keep.all() and k < min(cols.n_cols, cols.shape[0] * cols.shape[1]):
        raise ValueError(f"signal_range: all {k} sketched directions stand above {tol:g}; the range is larger "
                         f"than the sketch")
    return Q0 @ U[:, keep]


def project(blocks: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """(d, B) coefficients on Q of blocks given as columns (MQ, B) or as a stack (B, M, Q)."""
    b = np.asarray(blocks)
    cols = b if b.ndim == 2 and b.shape[0] == Q.shape[0] else b.reshape(b.shape[0], -1).T
    return Q.conj().T @ cols


def noise_edge(sigma2: float, d: int, n_blocks: int, margin: float = MARGIN) -> float:
    """The eigenvalue a covariance of ``n_blocks`` pure-noise blocks in ``d`` dimensions does not
    exceed (Marchenko-Pastur), times ``margin``."""
    return float(margin) * float(sigma2) * (1.0 + np.sqrt(d / float(n_blocks))) ** 2


def learn_null(Z: np.ndarray, Q: np.ndarray, shape: tuple, *, sigma: float | None = None,
               margin: float = MARGIN, r_max: int | None = None) -> Whitener:
    """The null spanned by the directions of ``Z`` (d, N), blocks in the basis ``Q``, whose
    variance stands above the noise. ``sigma`` is the noise per block and complex direction;
    None takes it from the median eigenvalue, which needs fewer than half the directions to be
    clutter (``r_max``, default d // 2, enforces that)."""
    Z = np.asarray(Z)
    d, n_blocks = Z.shape
    lam, V = np.linalg.eigh(Z @ Z.conj().T / float(n_blocks))
    lam, V = lam[::-1], V[:, ::-1]
    sigma2 = float(np.median(lam)) if sigma is None else float(sigma) ** 2
    r = int(np.count_nonzero(lam > noise_edge(sigma2, d, n_blocks, margin)))
    r = min(r, d // 2 if r_max is None else int(r_max))
    return Whitener(basis=Q @ V[:, :r], shape=tuple(shape), null_cost_db=null_cost_db(r, float(d)),
                    n_signal_modes=float(d), n_base_modes=r)
