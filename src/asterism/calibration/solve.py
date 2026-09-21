"""Per-patch gain solve from the pilot pairs (Algorithm 1 line 2).

The differenced pilot block D = (pilot on) - (pilot off), averaged over a
patch's visits, is a known primitive through the unknown screen:

    D ~= d * diag(g_tx) K_raw(x_p) diag(g_rx) + noise = d * K_raw o (g_tx g_rx^T)

with K_raw the ungained model of a unit centroid at the pilot position (every
entry of a steering outer product is non-zero). The least-squares rank-1 fit
of D / (d K_raw) is its leading singular pair -- no alternating solve. The
gauge (c g_tx, g_rx / c) leaves every model matrix and the clutter null
unchanged, so nothing downstream depends on how it is fixed; here the two
factors carry equal norm and g_tx[0] is made real for reporting.

Error law (first-order LS on a rank-1 block with white noise, confirmed by
test_calibration at 64 and 128 elements to 3 %): the relative model error is
eps_K = sqrt(M + Q) / rho_pilot per patch -- constant 1.0, not the 0.65 of the
one-draw design review -- so the 1e-5 that the null needs takes ~124 dB per
patch against 58.8 dB at the design point (docs/PLAN.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..forward.primitives import Centroid
from ..forward.skull import GainField
from ..units import Q_


@dataclass(frozen=True)
class GainSolve:
    g_tx: np.ndarray            # (M,) complex
    g_rx: np.ndarray            # (Q,) complex
    K_hat: np.ndarray           # d * K_raw o (g_tx g_rx^T): the fitted pilot block
    residual_rel: float         # ||D - K_hat||_F / ||D||_F
    singular_ratio: float       # s2 / s1 of the ratio matrix: 0 for a clean rank-1 block


def solve_gains(D: np.ndarray, amplitude: complex, K_raw: np.ndarray) -> GainSolve:
    """Rank-1 LS fit of D / (amplitude K_raw); returns the gain pair and the fitted block."""
    D = np.asarray(D, dtype=complex)
    if np.any(K_raw == 0):
        raise ValueError("solve_gains: K_raw has zero entries; a steering outer product never does")
    G = D / (amplitude * K_raw)
    U, s, Vh = np.linalg.svd(G, full_matrices=False)
    root = np.sqrt(s[0])
    g_tx, g_rx = U[:, 0] * root, Vh[0] * root          # G_ij = s U_i0 Vh_0j: Vh is already V^H
    phase = np.exp(-1j * np.angle(g_tx[0])) if g_tx[0] != 0 else 1.0
    g_tx, g_rx = g_tx * phase, g_rx / phase
    K_hat = amplitude * K_raw * np.outer(g_tx, g_rx)
    nD = np.linalg.norm(D)
    return GainSolve(g_tx, g_rx, K_hat, float(np.linalg.norm(D - K_hat) / nD) if nD > 0 else float("nan"),
                     float(s[1] / s[0]) if s.size > 1 and s[0] > 0 else 0.0)


def solve_operator(D_patches, positions_um, amplitude: complex, operator_raw) -> tuple:
    """Solve every patch and assemble the estimator's screen.

    ``D_patches``: one differenced pilot block per patch; ``positions_um``: the pilot
    position per patch; ``operator_raw``: the ungained operator. Returns
    (gains, solves): ``gains`` is a (g_tx, g_rx) pair for one patch or a
    :class:`GainField` (cubic in x) for several.
    """
    solves = []
    for D, x in zip(D_patches, np.atleast_1d(positions_um)):
        K_raw = operator_raw.K(Centroid(Q_(float(x), "um"), 1.0 + 0j, -1))
        solves.append(solve_gains(D, amplitude, K_raw))
    if len(solves) == 1:
        return (solves[0].g_tx, solves[0].g_rx), solves
    field = GainField.from_samples(np.atleast_1d(positions_um), np.stack([s.g_tx for s in solves]),
                                   np.stack([s.g_rx for s in solves]))
    return field, solves


def predicted_eps_k(n_elements: int, rho_pilot_db: float, constant: float = 1.0) -> float:
    """eps_K = constant sqrt(2M) / rho_pilot (amplitude ratio); constant 1.0 for white noise."""
    return float(constant * np.sqrt(2.0 * n_elements) / 10 ** (rho_pilot_db / 20.0))
