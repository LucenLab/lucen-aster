"""The lock-in as a regression.

``frontend.lock_in`` is the least-squares slope of the frames against one reference (for
balanced on/off frames, mean(on) - mean(off)). That is the right estimator when everything else
in the frames is white. It is not when the tissue also moves with the heart and with breathing
by micrometres: those are a thousand times the signal, they do not average to zero over a
finite number of beats, and what is left of them after the on/off difference is larger than
the signal. They can be regressed out, entry by entry, IF their time courses are known, and
the frames themselves supply them: a bulk displacement turns the whole resting echo by a phase,
so the phase of each frame against the mean frame is the displacement, block by block.

``regress`` is ordinary least squares of time courses on a design matrix; ``design`` builds
one from the stimulus reference and nuisance courses. Frames are sums of a few fixed matrices
with time courses (tissue.frames), so the regression is done on the courses and the fitted
coefficient of each matrix follows; the white noise of the frames goes through the same
projection in closed form (``coefficient_sigma``).
"""

from __future__ import annotations

import numpy as np


def design(reference, nuisances=(), *, intercept: bool = True) -> np.ndarray:
    """(N, p) columns: 1 (the resting frame), the stimulus reference, then each nuisance course."""
    r = np.asarray(reference, dtype=float).reshape(-1)
    cols = ([np.ones(r.size)] if intercept else []) + [r] + [np.asarray(c, dtype=float).reshape(-1) for c in nuisances]
    X = np.stack(cols, axis=1)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("the design is rank deficient: a nuisance course is a combination of the others")
    return X


def regress(Z, X: np.ndarray) -> np.ndarray:
    """(p, K) least-squares coefficients of the time courses ``Z`` (N, K) on ``X`` (N, p)."""
    return np.linalg.lstsq(X, np.asarray(Z), rcond=None)[0]


def coefficient_sigma(X: np.ndarray, j: int, sigma_block: float) -> float:
    """Standard deviation, per matrix entry, of coefficient ``j`` when every frame carries white
    noise ``sigma_block``: sigma_block * sqrt([(X^T X)^-1]_jj). For a balanced 0/1 reference with
    an intercept this is 2 sigma_block / sqrt(N)."""
    return float(sigma_block) * float(np.sqrt(np.linalg.inv(X.T @ X)[j, j]))


def residuals(Z, X: np.ndarray) -> np.ndarray:
    """(N, K) what the regression leaves of each time course."""
    Z = np.asarray(Z)
    return Z - X @ regress(Z, X)


def bulk_course(mean_frame: np.ndarray, frames_inner: np.ndarray) -> np.ndarray:
    """(N,) the phase of each frame against the mean frame, <mean, frame_b>, in radians: the
    bulk displacement along the line of sight, block by block, in units of 1 / (2 k cos) and
    with its sign reversed. ``frames_inner`` are those inner products."""
    return np.angle(np.asarray(frames_inner) / np.vdot(mean_frame, mean_frame))
