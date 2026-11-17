"""ell_realised in the plane: consecutive correctly-localised peels before the first miss.

The 1-D definition (metrics/depth.py, spec 5) with the Euclidean distance: a peel is correct
if it lies within w/10 of a ground-truth position not already claimed. For collinear points
the two definitions coincide.
"""

from __future__ import annotations

import numpy as np

from ..constants import CORRECT_PEEL_TOLERANCE
from ..units import Quantity, quantities


def _xy(q: Quantity) -> np.ndarray:
    return np.asarray(q.to("um").magnitude, dtype=float).reshape(-1, 2)


@quantities(estimated="[length]", truth="[length]", w="[length]")
def ell_realised(estimated: Quantity, truth: Quantity, w: Quantity, tol: float = CORRECT_PEEL_TOLERANCE) -> int:
    """``estimated`` (K, 2) in peel order; ``truth`` (T, 2) in any order."""
    est, tru = _xy(estimated), _xy(truth)
    radius = tol * w.to("um").magnitude
    claimed = np.zeros(tru.shape[0], dtype=bool)
    n = 0
    for p in est:
        if claimed.all():
            break
        d = np.hypot(tru[:, 0] - p[0], tru[:, 1] - p[1])
        d[claimed] = np.inf
        j = int(np.argmin(d))
        if d[j] <= radius:
            claimed[j] = True
            n += 1
        else:
            break
    return n


@quantities(estimated="[length]", truth="[length]", w="[length]")
def deepest_level(estimated: Quantity, truth: Quantity, levels: np.ndarray, w: Quantity,
                  tol: float = CORRECT_PEEL_TOLERANCE) -> int:
    """Highest ground-truth level among the first ell_realised correct peels (-1 if none)."""
    n = ell_realised(estimated, truth, w, tol)
    if n == 0:
        return -1
    est, tru = _xy(estimated)[:n], _xy(truth)
    hit = [int(np.argmin(np.hypot(tru[:, 0] - p[0], tru[:, 1] - p[1]))) for p in est]
    return int(np.max(np.asarray(levels)[hit]))
