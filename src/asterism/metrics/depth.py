"""ell_realised: consecutive correctly-localised peels before the first miss.

"Correct" means within w/10 of a ground-truth position not already claimed
(spec 5, E3). This is the measured quantity of the central experiment: it
is what gets regressed against rho_agg to produce the dB-per-octave that is
compared with 12.04 (and with 6.02, the SRF-independent branch).
"""

from __future__ import annotations

import numpy as np

from ..constants import CORRECT_PEEL_TOLERANCE
from ..units import Quantity, quantities


@quantities(estimated="[length]", truth="[length]", w="[length]")
def ell_realised(
    estimated: Quantity, truth: Quantity, w: Quantity, tol: float = CORRECT_PEEL_TOLERANCE
) -> int:
    """``estimated`` in peel order; ``truth`` in any order."""
    est = np.atleast_1d(estimated.to("um").magnitude)
    tru = np.atleast_1d(truth.to("um").magnitude)
    radius = tol * w.to("um").magnitude
    claimed = np.zeros(tru.size, dtype=bool)
    n = 0
    for x in est:
        if claimed.all():
            break
        d = np.abs(tru - x)
        d[claimed] = np.inf
        j = int(np.argmin(d))
        if d[j] <= radius:
            claimed[j] = True
            n += 1
        else:
            break
    return n


@quantities(estimated="[length]", truth="[length]", w="[length]")
def deepest_level(
    estimated: Quantity, truth: Quantity, levels: np.ndarray, w: Quantity,
    tol: float = CORRECT_PEEL_TOLERANCE,
) -> int:
    """Highest ground-truth level among the first ell_realised correct peels (-1 if none)."""
    n = ell_realised(estimated, truth, w, tol)
    if n == 0:
        return -1
    est = np.atleast_1d(estimated.to("um").magnitude)[:n]
    tru = np.atleast_1d(truth.to("um").magnitude)
    hit = [int(np.argmin(np.abs(tru - x))) for x in est]
    return int(np.max(np.asarray(levels)[hit]))
