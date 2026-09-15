"""Centroid and boundary precision versus the Cramer-Rao bound.

Reported separately, never combined, never called resolution. The parity
claim (C.3.1) predicts boundary precision is independent of unknown PSF
broadening; the sweep over skull.gain_lognormal_sigma is where that is
checked.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity


def empirical_std(estimates: Quantity, truth: Quantity) -> Quantity:
    """RMS position error over seeds, as a [length] Quantity."""
    e = (estimates - truth).to("um").magnitude
    from ..units import Q_
    return Q_(float(np.sqrt(np.mean(np.abs(e) ** 2))), "um")


def crb_ratio(estimates: Quantity, truth: Quantity, crb_std: Quantity) -> float:
    """empirical / CRB. Invariant 5: <= 1.10 in the noise-limited single-source regime."""
    return float((empirical_std(estimates, truth) / crb_std).to("dimensionless").magnitude)


def precision_table(results_dir) -> dict:
    """Centroid and boundary precision per operating point, from a results directory."""
    raise NotBuiltYet("metrics.precision.precision_table", step=6)
