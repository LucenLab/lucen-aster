"""A whitener that nulls nothing.

Detection, fit and peel take a :class:`asterism.estimator.whiten.Whitener` and apply it to data
and model alike. Where no clutter model exists yet -- a source in depth (forward/operator_xz.py:
clutter in a volume is an open modelling question) -- the same code must still run, on the
identity. An empty basis is that identity: ``apply`` and ``apply_model`` return their argument,
the coefficient table of detect2d has no column, and the null cost is 0 dB.
"""

from __future__ import annotations

import numpy as np

from .whiten import Whitener


def no_null(shape: tuple) -> Whitener:
    """The identity as a Whitener for (M, Q) matrices: no clutter column, nothing projected."""
    M, Q = (int(v) for v in shape)
    return Whitener(basis=np.zeros((M * Q, 0), dtype=complex), shape=(M, Q), null_cost_db=0.0,
                    n_signal_modes=0.0, n_base_modes=0)
