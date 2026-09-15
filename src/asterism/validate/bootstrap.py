"""Null-calibrated bootstrap: per-feature survival probability against K=0 nulls."""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet


def survival(Y: np.ndarray, thetas: list, operator, whitener, sigma: float,
             n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(K,) probability each feature is re-found under resampling, calibrated on nulls."""
    raise NotBuiltYet("validate.bootstrap.survival", step=5)
