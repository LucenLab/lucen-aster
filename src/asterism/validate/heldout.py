"""Predict held-out physical channels from the accepted feature set."""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet


def split_channels(n_elements: int, fraction: float, rng: np.random.Generator) -> tuple:
    """(train_idx, heldout_idx) over receive elements."""
    raise NotBuiltYet("validate.heldout.split_channels", step=5)


def prediction_error(Y: np.ndarray, thetas: list, operator, whitener, heldout_idx) -> float:
    """Normalised residual on the held-out columns after fitting on the rest."""
    raise NotBuiltYet("validate.heldout.prediction_error", step=5)
