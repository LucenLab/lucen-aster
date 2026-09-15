"""Remount test: re-randomise skull screen and pose, keep the scene, re-peel.

A feature that moves by more than w/10 between mounts was a property of the
mount, not the scene. E7 reports decoder accuracy on held-out remounts.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities


def remount(scene, cfg: dict, rng: np.random.Generator):
    """Forward data for ``scene`` under a fresh screen and pose draw."""
    raise NotBuiltYet("validate.remount.remount", step=5)


@quantities(w="[length]")
def survives(positions_a: Quantity, positions_b: Quantity, w: Quantity) -> np.ndarray:
    """(K,) bool: feature k found within w/10 of itself on the other mount."""
    raise NotBuiltYet("validate.remount.survives", step=5)
