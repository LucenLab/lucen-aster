"""K = 0 scenes: what the peel finds when there is nothing to find (E6).

The measured rate at the operating gate is the number the gate must be set
against; gate_z_db in configs/base.yaml is a placeholder until E6 runs.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet


def false_feature_rate(cfg: dict, gate_z_db: float, n_scenes: int, rng: np.random.Generator) -> dict:
    """{"rate": features per scene, "ci95": (lo, hi), "n_scenes": n}."""
    raise NotBuiltYet("validate.falsealarm.false_feature_rate", step=5)
