"""Remount test: re-randomise skull screen and pose, keep the scene, re-peel.

A feature that moves by more than w/10 between mounts was a property of the
mount, not the scene. E7 reports decoder accuracy on held-out remounts.

In the 1-D harness a mount is a fresh screen, a fresh clutter field and fresh noise; the
pose enters as a static non-rigid displacement of the scene (``static_shift_um``, E.8
floor 3), zero unless asked for.
"""

from __future__ import annotations

import numpy as np

from ..units import Quantity, quantities


def remount(scene, cfg: dict, rng: np.random.Generator, **kwargs):
    """Forward data for ``scene`` under a fresh screen and pose draw.

    Keyword arguments (``deformation_um``, ``static_shift_um``) go to the harness assembly."""
    from experiments.forward_data import assemble    # the harness layer: needs the repo root on sys.path

    return assemble(cfg, 0, scene=scene, mount_seed=int(rng.integers(0, 2**63 - 1)), **kwargs)


@quantities(positions_a="[length]", positions_b="[length]", w="[length]")
def survives(positions_a: Quantity, positions_b: Quantity, w: Quantity) -> np.ndarray:
    """(K,) bool: feature k found within w/10 of itself on the other mount."""
    a = np.atleast_1d(positions_a.to("um").magnitude).astype(float)
    b = np.atleast_1d(positions_b.to("um").magnitude).astype(float)
    if not a.size:
        return np.zeros(0, dtype=bool)
    if not b.size:
        return np.zeros(a.size, dtype=bool)
    return np.min(np.abs(b[None, :] - a[:, None]), axis=1) <= float(w.to("um").magnitude) / 10
