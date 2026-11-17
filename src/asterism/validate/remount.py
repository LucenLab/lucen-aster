"""Remount test: re-randomise skull screen and pose, keep the scene, re-peel.

A feature that moves by more than w/10 between mounts was a property of the
mount, not the scene. E7 reports decoder accuracy on held-out remounts.

In the 1-D harness a mount is a fresh screen, a fresh clutter field and fresh noise; the
pose enters as a static non-rigid displacement of the scene (``static_shift_um``, E.8
floor 3), zero unless asked for, and (0.4.0) as a rigid lateral offset of the whole scene
against the array (``pose_shift_um``): the array never goes back on the head where it was.

A rigid offset is not a property of the scene, so it is taken out before features are
compared: :func:`register` finds it from the two feature lists themselves (no fiducials),
:func:`register_basis` from the data of the new mount and the map's templates (no peel).
Neither is told the offset. What registration cannot remove is the non-rigid part.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from ..units import Q_, Quantity, quantities


def remount(scene, cfg: dict, rng: np.random.Generator, **kwargs):
    """Forward data for ``scene`` under a fresh screen and pose draw.

    Keyword arguments (``deformation_um``, ``static_shift_um``, ``pose_shift_um``) go to the
    harness assembly."""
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


@quantities(positions_a="[length]", positions_b="[length]", w="[length]", max_shift="[length]")
def register(positions_a: Quantity, positions_b: Quantity, w: Quantity, max_shift: Quantity,
             std_a: Quantity | None = None) -> Quantity:
    """The rigid offset d (b = a + d) between two feature lists, from the lists alone.

    Candidates are the pairwise differences within ``max_shift``; the winner brings the most
    features of ``a`` within w/10 of a feature of ``b`` (ties: the smallest |d|), and is then
    refined over the pairs it matched: to their median difference, or, given the position
    standard deviations ``std_a`` of the features of ``a``, to their inverse-variance weighted
    mean (a 2 um centroid then outweighs a 30 um edge, as it should). Zero when nothing can be
    matched."""
    a = np.atleast_1d(positions_a.to("um").magnitude).astype(float)
    b = np.atleast_1d(positions_b.to("um").magnitude).astype(float)
    tol, lim = float(w.to("um").magnitude) / 10, float(max_shift.to("um").magnitude)
    if not a.size or not b.size:
        return Q_(0.0, "um")
    diffs = (b[None, :] - a[:, None]).reshape(-1)
    cands = np.concatenate([[0.0], diffs[np.abs(diffs) <= lim]])

    def matched(d: float) -> np.ndarray:
        """Per feature of a: the difference to its nearest partner in b, nan if beyond w/10."""
        delta = b[None, :] - (a[:, None] + d)
        j = np.argmin(np.abs(delta), axis=1)
        near = delta[np.arange(a.size), j]
        return np.where(np.abs(near) <= tol, near + d, np.nan)

    counts = np.array([np.sum(np.isfinite(matched(d))) for d in cands])
    best = cands[counts == counts.max()]
    d0 = float(best[np.argmin(np.abs(best))])
    pairs = matched(d0)
    ok = np.isfinite(pairs)
    if not ok.any():
        return Q_(0.0, "um")
    if std_a is None:
        return Q_(float(np.median(pairs[ok])), "um")
    s = np.atleast_1d(std_a.to("um").magnitude).astype(float)
    wgt = np.where(ok & np.isfinite(s) & (s > 0), 1.0 / np.maximum(s, 1e-12) ** 2, 0.0)
    if not wgt.any():
        return Q_(float(np.median(pairs[ok])), "um")
    return Q_(float(np.sum(wgt * np.where(ok, pairs, 0.0)) / np.sum(wgt)), "um")


@quantities(w="[length]", max_shift="[length]")
def register_basis(Y: np.ndarray, thetas: list, operator, whitener, w: Quantity, max_shift: Quantity) -> Quantity:
    """The rigid offset of a new mount against the map, from the mount's data and the map's
    templates: the shift of ALL mapped features together that lets their nulled templates
    explain the most energy of ``Y``. A scan in steps of w/20 over +-``max_shift``, then a
    bounded refinement around the best step. No peel of the new mount is needed, which is what
    a decoder has: a basis, and data."""
    from ..estimator.decode import basis_from_features
    from ..forward.motion import shifted

    if not thetas:
        return Q_(0.0, "um")
    y = whitener.apply(np.asarray(Y)).reshape(-1)
    lim, step = float(max_shift.to("um").magnitude), float(w.to("um").magnitude) / 20

    def explained(d: float) -> float:
        Phi = basis_from_features([shifted(t, float(d)) for t in thetas], operator, whitener)
        q, _ = np.linalg.qr(Phi)
        return float(np.linalg.norm(q.conj().T @ y) ** 2)

    scan = np.arange(-lim, lim + step / 2, step)
    d0 = float(scan[int(np.argmax([explained(d) for d in scan]))])
    res = minimize_scalar(lambda d: -explained(d), bounds=(d0 - step, d0 + step), method="bounded",
                          options={"xatol": 1e-2})
    return Q_(float(res.x), "um")
