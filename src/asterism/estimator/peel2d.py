"""Algorithm 1 on a patch, stage 1: recursive p=1 peeling of centroids in the plane.

The driver of estimator/peel.py with the 2-D detection and fit behind it:

    r <- whitened residual
    while SNR(r) > z_gate and ell < ell_max:
        detect the single strongest isolated centroid in r        (detect2d: ranking + re-scoring)
        fit (x, y) by profile likelihood, amplitude profiled out   (fit2d)
        M <- M + {theta}; r <- r - Pi_perp K(theta)

and the same two structural contracts (spec 4.2): the subtracted model goes through the SAME
whitener as the data, and residue orthogonality is recorded on every acceptance.

The evidence map is computed once per pass; the gate reads its largest re-scored peak, which
is what ``detect2d.residual_snr_db`` returns.

It takes the 1-D ``PeelConfig``. What stage 1 does not carry is refused, not ignored: the
split guard (its "one broadened source" needs a blob in the plane), the joint refit, the
accepted-gain projection and every kind but the centroid raise ``NotImplementedError``. With
the guard off the 1-D residue rule applies: a candidate within ``residue_radius_w`` w of an
accepted feature is that feature's residue and stops the peel.

On a one-row grid with a collinear aperture this is peel.peel for centroids: the same
decisions in the same order (tests/test_operator2d.py compares the positions).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..forward.primitives2d import position
from ..units import Q_, Quantity, db_from_amplitude_ratio
from . import detect2d, fit2d
from .peel import PeelConfig
from .whiten import Whitener


@dataclass
class PeelTrace2D:
    fits: list = field(default_factory=list)
    residual_snr_db: list = field(default_factory=list)
    orthogonality: list = field(default_factory=list)   # (|<K,r>|, worst |<dK,r>|, worst score) normalised
    stop_reason: str = ""

    @property
    def ell(self) -> int:
        return len(self.fits)

    def positions(self) -> Quantity:
        """(K, 2) [length], in peel order."""
        if not self.fits:
            return Q_(np.zeros((0, 2)), "um")
        return Q_(np.stack([position(f.theta).magnitude for f in self.fits], axis=0), "um")


def _check_config(cfg: PeelConfig) -> None:
    if tuple(cfg.kinds) != ("centroid",):
        raise NotImplementedError(f"peel2d: kinds {tuple(cfg.kinds)}; two-dimensional peeling holds centroids only (stage 1)")
    for flag in ("split_guard", "refit", "project_accepted_gains"):
        if getattr(cfg, flag):
            raise NotImplementedError(f"peel2d: {flag} is not carried to two dimensions yet (stage 1)")


def peel(Y: np.ndarray, operator, whitener: Whitener, grid: Quantity, sigma: float, w: Quantity,
         cfg: PeelConfig) -> PeelTrace2D:
    _check_config(cfg)
    tr = PeelTrace2D()
    r = whitener.apply(Y)
    w_um = float(w.to("um").magnitude)
    while True:
        em = detect2d.evidence_map(r, operator, whitener, grid, sigma, "centroid")
        snr = float(db_from_amplitude_ratio(em.peak)) if em.peak > 0 else -np.inf
        tr.residual_snr_db.append(snr)
        if snr <= cfg.gate_z_db:
            tr.stop_reason = "gate"
            break
        if tr.ell >= cfg.ell_max:
            tr.stop_reason = "ell_max"
            break

        try:
            cand = detect2d.strongest_isolated({"centroid": em}, grid, w, ("centroid",))
        except ValueError:
            tr.stop_reason = "all peaks suppressed"
            break
        if not cand.isolated:
            # Without a split guard an unresolved neighbourhood is not fitted (peel.py).
            tr.stop_reason = "not isolated: comparable same-kind peak within 3w (split guard off)"
            break
        f = fit2d.profile_likelihood(r, cand, operator, whitener, sigma)
        if f.degenerate or not np.isfinite(f.score):
            tr.stop_reason = "degenerate template: candidate lies inside the clutter span"
            break

        if tr.ell:
            p = position(f.theta).to("um").magnitude
            done = tr.positions().to("um").magnitude
            if np.min(np.hypot(done[:, 0] - p[0], done[:, 1] - p[1])) < cfg.residue_radius_w * w_um:
                # A candidate this close to an accepted feature is its residue, not a new
                # primitive. Recorded, not counted -- the spec 4.3 ceiling.
                tr.stop_reason = "residue: candidate within 3w of an accepted feature (split guard off)"
                break

        K = fit2d.nulled_model(f, operator, whitener)             # invariant 3: same projector as data
        dKs = fit2d.nulled_derivatives(f.theta, operator, whitener)
        r = r - K
        tr.orthogonality.append((*fit2d.residue_orthogonality(r, K, dKs), fit2d.score_orthogonality(r, dKs)))
        tr.fits.append(f)
    return tr
