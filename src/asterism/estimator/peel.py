"""Algorithm 1 driver: Asterism, recursive p=1 peeling.

    r <- whitened residual; ell <- 0; M <- {}
    while SNR(r) > z_gate and ell < ell_max:
        detect the single strongest isolated feature in r
        fit p=1 by profile likelihood, projecting out amplitude / width / operator nuisance
        split guard: stop if one broadened source beats two
        M <- M + {theta}; r <- r - Pi_perp K(theta); ell <- ell + 1
        (refit switch) re-estimate M jointly against the original data

Two contracts the driver enforces structurally (spec 4.2): the subtracted
model goes through the SAME whitener as the data, and residue orthogonality
is measured on every acceptance and recorded in the trace. The driver is
real; the steps it calls are built in order (spec 8).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..forward.primitives import position
from ..units import Q_, Quantity
from . import detect, fit, refit, split_guard
from .whiten import Whitener


@dataclass(frozen=True)
class PeelConfig:
    gate_z_db: float
    ell_max: int
    refit: bool = False
    split_guard: bool = True
    kinds: tuple = ("centroid", "boundary", "blob")
    widths: dict = field(default_factory=lambda: {"boundary": Q_(50.0, "um"), "blob": Q_(300.0, "um")})
    residue_radius_w: float = 3.0     # with the split guard off: stop if a candidate lands this close to an accepted feature


@dataclass
class PeelTrace:
    fits: list = field(default_factory=list)
    residual_snr_db: list = field(default_factory=list)
    orthogonality: list = field(default_factory=list)   # (|<K,r>|, |<dK,r>|, score) normalised
    guard: list = field(default_factory=list)
    stop_reason: str = ""

    @property
    def ell(self) -> int:
        return len(self.fits)

    def positions(self) -> Quantity:
        return Q_(np.array([position(f.theta).to("um").magnitude for f in self.fits]), "um")


def peel(
    Y: np.ndarray,
    operator,
    whitener: Whitener,
    grid: Quantity,
    sigma: float,
    w: Quantity,
    cfg: PeelConfig,
) -> PeelTrace:
    tr = PeelTrace()
    r = whitener.apply(Y)
    w_um = float(w.to("um").magnitude)
    while True:
        snr = detect.residual_snr_db(r, operator, whitener, grid, sigma, kinds=cfg.kinds, widths=cfg.widths)
        tr.residual_snr_db.append(snr)
        if snr <= cfg.gate_z_db:
            tr.stop_reason = "gate"
            break
        if tr.ell >= cfg.ell_max:
            tr.stop_reason = "ell_max"
            break

        evidence = {k: detect.evidence_map(r, operator, whitener, grid, sigma, k, cfg.widths.get(k))
                    for k in cfg.kinds}
        cand = detect.strongest_isolated(evidence, grid, w, cfg.kinds)
        if not cand.isolated and not cfg.split_guard:
            # Without a split guard (step 4) an unresolved neighbourhood is not fitted:
            # CLEAN's failure mode is fitting a weaker peak while a stronger one is ambiguous.
            tr.stop_reason = "not isolated: comparable same-kind peak within 3w (split guard not built)"
            break
        f = fit.profile_likelihood(r, cand, operator, whitener, sigma)
        if f.degenerate or not np.isfinite(f.score):
            tr.stop_reason = "degenerate template: candidate lies inside the clutter span"
            break

        if cfg.split_guard:
            verdict = split_guard.check(r, f, operator, whitener, sigma, w)
            tr.guard.append(verdict)
            if not verdict.accept:
                tr.stop_reason = f"split_guard: {verdict.reason}"
                break
        elif tr.ell and np.min(np.abs(tr.positions().to("um").magnitude - float(position(f.theta).to("um").magnitude))) < cfg.residue_radius_w * w_um:
            # No split guard yet (step 4): a candidate this close to an accepted feature is
            # its residue, not a new primitive. Recorded, not counted -- the spec 4.3 ceiling.
            tr.stop_reason = "residue: candidate within 3w of an accepted feature (split guard not built)"
            break

        K = whitener.apply_model(operator.K(f.theta))         # invariant 3: same projector as data
        dK = whitener.apply_model(operator.dK_dx(f.theta))
        r = r - K
        # invariant 4, recorded: (|<K,r>|, |<dK,r>| (floored, see fit.py), score) normalised
        tr.orthogonality.append((*fit.residue_orthogonality(r, K, dK), fit.score_orthogonality(r, dK)))
        tr.fits.append(f)

        if cfg.refit:
            thetas, r = refit.joint_refit(Y, [g.theta for g in tr.fits], operator, whitener, sigma)
            tr.fits = [
                fit.Fit(theta=t, position_std=g.position_std, loglik=g.loglik,
                        converged=g.converged, n_evaluations=g.n_evaluations)
                for t, g in zip(thetas, tr.fits)
            ]
    return tr
