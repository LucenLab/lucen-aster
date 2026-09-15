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


@dataclass
class PeelTrace:
    fits: list = field(default_factory=list)
    residual_snr_db: list = field(default_factory=list)
    orthogonality: list = field(default_factory=list)   # (|<K,r>|, |<dK,r>|) normalised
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
    while True:
        snr = detect.residual_snr_db(r, operator, whitener, grid, sigma)
        tr.residual_snr_db.append(snr)
        if snr <= cfg.gate_z_db:
            tr.stop_reason = "gate"
            break
        if tr.ell >= cfg.ell_max:
            tr.stop_reason = "ell_max"
            break

        evidence = {k: detect.evidence_map(r, operator, whitener, grid, sigma, k) for k in cfg.kinds}
        cand = detect.strongest_isolated(evidence, grid, w, cfg.kinds)
        f = fit.profile_likelihood(r, cand, operator, whitener, sigma)

        if cfg.split_guard:
            verdict = split_guard.check(r, f, operator, whitener, sigma, w)
            tr.guard.append(verdict)
            if not verdict.accept:
                tr.stop_reason = f"split_guard: {verdict.reason}"
                break

        K = whitener.apply_model(operator.K(f.theta))         # invariant 3: same projector as data
        dK = whitener.apply_model(operator.dK_dx(f.theta))
        r = r - K
        tr.orthogonality.append(fit.residue_orthogonality(r, K, dK))   # invariant 4, recorded
        tr.fits.append(f)

        if cfg.refit:
            thetas, r = refit.joint_refit(Y, [g.theta for g in tr.fits], operator, whitener, sigma)
            tr.fits = [
                fit.Fit(theta=t, position_std=g.position_std, loglik=g.loglik,
                        converged=g.converged, n_evaluations=g.n_evaluations)
                for t, g in zip(thetas, tr.fits)
            ]
    return tr
