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
from ..units import Q_, Quantity, db_from_amplitude_ratio
from . import detect, fit, refit, split_guard
from .whiten import Whitener, extend_with_directions, gain_directions

MAX_REJECTIONS = 5        # consecutive guard rejections before the peel stops (suppress / absorb)


@dataclass(frozen=True)
class PeelConfig:
    gate_z_db: float
    ell_max: int
    refit: bool = False
    refit_max_passes: int = 5
    split_guard: bool = True
    on_reject: str = "stop"           # stop (Algorithm 1) | suppress (mask 1.5 w, continue) | absorb
    project_accepted_gains: bool = False   # after acceptance, null the source's own gain directions
    width_nuisance: str = "none"           # none: width held | subspace: dK/dwidth a free nuisance (fit.py)
    kind_reselect: bool = False            # with refit: a feature changes kind when the joint fit says so (refit.py)
    kind_order: str = "evidence"           # evidence: the strongest peak of any kind | centroid_first: a centroid
                                           # candidate while one clears the gate (the redesign probe's staged peel;
                                           # measured, not adopted: experiments/probes/peel_order_probe.py)
    kinds: tuple = ("centroid", "boundary", "blob")
    widths: dict = field(default_factory=lambda: {"boundary": Q_(50.0, "um"), "blob": Q_(300.0, "um")})
    residue_radius_w: float = 3.0     # with the split guard off: stop if a candidate lands this close to an accepted feature


@dataclass
class PeelTrace:
    fits: list = field(default_factory=list)
    residual_snr_db: list = field(default_factory=list)
    orthogonality: list = field(default_factory=list)   # (|<K,r>|, |<dK,r>|, score) normalised
    guard: list = field(default_factory=list)
    refit_passes: list = field(default_factory=list)      # passes used by each joint refit
    refit_shifts_um: list = field(default_factory=list)   # max shift per pass, per refit
    suppressed: list = field(default_factory=list)        # (x_um, radius_um) masked after guard rejections
    null_dims: list = field(default_factory=list)         # whitener dimension after each accepted-gain projection
    kind_swaps: list = field(default_factory=list)        # (peels so far, feature index, old kind, new kind, gain)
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
    rejections = 0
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
        kinds = cfg.kinds
        if cfg.kind_order == "centroid_first" and "centroid" in cfg.kinds:
            if db_from_amplitude_ratio(float(np.max(evidence["centroid"].values))) > cfg.gate_z_db:
                kinds = ("centroid",)
        elif cfg.kind_order != "evidence":
            raise ValueError(f"unknown kind_order {cfg.kind_order!r}")
        try:
            cand = detect.strongest_isolated(evidence, grid, w, kinds, exclude=tr.suppressed or None)
        except ValueError:
            tr.stop_reason = "all peaks suppressed"
            break
        if not cand.isolated and not cfg.split_guard:
            # Without a split guard an unresolved neighbourhood is not fitted: CLEAN's failure
            # mode is fitting a weaker peak while a stronger one is ambiguous.
            tr.stop_reason = "not isolated: comparable same-kind peak within 3w (split guard off)"
            break
        f = fit.profile_likelihood(r, cand, operator, whitener, sigma, width_nuisance=cfg.width_nuisance)
        if f.degenerate or not np.isfinite(f.score):
            tr.stop_reason = "degenerate template: candidate lies inside the clutter span"
            break

        if cfg.split_guard:
            verdict = split_guard.check(r, f, [g.theta for g in tr.fits], cand.rival,
                                        operator, whitener, sigma, w)
            tr.guard.append(verdict)
            if not verdict.accept:
                rejections += 1
                x_new = float(position(f.theta).to("um").magnitude)
                if cfg.on_reject == "stop" or rejections >= MAX_REJECTIONS:
                    tr.stop_reason = (f"split_guard: {verdict.reason}" if cfg.on_reject == "stop"
                                      else f"guard: {MAX_REJECTIONS} consecutive rejections")
                    break
                if cfg.on_reject == "absorb" and verdict.broadened is not None and tr.fits:
                    # replace the neighbour by the broadened single source (a partial refit)
                    k = int(np.argmin(np.abs(tr.positions().to("um").magnitude - verdict.neighbour_x_um)))
                    r = r + fit.nulled_model(tr.fits[k], operator, whitener)
                    r = r - whitener.apply_model(operator.K(verdict.broadened.theta))
                    tr.fits[k] = verdict.broadened
                tr.suppressed.append((x_new, 1.5 * w_um))
                continue
            rejections = 0
        elif tr.ell and np.min(np.abs(tr.positions().to("um").magnitude - float(position(f.theta).to("um").magnitude))) < cfg.residue_radius_w * w_um:
            # Split guard off: a candidate this close to an accepted feature is its residue,
            # not a new primitive. Recorded, not counted -- the spec 4.3 ceiling.
            tr.stop_reason = "residue: candidate within 3w of an accepted feature (split guard off)"
            break

        K = fit.nulled_model(f, operator, whitener)           # invariant 3: same projector as data
        dK = whitener.apply_model(operator.dK_dx(f.theta))
        r = r - K
        # invariant 4, recorded: (|<K,r>|, |<dK,r>| (floored, see fit.py), score) normalised
        tr.orthogonality.append((*fit.residue_orthogonality(r, K, dK), fit.score_orthogonality(r, dK)))
        tr.fits.append(f)

        if cfg.refit:
            res = refit.joint_refit(Y, tr.fits, operator, whitener, sigma, w,
                                    max_passes=cfg.refit_max_passes, grid=grid,
                                    width_nuisance=cfg.width_nuisance,
                                    kinds=cfg.kinds if cfg.kind_reselect else None, widths=cfg.widths)
            tr.fits, r = res.fits, res.residual
            tr.kind_swaps += [(tr.ell, *s) for s in res.kind_swaps]
            tr.refit_passes.append(res.passes)
            tr.refit_shifts_um.append(res.shifts_um)

        if cfg.project_accepted_gains:
            # Null the accepted source's own gain directions AFTER its fit and refit (before
            # would annihilate dK/dx): its model-mismatch residue becomes O(eps^2). The source
            # is thereby frozen: later refits skip it (its template is degenerate in the new null).
            whitener = extend_with_directions(whitener, gain_directions(operator.K(tr.fits[-1].theta)))
            r = whitener.apply(r)
            tr.null_dims.append(whitener.n_clutter_modes)
    return tr
