"""One-broadened-source vs two-source test (Algorithm 1 line 7).

The failure mode this guards against is CLEAN-style false splitting: the
residue of an already-peeled primitive, or a blob wider than its template, is
re-detected as a second source next to the first. Two triggers:

  1. an accepted feature theta_a lies within 3 w of the new candidate;
  2. the candidate was flagged not isolated -- a comparable same-kind peak in
     the 1.5-3 w annulus with no accepted feature nearby -- and the rival is
     fitted first to play theta_a.

With theta_a put back into the residual (r_a = r + Pi_perp K(theta_a)):

  A  one broadened source:  J_A = max{ exact kind of theta_a with x free,
                                       Blob (or Boundary) with x AND width free }
  B  two sources, B ⊃ A:    J_B = max over theta_a's parameters of the
                             two-template projection energy with the new
                             source fixed at its fitted position

J is the log-likelihood gain |<t, r>|^2 / (||t||^2 sigma^2) for circular
complex Gaussian noise (LL = -||r||^2 / sigma^2; a fitted complex amplitude
gains Exp(1) under noise, i.e. 1/2 per real parameter). B has three more real
parameters than A (x_new, Re A_new, Im A_new), so the BIC penalty is
1.5 ln(2 (MQ - Nc)) ~ 15.6, about 11.6 dB of amplitude SNR -- below the
14 dB gate, which therefore stays binding. The exact-kind branch of A is
mandatory: a dx-wide grid Blob is -45 dB from a centroid after the null, so
without it every accepted centroid would be "split" at high SNR.

The verdict carries llr and penalty so E5 / E6 can re-threshold offline, and
the broadened single-source fit so the peel can ``absorb`` it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..forward.primitives import Blob, Boundary, Centroid, kind_of, position, width_of
from ..units import Q_, Quantity
from . import fit as fitmod
from .detect import Candidate

PENALTY_PARAMS = 3          # x_new, Re A_new, Im A_new
NEIGHBOUR_W = 3.0           # trigger 1 radius
RESIDUE_W = 1.5             # closer than this to theta_a: "residue", else "split"


@dataclass(frozen=True)
class GuardVerdict:
    accept: bool
    llr: float                     # J_B - J_A (log-likelihood units)
    penalty: float
    reason: str                    # isolated | second source | residue | split | unresolved rival
    neighbour_x_um: float | None = None
    broadened_width_um: float | None = None
    broadened: object = None       # the winning single-source Fit (model A), for ``absorb``
    j_a: float = 0.0
    j_b: float = 0.0


def penalty_for(shape: tuple, n_clutter: int, n_params: int = PENALTY_PARAMS) -> float:
    n_real = 2 * (shape[0] * shape[1] - n_clutter)
    return 0.5 * n_params * float(np.log(n_real))


def _proj2(t_a: np.ndarray, t_n: np.ndarray, r: np.ndarray) -> float:
    """Energy of r captured by span{t_a, t_n}: r^H Phi (Phi^H Phi)^-1 Phi^H r."""
    Phi = np.stack([t_a, t_n], axis=1)
    G = Phi.conj().T @ Phi
    b = Phi.conj().T @ r
    try:
        return float(np.real(np.vdot(b, np.linalg.solve(G, b))))
    except np.linalg.LinAlgError:
        return float(abs(np.vdot(t_a, r)) ** 2 / max(np.real(np.vdot(t_a, t_a)), 1e-300))


def _single_source_models(theta_a, r_a, operator, whitener, sigma, x_lo, x_hi, w_um):
    """Model-A branches: (label, Fit) for the exact kind with x free and the width-free kind."""
    kind_a = kind_of(theta_a)
    x_a = float(position(theta_a).to("um").magnitude)
    out = []
    # exact kind, re-polished where it is (theta_a is a converged fit; a bounded search over
    # the whole window can land on a shoulder or a noise bump and understate J_A)
    cand = Candidate(Q_(x_a, "um"), 0.0, kind_a, width_of(theta_a), True, -1)
    exact = fitmod.profile_likelihood(r_a, cand, operator, whitener, sigma)
    out.append(("exact", exact))
    # x and width free: a blob for centroid / blob neighbours, an edge for an edge neighbour
    wkind = "boundary" if kind_a == "boundary" else "blob"
    w0 = width_of(theta_a) if width_of(theta_a) is not None else Q_(max(operator.dx, w_um / 4), "um")
    wide = fitmod.profile_likelihood_width(r_a, wkind, x_a, w0, operator, whitener, sigma,
                                          x_bounds_um=(x_lo, x_hi), width_bounds_um=(operator.dx, 3 * w_um))
    out.append(("broadened", wide))
    return out


def _two_source_models(theta_a, t_new, r_a, operator, whitener, sigma, x_lo, x_hi, w_um, a_branches):
    """Model-B branches, each started at the corresponding model-A optimum so that B ⊃ A
    holds by construction: theta_a's parameters free as in A, the new source fixed."""
    from scipy.optimize import minimize, minimize_scalar

    kind_a = kind_of(theta_a)
    rv = r_a.reshape(-1)
    a_fits = dict(a_branches)

    def t_of(kind, x, width):
        return whitener.apply_model(operator.K(fitmod._make_theta(kind, x, width))).reshape(-1)

    best = 0.0
    # exact kind: x within +-2 dx of A's exact optimum (the same bracket A used)
    xe = float(position(a_fits["exact"].theta).to("um").magnitude)
    wa = width_of(theta_a)
    half = 2 * operator.dx
    res = minimize_scalar(lambda x: -_proj2(t_of(kind_a, x, wa), t_new, rv), bounds=(xe - half, xe + half),
                          method="bounded", options={"xatol": 1e-3})
    best = max(best, -float(res.fun), _proj2(t_of(kind_a, xe, wa), t_new, rv))
    # x and width free, started at A's broadened optimum
    wkind = "boundary" if kind_a == "boundary" else "blob"
    tb = a_fits["broadened"].theta
    xb, wb = float(position(tb).to("um").magnitude), float(width_of(tb).to("um").magnitude)
    lo_w, hi_w = operator.dx, 3 * w_um
    obj = lambda p: -_proj2(t_of(wkind, p[0], Q_(float(np.exp(p[1])), "um")), t_new, rv)
    res2 = minimize(obj, x0=[np.clip(xb, x_lo, x_hi), np.log(np.clip(wb, lo_w, hi_w))], method="Nelder-Mead",
                    bounds=[(x_lo, x_hi), (np.log(lo_w), np.log(hi_w))],
                    options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 400})
    best = max(best, -float(res2.fun), -obj([xb, np.log(np.clip(wb, lo_w, hi_w))]))
    return best


def check(r: np.ndarray, fit_new, accepted: list, rival, operator, whitener, sigma: float, w: Quantity) -> GuardVerdict:
    """Adjudicate the fitted candidate ``fit_new`` against its neighbourhood. ``accepted`` are
    the accepted primitives (with amplitudes); ``rival`` the detector's rival Candidate or None."""
    w_um = float(w.to("um").magnitude)
    x_new = float(position(fit_new.theta).to("um").magnitude)
    t_new = whitener.apply_model(operator.K(operator.unit_amplitude(fit_new.theta))).reshape(-1)
    pen = penalty_for(operator.shape, whitener.n_clutter_modes)

    theta_a, r_a, trigger = None, None, None
    near = [(abs(float(position(p).to("um").magnitude) - x_new), p) for p in accepted]
    near = [(d, p) for d, p in near if d <= NEIGHBOUR_W * w_um]
    if near:
        theta_a = min(near, key=lambda t: t[0])[1]
        r_a = r + whitener.apply_model(operator.K(theta_a))
        trigger = 1
    elif rival is not None:
        rf = fitmod.profile_likelihood(r, rival, operator, whitener, sigma)
        if not rf.degenerate:
            theta_a, r_a, trigger = rf.theta, r, 2
    if theta_a is None:
        return GuardVerdict(True, float("inf"), pen, "isolated")

    x_a = float(position(theta_a).to("um").magnitude)
    x_lo, x_hi = min(x_a, x_new) - w_um, max(x_a, x_new) + w_um
    branches = _single_source_models(theta_a, r_a, operator, whitener, sigma, x_lo, x_hi, w_um)
    label, best_a = max(branches, key=lambda b: b[1].loglik)
    j_a = float(best_a.loglik)
    j_b = _two_source_models(theta_a, t_new, r_a, operator, whitener, sigma, x_lo, x_hi, w_um, branches) / sigma**2
    llr = max(j_b - j_a, 0.0)          # B ⊃ A; clamp the optimiser's tolerance
    accept = llr > pen
    if accept:
        reason = "second source"
    elif trigger == 2:
        reason = "unresolved rival"
    else:
        reason = "residue" if abs(x_new - x_a) < RESIDUE_W * w_um else "split"
    bw = width_of(best_a.theta)
    return GuardVerdict(accept, float(llr), pen, reason, x_a,
                        None if bw is None else float(bw.to("um").magnitude), best_a, j_a, j_b)
