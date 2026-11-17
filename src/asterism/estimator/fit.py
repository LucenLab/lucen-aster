"""Profile likelihood, p=1, with the complex amplitude profiled out.

The concentrated log-likelihood at position x is

    J(x) = |<t(x), r>|^2 / ||t(x)||^2 / sigma^2,      t = Pi_perp K(x, A=1)

with A_hat = <t, r> / ||t||^2. Operator nuisance cannot be projected (see operator.py); it is
handled on the clutter side by the leak projection (whiten.extend_with_leak).

WIDTH (blob width / edge sigma) has two treatments, ``width_nuisance``:

``none`` (default)
    The width is HELD at its configured value and nothing is projected. This is the maximum-
    likelihood fit for the scenes the harness generates, whose widths are the configured ones.

``subspace``
    The appendix's "project out width" (Algorithm 1 line 6), done coherently: the nulled
    dK/dwidth direction q(x) is a free nuisance, so the concentrated likelihood is the energy of
    r in span{t, q},

        J(x) = ( |<t, r>|^2 / ||t||^2 + |<q, r>|^2 ) / sigma^2,      t = K - q <q, K>,

    the amplitude is the coefficient on K in that two-dimensional fit, and the fitted model that
    gets subtracted is A K + b dK/dwidth (``Fit.width_coeff`` = b; :func:`nulled_model`).

Until 0.3.0 there was one treatment, and it was inconsistent: t was projected off q, but the
search maximised |<t, r>|^2 / ||t||^2 ALONE. For a feature narrower than the point response,
dK/dwidth is close to d2K/dx2, so projecting it out removes the curvature that localises the
feature: that objective is flat to fourth order at the truth and peaks 200-300 um away (lone
blob +200, lone edge +300 um at 72 dB), while the Newton score below is the derivative of the
span{t, q} energy. A fit was right only when the polish rescued it from the bracket bound; in
a ladder it often did not, and every edge and blob miss in E3 / E5_mixed / E7 before 0.3.0 --
the "mixed-kind plateau" at ell ~ 2.2-2.5 -- traces to it. tests/test_contracts.py pins the
contract that was missing: the search objective peaks where the truth is.

Search: a bounded scalar maximisation of J on the candidate node +- 2 dx (widened once if it
lands on a bound), then a Newton polish that takes the normalised score below 1e-9 (what the
residue-orthogonality invariant needs at 1e-6). ``none``: on the analytic score

    S(x) = Re[ conj(A_hat) <t'(x), r - A_hat t(x)> ],      t' = Pi_perp dK/dx,

which is dJ/dx up to a positive factor. ``subspace``: on a central difference of J itself,
because the analytic score omits the d(dK/dwidth)/dx term.

Residue orthogonality (invariant 4): after a correct fit the residual is orthogonal to the
model and to its position derivative. The first holds to roundoff by least squares. The second
has a FLOOR on the plain measure |<dK, r>| / (||dK|| ||r||): complex-amplitude ML zeroes only
Re(conj(A_hat) <dK, r>), so one real noise dimension along i A_hat dK always survives, at
1 / sqrt(2 (MQ - Nc)) ~ 5.5e-3 for 128x128. :func:`score_orthogonality` is the sharp measure;
:func:`residue_orthogonality` is kept for the record.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from ..forward.primitives import Blob, Boundary, Centroid, Primitive
from ..metrics.crb import crb_position_std
from ..units import Q_, Quantity

DEGENERATE_REL = 1e-8      # same threshold as detect: a template this far inside the span is not fitted
BRACKET_NODES = 2          # search half-width in quadrature nodes around the candidate
XATOL_UM = 1e-4
NEWTON_STEPS = 4
SCORE_TOL = 1e-9
PRUNE_REL = 1e-10          # a width direction below this relative norm (after Pi_perp) is dropped
WIDTH_MODES = ("none", "subspace")
FD_STEP_UM = 1e-2          # central-difference step for the subspace-mode derivative of J


@dataclass(frozen=True)
class Fit:
    theta: Primitive
    position_std: Quantity
    loglik: float
    converged: bool
    n_evaluations: int
    score: float = 0.0            # normalised score at the solution (the sharp invariant-4 measure)
    evidence: float = 0.0         # |<t, r>| / (||t|| sigma) at the solution
    degenerate: bool = False      # template (almost) entirely in the clutter span; not fitted
    width_coeff: complex = 0j     # subspace mode: coefficient on the nulled dK/dwidth of the unit primitive
    energy: float = 0.0           # explained energy / sigma^2 at the solution (subspace: both directions);
                                  # what two kinds fitted to the same residual are compared on (refit.py)


def _make_theta(kind: str, x_um: float, width: Quantity | None, A: complex = 1.0 + 0j) -> Primitive:
    pos = Q_(float(x_um), "um")
    if kind == "centroid":
        return Centroid(pos, A, 0)
    if width is None:
        raise ValueError(f"kind {kind!r} needs a width")
    if kind == "blob":
        return Blob(pos, width, A, 0)
    if kind == "boundary":
        return Boundary(pos, width, A, 0j, 0)
    raise ValueError(f"unknown kind {kind!r}")


class _Model:
    """Nulled unit-amplitude template (and derivative) at a position; counts evaluations.

    In ``subspace`` mode a blob / edge also carries q, the unit vector along its nulled
    dK/dwidth, and t and t' are returned already orthogonal to it."""

    def __init__(self, kind, width, operator, whitener, width_nuisance: str = "none"):
        if width_nuisance not in WIDTH_MODES:
            raise ValueError(f"width_nuisance {width_nuisance!r} is not one of {WIDTH_MODES}")
        self.kind, self.width, self.op, self.W = kind, width, operator, whitener
        self.project = width_nuisance == "subspace" and kind != "centroid"
        self.n_eval = 0

    def template(self, x_um: float) -> tuple:
        """(t, q, g, d): t = Pi_perp K at unit amplitude (off q when there is one); q the unit
        width direction or None; g = <q, Pi_perp K>; d = ||Pi_perp dK/dwidth||."""
        self.n_eval += 1
        theta = _make_theta(self.kind, x_um, self.width)
        t = self.W.apply_model(self.op.K(theta)).reshape(-1)
        if not self.project:
            return t, None, 0j, 0.0
        col = self.W.apply_model(self.op.dK_dwidth(theta)).reshape(-1)
        d = float(np.linalg.norm(col))
        if not d > PRUNE_REL * np.linalg.norm(t):
            return t, None, 0j, 0.0
        q = col / d
        g = complex(np.vdot(q, t))
        return t - q * g, q, g, d

    def at(self, x_um: float) -> tuple:
        """(t, t_prime, q, g, d) with t_prime = Pi_perp dK/dx, off q when there is one."""
        t, q, g, d = self.template(x_um)
        theta = _make_theta(self.kind, x_um, self.width)
        tp = self.W.apply_model(self.op.dK_dx(theta)).reshape(-1)
        if q is not None:
            tp = tp - q * np.vdot(q, tp)
        return t, tp, q, g, d


def objective(model: _Model, rv: np.ndarray, x_um: float) -> float:
    """J(x) sigma^2: the energy of r captured by the model at x. The bounded search maximises
    exactly this, and the polish finds the zero of its derivative."""
    t, q, _, _ = model.template(x_um)
    J = abs(np.vdot(t, rv)) ** 2 / float(np.real(np.vdot(t, t)))
    return J if q is None else J + abs(np.vdot(q, rv)) ** 2


def _score(model: _Model, r: np.ndarray, x_um: float) -> tuple:
    """(s, A, t, tp, r_after, n2, q, g, d): the analytic score and everything at x it is made of."""
    t, tp, q, g, d = model.at(x_um)
    n2 = float(np.real(np.vdot(t, t)))
    A = np.vdot(t, r) / n2
    r_after = r - A * t
    if q is not None:
        r_after = r_after - q * np.vdot(q, r_after)
    s = float(np.real(np.conj(A) * np.vdot(tp, r_after)))
    return s, A, t, tp, r_after, n2, q, g, d


def _dJ(model: _Model, rv: np.ndarray, x_um: float) -> float:
    """Half the central-difference derivative of the objective: the subspace-mode score."""
    return (objective(model, rv, x_um + FD_STEP_UM) - objective(model, rv, x_um - FD_STEP_UM)) / (4 * FD_STEP_UM)


def profile_likelihood(r: np.ndarray, candidate, operator, whitener, sigma: float,
                       *, bracket_um: float | None = None, width_nuisance: str = "none") -> Fit:
    """Maximise J(x) near ``candidate``; return the fit with amplitude filled in.
    ``bracket_um`` widens the search half-width (default 2 dx around the candidate node)."""
    kind, width = candidate.kind, candidate.width
    x_c = float(candidate.x.to("um").magnitude)
    rv = np.asarray(r).reshape(-1)
    model = _Model(kind, width, operator, whitener, width_nuisance)

    # Degenerate template: (almost) entirely inside the clutter span. The amplitude
    # would be astronomical and the subtracted model would poison the nulled space.
    theta_c = _make_theta(kind, x_c, width)
    K_raw = operator.K(theta_c)
    t_c = whitener.apply_model(K_raw)
    if np.real(np.vdot(t_c, t_c)) < DEGENERATE_REL * np.real(np.vdot(K_raw, K_raw)):
        return Fit(theta=theta_c, position_std=Q_(float("inf"), "um"), loglik=float("-inf"),
                   converged=False, n_evaluations=1, score=float("inf"), evidence=0.0, degenerate=True)

    def neg_J(x):
        return -objective(model, rv, x)

    # The search never leaves the ROI: past its end a blob or an edge is a truncated profile,
    # not the model, and the null is defined on the ROI. A bracket wholly inside it is untouched.
    roi_lo, roi_hi = float(operator.grid[0]), float(operator.grid[-1])

    def bounds(h: float) -> tuple:
        return max(x_c - h, roi_lo), min(x_c + h, roi_hi)

    half = BRACKET_NODES * operator.dx if bracket_um is None else float(bracket_um)
    lo, hi = bounds(half)
    res = minimize_scalar(neg_J, bounds=(lo, hi), method="bounded", options={"xatol": XATOL_UM})
    x = float(res.x)
    if bracket_um is None and min(x - lo, hi - x) < 10 * XATOL_UM:   # on a bound: widen once
        half *= 2
        lo, hi = bounds(half)
        res = minimize_scalar(neg_J, bounds=(lo, hi), method="bounded", options={"xatol": XATOL_UM})
        x = float(res.x)

    # Newton polish. `none` (and every centroid): on the analytic score, with a central-
    # difference derivative. `subspace`: on the central difference of J, whose zero is the
    # maximum the search just bracketed (the analytic score omits the width-direction term).
    state = _score(model, rv, x)
    s = _dJ(model, rv, x) if model.project else state[0]
    h = FD_STEP_UM if model.project else 1e-3
    for _ in range(NEWTON_STEPS):
        A, tp, r_after = state[1], state[3], state[4]
        scale = abs(A) * np.linalg.norm(tp) * np.linalg.norm(r_after)
        if scale == 0 or abs(s) / scale < SCORE_TOL:
            break
        if model.project:
            sp = (_dJ(model, rv, x + h) - _dJ(model, rv, x - h)) / (2 * h)
        else:
            sp = (_score(model, rv, x + h)[0] - _score(model, rv, x - h)[0]) / (2 * h)
        if sp == 0 or not np.isfinite(sp):
            break
        x_new = x - s / sp
        if abs(x_new - x_c) > half or not roi_lo <= x_new <= roi_hi:   # the polish never leaves the search bracket
            break
        state_new = _score(model, rv, x_new)
        s_new = _dJ(model, rv, x_new) if model.project else state_new[0]
        if abs(s_new) >= abs(s):
            break
        x, state, s = x_new, state_new, s_new
    _, A, t, tp, r_after, n2, q, g, d = state

    # Degeneracy at the SOLUTION (an edge whose transition has left the ROI is the constant
    # mode): the same test as at the candidate, on the final position.
    theta_x = _make_theta(kind, x, width)
    if n2 < DEGENERATE_REL * float(np.real(np.vdot(operator.K(theta_x), operator.K(theta_x)))):
        return Fit(theta=theta_x, position_std=Q_(float("inf"), "um"), loglik=float("-inf"),
                   converged=False, n_evaluations=model.n_eval, score=float("inf"), evidence=0.0,
                   degenerate=True)

    scale = abs(A) * np.linalg.norm(tp) * np.linalg.norm(r_after)
    score = float(abs(s) / scale) if scale > 0 else 0.0
    theta = _make_theta(kind, x, width, complex(A))
    loglik = float(abs(np.vdot(t, rv)) ** 2 / n2 / sigma**2)
    evidence = float(abs(np.vdot(t, rv)) / np.sqrt(n2) / sigma)
    # r in span{t, q} is A t + c q = A K + (c - A g) q, and q = (Pi_perp dK/dwidth) / d
    width_coeff = complex((np.vdot(q, rv) - A * g) / d) if q is not None else 0j
    # Concentrated CRB: the complex amplitude is a nuisance, so the amplitude direction t
    # is projected out of the position derivative (Schur complement of the Fisher matrix).
    # In subspace mode t' is already off the width direction as well.
    return Fit(
        theta=theta,
        position_std=crb_position_std(A * tp, sigma, nuisance_basis=t[:, None]),
        loglik=loglik,
        converged=bool(res.success) and score < 1e-6,
        n_evaluations=model.n_eval,
        score=score,
        evidence=evidence,
        width_coeff=width_coeff,
        energy=float((abs(np.vdot(t, rv)) ** 2 / n2 + (abs(np.vdot(q, rv)) ** 2 if q is not None else 0.0)) / sigma**2),
    )


def nulled_model(f: Fit, operator, whitener) -> np.ndarray:
    """(M, Q) nulled model of a fitted feature -- what the peel subtracts. Pi_perp K(theta),
    plus the fitted width-direction component in subspace mode."""
    K = whitener.apply_model(operator.K(f.theta))
    if f.width_coeff != 0:
        K = K + f.width_coeff * whitener.apply_model(operator.dK_dwidth(operator.unit_amplitude(f.theta)))
    return K


def profile_likelihood_width(r: np.ndarray, kind: str, x0_um: float, width0: Quantity, operator, whitener,
                             sigma: float, *, x_bounds_um: tuple, width_bounds_um: tuple) -> Fit:
    """Maximise J over (x, log width) for a blob or edge with the amplitude profiled --
    the "one broadened source" model of the split guard. Width is optimised, not projected.
    Nelder-Mead with bounds; returns a Fit whose theta carries the fitted width."""
    from scipy.optimize import minimize

    if kind not in ("blob", "boundary"):
        raise ValueError("profile_likelihood_width is for blob / boundary kinds")
    rv = np.asarray(r).reshape(-1)
    lo_w, hi_w = float(width_bounds_um[0]), float(width_bounds_um[1])
    n_eval = [0]

    def template(x, logw):
        n_eval[0] += 1
        theta = _make_theta(kind, x, Q_(float(np.exp(logw)), "um"))
        return whitener.apply_model(operator.K(theta)).reshape(-1)

    def neg_J(p):
        t = template(p[0], p[1])
        n2 = float(np.real(np.vdot(t, t)))
        return 0.0 if n2 == 0 else -abs(np.vdot(t, rv)) ** 2 / n2

    x0 = float(np.clip(x0_um, *x_bounds_um))
    w0 = float(np.clip(width0.to("um").magnitude, lo_w, hi_w))
    res = minimize(neg_J, x0=[x0, np.log(w0)], method="Nelder-Mead",
                   bounds=[tuple(x_bounds_um), (np.log(lo_w), np.log(hi_w))],
                   options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 400})
    x, logw = float(res.x[0]), float(res.x[1])
    t = template(x, logw)
    n2 = float(np.real(np.vdot(t, t)))
    A = np.vdot(t, rv) / n2 if n2 > 0 else 0j
    theta = _make_theta(kind, x, Q_(float(np.exp(logw)), "um"), complex(A))
    J = abs(np.vdot(t, rv)) ** 2 / n2 if n2 > 0 else 0.0
    return Fit(theta=theta, position_std=Q_(float("nan"), "um"), loglik=float(J / sigma**2),
               converged=bool(res.success), n_evaluations=n_eval[0], score=0.0,
               evidence=float(np.sqrt(J) / sigma))


def score_orthogonality(r_after: np.ndarray, dK_dx: np.ndarray) -> float:
    """|Re <dK/dx, r>| / (||dK/dx|| ||r||) -- the sharp invariant-4 measure.

    ``dK_dx`` is the (nulled) derivative of the FITTED model, amplitude included:
    with dK = A_hat t', <dK, r> = conj(A_hat) <t', r>, whose real part is the score.
    """
    r = np.asarray(r_after).reshape(-1)
    d = np.asarray(dK_dx).reshape(-1)
    scale = np.linalg.norm(d) * np.linalg.norm(r)
    return float(abs(np.real(np.vdot(d, r))) / scale) if scale > 0 else 0.0


def residue_orthogonality(r_after: np.ndarray, K: np.ndarray, dK_dx: np.ndarray) -> tuple:
    """(|<K, r>| / (||K|| ||r||), |<dK/dx, r>| / (||dK/dx|| ||r||)).

    The first is ~1e-12 after a least-squares amplitude. The second floors at
    1 / sqrt(2 (MQ - Nc)) (see module docstring); use :func:`score_orthogonality`
    for the sharp test.
    """
    r = r_after.reshape(-1)
    k = K.reshape(-1)
    d = dK_dx.reshape(-1)
    nr = np.linalg.norm(r)
    if nr == 0:
        return (0.0, 0.0)
    return (
        float(abs(np.vdot(k, r)) / (np.linalg.norm(k) * nr)),
        float(abs(np.vdot(d, r)) / (np.linalg.norm(d) * nr)),
    )


def orthogonality_floor(shape: tuple, n_clutter: int) -> float:
    """Expected level of the plain derivative measure at the ML point: 1 / sqrt(2 (MQ - Nc))."""
    return float(1.0 / np.sqrt(2.0 * (shape[0] * shape[1] - n_clutter)))
