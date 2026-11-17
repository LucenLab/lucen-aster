"""Profile likelihood for a centroid in the plane, complex amplitude profiled out.

The concentrated log-likelihood at a lateral position p = (x, y) is the 1-D one
(estimator/fit.py),

    J(p) = |<t(p), r>|^2 / ||t(p)||^2 / sigma^2,      t = Pi_perp K(p, A=1),

with A_hat = <t, r> / ||t||^2. Its gradient is twice the analytic score vector

    S_c(p) = Re[ conj(A_hat) <t'_c(p), r - A_hat t(p)> ],      t'_c = Pi_perp dK/dp_c.

Search: bounded scalar maximisations of J along each free axis in turn (x, y, then both
again) on the candidate node +- 2 dx, widened once if a coordinate lands on a bound; then a
Newton polish on the score vector with a central-difference Hessian, to a normalised score
below 1e-9 on every free axis. Coordinate searches are enough to enter the basin: the
mainlobe is a single smooth bump a millimetre wide, the bracket is +- 200 um, and the two
coordinates are nearly uncoupled; the polish then handles the coupling exactly.

A coordinate is FREE only if the operator's grid has more than one node along it. On a
one-row grid the fit has one free axis and every step above is fit.py's, with the same
constants -- a collinear aperture gives dK/dy = 0 on its own line, so y is not identifiable
there in any case.

The bound returned with the fit is the concentrated Cramer-Rao bound per coordinate
(metrics/crb2d.py): the amplitude projected out as a complex nuisance, the other coordinate
left as the real parameter it is. A coordinate that is not free has no bound (nan).

Residue orthogonality (invariant 4) is the 1-D statement per axis:
:func:`score_orthogonality` and :func:`residue_orthogonality` take the worst free axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from ..forward.primitives2d import Centroid2D
from ..metrics.crb import crb_position_std
from ..metrics.crb2d import crb_position_cov
from ..units import Q_, Quantity
from . import fit
from .fit import BRACKET_NODES, DEGENERATE_REL, NEWTON_STEPS, SCORE_TOL, XATOL_UM

SWEEPS = 2                 # passes of the coordinate search when both axes are free
FD_STEP_UM = 1e-3          # central-difference step for the Hessian of the score (fit.py's h)


@dataclass(frozen=True)
class Fit2D:
    theta: Centroid2D
    position_std: Quantity        # (2,) concentrated CRB on (x, y); nan on an axis that is not free
    loglik: float
    converged: bool
    n_evaluations: int
    score: float = 0.0            # largest normalised score over the free axes at the solution
    evidence: float = 0.0         # |<t, r>| / (||t|| sigma) at the solution
    degenerate: bool = False      # template (almost) entirely in the clutter span; not fitted
    position_cov: np.ndarray | None = None   # (2, 2) um**2 covariance bound when both axes are free


def _theta(p, A: complex = 1.0 + 0j) -> Centroid2D:
    return Centroid2D(Q_(float(p[0]), "um"), Q_(float(p[1]), "um"), A, 0)


class _Model:
    """Nulled unit-amplitude template and its derivatives at a position; counts evaluations."""

    def __init__(self, operator, whitener):
        self.op, self.W = operator, whitener
        self.axes = operator.free_axes
        self.n_eval = 0

    def template(self, p) -> np.ndarray:
        self.n_eval += 1
        return self.W.apply_model(self.op.K(_theta(p))).reshape(-1)

    def at(self, p) -> tuple:
        """(t, [t'_c for each free axis c]) with t'_c = Pi_perp dK/dp_c."""
        t = self.template(p)
        theta = _theta(p)
        return t, [self.W.apply_model(self.op.dK(theta, c)).reshape(-1) for c in self.axes]


def objective(model: _Model, rv: np.ndarray, p) -> float:
    """J(p) sigma^2: the energy of r captured by the model at p."""
    t = model.template(p)
    return abs(np.vdot(t, rv)) ** 2 / float(np.real(np.vdot(t, t)))


def _score(model: _Model, r: np.ndarray, p) -> tuple:
    """(s, A, t, tps, r_after, n2): the score per free axis and everything it is made of."""
    t, tps = model.at(p)
    n2 = float(np.real(np.vdot(t, t)))
    A = np.vdot(t, r) / n2
    r_after = r - A * t
    s = np.array([float(np.real(np.conj(A) * np.vdot(tp, r_after))) for tp in tps])
    return s, A, t, tps, r_after, n2


def _degenerate(theta: Centroid2D, n_eval: int) -> Fit2D:
    return Fit2D(theta=theta, position_std=Q_(np.array([np.inf, np.inf]), "um"), loglik=float("-inf"),
                 converged=False, n_evaluations=n_eval, score=float("inf"), evidence=0.0, degenerate=True)


def profile_likelihood(r: np.ndarray, candidate, operator, whitener, sigma: float,
                       *, bracket_um: float | None = None) -> Fit2D:
    """Maximise J(x, y) near ``candidate``; return the fit with amplitude filled in.
    ``bracket_um`` sets the search half-width on each free axis (default 2 dx around the node)."""
    p_c = np.array([float(candidate.x.to("um").magnitude), float(candidate.y.to("um").magnitude)])
    rv = np.asarray(r).reshape(-1)
    model = _Model(operator, whitener)
    axes = model.axes
    if not axes:
        raise ValueError("fit2d: the operator's grid is a single node; there is no position to fit")

    # Degenerate template: (almost) entirely inside the clutter span (fit.py).
    K_raw = operator.K(_theta(p_c))
    t_c = whitener.apply_model(K_raw)
    if np.real(np.vdot(t_c, t_c)) < DEGENERATE_REL * np.real(np.vdot(K_raw, K_raw)):
        return _degenerate(_theta(p_c), 1)

    def search(half: float) -> tuple:
        p, ok = p_c.copy(), True
        for _ in range(SWEEPS if len(axes) > 1 else 1):
            for c in axes:
                def neg_J(v, c=c):
                    q = p.copy()
                    q[c] = v
                    return -objective(model, rv, q)
                res = minimize_scalar(neg_J, bounds=(p_c[c] - half, p_c[c] + half), method="bounded",
                                      options={"xatol": XATOL_UM})
                p[c] = float(res.x)
                ok = ok and bool(res.success)
        return p, ok

    def on_bound(p, half: float) -> bool:
        return any(min(p[c] - (p_c[c] - half), (p_c[c] + half) - p[c]) < 10 * XATOL_UM for c in axes)

    half = BRACKET_NODES * operator.dx if bracket_um is None else float(bracket_um)
    p, ok = search(half)
    if bracket_um is None and on_bound(p, half):          # on a bound: widen once
        half *= 2
        p, ok = search(half)

    # Newton polish on the analytic score vector, Hessian by central differences.
    def scales(state) -> list:
        A, tps, r_after = state[1], state[3], state[4]
        return [abs(A) * np.linalg.norm(tp) * np.linalg.norm(r_after) for tp in tps]

    state = _score(model, rv, p)
    s = state[0]
    h = FD_STEP_UM
    for _ in range(NEWTON_STEPS):
        sc = scales(state)
        if any(v == 0 for v in sc) or max(abs(s[i]) / sc[i] for i in range(len(axes))) < SCORE_TOL:
            break
        H = np.empty((len(axes), len(axes)))
        for b, c in enumerate(axes):
            e = np.zeros(2)
            e[c] = h
            H[:, b] = (_score(model, rv, p + e)[0] - _score(model, rv, p - e)[0]) / (2 * h)
        if not np.all(np.isfinite(H)):
            break
        if len(axes) == 1:
            if H[0, 0] == 0:
                break
            step = np.array([s[0] / H[0, 0]])
        else:
            if abs(np.linalg.det(H)) == 0:
                break
            step = np.linalg.solve(H, s)
        p_new = p.copy()
        for i, c in enumerate(axes):
            p_new[c] = p[c] - step[i]
        if any(abs(p_new[c] - p_c[c]) > half for c in axes):      # the polish never leaves the bracket
            break
        state_new = _score(model, rv, p_new)
        s_new = state_new[0]
        if np.max(np.abs(s_new)) >= np.max(np.abs(s)):
            break
        p, state, s = p_new, state_new, s_new
    s, A, t, tps, r_after, n2 = state

    # Degeneracy at the SOLUTION: the same test as at the candidate, on the final position.
    K_x = operator.K(_theta(p))
    if n2 < DEGENERATE_REL * float(np.real(np.vdot(K_x, K_x))):
        return _degenerate(_theta(p), model.n_eval)

    sc = scales(state)
    score = float(max((abs(s[i]) / sc[i] if sc[i] > 0 else 0.0) for i in range(len(axes))))
    theta = _theta(p, complex(A))
    std = np.full(2, np.nan)
    cov = None
    if len(axes) == 1:
        # one free axis: the 1-D concentrated bound, amplitude direction projected out
        std[axes[0]] = float(crb_position_std(A * tps[0], sigma, nuisance_basis=t[:, None]).magnitude)
    elif len(axes) == 2:
        cov = crb_position_cov(np.stack([A * tp for tp in tps]), sigma, nuisance_basis=t[:, None])
        std = np.sqrt(np.diag(cov))
    return Fit2D(
        theta=theta,
        position_std=Q_(std, "um"),
        loglik=float(abs(np.vdot(t, rv)) ** 2 / n2 / sigma**2),
        converged=ok and score < 1e-6,
        n_evaluations=model.n_eval,
        score=score,
        evidence=float(abs(np.vdot(t, rv)) / np.sqrt(n2) / sigma),
        position_cov=cov,
    )


def nulled_model(f: Fit2D, operator, whitener) -> np.ndarray:
    """(M, Q) nulled model of a fitted feature -- what the peel subtracts: Pi_perp K(theta)."""
    return whitener.apply_model(operator.K(f.theta))


def nulled_derivatives(theta: Centroid2D, operator, whitener) -> list:
    """[Pi_perp dK/dp_c for each free axis c] of the fitted model, amplitude included."""
    return [whitener.apply_model(operator.dK(theta, c)) for c in operator.free_axes]


def score_orthogonality(r_after: np.ndarray, dKs: list) -> float:
    """The sharp invariant-4 measure (fit.score_orthogonality) on the worst free axis."""
    return max((fit.score_orthogonality(r_after, d) for d in dKs), default=0.0)


def residue_orthogonality(r_after: np.ndarray, K: np.ndarray, dKs: list) -> tuple:
    """(|<K, r>| / (||K|| ||r||), the largest |<dK/dp_c, r>| / (||dK/dp_c|| ||r||) over free axes)."""
    pairs = [fit.residue_orthogonality(r_after, K, d) for d in dKs]
    if not pairs:
        return (0.0, 0.0)
    return (pairs[0][0], max(p[1] for p in pairs))
