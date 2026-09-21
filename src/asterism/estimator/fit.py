"""Profile likelihood, p=1, with nuisance projection Pi_perp.

The concentrated log-likelihood at position x is

    J(x) = |<t(x), r>|^2 / ||t(x)||^2 / sigma^2,      t = Pi_n Pi_perp K(x, A=1)

with the complex amplitude profiled out analytically (A_hat = <t, r>/||t||^2)
and the nuisance directions -- the nulled, pruned columns of
Operator.nuisance_basis beyond the amplitude one, i.e. width for blob / edge --
projected out by Pi_n (Algorithm 1 line 6). Width is HELD at the config value
in build steps 2-3; the dK/dwidth column is the appendix's "project out
width", and full width profiling belongs to the step-4 split guard. Operator
nuisance cannot be projected (see operator.py) and enters as an eps_cal-
weighted Schur term at step 4.

Search: a bounded scalar maximisation of J on the candidate node +- 2 dx
(widened once if it lands on a bound), then Newton steps on the score

    S(x) = Re[ conj(A_hat) <t'(x), r - A_hat t(x)> ],      t' = Pi_n Pi_perp dK/dx

which is dJ/dx up to a positive factor when Pi_n is held fixed. The Newton
polish takes the normalised score below 1e-9, which is what the residue-
orthogonality invariant needs at 1e-6.

Residue orthogonality (invariant 4): after a correct fit the residual is
orthogonal to the model and to its position derivative. The first holds to
roundoff by least squares. The second has a FLOOR on the plain measure
|<dK, r>| / (||dK|| ||r||): complex-amplitude ML zeroes only Re(conj(A_hat)
<dK, r>), so one real noise dimension along i A_hat dK always survives, at
1 / sqrt(2 (MQ - Nc)) ~ 5.5e-3 for 128x128. :func:`score_orthogonality` is
the sharp measure; :func:`residue_orthogonality` is kept for the record.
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
PRUNE_REL = 1e-10          # nuisance columns below this relative norm (after Pi_perp) are dropped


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
    """Nulled, nuisance-projected template and derivative at a position; counts evaluations."""

    def __init__(self, kind, width, operator, whitener):
        self.kind, self.width, self.op, self.W = kind, width, operator, whitener
        self.n_eval = 0

    def at(self, x_um: float) -> tuple:
        """(t, t_prime) = Pi_n Pi_perp (K, dK/dx) at unit amplitude."""
        self.n_eval += 1
        theta = _make_theta(self.kind, x_um, self.width)
        t = self.W.apply_model(self.op.K(theta)).reshape(-1)
        tp = self.W.apply_model(self.op.dK_dx(theta)).reshape(-1)
        if self.kind != "centroid":
            cols = self.W.apply_model(self.op.dK_dwidth(theta)).reshape(-1)[:, None]
            keep = np.linalg.norm(cols, axis=0) > PRUNE_REL * np.linalg.norm(t)
            if keep.any():
                q, _ = np.linalg.qr(cols[:, keep])
                t = t - q @ (q.conj().T @ t)
                tp = tp - q @ (q.conj().T @ tp)
        return t, tp


def _score(model: _Model, r: np.ndarray, x_um: float) -> tuple:
    t, tp = model.at(x_um)
    n2 = float(np.real(np.vdot(t, t)))
    num = np.vdot(t, r)
    A = num / n2
    r_after = r - A * t
    s = float(np.real(np.conj(A) * np.vdot(tp, r_after)))
    return s, A, t, tp, r_after, n2


def profile_likelihood(r: np.ndarray, candidate, operator, whitener, sigma: float,
                       *, bracket_um: float | None = None) -> Fit:
    """Maximise J(x) near ``candidate``; return the fit with amplitude filled in.
    ``bracket_um`` widens the search half-width (default 2 dx around the candidate node)."""
    kind, width = candidate.kind, candidate.width
    x_c = float(candidate.x.to("um").magnitude)
    rv = np.asarray(r).reshape(-1)
    model = _Model(kind, width, operator, whitener)

    # Degenerate template: (almost) entirely inside the clutter span. The amplitude
    # would be astronomical and the subtracted model would poison the nulled space.
    theta_c = _make_theta(kind, x_c, width)
    K_raw = operator.K(theta_c)
    t_c = whitener.apply_model(K_raw)
    if np.real(np.vdot(t_c, t_c)) < DEGENERATE_REL * np.real(np.vdot(K_raw, K_raw)):
        return Fit(theta=theta_c, position_std=Q_(float("inf"), "um"), loglik=float("-inf"),
                   converged=False, n_evaluations=1, score=float("inf"), evidence=0.0, degenerate=True)

    def neg_J(x):
        t, _ = model.at(x)
        return -abs(np.vdot(t, rv)) ** 2 / float(np.real(np.vdot(t, t)))

    half = BRACKET_NODES * operator.dx if bracket_um is None else float(bracket_um)
    res = minimize_scalar(neg_J, bounds=(x_c - half, x_c + half), method="bounded",
                          options={"xatol": XATOL_UM})
    x = float(res.x)
    if bracket_um is None and min(x - (x_c - half), (x_c + half) - x) < 10 * XATOL_UM:   # on a bound: widen once
        half *= 2
        res = minimize_scalar(neg_J, bounds=(x_c - half, x_c + half), method="bounded",
                              options={"xatol": XATOL_UM})
        x = float(res.x)

    # Newton polish on the score with a central-difference derivative.
    s, A, t, tp, r_after, n2 = _score(model, rv, x)
    h = 1e-3
    for _ in range(NEWTON_STEPS):
        scale = abs(A) * np.linalg.norm(tp) * np.linalg.norm(r_after)
        if scale == 0 or abs(s) / scale < SCORE_TOL:
            break
        sp = (_score(model, rv, x + h)[0] - _score(model, rv, x - h)[0]) / (2 * h)
        if sp == 0 or not np.isfinite(sp):
            break
        x_new = x - s / sp
        if abs(x_new - x_c) > half:            # the polish never leaves the search bracket
            break
        s_new = _score(model, rv, x_new)
        if abs(s_new[0]) >= abs(s):
            break
        x, (s, A, t, tp, r_after, n2) = x_new, s_new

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
    # Concentrated CRB: the complex amplitude is a nuisance, so the amplitude direction t
    # is projected out of the position derivative (Schur complement of the Fisher matrix).
    return Fit(
        theta=theta,
        position_std=crb_position_std(A * tp, sigma, nuisance_basis=t[:, None]),
        loglik=loglik,
        converged=bool(res.success) and score < 1e-6,
        n_evaluations=model.n_eval,
        score=score,
        evidence=evidence,
    )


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
