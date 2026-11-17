"""Profile likelihood for the offset of a known border, in its row space.

The model is forward/border2d.py's: mean = A Pi K(e), with e the offset of one side of a known
rectangular region and A the step height. In the orthonormal coordinates of
:class:`asterism.forward.border2d.RowSpace` the data are u = basis^H Y (the basis is already
nulled, so u needs no separate projection), the template is t(e) = R weights(e), and the noise
is white with the entry variance. Everything below is arithmetic on vectors of at most
1 + n_strip numbers.

Two readings of the amplitude (``phase``):

``unknown``  A is complex: the carrier phase of the step is free, as in fit.py and fit2d.py.
             J(e) = |<t, u>|^2 / ||t||^2 / sigma^2, A_hat = <t, u> / ||t||^2.
``known``    A = a exp(i carrier) with a real and signed and ``carrier`` given: a displacement
             is a phase modulation of the echo the tissue already returns, so its phase is the
             resting echo's (docs/ASSUMPTIONS.md, answer 4).
             J(e) = (Re <exp(i carrier) t, u>)^2 / ||t||^2 / sigma^2.

In both the gradient of J is twice S(e) = Re[conj(A_hat) <t'(e), u - A_hat t(e)>] / sigma^2.

Search. The border is KNOWN to exist near ``start``; the fit maximises J over
``start`` +- ``bracket`` (clipped to the offsets the operator's strip can hold): a lattice of
GRID_STEP_UM first, because J has side maxima a point-response width away and a start within
one width of the truth can sit under one; then a bounded scalar search between the lattice
neighbours of the best node; then the Newton polish of fit2d.py on the analytic score with a
central-difference Hessian, to a normalised score below 1e-9. No detection, no gate: the scope
is the precision of a border that is known to be there.

The bound returned with a fit is the real-parameter Cramer-Rao bound at the solution
(metrics/crb_real.py): the offset with Re A and Im A unknown, or with the one real a unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from ..forward.border2d import RowSpace
from ..metrics.crb_real import PHASES, amplitude_directions, crb_real_std
from ..units import Q_, Quantity
from .fit import NEWTON_STEPS, SCORE_TOL, XATOL_UM

GRID_STEP_UM = 50.0        # lattice of the first pass: a twentieth of the narrowest lobe J can have
FD_STEP_UM = 1e-3          # central-difference step for the derivative of the score (fit2d.py's)
EXACT_REL = 1e-10          # a residual below this share of the data is a noise-free fit: no score to normalise


@dataclass(frozen=True)
class BorderFit:
    e: Quantity                   # fitted offset of the border from its nominal position
    amplitude: complex            # fitted step height (complex; on the carrier when the phase is known)
    position_std: Quantity        # real-parameter CRB on e at the solution
    loglik: float
    converged: bool
    n_evaluations: int
    score: float = 0.0            # normalised score at the solution, inside the row space
    evidence: float = 0.0         # matched-filter output of the fitted template, in sigma
    phase: str = "unknown"


def _check_phase(phase: str) -> str:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}; got {phase!r}")
    return phase


def _projection(t: np.ndarray, u: np.ndarray, phase: str, carrier: float) -> complex:
    """<t, u> for a free phase; its component along the carrier for a known one."""
    p = np.vdot(t, u)
    if phase == "unknown":
        return p
    rot = np.exp(1j * carrier)
    return rot * float(np.real(np.conj(rot) * p))


def _lattice(space: RowSpace) -> tuple:
    """(offsets, templates (n, r), squared norms) on the first-pass lattice over every offset
    the strip can hold; built once per row space."""
    cache = space.__dict__.setdefault("_fit_border_lattice", {})
    if "grid" not in cache:
        lo, hi = space.operator.e_range
        e = lo + GRID_STEP_UM * np.arange(int(np.floor((hi - lo) / GRID_STEP_UM + 1e-9)) + 1)
        if hi - e[-1] > 1e-9:
            e = np.append(e, hi)
        T = np.stack([space.template(v) for v in e])
        cache["grid"] = (e, T, np.einsum("ij,ij->i", T.conj(), T).real)
    return cache["grid"]


def offset_bound(space: RowSpace, e: Quantity, amplitude: complex, sigma: float, phase: str = "unknown") -> Quantity:
    """Cramer-Rao bound on the offset of a border at ``e`` with step height ``amplitude``: the
    amplitude's real and imaginary parts unknown (``unknown`` phase) or its real, signed
    magnitude alone (``known``)."""
    _check_phase(phase)
    e_um = float(e.to("um").magnitude)
    t = space.template(e_um)
    return crb_real_std(amplitude * space.dtemplate(e_um), sigma,
                        amplitude_directions(t, phase, carrier=float(np.angle(amplitude))))


def fit_offset(data: np.ndarray, space: RowSpace, sigma: float, start: Quantity, *, phase: str = "unknown",
               carrier: float = 0.0, bracket: Quantity | None = None) -> BorderFit:
    """Maximise J(e) within ``bracket`` of ``start`` (default: every offset the strip holds).

    ``data`` is the (M, Q) matrix or its row-space coordinates ``space.coordinates(Y)``;
    ``carrier`` is the known phase of the amplitude in radians and is read only when ``phase``
    is ``known``.
    """
    _check_phase(phase)
    u = np.asarray(data)
    u = space.coordinates(u) if u.ndim == 2 else u.reshape(-1)
    if u.shape != (space.dim,):
        raise ValueError(f"data must be an {space.shape} matrix or {space.dim} row-space coordinates")
    lo, hi = space.operator.e_range
    s_um = float(start.to("um").magnitude)
    if bracket is not None:
        half = float(bracket.to("um").magnitude)
        lo, hi = max(lo, s_um - half), min(hi, s_um + half)
    if not lo < hi:
        raise ValueError(f"no offset to search: start {s_um:g} um with its bracket lies outside the strip's range")
    carrier = float(carrier)
    n_eval = 0

    def J(e_um: float) -> float:
        nonlocal n_eval
        n_eval += 1
        t = space.template(e_um)
        return abs(_projection(t, u, phase, carrier)) ** 2 / float(np.vdot(t, t).real)

    def score(e_um: float) -> tuple:
        """(S sigma^2, A, t, t', residual, ||t||^2)."""
        nonlocal n_eval
        n_eval += 1
        t, tp = space.template(e_um), space.dtemplate(e_um)
        n2 = float(np.vdot(t, t).real)
        A = _projection(t, u, phase, carrier) / n2
        r_after = u - A * t
        return float(np.real(np.conj(A) * np.vdot(tp, r_after))), A, t, tp, r_after, n2

    # 1. lattice
    grid, T, n2g = _lattice(space)
    sel = np.flatnonzero((grid >= lo - 1e-9) & (grid <= hi + 1e-9))
    if sel.size:
        p = T[sel].conj() @ u
        if phase == "known":
            p = np.real(np.exp(-1j * carrier) * p)
        best = float(grid[sel[int(np.argmax(np.abs(p) ** 2 / n2g[sel]))]])
    else:
        best = 0.5 * (lo + hi)
    # 2. bounded scalar search between the neighbours of the best node
    a, b = max(lo, best - GRID_STEP_UM), min(hi, best + GRID_STEP_UM)
    res = minimize_scalar(lambda v: -J(v), bounds=(a, b), method="bounded", options={"xatol": XATOL_UM})
    e_um, ok = float(res.x), bool(res.success)

    # 3. Newton polish on the analytic score
    def scale(st) -> float:
        return abs(st[1]) * float(np.linalg.norm(st[3])) * float(np.linalg.norm(st[4]))

    state = score(e_um)
    exact = float(np.linalg.norm(state[4])) <= EXACT_REL * float(np.linalg.norm(u))
    for _ in range(NEWTON_STEPS):
        sc = scale(state)
        if exact or sc == 0 or abs(state[0]) / sc < SCORE_TOL:
            break
        if not (lo <= e_um - FD_STEP_UM and e_um + FD_STEP_UM <= hi):
            break
        H = (score(e_um + FD_STEP_UM)[0] - score(e_um - FD_STEP_UM)[0]) / (2 * FD_STEP_UM)
        if not np.isfinite(H) or H == 0:
            break
        e_new = e_um - state[0] / H
        if not a <= e_new <= b:                             # the polish never leaves the bracket
            break
        new = score(e_new)
        if abs(new[0]) >= abs(state[0]):
            break
        e_um, state = e_new, new
        exact = float(np.linalg.norm(state[4])) <= EXACT_REL * float(np.linalg.norm(u))
    s, A, t, tp, r_after, n2 = state
    sc = scale(state)
    norm_score = 0.0 if exact or sc == 0 else abs(s) / sc
    proj = abs(_projection(t, u, phase, carrier))
    return BorderFit(
        e=Q_(e_um, "um"),
        amplitude=complex(A),
        position_std=crb_real_std(A * tp, sigma, amplitude_directions(t, phase, carrier=carrier)),
        loglik=float(proj**2 / n2 / sigma**2),
        converged=ok and norm_score < 1e-6,
        n_evaluations=n_eval,
        score=float(norm_score),
        evidence=float(proj / np.sqrt(n2) / sigma),
        phase=phase,
    )
