"""Normalised matched filter, evidence map, gate z_gate.

Evidence at node j for a template S_j (a primitive of one kind centred on the
node, unit amplitude) is

    e_j = |<Pi_perp S_j, r>| / (||Pi_perp S_j|| sigma)

-- the matched-filter output SNR of the whitened residual against the unit-
norm nulled model. It is an amplitude ratio; residual_snr_db is 20*log10 of
its peak and is what the gate (5x the complex-noise std = 14 dB) compares.

No template bank. Because r is already in the nulled space and Pi_perp is
Hermitian and idempotent, <Pi_perp S, r> = <S, r>, and every template is a
profile over the operator's quadrature nodes: S_j = sum_i p(x_i - x_j) dx E_i.
So one pass computes the point-evidence vector eps_i = a_tx(x_i)^H r
conj(a_rx(x_i)) (two matvecs, 17 ms), and each kind's numerator is a 1-D
convolution of eps with its profile -- the centroid map IS eps. Denominators
||Pi_perp S_j||^2 = ||S_j||^2 - ||B^H S_j||^2 are residual-independent and
cached per (operator, whitener) as exact quadratic forms in the NULLED Gram
G_perp = G - C C^H (an edge is 99.7 % inside the clutter span, so any
approximation of ||S||^2 - ||B^H S||^2 is swamped by cancellation).

"Strongest isolated" is the highest local maximum of any kind with no other
local maximum of any kind within 3w above -6 dB of it; the search falls
through to the next peak, and if none is isolated the best is returned with
``Candidate.isolated = False``. What to do with a peak that is the residue of
an already-peeled primitive is the split guard's job (spec 4.3, step 4).
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
from scipy.linalg import matmul_toeplitz
from scipy.special import erf

from ..forward.operator import SUPPORT_SIGMAS
from ..units import Q_, Quantity, db_from_amplitude_ratio

NULLED_TOL = 1e-6          # residual must live in the nulled space to this relative level
DEGENERATE_REL = 1e-8      # a template keeping < this fraction of its energy after the null is not a candidate
ISOLATION_W = 3.0          # no comparable peak within this many w ...
ISOLATION_INNER_W = 1.5    # ... beyond this: nulling turns the PSF into a Mexican hat whose
                           # shoulders (-3 dB, ~1 w out) are part of the feature, not rivals
ISOLATION_DB = -6.0        # "comparable" = above this level relative to the peak


@dataclass(frozen=True)
class Candidate:
    x: Quantity
    evidence: float                 # matched-filter SNR (amplitude ratio, not dB)
    kind: str                       # "centroid" | "boundary" | "blob"
    width: Quantity | None = None   # blob width / edge sigma used for the template
    isolated: bool = True
    node: int = -1
    rival: "Candidate | None" = None   # when not isolated: the strongest same-kind rival peak


@dataclass(frozen=True)
class EvidenceMap:
    values: np.ndarray              # (N,) amplitude-ratio evidence per node
    kind: str
    width: Quantity | None
    grid_um: np.ndarray


def _check_grid(operator, grid: Quantity) -> None:
    g = np.asarray(grid.to("um").magnitude, dtype=float).reshape(-1)
    if g.shape != operator.grid.shape or not np.allclose(g, operator.grid, rtol=0, atol=1e-6):
        raise ValueError("detect: grid must be the operator's quadrature grid")


def _check_nulled(whitener, r: np.ndarray) -> None:
    v = r.reshape(-1)
    nr = np.linalg.norm(v)
    if nr > 0 and np.linalg.norm(whitener.basis.conj().T @ v) > NULLED_TOL * nr:
        raise ValueError("detect: residual is not in the nulled space -- pass Pi_perp r (projection consistency)")


def point_evidence(operator, r: np.ndarray) -> np.ndarray:
    """eps_j = a_tx(x_j)^H r conj(a_rx(x_j)) over the grid: <E_j, r> for every node."""
    T = r @ operator.A_rx.conj()                       # (M, N)
    return np.einsum("mj,mj->j", operator.A_tx.conj(), T)


def _basis_coefficients(operator, whitener) -> np.ndarray:
    """C (N, Nc): C[j, k] = <B_k, E_j> = a_j^T conj(B_k) b_j with B_k the k-th basis column
    as an (M, Q) matrix -- one einsum, no (M, Q, N) intermediate."""
    M, Q = operator.shape
    N = operator.n_nodes
    Bk = whitener.basis.conj().T.reshape(-1, M, Q)                              # (Nc, M, Q)
    Nc = Bk.shape[0]
    C = np.empty((N, Nc), dtype=complex)
    chunk = max(1, int(8e6 // (Q * N)))          # keep the (c, Q, N) intermediate near 128 MB
    for s in range(0, Nc, chunk):
        e = min(Nc, s + chunk)
        T = np.matmul(Bk[s:e].transpose(0, 2, 1), operator.A_tx)               # (c, Q, N): sum over m
        C[:, s:e] = np.einsum("kqj,qj->jk", T, operator.A_rx)                   # sum over q
    return C


def _profile_matrix(operator, kind: str, width_um: float) -> np.ndarray:
    """P (N, N) with P[j, i] = profile(x_i - x_j): the template centred on node j."""
    x = operator.grid
    D = x[None, :] - x[:, None]
    if kind == "blob":
        u = D / width_um
        return np.where(np.abs(u) <= SUPPORT_SIGMAS, np.exp(-0.5 * u**2), 0.0)
    if kind == "boundary":
        return erf(D / (np.sqrt(2.0) * width_um))
    raise ValueError(f"unknown kind {kind!r}")


def _cache(operator, whitener) -> dict:
    """Per (operator, whitener): the NULLED Gram G_perp[i, k] = <Pi_perp E_i, Pi_perp E_k>
    = G - C C^H. Every template norm is an exact quadratic form in it -- no subtraction
    of two large numbers (an edge is 99.7 % inside the clutter span, so ||S||^2 -
    ||B^H S||^2 would need the parts to ~1e-5 relative; the nulled Gram needs nothing)."""
    store = operator.__dict__.setdefault("_detect_cache", {})
    entry = store.get("base")
    if entry is None or entry[0]() is not whitener:
        C = _basis_coefficients(operator, whitener)
        entry = (weakref.ref(whitener), {"gram_perp": operator.gram - C @ C.conj().T, "kinds": {}})
        store["base"] = entry
    return entry[1]


def _kind_entry(operator, whitener, kind: str, width: Quantity | None) -> dict:
    """Per-kind cached (P, den2): the profile matrix and ||Pi_perp S_j||^2 for every node,
    exact (P @ G_perp at N = 1200 is ~0.2 s with BLAS; cached per operator and whitener)."""
    base = _cache(operator, whitener)
    Gp = base["gram_perp"]
    G = operator.gram
    if kind == "centroid":
        key = ("centroid", None)
        if key not in base["kinds"]:
            den2 = np.real(np.diag(Gp)).copy()
            raw2 = np.real(np.diag(G))
            base["kinds"][key] = _finish_entry(None, den2, raw2)
        return base["kinds"][key]
    if width is None:
        raise ValueError(f"kind {kind!r} needs a width")
    w_um = float(width.to("um").magnitude)
    key = (kind, round(w_um, 6))
    if key not in base["kinds"]:
        P = _profile_matrix(operator, kind, w_um)
        # P is Toeplitz (P[j, i] = p(x_i - x_j)), so P @ G_perp is an FFT product: N^2 log N
        # instead of the dense N^3, identical to roundoff.
        den2 = operator.dx**2 * np.real(np.sum(matmul_toeplitz((P[:, 0], P[0, :]), Gp) * P.conj(), axis=1))
        raw2 = operator.dx**2 * np.real(np.sum(matmul_toeplitz((P[:, 0], P[0, :]), G) * P.conj(), axis=1))
        base["kinds"][key] = _finish_entry(P, den2, raw2)
    return base["kinds"][key]


def _finish_entry(P, den2: np.ndarray, raw2: np.ndarray) -> dict:
    """Mark nodes whose template is effectively inside the clutter span as invalid.

    An edge template centred near the ROI boundary is a constant over the ROI --
    the k = 0 clutter mode -- and survives the null at ~1e-15 of its norm. Fitting
    such a template explains a tiny nulled component with an astronomical
    amplitude, and projecting the resulting model leaves roundoff far above the
    residual. Those nodes get zero evidence and can never be candidates.
    """
    valid = den2 > DEGENERATE_REL * raw2
    floor = 1e-12 * float(np.max(den2))
    return {"P": P, "den2": np.maximum(den2, floor), "valid": valid, "raw2": raw2}


def evidence_map(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float, kind: str,
                 width: Quantity | None = None) -> EvidenceMap:
    """Evidence e_j for templates of ``kind`` (fixed ``width``) centred on every node."""
    _check_grid(operator, grid)
    _check_nulled(whitener, r)
    eps = point_evidence(operator, r)
    entry = _kind_entry(operator, whitener, kind, width)
    num = eps if kind == "centroid" else operator.dx * (entry["P"] @ eps)
    values = np.where(entry["valid"], np.abs(num) / (np.sqrt(entry["den2"]) * sigma), 0.0)
    return EvidenceMap(values=values, kind=kind, width=width, grid_um=operator.grid)


def _local_maxima(v: np.ndarray) -> np.ndarray:
    m = np.zeros(v.shape, dtype=bool)
    m[1:-1] = (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])
    m[0] = v[0] > v[1]
    m[-1] = v[-1] > v[-2]
    return np.flatnonzero(m)


def strongest_isolated(evidence: dict, grid: Quantity, w: Quantity, kinds, exclude=None) -> Candidate:
    """Highest local maximum over ``kinds`` with no comparable peak OF THE SAME KIND in the
    1.5-3 w annulus. Cross-kind peaks are not rivals: one source shows up in every kind's map,
    and an edge template answers a point source with two offset peaks. The search falls
    through only to peaks within 6 dB of the best; otherwise the best is returned flagged
    ``isolated=False`` with its strongest rival attached, for the split guard (or, without
    one, the peel stops). ``exclude`` = [(x_um, radius_um)] masks suppressed neighbourhoods."""
    peaks = []
    for k in kinds:
        em = evidence[k]
        for j in _local_maxima(em.values):
            x = em.grid_um[j]
            if em.values[j] > 0 and not any(abs(x - xs) <= rad for xs, rad in (exclude or [])):
                peaks.append((float(em.values[j]), int(j), k, em.width, x))
    if not peaks:
        raise ValueError("no local maxima in the evidence maps")
    peaks.sort(key=lambda p: -p[0])
    w_um = float(w.to("um").magnitude)
    outer, inner = ISOLATION_W * w_um, ISOLATION_INNER_W * w_um
    thresh = 10 ** (ISOLATION_DB / 20.0)
    best = peaks[0][0]

    def rivals_of(val, k, x):
        return [p for p in peaks if p[2] == k and inner < abs(p[4] - x) <= outer and p[0] > thresh * val]

    for val, j, k, width, x in peaks:
        if val < thresh * best:
            break
        if not rivals_of(val, k, x):
            return Candidate(Q_(x, "um"), val, k, width, True, j)
    val, j, k, width, x = peaks[0]
    rv = max(rivals_of(val, k, x), key=lambda p: p[0])
    rival = Candidate(Q_(rv[4], "um"), rv[0], rv[2], rv[3], False, rv[1])
    return Candidate(Q_(x, "um"), val, k, width, False, j, rival)


def residual_snr_db(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float, *,
                    kinds=("centroid",), widths: dict | None = None) -> float:
    """Peak evidence over the grid and ``kinds``, in amplitude dB. Compared against gate_z_db."""
    widths = widths or {}
    best = 0.0
    for k in kinds:
        best = max(best, float(np.max(evidence_map(r, operator, whitener, grid, sigma, k, widths.get(k)).values)))
    return float(db_from_amplitude_ratio(best)) if best > 0 else -np.inf
