"""Matrix-free detection on a patch: a ranking map, then exact re-scoring of its top peaks.

Evidence at node j is the same quantity as in 1-D (estimator/detect.py),

    e_j = |<Pi_perp E_j, r>| / (||Pi_perp E_j|| sigma),

but the patch has 4e4 nodes where the line had 1200, and the 1-D route to the denominators --
the nulled node Gram G - C C^H -- would be 25.6 GB. Nothing N x N is formed here:

numerator
    r is already in the nulled space, so <Pi_perp E_j, r> = <E_j, r> = a_j^H r conj(b_j):
    one (M, Q) @ (Q, N) product and a column sum (detect.point_evidence, reused).
denominator
    ||Pi_perp E_j||**2 = |a_j|**2 |b_j|**2 - sum_k |C_jk|**2 with C_jk = <B_k, E_j> the
    clutter coefficients, an (N, Nc) table built once per (operator, null): Nc products of
    the numerator's size. A point response keeps at least ~80 % of its energy through the
    null, so the subtraction is benign (for an edge it is a cancellation: stage 2).
ranking, then re-scoring
    The table uses the BASE clutter columns only (37 on the patch). A null extended by the
    leak projection or by accepted-gain directions has hundreds of columns, and a table that
    wide costs minutes; with such a null the map is a ranking, an under-estimate of the
    evidence wherever the extension removes signal. Its ``RESCORE_TOP`` highest local maxima
    (8-neighbourhood) are then re-scored EXACTLY -- the node's own response through the
    whitener's projector, the brute-force formula -- after walking each uphill on the exact
    evidence to the local maximum it leads to (the two maps' peaks can sit a node apart),
    and every decision (the gate, the strongest isolated peak, its rivals) reads those
    values, never the map. With an unextended null the map is already exact and re-scoring
    changes round-off only.

Isolation is the 1-D rule with the Euclidean distance: the strongest local maximum with no
comparable same-kind peak (above -6 dB of it) in the annulus 1.5-3 w. Rivals are looked for
among the re-scored peaks, which is every peak that can matter: a rival has to be within
12 dB of the best.

With a one-row grid every step is the 1-D one (tests/test_operator2d.py).
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np

from ..units import Q_, Quantity, db_from_amplitude_ratio
from . import detect
from .detect import DEGENERATE_REL, ISOLATION_DB, ISOLATION_INNER_W, ISOLATION_W

RESCORE_TOP = 64           # local maxima of the ranking map that are re-scored exactly
CLIMB_STEPS = 8            # nodes a ranking peak may move to reach the exact local maximum


@dataclass(frozen=True)
class Candidate2D:
    x: Quantity
    y: Quantity
    evidence: float                 # exact matched-filter SNR (amplitude ratio, not dB)
    kind: str = "centroid"
    width: Quantity | None = None
    isolated: bool = True
    node: int = -1
    rival: "Candidate2D | None" = None   # when not isolated: the strongest rival peak


@dataclass(frozen=True)
class EvidenceMap2D:
    values: np.ndarray              # (N,) ranking evidence per node; the evidence itself when ``exact``
    kind: str
    width: Quantity | None
    grid_um: np.ndarray             # (N, 2)
    shape: tuple                    # (n_y, n_x): values.reshape(shape) is the image
    peaks: tuple                    # ((exact evidence, node), ...): the re-scored top local maxima, strongest first
    exact: bool                     # the null is unextended: ``values`` needs no re-scoring

    @property
    def peak(self) -> float:
        """The largest exact evidence (0 when the map has no positive local maximum)."""
        return self.peaks[0][0] if self.peaks else 0.0


def _check_grid(operator, grid: Quantity) -> None:
    g = np.asarray(grid.to("um").magnitude, dtype=float)
    if g.shape != operator.grid.shape or not np.allclose(g, operator.grid, rtol=0, atol=1e-6):
        raise ValueError("detect2d: grid must be the operator's quadrature grid, (N, 2) row-major")


def base_columns(whitener) -> int:
    """Leading columns of the whitener's basis that are the clutter modes themselves (an
    extension appends its directions after them: whiten.extend_with_directions)."""
    n = int(whitener.n_base_modes)
    return whitener.n_clutter_modes if n < 0 else min(n, whitener.n_clutter_modes)


def basis_coefficients(operator, whitener, n_cols: int | None = None) -> np.ndarray:
    """C (N, n_cols): C[j, k] = <B_k, E_j> = a_j^T conj(B_k) b_j for the first ``n_cols``
    basis columns -- the arithmetic of detect._basis_coefficients, no (M, Q, N) intermediate."""
    M, Q = operator.shape
    N = operator.n_nodes
    Nc = whitener.n_clutter_modes if n_cols is None else int(n_cols)
    Bk = whitener.basis_H[:Nc].reshape(-1, M, Q)                               # (Nc, M, Q)
    C = np.empty((N, Nc), dtype=complex)
    chunk = max(1, int(8e6 // (Q * N)))          # keep the (c, Q, N) intermediate near 128 MB
    for s in range(0, Nc, chunk):
        e = min(Nc, s + chunk)
        T = np.matmul(Bk[s:e].transpose(0, 2, 1), operator.A_tx)               # (c, Q, N): sum over m
        C[:, s:e] = np.einsum("kqj,qj->jk", T, operator.A_rx)                   # sum over q
    return C


def _table(operator, whitener) -> dict:
    """Per (operator, base null): the node denominators ||Pi_base E_j||**2, cached on the
    operator. A whitener extended from the same base reuses the table (its base columns are
    compared, 10 MB, not recomputed)."""
    store = operator.__dict__.setdefault("_detect2d_cache", {})
    n_base = base_columns(whitener)
    entry = store.get("base")
    if entry is not None:
        ref, base, table = entry
        if ref() is whitener or (base.shape[1] == n_base and np.array_equal(base, whitener.basis[:, :n_base])):
            return table
    C = basis_coefficients(operator, whitener, n_base)
    raw2 = operator.node_norm2
    den2 = raw2 - np.sum(np.abs(C) ** 2, axis=1)
    # a template (almost) inside the clutter span is not a candidate (detect._finish_entry)
    table = {"den2": np.maximum(den2, 1e-12 * float(np.max(den2))), "valid": den2 > DEGENERATE_REL * raw2,
             "raw2": raw2, "n_cols": n_base}
    store["base"] = (weakref.ref(whitener), whitener.basis[:, :n_base], table)
    return table


def local_maxima(values: np.ndarray, shape: tuple) -> np.ndarray:
    """Nodes that exceed their (up to 8) neighbours: strictly those before them in row-major
    order, weakly those after -- the 1-D rule (left strict, right weak) on a one-row grid."""
    n_y, n_x = shape
    v = np.asarray(values, dtype=float).reshape(n_y, n_x)
    p = np.full((n_y + 2, n_x + 2), -np.inf)
    p[1:-1, 1:-1] = v
    m = np.ones((n_y, n_x), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = p[1 + dy:1 + dy + n_y, 1 + dx:1 + dx + n_x]
            m &= (v > nb) if (dy < 0 or (dy == 0 and dx < 0)) else (v >= nb)
    return np.flatnonzero(m.reshape(-1))


def top_peaks(values: np.ndarray, shape: tuple, top: int = RESCORE_TOP) -> np.ndarray:
    """The ``top`` highest positive local maxima of a map, strongest first (node indices)."""
    lm = local_maxima(values, shape)
    lm = lm[values[lm] > 0]
    return lm[np.argsort(-values[lm], kind="stable")[:int(top)]]


def rescore(nodes, r: np.ndarray, operator, whitener, sigma: float) -> np.ndarray:
    """Exact evidence at ``nodes``: |<Pi_perp E_j, r>| / (||Pi_perp E_j|| sigma) with each
    node's own response through the whitener's projector -- ``whitener.apply_model`` on a
    stack of responses (tests/test_peel2d.py holds it equal to the node-by-node call). Zero
    for a template inside the null."""
    nodes = np.asarray(nodes, dtype=int).reshape(-1)
    rv = np.asarray(r).reshape(-1)
    M, Q = operator.shape
    out = np.zeros(nodes.size)
    for s in range(0, nodes.size, RESCORE_TOP):
        js = nodes[s:s + RESCORE_TOP]
        E = (operator.A_tx[:, js][:, None, :] * operator.A_rx[:, js][None, :, :]).reshape(M * Q, js.size)
        T = E - whitener.basis @ (whitener.basis_H @ E)
        n2 = np.einsum("ij,ij->j", T.conj(), T).real
        ok = n2 > DEGENERATE_REL * np.einsum("ij,ij->j", E.conj(), E).real
        num = np.abs(T.conj().T @ rv)
        out[s:s + js.size] = np.where(ok, num / (np.sqrt(np.where(ok, n2, 1.0)) * sigma), 0.0)
    return out


def _neighbours(node: int, shape: tuple) -> list:
    n_y, n_x = shape
    iy, ix = divmod(int(node), n_x)
    return [(iy + dy) * n_x + ix + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dy or dx) and 0 <= iy + dy < n_y and 0 <= ix + dx < n_x]


def climb(nodes, r: np.ndarray, operator, whitener, sigma: float) -> tuple:
    """Follow each node uphill on the EXACT evidence to a local maximum of it.

    A ranking map and the exact map differ by a factor that varies across a mainlobe, so a
    peak of one can sit a node away from the peak of the other; re-scoring the ranking peak
    alone would then report the evidence one node off the maximum. Returns (nodes, evidence)
    of the distinct exact local maxima reached, strongest first."""
    known: dict = {}

    def exact(js) -> None:
        new = sorted(set(int(j) for j in js) - known.keys())
        if new:
            known.update(zip(new, rescore(new, r, operator, whitener, sigma)))

    current = [int(j) for j in nodes]
    exact(current)
    for _ in range(CLIMB_STEPS):
        ring = {j: _neighbours(j, operator.grid_shape) for j in set(current)}
        exact([n for v in ring.values() for n in v])
        step = {j: max(v, key=lambda n: known[n]) for j, v in ring.items() if v}
        moved = [step[j] if j in step and known[step[j]] > known[j] else j for j in current]
        if moved == current:
            break
        current = moved
    reached = sorted(set(current), key=lambda j: (-known[j], j))
    return np.array(reached, dtype=int), np.array([known[j] for j in reached])


def evidence_map(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float, kind: str = "centroid",
                 width: Quantity | None = None, *, top: int = RESCORE_TOP) -> EvidenceMap2D:
    """Ranking evidence for a centroid on every node, with its ``top`` peaks re-scored exactly
    (and, when the null is extended, moved to the exact local maximum they lead to)."""
    if kind != "centroid":
        raise NotImplementedError(f"kind {kind!r}: two-dimensional detection holds centroids only (stage 1)")
    _check_grid(operator, grid)
    detect._check_nulled(whitener, r)
    eps = detect.point_evidence(operator, r)
    table = _table(operator, whitener)
    values = np.where(table["valid"], np.abs(eps) / (np.sqrt(table["den2"]) * sigma), 0.0)
    exact = whitener.n_clutter_modes == table["n_cols"]
    nodes = top_peaks(values, operator.grid_shape, top)
    if exact:
        scores = rescore(nodes, r, operator, whitener, sigma)
    else:
        nodes, scores = climb(nodes, r, operator, whitener, sigma)
    order = np.argsort(-scores, kind="stable")
    peaks = tuple((float(scores[i]), int(nodes[i])) for i in order if scores[i] > 0)
    return EvidenceMap2D(values=values, kind=kind, width=width, grid_um=operator.grid, shape=operator.grid_shape,
                         peaks=peaks, exact=exact)


def _candidate(p: tuple, isolated: bool, rival=None) -> Candidate2D:
    val, j, k, width, x, y = p
    return Candidate2D(Q_(x, "um"), Q_(y, "um"), val, k, width, isolated, j, rival)


def strongest_isolated(evidence: dict, grid: Quantity, w: Quantity, kinds, exclude=None) -> Candidate2D:
    """Highest re-scored peak over ``kinds`` with no comparable peak OF THE SAME KIND in the
    1.5-3 w annulus around it (Euclidean). As in 1-D the search falls through only to peaks
    within 6 dB of the best; otherwise the best is returned flagged ``isolated=False`` with its
    strongest rival attached. ``exclude`` = [((x_um, y_um), radius_um)] masks neighbourhoods."""
    peaks = []
    for k in kinds:
        em = evidence[k]
        for val, j in em.peaks:
            x, y = float(em.grid_um[j, 0]), float(em.grid_um[j, 1])
            if val > 0 and not any(np.hypot(x - c[0], y - c[1]) <= rad for c, rad in (exclude or [])):
                peaks.append((float(val), int(j), k, em.width, x, y))
    if not peaks:
        raise ValueError("no local maxima in the evidence maps")
    peaks.sort(key=lambda p: -p[0])
    w_um = float(w.to("um").magnitude)
    outer, inner = ISOLATION_W * w_um, ISOLATION_INNER_W * w_um
    thresh = 10 ** (ISOLATION_DB / 20.0)
    best = peaks[0][0]

    def rivals_of(p):
        return [q for q in peaks if q[2] == p[2] and inner < np.hypot(q[4] - p[4], q[5] - p[5]) <= outer
                and q[0] > thresh * p[0]]

    for p in peaks:
        if p[0] < thresh * best:
            break
        if not rivals_of(p):
            return _candidate(p, True)
    rv = max(rivals_of(peaks[0]), key=lambda q: q[0])
    return _candidate(peaks[0], False, _candidate(rv, False))


def residual_snr_db(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float, *,
                    kinds=("centroid",), widths: dict | None = None) -> float:
    """Peak exact evidence over the patch and ``kinds``, in amplitude dB. Compared against gate_z_db."""
    widths = widths or {}
    best = max(evidence_map(r, operator, whitener, grid, sigma, k, widths.get(k)).peak for k in kinds)
    return float(db_from_amplitude_ratio(best)) if best > 0 else -np.inf
