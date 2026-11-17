"""Frames over blocks: one medium whose scatterers move a little differently in every block.

A block's matrix is the medium's echo with every scatterer where that block finds it:

    Y_b = sum_s chi_s E(r_s + [U_b + u_b(x_s)] z),

U_b a displacement of the whole medium (heartbeat, breathing: micrometres) and u_b(x) the small
fields on top of it (clutter modes of nanometres, the patches that respond to the stimulus, a
vessel that pulses). Drawing 30,000 such matrices from the scatterers is a pass through the
steering for each. They are instead exact sums of a few fixed matrices with time courses:

* **In U, exactly.** A micrometre is not small: 2 k U is 0.016 rad per um, and a third-order
  term of a 10 um motion is still tens of nm-equivalents. So nothing is expanded in U. The
  medium is displaced to K Chebyshev nodes of the range U covers, and a frame at any U is the
  Lagrange interpolant through them. The echo is an entire function of U of bandwidth 2 k, so
  the interpolation error falls faster than any power of 1 / K (tests: 1e-9 of the change).
* **In the small fields, to first order**, on the medium AT each node: the change per unit of
  each field is ``Tissue.change`` of the displaced medium, so the cross term (a clutter mode
  riding on the bulk motion) is in. What is dropped is the square of the small fields, k u of
  them: 6.5e-5 of an 8 nm clutter. A field that is not small (a vessel pulsing by a
  micrometre) is given a second, quadratic entry: ``Tissue.curvature`` with the square of its
  course.

``FrameModel.patterns()`` are those matrices and ``courses(bulk, coefficients)`` their time
courses; a regression lock-in (acquisition.lockin) acts on the courses. ``frame`` and ``exact``
give single frames both ways, which is how the reduction is tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asterism.synth.scatter import displaced

from .medium import axial
from .scene import Tissue


def chebyshev_nodes(u_max: float, k: int) -> np.ndarray:
    """(k,) Chebyshev nodes of [-u_max, u_max]; the single node 0 when there is no range."""
    if not u_max > 0 or int(k) <= 1:
        return np.zeros(1)
    i = np.arange(int(k))
    return float(u_max) * np.cos(np.pi * (2 * i + 1) / (2 * int(k)))


def lagrange_weights(nodes: np.ndarray, u) -> np.ndarray:
    """(len(u), K) weights of the interpolant through ``nodes`` at the points ``u`` (barycentric
    form; a point on a node gets that node's weight alone)."""
    x = np.atleast_1d(np.asarray(u, dtype=float))
    n = np.asarray(nodes, dtype=float)
    if n.size == 1:
        return np.ones((x.size, 1))
    scale = 4.0 / (n.max() - n.min())                              # keeps the products of differences near 1
    bary = 1.0 / np.array([np.prod(scale * (n[j] - np.delete(n, j))) for j in range(n.size)])
    d = x[:, None] - n[None, :]
    hit = d == 0.0
    d[hit] = 1.0
    w = bary[None, :] / d
    w = w / w.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    w[rows] = hit[rows].astype(float)
    return w


@dataclass(eq=False)
class FrameModel:
    tissue: Tissue
    nodes_nm: np.ndarray           # (K,) bulk displacement nodes
    rest: np.ndarray               # (K, M, Q) the medium displaced as a whole to each node
    fields: np.ndarray             # (K, F, M, Q) the change per unit of each small field, on that medium
    weights: np.ndarray            # (F, S) each field's displacement per unit coefficient at the scatterers (nm);
                                   # a quadratic entry carries the squared profile and is driven by the squared course
    quadratic: tuple               # per field: -1, or the index of the linear field whose square it is
    names: tuple

    @property
    def n_fields(self) -> int:
        return int(self.fields.shape[1])

    @property
    def n_patterns(self) -> int:
        return int(self.nodes_nm.size * (1 + self.n_fields))

    def patterns(self) -> np.ndarray:
        """(P, M * Q): the K resting matrices, then for each node its F field matrices."""
        K, F = self.nodes_nm.size, self.n_fields
        return np.concatenate([self.rest.reshape(K, -1), self.fields.reshape(K * F, -1)], axis=0)

    def courses(self, bulk_nm, coefficients) -> np.ndarray:
        """(N, P) time courses of :meth:`patterns` for a bulk course (N,) and field coefficients
        (N, F)."""
        L = lagrange_weights(self.nodes_nm, bulk_nm)                         # (N, K)
        c = np.atleast_2d(np.asarray(coefficients, dtype=float))
        return np.concatenate([L, (L[:, :, None] * c[:, None, :]).reshape(L.shape[0], -1)], axis=1)

    def frame(self, bulk_nm: float, coefficients) -> np.ndarray:
        """(M, Q) one frame through the reduction."""
        z = self.courses([bulk_nm], np.asarray(coefficients, dtype=float)[None, :])[0]
        return (z @ self.patterns()).reshape(self.rest.shape[1:])

    def exact(self, bulk_nm: float, coefficients) -> np.ndarray:
        """(M, Q) the same frame from the scatterers: every one moved by the bulk displacement
        plus the linear fields' displacements (a quadratic entry is part of its linear field's
        exact displacement, so it is skipped here)."""
        c = np.asarray(coefficients, dtype=float)
        linear = [f for f in range(self.n_fields) if self.quadratic[f] < 0]
        u = float(bulk_nm) + sum(c[f] * self.weights[f] for f in linear)
        return self.tissue.displaced(u)


def build(tissue: Tissue, weights, names, *, u_max_nm: float = 0.0, k: int = 9, quadratic=()) -> FrameModel:
    """A frame model for ``tissue``. ``weights`` (F0, S) are the linear fields; ``quadratic`` lists
    indices of those whose square is to be carried as well (appended after the linear ones)."""
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    quad = [int(i) for i in quadratic]
    nodes = chebyshev_nodes(float(u_max_nm), int(k))
    rest, fields = [], []
    for U in nodes:
        t = tissue if U == 0.0 else Tissue(tissue.aperture, tissue.lam, displaced(tissue.scatterers, axial(float(U))),
                                           tissue.gain_tx, tissue.gain_rx, tissue.h_nm)
        rest.append(t.rest())
        fields.append(np.concatenate([t.changes(w)] + ([np.stack([t.curvature(w[i] ** 2) for i in quad])] if quad else []), axis=0))
    all_w = np.concatenate([w, np.stack([w[i] ** 2 for i in quad])], axis=0) if quad else w
    return FrameModel(tissue=tissue, nodes_nm=nodes, rest=np.stack(rest), fields=np.stack(fields), weights=all_w,
                      quadratic=tuple([-1] * w.shape[0] + quad), names=tuple(list(names) + [f"{names[i]}^2" for i in quad]))
