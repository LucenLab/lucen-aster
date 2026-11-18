"""Point scatterers: the medium of the independent data path.

A scatterer is a position and a reflectivity strength ``chi`` (docs/design/measurement_chain.md,
section 2.1). The harness has no scatterer: it takes a displacement as a source strength.
Here the displacement moves a scatterer and the echo changes because the path lengths do.

Three media, all on the focal line (the harness's geometry; a medium with depth is a
separate milestone):

``isolated``  point scatterers at given lateral positions.
``sheet``     one scatterer per quadrature node with ``chi = density * dx``: the uniformly
              reflecting thin sheet that ``Operator.response`` describes. ``dx`` is in um, the
              harness's internal unit, so ``sheet(grid, z, f)`` reproduces ``response(f)``.
``diffuse``   scatterers at random lateral positions with zero-mean Gaussian reflectivity:
              speckle. ``chi`` has variance L / n, i.e. unit variance per um of line, so the
              expected echo power per unit length does not depend on how many are drawn.

Real ``chi`` is the physical case (an impedance contrast of either sign). Complex values are
accepted because a slab thinner than the depth of field collapses onto the line as a
complex reflectivity, and because the plumbing tests carry the harness's complex amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..units import Q_, Quantity, quantities, require_quantity


@dataclass(frozen=True, eq=False)
class Scatterers:
    positions: Quantity          # (S, 3) [length]
    chi: np.ndarray              # (S,) reflectivity strength

    def __post_init__(self):
        require_quantity(self.positions, "[length]", "positions")
        p = np.asarray(self.positions.magnitude)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"positions must be (S, 3); got {p.shape}")
        chi = np.asarray(self.chi)
        if chi.shape != (p.shape[0],):
            raise ValueError(f"chi must have shape ({p.shape[0]},); got {chi.shape}")
        object.__setattr__(self, "chi", chi)

    @property
    def n(self) -> int:
        return int(self.chi.size)


def _on_line(x_um: np.ndarray, depth: Quantity) -> Quantity:
    pts = np.zeros((x_um.size, 3))
    pts[:, 0] = x_um
    pts[:, 2] = float(depth.to("um").magnitude)
    return Q_(pts, "um")


@quantities(x="[length]", depth="[length]")
def isolated(x: Quantity, depth: Quantity, chi=1.0) -> Scatterers:
    """Point scatterers at lateral positions ``x`` (scalar or (S,)) on the line at ``depth``."""
    x_um = np.atleast_1d(np.asarray(x.to("um").magnitude, dtype=float))
    c = np.broadcast_to(np.asarray(chi), x_um.shape).copy()
    return Scatterers(_on_line(x_um, depth), c)


@quantities(nodes="[length]", depth="[length]")
def sheet(nodes: Quantity, depth: Quantity, density=1.0) -> Scatterers:
    """One scatterer per node of a uniform grid, ``chi_j = density_j * dx`` with dx in um.
    ``density`` is a reflectivity per um of line: a scalar (uniform sheet) or one value per node."""
    x_um = np.asarray(nodes.to("um").magnitude, dtype=float).reshape(-1)
    if x_um.size < 2:
        raise ValueError("a sheet needs at least two nodes")
    d = np.diff(x_um)
    if not np.allclose(d, d[0], rtol=1e-9, atol=0):
        raise ValueError("a sheet needs a uniform grid")
    dens = np.broadcast_to(np.asarray(density), x_um.shape)
    return Scatterers(_on_line(x_um, depth), dens * float(d[0]))


@quantities(roi="[length]", depth="[length]")
def diffuse(roi: Quantity, depth: Quantity, n: int, rng: np.random.Generator, *,
            complex_chi: bool = False) -> Scatterers:
    """``n`` scatterers uniform over ``roi`` (2,) on the line at ``depth``; ``chi`` Gaussian with
    variance L / n (L in um). Draw order: positions, then reflectivities (real part first)."""
    x0, x1 = np.sort(np.asarray(roi.to("um").magnitude, dtype=float).reshape(2))
    x_um = rng.uniform(x0, x1, size=int(n))
    scale = np.sqrt((x1 - x0) / int(n))
    if complex_chi:
        chi = (rng.normal(size=int(n)) + 1j * rng.normal(size=int(n))) * (scale / np.sqrt(2.0))
    else:
        chi = rng.normal(size=int(n)) * scale
    return Scatterers(_on_line(x_um, depth), chi)


@quantities(displacement="[length]")
def displaced(s: Scatterers, displacement: Quantity) -> Scatterers:
    """The same scatterers moved by ``displacement``: one vector (3,) for all, or (S, 3)."""
    d = np.asarray(displacement.to("um").magnitude, dtype=float)
    if d.shape not in ((3,), (s.n, 3)):
        raise ValueError(f"displacement must be (3,) or ({s.n}, 3); got {d.shape}")
    return Scatterers(Q_(s.positions.to("um").magnitude + d, "um"), s.chi)


def combine(*parts: Scatterers) -> Scatterers:
    """One medium from several: echoes add (single scattering)."""
    if not parts:
        raise ValueError("nothing to combine")
    pos = np.concatenate([p.positions.to("um").magnitude for p in parts], axis=0)
    chi = np.concatenate([np.asarray(p.chi, dtype=complex if any(np.iscomplexobj(q.chi) for q in parts) else float)
                          for p in parts])
    return Scatterers(Q_(pos, "um"), chi)
