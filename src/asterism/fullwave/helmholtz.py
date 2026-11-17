"""2-D frequency-domain Helmholtz solver for a heterogeneous fluid, with PML boundaries.

Why. The forward model of the harness (forward/steering.py, forward/skull.py) is free-space
steering times one complex gain per element. Whether a skull acts like that is the premise
under test, so the truth has to come from somewhere that does not assume it: this solver
gives the Green's function of

    div( (rho0 / rho) grad p ) + (rho0 / rho) k^2 p = -s,        k = omega / c - i alpha,

on an x-z grid (axis 0 lateral, axis 1 depth) for sound speed c, density rho and amplitude
absorption alpha (nepers per length) given at the nodes. rho0 is the density of the reference
cell [0, 0], so in the reference medium the equation reads (laplacian + k^2) G = -delta.

Conventions are those of forward/steering.py: a wave leaving a source carries exp(-i k r)
(time factor exp(+i omega t)). The free-space Green's function is then the complex conjugate
of the textbook (i/4) H0^(1)(k r), that is -(i/4) H0^(2)(k r) (:func:`free_space`), and
absorption makes Im k negative.

Discretisation. The equation is discretised in its weak (energy) form, so the matrix is
complex symmetric by construction and discrete reciprocity is exact: G(a -> b) and G(b -> a)
are the same bilinear form w_b^T A^-1 w_a. Stiffness is a weighted sum of two second-order
Laplacians, the Cartesian star (differences along grid edges, weight a) and the rotated one
(gradients at cell centres from the four corners, weight 1 - a); the mass term is spread
over the node (c), its four edge neighbours (d) and its four diagonal neighbours
(e = (1 - c - 4 d) / 4). With a = 1, c = 1 this is the classical five-point scheme. With
a = 2/3, c = 2/3, d = 1/12 it is the classical fourth-order compact nine-point scheme: the
isotropic nine-point Laplacian plus the mass term k^2 (1 + h^2 laplacian_5 / 12), which
cancels the leading truncation error of a homogeneous medium. No coefficient is fitted. At
7.7 points per wavelength its phase-velocity error is 9.5e-4 against 2.9e-2 for the
five-point scheme (:func:`phase_velocity_error`); the min-max coefficients of Jo, Shin and
Suh (Geophysics 61, 529, 1996; a = 0.5461, c = 0.6248, d = 0.09381), which are optimised
down to four points per wavelength, give 2.5e-3 there and are not used. Density is averaged
arithmetically on edges and cells (flux continuity across an interface that lies between two
nodes); the mass of a pair of nodes is the mean of their k^2 rho0 / rho.

Boundaries. A perfectly matched layer of ``pml_cells`` cells is added on every side by
complex coordinate stretching, s = 1 - i beta (depth / thickness)^3, entering the weak form as
the anisotropic coefficients s_z / s_x and s_x / s_z and the mass factor s_x s_z, all of
which keep the matrix symmetric. The medium is continued into the layer with its edge values,
so a slab that crosses the lateral boundary stays a slab. ``periodic_x`` replaces the lateral
layers by a periodic wrap: with a line of sources along x the problem is then exactly
one-dimensional, which is how plane-wave transmission is validated.

Sources and receivers. A point off the nodes is spread over (or read from) the 4 x 4 nodes
around it with cubic Lagrange weights -- the same weights for injection and for sampling, so
reciprocity survives -- and a point on a node touches that node alone. A unit node source of
the compact scheme radiates 1 / (1 - (k h)^2 / 12) too strongly: the scheme's consistent
right-hand side is (1 + h^2 laplacian / 12) s, not s. Applying that operator to the source
alone would break the symmetry, so its far-field value at the reference wavenumber,
1 - (k_ref h)^2 / 12, multiplies every Green's function instead (``source_scale``; one for
the five-point scheme, whose amplitude error is anisotropic and is left in). One scalar for
all sources: it cancels in every ratio of two fields on the same grid.

The matrix is factorised once (SuperLU, COLAMD column ordering: the default for a
non-symmetric pattern, and far faster here than the minimum-degree orderings) and solved per
source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.special import hankel2

from ..units import Q_, Quantity, quantities

# name -> (a, c, d): weight of the Cartesian Laplacian, mass on the node, mass on each edge
# neighbour. nine_point is the fourth-order compact scheme (module docstring).
STENCILS = {
    "five_point": (1.0, 1.0, 0.0),
    "nine_point": (2.0 / 3.0, 2.0 / 3.0, 1.0 / 12.0),
}
# PML profile s = 1 - i beta (depth / thickness)**PML_ORDER, beta fixed by the continuum
# round-trip reflection at normal incidence. Chosen on a 30 x 30 mm homogeneous grid at 7.7
# points per wavelength: with these two values a 20-cell layer leaves the Green's function
# where a 40-cell layer does (to 1e-6 of the field); order 2 or 1e-6 does not.
PML_ORDER = 3
PML_REFLECTION = 1e-10


def _coefficients(stencil: str) -> tuple:
    if stencil not in STENCILS:
        raise ValueError(f"stencil must be one of {sorted(STENCILS)}; got {stencil!r}")
    a, c, d = STENCILS[stencil]
    return a, c, d, (1.0 - c - 4.0 * d) / 4.0


def stencil_symbols(theta_x, theta_z, stencil: str = "nine_point") -> tuple:
    """(stiffness, mass) symbols for a plane wave advancing ``theta_x``, ``theta_z`` radians
    per cell: in a homogeneous medium the stencil carries it when stiffness = (k h)^2 mass."""
    a, c, d, e = _coefficients(stencil)
    cx, cz = np.cos(theta_x), np.cos(theta_z)
    stiffness = a * (4.0 - 2.0 * cx - 2.0 * cz) + (1.0 - a) * (2.0 - 2.0 * cx * cz)
    mass = c + 2.0 * d * (cx + cz) + 4.0 * e * cx * cz
    return stiffness, mass


def numerical_wavenumber(kh: float, angle: float = 0.0, stencil: str = "nine_point") -> float:
    """k_num h: the phase advance per cell of the plane wave the stencil carries in the
    direction ``angle`` (radians from a grid axis) in a medium with k h = ``kh``."""
    ca, sa = np.cos(angle), np.sin(angle)

    def residual(q: float) -> float:
        s, m = stencil_symbols(q * ca, q * sa, stencil)
        return float(s - kh**2 * m)

    lo, hi = 0.5 * kh, 1.5 * kh
    if not residual(lo) < 0.0 < residual(hi):
        raise ValueError(f"k h = {kh:g} is too coarse for the {stencil} stencil")
    return float(brentq(residual, lo, hi, xtol=1e-15, rtol=1e-14))


def phase_velocity_error(kh: float, stencil: str = "nine_point", n_angles: int = 46) -> float:
    """Largest |c_num / c - 1| over propagation directions (0 to 45 degrees by symmetry)."""
    angles = np.linspace(0.0, np.pi / 4.0, int(n_angles))
    return float(max(abs(kh / numerical_wavenumber(kh, t, stencil) - 1.0) for t in angles))


def free_space(kr, cos_theta=None) -> np.ndarray:
    """Free-space Green's function in the harness convention, for k r = ``kr``.

    Monopole: -(i/4) H0^(2)(k r), the conjugate of the textbook (i/4) H0^(1)(k r). With
    ``cos_theta`` (the cosine between the source's +z normal and the direction to the
    receiver) it is the obliquity source of :func:`greens`, (1 / (i k)) d/dz_source of the
    monopole: -(1/4) H1^(2)(k r) cos(theta), which tends to monopole * cos(theta) far away.
    """
    kr = np.asarray(kr, dtype=float)
    if cos_theta is None:
        return -0.25j * hankel2(0, kr)
    return -0.25 * hankel2(1, kr) * np.asarray(cos_theta, dtype=float)


def _stretch(n: int, p: int, beta: float) -> tuple:
    """(nodes, half nodes) complex stretch factors along an axis of ``n`` physical nodes with
    ``p`` PML cells on each side; the depth into the layer is zero on the physical nodes."""
    total = n + 2 * p
    pos = np.arange(total, dtype=float)

    def s(q: np.ndarray) -> np.ndarray:
        if p == 0:
            return np.ones(q.shape, dtype=complex)
        depth = np.maximum(np.maximum(p - q, q - (n + p - 1)), 0.0) / p
        return 1.0 - 1j * beta * depth**PML_ORDER

    return s(pos), s(pos[:-1] + 0.5)


def _system_matrix(k: np.ndarray, rho: np.ndarray, h: float, rho0: float, sx: tuple, sz: tuple,
                   stencil: str, periodic_x: bool) -> sp.csc_matrix:
    """K - M on the padded grid: stiffness minus mass, both complex symmetric.

    ``k`` (rad per unit length), ``rho``: (NX, NZ) node values; ``h``: spacing in the same
    length unit; ``sx``, ``sz``: (nodes, half nodes) stretch factors. The unknown ordering is
    C order, node (i, j) -> i * NZ + j.
    """
    a, c_w, d_w, e_w = _coefficients(stencil)
    w = (1.0 - a) / 4.0
    NX, NZ = k.shape
    sxn, sxh = sx
    szn, szh = sz
    if periodic_x:
        sxh = np.ones(NX, dtype=complex)

    def lo(u):
        return u if periodic_x else u[:-1]

    def hi(u):
        return np.roll(u, -1, axis=0) if periodic_x else u[1:]

    def nodes_x(e):                       # an edge / cell array along x, summed onto its two nodes
        if periodic_x:
            return e + np.roll(e, 1, axis=0)
        out = np.zeros((e.shape[0] + 1,) + e.shape[1:], dtype=e.dtype)
        out[:-1] += e
        out[1:] += e
        return out

    def nodes_z(e):
        out = np.zeros((e.shape[0], e.shape[1] + 1), dtype=e.dtype)
        out[:, :-1] += e
        out[:, 1:] += e
        return out

    m = (k * h) ** 2 * (rho0 / rho) * sxn[:, None] * szn[None, :]
    rho_x = 0.5 * (lo(rho) + hi(rho))                         # x edges      (NXe, NZ)
    rho_z = 0.5 * (rho[:, :-1] + rho[:, 1:])                  # z edges      (NX, NZ - 1)
    rho_c = 0.5 * (lo(rho_z) + hi(rho_z))                     # cell centres (NXe, NZ - 1)
    A_e = rho0 / rho_x * szn[None, :] / sxh[:, None]
    B_e = rho0 / rho_z * sxn[:, None] / szh[None, :]
    A_c = rho0 / rho_c * szh[None, :] / sxh[:, None]
    B_c = rho0 / rho_c * sxh[:, None] / szh[None, :]

    # the five distinct "diagonals" of the symmetric nine-point matrix
    D0 = a * (nodes_x(A_e) + nodes_z(B_e)) + w * nodes_x(nodes_z(A_c + B_c)) - c_w * m
    Dx = -a * A_e + w * nodes_z(B_c - A_c) - d_w * 0.5 * (lo(m) + hi(m))
    Dz = -a * B_e + w * nodes_x(A_c - B_c) - d_w * 0.5 * (m[:, :-1] + m[:, 1:])
    Dd1 = -w * (A_c + B_c) - e_w * 0.5 * (lo(m)[:, :-1] + hi(m)[:, 1:])
    Dd2 = -w * (A_c + B_c) - e_w * 0.5 * (hi(m)[:, :-1] + lo(m)[:, 1:])

    idx = np.arange(NX * NZ).reshape(NX, NZ)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [D0.ravel()]
    for n1, n2, v in ((lo(idx), hi(idx), Dx), (idx[:, :-1], idx[:, 1:], Dz),
                      (lo(idx)[:, :-1], hi(idx)[:, 1:], Dd1), (hi(idx)[:, :-1], lo(idx)[:, 1:], Dd2)):
        if not np.any(v):                 # the five-point scheme has no diagonal neighbours
            continue
        rows += [n1.ravel(), n2.ravel()]
        cols += [n2.ravel(), n1.ravel()]
        vals += [v.ravel(), v.ravel()]
    n = NX * NZ
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsc()


@dataclass(frozen=True, eq=False)
class Factorisation:
    """A factorised Helmholtz operator: one medium, one frequency, any number of sources."""

    lu: object                  # scipy SuperLU of the (N, N) matrix K - M
    shape: tuple                # (nx, nz) physical nodes
    pml: tuple                  # (px, pz) PML cells added on each side
    h_um: float                 # grid spacing
    origin_um: tuple            # (x, z) of node [0, 0]
    k_ref_um: float             # reference wavenumber omega / c[0, 0], rad per um
    frequency_hz: float
    stencil: str
    periodic_x: bool

    @property
    def spacing(self) -> Quantity:
        return Q_(self.h_um, "um")

    @property
    def n_unknowns(self) -> int:
        return (self.shape[0] + 2 * self.pml[0]) * (self.shape[1] + 2 * self.pml[1])

    @property
    def x(self) -> Quantity:
        return Q_(self.origin_um[0] + self.h_um * np.arange(self.shape[0]), "um")

    @property
    def z(self) -> Quantity:
        return Q_(self.origin_um[1] + self.h_um * np.arange(self.shape[1]), "um")

    @property
    def source_scale(self) -> float:
        """Far-field value of the compact scheme's source operator 1 + h^2 laplacian / 12 at
        the reference wavenumber (module docstring); one for the five-point scheme."""
        return 1.0 - (self.k_ref_um * self.h_um) ** 2 / 12.0 if self.stencil == "nine_point" else 1.0

    def _axis_weights(self, f: np.ndarray, n: int, p: int, periodic: bool, name: str) -> tuple:
        """(indices (m, 4) into the padded axis, cubic Lagrange weights (m, 4)) for fractional
        node coordinates ``f`` along an axis of ``n`` physical nodes and ``p`` PML cells."""
        tol = 1e-9
        if periodic:
            f = np.mod(f, n)
        elif np.any(f < -tol) or np.any(f > n - 1 + tol):
            raise ValueError(f"a point lies outside the grid in {name}")
        else:
            f = np.clip(f, 0.0, n - 1.0)
        i0 = np.floor(f).astype(int)
        t = f - i0
        t = np.where(t < tol, 0.0, t)                    # a point on a node touches that node alone
        wts = np.stack([-t * (t - 1) * (t - 2) / 6.0, (t + 1) * (t - 1) * (t - 2) / 2.0,
                        -(t + 1) * t * (t - 2) / 2.0, (t + 1) * t * (t - 1) / 6.0], axis=1)
        idx = i0[:, None] + np.arange(-1, 3)[None, :]
        if periodic:
            return np.mod(idx, n), wts
        idx = idx + p
        outside = (idx < 0) | (idx > n + 2 * p - 1)
        if np.any(outside & (wts != 0.0)):
            raise ValueError(f"an off-node point needs a node beyond the grid in {name}: keep off-node "
                             "points one cell inside a boundary that has no PML")
        return np.clip(idx, 0, n + 2 * p - 1), wts

    def _interpolation(self, xz_um: np.ndarray) -> sp.csr_matrix:
        """(n, N) cubic Lagrange weights of points inside the physical grid."""
        nx, nz = self.shape
        px, pz = self.pml
        ix, wx = self._axis_weights((xz_um[:, 0] - self.origin_um[0]) / self.h_um, nx, px, self.periodic_x, "x")
        iz, wz = self._axis_weights((xz_um[:, 1] - self.origin_um[1]) / self.h_um, nz, pz, False, "z")
        n = xz_um.shape[0]
        cols = (ix[:, :, None] * (nz + 2 * pz) + iz[:, None, :]).reshape(n, 16)
        vals = (wx[:, :, None] * wz[:, None, :]).reshape(n, 16)
        W = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n), 16), cols.ravel())), shape=(n, self.n_unknowns))
        W.eliminate_zeros()
        return W

    def weights(self, points: Quantity, *, obliquity: bool = False) -> sp.csr_matrix:
        """(n, N) sparse rows that sample a field at ``points`` -- or, transposed, inject a
        unit source there. With ``obliquity`` each row is (1 / (i k_ref)) d/dz, a fourth-order
        central difference: the z-dipole whose far field is monopole * cos(theta)."""
        xz = _xz_um(points)
        if not obliquity:
            return self._interpolation(xz).astype(complex)
        dz = np.array([0.0, self.h_um])
        d = (8.0 * (self._interpolation(xz + dz) - self._interpolation(xz - dz))
             - (self._interpolation(xz + 2 * dz) - self._interpolation(xz - 2 * dz)))
        return (d / (12j * self.k_ref_um * self.h_um)).tocsr()

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """A^-1 rhs for an (N,) or (N, n) right-hand side."""
        return self.lu.solve(np.asarray(rhs, dtype=complex))


def _xz_um(points: Quantity) -> np.ndarray:
    """(n, 2) [x, z] in um from an (n, 2) [x, z] or an (n, 3) [x, y, z] quantity."""
    p = np.atleast_2d(np.asarray(points.to("um").magnitude, dtype=float))
    if p.shape[1] == 3:
        if np.any(p[:, 1] != 0.0):
            raise ValueError("the solver is 2-D (x-z): points must have y = 0")
        p = p[:, [0, 2]]
    if p.shape[1] != 2:
        raise ValueError(f"points must be (n, 2) [x, z] or (n, 3) [x, y, z]; got {p.shape}")
    return p


@quantities(c="[length]/[time]", rho="[mass]/[length]**3", alpha="1/[length]", spacing="[length]",
            frequency="[frequency]", origin="[length]")
def factorise(c: Quantity, rho: Quantity, alpha: Quantity, spacing: Quantity, frequency: Quantity, *,
              pml_cells: int | tuple = 20, stencil: str = "nine_point", origin: Quantity | None = None,
              periodic_x: bool = False) -> Factorisation:
    """Assemble and factorise the Helmholtz operator of a medium given on the nodes.

    ``c``, ``rho``, ``alpha``: (nx, nz) maps, axis 0 lateral (x), axis 1 depth (z); ``alpha``
    is the amplitude absorption in nepers per length. ``origin`` is the (x, z) of node [0, 0]
    (default the coordinate origin). ``pml_cells`` (or a pair, x and z) cells of PML are added
    outside the maps on each side. The cell [0, 0] is the reference medium: its density
    normalises the equation and its wavenumber sets the PML strength and the obliquity source.
    """
    c_m = np.asarray(c.to("m/s").magnitude, dtype=float)
    rho_m = np.asarray(rho.to("kg/m**3").magnitude, dtype=float)
    alpha_m = np.asarray(alpha.to("1/m").magnitude, dtype=float)
    if c_m.ndim != 2 or rho_m.shape != c_m.shape or alpha_m.shape != c_m.shape:
        raise ValueError("c, rho and alpha must be 2-D maps of one shape (nx, nz)")
    if np.any(c_m <= 0) or np.any(rho_m <= 0) or np.any(alpha_m < 0):
        raise ValueError("c and rho must be positive and alpha non-negative")
    px, pz = (int(pml_cells),) * 2 if np.isscalar(pml_cells) else (int(pml_cells[0]), int(pml_cells[1]))
    if periodic_x:
        px = 0
    nx, nz = c_m.shape
    if nx < 3 or nz < 3:
        raise ValueError("the grid needs at least three nodes along each axis")
    h = float(spacing.to("m").magnitude)
    omega = 2.0 * np.pi * float(frequency.to("Hz").magnitude)
    k_ref = omega / c_m[0, 0]

    pad = ((px, px), (pz, pz))
    k = np.pad(omega / c_m - 1j * alpha_m, pad, mode="edge")
    rho_p = np.pad(rho_m, pad, mode="edge")

    def beta(p: int) -> float:              # exp(-2 k_ref beta L / (order + 1)) = PML_REFLECTION
        return 0.0 if p == 0 else (PML_ORDER + 1) * np.log(1.0 / PML_REFLECTION) / (2.0 * k_ref * p * h)

    A = _system_matrix(k, rho_p, h, float(rho_m[0, 0]), _stretch(nx, px, beta(px)), _stretch(nz, pz, beta(pz)),
                       stencil, periodic_x)
    lu = splu(A, permc_spec="COLAMD")
    o = (0.0, 0.0) if origin is None else tuple(float(v) for v in np.asarray(origin.to("um").magnitude).reshape(2))
    return Factorisation(lu=lu, shape=(nx, nz), pml=(px, pz), h_um=h * 1e6, origin_um=o, k_ref_um=k_ref * 1e-6,
                         frequency_hz=omega / (2.0 * np.pi), stencil=stencil, periodic_x=bool(periodic_x))


@quantities(sources="[length]", receivers="[length]")
def greens(fact: Factorisation, sources: Quantity, receivers: Quantity, *, obliquity: bool = False,
           chunk: int = 32) -> np.ndarray:
    """(n_sources, n_receivers) complex Green's function: the pressure at each receiver for a
    unit source at each source point (points are [x, z] or [x, y = 0, z]; off-node positions
    use cubic Lagrange weights, on injection and on sampling alike).

    ``obliquity`` makes every source the z-dipole (1 / (i k_ref)) d/dz, whose far field is the
    monopole times cos(theta): the obliquity factor of forward/steering.py. One triangular
    solve per source; ``chunk`` sources share a dense right-hand side.
    """
    S = fact.weights(sources, obliquity=obliquity)
    R = fact.weights(receivers)
    out = np.empty((S.shape[0], R.shape[0]), dtype=complex)
    for lo in range(0, S.shape[0], int(chunk)):
        X = fact.solve(S[lo:lo + int(chunk)].T.toarray())
        out[lo:lo + int(chunk)] = (R @ X).T
    return fact.source_scale * out


@quantities(source="[length]")
def field(fact: Factorisation, source: Quantity, *, obliquity: bool = False) -> np.ndarray:
    """(nx, nz) pressure on the physical nodes for one unit source (diagnostics, figures)."""
    S = fact.weights(source, obliquity=obliquity)
    if S.shape[0] != 1:
        raise ValueError("field() takes one source point")
    nx, nz = fact.shape
    px, pz = fact.pml
    p = fact.solve(S.T.toarray()[:, 0]).reshape(nx + 2 * px, nz + 2 * pz)
    return fact.source_scale * p[px:px + nx, pz:pz + nz]
