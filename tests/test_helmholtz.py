"""The wave solver against problems with a known answer.

Every tolerance here was fixed before the test was first run (the reasoning is beside each
constant), with two exceptions that are said where they occur: the Green's-function
amplitude tolerances were set after a first comparison exposed the source normalisation of
the compact scheme (helmholtz.py, "Sources and receivers"), and the 100 um slab figure is
pinned after the fact. The measuring functions (``measure_*``, ``slab_error``) return the
numbers; experiments/probes/fullwave_checks.py prints them, and docs/design/fullwave_design.md
records them. Grids are small: the operating-point size is checked by that script and by
the experiment's own refinement and PML checks.

Working sampling: 100 um at 2 MHz in the 1540 m/s fluid, k h = 0.816, 7.7 points per wavelength.
"""

import numpy as np
import pytest
from scipy.special import hankel1

from asterism.fullwave import helmholtz as hz
from asterism.fullwave.skull import (CORTICAL, FLUID, TRABECULAR, Material, Medium, plane_wave_transmission,
                                     refine, refined_origin)
from asterism.units import Q_, BareFloatError

C0, RHO0, F0, H_UM = 1540.0, 1000.0, 2.0e6, 100.0
K_UM = 2.0 * np.pi * F0 / C0 * 1e-6                  # rad per um
KH = K_UM * H_UM

RECIPROCITY_TOL = 1e-10          # the brief; the matrix is symmetric, so only roundoff is expected
PHASE_VELOCITY_BAR = 1.5e-3      # the brief, at the working sampling
WAVENUMBER_TOL = 1e-4            # solver's own phase velocity against the stencil's dispersion relation:
#                                  PML reflection and near field are expected well below this
AMPLITUDE_TOL = 5e-3             # homogeneous Green's function, dispersion taken out, points on nodes: what is
#                                  left is the scheme's O((k h)^4) amplitude error, expected ~2e-3
OFF_NODE_TOL = 1.5e-2            # the same for points off the nodes: cubic interpolation adds up to
#                                  (9 / 384) (k h)^4 = 1.0e-2 half-way between two nodes along the ray
OBLIQUITY_TOL = 2e-2             # z-dipole against -(1/4) H1^(2)(k r) cos(theta): the fourth-order difference
#                                  adds up to (k h)^4 / 30 = 1.5e-2 on the axis
SLAB_TOL = 1e-2                  # the brief: complex transmission of a slab within 1 % of the analytic value
BORN_TOL = 1e-2                  # the brief: an explicit inclusion against the Born product


def uniform(nx, nz, c=C0, rho=RHO0, alpha=0.0):
    shape = (nx, nz)
    return Q_(np.full(shape, c), "m/s"), Q_(np.full(shape, rho), "kg/m**3"), Q_(np.full(shape, alpha), "1/m")


def homogeneous(nx, nz, stencil="nine_point", **kw):
    return hz.factorise(*uniform(nx, nz), Q_(H_UM, "um"), Q_(F0, "Hz"), stencil=stencil, **kw)


def um(points):
    return Q_(np.asarray(points, dtype=float), "um")


def folded_angle(d):
    """Direction of each ray (n, 2) from the nearest grid axis, in [0, pi/4]."""
    a = np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0]))
    return np.minimum(a, np.pi / 2 - a)


def corrected_wavenumber(d, stencil="nine_point"):
    """The stencil's own wavenumber (rad per um) along each ray."""
    return np.array([hz.numerical_wavenumber(KH, a, stencil) for a in folded_angle(d)]) / H_UM


# ---- measurements (also printed by experiments/probes/fullwave_checks.py) ------------------------

def measure_reciprocity(stencil="nine_point", periodic_x=False, seed=0) -> dict:
    """Largest |G(a -> b) - G(b -> a)| over |G| for off-node points in a rough random medium
    with density and absorption contrast, and the same for an obliquity source against the
    dipole reception it is the reciprocal of."""
    rng = np.random.default_rng(seed)
    nx, nz = 90, 70
    c = Q_(C0 * (1.0 + 0.8 * rng.uniform(size=(nx, nz))), "m/s")
    rho = Q_(RHO0 * (1.0 + 0.9 * rng.uniform(size=(nx, nz))), "kg/m**3")
    alpha = Q_(300.0 * rng.uniform(size=(nx, nz)), "1/m")
    fact = hz.factorise(c, rho, alpha, Q_(H_UM, "um"), Q_(F0, "Hz"), pml_cells=12, stencil=stencil, periodic_x=periodic_x)
    a = um(rng.uniform([300.0, 300.0], [8600.0, 6600.0], size=(6, 2)))
    b = um(rng.uniform([300.0, 300.0], [8600.0, 6600.0], size=(7, 2)))
    G_ab, G_ba = hz.greens(fact, a, b), hz.greens(fact, b, a)
    G_obl = hz.greens(fact, a, b, obliquity=True)
    X = fact.solve(fact.weights(b).T.toarray())
    received = fact.source_scale * (fact.weights(a, obliquity=True) @ X)       # (1 / (i k)) d/dz_a of the field of b
    return {"monopole": float(np.abs(G_ab - G_ba.T).max() / np.abs(G_ab).max()),
            "obliquity": float(np.abs(G_obl - received).max() / np.abs(G_obl).max())}


def measure_phase_velocity(stencil: str, direction: str) -> tuple:
    """(measured, predicted) c_num / c - 1: the wavenumber read off the computed field (phase
    slope against the exact Hankel function over 6 to 34 mm) and the dispersion relation's."""
    if direction == "axis":
        fact, src = homogeneous(400, 120, stencil), np.array([2000.0, 6000.0])
        rec = np.column_stack([np.arange(80, 381) * H_UM, np.full(301, 6000.0)])
        angle = 0.0
    else:
        fact, src = homogeneous(300, 300, stencil), np.array([3000.0, 3000.0])
        i = np.arange(75, 271) * H_UM
        rec = np.column_stack([i, i])
        angle = np.pi / 4
    r = np.linalg.norm(rec - src, axis=1)
    G = hz.greens(fact, um(src[None, :]), um(rec))[0]
    slope = np.polyfit(r, np.unwrap(np.angle(G / hz.free_space(K_UM * r))), 1)[0]      # -(k_num - k)
    return float(K_UM / (K_UM - slope) - 1.0), float(KH / hz.numerical_wavenumber(KH, angle, stencil) - 1.0)


def measure_greens(fact, src, n_x: int, n_z: int, seed=0) -> dict:
    """Relative errors of the homogeneous Green's function on an n_x by n_z grid with a
    source on the node ``src``: against the exact Hankel function (``plain``: the largest
    value, and the largest excess over dispersion * k r), and against the Hankel function at
    the stencil's own wavenumber along each ray for points on nodes, points off nodes, a
    source off its node, and the obliquity source (``corrected_*``); all beyond 2.6 wavelengths."""
    rng = np.random.default_rng(seed)

    def beyond(p, s):
        return p[np.linalg.norm(p - s, axis=1) > 2000.0]

    def err(G, d, cos_t=None):
        r = np.linalg.norm(d, axis=1)
        return np.abs(G / hz.free_space(corrected_wavenumber(d, fact.stencil) * r, cos_t) - 1.0)

    on = beyond(np.column_stack([rng.integers(2, n_x - 2, 500), rng.integers(2, n_z - 2, 500)]) * H_UM, src)
    off = beyond(rng.uniform([300.0, 300.0], [(n_x - 4) * H_UM, (n_z - 4) * H_UM], size=(500, 2)), src)
    r_on = np.linalg.norm(on - src, axis=1)
    G_on = hz.greens(fact, um(src[None, :]), um(on))[0]
    plain = np.abs(G_on / hz.free_space(K_UM * r_on) - 1.0)
    eps = hz.phase_velocity_error(KH, fact.stencil)
    src_off = src + np.array([37.0, -21.0])
    on2 = beyond(on, src_off)
    below = on[on[:, 1] > src[1] + 1000.0]
    d_below = below - src
    cos_t = d_below[:, 1] / np.linalg.norm(d_below, axis=1)
    G_obl = hz.greens(fact, um(src[None, :]), um(below), obliquity=True)[0]
    G_mono = hz.greens(fact, um(src[None, :]), um(below))[0]
    far = np.linalg.norm(d_below, axis=1) > 15000.0
    return {"plain_max": float(plain.max()), "plain_excess_max": float(np.max(plain - eps * K_UM * r_on)),
            "kr_max": float(K_UM * r_on.max()),
            "corrected_on_node": float(err(G_on, on - src).max()),
            "corrected_off_node": float(err(hz.greens(fact, um(src[None, :]), um(off))[0], off - src).max()),
            "corrected_source_off_node": float(err(hz.greens(fact, um(src_off[None, :]), um(on2))[0], on2 - src_off).max()),
            "corrected_obliquity": float(err(G_obl, d_below, cos_t).max()),
            "obliquity_over_monopole_cosine_far": float(np.abs(G_obl[far] / (G_mono[far] * cos_t[far]) - 1.0).max())}


SLABS = {
    "cortical 2.5 mm lossless": (Material(Q_(2800.0, "m/s"), Q_(1850.0, "kg/m**3"), 0.0), 25),
    "cortical 2.5 mm": (CORTICAL, 25),                 # 18.4 dB/cm at 2 MHz
    "cortical 6.5 mm": (CORTICAL, 65),
    "trabecular 4 mm": (TRABECULAR, 40),               # 36.8 dB/cm at 2 MHz
}


def slab_error(name, factor=1):
    """|T_numerical / T_analytic - 1| for a plane wave through a slab of whole 100 um voxels
    (faces half-way between rows) on a laterally periodic grid ``factor`` times finer than the
    voxels. T_numerical is the field behind the slab over the field of the homogeneous run
    after the same length of fluid, so no wavenumber of the fluid enters."""
    material, n_voxels = SLABS[name]
    nx, nz, j0, j_src, j_rec = 6, 420, 100, 30, 330
    f = Q_(F0, "Hz")
    c, rho, alpha = uniform(nx, nz)
    c.magnitude[:, j0:j0 + n_voxels] = material.c.to("m/s").magnitude
    rho.magnitude[:, j0:j0 + n_voxels] = material.rho.to("kg/m**3").magnitude
    alpha.magnitude[:, j0:j0 + n_voxels] = material.alpha(f).to("1/m").magnitude
    slab = refine(Medium(c, rho, alpha), factor)
    free = refine(Medium(*uniform(nx, nz)), factor)
    h = Q_(H_UM / factor, "um")
    origin = refined_origin(Q_([0.0, 0.0], "um"), Q_(H_UM, "um"), factor)
    x = origin.to("um").magnitude[0] + (H_UM / factor) * np.arange(nx * factor)
    line = um(np.column_stack([x, np.full(x.size, j_src * H_UM)]))        # a row of sources: a plane wave
    kw = {"periodic_x": True, "origin": origin, "pml_cells": 20 * factor}
    with_slab = hz.factorise(slab.c, slab.rho, slab.alpha, h, f, **kw)
    without = hz.factorise(free.c, free.rho, free.alpha, h, f, **kw)
    p_slab = hz.greens(with_slab, line, um([[x[0], j_rec * H_UM]])).sum()
    p_free = hz.greens(without, line, um([[x[0], (j_rec - n_voxels) * H_UM]])).sum()
    analytic = plane_wave_transmission([(material, Q_(n_voxels * H_UM, "um"))], FLUID, f)
    return float(abs(p_slab / p_free / analytic - 1.0))


def measure_born(obliquity: bool) -> float:
    """Relative Frobenius distance between the scattered Tx-Rx matrix of an explicit inclusion
    (one node, sound speed lowered by 0.05 %) and the Born product strength * a a^T, a the
    one-way responses to that node, strength the continuum value delta(k^2) h^2: nothing fitted."""
    nx, nz, node = 120, 110, (61, 85)
    c, rho, alpha = uniform(nx, nz)
    c1 = c.magnitude.copy()
    c1[node] = C0 * (1.0 - 5e-4)
    f, h = Q_(F0, "Hz"), Q_(H_UM, "um")
    free = hz.factorise(c, rho, alpha, h, f)
    with_inclusion = hz.factorise(Q_(c1, "m/s"), rho, alpha, h, f)
    rng = np.random.default_rng(3)
    elements = um(np.column_stack([np.sort(rng.uniform(2000.0, 10000.0, 16)), np.full(16, 1500.0)]))
    S = free.weights(elements, obliquity=obliquity)

    def two_way(fact):                              # transmit and receive through the same element response
        return fact.source_scale * (S @ fact.solve(S.T.toarray()))

    scattered = two_way(with_inclusion) - two_way(free)
    a = hz.greens(free, elements, um([[node[0] * H_UM, node[1] * H_UM]]), obliquity=obliquity)[:, 0]
    born = (KH**2) * ((C0 / c1[node]) ** 2 - 1.0) * np.outer(a, a)                 # delta(k^2) h^2 a a^T
    return float(np.linalg.norm(scattered - born) / np.linalg.norm(born))


# ---- reciprocity -----------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [{}, {"stencil": "five_point"}, {"periodic_x": True}], ids=["nine_point", "five_point", "periodic"])
def test_discrete_reciprocity_in_a_heterogeneous_lossy_medium(kw):
    """The matrix is complex symmetric, so G(a -> b) and G(b -> a) differ by roundoff only --
    for monopoles, and for an obliquity source against the dipole reception it is the reciprocal of."""
    measured = measure_reciprocity(**kw)
    assert measured["monopole"] <= RECIPROCITY_TOL and measured["obliquity"] <= RECIPROCITY_TOL


# ---- dispersion ------------------------------------------------------------------------------

def test_phase_velocity_error_of_the_stencils_at_the_working_sampling():
    nine = hz.phase_velocity_error(KH, "nine_point")
    five = hz.phase_velocity_error(KH, "five_point")
    assert nine < PHASE_VELOCITY_BAR
    assert nine == pytest.approx(9.5e-4, rel=0.02)          # the design review's probe figure
    assert five == pytest.approx(3.0e-2, rel=0.05)          # and its five-point figure
    # the compact scheme is fourth order: halving the spacing divides the error by about 16
    assert hz.phase_velocity_error(KH / 2, "nine_point") == pytest.approx(nine / 16, rel=0.1)
    assert hz.phase_velocity_error(KH / 2, "five_point") == pytest.approx(five / 4, rel=0.1)


@pytest.mark.parametrize("stencil", ["nine_point", "five_point"])
@pytest.mark.parametrize("direction", ["axis", "diagonal"])
def test_the_solver_carries_waves_at_the_phase_velocity_of_its_stencil(stencil, direction):
    measured, predicted = measure_phase_velocity(stencil, direction)
    assert measured == pytest.approx(predicted, abs=WAVENUMBER_TOL)
    if stencil == "nine_point":
        assert abs(measured) < PHASE_VELOCITY_BAR


# ---- the homogeneous Green's function --------------------------------------------------------

def test_free_space_is_the_conjugate_of_the_textbook_greens_function():
    kr = np.linspace(0.5, 300.0, 50)
    assert np.allclose(hz.free_space(kr), np.conj(0.25j * hankel1(0, kr)), rtol=1e-13, atol=0)
    # far away the obliquity source is the monopole times cos(theta)
    assert np.allclose(hz.free_space(3000.0, 0.6), 0.6 * hz.free_space(3000.0), rtol=1e-3)


def test_homogeneous_greens_function_matches_the_hankel_function():
    """Against -(i/4) H0^(2)(k r), the conjugate of (i/4) H0^(1)(k r), on 30 x 30 mm.

    Expected before running: the plain difference is the accumulated dispersion, at most
    (phase-velocity error) * k r = 9.5e-4 * k r (0.25 at 33 mm), plus the amplitude error; with
    the stencil's own wavenumber along each ray in the Hankel function only the amplitude
    error is left (points on nodes), plus the interpolation error (points off nodes) or the
    difference error of the z-dipole (obliquity source)."""
    m = measure_greens(homogeneous(300, 300), np.array([5000.0, 3000.0]), 300, 300)
    assert m["plain_excess_max"] <= AMPLITUDE_TOL
    assert m["plain_max"] > 0.05                                 # the dispersion is really there
    assert m["corrected_on_node"] <= AMPLITUDE_TOL
    assert m["corrected_off_node"] <= OFF_NODE_TOL and m["corrected_source_off_node"] <= OFF_NODE_TOL
    assert m["corrected_obliquity"] <= OBLIQUITY_TOL and m["obliquity_over_monopole_cosine_far"] <= OBLIQUITY_TOL


# ---- a slab at normal incidence ---------------------------------------------------------------

THIN_SLAB = pytest.mark.xfail(strict=True, reason="1.3 % and 1.1 % at 100 um: the interface error is second order "
                              "and the transmitted amplitude comes out low; 0.3 % at 50 um (next test)")


@pytest.mark.parametrize("name", [pytest.param("cortical 2.5 mm lossless", marks=THIN_SLAB),
                                  pytest.param("cortical 2.5 mm", marks=THIN_SLAB),
                                  "cortical 6.5 mm", "trabecular 4 mm"])
def test_slab_transmission_at_normal_incidence_matches_the_three_layer_formula(name):
    """The brief's bar at the working sampling: complex transmission coefficient (magnitude
    and phase) within 1 % of the analytic value at the physical parameters. Expected before
    running: bone dispersion over the slab (1e-4 * k d, about 1e-3) plus the treatment of the
    two faces. Measured: the two 2.5 mm slabs miss the bar (strict xfail: a failed expectation,
    kept visible); the thicker ones meet it."""
    assert slab_error(name) <= SLAB_TOL


@pytest.mark.parametrize("name", list(SLABS))
def test_slab_transmission_converges_and_meets_the_bar_at_50_um(name):
    """The same voxels on a grid twice as fine (the experiment's refinement check uses the
    same construction): the error falls at least threefold (second order would be four) and
    is inside the bar. The 100 um figure is pinned at 1.5 % (after the fact) so that a change
    for the worse shows."""
    coarse, fine = slab_error(name, 1), slab_error(name, 2)
    assert fine <= SLAB_TOL
    assert fine < coarse / 3.0
    assert coarse <= 1.5e-2


def test_the_three_layer_formula_is_the_textbook_one():
    bone = Material(Q_(2800.0, "m/s"), Q_(1850.0, "kg/m**3"), 0.0)
    d = 2.5e-3
    k2 = 2.0 * np.pi * F0 / 2800.0
    z1, z2 = RHO0 * C0, 1850.0 * 2800.0
    textbook = 1.0 / (np.cos(k2 * d) + 0.5j * (z2 / z1 + z1 / z2) * np.sin(k2 * d))
    assert plane_wave_transmission([(bone, Q_(d, "m"))], FLUID, Q_(F0, "Hz")) == pytest.approx(textbook, rel=1e-12)
    assert plane_wave_transmission([(FLUID, Q_(d, "m"))], FLUID, Q_(F0, "Hz")) == pytest.approx(
        np.exp(-1j * 2.0 * np.pi * F0 / C0 * d), rel=1e-12)             # a layer of the fluid itself is a delay


# ---- an explicit inclusion against the Born product ---------------------------------------------

@pytest.mark.parametrize("obliquity", [False, True])
def test_an_explicit_small_inclusion_scatters_as_the_born_product(obliquity):
    """This is the harness's premise that a point source's Tx-Rx matrix is the outer product
    of the one-way columns, with the continuum strength and nothing fitted."""
    assert measure_born(obliquity) <= BORN_TOL


# ---- the interface ---------------------------------------------------------------------------

def test_factorise_refuses_bare_floats_and_inconsistent_maps():
    c, rho, alpha = uniform(10, 10)
    with pytest.raises(BareFloatError):
        hz.factorise(c.magnitude, rho, alpha, Q_(H_UM, "um"), Q_(F0, "Hz"))
    with pytest.raises(ValueError, match="one shape"):
        hz.factorise(c, rho[:, :5], alpha, Q_(H_UM, "um"), Q_(F0, "Hz"))
    with pytest.raises(ValueError, match="stencil"):
        hz.factorise(c, rho, alpha, Q_(H_UM, "um"), Q_(F0, "Hz"), stencil="thirteen_point")
    fact = hz.factorise(c, rho, alpha, Q_(H_UM, "um"), Q_(F0, "Hz"), pml_cells=5)
    with pytest.raises(ValueError, match="outside the grid"):
        hz.greens(fact, um([[450.0, 450.0]]), um([[450.0, 1200.0]]))
    assert fact.n_unknowns == 20 * 20 and fact.spacing.to("um").magnitude == pytest.approx(H_UM)


def test_points_may_be_given_as_x_y_z_with_y_zero():
    fact = homogeneous(40, 40, pml_cells=10)
    two = hz.greens(fact, um([[500.0, 700.0]]), um([[3000.0, 2500.0]]))
    three = hz.greens(fact, um([[500.0, 0.0, 700.0]]), um([[3000.0, 0.0, 2500.0]]))
    assert np.array_equal(two, three)
    with pytest.raises(ValueError, match="y = 0"):
        hz.greens(fact, um([[500.0, 10.0, 700.0]]), um([[3000.0, 0.0, 2500.0]]))
    full = hz.field(fact, um([[500.0, 700.0]]))
    assert full.shape == (40, 40) and full[30, 25] == pytest.approx(two[0, 0], rel=1e-12)
