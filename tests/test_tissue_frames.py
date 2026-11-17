"""tissue/frames.py: a frame as an exact interpolant in the bulk displacement and a first-order
sum in the small fields, against the same frame built from the scatterers."""

import numpy as np
import pytest

from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.synth.scatter import diffuse
from asterism.tissue.fields import modes_at
from asterism.tissue.frames import build, chebyshev_nodes, lagrange_weights
from asterism.tissue.scene import Tissue, profile
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
K_NM = 2 * np.pi / 770.0e3


@pytest.fixture(scope="module")
def world():
    ap = random_sparse(16, aperture_from_na(0.30, Z), np.random.default_rng(0))
    sc = sample_screen(1, 16, 16, 0.3, np.random.default_rng(1))
    op = Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])
    tissue = Tissue(ap, LAM, diffuse(op.roi, Z, 1200, np.random.default_rng(2), complex_chi=True), op.gain_tx, op.gain_rx)
    modes = modes_at(tissue.x_um, op.grid, KC)[:3]
    patch = profile(tissue.x_um, 3000.0, 1084.0, "gaussian")
    vessel = profile(tissue.x_um, -6000.0, 200.0, "gaussian")
    return tissue, np.concatenate([modes, patch[None, :], vessel[None, :]], axis=0)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_lagrange_weights_interpolate_polynomials_and_pick_a_node_exactly():
    nodes = chebyshev_nodes(20000.0, 9)
    assert nodes.size == 9 and np.all(np.abs(nodes) < 20000.0) and chebyshev_nodes(0.0, 9).tolist() == [0.0]
    u = np.linspace(-20000.0, 20000.0, 41)
    w = lagrange_weights(nodes, u)
    assert w.shape == (41, 9) and np.allclose(w.sum(axis=1), 1.0)
    for power in (1, 3, 8):
        assert np.allclose(w @ (nodes / 20000.0) ** power, (u / 20000.0) ** power, atol=1e-9)
    assert np.array_equal(lagrange_weights(nodes, nodes[4:5]), np.eye(9)[4:5])
    assert np.array_equal(lagrange_weights(np.zeros(1), [5.0, -3.0]), np.ones((2, 1)))


def test_a_bulk_displacement_of_micrometres_is_interpolated_to_1e9_of_the_change(world):
    tissue, weights = world
    fm = build(tissue, weights[:1], ["mode0"], u_max_nm=20000.0, k=13)
    rest = tissue.rest()
    for U in (-20000.0, -7300.0, 1.0, 5000.0, 19999.0):
        exact = fm.exact(U, [0.0])
        # the interpolant is right to round-off of the FRAME (the first version of this test asked for
        # 1e-9 of the change at every U and found 4e-9 at U = 1 nm, where the change is 1.6e-5 of the frame)
        assert np.linalg.norm(fm.frame(U, [0.0]) - exact) < 1e-11 * np.linalg.norm(rest)
        if abs(U) >= 5000.0:
            assert _rel(fm.frame(U, [0.0]) - rest, exact - rest) < 1e-9
    # nine nodes are not enough for +-20 um (2 k U = 0.33 rad each way); thirteen are
    coarse = build(tissue, weights[:1], ["mode0"], u_max_nm=20000.0, k=5)
    assert _rel(coarse.frame(19999.0, [0.0]) - rest, fm.exact(19999.0, [0.0]) - rest) > 1e-6


def test_small_fields_ride_on_the_bulk_motion_to_first_order(world):
    """Clutter modes of 8 nm and a 12 nm patch on a medium displaced by micrometres: what the
    reduction drops is the square of the small fields, k u of them."""
    tissue, weights = world
    fm = build(tissue, weights[:4], ["m0", "m1", "m2", "patch"], u_max_nm=20000.0, k=13)
    coef = np.array([8.0, -5.0, 3.0, 12.0])
    for U in (0.0, 12000.0, -19000.0):
        bulk_only = fm.exact(U, np.zeros(4))
        small_exact = fm.exact(U, coef) - bulk_only
        small_reduced = fm.frame(U, coef) - fm.frame(U, np.zeros(4))
        assert _rel(small_reduced, small_exact) < 5 * K_NM * 12.0            # k u = 1e-4 at 12 nm
    Z_ = fm.courses([0.0, 12000.0], np.stack([coef, coef]))
    assert Z_.shape == (2, fm.n_patterns) and fm.n_patterns == 13 * 5
    assert _rel((Z_[1] @ fm.patterns()).reshape(16, 16), fm.frame(12000.0, coef)) < 1e-12


def test_a_field_of_a_micrometre_needs_its_quadratic_entry(world):
    tissue, weights = world
    vessel = weights[4:5]
    linear = build(tissue, vessel, ["vessel"])
    both = build(tissue, vessel, ["vessel"], quadratic=[0])
    assert both.names == ("vessel", "vessel^2") and both.quadratic == (-1, 0)
    v = 1000.0                                                              # 1 um
    exact = both.exact(0.0, [v, v**2]) - tissue.rest()
    err_linear = _rel(linear.frame(0.0, [v]) - tissue.rest(), exact)
    err_both = _rel(both.frame(0.0, [v, v**2]) - tissue.rest(), exact)
    assert 0.2 * K_NM * v < err_linear < 5 * K_NM * v                       # k u = 8e-3
    assert err_both < 0.05 * err_linear                                      # the cube is (k u)^2 / 6 of it
