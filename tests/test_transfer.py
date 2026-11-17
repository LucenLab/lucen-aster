"""forward/transfer.py: the true hardware as a table of per-element ratios over the nominal steering.

Tolerances (fixed before the module was written): a unit transfer reproduces ``Operator`` to
1e-12; a displaced aperture is reproduced to 1e-9 at the table's nodes and 1e-6 between them;
the analytic derivative agrees with a finite difference through the same table to 1e-6.
"""

import dataclasses

import numpy as np
import pytest

from asterism.estimator.peel import PeelConfig, peel
from asterism.estimator.whiten import build_whitener
from asterism.forward.operator import Operator
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.forward.skull import GainField, sample_screen, sample_smooth_screen
from asterism.forward.transfer import TransferField, transfer_from_steering
from asterism.geometry.array import Aperture, random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.units import Q_
from asterism.validate.heldout import restrict_rx
from helpers import KC, KMAX, W_UM, assemble

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
N_EL = 64
PRIMS = (Centroid(Q_(1234.5, "um"), 0.7 - 0.2j, 0),
         Blob(Q_(-800.0, "um"), Q_(300.0, "um"), 0.4 + 0.9j, 1),
         Boundary(Q_(2100.0, "um"), Q_(50.0, "um"), 1.1 + 0.3j, 0j, 2))


def _aperture(seed=0, n=N_EL) -> Aperture:
    return random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))


def _op(ap=None, lam=LAM, z=Z) -> Operator:
    ap = _aperture() if ap is None else ap
    return Operator(ap, ap, lam, z, ROI)


def _displaced(ap: Aperture, moves: dict) -> Aperture:
    """``ap`` with element m moved by (dx, dz) um for every m in ``moves``."""
    pos = np.array(ap.positions.to("um").magnitude, dtype=float)
    for m, (dx, dz) in moves.items():
        pos[m, 0] += dx
        pos[m, 2] += dz
    return Aperture(positions=Q_(pos, "um"), normals=ap.normals, kind=ap.kind)


def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _wavy_table(x: np.ndarray, n: int, seed: int = 3) -> np.ndarray:
    """(n, J) smooth, non-trivial transfer: 10 % amplitude and 0.3 rad phase ripple over millimetres."""
    rng = np.random.default_rng(seed)
    p, q = rng.uniform(0, 2 * np.pi, size=(2, n, 1))
    u = 2 * np.pi * x[None, :] / 60000.0
    return (1.0 + 0.1 * np.sin(3 * u + p)) * np.exp(0.3j * np.cos(2 * u + q))


# -- T = 1 --------------------------------------------------------------------------------

def _unit(op: Operator) -> TransferField:
    return TransferField.from_table(op.grid, np.ones((op.shape[0], op.n_nodes)))


def test_unit_transfer_reproduces_the_operator():
    op = _op()
    op_t = op.with_gains(_unit(op))
    for theta in PRIMS:
        assert _rel(op_t.K(theta), op.K(theta)) < 1e-12
        assert _rel(op_t.dK_dx(theta), op.dK_dx(theta)) < 1e-12
    field = np.random.default_rng(1).normal(size=op.n_nodes)
    assert _rel(op_t.response(field), op.response(field)) < 1e-12
    assert _rel(op_t.gram, op.gram) < 1e-12


def test_unit_transfer_composed_with_a_screen_reproduces_the_gained_operator():
    op = _op()
    sc = sample_screen(1, N_EL, N_EL, 0.3, np.random.default_rng(2))
    gained = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    for composed in (_unit(op).compose(sc.gain_tx[0], sc.gain_rx[0]), _unit(op).compose(sc),
                     _unit(op).compose(GainField.constant(sc.gain_tx[0], sc.gain_rx[0]))):
        op_t = op.with_gains(composed)
        for theta in PRIMS:
            assert _rel(op_t.K(theta), gained.K(theta)) < 1e-12
            assert _rel(op_t.dK_dx(theta), gained.dK_dx(theta)) < 1e-12
        assert _rel(op_t.gram, gained.gram) < 1e-12


def test_unit_transfer_peels_a_three_level_ladder_identically():
    op = _op()
    sc = sample_screen(1, N_EL, N_EL, 0.3, np.random.default_rng(2))
    gained = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    op_t = op.with_gains(_unit(op).compose(sc.gain_tx[0], sc.gain_rx[0]))
    prims = [Centroid(Q_(-9000.0, "um"), 12.0 * np.exp(0.4j), 0), Centroid(Q_(1500.0, "um"), 6.0 * np.exp(2.1j), 1),
             Centroid(Q_(12000.0, "um"), 3.0 * np.exp(-1.0j), 2)]
    W, W_t = build_whitener(gained, KC, KMAX), build_whitener(op_t, KC, KMAX)
    Y, sigma, _, _ = assemble(gained, W, prims, 60.0, np.random.default_rng(5))
    pc = PeelConfig(gate_z_db=14.0, ell_max=6, refit=True, split_guard=False, kinds=("centroid",))
    grid = Q_(op.grid, "um")
    a = peel(Y, gained, W, grid, sigma, W_UM, pc)
    b = peel(Y, op_t, W_t, grid, sigma, W_UM, pc)
    assert a.ell == b.ell == 3 and a.stop_reason == b.stop_reason
    # identically: the same positions and amplitudes, not merely close ones
    assert np.array_equal(a.positions().magnitude, b.positions().magnitude)
    assert [f.theta.amplitude for f in a.fits] == [f.theta.amplitude for f in b.fits]
    assert a.residual_snr_db == b.residual_snr_db


# -- a tabulated T ---------------------------------------------------------------------------

@pytest.mark.parametrize("theta,attr", [(PRIMS[0], "x"), (PRIMS[1], "x"), (PRIMS[2], "x0")])
def test_analytic_derivative_through_a_tabulated_transfer(theta, attr):
    op = _op()
    op_t = op.with_gains(TransferField.from_table(op.grid, _wavy_table(op.grid, N_EL), _wavy_table(op.grid, N_EL, seed=4)))
    h = 0.01

    def moved(s):
        return dataclasses.replace(theta, **{attr: getattr(theta, attr) + Q_(s, "um")})

    fd = (op_t.K(moved(h)) - op_t.K(moved(-h))) / (2 * h)
    assert _rel(op_t.dK_dx(theta), fd) < 1e-6


def test_the_slope_of_the_transfer_is_part_of_the_derivative():
    """The same gains held constant at x give the same K and a measurably different dK/dx."""
    op = _op()
    f = TransferField.from_table(op.grid, _wavy_table(op.grid, N_EL), _wavy_table(op.grid, N_EL, seed=4))
    op_t, theta = op.with_gains(f), PRIMS[0]
    frozen = op.with_gains(*f.at(float(theta.x.magnitude)))
    assert _rel(frozen.K(theta), op_t.K(theta)) < 1e-13
    assert _rel(frozen.dK_dx(theta), op_t.dK_dx(theta)) > 1e-4


def test_table_is_reproduced_at_its_nodes_and_interpolated_between():
    x = np.linspace(-30000.0, 30000.0, 601)                       # 100 um nodes
    T = _wavy_table(x, 8)
    f = TransferField.from_table(x, T)
    g_tx, g_rx = f.on_grid(x)
    assert g_tx.shape == (8, 601) and np.max(np.abs(g_tx - T)) < 1e-13 and np.max(np.abs(g_rx - T)) < 1e-13
    mid = 0.5 * (x[1:] + x[:-1])
    assert np.max(np.abs(f.on_grid(mid)[0] - _wavy_table(mid, 8))) < 1e-8
    a, b = f.at(mid[17])
    assert np.allclose(a, f.on_grid(mid)[0][:, 17], rtol=0, atol=1e-15) and a.shape == (8,) and b.shape == (8,)
    d_tx, _ = f.d_dx(mid[17])
    h = 1e-2
    fd = (f.at(mid[17] + h)[0] - f.at(mid[17] - h)[0]) / (2 * h)
    assert np.max(np.abs(d_tx - fd)) < 1e-9 * np.max(np.abs(d_tx)) + 1e-12


def test_beyond_the_outer_nodes_the_value_is_held_and_its_slope_is_zero():
    x = np.linspace(-1000.0, 1000.0, 21)
    f = TransferField.from_table(x, _wavy_table(x, 4))
    assert np.array_equal(f.at(5000.0)[0], f.at(1000.0)[0]) and np.array_equal(f.at(-5000.0)[1], f.at(-1000.0)[1])
    assert not np.any(f.d_dx(5000.0)[0]) and not np.any(f.d_dx(-5000.0)[1])


@pytest.mark.xfail(strict=True, reason="skull.GainField.d_dx clamps x and returns the spline's slope at the outer sample, "
                                       "while on_grid / at hold the value there: beyond the outer samples dK/dx carries a "
                                       "gain slope that K does not have. Reported by track mismatch; not fixed here.")
def test_a_sampled_gain_field_has_the_slope_of_the_value_it_holds_beyond_its_outer_samples():
    x_p = np.array([-10000.0, 0.0, 10000.0])
    g = np.exp(1j * np.outer(x_p / 10000.0, np.arange(1, 5)))            # (3 samples, 4 elements), not constant in x
    f = GainField.from_samples(x_p, g, g)
    assert np.array_equal(f.at(15000.0)[0], f.at(20000.0)[0])            # the value is held beyond the last sample ...
    assert not np.any(f.d_dx(15000.0)[0])                                # ... so its slope there is zero


def test_splines_are_built_once():
    x = np.linspace(-1000.0, 1000.0, 21)
    f = TransferField.from_table(x, _wavy_table(x, 4))
    s = f._splines()
    f.on_grid(x), f.at(3.0), f.d_dx(3.0)
    assert f._splines() is s


def test_table_shapes_are_checked():
    x = np.linspace(-1000.0, 1000.0, 21)
    with pytest.raises(ValueError):
        TransferField.from_table(x, np.ones((4, 20)))
    with pytest.raises(ValueError):
        TransferField.from_table(x, np.ones((4, 21)), np.ones((4, 20)))
    with pytest.raises(ValueError):
        TransferField.from_table(x[::-1], np.ones((4, 21)))            # nodes must increase


# -- compose -----------------------------------------------------------------------------------

def test_compose_is_the_product_of_the_fields():
    x = np.linspace(-30000.0, 30000.0, 1201)
    f = TransferField.from_table(x, _wavy_table(x, 16))
    modes = sample_smooth_screen(16, 16, 0.3, 3, 0.1, (-30000.0, 30000.0), np.random.default_rng(0))
    other = TransferField.from_table(x[::2], _wavy_table(x[::2], 16, seed=9))
    probe = np.linspace(-29000.0, 29000.0, 333)
    for screen in (modes, other):
        c = f.compose(screen)
        assert isinstance(c, TransferField)
        for i in (0, 1):
            want = f.on_grid(probe)[i] * screen.on_grid(probe)[i]
            assert np.max(np.abs(c.on_grid(probe)[i] - want)) < 1e-8
    g_tx = np.exp(1j * np.arange(16))
    c = f.compose(g_tx)                                                # receive side left as it is
    assert np.allclose(c.on_grid(probe)[0], g_tx[:, None] * f.on_grid(probe)[0], rtol=0, atol=1e-13)
    assert np.array_equal(c.on_grid(probe)[1], f.on_grid(probe)[1])


# -- transfer_from_steering ----------------------------------------------------------------------

def test_identical_hardware_gives_a_unit_transfer():
    ap = _aperture()
    x = _op(ap).grid
    T = transfer_from_steering(ap, LAM, Z, ap, LAM, Z, x)
    assert T.shape == (N_EL, x.size) and np.max(np.abs(T - 1.0)) < 1e-14


@pytest.mark.parametrize("case", ["element", "wavelength", "depth"])
def test_transfer_reproduces_the_operator_of_the_true_hardware(case):
    """One element moved 37 um sideways, one 25 um back, one both; or the wavelength off by 0.5 %;
    or the plane 300 um deeper: nominal operator x T against ``Operator`` built on the truth."""
    ap = _aperture()
    ap_t, lam_t, z_t = ap, LAM, Z
    if case == "element":
        ap_t = _displaced(ap, {5: (37.0, 0.0), 20: (0.0, -25.0), 40: (-18.0, 12.0)})
    elif case == "wavelength":
        lam_t = LAM * 1.005
    else:
        z_t = Z + Q_(300.0, "um")
    nominal, truth = _op(ap), _op(ap_t, lam_t, z_t)
    x = nominal.grid
    field = TransferField.from_table(x, transfer_from_steering(ap_t, lam_t, z_t, ap, LAM, Z, x))
    op_t = nominal.with_gains(field)
    assert _rel(op_t.K(PRIMS[0]), nominal.K(PRIMS[0])) > 1e-3            # the hardware does differ
    nodes = [x[3], x[600], x[1100]]
    for xn in nodes:
        theta = Centroid(Q_(float(xn), "um"), 1.0 + 0j, 0)
        assert _rel(op_t.K(theta), truth.K(theta)) < 1e-9
        assert _rel(op_t.dK_dx(theta), truth.dK_dx(theta)) < 1e-6
    for xn in nodes:
        for off in (12.5, 25.0, 37.5):
            theta = Centroid(Q_(float(xn + off), "um"), 1.0 + 0j, 0)
            assert _rel(op_t.K(theta), truth.K(theta)) < 1e-6
            assert _rel(op_t.dK_dx(theta), truth.dK_dx(theta)) < 1e-6
    prof = np.random.default_rng(1).normal(size=nominal.n_nodes)
    assert _rel(op_t.response(prof), truth.response(prof)) < 1e-9
    assert _rel(op_t.gram, truth.gram) < 1e-9


def test_transfer_is_the_ratio_of_the_two_steering_matrices():
    """The path-difference form against forward.steering itself, divided."""
    from asterism.forward.steering import steering_matrix

    ap = _aperture()
    ap_t = _displaced(ap, {5: (37.0, 0.0), 20: (0.0, -25.0)})
    lam_t, z_t = LAM * 0.997, Z - Q_(150.0, "um")
    x = np.linspace(-30000.0, 30000.0, 241)

    def pts(z):
        p = np.zeros((x.size, 3))
        p[:, 0], p[:, 2] = x, z.to("um").magnitude
        return Q_(p, "um")

    ratio = steering_matrix(ap_t, pts(z_t), lam_t) / steering_matrix(ap, pts(Z), LAM)
    T = transfer_from_steering(ap_t, lam_t, z_t, ap, LAM, Z, x)
    assert np.max(np.abs(T - ratio)) < 1e-11


def test_element_width_and_attenuation_enter_as_amplitude_factors():
    ap = _aperture()
    x = np.linspace(-30000.0, 30000.0, 61)
    T_w = transfer_from_steering(ap, LAM, Z, ap, LAM, Z, x, element_width=LAM / 2)
    pos = ap.positions.to("um").magnitude[:, 0]
    sin_t = np.abs(x[None, :] - pos[:, None]) / np.hypot(x[None, :] - pos[:, None], Z.to("um").magnitude)
    assert np.allclose(T_w, np.sinc(0.5 * sin_t), rtol=0, atol=1e-14)
    T_a = transfer_from_steering(ap, LAM, Z, ap, LAM, Z, x, attenuation_db_per_cm=1.6)
    d_cm = np.hypot(x[None, :] - pos[:, None], Z.to("um").magnitude) * 1e-4
    assert np.allclose(T_a, 10.0 ** (-1.6 * (d_cm - 4.0) / 20.0), rtol=0, atol=1e-14)
    assert np.all(np.abs(T_a) <= 1.0 + 1e-14) and np.all(np.abs(T_w) <= 1.0)


def test_a_vanishing_nominal_steering_has_no_ratio():
    ap = _aperture()
    tilted = Aperture(positions=ap.positions, normals=np.tile(np.array([1.0, 0.0, 0.0]), (N_EL, 1)), kind=ap.kind)
    with pytest.raises(ValueError):
        transfer_from_steering(ap, LAM, Z, tilted, LAM, Z, np.array([-40000.0, 0.0]))


# -- the field is a GainField: what the harness does to screens works on it ----------------------

def test_restrict_rx_and_rescaling_work_on_a_transfer_field():
    op = _op()
    f = TransferField.from_table(op.grid, _wavy_table(op.grid, N_EL), _wavy_table(op.grid, N_EL, seed=4))
    op_t = op.with_gains(f)
    cols = np.array([1, 5, 9, 33])
    sub = restrict_rx(op_t, cols)
    assert isinstance(sub.gains, TransferField)
    assert _rel(sub.K(PRIMS[0]), op_t.K(PRIMS[0])[:, cols]) < 1e-13
    e = 0.01 * np.arange(N_EL)
    scaled = f.perturbed(1.0, e, np.zeros(N_EL))
    assert isinstance(scaled, TransferField)
    assert np.allclose(scaled.on_grid(op.grid[::50])[0], (1 + e)[:, None] * f.on_grid(op.grid[::50])[0], rtol=0, atol=1e-13)
    again = type(f).from_samples(*f.samples)                          # calibration.selfcal._scaled's rebuild
    assert isinstance(again, TransferField) and np.array_equal(again.on_grid(op.grid)[0], f.on_grid(op.grid)[0])
