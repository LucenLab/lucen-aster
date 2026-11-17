"""calibration/fieldfit.py: the two bases a gain field is written in, and the shrunk fit of a
field to per-pilot gain solves.

The bases are exact statements (a cubic is a cubic spline; a thin screen is a function of where
the ray crosses it). The fit's three contracts are the brief's: five equal noise-free pilots
return one screen; noisy pilots on a flat screen return a field whose error is below the
single-pilot error by about sqrt(P); a thin-screen truth is recovered.
"""

import numpy as np
import pytest

from asterism.calibration.fieldfit import SplineBasis, ThinScreenBasis

EL = np.sort(np.random.default_rng(0).uniform(-12600.0, 12600.0, 24))
X = -13950.0 + 100.0 * np.arange(280)
DEPTH = 40000.0


# ---- the bases ------------------------------------------------------------------------------------

def test_a_spline_basis_holds_every_cubic_and_counts_its_functions():
    b = SplineBasis(-14000.0, 14000.0, 5000.0)
    assert b.n_intervals == 6 and b.n_functions == 9                # 28 mm / 5 mm rounds to six intervals
    D = b.design(X)
    assert D.shape == (280, 9)
    assert np.allclose(D.sum(axis=1), 1.0, atol=1e-12)             # a partition of unity
    u = X / 14000.0
    cubic = 0.3 - 1.2 * u + 0.7 * u**2 + 2.0 * u**3
    coef = np.linalg.lstsq(D, cubic, rcond=None)[0]
    assert np.max(np.abs(D @ coef - cubic)) < 1e-10
    assert SplineBasis(-14000.0, 14000.0, 10000.0).n_functions == 6 and SplineBasis(-14000.0, 14000.0, 500.0).n_functions == 59
    assert SplineBasis(-14000.0, 14000.0, 1e6).n_functions == 4     # one interval at least: a single cubic


def test_a_spline_basis_is_held_constant_beyond_its_ends():
    b = SplineBasis(-10000.0, 10000.0, 4000.0)
    D = b.design(np.array([-10000.0, -12000.0, 10000.0, 15000.0]))
    assert np.array_equal(D[0], D[1]) and np.array_equal(D[2], D[3])
    assert D[0, 0] == pytest.approx(1.0) and D[2, -1] == pytest.approx(1.0)


def test_a_thin_screen_is_read_where_the_ray_crosses_it():
    """The ray from element m at (x_m, 0) to the point (x, D) crosses depth z_s at
    x_m (1 - z_s / D) + x z_s / D: at z_s = 0 that is the element, at z_s = D the point."""
    b = ThinScreenBasis.over(EL, DEPTH, 8000.0, (X[0], X[-1]), 250.0)
    u = b.crossing(X)
    assert u.shape == (24, 280)
    assert np.allclose(u, EL[:, None] * 0.8 + X[None, :] * 0.2)
    assert np.allclose(ThinScreenBasis.over(EL, DEPTH, 0.0, (X[0], X[-1]), 250.0).crossing(X), EL[:, None] * np.ones((1, 280)))
    assert np.allclose(ThinScreenBasis.over(EL, DEPTH, DEPTH, (X[0], X[-1]), 250.0).crossing(X), np.ones((24, 1)) * X[None, :])
    assert b.lo_um == pytest.approx(u.min()) and b.hi_um == pytest.approx(u.max())
    D = b.design(X)
    assert D.shape == (24 * 280, b.n_functions) and 70 <= b.n_functions <= 130      # the brief: 70 to 130 unknowns
    assert np.allclose(np.asarray(D.sum(axis=1)).ravel(), 1.0, atol=1e-12)
    h = lambda v: np.exp(1j * 2e-4 * v) * (1.0 + 0.3 * np.sin(v / 3000.0))            # noqa: E731
    coef = np.linalg.lstsq(D.toarray(), h(u).ravel(), rcond=None)[0]
    assert np.max(np.abs(b.evaluate(coef, X) - h(u))) < 1e-3       # a smooth screen at 250 um knots
    assert b.evaluate(coef, X).shape == (24, 280)


def test_a_thin_screen_basis_says_which_element_and_point_a_row_is():
    b = ThinScreenBasis.over(EL, DEPTH, 8000.0, (X[0], X[-1]), 250.0)
    D = b.design(X[:3]).toarray()
    coef = np.arange(b.n_functions, dtype=float)
    assert np.allclose((D @ coef).reshape(24, 3), b.evaluate(coef, X[:3]))           # row = element * n_points + point


# ---- the fit --------------------------------------------------------------------------------------
# Tolerances fixed before fit_field existed. "About sqrt(P)": the error of the fitted field over
# the single-pilot error is within a quarter of 1 / sqrt(P), averaged over NOISE_SEEDS draws. A
# thin screen "is recovered" when, noise-free, the field between the pilots is within 2e-2 of
# the truth in the two-way matrix and five times closer to it than the one screen the pilots
# average to.

P_X = np.array([-24000.0, -12000.0, 0.0, 12000.0, 24000.0])      # five pilots: the centres of five equal cells of 60 mm
BETWEEN = np.array([-18000.0, -6000.0, 6000.0, 18000.0])
NOISE_SEEDS = 8
SQRT_P_BAND = 0.25
RECOVERED = 2e-2


def harness(n=32):
    from helpers import make_operator

    op0 = make_operator(n=n, gains=False)
    return op0, np.asarray(op0.aperture_tx.positions.to("um").magnitude[:, 0])


def pilot_solves(op0, op_true, sigma_rel: float, rng) -> list:
    """What the pilot loop hands over: one rank-1 gain solve per pilot from its differenced block
    (the pilot through the true field, plus white noise of ``sigma_rel`` times the block's rms)."""
    from asterism.calibration.solve import solve_gains
    from asterism.forward.primitives import Centroid
    from asterism.units import Q_

    out = []
    for x in P_X:
        pilot = Centroid(Q_(float(x), "um"), 1.0 + 0j, -1)
        D = op_true.K(pilot)
        s = sigma_rel * np.linalg.norm(D) / np.sqrt(D.size)
        noise = s * (rng.normal(size=D.shape) + 1j * rng.normal(size=D.shape)) / np.sqrt(2.0)
        out.append(solve_gains(D + noise, 1.0 + 0j, op0.K(pilot)))
    return out


def flat_truth(op0, seed=1):
    from asterism.forward.skull import sample_screen

    sc = sample_screen(1, op0.shape[0], op0.shape[1], 0.3, np.random.default_rng(seed))
    return op0.with_gains(sc.gain_tx[0], sc.gain_rx[0])


def bases(op0, el):
    return {"spline": SplineBasis(float(op0.grid[0]), float(op0.grid[-1]), 1e9),
            "screen": ThinScreenBasis.over(el, 40000.0, 8000.0, (op0.grid[0], op0.grid[-1]), 1000.0, per_element=True)}


def error_at(op0, fit, op_true, xs) -> float:
    from asterism.calibration.residual import model_residue

    op = op0.with_gains(fit.field)
    return float(np.mean([model_residue(op, op_true, float(x)) for x in xs]))


def test_five_equal_noise_free_pilots_return_one_screen():
    from asterism.calibration.fieldfit import fit_field
    from asterism.forward.transfer import TransferField

    op0, el = harness()
    op_true = flat_truth(op0)
    solves = pilot_solves(op0, op_true, 0.0, np.random.default_rng(0))
    for name, basis in bases(op0, el).items():
        fit = fit_field(solves, P_X, basis, nodes_um=op0.grid[::20])
        assert isinstance(fit.field, TransferField)
        t_tx, t_rx = fit.field.table
        assert np.max(np.abs(t_tx - t_tx[:, :1])) < 1e-10 * np.max(np.abs(t_tx)), name      # the same gain at every node
        assert np.max(np.abs(t_rx - t_rx[:, :1])) < 1e-10 * np.max(np.abs(t_rx)), name
        assert error_at(op0, fit, op_true, [-29000.0, -7000.0, 0.0, 13000.0]) < 1e-9, name   # and it is the true screen
        assert fit.eps < 1e-12                                                                # nothing varies: nothing is fitted


def test_noisy_pilots_on_a_flat_screen_average_and_are_not_interpolated():
    from asterism.calibration.fieldfit import fit_field
    from asterism.calibration.residual import model_residue
    from asterism.forward.skull import GainField

    op0, el = harness()
    op_true = flat_truth(op0)
    single, interp, field = [], [], {"spline": [], "screen": []}
    for seed in range(NOISE_SEEDS):
        solves = pilot_solves(op0, op_true, 0.02 * np.sqrt(op0.shape[0] * op0.shape[1]) / 8.0, np.random.default_rng(seed))
        single.append(np.mean([model_residue(op0.with_gains(s.g_tx, s.g_rx), op_true, 0.0) for s in solves]))
        joined = GainField.from_samples(P_X, np.stack([s.g_tx for s in solves]), np.stack([s.g_rx for s in solves]))
        interp.append(np.mean([model_residue(op0.with_gains(joined), op_true, float(x)) for x in BETWEEN]))
        for name, basis in bases(op0, el).items():
            field[name].append(error_at(op0, fit_field(solves, P_X, basis, nodes_um=op0.grid[::20]), op_true, BETWEEN))
    e1 = float(np.mean(single))
    assert 5e-3 < e1 < 5e-2                                        # the pilot error of the chain, about 2e-2
    for name, values in field.items():
        ratio = float(np.mean(values)) / e1
        assert abs(ratio * np.sqrt(P_X.size) - 1.0) < SQRT_P_BAND, (name, ratio)
        assert np.mean(values) < 0.6 * np.mean(interp), name       # interpolation passes each pilot's noise through


def test_a_spline_basis_with_as_many_functions_as_pilots_is_refused():
    from asterism.calibration.fieldfit import fit_field

    op0, el = harness()
    solves = pilot_solves(op0, flat_truth(op0), 0.0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="interpolat"):
        fit_field(solves, P_X, SplineBasis(float(op0.grid[0]), float(op0.grid[-1]), 30000.0), nodes_um=op0.grid[::20])


def test_a_thin_screen_truth_is_recovered_between_the_pilots():
    from asterism.calibration.fieldfit import fit_field
    from asterism.forward.transfer import TransferField
    from asterism.fullwave.skull import smooth_random
    from asterism.units import Q_

    op0, el = harness()
    truth = ThinScreenBasis.over(el, 40000.0, 8000.0, (op0.grid[0], op0.grid[-1]), 1000.0)
    rng = np.random.default_rng(5)
    nodes = op0.grid[::4]
    u = truth.crossing(nodes)
    flat = Q_(u.reshape(-1), "um")
    h = np.exp(0.1 * smooth_random(flat, Q_(4.0, "mm"), rng) + 0.4j * smooth_random(flat, Q_(4.0, "mm"), rng)).reshape(u.shape)
    op_true = op0.with_gains(TransferField.from_table(nodes, h))
    solves = pilot_solves(op0, op_true, 0.0, np.random.default_rng(0))
    fit = fit_field(solves, P_X, truth, nodes_um=nodes)
    one_screen = fit_field(solves, P_X, SplineBasis(float(op0.grid[0]), float(op0.grid[-1]), 1e9), nodes_um=nodes)
    err = error_at(op0, fit, op_true, BETWEEN)
    assert err < RECOVERED
    assert err < 0.2 * error_at(op0, one_screen, op_true, BETWEEN) or error_at(op0, one_screen, op_true, BETWEEN) < RECOVERED
    assert fit.eps > 0.05                                           # it found a field that varies
    assert fit.n_unknowns == 1 + truth.n_functions                  # a mean and the screen: no gain per element


def test_a_reference_field_is_divided_out_and_put_back():
    from asterism.calibration.fieldfit import fit_field
    from asterism.forward.transfer import TransferField

    op0, el = harness()
    nodes = op0.grid[::4]
    plate = TransferField.from_table(nodes, np.exp(1j * 3e-8 * (nodes[None, :] - el[:, None]) ** 2))
    flat = flat_truth(op0)
    op_true = op0.with_gains(plate.compose(flat.gain_tx, flat.gain_rx))
    solves = pilot_solves(op0, op_true, 0.0, np.random.default_rng(0))
    basis = SplineBasis(float(op0.grid[0]), float(op0.grid[-1]), 1e9)
    with_ref = fit_field(solves, P_X, basis, nodes_um=nodes, reference=plate)
    without = fit_field(solves, P_X, basis, nodes_um=nodes)
    assert error_at(op0, with_ref, op_true, BETWEEN) < 1e-8          # a screen on the plate, exactly
    assert error_at(op0, without, op_true, BETWEEN) > 1e-2            # a cubic in x is not a plate
