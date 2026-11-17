"""asterism.tissue.scene: a medium of scatterers with its matrices cached, displaced patches,
and how a patch's signal falls with its extent (docs/ASSUMPTIONS.md, answer 3)."""

import numpy as np
import pytest

from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.synth.scatter import diffuse, displaced, sheet
from asterism.tissue.medium import axial, direct_matrix, linear_change
from asterism.tissue.scene import PROFILES, Patch, Tissue, profile
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
W_UM = 1084.0


def _op(n=24, seed=0):
    ap = random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))
    sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
    return Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])


def _tissue(op, n_scatterers=2400, seed=3, complex_chi=True):
    medium = diffuse(op.roi, Z, n_scatterers, np.random.default_rng(seed), complex_chi=complex_chi)
    return Tissue(op.aperture_tx, LAM, medium, op.gain_tx, op.gain_rx)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_rest_and_change_are_the_medium_helpers_with_the_steering_cached():
    op = _op()
    t = _tissue(op)
    g = (op.gain_tx, op.gain_rx)
    assert _rel(t.rest(), direct_matrix(op.aperture_tx, LAM, t.scatterers, *g)) < 1e-12
    weight = np.random.default_rng(1).normal(size=t.n)
    assert _rel(t.change(weight), linear_change(op.aperture_tx, LAM, t.scatterers, weight, 6.0, *g)) < 1e-9
    many = t.changes(np.stack([weight, 2.0 * weight, np.ones(t.n)]))
    assert many.shape == (3, *op.shape) and _rel(many[1], 2.0 * many[0]) < 1e-12
    assert t.x_um.shape == (t.n,) and t.x_um.min() >= -30000.0 and t.x_um.max() <= 30000.0


def test_the_exact_matrix_of_a_displaced_medium_is_rest_plus_change_to_first_order():
    op = _op()
    t = _tissue(op)
    u = 12.0 * profile(t.x_um, 3000.0, W_UM, "gaussian")
    exact = t.displaced(u)
    assert _rel(exact, direct_matrix(op.aperture_tx, LAM, displaced(t.scatterers, axial(u)), op.gain_tx, op.gain_rx)) < 1e-12
    k_u = 2 * np.pi / 770.0e3 * 12.0
    assert 0.05 * k_u < _rel(exact - t.rest(), t.change(u)) < 5.0 * k_u       # the quadratic term, k u of the change


def test_profiles_have_the_extent_they_are_given():
    x = np.linspace(-3000.0, 3000.0, 6001)
    assert set(PROFILES) == {"gaussian", "boxcar"}
    g = profile(x, 500.0, 800.0, "gaussian")
    assert g.max() == pytest.approx(1.0) and x[np.argmax(g)] == pytest.approx(500.0)
    above = x[g >= 0.5]
    assert above.max() - above.min() == pytest.approx(800.0, abs=2.0)                       # FWHM is the extent
    b = profile(x, 500.0, 800.0, "boxcar")
    assert np.all(b[np.abs(x - 500.0) <= 0.8 * 400.0] == 1.0) and np.all(b[np.abs(x - 500.0) >= 1.2 * 400.0] == 0.0)
    assert np.sum(b) * 1.0 == pytest.approx(800.0, rel=1e-2)                                # its area is the extent
    with pytest.raises(ValueError):
        profile(x, 0.0, 800.0, "triangle")
    with pytest.raises(ValueError):
        profile(x, 0.0, 0.0, "gaussian")


def test_a_patch_is_a_height_over_an_extent():
    op = _op()
    t = _tissue(op)
    p = Patch(Q_(3000.0, "um"), Q_(W_UM, "um"), 12.0, 0, "gaussian")
    # 1e-9, not round-off: the change is a central difference that keeps 4e-8 of the two matrices
    assert _rel(t.patch_change(p), 12.0 * t.change(profile(t.x_um, 3000.0, W_UM, "gaussian"))) < 1e-9
    assert _rel(t.patch_change(Patch(p.x, p.extent, -12.0, 0, "gaussian")), -t.patch_change(p)) < 1e-9


def test_on_speckle_halving_the_extent_costs_3_dB_and_on_a_sheet_it_tends_to_6_dB():
    """E|dY|^2 of a patch of random scatterers is its height^2 times the integral of profile^2: it
    falls as the extent, 3.01 dB per halving, at every size. On a uniform sheet a patch well
    under a resolution cell adds coherently, 6.02 dB per halving, but only in the limit: the
    first version of this test asked for 6.02 +- 0.15 from w/4 to w/8 and measured 5.80 there
    (5.96 from w/8 to w/16). With heights falling by gamma = 0.5 per level these are 9.03 dB per
    level on speckle and, on a sheet, 12.04 dB only from about the third level down."""
    op = _op(n=16)
    extents = [W_UM / 4, W_UM / 8, W_UM / 16]
    energy = np.zeros(len(extents))
    rng = np.random.default_rng(5)
    for draw in range(120):
        medium = diffuse(Q_([-3.0, 3.0], "mm"), Z, 1800, rng, complex_chi=True)
        t = Tissue(op.aperture_tx, LAM, medium, op.gain_tx, op.gain_rx)
        for i, L in enumerate(extents):
            energy[i] += float(np.linalg.norm(t.change(profile(t.x_um, 0.0, L, "gaussian"))) ** 2)
    per_halving = 10.0 * np.log10(energy[:-1] / energy[1:])
    assert np.all(np.abs(per_halving - 3.01) < 0.6), per_halving
    grid = Q_(np.arange(-3000.0, 3000.0, 5.0) + 2.5, "um")
    t = Tissue(op.aperture_tx, LAM, sheet(grid, Z), op.gain_tx, op.gain_rx)
    sizes = [W_UM / 2, W_UM / 4, W_UM / 8, W_UM / 16, W_UM / 32]
    norms = [float(np.linalg.norm(t.change(profile(t.x_um, 0.0, L, "gaussian")))) for L in sizes]
    coherent = 20.0 * np.log10(np.array(norms[:-1]) / np.array(norms[1:]))
    assert np.all(np.diff(coherent) > 0) and np.all(coherent < 6.03), coherent     # approached from below
    assert coherent[1] == pytest.approx(5.80, abs=0.05) and abs(coherent[-1] - 6.02) < 0.05, coherent
