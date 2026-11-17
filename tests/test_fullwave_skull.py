"""The synthetic layered skull: seeded, drawn independently of the grid, voxelised on it,
with the stated materials. (Its transmission against the analytic slab is in test_helmholtz.)"""

import numpy as np
import pytest

from asterism.fullwave import skull
from asterism.fullwave.skull import CORTICAL, TRABECULAR
from asterism.units import Q_

F0 = Q_(2.0, "MHz")


def grid(h_um=100.0, half_mm=20.0, depth_mm=16.0):
    x = Q_(np.arange(-half_mm * 1000.0, half_mm * 1000.0 + h_um / 2, h_um), "um")
    z = Q_(np.arange(0.0, depth_mm * 1000.0 + h_um / 2, h_um), "um")
    return x, z


def make(seed, h_um=100.0, thickness_mm=4.0, **kw):
    x, z = grid(h_um)
    return skull.layered_skull(x, z, Q_(thickness_mm, "mm"), Q_(5.0, "mm"), F0, np.random.default_rng(seed), **kw)


def test_the_same_seed_gives_the_same_skull_bitwise_and_another_seed_a_different_one():
    a, b, c = make(7), make(7), make(8)
    for name in ("c", "rho", "alpha", "interfaces"):
        assert np.array_equal(getattr(a, name).magnitude, getattr(b, name).magnitude)
    assert not np.array_equal(a.c.magnitude, c.c.magnitude)


def test_the_interfaces_do_not_depend_on_the_grid():
    """Refining the grid must refine the same skull: the interface functions are drawn as
    Fourier series, so at the shared columns a 50 um grid sees what the 100 um grid saw."""
    coarse, fine = make(3, 100.0), make(3, 50.0)
    assert np.allclose(fine.interfaces.magnitude[:, ::2], coarse.interfaces.magnitude, rtol=0, atol=1e-6)   # um


def test_smooth_random_has_unit_variance_and_the_stated_correlation_length():
    x = Q_(np.arange(0.0, 60000.0, 100.0), "um")
    fwhm = 3300.0
    lag = int(round(fwhm / 2 / 100.0))                    # half the FWHM: the autocorrelation is 0.5 there
    var, corr = [], []
    for seed in range(200):
        u = skull.smooth_random(x, Q_(fwhm, "um"), np.random.default_rng(seed))
        var.append(np.mean(u**2))
        corr.append(np.mean(u[:-lag] * u[lag:]))
    assert np.mean(var) == pytest.approx(1.0, abs=0.05)
    assert np.mean(corr) / np.mean(var) == pytest.approx(0.5, abs=0.03)


def test_layers_carry_the_tabulated_materials_and_the_stated_geometry():
    m = make(1, thickness_mm=6.5)
    zi = m.interfaces.to("mm").magnitude
    thickness = zi[3] - zi[0]
    assert thickness.mean() == pytest.approx(6.5, abs=0.3)                       # one realisation over 40 mm
    assert thickness.std() == pytest.approx(0.05 * 6.5, rel=0.5)                 # 5 % rms
    assert (zi[1] - zi[0]).mean() == pytest.approx(1.5, abs=0.1)                 # benchmark proportions 1.5 : 4 : 1
    assert (zi[3] - zi[2]).mean() == pytest.approx(1.0, abs=0.1)
    assert np.all(np.diff(zi, axis=0) >= 0)
    z = np.arange(0.0, 16000.0 + 50, 100.0)
    col = m.c.magnitude.shape[0] // 2
    mid = lambda a, b: int(np.argmin(np.abs(z - 500.0 * (zi[a, col] + zi[b, col]))))    # noqa: E731 -- mid-layer row
    c, rho, alpha = m.c.to("m/s").magnitude[col], m.rho.to("kg/m**3").magnitude[col], m.alpha.to("1/m").magnitude[col]
    np_per_m = 100.0 * np.log(10.0) / 20.0 * 4.0**1.1                            # dB/cm at 0.5 MHz -> Np/m at 2 MHz
    assert (c[mid(0, 1)], rho[mid(0, 1)]) == pytest.approx((2800.0, 1850.0))
    assert alpha[mid(0, 1)] == pytest.approx(4.0 * np_per_m)                      # 18.4 dB/cm
    assert (c[mid(1, 2)], rho[mid(1, 2)]) == pytest.approx((2300.0, 1700.0))
    assert alpha[mid(1, 2)] == pytest.approx(8.0 * np_per_m)                      # 36.8 dB/cm
    assert (c[mid(2, 3)], rho[mid(2, 3)]) == pytest.approx((2800.0, 1850.0))
    assert (c[5], rho[5], alpha[5]) == pytest.approx((1540.0, 1000.0, 0.0))       # fluid in front
    assert (c[-5], rho[-5], alpha[-5]) == pytest.approx((1540.0, 1000.0, 0.0))    # and behind
    assert CORTICAL.alpha(F0).to("1/m").magnitude == pytest.approx(4.0 * np_per_m)
    assert TRABECULAR.alpha(Q_(0.5, "MHz")).to("1/m").magnitude == pytest.approx(8.0 * 100.0 * np.log(10.0) / 20.0)


def test_the_flat_slab_and_the_reference_have_no_randomness():
    x, z = grid()
    slab = skull.flat_slab(x, z, Q_(4.0, "mm"), Q_(4.95, "mm"), F0)              # faces half-way between rows
    assert np.all(slab.c.magnitude == slab.c.magnitude[0])                       # the same in every column
    assert np.ptp(slab.interfaces.magnitude[3] - slab.interfaces.magnitude[0]) == 0.0
    inside = slab.c.magnitude[0] > 1540.0 + 1e-6
    assert inside.sum() == 40 and np.allclose(slab.c.magnitude[0, inside], 2800.0)
    ref = skull.homogeneous(x, z, F0)
    assert np.all(ref.c.magnitude == 1540.0) and np.all(ref.rho.magnitude == 1000.0) and np.all(ref.alpha.magnitude == 0.0)
    flat = make(5, thickness_rms_fraction=0.0, roughness_rms=Q_(0.0, "um"))      # a layered skull without randomness
    assert np.all(flat.c.magnitude == flat.c.magnitude[0])


def test_a_node_belongs_to_the_layer_its_centre_lies_in():
    """Voxelised, not averaged: with faces at 5.02 and 9.05 mm the bone nodes are 5.1 to 9.0 mm,
    whole, and every face of the medium the solver sees is half-way between two rows."""
    x, z = grid()
    slab = skull.flat_slab(x, z, Q_(4.03, "mm"), Q_(5.02, "mm"), F0)
    c = slab.c.to("m/s").magnitude[0]
    bone = c > 1540.0
    depth = z.to("um").magnitude[bone]
    assert (depth.min(), depth.max(), bone.sum()) == (5100.0, 9000.0, 40)
    assert set(np.unique(c)) == {1540.0, 2800.0}                                 # no in-between material
    rough = make(2)
    assert set(np.unique(rough.c.to("m/s").magnitude)) == {1540.0, 2300.0, 2800.0}


def test_refine_copies_each_voxel_onto_the_finer_nodes():
    coarse = make(3)
    fine = skull.refine(coarse, 2)
    nx, nz = coarse.c.magnitude.shape
    assert fine.c.magnitude.shape == (2 * nx, 2 * nz)
    for name in ("c", "rho", "alpha"):
        a, b = getattr(coarse, name).magnitude, getattr(fine, name).magnitude
        assert all(np.array_equal(b[i::2, j::2], a) for i in (0, 1) for j in (0, 1))
    assert np.array_equal(fine.interfaces.magnitude[:, ::2], coarse.interfaces.magnitude)
    # the finer nodes sit a quarter of a coarse spacing either side of the coarse node
    origin = skull.refined_origin(Q_([-20000.0, 0.0], "um"), Q_(100.0, "um"), 2)
    assert np.allclose(origin.to("um").magnitude, [-20025.0, -25.0])
    assert np.allclose(skull.refined_origin(Q_([0.0, 0.0], "um"), Q_(99.0, "um"), 3).to("um").magnitude, [-33.0, -33.0])
    same = skull.refine(coarse, 1)
    assert np.array_equal(same.c.magnitude, coarse.c.magnitude)
    with pytest.raises(ValueError, match="positive"):
        skull.refine(coarse, 0)
