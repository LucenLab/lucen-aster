"""The model operator: exactness of K, analytic derivatives, the amplitude
convention, and the C.3.1 parity claim at the level of the discrete model."""

import dataclasses

import numpy as np
import pytest

from asterism.forward.operator import Operator
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.forward.skull import sample_screen
from asterism.forward.steering import apply_element_errors, point_source_matrix
from asterism.geometry.array import filled, random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.metrics.crb import crb_position_std
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")

CENTROID = Centroid(Q_(1234.5, "um"), 0.7 - 0.2j, 0)
BLOB = Blob(Q_(-800.0, "um"), Q_(300.0, "um"), 0.4 + 0.9j, 1)
EDGE = Boundary(Q_(2100.0, "um"), Q_(50.0, "um"), 1.1 + 0.3j, 0j, 2)


def _op(kind="random", seed=0, gains=False, n=64, spacing_um=50.0):
    ext = aperture_from_na(0.30, Z)
    ap = random_sparse(n, ext, np.random.default_rng(seed)) if kind == "random" else filled(ext / (n - 1), ext)
    op = Operator(ap, ap, LAM, Z, ROI, spacing=Q_(spacing_um, "um"))
    if gains:
        sc = sample_screen(1, ap.n_elements, ap.n_elements, 0.5, np.random.default_rng(seed + 1))
        op = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    return op


def _fd(fn, theta, attr, h_um):
    def shifted(s):
        return dataclasses.replace(theta, **{attr: getattr(theta, attr) + Q_(s, "um")})
    return (fn(shifted(h_um)) - fn(shifted(-h_um))) / (2 * h_um)


def test_centroid_K_is_the_gained_point_source_matrix():
    op = _op(gains=True)
    Y = point_source_matrix(op.aperture_tx, op.aperture_rx, Q_([1234.5, 0.0, 40000.0], "um"), LAM,
                            CENTROID.amplitude)
    Y = apply_element_errors(Y, op.gain_tx, op.gain_rx)
    assert np.allclose(op.K(CENTROID), Y, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("theta,attr", [(CENTROID, "x"), (BLOB, "x"), (EDGE, "x0")])
def test_analytic_position_derivative_matches_finite_difference(theta, attr):
    op = _op(gains=True)
    an, fd = op.dK_dx(theta), _fd(op.K, theta, attr, 0.01)
    assert np.linalg.norm(an - fd) / np.linalg.norm(an) < 1e-6


@pytest.mark.parametrize("theta,attr", [(BLOB, "width"), (dataclasses.replace(EDGE, sigma=Q_(60.0, "um")), "sigma")])
def test_analytic_width_derivative_matches_finite_difference(theta, attr):
    """Includes the dc/dwidth term of the amplitude convention -- the derivative of the
    model as parameterised, not just of the profile. (sigma = 60 so the +-h shift
    stays above the 50 um spacing guard.)"""
    op = _op(gains=True)
    an, fd = op.dK_dwidth(theta), _fd(op.K, theta, attr, 0.01)
    assert np.linalg.norm(an - fd) / np.linalg.norm(an) < 1e-6


def test_kinds_have_equal_raw_energy_at_the_on_axis_reference():
    """The amplitude convention: ||K_kind(0, A=1)|| = ||E(0)|| for every kind."""
    op = _op()
    e0 = np.linalg.norm(op.point_response(0.0))
    for theta in (Blob(Q_(0.0, "um"), Q_(300.0, "um"), 1.0 + 0j, 0),
                  Boundary(Q_(0.0, "um"), Q_(50.0, "um"), 1.0 + 0j, 0j, 0)):
        assert np.linalg.norm(op.K(theta)) == pytest.approx(e0, rel=1e-9)
    assert op.scale(CENTROID) == 1.0


def test_response_of_a_delta_is_dx_times_the_node_response():
    op = _op(gains=True)
    j = 700
    f = np.zeros(op.n_nodes)
    f[j] = 1.0
    assert np.allclose(op.response(f), op.dx * np.outer(op.A_tx[:, j], op.A_rx[:, j]))
    assert op.template_norm2(f) == pytest.approx(np.linalg.norm(op.response(f)) ** 2, rel=1e-9)


def test_spacing_coarser_than_edge_sigma_is_refused():
    with pytest.raises(ValueError, match="lattice ripple"):
        _op(spacing_um=100.0).K(EDGE)


def test_edge_parity_on_a_symmetric_aperture():
    """C.3.1 at the level of the discrete model: dK/dx0 (even) and dK/dsigma (odd) are
    orthogonal for a symmetric aperture at x0 = 0, so the width nuisance costs 0.00 dB."""
    op = _op(kind="filled")
    edge = Boundary(Q_(0.0, "um"), Q_(50.0, "um"), 1.0 + 0j, 0j, 0)
    d, w = op.dK_dx(edge).reshape(-1), op.dK_dwidth(edge).reshape(-1)
    assert abs(np.vdot(d, w)) / (np.linalg.norm(d) * np.linalg.norm(w)) < 1e-10
    free = crb_position_std(d, 1e-3)
    nuis = crb_position_std(d, 1e-3, nuisance_basis=w[:, None])
    assert 20 * np.log10(nuis.magnitude / free.magnitude) < 1e-3


def test_nuisance_basis_shapes():
    op = _op()
    n = op.shape[0] * op.shape[1]
    assert op.nuisance_basis(CENTROID).shape == (n, 1)
    assert op.nuisance_basis(BLOB).shape == (n, 2)
    assert op.nuisance_basis(EDGE).shape == (n, 2)


def test_with_gains_rebuilds_caches_and_keeps_rank_one():
    op = _op()
    _ = op.A_tx                         # populate the ungained cache
    g = _op(gains=True)
    assert not np.allclose(op.A_tx, g.A_tx)
    s = np.linalg.svd(g.K(CENTROID), compute_uv=False)
    assert s[1] / s[0] < 1e-14
