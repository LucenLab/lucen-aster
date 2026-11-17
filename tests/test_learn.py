"""estimator/learn.py: the range the templates live in, and a clutter null learned from blocks.

What a learned null leaves is set by the noise, not by the clutter: each learned direction is off
by sigma / (a sqrt(N_L)) for a clutter of size a, so the clutter that comes through is r / N_L of
the noise power in any template, whatever a is. And it must be learned where the signal is not.
"""

import numpy as np
import pytest

from asterism.estimator.learn import learn_null, noise_edge, project, signal_range
from asterism.estimator.whiten import from_clutter_basis
from asterism.forward.clutter import band_modes
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.synth.scatter import diffuse
from asterism.tissue.fields import modes_at
from asterism.tissue.scene import Tissue, profile
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
N = 24


def _unit(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


@pytest.fixture(scope="module")
def world():
    """A 24-element array, a speckle medium, its 21 clutter patterns, and the signal range."""
    ap = random_sparse(N, aperture_from_na(0.30, Z), np.random.default_rng(0))
    sc = sample_screen(1, N, N, 0.3, np.random.default_rng(1))
    op = Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])
    opD = DisplacementOperator(op)
    rng = np.random.default_rng(2)
    tissue = Tissue(ap, LAM, diffuse(op.roi, Z, 4 * op.n_nodes, rng, complex_chi=True), op.gain_tx, op.gain_rx)
    modes = modes_at(tissue.x_um, op.grid, KC)
    assert modes.shape[0] == band_modes(Q_(op.grid, "um"), KC).shape[0] == 21
    C = tissue.changes(modes).reshape(21, -1).T                    # (MQ, 21) per nm of mode coefficient
    Q = signal_range(opD)
    return op, opD, tissue, C, Q


def _blocks(C, n_blocks, clutter_nm, sigma, rng):
    """(MQ, n_blocks): clutter new in every block (rms ``clutter_nm`` per mode) plus white noise."""
    coef = clutter_nm * rng.normal(size=(C.shape[1], n_blocks))
    return C @ coef + sigma * _unit(rng, (C.shape[0], n_blocks))


def test_the_signal_range_is_orthonormal_small_and_holds_every_template(world):
    op, opD, tissue, _, Q = world
    d = Q.shape[1]
    assert np.allclose(Q.conj().T @ Q, np.eye(d), atol=1e-10)
    assert 40 < d < 0.6 * N * N                                      # far fewer than the 576 entries
    for x_um in (-21000.0, 12.5, 9000.0):
        for K in (op.point_response(x_um), opD.point_response(x_um)):
            v = K.reshape(-1)
            assert np.linalg.norm(v - Q @ (Q.conj().T @ v)) < 1e-5 * np.linalg.norm(v)
    patch = tissue.change(profile(tissue.x_um, 4000.0, 1084.0, "gaussian")).reshape(-1)
    assert np.linalg.norm(patch - Q @ (Q.conj().T @ patch)) < 1e-5 * np.linalg.norm(patch)
    again = signal_range(opD)
    assert np.array_equal(Q, again)                                  # no hidden randomness


def test_it_finds_the_clutter_rank_and_nothing_in_noise(world):
    op, _, _, C, Q = world
    rng = np.random.default_rng(3)
    sigma = 1e-3 * float(np.linalg.norm(C[:, 0]))                    # clutter 8 nm per mode: far above the noise
    W = learn_null(project(_blocks(C, 400, 8.0, sigma, rng), Q), Q, op.shape)
    # a clutter direction of variance v shows an eigenvalue near v + sigma^2: it is learned when
    # that stands above the noise edge. Count the directions clearly above and clearly below.
    v = np.linalg.svd(8.0 * (Q.conj().T @ C), compute_uv=False) ** 2
    edge = noise_edge(sigma**2, Q.shape[1], 400) - sigma**2
    assert int(np.sum(v > 3.0 * edge)) <= W.n_clutter_modes <= int(np.sum(v > edge / 3.0)) <= 21
    assert W.n_clutter_modes >= 15                                    # most of the 21 stand far above this noise
    assert np.allclose(W.basis.conj().T @ W.basis, np.eye(W.n_clutter_modes), atol=1e-10)
    quiet = learn_null(project(sigma * _unit(rng, (C.shape[0], 400)), Q), Q, op.shape)
    assert quiet.n_clutter_modes == 0 and quiet.basis.shape == (C.shape[0], 0)


@pytest.mark.parametrize("clutter_nm", [8.0, 80.0])
def test_what_comes_through_is_r_over_n_of_the_noise_whatever_the_clutter(world, clutter_nm):
    op, _, _, C, Q = world
    rng = np.random.default_rng(4)
    sigma = 1e-3 * float(np.linalg.norm(C[:, 0]))
    n_learn = 420
    W = learn_null(project(_blocks(C, n_learn, clutter_nm, sigma, rng), Q), Q, op.shape)
    r = W.n_clutter_modes
    # unit templates inside the range and outside the TRUE clutter span
    true = from_clutter_basis(C, op.shape, 0.0)
    T = Q @ _unit(rng, (Q.shape[1], 40))
    T = T - true.basis @ (true.basis.conj().T @ T)
    T = T / np.linalg.norm(T, axis=0, keepdims=True)
    fresh = C @ (clutter_nm * rng.normal(size=(C.shape[1], 600)))    # new clutter, no noise
    through = fresh - W.basis @ (W.basis.conj().T @ fresh)
    leak = float(np.mean(np.abs(T.conj().T @ through) ** 2)) / sigma**2
    assert leak == pytest.approx(r / n_learn, rel=0.5), (leak, r / n_learn)
    unnulled = float(np.mean(np.abs(T.conj().T @ fresh) ** 2)) / sigma**2
    assert unnulled == pytest.approx(0.0, abs=1e-6 * leak) or unnulled < 1e-6     # T is outside the true span by construction


def test_learned_where_the_signal_is_it_removes_the_signal(world):
    """A response that varies from block to block is a direction with variance, and a null learned
    on those blocks takes it. Learned on stimulus-off blocks it costs the feature nothing."""
    op, _, tissue, C, Q = world
    rng = np.random.default_rng(5)
    sigma = 1e-3 * float(np.linalg.norm(C[:, 0]))
    true = from_clutter_basis(C, op.shape, 0.0)
    s = tissue.change(12.0 * profile(tissue.x_um, 4000.0, 1084.0 / 4, "gaussian")).reshape(-1)
    s_null = s - true.basis @ (true.basis.conj().T @ s)
    s = s * (300.0 * sigma / np.linalg.norm(s_null))                 # 50 dB per block after the true null
    s_null = s - true.basis @ (true.basis.conj().T @ s)
    off = _blocks(C, 400, 8.0, sigma, rng)
    on = _blocks(C, 400, 8.0, sigma, rng) + s[:, None] * (1.0 + 0.3 * rng.normal(size=400))[None, :]

    def kept_db(W):
        left = s - W.basis @ (W.basis.conj().T @ s)
        return 20.0 * np.log10(np.linalg.norm(left) / np.linalg.norm(s_null))

    assert kept_db(learn_null(project(off, Q), Q, op.shape)) > -0.5
    both = np.concatenate([off, on - on.mean(axis=1, keepdims=True)], axis=1)
    assert kept_db(learn_null(project(both, Q), Q, op.shape)) < -6.0
