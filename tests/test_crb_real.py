"""The bound for real parameters (metrics/crb_real.py): a known phase leaves ONE real amplitude
direction to project out, an unknown phase two, and the two-direction case must be the complex
projection the harness has used so far (metrics/crb.py)."""

import numpy as np
import pytest

from asterism.metrics.crb import crb_position_std
from asterism.metrics.crb_real import amplitude_directions, crb_real_std, fisher_real
from experiments.e9_isolated import crb_costs

RNG = np.random.default_rng(0)
D = RNG.normal(size=96) + 1j * RNG.normal(size=96)          # a position derivative
T = RNG.normal(size=96) + 1j * RNG.normal(size=96)          # a template


def test_with_nothing_unknown_the_bound_is_the_scalar_one():
    assert crb_real_std(D, 0.3).magnitude == pytest.approx(0.3 / np.sqrt(2 * np.vdot(D, D).real), rel=1e-12)
    assert crb_real_std(D, 0.3).magnitude == pytest.approx(crb_position_std(D, 0.3).magnitude, rel=1e-12)


def test_an_unknown_phase_is_the_complex_projection_of_crb_py():
    """Projecting out t and i t as two real directions is projecting out the complex line through t."""
    both = crb_real_std(D, 0.3, amplitude_directions(T, "unknown"))
    assert both.magnitude == pytest.approx(crb_position_std(D, 0.3, nuisance_basis=T[:, None]).magnitude, rel=1e-12)


def test_a_known_phase_projects_out_one_real_direction_only():
    """The Schur complement written out: var = sigma^2 / (2 (|d|^2 - Re<t, d>^2 / |t|^2))."""
    c = 0.7                                                  # the known phase of the amplitude
    t = np.exp(1j * c) * T
    schur = np.vdot(D, D).real - np.vdot(t, D).real ** 2 / np.vdot(t, t).real
    one = crb_real_std(D, 0.3, amplitude_directions(T, "known", carrier=c))
    assert one.magnitude == pytest.approx(0.3 / np.sqrt(2 * schur), rel=1e-12)
    known = crb_real_std(D, 0.3).magnitude
    both = crb_real_std(D, 0.3, amplitude_directions(T, "unknown")).magnitude
    assert known <= one.magnitude <= both                    # each unknown can only cost


def test_a_purely_imaginary_overlap_costs_a_real_amplitude_nothing():
    d = np.array([1.0, 0.0, 0.0], dtype=complex)
    assert crb_real_std(d, 1.0, amplitude_directions(1j * d, "known")).magnitude == pytest.approx(
        crb_real_std(d, 1.0).magnitude, rel=1e-12)
    # ... and a complex one everything: the position direction is then inside the nuisance span
    assert not np.isfinite(crb_real_std(d, 1.0, amplitude_directions(1j * d, "unknown")).magnitude)


def test_costs_agree_with_the_parity_arithmetic_of_e9():
    cols = {"A_re": T, "A_im": 1j * T, "width": RNG.normal(size=96) + 0j}
    e9 = crb_costs(D, cols)
    base = crb_real_std(D, 1.0).magnitude
    for name, phase in (("contrast", "known"), ("complex_contrast", "unknown")):
        cost = 20 * np.log10(crb_real_std(D, 1.0, amplitude_directions(T, phase)).magnitude / base)
        assert cost == pytest.approx(e9[name], abs=1e-9)


def test_fisher_matrix_is_real_symmetric_and_scales_with_the_noise():
    cols = np.stack([D, T, 1j * T], axis=1)
    F = fisher_real(cols, 0.5)
    assert F.shape == (3, 3) and np.allclose(F, F.T) and np.all(np.linalg.eigvalsh(F) > 0)
    assert np.allclose(fisher_real(cols, 1.0), F / 4)
    assert F[1, 2] == pytest.approx(0.0, abs=1e-9)           # Re <t, i t> = 0
    with pytest.raises(ValueError, match="phase"):
        amplitude_directions(T, "guessed")
