"""The screen fit: exact where the premise holds, and its error measures are what they say."""

import numpy as np
import pytest

from asterism.fullwave.screen import fit_screen, operator_error, scaled_error


def responses(rng, m=24, n=30):
    return rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))


def explicit_error(a, b):
    return np.array([np.linalg.norm(np.outer(b[:, j], b[:, j]) - np.outer(a[:, j], a[:, j]))
                     / np.linalg.norm(np.outer(a[:, j], a[:, j])) for j in range(a.shape[1])])


def test_a_true_screen_is_recovered_exactly_patch_by_patch():
    """Where the premise holds -- G_true = g_patch * G_ref -- the fit returns g and no error."""
    rng = np.random.default_rng(0)
    ref = responses(rng)
    idx = np.repeat(np.arange(3), 10)
    g = rng.lognormal(0.0, 0.3, size=(3, 24)) * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(3, 24)))
    fit = fit_screen(g[idx].T * ref, ref, idx)
    assert np.allclose(fit.gains, g, rtol=1e-12, atol=0)
    for e in (fit.eps_point, fit.eps_patch, fit.eps_amplitude, fit.eps_phase, fit.eps_scaled):
        assert np.all(e < 1e-12)
    assert fit.n_patches == 3 and fit.eps_patch.shape == (3,) and fit.eps_point.shape == (30,)


def test_a_patch_of_one_point_always_fits():
    rng = np.random.default_rng(1)
    true, ref = responses(rng), responses(rng)                 # unrelated: no screen exists across points
    fit = fit_screen(true, ref, np.arange(30))
    assert np.all(fit.eps_point < 1e-12)
    whole = fit_screen(true, ref, np.zeros(30, dtype=int))
    assert np.all(whole.eps_point > 0.5)                        # and one screen for all of them does not


def test_operator_error_is_the_frobenius_error_of_the_two_way_matrix():
    rng = np.random.default_rng(2)
    a = responses(rng)
    for size in (1.0, 1e-3, 1e-9):
        b = a + size * responses(rng)
        assert np.allclose(operator_error(a, b), explicit_error(a, b), rtol=1e-6 if size < 1e-6 else 1e-10, atol=0)
    # first order in the one-way error v: eps^2 = 2 |v|^2 / |a|^2 + 2 |a^H v|^2 / |a|^4
    v = 1e-4 * responses(rng)
    aa = np.sum(np.abs(a) ** 2, axis=0)
    first_order = np.sqrt(2 * np.sum(np.abs(v) ** 2, axis=0) / aa + 2 * np.abs(np.sum(np.conj(a) * v, axis=0)) ** 2 / aa**2)
    assert np.allclose(operator_error(a, a + v), first_order, rtol=1e-3)
    assert np.all(operator_error(a, a) == 0.0)


def test_the_error_at_1e_minus_9_is_not_lost_to_cancellation():
    """|b|^4 + |a|^4 - 2 Re (a^H b)^2 would lose a 1e-9 error entirely; the form used keeps it."""
    rng = np.random.default_rng(3)
    a = responses(rng)
    v = 1e-9 * responses(rng)
    aa = np.sum(np.abs(a) ** 2, axis=0)
    first_order = np.sqrt(2 * np.sum(np.abs(v) ** 2, axis=0) / aa + 2 * np.abs(np.sum(np.conj(a) * v, axis=0)) ** 2 / aa**2)
    assert np.allclose(operator_error(a, a + v), first_order, rtol=1e-6)


def test_amplitude_and_phase_parts_add_in_quadrature_when_small():
    rng = np.random.default_rng(4)
    ref = responses(rng)
    amp = 1.0 + 2e-3 * rng.normal(size=ref.shape)
    phase = 3e-3 * rng.normal(size=ref.shape)
    idx = np.zeros(30, dtype=int)
    fit = fit_screen(ref * amp * np.exp(1j * phase), ref, idx)
    assert np.allclose(fit.eps_point**2, fit.eps_amplitude**2 + fit.eps_phase**2, rtol=2e-2)
    only_amp = fit_screen(ref * amp, ref, idx)
    assert np.all(only_amp.eps_phase < 1e-12) and np.allclose(only_amp.eps_amplitude, only_amp.eps_point, rtol=1e-9)
    only_phase = fit_screen(ref * np.exp(1j * phase), ref, idx)
    # a pure phase error shortens the fitted gain by var(phase) / 2 = 4.5e-6: second order, not zero
    assert np.all(only_phase.eps_amplitude < 3e-5) and np.allclose(only_phase.eps_phase, only_phase.eps_point, rtol=1e-3)
    # the sizes are the ones put in: eps = sqrt(2) * rms one-way error, to within the common-mode term
    assert np.sqrt(np.mean(only_amp.eps_point**2)) == pytest.approx(np.sqrt(2) * 2e-3, rel=0.15)
    assert np.sqrt(np.mean(only_phase.eps_point**2)) == pytest.approx(np.sqrt(2) * 3e-3, rel=0.15)


def test_a_free_complex_amplitude_per_point_removes_a_common_factor_and_nothing_else():
    rng = np.random.default_rng(5)
    ref = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(24, 30)))            # unit modulus: every element weights the points alike
    factor = (1.0 + 0.2 * rng.normal(size=30)) * np.exp(0.5j * rng.normal(size=30))                # one per point
    idx = np.zeros(30, dtype=int)
    fit = fit_screen(ref * factor[None, :], ref, idx)                      # the fitted gain is mean(factor) for all elements
    assert np.all(fit.eps_scaled < 1e-7) and np.all(fit.eps_point > 1e-3)
    rough = fit_screen(ref * (1.0 + 1e-2 * responses(rng)), ref, idx)
    assert np.all(rough.eps_scaled <= rough.eps_point * (1 + 1e-12))
    a, b = responses(rng), responses(rng)
    s = np.sum(np.conj(b) * a, axis=0) ** 2 / np.sum(np.abs(b) ** 2, axis=0) ** 2      # the best scale of b b^T
    best = np.array([np.linalg.norm(s[j] * np.outer(b[:, j], b[:, j]) - np.outer(a[:, j], a[:, j]))
                     / np.linalg.norm(np.outer(a[:, j], a[:, j])) for j in range(a.shape[1])])
    assert np.allclose(scaled_error(a, b), best, rtol=1e-10)


def test_patch_means_and_bad_input():
    rng = np.random.default_rng(6)
    true, ref = responses(rng), responses(rng)
    idx = np.repeat(np.arange(5), 6)
    fit = fit_screen(true, ref, idx)
    assert np.allclose(fit.eps_patch, [fit.eps_point[idx == p].mean() for p in range(5)])
    with pytest.raises(ValueError, match="every patch"):
        fit_screen(true, ref, np.repeat([0, 2], 15))
    with pytest.raises(ValueError, match="integers"):
        fit_screen(true, ref, np.linspace(0, 1, 30))
    with pytest.raises(ValueError, match="one shape"):
        fit_screen(true, ref[:, :10], idx)


def test_registered_error_is_the_least_squares_residual_with_amplitude_and_tangent_free():
    from asterism.fullwave.screen import registered_error

    rng = np.random.default_rng(7)
    a, b, db = responses(rng), responses(rng), responses(rng)
    explicit = []
    for j in range(a.shape[1]):
        K1 = np.outer(b[:, j], b[:, j]).ravel()
        K2 = (np.outer(db[:, j], b[:, j]) + np.outer(b[:, j], db[:, j])).ravel()
        A = np.outer(a[:, j], a[:, j]).ravel()
        coef, *_ = np.linalg.lstsq(np.stack([K1, K2], axis=1), A, rcond=None)
        explicit.append(np.linalg.norm(A - coef[0] * K1 - coef[1] * K2) / np.linalg.norm(A))
    assert np.allclose(registered_error(a, b, db), explicit, rtol=1e-9)
    assert np.all(registered_error(a, b, db) <= scaled_error(a, b) * (1 + 1e-12))
    assert np.all(registered_error(a, b, 2.5 * b) == pytest.approx(scaled_error(a, b), rel=1e-9))     # a tangent along b adds nothing


def test_a_small_lateral_shift_is_absorbed_by_registration_and_by_nothing_else():
    """A model whose point is 5 um off: the literal error and the scaled error see the shift,
    the registered error only its second order."""
    k, z = 2.0 * np.pi / 770.0, 40000.0                                      # rad per um, um
    xm = np.linspace(-12600.0, 12600.0, 64)[:, None]
    x = np.linspace(-3000.0, 3000.0, 21)[None, :]

    def steer(shift):
        d = np.sqrt((x + shift - xm) ** 2 + z**2)
        return np.exp(-1j * k * d) / d

    ref = steer(0.0)
    dref = (steer(0.5) - steer(-0.5)) / 1.0
    fit = fit_screen(steer(5.0), ref, np.arange(21), dref)                   # one screen per point: nothing to average
    assert np.all(fit.eps_point < 1e-12)
    from asterism.fullwave.screen import operator_error, registered_error
    literal = operator_error(steer(5.0), ref)
    assert literal.min() > 2e-3 and scaled_error(steer(5.0), ref).min() > 2e-3
    assert registered_error(steer(5.0), ref, dref).max() < 0.02 * literal.min()
    with pytest.raises(ValueError, match="shape of G_ref"):
        fit_screen(ref, ref, np.arange(21), dref[:, :5])
