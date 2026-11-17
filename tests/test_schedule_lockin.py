"""acquisition/schedule.py and acquisition/lockin.py: the stimulus and the body's rhythms as
time courses over blocks, and the lock-in as a regression."""

import numpy as np
import pytest

from asterism.acquisition import frontend
from asterism.acquisition.lockin import coefficient_sigma, design, regress, residuals
from asterism.acquisition.schedule import held, rhythm, stimulus, wander

BLOCK = 0.02


def test_the_stimulus_is_epochs_the_response_lags_and_clean_off_blocks_are_well_after_it():
    s = stimulus(3000, BLOCK, np.random.default_rng(0), on_s=0.5, off_s=0.5, jitter_s=0.0, tau_s=0.05)
    assert s.n_blocks == 3000 and set(np.unique(s.commanded)) == {0.0, 1.0}
    assert s.commanded.mean() == pytest.approx(0.5, abs=0.02)                 # 0.5 s on, 0.5 s off
    edges = np.flatnonzero(np.diff(s.commanded) > 0)
    assert np.all(np.diff(edges) == 50)                                       # periodic without jitter: every 1 s
    assert 0.0 <= s.response.min() and s.response.max() <= 1.0
    on_late = s.commanded.astype(bool) & (np.roll(s.commanded, 10) == 1.0) & (np.arange(3000) > 60)
    assert s.response[on_late].min() > 0.9                                    # four lags into an epoch
    assert s.clean_off.sum() > 0 and not np.any(s.clean_off & (s.commanded == 1.0))
    assert s.response[s.clean_off].max() < np.exp(-4.0)                       # the response has decayed there
    j = stimulus(3000, BLOCK, np.random.default_rng(0), on_s=0.5, off_s=0.5, jitter_s=0.5)
    gaps = np.diff(np.flatnonzero(np.diff(j.commanded) > 0)) * BLOCK
    assert gaps.min() >= 1.0 - 1e-9 and gaps.max() <= 1.5 + BLOCK and gaps.std() > 0.1
    with pytest.raises(ValueError):
        stimulus(10, BLOCK, np.random.default_rng(0), on_s=0.0, off_s=0.5)


def test_a_rhythm_has_unit_rms_its_rate_and_wanders_when_asked():
    t = (np.arange(30000) + 0.5) * BLOCK
    steady = rhythm(t, 1.1, np.random.default_rng(1))
    assert np.sqrt(np.mean(steady**2)) == pytest.approx(1.0, abs=0.01)
    f = np.fft.rfftfreq(t.size, BLOCK)
    assert f[np.argmax(np.abs(np.fft.rfft(steady)))] == pytest.approx(1.1, abs=0.01)
    loose = rhythm(t, 1.1, np.random.default_rng(1), rate_wander=0.05, harmonics=(1.0, 0.5, 0.25))
    assert np.sqrt(np.mean(loose**2)) == pytest.approx(1.0, abs=0.1)
    spec = np.abs(np.fft.rfft(loose)) ** 2
    near = (f > 0.9) & (f < 1.3)
    assert spec[near].sum() / spec.sum() < 0.9 and spec[near].sum() / spec.sum() > 0.5   # overtones carry the rest
    line = np.abs(np.fft.rfft(steady)) ** 2
    assert np.sort(spec[near])[::-1][:3].sum() / spec[near].sum() < np.sort(line[near])[::-1][:3].sum() / line[near].sum()
    w = wander(20000, BLOCK, 10.0, np.random.default_rng(2))
    assert w.std() == pytest.approx(1.0, abs=0.25) and np.corrcoef(w[:-500], w[500:])[0, 1] == pytest.approx(np.exp(-1.0), abs=0.2)


def test_held_draws_are_new_every_hold_blocks():
    c = held(95, 30, 3, np.random.default_rng(3))
    assert c.shape == (3, 95) and np.all(c[:, :30] == c[:, :1]) and np.all(c[:, 30:60] == c[:, 30:31])
    assert not np.any(c[:, 0] == c[:, 30]) and np.all(held(7, 1, 2, np.random.default_rng(3)).std(axis=1) > 0)


def test_the_regression_is_the_on_off_difference_when_there_is_nothing_else():
    rng = np.random.default_rng(4)
    ref = np.tile([0.0, 1.0], 200)
    frames = 3.0 + 2.5 * ref[:, None] + 0.1 * rng.normal(size=(400, 5))
    X = design(ref)
    B = regress(frames, X)
    assert np.allclose(B[1], frontend.lock_in(frames, ref)) and np.allclose(B[1], frames[1::2].mean(0) - frames[::2].mean(0))
    assert coefficient_sigma(X, 1, 0.1) == pytest.approx(2 * 0.1 / np.sqrt(400))
    assert np.allclose(X.T @ residuals(frames, X), 0.0, atol=1e-9)
    with pytest.raises(ValueError, match="rank deficient"):
        design(ref, [2.0 * ref])


def test_a_nuisance_course_a_thousand_times_the_signal_is_regressed_out():
    """A rhythm 1,000 times the response that does not average to zero over the epochs: the plain
    difference is wrong by many times the noise, the regression with the rhythm's own course is
    not, and its noise is what coefficient_sigma says."""
    rng = np.random.default_rng(5)
    s = stimulus(6000, BLOCK, rng, on_s=0.5, off_s=0.5, jitter_s=0.5)
    beat = rhythm(s.t_s, 1.1, rng, rate_wander=0.05)
    sigma = 0.5
    errs_plain, errs_reg = [], []
    X0, X1 = design(s.response), design(s.response, [beat])
    for _ in range(40):
        y = 1.0 * s.response + 1000.0 * beat + sigma * rng.normal(size=s.n_blocks)
        errs_plain.append(regress(y[:, None], X0)[1, 0] - 1.0)
        errs_reg.append(regress(y[:, None], X1)[1, 0] - 1.0)
    predicted = coefficient_sigma(X1, 1, sigma)
    assert np.std(errs_reg) == pytest.approx(predicted, rel=0.35) and abs(np.mean(errs_reg)) < 3 * predicted / np.sqrt(40) + 1e-9
    assert abs(np.mean(errs_plain)) > 20 * predicted                      # the same bias in every draw: the beat's own leak
