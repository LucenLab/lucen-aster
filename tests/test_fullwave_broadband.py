"""The gated matrix of a point target behind a transfer function T_m(f): the limits that hold
without a wave solver. Tolerances fixed before the first run."""

import numpy as np
import pytest

from asterism.fullwave import broadband as bb
from asterism.units import Q_

F = Q_(np.linspace(1.4e6, 2.6e6, 31), "Hz")           # 40 kHz apart: a 25 us period; 2 MHz is the 16th
F0 = Q_(2.0e6, "Hz")
GATES = Q_([2.0, 4.0, 8.0, 16.0, 24.0], "us")
M = 24


def flat(rng):
    """A transfer function that does not depend on frequency: one complex number per element."""
    g = rng.lognormal(0.0, 0.3, M) * np.exp(1j * rng.uniform(0, 2 * np.pi, M))
    return np.tile(g, (F.magnitude.size, 1))


def delays(tau_s):
    return np.exp(-2j * np.pi * np.outer(F.magnitude, tau_s))


def test_a_frequency_independent_screen_stays_rank_one_under_any_gate():
    """The harness's screen is this case: gains that do not depend on frequency."""
    out = bb.gate_rank(flat(np.random.default_rng(0)), F, F0, GATES)
    assert max(out["s2_over_s1"]) < 1e-12 and out["full_record"] < 1e-12


def test_the_whole_record_is_the_single_frequency_matrix_whatever_the_transfer_function():
    """Gating nothing and demodulating at f0 picks out T(f0) T(f0)^T exactly: rank one, even
    for transfer functions that differ wildly from one frequency to the next."""
    rng = np.random.default_rng(1)
    T = rng.normal(size=(31, M)) + 1j * rng.normal(size=(31, M))
    out = bb.gate_rank(T, F, F0, GATES)
    assert out["full_record"] < 1e-10
    assert min(out["s2_over_s1"]) > 0.05                                   # and any real gate does not
    W = bb.gate_weights(F, F0, Q_(25.0, "us"), Q_(0.3, "us"), taper=0.0)
    assert abs(W[15]) == pytest.approx(1.0, abs=1e-12) and np.abs(np.delete(W, 15)).max() < 1e-12


def test_a_delay_per_element_costs_rank_only_where_the_gate_truncates_the_pulse():
    """T_m = exp(-i 2 pi f tau_m): a pure delay of 30 ns rms. A gate shorter than the pulse
    (1.6 us FWHM) loses rank, s2 / s1 growing as the square of the delay spread; a gate that
    holds the whole pulse does not care where in it the pulse sits; and with the traces
    aligned on each element's own arrival the matrix is rank one under any gate.

    (The first version of this test expected a loss of 1e-4 to 1e-1 at a 4 us gate, from
    (2 pi B tau)^2 with the pulse's bandwidth. It measured 5e-5: the bandwidth that counts is
    the one the gate imposes, which is none while the pulse is inside the gate's flat part.)"""
    rng = np.random.default_rng(2)
    tau = 30e-9 * rng.normal(size=M)
    short, long = bb.gate_rank(delays(tau), F, F0, Q_([2.0, 8.0], "us"))["s2_over_s1"]
    assert short > 1e-4 and long < short / 100
    double = bb.gate_rank(delays(2 * tau), F, F0, Q_([2.0], "us"))["s2_over_s1"][0]
    assert double == pytest.approx(4 * short, rel=0.25)
    aligned = bb.gate_rank(delays(tau), F, F0, Q_([2.0, 8.0], "us"), align_elements=True)
    assert max(aligned["s2_over_s1"]) < 1e-9
    assert np.allclose(aligned["delays_s"], tau, rtol=0, atol=1e-12)        # the delays are recovered


def test_reverberation_costs_rank_at_second_order_where_the_gate_cuts_the_doubly_delayed_arrival():
    """T_m = 1 + r exp(-i 2 pi f D_m): a second arrival of relative size r about 6 us behind,
    a little different for each element. The two-way trace has arrivals at 0, at D_m or D_q
    (size r) and at D_m + D_q (size r^2). A gate weights the singly delayed ones by a function
    of one index, which still factorises; only where it treats the doubly delayed arrival
    differently from the product of the single ones is rank lost: s2 / s1 is of order r^2,
    not r. A gate that ends before the second arrival sees a rank-one matrix."""
    rng = np.random.default_rng(3)
    late = 6.0e-6 + 0.3e-6 * rng.uniform(-1, 1, M)

    def ratio(r, gate_us):
        T = 1.0 + r * np.exp(-2j * np.pi * np.outer(F.magnitude, late))
        return bb.gate_rank(T, F, F0, Q_([gate_us], "us"))["s2_over_s1"][0]

    r = 0.05
    assert ratio(r, 6.0) < r**2 / 10                          # the first arrival alone
    whole = ratio(r, 20.0)                                    # singly delayed arrivals in, the doubly delayed one out
    assert 0.3 * r**2 < whole < 3.0 * r**2
    assert ratio(2 * r, 20.0) == pytest.approx(4 * whole, rel=0.3)


def test_gates_longer_than_the_synthesised_period_and_ragged_frequencies_are_refused():
    with pytest.raises(ValueError, match="shorter than the period"):
        bb.gate_weights(F, F0, Q_(30.0, "us"), Q_(0.0, "us"))
    with pytest.raises(ValueError, match="uniformly spaced"):
        bb.pulse_spectrum(Q_([1.4e6, 1.5e6, 1.7e6], "Hz"))
    S = bb.pulse_spectrum(F)
    assert S.argmax() == 15 and S[15] == pytest.approx(1.0) and S[0] > 0 and S[0] < 0.02 and np.allclose(S, S[::-1])
