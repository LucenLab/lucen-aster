"""Step 4.4: the E2 block model -- closed-form block sums, pilot visits, drift, harmonic."""

import numpy as np
import pytest

from experiments.blocks import build_pair_model, pilot_visits, sample_drift


def _cfg(T, drift=1e-2, jitter=0.1, harmonic=None, patches=100):
    return {"noise": {"integration_s": T, "block_ms": 20}, "calibration": {"arfi": {"rate_per_s": 72, "jitter": jitter}},
            "isoplanatic": {"n_patches": patches}, "skull": {"drift_rms": drift, "drift_time_s": 10},
            "clutter": {"harmonic_hz": harmonic}}


def _brute(pm, Y, blocks):
    return np.mean([np.diag(1 + pm.delta_tx[b]) @ Y @ np.diag(1 + pm.delta_rx[b]) for b in blocks], axis=0)


def test_aggregate_and_difference_equal_the_block_by_block_sums():
    pm = build_pair_model(_cfg(6), 5, 4, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    Ys = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    Kp = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    assert pm.n_on >= 3
    assert np.allclose(pm.aggregate(Ys), _brute(pm, Ys, pm.off_blocks))
    bf = np.mean([np.diag(1 + pm.delta_tx[b]) @ (Ys + Kp) @ np.diag(1 + pm.delta_rx[b])
                  - np.diag(1 + pm.delta_tx[b + 1]) @ Ys @ np.diag(1 + pm.delta_rx[b + 1]) for b in pm.on_blocks], axis=0)
    assert np.allclose(pm.pilot_difference(Kp, Ys), bf)


def test_no_drift_is_the_identity_and_the_pilot_comes_back_exactly():
    pm = build_pair_model(_cfg(6, drift=0.0), 5, 4, np.random.default_rng(1))
    Ys = np.ones((5, 4)) * (1 + 1j)
    Kp = np.arange(20.0).reshape(5, 4) + 0j
    assert pm.delta_tx is None
    assert np.array_equal(pm.aggregate(Ys), Ys)
    assert np.allclose(pm.pilot_difference(Kp, Ys), Kp)


def test_pilot_visits_follow_the_budget_and_never_collide():
    on = pilot_visits(30000, 0.02, 72.0, 100, 0.1, np.random.default_rng(0))
    assert on.size == 432 and np.all(np.diff(on) > 1) and on.max() <= 29998
    assert pilot_visits(50, 0.02, 72.0, 100, 0.1, np.random.default_rng(0)).size == 0     # 1 s: no visit


def test_drift_has_the_requested_rms_and_coherence():
    d_tx, _ = sample_drift(20000, 8, 8, 1e-2, 10.0, 0.02, np.random.default_rng(3))
    assert np.sqrt(np.mean(np.abs(d_tx) ** 2)) == pytest.approx(1e-2, rel=0.1)
    lag = 500                                             # 10 s
    c = np.mean([np.vdot(d_tx[:-lag, i], d_tx[lag:, i]).real / np.vdot(d_tx[:, i], d_tx[:, i]).real for i in range(8)])
    assert c == pytest.approx(np.exp(-1.0), abs=0.15)


def test_commensurate_harmonic_does_not_average_down_under_differencing_until_the_jitter_spans_the_cycle():
    """The visit period is 100 / 72 s = 1.389 s -> a 0.72 Hz component sees every pair at
    the same phase, so the on-minus-partner mean stays at its single-pair value for ANY
    integration. A 10 % jitter (+-36 deg of phase) only scales it by sin(0.63)/0.63 = 0.94;
    a 50 % jitter (+-180 deg) makes it fall as 1/sqrt(n)."""
    res = {}
    for jitter in (0.0, 0.1, 0.5):
        vals = []
        for T in (60, 600):
            pm = build_pair_model(_cfg(T, drift=0.0, jitter=jitter, harmonic=0.72), 2, 2, np.random.default_rng(5))
            pm.harmonic_phase = 0.3          # one phase for every case (the jitter draws move the generator)
            vals.append(abs(pm.harmonic_mean(pm.on_blocks) - pm.harmonic_mean(pm.partners)))
        res[jitter] = vals
    single_pair = 2 * np.sin(np.pi * 0.72 * 0.02)          # |cos(a + d) - cos(a)| at worst phase
    assert res[0.0][1] > 0.3 * single_pair and res[0.0][1] > 0.7 * res[0.0][0]     # no averaging
    assert res[0.1][1] > 0.8 * res[0.0][1]                                          # 10 % jitter: no cure (0.94)
    assert res[0.5][1] < 0.2 * res[0.0][1] and res[0.5][1] < 0.1 * single_pair      # averages down (~1/sqrt(432))


def test_off_blocks_exclude_every_pilot_block_and_partner():
    pm = build_pair_model(_cfg(30, drift=0.0), 2, 2, np.random.default_rng(0))
    off = set(pm.off_blocks.tolist())
    assert not (off & set(pm.on_blocks.tolist())) and not (off & set(pm.partners.tolist()))
    assert len(off) == pm.n_blocks - 2 * pm.n_on
