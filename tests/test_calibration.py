"""Step 4.4: the ARFI schedule, the rank-1 gain solve and the gauge-invariant residue."""

import numpy as np
import pytest

from asterism.calibration.arfi import PilotSchedule, schedule
from asterism.calibration.residual import achieved_eps_cal, model_residue, perturb_operator
from asterism.calibration.solve import predicted_eps_k, solve_gains, solve_operator
from asterism.constants import ISPTA_CAP
from asterism.forward.primitives import Centroid
from asterism.geometry.isoplanatic import tile
from asterism.units import Q_

from helpers import make_operator


@pytest.mark.parametrize("push,rate,quoted", [(300, 2, 93.5), (30, 24, 83.5), (10, 72, 78.8), (3, 240, 73.5)])
def test_schedule_reproduces_the_c2_table_within_1_db(push, rate, quoted):
    s = schedule(Q_(push, "us"), Q_(rate, "1/s"), Q_(600, "s"), ISPTA_CAP, n_patches=100)
    assert isinstance(s, PilotSchedule)
    assert abs(s.rho_pilot_db - quoted) < 1.0
    assert s.per_patch_db == pytest.approx(s.rho_pilot_db - 20.0, abs=1e-9)


def test_fewer_larger_pushes_emerge_as_the_optimum():
    rows = [schedule(Q_(p, "us"), Q_(r, "1/s"), Q_(600, "s"), ISPTA_CAP).rho_pilot_db
            for p, r in ((300, 2), (30, 24), (10, 72), (3, 240))]
    assert rows == sorted(rows, reverse=True)


def test_rank1_solve_recovers_the_screen_exactly_from_a_clean_block():
    op0 = make_operator(n=32, gains=False)
    op_true = make_operator(n=32)
    d = 330.0 + 0j
    D = op_true.K(Centroid(Q_(0.0, "um"), d, -1))
    K_raw = op0.K(Centroid(Q_(0.0, "um"), 1.0 + 0j, -1))
    gs = solve_gains(D, d, K_raw)
    assert gs.residual_rel < 1e-10 and gs.singular_ratio < 1e-10
    op_hat = op0.with_gains(gs.g_tx, gs.g_rx)
    assert model_residue(op_hat, op_true, 4321.0) < 1e-9          # gauge-invariant, anywhere in the ROI
    # the gauge itself is NOT recovered (c g_tx, g_rx / c), and must not need to be
    c = gs.g_tx[0] / op_true.gain_tx[0]
    assert np.allclose(gs.g_tx, c * op_true.gain_tx) and np.allclose(gs.g_rx, op_true.gain_rx / c)


def test_solve_operator_assembles_one_patch_or_a_field():
    op0 = make_operator(n=16, gains=False)
    op_true = make_operator(n=16)
    d = 100.0 + 0j
    xs = [-10000.0, 0.0, 10000.0]
    Ds = [op_true.K(Centroid(Q_(x, "um"), d, -1)) for x in xs]
    gains, solves = solve_operator(Ds[:1], xs[:1], d, op0)
    assert isinstance(gains, tuple) and len(solves) == 1
    field, solves = solve_operator(Ds, xs, d, op0)
    assert len(solves) == 3 and hasattr(field, "on_grid")
    assert model_residue(op0.with_gains(field), op_true, 5000.0) < 1e-6


def test_solve_error_is_sqrt_2m_over_rho():
    """eps_K = sqrt(M + Q) / rho_pilot (first-order LS on a rank-1 block), within 10 %
    averaged over draws -- the design review's one-draw 0.65 was low."""
    op0 = make_operator(n=64, gains=False)
    op_true = make_operator(n=64)
    d = 330.0 + 0j
    K_true = op_true.K(Centroid(Q_(0.0, "um"), d, -1))
    K_raw = op0.K(Centroid(Q_(0.0, "um"), 1.0 + 0j, -1))
    rng = np.random.default_rng(11)
    for rho_db in (60.0, 80.0):
        sigma = np.linalg.norm(K_true) / 10 ** (rho_db / 20)
        errs = []
        for _ in range(6):
            n = (rng.normal(size=K_true.shape) + 1j * rng.normal(size=K_true.shape)) * sigma / np.sqrt(2)
            gs = solve_gains(K_true + n, d, K_raw)
            errs.append(model_residue(op0.with_gains(gs.g_tx, gs.g_rx), op_true, 0.0))
        assert np.mean(errs) == pytest.approx(predicted_eps_k(64, rho_db), rel=0.1)


def test_perturbed_operator_residue_is_eps_and_gauge_invariant():
    rng = np.random.default_rng(3)
    op_true = make_operator(n=32)
    K = op_true.K(Centroid(Q_(0.0, "um"), 1.0 + 0j, 0))
    Kh = perturb_operator(K, 1e-2, rng)
    assert np.linalg.norm(Kh - K) / np.linalg.norm(K) == pytest.approx(1e-2, rel=0.1)
    op_g = op_true.with_gains(op_true.gain_tx * (2 + 1j), op_true.gain_rx / (2 + 1j))
    tiling = tile(Q_(60.0, "mm"), 4)
    assert achieved_eps_cal(op_g, op_true, tiling) < 1e-12


def test_inject_adds_the_pilot_to_alternate_blocks_and_jitter_drops_visits():
    from asterism.calibration.arfi import inject

    op = make_operator(n=16)
    s = schedule(Q_(10, "us"), Q_(72, "1/s"), Q_(600, "s"), ISPTA_CAP, n_patches=100, jitter=0.0)
    blocks = np.zeros((6, 16, 16), dtype=complex)
    out, on, which = inject(blocks, s, [-5000.0, 5000.0], op, np.random.default_rng(0))
    assert on.tolist() == [False, True, False, True, False, True] and which.tolist() == [-1, 0, -1, 1, -1, 0]
    assert np.allclose(out[1], op.K(Centroid(Q_(-5000.0, "um"), complex(s.displacement.magnitude), -1)))
    assert np.all(out[0] == 0) and np.allclose(out[3], op.K(Centroid(Q_(5000.0, "um"), complex(s.displacement.magnitude), -1)))
    s_j = schedule(Q_(10, "us"), Q_(72, "1/s"), Q_(600, "s"), ISPTA_CAP, n_patches=100, jitter=1.0)
    _, on_j, _ = inject(blocks, s_j, [0.0], op, np.random.default_rng(0))
    assert not on_j.any()                                   # every push jittered out of its block
