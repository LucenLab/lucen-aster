"""Step 4.3: per-element gains as smooth fields of position; the operator through them."""

import dataclasses

import numpy as np
import pytest

from asterism.forward.operator import Operator
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.forward.skull import GainField, sample_screen, sample_smooth_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = (-30000.0, 30000.0)


def _field(seed=0, modes=3, rms=0.1):
    return sample_smooth_screen(64, 64, 0.3, modes, rms, ROI, np.random.default_rng(seed))


def _op(field=None):
    ap = random_sparse(64, aperture_from_na(0.30, Z), np.random.default_rng(0))
    op = Operator(ap, ap, LAM, Z, Q_([-30.0, 30.0], "mm"))
    return op if field is None else op.with_gains(field)


def test_zero_modes_reproduces_the_flat_screen_bitwise():
    flat = sample_screen(1, 64, 64, 0.3, np.random.default_rng(7))
    f = sample_smooth_screen(64, 64, 0.3, 0, 0.1, ROI, np.random.default_rng(7))
    assert f.n_modes == 0 and np.array_equal(f.base_tx, flat.gain_tx[0]) and np.array_equal(f.base_rx, flat.gain_rx[0])


def test_at_matches_on_grid_and_modulation_rms():
    f = _field()
    grid = np.linspace(ROI[0], ROI[1], 601)
    g_tx, g_rx = f.on_grid(grid)
    a, b = f.at(grid[300])
    assert np.allclose(g_tx[:, 300], a) and np.allclose(g_rx[:, 300], b)
    mod = np.abs(g_tx / f.base_tx[:, None]) - 1.0
    assert np.sqrt(np.mean(mod**2)) == pytest.approx(0.1, rel=0.3)


def test_from_samples_round_trips_a_smooth_field():
    f = _field()
    x_p = np.linspace(ROI[0], ROI[1], 100)
    g_tx, g_rx = f.on_grid(x_p)
    est = GainField.from_samples(x_p, g_tx.T, g_rx.T)
    grid = np.linspace(ROI[0] + 500, ROI[1] - 500, 401)
    t, r = f.on_grid(grid)
    te, re = est.on_grid(grid)
    assert np.max(np.abs(te - t) / np.abs(t)) < 1e-3 and np.max(np.abs(re - r) / np.abs(r)) < 1e-3


@pytest.mark.parametrize("theta,attr", [
    (Centroid(Q_(1234.5, "um"), 0.7 - 0.2j, 0), "x"),
    (Blob(Q_(-800.0, "um"), Q_(300.0, "um"), 0.4 + 0.9j, 1), "x"),
    (Boundary(Q_(2100.0, "um"), Q_(50.0, "um"), 1.1 + 0.3j, 0j, 2), "x0"),
])
def test_analytic_derivative_through_a_smooth_field(theta, attr):
    op = _op(_field())
    h = 0.01
    def shifted(s):
        return dataclasses.replace(theta, **{attr: getattr(theta, attr) + Q_(s, "um")})
    fd = (op.K(shifted(h)) - op.K(shifted(-h))) / (2 * h)
    an = op.dK_dx(theta)
    assert np.linalg.norm(an - fd) / np.linalg.norm(an) < 1e-6


def test_rank_one_and_constant_field_equivalence():
    f = _field()
    op = _op(f)
    s = np.linalg.svd(op.K(Centroid(Q_(3000.0, "um"), 1.0, 0)), compute_uv=False)
    assert s[1] / s[0] < 1e-14
    flat = GainField.constant(f.base_tx, f.base_rx)
    op_f, op_v = _op(flat), _op().with_gains(f.base_tx, f.base_rx)
    assert np.allclose(op_f.A_tx, op_v.A_tx) and op_f.gain_tx is not None


def test_perturbed_field_scales_the_base_gains():
    f = _field()
    e_tx, e_rx = np.ones(64), np.ones(64)
    p = f.perturbed(1e-2, e_tx, e_rx)
    g, _ = f.on_grid([0.0, 5000.0])
    gp, _ = p.on_grid([0.0, 5000.0])
    assert np.allclose(gp, g * 1.01)


def test_assemble_with_spatial_modes_keeps_rank_one_and_leaves_the_flat_path_bitwise_unchanged():
    """forward_data.assemble: skull.spatial_modes > 0 builds op_true from a smooth field; 0 is
    the steps-2-3 flat screen, bitwise."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.forward_data import assemble
    from experiments.registry import resolve_config

    cfg = resolve_config(Path(__file__).resolve().parents[1] / "configs" / "experiments" / "E3_smoke.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["scene"].update({"kinds": ["centroid"], "n_levels": 2})
    cfg["run"]["save_raw_matrices"] = False
    flat = assemble(cfg, 3)
    again = assemble(cfg, 3)
    assert np.array_equal(flat.Y, again.Y) and flat.op_true.gains.n_modes == 0
    cfg["skull"].update({"spatial_modes": 3, "spatial_rms": 0.1})
    cfg["calibration"]["epsilon_cal"] = 1e-3
    smooth = assemble(cfg, 3)
    assert smooth.op_true.gains.n_modes == 3 and smooth.op_est.gains.n_modes == 3
    K = smooth.op_true.K(smooth.reference)
    s = np.linalg.svd(K, compute_uv=False)
    assert s[1] / s[0] < 1e-12                                       # E.7: still rank-1 through the field
    Kh = smooth.op_est.K(smooth.reference)
    assert 0.5e-3 < np.linalg.norm(Kh - K) / np.linalg.norm(K) < 3e-3   # eps applied to the field's base gains
    assert not np.array_equal(smooth.Y, flat.Y)
