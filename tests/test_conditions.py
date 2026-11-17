"""Conditions the harness idealised and can now change: clutter that is not periodic over the
ROI or that decorrelates between blocks, a null with another band limit, sources that drift.
Each default is checked to leave every existing run bitwise as it was."""

from pathlib import Path

import numpy as np
import pytest

from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import band_modes, block_mean_variance, sample_field, sample_mean_field
from asterism.forward.motion import averaged_K, shifted
from asterism.forward.primitives import Centroid
from asterism.units import Q_
from experiments.forward_data import assemble as assemble_cfg
from experiments.forward_data import sha256
from experiments.library import e3_conditions
from experiments.registry import resolve_config
from helpers import KC, KMAX, make_operator

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


@pytest.fixture(scope="module")
def op():
    return make_operator(n=32)


def small(name: str, seeds: int = 2) -> dict:
    cfg = resolve_config(EXP / f"{name}.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["run"].update({"seeds": seeds, "seed_base": 0, "save_raw_matrices": False})
    return cfg


# ---- clutter that is not periodic over the ROI ------------------------------------------------

def test_modes_of_a_longer_domain_are_more_numerous_and_keep_the_expected_square(op):
    grid = Q_(op.grid, "um")
    one, two = band_modes(grid, KC), band_modes(grid, KC, 2.0)
    assert one.shape[0] == 21 and two.shape[0] == 43                          # 2 floor(0.18 x 60 f) + 1
    assert np.array_equal(band_modes(grid, KC, 1.0), one)                      # the default is the old arithmetic
    pair = two[1] ** 2 + two[2] ** 2
    assert np.allclose(pair, 1.0)                                              # cos^2 + sin^2 at every node
    rng = np.random.default_rng(0)
    ms = np.mean([np.mean(sample_field(grid, KC, Q_(8.0, "nm"), rng, period_factor=2.0).magnitude[0] ** 2) for _ in range(400)])
    assert np.sqrt(ms) == pytest.approx(8.0, rel=0.05)


def test_a_field_of_a_longer_domain_gets_through_the_roi_null_and_not_through_a_matching_one(op):
    grid = Q_(op.grid, "um")
    field = sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(1), period_factor=2.0).magnitude[0]
    Yc = op.response(field)
    W1, W2 = build_whitener(op, KC, KMAX), build_whitener(op, KC, KMAX, 2.0)
    # 43 modes, but the operator senses low-k fields only under the aperture: their responses
    # span about 31 directions to 1e-10 (the 21 periodic ones about a dozen to 1e-4)
    assert W1.n_clutter_modes == 21 and 21 < W2.n_clutter_modes <= 43
    through = np.linalg.norm(W1.apply(Yc)) / np.linalg.norm(Yc)
    assert 1e-5 < through < 1e-2            # measured 4.7e-4: small, and 60-70 dB above a 60 dB source all the same
    assert np.linalg.norm(W2.apply(Yc)) / np.linalg.norm(Yc) < 1e-9            # exact again with the modes it was drawn from
    periodic = op.response(sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(1)).magnitude[0])
    assert np.linalg.norm(W1.apply(periodic)) / np.linalg.norm(periodic) < 1e-9


def test_a_null_with_the_band_limit_of_the_same_mode_count_is_the_same_null(op):
    """Modes sit 1/60 cycles/mm apart: 0.17 and 0.18 both hold ten pairs, 0.15 holds nine."""
    W = build_whitener(op, KC, KMAX)
    same = build_whitener(op, Q_(0.17, "cycle_per_mm"), KMAX)
    short = build_whitener(op, Q_(0.15, "cycle_per_mm"), KMAX)
    assert same.n_clutter_modes == 21 and np.array_equal(same.basis, W.basis)
    assert short.n_clutter_modes == 19
    Yc = op.response(sample_field(Q_(op.grid, "um"), KC, Q_(8.0, "nm"), np.random.default_rng(2)).magnitude[0])
    leak = np.linalg.norm(short.apply(Yc)) / np.linalg.norm(Yc)
    assert 1e-5 < leak < 1e-2               # measured 5.1e-4: most of the tenth pair's response lies in the span of the other nine


# ---- clutter that decorrelates between blocks -------------------------------------------------

def test_block_mean_variance_is_the_double_sum_and_has_the_right_limits():
    n, tau, block = 50, Q_(0.19, "s"), Q_(20.0, "ms")
    rho = np.exp(-0.02 / 0.19)
    direct = np.mean(rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n))))
    assert block_mean_variance(n, tau, block) == pytest.approx(direct, rel=1e-12)
    assert block_mean_variance(30000, Q_(1e9, "s"), block) == pytest.approx(1.0, abs=1e-6)        # never changes
    assert block_mean_variance(30000, Q_(1e-6, "s"), block) == pytest.approx(1 / 30000, rel=1e-6)  # new every block
    edge = [block_mean_variance(30000, Q_(t, "s"), block) for t in (5e5, 6e5, 7e5)]                # across the series switch
    assert edge[0] < edge[1] < edge[2] < 1.0


def test_the_block_mean_of_a_decorrelating_field_is_smaller_and_still_in_the_null(op):
    grid = Q_(op.grid, "um")
    kw = dict(n_blocks=30000, block_duration=Q_(20.0, "ms"))
    rms = lambda tau: np.sqrt(np.mean([np.mean(sample_mean_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(s),   # noqa: E731
                                                                 coherence_time=Q_(tau, "s"), **kw).magnitude ** 2) for s in range(200)]))
    assert rms(1e9) == pytest.approx(8.0, rel=0.08)
    assert rms(0.02) == pytest.approx(8.0 * np.sqrt(block_mean_variance(30000, Q_(0.02, "s"), Q_(20.0, "ms"))), rel=0.08)
    f = sample_mean_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(3), coherence_time=Q_(6.0, "s"), **kw).magnitude
    Yc = op.response(f)
    assert np.linalg.norm(build_whitener(op, KC, KMAX).apply(Yc)) / np.linalg.norm(Yc) < 1e-9


# ---- the assembly: defaults change nothing, each switch changes one thing ---------------------

def test_defaults_are_bitwise_what_they_were_and_each_condition_touches_only_its_own_part():
    cfg = small("E3_drift")
    cfg["noise"]["rho_agg_db"] = 60.0
    base = assemble_cfg(cfg, 3)
    explicit = small("E3_drift")
    explicit["noise"]["rho_agg_db"] = 60.0
    explicit["clutter"].update({"period_factor": 1.0, "coherence_time_s": None})
    explicit["estimator"].update({"k_c_cycles_per_mm": None, "null_period_factor": 1.0})
    explicit["motion"]["drift_um_per_s"] = 0.0
    assert sha256(assemble_cfg(explicit, 3).Y) == sha256(base.Y)
    assert base.clutter_leak_snr_db == float("-inf")                           # an exact null: nothing to report

    drift = small("E3_drift")
    drift["noise"]["rho_agg_db"] = 60.0
    drift["motion"]["drift_um_per_s"] = 0.5                                    # 300 um over the 600 s
    fd = assemble_cfg(drift, 3)
    assert np.array_equal(fd.noise, base.noise) and np.array_equal(fd.truth_x_um, base.truth_x_um)
    assert np.allclose(fd.Y - fd.Y_signal, base.Y - base.Y_signal, rtol=0, atol=1e-9 * np.abs(base.Y).max())   # same clutter
    assert np.linalg.norm(fd.Y_signal - base.Y_signal) > 1e-3 * np.linalg.norm(base.Y_signal)
    p = fd.reference
    ramp = 300.0 * (np.arange(32) / 31 - 0.5)
    assert abs(ramp.mean()) < 1e-9
    assert np.allclose(averaged_K(fd.op_true, p, ramp), np.mean([fd.op_true.K(shifted(p, d)) for d in ramp], axis=0))

    wide = small("E3_drift")
    wide["noise"]["rho_agg_db"] = 60.0
    wide["clutter"]["period_factor"] = 2.0
    fw = assemble_cfg(wide, 3)
    assert np.array_equal(fw.Y_signal, base.Y_signal) and np.isfinite(fw.clutter_leak_snr_db) and fw.clutter_leak_snr_db > 20.0
    wide["estimator"]["null_period_factor"] = 2.0
    fm = assemble_cfg(wide, 3)
    assert fm.whitener.n_clutter_modes > 21 and fm.clutter_leak_snr_db < 0.0   # matched: the leak is gone

    fast = small("E3_drift")
    fast["noise"]["rho_agg_db"] = 60.0
    fast["clutter"]["coherence_time_s"] = 0.02
    ff = assemble_cfg(fast, 3)
    ratio = np.linalg.norm(ff.Y - ff.Y_signal - ff.noise) / np.linalg.norm(base.Y - base.Y_signal - base.noise)
    assert 0.002 < ratio < 0.03                                                # about sqrt(2 / 30000) = 0.008 of the stationary field


def test_a_drifting_centroid_keeps_its_mean_position():
    """The smear is symmetric about the mean position, so a lone drifting centroid is fitted
    there: 300 um of drift, 60 dB, the error stays within a few CRB of a still source."""
    from asterism.estimator.peel import PeelConfig, peel
    from helpers import W_UM, assemble, make_whitener

    o = make_operator(n=64)
    W = make_whitener(o)
    p = Centroid(Q_(3010.0, "um"), 12.0 + 0j, 0)
    Y, sigma, noise, _ = assemble(o, W, [p], 60.0, np.random.default_rng(4))
    ramp = 300.0 * (np.arange(32) / 31 - 0.5)
    Yd = Y - o.K(p) + averaged_K(o, p, ramp)
    cfgp = PeelConfig(gate_z_db=14.0, ell_max=1, split_guard=False, kinds=("centroid",))
    still = peel(Y, o, W, Q_(o.grid, "um"), sigma, W_UM, cfgp).fits[0]
    moved = peel(Yd, o, W, Q_(o.grid, "um"), sigma, W_UM, cfgp).fits[0]
    crb = float(still.position_std.to("um").magnitude)
    assert abs(float((moved.theta.x - p.x).to("um").magnitude)) < 5 * crb


# ---- the body ---------------------------------------------------------------------------------

def test_the_conditions_body_reports_depth_false_features_and_leak_per_cell(tmp_path):
    cfg = small("E3_nonperiodic")
    cfg["scene"]["n_levels"] = 3
    cfg["noise"]["rho_agg_db"] = 60.0
    cfg["sweep"] = {"noise.rho_agg_db": [60.0], "clutter.period_factor": [1.0, 2.0], "estimator.null_period_factor": [1.0, 2.0]}
    out = e3_conditions(cfg, tmp_path, None)
    cell = {(c["axes"]["clutter.period_factor"], c["axes"]["estimator.null_period_factor"]): c for c in out["cells"]}
    assert len(cell) == 4 and out["claims"] == {} and out["supports"] == [] and out["passed"]
    assert cell[(1.0, 1.0)]["ell_mean"] == 3.0 and cell[(1.0, 1.0)]["clutter_leak_snr_db_mean"] == float("-inf")
    assert cell[(2.0, 1.0)]["clutter_leak_snr_db_mean"] > 20.0 and cell[(2.0, 1.0)]["ell_mean"] < 3.0   # the leak ends the ladder
    assert cell[(2.0, 2.0)]["ell_mean"] == 3.0 and cell[(2.0, 2.0)]["n_clutter_modes"] > 21             # the matching null restores it
    assert set(cell[(1.0, 1.0)]["per_level"]) >= {"located", "rms_error_um", "false_per_seed"}
