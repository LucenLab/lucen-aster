"""Screen self-calibration on the clutter's own leak (calibration/selfcal.py).

The contracts: from a screen that is off by up to 10 % per element it converges, in a few
Gauss-Newton steps, to the same place whatever the start; a perfect screen is left alone; an
error that leaks nothing (the gauge) is not touched; and a ladder at a calibration error where
the leak projection alone fails is clean with it.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from asterism.calibration.residual import model_residue
from asterism.calibration.selfcal import _scaled, selfcal_on_clutter
from asterism.forward.clutter import sample_field
from asterism.forward.primitives import Centroid
from asterism.forward.skull import GainField, sample_smooth_screen
from asterism.units import Q_
from experiments.ladder import run_seed
from experiments.registry import resolve_config
from helpers import KC, KMAX, assemble, make_operator, make_whitener

ROOT = Path(__file__).resolve().parents[1]
X0 = 3010.0


@pytest.fixture(scope="module")
def data():
    """A 64-element true operator, one 48 dB centroid, the 8 nm clutter and noise."""
    op = make_operator(n=64)
    W = make_whitener(op)
    Y, sigma, noise, _ = assemble(op, W, [Centroid(Q_(X0, "um"), 12.0 + 0j, 0)], 48.0, np.random.default_rng(7))
    return op, W, Y, sigma, noise


def off_by(op, eps: float, seed: int):
    """The estimator's copy of ``op``: every element gain off by eps times a unit complex normal."""
    rng = np.random.default_rng(seed)
    M, Q = op.shape
    e_tx = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
    e_rx = (rng.normal(size=Q) + 1j * rng.normal(size=Q)) / np.sqrt(2.0)
    return op.with_gains(op.gain_tx * (1 + eps * e_tx), op.gain_rx * (1 + eps * e_rx))


def clutter_through(sc, op, Y, noise) -> float:
    """Share of the CLUTTER's amplitude that the self-calibrated null lets through."""
    Yc = Y - op.K(Centroid(Q_(X0, "um"), 12.0 + 0j, 0)) - noise
    return float(np.linalg.norm(sc.whitener.apply(Yc)) / np.linalg.norm(Yc))


def test_it_converges_from_ten_percent_to_where_it_ends_from_one_percent(data):
    op, _, Y, _, noise = data
    far = selfcal_on_clutter(Y, off_by(op, 0.1, 1), KC, KMAX, iterations=4)
    near = selfcal_on_clutter(Y, off_by(op, 0.01, 1), KC, KMAX, iterations=4)
    assert 0.05 < far.step_rms[0] < 0.2                                # the first step is the error itself
    assert far.step_rms[-1] < 1e-4 * far.step_rms[0] and near.step_rms[-1] < 1e-4 * near.step_rms[0]
    assert all(b <= a for a, b in zip(far.step_rms, far.step_rms[1:]))   # no step larger than the one before
    assert far.step_rms[-1] == 0.0 and far.eps_prior[-1] == 0.0          # and it stops itself: nothing left to explain
    assert far.eps_prior[0] == pytest.approx(0.1, rel=0.3) and near.eps_prior[0] == pytest.approx(0.01, rel=0.3)   # it measures the error
    assert far.leak_rel[0] > 100 * far.leak_rel[-1]
    assert far.leak_rel[-1] == pytest.approx(near.leak_rel[-1], rel=2e-2)       # the same place: the source and the noise
    # what the null still lets through of the clutter itself: under a hundredth of what it did
    Yc = Y - op.K(Centroid(Q_(X0, "um"), 12.0 + 0j, 0)) - noise
    before = np.linalg.norm(make_whitener(off_by(op, 0.1, 1)).apply(Yc)) / np.linalg.norm(Yc)
    assert clutter_through(far, op, Y, noise) < 1e-2 * before


def test_the_source_model_improves_too(data):
    op, _, Y, _, _ = data
    start = off_by(op, 0.01, 2)
    sc = selfcal_on_clutter(Y, start, KC, KMAX, iterations=3)
    assert model_residue(sc.operator, op, X0) < 0.5 * model_residue(start, op, X0)      # the part the clutter cannot see stays


def test_a_perfect_screen_is_left_alone_and_the_sources_are_what_bias_it(data):
    """With the true screen the only thing in the null is the source and the noise. A plain
    least-squares step still moved the gains by 3e-3 (the directions the clutter barely senses
    amplify whatever else is there); the shrunk step moves them by under 1e-4, and by nothing
    when there is no source for the regressors to explain."""
    op, W, Y, sigma, noise = data
    sc = selfcal_on_clutter(Y, op, KC, KMAX, iterations=1)
    assert sc.step_rms[0] < 1e-4
    assert sc.leak_rel[1] <= sc.leak_rel[0] * (1 + 1e-9)
    grid = Q_(op.grid, "um")
    quiet = op.response(sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(3)).magnitude[0]) + 1e-3 * noise
    bare = selfcal_on_clutter(quiet, op, KC, KMAX, iterations=1)
    assert bare.step_rms[0] <= sc.step_rms[0] and bare.step_rms[0] < 1e-6


def test_the_gauge_leaks_nothing_and_is_not_touched(data):
    """(c g_tx, g_rx / c) changes no model matrix: same leak, same step as the true screen."""
    op, _, Y, _, _ = data
    c = 1.7 * np.exp(0.4j)
    gauged = op.with_gains(c * op.gain_tx, op.gain_rx / c)
    a = selfcal_on_clutter(Y, op, KC, KMAX, iterations=1)
    b = selfcal_on_clutter(Y, gauged, KC, KMAX, iterations=1)
    assert b.leak_rel[0] == pytest.approx(a.leak_rel[0], rel=1e-9)
    assert b.step_rms[0] == pytest.approx(a.step_rms[0], rel=1e-6, abs=1e-12)


def test_a_field_screen_is_corrected_through_its_base_gains():
    op0 = make_operator(n=16, gains=False)
    field = sample_smooth_screen(16, 16, 0.3, 2, 0.1, tuple(op0.roi.to("um").magnitude), np.random.default_rng(0))
    op = op0.with_gains(field)
    e_tx, e_rx = 0.01 * np.arange(16), -0.02j * np.ones(16)
    scaled = _scaled(op, e_tx, e_rx)
    for x in (-20000.0, 0.0, 12345.0):
        g_tx, g_rx = field.at(x)
        s_tx, s_rx = scaled.gains.at(x)
        assert np.allclose(s_tx, g_tx * (1 + e_tx)) and np.allclose(s_rx, g_rx * (1 + e_rx))
    flat = _scaled(make_operator(n=16), e_tx, e_rx)
    assert np.allclose(flat.gains.at(0.0)[0], make_operator(n=16).gain_tx * (1 + e_tx))


def test_a_screen_interpolated_from_pilots_is_corrected_through_its_samples(data):
    """A field built from pilot samples (GainField.from_samples) IS the splines through them and
    ignores its base gains, so the correction has to scale the samples. Up to 0.4.0 it scaled the
    base gains: after several pilots the self-calibration did nothing, silently (E10
    c83435116b61: eps_cal_used equals eps_cal_pilot in every five-pilot cell of the selfcal
    recipe). Five equal pilots are one screen and must end where one screen ends."""
    op, _, Y, _, _ = data
    wrong = off_by(op, 0.02, 4)
    x_p = [-24000.0, -12000.0, 0.0, 12000.0, 24000.0]
    sampled = op.with_gains(GainField.from_samples(x_p, np.tile(wrong.gain_tx, (5, 1)), np.tile(wrong.gain_rx, (5, 1))))
    e_tx, e_rx = 0.01 * np.arange(64), -0.02j * np.ones(64)
    s_tx, s_rx = _scaled(sampled, e_tx, e_rx).gains.at(7000.0)
    assert np.allclose(s_tx, wrong.gain_tx * (1 + e_tx)) and np.allclose(s_rx, wrong.gain_rx * (1 + e_rx))
    flat = selfcal_on_clutter(Y, wrong, KC, KMAX, iterations=3)
    sc = selfcal_on_clutter(Y, sampled, KC, KMAX, iterations=3)
    assert sc.leak_rel[-1] < 0.2 * sc.leak_rel[0]
    assert sc.leak_rel[-1] == pytest.approx(flat.leak_rel[-1], rel=1e-6)
    assert model_residue(sc.operator, op, X0) == pytest.approx(model_residue(flat.operator, op, X0), rel=1e-6)


def small_ladder(**estimator) -> dict:
    cfg = resolve_config(ROOT / "configs" / "experiments" / "E3_drift.yaml")
    cfg["array"]["n_elements"] = 64
    cfg["scene"]["n_levels"] = 3
    cfg["noise"]["rho_agg_db"] = 66.0
    cfg["calibration"]["epsilon_cal"] = 3e-2
    cfg["estimator"].update(estimator)
    return cfg


def test_a_ladder_at_three_percent_is_clean_with_self_calibration_and_not_with_the_leak_projection_alone():
    """eps_cal = 3e-2 is worse than the pilot loop delivers (2e-2 at 600 s). Two leak-projection
    steps leave clutter above the gate there; self-calibration and one step leave none."""
    old, _ = run_seed(small_ladder(leak_projection=2), 3)
    new, _ = run_seed(small_ladder(leak_projection=1, clutter_selfcal=3), 3)
    assert old["selfcal"] == {}
    assert old["n_false_features"] > 0 or old["ell_realised"] < 3
    assert new["ell_realised"] == 3 and new["n_false_features"] == 0 and new["stop_reason"] == "gate"
    cal = new["selfcal"]
    assert cal["clutter_leak_snr_db_after"] < 14.0                       # under the gate
    assert cal["model_residue_after"] < 0.3 * cal["model_residue_before"]
    assert len(cal["selfcal_step_rms"]) == 1 and cal["selfcal_step_rms"][0][-1] < 1e-2 * cal["selfcal_step_rms"][0][0]


def test_two_passes_subtract_the_bright_features_before_the_second_solve():
    rec, _ = run_seed(small_ladder(leak_projection=1, clutter_selfcal=3, selfcal_passes=2), 3)
    cal = rec["selfcal"]
    assert len(cal["selfcal_step_rms"]) == 2 and cal["selfcal_subtracted"] and 1 <= cal["selfcal_subtracted"][0] <= 3
    assert rec["ell_realised"] == 3 and rec["n_false_features"] == 0


def test_with_the_switch_off_the_ladder_is_bitwise_what_it_was():
    cfg = small_ladder()
    cfg["calibration"]["epsilon_cal"] = 0.0
    explicit = copy.deepcopy(cfg)
    explicit["estimator"].update({"clutter_selfcal": 0, "selfcal_passes": 1})
    a, _ = run_seed(cfg, 3)
    b, _ = run_seed(explicit, 3)
    assert a["sha256_residual"] == b["sha256_residual"] and a["selfcal"] == {} and a["peel_x_um"] == b["peel_x_um"]


# ---- E10: the chain on one acquisition ---------------------------------------------------------

def test_e10_solves_its_screen_from_its_own_pilots_and_peels_with_it(tmp_path):
    from experiments.e10_seed import RECIPES, pilot_positions_um
    from experiments.library import e10_calibrated_ladder

    cfg = resolve_config(ROOT / "configs" / "experiments" / "E10_calibrated_ladder.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["scene"]["n_levels"] = 3
    cfg["noise"]["rho_agg_db"] = 60.0
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    cfg["sweep"] = {"calibration.arm": ["oracle", "pilot"], "calibration.recipe": ["none", "selfcal"],
                    "calibration.n_pilot_patches": [1, 3], "skull.spatial_modes": [0]}
    out = e10_calibrated_ladder(cfg, tmp_path, None)
    assert len(out["cells"]) == 8 and out["claims"] == {} and out["passed"]
    cell = {(c["axes"]["calibration.arm"], c["axes"]["calibration.recipe"], c["axes"]["calibration.n_pilot_patches"]): c
            for c in out["cells"]}
    oracle = cell[("oracle", "none", 1)]
    assert oracle["ell_realised_mean"] == 3.0 and oracle["false_features_per_seed"] == 0.0
    assert oracle["eps_cal_used_worst"] == 0.0 and oracle["n_pilot_visits"] > 0
    bare, cal = cell[("pilot", "none", 1)], cell[("pilot", "selfcal", 1)]
    assert 1e-4 < bare["eps_cal_pilot"] < 0.5                                 # the pilot solve is off by a measurable amount
    assert cal["eps_cal_used_worst"] < bare["eps_cal_used_worst"]             # self-calibration moves the screen towards the truth
    assert cal["ell_realised_mean"] >= bare["ell_realised_mean"]
    assert set(cal["per_level"]) >= {"located", "false_per_seed"}
    assert set(RECIPES) == {"none", "leak2", "selfcal"}
    assert np.allclose(pilot_positions_um(cfg, 1), [0.0]) and np.allclose(pilot_positions_um(cfg, 3), [-20000.0, 0.0, 20000.0])
    cfg["calibration"]["recipe"] = "nonsense"
    cfg["sweep"] = {"calibration.arm": ["pilot"]}
    with pytest.raises(ValueError, match="recipe"):
        e10_calibrated_ladder(cfg, tmp_path / "b", None)
