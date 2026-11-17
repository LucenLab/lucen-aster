"""Step 5: the three validations of Algorithm 1 line 10, the decoder's basis, the false-alarm
rate, and the E6 / E7 bodies on configs small enough to run in seconds."""

from pathlib import Path

import numpy as np
import pytest

from asterism.estimator.decode import basis_from_features, decode, template
from asterism.estimator.peel import PeelConfig, peel
from asterism.forward.primitives import Centroid
from asterism.units import Q_
from asterism.validate import bootstrap, heldout
from asterism.validate.falsealarm import false_feature_rate, rate_ci
from asterism.validate.remount import remount, survives
from experiments.forward_data import assemble as assemble_cfg
from experiments.forward_data import sha256
from experiments.library import e6_false_alarm, e7_end_to_end
from experiments.registry import resolve_config
from helpers import W_UM, assemble, make_operator, make_whitener

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"
CFG = PeelConfig(gate_z_db=14.0, ell_max=4, split_guard=False, kinds=("centroid",))


@pytest.fixture(scope="module")
def op():
    return make_operator()


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


@pytest.fixture(scope="module")
def two_sources(op, W):
    prims = [Centroid(Q_(-9000.0, "um"), 12.0 + 0j, 0), Centroid(Q_(8000.0, "um"), 6.0j, 1)]
    Y, sigma, _, _ = assemble(op, W, prims, 60.0, np.random.default_rng(11))
    return prims, Y, sigma


def small(name: str) -> dict:
    """An experiment config shrunk to 32 elements: seconds, not minutes."""
    cfg = resolve_config(EXP / f"{name}.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    return cfg


# ---- decode basis -------------------------------------------------------------------------

def test_basis_is_the_nulled_unit_templates_and_decodes_its_own_amplitudes(op, W, two_sources):
    prims, _, _ = two_sources
    Phi = basis_from_features(prims, op, W)
    assert Phi.shape == (W.shape[0] * W.shape[1], 2)
    assert np.array_equal(Phi[:, 1], template(op, W, prims[1]))
    assert np.allclose(W.basis_H @ Phi, 0, atol=1e-9 * np.abs(Phi).max())          # inside the null (invariant 3)
    a = np.array([3.0 - 1.0j, 0.5j])
    assert np.allclose(decode(Phi, Phi @ a), a)
    assert basis_from_features([], op, W).shape == (W.shape[0] * W.shape[1], 0)


# ---- held-out channels --------------------------------------------------------------------

def test_split_channels_partitions_the_receive_elements():
    train, held = heldout.split_channels(128, 0.1, np.random.default_rng(0))
    assert held.size == 13 and train.size == 115
    assert np.array_equal(np.sort(np.concatenate([train, held])), np.arange(128))
    assert heldout.split_channels(4, 0.99, np.random.default_rng(0))[0].size == 1     # never empties the training set


def test_true_features_predict_held_out_channels_and_an_invented_one_does_not(op, W, two_sources):
    prims, Y, _ = two_sources
    _, held = heldout.split_channels(W.shape[1], 0.1, np.random.default_rng(1))
    err = heldout.prediction_error(Y, prims, op, W, held)
    assert err < 0.05                                           # the held-out columns are explained to the noise
    assert heldout.prediction_error(Y, [], op, W, held) == pytest.approx(1.0)
    ghost = Centroid(Q_(-1000.0, "um"), 1.0 + 0j, 2)            # nothing is there
    support = heldout.feature_support(Y, [*prims, ghost], op, W, held)
    assert support[0] > 0 and support[1] > 0
    assert abs(support[2]) < 0.01 * support[1]


# ---- bootstrap ----------------------------------------------------------------------------

def test_a_strong_feature_survives_every_resample_and_the_null_finds_nothing(op, W, two_sources):
    prims, Y, sigma = two_sources
    rng = np.random.default_rng(2)
    p = bootstrap.survival(Y, prims, op, W, sigma, 6, rng, w=W_UM, cfg=CFG)
    p_null = bootstrap.survival(Y, prims, op, W, sigma, 6, rng, w=W_UM, cfg=CFG, null=True)
    assert np.array_equal(p, [1.0, 1.0]) and np.array_equal(p_null, [0.0, 0.0])
    assert bootstrap.threshold(p_null, 200) == 0.5
    assert bootstrap.threshold(np.array([0.6]), 100) == pytest.approx(0.75)
    assert bootstrap.survival(Y, [], op, W, sigma, 6, rng, w=W_UM, cfg=CFG).size == 0


def test_a_feature_just_above_the_gate_does_not_survive_a_3_db_harder_one(op, W):
    """The resample carries sqrt(2) sigma: a lone source 2 dB above the gate is below it there."""
    prim = Centroid(Q_(2000.0, "um"), 12.0 + 0j, 0)
    Y, sigma, _, _ = assemble(op, W, [prim], 17.0, np.random.default_rng(4))      # ~16 dB after the null
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, CFG)
    assert tr.ell == 1
    p = bootstrap.survival(Y, [tr.fits[0].theta], op, W, sigma, 12, np.random.default_rng(5), w=W_UM, cfg=CFG)
    assert p[0] < 0.5


# ---- remount ------------------------------------------------------------------------------

def test_survives_is_within_a_tenth_of_w():
    a, b = Q_([0.0, 5000.0, 9000.0], "um"), Q_([5090.0, 40.0], "um")
    assert survives(a, b, Q_(1000.0, "um")).tolist() == [True, True, False]
    assert survives(a, Q_([], "um"), Q_(1000.0, "um")).tolist() == [False] * 3
    assert survives(Q_([], "um"), b, Q_(1000.0, "um")).size == 0
    with pytest.raises(Exception):
        survives(a, b, 1000.0)                                   # invariant 8: bare float


def test_a_remount_keeps_the_scene_and_redraws_everything_else():
    cfg = small("E7_end_to_end")
    fd = assemble_cfg(cfg, 3)
    fm = remount(fd.scene, cfg, np.random.default_rng(0))
    fm2 = remount(fd.scene, cfg, np.random.default_rng(0))
    assert fm.scene is fd.scene
    assert sha256(fm.Y) != sha256(fd.Y) and sha256(fm.Y) == sha256(fm2.Y)
    k_a, k_b = fm.op_true.K(fd.reference), fd.op_true.K(fd.reference)
    assert np.linalg.norm(k_a - k_b) > 0.1 * np.linalg.norm(k_b)                       # a different screen
    assert fm.static_offsets_um == [0.0] * len(fd.scene.primitives)
    with pytest.raises(ValueError, match="mount_seed"):
        assemble_cfg(cfg, 3, scene=fd.scene)


def test_deformation_is_drawn_after_everything_else():
    """The default path draws nothing new (bitwise unchanged), and switching deformation on
    changes the signal only: scene, clutter and noise are the same draws."""
    cfg = small("E7_end_to_end")
    fd = assemble_cfg(cfg, 3)
    assert sha256(assemble_cfg(cfg, 3, deformation_um=0.0, static_shift_um=0.0).Y) == sha256(fd.Y)
    fx = assemble_cfg(cfg, 3, deformation_um=7.0, static_shift_um=7.0)
    assert np.array_equal(fx.noise, fd.noise) and np.array_equal(fx.truth_x_um, fd.truth_x_um)
    assert np.allclose(fx.Y - fx.Y_signal, fd.Y - fd.Y_signal, rtol=0, atol=1e-9 * np.abs(fd.Y).max())   # same clutter
    change = np.linalg.norm(fx.Y_signal - fd.Y_signal) / np.linalg.norm(fd.Y_signal)
    assert 1e-4 < change < 0.2                                  # a few um against a ~1 mm point response
    shifts = np.asarray(fx.static_offsets_um)
    assert shifts.size == len(fd.scene.primitives) and 0 < np.abs(shifts).max() < 50.0


# ---- false alarms and E6 ------------------------------------------------------------------

def test_rate_ci_is_the_exact_poisson_interval():
    zero = rate_ci([0] * 200)
    assert zero["rate"] == 0.0 and zero["ci95"][0] == 0.0 and zero["ci95"][1] == pytest.approx(3.689 / 200, rel=1e-3)
    three = rate_ci([1, 0, 2, 0, 0, 0, 0, 0, 0, 0])
    assert three["rate"] == pytest.approx(0.3) and three["n_features"] == 3
    assert three["ci95"] == pytest.approx([0.06187, 0.87673], rel=1e-3)             # Garwood, k = 3, n = 10


def test_false_feature_rate_runs_empty_scenes_through_the_ladder_body():
    out = false_feature_rate(small("E6_false_alarm"), 14.0, 3, np.random.default_rng(0))
    assert out["n_scenes"] == 3 and out["rate"] == 0.0


def test_e6_body_reports_a_rate_per_gate_and_judges_the_operating_gate(tmp_path):
    cfg = small("E6_false_alarm")
    cfg["run"]["seeds"] = 3
    cfg["sweep"] = {"estimator.gate_z_db": [2.0, 14.0]}
    out = e6_false_alarm(cfg, tmp_path, None)
    low, op_gate = out["rows"]
    assert low["gate_z_db"] == 2.0 and low["false_features_per_scene"] > 0          # a 2 dB gate fires on noise
    assert op_gate["false_features_per_scene"] == 0.0 and op_gate["ci95"][1] == pytest.approx(3.689 / 3, rel=1e-3)
    assert out["gate_for_1pct"] == 14.0 and out["operating_gate_z_db"] == 14.0
    assert out["supports"] == ["S5-false-feature-rate"] and out["refutes"] == []
    cfg["scene"]["n_levels"] = 2
    with pytest.raises(ValueError, match="empty scene"):
        e6_false_alarm(cfg, tmp_path / "b", None)


# ---- E7 -----------------------------------------------------------------------------------

def test_e7_body_maps_validates_and_decodes(tmp_path):
    cfg = small("E7_end_to_end")
    cfg["scene"].update({"n_levels": 2, "kinds": ["centroid"]})
    cfg["noise"]["rho_agg_db"] = 66.0
    cfg["validate"].update({"n_bootstrap": 4, "n_remounts": 3})
    cfg["decode"]["n_trials"] = 40
    cfg["motion"]["nonrigid_um"] = [7.0]
    out = e7_end_to_end(cfg, tmp_path, None)
    assert [a["deformation_um"] for a in out["amplitudes"]] == [0.0, 7.0]
    base = out["amplitudes"][0]
    assert base["true_surviving_mean"] >= 1.0 and base["false_surviving_mean"] == 0.0
    assert base["decoder_accuracy_by_level"]["0"] > 0.9              # level 0 at 6 dB per decision (JSON keys)
    assert 0.0 <= base["decoder_accuracy_heldout_remount"] <= 1.0
    assert out["floors"][0]["deformation_floor_um"] == 0.0 and out["floors"][0]["within_acquisition_excess_um"] == 0.0
    assert np.isfinite(out["floors"][1]["deformation_floor_um"])
    assert set(out["claims"]) == {"E8-floor3-deformation"} and out["passed"]
