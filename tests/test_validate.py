"""Step 5: the three validations of Algorithm 1 line 10, the decoder's basis, the false-alarm
rate, and the E6 / E7 bodies on configs small enough to run in seconds."""

from pathlib import Path

import numpy as np
import pytest

from asterism.estimator.decode import basis_from_features, decode, template
from asterism.estimator.peel import PeelConfig, peel
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.units import Q_
from asterism.validate import bootstrap, heldout
from asterism.validate.falsealarm import false_feature_rate, rate_ci
from asterism.validate.remount import register, register_basis, remount, survives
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


# ---- the held-out z-test (0.4.0) -----------------------------------------------------------

def test_the_restricted_operator_is_the_full_one_without_the_held_out_columns(op):
    widths = {"boundary": Q_(50.0, "um"), "blob": Q_(300.0, "um")}
    train, held = heldout.split_channels(op.shape[1], 0.1, np.random.default_rng(1))
    op_t = heldout.restrict_rx(op, train, widths)
    assert op_t.shape == (op.shape[0], train.size)
    for theta in (Centroid(Q_(2010.0, "um"), 3.0 - 1.0j, 0), Blob(Q_(-7000.0, "um"), widths["blob"], 2.0 + 0j, 1),
                  Boundary(Q_(11000.0, "um"), widths["boundary"], 1.5j, 0j, 2)):
        full = op.K(theta)[:, train]
        assert np.allclose(op_t.K(theta), full, rtol=0, atol=1e-12 * np.abs(full).max())      # amplitudes mean the same
        assert np.allclose(op_t.dK_dx(theta), op.dK_dx(theta)[:, train], rtol=0, atol=1e-12 * np.abs(op.dK_dx(theta)).max())


def test_held_out_z_is_standard_normal_for_a_feature_that_is_not_there_and_as_expected_for_one_that_is(op, W):
    """The statistic's two distributions, with the feature list fixed before the noise is drawn
    (so nothing was selected on the held-out noise): a ghost has z ~ N(0, 1), a real feature
    z ~ N(z_expected, 1)."""
    prims = [Centroid(Q_(-9000.0, "um"), 12.0 + 0j, 0), Centroid(Q_(8000.0, "um"), 6.0j, 1)]
    ghost = Centroid(Q_(-1000.0, "um"), 0.4 + 0j, 2)
    _, held = heldout.split_channels(W.shape[1], 0.1, np.random.default_rng(1))
    zs, exp = [], None
    for seed in range(120):
        Y, sigma, _, _ = assemble(op, W, prims, 40.0, np.random.default_rng(1000 + seed))
        z, exp = heldout.z_scores(Y, [*prims, ghost], op, W, held, sigma)
        zs.append(z)
    zs = np.array(zs)
    assert abs(zs[:, 2].mean()) < 0.3 and 0.8 < zs[:, 2].std(ddof=1) < 1.2                 # the ghost: N(0, 1)
    for k in (0, 1):
        assert abs(zs[:, k].mean() - exp[k]) < 0.3 and 0.8 < zs[:, k].std(ddof=1) < 1.2    # the real ones: N(expected, 1)
    assert exp[0] > 20 and heldout.power(exp, 0.01)[0] == pytest.approx(1.0)
    assert heldout.z_threshold(0.01) == pytest.approx(2.326, abs=1e-3)
    assert heldout.power(np.array([heldout.z_threshold(0.01)]), 0.01)[0] == pytest.approx(0.5)
    assert heldout.z_scores(Y, [], op, W, held, sigma)[0].size == 0


def test_a_noise_born_feature_passes_when_the_map_saw_the_channels_and_not_when_it_did_not():
    """Why the map is peeled on the training channels. Empty scenes, a gate low enough (8 dB)
    for noise to be detected, 400 of them at 32 elements. A detection made with every channel
    was selected on the noise it is then tested on: its held-out z averages 0.80 (69
    detections), where a feature that is not there should average 0. One made without the
    held-out channels has z ~ N(0, 1): mean 0.06, sd 1.05, none of 82 above the 1 % threshold."""
    o = make_operator(n=32)
    Wf = make_whitener(o)
    grid = Q_(o.grid, "um")
    cfg = PeelConfig(gate_z_db=8.0, ell_max=2, split_guard=False, kinds=("centroid",))
    train, held = heldout.split_channels(o.shape[1], 0.1, np.random.default_rng(1))
    o_t = heldout.restrict_rx(o, train)
    W_t = make_whitener(o_t)
    seen, unseen = [], []
    sigma = 1.0
    for seed in range(400):
        Y = np.random.default_rng(seed).normal(size=(o.shape[0], o.shape[1], 2)) @ np.array([1.0, 1.0j]) / np.sqrt(2.0)
        for store, (Yd, od, Wd) in ((seen, (Y, o, Wf)), (unseen, (Y[:, train], o_t, W_t))):
            tr = peel(Yd, od, Wd, grid, sigma, W_UM, cfg)
            if tr.ell:
                store.extend(heldout.z_scores(Y, [f.theta for f in tr.fits], o, Wf, held, sigma)[0])
    assert len(seen) > 50 and len(unseen) > 50
    assert np.mean(seen) > 0.5                              # selected on the very noise it is tested on
    assert abs(np.mean(unseen)) < 0.4                       # an honest N(0, 1)
    assert np.mean(np.array(unseen) > heldout.z_threshold(0.01)) < 0.06


# ---- bootstrap by full re-peel ---------------------------------------------------------------

def test_the_full_re_peel_finds_strong_features_in_every_resample(op, W, two_sources):
    prims, Y, sigma = two_sources
    p = bootstrap.survival_repeel(Y, prims, op, W, sigma, 3, np.random.default_rng(2), w=W_UM, cfg=CFG)
    assert np.array_equal(p, [1.0, 1.0])
    assert bootstrap.survival_repeel(Y, [], op, W, sigma, 3, np.random.default_rng(2), w=W_UM, cfg=CFG).size == 0
    far = [Centroid(Q_(20000.0, "um"), 1.0 + 0j, 0)]                                  # nothing is there
    assert bootstrap.survival_repeel(Y, far, op, W, sigma, 3, np.random.default_rng(2), w=W_UM, cfg=CFG)[0] == 0.0


# ---- pose and registration -------------------------------------------------------------------

def test_register_recovers_a_rigid_offset_from_two_feature_lists():
    w, lim = Q_(1000.0, "um"), Q_(700.0, "um")
    a = np.array([-20000.0, -9000.0, 500.0, 8000.0, 21000.0])
    jitter = np.array([3.0, -5.0, 0.0, 8.0, -2.0])
    b = np.concatenate([(a + 237.0 + jitter)[[0, 1, 3, 4]], [15000.0]])               # one lost, one new
    assert float(register(Q_(a, "um"), Q_(b, "um"), w, lim).to("um").magnitude) == pytest.approx(237.0, abs=6.0)
    assert float(register(Q_(a, "um"), Q_(a - 610.0, "um"), w, lim).to("um").magnitude) == pytest.approx(-610.0)
    assert float(register(Q_(a, "um"), Q_(a + 5000.0, "um"), w, lim).to("um").magnitude) == 0.0     # beyond the search
    assert float(register(Q_(a, "um"), Q_([], "um"), w, lim).to("um").magnitude) == 0.0
    with pytest.raises(Exception):
        register(Q_(a, "um"), Q_(b, "um"), 1000.0, lim)                                # invariant 8: bare float


def test_a_pose_offset_moves_every_primitive_alike_and_is_registered_from_the_data():
    cfg = small("E7_end_to_end")
    cfg["scene"].update({"n_levels": 3, "kinds": ["centroid"]})
    cfg["noise"]["rho_agg_db"] = 60.0
    fd = assemble_cfg(cfg, 3)
    fm = remount(fd.scene, cfg, np.random.default_rng(0), pose_shift_um=180.0)
    f0 = remount(fd.scene, cfg, np.random.default_rng(0))
    assert fm.static_offsets_um == [180.0] * len(fd.scene.primitives)
    assert np.array_equal(fm.noise, f0.noise) and sha256(fm.Y) != sha256(f0.Y)        # only the signal moved
    thetas = list(fd.scene.primitives)
    d_hat = register_basis(fm.Y, thetas, fm.op_est, fm.whitener, fd.w, Q_(600.0, "um"))
    assert float(d_hat.to("um").magnitude) == pytest.approx(180.0, abs=5.0)
    assert float(register_basis(f0.Y, thetas, f0.op_est, f0.whitener, fd.w, Q_(600.0, "um")).to("um").magnitude) == pytest.approx(0.0, abs=5.0)
    assert float(register_basis(fm.Y, [], fm.op_est, fm.whitener, fd.w, Q_(600.0, "um")).to("um").magnitude) == 0.0


# ---- E7 -----------------------------------------------------------------------------------

def test_e7_body_maps_validates_and_decodes(tmp_path):
    cfg = small("E7_end_to_end")
    cfg["scene"].update({"n_levels": 2, "kinds": ["centroid"]})
    cfg["noise"]["rho_agg_db"] = 66.0
    cfg["sweep"] = {"estimator.variant": ["greedy", "refit"]}
    cfg["validate"].update({"n_bootstrap": 4, "n_bootstrap_repeel": 2, "n_remounts": 3, "pose_shift_um": 300.0})
    cfg["decode"].update({"n_trials": 40, "snr_db_list": [0.0, 6.0, 18.0]})
    cfg["motion"]["nonrigid_um"] = [7.0]
    out = e7_end_to_end(cfg, tmp_path, None)
    assert out["reference_variant"] == "refit" and set(out["variants"]) == {"greedy", "refit"}
    assert [a["deformation_um"] for a in out["amplitudes"]] == [0.0, 7.0]
    base = out["amplitudes"][0]
    assert base["true_surviving_mean"] >= 1.0 and base["false_surviving_mean"] == 0.0
    assert base["by_kind"]["centroid"]["true_surviving"] >= 1.0 and base["by_kind"]["centroid"]["false_surviving"] == 0.0
    assert base["pass_rate_by_truth"]["heldout"]["true_features"] == 1.0              # 66 dB: z in the hundreds
    assert base["heldout_power_true_features_mean"] == pytest.approx(1.0)
    assert base["registration_rms_um"] < 5.0 and base["decode_registration_rms_um"] < 5.0       # +-300 um poses, found
    assert base["bootstrap_agreement"]["same_verdict"] == 1.0
    assert base["decoder_accuracy_by_level"]["0"] > 0.9              # level 0 at 6 dB per decision (JSON keys)
    by_snr = base["decoder_accuracy_by_snr"]
    assert list(by_snr) == ["6", "0", "18"] and by_snr["0"] <= by_snr["6"] <= by_snr["18"]
    assert 0.0 <= base["decoder_accuracy_heldout_remount"] <= 1.0
    assert out["floors"][0]["deformation_floor_um"] == 0.0 and out["floors"][0]["within_acquisition_excess_um"] == 0.0
    assert np.isfinite(out["floors"][1]["deformation_floor_um"])
    assert out["claims"] == {} and out["supports"] == [] and out["passed"]           # the deformation is an input


def test_register_weighs_the_pairs_by_how_well_the_map_located_them():
    """Two features, one located to 1 um and one to 30 um, found 2 um and 40 um from where the
    offset alone would put them: the median splits the difference, the weighted mean follows
    the precise one."""
    w, lim = Q_(1000.0, "um"), Q_(700.0, "um")
    a = Q_([0.0, 9000.0], "um")
    b = Q_([100.0 + 2.0, 9000.0 + 100.0 + 40.0], "um")
    assert float(register(a, b, w, lim).to("um").magnitude) == pytest.approx(121.0)
    d = float(register(a, b, w, lim, std_a=Q_([1.0, 30.0], "um")).to("um").magnitude)
    assert d == pytest.approx(102.0, abs=0.1)
    assert float(register(a, b, w, lim, std_a=Q_([np.nan, np.nan], "um")).to("um").magnitude) == pytest.approx(121.0)
