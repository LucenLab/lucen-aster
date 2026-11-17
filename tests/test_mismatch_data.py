"""experiments/mismatch_data.py: forward data whose truth differs from the estimator's hardware.

The contract fixed first: with no mismatch and ``estimator.null: model`` the assembly IS
``forward_data.assemble`` (same bytes of Y, same sigma), although the truth goes through a
unit TransferField. Everything else is what each null and each error family must mean.
"""

from pathlib import Path

import numpy as np
import pytest

from asterism.calibration.residual import model_residue
from asterism.estimator.whiten import build_whitener
from asterism.forward.operator import Operator
from asterism.forward.transfer import TransferField
from asterism.geometry.na import k_max
from asterism.units import Q_
from experiments.forward_data import acoustics, assemble, sha256
from experiments.mismatch_data import FAMILIES, NULLS, assemble_mismatch, template_residue
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
SEED = 1003


def _cfg(**mismatch) -> dict:
    cfg = resolve_config(ROOT / "configs" / "patch_2mhz_na030.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["scene"].update({"kinds": ["centroid"], "n_levels": 3})
    cfg["estimator"]["null"] = mismatch.pop("null", "model")
    cfg["mismatch"] = {"family": "none", "size": 0.0, **mismatch}
    return cfg


@pytest.fixture(scope="module")
def reference():
    cfg = _cfg()
    del cfg["mismatch"], cfg["estimator"]["null"]
    return assemble(cfg, SEED)


@pytest.mark.parametrize("family", ["none", "gain", "smooth", "sound_speed", "frequency", "focal_depth",
                                    "position_lateral", "position_axial", "element_width", "attenuation"])
def test_zero_mismatch_with_the_model_null_reproduces_assemble(reference, family):
    fd = assemble_mismatch(_cfg(family=family, size=0.0), SEED)
    assert isinstance(fd.op_true.gains, TransferField)                # the truth does go through a transfer
    assert sha256(fd.Y) == sha256(reference.Y) and fd.sigma == reference.sigma
    assert sha256(fd.Y_signal) == sha256(reference.Y_signal) and sha256(fd.noise) == sha256(reference.noise)
    assert np.array_equal(fd.whitener.basis, reference.whitener.basis)
    assert fd.measured_rho_agg_db == reference.measured_rho_agg_db
    assert fd.null_loss_db == reference.null_loss_db and fd.mf_snr_db == reference.mf_snr_db
    assert fd.clutter_leak_snr_db == reference.clutter_leak_snr_db == float("-inf")


def test_the_leak_projection_of_the_config_is_reproduced_too():
    cfg = _cfg()
    cfg["calibration"]["epsilon_cal"] = 0.0
    cfg["estimator"]["leak_projection"] = 1
    ref_cfg = {k: v for k, v in cfg.items() if k != "mismatch"}
    ref_cfg["estimator"] = {k: v for k, v in cfg["estimator"].items() if k != "null"}
    ref, fd = assemble(ref_cfg, SEED), assemble_mismatch(cfg, SEED)
    assert sha256(fd.Y) == sha256(ref.Y) and fd.whitener.n_clutter_modes == ref.whitener.n_clutter_modes
    assert np.array_equal(fd.whitener.basis, ref.whitener.basis)


def test_same_seed_same_bytes_and_the_error_draw_leaves_scene_screen_and_noise_alone():
    a = assemble_mismatch(_cfg(family="gain", size=1e-2), SEED)
    b = assemble_mismatch(_cfg(family="gain", size=1e-2), SEED)
    zero = assemble_mismatch(_cfg(family="gain", size=0.0), SEED)
    assert sha256(a.Y) == sha256(b.Y) and sha256(a.Y) != sha256(zero.Y)
    assert np.array_equal(a.truth_x_um, zero.truth_x_um)
    assert np.allclose(a.noise / a.sigma, zero.noise / zero.sigma, rtol=1e-12, atol=0)   # the same unit noise
    assert a.sigma == pytest.approx(zero.sigma, rel=5e-2)                   # sigma follows the TRUE level-0 signal
    x0 = float(a.reference.x.to("um").magnitude)
    assert model_residue(a.op_est, zero.op_true, x0) < 1e-13                # the estimator keeps the nominal hardware


@pytest.mark.parametrize("family,size,lo,hi", [("gain", 1e-2, 0.9e-2, 2.0e-2), ("smooth", 1e-2, 0.5e-2, 2.5e-2)])
def test_gain_and_smooth_errors_have_the_size_asked_for(family, size, lo, hi):
    fd = assemble_mismatch(_cfg(family=family, size=size), SEED)
    x = np.linspace(-20000.0, 20000.0, 9)
    res = np.sqrt(np.mean([model_residue(fd.op_est, fd.op_true, v) ** 2 for v in x]))
    assert lo < res < hi                                                    # sqrt(2) x size: two sides
    t_tx, _ = fd.transfer.table
    spread = np.max(np.abs(t_tx - t_tx[:, :1]))
    assert (spread < 1e-14) if family == "gain" else (spread > 0.5 * size)   # constant in x, or not


def test_sound_speed_family_is_the_operator_at_the_other_wavelength():
    cfg = _cfg(family="sound_speed", size=5e-3)
    fd = assemble_mismatch(cfg, SEED)
    lam, z, _ = acoustics(cfg)
    g_tx, g_rx = fd.op_est.gains.base_tx, fd.op_est.gains.base_rx
    truth = Operator(fd.op_est.aperture_tx, fd.op_est.aperture_rx, lam * 1.005, z, fd.op_est.roi).with_gains(g_tx, g_rx)
    for p in fd.scene.primitives:
        K = truth.K(p)
        assert np.linalg.norm(fd.op_true.K(p) - K) / np.linalg.norm(K) < 1e-6
    assert model_residue(fd.op_est, fd.op_true, 0.0) > 0.5                  # mostly a common phase ...
    res = template_residue(fd, fd.reference)
    assert 1e-3 < res["eps_r"] < 0.2 and abs(res["shift_um"]) < 300.0       # ... which the amplitude absorbs


def test_each_null_is_what_it_says():
    kw = dict(family="gain", size=3e-3)
    model = assemble_mismatch(_cfg(null="model", **kw), SEED)
    leak = assemble_mismatch(_cfg(null="model+leak", **kw), SEED)
    truth = assemble_mismatch(_cfg(null="truth", **kw), SEED)
    assert sha256(model.Y) == sha256(leak.Y) == sha256(truth.Y)              # the data do not know the null
    lam, _, na = acoustics(_cfg())
    kc = Q_(0.18, "cycle_per_mm")
    assert np.array_equal(model.whitener.basis, build_whitener(model.op_est, kc, k_max(lam, na)).basis)
    assert np.array_equal(truth.whitener.basis, build_whitener(truth.op_true, kc, k_max(lam, na)).basis)
    assert leak.whitener.n_clutter_modes > model.whitener.n_clutter_modes == truth.whitener.n_clutter_modes
    clutter = truth.Y - truth.Y_signal - truth.noise
    through = {n: np.linalg.norm(fd.whitener.apply(clutter)) / np.linalg.norm(clutter)
               for n, fd in (("model", model), ("model+leak", leak), ("truth", truth))}
    assert through["truth"] < 1e-10 and through["model"] > 1e-4 and through["model+leak"] < 0.1 * through["model"]
    assert truth.clutter_leak_snr_db == float("-inf") and model.clutter_leak_snr_db > leak.clutter_leak_snr_db


def test_the_learned_null_is_left_to_the_tissue_track():
    with pytest.raises(NotImplementedError, match="tissue"):
        assemble_mismatch(_cfg(null="learned"), SEED)
    with pytest.raises(ValueError):
        assemble_mismatch(_cfg(null="adaptive"), SEED)
    with pytest.raises(ValueError):
        assemble_mismatch(_cfg(family="temperature"), SEED)
    unquoted = _cfg()
    unquoted["estimator"][None] = unquoted["estimator"].pop("null")       # what YAML makes of a bare `null: truth`
    with pytest.raises(ValueError, match="quote"):
        assemble_mismatch(unquoted, SEED)
    assert NULLS == ("model", "model+leak", "truth", "learned") and "gain" in FAMILIES


def test_one_screen_fitted_on_axis_absorbs_what_is_constant_and_keeps_what_varies():
    flat = assemble_mismatch(_cfg(family="gain", size=3e-2, calibrate="pilot"), SEED)
    assert model_residue(flat.op_est, flat.op_true, 0.0) < 1e-12
    assert model_residue(flat.op_est, flat.op_true, 15000.0) < 1e-12        # a constant error is a screen
    bare = assemble_mismatch(_cfg(family="position_axial", size=20.0), SEED)
    cal = assemble_mismatch(_cfg(family="position_axial", size=20.0, calibrate="pilot"), SEED)
    assert sha256(bare.Y_signal) == sha256(cal.Y_signal)                    # the truth is the same hardware
    assert model_residue(cal.op_est, cal.op_true, 0.0) < 1e-12
    off = model_residue(cal.op_est, cal.op_true, 15000.0)
    assert 1e-4 < off < 0.3 * model_residue(bare.op_est, bare.op_true, 15000.0)


def test_the_shift_with_the_clutter_in_is_the_template_shift_under_truth_and_more_under_the_model_null():
    """A data-given null removes the clutter whatever the estimator's operator; the modelled null
    lets 3e-4 of a clutter 2,500 times the source through, and that leak moves the fit (some 3 %
    of the source's peak at 48.3 dB: micrometres, against 0.006 um from the template alone)."""
    kw = dict(family="gain", size=3e-4)
    for null, check in (("truth", lambda d: d < 1e-6), ("model", lambda d: d > 0.1)):
        fd = assemble_mismatch(_cfg(null=null, **kw), SEED)
        clutter = fd.Y - fd.Y_signal - fd.noise
        plain = template_residue(fd, fd.reference)["shift_um"]
        assert abs(plain) < 0.05
        assert check(abs(template_residue(fd, fd.reference, extra=clutter)["shift_um"] - plain))


def test_template_residue_is_zero_without_mismatch_and_first_order_in_it():
    zero = assemble_mismatch(_cfg(null="truth"), SEED)
    r0 = template_residue(zero, zero.reference)
    assert r0["eps_r"] < 1e-9 and abs(r0["shift_um"]) < 1e-6
    a = template_residue(assemble_mismatch(_cfg(family="smooth", size=1e-3, null="truth"), SEED), zero.reference)
    b = template_residue(assemble_mismatch(_cfg(family="smooth", size=2e-3, null="truth"), SEED), zero.reference)
    assert b["eps_r"] == pytest.approx(2 * a["eps_r"], rel=0.05)
    assert b["shift_um"] == pytest.approx(2 * a["shift_um"], rel=0.05, abs=1e-3)
    assert np.isfinite(a["residue_peak_db"]) and b["residue_peak_db"] == pytest.approx(a["residue_peak_db"] + 6.02, abs=0.5)
