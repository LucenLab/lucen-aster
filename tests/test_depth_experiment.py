"""E25: the three arms of the depth experiment on configs a test can afford (32 elements).

Fixed before the code (the track's brief): the x-z fit attains its bound within 1.10; an
off-plane scatterer through the synthesiser and the gated front end equals OperatorXZ.K to
1e-6; the focal-plane arm is a finding (the dz at which the residue crosses the gate), so the
tests hold only what must be true of it: at dz = 0 it is the 1-D harness, and a source far off
the plane leaves a residue the gate sees.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from experiments import depth_seed
from experiments.bodies_geometry import BODIES, e25_depth, gate_crossing
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E25_depth.yaml"
CHANNEL_TOL = 1e-6


def small(arm: str, **depth) -> dict:
    cfg = resolve_config(CONFIG)
    cfg["array"]["n_elements"] = 32
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    cfg["depth"].update({"arm": arm, "draws": 3, **depth})
    return cfg


def test_the_config_is_the_experiment_the_brief_fixed():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E25" and "reading" not in cfg and cfg["supports"] == []
    d = cfg["depth"]
    assert d["focal_plane"]["sweep"]["depth.dz_mm"] == [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    assert d["focal_plane"]["sweep"]["noise.rho_agg_db"] == [48.3, 62.8]
    assert cfg["run"]["seeds"] * d["draws"] == 400 and cfg["estimator"]["gate_z_db"] == 14.0
    assert EXPERIMENTS["E25"] is BODIES["E25"] is e25_depth


def test_in_the_focal_plane_the_arm_is_the_1d_harness_at_its_bound():
    rec, raw = depth_seed.run_seed(small("focal_plane", dz_mm=0.0), 1)
    again, _ = depth_seed.run_seed(small("focal_plane", dz_mm=0.0), 1)
    assert rec == again                                                # same seed, same record
    assert rec["located_fraction"] == 1.0 and len(rec["error_um"]) == 3
    assert rec["noise_free"]["loss_db"] == pytest.approx(0.0, abs=1e-6)        # sigma is this source's SNR
    assert abs(rec["noise_free"]["error_um"]) < 1e-3 and rec["noise_free"]["mismatch"] < 1e-6
    assert np.all(np.abs(rec["error_um"]) < 6 * np.asarray(rec["crb_um"]))
    assert max(rec["residue_db"]) < 14.0                               # nothing is left for the gate
    assert raw["error_um"].shape == (3,)


def test_far_off_the_plane_the_focal_plane_template_leaves_a_residue_above_the_gate():
    rec, _ = depth_seed.run_seed(small("focal_plane", dz_mm=2.0), 1)
    assert rec["noise_free"]["loss_db"] < -0.5                         # defocus costs matched-filter output
    assert rec["noise_free"]["mismatch"] > 0.1
    assert rec["noise_free"]["residue_db"] > 14.0 and min(rec["residue_db"]) > 14.0
    # Further out the estimator fails one way or the other. (As first written this test expected a
    # fit and a residue at 5 mm; on the axis the defocused source is not even an isolated peak,
    # and the peel refuses it -- measured, and now what the test allows.)
    far, _ = depth_seed.run_seed(small("focal_plane", dz_mm=5.0), 1)
    assert far["located_fraction"] == 0.0 or min(far["residue_db"]) > 14.0
    assert far["located_fraction"] in (0.0, 1.0) and len(far["stop_reasons"]) == 1
    off_axis, _ = depth_seed.run_seed(small("focal_plane", dz_mm=1.0, x_mm=10.0), 1)
    on_axis, _ = depth_seed.run_seed(small("focal_plane", dz_mm=1.0, x_mm=0.0), 1)
    # off the axis a deeper source reads as one nearer the axis (the same ray meets the focal plane
    # at x z / (z + dz): -0.24 dz at 10 mm; the design pass says 0.21 dz); on the axis it does not move
    assert off_axis["noise_free"]["error_um"] < -50.0 and abs(on_axis["noise_free"]["error_um"]) < 50.0


def test_the_xz_arm_reports_errors_and_bounds_on_both_axes():
    rec, _ = depth_seed.run_seed(small("xz_fit", dz_mm=1.0, x_mm=0.0), 1)
    assert rec["isolated_fraction"] == 1.0 and len(rec["error_x_um"]) == len(rec["error_z_um"]) == 3
    assert rec["mf_snr_db"] == pytest.approx(48.3, abs=1e-6)           # the source's own SNR, where it is
    assert np.all(np.asarray(rec["crb_z_um"]) > 3 * np.asarray(rec["crb_x_um"]))
    assert np.all(np.abs(rec["error_x_um"]) < 6 * np.asarray(rec["crb_x_um"]))
    assert np.all(np.abs(rec["error_z_um"]) < 6 * np.asarray(rec["crb_z_um"]))
    assert -1.0 <= rec["corr_xz"] <= 1.0
    s = depth_seed.summarise([rec, depth_seed.run_seed(small("xz_fit", dz_mm=1.0, x_mm=0.0), 2)[0]])
    assert s["n_draws"] == 6 and set(s["rms_over_crb"]) == {"x", "z"} and s["sigma_z_um"] > s["sigma_x_um"]
    # every fitted draw is in the judged ratio; the fits that reported convergence are beside it
    assert rec["converged"] == [True, True, True] and s["seeds_with_unconverged_fits"] == []
    assert s["rms_over_crb_converged"] == s["rms_over_crb"]
    sheet, _ = depth_seed.run_seed(small("xz_fit", dz_mm=1.0, x_mm=0.0, clutter_null="focal_sheet"), 1)
    assert sheet["n_clutter_modes"] == 21 and rec["n_clutter_modes"] == 0
    with pytest.raises(ValueError, match="arm"):
        depth_seed.run_seed(small("sideways"), 0)


def test_an_off_plane_scatterer_through_the_channel_path_is_the_xz_operator():
    cfg = small("channel")
    out = depth_seed.channel_plumbing(cfg, np.random.default_rng(0))
    assert len(out["rows"]) == len(cfg["depth"]["channel"]["points_mm"]) == 8
    assert out["tolerance"] == CHANNEL_TOL
    assert out["worst_gated_rel"] <= CHANNEL_TOL and out["passed"]
    assert out["worst_ungated_rel"] <= 1e-9                            # E11's mark for the path without a gate
    lo, hi = out["admitted_depth_mm"]
    assert lo < 35.0 and hi > 45.0                                     # the gate holds every depth the arms use
    for r in out["rows"]:
        assert r["focal_plane_rel"] >= 0.0
    far = [r for r in out["rows"] if abs(r["dz_mm"]) >= 3.0]
    assert all(r["focal_plane_rel"] > 0.1 for r in far)                # ... which the focal-plane operator does not describe


TILTED_LOBE = pytest.mark.xfail(strict=True, reason=(
    "fit2d on an x-z grid, 10 mm off the axis: the lobe is tilted along the ray from the aperture (x and z "
    "correlate at 0.92 through the focal-sheet null), so the strongest node can sit two nodes from the truth along "
    "it. For this screen the truth is 0.8 um outside the fit's +-2 node bracket around that node; the coordinate "
    "search stops on the ridge inside the bracket (no bound is hit, so nothing widens) and the Newton polish, which "
    "may not leave the bracket, is refused: 9 of 10 fits end unconverged about 137 CRB from the truth. Measured in "
    "E25's development run (bf54fee8a84f: this seed is the whole of its two failing cells); a 400 um bracket "
    "converges on all nine. Not fixed here: fit2d.py is not this track's to edit, and peel2d accepts a fit without "
    "reading its converged flag."))


@TILTED_LOBE
def test_every_xz_fit_converges_off_the_axis_through_the_focal_sheet_null():
    """Full size (128 elements), the cell and seed where E25 missed its 1.10 mark."""
    cfg = resolve_config(CONFIG)
    cfg["depth"].update({"arm": "xz_fit", "x_mm": 10, "dz_mm": 0, "clutter_null": "focal_sheet"})
    cfg["noise"]["rho_agg_db"] = 62.8
    rec, _ = depth_seed.run_seed(cfg, 2524)
    assert rec["converged_fraction"] == 1.0
    assert np.all(np.abs(rec["error_x_um"]) < 6 * np.asarray(rec["crb_x_um"]))


@pytest.mark.xfail(strict=True, raises=ValueError, reason=(
    "estimator/peel.py on data WITHOUT noise: after an exact fit the residual is round-off (1e-24), which "
    "detect._check_nulled measures against its own norm and refuses as 'not in the nulled space', so the driver "
    "raises where it should stop at the gate. Harmless with noise in the data; found when E25 peeled noise-free "
    "data, which now goes through depth_seed._clean_peel instead. Not fixed here."))
def test_the_peel_driver_stops_at_the_gate_on_noise_free_data():
    from asterism.estimator.peel import PeelConfig, peel
    from asterism.forward.primitives import Centroid
    from asterism.units import Q_
    from helpers import W_UM, make_operator, make_whitener

    op = make_operator(n=64)
    W = make_whitener(op)
    Y = op.K(Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0))
    sigma = 1e-3 * float(np.linalg.norm(Y))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, PeelConfig(gate_z_db=14.0, ell_max=3, split_guard=False,
                                                                 kinds=("centroid",)))
    assert tr.ell == 1 and tr.stop_reason == "gate"


def test_the_gate_crossing_is_read_off_the_residue_curve():
    dz = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    assert gate_crossing(dz, [8.0, 9.0, 10.0, 12.0, 16.0, 22.0], 14.0) == pytest.approx(
        0.2 * (0.5 / 0.2) ** 0.5, rel=1e-9)                            # log-linear in dz between 0.2 and 0.5
    assert gate_crossing(dz, [8.0, 9.0, 10.0, 11.0, 12.0, 13.0], 14.0) is None        # never crosses
    assert gate_crossing(dz, [15.0, 16.0, 17.0, 18.0, 19.0, 20.0], 14.0) == 0.0       # above from the start
    assert gate_crossing([0.0, 0.1], [8.0, 20.0], 14.0) == pytest.approx(0.05)        # from dz = 0: linear in dz


def test_the_body_runs_small_arms_and_judges_nothing(tmp_path):
    cfg = small("focal_plane")
    cfg["depth"]["focal_plane"]["sweep"] = {"depth.dz_mm": [0, 0.5, 5], "noise.rho_agg_db": [48.3]}
    cfg["depth"]["xz_fit"]["sweep"] = {"depth.dz_mm": [1], "depth.clutter_null": ["none"]}
    out = e25_depth(copy.deepcopy(cfg), tmp_path, np.random.default_rng(0))
    assert out["claims"] == {} and out["supports"] == [] and out["refutes"] == []
    assert len(out["focal_plane"]["cells"]) == 3 and len(out["xz_fit"]["cells"]) == 1
    curve = out["focal_plane"]["curves"][0]
    assert curve["dz_mm"] == [0, 0.5, 5] and len(curve["residue_db_mean"]) == 3
    assert curve["gate_crossing_mm"] is None or 0.0 <= curve["gate_crossing_mm"] <= 5.0
    assert out["focal_plane"]["estimate_mm"] == 0.22
    assert out["channel"]["passed"] and isinstance(out["passed"], bool)
    assert out["axial"]["stretch"] == 11.5 and out["axial"]["axial_width_um"] > 5000.0
