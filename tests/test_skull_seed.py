"""E22 (experiments/skull_seed.py): the estimator on data generated through a wave-simulated
skull, given a calibration model of E20 as its operator; and the experiment on a small grid
(0.5 MHz on a 400 um lattice, sixteen elements: enough to peel one or two sources)."""

import copy
from pathlib import Path

import numpy as np
import pytest

from asterism.forward.transfer import TransferField
from experiments import skull_seed as ss
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E22_fullwave_estimator.yaml"


def tiny(**fullwave) -> dict:
    cfg = resolve_config(CONFIG)
    cfg["acoustics"]["frequency_mhz"] = 0.5
    cfg["array"]["n_elements"] = 16
    cfg["fullwave"].update({"dx_um": 400, "roi_point_um": 400, "pml_mm": 8.0,
                            "margin_mm": {"lateral": 5.0, "behind_array": 2.4, "beyond_focus": 2.4}})
    cfg["fullwave"]["skull"]["roughness_rms_um"] = 200.0
    cfg["fullwave"].update(fullwave)
    cfg["operator"]["quadrature_um"] = 400
    cfg["scene"].update({"roi_mm": 28, "n_levels": 1})
    cfg["noise"]["rho_agg_db"] = 60.0
    cfg["models"].update({"spline_knot_mm": [10], "screens": [1], "screens_on_plate": [], "screen_knot_um": 1000.0,
                          "screen_depth_mm": {"min": 2.0, "max": 16.0, "step": 2.0}, "search_iterations": 4,
                          "fit_iterations": 20, "refine_rounds": 1})
    cfg["sweep"] = {"fullwave.case": [["layered", 4.0]], "fullwave.model": ["M1", "M5"], "estimator.null": ["model", "truth"],
                    "noise.rho_agg_db": [60.0]}
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    return cfg


def one(cfg: dict, **fullwave) -> dict:
    cc = copy.deepcopy({k: v for k, v in cfg.items() if k != "sweep"})
    cc["fullwave"].update(fullwave)
    return cc


def test_the_config_runs_skull_by_model_by_null_by_snr_under_the_tissue_reading():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E22" and EXPERIMENTS["E22"].__module__ == "experiments.bodies_skull"
    assert cfg["reading"] == "tissue" and cfg["supports"] == [] and cfg["run"]["seeds"] == 16
    assert cfg["scene"]["kinds"] == ["centroid"] and cfg["estimator"]["variant"] == "refit"
    cells = [c for c, _ in cells_of(cfg)]
    assert {c["estimator.null"] for c in cells} == {"model", "truth"}
    assert {c["noise.rho_agg_db"] for c in cells} == {48.3, 60.0, 72.0}
    models = {c["fullwave.model"] for c in cells}
    assert {"M0", "M1", "M2", "M5"} <= models and any(m.startswith("M3_") for m in models) and any(m.startswith("M4_") for m in models)
    assert [list(c) for c in cfg["sweep"]["fullwave.case"]] == [["slab", 4.0], ["smooth", 4.0], ["layered", 4.0]]
    assert cfg["estimator"]["ell_max"] == 8 and cfg["scene"]["n_levels"] == 4
    assert ss.LONE_RMS_OVER_CRB == 1.10 and ss.DEPTH_MARGIN == 0.5 and ss.FALSE_MARGIN == 0.2


def test_the_true_operator_is_the_harness_steering_times_the_table():
    cfg = one(tiny(), case=["layered", 4.0], model="M5")
    fd = ss.assemble_skull(cfg, 0)
    assert isinstance(fd.op_true.gains, TransferField) and np.allclose(fd.op_true.grid, fd.table_x_um)
    assert np.array_equal(fd.op_true.gains.table[0], fd.table)
    j = 30
    a, b = fd.op_true.point_vectors(float(fd.table_x_um[j]))
    raw, _ = fd.op_true.point_vectors(float(fd.table_x_um[j]), raw=True)
    assert np.allclose(a, fd.table[:, j] * raw, rtol=1e-12) and np.allclose(a, b)        # one aperture, reciprocal
    assert fd.op_est is fd.op_true and fd.whitener.basis.shape[1] >= 5
    with pytest.raises(ValueError, match="quadrature"):
        bad = copy.deepcopy(cfg)
        bad["operator"]["quadrature_um"] = 200
        ss.assemble_skull(bad, 0)


def test_one_seed_is_the_same_data_for_every_model_and_null():
    cfg = tiny()
    ref = ss.assemble_skull(one(cfg, case=["layered", 4.0], model="M5"), 1)
    for model, null in (("M1", "truth"), ("M1", "model"), ("M5", "model")):
        cc = one(cfg, case=["layered", 4.0], model=model)
        cc["estimator"]["null"] = null
        fd = ss.assemble_skull(cc, 1)
        assert np.array_equal(fd.Y, ref.Y) and fd.sigma == ref.sigma
        assert (fd.op_est is fd.op_true) == (model == "M5")
    m1 = one(cfg, case=["layered", 4.0], model="M1")
    m1["estimator"]["null"] = "model"
    wrong = ss.assemble_skull(m1, 1)
    assert not np.allclose(wrong.whitener.basis, ref.whitener.basis)           # a null built from the wrong model
    assert wrong.clutter_leak_snr_db > 20.0 and ref.clutter_leak_snr_db == float("-inf")
    other = ss.assemble_skull(one(cfg, case=["layered", 4.0], model="M5"), 2)
    assert not np.array_equal(other.Y, ref.Y)
    with pytest.raises(ValueError, match="estimator.null"):
        m1["estimator"]["null"] = "learned"
        ss.assemble_skull(m1, 1)


def test_with_the_table_itself_a_lone_source_is_found_where_it_is():
    cfg = one(tiny(), case=["layered", 4.0], model="M5")
    rec, raw = ss.run_seed(cfg, 0)
    assert rec["n_levels"] == 1 and rec["ell_realised"] == 1 and rec["n_false_features"] == 0 and rec["n_false_registered"] == 0
    assert rec["model"] == "M5" and rec["null"] == "truth" and rec["kind"] == "layered" and rec["thickness_mm"] == 4.0
    assert abs(rec["level0_error_over_crb"]) < 4.0 and rec["model_error_level0"] == 0.0
    assert rec["template"]["eps_r"] < 1e-6 and abs(rec["template"]["shift_um"]) < 1e-2
    again, _ = ss.run_seed(copy.deepcopy(cfg), 0)
    assert again == rec


def test_one_screen_for_a_rough_skull_is_a_worse_template_than_the_table():
    cfg = tiny()
    m5, _ = ss.run_seed(one(cfg, case=["layered", 4.0], model="M5"), 0)
    m1, _ = ss.run_seed(one(cfg, case=["layered", 4.0], model="M1"), 0)
    assert m1["model_error_level0"] > 1e-2 > m5["model_error_level0"]
    assert m1["template"]["eps_r"] > 10.0 * m5["template"]["eps_r"]
    assert m1["sha256_Y"] == m5["sha256_Y"]


def test_registered_scoring_forgives_a_common_shift_and_nothing_else():
    w = 1000.0
    truth = np.array([-8000.0, 0.0, 9000.0])
    assert ss.false_registered(truth + 250.0, truth, w, 2000.0) == 0            # every feature moved alike
    assert ss.false_registered(np.array([-7750.0, 250.0, 9250.0, 4000.0]), truth, w, 2000.0) == 1
    assert ss.false_registered(truth * 1.05, truth, w, 2000.0) >= 1             # a stretch is not a shift
    assert ss.false_registered(np.array([]), truth, w, 2000.0) == 0


def test_the_experiment_judges_the_two_statements_fixed_in_advance(tmp_path):
    m = EXPERIMENTS["E22"](tiny(), tmp_path, None)
    assert m["claims"] == {} and m["supports"] == [] and m["refutes"] == []
    assert len(m["cells"]) == 4 and len(m["lone"]) == 2                          # the lone source: M5 only, both nulls
    cell = {(c["model"], c["null"]): c for c in m["cells"]}
    assert cell[("M5", "model")]["ell_realised_mean"] == cell[("M5", "truth")]["ell_realised_mean"]
    for c in m["cells"]:
        assert {"false_features_per_seed", "false_registered_per_seed", "level0_rms_error_over_crb",
                "residue_peak_db", "template_eps_r", "model_error_level0"} <= set(c)
    marks = m["marks"]
    assert marks["m5_lone"]["bound"] == 1.10 and marks["m5_lone"]["n"] == 4
    assert marks["m5_lone"]["passed"] == (marks["m5_lone"]["rms_error_over_crb"] <= 1.10 and marks["m5_lone"]["false_features"] == 0)
    below = marks["below_m5_modelled_null"]
    assert below["n_cells"] == 1 and below["n_failed"] + len(below["not_failed"]) == 1
    assert m["passed"] == marks["m5_lone"]["passed"]
    assert m["not_done"] and "range gate" in m["not_done"][0]
    assert (tmp_path / "ladder" / "cells").is_dir() and (tmp_path / "lone" / "cells").is_dir() and (tmp_path / "models" / "cells").is_dir()
    assert not (tmp_path / "tables").exists()
