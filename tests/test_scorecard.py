"""The scorecard (S0): cases are overrides on one config, the per-seed body is the ladder's,
and two runs compare case by case."""

from pathlib import Path

import numpy as np
import pytest

from experiments.compare import compare, render
from experiments.library import e_scorecard
from experiments.registry import resolve_config
from experiments.scorecard import case_config, kind_table, n_correct
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "S0_scorecard.yaml"


def tiny() -> dict:
    """Two cases, two seeds, 32 elements, two levels: seconds."""
    cfg = resolve_config(CONFIG)
    cfg["array"]["n_elements"] = 32
    cfg["scene"]["n_levels"] = 2
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    cfg["sweep"] = {"scorecard.case": ["centroid_greedy_72", "empty_14"]}
    return cfg


def with_case(cfg: dict, name: str) -> dict:
    return {**cfg, "scorecard": {**cfg["scorecard"], "case": name}}


def test_every_swept_case_is_defined_and_overrides_only_what_it_names():
    cfg = resolve_config(CONFIG)
    names = cfg["sweep"]["scorecard.case"]
    assert len(names) == 15 and set(names) == set(cfg["scorecard"]["cases"])
    for cell, cc in cells_of(cfg):
        assert case_config(cc)["scorecard"]["case"] == cell["scorecard.case"]
    helmet = case_config(with_case(cfg, "helmet_refit_90"))
    assert helmet["array"]["n_elements"] == 256 and helmet["scene"]["n_levels"] == 12
    assert helmet["noise"]["rho_agg_db"] == 90.0 and helmet["estimator"]["variant"] == "refit"
    assert helmet["scene"]["roi_mm"] == cfg["scene"]["roi_mm"]                 # not named, not touched
    assert cfg["array"]["n_elements"] == 128 and cfg["scene"]["n_levels"] == 6       # the base is not modified
    assert case_config(with_case(cfg, "empty_14"))["scene"]["n_levels"] == 0
    with pytest.raises(ValueError, match="not one of"):
        case_config(with_case(cfg, "no_such_case"))


def test_kind_table_counts_by_true_kind_and_false_features_are_peels_off_every_truth():
    rec = {"truth_x_um": [0.0, 5000.0], "truth_kind": ["centroid", "blob"], "peel_x_um": [3.0, 5300.0, 9000.0],
           "position_error_um": [3.0, 300.0, 4000.0], "position_std_um": [1.5, 2.0, 1.0], "w_um": 1000.0, "n_peeled": 3}
    assert n_correct(rec) == 1                                   # only the first peel is within w/10 = 100 um
    t = kind_table([rec])
    assert t["centroid"] == {"n": 1, "located": 1.0, "rms_um": 3.0, "crb_um": 1.5, "rms_over_crb": 2.0}
    assert t["blob"]["located"] == 0.0 and np.isnan(t["blob"]["rms_um"])
    assert n_correct({"position_error_um": [], "w_um": 1000.0}) == 0          # an empty scene


def test_scorecard_runs_its_cases_and_two_runs_compare_case_by_case(tmp_path):
    cfg = tiny()
    a = e_scorecard(cfg, tmp_path / "a", None)
    assert [r["case"] for r in a["rows"]] == ["centroid_greedy_72", "empty_14"]
    assert a["violation_allowed"] and a["supports"] == [] and a["claims"] == {}      # never in the ledger
    centroid, empty = a["rows"]
    assert centroid["n_seeds"] == 2 and centroid["ell_realised_mean"] >= 1.0
    assert centroid["kinds"]["centroid"]["n"] == 4 and centroid["kinds"]["centroid"]["located"] >= 0.5
    assert centroid["seconds_per_seed"] > 0
    assert empty["n_levels"] == 0 and empty["kinds"] == {} and empty["false_features_per_seed"] == 0.0
    e_scorecard(cfg, tmp_path / "b", None)
    rows = compare(tmp_path / "a", tmp_path / "b")
    assert [r["case"] for r in rows] == ["centroid_greedy_72", "empty_14"]
    assert all(r["n_seeds"] == 2 and r["d_ell"] == 0.0 and r["d_false"] == 0.0 and not r["changed"] for r in rows)
    text = render(rows, "a", "b")
    assert "centroid_greedy_72" in text and "depth a -> b" in text


def test_a_scorecard_without_the_case_axis_is_refused(tmp_path):
    cfg = tiny()
    cfg["sweep"] = {"noise.rho_agg_db": [48.3]}
    with pytest.raises(ValueError, match="scorecard.case"):
        e_scorecard(cfg, tmp_path, None)
