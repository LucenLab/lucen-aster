"""E23 (experiments/fieldcal_seed.py): the chain of E10 with five pilots fitted instead of
joined, on E10's flat screen and behind a wave-simulated skull; on grids small enough for a test."""

import copy
from pathlib import Path

import numpy as np
import pytest

from experiments import e10_seed
from experiments import fieldcal_seed as fc
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E23_field_calibration.yaml"


def small() -> dict:
    """32 elements, three levels at 60 dB on the flat screen (the size of E10's own test); the
    skull on the 0.5 MHz, 400 um grid of the tabulate tests with one level."""
    cfg = resolve_config(CONFIG)
    cfg["array"]["n_elements"] = 32
    cfg["noise"]["rho_agg_db"] = 60.0
    cal = cfg["calibration"]
    cal["cases"]["flat"]["scene"]["n_levels"] = 3
    cal["field"].update({"screen_knot_um": 1000.0, "screen_depth_mm": [4, 8, 12]})
    cal["cases"]["skull"].update({"acoustics": {"frequency_mhz": 0.5}, "scene": {"n_levels": 1},
                                  "operator": {"quadrature_um": 400}})
    cfg["fullwave"].update({"dx_um": 400, "roi_point_um": 400, "pml_mm": 8.0,
                            "margin_mm": {"lateral": 5.0, "behind_array": 2.4, "beyond_focus": 2.4}})
    cfg["fullwave"]["skull"]["roughness_rms_um"] = 200.0
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    return cfg


def cell(cfg: dict, screen: str, route: str, null: str) -> dict:
    cc = copy.deepcopy({k: v for k, v in cfg.items() if k != "sweep"})
    cc["calibration"].update({"screen": screen, "route": route})
    cc["estimator"]["null"] = null
    return cc


def test_the_config_runs_two_screens_five_routes_and_two_nulls_under_the_tissue_reading():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E23" and EXPERIMENTS["E23"].__module__ == "experiments.bodies_skull"
    assert cfg["reading"] == "tissue" and cfg["supports"] == [] and cfg["run"]["seeds"] == 16
    cells = [c for c, _ in cells_of(cfg)]
    assert len(cells) == 20
    assert {c["calibration.screen"] for c in cells} == set(fc.SCREENS) and {c["calibration.route"] for c in cells} == set(fc.ROUTES)
    assert {c["estimator.null"] for c in cells} == {"model", "truth"}
    flat = fc.case_config(cell(cfg, "flat", "spline", "truth"))
    e10 = resolve_config(ROOT / "configs" / "experiments" / "E10_calibrated_ladder.yaml")
    for block in ("scene", "operator", "noise", "skull", "clutter", "isoplanatic", "acoustics", "array"):
        assert flat[block] == e10[block], block                    # the flat screen is run at E10's operating point
    assert flat["estimator"]["ell_max"] == e10["estimator"]["ell_max"] == 12
    skull = fc.case_config(cell(cfg, "skull", "spline", "truth"))
    assert skull["scene"]["roi_mm"] == 28 and skull["scene"]["n_levels"] == 4 and skull["fullwave"]["skull"]["kind"] == "layered"
    assert skull["calibration"]["field"]["on_plate"] and not flat["calibration"]["field"]["on_plate"]


@pytest.mark.parametrize("recipe", ["none", "selfcal"])
def test_on_the_flat_screen_the_interpolated_route_is_e10s_five_pilot_cell(recipe):
    cfg = small()
    mine = cell(cfg, "flat", "interp", "model")
    mine["calibration"]["recipe"] = recipe
    rec, _ = fc.run_seed(mine, 0)
    theirs = resolve_config(ROOT / "configs" / "experiments" / "E10_calibrated_ladder.yaml")
    theirs = {k: v for k, v in theirs.items() if k != "sweep"}
    theirs["array"]["n_elements"] = 32
    theirs["scene"]["n_levels"] = 3
    theirs["noise"].update({"rho_agg_db": 60.0, "integration_s": 600})
    theirs["calibration"].update({"arm": "pilot", "recipe": recipe, "n_pilot_patches": 5})
    ref, _ = e10_seed.run_seed(theirs, 0)
    assert rec["sha256_Y"] == ref["sha256_Y"]
    assert rec["peel_x_um"] == ref["peel_x_um"] and rec["ell_realised"] == ref["ell_realised"]
    assert rec["n_false_features"] == ref["n_false_features"] and rec["stop_reason"] == ref["stop_reason"]
    assert rec["eps_cal_used_worst"] == ref["eps_cal_used_worst"] and rec["n_pilot_visits"] == ref["n_pilot_visits"]


def test_every_route_reads_the_same_blocks_and_the_fit_beats_the_interpolation_on_a_flat_screen():
    cfg = small()
    recs = {r: [fc.run_seed(cell(cfg, "flat", r, "truth"), s)[0] for s in (0, 1, 2)] for r in fc.ROUTES}
    for s in range(3):
        assert len({recs[r][s]["sha256_Y"] for r in fc.ROUTES}) == 1
    mean = {r: float(np.mean([x["eps_cal_given_worst"] for x in recs[r]])) for r in fc.ROUTES}
    assert mean["oracle"] == 0.0 and 1e-4 < mean["pilot"] < 0.2
    assert mean["spline"] < mean["interp"] and mean["screen"] < mean["interp"]      # a fit does not pass the noise through
    assert mean["spline"] < mean["pilot"] and mean["screen"] < mean["pilot"]        # and five pilots are worth more than one
    assert all(x["recipe"] == "none" and x["null"] == "truth" for x in recs["spline"])
    assert all(np.isfinite(x["field_eps"]) for x in recs["spline"]) and all(x["screen_depth_um"] in (4000.0, 8000.0, 12000.0) for x in recs["screen"])
    with pytest.raises(ValueError, match="calibration.route"):
        fc.run_seed(cell(cfg, "flat", "guess", "truth"), 0)


def test_behind_a_skull_the_routes_run_on_the_table_and_the_fits_start_from_the_plate():
    cfg = small()
    recs = {r: fc.run_seed(cell(cfg, "skull", r, "truth"), 0)[0] for r in fc.ROUTES}
    assert len({v["sha256_Y"] for v in recs.values()}) == 1
    assert recs["oracle"]["eps_cal_given_worst"] == 0.0 and recs["oracle"]["ell_realised"] == 1
    assert recs["pilot"]["eps_cal_given_worst"] > 1e-3               # one screen is not this skull's field
    assert recs["screen"]["screen_depth_um"] in (4000.0, 8000.0, 12000.0) and recs["screen"]["field_unknowns"] > 0
    assert all(v["n_levels"] == 1 and v["screen"] == "skull" for v in recs.values())
    model, _ = fc.run_seed(cell(cfg, "skull", "spline", "model"), 0)
    assert model["recipe"] == "selfcal" and model["sha256_Y"] == recs["spline"]["sha256_Y"]


def test_the_experiment_judges_each_basis_on_both_screens(tmp_path):
    cfg = small()
    cfg["sweep"] = {"calibration.screen": ["flat", "skull"], "calibration.route": ["oracle", "spline", "screen"],
                    "estimator.null": ["truth"]}
    m = EXPERIMENTS["E23"](cfg, tmp_path, None)
    assert m["claims"] == {} and m["supports"] == [] and len(m["cells"]) == 6
    assert set(m["marks"]) == {"spline", "screen"}
    for route, mark in m["marks"].items():
        assert set(mark["screens"]) == {"flat", "skull"}
        assert mark["passed"] == all(v["holds"] for v in mark["screens"].values())
    assert m["passed"] == any(mark["passed"] for mark in m["marks"].values())
    assert m["margins"] == {"depth_levels": 0.5, "false_features_per_seed": 0.2}
    oracle = [c for c in m["cells"] if c["route"] == "oracle"]
    assert all(c["holds"] for c in oracle) and "resting echo" in m["fallback"]
    assert not (tmp_path / "tables").exists()
