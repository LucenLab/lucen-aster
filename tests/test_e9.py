"""E9: one primitive alone. The CRB cost arithmetic, and the three modes of the body on configs
small enough to run in seconds (32 elements)."""

from pathlib import Path

import numpy as np
import pytest

from experiments.e9_isolated import PARITY_SETS, crb_costs
from experiments.library import EPS_P1, PARITY_TOL_DB, e9_isolated
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


def small(name: str, seeds: int) -> dict:
    cfg = resolve_config(EXP / f"{name}.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["run"].update({"seeds": seeds, "seed_base": 0, "save_raw_matrices": False})
    return cfg


def test_crb_cost_is_zero_for_an_orthogonal_nuisance_and_one_over_sin_squared_otherwise():
    d_x = np.array([1.0, 0.0, 0.0], dtype=complex)
    theta = np.deg2rad(30.0)
    cols = {"A_re": np.array([0.0, 1.0, 0.0], dtype=complex),                       # orthogonal to the position
            "A_im": np.array([0.0, 0.0, 1.0], dtype=complex),
            "width": np.array([np.cos(theta), 0.0, np.sin(theta)], dtype=complex)}  # 30 degrees off it
    cost = crb_costs(d_x, cols)
    assert set(cost) == set(PARITY_SETS)
    assert cost["known"] == 0.0 and cost["contrast"] == pytest.approx(0.0, abs=1e-12)
    assert cost["contrast_and_width"] == pytest.approx(-20 * np.log10(np.sin(theta)))        # 6.02 dB
    # with A_im in the model the width's component along it is explained away: the nuisance is
    # then exactly the position direction and the position is unidentifiable
    assert cost["complex_contrast_and_width"] > 100.0
    # a purely imaginary inner product is no coupling for real parameters
    assert crb_costs(d_x, {"A_re": 1j * d_x, "A_im": cols["A_im"], "width": cols["A_re"]})["contrast"] == pytest.approx(0.0, abs=1e-12)


def test_precision_mode_measures_one_centroid_and_judges_the_quoted_figure(tmp_path):
    cfg = small("E9_centroid", 16)
    cfg["sweep"] = {"e9.x_mm": [0.0], "scene.kinds": [["centroid"]]}
    out = e9_isolated(cfg, tmp_path, None)
    (cell,) = out["cells"]
    assert cell["located_fraction"] == 1.0 and cell["kind"] == "centroid"
    assert 0.5 < cell["rms_over_crb"] < 1.6                                # at its bound, 16 seeds
    lo, hi = cell["rms_error_ci95"]
    assert lo <= cell["rms_error_um"] <= hi
    claim = out["claims"]["C4-centroid-precision"]
    assert claim["quoted"] == 1.57 and claim["measured"] == cell["rms_error_um"]
    assert (out["supports"] == ["C4-centroid-precision"]) == (lo <= 1.57 <= hi)
    assert out["mode"] == "precision" and out["passed"]


def test_parity_holds_on_axis_of_a_filled_aperture_without_a_null_and_the_claim_is_judged_after_it(tmp_path):
    cfg = small("E9_parity", 2)
    cfg["e9"]["x_mm_list"] = [-20, 0, 20]
    out = e9_isolated(cfg, tmp_path, None)
    assert len(out["cells"]) == 6
    filled = next(c for c in out["cells"] if c["axes"]["array.kind"] == "filled" and c["axes"]["skull.gain_lognormal_sigma"] == 0.0)
    on_axis = next(r for r in filled["rows"] if r["kind"] == "boundary" and r["x_um"] == 0.0)
    # the appendix's argument, where it applies: symmetric aperture, no screen, no null, on axis
    assert on_axis["cost_db_no_null"]["contrast_and_width"] < 1e-3
    claim = out["claims"]["C3-parity-zero-cost"]
    assert claim["quoted"] == 0.0 and claim["agrees"] == (claim["measured"] <= PARITY_TOL_DB)
    assert claim["ci95"][0] <= claim["measured"] == claim["ci95"][1]
    assert set(out["supports"]) | set(out["refutes"]) == {"C3-parity-zero-cost"}


def test_eps_floor_mode_judges_the_arm_with_clutter_and_the_leak_projection(tmp_path):
    cfg = small("E9_eps_floor", 4)
    cfg["sweep"] = {"calibration.epsilon_cal": [0.0, EPS_P1], "clutter.amplitude_nm": [8.0], "estimator.leak_projection": [0, 2]}
    out = e9_isolated(cfg, tmp_path, None)
    assert len(out["cells"]) == 4
    clean = next(c for c in out["cells"] if c["axes"]["calibration.epsilon_cal"] == 0.0 and c["axes"]["estimator.leak_projection"] == 0)
    assert clean["located_fraction"] == 1.0 and clean["rms_error_um"] < 0.5          # 84 dB, perfect calibration
    claim = out["claims"]["C3-eps-cal-p1"]
    ref = next(c for c in out["cells"] if c["axes"]["calibration.epsilon_cal"] == EPS_P1 and c["axes"]["estimator.leak_projection"] == 2)
    assert claim["measured"] == ref["rms_error_um"] or (np.isnan(claim["measured"]) and np.isnan(ref["rms_error_um"]))
    assert claim["agrees"] == bool(ref["located_fraction"] >= 0.95 and ref["rms_error_ci95"][1] <= 5.0)
    assert "Without the projection" in claim["note"]


def test_width_mode_bounds_the_size_and_the_bound_falls_as_one_over_the_snr(tmp_path):
    """I expected a 100 um blob at 48 dB to be indistinguishable from a point (bound above a
    third of the width). It is not: the bound is 7 um, 7 % of the width. The curvature a width
    adds to the response is small but an SNR of 260 resolves it. The test keeps what is
    derivable: smaller is relatively less knowable, and the bound is proportional to 1 / rho."""
    cfg = small("E9_width", 2)
    cfg["e9"].update({"blob_widths_um": [100, 1200], "edge_sigmas_um": [50], "x_mm_list": [0], "rho_db_list": [48.3, 72.0]})
    out = e9_isolated(cfg, tmp_path, None)
    (cell,) = out["cells"]
    assert out["claims"] == {} and out["mode"] == "width" and len(cell["rows"]) == 6
    row = {(r["kind"], r["width_um"], r["rho_db"]): r for r in cell["rows"]}
    small_blob, big_blob = row[("blob", 100.0, 48.3)], row[("blob", 1200.0, 48.3)]
    assert small_blob["relative_width_bound"] > big_blob["relative_width_bound"]          # the smaller, the less knowable
    assert 0.01 < small_blob["relative_width_bound"] < 1 / 3                              # 100 um at 48 dB IS a size
    # the bound falls as 1 / rho: 23.7 dB more SNR is a factor of 15.3
    ratio = row[("blob", 1200.0, 48.3)]["width_bound_um"] / row[("blob", 1200.0, 72.0)]["width_bound_um"]
    assert ratio == pytest.approx(10 ** (23.7 / 20), rel=1e-6)
    assert all(r["position_bound_um"] > 0 and np.isfinite(r["width_bound_um"]) for r in cell["rows"])
