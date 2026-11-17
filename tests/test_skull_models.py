"""E20 (experiments/skull_models.py): calibration models of rising order fitted to a transfer
table, the two-way error each leaves, and the experiment end to end on a small grid.

Each model is tested on a table it holds exactly (its error is then round-off, or the stated
convergence of the alternating fit) and on one it cannot hold.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from asterism.calibration.fieldfit import SplineBasis, ThinScreenBasis
from asterism.fullwave.screen import fit_screen
from experiments import skull_models as sm
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config
from experiments.sweep import cells_of

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "E20_skull_model_order.yaml"

M, N, DEPTH = 20, 140, 40000.0
EL = np.sort(np.random.default_rng(0).uniform(-12600.0, 12600.0, M))
X = -13900.0 + 200.0 * np.arange(N)
SPEC = {"spline_knot_mm": [10, 5, 2], "screens": [1, 2], "screen_knot_um": 500.0,
        "screen_depth_mm": {"min": 1.0, "max": 20.0, "step": 1.0}, "search_iterations": 6, "fit_iterations": 60, "refine_rounds": 2}


def steering() -> np.ndarray:
    d = np.sqrt((X[None, :] - EL[:, None]) ** 2 + DEPTH**2)
    return np.exp(-2j * np.pi * d / 770.0) * DEPTH / d**2


def screen_table(depth_um: float, seed: int) -> np.ndarray:
    """A table that IS one thin screen at ``depth_um``, inside the model's own basis."""
    b = ThinScreenBasis.over(EL, DEPTH, depth_um, (X[0], X[-1]), SPEC["screen_knot_um"])
    rng = np.random.default_rng(seed)
    coef = (1.0 + 0.2 * rng.normal(size=b.n_functions)) * np.exp(0.5j * rng.normal(size=b.n_functions))
    return b.evaluate(coef, X)


def fit(T, T_plate=None, spec=SPEC) -> dict:
    return sm.fit_models(T, np.ones_like(T) if T_plate is None else T_plate, steering(), EL, X, DEPTH, spec)


def mean_error(T, model) -> float:
    return float(np.mean(sm.two_way_errors(T, model.table, steering(), X)[0]))


def test_the_models_come_in_the_order_of_the_brief_with_their_unknowns_counted():
    T = screen_table(7000.0, 0)
    models = fit(T)
    assert list(models) == ["M0", "M1", "M2", "M3_10mm", "M3_5mm", "M3_2mm", "M4_1", "M4_2", "M5"] == sm.model_names(SPEC)
    n = {k: v.n_unknowns for k, v in models.items()}
    assert (n["M0"], n["M1"], n["M2"], n["M5"]) == (0, M, M, M * N)
    assert (n["M3_10mm"], n["M3_5mm"], n["M3_2mm"]) == (M * 6, M * 9, M * 17)          # 28 mm in 3, 6, 14 intervals, + 3
    one = ThinScreenBasis.over(EL, DEPTH, 7000.0, (X[0], X[-1]), 500.0).n_functions
    assert abs(n["M4_1"] - (one + 1)) <= 2 and abs(n["M4_2"] - 2 * (one + 1)) <= 4       # coefficients and a depth, per screen
    assert np.array_equal(models["M0"].table, np.ones((M, N))) and np.array_equal(models["M5"].table, T)
    assert all(v.table.shape == (M, N) for v in models.values())
    some = sm.fit_models(T, np.ones_like(T), steering(), EL, X, DEPTH, SPEC, only=["M1", "M5"])
    assert list(some) == ["M1", "M5"] and np.array_equal(some["M1"].table, models["M1"].table)


def test_one_screen_is_the_least_squares_screen_of_e13():
    rng = np.random.default_rng(1)
    T = (1.0 + 0.3 * rng.normal(size=(M, N))) * np.exp(1j * rng.normal(size=(M, N)))
    m1 = fit(T)["M1"]
    A = steering()
    ref = fit_screen(T * A, A, np.zeros(N, dtype=int))
    assert np.allclose(m1.table, np.tile(ref.gains[0][:, None], (1, N)), rtol=1e-12)
    plain, registered = sm.two_way_errors(T, m1.table, A, X)
    assert np.allclose(plain, ref.eps_point, rtol=1e-10)
    assert np.all(registered <= plain * (1 + 1e-9))                 # a fit of position and amplitude only absorbs


def test_a_screen_on_the_plate_holds_a_plate_and_a_plain_screen_does_not():
    rng = np.random.default_rng(2)
    plate = np.exp(1j * 3e-8 * (X[None, :] - EL[:, None]) ** 2)                          # the plate looks deeper: a quadratic phase
    g = np.exp(1j * rng.uniform(0, 2 * np.pi, M)) * rng.lognormal(0.0, 0.3, M)
    models = fit(g[:, None] * plate, plate)
    assert mean_error(g[:, None] * plate, models["M2"]) < 1e-12
    assert mean_error(g[:, None] * plate, models["M1"]) > 0.3
    assert np.allclose(models["M2"].table, g[:, None] * plate, rtol=1e-12)


def test_a_spline_per_element_holds_a_table_that_is_one():
    rng = np.random.default_rng(3)
    D = SplineBasis(X[0], X[-1], 5000.0).design(X)
    coef = rng.normal(size=(M, D.shape[1])) + 1j * rng.normal(size=(M, D.shape[1]))
    T = coef @ D.T
    models = fit(T)
    assert mean_error(T, models["M3_5mm"]) < 1e-10
    assert mean_error(T, models["M3_10mm"]) > 1e-2                  # half the knots: not the same space
    assert mean_error(T, models["M1"]) > mean_error(T, models["M3_10mm"])


def test_a_thin_screen_is_held_at_its_depth_and_found_by_the_search():
    """At the true depth the fit is exact. The search stops within 10 um of it (xatol), where the
    knots sit a little differently and a ray crosses the screen up to 6.5 um away: for this
    screen (0.2 in modulus and 0.5 rad per 500 um knot) that is a few 1e-3 at most. The first
    version of this test asked the searched fit for 1e-6 and was wrong: it measured 4.3e-5 at a
    depth 0.18 um off."""
    T = screen_table(7300.0, 4)
    w = np.abs(steering()) ** 2
    exact = ThinScreenBasis.over(EL, DEPTH, 7300.0, (X[0], X[-1]), SPEC["screen_knot_um"])
    cost, parts, _ = sm._screens(T, w, [exact], X, 10)
    assert np.max(np.abs(parts[0] - T)) < 1e-9 and cost < 1e-18 * np.sum(w * np.abs(T) ** 2)
    m = fit(T)["M4_1"]
    assert m.info["depths_um"][0] == pytest.approx(7300.0, abs=50.0)
    assert mean_error(T, m) < 5e-3
    assert mean_error(T, fit(T)["M1"]) > 0.1                        # one gain per element is not a screen at 7 mm


def test_two_screens_hold_a_product_of_two_and_one_does_not():
    T = screen_table(5000.0, 5) * screen_table(11000.0, 6)
    models = fit(T)
    assert mean_error(T, models["M4_2"]) < 1e-3
    assert mean_error(T, models["M4_1"]) > 30.0 * mean_error(T, models["M4_2"])
    assert sorted(models["M4_2"].info["depths_um"]) == pytest.approx([5000.0, 11000.0], abs=300.0)


def test_a_thin_screen_on_the_plate_holds_a_rough_plate_and_a_bare_screen_does_not():
    """Added to the brief's list after the first full-size seed was timed: a plate's phase depends
    on the angle of the ray, which no thin screen has. M4p_<n> is n thin screens times the nominal
    plate, with the unknowns of M4_<n>."""
    plate = np.exp(1j * 3e-8 * (X[None, :] - EL[:, None]) ** 2)
    T = plate * screen_table(7300.0, 8)
    spec = {**SPEC, "screens": [1], "screens_on_plate": [1]}
    assert sm.model_names(spec) == ["M0", "M1", "M2", "M3_10mm", "M3_5mm", "M3_2mm", "M4_1", "M4p_1", "M5"]
    models = fit(T, plate, spec)
    assert models["M4p_1"].info["depths_um"][0] == pytest.approx(7300.0, abs=50.0)
    assert mean_error(T, models["M4p_1"]) < 5e-3
    assert mean_error(T, models["M4_1"]) > 20.0 * mean_error(T, models["M4p_1"])
    assert abs(models["M4p_1"].n_unknowns - models["M4_1"].n_unknowns) <= 2


def test_the_two_way_error_of_the_table_itself_is_nothing_and_registration_absorbs_a_shift():
    T = screen_table(7000.0, 7)
    A = steering()
    plain, registered = sm.two_way_errors(T, T, A, X)
    assert plain.max() == 0.0 and registered.max() < 1e-6
    shifted = np.empty_like(T)                                      # the model one node to the side: a pure position error
    shifted[:, 1:], shifted[:, 0] = (T * A)[:, :-1] / A[:, 1:], T[:, 0]
    plain, registered = sm.two_way_errors(T, shifted, A, X)
    assert np.median(plain) > 0.2 and np.median(registered) < 0.5 * np.median(plain)


def test_select_names_the_smallest_model_under_a_bar():
    rows = [{"name": "M0", "n_unknowns": 0, "e": 1.0}, {"name": "M1", "n_unknowns": 128, "e": 0.03},
            {"name": "M4_1", "n_unknowns": 106, "e": 0.02}, {"name": "M3_1mm", "n_unknowns": 3968, "e": 0.001},
            {"name": "M5", "n_unknowns": 35840, "e": 0.0}]
    assert sm.select(rows, "e", 3.8e-2) == {"name": "M4_1", "n_unknowns": 106}
    assert sm.select(rows, "e", 2.5e-3) == {"name": "M3_1mm", "n_unknowns": 3968}
    assert sm.select(rows[:2], "e", 2.5e-3) is None


# ---- the experiment ---------------------------------------------------------------------------------

def tiny() -> dict:
    cfg = resolve_config(CONFIG)
    cfg["acoustics"]["frequency_mhz"] = 0.5
    cfg["array"]["n_elements"] = 16
    cfg["fullwave"].update({"dx_um": 400, "roi_point_um": 400, "pml_mm": 8.0,
                            "margin_mm": {"lateral": 5.0, "behind_array": 2.4, "beyond_focus": 2.4}})
    cfg["fullwave"]["skull"]["roughness_rms_um"] = 200.0
    cfg["operator"]["quadrature_um"] = 400
    cfg["models"].update({"spline_knot_mm": [10, 2], "screens": [1, 2], "screens_on_plate": [1], "screen_knot_um": 1000.0,
                          "screen_depth_mm": {"min": 2.0, "max": 16.0, "step": 2.0}, "search_iterations": 4, "fit_iterations": 20, "refine_rounds": 1})
    cfg["sweep"] = {"fullwave.skull.kind": ["layered", "slab"]}
    cfg["run"].update({"seeds": 2, "seed_base": 0, "n_workers": 1})
    return cfg


def test_the_config_sweeps_nine_skulls_over_eight_seeds_and_judges_nothing():
    cfg = resolve_config(CONFIG)
    assert cfg["experiment"] == "E20" and EXPERIMENTS["E20"].__module__ == "experiments.bodies_skull"
    assert cfg["supports"] == [] and "reading" not in cfg and cfg["run"]["seeds"] == 8
    cells = [c for c, _ in cells_of(cfg)]
    assert len(cells) == 9
    assert {c["fullwave.skull.kind"] for c in cells} == {"layered", "smooth", "slab"}
    assert {c["fullwave.skull.thickness_mm"] for c in cells} == {2.5, 4.0, 6.5}
    assert cfg["models"]["spline_knot_mm"] == [10, 5, 2, 1, 0.5] and cfg["models"]["screens"] == [1, 2, 3]
    assert cfg["models"]["screens_on_plate"] == [1, 2]              # the addition to the brief's list
    assert sm.BARS == (3.8e-2, 2.5e-3)
    assert "models" not in resolve_config(ROOT / "configs" / "base.yaml")


def test_a_seed_gives_every_model_its_two_errors_and_is_reproducible(tmp_path):
    cfg = {k: v for k, v in tiny().items() if k != "sweep"}
    rec, raw = sm.run_seed(cfg, 0)
    names = [m["name"] for m in rec["models"]]
    assert names == ["M0", "M1", "M2", "M3_10mm", "M3_2mm", "M4_1", "M4_2", "M4p_1", "M5"]
    by = {m["name"]: m for m in rec["models"]}
    assert by["M5"]["eps_plain_mean"] == 0.0 and by["M0"]["eps_plain_mean"] > 0.5
    assert by["M3_2mm"]["eps_plain_mean"] < by["M3_10mm"]["eps_plain_mean"] < by["M1"]["eps_plain_mean"]
    for m in rec["models"]:
        assert m["eps_registered_mean"] <= m["eps_plain_mean"] * (1 + 1e-6) + 1e-7
        assert m["eps_plain_max"] >= m["eps_plain_mean"]
    assert raw["eps_plain"].shape == (9, 70) and raw["eps_registered"].shape == (9, 70)
    assert set(rec["rank"]) == {"bare", "on_plate"} and all(1 <= rec["rank"][f]["rank"]["0.038"] <= 16 for f in ("bare", "on_plate"))
    again, _ = sm.run_seed(copy.deepcopy(cfg), 0)
    assert again["models"] == rec["models"]
    cached = {**cfg, "_fullwave_cache": str(tmp_path / "tables")}
    first, _ = sm.run_seed(cached, 0)
    second, _ = sm.run_seed(cached, 0)                              # tables and model fits read back
    assert first["models"] == rec["models"] and second["models"] == rec["models"]
    assert any(p.name.startswith("models-") for p in (tmp_path / "tables").iterdir())


def test_the_experiment_reports_error_against_unknowns_and_selects_a_model_per_bar(tmp_path):
    m = EXPERIMENTS["E20"](tiny(), tmp_path, None)
    assert m["claims"] == {} and m["supports"] == [] and m["refutes"] == [] and not m["violation_allowed"]
    assert m["bars"] == [3.8e-2, 2.5e-3]
    assert [c["kind"] for c in m["cells"]] == ["layered", "slab"] and all(c["n_seeds"] == 2 for c in m["cells"])
    layered = m["cells"][0]
    rows = {r["name"]: r for r in layered["models"]}
    assert rows["M5"]["n_unknowns"] == 16 * 70 and rows["M1"]["n_unknowns"] == 16
    assert rows["M1"]["eps_plain"]["mean"] > rows["M3_2mm"]["eps_plain"]["mean"]
    assert len(layered["rank"]["bare"]["0.038"]["per_seed"]) == 2 and m["cells"][1]["rank"]["on_plate"]["0.0025"]["median"] == 1.0   # the slab is its plate
    for reading in ("plain", "registered"):
        for bar in ("0.038", "0.0025"):
            chosen = layered["selected"][reading][bar]
            assert chosen is not None and chosen["n_unknowns"] <= 16 * 70          # the table itself always qualifies
    checks = m["checks"]
    assert set(checks) == {"reference_as_steering", "midnode_spline"}
    assert checks["reference_as_steering"]["tolerance"] == 2e-2 and checks["midnode_spline"]["tolerance"] == 1e-3
    assert m["passed"] == all(c["passed"] for c in checks.values())
    assert not (tmp_path / "tables").exists()                       # the run's own cache does not stay in the result


def test_the_rank_a_table_needs_is_read_off_its_singular_values():
    """A diagnostic added to E20: three separable terms need rank three, under either bar; a
    plate's phase is not separable, and dividing the plate out gives the three back."""
    rng = np.random.default_rng(9)
    left = rng.normal(size=(M, 3)) + 1j * rng.normal(size=(M, 3))
    right = np.stack([np.ones(N), np.sin(X / 5000.0), np.cos(X / 3000.0)])
    T = (left * np.array([1.0, 0.5, 0.3])) @ right
    out = sm.rank_needed(T, steering(), X)
    assert out["rank"] == {"0.038": 3, "0.0025": 3}
    assert out["unknowns"] == {"0.038": 3 * (M + N - 3), "0.0025": 3 * (M + N - 3)}
    assert out["registered_by_rank"]["1"] > out["registered_by_rank"]["2"] > 3.8e-2
    plate = np.exp(1j * 3e-8 * (X[None, :] - EL[:, None]) ** 2)
    assert sm.rank_needed(T * plate, steering(), X, reference=plate)["rank"] == out["rank"]
    bare = sm.rank_needed(T * plate, steering(), X)["rank"]["0.038"]
    assert bare is None or bare > 3
    assert sm.rank_needed(T, steering(), X, max_rank=2)["rank"] == {"0.038": None, "0.0025": None}
