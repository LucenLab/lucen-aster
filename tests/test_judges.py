"""The judges added in 0.3.0 and the ledger rules around them: E1 compares, E0 measures,
E3 judges floors, S4 needs a gap, superseded runs and input-kind claims never resolve."""

import json
from pathlib import Path

import numpy as np
import pytest

from asterism.metrics.invariants import phase_dilution_db, rank_ratio
from asterism.report import claims, tables
from experiments.library import (FLOOR_CLAIMS, QUOTED, RANK1_TOL, _e7_invariants, _floor_claims, _s4_claim,
                                 e1_psf_metrology)
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


# ---- E0: the two E.7 numbers, measured ---------------------------------------------------------

def test_rank_ratio_is_zero_for_rank_one_and_not_for_rank_two():
    rng = np.random.default_rng(0)
    a, b, c, d = (rng.normal(size=16) + 1j * rng.normal(size=16) for _ in range(4))
    assert rank_ratio(np.outer(a, b)) < 1e-15
    assert rank_ratio(np.outer(a, b) + 0.3 * np.outer(c, d)) > 1e-2


def test_phase_dilution_is_the_number_of_pairs_for_equal_moduli_and_less_otherwise():
    rng = np.random.default_rng(1)
    flat = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(32, 32)))          # 1024 pairs of equal modulus
    d, (lo, hi) = phase_dilution_db(flat, np.deg2rad(2.0), 4000, rng)
    assert lo < 10 * np.log10(1024) < hi and hi - lo < 0.5
    uneven = flat * rng.lognormal(0.0, 1.0, size=(32, 1)) * rng.lognormal(0.0, 1.0, size=(1, 32))
    assert phase_dilution_db(uneven, np.deg2rad(2.0), 4000, rng)[0] < d - 3.0     # a few elements carry the energy


def test_e0_measures_both_e7_claims_at_the_operating_point():
    cfg = resolve_config(EXP / "E0_invariants.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["invariants"].update({"rank1_draws": 4, "phase_draws": 600})
    out = _e7_invariants(cfg, np.random.default_rng(0))
    rank, dilution = out["claims"]["E7-rank1"], out["claims"]["E7-phase-dilution"]
    assert rank["agrees"] and rank["measured"] <= RANK1_TOL and out["rank_ratio"]["n"] == 4
    assert 10 * np.log10(32 * 32) - 1.0 < dilution["measured"] < 10 * np.log10(32 * 32) + 0.5      # 30.1 dB at 32 x 32
    assert not dilution["agrees"]                                # 42.1 dB is the 128 x 128 figure
    assert out["phase_dilution_with_gains_db"] < dilution["measured"]
    assert set(cfg["supports"]) == set(out["claims"])


# ---- E1: a width claim is compared, not copied ---------------------------------------------------

def test_e1_refutes_the_paraxial_width_claims_it_used_to_list_as_supported(tmp_path):
    """The claims quote 654 and 231 um (0.51 lambda / 2 NA); the two-way FWHM is 1.66-1.89 times
    wider. Until 0.3.0 the body listed both as supported whenever the widths were finite."""
    cfg = resolve_config(EXP / "E1_psf_metrology.yaml")
    cfg["operating_points"] = cfg["operating_points"][:2]              # patch and helmet 2 MHz
    cfg["grid"] = {"half_width_w_paraxial": 12, "n_points": 2401}
    out = e1_psf_metrology(cfg, tmp_path, None)
    assert out["passed"] and out["supports"] == [] and sorted(out["refutes"]) == ["C1-w-patch", "D2-helmet-2mhz-w"]
    patch = out["claims"]["C1-w-patch"]
    assert patch["quoted"] == 654 and patch["measured"] == pytest.approx(1084, rel=0.01) and not patch["agrees"]
    assert out["claims"]["D2-helmet-2mhz-w"]["measured"] == pytest.approx(437, rel=0.02)


# ---- E3: discovery floors -------------------------------------------------------------------------

def _ladder_items(w_um, ell_at_rho):
    return [(rho, {"records": [{"w_um": w_um}] * len(ell)}) for rho, ell in ell_at_rho]


def test_floor_claims_are_w_over_two_to_the_mean_depth_at_the_operating_snr():
    cfg = {"supports": ["C3-octave-rate", "C4-discovery-floor"], "noise": {"rho_agg_db": 48.3}, "scene": {"n_levels": 6}}
    rho = np.array([42.0, 48.0, 54.0])
    ell = np.array([[3, 4, 4, 5], [4, 4, 5, 5], [6, 6, 6, 6]], dtype=float)
    out = _floor_claims(cfg, _ladder_items(1000.0, zip(rho, ell)), rho, ell)
    c = out["C4-discovery-floor"]
    assert set(out) == {"C4-discovery-floor"} and c["quoted"] == QUOTED["C4-discovery-floor"] == 41
    assert c["measured"] == pytest.approx(1000.0 / 2**4.5) and c["ci95"][0] < c["measured"] < c["ci95"][1]
    assert c["agrees"] == (c["ci95"][0] <= 41 <= c["ci95"][1]) and "upper bound" not in c["note"]
    # an exhausted ladder says so; no operating point in the sweep, or no floor claim listed, judges nothing
    assert "upper bound" in _floor_claims({**cfg, "noise": {"rho_agg_db": 54.0}}, _ladder_items(1000.0, zip(rho, ell)), rho, ell)["C4-discovery-floor"]["note"]
    assert _floor_claims({**cfg, "noise": {"rho_agg_db": 62.8}}, _ladder_items(1000.0, zip(rho, ell)), rho, ell) == {}
    assert _floor_claims({**cfg, "supports": ["C3-octave-rate"]}, _ladder_items(1000.0, zip(rho, ell)), rho, ell) == {}
    assert set(FLOOR_CLAIMS) <= set(QUOTED)


# ---- S4: a share of a gap needs a gap ---------------------------------------------------------------

def test_s4_gives_no_verdict_without_a_depth_gap_and_a_share_with_an_interval_when_there_is_one():
    flat = _s4_claim([6] * 8, [6] * 8, [6] * 8)
    assert np.isnan(flat["measured"]) and not flat["agrees"] and "no verdict" in flat["note"]
    noise = _s4_claim([2, 4, 1, 3, 2, 4, 3, 2], [2, 3, 2, 3, 2, 4, 3, 2], [3, 3, 2, 3, 2, 4, 3, 2])     # gap 0.125
    assert np.isnan(noise["measured"]) and "no verdict" in noise["note"]
    real = _s4_claim([8, 9, 8, 7, 9, 8], [12, 12, 11, 12, 12, 12], [12] * 6)
    assert real["measured"] == pytest.approx(22 / 23) and real["agrees"]
    assert real["ci95"][0] <= real["measured"] <= real["ci95"][1] <= 1.0
    none_closed = _s4_claim([8, 9, 8, 7, 9, 8], [8, 9, 8, 7, 9, 8], [12] * 6)
    assert none_closed["measured"] == 0.0 and not none_closed["agrees"]


# ---- the ledger ------------------------------------------------------------------------------------

def _run(root, run_hash, **metrics):
    (root / run_hash).mkdir()
    (root / run_hash / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _claim_row(cid):
    return next(c for c in claims.CLAIMS if c.id == cid)


def test_a_superseded_run_neither_supports_nor_refutes_and_is_not_picked(tmp_path):
    _run(tmp_path, "aaaaaaaaaaaa", name="E2_calibration", supports=["C3-eps-cal-p1"], refutes=["C2-arfi-rho-pilot"])
    _run(tmp_path, "bbbbbbbbbbbb", name="E2_calibration", supports=["C3-eps-cal-p1", "C2-arfi-rho-pilot"], refutes=[])
    assert claims.resolve(_claim_row("C3-eps-cal-p1"), tmp_path) == "aaaaaaaaaaaa, bbbbbbbbbbbb"
    (tmp_path / claims.SUPERSEDED_FILE).write_text("aaaaaaaaaaaa: { by: bbbbbbbbbbbb, why: judged at the wrong cell }\n", encoding="utf-8")
    assert claims.superseded(tmp_path) == {"aaaaaaaaaaaa": {"by": "bbbbbbbbbbbb", "why": "judged at the wrong cell"}}
    assert claims.resolve(_claim_row("C3-eps-cal-p1"), tmp_path) == "bbbbbbbbbbbb"
    assert claims.resolve(_claim_row("C2-arfi-rho-pilot"), tmp_path) == "bbbbbbbbbbbb"
    assert tables.pick(tmp_path, "E2_calibration")[0] == "bbbbbbbbbbbb"
    text = claims.render(tmp_path)
    assert "Superseded runs" in text and "`aaaaaaaaaaaa` -> `bbbbbbbbbbbb`: judged at the wrong cell" in text


def test_an_input_is_never_resolved_and_a_gamma_claim_names_runs_on_both_sides(tmp_path):
    _run(tmp_path, "cccccccccccc", name="E7_end_to_end", supports=["E8-floor3-deformation"], refutes=[])
    _run(tmp_path, "dddddddddddd", name="E3_depth_vs_snr", supports=["C4-discovery-floor"], refutes=["C3-octave-rate"])
    assert _claim_row("E8-floor3-deformation").kind == "input"
    assert claims.resolve(_claim_row("E8-floor3-deformation"), tmp_path).startswith("input")
    floor = claims.resolve(_claim_row("C4-discovery-floor"), tmp_path)
    assert floor.startswith("unsupported (gamma unmeasured") and "agrees at the assumed gamma in dddddddddddd" in floor
    rate = claims.resolve(_claim_row("C3-octave-rate"), tmp_path)
    assert "refuted at the assumed gamma by dddddddddddd" in rate and "agrees at" not in rate


def test_a_claim_judged_without_a_verdict_says_so(tmp_path):
    _run(tmp_path, "aaaa", claims={"S4-refit-gain": {"note": "no verdict"}}, supports=[], refutes=[])
    assert claims.resolve(_claim_row("S4-refit-gain"), tmp_path) == (
        "unsupported (judged without a verdict in aaaa; the reason is in its metrics)")
    _run(tmp_path, "bbbb", claims={"S4-refit-gain": {}}, supports=["S4-refit-gain"], refutes=[])
    assert claims.resolve(_claim_row("S4-refit-gain"), tmp_path) == "bbbb"


def test_a_tissue_reading_run_sits_beside_the_verdict_as_written_and_cannot_move_it(tmp_path):
    """A run tagged ``reading: tissue`` judges a claim under the working assumptions of
    docs/ASSUMPTIONS.md. It gets its own column; the verdict as written never sees it."""
    row = _claim_row("C4-centroid-precision")
    _run(tmp_path, "aaaaaaaaaaaa", name="E9_centroid", supports=[], refutes=["C4-centroid-precision"])
    assert claims.resolve(row, tmp_path) == "refuted (aaaaaaaaaaaa)"
    assert claims.resolve(row, tmp_path, reading="tissue") == claims.NOT_JUDGED
    _run(tmp_path, "bbbbbbbbbbbb", name="E18_tissue_ladder", reading="tissue", supports=["C4-centroid-precision"], refutes=[])
    assert claims.resolve(row, tmp_path) == "refuted (aaaaaaaaaaaa)"
    assert claims.resolve(row, tmp_path, reading="tissue") == "bbbbbbbbbbbb"
    assert claims.resolve(_claim_row("E8-floor3-deformation"), tmp_path, reading="tissue").startswith("input")
    # a gamma-dependent claim keeps its refusal under either reading once a run of that reading names it
    _run(tmp_path, "cccccccccccc", name="E18_tissue_ladder", reading="tissue", supports=["C3-octave-rate"], refutes=[])
    assert claims.resolve(_claim_row("C3-octave-rate"), tmp_path) == claims.resolve(_claim_row("C3-octave-rate"), tmp_path / "none")
    rate = claims.resolve(_claim_row("C3-octave-rate"), tmp_path, reading="tissue")
    assert rate.startswith("unsupported (gamma unmeasured") and "agrees at the assumed gamma in cccccccccccc" in rate
    lines = claims.render(tmp_path).splitlines()
    assert lines[0].endswith("| resolves to | under the tissue reading |")
    assert next(ln for ln in lines if ln.startswith("| C4-centroid-precision ")).endswith("| refuted (aaaaaaaaaaaa) | bbbbbbbbbbbb |")
    assert tables._ledger(tmp_path, "C4-centroid-precision", reading="tissue") == "bbbbbbbbbbbb"
    with pytest.raises(ValueError, match="reading"):
        claims.resolve(row, tmp_path, reading="generous")


def test_the_committed_superseded_file_names_runs_that_exist():
    gone = claims.superseded(ROOT / "results")
    assert gone and all((ROOT / "results" / h / "metrics.json").exists() for h in gone)
    assert all(v.get("by") is None or (ROOT / "results" / v["by"] / "metrics.json").exists() for v in gone.values())


def test_per_level_errors_count_located_peels_and_keep_false_features_apart():
    """One seed: level 0 located 2 um off, level 1 missed, and a ghost 900 um from level 0.
    The ghost is a false feature nearest level 0; it is not an error OF level 0."""
    from experiments.library import _per_level_errors

    rec = {"truth_x_um": [0.0, 10000.0], "truth_level": [0, 1], "w_um": 1000.0,
           "peel_x_um": [2.0, 900.0], "position_std_um": [1.0, 5.0]}
    out = _per_level_errors([rec])
    assert out["located"] == {0: 1.0, 1: 0.0}
    assert out["rms_error_um"] == {0: 2.0} and out["median_abs_error_um"] == {0: 2.0}
    assert out["error_over_crb"] == {0: 2.0}
    assert out["false_per_seed"] == {0: 1.0, 1: 0.0}


def test_a_helmet_e3_judges_its_floor_on_the_refit_group_at_the_quoted_snr(tmp_path):
    """Helmet E3 configs sweep estimator.variant beside the SNR. The floor is judged once, on
    the refit group, at the 62.8 dB the appendix quotes it at; the greedy group is reported."""
    from experiments.library import e3_depth_vs_snr

    cfg = resolve_config(ROOT / "configs" / "experiments" / "E3_helmet_2mhz.yaml")
    cfg["array"]["n_elements"] = 32
    cfg["scene"]["n_levels"] = 3
    cfg["estimator"]["ell_max"] = 5
    cfg["sweep"] = {"noise.rho_agg_db": [56.8, 62.8, 68.8], "estimator.variant": ["greedy", "refit"]}
    cfg["run"].update({"seeds": 2, "seed_base": 0, "save_raw_matrices": False})
    out = e3_depth_vs_snr(cfg, tmp_path, None)
    assert sorted(g["axes"]["estimator.variant"] for g in out["groups"]) == ["greedy", "refit"]
    assert set(out["claims"]) == {"D2-helmet-2mhz-floor"}                    # the octave rate is not this config's to judge
    claim = out["claims"]["D2-helmet-2mhz-floor"]
    refit = next(g for g in out["groups"] if g["axes"]["estimator.variant"] == "refit")
    i = refit["rho_db"].index(62.8)
    assert "at 62.8 dB" in claim["note"] and f"mean depth {refit['mean_ell'][i]:.2f} of 3" in claim["note"]
    assert claim["quoted"] == 6.2 and claim["measured"] > 0
