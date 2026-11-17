"""E11 and E12 at reduced size: the bodies run, E11's must-pass conditions hold, E12's two
data paths agree and its records are reproducible. The numbers that are findings are not
asserted here; what is asserted is that the experiment measures what it says it measures."""

from pathlib import Path

import numpy as np
import pytest

from experiments import e11_seed, e12_seed
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


def _cfg(name: str, n: int = 24, seeds: int = 2) -> dict:
    cfg = resolve_config(EXP / f"{name}.yaml")
    cfg["array"]["n_elements"] = n
    cfg["run"]["seeds"] = seeds
    cfg["_workers"] = 1
    return cfg


@pytest.mark.parametrize("name,key", [("E11_channel_plumbing", "E11"), ("E12_speckle", "E12")])
def test_configs_are_registered_judge_no_claim_and_leave_base_alone(name, key):
    cfg = resolve_config(EXP / f"{name}.yaml")
    assert cfg["experiment"] == key and key in EXPERIMENTS
    assert cfg["supports"] == [] and cfg["refutes"] == []
    assert cfg["run"]["seeds"] >= 24 and cfg["array"]["n_elements"] == 128
    base = resolve_config(ROOT / "configs" / "base.yaml")
    assert not {"acquisition", "synth", "observable"} & set(base)


def test_e11_passes_at_reduced_size(tmp_path):
    m = EXPERIMENTS["E11"](_cfg("E11_channel_plumbing"), tmp_path, np.random.default_rng(0))
    assert m["passed"] and m["supports"] == [] and m["refutes"] == [] and m["claims"] == {}
    w = m["width"]
    assert w["passed"] and w["e1_reference_um"] is None and abs(w["rel_to_direct"]) < e11_seed.W_REL_TOL
    assert m["static"]["passed"]
    assert m["static"]["worst"]["static_ungated_rel"] < e11_seed.STATIC_TOL
    assert m["static"]["worst"]["static_gated_rel"] < e11_seed.GATED_TOL
    assert m["static"]["worst"]["shift_rel"] < e11_seed.SHIFT_TOL
    lad = m["ladder"]
    assert lad["n_seeds"] == 2 and lad["same_sequence_fraction"] == 1.0 and lad["failed_seeds"] == []
    assert lad["max_dx_over_crb"] <= e11_seed.POSITION_TOL_CRB and lad["max_matrix_rel"] < 1e-9
    assert lad["mean_peels_direct"] > 0                        # the comparison is not between two empty peels


def test_e11_compares_with_e1_only_at_the_patch_point():
    cfg = resolve_config(EXP / "E11_channel_plumbing.yaml")
    assert e11_seed._is_patch_point(cfg) and e11_seed.E1_W_PATCH_UM == 1084.0
    cfg["array"]["n_elements"] = 64
    assert not e11_seed._is_patch_point(cfg)


def test_e11_refuses_a_scene_without_a_reflectivity_reading():
    cfg = _cfg("E11_channel_plumbing")
    cfg["scene"]["kinds"] = ["centroid", "blob"]
    with pytest.raises(ValueError, match="centroid-only"):
        e11_seed.run_seed(cfg, 1000)


def test_e11_summary_fails_when_a_seed_fails():
    ok = {"seed": 1, "passed": True, "same_sequence": True, "positions_within_tolerance": True, "max_dx_over_crb": 1e-8,
          "matrix_rel": 1e-13, "signal_rel": 1e-13, "matrix_error_over_sigma": 1e-8, "n_peeled_direct": 6,
          "n_peeled_channel": 6, "ell_realised_direct": 6, "ell_realised_channel": 6}
    bad = {**ok, "seed": 2, "passed": False, "positions_within_tolerance": False, "max_dx_over_crb": 0.3}
    s = e11_seed.summarise([ok, bad])
    assert not s["passed"] and s["failed_seeds"] == [2] and s["max_dx_over_crb"] == 0.3
    assert e11_seed.summarise([ok])["passed"] and not e11_seed.summarise([])["passed"]


@pytest.fixture(scope="module")
def e12_record():
    cfg = _cfg("E12_speckle")
    cfg["synth"]["scatterers_per_node"] = 1
    cfg["acquisition"]["adc_pairs"] = 2
    cfg["acquisition"]["adc_backoff_db"] = [0, 72]
    cfg["observable"]["ls_rcond_sensitivity"] = []
    return cfg, e12_seed.run_seed(cfg, 1000)[0]


def test_e12_channel_path_agrees_with_the_single_frequency_path(e12_record):
    """Every matrix the findings rest on is made twice -- synthesiser plus front end, and
    forward.steering -- and every rejection is computed on both."""
    _, rec = e12_record
    for p in rec["point"]:
        assert p["cross_check_rel"] < 1e-6 and p["lateral"]["cross_check_rel"] < 1e-6
    for medium in ("sheet", "diffuse"):
        c = rec["clutter"][medium]
        assert c["cross_check"]["rest_rel"] < 1e-9 and c["cross_check"]["change_rel"] < 1e-6
        for null in c["nulls"].values():
            assert abs(null["rejection_db"] - null["rejection_direct_db"]) < 1e-3 or null["rejection_db"] > 80
    assert rec["clutter"]["sheet"]["cross_check"]["kernel_response_rel"] < 1e-9


def test_e12_known_answers(e12_record):
    """Where the answer is known the experiment returns it: the right kernel with the right
    carrier nulls the linear change to round-off, the fit with the displacement template leaves
    nothing, and what limits the exact change is the quadratic term, k u under it."""
    _, rec = e12_record
    sheet, diff = rec["clutter"]["sheet"], rec["clutter"]["diffuse"]
    assert sheet["nulls"]["displacement"]["rejection_linear_db"] > 200
    assert diff["nulls"]["carrier_known"]["rejection_linear_db"] > 200
    assert rec["conventions"]["harness_null_rejection_db"] > 200
    for c in (sheet, diff):
        assert 2e-5 < c["quadratic_term_rel"] < 3e-4
    assert 60 < sheet["nulls"]["displacement"]["rejection_db"] < 110
    for p in rec["point"]:
        assert p["displacement"]["residue_norm_sigma"] < 1e-2 < p["point"]["residue_norm_sigma"]
        assert p["displacement"]["amplitude_abs"] == pytest.approx(rec["shift_nm"], rel=1e-5)
        assert p["s3_over_s1"] < 1e-9
    assert {"existing", "displacement", "carrier_das", "carrier_ls_1e-10", "carrier_known", "learned"} == set(diff["nulls"])
    assert set(sheet["nulls"]) == set(diff["nulls"]) - {"carrier_known"}
    assert all(n["n_modes"] == 21 for n in diff["nulls"].values())
    for name in ("existing", "displacement"):
        d = diff["nulls"][name]
        assert np.isfinite(d["ensemble_rejection_db"])
        # one draw of 1200 scatterers against the closed form: the absolute level, not only the ratio
        assert 0.5 < d["energy_over_ensemble"] < 2.0 and 0.5 < d["nulled_energy_over_ensemble"] < 2.0
    # 42 blocks of clutter on fixed scatterers span 21 directions and no more, up to the quadratic term
    for c in (sheet, diff):
        assert c["nulls"]["learned"]["next_singular_value_rel"] < 1e-3 and c["nulls"]["learned"]["n_blocks"] == 42
        assert c["nulls"]["learned"]["rejection_db"] > 60


def test_e12_adc_arm(e12_record):
    _, rec = e12_record
    full, starved = rec["adc"]
    assert full["backoff_db"] == 0.0 and full["echo_peak_lsb"] == pytest.approx(2048.0)
    assert starved["echo_peak_lsb"] == pytest.approx(2048.0 * 10 ** (-72 / 20))
    assert starved["undithered"]["recovered_fraction"] == 0.0          # under half a step nothing is recorded
    for row in rec["adc"]:
        assert row["dithered_mean"]["recovered_fraction"] == pytest.approx(1.0, abs=0.05)
        assert 0.5 < row["dithered"]["error_over_predicted"] < 1.5


def test_e12_is_reproducible_and_its_summary_mirrors_the_record(e12_record):
    cfg, rec = e12_record
    again = e12_seed.run_seed(cfg, 1000)[0]
    assert again == rec
    s = e12_seed.summarise([rec, again])
    assert s["n_seeds"] == 2
    leaf = s["clutter"]["diffuse"]["nulls"]["existing"]["rejection_db"]
    assert leaf["mean"] == pytest.approx(rec["clutter"]["diffuse"]["nulls"]["existing"]["rejection_db"]) and leaf["n"] == 2
    assert s["point"][2]["point"]["above_gate"]["n"] == 2
    assert e12_seed.summarise([]) == {"n_seeds": 0}
