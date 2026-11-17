"""The tissue experiments at reduced size: the bodies run and measure what they say they measure.
The numbers that are findings are not asserted here."""

from pathlib import Path

import numpy as np
import pytest

from experiments import e17_seed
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


def test_e17_is_registered_under_the_tissue_reading_and_judges_no_claim():
    cfg = resolve_config(EXP / "E17_tissue_feature.yaml")
    assert cfg["experiment"] == "E17" and "E17" in EXPERIMENTS and cfg["reading"] == "tissue"
    assert cfg["supports"] == [] and cfg["run"]["seeds"] >= 24 and cfg["array"]["n_elements"] == 128
    assert "tissue" not in resolve_config(ROOT / "configs" / "base.yaml")


@pytest.fixture(scope="module")
def e17_record():
    cfg = _cfg("E17_tissue_feature")
    cfg["tissue"].update({"positions_mm": [0.0], "extents_w": [1, 0.25], "realised_snr_db": [40.0]})
    return cfg, e17_seed.run_seed(cfg, 1000)[0]


def test_e17_arms_are_ordered_as_their_models_are(e17_record):
    cfg, rec = e17_record
    assert rec["n_clutter_modes"] == 21 and len(rec["features"]) == 2
    for feat in rec["features"]:
        arms = feat["snr"]["40"]
        assert set(arms) == set(e17_seed.ARMS)
        # the patch's own matrix leaves the noise: its norm in sigma is about sqrt(M Q); nothing over the gate
        n_free = rec["n_elements"] ** 2
        assert arms["oracle"]["residue_norm_sigma"] == pytest.approx(np.sqrt(n_free), rel=0.1) and arms["oracle"]["under_gate"]
        # more local modes never leave more; the local arm starts from the displaced point
        assert len(arms["local"]["peak_db_by_order"]) == 4 and 0 <= arms["local"]["local_order"] <= 3
        assert arms["local"]["residue_norm_sigma"] <= arms["displaced"]["residue_norm_sigma"] * (1 + 1e-9)
        # a real amplitude cannot hold more than a complex one
        assert arms["carrier_real"]["residue_norm_sigma"] >= arms["carrier_complex"]["residue_norm_sigma"] * (1 - 1e-6)
        assert 0.0 < feat["carried_fraction"] <= 1.0 + 1e-12 and feat["null_loss_db"] >= -1e-9
        assert sum(feat["local_energy"]) <= 1.0 + 1e-9 and feat["local_energy"][0] > 0.2
    wide, narrow = rec["features"]
    assert narrow["local_energy"][0] > wide["local_energy"][0]           # a small patch is closer to a point


def test_e17_is_reproducible_and_its_gate_reads_the_named_cell(e17_record):
    cfg, rec = e17_record
    again = e17_seed.run_seed(cfg, 1000)[0]
    assert again == rec
    s = e17_seed.summarise([rec, again])
    assert s["n_seeds"] == 2 and e17_seed.summarise([]) == {"n_seeds": 0}
    cfg["gate"]["class_i"].update({"extents_w": [1], "snr_db": 40.0})
    cfg["gate"]["class_ii"].update({"extents_w": [0.25], "snr_db": 40.0})
    cfg["gate"]["ladder_template"].update({"extents_w": [1, 0.25], "snr_db": 40.0})
    cell = {"axes": {"tissue.profile": "gaussian", "tissue.complex_reflectivity": True}, "summary": s}
    gate = e17_seed.evaluate_gate(cfg, [cell])
    assert gate["evaluated"] and gate["name"] == "G2" and isinstance(gate["passed"], bool)
    assert gate["ladder_template"] in ("carrier_real above half a cell, displaced below", "local",
                                       "clusters of displaced points")
    assert not e17_seed.evaluate_gate(cfg, [{"axes": {"tissue.profile": "boxcar"}, "summary": s}])["evaluated"]


# ---- the tissue ladder (E16, E18) ---------------------------------------------------------------

def _ladder_cfg(name: str, **sweep) -> dict:
    cfg = _cfg(name)
    cfg["scene"]["n_levels"] = 3
    cfg["tissue"]["learn_blocks"] = 400
    cfg["noise"]["rho_agg_db"] = 60.0
    cfg["sweep"] = sweep
    return cfg


def test_the_ladder_configs_are_registered_under_the_tissue_reading():
    for name, key in (("E16_learned_null", "E16"), ("E16_empty", "E16"), ("E16_learning_curve", "E16"), ("E18_tissue_ladder", "E18"),
                      ("E16_fallback", "E16"), ("E16_fallback_empty", "E16")):
        cfg = resolve_config(EXP / f"{name}.yaml")
        assert cfg["experiment"] == key and key in EXPERIMENTS and cfg["reading"] == "tissue" and cfg["run"]["seeds"] >= 24
    assert resolve_config(EXP / "E16_learned_null.yaml")["supports"] == []
    assert resolve_config(EXP / "E18_tissue_ladder.yaml")["supports"] == ["C3-octave-rate", "C4-discovery-floor"]
    empty = resolve_config(EXP / "E16_empty.yaml")
    assert empty["scene"]["n_levels"] == 0 and set(empty["sweep"]) == {"tissue.clutter_null", "tissue.clutter_held_blocks"}


def test_e16_pairs_the_learned_null_with_the_known_one_seed_by_seed(tmp_path):
    cfg = _ladder_cfg("E16_learned_null", **{"tissue.clutter_null": ["known", "learned"]})
    cfg["gate"].update({"rho_agg_db": 60.0, "held_blocks": [1]})
    cfg["tissue"]["locked_fraction"] = 0.0
    m = EXPERIMENTS["E16"](cfg, tmp_path, np.random.default_rng(0))
    assert m["passed"] and m["claims"] == {} and len(m["cells"]) == 2
    gate = m["gate"]
    # locked_fraction and the SNR are not axes here: the gate takes them from the config, which agrees with it
    assert gate["name"] == "G1" and gate["evaluated"] and set(gate["by_held_blocks"]) == {"1"}
    assert set(gate["by_held_blocks"]["1"]) == {"a_leak", "b_cost", "c_located", "d_false", "passed"}
    cfg["gate"]["rho_agg_db"] = 48.3                                  # ...and one that disagrees finds no cell
    from experiments.bodies_tissue import evaluate_g1
    assert not evaluate_g1(cfg, m["cells"])["evaluated"]
    by_null = {c["axes"]["tissue.clutter_null"]: c for c in m["cells"]}
    known, learned = by_null["known"], by_null["learned"]
    assert known["per_seed"]["seed"] == learned["per_seed"]["seed"] and len(known["per_seed"]["seed"]) == 2
    assert known["n_clutter_modes_mean"] == 21 and 1 <= learned["n_clutter_modes_mean"] <= 21
    assert known["clutter_leak_snr_db_max"] < -100 and learned["clutter_leak_snr_db_max"] < 20.0
    assert len(known["located_fraction"]) == 3 and known["located_fraction"][0] == 1.0
    # the same scene and noise in both cells: level 0 is the same patch
    assert known["raw_rms_db"] == learned["raw_rms_db"]


def test_e16_gate_reads_the_cells_it_names(tmp_path):
    from experiments.bodies_tissue import evaluate_empty, evaluate_g1

    def cell(null, held, leak, mf0, located, false):
        return {"axes": {"tissue.clutter_null": null, "tissue.clutter_held_blocks": held, "tissue.locked_fraction": 0.0, "noise.rho_agg_db": 48.3},
                "summed_located_fraction": located, "false_features_per_seed": false,
                "per_seed": {"seed": [0, 1, 2], "mf0_db": mf0, "leak_db": leak, "n_false": [0, 0, 0]}}

    cfg = resolve_config(EXP / "E16_learned_null.yaml")
    cfg["gate"]["leak_seeds_min"] = 3
    cells = [cell("known", 1, [-300.0] * 3, [40.0, 41.0, 42.0], 3.0, 0.5), cell("learned", 1, [-20.0, -9.0, -7.0], [39.5, 40.5, 41.5], 2.9, 0.6),
             cell("known", 30, [-300.0] * 3, [40.0, 41.0, 42.0], 3.0, 0.5), cell("learned", 30, [-20.0, -9.0, -5.0], [38.0, 39.0, 40.0], 2.5, 1.0)]
    g = evaluate_g1(cfg, cells)
    assert g["evaluated"] and g["by_held_blocks"]["1"]["passed"] and not g["by_held_blocks"]["30"]["passed"] and not g["passed_a_to_d"]
    bad = g["by_held_blocks"]["30"]
    assert not bad["a_leak"]["ok"] and bad["a_leak"]["seeds_under"] == 2 and not bad["b_cost"]["ok"] and bad["b_cost"]["median_extra_db"] == 2.0
    assert not bad["c_located"]["ok"] and not bad["d_false"]["ok"]
    empty = resolve_config(EXP / "E16_empty.yaml")
    rows = [{"axes": {"tissue.clutter_null": "learned", "tissue.clutter_held_blocks": 1}, "false_features_per_seed": 0.25},
            {"axes": {"tissue.clutter_null": "learned", "tissue.clutter_held_blocks": 30}, "false_features_per_seed": 0.75},
            {"axes": {"tissue.clutter_null": "known", "tissue.clutter_held_blocks": 1}, "false_features_per_seed": 9.0}]
    e = evaluate_empty(empty, rows)
    assert e["evaluated"] and not e["passed"] and [r["ok"] for r in e["cells"]] == [True, False]


def test_e18_checks_its_predictions_and_judges_its_two_claims_under_the_tissue_reading(tmp_path):
    cfg = _ladder_cfg("E18_tissue_ladder", **{"tissue.medium": ["diffuse", "sheet"]})
    cfg["judge"]["floor_rho_agg_db"] = 60.0
    m = EXPERIMENTS["E18"](cfg, tmp_path, np.random.default_rng(0))
    assert m["passed"] and len(m["cells"]) == 2
    assert set(m["claims"]) == {"C3-octave-rate", "C4-discovery-floor"}
    assert set(m["supports"]) | set(m["refutes"]) == set(m["claims"]) and not set(m["supports"]) & set(m["refutes"])
    p = m["predictions"]
    assert p["speckle_raw_db_per_level"]["predicted"] == 9.03 and p["sheet_raw_db_per_level_from_level_2"]["predicted"] == 12.04
    floor = m["claims"]["C4-discovery-floor"]
    assert floor["ci95"][0] <= floor["measured"] <= floor["ci95"][1] and 0 < floor["measured"] <= 1084.0
    sheet = next(c for c in m["cells"] if c["axes"]["tissue.medium"] == "sheet")
    # rho is the SNR of a level-0 patch ON AXIS; a sheet's patch away from the axis is weaker (the first
    # version of this test asked for 60.0 dB here and found 46.2: its low spatial frequencies are seen
    # under the aperture only)
    assert len(sheet["raw_rms_db"]) == 3 and sheet["raw_rms_db"][0] < 60.5 and sheet["db_per_level_raw_from_2"]["first_level"] == 2


# ---- the time axis (E15, E19) -------------------------------------------------------------------

def test_e15_holds_the_reduced_frames_to_the_scatterers_the_synthesiser_and_an_explicit_regression(tmp_path):
    cfg = _cfg("E15_tissue_plumbing", n=16)
    assert cfg["experiment"] == "E15" and cfg["reading"] == "tissue" and cfg["sweep"] == {}
    cfg["tissue"]["scatterers_per_node"] = 1
    cfg["plumbing"].update({"n_blocks": 600, "n_extreme": 3, "n_spread": 4, "n_channel": 1, "n_lockin_blocks": 64})
    m = EXPERIMENTS["E15"](cfg, tmp_path, np.random.default_rng(0))
    assert m["n_seeds"] == 2, m["worst"]
    w, tol = m["worst"], m["tolerances"]
    assert w["bulk_only"] < tol["bulk"] and w["with_fields"] < tol["fields"] and w["channel"] < tol["channel"] and w["lockin"] < tol["lockin"]
    # the noise of the coefficient is checked to 2 % on 16,384 entries; 256 entries give it to about 5 %
    assert w["noise_ratio"] < 0.15
    assert m["n_nodes"] >= 13 and m["bulk_max_um"] > 10.0                    # micrometres of bulk motion were in the blocks
    assert 1e-5 < m["level0_over_rest"]["mean"] < 1e-4


def test_e19_runs_its_cases_against_the_one_without_motion(tmp_path):
    from experiments import e19_seed

    cfg = _cfg("E19_time_axis")
    assert cfg["experiment"] == "E19" and cfg["reading"] == "tissue" and cfg["supports"] == []
    assert set(cfg["sweep"]["time_axis.case"]) == set(cfg["time_axis"]["cases"]) and cfg["time_axis"]["reference"] == "no_motion"
    cfg["scene"]["n_levels"] = 2
    cfg["noise"].update({"integration_s": 40.0, "rho_agg_db": 60.0})
    cfg["sweep"] = {"time_axis.case": ["no_motion", "baseline", "difference_known"]}
    m = EXPERIMENTS["E19"](cfg, tmp_path, np.random.default_rng(0))
    assert m["passed"] and m["claims"] == {} and set(m["comparison"]) == {"no_motion", "baseline", "difference_known"}
    by = {c["case"]: c for c in m["cells"]}
    assert by["no_motion"]["bulk_rms_um"] == 0.0 and by["no_motion"]["n_nodes"] == 1
    assert by["baseline"]["bulk_rms_um"] > 5.0 and by["baseline"]["n_nodes"] >= 13
    # the plain difference behind the at-rest null leaves the bulk motion far above the noise; the regression
    # behind a null learned from the stimulus-off blocks does not
    assert by["difference_known"]["clutter_leak_snr_db_mean"] > by["baseline"]["clutter_leak_snr_db_mean"] + 20.0
    assert by["baseline"]["n_clutter_modes_mean"] > by["difference_known"]["n_clutter_modes_mean"] == 21
    assert m["comparison"]["no_motion"]["located_shortfall"] == 0.0 and m["comparison"]["no_motion"]["within"]
    with pytest.raises(ValueError, match="time_axis.case"):
        e19_seed.case_config({"time_axis": {"case": "nope", "cases": {}}})


def test_the_fallback_null_is_the_learned_one_plus_the_carrier_and_the_gate_reads_its_arm():
    from experiments import tissue_ladder
    from experiments.bodies_tissue import evaluate_g1

    cfg = _ladder_cfg("E16_fallback")
    assert cfg["gate"]["arm"] == "hybrid" and cfg["gate"]["name"] == "G1" and cfg["gate"]["leak_max_db"] == -6.0
    cfg["tissue"]["clutter_held_blocks"] = 30
    recs = {}
    for null in ("learned", "hybrid"):
        cfg["tissue"]["clutter_null"] = null
        recs[null] = tissue_ladder.run_seed(cfg, 1000)[0]
    learned, hybrid = recs["learned"], recs["hybrid"]
    assert hybrid["null_info"]["learned_rank"] == learned["n_clutter_modes"]
    assert learned["n_clutter_modes"] < hybrid["n_clutter_modes"] <= learned["n_clutter_modes"] + 21
    assert hybrid["clutter_leak_snr_db"] <= learned["clutter_leak_snr_db"] + 1.0
    assert hybrid["sha256_Y"] == learned["sha256_Y"]                    # the same data: only the null differs
    empty = resolve_config(EXP / "E16_fallback_empty.yaml")
    assert empty["scene"]["n_levels"] == 0 and empty["gate"]["arm"] == "hybrid"
    cells = [{"axes": {"tissue.clutter_null": n, "tissue.clutter_held_blocks": 1, "tissue.locked_fraction": 0.0, "noise.rho_agg_db": 48.3},
              "summed_located_fraction": 3.0, "false_features_per_seed": 1.0,
              "per_seed": {"seed": [0], "mf0_db": [40.0], "leak_db": [-20.0], "n_false": [1]}} for n in ("known", "hybrid")]
    full = resolve_config(EXP / "E16_fallback.yaml")
    full["gate"].update({"held_blocks": [1], "leak_seeds_min": 1})
    g = evaluate_g1(full, cells)
    assert g["evaluated"] and g["arm"] == "hybrid" and g["passed_a_to_d"]
