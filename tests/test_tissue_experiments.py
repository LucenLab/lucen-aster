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
    for name, key in (("E16_learned_null", "E16"), ("E16_empty", "E16"), ("E16_learning_curve", "E16"), ("E18_tissue_ladder", "E18")):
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
