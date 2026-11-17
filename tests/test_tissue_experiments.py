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
