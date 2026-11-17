"""The displacement the ladder starts from, and the SNR it gives (docs/ASSUMPTIONS.md, inputs).

The appendix's 48.3 dB is 12 nm against an 8 nm per-block floor over 30,000 blocks. The paper it
cites gives 6.7 nm in its text and 8.03 nm in its own table, and no 12 nm. These tests keep the
three heights, the SNRs they imply and the configs that run them in one piece.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from asterism import constants

ROOT = Path(__file__).resolve().parents[1]
INPUTS = json.loads((ROOT / "data" / "derived" / "displacement_inputs.json").read_text(encoding="utf-8"))


def _snr_db(height_nm: float, floor_nm: float, blocks: int) -> float:
    return 20.0 * math.log10(height_nm / floor_nm) + 10.0 * math.log10(blocks)


def test_the_three_heights_are_the_constants_and_carry_a_source():
    h = INPUTS["level0_height_nm"]
    assert h["appendix"]["value"] == constants.DISPLACEMENT_MEDIAN.to("nm").magnitude == 12.0
    assert h["paper_text"]["value"] == constants.IN_VIVO_EVOKED_MEDIAN.to("nm").magnitude == 6.7
    assert h["paper_table"]["value"] == constants.IN_VIVO_EVOKED_MEDIAN_TABLE.to("nm").magnitude == 8.03
    assert all(v["source"] for v in h.values())
    assert INPUTS["headline"] in h


@pytest.mark.parametrize("key", ["appendix", "paper_table", "paper_text"])
def test_the_aggregate_snr_follows_from_the_height_the_floor_and_the_blocks(key):
    floor, blocks = INPUTS["per_block_floor_nm"], INPUTS["blocks"]
    assert floor == constants.CLUTTER_FLOOR.to("nm").magnitude
    want = _snr_db(INPUTS["level0_height_nm"][key]["value"], floor, blocks)
    assert INPUTS["aggregate_snr_db"][key] == pytest.approx(want, abs=0.05)
    # the helmet's 62.8 dB is the patch's 48.3 dB plus the 14.5 dB of D.1's nulling; the same offset holds per height
    offset = INPUTS["helmet_aggregate_snr_db"]["appendix"] - INPUTS["aggregate_snr_db"]["appendix"]
    assert INPUTS["helmet_aggregate_snr_db"][key] == pytest.approx(want + offset, abs=0.06)


@pytest.mark.parametrize("name,table", [("E3_inputs_patch", "aggregate_snr_db"),
                                        ("E3_inputs_helmet_2mhz", "helmet_aggregate_snr_db"),
                                        ("E3_inputs_helmet_3mhz", "helmet_aggregate_snr_db"),
                                        ("E3_inputs_helmet_1mhz_deep", "helmet_aggregate_snr_db")])
def test_the_input_ladders_run_at_exactly_those_snrs_and_judge_no_claim(name, table):
    cfg = yaml.safe_load((ROOT / "configs" / "experiments" / f"{name}.yaml").read_text(encoding="utf-8"))
    assert cfg["experiment"] == "E3C" and cfg["supports"] == [] and cfg["run"]["seeds"] >= 24
    assert sorted(cfg["sweep"]["noise.rho_agg_db"]) == sorted(INPUTS[table].values())
