"""Step 6: the precision table, the four appendix tables and the five figures -- from the
committed results, and from an empty results root (where every cell must say so)."""

from pathlib import Path

import numpy as np
import pytest

from asterism.metrics.precision import precision_table
from asterism.report import figures, tables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_precision_table_groups_correct_peels_by_true_kind():
    run = tables.pick(RESULTS, "E3_depth_vs_snr")
    assert run is not None
    t = precision_table(RESULTS / run[0])
    assert t["run"] == run[0] and len(t["points"]) == 198
    mixed = next(p for p in t["points"] if len(p["cell"]["scene.kinds"]) == 3 and p["cell"]["noise.rho_agg_db"] == 84.0
                 and p["cell"]["calibration.epsilon_cal"] == 0.0 and p["cell"]["scene.gamma"] == 0.5)
    assert set(mixed["kinds"]) <= {"centroid", "boundary", "blob"} and "centroid" in mixed["kinds"]
    c = mixed["kinds"]["centroid"]
    assert c["n"] > 0 and c["rms_um"] > 0 and c["rms_um"] <= mixed["w_um"] / 10 and np.isfinite(c["crb_um"])
    assert c["level0"]["n"] <= c["n"]


def test_precision_table_of_a_directory_without_cells_is_empty(tmp_path):
    assert precision_table(tmp_path) == {"run": tmp_path.name, "points": []}


@pytest.mark.parametrize("fn", tables.TABLES)
def test_every_table_says_unsupported_when_there_is_no_run(fn, tmp_path):
    text = fn(tmp_path)
    assert text.startswith("### ") and tables.UNSUPPORTED in text
    assert "`" not in text                                       # no run hash anywhere: nothing was measured


def test_tables_carry_measured_values_and_their_run_hashes():
    e1 = tables.pick(RESULTS, "E1_psf_metrology")[0]
    c1 = tables.table_c1_operating_points(RESULTS)
    assert f"`{e1}`" in c1 and "| 1084 |" in c1 and "| 654 |" in c1 and "1.66" in c1          # measured, paraxial, ratio
    e3 = tables.pick(RESULTS, "E3_depth_vs_snr")[0]
    c4 = tables.table_c4_quotable_numbers(RESULTS)
    assert f"`{e3}`" in c4 and "gamma 0.5 assumed" in c4 and "um RMS" in c4
    d2 = tables.table_d2_resolution_and_floor(RESULTS)
    assert d2.count(tables.UNSUPPORTED) >= 3                      # no E3 run at any helmet operating point
    e8 = tables.table_e8_binding_floors(RESULTS)
    assert "not tested by this harness" in e8 and "constants.L_INDEP" in e8


def test_pick_prefers_the_newest_version(tmp_path):
    for h, version in (("aaa", "0.1.0"), ("bbb", "0.2.0"), ("ccc", "0.1.1")):
        (tmp_path / h).mkdir()
        (tmp_path / h / "metrics.json").write_text('{"name": "E9"}', encoding="utf-8")
        (tmp_path / h / "env.txt").write_text("\n".join(["python 3.12", f"asterism {version}", ""]), encoding="utf-8")
    assert tables.pick(tmp_path, "E9")[0] == "bbb" and tables.pick(tmp_path, "E1") is None


@pytest.mark.parametrize("fn", figures.FIGURES)
def test_every_figure_writes_a_png(fn, tmp_path):
    path = fn(RESULTS, tmp_path)
    assert path.parent == tmp_path and path.suffix == ".png" and path.stat().st_size > 20_000


def test_a_figure_without_its_run_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="E3_depth_vs_snr"):
        figures.fig_depth_vs_snr(tmp_path, tmp_path)
