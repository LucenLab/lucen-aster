"""P08's scoring (experiments/rehearsal_score.py) on hand-made answers and truths, and the two
rehearsal bodies (E30, E36) and their configs. Every expected number here is worked by hand from
P08's four marks as written."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from scipy.stats import binom

from experiments import rehearsal_score as rs
from experiments.library import EXPERIMENTS
from experiments.registry import resolve_config

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"
W = 1084.0


def _f(x, sigma=100.0, validated=True, **kw) -> dict:
    return {"x_um": x, "sigma_um": sigma, "strength": 1.0, "heldout": validated, "bootstrap": validated,
            "remount": validated, "validated": validated, **kw}


def _patch(x, extent=1084.0, snr=40.0, level=0) -> dict:
    return {"x_um": x, "extent_um": extent, "height_nm": 12.0, "profile": "gaussian", "level": level, "snr_db": snr}


def _truth() -> dict:
    hw = {"pose_um": [0.0, 1.0, 2.0, 3.0], "calibration_eps": 0.01, "sound_speed_m_s": 1541.0, "element_jitter_um": [5.0, 20.0],
          "response": {"latency_s": 0.01, "lag_s": 0.06}, "bulk_um": [5.0, 10.0], "clutter_hold_s": 0.5, "surprise": None}
    return {"set": "open", "scenarios": {
        "s00": {"kind": "patches", "patches": [_patch(-8000.0), _patch(6000.0, 271.0, 30.0, 2), _patch(15000.0, 136.0, 20.0, 3)],
                "noise_sigma_block": 2.0, "artefact": None, **hw},
        "s01": {"kind": "empty", "patches": [], "noise_sigma_block": 1.0, "artefact": None, **hw},
        "s02": {"kind": "artefact", "patches": [], "noise_sigma_block": 1.0, "artefact": "a gain step on rx 7", **hw}}}


def _answers() -> dict:
    return {"format": "asterism-answers-1", "scenarios": {
        "s00": {"noise_sigma_block": 2.1, "features": [
            _f(-7700.0, sigma=200.0),                 # true (300 from a centre), found (tol 542), inside +-392
            _f(6200.0, sigma=20.0),                   # true, not found (tol 135.5), outside +-39.2: a miss
            _f(15400.0, sigma=300.0),                 # true (within 1.5 w), not found (tol 108)
            _f(-20000.0),                             # false
            _f(9000.0, validated=False)]},            # mapped, not validated: in the table only
        "s01": {"noise_sigma_block": 1.05, "features": []},
        "s02": {"noise_sigma_block": 0.85, "features": [_f(3000.0, validated=False)]}}}


def test_the_four_marks_on_a_hand_made_set():
    s = rs.score(_answers(), _truth(), w_um=W)
    m1, m2, m3, m4 = (s["marks"][k] for k in ("1", "2", "3", "4"))
    assert m1["false_validated"] == 1 and m1["validated_in_empty_or_artefact"] == 0 and m1["passed"] is True
    # mark 2: patches of at least 26 dB are the first two; one of them is found; no reference on its own
    assert (m2["n_eligible"], m2["n_found"], m2["share"], m2["passed"]) == (2, 1, 0.5, None)
    # mark 3: three validated true features, one interval misses; 97.5 % quantile of Bin(3, 0.05) is 1
    assert (m3["n"], m3["misses"], m3["allowed"], m3["passed"]) == (3, 1, int(binom.ppf(0.975, 3, 0.05)), True)
    # mark 4: s02 is 15 % low
    assert m4["passed"] is False and m4["worst_ratio"] == pytest.approx(0.85) and m4["failing"] == ["s02"]
    rows = s["table"]
    assert len(rows) == 6 and sum(r["validated"] for r in rows) == 4
    row = next(r for r in rows if r["x_um"] == 6200.0)
    assert row["true"] and not row["found_patch"] and not row["inside_95"] and row["error_um"] == pytest.approx(200.0)
    assert next(r for r in rows if r["x_um"] == -20000.0)["true"] is False
    assert s["hardware"]["s00"]["element_jitter_um"] == [5.0, 20.0] and "patches" not in s["hardware"]["s00"]


def test_mark_one_fails_on_a_validated_feature_in_an_empty_scene_and_on_two_false_ones():
    a = _answers()
    a["scenarios"]["s01"]["features"] = [_f(100.0)]
    m1 = rs.score(a, _truth(), w_um=W)["marks"]["1"]
    assert m1["validated_in_empty_or_artefact"] == 1 and m1["false_validated"] == 2 and m1["passed"] is False
    a = _answers()
    a["scenarios"]["s00"]["features"].append(_f(25000.0))
    m1 = rs.score(a, _truth(), w_um=W)["marks"]["1"]
    assert m1["validated_in_empty_or_artefact"] == 0 and m1["false_validated"] == 2 and m1["passed"] is False


def test_mark_two_is_held_to_the_lower_binomial_quantile_of_the_reference_share():
    m2 = rs.score(_answers(), _truth(), w_um=W, reference_share=0.9)["marks"]["2"]
    q = int(binom.ppf(0.025, 2, 0.9))
    assert m2["needed"] == q and m2["passed"] is (1 >= q)
    assert rs.score(_answers(), _truth(), w_um=W, reference_share=0.1)["marks"]["2"]["passed"] is True


def test_mark_three_fails_when_intervals_miss_too_often():
    a = _answers()
    for f in a["scenarios"]["s00"]["features"]:
        f["sigma_um"] = 1.0
    m3 = rs.score(a, _truth(), w_um=W)["marks"]["3"]
    assert m3["misses"] == 3 and m3["passed"] is False


def test_a_crashed_or_missing_scenario_has_no_features_and_fails_the_noise_mark():
    a = _answers()
    a["scenarios"]["s01"] = {"scenario": "s01", "error": "ValueError: boom", "features": [], "noise_sigma_block": None}
    del a["scenarios"]["s02"]
    s = rs.score(a, _truth(), w_um=W)
    assert s["marks"]["4"]["passed"] is False and set(s["marks"]["4"]["failing"]) == {"s01", "s02"}
    assert s["errors"] == {"s01": "ValueError: boom", "s02": "no answer"}


def test_the_rehearsal_bodies_are_registered_read_their_folders_from_the_config_and_share_the_analysis():
    e30, e36 = resolve_config(EXP / "E30_rehearsal_open.yaml"), resolve_config(EXP / "E36_rehearsal_sealed.yaml")
    assert e30["experiment"] == "E30" and e36["experiment"] == "E36" and {"E30", "E36"} <= set(EXPERIMENTS)
    for cfg in (e30, e36):
        assert cfg["reading"] == "tissue" and cfg["supports"] == [] and cfg["analysis"]["tau_s"] == 0.05
    for key in ("analysis", "estimator", "scene", "validate", "operator", "acoustics"):
        assert e30[key] == e36[key], key
    assert "truth" in e30["rehearsal"] and "truth" not in e36["rehearsal"]


def test_the_sealed_body_reads_no_truth_and_nothing_imports_the_generator():
    src = (ROOT / "experiments" / "bodies_rehearsal.py").read_text(encoding="utf-8")
    sealed = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "e36_rehearsal_sealed")
    assert "truth" not in ast.get_source_segment(src, sealed)
    for path in ("bodies_rehearsal.py", "rehearsal_score.py"):
        tree = ast.parse((ROOT / "experiments" / path).read_text(encoding="utf-8"))
        mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [m for m in mods if "rehearsal" in m and m != "rehearsal_score"], (path, mods)


def test_the_open_body_scores_what_it_analysed(tmp_path, monkeypatch):
    from experiments import bodies_rehearsal

    (tmp_path / "set").mkdir()
    (tmp_path / "truth.json").write_text(json.dumps(_truth()), encoding="utf-8")
    monkeypatch.setattr(bodies_rehearsal.ra, "analyse_set", lambda folder, cfg, timing=None, keep_going=False: _answers()["scenarios"])
    cfg = resolve_config(EXP / "E30_rehearsal_open.yaml")
    cfg["rehearsal"].update({"folder": str(tmp_path / "set"), "truth": str(tmp_path / "truth.json")})
    out = tmp_path / "run"
    out.mkdir()
    m = EXPERIMENTS["E30"](cfg, out, None)
    assert m["passed"] and m["claims"] == {} and m["supports"] == [] and m["marks"]["3"]["misses"] == 1
    assert json.loads((out / "answers.json").read_text())["scenarios"]["s01"]["noise_sigma_block"] == 1.05
    cfg36 = resolve_config(EXP / "E36_rehearsal_sealed.yaml")
    cfg36["rehearsal"]["folder"] = str(tmp_path / "set")
    out36 = tmp_path / "run36"
    out36.mkdir()
    m36 = EXPERIMENTS["E36"](cfg36, out36, None)
    assert m36["passed"] and "marks" not in m36 and (out36 / "answers.json").exists() and m36["n_scenarios"] == 3
