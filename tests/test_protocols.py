"""Pass marks of the laboratory protocols (docs/protocols/marks.yaml): a mark is a number read
from the newest run of the simulation config it names, never a number typed into a document.
A mark whose run has not been made is `pending`; a mark written against a run that has since
been superseded fails, because the number it was read from no longer stands."""

import json
import re
from pathlib import Path

import pytest
import yaml

from asterism.report import protocols as p

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs" / "protocols"


def _run(root: Path, name: str, config: str, metrics: dict, version: str = "0.4.0") -> None:
    (root / name).mkdir()
    (root / name / "metrics.json").write_text(json.dumps({"name": config, **metrics}), encoding="utf-8")
    (root / name / "env.txt").write_text(f"python 3.12\nasterism {version}\n", encoding="utf-8")


METRICS = {"groups": [{"kind": "layered", "thickness_mm": 2.5, "patch_mm": [0.2, 1.0], "eps": {"mean": [0.014, 0.07]}},
                      {"kind": "layered", "thickness_mm": 4.0, "patch_mm": [0.2, 1.0], "eps": {"mean": [0.016, 0.08]}},
                      {"kind": "slab", "thickness_mm": 2.5, "patch_mm": [0.2, 1.0], "eps": {"mean": [0.005, 0.03]}}],
           "rows": [{"axes": {"a.b": 1, "arm": "pilot"}, "x": 3.0}, {"axes": {"a.b": 2, "arm": "pilot"}, "x": 4.0}],
           "per_level": {"0": 0.8, "1": 1.2, "2": 1.0}, "bars": [0.0019, 0.02]}
MARK = {"id": "P10-M1", "protocol": "P10", "what": "gain error per mm", "unit": "per mm", "config": "E13_fake",
        "path": ["groups", {"kind": "layered", "thickness_mm": 2.5}, "eps", "mean", 1],
        "rule": {"kind": "within_factor", "factor": 2.0}}


# ---- reading a number out of metrics ---------------------------------------------------------

def test_lookup_walks_keys_indices_and_selectors():
    assert p.lookup(METRICS, ["bars", 0]) == 0.0019
    assert p.lookup(METRICS, ["bars", -1]) == 0.02
    assert p.lookup(METRICS, ["groups", {"kind": "slab"}, "eps", "mean", 1]) == 0.03
    assert p.lookup(METRICS, ["groups", {"kind": "layered", "thickness_mm": 4}, "eps", "mean", 0]) == 0.016   # 4 == 4.0
    assert p.lookup(METRICS, ["rows", {"axes": {"a.b": 2}}, "x"]) == 4.0          # a key with a dot is one key
    assert p.lookup(METRICS, ["per_level", "1"]) == 1.2


@pytest.mark.parametrize("path,needle", [
    (["groups", {"kind": "layered"}, "eps"], "2 elements"),                        # ambiguous
    (["groups", {"kind": "rough"}, "eps"], "no element"),
    (["groups", "kind"], "a list"),
    (["nothing"], "no key"),
    (["bars", 7], "index"),
    (["bars", {"kind": "x"}], "no element"),
])
def test_lookup_refuses_what_it_cannot_find_exactly(path, needle):
    with pytest.raises(p.MarkError, match=needle):
        p.lookup(METRICS, path)


def test_bounds_follow_the_rule():
    assert p.bound({"kind": "within_factor", "factor": 2.0}, 0.07) == "0.035 to 0.14"
    assert p.bound({"kind": "at_most"}, 0.0184) == "at most 0.0184"
    assert p.bound({"kind": "at_most", "scale": 1.5}, 1.2) == "at most 1.8"
    assert p.bound({"kind": "at_least", "add": -0.075}, 0.975) == "at least 0.9"
    assert p.bound({"kind": "within", "tolerance": 1.0}, -0.04) == "-1.04 to 0.96"
    assert p.bound({"kind": "within", "relative": 0.05}, 1000.0) == "950 to 1050"
    assert "no bound" in p.bound({"kind": "compare"}, 3.0)
    with pytest.raises(p.MarkError, match="rule"):
        p.bound({"kind": "roughly"}, 1.0)


# ---- resolving a mark against a results folder -----------------------------------------------

def test_a_mark_resolves_against_a_results_folder(tmp_path):
    _run(tmp_path, "aaa", "E13_fake", METRICS)
    out = p.resolve(MARK, tmp_path)
    assert out["status"] == p.OK and out["run"] == "aaa" and out["number"] == 0.07
    assert out["bound"] == "0.035 to 0.14"
    text = p.render([MARK], tmp_path)
    assert "P10-M1" in text and "`aaa`" in text and "0.07" in text and "0.035 to 0.14" in text
    assert p.main(["--marks", str(_marks_file(tmp_path, [MARK])), "--results", str(tmp_path)]) == 0


def test_the_newest_run_of_the_config_is_the_one_read(tmp_path):
    _run(tmp_path, "aaa", "E13_fake", METRICS, "0.4.0")
    newer = json.loads(json.dumps(METRICS))
    newer["groups"][0]["eps"]["mean"][1] = 0.09
    _run(tmp_path, "bbb", "E13_fake", newer, "0.5.0")
    out = p.resolve({**MARK, "run": "aaa"}, tmp_path)
    assert out["status"] == p.OK and out["run"] == "bbb" and out["number"] == 0.09
    assert "aaa" in out["note"]                                                    # it says the mark was written against another run


def test_a_mark_whose_run_is_missing_is_pending(tmp_path):
    out = p.resolve(MARK, tmp_path)
    assert out["status"] == p.PENDING and out["number"] is None and out["run"] is None
    assert "pending" in p.render([MARK], tmp_path)
    assert p.main(["--marks", str(_marks_file(tmp_path, [MARK])), "--results", str(tmp_path)]) == 0
    _run(tmp_path, "aaa", "E13_fake", METRICS)
    placeholder = {**MARK, "path": None}                                           # a place kept for a run that has landed since
    out = p.resolve(placeholder, tmp_path)
    assert out["status"] == p.PENDING and out["run"] == "aaa" and "path" in out["note"]


def test_a_mark_that_points_at_a_superseded_run_fails(tmp_path):
    _run(tmp_path, "aaa", "E13_fake", METRICS, "0.4.0")
    _run(tmp_path, "bbb", "E13_fake", METRICS, "0.5.0")
    (tmp_path / "SUPERSEDED.yaml").write_text('aaa: { by: bbb, why: "rerun" }\n', encoding="utf-8")
    mark = {**MARK, "run": "aaa"}
    out = p.resolve(mark, tmp_path)
    assert out["status"] == p.SUPERSEDED and "bbb" in out["note"] and out["number"] is None
    assert p.main(["--marks", str(_marks_file(tmp_path, [mark])), "--results", str(tmp_path)]) == 1
    # the same row once it names the replacement, or no run at all, reads the replacement
    assert p.resolve({**MARK, "run": "bbb"}, tmp_path)["status"] == p.OK
    assert p.resolve(MARK, tmp_path)["run"] == "bbb"
    # superseded with nothing in its place: still a failure, not `pending`
    (tmp_path / "SUPERSEDED.yaml").write_text('aaa: { by: null, why: "wrong" }\nbbb: { by: null, why: "wrong" }\n', encoding="utf-8")
    assert p.resolve(mark, tmp_path)["status"] == p.SUPERSEDED
    assert p.resolve(MARK, tmp_path)["status"] == p.PENDING


def test_a_path_or_a_guard_that_no_longer_holds_is_an_error_not_a_number(tmp_path):
    _run(tmp_path, "aaa", "E13_fake", METRICS)
    bad = p.resolve({**MARK, "path": ["groups", {"kind": "layered", "thickness_mm": 6.5}, "eps", "mean", 1]}, tmp_path)
    assert bad["status"] == p.ERROR and bad["number"] is None and "no element" in bad["note"]
    guarded = {**MARK, "guards": [{"path": ["groups", {"kind": "layered", "thickness_mm": 2.5}, "patch_mm", 1], "equals": 1.0}]}
    assert p.resolve(guarded, tmp_path)["status"] == p.OK
    guarded["guards"][0]["equals"] = 2.0                                           # index 1 no longer means 1 mm
    out = p.resolve(guarded, tmp_path)
    assert out["status"] == p.ERROR and "guard" in out["note"]
    assert p.main(["--marks", str(_marks_file(tmp_path, [guarded])), "--results", str(tmp_path)]) == 1


def test_reduce_scale_and_fixed_marks(tmp_path):
    _run(tmp_path, "aaa", "E13_fake", METRICS)
    worst = {**MARK, "path": ["per_level"], "reduce": "max", "rule": {"kind": "at_most", "scale": 1.5}}
    out = p.resolve(worst, tmp_path)
    assert out["number"] == 1.2 and out["bound"] == "at most 1.8"
    assert p.resolve({**worst, "reduce": "min"}, tmp_path)["number"] == 0.8
    scaled = p.resolve({**MARK, "scale": 10.0, "rule": {"kind": "compare"}}, tmp_path)
    assert scaled["number"] == pytest.approx(0.7)
    fixed = {"id": "P12-M9", "protocol": "P12", "what": "mechanical index", "unit": "", "value": 1.9,
             "basis": "FDA guidance 2023, section 5.2.8", "rule": {"kind": "at_most"}}
    out = p.resolve(fixed, tmp_path)
    assert out["status"] == p.FIXED and out["number"] == 1.9 and out["bound"] == "at most 1.9" and out["run"] is None


def _marks_file(tmp_path: Path, marks: list) -> Path:
    path = tmp_path / "marks.yaml"
    path.write_text(yaml.safe_dump({"marks": marks}), encoding="utf-8")
    return path


# ---- the committed marks ----------------------------------------------------------------------

def test_every_committed_mark_is_well_formed():
    marks = p.load_marks()
    ids = [m["id"] for m in marks]
    assert len(ids) == len(set(ids)) and len(ids) >= 20
    for m in marks:
        assert re.fullmatch(r"P1[012]-M\d+", m["id"]) and m["id"].startswith(m["protocol"]), m["id"]
        assert len(m["what"]) > 15 and m["rule"]["kind"] in p.RULES, m["id"]
        if "value" in m:
            assert len(m["basis"]) > 15 and "config" not in m, m["id"]            # fixed by a rule, not by a run
        else:
            assert (ROOT / "configs" / "experiments" / f"{m['config']}.yaml").exists() or m.get("expected"), m["id"]
            assert "path" in m, m["id"]


def test_committed_marks_resolve_against_the_committed_results():
    """No committed mark may be an error or point at a superseded run. If this fails after a run
    was superseded, read the replacement's number, decide whether the protocol's mark still
    stands, and write the replacement's hash into docs/protocols/marks.yaml."""
    resolved = [p.resolve(m, RESULTS) for m in p.load_marks()]
    bad = [(r["id"], r["status"], r["note"]) for r in resolved if r["status"] in (p.ERROR, p.SUPERSEDED)]
    assert not bad, bad
    by_status = {s: sum(r["status"] == s for r in resolved) for s in (p.OK, p.PENDING, p.FIXED)}
    assert by_status[p.OK] >= 15 and by_status[p.PENDING] >= 3 and by_status[p.FIXED] >= 3
    for r in resolved:
        if r["status"] == p.OK:
            assert r["run"] and r["bound"], r["id"]


def test_documents_and_marks_name_each_other():
    """Every mark is cited in its protocol, and a protocol cites no mark that does not exist."""
    ids = {m["id"]: m["protocol"] for m in p.load_marks()}
    cited = {}
    for name in ("P10_skull_in_path.md", "P11_driven_target.md", "P12_in_vivo.md"):
        text = (DOCS / name).read_text(encoding="utf-8")
        for section in ("The claim it can refute", "Apparatus and settings", "Schedule", "Controls", "What to record",
                        "The analysis", "Pass marks", "Stop and fallback rules", "What a pass and a fail would mean"):
            assert f"## {section}" in text or re.search(rf"## \d+\. {re.escape(section)}", text), (name, section)
        for found in re.findall(r"P1[012]-M\d+", text):
            cited.setdefault(found, set()).add(name[:3])
    assert set(cited) <= set(ids), sorted(set(cited) - set(ids))
    missing = [i for i, proto in ids.items() if proto not in cited.get(i, set())]
    assert not missing, missing
    assert (DOCS / "README.md").exists()
