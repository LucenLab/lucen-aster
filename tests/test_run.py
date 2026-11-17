"""experiments/run.py: the reading tag reaches metrics.json, and no existing config has drifted
from the run the ledger holds for it."""

import json
from pathlib import Path

import pytest
import yaml

from asterism.report import claims
from experiments import run
from experiments.registry import _hashable, resolve_config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FROZEN_SINCE = (0, 4, 0)       # runs from this version on: no key they were made from may move


def _body(cfg, outdir, rng):
    return {"passed": True, "claims": {}, "supports": [], "refutes": []}


def _config(tmp_path, **extra):
    path = tmp_path / "fake.yaml"
    path.write_text(yaml.safe_dump({"experiment": "FAKE", "name": "fake", "run": {"seeds": 1}, **extra}), encoding="utf-8")
    return str(path)


def test_a_config_with_a_reading_tags_its_metrics_and_one_without_does_not(tmp_path, monkeypatch):
    monkeypatch.setitem(run.EXPERIMENTS, "FAKE", _body)
    root = tmp_path / "results"
    assert run.main([_config(tmp_path), "--root", str(root)]) == 0
    assert run.main([_config(tmp_path, reading="tissue"), "--root", str(root)]) == 0
    by_reading = {}
    for m in root.glob("*/metrics.json"):
        metrics = json.loads(m.read_text(encoding="utf-8"))
        by_reading[metrics.get("reading")] = metrics
    assert set(by_reading) == {None, "tissue"}
    assert "reading" not in by_reading[None]                  # an existing config's metrics keep their keys


def test_an_unknown_reading_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(run.EXPERIMENTS, "FAKE", _body)
    root = tmp_path / "results"
    assert run.main([_config(tmp_path, reading="generous"), "--root", str(root)]) == 1
    assert "unknown reading" in capsys.readouterr().err and not list(root.glob("*"))


def _newest_runs() -> dict:
    """{config name: (version, hash)} of the newest run of each config that has not been superseded."""
    from asterism.report.tables import _version

    gone, best = claims.superseded(RESULTS), {}
    for m in sorted(RESULTS.glob("*/metrics.json")):
        if m.parent.name in gone:
            continue
        name = json.loads(m.read_text(encoding="utf-8")).get("name")
        key = (_version(m.parent), m.parent.name)
        if name and (name not in best or key > best[name]):
            best[name] = key
    return best


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


@pytest.mark.parametrize("name,key", sorted(_newest_runs().items()))
def test_no_key_of_a_config_has_moved_since_its_newest_run(name, key):
    """New work arrives through new configs and new keys. Every key a result was made from must
    still resolve to the same value, or that result no longer says what its config says. (A key
    added since, with a default that changes nothing, is what the scorecard checks.)"""
    path = ROOT / "configs" / "experiments" / f"{name}.yaml"
    if not path.exists():
        pytest.skip(f"{name}: no config of that name any more")
    if key[0] < FROZEN_SINCE:
        pytest.skip(f"{name}: its newest run is {'.'.join(map(str, key[0]))}; base.yaml was tidied before {FROZEN_SINCE}")
    stored = _flat(yaml.safe_load((RESULTS / key[1] / "config.yaml").read_text(encoding="utf-8")))
    now = _flat(yaml.safe_load(yaml.safe_dump(_hashable(resolve_config(path)), sort_keys=True)))
    moved = {k: (v, now.get(k, "<removed>")) for k, v in stored.items() if now.get(k, "<removed>") != v}
    assert not moved, f"{name} has changed since {key[1]}: {moved}"
