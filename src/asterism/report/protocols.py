"""Pass marks of the laboratory protocols, read from the simulation runs they come from.

docs/protocols/ holds three protocols for measurements this repository cannot make (a skull in
the path, a driven target in a phantom, a stimulus-locked recording in vivo). Their pass marks
are fixed before any recording exists, and each is a number a simulation produced. So that a
protocol never carries a number someone typed, docs/protocols/marks.yaml names for each mark
the simulation config, the place of the number in that run's metrics.json, and the rule that
turns the number into a bound; this module reads the number from the NEWEST run of the config
(``report.tables.pick``: superseded runs are ignored) and prints the mark with it.

Four things can happen to a mark, and they are kept apart:

``ok``          the run exists and the number was read
``pending``     no run of that config exists yet, or the row is a place kept for a run whose
                metrics are not yet known (``path: null``)
``fixed``       the mark is set by a rule or a regulation, not by a run (``value`` and ``basis``)
``superseded``  the row names the run it was written against and that run is listed in
                results/SUPERSEDED.yaml: the number the protocol was written with no longer
                stands, so the mark FAILS until someone reads the replacement and renames it
``error``       the path, or a guard on what the path means, no longer holds in the newest run

A path is a list: a string is a key, an integer an index, and a mapping selects the ONE element
of a list that contains it (``{kind: layered, thickness_mm: 2.5}``; nested mappings match
nested, so ``{axes: {calibration.arm: pilot}}`` works and a key with dots in it is one key).

    python -m asterism.report.protocols [--results results] [--marks docs/protocols/marks.yaml]

exits 1 if any mark is superseded or an error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from . import claims, tables

ROOT = Path(__file__).resolve().parents[3]
MARKS = ROOT / "docs" / "protocols" / "marks.yaml"
OK, PENDING, FIXED, SUPERSEDED, ERROR = "ok", "pending", "fixed", "superseded", "error"
RULES = ("at_most", "at_least", "within", "within_factor", "compare")
REDUCERS = {"max": max, "min": min, "mean": lambda v: float(np.mean(v))}


class MarkError(ValueError):
    """A mark that cannot be read exactly as written."""


def load_marks(path: Path = MARKS) -> list:
    with open(path, encoding="utf-8") as f:
        return list(yaml.safe_load(f)["marks"])


# ---- reading a number out of metrics -----------------------------------------------------------

def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _matches(obj, selector) -> bool:
    if isinstance(selector, dict):
        return isinstance(obj, dict) and all(k in obj and _matches(obj[k], v) for k, v in selector.items())
    if _is_number(obj) and _is_number(selector):
        return abs(float(obj) - float(selector)) <= 1e-9 * max(1.0, abs(float(selector)))
    return obj == selector


def lookup(metrics, path: list):
    """The value at ``path`` in ``metrics``; MarkError if any step is missing or not unique."""
    here, walked = metrics, "metrics"
    for step in path:
        if isinstance(step, dict):
            if not isinstance(here, list):
                raise MarkError(f"{walked} is not a list; cannot select {step}")
            found = [e for e in here if _matches(e, step)]
            if len(found) != 1:
                raise MarkError(f"{walked}: {'no element' if not found else f'{len(found)} elements'} match {step}")
            here = found[0]
        elif isinstance(step, bool) or not isinstance(step, (int, str)):
            raise MarkError(f"a path step is a key, an index or a selector; got {step!r}")
        elif isinstance(step, int):
            if not isinstance(here, list) or not -len(here) <= step < len(here):
                raise MarkError(f"{walked} has no index {step}")
            here = here[step]
        else:
            if isinstance(here, list):
                raise MarkError(f"{walked} is a list; {step!r} is a key (use an index or a selector)")
            if not isinstance(here, dict) or step not in here:
                raise MarkError(f"{walked} has no key {step!r}")
            here = here[step]
        walked += f"[{step!r}]" if not isinstance(step, dict) else f"[{step}]"
    return here


def _numbers(value) -> list:
    if isinstance(value, dict):
        value = list(value.values())
    flat = np.asarray(value, dtype=float).ravel()
    return [float(v) for v in flat if np.isfinite(v)]


def _number(mark: dict, metrics: dict) -> float:
    for guard in mark.get("guards", []):
        got = lookup(metrics, guard["path"])
        if not _matches(got, guard["equals"]):
            raise MarkError(f"guard: {guard['path']} is {got!r}, the mark was written for {guard['equals']!r}")
    value = lookup(metrics, mark["path"])
    if "reduce" in mark:
        if mark["reduce"] not in REDUCERS:
            raise MarkError(f"reduce must be one of {sorted(REDUCERS)}; got {mark['reduce']!r}")
        numbers = _numbers(value)
        if not numbers:
            raise MarkError(f"nothing finite to reduce at {mark['path']}")
        value = REDUCERS[mark["reduce"]](numbers)
    if not _is_number(value) or not np.isfinite(value):
        raise MarkError(f"{mark['path']} is {value!r}, not a finite number")
    return float(value) * float(mark.get("scale", 1.0))


# ---- from a number to a bound ------------------------------------------------------------------

def bound(rule: dict, number: float) -> str:
    """What a measurement must satisfy, written out with the number in it."""
    kind = rule.get("kind")
    if kind in ("at_most", "at_least"):
        limit = number * float(rule.get("scale", 1.0)) + float(rule.get("add", 0.0))
        return f"{'at most' if kind == 'at_most' else 'at least'} {limit:.4g}"
    if kind == "within":
        half = float(rule["tolerance"]) if "tolerance" in rule else abs(number) * float(rule["relative"])
        return f"{number - half:.4g} to {number + half:.4g}"
    if kind == "within_factor":
        lo, hi = sorted((number / float(rule["factor"]), number * float(rule["factor"])))
        return f"{lo:.4g} to {hi:.4g}"
    if kind == "compare":
        return "reported beside the simulated value; no bound"
    raise MarkError(f"rule kind must be one of {RULES}; got {kind!r}")


# ---- resolving ---------------------------------------------------------------------------------

def resolve(mark: dict, results: Path = Path("results")) -> dict:
    """One mark against a results root: its status, the number, the run it was read from and
    the bound the rule makes of it."""
    out = {"id": mark["id"], "protocol": mark["protocol"], "what": mark["what"], "unit": mark.get("unit", ""),
           "config": mark.get("config"), "status": PENDING, "number": None, "run": None, "bound": "", "note": ""}
    if "value" in mark:
        number = float(mark["value"])
        return {**out, "status": FIXED, "number": number, "bound": bound(mark["rule"], number), "note": mark.get("basis", "")}
    results = Path(results)
    gone = claims.superseded(results)
    written = None if mark.get("run") is None else str(mark["run"])
    if written in gone:
        by = gone[written].get("by")
        return {**out, "status": SUPERSEDED,
                "note": f"written against `{written}`, superseded by {('`' + str(by) + '`') if by else 'nothing'} "
                        f"({gone[written].get('why', '')}): read the replacement and rewrite the mark"}
    found = tables.pick(results, mark["config"])
    if found is None:
        return {**out, "note": f"no run of {mark['config']} yet"}
    run, metrics = found
    out["run"] = run
    if mark.get("path") is None:
        return {**out, "note": f"a run of {mark['config']} exists (`{run}`): give the mark its metric path"}
    try:
        number = _number(mark, metrics)
        text = bound(mark["rule"], number)
    except MarkError as err:
        return {**out, "status": ERROR, "note": str(err)}
    note = f"written against `{written}`; the newest run is `{run}`" if written and written != run else ""
    return {**out, "status": OK, "number": number, "bound": text, "note": note}


def render(marks: list | None = None, results: Path = Path("results")) -> str:
    """Every mark with its number, as a markdown table, and the notes under it."""
    marks = load_marks() if marks is None else marks
    rows = [resolve(m, results) for m in marks]
    out = ["| mark | what is compared | from | simulated | pass mark | status |", "|---|---|---|---|---|---|"]
    for r in rows:
        source = "rule" if r["status"] == FIXED else f"{r['config']}" + (f" `{r['run']}`" if r["run"] else "")
        unit = f" {r['unit']}" if r["unit"] else ""
        number = "" if r["number"] is None else f"{r['number']:.4g}{unit}"
        mark = f"{r['bound']}{unit}" if r["bound"] and not r["bound"].startswith("reported") else r["bound"]
        out.append(f"| {r['id']} | {r['what']} | {source} | {number} | {mark} | {r['status']} |")
    notes = [f"- {r['id']}: {r['note']}" for r in rows if r["note"] and r["status"] != FIXED]
    counts = {s: sum(r["status"] == s for r in rows) for s in (OK, FIXED, PENDING, SUPERSEDED, ERROR)}
    out += ["", ", ".join(f"{n} {s}" for s, n in counts.items() if n)]
    return "\n".join(out + ([""] + notes if notes else []))


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve the pass marks of docs/protocols against results/.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--marks", default=str(MARKS))
    args = parser.parse_args(argv)
    marks = load_marks(Path(args.marks))
    print(render(marks, Path(args.results)))
    return 1 if any(resolve(m, Path(args.results))["status"] in (SUPERSEDED, ERROR) for m in marks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
