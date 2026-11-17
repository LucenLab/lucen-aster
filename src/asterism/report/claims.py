"""The claim ledger (spec 7).

Each quantitative claim in Appendix C and D is a row; each row resolves to a
run hash under results/ or to ``unsupported``. This is the artefact that
keeps specification-derived prediction and measured result mechanically
distinct.

Three refusals are built in:

* A claim with ``requires_gamma`` cannot resolve while
  data/derived/gamma_estimate.json has no ``measured_from_spectrum`` value.
  It resolves to ``unsupported (gamma unmeasured)`` and the ledger prints
  the floor as a function of gamma instead of a scalar.
* A run supports a claim only if its metrics.json lists the claim id under
  ``supports``. Nothing resolves by proximity of numbers.
* A run listed in results/SUPERSEDED.yaml is ignored. Results are write-once, so a run that
  a later run replaces stays on disk; that file is where the replacement is recorded.

A run may also judge a claim and decline a verdict (S4 without a depth gap): the claim sits in
its ``claims`` but in neither list, and the ledger says so.

A claim of kind ``input`` is a number the harness takes in rather than tests (the biological
cap is one; a deformation amplitude is another): it never resolves to a run.

Two readings, two columns. A run's metrics may carry ``reading``: absent or ``as_written`` is
the appendix as the harness first modelled it (a displacement is a source strength on a
uniformly reflecting sheet, the clutter lies in a modelled null); ``tissue`` is a run under the
working assumptions of docs/ASSUMPTIONS.md (speckle, a height over an extent, a learned null).
Each reading resolves from its own runs only, so a tissue run can never move a verdict as
written, and a claim no tissue run has named reads ``not judged under this reading``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..metrics.discovery import db_per_octave

SUPERSEDED_FILE = "SUPERSEDED.yaml"
READINGS = ("as_written", "tissue")
NOT_JUDGED = "not judged under this reading"

GAMMA_FILE = Path(__file__).resolve().parents[3] / "data" / "derived" / "gamma_estimate.json"


@dataclass(frozen=True)
class Claim:
    id: str
    section: str
    statement: str
    value: float
    unit: str
    experiment: str
    requires_gamma: bool = False
    kind: str = "claim"           # claim: judged by a run | input: taken in, never judged


CLAIMS = (
    Claim("C1-w-patch", "C.1", "w_2way at 2 MHz, NA 0.30", 654, "um", "E1"),
    Claim("C2-arfi-rho-pilot", "C.2", "aggregate pilot SNR, 10 us / 72 per s / 600 s", 78.8, "dB", "E2"),
    Claim("C2-residue-removed", "C.2", "sqrt(N) averaging restored by the pilot loop", 0.0, "dB dev", "E2"),
    Claim("C3-parity-zero-cost", "C.3.1", "unknown width/contrast cost on edge position", 0.0, "dB", "E9"),
    Claim("C3-eps-cal-p1", "C.3.3", "eps_cal needed for 5 um at p=1", 1.9e-3, "", "E9"),
    Claim("C3-octave-rate", "C.3", "aggregate SNR per octave at gamma 0.5, p=1", 12.04, "dB", "E3", True),
    Claim("C4-boundary-precision", "C.4", "boundary position precision, 10 mm border", 0.32, "um", "E3"),
    Claim("C4-centroid-precision", "C.4", "isolated-source centroid precision", 1.57, "um", "E9"),
    Claim("C4-discovery-floor", "C.4", "recursion discovery floor, ell=4, patch", 41, "um", "E3", True),
    Claim("D1-null-cost-patch", "D.1", "clutter null cost, 20x20 mm patch", 0.238, "dB", "E14"),
    Claim("D2-helmet-2mhz-w", "D.2", "w at 2 MHz, NA 0.85", 231, "um", "E1"),
    Claim("D2-helmet-2mhz-floor", "D.2", "discovery floor, helmet 2 MHz", 6.2, "um", "E3", True),
    Claim("D2-helmet-3mhz-floor", "D.2", "discovery floor, helmet 3 MHz", 4.1, "um", "E3", True),
    Claim("D2-helmet-1mhz-floor", "D.2", "discovery floor, helmet 1 MHz deep", 11.7, "um", "E3", True),
    Claim("E7-rank1", "E.7", "point source rank-1 through phase screen", 1e-16, "s2/s1", "E0"),
    Claim("E7-phase-dilution", "E.7", "incoherent channel-phase dilution at 128x128", 42.1, "dB", "E0"),
    Claim("E8-floor3-deformation", "E.8", "non-rigid deformation floor", 7.0, "um", "E7", kind="input"),
    Claim("S4-refit-gain", "spec 4.3", "refit recovers depth: 7 -> 9 at 72 dB, gamma 0.5", 9, "levels", "E5"),
    Claim("S5-false-feature-rate", "spec 5", "false-feature rate at the operating gate", 0.0, "per scene", "E6"),
)


def load_gamma(path: Path = GAMMA_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def superseded(results_root: Path) -> dict:
    """{run hash: {"by": hash or None, "why": text}} from results/SUPERSEDED.yaml (empty if absent)."""
    path = Path(results_root) / SUPERSEDED_FILE
    if not path.exists():
        return {}
    return {str(k): (v or {}) for k, v in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items()}


def _check_reading(reading: str) -> str:
    if reading not in READINGS:
        raise ValueError(f"reading must be one of {READINGS}; got {reading!r}")
    return reading


def _runs(results_root: Path, reading: str = "as_written") -> tuple:
    """(supports, refutes, judged): claim id -> run hashes listing it under ``supports`` /
    ``refutes``, and those whose ``claims`` carry it under neither (judged, no verdict).
    Only runs of ``reading`` count (a run without the key is ``as_written``). Runs whose metrics
    carry ``violation_allowed`` (E8, the scorecard) and superseded runs are ignored entirely."""
    _check_reading(reading)
    sup: dict = {}
    ref: dict = {}
    judged: dict = {}
    gone = superseded(results_root)
    for m in sorted(Path(results_root).glob("*/metrics.json")):
        if m.parent.name in gone:
            continue
        try:
            metrics = json.loads(m.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if metrics.get("violation_allowed"):
            continue
        if str(metrics.get("reading", "as_written")) != reading:
            continue
        for cid in metrics.get("supports", []):
            sup.setdefault(cid, []).append(m.parent.name)
        for cid in metrics.get("refutes", []):
            ref.setdefault(cid, []).append(m.parent.name)
        for cid in metrics.get("claims", {}):
            if cid not in metrics.get("supports", []) and cid not in metrics.get("refutes", []):
                judged.setdefault(cid, []).append(m.parent.name)
    return sup, ref, judged


def resolve(claim: Claim, results_root: Path, gamma: dict | None = None, reading: str = "as_written") -> str:
    _check_reading(reading)
    if claim.kind == "input":
        return "input (taken in, not tested by the harness)"
    gamma = gamma if gamma is not None else load_gamma()
    sup, ref, judged = _runs(results_root, reading)
    refuted = ref.get(claim.id, [])
    hashes = sup.get(claim.id, [])
    if reading != "as_written" and not (hashes or refuted or judged.get(claim.id)):
        return NOT_JUDGED
    if claim.requires_gamma and gamma.get("measured_from_spectrum") is None:
        lo, hi = gamma["range"]["coherent"], gamma["range"]["incoherent"]
        tail = f"; agrees at the assumed gamma in {', '.join(hashes)}" if hashes else ""
        tail += f"; refuted at the assumed gamma by {', '.join(refuted)}" if refuted else ""
        return (f"unsupported (gamma unmeasured; {db_per_octave(lo):.1f}-{db_per_octave(hi):.1f} "
                f"dB/octave over gamma {lo}-{hi}; assumed {gamma['assumed_in_appendix']}{tail})")
    if hashes:
        return ", ".join(hashes)
    if refuted:
        return f"refuted ({', '.join(refuted)})"
    if judged.get(claim.id):
        return f"unsupported (judged without a verdict in {', '.join(judged[claim.id])}; the reason is in its metrics)"
    return "unsupported"


def ledger(results_root: Path = Path("results"), reading: str = "as_written") -> list:
    g = load_gamma()
    return [(c, resolve(c, results_root, g, reading)) for c in CLAIMS]


def render(results_root: Path = Path("results")) -> str:
    rows = ["| id | section | claim | quoted | exp | resolves to | under the tissue reading |", "|---|---|---|---|---|---|---|"]
    for (c, r), (_, t) in zip(ledger(results_root), ledger(results_root, "tissue")):
        rows.append(f"| {c.id} | {c.section} | {c.statement} | {c.value} {c.unit} | {c.experiment} | {r} | {t} |")
    gone = superseded(results_root)
    if gone:
        rows += ["", "Superseded runs (kept on disk, ignored above):"]
        rows += [f"- `{h}` -> {('`' + str(v['by']) + '`') if v.get('by') else 'no replacement'}: {v.get('why', '')}"
                 for h, v in sorted(gone.items())]
    return "\n".join(rows)


if __name__ == "__main__":
    print(render())
