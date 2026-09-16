"""The claim ledger (spec 7).

Each quantitative claim in Appendix C and D is a row; each row resolves to a
run hash under results/ or to ``unsupported``. This is the artefact that
keeps specification-derived prediction and measured result mechanically
distinct.

Two refusals are built in:

* A claim with ``requires_gamma`` cannot resolve while
  data/derived/gamma_estimate.json has no ``measured_from_spectrum`` value.
  It resolves to ``unsupported (gamma unmeasured)`` and the ledger prints
  the floor as a function of gamma instead of a scalar.
* A run supports a claim only if its metrics.json lists the claim id under
  ``supports``. Nothing resolves by proximity of numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..metrics.discovery import db_per_octave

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


CLAIMS = (
    Claim("C1-w-patch", "C.1", "w_2way at 2 MHz, NA 0.30", 654, "um", "E1"),
    Claim("C2-arfi-rho-pilot", "C.2", "aggregate pilot SNR, 10 us / 72 per s / 600 s", 78.8, "dB", "E2"),
    Claim("C2-residue-removed", "C.2", "sqrt(N) averaging restored by the pilot loop", 0.0, "dB dev", "E2"),
    Claim("C3-parity-zero-cost", "C.3.1", "unknown width/contrast cost on edge position", 0.0, "dB", "E3"),
    Claim("C3-eps-cal-p1", "C.3.3", "eps_cal needed for 5 um at p=1", 1.9e-3, "", "E2"),
    Claim("C3-octave-rate", "C.3", "aggregate SNR per octave at gamma 0.5, p=1", 12.04, "dB", "E3", True),
    Claim("C4-boundary-precision", "C.4", "boundary position precision, 10 mm border", 0.32, "um", "E3"),
    Claim("C4-centroid-precision", "C.4", "isolated-source centroid precision", 1.57, "um", "E3"),
    Claim("C4-discovery-floor", "C.4", "recursion discovery floor, ell=4, patch", 41, "um", "E3", True),
    Claim("D1-null-cost-patch", "D.1", "clutter null cost, 20x20 mm patch", 0.238, "dB", "E2"),
    Claim("D2-helmet-2mhz-w", "D.2", "w at 2 MHz, NA 0.85", 231, "um", "E1"),
    Claim("D2-helmet-2mhz-floor", "D.2", "discovery floor, helmet 2 MHz", 6.2, "um", "E3", True),
    Claim("D2-helmet-3mhz-floor", "D.2", "discovery floor, helmet 3 MHz", 4.1, "um", "E3", True),
    Claim("D2-helmet-1mhz-floor", "D.2", "discovery floor, helmet 1 MHz deep", 11.7, "um", "E3", True),
    Claim("E7-rank1", "E.7", "point source rank-1 through phase screen", 1e-16, "s2/s1", "E0"),
    Claim("E7-phase-dilution", "E.7", "incoherent channel-phase dilution at 128x128", 42.1, "dB", "E0"),
    Claim("E8-floor3-deformation", "E.8", "non-rigid deformation floor", 7.0, "um", "E7"),
    Claim("S4-refit-gain", "spec 4.3", "refit recovers depth: 7 -> 9 at 72 dB, gamma 0.5", 9, "levels", "E5"),
    Claim("S5-false-feature-rate", "spec 5", "false-feature rate at the operating gate", 0.0, "per scene", "E6"),
)


def load_gamma(path: Path = GAMMA_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _runs(results_root: Path) -> tuple:
    """(supports, refutes): claim id -> run hashes listing it under ``supports`` / ``refutes``.
    Runs whose metrics carry ``violation_allowed`` (E8) are ignored entirely."""
    sup: dict = {}
    ref: dict = {}
    for m in sorted(results_root.glob("*/metrics.json")):
        try:
            metrics = json.loads(m.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if metrics.get("violation_allowed"):
            continue
        for cid in metrics.get("supports", []):
            sup.setdefault(cid, []).append(m.parent.name)
        for cid in metrics.get("refutes", []):
            ref.setdefault(cid, []).append(m.parent.name)
    return sup, ref


def resolve(claim: Claim, results_root: Path, gamma: dict | None = None) -> str:
    gamma = gamma if gamma is not None else load_gamma()
    sup, ref = _runs(results_root)
    refuted = ref.get(claim.id, [])
    if claim.requires_gamma and gamma.get("measured_from_spectrum") is None:
        lo, hi = gamma["range"]["coherent"], gamma["range"]["incoherent"]
        tail = f"; refuted at the assumed gamma by {', '.join(refuted)}" if refuted else ""
        return (f"unsupported (gamma unmeasured; {db_per_octave(lo):.1f}-{db_per_octave(hi):.1f} "
                f"dB/octave over gamma {lo}-{hi}; assumed {gamma['assumed_in_appendix']}{tail})")
    hashes = sup.get(claim.id, [])
    if hashes:
        return ", ".join(hashes)
    if refuted:
        return f"refuted ({', '.join(refuted)})"
    return "unsupported"


def ledger(results_root: Path = Path("results")) -> list:
    g = load_gamma()
    return [(c, resolve(c, results_root, g)) for c in CLAIMS]


def render(results_root: Path = Path("results")) -> str:
    rows = ["| id | section | claim | quoted | exp | resolves to |", "|---|---|---|---|---|---|"]
    for c, r in ledger(results_root):
        rows.append(f"| {c.id} | {c.section} | {c.statement} | {c.value} {c.unit} | {c.experiment} | {r} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(render())
