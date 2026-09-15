"""Normalised matched filter, evidence map, gate z_gate.

Evidence at position x is |<K_nulled(x) / ||K_nulled(x)||, r>| / sigma: the
matched-filter output SNR of the residual against a unit-norm nulled model.
"Strongest isolated" is the highest evidence whose neighbourhood within 3w
holds no comparable peak; what happens when a peak is the residue of an
already-peeled primitive is the split guard's problem (spec 4.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity


@dataclass(frozen=True)
class Candidate:
    x: Quantity
    evidence: float          # matched-filter SNR (amplitude ratio, not dB)
    kind: str                # "centroid" | "boundary" | "blob"


def evidence_map(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float, kind: str) -> np.ndarray:
    raise NotBuiltYet("estimator.detect.evidence_map", step=2)


def strongest_isolated(evidence: dict, grid: Quantity, w: Quantity, kinds) -> Candidate:
    raise NotBuiltYet("estimator.detect.strongest_isolated", step=2)


def residual_snr_db(r: np.ndarray, operator, whitener, grid: Quantity, sigma: float) -> float:
    """Peak evidence over the grid, in amplitude dB. Compared against gate_z_db."""
    raise NotBuiltYet("estimator.detect.residual_snr_db", step=2)
