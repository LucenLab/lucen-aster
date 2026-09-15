"""One-broadened-source vs two-source rejection (Algorithm 1 line 7).

The failure mode this guards against is CLEAN-style false splitting: the
residue of an already-peeled primitive, or a blob wider than w, gets
re-detected as a second source a few microns from the first. The test asks
whether one broadened p=1 source explains the local residual at least as
well as the two-source hypothesis; if it does, the candidate is not a new
primitive and the peel stops -- there is nothing genuinely new above the
gate. A switch, so E5 can report both branches.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import NotBuiltYet


@dataclass(frozen=True)
class GuardVerdict:
    accept: bool
    llr: float          # log-likelihood ratio, two-source minus one-broadened
    reason: str


def check(r, fit, operator, whitener, sigma: float, w) -> GuardVerdict:
    raise NotBuiltYet("estimator.split_guard.check", step=4)
