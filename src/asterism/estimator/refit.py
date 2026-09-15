"""Joint re-estimation of accepted features -- the amendment to Algorithm 1.

Algorithm 1 as written never revisits an accepted feature, so every fit is
biased by the sidelobes of every primitive not yet peeled and the bias is
left in the residual. At high SNR the strongest remaining feature is then
the residue of an already-peeled stronger primitive, re-detected a few
microns from its true position at tens of sigma while the noise floor sits
at 1 sigma. That is a bias ceiling, not a noise ceiling (spec 4.3).

After each acceptance: re-estimate all accepted amplitudes jointly by linear
least squares against the ORIGINAL data, then re-refine each position with
the others projected out. Early indication: gamma=0.5 at 72 dB, greedy 7 ->
refit 9 against an ideal of 10. (An ideal of 10 at 72 dB is consistent with
~6 dB/octave plus a gate, not with 12.04 -- E3 and E5 settle which.)

A SWITCH, default off (configs/base.yaml estimator.refit), so E5 reports
both branches and the appendix is corrected with evidence, not assertion.
"""

from __future__ import annotations

from .. import NotBuiltYet


def joint_refit(Y_original, thetas: list, operator, whitener, sigma: float) -> tuple:
    """Returns (refined thetas, residual of the ORIGINAL data after subtracting all)."""
    raise NotBuiltYet("estimator.refit.joint_refit", step=4)
