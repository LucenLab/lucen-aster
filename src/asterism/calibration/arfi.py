"""The ARFI pilot ("guide star") loop under the intensity cap.

Under the time-averaged cap I_SPTA = I_ptp * push * rate, the product
d_ARFI * rate is conserved, so

    rho_pilot  ~  d_ARFI * sqrt(rate * T)  =  (cap / rate) * sqrt(rate * T)  ~  sqrt(T / rate)

i.e. fewer, larger pushes strictly dominate (C.2 eq. 2). The spec requires
this preference to EMERGE from the model, not be asserted: the model here
is displacement-per-(intensity x push) with the cap as a constraint, and E2
checks that the sqrt(T/R) law falls out.

Design point: 10 us pushes at ~72/s, 330 nm, 78.8 dB aggregate over 600 s,
split across 100 isoplanatic patches (still -53 dB per patch). The
300 us / 10 um row reaches 93.5 dB but extrapolates three decades to 12 nm.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import NotBuiltYet
from ..units import Quantity, quantities


@dataclass(frozen=True)
class PilotSchedule:
    push: Quantity            # [time]
    rate: Quantity            # [1/time]
    displacement: Quantity    # [length]
    n_events: int
    rho_pilot_db: float


@quantities(push="[time]", rate="1/[time]", integration="[time]", cap="[power]/[length]**2")
def schedule(push: Quantity, rate: Quantity, integration: Quantity, cap: Quantity) -> PilotSchedule:
    raise NotBuiltYet("calibration.arfi.schedule", step=4)


def inject(Y_blocks, schedule: PilotSchedule, tiling, operator, rng):
    """Add pilot displacements to the block sequence, steered over patches."""
    raise NotBuiltYet("calibration.arfi.inject", step=4)
