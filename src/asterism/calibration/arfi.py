"""The ARFI pilot ("guide star") loop under the intensity cap.

Under the time-averaged cap I_SPTA = I_ptp * push * rate, the product
I_ptp * push = cap / rate is conserved, so the displacement per push falls as
1/rate while the number of pushes grows as rate * T:

    rho_pilot ~ d_ARFI * sqrt(rate * T) ~ sqrt(T / rate)

i.e. fewer, larger pushes strictly dominate (C.2 eq. 2). The spec requires
this preference to EMERGE: the only fitted constant is kappa (displacement
per intensity-time), pinned once to the design row (10 us, 72/s -> 330 nm);
every other row of the C.2 table is then a prediction, and the aggregate
pilot SNR follows from the 8 nm clutter floor alone (78.6 vs 78.8 dB at the
design point; 92.7 vs 93.5 for the 300 us row).

Design review: a rank-1 solve of a pilot block gives a gain error
eps_K = sqrt(2M) / rho_pilot per patch, so the 1e-5 the clutter null
needs (docs/PLAN.md) takes ~124 dB per patch against 58.8 dB per patch at the
design point. E2 measures that gap; the leak projection is the other arm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import ARFI_DISPLACEMENT, ARFI_RATE, CLUTTER_FLOOR
from ..forward.primitives import Centroid
from ..units import Q_, Quantity, db_from_amplitude_ratio, quantities


@dataclass(frozen=True)
class PilotSchedule:
    push: Quantity            # [time]
    rate: Quantity            # [1/time]
    displacement: Quantity    # [length] per push
    n_events: int
    rho_pilot_db: float       # aggregate, one patch
    per_patch_db: float       # aggregate split over the isoplanatic patches
    n_patches: int
    jitter: float             # fractional timing jitter of the push train


@quantities(push="[time]", rate="1/[time]", integration="[time]", cap="[power]/[length]**2")
def schedule(push: Quantity, rate: Quantity, integration: Quantity, cap: Quantity,
             *, n_patches: int = 1, jitter: float = 0.1) -> PilotSchedule:
    """Pilot budget for ``integration`` seconds. ``cap`` only conserves I_ptp * push = cap / rate,
    so it drops out of the displacement once kappa is pinned to the design row."""
    d = (ARFI_DISPLACEMENT * (ARFI_RATE / rate).to("dimensionless").magnitude).to("nm")
    n = int(np.floor((rate * integration).to("dimensionless").magnitude))
    rho = float(db_from_amplitude_ratio((d / CLUTTER_FLOOR).to("dimensionless").magnitude)
                + db_from_amplitude_ratio(np.sqrt(max(n, 1))))
    return PilotSchedule(push=push.to("us"), rate=rate.to("1/s"), displacement=d, n_events=n,
                         rho_pilot_db=rho, per_patch_db=rho - float(db_from_amplitude_ratio(np.sqrt(max(n_patches, 1)))),
                         n_patches=int(n_patches), jitter=float(jitter))


def pilot_primitive(schedule: PilotSchedule, x: Quantity) -> Centroid:
    """The pilot as a p=1 primitive: a known displacement at a known position."""
    return Centroid(x.to("um"), complex(schedule.displacement.to("nm").magnitude), -1)


def inject(blocks: np.ndarray, schedule: PilotSchedule, positions_um, operator, rng: np.random.Generator,
           *, gains_per_block=None) -> tuple:
    """Add the pilot to alternate blocks of ``blocks`` (n_blocks, M, Q), cycling the pilot
    position over ``positions_um`` (the patch centres) and jittering the push train.

    Returns (blocks_with_pilot, on_mask, pilot_index_per_block). With ``gains_per_block``
    (iterable of (g_tx, g_rx) or None) the pilot goes through each block's own screen.
    """
    n = blocks.shape[0]
    out = blocks.copy()
    on = np.zeros(n, dtype=bool)
    on[1::2] = True
    which = np.full(n, -1)
    xs = np.atleast_1d(np.asarray(positions_um, dtype=float))
    k = 0
    for b in np.flatnonzero(on):
        if schedule.jitter > 0 and rng.uniform() < schedule.jitter:
            on[b] = False                       # a jittered push misses this block
            continue
        theta = pilot_primitive(schedule, Q_(float(xs[k % xs.size]), "um"))
        K = operator.K(theta)
        if gains_per_block is not None and gains_per_block[b] is not None:
            g_tx, g_rx = gains_per_block[b]
            K = (g_tx[:, None] * K) * g_rx[None, :]
        out[b] = out[b] + K
        which[b] = k % xs.size
        k += 1
    return out, on, which
