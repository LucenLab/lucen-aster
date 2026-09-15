"""epsilon_cal: the calibration residue as a controllable relative error.

C.3.3: d_floor = w (z eps_cal / kappa_p)**(1/p). Reaching 5 um needs
eps_cal = 1.9e-3 at p=1 versus 1.0e-5 at p=2. The harness exposes eps_cal
as a knob so that requirement is TESTED as a dependency (E2, E3 sweep over
{0, 1.9e-3, 1e-2}) rather than trusted as a derivation. Preliminary evidence
says it is not the binding term at the depths of interest.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet
from ..units import Quantity, quantities


def perturb_operator(K_true: np.ndarray, eps_cal: float, rng: np.random.Generator) -> np.ndarray:
    """K_hat = K_true * (1 + eps_cal * e), e ~ CN(0, 1) per element."""
    raise NotBuiltYet("calibration.residual.perturb_operator", step=4)


@quantities(w="[length]")
def d_floor(w: Quantity, eps_cal: float, z: float, kappa_p: float, p: int = 1) -> Quantity:
    """C.3.3 calibration floor."""
    return (w * (z * eps_cal / kappa_p) ** (1.0 / p)).to("um")


def per_patch_residue(K_hat, K_true, tiling) -> np.ndarray:
    raise NotBuiltYet("calibration.residual.per_patch_residue", step=4)
