"""epsilon_cal: the calibration residue as a controllable relative error.

C.3.3: d_floor = w (z eps_cal / kappa_p)**(1/p). Reaching 5 um needs
eps_cal = 1.9e-3 at p=1 versus 1.0e-5 at p=2. The harness exposes eps_cal
as a knob so that requirement is TESTED as a dependency rather than trusted
as a derivation. E3 found it binds through the clutter NULL, not the signal
model: a 1.9e-3 screen error leaks clutter at ~4x the level-0 source.

The gain solve has a gauge (c * g_tx, g_rx / c) that leaves every K and the
null unchanged, so the residue is measured gauge-invariantly on the model
matrix itself: ||K_hat - K||_F / ||K||_F on a reference primitive per patch.
"""

from __future__ import annotations

import numpy as np

from ..forward.primitives import Centroid
from ..units import Q_, Quantity, quantities


def perturb_operator(K_true: np.ndarray, eps_cal: float, rng: np.random.Generator) -> np.ndarray:
    """K_hat = K_true * (1 + eps_cal * e), e ~ CN(0, 1) per entry."""
    e = (rng.normal(size=K_true.shape) + 1j * rng.normal(size=K_true.shape)) / np.sqrt(2.0)
    return K_true * (1 + eps_cal * e)


def perturb_gains(g: np.ndarray, eps_cal: float, rng: np.random.Generator) -> np.ndarray:
    """Per-element gains off by (1 + eps e), e ~ CN(0, 1) -- the estimator's screen."""
    e = (rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape)) / np.sqrt(2.0)
    return g * (1 + eps_cal * e)


@quantities(w="[length]")
def d_floor(w: Quantity, eps_cal: float, z: float, kappa_p: float, p: int = 1) -> Quantity:
    """C.3.3 calibration floor."""
    return (w * (z * eps_cal / kappa_p) ** (1.0 / p)).to("um")


def model_residue(op_hat, op_true, x_um: float) -> float:
    """Gauge-invariant ||K_hat - K||_F / ||K||_F for a unit centroid at ``x_um``."""
    theta = Centroid(Q_(float(x_um), "um"), 1.0 + 0j, 0)
    K, Kh = op_true.K(theta), op_hat.K(theta)
    return float(np.linalg.norm(Kh - K) / np.linalg.norm(K))


def per_patch_residue(op_hat, op_true, tiling) -> np.ndarray:
    """(P,) model residue at every patch centre; its rms is the achieved eps_cal."""
    xs = np.asarray(tiling.centres.to("um").magnitude)[:, 0]
    return np.array([model_residue(op_hat, op_true, x) for x in xs])


def achieved_eps_cal(op_hat, op_true, tiling) -> float:
    r = per_patch_residue(op_hat, op_true, tiling)
    return float(np.sqrt(np.mean(r**2)))
