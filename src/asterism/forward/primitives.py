"""Scene primitives, all p=1: centroid, boundary (erf edge), extended blob.

Level ladder: level ell has amplitude gamma**ell. gamma is an INPUT with
provenance (data/derived/gamma_estimate.json): the appendix assumes 0.5;
volume scaling of the source term gives 0.125 (coherent) to 0.354
(incoherent). With ``amplitude_model: physical`` amplitudes are derived from
neuron density x active fraction x per-neuron displacement so that gamma
becomes an OUTPUT of the scene rather than an assumption
(:func:`physical_amplitudes`, :func:`implied_gamma`).

Positions carry an enforced minimum separation of 6 * w_measured. This is a
hard assertion, not a configuration option (invariant 2): a scene that
violates it is a p=2 scene, and testing p=2 is a capability Aster has
renounced (spec 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from .. import NotBuiltYet
from ..constants import MIN_SEPARATION_FACTOR, NEURON_DENSITY, SINGLE_NEURON_DISPLACEMENT
from ..units import Q_, Quantity, quantities


@dataclass(frozen=True)
class Centroid:
    x: Quantity
    amplitude: complex
    level: int


@dataclass(frozen=True)
class Boundary:
    """p(x) = A erf((x - x0) / (sqrt2 sigma)) + B.

    dp/dx0 is even; dp/dsigma and dp/dA are odd; only dp/dB couples to
    position, and it is removed by the spatial high-pass the clutter
    rejection already requires (C.3.1). The 0.32 um / 10.8 nm claims live here.
    """

    x0: Quantity
    sigma: Quantity
    A: complex
    B: complex
    level: int


@dataclass(frozen=True)
class Blob:
    """Finite-width structure; exists to exercise the split guard."""

    x: Quantity
    width: Quantity
    amplitude: complex
    level: int


Primitive = Union[Centroid, Boundary, Blob]


def position(p: Primitive) -> Quantity:
    return p.x0 if isinstance(p, Boundary) else p.x


def amplitude(p: Primitive) -> complex:
    return p.A if isinstance(p, Boundary) else p.amplitude


class SeparationViolation(AssertionError):
    """A generated scene contains two primitives closer than 6 w_measured."""


@dataclass(frozen=True)
class Scene:
    primitives: tuple
    w_measured: Quantity
    gamma: float | None          # None when amplitudes came from the physical model

    def __post_init__(self):
        assert_separation(self.positions(), self.w_measured)

    def positions(self) -> Quantity:
        return Q_(np.array([position(p).to("um").magnitude for p in self.primitives]), "um")

    def levels(self) -> np.ndarray:
        return np.array([p.level for p in self.primitives])

    def amplitudes(self) -> np.ndarray:
        return np.array([amplitude(p) for p in self.primitives])


def level_ladder(n_levels: int, gamma: float) -> np.ndarray:
    """Relative amplitude at each level: gamma**ell."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1]; got {gamma}")
    return gamma ** np.arange(n_levels)


@quantities(positions="[length]", w_measured="[length]")
def assert_separation(
    positions: Quantity, w_measured: Quantity, factor: float = MIN_SEPARATION_FACTOR
) -> None:
    """Invariant 2. Raises :class:`SeparationViolation`; never returns False."""
    x = np.sort(np.atleast_1d(positions.to("um").magnitude))
    if x.size < 2:
        return
    gaps = np.diff(x)
    w = w_measured.to("um").magnitude
    if np.any(gaps < factor * w):
        i = int(np.argmin(gaps))
        raise SeparationViolation(
            f"primitives at {x[i]:.1f} um and {x[i + 1]:.1f} um are {gaps[i]:.1f} um apart; "
            f"minimum is {factor} * w = {factor * w:.1f} um"
        )


@quantities(voxel_edge="[length]")
def physical_amplitudes(voxel_edge: Quantity, active_fraction: float, *, coherent: bool) -> Quantity:
    """Displacement of a cubic voxel from neuron density and per-neuron displacement.

    N_active = density * edge**3 * active_fraction. Coherent summation gives
    N * d1 (gamma = 1/8 per octave); incoherent gives sqrt(N) * d1 (gamma =
    1/2.83). Sanity: a ~1 mm voxel at 5% active, incoherent, gives ~10 nm,
    within 4 dB of the appendix 12 nm median and the in-vivo 6.7 nm.
    """
    d1 = (SINGLE_NEURON_DISPLACEMENT[0] + SINGLE_NEURON_DISPLACEMENT[1]) / 2
    n = (NEURON_DENSITY * voxel_edge**3).to("dimensionless").magnitude * active_fraction
    n = np.asarray(n, dtype=float)
    return (d1 * (n if coherent else np.sqrt(n))).to("nm")


def implied_gamma(amplitudes_per_octave) -> float:
    """Geometric-mean contrast decay between consecutive octaves."""
    a = np.abs(np.asarray(amplitudes_per_octave, dtype=float))
    if a.size < 2:
        raise ValueError("need at least two octaves")
    return float(np.exp(np.mean(np.diff(np.log(a)))))


def generate_scene(cfg: dict, w_measured: Quantity, rng: np.random.Generator) -> Scene:
    """Draw a scene per ``cfg["scene"]`` with the separation invariant enforced."""
    raise NotBuiltYet("forward.primitives.generate_scene", step=2)
