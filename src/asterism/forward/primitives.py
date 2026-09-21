"""Scene primitives, all p=1: centroid, boundary (erf edge), extended blob.

Level ladder: level ell has amplitude gamma**ell. gamma is an INPUT with
provenance (data/derived/gamma_estimate.json): the appendix assumes 0.5;
volume scaling of the source term gives 0.125 (coherent) to 0.354
(incoherent). With ``amplitude_model: physical`` amplitudes are derived from
neuron density x active fraction x per-neuron displacement so that gamma
becomes an OUTPUT of the scene rather than an assumption
(:func:`physical_amplitudes`, :func:`implied_gamma`, ``Scene.implied_gamma``).

Positions carry an enforced minimum separation of 6 * w, where w is the
LOCAL measured two-way width (E1's off-axis profile: 1084 um on-axis,
2020 um at 30 mm). This is a hard assertion, not a configuration option
(invariant 2): a scene that violates it is a p=2 scene, and testing p=2 is a
capability Aster has renounced (spec 0). The single fenced exception is E8:
``scene.allow_violation`` lets :func:`generate_scene` use a smaller factor,
the :class:`Scene` records ``violation_allowed``, and report/claims.py refuses
any such run. :func:`assert_separation` itself never relaxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from ..constants import DISPLACEMENT_MEDIAN, MIN_SEPARATION_FACTOR, NEURON_DENSITY, SINGLE_NEURON_DISPLACEMENT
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
KINDS = {"centroid": Centroid, "boundary": Boundary, "blob": Blob}


def kind_of(p: Primitive) -> str:
    return {Centroid: "centroid", Boundary: "boundary", Blob: "blob"}[type(p)]


def position(p: Primitive) -> Quantity:
    return p.x0 if isinstance(p, Boundary) else p.x


def amplitude(p: Primitive) -> complex:
    return p.A if isinstance(p, Boundary) else p.amplitude


def with_amplitude(p: Primitive, A: complex) -> Primitive:
    import dataclasses
    return dataclasses.replace(p, A=complex(A)) if isinstance(p, Boundary) else dataclasses.replace(p, amplitude=complex(A))


def width_of(p: Primitive):
    """The template width Quantity for blob / boundary, None for a centroid."""
    return p.sigma if isinstance(p, Boundary) else (p.width if isinstance(p, Blob) else None)


class SeparationViolation(AssertionError):
    """A generated scene contains two primitives closer than 6 w (local)."""


@dataclass(frozen=True)
class WProfile:
    """Measured two-way width versus lateral offset (E1), for the local-w rule."""

    offsets: Quantity     # (P,) [length], increasing
    w: Quantity           # (P,) [length]

    def __post_init__(self):
        if np.asarray(self.offsets.magnitude).size != np.asarray(self.w.magnitude).size:
            raise ValueError("offsets and w must have the same length")

    @classmethod
    def constant(cls, w: Quantity) -> "WProfile":
        return cls(Q_([0.0], "um"), Q_([w.to("um").magnitude], "um"))

    def at(self, x: Quantity) -> Quantity:
        """Linear interpolation, clamped at the ends."""
        xo = np.asarray(self.offsets.to("um").magnitude, dtype=float)
        wo = np.asarray(self.w.to("um").magnitude, dtype=float)
        order = np.argsort(xo)
        return Q_(np.interp(np.asarray(x.to("um").magnitude, dtype=float), xo[order], wo[order]), "um")

    @property
    def worst(self) -> Quantity:
        return Q_(float(np.max(self.w.to("um").magnitude)), "um")


@dataclass(frozen=True)
class Scene:
    primitives: tuple
    w_measured: Quantity
    gamma: float | None                        # None when amplitudes came from the physical model
    w_profile: WProfile | None = None          # local w; constant w_measured when None
    separation_factor: float = MIN_SEPARATION_FACTOR
    violation_allowed: bool = False            # E8 only; report/claims.py refuses such runs

    def __post_init__(self):
        if self.separation_factor < MIN_SEPARATION_FACTOR and not self.violation_allowed:
            raise ValueError(
                f"separation factor {self.separation_factor} < {MIN_SEPARATION_FACTOR} requires "
                "violation_allowed=True (E8 only)"
            )
        assert_separation(self.positions(), self.w_measured, factor=self.separation_factor,
                          w_profile=self.w_profile)

    def positions(self) -> Quantity:
        return Q_(np.array([position(p).to("um").magnitude for p in self.primitives]), "um")

    def levels(self) -> np.ndarray:
        return np.array([p.level for p in self.primitives], dtype=int)

    def amplitudes(self) -> np.ndarray:
        return np.array([amplitude(p) for p in self.primitives])

    def kinds(self) -> list:
        return [kind_of(p) for p in self.primitives]

    def local_w(self) -> Quantity:
        prof = self.w_profile or WProfile.constant(self.w_measured)
        return prof.at(self.positions())

    def min_gap_local_w(self) -> float:
        """Smallest pairwise gap in units of the larger local w; inf for < 2 primitives."""
        x = self.positions().to("um").magnitude
        if x.size < 2:
            return float("inf")
        order = np.argsort(x)
        w = self.local_w().to("um").magnitude[order]
        gaps = np.diff(x[order])
        return float(np.min(gaps / np.maximum(w[:-1], w[1:])))

    @property
    def implied_gamma(self) -> float | None:
        """Geometric-mean contrast decay across the realised levels (None for < 2 levels)."""
        lv, amp = self.levels(), np.abs(self.amplitudes())
        if lv.size < 2:
            return None
        order = np.argsort(lv)
        return implied_gamma(amp[order])


def level_ladder(n_levels: int, gamma: float) -> np.ndarray:
    """Relative amplitude at each level: gamma**ell."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1]; got {gamma}")
    return gamma ** np.arange(n_levels)


@quantities(positions="[length]", w_measured="[length]")
def assert_separation(
    positions: Quantity,
    w_measured: Quantity,
    factor: float = MIN_SEPARATION_FACTOR,
    *,
    w_profile: WProfile | None = None,
) -> None:
    """Invariant 2 with the local-w rule: gap(i, j) >= factor * max(w(x_i), w(x_j)).
    Raises :class:`SeparationViolation`; never returns False. ``w_profile`` None means
    the constant ``w_measured``."""
    x = np.sort(np.atleast_1d(np.asarray(positions.to("um").magnitude, dtype=float)))
    if x.size < 2:
        return
    prof = w_profile or WProfile.constant(w_measured)
    w = prof.at(Q_(x, "um")).to("um").magnitude
    gaps = np.diff(x)
    required = factor * np.maximum(w[:-1], w[1:])
    bad = gaps < required
    if np.any(bad):
        i = int(np.argmax(gaps / required < 1.0))
        raise SeparationViolation(
            f"primitives at {x[i]:.1f} um and {x[i + 1]:.1f} um are {gaps[i]:.1f} um apart; "
            f"minimum is {factor} * w_local = {required[i]:.1f} um"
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


def _place(n: int, x_lo: float, x_hi: float, margin: float, factor: float,
           w_at, rng: np.random.Generator, tries: int = 200) -> np.ndarray:
    """Sequential placement with local-w gaps: tight positions from the left, then a
    sorted random surplus distributes the slack; verified and redrawn if the growing
    off-axis w breaks a gap. Raises if the ROI cannot hold ``n`` primitives."""
    lo = x_lo + margin * w_at(x_lo)
    hi = x_hi - margin * w_at(x_hi)
    tight = np.empty(n)
    tight[0] = lo
    for i in range(1, n):
        # gap must satisfy g >= factor * max(w(t_{i-1}), w(t_{i-1} + g)); w grows off-axis, iterate
        g = factor * w_at(tight[i - 1])
        for _ in range(8):
            g = factor * max(w_at(tight[i - 1]), w_at(tight[i - 1] + g))
        tight[i] = tight[i - 1] + g
    slack = hi - tight[-1]
    if slack < 0:
        raise ValueError(
            f"ROI [{x_lo / 1000:.1f}, {x_hi / 1000:.1f}] mm cannot hold {n} primitives at "
            f"{factor} w_local separation; needs {(tight[-1] - lo + 2 * margin * w_at(lo)) / 1000:.1f} mm"
        )
    for _ in range(tries):
        x = tight + np.sort(rng.uniform(0.0, slack, size=n))
        w = np.array([w_at(v) for v in x])
        if n < 2 or np.all(np.diff(x) >= factor * np.maximum(w[:-1], w[1:])):
            return x
    raise RuntimeError("could not place primitives with the local-w rule after retries")


def generate_scene(cfg: dict, w_measured: Quantity, rng: np.random.Generator,
                   *, w_profile: WProfile | None = None) -> Scene:
    """Draw a scene per ``cfg["scene"]`` with the separation invariant enforced.

    Draw order is fixed (positions, level permutation, kinds, phases) so a seed
    reproduces the scene bitwise. Amplitudes are in nm: level 0 is the 12 nm
    median; the operator's equal-energy convention makes the nm nominal for
    edges and blobs.
    """
    sc = cfg["scene"]
    n = int(sc.get("n_levels", 0))
    kinds = [str(k) for k in sc.get("kinds", ["centroid"])]
    for k in kinds:
        if k not in KINDS:
            raise ValueError(f"unknown primitive kind {k!r}")
    roi = 1000.0 * float(sc.get("roi_mm", 60.0))
    margin = float(sc.get("margin_w", 2.0))
    allow = bool(sc.get("allow_violation", False))
    factor = float(sc.get("separation_w", MIN_SEPARATION_FACTOR)) if allow else MIN_SEPARATION_FACTOR
    prof = w_profile or WProfile.constant(w_measured)

    def w_at(x_um: float) -> float:
        return float(prof.at(Q_(x_um, "um")).to("um").magnitude)

    model = str(sc.get("amplitude_model", "ladder"))
    gamma = float(sc.get("gamma", 0.5)) if model == "ladder" else None
    a0 = float(DISPLACEMENT_MEDIAN.to("nm").magnitude)

    if n == 0:
        return Scene((), w_measured, gamma, prof, factor, allow)

    x = _place(n, -roi / 2, roi / 2, margin, factor, w_at, rng)
    levels = rng.permutation(n)
    kind_draw = [kinds[int(i)] for i in rng.integers(0, len(kinds), size=n)]
    phase = rng.uniform(0.0, 2 * np.pi, size=n)

    if model == "ladder":
        mags = a0 * level_ladder(n, gamma)
    elif model == "physical":
        ph = sc.get("physical", {})
        w_um = float(w_measured.to("um").magnitude)
        edges = Q_([w_um / 2.0**ell for ell in range(n)], "um")
        mags = np.asarray(physical_amplitudes(edges, float(ph.get("active_fraction", 0.05)),
                                              coherent=bool(ph.get("coherent", False))).magnitude)
    else:
        raise ValueError(f"unknown amplitude_model {model!r}")

    prims = []
    for i in range(n):
        lv = int(levels[i])
        A = complex(mags[lv] * np.exp(1j * phase[i]))
        pos = Q_(float(x[i]), "um")
        k = kind_draw[i]
        if k == "centroid":
            prims.append(Centroid(pos, A, lv))
        elif k == "blob":
            prims.append(Blob(pos, Q_(float(sc.get("blob_width_um", 300.0)), "um"), A, lv))
        else:
            prims.append(Boundary(pos, Q_(float(sc.get("boundary_sigma_um", 50.0)), "um"), A,
                                  complex(sc.get("boundary_dc", 0.0)), lv))
    return Scene(tuple(prims), w_measured, gamma, prof, factor, allow)
