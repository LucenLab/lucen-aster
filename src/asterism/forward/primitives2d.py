"""Scene primitives on a patch: stage 1 of the 2-D harness is the centroid only.

Everything follows :mod:`asterism.forward.primitives`: a level ladder with amplitude
gamma**ell (gamma an input with provenance), the 12 nm median at level 0, and an enforced
minimum separation of 6 * w with w the LOCAL measured two-way width. In a plane the
separation is the Euclidean distance between two primitives against the larger of their two
local widths, and the local width is the largest full width at half maximum over four
lateral directions through the point (forward/psf2d), tabulated on a lattice of offsets
across the patch and interpolated bilinearly.

The rule bites harder than on a line. A 20 x 20 mm patch at w ~ 1.3 mm with a 2 w margin
leaves a 14.8 mm square for centres 7.6 mm apart: five primitives (four corners and the
centre), not the six a 60 mm line holds. Positions are drawn by random sequential placement
and redrawn from scratch when a draw jams, so the number of random numbers a scene consumes
varies with the seed; it is still a function of the seed alone.

Edges and blobs in the plane are stage 2 (docs/design/two_d_design.md, section 8): they need a
definition before they need code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import DISPLACEMENT_MEDIAN, MIN_SEPARATION_FACTOR
from ..units import Q_, Quantity, quantities
from .primitives import SeparationViolation, implied_gamma, level_ladder, physical_amplitudes


@dataclass(frozen=True)
class Centroid2D:
    x: Quantity
    y: Quantity
    amplitude: complex
    level: int


def position(p: Centroid2D) -> Quantity:
    """(2,) [length]: the lateral position (x, y)."""
    return Q_(np.array([p.x.to("um").magnitude, p.y.to("um").magnitude], dtype=float), "um")


@dataclass(frozen=True)
class WProfile2D:
    """Measured two-way width on a lattice of lateral offsets, for the local-w rule."""

    offsets_x: Quantity     # (P,) [length], increasing
    offsets_y: Quantity     # (R,) [length], increasing
    w: Quantity             # (R, P) [length]

    def __post_init__(self):
        shape = (np.asarray(self.offsets_y.magnitude).size, np.asarray(self.offsets_x.magnitude).size)
        if np.asarray(self.w.magnitude).shape != shape:
            raise ValueError(f"w must have shape (len(offsets_y), len(offsets_x)) = {shape}")

    @classmethod
    def constant(cls, w: Quantity) -> "WProfile2D":
        return cls(Q_([0.0], "um"), Q_([0.0], "um"), Q_([[float(w.to("um").magnitude)]], "um"))

    def at_um(self, x_um, y_um) -> np.ndarray:
        """Bilinear interpolation on bare um, clamped at the lattice ends (the inner loop of
        scene placement: no pint)."""
        xo = np.asarray(self.offsets_x.to("um").magnitude, dtype=float)
        yo = np.asarray(self.offsets_y.to("um").magnitude, dtype=float)
        wo = np.asarray(self.w.to("um").magnitude, dtype=float)
        x = np.clip(np.asarray(x_um, dtype=float), xo[0], xo[-1])
        y = np.clip(np.asarray(y_um, dtype=float), yo[0], yo[-1])

        def cell(v, o):
            if o.size == 1:
                return np.zeros(np.shape(v), dtype=int), np.zeros(np.shape(v))
            i = np.clip(np.searchsorted(o, v, side="right") - 1, 0, o.size - 2)
            return i, (v - o[i]) / (o[i + 1] - o[i])

        i, tx = cell(x, xo)
        j, ty = cell(y, yo)
        i1 = np.minimum(i + 1, xo.size - 1)
        j1 = np.minimum(j + 1, yo.size - 1)
        return ((1 - ty) * ((1 - tx) * wo[j, i] + tx * wo[j, i1])
                + ty * ((1 - tx) * wo[j1, i] + tx * wo[j1, i1]))

    def at(self, points: Quantity) -> Quantity:
        """Local w at (..., 2) lateral positions."""
        p = np.asarray(points.to("um").magnitude, dtype=float)
        return Q_(self.at_um(p[..., 0], p[..., 1]), "um")

    @property
    def worst(self) -> Quantity:
        return Q_(float(np.max(self.w.to("um").magnitude)), "um")


@quantities(positions="[length]", w_measured="[length]")
def assert_separation(positions: Quantity, w_measured: Quantity, factor: float = MIN_SEPARATION_FACTOR,
                      *, w_profile: WProfile2D | None = None) -> None:
    """Invariant 2 in the plane: |r_i - r_j| >= factor * max(w(r_i), w(r_j)) for every pair.
    Raises :class:`asterism.forward.primitives.SeparationViolation`; never returns False."""
    p = np.asarray(positions.to("um").magnitude, dtype=float).reshape(-1, 2)
    if p.shape[0] < 2:
        return
    prof = w_profile or WProfile2D.constant(w_measured)
    w = prof.at_um(p[:, 0], p[:, 1])
    dist = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
    required = factor * np.maximum(w[:, None], w[None, :])
    bad = np.triu(dist < required, k=1)
    if np.any(bad):
        i, j = np.argwhere(bad)[0]
        raise SeparationViolation(
            f"primitives at ({p[i, 0]:.1f}, {p[i, 1]:.1f}) um and ({p[j, 0]:.1f}, {p[j, 1]:.1f}) um are "
            f"{dist[i, j]:.1f} um apart; minimum is {factor} * w_local = {required[i, j]:.1f} um"
        )


@dataclass(frozen=True)
class Scene2D:
    primitives: tuple
    w_measured: Quantity
    gamma: float | None                        # None when amplitudes came from the physical model
    w_profile: WProfile2D | None = None        # local w; constant w_measured when None
    separation_factor: float = MIN_SEPARATION_FACTOR

    def __post_init__(self):
        if self.separation_factor < MIN_SEPARATION_FACTOR:
            raise ValueError(f"separation factor {self.separation_factor} < {MIN_SEPARATION_FACTOR}: "
                             "the fenced violation (E8) is not carried to two dimensions")
        assert_separation(self.positions(), self.w_measured, factor=self.separation_factor,
                          w_profile=self.w_profile)

    def positions(self) -> Quantity:
        """(K, 2) [length]."""
        if not self.primitives:
            return Q_(np.zeros((0, 2)), "um")
        return Q_(np.stack([position(p).magnitude for p in self.primitives], axis=0), "um")

    def levels(self) -> np.ndarray:
        return np.array([p.level for p in self.primitives], dtype=int)

    def amplitudes(self) -> np.ndarray:
        return np.array([p.amplitude for p in self.primitives])

    def kinds(self) -> list:
        return ["centroid" for _ in self.primitives]

    def local_w(self) -> Quantity:
        prof = self.w_profile or WProfile2D.constant(self.w_measured)
        return prof.at(self.positions())

    def min_gap_local_w(self) -> float:
        """Smallest pairwise distance in units of the larger local w; inf for < 2 primitives."""
        p = self.positions().to("um").magnitude
        if p.shape[0] < 2:
            return float("inf")
        w = self.local_w().to("um").magnitude
        dist = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        ratio = dist / np.maximum(w[:, None], w[None, :])
        return float(np.min(ratio[np.triu_indices(p.shape[0], k=1)]))

    @property
    def implied_gamma(self) -> float | None:
        lv, amp = self.levels(), np.abs(self.amplitudes())
        if lv.size < 2:
            return None
        return implied_gamma(amp[np.argsort(lv)])


PLACE_RESTARTS = 4000        # whole-scene redraws before the patch is declared too small
PLACE_TRIES = 64             # candidate positions per primitive per redraw


def _place(n: int, half_x: float, half_y: float, margin: float, factor: float, prof: WProfile2D,
           rng: np.random.Generator) -> np.ndarray:
    """(n, 2) positions by random sequential placement: each primitive takes the first of
    ``PLACE_TRIES`` uniform candidates that keeps the margin and every pairwise gap; a jammed
    draw restarts the scene. Raises if the patch cannot hold ``n`` primitives."""
    for _ in range(PLACE_RESTARTS):
        pts = np.empty((n, 2))
        ws = np.empty(n)
        for i in range(n):
            cand = rng.uniform(-1.0, 1.0, size=(PLACE_TRIES, 2)) * np.array([half_x, half_y])
            w = prof.at_um(cand[:, 0], cand[:, 1])
            ok = (np.abs(cand[:, 0]) <= half_x - margin * w) & (np.abs(cand[:, 1]) <= half_y - margin * w)
            if i:
                dist = np.hypot(cand[:, None, 0] - pts[None, :i, 0], cand[:, None, 1] - pts[None, :i, 1])
                ok &= np.all(dist >= factor * np.maximum(w[:, None], ws[None, :i]), axis=1)
            if not ok.any():
                break
            k = int(np.argmax(ok))
            pts[i], ws[i] = cand[k], w[k]
        else:
            return pts
    raise ValueError(
        f"a {2 * half_x / 1000:.1f} x {2 * half_y / 1000:.1f} mm patch did not hold {n} primitives at "
        f"{factor} w_local separation and a {margin} w margin in {PLACE_RESTARTS} draws"
    )


def generate_scene(cfg: dict, w_measured: Quantity, rng: np.random.Generator,
                   *, w_profile: WProfile2D | None = None) -> Scene2D:
    """Draw a scene per ``cfg["scene"]`` with the separation invariant enforced.

    The patch is ``roi_mm`` x ``roi_y_mm`` (``roi_y_mm`` defaults to ``roi_mm``), centred on
    the axis. Draw order is fixed as in 1-D (positions, level permutation, kinds, phases) so a
    seed reproduces the scene bitwise. Amplitudes are in nm: level 0 is the 12 nm median.
    """
    sc = cfg["scene"]
    n = int(sc.get("n_levels", 0))
    kinds = [str(k) for k in sc.get("kinds", ["centroid"])]
    if kinds != ["centroid"]:
        raise NotImplementedError(f"scene.kinds {kinds}: two-dimensional scenes hold centroids only (stage 1)")
    if bool(sc.get("allow_violation", False)):
        raise NotImplementedError("scene.allow_violation (E8) is not carried to two dimensions")
    half_x = 1000.0 * float(sc.get("roi_mm", 20.0)) / 2
    half_y = 1000.0 * float(sc.get("roi_y_mm", sc.get("roi_mm", 20.0))) / 2
    margin = float(sc.get("margin_w", 2.0))
    prof = w_profile or WProfile2D.constant(w_measured)

    model = str(sc.get("amplitude_model", "ladder"))
    gamma = float(sc.get("gamma", 0.5)) if model == "ladder" else None
    a0 = float(DISPLACEMENT_MEDIAN.to("nm").magnitude)
    if n == 0:
        return Scene2D((), w_measured, gamma, prof)

    xy = _place(n, half_x, half_y, margin, MIN_SEPARATION_FACTOR, prof, rng)
    levels = rng.permutation(n)
    rng.integers(0, len(kinds), size=n)                 # the kind draw of the 1-D order, kept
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

    prims = tuple(Centroid2D(Q_(float(xy[i, 0]), "um"), Q_(float(xy[i, 1]), "um"),
                             complex(mags[int(levels[i])] * np.exp(1j * phase[i])), int(levels[i]))
                  for i in range(n))
    return Scene2D(prims, w_measured, gamma, prof)
