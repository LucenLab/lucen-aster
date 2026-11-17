"""Aperture layouts.

Positions are always (M, 3) quantities even though the first form of the
harness is lateral-1D (spec 9): elements sit on the x axis at z = 0 and look
toward +z. Keeping three coordinates means the steering code needs no special
case when the 2D-lateral milestone arrives.

The spec expected the sidelobe floor of a 128-element random sparse aperture
near -12 dB beyond 3w (E1 measures -30.5 dB at the patch, -17 dB for one draw
at 32 elements), and spec 5 argues that number governs peel depth more tightly than
SNR does -- so :func:`random_sparse` takes an explicit rng and the layout seed
is part of every config hash.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..units import Q_, Quantity, quantities


@dataclass(frozen=True)
class Aperture:
    positions: Quantity      # (M, 3), [length]
    normals: np.ndarray      # (M, 3), unit vectors, dimensionless
    kind: str

    def __post_init__(self):
        p = self.positions
        if not isinstance(p, Quantity) or not p.check("[length]"):
            raise TypeError("Aperture.positions must be a [length] Quantity of shape (M, 3)")
        if p.magnitude.ndim != 2 or p.magnitude.shape[1] != 3:
            raise ValueError(f"positions must be (M, 3); got {p.magnitude.shape}")
        if self.normals.shape != p.magnitude.shape:
            raise ValueError("normals must match positions in shape")

    @property
    def n_elements(self) -> int:
        return int(self.positions.magnitude.shape[0])

    @property
    def extent(self) -> Quantity:
        x = self.positions[:, 0]
        return (x.max() - x.min()).to("mm")


def _planar(x_um: np.ndarray, kind: str) -> Aperture:
    m = x_um.shape[0]
    pos = np.zeros((m, 3))
    pos[:, 0] = x_um
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (m, 1))
    return Aperture(positions=Q_(pos, "um"), normals=normals, kind=kind)


@quantities(pitch="[length]", extent="[length]")
def filled(pitch: Quantity, extent: Quantity) -> Aperture:
    """Regular line array of pitch ``pitch`` spanning ``extent``, centred on 0."""
    n = int(np.floor((extent / pitch).to("dimensionless").magnitude)) + 1
    x = (np.arange(n) - (n - 1) / 2) * pitch.to("um").magnitude
    return _planar(x, "filled")


@quantities(extent="[length]")
def random_sparse(n_elements: int, extent: Quantity, rng: np.random.Generator) -> Aperture:
    """``n_elements`` positions drawn uniformly over ``extent``, centred on 0, sorted."""
    half = extent.to("um").magnitude / 2
    x = np.sort(rng.uniform(-half, half, size=n_elements))
    return _planar(x, "random_sparse")


@quantities(extent="[length]", lam="[length]", focal_depth="[length]")
def optimised_sparse(
    n_elements: int,
    extent: Quantity,
    rng: np.random.Generator,
    *,
    lam: Quantity,
    focal_depth: Quantity,
    na: float,
    draws: int = 64,
    sidelobe_target_db: float | None = None,
) -> Aperture:
    """Best sidelobe floor beyond 3w among ``draws`` random sparse layouts (spec 2.2).

    Honest and deterministic: no gradient tricks, just the best of N draws from
    the same rng stream, scored by :func:`asterism.forward.psf.measure_psf`.
    Stops early if ``sidelobe_target_db`` is reached.
    """
    from ..forward.psf import measure_psf   # local import: forward depends on geometry

    z = focal_depth.to("um").magnitude
    focus = Q_([0.0, 0.0, z], "um")
    half = 12.0 * 0.51 * lam.to("um").magnitude / (2 * na)   # +- 12 w_paraxial, generous
    grid = Q_(np.linspace(-half, half, 4001), "um")
    best, best_db = None, np.inf
    for _ in range(max(1, int(draws))):
        cand = random_sparse(n_elements, extent, rng)
        cand = Aperture(positions=cand.positions, normals=cand.normals, kind="optimised_sparse")
        db = measure_psf(cand, cand, focus, lam, grid, na).sidelobe_floor_db
        if db < best_db:
            best, best_db = cand, db
        if sidelobe_target_db is not None and best_db <= sidelobe_target_db:
            break
    return best


@quantities(radius="[length]")
def helmet_shell(
    n_elements: int, radius: Quantity, rng: np.random.Generator, *, na: float = 0.85
) -> Aperture:
    """1-D arc of a whole-head shell: elements on a circle of ``radius`` centred on
    the focus, spanning the half-angle asin(na), with inward normals (D.1, D.3).

    The focus sits at (0, 0, radius), so every element is equidistant from it
    and the aperture half-angle at the focus is exactly asin(na). Element z runs
    from 0 (arc centre) upward as the arc wraps around the focus. A curved,
    non-paraxial aperture is the point: exact-path steering is exercised in
    the geometry the helmet actually has.
    """
    if not 0.0 < na < 1.0:
        raise ValueError(f"na must be in (0, 1); got {na}")
    r = radius.to("um").magnitude
    half = float(np.arcsin(na))
    ang = np.sort(rng.uniform(-half, half, size=n_elements))
    pos = np.zeros((n_elements, 3))
    pos[:, 0] = r * np.sin(ang)
    pos[:, 2] = r - r * np.cos(ang)
    normals = np.stack([-np.sin(ang), np.zeros_like(ang), np.cos(ang)], axis=1)
    return Aperture(positions=Q_(pos, "um"), normals=normals, kind="helmet_shell")
