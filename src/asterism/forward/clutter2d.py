"""Band-limited clutter on a patch: the 2-D sibling of :mod:`asterism.forward.clutter`.

Same stance as in 1-D (spec 2.4, section 9): the field is a smooth sheet band-limited to
|k| <= k_c, the band limit is known and the realisation is not. It is synthesised from the
real Fourier modes of the operator's PERIODIC quadrature grid whose wave vector
k = (i / L_x, j / L_y) lies inside the disc |k| <= k_c, so it has literally no power outside
the band and the same modes, pushed through the operator, span the clutter subspace exactly
(estimator/whiten2d.clutter_basis).

Mode counts. The appendix's D.1 count is the continuum one, N = A pi k**2: 40.7 on a
20 x 20 mm patch at 0.18 cycles/mm. The grid count is the number of lattice points with
i**2 (L/L_x)**2 + j**2 (L/L_y)**2 <= (k_c L)**2: 37 on that patch (k_c L = 3.6 -- the patch is
only 3.6 cycles of the band edge wide, so the lattice is coarse and the two counts differ by
10 %). :func:`grid_mode_count` and :func:`asterism.forward.clutter.mode_count` give both.

A one-node axis is not a dimension: its only mode is the constant, and the modes of a
one-row grid are those of :func:`asterism.forward.clutter.band_modes`, in the same order
(constant, then cos and sin by increasing frequency), to the last bit. Modes are ordered by
(j, i): no floating-point comparison decides the order, so it cannot differ between platforms.

Not carried over from 1-D: the AR(1) drift across blocks (``coherence_time``).
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, quantities
from .clutter import mode_count, mode_count_1d

BAND_EDGE_TOL = 1e-9          # relative: a mode exactly on the band edge is in the band


def _axis_um(axis: Quantity) -> tuple:
    """(nodes, spacing, periodic length) of one grid axis; a one-node axis has length 0."""
    x = np.asarray(axis.to("um").magnitude, dtype=float).reshape(-1)
    if x.size == 0:
        raise ValueError("a grid axis needs at least one node")
    if x.size == 1:
        return x, 0.0, 0.0
    d = np.diff(x)
    dx = float(d[0])
    if not np.allclose(d, dx, rtol=1e-9, atol=0):
        raise ValueError("clutter modes need a uniform grid")
    return x, dx, x.size * dx


def _wave_numbers(n: int, length: float, kc: float) -> int:
    """Largest mode index along one axis with index / length <= k_c (0 for a one-node axis)."""
    if n == 1:
        return 0
    return int(np.floor(kc * length + 1e-9))


def mode_indices(grid_x: Quantity, grid_y: Quantity, k_c: Quantity) -> list:
    """[(i, j)] of the half-plane lattice points inside the band, the constant excluded:
    j > 0, or j = 0 and i > 0, ordered by (j, i). Each stands for one cos and one sin mode."""
    x, _, Lx = _axis_um(grid_x)
    y, _, Ly = _axis_um(grid_y)
    kc = float(k_c.to("1/um").magnitude)
    I, J = _wave_numbers(x.size, Lx, kc), _wave_numbers(y.size, Ly, kc)   # noqa: E741 (lattice bounds beside i, j)
    if (I and 2 * I >= x.size) or (J and 2 * J >= y.size):
        raise ValueError(f"k_c {kc:g}/um exceeds the grid Nyquist for a {y.size} x {x.size} grid")
    out = []
    for j in range(0, J + 1):
        for i in range(-I if j > 0 else 1, I + 1):
            kx = i / Lx if Lx else 0.0
            ky = j / Ly if Ly else 0.0
            if np.hypot(kx, ky) <= kc * (1 + BAND_EDGE_TOL):
                out.append((i, j))
    return out


def band_modes(grid_x: Quantity, grid_y: Quantity, k_c: Quantity) -> np.ndarray:
    """(n_modes, n_y * n_x) real modes 1, cos, sin of the periodic grid with |k| <= k_c.

    Rows are flattened row-major (y is the slow index), the operator's node order. The mean
    square of every cos / sin mode over the grid is exactly 1/2 (integer cycles over the
    periodic lengths), which :func:`sample_field` relies on.
    """
    x, _, Lx = _axis_um(grid_x)
    y, _, Ly = _axis_um(grid_y)
    X = np.tile(x, y.size)
    Y = np.repeat(y, x.size)
    rows = [np.ones(x.size * y.size)]
    for i, j in mode_indices(grid_x, grid_y, k_c):
        arg = 2 * np.pi * i * (X - x[0]) / Lx if Lx else np.zeros(X.size)
        if j:
            arg = arg + 2 * np.pi * j * (Y - y[0]) / Ly
        rows.append(np.cos(arg))
        rows.append(np.sin(arg))
    return np.stack(rows, axis=0)


def grid_mode_count(grid_x: Quantity, grid_y: Quantity, k_c: Quantity) -> int:
    """Number of real modes of the periodic grid inside the band (37 on 20 x 20 mm at 0.18)."""
    return 1 + 2 * len(mode_indices(grid_x, grid_y, k_c))


def formula_mode_count(grid_x: Quantity, grid_y: Quantity, k: Quantity) -> float:
    """The appendix's continuum count for this grid: A pi k**2 on a patch (D.1), 2 k L on a row."""
    x, _, Lx = _axis_um(grid_x)
    y, _, Ly = _axis_um(grid_y)
    if x.size > 1 and y.size > 1:
        return mode_count(k, Q_(Lx * Ly, "um**2"))
    return mode_count_1d(k, Q_(Lx or Ly, "um"))


@quantities(grid_x="[length]", grid_y="[length]", k_c="1/[length]", amplitude="[length]")
def sample_field(grid_x: Quantity, grid_y: Quantity, k_c: Quantity, amplitude: Quantity,
                 rng: np.random.Generator) -> Quantity:
    """(n_y * n_x,) displacement field with spectral support |k| <= k_c and expected rms
    ``amplitude`` over the grid: unit-variance coefficients on the band modes, one draw."""
    modes = band_modes(grid_x, grid_y, k_c)
    n_modes = modes.shape[0]
    expected_ms = 1.0 + (n_modes - 1) / 2.0          # E[field**2] for unit-variance coefficients
    scale = float(amplitude.magnitude) / np.sqrt(expected_ms)
    c0 = rng.normal(size=n_modes)
    return Q_((c0 @ modes) * scale, amplitude.units)


@quantities(grid_x="[length]", grid_y="[length]", k_c="1/[length]")
def above_band_power_db(field, grid_x: Quantity, grid_y: Quantity, k_c: Quantity) -> float:
    """Power outside the disc |k| <= k_c relative to total, 10*log10 (a power fraction), clamped
    at -300. Invariant 7 requires < -40 dB. ``field`` is (n_y * n_x,), a Quantity or bare."""
    x, dx, _ = _axis_um(grid_x)
    y, dy, _ = _axis_um(grid_y)
    f = np.asarray(getattr(field, "magnitude", field), dtype=float).reshape(y.size, x.size)
    kx = np.fft.fftfreq(x.size, d=dx) if x.size > 1 else np.zeros(1)
    ky = np.fft.fftfreq(y.size, d=dy) if y.size > 1 else np.zeros(1)
    power = np.abs(np.fft.fft2(f)) ** 2
    total = float(power.sum())
    if total == 0.0:
        return -300.0
    kc = float(k_c.to("1/um").magnitude)
    above = float(power[np.hypot(kx[None, :], ky[:, None]) > kc * (1 + BAND_EDGE_TOL)].sum())
    return float(max(10.0 * np.log10(above / total), -300.0)) if above > 0 else -300.0
