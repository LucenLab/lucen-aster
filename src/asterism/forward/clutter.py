"""Band-limited physiological clutter, k <= k_c = 0.18 cycles/mm.

MUST be a smooth field band-limited to k_c, not broadband speckle (spec 2.4).
The nulling argument (D.1: 0.03 dB null cost) is a statement about the ratio
of clutter modes to signal modes. Generating clutter as random scatterers
gives it full spectral support and makes nulling impossible -- a modelling
error that looks like a physics result. Invariant 7: power above k_c is
below -40 dB.

The field is synthesised from the real Fourier modes n = 0..floor(k_c L) of
the operator's periodic quadrature grid (length L = N dx). Those modes are
DFT-exact on that grid, so the field has literally no power above k_c
(above_band_power_db reads -300) and the same modes, pushed through the
operator, span the clutter subspace exactly (estimator/whiten.clutter_basis).
That is the spec's stance (section 9): the band limit is known, the
realisation is not.

Mode counts: in 1-D a field band-limited to k over length L has 2kL modes;
the D.1 formula A pi k**2 is the 2-D count. Over a 60 mm ROI that is ~21
clutter modes against ~94 signal modes, a formula null cost of ~1.2 dB
against D.1's 0.24 dB -- an expected 1-D result, not a bug. The measured
null loss of a given primitive is larger still (3.4 dB for an on-axis
centroid) because the two-way transfer function is triangular and more than
half of a point response's energy lies below k_c.

Non-stationarity (amendment from the design discussion): physiological
clutter is pulsatile, respiratory and vasomotor, drifting on 0.1-10 s scales
while the integration is 600 s. ``coherence_time=None`` reproduces the spec
(one draw shared by every block); a finite value evolves the mode
coefficients as an AR(1) process across blocks so null cost can be swept
against the drift.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, quantities


def _uniform_grid_um(grid: Quantity) -> tuple:
    x = np.asarray(grid.to("um").magnitude, dtype=float).reshape(-1)
    if x.size < 2:
        raise ValueError("grid needs at least two nodes")
    d = np.diff(x)
    dx = float(d[0])
    if not np.allclose(d, dx, rtol=1e-9, atol=0):
        raise ValueError("clutter modes need a uniform grid")
    return x, dx


def band_modes(grid: Quantity, k_c: Quantity, period_factor: float = 1.0) -> np.ndarray:
    """(2J+1, N) real modes 1, cos, sin with k_j = j/L <= k_c, evaluated on the grid, where
    L is ``period_factor`` grid lengths.

    ``period_factor = 1`` (default): the modes are periodic over the grid itself, the mean of
    each cos/sin mode squared over it is exactly 1/2, and a field built from them is the
    idealisation the null was designed for. ``period_factor > 1``: the modes of a domain that
    many times longer, seen through the grid as a window. They are still band-limited to k_c,
    there are about ``period_factor`` times as many, and they are no longer periodic over the
    grid nor orthogonal on it. cos^2 + sin^2 = 1 at every node, so a field with unit-variance
    coefficients has the same expected square everywhere for any ``period_factor``.
    """
    x, dx = _uniform_grid_um(grid)
    L = x.size * dx * float(period_factor)
    kc = float(k_c.to("1/um").magnitude)
    J = int(np.floor(kc * L + 1e-9))
    if J >= x.size // 2:
        raise ValueError(f"k_c {kc:g}/um exceeds the grid Nyquist for N={x.size}, dx={dx:g} um")
    rows = [np.ones_like(x)]
    for j in range(1, J + 1):
        arg = 2 * np.pi * j * (x - x[0]) / L
        rows.append(np.cos(arg))
        rows.append(np.sin(arg))
    return np.stack(rows, axis=0)


@quantities(k="1/[length]", length="[length]")
def mode_count_1d(k: Quantity, length: Quantity) -> float:
    """1-D: 2 k L modes of a field band-limited to k over length L."""
    return float((2 * k * length).to("dimensionless").magnitude)


@quantities(k="1/[length]", area="[length]**2")
def mode_count(k: Quantity, area: Quantity) -> float:
    """D.1 (2-D): N = A pi k**2 -- modes of a field band-limited to k over area A."""
    return float((area * np.pi * k**2).to("dimensionless").magnitude)


@quantities(grid="[length]", k_c="1/[length]", amplitude="[length]",
            coherence_time="[time]", block_duration="[time]")
def sample_field(
    grid: Quantity,
    k_c: Quantity,
    amplitude: Quantity,
    rng: np.random.Generator,
    *,
    n_blocks: int = 1,
    coherence_time: Quantity | None = None,
    block_duration: Quantity | None = None,
    period_factor: float = 1.0,
) -> Quantity:
    """(n_blocks, N) displacement field with spectral support |k| <= k_c and expected
    rms ``amplitude`` over the grid. Blocks share one draw unless ``coherence_time``
    is set, in which case the mode coefficients follow AR(1) with
    rho = exp(-block_duration / coherence_time). ``period_factor``: see :func:`band_modes`.
    """
    modes = band_modes(grid, k_c, period_factor)     # (2J+1, N)
    n_modes = modes.shape[0]
    expected_ms = 1.0 + (n_modes - 1) / 2.0          # E[field**2] for unit-variance coefficients
    unit = amplitude.units
    amp = float(amplitude.magnitude)

    scale = amp / np.sqrt(expected_ms)
    c0 = rng.normal(size=n_modes)
    if coherence_time is None:
        # One draw shared by every block, repeated bitwise (a matmul of identical
        # rows is not guaranteed bitwise-identical across rows by BLAS).
        field = np.repeat((c0 @ modes)[None, :] * scale, n_blocks, axis=0)
        return Q_(field, unit)
    if block_duration is None:
        raise ValueError("block_duration is required with coherence_time")
    rho = float(np.exp(-(block_duration / coherence_time).to("dimensionless").magnitude))
    coeff = np.empty((n_blocks, n_modes))
    coeff[0] = c0
    for b in range(1, n_blocks):
        coeff[b] = rho * coeff[b - 1] + np.sqrt(1.0 - rho**2) * rng.normal(size=n_modes)
    return Q_((coeff @ modes) * scale, unit)


@quantities(coherence_time="[time]", block_duration="[time]")
def block_mean_variance(n_blocks: int, coherence_time: Quantity, block_duration: Quantity) -> float:
    """Variance of the mean of ``n_blocks`` unit-variance AR(1) samples with
    rho = exp(-block / coherence): (1/N) [(1+rho)/(1-rho) - 2 rho (1 - rho^N) / (N (1-rho)^2)].
    1 for a field that never changes, 1/N for one that is new in every block."""
    N = int(n_blocks)
    x = float((block_duration / coherence_time).to("dimensionless").magnitude)
    if N * x < 1e-3:                                   # coherent over the whole acquisition
        return float(1.0 - N * x / 3.0)
    rho = float(np.exp(-x))
    one_minus = float(-np.expm1(-x))
    return float(((1.0 + rho) / one_minus - 2.0 * rho * (1.0 - rho**N) / (N * one_minus**2)) / N)


@quantities(grid="[length]", k_c="1/[length]", amplitude="[length]",
            coherence_time="[time]", block_duration="[time]")
def sample_mean_field(grid: Quantity, k_c: Quantity, amplitude: Quantity, rng: np.random.Generator, *,
                      n_blocks: int, coherence_time: Quantity, block_duration: Quantity,
                      period_factor: float = 1.0) -> Quantity:
    """(N,) the mean over ``n_blocks`` blocks of an AR(1) clutter field of rms ``amplitude``:
    what an aggregate acquisition holds when the clutter decorrelates between blocks. The
    mean of each mode coefficient is drawn directly with :func:`block_mean_variance` (exact in
    distribution; 30,000 blocks are not simulated). The mean of band-limited fields is
    band-limited, so the null removes it as exactly as it removes a stationary field: what
    coherence changes is how much clutter there is to leak through a mis-calibrated null."""
    modes = band_modes(grid, k_c, period_factor)
    n_modes = modes.shape[0]
    scale = float(amplitude.magnitude) / np.sqrt(1.0 + (n_modes - 1) / 2.0)
    v = block_mean_variance(n_blocks, coherence_time, block_duration)
    return Q_((np.sqrt(v) * rng.normal(size=n_modes)) @ modes * scale, amplitude.units)


@quantities(grid="[length]", k_c="1/[length]")
def above_band_power_db(field, grid: Quantity, k_c: Quantity) -> float:
    """Power above k_c relative to total, 10*log10 (a power fraction), clamped at -300.
    Invariant 7 requires < -40 dB. Fields may be (N,) or (n_blocks, N); a Quantity or bare."""
    f = np.asarray(getattr(field, "magnitude", field), dtype=float)
    f = np.atleast_2d(f)
    _, dx = _uniform_grid_um(grid)
    freqs = np.fft.rfftfreq(f.shape[-1], d=dx)          # cycles per um
    power = np.abs(np.fft.rfft(f, axis=-1)) ** 2
    total = float(power.sum())
    if total == 0.0:
        return -300.0
    kc = float(k_c.to("1/um").magnitude)
    above = float(power[:, freqs > kc * (1 + 1e-9)].sum())
    return float(max(10.0 * np.log10(above / total), -300.0)) if above > 0 else -300.0
