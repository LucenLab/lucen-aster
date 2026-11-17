"""The physics of a P08 rehearsal recording, from ``docs/protocols/P08_generator_brief.md`` alone.

A blind test of the estimator needs recordings written by someone who has not seen it, so this
package repeats the brief's physics from the brief and imports nothing of ``asterism`` but its
units, the aperture layouts and the recording format (a test walks the imports).

One block is a full-matrix acquisition, at the single frequency f0, of point scatterers on the line
z = 40 mm (two dimensions, single scattering). With d_m = |r_s - x_m|, cos(theta_m) = (z_s - z_m) /
d_m (zero if negative) and k = 2 pi f0 / c_true,

    a_m(r) = cos(theta_m) / d_m * exp(-i k d_m)
    Y[m, q] = g_tx[m] g_rx[q] * sum_s chi_s a_m(r_s) a_q(r_s)   + noise[m, q]

with lengths in micrometres. The brief writes the element's depth as 0; the hidden jitter moves the
elements in z as well, and the obliquity is then read from the TRUE depth z_m, which is what an
element at z_m facing +z sees. Every scatterer is put where it is in every block and the sum is
taken there: the bulk motion (tens of micrometres) is not linearised, nor are the nanometre fields.

Units: the numerical core works in micrometres, seconds and rad/um (nanometres where a name says
so); the brief's stated numbers enter as quantities here, and leave as header fields whose names
carry their unit.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, magnitude, quantities

F0 = Q_(2.0, "MHz")
C_NOMINAL = Q_(1540.0, "m/s")
FOCAL_DEPTH = Q_(40.0, "mm")           # z_f: the aperture is 2 z_f tan(asin NA)
NA = 0.30
BLOCK = Q_(20.0, "ms")
ON = Q_(0.5, "s")                      # an on-epoch; an off-epoch is 0.5 s plus U(0, 0.5) s
CLUTTER_F_MAX = Q_(0.18, "cycle_per_mm")

DEPTH_UM = 40_000.0                    # the scatterers' line
MEDIUM_UM = (-30_000.0, 30_000.0)      # its extent in x
SCATTERERS_PER_UM = 4 / 50
LN2 = float(np.log(2.0))


def aperture_extent() -> Quantity:
    """2 z_f tan(asin NA) = 25.16 mm: the span the nominal element positions are drawn over."""
    return (2 * FOCAL_DEPTH * np.tan(np.arcsin(NA))).to("mm")


@quantities(f0="[frequency]", c="[length]/[time]")
def wavenumber(f0: Quantity, c: Quantity) -> Quantity:
    """k = 2 pi f0 / c, per micrometre (radians are dimensionless)."""
    return (2 * np.pi * f0 / c).to("1/um")


def k_per_um(c_m_s: float) -> float:
    """The wavenumber at f0 for a sound speed in m/s, as the plain number the core works with."""
    return float(magnitude(wavenumber(F0, Q_(float(c_m_s), "m/s")), "1/um"))


def block_s() -> float:
    return float(magnitude(BLOCK, "s"))


def block_times(n_blocks: int) -> np.ndarray:
    """(n,) time of each block after the first, s, rounded to the nanosecond so that the header
    and the simulation read the same numbers."""
    return np.round(np.arange(int(n_blocks)) * block_s(), 9)


# ---- the formula -------------------------------------------------------------------------------

def element_response(ex_um, ez_um, px_um, pz_um, k: float) -> np.ndarray:
    """(M, S) a_m(r_s), written as the brief writes it: the reference the fast kernel is held to."""
    dx = np.asarray(px_um, dtype=float)[None, :] - np.asarray(ex_um, dtype=float)[:, None]
    dz = np.asarray(pz_um, dtype=float)[None, :] - np.asarray(ez_um, dtype=float)[:, None]
    d = np.hypot(dx, dz)
    return np.maximum(dz, 0.0) / d / d * np.exp(-1j * k * d)


def brief_matrix(ex_um, ez_um, px_um, pz_um, chi, k: float, g_tx, g_rx) -> np.ndarray:
    """(M, M) the noise-free block of the brief for scatterers at (px, pz) with reflectivities chi."""
    a = element_response(ex_um, ez_um, px_um, pz_um, k)
    return np.asarray(g_tx)[:, None] * ((a * np.asarray(chi)) @ a.T) * np.asarray(g_rx)[None, :]


class Kernel:
    """The brief's sum over scatterers, sum_s chi_s a_m(r_s) a_q(r_s), block after block.

    A mapping mount is 6,000 sums over some 4,800 scatterers and 64 elements; the work arrays are
    allocated once, the scatterers' x is placed once per mount (or per block when the medium
    slides), and each call takes their z and reflectivities. The same arithmetic as
    :func:`element_response`, regrouped: cos(theta) / d = max(dz, 0) / d^2. Gains are the caller's.
    """

    def __init__(self, ex_um, ez_um, k: float):
        self.ex = np.asarray(ex_um, dtype=float)
        self.ez = np.asarray(ez_um, dtype=float)
        self.k = float(k)
        self._shape = None

    def place(self, px_um) -> None:
        px = np.asarray(px_um, dtype=float)
        shape = (self.ex.size, px.size)
        if shape != self._shape:
            self._shape = shape
            self._dx2, self._dz, self._d, self._w, self._c, self._s = (np.empty(shape) for _ in range(6))
            self._a = np.empty(shape, dtype=complex)
        np.subtract(px[None, :], self.ex[:, None], out=self._dx2)
        np.multiply(self._dx2, self._dx2, out=self._dx2)

    def __call__(self, pz_um, chi) -> np.ndarray:
        dz, d, w, c, s, a = self._dz, self._d, self._w, self._c, self._s, self._a
        np.subtract(np.asarray(pz_um, dtype=float)[None, :], self.ez[:, None], out=dz)
        np.multiply(dz, dz, out=d)
        np.add(d, self._dx2, out=d)                       # d^2
        np.maximum(dz, 0.0, out=w)
        np.divide(w, d, out=w)                            # cos(theta) / d
        np.sqrt(d, out=d)
        np.multiply(d, self.k, out=d)                     # k d
        np.cos(d, out=c)
        np.sin(d, out=s)
        np.multiply(w, c, out=a.real)
        np.multiply(w, s, out=a.imag)
        np.negative(a.imag, out=a.imag)                   # exp(-i k d)
        return (a * chi) @ a.T


# ---- profiles and fields --------------------------------------------------------------------------

def bump(x_um, centre_um: float, fwhm_um: float, profile: str = "gaussian") -> np.ndarray:
    """A patch's shape, 1 at its centre and 1/2 at +-fwhm/2: a Gaussian, or a flat top
    exp(-ln2 (2|x - c| / fwhm)^8), whose plateau is about 0.7 of its FWHM wide."""
    u = (np.asarray(x_um, dtype=float) - centre_um) / fwhm_um
    if profile == "gaussian":
        return np.exp(-4 * LN2 * u * u)
    if profile == "flat-top":
        return np.exp(-LN2 * (2 * np.abs(u)) ** 8)
    raise ValueError(f"profile {profile!r} is neither 'gaussian' nor 'flat-top'")


def clutter_basis(x_um) -> np.ndarray:
    """(S, 1 + 2 K) the smooth fields of the brief's clutter at ``x_um``: a constant and the first K
    harmonics of the medium's 60 mm, K = floor(0.18 cycles/mm x 60 mm) = 10, so that no spatial
    frequency is above 0.18 cycles/mm."""
    lo, hi = MEDIUM_UM
    length = hi - lo
    k_max = int(np.floor(float(magnitude(CLUTTER_F_MAX, "cycle_per_mm")) * length / 1000.0 + 1e-9))
    xi = 2 * np.pi * (np.asarray(x_um, dtype=float) - lo) / length
    cols = [np.ones_like(xi)]
    for n in range(1, k_max + 1):
        cols += [np.cos(n * xi), np.sin(n * xi)]
    return np.stack(cols, axis=1)


# ---- time courses -----------------------------------------------------------------------------------

def stimulus_onsets(rng: np.random.Generator, duration_s: float) -> np.ndarray:
    """Onsets (s) of the commanded on-epochs: the recording opens at rest for 0.5 s plus U(0, 0.5) s,
    then 0.5 s on and 0.5 s plus U(0, 0.5) s off, until ``duration_s``. The onsets fall anywhere
    in time, not on blocks: the stimulator's clock is not the scanner's."""
    on = float(magnitude(ON, "s"))
    onsets, t = [], on + on * rng.random()
    while t < duration_s:
        onsets.append(t)
        t += on + on + on * rng.random()
    return np.asarray(onsets, dtype=float)


def block_state(onsets_s, n_blocks: int) -> np.ndarray:
    """(n,) 1 for blocks inside an on-epoch [onset, onset + 0.5 s), else 0: 25 blocks per epoch."""
    dt, per = block_s(), int(round(float(magnitude(ON, "s")) / block_s()))
    state = np.zeros(int(n_blocks), dtype=np.int8)
    for t_on in np.asarray(onsets_s, dtype=float):
        first = int(np.ceil(t_on / dt))
        state[first:first + per] = 1
    return state


def response(onsets_s, times_s, latency_s: float, lag_s: float) -> np.ndarray:
    """(n,) the tissue's response at ``times_s``: the command (1 in an on-epoch) delayed by
    ``latency_s`` and passed through a first-order lag of time constant ``lag_s``, solved exactly
    for the piecewise-constant command. At rest before the first epoch."""
    on = float(magnitude(ON, "s"))
    ups = np.asarray(onsets_s, dtype=float) + latency_s
    edges = np.ravel(np.column_stack([ups, ups + on]))   # alternately up and down: epochs never overlap
    out = np.zeros(len(times_s))
    r, level, t_prev, i = 0.0, 0.0, None, 0
    for b, t in enumerate(np.asarray(times_s, dtype=float)):
        while i < edges.size and edges[i] <= t:
            if t_prev is not None:
                r = level + (r - level) * np.exp(-(edges[i] - t_prev) / lag_s)
            t_prev, level, i = edges[i], 1.0 - level, i + 1
        if t_prev is not None:
            out[b] = level + (r - level) * np.exp(-(t - t_prev) / lag_s)
    return out


def smooth_unit(rng: np.random.Generator, times_s, corr_s: float, step_s: float = 0.25) -> np.ndarray:
    """(n,) a smooth Gaussian course of unit rms at ``times_s``: white noise on a grid, a Gaussian
    kernel of standard deviation ``corr_s``, renormalised; used for a rate's wander and for slow
    random motions."""
    t = np.asarray(times_s, dtype=float)
    pad = 4.0 * corr_s
    grid = np.arange(t[0] - pad, t[-1] + pad + step_s, step_s)
    half = int(np.ceil(pad / step_s))
    kern = np.exp(-0.5 * (np.arange(-half, half + 1) * step_s / corr_s) ** 2)
    course = np.convolve(rng.standard_normal(grid.size), kern, mode="same")
    course /= np.sqrt(np.mean(course ** 2))
    return np.interp(t, grid, course)


def rhythm(rng: np.random.Generator, times_s, rate_hz: float, wander: float, amplitudes, phases,
           wander_corr_s: float = 5.0) -> np.ndarray:
    """(n,) sum_n A_n cos(n phi(t) + phase_n): a periodic course whose rate wanders,
    phi' = 2 pi rate (1 + wander w(t)) with w a smooth course of unit rms, its starting phase drawn
    afresh. The amplitudes come normalised (sum A_n^2 / 2 = 1), so the course has unit rms."""
    t = np.asarray(times_s, dtype=float)
    rate = rate_hz * (1.0 + wander * smooth_unit(rng, t, wander_corr_s))
    phi = 2 * np.pi * rng.random() + 2 * np.pi * np.concatenate(
        [[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    return sum(a * np.cos((n + 1) * phi + p) for n, (a, p) in enumerate(zip(amplitudes, phases)))
