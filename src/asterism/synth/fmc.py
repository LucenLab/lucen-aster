"""Full-matrix capture, synthesised sample by sample.

Element m fires, every element q records. For point scatterers (single scattering) the trace is

    y_mq(t_n) = Re sum_s chi_s g_m g'_q A_ms A_qs env(t_n - tau_mqs) exp(i w0 (t_n - tau_mqs)),
    A_ms = cos(theta_ms) / d_ms,      tau_mqs = (d_ms + d_qs) / c,

with a Gaussian envelope of fractional bandwidth ``bandwidth`` (-6 dB). The amplitude law and
the phase sign are those of ``forward/steering.py`` (1 / d in um, cos obliquity, exp(-i k d)
under exp(+i w t)), written out again here on purpose: this module must not import the
forward model it is used to check.

Delays are exact. The baseband signal b(t) = sum_s C_s env(t - tau_s) is band-limited (a
Gaussian spectrum: 4e-14 at 4 MHz for the default pulse), so its samples are synthesised one
frequency bin at a time,

    B[j] = fs E(f_j) exp(2 pi i f_j t_0) * sum_s chi_s [g A exp(-2 pi i (f0 + f_j) tau)]_ms [...]_qs,

one (M, S) @ (S, Q) product per bin whatever the number of scatterers, and transformed back.
No delay is rounded to a sample and no pulse is interpolated: ``tests/test_synth.py`` holds
the result against the direct sum above. Two conditions make the bin form exact and both are
checked: the envelope spectrum is negligible at the Nyquist frequency, and every echo lies
``SUPPORT_SIGMAS`` pulse lengths inside the record (the bin form is periodic in the record, so
an echo outside it would wrap around instead of being lost).

The screen is a frequency-independent complex gain per element, as in the harness. A physical
screen is a delay; the two agree at f0, which is the only frequency the front end reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from ..geometry.array import Aperture
from ..units import Q_, Quantity, quantities, require_quantity
from .scatter import Scatterers

SUPPORT_SIGMAS = 8.0       # echo centre to record edge, in sigma_t: the envelope is 1e-14 there
ALIAS_FLOOR = 1e-12        # largest tolerated envelope spectrum at Nyquist, relative to its peak
_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


@dataclass(frozen=True)
class Pulse:
    """exp(-t**2 / (2 sigma_t**2)) exp(2 pi i f0 t): ``bandwidth`` is the -6 dB width of the
    amplitude spectrum as a fraction of f0."""

    f0: Quantity
    bandwidth: float = 0.6

    def __post_init__(self):
        require_quantity(self.f0, "[frequency]", "f0")
        if not 0.0 < float(self.bandwidth) < 2.0:
            raise ValueError(f"bandwidth must be in (0, 2); got {self.bandwidth}")

    @property
    def sigma_f_mhz(self) -> float:
        return float(self.bandwidth) * float(self.f0.to("MHz").magnitude) / _FWHM

    @property
    def sigma_t_us(self) -> float:
        return 1.0 / (2.0 * np.pi * self.sigma_f_mhz)

    @property
    def sigma_t(self) -> Quantity:
        return Q_(self.sigma_t_us, "us")

    @property
    def gain(self) -> Quantity:
        """(1/2) integral env dt: what one unit echo contributes to its f0 Fourier integral
        (the half is the real trace's negative-frequency image). The front end divides by it."""
        return Q_(0.5 * np.sqrt(2.0 * np.pi) * self.sigma_t_us, "us")

    def envelope(self, t_us) -> np.ndarray:
        return np.exp(-0.5 * (np.asarray(t_us, dtype=float) / self.sigma_t_us) ** 2)

    def spectrum(self, f_mhz) -> np.ndarray:
        """Fourier transform of the envelope, in us, at baseband frequency ``f_mhz``."""
        return np.sqrt(2.0 * np.pi) * self.sigma_t_us * np.exp(-0.5 * (np.asarray(f_mhz, dtype=float) / self.sigma_f_mhz) ** 2)


@quantities(fs="[frequency]", record="[time]")
def sample_times(fs: Quantity, record: Quantity) -> Quantity:
    """(T,) sample times: the first at ``record[0]``, then every 1 / fs up to ``record[1]``
    (excluded). Time zero is the transmit."""
    t0, t1 = (float(v) for v in np.asarray(record.to("us").magnitude, dtype=float).reshape(2))
    fs_mhz = float(fs.to("MHz").magnitude)
    n = int(round((t1 - t0) * fs_mhz))
    if n < 2:
        raise ValueError(f"record {t0:g}-{t1:g} us holds {n} samples at {fs_mhz:g} MHz")
    return Q_(t0 + np.arange(n) / fs_mhz, "us")


def _paths(aperture: Aperture, pos_um: np.ndarray, c_um_us: float) -> tuple:
    """((M, S) amplitude cos(theta) / d in 1/um, (M, S) one-way delay in us)."""
    x = aperture.positions.to("um").magnitude
    d = pos_um[None, :, :] - x[:, None, :]
    dist = np.linalg.norm(d, axis=2)
    if np.any(dist == 0):
        raise ValueError("a scatterer coincides with an element")
    cos_t = np.einsum("msj,mj->ms", d, aperture.normals) / dist
    return np.clip(cos_t, 0.0, None) / dist, dist / c_um_us


@quantities(c="[length]/[time]")
def echo_window(aperture_tx: Aperture, aperture_rx: Aperture, scatterers: Scatterers, c: Quantity) -> Quantity:
    """(2,) earliest and latest echo-centre time over every element pair and scatterer."""
    c_um_us = float(c.to("um/us").magnitude)
    pos = np.asarray(scatterers.positions.to("um").magnitude, dtype=float)
    _, t_tx = _paths(aperture_tx, pos, c_um_us)
    t_rx = t_tx if aperture_rx is aperture_tx else _paths(aperture_rx, pos, c_um_us)[1]
    return Q_([float((t_tx.min(axis=0) + t_rx.min(axis=0)).min()),
               float((t_tx.max(axis=0) + t_rx.max(axis=0)).max())], "us")


@quantities(fs="[frequency]", f0="[frequency]", record="[time]", c="[length]/[time]")
def synthesise(
    aperture_tx: Aperture,
    aperture_rx: Aperture,
    scatterers: Scatterers,
    fs: Quantity,
    f0: Quantity,
    record: Quantity,
    c: Quantity,
    *,
    bandwidth: float = 0.6,
    gain_tx: np.ndarray | None = None,
    gain_rx: np.ndarray | None = None,
) -> np.ndarray:
    """(M, Q, T) real traces of one full-matrix capture of ``scatterers``, noise-free.

    ``record`` is (start, stop) after the transmit; ``gain_tx`` (M,) and ``gain_rx`` (Q,) are
    complex per-element gains. The unit of a trace is that of chi / um**2 (two spreading
    factors), the harness's.
    """
    pulse = Pulse(f0, bandwidth)
    fs_mhz, f0_mhz = float(fs.to("MHz").magnitude), float(f0.to("MHz").magnitude)
    c_um_us = float(c.to("um/us").magnitude)
    t = sample_times(fs, record).magnitude
    n_t = t.size
    if pulse.spectrum(fs_mhz / 2.0) > ALIAS_FLOOR * pulse.spectrum(0.0):
        raise ValueError(f"fs {fs_mhz:g} MHz aliases the pulse envelope (sigma_f {pulse.sigma_f_mhz:.3g} MHz) "
                         f"above {ALIAS_FLOOR:g}: raise fs or narrow the bandwidth")

    pos = np.asarray(scatterers.positions.to("um").magnitude, dtype=float)
    amp_tx, tau_tx = _paths(aperture_tx, pos, c_um_us)
    same = aperture_rx is aperture_tx
    amp_rx, tau_rx = (amp_tx, tau_tx) if same else _paths(aperture_rx, pos, c_um_us)
    lo = float((tau_tx.min(axis=0) + tau_rx.min(axis=0)).min())
    hi = float((tau_tx.max(axis=0) + tau_rx.max(axis=0)).max())
    margin = SUPPORT_SIGMAS * pulse.sigma_t_us
    if lo < t[0] + margin or hi > t[-1] - margin:
        raise ValueError(f"echoes at {lo:.2f}-{hi:.2f} us do not lie {margin:.2f} us inside the record "
                         f"{t[0]:.2f}-{t[-1]:.2f} us; they would wrap around")

    n_tx, n_rx = aperture_tx.n_elements, aperture_rx.n_elements
    g_tx = np.ones(n_tx, dtype=complex) if gain_tx is None else np.asarray(gain_tx, dtype=complex).reshape(n_tx)
    g_rx = np.ones(n_rx, dtype=complex) if gain_rx is None else np.asarray(gain_rx, dtype=complex).reshape(n_rx)
    left = (g_tx[:, None] * amp_tx) * np.asarray(scatterers.chi)[None, :]       # (M, S)
    right = g_rx[:, None] * amp_rx                                              # (Q, S)

    f = np.fft.fftfreq(n_t, d=1.0 / fs_mhz)                 # baseband bin frequencies, MHz
    weight = pulse.spectrum(f) * fs_mhz * np.exp(2j * np.pi * f * t[0])
    spec = np.zeros((n_t, n_tx, n_rx), dtype=complex)
    for j in np.flatnonzero(np.abs(weight) > 1e-18 * np.abs(weight).max()):
        w = -2j * np.pi * (f0_mhz + f[j])
        ph_tx = np.exp(w * tau_tx)
        ph_rx = ph_tx if same else np.exp(w * tau_rx)
        spec[j] = weight[j] * ((left * ph_tx) @ (right * ph_rx).T)
    base = sfft.ifft(spec, axis=0, overwrite_x=True)        # (T, M, Q) baseband samples
    base *= np.exp(2j * np.pi * f0_mhz * t)[:, None, None]
    return np.ascontiguousarray(np.moveaxis(base.real, 0, -1))
