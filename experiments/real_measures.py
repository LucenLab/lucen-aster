"""What E31-E35 measure on a matrix, and the simulation's side of each comparison.

The simulation's side is the harness's own point-scatterer model (``asterism.synth``) for the
RECORDED array: one scatterer where a target was found (:func:`synthetic_point`, a recording in
memory that goes through the code a real one goes through), or a medium that fills what a
range gate admits (:func:`gated_matrix`). The statistics are plain functions of matrices.
"""

from __future__ import annotations

import numpy as np

from asterism.acquisition import frontend
from asterism.geometry.array import Aperture
from asterism.io.recording import RawRecording
from asterism.synth.scatter import Scatterers
from asterism.units import Q_, Quantity, quantities


# ---- the simulation's side ---------------------------------------------------------------------

def safe_fs(fs: Quantity, f0: Quantity, bandwidth: float) -> Quantity:
    """A sampling rate ``synth.fmc`` accepts for this pulse: ``fs``, raised if its Nyquist
    frequency would alias the envelope above the synthesiser's floor."""
    from asterism.synth.fmc import ALIAS_FLOOR, Pulse

    need = 2.0 * Pulse(f0, bandwidth).sigma_f_mhz * np.sqrt(-2.0 * np.log(ALIAS_FLOOR)) * 1.02
    return Q_(max(float(fs.to("MHz").magnitude), need), "MHz")


@quantities(position="[length]", c="[length]/[time]")
def synthetic_point(rec: RawRecording, position: Quantity, c: Quantity, *, bandwidth: float = 0.6) -> RawRecording:
    """What ``synth.fmc`` predicts the recorded array keeps of one scatterer at ``position`` (3,)."""
    from asterism.synth.fmc import SUPPORT_SIGMAS, Pulse, echo_window, synthesise

    ap = rec.aperture
    medium = Scatterers(Q_(np.asarray(position.to("um").magnitude, dtype=float).reshape(1, 3), "um"), np.array([1.0]))
    lo, hi = echo_window(ap, ap, medium, c).to("us").magnitude
    pad = (SUPPORT_SIGMAS + 1.0) * Pulse(rec.f0, bandwidth).sigma_t_us + 6.0 / float(rec.f0.to("MHz").magnitude)
    fs = safe_fs(rec.fs, rec.f0, bandwidth)
    record = Q_([float(lo) - pad, float(hi) + pad], "us")
    y = synthesise(ap, ap, medium, fs, rec.f0, record, c, bandwidth=bandwidth)
    return RawRecording.from_arrays(ap, y[None], fs, rec.f0, c, Q_(float(record.magnitude[0]), "us"),
                                    meta={"file": "synthetic point", "probe": rec.meta.get("probe", "?")})


@quantities(fs="[frequency]", f0="[frequency]", c="[length]/[time]", gate="[time]")
def gated_matrix(ap: Aperture, medium: Scatterers, fs: Quantity, f0: Quantity, c: Quantity, gate: Quantity, *,
                 taper: float = 0.25, bandwidth: float = 0.6, chunk: int = 256) -> np.ndarray:
    """(M, Q) matrix of ``medium`` under a range gate: ``synth.fmc.synthesise`` followed by
    ``frontend.demodulate`` (first sample on the gate's start), with the sum over samples done
    once instead of once per trace.

    A scatterer's echo in the trace of pair (m, q) is Re[chi A_m A_q env(t - tau) exp(i w0 (t - tau))],
    and its gated Fourier integral at f0 is

        chi A_m A_q exp(-i w0 tau) G(tau) + conj(chi) A_m A_q exp(+i w0 tau) G2(tau),
        G(tau) = (dt / 2P) sum_n w(t_n) env(t_n - tau),   G2 the same sum with exp(-2 i w0 t_n),

    two functions of the delay alone. G2 is the image at -2 f0: nothing for an echo on the
    gate's flat part, 1e-4 for one on the kinks of its taper, where a medium that fills the
    gate has echoes; it is kept so that this IS the trace path. Both are tabulated on the
    sample grid the front end would use and interpolated. That is what lets a volume of
    scatterers be summed without a record long enough to hold every echo of every pair.
    tests/test_recording.py holds it against the trace path."""
    from asterism.synth.fmc import Pulse, _paths

    pulse = Pulse(f0, bandwidth)
    fs_mhz, f0_mhz = float(fs.to("MHz").magnitude), float(f0.to("MHz").magnitude)
    g0, g1 = (float(v) for v in np.asarray(gate.to("us").magnitude, dtype=float).reshape(2))
    t = g0 + np.arange(int(np.floor((g1 - g0) * fs_mhz)) + 1) / fs_mhz          # the samples inside the gate
    w = frontend.gate_window(t.size, fs, Q_(g0, "us"), gate, taper)
    reach = 9.0 * pulse.sigma_t_us
    table_tau = np.arange(g0 - reach, g1 + reach, pulse.sigma_t_us / 400.0)
    env = pulse.envelope(t[None, :] - table_tau[:, None]) / (2.0 * fs_mhz * float(pulse.gain.to("us").magnitude))
    table = env @ w
    image = env @ (w * np.exp(-4j * np.pi * f0_mhz * t))
    pos = np.asarray(medium.positions.to("um").magnitude, dtype=float)
    amp, tau = _paths(ap, pos, float(c.to("um/us").magnitude))                    # (M, S) each
    carrier = amp * np.exp(-2j * np.pi * f0_mhz * tau)
    chi = np.asarray(medium.chi)
    out = np.zeros((ap.n_elements, ap.n_elements), dtype=complex)
    for s in range(0, medium.n, int(chunk)):
        sl = slice(s, s + int(chunk))
        two_way = tau[:, None, sl] + tau[None, :, sl]
        g = np.interp(two_way, table_tau, table, left=0.0, right=0.0)
        out += np.einsum("ms,qs,mqs->mq", carrier[:, sl] * chi[None, sl], carrier[:, sl], g, optimize=True)
        g2 = (np.interp(two_way, table_tau, image.real, left=0.0, right=0.0)
              + 1j * np.interp(two_way, table_tau, image.imag, left=0.0, right=0.0))
        out += np.einsum("ms,qs,mqs->mq", np.conj(carrier[:, sl] * chi[None, sl]), np.conj(carrier[:, sl]), g2,
                         optimize=True)
    return out


# ---- statistics ---------------------------------------------------------------------------------

def participation_ratio(s: np.ndarray) -> float:
    """(sum s^2)^2 / sum s^4: how many directions carry a matrix's energy."""
    p = np.asarray(s, dtype=float) ** 2
    return float(p.sum() ** 2 / np.sum(p**2))


def energy_rank(s: np.ndarray, fraction: float = 0.9) -> int:
    """The smallest r whose first r singular values hold ``fraction`` of the energy."""
    p = np.sort(np.asarray(s, dtype=float) ** 2)[::-1]
    return int(np.searchsorted(np.cumsum(p), fraction * p.sum()) + 1)


def reciprocity_residual(Y: np.ndarray) -> tuple:
    """(N, r): what is left of Y against its transpose after one complex ratio per element.

    If element m transmits with gain a_m and receives with b_m on a reciprocal medium,
    Y_mq / Y_qm = r_m / r_q with r = a / b. r minimises sum |r_q Y_mq - r_m Y_qm|^2 at unit norm
    (the smallest eigenvector of a Hermitian matrix), and
    N_mq = (r_q Y_mq - r_m Y_qm) / sqrt(|r_q|^2 + |r_m|^2) has the variance of one entry's
    noise. N is antisymmetric; its diagonal is zero."""
    Y = np.asarray(Y)
    if Y.ndim != 2 or Y.shape[0] != Y.shape[1]:
        raise ValueError("reciprocity needs a square matrix: the same elements on transmit and receive")
    # sum_mq |r_q Y_mq - r_m Y_qm|^2 = 2 r^H (diag(column energies) - H) r, H[q, m] = conj(Y_mq) Y_qm
    H = np.conj(Y).T * Y
    A = np.diag(np.sum(np.abs(Y) ** 2, axis=0)) - 0.5 * (H + H.conj().T)
    r = np.linalg.eigh(A)[1][:, 0]
    E = r[None, :] * Y - r[:, None] * Y.T
    return E / np.sqrt(np.abs(r[None, :]) ** 2 + np.abs(r[:, None]) ** 2), r


def receive_correlation(mats: np.ndarray) -> np.ndarray:
    """(Q, Q) modulus of the correlation between receive channels, over the transmits and the
    matrices of ``mats`` (K, M, Q), each matrix first scaled to unit RMS."""
    n = np.asarray(mats)
    n = n / np.sqrt(np.mean(np.abs(n) ** 2, axis=(1, 2), keepdims=True))
    flat = n.reshape(-1, n.shape[-1])
    gram = flat.conj().T @ flat
    d = np.sqrt(np.real(np.diag(gram)))
    return np.abs(gram) / np.outer(d, d)


def median_offdiagonal(corr: np.ndarray) -> float:
    return float(np.median(corr[np.triu_indices(corr.shape[0], k=1)]))


def excess_kurtosis(mats: np.ndarray, groups=None) -> float:
    """Excess kurtosis of the real and imaginary parts of ``mats`` (K, M, Q), pooled, after
    every receive channel has been scaled to unit variance within its group of matrices
    (``groups`` (K,): one gate each; one group when None). Zero for a Gaussian. Entries that
    are exactly zero (a diagonal, a pair not kept) are left out."""
    n = np.asarray(mats)
    groups = np.zeros(n.shape[0], dtype=int) if groups is None else np.asarray(groups)
    parts = []
    for g in np.unique(groups):
        block = n[groups == g]
        filled = np.maximum(np.count_nonzero(block, axis=(0, 1)), 1)
        scale = np.sqrt(np.sum(np.abs(block) ** 2, axis=(0, 1)) / filled / 2.0)
        block = block / np.where(scale > 0, scale, 1.0)[None, None, :]
        keep = block != 0
        parts += [block.real[keep], block.imag[keep]]
    x = np.concatenate(parts)
    return float(np.mean(x**4) / np.mean(x**2) ** 2 - 3.0)


def echo_band(rec: RawRecording, frame: int, gate: Quantity, *, taper: float = 0.25, every: int = 8) -> dict:
    """The -6 dB band of the gated echo: the amplitude spectrum (root of the mean power over
    every ``every``-th event and all its channels, gate applied, zero-padded eightfold), its
    peak and the two frequencies where it is half the peak. ``bandwidth`` is their difference
    over the transmit frequency f0: what ``synth.fmc.Pulse`` takes."""
    fs = float(rec.fs.to("MHz").magnitude)
    t0 = np.asarray(rec.t0.to("us").magnitude, dtype=float)
    i0, i1 = rec._window(gate)
    n_fft = 8 * (i1 - i0)
    power = np.zeros(n_fft if rec.iq else n_fft // 2 + 1)
    for k in range(0, rec.n_events, int(every)):
        y = rec.traces(frame, [k], slice(i0, i1))[0]
        w = frontend.gate_window(i1 - i0, rec.fs, Q_(t0[k] + i0 / fs, "us"), gate, taper)
        spec = np.fft.fft(y * w, n_fft, axis=-1) if rec.iq else np.fft.rfft(y * w, n_fft, axis=-1)
        power += np.mean(np.abs(spec) ** 2, axis=0)
    if rec.iq:
        f = np.fft.fftfreq(n_fft, 1.0 / fs) + float(rec.f_demod.to("MHz").magnitude)
        order = np.argsort(f)
        f, power = f[order], power[order]
    else:
        f = np.fft.rfftfreq(n_fft, 1.0 / fs)
    amp = np.sqrt(power)
    f0 = float(rec.f0.to("MHz").magnitude)
    near = np.flatnonzero((f > 0.3 * f0) & (f < 1.7 * f0))
    peak = int(near[np.argmax(amp[near])])
    half = 0.5 * amp[peak]
    lo = peak
    while lo > 0 and amp[lo] >= half:
        lo -= 1
    hi = peak
    while hi < amp.size - 1 and amp[hi] >= half:
        hi += 1
    f_lo = float(np.interp(half, [amp[lo], amp[lo + 1]], [f[lo], f[lo + 1]]))
    f_hi = float(np.interp(half, [amp[hi], amp[hi - 1]], [f[hi], f[hi - 1]]))
    return {"f_peak_mhz": float(f[peak]), "f_lo_mhz": f_lo, "f_hi_mhz": f_hi,
            "f_centre_mhz": 0.5 * (f_lo + f_hi), "bandwidth": (f_hi - f_lo) / f0}


def spectrum(Y: np.ndarray) -> dict:
    """Singular spectrum of a matrix in the three numbers E33 compares."""
    s = np.linalg.svd(np.asarray(Y), compute_uv=False)
    return {"participation_ratio": participation_ratio(s), "rank_90": energy_rank(s, 0.9),
            "s2_over_s1": float(s[1] / s[0]), "n": int(s.size)}
