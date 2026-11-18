"""Front end: one complex number per Tx-Rx trace.

    Y_mq = (dt / P) * sum_n w_n y_mq(t_n) exp(-2 pi i f0 t_n)

-- the Fourier integral of the gated trace at the carrier, divided by the pulse gain P (what
a unit echo contributes; ``synth.fmc.Pulse.gain``). Time zero is the transmit, so an echo
delayed by tau comes out as exp(-2 pi i f0 tau): the phase sign of ``forward/steering.py``.
A matrix made this way is the single-frequency Tx-Rx matrix the estimator assumes
(docs/design/measurement_chain.md, section 2.2), provided every echo it should contain lies inside
the flat part of the gate.

The gate is a range gate common to all traces: flat in the middle, raised-cosine ends
(``taper`` is the tapered fraction of its length, half at each end). It is what keeps other
depths and their noise out. The taper is evaluated at the sample times, not on sample
indices, so a gate does not move with the record.

Noise: white sample noise of standard deviation s gives each entry a complex noise with

    E |n|**2 = s**2 * dt**2 * sum_n w_n**2 / |P|**2            (:func:`entry_sigma`)

which is circular to the extent the gate spans many carrier cycles. A lock-in over frames is
the least-squares slope of the per-frame matrices against the reference state (0 = rest,
1 = displaced): for balanced on/off frames, mean(on) - mean(off).

``quantise`` is a mid-tread ADC. Dither is noise the caller adds before it: the function
stays deterministic.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, quantities


def _span_us(q: Quantity) -> tuple:
    a, b = (float(v) for v in np.asarray(q.to("us").magnitude, dtype=float).reshape(2))
    if not b > a:
        raise ValueError(f"a gate needs stop > start; got {a:g}, {b:g} us")
    return a, b


@quantities(gate="[time]")
def flat_part(gate: Quantity, taper: float = 0.25) -> Quantity:
    """(2,) the interval on which a gate's weight is exactly one."""
    g0, g1 = _span_us(gate)
    edge = 0.5 * float(taper) * (g1 - g0)
    return Q_([g0 + edge, g1 - edge], "us")


@quantities(window="[time]", margin="[time]")
def gate_around(window: Quantity, margin: Quantity, taper: float = 0.25) -> Quantity:
    """(2,) the gate whose flat part is ``window`` (earliest, latest echo centre) widened by
    ``margin`` at each end."""
    if not 0.0 <= float(taper) < 1.0:
        raise ValueError(f"taper must be in [0, 1); got {taper}")
    w0, w1 = (float(v) for v in np.asarray(window.to("us").magnitude, dtype=float).reshape(2))
    m = float(margin.to("us").magnitude)
    edge = 0.5 * float(taper) * (w1 - w0 + 2 * m) / (1.0 - float(taper))
    return Q_([w0 - m - edge, w1 + m + edge], "us")


@quantities(fs="[frequency]", t0="[time]", gate="[time]")
def gate_window(n_samples: int, fs: Quantity, t0: Quantity, gate: Quantity | None = None,
                taper: float = 0.25) -> np.ndarray:
    """(T,) gate weights at the sample times t0 + n / fs. ``gate`` None is the whole record."""
    if gate is None:
        return np.ones(int(n_samples))
    if not 0.0 <= float(taper) <= 1.0:
        raise ValueError(f"taper must be in [0, 1]; got {taper}")
    t = float(t0.to("us").magnitude) + np.arange(int(n_samples)) / float(fs.to("MHz").magnitude)
    g0, g1 = _span_us(gate)
    edge = 0.5 * float(taper) * (g1 - g0)
    w = np.where((t >= g0) & (t <= g1), 1.0, 0.0)
    if edge > 0:
        rise = (t >= g0) & (t < g0 + edge)
        fall = (t > g1 - edge) & (t <= g1)
        w[rise] = 0.5 * (1.0 - np.cos(np.pi * (t[rise] - g0) / edge))
        w[fall] = 0.5 * (1.0 - np.cos(np.pi * (g1 - t[fall]) / edge))
    return w


def _kernel(n_samples: int, fs: Quantity, f0: Quantity, t0: Quantity, gate, taper: float, pulse_gain: Quantity) -> np.ndarray:
    """(T,) w_n exp(-2 pi i f0 t_n) dt / P: the row that turns a trace into its matrix entry."""
    fs_mhz = float(fs.to("MHz").magnitude)
    t = float(t0.to("us").magnitude) + np.arange(int(n_samples)) / fs_mhz
    w = gate_window(n_samples, fs, t0, gate, taper)
    return w * np.exp(-2j * np.pi * float(f0.to("MHz").magnitude) * t) / (fs_mhz * float(pulse_gain.to("us").magnitude))


@quantities(fs="[frequency]", f0="[frequency]", t0="[time]", gate="[time]", pulse_gain="[time]")
def demodulate(traces: np.ndarray, fs: Quantity, f0: Quantity, *, t0: Quantity, gate: Quantity | None = None,
               taper: float = 0.25, pulse_gain: Quantity = Q_(1.0, "us")) -> np.ndarray:
    """(..., T) real traces -> (...) complex entries. ``t0`` is the time of the first sample
    after the transmit; ``gate`` is (start, stop) or None for the whole record."""
    y = np.asarray(traces)
    k = _kernel(y.shape[-1], fs, f0, t0, gate, taper, pulse_gain)
    if np.iscomplexobj(y):
        return y @ k
    return (y @ k.real) + 1j * (y @ k.imag)          # two real products: no complex copy of the traces


@quantities(fs="[frequency]", t0="[time]", gate="[time]", pulse_gain="[time]")
def entry_sigma(sample_sigma: float, n_samples: int, fs: Quantity, *, t0: Quantity, gate: Quantity | None = None,
                taper: float = 0.25, pulse_gain: Quantity = Q_(1.0, "us")) -> float:
    """Root-mean-square modulus of one demodulated entry under white sample noise of standard
    deviation ``sample_sigma`` (same unit as the traces)."""
    w = gate_window(n_samples, fs, t0, gate, taper)
    return float(sample_sigma) * float(np.sqrt(np.sum(w**2))) / (float(fs.to("MHz").magnitude) * float(pulse_gain.to("us").magnitude))


def lock_in(frames: np.ndarray, reference) -> np.ndarray:
    """Least-squares slope of ``frames`` (F, ...) against ``reference`` (F,), the state of each
    frame (0 = rest, 1 = displaced; any real sequence that is not constant). For balanced
    on/off frames this is mean(on) - mean(off)."""
    r = np.asarray(reference, dtype=float).reshape(-1)
    y = np.asarray(frames)
    if y.shape[0] != r.size:
        raise ValueError(f"{y.shape[0]} frames but {r.size} reference values")
    d = r - r.mean()
    den = float(np.sum(d**2))
    if den == 0.0:
        raise ValueError("the reference is constant: nothing to lock in to")
    return np.tensordot(d, y, axes=(0, 0)) / den


def lock_in_sigma(sigma_entry: float, reference) -> float:
    """Entry noise of :func:`lock_in` when every frame carries ``sigma_entry``: 2 sigma / sqrt(F)
    for F balanced on/off frames."""
    r = np.asarray(reference, dtype=float).reshape(-1)
    den = float(np.sum((r - r.mean()) ** 2))
    if den == 0.0:
        raise ValueError("the reference is constant: nothing to lock in to")
    return float(sigma_entry) / np.sqrt(den)


def quantise(traces: np.ndarray, bits: int, full_scale: float) -> np.ndarray:
    """Mid-tread ADC: ``bits`` bits over [-full_scale, +full_scale), clipped; returns the
    quantised values in the unit of the traces. One step is full_scale / 2**(bits - 1)."""
    if int(bits) < 2:
        raise ValueError("an ADC needs at least 2 bits")
    if not float(full_scale) > 0:
        raise ValueError("full_scale must be positive")
    half = 2 ** (int(bits) - 1)
    lsb = float(full_scale) / half
    return np.clip(np.rint(np.asarray(traces, dtype=float) / lsb), -half, half - 1) * lsb


def lsb(bits: int, full_scale: float) -> float:
    """One quantisation step of :func:`quantise`."""
    return float(full_scale) / 2 ** (int(bits) - 1)


def quantise_mean(traces: np.ndarray, bits: int, full_scale: float, dither_sigma: float) -> np.ndarray:
    """E[quantise(traces + n)] for Gaussian dither n of standard deviation ``dither_sigma``: what
    an average over infinitely many dithered frames converges to. Exact (clipping included):
    for an integer code K, E[K] = lowest + sum_k P(K >= k), and P(K >= k) is a normal tail.

    This is the ADC's mean transfer curve. Without dither it is the staircase; with dither of
    s steps it is a line plus a ripple of exp(-2 pi**2 s**2) / pi steps (2e-3 at s = 0.5), which
    is why a change far below one step survives averaging only if the dither is there."""
    from scipy.special import ndtr

    if not float(dither_sigma) > 0:
        return quantise(traces, bits, full_scale)
    half = 2 ** (int(bits) - 1)
    step = lsb(bits, full_scale)
    lo, hi = -half, half - 1
    v = np.asarray(traces, dtype=float) / step
    s = float(dither_sigma) / step
    reach = int(np.ceil(7.0 * s)) + 1                      # thresholds further than this are certain (1e-12)
    k0 = np.rint(v)
    mean = lo + np.clip(k0 - reach - lo, 0, hi - lo)       # thresholds lo+1 .. k0-reach: surely passed
    for j in range(-reach + 1, reach + 1):
        k = k0 + j
        mean = mean + np.where((k > lo) & (k <= hi), ndtr((v - k + 0.5) / s), 0.0)
    return mean * step


# -- recordings (asterism.io): three more ways into the same matrix --------------------------
#
# A recording is not always real traces of one transmit per element under one range gate.
# The functions below are additions; nothing above this line was changed for them.

def _gate_about(t_rel: np.ndarray, length_us: float, taper: float) -> np.ndarray:
    """The weights of :func:`gate_window` for a gate of ``length_us`` centred on zero, at the
    times ``t_rel`` (any shape): one on the flat part, raised-cosine ends, zero outside."""
    if not 0.0 <= float(taper) <= 1.0:
        raise ValueError(f"taper must be in [0, 1]; got {taper}")
    if not float(length_us) > 0:
        raise ValueError(f"a gate needs a positive length; got {length_us:g} us")
    g0, g1 = -0.5 * float(length_us), 0.5 * float(length_us)
    edge = 0.5 * float(taper) * (g1 - g0)
    w = np.where((t_rel >= g0) & (t_rel <= g1), 1.0, 0.0)
    if edge > 0:
        rise = (t_rel >= g0) & (t_rel < g0 + edge)
        fall = (t_rel > g1 - edge) & (t_rel <= g1)
        w = np.where(rise, 0.5 * (1.0 - np.cos(np.pi * (t_rel - g0) / edge)), w)
        w = np.where(fall, 0.5 * (1.0 - np.cos(np.pi * (g1 - t_rel) / edge)), w)
    return w


@quantities(fs="[frequency]", f0="[frequency]", t0="[time]", centre="[time]", length="[time]", pulse_gain="[time]")
def demodulate_about(traces: np.ndarray, fs: Quantity, f0: Quantity, *, t0: Quantity, centre: Quantity, length: Quantity,
                     taper: float = 0.25, pulse_gain: Quantity = Q_(1.0, "us")) -> np.ndarray:
    """(..., T) traces -> (...) entries, each through its own gate of ``length`` centred on
    ``centre`` (one time per trace, broadcast against the leading axes; so is ``t0``).

    A common range gate admits every scatterer on the shell of that range: in a volume that is
    speckle from all directions on top of the target. With ``centre`` the two-way delay of each
    Tx-Rx pair to one point, the gate follows the point's echo from pair to pair and a
    scatterer elsewhere on the shell is kept only by the pairs for which it is also a gate
    length from the point. The entry is the same Fourier integral as :func:`demodulate`, phase
    referred to the transmit, and equals it when every trace has the same centre. The traces
    may be real or complex (baseband samples: pass f0 - f_demod and halve, as
    :func:`demodulate_iq` does). A gate that runs off the record is cut there."""
    y = np.asarray(traces)
    lead, n_t = y.shape[:-1], y.shape[-1]
    fs_mhz, f0_mhz = float(fs.to("MHz").magnitude), float(f0.to("MHz").magnitude)
    length_us = float(length.to("us").magnitude)
    t_first = np.broadcast_to(np.asarray(t0.to("us").magnitude, dtype=float), lead)
    mid = np.broadcast_to(np.asarray(centre.to("us").magnitude, dtype=float), lead)
    half = int(np.ceil(0.5 * length_us * fs_mhz)) + 1
    idx = np.rint((mid - t_first) * fs_mhz).astype(np.int64)[..., None] + np.arange(-half, half + 1)
    inside = (idx >= 0) & (idx < n_t)
    t = t_first[..., None] + idx / fs_mhz
    w = _gate_about(t - mid[..., None], length_us, taper) * inside
    seg = np.take_along_axis(y, np.clip(idx, 0, n_t - 1), axis=-1)
    return np.sum(seg * (w * np.exp(-2j * np.pi * f0_mhz * t)), axis=-1) / (fs_mhz * float(pulse_gain.to("us").magnitude))


@quantities(fs="[frequency]", f0="[frequency]", t0="[time]", f_demod="[frequency]", gate="[time]", pulse_gain="[time]")
def demodulate_iq(iq: np.ndarray, fs: Quantity, f0: Quantity, *, t0: Quantity, f_demod: Quantity,
                  gate: Quantity | None = None, taper: float = 0.25, pulse_gain: Quantity = Q_(1.0, "us")) -> np.ndarray:
    """(..., T) complex baseband samples -> (...) entries: what :func:`demodulate` gives for the
    real traces the samples stand for.

    ``iq`` is the analytic signal mixed down by ``f_demod``: trace(t) = Re[iq(t) exp(2 pi i
    f_demod t)], sampled at ``fs`` (which may be far below twice the carrier). The Fourier
    integral of the real trace at f0 is half that of the analytic signal -- the other half is
    the negative-frequency image, which a gate of many cycles does not see -- so the entry is

        (dt / P) * sum_n w_n (1/2) iq(t_n) exp(-2 pi i (f0 - f_demod) t_n).
    """
    b = np.asarray(iq)
    if not np.iscomplexobj(b):
        raise ValueError("demodulate_iq needs complex baseband samples; real traces go through demodulate")
    fs_mhz = float(fs.to("MHz").magnitude)
    t = float(t0.to("us").magnitude) + np.arange(b.shape[-1]) / fs_mhz
    w = gate_window(b.shape[-1], fs, t0, gate, taper)
    shift = float(f0.to("MHz").magnitude) - float(f_demod.to("MHz").magnitude)
    k = 0.5 * w * np.exp(-2j * np.pi * shift * t) / (fs_mhz * float(pulse_gain.to("us").magnitude))
    return b @ k


def hadamard_decode(encoded: np.ndarray, weights: np.ndarray, axis: int = 0) -> np.ndarray:
    """Element-by-element data from encoded transmits.

    Event k fires every element e with the weight ``weights[k, e]`` (a row of a Hadamard matrix
    times the pulse polarity, or any other basis), so along ``axis`` the data are
    encoded[k] = sum_e weights[k, e] element[e], traces or matrix entries alike: the front end
    is linear. The elements are recovered by least squares (the pseudo-inverse; W^T / N for a
    Hadamard basis). An element that never fires comes back as zeros; a basis that does not
    determine the elements that do fire is refused."""
    W = np.asarray(weights)
    if W.ndim != 2:
        raise ValueError(f"weights must be (events, elements); got {W.shape}")
    x = np.moveaxis(np.asarray(encoded), axis, 0)
    if x.shape[0] != W.shape[0]:
        raise ValueError(f"{x.shape[0]} encoded events but {W.shape[0]} rows of weights")
    fires = np.any(W != 0, axis=0)
    rank = int(np.linalg.matrix_rank(W[:, fires])) if fires.any() else 0
    if rank < int(fires.sum()):
        raise ValueError(f"the transmit basis has rank {rank} for {int(fires.sum())} firing elements: "
                         "they cannot be told apart")
    out = np.zeros((W.shape[1],) + x.shape[1:], dtype=np.result_type(x.dtype, W.dtype, np.float64))
    out[fires] = np.tensordot(np.linalg.pinv(W[:, fires]), x, axes=(1, 0))
    return np.moveaxis(out, 0, axis)
