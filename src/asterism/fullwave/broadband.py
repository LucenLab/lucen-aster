"""What a depth gate does to the rank of a point target's Tx-Rx matrix behind a skull.

At one frequency the matrix of a point target is a(f) a(f)^T: rank one whatever the skull
does, reverberation included (E.7 is a statement about one frequency). An acquisition is a
pulse and a depth gate. Let T_m(f) = G_true[m] / G_ref[m] be the skull's transfer function
on element m's path to the target (reference: the homogeneous fluid on the same grid, so the
free-space delay and the grid's dispersion are divided out). With every trace aligned on the
target's free-space two-way delay, gated by a window w centred on the echo and demodulated
at f0, the gated matrix is, up to the free-space factors that cannot change its rank,

    Y = sum_f W(f) S(f) T(f) T(f)^T,      W(f) = integral w(t - t_c) exp(i 2 pi (f - f0) t) dt,

S being the pulse spectrum. Two limits follow without computing anything. A gate as long as
the record makes W a spike at f0 and Y = S(f0) T(f0) T(f0)^T: rank one, the single-frequency
statement. A short gate averages T(f) T(f)^T over a band of about 1 / gate: Y is rank one only
if every T_m(f) has the same dependence on f across that band. Reverberation in the bone
(ripples of T_m with a period c_bone / 2d that differs from element to element), absorption
that grows with frequency over path lengths that differ, and even a plain delay that differs
between elements all break that. :func:`remove_delays` takes the last one out (the traces
aligned on each element's own arrival instead of the free-space one), to show what is left.

The frequencies must be uniformly spaced: the synthesised trace is then periodic with period
1 / spacing, and a gate must be shorter than that.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, quantities

N_TIME = 4096           # samples of one period of the synthesised trace


def _grid(frequencies: Quantity) -> tuple:
    f = np.asarray(frequencies.to("Hz").magnitude, dtype=float)
    if f.ndim != 1 or f.size < 3 or not np.allclose(np.diff(f), f[1] - f[0], rtol=1e-9):
        raise ValueError("frequencies must be at least three uniformly spaced values")
    return f, 1.0 / float(f[1] - f[0])


@quantities(frequencies="[frequency]")
def pulse_spectrum(frequencies: Quantity) -> np.ndarray:
    """A raised-cosine (Hann) amplitude spectrum over the span of ``frequencies``: zero just
    outside the first and last one, so the synthesised pulse has no truncation ripple. Its
    -6 dB width is half the span."""
    f, _ = _grid(frequencies)
    step = f[1] - f[0]
    u = (f - (f[0] - step)) / (f[-1] + step - (f[0] - step))
    return np.sin(np.pi * u) ** 2


def _tukey(t: np.ndarray, length: float, taper: float) -> np.ndarray:
    """Tukey window of the given length centred on t = 0 (taper: tapered share of the length)."""
    x = np.abs(t) / (length / 2.0)
    w = np.where(x <= 1.0, 1.0, 0.0)
    if taper > 0:
        edge = (x > 1.0 - taper) & (x <= 1.0)
        w = np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (x - (1.0 - taper)) / taper)), w)
    return w


@quantities(frequencies="[frequency]", f0="[frequency]", gate="[time]", centre="[time]")
def gate_weights(frequencies: Quantity, f0: Quantity, gate: Quantity, centre: Quantity, *, taper: float = 0.25) -> np.ndarray:
    """W(f): what a gate of length ``gate`` centred at ``centre`` followed by demodulation at
    ``f0`` does to each frequency of the aligned echo, normalised by the gate's own area.

    The integral runs over one period of the synthesised trace, centred on the gate. A gate
    of the full period with ``taper = 0`` gives W = 1 at f0 and 0 elsewhere when f0 is one of
    the frequencies: the single-frequency limit."""
    f, period = _grid(frequencies)
    length = float(gate.to("s").magnitude)
    if not 0.0 < length <= period * (1.0 + 1e-9):
        raise ValueError(f"the gate must be shorter than the period of the synthesis, {period * 1e6:.3g} us")
    tc = float(centre.to("s").magnitude)
    t = (np.arange(N_TIME) - N_TIME // 2) * (period / N_TIME)
    w = _tukey(t, min(length, period), float(taper))
    if length >= period * (1.0 - 1e-9) and taper == 0:
        w = np.ones_like(t)
    phase = np.exp(2j * np.pi * np.outer(f - float(f0.to("Hz").magnitude), t + tc))
    return (phase @ w) / np.sum(w)


@quantities(frequencies="[frequency]")
def echo_centre(T: np.ndarray, frequencies: Quantity, spectrum: np.ndarray) -> Quantity:
    """Time of the envelope peak of the aligned echo, summed coherently over the aperture
    (sum over elements on transmit and on receive), within one period around t = 0."""
    f, period = _grid(frequencies)
    t = (np.arange(N_TIME) - N_TIME // 2) * (period / N_TIME)
    summed = spectrum * np.sum(T, axis=1) ** 2
    trace = np.exp(2j * np.pi * np.outer(t, f)) @ summed
    return Q_(float(t[int(np.argmax(np.abs(trace)))]), "s")


@quantities(frequencies="[frequency]")
def remove_delays(T: np.ndarray, frequencies: Quantity, spectrum: np.ndarray) -> tuple:
    """(T with each element's own delay removed, the delays in seconds).

    The delay of element m is minus the slope of its unwrapped phase against 2 pi f, fitted
    with the pulse spectrum as weight. Removing it is aligning each trace on that element's
    arrival rather than on the free-space one; it is not a gain (its phase depends on f)."""
    f, _ = _grid(frequencies)
    phase = np.unwrap(np.angle(T), axis=0)
    wgt = spectrum / spectrum.sum()
    fm = np.sum(wgt * f)
    slope = (wgt * (f - fm)) @ (phase - (wgt @ phase)[None, :]) / np.sum(wgt * (f - fm) ** 2)
    delays = -slope / (2.0 * np.pi)
    return T * np.exp(2j * np.pi * np.outer(f - fm, delays)), delays


def gated_matrix(T: np.ndarray, spectrum: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Y = sum_f W(f) S(f) T(f) T(f)^T for ``T`` of shape (F, M): the (M, M) gated matrix."""
    return np.einsum("f,fm,fq->mq", np.asarray(weights) * np.asarray(spectrum), T, T)


def singular_ratio(Y: np.ndarray) -> float:
    """s2 / s1 of the gated matrix: zero for a rank-one matrix."""
    s = np.linalg.svd(Y, compute_uv=False)
    return float(s[1] / s[0]) if s[0] > 0 else float("nan")


@quantities(frequencies="[frequency]", f0="[frequency]", gates="[time]")
def gate_rank(T: np.ndarray, frequencies: Quantity, f0: Quantity, gates: Quantity, *, taper: float = 0.25,
              align_elements: bool = False) -> dict:
    """s2 / s1 of the gated matrix for each gate length, the gate centred on the echo.

    ``T``: (F, M) transfer functions; ``align_elements`` removes each element's own delay
    first. Returns {"s2_over_s1": [...], "centre_s": the gate centre, "delays_s": the
    per-element delays (removed or not), "full_record": s2/s1 of the whole period with no
    taper -- the single-frequency limit, zero to roundoff when f0 is one of the frequencies}."""
    spectrum = pulse_spectrum(frequencies)
    aligned, delays = remove_delays(T, frequencies, spectrum)
    used = aligned if align_elements else T
    centre = echo_centre(used, frequencies, spectrum)
    _, period = _grid(frequencies)
    ratios = [singular_ratio(gated_matrix(used, spectrum, gate_weights(frequencies, f0, Q_(float(g), "s"), centre, taper=taper)))
              for g in np.atleast_1d(gates.to("s").magnitude)]
    whole = gate_weights(frequencies, f0, Q_(period, "s"), centre, taper=0.0)
    return {"s2_over_s1": ratios, "centre_s": float(centre.to("s").magnitude), "delays_s": delays,
            "full_record": singular_ratio(gated_matrix(used, spectrum, whole))}
