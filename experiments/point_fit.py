"""The point-target fit: where a target is, how fast sound travels to it, and when time zero was.

    tau_mq = (d_m + d_q) / c + t_off        the arrival of the echo of pair (m, q)

``t_off`` is how much later an echo arrives on the recording's clock than geometry says.

A wire in a tissue phantom is not bright trace by trace: at its arrival time a single trace
also holds the speckle of the whole shell of that range, about as strong as the wire (measured
on the Stanford phantom: the wire stands 33 dB over the image background, which is the
coherent gain of 2,048 pairs and nothing more). The delay of one pair's echo is therefore
noise, and so is a least-squares fit to such delays -- the first version of this fit, which
tests/test_recording.py now holds to a wire in speckle. Everything here is read from sums
over the aperture instead:

  position, c   maximise the focused energy sum_k |B_k|^2, B_k = sum over pairs of the gated
                echo at frequency f_k with the model's delay taken out. A common delay is a
                common phase at each frequency and drops out: this is the wavefront's
                curvature alone.
  t_off         the group delay of the focused echo: the phase step of B_k between
                neighbouring frequencies. A single frequency cannot see it.
  per element   the phase at f0 of the echo summed over the other side (receive elements for a
                transmit element and the reverse), against the phase of the whole sum, as a
                delay: what one delay per element would have to absorb.

The gate follows the model: it is re-centred after every pass, four times longer on the first
pass so that an unknown time zero is caught.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from asterism.acquisition import frontend
from asterism.io.recording import RawRecording
from asterism.units import Q_, Quantity, quantities

FIRST_PASS_GATE = 4.0          # the first pass's gate, in gates: time zero is not known yet
MOVE_LIMIT_UM = 5000.0         # a pass may not move the target further than this


def gated_spectra(rec: RawRecording, frame: int, centre_us: np.ndarray, length: Quantity, taper: float,
                  freqs_mhz, max_bytes: float = 2.5e8) -> np.ndarray:
    """(frequencies, events, channels): the Fourier integral of every kept trace through a gate
    of ``length`` about ``centre_us`` (events, channels), at each frequency, with the phase
    referred to the gate centre -- so an echo ``d`` after the centre has the phase -2 pi f d."""
    t0 = np.asarray(rec.t0.to("us").magnitude, dtype=float)
    centre = np.where(np.isfinite(centre_us), centre_us, 0.0)
    out = np.zeros((len(freqs_mhz), rec.n_events, rec.n_channels), dtype=complex)
    step = max(1, int(max_bytes // (rec.n_channels * rec.n_samples * 8)))
    f_d = float(rec.f_demod.to("MHz").magnitude) if rec.iq else 0.0
    for s in range(0, rec.n_events, step):
        ev = np.arange(s, min(s + step, rec.n_events))
        y = rec.traces(frame, ev)
        for i, f in enumerate(freqs_mhz):
            z = frontend.demodulate_about(y, rec.fs, Q_(float(f) - f_d, "MHz"), t0=Q_(t0[ev][:, None], "us"),
                                          centre=Q_(centre[ev], "us"), length=length, taper=taper)
            if rec.iq:                                   # half: the real trace's Fourier integral (demodulate_iq)
                z = 0.5 * z
            out[i, ev] = z * np.exp(2j * np.pi * float(f) * centre[ev])
    out[:, np.asarray(rec.event_elements) < 0] = 0.0
    return out


@quantities(start="[length]", c="[length]/[time]")
def fit_point(rec: RawRecording, start: Quantity, *, frame: int = 0, c: Quantity | None = None, fit_c: bool = False,
              periods: float = 8.0, taper: float = 0.25, span: float = 0.2, n_freq: int = 7, floor: float = 0.1,
              passes: int = 4) -> dict:
    """Locate a point target, its sound speed (with ``fit_c``; held at ``c``, or the scanner's,
    otherwise) and the time-zero offset, from ``start`` (3,), within a coarse pixel of it.

    The gate is ``periods`` periods of f0 long; the gated echo is taken at ``n_freq``
    frequencies over f0 (1 +- ``span``). See the module docstring for what is read from what.

    Returns a dict: position_um, c_m_s, t_off_us; element_rms_us and element_max_us (the
    per-element residual phase at f0 as a delay, over the elements whose summed echo is at
    least ``floor`` of the strongest; transmit and receive profiles together);
    element_group_rms_us (the same from the group delay: noisier, and not blind to whole
    periods); pair_phase_rms_rad (pair by pair, speckle and all); coherence (|sum| / sum|.| of
    the compensated matrix: 1 for a lone point); the two profiles; the pair count."""
    pos = rec.aperture.positions.to("um").magnitude
    normals = np.asarray(rec.aperture.normals, dtype=float)
    f0 = float(rec.f0.to("MHz").magnitude)
    freqs = f0 * (1.0 + float(span) * np.linspace(-1.0, 1.0, int(n_freq)))
    df = float(freqs[1] - freqs[0])
    mid = len(freqs) // 2
    tx_el = rec.transmit_element()
    els = np.asarray(rec.event_elements)
    has = els >= 0
    rx_el = np.clip(els, 0, None)
    coords = [0, 2] if np.ptp(pos[:, 1]) == 0 else [0, 1, 2]
    nc = len(coords)
    p = np.asarray(start.to("um").magnitude, dtype=float).reshape(3).copy()
    cc = float((rec.c if c is None else c).to("um/us").magnitude)
    t_off = 0.0
    unit = np.array([100.0] * nc + [1e-3] * int(fit_c))            # the search works in 100 um and 0.1 % of c

    def geometry(p_now, c_now):
        sep = p_now[None, :] - pos
        dist = np.linalg.norm(sep, axis=1)
        facing = np.clip(np.einsum("mj,mj->m", sep, normals) / dist, 0.0, None)
        tau = (dist[tx_el][:, None] + dist[rx_el]) / c_now
        return tau, np.where(has, facing[tx_el][:, None] * facing[rx_el], 0.0)

    def focused(z, tau, tau_ref, w):
        """B_k: the gated echoes with the model's delay taken out, summed over the pairs."""
        return np.einsum("kec,kec->k", z, w[None] * np.exp(2j * np.pi * freqs[:, None, None] * (tau - tau_ref)[None]))

    for it in range(int(passes)):
        # the weights (how squarely each element faces the target) are those of the pass's start:
        # were they to move with the trial position, a deeper target would score higher for facing
        # the elements better, by as much as the curvature tells depths apart
        tau_ref, w_ref = geometry(p, cc)
        gate = Q_((FIRST_PASS_GATE if it == 0 else 1.0) * float(periods) / f0, "us")
        z = gated_spectra(rec, frame, tau_ref + t_off, gate, taper, freqs)

        def defocus(q, p0=p.copy(), c0=cc, z=z, tau_ref=tau_ref, w_ref=w_ref):
            step = q * unit
            if np.linalg.norm(step[:nc]) > MOVE_LIMIT_UM or (fit_c and abs(step[nc]) > 0.15):
                return 0.0
            p_now = p0.copy()
            p_now[coords] += step[:nc]
            tau, _ = geometry(p_now, c0 * (1.0 + step[nc]) if fit_c else c0)
            return -float(np.sum(np.abs(focused(z, tau, tau_ref, w_ref)) ** 2))

        simplex = np.concatenate([np.zeros((1, unit.size)), np.diag([1.5] * nc + [5.0] * int(fit_c))])
        sol = minimize(defocus, np.zeros(unit.size), method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-10 * abs(defocus(np.zeros(unit.size))),
                                "maxiter": 600 * unit.size})
        p[coords] += sol.x[:nc] * unit[:nc]
        if fit_c:
            cc *= 1.0 + sol.x[nc] * unit[nc]
        tau, _ = geometry(p, cc)
        b = focused(z, tau, tau_ref, w_ref)
        t_off += -float(np.angle(np.sum(b[1:] * np.conj(b[:-1])))) / (2.0 * np.pi * df)

    # measured once more with the gate on the fitted model: what is left
    tau, w = geometry(p, cc)
    z = gated_spectra(rec, frame, tau + t_off, Q_(float(periods) / f0, "us"), taper, freqs)
    comp = np.stack([rec.assemble(z[k] * w, "first") for k in range(len(freqs))])       # (k, transmits, elements)
    whole = comp.sum(axis=(1, 2))
    sides = (comp.sum(axis=2), comp.sum(axis=1))                                       # transmit, receive profiles
    out_phase, out_group, kept, weight = [], [], [], []
    for side in sides:
        strong = np.abs(side[mid]) >= float(floor) * np.abs(side[mid]).max()
        weight.append(np.abs(side[mid]) / np.abs(side[mid]).max())
        phase = np.angle(side[mid] * np.conj(whole[mid])) / (2.0 * np.pi * f0)
        lag = np.sum(side[1:] * np.conj(side[:-1]), axis=0) * np.conj(np.sum(whole[1:] * np.conj(whole[:-1])))
        group = -np.angle(lag) / (2.0 * np.pi * df)
        out_phase.append(np.where(strong, phase, np.nan))
        out_group.append(np.where(strong, group, np.nan))
        kept.append(strong)
    phase_all = np.concatenate([out_phase[0][kept[0]], out_phase[1][kept[1]]])
    group_all = np.concatenate([out_group[0][kept[0]], out_group[1][kept[1]]])
    level = np.concatenate([weight[0][kept[0]], weight[1][kept[1]]])           # each element's echo over the strongest
    power = np.abs(comp[mid]) ** 2
    pair_phase = np.angle(comp[mid] * np.conj(whole[mid]))
    return {"position_um": [float(v) for v in p], "c_m_s": float(Q_(cc, "um/us").to("m/s").magnitude),
            "t_off_us": float(t_off), "element_rms_us": float(np.sqrt(np.mean(phase_all**2))),
            "element_max_us": float(np.max(np.abs(phase_all))),
            "element_rms_strong_us": float(np.sqrt(np.mean(phase_all[level >= 0.5] ** 2))),     # the half that carries it
            "element_rms_weighted_us": float(np.sqrt(np.sum(level**2 * phase_all**2) / np.sum(level**2))),
            "element_group_rms_us": float(np.sqrt(np.mean(group_all**2))),
            "pair_phase_rms_rad": float(np.sqrt(np.sum(power * pair_phase**2) / np.sum(power))),
            "coherence": float(np.abs(whole[mid]) / np.sum(np.abs(comp[mid]))),
            "n_pairs": int(np.count_nonzero(w)), "n_elements_kept": [int(k.sum()) for k in kept],
            "tx_profile_us": [float(v) for v in out_phase[0]], "rx_profile_us": [float(v) for v in out_phase[1]],
            "gate_periods": float(periods), "taper": float(taper), "fit_c": bool(fit_c)}
