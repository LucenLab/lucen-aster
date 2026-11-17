"""E24's rows that need a finite band: a per-element delay, the pulse bandwidth, the range gate.

A phase that does not depend on frequency is the screen. A delay, a pulse and a gate are not:
they act on the trace, so these rows go through the independent path -- ``synth.fmc`` traces,
then the front end -- and only then meet the single-frequency operator. ONE point target at a
time (on axis, where a pilot sits, and off it); no ladder is peeled, the number reported is
the residue the target's matrix leaves against the estimator's template, position and complex
amplitude refitted (the eps_r of mismatch_data.template_residue), before and after ONE
per-element screen is fitted to the on-axis target.

What to expect, and why the three rows are one: the front end's entry is the Fourier integral
of the gated trace at the carrier, so an echo of delay tau contributes exp(-2 pi i f0 tau)
times G(tau), the gate's weight averaged over the pulse envelope at the echo's arrival. While
every echo lies in the flat part of the gate G is 1: a delay is then exactly a phase per
element (a screen absorbs it), and neither the bandwidth nor the gate is seen. Once the pulse
reaches the gate's taper (a short margin, or a long pulse) G falls for the earliest and latest
arrivals, which is an amplitude error that depends on the transmit-receive pair jointly, so no
screen absorbs it.

The gate is set for the ROI: its flat part is the span of echo-centre times of the focal line
over the ROI, widened by a margin at each end. The on-axis target's first echo IS the earliest
of the ROI, so it is the target a short margin cuts first.
"""

from __future__ import annotations

import numpy as np

from asterism.acquisition import frontend
from asterism.calibration.solve import solve_gains
from asterism.estimator import detect, fit
from asterism.estimator.whiten import build_whitener
from asterism.forward.primitives import Centroid
from asterism.geometry.na import k_max
from asterism.synth.fmc import Pulse, echo_window, synthesise
from asterism.synth.scatter import isolated
from asterism.units import Q_

from .forward_data import acoustics, build_aperture, operator_for

BRACKET_UM = 500.0           # the position search of the residue fit, about half a two-way width
BANDWIDTHS = (0.6, 0.42, 0.3, 0.21, 0.15, 0.105, 0.075)        # fractional, -6 dB: the pulse lengthens 8 times
GATE_MARGINS_US = (3.0, 1.0, 0.3, 0.0, -0.3, -1.0, -2.0)        # negative: the flat part starts inside the ROI's echoes


def delayed(traces: np.ndarray, fs_mhz: float, delay_tx_us: np.ndarray, delay_rx_us: np.ndarray) -> np.ndarray:
    """(M, Q, T) traces with trace (m, q) delayed by tau_m + tau_q: a Fourier shift, exact for
    the synthesiser's band-limited records as long as the echo stays inside the record."""
    n = traces.shape[-1]
    f = np.fft.rfftfreq(n, d=1.0 / float(fs_mhz))
    tau = np.asarray(delay_tx_us, dtype=float)[:, None] + np.asarray(delay_rx_us, dtype=float)[None, :]
    return np.fft.irfft(np.fft.rfft(traces, axis=-1) * np.exp(-2j * np.pi * f[None, None, :] * tau[:, :, None]), n=n, axis=-1)


class Bench:
    """The nominal operator of ``e24.channel.n_elements`` elements, and the channel path beside it."""

    def __init__(self, cfg: dict):
        ch, ac = cfg["e24"]["channel"], cfg["acoustics"]
        lam, z, na = acoustics(cfg)
        ap = build_aperture({**cfg, "array": {**cfg["array"], "n_elements": int(ch["n_elements"])}}, lam, z, na)
        self.ap, self.z = ap, z
        self.op0 = operator_for(cfg, ap, lam, z)
        self._null = (Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(lam, na))
        self.W = build_whitener(self.op0, *self._null)
        self.f0, self.c = Q_(float(ac["frequency_mhz"]), "MHz"), Q_(float(ac["sound_speed_m_s"]), "m/s")
        self.fs, self.record = Q_(float(ch["fs_mhz"]), "MHz"), Q_([float(v) for v in ch["record_us"]], "us")
        self.taper, self.bandwidth = float(ch.get("taper", 0.25)), float(ch.get("bandwidth", 0.6))
        self.margin_us = float(ch["gate_margin_us"])
        half = 1000.0 * float(cfg["scene"]["roi_mm"]) / 2
        self.window = echo_window(ap, ap, isolated(Q_([-half, 0.0, half], "um"), z), self.c)

    def matrix(self, x_um: float, *, delays_us=None, bandwidth: float | None = None,
               gate_margin_us: float | None = None) -> np.ndarray:
        """(M, Q) matrix of a unit point target at ``x_um`` through synthesiser and front end:
        every element delayed by ``delays_us`` (the same on transmit and receive), a pulse of
        ``bandwidth``, a gate whose flat part holds the ROI's echoes by ``gate_margin_us``."""
        bw = self.bandwidth if bandwidth is None else float(bandwidth)
        margin = self.margin_us if gate_margin_us is None else float(gate_margin_us)
        traces = synthesise(self.ap, self.ap, isolated(Q_([float(x_um)], "um"), self.z, 1.0), self.fs, self.f0,
                            self.record, self.c, bandwidth=bw)
        if delays_us is not None:
            traces = delayed(traces, float(self.fs.to("MHz").magnitude), delays_us, delays_us)
        gate = frontend.gate_around(self.window, Q_(margin, "us"), self.taper)
        return frontend.demodulate(traces, self.fs, self.f0, t0=Q_(float(self.record.to("us").magnitude[0]), "us"),
                                   gate=gate, taper=self.taper, pulse_gain=Pulse(self.f0, bw).gain)

    def screen(self, Y_pilot: np.ndarray, x_um: float) -> tuple:
        """(operator, null) after one per-element screen is fitted to the target at ``x_um``."""
        pilot = Centroid(Q_(float(x_um), "um"), 1.0 + 0j, -1)
        s = solve_gains(Y_pilot, 1.0 + 0j, self.op0.K(pilot))
        op = self.op0.with_gains(s.g_tx, s.g_rx)
        return op, build_whitener(op, *self._null)

    def residue(self, Y: np.ndarray, x_um: float, op=None, W=None) -> float:
        """eps_r: what the template of ``op`` leaves of the nulled matrix, position and amplitude refitted."""
        op, W = (self.op0, self.W) if op is None else (op, W)
        r = W.apply(Y)
        f = fit.profile_likelihood(r, detect.Candidate(Q_(float(x_um), "um"), 0.0, "centroid", None), op, W, 1.0,
                                   bracket_um=BRACKET_UM)
        return float(np.linalg.norm(r - fit.nulled_model(f, op, W)) / np.linalg.norm(r))


def reach(values, eps, level: float) -> dict:
    """The first value, in the order run (mildest first), at which ``eps`` reaches ``level``,
    linear between neighbours. ``status``: ``bracketed``, ``already at the mildest`` (the first
    value is returned as a bound) or ``not reached`` (the last one is)."""
    values, eps = [float(v) for v in values], [float(e) for e in eps]
    if eps[0] >= level:
        return {"status": "already at the mildest", "value": values[0]}
    for i in range(1, len(values)):
        if eps[i] >= level:
            t = (level - eps[i - 1]) / (eps[i] - eps[i - 1])
            return {"status": "bracketed", "value": values[i - 1] + t * (values[i] - values[i - 1])}
    return {"status": "not reached", "value": values[-1]}


def channel_rows(cfg: dict) -> list:
    """The three rows, each at seven values from the mildest to the most severe (module
    docstring): per value, eps_r of the on-axis target and of the off-axis one without
    calibration, and of the off-axis one after a screen fitted on axis; and the value at which
    each first reaches EPS_R_REF (:func:`reach`)."""
    from experiments.bodies_mismatch import EPS_R_REF

    ch = cfg["e24"]["channel"]
    b = Bench(cfg)
    x_on, x_off = (1000.0 * float(v) for v in ch["x_mm"])
    unit = np.random.default_rng(int(ch.get("seed", 0))).normal(size=b.op0.shape[0])

    def measure(**kw) -> tuple:
        Y_on, Y_off = b.matrix(x_on, **kw), b.matrix(x_off, **kw)
        op, W = b.screen(Y_on, x_on)
        return b.residue(Y_on, x_on), b.residue(Y_off, x_off), b.residue(Y_off, x_off, op, W)

    taus_ns = float(ch["delay_ns"]) * 100.0 ** ((np.arange(7) - 3) / 6)
    spec = (("per-element delay", "ns rms", [float(t) for t in taus_ns], lambda t: {"delays_us": 1e-3 * t * unit}),
            ("pulse bandwidth", "fraction of f0", [float(v) for v in ch.get("bandwidths", BANDWIDTHS)],
             lambda v: {"bandwidth": v}),
            ("range gate margin", "us", [float(v) for v in ch.get("gate_margins_us", GATE_MARGINS_US)],
             lambda v: {"gate_margin_us": v}))
    rows = []
    for name, unit_name, values, kw in spec:
        res = np.array([measure(**kw(v)) for v in values])
        rows.append({"property": name, "unit": unit_name, "values": values, "eps_r": res[:, 0].tolist(),
                     "eps_r_off_axis": res[:, 1].tolist(), "eps_r_after_screen": res[:, 2].tolist(),
                     "threshold": reach(values, res[:, 0], EPS_R_REF),
                     "threshold_off_axis": reach(values, res[:, 1], EPS_R_REF),
                     "threshold_after_screen": reach(values, res[:, 2], EPS_R_REF),
                     "after_screen": (f"nothing to absorb: eps_r stays under {EPS_R_REF:g} without it" if res[:, :2].max() < EPS_R_REF
                                      else f"absorbed: eps_r at most {res[:, 2].max():.1e} off axis" if res[:, 2].max() < EPS_R_REF
                                      else f"not absorbed: eps_r up to {res[:, 2].max():.1e} off axis")})
    return rows
