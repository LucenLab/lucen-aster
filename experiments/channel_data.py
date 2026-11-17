"""The channel path for E11 and E12: config -> synthesiser -> front end -> raw Tx-Rx matrix.

    scatterers --synth.fmc--> (M, Q, T) traces --acquisition.frontend--> (M, Q) matrix

Settings come from the ``acquisition:`` and ``synth:`` blocks of an experiment config (never
from base.yaml). The gate is checked against the medium before every synthesis: an echo
centre closer than ``GATE_MARGIN_SIGMAS`` pulse lengths to the end of the gate's flat part
would make the gated-plumbing tolerance (1e-6) meaningless, so it is an error, not a number.

The same medium through ``forward.steering`` at one frequency, the cross-check that shares
nothing with the synthesiser or the front end but the geometry, is
``asterism.tissue.medium.direct_matrix``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asterism.acquisition import frontend
from asterism.geometry.array import Aperture
from asterism.synth.fmc import Pulse, echo_window, sample_times, synthesise
from asterism.synth.scatter import Scatterers
from asterism.units import Q_, Quantity

GATE_MARGIN_SIGMAS = 6.0        # echo centre to the end of the gate's flat part, in sigma_t


@dataclass(frozen=True)
class Acquisition:
    fs: Quantity
    f0: Quantity
    c: Quantity
    record: Quantity             # (2,) [time]
    gate: Quantity | None        # (2,) [time]; None = the whole record
    taper: float
    bandwidth: float

    @property
    def pulse(self) -> Pulse:
        return Pulse(self.f0, self.bandwidth)

    @property
    def t0(self) -> Quantity:
        return Q_(float(self.record.to("us").magnitude[0]), "us")

    @property
    def n_samples(self) -> int:
        return int(sample_times(self.fs, self.record).magnitude.size)


def acquisition(cfg: dict) -> Acquisition:
    ac, aq, sy = cfg["acoustics"], cfg["acquisition"], cfg.get("synth", {}) or {}
    gate = aq.get("gate_us")
    return Acquisition(fs=Q_(float(aq["fs_mhz"]), "MHz"), f0=Q_(float(ac["frequency_mhz"]), "MHz"),
                       c=Q_(float(ac["sound_speed_m_s"]), "m/s"),
                       record=Q_([float(v) for v in aq["record_us"]], "us"),
                       gate=None if gate is None else Q_([float(v) for v in gate], "us"),
                       taper=float(aq.get("taper", 0.25)), bandwidth=float(sy.get("bandwidth", 0.6)))


def check_gate(acq: Acquisition, ap: Aperture, medium: Scatterers) -> None:
    """Raise unless every echo centre lies GATE_MARGIN_SIGMAS pulse lengths inside the flat part."""
    if acq.gate is None:
        return
    lo, hi = echo_window(ap, ap, medium, acq.c).to("us").magnitude
    f0, f1 = frontend.flat_part(acq.gate, acq.taper).to("us").magnitude
    margin = GATE_MARGIN_SIGMAS * acq.pulse.sigma_t_us
    if lo - margin < f0 or hi + margin > f1:
        raise ValueError(f"echoes at {lo:.2f}-{hi:.2f} us are not {margin:.2f} us inside the gate's flat part "
                         f"{f0:.2f}-{f1:.2f} us")


def channel_traces(acq: Acquisition, ap: Aperture, medium: Scatterers, gain_tx=None, gain_rx=None) -> np.ndarray:
    """(M, Q, T) noise-free traces of ``medium`` through the element gains."""
    check_gate(acq, ap, medium)
    return synthesise(ap, ap, medium, acq.fs, acq.f0, acq.record, acq.c, bandwidth=acq.bandwidth,
                      gain_tx=gain_tx, gain_rx=gain_rx)


def demodulate(acq: Acquisition, traces: np.ndarray, *, gated: bool = True) -> np.ndarray:
    return frontend.demodulate(traces, acq.fs, acq.f0, t0=acq.t0, gate=acq.gate if gated else None,
                               taper=acq.taper, pulse_gain=acq.pulse.gain)


def channel_matrix(acq: Acquisition, ap: Aperture, medium: Scatterers, gain_tx=None, gain_rx=None, *,
                   gated: bool = True) -> np.ndarray:
    """(M, Q) matrix of ``medium`` through synthesiser and front end."""
    return demodulate(acq, channel_traces(acq, ap, medium, gain_tx, gain_rx), gated=gated)


def entry_sigma(acq: Acquisition, sample_sigma: float, *, gated: bool = True) -> float:
    return frontend.entry_sigma(sample_sigma, acq.n_samples, acq.fs, t0=acq.t0, gate=acq.gate if gated else None,
                                taper=acq.taper, pulse_gain=acq.pulse.gain)
