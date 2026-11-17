"""Two containers: what a scanner kept, and the matrix the estimator works on.

``RawRecording`` is channel data as recorded. One FRAME is a pass through the transmit
sequence; one EVENT of a frame is one firing with what the receive channels then kept, so a
recording is traces indexed (frame, event, channel, sample), and a transmit that a multiplexed
probe had to fire twice to hear every element is two events. Nothing is read until
:meth:`RawRecording.traces` or a matrix is asked for, and then one frame at a time. What it
carries besides the samples: the sampling rate, the transmit centre frequency, the time of the
first kept sample after each firing, the transmit basis (weight and delay of every element in
every transmit), which element each channel of each event holds, a dead-element mask, and an
``asterism.geometry.array.Aperture`` built from the RECORDED element positions and normals.
``c`` is the sound speed the scanner assumed; a measured one is the analyses' business.

``RawRecording.to_matrix`` is the front end: ``acquisition.frontend.demodulate`` under one
range gate (``demodulate_iq`` for baseband samples), or ``demodulate_about`` with a gate that
follows a point's echo from pair to pair; events of the same transmit are merged over their
receive apertures and an encoded basis is decoded (``hadamard_decode``), which gives the
Tx-Rx matrix in element coordinates.

``MatrixRecording`` is the one format the estimator's analysis reads: a header and an array
blocks x M x Q of complex matrices, saved as an ``.npz`` of exactly two entries. The header
is a flat dictionary restricted to ``HEADER_FIELDS``. The restriction is the point: a
simulated rehearsal recording goes through the same format, and a field the format does not
name -- a true position, a seed -- is refused when the recording is made and when it is read.
(``source`` and ``unit`` are free text; what is written there is the writer's responsibility.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..acquisition import frontend
from ..geometry.array import Aperture
from ..units import Q_, Quantity, require_quantity

FORMAT = "asterism-matrix-1"
HEADER_FIELDS = {
    "format": f"the string {FORMAT!r}",
    "f0_mhz": "the frequency each entry is the Fourier integral at, MHz",
    "c_m_s": "the sound speed the geometry is to be read with, m/s (measured where the recording allows it)",
    "tx_positions_um": "(M, 3) positions of the transmit elements, um",
    "tx_normals": "(M, 3) their unit normals",
    "rx_positions_um": "(Q, 3) positions of the receive elements, um",
    "rx_normals": "(Q, 3) their unit normals",
    "gate_us": "[start, stop] of the common range gate after the transmit, us; absent or null: none",
    "gate_about_um": "[x, y, z]: the point whose echo a pairwise gate follows, um",
    "gate_length_us": "length of the pairwise gate, us",
    "taper": "tapered fraction of the gate",
    "block_s": "(blocks,) time of each block after the first, s",
    "block_state": "(blocks,) the stimulus in each block, 0 rest and 1 on: the lock-in reference",
    "dead_tx": "indices of transmit elements known to be dead",
    "dead_rx": "indices of receive elements known to be dead",
    "unit": "unit of an entry (free text)",
    "source": "where the blocks come from (free text)",
}
REQUIRED_FIELDS = ("format", "f0_mhz", "c_m_s", "tx_positions_um", "tx_normals", "rx_positions_um", "rx_normals")
_NPZ_KEYS = ("matrices", "header")


class _EventSubset:
    """A reader that sees only some events of another (``RawRecording.select``)."""

    def __init__(self, reader, events):
        self.reader, self.events = reader, np.asarray(events, dtype=int)

    def __call__(self, frame: int, event: int, start: int, stop: int) -> np.ndarray:
        return self.reader(frame, int(self.events[event]), start, stop)


@dataclass(frozen=True, eq=False)
class RawRecording:
    aperture: Aperture             # recorded element positions and normals
    fs: Quantity                   # sampling rate of the kept samples
    f0: Quantity                   # transmit centre frequency
    c: Quantity                    # the sound speed the scanner assumed
    weights: np.ndarray            # (transmits, elements) the transmit basis: apodisation x pulse polarity
    delays: Quantity               # (transmits, elements) [time] transmit delays
    event_transmit: np.ndarray     # (events,) the transmit each event of a frame fired
    event_elements: np.ndarray     # (events, channels) the element each kept channel holds; -1: nothing
    t0: Quantity                   # (events,) [time] first kept sample after the firing: time zero per transmit
    n_frames: int
    n_samples: int
    reader: Callable               # reader(frame, event, start, stop) -> (channels, stop - start) samples
    dead: np.ndarray               # (elements,) True where an element is known dead
    iq: bool = False               # complex baseband samples, mixed down by f_demod, instead of real traces
    f_demod: Quantity | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, dim in (("fs", "[frequency]"), ("f0", "[frequency]"), ("c", "[length]/[time]"),
                          ("delays", "[time]"), ("t0", "[time]")):
            require_quantity(getattr(self, name), dim, name)
        n_el = self.aperture.n_elements
        w = np.asarray(self.weights)
        if w.ndim != 2 or w.shape[1] != n_el or np.asarray(self.delays.magnitude).shape != w.shape:
            raise ValueError(f"weights and delays must be (transmits, {n_el}); got {w.shape}")
        ev, el = np.asarray(self.event_transmit), np.asarray(self.event_elements)
        if ev.ndim != 1 or el.ndim != 2 or el.shape[0] != ev.size or np.asarray(self.t0.magnitude).shape != ev.shape:
            raise ValueError("event_transmit (events,), event_elements (events, channels) and t0 (events,) disagree")
        if ev.size and (ev.min() < 0 or ev.max() >= w.shape[0] or el.max() >= n_el):
            raise ValueError("an event names a transmit or an element the recording does not have")
        if np.asarray(self.dead).shape != (n_el,):
            raise ValueError(f"dead must be ({n_el},)")
        if self.iq:
            require_quantity(self.f_demod, "[frequency]", "f_demod")

    @classmethod
    def from_arrays(cls, aperture: Aperture, traces: np.ndarray, fs: Quantity, f0: Quantity, c: Quantity,
                    t0: Quantity, *, f_demod: Quantity | None = None, meta: dict | None = None) -> "RawRecording":
        """A recording held in memory: ``traces`` (frames, elements, elements, T), one transmit
        per element and every element kept, first sample at ``t0``. Complex traces are baseband
        samples mixed down by ``f_demod``. What a simulated acquisition is before it is filed."""
        y = np.asarray(traces)
        n = aperture.n_elements
        if y.ndim != 4 or y.shape[1:3] != (n, n):
            raise ValueError(f"traces must be (frames, {n}, {n}, T); got {y.shape}")
        first = float(np.asarray(t0.to("us").magnitude).reshape(-1)[0])
        return cls(aperture=aperture, fs=fs, f0=f0, c=c, weights=np.eye(n), delays=Q_(np.zeros((n, n)), "us"),
                   event_transmit=np.arange(n), event_elements=np.tile(np.arange(n), (n, 1)),
                   t0=Q_(np.full(n, first), "us"), n_frames=int(y.shape[0]), n_samples=int(y.shape[-1]),
                   reader=lambda frame, event, start, stop: y[frame, event][:, start:stop],
                   dead=np.zeros(n, dtype=bool), iq=bool(np.iscomplexobj(y)), f_demod=f_demod, meta=dict(meta or {}))

    # -- sizes ------------------------------------------------------------------------------
    @property
    def n_elements(self) -> int:
        return self.aperture.n_elements

    @property
    def n_transmits(self) -> int:
        return int(np.asarray(self.weights).shape[0])

    @property
    def n_events(self) -> int:
        return int(np.asarray(self.event_transmit).size)

    @property
    def n_channels(self) -> int:
        return int(np.asarray(self.event_elements).shape[1])

    @property
    def shape(self) -> tuple:
        """(frames, transmits, elements, samples): the traces once events are merged."""
        return (int(self.n_frames), self.n_transmits, self.n_elements, int(self.n_samples))

    @property
    def live(self) -> np.ndarray:
        """Indices of the elements not known dead."""
        return np.flatnonzero(~np.asarray(self.dead, dtype=bool))

    @property
    def is_element_basis(self) -> bool:
        """One transmit per element, in element order, unit weight: nothing to decode."""
        w = np.asarray(self.weights)
        return w.shape[0] == w.shape[1] and bool(np.array_equal(w, np.eye(w.shape[0])))

    @property
    def received(self) -> np.ndarray:
        """(transmits, elements) how many events of a frame hold each Tx-Rx pair."""
        count = np.zeros((self.n_transmits, self.n_elements), dtype=int)
        for k, u in enumerate(self.event_transmit):
            els = self.event_elements[k]
            np.add.at(count, (int(u), els[els >= 0]), 1)
        return count

    # -- samples ------------------------------------------------------------------------------
    def traces(self, frame: int, events=None, samples: slice | None = None) -> np.ndarray:
        """(events, channels, samples) as kept, for one frame; read now, not before."""
        if not 0 <= int(frame) < int(self.n_frames):
            raise IndexError(f"frame {frame} of {self.n_frames}")
        start, stop, step = (samples or slice(None)).indices(int(self.n_samples))
        if step != 1:
            raise ValueError("samples must be a contiguous slice")
        events = range(self.n_events) if events is None else events
        return np.stack([self.reader(int(frame), int(k), start, stop) for k in events])

    def _window(self, gate: Quantity | None) -> tuple:
        """Sample range that holds ``gate`` for every event (the whole record without one)."""
        if gate is None:
            return 0, int(self.n_samples)
        fs = float(self.fs.to("MHz").magnitude)
        t0 = np.asarray(self.t0.to("us").magnitude, dtype=float)
        g0, g1 = (float(v) for v in np.asarray(gate.to("us").magnitude, dtype=float).reshape(2))
        lo = int(np.floor((g0 - t0.max()) * fs)) - 1
        hi = int(np.ceil((g1 - t0.min()) * fs)) + 2
        return max(lo, 0), max(min(hi, int(self.n_samples)), max(lo, 0) + 1)

    def transmit_element(self) -> np.ndarray:
        """(events,) the one element each event fired; refused for an encoded basis."""
        w = np.asarray(self.weights)
        if np.any(np.count_nonzero(w, axis=1) != 1):
            raise ValueError("a gate about a point needs one firing element per transmit; decode the traces first")
        return np.argmax(np.abs(w), axis=1)[np.asarray(self.event_transmit)]

    def pair_delays(self, point: Quantity, c: Quantity | None = None) -> np.ndarray:
        """(events, channels) two-way delay of every kept pair to ``point`` (3,), us; NaN where a
        channel holds nothing."""
        x = self.aperture.positions.to("um").magnitude
        p = np.asarray(point.to("um").magnitude, dtype=float).reshape(3)
        d = np.linalg.norm(p[None, :] - x, axis=1) / float((self.c if c is None else c).to("um/us").magnitude)
        els = np.asarray(self.event_elements)
        return d[self.transmit_element()][:, None] + np.where(els >= 0, d[np.clip(els, 0, None)], np.nan)

    def event_matrix(self, frame: int = 0, *, gate: Quantity | None = None, taper: float = 0.25,
                     about: Quantity | None = None, length: Quantity | None = None, c: Quantity | None = None,
                     t_off: Quantity = Q_(0.0, "us"), f0: Quantity | None = None,
                     pulse_gain: Quantity = Q_(1.0, "us"), events=None, max_bytes: float = 2.5e8) -> np.ndarray:
        """(events, channels) complex entries of one frame, event by event as kept.

        ``gate`` (start, stop) is the common range gate of ``frontend.demodulate``; ``about``
        (3,) with ``length`` puts a gate of that length on each pair's two-way delay to the point
        (``frontend.demodulate_about``), read with the sound speed ``c`` and a time-zero
        correction ``t_off`` (an echo arrives at the geometric delay plus ``t_off`` on the
        recording's clock). ``f0`` defaults to the transmit centre frequency."""
        f = self.f0 if f0 is None else f0
        events = np.arange(self.n_events) if events is None else np.asarray(events, dtype=int)
        t0 = np.asarray(self.t0.to("us").magnitude, dtype=float)
        fs_mhz = float(self.fs.to("MHz").magnitude)
        out = np.zeros((events.size, self.n_channels), dtype=complex)
        if about is not None:
            if length is None:
                raise ValueError("a gate about a point needs its length")
            centre = self.pair_delays(about, c) + float(t_off.to("us").magnitude)
            i0, i1 = 0, int(self.n_samples)
        else:
            i0, i1 = self._window(gate)
        step = max(1, int(max_bytes // (self.n_channels * (i1 - i0) * 8)))
        for s in range(0, events.size, step):
            ev = events[s:s + step]
            y = self.traces(frame, ev, slice(i0, i1))
            if about is not None:
                mid = Q_(np.where(np.isfinite(centre[ev]), centre[ev], 0.0), "us")
                first = Q_(t0[ev][:, None], "us")
                if self.iq:
                    out[s:s + step] = 0.5 * frontend.demodulate_about(y, self.fs, f - self.f_demod, t0=first, centre=mid,
                                                                      length=length, taper=taper, pulse_gain=pulse_gain)
                else:
                    out[s:s + step] = frontend.demodulate_about(y, self.fs, f, t0=first, centre=mid, length=length,
                                                                taper=taper, pulse_gain=pulse_gain)
                continue
            for first in np.unique(t0[ev]):                    # one kernel per time zero: usually one
                sel = t0[ev] == first
                start = Q_(float(first) + i0 / fs_mhz, "us")
                if self.iq:
                    out[s:s + step][sel] = frontend.demodulate_iq(y[sel], self.fs, f, t0=start, f_demod=self.f_demod,
                                                                  gate=gate, taper=taper, pulse_gain=pulse_gain)
                else:
                    out[s:s + step][sel] = frontend.demodulate(y[sel], self.fs, f, t0=start, gate=gate, taper=taper,
                                                               pulse_gain=pulse_gain)
        out[np.asarray(self.event_elements)[events] < 0] = 0.0
        return out

    def assemble(self, entries: np.ndarray, overlap: str = "mean") -> np.ndarray:
        """(transmits, elements) from per-event entries (events, channels): events of the same
        transmit are merged over their receive apertures. Where two events hold the same pair,
        ``overlap`` = "mean" averages them (the deposits' own loaders do) and "first" keeps the
        earlier one, so that every entry carries the noise of one firing. A pair no event holds
        stays zero (see :attr:`received`)."""
        if overlap not in ("mean", "first"):
            raise ValueError(f"overlap must be 'mean' or 'first'; got {overlap!r}")
        e = np.asarray(entries)
        total = np.zeros((self.n_transmits, self.n_elements), dtype=e.dtype)
        count = np.zeros((self.n_transmits, self.n_elements), dtype=int)
        for k, u in enumerate(self.event_transmit):
            els = self.event_elements[k]
            ok = els >= 0
            if overlap == "first":
                ok = ok & (count[int(u), np.clip(els, 0, None)] == 0)
            total[int(u), els[ok]] += e[k, ok]
            count[int(u), els[ok]] += 1
        return total / np.maximum(count, 1)

    def select(self, elements) -> "RawRecording":
        """The recording a sub-array would have made: the transmits of ``elements`` alone, and
        those elements on receive, renumbered in the order given. Needs one firing element per
        transmit. Nothing is read; the channels that are dropped are simply not looked at."""
        keep = np.asarray(elements, dtype=int).reshape(-1)
        index = np.full(self.n_elements, -1, dtype=int)
        index[keep] = np.arange(keep.size)
        fired = self.transmit_element()
        events = np.flatnonzero(index[fired] >= 0)
        els = np.asarray(self.event_elements)[events]
        ap = Aperture(Q_(self.aperture.positions.to("um").magnitude[keep], "um"),
                      np.asarray(self.aperture.normals)[keep], self.aperture.kind)
        return RawRecording(aperture=ap, fs=self.fs, f0=self.f0, c=self.c, weights=np.eye(keep.size),
                            delays=Q_(np.zeros((keep.size, keep.size)), "us"), event_transmit=index[fired[events]],
                            event_elements=np.where(els >= 0, index[np.clip(els, 0, None)], -1),
                            t0=Q_(np.asarray(self.t0.to("us").magnitude)[events], "us"), n_frames=self.n_frames,
                            n_samples=self.n_samples, reader=_EventSubset(self.reader, events),
                            dead=np.asarray(self.dead)[keep], iq=self.iq, f_demod=self.f_demod,
                            meta={**self.meta, "elements": [int(e) for e in keep]})

    def to_matrix(self, frame: int = 0, *, overlap: str = "mean", decode: bool = True, **front_end) -> np.ndarray:
        """The Tx-Rx matrix of one frame: (elements, elements) in element coordinates, or
        (transmits, elements) with ``decode`` off. Keywords are those of :meth:`event_matrix`."""
        Y = self.assemble(self.event_matrix(frame, **front_end), overlap)
        if decode and not self.is_element_basis:
            Y = frontend.hadamard_decode(Y, np.asarray(self.weights))
        return Y


# ---- the matrix format ------------------------------------------------------------------------

def _aperture(positions, normals, kind: str) -> Aperture:
    return Aperture(Q_(np.asarray(positions, dtype=float), "um"), np.asarray(normals, dtype=float), kind)


@dataclass(frozen=True, eq=False)
class MatrixRecording:
    header: dict
    matrices: np.ndarray           # (blocks, M, Q) complex

    def __post_init__(self):
        if not isinstance(self.header, dict):
            raise TypeError("the header is a dictionary")
        unknown = sorted(set(self.header) - set(HEADER_FIELDS))
        if unknown:
            raise ValueError(f"header fields the format does not name: {unknown}; allowed: {sorted(HEADER_FIELDS)}")
        missing = [k for k in REQUIRED_FIELDS if self.header.get(k) is None]
        if missing:
            raise ValueError(f"header fields missing: {missing}")
        if self.header["format"] != FORMAT:
            raise ValueError(f"format {self.header['format']!r} is not {FORMAT!r}")
        y = np.asarray(self.matrices)
        if y.ndim != 3 or not np.iscomplexobj(y):
            raise ValueError(f"matrices must be complex (blocks, M, Q); got {y.dtype} {y.shape}")
        header = json.loads(json.dumps(self.header))           # plain lists and numbers, or a TypeError
        for side, n in (("tx", y.shape[1]), ("rx", y.shape[2])):
            for name in (f"{side}_positions_um", f"{side}_normals"):
                if np.asarray(header[name], dtype=float).shape != (n, 3):
                    raise ValueError(f"{name} must be ({n}, 3) for matrices {y.shape}; "
                                     f"got {np.asarray(header[name]).shape}")
        for name in ("block_s", "block_state"):
            if header.get(name) is not None and len(header[name]) != y.shape[0]:
                raise ValueError(f"{name} has {len(header[name])} entries for {y.shape[0]} blocks")
        object.__setattr__(self, "header", header)
        object.__setattr__(self, "matrices", y)

    @property
    def n_blocks(self) -> int:
        return int(self.matrices.shape[0])

    @property
    def shape(self) -> tuple:
        return tuple(self.matrices.shape[1:])

    @property
    def aperture_tx(self) -> Aperture:
        return _aperture(self.header["tx_positions_um"], self.header["tx_normals"], "recorded")

    @property
    def aperture_rx(self) -> Aperture:
        return _aperture(self.header["rx_positions_um"], self.header["rx_normals"], "recorded")

    @property
    def f0(self) -> Quantity:
        return Q_(float(self.header["f0_mhz"]), "MHz")

    @property
    def c(self) -> Quantity:
        return Q_(float(self.header["c_m_s"]), "m/s")

    @property
    def lam(self) -> Quantity:
        return (self.c / self.f0).to("um")

    def save(self, path) -> Path:
        """Write ``path`` (.npz): the matrices and the header as JSON, nothing else."""
        path = Path(path)
        with open(path, "wb") as f:
            np.savez(f, matrices=self.matrices, header=np.array(json.dumps(self.header, sort_keys=True)))
        return path

    @classmethod
    def load(cls, path) -> "MatrixRecording":
        with np.load(Path(path), allow_pickle=False) as z:
            extra = sorted(set(z.files) - set(_NPZ_KEYS))
            if extra or set(z.files) != set(_NPZ_KEYS):
                raise ValueError(f"{path}: a matrix recording holds {list(_NPZ_KEYS)} only; found {extra or z.files}")
            return cls(json.loads(str(z["header"][()])), z["matrices"])


def to_matrix_recording(rec: RawRecording, frames=None, *, source: str, c: Quantity | None = None,
                        unit: str | None = None, **front_end) -> MatrixRecording:
    """One block per frame of ``rec`` through :meth:`RawRecording.to_matrix` (decoded, receive
    apertures merged). ``c`` is the sound speed to file with the geometry: a measured one, or
    the scanner's when none is given."""
    frames = range(int(rec.n_frames)) if frames is None else frames
    blocks = np.stack([rec.to_matrix(int(fr), c=c, **front_end) for fr in frames])
    pos = rec.aperture.positions.to("um").magnitude.tolist()
    normals = np.asarray(rec.aperture.normals, dtype=float).tolist()
    dead = [int(i) for i in np.flatnonzero(rec.dead)]
    header = {"format": FORMAT, "f0_mhz": float((front_end.get("f0") or rec.f0).to("MHz").magnitude),
              "c_m_s": float((rec.c if c is None else c).to("m/s").magnitude),
              "tx_positions_um": pos, "tx_normals": normals, "rx_positions_um": pos, "rx_normals": normals,
              "taper": float(front_end.get("taper", 0.25)), "dead_tx": dead, "dead_rx": dead, "source": str(source)}
    if front_end.get("gate") is not None:
        header["gate_us"] = [float(v) for v in np.asarray(front_end["gate"].to("us").magnitude).reshape(2)]
    if front_end.get("about") is not None:
        header["gate_about_um"] = [float(v) for v in np.asarray(front_end["about"].to("um").magnitude).reshape(3)]
        header["gate_length_us"] = float(front_end["length"].to("us").magnitude)
    if unit is not None:
        header["unit"] = str(unit)
    return MatrixRecording(header, blocks.astype(complex))
