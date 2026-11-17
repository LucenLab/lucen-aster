"""Verasonics Vantage recordings saved from MATLAB as version 7.3 files (HDF5).

A file holds the scanner's own structures: ``Trans`` (the probe), ``TW`` (transmit waveforms),
``TX`` (one entry per firing of a frame), ``Receive`` (one per firing and frame), ``Resource``
and ``RcvData`` (a cell holding int16 samples, rows x channels x frames, every firing a block
of rows). Lengths are in wavelengths of ``Trans.frequency`` at ``Resource.Parameters.
speedOfSound``; a wavelength is therefore a time, 1 / Trans.frequency, and nothing here depends
on the sound speed except the element positions.

Conventions, all of them the Stanford deposits' own loaders' (``ProcessDataFSA_*.m``,
figshare.plus 28291988 and 28291985), written out because a file does not state them:

  first sample   t = 2 startDepth - (TW.peak + 2 Trans.lensCorrection), in periods of
                 Trans.frequency: the range the record starts at, less the time the pulse takes
                 to reach its peak and the lens both ways.
  firing k       of a frame is ``TX(k)`` and ``Receive`` entry k of that frame (the event list
                 that links them is not saved).
  channels       a multiplexed probe keeps ``numRcvChannels`` elements per firing, starting at
                 element ``Receive.aperture``; an element sits in the column with its own index
                 modulo the channel count. ``TX.Apod`` is likewise counted from ``TX.aperture``.
  weight         ``TX.Apod`` times the polarity of the waveform fired (``TW.Parameters(4)``): an
                 inverted pulse is a negative weight, so a Hadamard basis sent with both
                 polarities decodes to the fundamental by least squares.

The sampling rate is the hardware's (``Receive.ADCRate / decimFactor``) where the file has it,
else ``samplesPerWave`` times ``Trans.frequency``; both go into ``meta``. No element is
flagged dead by the file. Experiment E31 holds these conventions against a point target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_
from .recording import RawRecording

CACHE_BYTES = 3e9          # slabs of rows kept in memory, all frames of each (see _Reader)


class _Mat:
    """What the reader needs of a MATLAB 7.3 file: arrays in MATLAB's orientation, text, and the
    elements of struct arrays (stored as one dataset of object references per field)."""

    def __init__(self, f):
        import h5py

        self.f = f
        self.ref = h5py.ref_dtype

    def _plain(self, d) -> np.ndarray:
        a = d[()]
        if a.dtype.names and set(a.dtype.names) == {"real", "imag"}:
            a = a["real"] + 1j * a["imag"]
        return np.asarray(a).T                             # HDF5 holds MATLAB arrays reversed

    def values(self, group, name: str, count: int | None = None) -> list:
        """The value of field ``name`` in every element of a struct array (the first ``count``
        when given); one value for a scalar struct."""
        d = group[name]
        if d.dtype == self.ref:
            return [self._plain(self.f[r]) for r in d[()].reshape(-1)[:count]]
        return [self._plain(d)]

    def scalars(self, group, name: str, count: int | None = None) -> np.ndarray:
        return np.array([float(np.asarray(v).reshape(-1)[0]) for v in self.values(group, name, count)])

    def scalar(self, group, name: str, default: float | None = None) -> float:
        if name not in group:
            if default is None:
                raise KeyError(f"{group.name}/{name} is not in the file")
            return float(default)
        return float(self.scalars(group, name)[0])

    def text(self, group, name: str) -> str:
        return "".join(chr(int(c)) for c in np.asarray(group[name][()]).reshape(-1))


class _Reader:
    """reader(frame, event, start, stop) -> (channels, stop - start): rows of one firing.

    The file is opened at the first read. The deposits' files are stored in chunks that hold
    EVERY frame of a few rows (10 x 128 x 25): one frame cannot be had without unpacking all
    of them, and a slab of rows costs the same for ten frames as for one. Such a slab is
    therefore read once for all frames and kept (least recently used first out, up to
    ``CACHE_BYTES``), so that going through the frames of a gate reads the file once. A file
    whose chunks hold one frame each, or none, is read as asked."""

    def __init__(self, path: Path, dataset: str, row0: np.ndarray):
        self.path, self.dataset, self.row0 = str(path), dataset, np.asarray(row0, dtype=np.int64)
        self._file = self._data = None
        self._slabs: dict = {}
        self._bytes = 0

    def __getstate__(self):
        return {"path": self.path, "dataset": self.dataset, "row0": self.row0}

    def __setstate__(self, state):
        self.__init__(state["path"], state["dataset"], state["row0"])

    def _open(self):
        if self._file is None:
            import h5py

            self._file = h5py.File(self.path, "r", rdcc_nbytes=64 * 1024**2)
            self._data = self._file[self.dataset]              # (frames, channels, rows)
        return self._data

    def __call__(self, frame: int, event: int, start: int, stop: int) -> np.ndarray:
        data = self._open()
        r0 = int(self.row0[event])
        if data.chunks is None or data.chunks[0] < data.shape[0] or data.shape[0] == 1:
            return data[frame, :, r0 + start:r0 + stop]
        key = (int(event), int(start), int(stop))
        slab = self._slabs.pop(key, None)
        if slab is None:
            slab = data[:, :, r0 + start:r0 + stop]
            self._bytes += slab.nbytes
            while self._bytes > CACHE_BYTES and self._slabs:
                self._bytes -= self._slabs.pop(next(iter(self._slabs))).nbytes
        self._slabs[key] = slab                                # most recently used last
        return slab[frame]


def _vectors(values: list, n: int, what: str) -> np.ndarray:
    out = np.stack([np.asarray(v, dtype=float).reshape(-1) for v in values])
    if out.shape[1] != n:
        raise ValueError(f"{what} has {out.shape[1]} entries per firing; expected {n}")
    return out


def read(path) -> RawRecording:
    """The recording in ``path``; only the header is read here."""
    try:
        import h5py
    except ImportError as err:
        raise ImportError("reading a recording needs h5py (pip install asterism[recordings])") from err
    path = Path(path)
    with h5py.File(path, "r") as f:
        m = _Mat(f)
        trans, par = f["Trans"], f["Resource/Parameters"]
        f_trans = m.scalar(trans, "frequency")                         # MHz: what a wavelength is counted in
        c = m.scalar(par, "speedOfSound")
        n_el = int(m.scalar(trans, "numelements"))
        units = m.text(trans, "units") if "units" in trans else "wavelengths"
        if units not in ("wavelengths", "mm"):
            raise ValueError(f"Trans.units {units!r}: neither wavelengths nor mm")
        elpos = m.values(trans, "ElementPos")[0]
        if elpos.shape[0] != n_el or elpos.shape[1] < 3:
            raise ValueError(f"Trans.ElementPos is {elpos.shape} for {n_el} elements")
        scale_um = 1e3 if units == "mm" else c / f_trans                # um per unit: c [m/s] / f [MHz] is um
        az = elpos[:, 3] if elpos.shape[1] > 3 else np.zeros(n_el)
        el = elpos[:, 4] if elpos.shape[1] > 4 else np.zeros(n_el)
        normals = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], axis=1)
        aperture = Aperture(Q_(elpos[:, :3] * scale_um, "um"), normals, "recorded")
        lens = m.scalar(trans, "lensCorrection", 0.0)

        tw = f["TW"]
        tw_par = [np.asarray(v, dtype=float).reshape(-1) for v in m.values(tw, "Parameters")]
        tw_peak = m.scalars(tw, "peak")
        polarity = np.array([p[3] if p.size > 3 else 1.0 for p in tw_par])
        f_tx = np.array([p[0] for p in tw_par])

        tx = f["TX"]
        apod = m.values(tx, "Apod")
        n_events = len(apod)
        n_apod = np.asarray(apod[0]).size
        apod = _vectors(apod, n_apod, "TX.Apod")
        delay = _vectors(m.values(tx, "Delay"), n_apod, "TX.Delay") if "Delay" in tx else np.zeros_like(apod)
        waveform = m.scalars(tx, "waveform").astype(int) - 1 if "waveform" in tx else np.zeros(n_events, dtype=int)
        tx_first = m.scalars(tx, "aperture").astype(int) - 1 if "aperture" in tx else np.zeros(n_events, dtype=int)
        if np.any(tx_first < 0) or np.any(tx_first + n_apod > max(n_el, n_apod)):
            raise ValueError("a TX aperture runs off the array")
        full_w = np.zeros((n_events, max(n_el, n_apod)))
        full_d = np.zeros_like(full_w)
        for k in range(n_events):
            full_w[k, tx_first[k]:tx_first[k] + n_apod] = apod[k] * polarity[waveform[k]]
            full_d[k, tx_first[k]:tx_first[k] + n_apod] = delay[k] / f_trans          # periods -> us
        full_w, full_d = full_w[:, :n_el], full_d[:, :n_el]

        rcv = f["Receive"]
        start = m.scalars(rcv, "startSample").astype(np.int64) - 1
        stop = m.scalars(rcv, "endSample").astype(np.int64)
        if start.size % n_events:
            raise ValueError(f"{start.size} Receive entries for {n_events} firings per frame")
        n_frames = start.size // n_events
        start, stop = start.reshape(n_frames, n_events), stop.reshape(n_frames, n_events)
        if np.any(start != start[0]) or np.any(stop != stop[0]) or np.unique(stop[0] - start[0]).size != 1:
            raise ValueError("the firings of a frame do not keep the same rows in every frame, or blocks of one length")
        n_samples = int(stop[0, 0] - start[0, 0])
        start_depth = m.scalars(rcv, "startDepth", n_events)          # the first frame speaks for all
        spw = m.scalars(rcv, "samplesPerWave", n_events)
        fs_deposit = float(spw[0] * f_trans)
        if "ADCRate" in rcv and "decimFactor" in rcv:
            fs_mhz = float(m.scalars(rcv, "ADCRate", 1)[0] / m.scalars(rcv, "decimFactor", 1)[0])
        else:
            fs_mhz = fs_deposit
        rx_first = (m.scalars(rcv, "aperture", n_events).astype(int) - 1) if "aperture" in rcv \
            else np.zeros(n_events, dtype=int)
        t0 = (2.0 * start_depth - (tw_peak[waveform] + 2.0 * lens)) / f_trans           # us

        cell = f["RcvData"]
        data = f[cell[()].reshape(-1)[0]] if cell.dtype == m.ref else cell
        if data.ndim != 3 or data.shape[0] < n_frames:
            raise ValueError(f"RcvData is {data.shape}; expected (frames >= {n_frames}, channels, rows)")
        n_channels = int(data.shape[1])
        rx_apod = m.values(rcv, "Apod", n_events) if "Apod" in rcv else [np.ones(n_channels)] * n_events
        elements = np.full((n_events, n_channels), -1, dtype=int)
        for k in range(n_events):
            a = np.asarray(rx_apod[k], dtype=float).reshape(-1)
            idx = rx_first[k] + np.arange(min(n_channels, a.size))
            ok = (idx < n_el) & (a[:idx.size] != 0)
            elements[k, idx[ok] % n_channels] = idx[ok]
        meta = {"file": path.name, "probe": m.text(trans, "name") if "name" in trans else "?",
                "trans_frequency_mhz": f_trans, "tw_frequency_mhz": [float(v) for v in f_tx],
                "tw_peak_periods": [float(v) for v in tw_peak], "lens_correction_periods": lens,
                "fs_deposit_mhz": fs_deposit, "fs_hardware_mhz": fs_mhz, "units": units,
                "start_depth_periods": float(start_depth[0]), "n_channels": n_channels,
                "storage": {"dtype": str(data.dtype), "shape": [int(v) for v in data.shape],
                            "chunks": None if data.chunks is None else [int(v) for v in data.chunks],
                            "compression": data.compression},
                "time_zero": "2 startDepth - (TW.peak + 2 lensCorrection), periods of Trans.frequency"}
        if "radiusMm" in trans:
            meta["radius_mm"] = m.scalar(trans, "radiusMm")
        for name in ("elementWidth", "spacingMm", "elevationApertureMm", "elevationFocusMm"):
            if name in trans:
                meta[name] = m.scalar(trans, name)
        dataset = data.name

    # events with the same weights and delays are one transmit heard through several apertures
    seen: dict = {}
    event_transmit = np.array([seen.setdefault(full_w[k].tobytes() + full_d[k].tobytes(), len(seen))
                               for k in range(n_events)])
    order = [int(np.flatnonzero(event_transmit == u)[0]) for u in range(len(seen))]
    f0 = float(np.mean(f_tx[waveform]))
    return RawRecording(aperture=aperture, fs=Q_(fs_mhz, "MHz"), f0=Q_(f0, "MHz"), c=Q_(c, "m/s"),
                        weights=full_w[order], delays=Q_(full_d[order], "us"), event_transmit=event_transmit,
                        event_elements=elements, t0=Q_(t0, "us"), n_frames=n_frames, n_samples=n_samples,
                        reader=_Reader(path, dataset, start[0]), dead=np.zeros(n_el, dtype=bool), meta=meta)
