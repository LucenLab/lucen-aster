"""The ESPCI Paris matrix-array recordings (Zenodo 10.5281/zenodo.8159177), MATLAB 7.3 files.

A raw file holds ``rfr`` -- single-precision complex samples, MATLAB shape (samples, 1, 1024,
1, 1024) -- and a struct ``p`` of acquisition parameters. In ``1_PorkChop_on_Phantom.mat``
every element fires once and all 1,024 are kept: a full matrix in one frame.

What the file states and what it does not:

  stated      ``tx_freq`` and ``demodFreq`` (MHz), ``speedOfSound``, ``nbPiezos``, ``piezoPitch``
              (mm), ``sampleSize``, ``skipSample``.
  assumed     the sampling rate of the complex samples is 2 x ``demodFreq`` (6.0004 MHz; the
              deposit says 6 MHz); the samples are the analytic signal mixed down by
              ``demodFreq``, trace = Re[rfr exp(2 pi i demodFreq t)] (the other sign conjugates
              the matrix); the first kept sample is ``skipSample`` sampling periods after the
              transmit; of the two axes of 1,024 the last-but-one is receive and the last is
              transmit (the other reading transposes the matrix); the elements sit on a square
              grid of ``piezoPitch``, index = column + 32 x row, normals along z.
  not stated  element positions, dead elements, the transmit list. ``blank_rows`` (the
              default) puts an unconnected row after every eighth: four panels of 8 x 32. The
              file does not say so; its data do. The coherence of speckle between neighbouring
              rows is 0.09, 0.07 and 0.05 on either side of rows 8, 16 and 24 and falls to 0.04,
              0.03 and 0.02 across them, the value of rows two apart; between neighbouring
              columns it has no such step (docs/studies/public_recordings.md).

None of the assumptions moves a singular value of a matrix taken on the same elements both
ways, which is all E33 asks of this file; none has been held against a point target, because
the set has none.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_
from .recording import RawRecording

SLABS_KEPT = 4             # groups of transmits held in memory (61 MB each at 1,024 x 832)


class _Reader:
    """reader(frame, event, start, stop) -> (1024, stop - start) complex samples of one transmit.
    The file is chunked by groups of transmits; a group is read once and kept."""

    def __init__(self, path: Path, dataset: str):
        self.path, self.dataset = str(path), dataset
        self._file = self._data = None
        self._slabs: dict = {}

    def __getstate__(self):
        return {"path": self.path, "dataset": self.dataset}

    def __setstate__(self, state):
        self.__init__(state["path"], state["dataset"])

    def __call__(self, frame: int, event: int, start: int, stop: int) -> np.ndarray:
        if self._file is None:
            import h5py

            self._file = h5py.File(self.path, "r")
            self._data = self._file[self.dataset]                  # (transmit, 1, receive, 1, sample)
        group = self._data.chunks[0] if self._data.chunks else 1
        first = (int(event) // group) * group
        slab = self._slabs.pop(first, None)
        if slab is None:
            raw = self._data[first:first + group, 0, :, 0, :]
            slab = (raw["real"] + 1j * raw["imag"]).astype(np.complex64)
            while len(self._slabs) >= SLABS_KEPT:
                self._slabs.pop(next(iter(self._slabs)))
        self._slabs[first] = slab
        return slab[int(event) - first][:, start:stop]


def grid(n_side: int, pitch_um: float, blank_rows: bool = True) -> np.ndarray:
    """(n_side**2, 3) positions of a square grid, index = column + n_side * row, centred."""
    col, row = np.meshgrid(np.arange(n_side), np.arange(n_side))
    y = row + (row // 8 if blank_rows else 0)
    pos = np.stack([col.ravel() * pitch_um, y.ravel() * pitch_um, np.zeros(n_side * n_side)], axis=1)
    return pos - 0.5 * (pos.max(axis=0) + pos.min(axis=0))


def read(path, *, blank_rows: bool = True) -> RawRecording:
    """The recording in ``path``; only ``p`` is read here."""
    try:
        import h5py
    except ImportError as err:
        raise ImportError("reading a recording needs h5py (pip install asterism[recordings])") from err
    path = Path(path)
    with h5py.File(path, "r") as f:
        p = f["p"]

        def scalar(name: str) -> float:
            return float(np.asarray(p[name][()]).reshape(-1)[0])

        rfr = f["rfr"]
        if rfr.ndim != 5 or rfr.shape[1] != 1 or rfr.shape[3] != 1 or rfr.dtype.names != ("real", "imag"):
            raise ValueError(f"rfr is {rfr.dtype} {rfr.shape}; expected complex (transmit, 1, receive, 1, sample)")
        n_tx, n_rx, n_t = int(rfr.shape[0]), int(rfr.shape[2]), int(rfr.shape[4])
        n_el = int(scalar("nbPiezos"))
        n_side = int(round(np.sqrt(n_el)))
        if n_tx != n_el or n_rx != n_el or n_side * n_side != n_el:
            raise ValueError(f"{n_tx} transmits and {n_rx} receive channels for {n_el} elements: not one transmit "
                             "per element of a square array (a plane-wave file needs its own reader)")
        f_demod, f_tx = scalar("demodFreq"), scalar("tx_freq")
        fs = 2.0 * f_demod
        meta = {"file": path.name, "probe": f"{n_side} x {n_side} matrix array", "blank_rows": bool(blank_rows),
                "skip_sample": scalar("skipSample"), "peak_delay": scalar("peakDelay"),
                "time_origin": scalar("timeOrigin"), "z_origin": scalar("zOrigin"), "z_depth": scalar("zDepth"),
                "bandwidth_field": scalar("bandwidth"), "nb_half_cycles": scalar("nb_half_cycles"),
                "storage": {"shape": [int(v) for v in rfr.shape], "chunks": None if rfr.chunks is None
                            else [int(v) for v in rfr.chunks], "compression": rfr.compression},
                "time_zero": "skipSample / (2 demodFreq) after the transmit: assumed, not verified"}
        pos = grid(n_side, 1e3 * scalar("piezoPitch"), blank_rows)
        t0 = scalar("skipSample") / fs
        c = scalar("speedOfSound")
        dataset = rfr.name
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (n_el, 1))
    return RawRecording(aperture=Aperture(Q_(pos, "um"), normals, "recorded"), fs=Q_(fs, "MHz"), f0=Q_(f_tx, "MHz"),
                        c=Q_(c, "m/s"), weights=np.eye(n_el), delays=Q_(np.zeros((n_el, n_el)), "us"),
                        event_transmit=np.arange(n_el), event_elements=np.tile(np.arange(n_el), (n_el, 1)),
                        t0=Q_(np.full(n_el, t0), "us"), n_frames=1, n_samples=n_t, reader=_Reader(path, dataset),
                        dead=np.zeros(n_el, dtype=bool), iq=True, f_demod=Q_(f_demod, "MHz"), meta=meta)
