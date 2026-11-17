"""Real recordings for the harness: where the files are, the operator of a recorded array,
and the measurements the bodies of E31-E35 are made of (experiments/bodies_recordings.py).

    file --asterism.io--> RawRecording --front end--> (M, Q) matrix --> Operator of the SAME array

Nothing here knows a result. The functions are the ones tests/test_recording.py holds against
synthetic files: the operator built from the recorded element positions, the pairs a
multiplexed probe measured twice, a coarse image to find a target in, the point-target fit
(position, sound speed and one time-zero offset from the group delay of every Tx-Rx pair),
and scatterers filling the volume a range gate admits.

The point-target fit (position, sound speed, one time-zero offset) is experiments/point_fit.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from asterism.forward.operator import Operator
from asterism.geometry.array import Aperture
from asterism.io.recording import MatrixRecording, RawRecording
from asterism.synth.scatter import Scatterers
from asterism.units import Q_, Quantity, quantities

from .point_fit import fit_point, gated_spectra  # noqa: F401  (the point-target fit lives in its own module)

ROOT = Path(__file__).resolve().parents[1]
FETCH = ROOT / "data" / "external" / "fetch_recordings.py"
DEFAULT_DIR = ROOT / "data" / "external" / "recordings"
_CATALOGUE: dict = {}


# ---- files ------------------------------------------------------------------------------------

def catalogue() -> dict:
    """{key: Entry} of data/external/fetch_recordings.py (loaded from its path: data/ is not a package)."""
    if not _CATALOGUE:
        spec = importlib.util.spec_from_file_location("fetch_recordings", FETCH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CATALOGUE.update(module.CATALOGUE)
    return _CATALOGUE


def data_dir(cfg: dict) -> Path:
    """The folder the recordings of an experiment are read from: ``recordings.data_dir`` of its
    config, an absolute path (``~`` expanded) or one relative to the repository. Nothing assumes
    the files sit inside the repository: the official runs read them where they were fetched."""
    value = (cfg.get("recordings") or {}).get("data_dir")
    if value is None:
        raise KeyError("recordings.data_dir is not set: the folder fetch_recordings.py --dest wrote the recordings to")
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else ROOT / path


def recording_path(key: str, root=None) -> Path:
    """Where the file filed under ``key`` is: ``root``/<deposit>/<path>, as fetch_recordings.py
    --dest leaves it, or ``root``/external/recordings/<deposit>/<path> when ``root`` is a folder
    laid out as the repository's data/ (the fetch script's default destination)."""
    e = catalogue()[key]
    base = Path(DEFAULT_DIR if root is None else root)
    tried = [base / e.deposit / e.path, base / "external" / "recordings" / e.deposit / e.path]
    for path in tried:
        if path.exists():
            return path
    raise FileNotFoundError(f"{key}: neither {tried[0]} nor {tried[1]} is there: "
                            f"python -I data/external/fetch_recordings.py --only {key} --dest <folder>")


def open_recording(key: str, root=None) -> RawRecording:
    """The recording filed under ``key``, header only."""
    path = recording_path(key, root)
    if catalogue()[key].deposit == "espci":
        from asterism.io import espci

        return espci.read(path)
    from asterism.io import verasonics

    return verasonics.read(path)


# ---- the operator of a recorded array ---------------------------------------------------------------

def subset(ap: Aperture, keep) -> Aperture:
    keep = np.asarray(keep)
    return Aperture(Q_(ap.positions.to("um").magnitude[keep], "um"), np.asarray(ap.normals)[keep], ap.kind)


@quantities(depth="[length]", roi="[length]", c="[length]/[time]", spacing="[length]")
def operator_from_recording(rec, depth: Quantity, roi: Quantity, *, c: Quantity | None = None,
                            spacing: Quantity = Q_(50.0, "um")) -> Operator:
    """The harness ``Operator`` for the array a recording was made with: its recorded element
    positions and normals, the wavelength of its carrier at the sound speed ``c`` (a measured
    one; the recording's own -- the scanner's, or what a matrix recording was filed with --
    when none is given), a lateral line through ``depth`` over ``roi``. Elements known dead are
    left out: the matrix must be cut the same way (``rec.live``; ``dead_tx`` / ``dead_rx``)."""
    if isinstance(rec, MatrixRecording):
        tx, rx = rec.aperture_tx, rec.aperture_rx
        dead_tx, dead_rx = rec.header.get("dead_tx") or [], rec.header.get("dead_rx") or []
        if dead_tx or dead_rx:
            tx = subset(tx, np.setdiff1d(np.arange(tx.n_elements), dead_tx))
            rx = subset(rx, np.setdiff1d(np.arange(rx.n_elements), dead_rx))
    else:
        tx = rx = rec.aperture if not np.any(rec.dead) else subset(rec.aperture, rec.live)
    lam = ((rec.c if c is None else c) / rec.f0).to("um")
    return Operator(tx, rx, lam, depth, roi, spacing=spacing)


# ---- pairs measured twice -----------------------------------------------------------------------------

def duplicate_elements(rec: RawRecording) -> np.ndarray:
    """Receive elements that every transmit of a frame holds in at least two events."""
    return np.flatnonzero(np.all(rec.received >= 2, axis=0))


def duplicate_pairs(rec: RawRecording, entries: np.ndarray) -> tuple:
    """(first, second): the two measurements of every pair a multiplexed probe took twice in one
    frame, each (transmits, duplicated elements), from per-event entries (events, channels).
    Two firings a pulse interval apart: their difference is the noise of one firing, twice."""
    cols = duplicate_elements(rec)
    where = {int(e): j for j, e in enumerate(cols)}
    e = np.asarray(entries)
    out = np.zeros((2, rec.n_transmits, cols.size), dtype=e.dtype)
    filled = np.zeros((rec.n_transmits, cols.size), dtype=int)
    for k, u in enumerate(rec.event_transmit):
        for ch, el in enumerate(rec.event_elements[k]):
            j = where.get(int(el))
            if j is not None and filled[int(u), j] < 2:
                out[filled[int(u), j], int(u), j] = e[k, ch]
                filled[int(u), j] += 1
    return out[0], out[1]


# ---- a coarse image, to find a target in -----------------------------------------------------------------

def _analytic(rec: RawRecording, y: np.ndarray, t0_us: float) -> np.ndarray:
    """Analytic signal of kept samples (channels, T)."""
    if rec.iq:
        t = t0_us + np.arange(y.shape[-1]) / float(rec.fs.to("MHz").magnitude)
        return y * np.exp(2j * np.pi * float(rec.f_demod.to("MHz").magnitude) * t)
    from scipy.signal import hilbert

    return hilbert(np.asarray(y, dtype=float), axis=-1)


@quantities(xs="[length]", zs="[length]", c="[length]/[time]", y="[length]", t_off="[time]")
def coarse_image(rec: RawRecording, xs: Quantity, zs: Quantity, *, frame: int = 0, c: Quantity | None = None,
                 n_transmits: int = 16, y: Quantity = Q_(0.0, "um"), t_off: Quantity = Q_(0.0, "us"),
                 chunk: int = 20000) -> np.ndarray:
    """(zs, xs) modulus of a delay-and-sum image from ``n_transmits`` evenly spaced single-element
    transmits and every receive channel: the analytic trace at the nearest sample to each
    pair's two-way delay, its phase carried to the delay at f0. Coarse on purpose: it is used
    to find the brightest target, which the point fit then locates."""
    pos = rec.aperture.positions.to("um").magnitude
    c_um_us = float((rec.c if c is None else c).to("um/us").magnitude)
    fs, f0 = float(rec.fs.to("MHz").magnitude), float(rec.f0.to("MHz").magnitude)
    t0 = np.asarray(rec.t0.to("us").magnitude, dtype=float)
    gx, gz = np.meshgrid(np.asarray(xs.to("um").magnitude, dtype=float), np.asarray(zs.to("um").magnitude, dtype=float))
    pts = np.stack([gx.ravel(), np.full(gx.size, float(y.to("um").magnitude)), gz.ravel()], axis=1)
    tx_el = rec.transmit_element()
    pick = np.unique(np.linspace(0, rec.n_transmits - 1, min(int(n_transmits), rec.n_transmits)).round().astype(int))
    chosen = set(pick.tolist())
    events = [k for k in range(rec.n_events) if int(rec.event_transmit[k]) in chosen]
    image = np.zeros(pts.shape[0], dtype=complex)
    shift = float(t_off.to("us").magnitude)
    for k in events:
        a = _analytic(rec, rec.traces(frame, [k])[0], t0[k])
        els = rec.event_elements[k]
        ch = np.flatnonzero(els >= 0)
        for s in range(0, pts.shape[0], chunk):
            p = pts[s:s + chunk]
            d = np.linalg.norm(p[:, None, :] - pos[None, :, :], axis=2) / c_um_us
            tau = d[:, tx_el[k]][:, None] + d[:, els[ch]] + shift
            idx = np.rint((tau - t0[k]) * fs).astype(np.int64)
            ok = (idx >= 0) & (idx < a.shape[-1])
            idx = np.clip(idx, 0, a.shape[-1] - 1)
            vals = a[ch[None, :], idx] * np.exp(2j * np.pi * f0 * (tau - (t0[k] + idx / fs)))
            image[s:s + chunk] += np.sum(np.where(ok, vals, 0.0), axis=1)
    return np.abs(image).reshape(gx.shape)


# ---- speckle: scatterers that fill what a gate admits ------------------------------------------------------------

@quantities(gate="[time]", c="[length]/[time]", margin="[time]")
def gate_volume(ap: Aperture, gate: Quantity, c: Quantity, n: int, rng: np.random.Generator, *,
                margin: Quantity = Q_(0.0, "us")) -> Scatterers:
    """``n`` scatterers drawn uniformly over the region a common range gate admits for ``ap``.

    A scatterer belongs if some Tx-Rx pair's two-way delay to it lies in ``gate`` widened by
    ``margin`` at both ends (the pulse length): its nearest element pair is not later than the
    gate's end and its farthest not earlier than its start, among the elements that face it,
    and it lies beyond the array's foremost element along the mean normal: a probe stands on
    the surface of what it looks into, and the elements at the ends of a curved one would
    otherwise be given scatterers beside the probe, where there is no medium.
    For a line array the region is its imaging plane (an elevation lens confines the beam to a
    slab, and a point off the plane has the delays of a point in it at the same range); for a
    two-dimensional array it is the volume. Reflectivities are real, zero mean, unit variance.
    Draw order: positions (in batches, by rejection from the bounding box), then reflectivities."""
    x = ap.positions.to("um").magnitude
    normals = np.asarray(ap.normals, dtype=float)
    c_um_us = float(c.to("um/us").magnitude)
    g0, g1 = (float(v) for v in np.asarray(gate.to("us").magnitude, dtype=float).reshape(2))
    pad = float(margin.to("us").magnitude)
    reach = 0.5 * c_um_us * (g1 + pad)
    lo, hi = x.min(axis=0) - reach, x.max(axis=0) + reach
    line = bool(np.ptp(x[:, 1]) == 0)
    if line:
        lo[1] = hi[1] = x[0, 1]
    batch = max(500, int(4e6 // x.shape[0]))
    ahead = normals.mean(axis=0) / np.linalg.norm(normals.mean(axis=0))
    surface = float(np.max(x @ ahead))
    kept, have = [], 0
    while have < int(n):
        cand = rng.uniform(lo, hi, size=(batch, 3))
        sep = cand[:, None, :] - x[None, :, :]
        d = np.linalg.norm(sep, axis=2) / c_um_us
        faces = np.einsum("pmj,mj->pm", sep, normals) > 0
        near = np.where(faces, d, np.inf).min(axis=1)
        far = np.where(faces, d, -np.inf).max(axis=1)
        ok = faces.any(axis=1) & (2.0 * near <= g1 + pad) & (2.0 * far >= g0 - pad) & (cand @ ahead > surface)
        kept.append(cand[ok])
        have += int(ok.sum())
    pts = np.concatenate(kept, axis=0)[:int(n)]
    return Scatterers(Q_(pts, "um"), rng.normal(size=int(n)))
