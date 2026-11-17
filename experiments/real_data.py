"""Real recordings for the harness: where the files are, the operator of a recorded array,
and the measurements the bodies of E31-E35 are made of (experiments/bodies_recordings.py).

    file --asterism.io--> RawRecording --front end--> (M, Q) matrix --> Operator of the SAME array

Nothing here knows a result. The functions are the ones tests/test_recording.py holds against
synthetic files: the operator built from the recorded element positions, the pairs a
multiplexed probe measured twice, a coarse image to find a target in, the point-target fit
(position, sound speed and one time-zero offset from the group delay of every Tx-Rx pair),
and scatterers filling the volume a range gate admits.

Time zero. A single-frequency matrix cannot see a common delay: it is a phase all entries
share. The fit therefore takes each pair's GROUP delay -- the slope of the phase of the gated
echo across frequencies around f0 -- and fits  tau_mq = (d_m + d_q) / c + t_off  to those.
``t_off`` is how much later an echo arrives on the recording's clock than geometry says.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from asterism.acquisition import frontend
from asterism.forward.operator import Operator
from asterism.geometry.array import Aperture
from asterism.io.recording import MatrixRecording, RawRecording
from asterism.synth.scatter import Scatterers
from asterism.units import Q_, Quantity, quantities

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


def recording_path(key: str, root=None) -> Path:
    e = catalogue()[key]
    path = Path(DEFAULT_DIR if root is None else root) / e.deposit / e.path
    if not path.exists():
        raise FileNotFoundError(f"{path} is not there: python -I data/external/fetch_recordings.py --only {key}")
    return path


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


# ---- the point-target fit -----------------------------------------------------------------------------------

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


def _profile(resid: np.ndarray, w: np.ndarray, index: np.ndarray, n: int) -> tuple:
    """Weighted mean of ``resid`` per element ``index`` (same shape), and the weight each got."""
    ok = w > 0
    num = np.bincount(index[ok], weights=(w * resid)[ok], minlength=n)
    den = np.bincount(index[ok], weights=w[ok], minlength=n)
    return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), den


@quantities(start="[length]", c="[length]/[time]")
def fit_point(rec: RawRecording, start: Quantity, *, frame: int = 0, c: Quantity | None = None, fit_c: bool = False,
              periods: float = 8.0, taper: float = 0.25, span: float = 0.2, n_freq: int = 7, floor: float = 0.1,
              passes: int = 3) -> dict:
    """Locate a point target from the group delays of its echo, pair by pair.

    A gate of ``periods`` periods of f0 follows the current model's two-way delay; the gated
    echo of every kept pair is taken at ``n_freq`` frequencies over f0 (1 +- ``span``) and its
    delay after the gate centre read from the phase step between neighbouring frequencies
    (amplitude-weighted). Position (two coordinates for a line array, three otherwise) and one
    time-zero offset are fitted to those delays by weighted least squares, the sound speed too
    with ``fit_c``; pairs weaker than ``floor`` of the strongest are left out. Repeated
    ``passes`` times from the new model, then measured once more: the residuals returned are
    read with the gate on the fitted model.

    Returns a dict: position_um, c_m_s, t_off_us (an echo arrives that much later on the
    recording's clock than the geometry says), pair_rms_us (weighted RMS residual over pairs),
    element_rms_us (RMS over elements of the transmit and receive profiles: the residual
    averaged over the other side, which is what one delay per element would have to absorb),
    phase_rms_rad (residual phase at f0 about its mean), the two profiles and the pair count."""
    pos = rec.aperture.positions.to("um").magnitude
    f0 = float(rec.f0.to("MHz").magnitude)
    length = Q_(float(periods) / f0, "us")
    freqs = f0 * (1.0 + float(span) * np.linspace(-1.0, 1.0, int(n_freq)))
    df = float(freqs[1] - freqs[0])
    tx_el = rec.transmit_element()
    els = np.asarray(rec.event_elements)
    has = els >= 0
    rx_el = np.clip(els, 0, None)
    coords = [0, 2] if np.ptp(pos[:, 1]) == 0 else [0, 1, 2]
    p = np.asarray(start.to("um").magnitude, dtype=float).reshape(3).copy()
    cc = float((rec.c if c is None else c).to("um/us").magnitude)
    t_off = 0.0

    def model(p_now, c_now, off):
        d = np.linalg.norm(p_now[None, :] - pos, axis=1) / c_now
        return d[tx_el][:, None] + d[rx_el] + off

    def measure(centre):
        z = gated_spectra(rec, frame, centre, length, taper, freqs)
        lag = np.sum(z[1:] * np.conj(z[:-1]), axis=0)
        power = np.sum(np.abs(z) ** 2, axis=0)
        w = np.where(has, power / max(float(power.max()), 1e-300), 0.0)
        w = np.where(np.sqrt(w) >= float(floor), w, 0.0)
        return centre - np.angle(lag) / (2.0 * np.pi * df), w, z[len(freqs) // 2]

    for _ in range(int(passes)):
        tau, w, _ = measure(model(p, cc, t_off))
        use = w > 0
        root_w = np.sqrt(w[use])

        def residual(q, p0=p.copy(), c0=cc):
            p_now = p0.copy()
            p_now[coords] += q[:len(coords)]
            c_now = c0 * (1.0 + q[len(coords) + 1]) if fit_c else c0
            return root_w * (tau - model(p_now, c_now, q[len(coords)]))[use]

        q0 = np.zeros(len(coords) + 1 + int(fit_c))
        q0[len(coords)] = t_off
        scale = np.array([100.0] * len(coords) + [0.05] + [1e-3] * int(fit_c))
        sol = least_squares(residual, q0, x_scale=scale, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        p[coords] += sol.x[:len(coords)]
        t_off = float(sol.x[len(coords)])
        if fit_c:
            cc *= 1.0 + float(sol.x[len(coords) + 1])

    final = model(p, cc, t_off)
    tau, w, z_mid = measure(final)
    use = w > 0
    resid = np.where(use, tau - final, 0.0)
    pair_rms = float(np.sqrt(np.sum(w * resid**2) / np.sum(w)))
    tx_index = np.broadcast_to(tx_el[:, None], els.shape)
    tx_prof, tx_w = _profile(resid, w, tx_index, rec.n_elements)
    rx_prof, rx_w = _profile(resid, w, rx_el, rec.n_elements)
    kept = np.concatenate([tx_prof[tx_w >= 0.05 * tx_w.max()], rx_prof[rx_w >= 0.05 * rx_w.max()]])
    mean_phasor = np.sum(w * z_mid / np.maximum(np.abs(z_mid), 1e-300))
    phase = np.angle(z_mid * np.conj(mean_phasor))
    return {"position_um": [float(v) for v in p], "c_m_s": float(Q_(cc, "um/us").to("m/s").magnitude),
            "t_off_us": t_off, "pair_rms_us": pair_rms, "element_rms_us": float(np.sqrt(np.mean(kept**2))),
            "element_max_us": float(np.max(np.abs(kept))),
            "phase_rms_rad": float(np.sqrt(np.sum(w * phase**2) / np.sum(w))),
            "n_pairs": int(use.sum()), "n_pairs_kept_fraction": float(use.sum() / max(int(has.sum()), 1)),
            "tx_profile_us": [float(v) for v in tx_prof], "rx_profile_us": [float(v) for v in rx_prof],
            "gate_periods": float(periods), "taper": float(taper), "fit_c": bool(fit_c)}


# ---- speckle: scatterers that fill what a gate admits ------------------------------------------------------------

@quantities(gate="[time]", c="[length]/[time]", margin="[time]")
def gate_volume(ap: Aperture, gate: Quantity, c: Quantity, n: int, rng: np.random.Generator, *,
                margin: Quantity = Q_(0.0, "us")) -> Scatterers:
    """``n`` scatterers drawn uniformly over the region a common range gate admits for ``ap``.

    A scatterer belongs if some Tx-Rx pair's two-way delay to it lies in ``gate`` widened by
    ``margin`` at both ends (the pulse length): its nearest element pair is not later than the
    gate's end and its farthest not earlier than its start, among the elements that face it.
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
    kept, have = [], 0
    while have < int(n):
        cand = rng.uniform(lo, hi, size=(batch, 3))
        sep = cand[:, None, :] - x[None, :, :]
        d = np.linalg.norm(sep, axis=2) / c_um_us
        faces = np.einsum("pmj,mj->pm", sep, normals) > 0
        near = np.where(faces, d, np.inf).min(axis=1)
        far = np.where(faces, d, -np.inf).max(axis=1)
        ok = faces.any(axis=1) & (2.0 * near <= g1 + pad) & (2.0 * far >= g0 - pad)
        kept.append(cand[ok])
        have += int(ok.sum())
    pts = np.concatenate(kept, axis=0)[:int(n)]
    return Scatterers(Q_(pts, "um"), rng.normal(size=int(n)))
