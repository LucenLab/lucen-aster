"""Recordings: a file written the way a scanner writes it, through the loader and the front
end, against the harness's operator.

The files are synthetic: ``synth.fmc`` traces of one scatterer, stored in the layout of a
Verasonics MATLAB 7.3 file (struct arrays as HDF5 object references, arrays in MATLAB's
column-major order, ``RcvData`` as frames x channels x rows) with the conventions of the
Stanford deposit's own loader for the time of the first sample. Tolerances were fixed before
the loader was written: 1e-6 for the matrix (the gated-plumbing tolerance of test_frontend),
1e-3 for a file quantised to 16 bits, a twentieth of a period for a planted time-zero error.
"""

import json

import numpy as np
import pytest

from asterism.acquisition import frontend
from asterism.forward.operator import Operator
from asterism.forward.primitives import Centroid
from asterism.geometry.array import Aperture, random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.synth.fmc import Pulse, echo_window, synthesise
from asterism.synth.scatter import Scatterers, isolated
from asterism.units import Q_

try:
    import h5py
except ImportError:                                   # the laptop: only the schema tests run
    h5py = None
needs_h5py = pytest.mark.skipif(h5py is None, reason="h5py is not installed (optional extra 'recordings')")

MATRIX_TOL = 1e-6             # loader + front end against Operator.K
INT16_TOL = 1e-3              # the same from a file quantised to 16 bits at full scale
IQ_TOL = 1e-6                 # IQ samples against the real traces they were made from
PERIOD_FRACTION = 20.0        # a planted time-zero error is recovered to a period / 20

F0, C, FS = Q_(2.0, "MHz"), Q_(1540.0, "m/s"), Q_(8.0, "MHz")
LAM = wavelength(F0, C)
LAM_UM = float(LAM.to("um").magnitude)
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
RECORD = Q_([44.0, 84.0], "us")
PULSE = Pulse(F0)
CHI = 0.7 - 0.2j
X_UM = 3210.0
TW_PEAK, LENS = 0.75, 0.5     # wavelengths, as a Verasonics file gives them


def _planar(n=12, seed=0) -> Aperture:
    return random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))


def _curved(n=12) -> Aperture:
    """Elements on an arc of radius 60 mm, apex at the origin, normals along the radius."""
    radius = 60000.0
    ang = np.linspace(-0.2, 0.2, n)
    pos = np.stack([radius * np.sin(ang), np.zeros(n), radius * np.cos(ang) - radius], axis=1)
    normals = np.stack([np.sin(ang), np.zeros(n), np.cos(ang)], axis=1)
    return Aperture(Q_(pos, "um"), normals, "curved")


def _traces(ap, medium=None):
    medium = isolated(Q_(X_UM, "um"), Z, chi=CHI) if medium is None else medium
    return synthesise(ap, ap, medium, FS, F0, RECORD, C)              # (M, Q, T), element by element


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---- a writer for Verasonics-style MATLAB 7.3 files ------------------------------------------

def _put(g, name, value):
    """A MATLAB array: stored transposed (column-major), text as uint16 character codes."""
    if isinstance(value, str):
        d = g.create_dataset(name, data=np.array([[ord(ch)] for ch in value], dtype=np.uint16))
        d.attrs["MATLAB_class"] = np.bytes_("char")
        return d
    a = np.atleast_2d(np.asarray(value))
    d = g.create_dataset(name, data=np.ascontiguousarray(a.T))
    d.attrs["MATLAB_class"] = np.bytes_("double" if a.dtype.kind == "f" else str(a.dtype))
    return d


def _put_struct_array(f, g, fields: dict):
    """A 1 x n struct array: one dataset of object references per field."""
    refs = f.require_group("#refs#")
    for name, values in fields.items():
        d = g.create_dataset(name, shape=(len(values), 1), dtype=h5py.ref_dtype)
        for i, v in enumerate(values):
            d[i, 0] = _put(refs, f"r{len(refs)}", v).ref


def write_verasonics(path, stored, ap, *, tx_apod, tx_aperture=None, rx_aperture=None,
                     waveform=None, polarity=(1.0,), header_shift_us=0.0, dtype=np.float64, full_scale=None):
    """``stored`` (frames, events, channels, T): what the scanner kept, one block of T rows per
    event. ``tx_apod`` (events, channels or elements) and the optional multiplexer apertures
    (1-based first element, per event) follow the scanner's conventions. ``header_shift_us``
    plants an error: the header then claims a first sample that much later than the truth."""
    frames, events, channels, n_t = stored.shape
    n_el = ap.n_elements
    f_mhz, fs_mhz = float(F0.to("MHz").magnitude), float(FS.to("MHz").magnitude)
    t_first = float(RECORD.to("us").magnitude[0]) + header_shift_us
    start_depth = 0.5 * (t_first * f_mhz + TW_PEAK + 2 * LENS)       # first sample at 2 startDepth - peak - 2 lens
    spw = fs_mhz / f_mhz
    pos = ap.positions.to("um").magnitude / LAM_UM
    azimuth = np.arctan2(ap.normals[:, 0], ap.normals[:, 2])
    # MATLAB keeps rows x channels x frames, a block of T rows per event; HDF5 holds it reversed
    data = np.moveaxis(stored, 1, 2).reshape(frames, channels, events * n_t)
    if full_scale is not None:
        data = np.rint(data / full_scale * 32767.0)
    with h5py.File(path, "w") as f:
        trans = f.create_group("Trans")
        _put(trans, "name", "TEST-1")
        _put(trans, "units", "wavelengths")
        _put(trans, "frequency", f_mhz)
        _put(trans, "numelements", float(n_el))
        _put(trans, "lensCorrection", LENS)
        _put(trans, "ElementPos", np.concatenate([pos, azimuth[:, None], np.zeros((n_el, 1))], axis=1))
        res = f.create_group("Resource").create_group("Parameters")
        _put(res, "speedOfSound", float(C.to("m/s").magnitude))
        _put(res, "numRcvChannels", float(channels))
        tw = f.create_group("TW")
        if len(polarity) == 1:
            _put(tw, "Parameters", [[f_mhz, 0.67, 2.0, polarity[0]]])
            _put(tw, "peak", TW_PEAK)
        else:
            _put_struct_array(f, tw, {"Parameters": [[[f_mhz, 0.67, 2.0, p]] for p in polarity],
                                      "peak": [TW_PEAK] * len(polarity)})
        tx = {"Apod": [np.asarray(a, dtype=float)[None, :] for a in tx_apod],
              "Delay": [np.zeros((1, len(a))) for a in tx_apod],
              "waveform": [1.0 if waveform is None else float(w) for w in (waveform or [1] * events)]}
        if tx_aperture is not None:
            tx["aperture"] = [float(a) for a in tx_aperture]
        _put_struct_array(f, f.create_group("TX"), tx)
        rcv = {"startSample": [], "endSample": [], "framenum": [], "acqNum": [], "startDepth": [], "endDepth": [],
               "samplesPerWave": [], "ADCRate": [], "decimFactor": [], "Apod": []}
        if rx_aperture is not None:
            rcv["aperture"] = []
        for fr in range(frames):
            for k in range(events):
                rcv["startSample"].append(float(k * n_t + 1))
                rcv["endSample"].append(float((k + 1) * n_t))
                rcv["framenum"].append(float(fr + 1))
                rcv["acqNum"].append(float(k + 1))
                rcv["startDepth"].append(start_depth)
                rcv["endDepth"].append(start_depth + n_t / (2 * spw))
                rcv["samplesPerWave"].append(spw)
                rcv["ADCRate"].append(fs_mhz * 2)
                rcv["decimFactor"].append(2.0)
                rcv["Apod"].append(np.ones((1, channels)))
                if rx_aperture is not None:
                    rcv["aperture"].append(float(rx_aperture[k]))
        _put_struct_array(f, f.create_group("Receive"), rcv)
        cell = f.create_dataset("RcvData", shape=(1, 1), dtype=h5py.ref_dtype)
        raw = f.require_group("#refs#").create_dataset("rcv", data=np.ascontiguousarray(data.astype(dtype)))
        cell[0, 0] = raw.ref
        cell.attrs["MATLAB_class"] = np.bytes_("cell")
    return path


def _element_file(path, ap, y=None, **kw):
    """One transmit per element, every element received: events = elements, channels = elements."""
    y = _traces(ap) if y is None else y
    return write_verasonics(path, y[None], ap, tx_apod=np.eye(ap.n_elements), **kw)


# ---- the loader -------------------------------------------------------------------------------

@needs_h5py
@pytest.mark.parametrize("make", [_planar, _curved])
def test_a_verasonics_style_file_through_loader_and_front_end_equals_operator_K(tmp_path, make):
    from asterism.io import verasonics
    from experiments.real_data import operator_from_recording

    ap = make()
    rec = verasonics.read(_element_file(tmp_path / "fsa.mat", ap))
    assert rec.shape == (1, ap.n_elements, ap.n_elements, 320) and not rec.iq
    assert rec.fs.to("MHz").magnitude == pytest.approx(8.0) and rec.f0.to("MHz").magnitude == pytest.approx(2.0)
    assert np.allclose(rec.t0.to("us").magnitude, 44.0, rtol=0, atol=1e-9)             # the deposit's convention
    assert np.allclose(rec.aperture.positions.to("um").magnitude, ap.positions.to("um").magnitude, rtol=0, atol=1e-6)
    assert np.allclose(rec.aperture.normals, ap.normals, rtol=0, atol=1e-12)
    assert np.array_equal(rec.weights, np.eye(ap.n_elements)) and not rec.dead.any()

    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    medium = isolated(Q_(X_UM, "um"), Z, chi=CHI)
    gate = frontend.gate_around(echo_window(ap, ap, medium, C), 6.0 * PULSE.sigma_t)
    assert _rel(rec.to_matrix(pulse_gain=PULSE.gain), K) < MATRIX_TOL
    assert _rel(rec.to_matrix(gate=gate, pulse_gain=PULSE.gain), K) < MATRIX_TOL
    # the operator built from the recording alone is the one the traces were made with
    op = operator_from_recording(rec, Z, ROI)
    assert op.shape == K.shape and _rel(op.K(Centroid(Q_(X_UM, "um"), CHI, 0)), K) < 1e-9


@needs_h5py
def test_traces_are_read_lazily_and_one_event_at_a_time(tmp_path):
    from asterism.io import verasonics

    ap = _planar()
    y = _traces(ap)
    rec = verasonics.read(_element_file(tmp_path / "fsa.mat", ap, y))
    one = rec.traces(0, events=[5], samples=slice(100, 180))
    assert one.shape == (1, ap.n_elements, 80) and np.array_equal(one[0], y[5][:, 100:180])
    assert np.array_equal(rec.traces(0), y)
    with pytest.raises(IndexError):
        rec.traces(1)


@needs_h5py
def test_a_file_quantised_to_16_bits_agrees_within_its_quantisation(tmp_path):
    from asterism.io import verasonics

    ap = _planar()
    y = _traces(ap)
    rec = verasonics.read(_element_file(tmp_path / "int16.mat", ap, y, dtype=np.int16, full_scale=float(np.abs(y).max())))
    assert rec.traces(0).dtype == np.int16
    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    Y = rec.to_matrix(pulse_gain=PULSE.gain) * float(np.abs(y).max()) / 32767.0
    assert MATRIX_TOL < _rel(Y, K) < INT16_TOL                 # the quantisation is seen, and is all there is


@needs_h5py
def test_hadamard_encoded_transmits_with_two_polarities_decode_to_the_element_matrix(tmp_path):
    """Every element fires in every event with the sign of a Hadamard row; odd events use the
    inverted waveform with the apodisation negated, so the weight is apodisation x polarity."""
    from scipy.linalg import hadamard

    from asterism.io import verasonics

    ap = _planar(n=16)
    y = _traces(ap)
    H = hadamard(16).astype(float)
    encoded = np.einsum("ke,eqt->kqt", H, y)
    apod = np.where((np.arange(16) % 2 == 1)[:, None], -H, H)
    path = write_verasonics(tmp_path / "had.mat", encoded[None], ap, tx_apod=apod,
                            waveform=[1 + k % 2 for k in range(16)], polarity=(1.0, -1.0))
    rec = verasonics.read(path)
    assert np.array_equal(rec.weights, H)
    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    assert _rel(rec.to_matrix(pulse_gain=PULSE.gain), K) < MATRIX_TOL
    assert _rel(rec.to_matrix(pulse_gain=PULSE.gain, decode=False), H @ K) < MATRIX_TOL


@needs_h5py
def test_multiplexed_receive_apertures_are_merged_and_their_overlap_is_kept(tmp_path):
    """24 elements behind 16 channels: each element fires twice, received on elements 1-16 and
    9-24. A channel holds the element with the same index modulo 16 (the deposit's loader)."""
    from asterism.io import verasonics
    from experiments.real_data import duplicate_pairs

    ap = _planar(n=24)
    y = _traces(ap)
    rng = np.random.default_rng(3)
    stored, tx_apod, tx_ap, rx_ap = [], [], [], []
    for e in range(24):
        for first in (1, 9):
            els = np.arange(first - 1, first + 15)
            block = np.zeros((16, y.shape[-1]))
            block[els % 16] = y[e, els] + 1e-4 * np.abs(y).max() * rng.normal(size=(16, y.shape[-1]))
            stored.append(block)
            a_tx = 1 if e < 16 else 9                       # a transmit aperture that holds the element
            tx_apod.append(np.eye(24)[e, a_tx - 1:a_tx + 15])
            tx_ap.append(a_tx)
            rx_ap.append(first)
    path = write_verasonics(tmp_path / "mux.mat", np.array(stored)[None], ap, tx_apod=tx_apod,
                            tx_aperture=tx_ap, rx_aperture=rx_ap)
    rec = verasonics.read(path)
    assert rec.shape == (1, 24, 24, 320) and rec.event_transmit.tolist() == [e for e in range(24) for _ in (0, 1)]
    assert np.array_equal(rec.weights, np.eye(24))
    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    Y = rec.to_matrix(pulse_gain=PULSE.gain)
    assert _rel(Y, K) < 2e-3                                              # the planted noise, nothing else
    first, second = duplicate_pairs(rec, rec.event_matrix(0, pulse_gain=PULSE.gain))
    assert first.shape == (24, 8) and second.shape == (24, 8)             # elements 9-16, measured twice
    assert np.allclose(0.5 * (first + second), Y[:, 8:16], rtol=0, atol=1e-12 * np.abs(K).max())
    assert 0 < np.linalg.norm(first - second) < 5e-3 * np.linalg.norm(first)


# ---- the three new front-end functions ----------------------------------------------------------

def test_demodulate_about_with_one_centre_is_the_common_gate():
    ap = _planar()
    y = _traces(ap)
    centre, length = Q_(61.03, "us"), Q_(9.21, "us")
    gate = Q_([61.03 - 9.21 / 2, 61.03 + 9.21 / 2], "us")
    common = frontend.demodulate(y, FS, F0, t0=Q_(44.0, "us"), gate=gate, pulse_gain=PULSE.gain)
    about = frontend.demodulate_about(y, FS, F0, t0=Q_(44.0, "us"), centre=Q_(np.full(y.shape[:2], 61.03), "us"),
                                      length=length, pulse_gain=PULSE.gain)
    assert about.shape == common.shape and _rel(about, common) < 1e-12
    assert np.allclose(frontend.demodulate_about(y, FS, F0, t0=Q_(44.0, "us"), centre=centre, length=length,
                                                 pulse_gain=PULSE.gain), common, rtol=1e-12, atol=0)


def test_demodulate_about_keeps_the_target_and_drops_a_scatterer_elsewhere_on_the_range_shell():
    """Two scatterers at the same depth, 20 mm apart: a common range gate takes both, a gate
    centred pair by pair on the first one's two-way delay takes the first alone wherever the
    second's echo is a gate length away."""
    ap = _planar()
    op = Operator(ap, ap, LAM, Z, ROI)
    target = isolated(Q_(X_UM, "um"), Z, chi=CHI)
    both = isolated(Q_([X_UM, X_UM + 20000.0], "um"), Z, chi=np.array([CHI, 0.9 * CHI]))
    y = _traces(ap, both)
    K = op.K(Centroid(Q_(X_UM, "um"), CHI, 0))
    common = frontend.demodulate(y, FS, F0, t0=Q_(44.0, "us"), pulse_gain=PULSE.gain)
    assert _rel(common, K) > 0.5                                             # the shell holds both
    x = ap.positions.to("um").magnitude
    c_um_us = float(C.to("um/us").magnitude)
    d1 = np.linalg.norm(np.array([X_UM, 0.0, 40000.0]) - x, axis=1) / c_um_us
    d2 = np.linalg.norm(np.array([X_UM + 20000.0, 0.0, 40000.0]) - x, axis=1) / c_um_us
    centre = d1[:, None] + d1[None, :]
    length = 6.0
    about = frontend.demodulate_about(y, FS, F0, t0=Q_(44.0, "us"), centre=Q_(centre, "us"), length=Q_(length, "us"),
                                      taper=0.25, pulse_gain=PULSE.gain)
    apart = np.abs((d2[:, None] + d2[None, :]) - centre) > length / 2 + 6.0 * PULSE.sigma_t_us
    assert apart.mean() > 0.25                                               # the test has pairs to stand on
    assert np.max(np.abs(about - K)[apart]) < MATRIX_TOL * np.abs(K).max()
    assert _rel(frontend.demodulate_about(_traces(ap, target), FS, F0, t0=Q_(44.0, "us"), centre=Q_(centre, "us"),
                                          length=Q_(length, "us"), pulse_gain=PULSE.gain), K) < MATRIX_TOL


def test_demodulate_iq_equals_demodulate_of_the_real_traces():
    """IQ samples made from the real traces (analytic signal, mixed down by 2.3 MHz, every
    second sample kept) give the matrix the real traces give, half factor included. The gate
    holds every echo (52-56 us) on its flat part (49-79 us), as the gated tolerance presumes:
    with the echoes on a taper the two sampling rates differ at 1e-5."""
    from scipy.signal import hilbert

    ap = _planar()
    y = _traces(ap)
    t = 44.0 + np.arange(y.shape[-1]) / 8.0
    f_demod = 2.3
    iq = (hilbert(y, axis=-1) * np.exp(-2j * np.pi * f_demod * t))[..., ::2].astype(np.complex128)
    gate = Q_([44.0, 84.0], "us")
    real = frontend.demodulate(y, FS, F0, t0=Q_(44.0, "us"), gate=gate, pulse_gain=PULSE.gain)
    from_iq = frontend.demodulate_iq(iq, Q_(4.0, "MHz"), F0, t0=Q_(44.0, "us"), f_demod=Q_(f_demod, "MHz"),
                                     gate=gate, pulse_gain=PULSE.gain)
    assert _rel(from_iq, real) < IQ_TOL
    with pytest.raises(ValueError, match="complex"):
        frontend.demodulate_iq(y, FS, F0, t0=Q_(44.0, "us"), f_demod=F0)


def test_hadamard_decode_inverts_any_full_rank_basis_and_refuses_one_that_is_not():
    from scipy.linalg import hadamard

    rng = np.random.default_rng(0)
    elements = rng.normal(size=(8, 5, 7)) + 1j * rng.normal(size=(8, 5, 7))
    H = hadamard(8).astype(float)
    assert np.allclose(frontend.hadamard_decode(np.einsum("ke,eqt->kqt", H, elements), H), elements, rtol=0, atol=1e-12)
    W = rng.normal(size=(12, 8))                               # more events than elements: least squares
    assert np.allclose(frontend.hadamard_decode(np.einsum("ke,eqt->kqt", W, elements), W), elements, rtol=0, atol=1e-10)
    moved = np.moveaxis(np.einsum("ke,eqt->kqt", H, elements), 0, 1)
    assert np.allclose(frontend.hadamard_decode(moved, H, axis=1), np.moveaxis(elements, 0, 1), rtol=0, atol=1e-12)
    silent = H.copy()
    silent[:, 3] = 0.0                                         # an element that never fires stays empty
    out = frontend.hadamard_decode(np.einsum("ke,eqt->kqt", silent, elements), silent)
    assert np.all(out[3] == 0) and np.allclose(np.delete(out, 3, axis=0), np.delete(elements, 3, axis=0), atol=1e-12)
    with pytest.raises(ValueError, match="rank"):
        frontend.hadamard_decode(elements[:4], H[:4])


# ---- time zero ------------------------------------------------------------------------------------

@needs_h5py
@pytest.mark.parametrize("shift_us", [0.0, 0.35, -0.2])
def test_a_planted_time_zero_offset_is_recovered(tmp_path, shift_us):
    """The header claims a first sample ``shift_us`` later than the truth. The point-target fit
    (group delay per pair, then position and one offset by least squares) returns the offset
    and the position, from a start half a millimetre away."""
    from asterism.io import verasonics
    from experiments.real_data import fit_point

    ap = _planar(n=16)
    rec = verasonics.read(_element_file(tmp_path / "shift.mat", ap, header_shift_us=shift_us))
    fit = fit_point(rec, Q_([X_UM + 300.0, 0.0, 40000.0 - 400.0], "um"))
    period_us = 1.0 / float(F0.to("MHz").magnitude)
    assert abs(fit["t_off_us"] - shift_us) < period_us / PERIOD_FRACTION
    assert np.linalg.norm(np.asarray(fit["position_um"]) - [X_UM, 0.0, 40000.0]) < LAM_UM / 20
    assert fit["pair_phase_rms_rad"] < 2 * np.pi / 200 and fit["element_rms_us"] < period_us / 200
    assert fit["coherence"] > 0.999
    assert fit["c_m_s"] == pytest.approx(1540.0)                                  # held at the scanner's value
    free = fit_point(rec, Q_([X_UM + 300.0, 0.0, 40000.0 - 400.0], "um"), fit_c=True)
    assert free["c_m_s"] == pytest.approx(1540.0, rel=5e-3)
    assert abs(free["t_off_us"] - shift_us) < period_us / 4                       # c, depth and offset trade off


def test_a_wire_no_brighter_than_the_speckle_around_it_is_still_located():
    """What the phantom recordings are: trace by trace the wire's echo is as strong as the
    speckle arriving with it, and its image stands out by the coherent gain alone. A fit to the
    delay of each pair's echo (the first version of ``fit_point``) is then a fit to noise; one
    read from sums over the aperture finds the wire and the planted time zero."""
    from asterism.io.recording import RawRecording
    from asterism.synth.scatter import Scatterers
    from experiments.real_data import fit_point, gate_volume

    ap = _planar(n=32)
    truth, shift_us = np.array([X_UM, 0.0, 40000.0]), 0.2
    wire = Scatterers(Q_(truth[None, :], "um"), np.array([1.0]))
    lo, hi = echo_window(ap, ap, wire, C).to("us").magnitude
    speckle = gate_volume(ap, Q_([lo - 2.0, hi + 2.0], "us"), C, 3000, np.random.default_rng(8))
    keep = np.linalg.norm(speckle.positions.to("um").magnitude - truth[None, :], axis=1) > 1500.0
    speckle = Scatterers(Q_(speckle.positions.to("um").magnitude[keep], "um"), speckle.chi[keep])
    s_lo, s_hi = echo_window(ap, ap, speckle, C).to("us").magnitude
    record = Q_([np.floor(s_lo - 9 * PULSE.sigma_t_us), np.ceil(s_hi + 9 * PULSE.sigma_t_us)], "us")
    first = float(record.magnitude[0])
    y_wire = synthesise(ap, ap, wire, FS, F0, record, C)
    y_speckle = synthesise(ap, ap, speckle, FS, F0, record, C)

    def about(y):
        rec = RawRecording.from_arrays(ap, y[None], FS, F0, C, Q_(first, "us"))
        return rec.to_matrix(about=Q_(truth, "um"), length=Q_(4.0, "us"))

    level = np.linalg.norm(about(y_wire)) / np.linalg.norm(about(y_speckle))      # equal energy under the wire's gate
    rec = RawRecording.from_arrays(ap, (y_wire + level * y_speckle)[None], FS, F0, C, Q_(first + shift_us, "us"))
    fit = fit_point(rec, Q_(truth + np.array([200.0, 0.0, -300.0]), "um"))
    period_us = 0.5
    assert 0.6 < fit["coherence"] < 0.9          # equal parts wire and speckle pair by pair: 1 / E|1 + exp(i phi)| = 0.79
    assert fit["pair_phase_rms_rad"] > 0.6       # ... and a phase that is anywhere in a half turn
    # depth comes from the wavefront's curvature alone, which speckle blurs; what the fit then
    # holds to a twentieth of a period is the echo's arrival, depth and time zero taken together
    depth_error_us = 2.0 * (fit["position_um"][2] - truth[2]) / float(C.to("um/us").magnitude)
    assert abs(fit["t_off_us"] - shift_us + depth_error_us) < period_us / PERIOD_FRACTION
    assert abs(fit["position_um"][0] - truth[0]) < 150.0 and abs(fit["position_um"][2] - truth[2]) < 3000.0
    assert fit["element_rms_us"] < period_us / 8                                # 32 elements a side: 15 dB of gain each


# ---- one sound speed and one time zero from several wires (E31's reconcile) ------------------------

C_MEDIUM, C_START, SHIFT_US = 1475.0, 1450.0, 0.3   # m/s, m/s, us: the start 1.7 % slow, the header's first sample late
SPREAD = ((-6.0, 18.0), (4.0, 28.0), (-2.0, 40.0), (6.0, 48.0))       # (x, z) mm: two-way times 24-65 us
CLOSE = ((-2.0, 40.0), (-8.0, 44.0), (6.0, 48.0))                     # 55-65 us: within a fifth of their mean
RECONCILE = {"c_start_m_s": C_START, "gate_periods": 8.0, "taper": 0.25, "speed_rounds": 2}


def _starts(wires):
    """Where an image at the start speed puts each wire, give or take a pixel: the curvature of
    the wavefront fixes depth x speed, so a wire at z is seen at z c / c_start."""
    return [{"x_mm": x + 0.2, "z_mm": z * C_MEDIUM / C_START - 0.3} for x, z in wires]


@pytest.fixture(scope="module")
def wires_in_speckle():
    """A 48-element line array (38 mm) over five wires in a plane of speckle, the medium at
    1475 m/s; the header says 1540 m/s, as a scanner's does, and a first sample 0.3 us later
    than the truth. Each wire is scaled to the energy of the speckle under its own gate: trace
    by trace it is no brighter than what arrives with it, which is the phantom recordings' regime."""
    from asterism.geometry.array import filled
    from asterism.io.recording import RawRecording
    from experiments.real_data import gate_volume

    ap = filled(Q_(0.8, "mm"), Q_(37.6, "mm"))
    c = Q_(C_MEDIUM, "m/s")
    truths = np.array([[1e3 * x, 0.0, 1e3 * z] for x, z in dict.fromkeys(SPREAD + CLOSE)])
    lo, hi = echo_window(ap, ap, Scatterers(Q_(truths, "um"), np.ones(len(truths))), c).to("us").magnitude
    speckle = gate_volume(ap, Q_([lo - 3.0, hi + 3.0], "us"), c, 4000, np.random.default_rng(9))
    pos = speckle.positions.to("um").magnitude
    clear = np.min(np.linalg.norm(pos[:, None, :] - truths[None], axis=2), axis=1) > 1500.0
    speckle = Scatterers(Q_(pos[clear], "um"), speckle.chi[clear])
    s_lo, s_hi = echo_window(ap, ap, speckle, c).to("us").magnitude
    record = Q_([np.floor(s_lo - 9 * PULSE.sigma_t_us), np.ceil(s_hi + 9 * PULSE.sigma_t_us)], "us")
    first = Q_(float(record.magnitude[0]), "us")
    y = synthesise(ap, ap, speckle, FS, F0, record, c)
    plain = RawRecording.from_arrays(ap, y[None], FS, F0, c, first)
    total = y.copy()
    for t in truths:
        y_wire = synthesise(ap, ap, Scatterers(Q_(t[None, :], "um"), np.array([1.0])), FS, F0, record, c)
        wire = RawRecording.from_arrays(ap, y_wire[None], FS, F0, c, first)
        gate = {"about": Q_(t, "um"), "length": Q_(4.0, "us")}
        total += np.linalg.norm(plain.to_matrix(**gate)) / np.linalg.norm(wire.to_matrix(**gate)) * y_wire
    return RawRecording.from_arrays(ap, total[None], FS, F0, C, first + Q_(SHIFT_US, "us"))


def test_wires_at_several_depths_in_speckle_give_the_medium_s_speed_and_one_time_zero(wires_in_speckle):
    """``point_target.reconcile`` in the phantom's regime. At the start speed each wire's fit
    returns an offset that grows with its depth, t_off = t0 + T (1 - c^2 / c_start^2): 0.6 us
    of scatter over these four wires and 1.5 us of error on the mean. The slope over two-way
    times of 24-65 us gives the speed, and at that speed the offsets are one number. Tolerances
    fixed before the first run: speed error, scatter of the offsets and error of their mean each
    under a third of what they are at the start speed; no wire loses focus on the way."""
    from experiments.point_target import reconcile

    out = reconcile(wires_in_speckle, _starts(SPREAD), RECONCILE)
    start, end = out["rounds"][0], out["rounds"][-1]
    assert out["speed_note"] is None and len(out["rounds"]) == 3 and start["c_m_s"] == C_START
    assert abs(out["c_m_s"] - C_MEDIUM) < abs(C_START - C_MEDIUM) / 3
    assert out["t_off_sd_us"] < np.std(start["t_off_us"], ddof=1) / 3
    assert abs(out["t_off_us"] - SHIFT_US) < abs(np.mean(start["t_off_us"]) - SHIFT_US) / 3
    assert np.min(np.asarray(end["coherence"]) / np.asarray(start["coherence"])) > 0.95


def test_wires_within_a_fifth_of_their_two_way_time_leave_the_speed_as_started(wires_in_speckle):
    """Three wires at 40-48 mm, as the L12-5 recording's span 26-33 us: the slope over so short
    a span is too uncertain to be a speed, and ``reconcile`` says so instead of following it."""
    from experiments.point_target import reconcile

    out = reconcile(wires_in_speckle, _starts(CLOSE), RECONCILE)
    assert out["c_m_s"] == C_START and len(out["rounds"]) == 1 and "fifth" in out["speed_note"]
    assert all(f["c_m_s"] == C_START for f in out["fits"])


def test_a_speed_step_that_puts_a_wire_out_of_focus_is_undone(monkeypatch):
    """The other guard the L12-5 recording needed (followed, its speed went 1450 -> 1415 -> 1544
    m/s while every wire's coherence fell from 0.1 to 0.01). A stand-in for the fit: wires in
    focus only at the start speed, and offsets whose slope asks for a 1.5 % slower medium. The
    step is taken, the wires go out of focus, the step is undone and the reason given. With
    fewer than three wires no step is taken, and that is said too."""
    from asterism.io.recording import RawRecording
    from experiments import point_target

    def stand_in(rec, start, *, c, periods, taper):
        c_m_s = float(c.to("m/s").magnitude)
        z = float(start.to("um").magnitude[2])
        return {"position_um": [0.0, 0.0, z], "c_m_s": c_m_s, "t_off_us": 0.03 * 2.0 * z / c_m_s,
                "coherence": 0.5 if c_m_s == C_START else 0.2}

    monkeypatch.setattr(point_target, "fit_point", stand_in)
    rec = RawRecording.from_arrays(_planar(n=4), np.zeros((1, 4, 4, 8)), FS, F0, C, Q_(0.0, "us"))
    wires = [{"x_mm": 0.0, "z_mm": z} for z in (20.0, 35.0, 50.0)]
    out = point_target.reconcile(rec, wires, RECONCILE)
    assert out["c_m_s"] == C_START and len(out["rounds"]) == 1 and "out of focus" in out["speed_note"]
    assert all(f["c_m_s"] == C_START for f in out["fits"])
    two = point_target.reconcile(rec, wires[:2], RECONCILE)
    assert two["c_m_s"] == C_START and len(two["rounds"]) == 1 and "three" in two["speed_note"]


@needs_h5py
def test_the_coarse_image_peaks_on_the_scatterer(tmp_path):
    from asterism.io import verasonics
    from experiments.real_data import coarse_image

    ap = _planar(n=16)
    rec = verasonics.read(_element_file(tmp_path / "img.mat", ap))
    xs, zs = Q_(np.arange(-2.0, 8.01, 0.25), "mm"), Q_(np.arange(36.0, 44.01, 0.25), "mm")
    image = coarse_image(rec, xs, zs)
    i, j = np.unravel_index(int(np.argmax(image)), image.shape)
    assert image.shape == (zs.size, xs.size)
    assert abs(xs.magnitude[j] - X_UM / 1000.0) <= 0.25 and abs(zs.magnitude[i] - 40.0) <= 0.25


# ---- the matrix format ------------------------------------------------------------------------------

def _header(ap):
    return {"format": "asterism-matrix-1", "f0_mhz": 2.0, "c_m_s": 1540.0,
            "tx_positions_um": ap.positions.to("um").magnitude.tolist(), "tx_normals": ap.normals.tolist(),
            "rx_positions_um": ap.positions.to("um").magnitude.tolist(), "rx_normals": ap.normals.tolist(),
            "gate_us": [50.0, 78.0], "source": "tests/test_recording.py"}


def test_matrix_recording_round_trips_bit_for_bit(tmp_path):
    from asterism.io.recording import MatrixRecording

    ap = _planar()
    rng = np.random.default_rng(1)
    blocks = rng.normal(size=(3, 12, 12)) + 1j * rng.normal(size=(3, 12, 12))
    rec = MatrixRecording(_header(ap), blocks)
    path = rec.save(tmp_path / "blocks.npz")
    back = MatrixRecording.load(path)
    assert back.header == rec.header and np.array_equal(back.matrices, blocks) and back.matrices.dtype == np.complex128
    assert back.n_blocks == 3 and back.shape == (12, 12)
    assert np.array_equal(back.aperture_tx.positions.to("um").magnitude, ap.positions.to("um").magnitude)
    assert back.lam.to("um").magnitude == pytest.approx(770.0) and back.aperture_rx.n_elements == 12


def test_matrix_recording_refuses_a_header_field_it_does_not_know(tmp_path):
    """The allow-list is what keeps a rehearsal recording from carrying its answer: a field the
    format does not name is refused when the recording is made and again when a file is read."""
    from asterism.io.recording import HEADER_FIELDS, MatrixRecording

    ap = _planar()
    blocks = np.zeros((2, 12, 12), dtype=complex)
    assert set(_header(ap)) <= set(HEADER_FIELDS)
    with pytest.raises(ValueError, match="truth_x_um"):
        MatrixRecording({**_header(ap), "truth_x_um": [1.0]}, blocks)
    path = tmp_path / "leak.npz"
    np.savez(path, matrices=blocks, header=json.dumps({**_header(ap), "truth_x_um": [1.0]}))
    with pytest.raises(ValueError, match="truth_x_um"):
        MatrixRecording.load(path)
    np.savez(path, matrices=blocks, header=json.dumps(_header(ap)), extra=np.zeros(3))
    with pytest.raises(ValueError, match="extra"):
        MatrixRecording.load(path)


def test_matrix_recording_refuses_a_header_that_does_not_fit_its_matrices():
    from asterism.io.recording import MatrixRecording

    ap = _planar()
    blocks = np.zeros((2, 12, 12), dtype=complex)
    with pytest.raises(ValueError, match="f0_mhz"):
        MatrixRecording({k: v for k, v in _header(ap).items() if k != "f0_mhz"}, blocks)
    with pytest.raises(ValueError, match="format"):
        MatrixRecording({**_header(ap), "format": "asterism-matrix-9"}, blocks)
    with pytest.raises(ValueError, match="12"):
        MatrixRecording(_header(ap), np.zeros((2, 11, 12), dtype=complex))
    with pytest.raises(ValueError, match="blocks"):
        MatrixRecording(_header(ap), np.zeros((12, 12), dtype=complex))
    with pytest.raises(ValueError, match="block_state"):
        MatrixRecording({**_header(ap), "block_state": [0, 1, 0]}, blocks)


@needs_h5py
def test_a_raw_recording_becomes_a_matrix_recording_the_operator_can_be_built_from(tmp_path):
    from asterism.io import verasonics
    from asterism.io.recording import MatrixRecording, to_matrix_recording
    from experiments.real_data import operator_from_recording

    ap = _planar()
    rec = verasonics.read(_element_file(tmp_path / "fsa.mat", ap))
    gate = Q_([44.0, 84.0], "us")                                  # flat part 49-79 us; the echoes are at 52-56
    blocks = to_matrix_recording(rec, frames=[0], gate=gate, pulse_gain=PULSE.gain, source="synthetic")
    back = MatrixRecording.load(blocks.save(tmp_path / "m.npz"))
    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    assert back.n_blocks == 1 and _rel(back.matrices[0], K) < MATRIX_TOL
    assert back.header["gate_us"] == [44.0, 84.0] and back.header["source"] == "synthetic"
    op = operator_from_recording(back, Z, ROI)
    assert _rel(op.K(Centroid(Q_(X_UM, "um"), CHI, 0)), K) < 1e-9


def test_scatterers_fill_the_volume_a_gate_admits():
    """The speckle simulation of E33: every drawn scatterer has at least one pair whose echo
    falls in the gate, the draw is uniform in volume, and the same seed gives the same medium."""
    from experiments.real_data import gate_volume

    ap = _planar()
    gate = Q_([58.0, 62.0], "us")
    a = gate_volume(ap, gate, C, 4000, np.random.default_rng(5), margin=Q_(0.0, "us"))
    b = gate_volume(ap, gate, C, 4000, np.random.default_rng(5), margin=Q_(0.0, "us"))
    assert isinstance(a, Scatterers) and a.n == 4000 and np.array_equal(a.positions.magnitude, b.positions.magnitude)
    x = ap.positions.to("um").magnitude
    d = np.linalg.norm(a.positions.to("um").magnitude[:, None, :] - x[None, :, :], axis=2) / float(C.to("um/us").magnitude)
    lo, hi = 2 * d.min(axis=1), 2 * d.max(axis=1)
    assert np.all((lo <= 62.0) & (hi >= 58.0))                       # some pair's two-way delay is inside the gate
    assert np.all(a.positions.to("um").magnitude[:, 2] > 0)          # in front of the array
    assert np.allclose(a.positions.to("um").magnitude[:, 1], 0.0)    # a line array: the imaging plane
    assert np.var(a.chi) == pytest.approx(1.0, rel=0.1) and abs(np.mean(a.chi)) < 0.1
    # a curved array: its end elements look sideways, but nothing is drawn behind its apex
    curved = gate_volume(_curved(), gate, C, 2000, np.random.default_rng(5))
    assert curved.positions.to("um").magnitude[:, 2].min() > 0.0
    assert np.abs(curved.positions.to("um").magnitude[:, 0]).max() > 30000.0      # well beyond the 24 mm aperture


def test_the_direct_gated_sum_is_the_trace_path():
    """E33 sums a volume of scatterers under a gate without synthesising traces. For a medium
    small enough to synthesise, the sum equals synth.fmc followed by frontend.demodulate."""
    from experiments.real_data import gate_volume
    from experiments.real_measures import gated_matrix

    ap = _planar()
    gate = Q_([57.0, 63.0], "us")
    medium = gate_volume(ap, gate, C, 400, np.random.default_rng(2), margin=Q_(4 * PULSE.sigma_t_us, "us"))
    lo, hi = echo_window(ap, ap, medium, C).to("us").magnitude
    start = 57.0 - np.ceil((57.0 - lo + 9 * PULSE.sigma_t_us) * 8.0) / 8.0       # a sample on the gate's start
    record = Q_([start, hi + 9 * PULSE.sigma_t_us], "us")
    traced = frontend.demodulate(synthesise(ap, ap, medium, FS, F0, record, C), FS, F0, t0=Q_(start, "us"), gate=gate,
                                 pulse_gain=PULSE.gain)
    assert lo < 57.0 - 2.0 and hi > 63.0 + 2.0                       # echoes on both tapers and outside the gate
    assert _rel(gated_matrix(ap, medium, FS, F0, C, gate), traced) < MATRIX_TOL


def test_an_in_memory_recording_goes_through_the_same_front_end():
    from asterism.io.recording import RawRecording

    ap = _planar()
    y = _traces(ap)
    rec = RawRecording.from_arrays(ap, y[None], FS, F0, C, Q_(44.0, "us"))
    K = Operator(ap, ap, LAM, Z, ROI).K(Centroid(Q_(X_UM, "um"), CHI, 0))
    assert rec.is_element_basis and rec.shape == (1, 12, 12, 320)
    assert _rel(rec.to_matrix(pulse_gain=PULSE.gain), K) < MATRIX_TOL
    with pytest.raises(ValueError, match="frames"):
        RawRecording.from_arrays(ap, y, FS, F0, C, Q_(44.0, "us"))
    # a sub-array is the same recording with fewer elements, in the order asked for
    keep = [9, 1, 4, 5]
    sub = rec.select(keep)
    assert sub.shape == (1, 4, 4, 320) and sub.is_element_basis
    assert np.array_equal(sub.aperture.positions.magnitude, ap.positions.magnitude[keep])
    assert np.allclose(sub.to_matrix(pulse_gain=PULSE.gain), rec.to_matrix(pulse_gain=PULSE.gain)[np.ix_(keep, keep)],
                       rtol=0, atol=1e-18)


def test_the_simulated_point_of_a_recorded_array_is_found_where_it_was_put():
    """E31's prediction: one scatterer through synth.fmc for a curved array, located by the
    point fit with no time-zero offset and no residual."""
    from asterism.io.recording import RawRecording
    from experiments.real_data import fit_point
    from experiments.real_measures import synthetic_point

    ap = _curved(n=16)
    blank = RawRecording.from_arrays(ap, np.zeros((1, 16, 16, 8)), FS, F0, C, Q_(0.0, "us"))
    sim = synthetic_point(blank, Q_([2000.0, 0.0, 38000.0], "um"), C)
    fit = fit_point(sim, Q_([2300.0, 0.0, 38300.0], "um"))
    assert np.linalg.norm(np.asarray(fit["position_um"]) - [2000.0, 0.0, 38000.0]) < LAM_UM / 20
    assert abs(fit["t_off_us"]) < 0.5 / 200 and fit["element_rms_us"] < 0.5 / 200


def test_reciprocity_residual_finds_the_element_ratios_and_leaves_the_noise():
    from experiments.real_measures import reciprocity_residual

    rng = np.random.default_rng(4)
    n, sigma = 24, 1e-3
    S = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    S = S + S.T                                                        # a reciprocal medium
    a = np.exp(0.3 * (rng.normal(size=n) + 1j * rng.normal(size=n)))
    b = np.exp(0.3 * (rng.normal(size=n) + 1j * rng.normal(size=n)))
    clean = a[:, None] * S * b[None, :]
    N0, r0 = reciprocity_residual(clean)
    assert np.max(np.abs(N0)) < 1e-9 * np.abs(clean).max()
    assert np.allclose(r0 / r0[0], (a / b) / (a[0] / b[0]), rtol=1e-8)
    noisy = clean + sigma * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2.0)
    N, _ = reciprocity_residual(noisy)
    assert np.allclose(N, -N.T, rtol=0, atol=1e-15)
    assert np.sqrt(np.mean(np.abs(N[np.triu_indices(n, 1)]) ** 2)) == pytest.approx(sigma, rel=0.15)


def test_the_noise_statistics_read_white_gaussian_noise_as_such_and_see_what_is_not():
    from experiments.real_measures import (energy_rank, excess_kurtosis, median_offdiagonal, participation_ratio,
                                           receive_correlation)

    assert participation_ratio(np.ones(8)) == pytest.approx(8.0) and participation_ratio([1.0, 0.0, 0.0]) == 1.0
    assert energy_rank([3.0, 1.0, 1.0, 1.0], 0.9) == 3 and energy_rank([1.0, 0.0], 0.9) == 1
    rng = np.random.default_rng(6)
    white = rng.normal(size=(40, 64, 32)) + 1j * rng.normal(size=(40, 64, 32))
    gates = np.repeat(np.arange(8), 5)
    uneven = white * rng.uniform(0.5, 2.0, size=(1, 1, 32)) * np.repeat(rng.uniform(1.0, 30.0, size=8), 5)[:, None, None]
    assert abs(excess_kurtosis(white)) < 0.03
    assert abs(excess_kurtosis(uneven, gates)) < 0.03                 # channel gains and depth gain are not kurtosis
    assert excess_kurtosis(uneven) > 1.0                              # ... unless the gates are pooled unscaled
    flat = rng.uniform(-1, 1, size=(40, 64, 32)) + 1j * rng.uniform(-1, 1, size=(40, 64, 32))
    assert excess_kurtosis(flat) == pytest.approx(-1.2, abs=0.03)
    floor = np.sqrt(np.log(2.0) / (40 * 64))
    assert median_offdiagonal(receive_correlation(uneven)) == pytest.approx(floor, rel=0.2)
    common = white + 0.5 * (rng.normal(size=(40, 64, 1)) + 1j * rng.normal(size=(40, 64, 1)))
    assert median_offdiagonal(receive_correlation(common)) == pytest.approx(0.2, abs=0.03)


@needs_h5py
def test_the_band_of_a_gated_echo_is_the_pulse_that_made_it(tmp_path):
    from asterism.io import verasonics
    from experiments.real_measures import echo_band

    ap = _planar()
    rec = verasonics.read(_element_file(tmp_path / "band.mat", ap))
    band = echo_band(rec, 0, Q_([44.0, 84.0], "us"), every=3)
    assert band["bandwidth"] == pytest.approx(0.6, rel=0.03) and band["f_centre_mhz"] == pytest.approx(2.0, rel=0.01)
