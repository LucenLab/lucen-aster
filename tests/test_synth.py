"""The time-domain synthesiser: independent of the forward model, exact in its delays, and
honest about the two conditions its frequency-bin form needs (docs/design/measurement_chain.md 2.1)."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na
from asterism.synth.fmc import Pulse, echo_window, sample_times, synthesise
from asterism.synth.scatter import Scatterers, combine, diffuse, displaced, isolated, sheet
from asterism.units import Q_, BareFloatError

ROOT = Path(__file__).resolve().parents[1]
F0, C, FS = Q_(2.0, "MHz"), Q_(1540.0, "m/s"), Q_(8.0, "MHz")
Z = Q_(40.0, "mm")
RECORD = Q_([44.0, 84.0], "us")
DIRECT_TOL = 1e-10            # synthesised traces against the direct sum, relative to the peak


def _aperture(n=12, seed=0):
    return random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))


def _gains(n, seed):
    rng = np.random.default_rng(seed)
    return rng.lognormal(0.0, 0.3, size=n) * np.exp(2j * np.pi * rng.uniform(size=n))


def _direct(ap, sc, g_tx, g_rx, t_us, pulse):
    """The trace model written out: Re sum_s chi g g' A A env(t - tau) exp(i w0 (t - tau))."""
    x = ap.positions.to("um").magnitude
    y = np.zeros((x.shape[0], x.shape[0], t_us.size), dtype=complex)
    f0 = F0.to("MHz").magnitude
    for r, chi in zip(sc.positions.to("um").magnitude, sc.chi):
        d = np.linalg.norm(r[None, :] - x, axis=1)
        amp = (r[2] - x[:, 2]) / d / d                         # cos(theta) / d for normals along +z
        tau = (d[:, None] + d[None, :]) / 1540.0               # um / (um per us)
        lag = t_us[None, None, :] - tau[:, :, None]
        y += (chi * (g_tx * amp)[:, None, None] * (g_rx * amp)[None, :, None]
              * pulse.envelope(lag) * np.exp(2j * np.pi * f0 * lag))
    return y.real


def test_synth_imports_nothing_from_the_forward_model():
    """By source and at run time: the synthesiser must not share code with what it checks."""
    for path in sorted((ROOT / "src" / "asterism" / "synth").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [f"{'.' * node.level}{node.module or ''}"] + [a.name for a in node.names]
            assert not any("forward" in n for n in names), f"{path.name} imports {names}"
    code = ("import sys, asterism.synth.fmc, asterism.synth.scatter, asterism.acquisition.frontend; "
            "bad = sorted(m for m in sys.modules if m.startswith('asterism.forward')); "
            "sys.exit(1 if bad else 0)")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_traces_equal_the_direct_sum_of_delayed_pulses():
    ap = _aperture()
    g_tx, g_rx = _gains(12, 1), _gains(12, 2)
    sc = Scatterers(Q_([[-7000.0, 0.0, 40000.0], [123.4, 0.0, 40000.012], [19000.0, 0.0, 39990.0]], "um"),
                    np.array([1.0, -0.5 + 0.3j, 2.0]))
    y = synthesise(ap, ap, sc, FS, F0, RECORD, C, gain_tx=g_tx, gain_rx=g_rx)
    ref = _direct(ap, sc, g_tx, g_rx, sample_times(FS, RECORD).magnitude, Pulse(F0))
    assert y.shape == (12, 12, 320) and y.dtype == np.float64
    assert np.max(np.abs(y - ref)) < DIRECT_TOL * np.max(np.abs(ref))


def test_the_same_medium_gives_the_same_bytes():
    ap = _aperture()
    sc = diffuse(Q_([-30.0, 30.0], "mm"), Z, 50, np.random.default_rng(3))
    again = diffuse(Q_([-30.0, 30.0], "mm"), Z, 50, np.random.default_rng(3))
    a = synthesise(ap, ap, sc, FS, F0, RECORD, C)
    b = synthesise(ap, ap, again, FS, F0, RECORD, C)
    assert a.tobytes() == b.tobytes()


def test_an_echo_outside_the_record_is_refused_not_wrapped():
    ap = _aperture()
    with pytest.raises(ValueError, match="wrap around"):
        synthesise(ap, ap, isolated(Q_(0.0, "um"), Z), FS, F0, Q_([53.0, 84.0], "us"), C)
    with pytest.raises(ValueError, match="wrap around"):
        synthesise(ap, ap, isolated(Q_(29000.0, "um"), Z), FS, F0, Q_([44.0, 76.0], "us"), C)


def test_a_sampling_rate_that_aliases_the_envelope_is_refused():
    ap = _aperture()
    with pytest.raises(ValueError, match="aliases"):
        synthesise(ap, ap, isolated(Q_(0.0, "um"), Z), Q_(6.0, "MHz"), F0, RECORD, C)
    synthesise(ap, ap, isolated(Q_(0.0, "um"), Z), Q_(6.0, "MHz"), F0, RECORD, C, bandwidth=0.4)


def test_bare_numbers_are_refused_at_the_interface():
    ap = _aperture()
    with pytest.raises(BareFloatError):
        synthesise(ap, ap, isolated(Q_(0.0, "um"), Z), 8.0e6, F0, RECORD, C)
    with pytest.raises(BareFloatError):
        isolated(0.0, Z)


def test_pulse_numbers():
    p = Pulse(F0, 0.6)
    assert p.sigma_f_mhz == pytest.approx(0.5096, abs=1e-4) and p.sigma_t_us == pytest.approx(0.3123, abs=1e-4)
    assert p.spectrum(0.3 * 2.0) / p.spectrum(0.0) == pytest.approx(0.5)             # -6 dB at +-0.3 f0
    t = np.linspace(-5.0, 5.0, 200001)
    assert 0.5 * np.sum(p.envelope(t)) * (t[1] - t[0]) == pytest.approx(p.gain.to("us").magnitude, rel=1e-9)


def test_echo_window_is_the_range_of_two_way_delays():
    ap = _aperture()
    lo, hi = echo_window(ap, ap, isolated(Q_([0.0, 29975.0], "um"), Z), C).to("us").magnitude
    x_near = float(np.min(np.abs(ap.positions.to("mm").magnitude[:, 0])))
    assert lo == pytest.approx(2 * np.hypot(40.0, x_near) / 1.54, rel=1e-9)
    x_far = float(np.min(ap.positions.to("mm").magnitude[:, 0]))
    assert hi == pytest.approx(2 * np.hypot(40.0, 29.975 - x_far) / 1.54, rel=1e-9)


def test_media_constructors():
    grid = Q_(-29975.0 + 50.0 * np.arange(1200), "um")
    sh = sheet(grid, Z, density=2.0)
    assert sh.n == 1200 and np.allclose(sh.chi, 100.0) and np.allclose(sh.positions.to("mm").magnitude[:, 2], 40.0)
    with pytest.raises(ValueError, match="uniform"):
        sheet(Q_([0.0, 50.0, 120.0], "um"), Z)
    df = diffuse(Q_([-30.0, 30.0], "mm"), Z, 200000, np.random.default_rng(0))
    x = df.positions.to("mm").magnitude[:, 0]
    assert x.min() > -30.0 and x.max() < 30.0 and not np.iscomplexobj(df.chi)
    assert np.sum(df.chi**2) == pytest.approx(60000.0, rel=0.02)          # unit variance per um of line
    dc = diffuse(Q_([-30.0, 30.0], "mm"), Z, 200000, np.random.default_rng(0), complex_chi=True)
    assert np.sum(np.abs(dc.chi) ** 2) == pytest.approx(60000.0, rel=0.02)
    moved = displaced(sh, Q_([0.0, 0.0, 12.0], "nm"))
    assert np.allclose(moved.positions.to("um").magnitude[:, 2], 40000.012, rtol=0, atol=1e-9) and moved.chi is sh.chi
    per = displaced(isolated(Q_([0.0, 5.0], "um"), Z), Q_([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]], "um"))
    assert np.allclose(per.positions.to("um").magnitude, [[1.0, 0.0, 40000.0], [5.0, 0.0, 40002.0]])
    both = combine(isolated(Q_(0.0, "um"), Z, chi=1j), sh)
    assert both.n == 1201 and np.iscomplexobj(both.chi)
    with pytest.raises(ValueError):
        displaced(sh, Q_([0.0, 12.0], "nm"))


def test_echoes_add():
    ap = _aperture()
    a, b = isolated(Q_(-3000.0, "um"), Z, chi=0.7), isolated(Q_(4100.0, "um"), Z, chi=-1.3)
    kw = dict(fs=FS, f0=F0, record=RECORD, c=C)
    y = synthesise(ap, ap, combine(a, b), **kw)
    assert np.allclose(y, synthesise(ap, ap, a, **kw) + synthesise(ap, ap, b, **kw), rtol=0, atol=1e-12 * np.max(np.abs(y)))
