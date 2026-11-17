"""P08's generator of blind rehearsal recordings (``asterism.rehearsal``), held to its brief.

Written before the generator. The generator is written from ``docs/protocols/P08_generator_brief.md``
by an author who has not read the estimator or the simulators that feed it, so these tests hold it
to that brief and to nothing else: they import only the generator, the units and the recording
format, and where they need the physics they write the brief's formula out again below instead of
calling the generator's own. Sizes are small (fewer elements and blocks) except where a statistic
needs the full 64 x 64 matrix; nothing here writes a sealed set. Tolerances are fixed here, before
the generator exists: 1e-12 where two float64 evaluations of one formula meet, 1e-3 for linearity
in a patch's height and 0.5 dB / 20 % where the brief states them.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from asterism.io.recording import FORMAT, HEADER_FIELDS, MatrixRecording
from asterism.rehearsal import generate as gen
from asterism.rehearsal import scene as rs
from asterism.units import db_from_amplitude_ratio

PACKAGE_DIR = Path(rs.__file__).resolve().parent
SRC = PACKAGE_DIR.parents[1]
REPO = Path(__file__).resolve().parents[1]
SEAL = REPO / "tools" / "seal.py"
ENV = {**os.environ, "PYTHONPATH": str(SRC)}

ALLOWED = {"asterism.units", "asterism.geometry.array", "asterism.io.recording"}
FORBIDDEN = ("forward", "estimator", "tissue", "calibration", "validate", "synth")

SEED_A = "0123456789abcdef" * 4
SEED_B = "fedcba9876543210" * 4
SMALL = rs.Sizes(n_elements=12, blocks=(120, 40, 40, 40))
DEPTH = 40_000.0                                  # um: the scatterers' line
WIDTHS = (1084.0, 542.0, 271.0, 136.0)            # um: FWHM of levels 0 to 3
TOLD = {"format", "f0_mhz", "c_m_s", "tx_positions_um", "tx_normals", "rx_positions_um", "rx_normals",
        "block_s", "block_state", "dead_tx", "dead_rx", "unit", "source"}
SCHEMA = {"kind", "patches", "noise_sigma_block", "pose_um", "calibration_eps", "sound_speed_m_s",
          "element_jitter_um", "response", "bulk_um", "clutter_hold_s", "surprise", "artefact"}


# ---- the brief's physics, written out again ------------------------------------------------------

def _response(ex, ez, px, pz, c_m_s):
    """(M, S) a_m(r_s) = cos(theta_m) / d_m * exp(-i k d_m), lengths in um, cos(theta_m) = (z_s - z_m)
    / d_m clipped at 0, k = 2 pi f0 / c with f0 = 2 MHz (2 cycles per us) and c in m/s (= um/us)."""
    k = 2 * np.pi * 2.0 / c_m_s
    dz = pz[None, :] - ez[:, None]
    d = np.hypot(px[None, :] - ex[:, None], dz)
    return np.clip(dz / d, 0.0, None) / d * np.exp(-1j * k * d)


def _brief_matrix(ex, ez, px, pz, chi, c_m_s, g_tx, g_rx):
    """Y[m, q] = g_tx[m] g_rx[q] sum_s chi_s a_m(r_s) a_q(r_s), noise-free."""
    a = _response(ex, ez, px, pz, c_m_s)
    return g_tx[:, None] * ((a * chi) @ a.T) * g_rx[None, :]


def _bump(x, centre, fwhm, profile):
    """The two profiles as the generator documents them, each of full width at half maximum ``fwhm``:
    a Gaussian, and a flat top exp(-ln2 (2|x - c| / fwhm)^8)."""
    u = (x - centre) / fwhm
    if profile == "gaussian":
        return np.exp(-4 * np.log(2) * u ** 2)
    assert profile == "flat-top"
    return np.exp(-np.log(2) * (2 * np.abs(u)) ** 8)


def _lift(scene, x, factor=1.0):
    """z displacement (um) of every scatterer when the scene's patches stand at ``factor`` of their height."""
    out = np.zeros_like(x)
    for p in scene.patches:
        out += factor * p.height_nm * 1e-3 * _bump(x, p.x_um, p.fwhm_um, p.profile)
    return out


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "asterism.rehearsal.generate", *map(str, args)],
                          capture_output=True, text=True, env=ENV)


def _seal(*args):
    return subprocess.run([sys.executable, str(SEAL), *map(str, args)], capture_output=True, text=True, env=ENV)


@pytest.fixture(scope="module")
def small_sets(tmp_path_factory):
    """The open set at SMALL sizes, written by the command line twice from SEED_A and once from SEED_B."""
    root = tmp_path_factory.mktemp("rehearsal")
    runs = {}
    for name, seed in (("a", SEED_A), ("a2", SEED_A), ("b", SEED_B)):
        out, truth = root / name / "out", root / name / "truth.json"
        res = _cli("--seed-hex", seed, "--out", out, "--truth", truth, "--set", "open",
                   "--elements", SMALL.n_elements, "--blocks", SMALL.blocks[0], SMALL.blocks[1])
        assert res.returncode == 0, res.stderr
        runs[name] = (out, truth, res.stdout)
    return runs


# ---- what the generator may import ---------------------------------------------------------------

def _imports(path: Path, package: str):
    """(module, names) of every import in ``path``, relative imports resolved against ``package``."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, ()
        elif isinstance(node, ast.ImportFrom):
            module = node.module
            if node.level:
                parts = package.split(".")
                base = parts[: len(parts) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            yield module, tuple(a.name for a in node.names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            yield "__import__", ()


def _allowed(module: str, names: tuple) -> bool:
    top = module.split(".")[0]
    if top in ("numpy", "scipy"):
        return True
    if top in sys.stdlib_module_names and top != "importlib":
        return True
    if module == "asterism.rehearsal" or module.startswith("asterism.rehearsal."):
        return True
    if module in ALLOWED:
        return True
    return bool(names) and all(f"{module}.{n}" in ALLOWED for n in names)


def test_the_generator_imports_only_numpy_scipy_the_standard_library_and_three_asterism_modules():
    files = sorted(PACKAGE_DIR.glob("*.py"))
    assert {f.name for f in files} >= {"__init__.py", "generate.py"}
    seen = set()
    for f in files:
        for module, names in _imports(f, "asterism.rehearsal"):
            assert _allowed(module, names), f"{f.name} imports {module} {names}"
            seen.add(module)
    assert "asterism.io.recording" in seen                               # it writes the format itself
    # the sealing tool needs nothing but the standard library
    for module, names in _imports(SEAL, "tools"):
        assert module.split(".")[0] in sys.stdlib_module_names and module != "__import__", module


def test_importing_the_generator_loads_no_estimator_simulator_or_experiment_module():
    code = ("import json, pkgutil, sys\n"
            "import asterism.rehearsal as r\n"
            "for m in pkgutil.iter_modules(r.__path__):\n"
            "    __import__('asterism.rehearsal.' + m.name)\n"
            "print(json.dumps(sorted(sys.modules)))\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    assert res.returncode == 0, res.stderr
    loaded = json.loads(res.stdout.strip().splitlines()[-1])
    assert "asterism.rehearsal.generate" in loaded and "asterism.io.recording" in loaded
    bad = [m for m in loaded if m.split(".")[0] == "experiments"
           or any(m == f"asterism.{p}" or m.startswith(f"asterism.{p}.") for p in FORBIDDEN)]
    assert bad == []


# ---- the files -------------------------------------------------------------------------------------

def test_the_same_seed_writes_the_same_bytes_and_another_seed_other_bytes(small_sets):
    def digests(out, truth):
        return {str(p.relative_to(out)): _sha(p) for p in sorted(out.rglob("*")) if p.is_file()}, _sha(truth)

    a, ta = digests(*small_sets["a"][:2])
    a2, ta2 = digests(*small_sets["a2"][:2])
    b, tb = digests(*small_sets["b"][:2])
    assert len(a) == 6 * 8
    assert a == a2 and ta == ta2
    assert set(a) == set(b) and all(a[k] != b[k] for k in a) and ta != tb


def test_recordings_load_and_their_headers_hold_only_allowed_fields_and_no_hint(small_sets):
    out, truth_path, _ = small_sets["a"]
    truth = json.loads(truth_path.read_text())
    assert TOLD <= set(HEADER_FIELDS)
    names = sorted(truth["scenarios"])
    assert sorted(p.name for p in out.iterdir()) == names                  # nothing beside the scenarios
    half = 40_000.0 * np.tan(np.arcsin(0.30))                              # um: half the nominal aperture
    shared = None
    for name in names:
        assert sorted(p.name for p in (out / name).iterdir()) == sorted(
            [f"mount{j}.npz" for j in range(4)] + [f"calibration_mount{j}.json" for j in range(4)])
        hidden = truth["scenarios"][name]
        for j in range(4):
            rec = MatrixRecording.load(out / name / f"mount{j}.npz")
            h, n = rec.header, SMALL.blocks[j]
            assert set(h) == TOLD
            assert rec.matrices.dtype == np.complex64 and rec.matrices.shape == (n, 12, 12)
            assert h["format"] == FORMAT and h["f0_mhz"] == 2.0 and h["c_m_s"] == 1540.0
            np.testing.assert_allclose(h["block_s"], 0.02 * np.arange(n), rtol=0, atol=1e-9)
            assert set(h["block_state"]) <= {0, 1}
            assert h["dead_tx"] == [] and h["dead_rx"] == hidden["extra"]["dead_rx"]
            pos = np.array(h["rx_positions_um"])
            assert np.array_equal(pos, np.array(h["tx_positions_um"]))
            assert np.all(pos[:, 1:] == 0) and np.all(np.diff(pos[:, 0]) > 0) and np.abs(pos[:, 0]).max() <= half
            assert np.all(np.array(h["rx_normals"]) == [0.0, 0.0, 1.0])
            assert np.all(np.array(h["tx_normals"]) == [0.0, 0.0, 1.0])
            # the header holds the nominal positions; the true ones differ by the hidden jitter
            assert not np.allclose(pos[:, 0], hidden["extra"]["element_x_um_true"], rtol=0, atol=1e-3)
            # nothing in a header depends on its scenario but what the estimator is told of it
            same = {k: v for k, v in h.items() if k not in ("block_s", "block_state", "dead_rx")}
            shared = same if shared is None else shared
            assert same == shared
            text = json.dumps(h).lower()
            assert name not in text
            for word in ("patch", "empty", "artefact", "surprise", "seed", "truth", "pose", "snr", "sigma"):
                assert word not in text


def test_the_files_hold_the_simulated_mounts_and_the_printed_digests(small_sets):
    out, truth_path, stdout = small_sets["a"]
    scenes = rs.plan_set(SEED_A, "open", SMALL)
    for scene in scenes[:2]:
        for j in (0, 3):
            rec = MatrixRecording.load(out / scene.name / f"mount{j}.npz")
            assert np.array_equal(rec.matrices, rs.mount_matrices(scene, j))
            assert rec.header["block_state"] == rs.mount_draw(scene, j).state.tolist()
    printed = {}
    for line in stdout.splitlines():
        digest, path = line.split(maxsplit=1)
        printed[Path(path).resolve()] = digest
    files = [p for p in out.rglob("*") if p.is_file()] + [truth_path]
    assert printed == {p.resolve(): _sha(p) for p in files}


def test_the_truth_holds_the_brief_schema_and_every_hidden_draw_in_its_range(small_sets):
    _, truth_path, _ = small_sets["a"]
    truth = json.loads(truth_path.read_text())
    assert truth["set"] == "open" and truth["seed_hex"] == SEED_A
    assert sorted(truth["scenarios"]) == [f"s{i:02d}" for i in range(6)]
    for s in truth["scenarios"].values():
        assert SCHEMA <= set(s)
        assert (len(s["patches"]) > 0) == (s["kind"] == "patches")
        assert (s["artefact"] is None) == (s["kind"] != "artefact")
        for p in s["patches"]:
            assert set(p) == {"x_um", "extent_um", "height_nm", "profile", "level", "snr_db"}
            assert p["extent_um"] == WIDTHS[p["level"]]
            assert 0.7 <= p["height_nm"] / (12.0 * 0.5 ** p["level"]) <= 1.4
            assert abs(p["x_um"]) <= 24_000 and p["profile"] in ("gaussian", "flat-top")
            assert np.isfinite(p["snr_db"])
        xs = sorted(p["x_um"] for p in s["patches"])
        assert all(b - a >= 6_500 for a, b in zip(xs, xs[1:]))
        assert s["noise_sigma_block"] > 0
        assert len(s["pose_um"]) == 4 and s["pose_um"][0] == 0.0 and all(abs(p) <= 300 for p in s["pose_um"])
        assert 2e-3 <= s["calibration_eps"] <= 2e-2
        assert abs(s["sound_speed_m_s"] / 1540.0 - 1) <= 3e-3
        jx, jz = s["element_jitter_um"]
        assert 0 <= jx <= 20 and 0 <= jz <= 100
        assert 0 <= s["response"]["latency_s"] <= 0.04 and 0.03 <= s["response"]["lag_s"] <= 0.08
        ac, ar = s["bulk_um"]
        assert 2 <= ac <= 10 and 5 <= ar <= 20
        assert 0.2 <= s["clutter_hold_s"] <= 2.0
        assert s["surprise"] is None or (isinstance(s["surprise"], str) and s["surprise"])
        assert s["artefact"] is None or (isinstance(s["artefact"], str) and s["artefact"])
        assert 45 <= s["extra"]["snr_ref_db"] <= 60
        assert len(s["extra"]["dead_rx"]) <= 2
    assert sum(s["surprise"] is not None for s in truth["scenarios"].values()) == 2


# ---- the physics -------------------------------------------------------------------------------------

def test_one_still_scatterer_gives_exactly_the_brief_formula(tmp_path):
    scene = rs.plan_set(SEED_A, "open", rs.Sizes(n_elements=16, blocks=(6, 5, 5, 5)))[0]
    x, chi = np.array([1234.5]), np.array([0.8 - 0.6j])
    one = dataclasses.replace(scene, scat_x_um=x, chi=chi, patches=(), pulse=None, surprise=None, artefact=None,
                              bulk_um=(0.0, 0.0), clutter_rms_nm=0.0, noise_sigma=0.0)
    for j in (0, 2):
        draw = rs.mount_draw(one, j)
        want = _brief_matrix(one.element_x_um, one.element_z_um, x + one.poses_um[j], np.array([DEPTH]), chi,
                             one.c_m_s, draw.g_tx, draw.g_rx)
        got = rs.mount_matrices(one, j, noise=False, complex64=False)
        assert got.shape == (one.sizes.blocks[j], 16, 16)
        for y in got:
            np.testing.assert_allclose(y, want, rtol=0, atol=1e-12 * np.abs(want).max())
    # and through the file: the same matrix, rounded to complex64
    gen.write_scenario(one, tmp_path)
    rec = MatrixRecording.load(tmp_path / one.name / "mount0.npz")
    draw = rs.mount_draw(one, 0)
    want = _brief_matrix(one.element_x_um, one.element_z_um, x, np.array([DEPTH]), chi, one.c_m_s, draw.g_tx, draw.g_rx)
    np.testing.assert_allclose(rec.matrices, np.broadcast_to(want, rec.matrices.shape), rtol=0,
                               atol=3e-7 * np.abs(want).max())


def test_a_patch_change_is_linear_in_its_height():
    scene = next(s for s in rs.plan_set(SEED_A, "open", rs.Sizes(n_elements=32, blocks=(300, 10, 10, 10)))
                 if s.kind == "patches")
    draw = rs.mount_draw(scene, 0)
    b = int(np.argmax(draw.response))
    assert draw.response[b] > 0.5

    def block(factor):
        patches = tuple(dataclasses.replace(p, height_nm=factor * p.height_nm) for p in scene.patches)
        return rs.block_matrix(dataclasses.replace(scene, patches=patches), draw, b)

    y0, y1, y2 = block(0.0), block(1.0), block(2.0)
    d1, d2 = y1 - y0, y2 - y0
    assert np.linalg.norm(d1) > 1e-9 * np.linalg.norm(y0)
    assert np.linalg.norm(d2 - 2 * d1) <= 1e-3 * np.linalg.norm(2 * d1)
    # the block the generator writes is that block
    assert np.array_equal(block(1.0), rs.mount_matrices(scene, 0, noise=False, complex64=False)[b])


def _check_epochs(scene, draw, n):
    t = 0.02 * np.arange(n)
    state = draw.state
    assert state.shape == (n,) and state[0] == 0
    on = np.zeros(n, dtype=bool)
    for t_on in draw.onsets_s:
        on |= (t >= t_on - 1e-9) & (t < t_on + 0.5 - 1e-9)
    assert np.array_equal(state.astype(bool), on)
    assert 0.5 <= draw.onsets_s[0] <= 1.0                                 # the recording opens at rest
    gaps = np.diff(draw.onsets_s)
    assert np.all((gaps >= 1.0) & (gaps <= 1.5))                           # 0.5 s on, 0.5 + U(0, 0.5) s off
    runs = np.split(state, np.flatnonzero(np.diff(state)) + 1)
    for r in runs[:-1]:                                                    # the last may be cut short
        assert len(r) == 25 if r[0] == 1 else 25 <= len(r) <= 50
    # the response: the command delayed by the latency, through a first-order lag
    t0 = draw.onsets_s[0] + scene.latency_s
    assert np.all(draw.response[t < t0] == 0)
    first = (t >= t0) & (t < t0 + 0.5)
    np.testing.assert_allclose(draw.response[first], 1 - np.exp(-(t[first] - t0) / scene.lag_s), rtol=0, atol=1e-12)
    assert np.all((draw.response >= 0) & (draw.response < 1))


def test_block_state_follows_the_epochs_of_the_brief():
    for scene in rs.plan_set(SEED_B, "sealed", rs.Sizes())[:3]:
        for j in range(4):
            _check_epochs(scene, rs.mount_draw(scene, j), scene.sizes.blocks[j])


def test_the_noise_gives_the_snr_the_truth_states():
    """The brief's SNR: a patch's own on-minus-off matrix norm in mount 0 (noise-free, at rest, at its
    full height) over the noise per entry of the on-minus-off difference times sqrt(M * M). The noise
    is measured from the recording minus its noise-free twin, so the truth is checked against the
    noise actually drawn."""
    sizes = rs.Sizes(n_elements=64, blocks=(400, 20, 20, 20))
    scene = next(s for s in rs.plan_set(SEED_A, "open", sizes) if s.kind == "patches")
    entry = rs.truth_entry(scene)
    draw = rs.mount_draw(scene, 0)
    noise = rs.mount_matrices(scene, 0).astype(np.complex128) - rs.mount_matrices(scene, 0, noise=False,
                                                                                  complex64=False)
    assert abs(np.sqrt(np.mean(np.abs(noise) ** 2)) / entry["noise_sigma_block"] - 1) < 0.02
    on = draw.state == 1
    assert 0 < on.sum() < on.size
    per_entry = np.sqrt(np.mean(np.abs(noise[on].mean(axis=0) - noise[~on].mean(axis=0)) ** 2))
    m = sizes.n_elements
    x = scene.scat_x_um
    z = np.full_like(x, DEPTH)
    ex, ez = scene.element_x_um, scene.element_z_um
    rest = _brief_matrix(ex, ez, x, z, scene.chi, scene.c_m_s, draw.g_tx, draw.g_rx)
    assert len(entry["patches"]) == len(scene.patches) >= 1
    for patch, stated in zip(scene.patches, entry["patches"]):
        lift = patch.height_nm * 1e-3 * _bump(x, patch.x_um, patch.fwhm_um, patch.profile)
        moved = _brief_matrix(ex, ez, x, z + lift, scene.chi, scene.c_m_s, draw.g_tx, draw.g_rx)
        snr = db_from_amplitude_ratio(np.linalg.norm(moved - rest) / (per_entry * m))
        assert abs(snr - stated["snr_db"]) < 0.5
    # the noise level: a 12 nm Gaussian patch one width (1084 um) across at x = 0, its norm in the
    # ensemble over reflectivity (E|chi|^2 = 1), has the aggregate SNR drawn in [45, 60] dB
    near = np.abs(x) < 5 * 1084.0
    lift = 12e-3 * _bump(x[near], 0.0, 1084.0, "gaussian")
    a0 = _response(ex, ez, x[near], z[near], scene.c_m_s)
    a1 = _response(ex, ez, x[near], z[near] + lift, scene.c_m_s)
    w = np.abs(draw.g_tx)[:, None] ** 2 * np.abs(draw.g_rx)[None, :] ** 2
    e2 = sum(np.sum(w * np.abs(np.outer(a1[:, s], a1[:, s]) - np.outer(a0[:, s], a0[:, s])) ** 2)
             for s in range(a0.shape[1]))
    ref = db_from_amplitude_ratio(np.sqrt(e2) / (per_entry * m))
    assert abs(ref - entry["extra"]["snr_ref_db"]) < 0.5
    assert 45 - 0.5 <= ref <= 60 + 0.5


def test_the_calibration_differs_from_the_true_gains_by_the_stated_eps(tmp_path):
    sizes = rs.Sizes(n_elements=64, blocks=(4, 4, 4, 4))
    for scene in rs.plan_set(SEED_B, "open", sizes)[:2]:
        gen.write_scenario(scene, tmp_path)
        eps = rs.truth_entry(scene)["calibration_eps"]
        assert 2e-3 <= eps <= 2e-2
        live = np.setdiff1d(np.arange(64), scene.dead_rx)
        for j in range(4):
            cal = json.loads((tmp_path / scene.name / f"calibration_mount{j}.json").read_text())
            assert set(cal) == {"gain_tx", "gain_rx"}
            tx = np.array(cal["gain_tx"]) @ np.array([1.0, 1j])
            rx = np.array(cal["gain_rx"]) @ np.array([1.0, 1j])
            draw = rs.mount_draw(scene, j)
            rel = np.concatenate([tx / draw.g_tx - 1, rx[live] / draw.g_rx[live] - 1])
            assert abs(np.sqrt(np.mean(np.abs(rel) ** 2)) / eps - 1) < 0.2
            assert np.all(rx[list(scene.dead_rx)] == 0) and np.all(draw.g_rx[list(scene.dead_rx)] == 0)
            # the screen is log-normal in amplitude (sigma 0.3) and new in every mount
            assert 0.15 < np.std(np.log(np.abs(draw.g_tx))) < 0.45
            if j:
                assert not np.allclose(draw.g_tx, rs.mount_draw(scene, 0).g_tx)


def test_a_remount_is_the_same_scene_shifted_by_the_stated_pose():
    sizes = rs.Sizes(n_elements=12, blocks=(120, 120, 120, 120))
    scene = next(s for s in rs.plan_set(SEED_A, "open", sizes) if s.kind == "patches")
    poses = rs.truth_entry(scene)["pose_um"]
    assert poses[0] == 0.0 and all(1.0 < abs(p) <= 300.0 for p in poses[1:])
    still = dataclasses.replace(scene, bulk_um=(0.0, 0.0), clutter_rms_nm=0.0, pulse=None, surprise=None,
                                artefact=None)
    x = still.scat_x_um
    z = np.full_like(x, DEPTH)
    ex, ez = still.element_x_um, still.element_z_um
    for j in range(4):
        draw = rs.mount_draw(still, j)
        ys = rs.mount_matrices(still, j, noise=False, complex64=False)
        b = int(np.argmax(draw.response))
        assert draw.response[0] == 0 and draw.response[b] > 0.3
        args = (still.chi, still.c_m_s, draw.g_tx, draw.g_rx)
        rest = _brief_matrix(ex, ez, x + poses[j], z, *args)
        moved = _brief_matrix(ex, ez, x + poses[j], z + _lift(still, x, draw.response[b]), *args)
        np.testing.assert_allclose(ys[0], rest, rtol=0, atol=1e-12 * np.abs(rest).max())
        np.testing.assert_allclose(ys[b], moved, rtol=0, atol=1e-12 * np.abs(moved).max())
        # the patches moved with the scatterers: the change agrees as well
        assert np.linalg.norm((ys[b] - ys[0]) - (moved - rest)) < 1e-6 * np.linalg.norm(moved - rest)
        if j:                                                  # and the pose is not nothing
            unmoved = _brief_matrix(ex, ez, x, z, *args)
            assert np.linalg.norm(ys[0] - unmoved) > 0.1 * np.linalg.norm(rest)


# ---- the sets ---------------------------------------------------------------------------------------

def test_the_sets_hold_their_kinds_in_a_shuffled_order():
    sizes = rs.Sizes(n_elements=8, blocks=(60, 20, 20, 20))
    orders = set()
    for seed in (SEED_A, SEED_B, "ab" * 32, "17" * 32):
        sealed, open_ = rs.plan_set(seed, "sealed", sizes), rs.plan_set(seed, "open", sizes)
        for scenes, counts, surprises in ((sealed, (8, 3, 1), 3), (open_, (3, 2, 1), 2)):
            kinds = [s.kind for s in scenes]
            assert [s.name for s in scenes] == [f"s{i:02d}" for i in range(len(scenes))]
            assert (kinds.count("patches"), kinds.count("empty"), kinds.count("artefact")) == counts
            assert sum(s.surprise is not None for s in scenes) == surprises
            for s in scenes:
                assert (len(s.patches) > 0) == (s.kind == "patches") and len(s.patches) <= 4
                assert (s.artefact is not None) == (s.kind == "artefact")
                xs = sorted(p.x_um for p in s.patches)
                assert all(b - a >= 6_500 for a, b in zip(xs, xs[1:])) and all(abs(v) <= 24_000 for v in xs)
        orders.add(tuple(s.kind for s in sealed))
    assert len(orders) > 1
    assert ("patches",) * 8 + ("empty",) * 3 + ("artefact",) not in orders


def _scenes_with(attribute: str, kinds: tuple, sizes: rs.Sizes) -> dict:
    """The first planned scene of each kind of surprise or artefact, over a run of seeds."""
    found = {}
    for i in range(60):
        seed = hashlib.sha256(f"{attribute} {i}".encode()).hexdigest()
        for s in rs.plan_set(seed, "open", sizes):
            extra = getattr(s, attribute)
            if extra is not None:
                found.setdefault(extra["kind"], s)
        if len(found) == len(kinds):
            break
    assert set(found) == set(kinds)
    return found


def test_each_artefact_is_locked_to_the_stimulus_and_recorded():
    sizes = rs.Sizes(n_elements=8, blocks=(150, 10, 10, 10))
    for kind, s in _scenes_with("artefact", rs.ARTEFACT_KINDS, sizes).items():
        assert s.patches == ()
        draw = rs.mount_draw(s, 0)
        change = np.linalg.norm(rs.mount_matrices(s, 0, noise=False, complex64=False, draw=draw)
                                - rs.mount_matrices(dataclasses.replace(s, artefact=None), 0, noise=False,
                                                    complex64=False), axis=(1, 2))
        locked = draw.response > 0 if kind == "bulk_follow" else draw.state == 1
        assert locked.any() and (~locked).any()
        assert np.all(change[~locked] == 0) and np.all(change[locked] > 0)
        assert rs.truth_entry(s)["artefact"]


def test_each_surprise_is_recorded_and_is_in_the_recording():
    sizes = rs.Sizes(n_elements=8, blocks=(150, 10, 10, 10))
    for kind, s in _scenes_with("surprise", rs.SURPRISE_KINDS, sizes).items():
        assert rs.truth_entry(s)["surprise"]
        if kind == "bright":
            idx = np.searchsorted(s.scat_x_um, s.surprise["x_um"])
            assert np.allclose(s.scat_x_um[idx], s.surprise["x_um"])
            assert np.all(np.abs(s.chi[idx]) >= 10.0)
        else:
            plain = dataclasses.replace(s, surprise=None)
            a = rs.mount_matrices(s, 0, noise=False, complex64=False)
            b = rs.mount_matrices(plain, 0, noise=False, complex64=False)
            assert np.linalg.norm(a[1:] - b[1:]) > 0


# ---- refusals and the seal ---------------------------------------------------------------------------

def test_the_generator_refuses_a_bad_seed_a_truth_beside_the_recordings_and_a_used_folder(tmp_path):
    with pytest.raises(ValueError):
        rs.plan_set("abc", "open", SMALL)
    with pytest.raises(ValueError):
        rs.plan_set(SEED_A, "closed", SMALL)
    with pytest.raises(ValueError):
        gen.generate(SEED_A, tmp_path / "out", tmp_path / "out" / "truth.json", "open", SMALL)
    used = tmp_path / "used"
    used.mkdir()
    (used / "x").write_text("x")
    with pytest.raises(ValueError):
        gen.generate(SEED_A, used, tmp_path / "t.json", "open", SMALL)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError):
        gen.generate(SEED_A, tmp_path / "o2", repo / "truth.json", "sealed", SMALL)
    assert not (tmp_path / "o2").exists() and not (tmp_path / "out").exists()
    # a sealed set from the command line is the brief's size
    res = _cli("--seed-hex", SEED_A, "--out", tmp_path / "o3", "--truth", tmp_path / "t3.json", "--set", "sealed",
               "--elements", 12, "--blocks", 30, 10)
    assert res.returncode != 0 and not (tmp_path / "o3").exists()


def test_seal_creates_the_nonce_prints_only_its_hash_and_derives_the_seed(tmp_path):
    nonce = tmp_path / "keep" / "nonce.bin"
    first = _seal("--nonce", nonce)
    assert first.returncode == 0, first.stderr
    data = nonce.read_bytes()
    assert len(data) == 32
    digest = hashlib.sha256(data).hexdigest()
    assert first.stdout.strip() == digest
    again = _seal("--nonce", nonce)
    assert again.stdout.strip() == digest and nonce.read_bytes() == data         # made once, never again
    commit = "0123456789abcdef0123456789abcdef01234567"
    seed = _seal("--nonce", nonce, "--commit", commit)
    assert seed.returncode == 0, seed.stderr
    assert seed.stdout.strip() == hashlib.sha256(data + commit.encode("ascii")).hexdigest()
    for res in (first, again, seed):
        assert data.hex() not in res.stdout + res.stderr
    assert sorted(p.name for p in nonce.parent.iterdir()) == ["nonce.bin"]


def test_seal_refuses_a_nonce_inside_a_repository_and_a_seed_without_a_nonce(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    inside = repo / "sub" / "nonce.bin"
    assert _seal("--nonce", inside).returncode != 0 and not inside.exists()
    here = REPO / "nonce_test_must_not_exist.bin"
    assert _seal("--nonce", here).returncode != 0 and not here.exists()
    missing = tmp_path / "missing.bin"
    assert _seal("--nonce", missing, "--commit", "0" * 40).returncode != 0 and not missing.exists()
    _seal("--nonce", tmp_path / "n.bin")
    assert _seal("--nonce", tmp_path / "n.bin", "--commit", "not-a-hash").returncode != 0
