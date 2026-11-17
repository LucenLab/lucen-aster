"""The scenes of a P08 rehearsal set: everything hidden, drawn from the seed, and the blocks it gives.

A set (sealed: 8 scenarios with patches, 3 empty, 1 artefact; open: 3 / 2 / 1) is planned from one
256-bit seed. Every random draw comes from its own stream, ``SeedSequence(seed, spawn_key=...)``
keyed by set, scenario, mount and component, so that switching the noise off for a test, or asking
for one mount, changes nothing else; and the draws a scenario makes do not depend on the number of
elements or blocks except where they are per element or per block.

What a scenario holds (``Scene``) is drawn once; what a mount draws afresh (``MountDraw``: the screen,
the calibration's error, the stimulus, the rhythms, the clutter, the noise) is drawn on demand from
the mount's streams and is the same every time it is asked for. ``mount_matrices`` puts every
scatterer where it is in every block (pose, slide, bulk motion and the small fields) and takes the
brief's sum there; ``truth_entry`` is the scenario's line of the truth file.

Choices the brief leaves open, made here and recorded in the truth's ``notes``: the scatterers are a
Poisson process (mean 4,800); patch levels are uniform over 0-3 and profiles Gaussian or flat-top at
even odds; half the scenarios hold a 200 um region pulsing with the heartbeat; the clutter is a
constant plus the first ten harmonics of the 60 mm, each coefficient of equal variance; a dead
receive element records noise only (gain 0, calibration 0); the noise sigma is the same in every
mount; eps is log-uniform; the surprise (a quarter of the scenarios, rounded up) is one of a slow
lateral slide of the medium, a few bright reflectors, or a local slow motion not locked to the
stimulus; the artefact is one of a receive channel's gain, every receive gain, or the whole medium
following the response.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry.array import random_sparse
from ..units import amplitude_ratio_from_db, db_from_amplitude_ratio
from . import physics as ph

COMPOSITION = {"sealed": {"patches": 8, "empty": 3, "artefact": 1},
               "open": {"patches": 3, "empty": 2, "artefact": 1}}
SET_IDS = {"sealed": 0, "open": 1}
N_MOUNTS = 4
WIDTHS_UM = (1084.0, 542.0, 271.0, 136.0)       # FWHM of levels 0..3
PROFILES = ("gaussian", "flat-top")
SURPRISE_KINDS = ("drift", "bright", "vasomotion")
ARTEFACT_KINDS = ("rx_gain", "global_gain", "bulk_follow")
SCREEN_SIGMA = 0.3                               # log-normal amplitude of a gain
CLUTTER_RMS_NM = 8.0
CHUNK = 250                                      # blocks of noise drawn at once
# per-mount streams
GAINS, CALIBRATION, STIMULUS, RHYTHM, CLUTTER, NOISE, SURPRISE = range(7)


@dataclass(frozen=True)
class Sizes:
    """Elements and blocks per mount. The brief's are the default; fewer are for tests only."""
    n_elements: int = 64
    blocks: tuple = (6000, 1500, 1500, 1500)


@dataclass(frozen=True)
class Patch:
    x_um: float           # centre in mount 0's frame
    fwhm_um: float        # L, the extent
    height_nm: float      # h
    profile: str
    level: int


REFERENCE = Patch(0.0, WIDTHS_UM[0], 12.0, "gaussian", 0)   # the patch the noise level is set from


@dataclass(frozen=True, eq=False)
class Scene:
    name: str
    kind: str
    sizes: Sizes
    entropy: int
    key: tuple
    nominal_x_um: np.ndarray       # (M,) in the header
    element_x_um: np.ndarray       # (M,) true
    element_z_um: np.ndarray       # (M,) true
    jitter_rms_um: tuple           # realised rms of the jitter (x, z)
    c_m_s: float                   # true sound speed
    dead_rx: tuple
    scat_x_um: np.ndarray          # (S,) sorted, mount 0's frame, bright reflectors included
    chi: np.ndarray                # (S,)
    patches: tuple
    pulse: dict | None
    latency_s: float
    lag_s: float
    bulk_um: tuple                 # (A_c, A_r)
    rhythm: dict
    clutter_rms_nm: float
    clutter_hold_s: float
    poses_um: tuple                # (4,), the first 0
    calibration_eps: float
    snr_ref_db: float
    noise_sigma: float             # per entry and block, E|n|^2 = sigma^2
    surprise: dict | None = None
    artefact: dict | None = None
    notes: dict = field(default_factory=dict)

    @property
    def k_per_um(self) -> float:
        return ph.k_per_um(self.c_m_s)


@dataclass(frozen=True, eq=False)
class MountDraw:
    """What one mount draws afresh; arrays per block where they vary per block."""
    index: int
    times_s: np.ndarray
    g_tx: np.ndarray
    g_rx: np.ndarray               # dead receive elements: 0
    cal_tx: np.ndarray
    cal_rx: np.ndarray
    onsets_s: np.ndarray
    state: np.ndarray              # block_state
    response: np.ndarray           # the tissue's response, 0..1
    cardiac: np.ndarray            # c(t), unit rms
    breathing: np.ndarray          # r(t), unit rms
    bulk_um: np.ndarray            # U_b, an artefact's following included
    hold: np.ndarray               # clutter hold of each block
    clutter_nm: np.ndarray         # (holds, 21) clutter coefficients
    drift_um: np.ndarray           # lateral slide of the medium (a surprise), else zeros
    vaso_nm: np.ndarray            # course of a local slow motion (a surprise), else zeros
    rx_gain: np.ndarray            # (blocks, M) an artefact's factor on the receive gains, else ones


# ---- seeds and streams --------------------------------------------------------------------------

def parse_seed(seed_hex: str) -> int:
    s = str(seed_hex).strip().lower()
    if len(s) != 64 or any(ch not in "0123456789abcdef" for ch in s):
        raise ValueError("the seed is 64 hexadecimal digits")
    return int(s, 16)


def _rng(entropy: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=tuple(int(k) for k in key)))


def _mount_rng(scene: Scene, j: int, component: int) -> np.random.Generator:
    return _rng(scene.entropy, *scene.key, j, component)


def _cn(rng: np.random.Generator, n) -> np.ndarray:
    """Unit circular complex Gaussian, E|z|^2 = 1."""
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)


# ---- planning ---------------------------------------------------------------------------------------

def plan_set(seed_hex: str, set_name: str, sizes: Sizes = Sizes()) -> list:
    """The scenes of a set, named s00, s01, ... in a shuffled order of kinds."""
    if set_name not in COMPOSITION:
        raise ValueError(f"set {set_name!r} is neither 'sealed' nor 'open'")
    entropy, sid = parse_seed(seed_hex), SET_IDS[set_name]
    rng = _rng(entropy, sid, 0)
    kinds = [k for k, n in COMPOSITION[set_name].items() for _ in range(n)]
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    surprised = set(rng.choice(len(kinds), math.ceil(len(kinds) / 4), replace=False).tolist())
    nominal = random_sparse(sizes.n_elements, ph.aperture_extent(), rng).positions.to("um").magnitude[:, 0]
    return [_plan_scenario(entropy, (sid, 1, i), f"s{i:02d}", kind, i in surprised, nominal, sizes)
            for i, kind in enumerate(kinds)]


def _plan_patches(rng) -> tuple:
    n = int(rng.integers(1, 5))
    while True:
        x = np.sort(rng.uniform(-24_000.0, 24_000.0, n))
        if n == 1 or np.min(np.diff(x)) >= 6_500.0:
            break
    out = []
    for xp in x:
        level = int(rng.integers(0, 4))
        height = 12.0 * 0.5 ** level * rng.uniform(0.7, 1.4)
        out.append(Patch(float(xp), WIDTHS_UM[level], float(height), PROFILES[int(rng.integers(0, 2))], level))
    return tuple(out)


def _plan_surprise(rng) -> dict:
    kind = SURPRISE_KINDS[int(rng.integers(0, len(SURPRISE_KINDS)))]
    if kind == "drift":
        v = rng.uniform(0.1, 0.4, N_MOUNTS) * rng.choice([-1.0, 1.0], N_MOUNTS)
        return {"kind": kind, "velocity_um_s": [float(a) for a in v]}
    if kind == "bright":
        n = int(rng.integers(3, 7))
        return {"kind": kind, "x_um": [float(a) for a in np.sort(rng.uniform(-28_000.0, 28_000.0, n))],
                "gain_db": [float(a) for a in rng.uniform(20.0, 30.0, n)],
                "phase_rad": [float(a) for a in rng.uniform(0.0, 2 * np.pi, n)]}
    return {"kind": kind, "x_um": float(rng.uniform(-24_000.0, 24_000.0)), "fwhm_um": float(rng.uniform(500, 1500)),
            "rms_nm": float(rng.uniform(2.0, 6.0)), "corr_s": 1.5}


def _plan_scenario(entropy, key, name, kind, surprised, nominal, sizes) -> Scene:
    rng = _rng(entropy, *key)
    # the medium, the time courses, the mounts: nothing here depends on the sizes
    n_s = int(rng.poisson(ph.SCATTERERS_PER_UM * (ph.MEDIUM_UM[1] - ph.MEDIUM_UM[0])))
    x = rng.uniform(*ph.MEDIUM_UM, n_s)
    chi = _cn(rng, n_s)
    patches = _plan_patches(rng) if kind == "patches" else ()
    pulse = None
    if rng.random() < 0.5:
        pulse = {"x_um": float(rng.uniform(-27_000.0, 27_000.0)), "fwhm_um": 200.0,
                 "amplitude_um": float(rng.uniform(0.1, 1.0))}
    latency, lag = float(rng.uniform(0.0, 0.04)), float(rng.uniform(0.03, 0.08))
    bulk = (float(rng.uniform(2.0, 10.0)), float(rng.uniform(5.0, 20.0)))
    rho = rng.uniform(0.35, 0.7)
    amp = np.array([1.0] + [rho ** n * rng.uniform(0.7, 1.3) for n in range(1, 4)])
    breath = np.array([1.0, rng.uniform(0.1, 0.3)])
    rhythm = {"cardiac": {"rate_hz": float(rng.uniform(1.0, 1.2)), "wander": float(rng.uniform(0.02, 0.05)),
                          "amplitudes": (amp / np.sqrt(np.sum(amp ** 2) / 2)).tolist(),
                          "phases": rng.uniform(0, 2 * np.pi, 4).tolist()},
              "breathing": {"rate_hz": float(rng.uniform(0.2, 0.3)), "wander": float(rng.uniform(0.02, 0.05)),
                            "amplitudes": (breath / np.sqrt(np.sum(breath ** 2) / 2)).tolist(),
                            "phases": [0.0, float(rng.uniform(0, 2 * np.pi))]}}
    hold = float(rng.uniform(0.2, 2.0))
    poses = (0.0,) + tuple(float(p) for p in rng.uniform(-300.0, 300.0, N_MOUNTS - 1))
    eps = float(np.exp(rng.uniform(np.log(2e-3), np.log(2e-2))))
    snr_ref = float(rng.uniform(45.0, 60.0))
    c_true = 1540.0 * (1.0 + float(rng.uniform(-3e-3, 3e-3)))
    surprise = _plan_surprise(rng) if surprised else None
    artefact = None
    if kind == "artefact":
        a_kind = ARTEFACT_KINDS[int(rng.integers(0, len(ARTEFACT_KINDS)))]
        artefact = ({"kind": a_kind, "displacement_um": 0.020} if a_kind == "bulk_follow"
                    else {"kind": a_kind, "change": 1e-4})
    if surprise is not None and surprise["kind"] == "bright":
        x = np.concatenate([x, surprise["x_um"]])
        chi = np.concatenate([chi, amplitude_ratio_from_db(surprise["gain_db"]) * np.exp(1j * np.array(surprise["phase_rad"]))])
    order = np.argsort(x, kind="stable")
    x, chi = x[order], chi[order]
    # per element: the hardware
    m = sizes.n_elements
    rms = (float(rng.uniform(0.0, 20.0)), float(rng.uniform(0.0, 100.0)))
    jx, jz = rng.standard_normal(m), rng.standard_normal(m)
    jx *= rms[0] / np.sqrt(np.mean(jx ** 2))
    jz *= rms[1] / np.sqrt(np.mean(jz ** 2))
    dead = tuple(sorted(int(q) for q in rng.choice(m, int(rng.integers(0, 3)), replace=False)))
    if artefact is not None and artefact["kind"] == "rx_gain":
        artefact["channel"] = int(rng.choice([q for q in range(m) if q not in dead]))
    scene = Scene(name=name, kind=kind, sizes=sizes, entropy=entropy, key=tuple(key),
                  nominal_x_um=np.asarray(nominal, dtype=float), element_x_um=nominal + jx, element_z_um=jz,
                  jitter_rms_um=rms, c_m_s=c_true, dead_rx=dead, scat_x_um=x, chi=chi, patches=patches,
                  pulse=pulse, latency_s=latency, lag_s=lag, bulk_um=bulk, rhythm=rhythm,
                  clutter_rms_nm=CLUTTER_RMS_NM, clutter_hold_s=hold, poses_um=poses, calibration_eps=eps,
                  snr_ref_db=snr_ref, noise_sigma=float("nan"), surprise=surprise, artefact=artefact)
    d0 = mount_draw(scene, 0)
    diff = math.sqrt(ensemble_change2(scene, d0, REFERENCE)) / (m * float(amplitude_ratio_from_db(snr_ref)))
    return replace(scene, noise_sigma=diff / lockin_factor(d0.state))


def lockin_factor(state) -> float:
    """sqrt(1/n_on + 1/n_off): the on-minus-off matrix's noise per entry over a block's. With no
    on or no off block (only at development sizes) a balanced split of the blocks stands in."""
    state = np.asarray(state)
    n_on, n = int(state.sum()), state.size
    if n_on == 0 or n_on == n:
        return math.sqrt(4.0 / n)
    return math.sqrt(1.0 / n_on + 1.0 / (n - n_on))


# ---- one mount -------------------------------------------------------------------------------------

def mount_draw(scene: Scene, j: int) -> MountDraw:
    m, n = scene.sizes.n_elements, scene.sizes.blocks[j]
    t = ph.block_times(n)
    rng = _mount_rng(scene, j, GAINS)
    g_tx = np.exp(SCREEN_SIGMA * rng.standard_normal(m) + 2j * np.pi * rng.random(m))
    g_rx = np.exp(SCREEN_SIGMA * rng.standard_normal(m) + 2j * np.pi * rng.random(m))
    g_rx[list(scene.dead_rx)] = 0.0
    rng = _mount_rng(scene, j, CALIBRATION)
    cal_tx = g_tx * (1 + scene.calibration_eps * _cn(rng, m))
    cal_rx = g_rx * (1 + scene.calibration_eps * _cn(rng, m))
    rng = _mount_rng(scene, j, STIMULUS)
    onsets = ph.stimulus_onsets(rng, float(t[-1]) + ph.block_s())
    state = ph.block_state(onsets, n)
    resp = ph.response(onsets, t, scene.latency_s, scene.lag_s)
    rng = _mount_rng(scene, j, RHYTHM)
    card = ph.rhythm(rng, t, **scene.rhythm["cardiac"])
    breath = ph.rhythm(rng, t, **scene.rhythm["breathing"])
    bulk = scene.bulk_um[0] * card + scene.bulk_um[1] * breath
    rx_gain = np.ones((n, m))
    if scene.artefact is not None:
        a = scene.artefact
        if a["kind"] == "bulk_follow":
            bulk = bulk + a["displacement_um"] * resp
        elif a["kind"] == "rx_gain":
            rx_gain[:, a["channel"]] += a["change"] * state
        else:
            rx_gain += a["change"] * state[:, None]
    rng = _mount_rng(scene, j, CLUTTER)
    hold = np.floor((t + rng.uniform(0.0, scene.clutter_hold_s)) / scene.clutter_hold_s).astype(int)
    n_basis = ph.clutter_basis(np.zeros(1)).shape[1]
    coef = rng.standard_normal((int(hold[-1]) + 1, n_basis)) * (scene.clutter_rms_nm / math.sqrt(n_basis))
    drift, vaso = np.zeros(n), np.zeros(n)
    if scene.surprise is not None:
        s = scene.surprise
        if s["kind"] == "drift":
            drift = s["velocity_um_s"][j] * t
        elif s["kind"] == "vasomotion":
            vaso = s["rms_nm"] * ph.smooth_unit(_mount_rng(scene, j, SURPRISE), t, s["corr_s"])
    return MountDraw(j, t, g_tx, g_rx, cal_tx, cal_rx, onsets, state, resp, card, breath, bulk, hold, coef,
                     drift, vaso, rx_gain)


def static_fields(scene: Scene) -> dict:
    """Per scatterer (material coordinate), the shapes the per-block courses multiply, um."""
    x = scene.scat_x_um
    patch = np.zeros_like(x)
    for p in scene.patches:
        patch += p.height_nm * 1e-3 * ph.bump(x, p.x_um, p.fwhm_um, p.profile)
    pulse = np.zeros_like(x)
    if scene.pulse is not None:
        pulse = scene.pulse["amplitude_um"] * ph.bump(x, scene.pulse["x_um"], scene.pulse["fwhm_um"])
    vaso = np.zeros_like(x)
    if scene.surprise is not None and scene.surprise["kind"] == "vasomotion":
        vaso = 1e-3 * ph.bump(x, scene.surprise["x_um"], scene.surprise["fwhm_um"])
    return {"patch": patch, "pulse": pulse, "vaso": vaso, "basis": ph.clutter_basis(x)}


def _block(scene, draw, f, kernel, b, clutter_um) -> np.ndarray:
    u = clutter_um + draw.response[b] * f["patch"] + draw.cardiac[b] * f["pulse"] + draw.vaso_nm[b] * f["vaso"]
    y = kernel((ph.DEPTH_UM + draw.bulk_um[b]) + u, scene.chi)
    return draw.g_tx[:, None] * y * (draw.g_rx * draw.rx_gain[b])[None, :]


def block_matrix(scene: Scene, draw: MountDraw, b: int) -> np.ndarray:
    """(M, M) block ``b`` of the mount ``draw`` belongs to, noise-free, complex128."""
    f = static_fields(scene)
    kernel = ph.Kernel(scene.element_x_um, scene.element_z_um, scene.k_per_um)
    kernel.place(scene.scat_x_um + scene.poses_um[draw.index] + draw.drift_um[b])
    return _block(scene, draw, f, kernel, b, f["basis"] @ (draw.clutter_nm[draw.hold[b]] * 1e-3))


def mount_matrices(scene: Scene, j: int, *, noise: bool = True, complex64: bool = True,
                   draw: MountDraw | None = None) -> np.ndarray:
    """(blocks, M, M) mount ``j``: every block computed where the scatterers are, the noise added
    (from its own stream), complex64 as written or complex128 for tests."""
    draw = mount_draw(scene, j) if draw is None else draw
    f = static_fields(scene)
    n, m = draw.times_s.size, scene.sizes.n_elements
    kernel = ph.Kernel(scene.element_x_um, scene.element_z_um, scene.k_per_um)
    x0 = scene.scat_x_um + scene.poses_um[j]
    sliding = bool(np.any(draw.drift_um))
    if not sliding:
        kernel.place(x0)
    out = np.empty((n, m, m), dtype=np.complex64 if complex64 else np.complex128)
    rng = _mount_rng(scene, j, NOISE) if noise else None
    scale = scene.noise_sigma / math.sqrt(2.0)
    held, clutter_um = -1, None
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        w = rng.standard_normal((stop - start, m, m, 2)) if rng is not None else None
        for b in range(start, stop):
            if draw.hold[b] != held:
                held = draw.hold[b]
                clutter_um = f["basis"] @ (draw.clutter_nm[held] * 1e-3)
            if sliding:
                kernel.place(x0 + draw.drift_um[b])
            y = _block(scene, draw, f, kernel, b, clutter_um)
            if w is not None:
                y = y + scale * (w[b - start, ..., 0] + 1j * w[b - start, ..., 1])
            out[b] = y
    return out


# ---- a patch's own change, and the truth -------------------------------------------------------------

def _support(scene: Scene, patch: Patch):
    lo, hi = np.searchsorted(scene.scat_x_um, [patch.x_um - 5 * patch.fwhm_um, patch.x_um + 5 * patch.fwhm_um])
    x = scene.scat_x_um[lo:hi]
    lift = patch.height_nm * 1e-3 * ph.bump(x, patch.x_um, patch.fwhm_um, patch.profile)
    a0 = ph.element_response(scene.element_x_um, scene.element_z_um, x, np.full_like(x, ph.DEPTH_UM), scene.k_per_um)
    a1 = ph.element_response(scene.element_x_um, scene.element_z_um, x, ph.DEPTH_UM + lift, scene.k_per_um)
    return a0, a1, scene.chi[lo:hi]


def patch_change(scene: Scene, draw: MountDraw, patch: Patch) -> np.ndarray:
    """(M, M) the patch's own change at full height, noise-free and at rest, with this mount's
    gains, in mount 0's frame: Y(h) - Y(0)."""
    a0, a1, chi = _support(scene, patch)
    return draw.g_tx[:, None] * ((a1 * chi) @ a1.T - (a0 * chi) @ a0.T) * draw.g_rx[None, :]


def ensemble_change2(scene: Scene, draw: MountDraw, patch: Patch) -> float:
    """E ||Y(h) - Y(0)||_F^2 over reflectivities of unit variance, at the scene's scatterer positions."""
    a0, a1, _ = _support(scene, patch)
    w = np.abs(draw.g_tx)[:, None] ** 2 * np.abs(draw.g_rx)[None, :] ** 2
    total = 0.0
    for s in range(0, a0.shape[1], 64):
        p, q = a1[:, s:s + 64], a0[:, s:s + 64]
        d = p[:, None, :] * p[None, :, :] - q[:, None, :] * q[None, :, :]
        total += float(np.einsum("mq,mqs->", w, np.abs(d) ** 2))
    return total


def _pairs(z) -> list:
    return [[float(v.real), float(v.imag)] for v in np.asarray(z)]


def describe_surprise(s: dict) -> str:
    if s["kind"] == "drift":
        return ("the medium slides along x at a constant rate during each mount (brain shift), um/s per mount: "
                + ", ".join(f"{v:+.3f}" for v in s["velocity_um_s"]))
    if s["kind"] == "bright":
        return (f"{len(s['x_um'])} bright point reflectors (calcifications) at x = "
                + ", ".join(f"{v:.0f}" for v in s["x_um"]) + " um, "
                + ", ".join(f"{g:.1f}" for g in s["gain_db"]) + " dB above the speckle's rms reflectivity")
    return (f"a region of FWHM {s['fwhm_um']:.0f} um at x = {s['x_um']:.0f} um moving along z by a slow random "
            f"course ({s['rms_nm']:.2f} nm rms, correlation {s['corr_s']} s, vasomotion), not locked to the stimulus")


def describe_artefact(a: dict) -> str:
    if a["kind"] == "rx_gain":
        return f"receive channel {a['channel']}'s gain is multiplied by 1 + {a['change']:g} in on blocks (block_state)"
    if a["kind"] == "global_gain":
        return f"every receive channel's gain is multiplied by 1 + {a['change']:g} in on blocks (block_state)"
    return f"the whole medium follows the tissue's response along z by {1e3 * a['displacement_um']:.0f} nm"


def truth_entry(scene: Scene) -> dict:
    draws = [mount_draw(scene, j) for j in range(N_MOUNTS)]
    d0, m = draws[0], scene.sizes.n_elements
    diff_noise = scene.noise_sigma * lockin_factor(d0.state) * m
    patches, ensemble = [], []
    for p in scene.patches:
        snr = float(db_from_amplitude_ratio(np.linalg.norm(patch_change(scene, d0, p)) / diff_noise))
        ensemble.append(float(db_from_amplitude_ratio(math.sqrt(ensemble_change2(scene, d0, p)) / diff_noise)))
        patches.append({"x_um": p.x_um, "extent_um": p.fwhm_um, "height_nm": p.height_nm, "profile": p.profile,
                        "level": p.level, "snr_db": snr})
    on_off = []
    for d in draws:
        on = d.state == 1
        on_off.append(float(d.response[on].mean() - d.response[~on].mean()) if on.any() and (~on).any() else None)
    return {
        "kind": scene.kind,
        "patches": patches,
        "noise_sigma_block": float(scene.noise_sigma),
        "pose_um": [float(p) for p in scene.poses_um],
        "calibration_eps": float(scene.calibration_eps),
        "sound_speed_m_s": float(scene.c_m_s),
        "element_jitter_um": [float(v) for v in scene.jitter_rms_um],
        "response": {"latency_s": scene.latency_s, "lag_s": scene.lag_s},
        "bulk_um": [float(v) for v in scene.bulk_um],
        "clutter_hold_s": scene.clutter_hold_s,
        "surprise": None if scene.surprise is None else describe_surprise(scene.surprise),
        "artefact": None if scene.artefact is None else describe_artefact(scene.artefact),
        "extra": {
            "snr_ref_db": scene.snr_ref_db,
            "patch_snr_ensemble_db": ensemble,
            "blocks_on_off": [[int(d.state.sum()), int(d.state.size - d.state.sum())] for d in draws],
            "response_on_minus_off": on_off,
            "dead_rx": list(scene.dead_rx),
            "element_x_um_true": scene.element_x_um.tolist(),
            "element_z_um_true": scene.element_z_um.tolist(),
            "n_scatterers": int(scene.scat_x_um.size),
            "clutter_rms_nm": scene.clutter_rms_nm,
            "rhythm": scene.rhythm,
            "pulse": scene.pulse,
            "surprise": scene.surprise,
            "artefact": scene.artefact,
            "stimulus_onsets_s": [d.onsets_s.tolist() for d in draws],
            "gains": [{"tx": _pairs(d.g_tx), "rx": _pairs(d.g_rx)} for d in draws],
        },
    }


NOTES = {
    "coordinates": "x in um; a patch's x_um is in mount 0's frame; in mount j the whole medium sits shifted by pose_um[j]",
    "noise": "noise[m, q] = sigma (n1 + i n2) / sqrt(2), n1 and n2 standard normal: E|noise|^2 = noise_sigma_block^2 "
             "per entry and block, the same sigma in every mount",
    "snr_db": "a patch's own Y(h) - Y(0) in mount 0, with its reflectivities and mount 0's gains, noise-free and at rest "
              "(no bulk motion, clutter or other field), at full height; Frobenius norm over noise_sigma_block * "
              "sqrt(1/n_on + 1/n_off) * sqrt(M * M), n_on and n_off from mount 0's block_state; 20 log10. The lock-in's "
              "loss to latency and lag is not in it: see extra.response_on_minus_off",
    "snr_ref_db": "the same for a 12 nm Gaussian patch of FWHM 1084 um at x = 0, its norm in the ensemble over "
                  "reflectivity (E|chi|^2 = 1): the number the noise level was set from, drawn in [45, 60] dB",
    "profiles": "gaussian: h exp(-4 ln2 (x - x_p)^2 / L^2); flat-top: h exp(-ln2 (2 |x - x_p| / L)^8); L = extent_um",
    "geometry": "cos(theta_m) = (z_s - z_m) / d_m with the TRUE element depth z_m; scatterers at z = 40000 um",
    "gains": "per element, transmit and receive independent: exp(0.3 n) exp(i U(0, 2 pi)), new in every mount; a dead "
             "receive element has gain 0 (its column is noise only) and calibration 0",
    "calibration": "calibration_mount{j}.json = mount j's true gains times (1 + eps e), e unit complex Gaussian",
}
