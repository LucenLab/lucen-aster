"""E26's per-seed body: one screen, one border, ``border.draws`` fits of its offset.

A "seed" is a SCREEN (element gains of ``skull.gain_lognormal_sigma``, uniform phases), drawn
from default_rng([seed, 26]); the aperture layout is the operating point's. Per seed:

    screen -> the null of that screen -> the border's row space -> sigma from the SNR reading
    -> one clutter field (modelled arm) -> ``border.draws`` draws of
       (truth within +-jitter, carrier phase, start within start_w * w of the truth, (M, Q) noise)
       -> fit, error, bound at the truth

Each draw's noise is a full (M, Q) matrix (forward/noise.sample) taken to the row space of the
border (forward/border2d.RowSpace), where the fit and the bound live. The clutter is one 8 nm
band-limited field per screen through the true operator, as in forward_data2d.assemble; the
null removes it from the coordinates to round-off and the record says how far
(``clutter_leak_over_sigma``). With ``border.clutter_null: none`` there is no clutter in the
data: nothing would remove it.

SNR readings (``border.snr``; docs/ASSUMPTIONS.md, answer 8), both through the null of the
arm, i.e. matched-filter OUTPUT SNRs as in forward/noise.py:

``per_cell``  sigma = h ||Pi C|| / rho: C is one resolution cell, a w x w square at the
              border's middle filled at the step height h (w the local measured width).
``total``     sigma = h ||Pi K(0)|| / rho: the whole region.

What no screen changes is built once per process and kept (``geometry``, ``border_for``): the
aperture, the measured w, the raw clutter basis and patch operator, the raw cell response and
the ungained row responses of each border. A screen is applied to them as diag(g) . diag(g').
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.fit_border import fit_offset, offset_bound
from asterism.estimator.whiten import Whitener, from_clutter_basis
from asterism.estimator.whiten2d import clutter_basis, signal_mode_count
from asterism.forward.border2d import SUPPORT_SIGMAS, BorderOperator, cell_response
from asterism.forward.clutter2d import sample_field
from asterism.forward.noise import sample
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.metrics.crb_real import PHASES, amplitude_directions, crb_real_std
from asterism.units import Q_, amplitude_ratio_from_db, db_from_amplitude_ratio

from .forward_data2d import acoustics, build_aperture, operator_for, psf_profile, require_dim2, sha256

READINGS = ("per_cell", "total")
NULLS = ("none", "modelled")
STREAM = 26                       # default_rng([seed, STREAM]): the experiment's own stream
N_BOOT = 2000
_GEOMETRY: dict = {}
_BORDERS: dict = {}


def _geometry_key(cfg: dict) -> tuple:
    ac, ar, sc, b = cfg["acoustics"], cfg["array"], cfg["scene"], cfg["border"]
    return (str(ar.get("shape", "disc")), int(ar["n_elements"]), int(ar.get("layout_seed", 0)), float(ac["frequency_mhz"]),
            float(ac["sound_speed_m_s"]), float(ac["na"]), float(ac["focal_depth_mm"]), float(sc["roi_mm"]),
            float(sc.get("roi_y_mm", sc["roi_mm"])), float(cfg.get("operator", {}).get("quadrature_um", 100.0)),
            float(cfg["clutter"]["k_c_cycles_per_mm"]), float(b["x_mm"]), float(b["y_mm"]), float(b["cell_um"]))


def geometry(cfg: dict) -> dict:
    """What no screen changes at this operating point, built once per process: the aperture, the
    local measured width at the border's middle, the ungained patch operator with its raw
    clutter basis, and the raw response of the reference cell."""
    require_dim2(cfg)
    key = _geometry_key(cfg)
    if key not in _GEOMETRY:
        lam, z, na = acoustics(cfg)
        ap = build_aperture(cfg, lam, z, na)
        b = cfg["border"]
        centre = [1000.0 * float(b["x_mm"]), 1000.0 * float(b["y_mm"])]
        w_um = float(psf_profile(ap, lam, z, na, [centre[0]], [centre[1]])["w_um"][0, 0])
        patch = operator_for(cfg, ap, lam, z)
        k_c = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
        _GEOMETRY[key] = {
            "key": key, "aperture": ap, "lam": lam, "z": z, "na": na, "w_um": w_um, "centre_um": centre,
            "patch": patch, "k_c": k_c,
            "basis_raw": clutter_basis(Q_(patch.grid, "um"), k_c, patch),
            "n_signal": signal_mode_count(patch, k_max(lam, na)),
            "cell_raw": cell_response(ap, ap, lam, z, Q_(centre, "um"), Q_(w_um, "um"), spacing=Q_(float(b["cell_um"]), "um")),
        }
    return _GEOMETRY[key]


def screened_whitener(geo: dict, gain_tx: np.ndarray, gain_rx: np.ndarray) -> Whitener:
    """The modelled null behind a screen: the response of a clutter mode through gained elements
    is diag(g) R diag(g'), so the raw basis is scaled entry by entry and orthonormalised again
    -- the projector whiten2d.build_whitener builds from the gained operator
    (tests/test_border_experiment.py)."""
    g = np.outer(gain_tx, gain_rx).reshape(-1)
    return from_clutter_basis(g[:, None] * geo["basis_raw"], geo["patch"].shape, geo["n_signal"])


def strip_half_um(cfg: dict, w_um: float) -> float:
    """The smallest multiple of 100 um that holds the truth's jitter, the reach of a start and
    the rise of the border: jitter_um + start_w * w + SUPPORT_SIGMAS transition widths."""
    b = cfg["border"]
    need = float(b["jitter_um"]) + float(b["start_w"]) * w_um + SUPPORT_SIGMAS * float(b["transition_um"])
    return float(100.0 * np.ceil(need / 100.0 - 1e-9))


def border_for(cfg: dict, geo: dict) -> BorderOperator:
    """The ungained border of this cell, its row responses built; kept per process."""
    b = cfg["border"]
    half = strip_half_um(cfg, geo["w_um"])
    xb, yc = geo["centre_um"]
    length, width = 1000.0 * float(b["length_mm"]), 1000.0 * float(b["width_mm"])
    if half > width:
        raise ValueError(f"the strip (+-{half:g} um) would pass the far side of a region {width:g} um wide")
    key = (geo["key"], length, width, float(b["transition_um"]), half, float(b["strip_um"]), float(b["body_um"]),
           float(b["along_um"]))
    if key not in _BORDERS:
        ap = geo["aperture"]
        op = BorderOperator(ap, ap, geo["lam"], geo["z"], border_x=Q_(xb, "um"),
                            span=Q_([yc - length / 2, yc + length / 2], "um"), far_side=Q_(xb + width, "um"),
                            strip=Q_([xb - half, xb + half], "um"), transition=Q_(float(b["transition_um"]), "um"),
                            strip_spacing=Q_(float(b["strip_um"]), "um"), body_spacing=Q_(float(b["body_um"]), "um"),
                            along_spacing=Q_(float(b["along_um"]), "um"))
        op.rows                                         # build the table now; the steering it came from is dropped
        _BORDERS[key] = op
    return _BORDERS[key]


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one screen of one cell."""
    b = cfg["border"]
    reading, phase, null = str(b["snr"]), str(b["phase"]), str(b["clutter_null"])
    if reading not in READINGS:
        raise ValueError(f"border.snr {reading!r} is not one of {READINGS}")
    if phase not in PHASES:
        raise ValueError(f"border.phase {phase!r} is not one of {PHASES}")
    if null not in NULLS:
        raise ValueError(f"border.clutter_null {null!r} is not one of {NULLS}")
    geo = geometry(cfg)
    bare = border_for(cfg, geo)
    M, Q = bare.shape
    rng = np.random.default_rng([int(seed), STREAM])

    # 1. the screen, the null behind it, the border's row space
    screen = sample_screen(1, M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), rng)
    g_tx, g_rx = screen.gain_tx[0], screen.gain_rx[0]
    bop = bare.with_gains(g_tx, g_rx)
    W = screened_whitener(geo, g_tx, g_rx) if null == "modelled" else None
    space = bop.row_space(W)

    # 2. sigma from the reading: a matched-filter output SNR through this arm's null
    h = float(b["height_nm"])
    rho_db = float(cfg["noise"]["rho_agg_db"])
    cell = g_tx[:, None] * geo["cell_raw"] * g_rx[None, :]
    cell_nulled = cell if W is None else W.apply_model(cell)
    t0 = space.template(0.0)
    mf_cell, mf_total = h * float(np.linalg.norm(cell_nulled)), h * float(np.linalg.norm(t0))
    sigma = (mf_cell if reading == "per_cell" else mf_total) / float(amplitude_ratio_from_db(rho_db))

    # 3. one clutter field per screen, through the true operator (modelled arm only)
    clutter_u, clutter_norm = np.zeros(space.dim, dtype=complex), 0.0
    if W is not None:
        patch = geo["patch"]
        field = sample_field(Q_(patch.grid_x, "um"), Q_(patch.grid_y, "um"), geo["k_c"],
                             Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), rng).magnitude
        Y_clutter = g_tx[:, None] * patch.response(field, raw=True) * g_rx[None, :]
        clutter_u, clutter_norm = space.coordinates(Y_clutter), float(np.linalg.norm(Y_clutter))

    # 4. the bound at the nominal border, with nothing, one real or two real amplitude unknowns
    d0 = h * space.dtemplate(0.0)
    bound = {"all_known": float(crb_real_std(d0, sigma).magnitude),
             "known": float(crb_real_std(d0, sigma, amplitude_directions(t0, "known")).magnitude),
             "unknown": float(crb_real_std(d0, sigma, amplitude_directions(t0, "unknown")).magnitude)}

    # 5. the draws
    jitter, reach = float(b["jitter_um"]), float(b["start_w"]) * geo["w_um"]
    truth, start, err, crb, conv, evid, amp = [], [], [], [], [], [], []
    for _ in range(int(b["draws"])):
        e_true = float(rng.uniform(-jitter, jitter))
        carrier = float(rng.uniform(0.0, 2 * np.pi))
        e_start = e_true + float(rng.uniform(-reach, reach))
        A = h * np.exp(1j * carrier)
        u = A * space.template(e_true) + clutter_u + space.coordinates(sample((M, Q), sigma, rng))
        f = fit_offset(u, space, sigma, Q_(e_start, "um"), phase=phase, carrier=carrier, bracket=Q_(reach, "um"))
        truth.append(e_true)
        start.append(e_start)
        err.append(float(f.e.to("um").magnitude) - e_true)
        crb.append(float(offset_bound(space, Q_(e_true, "um"), A, sigma, phase).to("um").magnitude))
        conv.append(bool(f.converged))
        evid.append(float(f.evidence))
        amp.append(abs(f.amplitude) / h)

    raw_region = float(np.linalg.norm(bop.rows @ bop.weights(0.0)))
    record = {
        "seed": int(seed),
        "length_mm": float(b["length_mm"]), "width_mm": float(b["width_mm"]), "transition_um": float(b["transition_um"]),
        "snr": reading, "phase": phase, "clutter_null": null,
        "w_um": float(geo["w_um"]),
        "strip_half_um": float(strip_half_um(cfg, geo["w_um"])),
        "n_rows": int(1 + bop.n_strip), "n_nodes": int(bop.n_nodes),
        "n_clutter_modes": 0 if W is None else int(W.n_clutter_modes),
        "rho_agg_db": rho_db, "sigma": float(sigma),
        "rho_cell_db": float(db_from_amplitude_ratio(mf_cell / sigma)),
        "rho_total_db": float(db_from_amplitude_ratio(mf_total / sigma)),
        "null_loss_cell_db": float(db_from_amplitude_ratio(np.linalg.norm(cell_nulled) / np.linalg.norm(cell))),
        "null_loss_region_db": float(db_from_amplitude_ratio(np.linalg.norm(t0) / raw_region)),
        "clutter_over_sigma": float(clutter_norm / sigma),
        "clutter_leak_over_sigma": float(np.linalg.norm(clutter_u) / sigma),
        "bound_um": bound,
        "errors_um": err, "crb_um": crb,
        "converged_fraction": float(np.mean(conv)),
        "evidence_db_mean": float(db_from_amplitude_ratio(np.mean(evid))),
        "amplitude_ratio_rms": float(np.sqrt(np.mean((np.asarray(amp) - 1.0) ** 2))),
        "sha256_errors": sha256(np.asarray(err)),
    }
    raw = {"errors_um": np.asarray(err), "crb_um": np.asarray(crb), "truth_um": np.asarray(truth), "start_um": np.asarray(start)}
    return record, raw


# ---- cell summaries ---------------------------------------------------------------------------

def rms_interval(errors_by_seed, n_boot: int = N_BOOT) -> list:
    """[2.5, 97.5] percentiles of the RMS error under a two-level bootstrap with a fixed
    generator: screens are resampled, then the draws of each resampled screen. The bound differs
    from screen to screen, so resampling draws alone would understate the interval."""
    E = np.asarray(errors_by_seed, dtype=float)
    if E.ndim != 2 or not E.size:
        return [float("nan"), float("nan")]
    S, D = E.shape
    rng = np.random.default_rng(0)
    seeds = rng.integers(0, S, size=(int(n_boot), S))
    draws = rng.integers(0, D, size=(int(n_boot), S, D))
    boot = np.sqrt(np.mean(E[seeds[:, :, None], draws] ** 2, axis=(1, 2)))
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarise(records: list) -> dict:
    """Cell-level summary: the draws of every screen pooled."""
    if not records:
        return {"n_seeds": 0, "n_draws": 0}
    E = np.array([r["errors_um"] for r in records], dtype=float)
    C = np.array([r["crb_um"] for r in records], dtype=float)
    first = records[0]
    rms, crb = float(np.sqrt(np.mean(E**2))), float(np.sqrt(np.mean(C**2)))
    w, L = float(first["w_um"]), 1000.0 * float(first["length_mm"])
    scale = float(amplitude_ratio_from_db(first["rho_agg_db"])) * np.sqrt(L / w) / w       # C_e = sigma_e rho sqrt(L / w) / w
    bound = {k: float(np.sqrt(np.mean([r["bound_um"][k] ** 2 for r in records]))) for k in first["bound_um"]}
    return {
        "n_seeds": len(records), "n_draws": int(E.size),
        "length_mm": first["length_mm"], "transition_um": first["transition_um"], "snr": first["snr"],
        "phase": first["phase"], "clutter_null": first["clutter_null"], "w_um": w, "rho_agg_db": first["rho_agg_db"],
        "rms_error_um": rms, "rms_error_ci95": rms_interval(E),
        "crb_rms_um": crb, "rms_over_crb": rms / crb,
        "bias_um": float(E.mean()), "bias_se_um": float(E.std(ddof=1) / np.sqrt(E.size)),
        "C_e": rms * scale, "C_e_bound": crb * scale,
        "bound_um": bound,                               # at the nominal border, RMS over screens
        "cost_db": {"real_amplitude": float(db_from_amplitude_ratio(bound["known"] / bound["all_known"])),
                    "complex_amplitude": float(db_from_amplitude_ratio(bound["unknown"] / bound["all_known"]))},
        "rho_cell_db_mean": float(np.mean([r["rho_cell_db"] for r in records])),
        "rho_total_db_mean": float(np.mean([r["rho_total_db"] for r in records])),
        "null_loss_cell_db_mean": float(np.mean([r["null_loss_cell_db"] for r in records])),
        "null_loss_region_db_mean": float(np.mean([r["null_loss_region_db"] for r in records])),
        "clutter_over_sigma_mean": float(np.mean([r["clutter_over_sigma"] for r in records])),
        "clutter_leak_over_sigma_max": float(np.max([r["clutter_leak_over_sigma"] for r in records])),
        "converged_fraction": float(np.mean([r["converged_fraction"] for r in records])),
        "strip_half_um": first["strip_half_um"], "n_rows": first["n_rows"], "n_nodes": first["n_nodes"],
        "n_clutter_modes": first["n_clutter_modes"],
    }
