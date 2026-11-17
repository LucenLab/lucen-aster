"""E7's per-seed body: map -> validate -> decode, with remount, at each deformation amplitude.

For one scene and each non-rigid amplitude a in {0} + motion.nonrigid_um (E.8 floor 3):

  map       peel the mapping mount (deformation a within the acquisition, no static shift:
            the map defines the reference frame) on the TRAINING receive channels only. A
            tenth of the receive elements (validate.heldout_fraction) is held out of the map:
            a feature found with them cannot be tested on them (validate.heldout).
  validate  Algorithm 1 line 10, all three:
              heldout   -- the map's prediction of the feature on the held-out channels has
                           z > z(validate.heldout_alpha); its expected z is recorded, so the
                           power of the test for that feature is known;
              bootstrap -- validate.bootstrap: re-found in at least threshold(null) of the
                           noise-added resamples of the map's own data, each feature
                           re-detected conditionally on the others; with
                           validate.n_bootstrap_repeel > 0 the full re-peel is run beside it
                           and both survival probabilities are recorded;
              remount   -- validate.remount: found within w/10 on a majority of
                           validate.n_remounts fresh mounts (static shift a, deformation a),
                           each at an unknown rigid offset drawn within
                           +-validate.pose_shift_um and registered from the two feature
                           lists before the comparison.
  decode    on validate.n_remounts FURTHER mounts, never used for the map or its validation,
            each at its own unknown rigid offset: the validated features are the fixed basis
            (decode.basis_from_features, built with that mount's operator and shifted by the
            offset registered from that mount's data and the basis); each true feature is
            driven with a random sign and the decision is the sign of the decoded amplitude
            against the mapped one. The noise is decode.snr_db for the level-0 primitive, per
            decision, and decode.snr_db_list gives the accuracy at other decision SNRs from the
            same draws; at most decode.latent_dim features are driven (strongest first). False
            features that passed validation stay in the basis and are driven by nothing.

The amplitudes share every draw (scene, screens, clutter, noise, channel split, poses): the
deformation is added after them, so a difference between amplitudes is the deformation.

Two position numbers come out, and they answer different questions:
  within_acquisition  the mapped position against the truth -- zero-mean motion inside the
                      acquisition broadens a primitive without moving it (the p=1 immunity);
  between_mounts      the remounted position (registered) against the mapped one -- a static
                      non-rigid deformation moves the feature, and no integration time buys
                      that back (floor 3). With a pose to register, the common part of the
                      deformation goes into the registered offset.
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.decode import basis_from_features
from asterism.estimator.peel import peel
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.motion import shifted
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import amplitude, position
from asterism.geometry.na import k_max
from asterism.units import Q_
from asterism.validate import bootstrap, heldout
from asterism.validate.remount import register, register_basis, remount, survives

from .forward_data import acoustics, assemble, sha256
from .ladder import peel_config

TESTS = ("heldout", "bootstrap", "remount")


def amplitudes_um(cfg: dict) -> list:
    return [0.0] + [float(a) for a in cfg["motion"].get("nonrigid_um", [])]


def snr_list(cfg: dict) -> list:
    """Decision SNRs the decoder is scored at: decode.snr_db first, then the rest of the list."""
    d = cfg["decode"]
    nominal = float(d["snr_db"])
    return [nominal] + [float(s) for s in d.get("snr_db_list", []) if float(s) != nominal]


def training_map(cfg: dict, fd, train: np.ndarray, pc) -> tuple:
    """(operator, whitener, data) of the training receive channels: what the map is peeled on."""
    lam, _, na = acoustics(cfg)
    op_t = heldout.restrict_rx(fd.op_est, train, pc.widths)
    W_t = build_whitener(op_t, Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(lam, na))
    Y_t = np.ascontiguousarray(fd.Y[:, train])
    leak_iters = int(cfg.get("estimator", {}).get("leak_projection", 0) or 0)
    if leak_iters > 0:
        W_t = extend_with_leak(W_t, Y_t, iterations=leak_iters)
    return op_t, W_t, Y_t


def _decode_mount(fm, thetas, driven: list, snrs: list, n_trials: int, rng) -> np.ndarray:
    """(len(snrs), len(driven)): fraction of ``n_trials`` sign decisions decoded correctly on
    mount ``fm`` at each decision SNR, from one set of draws scaled per SNR.
    ``driven`` is [(basis column, truth index), ...]."""
    if not driven:
        return np.zeros((len(snrs), 0))
    prims = list(fm.scene.primitives)
    Phi = basis_from_features(thetas, fm.op_est, fm.whitener)
    pinv = np.linalg.pinv(Phi)
    G = np.stack([fm.whitener.apply_model(fm.op_true.K(shifted(prims[j], fm.static_offsets_um[j]) if fm.static_offsets_um[j]
                                                       else prims[j])).reshape(-1) for _, j in driven], axis=1)
    clutter = fm.whitener.apply(fm.Y - fm.Y_signal - fm.noise).reshape(-1)
    u0 = fm.whitener.apply_model(fm.op_est.K(fm.op_est.unit_amplitude(fm.reference))).reshape(-1)
    S = rng.choice([-1.0, 1.0], size=(int(n_trials), len(driven)))
    unit = sample((int(n_trials), Phi.shape[0]), 1.0, rng)                       # scaled per SNR below
    signal = (pinv @ G) @ S.T + (pinv @ clutter)[:, None]
    noise = pinv @ unit.T
    out = np.zeros((len(snrs), len(driven)))
    for s, snr_db in enumerate(snrs):
        sigma_d = sigma_for_rho_agg(u0 / np.linalg.norm(u0), fm.op_true.K(fm.reference), float(snr_db))
        est = signal + sigma_d * noise                                            # (K, n_trials)
        for i, (k, _) in enumerate(driven):
            decided = np.sign(np.real(est[k] * np.conj(amplitude(thetas[k]))))
            out[s, i] = float(np.mean(decided == S[:, i]))
    return out


def _one_amplitude(cfg: dict, seed: int, a_um: float) -> dict:
    v, d = cfg["validate"], cfg["decode"]
    n_remounts, n_boot = int(v["n_remounts"]), int(v["n_bootstrap"])
    n_repeel = int(v.get("n_bootstrap_repeel", 0) or 0)
    alpha = float(v.get("heldout_alpha", 0.01))
    pose = float(v.get("pose_shift_um", 0.0) or 0.0)
    pc = peel_config(cfg)
    fd = assemble(cfg, seed, deformation_um=a_um)
    w_um = float(fd.w.to("um").magnitude)
    tol = w_um / 10
    search = Q_(2.0 * pose + tol, "um")                # where registration looks: twice the pose range
    truth = fd.truth_x_um
    levels = fd.scene.levels()

    # map: on the training receive channels only
    train, held = heldout.split_channels(fd.whitener.shape[1], float(v["heldout_fraction"]), np.random.default_rng([int(seed), 1]))
    op_t, W_t, Y_t = training_map(cfg, fd, train, pc)
    tr = peel(Y_t, op_t, W_t, fd.grid, fd.sigma, fd.w, pc)
    thetas = [f.theta for f in tr.fits]
    x_map = tr.positions().to("um").magnitude
    K = len(thetas)
    nearest = [int(np.argmin(np.abs(truth - x))) if truth.size else -1 for x in x_map]
    err = [float(x - truth[j]) if j >= 0 else float("nan") for x, j in zip(x_map, nearest)]
    is_true = [bool(j >= 0 and abs(e) <= tol) for j, e in zip(nearest, err)]
    crb_map = Q_(np.array([float(f.position_std.to("um").magnitude) for f in tr.fits]), "um")

    # validate 1: the held-out receive channels, which the map has not seen
    z, z_exp = heldout.z_scores(fd.Y, thetas, fd.op_est, fd.whitener, held, fd.sigma)
    ok_h = z > heldout.z_threshold(alpha)
    # validate 2: null-calibrated bootstrap of the map's own data
    rng_b = np.random.default_rng([int(seed), 2])
    p = bootstrap.survival(Y_t, thetas, op_t, W_t, fd.sigma, n_boot, rng_b, w=fd.w, cfg=pc, grid=fd.grid)
    p_null = bootstrap.survival(Y_t, thetas, op_t, W_t, fd.sigma, n_boot, rng_b, w=fd.w, cfg=pc, grid=fd.grid, null=True)
    thr = bootstrap.threshold(p_null, n_boot)
    ok_b = p >= thr
    p_repeel = (bootstrap.survival_repeel(Y_t, thetas, op_t, W_t, fd.sigma, n_repeel, np.random.default_rng([int(seed), 5]),
                                          w=fd.w, cfg=pc, grid=fd.grid) if n_repeel else np.zeros(0))
    # validate 3: remount, each mount at its own unknown rigid offset
    rng_m = np.random.default_rng([int(seed), 3])
    found = np.zeros((n_remounts, K), dtype=bool)
    moved = [[] for _ in range(K)]                    # remounted (registered) position minus mapped, where found
    reg_err = []
    for m in range(n_remounts):
        delta = float(rng_m.uniform(-pose, pose)) if pose > 0 else 0.0
        fm = remount(fd.scene, cfg, rng_m, deformation_um=a_um, static_shift_um=a_um, pose_shift_um=delta)
        trm = peel(fm.Y, fm.op_est, fm.whitener, fm.grid, fm.sigma, fm.w, pc)
        d_hat = (float(register(tr.positions(), trm.positions(), fd.w, search, std_a=crb_map).to("um").magnitude)
                 if pose > 0 else 0.0)
        reg_err.append(d_hat - delta)
        xm = trm.positions().to("um").magnitude - d_hat
        if K:
            found[m] = survives(tr.positions(), Q_(xm, "um"), fd.w)
            for k in np.flatnonzero(found[m]):
                moved[k].append(float(xm[int(np.argmin(np.abs(xm - x_map[k])))] - x_map[k]))
    ok_r = found.sum(axis=0) >= n_remounts // 2 + 1
    valid = ok_h & ok_b & ok_r

    # decode on mounts the map has never seen
    kept = [k for k in range(K) if valid[k]]
    basis = [thetas[k] for k in kept]
    driven = sorted(((i, nearest[k]) for i, k in enumerate(kept) if is_true[k]), key=lambda t: levels[t[1]])
    driven = driven[: int(d["latent_dim"])]
    snrs = snr_list(cfg)
    rng_d = np.random.default_rng([int(seed), 4])
    acc = np.zeros((n_remounts, len(snrs), len(driven)))
    dec_err = []
    for m in range(n_remounts):
        delta = float(rng_d.uniform(-pose, pose)) if pose > 0 else 0.0
        fm = remount(fd.scene, cfg, rng_d, deformation_um=a_um, static_shift_um=a_um, pose_shift_um=delta)
        d_hat = float(register_basis(fm.Y, basis, fm.op_est, fm.whitener, fd.w, search).to("um").magnitude) if pose > 0 and basis else 0.0
        dec_err.append(d_hat - delta)
        acc[m] = _decode_mount(fm, [shifted(t, d_hat) for t in basis] if d_hat else basis, driven, snrs,
                               int(d.get("n_trials", 200)), rng_d)
    acc_mean = acc.mean(axis=0) if driven else np.zeros((len(snrs), 0))          # (snr, driven)

    kinds = [type(t).__name__.lower() for t in thetas]
    return {
        "deformation_um": float(a_um),
        "w_um": w_um,
        "stop_reason": tr.stop_reason,
        "n_mapped": K,
        "n_true_mapped": int(sum(is_true)),
        "position_um": [float(x) for x in x_map],
        "kind": kinds,
        "level": [int(levels[j]) if t else -1 for j, t in zip(nearest, is_true)],
        "is_true": is_true,
        "map_error_um": err,
        "map_crb_um": [float(x) for x in crb_map.magnitude],
        "heldout_z": [float(x) for x in z],
        "heldout_z_expected": [float(x) for x in z_exp],
        "heldout_power": [float(x) for x in heldout.power(z_exp, alpha)],
        "bootstrap_survival": [float(x) for x in p],
        "bootstrap_null": [float(x) for x in p_null],
        "bootstrap_threshold": float(thr),
        "bootstrap_survival_repeel": [float(x) for x in p_repeel],
        "remounts_found": [int(c) for c in found.sum(axis=0)],
        "registration_error_um": [float(e) for e in reg_err],
        "decode_registration_error_um": [float(e) for e in dec_err],
        "passes_heldout": [bool(b) for b in ok_h],
        "passes_bootstrap": [bool(b) for b in ok_b],
        "passes_remount": [bool(b) for b in ok_r],
        "valid": [bool(b) for b in valid],
        "features_surviving_all_three": int(valid.sum()),
        "true_surviving": int(sum(1 for k in kept if is_true[k])),
        "false_surviving": int(sum(1 for k in kept if not is_true[k])),
        "between_mount_shift_um": [moved[k] for k in range(K)],
        "decode_level": [int(levels[j]) for _, j in driven],
        "decode_snr_db": snrs,
        "decode_accuracy": [float(x) for x in acc_mean[0]] if driven else [],
        "decode_accuracy_by_snr": [[float(x) for x in row] for row in acc_mean] if driven else [],
        "sha256_Y": sha256(fd.Y),
    }


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one seed: one sub-record per deformation amplitude."""
    by_amp = [_one_amplitude(cfg, int(seed), a) for a in amplitudes_um(cfg)]
    record = {"seed": int(seed), "n_levels": int(cfg["scene"]["n_levels"]), "amplitudes": by_amp}
    raw = {f"position_um_{i}": np.asarray(r["position_um"], dtype=float) for i, r in enumerate(by_amp)}
    return record, raw


def _rms(values) -> float:
    v = np.asarray(list(values), dtype=float)
    return float(np.sqrt(np.mean(v**2))) if v.size else float("nan")


def _excess(rms_a: float, rms_0: float) -> float:
    """sqrt(rms_a^2 - rms_0^2), 0 if the baseline is larger: what the deformation added."""
    if not (np.isfinite(rms_a) and np.isfinite(rms_0)):
        return float("nan")
    return float(np.sqrt(max(rms_a**2 - rms_0**2, 0.0)))


PRECISE_CRB_UM = 3.0     # "precisely located": a map CRB under this, less than half the 7 um deformation


def _position_lists(records: list, i: int, max_crb_um: float = float("inf")) -> tuple:
    """(within-acquisition errors, between-mount shifts) of validated true features at amplitude i,
    optionally only those the map located to better than ``max_crb_um``."""
    within, between = [], []
    for r in records:
        a = r["amplitudes"][i]
        for k in range(a["n_mapped"]):
            if a["valid"][k] and a["is_true"][k] and a["map_crb_um"][k] <= max_crb_um:
                within.append(a["map_error_um"][k])
                between.extend(a["between_mount_shift_um"][k])
    return within, between


def floors(records: list, n_boot: int = 1000) -> dict:
    """Per amplitude: RMS positions, the excess over the 0-um baseline, and a 95 % interval
    from resampling seeds (fixed generator: the summary is a function of the records)."""
    amps = [a["deformation_um"] for a in records[0]["amplitudes"]] if records else []
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(records), size=len(records)) for _ in range(int(n_boot))] if records else []

    def stats(recs, i):
        w0, b0 = _position_lists(recs, 0)
        wi, bi = _position_lists(recs, i)
        _, p0 = _position_lists(recs, 0, PRECISE_CRB_UM)
        _, pi = _position_lists(recs, i, PRECISE_CRB_UM)
        return (_rms(wi), _rms(bi), _rms(pi), len(pi),
                _excess(_rms(wi), _rms(w0)), _excess(_rms(bi), _rms(b0)), _excess(_rms(pi), _rms(p0)))

    out = []
    for i, a in enumerate(amps):
        w_rms, b_rms, p_rms, n_p, w_ex, b_ex, p_ex = stats(records, i)
        boot = np.array([stats([records[j] for j in d], i)[4:] for d in draws], dtype=float) if draws else np.zeros((0, 3))
        ci = [[float(np.nanpercentile(boot[:, c], q)) if np.isfinite(boot[:, c]).any() else float("nan") for q in (2.5, 97.5)]
              for c in (0, 1, 2)]
        out.append({"deformation_um": a, "within_acquisition_rms_um": w_rms, "between_mounts_rms_um": b_rms,
                    "within_acquisition_excess_um": w_ex, "within_acquisition_excess_ci95": ci[0],
                    "deformation_floor_um": b_ex, "deformation_floor_ci95": ci[1],
                    # the same between mounts, on the features the map located to under PRECISE_CRB_UM:
                    # where the baseline scatter is small enough for a few um of deformation to show
                    "between_mounts_rms_precise_um": p_rms, "n_precise_shifts": int(n_p),
                    "deformation_floor_precise_um": p_ex, "deformation_floor_precise_ci95": ci[2]})
    return {"amplitudes": out}


def _by_kind(rows: list, n_seeds: int) -> dict:
    """Per kind of the MAPPED feature: how many per seed were mapped, true, and survived all three
    tests as true or as false features."""
    out: dict = {}
    for a in rows:
        for k in range(a["n_mapped"]):
            e = out.setdefault(a["kind"][k], {"mapped": 0, "true_mapped": 0, "true_surviving": 0, "false_surviving": 0})
            e["mapped"] += 1
            e["true_mapped"] += int(a["is_true"][k])
            if a["valid"][k]:
                e["true_surviving" if a["is_true"][k] else "false_surviving"] += 1
    return {kind: {key: val / n_seeds for key, val in e.items()} for kind, e in sorted(out.items())}


def _test_rates(rows: list) -> dict:
    """Per test: the pass rate of true and of false mapped features (nan where there are none)."""
    out = {}
    for t in TESTS:
        true = [b for a in rows for b, ok in zip(a[f"passes_{t}"], a["is_true"]) if ok]
        false = [b for a in rows for b, ok in zip(a[f"passes_{t}"], a["is_true"]) if not ok]
        out[t] = {"true_features": float(np.mean(true)) if true else float("nan"),
                  "false_features": float(np.mean(false)) if false else float("nan"),
                  "n_true": len(true), "n_false": len(false)}
    return out


def _bootstrap_agreement(rows: list) -> dict:
    """Conditional re-detection against the full re-peel, where both were run."""
    cond = [x for a in rows if a["bootstrap_survival_repeel"] for x in a["bootstrap_survival"]]
    full = [x for a in rows if a["bootstrap_survival_repeel"] for x in a["bootstrap_survival_repeel"]]
    thr = [a["bootstrap_threshold"] for a in rows if a["bootstrap_survival_repeel"] for _ in a["bootstrap_survival"]]
    if not cond:
        return {"n_features": 0}
    c, f, t = np.array(cond), np.array(full), np.array(thr)
    return {"n_features": int(c.size),
            "mean_abs_difference": float(np.mean(np.abs(c - f))),
            "max_abs_difference": float(np.max(np.abs(c - f))),
            "same_verdict": float(np.mean((c >= t) == (f >= t))),
            "conditional_passes_repeel_fails": int(np.sum((c >= t) & (f < t))),
            "conditional_fails_repeel_passes": int(np.sum((c < t) & (f >= t)))}


def summarise(records: list) -> dict:
    """Cell-level summary: per amplitude, what survived validation and how well it decodes."""
    if not records:
        return {"n_seeds": 0, "amplitudes": []}
    out = []
    for i, a0 in enumerate(records[0]["amplitudes"]):
        rows = [r["amplitudes"][i] for r in records]
        acc_seed = [float(np.mean(a["decode_accuracy"])) for a in rows if a["decode_accuracy"]]
        by_level: dict = {}
        for a in rows:
            for lv, x in zip(a["decode_level"], a["decode_accuracy"]):
                by_level.setdefault(int(lv), []).append(x)
        snrs = a0["decode_snr_db"]
        by_snr = [[float(np.mean(a["decode_accuracy_by_snr"][s])) for a in rows if a["decode_accuracy_by_snr"]] for s in range(len(snrs))]
        n = len(acc_seed)
        m = float(np.mean(acc_seed)) if n else float("nan")
        half = 1.96 * float(np.std(acc_seed, ddof=1)) / np.sqrt(n) if n > 1 else float("nan")
        reg = [e for a in rows for e in a["registration_error_um"]]
        dreg = [e for a in rows for e in a["decode_registration_error_um"]]
        power = [x for a in rows for x, ok in zip(a["heldout_power"], a["is_true"]) if ok]
        out.append({
            "deformation_um": a0["deformation_um"],
            "n_mapped_mean": float(np.mean([a["n_mapped"] for a in rows])),
            "n_true_mapped_mean": float(np.mean([a["n_true_mapped"] for a in rows])),
            "features_surviving_all_three_mean": float(np.mean([a["features_surviving_all_three"] for a in rows])),
            "true_surviving_mean": float(np.mean([a["true_surviving"] for a in rows])),
            "false_surviving_mean": float(np.mean([a["false_surviving"] for a in rows])),
            "by_kind": _by_kind(rows, len(rows)),
            "pass_rate": {t: float(np.mean([b for a in rows for b in a[f"passes_{t}"]])) if any(a["n_mapped"] for a in rows)
                          else float("nan") for t in TESTS},
            "pass_rate_by_truth": _test_rates(rows),
            "heldout_power_true_features_mean": float(np.mean(power)) if power else float("nan"),
            "bootstrap_agreement": _bootstrap_agreement(rows),
            "registration_rms_um": _rms(reg),
            "decode_registration_rms_um": _rms(dreg),
            "decoder_accuracy_heldout_remount": m,
            "decoder_accuracy_ci95": [m - half, m + half],
            "decoder_accuracy_by_level": {lv: float(np.mean(x)) for lv, x in sorted(by_level.items())},
            "decoder_accuracy_by_snr": {f"{s:g}": (float(np.mean(x)) if x else float("nan")) for s, x in zip(snrs, by_snr)},
            "n_seeds_decoded": n,
        })
    return {"n_seeds": len(records), "amplitudes": out, **{"floors": floors(records)["amplitudes"]}}
