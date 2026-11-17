"""E7's per-seed body: map -> validate -> decode, with remount, at each deformation amplitude.

For one scene and each non-rigid amplitude a in {0} + motion.nonrigid_um (E.8 floor 3):

  map       peel the mapping mount (deformation a within the acquisition, no static shift:
            the map defines the reference frame).
  validate  Algorithm 1 line 10, all three:
              heldout   -- validate.heldout: the feature must predict held-out receive channels;
              bootstrap -- validate.bootstrap: re-found in at least threshold(null) of the
                           noise-added resamples;
              remount   -- validate.remount: found within w/10 on a majority of
                           validate.n_remounts fresh mounts (static shift a, deformation a).
  decode    on validate.n_remounts FURTHER mounts, never used for the map or its validation:
            the validated features are the fixed basis (decode.basis_from_features, built with
            that mount's operator); each true feature is driven with a random sign and the
            decision is the sign of the decoded amplitude against the mapped one. The noise is
            decode.snr_db for the level-0 primitive, per decision; at most decode.latent_dim
            features are driven (strongest first). False features that passed validation stay
            in the basis and are driven by nothing.

The amplitudes share every draw (scene, screens, clutter, noise, channel split): the
deformation is added after them, so a difference between amplitudes is the deformation.

Two position numbers come out, and they answer different questions:
  within_acquisition  the mapped position against the truth -- zero-mean motion inside the
                      acquisition broadens a primitive without moving it (the p=1 immunity);
  between_mounts      the remounted position against the mapped one -- a static deformation
                      moves the feature, and no integration time buys that back (floor 3).
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.decode import basis_from_features
from asterism.estimator.peel import peel
from asterism.forward.motion import shifted
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import amplitude, position
from asterism.validate import bootstrap, heldout
from asterism.validate.remount import remount, survives

from .forward_data import assemble, sha256
from .ladder import peel_config


def amplitudes_um(cfg: dict) -> list:
    return [0.0] + [float(a) for a in cfg["motion"].get("nonrigid_um", [])]


def _decode_mount(fm, thetas, driven: list, snr_db: float, n_trials: int, rng) -> list:
    """Per driven feature: fraction of ``n_trials`` sign decisions decoded correctly on mount ``fm``.
    ``driven`` is [(basis column, truth index), ...]."""
    if not driven:
        return []
    prims = list(fm.scene.primitives)
    Phi = basis_from_features(thetas, fm.op_est, fm.whitener)
    pinv = np.linalg.pinv(Phi)
    G = np.stack([fm.whitener.apply_model(fm.op_true.K(shifted(prims[j], fm.static_offsets_um[j]) if fm.static_offsets_um[j]
                                                       else prims[j])).reshape(-1) for _, j in driven], axis=1)
    clutter = fm.whitener.apply(fm.Y - fm.Y_signal - fm.noise).reshape(-1)
    u0 = fm.whitener.apply_model(fm.op_est.K(fm.op_est.unit_amplitude(fm.reference))).reshape(-1)
    sigma_d = sigma_for_rho_agg(u0 / np.linalg.norm(u0), fm.op_true.K(fm.reference), float(snr_db))
    S = rng.choice([-1.0, 1.0], size=(int(n_trials), len(driven)))
    noise = sample((int(n_trials), Phi.shape[0]), sigma_d, rng)
    est = (pinv @ G) @ S.T + (pinv @ clutter)[:, None] + pinv @ noise.T          # (K, n_trials)
    out = []
    for i, (k, _) in enumerate(driven):
        decided = np.sign(np.real(est[k] * np.conj(amplitude(thetas[k]))))
        out.append(float(np.mean(decided == S[:, i])))
    return out


def _one_amplitude(cfg: dict, seed: int, a_um: float) -> dict:
    v, d = cfg["validate"], cfg["decode"]
    n_remounts, n_boot = int(v["n_remounts"]), int(v["n_bootstrap"])
    pc = peel_config(cfg)
    fd = assemble(cfg, seed, deformation_um=a_um)
    w_um = float(fd.w.to("um").magnitude)
    tol = w_um / 10
    truth = fd.truth_x_um
    levels = fd.scene.levels()

    # map
    tr = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)
    thetas = [f.theta for f in tr.fits]
    x_map = tr.positions().to("um").magnitude
    K = len(thetas)
    nearest = [int(np.argmin(np.abs(truth - x))) if truth.size else -1 for x in x_map]
    err = [float(x - truth[j]) if j >= 0 else float("nan") for x, j in zip(x_map, nearest)]
    is_true = [bool(j >= 0 and abs(e) <= tol) for j, e in zip(nearest, err)]

    # validate 1: held-out receive channels
    _, held = heldout.split_channels(fd.whitener.shape[1], float(v["heldout_fraction"]), np.random.default_rng([int(seed), 1]))
    support = heldout.feature_support(fd.Y, thetas, fd.op_est, fd.whitener, held) if K else np.zeros(0)
    ok_h = support > 0
    # validate 2: null-calibrated bootstrap
    rng_b = np.random.default_rng([int(seed), 2])
    p = bootstrap.survival(fd.Y, thetas, fd.op_est, fd.whitener, fd.sigma, n_boot, rng_b, w=fd.w, cfg=pc, grid=fd.grid)
    p_null = bootstrap.survival(fd.Y, thetas, fd.op_est, fd.whitener, fd.sigma, n_boot, rng_b, w=fd.w, cfg=pc,
                                grid=fd.grid, null=True)
    thr = bootstrap.threshold(p_null, n_boot)
    ok_b = p >= thr
    # validate 3: remount
    rng_m = np.random.default_rng([int(seed), 3])
    found = np.zeros((n_remounts, K), dtype=bool)
    moved = [[] for _ in range(K)]                    # remounted position minus mapped, where found
    for m in range(n_remounts):
        fm = remount(fd.scene, cfg, rng_m, deformation_um=a_um, static_shift_um=a_um)
        trm = peel(fm.Y, fm.op_est, fm.whitener, fm.grid, fm.sigma, fm.w, pc)
        xm = trm.positions().to("um").magnitude
        if K:
            found[m] = survives(tr.positions(), trm.positions(), fd.w)
            for k in np.flatnonzero(found[m]):
                moved[k].append(float(xm[int(np.argmin(np.abs(xm - x_map[k])))] - x_map[k]))
    ok_r = found.sum(axis=0) >= n_remounts // 2 + 1
    valid = ok_h & ok_b & ok_r

    # decode on mounts the map has never seen
    kept = [k for k in range(K) if valid[k]]
    basis = [thetas[k] for k in kept]
    driven = sorted(((i, nearest[k]) for i, k in enumerate(kept) if is_true[k]), key=lambda t: levels[t[1]])
    driven = driven[: int(d["latent_dim"])]
    rng_d = np.random.default_rng([int(seed), 4])
    acc = np.zeros((n_remounts, len(driven)))
    for m in range(n_remounts):
        fm = remount(fd.scene, cfg, rng_d, deformation_um=a_um, static_shift_um=a_um)
        acc[m] = _decode_mount(fm, basis, driven, float(d["snr_db"]), int(d.get("n_trials", 200)), rng_d)

    return {
        "deformation_um": float(a_um),
        "w_um": w_um,
        "stop_reason": tr.stop_reason,
        "n_mapped": K,
        "n_true_mapped": int(sum(is_true)),
        "position_um": [float(x) for x in x_map],
        "kind": [type(t).__name__.lower() for t in thetas],
        "level": [int(levels[j]) if t else -1 for j, t in zip(nearest, is_true)],
        "is_true": is_true,
        "map_error_um": err,
        "heldout_error": float(heldout.prediction_error(fd.Y, thetas, fd.op_est, fd.whitener, held)),
        "heldout_support": [float(s) for s in support],
        "bootstrap_survival": [float(x) for x in p],
        "bootstrap_null": [float(x) for x in p_null],
        "bootstrap_threshold": float(thr),
        "remounts_found": [int(c) for c in found.sum(axis=0)],
        "passes_heldout": [bool(b) for b in ok_h],
        "passes_bootstrap": [bool(b) for b in ok_b],
        "passes_remount": [bool(b) for b in ok_r],
        "valid": [bool(b) for b in valid],
        "features_surviving_all_three": int(valid.sum()),
        "true_surviving": int(sum(1 for k in kept if is_true[k])),
        "false_surviving": int(sum(1 for k in kept if not is_true[k])),
        "between_mount_shift_um": [moved[k] for k in range(K)],
        "decode_level": [int(levels[j]) for _, j in driven],
        "decode_accuracy": [float(x) for x in acc.mean(axis=0)] if driven else [],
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


def _position_lists(records: list, i: int) -> tuple:
    """(within-acquisition errors, between-mount shifts) of validated true features at amplitude i."""
    within, between = [], []
    for r in records:
        a = r["amplitudes"][i]
        for k in range(a["n_mapped"]):
            if a["valid"][k] and a["is_true"][k]:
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
        return _rms(wi), _rms(bi), _excess(_rms(wi), _rms(w0)), _excess(_rms(bi), _rms(b0))

    out = []
    for i, a in enumerate(amps):
        w_rms, b_rms, w_ex, b_ex = stats(records, i)
        boot = np.array([stats([records[j] for j in d], i)[2:] for d in draws], dtype=float) if draws else np.zeros((0, 2))
        ci = [[float(np.nanpercentile(boot[:, c], q)) if np.isfinite(boot[:, c]).any() else float("nan") for q in (2.5, 97.5)]
              for c in (0, 1)]
        out.append({"deformation_um": a, "within_acquisition_rms_um": w_rms, "between_mounts_rms_um": b_rms,
                    "within_acquisition_excess_um": w_ex, "within_acquisition_excess_ci95": ci[0],
                    "deformation_floor_um": b_ex, "deformation_floor_ci95": ci[1]})
    return {"amplitudes": out}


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
        n = len(acc_seed)
        m = float(np.mean(acc_seed)) if n else float("nan")
        half = 1.96 * float(np.std(acc_seed, ddof=1)) / np.sqrt(n) if n > 1 else float("nan")
        out.append({
            "deformation_um": a0["deformation_um"],
            "n_mapped_mean": float(np.mean([a["n_mapped"] for a in rows])),
            "n_true_mapped_mean": float(np.mean([a["n_true_mapped"] for a in rows])),
            "features_surviving_all_three_mean": float(np.mean([a["features_surviving_all_three"] for a in rows])),
            "true_surviving_mean": float(np.mean([a["true_surviving"] for a in rows])),
            "false_surviving_mean": float(np.mean([a["false_surviving"] for a in rows])),
            "pass_rate": {t: float(np.mean([b for a in rows for b in a[f"passes_{t}"]])) if any(a["n_mapped"] for a in rows)
                          else float("nan") for t in ("heldout", "bootstrap", "remount")},
            "heldout_error_mean": float(np.mean([a["heldout_error"] for a in rows])),
            "decoder_accuracy_heldout_remount": m,
            "decoder_accuracy_ci95": [m - half, m + half],
            "decoder_accuracy_by_level": {lv: float(np.mean(x)) for lv, x in sorted(by_level.items())},
            "n_seeds_decoded": n,
        })
    return {"n_seeds": len(records), "amplitudes": out, **{"floors": floors(records)["amplitudes"]}}
