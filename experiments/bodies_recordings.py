"""E31-E35: public recordings against what the simulation predicts for the same array.

Track ``recordings``. Each body reads files fetched by data/external/fetch_recordings.py
(``recordings.dir`` in the config, relative to the repository), compares a real recording
with the harness's own model of the array that made it, and judges no claim of the appendix:
``supports`` and ``refutes`` stay empty. ``passed`` says whether the marks fixed in
docs/public_recordings.md before any value was read were met; a mark that is not met is a
result, written beside its number.

    E31  a point target: rank one, the delay model with one time zero, the width
    E32  noise: receive-to-receive correlation, kurtosis, features at the 14 dB gate
    E33  speckle: the singular spectrum against scatterers filling the gate's volume
    E34  a null learned from repeated resting frames
    E35  how fast one per-element screen fails across the field (descriptive)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .real_data import ROOT, open_recording


def recordings_dir(cfg: dict) -> Path:
    return ROOT / str(cfg["recordings"].get("dir", "data/external/recordings"))


def _no_claims(metrics: dict) -> dict:
    return {**metrics, "claims": {}, "supports": [], "refutes": [], "violation_allowed": False}


def e31_point_target(cfg, outdir: Path, rng) -> dict:
    """One wire target per probe (experiments/point_target.py). Three marks each."""
    from .point_target import analyse

    probes = {}
    for name, key in cfg["recordings"]["point_targets"].items():
        result = analyse(open_recording(key, recordings_dir(cfg)), cfg["point_target"])
        profiles = result.pop("profiles_us")               # residual delay per element: kept beside the metrics
        np.savez(Path(outdir) / f"profiles_{name}.npz", tx_us=np.asarray(profiles["tx"]), rx_us=np.asarray(profiles["rx"]))
        probes[name] = {"key": key, **result}
    marks = {f"{name}.{mark}": v["passed"] for name, p in probes.items() for mark, v in p["marks"].items()}
    return _no_claims({"passed": bool(all(marks.values())), "marks_met": marks, "probes": probes})


def e32_noise(cfg, outdir: Path, rng) -> dict:
    """Three samples of real noise against three marks, and white Gaussian noise through the
    same estimator beside them (experiments/real_noise.py)."""
    from asterism.forward.noise import sample

    from . import real_noise

    ns = cfg["noise_samples"]
    where = recordings_dir(cfg)
    rec = open_recording(cfg["recordings"]["frames"], where)
    had = open_recording(cfg["recordings"]["hadamard"], where)
    est = real_noise.estimator_for(rec, cfg, ns["operator"])
    drawn = real_noise.samples(rec, had, ns)
    out = {"A_frames": real_noise.describe(*drawn["A"], ns["marks"], est),
           "B_reciprocity": real_noise.describe(*drawn["B"], ns["marks"], None),
           "C_hadamard": real_noise.describe(*drawn["C"], ns["marks"], est)}
    # B is antisymmetric: the estimator's evidence on it is zero by construction, not by the noise
    blind = real_noise.count_features(drawn["B"][0][:4], est)
    out["B_reciprocity"]["features"] = {"applicable": False, "noise_peak_db_of_4": blind["noise_peak_db"]["max"],
                                        "why": "antisymmetric matrix against templates of a common transmit and receive aperture"}
    shape = drawn["A"][0].shape
    white = np.stack([sample(shape[1:], 1.0, rng) for _ in range(int(ns["n_simulated"]))])
    simulated = real_noise.describe(white, np.repeat(np.arange(shape[0] // 5), 5)[:white.shape[0]], ns["marks"], est)
    marks = {f"{name}.{mark}": bool(v[mark]["passed"]) for name, v in out.items()
             for mark in ("correlation", "kurtosis", "features") if v.get(mark, {}).get("passed") is not None}
    np.savez(Path(outdir) / "noise_correlation.npz", **{name: real_noise.receive_correlation(drawn[name[0]][0])
                                                         for name in out})
    return _no_claims({"passed": bool(all(marks.values())), "marks_met": marks, "samples": out, "simulated_white": simulated,
                       "recording": {"frames": cfg["recordings"]["frames"], "hadamard": cfg["recordings"]["hadamard"],
                                     "probe": rec.meta.get("probe"), "n_frames": int(rec.n_frames)},
                       "estimator": est["info"], "gates": drawn["info"]})


def e33_speckle(cfg, outdir: Path, rng) -> dict:
    """The singular spectrum of gated speckle against scatterers filling the gate's volume
    (experiments/speckle_seed.py): per case the real matrix once, then the simulated draws
    through the sweep driver."""
    import copy

    from . import speckle_seed
    from .sweep import run_sweep

    sp = cfg["speckle"]
    tol = float(sp["marks"]["relative"])
    cases, marks = {}, {}
    for name, case in sp["cases"].items():
        measured = speckle_seed.real(cfg, case)
        cell = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
        cell["speckle"]["measured"] = {"case": case, "gate_us": measured["gate_us"], "dead": measured["dead"],
                                       "c_m_s": measured["c_m_s"], "bandwidth": measured["band"]["bandwidth"],
                                       "snr_power": measured["snr_power"]}
        sweep = run_sweep(cell, Path(outdir) / name, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                          body="experiments.speckle_seed")
        sim = sweep["cells"][0]["summary"]
        verdict = {}
        for stat in ("participation_ratio", "rank_90"):
            ratio = float(measured[stat]) / sim[stat]["mean"]
            verdict[stat] = {"measured": float(measured[stat]), "simulated_mean": sim[stat]["mean"],
                             "simulated_range": [sim[stat]["min"], sim[stat]["max"]], "ratio": ratio, "mark": tol,
                             "passed": bool(abs(ratio - 1.0) <= tol)}
            marks[f"{name}.{stat}"] = verdict[stat]["passed"]
        cases[name] = {"real": measured, "simulated": sim, "marks": verdict, "cell": sweep["cells"][0]["hash"]}
    return _no_claims({"passed": bool(all(marks.values())), "marks_met": marks, "cases": cases})


def e34_learned_null(cfg, outdir: Path, rng) -> dict:
    """A null learned on half of the frames of a living animal, tested on the other half
    (experiments/learned_null.py)."""
    from .learned_null import analyse

    animals = {name: {"key": key, **analyse(open_recording(key, recordings_dir(cfg)), cfg["learned_null"])}
               for name, key in cfg["recordings"]["resting"].items()}
    marks = {name: bool(a["mark"]["passed"]) for name, a in animals.items()}
    return _no_claims({"passed": bool(all(marks.values())), "marks_met": marks, "animals": animals})


def e35_screen_field(cfg, outdir: Path, rng) -> dict:
    """The phase screen each wire sees, compared between wires, under a meat layer and without
    one (experiments/screen_field.py). Descriptive: ``passed`` says only that every field ran."""
    from .screen_field import analyse

    fields = {name: {"key": key, **analyse(open_recording(key, recordings_dir(cfg)), cfg["screen_field"])}
              for name, key in cfg["recordings"]["fields"].items()}
    answered = {name: bool(f["pairs"]) for name, f in fields.items()}      # a field with no wire to compare says so
    return _no_claims({"passed": bool(fields), "fields_with_wires": answered, "fields": fields})


BODIES = {"E31": e31_point_target, "E32": e32_noise, "E33": e33_speckle, "E34": e34_learned_null,
          "E35": e35_screen_field}
